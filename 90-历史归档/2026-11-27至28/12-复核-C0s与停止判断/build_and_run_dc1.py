"""Build Dc1 (C0s + two-segment TF32 multiply-add) and run the 12 pre-registered
correctness entries.

Pre-registration: 02-实验设计/ANALYSIS-预登记-Dc1-2026-11-27.md
Model prediction written before this build: /tmp/model_dc1_pred.json (16:14).

Patch: inside `scale_apply_exp2_rowwise`, before the affine MMA, save
`lo = s - RZ_tf32(s)` into a fragment of the same type; after the affine MMA (which
produces `ct*s_hi - m`), issue one more MMA with A=lo, B=audit_scale, C=the
accumulator, which adds `ct*s_lo`. One exp2 pass follows, unchanged.

Variants: Dv4ref (residual off, must reproduce Dc0s), Dc1, Dc1causal.
No overwrite of any existing output, no shared csrc change, GPU occupancy checked
before every launch.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess

import numpy as np

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V2 = BASE / "cxx-tests/fwd_validation_audit_v2"
V3 = BASE / "cxx-tests/fwd_validation_audit_v3"
ROOT = BASE / "cxx-tests/fwd_validation_audit_v4"
SCALE = 0.125
TOL = 1e-2


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------- 1. isolated tree
ROOT.mkdir(exist_ok=True)
if not (ROOT / "src").exists():
    shutil.copytree(V3 / "src", ROOT / "src")
if not (ROOT / "core_inv.cuh").exists():
    shutil.copy2(V2 / "core_inv.cuh", ROOT / "core_inv.cuh")

h = ROOT / "src/softmax_mma_acc_s_rescale.h"
s = h.read_text()
OLD = """        mma_unpack(
          MmaTraits{},
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          audit_scale,
          max_frag_C
        );
"""
NEW = """#ifndef FA_S_RESIDUAL
#define FA_S_RESIDUAL 0
#endif
#if FA_S_RESIDUAL
        auto audit_lo = cute::make_fragment_like(acc_s_tensor(_, mma_m_idx, mma_n_idx));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float audit_v = acc_s_tensor(q, mma_m_idx, mma_n_idx);
          audit_lo(q) = audit_v - __uint_as_float(__float_as_uint(audit_v) & 0xffffe000u);
        }
#endif
        mma_unpack(
          MmaTraits{},
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          audit_scale,
          max_frag_C
        );
#if FA_S_RESIDUAL
        mma_unpack(MmaTraits{}, acc_s_tensor(_, mma_m_idx, mma_n_idx),
                   audit_lo, audit_scale, acc_s_tensor(_, mma_m_idx, mma_n_idx));
#endif
"""
if "FA_S_RESIDUAL" not in s:
    n = s.count(OLD)
    assert n >= 2, n
    h.write_text(s.replace(OLD, NEW))
    print("PATCHED sites:", n, flush=True)
print("FA_S_RESIDUAL occurrences:", h.read_text().count("FA_S_RESIDUAL"), flush=True)

# ------------------------------------------------------------------- 2. build
flags = (INV / "build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/flags.make").read_text()
defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
includes = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
includes = [x for x in includes
            if str(BASE / "csrc/flash_attn/src") not in x and str(INV) not in x]
cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
link = shlex.split((INV / "build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/link.txt").read_text())
original = (INV / "hdim64-noncausal-r12-r4-exact.cu").read_text()

VARIANTS = {"Dv4ref": (0, 0), "Dc1": (1, 0), "Dc1causal": (1, 1)}
manifest = {}
for tag, (residual, causal) in VARIANTS.items():
    src_path = ROOT / (tag + ".cu")
    src_path.write_text("#define FA_SCALE_CONSISTENT 1\n#define FA_S_RESIDUAL %d\n"
                        "#define AUDIT_CAUSAL %d\n#define AUDIT_ROUND_TF32 0\n"
                        % (residual, causal) + original)
    obj, exe = ROOT / (tag + ".o"), ROOT / tag
    cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags,
           "-I" + str(ROOT / "src"), "-I" + str(ROOT), *includes,
           "-c", str(src_path), "-o", str(obj)]
    print("BUILD", tag, flush=True)
    if not obj.exists():
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (ROOT / (tag + ".compile.log")).write_bytes(p.stdout)
        if p.returncode != 0:
            print(p.stdout.decode()[-4000:], flush=True)
            raise SystemExit("compile failed: " + tag)
    lcmd, i = [], 0
    while i < len(link):
        arg = link[i]
        if arg.endswith(".o"):
            lcmd.append(str(obj) if "hdim64" in arg else str(INV / "build" / arg))
        elif arg == "-o":
            lcmd.extend(["-o", str(exe)])
            i += 1
        else:
            lcmd.append(arg)
        i += 1
    p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (ROOT / (tag + ".link.log")).write_bytes(p.stdout)
    if p.returncode != 0:
        print(p.stdout.decode()[-4000:], flush=True)
        raise SystemExit("link failed: " + tag)
    manifest[tag] = {"sha256": sha(exe), "fa_s_residual": residual, "causal": causal,
                     "fa_scale_consistent": 1, "compile": cmd, "link": lcmd,
                     "softmax_mma_acc_s_rescale_sha256": sha(h)}
    (ROOT / "build_manifest_v4.json").write_text(json.dumps(manifest, indent=2))
    print("OK", tag, manifest[tag]["sha256"][:16], flush=True)

# ------------------------------------------------------------ 3. correctness
OUT = ROOT / "diagnostic_results"
NC_BINS = {"C": INV / "build/bench-inv-h64-r0-r0-exact",
           "D": INV / "build/bench-inv-h64-r12-r4-exact",
           "Dc0s": V3 / "Dc0s", "Dv4ref": ROOT / "Dv4ref", "Dc1": ROOT / "Dc1"}
CA_BINS = {"Ccausal": V2 / "Ccausal", "Dcausal": V2 / "Dcausal",
           "Dc1causal": ROOT / "Dc1causal"}
TB = V2 / "diagnostic_results/two_block_rising_max"
ENTRIES = [("amp1", INV / "sweep/amp01.0_s0", "qkv", (1, 1024, 4, 64), False),
           ("amp2", INV / "sweep/amp02.0_s0", "qkv", (1, 1024, 4, 64), False),
           ("amp4", INV / "sweep/amp04.0_s0", "qkv", (1, 1024, 4, 64), False),
           ("L1W0G0", INV / "replay_matrix/L1W0G0", "qkv", (1, 1024, 4, 64), False),
           ("L2W0G2", INV / "replay_matrix/L2W0G2", "qkv", (1, 1024, 4, 64), False),
           ("L5W0G0", INV / "replay_matrix/L5W0G0", "qkv", (1, 1024, 4, 64), False),
           ("T1", INV / "inputs", "t1", (1, 1024, 4, 64), False),
           ("two_block", TB, "qkv", (1, 256, 4, 64), False),
           ("causal_L1W0G0", INV / "replay_matrix/L1W0G0", "qkv", (1, 1024, 4, 64), True),
           ("causal_L2W0G2", INV / "replay_matrix/L2W0G2", "qkv", (1, 1024, 4, 64), True),
           ("causal_L5W0G0", INV / "replay_matrix/L5W0G0", "qkv", (1, 1024, 4, 64), True),
           ("causal_two_block", TB, "qkv", (1, 256, 4, 64), True)]


def paths(folder, kind):
    if kind == "qkv":
        return [folder / (c + ".bin") for c in "qkv"]
    return [folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % c) for c in "qkv"]


def load(folder, kind, shape):
    return [np.fromfile(p, "<f2").reshape(shape) for p in paths(folder, kind)]


def ref(q, k, v, causal):
    b, s, h, d = q.shape
    O = np.empty(q.shape, np.float64)
    L = np.empty((b, h, s), np.float64)
    mask = np.tri(s, dtype=bool) if causal else None
    for hh in range(h):
        z = q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1) * SCALE
        if causal:
            z = np.where(mask, z, -np.inf)
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        su = e.sum(-1)
        O[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / su[..., None]
        L[:, hh, :] = m + np.log(su)
    return O, L


results = {}
fail = []
for name, folder, kind, shape, causal in ENTRIES:
    q, k, v = load(folder, kind, shape)
    O, L = ref(q, k, v, causal)
    tgt = OUT / name
    tgt.mkdir(parents=True, exist_ok=True)
    bins = CA_BINS if causal else NC_BINS
    metrics = {}
    for tag, exe in bins.items():
        op, lp = tgt / (tag + "_out.bin"), tgt / (tag + "_lse.bin")
        if not op.exists():
            active = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            if active:
                raise SystemExit("GPU occupied; no launch")
            env = {a: b for a, b in os.environ.items()
                   if a not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
            cmd = [str(exe), *[str(p) for p in paths(folder, kind)],
                   str(shape[0]), str(shape[1]), str(shape[2]), ".125", str(op), str(lp)]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            (tgt / (tag + ".log")).write_text(p.stdout + "\n" + p.stderr)
            p.check_returncode()
        assert op.stat().st_size == O.size * 4 and lp.stat().st_size == L.size * 4
        oo = np.fromfile(op, "<f4").reshape(shape)
        ll = np.fromfile(lp, "<f4").reshape(L.shape)
        ed, el = np.abs(oo - O), np.abs(ll - L)
        rel_h = [float(np.linalg.norm(ed[0, :, hh, :]) / max(np.linalg.norm(O[0, :, hh, :]), 1e-30))
                 for hh in range(shape[2])]
        ok = bool(np.isfinite(oo).all() and np.isfinite(ll).all()
                  and ed.max() <= TOL and el.max() <= TOL and max(rel_h) <= TOL)
        metrics[tag] = {"O_max": float(ed.max()), "LSE_max": float(el.max()),
                        "relL2_head_max": max(rel_h), "finite": bool(np.isfinite(oo).all()),
                        "pass": ok, "exe_sha256": sha(exe),
                        "out_sha256": sha(op), "lse_sha256": sha(lp)}
        if not ok and tag in ("Dc1", "Dc1causal"):
            fail.append((name, tag))
    results[name] = {"shape": list(shape), "causal": causal,
                     "input_sha256": {c: sha(p) for c, p in zip("qkv", paths(folder, kind))},
                     "metrics": metrics}
    line = "%-16s " % name + "  ".join(
        "%s %.6f/%.6f%s" % (t, metrics[t]["O_max"], metrics[t]["LSE_max"],
                            "" if metrics[t]["pass"] else "!") for t in bins)
    print(line, flush=True)
    (OUT / "results_v4.json").write_text(json.dumps(results, indent=2))

print("\nentries:", len(results), "candidates failing:", fail if fail else "none")
print("Dv4ref == Dc0s bytewise:", flush=True)
for name in results:
    a, b = V3 / "diagnostic_results" / name, OUT / name
    if (a / "Dc0s_out.bin").exists() and (b / "Dv4ref_out.bin").exists():
        same = (sha(a / "Dc0s_out.bin") == sha(b / "Dv4ref_out.bin")
                and sha(a / "Dc0s_lse.bin") == sha(b / "Dv4ref_lse.bin"))
        print(" ", name, "identical" if same else "DIFFERENT", flush=True)
print("DONE", flush=True)
