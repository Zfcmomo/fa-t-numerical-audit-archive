"""Build and run candidate C0s in an isolated tree; never touch shared csrc.

C0s = the FP32 offset and the SIMT scale multiply get exactly the operand value
the tensor core sees.  The tensor core truncates the low 13 mantissa bits of the
TF32 operand, so `c = 0.125*log2(e)` reaches the MMA as `c_trunc` while the offset
`max*scale` used full precision - one affine, two different constants.  This adds
one truncation of a scalar (zero instructions) behind FA_SCALE_CONSISTENT.

Variants:
  Dv3ref   FA_SCALE_CONSISTENT=0  -> rebuild control: must reproduce D exactly
  Dc0s     FA_SCALE_CONSISTENT=1
  Dc0srn   FA_SCALE_CONSISTENT=1 + explicit RN-even on the S operands (Drn logic)

Cases: the five preselect diagnostics already used for D, same input bytes, same
fp64 reference code.  Outputs go to a fresh directory and nothing is overwritten.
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
ROOT = BASE / "cxx-tests/fwd_validation_audit_v3"
OUT = ROOT / "diagnostic_results"
SCALE = 0.125


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --------------------------------------------------------------- 1. isolated tree
ROOT.mkdir(exist_ok=True)
if not (ROOT / "src").exists():
    shutil.copytree(V2 / "src", ROOT / "src")
h = (ROOT / "src/softmax_mma.h").read_text()
if "FA_SCALE_CONSISTENT" not in h:
    anchor = ("    int apply_mask_row_idx_offset\n"
              "  ){\n"
              "    // Reshape acc_s")
    assert h.count(anchor) == 1, h.count(anchor)
    repl = ("    int apply_mask_row_idx_offset\n"
            "  ){\n"
            "#ifndef FA_SCALE_CONSISTENT\n"
            "#define FA_SCALE_CONSISTENT 0\n"
            "#endif\n"
            "#if FA_SCALE_CONSISTENT\n"
            "    // candidate C0s: the FP32 offset and the SIMT multiply get the\n"
            "    // same operand value the tensor core sees (TF32 drops 13 bits).\n"
            "    softmax_scale_log2 = __uint_as_float(\n"
            "        __float_as_uint(softmax_scale_log2) & 0xffffe000u);\n"
            "#endif\n"
            "    // Reshape acc_s")
    (ROOT / "src/softmax_mma.h").write_text(h.replace(anchor, repl))
assert (ROOT / "src/softmax_mma.h").read_text().count("FA_SCALE_CONSISTENT") == 3

# ------------------------------------------------------------------- 2. build
flags = (INV / "build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/flags.make").read_text()
defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
includes = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
includes = [x for x in includes
            if str(BASE / "csrc/flash_attn/src") not in x and str(INV) not in x]
cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
link = shlex.split((INV / "build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/link.txt").read_text())
original = (INV / "hdim64-noncausal-r12-r4-exact.cu").read_text()

VARIANTS = {
    "Dv3ref": (0, 0, 0),
    "Dc0s": (1, 0, 0),
    "Dc0srn": (1, 0, 1),
}
manifest = {}
for tag, (c0s, causal, rn) in VARIANTS.items():
    src_path = ROOT / (tag + ".cu")
    src_path.write_text("#define FA_SCALE_CONSISTENT %d\n#define AUDIT_CAUSAL %d\n"
                        "#define AUDIT_ROUND_TF32 %d\n" % (c0s, causal, rn) + original)
    obj, exe = ROOT / (tag + ".o"), ROOT / tag
    cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags,
           "-I" + str(ROOT / "src"), "-I" + str(ROOT), *includes,
           "-c", str(src_path), "-o", str(obj)]
    print("BUILD", tag, flush=True)
    if not obj.exists():
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (ROOT / (tag + ".compile.log")).write_bytes(p.stdout)
        p.check_returncode()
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
    p.check_returncode()
    manifest[tag] = {"sha256": sha(exe), "fa_scale_consistent": c0s,
                     "causal": causal, "round_nearest": rn,
                     "compile": cmd, "link": lcmd,
                     "softmax_mma_h_sha256": sha(ROOT / "src/softmax_mma.h")}
    (ROOT / "build_manifest_v3.json").write_text(json.dumps(manifest, indent=2))
    print("OK", tag, manifest[tag]["sha256"][:16], flush=True)

# ---------------------------------------------------------------------- 3. run
BINS = {"C": INV / "build/bench-inv-h64-r0-r0-exact",
        "D": INV / "build/bench-inv-h64-r12-r4-exact",
        "Dv3ref": ROOT / "Dv3ref", "Dc0s": ROOT / "Dc0s", "Dc0srn": ROOT / "Dc0srn"}
TAGS = ["D", "Dv3ref", "Dc0s", "Dc0srn"]
CASES = [("synthetic_amp2", INV / "sweep/amp02.0_s0", (1, 1024, 4, 64)),
         ("synthetic_amp4", INV / "sweep/amp04.0_s0", (1, 1024, 4, 64)),
         ("real_L1W0G0", INV / "replay_matrix/L1W0G0", (1, 1024, 4, 64)),
         ("real_L2W0G2", INV / "replay_matrix/L2W0G2", (1, 1024, 4, 64)),
         ("real_L5W0G0", INV / "replay_matrix/L5W0G0", (1, 1024, 4, 64))]


def ref(q, k, v):
    b, s, h, d = q.shape
    O = np.empty(q.shape, np.float64)
    L = np.empty((b, h, s), np.float64)
    for hh in range(h):
        z = (q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1)) * SCALE
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        su = e.sum(-1)
        O[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / su[..., None]
        L[:, hh, :] = m + np.log(su)
    return O, L


results = {}
for name, folder, shape in CASES:
    q, k, v = [np.fromfile(folder / (c + ".bin"), "<f2").reshape(shape) for c in "qkv"]
    O, L = ref(q, k, v)
    tgt = OUT / name
    tgt.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for tag in TAGS:
        op, lp = tgt / (tag + "_out.bin"), tgt / (tag + "_lse.bin")
        if op.exists():
            raise RuntimeError("Do not overwrite existing diagnostic output: " + str(op))
        active = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True).stdout.strip()
        if active:
            raise RuntimeError("GPU occupied; no new kernel launched")
        env = {a: b for a, b in os.environ.items()
               if a not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
        cmd = [str(BINS[tag]), *[str(folder / (c + ".bin")) for c in "qkv"],
               str(shape[0]), str(shape[1]), str(shape[2]), ".125", str(op), str(lp)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        (tgt / (tag + ".log")).write_text(p.stdout + "\n" + p.stderr)
        p.check_returncode()
        assert op.stat().st_size == O.size * 4 and lp.stat().st_size == L.size * 4
        oo = np.fromfile(op, "<f4").reshape(shape)
        ll = np.fromfile(lp, "<f4").reshape(L.shape)
        ed, el = np.abs(oo - O), np.abs(ll - L)
        rel = float(np.linalg.norm(ed) / max(np.linalg.norm(O), 1e-30))
        metrics[tag] = {"O_max": float(ed.max()), "O_relL2": rel, "LSE_max": float(el.max()),
                        "finite": bool(np.isfinite(oo).all() and np.isfinite(ll).all()),
                        "pass": bool(np.isfinite(oo).all() and np.isfinite(ll).all()
                                     and ed.max() <= 0.01 and el.max() <= 0.01 and rel <= 0.01),
                        "exe_sha256": sha(BINS[tag]), "out_sha256": sha(op),
                        "lse_sha256": sha(lp)}
        print(name, tag, "%.6f/%.6f" % (metrics[tag]["O_max"], metrics[tag]["LSE_max"]), flush=True)
    results[name] = {"shape": list(shape),
                     "input_sha256": {c: sha(folder / (c + ".bin")) for c in "qkv"},
                     "metrics": metrics}
    (OUT / "results_v3.json").write_text(json.dumps(results, indent=2))
print("DONE", flush=True)
