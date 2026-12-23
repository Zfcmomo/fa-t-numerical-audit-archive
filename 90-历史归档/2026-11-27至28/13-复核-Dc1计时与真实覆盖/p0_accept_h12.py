"""P0 acceptance + H12 input assembly.

Acceptance (review §7 P0.2): the *timing* binaries must prove their identity by
exporting O/LSE once and matching the FP64 reference, and by matching the already
verified correctness binaries on the same bytes:
  T1 counterexample, real L1W0G0, two-block rising max.

H12 assembly (review §6.2): the cached G0/G1/G2 groups of the same layer/window are
head 0-3 / 4-7 / 8-11 of the same [1,1024,4,64] tensors, so concatenating along the
head axis gives the model's real 12-head input without re-hooking it.  Source hashes
are recorded in a manifest.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V2 = BASE / "cxx-tests/fwd_validation_audit_v2"
V4 = BASE / "cxx-tests/fwd_validation_audit_v4"
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"
SCALE = 0.125


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def run_dump(exe, qp, kp, vp, shape, causal, tag_dir):
    op, lp = tag_dir / (exe.name + "_out.bin"), tag_dir / (exe.name + "_lse.bin")
    env = {a: b for a, b in os.environ.items()
           if a not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
    env["FA_ITER"] = "20"
    env["FA_WARMUP"] = "5"
    p = subprocess.run([str(exe), str(qp), str(kp), str(vp), str(shape[0]), str(shape[1]),
                        str(shape[2]), str(SCALE), str(int(causal)), str(op), str(lp)],
                       env=env, capture_output=True, text=True, timeout=300)
    if p.returncode:
        print(p.stdout[-500:], p.stderr[-800:])
        raise SystemExit("dump run failed: " + exe.name)
    return op, lp, p.stdout.strip().splitlines()


def compare(name, op, lp, O, L, archived_o=None, archived_l=None):
    o = np.fromfile(op, "<f4").reshape(O.shape).astype(np.float64)
    l = np.fromfile(lp, "<f4").reshape(L.shape).astype(np.float64)
    ed, el = np.abs(o - O), np.abs(l - L)
    print("  %-12s O %.6f LSE %.6f" % (name, ed.max(), el.max()), end="")
    if archived_o is not None and archived_o.exists():
        ao = np.fromfile(archived_o, "<f4").reshape(O.shape).astype(np.float64)
        al = np.fromfile(archived_l, "<f4").reshape(L.shape).astype(np.float64)
        print(" | vs archived: O %.3e LSE %.3e %s" % (
            np.abs(o - ao).max(), np.abs(l - al).max(),
            "identical" if sha(op) == sha(archived_o) else "differ-bytes"), flush=True)
        return {"O_max": float(ed.max()), "LSE_max": float(el.max()),
                "O_vs_archived": float(np.abs(o - ao).max()),
                "LSE_vs_archived": float(np.abs(l - al).max()),
                "bytes_identical": bool(sha(op) == sha(archived_o))}
    print(flush=True)
    return {"O_max": float(ed.max()), "LSE_max": float(el.max())}


print("== 1. H12 assembly (G0+G1+G2 along the head axis) ==", flush=True)
h12 = V5 / "h12"
h12.mkdir(exist_ok=True)
man = {}
for sel in ["L1W0", "L2W0", "L5W0"]:
    d = h12 / sel
    d.mkdir(exist_ok=True)
    for c in "qkv":
        parts = []
        for g in range(3):
            src = INV / "replay_matrix" / ("%sG%d" % (sel, g)) / (c + ".bin")
            parts.append(np.fromfile(src, "<f2").reshape(1, 1024, 4, 64))
        cat = np.concatenate(parts, axis=2).astype(np.float16)   # -> [1,1024,12,64]
        assert cat.shape == (1, 1024, 12, 64), cat.shape
        cat.tofile(d / (c + ".bin"))
        man["%s/%s" % (sel, c)] = {
            "shape": list(cat.shape),
            "sources": {("%sG%d" % (sel, g)): sha(INV / "replay_matrix" / ("%sG%d" % (sel, g)) / (c + ".bin"))
                        for g in range(3)},
            "out_sha256": sha(d / (c + ".bin"))}
    print("  built", sel, "->", (d / "q.bin").stat().st_size, "bytes per tensor", flush=True)
(V5 / "h12_manifest.json").write_text(json.dumps(man, indent=2))

print("\n== 2. timing-binary identity (O/LSE export vs FP64 and vs archived) ==", flush=True)
cases = []
T1 = INV / "inputs"
cases.append(("T1", T1 / "qkv_q_h64_s1024_b1_hd4.bin", T1 / "qkv_k_h64_s1024_b1_hd4.bin",
              T1 / "qkv_v_h64_s1024_b1_hd4.bin", (1, 1024, 4, 64), False))
L1 = INV / "replay_matrix/L1W0G0"
cases.append(("L1W0G0", L1 / "q.bin", L1 / "k.bin", L1 / "v.bin", (1, 1024, 4, 64), False))
TB = V2 / "diagnostic_results/two_block_rising_max"
cases.append(("two_block", TB / "q.bin", TB / "k.bin", TB / "v.bin", (1, 256, 4, 64), False))

ARCH = {"T1": (None, None),
        "L1W0G0": (V4 / "replay36/L1W0G0/C_out.bin", V4 / "replay36/L1W0G0/C_lse.bin"),
        "two_block": (V4 / "diagnostic_results/two_block/T1_out.bin", None)}
res = {}
for name, qp, kp, vp, shape, causal in cases:
    print(" ", name, flush=True)
    q, k, v = [np.fromfile(p, "<f2").reshape(shape) for p in (qp, kp, vp)]
    O, L = ref(q, k, v, causal)
    d = V5 / "accept" / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {}
    for tag in ("v5bench-C", "v5bench-Dc1"):
        exe = V5 / tag
        op, lp, lines = run_dump(exe, qp, kp, vp, shape, causal, d)
        cap = [ln for ln in lines if ln.startswith("CAP")]
        rec[tag] = compare(tag, op, lp, O, L, *(ARCH.get(name) or (None, None)))
        rec[tag]["capability"] = cap[0] if cap else "MISSING"
        rec[tag]["exe_sha256"] = sha(exe)[:16]
    res[name] = rec
(V5 / "accept" / "identity.json").write_text(json.dumps(res, indent=2))
print("\ncapability lines:")
for name, rec in res.items():
    for tag, r in rec.items():
        print("  %-8s %-12s %s" % (name, tag, r["capability"]))
print("DONE", flush=True)
