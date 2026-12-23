"""Dc1 on the discriminating subset: 36 real non-causal selections + 3 real causal.

Runs C / D / Dc0s / Dc1 on every `replay_matrix/L*W*G*` selection (same fp16 bytes
the earlier rounds used), and Ccausal / Dcausal / Dc1causal on the three real causal
selections, all against a freshly recomputed FP64 reference with per-head relative L2.

Writes outputs under fwd_validation_audit_v4/replay36/ and never touches the old
replay_matrix outputs.
"""
from pathlib import Path
import json
import os
import subprocess

import numpy as np

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V2 = BASE / "cxx-tests/fwd_validation_audit_v2"
V3 = BASE / "cxx-tests/fwd_validation_audit_v3"
V4 = BASE / "cxx-tests/fwd_validation_audit_v4"
RM = INV / "replay_matrix"
OUT = V4 / "replay36"
SCALE = 0.125
TOL = 1e-2
NC = {"C": INV / "build/bench-inv-h64-r0-r0-exact",
      "D": INV / "build/bench-inv-h64-r12-r4-exact",
      "Dc0s": V3 / "Dc0s", "Dc1": V4 / "Dc1"}
CA = {"Ccausal": V2 / "Ccausal", "Dcausal": V2 / "Dcausal", "Dc1causal": V4 / "Dc1causal"}
CAUSAL = ["L1W0G0", "L2W0G2", "L5W0G0"]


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


def run(exe, folder, shape, op, lp):
    env = {a: b for a, b in os.environ.items()
           if a not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
    cmd = [str(exe), *[str(folder / (c + ".bin")) for c in "qkv"],
           str(shape[0]), str(shape[1]), str(shape[2]), str(SCALE), str(op), str(lp)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    (op.parent / (op.name.replace("_out.bin", ".log"))).write_text(p.stdout + "\n" + p.stderr)
    p.check_returncode()


rows = []
sels = sorted(d.name for d in RM.glob("L*W*G*"))
print("selections:", len(sels), flush=True)
for name in sels:
    folder = RM / name
    shape = (1, 1024, 4, 64)
    q, k, v = [np.fromfile(folder / (c + ".bin"), "<f2").reshape(shape) for c in "qkv"]
    causal = name in CAUSAL
    O, L = ref(q, k, v, causal)
    tgt = OUT / (name + ("_causal" if causal else ""))
    tgt.mkdir(parents=True, exist_ok=True)
    bins = CA if causal else NC
    met = {}
    for tag, exe in bins.items():
        op, lp = tgt / (tag + "_out.bin"), tgt / (tag + "_lse.bin")
        if not op.exists():
            run(exe, folder, shape, op, lp)
        oo = np.fromfile(op, "<f4").reshape(shape)
        ll = np.fromfile(lp, "<f4").reshape(L.shape)
        ed, el = np.abs(oo - O), np.abs(ll - L)
        rel_h = [float(np.linalg.norm(ed[0, :, hh, :]) / max(np.linalg.norm(O[0, :, hh, :]), 1e-30))
                 for hh in range(shape[2])]
        met[tag] = {"O_max": float(ed.max()), "LSE_max": float(el.max()),
                    "relL2_head_max": max(rel_h),
                    "pass": bool(np.isfinite(oo).all() and np.isfinite(ll).all()
                                 and ed.max() <= TOL and el.max() <= TOL and max(rel_h) <= TOL)}
    rows.append({"sel": name, "causal": causal, "metrics": met})
    print("%-18s " % name + " ".join(
        "%s %.5f/%.5f%s" % (t, m["O_max"], m["LSE_max"], "" if m["pass"] else "!")
        for t, m in met.items()), flush=True)

OUT.mkdir(exist_ok=True)
(OUT / "results_replay36.json").write_text(json.dumps(rows, indent=2))
for tag in ["C", "D", "Dc0s", "Dc1"]:
    sel = [r for r in rows if not r["causal"]]
    p = [r["metrics"][tag]["pass"] for r in sel]
    print("\n%s: %d/%d pass (36 real non-causal)" % (tag, sum(p), len(p)))
    for key in ("O_max", "LSE_max", "relL2_head_max"):
        vals = sorted(r["metrics"][tag][key] for r in sel)
        print("   %-14s p50 %.6f p90 %.6f max %.6f"
              % (key, vals[len(vals) // 2], vals[int(0.9 * (len(vals) - 1))], vals[-1]))
for tag in ["Ccausal", "Dcausal", "Dc1causal"]:
    sel = [r for r in rows if r["causal"]]
    print("%s: %d/%d pass (3 real causal)  " % (tag, sum(r["metrics"][tag]["pass"] for r in sel), len(sel))
          + " ".join("%s %.5f/%.5f" % (r["sel"], r["metrics"][tag]["O_max"], r["metrics"][tag]["LSE_max"])
                     for r in sel))
print("DONE", flush=True)
