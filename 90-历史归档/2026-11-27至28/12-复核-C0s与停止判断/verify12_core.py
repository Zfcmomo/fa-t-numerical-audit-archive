"""Check the folder-12 corrections that concern my own claims.

1. element-wise model-vs-kernel residual (the review says my "0.24%" described only
   the peak-error scalar; per-element LSE difference can reach 9.6e-3);
2. per-head relative L2 for the six diagnostic cases x four variants (the review
   says it does not change the pass counts);
3. the LSE reconstruction scale (softmax_scale vs the truncated one) is checked by
   reading the source, not here.

Reads the v3 outputs, never writes them.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

V3 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v3")
INV = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
           "flashattention-t/ampere/cxx-tests/fwd_invariant")
RES = V3 / "diagnostic_results"
CASES = {"synthetic_amp1": INV / "sweep/amp01.0_s0",
         "synthetic_amp2": INV / "sweep/amp02.0_s0",
         "synthetic_amp4": INV / "sweep/amp04.0_s0",
         "real_L1W0G0": INV / "replay_matrix/L1W0G0",
         "real_L2W0G2": INV / "replay_matrix/L2W0G2",
         "real_L5W0G0": INV / "replay_matrix/L5W0G0"}
TAGS = ["D", "Dv3ref", "Dc0s", "Dc0srn"]
TOL = 1e-2

spec = importlib.util.spec_from_file_location("M", "/tmp/model_s_bound.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def ld(p, shape, dt=np.float32):
    a = np.fromfile(p, dtype=dt)
    assert a.size == int(np.prod(shape)), (p, a.size)
    return a.reshape(shape)


print("== per-head relL2 and pass counts (max abs rule, per-head relL2 <= 1e-2) ==")
counts = {t: 0 for t in TAGS}
perhead_pass = {t: 0 for t in TAGS}
for case, folder in CASES.items():
    q, k, v = [ld(folder / (c + ".bin"), (1, 1024, 4, 64), np.float16) for c in "qkv"]
    O, L = M.ref(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64))
    for tag in TAGS:
        o = ld(RES / case / (tag + "_out.bin"), (1, 1024, 4, 64))
        l = ld(RES / case / (tag + "_lse.bin"), (1, 4, 1024))
        ed, el = np.abs(o - O), np.abs(l - L)
        rel_h = [float(np.linalg.norm(ed[0, :, h, :]) / max(np.linalg.norm(O[0, :, h, :]), 1e-30))
                 for h in range(4)]
        rel = float(np.linalg.norm(ed) / max(np.linalg.norm(O), 1e-30))
        ok = ed.max() <= TOL and el.max() <= TOL and rel <= TOL and max(rel_h) <= TOL
        counts[tag] += bool(ok)
        perhead_pass[tag] += bool(max(rel_h) <= TOL)
        print("%-16s %-7s O %.6f LSE %.6f relL2 %.6f relL2_head_max %.6f %s"
              % (case, tag, ed.max(), el.max(), rel, max(rel_h), "PASS" if ok else "FAIL"))
print("pass:", counts, " per-head-relL2 pass:", perhead_pass)

print("\n== element-wise model vs kernel (peak summaries can agree while arrays differ) ==")
for case, mode, tag in (("real_L1W0G0", "rzc0s", "Dc0s"),
                        ("real_L1W0G0", "rnc0s", "Dc0srn"),
                        ("synthetic_amp4", "rnc0s", "Dc0srn")):
    folder = CASES[case]
    q, k, v = [ld(folder / (c + ".bin"), (1, 1024, 4, 64), np.float16) for c in "qkv"]
    O, L = M.ref(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64))
    mo, ml = M.model(q, k, v, mode)
    ao = ld(RES / case / (tag + "_out.bin"), (1, 1024, 4, 64))
    al = ld(RES / case / (tag + "_lse.bin"), (1, 4, 1024))
    dl = ml - al
    print("%-16s %-7s Odiff %.8f LSEdiff %.8f LSERMS %.8f (model peak %.6f/%.6f, kernel peak %.6f/%.6f)"
          % (case, tag, np.abs(mo - ao).max(), np.abs(dl).max(), float(np.sqrt((dl ** 2).mean())),
             np.abs(mo - O).max(), np.abs(ml - L).max(), np.abs(ao - O).max(), np.abs(al - L).max()))
print("DONE")
