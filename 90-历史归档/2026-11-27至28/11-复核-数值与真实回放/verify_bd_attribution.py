"""Does the shared S path own the *peak* LSE error of D?

The per-array equality check in folder 11 killed the sentence "B and D produce
bit-identical LSE".  This re-asks the question in a form the data can answer:
where does D's worst element sit, what is B's error there, and how far apart are
the two whole arrays?

Recomputes the fp64 reference from the same fp16 q/k/v bytes, exactly as
validate.reference() does, so the numbers are comparable with matrix.json.
"""
import json
import os

import numpy as np

BASE = ("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
        "flashattention-t/ampere")
RM = os.path.join(BASE, "cxx-tests/fwd_invariant/replay_matrix")
SCALE = 0.125
S, H, D = 1024, 4, 64


def f32(path, shape):
    a = np.fromfile(path, dtype=np.float32)
    assert a.size == int(np.prod(shape)), (path, a.size)
    return a.reshape(shape)


def f64f16(path):
    a = np.fromfile(path, dtype=np.float16)
    assert a.size == S * H * D, (path, a.size)
    return a.reshape(1, S, H, D).astype(np.float64)


mat = json.load(open(os.path.join(RM, "matrix.json")))
out = []
for r in mat["rows"]:
    d = os.path.join(RM, "L%dW%dG%d" % (r["layer"], r["window"], r["group"]))
    q, k = f64f16(os.path.join(d, "q.bin")), f64f16(os.path.join(d, "k.bin"))
    ref = np.empty((1, H, S))
    for h in range(H):
        s = q[0, :, h, :] @ k[0, :, h, :].T * SCALE
        m = s.max(-1)
        ref[0, h, :] = m + np.log(np.exp(s - m[..., None]).sum(-1))
    lb = f32(os.path.join(d, "B_lse.bin"), (1, H, S))
    ldf = f32(os.path.join(d, "D_lse.bin"), (1, H, S))
    eb, ed = np.abs(lb - ref), np.abs(ldf - ref)
    ib = np.unravel_index(int(eb.argmax()), eb.shape)
    idd = np.unravel_index(int(ed.argmax()), ed.shape)
    out.append({
        "key": "L%dW%dG%d" % (r["layer"], r["window"], r["group"]),
        "D_lse_max": float(ed.max()),
        "B_lse_max": float(eb.max()),
        "same_worst_element": bool(ib == idd),
        "B_err_at_D_worst": float(eb[idd]),
        "BD_lse_max_abs_diff": float(np.abs(lb - ldf).max()),
        "BD_lse_median_abs_diff": float(np.median(np.abs(lb - ldf))),
        "errB_errD_elemwise_corr": float(np.corrcoef(eb.ravel(), ed.ravel())[0, 1]),
        "frac_elems_D_err_gt_1e-2": float((ed > 1e-2).mean()),
        "frac_elems_B_err_gt_1e-2": float((eb > 1e-2).mean()),
        "D_err_ge_B_err_frac": float((ed >= eb - 1e-12).mean()),
    })

same = sum(x["same_worst_element"] for x in out)
json.dump(out, open("/tmp/verify11b.json", "w"), indent=1)
print("worst LSE element identical to B's: %d/%d" % (same, len(out)))
print("D_lse_max p50 %.4f max %.4f ; B_lse_max p50 %.4f max %.4f" % (
    np.percentile([x["D_lse_max"] for x in out], 50),
    max(x["D_lse_max"] for x in out),
    np.percentile([x["B_lse_max"] for x in out], 50),
    max(x["B_lse_max"] for x in out)))
print("B_err_at_D_worst / D_lse_max  min %.4f median %.4f" % (
    min(x["B_err_at_D_worst"] / x["D_lse_max"] for x in out),
    np.median([x["B_err_at_D_worst"] / x["D_lse_max"] for x in out])))
print("|LSE_B - LSE_D| max over all arrays: %.3e ; median of per-array max: %.3e" % (
    max(x["BD_lse_max_abs_diff"] for x in out),
    np.median([x["BD_lse_max_abs_diff"] for x in out])))
print("B/D max-abs-diff relative to D's max error: median %.4f" % np.median(
    [x["BD_lse_max_abs_diff"] / x["D_lse_max"] for x in out]))
print("elemwise corr(errB, errD) median %.4f" % np.median(
    [x["errB_errD_elemwise_corr"] for x in out]))
print("frac of elements with D_err >= B_err: median %.4f" % np.median(
    [x["D_err_ge_B_err_frac"] for x in out]))
print("frac elems err>1e-2 :: D median %.4f ; B median %.4f" % (
    np.median([x["frac_elems_D_err_gt_1e-2"] for x in out]),
    np.median([x["frac_elems_B_err_gt_1e-2"] for x in out])))
for x in sorted(out, key=lambda y: -y["D_lse_max"])[:4]:
    print(" ", x["key"], "D_max %.4f B_max %.4f sameWorst %s B@Dworst %.4f arrayDiff %.3e rel %.3f"
          % (x["D_lse_max"], x["B_lse_max"], x["same_worst_element"],
             x["B_err_at_D_worst"], x["BD_lse_max_abs_diff"],
             x["BD_lse_max_abs_diff"] / x["D_lse_max"]))
