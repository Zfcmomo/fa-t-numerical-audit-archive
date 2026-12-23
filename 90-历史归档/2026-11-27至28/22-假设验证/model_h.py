"""CPU prediction for hypothesis H (rounding-consistent handoff + temperature correction).

Baseline modes are the ones already validated against the kernels in model_dc1.py:
  rz       = TF32-affine (D)          -- max on FP32 s, MMA sees RZ(s)
  c0s      = scale-consistent (Dc0s)  -- same, but offset uses the truncated scale
  c1       = residual-TF32 (Dc1)      -- two-segment MMA
  exact0s  = idealised (S exact)

New modes for H:
  hr_raw   = c0s + the row max is taken on the SAME TF32 grid the affine consumes
             (i.e. everything in the block sees RZ(s)), so the max element maps to
             exactly 0 in the exponent and the sawtooth is no longer inconsistent
             with the max.
  hr_tcorr = hr_raw + the recovered LSE is rescaled by t = c/ct (temperature fix),
             because the model's softmax is taken at temperature ct, not c.

Reports peak O / LSE, per-head relL2, pass counts.  Pass = O<=1e-2, LSE<=1e-2,
per-head relL2<=1e-2 (the audit's contract).
"""
from pathlib import Path
import argparse
import json

import numpy as np

TOL = 1e-2
c_g = np.float32(0.125 * np.log2(np.e))


def rz(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).copy()
    return (u & np.uint32(0xFFFFE000)).view(np.float32)


ct_g = rz(np.array([c_g], np.float32))[0]
T_RATIO = float(c_g) / float(ct_g)          # c / ct  (>1)


def model(q, k, v, mode):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float32)
    lse = np.empty((b, h, s), np.float32)
    c, ct = c_g, ct_g
    use_mma = mode in ("rz", "c0s", "c1")
    grid_max = mode in ("hr_raw", "hr_tcorr")
    for hh in range(h):
        raw = q[:, :, hh, :].astype(np.float32) @ k[:, :, hh, :].astype(np.float32).transpose(0, 2, 1)
        m = np.full((b, s), -np.inf, np.float32)
        l = np.zeros((b, s), np.float32)
        o = np.zeros((b, s, d), np.float32)
        for step, start in enumerate(range(s - 128, -1, -128)):
            score = raw[:, :, start:start + 128]
            grid = rz(score) if grid_max else score
            mn = np.maximum(m, grid.max(-1))
            ac = ct if mode in ("c0s", "c1", "exact0s", "hr_raw", "hr_tcorr") else c
            alpha = np.exp2((m - mn) * ac).astype(np.float32)
            o *= alpha[..., None]
            l *= alpha
            off = (-mn * ac).astype(np.float32)
            mul = ct if mode in ("c0s", "c1", "exact0s", "hr_raw", "hr_tcorr") else c
            affine = (score.astype(np.float64) * float(mul) + off[..., None]).astype(np.float32)
            if use_mma:
                n = 96 if step == 0 else 32
                sc = score[:, :, :n]
                if mode == "c1":
                    shi = rz(sc)
                    slo = (sc - shi).astype(np.float32)
                    slo_hi = rz(slo)
                    t1 = (shi.astype(np.float64) * float(ct) + off[..., None]).astype(np.float32)
                    t2 = (t1.astype(np.float64) + slo_hi.astype(np.float64) * float(ct)).astype(np.float32)
                    affine[:, :, :n] = t2
                else:
                    affine[:, :, :n] = (rz(sc).astype(np.float64) * float(ct)
                                        + off[..., None]).astype(np.float32)
            if grid_max:
                # every column is consumed on the grid, so build the exponent from it
                affine = (grid.astype(np.float64) * float(ct) + off[..., None]).astype(np.float32)
            p = np.exp2(affine).astype(np.float32)
            l += p.sum(-1, dtype=np.float32)
            o += p.astype(np.float16).astype(np.float32) @ v[:, start:start + 128, hh, :].astype(np.float32)
            m = mn
        out[:, :, hh, :] = o / l[..., None]
        # LSE recovery: the kernels keep the EXACT c in the `m*c` term even when the
        # exponent runs at ct (that mismatch is a known residual).  Only the consistency
        # hypothesis replaces m by the grid max m_hat; only hr_tcorr rescales by t=c/ct.
        if mode == "hr_raw":
            log2lse = m * ct + np.log2(l)
        elif mode == "hr_tcorr":
            log2lse = (m * ct + np.log2(l)) * T_RATIO
        else:
            log2lse = m * c + np.log2(l)
        lse[:, hh, :] = (log2lse / np.float32(np.log2(np.e))).astype(np.float32)
    return out.astype(np.float16).astype(np.float32), lse


def ref(q, k, v):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float64)
    lse = np.empty((b, h, s), np.float64)
    for hh in range(h):
        z = q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1) * 0.125
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        l = e.sum(-1)
        out[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / l[..., None]
        lse[:, hh, :] = m + np.log(l)
    return out, lse


INV = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
           "flashattention-t/ampere/cxx-tests/fwd_invariant")
CASES = {
    "amp1": (INV / "sweep/amp01.0_s0", "qkv"),
    "amp2": (INV / "sweep/amp02.0_s0", "qkv"),
    "amp4": (INV / "sweep/amp04.0_s0", "qkv"),
    "L1W0G0": (INV / "replay_matrix/L1W0G0", "qkv"),
    "L2W0G2": (INV / "replay_matrix/L2W0G2", "qkv"),
    "L5W0G0": (INV / "replay_matrix/L5W0G0", "qkv"),
    "T1": (INV / "inputs", "t1"),
}
MODES = ["rz", "c0s", "c1", "hr_raw", "hr_tcorr", "exact0s"]


def load(folder, kind):
    if kind == "qkv":
        return [np.fromfile(folder / (x + ".bin"), "<f2").reshape(1, 1024, 4, 64) for x in "qkv"]
    return [np.fromfile(folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % x), "<f2").reshape(1, 1024, 4, 64)
            for x in "qkv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--modes", default=",".join(MODES))
    args = ap.parse_args()
    cases = [c for c in args.cases.split(",") if c]
    modes = [x for x in args.modes.split(",") if x]
    result = {"t_ratio": T_RATIO, "cases": {}}
    for name in cases:
        folder, kind = CASES[name]
        q, k, v = load(folder, kind)
        O, L = ref(q, k, v)
        row = {}
        for mode in modes:
            o, l = model(q, k, v, mode)
            ed, el = np.abs(o - O), np.abs(l - L)
            rel_h = [float(np.linalg.norm(ed[0, :, hh, :]) / max(np.linalg.norm(O[0, :, hh, :]), 1e-30))
                     for hh in range(4)]
            ok = bool(ed.max() <= TOL and el.max() <= TOL and max(rel_h) <= TOL)
            row[mode] = {"O": float(ed.max()), "LSE": float(el.max()),
                         "relL2_head_max": max(rel_h), "pass": ok}
        result["cases"][name] = row
        print("%-8s " % name + "  ".join(
            "%s %.2e/%.2e%s" % (mm, row[mm]["O"], row[mm]["LSE"], "" if row[mm]["pass"] else "!")
            for mm in modes), flush=True)
    print()
    for mm in modes:
        n = sum(result["cases"][c][mm]["pass"] for c in result["cases"])
        print("%-9s %d/%d pass   worst LSE %.3e   worst O %.3e"
              % (mm, n, len(result["cases"]),
                 max(result["cases"][c][mm]["LSE"] for c in result["cases"]),
                 max(result["cases"][c][mm]["O"] for c in result["cases"])))
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("written", args.out)


if __name__ == "__main__":
    main()
