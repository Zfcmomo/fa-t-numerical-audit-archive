"""Faithful model of Dc1 = C0s + two-segment TF32 multiply-add, before it is built.

Per the pre-registration (02-实验设计/ANALYSIS-预登记-Dc1-2026-11-27.md):

  s_hi  = RZ_tf32(s)                 what the first MMA actually sees
  s_lo  = float32(s - s_hi)          computed in the kernel on the fp32 register
  s_lo' = RZ_tf32(s_lo)              the low segment is truncated again
  x     = float32( float32(s_hi*ct - m*ct) + s_lo'*ct )   two-step accumulate

Modes: rz (=D), c0s (=Dc0s, measured), c1 (=Dc1, this prediction), exact0s (S
exact, idealised).  Reports peak O/LSE, per-head relative L2, pass counts, and the
gap between c1 and exact0s so the low-segment re-quantisation is quantified rather
than assumed away.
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


def model(q, k, v, mode):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float32)
    lse = np.empty((b, h, s), np.float32)
    c, ct = c_g, ct_g
    use_mma = mode in ("rz", "c0s", "c1")
    for hh in range(h):
        raw = q[:, :, hh, :].astype(np.float32) @ k[:, :, hh, :].astype(np.float32).transpose(0, 2, 1)
        m = np.full((b, s), -np.inf, np.float32)
        l = np.zeros((b, s), np.float32)
        o = np.zeros((b, s, d), np.float32)
        for step, start in enumerate(range(s - 128, -1, -128)):
            score = raw[:, :, start:start + 128]
            mn = np.maximum(m, score.max(-1))
            ac = ct if mode in ("c0s", "c1", "exact0s") else c
            alpha = np.exp2((m - mn) * ac).astype(np.float32)
            o *= alpha[..., None]
            l *= alpha
            off = (-mn * ac).astype(np.float32)          # the C fragment (-m*scale)
            mul = ct if mode in ("c0s", "c1", "exact0s") else c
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
            p = np.exp2(affine).astype(np.float32)
            l += p.sum(-1, dtype=np.float32)
            o += p.astype(np.float16).astype(np.float32) @ v[:, start:start + 128, hh, :].astype(np.float32)
            m = mn
        out[:, :, hh, :] = o / l[..., None]
        lse[:, hh, :] = (m * c + np.log2(l)).astype(np.float32) / np.float32(np.log2(np.e))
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
MODES = ["rz", "c0s", "c1", "exact0s"]


def load(folder, kind):
    if kind == "qkv":
        return [np.fromfile(folder / (c + ".bin"), "<f2").reshape(1, 1024, 4, 64) for c in "qkv"]
    return [np.fromfile(folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % c), "<f2").reshape(1, 1024, 4, 64)
            for c in "qkv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = {}
    for name, (folder, kind) in CASES.items():
        q, k, v = load(folder, kind)
        O, L = ref(q, k, v)
        row = {}
        for mode in MODES:
            o, l = model(q, k, v, mode)
            ed, el = np.abs(o - O), np.abs(l - L)
            rel_h = [float(np.linalg.norm(ed[0, :, h, :]) / max(np.linalg.norm(O[0, :, h, :]), 1e-30))
                     for h in range(4)]
            ok = bool(ed.max() <= TOL and el.max() <= TOL and max(rel_h) <= TOL)
            row[mode] = {"O": float(ed.max()), "LSE": float(el.max()),
                         "relL2_head_max": max(rel_h), "pass": ok}
        if "c1" in row and "exact0s" in row:
            o1, l1 = model(q, k, v, "c1")
            o2, l2 = model(q, k, v, "exact0s")
            row["c1_vs_exact0s"] = {"O": float(np.abs(o1 - o2).max()),
                                    "LSE": float(np.abs(l1 - l2).max())}
        result[name] = row
        print("%-8s " % name + "  ".join(
            "%s %.6f/%.6f%s" % (m, row[m]["O"], row[m]["LSE"], "" if row[m]["pass"] else "!")
            for m in MODES) + "  c1-exact0s %.2e/%.2e"
            % (row["c1_vs_exact0s"]["O"], row["c1_vs_exact0s"]["LSE"]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print()
    for m in MODES:
        print("%-8s %d/%d pass" % (m, sum(r[m]["pass"] for r in result.values()), len(result)))


if __name__ == "__main__":
    main()
