"""Ablation: elementwise comparison of c1 vs exact0s, and where the 8.6e-4 really lives.

Adds to model_h.py:
  exact0s     -- score not truncated, but the SCALE is still the truncated ct
  fullscale   -- exact0s + full-precision scale c everywhere (isolates the scale term)
  no_fp16_p   -- exact0s with the PV multiply on fp32 p (the row sum is already taken
                 before the cast, so this must leave LSE elementwise identical)

Emits arrays for c1/exact0s comparison: max |diff| AND the count of differing elements,
because "same peak error" and "same tensor" are different statements.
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
    full = mode == "fullscale"
    ac = c if (full or mode == "rz") else ct
    mul = c if (full or mode == "rz") else ct
    two_seg = mode == "c1"
    p_fp16 = mode != "no_fp16_p"
    for hh in range(h):
        raw = q[:, :, hh, :].astype(np.float32) @ k[:, :, hh, :].astype(np.float32).transpose(0, 2, 1)
        m = np.full((b, s), -np.inf, np.float32)
        l = np.zeros((b, s), np.float32)
        o = np.zeros((b, s, d), np.float32)
        for step, start in enumerate(range(s - 128, -1, -128)):
            score = raw[:, :, start:start + 128]
            mn = np.maximum(m, score.max(-1))
            alpha = np.exp2((m - mn) * ac).astype(np.float32)
            o *= alpha[..., None]
            l *= alpha
            off = (-mn * ac).astype(np.float32)
            affine = (score.astype(np.float64) * float(mul) + off[..., None]).astype(np.float32)
            if two_seg:
                n = 96 if step == 0 else 32
                sc = score[:, :, :n]
                shi = rz(sc)
                slo = (sc - shi).astype(np.float32)
                slo_hi = rz(slo)
                t1 = (shi.astype(np.float64) * float(ct) + off[..., None]).astype(np.float32)
                t2 = (t1.astype(np.float64) + slo_hi.astype(np.float64) * float(ct)).astype(np.float32)
                affine[:, :, :n] = t2
            p = np.exp2(affine).astype(np.float32)
            l += p.sum(-1, dtype=np.float32)
            pv = p.astype(np.float16).astype(np.float32) if p_fp16 else p
            o += pv @ v[:, start:start + 128, hh, :].astype(np.float32)
            m = mn
        out[:, :, hh, :] = o / l[..., None]
        lse[:, hh, :] = ((m * ac + np.log2(l)) / np.float32(np.log2(np.e))).astype(np.float32)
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
    "amp2": (INV / "sweep/amp02.0_s0", "qkv"),
    "L1W0G0": (INV / "replay_matrix/L1W0G0", "qkv"),
    "L2W0G2": (INV / "replay_matrix/L2W0G2", "qkv"),
    "T1": (INV / "inputs", "t1"),
}


def load(folder, kind):
    if kind == "qkv":
        return [np.fromfile(folder / (x + ".bin"), "<f2").reshape(1, 1024, 4, 64) for x in "qkv"]
    return [np.fromfile(folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % x), "<f2").reshape(1, 1024, 4, 64)
            for x in "qkv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"cases": {}}
    for name, (folder, kind) in CASES.items():
        q, k, v = load(folder, kind)
        O, L = ref(q, k, v)
        arrs = {}
        row = {}
        for mode in ("c1", "exact0s", "fullscale", "no_fp16_p"):
            o, l = model(q, k, v, mode)
            arrs[mode] = (o, l)
            row[mode] = {"O": float(np.abs(o - O).max()), "LSE": float(np.abs(l - L).max())}
        o1, l1 = arrs["c1"]
        o2, l2 = arrs["exact0s"]
        row["c1_vs_exact0s"] = {
            "O_max_array_diff": float(np.abs(o1 - o2).max()),
            "LSE_max_array_diff": float(np.abs(l1 - l2).max()),
            "LSE_elements_differing": int((l1 != l2).sum()),
            "LSE_elements_total": int(l1.size),
        }
        o3, l3 = arrs["no_fp16_p"]
        row["no_fp16_p_vs_exact0s"] = {
            "LSE_elements_differing": int((l3 != l2).sum()),
            "LSE_max_array_diff": float(np.abs(l3 - l2).max()),
            "O_max_array_diff": float(np.abs(o3 - o2).max()),
        }
        res["cases"][name] = row
        print("%-8s c1 %.3e/%.3e  exact0s %.3e/%.3e  fullscale %.3e/%.3e  "
              "c1-vs-exact0s O%.2e LSE%.2e n=%d  noFP16P LSEdiff=%d"
              % (name, row["c1"]["O"], row["c1"]["LSE"], row["exact0s"]["O"], row["exact0s"]["LSE"],
                 row["fullscale"]["O"], row["fullscale"]["LSE"],
                 row["c1_vs_exact0s"]["O_max_array_diff"], row["c1_vs_exact0s"]["LSE_max_array_diff"],
                 row["c1_vs_exact0s"]["LSE_elements_differing"],
                 row["no_fp16_p_vs_exact0s"]["LSE_elements_differing"]), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2))

    # analytic checks (pure math, no kernel)
    N = 1024
    gamma = float(c_g) / float(ct_g)
    zero_true = np.log(N)
    zero_cand = gamma * np.log(N)
    res["analytic"] = {
        "gamma": gamma,
        "zero_logits_error": float(zero_cand - zero_true),
        "zero_logits_formula": "(gamma-1)*ln(N)",
        "bound": float((gamma - 1) * np.log(N)),
    }
    # constant shift: LSE must shift exactly by q
    for q_shift in (1.0, 100.0, 1000.0):
        z = np.zeros(N) + q_shift
        true = np.log(np.exp(z - z.max()).sum()) + z.max()
        impl = float(ct_g) * q_shift / np.log(2) / (1 / np.log(2)) if False else None
        # implementation: exponent uses ct, recovery uses ct too (exact0s)
        x = (np.float32(ct_g) * np.float32(0.0 - 0.0))  # exponent relative to max = 0
        l = float(N)
        impl_lse = (float(ct_g) * q_shift + np.log2(l)) / np.log2(np.e)
        res["analytic"]["shift_%g" % q_shift] = {
            "true": float(true), "impl_exact0s": float(impl_lse),
            "error": float(impl_lse - true),
            "predicted_error_(c-ct)*shift": float((float(c_g) - float(ct_g)) * q_shift),
        }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("\nanalytic: gamma=%.10f  zero-logits error=%.10e (bound (g-1)lnN=%.10e)"
          % (gamma, res["analytic"]["zero_logits_error"], res["analytic"]["bound"]))
    for q_shift in (1.0, 100.0, 1000.0):
        d = res["analytic"]["shift_%g" % q_shift]
        print("  shift=%6g  true=%.6f impl=%.6f err=%.6e  predicted=%.6e"
              % (q_shift, d["true"], d["impl_exact0s"], d["error"],
                 d["predicted_error_(c-ct)*shift"]))
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("written", args.out)


if __name__ == "__main__":
    main()
