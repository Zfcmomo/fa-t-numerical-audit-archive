#!/usr/bin/env python3
"""Faithful model of the v5 kernel score path, validated against the dumped arrays.

Kernel path (src/softmax_mma_acc_s_rescale.h + src/softmax.h), per row with exact
raw-score max m:

  MMA column   e = fl32( c_hat * RZ_tf32(s) - m*c )            [+ c_hat*RZ_tf32(s-RZ(s)) for Dc1]
  SIMT column  e = fl32( s*c                  - m*c )
  p = exp2(e);  lse = fl32(m*a) + log(sum p)

c = a*log2e (fp32), c_hat = RZ_tf32(c) = 0.180297851562, a = 0.125,
RZ_tf32(x) = x & 0xffffe000 (what the tensor core does to an operand).

Column partition (simt_first=false; MMA_N = 16 groups of 8 columns per 128-wide
K block): K block 0 -> groups 0..r1-1 through the tensor core (D/Dc1: r1=12,
columns 0..95); K blocks >=1 -> groups 0..r2-1 (D/Dc1: r2=4, columns 0..31).

Outputs, per case: for each variant, max|lse_variant - exact|, max|lse_variant -
dumped|, and the first-order decomposition of the error for the two dominant
variants.  Absolute LSE is what close/verify_and_time.py gates on (TOL=1e-3).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

np.seterr(all="ignore")

A = np.float32(0.125)
LOG2E = np.float32(1.4426950408889634)
C_FP32 = np.float32(np.float64(A) * np.float64(LOG2E))
MASK = np.uint32(0xFFFFE000)


def _ascontig(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def rz(x):
    x = _ascontig(x)
    return (x.view(np.uint32) & MASK).view(np.float32)


def ulp_half(x):
    x = _ascontig(x)
    u = x.view(np.uint32) & np.uint32(0x7F800000)
    u = np.maximum(u, np.uint32(11 << 23)) - np.uint32(11 << 23)
    return u.view(np.float32)


C_HAT = float(rz(np.array([C_FP32], np.float32))[0])
A_HAT = C_HAT * float(np.log(2.0))
LAM = float(C_FP32) / C_HAT


def load_f16(p, sh):
    return np.fromfile(p, dtype=np.float16).reshape(sh)


def load_f32(p, sh):
    return np.fromfile(p, dtype=np.float32).reshape(sh)


VARIANTS_REPRO = ["C_simt_all", "D_mma_all", "D_mixed_12_4", "Dc1_mixed", "Dc1_mma_all"]
VARIANTS_CAND = ["S1_shift_rz", "S2_shift_lam", "S2_shift_lam_allmma",
                 "S3_shift_lam_rn", "S3_shift_lam_rn_allmma"]
DUMP_OF = {"C_simt_all": "C", "D_mixed_12_4": "D", "Dc1_mixed": "Dc1", "D_mma_all": "D"}


def run_case(cell_dir, pre, tag, causal, batch):
    q = load_f16(os.path.join(cell_dir, "q.bin"), (batch, 1024, 12, 64))
    k = load_f16(os.path.join(cell_dir, "k.bin"), (batch, 1024, 12, 64))
    dumps = {}
    for v in ("C", "D", "Dc1"):
        p = os.path.join(cell_dir, "%s_%s_lse.bin" % (pre, v))
        if os.path.exists(p):
            dumps[v] = load_f32(p, (batch, 12, 1024)).astype(np.float64)
    idx = np.arange(1024)
    valid = (idx[None, :] <= idx[:, None]) if causal else np.ones((1024, 1024), bool)
    colidx = np.arange(1024)
    blk = colidx // 128
    within = colidx % 128
    mma_mix = ((blk == 0) & (within < 96)) | ((blk >= 1) & (within < 32))
    all_mma = np.ones(1024, bool)

    acc = defaultdict(lambda: {"max_vs_exact": 0.0, "max_vs_dump": 0.0})
    lin = defaultdict(lambda: {"absmax": 0.0, "rel": 0.0, "n": 0})
    corr = []
    max_abs_s = 0.0

    for b in range(batch):
        qb = q[b].astype(np.float64).transpose(1, 0, 2)      # (H,S,D)
        kb = k[b].astype(np.float64).transpose(1, 0, 2)
        s64 = np.matmul(qb, kb.transpose(0, 2, 1))           # (H,S,S) fp64, BLAS
        s32 = s64.astype(np.float32)
        max_abs_s = max(max_abs_s, float(np.max(np.abs(s32))))
        m32 = np.where(valid, s32, np.float32(-np.inf)).max(-1)          # (H,S)
        md = m32.astype(np.float64)
        mcol = m32[..., None]

        z = np.where(valid, s64 * np.float64(A), -np.inf)
        mx = np.max(np.where(np.isfinite(z), z, -np.inf), -1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        exact = (mx[..., 0] + np.log(np.sum(np.exp(z - mx), -1)))

        def lse(e32, mask):
            e = np.where(valid, e32.astype(np.float64), -np.inf)
            p = np.where(valid, np.exp2(e), 0.0)
            tot = np.sum(p, -1)
            return md * np.float64(A) + np.log(np.where(tot > 0, tot, 1.0))

        e_mma_full = (np.float32(C_HAT) * rz(s32) - mcol * C_FP32)
        e_simt = (s32 * C_FP32 - mcol * C_FP32)
        e_simt_hat = (s32 * np.float32(C_HAT) - mcol * np.float32(C_HAT))
        rzs = rz(s32)
        lo = (s32 - rzs)
        e_dc1 = (np.float32(C_HAT) * rzs + np.float32(C_HAT) * rz(lo) - mcol * np.float32(C_HAT))
        x_lam = (np.float32(LAM) * (s32 - mcol))
        x_lam_d = (x_lam + ulp_half(x_lam))

        cand = {
            "C_simt_all": lse(e_simt, valid),
            "D_mma_all": lse(np.where(all_mma, e_mma_full, e_simt), valid),
            "D_mixed_12_4": lse(np.where(mma_mix, e_mma_full, e_simt), valid),
            "Dc1_mixed": lse(np.where(mma_mix, e_dc1, e_simt_hat), valid),
            "Dc1_mma_all": lse(np.where(all_mma, e_dc1, e_simt_hat), valid),
            "S1_shift_rz": lse(np.where(mma_mix, np.float32(C_HAT) * rz(s32 - mcol), e_simt), valid),
            "S2_shift_lam": lse(np.where(mma_mix, np.float32(C_HAT) * rz(x_lam), e_simt), valid),
            "S2_shift_lam_allmma": lse(np.float32(C_HAT) * rz(x_lam), valid),
            "S3_shift_lam_rn": lse(np.where(mma_mix, np.float32(C_HAT) * rz(x_lam_d), e_simt), valid),
            "S3_shift_lam_rn_allmma": lse(np.float32(C_HAT) * rz(x_lam_d), valid),
        }
        for name, l in cand.items():
            err = l - exact
            acc[name]["max_vs_exact"] = max(acc[name]["max_vs_exact"], float(np.max(np.abs(err))))
            dv = DUMP_OF.get(name)
            if dv in dumps:
                acc[name]["max_vs_dump"] = max(acc[name]["max_vs_dump"],
                                               float(np.max(np.abs(l - dumps[dv][b]))))

        # first-order decomposition on the exact distribution
        p = np.where(valid, np.exp(z - mx), 0.0)
        p = p / np.maximum(np.sum(p, -1, keepdims=True), 1e-300)
        ep_sm = np.sum(p * (s64 - md[..., None]), -1)                 # E_p[s-m]
        for name, ds in (("D_mixed_12_4", np.where(mma_mix, rzs - s32, 0.0)),
                         ("Dc1_mixed", np.where(mma_mix, (rzs - s32) + rz(lo), 0.0))):
            ep_ds = np.sum(p * ds.astype(np.float64), -1)
            pred = (A_HAT - float(A)) * ep_sm + A_HAT * ep_ds
            actual = cand[name] - exact
            d = np.abs(pred - actual)
            lin[name]["absmax"] = max(lin[name]["absmax"], float(np.max(d)))
            lin[name]["absmax_actual"] = max(lin[name].get("absmax_actual", 0.0),
                                             float(np.max(np.abs(actual))))
        if b == 0:
            err = cand["D_mixed_12_4"] - exact
            corr.append((np.abs(md).ravel(), err.ravel()))
        del s64, s32
    out = {"batch": batch}
    for name in list(acc):
        out[name] = acc[name]
    out["linear_check"] = {k: v for k, v in lin.items()}
    out["max_abs_raw_score"] = max_abs_s
    am = np.concatenate([c[0] for c in corr])
    er = np.concatenate([c[1] for c in corr])
    keep = np.isfinite(am) & np.isfinite(er)
    out["corr_err_vs_absmax"] = float(np.corrcoef(am[keep], er[keep])[0, 1])
    out["lstsq_slope"] = float(np.polyfit(am[keep], er[keep], 1)[0])
    out["pred_slope_-a_hat_2^-11"] = float(-A_HAT * 2 ** -11)
    return out


def main():
    base = ("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere/oppscreen/cells")
    cases = [("X1X2", "X1", "causal", True, 1),
             ("X1X2", "X2", "noncausal", False, 1),
             ("X3X4", "X3", "causal", True, 4),
             ("X3X4", "X4", "noncausal", False, 4)]
    res = {"constants": {"a": float(A), "c_fp32": float(C_FP32), "c_hat": C_HAT,
                         "a_hat": A_HAT, "theta": A_HAT / float(A),
                         "lambda": LAM, "a_hat_minus_a": A_HAT - float(A),
                         "pred_slope": float(-A_HAT * 2 ** -11)},
           "cases": {}}
    for cell, pre, tag, causal, batch in cases:
        r = run_case(os.path.join(base, cell), pre, tag, causal, batch)
        res["cases"]["%s_%s" % (pre, tag)] = r
        print(json.dumps({"%s_%s" % (pre, tag): r}, indent=1, sort_keys=True), flush=True)
    out = sys.argv[1] if len(sys.argv) > 1 else "model_pipeline.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print("WROTE", out)


if __name__ == "__main__":
    main()
