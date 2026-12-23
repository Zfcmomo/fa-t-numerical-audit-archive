#!/usr/bin/env python3
"""Calibrated online model of the v5 causal kernel score path (v3).

Fixes over v1/v2, all requested by the independent review:
  P1a  first-processed block carries the 12/16 mask, later ones 4/16.
       Descending order => first processed block is the diagonal block (causal)
       or block 7 (non-causal); it is NOT absolute block 0.
  P1b  FP32 rounding order is reproduced per variant:
         C    : t=fl32(s*c); e=fl32(t - fl32(m*c))            (two products round)
         D    : e=fl32(exact(c_hat*RZ(s)) - fl32(m*c))        (one accumulate round)
         Dc1  : d1=fl32(exact(c_hat*RZ(s)) - fl32(m*c_hat));  e=fl32(exact(c_hat*RZ(s-RZ(s))) + d1)
         S1   : e=exact(c_hat*RZ(fl32(s-m)))
         S2   : x=fl32(exact(s*lam) - fl32(lam*m)); e=exact(c_hat*RZ(x))
       exp2f, per-block partial sums, rescale product, m*a and log all in FP32.
  P1c  controls that keep the 12/16-vs-4/16 ratio fixed while moving the max in
       time, and a causal-mask control with rows from a single query block.
  P1d  array-level residuals against the dumped C/D/Dc1 LSE (and O for C/D/Dc1).
"""
import json
import os
import sys

import numpy as np

np.seterr(all="ignore")
A = np.float32(0.125)
C = np.float32(np.float64(A) * np.float64(1.4426950408889634))
MASK = np.uint32(0xFFFFE000)
NBLK = 8
VARIANTS = ("C", "D", "Dc1", "S1", "S2")


def rz32(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    return (x.view(np.uint32) & MASK).view(np.float32)


CH32 = rz32(np.array([C], np.float32))[0]
CH = float(CH32)
LAM32 = np.float32(np.float32(C) / np.float32(CH32))
NEG_INF = np.float32(-np.inf)


def block_mask(cols, is_first):
    """(S,128) bool: 96 columns when this is the row's first processed block."""
    wide = cols < 8 * 12
    narrow = cols < 8 * 4
    return np.where(is_first[:, None], wide[None, :], narrow[None, :])


def simt_exp(sb, ms):
    """C / S1-S2 SIMT columns: t = fl32(s*c), e = fl32(t - ms)."""
    t = (sb * C).astype(np.float32)
    return (t - ms[..., None]).astype(np.float32)


def simt_exp_chat(sb, ms_hat):
    t = (sb * CH32).astype(np.float32)
    return (t - ms_hat[..., None]).astype(np.float32)


def mma_exp(vn, sb, ms, ms_hat, mrow):
    if vn == "D":
        return (np.float64(CH) * rz32(sb).astype(np.float64)
                - ms[..., None].astype(np.float64)).astype(np.float32)
    if vn == "Dc1":
        d1 = (np.float64(CH) * rz32(sb).astype(np.float64)
              - ms_hat[..., None].astype(np.float64)).astype(np.float32)
        lo = (sb - rz32(sb)).astype(np.float32)
        return (np.float64(CH) * rz32(lo).astype(np.float64)
                + d1.astype(np.float64)).astype(np.float32)
    if vn == "S1":
        x = (sb - mrow[..., None]).astype(np.float32)
        return (np.float64(CH) * rz32(x).astype(np.float64)).astype(np.float32)
    if vn == "S2":
        off = (-(LAM32 * mrow)).astype(np.float32)
        x = (sb.astype(np.float64) * np.float64(LAM32)
             + off[..., None].astype(np.float64)).astype(np.float32)
        return (np.float64(CH) * rz32(x).astype(np.float64)).astype(np.float32)
    raise ValueError(vn)


def run(vn, s32, valid, vb, causal):
    H, S, _ = s32.shape
    D = vb.shape[2]
    msb = np.arange(S) // 128
    fb = msb if causal else np.full(S, NBLK - 1)
    CRES = CH32 if vn == "Dc1" else C
    row_sum = np.zeros((H, S), np.float32)
    m_cur = np.full((H, S), NEG_INF, np.float32)
    acc_o = np.zeros((H, S, D), np.float32)
    for blk in range(NBLK - 1, -1, -1):
        active = valid.all(1) | (msb >= blk)
        c0, c1 = blk * 128, (blk + 1) * 128
        vt = valid[:, c0:c1]
        sb = s32[:, :, c0:c1]
        blkmax = np.where(vt[None], sb, NEG_INF).max(-1).astype(np.float32)
        m_new = np.maximum(m_cur, blkmax).astype(np.float32)
        first = ~np.isfinite(m_cur)
        fac = np.where(first, np.float32(1.0),
                       np.exp2((m_cur - m_new) * CRES).astype(np.float32)).astype(np.float32)
        row_sum = (row_sum * fac).astype(np.float32)
        acc_o = (acc_o * fac[..., None]).astype(np.float32)
        m_cur = np.where(active[None, :], m_new, m_cur).astype(np.float32)
        ms = (m_cur * C).astype(np.float32)
        ms_hat = (m_cur * CH32).astype(np.float32)
        is_first = (blk == fb)
        mk = block_mask(np.arange(128), is_first)
        e_mma = mma_exp(vn, sb, ms, ms_hat, m_cur) if vn != "C" else None
        e_simt = simt_exp_chat(sb, ms_hat) if vn == "Dc1" else simt_exp(sb, ms)
        e = (e_simt if e_mma is None else np.where(mk[None], e_mma, e_simt)).astype(np.float32)
        p = np.exp2(e).astype(np.float32)
        p = np.where(vt[None], p, np.float32(0)).astype(np.float32)
        p = np.where(active[None, :, None], p, np.float32(0)).astype(np.float32)
        row_sum = (row_sum + p.sum(-1, dtype=np.float32)).astype(np.float32)
        acc_o += np.matmul(p.astype(np.float16).astype(np.float32),
                           vb[:, c0:c1, :].astype(np.float32)).astype(np.float32)
    lse = ((m_cur * A).astype(np.float32) + np.log(row_sum).astype(np.float32)).astype(np.float32)
    return lse, (acc_o / row_sum[..., None]).astype(np.float32)


def reference(s64, valid, vb):
    z = np.where(valid[None], s64 * np.float64(A), -np.inf)
    mx = np.max(np.where(np.isfinite(z), z, -np.inf), -1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    p = np.where(valid[None], np.exp(z - mx), 0.0)
    tot = p.sum(-1, keepdims=True)
    return (mx[..., 0] + np.log(tot[..., 0])), (np.matmul(p, vb) / tot)


BASE = ("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
        "flashattention-t/ampere/oppscreen/cells")
CASES = [("X1X2", "X1", True, 1), ("X1X2", "X2", False, 1),
         ("X3X4", "X3", True, 4), ("X3X4", "X4", False, 4)]


def cell_run(cell, pre, causal, batch):
    q = np.fromfile(os.path.join(BASE, cell, "q.bin"), np.float16).reshape(batch, 1024, 12, 64)
    k = np.fromfile(os.path.join(BASE, cell, "k.bin"), np.float16).reshape(batch, 1024, 12, 64)
    v = np.fromfile(os.path.join(BASE, cell, "v.bin"), np.float16).reshape(batch, 1024, 12, 64)
    tag = "causal" if causal else "noncausal"
    ref_l = np.fromfile(os.path.join(BASE, cell, "ref_lse_%s.bin" % tag),
                        np.float32).reshape(batch, 12, 1024)
    ref_o = np.fromfile(os.path.join(BASE, cell, "ref_out_%s.bin" % tag),
                        np.float32).reshape(batch, 1024, 12, 64)
    idx = np.arange(1024)
    valid = (idx[None, :] <= idx[:, None]) if causal else np.ones((1024, 1024), bool)
    res = {}
    for vn in VARIANTS:
        res[vn] = {"lse_max_abs": 0.0, "lse_mean_abs": 0.0, "lse_n_over_gate": 0,
                   "n_rows": 0, "lse_head_relL2_max": 0.0,
                   "o_max_abs": 0.0, "o_head_relL2_max": 0.0,
                   "max_vs_dump": 0.0, "n_rows_dump_gt1e-4": 0,
                   "p99_vs_dump": 0.0, "corr_abs_err": 0.0, "dump_arr": []}
    for b in range(batch):
        qb = q[b].astype(np.float64).transpose(1, 0, 2)
        kb = k[b].astype(np.float64).transpose(1, 0, 2)
        vb = v[b].astype(np.float64).transpose(1, 0, 2)
        s64 = np.matmul(qb, kb.transpose(0, 2, 1))
        s32 = s64.astype(np.float32)
        rl, ro = reference(s64, valid, vb)
        for vn in VARIANTS:
            lse, o = run(vn, s32, valid, vb.astype(np.float32), causal)
            dl = np.abs(lse.astype(np.float64) - rl)
            do = np.abs(o.astype(np.float64) - ro)
            cur = res[vn]
            cur["lse_max_abs"] = max(cur["lse_max_abs"], float(dl.max()))
            cur["lse_mean_abs"] += float(dl.sum())
            cur["lse_n_over_gate"] += int((dl > 1e-3).sum())
            cur["n_rows"] += int(dl.size)
            cur["o_max_abs"] = max(cur["o_max_abs"], float(do.max()))
            rh = (np.sqrt(np.mean((lse - rl) ** 2, 1))
                  / np.maximum(np.sqrt(np.mean(rl ** 2, 1)), 1e-30))
            cur["lse_head_relL2_max"] = max(cur["lse_head_relL2_max"], float(rh.max()))
            ro_h = (np.sqrt(np.mean((o - ro) ** 2, (1, 2)))
                    / np.maximum(np.sqrt(np.mean(ro ** 2, (1, 2))), 1e-30))
            cur["o_head_relL2_max"] = max(cur["o_head_relL2_max"], float(ro_h.max()))
            dp = os.path.join(BASE, cell, "%s_%s_lse.bin" % (pre, vn))
            if os.path.exists(dp):
                dump = np.fromfile(dp, np.float32).reshape(batch, 12, 1024)[b]
                dd = np.abs(lse.astype(np.float64) - dump)
                cur["max_vs_dump"] = max(cur["max_vs_dump"], float(dd.max()))
                cur["n_rows_dump_gt1e-4"] += int((dd > 1e-4).sum())
                cur["p99_vs_dump"] = max(cur["p99_vs_dump"], float(np.percentile(dd, 99)))
                cur["dump_arr"].append((dl.ravel(),
                                        np.abs(dump.astype(np.float64) - rl).ravel()))
        del s64, s32
    for vn in VARIANTS:
        res[vn]["lse_mean_abs"] /= max(res[vn]["n_rows"], 1)
        if res[vn]["dump_arr"]:
            a = np.concatenate([x[0] for x in res[vn]["dump_arr"]])
            b = np.concatenate([x[1] for x in res[vn]["dump_arr"]])
            ok = np.isfinite(a) & np.isfinite(b)
            res[vn]["corr_abs_err"] = float(np.corrcoef(a[ok], b[ok])[0, 1])
        del res[vn]["dump_arr"]
    return res


def controls():
    S = 1024
    c0 = np.arange(0, 128)
    out = {}

    def one(name, s32, causal, rows=None):
        valid = (np.arange(S)[None, :] <= np.arange(S)[:, None]) if causal else np.ones((S, S), bool)
        vb = np.zeros((1, S, 64), np.float32)
        vb[0, :, 0] = 1.0
        ref, refo = reference(s32[None].astype(np.float64), valid, vb.astype(np.float64))
        sel = slice(None) if rows is None else rows
        row = {}
        for vn in VARIANTS:
            lse, o = run(vn, s32[None], valid, vb, causal)
            row[vn] = {"lse_max_abs": float(np.abs(lse[0][sel] - ref[0][sel]).max())}
        out[name] = row
        return row

    base = np.full((S, S), 1000.0, np.float32)
    one("C1_zero", np.zeros((S, S), np.float32), False)
    one("C2_const1000_ongrid", base.copy(), False)
    one("C2b_const1000p1", np.full((S, S), 1000.1, np.float32), False)
    g = np.full((S, S), 1024.25, np.float32)
    g[:, ::2] = np.float32(1024.0)
    one("C4_grid_boundary", g, False)
    # ratio FIXED at 4/16 (blocks 0..6 for non-causal), max moved in time
    r1 = base.copy()
    r1[:, 384:512] = np.float32(1002.25)          # block 3 = 5th processed
    one("R1_max_mid_block3", r1, False)
    r2 = base.copy()
    r2[:, 0:128] = np.float32(1002.25)            # block 0 = last processed
    one("R2_max_last_block0", r2, False)
    r3 = base.copy()
    r3[:, 128:256] = np.float32(1002.25)          # block 1 = 2nd to last
    one("R3_max_block1", r3, False)
    # causal, rows of a single query block (896..1023, first processed = block 7)
    ca = base.copy()
    ca[:, 896:] = np.float32(1002.25)             # max in the diagonal block (12/16)
    one("R4_causal_max_diag", ca, True, slice(896, 1024))
    cb = base.copy()
    cb[:, 0:128] = np.float32(1002.25)            # max in block 0 (4/16)
    one("R5_causal_max_block0", cb, True, slice(896, 1024))
    return out


def main():
    out = {"constants": {"a": float(A), "c": float(C), "c_hat": CH, "lam": float(LAM32),
                         "c_hat_times_lam": CH * float(LAM32)},
           "fixes": ["first-processed-block mask", "fp32 rounding order per variant",
                     "fp32 exp2/sums/rescale/recovery"],
           "cases": {}}
    out["controls"] = controls()
    for cell, pre, causal, batch in CASES:
        r = cell_run(cell, pre, causal, batch)
        out["cases"]["%s_%s" % (pre, "causal" if causal else "noncausal")] = r
        print(pre, "causal" if causal else "noncausal",
              json.dumps({k: {"lse": round(v["lse_max_abs"], 9),
                              "over": v["lse_n_over_gate"],
                              "dump": round(v["max_vs_dump"], 9)}
                          for k, v in r.items()}), flush=True)
    print(json.dumps({k: {v: "%.4e" % out["controls"][k][v]["lse_max_abs"] for v in VARIANTS}
                      for k in out["controls"]}, indent=1), flush=True)
    with open("online_model3.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("WROTE online_model3.json")


main()
