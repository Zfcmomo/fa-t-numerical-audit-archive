#!/usr/bin/env python3
"""Online, block-faithful model of the v5 causal kernel score path, with full O/LSE.

From src/flash_fwd_kernel.h (1rowblock, causal):
  n_block_max = m_block + 1 ; n_block = n_block_max - 1 ; for (; n_block >= n_block_min; --n_block)
  => blocks are processed DESCENDING (diagonal block first); the running max is thus
     raised late or never, and the rescale fires when it rises.
Per block, after the max update:
  m_new = max(m_cur, max over valid columns)      (only rows with i//128 >= blk take part)
  if not first: row_sum *= exp2f((m_cur-m_new)*c) ; acc_o *= same      (fp32)
  e     = variant exponent using m_new
  p     = exp2f(e), masked columns 0
  row_sum += sum(p)   (fp32)          acc_o += fp16(p) @ V_block
Final: lse = fl32(m*a) + log(row_sum) ; O = acc_o / row_sum

VARIANTS (a=0.125, c=a*log2e fp32, c_hat=RZ_tf32(c), lam=c/c_hat fp32)
  C    all SIMT : e = fl32(s*c - fl32(m*c))
  D    mixed    : e = c_hat*RZ(s)            - fl32(m*c)
  Dc1  mixed    : e = c_hat*RZ(s)+c_hat*RZ(s-RZ(s)) - fl32(m*c_hat) ; SIMT cols use c_hat
  S1   mixed    : x = fl32(s-m) ;             e = c_hat*RZ(x)
  S2   mixed    : x = fl32(fma(s,lam,-fl32(lam*m))) ; e = c_hat*RZ(x)
MMA columns: blk 0 -> cols 0..95 ; blk >= 1 -> cols 0..31  (simt_first=false)
"""
import json
import os
import sys

import numpy as np

np.seterr(all="ignore")
A = np.float32(0.125)
C = np.float32(np.float64(A) * np.float64(1.4426950408889634))
MASK = np.uint32(0xFFFFE000)


def rz(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    return (x.view(np.uint32) & MASK).view(np.float32)


CH = float(rz(np.array([C], np.float32))[0])
LAM = np.float32(float(C) / CH)
MMA_R1, MMA_R2 = 12, 4
VARIANTS = ("C", "D", "Dc1", "S1", "S2")


def mma_mask(blk):
    k = MMA_R1 if blk == 0 else MMA_R2
    mk = np.zeros(128, bool)
    mk[:8 * k] = True
    return mk


def exp_block(vn, sb, mrow):
    """sb (H,S,128) fp32; mrow (H,S,1) fp32 current max."""
    if vn == "C":
        return (sb * C - mrow * C)
    if vn == "D":
        return (np.float64(CH) * rz(sb) - np.float64(mrow * C)).astype(np.float32)
    if vn == "Dc1":
        return (np.float64(CH) * rz(sb) + np.float64(CH) * rz(sb - rz(sb))
                - np.float64(mrow * CH)).astype(np.float32)
    if vn == "S1":
        return (np.float64(CH) * rz(sb - mrow)).astype(np.float32)
    if vn == "S2":
        off = (-(LAM * mrow)).astype(np.float32)
        x = (sb.astype(np.float64) * np.float64(LAM) + off.astype(np.float64)).astype(np.float32)
        return (np.float64(CH) * rz(x)).astype(np.float32)
    raise ValueError(vn)


def exp_simt_of(vn, sb, mrow):
    if vn == "Dc1":
        return (np.float64(CH) * sb.astype(np.float64)
                - np.float64(CH) * mrow.astype(np.float64)).astype(np.float32)
    return (sb * C - mrow * C)


def run_online(vn, s32, valid, vb):
    H, S, _ = s32.shape
    D = vb.shape[2]
    row_sum = np.zeros((H, S), np.float32)
    m_cur = np.full((H, S), -np.inf)
    acc_o = np.zeros((H, S, D), np.float64)
    msb = np.arange(S) // 128
    cres = float(CH) if vn == "Dc1" else float(C)
    for blk in range(S // 128 - 1, -1, -1):
        active = valid.all(1) | (msb >= blk)
        c0, c1 = blk * 128, (blk + 1) * 128
        vt = np.broadcast_to(valid[:, c0:c1], (H, S, c1 - c0)) if valid.shape[0] == S else valid[:, c0:c1]
        sb = s32[:, :, c0:c1]
        blkmax = np.where(valid[:, c0:c1][None], sb, np.float32(-np.inf)).max(-1)
        m_new = np.maximum(m_cur, blkmax.astype(np.float64))
        first = ~np.isfinite(m_cur)
        fac = np.where(first, 1.0, np.exp2((m_cur - m_new) * cres))
        fac = np.where(np.isfinite(fac), fac, 1.0)
        fac = np.where(active[None, :], fac, 1.0)
        row_sum = (row_sum.astype(np.float64) * fac).astype(np.float32)
        acc_o *= fac[..., None]
        m_cur = np.where(active[None, :], m_new, m_cur)
        mrow = m_cur[..., None].astype(np.float32)
        mm = mma_mask(blk)[None, None, :]
        e = np.where(mm, exp_block(vn, sb, mrow), exp_simt_of(vn, sb, mrow))
        p = np.where(valid[:, c0:c1][None], np.exp2(e.astype(np.float64)), 0.0) * active[None, :, None]
        row_sum = (row_sum.astype(np.float64) + p.sum(-1)).astype(np.float32)
        acc_o += np.matmul(p.astype(np.float16).astype(np.float64), vb[:, c0:c1, :])
    lse = m_cur * np.float64(A) + np.log(row_sum.astype(np.float64))
    return lse, acc_o / row_sum.astype(np.float64)[..., None]


def reference(s64, valid, vb):
    z = np.where(valid[None], s64 * np.float64(A), -np.inf)
    mx = np.max(np.where(np.isfinite(z), z, -np.inf), -1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    p = np.where(valid[None], np.exp(z - mx), 0.0)
    tot = p.sum(-1, keepdims=True)
    return mx[..., 0] + np.log(tot[..., 0]), np.matmul(p, vb) / tot


BASE = ("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
        "flashattention-t/ampere/oppscreen/cells")
CASES = [("X1X2", "X1", True, 1), ("X1X2", "X2", False, 1),
         ("X3X4", "X3", True, 4), ("X3X4", "X4", False, 4)]


def cell_run(cell, batch, causal):
    q = np.fromfile(os.path.join(BASE, cell, "q.bin"), np.float16).reshape(batch, 1024, 12, 64)
    k = np.fromfile(os.path.join(BASE, cell, "k.bin"), np.float16).reshape(batch, 1024, 12, 64)
    v = np.fromfile(os.path.join(BASE, cell, "v.bin"), np.float16).reshape(batch, 1024, 12, 64)
    idx = np.arange(1024)
    valid = (idx[None, :] <= idx[:, None]) if causal else np.ones((1024, 1024), bool)
    res = {x: {"lse_max_abs": 0.0, "lse_n_over_gate": 0, "n_rows": 0,
               "lse_head_relL2_max": 0.0, "o_max_abs": 0.0, "o_head_relL2_max": 0.0}
           for x in VARIANTS}
    for b in range(batch):
        qb = q[b].astype(np.float64).transpose(1, 0, 2)
        kb = k[b].astype(np.float64).transpose(1, 0, 2)
        vb = v[b].astype(np.float64).transpose(1, 0, 2)      # (H,S,D)
        s64 = np.matmul(qb, kb.transpose(0, 2, 1))
        s32 = s64.astype(np.float32)
        ref_lse, ref_o = reference(s64, valid, vb)
        for vn in VARIANTS:
            lse, o = run_online(vn, s32, valid, vb)
            dl = np.abs(lse - ref_lse)
            do = np.abs(o - ref_o)
            rh = (np.sqrt(np.mean((lse - ref_lse) ** 2, 1))
                  / np.maximum(np.sqrt(np.mean(ref_lse ** 2, 1)), 1e-30))
            ro = (np.sqrt(np.mean((o - ref_o) ** 2, (1, 2)))
                  / np.maximum(np.sqrt(np.mean(ref_o ** 2, (1, 2))), 1e-30))
            cur = res[vn]
            cur["lse_max_abs"] = max(cur["lse_max_abs"], float(dl.max()))
            cur["o_max_abs"] = max(cur["o_max_abs"], float(do.max()))
            cur["lse_head_relL2_max"] = max(cur["lse_head_relL2_max"], float(rh.max()))
            cur["o_head_relL2_max"] = max(cur["o_head_relL2_max"], float(ro.max()))
            cur["lse_n_over_gate"] += int((dl > 1e-3).sum())
            cur["n_rows"] += int(dl.size)
        del s64, s32
    return res


def controls():
    S = 1024
    vb = np.zeros((1, S, 64))
    vb[0, :, 0] = 1.0
    valid = np.ones((S, S), bool)
    out = {}

    def one(name, s32):
        ref, refo = reference(s32[None].astype(np.float64), valid, vb)
        row = {}
        for vn in VARIANTS:
            lse, o = run_online(vn, s32[None], valid, vb)
            row[vn] = {"lse_max_abs": float(np.max(np.abs(lse[0] - ref[0]))),
                       "o_max_abs": float(np.max(np.abs(o[0] - refo[0])))}
        out[name] = row

    one("K1_zero_scores", np.zeros((S, S), np.float32))
    one("K2_const_1000_on_grid", np.full((S, S), 1000.0, np.float32))
    one("K2b_const_1000p1_off_grid", np.full((S, S), 1000.1, np.float32))
    a = np.full((S, S), 100.0, np.float32)
    a[:, :128] = 1000.0
    one("K3_max_in_last_block", a)
    c = np.full((S, S), 100.0, np.float32)
    c[:, -128:] = 1000.0
    one("K3b_max_in_first_block", c)
    d = np.full((S, S), 1024.25, np.float32)
    d[:, ::2] = np.float32(1024.0)
    one("K4_grid_boundary", d)
    e = np.full((S, S), 1000.0, np.float32)
    e[:, -128:] = 1000.25
    one("K5_late_max_rise_off_grid", e)
    return out


def main():
    out = {"constants": {"a": float(A), "c": float(C), "c_hat": CH, "lam": float(LAM),
                         "mma_r1": MMA_R1, "mma_r2": MMA_R2},
           "block_order": "descending, n_block = m_block .. 0", "cases": {}}
    out["controls"] = controls()
    print(json.dumps(out["controls"], indent=1, sort_keys=True), flush=True)
    for cell, pre, causal, batch in CASES:
        r = cell_run(cell, batch, causal)
        out["cases"]["%s_%s" % (pre, "causal" if causal else "noncausal")] = r
        print(pre, "causal" if causal else "noncausal", json.dumps(r, sort_keys=True), flush=True)
    with open("online_model.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("WROTE online_model.json")


main()
