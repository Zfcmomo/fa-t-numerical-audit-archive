"""生成两个确定性数值反例，并计算三类预期值（**在跑卡之前固定，事后不得修改**）：

  1. exact  —— float64 精确 attention（真正的数学答案）
  2. shared —— 共享 16 行 max 的 FP32 路径仿真（含 FP32/FTZ 下溢、分母 FP32 累加、
               P 转 FP16 的舍入、FP16 PV 累积、以及 sum==0 时 inv_sum=1 的本地特例）
  3. rowwise —— 逐行 max 的 FP32 路径仿真（四格解耦中“安全”一格的预期）

输入由 gen_inputs.py 生成（纯标准库，本地/远端逐字节一致）。

输出
----
inputs/*.bin         float16 小端，(batch, seqlen, nheads, headdim) 连续
inputs/*.npy         三类预期
inputs/expectations.json  哈希、逐 head 预期、失败行集合
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_inputs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "inputs")

B, S, H, D = gen_inputs.B, gen_inputs.S, gen_inputs.H, gen_inputs.D
SCALE = gen_inputs.SCALE
M_LOG2E = 1.4426950408889634
FP32_MIN_DENORM = np.float32(1.401298464324817e-45)


def load_inputs():
    arrs = []
    for name in ("q", "k", "v"):
        path = os.path.join(OUT_DIR, "qkv_%s_h64_s1024_b1_hd4.bin" % name)
        raw = np.fromfile(path, dtype=np.float16)
        arrs.append(raw.reshape(B, S, H, D))
    return tuple(arrs)


def exact_reference(q, k, v):
    ref = np.zeros((B, S, H, D), dtype=np.float64)
    for h in range(H):
        qq = q[:, :, h, :].astype(np.float64)
        kk = k[:, :, h, :].astype(np.float64)
        vv = v[:, :, h, :].astype(np.float64)
        s = (qq @ kk.transpose(0, 2, 1)) * SCALE
        s = s - s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        ref[:, :, h, :] = (p / p.sum(axis=-1, keepdims=True)) @ vv
    return ref


def kernel_model(q, k, v, rowwise):
    out = np.zeros((B, S, H, D), dtype=np.float64)
    lse = np.zeros((B, S, H), dtype=np.float64)
    diag = {"row_sum_zero": 0, "p_fp16_all_zero_but_sum_pos": 0, "lse_inf": 0, "rows": {}}
    for h in range(H):
        b = 0
        qq = q[b, :, h, :].astype(np.float64)
        kk = k[b, :, h, :].astype(np.float64)
        vv = v[b, :, h, :].astype(np.float64)
        s = (qq @ kk.T) * SCALE
        for r0 in range(0, S, 16):
            blk = s[r0:r0 + 16]
            h_shared = blk.max()
            for r in range(r0, min(r0 + 16, S)):
                shift = s[r].max() if rowwise else h_shared
                arg = (s[r] - shift) * M_LOG2E
                with np.errstate(under="ignore"):
                    p32 = np.exp2(arg.astype(np.float32))
                p32 = np.where(p32 < FP32_MIN_DENORM, np.float32(0.0), p32)
                row_sum = np.float32(0.0)
                for j in range(S):
                    row_sum = np.float32(row_sum + p32[j])
                if row_sum == 0.0:
                    diag["row_sum_zero"] += 1
                    diag["lse_inf"] += 1
                    inv_sum = np.float32(1.0)
                    lse[b, r, h] = np.inf
                else:
                    inv_sum = np.float32(1.0) / row_sum
                    # 内核：lse = row_max(原始未缩放) * softmax_scale + log(sum)
                    # 这里的 shift 已是缩放后的 logit，故直接加 log(sum)
                    lse[b, r, h] = shift + np.log(float(row_sum))
                with np.errstate(over="ignore"):
                    p16 = p32.astype(np.float16)
                if int((p32 > 0).sum()) > 0 and int((p16 > 0).sum()) == 0:
                    diag["p_fp16_all_zero_but_sum_pos"] += 1
                u = p16.astype(np.float64) @ vv.astype(np.float16).astype(np.float64)
                out[b, r, h, :] = u * float(inv_sum)
    return out, lse, diag


CASE_DESC = {
    0: "CE1 Q=4@r%16==0 else 0 | K=4 | V=1 | 精确输出应恒为 1.0",
    1: "CE2 Q=1.5@r%16==0 else 0 | K=1.5 | V=1 | 精确输出应恒为 1.0",
    2: "CTRL-a Q=0 | K=4 | V=1 | 精确输出应恒为 1.0",
    3: "CTRL-b Q,K~LCG[-1,1) | V=1 | 精确输出应恒为 1.0",
}


def main():
    digest, _ = gen_inputs.write_to(OUT_DIR)
    q, k, v = load_inputs()

    ref = exact_reference(q, k, v)
    pred_shared, lse_shared, diag_shared = kernel_model(q, k, v, rowwise=False)
    pred_row, lse_row, diag_row = kernel_model(q, k, v, rowwise=True)

    per_head = {}
    for h in range(H):
        e_s = np.abs(pred_shared[0, :, h, :] - ref[0, :, h, :])
        e_r = np.abs(pred_row[0, :, h, :] - ref[0, :, h, :])
        bad_s = [int(r) for r in np.where(e_s.max(axis=1) > 1e-3)[0]]
        bad_r = [int(r) for r in np.where(e_r.max(axis=1) > 1e-3)[0]]
        per_head[h] = {
            "case": CASE_DESC[h],
            "exact_output_values": sorted({round(float(x), 9) for x in ref[0, :, h, :].ravel()}),
            "shared_model": {
                "max_abs_err": float(e_s.max()),
                "bad_row_count": len(bad_s),
                "bad_row_first20": bad_s[:20],
                "lse_inf_row_count": int(np.isinf(lse_shared[0, :, h]).sum()),
                "lse_finite_min": (float(np.min(lse_shared[0, :, h][np.isfinite(lse_shared[0, :, h])]))
                                   if np.isfinite(lse_shared[0, :, h]).any() else None),
            },
            "rowwise_model": {
                "max_abs_err": float(e_r.max()),
                "bad_row_count": len(bad_r),
            },
        }

    meta = {
        "status": "预登记：本文件在跑卡之前生成；GPU 输出回来后只做比对，不修改预期",
        "generated_by": "make_counterexample_inputs.py + gen_inputs.py",
        "shape": {"batch": B, "seqlen": S, "nheads": H, "headdim": D, "causal": False},
        "softmax_scale": SCALE,
        "constants_fp16_exact": True,
        "input_sha256": digest,
        "per_head": per_head,
        "model_diagnostics": {
            "shared_max_model": {kk: vv for kk, vv in diag_shared.items() if kk != "rows"},
            "rowwise_model": {kk: vv for kk, vv in diag_row.items() if kk != "rows"},
        },
        "predicted_bad_rows_h0_h1": [r for r in range(S) if r % 16 != 0],
    }
    np.save(os.path.join(OUT_DIR, "exact_reference.npy"), ref)
    np.save(os.path.join(OUT_DIR, "predict_shared_max.npy"), pred_shared)
    np.save(os.path.join(OUT_DIR, "predict_rowwise_max.npy"), pred_row)
    np.save(os.path.join(OUT_DIR, "predict_shared_lse.npy"), lse_shared)
    np.save(os.path.join(OUT_DIR, "predict_rowwise_lse.npy"), lse_row)
    with open(os.path.join(OUT_DIR, "expectations.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("=== 输入哈希 (sha256) ===")
    for name in ("q", "k", "v"):
        print("  %-2s %s" % (name, digest[name]))
    print("\n=== 逐 head 预期 ===")
    print("%-5s %-52s %13s %7s %13s %7s" % ("head", "case", "shared maxerr", "bad行", "rowwise maxerr", "bad行"))
    for h in range(H):
        d = per_head[h]
        print("%-5d %-52s %13.4e %7d %13.4e %7d" % (
            h, d["case"], d["shared_model"]["max_abs_err"], d["shared_model"]["bad_row_count"],
            d["rowwise_model"]["max_abs_err"], d["rowwise_model"]["bad_row_count"]))
    print("\n共享模型诊断:", meta["model_diagnostics"]["shared_max_model"])
    print("逐行模型诊断:", meta["model_diagnostics"]["rowwise_model"])
    print("\n预测失败行数 (head0/head1):", len(meta["predicted_bad_rows_h0_h1"]))


if __name__ == "__main__":
    main()
