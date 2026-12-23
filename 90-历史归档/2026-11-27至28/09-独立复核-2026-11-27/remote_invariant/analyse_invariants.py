"""分析反例 harness 的输出（纯标准库，远端无 numpy）。

判据来自预登记（02-实验设计/ANALYSIS-预登记-反例与逐行max四格-2026-11-27.md）：
  所有 4 个 head 的精确答案都恒为 1.0（V 为常数 1、softmax 权重和为 1）。
  故 |O - 1.0| > 1e-3 即为语义崩坏，不是精度问题。

输出 summary.json（紧凑），供本地用 numpy 复核。
"""
import array
import json
import os
import sys

B, S, H, D = 1, 1024, 4, 64
TOL_SEMANTIC = 1e-3   # head 0/1：语义崩坏阈值
TOL_NUMERIC = 5e-3    # head 2/3：一般精度预算


def load_f32(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def analyse(tag, out_path, lse_path):
    out = load_f32(out_path)
    lse = load_f32(lse_path)
    if len(out) != B * S * H * D:
        return {"tag": tag, "error": "out size %d != %d" % (len(out), B * S * H * D), "ok": False}
    if len(lse) != B * H * S:
        return {"tag": tag, "error": "lse size %d != %d" % (len(lse), B * H * S), "ok": False}

    heads = {}
    for h in range(H):
        bad_rows = []
        zero_rows = []
        max_err = 0.0
        worst_row = -1
        for r in range(S):
            base = (r * H + h) * D
            row_max = 0.0
            all_zero = True
            for d in range(D):
                v = out[base + d]
                dv = abs(v - 1.0)
                if dv > row_max:
                    row_max = dv
                if v != 0.0:
                    all_zero = False
            if row_max > max_err:
                max_err = row_max
                worst_row = r
            if row_max > TOL_SEMANTIC:
                bad_rows.append(r)
            if all_zero:
                zero_rows.append(r)
        lse_vals = lse[h * S:(h + 1) * S]
        lse_inf_rows = [r for r in range(S) if lse_vals[r] == float("inf") or lse_vals[r] != lse_vals[r]]
        lse_finite = [lse_vals[r] for r in range(S) if r not in set(lse_inf_rows)]
        heads[h] = {
            "max_abs_err_vs_1": max_err,
            "worst_row": worst_row,
            "bad_row_count": len(bad_rows),
            "bad_rows": bad_rows,
            "all_zero_row_count": len(zero_rows),
            "all_zero_rows_first20": zero_rows[:20],
            "lse_inf_row_count": len(lse_inf_rows),
            "lse_inf_rows_first20": lse_inf_rows[:20],
            "lse_finite_min": min(lse_finite) if lse_finite else None,
            "lse_finite_max": max(lse_finite) if lse_finite else None,
        }

    # 预登记判据：head0/1 出现坏行即失败；head2/3 必须在一般精度预算内
    fails = []
    for h in (0, 1):
        if heads[h]["bad_row_count"] > 0:
            fails.append("head%d: %d 行 |O-1|>%.0e（语义崩坏）" % (h, heads[h]["bad_row_count"], TOL_SEMANTIC))
    for h in (2, 3):
        if heads[h]["max_abs_err_vs_1"] > TOL_NUMERIC:
            fails.append("head%d: max|O-1|=%.3e > %.0e" % (h, heads[h]["max_abs_err_vs_1"], TOL_NUMERIC))
    return {"tag": tag, "shape": [B, S, H, D], "heads": heads, "fails": fails, "ok": len(fails) == 0}


def main():
    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    tags = sys.argv[1:]
    if not tags:
        tags = sorted(f[:-8] for f in os.listdir(res_dir) if f.endswith("_out.bin"))
    if not tags:
        print("no *_out.bin found in %s" % res_dir)
        return 1
    all_res = []
    for tag in tags:
        out_path = os.path.join(res_dir, tag + "_out.bin")
        lse_path = os.path.join(res_dir, tag + "_lse.bin")
        missing = [p for p in (out_path, lse_path) if not os.path.exists(p)]
        if missing:
            all_res.append({"tag": tag, "ok": False,
                            "error": "缺失输出文件: %s" % ", ".join(os.path.basename(m) for m in missing)})
            continue
        all_res.append(analyse(tag, out_path, lse_path))

    summary = {
        "criteria": {"tol_semantic_head01": TOL_SEMANTIC, "tol_numeric_head23": TOL_NUMERIC,
                     "note": "精确答案恒为 1.0；head0/1 出现坏行即失败"},
        "variants": all_res,
        "all_ok": all(v.get("ok") for v in all_res),
    }
    with open(os.path.join(res_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    for v in all_res:
        print("=== %s ===" % v["tag"])
        if v.get("error"):
            print("  ERROR:", v["error"])
            continue
        for h in range(H):
            hd = v["heads"][h]
            print("  head%d bad_rows=%-4d maxerr=%.4e allzero_rows=%-4d lse_inf=%-4d lse_finite=[%s]"
                  % (h, hd["bad_row_count"], hd["max_abs_err_vs_1"], hd["all_zero_row_count"],
                     hd["lse_inf_row_count"],
                     "%.4f..%.4f" % (hd["lse_finite_min"], hd["lse_finite_max"]) if hd["lse_finite_min"] is not None else "-"))
        print("  ok=%s fails=%s" % (v["ok"], v["fails"]))
    print("\nALL_OK =", summary["all_ok"], "->", os.path.join(res_dir, "summary.json"))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
