#!/usr/bin/env python3
"""穿插复测的稳健性统计：含/不含被标记的异常轮。

标记依据（事前写定）：同一轮内多个 (候选, 形状) 的配对比值同时偏离其自身历史中心，
且方向不一致（例如 h128-r8-r8 s=16384 在该轮由 -3.7% 变为 +4.4%），即视为该轮受
环境扰动。不静默删除，而是两套结果并列报告。
"""
import csv
import os
import random
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGGED = [4]          # 被标记的轮次
FOCUS = [256, 1024, 4096, 16384]


def boot_ci(vals, n=4000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median([rng.choice(vals) for _ in vals]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main() -> int:
    rows = list(csv.DictReader(open(os.path.join(HERE, "retest_matrix.csv"))))
    print(f"标记为异常的轮次: {FLAGGED}")
    print(f"{'candidate':20s} {'hdim':>4s} {'shape':>6s} | "
          f"{'全部9轮 中位[95%CI]':>26s} | {'剔除异常轮 中位[95%CI]':>26s} | 判定")
    for r in rows:
        vals = [float(r[f"r{i}"]) for i in range(1, 10)]
        keep = [float(r[f"r{i}"]) for i in range(1, 10) if i not in FLAGGED]
        m1, (l1, h1) = statistics.median(vals), boot_ci(vals)
        m2, (l2, h2) = statistics.median(keep), boot_ci(keep)
        same_sign = (m1 > 0) == (m2 > 0)
        robust = same_sign and not (l2 < 0 < h2) and not (l1 < 0 < h1)
        verdict = "稳健" if robust else ("符号一致但含0" if same_sign else "符号翻转")
        print(f"{r['candidate']:20s} {r['hdim']:>4s} {r['seqlen']:>6s} | "
              f"{m1:9.2f} [{l1:6.2f},{h1:6.2f}] | {m2:9.2f} [{l2:6.2f},{h2:6.2f}] | {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
