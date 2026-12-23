#!/usr/bin/env python3
"""离线复算 d=64 局部扫描：从 raw_runs.csv 重新推导配对比值与置信区间。

原始层只有 raw_runs.csv（171 次运行的逐形状耗时 + 执行顺序 + 环境采样）；
paired_ratios.csv 与 summary.csv 都是派生结果，本脚本用于证明它们可被完整复原。

规则（与远端执行版一致）
    ratio = t_cand / ((t_base_before + t_base_after) / 2)
    time_reduction = (1 - ratio) * 100
    区间：对 time_reduction 做 4000 次 bootstrap 取中位数，取 2.5%/97.5% 分位
"""
import csv
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FOCUS = [256, 1024, 4096, 16384]


def boot_ci(vals, n=4000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median([rng.choice(vals) for _ in vals]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main() -> int:
    with open(os.path.join(HERE, "raw_runs.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("raw_runs: %d 次运行" % len(rows))
    idx = {(int(r["round"]), int(r["seq"])): r for r in rows}

    paired = []
    for r in rows:
        if r["kind"] != "cand":
            continue
        rnd, seq = int(r["round"]), int(r["seq"])
        before, after = idx.get((rnd, seq - 1)), idx.get((rnd, seq + 1))
        if before is None or after is None:
            sys.exit("缺少相邻基线: round=%d seq=%d" % (rnd, seq))
        if before["kind"] != "base" or after["kind"] != "base":
            sys.exit("相邻不是基线: round=%d seq=%d" % (rnd, seq))
        if before["hdim"] != r["hdim"] or after["hdim"] != r["hdim"]:
            sys.exit("相邻基线 hdim 不符: round=%d seq=%d" % (rnd, seq))
        for s in FOCUS:
            k = "s%d" % s
            lb = (float(before[k]) + float(after[k])) / 2
            paired.append({"round": rnd, "tag": r["tag"], "seqlen": s,
                           "ratio": float(r[k]) / lb})
    print("派生配对: %d 条" % len(paired))

    with open(os.path.join(HERE, "summary.csv"), encoding="utf-8") as f:
        ref = list(csv.DictReader(f))
    refmap = {(r["candidate"], int(r["seqlen"])): r for r in ref}

    print("\n%-20s %6s | %9s %9s | %18s %18s | 一致"
          % ("candidate", "shape", "复算中位", "存档中位", "复算区间", "存档区间"))
    bad = 0
    for tag in sorted({p["tag"] for p in paired}):
        for s in FOCUS:
            vals = [p["ratio"] for p in paired if p["tag"] == tag and p["seqlen"] == s]
            red = sorted((1 - v) * 100 for v in vals)
            med = statistics.median(red)
            lo, hi = boot_ci(red)
            r = refmap.get((tag, s))
            if r is None:
                print("  %s s=%d 存档缺失" % (tag, s))
                bad += 1
                continue
            dm = abs(med - float(r["median_pct"]))
            dl = abs(lo - float(r["ci_lo"]))
            dh = abs(hi - float(r["ci_hi"]))
            # 容差 = summary.csv 的显示精度（2 位小数）以内。
            # raw_runs.csv 的耗时只存 5 位小数，全精度重算会出现 0.01pp 级的舍入差。
            ok = dm <= 0.015 and dl <= 0.015 and dh <= 0.015
            if not ok:
                bad += 1
            print("%-20s %6d | %8.2f%% %8.2f%% | [%6.2f,%6.2f] [%6.2f,%6.2f] | %s"
                  % (tag, s, med, float(r["median_pct"]), lo, hi,
                     float(r["ci_lo"]), float(r["ci_hi"]), "OK" if ok else "MISMATCH"))

    print("\n不一致项: %d/%d" % (bad, len(refmap)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
