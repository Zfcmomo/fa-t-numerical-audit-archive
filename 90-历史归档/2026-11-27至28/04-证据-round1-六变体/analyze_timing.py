#!/usr/bin/env python3
"""从存档的原始 CSV 复算计时表（不依赖远端，不依赖 GPU）。

输入: evidence/timing/bench-*.rep*.csv
输出: 控制台表格 + evidence/timing_summary.csv

口径
    speedup        = T_base / T_v
    time_reduction = 1 - T_v / T_base
基线: 每个 head dim 各自的 r=(0,0) 变体（同族，除两行 ratio 外配置完全相同）。
"""
from __future__ import annotations

import csv
import glob
import os
import statistics
import sys

SHAPES = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    files = sorted(glob.glob(os.path.join(HERE, "timing", "bench-*.rep*.csv")))
    if not files:
        print("没找到 timing/*.csv", file=sys.stderr)
        return 1

    times: dict[tuple[str, int, int], list[float]] = {}
    reps: set[str] = set()
    for f in files:
        tag = os.path.basename(f).split(".rep")[0]
        reps.add(os.path.basename(f).split(".rep")[1][:-4])
        with open(f) as fh:
            for r in csv.DictReader(fh):
                times.setdefault((tag, int(r["headdim"]), int(r["seqlen"])), []).append(
                    float(r["time_ms"]))

    tags = sorted({t for t, _, _ in times})
    base = {(h, s): statistics.median(v) for (t, h, s), v in times.items() if t.endswith("r0-r0")}

    print(f"轮数: {len(reps)}  变体: {len(tags)}  文件: {len(files)}")
    print()
    hdr = f"{'variant':20s} " + " ".join(f"{s:>9d}" for s in SHAPES)
    print(hdr + "   | time_reduction vs r0")

    rows_out = []
    spreads_over_1 = 0
    spreads_all: list[float] = []
    for tag in tags:
        hd = 64 if "h64" in tag else 128
        gains, sps = [], []
        for s in SHAPES:
            v = times[(tag, hd, s)]
            m = statistics.median(v)
            b = base[(hd, s)]
            g = (1 - m / b) * 100
            sp = (max(v) - min(v)) / m * 100
            gains.append(g)
            sps.append(sp)
            spreads_all.append(sp)
            if sp > 1.0:
                spreads_over_1 += 1
            rows_out.append({"variant": tag, "headdim": hd, "seqlen": s,
                             "median_ms": f"{m:.6f}", "reps": len(v),
                             "spread_pct": f"{sp:.3f}",
                             "time_reduction_pct": f"{g:.3f}",
                             "speedup": f"{b / m:.4f}"})
        print(f"{tag:20s} " + " ".join(f"{x:>8.2f}%" for x in gains))
        print(f"{'  └ spread':20s} " + " ".join(f"{x:>8.2f}%" for x in sps))

    total = spreads_over_1
    n_all = len(spreads_all)
    print()
    print(f"极差中位 {statistics.median(spreads_all):.2f}% / 最大 {max(spreads_all):.2f}%")
    print(f"极差 >1% 的单元: {total}/{n_all} = {total / n_all * 100:.1f}%"
          f"  (预登记 G1 门槛 20%: {'触发' if total / n_all > 0.2 else '未触发'})")

    print()
    for hd in (64, 128):
        sub = [t for t in tags if (64 if "h64" in t else 128) == hd]
        line = []
        for s in SHAPES:
            best = min(sub, key=lambda t: statistics.median(times[(t, hd, s)]))
            line.append(f"s{s}={best.replace(f'bench-h{hd}-', '')}")
        print(f"hdim{hd} 逐形状最优: " + ", ".join(line))
        per = {}
        for t in sub:
            per[t] = statistics.mean(base[(hd, s)] / statistics.median(times[(t, hd, s)])
                                     for s in SHAPES)
        fixed = max(per, key=per.get)
        oracle = statistics.mean(max(base[(hd, s)] / statistics.median(times[(t, hd, s)])
                                     for t in sub) for s in SHAPES)
        print(f"        最佳固定: {fixed.replace(f'bench-h{hd}-', '')} 平均 speedup {per[fixed]:.4f}"
              f" | 逐形状上限 {oracle:.4f} | 差距 {(oracle - per[fixed]) * 100:.2f}pp")

    out = os.path.join(HERE, "timing_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\n已写出 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
