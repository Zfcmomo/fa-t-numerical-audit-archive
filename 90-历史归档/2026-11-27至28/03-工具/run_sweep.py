#!/usr/bin/env python3
"""跑 ratio 扫描、合并结果、按形状分析。

两个关键修正（相对上一版）
--------------------------
1. **指纹按完整形状分组**：上一版的键是 (变体, headdim)，于是把同一变体 8 个不同
   seqlen 的指纹混在一起比较——不同形状的输出本来就不必相同。现在键是
   (变体, headdim, seqlen)，并且要求每个键恰好有 `reps` 条记录。
2. **不在同一批数据上既选最优又报收益**：形状级结果与"最佳固定策略/逐形状上限"
   分开输出；接近阈值时按提示做独立重复测量再确认。

指标（两者都记，不混用）
    speedup        = T_base / T_v
    time_reduction = 1 - T_v / T_base

用法
    python run_sweep.py --build build --reps 3 [--dump] [--dump-seqlen 1024]
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

FP_RE = re.compile(
    r"FINGERPRINT headdim=(\d+) seqlen=(\d+) numel=(\d+) "
    r"fp=([-\d.eE+]+) absum=([-\d.eE+]+) absmax=([-\d.eE+]+)")


def load_variants(path: Path) -> dict[str, tuple[int, int, int, int]]:
    out: dict[str, tuple[int, int, int, int]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, hd, r1, r2, mma_n = line.split()[:5]
        out[tag] = (int(hd), int(r1), int(r2), int(mma_n))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--variants", type=Path, default=Path("variants.txt"))
    ap.add_argument("--out", type=Path, default=Path("sweep_results.csv"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--dump", action="store_true",
                    help="开启逐元素落盘（体积大，建议只在试运行时开）")
    ap.add_argument("--dump-seqlen", type=int, default=1024,
                    help="落盘与正确性实验针对的 seqlen；通过 FA_DUMP_SEQLEN 传给可执行文件")
    ap.add_argument("--correctness", action="store_true",
                    help="额外跑 randn + 1/sqrt(d) 的正确性实验（与计时路径分离）")
    args = ap.parse_args()

    variants = load_variants(args.variants)
    exes = {p.name: p for p in args.build.glob("bench-*") if p.is_file() and p.suffix != ".csv"}
    missing = sorted(set(variants) - set(exes))
    if missing:
        raise SystemExit(f"缺少可执行文件 {missing[:5]}（共 {len(missing)} 个），先跑 check_variants.py")

    runs = args.build / "_runs"
    runs.mkdir(exist_ok=True)

    times: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    raw: list[dict[str, object]] = []
    # 键含 seqlen：不同形状不混比
    fps: dict[tuple[str, int, int], list[tuple[int, float, float, float, int]]] = defaultdict(list)

    rng = random.Random(args.seed)
    tags = sorted(variants)
    for rep in range(args.reps):
        order = tags[:]
        rng.shuffle(order)
        print(f"--- 第 {rep + 1}/{args.reps} 轮（顺序已随机化）---")
        for tag in order:
            env_extra = {}
            if args.dump:
                d = runs / f"{tag}.rep{rep}"
                d.mkdir(parents=True, exist_ok=True)
                env_extra["FA_DUMP_DIR"] = str(d)
                env_extra["FA_DUMP_SEQLEN"] = str(args.dump_seqlen)
                if variants[tag][1] == 0 and variants[tag][2] == 0:
                    env_extra["FA_DUMP_QKV"] = "1"      # 只有基线需要 Q/K/V 来做参考
            if args.correctness and rep == 0:
                env_extra["FA_CORRECTNESS"] = "1"
            env = {**__import__("os").environ, **env_extra}
            out_csv = runs / f"{tag}.rep{rep}.csv"
            proc = subprocess.run([str(exes[tag]), str(out_csv)],
                                  capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                raise SystemExit(f"{tag} 退出码 {proc.returncode}\n{proc.stderr[-1500:]}")

            n_fp = 0
            for m in FP_RE.finditer(proc.stderr):
                hd, sl, numel = int(m.group(1)), int(m.group(2)), int(m.group(3))
                fps[(tag, hd, sl)].append(
                    (rep, float(m.group(4)), float(m.group(5)), float(m.group(6)), numel))
                n_fp += 1
            if n_fp == 0:
                raise SystemExit(f"{tag}: 没有任何 FINGERPRINT 输出 —— 生成副本可能未注入")

            with out_csv.open() as f:
                for r in csv.DictReader(f):
                    sl, t = int(r["seqlen"]), float(r["time_ms"])
                    times[(tag, int(r["headdim"]), sl)].append(t)
                    raw.append({"rep": rep, "variant": tag, "headdim": r["headdim"],
                                "seqlen": sl, "time_ms": t})
            print(f"  {tag:22s} ok ({n_fp} 个形状)")

    # ---------------- 形状级计时 ----------------
    shape_rows = []
    for (tag, hd, sl), vals in sorted(times.items()):
        med = statistics.median(vals)
        shape_rows.append({
            "variant": tag, "headdim": hd, "seqlen": sl,
            "frac1": f"{variants[tag][1] / variants[tag][3]:.3f}",
            "frac2": f"{variants[tag][2] / variants[tag][3]:.3f}",
            "time_ms_median": f"{med:.6f}", "reps": len(vals),
            "spread_pct": f"{(max(vals) - min(vals)) / med * 100:.3f}",
        })

    base_tag = {hd: next(t for t, v in variants.items()
                         if v[0] == hd and v[1] == 0 and v[2] == 0)
                for hd in {v[0] for v in variants.values()}}
    base = {(hd, sl): statistics.median(v) for (t, hd, sl), v in times.items()
            if t == base_tag[hd]}

    for r in shape_rows:
        t0 = base[(r["headdim"], r["seqlen"])]
        tv = float(r["time_ms_median"])
        r["speedup"] = f"{t0 / tv:.4f}"
        r["time_reduction_pct"] = f"{(1 - tv / t0) * 100:.3f}"

    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(shape_rows[0].keys()))
        w.writeheader()
        w.writerows(shape_rows)
    with args.out.with_name(args.out.stem + "_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rep", "variant", "headdim", "seqlen", "time_ms"])
        w.writeheader()
        w.writerows(raw)
    with args.out.with_name(args.out.stem + "_fingerprints.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "headdim", "seqlen", "rep", "numel", "fp", "absum", "absmax"])
        for (tag, hd, sl), items in sorted(fps.items()):
            for rep, fp, asum, mx, numel in items:
                w.writerow([tag, hd, sl, rep, numel, f"{fp:.17e}", f"{asum:.17e}", f"{mx:.17e}"])

    # ---------------- 形状级分析 ----------------
    print(f"\n形状级结果 -> {args.out}")
    for hd in sorted({r['headdim'] for r in shape_rows}):
        rows = [r for r in shape_rows if r["headdim"] == hd]
        seqlens = sorted({r["seqlen"] for r in rows})
        print(f"\n  hdim{hd}（基线 {base_tag[hd]}）")
        print(f"    {'seqlen':>7s} {'逐形状最优':22s} {'speedup':>8s} {'省时%':>8s}")
        for sl in seqlens:
            cand = [r for r in rows if r["seqlen"] == sl]
            best = max(cand, key=lambda r: float(r["speedup"]))
            print(f"    {sl:7d} {best['variant']:22s} {best['speedup']:>8s} {best['time_reduction_pct']:>8s}")

        per_variant: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            per_variant[r["variant"]].append(float(r["speedup"]))
        fixed = sorted(per_variant.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True)
        oracle = statistics.mean(
            max(float(r["speedup"]) for r in rows if r["seqlen"] == sl) for sl in seqlens)
        bf_name, bf_vals = fixed[0]
        gap = (oracle - statistics.mean(bf_vals)) * 100
        print(f"    最佳固定策略 : {bf_name}  平均 speedup {statistics.mean(bf_vals):.4f}"
              f"  (已允许按 hdim 各选一个)")
        print(f"    逐形状上限   : 平均 speedup {oracle:.4f}   (当前候选集内)")
        print(f"    差距         : {gap:.2f} 个百分点")
        if gap < 1.0:
            print("    提示：差距 < 1pp。仅在'当前候选集/形状集合/测量精度'下表示暂未看到"
                  "值得继续投入的选择收益；要下结论需独立重复测量确认（当前数据同时用于选优与报告）。")

    spreads = [float(r["spread_pct"]) for r in shape_rows]
    bad = [r for r in shape_rows if float(r["spread_pct"]) > 1.0]
    print(f"\n重复间极差：中位 {statistics.median(spreads):.2f}%，>1% 的单元 {len(bad)}/{len(shape_rows)}")

    # 指纹完整性（缺形状 = 生成副本可能未注入）
    expected_shapes = len({k[2] for k in times})
    for (tag, hd, sl), items in fps.items():
        if len(items) != args.reps:
            print(f"  [WARN] {tag} hdim{hd} s={sl}: 指纹 {len(items)} 条，期望 {args.reps}")
    if not math.isfinite(statistics.median(spreads)):
        print("  [WARN] 极差中位数非有限")
    print(f"指纹记录：{len(fps)} 个 (变体,hdim,seqlen) 键，"
          f"每键期望 {args.reps} 条、共 {expected_shapes} 个形状")
    return 0


if __name__ == "__main__":
    sys.exit(main())
