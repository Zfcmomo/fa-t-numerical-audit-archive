#!/usr/bin/env python3
"""构建后、跑时间前的强制闸门：确认 ratio 真的改变了代码生成。

为什么不能省
------------
`tensor_ratio` 是 `if constexpr (mma_n_idx < tensor_ratio)` 的常量。任何一环没传对
（宏被覆盖、模板未重新实例化、链接到别的目标文件），结果都会变成"所有变体跑同一份
内核、耗时几乎相同"——而这**看起来正像** "r 无影响" 的结论。本项目已经踩过一次：
split-KV 补丁静默失效，三个变体输出逐位相同却无人察觉。

检查项
------
1. 可执行文件数量 == variants.txt 声明数量（缺一个就失败，不允许静默跳过）
2. cuobjdump 对每个 exe 都能取到 SASS（空输出 = 反汇编失败，不是"0 条指令"）
3. r=(0,0) 的 TF32 MMA 数 == 0
4. 其余变体 TF32 MMA 数 > 0
5. 固定 r2 时随 r1 单调不减；固定 r1 时随 r2 单调不减
6. r>0 的取值至少有两种不同指令数（否则 ratio 没有区分出代码）

用法: python check_variants.py --build <build-dir> [--variants variants.txt]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

TF32 = "HMMA.1688.F32.TF32"
FP16 = "HMMA.16816.F32"
MUFU = "MUFU.EX2"


def load_variants(path: Path) -> dict[str, tuple[int, int, int, int]]:
    out: dict[str, tuple[int, int, int, int]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, hd, r1, r2, mma_n = line.split()[:5]
        out[tag] = (int(hd), int(r1), int(r2), int(mma_n))
    return out


def count_sass(exe: Path) -> dict[str, int] | None:
    try:
        proc = subprocess.run(["cuobjdump", "-sass", str(exe)],
                              capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("找不到 cuobjdump；用 CUOBJDUMP 环境变量指定完整路径")
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    sass = proc.stdout
    return {k: len(re.findall(p, sass)) for k, p in
            (("tf32", re.escape(TF32)), ("fp16", re.escape(FP16)), ("mufu", re.escape(MUFU)))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--variants", type=Path, default=Path("variants.txt"))
    args = ap.parse_args()

    variants = load_variants(args.variants)
    exes = {p.name: p for p in args.build.glob("bench-*") if p.is_file() and p.suffix != ".csv"}

    errors: list[str] = []
    missing = sorted(set(variants) - set(exes))
    extra = sorted(set(exes) - set(variants))
    if missing:
        errors.append(f"缺少 {len(missing)} 个可执行文件: {missing[:5]}")
    if extra:
        errors.append(f"多出未登记的文件: {extra[:5]}")
    if not exes:
        errors.append(f"{args.build} 下没有任何 bench-* 可执行文件")

    counts: dict[str, dict[str, int]] = {}
    print(f"{'variant':22s} {'hdim':>5s} {'f1':>5s} {'f2':>5s} {'TF32':>7s} {'FP16':>7s} {'MUFU':>7s}")
    for tag in sorted(variants):
        if tag not in exes:
            continue
        hd, r1, r2, mma_n = variants[tag]
        c = count_sass(exes[tag])
        if c is None:
            errors.append(f"{tag}: cuobjdump 无输出（反汇编失败，不能当作 0）")
            continue
        counts[tag] = c
        print(f"{tag:22s} {hd:5d} {r1/mma_n:5.2f} {r2/mma_n:5.2f} "
              f"{c['tf32']:7d} {c['fp16']:7d} {c['mufu']:7d}")

    base = [t for t in variants if variants[t][1] == 0 and variants[t][2] == 0]
    for t in base:
        if t in counts and counts[t]["tf32"] != 0:
            errors.append(f"{t}: r=(0,0) 应无 TF32 MMA，实测 {counts[t]['tf32']}")
    for t, c in counts.items():
        hd, r1, r2, _ = variants[t]
        if (r1 or r2) and c["tf32"] == 0:
            errors.append(f"{t}: 非零 ratio 却没有 TF32 MMA —— 该变体实际未张量化")

    # 单调性：同一 hdim 内，固定一个轴看另一个轴
    for hd in sorted({v[0] for v in variants.values()}):
        sub = {t: v for t, v in variants.items() if v[0] == hd and t in counts}
        for fixed_axis in (2, 1):  # 2: 固定 r2 扫 r1; 1: 固定 r1 扫 r2
            groups: dict[int, list[tuple[int, int]]] = {}
            for t, (_, r1, r2, _) in sub.items():
                key, val = (r2, r1) if fixed_axis == 2 else (r1, r2)
                groups.setdefault(key, []).append((val, counts[t]["tf32"]))
            for key, pts in groups.items():
                pts.sort()
                for (v0, n0), (v1_, n1_) in zip(pts, pts[1:]):
                    if n1_ < n0:
                        errors.append(f"hdim{hd}: 固定 r{7 - fixed_axis}={key} 时，"
                                      f"r 从 {v0} 到 {v1_} 的 TF32 MMA 数反而下降 "
                                      f"({n0} -> {n1_})")

    distinct = {c["tf32"] for t, c in counts.items() if variants[t][1] or variants[t][2]}
    if len(distinct) < 2 and not errors:
        errors.append(f"所有非零变体的 TF32 MMA 数相同（{distinct}）—— ratio 没有区分代码")

    print()
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        print("\n校验失败：不要用这批二进制跑时间，先查构建。")
        return 1
    print(f"校验通过：{len(counts)} 个变体，TF32 MMA 数呈 {len(distinct)} 种不同取值。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
