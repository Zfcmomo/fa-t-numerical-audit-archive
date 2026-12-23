#!/usr/bin/env python3
"""数值闸门：确定性 + 完整性 + 逐元素误差。

为什么不能只看 Σ|out| 或 max|out|
----------------------------------
它们是置换不变量：`[1,2,3]` 与 `[3,2,1]` 得分完全相同。上一版拿它当正确性判据是错的。
逐元素误差只能来自逐元素比较，因此需要 `FA_DUMP_DIR` 落盘（run_sweep --dump）。

这个 bench 的数值本身很退化，判据必须据此设计
--------------------------------------------
`core.cuh` 调 kernel 时把 `softmax_scale` 传成 **1.0**，而 q/k 是 N(0,1)、d=64，
分数标准差 ≈ √64 = 8。于是 softmax 近乎 one-hot：任何舍入都可能翻转 argmax，
使个别元素的输出误差变成 O(1)。**只看 max|Δ| 会把正常舍入误判成 bug。**

因此判据是分层的：
  1. 全部有限（无 NaN/Inf）—— 结构性 bug 的首要信号
  2. 跨轮次指纹一致 —— 输入固定、kernel 确定性
  3. **中位绝对误差** ≤ tol —— 舍入级别的差异在绝大多数元素上是小的；
     真正的 bug（比例错、布局错）会让绝大多数元素都错，中位数立刻变大
  4. 大误差元素占比 ≤ 上限 —— 允许少量 argmax 翻转，但不允许整片不匹配

用法
    python check_numerics.py --fingerprints sweep_results_fingerprints.csv \
        [--dumps <build>/_runs] [--reps 3] [--tol-median 1e-2]
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCALE_NOTE = ("注意：本 bench 的 softmax_scale=1.0，softmax 近乎 one-hot，"
              "少量 argmax 翻转会造成 O(1) 的单元素误差，属预期。")


def load_variants(path: Path) -> dict[str, tuple[int, int, int, int]]:
    out: dict[str, tuple[int, int, int, int]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, hd, r1, r2, mma_n = line.split()[:5]
        out[tag] = (int(hd), int(r1), int(r2), int(mma_n))
    return out


def load_fingerprints(path: Path) -> dict[tuple[str, int, int], list[tuple[int, float]]]:
    d: dict[tuple[str, int, int], list[tuple[int, float]]] = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            d[(r["variant"], int(r["headdim"]), int(r["seqlen"]))].append(
                (int(r["rep"]), float(r["fp"])))
    return d


def check_fingerprints(fp, variants, reps: int) -> tuple[list[str], int, int]:
    errors: list[str] = []
    shapes = {k[2] for k in fp}
    if not shapes:
        return ["指纹文件为空：没有任何记录（不能当作通过）"], 0, 0

    expected = {(tag, v[0], sl) for tag, v in variants.items() for sl in shapes}
    missing = sorted(expected - set(fp))
    extra = sorted(set(fp) - expected)
    if missing:
        errors.append(f"缺少 {len(missing)} 个 (变体,hdim,seqlen) 指纹记录，例如 {missing[:3]}")
    if extra:
        errors.append(f"存在未登记键 {len(extra)} 个，例如 {extra[:3]}")

    checked = 0
    for key, items in sorted(fp.items()):
        if len(items) != reps:
            errors.append(f"{key}: 指纹 {len(items)} 条，期望 {reps}")
            continue
        vals = [v for _, v in items]
        if not all(math.isfinite(v) for v in vals):
            errors.append(f"{key}: 指纹含 NaN/Inf")
            continue
        ref = vals[0]
        scale = max(abs(ref), 1e-30)
        if any(abs(v - ref) / scale > 1e-12 for v in vals[1:]):
            errors.append(f"{key}: 跨轮次指纹不一致（输入或 kernel 非确定）")
            continue
        checked += 1
    return errors, checked, len(expected)


def compare_dumps(dumps: Path, variants, dump_seqlen: int,
                  tol_median: float) -> tuple[list[str], list[str]]:
    """逐元素比较：各变体 vs 同 hdim 的 r=(0,0) 基线。缺文件=失败，比较数为 0=失败。"""
    errors: list[str] = []
    notes: list[str] = []
    n_compared = 0

    for hd in sorted({v[0] for v in variants.values()}):
        base = next((t for t, v in variants.items() if v[0] == hd and v[1] == 0 and v[2] == 0), None)
        if base is None:
            errors.append(f"hdim{hd}: variants.txt 里没有 r=(0,0) 基线")
            continue

        ref_path = dumps / f"{base}.rep0" / f"out_h{hd}_s{dump_seqlen}.bin"
        if not ref_path.exists():
            errors.append(f"hdim{hd}: 缺少基线落盘 {ref_path}（指定形状必须存在，不能跳过）")
            continue
        ref = np.fromfile(ref_path, dtype=np.float32)
        if ref.size == 0:
            errors.append(f"{ref_path.name}: 落盘为空")
            continue
        mref = float(np.max(np.abs(ref)))
        if not np.isfinite(mref) or mref == 0.0:
            errors.append(f"{ref_path.name}: 基线输出非有限或全零")
            continue

        reps_same = True
        for rep in range(1, 8):
            p = dumps / f"{base}.rep{rep}" / f"out_h{hd}_s{dump_seqlen}.bin"
            if p.exists() and not np.array_equal(np.fromfile(p, dtype=np.float32), ref):
                reps_same = False
        if not reps_same:
            errors.append(f"{base} hdim{hd} s={dump_seqlen}: 基线跨轮次输出不一致")

        print(f"\n  hdim{hd} s={dump_seqlen}  基线 {base}  max|out|={mref:.6f}")
        print(f"    {'variant':22s} {'f1':>5s} {'f2':>5s} {'中位|Δ|':>11s} {'max|Δ|':>11s}"
              f" {'rel_max':>9s} {'大误差占比':>10s}")
        for tag, v in sorted(variants.items()):
            if v[0] != hd:
                continue
            p = dumps / f"{tag}.rep0" / f"out_h{hd}_s{dump_seqlen}.bin"
            if not p.exists():
                errors.append(f"{tag} hdim{hd}: 缺少落盘 {p.name}")
                continue
            a = np.fromfile(p, dtype=np.float32)
            if a.size != ref.size:
                errors.append(f"{tag}: 落盘元素数 {a.size} != 基线 {ref.size}")
                continue
            if not np.all(np.isfinite(a)):
                errors.append(f"{tag} hdim{hd}: 输出含 NaN/Inf")
                continue
            d = np.abs(a.astype(np.float64) - ref.astype(np.float64))
            med = float(np.median(d))
            mx = float(np.max(d))
            frac_big = float(np.mean(d > 0.1 * mref))
            n_compared += 1
            print(f"    {tag:22s} {v[1]/v[3]:5.2f} {v[2]/v[3]:5.2f} {med:11.3e} {mx:11.3e}"
                  f" {mx/mref:9.3e} {frac_big*100:9.2f}%")
            if tag == base:
                continue
            if med > tol_median:
                errors.append(f"{tag}: 中位绝对误差 {med:.3e} > {tol_median:.0e}")
            elif frac_big > 0.05:
                errors.append(f"{tag}: {frac_big*100:.1f}% 的元素误差 > 10% max|out|")

    if n_compared == 0:
        errors.append("逐元素比较数为 0：没有任何变体被真正比较过，不能算通过")
    else:
        notes.append(f"实际完成 {n_compared} 次逐元素比较")
    return errors, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fingerprints", required=True, type=Path)
    ap.add_argument("--variants", type=Path, default=Path("variants.txt"))
    ap.add_argument("--dumps", type=Path, default=None,
                    help="run_sweep --dump 产生的 _runs 目录；不给则只做指纹检查")
    ap.add_argument("--dump-seqlen", type=int, default=None,
                    help="逐元素比较用的 seqlen，必须与 run_sweep --dump-seqlen 一致")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tol-median", type=float, default=1e-2)
    args = ap.parse_args()

    variants = load_variants(args.variants)
    fp = load_fingerprints(args.fingerprints)

    errors, checked, expected = check_fingerprints(fp, variants, args.reps)
    print(f"指纹检查：{checked}/{expected} 个键通过")

    notes: list[str] = []
    if args.dumps:
        if args.dump_seqlen is None:
            raise SystemExit("给了 --dumps 就必须给 --dump-seqlen（避免检查错形状）")
        e2, notes = compare_dumps(args.dumps, variants, args.dump_seqlen, args.tol_median)
        errors += e2
    else:
        notes.append("未提供 --dumps：本次只验证确定性与完整性，**没有逐元素误差结论**。")

    for n in notes:
        print(f"  [NOTE] {n}")

    print()
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        print("\n数值校验失败：不要用这批结果下结论。")
        return 1
    if not args.dumps:
        print("部分通过：确定性/完整性 OK，但逐元素正确性未验证（需 --dumps）。")
        return 0
    print(f"数值校验通过：{checked} 个键确定性一致，逐元素中位误差 <= {args.tol_median:.0e}。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
