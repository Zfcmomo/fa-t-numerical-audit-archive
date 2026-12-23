"""三单元配比调度器：对拍与 regime map。

对手（都是"手工解"）：
    S0  FA2 式：exp 全走 MUFU，规约全走 SIMT            (f=1, g=0)
    S1  FA4 式：25% exp 走 FMA 多项式，规约仍走 SIMT      (f=0.75, g=0)
    S2  FA-T 式：exp 全走 MUFU，规约走 TC                 (f=1, g=1)
    S3  调度器：按 (d, ρ) 求解 f*, g*

注意 S1 的"25%" 取自 FA4 源码 ex2_emu_freq=16 → 4/16=25%。
"""

import csv
import os

from costmodel import Cost, HW, Tile, loads, makespan, optimize

OUT = os.path.dirname(os.path.abspath(__file__))
BETA = 0.25


def pct(a, b):
    return f"{100.0 * (a - b) / a:+.1f}%"


def main():
    hw, c = HW(), Cost()
    lines = []

    # ---------- 表 1：regime map ----------
    rows = []
    for d in (32, 64, 128, 256):
        for rho in (1.0, 0.5):
            t = Tile(d=d, rho=rho)
            s0, _ = makespan(hw, c, t, 1.0, 0.0, BETA)
            s1, _ = makespan(hw, c, t, 0.75, 0.0, BETA)
            s2, _ = makespan(hw, c, t, 1.0, 1.0, BETA)
            o = optimize(hw, c, t)
            s3 = o["ms"]
            rows.append([d, rho, f"{s0:.0f}", f"{s1:.0f}", f"{s2:.0f}",
                         f"{s3:.0f}", o["f"], int(o["g"]),
                         pct(s0, s3), pct(s1, s3), o["binding"]])
    hdr = ["d", "ρ", "S0全MUFU", "S1 FA4式", "S2 FA-T式", "S3 调度器",
           "f*", "g*", "vs S0", "vs S1", "瓶颈"]
    widths = [4, 5, 10, 10, 11, 11, 6, 4, 7, 7, 8]
    lines.append("### 表 1　regime map（Br=256, Bc=128, β=0.25）\n")
    lines.append("| " + " | ".join(h.ljust(w) for h, w in zip(hdr, widths)) + " |")
    lines.append("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(v).ljust(w) for v, w in zip(r, widths)) + " |")

    with open(os.path.join(OUT, "results_v2.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)

    # ---------- 表 2：d=128 下最优 f 随 β 的漂移 ----------
    lines.append("\n### 表 2　重叠效率（β）对最优 f 的影响（d=128）\n")
    hdr2 = ["β", "f*", "g*", "S0", "S3", "收益"]
    w2 = [6, 6, 4, 8, 8, 8]
    lines.append("| " + " | ".join(h.ljust(w) for h, w in zip(hdr2, w2)) + " |")
    lines.append("|" + "|".join("-" * (w + 2) for w in w2) + "|")
    for beta in (0.05, 0.15, 0.25, 0.40):
        t = Tile(d=128)
        s0, _ = makespan(hw, c, t, 1.0, 0.0, beta)
        best = None
        for g in (0.0, 1.0):
            for i in range(101):
                f = i / 100.0
                ms, _b = makespan(hw, c, t, f, g, beta)
                if best is None or ms < best[0]:
                    best = (ms, f, g)
        lines.append(f"| {beta:<6} | {best[1]:<6} | {int(best[2]):<4} | "
                     f"{s0:<8.0f} | {best[0]:<8.0f} | {pct(s0, best[0]):<8} |")

    # ---------- 表 3：复现 FA4 说的 "超出 MMA 25–60%" ----------
    lines.append("\n### 表 3　能否复现 FA4 的「向量侧超出 MMA 25–60%」（d=128, ρ=1）\n")
    t = Tile(br=128, bc=128, d=128)
    ld = loads(hw, c, t, 1.0, 0.0)
    lines.append("| 资源 | 周期 | 相对 TC |")
    lines.append("|---|---|---|")
    for k in ("tc", "sfu", "vec", "issue", "smem"):
        lines.append(f"| {k} | {ld[k]:.0f} | {ld[k] / ld['tc']:.2f}× |")
    lines.append(f"\n向量侧 exp+reduce = {ld['sfu'] + ld['vec']:.0f} 周期，"
                 f"为 TC 的 {(ld['sfu'] + ld['vec']) / ld['tc']:.2f}×；"
                 f"FA4 原文区间 1.25–1.60×。")

    text = "\n".join(lines)
    print(text.encode("utf-8", "ignore").decode("utf-8", "ignore"))
    with open(os.path.join(OUT, "results_v2.md"), "w", encoding="utf-8") as fh:
        fh.write("# 三单元配比调度器：模型输出 v2\n\n")
        fh.write("> 常数已按 FA4 (arXiv 2603.05451) 与源码核验；"
                 "周期为每 SM 每 tile 的模型值，非实测。\n\n")
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
