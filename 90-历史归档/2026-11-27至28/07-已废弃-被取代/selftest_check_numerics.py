"""本地自测：用合成指纹 + 合成落盘验证 check_numerics.py 的每个分支都会响。

不需要 GPU：直接伪造 float32 数组与指纹 CSV，检查退出码。
不属于交付物，只证明闸门本身不是橡皮图章。
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
VARIANTS = HERE / "fwd_bench_sweep" / "variants.txt"
TMP = HERE / "_selftest"
REPS = 3
SHAPES = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
DUMP_SL = 1024
NUMEL = 1_000_000


def load_variants() -> list[tuple[str, int, int, int, int]]:
    out = []
    for line in VARIANTS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, hd, r1, r2, mma = line.split()[:5]
        out.append((tag, int(hd), int(r1), int(r2), int(mma)))
    return out


def write_fp(path: Path, vs, corrupt=None) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "headdim", "seqlen", "rep", "numel", "fp", "absum", "absmax"])
        for tag, hd, r1, r2, mma in vs:
            for sl in SHAPES:
                for rep in range(REPS):
                    fp = 1.0e5 * (1 + 0.001 * r1 + 0.002 * r2) + sl
                    if corrupt and corrupt[0] == tag and corrupt[1] == "fp_nondet" and rep == 2:
                        fp += 1.0
                    w.writerow([tag, hd, sl, rep, NUMEL, f"{fp:.17e}", "3.0e6", "0.5"])


def write_dumps(root: Path, vs, mode: str) -> None:
    # 基准数组只抽一次：真实场景里所有变体共享同一份 Q/K/V（固定种子），
    # 输出差异只能来自 ratio，不能来自输入。
    rng = np.random.default_rng(0)
    base = np.tanh(rng.normal(size=NUMEL)).astype(np.float32)
    for tag, hd, r1, r2, mma in vs:
        d = root / f"{tag}.rep0"
        d.mkdir(parents=True, exist_ok=True)
        arr = base.copy()
        if mode == "good":
            arr = (base * (1.0 + 1e-5 * r1)).astype(np.float32)   # 舍入级差异
        elif mode == "bad" and r1 > 0 and r2 > 0:
            arr = (base * 1.5).astype(np.float32)                 # 系统性错 50%
        if mode == "nan" and tag.endswith("r16-r16"):
            arr[123] = np.nan
        (d / f"out_h{hd}_s{DUMP_SL}.bin").write_bytes(arr.tobytes())


def run(fingerprints: Path, dumps: Path | None) -> int:
    cmd = [sys.executable, "check_numerics.py", "--fingerprints", str(fingerprints),
           "--variants", str(VARIANTS), "--reps", str(REPS)]
    if dumps:
        cmd += ["--dumps", str(dumps)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=HERE)
    if p.returncode != 0:
        print(f"\n--- {fingerprints.parent.name} 的失败输出 ---")
        print("\n".join(l for l in p.stdout.splitlines() if "[FAIL]" in l or "[NOTE]" in l)[:2000])
    return p.returncode


def main() -> int:
    vs = load_variants()
    TMP.mkdir(exist_ok=True)
    cases = []

    def prep(name: str, mode: str, corrupt=None, dumps: bool = True) -> Path:
        root = TMP / name
        root.mkdir(parents=True, exist_ok=True)
        fpp = root / "fp.csv"
        write_fp(fpp, vs, corrupt)
        if dumps:
            write_dumps(root / "_runs", vs, mode)
        return root

    c = prep("good", "good")
    cases.append(("全部合格", run(c / "fp.csv", c / "_runs"), 0))

    c = prep("bad", "bad")
    cases.append(("某变体系统性错 50%", run(c / "fp.csv", c / "_runs"), 1))

    c = prep("nan", "nan")
    cases.append(("某变体输出含 NaN", run(c / "fp.csv", c / "_runs"), 1))

    c = prep("empty", "good")
    (c / "empty.csv").write_text("variant,headdim,seqlen,rep,numel,fp,absum,absmax\n")
    cases.append(("指纹只有表头", run(c / "empty.csv", c / "_runs"), 1))

    c = prep("nondet", "good", corrupt=(vs[0][0], "fp_nondet"))
    cases.append(("指纹跨轮次不一致", run(c / "fp.csv", c / "_runs"), 1))

    c = prep("nodumps", "good", dumps=False)
    rc = run(c / "fp.csv", None)
    cases.append(("没有落盘（应部分通过，退出 0）", rc, 0))

    print(f"\n{'用例':28s} {'退出码':>7s} {'期望':>6s}  结果")
    ok = True
    for name, got, want in cases:
        good = got == want
        ok &= good
        print(f"{name:28s} {got:7d} {want:6d}  {'OK' if good else 'MISMATCH'}")
    print("\n自测通过" if ok else "\n自测失败")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
