#!/usr/bin/env python3
"""穿插基线复测（第二步）：候选与同 hdim 基线交错，用局部基线抵消漂移。"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, random, statistics, subprocess, sys, time
from pathlib import Path

SHAPES_FOCUS = [256, 1024, 4096, 16384]
GPU_Q = "utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm"


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def gpu_state():
    parts = [p.strip() for p in sh(["nvidia-smi", "--query-gpu=" + GPU_Q,
                                    "--format=csv,noheader,nounits"]).split(",")]
    apps = sh(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    d = dict(zip(["util_pct", "mem_mib", "temp_c", "power_w", "clk_sm"], parts))
    d["concurrent_procs"] = str(len([a for a in apps.splitlines() if a.strip()]))
    return d


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(exe, out_csv, it, wu):
    env = dict(os.environ, FA_ITER=str(it), FA_WARMUP=str(wu))
    p = subprocess.run([str(exe), str(out_csv)], capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError("%s rc=%d %s" % (exe.name, p.returncode, p.stderr[-400:]))
    times = {}
    with open(out_csv) as f:
        for r in csv.DictReader(f):
            times[int(r["seqlen"])] = float(r["time_ms"])
    return times


def boot_ci(vals, n=4000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median([rng.choice(vals) for _ in vals]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--variants", type=Path, default=Path("variants.txt"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--qkv-hash", action="store_true")
    ap.add_argument("--baseline-tag", default=None,
                    help="指定基线变体（如 bench-h64-r12-r4）。默认用每个 hdim 的 r=(0,0)。")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    variants = {}
    for line in args.variants.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, hd, r1, r2, mma = line.split()[:5]
        variants[tag] = (int(hd), int(r1), int(r2), int(mma))

    exes = {p.name: p for p in args.build.glob("bench-*") if p.is_file() and p.suffix != ".csv"}
    missing = sorted(set(variants) - set(exes))
    if missing:
        raise SystemExit("缺可执行文件: %s" % missing)

    if args.baseline_tag:
        if args.baseline_tag not in variants:
            raise SystemExit("基线变体不在清单里: %s" % args.baseline_tag)
        bases = {variants[args.baseline_tag][0]: args.baseline_tag}
    else:
        bases = {hd: next(t for t, v in variants.items() if v[0] == hd and v[1] == 0 and v[2] == 0)
                 for hd in {v[0] for v in variants.values()}}
    cands = [t for t in variants if t not in bases.values()]

    manifest = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rounds": args.rounds, "iter": args.iter, "warmup": args.warmup,
        "shapes_focus": SHAPES_FOCUS, "bases": bases,
        "binaries_sha256": {t: sha256(exes[t]) for t in variants},
        "sources_sha256": {p.name: sha256(p) for p in sorted((args.build.parent / "benches").glob("*.cu"))},
        "core_sha256": sha256(args.build.parent / "benches" / "core.cuh"),
        "gpu_at_start": gpu_state(),
    }

    if args.qkv_hash:
        dump = Path("/dev/shm") / ("qkv_%d" % os.getpid())
        dump.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, FA_DUMP_DIR=str(dump), FA_DUMP_SEQLEN="1024",
                   FA_CORRECTNESS="1", FA_ITER="1", FA_WARMUP="0")
        subprocess.run([str(exes[bases[64]]), str(dump / "o.csv")],
                       capture_output=True, text=True, env=env)
        info = {}
        for p in sorted(dump.glob("ref_*.bin")):
            info[p.name] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        manifest["qkv"] = info
        sh(["rm", "-rf", str(dump)])
        print("Q/K/V 留证: %d 个文件已哈希并删除" % len(info))

    raw_rows, paired = [], []
    rng = random.Random(args.seed)
    groups = {}
    for c in cands:
        groups.setdefault(variants[c][0], []).append(c)

    for rnd in range(1, args.rounds + 1):
        seq, plan = [], []
        for hd in sorted(groups):
            g = groups[hd][:]
            rng.shuffle(g)
            plan.append((hd, g))
            for c in g:
                seq.append((bases[hd], "base"))
                seq.append((c, "cand"))
            seq.append((bases[hd], "base"))
        print("--- 第 %d 轮: %s" % (rnd, " | ".join(
            "h%d:" % hd + ",".join(t.replace("bench-h", "h").replace("-r", "/r") for t in g)
            for hd, g in plan)))

        res = {}
        for idx, (tag, kind) in enumerate(seq):
            st = gpu_state()
            ts = time.strftime("%H:%M:%S")
            out_csv = args.out / ("r%d_i%02d_%s.csv" % (rnd, idx, tag))
            res[idx] = run_one(exes[tag], out_csv, args.iter, args.warmup)
            row = {"round": rnd, "seq": idx, "tag": tag, "kind": kind,
                   "hdim": variants[tag][0], "time": ts}
            row.update(st)
            row.update({("s%d" % s): "%.5f" % res[idx][s] for s in res[idx]})
            raw_rows.append(row)

        # 先全部跑完，再配对：候选 idx 的前后基线分别是 idx-1 与 idx+1
        for idx, (tag, kind) in enumerate(seq):
            if kind != "cand":
                continue
            hd = variants[tag][0]
            before, after = res[idx - 1], res[idx + 1]
            nxt_tag, nxt_kind = seq[idx + 1]
            if variants[nxt_tag][0] != hd or nxt_kind != "base":
                print("  [WARN] %s 后邻不是同 hdim 基线，跳过" % tag)
                continue
            for s in res[idx]:
                lb = (before[s] + after[s]) / 2
                paired.append({"round": rnd, "tag": tag, "hdim": hd, "seqlen": s,
                               "t_cand": res[idx][s], "t_base_before": before[s],
                               "t_base_after": after[s], "local_base": lb,
                               "ratio": res[idx][s] / lb})
            print("    %-22s ok" % tag)

    with open(args.out / "raw_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader(); w.writerows(raw_rows)
    with open(args.out / "paired_ratios.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader(); w.writerows(paired)

    print("\n%-22s %4s %6s %3s %9s %18s" % ("candidate", "hdim", "shape", "n", "省时中位", "95%区间"))
    summary = []
    for tag in cands:
        hd = variants[tag][0]
        for s in SHAPES_FOCUS:
            vals = [p["ratio"] for p in paired if p["tag"] == tag and p["seqlen"] == s]
            if not vals:
                continue
            red = sorted((1 - v) * 100 for v in vals)
            med = statistics.median(red)
            lo, hi = boot_ci(red)
            exc = "含0" if lo < 0 < hi else ("显著>0" if lo > 0 else "显著<0")
            summary.append({"candidate": tag, "hdim": hd, "seqlen": s, "n": len(red),
                            "median_pct": "%.2f" % med, "ci_lo": "%.2f" % lo,
                            "ci_hi": "%.2f" % hi, "verdict": exc})
            print("%-22s %4d %6d %3d %8.2f%% [%6.2f, %6.2f] %s"
                  % (tag, hd, s, len(red), med, lo, hi, exc))
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["n_runs"] = len(raw_rows)
    with open(args.out / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    flags = [r for r in raw_rows if int(r["concurrent_procs"]) > 0]
    print("\n共 %d 次运行；有并发进程的批次: %d" % (len(raw_rows), len(flags)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
