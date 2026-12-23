"""Four-cell + quad-redux timing, 7 configs, palindrome interleaved.

Configs
-------
  A   r0-r0        shared 16-row max, S all-SIMT        (cell A)
  A2  byte copy of A                                    sham -> noise floor
  B   r12-r4       shared 16-row max, S mixed           (cell B)
  C   r0-r0  exact per-row max, S all-SIMT              (cell C)
  C2  r0-r0  exact per-row max via quad REDUX           (cell C + transform)
  D   r12-r4 exact per-row max, S mixed                 (cell D)
  D2  r12-r4 exact per-row max via quad REDUX           (cell D + transform)

Protocol: per round, a palindrome over the 7 configs (each config sampled twice at
symmetric positions, cancelling linear drift), with a per-round rotation; 7 rounds =
independent process launches. FA_ITER is the kernel-internal repeat count and is NOT an
independent sample.

Usage
    python3 run_fourcell2.py --rounds 7 --iter 100 --warmup 30
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN64 = os.path.join(HERE, "..", "fwd_scan64", "bin")


def parse_csv(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("DataType"):
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            try:
                out[int(parts[4])] = float(parts[7])
            except ValueError:
                continue
    return out


def absmax_of(stderr):
    m = re.search(r"absmax=([0-9.eE+-]+)", stderr)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results_redux"))
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    exe = {
        "A": os.path.join(SCAN64, "bench-h64-r0-r0"),
        "B": os.path.join(SCAN64, "bench-h64-r12-r4"),
        "C": os.path.join(HERE, "build", "bench-h64-r0-r0-exact"),
        "D": os.path.join(HERE, "build", "bench-h64-r12-r4-exact"),
        "C2": os.path.join(HERE, "build", "bench-h64-r0-r0-exact-redux"),
        "D2": os.path.join(HERE, "build", "bench-h64-r12-r4-exact-redux"),
    }
    for t, p in exe.items():
        if not (os.path.exists(p) and os.access(p, os.X_OK)):
            print("missing binary:", t, p)
            return 2
    a2 = os.path.join(args.outdir, "bench-h64-r0-r0-shamcopy")
    shutil.copy2(exe["A"], a2)
    os.chmod(a2, 0o755)
    exe["A2"] = a2

    tags = ["A", "A2", "B", "C", "C2", "D", "D2"]
    order = tags + tags[::-1]
    env = dict(os.environ, FA_ITER=str(args.iter), FA_WARMUP=str(args.warmup))

    gpu0 = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    apps0 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()

    rng = random.Random(args.seed)
    per_round = {t: {} for t in tags}
    absmax = {t: set() for t in tags}
    manifest = []

    for r in range(1, args.rounds + 1):
        rot = rng.randrange(len(order))
        eff = order[rot:] + order[:rot]
        gpu_before = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()
        acc = {t: {} for t in tags}
        for k, tag in enumerate(eff):
            csv = os.path.join(args.outdir, "run_r%02d_%02d_%s.csv" % (r, k, tag))
            t0 = time.time()
            p = subprocess.run([exe[tag], csv], capture_output=True, text=True, env=env)
            if p.returncode != 0:
                print("run failed: round %d %s rc=%d" % (r, tag, p.returncode))
                print(p.stderr[-800:])
                return 3
            vals = parse_csv(csv)
            if not vals:
                print("empty csv:", csv)
                return 3
            for sl, v in vals.items():
                acc[tag].setdefault(sl, []).append(v)
            ab = absmax_of(p.stderr)
            if ab is not None:
                absmax[tag].add(ab)
            manifest.append({"round": r, "slot": k, "tag": tag, "csv": os.path.basename(csv),
                             "wall_s": round(time.time() - t0, 3), "absmax": ab,
                             "gpu_before": gpu_before, "rotation": rot})
        for t in tags:
            per_round[t][r] = {sl: statistics.mean(vs) for sl, vs in acc[t].items()}
        print("round %d/%d done (rot=%d)" % (r, args.rounds, rot))

    sls = sorted({sl for t in per_round for r in per_round[t] for sl in per_round[t][r]})

    def ratios(num, den, sl):
        out = []
        for r in sorted(set(per_round[num]) & set(per_round[den])):
            a = per_round[num][r].get(sl)
            b = per_round[den][r].get(sl)
            if a and b:
                out.append(b / a)
        return out

    import math

    def geo(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None

    comps = [("A2", "A", "noise floor"),
             ("B", "A", "B/A offload gain"),
             ("C", "A", "C/A exact cost"),
             ("D", "B", "D/B exact cost"),
             ("C2", "C", "C2/C redux win"),
             ("D2", "D", "D2/D redux win"),
             ("C2", "A", "C2/A residual"),
             ("D2", "B", "D2/B residual"),
             ("D2", "A", "D2/A net")]

    print("\n=== absolute median time (ms) ===")
    print("%-7s %s" % ("seqlen", " ".join("%9s" % t for t in tags)))
    for sl in sls:
        row = []
        for t in tags:
            xs = [per_round[t][r][sl] for r in per_round[t] if sl in per_round[t][r]]
            row.append("%9.4f" % statistics.median(xs) if xs else "%9s" % "-")
        print("%-7d %s" % (sl, " ".join(row)))

    print("\n=== per-comparison: geometric mean over rounds (per shape) and pooled ===")
    hdr = "%-7s " % "seqlen" + " ".join("%16s" % c[2] for c in comps)
    print(hdr)
    summary = {}
    for sl in sls:
        cells = []
        summary[sl] = {}
        for num, den, _ in comps:
            xs = ratios(num, den, sl)
            g = geo(xs)
            cells.append("%+7.2f%%" % ((g - 1) * 100) if g else "%7s" % "-")
            summary[sl][c[2]] = None if not g else round((g - 1) * 100, 3)
        print("%-7d " % sl + " ".join("%16s" % c for c in cells))

    pooled = {}
    print("\n=== pooled geometric mean (8 shapes x %d rounds) ===" % args.rounds)
    for num, den, label in comps:
        allr = [math.log(x) for sl in sls for x in ratios(num, den, sl)]
        g = math.exp(sum(allr) / len(allr)) if allr else None
        pooled[label] = None if not g else round((g - 1) * 100, 3)
        print("  %-22s %+7.2f%%" % (label, (g - 1) * 100) if g else "  %-22s -" % label)

    print("\n=== output absmax per config (dispatch / sanity sentinel) ===")
    for t in tags:
        print("  %-3s %s" % (t, sorted(absmax[t])))

    meta = {
        "protocol": {"rounds": args.rounds, "iter": args.iter, "warmup": args.warmup,
                     "order": "palindrome over 7 configs, per-round rotation",
                     "seed": args.seed,
                     "note": "FA_ITER is kernel-internal repeats per shape, not independent samples."},
        "gpu_state_before": gpu0, "compute_apps_before": apps0,
        "binaries": exe, "absmax": {t: sorted(absmax[t]) for t in absmax},
        "pooled_geomean_pct": pooled, "per_shape_pct": {str(k): v for k, v in summary.items()},
        "per_round": {t: {str(r): per_round[t][r] for r in sorted(per_round[t])} for t in per_round},
        "manifest": manifest,
    }
    with open(os.path.join(args.outdir, "redux_timing.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\nwritten:", os.path.join(args.outdir, "redux_timing.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
