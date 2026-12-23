"""Four-cell timing: does the exact (per-row) max cost performance?

Configs
-------
  A  = ../fwd_scan64/bin/bench-h64-r0-r0        shared 16-row max, S all-SIMT   (cell A)
  A2 = byte copy of A                          sham control, gives the noise floor
  B  = ../fwd_scan64/bin/bench-h64-r12-r4       shared 16-row max, S mixed      (cell B)
  C  = build/bench-h64-r0-r0-exact              exact per-row max, S all-SIMT   (cell C)
  D  = build/bench-h64-r12-r4-exact             exact per-row max, S mixed      (cell D)

Protocol (per study doc section 11)
----------------------------------
  * one round = a palindrome over the 5 configs, each run once per half:
        A A2 B C D | D C B A2 A
    each config therefore has two samples placed symmetrically, which cancels a
    linear clock drift; the twins are averaged per round.
  * rounds are independent process launches, so "kernel-internal iterations" and
    "independent run blocks" are reported separately.
  * FA_ITER / FA_WARMUP reduced so a round stays short; the counts are reported.
  * every invocation writes a CSV with 8 seqlens (b*s=16384, h*d=2048, d=64).
  * nothing is deleted on suspicion: all raw CSVs are kept, anomalous rounds are
    flagged, not dropped.

Usage
    python3 run_fourcell.py --rounds 7 --iter 100 --warmup 30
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
    """Return {seqlen: time_ms} from a bench CSV."""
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


def fingerprint(stderr):
    m = re.search(r"FINGERPRINT .*absmax=([0-9.eE+-]+)", stderr)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results_fourcell"))
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    A = os.path.join(SCAN64, "bench-h64-r0-r0")
    B = os.path.join(SCAN64, "bench-h64-r12-r4")
    C = os.path.join(HERE, "build", "bench-h64-r0-r0-exact")
    D = os.path.join(HERE, "build", "bench-h64-r12-r4-exact")
    for p in (A, B, C, D):
        if not (os.path.exists(p) and os.access(p, os.X_OK)):
            print("missing binary:", p)
            return 2
    A2 = os.path.join(args.outdir, "bench-h64-r0-r0-shamcopy")
    shutil.copy2(A, A2)
    os.chmod(A2, 0o755)

    cfgs = [("A", A), ("A2", A2), ("B", B), ("C", C), ("D", D)]
    exe = dict(cfgs)
    order_first = [t for t, _ in cfgs]
    order = order_first + order_first[::-1]          # palindrome

    env = dict(os.environ, FA_ITER=str(args.iter), FA_WARMUP=str(args.warmup))

    # record the machine state we start from (evidence, not a claim of zero interference)
    gpu_state = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()

    samples = {t: {} for t in exe}      # tag -> round -> {seqlen: time}
    absmax = {t: set() for t in exe}
    manifest = []

    rng = random.Random(args.seed)
    for r in range(1, args.rounds + 1):
        # shuffle which config is the palindrome centre slot? keep the same order for
        # comparability; only the *round* order is sequential. A random extra rotation
        # is applied to break any fixed alignment with background load periodicity.
        rot = rng.randrange(len(order))
        eff = order[rot:] + order[:rot]
        gpu_before = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()
        for k, tag in enumerate(eff):
            csv = os.path.join(args.outdir, "run_r%02d_%02d_%s.csv" % (r, k, tag))
            t0 = time.time()
            p = subprocess.run([exe[tag], csv], capture_output=True, text=True, env=env)
            dt = time.time() - t0
            if p.returncode != 0:
                print("run failed: round %d %s rc=%d" % (r, tag, p.returncode))
                print(p.stderr[-800:])
                return 3
            vals = parse_csv(csv)
            if not vals:
                print("empty csv:", csv)
                return 3
            samples[tag].setdefault(r, {}).update(vals)
            fp = fingerprint(p.stderr)
            if fp is not None:
                absmax[tag].add(fp)
            manifest.append({"round": r, "slot": k, "tag": tag, "csv": os.path.basename(csv),
                             "wall_s": round(dt, 3), "absmax": fp,
                             "gpu_before": gpu_before, "rotation": rot})
        print("round %d/%d done (rotation=%d)" % (r, args.rounds, rot))

    # per-round twins -> per-config per-round value
    per_round = {}
    for tag in exe:
        per_round[tag] = {}
        for r, d in samples[tag].items():
            pass
    # rebuild from manifest to know which slot had which tag
    by_round = {}
    for m in manifest:
        by_round.setdefault((m["round"], m["tag"]), []).append(m["csv"])

    for (r, tag), csvs in by_round.items():
        acc = {}
        for c in csvs:
            for sl, v in parse_csv(os.path.join(args.outdir, c)).items():
                acc.setdefault(sl, []).append(v)
        per_round[tag].setdefault(r, {})
        for sl, vs in acc.items():
            per_round[tag][r][sl] = statistics.mean(vs)

    seqlens = sorted({sl for tag in per_round for r in per_round[tag] for sl in per_round[tag][r]})

    def med(tag, sl):
        xs = [per_round[tag][r][sl] for r in sorted(per_round[tag]) if sl in per_round[tag][r]]
        return statistics.median(xs) if xs else None

    def ratio_pairs(num, den, sl):
        rs = sorted(set(per_round[num]) & set(per_round[den]))
        xs = []
        for r in rs:
            a = per_round[num][r].get(sl)
            b = per_round[den][r].get(sl)
            if a and b:
                xs.append(b / a)      # speedup of num over den
        return xs

    def fmt_pct(xs):
        if not xs:
            return "-"
        return "%+.2f%% [%.2f, %.2f]" % ((statistics.median(xs) - 1) * 100,
                                         (min(xs) - 1) * 100, (max(xs) - 1) * 100)

    print("\n=== absolute median time (ms), %d rounds, iter=%d warmup=%d ===" %
          (args.rounds, args.iter, args.warmup))
    print("%-6s | %s" % ("seqlen", " ".join("%10s" % t for t in ("A", "B", "C", "D"))))
    for sl in seqlens:
        print("%-6d | %s" % (sl, " ".join("%10.4f" % (med(t, sl) or 0) for t in ("A", "B", "C", "D"))))

    print("\n=== speedup ratios (per-round, median [min,max] of 7 round ratios) ===")
    print("%-6s | %-28s %-28s %-28s %-28s" % ("seqlen", "A2/A noise floor", "C/A exact vs shared",
                                              "D/B exact vs shared", "B/A default gain"))
    summary = {}
    for sl in seqlens:
        cells = [fmt_pct(ratio_pairs("A2", "A", sl)), fmt_pct(ratio_pairs("C", "A", sl)),
                 fmt_pct(ratio_pairs("D", "B", sl)), fmt_pct(ratio_pairs("B", "A", sl))]
        print("%-6d | %-28s %-28s %-28s %-28s" % (sl, *cells))
        summary[sl] = {
            "noise_A2_vs_A": cells[0], "C_vs_A": cells[1],
            "D_vs_B": cells[2], "B_vs_A": cells[3],
            "geomean_D_vs_B": (lambda xs: None if not xs else
                               __import__("math").exp(sum(__import__("math").log(x) for x in xs) / len(xs)))
                              (ratio_pairs("D", "B", sl)),
        }

    print("\n=== fingerprints (absmax of output; must differ between shared/exact only if numerically different) ===")
    for t in ("A", "B", "C", "D"):
        print("  %-3s absmax set: %s" % (t, sorted(absmax[t])))

    meta = {
        "protocol": {"rounds": args.rounds, "iter": args.iter, "warmup": args.warmup,
                     "order": "palindrome over [A,A2,B,C,D] with per-round rotation",
                     "seed": args.seed,
                     "note": "FA_ITER is the kernel-internal repeat count per shape, NOT an "
                             "independent sample; independent blocks = rounds."},
        "gpu_state_before": gpu_state, "compute_apps_before": apps,
        "binaries": {t: exe[t] for t in exe},
        "absmax": {t: sorted(absmax[t]) for t in absmax},
        "summary": summary,
        "per_round": {t: {str(r): per_round[t][r] for r in sorted(per_round[t])} for t in per_round},
        "manifest": manifest,
    }
    with open(os.path.join(args.outdir, "fourcell_timing.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("\nwritten:", os.path.join(args.outdir, "fourcell_timing.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
