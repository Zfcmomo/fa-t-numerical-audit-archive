"""Analyse an existing fourcell/redux run directory (does not run anything).

Reads run_rNN_KK_TAG.csv files produced by run_fourcell2.py and recomputes
everything, so a crash in the reporting phase never costs a re-run.

    python3 analyze_fourcell.py --dir results_redux --rounds 7
"""
import argparse
import json
import math
import os
import statistics
import sys

COMPS = [("A2", "A", "noise floor"),
         ("B", "A", "B/A offload gain"),
         ("C", "A", "C/A exact cost"),
         ("D", "B", "D/B exact cost"),
         ("C2", "C", "C2/C redux win"),
         ("D2", "D", "D2/D redux win"),
         ("C2", "A", "C2/A residual"),
         ("D2", "B", "D2/B residual"),
         ("D2", "A", "D2/A net")]


def parse_csv(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("DataType"):
                continue
            p = line.split(",")
            if len(p) < 8:
                continue
            try:
                out[int(p[4])] = float(p[7])
            except ValueError:
                continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    d = args.dir
    if not os.path.isdir(d):
        print("no such dir", d)
        return 2

    # tag -> round -> [times]
    acc = {}
    nfiles = 0
    for fn in sorted(os.listdir(d)):
        if not fn.startswith("run_r") or not fn.endswith(".csv"):
            continue
        parts = fn[:-4].split("_")          # run, rNN, KK, TAG
        if len(parts) != 4:
            continue
        rnd = int(parts[1][1:])
        tag = parts[3]
        nfiles += 1
        for sl, v in parse_csv(os.path.join(d, fn)).items():
            acc.setdefault(tag, {}).setdefault(rnd, {}).setdefault(sl, []).append(v)
    if not nfiles:
        print("no run_*.csv found in", d)
        return 2
    print("parsed %d csv files, tags: %s" % (nfiles, sorted(acc)))

    per_round = {t: {r: {sl: statistics.mean(v) for sl, v in sls.items()}
                     for r, sls in byr.items()} for t, byr in acc.items()}
    tags = [t for t in ("A", "A2", "B", "C", "C2", "D", "D2") if t in per_round]
    sls_all = sorted({sl for t in per_round for r in per_round[t] for sl in per_round[t][r]})

    print("\n=== absolute median time (ms) ===")
    print("%-7s %s" % ("seqlen", " ".join("%9s" % t for t in tags)))
    for sl in sls_all:
        row = []
        for t in tags:
            xs = [per_round[t][r][sl] for r in per_round[t] if sl in per_round[t][r]]
            row.append("%9.4f" % statistics.median(xs) if xs else "%9s" % "-")
        print("%-7d %s" % (sl, " ".join(row)))

    def ratios(num, den, sl):
        out = []
        for r in sorted(set(per_round.get(num, {})) & set(per_round.get(den, {}))):
            a = per_round[num][r].get(sl)
            b = per_round[den][r].get(sl)
            if a and b:
                out.append(b / a)
        return out

    def geo(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None

    comps = [c for c in COMPS if c[0] in per_round and c[1] in per_round]
    print("\n=== per-shape geometric mean of the per-round ratios ===")
    print("%-7s %s" % ("seqlen", " ".join("%18s" % c[2] for c in comps)))
    per_shape = {}
    for sl in sls_all:
        cells = []
        per_shape[str(sl)] = {}
        for num, den, label in comps:
            g = geo(ratios(num, den, sl))
            cells.append("%+8.2f%%" % ((g - 1) * 100) if g else "%8s" % "-")
            per_shape[str(sl)][label] = None if not g else round((g - 1) * 100, 3)
        print("%-7d " % sl + " ".join("%18s" % c for c in cells))

    pooled = {}
    print("\n=== pooled geometric mean over all shapes (equal weight per shape-round) ===")
    for num, den, label in comps:
        allv = [math.log(x) for sl in sls_all for x in ratios(num, den, sl)]
        g = math.exp(sum(allv) / len(allv)) if allv else None
        pooled[label] = None if not g else round((g - 1) * 100, 3)
        print("  %-22s %+8.2f%%" % (label, (g - 1) * 100) if g else "  %-22s -" % label)

    out = {"dir": d, "tags": tags, "per_shape_pct": per_shape,
           "pooled_geomean_pct": pooled,
           "per_round": {t: {str(r): per_round[t][r] for r in sorted(per_round[t])} for t in tags}}
    with open(os.path.join(d, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nwritten:", os.path.join(d, "analysis.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
