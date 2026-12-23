"""Execution-side re-verification of the fourcell contrast table (no GPU).

Motivation: the first delivery of `证据-四格解耦-2026-11-27.md` concluded
"S offload 的收益几乎全部来自共享 16 行 shift" from the contrast D/A.  That
contrast moves TWO factors at once (max scheme AND S path).  The question
actually posed by the decoupling ablation is D/C: within rowwise max, does the
S offload still pay?  `analyze_fourcell.py` never listed that pair in COMPS,
which is how the wrong contrast got used without anyone noticing.

This script reads only the archived per-round CSVs (the ones already copied to
`09-独立复核-2026-11-27/remote_fourcell/`) and recomputes:

  * every pair contrast, including D/C and the B/A counterpart;
  * the interaction  I = G(D/C) / G(B/A)  (1.0 == offload gain independent of
    the max scheme);
  * the algebraic identity  G(D/A) == G(D/C) * G(C/A)  (a self-check that
    cannot pass unless the pooling is consistent);
  * the sham distribution (min / max / quantiles), because the signed mean of
    A2/A is a bias, not a noise floor.

Usage:  python verify_dc_from_csv.py [--root <09-独立复核 dir>]
Exit code 0 only if every identity check passes.
"""
import argparse
import json
import math
import os
import statistics
import sys

PAIRS = [("B", "A"), ("C", "A"), ("C", "B"), ("D", "B"), ("D", "C"), ("D", "A"),
         ("C2", "C"), ("C2", "A"), ("D2", "D"), ("D2", "C2"), ("D2", "A"),
         ("A2", "A")]
# Any contrast that is the composition of two others must satisfy
# G(X/Z) == G(X/Y)*G(Y/Z) exactly (it is a property of ratios of the same
# per-cell timings, independent of pooling).  These checks catch a mis-pooled
# table, which is what allowed D/A to be read as if it were D/C.
IDENTITIES = [("D", "A", ("D", "C"), ("C", "A")),
              ("D", "B", ("D", "C"), ("C", "B")),
              ("D2", "A", ("D2", "C2"), ("C2", "A"))]


def parse_csv(path):
    out = {}
    with open(path, encoding="utf-8") as f:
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


def load(d):
    """tag -> round -> seqlen -> [times]"""
    acc, nfiles = {}, 0
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("run_r") and fn.endswith(".csv")):
            continue
        parts = fn[:-4].split("_")
        if len(parts) != 4:
            continue
        rnd, tag = int(parts[1][1:]), parts[3]
        nfiles += 1
        for sl, v in parse_csv(os.path.join(d, fn)).items():
            acc.setdefault(tag, {}).setdefault(rnd, {}).setdefault(sl, []).append(v)
    return acc, nfiles


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "09-独立复核-2026-11-27", "remote_fourcell"))
    args = ap.parse_args()

    report, ok = {}, True
    for batch, sub in (("full70", "results_full"), ("redux98", "results_redux")):
        d = os.path.join(args.root, sub)
        acc, nfiles = load(d)
        mean = {t: {r: {sl: statistics.mean(v) for sl, v in sls.items()}
                    for r, sls in byr.items()} for t, byr in acc.items()}
        sls = sorted({sl for t in mean for r in mean[t] for sl in mean[t][r]})

        pooled, per_shape = {}, {}
        for num, den in PAIRS:
            if num not in mean or den not in mean:
                continue
            rs = sorted(set(mean[num]) & set(mean[den]))
            vals = [(sl, r, mean[den][r][sl] / mean[num][r][sl])
                    for sl in sls for r in rs
                    if sl in mean[num][r] and sl in mean[den][r]]
            pooled["%s/%s" % (num, den)] = round((geo([v for _, _, v in vals]) - 1) * 100, 4)
            per_shape["%s/%s" % (num, den)] = {
                str(sl): round((geo([v for s, _, v in vals if s == sl]) - 1) * 100, 3)
                for sl in sls
                if any(s == sl for s, _, _ in vals)}

        # interaction and identities
        inter = {}
        g = {k: 1 + v / 100.0 for k, v in pooled.items()}
        if "D/C" in g and "B/A" in g:
            inter["I=G(D/C)/G(B/A)"] = round(g["D/C"] / g["B/A"], 6)
        checks = {}
        for num, den, a, b in IDENTITIES:
            kl = "%s/%s" % (num, den)
            ka = "%s/%s" % (a[0], a[1])
            kb = "%s/%s" % (b[0], b[1])
            if kl in g and ka in g and kb in g:
                lhs_v, rhs_v = g[kl], g[ka] * g[kb]
                rel = abs(lhs_v - rhs_v) / max(abs(lhs_v), 1e-12)
                checks[kl] = {"lhs": round(lhs_v, 6), "rhs": round(rhs_v, 6),
                              "rel_diff": round(rel, 9), "pass": rel < 5e-4}
                ok = ok and checks[kl]["pass"]

        # sham distribution
        sham = {}
        if "A2" in mean and "A" in mean:
            rs = sorted(set(mean["A2"]) & set(mean["A"]))
            raw = [(mean["A"][r][sl] / mean["A2"][r][sl] - 1) * 100
                   for sl in sls for r in rs if sl in mean["A"][r] and sl in mean["A2"][r]]
            raw.sort()
            sham = {"n": len(raw),
                    "min": round(raw[0], 3), "max": round(raw[-1], 3),
                    "q05": round(raw[int(0.05 * (len(raw) - 1))], 3),
                    "q95": round(raw[int(0.95 * (len(raw) - 1))], 3),
                    "signed_mean": round(statistics.mean(raw), 4),
                    "abs_mean": round(statistics.mean(abs(x) for x in raw), 4)}

        report[batch] = {"dir": d, "csv_files": nfiles, "shapes": sls,
                         "pooled_pct": pooled, "per_shape_pct": per_shape,
                         "interaction": inter, "identities": checks, "sham": sham}

    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "verify_dc_from_csv.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nwritten:", out)
    print("\nIDENTITY CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
