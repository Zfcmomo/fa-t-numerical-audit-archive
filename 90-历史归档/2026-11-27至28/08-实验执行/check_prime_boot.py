"""Independent re-check of the two rebuild contrasts using the folder-10 CSV copies.

The folder-10 review reports that a 20000-rep bootstrap with a different seed gives
B'/B in about [-0.2673%, -0.0053%], i.e. whether the interval "crosses zero" flips while
the effect size does not.  That claim is checkable locally, so check it.

Usage: python check_prime_boot.py <dir with results_prime CSVs>
"""
import math
import os
import random
import statistics
import sys


def parse(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("DataType"):
            continue
        p = line.split(",")
        if len(p) < 8:
            continue
        try:
            out[int(p[4])] = float(p[7])
        except ValueError:
            pass
    return out


def main():
    d = sys.argv[1]
    acc = {}
    n = 0
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("run_r") and fn.endswith(".csv")):
            continue
        parts = fn[:-4].split("_")
        if len(parts) != 4:
            continue
        rnd, tag = int(parts[1][1:]), parts[3]
        n += 1
        for sl, v in parse(os.path.join(d, fn)).items():
            acc.setdefault(tag, {}).setdefault(rnd, {}).setdefault(sl, []).append(v)
    print("csv=%d tags=%s" % (n, sorted(acc)))
    pr = {t: {r: {sl: statistics.mean(v) for sl, v in s.items()} for r, s in by.items()}
          for t, by in acc.items()}

    def logs(num, den):
        per_r = {}
        for r in sorted(set(pr[num]) & set(pr[den])):
            xs = [math.log(pr[den][r][s] / pr[num][r][s]) for s in pr[num][r] if s in pr[den][r]]
            per_r[r] = xs
        return per_r

    for num, den in (("Ap", "A"), ("Bp", "B")):
        per_r = logs(num, den)
        keys = sorted(per_r)
        allv = [x for r in keys for x in per_r[r]]
        point = (math.exp(statistics.mean(allv)) - 1) * 100
        print("\n%s/%s  point=%+.5f%%  (n=%d cells)" % (num, den, point, len(allv)))
        for seed in (1, 2, 3):
            rng = random.Random(seed)
            means = []
            for _ in range(20000):
                pick = [rng.choice(keys) for _ in keys]
                means.append(math.exp(statistics.mean(x for r in pick for x in per_r[r])) - 1)
            means.sort()
            lo, hi = means[int(0.025 * len(means))] * 100, means[int(0.975 * len(means))] * 100
            print("  seed=%d 20000 reps: [%+.4f%%, %+.4f%%]  crosses0=%s"
                  % (seed, lo, hi, lo <= 0 <= hi))


if __name__ == "__main__":
    main()
