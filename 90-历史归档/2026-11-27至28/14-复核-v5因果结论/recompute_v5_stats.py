"""Recompute the v5 timing aggregates two ways and resample whole rounds.

The folder-14 review says my script used the geometric mean of the mirrored ratios
(sqrt((C1/D1)*(C2/D2))) while the docs described "average the two latencies first
(mean(C)/mean(D))", and that the interval was a flattened 21-cell bootstrap instead
of a whole-round block bootstrap over 7 blocks.  This recomputes both and the block
interval from the saved checkpoint, without touching the measurement.
"""
from pathlib import Path
import json
import math
import random
import statistics

V5 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5")
ck = json.loads((V5 / "timing/p1_timing.ckpt.json").read_text())
per = ck["per"]
SELS = ["L1W0", "L2W0", "L5W0"]


def vals(sel, h, c, tag, r):
    return per.get("%s|H%d|c%d|%s|r%d" % (sel, h, c, tag, r)) or []


print("%-6s %-4s %-6s %12s %12s" % ("sel", "H", "mask", "geo-of-pairs", "mean-then-ratio"))
block = {}
for h in (4, 12):
    for c in (0, 1):
        for sel in SELS:
            gs, ms = [], []
            for r in range(1, 8):
                cc, dd = vals(sel, h, c, "C", r), vals(sel, h, c, "Dc1", r)
                if len(cc) < 2 or len(dd) < 2:
                    continue
                gs.append(math.sqrt((cc[0] / dd[0]) * (cc[1] / dd[1])))
                ms.append(statistics.mean(cc) / statistics.mean(dd))
            if not gs:
                continue
            g1 = math.exp(sum(math.log(x) for x in gs) / len(gs))
            g2 = math.exp(sum(math.log(x) for x in ms) / len(ms))
            block.setdefault((h, c), []).append((gs, ms))
            print("%-6s %-4d c=%d   %+11.5f%% %+11.5f%%" % (sel, h, c, (g1 - 1) * 100, (g2 - 1) * 100))

print("\n%-14s %14s %26s" % ("geometry", "point (mean)", "95% CI, 7-round block bootstrap"))
for (h, c), per_sel in sorted(block.items()):
    # whole-round block resampling: resample 7 round indices, keep all three selections
    n_rounds = len(per_sel[0][1])
    logs_by_round = []
    for r in range(n_rounds):
        logs_by_round.append([math.log(per_sel[i][1][r]) for i in range(len(per_sel))])
    pt = math.exp(sum(x for blk in logs_by_round for x in blk) / (n_rounds * len(per_sel)))
    rng = random.Random(20261127)
    boot = []
    for _ in range(50000):
        idx = [rng.randrange(n_rounds) for _ in range(n_rounds)]
        s = [x for k in idx for x in logs_by_round[k]]
        boot.append(math.exp(sum(s) / len(s)) - 1)
    boot.sort()
    lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
    print("H%-2d causal=%d  %+11.5f%%  [%+8.5f, %+8.5f]" % (h, c, (pt - 1) * 100, lo * 100, hi * 100))
    if (h, c) == (12, 1):
        print("   latency change equivalent: %+.4f%%" % ((1 / pt - 1) * 100))

print("\nsign flips inside the 12 cells (per round, mean-then-ratio):")
for (h, c), per_sel in sorted(block.items()):
    for i, sel in enumerate(SELS):
        rr = [(x - 1) * 100 for x in per_sel[i][1]]
        if min(rr) < 0 < max(rr):
            print("  H%d causal=%d %-5s rounds %s" % (h, c, sel, [round(x, 3) for x in rr]))
