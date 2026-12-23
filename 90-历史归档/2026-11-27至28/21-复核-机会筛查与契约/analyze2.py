"""Paired analysis for the fixed X1/X2 block: geometric pairing, position symmetry,
oracle, and the conservative flash comparison.

Every candidate is compared to C inside the SAME round block:
    log-ratio_k = log( mC_k / mX_k ),  mX_k = mean of X's two mirrored measurements
Reported as 100*(exp(mean log-ratio) - 1).  The oracle uses the same formula, so with
F = {C, Dc1} and Dc1 always faster in X2/X4 the oracle equals the Dc1/C number exactly
(not merely approximately) -- this is a property of the statistic, not of the data.
"""
import json
import math
import random
import statistics
from pathlib import Path

CK = Path("timing/timing2_ckpt.json")
CELLS = ["X1", "X2"]
VARS = ["C", "Dc1", "flash_api", "flash_graph"]
SESSIONS = [1, 2, 3]
ROUNDS = list(range(1, 8))


def main():
    ck = json.loads(CK.read_text())
    per = ck["per"]
    want = ["%s|%s|s%d|r%d" % (c, v, s, r) for c in CELLS for v in VARS
            for s in SESSIONS for r in ROUNDS]
    if set(per) != set(want):
        raise SystemExit("key set mismatch: missing=%r extra=%r"
                         % (sorted(set(want) - set(per))[:3], sorted(set(per) - set(want))[:3]))
    for k, v in per.items():
        if len(v) != 2 or not all(isinstance(x, float) and x > 0 for x in v):
            raise SystemExit("bad cell %r=%r" % (k, v))

    # position symmetry: each variant's mean index over the 16-slot sequence must be 7.5
    pos = ck.get("positions", {})
    pos_ok = True
    pos_report = {}
    for key, d in pos.items():
        for v, p in d.items():
            pos_report.setdefault(v, []).append(p)
    pos_summary = {v: (min(x), max(x)) for v, x in pos_report.items()}
    for v, (lo, hi) in pos_summary.items():
        if abs(lo - hi) > 1e-9 or abs(lo - ((2 * len(VARS) * 2) - 1) / 2) > 1e-9:
            pos_ok = False

    def m(c, v, s, r):
        return statistics.mean(per["%s|%s|s%d|r%d" % (c, v, s, r)])

    out = {"protocol": ck["meta"]["protocol"], "iter": ck["meta"]["iter"],
           "warmup": ck["meta"]["warmup"], "keys": len(per),
           "position_symmetric": pos_ok,
           "position_range": {v: list(x) for v, x in pos_summary.items()},
           "cells": {}}
    for c in CELLS:
        blocks = {}
        for v in VARS:
            blocks[v] = [math.log(m(c, "C", s, r) / m(c, v, s, r))
                         for s in SESSIONS for r in ROUNDS]
        rec = {}
        for v in VARS:
            x = blocks[v]
            rec[v] = {"pct": (math.exp(statistics.mean(x)) - 1) * 100,
                      "negative_blocks": sum(1 for y in x if y < 0),
                      "per_session_pct": [(math.exp(statistics.mean(x[i * 7:(i + 1) * 7])) - 1) * 100
                                          for i in range(3)]}
            rng = random.Random(20261201)
            bs = []
            for _ in range(20000):
                pick = [rng.randrange(len(x)) for _ in range(len(x))]
                bs.append(math.exp(statistics.mean([x[i] for i in pick])) - 1)
            bs.sort()
            rec[v]["ci95_pct"] = [bs[int(.025 * len(bs))] * 100, bs[int(.975 * len(bs))] * 100]
        # oracle under O+LSE: F = {C, Dc1}.  Take the MINIMUM latency over the passing
        # candidates inside each round block -- do NOT hard-wire it to Dc1/C: where C is
        # the fastest (X1) the oracle is 0, and the Dc1/C ratio there is negative.
        F = ["C", "Dc1"]
        oracle_logs = [max(blocks[v][i] for v in F) for i in range(len(blocks["C"]))]
        rec["oracle"] = {"F": F,
                         "pct": (math.exp(statistics.mean(oracle_logs)) - 1) * 100,
                         "identical_to_Dc1": abs(
                             (math.exp(statistics.mean(oracle_logs)) - 1)
                             - (math.exp(statistics.mean(blocks["Dc1"])) - 1)) < 1e-12}
        out["cells"][c] = rec

    Path("analysis2.json").write_text(json.dumps(out, indent=2))
    print("position symmetric:", pos_ok, {v: [round(x, 2) for x in r] for v, r in pos_summary.items()})
    for c in CELLS:
        print("\n%s" % c)
        for v in VARS:
            r = out["cells"][c][v]
            print("  %-12s %+8.4f%%  [%+8.4f,%+8.4f]  neg=%2d/21  sess=%s"
                  % (v, r["pct"], r["ci95_pct"][0], r["ci95_pct"][1], r["negative_blocks"],
                     " ".join("%+.3f" % s for s in r["per_session_pct"])))
        o = out["cells"][c]["oracle"]
        print("  oracle O+LSE %+8.4f%%  (== Dc1/C: %s)" % (o["pct"], o["identical_to_Dc1"]))


if __name__ == "__main__":
    main()
