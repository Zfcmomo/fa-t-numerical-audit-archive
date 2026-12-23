"""Recompute the §7.2 layer numbers the way they should have been computed.

The executed runner stored two mirrored measurements per key but then took
`c[0] / d[0]`, i.e. only the first side of the palindrome (the same mistake as the
earlier realbench runner).  This recomputes from the saved checkpoint:

  for each (variant, mode, session, round):
      mC = mean of C's two measurements, mD = mean of the variant's two
      ratio = mC / mD                      (exactly one ratio per cell)
  aggregate: per session, then pooled; log space; bootstrap that resamples whole
  sessions first and rounds within (two-level), plus the round-only interval.

Completeness is enforced: 3 variants x 2 modes x 3 sessions x 7 rounds = 126 keys,
each with exactly two finite positive measurements (252 in total).  A missing key
stops the aggregation.
"""
from pathlib import Path
import json
import math
import random
import statistics
import sys

CKPT = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5/"
            "timing/layer/layer_ckpt.json")
VARIANTS = ["C", "Dc1", "sham"]
MODES = ["api", "graph"]
SESSIONS = [1, 2, 3]
ROUNDS = list(range(1, 8))


def main():
    ck = json.loads(CKPT.read_text())
    per = ck["per"]
    keys = ["%s|%s|s%d|r%d" % (v, m, s, r) for v in VARIANTS for m in MODES
            for s in SESSIONS for r in ROUNDS]
    missing, bad = [], []
    for k in keys:
        vals = per.get(k)
        if not vals or len(vals) != 2:
            missing.append((k, None if not vals else len(vals)))
        elif not all(isinstance(x, (int, float)) and x > 0 and math.isfinite(x) for x in vals):
            bad.append((k, vals))
    print("keys expected %d, present %d, missing %d, non-finite/short %d"
          % (len(keys), len(per), len(missing), len(bad)))
    if missing or bad:
        print("INCOMPLETE SET -> stop:", missing[:3], bad[:3])
        return 2

    def cell(v, m, s, r):
        c = per["C|%s|s%d|r%d" % (m, s, r)]
        d = per["%s|%s|s%d|r%d" % (v, m, s, r)]
        return statistics.mean(c) / statistics.mean(d)

    print("\nper-session geometric mean of mean-then-ratio (three selections fixed)")
    print("%-6s %-7s %10s %10s %10s" % ("var", "mode", "session1", "session2", "session3"))
    out = {"keys": len(keys), "measurements": 2 * len(keys), "per_session": {}, "pooled": {}}
    for v in ("Dc1", "sham"):
        for m in MODES:
            cells = {s: [cell(v, m, s, r) for r in ROUNDS] for s in SESSIONS}
            row = []
            for s in SESSIONS:
                g = math.exp(sum(math.log(x) for x in cells[s]) / len(cells[s]))
                row.append((g - 1) * 100)
            g_all = math.exp(sum(math.log(x) for s in SESSIONS for x in cells[s])
                             / (len(SESSIONS) * len(ROUNDS)))
            # two-level bootstrap: sessions, then rounds within the drawn session
            rng = random.Random(20261128)
            two = []
            for _ in range(20000):
                picks = [rng.choice(SESSIONS) for _ in SESSIONS]
                logs = [math.log(cells[s][rng.randrange(len(ROUNDS))]) for s in picks]
                two.append(math.exp(sum(logs) / len(logs)) - 1)
            one = []
            flat = [math.log(x) for s in SESSIONS for x in cells[s]]
            for _ in range(20000):
                one.append(math.exp(sum(flat[rng.randrange(len(flat))] for _ in flat)
                                    / len(flat)) - 1)
            two.sort()
            one.sort()
            out["per_session"]["%s|%s" % (v, m)] = [round(x, 3) for x in row]
            out["pooled"]["%s|%s" % (v, m)] = {
                "pct": round((g_all - 1) * 100, 3),
                "ci_round_only": [round(one[int(0.025 * len(one))] * 100, 3),
                                  round(one[int(0.975 * len(one))] * 100, 3)],
                "ci_two_level": [round(two[int(0.025 * len(two))] * 100, 3),
                                 round(two[int(0.975 * len(two))] * 100, 3)]}
            print("%-6s %-7s %9.3f%% %9.3f%% %9.3f%%   pooled %+8.3f%%  round-only [%+7.3f,%+7.3f]  two-level [%+7.3f,%+7.3f]"
                  % (v, m, row[0], row[1], row[2], (g_all - 1) * 100,
                     out["pooled"]["%s|%s" % (v, m)]["ci_round_only"][0],
                     out["pooled"]["%s|%s" % (v, m)]["ci_round_only"][1],
                     out["pooled"]["%s|%s" % (v, m)]["ci_two_level"][0],
                     out["pooled"]["%s|%s" % (v, m)]["ci_two_level"][1]))

    # what the executed runner would have produced (first side only), for comparison
    print("\nfor comparison, first-side-only (what the published table did):")
    for v in ("Dc1", "sham"):
        for m in MODES:
            rs = [per["C|%s|s%d|r%d" % (m, s, r)][0] / per["%s|%s|s%d|r%d" % (v, m, s, r)][0]
                  for s in SESSIONS for r in ROUNDS]
            g = math.exp(sum(math.log(x) for x in rs) / len(rs))
            print("  %-5s %-6s %+8.3f%%" % (v, m, (g - 1) * 100))
            out.setdefault("first_side_only_pct", {})["%s|%s" % (v, m)] = round((g - 1) * 100, 3)

    Path("/tmp/layer_recompute.json").write_text(json.dumps(out, indent=2))
    print("\nwritten /tmp/layer_recompute.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
