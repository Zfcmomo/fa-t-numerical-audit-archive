"""Aggregate the three timing sessions of Dc1 from the raw per-slot CSVs.

The per-session JSONs keep the summaries but not the per-round values, so this
re-reads every run CSV and redoes the aggregation over all 21 rounds: geometric
mean per shape, pooled, and a bootstrap that resamples ROUNDS (not cells), which is
the unit the pre-registration asks for.
"""
from pathlib import Path
import json
import math
import random
import re
import statistics
import sys

FC = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_fourcell")
sys.path.insert(0, str(FC))
from run_prime import parse_csv, geo  # noqa: E402

V4 = FC.parent / "fwd_validation_audit_v4"
ROOT = V4 / "timing"
COMPS = [("Dc1", "C", "Dc1/C"), ("Dc0s", "C", "Dc0s/C"), ("D", "C", "D/C"),
         ("sham", "Dc1", "sham/Dc1 noise")]
RE = re.compile(r"run_r(\d+)_(\d+)_(\w+)\.csv$")

rounds = {}          # (session, round) -> tag -> shape -> [times]
for sess in sorted(ROOT.glob("session[123]")):
    s = int(sess.name.replace("session", ""))
    for f in sorted(sess.glob("run_r*_*.csv")):
        m = RE.search(f.name)
        if not m:
            continue
        r, tag = int(m.group(1)), m.group(3)
        for sl, v in parse_csv(str(f)).items():
            rounds.setdefault((s, r), {}).setdefault(tag, {}).setdefault(sl, []).append(v)

keys = sorted(rounds)
sls = sorted({sl for k in keys for t in rounds[k] for sl in rounds[k][t]})
print("sessions x rounds: %d (%s ... %s), shapes: %s" % (len(keys), keys[0], keys[-1], sls))


def per_round(num, den):
    """list of (round_key, {shape: ratio})"""
    out = []
    for k in keys:
        n, d = rounds[k].get(num), rounds[k].get(den)
        if not n or not d:
            continue
        row = {}
        for sl in sls:
            if n.get(sl) and d.get(sl):
                row[sl] = statistics.mean(d[sl]) / statistics.mean(n[sl])
        if row:
            out.append((k, row))
    return out


print("\n%-16s" % "comp" + "".join("%12d" % sl for sl in sls))
per_shape = {}
for num, den, label in COMPS:
    rows = per_round(num, den)
    row, cells = {}, []
    for sl in sls:
        g = geo([r[1][sl] for r in rows if sl in r[1]])
        row[str(sl)] = None if g is None else round((g - 1) * 100, 3)
        cells.append("%+11.2f%%" % ((g - 1) * 100) if g else "%12s" % "-")
    per_shape[label] = row
    print("%-16s" % label + "".join(cells))

print("\n=== pooled geometric mean over 21 rounds x shapes ===")
pooled, boot = {}, {}
rng = random.Random(20261127)
for num, den, label in COMPS:
    rows = per_round(num, den)
    logs = [[math.log(v) for v in r.values()] for _, r in rows]
    g = math.exp(statistics.mean(x for l in logs for x in l))
    pooled[label] = round((g - 1) * 100, 4)
    res = sorted(math.exp(statistics.mean(x for k in [rng.randrange(len(logs)) for _ in logs]
                                           for x in logs[k])) - 1 for _ in range(5000))
    lo, hi = res[int(0.025 * len(res))], res[int(0.975 * len(res))]
    boot[label] = {"lo": round(lo * 100, 3), "hi": round(hi * 100, 3),
                   "excludes_zero": bool(lo > 0 or hi < 0)}
    print("  %-16s %+8.4f%%  CI [%+7.2f, %+7.2f]  %s"
          % (label, (g - 1) * 100, lo * 100, hi * 100,
             "excludes 0" if (lo > 0 or hi < 0) else "includes 0"))

raw = sorted((v - 1) * 100 for _, r in per_round("sham", "Dc1") for v in r.values())
sham = {"n": len(raw), "min": round(raw[0], 3), "max": round(raw[-1], 3),
        "p05": round(raw[int(0.05 * (len(raw) - 1))], 3),
        "p95": round(raw[int(0.95 * (len(raw) - 1))], 3),
        "signed_mean": round(statistics.mean(raw), 4),
        "abs_mean": round(statistics.mean(abs(x) for x in raw), 4)}
print("\nsham noise (identical copy vs itself), per round x shape: %s" % sham)

head = pooled["Dc1/C"]
worst = min(v for v in per_shape["Dc1/C"].values() if v is not None)
if head >= 2.0 and boot["Dc1/C"]["lo"] > 0 and worst > -2.0:
    verdict = "PASS -> expand to the 76 entries with a strong baseline"
elif boot["Dc1/C"]["hi"] < 2.0 or worst <= -2.0:
    verdict = "STOP this Dc1"
else:
    verdict = "GREY -> at most one supplementary session"
print("\nVERDICT (3 sessions, %d rounds): %s" % (len(keys), verdict))
print("  Dc1/C %+.4f%%, CI [%+.3f, %+.3f], worst shape %+.3f%%" %
      (head, boot["Dc1/C"]["lo"], boot["Dc1/C"]["hi"], worst))

out = ROOT / "analysis_three_sessions.json"
out.write_text(json.dumps({"rounds": len(keys), "shapes": sls, "per_shape_pct": per_shape,
                           "pooled_pct": pooled, "bootstrap_pct": boot, "sham": sham,
                           "verdict": verdict}, indent=2))
print("written:", out)
