"""Offline, fail-closed reanalysis of layer_ckpt.json; never launches GPU work.

Usage: python audit_layer_stats.py checkpoint summary --output corrected.json
Intervals are conditional sensitivity summaries, not population guarantees.
"""
import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics

TAGS = ("C", "Dc1", "sham")
MODES = ("api", "graph")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(per, sessions=3, rounds=7):
    expected = {f"{t}|{m}|s{s}|r{r}" for t in TAGS for m in MODES
                for s in range(1, sessions + 1) for r in range(1, rounds + 1)}
    if set(per) != expected:
        raise ValueError(f"key mismatch: missing={sorted(expected-set(per))}, extra={sorted(set(per)-expected)}")
    for key, values in per.items():
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError(f"expected two mirror observations: {key}")
        if any(isinstance(x, bool) or not isinstance(x, (int, float))
               or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError(f"invalid time: {key}={values}")


def effect(logs):
    return math.expm1(statistics.mean(logs)) * 100


def quantile(xs, q):
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def intervals(rows, nboot=20000):
    # Preserve each round's paired ratio. Fixed-session and hierarchical
    # sensitivities answer different questions; report both, never select one.
    rng = random.Random(20261128)
    ns, nr = len(rows), len(rows[0])
    stratified, hierarchical = [], []
    for _ in range(nboot):
        stratified.append(effect([rows[s][rng.randrange(nr)]
                                  for s in range(ns) for _ in range(nr)]))
        sampled = [rng.randrange(ns) for _ in range(ns)]
        hierarchical.append(effect([rows[s][rng.randrange(nr)]
                                     for s in sampled for _ in range(nr)]))
    bounds = lambda x: [quantile(x, .025), quantile(x, .975)]
    return {"fixed_session_round_resampling_95pct": bounds(stratified),
            "hierarchical_session_round_sensitivity_95pct": bounds(hierarchical),
            "warning": "Only three consecutive session groups; these are not independent-day/population intervals."}


def analyze(per, sessions=3, rounds=7, nboot=20000):
    validate(per, sessions, rounds)
    result = {"expected_keys": 6 * sessions * rounds,
              "measurements": 12 * sessions * rounds, "results": {}}
    all_rows = {}
    for mode in MODES:
        for tag in ("Dc1", "sham"):
            rows, old = [], []
            for s in range(1, sessions + 1):
                row = []
                for r in range(1, rounds + 1):
                    c = per[f"C|{mode}|s{s}|r{r}"]
                    d = per[f"{tag}|{mode}|s{s}|r{r}"]
                    row.append(math.log(statistics.mean(c) / statistics.mean(d)))
                    old.append(math.log(c[0] / d[0]))
                rows.append(row)
            flat = list(itertools.chain.from_iterable(rows))
            key = f"{tag}|{mode}"
            all_rows[key] = rows
            result["results"][key] = {
                "speedup_pct": effect(flat), "old_first_only_pct": effect(old),
                "latency_change_pct": math.expm1(-statistics.mean(flat))*100,
                "per_session_pct": [effect(row) for row in rows],
                "per_round_pct": [[math.expm1(x)*100 for x in row] for row in rows],
                "negative_rounds": sum(x < 0 for x in flat),
                "positive_rounds": sum(x > 0 for x in flat),
                "leave_one_session_out_pct": [effect([x for j,row in enumerate(rows) if j != s for x in row]) for s in range(sessions)],
                **intervals(rows, nboot)}
    api, graph = all_rows["Dc1|api"], all_rows["Dc1|graph"]
    result["paired_mode_contrast"] = {
        "log_ratio_difference_by_session": [statistics.mean([a-g for a,g in zip(ar,gr)]) for ar,gr in zip(api,graph)],
        "warning": "API and Graph use different streams/launch paths; this contrast is not an additive API overhead."}
    return result


def self_test():
    per = {f"{t}|{m}|s{s}|r{r}": ([1.0, 1.0] if t != "Dc1" else [2.0, .5])
           for t in TAGS for m in MODES for s in range(1,4) for r in range(1,8)}
    got = analyze(per, nboot=25)
    assert abs(got["results"]["Dc1|api"]["speedup_pct"] + 20) < 1e-10
    assert abs(got["results"]["Dc1|api"]["old_first_only_pct"] + 50) < 1e-10
    assert got["measurements"] == 252
    for mutation in ("missing", "extra", "short", "nan", "null", "zero"):
        bad = copy.deepcopy(per); key = next(iter(bad))
        if mutation == "missing": del bad[key]
        elif mutation == "extra": bad["wrong"] = [1., 1.]
        elif mutation == "short": bad[key] = [1.]
        elif mutation == "nan": bad[key][1] = float("nan")
        elif mutation == "null": bad[key][1] = None
        else: bad[key][1] = 0.
        try: validate(bad)
        except ValueError: pass
        else: raise AssertionError(mutation)
    print("PASS: mirror aggregation and six fail-closed checks (synthetic fixtures only)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", nargs="?"); p.add_argument("summary", nargs="?")
    p.add_argument("--output"); p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test: return self_test()
    if not all((a.checkpoint, a.summary, a.output)):
        p.error("checkpoint, summary and --output required")
    if Path(a.output).exists() or Path(a.output).resolve() in (
            Path(a.checkpoint).resolve(), Path(a.summary).resolve()):
        p.error("output must be a new file; refusing to overwrite evidence")
    checkpoint = json.loads(Path(a.checkpoint).read_text(encoding="utf-8"))
    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    per = checkpoint["per"]
    if summary["per_run_ms"] != per: raise ValueError("summary/checkpoint mismatch")
    protocol = summary["protocol"]
    if protocol["sessions"] != 3 or protocol["rounds"] != 7:
        raise ValueError("expected frozen 3 sessions x 7 rounds")
    result = analyze(per)
    result["source_sha256"] = {str(path):sha(path) for path in (a.checkpoint,a.summary)}
    result["scope"] = "timing arithmetic only; no binary/input/output identity or graph correctness certification"
    Path(a.output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__": main()
