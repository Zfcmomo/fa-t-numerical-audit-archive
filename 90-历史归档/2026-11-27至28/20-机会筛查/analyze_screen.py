"""Oracle analysis for the four cells: F(x), t*, S_A and round-block intervals.

S_A(x) = t_C(x) / min_{a in F(x)} t_a(x), where F(x) = candidates passing the contract
on exactly the timed inputs.  Also reports the leave-one-session-out oracle so that
"can a selector know whom to pick" is not confused with "the oracle is large".
"""
import json
import math
import random
import statistics
from pathlib import Path

CK = Path("timing/timing_ckpt.json")
CORR = Path("correctness.json")
CELLS = ["X1", "X2", "X3", "X4"]
CANDS = ["C", "D", "Dc1"]
SESSIONS = [1, 2, 3]
ROUNDS = list(range(1, 8))


def main():
    ck = json.loads(CK.read_text())
    corr = json.loads(CORR.read_text())
    per = ck["per"]
    want = ["%s|%s|s%d|r%d" % (c, a, s, r) for c in CELLS for a in CANDS
            for s in SESSIONS for r in ROUNDS]
    missing = [k for k in want if k not in per]
    if missing:
        raise SystemExit("missing %d measurements: %r" % (len(missing), missing[:3]))
    if len(per) != len(want):
        raise SystemExit("unexpected extra keys: %d vs %d" % (len(per), len(want)))

    def cell_ms(c, a, s, r):
        v = per["%s|%s|s%d|r%d" % (c, a, s, r)]
        assert len(v) == 2
        return statistics.mean(v)

    out = {"iter": ck["meta"]["iter"], "warmup": ck["meta"]["warmup"],
           "measurements": 2 * len(per), "per_cell": {}}
    for c in CELLS:
        rec = {"candidates": {}, "F": [], "oracle": {}}
        for a in CANDS:
            rows = [[cell_ms(c, a, s, r) for r in ROUNDS] for s in SESSIONS]
            flat = [x for row in rows for x in row]
            rec["candidates"][a] = {
                "ms_median": statistics.median(flat),
                "ms_mean": statistics.mean(flat),
                "per_session_ms": [statistics.mean(row) for row in rows],
                "pass": corr["cells"][c]["candidates"][a]["pass"],
                "lse_max_abs": corr["cells"][c]["candidates"][a].get("lse_max_abs"),
                "o_max_abs": corr["cells"][c]["candidates"][a].get("o_max_abs"),
            }
            if rec["candidates"][a]["pass"]:
                rec["F"].append(a)
        if not rec["F"]:
            rec["oracle"] = {"status": "no candidate meets the contract"}
            out["per_cell"][c] = rec
            continue
        # per round block: t* among F, ratio vs C
        blocks = []
        for s in SESSIONS:
            for r in ROUNDS:
                tc = cell_ms(c, "C", s, r)
                tstar = min(cell_ms(c, a, s, r) for a in rec["F"])
                blocks.append(tc / tstar)
        rec["oracle"] = {
            "pick": min(rec["F"], key=lambda a: rec["candidates"][a]["ms_median"]),
            "S_A_pct": (math.exp(statistics.mean([math.log(x) for x in blocks])) - 1) * 100,
            "blocks_pct": [(x - 1) * 100 for x in blocks],
        }
        rng = random.Random(20261128)
        boots = []
        for _ in range(20000):
            pick = [rng.randrange(len(blocks)) for _ in range(len(blocks))]
            boots.append(math.exp(statistics.mean([math.log(blocks[i]) for i in pick])) - 1)
        boots.sort()
        rec["oracle"]["ci95_pct"] = [boots[int(0.025 * len(boots))] * 100,
                                     boots[int(0.975 * len(boots))] * 100]
        rec["oracle"]["negative_blocks"] = sum(1 for x in blocks if x < 1)
        # leave-one-session-out: pick on one session, evaluate on the others
        loo = []
        for s in SESSIONS:
            best = min(rec["F"], key=lambda a: statistics.mean(
                [cell_ms(c, a, s, r) for r in ROUNDS]))
            others = [cell_ms(c, "C", s2, r) / cell_ms(c, best, s2, r)
                      for s2 in SESSIONS if s2 != s for r in ROUNDS]
            loo.append((math.exp(statistics.mean([math.log(x) for x in others])) - 1) * 100)
        rec["oracle"]["loo_pct"] = loo
        rec["oracle"]["loo_pick"] = [min(rec["F"], key=lambda a: statistics.mean(
            [cell_ms(c, a, s, r) for r in ROUNDS])) for s in SESSIONS]
        # relative comparisons for the record
        rec["D_over_C_pct"] = (rec["candidates"]["C"]["ms_median"]
                               / rec["candidates"]["D"]["ms_median"] - 1) * 100
        rec["Dc1_over_C_pct"] = (rec["candidates"]["C"]["ms_median"]
                                 / rec["candidates"]["Dc1"]["ms_median"] - 1) * 100
        out["per_cell"][c] = rec

    Path("oracle.json").write_text(json.dumps(out, indent=2))
    print("%-3s %-16s %-9s %8s   %-22s %s" % ("cell", "F", "pick", "S_A%", "95%CI",
                                              "Dc1/C%  D/C%(D fails)"))
    for c in CELLS:
        rec = out["per_cell"][c]
        o = rec["oracle"]
        print("%-3s %-16s %-9s %+8.4f   [%+7.4f,%+7.4f]  %+8.3f %+8.3f"
              % (c, ",".join(rec["F"]), o.get("pick"), o.get("S_A_pct", float("nan")),
                 o.get("ci95_pct", [float("nan")] * 2)[0], o.get("ci95_pct", [float("nan")] * 2)[1],
                 rec["Dc1_over_C_pct"], rec["D_over_C_pct"]))
        print("     per-session S_A pick=%s loo=%s" % (o.get("loo_pick"),
              ["%+.3f" % x for x in o.get("loo_pct", [])]))


if __name__ == "__main__":
    main()
