"""P1 timing v2: corrected C, paired palindrome over the whole task list, checkpointed.

What changed from the crashed run:
  * per-round raw values are checkpointed to JSON after every round, so an
    aggregation bug can never lose the measurement again;
  * the grouping step stores plain floats (the previous version appended a generator
    and died in `sum(logs)`);
  * both mirrored measurements of every task are averaged before the ratio.

Tasks: {L1W0, L2W0, L5W0} x {H4, H12} x {non-causal, causal}, B1/S1024/d64/scale=1/8.
H4 uses the cached G0 group, H12 the assembled G0+G1+G2 (model's real 12 heads).
"""
from pathlib import Path
import argparse
import json
import math
import os
import random
import re
import subprocess

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"
EXE = {"C": V5 / "v5bench-C", "Dc1": V5 / "v5bench-Dc1"}
RX = re.compile(r"avg_ms=([0-9.eE+-]+)")
SELS = ["L1W0", "L2W0", "L5W0"]


def inputs(sel, heads):
    d = INV / "replay_matrix" / (sel + "G0") if heads == 4 else V5 / "h12" / sel
    return d / "q.bin", d / "k.bin", d / "v.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", default=str(V5 / "timing" / "p1_timing.json"))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.with_suffix(".ckpt.json")

    for p in EXE.values():
        if not p.exists():
            print("missing", p)
            return 2
    if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip():
        print("GPU busy at start; aborting")
        return 3

    env = dict(os.environ, FA_ITER=str(a.iter), FA_WARMUP=str(a.warmup))
    tasks = [(sel, h, c) for sel in SELS for h in (4, 12) for c in (0, 1)]
    units = [(t, v) for t in tasks for v in EXE]
    per = {}
    for r in range(1, a.rounds + 1):
        order = random.Random(a.seed + r).sample(units, len(units))
        for (sel, h, c), v in order + order[::-1]:
            qp, kp, vp = inputs(sel, h)
            p = subprocess.run([str(EXE[v]), str(qp), str(kp), str(vp), "1", "1024",
                                str(h), "0.125", str(c)],
                               env=env, capture_output=True, text=True, timeout=300)
            if p.returncode:
                print("run failed", sel, h, c, v, p.returncode, p.stderr[-300:])
                return 4
            m = RX.search(p.stdout)
            if not m:
                print("no timing:", p.stdout[-200:])
                return 4
            per.setdefault("%s|H%d|c%d|%s|r%d" % (sel, h, c, v, r), []).append(float(m.group(1)))
        ckpt.write_text(json.dumps({"rounds_done": r, "per": per}, indent=2))
        print("round %d/%d done (%d runs)" % (r, a.rounds, 2 * len(units)), flush=True)

    rows, groups = [], {}
    for sel in SELS:
        for h in (4, 12):
            for c in (0, 1):
                ratios = []
                for r in range(1, a.rounds + 1):
                    cc = per.get("%s|H%d|c%d|C|r%d" % (sel, h, c, r)) or []
                    dd = per.get("%s|H%d|c%d|Dc1|r%d" % (sel, h, c, r)) or []
                    if len(cc) and len(dd):
                        ratios.append(math.exp(sum(math.log(cc[i] / dd[i])
                                                   for i in range(min(len(cc), len(dd))))
                                               / min(len(cc), len(dd))))
                if not ratios:
                    continue
                g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
                rows.append({"sel": sel, "heads": h, "causal": c,
                             "Dc1_over_C_pct": round((g - 1) * 100, 3),
                             "per_round_pct": [round((x - 1) * 100, 3) for x in ratios]})
                groups.setdefault((h, c), []).extend(ratios)

    print("\n%-6s %-4s %-7s %10s" % ("sel", "H", "causal", "Dc1/C"))
    for r in rows:
        print("%-6s %-4d %-7d %+9.3f%%" % (r["sel"], r["heads"], r["causal"], r["Dc1_over_C_pct"]))

    print("\n=== grouped over the three selections ===")
    summary = {}
    for (h, c) in sorted(groups):
        rr = groups[(h, c)]
        g = math.exp(sum(math.log(x) for x in rr) / len(rr))
        rng = random.Random(a.seed + h * 10 + c)
        boot = sorted(math.exp(sum(math.log(x) for x in
                                   [rr[rng.randrange(len(rr))] for _ in rr]) / len(rr)) - 1
                      for _ in range(5000))
        lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
        summary["H%d_causal%d" % (h, c)] = {"pct": round((g - 1) * 100, 3),
                                            "ci": [round(lo * 100, 3), round(hi * 100, 3)],
                                            "n_rounds_x_sel": len(rr)}
        print("  H%-2d causal=%d  %+8.3f%%  CI [%+7.3f, %+7.3f]  n=%d"
              % (h, c, (g - 1) * 100, lo * 100, hi * 100, len(rr)))

    out.write_text(json.dumps({
        "protocol": {"rounds": a.rounds, "iter": a.iter, "warmup": a.warmup,
                     "order": "whole task list permuted then fully reversed",
                     "statistic": "per-round geometric mean of the two mirrored ratios",
                     "shape": "B1, S1024, d64, scale=0.125",
                     "binaries": {k: v.name for k, v in EXE.items()},
                     "note": "H4 = cached G0; H12 = G0+G1+G2 on the head axis"},
        "rows": rows, "grouped": summary, "per_round_ms": per}, indent=2))
    print("\nwritten:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
