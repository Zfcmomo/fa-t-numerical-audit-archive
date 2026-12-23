"""Real-QKV timing: C vs Dc1 on the cached real selections, at scale=1/8.

This is the entry point that was missing: every timing number before this used
`at::rand` at scale 1.  Protocol: per round a random permutation of the variants
followed by its reverse (palindrome), CUDA events inside the binary, FA_WARMUP=30 /
FA_ITER=100, 7 rounds; geometric mean of per-round ratios.
"""
from pathlib import Path
import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V4 = BASE / "cxx-tests/fwd_validation_audit_v4"
SELS = ["L1W0G0", "L2W0G2", "L5W0G0"]
EXE = {"C": V4 / "realbench-C", "Dc1": V4 / "realbench-Dc1"}
RX = re.compile(r"avg_ms=([0-9.eE+-]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", default=str(V4 / "timing" / "real_qkv.json"))
    a = ap.parse_args()
    for p in EXE.values():
        if not p.exists():
            print("missing", p)
            return 2
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    if busy:
        print("GPU busy; aborting")
        return 3
    env = dict(os.environ, FA_ITER=str(a.iter), FA_WARMUP=str(a.warmup))
    tags = list(EXE)
    per = {s: {t: {} for t in tags} for s in SELS}
    for r in range(1, a.rounds + 1):
        rng = random.Random(a.seed + r)
        perm = rng.sample(tags, len(tags))
        for tag in perm + perm[::-1]:
            for sel in SELS:
                d = INV / "replay_matrix" / sel
                cmd = [str(EXE[tag]), str(d / "q.bin"), str(d / "k.bin"), str(d / "v.bin"),
                       "1", "1024", "4", "0.125", "0"]
                p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
                if p.returncode != 0:
                    print("run failed", tag, sel, p.returncode, p.stderr[-400:])
                    return 4
                m = RX.search(p.stdout)
                if not m:
                    print("no timing in output:", p.stdout[-300:])
                    return 4
                per[sel][tag].setdefault(r, []).append(float(m.group(1)))
        print("round %d/%d done perm=%s" % (r, a.rounds, ",".join(perm)), flush=True)

    out = {"protocol": {"rounds": a.rounds, "iter": a.iter, "warmup": a.warmup,
                        "order": "per-round permutation + reverse", "scale": 0.125,
                        "shape": [1, 1024, 4, 64], "causal": 0,
                        "note": "real cached QKV from replay_matrix"}, "selections": {}}
    logs = []
    for sel in SELS:
        rec = {}
        for t in tags:
            means = {r: statistics.mean(v) for r, v in per[sel][t].items()}
            rec[t] = {"per_round_ms": {str(r): round(m, 6) for r, m in sorted(means.items())},
                      "median_ms": round(statistics.median(means.values()), 6)}
        ratios = [per[sel]["C"][r][0] / per[sel]["Dc1"][r][0] for r in sorted(per[sel]["C"])]
        g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        rec["Dc1_vs_C_pct"] = round((g - 1) * 100, 3)
        rec["per_round_ratio_pct"] = [round((x - 1) * 100, 3) for x in ratios]
        out["selections"][sel] = rec
        logs.extend(math.log(x) for x in ratios)
        print("%-8s C %.6f ms  Dc1 %.6f ms  Dc1/C %+.3f%%"
              % (sel, rec["C"]["median_ms"], rec["Dc1"]["median_ms"], rec["Dc1_vs_C_pct"]))
    pooled = math.exp(sum(logs) / len(logs))
    out["pooled_Dc1_vs_C_pct"] = round((pooled - 1) * 100, 3)
    rng = random.Random(a.seed)
    per_sel = [[math.log(1.0 + x / 100.0) for x in out["selections"][s]["per_round_ratio_pct"]] for s in SELS]
    res = sorted(math.exp(statistics.mean(x for k in [rng.randrange(len(per_sel)) for _ in per_sel]
                                           for x in per_sel[k])) - 1 for _ in range(5000))
    out["bootstrap_pct"] = {"lo": round(res[int(0.025 * len(res))] * 100, 3),
                            "hi": round(res[int(0.975 * len(res))] * 100, 3)}
    print("\npooled Dc1/C over %d selections x %d rounds: %+.3f%%  CI [%+.3f, %+.3f]"
          % (len(SELS), a.rounds, out["pooled_Dc1_vs_C_pct"],
             out["bootstrap_pct"]["lo"], out["bootstrap_pct"]["hi"]))
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("written:", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
