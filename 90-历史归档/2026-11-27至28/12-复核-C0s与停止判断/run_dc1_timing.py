"""Timing session for Dc1 under the pre-registered protocol.

Protocol (see 02-实验设计/ANALYSIS-预登记-Dc1-2026-11-27.md §5):
  per round: random permutation of the tags followed by its reverse (true palindrome);
  CUDA events inside the bench binary, FA_WARMUP warmups, FA_ITER iterations;
  one session = 7 rounds; the gate wants three independent sessions.

Runs one session per invocation so sessions can be separated in wall-clock time and
by an idle-GPU check.  Writes analysis_sessionN.json next to the per-slot CSVs.

Gate (printed, pre-registered): headline = pooled geometric mean of Dc1/C.
  PASS  : >= +2% and bootstrap 95% lower bound > 0 and no shape <= -2%
  STOP  : upper bound < +2%, or any shape <= -2% (stable regression)
  GREY  : anything else -> at most one supplementary session
"""
from pathlib import Path
import argparse
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time

FC = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_fourcell")
V4 = FC.parent / "fwd_validation_audit_v4"
sys.path.insert(0, str(FC))
from run_prime import parse_csv, geo  # noqa: E402

TAGS = ["C", "D", "Dc0s", "Dc1", "sham"]
COMPS = [("Dc1", "C", "Dc1/C"),
         ("Dc0s", "C", "Dc0s/C"),
         ("D", "C", "D/C"),
         ("sham", "Dc1", "sham/Dc1 noise")]


def gpu():
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader"], capture_output=True, text=True)
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return (p.stdout.strip() + " | procs:" + q.stdout.strip().replace("\n", ";")).strip(" |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--root", default=str(V4 / "timing"))
    a = ap.parse_args()
    out = Path(a.root) / ("session%d" % a.session)
    out.mkdir(parents=True, exist_ok=True)

    exe = {"C": FC / "build/bench-h64-r0-r0-exact",
           "D": FC / "build/bench-h64-r12-r4-exact",
           "Dc0s": V4 / "bench-c0s",
           "Dc1": V4 / "bench-dc1"}
    for t, p in exe.items():
        if not p.exists():
            print("missing binary:", t, p)
            return 2
    exe["sham"] = out / "shamcopy"
    shutil.copy2(exe["Dc1"], exe["sham"])
    os.chmod(exe["sham"], 0o755)

    env = dict(os.environ, FA_ITER=str(a.iter), FA_WARMUP=str(a.warmup))
    print("session %d  GPU at start: %s" % (a.session, gpu()), flush=True)
    if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip():
        print("GPU busy at start; aborting before any launch", flush=True)
        return 3

    per_round = {t: {} for t in TAGS}
    manifest = []
    t0all = time.time()
    for r in range(1, a.rounds + 1):
        rng = random.Random(a.seed * 1000 + a.session * 100 + r)
        perm = rng.sample(TAGS, len(TAGS))
        eff = perm + perm[::-1]
        acc = {t: {} for t in TAGS}
        for k, tag in enumerate(eff):
            csv = out / ("run_r%02d_%02d_%s.csv" % (r, k, tag))
            t0 = time.time()
            p = subprocess.run([str(exe[tag]), str(csv)], capture_output=True, text=True, env=env)
            t1 = time.time()
            if p.returncode != 0:
                print("run failed: r%d %s rc=%d\n%s" % (r, tag, p.returncode, p.stderr[-500:]))
                return 4
            vals = parse_csv(csv)
            if not vals:
                print("empty csv:", csv)
                return 4
            for sl, v in vals.items():
                acc[tag].setdefault(sl, []).append(v)
            manifest.append({"round": r, "slot": k, "tag": tag, "csv": csv.name,
                             "wall_s": round(t1 - t0, 2), "t": round(t0 - t0all, 1)})
        for t in TAGS:
            per_round[t][r] = {sl: statistics.mean(v) for sl, v in acc[t].items()}
        print("round %d/%d done  perm=%s" % (r, a.rounds, ",".join(perm)), flush=True)
    print("session wall: %.1f min" % ((time.time() - t0all) / 60), flush=True)

    sls = sorted({sl for t in per_round for r in per_round[t] for sl in per_round[t][r]})

    def ratios(num, den, sl=None):
        res = []
        for r in sorted(set(per_round[num]) & set(per_round[den])):
            for s in ([sl] if sl is not None else sls):
                x = per_round[num][r].get(s)
                y = per_round[den][r].get(s)
                if x and y:
                    res.append((r, s, y / x))
        return res

    per_shape, pooled = {}, {}
    print("\n=== per-shape geometric mean (speedup-1, %; positive = first is faster) ===")
    print("%-7s" % "seqlen" + "".join("%18s" % c[2] for c in COMPS))
    for sl in sls:
        cells, per_shape[str(sl)] = [], {}
        for num, den, label in COMPS:
            g = geo([v for _, s, v in ratios(num, den, sl)])
            per_shape[str(sl)][label] = None if g is None else round((g - 1) * 100, 3)
            cells.append("%+17.2f%%" % ((g - 1) * 100) if g else "%18s" % "-")
        print("%-7d " % sl + " ".join(cells))

    print("\n=== pooled over shapes x rounds ===")
    for num, den, label in COMPS:
        g = geo([v for _, _, v in ratios(num, den)])
        pooled[label] = None if g is None else round((g - 1) * 100, 4)
        print("  %-28s %+8.4f%%" % (label, (g - 1) * 100) if g else "  %-28s -" % label)

    print("\n=== bootstrap over rounds (%d reps) ===" % a.bootstrap)
    boot = {}
    rng = random.Random(a.seed + a.session)
    for num, den, label in COMPS:
        per_r = {}
        for r, s, v in ratios(num, den):
            per_r.setdefault(r, []).append(math.log(v))
        keys = sorted(per_r)
        means = sorted(math.exp(statistics.mean(x for r in [rng.choice(keys) for _ in keys]
                                                for x in per_r[r])) - 1
                       for _ in range(a.bootstrap))
        lo, hi = means[int(0.025 * len(means))], means[int(0.975 * len(means))]
        boot[label] = {"lo": round(lo * 100, 3), "hi": round(hi * 100, 3),
                       "excludes_zero": bool(lo > 0 or hi < 0)}
        print("  %-28s [%+7.2f%%, %+7.2f%%]%s" % (label, lo * 100, hi * 100,
                                                 "  excludes 0" if boot[label]["excludes_zero"] else ""))

    raw = sorted((v - 1) * 100 for _, _, v in ratios("sham", "Dc1"))
    sham = {}
    if raw:
        sham = {"n": len(raw), "min": round(raw[0], 3), "max": round(raw[-1], 3),
                "signed_mean": round(statistics.mean(raw), 4),
                "abs_mean": round(statistics.mean(abs(x) for x in raw), 4)}
    print("\nsham (identical copy vs itself): %s" % sham)

    head = pooled.get("Dc1/C")
    worst_shape = min(v["Dc1/C"] for v in per_shape.values() if v.get("Dc1/C") is not None)
    verdict = "GREY"
    if head is not None:
        if head >= 2.0 and boot["Dc1/C"]["lo"] > 0 and worst_shape > -2.0:
            verdict = "PASS -> expand to the 76 entries with a strong baseline"
        elif boot["Dc1/C"]["hi"] < 2.0 or worst_shape <= -2.0:
            verdict = "STOP this Dc1 (no practical gain, or a stable regression)"
    print("\nVERDICT (session %d): %s" % (a.session, verdict))
    print("  pooled Dc1/C %+.4f%%, CI [%+.3f, %+.3f], worst shape %+.3f%%"
          % (head, boot["Dc1/C"]["lo"], boot["Dc1/C"]["hi"], worst_shape))

    (out / ("analysis_session%d.json" % a.session)).write_text(json.dumps({
        "protocol": {"rounds": a.rounds, "iter": a.iter, "warmup": a.warmup,
                     "order": "per-round random permutation + reverse", "seed": a.seed,
                     "session": a.session, "binary_sha256": {t: bytes_hash(p)
                                                             for t, p in exe.items()}},
        "per_shape_pct": per_shape, "pooled_geomean_pct": pooled,
        "bootstrap_pct": boot, "sham": sham, "verdict_one_session": verdict,
        "manifest": manifest}, indent=2))
    print("written:", out / ("analysis_session%d.json" % a.session))
    return 0


def bytes_hash(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


if __name__ == "__main__":
    sys.exit(main())
