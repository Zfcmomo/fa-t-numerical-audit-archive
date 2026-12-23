"""All seven cells in ONE corrected protocol (2026-11-27).

Why: run_fourcell2.py rotated a full palindrome (breaks symmetry); run_prime.py fixed that
but only ran the control cells.  Here A, A', B, B', C, D and a sham go through one
interleaved block, so `D/C` (the headline) is measured under the corrected protocol in the
same session as its own controls.

Tags: A, A2(sham), Ap, B, Bp, C, D  ->  14 slots per round, each round a random permutation
of the tags followed by its reverse (a true palindrome), per-round seed.

Usage: python3 run_omega.py --rounds 7 --iter 100 --warmup 30
"""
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

from run_prime import parse_csv, absmax_of, geo, HERE, SCAN64, PRIME   # frozen, sha256-checked

BUILD = os.path.join(HERE, "build")
COMPS = [("A2", "A", "sham"),
         ("Ap", "A", "rebuild A"),
         ("Bp", "B", "rebuild B"),
         ("B", "A", "B/A offload old build"),
         ("Bp", "Ap", "Bp/Ap offload new build"),
         ("D", "C", "D/C offload under rowwise max"),
         ("C", "A", "C/A cost of rowwise SIMT"),
         ("D", "B", "D/B cost of rowwise mixed"),
         ("D", "A", "D/A composite"),
         ("D", "Ap", "D/Ap composite new baseline")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results_omega"))
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    exe = {"A": os.path.join(SCAN64, "bench-h64-r0-r0"),
           "B": os.path.join(SCAN64, "bench-h64-r12-r4"),
           "Ap": os.path.join(PRIME, "bench-h64-r0-r0-prime"),
           "Bp": os.path.join(PRIME, "bench-h64-r12-r4-prime"),
           "C": os.path.join(BUILD, "bench-h64-r0-r0-exact"),
           "D": os.path.join(BUILD, "bench-h64-r12-r4-exact")}
    for t, p in exe.items():
        if not (os.path.exists(p) and os.access(p, os.X_OK)):
            print("missing binary:", t, p)
            return 2
    exe["A2"] = os.path.join(a.outdir, "shamcopy")
    shutil.copy2(exe["A"], exe["A2"])
    os.chmod(exe["A2"], 0o755)

    tags = ["A", "A2", "Ap", "B", "Bp", "C", "D"]
    env = dict(os.environ, FA_ITER=str(a.iter), FA_WARMUP=str(a.warmup))

    def gpu():
        p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm",
                            "--format=csv,noheader"], capture_output=True, text=True)
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True)
        return (p.stdout.strip() + " | " + q.stdout.strip()).strip(" |")

    print("GPU at start: %s" % gpu())
    per_round = {t: {} for t in tags}
    absmax = {t: set() for t in tags}
    manifest = []
    t0all = time.time()
    for r in range(1, a.rounds + 1):
        rng = random.Random(a.seed * 1000 + r)
        perm = rng.sample(tags, len(tags))
        eff = perm + perm[::-1]
        acc = {t: {} for t in tags}
        g0 = gpu()
        for k, tag in enumerate(eff):
            csv = os.path.join(a.outdir, "run_r%02d_%02d_%s.csv" % (r, k, tag))
            t0 = time.time()
            p = subprocess.run([exe[tag], csv], capture_output=True, text=True, env=env)
            t1 = time.time()
            if p.returncode != 0:
                print("run failed: round %d %s rc=%d\n%s" % (r, tag, p.returncode, p.stderr[-800:]))
                return 3
            vals = parse_csv(csv)
            if not vals:
                print("empty csv:", csv)
                return 3
            for sl, v in vals.items():
                acc[tag].setdefault(sl, []).append(v)
            ab = absmax_of(p.stderr)
            if ab is not None:
                absmax[tag].add(ab)
            manifest.append({"round": r, "slot": k, "tag": tag, "csv": os.path.basename(csv),
                             "t_start": round(t0 - t0all, 3), "t_end": round(t1 - t0all, 3),
                             "wall_s": round(t1 - t0, 3), "absmax": ab,
                             "gpu_before": g0, "gpu_after": gpu()})
        for t in tags:
            per_round[t][r] = {sl: statistics.mean(vs) for sl, vs in acc[t].items()}
        print("round %d/%d done  perm=%s" % (r, a.rounds, ",".join(perm)))

    sls = sorted({sl for t in per_round for r in per_round[t] for sl in per_round[t][r]})

    def ratios(num, den, sl=None):
        out = []
        for r in sorted(set(per_round[num]) & set(per_round[den])):
            for s in ([sl] if sl is not None else sls):
                x = per_round[num][r].get(s)
                y = per_round[den][r].get(s)
                if x and y:
                    out.append((r, s, y / x))
        return out

    per_shape, pooled = {}, {}
    print("\n=== per-shape geometric mean of per-round ratios (speedup-1, %%) ===")
    print("%-7s" % "seqlen" + "".join("%17s" % c[2][:16] for c in COMPS))
    for sl in sls:
        cells = []
        per_shape[str(sl)] = {}
        for num, den, label in COMPS:
            g = geo([v for _, s, v in ratios(num, den, sl)])
            per_shape[str(sl)][label] = None if g is None else round((g - 1) * 100, 3)
            cells.append("%+16.2f%%" % ((g - 1) * 100) if g else "%17s" % "-")
        print("%-7d " % sl + " ".join(cells))

    print("\n=== pooled geometric mean over shapes x rounds ===")
    for num, den, label in COMPS:
        rs = [v for _, _, v in ratios(num, den)]
        g = geo(rs)
        pooled[label] = None if g is None else round((g - 1) * 100, 4)
        print("  %-40s %+8.4f%%  (n=%d)" % (label, (g - 1) * 100, len(rs)))

    print("\n=== bootstrap over rounds (%d reps) ===" % a.bootstrap)
    boot = {}
    rng = random.Random(a.seed)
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
                       "excludes_zero": (lo > 0 or hi < 0)}
        print("  %-40s [%+7.2f%%, %+7.2f%%] %s" %
              (label, lo * 100, hi * 100, "excludes 0" if (lo > 0 or hi < 0) else "includes 0"))

    sham = {}
    raw = sorted((v - 1) * 100 for _, _, v in ratios("A2", "A"))
    if raw:
        sham = {"n": len(raw), "min": round(raw[0], 3), "max": round(raw[-1], 3),
                "q05": round(raw[int(0.05 * (len(raw) - 1))], 3),
                "q95": round(raw[int(0.95 * (len(raw) - 1))], 3),
                "signed_mean": round(statistics.mean(raw), 4),
                "abs_mean": round(statistics.mean(abs(x) for x in raw), 4)}
    print("\nsham distribution: %s" % sham)

    g = {k: 1 + v / 100.0 for k, v in pooled.items() if v is not None}
    ident = {}
    for name, lhs, fac in (("G(D/A)=G(D/C)*G(C/A)", "D/A composite",
                            [("D/C offload under rowwise max", 1), ("C/A cost of rowwise SIMT", 1)]),
                           ("G(D/A)=G(D/Ap)*G(Ap/A)", "D/A composite",
                            [("D/Ap composite new baseline", 1), ("rebuild A", -1)])):
        if lhs in g and all(f in g for f, _ in fac):
            rhs = 1.0
            for f, s in fac:
                rhs *= g[f] if s > 0 else 1.0 / g[f]
            rel = abs(g[lhs] - rhs) / abs(g[lhs])
            ident[name] = {"lhs_pct": round((g[lhs] - 1) * 100, 4),
                           "rhs_pct": round((rhs - 1) * 100, 4),
                           "rel_diff": round(rel, 9), "pass": rel < 5e-4}
            print("  identity %-24s lhs=%+8.4f%% rhs=%+8.4f%% %s" %
                  (name, (g[lhs] - 1) * 100, (rhs - 1) * 100,
                   "PASS" if ident[name]["pass"] else "FAIL"))
    print("\nabsmax per tag:")
    for t in tags:
        print("  %-3s %s" % (t, sorted(absmax[t])))

    with open(os.path.join(a.outdir, "analysis.json"), "w") as f:
        json.dump({"protocol": {"rounds": a.rounds, "iter": a.iter, "warmup": a.warmup,
                                "order": "per-round random permutation + reverse",
                                "seed": a.seed, "slots_per_round": 2 * len(tags)},
                   "tags": tags, "per_shape_pct": per_shape, "pooled_geomean_pct": pooled,
                   "bootstrap_over_rounds_pct": boot, "sham": sham, "identities": ident,
                   "manifest": manifest,
                   "per_round": {t: {str(r): per_round[t][r] for r in sorted(per_round[t])}
                                 for t in tags}}, f, indent=2)
    print("\nwritten:", os.path.join(a.outdir, "analysis.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
