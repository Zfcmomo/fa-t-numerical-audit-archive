"""Same-build control for the four-cell ablation (2026-11-27).

Why this exists
---------------
Cells C/D were built from a **patched** tree; cells A/B are older binaries built before the
patch.  So `D/C` and `B/A` come from different builds, and the review correctly flagged that
as a confound: the patch also touches interfaces, indexing and static_asserts, so "macro
off" is not the same thing as "source untouched".

Here `A'` and `B'` are built from the SAME patched tree as C/D with FLASH_EXACT_ROW_MAX=0,
from `.cu` sources that are **byte-identical** to A/B's sources (sha256 checked).  So:

    A'/A  -> what a rebuild alone costs
    B'/B  -> same, for the mixed S path
    B'/A' -> the offload contrast measured entirely inside the new build

If A'~=A, B'~=B and B'/A'~=B/A, the cross-build worry is closed and `D/C` can be compared
with `B/A` legitimately.

Protocol fix over run_fourcell2.py
----------------------------------
That runner built the palindrome first and then rotated the *whole* sequence; for most
rotations the result is no longer symmetric about the time centre, so the drift-cancelling
claim did not hold.  Here each round draws a random permutation of the tags and appends its
reverse -- a true palindrome -- with a per-round seed.  Wall-clock start/end of every run is
recorded because slot symmetry is only a proxy for time symmetry.

Usage
    python3 run_prime.py --rounds 7 --iter 100 --warmup 30
    python3 run_prime.py --rounds 1 --iter 10 --warmup 2      # smoke
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN64 = os.path.join(HERE, "..", "fwd_scan64", "bin")
PRIME = os.path.join(HERE, "build_prime")


def parse_csv(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("DataType"):
                continue
            p = line.split(",")
            if len(p) < 8:
                continue
            try:
                out[int(p[4])] = float(p[7])
            except ValueError:
                continue
    return out


def absmax_of(stderr):
    m = re.search(r"absmax=([0-9.eE+-]+)", stderr)
    return float(m.group(1)) if m else None


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results_prime"))
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    exe = {
        "A": os.path.join(SCAN64, "bench-h64-r0-r0"),
        "B": os.path.join(SCAN64, "bench-h64-r12-r4"),
        "Ap": os.path.join(PRIME, "bench-h64-r0-r0-prime"),
        "Bp": os.path.join(PRIME, "bench-h64-r12-r4-prime"),
    }
    for t, p in exe.items():
        if not (os.path.exists(p) and os.access(p, os.X_OK)):
            print("missing binary:", t, p)
            return 2
    a2 = os.path.join(args.outdir, "bench-h64-r0-r0-shamcopy")
    shutil.copy2(exe["A"], a2)
    os.chmod(a2, 0o755)
    exe["A2"] = a2

    tags = ["A", "A2", "Ap", "B", "Bp"]
    env = dict(os.environ, FA_ITER=str(args.iter), FA_WARMUP=str(args.warmup))

    def gpu_state():
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm",
                                "--format=csv,noheader"], capture_output=True, text=True)
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                                "--format=csv,noheader"], capture_output=True, text=True)
            return (p.stdout.strip() + " | " + q.stdout.strip()).strip(" |")
        except Exception as e:                                    # noqa: BLE001
            return "nvidia-smi failed: %r" % (e,)

    print("GPU at start: %s" % gpu_state())
    per_round = {t: {} for t in tags}
    absmax = {t: set() for t in tags}
    manifest = []
    t_start = time.time()

    for r in range(1, args.rounds + 1):
        rng = random.Random(args.seed * 1000 + r)     # per-round permutation
        perm = rng.sample(tags, len(tags))
        eff = perm + perm[::-1]                       # true palindrome
        acc = {t: {} for t in tags}
        gpu_before = gpu_state()
        for k, tag in enumerate(eff):
            csv = os.path.join(args.outdir, "run_r%02d_%02d_%s.csv" % (r, k, tag))
            t0 = time.time()
            p = subprocess.run([exe[tag], csv], capture_output=True, text=True, env=env)
            t1 = time.time()
            if p.returncode != 0:
                print("run failed: round %d %s rc=%d" % (r, tag, p.returncode))
                print(p.stderr[-800:])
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
            manifest.append({"round": r, "slot": k, "tag": tag,
                             "csv": os.path.basename(csv),
                             "t_start": round(t0 - t_start, 3), "t_end": round(t1 - t_start, 3),
                             "wall_s": round(t1 - t0, 3), "absmax": ab,
                             "gpu_before": gpu_before,
                             "gpu_after": gpu_state()})
        for t in tags:
            per_round[t][r] = {sl: statistics.mean(vs) for sl, vs in acc[t].items()}
        print("round %d/%d done  perm=%s" % (r, args.rounds, ",".join(perm)))

    sls = sorted({sl for t in per_round for r in per_round[t] for sl in per_round[t][r]})

    def ratios(num, den, sl=None):
        out = []
        for r in sorted(set(per_round[num]) & set(per_round[den])):
            for s in ([sl] if sl is not None else sls):
                a = per_round[num][r].get(s)
                b = per_round[den][r].get(s)
                if a and b:
                    out.append((r, s, b / a))
        return out

    comps = [("A2", "A", "sham (same binary, two names)"),
             ("Ap", "A", "rebuild effect, cell A"),
             ("Bp", "B", "rebuild effect, cell B"),
             ("B", "A", "offload, old build"),
             ("Bp", "Ap", "offload, new build"),
             ("Bp", "A", "offload, cross build"),
             ("B", "Ap", "offload, cross build (mirror)")]

    per_shape, pooled = {}, {}
    print("\n=== per-shape geometric mean of per-round ratios (speedup-1, %%) ===")
    hdr = "%-7s" % "seqlen" + "".join("%14s" % c[2][:13] for c in comps)
    print(hdr)
    for sl in sls:
        cells = []
        per_shape[str(sl)] = {}
        for num, den, label in comps:
            rs = [v for _, s, v in ratios(num, den, sl)]
            g = geo(rs)
            per_shape[str(sl)][label] = None if g is None else round((g - 1) * 100, 3)
            cells.append("%+13.2f%%" % ((g - 1) * 100) if g else "%14s" % "-")
        print("%-7d " % sl + " ".join(cells))

    print("\n=== pooled geometric mean over shapes x rounds (equal weight) ===")
    for num, den, label in comps:
        rs = [v for _, _, v in ratios(num, den)]
        g = geo(rs)
        pooled[label] = None if g is None else round((g - 1) * 100, 4)
        print("  %-38s %+8.4f%%  (n=%d)" % (label, (g - 1) * 100, len(rs)))

    # bootstrap over rounds (round is the independent unit: one process launch each)
    print("\n=== bootstrap over rounds (%d reps, resampling rounds) ===" % args.bootstrap)
    boot = {}
    rng = random.Random(args.seed)
    for num, den, label in comps:
        per_r = {}
        for r, s, v in ratios(num, den):
            per_r.setdefault(r, []).append(math.log(v))
        keys = sorted(per_r)
        means = []
        for _ in range(args.bootstrap):
            pick = [rng.choice(keys) for _ in keys]
            vals = [x for r in pick for x in per_r[r]]
            means.append(math.exp(statistics.mean(vals)) - 1)
        means.sort()
        lo, hi = means[int(0.025 * len(means))], means[int(0.975 * len(means))]
        boot[label] = {"lo": round(lo * 100, 3), "hi": round(hi * 100, 3),
                       "excludes_zero": (lo > 0 or hi < 0)}
        print("  %-38s [%+7.2f%%, %+7.2f%%] %s" %
              (label, lo * 100, hi * 100, "excludes 0" if (lo > 0 or hi < 0) else "includes 0"))

    # sham distribution: the signed mean is a bias, not a noise floor
    sham = {}
    raw = sorted((v - 1) * 100 for _, _, v in ratios("A2", "A"))
    if raw:
        sham = {"n": len(raw), "min": round(raw[0], 3), "max": round(raw[-1], 3),
                "q05": round(raw[int(0.05 * (len(raw) - 1))], 3),
                "q95": round(raw[int(0.95 * (len(raw) - 1))], 3),
                "signed_mean": round(statistics.mean(raw), 4),
                "abs_mean": round(statistics.mean(abs(x) for x in raw), 4)}
    print("\nsham distribution (per shape-round): %s" % sham)

    # identities: any contrast composed of two others must reproduce itself
    #   1) G(B/A)   = G(B/Ap) * G(Ap/A)
    #   2) G(Bp/Ap) = G(Bp/A) / G(Ap/A)
    g = {k: 1 + v / 100.0 for k, v in pooled.items() if v is not None}
    ident = {}
    l1, l2, l3, l4, l5 = ("offload, old build", "offload, cross build (mirror)",
                          "rebuild effect, cell A", "offload, new build", "offload, cross build")
    for name, lhs, rhs in (
            ("G(B/A)=G(B/Ap)*G(Ap/A)", l1, g.get(l2, 1) * g.get(l3, 1)),
            ("G(Bp/Ap)=G(Bp/A)/G(Ap/A)", l4, g.get(l5, 1) / g.get(l3, 1))):
        if lhs in g:
            rel = abs(g[lhs] - rhs) / max(abs(g[lhs]), 1e-12)
            ident[name] = {"lhs_pct": round((g[lhs] - 1) * 100, 4),
                           "rhs_pct": round((rhs - 1) * 100, 4),
                           "rel_diff": round(rel, 9), "pass": rel < 5e-4}
            print("  identity %-26s lhs=%+8.4f%% rhs=%+8.4f%%  %s" %
                  (name, (g[lhs] - 1) * 100, (rhs - 1) * 100,
                   "PASS" if ident[name]["pass"] else "FAIL"))

    print("\nabsmax per tag (same seed+input -> A/Ap must agree, B/Bp must agree):")
    for t in tags:
        print("  %-3s %s" % (t, sorted(absmax[t])))

    out = {"protocol": {"rounds": args.rounds, "iter": args.iter, "warmup": args.warmup,
                        "order": "per-round random permutation + its reverse (true palindrome)",
                        "seed": args.seed},
           "tags": tags, "per_shape_pct": per_shape, "pooled_geomean_pct": pooled,
           "bootstrap_over_rounds_pct": boot, "sham": sham,
           "manifest": manifest,
           "per_round": {t: {str(r): per_round[t][r] for r in sorted(per_round[t])} for t in tags}}
    path = os.path.join(args.outdir, "analysis.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nwritten:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
