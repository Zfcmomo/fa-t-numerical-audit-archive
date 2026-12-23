"""Is a rebuild against the patched headers (macro off) the same binary, semantically?

Compares the kernel's f32 output for the *same* deterministic input across four binaries:

    A  (old build, pristine tree)      vs  A' (new build, patched tree, FLASH_EXACT_ROW_MAX=0)
    B  (old build, pristine tree)      vs  B' (same)
    C  (new build, FLASH_EXACT_ROW_MAX=1) -- reported for contrast only

The input comes from the harness itself: `at::manual_seed(1234)` then `at::rand` for q/k/v,
so every binary sees the same tensors.  `FA_DUMP_QKV=1` also dumps q/k/v, which is checked
first -- if the inputs differ, nothing else means anything.

Criterion: `out` must be **bit-identical** between A and A', and between B and B'.  Bit
equality is the right bar here because every step is deterministic IEEE arithmetic; any real
change in the non-exact path would show up as a differing bit somewhere in 262144 values.

Usage: python3 check_rebuild_equiv.py [--outdir dumps_equiv]
Exit 0 iff A==A' and B==B' bitwise and all four saw identical q/k/v.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN64 = os.path.join(HERE, "..", "fwd_scan64", "bin")
PRIME = os.path.join(HERE, "build_prime")
SEQLEN = 1024
HEADDIM = 64
N = 1 * SEQLEN * 4 * HEADDIM          # elements of the dumped f32 output


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, n):
    a = array("f")
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != n * 4:
        raise SystemExit("%s: expected %d bytes, got %d" % (path, n * 4, len(raw)))
    a.frombytes(raw)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(HERE, "dumps_equiv"))
    args = ap.parse_args()

    exe = {"A": os.path.join(SCAN64, "bench-h64-r0-r0"),
           "B": os.path.join(SCAN64, "bench-h64-r12-r4"),
           "Ap": os.path.join(PRIME, "bench-h64-r0-r0-prime"),
           "Bp": os.path.join(PRIME, "bench-h64-r12-r4-prime"),
           "C": os.path.join(HERE, "build", "bench-h64-r0-r0-exact")}
    rep = {}
    for tag, path in exe.items():
        if not (os.path.exists(path) and os.access(path, os.X_OK)):
            print("missing binary:", tag, path)
            return 2
        d = os.path.join(args.outdir, tag)
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ, FA_ITER="1", FA_WARMUP="0",
                   FA_DUMP_SEQLEN=str(SEQLEN), FA_DUMP_DIR=d, FA_DUMP_QKV="1")
        csv = os.path.join(d, "run.csv")
        p = subprocess.run([path, csv], capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print("%s: rc=%d\n%s" % (tag, p.returncode, p.stderr[-1500:]))
            return 3
        base = "out_h%d_s%d" % (HEADDIM, SEQLEN)
        f_out = os.path.join(d, base + ".bin")
        if not os.path.exists(f_out):
            print("%s: no dump; stderr head:\n%s" % (tag, p.stderr[:1500]))
            return 4
        rep[tag] = {"exe": path, "exe_sha256": sha(path)[:16],
                    "out_sha256": sha(f_out), "out_bytes": os.path.getsize(f_out)}
        for nm in ("q", "k", "v"):
            f = os.path.join(d, "%s_%s.bin" % (base, nm))
            rep[tag][nm + "_sha256"] = sha(f) if os.path.exists(f) else None

    print("%-3s %-16s %-16s %s" % ("tag", "exe_sha256[:16]", "out_sha256[:16]", "q/k/v same"))
    qkv_ref = None
    for tag in ("A", "Ap", "B", "Bp", "C"):
        r = rep[tag]
        if qkv_ref is None:
            qkv_ref = (r["q_sha256"], r["k_sha256"], r["v_sha256"])
        same = (r["q_sha256"], r["k_sha256"], r["v_sha256"]) == qkv_ref
        r["inputs_identical"] = same
        print("%-3s %-16s %-16s %s" % (tag, r["exe_sha256"], r["out_sha256"][:16],
                                       "yes" if same else "NO"))

    ok = all(rep[t]["inputs_identical"] for t in rep)
    verdict = {}
    for lhs, rhs, label in (("A", "Ap", "A vs A'"), ("B", "Bp", "B vs B'")):
        same = rep[lhs]["out_sha256"] == rep[rhs]["out_sha256"]
        if same:
            verdict[label] = {"bit_identical": True, "n_diff": 0}
        else:
            a = load(os.path.join(args.outdir, lhs, "out_h%d_s%d.bin" % (HEADDIM, SEQLEN)), N)
            b = load(os.path.join(args.outdir, rhs, "out_h%d_s%d.bin" % (HEADDIM, SEQLEN)), N)
            diffs = [(i, a[i], b[i]) for i in range(N) if a[i] != b[i]]
            worst = max((abs(x - y) for _, x, y in diffs), default=0.0)
            verdict[label] = {"bit_identical": False, "n_diff": len(diffs), "max_abs": worst,
                              "first": diffs[:3]}
        ok = ok and verdict[label]["bit_identical"]
        print("%-8s bit_identical=%s %s" % (label, verdict[label]["bit_identical"],
                                            "" if verdict[label]["bit_identical"] else verdict[label]))

    # C is expected to differ from A: it is the exact-row-max build
    verdict["C vs A"] = {"bit_identical": rep["C"]["out_sha256"] == rep["A"]["out_sha256"],
                         "note": "expected to differ (exact row max)"}
    print("(for contrast) C vs A bit_identical=%s" % verdict["C vs A"]["bit_identical"])

    out = {"seqlen": SEQLEN, "headdim": HEADDIM, "elements": N,
           "variants": rep, "verdict": verdict, "pass": ok}
    with open(os.path.join(args.outdir, "equivalence.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nwritten:", os.path.join(args.outdir, "equivalence.json"))
    print("RESULT:", "PASS (macro-off rebuild is bit-identical to the original)"
          if ok else "FAIL (rebuild changed the numbers -- cross-build comparison invalid)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
