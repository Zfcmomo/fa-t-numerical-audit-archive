"""Static SASS instruction counts for the four-cell binaries.

Method is identical to the archived 04-evidence/sass_counts.txt (cuobjdump -sass over the
whole binary + regex count), so the numbers stay comparable with the 2026-11-26 archive.

CAVEAT (study doc section 7.2): these are STATIC whole-binary counts over every instantiated
kernel. A delta shows "work moved", it does NOT identify the dynamic bottleneck, and it must
not be written up as attribution.
"""
import re
import subprocess
import sys

CU = "/usr/local/cuda-12.4/bin/cuobjdump"

PATTERNS = [
    ("tf32", "HMMA.1688.F32.TF32"),
    ("fp16", "HMMA.16816.F32"),
    ("mufu", "MUFU.EX2"),
    ("ffma", "FFMA"),
    ("shfl", "SHFL"),
    ("fmax", "FMNMX"),
    ("ldg", "LDG"),
    ("sts", "STS"),
    ("lds", "LDS"),
    ("bar", "BAR.SYNC"),
]

BINS = [
    ("A r0-r0 shared", "../fwd_scan64/bin/bench-h64-r0-r0"),
    ("B r12-r4 shared", "../fwd_scan64/bin/bench-h64-r12-r4"),
    ("C r0-r0 exact", "build/bench-h64-r0-r0-exact"),
    ("D r12-r4 exact", "build/bench-h64-r12-r4-exact"),
]


def main():
    rows = []
    for tag, path in BINS:
        p = subprocess.run([CU, "-sass", path], capture_output=True, text=True)
        if p.returncode != 0 or not p.stdout.strip():
            print("cuobjdump failed for", path)
            return 2
        sass = p.stdout
        counts = {k: len(re.findall(re.escape(pat), sass)) for k, pat in PATTERNS}
        rows.append((tag, counts))

    keys = [k for k, _ in PATTERNS]
    print("%-18s %s" % ("variant", " ".join("%7s" % k for k in keys)))
    for tag, c in rows:
        print("%-18s %s" % (tag, " ".join("%7d" % c[k] for k in keys)))
    print()
    base = dict(rows)
    print("=== deltas vs the shared-max counterpart (same R) ===")
    for exact, shared in (("C r0-r0 exact", "A r0-r0 shared"), ("D r12-r4 exact", "B r12-r4 shared")):
        ce, cs = base[exact], base[shared]
        print("%-16s vs %-16s : %s" % (exact, shared,
              "  ".join("%s %+d" % (k, ce[k] - cs[k]) for k in keys if ce[k] != cs[k])))
    print()
    print("=== B vs A (tensorization only, same shared max) ===")
    print("  ".join("%s %+d" % (k, base["B r12-r4 shared"][k] - base["A r0-r0 shared"][k])
                    for k in keys if base["B r12-r4 shared"][k] != base["A r0-r0 shared"][k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
