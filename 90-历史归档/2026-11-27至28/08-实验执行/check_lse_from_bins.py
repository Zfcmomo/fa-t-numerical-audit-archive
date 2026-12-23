"""Independent re-read of the archived counterexample tensors (no GPU, no numpy).

Checks three things the delivery text asserts:

1. which heads/variants really have 960 bad output rows and which are exactly 1;
2. the *analytic* LSE of every head, and whether variants that fix O also match
   LSE -- the review claimed the mixed Tensor/SIMT path keeps a ~0.86% LSE
   deficit even when O is exactly right;
3. that the failure row set is exactly {r : r % 16 != 0}.

Layout: out  = (batch, seqlen, nheads, headdim) float32
        lse  = (batch, nheads, seqlen)         float32
Inputs: b=1, s=1024, h=4, d=64, scale=1/8, non-causal.
  head0: Q row = [4]*64 if r%16==0 else [0]*64 ; K = [4]*64
  head1: Q row = [1.5]*64 if r%16==0 else [0]*64 ; K = [1.5]*64
  head2: Q = [0]*64 ; K = [4]*64
  head3: LCG uniform, not checked analytically here
"""
import os
import struct
import sys
from array import array
from math import log

B, S, H, D = 1, 1024, 4, 64
SCALE = 1.0 / 8.0
VARIANTS = [
    ("A", "results", "bench-inv-h64-r0-r0"),
    ("B", "results", "bench-inv-h64-r12-r4"),
    ("C", "results_exact", "bench-inv-h64-r0-r0-exact"),
    ("D", "results_exact", "bench-inv-h64-r12-r4-exact"),
    ("C2", "results_exact_redux", "bench-inv-h64-r0-r0-exact-redux"),
    ("D2", "results_exact_redux", "bench-inv-h64-r12-r4-exact-redux"),
]


def load(path, n):
    a = array("f")
    with open(path, "rb") as f:
        raw = f.read()
    assert len(raw) == n * 4, (path, len(raw))
    a.frombytes(raw)
    return a


def analytic_lse(head, r):
    """Exact LSE (float64) for the constructed inputs."""
    if r % 16 == 0:
        if head == 0:
            logit = 64 * 4.0 * 4.0 * SCALE          # 128
        elif head == 1:
            logit = 64 * 1.5 * 1.5 * SCALE          # 18
        else:
            logit = 0.0
    else:
        logit = 0.0
    # every key has the same logit for these heads -> LSE = logit + ln(S)
    return logit + log(S)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    res = {}
    for tag, sub, name in VARIANTS:
        d = os.path.join(root, sub)
        out = load(os.path.join(d, name + "_out.bin"), B * S * H * D)
        lse = load(os.path.join(d, name + "_lse.bin"), B * H * S)
        res[tag] = (out, lse)

    print("%-4s %-6s %-8s %-9s %-12s %-12s %s" %
          ("var", "head", "badrows", "max|O-1|", "lse_row0", "lse_exact", "lse_delta"))
    summary = {}
    for tag, (out, lse) in res.items():
        for h in range(H):
            bad, worst = 0, 0.0
            bad_rows = []
            for r in range(S):
                base = ((0 * S + r) * H + h) * D
                w = 0.0
                for dd in range(D):
                    v = out[base + dd]
                    e = abs(v - 1.0)
                    if e > w:
                        w = e
                if w > 1e-3:
                    bad += 1
                    bad_rows.append(r)
                if w > worst:
                    worst = w
            l0 = lse[(0 * H + h) * S + 0]
            ex = analytic_lse(h, 0) if h in (0, 1, 2) else float("nan")
            delta = l0 - ex if ex == ex else float("nan")
            rowset_ok = set(bad_rows) == {r for r in range(S) if r % 16 != 0} if bad else True
            summary[(tag, h)] = {"bad_rows": bad, "max_abs": worst,
                                 "rowset_matches_mod16": rowset_ok,
                                 "lse_row0": l0,
                                 "lse_exact_row0": ex, "lse_delta": delta}
            print("%-4s %-6d %-8d %-9.3g %-12.9g %-12.9g %-+.9g" %
                  (tag, h, bad, worst, l0, ex, delta))

    # high-row LSE consistency across a few r (r%16==0) on head0
    print("\nhead0 LSE at rows r%16==0 (should all equal 134.931471806):")
    for tag, (out, lse) in res.items():
        vals = [lse[(0 * H + 0) * S + r] for r in (0, 16, 32, 1008)]
        print("  %-3s %s" % (tag, " ".join("%.9f" % v for v in vals)))
    print("\nhead1 LSE at rows r%16==0 (should all equal 18+ln(1024)=24.931471806):")
    for tag, (out, lse) in res.items():
        vals = [lse[(0 * H + 1) * S + r] for r in (0, 16, 32, 1008)]
        print("  %-3s %s" % (tag, " ".join("%.9f" % v for v in vals)))

    # O == 1 exactly? count rows whose D values are all bitwise 1.0
    print("\nrows with all 64 outputs bitwise 1.0 (per head):")
    for tag, (out, lse) in res.items():
        counts = []
        for h in range(H):
            c = 0
            for r in range(S):
                base = ((0 * S + r) * H + h) * D
                if all(out[base + dd] == 1.0 for dd in range(D)):
                    c += 1
            counts.append(c)
        print("  %-3s %s" % (tag, counts))

    import json
    with open(os.path.join(root, "executor_relse_check.json"), "w", encoding="utf-8") as f:
        json.dump({"%s/h%d" % k: v for k, v in summary.items()}, f, indent=2)
    print("\nwritten:", os.path.join(root, "executor_relse_check.json"))


if __name__ == "__main__":
    main()
