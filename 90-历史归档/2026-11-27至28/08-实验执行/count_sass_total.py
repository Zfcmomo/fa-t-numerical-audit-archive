"""Independent count of SASS instruction classes in the archived disassembly.

Reads the gzipped `cuobjdump -sass` dumps in 09-独立复核-2026-11-27/sass and
prints whole-binary counts, so the claim "496 WARPSYNC explains the slowdown"
can be checked against ALL instructions rather than a hand-picked subset.
"""
import gzip
import json
import os
import re
import sys

INSN = re.compile(r"^\s+/\*[0-9a-fA-F]+\*/\s+(!?@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)")
WANT = ["WARPSYNC", "BSSY", "BSYNC", "BRA", "SHFL", "REDUX", "FMNMX", "MUFU",
        "UMOV", "UIADD3", "LDG", "STS", "LDS", "BAR"]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    out = {}
    for tag in ["A", "A2", "B", "C", "C2", "D", "D2"]:
        p = os.path.join(d, "%s.sass.txt.gz" % tag)
        if not os.path.exists(p):
            continue
        cnt = {"total": 0}
        for w in WANT:
            cnt[w] = 0
        funcs = 0
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip().startswith("Function :"):
                    funcs += 1
                m = INSN.match(line)
                if not m:
                    continue
                cnt["total"] += 1
                op = m.group(2).split(".")[0]
                for w in WANT:
                    if op == w:
                        cnt[w] += 1
        cnt["functions"] = funcs
        out[tag] = cnt
    tags = [t for t in ["A", "B", "C", "C2", "D", "D2"] if t in out]
    print("%-12s" % "class" + "".join("%9s" % t for t in tags))
    for k in ["total", "functions", "WARPSYNC", "BSSY", "BSYNC", "BRA", "SHFL",
              "REDUX", "FMNMX", "MUFU", "UMOV", "UIADD3", "LDG", "STS", "LDS", "BAR"]:
        print("%-12s" % k + "".join("%9d" % out[t].get(k, -1) for t in tags))
    with open(os.path.join(d, "recount_by_executor.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwritten:", os.path.join(d, "recount_by_executor.json"))


if __name__ == "__main__":
    main()
