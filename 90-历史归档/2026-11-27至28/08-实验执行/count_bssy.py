"""Is the BSSY:BSYNC = 2:1 ratio in the archive real, or a counting artifact?

The folder-10 review says `count_sass_total.py` listed BSSY twice in WANT and therefore
doubled it (468 -> 936, 1364 -> 2728).  The current WANT list has no duplicate, so the
question has to be settled on the data: count BSSY/BSYNC lines, distinct offsets, and
per-function counts.  If BSSY really has twice as many *distinct* offsets as BSYNC, the
2:1 ratio is real and the review's explanation is wrong; if the offsets repeat, it is an
artifact.

Usage: python count_bssy.py <sass_dir>
"""
import gzip
import os
import re
import sys
from collections import Counter

LINE = re.compile(r"^\s+/\*([0-9a-fA-F]+)\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)")
FUNC = re.compile(r"^\s*Function : (\S+)")


def scan(path):
    func = "<none>"
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = FUNC.match(line)
            if m:
                func = m.group(1)
                continue
            m = LINE.match(line)
            if m:
                rows.append((func, int(m.group(1), 16), m.group(2).split(".")[0]))
    return rows


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    print("%-3s %-8s %8s %8s %8s %8s %8s" %
          ("tag", "class", "lines", "uniq(f,off)", "funcs", "per_func", "note"))
    for tag in ("A", "C", "C2", "D2"):
        p = os.path.join(d, "%s.sass.txt.gz" % tag)
        if not os.path.exists(p):
            continue
        rows = scan(p)
        for cls in ("BSSY", "BSYNC"):
            sel = [(f, o) for f, o, op in rows if op == cls]
            uniq = set(sel)
            per = Counter(f for f, _ in uniq)
            pf = sorted(per.values())
            note = ""
            if len(sel) != len(uniq):
                note = "DUPLICATE lines (same func+offset)"
            print("%-3s %-8s %8d %8d %8d %8s %s" %
                  (tag, cls, len(sel), len(uniq), len(per),
                   "%d..%d" % (pf[0], pf[-1]) if pf else "-", note))
        # how many offsets appear more than once at all
        offs = Counter((f, o) for f, o, op in rows if op in ("BSSY", "BSYNC"))
        dup = [k for k, v in offs.items() if v > 1]
        if dup:
            print("    -> %d (func,offset) pairs carry both/again labels, e.g. %s" %
                  (len(dup), dup[:3]))


if __name__ == "__main__":
    main()
