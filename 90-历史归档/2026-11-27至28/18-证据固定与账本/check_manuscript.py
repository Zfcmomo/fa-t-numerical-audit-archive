"""Check the manuscript against the data ledger; read-only.

Why this is not a "does the string appear anywhere" check any more
------------------------------------------------------------------
The previous version tested `rendered_value in whole_document`, so an edit that
corrupted the real claim while leaving the right number in an unrelated footnote still
passed.  The reviewer demonstrated exactly that (all 65 checks green after replacing
every `-2.6693%` with `-9.9999%` and keeping one copy in a trailing note).

This version binds every number to its citation:
  * a citation is `[ledger.id]` inside backticks;
  * the rendered value must occur on a line that also carries that citation;
  * a `prediction` entry may only be cited on a line that says 预测/prediction
    (so a model prediction cannot be quoted as a measurement).

`--self-test` mutates a copy of the manuscript in memory and asserts that each
mutation is caught, so the checker cannot silently regress.

Exit codes: 0 clean, 1 missing id, 2 number/binding mismatch, 3 broken link,
4 self-test failure.
"""
from __future__ import print_function
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEDGER = HERE / "数据账本.json"
MS = ROOT / "16-稿件" / "数值审计与性能边界-初稿-2026-11-28.md"
MINUS = "\u2212"


def typo(s):
    return s.replace("-", MINUS)


def f(v, nd):
    return typo("%.*f" % (nd, v))


def pct(v):
    return typo("%+.4f" % v) + "%"


def sci(v, nd):
    mant, _, exp = ("%.*e" % (nd, v)).partition("e")
    e = int(exp)
    return "%se%s%d" % (mant, MINUS if e < 0 else "+", abs(e))


def ci(s):
    return typo(s)


# (ledger id, renderer) -- the rendered string must appear on a line citing the id
CHECKS = [
    ("probe.n_cases", lambda v: "%d" % v),
    ("probe.n_raw_eq_rz", lambda v: "%d/12" % v),
    ("probe.n_raw_ne_rn", lambda v: "%d/12" % v),
    ("probe.c4.raw", lambda v: f(v, 10)),
    ("probe.implied_delta", lambda v: sci(v, 4)),
    ("t1.obs.A.rows_over", lambda v: "%d" % v),
    ("t1.obs.C.o_max", lambda v: sci(v, 2)),
    ("t1.pred.head1_inf_vs_bad", lambda v: str(v)),
    ("m36.layers", lambda v: "%d" % v),
    ("m36.pass.A", lambda v: "%d/36" % v),
    ("m36.pass.B", lambda v: "%d/36" % v),
    ("m36.pass.C", lambda v: "%d/36" % v),
    ("m36.span_p50", lambda v: f(v, 1)),
    ("m36.span_max", lambda v: f(v, 1)),
    ("m36.corr_lse_span", lambda v: f(v, 6)),
    ("m36.corr_lse_logit", lambda v: f(v, 6)),
    ("m36.loo.drop_L2W0G2.span", lambda v: f(v, 4)),
    ("m36.loo.drop_L2W0G2.logit", lambda v: f(v, 4)),
    ("m36.loo.span_min", lambda v: f(v, 4)),
    ("m36.loo.span_max", lambda v: f(v, 4)),
    ("m36.maxabs.L1W0G0", lambda v: f(v, 2)),
    ("m36.maxabs.L2W0G2", lambda v: f(v, 2)),
    ("a36.lse_p50.D", lambda v: sci(v, 4)),
    ("a36.lse_p50.C", lambda v: sci(v, 2)),
    ("a36.lse_max.C", lambda v: sci(v, 2)),
    ("a36.pass.noncausal.D", lambda v: "%d/36" % v),
    ("a36.pass.noncausal.Dc0s", lambda v: "%d/36" % v),
    ("a36.pass.noncausal.Dc1", lambda v: "%d/36" % v),
    ("a36.pass.causal.Dc1causal", lambda v: "%d/3" % v),
    ("a36.pass.causal.Dcausal", lambda v: "%d/3" % v),
    ("a36.lse_p50.Dc1", lambda v: sci(v, 4)),
    ("a36.lse_max.Dc1", lambda v: sci(v, 4)),
    ("a36.o_p50.Dc1", lambda v: sci(v, 5)),
    ("a36.o_max.Dc1", lambda v: sci(v, 5)),
    ("a36.dc1_over_c_lse", lambda v: "%d" % round(v)),
    ("a36.diag12", lambda v: "%d/12" % v),
    ("model.worst_joint", lambda v: f(v, 4)),
    ("model.worst_lse", lambda v: f(v, 5)),
    ("six.reduction_min", lambda v: f(v, 1)),
    ("six.reduction_max", lambda v: f(v, 1)),
    ("syn.Dc1.pct", pct),
    ("syn.Dc1.ci", ci),
    ("syn.sham.pct", pct),
    ("syn.csv_count", lambda v: "%d" % v),
    ("v5.H4_c0.pct", pct),
    ("v5.H4_c1.pct", pct),
    ("v5.H12_c0.pct", pct),
    ("v5.H12_c1.pct", pct),
    ("layer.keys", lambda v: "%d" % v),
    ("layer.measurements", lambda v: "%d" % v),
    ("layer.Dc1.api.pct", pct),
    ("layer.Dc1.graph.pct", pct),
    ("layer.Dc1.api.ci_hier", ci),
    ("layer.Dc1.graph.ci_hier", ci),
    ("layer.Dc1.api.session1", lambda v: f(v, 3)),
    ("layer.Dc1.api.session2", lambda v: f(v, 3)),
    ("layer.Dc1.api.session3", lambda v: f(v, 3)),
    ("layer.sham.api.pct", pct),
    ("layer.sham.graph.pct", pct),
    ("layer.Dc1.api.seed_spread", lambda v: f(v, 4)),
    ("sass.c0s_delta", lambda v: "+%d" % v),
    ("sass.c0s_delta_pct", lambda v: f(v, 3)),
    ("sass.delta", lambda v: f(v, 2)),
]

CITE_SPAN = re.compile(r"`([^`\n]+)`")
INNER_ID = re.compile(r"\[([a-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_*]+)+)\]")


def ids_in(line):
    """Citations may share one pair of backticks: `[a] [b]`."""
    out = []
    for span in CITE_SPAN.findall(line):
        out.extend(INNER_ID.findall(span))
    return out
LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
PRED_WORDS = ("预测", "prediction")


def cited_ids(text):
    """Every citation token in the manuscript, plus the ones that resolve to nothing."""
    seen, missing = [], []
    return seen, missing


def validate(text, ledger, docs):
    by_id = {e["id"]: e for e in ledger["entries"]}
    lines = text.split("\n")

    cited, missing = set(), []
    tokens = []
    for line in lines:
        tokens.extend(ids_in(line))
    for token in tokens:
        if "*" in token:
            prefix, suffix = token.split("*", 1)
            suffix = suffix.lstrip("*")
            if not any(k.startswith(prefix) and k.endswith(suffix) for k in by_id):
                missing.append(token)
            cited.add(token)
            continue
        if token not in by_id:
            missing.append(token)
        cited.add(token)
    if missing:
        return 1, ["MISSING ids in ledger: %r" % (missing,)]

    bad = []
    for eid, render in CHECKS:
        if eid not in by_id:
            bad.append("%s: no such id" % eid)
            continue
        value = by_id[eid]["value"]
        try:
            want = render(value)
        except Exception as exc:                      # noqa: BLE001
            bad.append("%s: cannot render %r: %s" % (eid, value, exc))
            continue
        bound = [ln for ln in lines if eid in ids_in(ln)]
        if not bound:
            bad.append("%s: no line cites it" % eid)
            continue
        if not any(want in ln for ln in bound):
            bad.append("%s: %r is not on a line citing it (found on %d citing lines)"
                       % (eid, want, len(bound)))

    # predictions may not be quoted as measurements
    for eid in sorted(cited):
        if "*" in eid or eid not in by_id:
            continue
        if by_id[eid]["kind"] != "prediction":
            continue
        for ln in lines:
            if eid in ids_in(ln):
                if not any(w in ln for w in PRED_WORDS):
                    bad.append("%s: is a prediction but its line does not say so" % eid)

    if bad:
        return 2, ["NUMBER/BINDING MISMATCH:"] + ["  " + b for b in bad]

    broken = []
    for doc, doc_text in docs:
        for m in LINK_RE.finditer(doc_text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (doc.parent / target).resolve().exists():
                broken.append("%s -> %s" % (doc.name, target))
    if broken:
        return 3, ["BROKEN links: %r" % (broken,)]
    return 0, ["ids cited: %d (all present)" % len(cited),
               "numbers bound to citations: %d (all correct)" % len(CHECKS),
               "links: all resolve (%d docs)" % len(docs)]


# ------------------------------------------------------------------ self test
def self_test():
    """Apply known-bad mutations and require each to be caught."""
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    original = MS.read_text(encoding="utf-8")
    docs = [(MS, original)]
    code, msgs = validate(original, ledger, docs)
    if code != 0:
        print("BASELINE FAILED (fix the manuscript first):")
        for m in msgs:
            print("  " + m)
        return 4
    print("baseline: clean")

    cases = []

    # 1. corrupt a number in place, leaving a stale copy elsewhere
    victim = typo("%+.4f" % ledger["entries"][0]["value"]) if False else None
    id_val = {e["id"]: e["value"] for e in ledger["entries"]}
    bad_pct = typo("%+.4f" % id_val["layer.Dc1.api.pct"]) + "%"
    mutated = original.replace(bad_pct, typo("-9.9999") + "%")
    mutated += "\n\n备注：此前记录的数值为 %s。\n" % bad_pct
    cases.append(("number corrupted in place, correct copy moved to a footnote",
                  mutated, 2))

    # 2. correct number on the wrong line: drop it from the citing line, keep it elsewhere
    line_ok = [ln for ln in original.split("\n")
               if "layer.Dc1.api.pct" in ln and bad_pct in ln]
    if len(line_ok) == 1:
        stripped = original.replace(line_ok[0], line_ok[0].replace(bad_pct, "（见下表）"))
        stripped += "\n\n附注：%s。\n" % bad_pct
        cases.append(("correct value only in an unrelated note", stripped, 2))

    # 3. delete a citation entirely -> the number is no longer bound
    cite = "`[layer.Dc1.api.pct]`"
    if cite in original:
        cases.append(("citation removed", original.replace(cite, "", 1), 2))

    # 4. cite an id the ledger does not have
    cases.append(("unknown ledger id",
                  original + "\n\n`[no.such.entry]`\n", 1))

    # 5. quote a prediction as if measured
    pred = "t1.pred.maxerr.h3"
    pred_line = [ln for ln in original.split("\n") if pred in ln]
    if pred_line:
        cases.append(("prediction quoted as observation",
                      original.replace(pred_line[0],
                                       pred_line[0].replace("预测", "实测")), 2))

    # 6. break a relative link
    cases.append(("broken relative link",
                  original.replace("](../18-证据固定与账本/数据账本.md)",
                                   "](../18-证据固定与账本/nope.md)"), 3))

    failures = 0
    for name, text, want in cases:
        code, _ = validate(text, ledger, [(MS, text)])
        ok = (code == want)
        print("  %-58s exit=%d want=%d %s" % (name, code, want, "OK" if ok else "MISSED"))
        if not ok:
            failures += 1
    if failures:
        print("SELF-TEST FAILED: %d mutation(s) not caught" % failures)
        return 4
    print("SELF-TEST OK: %d/%d mutations caught" % (len(cases), len(cases)))
    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):        # Windows console defaults to GBK
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--self-test" in sys.argv:
        return self_test()
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    text = MS.read_text(encoding="utf-8")
    docs = [(MS, text)]
    extra = [ROOT / "README.md", HERE / "证据固定记录-2026-11-28.md",
             ROOT / "02-实验设计" / "预登记-机会筛查-oracle与外部基线-2026-11-28.md",
             ROOT / "20-机会筛查" / "证据-机会筛查-2026-11-28.md",
             ROOT / "21-复核-机会筛查与契约" / "执行者核对-2026-11-28.md",
             ROOT / "17-论文定位与研究路线" / "研究假设-舍入一致交棒与温度校正-2026-11-28.md",
             ROOT / "22-假设验证" / "结论-假设证伪-2026-11-28.md",
             ROOT / "22-假设验证" / "误差分解与撤回-2026-11-28.md",
             ROOT / "22-假设验证" / "研究说明-数学对象与候选要求-2026-11-28.md",
             ROOT / "24-未开展清单" / "未开展清单与处置-2026-11-28.md",
             ROOT / "24-未开展清单" / "证据-四格重测与同层基线-2026-11-28.md"]
    for doc in extra:
        if doc.exists():
            docs.append((doc, doc.read_text(encoding="utf-8")))
    code, msgs = validate(text, ledger, docs)
    for m in msgs:
        print(m)
    return code


if __name__ == "__main__":
    sys.exit(main())
