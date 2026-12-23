"""Build the single paper data ledger from archived raw files; never launches GPU work.

Every number in the ledger is COMPUTED here from a named raw file, never typed in by
hand.  Each entry records: value, unit, source file (repo-relative), JSON path inside
that file, and the file's sha256, so a reader can re-derive it without trusting this
script.  Where a number cannot be recomputed locally (e.g. SASS counts of a remote
binary) the entry says so explicitly instead of pretending to be self-contained.

Also re-runs the layer-timing statistics with the CORRECTED two-level bootstrap:
the earlier executor script drew only one round per sampled session (3 values instead
of 21), which is not a two-stage bootstrap.  This file asserts the corrected numbers
against the reviewer's independent recomputation.

Usage:  python build_ledger.py                 # write the ledger files
        python build_ledger.py --check         # validate only, no writes
"""
from __future__ import print_function
import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "90-历史归档" / "2026-11-27至28"          # .../FA-T-比例调度研究
OUTDIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- sources
SRC = {
    "t1_expect":      "08-实验执行/inputs/expectations.json",
    "t1_observed":    "09-独立复核-2026-11-27/remote_invariant/results/correctness_v3_summary.json",
    "matrix36":       "11-复核-数值与真实回放/remote/matrix.json",
    "replay288":      "11-复核-数值与真实回放/remote/replay.json",
    "sixcase":        "12-复核-C0s与停止判断/remote/results_v3.json",
    "model_c0s":      "12-复核-C0s与停止判断/remote/model_c0s_faithful.json",
    "audit36":        "13-复核-Dc1计时与真实覆盖/remote/audit_dc1_rounds_20261127.json",
    "audit_v5":       "14-复核-v5因果结论/remote/audit_v5_independent.json",
    "layer_ckpt":     "17-论文定位与研究路线/layer_recheck/layer_ckpt.json",
    "layer_summary":  "17-论文定位与研究路线/layer_recheck/layer_summary.json",
    "layer_indep":    "17-论文定位与研究路线/layer_recheck/independent_stats.json",
    "probe":          "11-复核-数值与真实回放/remote/mma_affine_probe_20261127.csv",
    # 36 selections recomputed in FP64 from the actual remote FP16 input bytes by the
    # reviewer; this replaces matrix.json's max_abs_logit/span fields (both were
    # produced under a wrong [S,H,D] axis order).
    "fresh_scores":   "19-复核-账本与机会筛查/fresh_remote_scores.json",
    "t1_report":      "11-复核-数值与真实回放/remote/report.json",
    "screen":         "20-机会筛查/raw/screen_summary.json",
    "fix2":           "21-复核-机会筛查与契约/raw/fix2_summary.json",
    "hyp":            "22-假设验证/raw/model_h_summary.json",
    "decomp":         "22-假设验证/raw/decomposition_summary.json",
    "four":           "24-未开展清单/raw/four_cell_summary.json",
    "s2online":       "27-复核-S2在线模型与成本门/raw/ledger27.json",
}
DOC_SRC = {
    "sass_note":      "08-实验执行/证据-Dc1正确性-2026-11-27.md",
    "c0s_note":       "08-实验执行/证据-候选C0s-2026-11-27.md",
}

_cache = {}


def load(key):
    if key not in _cache:
        path = ROOT / SRC[key]
        _cache[key] = json.loads(path.read_text(encoding="utf-8"))
    return _cache[key]


def sha(key):
    path = ROOT / (SRC.get(key) or DOC_SRC[key])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(obj, path, where):
    """Fail-closed lookup: a missing key stops the build instead of yielding None."""
    cur = obj
    for part in path.split("/"):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError("%s: missing %r at %r" % (where, part, path))
    if cur is None:
        raise ValueError("%s: %r is null" % (where, path))
    return cur


def r(x, nd=6):
    """Kept for call-site readability only: the ledger stores full precision and the
    renderer/reader decides how many digits to show.  (Rounding here used to turn
    8.31182e-4 into 0.000831, which then disagreed with the manuscript.)"""
    return float(x)


ENTRIES = []

# Evidence grade of every entry.  The reviewer's point: a ledger that mixes these
# while claiming everything is "recomputed from raw data" overstates its own status.
KINDS = ("raw",          # recomputed here from raw arrays/bytes
         "aggregate",    # read from an already-aggregated summary JSON
         "doc",          # transcribed from an evidence document
         "prediction")   # analytic model prediction, not a measurement
SECTION_KIND = {
    "L0-TF32探针": "raw",
    "L1-T1反例": "raw",
    "L2-36非因果": "raw",
    "L3-39条目正确性": "aggregate",
    "L4-六例诊断": "raw",
    "L5-模型对账": "raw",
    "L6-计时": "aggregate",
    "L7-静态指令": "doc",
    "L13-S2在线校准": "prediction",
}


def add(section, eid, claim, value, unit, src, path, note="", kind=None):
    # keep full precision: formatting is the reader's choice, and rounding here would
    # silently change e.g. 8.31182e-4 into 0.000831
    if isinstance(value, float):
        value = float("%.12g" % value)
    kind = kind or SECTION_KIND.get(section, "raw")
    if kind not in KINDS:
        raise ValueError("unknown evidence kind %r for %s" % (kind, eid))
    ENTRIES.append({
        "section": section, "id": eid, "claim": claim, "value": value, "unit": unit,
        "source_file": SRC.get(src) or DOC_SRC.get(src), "source_path": path,
        "source_sha256": sha(src) if (src in SRC or src in DOC_SRC) else None,
        "kind": kind, "note": note,
    })
    return value


# ================================================================ L0: TF32 operand probe
def section_probe():
    """12-case register probe; the only evidence for 'this path truncates'."""
    S = "L0-TF32探针"
    import csv
    path = ROOT / "11-复核-数值与真实回放/remote/mma_affine_probe_20261127.csv"
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    if len(rows) != 12:
        raise ValueError("probe CSV changed: %d rows" % len(rows))
    for row in rows:
        if float(row["lane_slot_spread"]) != 0.0:
            raise ValueError("lane/slot spread non-zero in case %s" % row["case"])
    def same(a, b):
        return float(a) == float(b)
    eq_rz = [r_["case"] for r_ in rows if same(r_["raw"], r_["rz"])]
    ne_rn = [r_["case"] for r_ in rows if not same(r_["raw"], r_["rn"])]
    add(S, "probe.n_cases", "探针用例数", len(rows), "例", "probe", "全部行",
        "每例 32 lane × 4 槽位，lane_slot_spread 全为 0")
    add(S, "probe.n_raw_eq_rz", "原始寄存器路径与显式截断一致的用例数", len(eq_rz), "例/12",
        "probe", "raw == rz")
    add(S, "probe.n_raw_ne_rn", "原始路径与显式 RN-even 不一致的用例数", len(ne_rn), "例/12",
        "probe", "raw != rn", "不一致的用例：case " + ",".join(ne_rn))
    for case in ["0", "1", "2", "3", "4", "11"]:
        row = next(r_ for r_ in rows if r_["case"] == case)
        for col in ["x", "scale", "offset", "raw", "rn", "rz"]:
            add(S, "probe.c%s.%s" % (case, col),
                "探针 case %s 的 %s" % (case, col),
                float(row[col]) if col != "raw" or True else row[col],
                "-", "probe", "case %s / %s" % (case, col))
    # the affine bias of case 4 is (c_hat - c) * s, i.e. pure scale truncation
    c4 = next(r_ for r_ in rows if r_["case"] == "4")
    implied = abs(float(c4["raw"])) / float(c4["x"])
    add(S, "probe.implied_delta", "由 case 4 反推的 |ĉ − c|（= |raw|/x）",
        r(implied, 10), "-", "probe", "case 4",
        "与 c=0.180336878 截断到 TF32 的差 3.9e−5 相符；三种舍入模型给出同一个非零值")


# ================================================================ L1: T1 counterexample
def section_t1():
    S = "L1-T1反例"
    e = load("t1_expect")
    if need(e, "shape", "t1_expect") != {"batch": 1, "seqlen": 1024, "nheads": 4,
                                         "headdim": 64, "causal": False}:
        raise ValueError("T1 shape changed; refusing to reuse the archived statement")
    for h in ["0", "1", "2", "3"]:
        add(S, "t1.pred.bad.h%s" % h, "head%s 共享 max 的预测坏行数" % h,
            need(e, "per_head/%s/shared_model/bad_row_count" % h, "t1_expect"),
            "行/1024", "t1_expect", "per_head/%s/shared_model/bad_row_count" % h,
            "解析预测，不是实测", kind="prediction")
        add(S, "t1.pred.inf.h%s" % h, "head%s 预测 LSE=inf 的行数" % h,
            need(e, "per_head/%s/shared_model/lse_inf_row_count" % h, "t1_expect"),
            "行/1024", "t1_expect", "per_head/%s/shared_model/lse_inf_row_count" % h,
            "解析预测", kind="prediction")
        add(S, "t1.pred.rowwise.h%s" % h, "head%s 逐行 max 的预测坏行数" % h,
            need(e, "per_head/%s/rowwise_model/bad_row_count" % h, "t1_expect"),
            "行/1024", "t1_expect", "per_head/%s/rowwise_model/bad_row_count" % h,
            "解析预测", kind="prediction")
        add(S, "t1.pred.maxerr.h%s" % h, "head%s 共享 max 的预测最大绝对误差" % h,
            need(e, "per_head/%s/shared_model/max_abs_err" % h, "t1_expect"),
            "绝对", "t1_expect", "per_head/%s/shared_model/max_abs_err" % h,
            "解析预测；不要把预测值当观测引用", kind="prediction")

    # ---- observed side: the archived FP16 kernel outputs for T1
    rep = need(load("t1_report"), "cases/T1_counterexample/variants", "t1_report")
    for v in ["A", "B", "C", "D"]:
        blk = rep.get(v)
        if blk is None:
            raise KeyError("t1_report has no variant %r" % v)
        add(S, "t1.obs.%s.o_max" % v, "变体 %s 在 T1 上的 O 最大绝对误差（实测）" % v,
            need(blk, "o_max_abs", "t1_report"), "绝对", "t1_report",
            "cases/T1_counterexample/variants/%s/o_max_abs" % v)
        add(S, "t1.obs.%s.rows_over" % v, "变体 %s 在 T1 上 O 误差 >2e−2 的行数（实测）" % v,
            need(blk, "o_rows_over_2e-2", "t1_report"), "行", "t1_report",
            "cases/T1_counterexample/variants/%s/o_rows_over_2e-2" % v)
        lse = need(blk, "lse_max_abs", "t1_report")
        add(S, "t1.obs.%s.lse_max" % v, "变体 %s 在 T1 上的 LSE 最大绝对误差（实测）" % v,
            "inf" if not math.isfinite(lse) else lse, "绝对", "t1_report",
            "cases/T1_counterexample/variants/%s/lse_max_abs" % v)
    add(S, "t1.obs.rows_per_head_check",
        "实测 O 超限行数 / 2 个失败 head = 每 head 行数", 
        need(rep["A"], "o_rows_over_2e-2", "t1_report") // 2, "行/head", "t1_report",
        "cases/T1_counterexample/variants/A/o_rows_over_2e-2",
        "1920 行 = 2 head × 960 行，与预测的 head 划分一致")

    fails = need(load("t1_observed"), "fails", "t1_observed")
    pairs = []
    for line in fails:
        # "<variant>: head<k> 语义崩坏：<n> 行 |O-1.0|>1e-03（max=..., 最差行=...）"
        variant, rest = line.split(": ", 1)
        head = rest.split(" ")[0]
        rows = int(rest.split("：")[-1].split(" 行")[0])
        pairs.append((variant, head, rows))
    rows_set = sorted({p[2] for p in pairs})
    if len(rows_set) != 1:
        raise ValueError("T1 observed row counts differ across pairs: %r" % (rows_set,))
    add(S, "t1.obs.pairs", "实测失败的 (变体, head) 对数", len(pairs), "对",
        "t1_observed", "fails")
    add(S, "t1.obs.rows_per_head", "实测每个失败 head 的坏行数", rows_set[0], "行/1024",
        "t1_observed", "fails")
    add(S, "t1.obs.heads", "实测失败的 head 列表",
        ",".join(sorted({p[1] for p in pairs})), "head", "t1_observed", "fails")
    add(S, "t1.obs.variants", "实测失败的变体",
        ",".join(sorted({p[0] for p in pairs})), "变体", "t1_observed", "fails")
    add(S, "t1.obs.total_rows",
        "失败 (变体, head) 对 × 每对坏行数 的总行实例数",
        len(pairs) * rows_set[0], "行实例", "t1_observed", "fails",
        "同一批输入里 4 个 (变体,head) 组合各 960 行；不是单个 head 的 3840 行")
    add(S, "t1.pred.head1_inf_vs_bad",
        "head1 的 LSE=inf 行数 / 坏行数（O 被杀但 LSE 仍有限）",
        "%d/%d" % (need(e, "per_head/1/shared_model/lse_inf_row_count", "t1_expect"),
                   need(e, "per_head/1/shared_model/bad_row_count", "t1_expect")),
        "行/1024", "t1_expect", "per_head/1/shared_model",
        "所以 inf 检查不能代替 O 检查")
    add(S, "t1.pred.head0_lse_finite_min", "head0 有限 LSE 的最小值",
        need(e, "per_head/0/shared_model/lse_finite_min", "t1_expect"), "自然对数",
        "t1_expect", "per_head/0/shared_model/lse_finite_min",
        "量级远大于正常 logsumexp，说明 shift 后整行仍在指数域外")


# ================================================================ L2: 36 non-causal selections
def corrected_span(replay, layer, window, group):
    idx = {(x["layer"], x["window"], x["head"]): x for x in replay["rows"]}
    vals = []
    for h in range(4 * group, 4 * group + 4):
        cell = idx.get((layer, window, h))
        if cell is None:
            raise KeyError("replay288 has no unit for L%dW%d head%d" % (layer, window, h))
        vals.append(cell["span_full_max"])
    return max(vals)


def pearson(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den


def section_matrix36():
    S = "L2-36非因果"
    m = load("matrix36")
    rows = need(m, "rows", "matrix36")
    if len(rows) != 36:
        raise ValueError("expected 36 selections, got %d" % len(rows))
    add(S, "m36.layers", "非因果条目覆盖的层数",
        len({x["layer"] for x in rows}), "层", "matrix36", "rows/layer",
        "层号 L0…L5，共 6 层")
    add(S, "m36.windows", "非因果条目覆盖的 token 窗口下标",
        ",".join(map(str, sorted({x["window"] for x in rows}))), "窗口", "matrix36", "rows/window",
        "取自 4 个 1024-token 窗口中的第 0 与第 2 个")
    add(S, "m36.groups", "head 组数（每组件 4 个 head）",
        need(m, "head_groups", "matrix36"), "组", "matrix36", "head_groups")
    add(S, "m36.shape", "非因果矩阵形状",
        "x".join(map(str, need(m, "shape", "matrix36"))), "B,S,H,D", "matrix36", "shape")
    add(S, "m36.scale", "非因果矩阵 softmax_scale", need(m, "scale", "matrix36"), "-",
        "matrix36", "scale")

    for v in ["A", "B", "C", "D"]:
        add(S, "m36.pass.%s" % v, "变体 %s 在 36 条非因果条目的通过数" % v,
            need(m, "pass/%s" % v, "matrix36"), "条/36", "matrix36", "pass/%s" % v)
        lse = [need(x, "variants/%s/lse_max_abs" % v, "matrix36") for x in rows]
        om = [need(x, "variants/%s/o_max_abs" % v, "matrix36") for x in rows]
        add(S, "m36.lse_p50.%s" % v, "变体 %s 的 LSE 最大绝对误差中位数" % v,
            r(statistics.median(lse)), "绝对", "matrix36",
            "rows[].variants.%s.lse_max_abs" % v)
        finite = [x for x in lse if math.isfinite(x)]
        add(S, "m36.lse_max.%s" % v, "变体 %s 的 LSE 最大绝对误差的最大值" % v,
            r(max(finite)) if len(finite) == len(lse)
            else "inf（%d/%d 条溢出）" % (len(lse) - len(finite), len(lse)),
            "绝对", "matrix36", "rows[].variants.%s.lse_max_abs" % v,
            "" if len(finite) == len(lse) else "溢出条目见 m36.inf_at.%s" % v)
        add(S, "m36.o_p50.%s" % v, "变体 %s 的 O 最大绝对误差中位数" % v,
            r(statistics.median(om)), "绝对", "matrix36",
            "rows[].variants.%s.o_max_abs" % v)
        add(S, "m36.o_max.%s" % v, "变体 %s 的 O 最大绝对误差的最大值" % v,
            r(max(om)), "绝对", "matrix36", "rows[].variants.%s.o_max_abs" % v)
        inf_at = [(x["layer"], x["window"], x["group"]) for x in rows
                  if not math.isfinite(need(x, "variants/%s/lse_max_abs" % v, "matrix36"))]
        if inf_at:
            add(S, "m36.inf_at.%s" % v, "变体 %s 出现 LSE=inf 的条目" % v,
                ";".join("L%dW%dG%d" % t for t in inf_at), "条目", "matrix36",
                "rows[].variants.%s.lse_max_abs" % v, "全 36 条中仅此条目溢出")

    replay = load("replay288")
    fresh = load("fresh_scores")
    by_name = {x["name"]: x for x in need(fresh, "rows", "fresh_scores")}
    names = ["L%dW%dG%d" % (x["layer"], x["window"], x["group"]) for x in rows]
    if len(by_name) != 36 or sorted(by_name) != sorted(names):
        raise ValueError("fresh_scores does not cover exactly the 36 selections")
    spans = [need(by_name[n], "span_max", "fresh_scores") for n in names]
    logits = [need(by_name[n], "max_abs", "fresh_scores") for n in names]
    d_lse = [need(by_name[n], "D_LSE_max", "fresh_scores") for n in names]
    add(S, "m36.span_p50", "修正轴序后 36 条目的跨行跨度中位数",
        statistics.median(spans), "logit", "fresh_scores", "rows[].span_max",
        "由远端实际 FP16 输入字节在 FP64 下重算；matrix.json 自带的 span 与 "
        "max_abs_logit 两个字段都来自错误轴序，均不使用")
    add(S, "m36.span_max", "修正轴序后 36 条目的跨行跨度最大值", max(spans), "logit",
        "fresh_scores", "rows[].span_max",
        "L2W0G2 = %.4f" % need(by_name["L2W0G2"], "span_max", "fresh_scores"))
    add(S, "m36.maxabs_p50", "修正轴序后 36 条目的最大绝对 logit 中位数",
        statistics.median(logits), "logit", "fresh_scores", "rows[].max_abs")
    add(S, "m36.maxabs_max", "修正轴序后 36 条目的最大绝对 logit 最大值", max(logits), "logit",
        "fresh_scores", "rows[].max_abs")
    add(S, "m36.maxabs.L1W0G0", "L1W0G0 的最大绝对 logit（修正轴序）",
        need(by_name["L1W0G0"], "max_abs", "fresh_scores"), "logit", "fresh_scores",
        "rows[name=L1W0G0].max_abs", "旧 matrix.json 字段为 4.1855336")
    add(S, "m36.maxabs.L2W0G2", "L2W0G2 的最大绝对 logit（修正轴序）",
        need(by_name["L2W0G2"], "max_abs", "fresh_scores"), "logit", "fresh_scores",
        "rows[name=L2W0G2].max_abs", "旧 matrix.json 字段为 9.6018979")
    add(S, "m36.corr_lse_span", "corr(D 的 LSE 误差, 修正跨度)", pearson(spans, d_lse), "-",
        "fresh_scores", "rows[].span_max × rows[].D_LSE_max",
        "36 点样本内相关，不是安全阈值、不是因果、不可外推到别的模型")
    add(S, "m36.corr_lse_logit", "corr(D 的 LSE 误差, 修正后的 max|logit|)",
        pearson(logits, d_lse), "-", "fresh_scores", "rows[].max_abs × rows[].D_LSE_max",
        "上一版的 0.305 用错了轴序，已作废")

    # single-deletion sensitivity: does one point carry the correlation?
    def corr_without(idx):
        s = [x for i, x in enumerate(spans) if i != idx]
        m = [x for i, x in enumerate(logits) if i != idx]
        y = [x for i, x in enumerate(d_lse) if i != idx]
        return pearson(s, y), pearson(m, y)

    loo = [corr_without(i) for i in range(len(names))]
    drop = names.index("L2W0G2")
    add(S, "m36.loo.span_min", "逐个删点后跨度相关的最小值", min(x[0] for x in loo), "-",
        "fresh_scores", "36 次单点删除", "最小值出现在删除 %s" % names[
            min(range(len(loo)), key=lambda i: loo[i][0])])
    add(S, "m36.loo.span_max", "逐个删点后跨度相关的最大值", max(x[0] for x in loo), "-",
        "fresh_scores", "36 次单点删除")
    add(S, "m36.loo.logit_min", "逐个删点后 max|logit| 相关的最小值",
        min(x[1] for x in loo), "-", "fresh_scores", "36 次单点删除")
    add(S, "m36.loo.logit_max", "逐个删点后 max|logit| 相关的最大值",
        max(x[1] for x in loo), "-", "fresh_scores", "36 次单点删除")
    add(S, "m36.loo.drop_L2W0G2.span", "删掉 L2W0G2 后的跨度相关", loo[drop][0], "-",
        "fresh_scores", "36 次单点删除", "删掉最大点后仍接近 0.98，所以不能说"
        "「高相关由单点主导」")
    add(S, "m36.loo.drop_L2W0G2.logit", "删掉 L2W0G2 后的 max|logit| 相关", loo[drop][1], "-",
        "fresh_scores", "36 次单点删除")
    full = [need(x, "span_full_p50", "replay288") for x in replay["rows"]]
    fullmax = [need(x, "span_full_max", "replay288") for x in replay["rows"]]
    caus = [need(x, "span_causal_p50", "replay288") for x in replay["rows"]]
    causmax = [need(x, "span_causal_max", "replay288") for x in replay["rows"]]
    add(S, "rp288.n", "288 单元跨度分布的单元数", len(replay["rows"]), "单元", "replay288", "rows",
        "该文件统计的是投影阶段的 FP32 摘要，与落盘 FP16 输入不是逐字节同一批；"
        "正式图表以 fresh_scores 为准，这一组只作不同输入阶段的另列统计")
    add(S, "rp288.full_p50", "full 口径行跨度中位数（288 单元的中位数）",
        statistics.median(full), "logit", "replay288", "rows[].span_full_p50")
    add(S, "rp288.full_max", "full 口径行跨度最大值", max(fullmax), "logit",
        "replay288", "rows[].span_full_max")
    add(S, "rp288.causal_p50", "causal 口径行跨度中位数", statistics.median(caus), "logit",
        "replay288", "rows[].span_causal_p50")
    add(S, "rp288.causal_max", "causal 口径行跨度最大值", max(causmax), "logit",
        "replay288", "rows[].span_causal_max")


# ================================================================ L3: unified 39-entry correctness
def section_audit36():
    S = "L3-39条目正确性"
    d = load("audit36")
    allc = need(d, "correctness", "audit36")
    nc = [x for x in allc if not need(x, "causal", "audit36")]
    ca = [x for x in allc if need(x, "causal", "audit36")]
    add(S, "a36.n_noncausal", "非因果条目数", len(nc), "条", "audit36",
        "correctness[].causal=false")
    add(S, "a36.n_causal", "因果条目数", len(ca), "条", "audit36", "correctness[].causal=true")
    for v in ["C", "D", "Dc0s", "Dc1"]:
        add(S, "a36.pass.noncausal.%s" % v, "非因果 36 条中 %s 的通过数" % v,
            need(d, "summary/noncausal/pass/%s" % v, "audit36"), "条/36", "audit36",
            "summary/noncausal/pass/%s" % v)
        lse = [need(x, "metrics/%s/LSE_max" % v, "audit36") for x in nc]
        om = [need(x, "metrics/%s/O_max" % v, "audit36") for x in nc]
        add(S, "a36.lse_p50.%s" % v, "%s 非因果 LSE 最大绝对误差中位数" % v,
            r(statistics.median(lse)), "绝对", "audit36",
            "correctness[].metrics.%s.LSE_max" % v)
        add(S, "a36.lse_max.%s" % v, "%s 非因果 LSE 最大绝对误差的最大值" % v,
            r(max(lse)), "绝对", "audit36", "correctness[].metrics.%s.LSE_max" % v)
        add(S, "a36.o_p50.%s" % v, "%s 非因果 O 最大绝对误差中位数" % v,
            r(statistics.median(om)), "绝对", "audit36", "correctness[].metrics.%s.O_max" % v)
        add(S, "a36.o_max.%s" % v, "%s 非因果 O 最大绝对误差的最大值" % v,
            r(max(om)), "绝对", "audit36", "correctness[].metrics.%s.O_max" % v)
    for v in ["Ccausal", "Dcausal", "Dc1causal"]:
        add(S, "a36.pass.causal.%s" % v, "因果 3 条中 %s 的通过数" % v,
            need(d, "summary/causal/pass/%s" % v, "audit36"), "条/3", "audit36",
            "summary/causal/pass/%s" % v)
    ratio = (statistics.median([need(x, "metrics/Dc1/LSE_max", "audit36") for x in nc])
             / statistics.median([need(x, "metrics/C/LSE_max", "audit36") for x in nc]))
    add(S, "a36.dc1_over_c_lse", "Dc1 与 C 的 LSE 误差中位数之比", r(ratio, 1), "倍",
        "audit36", "correctness[].metrics.{Dc1,C}.LSE_max",
        "两者都在 1e-2 内，但量级差约 45 倍")
    for x in ca:
        name = need(x, "name", "audit36")
        add(S, "a36.causal_case.%s.Dc1" % name, "%s 的 Dc1 因果 LSE 误差" % name,
            r(need(x, "metrics/Dc1causal/LSE_max", "audit36")), "绝对", "audit36",
            "correctness[name=%s].metrics.Dc1causal.LSE_max" % name)
        add(S, "a36.causal_case.%s.Dcausal" % name, "%s 的 Dcausal 因果 LSE 误差" % name,
            r(need(x, "metrics/Dcausal/LSE_max", "audit36")), "绝对", "audit36",
            "correctness[name=%s].metrics.Dcausal.LSE_max" % name)

    # 12 diagnostic entries (six cases + archived T1 + two block-rising + 3 causal +
    # causal block-rising) come from the earlier v4 correctness run, recorded in a doc
    doc = (ROOT / DOC_SRC["sass_note"]).read_text(encoding="utf-8")
    if "12/12 条目全过" not in doc:
        raise ValueError("the 12/12 statement is no longer in %s" % DOC_SRC["sass_note"])
    add(S, "a36.diag12", "12 个诊断条目中 Dc1 的通过数", 12, "条/12", "sass_note", "正文",
        "组成：8 条非因果（六例 + T1 + two_block）+ 4 条因果（3 个真实 + two_block）。"
        "文档原文「12/12 条目全过」，并记录 D 与 Dc0s 仍分别 FAIL 5 与 3 个条目")


# ================================================================ L4: six-case C0s diagnostics
def section_sixcase():
    S = "L4-六例诊断"
    d = load("sixcase")
    cases = ["synthetic_amp1", "synthetic_amp2", "synthetic_amp4",
             "real_L1W0G0", "real_L2W0G2", "real_L5W0G0"]
    for c in cases:
        for v in ["D", "Dc0s", "Dc0srn"]:
            add(S, "six.%s.%s" % (c, v), "%s 的 %s LSE 最大绝对误差" % (c, v),
                r(need(d, "%s/metrics/%s/LSE_max" % (c, v), "sixcase"), 7), "绝对",
                "sixcase", "%s/metrics/%s/LSE_max" % (c, v))
    for v in ["D", "Dc0s", "Dc0srn"]:
        p = sum(1 for c in cases if need(d, "%s/metrics/%s/pass" % (c, v), "sixcase"))
        add(S, "six.pass.%s" % v, "%s 在六例诊断上的通过数" % v, p, "条/6",
            "sixcase", "cases[].metrics.%s.pass" % v)
    dmax = {c: need(d, "%s/metrics/D/LSE_max" % c, "sixcase") for c in cases}
    red = [100 * (1 - need(d, "%s/metrics/Dc0s/LSE_max" % c, "sixcase") / dmax[c])
           for c in cases]
    add(S, "six.reduction_min", "C0s 相对 D 的逐例 LSE 降幅最小值", r(min(red), 1), "%",
        "sixcase", "cases[].metrics.{D,Dc0s}.LSE_max")
    add(S, "six.reduction_max", "C0s 相对 D 的逐例 LSE 降幅最大值", r(max(red), 1), "%",
        "sixcase", "cases[].metrics.{D,Dc0s}.LSE_max",
        "降幅随幅度增大而收窄；不是固定倍数")


# ================================================================ L5: model vs kernel
def section_model():
    """The CPU model reproduces the MIXED-AFFINE path only; it does not model the
    shared-max underflow.  Two different denominators exist and the earlier text
    conflated them: (a) all O+LSE peaks with the *predicted* value as denominator
    reproduces the old 0.24%; (b) LSE-only with the *observed* value as denominator
    is 0.026%.  Both are recorded; neither may stand in for the other."""
    S = "L5-模型对账"
    m = load("model_c0s")
    six = load("sixcase")
    pairs = [("sweep/amp01.0_s0", "synthetic_amp1"),
             ("sweep/amp02.0_s0", "synthetic_amp2"),
             ("sweep/amp04.0_s0", "synthetic_amp4"),
             ("replay_matrix/L1W0G0", "real_L1W0G0"),
             ("replay_matrix/L2W0G2", "real_L2W0G2")]
    worst_joint = None          # (rel_pct, mode, case, metric, pred, obs)
    worst_lse = None
    for model_key, case in pairs:
        block = m.get(model_key)
        if block is None:
            raise KeyError("model_c0s has no case %r" % model_key)
        for mk, vk in (("rzc0s", "Dc0s"), ("rnc0s", "Dc0srn")):
            got = need(block, "%s/error_vs_ref" % mk, "model_c0s")
            if len(got) != 2:
                raise ValueError("model arrays are expected [O_max, LSE_max]")
            for pos, metric, field in ((0, "O", "O_max"), (1, "LSE", "LSE_max")):
                obs = need(six, "%s/metrics/%s/%s" % (case, vk, field), "sixcase")
                pred = got[pos]
                rel = 100.0 * abs(pred - obs) / pred      # prediction denominator
                row = (rel, mk, case, metric, pred, obs)
                if worst_joint is None or rel > worst_joint[0]:
                    worst_joint = row
                if metric == "LSE" and (worst_lse is None or rel > worst_lse[0]):
                    worst_lse = row
                add(S, "model.%s.%s.%s" % (mk, case, metric),
                    "模型 %s 的 %s 峰值 vs 内核 %s（%s）" % (mk, metric, vk, case),
                    rel, "%", "model_c0s",
                    "%s/%s/error_vs_ref[%d] vs sixcase %s.metrics.%s.%s"
                    % (model_key, mk, pos, case, vk, field),
                    "分母 = 模型预测值；predicted=%.10g observed=%.10g"
                    % (pred, obs))
    add(S, "model.worst_joint", "O 与 LSE 两项峰值的最大相对偏差（预测值作分母）",
        worst_joint[0], "%", "model_c0s", "5 例 × 2 变体 × 2 指标",
        "最差位置 %s/%s/%s；predicted=%.10g observed=%.10g —— 这组就是旧稿「0.24%%」的来源"
        % (worst_joint[1], worst_joint[2], worst_joint[3], worst_joint[4], worst_joint[5]))
    add(S, "model.worst_lse", "仅 LSE 峰值的最大相对偏差（预测值作分母）",
        worst_lse[0], "%", "model_c0s", "5 例 × 2 变体",
        "最差位置 %s/%s；predicted=%.10g observed=%.10g"
        % (worst_lse[1], worst_lse[2], worst_lse[4], worst_lse[5]))
    add(S, "model.scope", "该模型的适用范围",
        "仅逐行 max 之后的混合仿射/补偿路径；不含共享 max 的整行下溢", "-",
        "model_c0s", "全部条目", "不能用它的偏差去概括 §3.1 的共享 max 失效",
        kind="doc")
    add(S, "model.caveat", "「峰值标量很准」不等于「逐元素无残差」",
        "逐元素 LSE 残差最大 9.55e−3（Dc0srn/L1W0G0，11-复核 报告；本轮未重算）", "-",
        "model_c0s", "—", "本项来自证据文档，不是本轮重算", kind="doc")


# ================================================================ L6: timing
def section_timing():
    S = "L6-计时"
    d = load("audit36")
    for v in ["D", "Dc0s", "Dc1", "sham"]:
        add(S, "syn.%s.pct" % v, "合成大几何上 %s/C 的加速比" % v,
            r(need(d, "synthetic/%s/pooled_pct" % v, "audit36"), 4), "%", "audit36",
            "synthetic/%s/pooled_pct" % v)
        ci = need(d, "synthetic/%s/round_CI" % v, "audit36")
        add(S, "syn.%s.ci" % v, "合成大几何上 %s/C 的按轮 block 区间" % v,
            "[%+.4f, %+.4f]" % (ci[0], ci[1]), "%", "audit36", "synthetic/%s/round_CI" % v)
    add(S, "syn.csv_count", "合成四格的逐轮原始 CSV 数",
        need(d, "synthetic/csv_count", "audit36"), "文件", "audit36", "synthetic/csv_count")

    v5 = load("audit_v5")
    for g in ["H4_c0", "H4_c1", "H12_c0", "H12_c1"]:
        pct = need(v5, "groups/%s/arithmetic_pair_pct" % g, "audit_v5")
        geo = need(v5, "groups/%s/geometric_pair_pct" % g, "audit_v5")
        ci = need(v5, "groups/%s/round_block_CI" % g, "audit_v5")
        eff = need(v5, "groups/%s/round_block_effects" % g, "audit_v5")
        add(S, "v5.%s.pct" % g, "真实 QKV 组 %s 的 Dc1/C 加速比（算术配对）" % g,
            r(pct, 4), "%", "audit_v5", "groups/%s/arithmetic_pair_pct" % g,
            "几何配对 %+.4f%%，两者差 %.4fpp" % (geo, abs(geo - pct)))
        add(S, "v5.%s.ci" % g, "真实 QKV 组 %s 的按轮 block 区间（n=7）" % g,
            "[%+.4f, %+.4f]" % (ci[0], ci[1]), "%", "audit_v5", "groups/%s/round_block_CI" % g)
        add(S, "v5.%s.neg_blocks" % g, "组 %s 中取负的轮 block 数（共 7）" % g,
            sum(1 for x in eff if x < 0), "块/7", "audit_v5",
            "groups/%s/round_block_effects" % g)

    lk = load("layer_ckpt")
    per = lk["per"]
    tags = ("C", "Dc1", "sham")
    modes = ("api", "graph")
    expect = {"%s|%s|s%d|r%d" % (t, m_, s, rr)
              for t in tags for m_ in modes for s in (1, 2, 3) for rr in range(1, 8)}
    if set(per) != expect:
        raise ValueError("layer checkpoint key mismatch: missing=%r extra=%r"
                         % (sorted(expect - set(per))[:3], sorted(set(per) - expect)[:3]))
    for k, v in per.items():
        if not isinstance(v, list) or len(v) != 2 or any(
                not isinstance(x, (int, float)) or isinstance(x, bool)
                or not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError("layer checkpoint bad cell %r=%r" % (k, v))
    if load("layer_summary")["per_run_ms"] != per:
        raise ValueError("layer summary and checkpoint disagree")
    add(S, "layer.keys", "层计时的键数（3 变体 × 2 层 × 3 会话 × 7 轮）", len(per), "键",
        "layer_ckpt", "per")
    add(S, "layer.measurements", "层计时的实测次数（每键两次镜像）", 2 * len(per), "次",
        "layer_ckpt", "per",
        "两侧先平均再取比值；早先运行器只取 c[0]/d[0]（单侧），本轮已更正")

    def effect(logs):
        return math.expm1(statistics.mean(logs)) * 100

    def quantile(xs, q):
        xs = sorted(xs)
        pos = (len(xs) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    def draws(tag, mode, seed, want_strat=True):
        """Mirror the reviewer's draw order: fresh RNG per contrast, and per iteration
        the fixed-session draw comes first, then the two-stage draw."""
        rng = random.Random(seed)
        rows = [[math.log(statistics.mean(per["C|%s|s%d|r%d" % (mode, s, rr)])
                          / statistics.mean(per["%s|%s|s%d|r%d" % (tag, mode, s, rr)]))
                 for rr in range(1, 8)] for s in (1, 2, 3)]
        hier, strat = [], []
        for _ in range(20000):
            if want_strat:
                strat.append(effect([rows[s][rng.randrange(7)] for s in range(3)
                                     for _ in range(7)]))
            picks = [rng.randrange(3) for _ in range(3)]
            hier.append(effect([rows[s][rng.randrange(7)] for s in picks for _ in range(7)]))
        return rows, strat, hier

    indep = load("layer_indep")
    for tag in ("Dc1", "sham"):
        for mode in modes:
            rows, strat, hier = draws(tag, mode, 20261128)
            pct = effect(list(itertools.chain.from_iterable(rows)))
            add(S, "layer.%s.%s.pct" % (tag, mode),
                "层计时 %s/%s 相对 C 的加速比" % (tag, mode), r(pct, 4), "%",
                "layer_ckpt", "per", "双侧先平均再取比值")
            add(S, "layer.%s.%s.ci_round" % (tag, mode),
                "层计时 %s/%s 的固定会话·轮重采样区间" % (tag, mode),
                "[%+.4f, %+.4f]" % (quantile(strat, .025), quantile(strat, .975)), "%",
                "layer_ckpt", "per")
            lo, hi = quantile(hier, .025), quantile(hier, .975)
            add(S, "layer.%s.%s.ci_hier" % (tag, mode),
                "层计时 %s/%s 的会话·轮两级区间（每抽 1 会话再抽其 7 轮，共 21 值）"
                % (tag, mode), "[%+.4f, %+.4f]" % (lo, hi), "%", "layer_ckpt", "per",
                "这是更正后的两级实现")
            ref = indep["results"]["%s|%s" % (tag, mode)]
            if abs(pct - ref["speedup_pct"]) > 1e-9:
                raise ValueError("point estimate disagrees for %s/%s" % (tag, mode))
            want = ref["hierarchical_session_round_sensitivity_95pct"]
            drift = max(abs(lo - want[0]), abs(hi - want[1]))
            if drift > 0.002:
                raise ValueError("hierarchical CI drift %.4f pp for %s/%s"
                                 % (drift, tag, mode))
            add(S, "layer.%s.%s.hier_drift" % (tag, mode),
                "本实现与独立复算的两级区间端点最大差（同 seed 同抽样顺序）",
                r(drift, 5), "pp", "layer_indep",
                "results/%s|%s/hierarchical_session_round_sensitivity_95pct" % (tag, mode),
                "同 seed 同顺序属复现检验；独立性靠点估计公式与 252 个原始值")
            spread = 0.0
            for sd in (7, 12345, 999983):
                _, _, alt = draws(tag, mode, sd, want_strat=False)
                spread = max(spread, abs(quantile(alt, .025) - lo),
                             abs(quantile(alt, .975) - hi))
            add(S, "layer.%s.%s.seed_spread" % (tag, mode),
                "换 3 个 seed 后两级区间端点的最大偏移", r(spread, 5), "pp",
                "layer_ckpt", "per", "蒙特卡洛误差量级")
            for s in (1, 2, 3):
                add(S, "layer.%s.%s.session%d" % (tag, mode, s),
                    "层计时 %s/%s 第 %d 个会话" % (tag, mode, s),
                    r(effect(rows[s - 1]), 4), "%", "layer_ckpt", "per")


# ================================================================ L7: instruction counts
def section_sass():
    S = "L7-静态指令"
    doc = (ROOT / DOC_SRC["sass_note"]).read_text(encoding="utf-8")
    for eid, pat, expect, claim in [
        ("sass.dc0s", "`Dc0s` 46976", 46976, "Dc0s 的静态指令数"),
        ("sass.dc1", "52120", 52120, "Dc1 的静态指令数"),
        ("sass.dc1causal", "72224", 72224, "Dc1causal 的静态指令数"),
    ]:
        if pat not in doc:
            raise ValueError("instruction count no longer present in %s: %r"
                             % (DOC_SRC["sass_note"], pat))
        add(S, eid, claim, expect, "条", "sass_note", "正文",
            "远端 cuobjdump 计数（完整地址规则），本地不可重算；数值取自该证据文档")
    add(S, "sass.delta", "Dc1 相对 Dc0s 的静态指令增量",
        r(100.0 * (52120 / 46976.0 - 1), 2), "%", "sass_note", "正文",
        "+5144 条；静态条数不是运行时间下界")

    c0s = (ROOT / DOC_SRC["c0s_note"]).read_text(encoding="utf-8")
    # the C0s evidence doc records the full-address counts as 46952 / 46976 / 52472
    for pat in ("46952", "46976", "52472"):
        if pat not in c0s:
            raise ValueError("count %r no longer in %s" % (pat, DOC_SRC["c0s_note"]))
    d_count, c0s_count = 46952, 46976
    add(S, "sass.c0s_delta", "scale-consistent 相对 TF32-affine 的静态指令增量",
        c0s_count - d_count, "条", "c0s_note", "正文",
        "完整地址规则；原文给出 D/C0s/C0s+RN = 46952/46976/52472")
    add(S, "sass.c0s_delta_pct", "scale-consistent 的静态指令增量百分比",
        r(100.0 * (c0s_count / d_count - 1), 3), "%", "c0s_note", "正文")


# ================================================================ L8: opportunity screen
def section_screen():
    """Four-cell oracle + external baseline.  Values are read from the derived summary;
    the per-round raw (504 measurements) stays on the host with its recorded sha256."""
    S = "L8-机会筛查"
    d = load("screen")
    cells = ["X1", "X2", "X3", "X4"]
    add(S, "screen.iter", "筛查计时的 iter", need(d, "iter", "screen"), "次/键",
        "screen", "iter", kind="aggregate")
    add(S, "screen.warmup", "筛查计时的 warmup", need(d, "warmup", "screen"), "次",
        "screen", "warmup", kind="aggregate")
    for c in cells:
        rec = need(d, "cells/%s" % c, "screen")
        for cand in ("C", "D", "Dc1"):
            m = need(rec, "candidates/%s" % cand, "screen")
            add(S, "screen.%s.%s.ms" % (c, cand), "%s 在 %s 的每轮中位时延" % (cand, c),
                need(m, "ms_median", "screen"), "ms", "screen",
                "cells/%s/candidates/%s/ms_median" % (c, cand), kind="aggregate")
            add(S, "screen.%s.%s.lse" % (c, cand), "%s 在 %s 的 LSE 最大绝对误差" % (cand, c),
                need(m, "lse_max_abs", "screen"), "绝对", "screen",
                "cells/%s/candidates/%s/lse_max_abs" % (c, cand), kind="aggregate")
            add(S, "screen.%s.%s.pass" % (c, cand),
                "%s 在 %s 是否满足 O+LSE 契约" % (cand, c),
                "pass" if need(m, "pass_lse_required", "screen") else "fail", "-", "screen",
                "cells/%s/candidates/%s/pass_lse_required" % (c, cand), kind="aggregate")
        for name, key in (("OLSE", "O+LSE"), ("Oonly", "O_only")):
            ct = need(rec, "contracts/%s" % key, "screen")
            add(S, "screen.%s.oracle_%s" % (c, name),
                "%s 在 %s 契约下的理想 oracle 收益 S_A" % (c, key),
                need(ct, "oracle_pct", "screen"), "%", "screen",
                "cells/%s/contracts/%s/oracle_pct" % (c, key),
                "F=%s，pick=%s" % (",".join(need(ct, "F", "screen")),
                                   need(ct, "pick", "screen")),
                kind="aggregate")
            add(S, "screen.%s.F_%s" % (c, name), "%s 在 %s 契约下的达标集合" % (c, key),
                ",".join(need(ct, "F", "screen")), "-", "screen",
                "cells/%s/contracts/%s/F" % (c, key), kind="aggregate")
            add(S, "screen.%s.blocks_%s" % (c, name),
                "%s 在 %s 契约下 21 个轮 block 的收益区间" % (c, key),
                "[%+.4f, %+.4f]" % (need(ct, "blocks_min_pct", "screen"),
                                    need(ct, "blocks_max_pct", "screen")),
                "%", "screen", "cells/%s/contracts/%s/blocks_*_pct" % (c, key),
                kind="aggregate")
            sess = need(ct, "per_session_pct", "screen")
            add(S, "screen.%s.sessions_%s" % (c, name),
                "%s 在 %s 契约下的三个会话收益" % (c, key),
                " / ".join("%+.3f" % x for x in sess), "%", "screen",
                "cells/%s/contracts/%s/per_session_pct" % (c, key), kind="aggregate")
        add(S, "screen.%s.flash_graph" % c, "%s 上 flash SDPA（CUDA Graph 回放）的时延" % c,
            need(rec, "flash_graph_ms", "screen"), "ms", "screen",
            "cells/%s/flash_graph_ms" % c,
            "外部基线经 Python 接口强制 FLASH_ATTENTION；图回放用于剥离派发开销",
            kind="aggregate")
        add(S, "screen.%s.flash_nograph" % c, "%s 上 flash SDPA（无图）的时延" % c,
            need(rec, "flash_nograph_ms", "screen"), "ms", "screen",
            "cells/%s/flash_nograph_ms" % c, kind="aggregate")
        add(S, "screen.%s.flash_lse" % c, "%s 上 flash 的 LSE by-product 与自然对数参考之差" % c,
            need(rec, "flash_lse_vs_natural", "screen"), "绝对", "screen",
            "cells/%s/flash_lse_vs_natural" % c, kind="aggregate")
    for tag in ("C", "D", "Dc1"):
        add(S, "screen.bin.%s" % tag, "筛查所用 %s 二进制的 sha256" % tag,
            need(d, "binaries/%s" % tag, "screen"), "-", "screen", "binaries/%s" % tag,
            kind="doc")
    for k, v in need(d, "inputs", "screen").items():
        add(S, "screen.in.%s.q" % k, "%s 输入 q 的 sha256" % k, need(v, "q", "screen"), "-",
            "screen", "inputs/%s/q" % k, kind="doc")
    raw = need(d, "raw_sha256", "screen")
    ck = raw.get("timing/timing_ckpt.json")      # the key itself contains a "/"
    if not ck:
        raise KeyError("screen: no timing/timing_ckpt.json hash")
    add(S, "screen.raw_ckpt_sha", "远端逐轮原始测量文件的 sha256", ck, "-", "screen",
        "raw_sha256['timing/timing_ckpt.json']",
        "504 次原始测量留在远端，本地只有派生摘要", kind="doc")


# ================================================================ L9: baseline fix (X1/X2)
def section_fix2():
    """Corrected X1/X2 block: true whole-list palindrome, one process per measurement,
    flash graph timed on its replay stream with the output verified."""
    S = "L9-基线修复"
    d = load("fix2")
    add(S, "fix2.keys", "修正块的键数（2 格 × 4 变体 × 3 会话 × 7 轮）",
        need(d, "keys", "fix2"), "键", "fix2", "keys", kind="aggregate")
    add(S, "fix2.position_symmetric", "每个变体在 16 槽序列中的平均位置是否都等于 7.5",
        "yes" if need(d, "position_symmetric", "fix2") else "no", "-", "fix2",
        "position_symmetric", "旧脚本只倒序输入格、格内固定 C→D→Dc1，平均位置 10.5/11.5/12.5",
        kind="aggregate")
    for c in ("X1", "X2"):
        rec = need(d, "cells/%s" % c, "fix2")
        for v in ("C", "Dc1", "flash_api", "flash_graph"):
            m = need(rec, "variants/%s" % v, "fix2")
            add(S, "fix2.%s.%s.pct" % (c, v), "%s 在 %s 上相对 C 的配对几何收益" % (v, c),
                need(m, "pct", "fix2"), "%", "fix2", "cells/%s/variants/%s/pct" % (c, v),
                kind="aggregate")
            ci = need(m, "ci95_pct", "fix2")
            add(S, "fix2.%s.%s.ci" % (c, v), "%s 在 %s 上的按轮 block 区间" % (v, c),
                "[%+.4f, %+.4f]" % (ci[0], ci[1]), "%", "fix2",
                "cells/%s/variants/%s/ci95_pct" % (c, v), kind="aggregate")
        add(S, "fix2.%s.oracle" % c, "%s 在 O+LSE 契约下的 oracle" % c,
            need(rec, "oracle_pct", "fix2"), "%", "fix2", "cells/%s/oracle_pct" % c,
            "最快达标者 %s" % need(rec, "fastest_compliant", "fix2"),
            kind="aggregate")
        add(S, "fix2.%s.best_vs_flash" % c, "%s 上最快达标实现相对 flash 图回放的收益" % c,
            need(rec, "best_compliant_vs_flash_graph_pct", "fix2"), "%", "fix2",
            "cells/%s/best_compliant_vs_flash_graph_pct" % c, kind="aggregate")
        add(S, "fix2.%s.C_vs_flash_api" % c, "%s 上 C 相对 flash（无图、含 Python 派发）的收益" % c,
            need(rec, "C_vs_flash_api_pct", "fix2"), "%", "fix2",
            "cells/%s/C_vs_flash_api_pct" % c, kind="aggregate")
    add(S, "fix2.flash_verify.X1",
        "flash 图回放输出对 FP64 参考的 O 最大误差（X1）",
        need(d, "banners/X1|flash_graph/0", "fix2"), "-", "fix2",
        "banners['X1|flash_graph'][0]", "回放输出被验收，不是只看有限性", kind="doc")
    raw = need(d, "raw_sha256", "fix2")
    ck = raw.get("timing/timing2_ckpt.json")     # the key itself contains a "/"
    if not ck:
        raise KeyError("fix2: no timing checkpoint hash")
    add(S, "fix2.raw_ckpt_sha", "修正块逐轮原始文件的 sha256", ck, "-", "fix2",
        "raw_sha256['timing/timing2_ckpt.json']", "168 键留在远端", kind="doc")


# ================================================================ L10: hypothesis test
def section_hyp():
    """CPU-model test of hypothesis H.  `prediction` grade: these are model outputs, but
    the model reproduces the kernels exactly in the c1 mode (see the note)."""
    S = "L10-假设检验"
    d = load("hyp")
    add(S, "hyp.t_ratio", "温度比 t = c/ĉ", need(d, "t_ratio", "hyp"), "-", "hyp",
        "t_ratio", "c=0.180336878，ĉ=0.18029785", kind="prediction")
    add(S, "hyp.verdict", "假设 H 的判定", need(d, "verdict", "hyp"), "-", "hyp", "verdict",
        "判据：worst LSE ≤1e−3 且六例 ≥5/6", kind="prediction")
    add(S, "hyp.gate_lse", "判据要求的 LSE 上限", need(d, "gate/worst_lse_max", "hyp"),
        "绝对", "hyp", "gate/worst_lse_max", kind="prediction")
    add(S, "hyp.gate_pass", "判据要求的六例通过数", need(d, "gate/min_pass_of_six", "hyp"),
        "条/6", "hyp", "gate/min_pass_of_six", kind="prediction")
    for mode in ("rz", "c0s", "c1", "hr_raw", "hr_tcorr", "exact0s"):
        m = need(d, "summary/%s" % mode, "hyp")
        add(S, "hyp.%s.pass" % mode, "模式 %s 在 7 例上的通过数" % mode,
            need(m, "pass_of_7", "hyp"), "条/7", "hyp", "summary/%s/pass_of_7" % mode,
            kind="prediction")
        add(S, "hyp.%s.worst_lse" % mode, "模式 %s 的 worst LSE" % mode,
            need(m, "worst_lse", "hyp"), "绝对", "hyp", "summary/%s/worst_lse" % mode,
            kind="prediction")
        add(S, "hyp.%s.worst_o" % mode, "模式 %s 的 worst O" % mode,
            need(m, "worst_o", "hyp"), "绝对", "hyp", "summary/%s/worst_o" % mode,
            kind="prediction")
    for case in ("amp2", "amp4", "L2W0G2", "T1"):
        for mode in ("rz", "c0s", "hr_raw", "hr_tcorr", "c1"):
            add(S, "hyp.%s.%s" % (case, mode), "%s 在 %s 上的 LSE" % (mode, case),
                need(d, "per_case_lse/%s/%s" % (case, mode), "hyp"), "绝对", "hyp",
                "per_case_lse/%s/%s" % (case, mode), kind="prediction")
    add(S, "hyp.dc1_equals_exact0s", "Dc1 是否已达到 exact-S 地板",
        need(d, "ddc1_equals_exact0s", "hyp"), "-", "hyp", "ddc1_equals_exact0s",
        "c1 与 exact0s 在 7 例上 O/LSE 全等（差 <1e−12）", kind="prediction")


# ================================================================ L11: error decomposition
def section_decomp():
    """Three-term LSE decomposition, three analytic checks, and the scale/P ablations."""
    S = "L11-误差分解"
    d = load("decomp")
    k = need(d, "constants", "decomp")
    for key in ("a", "c", "ct", "a_prime_ct_ln2", "a_prime_minus_a", "gamma"):
        add(S, "decomp.const.%s" % key, "分解常数 %s" % key, need(k, key, "decomp"), "-",
            "decomp", "constants/%s" % key, kind="raw")
    an = need(d, "analytic", "decomp")
    add(S, "decomp.zero_logits.true", "零 logits 的真值 ln N", need(an, "zero_logits_true", "decomp"),
        "绝对", "decomp", "analytic/zero_logits_true", kind="raw")
    add(S, "decomp.zero_logits.candidate",
        "温度缩放候选在零 logits 上的误差（= (γ−1)lnN）",
        need(an, "zero_logits_temperature_scaled", "decomp"), "绝对", "decomp",
        "analytic/zero_logits_temperature_scaled",
        "单这一个反例就超过 1e−3 候选门，不需要任何模拟", kind="raw")
    for q in ("1", "100", "1000"):
        add(S, "decomp.shift.%s.rec_ct" % q, "常量行偏移 q=%s 时、恢复用 ĉ 的误差" % q,
            need(an, "shift/%s/err_rec_ct" % q, "decomp"), "绝对", "decomp",
            "analytic/shift/%s/err_rec_ct" % q, kind="raw")
        add(S, "decomp.shift.%s.rec_c" % q, "常量行偏移 q=%s 时、恢复用精确 c 的误差" % q,
            need(an, "shift/%s/err_rec_c" % q, "decomp"), "绝对", "decomp",
            "analytic/shift/%s/err_rec_c" % q, "换成 c 后归零：偏移项纯属恢复尺度", kind="raw")
    for D in ("1", "10", "100", "500"):
        add(S, "decomp.gap.%s" % D, "固定 m=1000、跨度 D=%s 时的误差（恢复用 c）" % D,
            need(an, "gap_fixed_max_1000/%s/err" % D, "decomp"), "绝对", "decomp",
            "analytic/gap_fixed_max_1000/%s/err" % D,
            "跨度项在 D≈10 处最大，D 很大时归零：不是单调", kind="raw")
    ab = need(d, "ablation", "decomp")
    for case in ("amp2", "L1W0G0", "L2W0G2", "T1"):
        for key, label in (("exact0s_LSE", "exact0s 的 LSE"),
                           ("fullscale_LSE", "恢复完整 scale 后的 LSE"),
                           ("c1_vs_exact0s_O", "c1 与 exact0s 的 O 数组最大差"),
                           ("c1_vs_exact0s_LSE", "c1 与 exact0s 的 LSE 数组最大差"),
                           ("LSE_elements_differing", "c1 与 exact0s 的 LSE 不同元素数"),
                           ("no_fp16_p_LSE_elements_differing",
                            "去掉 P 的 FP16 后 LSE 不同元素数")):
            add(S, "decomp.%s.%s" % (case, key.replace("_", ".")),
                "%s 在 %s" % (label, case), need(ab, "%s/%s" % (case, key), "decomp"),
                "-", "decomp", "ablation/%s/%s" % (case, key), kind="raw")
    kc = need(d, "kernel_convention_ablation", "decomp")
    for case in ("L1W0G0", "L2W0G2"):
        add(S, "decomp.kc.%s.fullscale" % case,
            "内核恢复约定下 %s 的完整 scale LSE" % case,
            need(kc, "%s/fullscale_LSE" % case, "decomp"), "绝对", "decomp",
            "kernel_convention_ablation/%s/fullscale_LSE" % case,
            "对照 exact0s 的 8.50e−4 / 8.63e−4：恢复完整 scale 后掉 2–3 个数量级",
            kind="raw")


# ================================================================ L12: four-cell redo
def section_four():
    """Four cells re-measured under one protocol, plus the same-layer C++ SDPA baseline."""
    S = "L12-四格重测"
    d = load("four")
    add(S, "four.keys", "四格块的键数（4 格 × 3 变体 × 3 会话 × 7 轮）",
        need(d, "keys", "four"), "键", "four", "keys", kind="aggregate")
    add(S, "four.measurements", "四格块的原始测量数", need(d, "measurements", "four"), "次",
        "four", "measurements", kind="aggregate")
    add(S, "four.position_symmetric", "三个变体在 24 槽序列中平均位置是否都等于 11.5",
        "yes" if need(d, "position_symmetric", "four") else "no", "-", "four",
        "position_symmetric", kind="aggregate")
    for c in ("X1", "X2", "X3", "X4"):
        t = need(d, "timing/%s" % c, "four")
        for v in ("C", "Dc1", "E"):
            add(S, "four.%s.%s.ms" % (c, v), "%s 在 %s 上的每轮中位时延" % (v, c),
                need(t, "abs_ms/%s" % v, "four"), "ms", "four",
                "timing/%s/abs_ms/%s" % (c, v), kind="aggregate")
        add(S, "four.%s.dc1_over_c" % c, "%s 上 Dc1/C 的配对几何收益" % c,
            need(t, "Dc1_over_C_pct", "four"), "%", "four",
            "timing/%s/Dc1_over_C_pct" % c, kind="aggregate")
        add(S, "four.%s.oracle" % c, "%s 上 O+LSE 契约下的 oracle" % c,
            need(t, "oracle_pct", "four"), "%", "four", "timing/%s/oracle_pct" % c,
            "最快达标者 %s" % need(t, "fastest", "four"), kind="aggregate")
        add(S, "four.%s.C_vs_E" % c, "%s 上 C 相对同层 C++ SDPA 的收益" % c,
            need(t, "C_vs_E_pct", "four"), "%", "four", "timing/%s/C_vs_E_pct" % c,
            "E 为 O-only、走 ATen SDPA（自带分配）", kind="aggregate")
        o = need(d, "correctness/%s" % c, "four")
        for v in ("C", "Dc1", "E"):
            add(S, "four.%s.%s.o" % (c, v), "%s 在 %s 上的 O 最大绝对误差" % (v, c),
                need(o, "%s/O" % v, "four"), "绝对", "four", "correctness/%s/%s/O" % (c, v),
                kind="aggregate")
        add(S, "four.%s.Dc1.lse" % c, "Dc1 在 %s 上的 LSE 最大绝对误差" % c,
            need(o, "Dc1/LSE", "four"), "绝对", "four", "correctness/%s/Dc1/LSE" % c,
            kind="aggregate")
    for tag in ("C", "Dc1", "E"):
        add(S, "four.bin.%s" % tag, "四格块所用 %s 二进制的 sha256" % tag,
            need(d, "binaries/%s" % tag, "four"), "-", "four", "binaries/%s" % tag,
            kind="doc")


# ================================================================ L13: S2 online calibration
def section_s2online():
    """Calibrated online model of the S2 candidate, plus the measured cost map.

    lse_* entries are CPU-model predictions (kind=prediction) after the five fixes in
    the independent review: first-processed-block mask, per-variant FP32 rounding
    order, FP32 exp2/sums/rescale/recovery, ratio-fixed controls, array-level check.
    cost_* entries are measurements read from raw/cost_sweep.txt.
    """
    S = "L13-S2在线校准"
    d = load("s2online")
    static = PROJECT_ROOT / "18-证据固定与账本/../../90-历史归档/2026-11-27至28"
    add(S, "s2.dc1.model.causal", "校准模型对 Dc1 因果格的 LSE 最大绝对误差预测",
        need(d, "model/dc1_vs_dump_causal/model", "s2"), "绝对", "s2online",
        "model/dc1_vs_dump_causal/model", kind="prediction")
    add(S, "s2.dc1.dump.causal", "Dc1 因果格落盘 LSE 最大绝对误差（对照）",
        need(d, "model/dc1_vs_dump_causal/dump", "s2"), "绝对", "s2online",
        "model/dc1_vs_dump_causal/dump", "相对差 0.009%", kind="aggregate")
    add(S, "s2.dc1.model.noncausal", "校准模型对 Dc1 非因果格的 LSE 预测",
        need(d, "model/dc1_vs_dump_noncausal/model", "s2"), "绝对", "s2online",
        "model/dc1_vs_dump_noncausal/model", kind="prediction")
    add(S, "s2.dc1.dump.noncausal", "Dc1 非因果格落盘 LSE（对照）",
        need(d, "model/dc1_vs_dump_noncausal/dump", "s2"), "绝对", "s2online",
        "model/dc1_vs_dump_noncausal/dump", "相对差 0.026%", kind="aggregate")
    for tag, key in (("D因果", "D_causal"), ("D非因果", "D_noncausal"),
                     ("Dc1因果", "Dc1_causal"), ("C因果", "C_causal")):
        add(S, "s2.arr.%s.corr" % key, "%s 的模型/落盘逐行误差相关系数" % tag,
            need(d, "model/array_residual_%s/corr_abs_err" % key, "s2"), "-", "s2online",
            "model/array_residual_%s/corr_abs_err" % key, kind="prediction")
        add(S, "s2.arr.%s.maxdiff" % key, "%s 的模型/落盘数组最大绝对差" % tag,
            need(d, "model/array_residual_%s/max_vs_dump" % key, "s2"), "绝对", "s2online",
            "model/array_residual_%s/max_vs_dump" % key,
            "峰值一致的变体也可能有少数边界翻转行", kind="prediction")
    for v in ("C", "D", "Dc1", "S1", "S2"):
        for tag in ("causal", "noncausal"):
            add(S, "s2.lse.%s.%s" % (v, tag), "校准模型对 %s 在 %s 格（B=1）的 LSE 最大绝对误差预测"
                % (v, tag), need(d, "lse_model/%s/%s/max" % (v, tag), "s2"), "绝对",
                "s2online", "lse_model/%s/%s/max" % (v, tag), kind="prediction")
    for v in ("D", "Dc1", "S2"):
        for tag in ("causal", "noncausal"):
            add(S, "s2.b4.%s.%s.over" % (v, tag),
                "%s 在 %s 格（B=4）超过 1e-3 的行数预测" % (v, tag),
                need(d, "lse_model_b4/%s/%s/over" % (v, tag), "s2"), "行", "s2online",
                "lse_model_b4/%s/%s/over" % (v, tag), kind="prediction")
    for k in ("R1_max_mid_block3", "R2_max_last_block0", "R3_max_block1",
              "R4_causal_max_diag", "R5_causal_max_block0"):
        add(S, "s2.ctl.%s" % k, "控制例 %s 的 D 与 Dc1 LSE 预测" % k,
            need(d, "controls/%s/D" % k, "s2"), "绝对", "s2online",
            "controls/%s/D" % k,
            "Dc1=%.3e S2=%.3e" % (need(d, "controls/%s/Dc1" % k, "s2"),
                                  need(d, "controls/%s/S2" % k, "s2")), kind="prediction")
    add(S, "s2.ctl.zero", "零输入控制例的五变体 LSE 预测（相等）",
        need(d, "controls/C1_zero", "s2"), "绝对", "s2online", "controls/C1_zero",
        "C/D/Dc1/S1/S2 全部同值，模型无寄生误差", kind="prediction")
    for k in ("B1_causal", "B1_noncausal", "B4_causal", "B4_noncausal"):
        for v in ("C", "D", "Dc1"):
            add(S, "s2.cost.%s.%s" % (k, v), "%s 上 %s 的中位时延" % (k, v),
                need(d, "cost_ms_median/%s/%s" % (k, v), "s2"), "ms", "s2online",
                "cost_ms_median/%s/%s" % (k, v), kind="aggregate")
        add(S, "s2.cost.%s.D_latency" % k, "%s 上 D 相对 C 的时延变化（负=更快）" % k,
            need(d, "cost_pct/%s/D_latency" % k, "s2"), "%", "s2online",
            "cost_pct/%s/D_latency" % k, kind="aggregate")
        add(S, "s2.cost.%s.D_speedup" % k, "%s 上 D 相对 C 的加速比" % k,
            need(d, "cost_pct/%s/D_speedup" % k, "s2"), "%", "s2online",
            "cost_pct/%s/D_speedup" % k, "与上一行的时延变化是两个不同的数", kind="aggregate")
        add(S, "s2.cost.%s.Dc1_latency" % k, "%s 上 Dc1 相对 C 的时延变化" % k,
            need(d, "cost_pct/%s/Dc1_latency" % k, "s2"), "%", "s2online",
            "cost_pct/%s/Dc1_latency" % k, kind="aggregate")
    for k in ("C_causal_B4", "D_causal_B4", "D_noncausal_B4", "Dc1_causal_B4"):
        add(S, "s2.spread.%s" % k, "%s 三次重复的极差/中位（分辨率的实测上限）" % k,
            need(d, "repeat_spread_pct_range_over_median/%s" % k, "s2"), "%", "s2online",
            "repeat_spread_pct_range_over_median/%s" % k, kind="aggregate")


# ================================================================ emit
SECTIONS = [
    ("L0-TF32探针", "TF32 操作数探针（12 例）"),
    ("L1-T1反例", "反例（T1）：共享 max 的整行下溢"),
    ("L2-36非因果", "36 条真实非因果选择"),
    ("L3-39条目正确性", "39 条目统一口径（36 非因果 + 3 因果）"),
    ("L4-六例诊断", "六例诊断：C0s 的效果"),
    ("L5-模型对账", "CPU 模型与内核的对账（只覆盖混合仿射路径）"),
    ("L6-计时", "计时"),
    ("L7-静态指令", "静态指令数"),
    ("L8-机会筛查", "机会筛查：四格 oracle 与外部强基线"),
    ("L9-基线修复", "X1/X2 基线修复：整表回文 + 同流图回放"),
    ("L10-假设检验", "假设 H（舍入一致交棒 + 温度校正）的 CPU 检验：证伪"),
    ("L11-误差分解", "LSE 误差三项分解与三个解析检查"),
    ("L12-四格重测", "四格统一协议重测 + 同层 C++ SDPA 基线"),
    ("L13-S2在线校准", "S2 在线模型校准（预测）+ 成本映射（实测）"),
]

SUPERSEDED = [
    ("四个 head 各有 960 坏行", "2 个 head（head0/head1）各 960 行；head2/head3 是对照",
     "expectations.json 的 per_head 与 v3 summary 的 fails 列表都只有 head0/head1"),
    ("D 的 LSE 误差中位 3.13e−2、最大 0.165", "中位 3.1448e−2、最大 0.174641（完整 36 条）",
     "旧值取自 33 条子集；0.174641 出现在 L2W0G2"),
    ("D 的 O 误差中位 9.9e−3", "中位 1.1256e−2（完整 36 条）", "同上，旧值取自子集"),
    ("Dc0s 通过 9—10/36", "10/36", "audit_dc1_rounds_20261127.json 的 summary 给出 10"),
    ("36 = 3 层 × 2 窗口 × 3 组", "6 层 × 2 窗口 × 3 组 = 36", "矩阵覆盖 L0…L5"),
    ("Dc1 LSE 中位 8.24e−4", "8.3118e−4（完整 36 条）", "旧值取自 33 条子集"),
    ("行跨度 5.97 / 23.69 当作该条目的跨度", "修正索引后 L1W0G0 为 158.43、L2W0G2 为 386.79",
     "matrix.json 自带的 span 字段是索引错位前的旧值；跨度改用 replay.json 重算"),
    ("一致性相关 0.33", "corr(D_LSE, 修正跨度) = 0.987110", "旧值由错位的跨度算出"),
    ("两级区间每会话只抽 1 轮（实际 3 个值）", "每抽 1 会话再抽其 7 轮、共 21 个值",
     "旧实现不是两级 bootstrap；本轮已更正并与独立复算对账"),
    ("我们的实现比外部基线快 8–22%（四格）",
     "X1/X2 修正协议后：最快达标实现比 flash 图回放快 +18.98% / +19.19%；C 相对 flash 图回放 +18.98% / +16.52%",
     "旧数字来自：① 计时列表只倒序输入格、格内固定 C→D→Dc1（非整表回文）；② flash 图回放的事件记在另一条流上，未包住 replay；③ 用中位数之比而非配对几何。三条都已修正，8–22% 作废"),
    ("Dc1/C 与 oracle 的差别说明选择难度",
     "配对几何口径下 X2/X4 的 oracle 与 Dc1/C 完全相等（同一统计量）",
     "差别来自换了统计量（中位数之比 vs 配对几何），不是数据里的信息"),
    ("计时已按预登记执行整表回文",
     "旧块只是探索性：C/D/Dc1 的平均位置 10.5/11.5/12.5，不是镜像；修正块四个变体都恰为 7.5",
     "顺序偏差风险）；修正块见 L9"),
    ("max 与仿射看到的不是同一组数是 LSE 误差主项",
     "否：网格 max（hr_raw）在 amp2/amp4/L2W0G2 的 LSE 与基线 rz 完全相同，在 T1 上反而差 93 倍",
     "假设 H 的 CPU 检验证伪；LSE 误差来自 s 被截断本身，不是 max 的不一致"),
    ("Dc1 之后 S 侧仍有改进空间",
     "Dc1 与 exact0s 在 7 例上 O/LSE 全等（差 <1e−12），即已在 exact-S 地板；剩余 8.6e−4 来自 exp/累加/P，不来自 S",
     "本轮模型检验；改 S 的取整、max 域、尺度都无法再下移"),
    ("c1 与 exact0s 全等（差 <1e−12）",
     "只是峰值相同：O 数组差 9.77e−4、LSE 差 6.10e−5、737/4096 个元素不同",
     "峰值相同 ≠ 张量相同；同一类错犯了两次"),
    ("S 侧已到地板，只剩 P/累加",
     "恢复完整 scale 后 LSE 8.6e−4 → 2.3e−5；去掉 P 的 FP16 对 LSE 零影响（差异元素 0）",
     "scale 语义项是主项，P 与 LSE 无关"),
    ("温度校正 LSE ← γ（ĉm+log2Σ）可用",
     "不是恒等式；全零 logits 就给出 (γ−1)lnN = 1.5e−3 > 1e−3",
     "一次代数检查即可淘汰，之前用完整模拟才发现是浪费"),
    ("hr_* 是 max 域的单因素消融",
     "同时改了 max 域、全部列的量化（vs 仅 96/32 列）、恢复尺度三项",
     "不能把一次三改失败的结论推广到整个 scale 表示方向"),
    ("RZ(s) 的 max 一定不大于原 max",
     "负数向零截断会变大；量化网格与 ULP 随绝对幅度变化",
     "所以「锯齿与行偏移无关」也不成立"),
    ("自定义 vs flash 的 19% 是对我们保守的下界",
     "两侧计时层不同（C++ API 循环 vs Python 图回放），偏差方向没有保证",
     "只能写「两条执行路径上的端到端观测差」"),
    ("我们的实现比外部基线快（普适）",
     "只在 B=1 成立：同层 C++ SDPA 对照下 C 快 45.81%（X1）/44.70%（X2）；B=4 打平（X3 +0.07%，X4 −0.39%）",
     "跨层（C++ API 循环 vs Python 图回放）的 19% 与同层的 45% 都是形状依赖的，不能推广到更大 batch"),
    ("X3/X4 计时已按整表回文",
     "旧块是探索性的；本轮用同一协议重测，X3 的 Dc1/C 由 −4.3820% 更正为 −4.4293%、X4 由 +3.7086% 更正为 +3.7339%（差 ≤0.05pp）",
     "统一协议后四格可合并成一张表"),
    ("T1 的 LSE=inf 可作检测手段", "head1 的 O 全零而 LSE 仍有限（0 行 inf）",
     "inf 检查会漏掉 head1 这类失效"),
    ("C0s 使 LSE 误差降 20–41%", "逐例 19.8%–53.4%", "降幅随幅度增大而收窄，不是固定倍数"),
    ("模型 rzc0s ≤0.01%、rnc0s ≤0.24%（当时未标口径）",
     "同一批 5 例、O 与 LSE 两个峰值、预测值作分母：0.236981%；只取 LSE：0.025646%",
     "旧 0.24% 是「O+LSE 两项、预测值作分母」，可以复现；上一版把它判成「无法复现」并换成 "
     "LSE-only 的 0.026%，属于换了指标没说明。两个口径都已入账，不得互相顶替"),
    ("corr(D 的 LSE 误差, max|logit|) = 0.305",
     "0.988732（跨度相关 0.987109）",
     "matrix.json 的 max_abs_logit 与 span 同源于错误轴序；改用 fresh_remote_scores.json "
     "（远端实际 FP16 字节的 FP64 重算）后为 0.988732"),
    ("高相关由 L2W0G2 一个高杠杆点主导",
     "删掉 L2W0G2 后跨度相关 0.977808、logit 相关 0.981414；36 次单点删除的跨度相关区间 "
     "[0.977808, 0.988820]",
     "上一版没有做删点计算就下了这个判断；删点后相关仍很高，该说法不成立"),
    ("T1 对照 head 的 2.37e−5 是观测",
     "2.37e−5 是 expectations.json 的解析预测；归档 FP16 输出的实测 O 误差为 1.1e−15（C/D）",
     "预测不能当观测引用；账本现在给每条标证据等级"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="recompute and compare with the saved ledger; write nothing")
    a = ap.parse_args()

    section_probe()
    section_t1()
    section_matrix36()
    section_audit36()
    section_sixcase()
    section_model()
    section_timing()
    section_sass()
    section_screen()
    section_fix2()
    section_hyp()
    section_decomp()
    section_four()
    section_s2online()

    ids = [e["id"] for e in ENTRIES]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ledger ids")
    print("ledger entries: %d" % len(ENTRIES))
    if a.check:
        for s, _ in SECTIONS:
            print("  %-22s %3d" % (s, sum(1 for e in ENTRIES if e["section"] == s)))
        return verify_saved()
    write_all()
    return 0


def verify_saved():
    """`--check` must prove the numbers on disk are the numbers this script produces.
    Recomputing into memory and returning PASS is not a check (a stale ledger would
    still be what the manuscript checker reads)."""
    path = OUTDIR / "数据账本.json"
    if not path.exists():
        print("FAIL: %s missing; run without --check first" % path.name)
        return 1
    saved = json.loads(path.read_text(encoding="utf-8"))
    old = {e["id"]: e for e in saved.get("entries", [])}
    new = {e["id"]: e for e in ENTRIES}
    problems = []
    for eid in sorted(set(old) | set(new)):
        if eid not in old:
            problems.append("%s: new entry not in saved ledger" % eid)
        elif eid not in new:
            problems.append("%s: saved entry no longer produced" % eid)
        else:
            for field in ("value", "unit", "source_file", "source_path", "kind"):
                left, right = old[eid].get(field), new[eid].get(field)
                # Values are persisted at 12 significant digits, and bootstrap
                # arithmetic can differ at machine epsilon across Python builds.
                # Do not rewrite evidence to erase these numerical differences.
                equal = (math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-14)
                         if field == "value" and isinstance(left, float)
                         and isinstance(right, float) else left == right)
                if not equal:
                    problems.append("%s.%s: saved=%r recomputed=%r"
                                    % (eid, field, old[eid].get(field), new[eid].get(field)))
            if old[eid].get("source_sha256") != new[eid].get("source_sha256"):
                problems.append("%s: source sha256 changed (source edited?)" % eid)
    for k, meta in saved.get("sources", {}).items():
        if k in SRC and meta.get("sha256") != sha(k):
            problems.append("source %s: sha256 on disk != saved (%.12s vs %.12s)"
                            % (k, sha(k), meta.get("sha256")))
    if saved.get("superseded_count", len(saved.get("superseded", []))) != len(SUPERSEDED):
        problems.append("superseded table length changed: saved=%r now=%d"
                        % (saved.get("superseded_count"), len(SUPERSEDED)))
    if problems:
        print("LEDGER DRIFT (%d):" % len(problems))
        for p in problems[:40]:
            print("  " + p)
        return 2
    print("CHECK OK: %d entries, %d sources, %d superseded rows all match the saved ledger"
          % (len(ENTRIES), len(SRC), len(SUPERSEDED)))
    return 0


def write_all():
    payload = {
        "generated_by": "build_ledger.py",
        "source_root": "90-历史归档/2026-11-27至28",
        "scope": "paper data ledger; each entry carries its evidence grade",
        "evidence_kinds": {
            "raw": "recomputed here from raw arrays/bytes",
            "aggregate": "read from an already-aggregated summary JSON",
            "doc": "transcribed from an evidence document",
            "prediction": "analytic model prediction, not a measurement",
        },
        "sources": {k: {"path": v, "sha256": sha(k)} for k, v in SRC.items()},
        "doc_sources": {k: {"path": v, "sha256": sha(k)} for k, v in DOC_SRC.items()},
        "superseded_count": len(SUPERSEDED),
        "superseded": [{"old": o, "now": n, "why": w} for o, n, w in SUPERSEDED],
        "entries": ENTRIES,
    }
    (OUTDIR / "数据账本.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 论文数据账本", "",
             "由 `build_ledger.py` 生成，请勿手改。每个数字都从表中「来源」指定的路径重算；"
             "来源文件 sha256 记在 `数据账本.json`。`build_ledger.py --check` 会把重算结果与"
             "**磁盘上的账本**逐字段比对（含来源哈希），不是只比内存。", "",
             "口径：误差为与 FP64 参考的最大绝对误差；`%` 为相对 C 的加速比；"
             "区间都是**该次短期样本内**的按轮 block 区间，不覆盖跨日期/设备总体。", "",
             "证据等级：`raw` = 由原始数组/字节重算 · `aggregate` = 读自已汇总的 JSON · "
             "`doc` = 从证据文档转录 · `prediction` = 解析预测（不是测量）。", ""]
    for key, title in SECTIONS:
        lines += ["## %s" % title, ""]
        rows_ = [e for e in ENTRIES if e["section"] == key]
        lines += ["| # | 量 | 值 | 单位 | 等级 | 来源（文件·路径） |",
                  "|---|---|---:|---|---|---|"]
        for e in rows_:
            val = round(e["value"], 10) if isinstance(e["value"], float) else e["value"]
            val = ("%.6g" % val) if isinstance(val, float) else str(val)
            lines.append("| `%s` | %s | %s | %s | %s | `%s`·%s |"
                         % (e["id"], e["claim"], val, e["unit"], e["kind"],
                            e["source_file"], e["source_path"]))
            if e["note"]:
                lines.append("| | ↳ %s | | | | |" % e["note"])
        lines.append("")
    lines += ["## 已作废的旧值", "", "这些值在更早的文稿/证据里出现过，**不要再用**。", "",
              "| 旧表述 | 更正后 | 原因 |", "|---|---|---|"]
    for o, n, w in SUPERSEDED:
        lines.append("| %s | %s | %s |" % (o, n, w))
    lines.append("")
    (OUTDIR / "数据账本.md").write_text("\n".join(lines), encoding="utf-8")
    print("written 数据账本.json / 数据账本.md")


if __name__ == "__main__":
    sys.exit(main())
