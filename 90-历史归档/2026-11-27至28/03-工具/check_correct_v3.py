"""正确性闸门 v3 —— fail-closed 版（纯标准库，远端可直接跑）。

相对 v2（03-工具/check_correct_v2.py）修掉的洞
------------------------------------------------
1. **缺输出不再静默跳过**：v2 的 dump_one 在子进程返回 0 但文件不存在时 return None，
   调用方 `continue`，最后 errors 为空就打印“通过”。v3 把“期望产物缺失”直接记为失败。
2. **预期集合显式声明**：v2 用 glob('bench-*') 收集，混合目录里另一 hdim 的二进制也会进来。
   v3 从 manifest 的 required_variants 取，且运行后校验 `实际检查集合 == 预期集合`。
3. **逐变体输入核验**：v3 要求每个变体读入的 Q/K/V 文件 sha256 与 manifest 记录一致
   （file-input harness 直接读同一份文件，因此这是可判定的）。
4. **LSE 一并检查**：v2 只看 out。v3 检查 lse 尺寸、finite/inf 模式是否符合该用例的预期。
5. **NaN 不是唯一症状**：用例可声明 `expect: {"head0": {"kind": "semantic", "target": 1.0}}`，
   只要 |O-target|>tol 就算失败，即使全部 finite。
6. **范围写进产物**：CSV 头部记录 case、shape、scale、输入哈希、容差、实际检查集合。

manifest.json 结构
------------------
{
  "harness": "invariant",           # 仅支持文件输入型 harness
  "shape": [1, 1024, 4, 64],        # batch, seqlen, nheads, headdim
  "scale": 0.125,
  "inputs": {"q": {"path": "...", "sha256": "..."},
             "k": {...}, "v": {...}},
  "required_variants": [{"tag": "bench-inv-h64-r0-r0", "exe": "/abs/path"}, ...],
  "per_head": {"0": {"kind": "semantic", "target": 1.0, "tol": 1e-3, "lse": "expect_inf_or_finite"},
               "2": {"kind": "numeric",  "target": 1.0, "tol": 5e-3, "lse": "expect_finite"}},
  "out_dir": "results"
}
"""
import argparse
import array
import hashlib
import json
import os
import subprocess
import sys

INF = float("inf")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_f32(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None, help="覆盖 manifest 里的 out_dir")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        man = json.load(f)

    b, s, h, d = man["shape"]
    scale = man["scale"]
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.manifest)), man.get("out_dir", "results"))
    os.makedirs(out_dir, exist_ok=True)

    fails = []
    checked = []          # 实际完成检查的变体
    rows = []

    # ---- 闸门 0：输入存在且哈希与 manifest 一致 ----
    input_paths = {}
    for name in ("q", "k", "v"):
        spec = man["inputs"][name]
        if not os.path.exists(spec["path"]):
            fails.append("输入缺失: %s (%s)" % (name, spec["path"]))
            continue
        got = sha256_file(spec["path"])
        if got != spec["sha256"]:
            fails.append("输入 sha256 不符: %s 期望 %s 实得 %s" % (name, spec["sha256"][:16], got[:16]))
        input_paths[name] = spec["path"]
        rows.append(["#input", name, os.path.basename(spec["path"]), got])
    if fails:
        print("[FAIL] 输入闸门未通过，不启动任何变体：")
        for e in fails:
            print("  -", e)
        return 1

    required = man["required_variants"]
    req_tags = [v["tag"] for v in required]
    missing_bins = [v["tag"] for v in required if not (os.path.exists(v["exe"]) and os.access(v["exe"], os.X_OK))]
    if missing_bins:
        print("[FAIL] 以下预期变体不存在或不可执行，直接判失败（不跳过）：" + ", ".join(missing_bins))
        return 1

    exp_out_n = b * s * h * d
    exp_lse_n = b * h * s

    for v in required:
        tag = v["tag"]
        out_bin = os.path.join(out_dir, tag + "_out.bin")
        lse_bin = os.path.join(out_dir, tag + "_lse.bin")
        for p in (out_bin, lse_bin):
            if os.path.exists(p):
                os.remove(p)   # 确保产物是本次运行的，不会读到旧文件冒充新证据

        cmd = [v["exe"], input_paths["q"], input_paths["k"], input_paths["v"],
               str(b), str(s), str(h), repr(scale), out_bin, lse_bin]
        p = subprocess.run(cmd, capture_output=True, text=True)
        with open(os.path.join(out_dir, tag + ".log"), "w", encoding="utf-8") as f:
            f.write("$ %s\n\n[stdout]\n%s\n[stderr]\n%s\n" % (" ".join(cmd), p.stdout, p.stderr))
        if p.returncode != 0:
            fails.append("%s 运行失败 rc=%d（详见 %s.log）" % (tag, p.returncode, tag))
            continue

        # ---- 闸门 1：产物必须存在且尺寸精确 ----
        bad = []
        for label, path, want in (("out", out_bin, exp_out_n), ("lse", lse_bin, exp_lse_n)):
            if not os.path.exists(path):
                bad.append("%s 缺失" % label)
            else:
                n = os.path.getsize(path) // 4
                if n != want:
                    bad.append("%s 元素数 %d != 预期 %d" % (label, n, want))
        if bad:
            fails.append("%s 产物不合格: %s" % (tag, "; ".join(bad)))
            continue

        out = load_f32(out_bin)
        lse = load_f32(lse_bin)

        # ---- 闸门 2：逐 head 逐行比对；任一预期 head 未检查即失败 ----
        variant_fails = []
        per_head_metric = {}
        for hs, spec in man["per_head"].items():
            hh = int(hs)
            target = float(spec["target"])
            tol = float(spec["tol"])
            worst = 0.0
            worst_row = -1
            bad_rows = 0
            nonfinite = 0
            for r in range(s):
                base = (r * h + hh) * d
                row_worst = 0.0
                for dd in range(d):
                    val = out[base + dd]
                    if val != val or val in (INF, -INF):
                        nonfinite += 1
                        continue
                    dev = abs(val - target)
                    if dev > row_worst:
                        row_worst = dev
                if row_worst > worst:
                    worst, worst_row = row_worst, r
                if row_worst > tol:
                    bad_rows += 1
            lse_slice = lse[hh * s:(hh + 1) * s]
            lse_inf = sum(1 for x in lse_slice if x in (INF, -INF) or x != x)
            per_head_metric[hs] = {
                "kind": spec["kind"], "tol": tol, "max_abs_err": worst, "worst_row": worst_row,
                "bad_rows": bad_rows, "nonfinite": nonfinite, "lse_inf_rows": lse_inf,
            }

            if nonfinite:
                variant_fails.append("head%d 含 %d 个 NaN/Inf 输出" % (hh, nonfinite))
            if spec["kind"] == "semantic" and bad_rows > 0:
                variant_fails.append("head%d 语义崩坏：%d 行 |O-%.1f|>%.0e（max=%.4e）"
                                     % (hh, bad_rows, target, tol, worst))
            if spec["kind"] == "numeric" and worst > tol:
                variant_fails.append("head%d 精度超预算：max|O-%.1f|=%.3e > %.0e" % (hh, target, worst, tol))
            lse_rule = spec.get("lse", "expect_finite")
            if isinstance(lse_rule, dict):
                want_inf = lse_rule.get("inf_rows")
                if want_inf is not None and lse_inf != want_inf:
                    variant_fails.append("head%d LSE 非有限行数 %d != 预期 %d" % (hh, lse_inf, want_inf))
            elif lse_rule == "expect_finite" and lse_inf > 0:
                variant_fails.append("head%d LSE 出现 %d 个非有限值（预期全有限）" % (hh, lse_inf))
            elif lse_rule == "expect_inf_all" and lse_inf != s:
                variant_fails.append("head%d LSE 非有限行数 %d != %d（预期全 inf）" % (hh, lse_inf, s))

        expected_heads = sorted(int(k) for k in man["per_head"])
        missing_heads = [hh for hh in expected_heads if str(hh) not in per_head_metric]
        if missing_heads:
            variant_fails.append("以下预期 head 未被检查: %s" % missing_heads)
        else:
            checked.append(tag)

        status = "PASS" if not variant_fails else "FAIL"
        rows.append([tag, status, json.dumps(per_head_metric, sort_keys=True), " | ".join(variant_fails)])
        fails.extend("%s: %s" % (tag, x) for x in variant_fails)

    # ---- 闸门 3：实际检查集合必须等于预期集合 ----
    not_checked = [t for t in req_tags if t not in checked]
    if not_checked:
        fails.append("以下预期变体未被实际检查（集合不相等）: " + ", ".join(not_checked))

    # ---- 写产物 ----
    csv_path = os.path.join(out_dir, "correctness_v3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        f.write("# shape=%s scale=%s\n" % (list((b, s, h, d)), scale))
        f.write("# required_variants=%s\n" % ",".join(req_tags))
        f.write("# checked_variants=%s\n" % ",".join(checked))
        f.write("# per_head=%s\n" % json.dumps(man["per_head"], sort_keys=True))
        f.write("variant,status,per_head_metrics,reasons\n")
        for r in rows:
            if r[0] == "#input":
                continue
            f.write(",".join('"%s"' % str(x).replace('"', "'") for x in r) + "\n")

    with open(os.path.join(out_dir, "correctness_v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"required": req_tags, "checked": checked, "fails": fails,
                   "passed": not fails}, f, indent=2, ensure_ascii=False)

    if fails:
        print("\n失败（fail-closed）：")
        for e in fails:
            print("  [FAIL]", e)
        print("\n总结：未通过。correctness_v3.csv 已写出，但不得据此声明任何变体正确。")
        return 1
    print("\n通过：%d 个预期变体全部被实际检查，全部 head 满足预定判据。" % len(checked))
    print("范围：shape=%s scale=%s 输入哈希=q:%s... 详见 %s"
          % (list((b, s, h, d)), scale, man["inputs"]["q"]["sha256"][:12], csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
