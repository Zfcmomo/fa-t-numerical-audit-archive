"""正确性闸门 v2：在 v1 基础上加硬失败（v1 只打印，不判死）。

与 v1 的差异
------------
- 出现 NaN/Inf → 退出码 1
- 任一变体 rel_max 超过阈值 → 退出码 1（默认 5e-3，可用 --tol 覆盖）
- 任一子进程失败 → 退出码 1（v1 会 continue 跳过）
- 显式打印**验证范围**：仅 1 个形状（s=1024）、前 NH 个头、hdim 由参数给定

用法
    python check_correct_v2.py --build <dir with bench-*> --out <dir> [--hdim 64] [--nh 4] [--tol 5e-3]
"""
import argparse
import csv
import glob
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hdim", type=int, default=64)
    ap.add_argument("--seqlens", type=int, default=1024)
    ap.add_argument("--nh", type=int, default=4)
    ap.add_argument("--tol", type=float, default=5e-3)
    args = ap.parse_args()

    hd, sl, NH = args.hdim, args.seqlens, args.nh
    nheads = 2048 // hd
    exes = sorted(p for p in glob.glob(os.path.join(args.build, "bench-*"))
                  if not p.endswith(".csv") and os.access(p, os.X_OK))
    if len(exes) < 2:
        print("可用二进制不足 2 个")
        return 1
    base_tag = "bench-h%d-r0-r0" % hd
    base_exe = next((e for e in exes if os.path.basename(e) == base_tag), None)
    if base_exe is None:
        print("缺少基线 %s" % base_tag)
        return 1

    print("验证范围：hdim=%d, seqlen=%d, 前 %d/%d 个 head, 输入 = randn + 1/sqrt(d)"
          % (hd, sl, NH, nheads))
    os.makedirs(args.out, exist_ok=True)
    dump = tempfile.mkdtemp(dir="/dev/shm")
    errors = []
    try:
        def dump_one(exe):
            tag = os.path.basename(exe)
            d = os.path.join(dump, tag)
            os.makedirs(d, exist_ok=True)
            env = dict(os.environ, FA_DUMP_DIR=d, FA_DUMP_SEQLEN=str(sl),
                       FA_CORRECTNESS="1", FA_ITER="1", FA_WARMUP="0")
            p = subprocess.run([exe, os.path.join(d, "o.csv")],
                               capture_output=True, text=True, env=env)
            if p.returncode != 0:
                errors.append("%s 运行失败 rc=%d" % (tag, p.returncode))
                return None
            f = os.path.join(d, "ref_h%d_s%d_out.bin" % (hd, sl))
            return d if os.path.exists(f) else None

        bdir = dump_one(base_exe)
        if bdir is None:
            print("基线落盘失败，无法继续")
            return 1
        g = lambda n: np.fromfile(os.path.join(bdir, "ref_h%d_s%d_%s.bin" % (hd, sl, n)),
                                  dtype=np.float32).reshape(-1, sl, nheads, hd)
        q, k, v = g("q"), g("k"), g("v")
        m = hashlib.md5()
        for t in (q, k, v):
            m.update(t.tobytes())
        qkv_md5 = m.hexdigest()[:16]

        b = q.shape[0]
        sc = 1.0 / np.sqrt(hd)
        ref = np.zeros((b, sl, NH, hd))
        with torch.no_grad():
            for i in range(NH):
                qq = torch.from_numpy(q[:, :, i, :].copy()).cuda().double()
                kk = torch.from_numpy(k[:, :, i, :].copy()).cuda().double()
                vv = torch.from_numpy(v[:, :, i, :].copy()).cuda().double()
                ref[:, :, i, :] = (torch.softmax(qq @ kk.transpose(-1, -2) * sc, -1) @ vv).cpu().numpy()
        rn = np.linalg.norm(ref.reshape(-1))
        om = float(np.abs(ref).max())

        print("输入 Q/K/V 合并 md5: %s" % qkv_md5)
        print("%-22s %10s %9s %9s %5s" % ("variant", "max|Δ|", "rel_max", "rel_L2", "NaN"))
        rows = []
        for exe in exes:
            tag = os.path.basename(exe)
            d = bdir if tag == base_tag else dump_one(exe)
            if d is None:
                continue
            o = np.fromfile(os.path.join(d, "ref_h%d_s%d_out.bin" % (hd, sl)),
                            dtype=np.float32).reshape(b, sl, nheads, hd)[:, :, :NH, :].astype(np.float64)
            nan = int((~np.isfinite(o)).sum())
            e = np.abs(o - ref)
            rel = e.max() / om
            l2 = np.linalg.norm(o - ref) / rn
            print("%-22s %10.3e %9.3e %9.3e %5d" % (tag, e.max(), rel, l2, nan))
            rows.append([tag, "%.6e" % e.max(), "%.6e" % rel, "%.6e" % l2, nan])
            if nan:
                errors.append("%s 输出含 %d 个 NaN/Inf" % (tag, nan))
            if rel > args.tol:
                errors.append("%s rel_max=%.3e > tol=%.1e" % (tag, rel, args.tol))
            if tag != base_tag:
                subprocess.run(["rm", "-rf", d])

        with open(os.path.join(args.out, "correctness_v2.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "max_abs", "rel_max", "rel_L2", "nan"])
            f.write("# scope: hdim=%d seqlen=%d heads=%d/%d qkv_md5=%s tol=%g\n"
                    % (hd, sl, NH, nheads, qkv_md5, args.tol))
            w.writerows(rows)
    finally:
        subprocess.run(["rm", "-rf", dump])

    if errors:
        print("\n失败：")
        for e in errors:
            print("  [FAIL] " + e)
        return 1
    print("\n通过：无 NaN，全部 rel_max <= %.1e（范围见上）" % args.tol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
