#!/usr/bin/env python3
"""后台流水线：等编译 → 落盘二进制 → 指令闸门 → 逐元素正确性 → 穿插计时（基线=(12,4)）→ 取回结果。

作为 background job 运行；结束时会有通知，届时由我汇报。
所有远端命令用 ssh 直连（不依赖交互式会话）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
       "-o", "UserKnownHostsFile=D:/flashattention-t-artifact/.dsh-ssh/known_hosts",
       "-o", "ConnectTimeout=15",
       "-i", "D:/flashattention-t-artifact/.dsh-ssh/id_a100",
       "xuzz@192.168.70.187"]

P = "/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/cxx-tests/fwd_scan64"
BUILD = "/dev/shm/build_scan64"   # /data 长期接近满盘，全程在临时盘做，最后只取回小 CSV
LOCAL = Path(__file__).resolve().parent / "evidence" / "scan64"
LOG = LOCAL / "pipeline.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ssh(cmd: str, timeout: int = 3600) -> tuple[int, str, str]:
    p = subprocess.run(SSH + [cmd], capture_output=True, timeout=timeout,
                       text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout or "", p.stderr or ""


def main() -> int:
    LOCAL.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()

    # ---------- 1. 等编译 ----------
    log("等待构建完成（10 个目标）")
    for i in range(160):
        rc, out, _ = ssh('grep -c "Built target bench-" ~/build_scan64.log || :')
        first = (out.strip().splitlines() or ["0"])[0].strip()
        n = int(first or 0)
        if n >= 10:
            log(f"构建完成: {n}/10（第 {i} 次轮询）")
            break
        if i % 6 == 0:
            log(f"  进度 {n}/10")
        time.sleep(30)
    else:
        log("构建超时，退出")
        return 1

    # ---------- 2. 二进制哈希（不复制，避免写 /data） ----------
    log("收集二进制哈希（构建产物留在 /dev/shm，计时结束后删除）")
    rc, out, err = ssh(
        f"ls -1 {BUILD}/bench-* | wc -l && sha256sum {BUILD}/bench-* | sed 's|.*/||'")
    log("count+hashes:\n" + out)
    if not re.search(r"^10$", out, re.M):
        log("二进制数量不是 10，退出")
        return 1

    # ---------- 3. 指令闸门 ----------
    log("指令闸门：TF32 MMA 计数")
    rc, out, err = ssh(
        f"export PATH=/usr/local/cuda/bin:$PATH; "
        f"printf '%-22s %8s\\n' variant TF32; "
        f"for e in {BUILD}/bench-*; do "
        f"n=$(cuobjdump -sass $e 2>/dev/null | grep -c 'HMMA\\.1688\\.F32\\.TF32'); "
        f"printf '%-22s %8s\\n' $(basename $e) $n; done")
    log("闸门输出:\n" + out)
    # 校验：r0 为 0；R2=4 轴随 R1 单调；R1=12 轴随 R2 单调
    counts = {}
    for line in out.splitlines():
        m = re.match(r"(bench-h64-r\d+-r\d+)\s+(\d+)", line.strip())
        if m:
            counts[m.group(1)] = int(m.group(2))
    bad = []
    if counts.get("bench-h64-r0-r0") != 0:
        bad.append("(0,0) 的 TF32 不为 0")
    ax1 = [(8, 4), (10, 4), (12, 4), (14, 4), (16, 4)]
    ax2 = [(12, 0), (12, 2), (12, 4), (12, 6), (12, 8)]
    for axis, name in ((ax1, "R2=4 轴"), (ax2, "R1=12 轴")):
        vals = [counts.get(f"bench-h64-r{a}-r{b}", -1) for a, b in axis]
        if any(v < 0 for v in vals) or any(y < x for x, y in zip(vals, vals[1:])):
            bad.append(f"{name} 不单调: {vals}")
    if bad:
        log("闸门失败: " + "; ".join(bad))
        return 1
    log(f"闸门通过，共 {len(counts)} 个变体")

    # ---------- 4. 逐元素正确性 ----------
    log("逐元素正确性（randn + 1/√d，vs float64）")
    rc, out, err = ssh(f"LANG=C.UTF-8 /data/home/xuzz/miniconda3/envs/infini/bin/python "
                       f"~/check_correct.py {BUILD} ~/scan64_out 2>&1", timeout=3600)
    log("正确性输出:\n" + (out or err or "(无输出)")[-3000:])
    if rc != 0:
        log(f"正确性脚本退出码 {rc}: {err[-500:]}")
        return 1

    # ---------- 4.5 GPU 空闲预检（他人进程会污染计时） ----------
    log("GPU 空闲预检")
    idle = False
    for i in range(45):          # 最多约 22 分钟
        rc, out, _ = ssh("nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l")
        n = int((out.strip() or "0").splitlines()[0] or 0)
        if n == 0:
            time.sleep(20)
            rc, out2, _ = ssh("nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l")
            if int((out2.strip() or "0").splitlines()[0] or 0) == 0:
                idle = True
                break
        if i % 4 == 0:
            log(f"  GPU 被占用（{n} 个计算进程），继续等待")
        time.sleep(30)
    if not idle:
        log("GPU 持续被他人占用，放弃本次计时——不产出受污染的数据")
        return 2
    log("GPU 空闲，开始计时")

    # ---------- 5. 穿插计时（基线 = 发布默认 (12,4)） ----------
    log("穿插计时：基线 bench-h64-r12-r4，9 轮")
    rc, out, err = ssh(f"cd {P} && LANG=C.UTF-8 python3 ~/run_interleaved.py "
                       f"--build {BUILD} --variants {P}/variants.txt "
                       f"--baseline-tag bench-h64-r12-r4 --rounds 9 --iter 100 --warmup 30 "
                       f"--out ~/scan64_out 2>&1", timeout=3600)
    log("计时输出尾部:\n" + out[-4000:])
    if rc != 0:
        log(f"计时脚本退出码 {rc}: {err[-500:]}")
        return 1

    # ---------- 6. 取回结果 ----------
    log("取回结果文件")
    for name in ("summary.csv", "correctness.csv", "paired_ratios.csv", "raw_runs.csv", "manifest.json"):
        rc, out, err = ssh(f"cat ~/scan64_out/{name}")
        if rc == 0 and out:
            (LOCAL / name).write_text(out, encoding="utf-8")
            log(f"  {name}: {len(out)} bytes")

    # 紧凑矩阵
    rc, out, _ = ssh(
        "python3 - <<'EOF'\n"
        "import csv\n"
        "focus={256,1024,4096,16384}\n"
        "rows=[r for r in csv.DictReader(open('/data/home/xuzz/scan64_out/paired_ratios.csv'))]\n"
        "by={}\n"
        "for r in rows:\n"
        "    if int(r['seqlen']) in focus:\n"
        "        by.setdefault((r['tag'],int(r['seqlen'])),[]).append((int(r['round']),(1-float(r['ratio']))*100))\n"
        "print('candidate,seqlen,'+','.join('r%d'%i for i in range(1,10)))\n"
        "for k in sorted(by):\n"
        "    v=[x for _,x in sorted(by[k])]\n"
        "    print('%s,%d,'%k+','.join('%.2f'%x for x in v))\n"
        "EOF")
    (LOCAL / "scan64_matrix.csv").write_text(out, encoding="utf-8")
    log(f"矩阵已存（{len(out)} bytes）")

    # ---------- 7. 清理临时盘 ----------
    rc, out, _ = ssh(f"rm -rf {BUILD} ~/scan64_out/_runs 2>/dev/null; "
                     f"df -h /dev/shm | tail -1")
    log("已清理临时盘: " + out.strip())

    log("流水线完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
