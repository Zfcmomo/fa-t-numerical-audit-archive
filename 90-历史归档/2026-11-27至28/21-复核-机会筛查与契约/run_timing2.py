"""Fixed-protocol timing for X1/X2: true palindrome over the WHOLE task list.

Differences from run_timing.py (which the review rejected):
  * the task list is (cell, variant) pairs, not cells-with-a-fixed-inner-loop, so the
    reverse pass really is the mirror of the forward pass;
  * every task is ONE process launch, including the flash tasks, so all variants sit at
    the same "process + internal CUDA-event loop" layer;
  * the flash graph mode records its events on the replay stream (verified output);
  * each measurement's CAP/stdout banner is stored.

3 sessions x 7 rounds x (8 tasks x 2 directions) = 336 process launches.
"""
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

V5 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5")
PY = "/data/home/xuzz/miniconda3/envs/infini/bin/python"
CELLDIR = Path("../cells")
OUT = Path("timing")
ITER, WARMUP = 2000, 200
ROUNDS, SESSIONS = 7, 3

TASKS = [("X1", "C"), ("X1", "Dc1"), ("X1", "flash_api"), ("X1", "flash_graph"),
         ("X2", "C"), ("X2", "Dc1"), ("X2", "flash_api"), ("X2", "flash_graph")]
CELLS = {"X1": ("X1X2", 1, 1), "X2": ("X1X2", 1, 0)}


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm",
                        "--format=csv,noheader"], capture_output=True, text=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True)
    return {"gpu": q.stdout.strip(), "apps": apps.stdout.strip()}


def measure(cell, variant):
    dname, batch, causal = CELLS[cell]
    d = CELLDIR / dname
    env = dict(os.environ, FA_ITER=str(ITER), FA_WARMUP=str(WARMUP))
    if variant.startswith("flash"):
        cmd = [PY, "flash_one.py", cell, variant.split("_")[1]]
    else:
        cmd = [str(V5 / ("v5bench-" + variant)), str(d / "q.bin"), str(d / "k.bin"),
               str(d / "v.bin"), str(batch), "1024", "12", "0.125", str(causal)]
    pr = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    if pr.returncode != 0:
        raise SystemExit("failed %s %s: %s" % (cell, variant, pr.stderr[-300:]))
    banner = [x for x in pr.stdout.splitlines() if x.startswith(("CAP", "FLASH"))]
    if variant.startswith("flash"):
        ms = float([x for x in pr.stdout.splitlines() if "avg_ms=" in x][0].split("avg_ms=")[1].split()[0])
    else:
        ms = float([x for x in pr.stdout.splitlines() if x.startswith("REALBENCH")][0]
                   .split("avg_ms=")[1])
    return ms, banner


def main():
    OUT.mkdir(exist_ok=True)
    pre = gpu_state()
    print("pre-flight:", pre, flush=True)
    if pre["apps"]:
        raise SystemExit("GPU busy")
    ck_path = OUT / "timing2_ckpt.json"
    ck = json.loads(ck_path.read_text()) if ck_path.exists() else {"per": {}, "banners": {}}
    ck["meta"] = {"iter": ITER, "warmup": WARMUP, "rounds": ROUNDS, "sessions": SESSIONS,
                  "tasks": ["%s|%s" % t for t in TASKS],
                  "protocol": "whole (cell,variant) list permuted then fully reversed; "
                              "one process per measurement",
                  "binaries": {k: str(V5 / ("v5bench-" + k)) for k in ("C", "D", "Dc1")}}
    for s in range(1, SESSIONS + 1):
        rng = random.Random(20261201 + s)
        for r in range(1, ROUNDS + 1):
            keys = ["%s|%s|s%d|r%d" % (c, v, s, r) for c, v in TASKS]
            if all(k in ck["per"] for k in keys):
                print("skip s%d r%d" % (s, r), flush=True)
                continue
            order = list(range(len(TASKS)))
            rng.shuffle(order)
            seq = order + order[::-1]
            got = {k: [] for k in keys}
            t0 = time.time()
            pos = []
            for i, oi in enumerate(seq):
                cell, variant = TASKS[oi]
                ms, banner = measure(cell, variant)
                got["%s|%s|s%d|r%d" % (cell, variant, s, r)].append(ms)
                ck["banners"].setdefault("%s|%s" % (cell, variant), banner)
                pos.append((variant, i))
            for k, v in got.items():
                assert len(v) == 2, (k, v)
                ck["per"][k] = v
            # position symmetry check for every variant
            mirror = {}
            for i, oi in enumerate(seq):
                mirror.setdefault(TASKS[oi][1], []).append(i)
            ck.setdefault("positions", {})["s%d|r%d" % (s, r)] = {
                v: sum(x) / len(x) for v, x in mirror.items()}
            ck_path.write_text(json.dumps(ck, indent=2))
            print("s%d r%d %.1fs %s" % (s, r, time.time() - t0,
                  " ".join("%s=%.5f" % (k.split("|")[0] + "/" + k.split("|")[1], sum(v) / 2)
                           for k, v in list(got.items())[:4])), flush=True)
    ck["post"] = gpu_state()
    ck_path.write_text(json.dumps(ck, indent=2))
    print("post:", ck["post"], "keys:", len(ck["per"]), "expected:", len(TASKS) * ROUNDS * SESSIONS)


if __name__ == "__main__":
    main()
