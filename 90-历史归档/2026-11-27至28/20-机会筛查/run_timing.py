"""Timing for the four cells x three candidates, palindrome within each round.

Protocol (fixed in the pre-registration, same as v5):
  * task list = 4 cells x 3 candidates = 12 entries
  * each round: permute the whole list, run it forward, then run it reversed;
    a key's value is the mean of its two mirrored measurements
  * 3 separate idle blocks ("sessions") x 7 rounds
  * CUDA-event timing inside the binary, FA_ITER/FA_WARMUP fixed

Writes timing/session<N>.json and timing/timing_ckpt.json (per-round checkpoint).
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

V5 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5")
CANDS = {"C": V5 / "v5bench-C", "D": V5 / "v5bench-D", "Dc1": V5 / "v5bench-Dc1"}
CELLS = [("X1", "X1X2", 1, 1), ("X2", "X1X2", 1, 0),
         ("X3", "X3X4", 4, 1), ("X4", "X3X4", 4, 0)]
CELLDIR = Path("cells")
OUT = Path("timing")
ITER = int(os.environ.get("FA_ITER", "2000"))
WARMUP = int(os.environ.get("FA_WARMUP", "200"))
ROUNDS = 7
SESSIONS = 3


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm",
                        "--format=csv,noheader"], capture_output=True, text=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True)
    return {"gpu": q.stdout.strip(), "apps": apps.stdout.strip()}


def run_one(cell, dname, batch, causal, cand):
    d = CELLDIR / dname
    env = dict(os.environ, FA_ITER=str(ITER), FA_WARMUP=str(WARMUP))
    pr = subprocess.run([str(CANDS[cand]), str(d / "q.bin"), str(d / "k.bin"), str(d / "v.bin"),
                         str(batch), "1024", "12", "0.125", str(causal)],
                        capture_output=True, text=True, env=env, timeout=1800)
    if pr.returncode != 0:
        raise SystemExit("run failed %s %s: %s" % (cell, cand, pr.stderr[-300:]))
    line = [x for x in pr.stdout.splitlines() if x.startswith("REALBENCH")][0]
    return float(line.split("avg_ms=")[1])


def main():
    OUT.mkdir(exist_ok=True)
    tasks = [(c, d, b, k) for (c, d, b, k) in CELLS]
    keys = [(c, cand) for (c, _, _, _) in tasks for cand in ("C", "D", "Dc1")]
    pre = gpu_state()
    print("pre-flight:", pre, flush=True)
    if pre["apps"]:
        raise SystemExit("GPU busy, refusing to time")

    ckpt_path = OUT / "timing_ckpt.json"
    ckpt = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {"per": {}, "meta": {}}
    ckpt["meta"] = {"iter": ITER, "warmup": WARMUP, "rounds": ROUNDS, "sessions": SESSIONS,
                    "cells": {c: {"dir": d, "batch": b, "causal": k} for c, d, b, k in CELLS},
                    "binaries": {k: str(v) for k, v in CANDS.items()}}

    for s in range(1, SESSIONS + 1):
        rng = random.Random(20261128 + s)
        for r in range(1, ROUNDS + 1):
            done = [k for k in ckpt["per"] if k.endswith("|s%d|r%d" % (s, r))]
            if len(done) == len(keys):
                print("skip s%d r%d (already done)" % (s, r), flush=True)
                continue
            order = list(range(len(tasks)))
            rng.shuffle(order)
            seq = [(order[i], +1) for i in range(len(order))] + \
                  [(order[i], -1) for i in reversed(range(len(order)))]
            got = {k: [] for k in keys}
            t0 = time.time()
            for oi, direction in seq:
                cell, dname, batch, causal = tasks[oi]
                for cand in ("C", "D", "Dc1"):
                    ms = run_one(cell, dname, batch, causal, cand)
                    got[(cell, cand)].append(ms)
            for (cell, cand), v in got.items():
                assert len(v) == 2, (cell, cand, v)
                ckpt["per"]["%s|%s|s%d|r%d" % (cell, cand, s, r)] = v
            ckpt_path.write_text(json.dumps(ckpt, indent=2))
            print("s%d r%d  %.1fs  " % (s, r, time.time() - t0)
                  + " ".join("%s/%s=%.5f" % (c, k, sum(v) / 2) for (c, k), v in
                             list(got.items())[:4]), flush=True)
        (OUT / ("session%d.json" % s)).write_text(json.dumps(
            {k: v for k, v in ckpt["per"].items() if "|s%d|" % s in k}, indent=2))

    ckpt["post"] = gpu_state()
    ckpt_path.write_text(json.dumps(ckpt, indent=2))
    print("post:", ckpt["post"])
    print("measurements:", len(ckpt["per"]), "keys expected:", len(keys) * ROUNDS * SESSIONS)


if __name__ == "__main__":
    sys.exit(main())
