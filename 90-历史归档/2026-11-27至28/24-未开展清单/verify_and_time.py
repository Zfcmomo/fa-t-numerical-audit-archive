"""Fail-closed correctness + fixed-protocol timing for four cells x {C, Dc1, E}.

Phase 1 (correctness): for every (cell, variant) dump O (and LSE for the custom
kernels), compute O/LSE max, per-head relL2 and finiteness, and ABORT on any failure.
E (torch SDPA from C++) is O-only by contract, so it has its own O gate.

Phase 2 (timing): task list = (cell, variant) pairs; permute the whole list, run it, then
run the reversed list; one process per measurement; 3 sessions x 7 rounds.
"""
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

V5 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5")
CELLS = [("X1", "X1X2", 1, 1), ("X2", "X1X2", 1, 0),
         ("X3", "X3X4", 4, 1), ("X4", "X3X4", 4, 0)]
VARIANTS = ("C", "Dc1", "E")
CELLDIR = Path("../cells")
OUT = Path("timing3")
TOL = 1e-2
ITER, WARMUP = 2000, 200
ROUNDS, SESSIONS = 7, 3


def exe(v):
    return str(V5 / ("v5bench-" + v))


def run_bench(cell, variant, batch, causal, out=None, lse=None, it=1, wu=1):
    d = CELLDIR / dict((c, dn) for c, dn, _, _ in CELLS)[cell]
    cmd = [exe(variant), str(d / "q.bin"), str(d / "k.bin"), str(d / "v.bin"),
           str(batch), "1024", "12", "0.125", str(causal)]
    if out:
        cmd.append(out)
        if lse:
            cmd.append(lse)
    env = dict(os.environ, FA_ITER=str(it), FA_WARMUP=str(wu))
    pr = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    if pr.returncode != 0:
        raise SystemExit("run failed %s/%s: %s" % (cell, variant, pr.stderr[-400:]))
    return pr.stdout


def load_f32(p, shape):
    a = np.fromfile(p, dtype=np.float32)
    assert a.size == int(np.prod(shape)), (str(p), a.size, shape)
    return a.reshape(shape).astype(np.float64)


def metrics(o, O, l=None, L=None):
    d = np.abs(o - O)
    per_head = [float(np.linalg.norm(d[:, :, h, :]) / np.linalg.norm(O[:, :, h, :]))
                for h in range(O.shape[2])]
    m = {"o_max_abs": float(d.max()), "o_rel_l2": float(np.linalg.norm(d) / np.linalg.norm(O)),
         "head_relL2_max": max(per_head), "finite": bool(np.isfinite(o).all())}
    ok = m["finite"] and m["o_max_abs"] <= TOL and m["o_rel_l2"] <= TOL and m["head_relL2_max"] <= TOL
    if l is not None:
        dl = np.abs(l - L)
        m["lse_max_abs"] = float(dl.max())
        ok = ok and m["lse_max_abs"] <= TOL and bool(np.isfinite(l).all())
    m["pass"] = bool(ok)
    return m


def correctness():
    res = {"tolerance": TOL, "cells": {}}
    bad = []
    for cell, dname, batch, causal in CELLS:
        d = CELLDIR / dname
        tag = "causal" if causal else "noncausal"
        O = load_f32(d / ("ref_out_%s.bin" % tag), (batch, 1024, 12, 64))
        L = load_f32(d / ("ref_lse_%s.bin" % tag), (batch, 12, 1024))
        rec = {"batch": batch, "causal": bool(causal), "variants": {}}
        for v in VARIANTS:
            op = d / ("%s_%s_out.bin" % (cell, v))
            lp = d / ("%s_%s_lse.bin" % (cell, v))
            for p in (op, lp):
                if p.exists():
                    p.unlink()
            stdout = run_bench(cell, v, batch, causal,
                               out=str(op), lse=(str(lp) if v != "E" else None))
            banner = [x for x in stdout.splitlines() if x.startswith(("CAP", "REALBENCH"))]
            o = load_f32(op, (batch, 1024, 12, 64))
            l = load_f32(lp, (batch, 12, 1024)) if v != "E" else None
            m = metrics(o, O, l, L if l is not None else None)
            m["banner"] = banner
            m["contract"] = "O-only" if v == "E" else "O+LSE"
            rec["variants"][v] = m
            print("%-3s %-4s O=%.3e head=%.3e %s  %s %s"
                  % (cell, v, m["o_max_abs"], m["head_relL2_max"],
                     ("LSE=%.3e" % m["lse_max_abs"]) if "lse_max_abs" in m else "LSE=n/a",
                     "PASS" if m["pass"] else "FAIL", m["contract"]), flush=True)
            if not m["pass"]:
                bad.append("%s/%s" % (cell, v))
        res["cells"][cell] = rec
    Path("correctness3.json").write_text(json.dumps(res, indent=2))
    if bad:
        raise SystemExit("FAIL-CLOSED: these (cell,variant) failed the contract: %r" % (bad,))
    print("correctness gate: all (cell,variant) pass")


def timing():
    OUT.mkdir(exist_ok=True)
    tasks = [(c, v) for c, _, _, _ in CELLS for v in VARIANTS]
    ck_path = OUT / "timing3_ckpt.json"
    ck = json.loads(ck_path.read_text()) if ck_path.exists() else {"per": {}, "positions": {}}
    ck["meta"] = {"iter": ITER, "warmup": WARMUP, "rounds": ROUNDS, "sessions": SESSIONS,
                  "tasks": ["%s|%s" % t for t in tasks],
                  "protocol": "whole (cell,variant) list permuted then fully reversed; "
                              "one process per measurement; E is C++ SDPA (O-only)"}
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True)
    if q.stdout.strip():
        raise SystemExit("GPU busy: %r" % q.stdout)
    for s in range(1, SESSIONS + 1):
        # stability guard: 5 quick X1/C probes.  A contaminated block is discarded,
        # never averaged in (shared GPU: another job during the block inflates ~60%).
        probes = []
        for _ in range(5):
            out = run_bench("X1", "C", 1, 1, it=500, wu=50)
            probes.append(float([x for x in out.splitlines() if x.startswith("REALBENCH")][0]
                                .split("avg_ms=")[1]))
        spread = (max(probes) - min(probes)) / (sum(probes) / len(probes))
        print("session %d pilot X1/C: %s spread=%.4f"
              % (s, ["%.5f" % x for x in probes], spread), flush=True)
        ck.setdefault("pilots", {})["s%d" % s] = probes
        ck_path.write_text(json.dumps(ck, indent=2))
        if spread > 0.01:
            raise SystemExit("CONTAMINATED: pilot spread %.4f > 1%% on session %d "
                             "(shared GPU busy)" % (spread, s))
        rng = random.Random(20261202 + s)
        for r in range(1, ROUNDS + 1):
            keys = ["%s|%s|s%d|r%d" % (c, v, s, r) for c, v in tasks]
            if all(k in ck["per"] for k in keys):
                print("skip s%d r%d" % (s, r), flush=True)
                continue
            order = list(range(len(tasks)))
            rng.shuffle(order)
            seq = order + order[::-1]
            got = {k: [] for k in keys}
            pos = {}
            t0 = time.time()
            for i, oi in enumerate(seq):
                cell, v = tasks[oi]
                batch, causal = [(b, k) for c, _, b, k in CELLS if c == cell][0]
                stdout = run_bench(cell, v, batch, causal)
                line = [x for x in stdout.splitlines() if x.startswith("REALBENCH")][0]
                got["%s|%s|s%d|r%d" % (cell, v, s, r)].append(float(line.split("avg_ms=")[1]))
                pos.setdefault(v, []).append(i)
            for k, v_ in got.items():
                assert len(v_) == 2, (k, v_)
                ck["per"][k] = v_
            ck["positions"]["s%d|r%d" % (s, r)] = {v: sum(x) / len(x) for v, x in pos.items()}
            ck_path.write_text(json.dumps(ck, indent=2))
            print("s%d r%d %.1fs %s" % (s, r, time.time() - t0,
                  " ".join("%s=%.5f" % (k.split("|")[0] + "/" + k.split("|")[1], sum(v_) / 2)
                           for k, v_ in list(got.items())[:4])), flush=True)
    print("keys:", len(ck["per"]), "expected:", len(tasks) * ROUNDS * SESSIONS)


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:
        timing()
    else:
        correctness()
