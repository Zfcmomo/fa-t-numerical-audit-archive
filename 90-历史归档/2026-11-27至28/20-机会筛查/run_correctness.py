"""Correctness on exactly the inputs that will be timed.

For each cell x candidate: one-shot run of the timing binary with O/LSE dump, then
metrics against the FP64 reference of the *same* FP16 bins.  Contract is the audit's:
O max abs <= 1e-2, LSE max abs <= 1e-2, overall relL2 <= 1e-2, per-head relL2 <= 1e-2,
all finite.  A candidate that fails here is excluded from the oracle for that cell.

Writes correctness.json.  CPU only apart from the kernel run itself.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

V5 = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
          "flashattention-t/ampere/cxx-tests/fwd_validation_audit_v5")
TOL = 1e-2
CELLS = [("X1", "X1X2", 1, 1), ("X2", "X1X2", 1, 0),
         ("X3", "X3X4", 4, 1), ("X4", "X3X4", 4, 0)]
CANDS = {"C": V5 / "v5bench-C", "D": V5 / "v5bench-D", "Dc1": V5 / "v5bench-Dc1"}
CELLDIR = Path("cells")


def load_f32(p, shape):
    a = np.fromfile(p, dtype=np.float32)
    assert a.size == int(np.prod(shape)), (p, a.size, shape)
    return a.reshape(shape).astype(np.float64)


def metrics(o, l, O, L):
    d = np.abs(o - O)
    o_max = float(d.max())
    o_rel = float(np.linalg.norm(d) / np.linalg.norm(O))
    per_head = []
    for h in range(O.shape[2]):
        dh = d[:, :, h, :]
        per_head.append(float(np.linalg.norm(dh) / np.linalg.norm(O[:, :, h, :])))
    dl = np.abs(l - L)
    m = {"o_max_abs": o_max, "o_rel_l2": o_rel, "head_relL2_max": max(per_head),
         "lse_max_abs": float(dl.max()),
         "finite": bool(np.isfinite(o).all() and np.isfinite(l).all())}
    m["pass"] = bool(m["finite"] and o_max <= TOL and m["lse_max_abs"] <= TOL
                     and o_rel <= TOL and m["head_relL2_max"] <= TOL)
    return m


def main():
    man = json.loads((CELLDIR / "manifest.json").read_text())
    out = {"tolerance": TOL, "cells": {}}
    for cell, dname, batch, causal in CELLS:
        d = CELLDIR / dname
        shape = (batch, 1024, 12, 64)
        tag = "causal" if causal else "noncausal"
        O = load_f32(d / ("ref_out_%s.bin" % tag), shape)
        L = load_f32(d / ("ref_lse_%s.bin" % tag), (batch, 12, 1024))
        rec = {"batch": batch, "causal": bool(causal), "candidates": {}}
        for name, exe in CANDS.items():
            op = d / ("%s_%s_out.bin" % (cell, name))
            lp = d / ("%s_%s_lse.bin" % (cell, name))
            for p in (op, lp):
                if p.exists():
                    p.unlink()
            env = dict(os.environ, FA_ITER="1", FA_WARMUP="1")
            pr = subprocess.run([str(exe), str(d / "q.bin"), str(d / "k.bin"), str(d / "v.bin"),
                                 str(batch), "1024", "12", "0.125", str(causal),
                                 str(op), str(lp)],
                                capture_output=True, text=True, env=env, timeout=900)
            if pr.returncode != 0:
                rec["candidates"][name] = {"pass": False, "error": pr.stderr[-400:]}
                continue
            cap = [x for x in pr.stdout.splitlines() if x.startswith("CAP")]
            rec["cap"] = cap
            o = load_f32(op, shape)
            l = load_f32(lp, (batch, 12, 1024))
            rec["candidates"][name] = metrics(o, l, O, L)
            print("%-3s %-4s O=%.3e relL2=%.3e head=%.3e LSE=%.3e %s"
                  % (cell, name, rec["candidates"][name]["o_max_abs"],
                     rec["candidates"][name]["o_rel_l2"],
                     rec["candidates"][name]["head_relL2_max"],
                     rec["candidates"][name]["lse_max_abs"],
                     "PASS" if rec["candidates"][name]["pass"] else "FAIL"))
        out["cells"][cell] = rec
    out["manifest_sha256"] = __import__("hashlib").sha256(
        (CELLDIR / "manifest.json").read_bytes()).hexdigest()
    Path("correctness.json").write_text(json.dumps(out, indent=2))
    print("written correctness.json")
    print(json.dumps({c: {k: v["pass"] for k, v in out["cells"][c]["candidates"].items()}
                      for c in out["cells"]}, indent=1))


if __name__ == "__main__":
    main()
