"""External strong baseline: PyTorch SDPA with an explicitly forced fused backend.

Pre-registration requirements honoured here:
  * the backend is forced, not left to autotune: sdpa_kernel([FLASH_ATTENTION]) raises
    instead of silently falling back to math;
  * the actual backend is recorded;
  * return contract is stated: plain SDPA gives O only.  O+LSE is only attempted through
    _scaled_dot_product_flash_attention, which returns logsumexp as a by-product;
  * same inputs (the very bins the kernels were timed on), same tolerance for O, same
    CUDA-event timing window (iter/warmup identical).
"""
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CELLS = [("X1", "X1X2", 1, 1), ("X2", "X1X2", 1, 0),
         ("X3", "X3X4", 4, 1), ("X4", "X3X4", 4, 0)]
CELLDIR = Path("cells")
ITER = int(os.environ.get("FA_ITER", "2000"))
WARMUP = int(os.environ.get("FA_WARMUP", "200"))
TOL = 1e-2


def load_f16(p, shape):
    a = np.fromfile(p, dtype=np.float16)
    assert a.size == int(np.prod(shape)), (str(p), a.size, shape)
    return torch.from_numpy(a.reshape(shape).copy()).cuda()


def load_f32(p, shape):
    a = np.fromfile(p, dtype=np.float32)
    assert a.size == int(np.prod(shape)), (str(p), a.size, shape)
    return a.reshape(shape).astype(np.float64)


def metrics(o, O):
    """O-only contract: SDPA does not publish LSE, so only O checks apply."""
    d = np.abs(o - O)
    per_head = [float(np.linalg.norm(d[:, :, h, :]) / np.linalg.norm(O[:, :, h, :]))
                for h in range(O.shape[2])]
    m = {"o_max_abs": float(d.max()),
         "o_rel_l2": float(np.linalg.norm(d) / np.linalg.norm(O)),
         "head_relL2_max": max(per_head), "finite": bool(np.isfinite(o).all())}
    m["pass"] = bool(m["finite"] and m["o_max_abs"] <= TOL and m["o_rel_l2"] <= TOL
                     and m["head_relL2_max"] <= TOL)
    return m


def main():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    out = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "device": torch.cuda.get_device_name(0),
           "iter": ITER, "warmup": WARMUP,
           "backend_forced": "FLASH_ATTENTION",
           "contract": "O only (SDPA); LSE attempted separately via flash op",
           "cells": {}}

    for cell, dname, batch, causal in CELLS:
        d = CELLDIR / dname
        shape = (batch, 1024, 12, 64)
        q = load_f16(d / "q.bin", shape)          # (b,s,h,d)
        k = load_f16(d / "k.bin", shape)
        v = load_f16(d / "v.bin", shape)
        qh = q.transpose(1, 2)                    # (b,h,s,d)
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)
        tag = "causal" if causal else "noncausal"
        O = load_f32(d / ("ref_out_%s.bin" % tag), shape)
        rec = {"batch": batch, "causal": bool(causal)}

        def call():
            return F.scaled_dot_product_attention(qh, kh, vh, is_causal=bool(causal),
                                                  scale=0.125)

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            o = call()
            torch.cuda.synchronize()
            for _ in range(WARMUP):
                call()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(ITER):
                call()
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / ITER
            rec["avg_ms"] = ms
            rec["backend_used"] = "flash (forced)"
            ocpu = o.transpose(1, 2).float().cpu().numpy().astype(np.float64)
            rec["metrics"] = metrics(ocpu, O)

            # LSE by-product, if this torch exposes it
            try:
                res = torch.ops.aten._scaled_dot_product_flash_attention(
                    qh, kh, vh, 0.0, bool(causal), False, scale=0.125)
                lse = res[1]
                L = load_f32(d / ("ref_lse_%s.bin" % tag), (batch, 12, 1024))
                lse_np = lse.float().cpu().numpy().astype(np.float64)
                rec["lse"] = {"shape": list(lse_np.shape),
                              "lse_max_abs": float(np.abs(lse_np - L).max()),
                              "lse_max_abs_vs_natural": float(np.abs(lse_np - L / np.log(2)).max())}
            except Exception as exc:                       # noqa: BLE001
                rec["lse"] = {"error": repr(exc)[:200]}
        out["cells"][cell] = rec
        m = rec["metrics"]
        print("%-3s flash %.5f ms  O=%.3e relL2=%.3e head=%.3e %s"
              % (cell, rec["avg_ms"], m["o_max_abs"], m["o_rel_l2"],
                 m["head_relL2_max"], "PASS" if m["pass"] else "FAIL"))
        if "lse_max_abs" in rec.get("lse", {}):
            print("     LSE (flash by-product) vs natural-log ref: %.3e   (vs log2-scaled: %.3e)"
                  % (rec["lse"]["lse_max_abs"], rec["lse"]["lse_max_abs_vs_natural"]))

    Path("sdpa.json").write_text(json.dumps(out, indent=2))
    print("written sdpa.json")


if __name__ == "__main__":
    main()
