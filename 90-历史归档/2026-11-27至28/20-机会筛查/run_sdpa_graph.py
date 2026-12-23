"""SDPA under CUDA-Graph replay: removes the Python/dispatch layer from the timing.

The plain SDPA number includes per-call Python dispatch, while the custom kernels were
timed inside C++ around a direct launch.  Comparing those two directly would credit the
custom kernel with a dispatch overhead it does not pay but the baseline does.  Graph
replay makes the comparison two "one launch per iteration" measurements.

Also reports, for transparency, the no-graph number measured in the same process.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CELLS = [("X1", "X1X2", 1, 1), ("X2", "X1X2", 1, 0),
         ("X3", "X3X4", 4, 1), ("X4", "X3X4", 4, 0)]
CELLDIR = Path("cells")
ITER = int(os.environ.get("FA_ITER", "2000"))
WARMUP = int(os.environ.get("FA_WARMUP", "200"))


def load_f16(p, shape):
    a = np.fromfile(p, dtype=np.float16)
    return torch.from_numpy(a.reshape(shape).copy()).cuda()


def time_call(fn, stream):
    for _ in range(WARMUP):
        fn()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(stream)
    for _ in range(ITER):
        fn()
    e1.record(stream)
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / ITER


def main():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {"iter": ITER, "warmup": WARMUP, "backend_forced": "FLASH_ATTENTION",
           "note": "graph replay removes Python dispatch from both sides of the comparison",
           "cells": {}}
    for cell, dname, batch, causal in CELLS:
        d = CELLDIR / dname
        shape = (batch, 1024, 12, 64)
        q = load_f16(d / "q.bin", shape).transpose(1, 2)
        k = load_f16(d / "k.bin", shape).transpose(1, 2)
        v = load_f16(d / "v.bin", shape).transpose(1, 2)
        rec = {"batch": batch, "causal": bool(causal)}
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            rec["no_graph_ms"] = time_call(
                lambda: F.scaled_dot_product_attention(q, k, v, is_causal=bool(causal),
                                                       scale=0.125), stream)
            # capture
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                for _ in range(3):
                    F.scaled_dot_product_attention(q, k, v, is_causal=bool(causal), scale=0.125)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=bool(causal), scale=0.125)
            rec["graph_ms"] = time_call(g.replay, s)
            g.replay()
            torch.cuda.synchronize()
            rec["graph_first_out_finite"] = bool(torch.isfinite(o).all())
        out["cells"][cell] = rec
        print("%-3s no_graph=%.5f ms  graph_replay=%.5f ms  finite=%s"
              % (cell, rec["no_graph_ms"], rec["graph_ms"], rec["graph_first_out_finite"]))
    Path("sdpa_graph.json").write_text(json.dumps(out, indent=2))
    print("written sdpa_graph.json")


if __name__ == "__main__":
    main()
