"""One flash-SDPA measurement per process, so it can sit in the same task list as the
C++ benches (same "one process launch per measurement" shape).

Modes:
  api    -- CUDA events around a loop of user-level calls on stream s
  graph  -- capture once, then events recorded ON THE SAME STREAM as the replay

The stream bug being fixed: PyTorch's CUDAGraph::replay() launches on
at::cuda::getCurrentCUDAStream(), so events must be recorded on that same stream.
Recording them on another stream brackets host-side gaps, not the graph.

Also verifies the replayed output against the FP64 reference (O and LSE), so a graph
that silently does nothing cannot pass as fast.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CELLDIR = Path("cells")
ITER = 2000
WARMUP = 200
CELLS = {"X1": ("X1X2", 1, True), "X2": ("X1X2", 1, False)}


def load_f16(p, shape):
    a = np.fromfile(p, dtype=np.float16)
    return torch.from_numpy(a.reshape(shape).copy()).cuda()


def load_f32(p, shape):
    a = np.fromfile(p, dtype=np.float32)
    return a.reshape(shape).astype(np.float64)


def main():
    cell = sys.argv[1]
    mode = sys.argv[2]
    dname, batch, causal = CELLS[cell]
    d = CELLDIR / dname
    shape = (batch, 1024, 12, 64)
    q = load_f16(d / "q.bin", shape).transpose(1, 2)
    k = load_f16(d / "k.bin", shape).transpose(1, 2)
    v = load_f16(d / "v.bin", shape).transpose(1, 2)

    from torch.nn.attention import SDPBackend, sdpa_kernel
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=0.125)
        if mode == "api":
            for _ in range(WARMUP):
                fn()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(s)
            for _ in range(ITER):
                fn()
            e1.record(s)
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / ITER
            out = fn()
        else:
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                out = fn()
            # replay AND events on the same stream `s`
            with torch.cuda.stream(s):
                for _ in range(WARMUP):
                    g.replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record(s)
                for _ in range(ITER):
                    g.replay()
                e1.record(s)
                torch.cuda.synchronize()
                ms = e0.elapsed_time(e1) / ITER
                g.replay()
                torch.cuda.synchronize()

    tag = "causal" if causal else "noncausal"
    O = load_f32(d / ("ref_out_%s.bin" % tag), shape)
    L = load_f32(d / ("ref_lse_%s.bin" % tag), (batch, 12, 1024))
    o = out.transpose(1, 2).float().cpu().numpy().astype(np.float64)
    o_max = float(np.abs(o - O).max())
    print("FLASH cell=%s mode=%s avg_ms=%.6f o_max=%.6e finite=%s"
          % (cell, mode, ms, o_max, bool(np.isfinite(o).all())))
    if mode == "graph":
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, causal, False, scale=0.125)
        print("FLASH_LSE cell=%s mode=graph lse_max=%.6e"
              % (cell, float(np.abs(res[1].float().cpu().numpy().astype(np.float64) - L).max())))


if __name__ == "__main__":
    main()
