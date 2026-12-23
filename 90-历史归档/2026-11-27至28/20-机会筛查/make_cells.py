"""Build the four screening cells and their FP64 references.

X1/X2: layer 2, window 0, all 12 heads, B=1  (must reproduce v5/h12/L2W0 byte-for-byte)
X3/X4: layer 2, windows 0..3, all 12 heads, B=4  (batch = four *different* text windows)

Writes into <cwd>/cells/<cell>/ : q.bin k.bin v.bin ref_out_f64.bin ref_lse_f64.bin
plus cells/manifest.json with sha256 of everything and the text/model provenance.

Run with the infini env; HF_HOME must point at the existing cache (offline ok).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "distilgpt2"
TEXT = os.path.expanduser("~/flashattention-t-artifact/replay/tinyshake.txt")
SEQLEN = 1024
WINDOWS = [0, 6000, 14000, 22000]
LAYER = 2
SCALE = 0.125
OUT = Path("cells")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def collect(model, ids, layer):
    """Return {window_index: (q,k,v) float32 (h,s,d)} for one layer, all heads."""
    caps = {}
    h = model.transformer.h[layer].attn.c_attn.register_forward_hook(
        lambda mod, inp, out: caps.__setitem__("v", out.detach()))
    out = {}
    d = model.config.n_embd // model.config.n_head
    with torch.no_grad():
        for wi, off in enumerate(WINDOWS):
            x = torch.tensor([ids[off:off + SEQLEN]], dtype=torch.long)
            caps.clear()
            model(input_ids=x)
            fused = caps["v"]
            q, k, v = fused.split(model.config.n_embd, dim=2)
            def heads(t):
                # (1,s,h*d) -> (h,s,d)
                return t.view(1, SEQLEN, model.config.n_head, d).permute(0, 2, 1, 3)[0].float().numpy()
            out[wi] = (heads(q), heads(k), heads(v))
    h.remove()
    return out


def reference(q, k, v, causal):
    """FP64 reference. q,k,v: (b,s,h,d) float16 -> (O (b,s,h,d), LSE (b,h,s)) float64."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    b, s, h, d = q64.shape
    O = np.empty((b, s, h, d), dtype=np.float64)
    L = np.empty((b, h, s), dtype=np.float64)
    mask = np.triu(np.full((s, s), -np.inf), k=1) if causal else None
    for bi in range(b):
        for hi in range(h):
            sc = q64[bi, :, hi, :] @ k64[bi, :, hi, :].T * SCALE
            if mask is not None:
                sc = sc + mask
            m = sc.max(axis=1)
            p = np.exp(sc - m[:, None])
            den = p.sum(axis=1)
            O[bi, :, hi, :] = (p @ v64[bi, :, hi, :]) / den[:, None]
            L[bi, hi, :] = m + np.log(den)
    return O, L


def main():
    OUT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    ids = tok(open(TEXT, encoding="utf-8").read())["input_ids"]
    print("tokens=%d layer=%d windows=%s heads=%d d=%d"
          % (len(ids), LAYER, WINDOWS, model.config.n_head,
             model.config.n_embd // model.config.n_head))
    qkv = collect(model, ids, LAYER)

    man = {"model": MODEL, "layer": LAYER, "seqlen": SEQLEN, "scale": SCALE,
           "windows": WINDOWS, "text": TEXT, "text_sha256": sha(TEXT),
           "text_tokens": len(ids), "cells": {}}

    def cell(name, batch):
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        q = np.stack([np.transpose(qkv[wi][0], (1, 0, 2)) for wi in range(batch)])  # (b,s,h,d)
        k = np.stack([np.transpose(qkv[wi][1], (1, 0, 2)) for wi in range(batch)])
        v = np.stack([np.transpose(qkv[wi][2], (1, 0, 2)) for wi in range(batch)])
        q16, k16, v16 = (x.astype(np.float16) for x in (q, k, v))
        for nm, arr in (("q", q16), ("k", k16), ("v", v16)):
            Path(d / (nm + ".bin")).write_bytes(np.ascontiguousarray(arr).tobytes())
        entry = {"batch": batch, "shape": list(q16.shape), "scale": SCALE,
                 "inputs": {nm: sha(d / (nm + ".bin")) for nm in ("q", "k", "v")}}
        for causal in (False, True):
            O, L = reference(q16, k16, v16, causal)
            tag = "causal" if causal else "noncausal"
            (d / ("ref_out_%s.bin" % tag)).write_bytes(np.ascontiguousarray(O, np.float32).tobytes())
            (d / ("ref_lse_%s.bin" % tag)).write_bytes(np.ascontiguousarray(L, np.float32).tobytes())
            entry["reference_" + tag] = {
                "out_sha256": sha(d / ("ref_out_%s.bin" % tag)),
                "lse_sha256": sha(d / ("ref_lse_%s.bin" % tag)),
                "max_abs_logit": float(np.abs((q16.astype(np.float64).transpose(0, 2, 1, 3)
                                               @ k16.astype(np.float64).transpose(0, 2, 3, 1)).max()
                                              * SCALE)),
                "lse_max": float(L.max()), "lse_min": float(L.min())}
        man["cells"][name] = entry
        print("%-10s B=%d shape=%s q=%s" % (name, batch, q16.shape, entry["inputs"]["q"][:16]))

    cell("X1X2", 1)      # B=1, window 0  -> used for X1 (causal) and X2 (non-causal)
    cell("X3X4", 4)      # B=4, windows 0..3 -> X3 (causal) and X4 (non-causal)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print("written cells/manifest.json")


if __name__ == "__main__":
    main()
