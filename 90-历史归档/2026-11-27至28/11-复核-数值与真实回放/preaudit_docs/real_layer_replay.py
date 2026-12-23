"""Real-layer Q/K/V replay: where does a real workload sit vs the measured boundary?

The sweep put D's 1e-2 budget boundary at a per-row logit span of ~29 (d=64, scale=1/8).
This script asks whether a real model's attention lands inside or outside that boundary.

Model: distilgpt2 (6 layers, 12 heads, head_dim 64, n_positions 1024, scale = 1/8), which
matches the kernel's d=64 / S=1024 / scale geometry exactly.  GPT-2 has no RoPE (positions
are added to the input embedding), so hooking `attn.c_attn` and splitting its output gives
*exactly* the q,k used in the dot product -- no approximation in the extraction.

Two span definitions are reported:
  * full-row  : over all 1024 keys (what the non-causal kernel actually sees)
  * causal    : over keys j <= r (what a causal LM actually does)

Then one (layer, 4 heads) selection is fed to the four kernel variants with the FP64
reference, so we get both the span distribution and the resulting O/LSE error on real data.

Run with the infini env (needs torch + transformers + numpy), from fwd_invariant/:
    export HF_ENDPOINT=https://hf-mirror.com HF_HOME=~/flashattention-t-artifact/replay/hf
    python real_layer_replay.py --outdir replay
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import validate as V

MODEL = "distilgpt2"
TEXT = os.path.expanduser("~/flashattention-t-artifact/replay/tinyshake.txt")
SEQLEN = 1024
WINDOWS = [0, 6000, 14000, 22000]      # token offsets into the text
SCALE = 0.125


def collect(model, ids):
    """Return {(layer, window): (q,k,v) float32 (h,s,d)} for every layer."""
    caps = {}
    handles = []
    for li, blk in enumerate(model.transformer.h):
        def hook(mod, inp, out, li=li):
            caps[li] = out.detach()
        handles.append(blk.attn.c_attn.register_forward_hook(hook))
    out = {}
    with torch.no_grad():
        for wi, off in enumerate(WINDOWS):
            x = torch.tensor([ids[off:off + SEQLEN]], dtype=torch.long)
            caps.clear()
            model(input_ids=x)
            for li, fused in caps.items():                    # (1, s, 3*d)
                d = model.config.n_embd // model.config.n_head
                q, k, v = fused.split(model.config.n_embd, dim=2)
                def heads(t):
                    return t.view(1, SEQLEN, model.config.n_head, d).permute(0, 2, 1, 3)[0].float().numpy()
                out[(li, wi)] = (heads(q), heads(k), heads(v))
    for h in handles:
        h.remove()
    return out


def spans(qh, kh):
    """(max|logit|, full per-row span, causal per-row span) in fp64 for one head."""
    s64 = np.matmul(qh.astype(np.float64), kh.astype(np.float64).T) * SCALE
    full = np.abs(s64).max()
    sp_full = (s64.max(axis=1) - s64.min(axis=1))
    n = s64.shape[0]
    lower = np.tril(np.ones((n, n), dtype=bool))
    sp_causal = np.nanmax(np.where(lower, s64, -np.inf), axis=1) - \
                np.nanmin(np.where(lower, s64, np.inf), axis=1)
    return full, sp_full, sp_causal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(V.HERE, "replay"))
    ap.add_argument("--layer", type=int, default=3, help="layer used for the kernel run")
    ap.add_argument("--heads", type=int, default=4, help="how many heads to feed the kernel")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    ids = tok(open(TEXT, encoding="utf-8").read())["input_ids"]
    print("text tokens: %d ; windows %s ; layers %d heads %d d_head %d"
          % (len(ids), WINDOWS, len(model.transformer.h), model.config.n_head,
             model.config.n_embd // model.config.n_head))

    qkv = collect(model, ids)
    rows = []
    for (li, wi), (q, k, v) in sorted(qkv.items()):
        for hh in range(q.shape[0]):
            mx, spf, spc = spans(q[hh], k[hh])
            rows.append({"layer": li, "window": wi, "head": hh,
                         "max_abs_logit": float(mx),
                         "span_full_p50": float(np.median(spf)),
                         "span_full_max": float(spf.max()),
                         "span_causal_p50": float(np.median(spc)),
                         "span_causal_max": float(spc.max())})
    x = np.array([r["span_full_max"] for r in rows])
    c = np.array([r["span_causal_max"] for r in rows])
    cf = np.array([r["span_full_p50"] for r in rows])
    cc = np.array([r["span_causal_p50"] for r in rows])
    def pc(v, label):
        print("  %-22s p50=%6.1f p90=%6.1f p99=%6.1f max=%7.1f   frac>29: %.3f" %
              (label, np.percentile(v, 50), np.percentile(v, 90), np.percentile(v, 99),
               v.max(), float((v > 29).mean())))
    print("\n=== per-(layer,head,window) row-span distribution (n=%d) ===" % len(rows))
    pc(cf, "full, row median")
    pc(x, "full, row max")
    pc(cc, "causal, row median")
    pc(c, "causal, row max")

    # ---- kernel run on one real (layer, heads) selection ----
    q, k, v = qkv[(a.layer, 0)]
    hs = list(range(a.heads))
    qq = np.transpose(q[hs], (1, 0, 2)).astype(np.float16)[None]      # (1,s,h,d)
    kk = np.transpose(k[hs], (1, 0, 2)).astype(np.float16)[None]
    vv = np.transpose(v[hs], (1, 0, 2)).astype(np.float16)[None]
    d = os.path.join(a.outdir, "layer%d_w0_h%d" % (a.layer, a.heads))
    os.makedirs(d, exist_ok=True)
    qp, kp, vp = (os.path.join(d, n + ".bin") for n in ("q", "k", "v"))
    V.save_f16(qq, qp)
    V.save_f16(kk, kp)
    V.save_f16(vv, vp)
    # span of exactly what the kernel sees (fp16-rounded q,k)
    q16 = qq[0].astype(np.float16).astype(np.float32)
    k16 = kk[0].astype(np.float16).astype(np.float32)
    per_head = [spans(q16[h], k16[h]) for h in hs]
    spf_max = float(max(x[1].max() for x in per_head))
    spf_med = float(np.median(np.concatenate([x[1] for x in per_head])))
    mx_sel = float(max(x[0] for x in per_head))
    O, L = V.reference(qq, kk, vv, SCALE)
    np.ascontiguousarray(O, np.float32).tofile(os.path.join(d, "reference_out.bin"))
    np.ascontiguousarray(L, np.float32).tofile(os.path.join(d, "reference_lse.bin"))
    print("\n=== kernel on real layer %d, heads %s, window 0 ===" % (a.layer, hs))
    print("  input span (full, per row, fp16-rounded): max=%.1f  median=%.1f  max|logit|=%.1f"
          % (spf_max, spf_med, mx_sel))
    res = {"case": "layer%d_w0_h%d" % (a.layer, a.heads),
           "span_full_max": spf_max, "span_full_median": spf_med,
           "max_abs_logit": mx_sel, "variants": {}}
    for tag, exe in V.VARIANTS:
        op, lp = os.path.join(d, tag + "_out.bin"), os.path.join(d, tag + "_lse.bin")
        for p in (op, lp):
            if os.path.exists(p):
                os.unlink(p)
        pr = subprocess.run([exe, qp, kp, vp, "1", str(SEQLEN), str(len(hs)),
                             repr(float(SCALE)), op, lp],
                            capture_output=True, text=True, env=env, timeout=600)
        if pr.returncode != 0:
            res["variants"][tag] = {"pass": False, "error": "rc=%d" % pr.returncode}
            continue
        o = V.load_f32(op, (1, SEQLEN, len(hs), 64))
        l = V.load_f32(lp, (1, len(hs), SEQLEN))
        m = V.metrics(o, l, O, L, V.TOL)
        res["variants"][tag] = m
        print("  %-2s O=%.3e relL2=%.3e row=%.3e LSE=%.3e  %s"
              % (tag, m["o_max_abs"], m["o_rel_l2"], m["o_row_max"], m["lse_max_abs"],
                 "PASS" if m["pass"] else "FAIL"))

    out = os.path.join(a.outdir, "replay.json")
    with open(out, "w") as f:
        json.dump({"model": MODEL, "text_tokens": len(ids), "windows": WINDOWS,
                   "shape": [1, SEQLEN, a.heads, 64], "scale": SCALE,
                   "rows": rows, "kernel_run": res}, f, indent=2)
    print("\nwritten:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
