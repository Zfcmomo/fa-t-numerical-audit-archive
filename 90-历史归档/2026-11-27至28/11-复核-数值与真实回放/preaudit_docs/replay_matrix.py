"""Run the four variants over MANY real (layer, head-group) selections, not just one.

The single-selection replay (real_layer_replay.py) showed D failing on distilgpt2 layer 3
heads 0-3 with a per-row span of only 9.5 -- far below the ~29 boundary that the synthetic
sweep produced.  Before believing that, widen it: every layer x head-group x two windows.

For each selection it records the span / max|logit| statistics and the measured O and LSE
errors of A/B/C/D, so the report can say "x of N real selections pass the pre-registered
budget" instead of quoting one anecdote.

Run from fwd_invariant/ with the infini env:
    export HF_ENDPOINT=https://hf-mirror.com HF_HOME=~/flashattention-t-artifact/replay/hf
    python replay_matrix.py --outdir replay_matrix
"""
import argparse
import json
import os
import subprocess

import numpy as np

import validate as V
import real_layer_replay as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(V.HERE, "replay_matrix"))
    ap.add_argument("--headgroups", type=int, default=3, help="3 groups of 4 heads = all 12")
    ap.add_argument("--windows", default="0,2")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
    wsel = [int(x) for x in a.windows.split(",")]

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(R.MODEL)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL, torch_dtype=torch.float32).eval()
    ids = tok(open(R.TEXT, encoding="utf-8").read())["input_ids"]
    qkv = R.collect(model, ids)

    rows = []
    npass = {t: 0 for t, _ in V.VARIANTS}
    ntot = 0
    for wi in wsel:
        for li in range(len(model.transformer.h)):
            q, k, v = qkv[(li, wi)]
            for g in range(a.headgroups):
                hs = [g * 4 + i for i in range(4)]
                qq = np.transpose(q[hs], (1, 0, 2)).astype(np.float16)[None]
                kk = np.transpose(k[hs], (1, 0, 2)).astype(np.float16)[None]
                vv = np.transpose(v[hs], (1, 0, 2)).astype(np.float16)[None]
                tag_dir = os.path.join(a.outdir, "L%dW%dG%d" % (li, wi, g))
                os.makedirs(tag_dir, exist_ok=True)
                qp, kp, vp = (os.path.join(tag_dir, n + ".bin") for n in ("q", "k", "v"))
                V.save_f16(qq, qp)
                V.save_f16(kk, kp)
                V.save_f16(vv, vp)
                q16 = qq[0].astype(np.float16).astype(np.float32)
                k16 = kk[0].astype(np.float16).astype(np.float32)
                per = [R.spans(q16[h], k16[h]) for h in range(4)]
                sp_max = float(max(x[1].max() for x in per))
                sp_med = float(np.median(np.concatenate([x[1] for x in per])))
                m_abs = float(max(x[0] for x in per))
                O, L = V.reference(qq, kk, vv, R.SCALE)
                row = {"layer": li, "window": wi, "group": g,
                       "span_max": sp_max, "span_median": sp_med, "max_abs_logit": m_abs,
                       "variants": {}}
                for tag, exe in V.VARIANTS:
                    op, lp = os.path.join(tag_dir, tag + "_out.bin"), os.path.join(tag_dir, tag + "_lse.bin")
                    for p in (op, lp):
                        if os.path.exists(p):
                            os.unlink(p)
                    pr = subprocess.run([exe, qp, kp, vp, "1", str(R.SEQLEN), "4",
                                         repr(float(R.SCALE)), op, lp],
                                        capture_output=True, text=True, env=env, timeout=600)
                    if pr.returncode != 0:
                        row["variants"][tag] = {"pass": False, "error": "rc=%d" % pr.returncode}
                        continue
                    o = V.load_f32(op, (1, R.SEQLEN, 4, 64))
                    l = V.load_f32(lp, (1, 4, R.SEQLEN))
                    m = V.metrics(o, l, O, L, V.TOL)
                    row["variants"][tag] = m
                ntot += 1
                for t, _ in V.VARIANTS:
                    if row["variants"][t].get("pass"):
                        npass[t] += 1
                rows.append(row)
                print("L%d W%d G%d span(max/med)=%6.1f/%5.1f m=%5.1f | O: C=%.2e D=%.2e B=%.2e | LSE: C=%.2e D=%.2e"
                      % (li, wi, g, sp_max, sp_med, m_abs,
                         row["variants"]["C"].get("o_max_abs", -1),
                         row["variants"]["D"].get("o_max_abs", -1),
                         row["variants"]["B"].get("o_max_abs", -1),
                         row["variants"]["C"].get("lse_max_abs", -1),
                         row["variants"]["D"].get("lse_max_abs", -1)))

    print("\n=== pass rate over %d real selections (pre-registered budget) ===" % ntot)
    for t, _ in V.VARIANTS:
        print("  %-2s %d/%d" % (t, npass[t], ntot))
    for t in ("C", "D"):
        o = np.array([r["variants"][t].get("o_max_abs", np.nan) for r in rows])
        l = np.array([r["variants"][t].get("lse_max_abs", np.nan) for r in rows])
        print("  %-2s O  p50=%.2e p90=%.2e max=%.2e | LSE p50=%.2e p90=%.2e max=%.2e"
              % (t, np.nanpercentile(o, 50), np.nanpercentile(o, 90), np.nanmax(o),
                 np.nanpercentile(l, 50), np.nanpercentile(l, 90), np.nanmax(l)))
    sp = np.array([r["span_max"] for r in rows])
    mm = np.array([r["max_abs_logit"] for r in rows])
    de = np.array([r["variants"]["D"].get("lse_max_abs", np.nan) for r in rows])
    print("  correlation: D_LSE vs span_max = %.2f ; vs max|logit| = %.2f"
          % (np.corrcoef(sp, de)[0, 1], np.corrcoef(mm, de)[0, 1]))

    out = os.path.join(a.outdir, "matrix.json")
    with open(out, "w") as f:
        json.dump({"model": R.MODEL, "windows": wsel, "head_groups": a.headgroups,
                   "shape": [1, R.SEQLEN, 4, 64], "scale": R.SCALE,
                   "pass": npass, "total": ntot, "rows": rows}, f, indent=2)
    print("\nwritten:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
