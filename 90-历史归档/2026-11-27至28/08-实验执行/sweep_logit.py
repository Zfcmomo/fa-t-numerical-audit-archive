"""Calibrate O/LSE error against the logit amplitude (2026-11-27).

The validation matrix found that C (all-SIMT S) stays far inside the 1e-2 budget while D
(mixed Tensor/SIMT S) is 4-12x worse in O and 180-1900x worse in LSE, and that D only
fails at |logit|~50.  This sweep answers the question that decides whether that matters:
**where is the boundary?**  Scale q and k by `amp`, so the logits scale by `amp^2`; record
the actual row logit span (the quantity that drives the TF32/P error) and the measured
error of every variant.

Reuses validate.py (VARIANTS, TOL, reference, metrics) so the reference and the tolerances
are literally the same code/values as the pre-registered run.

Usage:  source ~/miniconda3/etc/profile.d/conda.sh && conda activate infini && \
        python sweep_logit.py [--outdir sweep]
"""
import argparse
import json
import os
import subprocess

import numpy as np

import validate as V

AMPS = [0.5, 1.0, 2.0, 4.0, 8.0]      # logits x {0.25, 1, 4, 16, 64}
SEEDS = [0, 1]
B, S, H, D, SCALE = 1, 1024, 4, 64, 0.125


def logit_stats(q, k, scale):
    """max |logit| and max per-row span, over all heads (float64)."""
    q64, k64 = q.astype(np.float64), k.astype(np.float64)
    mx, span = 0.0, 0.0
    for hh in range(q.shape[2]):
        sh = np.matmul(q64[0, :, hh, :], k64[0, :, hh, :].T) * scale
        mx = max(mx, float(np.abs(sh).max()))
        span = max(span, float((sh.max(axis=-1) - sh.min(axis=-1)).max()))
    return mx, span


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(V.HERE, "sweep"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    env = {kk: vv for kk, vv in os.environ.items()
           if kk not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}

    rows = []
    for amp in AMPS:
        for seed in SEEDS:
            rng = np.random.default_rng(7000 + seed)
            base = rng.standard_normal((B, S, H, D)).astype(np.float32)
            q = (base * amp).astype(np.float16)
            k = (rng.standard_normal((B, S, H, D)).astype(np.float32) * amp).astype(np.float16)
            v = rng.standard_normal((B, S, H, D)).astype(np.float16)
            name = "amp%04.1f_s%d" % (amp, seed)
            d = os.path.join(a.outdir, name)
            os.makedirs(d, exist_ok=True)
            qp, kp, vp = (os.path.join(d, n + ".bin") for n in ("q", "k", "v"))
            V.save_f16(q, qp)
            V.save_f16(k, kp)
            V.save_f16(v, vp)
            mx, span = logit_stats(q, k, SCALE)
            O, L = V.reference(q, k, v, SCALE)
            np.ascontiguousarray(O, np.float32).tofile(os.path.join(d, "reference_out.bin"))
            np.ascontiguousarray(L, np.float32).tofile(os.path.join(d, "reference_lse.bin"))
            row = {"amp": amp, "seed": seed, "logit_abs_max": mx, "row_span_max": span,
                   "variants": {}}
            for tag, exe in V.VARIANTS:
                op, lp = os.path.join(d, tag + "_out.bin"), os.path.join(d, tag + "_lse.bin")
                for p in (op, lp):
                    if os.path.exists(p):
                        os.unlink(p)
                pr = subprocess.run([exe, qp, kp, vp, str(B), str(S), str(H),
                                     repr(float(SCALE)), op, lp],
                                    capture_output=True, text=True, env=env, timeout=600)
                if pr.returncode != 0:
                    row["variants"][tag] = {"pass": False, "error": "rc=%d" % pr.returncode}
                    continue
                o = V.load_f32(op, (B, S, H, D))
                l = V.load_f32(lp, (B, H, S))
                row["variants"][tag] = V.metrics(o, l, O, L, V.TOL)
            rows.append(row)
            print("%-12s span=%7.2f max|logit|=%7.2f  C:O=%.2e LSE=%.2e  D:O=%.2e LSE=%.2e"
                  % (name, span, mx, row["variants"]["C"].get("o_max_abs", -1),
                     row["variants"]["C"].get("lse_max_abs", -1),
                     row["variants"]["D"].get("o_max_abs", -1),
                     row["variants"]["D"].get("lse_max_abs", -1)))

    out = os.path.join(a.outdir, "sweep.json")
    with open(out, "w") as f:
        json.dump({"amps": AMPS, "seeds": SEEDS, "shape": [B, S, H, D], "scale": SCALE,
                   "tolerances": V.TOL, "rows": rows}, f, indent=2)
    print("\nwritten:", out)

    # log-log slope of D's error vs the row logit span (the driver of the TF32/P error)
    print("\n=== summary (mean over seeds) ===")
    print("%5s %10s %10s %10s %10s %10s %10s" %
          ("amp", "span", "C_O", "C_LSE", "D_O", "D_LSE", "B_LSE"))
    pts = []
    for amp in AMPS:
        sel = [r for r in rows if r["amp"] == amp]
        span = np.mean([r["row_span_max"] for r in sel])
        def m(tag, key):
            return float(np.mean([r["variants"][tag].get(key, float("nan")) for r in sel]))
        print("%5.1f %10.2f %10.2e %10.2e %10.2e %10.2e %10.2e" %
              (amp, span, m("C", "o_max_abs"), m("C", "lse_max_abs"),
               m("D", "o_max_abs"), m("D", "lse_max_abs"), m("B", "lse_max_abs")))
        pts.append((span, m("D", "o_max_abs"), m("D", "lse_max_abs")))
    xs = np.log([p[0] for p in pts])
    for i, lab in ((1, "D O"), (2, "D LSE")):
        ys = np.log([p[i] for p in pts])
        slope = np.polyfit(xs, ys, 1)[0]
        print("  log-log slope of %-6s vs span: %.2f" % (lab, slope))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
