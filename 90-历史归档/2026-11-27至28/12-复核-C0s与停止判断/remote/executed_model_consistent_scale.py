"""Predict the consistent-scale candidates before building them.

`model_mixed_corrected.py` was validated twice on this host - its `rz` column
reproduces D and its `rn` column reproduces Drn to the last printed digit.  Here
the identical model gains:

  rzc0    offset `m*c` uses the TF32-truncated `c`; the SIMT columns keep full c
          (a stepping stone; not buildable without two offsets)
  rzc0s   the whole S-scaling stage uses the truncated `c` - fragment, offset,
          online rescale and SIMT multiply - so every column sees one single
          scale.  This is what a one-constant kernel change actually delivers.
  rnc0s   same, plus explicit round-to-nearest-even on the S operands.

Output: predicted O/LSE max abs error per sample, so a measured kernel run is
compared with a written-down number.
"""
from pathlib import Path
import argparse
import json

import numpy as np


def tf32(x, mode):
    x = np.ascontiguousarray(x, np.float32)
    u = x.view(np.uint32).copy()
    if mode == "rn":
        u = u + np.uint32(0xFFF) + ((u >> 13) & 1)
    u = u & np.uint32(0xFFFFE000)
    return u.view(np.float32)


def model(q, k, v, mode):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float32)
    lse = np.empty((b, h, s), np.float32)
    c = np.float32(0.125 * np.log2(np.e))
    ct = tf32(np.array([c]), "rz")[0]
    for hh in range(h):
        raw = q[:, :, hh, :].astype(np.float32) @ k[:, :, hh, :].astype(np.float32).transpose(0, 2, 1)
        m = np.full((b, s), -np.inf, np.float32)
        l = np.zeros((b, s), np.float32)
        o = np.zeros((b, s, d), np.float32)
        for step, start in enumerate(range(s - 128, -1, -128)):
            score = raw[:, :, start:start + 128]
            mn = np.maximum(m, score.max(-1))
            # `c0s` truncates the one scalar the kernel hands to both the online
            # rescale and the affine, so the model must do the same or it predicts
            # a kernel that does not exist.
            ac = ct if mode.endswith("c0s") else c
            alpha = np.exp2((m - mn) * ac).astype(np.float32)
            o *= alpha[..., None]
            l *= alpha
            if mode.endswith("c0s"):
                off_c, mul_c = ct, ct
            elif mode.endswith("c0"):
                off_c, mul_c = ct, c
            else:
                off_c, mul_c = c, c
            offset = (mn * off_c).astype(np.float32)
            affine = (score.astype(np.float64) * float(mul_c) - offset[..., None]).astype(np.float32)
            n = 96 if step == 0 else 32
            smode = "rn" if mode.startswith("rn") else "rz"
            affine[:, :, :n] = (tf32(score[:, :, :n], smode).astype(np.float64)
                                * float(ct) - offset[..., None]).astype(np.float32)
            p = np.exp2(affine).astype(np.float32)
            l += p.sum(-1, dtype=np.float32)
            o += p.astype(np.float16).astype(np.float32) @ v[:, start:start + 128, hh, :].astype(np.float32)
            m = mn
        out[:, :, hh, :] = o / l[..., None]
        lse[:, hh, :] = (m * c + np.log2(l)).astype(np.float32) / np.float32(np.log2(np.e))
    return out.astype(np.float16).astype(np.float32), lse


def ref(q, k, v):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float64)
    lse = np.empty((b, h, s), np.float64)
    for hh in range(h):
        z = q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1) * 0.125
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        l = e.sum(-1)
        out[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / l[..., None]
        lse[:, hh, :] = m + np.log(l)
    return out, lse


CASES = ["sweep/amp01.0_s0", "sweep/amp02.0_s0", "sweep/amp04.0_s0",
         "replay_matrix/L1W0G0", "replay_matrix/L2W0G2"]
MODES = ["rz", "rzc0", "rzc0s", "rnc0s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = Path(args.base)
    result = {}
    for name in CASES:
        folder = base / name
        q, k, v = [np.fromfile(folder / (n + ".bin"), "<f2").reshape(1, 1024, 4, 64) for n in "qkv"]
        O, L = ref(q, k, v)
        ao = np.fromfile(folder / "D_out.bin", "<f4").reshape(O.shape)
        al = np.fromfile(folder / "D_lse.bin", "<f4").reshape(L.shape)
        row = {"actual_D": [float(np.abs(ao - O).max()), float(np.abs(al - L).max())]}
        for mode in MODES:
            o, l = model(q, k, v, mode)
            row[mode] = {"error_vs_ref": [float(np.abs(o - O).max()), float(np.abs(l - L).max())],
                         "vs_actual_D": [float(np.abs(o - ao).max()), float(np.abs(l - al).max())]}
        result[name] = row
        r = row
        print("%-22s D %.6f/%.6f  rz %.6f/%.6f  rzc0 %.6f/%.6f  rzc0s %.6f/%.6f  rnc0s %.6f/%.6f"
              % (name, r["actual_D"][0], r["actual_D"][1],
                 r["rz"]["error_vs_ref"][0], r["rz"]["error_vs_ref"][1],
                 r["rzc0"]["error_vs_ref"][0], r["rzc0"]["error_vs_ref"][1],
                 r["rzc0s"]["error_vs_ref"][0], r["rzc0s"]["error_vs_ref"][1],
                 r["rnc0s"]["error_vs_ref"][0], r["rnc0s"]["error_vs_ref"][1]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
