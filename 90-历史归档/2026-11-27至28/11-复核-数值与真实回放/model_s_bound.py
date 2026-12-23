"""Upper bound for the S-residual question, plus the candidates already measured.

The measured C0s round showed the remaining error is the S operand truncation
(`c*ds`).  Before building any compensation, this asks the killing question: if S
were *exact*, would the kernel be inside 1e-2 at all?  If not, no amount of S
compensation can save this line and the work stops here.

Modes (all share the validated model structure: mixed columns, reverse KV blocks,
FP32 max/offset, FP16 P, online rescale):

  rz       truncating S, full-precision scale           == D
  rzc0s    truncating S, one single truncated scale      == Dc0s (measured)
  rnc0s    RN-even on S, one single truncated scale      == Dc0srn (measured)
  exact0s  S exact (upper bound of any S compensation), truncated scale
  exact    S exact AND full-precision scale (ideal affine)
"""
from pathlib import Path
import argparse
import json

import numpy as np

TOL = 1e-2


def tf32(x, mode):
    x = np.ascontiguousarray(x, np.float32)
    u = x.view(np.uint32).copy()
    if mode == "rn":
        u = u + np.uint32(0xFFF) + ((u >> 13) & 1)
    u = u & np.uint32(0xFFFFE000)
    return u.view(np.float32)


def pick(mode):
    """(offset scale, SIMT-multiply scale, does the MMA see a truncated S?)"""
    if mode.startswith("exact"):
        return (ct_global, ct_global, False) if mode.endswith("0s") else (c_global, c_global, False)
    if mode.endswith("c0s"):
        return ct_global, ct_global, True
    if mode.endswith("c0"):
        return ct_global, c_global, True
    return c_global, c_global, True


def model(q, k, v, mode):
    b, s, h, d = q.shape
    out = np.empty(q.shape, np.float32)
    lse = np.empty((b, h, s), np.float32)
    c = c_global
    ct = ct_global
    off_c, mul_c, trunc = pick(mode)
    ac = ct if mode.endswith("0s") else c
    for hh in range(h):
        raw = q[:, :, hh, :].astype(np.float32) @ k[:, :, hh, :].astype(np.float32).transpose(0, 2, 1)
        m = np.full((b, s), -np.inf, np.float32)
        l = np.zeros((b, s), np.float32)
        o = np.zeros((b, s, d), np.float32)
        for step, start in enumerate(range(s - 128, -1, -128)):
            score = raw[:, :, start:start + 128]
            mn = np.maximum(m, score.max(-1))
            alpha = np.exp2((m - mn) * ac).astype(np.float32)
            o *= alpha[..., None]
            l *= alpha
            offset = (mn * off_c).astype(np.float32)
            affine = (score.astype(np.float64) * float(mul_c) - offset[..., None]).astype(np.float32)
            if trunc:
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
         "replay_matrix/L1W0G0", "replay_matrix/L2W0G2", "replay_matrix/L5W0G0"]
MODES = ["rz", "rzc0s", "rnc0s", "exact0s", "exact"]

c_global = np.float32(0.125 * np.log2(np.e))
ct_global = tf32(np.array([c_global]), "rz")[0]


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
        line = "%-22s D %.6f/%.6f  " % (name, row["actual_D"][0], row["actual_D"][1])
        for mode in MODES:
            o, l = model(q, k, v, mode)
            om, lm = float(np.abs(o - O).max()), float(np.abs(l - L).max())
            ok = om <= TOL and lm <= TOL
            row[mode] = {"error_vs_ref": [om, lm], "pass": bool(ok),
                         "vs_actual_D": [float(np.abs(o - ao).max()), float(np.abs(l - al).max())]}
            line += "%s %.6f/%.6f%s  " % (mode, om, lm, "" if ok else "!")
        result[name] = row
        print(line, flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("\n! = LSE or O above %.0e. Counts:" % TOL)
    for mode in MODES:
        print("  %-8s %d/%d pass" % (mode, sum(r[mode]["pass"] for r in result.values()),
                                     len(result)))


if __name__ == "__main__":
    main()
