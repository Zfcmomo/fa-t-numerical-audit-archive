"""Which step of the mixed path causes D's error?  Model discrimination, no GPU.

The validation matrix showed D (mixed Tensor/SIMT S) is 4-12x worse than C (all-SIMT) in O
and 180-1900x worse in LSE, and the sweep showed the error grows ~span^1.5 and crosses the
1e-2 budget at a per-row logit span of ~29.  This script asks the next question: **which
arithmetic step is responsible?**

Method: rebuild the two paths as explicit fp32 simulation chains (same inputs, same log2
space as the kernel) and see which candidate mechanism reproduces the *measured* D error:

    M0  C-like chain, everything fp32                    (control: must reproduce C)
    M1  + S rounded to TF32 before the affine            (TF32 on the logits)
    M2  + the row max/offset rounded to TF32             (TF32 on a per-row constant -> common
                                                          shift: hurts LSE, not O)
    M3  + P rounded to FP16 for the PV product           (FA2 always does this)
    M4  M1+M2+M3 together

Nothing here is a kernel run; it is a falsification test against numbers already measured
(amp x1/x2/x4, seed 0, S=1024, d=64, scale=1/8).  If no model reproduces D, that is a
result too: it means the mechanism is something else and a diagnostic build is needed.

Usage: python attribute_mixed.py
"""
import hashlib

import numpy as np

import validate as V          # reference() and the metric definition

B, S, H, D, SCALE = 1, 1024, 4, 64, 0.125
LOG2E = np.float32(np.log2(np.e))

# measured on the A100 (sweep/sweep.json, amp x1/x2/x4, seed 0) -- D and C
MEASURED = {1.0: {"C": (5.22e-05, 1.21e-06), "D": (2.41e-03, 1.50e-03)},
            2.0: {"C": (9.99e-04, 8.56e-06), "D": (1.52e-02, 2.10e-02)},
            4.0: {"C": (1.44e-03, 3.17e-05), "D": (5.25e-02, 8.40e-02)}}

# sha256 of the sweep inputs, so a numpy-version drift is caught instead of silently
# comparing against the wrong tensors
EXPECT = {1.0: ("a6d7a2c628af9a7b9208be5d6f185972a79da07f72eb6b712678b897409bb2eb",
                "1a9c2e89a98c8e3d96bd57ccc890cc2557de1c26e370a82c169f37b0362b0e5c",
                "4a67a5cfe8f0903b5a531ab2678f4e4a8a001b69258c8208500318687ec3d53b"),
          2.0: ("f42e82228b89147d9f84e7f6a993d16d34361803f7a33296e1f08e8955882414", None, None),
          4.0: ("6b7422839c041724bbc7fa5b5e07a38af6acb88d6616dac3b6d0100d87334b29", None, None)}


def gen(amp, seed=0):
    rng = np.random.default_rng(7000 + seed)
    base = rng.standard_normal((B, S, H, D)).astype(np.float32)
    q = (base * amp).astype(np.float16)
    k = (rng.standard_normal((B, S, H, D)).astype(np.float32) * amp).astype(np.float16)
    v = rng.standard_normal((B, S, H, D)).astype(np.float16)
    return q, k, v


def to_tf32(x):
    """Round fp32 to TF32 (10 explicit mantissa bits), round-half-to-even."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(13)) & np.uint64(1)
    r = u + np.uint64(0x0FFF) + lsb
    r = (r & np.uint64(0xFFFFE000)).astype(np.uint32)
    return r.view(np.float32)


def chain(q, k, v, tf32_s=False, tf32_offset=False, tf32_scale=False,
          fp16_p=False, sum_from_fp16=False):
    """Explicit fp32 simulation of the kernel's S path, in log2 space."""
    q32, k32 = q.astype(np.float32), k.astype(np.float32)
    v32 = v.astype(np.float32)
    s2 = np.float32(SCALE) * LOG2E
    if tf32_scale:
        s2 = to_tf32(np.array([s2], dtype=np.float32))[0]
    O = np.empty((B, S, H, D), dtype=np.float32)
    L = np.empty((B, H, S), dtype=np.float32)
    for hh in range(H):
        S32 = np.matmul(q32[:, :, hh, :], k32[:, :, hh, :].transpose(0, 2, 1))   # (b,s,s)
        s_used = to_tf32(S32) if tf32_s else S32
        arg = s_used * s2                                        # fp32
        m2 = arg.max(axis=-1)                                    # (b,s)
        m_used = to_tf32(m2) if tf32_offset else m2
        x = arg - m_used[..., None]
        p = np.exp2(x).astype(np.float32)
        p_used = p.astype(np.float16).astype(np.float32) if fp16_p else p
        l = p_used.sum(axis=-1) if sum_from_fp16 else p.sum(axis=-1)
        O[:, :, hh, :] = (np.matmul(p_used, v32[:, :, hh, :]) / l[..., None])
        L[:, hh, :] = (m_used + np.log2(l)) / np.float32(np.log2(np.e))
    return O.astype(np.float16).astype(np.float32), L


def err(o, l, O, L):
    return float(np.abs(o.astype(np.float64) - O).max()), float(np.abs(l.astype(np.float64) - L).max())


def main():
    models = [("M0 fp32 only (=C model)", dict()),
              ("M1 TF32 on S", dict(tf32_s=True)),
              ("M2 TF32 on offset", dict(tf32_offset=True)),
              ("M2s TF32 on scale only", dict(tf32_scale=True)),
              ("M3 FP16 P (sum from p32)", dict(fp16_p=True)),
              ("M3b FP16 P (sum from p16)", dict(fp16_p=True, sum_from_fp16=True)),
              ("M5 TF32 S + scale", dict(tf32_s=True, tf32_scale=True)),
              ("M6 M5 + FP16 P", dict(tf32_s=True, tf32_scale=True, fp16_p=True)),
              ("M4 M1+M2+M3", dict(tf32_s=True, tf32_offset=True, fp16_p=True))]

    for amp in (1.0, 2.0, 4.0):
        q, k, v = gen(amp)
        got = (hashlib.sha256(q.tobytes()).hexdigest(),)
        exp = EXPECT[amp][0]
        flag = "OK" if got[0] == exp else "MISMATCH(%s vs %s)" % (got[0][:12], exp[:12])
        O, L = V.reference(q, k, v, SCALE)
        print("\n=== amp %.1f  input sha %s ===" % (amp, flag))
        print("  %-28s %10s %10s" % ("chain", "O max abs", "LSE max abs"))
        mc, ml = MEASURED[amp]["C"]
        md, mdl = MEASURED[amp]["D"]
        print("  %-28s %10.2e %10.2e   <-- measured C" % ("measured C (all SIMT)", mc, ml))
        print("  %-28s %10.2e %10.2e   <-- measured D (mixed)" % ("measured D (mixed)", md, mdl))
        for name, kw in models:
            o, l = chain(q, k, v, **kw)
            eo, el = err(o, l, O, L)
            print("  %-28s %10.2e %10.2e" % (name, eo, el))


if __name__ == "__main__":
    main()
