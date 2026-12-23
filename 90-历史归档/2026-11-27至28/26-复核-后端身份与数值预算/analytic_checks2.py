#!/usr/bin/env python3
"""Corrected analytic checks for the TF32-affine score path (supersedes
22-假设验证/analytic_checks.py test 4, whose 1000/999/990/900/500 points are all
exactly representable on the TF32 grid, so no quantization could fire).

Modelled paths, per row with raw-score max m:
  simt    e = c*s            - c*m            (no quantization, exact constants)
  cons    e = c_hat*s        - c_hat*m        (only the a_hat-vs-a semantics)
  consq   e = c_hat*RZ(s)    - c_hat*m        (semantics + raw-score quantization)
  D       e = c_hat*RZ(s)    - c*m            (adds slope/offset constant mismatch)
  Dc1     e = c_hat*RZ(s) + c_hat*RZ(s-RZ(s)) - c_hat*m
  S2      e = c_hat*RZ(lam*(s-m)), lam = c/c_hat   (shift + slope repair, no residual)
  lse = m*a + log(sum 2**e);  a = 0.125, c = a*log2e, c_hat = RZ_tf32(c)

Exit 0 = all checks passed, 1 = at least one failed.
"""
import json
import sys

import numpy as np

np.seterr(all="ignore")
A = 0.125
C = float(np.float32(np.float32(A) * np.float32(1.4426950408889634)))
MASK = np.uint32(0xFFFFE000)


def rz(x):
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    return (x.view(np.uint32) & MASK).view(np.float32)


C_HAT = float(rz(np.array([C], np.float32))[0])
A_HAT = C_HAT * float(np.log(2.0))
LAM = C / C_HAT
FAILS, REC = [], []


def check(name, cond, detail):
    REC.append({"case": name, "pass": bool(cond), "detail": detail})
    if not cond:
        FAILS.append(name)
    print("%-30s %s  %s" % (name, "PASS" if cond else "FAIL", detail))


def e_of(mode, s, m, N=None):
    # Exponents are formed in float64.  The tensor core multiplies exact 11-bit
    # operands and rounds the accumulation once, so the idealised exponent is
    # exact in float64; the single fp32 accumulation rounding is budgeted
    # separately (measured baseline C = 3.8e-5).
    s = np.asarray(s, dtype=np.float32)
    r = rz(s).astype(np.float64)
    if mode == "simt":
        return s.astype(np.float64) * C - float(m) * C
    if mode == "cons":
        return s.astype(np.float64) * C_HAT - float(m) * C_HAT
    if mode == "consq":
        return C_HAT * r - float(m) * C_HAT
    if mode == "D":
        return C_HAT * r - float(m) * C
    if mode == "Dc1":
        return C_HAT * r + C_HAT * rz(s - rz(s)).astype(np.float64) - float(m) * C_HAT
    if mode == "S2":
        return C_HAT * rz(float(LAM) * (s - np.float32(m))).astype(np.float64)
    raise ValueError(mode)


def dlse(mode, s, m):
    s = np.asarray(s, dtype=np.float64)
    e = np.asarray(e_of(mode, s, m), dtype=np.float64)
    lse = float(m) * A + float(np.log(np.exp2(e).sum()))
    z = s * A
    mx = z.max()
    return lse - float(mx + np.log(np.exp(z - mx).sum()))


# NEG-0: the old test could not have measured quantization
old = [500.0, 900.0, 990.0, 999.0, 1000.0]
d = [float(rz(np.array([v], np.float32))[0]) - v for v in old]
check("NEG-0 old points are on grid", all(x == 0.0 for x in d), "RZ(s)-s = %s" % d)

# NEG-1: constant row on the grid, consistent path -> exactly zero
s = np.full(1024, 1000.0, np.float32)
check("NEG-1 on-grid constant", dlse("cons", s, 1000.0) == 0.0,
      "Delta LSE = %r" % dlse("cons", s, 1000.0))

# POS-1: 0.1 below the grid -> a_hat * delta_s (reviewer's control)
s = np.full(1024, 1000.1, np.float32)
m = float(s[0])
ds = float(rz(s)[0]) - m
err = dlse("consq", s, m)
check("POS-1 off-grid constant", abs(err - A_HAT * ds) < 1e-9 and ds != 0,
      "delta_s=%.10f  Delta=%.10f  a_hat*delta=%.10f" % (ds, err, A_HAT * ds))

# POS-2: half-ULP is the RZ worst case
s = np.full(1024, 1000.25, np.float32)
m = float(s[0])
ds = float(rz(s)[0]) - m
err = dlse("consq", s, m)
check("POS-2 half-ULP constant", abs(err - A_HAT * ds) < 1e-9 and abs(abs(ds) - 0.25) < 1e-6,
      "delta_s=%.6f  Delta=%.10f" % (ds, err))

# POS-3: the grid's ulp doubles at 1024, so the same offset gives a different delta
for v in (1023.75, 1024.25):
    s = np.full(1024, v, np.float32)
    m = float(s[0])
    ds = float(rz(s)[0]) - m
    check("POS-3 boundary %g" % v, abs(dlse("consq", s, m) - A_HAT * ds) < 1e-9 and ds != 0,
          "delta_s=%.6f  Delta=%.8f" % (ds, dlse("consq", s, m)))

# POS-4: RZ is symmetric about zero, so a negative row errs the other way
s = np.full(1024, -1000.1, np.float32)
m = float(s[0])
ds = float(rz(s)[0]) - m
err = dlse("consq", s, m)
check("POS-4 negative constant", abs(err - A_HAT * ds) < 1e-9 and ds > 0,
      "delta_s=+%.6f  Delta=+%.8f" % (ds, err))

# POS-5: with exact scores the error is NOT monotone in the span
ms = 1000.0
gaps, errs = [0.0, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320], []
for g in gaps:
    errs.append(dlse("cons", np.array([ms, ms - g], np.float32), ms))
dec = any(b < a - 1e-15 for a, b in zip(errs, errs[1:]))
check("POS-5 not monotone in span", dec and max(errs) <= (1 - A_HAT / A) * np.log(1024) + 1e-12,
      "errs=%s  bound=%.3e" % (["%.2e" % x for x in errs], (1 - A_HAT / A) * np.log(1024)))

# POS-6: the quantized MAX is the dominant term (the offset stays exact)
base = [900.0, 800.0, 700.0]
on = np.array([1000.0] + base, np.float32)
off = np.array([1000.1] + base, np.float32)
d_on = dlse("consq", on, 1000.0)
d_off = dlse("consq", off, float(off[0]))
check("POS-6 max quantization dominates",
      abs(d_off - d_on - A_HAT * (float(rz(off)[0]) - float(off[0]))) < 1e-4,
      "on-grid max: %.3e  off-grid max: %.3e  diff=%.4e (a_hat*delta=%.4e)"
      % (d_on, d_off, d_off - d_on, A_HAT * (float(rz(off)[0]) - float(off[0]))))

# POS-7: D has an O(m*(c-c_hat)) floor even with exact scores
s = np.full(1024, 1000.0, np.float32)
err = dlse("D", s, 1000.0)
check("POS-7 D slope/offset mismatch", abs(err - np.log(2.0) * (C_HAT - C) * 1000.0) < 1e-9,
      "Delta=%.10f  ln2*(c_hat-c)*m=%.10f" % (err, np.log(2.0) * (C_HAT - C) * 1000.0))

# POS-8: on a flat row, Dc1's residual == the first-order scale term
rs = np.random.RandomState(7)
s = (1000.0 - rs.rand(4096) * 100.0).astype(np.float32)
m = float(s.max())
e_q = dlse("Dc1", s, m)
p = np.exp((s.astype(np.float64) - m) * A)
p /= p.sum()
ep = float((p * (s.astype(np.float64) - m)).sum())
pred = (A_HAT - A) * ep
check("POS-8 Dc1 residual is the scale term", abs(e_q - pred) < 0.05 * abs(pred) and abs(pred) > 1e-4,
      "Dc1=%.4e  (a_hat-a)*E_p[s-m]=%.4e  rel=%.3f"
      % (e_q, pred, abs(e_q - pred) / abs(pred)))

# ABS-1: shift + lambda restores the slope without a residual MMA
e_s2 = dlse("S2", s, m)
e_q2 = dlse("consq", s, m)
check("ABS-1 shift+lambda removes the floor", abs(e_s2) < 0.05 * abs(e_q2),
      "S2=%.4e  vs plain quantization=%.4e  reduction=%.1fx"
      % (e_s2, e_q2, abs(e_q2) / max(abs(e_s2), 1e-30)))

out = {"constants": {"a": A, "c": C, "c_hat": C_HAT, "a_hat": A_HAT, "lam": LAM},
       "cases": REC, "n_fail": len(FAILS), "fails": FAILS}
with open("analytic_checks2.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print("\n%d/%d passed" % (len(REC) - len(FAILS), len(REC)))
sys.exit(0 if not FAILS else 1)
