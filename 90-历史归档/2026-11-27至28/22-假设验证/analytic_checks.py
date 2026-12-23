"""Four analytic checks for the LSE error decomposition. Pure algebra, no kernel.

Units (the trap): scores s are RAW dot products; the natural logit is a*s with a=1/8;
c = a*log2(e); ct = RZ_tf32(c); a' = ct*ln2 (= the natural-units scale the truncated
path actually applies); recovery in natural units multiplies the log2-domain LSE by ln2.

Decomposition (kernel convention: exponent at ct, recovery term m*c):
    LSE_impl - LSE_true ~= (a' - a) * (E_p[s] - m)      [scale term, zero at the max]
                        + a' * E_p[RZ(s) - s]           [quantization term]
                        + (fp32 exp/sum)                [small, isolated by fullscale]
With recovery at m*ct instead of m*c, an extra (a' - a) * m appears.
"""
import numpy as np

a = 0.125
c = np.float32(a * np.log2(np.e))
ct = np.frombuffer((np.array([c], np.float32).view(np.uint32) & np.uint32(0xFFFFE000)),
                   dtype=np.float32)[0]
a_prime = float(ct) * np.log(2.0)
LN2, LOG2E = np.log(2.0), np.log2(np.e)
N = 1024
print("a=%.6f  a'=ct*ln2=%.10f  (a'-a)=%.6e  |  c=%.10f ct=%.10f  gamma=%.12f"
      % (a, a_prime, a_prime - a, float(c), float(ct), float(c) / float(ct)))


def rz(x):
    return np.frombuffer((np.ascontiguousarray(x, np.float32).view(np.uint32)
                          & np.uint32(0xFFFFE000)), dtype=np.float32)


def lse_true(s):
    z = a * s.astype(np.float64)
    m = z.max()
    return float(m + np.log(np.exp(z - m).sum()))


def lse_impl(s, quantize, scale_for_exponent, recover_with):
    """Exact arithmetic; only the listed approximations are applied."""
    sq = rz(s) if quantize else s.astype(np.float32)
    m = s.astype(np.float32).max()                      # max is on the fp32 score
    x = (scale_for_exponent * (sq - m)).astype(np.float64)
    l = np.exp2(x).sum()
    return float((m * recover_with + np.log2(l)) / LOG2E)


print("\n[1] zero logits (s=0): true LSE = ln N = %.10f" % np.log(N))
s0 = np.zeros(N, np.float32)
for tag, q_, se, rw in (("exact0s (exp ct, rec ct)", False, ct, ct),
                        ("exact0s (exp ct, rec c)", False, ct, c),
                        ("fullscale (exp c, rec c)", False, c, c)):
    print("    %-26s %.10f  err %.3e" % (tag, lse_impl(s0, q_, se, rw),
                                        lse_impl(s0, q_, se, rw) - np.log(N)))
print("    %-26s %.10f  err %.6e   <-- the gamma-scaled candidate"
      % ("temperature-scaled", float(c) / float(ct) * np.log(N),
         float(c) / float(ct) * np.log(N) - np.log(N)))

print("\n[2] constant row (gap 0), offset q: isolates the recovery-scale term")
print("    %7s %12s %12s %12s %12s" % ("q", "true", "rec=ct", "rec=c", "pred (a'-a)q"))
for q in (0.0, 1.0, 100.0, 1000.0):
    s = np.full(N, q, np.float32)
    t = lse_true(s)
    r1 = lse_impl(s, False, ct, ct)
    r2 = lse_impl(s, False, ct, c)
    print("    %7.1f %12.6f %12.6f %12.6f %12.4e"
          % (q, t, r1 - t, r2 - t, (a_prime - a) * q))

print("\n[3] fixed max m=1000, gap D: isolates the scale*(E_p[s]-m) term")
print("    %7s %12s %12s %12s" % ("D", "true", "err (rec=c)", "pred"))
for D in (0.0, 1.0, 10.0, 100.0, 500.0):
    s = np.full(N, 1000.0, np.float32)
    s[: N // 2] = 1000.0 - D
    t = lse_true(s)
    e = lse_impl(s, False, ct, c) - t
    # E_p[s] under the true softmax, for the prediction
    z = a * s.astype(np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    pred = (a_prime - a) * float((p * s).sum() - s.max())
    print("    %7.1f %12.6f %12.6e %12.6e" % (D, t, e, pred))

print("\n[4] quantization only (exact scale c), spread row: isolates a'*E[eps]")
print("    %7s %12s %12s %12s" % ("D", "true", "quantized", "err"))
for D in (1.0, 10.0, 100.0, 500.0):
    s = np.full(N, 1000.0, np.float32)
    s[: N // 2] = 1000.0 - D
    t = lse_true(s)
    e = lse_impl(s, True, c, c) - t
    print("    %7.1f %12.6f %12.6f %12.6e" % (D, t, lse_impl(s, True, c, c), e))
