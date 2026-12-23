"""A100 vs B200：同一个模型、两套常数，看 exp 切分的窗口在哪打开。"""

from costmodel import Cost, HW, Tile, makespan, optimize

A100 = HW(name="A100", tc_flop=2048.0, sfu=16.0, fp32=128.0,
          issue=4.0, smem_bw=128.0, tmem_bw=64.0)
B200 = HW()
C = Cost()
BETA = 0.25


def row(hw, d):
    t = Tile(d=d, br=256, bc=128)
    s0, _ = makespan(hw, C, t, 1.0, 0.0, BETA)
    o = optimize(hw, C, t)
    tc_exp = (4.0 * t.br * t.bc * d / hw.tc_flop) / (t.br * t.bc / hw.sfu)
    return tc_exp, s0, o["ms"], o["f"], 100.0 * (s0 - o["ms"]) / s0


print(f"{'d':>4} | {'A100 TC/exp':>11} | {'S0':>8} {'S3':>8} {'gain':>7} {'f*':>5} "
      f"| {'B200 TC/exp':>11} | {'S0':>8} {'S3':>8} {'gain':>7} {'f*':>5}")
for d in (16, 32, 64, 128, 256):
    a = row(A100, d)
    b = row(B200, d)
    print(f"{d:>4} | {a[0]:>11.2f} | {a[1]:>8.0f} {a[2]:>8.0f} {a[4]:>6.1f}% {a[3]:>5.2f} "
          f"| {b[0]:>11.2f} | {b[1]:>8.0f} {b[2]:>8.0f} {b[4]:>6.1f}% {b[3]:>5.2f}")
