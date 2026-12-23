"""Emit an SVG chart of O/LSE error vs row-logit span from the sweep numbers.

Numbers are the per-amplitude means over 2 seeds printed by sweep_logit.py (remote
fwd_invariant/sweep/sweep.json).  No plotting library needed; the SVG is written by hand
so it can live next to the markdown evidence and be opened anywhere.

Usage: python make_sweep_svg.py [out.svg]
"""
import math
import sys

SPAN = [2.48, 9.91, 39.62, 158.49, 633.98]
C_O = [5.04e-5, 1.71e-4, 1.01e-3, 1.66e-3, 1.46e-3]
C_L = [1.24e-6, 1.22e-6, 8.75e-6, 3.37e-5, 1.35e-4]
D_O = [5.45e-5, 1.76e-3, 1.62e-2, 4.94e-2, 1.94e-1]
D_L = [2.73e-5, 1.16e-3, 1.93e-2, 8.00e-2, 3.20e-1]
BUDGET = 1e-2
XMIN, XMAX = 1.6, 1000.0        # span
YMIN, YMAX = 1e-6, 1.0          # error
W, H = 760, 470
L, R, T, Bm = 78, 22, 26, 62

lx = lambda x: L + (math.log10(x) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN)) * (W - L - R)
ly = lambda y: T + (math.log10(YMAX) - math.log10(y)) / (math.log10(YMAX) - math.log10(YMIN)) * (H - T - Bm)

parts = []
add = parts.append
add('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
    'font-family="Segoe UI, Arial, sans-serif">' % (W, H, W, H))
add('<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H))
add('<text x="%d" y="18" font-size="14" font-weight="600" fill="#111">FA-T 逐行max 变体：O/LSE 误差 vs 每行 logit 跨度</text>'
    % L)
add('<text x="%d" y="%d" font-size="11" fill="#666">q,k × amp → logit × amp²；S=1024, d=64, B=1, H=4, scale=1/8；每点 2 个 seed 取均值</text>'
    % (L, H - 8))

# grid + ticks
for e in range(-6, 1):
    y = ly(10.0 ** e)
    add('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e8e8e8"/>' % (L, y, W - R, y))
    add('<text x="%d" y="%.1f" font-size="10" text-anchor="end" fill="#666">1e%d</text>' % (L - 6, y + 3, e))
for xv in (2, 5, 10, 20, 50, 100, 200, 500):
    x = lx(xv)
    add('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#f4f4f4"/>' % (x, T, x, H - Bm))
    add('<text x="%.1f" y="%d" font-size="10" text-anchor="middle" fill="#666">%g</text>' % (x, H - Bm + 14, xv))
add('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#bbb"/>' % (L, T, W - L - R, H - T - Bm))
add('<text x="%d" y="%d" font-size="11" text-anchor="middle" fill="#444">每行 logit 跨度 (max−min)</text>'
    % ((L + W - R) // 2, H - Bm + 36))
add('<text transform="translate(16,%d) rotate(-90)" font-size="11" text-anchor="middle" fill="#444">绝对误差</text>'
    % ((T + H - Bm) // 2))

# budget line
y = ly(BUDGET)
add('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#c00" stroke-dasharray="6 4" stroke-width="1.2"/>'
    % (L, y, W - R, y))
add('<text x="%d" y="%.1f" font-size="10" fill="#c00">预注册容差 1e−2</text>' % (W - R - 96, y - 5))


def series(xs, ys, color, dash, marker, label, width=1.8):
    pts = " ".join("%.1f,%.1f" % (lx(a), ly(b)) for a, b in zip(xs, ys))
    add('<polyline points="%s" fill="none" stroke="%s" stroke-width="%s"%s/>'
        % (pts, color, width, ' stroke-dasharray="%s"' % dash if dash else ""))
    for a, b in zip(xs, ys):
        x, y = lx(a), ly(b)
        if marker == "circle":
            add('<circle cx="%.1f" cy="%.1f" r="3.4" fill="%s"/>' % (x, y, color))
        else:
            add('<rect x="%.1f" y="%.1f" width="6.4" height="6.4" fill="%s"/>' % (x - 3.2, y - 3.2, color))


series(SPAN, C_O, "#888", "4 3", "circle", "C O")
series(SPAN, C_L, "#888", "4 3", "square", "C LSE")
series(SPAN, D_O, "#c0392b", None, "circle", "D O")
series(SPAN, D_L, "#c0392b", None, "square", "D LSE")

# legend
add('<g font-size="11">')
add('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#888" stroke-width="1.8" stroke-dasharray="4 3"/>'
    % (W - R - 168, T + 14, W - R - 136, T + 14))
add('<text x="%d" y="%d" fill="#444">C（全 SIMT S）</text>' % (W - R - 130, T + 18))
add('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c0392b" stroke-width="1.8"/>'
    % (W - R - 168, T + 34, W - R - 136, T + 34))
add('<text x="%d" y="%d" fill="#444">D（混合 S）</text>' % (W - R - 130, T + 38))
add('<text x="%d" y="%d" fill="#666">圆点=O，方块=LSE</text>' % (W - R - 168, T + 56))
add('</g>')
add('</svg>')

path = sys.argv[1] if len(sys.argv) > 1 else "sweep_error_vs_span.svg"
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("written:", path, len("\n".join(parts)), "bytes")
