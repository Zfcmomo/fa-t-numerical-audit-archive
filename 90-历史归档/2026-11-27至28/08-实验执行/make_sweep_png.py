"""Render the sweep chart to PNG with Pillow (same numbers as sweep_error_vs_span.svg).

SVG is fine for the repo, but a PNG is what can be dropped into a report/chat and what can
be checked with an image reader, so draw the same figure twice from one data table.

Usage: python make_sweep_png.py [out.png]
"""
import math
import sys

from PIL import Image, ImageDraw

SPAN = [2.48, 9.91, 39.62, 158.49, 633.98]
C_O = [5.04e-5, 1.71e-4, 1.01e-3, 1.66e-3, 1.46e-3]
C_L = [1.24e-6, 1.22e-6, 8.75e-6, 3.37e-5, 1.35e-4]
D_O = [5.45e-5, 1.76e-3, 1.62e-2, 4.94e-2, 1.94e-1]
D_L = [2.73e-5, 1.16e-3, 1.93e-2, 8.00e-2, 3.20e-1]
BUDGET = 1e-2
XMIN, XMAX = 1.6, 1000.0
YMIN, YMAX = 1e-6, 1.0
W, H, L, R, T, B = 900, 540, 96, 150, 46, 74

C_GRAY, C_RED, C_AX, C_GRID = (130, 130, 130), (192, 57, 43), (90, 90, 90), (232, 232, 232)


def lx(x):
    return L + (math.log10(x) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN)) * (W - L - R)


def ly(y):
    return T + (math.log10(YMAX) - math.log10(y)) / (math.log10(YMAX) - math.log10(YMIN)) * (H - T - B)


def main():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((L, 14), "FA-T row-max variants: O/LSE error vs per-row logit span", fill=(20, 20, 20))
    for e in range(-6, 1):
        y = ly(10.0 ** e)
        d.line([(L, y), (W - R, y)], fill=C_GRID)
        d.text((L - 44, y - 6), "1e%d" % e, fill=(100, 100, 100))
    for xv in (2, 5, 10, 20, 50, 100, 200, 500):
        x = lx(xv)
        d.line([(x, T), (x, H - B)], fill=(244, 244, 244))
        d.text((x - 8, H - B + 8), "%g" % xv, fill=(100, 100, 100))
    d.rectangle([L, T, W - R, H - B], outline=(200, 200, 200))
    d.text(((L + W - R) // 2 - 90, H - B + 30), "per-row logit span (max - min)", fill=(60, 60, 60))
    d.text((L - 92, T - 26), "abs error", fill=(60, 60, 60))

    yb = ly(BUDGET)
    for x in range(L, W - R, 12):
        d.line([(x, yb), (min(x + 6, W - R), yb)], fill=C_RED)
    d.text((W - R - 118, yb - 16), "pre-registered 1e-2", fill=C_RED)

    def series(ys, color, marker):
        pts = [(lx(a), ly(b)) for a, b in zip(SPAN, ys)]
        d.line(pts, fill=color, width=2)
        for x, y in pts:
            if marker == "o":
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
            else:
                d.rectangle([x - 4, y - 4, x + 4, y + 4], fill=color)

    series(C_O, C_GRAY, "o")
    series(C_L, C_GRAY, "s")
    series(D_O, C_RED, "o")
    series(D_L, C_RED, "s")

    d.line([(W - R + 14, T + 16), (W - R + 44, T + 16)], fill=C_GRAY, width=2)
    d.text((W - R + 50, T + 9), "C (all-SIMT S)", fill=(60, 60, 60))
    d.line([(W - R + 14, T + 38), (W - R + 44, T + 38)], fill=C_RED, width=2)
    d.text((W - R + 50, T + 31), "D (mixed S)", fill=(60, 60, 60))
    d.text((W - R + 14, T + 56), "circle = O, square = LSE", fill=(90, 90, 90))
    d.text((W - R + 14, T + 74), "q,k x amp -> logit x amp^2", fill=(90, 90, 90))
    d.text((W - R + 14, T + 92), "S=1024 d=64 B=1 H=4", fill=(90, 90, 90))
    d.text((W - R + 14, T + 110), "2 seeds averaged", fill=(90, 90, 90))

    out = sys.argv[1] if len(sys.argv) > 1 else "sweep_error_vs_span.png"
    img.save(out)
    print("written:", out)


if __name__ == "__main__":
    main()
