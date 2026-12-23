"""远端确定性生成反例输入（与本地 make_counterexample_inputs.py 的 make_inputs() 完全一致）。
生成后打印 sha256，必须与本地生成的哈希逐字节相同，否则不得继续。
"""
import hashlib
import os
import sys

import numpy as np

B, S, H, D = 1, 1024, 4, 64
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")


def hf16(x):
    return np.float16(x)


def make_inputs():
    q = np.zeros((B, S, H, D), dtype=np.float16)
    k = np.zeros((B, S, H, D), dtype=np.float16)
    v = np.zeros((B, S, H, D), dtype=np.float16)

    q[:, :, 0, :] = 0.0
    for r in range(S):
        if r % 16 == 0:
            q[:, r, 0, :] = hf16(4.0)
    k[:, :, 0, :] = hf16(4.0)
    v[:, :, 0, :] = hf16(1.0)

    q[:, :, 1, :] = 0.0
    for r in range(S):
        if r % 16 == 0:
            q[:, r, 1, :] = hf16(1.5)
    k[:, :, 1, :] = hf16(1.5)
    v[:, :, 1, :] = hf16(1.0)

    q[:, :, 2, :] = hf16(0.0)
    k[:, :, 2, :] = hf16(4.0)
    v[:, :, 2, :] = hf16(1.0)

    rng = np.random.default_rng(20261127)
    q[:, :, 3, :] = rng.standard_normal((B, S, D)).astype(np.float16)
    k[:, :, 3, :] = rng.standard_normal((B, S, D)).astype(np.float16)
    v[:, :, 3, :] = hf16(1.0)
    return q, k, v


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    q, k, v = make_inputs()
    for name, arr in (("q", q), ("k", k), ("v", v)):
        path = os.path.join(OUT_DIR, "qkv_%s_h64_s1024_b1_hd4.bin" % name)
        arr.astype(np.float16).tofile(path)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print("%s  %s  %s" % (name, h, path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
