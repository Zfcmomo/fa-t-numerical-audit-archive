"""生成反例输入（纯标准库）。与本地 gen_inputs.py 逐字节一致。"""
import hashlib
import os
import struct

B, S, H, D = 1, 1024, 4, 64


def _lcg(seed, n):
    x = seed & 0x7FFFFFFF
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append((x / 2147483648.0) * 2.0 - 1.0)
    return out


def _half_bytes(values):
    return b"".join(struct.pack("<e", v) for v in values)


def generate():
    q = [0.0] * (B * S * H * D)
    k = [0.0] * (B * S * H * D)
    v = [0.0] * (B * S * H * D)

    def idx(b, s, h, d):
        return ((b * S + s) * H + h) * D + d

    hi = {0: 4.0, 1: 1.5}
    for h in (0, 1):
        for s in range(S):
            val = hi[h] if (s % 16 == 0) else 0.0
            for d in range(D):
                q[idx(0, s, h, d)] = val
                k[idx(0, s, h, d)] = hi[h]
                v[idx(0, s, h, d)] = 1.0

    for s in range(S):
        for d in range(D):
            q[idx(0, s, 2, d)] = 0.0
            k[idx(0, s, 2, d)] = 4.0
            v[idx(0, s, 2, d)] = 1.0

    nq = _lcg(20261127, S * D)
    nk = _lcg(777001, S * D)
    for s in range(S):
        for d in range(D):
            q[idx(0, s, 3, d)] = nq[s * D + d]
            k[idx(0, s, 3, d)] = nk[s * D + d]
            v[idx(0, s, 3, d)] = 1.0

    return _half_bytes(q), _half_bytes(k), _half_bytes(v)


def main():
    os.makedirs("inputs", exist_ok=True)
    qb, kb, vb = generate()
    for name, payload in (("q", qb), ("k", kb), ("v", vb)):
        p = os.path.join("inputs", "qkv_%s_h64_s1024_b1_hd4.bin" % name)
        with open(p, "wb") as f:
            f.write(payload)
        print("%s  %s  %d bytes" % (name, hashlib.sha256(payload).hexdigest(), len(payload)))


if __name__ == "__main__":
    main()
