"""反例输入的**唯一生成源**（纯标准库，可在任何 Python 3 上跑出逐字节相同的结果）。

为什么不用 numpy 随机数
----------------------
远端 venv 只有 torch、没有 numpy；而"所有变体必须看到同一份输入"要求
本地/远端、不同时间生成的字节完全一致。因此这里只用：
  - 整数 LCG（取模 2^31，双精度除法精确可表示）
  - struct.pack('e')（IEEE binary16，round-to-nearest-even）
两者在 CPython 上都是语言级精确定义，不依赖平台 libm。

用例设计（b=1, S=1024, H=4, D=64, 非因果, scale=1/8）
------------------------------------------------------
head 0  CE1   每 16 行一组：组内第 0 行 Q=[4]*64，其余 Q=0；K 全 [4]*64；V 全 1
              真值：所有行 softmax 均匀 → 输出恒为 1.0
              预测：共享 16 行 max 使低行 exp 下溢到 FP32 零 → 输出 0
head 1  CE2   Q 高行改 [1.5]*64，K 全 [1.5]*64；V 全 1
              真值：输出恒为 1.0
              预测：FP32 分母非零但 P 转 FP16 全归零 → 输出 0，LSE 仍有限
head 2  CTRL-a  全 Q=0，K 全 [4]*64，V 全 1（共享 max 恰好等于各行 max）
              真值：输出恒为 1.0；预测：正确
head 3  CTRL-b  Q/K 为 LCG 均匀分布，V 全 1
              真值：输出恒为 1.0；预测：正常精度内正确
"""
import hashlib
import os
import struct

B, S, H, D = 1, 1024, 4, 64
SCALE = 1.0 / 8.0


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
    """返回 (q_bytes, k_bytes, v_bytes)，已按 fp16 量化。"""
    q = [0.0] * (B * S * H * D)
    k = [0.0] * (B * S * H * D)
    v = [0.0] * (B * S * H * D)

    def idx(b, s, h, d):
        return ((b * S + s) * H + h) * D + d

    # head 0 / head 1：组内第 0 行高、其余为 0；K 为常数；V 为 1
    hi_val = {0: 4.0, 1: 1.5}
    for h in (0, 1):
        for s in range(S):
            val = hi_val[h] if (s % 16 == 0) else 0.0
            for d in range(D):
                q[idx(0, s, h, d)] = val
                k[idx(0, s, h, d)] = hi_val[h]
                v[idx(0, s, h, d)] = 1.0

    # head 2：全 0 的 Q（共享 max == 各行 max）
    for s in range(S):
        for d in range(D):
            q[idx(0, s, 2, d)] = 0.0
            k[idx(0, s, 2, d)] = 4.0
            v[idx(0, s, 2, d)] = 1.0

    # head 3：LCG 均匀分布的 Q/K
    nq = _lcg(20261127, S * D)
    nk = _lcg(777001, S * D)
    for s in range(S):
        for d in range(D):
            q[idx(0, s, 3, d)] = nq[s * D + d]
            k[idx(0, s, 3, d)] = nk[s * D + d]
            v[idx(0, s, 3, d)] = 1.0

    return _half_bytes(q), _half_bytes(k), _half_bytes(v)


def write_to(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    qb, kb, vb = generate()
    digest = {}
    meta = {}
    for name, payload in (("q", qb), ("k", kb), ("v", vb)):
        path = os.path.join(out_dir, "qkv_%s_h64_s1024_b1_hd4.bin" % name)
        with open(path, "wb") as f:
            f.write(payload)
        digest[name] = hashlib.sha256(payload).hexdigest()
        meta[name] = {"path": path, "bytes": len(payload)}
    return digest, meta


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "inputs")
    d, _ = write_to(out)
    for name in ("q", "k", "v"):
        print("%s  %s" % (name, d[name]))
