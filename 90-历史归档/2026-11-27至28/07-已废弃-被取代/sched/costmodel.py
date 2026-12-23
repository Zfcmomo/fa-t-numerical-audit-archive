"""三单元配比调度器：代价模型 v2（常数已按 FA4 论文/源码核验）

模型口径
--------
一个 attention 前向 tile 的向量工作落在三条管线 + 一个隐藏资源上：
    TC   Tensor Core（QK^T / PV / 可选 rowsum matvec）
    SFU  MUFU.EX2
    FP32 FFMA（多项式 exp、row-max、rescale）
    ISS  指令发射槽（每 SM 4 warp instr/clk）—— 最容易被漏掉的第四个资源
外加 SMEM（128 B/clk/SM）与 TMEM 两个带宽约束。

两条正交的旋钮（这是关键：它们不是同一个维度）：
    f = 走 MUFU 的 exp 占比        （FA4 的 10–25% 就是这条轴的手工解）
    g = 走 TC 的规约占比           （FA-T 的 LOOP1/2_ACCS_ILP_HORI_RATIO 是这条轴）

目标：min max_r load_r(f,g)。

常数（B200/SM100，等级见 docs）
    TC  8192 FLOP/clk/SM      FA4 §2.2，A-
    SFU 16   op/clk/SM        FA4 §2.2 + NVIDIA 博客，H100 起未变，A-
    FP32 128 FMA/clk/SM       18944 cores / 148 SM，B
    ISS 4    warp instr/clk/SM
    SMEM 128 B/clk/SM         FA4 + Hopper 微基准，A-
"""

from dataclasses import dataclass
from typing import Dict, Tuple

WARP = 32


@dataclass(frozen=True)
class HW:
    name: str = "B200/SM100"
    tc_flop: float = 8192.0     # FLOP / clk / SM
    sfu: float = 16.0           # op / clk / SM
    fp32: float = 128.0         # FMA / clk / SM
    int32: float = 128.0        # B200 统一 INT/FP32 核，按同值处理（B）
    issue: float = 4.0          # warp instr / clk / SM
    smem_bw: float = 128.0      # B / clk / SM
    tmem_bw: float = 64.0       # B / clk / SM（口径不确定，见 docs 空档）


@dataclass(frozen=True)
class Cost:
    """每个元素的算子成本（单位：条 per-lane 指令）。"""
    mufu_exp: float = 1.0       # MUFU.EX2
    poly_fma: float = 1.5       # degree-3，f32x2 打包：每 2 元素 3 条 FFMA2
    poly_int: float = 2.0       # shl/add 拼指数 + Cody-Waite round-down 加法
    row_max: float = 1.0        # FSEL/FMNMX
    row_sum: float = 1.0        # FADD
    rescale: float = 1.0        # acc *= alpha


@dataclass(frozen=True)
class Tile:
    br: int = 256
    bc: int = 128
    d: int = 128
    rho: float = 1.0            # 块级 causal 跳过后真正计算的比例


def loads(hw: HW, c: Cost, t: Tile, f: float, g: float) -> Dict[str, float]:
    """(f, g) 下各资源的周期数（每 SM 每 tile）。"""
    e = t.br * t.bc * t.rho

    # ---- Tensor Core ----
    # QK^T + PV = 4*E*d FLOP；rowsum 走 TC 再加 2*E（B=ones 的 matvec）
    tc_cyc = (4.0 * e * t.d + g * 2.0 * e) / hw.tc_flop

    # ---- SFU ----
    sfu_cyc = f * e * c.mufu_exp / hw.sfu

    # ---- FP32 / INT ----
    exp_fma = (1.0 - f) * e * c.poly_fma
    exp_int = (1.0 - f) * e * c.poly_int
    reduce_fma = (1.0 - g) * e * (c.row_max + c.row_sum)
    rescale_fma = t.br * t.d * c.rescale * (t.bc / 128.0) / hw.fp32
    fp32_cyc = exp_fma / hw.fp32
    int_cyc = exp_int / hw.int32
    # 向量侧串行时间：同一 warp 内 exp / reduce / rescale 是顺序执行的
    vec_cyc = fp32_cyc + int_cyc + reduce_fma / hw.fp32 + rescale_fma

    # ---- 发射槽 ----
    instr = (f * e * c.mufu_exp
             + (1.0 - f) * e * (c.poly_fma + c.poly_int)
             + (1.0 - g) * e * (c.row_max + c.row_sum)) / WARP
    iss_cyc = instr / hw.issue

    # ---- SMEM / TMEM ----
    smem_bytes = 2.0 * t.bc * t.d * 2 + t.br * t.bc * 2
    smem_cyc = smem_bytes / hw.smem_bw
    tmem_cyc = (g * t.br * 4.0) / hw.tmem_bw

    return {"tc": tc_cyc, "sfu": sfu_cyc, "vec": vec_cyc,
            "issue": iss_cyc, "smem": smem_cyc, "tmem": tmem_cyc}


def makespan(hw: HW, c: Cost, t: Tile, f: float, g: float,
             beta: float = 0.25) -> Tuple[float, str]:
    """总时间模型。

    向量侧：SFU 与 FP32/INT 是不同管线，可取并行；但两者都要占发射槽，
    故向量侧耗时 = max(SFU, FP32+INT, ISSUE)。
    与 MMA 的重叠不是免费的：MMA 单线程发射后由向量 warp 填充空档，
    存在无法重叠的部分。用 beta = 1 - 重叠效率 表示，beta=0.25 对齐
    FA4 实测 tensor 占用 75.3%（见 docs）。
    """
    ld = loads(hw, c, t, f, g)
    vector = max(ld["sfu"], ld["vec"], ld["issue"])
    tc_side = max(ld["tc"], ld["smem"], ld["tmem"])
    total = tc_side + beta * vector
    binding = "tc" if ld["tc"] >= max(ld["smem"], ld["tmem"]) else \
              ("smem" if ld["smem"] >= ld["tmem"] else "tmem")
    if beta * vector > 0.5 * tc_side:
        binding = "vector"
    return total, binding


def optimize(hw: HW, c: Cost, t: Tile, step: float = 0.01,
             g_values: Tuple[float, ...] = (0.0, 1.0)) -> Dict[str, object]:
    best: Dict[str, object] = {}
    n = int(round(1.0 / step))
    for g in g_values:
        for i in range(n + 1):
            f = i * step
            ms, binding = makespan(hw, c, t, f, g)
            if not best or ms < best["ms"]:                 # type: ignore[operator]
                best = {"f": round(f, 3), "g": g, "ms": ms, "binding": binding}
    return best
