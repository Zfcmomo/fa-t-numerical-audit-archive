# When Does the B-Operand Trick Pay Off?
## ——— 一个关于「用 Tensor Core 的 B 操作数做非 GEMM 规约」的适用边界研究

**English abstract.** FlashAttention-T (PPoPP'26) showed that a reduction or scaling can be
"for free" by encoding it into the constant B operand of an MMA. This note asks when that
observation transfers to operators outside attention. We measure a standalone row-reduction on
an A100 and find the trick is **never a win there**: after removing the parallelism confound,
the best case is parity (0.95×); and with the data entirely in registers the two paths are
still tied (1.01×). The reason is arithmetic, not engineering — an `m16n8k16` costs 2
cycles/SM of issue and yields only 16 useful sums. The reduction is not "free because MMA is
good at it"; it is free because the MMA was being issued anyway. We extract four necessary
conditions and one structural constraint (C-fragment vs A-fragment layout), and show that they
explain why the trick works in attention and fails in standalone layer normalization.

> 状态：初稿完成，含三组实测（independent-operator / 并行度扫描 / 纯片上）。
> 数据来源：`/data/home/xuzz/ln-mma/bench.cu`、`bench2.cu`、`bench3.cu`（A100-PCIE-40GB）。

---

## 1. 引言：一个流行但过强的直觉

FA-T 的核心观察是：MMA 的一次乘加里，B 操作数是"顺便"用的——把 B 设成全 1 向量，
行和就从累加器里掉出来了，不额外花指令。这个观察很有说服力，于是很容易被外推成一条通则：

> **"只要某个逐元素/规约原语能写成矩阵乘，把它搬到 Tensor Core 上就一定更快。"**

本文用实测说明这条通则**不成立**。判据不是"能不能写成矩阵乘"，而是三条同时成立的条件。
我们用最干净的例子（独立的行规约，也就是 layernorm 的前半段）做对照实验。

## 2. 背景：技巧本身

给定 tile `S ∈ R^{M×N}`（attention 里的 score 矩阵），行和可以写成 `S · 1_N`。
在 `mma.sync.m16n8k16` 里取 `A = S`、`B = ones(16×8)`，一条指令得到 16 行的和
（8 列冗余，但冗余不耗带宽）。FA-T 用它做 rowsum 与 scale，使 vector interval
从 36.3% 降到 2.7%。

## 3. 实验一：当数据必须从 HBM 读

**设置**：N=4096 行，d ∈ {128…2048}，fp16 输入、fp32 输出，数据 8–16 MB（L2 驻留），
A100-PCIE-40GB。基线是 warp-shuffle 归约（每 warp 一行）。

| d | shuffle | MMA（直接读 global） | 加速比 |
|---|---|---|---|
| 128 | 0.0036 ms | 0.0045 ms | 0.78× |
| 512 | 0.0044 ms | 0.0097 ms | 0.45× |
| 2048 | 0.0078 ms | 0.0302 ms | 0.26× |

MMA 版**慢 2–4 倍**。第一版实现后我把原因归为"访存不合并"，于是加了 SMEM staging +
`ldmatrix` 的公平版本——**结果更慢**。这个归因是错的，见 §4。

## 4. 实验二：去掉并行度混淆

`m16n8k16` 一个 warp 处理 16 行，所以 warp 数 = N/16，block 数 = N/128。
N=4096 时只有 32 个 block，而 A100 有 108 个 SM——**三分之二的 SM 空着**。

| N | block 数 | MMA(global) | MMA(SMEM+ldmatrix) | shuffle 带宽 |
|---|---|---|---|---|
| 4,096 | 32 | 0.35× | 0.27× | 1454 GB/s |
| 16,384 | 128 | 0.59× | 0.52× | 1327 GB/s |
| 65,536 | 512 | 0.63× | **0.95×** | 1324 GB/s |

两个结论：

1. **并行度是主导因素。** 规模足够时 MMA 版接近打平（0.95×）。
2. **上限是打平，不是超越。** N=65536 时两者都撞 HBM 带宽（1324 vs 1555 GB/s 峰值），
   规约的算术量已不在关键路径，MMA 再快也无处发力。

## 5. 三条必要条件和一条结构约束

### C1　操作数必须已经在片上

attention 里 `acc_s` 是 MMA 的累加器产物，本来就在寄存器/TMEM 上，规约是"顺手"做的。
独立 layernorm 必须先从 HBM 读数据，规约就不在关键路径上了。**这是最硬的一条。**

### C2　规约必须在关键路径上

若算子本身访存受限，把规约做快没有意义——总时间由带宽决定（§4 的 0.95× 就是这种情形）。

### C3　并行度必须足够

按 16 行/warp 计，需要 N ≳ 65k 行才能铺满 A100。行数少的场景（batch×seq = 4–16k 很常见）
会因 MMA 延迟无法掩盖而倒退。

### L　布局约束：C-fragment ≠ A-fragment

GEMM 的输出在 C-fragment 布局，而用 MMA 做规约要求输入是 A-fragment 布局。
**两者不兼容。** 所以"在 GEMM epilogue 里顺手做掉 layernorm"并不免费：
要么多一次重排，要么改布局——而后者正是置换优化（Cayley 距离选 lane 映射）要解决的问题。
**这条约束把"能不能用"变成了"愿不愿意付重排的钱"。**

## 6. 判据表

| 算子 | C1 片上 | C2 关键路径 | C3 行数够 | C4 寄生已有 MMA | 预期 |
|---|---|---|---|---|---|
| attention 的 rowsum/scale | ✓ | ✓ | ✓ | ✓（附近本来就在发 MMA） | **赚**（FA-T 已证） |
| 独立 layernorm / RMSNorm | ✗ | ✗ | ✗ | ✗ | **亏**（本文实测 0.26–0.95×） |
| 量化 attention 的 per-block scale | ✓ | ✓ | ✓ | 部分 | **最有希望，待测** |
| GEMM epilogue 的 layernorm | ✓ | ✓ | 视形状 | ✗（要额外 MMA） | 需先付 L 的重排钱 |
| MoE top-k 归一化（k=8） | ✓ | ✗ | ✗ | ✗ | 不值得 |

## 7. 实验三：纯片上（无 HBM 访问）

把数据直接放在 A-fragment 寄存器里生成，比较「本地求和 + 2×`shfl_xor`」与「一条 `mma` + B=ones」。
两种方法算的是同一件事，校验和逐位一致（rel diff = 0）。

| 配置 | shuffle | MMA | 加速比 |
|---|---|---|---|
| 108 blocks（864 warps） | 0.030 ns/tile | 0.034 ns/tile | 0.88× |
| 512 blocks（4096 warps） | 0.026 ns/tile | 0.026 ns/tile | **1.01×** |

**即使数据完全在片上，MMA 也只是一条打平线，没有任何优势。** 这一条否掉了我们最初的假设
（C1 成立就应该赚）。

原因是算术：`m16n8k16` 在 A100 上占 2 周期/SM 的发射，却只产出 16 个有用的和；
而本地求和 + 2 次 shuffle 约 10 条指令，摊到 4 个调度器上更便宜。
于是"顺手"的真相是：**MMA 做规约并不快，它只是本来就要为矩阵乘发射，规约搭了便车。**

## 7.1 由此修正的条件：C4

> **C4　规约必须寄生在一个本来就要发射的 MMA 上**（或等价地：省下来的必须是布局与流量，
> 而不是算术本身）。

C1–C3 都只是必要不充分。FA-T 在 attention 里能赢，很可能不是省了"加法"，而是省了
累加器在 SMEM/寄存器之间的搬运与同步（这正是 §5 的 L 约束）。**这三条一起说明：
§5.4 的收益来源应该重新定位到「布局与流量」，而不是「算力」。**

## 8. 局限

- 单卡（A100-PCIE-40GB）、共享机、无 `ncu`，只能取 kernel 级时间，无法给 per-pipe 占用。
- 只有一种 shuffle 基线（warp-per-row），生产级 layernorm 会用 block 级协作，
  基线可能更强 → 本文的负结果只会更负，方向不变。
- 数据 L2 驻留；HBM 冷启动下量级会变，方向不变。
- 未做 SMEM 银行冲突与 `ldmatrix` 排布的深度优化，MMA 侧的绝对数字偏保守。

## 9. 结论

"把非 GEMM 原语写成矩阵乘就能变快"是一个过强的直觉。真实判据是四条必要条件加一条布局约束，
其中 **C4（规约必须寄生在本来就要发射的 MMA 上）** 才是分水岭——它在我们自己的两个实验里
都被验证：C1 成立（数据全在片上）时，MMA 仍然只是打平（1.01×）。

从收益来源看，§5.4 提出的"从 attention 推广到非 GEMM 算子"应当再收窄一次：
**不是"推广到操作数已在片上的融合算子"，而是"推广到那些省下来的是布局与流量、
而不是算术的融合点"**。按这个口径，量化 attention 的 per-block scale 仍然最有希望
（S 在寄存器/TMEM，且搬移开销真实存在），而任何"独立算子的规约加速"都不成立。

---

### 附：复现

```bash
# 远端 /data/home/xuzz/ln-mma
nvcc -O3 -arch=sm_80 -std=c++17 bench2.cu -o bench2
./bench2 1024 4096 100     # 小规模：并行度不足
./bench2 1024 65536 30     # 大规模：打平
```
