# FlashAttention-T 之后 10 个月：领域进展、剩余价值与重定义的问题

> 时间基准：2026-11。论文发表于 PPoPP '26（2026-01/02）。
> 本文所有外部论断都标了出处；未标出处的部分是分析判断。

---

## 一、这 10 个月发生了什么

| 时间 | 工作 | 它动的是哪一层 |
|---|---|---|
| 2026-03 | **FlashAttention-4**（Tri Dao 等，B200/BF16 最高 1605 TFLOPS、71% 利用率，比 cuDNN 9.13 快 1.1–1.3×） | **调度 + 数值 + 算法**：多项式 exp 分担 MUFU、conditional rescaling、专用 correction warpgroup、TMEM 复用、2-CTA MMA |
| 2026-09 | **Fixed-Shift Softmax + Persistent Scheduling**（arXiv 2610.02229，Triton TLX 实现，B200 上几何平均 +7.3%） | **算法**：用固定 shift 彻底去掉递推的 accumulator 校正，保存 1/l 把归一化移到线性预处理 |
| 2026 年内 | **cuDNN 9.13/9.14 起吸收 FA4 的若干技术**，9.19 已接近 FA4 | 工业落地：说明这些改进在半年内变成了默认值 |
| 2026 年内 | **CUTLASS 全面转向 `tcgen05.mma`**（比 Hopper WGMMA 快 2–4×，累加器在 TMEM，2-SM 模式最大 256×256） | 硬件抽象层：**累加器离开寄存器**，这是对 FA-T 最结构性的一击 |
| 2026 年内 | **Sparse/路由类注意力在 SM100 上落地**（如 NVlabs Sol-Attn，online softmax 内做动态块路由，arXiv 2607.24027） | 算法层：从"少算 softmax 元素"这一侧竞争 |
| 2026 年内 | **《A Survey of Softmax Acceleration》**（Journal of Systems Architecture, 2026） | 综述：softmax 加速已经独立成一个方向（算法/函数实现/系统/硬件四层） |

参考：[FA4 博客](https://tridao.me/blog/2026/flash4/)、[Fixed-Shift 论文](https://arxiv.org/abs/2610.02229)、[CUTLASS Blackwell 文档](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)、[Sol-Attn 文档](https://nvlabs.github.io/Sana/Sol-Engine/docs/techniques/sparse/sol_attn/)、[Softmax 加速综述](https://dl.acm.org/doi/10.1016/j.sysarc.2026.103945)。

### 1.1 一个必要的更正

"FA4 从减少 softmax 运算的角度优化"只对了一半。FA4 同时做了两件性质不同的事：

- **减少**：conditional rescaling —— 只有当 `m_j − m_{j-1} > τ` 才真正重缩放 O，否则直接累加。这是在**删向量指令**。
- **分担**：把 `2^x` 拆成 Cody-Waite 范围规约 + 三次多项式（Sollya 拟合系数 1.0 / 0.6951 / 0.2276 / 0.0771），**一半走 MUFU.EX2、一半走 FMA 单元**。这是在**用别的单元干同样的活**。

第二件事和 FA-T 的张量化是同一族思路（"把非 GEMM 的活搬到更闲的单元"），只是搬去的目标不同：FA4 搬给 FMA，FA-T 搬给 Tensor Core。所以准确说法是：**FA4 与 FA-T 在动机上重叠、在手段上正交、在预算上竞争**——两者抢的都是"MMA 之外那部分周期"。

### 1.2 Blackwell 把原命题的参数改了

FA4 给的一组数字最说明问题（B200，M=N=D=128 每 SM）：

- Tensor Core（BF16）：8192 ops/cycle
- **指数单元：16 ops/cycle**（从 H100 到 B200 完全不变）
- Shared Memory：128 B/cycle

而 FA-T 的立论是：tensor 吞吐 c 越大、softmax 占比越高，所以要把 softmax 搬到 tensor 上。这两个论断在方向上一致（矛盾在扩大），但**落点变了**：

- Hopper 上，"张量单元在等向量单元"——被等的是 CUDA core 上的 max/exp/scale。
- Blackwell 上，**exp 单元（SFU/MUFU）成了新瓶颈**，而 exp 恰恰是**搬不到 tensor core 上的那一个**：它是超越函数，不是矩阵乘。

于是出现一个有点讽刺的局面：FA-T 想搬的三件事（S 缩放、O 缩放、行求和）在 Blackwell 上依然可搬，但**真正的瓶颈（exp）搬不走**，所以整条"张量化 softmax"路线在 B200 上的理论天花板被 exp 钉死了。FA4 的选择是在这个天花板下把 exp 摊到 FMA 上，而不是继续搬。

---

## 二、这篇论文现在还剩什么价值

### 2.1 方法论：唯一系统化的"用 MMA 做非 GEMM"

这是最不该丢的部分。论文把"能不能用 MMA 算某个原语"变成了一个**可判定、可优化的问题**：

给定 MMA 指令与 fragment 布局，"把 A 缩放 α 倍"等价于"给 B 选一组取值"，而不同的取值对应不同的置换 σ，代价是最少 swap 次数（Cayley 距离）。于是：

```
原语 → 是否存在 B 赋值方案 → 取 Cayley 距离最小的那个
```

这个框架不依赖具体硬件代际（只依赖"MMA 有可自由取值的 B 操作数"），也不依赖 attention。行求和、归一化、量化 scale、layernorm 的均值/方差部分，只要能在 MMA 的 K 维上表达成"乘以一个常量矩阵"，都能套。**这是论文里最可复用的资产，而它恰好不是"提升 1.17×"那一部分。**

### 2.2 结论："全张量化不是最优"仍然成立，而且被独立印证

论文自己的消融（AllTensor 比 FA2+Max16 还略降）在当时是个"负面结果"。10 个月后看，这个负面结果反而变成了**正确的预言**：FA4 也没走"全搬"路线，而是走**分工 + 重叠**（tensor 做 MMA、FMA 做 exp、专用 warpgroup 做 rescale）。两种独立的设计过程指向同一个结论：**张量化的价值来自并行，不来自替代。**

### 2.3 "放宽数值约束换取可张量化"这一模式

FA-T 的 m̂（X 行 tile 的 max 代替逐行 max，换取 tile 内统一 α）和 fixed-shift 的"固定 shift"（换取彻底不需要 rescale）是同一族思路的两种极端：

| | 放宽了什么 | 换来什么 | 代价 |
|---|---|---|---|
| FA-T 的 m̂ | 用 tile 最大值而非行最大值 | α 在 tile 内统一 → 可张量化 | 概率性的全下溢风险 |
| fixed-shift | 用一个固定的 shift 而非动态 max | 不需要任何递推校正 | 需要额外的数值余量设计 |

这个"用数值宽松度换指令形态"的谱系，论文是较早的系统化案例，现在成了这个方向的通用语言。

### 2.4 工程资产：可复现的"非 GEMM 张量化"基线

工件（A100+H100 两套、同树编译 FA2/FA-T 对照、三个子目录对应三张图表）是很少见的、"非 GEMM 算子张量化"的可复现实现。后来者要在这个方向做对比，这是现成的基线。

### 2.5 反面教材价值（某种意义上最有价值）

论文的两个核心前提在 Blackwell 上都不再自动成立：

1. **"MMA 的输出 fragment 在寄存器里，可以直接接着算"** —— tcgen05 的累加器在 **TMEM**，不在寄存器。要接着算必须 `tcgen05.ld` 搬回来，于是"零拷贝"这个前提消失。
2. **"MMA 的 B 操作数可以随便填"** —— tcgen05 是 **CTA 级、单线程发射**，B 来自 **shared memory**；构造一个"常量 B"意味着一次 smem 写入 + 一次额外的 MMA 发射，成本模型完全不同。

所以这篇论文对做 Blackwell 迁移的人是一个明确的提醒：**方法依赖指令形态，指令形态换代之后必须重新推导，不能照搬结论。**

---

## 三、需要重新审视 / 重新定义的问题

### 3.1 指标要重定义："vector interval" 在 Blackwell 上不再是主指标

- 原来：`t_vec / t_iter`（张量单元空闲时间占比）——在 Hopper 上合理，因为 tensor 是唯一稀缺资源。
- 现在：B200 上前向是 **compute + exp 双瓶颈**，反向是 **SMEM 带宽瓶颈**（FA4 的 roofline：BWD 的 SMEM 是 3328 cycles vs tensor 2560）。
- 应该换成：**多维资源占用率向量**（Tensor / SFU / FMA / LSU / SMEM BW），主指标变成"最紧的那个资源被谁占着"。

**这直接影响论文结论的可迁移性**：论文说"空转比降到 2.7%"，那是 tensor 视角；在 B200 上 tensor 空转可能已经很低，因为瓶颈根本不在 tensor。

### 3.2 "张量化"的成本模型要重写

| | Ampere/Hopper（论文） | Blackwell |
|---|---|---|
| 累加器位置 | 寄存器 | **TMEM** |
| MMA 发射粒度 | warp / warpgroup | **CTA，单线程** |
| B 操作数来源 | 寄存器 | **SMEM（必须）** |
| 额外复用的成本 | ≈0（同一批寄存器） | **一次 smem 写入 + 一次额外 MMA 发射 + TMEM 读回** |

所以"零拷贝"这个论证在 Blackwell 上需要重做，甚至可能结论反转：**当 B 必须从 smem 构造时，用 MMA 做 rowsum 可能还不如做一次 warp reduce 便宜**。

### 3.3 基线要更新

FA-T 的对照是 FA2/FA3/FlashInfer/Triton。现在的基线应该是 **FA4 / cuDNN 9.19**。任何一个"张量化 softmax"的新工作，如果只跟 FA2/FA3 比，1.17× 的结论就没有意义了。

### 3.4 m̂ 的论证需要升级为"确定性 vs 概率性"的对比

论文的稳定性论证是概率性的（"典型分布下全下溢概率可忽略"），fixed-shift 给出的是确定性的替代。这两者的对比应该显式化：**在什么分布下概率性方案会失效、失效时的回退代价是多少**。这是现在更值得回答的问题，而不是再测一遍 Gaussian。

### 3.5 forward-only 的结论不能外推到训练

论文只做前向。Blackwell 上反向是 SMEM 瓶颈（FA4 明确说 BWD 的 SMEM 3328 > tensor 2560），而 FA-T 的方法（寄存器直连、无 smem 往返）恰好对 SMEM 带宽**没有帮助**。所以"张量化能救 attention"这个一般化命题，在训练场景下需要单独论证。

### 3.6 一个被忽略的维度：确定性/可复现性

FA4 专门做了 deterministic mode（用信号量串行化 dQ 的全局原子加，达到非确定版的 85–90% 吞吐）。这说明**"可复现"已经成为一个一等性能指标**。FA-T 这类改数值路径的工作，将来需要回答"张量化之后，结果还能不能 bit 级复现"。

---

## 四、哪些已经不需要再讨论

1. **"softmax 该不该张量化"作为 yes/no 问题** —— 已经变成"取决于累加器在哪、B 从哪来、瓶颈是 SFU 还是 SMEM"。在 Ampere/Hopper 上答案偏 yes，在 Blackwell 上偏"换别的手段"。
2. **"全部张量化是最优"** —— 被两边独立否证（FA-T 自己的 AllTensor 消融 + FA4 的分工设计）。这条可以当结论引用，不用再论证。
3. **"MMA 能不能省掉 warp shuffle / 线程同步"** —— 已经被证明可行（FA-T 的行求和），可以当作既定事实。
4. **"指数运算只能用 MUFU"** —— FA4 用 FMA 多项式并行化，说明 SFU 不是唯一去处；反过来，"exp 能不能张量化"这个问题也基本可以关掉了（不能，它是超越函数，只能用 SFU 或 FMA 近似）。
5. **"vector interval 是 fused attention 的主要瓶颈"** —— 在 B200 上不成立。这个论断应该限定在"tensor 吞吐/其它单元吞吐比 < 某阈值"的区间内。
6. **"m̂ 会不会导致数值失败"的定性担忧** —— 论文的实测（全区间 RMSE < 1e-3、无失败）已经足够；再讨论应该转向定量边界。

---

## 五、未来方向的几个思路（按可行性排序）

### 5.1 把"B 取值分配"移植到 tcgen05，但先算清账

tcgen05 的 B 必须来自 SMEM，且 MMA 是 CTA 级。要复用"常量 B"技巧，需要：

- 在 smem 里预置一个小常量 tile（一次写入，可跨迭代复用）
- 用 `tcgen05.mma` 的累加器（TMEM）直接产出缩放/归约结果
- 关键是算清：**额外一次 MMA 发射 + 一次 TMEM 读回**，是否比 dispatch 到 SFU/FMA 便宜

我的判断：只有在 K 很小、且能与主 MMA 共享同一个 TMEM 累加区时才有胜算；大概率**不是一个"替换"，而是一个"仅在特定形状下启用"的 fast path**。

### 5.2 与 FA4 的"分工"思路合流：三单元配比调度

FA4 已经把 exp 摊到 FMA 上；FA-T 的思路是把 scale/rowsum 摊到 tensor 上。两者叠加后的完整图景是：

```
Tensor: QKᵀ、PV、以及（可能）scale/rowsum
SFU:    剩下的 exp
FMA:    多项式 exp 的另一部分 + 校正
```

真正缺的不是"某个算子用哪个单元"，而是**三者的配比调度器**：在给定形状/精度/掩码下，决定 exp 的 MUFU:FMA 比例、scale 的 tensor:SIMT 比例。这本质上是一个**运行期/编译期的资源分配问题**，比手工调 `LOOP1_ACCS_ILP_HORI_RATIO` 更系统。FA-T 的 `benches/*.cu` 里那四套 ratio（2/4/12）正是这个问题的"手工解"，把它自动化就是一篇论文。

### 5.3 把置换优化做成编译器 pass

FA-T 的 Cayley 距离搜索是离线做的，结果硬编码成 `lane_id % 9`。在 CuTe-DSL 时代（FA4 用 Python DSL，编译时间降 20–30×），完全可以把它做成一个 **DSL pass**：给定一组"想用 MMA 实现的逐元素/规约原语"，自动枚举 B 的取值方案、算 swap 代价、选最优。这会是比"再快 5%"更有长期价值的工作。

### 5.4 从 attention 推广到"非 GEMM 算子"的系统化

论文的方法学其实不限于 attention。值得做的方向：layernorm 的均值/方差、量化注意力的 per-block scale、MoE 的 top-k 归一化——这些都是"规约/缩放"，都能问"能不能用 MMA 的 B 操作数免费做掉"。目前这类工作还是零散的（比如把 softmax 的 per-block scale 折进 exp2 的 shift）。

### 5.5 数值方案：确定性的放宽

fixed-shift 给了确定性版本；下一步是**在确定性约束下做张量化**——即"不需要概率论证的 m̂ 替代品"。这可能是把 FA-T 的算法层贡献延长寿命的唯一路径。

### 5.6 反向与训练：SMEM 视角

既然 Blackwell 反向是 SMEM 带宽瓶颈，那么"张量化"在反向的对应问题不是"tensor 闲不闲"，而是"能不能少搬一次"。FA4 用 TMEM 存 Pᵀ/dSᵀ 少搬一次；同样的思路能不能用 MMA 的"顺带计算"省掉 dS 的物化？这是把 FA-T 的方法学搬到反向的自然切入点。

---

## 六、一句话回答"这篇论文还有没有价值"

**有，但价值从"性能结论"转移到了"方法学 + 负面结果"。**

- 1.17× 的加速结论已经被硬件换代部分作废（Blackwell 上瓶颈换了位置，基線也换了）。
- "用 MMA 的 B 操作数实现非 GEMM 原语"这套方法论仍然成立且可移植，只是必须为 TMEM/smem-B 时代重新推导成本模型。
- "全张量化不是最优"这个负面结果，10 个月后被 FA4 独立印证，反而是论文里最耐用的结论。

如果现在要在这个方向上再做一篇，我会选 **5.3（置换优化编译器 pass）+ 5.2（三单元配比调度）** 这个组合：它的结论不依赖具体显卡代际，而且正好卡在"FA4 把 exp 分给 FMA、FA-T 把 scale 分给 tensor"这两条路的交汇处。
