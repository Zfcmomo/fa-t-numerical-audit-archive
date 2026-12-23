# FlashAttention-T 代码阅读清单（组会答辩版）

目标不是"读懂全部 2 万文件"，而是**在 3–4 小时内建立一条能扛住提问的理解链**：知道论文的每个论断对应哪段代码、哪些参数是人为调的、哪些地方是原型妥协。

工件根目录：`D:\flashattention-t-artifact\flashattention-t-artifact\`（下称 `$ROOT`）
总规模 2.07 万文件 / 401 MB，但**真正要读的不到 30 个文件、约 3.5K 行**。

---

## 0 先建立坐标系（读代码前必须知道的三件事）

1. **Ampere 和 Hopper 是两套独立代码**，不是一份代码的两个编译开关。
   - `$ROOT\1-figure8-main-results\flashattention-t\ampere\` → ILP 实现（改在 FA2 上）
   - `$ROOT\1-figure8-main-results\flashattention-t\hopper\` → TLP 实现（改在 FA3 上）
2. **论文节 ↔ 文件的映射作者已经写在 README 里**，这是你最高效的入口：`$ROOT\1-figure8-main-results\README.md` **第 27–44 行**（1.1 节）。
3. **工件只覆盖 3 个结果**（Fig.8 / Fig.11 / Table 2）。Fig.9、Fig.10、Table 1、AGX Orin、HumanEval 都不在工件里——被问到时这是加分项而不是减分项。

---

## 1 优先级总表

| 级 | 文件 | 行数 | 时间 | 读它解决什么问题 |
|---|---|---|---|---|
| **P0** | `1-.../README.md` §1.1（27–44 行） | 18 | 5 min | 论文节 ↔ 文件的地图 |
| **P0** | `ampere/csrc/flash_attn/src/softmax_mma.h` | 577 | 60 min | **全文心脏**：16 行 m\*、B fragment 生成、ILP 调度 |
| **P0** | `ampere/cxx-tests/fwd_bench/benches/hdim*.cu` ×4 | 各 ~110 | 20 min | 每个配置到底开了什么、ratio 调成多少 |
| **P1** | `ampere/.../softmax_mma_acc_s_rescale.h` | 388 | 30 min | S 重缩放张量化（4 个重载 = 4 种模式） |
| **P1** | `ampere/.../softmax_mma_acc_o_rescale.cuh` | 308 | 20 min | O 重缩放张量化（同构，可快读） |
| **P1** | `ampere/.../softmax_add.cuh` | 267 | 25 min | 行求和怎么用 MMA 做、怎么消掉 shuffle |
| **P1** | `ampere/.../flash_fwd_kernel.h`（只看 4 个锚点） | — | 15 min | 这些东西在主循环里插在哪 |
| **P2** | `ampere/.../custom_meta.cuh` | 255 | 20 min | 寄存器/线程布局元编程（卡住才看） |
| **P2** | `hopper/softmax_wgmma_reduce.cuh` | 376 | 30 min | Hopper 侧的行求和 WGMMA |
| **P2** | `hopper/custom_meta.cuh`（399–560 行） | 160 | 20 min | B 片段放 shared memory 的布局 + `MMA_64x8x8` |
| **P2** | `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`（1041–1250） | 210 | 30 min | TLP 调度：reduce 的 WGMMA 怎么并进批次 |
| **P3** | `1-.../plot/plot.py`（35–56 行） | 20 | 10 min | TFLOPS 口径（被问"吞吐怎么算"时用） |
| **P3** | `2-.../prec_bench/tensor_gen.py`、`runner.py`（15–62 行） | 80 | 20 min | Fig.11 的输入分布与四种 variant |
| **P3** | `3-.../README.md` §4 | 20 | 5 min | MMLU 用 lm-evaluation-harness，两条命令 |

---

## 2 第 0 层：地图（15 分钟，先做这个）

```
$ROOT\README.md                     §2.3 目录结构、§3 三张图对应三个子目录
$ROOT\1-...\README.md               §1.1 论文节↔文件（★ 最重要的一页）
$ROOT\2-...\README.md               只需知道：改 PyTorch 内置 FA2 → 三个 venv
$ROOT\3-...\README.md               只需知道：lm_eval + HF 模型下载
```

读完你应该能一句话说出：*三个子目录各复现论文哪张图，各自要什么卡、跑多久*。

---

## 3 第 1 层：Ampere 主链路（P0，约 2 小时）

### 3.1 从调用点倒着读，别顺着文件读

`$ROOT\1-...\flashattention-t\ampere\csrc\flash_attn\src\flash_fwd_kernel.h`（83 KB，**只跳读**）

| 行 | 看什么 |
|---|---|
| 19–20 | `#include "softmax_mma.h"` —— 一切的入口 |
| 324–330 | `#if USE_MMA_SOFTMAX` → 构造 `MmaSoftmax<AccSTraits, AccOTraits, ...> softmax(...)` |
| 422–430 | 主循环里 `softmax.softmax_rescale_o<Is_first, Check_inf>(acc_s, acc_o, ...)` —— **替换掉原生 `scale_apply_exp2` + `reduce_max` + `rescale_o` 那一坨** |
| 571 | 收尾处的第三处 |

> 关键认知：FA-T 不是新写一个 kernel，而是**把 softmax 那一段整体替换成一个模板类**，开关就是 `USE_MMA_SOFTMAX`。

### 3.2 `softmax_mma.h`（577 行，全文心脏）

分四段读，不要一次读完：

| 行 | 内容 | 读的时候要抓到 |
|---|---|---|
| 42–98 | `thread_reduce_` / `quad_allreduce_` / `reduce_max` / `reduce_sum`，以及 **93 行 `__reduce_max_sync`** | 这就是论文说的 **REDUX** 指令；m\* 的 warp 归约只有这一条，比原生多次 `SHFL` 便宜 |
| **100–137** | `gen_HMMA_scale_frag_B`（`lane_id % 9`、`(lane_id-4) % 9`）和 `gen_HMMA_horizontal_reduce_frag_B` | **这就是论文 §3 的"操作数取值分配"落到代码的样子**：Cayley 距离最小的那组解被离线搜出来，硬编码成两个模 9 的判断 |
| 244–312 | `reduce_mma_max_offset_pred` + `RowTensorIdxLayout` 等 traits | **16 行代理最大值 m\***：`MMA_M` 就是 16，归约在 MMA 的 M 维上做（注意 313 行注释里作者自己写了 TODO "horizontal ilp ratio needs a scan"） |
| **313–470** | `softmax_rescale_o`：先 `reduce_mma_max_offset_pred` → 再按模式做 `scale_apply_exp2` → 再 `reduce_sum`；`else` 分支是"非首轮"，做逐行 `scores_scale` 和 `acc_o` 重缩放 | 论文 §4 的算法 1 在这里；**`LOOP1_*`/`LOOP2_*` 两套独立开关**分别控制"首轮 S 缩放"和"非首轮 S 缩放"用哪种实现 |

**必须能回答**：*m\* 是什么？* → 不是逐行 max，是 16 行 tile 内的 max，靠 `__reduce_max_sync` 在 warp 内广播，代价 1 条 REDUX。
*为什么代码里是 `% 9`？* → 因为 HMMA.1688 的 B 片段在 32 个 lane 上按 9 取模分布，只有 lane ≡ 0 (mod 9) 需要填 α，正好对应 `d_C(σ)=1` 的那组最优赋值。

### 3.3 三个原语文件（各 20–30 分钟，结构同构，读一个就能推另外两个）

- `softmax_mma_acc_s_rescale.h`（388 行）
  4 个 `scale_apply_exp2` 重载（43 / 207 / 311 / 369 行），3 处 `SM80_16x8x8_F32TF32TF32F32_TN`（59 / 223 / 327 行）。
  **这就是论文的 ILP 水平切/垂直切**：`AccSScaleExp2Mode::{MMA_ONLY, SIMT_ONLY, MMA_ILP_VERT, MMA_ILP_HORI}` 四个枚举对应四条路径，`accSScale_tensor_ratio` 就是"切多少给张量单元"。
- `softmax_mma_acc_o_rescale.cuh`（308 行）
  `rescale_acc_o` 四个重载（43 / 120 / 208 / 306 行）。注意参数 `LayoutRowSumOrPartialMmaSum::rank == 3` 的 `is_partial` 分支——这是"部分归约结果留在 2×2×MMA_M 张量里"的写法。
- `softmax_add.cuh`（267 行）
  162 / 191 / 246 行三处 `SM80_16x8x8`。看 `reduce_add`（85 / 117 / 233 行）如何用 `mma_unpack` 把两个相邻 N 列累加进 `reduced_tensor`——**目的只有一个：把 quad 内的 4 个线程的加法折进 MMA，省掉 `__shfl` 同步**。

### 3.4 ★ 四个 bench 配置（20 分钟，最有"含金量"的一页）

`$ROOT\1-...\ampere\cxx-tests\fwd_bench\benches\` 下四个文件，每个都是**同一份 kernel 的不同编译期配置**：

| 配置 | LOOP1 模式 / ratio | LOOP2 模式 / ratio | 二叉树 max |
|---|---|---|---|
| `hdim64-noncausal` | ILP_HORI / **12** | ILP_HORI / 4 | 1 |
| `hdim64-causal` | ILP_HORI / 2 | ILP_HORI / 2 | 1 |
| `hdim128-noncausal` | ILP_HORI / 4 | ILP_HORI / 4 | 1 |
| `hdim128-causal` | ILP_HORI / 2 | **ILP_VERT / 4** | 0 |

配套常量（同一文件顶部）：`total_tokens = 16384`、`hid_dim = 2048`、`seqlens = {128,256,512,…,16384}`、`num_heads = hid_dim / head_dim`。

**必须能回答**：*论文说"水平切大约 1:1 最好"，代码里怎么是 2/4/12？* → ratio 是**张量化 fragment 的个数**，不是百分比；1:1 是等效效果的说法，具体值随 head dim 和 causal 扫出来的。四个配置四套值，正说明这是经验扫描而非解析解。

---

## 4 第 2 层：Hopper TLP（P2，1–2 小时）

| 文件 | 行 | 看什么 |
|---|---|---|
| `hopper/custom_meta.cuh` | **399–460**：`FlashFwdSharedWGMMAFaddReduceBLayout` + `init_smem_fadd_reduce_B` | **B 片段从寄存器搬到 shared memory**——这是 WGMMA 与 HMMA 最大的实现差异，也是论文 §3.3 说的"caveat: B must be in shared memory" |
| 同上 | **527**：`GMMA::MMA_64x8x8_F32TF32TF32_RS_TN` | 论文里的 `HGMMA.64x8x8.F32.TF32` 本尊 |
| `hopper/softmax_wgmma_reduce.cuh` | 全部 376 | 只有行求和的张量版本；对照 Ampere 同名文件能看出哪些能力在 Hopper 上被**主动放弃**了 |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | **1041–1250**（`mma_wgmma_reduce`） | TLP 的落点：`smem_wgmma_fadd_reduce_b` 初始化 → 把 reduce 的 WGMMA 塞进 QKᵀ/PV 批次 → 靠 `mbarrier` 与其他 warpgroup 的向量重缩放并行 |

**必须能回答**：*为什么 H100 上只张量化了行求和？* → 因为 S/O 重缩放的张量化会让 `acc_s/acc_o` 的寄存器依赖侵入 WGMMA 的累加器，`nvcc` 会在每条指令后插 wait barrier 把它们串行化；行求和是叶子阶段、不引入跨阶段依赖，所以能安全并进批次。代码证据：Hopper 侧**只有** `softmax_wgmma_reduce.cuh`，没有 `..._acc_s_rescale` 的 WGMMA 版本。

---

## 5 第 3 层：实验 harness（P3，30 分钟，为了答"数是怎么来的"）

- `1-.../ampere/cxx-tests/fwd_bench/CMakeLists.txt`
  → **同一个目录编译出两个可执行文件**：`fp16-fwd-bench`（FA-T）和 `fp16-fwd-bench-orig`（FA2）。基线与本方法共用同一套 CUTE、同一份编译选项——**这是"对比公平"最硬的证据**。
- `1-.../ampere/cxx-tests/custom_api/flash_api_custom.cuh`（25 KB）
  → `loop_bench_hdim{64,128}_c{0,1}` 这些函数在里面，定义了每个配置跑哪些 (seqlen, batch) 组合并输出 CSV。
- `1-.../plot/plot.py` **35–56 行**
  → 两个 FLOP 口径：`calc_attention_flops_gemm_only` 和 `calc_attention_flops_full`（后者把 FFMA/FADD/FMUL 也算上）。**TFLOPS = flops / 时间**。被问"你们的 TFLOPS 怎么算的、算不算 softmax"就用这两行回答。
- `2-.../prec_bench/tensor_gen.py` 第 30 行 `OUTLIER_BERNOULLI_PROB = 0.001`
  → 输入分布 `N(0,1) + N(0,τ²)·Bernoulli(1/1000)` 的实现；`base_variance`/`outlier_variance` 就是论文的 τ²。
- `2-.../prec_bench/runner.py` **15–62 行**
  → 四种 variant 的对照表：`FP16_MATH` / `FP16_FA` / `FP16_FULLMMA`（还有被注释掉的 FULLSIMT/ILPH/ILPV）。

> ⚠️ **一个真实的坑**：`runner.py` 第 23–35 行把 venv 路径**硬编码成作者机器的** `/home/david/workspace/...`。别人复现必须改这里，README 没提。组会上如果有人问"你们工件能直接跑吗"，这是最诚实的答案之一。

---

## 6 不用读的（能省你 5 小时）

| 路径 | 为什么不读 |
|---|---|
| `1-.../flashattention-t/ampere/csrc/cutlass/` | 8000+ 文件的上游 CUTLASS，`SM80_16x8x8` 的定义可以查到就够 |
| `hopper/cutlass/` | 同上 |
| `.../src/flash_bwd_*.h`、`flash_bwd_kernel.h`（49 KB） | 本文只做 **forward**，反向没改 |
| `.../src/flash_fwd_hdim*_*.cu`（每个 ~480 B） | 模板实例化空壳，`generate_kernels.py` 自动生成 |
| `.../src/mask.h`、`rotary.h`、`paged_kv.h`、`alibi.h` | 与本文贡献无关的既有功能 |
| `hopper/benchmark_*.py`、`test_*.py` | 上游 FA3 自带脚本，工件不用 |

---

## 7 符号速查表（贴在显示器上）

| 代码符号 | 论文概念 |
|---|---|
| `USE_MMA_SOFTMAX` | 总开关：启用 MmaSoftmax 替换原生 softmax |
| `MmaSoftmax` / `softmax_rescale_o` | 算法 1 的一次迭代（α 缩放 + exp + 行和） |
| `reduce_mma_max_offset_pred` + `warpmax_offset` | 16 行代理最大值 m\* |
| `__reduce_max_sync`（softmax_mma.h:93） | REDUX warp 归约指令 |
| `gen_HMMA_scale_frag_B` / `..._horizontal_reduce_frag_B` | 操作数 B 取值分配（Cayley 距离最优解） |
| `SM80_16x8x8_F32TF32TF32F32_TN` | `HMMA.1688.F32.TF32` |
| `MMA_64x8x8_F32TF32TF32_RS_TN` | `HGMMA.64x8x8.F32.TF32` |
| `AccSScaleExp2Mode::{MMA_ONLY,SIMT_ONLY,MMA_ILP_VERT,MMA_ILP_HORI}` | §5 的四种调度：全张量 / 全向量 / 垂直切 / 水平切 |
| `LOOP1_*` / `LOOP2_*` | 首轮迭代 / 非首轮迭代（两个独立调参点） |
| `accSScale_tensor_ratio` | 水平切时给张量单元的 fragment 数 |
| `smem_wgmma_fadd_reduce_b` | Hopper 上 reduce 用的 B 片段（必须在 shared memory） |

---

## 8 答辩防守清单（每题都给了代码位置）

| 可能的提问 | 一句话回答 | 证据 |
|---|---|---|
| m\* 会不会太粗，把 exp 压没？ | m\* 只比真 max 大一点点（同 16 行内），全下溢需要**整行同时**下溢，在尖峰分布下概率可忽略；代码里 `Check_inf` 分支还允许退回逐行 | `softmax_mma.h` 313–400 |
| 置换 σ 的开销到底多大？ | 最优解下 `d_C(σ)=1`，即一次 swap；代码把它固化成一个模 9 判断，**运行期零搜索** | `softmax_mma.h` 100–137 |
| 为什么 ratio 是 2/4/12 而不是理论最优？ | 是扫描出来的经验值，每个 head dim × causal 组合一套 | `benches/*.cu` 四个文件 |
| 全张量化（AllTensor）为什么反而慢？ | 代码里就有 `MMA_ONLY` 这一档可直接编出来对比；swap 开销换不来吞吐，因为 A100 的 HMMA 有效吞吐 ≈ 向量单元 | `AccSScaleExp2Mode::MMA_ONLY` |
| H100 为什么只做行求和？ | nvcc 会因累加器寄存器依赖把 WGMMA 串行化；行求和是 leaf，安全 | 只有 `softmax_wgmma_reduce.cuh`，无 acc_s/o 版 |
| 精度为什么没掉？ | m\* ≥ m 保证不溢出；精度瓶颈是 TF32 重利用而非算法；TLP 版根本没用 m\* | `2-.../prec_bench/runner.py` 四种 variant |
| 吞吐数字可信吗？ | 基线在同一棵树里编译（`fp16-fwd-bench` vs `-orig`），同一套 CUTE 和编译选项 | `fwd_bench/CMakeLists.txt` |
| TFLOPS 怎么算的？ | 两套口径，`full` 把 FFMA/FADD/FMUL 都算进去 | `plot/plot.py` 39–56 |
| 工件能一键复现吗？ | 不能一键，但有三套脚本；需要 A100 80GB + H100 80GB、CUDA 12.8/12.9；**且 `runner.py` 里 venv 路径是作者机器的，得手改** | `2-.../prec_bench/runner.py` 23–35 |
| 哪些结果不在工件里？ | Fig.9、Fig.10、Table 1、Orin、HumanEval | `$ROOT/README.md` §1 |

---

## 9 三天阅读计划（每天 1.5 小时）

| 时间 | 任务 | 产出（自己写 3–5 行笔记） |
|---|---|---|
| 第 1 天 | 第 0 层 + `softmax_mma.h` 的 100–137 和 313–400 | 能画出一张"一次迭代里 REDUX → 缩放 → exp → 行和"的时序草图 |
| 第 2 天 | `softmax_mma_acc_s_rescale.h` + `softmax_add.cuh` + 四个 `benches/*.cu` | 能解释四种 `AccSScaleExp2Mode` 和那张 ratio 表 |
| 第 3 天 | Hopper 三个文件 + `plot.py` / `runner.py` | 能回答"为什么 H100 只搬行求和""TFLOPS 怎么算" |

> 如果只有 1 小时：只读 **`softmax_mma.h` 100–137 行 + 313–400 行**，加上四个 `benches/*.cu` 的 define 段。这两处覆盖了论文 §3、§4、§5 的全部可执行内容。
