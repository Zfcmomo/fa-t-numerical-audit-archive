#!/usr/bin/env python3
"""生成 tensor_ratio 扫描工程（纯增量，不修改原工件任何文件）。

核心约束：两个 hdim 的合法范围不同
    MMA_N = CtaN / 8        （mask_mma.h:114 断言 MMA_N*8 == CTA_N）
    hdim64 : bench_fwd_fp16<..., 128, 128> -> MMA_N = 16
    hdim128: bench_fwd_fp16<..., 128,  64> -> MMA_N =  8
r 超过 MMA_N 后 `mma_n_idx < tensor_ratio` 恒真，代码完全相同。不按各自量程生成，
就会把重复点当成"平台"来解释。

注入到生成副本里的三样东西
--------------------------
1. `at::manual_seed(1234)` —— 所有变体看到同一份 Q/K/V，输出才可比；
2. **位置敏感指纹** —— `Σ out_i·(i mod 4096 + 1)`。注意不能用 `Σ|out|` 或 `max|out|`
   做正确性判据：它们是置换不变量，`[1,2,3]` 与 `[3,2,1]` 得分完全相同；
3. **可选逐元素落盘**（`FA_DUMP_DIR`）—— 只有它才能给出逐元素误差；
   指纹只能查确定性，不能代替正确性。

用法
    python gen_sweep_project.py --artifact <root> --out <dir> [--dry-run] [--dump-seqlen 4096]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HEAD_DIMS = (64, 128)
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)

RE_R1 = re.compile(r"^(#define\s+LOOP1_ACCS_ILP_HORI_RATIO[ \t]+)(\d+)[ \t]*$", re.M)
RE_R2 = re.compile(r"^(#define\s+LOOP2_ACCS_ILP_HORI_RATIO[ \t]+)(\d+)[ \t]*$", re.M)
RE_TILE = re.compile(r"bench_fwd_fp16<[^,<]+,\s*[^,<]+,\s*(\d+),\s*(\d+)>")


class PatchError(RuntimeError):
    pass


def _sub_once(pattern: re.Pattern[str], text: str, value: int, what: str) -> str:
    hits = pattern.findall(text)
    if len(hits) != 1:
        raise PatchError(f"{what}: 期望恰好 1 处命中，实际 {len(hits)} 处")
    return pattern.sub(lambda m: f"{m.group(1)}{value}", text)


def parse_mma_n(src: str, hdim: int) -> tuple[int, int]:
    m = RE_TILE.search(src)
    if not m:
        raise PatchError(f"hdim{hdim}: 找不到 bench_fwd_fp16<..., CtaM, CtaN> 调用")
    cta_m, cta_n = int(m.group(1)), int(m.group(2))
    if cta_n % 8:
        raise PatchError(f"hdim{hdim}: CtaN={cta_n} 不是 8 的倍数")
    return cta_m, cta_n // 8


def variant_pairs(mma_n: int) -> list[tuple[int, int]]:
    def q(f: float) -> int:
        return int(round(f * mma_n))

    pairs = [(q(f), q(f)) for f in FRACTIONS]
    pairs += [(q(f), q(0.5)) for f in FRACTIONS]
    pairs += [(q(0.75), q(f)) for f in FRACTIONS]
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for p in pairs:
        if p[0] > mma_n or p[1] > mma_n:
            raise PatchError(f"变体 {p} 超出 MMA_N={mma_n}")
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


MAIN_TEMPLATE = """\
// 自动生成：变体 {tag}（hdim{hdim}, R1={r1}, R2={r2}, MMA_N={mma_n}）
#include <cstdio>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

std::tuple<std::vector<std::string>, std::vector<std::vector<std::string>>> loop_bench_hdim{hdim}_c0();

int main(int argc, char** argv) {{
  auto [header, data] = loop_bench_hdim{hdim}_c0();
  const char* path = (argc > 1) ? argv[1] : "{tag}.csv";
  std::ofstream f(path);
  if (!f) {{ std::fprintf(stderr, "无法写入 %s\\n", path); return 1; }}
  f << "DataType,Comment,batchsize,nheads,seqlen,headdim,is_causal,time_ms\\n";
  for (auto const& r : data) {{
    for (size_t i = 0; i < r.size(); ++i) f << (i ? "," : "") << r[i];
    f << "\\n";
  }}
  std::fprintf(stderr, "[{tag}] rows=%zu -> %s\\n", data.size(), path);
  return 0;
}}
"""

# cmakePrologue.cmake:35 在未定义 CMAKE_CUDA_ARCHITECTURES 时直接 FATAL_ERROR，
# 所以必须在 include 之前给出默认值。
CMAKE_HEADER = """\
cmake_minimum_required(VERSION 3.21)

# 必须在 include(cmakePrologue) 之前设置，否则 FATAL_ERROR
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to build for")
endif()

set(VENV_NAME ".venv" CACHE STRING "Name of the virtual environment")
set(PROJ_NAME "ratio_sweep")
set(CMAKE_UTILS_DIR "${CMAKE_CURRENT_LIST_DIR}/../cmake")

include(${CMAKE_UTILS_DIR}/cmakePrologue.cmake)
include(${CMAKE_UTILS_DIR}/utilFuncs.cmake)
project(${PROJ_NAME} LANGUAGES CXX CUDA)
include(${CMAKE_UTILS_DIR}/flashVenv.cmake)

# 一个变体一个可执行文件；每个 exe 只含一个 hdim（两个 hdim 量程不同）。
function(add_ratio_variant tag src main_src)
  add_executable(${tag} ${main_src} ${src})
  target_compile_options(${tag} PRIVATE --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math)
  target_include_directories(${tag} PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(${tag} PRIVATE ${TORCH_LIBRARIES})
  target_include_directories(${tag} PRIVATE ${CUTLASS_INCLUDE_DIR})
  target_include_directories(${tag} PRIVATE ${CSRC_FLASH_ATTN_SRC_DIR})
  target_include_directories(${tag} PRIVATE ${CUSTOM_API_DIR})
endfunction()

"""

SEED_ANCHOR = "  auto q_tensor = at::rand("
SEED_INJECT = (
    "  // [generated] 固定种子：所有变体必须看到同一份 Q/K/V，输出才可比\n"
    "  at::manual_seed(1234);\n"
    "  // [generated] 迭代次数可由环境变量覆盖（穿插复测用较少迭代，节省墙钟）\n"
    "  if (const char* s = std::getenv(\"FA_ITER\")) iter = std::atoi(s);\n"
    "  if (const char* s = std::getenv(\"FA_WARMUP\")) warmup = std::atoi(s);\n"
)

FP_ANCHOR = "  return avg_time_ms;"


def fp_inject() -> str:
    """注入指纹 + 落盘 + 独立正确性实验。

    落盘形状由**运行期**环境变量 FA_DUMP_SEQLEN 决定，不编译进代码：
    编译期常量 + 运行期参数不一致，正是上一版"实际检查的可能不是你以为的形状"的来源。
    """
    return """\
  // [generated] 位置敏感指纹。Σ|out| 与 max|out| 是置换不变量，抓不到位置错，
  // 所以加一项带索引权重的和。指纹只用于确定性/异常检查，不能代替逐元素误差。
  {
    auto of = out.to(at::kFloat).contiguous().cpu();
    const float* p = of.data_ptr<float>();
    long n = (long)of.numel();
    double fp = 0.0, asum = 0.0, mx = 0.0;
    for (long i = 0; i < n; ++i) {
      double v = (double)p[i];
      fp += v * (double)(i % 4096 + 1);
      asum += std::abs(v);
      if (std::abs(v) > mx) mx = std::abs(v);
    }
    std::fprintf(stderr,
                 "FINGERPRINT headdim=%d seqlen=%d numel=%ld fp=%.17e absum=%.17e absmax=%.17e\\n",
                 int(HeadDim), seqlen, n, fp, asum, mx);
  }

  // 落盘目标形状由运行期环境变量给定（0/未设 = 不落盘）
  int dump_target = 0;
  if (const char* s = std::getenv("FA_DUMP_SEQLEN")) dump_target = std::atoi(s);

  // [generated] 逐元素落盘（正确性判据只能来自逐元素比较）
  if (const char* dump_dir = std::getenv("FA_DUMP_DIR")) {
    if (dump_target != 0 && seqlen == dump_target) {
      auto of = out.to(at::kFloat).contiguous().cpu();
      std::string base = std::string(dump_dir) + "/out_h" + std::to_string(int(HeadDim)) +
                         "_s" + std::to_string(seqlen);
      if (FILE* fp = std::fopen((base + ".bin").c_str(), "wb")) {
        std::fwrite(of.data_ptr<float>(), sizeof(float), of.numel(), fp);
        std::fclose(fp);
      }
      if (std::getenv("FA_DUMP_QKV")) {
        auto save = [&](const at::Tensor& t, const char* nm) {
          auto f32 = t.to(at::kFloat).contiguous().cpu();
          if (FILE* f2 = std::fopen((base + "_" + nm + ".bin").c_str(), "wb")) {
            std::fwrite(f32.data_ptr<float>(), sizeof(float), f32.numel(), f2);
            std::fclose(f2);
          }
        };
        save(q_tensor, "q"); save(k_tensor, "k"); save(v_tensor, "v");
      }
      std::fprintf(stderr, "DUMP base=%s numel=%ld\\n", base.c_str(), (long)of.numel());
    }
  }

  // [generated] 独立正确性实验：randn 输入 + 1/sqrt(d) 缩放，与计时路径完全分离。
  // 计时路径沿用原 bench 的 at::rand（[0,1) 均匀）以复现既有数据；
  // 正确性路径用更接近真实 attention 的分布，避免"退化输入让容差失去意义"。
  if (std::getenv("FA_CORRECTNESS") && std::getenv("FA_DUMP_DIR")) {
    if (dump_target != 0 && seqlen == dump_target) {
      const float sc = 1.0f / std::sqrt((float)HeadDim);
      auto opt_half = at::TensorOptions().dtype(at::kHalf).device(at::kCUDA);
      auto qc = at::randn({batch_size, seqlen, num_heads, HeadDim}, opt_half);
      auto kc = at::randn({batch_size, seqlen, num_heads, HeadDim}, opt_half);
      auto vc = at::randn({batch_size, seqlen, num_heads, HeadDim}, opt_half);
      auto oc = at::zeros({batch_size, seqlen, num_heads, HeadDim}, opt_half);
      c10::optional<at::Tensor> oc_opt = oc;
      c10::optional<at::Tensor> alibi_null_opt2 = c10::nullopt;
      custom_mha_fwd_noncausal<cute::half_t, HeadDim, cta_m, cta_n, 4>(
        qc, kc, vc, oc_opt, alibi_null_opt2,
        0.0, sc, -1, -1, 0.0, false, c10::nullopt, 0);
      const std::string base = std::string(std::getenv("FA_DUMP_DIR")) + "/ref_h" +
                               std::to_string(int(HeadDim)) + "_s" + std::to_string(seqlen);
      auto dump = [&](const at::Tensor& t, const std::string& nm) {
        auto f32 = t.to(at::kFloat).contiguous().cpu();
        if (FILE* f2 = std::fopen((base + "_" + nm + ".bin").c_str(), "wb")) {
          std::fwrite(f32.data_ptr<float>(), sizeof(float), f32.numel(), f2);
          std::fclose(f2);
        }
      };
      dump(qc, "q"); dump(kc, "k"); dump(vc, "v"); dump(oc, "out");
      std::fprintf(stderr, "CORRECTNESS base=%s scale=%.8f\\n", base.c_str(), sc);
    }
  }
"""


def build_core(src: str) -> str:
    if src.count(SEED_ANCHOR) != 1:
        raise PatchError(f"core.cuh: 种子注入点命中 {src.count(SEED_ANCHOR)} 次（期望 1）")
    if src.count(FP_ANCHOR) != 1:
        raise PatchError(f"core.cuh: 指纹注入点命中 {src.count(FP_ANCHOR)} 次（期望 1）")
    out = src.replace("#pragma once",
                      "#pragma once\n\n#include <cstdio>\n#include <cstdlib>\n#include <cmath>\n#include <string>", 1)
    out = out.replace(SEED_ANCHOR, SEED_INJECT + SEED_ANCHOR, 1)
    out = out.replace(FP_ANCHOR, fp_inject() + FP_ANCHOR, 1)
    for marker in ("[generated] 固定种子", "[generated] 位置敏感指纹",
                   "[generated] 逐元素落盘", "[generated] 独立正确性实验"):
        if marker not in out:
            raise PatchError(f"core.cuh: 注入后缺少标记 {marker}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("fwd_bench_sweep"))
    ap.add_argument("--subset", action="store_true",
                    help="只生成 6 个变体（每 hdim 的 (0,0)、发布默认、(MMA_N,MMA_N)）用于试运行")
    ap.add_argument("--pairs", type=str, default=None,
                    help="自定义配置列表，如 '8:4,10:4,12:4'；给了就不再按网格生成")
    ap.add_argument("--hdims", type=str, default=None,
                    help="限定 head dim，如 '64'；默认两个都做")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hdims = tuple(int(x) for x in args.hdims.split(",")) if args.hdims else HEAD_DIMS
    custom: list[tuple[int, int]] | None = None
    if args.pairs:
        custom = []
        for item in args.pairs.split(","):
            a, b = item.strip().split(":")
            custom.append((int(a), int(b)))

    ampere = args.artifact / "1-figure8-main-results" / "flashattention-t" / "ampere"
    bench_dir = ampere / "cxx-tests" / "fwd_bench" / "benches"
    if not bench_dir.is_dir():
        raise SystemExit(f"找不到 bench 目录: {bench_dir}")

    srcs = {d: (bench_dir / f"hdim{d}-noncausal.cu").read_text(encoding="utf-8") for d in hdims}
    mma_n = {}
    defaults = {}
    for d in hdims:
        cta_m, n = parse_mma_n(srcs[d], d)
        mma_n[d] = n
        cur1 = int(re.search(r"LOOP1_ACCS_ILP_HORI_RATIO\s+(\d+)", srcs[d]).group(1))   # type: ignore[union-attr]
        cur2 = int(re.search(r"LOOP2_ACCS_ILP_HORI_RATIO\s+(\d+)", srcs[d]).group(1))   # type: ignore[union-attr]
        defaults[d] = (cur1, cur2)
        print(f"  hdim{d}: CtaM={cta_m} CtaN={n * 8} -> MMA_N={n}; 源默认 ({cur1},{cur2})"
              f" = 归一化 ({cur1 / n:.2f},{cur2 / n:.2f})")

    rows: list[str] = []
    cmake_body: list[str] = []
    total = 0
    for d in hdims:
        if custom is not None:
            pairs = sorted(set(custom))
            for p in pairs:
                if p[0] > mma_n[d] or p[1] > mma_n[d]:
                    raise SystemExit(f"配置 {p} 超出 hdim{d} 的 MMA_N={mma_n[d]}")
        elif args.subset:
            # 只取三个有代表性的点：纯向量基线、发布默认、全张量化
            pairs = sorted({(0, 0), defaults[d], (mma_n[d], mma_n[d])})
        else:
            pairs = variant_pairs(mma_n[d])
        total += len(pairs)
        print(f"  hdim{d}: {len(pairs)} 个唯一变体 {'[custom]' if custom is not None else ('[subset]' if args.subset else '')}")
        if args.dry_run:
            continue
        out_b = args.out / "benches"
        out_b.mkdir(parents=True, exist_ok=True)

        # 每次都重写 core.cuh 并校验：沿用旧输出目录时必须保证注入存在
        core_text = build_core((bench_dir / "core.cuh").read_text(encoding="utf-8"))
        (out_b / "core.cuh").write_text(core_text, encoding="utf-8")

        for r1, r2 in pairs:
            tag = f"bench-h{d}-r{r1}-r{r2}"
            text = _sub_once(RE_R1, srcs[d], r1, "LOOP1 ratio")
            text = _sub_once(RE_R2, text, r2, "LOOP2 ratio")
            text = text.replace('std::string("fa-t")',
                                f'std::string("h{d}_r{r1}-{r2}_f{r1 / mma_n[d]:.2f}-{r2 / mma_n[d]:.2f}")')
            got = (int(re.search(r"LOOP1_ACCS_ILP_HORI_RATIO\s+(\d+)", text).group(1)),   # type: ignore[union-attr]
                   int(re.search(r"LOOP2_ACCS_ILP_HORI_RATIO\s+(\d+)", text).group(1)))   # type: ignore[union-attr]
            if got != (r1, r2):
                raise PatchError(f"{tag}: 回读不一致 {got}")
            src_name = f"benches/hdim{d}-noncausal-r{r1}-r{r2}.cu"
            (args.out / src_name).write_text(text, encoding="utf-8")

            main_name = f"main-{tag}.cu"
            (args.out / main_name).write_text(
                MAIN_TEMPLATE.format(tag=tag, hdim=d, r1=r1, r2=r2, mma_n=mma_n[d]), encoding="utf-8")
            cmake_body.append(f"add_ratio_variant({tag} {src_name} {main_name})\n")
            rows.append(f"{tag} {d} {r1} {r2} {mma_n[d]} {r1 / mma_n[d]:.3f} {r2 / mma_n[d]:.3f}")

    if not args.dry_run:
        (args.out / "CMakeLists.txt").write_text(CMAKE_HEADER + "\n".join(cmake_body), encoding="utf-8")
        (args.out / "variants.txt").write_text(
            "# tag hdim r1 r2 mma_n frac1 frac2\n" + "\n".join(rows) + "\n", encoding="utf-8")
        print(f"\n已生成 {len(cmake_body)} 个可执行目标（唯一变体 {total}）")
        print("落盘形状由运行期 FA_DUMP_SEQLEN 指定，编译期不含该常量。")
        print("\n  cmake -S . -B build -DVENV_NAME=<venv> -DCMAKE_CUDA_ARCHITECTURES=80")
        print("  cmake --build build -j8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
