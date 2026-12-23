#pragma once

// 反例专用 harness：与计时 harness 分离，避免污染已有证据目录。
// 设计要点（对应路线文档 §11.2 正确性闸门）：
//   1. Q/K/V 从**同一份二进制文件**载入，所有变体看到逐位相同的输入；
//   2. 同时落盘 out 与 softmax_lse（LSE 是“有限但错误”类故障的重要证据）；
//   3. 不用 Σ|O| / max|O| 这类置换不变量做判据 —— 这里只负责导出原始张量，
//      判据在 Python 侧做逐元素、逐行检查；
//   4. 缺失输出即失败：任何一步失败都以非 0 退出码结束。

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fstream>
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <torch/nn/functional.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cute/tensor.hpp>

#include <flash_fwd_launch_template.h>
#include <flash_api_custom.cuh>
#include <custom_meta.cuh>

using namespace cute;

namespace inv {

inline void die(const char* msg) {
  std::fprintf(stderr, "[inv] FATAL: %s\n", msg);
  std::exit(2);
}

inline at::Tensor load_half(const char* path, int64_t b, int64_t s, int64_t h, int64_t d) {
  auto cpu = at::empty({b, s, h, d}, at::TensorOptions().dtype(at::kHalf));
  const int64_t nbytes = cpu.numel() * sizeof(at::Half);
  std::ifstream f(path, std::ios::binary);
  if (!f) die(path);
  f.read(reinterpret_cast<char*>(cpu.data_ptr()), nbytes);
  if (!f || f.gcount() != nbytes) {
    std::fprintf(stderr, "[inv] FATAL: short read %s (%lld / %lld bytes)\n",
                 path, (long long)f.gcount(), (long long)nbytes);
    std::exit(2);
  }
  return cpu.to(at::kCUDA, /*non_blocking=*/false).contiguous();
}

inline void dump_f32(const at::Tensor& t, const char* path) {
  auto cpu = t.to(at::kFloat).contiguous().cpu();
  FILE* fp = std::fopen(path, "wb");
  if (!fp) die(path);
  const size_t n = (size_t)cpu.numel();
  if (std::fwrite(cpu.data_ptr<float>(), sizeof(float), n, fp) != n) die("short write");
  std::fclose(fp);
  std::fprintf(stderr, "[inv] wrote %s (%zu floats)\n", path, n);
}

// 主流程：从文件读 Q/K/V -> 跑一次非因果前向 -> 导出 out 与 lse
template <int HeadDim, int cta_m, int cta_n, int NWarps>
int run(const char* qpath, const char* kpath, const char* vpath,
        int64_t b, int64_t s, int64_t h, float softmax_scale,
        const char* outpath, const char* lsepath) {
  at::manual_seed(1234);
  at::cuda::CUDAGuard guard(at::Device(at::kCUDA, 0));

  auto q = load_half(qpath, b, s, h, HeadDim);
  auto k = load_half(kpath, b, s, h, HeadDim);
  auto v = load_half(vpath, b, s, h, HeadDim);

  auto out = at::zeros({b, s, h, HeadDim}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  c10::optional<at::Tensor> out_opt = out;
  c10::optional<at::Tensor> alibi_null = c10::nullopt;

  // 一次调用即可；不做 warmup 循环，避免把“多次迭代后的结果”当单次输出
  auto res = custom_mha_fwd_noncausal<cute::half_t, HeadDim, cta_m, cta_n, NWarps>(
      q, k, v, out_opt, alibi_null,
      /*p_dropout=*/0.0,
      /*softmax_scale=*/softmax_scale,
      /*window_left=*/-1, /*window_right=*/-1,
      /*softcap=*/0.0,
      /*return_softmax=*/false,
      c10::nullopt,
      /*num_splits=*/0);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[inv] FATAL: cuda sync %s\n", cudaGetErrorString(err));
    return 3;
  }
  if (res.size() < 2) die("unexpected return size from custom_mha_fwd_noncausal");

  const at::Tensor& o = res[0];
  const at::Tensor& lse = res[1];

  std::fprintf(stderr,
               "[inv] cfg HeadDim=%d cta_m=%d cta_n=%d NWarps=%d scale=%.8f "
               "B=%lld S=%lld H=%lld  LOOP1_RATIO=%d LOOP2_RATIO=%d\n",
               HeadDim, cta_m, cta_n, NWarps, softmax_scale,
               (long long)b, (long long)s, (long long)h,
               (int)LOOP1_ACCS_ILP_HORI_RATIO, (int)LOOP2_ACCS_ILP_HORI_RATIO);
  std::fprintf(stderr, "[inv] out shape = %lld x %lld x %lld x %lld ; lse shape = %lld x %lld x %lld\n",
               (long long)o.size(0), (long long)o.size(1), (long long)o.size(2), (long long)o.size(3),
               (long long)lse.size(0), (long long)lse.size(1), (long long)lse.size(2));

  // 有限性快照：只是症状，不是判据（正确性判据在 Python 侧逐元素执行）
  {
    auto of = o.to(at::kFloat).cpu();
    auto lf = lse.to(at::kFloat).cpu();
    const float* p = of.data_ptr<float>();
    const float* lp = lf.data_ptr<float>();
    long n = (long)of.numel(), nl = (long)lf.numel();
    long nonfinite = 0, lse_nonfinite = 0, zero = 0;
    double asum = 0.0, mx = 0.0;
    for (long i = 0; i < n; ++i) {
      if (!std::isfinite((double)p[i])) ++nonfinite;
      if (p[i] == 0.0f) ++zero;
      asum += std::abs((double)p[i]);
      if (std::abs((double)p[i]) > mx) mx = std::abs((double)p[i]);
    }
    for (long i = 0; i < nl; ++i) if (!std::isfinite((double)lp[i])) ++lse_nonfinite;
    std::fprintf(stderr,
                 "[inv] out: numel=%ld nonfinite=%ld exact_zero=%ld absum=%.10e absmax=%.10e ; lse: numel=%ld nonfinite=%ld\n",
                 n, nonfinite, zero, asum, mx, nl, lse_nonfinite);
  }

  dump_f32(res[0], outpath);
  dump_f32(res[1], lsepath);
  return 0;
}

}  // namespace inv

// 每个变体的 .cu 提供该入口
int invariant_main(int argc, char** argv) {
  if (argc < 10) {
    std::fprintf(stderr,
                 "usage: %s <q.bin> <k.bin> <v.bin> <batch> <seqlen> <nheads> <scale> <out.bin> <lse.bin>\n",
                 argv[0]);
    return 2;
  }
  return inv::run<64, 128, 128, 4>(argv[1], argv[2], argv[3],
                                   std::atoll(argv[4]), std::atoll(argv[5]), std::atoll(argv[6]),
                                   (float)std::atof(argv[7]), argv[8], argv[9]);
}
