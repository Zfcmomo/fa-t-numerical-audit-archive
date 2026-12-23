#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>

#include <tuple>
#include <vector>

#include <ATen/ATen.h>
#include <torch/nn/functional.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>

#include <cute/tensor.hpp>

// Main entry point for the template "custom_mha_fwd"
// In this header "flash.h" is included, which provides Flash_fwd_params struct
#include <flash_fwd_launch_template.h>

#include <flash_api_custom.cuh>
#include <custom_meta.cuh>

using cutlass::round_up;
using namespace cute;


template <int HeadDim, bool IsCausal, int cta_m, int cta_n>
auto bench_fwd_fp16(
  int batch_size,
  int num_heads,
  int seqlen,
  int iter,
  int warmup
){
  // [generated] 固定种子：所有变体必须看到同一份 Q/K/V，输出才可比
  at::manual_seed(1234);
  // [generated] 迭代次数可由环境变量覆盖（穿插复测用较少迭代）
  if (const char* s = std::getenv("FA_ITER")) iter = std::atoi(s);
  if (const char* s = std::getenv("FA_WARMUP")) warmup = std::atoi(s);
  auto q_tensor = at::rand({batch_size, seqlen, num_heads, HeadDim}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  auto k_tensor = at::rand({batch_size, seqlen, num_heads, HeadDim}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  auto v_tensor = at::rand({batch_size, seqlen, num_heads, HeadDim}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  auto out = at::zeros({batch_size, seqlen, num_heads, HeadDim}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  c10::optional<at::Tensor> out_opt = out;
  c10::optional<at::Tensor> alibi_null_opt = c10::nullopt;

  int seqlen_q_rounded = round_up(seqlen, 128);
  int seqlen_k_rounded = round_up(seqlen, 128);

  auto f_run_causal = [&](){
    custom_mha_fwd_causal<cute::half_t, HeadDim, cta_m, cta_n, 4>(
      q_tensor,
      k_tensor,
      v_tensor,
      out_opt,
      alibi_null_opt,
      0.0,
      1.0,
      -1,
      -1,
      0.0,
      false,
      c10::nullopt,
      0
    );
  };

  auto f_run_noncausal = [&](){
    custom_mha_fwd_noncausal<cute::half_t, HeadDim, cta_m, cta_n, 4>(
      q_tensor,
      k_tensor,
      v_tensor,
      out_opt,
      alibi_null_opt,
      0.0,
      1.0,
      -1,
      -1,
      0.0,
      false,
      c10::nullopt,
      0
    );
  };

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  for (int i = 0; i < warmup; ++i) {
    if constexpr (IsCausal) {
      f_run_causal();
    } else {
      f_run_noncausal();
    }
  }
  
  cudaEventRecord(start);
  for (int iter_idx = 0; iter_idx < iter; ++iter_idx) {
    if constexpr (IsCausal) {
      f_run_causal();
    } else {
      f_run_noncausal();
    }
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float total_elapsed_time_ms;
  cudaEventElapsedTime(&total_elapsed_time_ms, start, stop);
  float avg_time_ms = total_elapsed_time_ms / iter;

  // [generated] 位置敏感指纹（Σ|out|/max|out| 是置换不变量，抓不到位置错）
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
                 "FINGERPRINT headdim=%d seqlen=%d numel=%ld fp=%.17e absum=%.17e absmax=%.17e\n",
                 int(HeadDim), seqlen, n, fp, asum, mx);
  }

  int dump_target = 0;
  if (const char* s = std::getenv("FA_DUMP_SEQLEN")) dump_target = std::atoi(s);

  // [generated] 逐元素落盘（形状由运行期环境变量决定，编译期不含该常量）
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
      std::fprintf(stderr, "DUMP base=%s numel=%ld\n", base.c_str(), (long)of.numel());
    }
  }

  // [generated] 独立正确性实验：randn + 1/sqrt(d)，与计时路径分离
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
      std::fprintf(stderr, "CORRECTNESS base=%s scale=%.8f\n", base.c_str(), sc);
    }
  }
  return avg_time_ms;
  

}
