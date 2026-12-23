#pragma once

#include <cmath>

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "namespace_config.h"
#include "utils.h"

#include "custom_meta.cuh"
#include "custom_numerical_limits.h"

// Per-row (exact) softmax-max switch. Off by default.
// Enabled by `#define USE_EXACT_ROW_MAX 1` in a variant .cu.
// When off, none of the code added by this patch is compiled.
#ifndef FLASH_EXACT_ROW_MAX
  #if defined(USE_EXACT_ROW_MAX) && USE_EXACT_ROW_MAX
    #define FLASH_EXACT_ROW_MAX 1
  #else
    #define FLASH_EXACT_ROW_MAX 0
  #endif
#endif

namespace FLASH_NAMESPACE {

#define USE_STATIC_FOR_EACH 1

#if USE_STATIC_FOR_EACH
#define FOR_START(i, r) for_each(make_int_sequence<r>{}, [&](auto i){
#define FOR_END() });
#else
#define FOR_START(i, r) for(int i = 0; i < r; ++i){
#define FOR_END() }
#endif

enum class AccSScaleExp2Mode {
  MMA_ILP_HORI,
  MMA_ILP_VERT,
  MMA_ONLY,
  SIMT_ONLY
};


// Per-sub-row-offset S scaling + exp2 (the "exact row max" variant).
//
// Differences from the shared-scalar-offset version:
//   1. the shift is each SUB-ROW's own max (first mode of RowTensorIdxLayout), not a
//      16-row shared value;
//   2. the SIMT branch subtracts the offset belonging to accumulator slot 0,1 (sub-row 0)
//      or slot 2,3 (sub-row 1);
//   3. the tensor branch fills the C fragment with two per-sub-row values instead of one
//      constant.
//
// C-fragment coordinate mapping (determined empirically by frag_probe.cu / frag_probe2.cu):
// mma_unpack feeds the C fragment's coordinates (0,0),(1,0),(0,1),(1,1) into MMA output
// slots 0..3, i.e. slot = i + 2*j; and the S path swaps accumulator slots 1 and 2 after the
// unpack to get back to accumulator order (see the temp/swap pair in MMA_ILP_HORI below).
// Combined, sub-row == first index of the C tensor, hence the fill below.
template <int tensor_ratio, bool simt_first, class AccSTraits, class RowTensorIdxLayout,
          bool Scale_max, class EngineAccS, class LayoutAccS,
          class EngineRowMax, class LayoutRowMax,
          class EngineScaleFrag, class LayoutScaleFrag>
CUTE_DEVICE void scale_apply_exp2_rowwise(
  Tensor<EngineAccS, LayoutAccS> & acc_s_tensor,              // (4, MMA_M, MMA_N)
  Tensor<EngineRowMax, LayoutRowMax> const& row_max_tensor,   // (2, MMA_M) exact per-row max
  float const& scale,
  Tensor<EngineScaleFrag, LayoutScaleFrag> const& scale_frag_B
){
  constexpr int MMA_M = AccSTraits::Acc_S_MMA_M;
  constexpr int MMA_N = AccSTraits::Acc_S_MMA_N;
  using MmaArchAtom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
  using MmaTraits = cute::MMA_Traits<MmaArchAtom>;

  auto audit_scale = cute::make_tensor<float>(cute::Shape<cute::_2>{});
  audit_scale(0) = scale_frag_B(0); audit_scale(1) = scale_frag_B(1);
#if AUDIT_ROUND_TF32
  for (int j=0;j<2;++j) {
    unsigned u=__float_as_uint(audit_scale(j));
    audit_scale(j)=__uint_as_float((u+0xfffu+((u>>13)&1u))&0xffffe000u);
  }
  for (int mi=0;mi<MMA_M;++mi) for (int ni=0;ni<MMA_N;++ni) {
    bool use_mma = simt_first ? ni >= MMA_N-tensor_ratio : ni < tensor_ratio;
    if (use_mma) for (int j=0;j<4;++j) {
      unsigned u=__float_as_uint(acc_s_tensor(j,mi,ni));
      acc_s_tensor(j,mi,ni)=__uint_as_float((u+0xfffu+((u>>13)&1u))&0xffffe000u);
    }
  }
#endif
  FOR_START(mma_m_idx, MMA_M)
    float ms[2];
    ms[0] = row_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx));
    ms[1] = row_max_tensor(RowTensorIdxLayout{}(Int<1>{}, mma_m_idx));
    ms[0] = (ms[0] == MASK_VALUE) ? 0.f : ms[0] * (Scale_max ? scale : float(M_LOG2E));
    ms[1] = (ms[1] == MASK_VALUE) ? 0.f : ms[1] * (Scale_max ? scale : float(M_LOG2E));

    auto max_frag_C = cute::make_tensor<float>(
      cute::make_layout(
        cute::make_shape(Int<2>{}, Int<2>{}),
        cute::GenColMajor{}
      )
    );
    max_frag_C(Int<0>{}, Int<0>{}) = -ms[0];
    max_frag_C(Int<0>{}, Int<1>{}) = -ms[0];
    max_frag_C(Int<1>{}, Int<0>{}) = -ms[1];
    max_frag_C(Int<1>{}, Int<1>{}) = -ms[1];

    FOR_START(mma_n_idx, MMA_N)
    if constexpr (simt_first) {
      if constexpr (mma_n_idx < MMA_N - tensor_ratio) {
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
      } else {
#ifndef FA_S_RESIDUAL
#define FA_S_RESIDUAL 0
#endif
#if FA_S_RESIDUAL
        auto audit_lo = cute::make_fragment_like(acc_s_tensor(_, mma_m_idx, mma_n_idx));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float audit_v = acc_s_tensor(q, mma_m_idx, mma_n_idx);
          audit_lo(q) = audit_v - __uint_as_float(__float_as_uint(audit_v) & 0xffffe000u);
        }
#endif
        mma_unpack(
          MmaTraits{},
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          audit_scale,
          max_frag_C
        );
#if FA_S_RESIDUAL
        mma_unpack(MmaTraits{}, acc_s_tensor(_, mma_m_idx, mma_n_idx),
                   audit_lo, audit_scale, acc_s_tensor(_, mma_m_idx, mma_n_idx));
#endif
        float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
      }
    } else {
      if constexpr (mma_n_idx < tensor_ratio) {
#ifndef FA_S_RESIDUAL
#define FA_S_RESIDUAL 0
#endif
#if FA_S_RESIDUAL
        auto audit_lo = cute::make_fragment_like(acc_s_tensor(_, mma_m_idx, mma_n_idx));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float audit_v = acc_s_tensor(q, mma_m_idx, mma_n_idx);
          audit_lo(q) = audit_v - __uint_as_float(__float_as_uint(audit_v) & 0xffffe000u);
        }
#endif
        mma_unpack(
          MmaTraits{},
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          audit_scale,
          max_frag_C
        );
#if FA_S_RESIDUAL
        mma_unpack(MmaTraits{}, acc_s_tensor(_, mma_m_idx, mma_n_idx),
                   audit_lo, audit_scale, acc_s_tensor(_, mma_m_idx, mma_n_idx));
#endif
        float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
      } else {
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
      }
    }
    FOR_END()
  FOR_END()
}

template <AccSScaleExp2Mode mode>
struct AccSScaleExp2;

template <>
struct AccSScaleExp2<AccSScaleExp2Mode::MMA_ILP_HORI> {
  template <int tensor_ratio, bool simt_first, class AccSTraits,
            class RowTensorIdxLayout, bool Scale_max = true, 
            class EngineAccS, class LayoutAccS,
            class EngineMmaMax, class LayoutMmaMax,
            class EngineScaleFrag, class LayoutScaleFrag>
  static CUTE_DEVICE void scale_apply_exp2(
    Tensor<EngineAccS, LayoutAccS> & acc_s_tensor, // expect acc_s in the original (4, MMA_M, MMA_N) layout
    Tensor<EngineMmaMax, LayoutMmaMax> const& mma_max_tensor, // (MMA_2M, MMA_M)
    float const& scale,
    Tensor<EngineScaleFrag, LayoutScaleFrag> const& scale_frag_B // (2,) scale fragment
  ){
    [[maybe_unused]] constexpr int MMA_2M = AccSTraits::Acc_S_MMA_2M;
    constexpr int MMA_M = AccSTraits::Acc_S_MMA_M;
    [[maybe_unused]] constexpr int MMA_2N = AccSTraits::Acc_S_MMA_2N;
    constexpr int MMA_N = AccSTraits::Acc_S_MMA_N;
    
    static_assert(cute::size<0>(LayoutAccS{}) == 4, "Unexpected Acc_S tensor size");
    static_assert(cute::size<1>(LayoutAccS{}) == MMA_M, "Unexpected Acc_S tensor size");
    static_assert(cute::size<2>(LayoutAccS{}) == MMA_N, "Unexpected Acc_S tensor size");
    static_assert(cute::size(LayoutMmaMax{}) == 2 * MMA_M, "Unexpected row-max tensor size (expect 2*MMA_M)");
    
#if FLASH_EXACT_ROW_MAX
    // exact row max: use the dedicated implementation, leave the shared-scalar
    // path below untouched.
    scale_apply_exp2_rowwise<tensor_ratio, simt_first, AccSTraits, RowTensorIdxLayout, Scale_max>(
      acc_s_tensor, mma_max_tensor, scale, scale_frag_B);
    return;
#endif
    using MmaArchAtom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
    using MmaTraits = cute::MMA_Traits<MmaArchAtom>;

    FOR_START(mma_m_idx, MMA_M)
      const float max_16row = mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx));
      const float max_16row_scaled = (max_16row == MASK_VALUE) ? 0.f : max_16row * (Scale_max ? scale : float(M_LOG2E));
      
      auto max_frag_C = cute::make_tensor<float>(
        cute::make_layout(
          cute::make_shape(Int<2>{}, Int<2>{}), // (MMA_2M, MMA_2N), row major fragment
          cute::GenColMajor{}
        )
      );
      cute::fill(max_frag_C, -max_16row_scaled);

      constexpr bool split_exp = false;

      if constexpr (split_exp) {
        
        FOR_START(mma_n_idx, MMA_N)
        if constexpr (simt_first) {
          if constexpr (mma_n_idx < MMA_N - tensor_ratio) {
            // simt part
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
          } else {
            // tensor part
            mma_unpack(
              MmaTraits{},
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              scale_frag_B,
              max_frag_C
            );
      
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx);
          }
        } else {
          if constexpr (mma_n_idx < tensor_ratio) {
            // tensor part
            mma_unpack(
              MmaTraits{},
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              scale_frag_B,
              max_frag_C
            );
      
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx);
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx);
          } else {
            // simt part
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled;
          }
        }
        FOR_END()

        FOR_START(mma_n_idx, MMA_N)
          if constexpr (mma_n_idx < tensor_ratio)
          {
            // tensor part
            float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
          } else {
            // simt part
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
          }
        FOR_END()
      } else { // no split_exp
        FOR_START(mma_n_idx, MMA_N)
        if constexpr (simt_first) {
          if constexpr (mma_n_idx < MMA_N - tensor_ratio) {
            // simt part
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
          } else {
            // tensor part
            // FIX ATTEMPT: using a separate frag D seems to degrade performance significantly?
            mma_unpack(
              MmaTraits{},
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              scale_frag_B,
              max_frag_C
            );
      
            float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
          }
        } else {
          if constexpr (mma_n_idx < tensor_ratio) {
            // tensor part
            // FIX ATTEMPT: using a separate frag D seems to degrade performance significantly?
            mma_unpack(
              MmaTraits{},
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              acc_s_tensor(_, mma_m_idx, mma_n_idx),
              scale_frag_B,
              max_frag_C
            );
      
            float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
          } else {
            // simt part
            acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
            acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
          }
        }
        FOR_END()
      }
    FOR_END()
  }
};

template <>
struct AccSScaleExp2<AccSScaleExp2Mode::MMA_ILP_VERT> {
  template <int tensor_ratio, bool simt_first, class AccSTraits,
            class RowTensorIdxLayout, bool Scale_max = true, 
            class EngineAccS, class LayoutAccS,
            class EngineMmaMax, class LayoutMmaMax,
            class EngineScaleFrag, class LayoutScaleFrag>
  static CUTE_DEVICE void scale_apply_exp2(
    Tensor<EngineAccS, LayoutAccS> & acc_s_tensor, // expect acc_s in the original (4, MMA_M, MMA_N) layout
    Tensor<EngineMmaMax, LayoutMmaMax> const& mma_max_tensor, // (MMA_2M, MMA_M)
    float const& scale,
    Tensor<EngineScaleFrag, LayoutScaleFrag> const& scale_frag_B // (2,) scale fragment
  ){
    static_assert(AccSTraits::Acc_S_MMA_M > 0 && !FLASH_EXACT_ROW_MAX, "USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only");
    [[maybe_unused]] constexpr int MMA_2M = AccSTraits::Acc_S_MMA_2M;
    constexpr int MMA_M = AccSTraits::Acc_S_MMA_M;
    [[maybe_unused]] constexpr int MMA_2N = AccSTraits::Acc_S_MMA_2N;
    constexpr int MMA_N = AccSTraits::Acc_S_MMA_N;
    
    static_assert(cute::size<0>(LayoutAccS{}) == 4, "Unexpected Acc_S tensor size");
    static_assert(cute::size<1>(LayoutAccS{}) == MMA_M, "Unexpected Acc_S tensor size");
    static_assert(cute::size<2>(LayoutAccS{}) == MMA_N, "Unexpected Acc_S tensor size");
    static_assert(cute::size(LayoutMmaMax{}) == 2 * MMA_M, "Unexpected row-max tensor size (expect 2*MMA_M)");
  
    using MmaArchAtom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
    using MmaTraits = cute::MMA_Traits<MmaArchAtom>;
    
    // TENSOR FIRST
    auto mma_m_idx_simt = Int<1>{};
    auto mma_m_idx_tensor = Int<0>{};
  
    const float max_16row_tensor = mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx_tensor));
    const float max_16row_tensor_scaled = (max_16row_tensor == MASK_VALUE) ? 0.f : max_16row_tensor * (Scale_max ? scale : float(M_LOG2E));
    
    const float max_16row_simt = mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx_simt));
    const float max_16row_simt_scaled = (max_16row_simt == MASK_VALUE) ? 0.f : max_16row_simt * (Scale_max ? scale : float(M_LOG2E));
  
    auto max_frag_C = cute::make_tensor<float>(
      cute::make_layout(
        cute::make_shape(Int<2>{}, Int<2>{}), // (MMA_2M, MMA_2N), row major fragment
        cute::GenColMajor{}
      )
    );
    cute::fill(max_frag_C, -max_16row_tensor_scaled);
  
    /////// DEBUG CONSTRAINT
    static_assert(MMA_M != 1, "Vertical ILP not possible with MMA_M = 1 (CTA_M = 64)");
  
    FOR_START(mma_n_idx, MMA_N)
    if constexpr (simt_first) {

      float simt_val_0 = acc_s_tensor(Int<0>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_1 = acc_s_tensor(Int<1>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_2 = acc_s_tensor(Int<2>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_3 = acc_s_tensor(Int<3>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      
      // FIX ATTEMPT: using a separate frag D seems to degrade performance significantly?
      mma_unpack(
        MmaTraits{},
        acc_s_tensor(_, mma_m_idx_tensor, mma_n_idx),
        acc_s_tensor(_, mma_m_idx_tensor, mma_n_idx),
        scale_frag_B,
        max_frag_C
      );
  
      acc_s_tensor(Int<0>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_0);
      acc_s_tensor(Int<1>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_1);
      acc_s_tensor(Int<2>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_2);
      acc_s_tensor(Int<3>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_3);
  
      float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<0>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<3>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<2>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<1>{}, mma_m_idx_tensor, mma_n_idx) = temp;
    } else {
      // FIX ATTEMPT: using a separate frag D seems to degrade performance significantly?
      mma_unpack(
        MmaTraits{},
        acc_s_tensor(_, mma_m_idx_tensor, mma_n_idx),
        acc_s_tensor(_, mma_m_idx_tensor, mma_n_idx),
        scale_frag_B,
        max_frag_C
      );
  
      float simt_val_0 = acc_s_tensor(Int<0>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_1 = acc_s_tensor(Int<1>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_2 = acc_s_tensor(Int<2>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
      float simt_val_3 = acc_s_tensor(Int<3>{}, mma_m_idx_simt, mma_n_idx) * scale - max_16row_simt_scaled;
  
      acc_s_tensor(Int<0>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_0);
      acc_s_tensor(Int<1>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_1);
      acc_s_tensor(Int<2>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_2);
      acc_s_tensor(Int<3>{}, mma_m_idx_simt, mma_n_idx) = exp2f(simt_val_3);
  
      float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<0>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<3>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<2>{}, mma_m_idx_tensor, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx_tensor, mma_n_idx));
      acc_s_tensor(Int<1>{}, mma_m_idx_tensor, mma_n_idx) = temp;
    }
    FOR_END()
  }
};

template <>
struct AccSScaleExp2<AccSScaleExp2Mode::MMA_ONLY> {
  template <int tensor_ratio, bool simt_first, class AccSTraits,
            class RowTensorIdxLayout, bool Scale_max = true, 
            class EngineAccS, class LayoutAccS,
            class EngineMmaMax, class LayoutMmaMax,
            class EngineScaleFrag, class LayoutScaleFrag>
  static CUTE_DEVICE void scale_apply_exp2(
    Tensor<EngineAccS, LayoutAccS> & acc_s_tensor, // expect acc_s in the original (4, MMA_M, MMA_N) layout
    Tensor<EngineMmaMax, LayoutMmaMax> const& mma_max_tensor, // (MMA_2M, MMA_M)
    float const& scale,
    Tensor<EngineScaleFrag, LayoutScaleFrag> const& scale_frag_B // (2,) scale fragment
  ){
    static_assert(AccSTraits::Acc_S_MMA_M > 0 && !FLASH_EXACT_ROW_MAX, "USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only");
    [[maybe_unused]] constexpr int MMA_2M = AccSTraits::Acc_S_MMA_2M;
    constexpr int MMA_M = AccSTraits::Acc_S_MMA_M;
    [[maybe_unused]] constexpr int MMA_2N = AccSTraits::Acc_S_MMA_2N;
    constexpr int MMA_N = AccSTraits::Acc_S_MMA_N;
    
    static_assert(cute::size<0>(LayoutAccS{}) == 4, "Unexpected Acc_S tensor size");
    static_assert(cute::size<1>(LayoutAccS{}) == MMA_M, "Unexpected Acc_S tensor size");
    static_assert(cute::size<2>(LayoutAccS{}) == MMA_N, "Unexpected Acc_S tensor size");
    static_assert(cute::size(LayoutMmaMax{}) == 2 * MMA_M, "Unexpected row-max tensor size (expect 2*MMA_M)");
  
    using MmaArchAtom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
    using MmaTraits = cute::MMA_Traits<MmaArchAtom>;
  
    FOR_START(mma_m_idx, MMA_M)
      const float max_16row = mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx));
      const float max_16row_scaled = (max_16row == MASK_VALUE) ? 0.f : max_16row * (Scale_max ? scale : float(M_LOG2E));
      
      auto max_frag_C = cute::make_tensor<float>(
        cute::make_layout(
          cute::make_shape(Int<2>{}, Int<2>{}), // (MMA_2M, MMA_2N), row major fragment
          cute::GenColMajor{}
        )
      );
      cute::fill(max_frag_C, -max_16row_scaled);
  
      FOR_START(mma_n_idx, MMA_N)
        // FIX ATTEMPT: using a separate frag D seems to degrade performance significantly?
        mma_unpack(
          MmaTraits{},
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          acc_s_tensor(_, mma_m_idx, mma_n_idx),
          scale_frag_B,
          max_frag_C
        );
  
        float temp = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx));
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = temp;
      FOR_END()
    FOR_END()
  }
};

template <>
struct AccSScaleExp2<AccSScaleExp2Mode::SIMT_ONLY> {
  template <int tensor_ratio, bool simt_first, class AccSTraits,
            class RowTensorIdxLayout, bool Scale_max = true, 
            class EngineAccS, class LayoutAccS,
            class EngineMmaMax, class LayoutMmaMax,
            class EngineScaleFrag, class LayoutScaleFrag>
  static CUTE_DEVICE void scale_apply_exp2(
    Tensor<EngineAccS, LayoutAccS> & acc_s_tensor, // expect acc_s in the original (4, MMA_M, MMA_N) layout
    Tensor<EngineMmaMax, LayoutMmaMax> const& mma_max_tensor, // (MMA_2M, MMA_M)
    float const& scale,
    Tensor<EngineScaleFrag, LayoutScaleFrag> const& scale_frag_B // (2,) scale fragment
  ){
    static_assert(AccSTraits::Acc_S_MMA_M > 0 && !FLASH_EXACT_ROW_MAX, "USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only");
    [[maybe_unused]] constexpr int MMA_2M = AccSTraits::Acc_S_MMA_2M;
    constexpr int MMA_M = AccSTraits::Acc_S_MMA_M;
    [[maybe_unused]] constexpr int MMA_2N = AccSTraits::Acc_S_MMA_2N;
    constexpr int MMA_N = AccSTraits::Acc_S_MMA_N;
    
    static_assert(cute::size<0>(LayoutAccS{}) == 4, "Unexpected Acc_S tensor size");
    static_assert(cute::size<1>(LayoutAccS{}) == MMA_M, "Unexpected Acc_S tensor size");
    static_assert(cute::size<2>(LayoutAccS{}) == MMA_N, "Unexpected Acc_S tensor size");
    static_assert(cute::size(LayoutMmaMax{}) == 2 * MMA_M, "Unexpected row-max tensor size (expect 2*MMA_M)");

    FOR_START(mma_m_idx, MMA_M)
      const float max_16row = mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx));
      const float max_16row_scaled = (max_16row == MASK_VALUE) ? 0.f : max_16row * (Scale_max ? scale : float(M_LOG2E));
      FOR_START(mma_n_idx, MMA_N)
        #ifdef UNFUSE_FMA
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(__fmul_rn(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx), scale) - max_16row_scaled);
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(__fmul_rn(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx), scale) - max_16row_scaled);
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(__fmul_rn(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx), scale) - max_16row_scaled);
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(__fmul_rn(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx), scale) - max_16row_scaled);
        #else
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - max_16row_scaled);
        #endif
      FOR_END()

    FOR_END()
  }
};

#undef USE_STATIC_FOR_EACH
#undef FOR_START
#undef FOR_END

} // end namespace FLASH_NAMESPACE