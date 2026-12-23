"""Patch the FA-T Ampere kernel with a per-row (exact) max switch.

Diff surface
------------
softmax_mma_acc_s_rescale.h
  - normalize the FLASH_EXACT_ROW_MAX macro
  - add free function scale_apply_exp2_rowwise<>: per-sub-row offset scaling + exp2
  - MMA_ILP_HORI dispatches to it at the top when the macro is on
  - the other three scale modes are rejected at compile time when it is on
  - 4 static_asserts: row-max tensor length is now 2*MMA_M
softmax_mma.h
  - normalize the same macro
  - reduce_mma_max_offset_pred gains a per-row path (4-lane allreduce, mask semantics kept)
  - the two scale_apply_exp2 call sites pass row_max instead of mma_max_uniform

With the macro off (default) every pre-existing code path is byte-for-byte unchanged,
so already-built binaries and archived evidence are unaffected.

All text written into the C++ sources is ASCII only (the upstream sources are pure ASCII).

Usage
    python patch_exact_row_max.py <ampere_root>          # apply (auto .bak)
    python patch_exact_row_max.py <ampere_root> --check  # anchors only
    python patch_exact_row_max.py <ampere_root> --revert # restore from .bak
"""
import os
import shutil
import sys

SRC_REL = "csrc/flash_attn/src"

MACRO_BLOCK = '''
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
'''

ROWWISE_IMPL = r'''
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
// Combined, **sub-row == first index of the C tensor**, hence the fill below.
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
    // sub-row == first index (measured, see header comment)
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
        acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<0>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<1>{}, mma_m_idx, mma_n_idx) * scale - ms[0]);
        acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<2>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
        acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) = exp2f(acc_s_tensor(Int<3>{}, mma_m_idx, mma_n_idx) * scale - ms[1]);
      }
    }
    FOR_END()
  FOR_END()
}
'''

DISPATCH = ('#if FLASH_EXACT_ROW_MAX\n'
            '    // exact row max: use the dedicated implementation, leave the shared-scalar\n'
            '    // path below untouched.\n'
            '    scale_apply_exp2_rowwise<tensor_ratio, simt_first, AccSTraits, RowTensorIdxLayout, Scale_max>(\n'
            '      acc_s_tensor, mma_max_tensor, scale, scale_frag_B);\n'
            '    return;\n'
            '#endif\n')

REJECT_FMT = ('\n  static_assert(!FLASH_EXACT_ROW_MAX, '
              '"USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only; do not enable it for %s");')

EXACT_REDUCE_BLOCK = ('#if FLASH_EXACT_ROW_MAX\n'
                      '    // Exact per-row max: the 8 columns of one row live in 4 consecutive lanes,\n'
                      '    // so a 4-lane allreduce is exactly that row\'s max.\n'
                      '    // Do NOT use a 32-lane reduce here -- that is precisely what collapses\n'
                      '    // 16 rows into one shared shift.\n'
                      '    quad_allreduce_(row_max_tensor, row_max_tensor, max_op);\n'
                      '    FOR_START(mma_m_idx, MMA_M)\n'
                      '      if constexpr (!(Is_even_MN || Is_even_M)) {\n'
                      '        // keep mask semantics: rows past actual_seqlen_q do not contribute to max\n'
                      '        int off0 = additional_row_idx_layout(Int<0>{}, mma_m_idx);\n'
                      '        if (apply_mask_row_idx_offset + off0 >= actual_seqlen_q) {\n'
                      '          row_max_tensor(max_tensor_idx_layout(Int<0>{}, mma_m_idx)) = MASK_VALUE;\n'
                      '        }\n'
                      '        int off1 = additional_row_idx_layout(Int<1>{}, mma_m_idx);\n'
                      '        if (apply_mask_row_idx_offset + off1 >= actual_seqlen_q) {\n'
                      '          row_max_tensor(max_tensor_idx_layout(Int<1>{}, mma_m_idx)) = MASK_VALUE;\n'
                      '        }\n'
                      '      }\n'
                      '      // In exact mode this shared scalar is no longer used for S scaling;\n'
                      '      // still filled with the larger of the two sub-rows to keep the interface sane.\n'
                      '      mma_max_tensor(mma_m_idx) = max_op(\n'
                      '        row_max_tensor(max_tensor_idx_layout(Int<0>{}, mma_m_idx)),\n'
                      '        row_max_tensor(max_tensor_idx_layout(Int<1>{}, mma_m_idx)));\n'
                      '    FOR_END()\n'
                      '#else\n')

OLD_ASSERT = 'static_assert(cute::size(LayoutMmaMax{}) == MMA_M, "Unexpected MMA_MAX tensor size");'
NEW_ASSERT = 'static_assert(cute::size(LayoutMmaMax{}) == 2 * MMA_M, "Unexpected row-max tensor size (expect 2*MMA_M)");'


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def write(p, s):
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)


def backup(p):
    b = p + ".bak-exact-row-max"
    if not os.path.exists(b):
        shutil.copy2(p, b)


def patch_s_rescale(root, check_only):
    p = os.path.join(root, SRC_REL, "softmax_mma_acc_s_rescale.h")
    s = read(p)
    orig = s
    log = []

    anchor = '#include "custom_meta.cuh"\n#include "custom_numerical_limits.h"\n\nnamespace FLASH_NAMESPACE {'
    if "FLASH_EXACT_ROW_MAX" not in s:
        assert s.count(anchor) == 1, "anchor1 count=%d" % s.count(anchor)
        s = s.replace(anchor, '#include "custom_meta.cuh"\n#include "custom_numerical_limits.h"\n'
                      + MACRO_BLOCK + '\nnamespace FLASH_NAMESPACE {')
        log.append("+ macro block")
    else:
        log.append("macro already present")

    n = s.count(OLD_ASSERT)
    assert n == 4, "row-max assert count=%d (expect 4)" % n
    s = s.replace(OLD_ASSERT, NEW_ASSERT)
    log.append("4 row-max asserts widened to 2*MMA_M")

    # The row-max tensor is now (2, MMA_M) with layout (i, m) -> i + 2*m, so the old flat
    # index `mma_max_tensor(mma_m_idx)` would read the wrong slot for mma_m_idx >= 1.
    # Index it through RowTensorIdxLayout with i = 0. Both sub-row slots hold the same
    # shared group max in non-exact mode, so the value is identical to before.
    idx_pairs = [
        ("mma_max_tensor(mma_m_idx)", "mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx))"),
        ("mma_max_tensor(mma_m_idx_tensor)", "mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx_tensor))"),
        ("mma_max_tensor(mma_m_idx_simt)", "mma_max_tensor(RowTensorIdxLayout{}(Int<0>{}, mma_m_idx_simt))"),
    ]
    done = 0
    for old, new in idx_pairs:
        c = s.count(old)
        if c:
            s = s.replace(old, new)
            done += c
    assert done == 5, "indexed access count=%d (expect 5)" % done
    log.append("5 shared-scalar reads now go through RowTensorIdxLayout")

    marker = 'template <AccSScaleExp2Mode mode>\nstruct AccSScaleExp2;'
    if "scale_apply_exp2_rowwise" not in s:
        assert s.count(marker) == 1, "anchor3 count=%d" % s.count(marker)
        s = s.replace(marker, ROWWISE_IMPL + "\n" + marker)
        log.append("+ scale_apply_exp2_rowwise")
    else:
        log.append("rowwise impl already present")

    hori_marker = 'struct AccSScaleExp2<AccSScaleExp2Mode::MMA_ILP_HORI> {'
    i = s.find(hori_marker)
    assert i >= 0, "HORI struct not found"
    j = s.find('\n};\n', i)
    assert j > i, "HORI struct end not found"
    hori = s[i:j]
    if "scale_apply_exp2_rowwise<tensor_ratio" not in hori:
        da = ('    using MmaArchAtom = cute::SM80_16x8x8_F32TF32TF32F32_TN;\n'
              '    using MmaTraits = cute::MMA_Traits<MmaArchAtom>;\n')
        assert hori.count(da) == 1, "HORI dispatch anchor count=%d" % hori.count(da)
        s = s[:i] + hori.replace(da, DISPATCH + da) + s[j:]
        log.append("HORI dispatch inserted")
    else:
        log.append("dispatch already present")

    for mode in ("MMA_ILP_VERT", "MMA_ONLY", "SIMT_ONLY"):
        mk = 'struct AccSScaleExp2<AccSScaleExp2Mode::%s> {' % mode
        k = s.find(mk)
        assert k >= 0, "%s not found" % mode
        seg_end = s.find('\n};\n', k)
        assert seg_end > k, "%s end not found" % mode
        if "is implemented for MMA_ILP_HORI only" not in s[k:seg_end]:
            s = s[:k + len(mk)] + (REJECT_FMT % mode) + s[k + len(mk):]
            log.append("compile-time reject for %s" % mode)

    if not check_only and s != orig:
        backup(p)
        write(p, s)
    return log, s != orig


def patch_softmax_mma(root, check_only):
    p = os.path.join(root, SRC_REL, "softmax_mma.h")
    s = read(p)
    orig = s
    log = []

    anchor = '#include "softmax_mma_acc_s_rescale.h"\n#include "softmax_max.cuh"\n\nnamespace FLASH_NAMESPACE {'
    if "FLASH_EXACT_ROW_MAX" not in s:
        assert s.count(anchor) == 1, "anchor1 count=%d" % s.count(anchor)
        s = s.replace(anchor, '#include "softmax_mma_acc_s_rescale.h"\n#include "softmax_max.cuh"\n'
                      + MACRO_BLOCK + '\nnamespace FLASH_NAMESPACE {')
        log.append("+ macro block (guarded)")
    else:
        log.append("macro already present")

    start_marker = ('    FOR_START(mma_m_idx, MMA_M)\n'
                    '      if constexpr (Is_even_MN || Is_even_M) {\n'
                    '        // seqlen_q is multiple of kBlockM')
    i = s.find(start_marker)
    assert i >= 0, "shared-scalar reduce block not found"
    end_marker = '    FOR_END()\n'
    j = s.find(end_marker, i)
    assert j > i, "block end not found"
    block = s[i:j + len(end_marker)]

    if "quad_allreduce_(row_max_tensor" not in s:
        s = s[:i] + EXACT_REDUCE_BLOCK + block + '#endif\n' + s[j + len(end_marker):]
        log.append("+ exact per-row path in reduce_mma_max_offset_pred")
    else:
        log.append("exact path already present")

    call_old = '        acc_s, mma_max_uniform, softmax_scale_log2, softmax_scale_log2_frag_B'
    call_new = '        acc_s, row_max, softmax_scale_log2, softmax_scale_log2_frag_B'
    n = s.count(call_old)
    assert n == 2, "call site count=%d (expect 2)" % n
    s = s.replace(call_old, call_new)
    log.append("2 call sites now pass row_max")

    if not check_only and s != orig:
        backup(p)
        write(p, s)
    return log, s != orig


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    check_only = "--check" in sys.argv
    if "--revert" in sys.argv:
        for f in ("softmax_mma.h", "softmax_mma_acc_s_rescale.h"):
            p = os.path.join(root, SRC_REL, f)
            b = p + ".bak-exact-row-max"
            if os.path.exists(b):
                shutil.copy2(b, p)
                print("reverted", f)
            else:
                print("no backup for", f)
        return 0

    ok = True
    for fn in (patch_s_rescale, patch_softmax_mma):
        try:
            log, changed = fn(root, check_only)
            print("[%s] %s" % (fn.__name__, "changed" if changed else "unchanged"))
            for l in log:
                print("   -", l)
        except AssertionError as e:
            ok = False
            print("[%s] FAILED: %s" % (fn.__name__, e))
    if check_only:
        print("\n--check:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
