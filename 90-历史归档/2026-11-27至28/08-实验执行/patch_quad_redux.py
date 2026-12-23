"""Add a USE_QUAD_REDUX switch: do the exact per-row max with `__reduce_max_sync` on a
quad lane mask instead of CuTe's Allreduce<4> butterfly.

Rationale (see 02-实验设计/ANALYSIS-预登记-归约指令变换-2026-11-27.md):
the exact-row-max variants add only SHFL +448 / FMNMX +336 / MUFU +64 relative to their
shared-max counterparts (FFMA, LDG, STS, LDS, BAR unchanged), and cost 3.5-3.9%.
Hypothesis: the cost is issue pressure from the reduction instructions.
This patch replaces 2 SHFL per row slot with 1 REDUX.SYNC per row slot, with identical
reduction semantics (bit-identical results).

Default off. A build with USE_QUAD_REDUX=1 must also have USE_EXACT_ROW_MAX=1.

Usage
    python patch_quad_redux.py <ampere_root>
    python patch_quad_redux.py <ampere_root> --revert
"""
import os
import shutil
import sys

P_REL = "csrc/flash_attn/src/softmax_mma.h"
BAK_SUFFIX = ".bak-quad-redux"

HELPER = '''
// 4-lane (quad) max with a single REDUX.SYNC per call, reusing the same integer-reinterpret
// two-pass trick as warp_max_reduce_twopass_offset (negative floats are reversed in int space,
// so both max and min are needed).
// Reduction semantics are identical to Allreduce<4> + MaxOp for non-NaN inputs, so results are
// bit-identical to the butterfly version.
CUTE_DEVICE float quad_max_reduce_twopass_offset(
  float const& val,
  float const& offset,
  unsigned const& quad_mask
){
  float val_offset = val + offset;
  int val_int = __float_as_int(val_offset);
  int max_val_int = __reduce_max_sync(quad_mask, val_int);
  int min_val_int = __reduce_min_sync(quad_mask, val_int);
  int retval = (max_val_int < 0 && min_val_int < 0) ? min_val_int : max_val_int;
  return __int_as_float(retval);
}

'''

EXACT_OLD = '''    // Exact per-row max: the 8 columns of one row live in 4 consecutive lanes,
    // so a 4-lane allreduce is exactly that row mma_midx max.
    quad_allreduce_(row_max_tensor, row_max_tensor, max_op);
'''

EXACT_NEW = '''    // Exact per-row max: the 8 columns of one row live in 4 consecutive lanes,
    // so a 4-lane reduction is exactly that row's max.
#if FLASH_QUAD_REDUX
    // One REDUX.SYNC per row slot instead of two SHFL per row slot. Same reduction,
    // different instruction -- this is the transform under test.
    {
      const unsigned quad_mask = 0xFu << (unsigned(lane_id) & ~3u);
      FOR_START(m_idx, MMA_2M * MMA_M)
        row_max_tensor(m_idx) = quad_max_reduce_twopass_offset(
          row_max_tensor(m_idx), 0.f, quad_mask);
      FOR_END()
    }
#else
    quad_allreduce_(row_max_tensor, row_max_tensor, max_op);
#endif
'''

MACRO_DEF = '''
#ifndef FLASH_QUAD_REDUX
  #if defined(USE_QUAD_REDUX) && USE_QUAD_REDUX
    #define FLASH_QUAD_REDUX 1
  #else
    #define FLASH_QUAD_REDUX 0
  #endif
#endif
'''


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    p = os.path.join(root, P_REL)
    b = p + BAK_SUFFIX

    if "--revert" in sys.argv:
        if os.path.exists(b):
            shutil.copy2(b, p)
            print("reverted", P_REL)
            return 0
        print("no backup")
        return 1

    with open(p, encoding="utf-8") as f:
        s = f.read()
    orig = s

    # 1) macro normalization next to the existing exact-row-max block
    if "FLASH_QUAD_REDUX" not in s:
        anchor = "#endif\n\nnamespace FLASH_NAMESPACE {"
        n = s.count(anchor)
        assert n == 1, "macro anchor count=%d" % n
        s = s.replace(anchor, "#endif\n" + MACRO_DEF + "\nnamespace FLASH_NAMESPACE {")
        print("+ FLASH_QUAD_REDUX macro")

    # 2) helper function, right after warp_max_reduce_twopass_offset
    if "quad_max_reduce_twopass_offset" not in s:
        anchor = '''  float retval_float = __int_as_float(retval);
  return retval_float;
}
'''
        n = s.count(anchor)
        assert n == 1, "helper anchor count=%d" % n
        s = s.replace(anchor, anchor + HELPER)
        print("+ quad_max_reduce_twopass_offset")

    # 3) switch the exact reduction
    assert s.count(EXACT_OLD) == 1, "exact-reduce anchor count=%d" % s.count(EXACT_OLD)
    s = s.replace(EXACT_OLD, EXACT_NEW)
    print("+ quadrant redux switch in the exact reduce path")

    if s != orig:
        if not os.path.exists(b):
            shutil.copy2(p, b)
        with open(p, "w", encoding="utf-8") as f:
            f.write(s)
        print("written", P_REL)
    else:
        print("unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
