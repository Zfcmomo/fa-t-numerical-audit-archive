"""Move the FLASH_EXACT_ROW_MAX reject guard from class scope into the member function body
as a *dependent* static_assert.

Why: a non-dependent static_assert at class scope of an explicit specialization is evaluated
when the definition is parsed, so it would fire for every build with the macro on, even for
modes that are never instantiated. A dependent condition defers it to instantiation.

Idempotent: running it twice is a no-op.
"""
import sys

P = "csrc/flash_attn/src/softmax_mma_acc_s_rescale.h"
GUARD_OLD = ('\n  static_assert(!FLASH_EXACT_ROW_MAX, '
             '"USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only; do not enable it for %s");')

GUARD_NEW = ('    static_assert(AccSTraits::Acc_S_MMA_M > 0 && !FLASH_EXACT_ROW_MAX, '
             '"USE_EXACT_ROW_MAX is implemented for MMA_ILP_HORI only");\n')

MODES = ("MMA_ILP_VERT", "MMA_ONLY", "SIMT_ONLY")


def main():
    with open(P, encoding="utf-8") as f:
        s = f.read()
    changed = 0
    for mode in MODES:
        mk = 'struct AccSScaleExp2<AccSScaleExp2Mode::%s> {' % mode
        i = s.find(mk)
        if i < 0:
            print("skip, not found:", mode)
            continue
        j = s.find('\n};\n', i)
        seg = s[i:j]
        old = GUARD_OLD % mode
        if old in seg:
            seg = seg.replace(old, '')
        # insert the dependent guard right after the function's opening brace
        anchor = '  ){\n'
        k = seg.find(anchor)
        if k < 0:
            print("no body anchor in", mode)
            continue
        if 'Acc_S_MMA_M > 0 && !FLASH_EXACT_ROW_MAX' not in seg:
            seg = seg[:k + len(anchor)] + GUARD_NEW + seg[k + len(anchor):]
            changed += 1
        s = s[:i] + seg + s[j:]
    with open(P, "w", encoding="utf-8") as f:
        f.write(s)
    print("guards updated:", changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
