// 反例变体：与 scan64 完全相同的宏集合，只把 harness 换成 core_inv.cuh
#define FLASHATTENTION_DISABLE_LOCAL
#define FLASHATTENTION_DISABLE_ALIBI
#define FLASHATTENTION_DISABLE_DROPOUT
#define ENABLE_PRINT_CUSTOM_API_REPORT              1
#define ENABLE_PRINT_FLASH_FWD_KERNEL_TEMPLATE_ARGS 0
#define ENABLE_PRINT_DEVICE_DETAILS                 0
#define ENABLE_PRINT_FLASH_FWD_PARAMS               0
#define ENABLE_CUSTOM_DUMP_AND_PRINTF               0

#define USE_DEFAULT_NEGINF_MASK                     0
#define USE_ACC_S_LEVEL_INF_MASKING                 0
#define USE_MMA_SOFTMAX                             1

#define USE_BINARY_TREE_MAX                         1
#define USE_DEFAULT_MAX                             0

#define LOOP1_USE_ACCS_SCALE_MMA_ONLY               0
#define LOOP1_USE_ACCS_SCALE_SIMT_ONLY              0
#define LOOP1_USE_ACCS_SCALE_ILP_VERT               0
#define LOOP1_USE_ACCS_SCALE_ILP_HORI               1

#define LOOP1_ACCS_ILP_HORI_RATIO                   12

#define LOOP2_USE_ACCS_SCALE_MMA_ONLY               0
#define LOOP2_USE_ACCS_SCALE_SIMT_ONLY              0
#define LOOP2_USE_ACCS_SCALE_ILP_VERT               0
#define LOOP2_USE_ACCS_SCALE_ILP_HORI               1

#define LOOP2_ACCS_ILP_HORI_RATIO                   4

#define USE_EXACT_ROW_MAX 1
#define USE_QUAD_REDUX 1

#include "core_inv.cuh"
