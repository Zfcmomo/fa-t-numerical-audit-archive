// 片段级映射小测试：确定 max_frag_C 的哪个元素落到哪个累加器寄存器槽。
//
// 背景（对应路线文档 §9.2 「输出片段有置换，必须先在片段级测试映射」）：
//   S 缩放的 tensor 路径用 mma_unpack(D=acc_s(_,m,n), A=acc_s(_,m,n), B=scale_frag,
//   C=max_frag_C) 计算 acc_s*scale + C。现有代码只往 C 里填**同一个常数**，
//   所以 C 的布局不影响正确性；要做逐行 offset 就必须知道 C 的元素到寄存器槽的映射。
//
// 已知事实（来自 get_mma4_layout 与 softmax_mma.h 的断言）：
//   寄存器槽 k 对应子行 i = k/2（k=0,1 -> 行 r；k=2,3 -> 行 r+8），j=k%2 只区分列。
//
// 本测试把 A 置 0、B 置 1，则 D = C。于是把 C 的元素填成互不相同的 1/2/4/8，
// 读回 D 就知道每个槽拿到了 C 的哪个元素 —— 纯测量，不依赖任何假设。
//
// 试两种 C 布局（GenRowMajor / GenColMajor）和两种填法，验证 “按线性顺序配对” 是否成立。

#include <cstdio>

#include <cute/tensor.hpp>

using namespace cute;

using Atom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
using Tr = cute::MMA_Traits<Atom>;

__global__ void probe(float* out) {
  // D / A 形状：真实代码里是 acc_s(_, mma_m_idx, mma_n_idx) 的 (4,) 视图
  auto acc = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
  auto a = make_tensor<float>(Shape<_4>{});
  auto b = make_tensor<float>(Shape<_2>{});
  clear(acc);
  clear(a);
  clear(b);
  for (int i = 0; i < 4; ++i) a(i) = 0.f;
  b(0) = 1.f;
  b(1) = 1.f;

  int lane = threadIdx.x & 31;

  // --- 探针 1: GenRowMajor, 按第一索引填 (i,j) = 1/2/4/8 with linear = 2i+j ---
  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenRowMajor{}));
    c(Int<0>{}, Int<0>{}) = 1.f;  // linear 0
    c(Int<0>{}, Int<1>{}) = 2.f;  // linear 1
    c(Int<1>{}, Int<0>{}) = 4.f;  // linear 2
    c(Int<1>{}, Int<1>{}) = 8.f;  // linear 3
    auto acc1 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc1);
    mma_unpack(Tr{}, acc1(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[0 * 4 + i] = acc1(i, 0, 0);
  }

  // --- 探针 2: GenColMajor, 同样的值按 (i,j) 显式标注, linear = i+2j ---
  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenColMajor{}));
    c(Int<0>{}, Int<0>{}) = 1.f;  // linear 0
    c(Int<1>{}, Int<0>{}) = 2.f;  // linear 1
    c(Int<0>{}, Int<1>{}) = 4.f;  // linear 2
    c(Int<1>{}, Int<1>{}) = 8.f;  // linear 3
    auto acc2 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc2);
    mma_unpack(Tr{}, acc2(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[1 * 4 + i] = acc2(i, 0, 0);
  }

  // --- 探针 3: 真实用法复现 —— GenColMajor 整体填常数 7，应得 4 个 7 ---
  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenColMajor{}));
    fill(c, 7.f);
    auto acc3 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc3);
    mma_unpack(Tr{}, acc3(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[2 * 4 + i] = acc3(i, 0, 0);
  }

  // --- 探针 4: 逐行填法（GenRowMajor，第一索引 = 子行）：子行0 -> -1，子行1 -> -3 ---
  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenRowMajor{}));
    c(Int<0>{}, Int<0>{}) = -1.f;
    c(Int<0>{}, Int<1>{}) = -1.f;
    c(Int<1>{}, Int<0>{}) = -3.f;
    c(Int<1>{}, Int<1>{}) = -3.f;
    auto acc4 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc4);
    mma_unpack(Tr{}, acc4(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[3 * 4 + i] = acc4(i, 0, 0);
  }
}

int main() {
  float* d = nullptr;
  cudaMalloc(&d, 16 * sizeof(float));
  cudaMemset(d, 0, 16 * sizeof(float));
  probe<<<1, 32>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    std::printf("CUDA error: %s\n", cudaGetErrorString(e));
    return 1;
  }
  float h[16];
  cudaMemcpy(h, d, 16 * sizeof(float), cudaMemcpyDeviceToHost);

  const char* names[4] = {
      "probe1 GenRowMajor  (i,j)=1/2/4/8  linear=2i+j",
      "probe2 GenColMajor  (i,j)=1/2/4/8  linear=i+2j",
      "probe3 GenColMajor  fill(7)",
      "probe4 GenRowMajor  subrow0=-1 subrow1=-3 (fill by 1st index)",
  };
  for (int p = 0; p < 4; ++p) {
    std::printf("%-52s  slot0=%6.1f slot1=%6.1f slot2=%6.1f slot3=%6.1f\n",
                names[p], h[p * 4 + 0], h[p * 4 + 1], h[p * 4 + 2], h[p * 4 + 3]);
  }

  // 结论判定
  bool p1 = (h[0] == 1.f && h[1] == 2.f && h[2] == 4.f && h[3] == 8.f);
  bool p2 = (h[4] == 1.f && h[5] == 2.f && h[6] == 4.f && h[7] == 8.f);
  bool p3 = (h[8] == 7.f && h[9] == 7.f && h[10] == 7.f && h[11] == 7.f);
  bool p4 = (h[12] == -1.f && h[13] == -1.f && h[14] == -3.f && h[15] == -3.f);
  std::printf("\n线性顺序配对(两种布局都按 linear 0..3 -> slot 0..3): probe1=%d probe2=%d\n", (int)p1, (int)p2);
  std::printf("常数填充保持不变: probe3=%d\n", (int)p3);
  std::printf(">>> 逐行填法正确（子行0 -> slot0,1；子行1 -> slot2,3）: probe4=%d\n", (int)p4);
  return (p1 && p3 && p4) ? 0 : 2;
}
