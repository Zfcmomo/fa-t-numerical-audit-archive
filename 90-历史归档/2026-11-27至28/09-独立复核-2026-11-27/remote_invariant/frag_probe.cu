// 片段级映射小测试：确定 max_frag_C 的哪个元素落到哪个累加器寄存器槽。
// 本文件自包含，只依赖 cute，不依赖 torch，编译与运行都很快。

#include <cstdio>

#include <cute/tensor.hpp>

using namespace cute;

using Atom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
using Tr = cute::MMA_Traits<Atom>;

__global__ void probe(float* out) {
  auto a = make_tensor<float>(Shape<_4>{});
  auto b = make_tensor<float>(Shape<_2>{});
  clear(a);
  clear(b);
  for (int i = 0; i < 4; ++i) a(i) = 0.f;
  b(0) = 1.f;
  b(1) = 1.f;

  int lane = threadIdx.x & 31;

  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenRowMajor{}));
    c(Int<0>{}, Int<0>{}) = 1.f;
    c(Int<0>{}, Int<1>{}) = 2.f;
    c(Int<1>{}, Int<0>{}) = 4.f;
    c(Int<1>{}, Int<1>{}) = 8.f;
    auto acc1 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc1);
    mma_unpack(Tr{}, acc1(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[0 * 4 + i] = acc1(i, 0, 0);
  }

  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenColMajor{}));
    c(Int<0>{}, Int<0>{}) = 1.f;
    c(Int<1>{}, Int<0>{}) = 2.f;
    c(Int<0>{}, Int<1>{}) = 4.f;
    c(Int<1>{}, Int<1>{}) = 8.f;
    auto acc2 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc2);
    mma_unpack(Tr{}, acc2(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[1 * 4 + i] = acc2(i, 0, 0);
  }

  {
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenColMajor{}));
    fill(c, 7.f);
    auto acc3 = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
    clear(acc3);
    mma_unpack(Tr{}, acc3(_, Int<0>{}, Int<0>{}), a, b, c);
    if (lane == 0) for (int i = 0; i < 4; ++i) out[2 * 4 + i] = acc3(i, 0, 0);
  }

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
      "probe1 GenRowMajor c=1/2/4/8 linear=2i+j",
      "probe2 GenColMajor c=1/2/4/8 linear=i+2j",
      "probe3 GenColMajor fill(7)",
      "probe4 GenRowMajor sub0=-1 sub1=-3 by-1st-idx",
  };
  for (int p = 0; p < 4; ++p) {
    std::printf("%-46s  slot0=%6.1f slot1=%6.1f slot2=%6.1f slot3=%6.1f\n",
                names[p], h[p * 4 + 0], h[p * 4 + 1], h[p * 4 + 2], h[p * 4 + 3]);
  }

  bool p1 = (h[0] == 1.f && h[1] == 2.f && h[2] == 4.f && h[3] == 8.f);
  bool p2 = (h[4] == 1.f && h[5] == 2.f && h[6] == 4.f && h[7] == 8.f);
  bool p3 = (h[8] == 7.f && h[9] == 7.f && h[10] == 7.f && h[11] == 7.f);
  bool p4 = (h[12] == -1.f && h[13] == -1.f && h[14] == -3.f && h[15] == -3.f);
  std::printf("\n线性顺序配对: probe1=%d probe2=%d ; 常数填充不变: probe3=%d\n",
              (int)p1, (int)p2, (int)p3);
  std::printf(">>> 逐行填法 (子行0 -> slot0,1 ; 子行1 -> slot2,3): probe4=%d\n", (int)p4);
  return (p1 && p3 && p4) ? 0 : 2;
}
