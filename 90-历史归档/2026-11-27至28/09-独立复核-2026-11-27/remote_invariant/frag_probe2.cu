// 片段映射第二探：验证「子行 = C 张量的第二个索引」。
// 前一次探针（frag_probe）实测：C 的坐标按 (0,0),(1,0),(0,1),(1,1) 顺序进入 slot 0..3，
// 即 slot = i + 2*j；又由 get_mma4_layout 与 PTX m16n8 累加器约定，slot/2 = 子行。
// => 子行 = j（第二个索引）。本探针直接验证该填法给出 slot0,1 = 子行0、slot2,3 = 子行1。

#include <cstdio>

#include <cute/tensor.hpp>

using namespace cute;

using Atom = cute::SM80_16x8x8_F32TF32TF32F32_TN;
using Tr = cute::MMA_Traits<Atom>;

__device__ void run_case(float* out, int which) {
  auto a = make_tensor<float>(Shape<_4>{});
  auto b = make_tensor<float>(Shape<_2>{});
  clear(a);
  clear(b);
  for (int i = 0; i < 4; ++i) a(i) = 0.f;
  b(0) = 1.f;
  b(1) = 1.f;

  int lane = threadIdx.x & 31;
  auto acc = make_tensor<float>(make_layout(Shape<_4, _1, _1>{}));
  clear(acc);

  if (which == 0) {
    // GenColMajor，按第二索引填（子行0 -> -1，子行1 -> -3）
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenColMajor{}));
    c(Int<0>{}, Int<0>{}) = -1.f;
    c(Int<1>{}, Int<0>{}) = -1.f;
    c(Int<0>{}, Int<1>{}) = -3.f;
    c(Int<1>{}, Int<1>{}) = -3.f;
    mma_unpack(Tr{}, acc(_, Int<0>{}, Int<0>{}), a, b, c);
  } else {
    // GenRowMajor，同样按第二索引填（布局应不影响，只影响线性存储）
    auto c = make_tensor<float>(make_layout(Shape<_2, _2>{}, GenRowMajor{}));
    c(Int<0>{}, Int<0>{}) = -1.f;
    c(Int<1>{}, Int<0>{}) = -1.f;
    c(Int<0>{}, Int<1>{}) = -3.f;
    c(Int<1>{}, Int<1>{}) = -3.f;
    mma_unpack(Tr{}, acc(_, Int<0>{}, Int<0>{}), a, b, c);
  }
  if (lane == 0) for (int i = 0; i < 4; ++i) out[which * 4 + i] = acc(i, 0, 0);
}

__global__ void probe(float* out) {
  run_case(out, 0);
  run_case(out, 1);
}

int main() {
  float* d = nullptr;
  cudaMalloc(&d, 8 * sizeof(float));
  cudaMemset(d, 0, 8 * sizeof(float));
  probe<<<1, 32>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
  float h[8];
  cudaMemcpy(h, d, 8 * sizeof(float), cudaMemcpyDeviceToHost);

  std::printf("GenColMajor 按第二索引填: slot0=%.1f slot1=%.1f slot2=%.1f slot3=%.1f\n",
              h[0], h[1], h[2], h[3]);
  std::printf("GenRowMajor 按第二索引填: slot0=%.1f slot1=%.1f slot2=%.1f slot3=%.1f\n",
              h[4], h[5], h[6], h[7]);
  bool ok0 = (h[0] == -1.f && h[1] == -1.f && h[2] == -3.f && h[3] == -3.f);
  bool ok1 = (h[4] == -1.f && h[5] == -1.f && h[6] == -3.f && h[7] == -3.f);
  std::printf("\n>>> GenColMajor 填法正确: %d ; GenRowMajor 填法正确（布局无关）: %d\n", (int)ok0, (int)ok1);
  return (ok0 && ok1) ? 0 : 2;
}
