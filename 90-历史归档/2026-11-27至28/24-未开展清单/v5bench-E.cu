// v5bench-E: torch SDPA called from C++ with the same CUDA-event loop as the custom
// kernels.  Same language, same timing layer, same process-per-measurement shape.
// Contract: SDPA publishes O only, so this baseline is O-only (reported separately
// from the O+LSE candidates).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::vector<at::Half> load_bin(const std::string &p, long n) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(2); }
  std::vector<at::Half> v((size_t)n);
  f.read(reinterpret_cast<char *>(v.data()), (std::streamsize)(n * (long)sizeof(at::Half)));
  if (!f) { std::fprintf(stderr, "short read %s\n", p.c_str()); std::exit(2); }
  return v;
}

static void dump_tensor(const at::Tensor &t, const char *path) {
  auto f = t.to(at::kFloat).cpu().contiguous();
  std::ofstream o(path, std::ios::binary);
  if (!o) { std::fprintf(stderr, "cannot write %s\n", path); std::exit(2); }
  o.write(reinterpret_cast<const char *>(f.data_ptr<float>()),
          (std::streamsize)(f.numel() * (long)sizeof(float)));
}

static void bench(bool is_causal, const char *qp, const char *kp, const char *vp,
                  int batch, int seqlen, int heads, float scale, int iter, int warmup,
                  const char *outpath) {
  long n = (long)batch * (long)seqlen * (long)heads * 64;
  auto to_dev = [&](const char *p) {
    auto host = load_bin(p, n);
    auto t = at::from_blob(host.data(), {batch, seqlen, heads, 64},
                           at::TensorOptions().dtype(at::kHalf)).clone();
    return t.to(at::kCUDA);
  };
  auto q = to_dev(qp).transpose(1, 2).contiguous();   // (B,H,S,D)
  auto k = to_dev(kp).transpose(1, 2).contiguous();
  auto v = to_dev(vp).transpose(1, 2).contiguous();
  auto call = [&]() {
    return at::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0, is_causal,
                                            c10::optional<double>((double)scale));
  };
  for (int i = 0; i < warmup; ++i) (void)call();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < iter; ++i) (void)call();
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  std::printf("CAP backend=sdpa_cpp o_only=1 iter=%d warmup=%d\n", iter, warmup);
  std::printf("REALBENCH causal=%d shape=%dx%dx%dx64 scale=%.6f iter=%d warmup=%d avg_ms=%.6f\n",
              (int)is_causal, batch, seqlen, heads, scale, iter, warmup, ms / iter);
  if (outpath) {
    auto o = call();
    // SDPA returns (B,H,S,D); reference and the other benches use (B,S,H,D)
    dump_tensor(o.transpose(1, 2).contiguous(), outpath);
    std::printf("DUMP %s\n", outpath);
  }
}

int main(int argc, char **argv) {
  if (argc < 9) {
    std::fprintf(stderr,
                 "usage: %s <q.bin> <k.bin> <v.bin> <batch> <seqlen> <heads> <scale> <causal>"
                 " [out.bin]\n", argv[0]);
    return 2;
  }
  int batch = std::atoi(argv[4]), seqlen = std::atoi(argv[5]), heads = std::atoi(argv[6]);
  float scale = (float)std::atof(argv[7]);
  int causal = std::atoi(argv[8]);
  const char *op = (argc >= 10) ? argv[9] : nullptr;
  int iter = 2000, warmup = 200;
  if (const char *s = std::getenv("FA_ITER")) iter = std::atoi(s);
  if (const char *s = std::getenv("FA_WARMUP")) warmup = std::atoi(s);
  bench(causal != 0, argv[1], argv[2], argv[3], batch, seqlen, heads, scale, iter, warmup, op);
  return 0;
}
