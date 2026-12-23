"""P0/P1 measurement-layer check (review folder-14 §7.2).

Builds one real-input binary per variant that can time the SAME case two ways:

  FA_MODE=api    the public `custom_mha_fwd_*` entry, as before (allocates LSE/RNG
                 tensors per call, may include submit gaps)
  FA_MODE=graph  the same call captured once into a CUDA graph and replayed, i.e.
                 the launch path is fixed and the API bookkeeping is outside the
                 timed region (explicitly bounded: it measures graph replay)

Identity guard kept from the v5 build: `#error` unless FLASH_EXACT_ROW_MAX is on,
and the binary prints the capability line it was built with.  Trailing
`out.bin lse.bin` arguments still dump one-shot O/LSE from *this* binary.
"""
from pathlib import Path
import hashlib
import json
import re
import shlex
import shutil
import subprocess

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
FC = BASE / "cxx-tests/fwd_fourcell"
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"

BODY = r'''
#include "core.cuh"
#include <fstream>
#include <vector>
#include <string>
#include <cstring>

#ifndef FLASH_EXACT_ROW_MAX
#error "layer bench requires FLASH_EXACT_ROW_MAX"
#endif
#if !FLASH_EXACT_ROW_MAX
#error "layer bench requires the exact row max branch"
#endif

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

template <int HeadDim, bool IsCausal>
static void bench_files(const char *qp, const char *kp, const char *vp,
                        int batch, int seqlen, int heads, float scale,
                        int iter, int warmup, const char *outpath, const char *lsepath) {
  if (const char *s = std::getenv("FA_ITER")) iter = std::atoi(s);
  if (const char *s = std::getenv("FA_WARMUP")) warmup = std::atoi(s);
  const char *mode_s = std::getenv("FA_MODE");
  const bool use_graph = (mode_s && std::strcmp(mode_s, "graph") == 0);
  long n = (long)batch * (long)seqlen * (long)heads * (long)HeadDim;
  auto to_dev = [&](const char *p) {
    auto host = load_bin(p, n);
    auto t = at::from_blob(host.data(), {batch, seqlen, heads, HeadDim},
                           at::TensorOptions().dtype(at::kHalf)).clone();
    return t.to(at::kCUDA);
  };
  auto q = to_dev(qp), k = to_dev(kp), v = to_dev(vp);
  auto out = at::zeros({batch, seqlen, heads, HeadDim},
                       at::TensorOptions().dtype(at::kHalf).device(at::kCUDA));
  c10::optional<at::Tensor> out_opt = out;
  c10::optional<at::Tensor> alibi_null_opt = c10::nullopt;
  auto call = [&]() {
    if constexpr (IsCausal) {
      return custom_mha_fwd_causal<cute::half_t, HeadDim, 128, 128, 4>(
          q, k, v, out_opt, alibi_null_opt, 0.0, scale, -1, -1, 0.0, false,
          c10::nullopt, /*num_splits=*/1);
    } else {
      return custom_mha_fwd_noncausal<cute::half_t, HeadDim, 128, 128, 4>(
          q, k, v, out_opt, alibi_null_opt, 0.0, scale, -1, -1, 0.0, false,
          c10::nullopt, /*num_splits=*/1);
    }
  };
  std::printf("CAP exact_row_max=%d scale_consistent=%d s_residual=%d num_splits=1\n",
              (int)FLASH_EXACT_ROW_MAX, (int)FA_SCALE_CONSISTENT, (int)FA_S_RESIDUAL);
  for (int i = 0; i < warmup; ++i) (void)call();

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  float ms = -1.f;
  if (!use_graph) {
    cudaEventRecord(e0);
    for (int i = 0; i < iter; ++i) (void)call();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("MODE=api avg_ms=%.6f\n", ms / iter);
  } else {
    // capture is not allowed on the legacy default stream (error 900); use a pool
    // stream and warm the allocator on that same stream.
    at::cuda::CUDAStream side = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard guard(side);
    cudaStream_t stream = side.stream();
    for (int i = 0; i < warmup; ++i) (void)call();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    cudaError_t st = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (st != cudaSuccess) {
      std::printf("MODE=graph CAPTURE_FAILED_BEGIN %d\n", (int)st);
      return;
    }
    (void)call();
    st = cudaStreamEndCapture(stream, &graph);
    if (st != cudaSuccess || !graph) {
      std::printf("MODE=graph CAPTURE_FAILED_END %d\n", (int)st);
      return;
    }
    st = cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0);
    if (st != cudaSuccess || !gexec) {
      std::printf("MODE=graph INSTANTIATE_FAILED %d\n", (int)st);
      return;
    }
    size_t nodes = 0;
    cudaGraphGetNodes(graph, nullptr, &nodes);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iter; ++i) cudaGraphLaunch(gexec, stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("MODE=graph nodes=%zu avg_ms=%.6f\n", nodes, ms / iter);
  }
  std::printf("REALBENCH causal=%d shape=%dx%dx%dx%d scale=%.6f iter=%d warmup=%d\n",
              (int)IsCausal, batch, seqlen, heads, HeadDim, scale, iter, warmup);
  if (outpath && lsepath) {
    auto res = call();
    if (res.size() < 2) { std::fprintf(stderr, "unexpected return size\n"); std::exit(2); }
    dump_tensor(res[0], outpath);
    dump_tensor(res[1], lsepath);
    std::printf("DUMP %s %s\n", outpath, lsepath);
  }
}

int main(int argc, char **argv) {
  if (argc < 9) {
    std::fprintf(stderr,
                 "usage: %s <q.bin> <k.bin> <v.bin> <batch> <seqlen> <heads> <scale> <causal>"
                 " [out.bin lse.bin]   (env FA_MODE=api|graph, FA_ITER, FA_WARMUP)\n", argv[0]);
    return 2;
  }
  const char *qp = argv[1], *kp = argv[2], *vp = argv[3];
  int batch = std::atoi(argv[4]), seqlen = std::atoi(argv[5]), heads = std::atoi(argv[6]);
  float scale = (float)std::atof(argv[7]);
  int causal = std::atoi(argv[8]);
  const char *op = (argc >= 11) ? argv[9] : nullptr;
  const char *lp = (argc >= 11) ? argv[10] : nullptr;
  int iter = 100, warmup = 30;
  if (causal) bench_files<64, true>(qp, kp, vp, batch, seqlen, heads, scale, iter, warmup, op, lp);
  else bench_files<64, false>(qp, kp, vp, batch, seqlen, heads, scale, iter, warmup, op, lp);
  return 0;
}
'''
VARIANTS = {"layerbench-C": ("bench-h64-r0-r0-exact", "benches/hdim64-noncausal-r0-r0-exact.cu", 0, 0),
            "layerbench-Dc1": ("bench-h64-r12-r4-exact", "benches/hdim64-noncausal-r12-r4-exact.cu", 1, 1)}
manifest = {}
for tag, (target, kernel_rel, c0s, residual) in VARIANTS.items():
    d = FC / "build/CMakeFiles" / (target + ".dir")
    flags = (d / "flags.make").read_text()
    defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
    incs = [x for x in re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
            if "csrc/flash_attn/src" not in x]
    cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
    link = shlex.split((d / "link.txt").read_text())
    ktext = (FC / kernel_rel).read_text()
    idx = ktext.find("loop_bench_hdim64_c0")
    assert idx > 0
    preamble = ktext[:ktext.rfind("\n", 0, idx) + 1]
    src = V5 / (tag + ".cu")
    src.write_text("#define FA_SCALE_CONSISTENT %d\n#define FA_S_RESIDUAL %d\n" % (c0s, residual)
                   + preamble + BODY)
    obj, exe = V5 / (tag + ".o"), V5 / tag
    cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, "-DFLASH_EXACT_ROW_MAX=1",
           "-I" + str(V5 / "src"), "-I" + str(V5), *incs, "-c", str(src), "-o", str(obj)]
    print("BUILD", tag, flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (V5 / (tag + ".compile.log")).write_bytes(p.stdout)
    if p.returncode:
        print(p.stdout.decode()[-4000:], flush=True)
        raise SystemExit("compile failed: " + tag)
    lcmd, i, placed = [], 0, False
    while i < len(link):
        a = link[i]
        if a.endswith(".o"):
            b = a.split("/")[-1]
            if ("main-bench" in b) or ("hdim64" in b):
                if not placed:
                    lcmd.append(str(obj))
                    placed = True
            else:
                lcmd.append(a if Path(a).exists() else str(d / a))
        elif a == "-o":
            lcmd.extend(["-o", str(exe)])
            i += 1
        else:
            lcmd.append(a)
        i += 1
    assert placed
    p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (V5 / (tag + ".link.log")).write_bytes(p.stdout)
    if p.returncode:
        print(p.stdout.decode()[-4000:], flush=True)
        raise SystemExit("link failed: " + tag)
    manifest[tag] = {"sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                     "fa_scale_consistent": c0s, "fa_s_residual": residual}
    (V5 / "build_manifest_layerbench.json").write_text(json.dumps(manifest, indent=2))
    print("OK", tag, manifest[tag]["sha256"][:16], flush=True)
print("DONE", flush=True)
