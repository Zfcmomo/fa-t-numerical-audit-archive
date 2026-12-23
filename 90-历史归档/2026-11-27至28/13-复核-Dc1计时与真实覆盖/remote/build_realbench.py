"""Real-input bench entry: time the kernel on cached Q/K/V files instead of at::rand.

`bench_fwd_fp16` in fwd_scan64/benches/core.cuh always builds `at::rand` tensors and
passes softmax_scale = 1.0, so every timing number so far describes synthetic input
at scale 1 while every correctness number uses scale=1/8 on real QKV.  This adds the
missing entry point: same timing loop (CUDA events, FA_ITER/FA_WARMUP), but the
tensors come from the .bin files and the scale is a command-line argument.

Builds two binaries:
  realbench-C    from the pristine shared headers (unpatched C)
  realbench-Dc1  from fwd_validation_audit_v4/src with FA_SCALE_CONSISTENT=1,
                 FA_S_RESIDUAL=1
Both are single-TU builds whose main is in the same file.  The kernel TU's macro
preamble (FLASHATTENTION_DISABLE_*, LOOP*_RATIO, USE_MMA_SOFTMAX) is reused; its
shape-sweep function is cut off so only the file-input instantiation is compiled.
"""
from pathlib import Path
import hashlib
import json
import re
import shlex
import subprocess

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
FC = BASE / "cxx-tests/fwd_fourcell"
V4 = BASE / "cxx-tests/fwd_validation_audit_v4"

BODY = r'''
#include "core.cuh"
#include <fstream>
#include <vector>
#include <string>

static std::vector<at::Half> load_bin(const std::string &p, long n) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(2); }
  std::vector<at::Half> v((size_t)n);
  f.read(reinterpret_cast<char *>(v.data()), (std::streamsize)(n * (long)sizeof(at::Half)));
  if (!f) { std::fprintf(stderr, "short read %s\n", p.c_str()); std::exit(2); }
  return v;
}

template <int HeadDim, bool IsCausal>
static void bench_files(const char *qp, const char *kp, const char *vp,
                        int batch, int seqlen, int heads, float scale,
                        int iter, int warmup) {
  if (const char *s = std::getenv("FA_ITER")) iter = std::atoi(s);
  if (const char *s = std::getenv("FA_WARMUP")) warmup = std::atoi(s);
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
  auto run = [&]() {
    if constexpr (IsCausal) {
      custom_mha_fwd_causal<cute::half_t, HeadDim, 128, 128, 4>(
          q, k, v, out_opt, alibi_null_opt, 0.0, scale, -1, -1, 0.0, false,
          c10::nullopt, 0);
    } else {
      custom_mha_fwd_noncausal<cute::half_t, HeadDim, 128, 128, 4>(
          q, k, v, out_opt, alibi_null_opt, 0.0, scale, -1, -1, 0.0, false,
          c10::nullopt, 0);
    }
  };
  for (int i = 0; i < warmup; ++i) run();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < iter; ++i) run();
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  std::printf("REALBENCH causal=%d shape=%dx%dx%dx%d scale=%.6f iter=%d warmup=%d avg_ms=%.6f\n",
              (int)IsCausal, batch, seqlen, heads, HeadDim, scale, iter, warmup, ms / iter);
}

int main(int argc, char **argv) {
  if (argc < 9) {
    std::fprintf(stderr,
                 "usage: %s <q.bin> <k.bin> <v.bin> <batch> <seqlen> <heads> <scale> <causal>\n",
                 argv[0]);
    return 2;
  }
  const char *qp = argv[1], *kp = argv[2], *vp = argv[3];
  int batch = std::atoi(argv[4]), seqlen = std::atoi(argv[5]), heads = std::atoi(argv[6]);
  float scale = (float)std::atof(argv[7]);
  int causal = std::atoi(argv[8]);
  int iter = 100, warmup = 30;
  if (causal) bench_files<64, true>(qp, kp, vp, batch, seqlen, heads, scale, iter, warmup);
  else bench_files<64, false>(qp, kp, vp, batch, seqlen, heads, scale, iter, warmup);
  return 0;
}
'''
VARIANTS = {"realbench-C": ("bench-h64-r0-r0-exact", "benches/hdim64-noncausal-r0-r0-exact.cu",
                            "pristine", 0, 0),
            "realbench-Dc1": ("bench-h64-r12-r4-exact", "benches/hdim64-noncausal-r12-r4-exact.cu",
                              "v4", 1, 1)}
manifest = {}
for tag, (target, kernel_rel, hdr, c0s, residual) in VARIANTS.items():
    d = FC / "build/CMakeFiles" / (target + ".dir")
    flags = (d / "flags.make").read_text()
    defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
    incs = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
    if hdr == "v4":
        incs = [x for x in incs if "csrc/flash_attn/src" not in x]
        extra_inc = ["-I" + str(V4 / "src"), "-I" + str(V4)]
    else:
        extra_inc = []
    cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
    link = shlex.split((d / "link.txt").read_text())
    kernel_text = (FC / kernel_rel).read_text()
    idx = kernel_text.find("loop_bench_hdim64_c0")
    assert idx > 0, "sweep function not found in " + kernel_rel
    preamble = kernel_text[:kernel_text.rfind("\n", 0, idx) + 1]
    src = V4 / (tag + ".cu")
    src.write_text("#define FA_SCALE_CONSISTENT %d\n#define FA_S_RESIDUAL %d\n" % (c0s, residual)
                   + preamble + BODY)
    print("preamble lines:", preamble.count("\n"), flush=True)
    obj, exe = V4 / (tag + ".o"), V4 / tag
    cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, *extra_inc, *incs,
           "-c", str(src), "-o", str(obj)]
    print("BUILD", tag, flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (V4 / (tag + ".compile.log")).write_bytes(p.stdout)
    if p.returncode:
        print(p.stdout.decode()[-3000:], flush=True)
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
    assert placed, "object slot not found in link line"
    p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (V4 / (tag + ".link.log")).write_bytes(p.stdout)
    if p.returncode:
        print(p.stdout.decode()[-3000:], flush=True)
        raise SystemExit("link failed: " + tag)
    manifest[tag] = {"sha256": hashlib.sha256(exe.read_bytes()).hexdigest()[:16],
                     "header_source": hdr, "fa_scale_consistent": c0s, "fa_s_residual": residual}
    (V4 / "build_manifest_realbench.json").write_text(json.dumps(manifest, indent=2))
    print("OK", tag, manifest[tag]["sha256"], flush=True)
print("DONE", flush=True)
