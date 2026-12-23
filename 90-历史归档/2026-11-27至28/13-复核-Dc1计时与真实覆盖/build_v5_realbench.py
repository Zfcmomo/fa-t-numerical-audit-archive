"""P0: rebuild the real-input timing binaries in a v5 tree with a verifiable identity.

Fixes from the folder-13 review:
  * C is no longer built against the pristine shared tree.  The pristine
    softmax_mma.h has no branch reading USE_EXACT_ROW_MAX, so that "C" was really a
    shared-max kernel.  All three variants are built from the *same* v5 snapshot and
    C differs only by R=(0,0) plus both compensation switches off.
  * A compile-time `#error` refuses any build where the exact-row-max branch is not
    compiled in, and the binary prints the capability line it was built with.
  * `num_splits=1` is forced (the correctness harness uses 1; the old entry used 0).
  * Optional trailing arguments dump one-shot O/LSE from *this* binary, so the
    timing binary's identity can be checked against the FP64 reference instead of
    trusting another harness.

Usage of the produced binaries:
  <exe> <q> <k> <v> <batch> <seqlen> <heads> <scale> <causal> [out.bin lse.bin]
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
V4 = BASE / "cxx-tests/fwd_validation_audit_v4"
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"

BODY = r'''
#include "core.cuh"
#include <fstream>
#include <vector>
#include <string>

#ifndef FLASH_EXACT_ROW_MAX
#error "v5 timing binaries must be compiled with FLASH_EXACT_ROW_MAX"
#endif
#if !FLASH_EXACT_ROW_MAX
#error "v5 timing binaries require the exact row max branch to be active"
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
  std::printf("CAP exact_row_max=%d scale_consistent=%d s_residual=%d num_splits=1\n",
              (int)FLASH_EXACT_ROW_MAX, (int)FA_SCALE_CONSISTENT, (int)FA_S_RESIDUAL);
  std::printf("REALBENCH causal=%d shape=%dx%dx%dx%d scale=%.6f iter=%d warmup=%d avg_ms=%.6f\n",
              (int)IsCausal, batch, seqlen, heads, HeadDim, scale, iter, warmup, ms / iter);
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
                 " [out.bin lse.bin]\n", argv[0]);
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
VARIANTS = {"v5bench-C": ("bench-h64-r0-r0-exact", "benches/hdim64-noncausal-r0-r0-exact.cu", 0, 0),
            "v5bench-Dc1": ("bench-h64-r12-r4-exact", "benches/hdim64-noncausal-r12-r4-exact.cu", 1, 1)}

V5.mkdir(exist_ok=True)
if not (V5 / "src").exists():
    shutil.copytree(V4 / "src", V5 / "src")
if not (V5 / "core_inv.cuh").exists():
    shutil.copy2(V4 / "core_inv.cuh", V5 / "core_inv.cuh")
manifest = {}
for tag, (target, kernel_rel, c0s, residual) in VARIANTS.items():
    d = FC / "build/CMakeFiles" / (target + ".dir")
    flags = (d / "flags.make").read_text()
    defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
    incs = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
    incs = [x for x in incs if "csrc/flash_attn/src" not in x]
    cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
    link = shlex.split((d / "link.txt").read_text())
    kernel_text = (FC / kernel_rel).read_text()
    idx = kernel_text.find("loop_bench_hdim64_c0")
    assert idx > 0, "sweep not found in " + kernel_rel
    preamble = kernel_text[:kernel_text.rfind("\n", 0, idx) + 1]
    src = V5 / (tag + ".cu")
    src.write_text("#define FA_SCALE_CONSISTENT %d\n#define FA_S_RESIDUAL %d\n" % (c0s, residual)
                   + preamble + BODY)
    obj, exe = V5 / (tag + ".o"), V5 / tag
    cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, "-DFLASH_EXACT_ROW_MAX=1",
           "-I" + str(V5 / "src"), "-I" + str(V5), *incs, "-c", str(src), "-o", str(obj)]
    print("BUILD", tag, "with -DFLASH_EXACT_ROW_MAX=1 (the #error guards it)", flush=True)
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
                     "fa_scale_consistent": c0s, "fa_s_residual": residual,
                     "src": src.name,
                     "softmax_mma_h_sha256": hashlib.sha256(
                         (V5 / "src/softmax_mma.h").read_bytes()).hexdigest()}
    (V5 / "build_manifest_v5.json").write_text(json.dumps(manifest, indent=2))
    print("OK", tag, manifest[tag]["sha256"][:16], flush=True)
print("DONE", flush=True)
