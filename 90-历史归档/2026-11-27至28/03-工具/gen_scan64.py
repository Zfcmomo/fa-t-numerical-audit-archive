#!/usr/bin/env python3
"""生成 hdim64 局部扫描工程（10 个配置，一个变体一个可执行文件）。

只动两行 ratio + CSV 标签，其余逐字节复制；core.cuh 从已有工程拷贝（已含 FA_ITER 等注入）。
"""
import os
import re
import shutil
import sys

ART = "/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere"
BENCH = os.path.join(ART, "cxx-tests/fwd_bench/benches/hdim64-noncausal.cu")
SRC_PROJ = os.path.join(ART, "cxx-tests/fwd_bench_sweep")
OUT = os.path.join(ART, "cxx-tests/fwd_scan64")

PAIRS = [(0, 0), (8, 4), (10, 4), (12, 0), (12, 2), (12, 4), (12, 6), (12, 8), (14, 4), (16, 4)]
MMA_N = 16

RE1 = re.compile(r"^(#define\s+LOOP1_ACCS_ILP_HORI_RATIO[ \t]+)(\d+)[ \t]*$", re.M)
RE2 = re.compile(r"^(#define\s+LOOP2_ACCS_ILP_HORI_RATIO[ \t]+)(\d+)[ \t]*$", re.M)

MAIN = """\
// 自动生成：hdim64 R1={r1} R2={r2}
#include <cstdio>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>
std::tuple<std::vector<std::string>, std::vector<std::vector<std::string>>> loop_bench_hdim64_c0();
int main(int argc, char** argv) {{
  auto [header, data] = loop_bench_hdim64_c0();
  const char* path = (argc > 1) ? argv[1] : "{tag}.csv";
  std::ofstream f(path);
  if (!f) {{ std::fprintf(stderr, "无法写入 %s\\n", path); return 1; }}
  f << "DataType,Comment,batchsize,nheads,seqlen,headdim,is_causal,time_ms\\n";
  for (auto const& r : data) {{
    for (size_t i = 0; i < r.size(); ++i) f << (i ? "," : "") << r[i];
    f << "\\n";
  }}
  std::fprintf(stderr, "[{tag}] rows=%zu -> %s\\n", data.size(), path);
  return 0;
}}
"""

CMAKE = """\
cmake_minimum_required(VERSION 3.21)
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to build for")
endif()
set(VENV_NAME ".venv" CACHE STRING "Name of the virtual environment")
set(PROJ_NAME "scan64")
set(CMAKE_UTILS_DIR "${CMAKE_CURRENT_LIST_DIR}/../cmake")
include(${CMAKE_UTILS_DIR}/cmakePrologue.cmake)
include(${CMAKE_UTILS_DIR}/utilFuncs.cmake)
project(${PROJ_NAME} LANGUAGES CXX CUDA)
include(${CMAKE_UTILS_DIR}/flashVenv.cmake)

function(add_ratio_variant tag src main_src)
  add_executable(${tag} ${main_src} ${src})
  target_compile_options(${tag} PRIVATE --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math)
  target_include_directories(${tag} PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(${tag} PRIVATE ${TORCH_LIBRARIES})
  target_include_directories(${tag} PRIVATE ${CUTLASS_INCLUDE_DIR})
  target_include_directories(${tag} PRIVATE ${CSRC_FLASH_ATTN_SRC_DIR})
  target_include_directories(${tag} PRIVATE ${CUSTOM_API_DIR})
endfunction()

"""


def main():
    src = open(BENCH).read()
    os.makedirs(os.path.join(OUT, "benches"), exist_ok=True)
    shutil.copy(os.path.join(SRC_PROJ, "benches/core.cuh"),
                os.path.join(OUT, "benches/core.cuh"))
    body, rows = [], []
    for r1, r2 in PAIRS:
        tag = "bench-h64-r%d-r%d" % (r1, r2)
        t = src
        for pat, val, name in ((RE1, r1, "LOOP1"), (RE2, r2, "LOOP2")):
            if len(pat.findall(t)) != 1:
                sys.exit("%s 命中数不为 1" % name)
            t = pat.sub(lambda m: "%s%d" % (m.group(1), val), t)
        t = t.replace('std::string("fa-t")',
                      'std::string("h64_r%d-%d_f%.2f-%.2f")' % (r1, r2, r1 / MMA_N, r2 / MMA_N))
        assert len(RE1.findall(t)) == 1 and int(RE1.findall(t)[0][1]) == r1
        assert int(RE2.findall(t)[0][1]) == r2
        name = "benches/hdim64-noncausal-r%d-%d.cu" % (r1, r2)
        open(os.path.join(OUT, name), "w").write(t)
        open(os.path.join(OUT, "main-%s.cu" % tag), "w").write(MAIN.format(r1=r1, r2=r2, tag=tag))
        body.append("add_ratio_variant(%s %s main-%s.cu)\n" % (tag, name, tag))
        rows.append("%s 64 %d %d %d %.3f %.3f" % (tag, r1, r2, MMA_N, r1 / MMA_N, r2 / MMA_N))
    open(os.path.join(OUT, "CMakeLists.txt"), "w").write(CMAKE + "\n".join(body))
    open(os.path.join(OUT, "variants.txt"), "w").write(
        "# tag hdim r1 r2 mma_n frac1 frac2\n" + "\n".join(rows) + "\n")
    print("生成 %d 个变体 -> %s" % (len(PAIRS), OUT))


if __name__ == "__main__":
    main()
