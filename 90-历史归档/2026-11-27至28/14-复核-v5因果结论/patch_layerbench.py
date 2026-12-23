from pathlib import Path

p = Path("/tmp/build_layerbench.py")
s = p.read_text()
old1 = "  } else {\n    cudaStream_t stream = at::cuda::getCurrentCUDAStream();\n"
new1 = ("  } else {\n"
        "    // capture is not allowed on the legacy default stream (error 900); use a pool\n"
        "    // stream and warm the allocator on that same stream.\n"
        "    at::cuda::CUDAStream side = at::cuda::getStreamFromPool();\n"
        "    c10::cuda::CUDAStreamGuard guard(side);\n"
        "    cudaStream_t stream = side.stream();\n"
        "    for (int i = 0; i < warmup; ++i) (void)call();\n")
assert s.count(old1) == 1, s.count(old1)
s = s.replace(old1, new1)
old2 = ("    cudaEventRecord(e0);\n"
        "    for (int i = 0; i < iter; ++i) cudaGraphLaunch(gexec, stream);\n"
        "    cudaEventRecord(e1);\n")
new2 = ("    cudaEventRecord(e0, stream);\n"
        "    for (int i = 0; i < iter; ++i) cudaGraphLaunch(gexec, stream);\n"
        "    cudaEventRecord(e1, stream);\n")
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2)
p.write_text(s)
print("patched")
