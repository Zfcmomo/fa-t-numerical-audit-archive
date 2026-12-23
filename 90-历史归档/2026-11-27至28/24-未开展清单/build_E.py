"""Build v5bench-E: torch SDPA from C++, same event loop as the custom kernels.

Reuses the compile/link lines of the bench-h64-r12-r4-exact target (same torch headers,
same rpath) but replaces its object with ours; the custom kernel object is dropped from
the link because E never calls it.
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
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"
OUT = Path(__file__).resolve().parent

src = OUT / "v5bench-E.cu"
dst_src = V5 / "v5bench-E.cu"
dst_src.write_text(src.read_text())

target = "bench-h64-r12-r4-exact"
d = FC / "build/CMakeFiles" / (target + ".dir")
flags = (d / "flags.make").read_text()
defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
incs = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
incs = [x for x in incs if "csrc/flash_attn/src" not in x]
cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
link = shlex.split((d / "link.txt").read_text())

obj, exe = V5 / "v5bench-E.o", V5 / "v5bench-E"
cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, "-I" + str(V5 / "src"), "-I" + str(V5),
       *incs, "-c", str(dst_src), "-o", str(obj)]
p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(V5 / "v5bench-E.compile.log").write_bytes(p.stdout)
if p.returncode:
    print(p.stdout.decode()[-6000:])
    raise SystemExit("compile failed")

lcmd, i, placed = [], 0, False
while i < len(link):
    a = link[i]
    if a.endswith(".o"):
        b = a.split("/")[-1]
        if ("main-bench" in b) or ("hdim64" in b):
            if not placed:
                lcmd.append(str(obj))
                placed = True
            # drop the custom-kernel object and the harness main
        else:
            lcmd.append(a if Path(a).exists() else str(d / a))
    elif a == "-o":
        lcmd.extend(["-o", str(exe)])
        i += 1
    else:
        lcmd.append(a)
    i += 1
assert placed, "no object slot found"
p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(V5 / "v5bench-E.link.log").write_bytes(p.stdout)
if p.returncode:
    print(p.stdout.decode()[-6000:])
    raise SystemExit("link failed")

man = json.loads((V5 / "build_manifest_v5.json").read_text())
man["v5bench-E"] = {"sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                    "contract": "O only (torch SDPA)", "backend": "flash (autotuned by torch)",
                    "src": "v5bench-E.cu"}
(V5 / "build_manifest_v5.json").write_text(json.dumps(man, indent=2))
print("OK v5bench-E", man["v5bench-E"]["sha256"][:24])
