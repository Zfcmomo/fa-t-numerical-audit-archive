"""Build v5bench-D (TF32-affine = R(12,4), both compensation switches off).

Same v5 snapshot, same harness and same flags as v5bench-Dc1; only the two leading
defines change from 1/1 to 0/0.  The #error guards still require -DFLASH_EXACT_ROW_MAX=1.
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

src_c = (V5 / "v5bench-Dc1.cu").read_text()
head, sep, tail = src_c.partition("#define FA_S_RESIDUAL 1\n")
assert sep, "unexpected header layout"
assert head.startswith("#define FA_SCALE_CONSISTENT 1\n"), head[:80]
new = ("#define FA_SCALE_CONSISTENT 0\n#define FA_S_RESIDUAL 0\n" + tail)
(V5 / "v5bench-D.cu").write_text(new)
assert new.count("LOOP1_ACCS_ILP_HORI_RATIO                   12") == 1
assert new.count("LOOP2_ACCS_ILP_HORI_RATIO                   4") == 1
print("wrote v5bench-D.cu (ratios stay 12/4, both switches 0)")

target = "bench-h64-r12-r4-exact"
d = FC / "build/CMakeFiles" / (target + ".dir")
flags = (d / "flags.make").read_text()
defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
incs = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
incs = [x for x in incs if "csrc/flash_attn/src" not in x]
cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
link = shlex.split((d / "link.txt").read_text())

src, obj, exe = V5 / "v5bench-D.cu", V5 / "v5bench-D.o", V5 / "v5bench-D"
cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, "-DFLASH_EXACT_ROW_MAX=1",
       "-I" + str(V5 / "src"), "-I" + str(V5), *incs, "-c", str(src), "-o", str(obj)]
p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(V5 / "v5bench-D.compile.log").write_bytes(p.stdout)
if p.returncode:
    print(p.stdout.decode()[-3000:])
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
        else:
            lcmd.append(a if Path(a).exists() else str(d / a))
    elif a == "-o":
        lcmd.extend(["-o", str(exe)])
        i += 1
    else:
        lcmd.append(a)
    i += 1
assert placed, "no kernel object slot found in link line"
p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(V5 / "v5bench-D.link.log").write_bytes(p.stdout)
if p.returncode:
    print(p.stdout.decode()[-3000:])
    raise SystemExit("link failed")

man = json.loads((V5 / "build_manifest_v5.json").read_text())
man["v5bench-D"] = {
    "sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
    "fa_scale_consistent": 0, "fa_s_residual": 0, "src": "v5bench-D.cu",
    "softmax_mma_h_sha256": hashlib.sha256((V5 / "src/softmax_mma.h").read_bytes()).hexdigest(),
    "note": "rowwise max + TF32 S affine with R=(12,4); no compensation (this is D)",
}
(V5 / "build_manifest_v5.json").write_text(json.dumps(man, indent=2))
print("OK v5bench-D", man["v5bench-D"]["sha256"][:24])
