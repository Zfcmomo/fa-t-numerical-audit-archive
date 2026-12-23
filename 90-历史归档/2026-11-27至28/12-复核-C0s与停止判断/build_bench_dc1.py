"""Build bench-mode binaries for Dc0s and Dc1 in the v4 isolated tree.

The v4 binaries built so far use `invariant_main` (correctness only).  Timing needs
the four-cell bench TU pair: `benches/hdim64-noncausal-r12-r4-exact.cu` (kernel +
shape sweep) and `main-bench-h64-r12-r4-exact.cu` (writes the CSV).  Here both are
compiled against `fwd_validation_audit_v4/src` so the patched headers are used.

Variants: bench-c0s (FA_SCALE_CONSISTENT=1, FA_S_RESIDUAL=0) and
bench-dc1 (1, 1).  C and D bench binaries already exist in fwd_fourcell/build.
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
DIR = FC / "build/CMakeFiles/bench-h64-r12-r4-exact.dir"


def sha(p):
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


flags = (DIR / "flags.make").read_text()
defs = re.search(r"CUDA_DEFINES = (.*)", flags)[1].split()
incs = re.search(r"CUDA_INCLUDES = (.*)", flags)[1].split()
# drop the shared flash header dir (we compile against v4/src) but KEEP the fourcell
# paths, because the bench TU needs `core.cuh` from there.
incs = [x for x in incs if "csrc/flash_attn/src" not in x]
cflags = re.search(r"CUDA_FLAGS = (.*)", flags)[1].split()
link = shlex.split((DIR / "link.txt").read_text())

kernel_src = FC / "benches/hdim64-noncausal-r12-r4-exact.cu"
main_src = FC / "main-bench-h64-r12-r4-exact.cu"
kernel_text = kernel_src.read_text()

VARIANTS = {"bench-c0s": (1, 0), "bench-dc1": (1, 1)}
manifest = {}
for tag, (c0s, residual) in VARIANTS.items():
    ksrc = V4 / (tag + ".cu")
    ksrc.write_text("#define FA_SCALE_CONSISTENT %d\n#define FA_S_RESIDUAL %d\n"
                    "#define AUDIT_CAUSAL 0\n#define AUDIT_ROUND_TF32 0\n" % (c0s, residual)
                    + kernel_text)
    kobj, mobj = V4 / (tag + ".kernel.o"), V4 / (tag + ".main.o")
    exe = V4 / tag
    if not kobj.exists():
        cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags,
               "-I" + str(V4 / "src"), "-I" + str(V4), *incs, "-c", str(ksrc), "-o", str(kobj)]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (V4 / (tag + ".compile.log")).write_bytes(p.stdout)
        if p.returncode:
            print(p.stdout.decode()[-3000:], flush=True)
            raise SystemExit("kernel compile failed: " + tag)
    if not mobj.exists():
        cmd = ["/usr/local/cuda-12.4/bin/nvcc", *defs, *cflags, *incs,
               "-I" + str(FC), "-c", str(main_src), "-o", str(mobj)]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (V4 / (tag + ".main.log")).write_bytes(p.stdout)
        if p.returncode:
            print(p.stdout.decode()[-3000:], flush=True)
            raise SystemExit("main compile failed: " + tag)
    lcmd, i = [], 0
    while i < len(link):
        a = link[i]
        if a.endswith(".cu.o") or a.endswith(".o"):
            b = a.split("/")[-1]
            if "main-bench" in b:
                lcmd.append(str(mobj))
            elif "hdim64" in b:
                lcmd.append(str(kobj))
            else:
                lcmd.append(a if Path(a).exists() else str(DIR / a))
        elif a == "-o":
            lcmd.extend(["-o", str(exe)])
            i += 1
        else:
            lcmd.append(a)
        i += 1
    p = subprocess.run(lcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (V4 / (tag + ".link.log")).write_bytes(p.stdout)
    if p.returncode:
        print(p.stdout.decode()[-3000:], flush=True)
        raise SystemExit("link failed: " + tag)
    manifest[tag] = {"sha256": sha(exe), "fa_scale_consistent": c0s, "fa_s_residual": residual,
                     "link": lcmd[:6] + ["..."]}
    print("OK", tag, manifest[tag]["sha256"][:16], flush=True)
(V4 / "build_manifest_bench.json").write_text(json.dumps(manifest, indent=2))
print("DONE", flush=True)
