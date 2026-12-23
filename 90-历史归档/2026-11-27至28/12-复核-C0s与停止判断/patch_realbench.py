from pathlib import Path

p = Path("/tmp/build_realbench.py")
s = p.read_text()

old1 = '''VARIANTS = {"realbench-C": ("bench-h64-r0-r0-exact", "pristine", 0, 0),
            "realbench-Dc1": ("bench-h64-r12-r4-exact", "v4", 1, 1)}
manifest = {}
for tag, (target, hdr, c0s, residual) in VARIANTS.items():'''
new1 = '''VARIANTS = {"realbench-C": ("bench-h64-r0-r0-exact", "benches/hdim64-noncausal-r0-r0-exact.cu",
                            "pristine", 0, 0),
            "realbench-Dc1": ("bench-h64-r12-r4-exact", "benches/hdim64-noncausal-r12-r4-exact.cu",
                              "v4", 1, 1)}
manifest = {}
for tag, (target, kernel_rel, hdr, c0s, residual) in VARIANTS.items():'''
assert s.count(old1) == 1
s = s.replace(old1, new1)

old2 = '''    src = V4 / (tag + ".cu")
    src.write_text("#define FA_SCALE_CONSISTENT %d\\n#define FA_S_RESIDUAL %d\\n" % (c0s, residual)
                   + BODY)'''
new2 = '''    kernel_text = (FC / kernel_rel).read_text()
    idx = kernel_text.find("loop_bench_hdim64_c0")
    assert idx > 0, "sweep function not found in " + kernel_rel
    preamble = kernel_text[:kernel_text.rfind("\\n", 0, idx) + 1]
    src = V4 / (tag + ".cu")
    src.write_text("#define FA_SCALE_CONSISTENT %d\\n#define FA_S_RESIDUAL %d\\n" % (c0s, residual)
                   + preamble + BODY)
    print("preamble lines:", preamble.count("\\n"), flush=True)'''
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2)

p.write_text(s)
print("patched ok")
