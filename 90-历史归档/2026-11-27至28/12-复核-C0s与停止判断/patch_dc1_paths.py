"""Apply the T1-path fix to the remote copy of build_and_run_dc1.py."""
from pathlib import Path

p = Path("/tmp/build_and_run_dc1.py")
s = p.read_text()

old1 = '''def load(folder, kind, shape):
    if kind == "qkv":
        return [np.fromfile(folder / (c + ".bin"), "<f2").reshape(shape) for c in "qkv"]
    return [np.fromfile(folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % c), "<f2").reshape(shape)
            for c in "qkv"]'''
new1 = '''def paths(folder, kind):
    if kind == "qkv":
        return [folder / (c + ".bin") for c in "qkv"]
    return [folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % c) for c in "qkv"]


def load(folder, kind, shape):
    return [np.fromfile(p, "<f2").reshape(shape) for p in paths(folder, kind)]'''
assert s.count(old1) == 1, s.count(old1)
s = s.replace(old1, new1)

old2 = '            cmd = [str(exe), *[str(folder / (c + ".bin")) for c in "qkv"],'
new2 = '            cmd = [str(exe), *[str(p) for p in paths(folder, kind)],'
assert s.count(old2) == 1
s = s.replace(old2, new2)

old3 = '''                     "input_sha256": {c: (sha(folder / (c + ".bin")) if kind == "qkv"
                                          else sha(folder / ("qkv_%s_h64_s1024_b1_hd4.bin" % c)))
                                      for c in "qkv"},'''
new3 = '''                     "input_sha256": {c: sha(p) for c, p in zip("qkv", paths(folder, kind))},'''
assert s.count(old3) == 1
s = s.replace(old3, new3)

p.write_text(s)
print("patched ok")
