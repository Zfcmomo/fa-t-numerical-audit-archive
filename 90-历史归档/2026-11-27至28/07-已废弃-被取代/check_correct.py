"""远端：顺序对每个变体做逐元素正确性检查（hdim64，同一份 randn 输入）。"""
import csv, glob, hashlib, os, subprocess, sys, tempfile

BUILD = sys.argv[1]
OUT = sys.argv[2]
EXES = sorted(p for p in glob.glob(os.path.join(BUILD, "bench-*")) if not p.endswith(".csv"))
BASE = "bench-h64-r0-r0"
os.makedirs(OUT, exist_ok=True)

rows = []
dump = tempfile.mkdtemp(dir="/dev/shm")
try:
    for exe in EXES:
        tag = os.path.basename(exe)
        d = os.path.join(dump, tag)
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ, FA_DUMP_DIR=d, FA_DUMP_SEQLEN="1024",
                   FA_CORRECTNESS="1", FA_ITER="1", FA_WARMUP="0")
        p = subprocess.run([exe, os.path.join(d, "o.csv")], capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print("FAIL", tag, p.returncode, p.stderr[-300:])
            continue
        rows.append((tag, d))
        print("dumped", tag)

    base_dir = dict(rows).get(BASE)
    if not base_dir:
        sys.exit("缺少基线落盘")
    qh = hashlib.md5(open(os.path.join(base_dir, "ref_h64_s1024_q.bin"), "rb").read()).hexdigest()[:12]
    kh = hashlib.md5(open(os.path.join(base_dir, "ref_h64_s1024_k.bin"), "rb").read()).hexdigest()[:12]
    vh = hashlib.md5(open(os.path.join(base_dir, "ref_h64_s1024_v.bin"), "rb").read()).hexdigest()[:12]

    import numpy as np
    import torch
    b, s, h, d_ = 16, 1024, 32, 64
    g = lambda n: np.fromfile(os.path.join(base_dir, "ref_h64_s1024_%s.bin" % n),
                              dtype=np.float32).reshape(b, s, h, d_)
    q, k, v = g("q"), g("k"), g("v")
    sc = 1.0 / np.sqrt(d_)
    NH = 4
    ref = np.zeros((b, s, NH, d_))
    with torch.no_grad():
        for hh in range(NH):
            qq = torch.from_numpy(q[:, :, hh, :].copy()).cuda().double()
            kk = torch.from_numpy(k[:, :, hh, :].copy()).cuda().double()
            vv = torch.from_numpy(v[:, :, hh, :].copy()).cuda().double()
            ref[:, :, hh, :] = (torch.softmax(qq @ kk.transpose(-1, -2) * sc, dim=-1) @ vv).cpu().numpy()
    rn = np.linalg.norm(ref.reshape(-1))

    print("\n输入 q/k/v md5(h64 s=1024): %s %s %s" % (qh, kh, vh))
    print("%-22s %10s %9s %9s %10s %5s" % ("variant", "max|Δ|", "rel_max", "rel_L2", "中位|Δ|", "NaN"))
    res = []
    for tag, d in rows:
        o = np.fromfile(os.path.join(d, "ref_h64_s1024_out.bin"), dtype=np.float32)
        o = o.reshape(b, s, h, d_)[:, :, :NH, :].astype(np.float64)
        nan = int((~np.isfinite(o)).sum())
        e = np.abs(o - ref)
        om = np.abs(ref).max()
        r = (tag, e.max(), e.max() / om, np.linalg.norm(o - ref) / rn, np.median(e), nan)
        res.append(r)
        print("%-22s %10.3e %9.3e %9.3e %10.3e %5d" % r)

    with open(os.path.join(OUT, "correctness.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "max_abs", "rel_max", "rel_L2", "median_abs", "nan"])
        w.writerow(["INPUT_QKV_MD5", qh, kh, vh, "", ""])
        for r in res:
            w.writerow([r[0]] + ["%.6e" % x for x in r[1:5]] + [r[5]])
    print("\n写出", os.path.join(OUT, "correctness.csv"))
finally:
    subprocess.run(["rm", "-rf", dump])
