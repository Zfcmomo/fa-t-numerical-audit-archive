"""§7.2 bounded measurement-layer check on ONE fixed causal case.

Fixed before running (and not to be changed after seeing results):
  case    = L2W0 assembled to H12 (G0+G1+G2 on the head axis), B1, S=1024, d=64,
            scale=1/8, causal=1
  variants= C, Dc1, sham (a byte copy of the C binary)
  layers  = API-level and CUDA-graph replay of the same call
  blocks  = three separate idle measurement blocks, 7 rounds each
  order   = the whole task list permuted, then fully reversed
  raw     = every run kept, plus GPU state before/after each round

Identity gate first: each binary dumps O/LSE for this exact case and must match the
FP64 reference (max abs and per-head relL2) before any timing is compared.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import os
import random
import re
import shutil
import statistics
import subprocess

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
V5 = BASE / "cxx-tests/fwd_validation_audit_v5"
CASE = V5 / "h12" / "L2W0"          # [1,1024,12,64]
SHAPE = (1, 1024, 12, 64)
SCALE = 0.125
CAUSAL = 1
TOL = 1e-2
RX = re.compile(r"avg_ms=([0-9.eE+-]+)")
MODES = ["api", "graph"]


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def ref(q, k, v):
    b, s, h, d = q.shape
    O = np.empty(q.shape, np.float64)
    L = np.empty((b, h, s), np.float64)
    mask = np.tri(s, dtype=bool)
    for hh in range(h):
        z = q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1) * SCALE
        z = np.where(mask, z, -np.inf)
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        su = e.sum(-1)
        O[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / su[..., None]
        L[:, hh, :] = m + np.log(su)
    return O, L



def gpu():
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader"], capture_output=True, text=True)
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return (p.stdout.strip() + " | procs:" + q.stdout.strip().replace("\n", ";")).strip(" |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--root", default=str(V5 / "timing" / "layer"))
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)

    exe = {"C": V5 / "layerbench-C", "Dc1": V5 / "layerbench-Dc1"}
    for p in exe.values():
        if not p.exists():
            print("missing", p)
            return 2
    exe["sham"] = root / "sham-copy"
    shutil.copy2(exe["C"], exe["sham"])
    os.chmod(exe["sham"], 0o755)

    # ---------- identity gate ----------
    q, k, v = [np.fromfile(CASE / (c + ".bin"), "<f2").reshape(SHAPE) for c in "qkv"]
    O, L = ref(q, k, v)
    ident = {}
    for tag, e in exe.items():
        op, lp = root / (tag + "_out.bin"), root / (tag + "_lse.bin")
        env = dict(os.environ, FA_ITER="20", FA_WARMUP="5", FA_MODE="api")
        p = subprocess.run([str(e), str(CASE / "q.bin"), str(CASE / "k.bin"), str(CASE / "v.bin"),
                            "1", "1024", "12", str(SCALE), str(CAUSAL), str(op), str(lp)],
                           env=env, capture_output=True, text=True, timeout=300)
        if p.returncode:
            print("identity run failed", tag, p.stderr[-400:])
            return 3
        oo = np.fromfile(op, "<f4").reshape(SHAPE).astype(np.float64)
        ll = np.fromfile(lp, "<f4").reshape(L.shape).astype(np.float64)
        ed, el = np.abs(oo - O), np.abs(ll - L)
        rel_h = [float(np.linalg.norm(ed[0, :, hh, :]) / max(np.linalg.norm(O[0, :, hh, :]), 1e-30))
                 for hh in range(SHAPE[2])]
        ok = bool(ed.max() <= TOL and el.max() <= TOL and max(rel_h) <= TOL)
        ident[tag] = {"O_max": float(ed.max()), "LSE_max": float(el.max()),
                      "relL2_head_max": max(rel_h), "pass": ok,
                      "exe_sha256": sha(e), "cap": [ln for ln in p.stdout.splitlines()
                                                    if ln.startswith("CAP")]}
        print("identity %-5s O %.6f LSE %.6f relL2_head %.6f %s"
              % (tag, ed.max(), el.max(), max(rel_h), "PASS" if ok else "FAIL"), flush=True)
    (root / "identity_layer.json").write_text(json.dumps(ident, indent=2))
    if not all(r["pass"] for r in ident.values()):
        print("identity gate failed for at least one variant; not timing")
        return 4

    # ---------- timing ----------
    per = {}
    gpu_log = []
    for ses in range(1, a.sessions + 1):
        if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip():
            print("GPU busy before session %d; aborting" % ses)
            return 5
        units = [(t, m) for t in exe for m in MODES]
        for r in range(1, a.rounds + 1):
            g0 = gpu()
            order = random.Random(a.seed + ses * 100 + r).sample(units, len(units))
            for tag, mode in order + order[::-1]:
                env = dict(os.environ, FA_ITER=str(a.iter), FA_WARMUP=str(a.warmup), FA_MODE=mode)
                p = subprocess.run([str(exe[tag]), str(CASE / "q.bin"), str(CASE / "k.bin"),
                                    str(CASE / "v.bin"), "1", "1024", "12", str(SCALE), str(CAUSAL)],
                                   env=env, capture_output=True, text=True, timeout=300)
                key = "%s|%s|s%d|r%d" % (tag, mode, ses, r)
                m = RX.search(p.stdout)
                if p.returncode or not m:
                    per.setdefault(key, []).append(None)
                else:
                    per.setdefault(key, []).append(float(m.group(1)))
            gpu_log.append({"session": ses, "round": r, "gpu_before": g0, "gpu_after": gpu()})
            (root / "layer_ckpt.json").write_text(json.dumps({"per": per, "gpu": gpu_log}, indent=2))
        print("session %d/%d done" % (ses, a.sessions), flush=True)

    # ---------- aggregation ----------
    def ratio(tag, mode, ses, r):
        c = per.get("C|%s|s%d|r%d" % (mode, ses, r))
        d = per.get("%s|%s|s%d|r%d" % (tag, mode, ses, r))
        if not c or not d or c[0] is None or d[0] is None:
            return None
        return c[0] / d[0]

    out = {"case": "L2W0/H12/B1/S1024/d64/scale=0.125/causal", "identity": ident,
           "protocol": {"sessions": a.sessions, "rounds": a.rounds, "iter": a.iter,
                        "warmup": a.warmup, "order": "whole task list permuted then reversed",
                        "modes": MODES}, "summary": {}, "per_run_ms": per}
    print("\n%-6s %-7s %10s %26s" % ("var", "layer", "vs C", "95% CI (block over rounds)"))
    for mode in MODES:
        for tag in ("Dc1", "sham"):
            rs = [x for x in (ratio(tag, mode, s, r) for s in range(1, a.sessions + 1)
                              for r in range(1, a.rounds + 1)) if x]
            if not rs:
                continue
            g = math.exp(sum(math.log(x) for x in rs) / len(rs))
            rng = random.Random(a.seed)
            boot = sorted(math.exp(sum(math.log(x) for x in
                                       [rs[rng.randrange(len(rs))] for _ in rs]) / len(rs)) - 1
                          for _ in range(20000))
            lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]
            key = "%s|%s" % (tag, mode)
            out["summary"][key] = {"pct": round((g - 1) * 100, 3),
                                   "ci": [round(lo * 100, 3), round(hi * 100, 3)],
                                   "n": len(rs),
                                   "all_same_sign": all(x > 1 for x in rs) or all(x < 1 for x in rs)}
            print("%-6s %-7s %+9.3f%%  [%+8.3f, %+8.3f]  n=%d%s"
                  % (tag, mode, (g - 1) * 100, lo * 100, hi * 100, len(rs),
                     "" if out["summary"][key]["all_same_sign"] else "  (mixed signs)"))
    (root / "layer_summary.json").write_text(json.dumps(out, indent=2))
    print("\nwritten:", root / "layer_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
