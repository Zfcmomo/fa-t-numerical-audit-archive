"""Close the C0s round: amp1 case, prediction-vs-measured table, rebuild control,
and the instruction count of the patch.

Runs the four binaries on the amp1 sample (the only predicted case not yet run),
then compares every measured number with the model prediction that was written to
/tmp/model_c0s_faithful.json before any C0s binary existed.  Also checks that
Dv3ref reproduces D byte-for-byte, and counts SASS instructions per binary.
Existing outputs are measured, never overwritten.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess

import numpy as np

BASE = Path("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
            "flashattention-t/ampere")
INV = BASE / "cxx-tests/fwd_invariant"
V2 = BASE / "cxx-tests/fwd_validation_audit_v2"
ROOT = BASE / "cxx-tests/fwd_validation_audit_v3"
OUT = ROOT / "diagnostic_results"
SCALE = 0.125
BINS = {"D": INV / "build/bench-inv-h64-r12-r4-exact", "Dv3ref": ROOT / "Dv3ref",
        "Dc0s": ROOT / "Dc0s", "Dc0srn": ROOT / "Dc0srn"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref(q, k, v):
    b, s, h, d = q.shape
    O = np.empty(q.shape, np.float64)
    L = np.empty((b, h, s), np.float64)
    for hh in range(h):
        z = (q[:, :, hh, :].astype(np.float64) @ k[:, :, hh, :].astype(np.float64).transpose(0, 2, 1)) * SCALE
        m = z.max(-1)
        e = np.exp(z - m[..., None])
        su = e.sum(-1)
        O[:, :, hh, :] = e @ v[:, :, hh, :].astype(np.float64) / su[..., None]
        L[:, hh, :] = m + np.log(su)
    return O, L


def run_case(name, folder, shape, tags):
    q, k, v = [np.fromfile(folder / (c + ".bin"), "<f2").reshape(shape) for c in "qkv"]
    O, L = ref(q, k, v)
    tgt = OUT / name
    tgt.mkdir(parents=True, exist_ok=True)
    met = {}
    for tag in tags:
        op, lp = tgt / (tag + "_out.bin"), tgt / (tag + "_lse.bin")
        if not op.exists():
            active = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            if active:
                raise RuntimeError("GPU occupied")
            env = {a: b for a, b in os.environ.items()
                   if a not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
            cmd = [str(BINS[tag]), *[str(folder / (c + ".bin")) for c in "qkv"],
                   str(shape[0]), str(shape[1]), str(shape[2]), ".125", str(op), str(lp)]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            (tgt / (tag + ".log")).write_text(p.stdout + "\n" + p.stderr)
            p.check_returncode()
        else:
            print(name, tag, "already present, measuring only", flush=True)
        oo = np.fromfile(op, "<f4").reshape(shape)
        ll = np.fromfile(lp, "<f4").reshape(L.shape)
        ed, el = np.abs(oo - O), np.abs(ll - L)
        rel = float(np.linalg.norm(ed) / max(np.linalg.norm(O), 1e-30))
        met[tag] = {"O_max": float(ed.max()), "O_relL2": rel, "LSE_max": float(el.max()),
                    "finite": bool(np.isfinite(oo).all() and np.isfinite(ll).all()),
                    "pass": bool(np.isfinite(oo).all() and np.isfinite(ll).all()
                                 and ed.max() <= 0.01 and el.max() <= 0.01 and rel <= 0.01),
                    "exe_sha256": sha(BINS[tag]), "out_sha256": sha(op), "lse_sha256": sha(lp)}
        print(name, tag, "%.6f/%.6f" % (met[tag]["O_max"], met[tag]["LSE_max"]), flush=True)
    return met


print("== amp1 ==", flush=True)
AMP1 = run_case("synthetic_amp1", INV / "sweep/amp01.0_s0", (1, 1024, 4, 64),
                ["D", "Dv3ref", "Dc0s", "Dc0srn"])

print("\n== prediction vs measured (O_max / LSE_max) ==", flush=True)
pred = json.load(open("/tmp/model_c0s_faithful.json"))
res = json.load(open(OUT / "results_v3.json"))
res["synthetic_amp1"] = {"shape": [1, 1024, 4, 64], "metrics": AMP1}
(OUT / "results_v3.json").write_text(json.dumps(res, indent=2))
rows = []
for case, body in res.items():
    key = case.replace("synthetic_", "sweep/").replace("real_", "replay_matrix/")
    if case == "synthetic_amp1":
        key = "sweep/amp01.0_s0"
    r = {"case": case}
    for tag, mode in (("Dc0s", "rzc0s"), ("Dc0srn", "rnc0s")):
        m = body["metrics"].get(tag)
        if not m:
            continue
        pv = pred.get(key, {}).get(mode, {}).get("error_vs_ref")
        if pv:
            r[tag] = [m["O_max"], m["LSE_max"], pv[0], pv[1],
                      abs(m["O_max"] - pv[0]) / pv[0], abs(m["LSE_max"] - pv[1]) / pv[1]]
        else:
            r[tag] = [m["O_max"], m["LSE_max"], None, None, None, None]
    rows.append(r)
worst = 0.0
for r in rows:
    line = "%-16s " % r["case"]
    for tag in ("Dc0s", "Dc0srn"):
        v = r[tag]
        if v[2] is None:
            line += "%s meas %.6f/%.6f (no prediction)  " % (tag, v[0], v[1])
        else:
            line += "%s meas %.6f/%.6f pred %.6f/%.6f dev %.2f%%/%.2f%%  " % (
                tag, v[0], v[1], v[2], v[3], 100 * v[4], 100 * v[5])
            worst = max(worst, v[4], v[5])
    print(line, flush=True)
print("worst relative deviation from the pre-registered prediction: %.3f%%" % (100 * worst))

print("\n== rebuild control: Dv3ref vs D ==", flush=True)
for case in res:
    a = V2 / "diagnostic_results" / case
    b = OUT / case
    if not (a / "D_out.bin").exists():
        print(case, "no v2 D output")
        continue
    print("%-16s out %s  lse %s" % (
        case,
        "identical" if sha(a / "D_out.bin") == sha(b / "Dv3ref_out.bin") else "DIFFERENT",
        "identical" if sha(a / "D_lse.bin") == sha(b / "Dv3ref_lse.bin") else "DIFFERENT"))

print("\n== SASS instruction counts (whole binary) ==", flush=True)
pat = re.compile(r"^\s*/\*[0-9a-f]{4}\*/")
for tag, p in BINS.items():
    sass = subprocess.run(["cuobjdump", "-sass", str(p)], capture_output=True, text=True).stdout
    n = sum(1 for line in sass.splitlines() if pat.match(line))
    print("%-8s %s  %d" % (tag, sha(p)[:16], n), flush=True)
print("DONE", flush=True)
