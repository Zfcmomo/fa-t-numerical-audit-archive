"""Independent re-check of the folder-11 review claims, run on the A100 host.

Two jobs:
  A) state of the tree: shared headers unchanged, isolated dir intact,
     every recorded binary / output hash still matches the file on disk;
  B) the span-indexing claim: recompute per-selection row span and max|logit|
     from the *actual* fp16 tensors the kernels were fed, with [S,D] per head,
     then correlate against the recorded D errors.

Nothing here writes to the shared csrc and nothing allocates a GPU context.
Writes /tmp/verify11_remote.json.
"""
import hashlib
import json
import os

import numpy as np

BASE = ("/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/"
        "flashattention-t/ampere")
AV2 = os.path.join(BASE, "cxx-tests/fwd_validation_audit_v2")
RM = os.path.join(BASE, "cxx-tests/fwd_invariant/replay_matrix")
SCALE = 0.125
S, H, D = 1024, 4, 64


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f16(path):
    a = np.fromfile(path, dtype=np.float16)
    assert a.size == S * H * D, (path, a.size)
    return a.reshape(S, H, D).astype(np.float64)


def walk(root, suffix=None):
    out = []
    for dp, _, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            if suffix is None or f.endswith(suffix):
                out.append(p)
    return out


A = {}

# ---------------------------------------------------------------- A. tree state
A["headers"] = {n: sha(os.path.join(BASE, "csrc/flash_attn/src", n)) for n in
                ("softmax_mma.h", "softmax_mma_acc_s_rescale.h")}
A["patched_backups_in_csrc"] = len(walk(os.path.join(BASE, "csrc"), ".bak"))

src = os.path.join(AV2, "src")
files = walk(src)
exts = {}
for p in files:
    e = os.path.splitext(p)[1]
    exts[e] = exts.get(e, 0) + 1
hdrs = [p for p in files if p.endswith((".h", ".cuh"))]
A["isolated_src_files"] = len(files)
A["isolated_src_bytes"] = sum(os.path.getsize(p) for p in files)
A["isolated_src_exts"] = exts
A["isolated_header_files"] = len(hdrs)
A["isolated_header_bytes"] = sum(os.path.getsize(p) for p in hdrs)

exes = {}
for p in walk(os.path.join(BASE, "cxx-tests")):
    if os.path.basename(p).startswith(".") or "." in os.path.basename(p):
        continue
    if os.access(p, os.X_OK) and os.path.getsize(p) > 100000:
        exes[p] = sha(p)
A["executables"] = {os.path.relpath(p, BASE): h for p, h in exes.items()}

# ------------------------------------------------- B. recorded hashes on disk
res_path = os.path.join(AV2, "diagnostic_results", "results.json")
res = json.load(open(res_path))
A["diagnostic_json_sha256"] = sha(res_path)

exe_ok, exe_bad, out_ok, out_bad = 0, [], 0, []
for case, body in res.items():
    for tag, m in body["metrics"].items():
        want = m.get("exe_sha256")
        if [p for p, h in exes.items() if h == want]:
            exe_ok += 1
        else:
            exe_bad.append((case, tag, want[:12]))
        for kind in ("out", "lse"):
            f = os.path.join(AV2, "diagnostic_results", case, "%s_%s.bin" % (tag, kind))
            key = "out_sha256" if kind == "out" else "lse_sha256"
            if os.path.exists(f) and sha(f) == m[key]:
                out_ok += 1
            else:
                out_bad.append((case, tag, kind, os.path.exists(f)))
A["n_runs"] = sum(len(b["metrics"]) for b in res.values())
A["exe_hash_resolved"] = exe_ok
A["exe_hash_missing"] = exe_bad
A["tensor_hash_ok"] = out_ok
A["tensor_hash_bad"] = out_bad

# ------------------------------------------------------- C. the span claim
mat = json.load(open(os.path.join(RM, "matrix.json")))
rows = []
for r in mat["rows"]:
    d = os.path.join(RM, "L%dW%dG%d" % (r["layer"], r["window"], r["group"]))
    q, k = f16(os.path.join(d, "q.bin")), f16(os.path.join(d, "k.bin"))
    sp, mx, spmed = [], [], []
    for h in range(H):
        s = q[:, h, :] @ k[:, h, :].T * SCALE          # [S,S] per head: correct axes
        rowspan = s.max(1) - s.min(1)
        sp.append(float(rowspan.max()))
        spmed.append(float(np.median(rowspan)))
        mx.append(float(np.abs(s).max()))
    key = "L%dW%dG%d" % (r["layer"], r["window"], r["group"])
    arr = {"%s_%s" % (t, k2): np.fromfile(os.path.join(d, "%s_%s.bin" % (t, k2)),
                                          dtype=np.float32)
           for t in "ABCD" for k2 in ("out", "lse")}
    rows.append({
        "key": key,
        "span_max_fixed": max(sp),
        "span_median_fixed": float(np.median(spmed)),
        "max_abs_logit_fixed": max(mx),
        "span_max_old": r["span_max"],
        "max_abs_logit_old": r["max_abs_logit"],
        "A_lse": r["variants"]["A"]["lse_max_abs"],
        "C_lse": r["variants"]["C"]["lse_max_abs"],
        "D_lse": r["variants"]["D"]["lse_max_abs"],
        "D_o": r["variants"]["D"]["o_max_abs"],
        "eq_BD_O": bool(np.array_equal(arr["B_out"], arr["D_out"])),
        "eq_BD_LSE": bool(np.array_equal(arr["B_lse"], arr["D_lse"])),
        "eq_AC_O": bool(np.array_equal(arr["A_out"], arr["C_out"])),
        "eq_AC_LSE": bool(np.array_equal(arr["A_lse"], arr["C_lse"])),
        "eq_BD_lse_max": bool(r["variants"]["B"]["lse_max_abs"]
                              == r["variants"]["D"]["lse_max_abs"]),
        "eq_AC_lse_max": bool(r["variants"]["A"]["lse_max_abs"]
                              == r["variants"]["C"]["lse_max_abs"]),
    })

sp = np.array([r["span_max_fixed"] for r in rows])
mx = np.array([r["max_abs_logit_fixed"] for r in rows])
d_lse = np.array([r["D_lse"] for r in rows])
d_o = np.array([r["D_o"] for r in rows])
old_sp = np.array([r["span_max_old"] for r in rows])
old_mx = np.array([r["max_abs_logit_old"] for r in rows])
med = np.array([r["span_median_fixed"] for r in rows])


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


A["corr"] = {
    "fixed_span_vs_D_lse": corr(sp, d_lse),
    "fixed_maxlogit_vs_D_lse": corr(mx, d_lse),
    "old_span_vs_D_lse": corr(old_sp, d_lse),
    "old_maxlogit_vs_D_lse": corr(old_mx, d_lse),
    "fixed_span_vs_D_o": corr(sp, d_o),
    "fixed_vs_old_span": corr(sp, old_sp),
}
A["dist"] = {
    "span_p50_p90_max": [float(np.percentile(sp, 50)), float(np.percentile(sp, 90)),
                         float(sp.max())],
    "maxlogit_p50_p90_max": [float(np.percentile(mx, 50)), float(np.percentile(mx, 90)),
                             float(mx.max())],
    "frac_selections_span_gt29": float((sp > 29).mean()),
    "frac_selections_median_gt29": float((med > 29).mean()),
}
A["equality"] = {
    "BD_O_bitwise": sum(r["eq_BD_O"] for r in rows),
    "BD_LSE_bitwise": sum(r["eq_BD_LSE"] for r in rows),
    "AC_O_bitwise": sum(r["eq_AC_O"] for r in rows),
    "AC_LSE_bitwise": sum(r["eq_AC_LSE"] for r in rows),
    "BD_lse_max_value_equal": sum(r["eq_BD_lse_max"] for r in rows),
    "AC_lse_max_value_equal": sum(r["eq_AC_lse_max"] for r in rows),
}
A["worst_span_units"] = sorted(
    ({"key": r["key"], "span": round(r["span_max_fixed"], 3),
      "maxlogit": round(r["max_abs_logit_fixed"], 3),
      "D_lse": r["D_lse"], "D_o": r["D_o"]} for r in rows),
    key=lambda x: -x["span"])[:5]
A["L1W0G0"] = next({k: v for k, v in r.items() if k != "key"}
                   for r in rows if r["key"] == "L1W0G0")
A["rows"] = rows

out = "/tmp/verify11_remote.json"
json.dump(A, open(out, "w"), indent=1)
print("written", out)
print(json.dumps({k: v for k, v in A.items()
                  if k not in ("rows", "executables", "worst_span_units", "L1W0G0")},
                 indent=1))
print("worst span units:", json.dumps(A["worst_span_units"]))
print("L1W0G0:", json.dumps({k: A["L1W0G0"][k] for k in
                            ("span_max_fixed", "span_max_old", "max_abs_logit_fixed",
                             "max_abs_logit_old", "D_lse", "D_o")}))
