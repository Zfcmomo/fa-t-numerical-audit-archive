"""General-correctness validation matrix for the FA-T row-max variants (2026-11-27).

Implements 02-实验设计/ANALYSIS-预登记-通用正确性矩阵-2026-11-27.md:
non-constant V, standard scale, FP64 reference, pre-registered tolerances, fail-closed.

Design notes
------------
* Reference: numpy float64, computed from the SAME FP16 tensors that are handed to the
  kernel.  No numpy in the artefact venv, so run this with the `infini` conda env.
* Every variant must produce exactly len(out)=B*S*H*D and len(lse)=B*H*S float32 values;
  a missing/short file is a FAIL, never a skip (that was v2's hole).
* Input hashes are checked before and after each run.
* A variant that crashes makes the whole case FAIL.
* T1 is the archived counterexample: A/B are EXPECTED to fail there (960 bad rows), C/D to
  pass.  It is reported as a regression check, not as a run failure.
* The LSE layout is assumed (b,h,s); the script also computes the error under (h,b,s) and
  reports it, so a wrong assumption shows up as an enormous number instead of silently
  passing.

Usage (on the A100 box):
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate infini && \
    python validate.py --outdir validation
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "build")
SCAN = os.path.join(HERE, "..", "fwd_scan64", "bin")
INPUTS = os.path.join(HERE, "inputs")

VARIANTS = [("A", os.path.join(BIN, "bench-inv-h64-r0-r0")),
            ("B", os.path.join(BIN, "bench-inv-h64-r12-r4")),
            ("C", os.path.join(BIN, "bench-inv-h64-r0-r0-exact")),
            ("D", os.path.join(BIN, "bench-inv-h64-r12-r4-exact"))]

# pre-registered tolerances (document: 02-实验设计/ANALYSIS-预登记-通用正确性矩阵-2026-11-27.md §4)
TOL = {"o_max_abs": 1.0e-2, "o_rel_l2": 1.0e-2, "o_row_max": 2.0e-2, "lse_max_abs": 1.0e-2}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def save_f16(a, path):
    np.ascontiguousarray(a, dtype=np.float16).tofile(path)


def load_f16(path, shape):
    a = np.fromfile(path, dtype=np.float16)
    assert a.size == int(np.prod(shape)), (path, a.size, shape)
    return a.reshape(shape)


def load_f32(path, shape):
    a = np.fromfile(path, dtype=np.float32)
    if a.size != int(np.prod(shape)):
        raise ValueError("size mismatch %s: %d != %d" % (path, a.size, int(np.prod(shape))))
    return a.reshape(shape)


def reference(q, k, v, scale):
    """FP64 reference from the FP16 tensors.  q,k,v: (b,s,h,d) float16."""
    b, s, h, d = q.shape
    q64, k64, v64 = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    O = np.empty((b, s, h, d), dtype=np.float64)
    L = np.empty((b, h, s), dtype=np.float64)
    for hh in range(h):
        qh = q64[:, :, hh, :]                      # (b,s,d)
        kh = k64[:, :, hh, :]
        vh = v64[:, :, hh, :]
        S = np.matmul(qh, kh.transpose(0, 2, 1)) * scale   # (b,s,s)
        m = S.max(axis=-1)                                  # (b,s)
        e = np.exp(S - m[..., None])
        l = e.sum(axis=-1)
        O[:, :, hh, :] = np.matmul(e, vh) / l[..., None]
        L[:, hh, :] = m + np.log(l)
    return O, L


def build_cases(rng_seed=20261127):
    """Return list of dicts: name, b,s,h,d, scale, q,k,v (float16 arrays), note."""
    cases = []
    # T1: archived counterexample (same bytes used in the earlier runs)
    p = {n: os.path.join(INPUTS, "qkv_%s_h64_s1024_b1_hd4.bin" % n) for n in ("q", "k", "v")}
    if all(os.path.exists(x) for x in p.values()):
        cases.append(dict(name="T1_counterexample", b=1, s=1024, h=4, d=64, scale=0.125,
                          q=load_f16(p["q"], (1, 1024, 4, 64)),
                          k=load_f16(p["k"], (1, 1024, 4, 64)),
                          v=load_f16(p["v"], (1, 1024, 4, 64)),
                          src_sha={n: sha(p[n]) for n in p},
                          note="archived 0/1/1.5/4 constant-V counterexample (A/B must FAIL, C/D must pass)"))
    rng = np.random.default_rng(rng_seed)
    std = lambda *sh: rng.standard_normal(sh).astype(np.float32).astype(np.float16)  # noqa: E731

    for i in range(3):
        cases.append(dict(name="T2_s128_v%02d" % i, b=1, s=128, h=4, d=64, scale=0.125,
                          q=std(1, 128, 4, 64), k=std(1, 128, 4, 64), v=std(1, 128, 4, 64),
                          note="non-constant V, standard scale, single block"))

    # T3: two blocks, V=0 then V=1, per-block constant logits 0 and 2 -> forces the O/l rescale
    q = np.ones((1, 256, 4, 64), np.float16)
    k = np.zeros((1, 256, 4, 64), np.float16)
    k[:, 128:, :, :] = np.float16(0.25)          # logit = 64*1*0.25*0.125 = 2
    v = np.zeros((1, 256, 4, 64), np.float16)
    v[:, 128:, :, :] = np.float16(1.0)
    cases.append(dict(name="T3_rescale_two_blocks", b=1, s=256, h=4, d=64, scale=0.125,
                      q=q, k=k, v=v,
                      note="block1 V=0/logit0, block2 V=1/logit2 -> exact O=e^2/(1+e^2), LSE=ln(128(1+e^2))"))

    for i in range(3):
        cases.append(dict(name="T4_s1024_v%02d" % i, b=1, s=1024, h=4, d=64, scale=0.125,
                          q=std(1, 1024, 4, 64), k=std(1, 1024, 4, 64), v=std(1, 1024, 4, 64),
                          note="non-constant V, 8 KV blocks"))

    # T5: batch0 normal, batch1 extreme (scaled x4 -> logits x16)
    q5 = std(2, 128, 4, 64)
    k5 = std(2, 128, 4, 64)
    v5 = std(2, 128, 4, 64)
    q5[1] = (q5[1].astype(np.float32) * 4).astype(np.float16)
    k5[1] = (k5[1].astype(np.float32) * 4).astype(np.float16)
    cases.append(dict(name="T5_b2_mixed", b=2, s=128, h=4, d=64, scale=0.125,
                      q=q5, k=k5, v=v5,
                      note="batch0 standard, batch1 q,k x4 (logits x16); batch indexing + checker coverage"))

    # T6: 16 high-row positions, non-constant V (k,v random), one distinct row per case
    for r in range(16):
        qq = np.zeros((1, 128, 4, 64), np.float16)
        qq[:, r, :, :] = np.float16(4.0)
        cases.append(dict(name="T6_row%02d" % r, b=1, s=128, h=4, d=64, scale=0.125,
                          q=qq, k=std(1, 128, 4, 64), v=std(1, 128, 4, 64),
                          note="marked row %d (r%%16=%d) gets a distinct Q; tests the 16-row grouping" % (r, r % 16)))
    return cases


def metrics(o, l, O, L, tol):
    """o:(b,s,h,d) f32 out, l:(b,h,s) f32 lse, O/L: float64 reference."""
    b, s, h, d = o.shape
    res = {"finite": bool(np.isfinite(o).all() and np.isfinite(l).all())}
    diff = np.abs(o.astype(np.float64) - O)
    res["o_max_abs"] = float(diff.max())
    res["o_rel_l2"] = float(np.linalg.norm(diff) / max(np.linalg.norm(O), 1e-30))
    row = diff.max(axis=3)                              # (b,s,h)
    res["o_row_max"] = float(row.max())
    bi, si, hi = np.unravel_index(int(row.argmax()), row.shape)
    res["o_worst_row"] = [int(bi), int(si), int(hi)]
    res["o_rows_over_2e-2"] = int((row > tol["o_row_max"]).sum())
    lse_d = np.abs(l.astype(np.float64) - L)
    res["lse_max_abs"] = float(lse_d.max())
    bi, hi, si = np.unravel_index(int(lse_d.argmax()), lse_d.shape)
    res["lse_worst"] = [int(bi), int(hi), int(si)]
    # layout cross-check: if (h,b,s) were the real layout, the error would explode
    alt = l.reshape(h, b, s).transpose(1, 0, 2)
    res["lse_max_abs_if_layout_hbs"] = float(np.abs(alt.astype(np.float64) - L).max())
    res["pass"] = bool(res["finite"] and res["o_max_abs"] <= tol["o_max_abs"]
                       and res["o_rel_l2"] <= tol["o_rel_l2"]
                       and res["o_row_max"] <= tol["o_row_max"]
                       and res["lse_max_abs"] <= tol["lse_max_abs"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(HERE, "validation"))
    args = ap.parse_args()
    out = args.outdir
    os.makedirs(out, exist_ok=True)

    for tag, p in VARIANTS:
        if not (os.path.isfile(p) and os.access(p, os.X_OK)):
            print("missing binary", tag, p)
            return 2
    exe_sha = {t: sha(p) for t, p in VARIANTS}
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}

    cases = build_cases()
    print("cases: %d ; numpy %s" % (len(cases), np.__version__))
    report = {"tolerances": TOL, "numpy": np.__version__,
              "executables": {t: {"path": p, "sha256": exe_sha[t]} for t, p in VARIANTS},
              "cases": {}}

    for c in cases:
        d = os.path.join(out, c["name"])
        os.makedirs(d, exist_ok=True)
        qp, kp, vp = (os.path.join(d, n + ".bin") for n in ("q", "k", "v"))
        if "src_sha" in c:                      # T1: point at the archived bytes, do not copy
            qp = os.path.join(INPUTS, "qkv_q_h64_s1024_b1_hd4.bin")
            kp = os.path.join(INPUTS, "qkv_k_h64_s1024_b1_hd4.bin")
            vp = os.path.join(INPUTS, "qkv_v_h64_s1024_b1_hd4.bin")
        else:
            save_f16(c["q"], qp)
            save_f16(c["k"], kp)
            save_f16(c["v"], vp)
        ins = {"q": qp, "k": kp, "v": vp}
        h_before = {n: sha(p) for n, p in ins.items()}

        O, L = reference(c["q"], c["k"], c["v"], c["scale"])
        refO, refL = os.path.join(d, "reference_out.bin"), os.path.join(d, "reference_lse.bin")
        np.ascontiguousarray(O, np.float32).tofile(refO)
        np.ascontiguousarray(L, np.float32).tofile(refL)

        entry = {"b": c["b"], "s": c["s"], "h": c["h"], "d": c["d"], "scale": c["scale"],
                 "note": c["note"], "input_sha256": h_before,
                 "reference": {"out": refO, "lse": refL,
                               "out_sha256": sha(refO), "lse_sha256": sha(refL)},
                 "variants": {}}
        # analytic cross-check for T3
        if c["name"] == "T3_rescale_two_blocks":
            e2 = np.exp(2.0)
            entry["analytic"] = {"O_expected": e2 / (1 + e2),
                                 "LSE_expected": np.log(128.0 * (1 + e2)),
                                 "ref_O_row0": float(O[0, 0, 0, 0]),
                                 "ref_LSE_row0": float(L[0, 0, 0])}
        for tag, exe in VARIANTS:
            op, lp = os.path.join(d, tag + "_out.bin"), os.path.join(d, tag + "_lse.bin")
            for p in (op, lp):
                if os.path.exists(p):
                    os.unlink(p)
            cmd = [exe, qp, kp, vp, str(c["b"]), str(c["s"]), str(c["h"]),
                   repr(float(c["scale"])), op, lp]
            pr = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
            h_after = {n: sha(p) for n, p in ins.items()}
            v_entry = {"returncode": pr.returncode, "input_unchanged": h_after == h_before,
                       "stderr_tail": pr.stderr[-400:]}
            if pr.returncode != 0:
                v_entry["pass"] = False
                v_entry["error"] = "nonzero exit"
                entry["variants"][tag] = v_entry
                continue
            try:
                o = load_f32(op, (c["b"], c["s"], c["h"], c["d"]))
                l = load_f32(lp, (c["b"], c["h"], c["s"]))
                m = metrics(o, l, O, L, TOL)
                m["out_sha256"] = sha(op)
                v_entry.update(m)
            except Exception as e:                                  # noqa: BLE001
                v_entry["pass"] = False
                v_entry["error"] = "output unreadable: %r" % (e,)
            entry["variants"][tag] = v_entry
        report["cases"][c["name"]] = entry
        t1 = c["name"].startswith("T1")
        line = "%-22s" % c["name"]
        for tag, _ in VARIANTS:
            v = entry["variants"][tag]
            if t1:
                # regression: report how many rows deviate from the analytic 1.0
                got = "FAIL(rc)" if v.get("error") else "ok"
                if not v.get("error"):
                    o = load_f32(os.path.join(d, tag + "_out.bin"),
                                 (c["b"], c["s"], c["h"], c["d"]))
                    bad = int((np.abs(o.astype(np.float64) - 1.0).max(axis=3) > 1e-3).sum())
                    got = "bad_rows=%d" % bad
                line += " %-16s" % ("%s:%s" % (tag, got))
            else:
                line += " %-16s" % ("%s:%s" % (tag, "PASS" if v.get("pass") else "FAIL"))
        print(line)

    rp = os.path.join(out, "report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwritten:", rp)

    # summary: non-T1 pass/fail
    print("\n=== per-metric summary (non-T1 cases) ===")
    for tag, _ in VARIANTS:
        worst = {"o_max_abs": 0.0, "o_rel_l2": 0.0, "o_row_max": 0.0, "lse_max_abs": 0.0}
        npass = ntot = 0
        for name, e in report["cases"].items():
            if name.startswith("T1"):
                continue
            v = e["variants"][tag]
            ntot += 1
            if v.get("pass"):
                npass += 1
            for k in worst:
                if k in v:
                    worst[k] = max(worst[k], v[k])
        print("  %-2s pass %3d/%3d  worst o_max_abs=%.3e relL2=%.3e row=%.3e lse=%.3e"
              % (tag, npass, ntot, worst["o_max_abs"], worst["o_rel_l2"],
                 worst["o_row_max"], worst["lse_max_abs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
