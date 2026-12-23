"""Fail-closed constant-V/reference-output checker; Python standard library only.

v3 is preserved as historical execution evidence. This version validates the manifest,
all requested batches/heads, positive infinity separately from NaN, exact byte counts,
and input hashes before/after every variant. No manifest is executed automatically.

The existing v3 schema is accepted, with explicit allow_partial_heads=true required
for a control that checks a subset of heads. Optional reference_out/reference_lse are
float32 little-endian files (path, sha256). A per-head target is otherwise required.
Per-head atol defaults to tol, rtol to zero. This tool cannot prove binary dispatch or
that a kernel consumes the intended input; preserve launch reports separately.
"""
import argparse
import array
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_f32(path, n):
    if Path(path).stat().st_size != n * 4:
        raise ValueError(f'{path}: expected exactly {n * 4} bytes')
    a = array.array('f')
    a.frombytes(Path(path).read_bytes())
    if sys.byteorder != 'little':
        a.byteswap()
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out')
    args = ap.parse_args()
    manifest_path = Path(args.manifest).resolve()
    man = json.loads(manifest_path.read_text(encoding='utf-8'))
    failures, metrics = [], []

    def resolve(value):
        p = Path(value)
        return p if p.is_absolute() else manifest_path.parent / p

    try:
        if man.get('harness') != 'invariant':
            raise ValueError('unsupported harness')
        shape = man['shape']
        if len(shape) != 4 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError('shape must contain four positive integers [B,S,H,D]')
        b, s, h, d = shape
        if not math.isfinite(float(man['scale'])):
            raise ValueError('scale must be finite')
        variants = man['required_variants']
        if not variants:
            raise ValueError('required_variants must be nonempty')
        tags = [v['tag'] for v in variants]
        if len(set(tags)) != len(tags) or any(not t or any(c in t for c in '/\\:') for t in tags):
            raise ValueError('variant tags must be unique safe filenames')
        specs = man['per_head']
        if not specs:
            raise ValueError('per_head must be nonempty')
        ids = [int(x) for x in specs]
        if len(set(ids)) != len(ids) or any(x < 0 or x >= h for x in ids):
            raise ValueError('invalid/duplicate head index')
        if set(ids) != set(range(h)) and not man.get('allow_partial_heads', False):
            raise ValueError('partial head coverage requires allow_partial_heads=true')
        for k, spec in specs.items():
            if spec['kind'] not in ('semantic', 'numeric'):
                raise ValueError(f'head {k}: unknown kind')
            for t in ('atol', 'rtol'):
                v = float(spec.get(t, spec.get('tol', 0) if t == 'atol' else 0))
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f'head {k}: invalid {t}')
            if 'reference_out' not in man and not math.isfinite(float(spec['target'])):
                raise ValueError('target must be finite')
            rule = spec.get('lse', 'expect_finite')
            if isinstance(rule, str):
                if rule not in ('expect_finite', 'expect_inf_all', 'expect_inf_or_finite'):
                    raise ValueError('unknown LSE rule')
            elif isinstance(rule, dict):
                if set(rule) - {'inf_rows', 'posinf_rows'} or not rule:
                    raise ValueError('unknown/empty LSE rule dictionary')
                if 'inf_rows' in rule and (type(rule['inf_rows']) is not int or not 0 <= rule['inf_rows'] <= b*s):
                    raise ValueError('inf_rows is a count across all B*S rows')
                if 'posinf_rows' in rule:
                    pos = rule['posinf_rows']
                    if not isinstance(pos,list) or len(set(pos)) != len(pos) or any(type(x) is not int or not 0 <= x < b*s for x in pos):
                        raise ValueError('posinf_rows must list unique flattened B*S indices')
            else:
                raise ValueError('invalid LSE rule')
        inputs = {k: resolve(man['inputs'][k]['path']) for k in ('q','k','v')}
        expected_hash = {k: man['inputs'][k]['sha256'] for k in inputs}
        expected_input_bytes = b*s*h*d*2
        for k,p in inputs.items():
            if p.stat().st_size != expected_input_bytes or sha256(p) != expected_hash[k]:
                raise ValueError(f'{k}: FP16 input size/hash mismatch')
        nout, nlse = b*s*h*d, b*h*s
        refs = {}
        for key,n in [('reference_out',nout),('reference_lse',nlse)]:
            if key in man:
                p = resolve(man[key]['path'])
                if sha256(p) != man[key]['sha256']:
                    raise ValueError(key+': hash mismatch')
                refs[key] = load_f32(p,n)
                if any(not math.isfinite(x) for x in refs[key]):
                    raise ValueError(key+': expected finite reference')
        outdir = resolve(args.out or man.get('out_dir','results_v4'))
        outdir.mkdir(parents=True,exist_ok=True)
    except (KeyError, TypeError, ValueError, OSError) as e:
        print('[FAIL] invalid manifest/input:', e)
        return 1

    checked = []
    actual_hashes = {}
    for v in variants:
        tag = v['tag']; exe = resolve(v['exe'])
        try:
            if not exe.is_file() or not os.access(exe,os.X_OK):
                raise ValueError('executable missing or not executable')
            before = {k:sha256(p) for k,p in inputs.items()}
            if before != expected_hash:
                raise ValueError('input changed before variant')
            actual_hashes[tag] = {'executable':sha256(exe),'before':before}
            op,lp = outdir/(tag+'_out.bin'),outdir/(tag+'_lse.bin')
            for p in (op,lp):
                if p.exists(): p.unlink()
            cmd = [str(exe),*[str(inputs[k]) for k in ('q','k','v')],str(b),str(s),str(h),repr(float(man['scale'])),str(op),str(lp)]
            result = subprocess.run(cmd,capture_output=True,text=True,timeout=float(man.get('timeout_s',300)))
            (outdir/(tag+'.log')).write_text(json.dumps(cmd)+'\n[stdout]\n'+result.stdout+'\n[stderr]\n'+result.stderr,encoding='utf-8')
            if result.returncode:
                raise ValueError(f'executable exit={result.returncode}')
            after = {k:sha256(p) for k,p in inputs.items()}
            actual_hashes[tag]['after'] = after
            if after != before:
                raise ValueError('input changed during variant')
            out,lse = load_f32(op,nout),load_f32(lp,nlse)
            for hs,spec in specs.items():
                hh=int(hs); bad=[]; posinf=[]; neginf=[]; nan=[]; worst=0.0
                atol=float(spec.get('atol',spec.get('tol',0)));rtol=float(spec.get('rtol',0))
                for bb in range(b):
                    for rr in range(s):
                        rowbad=False
                        for dd in range(d):
                            i=((bb*s+rr)*h+hh)*d+dd
                            expected=refs['reference_out'][i] if 'reference_out' in refs else float(spec['target'])
                            value=out[i]
                            error=abs(value-expected) if math.isfinite(value) else float('inf')
                            worst=max(worst,error)
                            if error > atol+rtol*abs(expected):rowbad=True
                        if rowbad:bad.append(bb*s+rr)
                        j=(bb*h+hh)*s+rr; value=lse[j]; flat=bb*s+rr
                        if math.isnan(value):nan.append(flat)
                        elif value==float('inf'):posinf.append(flat)
                        elif value==-float('inf'):neginf.append(flat)
                        if 'reference_lse' in refs:
                            ref=refs['reference_lse'][j]
                            lt=float(spec.get('lse_atol',1e-4))+float(spec.get('lse_rtol',1e-5))*abs(ref)
                            if not math.isfinite(value) or abs(value-ref)>lt:
                                failures.append(f'{tag}/head{hh}/row{flat}: LSE reference mismatch')
                if bad:failures.append(f'{tag}/head{hh}: {len(bad)} bad output rows')
                if nan or neginf:failures.append(f'{tag}/head{hh}: NaN/-inf LSE is not expected +inf')
                rule=spec.get('lse','expect_finite')
                if rule=='expect_finite' and posinf:failures.append(f'{tag}/head{hh}: +inf LSE')
                elif rule=='expect_inf_all' and len(posinf)!=b*s:failures.append(f'{tag}/head{hh}: expected all +inf')
                elif isinstance(rule,dict):
                    if 'inf_rows' in rule and len(posinf)!=rule['inf_rows']:failures.append(f'{tag}/head{hh}: +inf count mismatch')
                    if 'posinf_rows' in rule and sorted(posinf)!=sorted(rule['posinf_rows']):failures.append(f'{tag}/head{hh}: +inf positions mismatch')
                metrics.append({'variant':tag,'head':hh,'batches_checked':b,'rows_checked':b*s,'max_abs_error':worst,
                                'bad_rows':bad,'lse_posinf_rows':posinf,'lse_neginf_rows':neginf,'lse_nan_rows':nan})
            checked.append(tag)
        except (OSError,ValueError,subprocess.TimeoutExpired) as e:
            failures.append(f'{tag}: {e}')
    if checked != tags:
        failures.append('actual checked variants != required variants')
    summary={'passed':not failures,'shape':shape,'required':tags,'checked':checked,'head_coverage':ids,
             'manifest_sha256':sha256(manifest_path),'hashes':actual_hashes,'metrics':metrics,'failures':failures}
    (outdir/'correctness_v4_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=True),encoding='utf-8')
    print('[PASS]' if not failures else '[FAIL]',len(checked),'variants; summary:',outdir/'correctness_v4_summary.json')
    for e in failures:print(' -',e)
    return 0 if not failures else 1


if __name__=='__main__':
    sys.exit(main())
