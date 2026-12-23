"""Read-only evidence and CPU-model audit. No GPU launches or source changes."""
import argparse, importlib.util, json, re, subprocess, hashlib
from pathlib import Path
import numpy as np

BASE=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
INV=BASE/'cxx-tests/fwd_invariant'
V3=BASE/'cxx-tests/fwd_validation_audit_v3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mod(path):
    spec=importlib.util.spec_from_file_location('audited_model',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);args=ap.parse_args()
    model=mod('/tmp/model_s_bound.py')
    registered=json.loads(Path('/tmp/model_c0s_faithful.json').read_text())
    saved=json.loads(Path('/tmp/model_s_bound.json').read_text())
    report=json.loads((V3/'diagnostic_results/results_v3.json').read_text())
    result={'cases':{},'sass':{},'headers':{},'files':{}}
    for name in model.CASES:
        folder=INV/name
        tag=('synthetic_amp'+str(int(float(folder.name.split('_')[0][3:]))) if name.startswith('sweep/') else 'real_'+folder.name)
        entry=report[tag];shape=tuple(entry['shape'])
        q,k,v=[np.fromfile(folder/(c+'.bin'),'<f2').reshape(shape) for c in 'qkv']
        O,L=model.ref(q,k,v);oracle=O.astype(np.float16).astype(np.float64)
        row={'inputs':{c:sha(folder/(c+'.bin')) for c in 'qkv'},'oracle_O_max':float(np.max(abs(O-oracle))),'metrics':{},'model':{}}
        if 'input_sha256' in entry: assert row['inputs']==entry['input_sha256']
        for variant in ['D','Dv3ref','Dc0s','Dc0srn']:
            f=V3/'diagnostic_results'/tag
            o=np.fromfile(f/(variant+'_out.bin'),'<f4').reshape(shape)
            l=np.fromfile(f/(variant+'_lse.bin'),'<f4').reshape(L.shape)
            exe=INV/'build/bench-inv-h64-r12-r4-exact' if variant=='D' else V3/variant
            e=entry['metrics'][variant]
            assert e['exe_sha256']==sha(exe)
            assert e['out_sha256']==sha(f/(variant+'_out.bin'))
            assert e['lse_sha256']==sha(f/(variant+'_lse.bin'))
            er=abs(o-O);rel=[float(np.linalg.norm(er[:,:,h])/max(np.linalg.norm(O[:,:,h]),1e-30)) for h in range(shape[2])]
            met={'O_max':float(er.max()),'LSE_max':float(abs(l-L).max()),'head_relL2':rel,
                'pass':bool(np.isfinite(o).all() and np.isfinite(l).all() and er.max()<=.01 and abs(l-L).max()<=.01 and max(rel)<=.01)}
            assert abs(met['O_max']-e['O_max'])<1e-12
            assert abs(met['LSE_max']-e['LSE_max'])<1e-12
            row['metrics'][variant]=met
            if variant in ['D','Dv3ref']:continue
            mode={'Dc0s':'rzc0s','Dc0srn':'rnc0s'}[variant]
            mo,ml=model.model(q,k,v,mode)
            pred=[float(abs(mo-O).max()),float(abs(ml-L).max())]
            if name in registered:
                assert np.allclose(pred,registered[name][mode]['error_vs_ref'],rtol=1e-10,atol=1e-12)
            row['model'][mode]={'peak_error':pred,'peak_relative_deviation':[abs(pred[i]-[met['O_max'],met['LSE_max']][i])/max(pred[i],1e-30) for i in range(2)],
               'full_tensor_model_vs_kernel':[float(abs(mo-o).max()),float(abs(ml-l).max())],
               'lse_rms_model_vs_kernel':float(np.sqrt(np.mean((ml-l)**2)))}
        f=V3/'diagnostic_results'/tag
        row['D_Dv3ref_equal']={s:sha(f/('D_'+s+'.bin'))==sha(f/('Dv3ref_'+s+'.bin')) for s in ['out','lse']}
        for mode in ['exact0s','exact']:
            mo,ml=model.model(q,k,v,mode)
            met=[float(abs(mo-O).max()),float(abs(ml-L).max())]
            assert np.allclose(met,saved[name][mode]['error_vs_ref'],rtol=1e-10,atol=1e-12)
            row['model'][mode]={'peak_error':met,'O_difference_from_oracle':float(abs(mo-oracle).max()),
               'head_relL2':[float(np.linalg.norm(mo[:,:,h]-O[:,:,h])/max(np.linalg.norm(O[:,:,h]),1e-30)) for h in range(shape[2])]}
        result['cases'][name]=row
        Path(args.out).write_text(json.dumps(result,indent=2));print(name,row['model'],flush=True)
    for tag,p in [('C',INV/'build/bench-inv-h64-r0-r0-exact'),('D',INV/'build/bench-inv-h64-r12-r4-exact'),('Dv3ref',V3/'Dv3ref'),('Dc0s',V3/'Dc0s'),('Dc0srn',V3/'Dc0srn')]:
        text=subprocess.run(['/usr/local/cuda-12.4/bin/cuobjdump','-sass',str(p)],capture_output=True,text=True,check=True).stdout
        lines=text.splitlines();ins=[l for l in lines if re.match(r'^\s*/\*[0-9a-fA-F]+\*/',l)]
        ops={}
        for line in ins:
            match=re.match(r'^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?P\d+\s+)?([A-Za-z][\w.]*)',line)
            if match:ops[match[1]]=ops.get(match[1],0)+1
        result['sass'][tag]={'sha256':sha(p),'all_address_lines':len(ins),'old_4hex_count':sum(bool(re.match(r'^\s*/\*[0-9a-f]{4}\*/',l)) for l in lines),'opcodes':ops,'sass_sha256':hashlib.sha256(text.encode()).hexdigest()}
    for name in ['softmax_mma.h','softmax_mma_acc_s_rescale.h']:
        result['headers'][name]=sha(BASE/'csrc/flash_attn/src'/name)
    for p in [Path('/tmp/model_s_bound.py'),Path('/tmp/model_consistent_scale.py'),Path('/tmp/model_c0s_faithful.json'),Path('/tmp/model_s_bound.json'),V3/'build_manifest_v3.json',V3/'diagnostic_results/results_v3.json']:
        result['files'][str(p)]={'sha256':sha(p),'bytes':p.stat().st_size,'mtime':p.stat().st_mtime}
    result['summary']={'pass_per_variant':{v:sum(r['metrics'][v]['pass'] for r in result['cases'].values()) for v in ['D','Dv3ref','Dc0s','Dc0srn']},
        'peak_worst_deviation':max(x for r in result['cases'].values() for mode in ['rzc0s','rnc0s'] for x in r['model'][mode]['peak_relative_deviation']),
        'all_ref_equal':all(all(r['D_Dv3ref_equal'].values()) for r in result['cases'].values())}
    Path(args.out).write_text(json.dumps(result,indent=2));print(result['summary'],result['sass'],flush=True)
if __name__=='__main__':main()
