"""Read-only raw timing/coverage audit. No kernels are launched."""
from pathlib import Path
import csv, hashlib, json, math, re, statistics
import numpy as np

BASE=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
V4=BASE/'cxx-tests/fwd_validation_audit_v4';INV=BASE/'cxx-tests/fwd_invariant'
OUT=Path('/tmp/audit_dc1_rounds_20261127.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pct(logs):return float(np.expm1(np.mean(logs))*100)
def ci(logs,seed=42):
    x=np.asarray(logs);rng=np.random.default_rng(seed)
    b=rng.choice(x,(20000,len(x)),replace=True).mean(1)
    return list(np.expm1(np.percentile(b,[2.5,97.5]))*100)
def reference(q,k,v,causal):
    O=np.empty(q.shape,np.float64);L=np.empty((1,4,1024),np.float64)
    for h in range(4):
        z=q[:,:,h,:].astype(np.float64)@k[:,:,h,:].astype(np.float64).transpose(0,2,1)*.125
        if causal:z=np.where(np.tri(1024,dtype=bool),z,-np.inf)
        m=z.max(-1);e=np.exp(z-m[...,None]);d=e.sum(-1)
        O[:,:,h,:]=e@v[:,:,h,:].astype(np.float64)/d[...,None];L[:,h,:]=m+np.log(d)
    return O,L
res={'synthetic':{},'real_timing':{},'correctness':[],'hashes':{}}
tags=['C','D','Dc0s','Dc1','sham'];shapes=[128,256,512,1024,2048,4096,8192,16384]
blocks=[];block_sessions=[];all_csv=[]
for session in range(1,4):
    folder=V4/'timing'/('session'+str(session))
    meta=json.loads((folder/f'analysis_session{session}.json').read_text())
    assert len(list(folder.glob('run_r*.csv')))==70
    for r in range(1,8):
        entries=[x for x in meta['manifest'] if x['round']==r]
        assert len(entries)==10 and [x['tag'] for x in entries[:5]]==list(reversed([x['tag'] for x in entries[5:]]))
        times={t:{s:[] for s in shapes} for t in tags}
        for entry in entries:
            f=folder/entry['csv'];rows=list(csv.DictReader(f.open()));assert len(rows)==8
            assert sorted(int(v['seqlen']) for v in rows)==shapes
            for v in rows:
                s=int(v['seqlen']);assert int(v['batchsize'])*s==16384 and int(v['nheads'])==32 and int(v['headdim'])==64 and int(v['is_causal'])==0
                x=float(v['time_ms']);assert np.isfinite(x) and x>0;times[entry['tag']][s].append(x)
            all_csv.append({'file':str(f),'sha256':sha(f)})
        for t in tags:assert all(len(times[t][s])==2 for s in shapes)
        means={t:np.array([statistics.mean(times[t][s]) for s in shapes]) for t in tags}
        blocks.append({t:np.log(means['C']/means[t]) for t in ['D','Dc0s','Dc1']}|{'sham':np.log(means['Dc1']/means['sham'])})
        block_sessions.append(session)
    assert meta['protocol']['binary_sha256']['sham']==meta['protocol']['binary_sha256']['Dc1']
for t in ['D','Dc0s','Dc1','sham']:
    x=np.array([b[t] for b in blocks]);means=x.mean(1)
    bys={str(s):pct(x[:,j]) for j,s in enumerate(shapes)}
    sessions=[means[np.array(block_sessions)==j] for j in range(1,4)]
    rng=np.random.default_rng(20261127);boot=[]
    for _ in range(20000):
        chosen=rng.integers(0,3,3)
        boot.append(np.mean([rng.choice(sessions[i],len(sessions[i])).mean() for i in chosen]))
    res['synthetic'][t]={'pooled_pct':pct(means),'round_CI':ci(means),'per_shape_pct':bys,'per_shape_CI':{str(s):ci(x[:,j]) for j,s in enumerate(shapes)},
        'session_pct':[pct(a) for a in sessions],'hierarchical_session_round_CI':list(np.expm1(np.percentile(boot,[2.5,97.5]))*100)}
res['synthetic']['csv_count']=len(all_csv);res['synthetic']['csv_hashes']=all_csv

real=json.loads((V4/'timing/real_qkv.json').read_text());real_logs=[];old_logs=[]
for name,row in real['selections'].items():
    c=np.array([row['C']['per_round_ms'][str(r)] for r in range(1,10)])
    d=np.array([row['Dc1']['per_round_ms'][str(r)] for r in range(1,10)])
    x=np.log(c/d);real_logs.append(x);old_logs.append(np.log1p(np.array(row['per_round_ratio_pct'])/100))
    res['real_timing'][name]={'paired_palindrome_mean_pct':pct(x),'round_CI':ci(x),'reported_first_observation_pct':row['Dc1_vs_C_pct'],
        'ratio_of_medians_pct':(np.median(c)/np.median(d)-1)*100,'per_round_pct':list(np.expm1(x)*100)}
    assert not np.allclose(x,old_logs[-1],atol=1e-5)
x=np.array(real_logs)
res['real_timing']['pooled_corrected_pct']=pct(x)
res['real_timing']['paired_round_CI']=ci(x.mean(0))
res['real_timing']['reported_first_only_pct']=pct(np.array(old_logs))

oldmeta=json.loads((V4/'diagnostic_results/results_v4.json').read_text())
rows=json.loads((V4/'replay36/results_replay36.json').read_text())
assert len(rows)==36
realkeys=[f'L{l}W{w}G{g}' for l in range(6) for w in [0,2] for g in range(3)]
assert sorted(r['sel'] for r in rows)==sorted(realkeys)
causals=['L1W0G0','L2W0G2','L5W0G0']
specs=[(name,False) for name in realkeys]+[(name,True) for name in causals]
bins={'C':INV/'build/bench-inv-h64-r0-r0-exact','D':INV/'build/bench-inv-h64-r12-r4-exact','Dc0s':BASE/'cxx-tests/fwd_validation_audit_v3/Dc0s','Dc1':V4/'Dc1',
 'Ccausal':BASE/'cxx-tests/fwd_validation_audit_v2/Ccausal','Dcausal':BASE/'cxx-tests/fwd_validation_audit_v2/Dcausal','Dc1causal':V4/'Dc1causal'}
for name,causal in specs:
    folder=INV/'replay_matrix'/name;q,k,v=[np.fromfile(folder/(c+'.bin'),'<f2').reshape(1,1024,4,64) for c in 'qkv'];O,L=reference(q,k,v,causal)
    if not causal and name in causals:
        dest=V4/'diagnostic_results'/name;source='previous_v4_diagnostic';expect=oldmeta[name]
    else:
        dest=V4/'replay36'/(name+('_causal' if causal else ''));source='new_replay36';expect=None
    ts=['Ccausal','Dcausal','Dc1causal'] if causal else ['C','D','Dc0s','Dc1']
    rec={'name':name,'causal':causal,'source':source,'input_sha256':{c:sha(folder/(c+'.bin')) for c in 'qkv'},'metrics':{}}
    for tag in ts:
        op,lp=dest/(tag+'_out.bin'),dest/(tag+'_lse.bin')
        oo=np.fromfile(op,'<f4').reshape(O.shape);ll=np.fromfile(lp,'<f4').reshape(L.shape)
        d=abs(oo-O);err=abs(ll-L);hs=[float(np.linalg.norm(d[:,:,h,:])/max(np.linalg.norm(O[:,:,h,:]),1e-30)) for h in range(4)]
        m={'O_max':float(d.max()),'LSE_max':float(err.max()),'head_relL2_max':max(hs),'pass':bool(np.isfinite(oo).all() and np.isfinite(ll).all() and d.max()<=.01 and err.max()<=.01 and max(hs)<=.01),
            'output_sha256':sha(op),'lse_sha256':sha(lp),'exe_sha256_now':sha(bins[tag])}
        if expect:
            assert expect['input_sha256']==rec['input_sha256']
            assert expect['metrics'][tag]['exe_sha256']==m['exe_sha256_now']
            assert expect['metrics'][tag]['out_sha256']==m['output_sha256']
        rec['metrics'][tag]=m
    res['correctness'].append(rec)
    OUT.write_text(json.dumps(res,indent=2));print(name,causal,source,'Dc1',rec['metrics'][ts[-1]]['pass'],flush=True)
for file in [V4/'timing/real_qkv.json',V4/'build_manifest_v4.json',V4/'replay36/results_replay36.json']:
    res['hashes'][str(file)]=sha(file)
res['summary']={}
for causal in [False,True]:
    rr=[r for r in res['correctness'] if r['causal']==causal]
    ts=['Ccausal','Dcausal','Dc1causal'] if causal else ['C','D','Dc0s','Dc1']
    res['summary']['causal' if causal else 'noncausal']={'n':len(rr),'pass':{t:sum(r['metrics'][t]['pass'] for r in rr) for t in ts}}
OUT.write_text(json.dumps(res,indent=2));print(res['summary'],flush=True)
