"""Run small preselected correctness diagnostics, never timing/benchmark loops."""
from pathlib import Path
import sys,subprocess,json,hashlib,os
import numpy as np
BASE=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/cxx-tests')
INV=BASE/'fwd_invariant';BUILD=BASE/'fwd_validation_audit_v2';OUT=BUILD/'diagnostic_results'
OUT.mkdir(exist_ok=True)
bins={'C':INV/'build/bench-inv-h64-r0-r0-exact','D':INV/'build/bench-inv-h64-r12-r4-exact',
      'Drn':BUILD/'Drn','Ccausal':BUILD/'Ccausal','Dcausal':BUILD/'Dcausal','Dcausalrn':BUILD/'Dcausalrn'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(q,k,v,causal):
    b,s,h,d=q.shape;O=np.empty(q.shape,np.float64);L=np.empty((b,h,s),np.float64)
    for hh in range(h):
        z=(q[:,:,hh,:].astype(np.float64)@k[:,:,hh,:].astype(np.float64).transpose(0,2,1))*.125
        if causal:z=np.where(np.tri(s,dtype=bool),z,-np.inf)
        m=z.max(-1);e=np.exp(z-m[...,None]);su=e.sum(-1)
        O[:,:,hh,:]=e@v[:,:,hh,:].astype(np.float64)/su[...,None];L[:,hh,:]=m+np.log(su)
    return O,L
def run(name,folder,shape,tags):
    q,k,v=[np.fromfile(folder/(c+'.bin'),'<f2').reshape(shape) for c in 'qkv']
    target=OUT/name;target.mkdir(exist_ok=True)
    metrics={};refs={}
    for tag in tags:
        causal='causal' in tag
        if causal not in refs:refs[causal]=ref(q,k,v,causal)
        O,L=refs[causal]
        op,lp=target/(tag+'_out.bin'),target/(tag+'_lse.bin')
        if op.exists():raise RuntimeError('Do not overwrite existing diagnostic output')
        active=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
        if active:raise RuntimeError('GPU occupied; no new kernel launched')
        env={k:v for k,v in os.environ.items() if k not in ['LD_LIBRARY_PATH','PYTHONHOME','PYTHONPATH']}
        cmd=[str(bins[tag]),*[str(folder/(c+'.bin')) for c in 'qkv'],str(shape[0]),str(shape[1]),str(shape[2]),'.125',str(op),str(lp)]
        p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=120)
        (target/(tag+'.log')).write_text(p.stdout+'\n'+p.stderr)
        p.check_returncode()
        assert op.stat().st_size==O.size*4 and lp.stat().st_size==L.size*4
        oo=np.fromfile(op,'<f4').reshape(shape);ll=np.fromfile(lp,'<f4').reshape(L.shape)
        ed=np.abs(oo-O);el=np.abs(ll-L);rel=float(np.linalg.norm(ed)/max(np.linalg.norm(O),1e-30))
        metrics[tag]={'O_max':float(ed.max()),'O_relL2':rel,'LSE_max':float(el.max()),
          'finite':bool(np.isfinite(oo).all() and np.isfinite(ll).all()),'pass':bool(np.isfinite(oo).all() and np.isfinite(ll).all() and ed.max()<=.01 and el.max()<=.01 and rel<=.01),
          'exe_sha256':sha(bins[tag]),'out_sha256':sha(op),'lse_sha256':sha(lp)}
        print(name,tag,metrics[tag],flush=True)
    return {'shape':shape,'input_sha256':{c:sha(folder/(c+'.bin')) for c in 'qkv'},'metrics':metrics}
result={}
cases=[('synthetic_amp2',INV/'sweep/amp02.0_s0',(1,1024,4,64),['C','D','Drn']),
       ('real_L1W0G0',INV/'replay_matrix/L1W0G0',(1,1024,4,64),list(bins)),
       ('real_L2W0G2',INV/'replay_matrix/L2W0G2',(1,1024,4,64),list(bins)),
       ('real_L5W0G0',INV/'replay_matrix/L5W0G0',(1,1024,4,64),list(bins))]
two=OUT/'two_block_rising_max';two.mkdir(exist_ok=True)
q=np.ones((1,256,4,64),np.float16);k=np.zeros_like(q);v=np.zeros_like(q)
# Kernel traverses K/V in reverse, so the high-logit block at indices 0:128 is second.
k[:,:128]=.25;v[:,:128]=1
for name,x in zip('qkv',[q,k,v]):x.tofile(two/(name+'.bin'))
cases.append(('two_block_rising_max',two,(1,256,4,64),list(bins)))
for name,folder,shape,tags in cases:
    result[name]=run(name,folder,shape,tags)
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
print('DONE',flush=True)
