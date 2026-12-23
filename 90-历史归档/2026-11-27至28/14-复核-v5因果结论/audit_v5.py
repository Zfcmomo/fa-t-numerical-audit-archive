"""Read-only independent v5 audit: paired statistics, identity, H12 bytes."""
from pathlib import Path
import hashlib,json,math,random
import numpy as np

BASE=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
V5=BASE/'cxx-tests/fwd_validation_audit_v5'; V4=BASE/'cxx-tests/fwd_validation_audit_v4'
INV=BASE/'cxx-tests/fwd_invariant'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pct(x):return float(np.expm1(np.mean(x))*100)
def boot(x,seed=42):
    x=np.asarray(x);rng=np.random.default_rng(seed)
    a=rng.choice(x,(50000,len(x))).mean(1)
    return list(np.expm1(np.percentile(a,[2.5,97.5]))*100)
raw=json.loads((V5/'timing/p1_timing.json').read_text());ckpt=json.loads((V5/'timing/p1_timing.ckpt.json').read_text())
assert raw['per_round_ms']==ckpt['per'] and ckpt['rounds_done']==7
per=raw['per_round_ms'];sels=['L1W0','L2W0','L5W0']
expected={f'{s}|H{h}|c{c}|{v}|r{r}' for s in sels for h in [4,12] for c in [0,1] for v in ['C','Dc1'] for r in range(1,8)}
assert set(per)==expected and all(len(v)==2 and all(math.isfinite(x) and x>0 for x in v) for v in per.values())
res={'measurements':sum(map(len,per.values())),'rows':{},'groups':{},'identity':{},'h12':{},'provenance':{}}
for h in [4,12]:
    for c in [0,1]:
        logs=[];geom=[]
        for s in sels:
            rr=[];gg=[]
            for r in range(1,8):
                cc=np.array(per[f'{s}|H{h}|c{c}|C|r{r}']);dd=np.array(per[f'{s}|H{h}|c{c}|Dc1|r{r}'])
                rr.append(math.log(cc.mean()/dd.mean()));gg.append(float(np.log(cc/dd).mean()))
            logs.append(rr);geom.append(gg)
            res['rows'][f'{s}_H{h}_c{c}']={'arithmetic_pair_pct':pct(rr),'geometric_pair_pct':pct(gg),'round_CI':boot(rr),'negative_rounds':sum(x<0 for x in rr),'logs':rr}
        x=np.array(logs);g=np.array(geom);block=x.mean(0)
        res['groups'][f'H{h}_c{c}']={'arithmetic_pair_pct':pct(x),'geometric_pair_pct':pct(g),
           'round_block_CI':boot(block),'cell_iid_CI':boot(x.ravel()),'n_independent_round_blocks':7,'n_cells':21,
           'round_block_effects':list(np.expm1(block)*100),
           'leave_one_round_out_pct':[pct(np.delete(x,r,axis=1)) for r in range(7)]}

man=json.loads((V5/'h12_manifest.json').read_text())
for s in sels:
    rec={}
    for n in 'qkv':
        paths=[INV/'replay_matrix'/f'{s}G{g}'/(n+'.bin') for g in range(3)]
        parts=[np.fromfile(p,'<f2').reshape(1,1024,4,64) for p in paths]
        actual=np.fromfile(V5/'h12'/s/(n+'.bin'),'<f2').reshape(1,1024,12,64)
        assert np.array_equal(actual,np.concatenate(parts,axis=2))
        assert man[f'{s}/{n}']['out_sha256']==sha(V5/'h12'/s/(n+'.bin'))
        assert man[f'{s}/{n}']['sources']=={f'{s}G{g}':sha(p) for g,p in enumerate(paths)}
        rec[n]=sha(V5/'h12'/s/(n+'.bin'))
    res['h12'][s]=rec

def ref(q,k,v):
    b,s,h,d=q.shape;O=np.empty(q.shape,np.float64);L=np.empty((b,h,s),np.float64)
    for j in range(h):
        z=q[:,:,j,:].astype(np.float64)@k[:,:,j,:].astype(np.float64).transpose(0,2,1)*.125
        m=z.max(-1);p=np.exp(z-m[...,None]);su=p.sum(-1)
        O[:,:,j,:]=p@v[:,:,j,:].astype(np.float64)/su[...,None];L[:,j,:]=m+np.log(su)
    return O,L
for name in ['T1','L1W0G0','two_block']:
    s=256 if name=='two_block' else 1024
    if name=='T1': paths=[INV/'inputs'/f'qkv_{n}_h64_s1024_b1_hd4.bin' for n in 'qkv']
    elif name=='two_block':paths=[V4/'diagnostic_results/two_block'/f'{n}.bin' for n in 'qkv']
    else:paths=[INV/'replay_matrix'/name/(n+'.bin') for n in 'qkv']
    if name=='two_block' and not paths[0].exists():paths=[BASE/'cxx-tests/fwd_validation_audit_v2/diagnostic_results/two_block_rising_max'/f'{n}.bin' for n in 'qkv']
    q,k,v=[np.fromfile(p,'<f2').reshape(1,s,4,64) for p in paths];O,L=ref(q,k,v)
    rec={}
    for tag,old in [('v5bench-C','C'),('v5bench-Dc1','Dc1')]:
        folder=V5/'accept'/name;op=folder/f'{tag}_out.bin';lp=folder/f'{tag}_lse.bin'
        oo=np.fromfile(op,'<f4').reshape(O.shape);ll=np.fromfile(lp,'<f4').reshape(L.shape)
        prev=V4/'diagnostic_results'/name
        err=abs(oo-O);hs=[float(np.linalg.norm(err[:,:,j,:])/max(np.linalg.norm(O[:,:,j,:]),1e-30)) for j in range(4)]
        assert sha(op)==sha(prev/f'{old}_out.bin') and sha(lp)==sha(prev/f'{old}_lse.bin')
        rec[tag]={'O_max':float(err.max()),'LSE_max':float(abs(ll-L).max()),'head_relL2_max':max(hs),'equals_v4_O_LSE':True,'out_sha256':sha(op),'lse_sha256':sha(lp)}
    res['identity'][name]=rec

build=json.loads((V5/'build_manifest_v5.json').read_text())
for tag in ['v5bench-C','v5bench-Dc1']:
    assert sha(V5/tag)==build[tag]['sha256']
    assert sha(V5/'src/softmax_mma.h')==build[tag]['softmax_mma_h_sha256']
for p in [V5/'timing/p1_timing.json',V5/'timing/p1_timing.ckpt.json',V5/'build_manifest_v5.json',V5/'src/softmax_mma.h',BASE/'csrc/flash_attn/src/softmax_mma.h',BASE/'csrc/flash_attn/src/softmax_mma_acc_s_rescale.h']:
    res['provenance'][str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
Path('/tmp/audit_v5_independent.json').write_text(json.dumps(res,indent=2))
print(json.dumps({'groups':res['groups'],'identity':res['identity'],'measurements':res['measurements']},indent=2),flush=True)
