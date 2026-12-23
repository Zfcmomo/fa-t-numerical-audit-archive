"""Read-only FP64 recomputation from stored screening inputs/outputs; CPU only."""
from pathlib import Path
import hashlib,json
import numpy as np
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
root=base/'oppscreen';man=json.loads((root/'cells/manifest.json').read_text())
old=base/'cxx-tests/fwd_validation_audit_v5/h12/L2W0'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
out={'scope':'read-only CPU FP64 reference; no new kernel runs','inputs':{},'cells':{}}
for name,batch in [('X1X2',1),('X3X4',4)]:
 folder=root/'cells'/name;shape=(batch,1024,12,64)
 qkv=[];ident={}
 for n in 'qkv':
  p=folder/(n+'.bin');a=np.fromfile(p,'<f2');assert a.size==np.prod(shape)
  ident[n]=sha(p);assert ident[n]==man['cells'][name]['inputs'][n]
  qkv.append(a.reshape(shape).astype(np.float64))
 ident['different_batch_payloads']=[len({x[b].tobytes() for b in range(batch)}) for x in qkv]
 if batch==1:ident['equals_prior_h12']={n:sha(folder/(n+'.bin'))==sha(old/(n+'.bin')) for n in 'qkv'}
 out['inputs'][name]=ident
 q,k,v=qkv
 for causal,cell in [(True,'X1' if batch==1 else 'X3'),(False,'X2' if batch==1 else 'X4')]:
  O=np.empty(shape);L=np.empty((batch,12,1024));span=0.;mx=0.
  for b in range(batch):
   for h in range(12):
    z=q[b,:,h]@k[b,:,h].T*.125
    mx=max(mx,float(np.abs(z).max()));span=max(span,float((z.max(-1)-z.min(-1)).max()))
    if causal:z[np.triu_indices(1024,1)]=-np.inf
    m=z.max(-1);p=np.exp(z-m[:,None]);den=p.sum(-1)
    O[b,:,h]=p@v[b,:,h]/den[:,None];L[b,h]=m+np.log(den)
  tag='causal' if causal else 'noncausal'
  Ofile=np.fromfile(folder/('ref_out_'+tag+'.bin'),'<f4').reshape(shape)
  Lfile=np.fromfile(folder/('ref_lse_'+tag+'.bin'),'<f4').reshape(L.shape)
  entry={'reference_f32_rounding_O_max':float(abs(O-Ofile).max()),
    'reference_f32_rounding_LSE_max':float(abs(L-Lfile).max()),'full_unmasked_max_abs_logit':mx,'full_unmasked_max_span':span,'candidates':{}}
  for cand in ['C','D','Dc1']:
   op=folder/f'{cell}_{cand}_out.bin';lp=folder/f'{cell}_{cand}_lse.bin'
   o=np.fromfile(op,'<f4').reshape(shape);l=np.fromfile(lp,'<f4').reshape(L.shape)
   error=o-O;ab=np.abs(error);errL=np.abs(l-L)
   head=[float(np.linalg.norm(error[:,:,h])/np.linalg.norm(O[:,:,h])) for h in range(12)]
   bh=[float(np.linalg.norm(error[b,:,h])/np.linalg.norm(O[b,:,h])) for b in range(batch) for h in range(12)]
   m={'o_max_abs':float(ab.max()),'o_rel_l2':float(np.linalg.norm(error)/np.linalg.norm(O)),
     'head_relL2_max_batch_pooled':max(head),'batch_head_relL2_max':max(bh),'lse_max_abs':float(errL.max()),
     'finite':bool(np.isfinite(o).all() and np.isfinite(l).all()),'output_sha256':sha(op),'lse_sha256':sha(lp)}
   m['O_only']=m['finite'] and m['o_max_abs']<=.01 and m['o_rel_l2']<=.01 and max(bh)<=.01
   m['O_LSE']=m['O_only'] and m['lse_max_abs']<=.01
   entry['candidates'][cand]=m
  out['cells'][cell]=entry
print(json.dumps(out,indent=2))
