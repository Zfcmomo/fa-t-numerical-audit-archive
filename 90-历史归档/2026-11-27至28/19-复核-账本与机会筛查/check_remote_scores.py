"""Fresh read-only CPU calculation from 36 remote FP16 Q/K and D LSE files."""
from pathlib import Path
import hashlib,json,math
import numpy as np
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/cxx-tests/fwd_invariant/replay_matrix')
matrix=json.loads((base/'matrix.json').read_text())
expected={f'L{l}W{w}G{g}' for l in range(6) for w in (0,2) for g in range(3)}
actual={f"L{x['layer']}W{x['window']}G{x['group']}" for x in matrix['rows']}
assert actual==expected and len(matrix['rows'])==36
rows=[]
for name in sorted(expected):
 folder=base/name;sha={}
 arrays=[]
 for c in ('q','k'):
  raw=(folder/(c+'.bin')).read_bytes();sha[c]=hashlib.sha256(raw).hexdigest()
  a=np.frombuffer(raw,dtype='<f2');assert a.size==1024*4*64
  arrays.append(a.reshape(1024,4,64).astype(np.float64))
 q,k=arrays;spans=[];absolutes=[];ref=np.empty((4,1024),dtype=np.float64)
 for h in range(4):
  z=q[:,h,:]@k[:,h,:].T*.125
  m=z.max(-1);spans.append(float((m-z.min(-1)).max()));absolutes.append(float(np.abs(z).max()))
  ref[h]=m+np.log(np.exp(z-m[:,None]).sum(-1))
 raw=(folder/'D_lse.bin').read_bytes();sha['D_lse']=hashlib.sha256(raw).hexdigest()
 lse=np.frombuffer(raw,dtype='<f4');assert lse.size==4*1024
 err=float(np.abs(lse.reshape(4,1024)-ref).max())
 assert all(math.isfinite(x) for x in spans+absolutes+[err])
 rows.append({'name':name,'span_max':max(spans),'max_abs':max(absolutes),'D_LSE_max':err,'sha256':sha})
def corr(a,b):return float(np.corrcoef(a,b)[0,1])
def summary(rs):return {'corr_span':corr([x['span_max'] for x in rs],[x['D_LSE_max'] for x in rs]),
 'corr_max_abs':corr([x['max_abs'] for x in rs],[x['D_LSE_max'] for x in rs])}
print(json.dumps({'scope':'fresh FP64 arithmetic from exact remote FP16 input bytes; no GPU launches',
 'rows':rows,'summary':summary(rows),'without_L2W0G2':summary([x for x in rows if x['name']!='L2W0G2'])},indent=2))
