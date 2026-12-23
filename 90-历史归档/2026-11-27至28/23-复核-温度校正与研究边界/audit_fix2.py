"""Independent arithmetic on fix2 raw checkpoint, not another GPU run."""
from pathlib import Path
import json,math,statistics
HERE=Path(__file__).resolve().parent
bundle=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
def get(name):return json.loads(bundle[name]['text'])
ck=get('fix2/timing/timing2_ckpt.json');per=ck['per'];analysis=get('fix2/analysis2.json')
vs=['C','Dc1','flash_api','flash_graph'];cells=['X1','X2']
expected={f'{c}|{v}|s{s}|r{r}' for c in cells for v in vs for s in range(1,4) for r in range(1,8)}
assert set(per)==expected
assert all(len(x)==2 and all(isinstance(t,(int,float)) and not isinstance(t,bool) and math.isfinite(t) and t>0 for t in x) for x in per.values())
assert len(ck['positions'])==21 and all(set(x)==set(vs) and all(t==7.5 for t in x.values()) for x in ck['positions'].values())
def mean(c,v,s,r):return statistics.mean(per[f'{c}|{v}|s{s}|r{r}'])
def pct(x):return math.expm1(statistics.mean(x))*100
out={'keys':len(per),'measurements':2*len(per),'position_means_all_7_5':True,'cells':{}}
for c in cells:
 rec={}
 for v in vs:
  x=[math.log(mean(c,'C',s,r)/mean(c,v,s,r)) for s in range(1,4) for r in range(1,8)]
  rec[v]={'pct':pct(x),'median_ms':statistics.median(mean(c,v,s,r) for s in range(1,4) for r in range(1,8)),
    'per_session_pct':[pct(x[i*7:(i+1)*7]) for i in range(3)]}
  assert abs(rec[v]['pct']-analysis['cells'][c][v]['pct'])<1e-9
 oracle=[]
 for s in range(1,4):
  for r in range(1,8):
   oracle.append(math.log(mean(c,'C',s,r)/min(mean(c,'C',s,r),mean(c,'Dc1',s,r))))
 rec['correct_oracle_pct']=pct(oracle)
 rec['saved_oracle_pct']=analysis['cells'][c]['oracle']['pct']
 best='C' if c=='X1' else 'Dc1'
 rec['cross_protocol_best_vs_flash_pct']=pct([math.log(mean(c,'flash_graph',s,r)/mean(c,best,s,r)) for s in range(1,4) for r in range(1,8)])
 out['cells'][c]=rec
out['scope']='Arithmetic verified; comparisons still mix custom API loop and Python Graph replay; not a portable performance bound.'
(HERE/'fix2_recomputed.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
