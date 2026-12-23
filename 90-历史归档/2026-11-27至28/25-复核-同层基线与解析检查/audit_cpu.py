"""Audit arithmetic and analytic controls. No GPU calls."""
from pathlib import Path
import hashlib,json,math,random,statistics
HERE=Path(__file__).resolve().parent
bundle=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
def get(name):return json.loads(bundle[name]['text'])
ck=get('oppscreen/close/timing3/timing3_ckpt.json');per=ck['per'];reported=get('oppscreen/close/analysis3.json')
expected={f'{c}|{v}|s{s}|r{r}' for c in ['X1','X2','X3','X4'] for v in ['C','Dc1','E'] for s in range(1,4) for r in range(1,8)}
assert set(per)==expected
assert all(len(xs)==2 and all(isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and x>0 for x in xs) for xs in per.values())
assert set(ck['positions'])=={f's{s}|r{r}' for s in range(1,4) for r in range(1,8)}
assert all(set(v)=={'C','Dc1','E'} and all(x==11.5 for x in v.values()) for v in ck['positions'].values())
def ms(c,v,s,r):return statistics.mean(per[f'{c}|{v}|s{s}|r{r}'])
def effect(logs):return math.expm1(statistics.mean(logs))*100
out={'measurements':504,'keys':252,'position_means':11.5,'cells':{}}
for c in ['X1','X2','X3','X4']:
 rec={}
 for name,base,cand in [('Dc1_over_C','C','Dc1'),('C_over_E','E','C'),('Dc1_over_E','E','Dc1')]:
  rows=[[math.log(ms(c,base,s,r)/ms(c,cand,s,r)) for r in range(1,8)] for s in range(1,4)]
  logs=sum(rows,[]);rng=random.Random(20261128);bs=[]
  for _ in range(20000):
   picks=[rng.randrange(3) for _ in range(3)]
   bs.append(effect([rows[s][rng.randrange(7)] for s in picks for _ in range(7)]))
  bs.sort()
  rec[name]={'speedup_pct':effect(logs),'time_reduction_pct':-math.expm1(-statistics.mean(logs))*100,
    'per_session':[effect(row) for row in rows],'hierarchical_sensitivity':[bs[500],bs[19500]],
    'positive_rounds':sum(x>0 for x in logs),'negative_rounds':sum(x<0 for x in logs)}
 oracle=effect([max(0,math.log(ms(c,'C',s,r)/ms(c,'Dc1',s,r))) for s in range(1,4) for r in range(1,8)])
 rec['oracle_pct']=oracle
 assert abs(oracle-reported['cells'][c]['oracle']['pct'])<1e-9
 assert abs(rec['Dc1_over_C']['speedup_pct']-reported['cells'][c]['Dc1']['pct'])<1e-9
 rec['abs_median_ms']={v:statistics.median([ms(c,v,s,r) for s in range(1,4) for r in range(1,8)]) for v in ['C','Dc1','E']}
 out['cells'][c]=rec
out['pilot_spreads']={k:(max(v)-min(v))/statistics.mean(v) for k,v in ck.get('pilots',{}).items()}
out['note']='Intervals are short-run session/round sensitivity, not population guarantees; E backend not identified.'
(HERE/'timing_recomputed.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
