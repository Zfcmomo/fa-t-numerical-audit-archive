"""CPU-only reanalysis of captured screening evidence; no new measurements."""
from pathlib import Path
import hashlib,json,math,random,statistics
HERE=Path(__file__).resolve().parent
bundle=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
def obj(name): return json.loads(bundle['files'][name]['text'])
per=obj('timing/timing_ckpt.json')['per'];correct=obj('correctness.json');reported=obj('screen_summary.json')
cells=['X1','X2','X3','X4'];cands=['C','D','Dc1']
expected={f'{c}|{a}|s{s}|r{r}' for c in cells for a in cands for s in range(1,4) for r in range(1,8)}
assert set(per)==expected and len(per)==252
assert all(len(v)==2 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>0 for x in v) for v in per.values())
def ms(c,a,s,r):return statistics.mean(per[f'{c}|{a}|s{s}|r{r}'])
def pct(logs):return math.expm1(statistics.mean(logs))*100
def interval(rows):
 rng=random.Random(20261128);values=[]
 for _ in range(20000):
  ss=[rng.randrange(3) for _ in range(3)]
  values.append(pct([rows[s][rng.randrange(7)] for s in ss for _ in range(7)]))
 values.sort();return [values[500],values[19500]]
out={'measurements':504,'keys':252,'cells':{},'protocol':{}}
for c in cells:
 rec={'direct':{}}
 for a in ['D','Dc1']:
  rows=[[math.log(ms(c,'C',s,r)/ms(c,a,s,r)) for r in range(1,8)] for s in range(1,4)]
  rec['direct'][a]={'paired_geom_pct':pct(sum(rows,[])),'session_pct':[pct(row) for row in rows],
   'negative_rounds':sum(x<0 for x in sum(rows,[])),'positive_rounds':sum(x>0 for x in sum(rows,[])),
   'hierarchical_sensitivity':interval(rows)}
 rec['contracts']={}
 for contract in ['O+LSE','O_only']:
  F=[]
  for a in cands:
   m=correct['cells'][c]['candidates'][a]
   ok=(m['finite'] and m['o_max_abs']<=.01 and m['o_rel_l2']<=.01 and m['head_relL2_max']<=.01
       and (contract=='O_only' or m['lse_max_abs']<=.01))
   if ok:F.append(a)
  assert F==reported['cells'][c]['contracts'][contract]['F']
  if not F: rec['contracts'][contract]={'F':F};continue
  ratios=[ms(c,'C',s,r)/min(ms(c,a,s,r) for a in F) for s in range(1,4) for r in range(1,8)]
  global_pick=min(F,key=lambda a:statistics.mean([math.log(ms(c,a,s,r)) for s in range(1,4) for r in range(1,8)]))
  oracle=pct([math.log(x) for x in ratios])
  assert abs(oracle-reported['cells'][c]['contracts'][contract]['oracle_pct'])<1e-9
  actual_loo=[]
  for held in range(1,4):
   pick=min(F,key=lambda a:statistics.mean([math.log(ms(c,a,s,r)) for s in range(1,4) if s!=held for r in range(1,8)]))
   actual_loo.append({'held':held,'pick':pick,'pct':pct([math.log(ms(c,'C',held,r)/ms(c,pick,held,r)) for r in range(1,8)])})
  rec['contracts'][contract]={'F':F,'per_round_hindsight_oracle_pct':oracle,'global_pick':global_pick,
   'fixed_pick_geom_pct':pct([math.log(ms(c,'C',s,r)/ms(c,global_pick,s,r)) for s in range(1,4) for r in range(1,8)]),
   'true_leave_one_session_out':actual_loo}
 out['cells'][c]=rec
# Reproduce task order literally: reverse cells, never candidates.
order=['X1','X2','X3','X4']
seq=[(c,a) for c in order+order[::-1] for a in cands]
centres={a:statistics.mean([i for i,x in enumerate(seq) if x[1]==a]) for a in cands}
out['protocol']={'example_sequence':seq,'candidate_average_zero_based_position':centres,
 'is_full_palindrome':seq==seq[::-1],
 'comment':'C/D/Dc1 mean positions are 10.5/11.5/12.5 instead of all 11.5; input-cell reversal is not full task reversal'}
out['source_hashes']={k:v['sha256'] for k,v in bundle['files'].items()}
out['limits']='Arithmetic and source review, not new GPU measurement. External graph timing has stream mismatch; no fair external speedup certified.'
(HERE/'independent_screen.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out['cells'],indent=2))
print(json.dumps(out['protocol'],indent=2))
