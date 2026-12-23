"""Independent CPU-only ledger/source check; originals are never overwritten."""
from pathlib import Path
import contextlib, hashlib, importlib.util, io, json, math, re, statistics, tempfile

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
def read(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def corr(a,b):
 ma,mb=statistics.mean(a),statistics.mean(b)
 return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
def load_module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

audit=read('11-复核-数值与真实回放/remote/audit_existing_20261127.json')
matrix=read('11-复核-数值与真实回放/remote/matrix.json')
replay=read('11-复核-数值与真实回放/remote/replay.json')
ledger=read('18-证据固定与账本/数据账本.json')
rows=audit['replay'];expected={f'L{l}W{w}G{g}' for l in range(6) for w in (0,2) for g in range(3)}
assert {x['name'] for x in rows}==expected and len(rows)==36
by_old={f"L{x['layer']}W{x['window']}G{x['group']}":x for x in matrix['rows']}
by_r={(x['layer'],x['window'],x['head']):x for x in replay['rows']}
errors=[x['variants']['D']['LSE'] for x in rows]
span=[x['span_max'] for x in rows];absolute=[x['max_abs'] for x in rows]
assert all(math.isfinite(x) for x in span+absolute+errors)
loo=[]
for i in range(len(rows)):
 keep=[j for j in range(len(rows)) if j!=i]
 loo.append({'removed':rows[i]['name'],'corr_span':corr([span[j] for j in keep],[errors[j] for j in keep]),
             'corr_max_abs':corr([absolute[j] for j in keep],[errors[j] for j in keep])})
oldlogits=[by_old[x['name']]['max_abs_logit'] for x in rows]
sp_replay=[];max_replay=[]
for x in rows:
 m=re.fullmatch(r'L(\d+)W(\d+)G(\d+)',x['name']);l,w,g=map(int,m.groups())
 cells=[by_r[(l,w,h)] for h in range(4*g,4*g+4)]
 sp_replay.append(max(c['span_full_max'] for c in cells));max_replay.append(max(c['max_abs_logit'] for c in cells))
result={'scope':'recompute from existing independent FP16 audit statistics; original raw-array audit predates this turn',
 'corrected':{'n':36,'corr_span':corr(span,errors),'corr_max_abs':corr(absolute,errors),
   'span_p50':statistics.median(span),'span_max':max(span),'max_abs_p50':statistics.median(absolute)},
 'ledger_reproduction':{'corr_with_old_max_abs':corr(oldlogits,errors),'corr_with_replay_span':corr(sp_replay,errors),
  'corr_with_replay_max_abs':corr(max_replay,errors),'note':'replay uses projection FP32 summary; independent audit uses actual FP16 files'},
 'leave_one_out':loo,
 'examples':[{k:x[k] for k in ('name','span_max','max_abs','old_span','old_max')} for x in rows if x['name'] in ('L1W0G0','L2W0G2')],
 'ledger_entries':len(ledger['entries'])}

model=read('12-复核-C0s与停止判断/remote/model_c0s_faithful.json')
six=read('12-复核-C0s与停止判断/remote/results_v3.json')
pairs=[('sweep/amp01.0_s0','synthetic_amp1'),('sweep/amp02.0_s0','synthetic_amp2'),
 ('sweep/amp04.0_s0','synthetic_amp4'),('replay_matrix/L1W0G0','real_L1W0G0'),
 ('replay_matrix/L2W0G2','real_L2W0G2')]
model_rows=[]
for mk,vk in [('rzc0s','Dc0s'),('rnc0s','Dc0srn')]:
 for case,name in pairs:
  for i,metric in enumerate(('O_max','LSE_max')):
   predicted=model[case][mk]['error_vs_ref'][i]
   observed=six[name]['metrics'][vk][metric]
   model_rows.append({'mode':mk,'case':name,'metric':metric,'predicted':predicted,'observed':observed,
     'relative_pct_prediction_denominator':abs(predicted-observed)/abs(predicted)*100,
     'relative_pct_observation_denominator':abs(predicted-observed)/abs(observed)*100})
result['model_scope_check']={'worst_joint':max(model_rows,key=lambda x:x['relative_pct_prediction_denominator']),
 'worst_LSE_only':max((x for x in model_rows if x['metric']=='LSE_max'),key=lambda x:x['relative_pct_observation_denominator']),
 'all':model_rows}

# Run the original manuscript checker on a throwaway mutated manuscript.
# The link checker is disabled only to isolate number-to-claim validation.
checker=load_module(ROOT/'18-证据固定与账本/check_manuscript.py','manuscript_checker')
text=checker.MS.read_text(encoding='utf-8')
bad=text.replace('−2.6693%','−9.9999%')+'\n\n无关的备忘数字：−2.6693%\n'
assert bad!=text and '−9.9999%' in bad
with tempfile.TemporaryDirectory(prefix='fa-ledger-check-') as td:
 target=Path(td)/'mutated.md';target.write_text(bad,encoding='utf-8')
 checker.MS=target;checker.LINK_RE=re.compile(r'(?!)')
 out=io.StringIO()
 with contextlib.redirect_stdout(out):rc=checker.main()
 result['mutation_test']={'wrong_claim':'all −2.6693% tokens replaced with −9.9999%; correct token appended in unrelated note',
  'number_checker_exit_code':rc,'checker_output':out.getvalue(),
  'meaning':'PASS does not bind a value to its cited claim; link validation isolated from this test'}
assert rc==0
result['source_hashes']={rel:sha(ROOT/rel) for rel in [
 '11-复核-数值与真实回放/remote/audit_existing_20261127.json',
 '11-复核-数值与真实回放/remote/matrix.json','11-复核-数值与真实回放/remote/replay.json',
 '18-证据固定与账本/数据账本.json','18-证据固定与账本/build_ledger.py','18-证据固定与账本/check_manuscript.py',
 '16-稿件/数值审计与性能边界-初稿-2026-11-28.md']}
target=HERE/'audit_results.json'
target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','leave_one_out')},ensure_ascii=True,indent=2))
print('leave-one-out span range',min(x['corr_span'] for x in loo),max(x['corr_span'] for x in loo))
print('remove L2W0G2',[x for x in loo if x['removed']=='L2W0G2'])
