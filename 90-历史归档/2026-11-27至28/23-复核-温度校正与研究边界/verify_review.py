"""Validate this review's artifacts; no GPU execution."""
from pathlib import Path
import ast,hashlib,json,math,re
HERE=Path(__file__).resolve().parent
bundle=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
for key,item in bundle.items():
 assert hashlib.sha256(item['text'].encode()).hexdigest()==item['sha256'],key
fix=json.loads((HERE/'fix2_recomputed.json').read_text())
assert fix['keys']==168 and fix['measurements']==336 and fix['position_means_all_7_5']
assert fix['cells']['X1']['correct_oracle_pct']==0
assert fix['cells']['X1']['saved_oracle_pct']<0
assert abs(fix['cells']['X2']['Dc1']['pct']-2.288795443593772)<1e-9
diag=json.loads((HERE/'model_diagnostics.json').read_text(encoding='utf-8-sig'))
for name in ('amp2','L1W0G0','L2W0G2'):
 r=diag['cases'][name]
 assert r['c1_vs_exact0s']['O_equal'] is False
 assert r['c1_vs_exact0s']['LSE_equal'] is False
 assert r['remove_FP16_P']['LSE_same_as_exact0s'] is True
 assert r['errors']['fullscale']['LSE_max']<r['errors']['exact0s']['LSE_max']/10
assert diag['zero_logits_counterexample']['bias']>.001
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'复核结论与研究建议-2026-11-28.md'
for url in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
 if not url.startswith('http'):assert (HERE/url.split('#')[0]).is_file(),url
files={str(p.relative_to(HERE)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 for p in HERE.rglob('*') if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':'read-only audit and CPU diagnostic models; no new GPU runs',
 'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: remote hashes, 336-measurement arithmetic, array mismatch, scale/P controls, analytic counterexample, links and syntax.')
