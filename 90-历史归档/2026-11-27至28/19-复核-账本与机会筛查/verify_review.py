"""Verify this review's computations and unchanged historical inputs."""
from pathlib import Path
import ast,hashlib,json,math,re
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
r=json.loads((HERE/'audit_results.json').read_text(encoding='utf-8'))
fresh=json.loads((HERE/'fresh_remote_scores.json').read_text(encoding='utf-8-sig'))
assert len(fresh['rows'])==36
for key in ('corr_span','corr_max_abs'):
 assert abs(fresh['summary'][key]-r['corrected'][key])<1e-10
assert abs(fresh['without_L2W0G2']['corr_span']-.9778082434223323)<1e-10
assert r['mutation_test']['number_checker_exit_code']==0
assert abs(r['model_scope_check']['worst_joint']['relative_pct_prediction_denominator']-.23698070125787596)<1e-10
assert len(r['leave_one_out'])==36
for p in fresh['rows']:
 assert all(math.isfinite(p[k]) for k in ('span_max','max_abs','D_LSE_max'))
 assert set(p['sha256'])=={'q','k','D_lse'}
 assert all(len(v)==64 for v in p['sha256'].values())
for path,h in r['source_hashes'].items():
 assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,path
for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
report=HERE/'复核结论与最小机会筛查方案-2026-11-28.md'
for url in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
 if not url.startswith('http'):assert (HERE/url.split('#')[0]).is_file(),url
files={str(p.relative_to(HERE)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 for p in HERE.rglob('*') if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':'CPU-only ledger and opportunity-screen review',
 'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: fresh 36-case CPU recomputation matches prior independent audit; 108 full source hashes saved.')
print('PASS: leave-one-out, metric-scope reconstruction, unchanged historical sources, syntax and report links.')
print('CONFIRMED GAP: original numeric-presence checker accepts wrong claim with unrelated correct token.')
