"""Validate this review's saved computations; never runs GPU work."""
from pathlib import Path
import ast,hashlib,json,re
HERE=Path(__file__).resolve().parent
b=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
for name,rec in b.items():
 if 'text' in rec:assert hashlib.sha256(rec['text'].encode()).hexdigest()==rec['sha256'],name
t=json.loads((HERE/'timing_recomputed.json').read_text())
assert t['keys']==252 and t['measurements']==504
assert abs(t['cells']['X1']['C_over_E']['time_reduction_pct']-31.41551024461587)<1e-8
assert t['cells']['X4']['C_over_E']['speedup_pct']<0
assert t['cells']['X4']['Dc1_over_E']['speedup_pct']>3
a=json.loads((HERE/'analytic_diagnostics.json').read_text())
assert all(r['max_quantization_error']==0 for r in a['quantization_probe'])
assert abs(a['constant_row_offset'][2]['pure_quantization_lse_error'])>.01
ce=json.loads((HERE/'C_E_arrays.json').read_text(encoding='utf-8-sig'))
assert set(ce)=={'X1','X2','X3','X4'} and all(r['different_elements']>0 for r in ce.values())
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'复核结论与下一步建议-2026-11-28.md'
for url in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
 if not url.startswith('http'):assert (HERE/url.split('#')[0]).is_file(),url
files={str(p.relative_to(HERE)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 for p in HERE.rglob('*') if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':'read-only sources, CPU arithmetic and saved-array comparison; no new GPU work',
 'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: source hashes, 504 measurements, speed/latency conversion, C/E array differences, quantization controls, links and syntax.')
print('Not established: E selected backend, comparable kernel speedup, new algorithm feasibility.')
