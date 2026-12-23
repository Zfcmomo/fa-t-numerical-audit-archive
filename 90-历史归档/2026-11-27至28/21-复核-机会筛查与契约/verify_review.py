"""Verify review artifacts and their arithmetic, without GPU execution."""
from pathlib import Path
import ast,hashlib,json,re
HERE=Path(__file__).resolve().parent
bundle=json.loads((HERE/'remote_bundle.json').read_text(encoding='utf-8-sig'))
for name,rec in bundle['files'].items():
 assert hashlib.sha256(rec['text'].encode()).hexdigest()==rec['sha256'],name
stats=json.loads((HERE/'independent_screen.json').read_text())
fresh=json.loads((HERE/'fresh_correctness.json').read_text(encoding='utf-8-sig'))
assert stats['keys']==252 and stats['measurements']==504
assert stats['protocol']['is_full_palindrome'] is False
for c in ['X1','X2','X3','X4']:
 assert stats['cells'][c]['contracts']['O+LSE']['F']==['C','Dc1']
 assert fresh['cells'][c]['candidates']['C']['O_LSE']
 assert fresh['cells'][c]['candidates']['Dc1']['O_LSE']
 assert not fresh['cells'][c]['candidates']['D']['O_LSE']
assert fresh['cells']['X1']['candidates']['D']['O_only']
assert not any(fresh['cells'][c]['candidates']['D']['O_only'] for c in ['X2','X3','X4'])
assert fresh['inputs']['X3X4']['different_batch_payloads']==[4,4,4]
assert all(fresh['inputs']['X1X2']['equals_prior_h12'].values())
torchsrc=(HERE/'pytorch_v2.5.1_CUDAGraph.cpp').read_text()
assert 'cudaGraphLaunch(graph_exec_, at::cuda::getCurrentCUDAStream())' in torchsrc
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'复核结论与下一步-2026-11-28.md'
for url in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
 if not url.startswith('http'):assert (HERE/url).is_file(),url
files={str(p.relative_to(HERE)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 for p in HERE.rglob('*') if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':'read-only numerical recomputation and source review; no GPU launches',
 'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: remote text hashes, 504 measurements, four FP64 verdicts, input identity, source evidence and links.')
print('External 8–22% speedup not certified: replay/event stream mismatch remains in executed source.')
