"""Check local evidence copies and research-note links, no GPU execution."""
from pathlib import Path
import ast, hashlib, json, re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
expected={
 'layer_ckpt.json':'0169599b1f1de94e324e7532d40ad53436ad5bef2ec9b9f00c2e9965e8d6d158',
 'layer_summary.json':'d020daf46294805dee9cc94da08a14841a1a5aa7b57280c42408a1e1934450a2',
 'identity_layer.json':'116bf9756ab965485f408e76f16017b70830db564c7955bef30b281fbdbc6dc7',
}
for name,value in expected.items():assert sha(HERE/'layer_recheck'/name)==value,name
data=json.loads((HERE/'layer_recheck/independent_stats.json').read_text())
assert data['expected_keys']==126 and data['measurements']==252
for mode in ('api','graph'):
 row=data['results']['Dc1|'+mode]
 assert row['negative_rounds']==21
 assert all(x < 0 for x in row['hierarchical_session_round_sensitivity_95pct'])
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'研究阶段判断与高水平论文路线-2026-11-28.md'
for url in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
 if not url.startswith('http'):
  assert (HERE/url.split('#')[0]).is_file(),url
tracked=list(HERE.rglob('*'))+[
 ROOT/'16-稿件/数值审计与性能边界-初稿-2026-11-28.md',
 ROOT/'15-复核-测量层与收束/recompute_layer_exec.py',
 ROOT/'15-复核-测量层与收束/audit_layer_stats.py',
 ROOT/'06-背景资料/paper-全文.md',
]
manifest={str(p.relative_to(ROOT)):{'sha256':sha(p),'bytes':p.stat().st_size}
 for p in tracked if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':
 'Independent timing arithmetic and research positioning; not new GPU results or full numerical identity audit',
 'files':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 3 raw JSON hashes, 252-measurement reanalysis, report links, script syntax.')
print('No GPU kernels run; original manuscript and execution scripts unchanged.')
