"""Read-only local consistency verification for this review's evidence."""
from pathlib import Path
import ast, hashlib, json, re, tarfile

HERE = Path(__file__).resolve().parent
def sha(data): return hashlib.sha256(data).hexdigest()
data=json.loads((HERE/'remote/diagnostic_results.json').read_text())
assert sum(len(v['metrics']) for v in data.values()) == 27
assert len(data) == 5
for p in HERE.glob('*.py'):
    ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
archive=HERE/'remote/audit_v2_evidence_20261127.tar.gz'
assert sha(archive.read_bytes())=='abb228ef4ee176ade535250ac6dd0b3dda3bb2dd94a750a6dd7e34d8849c93f3'
with tarfile.open(archive) as tar:
    for name, row in data.items():
        for tag, metrics in row['metrics'].items():
            for suffix,key in [('out','out_sha256'),('lse','lse_sha256')]:
                f=tar.extractfile(f'diagnostic_results/{name}/{tag}_{suffix}.bin')
                assert f is not None
                assert sha(f.read()) == metrics[key],(name,tag,key)
    inner=json.load(tar.extractfile('diagnostic_results/results.json'))
    assert inner == data
for old in ['real_layer_replay.py','replay_matrix.py']:
    assert (HERE.parent/'08-实验执行'/old).read_bytes()==(HERE/'preaudit_docs'/old).read_bytes()
audit=json.loads((HERE/'remote/audit_existing_20261127.json').read_text())
assert audit['summary']['pass']=={'A':8,'B':6,'C':36,'D':6}
assert all(audit['summary'][k]==0 for k in ['raw_equal_BD_O','raw_equal_BD_LSE'])
assert .987<audit['summary']['corr_span_lse']<.988
missing=[]
for p in [HERE/'复核报告与下一步-2026-11-27.md',HERE.parent/'README.md']:
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
        if ':' not in target and not target.startswith('#'):
            if not (p.parent/target.split('#')[0]).exists():missing.append((str(p),target))
assert not missing, missing
print('PASS: 27 outputs and LSE hashes, archive digest and JSON, 7 Python syntax checks, historical script preservation, replay summary, report links.')
