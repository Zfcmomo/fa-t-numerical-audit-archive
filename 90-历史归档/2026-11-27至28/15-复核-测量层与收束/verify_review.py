"""Verify local review artifacts only; does not certify unavailable remote data."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
changes=json.loads((HERE/'document_changes.json').read_text(encoding='utf-8'))
for rel, digest in changes['before_sha256'].items():
    assert hashlib.sha256((HERE/'preaudit_docs'/rel).read_bytes()).hexdigest()==digest, rel
for rel, digest in changes['after_sha256'].items():
    assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest, rel
for p in HERE.glob('*.py'):
    ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'复核结论与收尾建议-2026-11-28.md'
for link in re.findall(r'\]\(([^)]+)\)', report.read_text(encoding='utf-8')):
    assert (HERE/link.split('#')[0]).is_file(), link
subprocess.run([sys.executable, str(HERE/'audit_layer_stats.py'), '--self-test'], check=True)
items={}
for p in sorted(HERE.rglob('*')):
    if p.is_file() and p.name!='MANIFEST.local.json':
        items[str(p.relative_to(HERE))]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
for rel in ('14-复核-v5因果结论/build_layerbench.py','14-复核-v5因果结论/run_layer_check.py'):
    p=ROOT/rel
    items['../'+rel]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
(HERE/'MANIFEST.local.json').write_text(json.dumps({'scope':'local-only review; remote layer data unavailable',
    'files':items},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: archived prose hashes, current prose hashes, Python syntax, report links, synthetic stats checks.')
print('NOT VERIFIED: remote timing/binaries/QKV, Graph outputs, current GPU/source-tree state.')
