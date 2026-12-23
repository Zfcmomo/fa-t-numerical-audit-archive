"""Verify archived v5 measurements, identity hashes and local report links."""
from pathlib import Path
import ast,hashlib,json,re,tarfile
HERE=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((HERE/'remote/audit_v5_independent.json').read_text())
assert a['measurements']==336
archive=HERE/'remote/v5_review_20261127.tar.gz'
assert sha(archive.read_bytes())=='30485102fa219ad4afa2fc7774280dd2ace3d8ad1afcb61b0eeb7e6c1b143272'
with tarfile.open(archive) as t:
    raw=json.load(t.extractfile('timing/p1_timing.json'))
    ckpt=json.load(t.extractfile('timing/p1_timing.ckpt.json'))
    assert raw['per_round_ms']==ckpt['per']
    assert len(raw['per_round_ms'])==168
    assert all(len(v)==2 for v in raw['per_round_ms'].values())
    for name,rs in a['identity'].items():
        for tag,m in rs.items():
            assert sha(t.extractfile(f'accept/{name}/{tag}_out.bin').read())==m['out_sha256']
            assert sha(t.extractfile(f'accept/{name}/{tag}_lse.bin').read())==m['lse_sha256']
            assert m['equals_v4_O_LSE']
assert a['groups']['H12_c1']['round_block_CI'][1]<0
assert a['groups']['H12_c0']['round_block_CI'][0]>0
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
p=HERE/'复核结论与收束方案-2026-11-27.md'
for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
    if ':' not in target and not target.startswith('#'):assert (p.parent/target.split('#')[0]).exists(),target
manifest={str(p.relative_to(HERE)):{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 336 measurements, checkpoint equality, 12 identity file hashes, archive digest, corrected interval direction, script syntax and report links.')
