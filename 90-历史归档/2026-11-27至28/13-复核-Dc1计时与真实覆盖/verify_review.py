"""Validate locally mirrored raw timing files and review summaries."""
from pathlib import Path
import ast,csv,hashlib,io,json,re,tarfile
HERE=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((HERE/'remote/audit_dc1_rounds_20261127.json').read_text())
assert a['summary']=={'noncausal':{'n':36,'pass':{'C':36,'D':6,'Dc0s':10,'Dc1':36}},'causal':{'n':3,'pass':{'Ccausal':3,'Dcausal':1,'Dc1causal':3}}}
assert abs(a['synthetic']['Dc1']['pooled_pct']-2.777646092)<1e-8
assert a['synthetic']['csv_count']==210
archive=HERE/'remote/dc1_timing_review_20261127.tar.gz'
assert sha(archive.read_bytes())=='701325035a99ee876b6ecbb732e4e3794878c62b46b5742fde2545e547815ca5'
with tarfile.open(archive) as t:
    for f in a['synthetic']['csv_hashes']:
        path=f['file'].split('/fwd_validation_audit_v4/')[1]
        data=t.extractfile(path).read();assert sha(data)==f['sha256']
        rows=list(csv.DictReader(io.StringIO(data.decode())))
        assert len(rows)==8 and all(int(r['nheads'])==32 and int(r['batchsize'])*int(r['seqlen'])==16384 for r in rows)
    real_c=t.extractfile('realbench-C.cu').read().decode()
    assert '#define USE_EXACT_ROW_MAX 1' in real_c
shared=(HERE/'remote/shared_softmax_mma.h').read_text()
assert 'USE_EXACT_ROW_MAX' not in shared and 'FLASH_EXACT_ROW_MAX' not in shared
assert sha((HERE/'remote/shared_softmax_mma.h').read_bytes())=='38eecb16dafdd7d0f5d60498ba64bc4c0bbc541bab9fa1bd3d86e37aabea03b7'
conf=json.loads((HERE/'remote/distilgpt2_config.json').read_text());assert conf['n_positions']==1024 and conf['n_head']==12
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
report=HERE/'复核结论与下一步指导-2026-11-27.md'
for target in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
    if ':' not in target and not target.startswith('#'):assert (report.parent/target.split('#')[0]).exists(),target
manifest={str(p.relative_to(HERE)):{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())}
          for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('PASS: 210 CSV hashes and geometries, archive hash, 39-case summary, source capability mismatch, model position limit, syntax and report links.')
