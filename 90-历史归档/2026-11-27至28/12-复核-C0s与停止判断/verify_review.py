"""Read-only local verification of this review's archived evidence."""
import ast, hashlib, json, re, tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
digest=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((HERE/'remote/audit_c0s_independent.json').read_text())
r=json.loads((HERE/'remote/results_v3.json').read_text())
assert len(a['cases'])==6 and len(r)==6
assert a['summary']['pass_per_variant']=={'D':2,'Dv3ref':2,'Dc0s':2,'Dc0srn':3}
assert a['summary']['all_ref_equal']
assert a['sass']['D']['all_address_lines']==46952
assert a['sass']['Dc0s']['all_address_lines']==46976
assert a['sass']['Dc0srn']['all_address_lines']==52472
archive=HERE/'remote/c0s_review_evidence.tar.gz'
assert digest(archive.read_bytes())=='02444adc2c397efe99340d56c910f76907bbbe5ba109312fa381850b802f143c'
count=0
with tarfile.open(archive) as t:
    assert json.load(t.extractfile('diagnostic_results/results_v3.json'))==r
    for case,entry in r.items():
        for tag,m in entry['metrics'].items():
            for suffix,key in [('out','out_sha256'),('lse','lse_sha256')]:
                assert digest(t.extractfile(f'diagnostic_results/{case}/{tag}_{suffix}.bin').read())==m[key]
                count+=1
assert count==48
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
p=HERE/'复核结论与下一步方案-2026-11-27.md'
for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
    if ':' not in link and not link.startswith('#'):assert (p.parent/link.split('#')[0]).exists(),link
manifest={str(p.relative_to(HERE)):{'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
          for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='MANIFEST.local.json'}
(HERE/'MANIFEST.local.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 48 archived tensor hashes, archive digest and JSON, six-case results, SASS totals, Python syntax, report links; manifest written.')
