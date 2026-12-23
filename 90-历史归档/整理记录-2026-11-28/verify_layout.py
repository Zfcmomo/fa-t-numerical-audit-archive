"""Verify that reorganisation preserved originals and active references."""
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ARCHIVE=ROOT/'90-历史归档/2026-11-27至28'
before=json.loads((HERE/'before_manifest.json').read_text(encoding='utf-8'))['files']
errors=[]
for rel,meta in before.items():
 p=ARCHIVE/rel
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']:
  errors.append(f'Historical content changed or missing: {rel}')
expected={'16-稿件','17-论文定位与研究路线','18-证据固定与账本','90-历史归档'}
if {p.name for p in ROOT.iterdir() if p.is_dir()} != expected:errors.append('Unexpected active directory layout')
if {p.name for p in (ROOT/'17-论文定位与研究路线').iterdir()} != {'研究总览.md','下一步.md','证据索引.md'}:
 errors.append('17 contains unexpected files')
docs=[ROOT/'README.md',ROOT/'16-稿件/README.md',ROOT/'16-稿件/数值审计与性能边界-初稿-2026-11-28.md',
 ROOT/'18-证据固定与账本/README.md',ROOT/'18-证据固定与账本/证据固定记录-2026-11-28.md',ROOT/'90-历史归档/README.md',
 *(ROOT/'17-论文定位与研究路线').glob('*.md')]
for p in docs:
 for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
  if target.startswith(('http:','https:','mailto:','#')):continue
  local=target.strip('<>').split('#')[0]
  if not (p.parent/local).exists():errors.append(f'Broken live link {p.name}: {target}')
old=json.loads((ARCHIVE/'18-证据固定与账本/数据账本.json').read_text(encoding='utf-8'))
new=json.loads((ROOT/'18-证据固定与账本/数据账本.json').read_text(encoding='utf-8'))
for key in ('entries','sources','doc_sources','superseded'):
 if old.get(key)!=new.get(key):errors.append(f'Ledger field altered: {key}')
for p in (ROOT/'18-证据固定与账本').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
result={'historical_files_verified':len(before),'ledger_entries_preserved':len(new['entries']),
 'active_documents_checked':len(docs),'errors':errors,
 'preexisting_check_note':'Before reorganisation, bundled Python reported two negligible hier_drift comparisons: 4.44e-16 and 6.94e-18 versus zero. These are not migration changes.'}
(HERE/'layout_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True,indent=2))
if errors:raise SystemExit(1)
