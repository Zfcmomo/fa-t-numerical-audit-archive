"""Read-only collection of existing analytic and same-layer artifacts."""
from pathlib import Path
import hashlib,json
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
out={}
for sub in ['oppscreen']:
 for p in sorted((base/sub).rglob('*')):
  if p.is_file() and p.suffix in ('.py','.json','.log','.txt','.cu') and ('close' in str(p) or 'fix3' in str(p) or 'timing3' in str(p) or 'analytic' in str(p) or 'same' in str(p)):
   raw=p.read_bytes()
   if len(raw)<2000000:out[str(p.relative_to(base))]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'text':raw.decode(errors='replace')}
for name in ['v5bench-E','v5bench-E.cu','v5bench-E.link.log','build_manifest_v5.json']:
 p=base/'cxx-tests/fwd_validation_audit_v5'/name
 raw=p.read_bytes();rec={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
 if name!='v5bench-E':rec['text']=raw.decode(errors='replace')
 out[str(p.relative_to(base))]=rec
print(json.dumps(out))
