"""Collect existing fix2 and hypothesis files, without changing remote state."""
from pathlib import Path
import json,hashlib
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/oppscreen')
out={}
for sub in ['fix2','hyp']:
 for p in sorted((base/sub).rglob('*')):
  if p.is_file() and p.suffix in ('.py','.json','.log','.txt'):
   raw=p.read_bytes()
   if len(raw)<2000000:
    out[str(p.relative_to(base))]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'text':raw.decode(errors='replace')}
print(json.dumps(out))
