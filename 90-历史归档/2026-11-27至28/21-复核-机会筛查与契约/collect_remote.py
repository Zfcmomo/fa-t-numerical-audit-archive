"""Read-only acquisition of existing screening results and source identities."""
from pathlib import Path
import hashlib,json
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
screen=base/'oppscreen';v5=base/'cxx-tests/fwd_validation_audit_v5'
rel=['correctness.json','oracle.json','sdpa.json','sdpa_graph.json','screen_summary.json','bundle.json',
 'timing/timing_ckpt.json','cells/manifest.json','run_timing.py','analyze_screen.py','run_sdpa.py',
 'run_sdpa_graph.py','make_cells.py','run_correctness.py','make_summary.py']
out={'files':{},'binaries':{},'sources':{}}
for name in rel:
 p=screen/name;raw=p.read_bytes()
 out['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'text':raw.decode()}
for tag in ['C','D','Dc1']:
 p=v5/('v5bench-'+tag)
 out['binaries'][tag]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 p=p.with_suffix('.cu');raw=p.read_bytes()
 out['sources'][tag]={'sha256':hashlib.sha256(raw).hexdigest(),'text':raw.decode()}
print(json.dumps(out))
