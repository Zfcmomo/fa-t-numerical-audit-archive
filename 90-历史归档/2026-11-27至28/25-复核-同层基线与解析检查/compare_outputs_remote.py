"""Read-only comparison of saved C/E outputs; does not invoke CUDA."""
from pathlib import Path
import hashlib,json
import numpy as np
base=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/oppscreen/cells')
out={}
for c,folder in [('X1','X1X2'),('X2','X1X2'),('X3','X3X4'),('X4','X3X4')]:
 p=base/folder
 cp=p/f'{c}_C_out.bin';ep=p/f'{c}_E_out.bin'
 ca=np.fromfile(cp,'<f4');ea=np.fromfile(ep,'<f4');assert ca.size==ea.size
 out[c]={'C_sha':hashlib.sha256(cp.read_bytes()).hexdigest(),'E_sha':hashlib.sha256(ep.read_bytes()).hexdigest(),
  'elements':int(ca.size),'different_elements':int(np.count_nonzero(ca!=ea)),
  'max_abs_difference':float(np.max(np.abs(ca-ea)))}
print(json.dumps(out,indent=2))
