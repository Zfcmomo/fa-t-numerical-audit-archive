"""Small CPU review of saved model3; does not execute its main."""
import hashlib
import json
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parent
ns = {}
exec(compile((p/'online_model3.py').read_text().rsplit('\nmain()', 1)[0], 'model3', 'exec'), ns)
ms = np.linspace(0.01, 2000, 200001, dtype=np.float32)
off = (ms * ns['C']).astype(np.float32)
separate = ns['simt_exp'](ms[:, None], off)[:, 0]
fused = (ms.astype(np.float64)*float(ns['C'])-off.astype(np.float64)).astype(np.float32)
out = {'sha256': {n:hashlib.sha256((p/n).read_bytes()).hexdigest()
       for n in ('online_model3.py','online_model3.json')},
       'lambda':float(ns['LAM32']),
       'simt_at_s_equals_m':{'samples':len(ms),
          'separate_nonzero':int(np.count_nonzero(separate)),
          'fused_nonzero':int(np.count_nonzero(fused)),
          'max_abs_difference':float(np.max(np.abs(fused-separate)))}}
(p/'model3_checks.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
