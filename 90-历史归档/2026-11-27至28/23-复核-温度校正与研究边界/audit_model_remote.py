"""CPU-only model audit; existing files unchanged, result emitted to stdout."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
p=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/oppscreen/hyp/model_h.py')
spec=importlib.util.spec_from_file_location('model_h',p);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
source=p.read_text();namespace={'__name__':'model_h_nopquant'}
exec(compile(source.replace('p.astype(np.float16).astype(np.float32) @','p.astype(np.float32) @'),str(p)+'#noPcast','exec'),namespace)
noP=namespace['model']
out={'model_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'t_ratio':h.T_RATIO,'cases':{}}
for name in ('amp2','L1W0G0','L2W0G2','T1'):
 q,k,v=h.load(*h.CASES[name]);O,L=h.ref(q,k,v)
 predictions={}
 for mode in ('c1','exact0s','fullscale','hr_raw','hr_tcorr','rz'):
  predictions[mode]=h.model(q,k,v,mode)
 rec={'errors':{mode:{'O_max':float(np.abs(o-O).max()),'LSE_max':float(np.abs(l-L).max())}
                for mode,(o,l) in predictions.items()}}
 c1=predictions['c1'];ex=predictions['exact0s']
 rec['c1_vs_exact0s']={'O_equal':bool(np.array_equal(c1[0],ex[0])),'LSE_equal':bool(np.array_equal(c1[1],ex[1])),
  'O_max_diff':float(np.abs(c1[0]-ex[0]).max()),'LSE_max_diff':float(np.abs(c1[1]-ex[1]).max()),
  'LSE_diff_elements':int(np.count_nonzero(c1[1]!=ex[1]))}
 o,l=noP(q,k,v,'exact0s')
 rec['remove_FP16_P']={'O_max':float(np.abs(o-O).max()),'LSE_max':float(np.abs(l-L).max()),
 'LSE_same_as_exact0s':bool(np.array_equal(l,ex[1]))}
 out['cases'][name]=rec
out['zero_logits_counterexample']={'N':1024,'correct_LSE':float(np.log(1024)),
 'temperature_corrected_LSE':float(h.T_RATIO*np.log(1024)),
 'bias':float((h.T_RATIO-1)*np.log(1024))}
print(json.dumps(out,indent=2))
