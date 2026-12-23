"""Read-only remote cuobjdump; does not execute any CUDA kernel."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, json, hashlib

ROOT = Path(__file__).parent
REMOTE = '/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere/cxx-tests'
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes','-i',r'D:\flashattention-t-artifact\.dsh-ssh\id_a100','xuzz@192.168.70.187']
BINS = {'A':'fwd_scan64/bin/bench-h64-r0-r0','B':'fwd_scan64/bin/bench-h64-r12-r4',
        'C':'fwd_fourcell/build/bench-h64-r0-r0-exact','D':'fwd_fourcell/build/bench-h64-r12-r4-exact',
        'C2':'fwd_fourcell/build/bench-h64-r0-r0-exact-redux','D2':'fwd_fourcell/build/bench-h64-r12-r4-exact-redux'}
(ROOT/'sass').mkdir(exist_ok=True)
def one(item):
    tag,rel=item
    exe=REMOTE+'/'+rel
    results={}
    for name,command in [('sass','/usr/local/cuda-12.4/bin/cuobjdump --dump-sass '+exe),('resources','/usr/local/cuda-12.4/bin/cuobjdump --dump-resource-usage '+exe),('sha256','sha256sum '+exe)]:
        p=subprocess.run(SSH+[command],capture_output=True,timeout=90)
        if p.returncode: raise RuntimeError((tag,name,p.stderr.decode(errors='replace')))
        target=ROOT/'sass'/(tag+'.'+name+'.txt')
        target.write_bytes(p.stdout)
        results[name]={'bytes':len(p.stdout),'sha256':hashlib.sha256(p.stdout).hexdigest()}
    return tag,results
manifest=dict(ThreadPoolExecutor(max_workers=3).map(one,BINS.items()))
(ROOT/'sass'/'fetch_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
