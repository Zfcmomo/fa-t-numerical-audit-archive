"""Demonstrate false passes without launching GPU work."""
from pathlib import Path
from unittest.mock import patch
import tempfile,sys,json,hashlib,struct,importlib.util,contextlib,io

ROOT=Path(__file__).parent
def run_case(script,case):
    spec=importlib.util.spec_from_file_location('gate_under_test',script)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); data=p/'input.bin';data.write_bytes(b'\0'*8)
        sha=hashlib.sha256(data.read_bytes()).hexdigest()
        man={'harness':'invariant','shape':[1,2,1,1],'scale':1.,
             'inputs':{k:{'path':str(data),'sha256':sha} for k in ['q','k','v']},
             'required_variants':[{'tag':'fake','exe':sys.executable}],
             'per_head':{'0':{'kind':'numeric','target':1.,'tol':.001,'lse':'expect_finite'}},
             'out_dir':str(p/'out')}
        values=[1.,1.];lses=[0.,0.]
        if case=='batch2_bad_unchecked':man['shape'][0]=2;values=[1.,1.,0.,0.];lses=[0.]*4
        if case=='correct_batch2':man['shape'][0]=2;values=[1.]*4;lses=[0.]*4
        if case=='empty_variants':man['required_variants']=[]
        if case=='empty_heads':man['per_head']={}
        if case=='unknown_kind':man['per_head']['0']['kind']='typo';values=[0.,0.]
        if case=='nan_as_expected_inf':man['per_head']['0']['lse']={'inf_rows':2};lses=[float('nan')]*2
        data.write_bytes(b'\0'*(2*man['shape'][0]*man['shape'][1]*man['shape'][2]*man['shape'][3]))
        for val in man['inputs'].values():val['sha256']=hashlib.sha256(data.read_bytes()).hexdigest()
        (p/'manifest.json').write_text(json.dumps(man),encoding='utf-8')
        def fake(cmd,**kwargs):
            Path(cmd[-2]).write_bytes(struct.pack('<'+'f'*len(values),*values))
            Path(cmd[-1]).write_bytes(struct.pack('<'+'f'*len(lses),*lses))
            return type('Result',(),{'returncode':0,'stdout':'','stderr':''})()
        with patch.object(sys,'argv',['gate','--manifest',str(p/'manifest.json')]), patch.object(mod.subprocess,'run',fake), contextlib.redirect_stdout(io.StringIO()):
            try:return mod.main()
            except Exception:return 'exception'

if __name__=='__main__':
    scripts={'local_v3':ROOT.parent/'03-工具'/'check_correct_v3.py','executed_v3':ROOT/'remote_invariant'/'check_correct_v3.py','new_v4':ROOT.parent/'03-工具'/'check_correct_v4.py'}
    results={k:{case:run_case(script,case) for case in ['batch2_bad_unchecked','empty_variants','empty_heads','unknown_kind','nan_as_expected_inf','correct_batch2']} for k,script in scripts.items()}
    (ROOT/'v3_false_passes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
    assert all(results['new_v4'][k]==1 for k in results['new_v4'] if k!='correct_batch2')
    assert results['new_v4']['correct_batch2']==0
