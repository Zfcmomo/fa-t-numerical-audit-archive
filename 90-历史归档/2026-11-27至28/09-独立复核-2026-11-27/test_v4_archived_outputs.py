"""Exercise v4 against archived GPU outputs; no GPU execution is performed."""
from pathlib import Path
from unittest.mock import patch
import importlib.util,tempfile,sys,json,shutil,contextlib,io
ROOT=Path(__file__).parent
script=ROOT.parent/'03-工具'/'check_correct_v4.py'
spec=importlib.util.spec_from_file_location('gate_v4',script)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
results={}
for folder,manifest in [('results','manifest-counterexample.json'),('results_exact','manifest-counterexample-exact.json'),('results_exact_redux','manifest-counterexample-exact-redux.json')]:
    man=json.loads((ROOT/'remote_invariant'/manifest).read_text(encoding='utf8'))
    for key,item in man['inputs'].items():
        item['path']=str(ROOT.parent/'08-实验执行'/'inputs'/Path(item['path']).name)
    for item in man['required_variants']:item['exe']=sys.executable
    with tempfile.TemporaryDirectory() as temp:
        target=Path(temp);man['out_dir']=str(target/'out')
        mf=target/'manifest.json';mf.write_text(json.dumps(man),encoding='utf8')
        def fake_run(cmd,**kwargs):
            for dst in cmd[-2:]:
                source=ROOT/'remote_invariant'/folder/Path(dst).name
                shutil.copy2(source,dst)
            return type('Result',(),{'returncode':0,'stdout':'archived replay, not GPU execution','stderr':''})()
        with patch.object(sys,'argv',['v4','--manifest',str(mf)]),patch.object(mod.subprocess,'run',fake_run),contextlib.redirect_stdout(io.StringIO()):
            code=mod.main()
        summary=json.loads((target/'out'/'correctness_v4_summary.json').read_text(encoding='utf8'))
        results[folder]={'exit_code':code,'checked':summary['checked'],'passed':summary['passed'],'failures':summary['failures']}
assert results['results']['exit_code']==1
assert results['results_exact']['exit_code']==0
assert results['results_exact_redux']['exit_code']==0
(ROOT/'v4_archived_output_checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(results,ensure_ascii=True,indent=2))
