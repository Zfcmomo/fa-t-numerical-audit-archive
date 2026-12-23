from pathlib import Path
import tempfile,shutil,subprocess,sys,hashlib,json
ROOT=Path(__file__).parent
src=ROOT.parent/'04-证据-round1-六变体'
original=(src/'timing_summary.csv').read_bytes()
with tempfile.TemporaryDirectory() as temp:
    out=Path(temp)
    shutil.copy2(src/'analyze_timing.py',out/'analyze_timing.py')
    shutil.copytree(src/'timing',out/'timing')
    p=subprocess.run([sys.executable,str(out/'analyze_timing.py')],capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr)
    regenerated=(out/'timing_summary.csv').read_bytes()
    (ROOT/'legacy_recompute_stdout.txt').write_bytes(p.stdout)
    result={'current_sha256':hashlib.sha256(original).hexdigest(),'regenerated_sha256':hashlib.sha256(regenerated).hexdigest(),
            'current_bytes':len(original),'regenerated_bytes':len(regenerated),'byte_identical_to_current_regeneration':original==regenerated,
            'historical_pre_overwrite_bytes_available':False}
(ROOT/'legacy_summary_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
