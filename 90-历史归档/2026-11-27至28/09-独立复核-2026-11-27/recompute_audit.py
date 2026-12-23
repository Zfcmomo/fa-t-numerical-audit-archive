"""Offline audit of downloaded original measurements; never rewrites evidence."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, re, json, math, hashlib, random, statistics
import numpy as np

ROOT=Path(__file__).parent
SHAPES=[128,256,512,1024,2048,4096,8192,16384]
def geo(xs): return math.exp(statistics.mean(math.log(x) for x in xs))
def pct(g): return 100*(g-1)
def analyze(name,tags):
    folder=ROOT/'remote_fourcell'/name
    acc=defaultdict(list); positions=defaultdict(list); nfiles=0
    for p in sorted(folder.glob('run_r*.csv')):
        m=re.fullmatch(r'run_r(\d+)_(\d+)_(\w+)\.csv',p.name)
        assert m,p
        r,k,t=int(m[1]),int(m[2]),m[3]
        assert t in tags
        positions[(r,t)].append(k)
        rows=list(csv.DictReader(p.open()))
        assert sorted(int(row['seqlen']) for row in rows)==SHAPES,p
        for row in rows:
            s=int(row['seqlen']); v=float(row['time_ms'])
            assert math.isfinite(v) and v>0
            assert int(row['headdim'])==64 and int(row['is_causal'])==0
            acc[(r,t,s)].append(v)
        nfiles+=1
    assert nfiles==7*2*len(tags)
    assert all(len(v)==2 for v in acc.values())
    means={k:statistics.mean(v) for k,v in acc.items()}
    pairs=[('B','A'),('C','A'),('D','B'),('D','A'),('D','C'),('A2','A')]
    if 'C2' in tags: pairs += [('C2','C'),('D2','D')]
    metrics={}
    for num,den in pairs:
        arr=[[means[(r,den,s)]/means[(r,num,s)] for s in SHAPES] for r in range(1,8)]
        round_geo=[geo(row) for row in arr]
        rng=random.Random(7031)
        bootstrap=sorted(geo(rng.choices(round_geo,k=7)) for _ in range(20000))
        g=geo(round_geo)
        metrics[f'{num}/{den}']={'speedup':g,'speedup_pct':pct(g),
          'time_reduction_pct':100*(1-1/g),
          'round_pooled_pct':[pct(v) for v in round_geo],
          'exploratory_round_bootstrap_95_pct':[pct(bootstrap[500]),pct(bootstrap[19499])],
          'per_shape_speedup_pct':{str(s):pct(geo(arr[r][j] for r in range(7))) for j,s in enumerate(SHAPES)}}
    effects=[]
    for r in range(1,8):
        row=[]
        for s in SHAPES:
            ba=means[(r,'A',s)]/means[(r,'B',s)]
            dc=means[(r,'C',s)]/means[(r,'D',s)]
            row.append(dc/ba)
        effects.append(geo(row))
    sham=[means[(r,'A',s)]/means[(r,'A2',s)] for r in range(1,8) for s in SHAPES]
    result={'files':nfiles,'metrics':metrics,'interaction_ratio':geo(effects),
      'sham_per_cell_minmax_pct':[pct(min(sham)),pct(max(sham))],
      'position_means':{str(r):{t:statistics.mean(positions[(r,t)]) for t in tags} for r in range(1,8)}}
    oldfile=folder/('fourcell_timing.json' if name=='results_full' else 'analysis.json')
    old=json.loads(oldfile.read_text())
    result['max_per_round_difference_from_archived']=max(abs(v-old['per_round'][t][str(r)][str(s)]) for (r,t,s),v in means.items())
    return result

out={'timing':{'results_full':analyze('results_full',['A','A2','B','C','D']),
               'results_redux':analyze('results_redux',['A','A2','B','C','C2','D','D2'])},'outputs':{}}
expect=np.fromfile(ROOT.parent/'08-实验执行'/'inputs'/'qkv_v_h64_s1024_b1_hd4.bin',dtype='<f2').reshape(1,1024,4,64)
assert np.all(expect==1)
for folder in ['results','results_exact','results_exact_redux']:
    for p in sorted((ROOT/'remote_invariant'/folder).glob('*_out.bin')):
        x=np.fromfile(p,dtype='<f4').reshape(1,1024,4,64)
        lp=p.with_name(p.name.replace('_out.bin','_lse.bin'))
        lse=np.fromfile(lp,dtype='<f4').reshape(1,4,1024)
        heads={}
        for h in range(4):
            err=np.max(np.abs(x[0,:,h,:]-1),axis=-1)
            bad=np.where(err>1e-3)[0]
            heads[str(h)]={'bad_rows':len(bad),'max_error':float(err.max()),'bad_pattern_mod16':bool(np.array_equal(bad,np.array([r for r in range(1024) if r%16]))),
              'nan':int(np.isnan(lse[0,h]).sum()),'posinf':int(np.isposinf(lse[0,h]).sum()),'neginf':int(np.isneginf(lse[0,h]).sum()),
              'lse_row0':float(lse[0,h,0]),'lse_row1':float(lse[0,h,1])}
        out['outputs'][folder+'/'+p.name]=heads

# Evidence hashes give immutable identities for the downloaded files.
files=[]
for folder in ['remote_fourcell','remote_invariant','remote_headers']:
    for p in sorted((ROOT/folder).rglob('*')):
        if p.is_file(): files.append({'path':p.relative_to(ROOT).as_posix(),'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(ROOT/'downloaded_sha256.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'recomputed_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
for name,info in out['timing'].items():
    print(name,'files',info['files'],'archived_delta',info['max_per_round_difference_from_archived'])
    for k,v in info['metrics'].items(): print(k,round(v['speedup_pct'],4),[round(z,4) for z in v['exploratory_round_bootstrap_95_pct']])
    print('interaction',info['interaction_ratio'],'sham minmax',info['sham_per_cell_minmax_pct'])
