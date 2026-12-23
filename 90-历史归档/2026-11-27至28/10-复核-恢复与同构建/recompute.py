from pathlib import Path
from collections import defaultdict
import csv,re,json,math,statistics,random
ROOT=Path(__file__).parent
def geo(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
report={}
for name,tags in [('results_prime',['A','A2','Ap','B','Bp']),('results_omega',['A','A2','Ap','B','Bp','C','D'])]:
    folder=ROOT/'remote'/name
    saved=json.loads((folder/'analysis.json').read_text())
    acc=defaultdict(list);slots=defaultdict(dict)
    files=list(folder.glob('run_r*.csv'))
    assert len(files)==7*2*len(tags)
    for p in files:
        m=re.fullmatch(r'run_r(\d+)_(\d+)_(\w+)\.csv',p.name);r,k,t=int(m[1]),int(m[2]),m[3]
        slots[r][k]=t
        rows=list(csv.DictReader(p.open()))
        assert len(rows)==8
        for row in rows:acc[(r,t,int(row['seqlen']))].append(float(row['time_ms']))
    assert all(len(v)==2 for v in acc.values())
    means={k:statistics.mean(v) for k,v in acc.items()}
    shapes=sorted({k[2] for k in means})
    maximum=max(abs(v-saved['per_round'][t][str(r)][str(s)]) for (r,t,s),v in means.items())
    comparisons=[('Ap','A'),('Bp','B'),('B','A'),('Bp','Ap'),('A2','A')]
    if 'D' in tags:comparisons += [('D','C'),('C','A'),('D','B'),('D','A')]
    data={}
    for n,d in comparisons:
        rs=[geo(means[(r,d,s)]/means[(r,n,s)] for s in shapes) for r in range(1,8)]
        rng=random.Random(44);boots=sorted(geo(rng.choices(rs,k=7)) for _ in range(20000))
        data[n+'/'+d]={'pct':100*(geo(rs)-1),'round_minmax':[100*(min(rs)-1),100*(max(rs)-1)],
                      'ci_exploratory':[100*(boots[500]-1),100*(boots[19499]-1)],
                      'per_shape':{s:100*(geo(means[(r,d,s)]/means[(r,n,s)] for r in range(1,8))-1) for s in shapes}}
    info={'files':len(files),'archived_delta':maximum,'palindrome':all(list(v.values())==list(v.values())[::-1] for v in [dict(sorted(x.items())) for x in slots.values()]),'comparisons':data}
    if 'D' in tags:
        dc=1+data['D/C']['pct']/100;ba=1+data['B/A']['pct']/100
        info.update(interaction=dc/ba,excess_speedup_retained=(dc-1)/(ba-1))
    report[name]=info
    print(name,len(files),'archived_delta',maximum,'palindrome',info['palindrome'])
    for k,v in data.items():print(k,round(v['pct'],5),[round(x,5) for x in v['ci_exploratory']])
    print('saved CI',saved['bootstrap_over_rounds_pct'])
(ROOT/'recomputed.json').write_text(json.dumps(report,indent=2),encoding='utf8')
