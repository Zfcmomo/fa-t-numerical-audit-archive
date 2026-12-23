"""CPU-only audit, run beside remote archived artifacts without changing them."""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(q,k,v,scale):
    b,s,h,d=q.shape;out=np.empty(q.shape,np.float64);lse=np.empty((b,h,s),np.float64)
    stats=[]
    for hh in range(h):
        raw=q[:,:,hh,:].astype(np.float64)@k[:,:,hh,:].astype(np.float64).transpose(0,2,1)
        z=raw*scale;m=z.max(-1);e=np.exp(z-m[...,None]);l=e.sum(-1)
        out[:,:,hh,:]=(e@v[:,:,hh,:].astype(np.float64))/l[...,None];lse[:,hh,:]=m+np.log(l)
        rspan=z.max(-1)-z.min(-1)
        stats.append({'max_abs':float(np.abs(z).max()),'span_max':float(rspan.max()),'span_median':float(np.median(rspan))})
    return out,lse,stats

def inspect(folder,shape,scale):
    q,k,v=[np.fromfile(folder/(name+'.bin'),'<f2').reshape(shape) for name in 'qkv']
    O,L,stats=ref(q,k,v,scale)
    result={'stats':stats,'span_max':max(x['span_max'] for x in stats),'max_abs':max(x['max_abs'] for x in stats),'oracle_half_max':float(np.max(np.abs(O.astype(np.float16).astype(np.float64)-O))), 'variants':{}}
    outs={};lses={}
    for tag in 'ABCD':
        op=folder/(tag+'_out.bin');lp=folder/(tag+'_lse.bin')
        if not op.exists():continue
        o=np.fromfile(op,'<f4').reshape(shape);l=np.fromfile(lp,'<f4').reshape(L.shape)
        err=np.abs(o-O);le=np.abs(l-L)
        outs[tag]=o;lses[tag]=l
        result['variants'][tag]={'O':float(err.max()),'LSE':float(le.max()),'relative_L2':float(np.linalg.norm(err)/np.linalg.norm(O)),
                                'bad_rows':int((err.max(-1)>.02).sum()),'lse_inf':int(np.isinf(l).sum()),
                                'oracle_excess_l2':float(np.linalg.norm(o-O.astype(np.float16).astype(np.float64))),
                                'pass':bool(np.isfinite(o).all() and np.isfinite(l).all() and err.max()<=.01 and np.linalg.norm(err)/np.linalg.norm(O)<=.01 and le.max()<=.01)}
    result['raw_equal']={a+b:{'O':np.array_equal(outs[a],outs[b]),'LSE':np.array_equal(lses[a],lses[b]),'O_diff_elements':int(np.count_nonzero(outs[a]!=outs[b]))} for a,b in [('A','C'),('B','D'),('A','B')]}
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();base=Path(a.base)
    matrix=json.loads((base/'replay_matrix/matrix.json').read_text());rows=[]
    for row in matrix['rows']:
        name=f"L{row['layer']}W{row['window']}G{row['group']}";r=inspect(base/'replay_matrix'/name,(1,1024,4,64),.125)
        r.update(name=name,old_span=row['span_max'],old_max=row['max_abs_logit']);rows.append(r)
        print(name,'span',r['span_max'],'old',r['old_span'],'C,D',r['variants']['C']['O'],r['variants']['D']['O'],flush=True)
    out={'replay':rows,'validation':{},'sweep':{}}
    report=json.loads((base/'validation/report.json').read_text())
    for name,e in report['cases'].items():
        folder=base/'validation'/name
        if not (folder/'q.bin').exists():continue
        out['validation'][name]=inspect(folder,(e['b'],e['s'],e['h'],e['d']),e['scale'])
    sweep=json.loads((base/'sweep/sweep.json').read_text())
    for row in sweep['rows']:
        name=f"amp{row['amp']:04.1f}_s{row['seed']}";out['sweep'][name]=inspect(base/'sweep'/name,(1,1024,4,64),.125)
    err=np.array([r['variants']['D']['LSE'] for r in rows]);sp=np.array([r['span_max'] for r in rows]);mx=np.array([r['max_abs'] for r in rows])
    out['summary']={'pass':{t:sum(r['variants'][t]['pass'] for r in rows) for t in 'ABCD'},'corr_span_lse':float(np.corrcoef(sp,err)[0,1]),'corr_max_lse':float(np.corrcoef(mx,err)[0,1]),'raw_equal_BD_O':sum(r['raw_equal']['BD']['O'] for r in rows),'raw_equal_BD_LSE':sum(r['raw_equal']['BD']['LSE'] for r in rows)}
    Path(a.out).write_text(json.dumps(out,indent=2),encoding='utf8');print(out['summary'],flush=True)

if __name__=='__main__':main()
