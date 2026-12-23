"""CPU model respecting mixed columns, reverse blocks, FP32 shifts and FP16 PV."""
from pathlib import Path
import numpy as np,json,argparse

def tf32(x,mode):
    x=np.ascontiguousarray(x,np.float32);u=x.view(np.uint32).copy()
    if mode=='rn':u=u+np.uint32(0xfff)+((u>>13)&1)
    u=u&np.uint32(0xffffe000)
    return u.view(np.float32)

def model(q,k,v,mode):
    b,s,h,d=q.shape;out=np.empty(q.shape,np.float32);lse=np.empty((b,h,s),np.float32)
    c=np.float32(.125*np.log2(np.e)); ct=tf32(np.array([c]),mode)[0] if mode!='fp32' else c
    for hh in range(h):
        raw=q[:,:,hh,:].astype(np.float32)@k[:,:,hh,:].astype(np.float32).transpose(0,2,1)
        m=np.full((b,s),-np.inf,np.float32);l=np.zeros((b,s),np.float32);o=np.zeros((b,s,d),np.float32)
        for step,start in enumerate(range(s-128,-1,-128)):
            score=raw[:,:,start:start+128];mn=np.maximum(m,score.max(-1))
            alpha=np.exp2((m-mn)*c).astype(np.float32);o*=alpha[...,None];l*=alpha
            # FP32 FMA surrogate: multiply/add in FP64, round final once to FP32.
            offset=(mn*c).astype(np.float32)
            affine=(score.astype(np.float64)*float(c)-offset[...,None]).astype(np.float32)
            n=96 if step==0 else 32
            if mode!='fp32':
                affine[:,:,:n]=(tf32(score[:,:,:n],mode).astype(np.float64)*float(ct)-offset[...,None]).astype(np.float32)
            p=np.exp2(affine).astype(np.float32)
            l+=p.sum(-1,dtype=np.float32)
            o+=p.astype(np.float16).astype(np.float32)@v[:,start:start+128,hh,:].astype(np.float32)
            m=mn
        out[:,:,hh,:]=o/l[...,None]
        lse[:,hh,:]=(m*c+np.log2(l)).astype(np.float32)/np.float32(np.log2(np.e))
    return out.astype(np.float16).astype(np.float32),lse

def ref(q,k,v):
    b,s,h,d=q.shape;out=np.empty(q.shape,np.float64);lse=np.empty((b,h,s),np.float64)
    for hh in range(h):
        z=q[:,:,hh,:].astype(np.float64)@k[:,:,hh,:].astype(np.float64).transpose(0,2,1)*.125
        m=z.max(-1);e=np.exp(z-m[...,None]);l=e.sum(-1)
        out[:,:,hh,:]=e@v[:,:,hh,:].astype(np.float64)/l[...,None];lse[:,hh,:]=m+np.log(l)
    return out,lse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();base=Path(args.base)
    result={}
    for name in ['sweep/amp01.0_s0','sweep/amp02.0_s0','sweep/amp04.0_s0','replay_matrix/L1W0G0','replay_matrix/L2W0G2']:
        folder=base/name;q,k,v=[np.fromfile(folder/(n+'.bin'),'<f2').reshape(1,1024,4,64) for n in 'qkv'];O,L=ref(q,k,v)
        actual_o=np.fromfile(folder/'D_out.bin','<f4').reshape(O.shape);actual_l=np.fromfile(folder/'D_lse.bin','<f4').reshape(L.shape)
        row={'actual_D':[float(np.abs(actual_o-O).max()),float(np.abs(actual_l-L).max())]}
        for mode in ['fp32','rz','rn']:
            o,l=model(q,k,v,mode)
            row[mode]={'error_vs_ref':[float(np.abs(o-O).max()),float(np.abs(l-L).max())],
                       'difference_vs_D':[float(np.abs(o-actual_o).max()),float(np.abs(l-actual_l).max())],
                       'D_lse_error_correlation':float(np.corrcoef((l-L).ravel(),(actual_l-L).ravel())[0,1])}
        result[name]=row;print(name,row,flush=True)
    Path(args.out).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
