"""Small independent analytic checks, stdlib only; no GPU/no model fitting."""
from pathlib import Path
import json,math,struct
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def rz(x):
 u=struct.unpack('<I',struct.pack('<f',x))[0]&0xffffe000
 return struct.unpack('<f',struct.pack('<I',u))[0]
def lse(z):
 m=max(z);return m+math.log(sum(math.exp(x-m) for x in z))
a=.125;c=f32(a*math.log2(math.e));ct=rz(c);aprime=ct*math.log(2)
out={'a':a,'c':c,'ct':ct,'aprime':aprime,'delta_a':aprime-a,
 'quantization_probe':[],'negative_scores':[],'constant_row_offset':[]}
for D in [1.,10.,100.,500.]:
 s=[1000.-D,1000.];sq=list(map(rz,s))
 err=lse([a*x for x in sq])-lse([a*x for x in s])
 out['quantization_probe'].append({'gap':D,'scores':s,'quantized':sq,'max_quantization_error':max(abs(x-y) for x,y in zip(s,sq)),
 'pure_quantization_lse_error':err})
for q in [999.9,1000.,1000.1,1000.24,1000.26]:
 out['constant_row_offset'].append({'q':q,'f32':f32(q),'rz':rz(q),'pure_quantization_lse_error':a*(rz(q)-f32(q))})
for q in [-.9,-1.,-1.001]:out['negative_scores'].append({'s':f32(q),'rz':rz(q)})
out['scope']='Analytic quantities only; no claim about full kernel dynamic performance.'
theta=aprime/a
out['ideal_exact_score_scale_bound']={
 'theta':theta,'N':1024,'upper_bound_nats':(1-theta)*math.log(1024),
 'assumptions':'a>aprime>0, exact scores and sums, global row maximum, original-a LSE restoration; excludes quantization/FP32 and online-state effects'}
Path(__file__).with_name('analytic_diagnostics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
