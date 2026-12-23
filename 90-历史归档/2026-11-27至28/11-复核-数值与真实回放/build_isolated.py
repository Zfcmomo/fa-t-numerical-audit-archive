"""Create isolated exact/mixed validation variants. Never modifies shared csrc."""
from pathlib import Path
import shutil,subprocess,re,json,hashlib,shlex
BASE=Path('/data/home/xuzz/flashattention-t-artifact/1-figure8-main-results/flashattention-t/ampere')
INV=BASE/'cxx-tests/fwd_invariant'
ROOT=BASE/'cxx-tests/fwd_validation_audit_v2'
ROOT.mkdir(exist_ok=True)
src=ROOT/'src'
if not src.exists():shutil.copytree(BASE/'csrc/flash_attn/src',src)
arch=INV/'patched-src-2026-11-27'
shutil.copy2(arch/'softmax_mma.h.bak-quad-redux',src/'softmax_mma.h')
shutil.copy2(arch/'softmax_mma_acc_s_rescale.h.patched',src/'softmax_mma_acc_s_rescale.h')
s=(src/'softmax_mma_acc_s_rescale.h').read_text()
anchor='  FOR_START(mma_m_idx, MMA_M)\n    float ms[2];'
assert s.count(anchor)==1
# Convert only actual MMA A/B inputs. offset C stays FP32. This is an experimental
# rounding treatment; the baseline bypasses it under AUDIT_ROUND_TF32=0.
replacement='''  auto audit_scale = cute::make_tensor<float>(cute::Shape<cute::_2>{});
  audit_scale(0) = scale_frag_B(0); audit_scale(1) = scale_frag_B(1);
#if AUDIT_ROUND_TF32
  for (int j=0;j<2;++j) {
    unsigned u=__float_as_uint(audit_scale(j));
    audit_scale(j)=__uint_as_float((u+0xfffu+((u>>13)&1u))&0xffffe000u);
  }
  for (int mi=0;mi<MMA_M;++mi) for (int ni=0;ni<MMA_N;++ni) {
    bool use_mma = simt_first ? ni >= MMA_N-tensor_ratio : ni < tensor_ratio;
    if (use_mma) for (int j=0;j<4;++j) {
      unsigned u=__float_as_uint(acc_s_tensor(j,mi,ni));
      acc_s_tensor(j,mi,ni)=__uint_as_float((u+0xfffu+((u>>13)&1u))&0xffffe000u);
    }
  }
#endif
  FOR_START(mma_m_idx, MMA_M)
    float ms[2];'''
s=s.replace(anchor,replacement)
head,tail=s.split('template <AccSScaleExp2Mode mode>',1)
head=head.replace('          scale_frag_B,\n','          audit_scale,\n')
assert head.count('          audit_scale,\n')==2
(src/'softmax_mma_acc_s_rescale.h').write_text(head+'template <AccSScaleExp2Mode mode>'+tail)

core=(INV/'core_inv.cuh').read_text()
old='auto res = custom_mha_fwd_noncausal<cute::half_t, HeadDim, cta_m, cta_n, NWarps>('
new='''
#if !FLASH_EXACT_ROW_MAX
#error "isolated validation requires exact row max"
#endif
#if AUDIT_CAUSAL
  auto res = custom_mha_fwd_causal<cute::half_t, HeadDim, cta_m, cta_n, NWarps>(
#else
  auto res = custom_mha_fwd_noncausal<cute::half_t, HeadDim, cta_m, cta_n, NWarps>(
#endif'''
assert old in core;core=core.replace(old,new)
(ROOT/'core_inv.cuh').write_text(core)
flags=(INV/'build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/flags.make').read_text()
defs=re.search(r'CUDA_DEFINES = (.*)',flags)[1].split()
includes=re.search(r'CUDA_INCLUDES = (.*)',flags)[1].split()
includes=[x for x in includes if str(BASE/'csrc/flash_attn/src') not in x and str(INV) not in x]
cflags=re.search(r'CUDA_FLAGS = (.*)',flags)[1].split()
variants={
 'Ccausal':('hdim64-noncausal-r0-r0-exact.cu',1,0),
 'Dcausal':('hdim64-noncausal-r12-r4-exact.cu',1,0),
 'Drn':('hdim64-noncausal-r12-r4-exact.cu',0,1),
 'Dcausalrn':('hdim64-noncausal-r12-r4-exact.cu',1,1),
}
link=shlex.split((INV/'build/CMakeFiles/bench-inv-h64-r12-r4-exact.dir/link.txt').read_text())
manifest={}
for tag,(original,causal,rn) in variants.items():
    source=(INV/original).read_text()
    source=f'#define AUDIT_CAUSAL {causal}\n#define AUDIT_ROUND_TF32 {rn}\n'+source
    source_path=ROOT/(tag+'.cu');source_path.write_text(source)
    obj=ROOT/(tag+'.o');exe=ROOT/tag
    cmd=['/usr/local/cuda-12.4/bin/nvcc',*defs,*cflags,'-I'+str(src),'-I'+str(ROOT),*includes,'-c',str(source_path),'-o',str(obj)]
    print('BUILD',tag,flush=True)
    if not obj.exists():
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (ROOT/(tag+'.compile.log')).write_bytes(p.stdout)
        p.check_returncode()
    lcmd=[];i=0
    while i<len(link):
        arg=link[i]
        if arg.endswith('.o'): 
            if 'hdim64' in arg:lcmd.append(str(obj))
            else:lcmd.append(str(INV/'build'/arg))
        elif arg=='-o':lcmd.extend(['-o',str(exe)]);i+=1
        else:lcmd.append(arg)
        i+=1
    p=subprocess.run(lcmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (ROOT/(tag+'.link.log')).write_bytes(p.stdout)
    p.check_returncode()
    manifest[tag]={'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'causal':causal,'round_nearest':rn,'compile':cmd,'link':lcmd}
    (ROOT/'build_manifest.json').write_text(json.dumps(manifest,indent=2))
print('DONE',flush=True)
