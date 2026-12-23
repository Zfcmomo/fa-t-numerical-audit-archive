// Standalone SM80 probe: same raw register path as FA-T, no shared-source edits.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdint>

__device__ float cvt(float x,int mode){
  uint32_t u=__float_as_uint(x);
  if(mode==1) u=(u+0xfffu+((u>>13)&1u))&0xffffe000u;
  else if(mode==2) u=u&0xffffe000u;
  else return x;
  return __uint_as_float(u);
}
__global__ void probe(const float* x,const float* scales,const float* offsets,float* out,int n){
  int i=blockIdx.x,mode=blockIdx.y,lane=threadIdx.x;
  if(i>=n)return;
  float a=cvt(x[i],mode),scale=cvt(scales[i],mode);
  float b0=lane%9==0?scale:0.f;
  float b1=(lane>=4&&(lane-4)%9==0)?scale:0.f;
  uint32_t ab=__float_as_uint(a),bb0=__float_as_uint(b0),bb1=__float_as_uint(b1);
  float d0,d1,d2,d3,c=offsets[i];
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               :"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3)
               :"r"(ab),"r"(ab),"r"(ab),"r"(ab),"r"(bb0),"r"(bb1),"f"(c),"f"(c),"f"(c),"f"(c));
  int j=((mode*n+i)*32+lane)*4;
  out[j]=d0;out[j+1]=d1;out[j+2]=d2;out[j+3]=d3;
}
int main(int argc,char**argv){
  if(argc!=2)return 2;
  constexpr int N=12;
  float x[N]={1.0008f,1.0008f,-1.0008f,1.0008f,1024.f,16.f,144.f,400.f,0.125f,123.456f,-123.456f,1.0008f};
  float s[N];float c[N];
  for(int i=0;i<N;i++){s[i]=0.125f*1.4426950408889634f;c[i]=-x[i]*s[i];}
  s[0]=s[1]=s[2]=1.f;c[0]=c[2]=0.f;c[1]=-1.f;
  s[11]=1.0008f;c[11]=0.f;
  float *dx,*ds,*dc,*dy;
  cudaMalloc(&dx,sizeof(x));cudaMalloc(&ds,sizeof(s));cudaMalloc(&dc,sizeof(c));cudaMalloc(&dy,3*N*32*4*sizeof(float));
  cudaMemcpy(dx,x,sizeof(x),cudaMemcpyHostToDevice);cudaMemcpy(ds,s,sizeof(s),cudaMemcpyHostToDevice);cudaMemcpy(dc,c,sizeof(c),cudaMemcpyHostToDevice);
  probe<<<dim3(N,3),32>>>(dx,ds,dc,dy,N);
  auto e=cudaDeviceSynchronize();if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));return 3;}
  float y[3*N*32*4];cudaMemcpy(y,dy,sizeof(y),cudaMemcpyDeviceToHost);
  FILE*f=fopen(argv[1],"w");if(!f)return 4;
  fprintf(f,"case,x,scale,offset,raw,rn,rz,lane_slot_spread\n");
  for(int i=0;i<N;i++){
    float spread=0;
    for(int mode=0;mode<3;mode++)for(int j=0;j<128;j++)spread=fmaxf(spread,fabsf(y[(mode*N+i)*128+j]-y[(mode*N+i)*128]));
    fprintf(f,"%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",i,x[i],s[i],c[i],y[i*128],y[(N+i)*128],y[(2*N+i)*128],spread);
  }
  fclose(f);cudaFree(dx);cudaFree(ds);cudaFree(dc);cudaFree(dy);return 0;
}
