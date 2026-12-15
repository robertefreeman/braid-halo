#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace ace_direct {
// Only for gfx1151, [time,2048,128] half inputs and [2,7,7,128] half weights.
// Each wave owns eight neighbouring bins. A lane covers four consecutive
// channels and shares each tap between eight windows and each input between
// both filter outputs. Padding is zero; no temporary column matrix is written.
using Vec4 = _Float16 __attribute__((ext_vector_type(4)));
static_assert(sizeof(Vec4)==8, "four half values");
__device__ __forceinline__ Vec4 fetch(const __half* ptr) {
    Vec4 v;
    __builtin_memcpy(&v,ptr,sizeof(v));
    return v;
}
__global__ __launch_bounds__(128) void direct7(const __half* __restrict__ x,
        const __half* __restrict__ w, const float* __restrict__ bias,
        __half* __restrict__ y, int T) {
    constexpr int F=2048, C=128, K=49*C, B=8;
    const int t=blockIdx.y, lane=threadIdx.x%32;
    const int f0=(blockIdx.x*4+threadIdx.x/32)*B;
    const int c=lane*4;
    float a[B]={}, b[B]={};
    #pragma unroll 1
    for(int kt=0;kt<7;kt++) {
        const int ti=t+kt-3;
        if(static_cast<unsigned>(ti)>=static_cast<unsigned>(T)) continue;
        Vec4 src[B+6];
        #pragma unroll
        for(int j=0;j<B+6;j++) {
            const int f=f0+j-3;
            src[j]=static_cast<unsigned>(f)<F ? fetch(x+(ti*F+f)*C+c) : Vec4{};
        }
        #pragma unroll
        for(int k=0;k<7;k++) {
            const int base=(kt*7+k)*C+c;
            const Vec4 wa=fetch(w+base), wb=fetch(w+K+base);
            #pragma unroll
            for(int j=0;j<B;j++) {
                #pragma unroll
                for(int q=0;q<4;q++) {
                    float v=static_cast<float>(src[j+k][q]);
                    a[j]=fmaf(v,static_cast<float>(wa[q]),a[j]);
                    b[j]=fmaf(v,static_cast<float>(wb[q]),b[j]);
                }
            }
        }
    }
    #pragma unroll
    for(int j=0;j<B;j++) {
        #pragma unroll
        for(int s=16;s;s>>=1) {
            a[j]+=__shfl_down(a[j],s,32);
            b[j]+=__shfl_down(b[j],s,32);
        }
        // Match stock's intermediate FP16 rounding before FP32 bias.
        if(lane==0) {
            int i=((t*F+f0+j)*2);
            y[i]=__float2half(__half2float(__float2half(a[j]))+bias[0]);
            y[i+1]=__float2half(__half2float(__float2half(b[j]))+bias[1]);
        }
    }
}
inline void launch(const __half* x,const __half* w,const float* bias,__half* y,
                   int T,hipStream_t stream) {
    direct7<<<dim3(64,T),128,0,stream>>>(x,w,bias,y,T);
}
} // namespace ace_direct
