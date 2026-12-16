// LivePortrait-specific HIP kernels (im2col, WMMA 7x7x7 Conv3D, direct 7x7 Conv2D,
// 3D trilinear grid_sample, SPADE InstanceNorm, stitch MLP).
#pragma once

#include "ditto_common.h"

namespace dittoc {

union U2H4 {
    uint2 u;
    __half h[4];
};

union U4H8 {
    uint4 u;
    __half h[8];
};

static __global__ void bias_act_f16_kernel(__half* __restrict__ data, const float* __restrict__ bias,
                                           int C, int spatial, int act_mode, float slope) {
    const int c = static_cast<int>(blockIdx.y);
    if (c >= C) return;
    __half* row = data + static_cast<size_t>(c) * spatial;
    const float b = bias ? bias[c] : 0.0f;

    if ((spatial & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
        const int n4 = spatial >> 2;
        uint2* row4 = reinterpret_cast<uint2*>(row);
        for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n4;
             i += static_cast<int>(gridDim.x) * blockDim.x) {
            U2H4 v4;
            v4.u = row4[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = __half2float(v4.h[j]) + b;
                if (act_mode == 1) {
                    v = v > 0.0f ? v : 0.0f;
                } else if (act_mode == 2) {
                    v = v > 0.0f ? v : v * slope;
                }
                v4.h[j] = __float2half(v);
            }
            row4[i] = v4.u;
        }
        return;
    }

    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < spatial;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        float v = __half2float(row[i]) + b;
        if (act_mode == 1) {
            v = v > 0.0f ? v : 0.0f;
        } else if (act_mode == 2) {
            v = v > 0.0f ? v : v * slope;
        }
        row[i] = __float2half(v);
    }
}

static __global__ void bias_bn_act_f16_kernel(__half* __restrict__ data,
                                              const float* __restrict__ bias,
                                              const float* __restrict__ scale,
                                              const float* __restrict__ shift,
                                              int C, int spatial, int act_mode, float slope) {
    const int c = static_cast<int>(blockIdx.y);
    if (c >= C) return;
    __half* row = data + static_cast<size_t>(c) * spatial;
    const float b = bias ? bias[c] : 0.0f;
    const float sc = scale[c];
    const float sh = shift[c];

    if ((spatial & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
        const int n4 = spatial >> 2;
        uint2* row4 = reinterpret_cast<uint2*>(row);
        for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n4;
             i += static_cast<int>(gridDim.x) * blockDim.x) {
            U2H4 v4;
            v4.u = row4[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = (__half2float(v4.h[j]) + b) * sc + sh;
                if (act_mode == 1) {
                    v = v > 0.0f ? v : 0.0f;
                } else if (act_mode == 2) {
                    v = v > 0.0f ? v : v * slope;
                }
                v4.h[j] = __float2half(v);
            }
            row4[i] = v4.u;
        }
        return;
    }

    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < spatial;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        float v = (__half2float(row[i]) + b) * sc + sh;
        if (act_mode == 1) {
            v = v > 0.0f ? v : 0.0f;
        } else if (act_mode == 2) {
            v = v > 0.0f ? v : v * slope;
        }
        row[i] = __float2half(v);
    }
}

[[maybe_unused]] static __global__ void bias_add_f16_kernel(__half* __restrict__ out,
                                                            const float* __restrict__ bias,
                                                            const __half* __restrict__ sc,
                                                            int C, int spatial) {
    const int c = static_cast<int>(blockIdx.y);
    if (c >= C) return;
    __half* out_row = out + static_cast<size_t>(c) * spatial;
    const __half* sc_row = sc + static_cast<size_t>(c) * spatial;
    const float b = bias ? bias[c] : 0.0f;

    if ((spatial & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(out_row) | reinterpret_cast<uintptr_t>(sc_row)) & 7) == 0) {
        const int n4 = spatial >> 2;
        uint2* out4 = reinterpret_cast<uint2*>(out_row);
        const uint2* sc4 = reinterpret_cast<const uint2*>(sc_row);
        for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n4;
             i += static_cast<int>(gridDim.x) * blockDim.x) {
            U2H4 ov, sv;
            ov.u = out4[i];
            sv.u = sc4[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ov.h[j] = __float2half(__half2float(ov.h[j]) + b + __half2float(sv.h[j]));
            }
            out4[i] = ov.u;
        }
        return;
    }

    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < spatial;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        out_row[i] = __float2half(__half2float(out_row[i]) + b + __half2float(sc_row[i]));
    }
}

static __global__ void im2col_2d_tile_fast_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ col,
    int src_H, int src_W, int out_W, int outW_shift,
    int kH, int kW, int padH, int padW, int stride, int upsample_shift,
    int n_start, int n_tile, int B = 1, int out_HW_shift = -1, int out_HW = 0) {
    const uint32_t k = blockIdx.y;
    const uint32_t kHW = static_cast<uint32_t>(kH * kW);
    const uint32_t ic = k / kHW;
    const uint32_t rem = k - ic * kHW;
    const uint32_t kh = rem / static_cast<uint32_t>(kW);
    const uint32_t kw = rem - kh * static_cast<uint32_t>(kW);

    const int lim_H = src_H << upsample_shift;
    const int lim_W = src_W << upsample_shift;
    const size_t src_HW = static_cast<size_t>(src_H) * src_W;

    if (stride == 1 && outW_shift >= 2 && (n_start & 3) == 0 && (n_tile & 3) == 0) {
        const uint32_t n_local4 = blockIdx.x * 256u + threadIdx.x;
        const uint32_t n_local = n_local4 << 2;
        if (n_local >= static_cast<uint32_t>(n_tile)) return;

        const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
        int b = 0;
        uint32_t n_hw = n;
        if (B > 1) {
            b = (out_HW_shift >= 0) ? static_cast<int>(n >> out_HW_shift)
                                    : static_cast<int>(n / static_cast<uint32_t>(out_HW));
            n_hw = (out_HW_shift >= 0) ? (n & ((1u << out_HW_shift) - 1u))
                                       : (n - static_cast<uint32_t>(b) * static_cast<uint32_t>(out_HW));
        }
        const __half* src_ic = src + (static_cast<size_t>(ic) * B + b) * src_HW;
        const uint32_t oh = n_hw >> outW_shift;
        const uint32_t ow0 = n_hw & ((1u << outW_shift) - 1u);

        const int ih_up = static_cast<int>(oh) - padH + static_cast<int>(kh);
        U2H4 res;
        if (ih_up < 0 || ih_up >= lim_H) {
            res.u = make_uint2(0u, 0u);
        } else {
            const int ih = ih_up >> upsample_shift;
            const __half* src_row = src_ic + ih * src_W;
            const __half z = __float2half(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int iw_up = static_cast<int>(ow0 + j) - padW + static_cast<int>(kw);
                res.h[j] = (iw_up >= 0 && iw_up < lim_W) ? src_row[iw_up >> upsample_shift] : z;
            }
        }
        *reinterpret_cast<uint2*>(col + static_cast<size_t>(k) * n_tile + n_local) = res.u;
        return;
    }

    const uint32_t n_local = blockIdx.x * 256u + threadIdx.x;
    if (n_local >= static_cast<uint32_t>(n_tile)) return;

    const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
    int b = 0;
    uint32_t n_hw = n;
    if (B > 1) {
        b = (out_HW_shift >= 0) ? static_cast<int>(n >> out_HW_shift)
                                : static_cast<int>(n / static_cast<uint32_t>(out_HW));
        n_hw = (out_HW_shift >= 0) ? (n & ((1u << out_HW_shift) - 1u))
                                   : (n - static_cast<uint32_t>(b) * static_cast<uint32_t>(out_HW));
    }
    const __half* src_ic = src + (static_cast<size_t>(ic) * B + b) * src_HW;
    const uint32_t oh = (outW_shift >= 0) ? (n_hw >> outW_shift) : (n_hw / static_cast<uint32_t>(out_W));
    const uint32_t ow = (outW_shift >= 0) ? (n_hw & ((1u << outW_shift) - 1u)) : (n_hw - oh * static_cast<uint32_t>(out_W));

    const int ih_up = static_cast<int>(oh) * stride - padH + static_cast<int>(kh);
    const int iw_up = static_cast<int>(ow) * stride - padW + static_cast<int>(kw);

    __half val = __float2half(0.0f);
    if (ih_up >= 0 && ih_up < lim_H && iw_up >= 0 && iw_up < lim_W) {
        const int ih = ih_up >> upsample_shift;
        const int iw = iw_up >> upsample_shift;
        val = src_ic[ih * src_W + iw];
    }
    col[static_cast<size_t>(k) * n_tile + n_local] = val;
}

// Lossless 3x3 im2col for seg_64 [256, 64, 64] -> 192x192 (the 3x3 unique positions per 4x4 block at 256x256).
[[maybe_unused]] static __global__ void im2col_2d_64to192_tile_f16_kernel(
    const __half* __restrict__ src_64, __half* __restrict__ col,
    int n_start, int n_tile) {
    const uint32_t k = blockIdx.y;
    const uint32_t ic = k / 9u;
    const uint32_t rem = k - ic * 9u;
    const int kh = static_cast<int>(rem / 3u);
    const int kw = static_cast<int>(rem - kh * 3u);
    const __half* src_ic = src_64 + static_cast<size_t>(ic) * 4096;
    const __half z = __float2half(0.0f);

    if ((n_start & 3) == 0 && (n_tile & 3) == 0) {
        const uint32_t n_local = (blockIdx.x * 256u + threadIdx.x) << 2;
        if (n_local >= static_cast<uint32_t>(n_tile)) return;
        const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
        const uint32_t oy192 = n / 192u;
        const uint32_t ox192_0 = n - oy192 * 192u;
        const uint32_t cy = oy192 / 3u;
        const uint32_t ry = oy192 - cy * 3u;
        const int oh256 = static_cast<int>((cy << 2) + (ry == 2u ? 3u : ry));
        const int ih_up = oh256 - 1 + kh;

        U2H4 res;
        if (ih_up < 0 || ih_up >= 256) {
            res.u = make_uint2(0u, 0u);
        } else {
            const __half* src_row = src_ic + (ih_up >> 2) * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t ox192 = ox192_0 + static_cast<uint32_t>(j);
                const uint32_t cx = ox192 / 3u;
                const uint32_t rx = ox192 - cx * 3u;
                const int ow256 = static_cast<int>((cx << 2) + (rx == 2u ? 3u : rx));
                const int iw_up = ow256 - 1 + kw;
                res.h[j] = (iw_up >= 0 && iw_up < 256) ? src_row[iw_up >> 2] : z;
            }
        }
        *reinterpret_cast<uint2*>(col + static_cast<size_t>(k) * n_tile + n_local) = res.u;
        return;
    }

    const uint32_t n_local = blockIdx.x * 256u + threadIdx.x;
    if (n_local >= static_cast<uint32_t>(n_tile)) return;
    const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
    const uint32_t oy192 = n / 192u;
    const uint32_t ox192 = n - oy192 * 192u;
    const uint32_t cy = oy192 / 3u;
    const uint32_t ry = oy192 - cy * 3u;
    const uint32_t cx = ox192 / 3u;
    const uint32_t rx = ox192 - cx * 3u;
    const int oh256 = static_cast<int>((cy << 2) + (ry == 2u ? 3u : ry));
    const int ow256 = static_cast<int>((cx << 2) + (rx == 2u ? 3u : rx));
    const int ih_up = oh256 - 1 + kh;
    const int iw_up = ow256 - 1 + kw;
    __half val = z;
    if (ih_up >= 0 && ih_up < 256 && iw_up >= 0 && iw_up < 256) {
        val = src_ic[(ih_up >> 2) * 64 + (iw_up >> 2)];
    }
    col[static_cast<size_t>(k) * n_tile + n_local] = val;
}

// Lossless 3x3 im2col reading compact [128, 192, 192] sp_h at 256x256 output resolution.
[[maybe_unused]] static __global__ void im2col_2d_192to256_tile_f16_kernel(
    const __half* __restrict__ src_192, __half* __restrict__ col,
    int n_start, int n_tile) {
    const uint32_t k = blockIdx.y;
    const uint32_t ic = k / 9u;
    const uint32_t rem = k - ic * 9u;
    const int kh = static_cast<int>(rem / 3u);
    const int kw = static_cast<int>(rem - kh * 3u);
    const __half* src_ic = src_192 + static_cast<size_t>(ic) * 36864;
    const __half z = __float2half(0.0f);

    if ((n_start & 3) == 0 && (n_tile & 3) == 0) {
        const uint32_t n_local = (blockIdx.x * 256u + threadIdx.x) << 2;
        if (n_local >= static_cast<uint32_t>(n_tile)) return;
        const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
        const int oh = static_cast<int>(n >> 8);
        const int ow0 = static_cast<int>(n & 255u);
        const int ih_256 = oh - 1 + kh;

        U2H4 res;
        if (ih_256 < 0 || ih_256 >= 256) {
            res.u = make_uint2(0u, 0u);
        } else {
            const int ih_192 = (ih_256 >> 2) * 3 + (((ih_256 & 3) + 1) >> 1);
            const __half* src_row = src_ic + ih_192 * 192;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int iw_256 = ow0 + j - 1 + kw;
                if (iw_256 >= 0 && iw_256 < 256) {
                    const int iw_192 = (iw_256 >> 2) * 3 + (((iw_256 & 3) + 1) >> 1);
                    res.h[j] = src_row[iw_192];
                } else {
                    res.h[j] = z;
                }
            }
        }
        *reinterpret_cast<uint2*>(col + static_cast<size_t>(k) * n_tile + n_local) = res.u;
        return;
    }

    const uint32_t n_local = blockIdx.x * 256u + threadIdx.x;
    if (n_local >= static_cast<uint32_t>(n_tile)) return;
    const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
    const int oh = static_cast<int>(n >> 8);
    const int ow = static_cast<int>(n & 255u);
    const int ih_256 = oh - 1 + kh;
    const int iw_256 = ow - 1 + kw;
    __half val = z;
    if (ih_256 >= 0 && ih_256 < 256 && iw_256 >= 0 && iw_256 < 256) {
        const int ih_192 = (ih_256 >> 2) * 3 + (((ih_256 & 3) + 1) >> 1);
        const int iw_192 = (iw_256 >> 2) * 3 + (((iw_256 & 3) + 1) >> 1);
        val = src_ic[ih_192 * 192 + iw_192];
    }
    col[static_cast<size_t>(k) * n_tile + n_local] = val;
}

static __global__ void im2col_3d_tile_fast_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ col,
    int D, int out_H, int out_W, int out_W_shift, int out_HW_shift,
    int upsample_hw_shift,
    int kD, int kH, int kW, int padD, int padH, int padW,
    int n_start, int n_tile, int B = 1, int out_DHW_shift = -1, int out_DHW = 0) {
    const uint32_t k = blockIdx.y;
    const uint32_t kHW = static_cast<uint32_t>(kH * kW);
    const uint32_t kDHW = static_cast<uint32_t>(kD) * kHW;
    const uint32_t ic = k / kDHW;
    const uint32_t rem_k = k - ic * kDHW;
    const uint32_t kd = rem_k / kHW;
    const uint32_t rem_k2 = rem_k - kd * kHW;
    const uint32_t kh = rem_k2 / static_cast<uint32_t>(kW);
    const uint32_t kw = rem_k2 - kh * static_cast<uint32_t>(kW);

    const int src_W_shift = out_W_shift - upsample_hw_shift;
    const int src_HW_shift = out_HW_shift - 2 * upsample_hw_shift;
    const size_t src_DHW = static_cast<size_t>(D) << src_HW_shift;
    const __half z = __float2half(0.0f);

    if ((n_start & 3) == 0 && (n_tile & 3) == 0 && out_W_shift >= 2) {
        const uint32_t n_local = (blockIdx.x * 256u + threadIdx.x) << 2;
        if (n_local >= static_cast<uint32_t>(n_tile)) return;

        const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
        int b = 0;
        uint32_t n_dhw = n;
        if (B > 1) {
            b = (out_DHW_shift >= 0) ? static_cast<int>(n >> out_DHW_shift)
                                     : static_cast<int>(n / static_cast<uint32_t>(out_DHW));
            n_dhw = (out_DHW_shift >= 0) ? (n & ((1u << out_DHW_shift) - 1u))
                                         : (n - static_cast<uint32_t>(b) * static_cast<uint32_t>(out_DHW));
        }
        const __half* src_ic = src + (static_cast<size_t>(ic) * B + b) * src_DHW;
        const uint32_t od = n_dhw >> out_HW_shift;
        const uint32_t rem_hw = n_dhw & ((1u << out_HW_shift) - 1u);
        const uint32_t oh = rem_hw >> out_W_shift;
        const uint32_t ow0 = rem_hw & ((1u << out_W_shift) - 1u);

        const int id = static_cast<int>(od) - padD + static_cast<int>(kd);
        const int ih_up = static_cast<int>(oh) - padH + static_cast<int>(kh);

        U2H4 res;
        if (id < 0 || id >= D || ih_up < 0 || ih_up >= out_H) {
            res.u = make_uint2(0u, 0u);
        } else {
            const int ih = ih_up >> upsample_hw_shift;
            const __half* src_row = src_ic + (static_cast<size_t>(id) << src_HW_shift) +
                                    (static_cast<size_t>(ih) << src_W_shift);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int iw_up = static_cast<int>(ow0 + j) - padW + static_cast<int>(kw);
                res.h[j] = (iw_up >= 0 && iw_up < out_W) ? src_row[iw_up >> upsample_hw_shift] : z;
            }
        }
        *reinterpret_cast<uint2*>(col + static_cast<size_t>(k) * n_tile + n_local) = res.u;
        return;
    }

    const uint32_t n_local = blockIdx.x * 256u + threadIdx.x;
    if (n_local >= static_cast<uint32_t>(n_tile)) return;

    const uint32_t n = static_cast<uint32_t>(n_start) + n_local;
    int b = 0;
    uint32_t n_dhw = n;
    if (B > 1) {
        b = (out_DHW_shift >= 0) ? static_cast<int>(n >> out_DHW_shift)
                                 : static_cast<int>(n / static_cast<uint32_t>(out_DHW));
        n_dhw = (out_DHW_shift >= 0) ? (n & ((1u << out_DHW_shift) - 1u))
                                     : (n - static_cast<uint32_t>(b) * static_cast<uint32_t>(out_DHW));
    }
    const __half* src_ic = src + (static_cast<size_t>(ic) * B + b) * src_DHW;
    const uint32_t od = n_dhw >> out_HW_shift;
    const uint32_t rem_hw = n_dhw & ((1u << out_HW_shift) - 1u);
    const uint32_t oh = rem_hw >> out_W_shift;
    const uint32_t ow = rem_hw & ((1u << out_W_shift) - 1u);

    const int id = static_cast<int>(od) - padD + static_cast<int>(kd);
    const int ih_up = static_cast<int>(oh) - padH + static_cast<int>(kh);
    const int iw_up = static_cast<int>(ow) - padW + static_cast<int>(kw);

    __half val = z;
    if (id >= 0 && id < D && ih_up >= 0 && ih_up < out_H && iw_up >= 0 && iw_up < out_W) {
        const int ih = ih_up >> upsample_hw_shift;
        const int iw = iw_up >> upsample_hw_shift;
        val = src_ic[(static_cast<size_t>(id) << src_HW_shift) +
                     (static_cast<size_t>(ih) << src_W_shift) + iw];
    }
    col[static_cast<size_t>(k) * n_tile + n_local] = val;
}

static __global__ void direct_occ_conv7x7_accum_kernel(
    const __half* __restrict__ src, const __half* __restrict__ w,
    float* __restrict__ out_f32, int I_total, int chunk_ic,
    int batch_idx = 0, int batch_size = 1) {
    const int ic_chunk = blockIdx.x;
    const int oy = blockIdx.y;
    const int ox = threadIdx.x;

    const int ic0 = ic_chunk * chunk_ic;
    const int ic1 = min(I_total, ic0 + chunk_ic);

    __shared__ float s_row[72];
    if (ox < 3) s_row[ox] = 0.0f;
    if (ox < 3) s_row[3 + 64 + ox] = 0.0f;
    __syncthreads();

    float acc = 0.0f;
    for (int ic = ic0; ic < ic1; ++ic) {
        const __half* src_ic = src + ((static_cast<size_t>(ic >> 4) * batch_size + batch_idx) * 16 + (ic & 15)) * 4096;
        const __half* w_ic = w + static_cast<size_t>(ic) * 49;
        for (int kh = 0; kh < 7; ++kh) {
            const int ih = oy - 3 + kh;
            if (ih >= 0 && ih < 64) {
                s_row[3 + ox] = __half2float(src_ic[ih * 64 + ox]);
                __syncthreads();
                const __half* wk = w_ic + kh * 7;
                #pragma unroll
                for (int kw = 0; kw < 7; ++kw) {
                    acc += s_row[ox + kw] * __half2float(wk[kw]);
                }
                __syncthreads();
            }
        }
    }
    atomicAdd(out_f32 + static_cast<size_t>(batch_idx) * 4096 + oy * 64 + ox, acc);
}

static __global__ void occ_bias_f16_kernel(const float* __restrict__ in_f32, const float* __restrict__ bias,
                                           __half* __restrict__ out_f16, int n) {
    const float b = bias[0];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out_f16[i] = __float2half(in_f32[i] + b);
    }
}

[[maybe_unused]] static __global__ void __launch_bounds__(128) wmma_mask_conv3d_7x7x7_kernel(
    const __half* __restrict__ src,
    const _Float16* __restrict__ w_packed,
    const float* __restrict__ bias,
    __half* __restrict__ dst) {
    const int oy = blockIdx.x;
    const int od = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int m = lane & 15;
    const int n = lane & 15;
    const int half_id = lane >> 4;
    const int ox_base = wave_id * 16;

    __shared__ _Float16 lds_in[72][32];

    if (tid < 48) {
        const int x = tid >> 4;
        const int c = tid & 15;
        lds_in[x][c] = static_cast<_Float16>(0.0f);
        lds_in[67 + x][c] = static_cast<_Float16>(0.0f);
    }
    __syncthreads();

    f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int ow_load = tid & 63;
    const int c_pair_base = tid >> 6;

    for (int kd = 0; kd < 7; ++kd) {
        const int id = od - 3 + kd;
        if (id < 0 || id >= 16) continue;
        for (int kh = 0; kh < 7; ++kh) {
            const int ih = oy - 3 + kh;
            if (ih < 0 || ih >= 64) continue;

            const size_t spatial_off = static_cast<size_t>(id) * 4096 + ih * 64 + ow_load;
            const _Float16* w_kh = w_packed + ((kd * 7 + kh) * 7) * (9 * 32 * 16);

            for (int ic_blk = 0; ic_blk < 9; ++ic_blk) {
                const int ic_base = ic_blk * 16;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int c = p * 2 + c_pair_base;
                    const int ic = ic_base + c;
                    _Float16 val = static_cast<_Float16>(0.0f);
                    if (ic < 142) {
                        val = static_cast<_Float16>(src[static_cast<size_t>(ic) * 65536 + spatial_off]);
                    }
                    lds_in[3 + ow_load][c] = val;
                }
                __syncthreads();

                #pragma unroll
                for (int kw = 0; kw < 7; ++kw) {
                    const f16x16 a_frag = *reinterpret_cast<const f16x16*>(&lds_in[ox_base + m + kw][0]);
                    const _Float16* wk = w_kh + (kw * 9 + ic_blk) * (32 * 16);
                    const f16x16 b0 = *reinterpret_cast<const f16x16*>(wk + n * 16);
                    const f16x16 b1 = *reinterpret_cast<const f16x16*>(wk + (16 + n) * 16);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, acc1);
                }
                __syncthreads();
            }
        }
    }

    const int o0 = n;
    const float b0 = bias[o0];
    const size_t dst_xy = static_cast<size_t>(od) * 4096 + oy * 64 + ox_base;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int ox = half_id + r * 2;
        dst[static_cast<size_t>(o0) * 65536 + dst_xy + ox] = __float2half(acc0[r] + b0);
    }
    const int o1 = 16 + n;
    if (o1 < 22) {
        const float b1 = bias[o1];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ox = half_id + r * 2;
            dst[static_cast<size_t>(o1) * 65536 + dst_xy + ox] = __float2half(acc1[r] + b1);
        }
    }
}

static __global__ void init_grid_3d_kernel(float* __restrict__ grid, int D, int H, int W) {
    const int total = D * H * W;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int z = idx / (H * W);
        const int rem = idx - z * (H * W);
        const int y = rem / W;
        const int x = rem - y * W;
        grid[idx * 3 + 0] = 2.0f * (static_cast<float>(x) / static_cast<float>(W - 1)) - 1.0f;
        grid[idx * 3 + 1] = 2.0f * (static_cast<float>(y) / static_cast<float>(H - 1)) - 1.0f;
        grid[idx * 3 + 2] = 2.0f * (static_cast<float>(z) / static_cast<float>(D - 1)) - 1.0f;
    }
}

static __global__ void gaussian_3d_kernel(const float* __restrict__ kp, const float* __restrict__ grid,
                                          float* __restrict__ out, int voxels) {
    const size_t total = static_cast<size_t>(21) * voxels;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / voxels);
        const int v = static_cast<int>(idx - static_cast<size_t>(k) * voxels);
        const float dx = grid[v * 3 + 0] - kp[k * 3 + 0];
        const float dy = grid[v * 3 + 1] - kp[k * 3 + 1];
        const float dz = grid[v * 3 + 2] - kp[k * 3 + 2];
        out[idx] = expf(-50.0f * (dx * dx + dy * dy + dz * dz));
    }
}

[[maybe_unused]] static __global__ void build_sparse_grid_kernel(const float* __restrict__ grid,
                                                const float* __restrict__ source_kp,
                                                const float* __restrict__ driving_kp,
                                                float* __restrict__ sparse, int voxels, int B = 1) {
    const size_t b_vox = static_cast<size_t>(B) * voxels;
    const size_t total = static_cast<size_t>(22) * b_vox;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / b_vox);
        const size_t rem = idx - static_cast<size_t>(k) * b_vox;
        const int b = static_cast<int>(rem / voxels);
        const int v = static_cast<int>(rem - static_cast<size_t>(b) * voxels);
        float gx = grid[v * 3 + 0];
        float gy = grid[v * 3 + 1];
        float gz = grid[v * 3 + 2];
        if (k > 0) {
            const int kp_idx = k - 1;
            const float* dkp_b = driving_kp + static_cast<size_t>(b) * 63;
            gx += source_kp[kp_idx * 3 + 0] - dkp_b[kp_idx * 3 + 0];
            gy += source_kp[kp_idx * 3 + 1] - dkp_b[kp_idx * 3 + 1];
            gz += source_kp[kp_idx * 3 + 2] - dkp_b[kp_idx * 3 + 2];
        }
        sparse[idx * 3 + 0] = gx;
        sparse[idx * 3 + 1] = gy;
        sparse[idx * 3 + 2] = gz;
    }
}

static __global__ void sample_volume_3d_f16_kernel(
    const __half* __restrict__ feature, const float* __restrict__ coords, __half* __restrict__ out,
    int B, int C, int D, int H, int W, int voxels,
    int batch_idx = 0, int batch_size = 1, bool flatten_d_as_channel = false) {
    const size_t total = static_cast<size_t>(B) * voxels;
    const int HW = H * W;
    const int DHW = D * HW;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b_kp = static_cast<int>(idx / voxels);
        const int v = static_cast<int>(idx - static_cast<size_t>(b_kp) * voxels);
        const size_t coord_idx = (static_cast<size_t>(b_kp) * batch_size + batch_idx) * voxels + v;
        const float cx = coords[coord_idx * 3 + 0];
        const float cy = coords[coord_idx * 3 + 1];
        const float cz = coords[coord_idx * 3 + 2];

        const float fx_pos = cx * (static_cast<float>(W) * 0.5f) + static_cast<float>(W - 1) * 0.5f;
        const float fy_pos = cy * (static_cast<float>(H) * 0.5f) + static_cast<float>(H - 1) * 0.5f;
        const float fz_pos = cz * (static_cast<float>(D) * 0.5f) + static_cast<float>(D - 1) * 0.5f;

        const int ix0 = static_cast<int>(floorf(fx_pos));
        const int iy0 = static_cast<int>(floorf(fy_pos));
        const int iz0 = static_cast<int>(floorf(fz_pos));

        const float dx = fx_pos - static_cast<float>(ix0);
        const float dy = fy_pos - static_cast<float>(iy0);
        const float dz = fz_pos - static_cast<float>(iz0);

        const float wx[2] = {1.0f - dx, dx};
        const float wy[2] = {1.0f - dy, dy};
        const float wz[2] = {1.0f - dz, dz};
        const int xs[2] = {ix0, ix0 + 1};
        const int ys[2] = {iy0, iy0 + 1};
        const int zs[2] = {iz0, iz0 + 1};

        const int id = v >> 12;
        const int hw = v & 4095;
        for (int c = 0; c < C; ++c) {
            const __half* feat_c = feature + static_cast<size_t>(c) * DHW;
            float acc = 0.0f;
            for (int kz = 0; kz < 2; ++kz) {
                const int zz = zs[kz];
                if (zz < 0 || zz >= D) continue;
                const float wz_v = wz[kz];
                for (int ky = 0; ky < 2; ++ky) {
                    const int yy = ys[ky];
                    if (yy < 0 || yy >= H) continue;
                    const float wzy = wz_v * wy[ky];
                    const int row_off = zz * HW + yy * W;
                    for (int kx = 0; kx < 2; ++kx) {
                        const int xx = xs[kx];
                        if (xx < 0 || xx >= W) continue;
                        acc += __half2float(feat_c[row_off + xx]) * (wzy * wx[kx]);
                    }
                }
            }
            if (flatten_d_as_channel) {
                out[(static_cast<size_t>(c * 16 + id) * batch_size + batch_idx) * 4096 + hw] = __float2half(acc);
            } else {
                out[(static_cast<size_t>(b_kp * C + c) * batch_size + batch_idx) * voxels + v] = __float2half(acc);
            }
        }
    }
}

// Fused build_sparse_grid + sample_volume_3d(d_compressed) + assemble_hourglass_input
// Eliminates ctx.sparse (17.3 MiB) and ctx.hg_b (11.5 MiB) round-trips on the warp hot path.
static __global__ void build_and_assemble_hourglass_input_kernel(
    const float* __restrict__ grid, const float* __restrict__ source_kp,
    const float* __restrict__ driving_kp, const float* __restrict__ source_heatmap,
    const __half* __restrict__ compressed, __half* __restrict__ out,
    int voxels, int batch_idx = 0, int batch_size = 1) {
    const size_t total = static_cast<size_t>(22) * voxels;
    const float* dkp_b = driving_kp + static_cast<size_t>(batch_idx) * 63;
    constexpr int D = 16, H = 64, W = 64, HW = 4096, DHW = 65536;
    constexpr float kExpScale = -50.0f * 1.4426950408889634f;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(idx / voxels);
        const int v = static_cast<int>(idx - static_cast<size_t>(b) * voxels);
        const float gx0 = grid[v * 3 + 0];
        const float gy0 = grid[v * 3 + 1];
        const float gz0 = grid[v * 3 + 2];

        float cx = gx0, cy = gy0, cz = gz0;
        float h = 0.0f;
        if (b > 0) {
            const int k = b - 1;
            const float dk_x = dkp_b[k * 3 + 0];
            const float dk_y = dkp_b[k * 3 + 1];
            const float dk_z = dkp_b[k * 3 + 2];
            cx += source_kp[k * 3 + 0] - dk_x;
            cy += source_kp[k * 3 + 1] - dk_y;
            cz += source_kp[k * 3 + 2] - dk_z;
            const float dx = gx0 - dk_x;
            const float dy = gy0 - dk_y;
            const float dz = gz0 - dk_z;
            h = exp2f((dx * dx + dy * dy + dz * dz) * kExpScale) -
                source_heatmap[static_cast<size_t>(k) * voxels + v];
        }
        out[(static_cast<size_t>(b * 5) * batch_size + batch_idx) * voxels + v] = __float2half(h);

        const float fx_pos = cx * (static_cast<float>(W) * 0.5f) + static_cast<float>(W - 1) * 0.5f;
        const float fy_pos = cy * (static_cast<float>(H) * 0.5f) + static_cast<float>(H - 1) * 0.5f;
        const float fz_pos = cz * (static_cast<float>(D) * 0.5f) + static_cast<float>(D - 1) * 0.5f;

        const int ix0 = static_cast<int>(floorf(fx_pos));
        const int iy0 = static_cast<int>(floorf(fy_pos));
        const int iz0 = static_cast<int>(floorf(fz_pos));

        const float dx = fx_pos - static_cast<float>(ix0);
        const float dy = fy_pos - static_cast<float>(iy0);
        const float dz = fz_pos - static_cast<float>(iz0);

        const float wx[2] = {1.0f - dx, dx};
        const float wy[2] = {1.0f - dy, dy};
        const float wz[2] = {1.0f - dz, dz};
        const int xs[2] = {ix0, ix0 + 1};
        const int ys[2] = {iy0, iy0 + 1};
        const int zs[2] = {iz0, iz0 + 1};

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const __half* feat_c = compressed + static_cast<size_t>(c) * DHW;
            float acc = 0.0f;
            #pragma unroll
            for (int kz = 0; kz < 2; ++kz) {
                const int zz = zs[kz];
                if (zz < 0 || zz >= D) continue;
                const float wz_v = wz[kz];
                #pragma unroll
                for (int ky = 0; ky < 2; ++ky) {
                    const int yy = ys[ky];
                    if (yy < 0 || yy >= H) continue;
                    const float wzy = wz_v * wy[ky];
                    const int row_off = zz * HW + yy * W;
                    #pragma unroll
                    for (int kx = 0; kx < 2; ++kx) {
                        const int xx = xs[kx];
                        if (xx < 0 || xx >= W) continue;
                        acc += __half2float(feat_c[row_off + xx]) * (wzy * wx[kx]);
                    }
                }
            }
            out[(static_cast<size_t>(b * 5 + 1 + c) * batch_size + batch_idx) * voxels + v] = __float2half(acc);
        }
    }
}

[[maybe_unused]] static __global__ void assemble_hourglass_input_kernel(
    const float* __restrict__ driving_kp, const float* __restrict__ grid,
    const float* __restrict__ source_heatmap, const __half* __restrict__ deformed,
    __half* __restrict__ out, int voxels, int batch_idx = 0, int batch_size = 1) {
    const size_t total = static_cast<size_t>(22) * voxels;
    const float* dkp_b = driving_kp + static_cast<size_t>(batch_idx) * 63;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(idx / voxels);
        const int v = static_cast<int>(idx - static_cast<size_t>(b) * voxels);
        float h = 0.0f;
        if (b > 0) {
            const int k = b - 1;
            const float dx = grid[v * 3 + 0] - dkp_b[k * 3 + 0];
            const float dy = grid[v * 3 + 1] - dkp_b[k * 3 + 1];
            const float dz = grid[v * 3 + 2] - dkp_b[k * 3 + 2];
            const float d_hm = expf(-50.0f * (dx * dx + dy * dy + dz * dz));
            h = d_hm - source_heatmap[static_cast<size_t>(k) * voxels + v];
        }
        out[(static_cast<size_t>(b * 5) * batch_size + batch_idx) * voxels + v] = __float2half(h);
        for (int c = 0; c < 4; ++c) {
            out[(static_cast<size_t>(b * 5 + 1 + c) * batch_size + batch_idx) * voxels + v] =
                deformed[(static_cast<size_t>(b * 4 + c) * batch_size + batch_idx) * voxels + v];
        }
    }
}

static __global__ void avgpool_2d_hw_f16_kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                                int CD, int H, int W) {
    const int oH = H / 2;
    const int oW = W / 2;
    const size_t total = static_cast<size_t>(CD) * oH * oW;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int cd = static_cast<int>(idx / (oH * oW));
        const int rem = static_cast<int>(idx - static_cast<size_t>(cd) * (oH * oW));
        const int oh = rem / oW;
        const int ow = rem - oh * oW;
        const __half* base = src + static_cast<size_t>(cd) * (H * W) + (oh * 2) * W + (ow * 2);
        const float sum = __half2float(base[0]) + __half2float(base[1]) +
                          __half2float(base[W]) + __half2float(base[W + 1]);
        dst[idx] = __float2half(sum * 0.25f);
    }
}

[[maybe_unused]] static __global__ void upsample_nearest_2x_f16_kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                                    int CD, int H, int W) {
    const int cd = static_cast<int>(blockIdx.y);
    if (cd >= CD) return;
    const int in_HW = H * W;
    const __half* src_cd = src + static_cast<size_t>(cd) * in_HW;
    __half* dst_cd = dst + static_cast<size_t>(cd) * (in_HW * 4);
    __half2* dst2 = reinterpret_cast<__half2*>(dst_cd);

    for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < in_HW;
         idx += static_cast<int>(gridDim.x) * blockDim.x) {
        const int ih = idx / W;
        const int iw = idx - ih * W;
        const __half v = src_cd[idx];
        const __half2 v2 = __halves2half2(v, v);
        const int row0 = (ih << 1) * W + iw;
        dst2[row0] = v2;
        dst2[row0 + W] = v2;
    }
}

// Softmax over 22 mask logits + weighted deformation computed on the fly (no ctx.sparse read!)
static __global__ void mask_softmax_deform_kernel(
    const __half* __restrict__ mask_logits, const float* __restrict__ grid,
    const float* __restrict__ source_kp, const float* __restrict__ driving_kp,
    float* __restrict__ deformation, int voxels, int batch_idx = 0, int batch_size = 1) {
    float* def_b = deformation + static_cast<size_t>(batch_idx) * voxels * 3;
    const float* dkp_b = driving_kp + static_cast<size_t>(batch_idx) * 63;
    __shared__ float s_dkp_diff[21 * 3];
    if (threadIdx.x < 63) {
        s_dkp_diff[threadIdx.x] = source_kp[threadIdx.x] - dkp_b[threadIdx.x];
    }
    __syncthreads();
    constexpr float kLog2E = 1.4426950408889634f;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < voxels; v += gridDim.x * blockDim.x) {
        float logits[22];
        float m = -1e30f;
        for (int k = 0; k < 22; ++k) {
            const float val = __half2float(mask_logits[(static_cast<size_t>(k) * batch_size + batch_idx) * voxels + v]);
            logits[k] = val;
            m = fmaxf(m, val);
        }
        float sum_e = 0.0f;
        for (int k = 0; k < 22; ++k) {
            logits[k] = exp2f((logits[k] - m) * kLog2E);
            sum_e += logits[k];
        }
        const float inv = 1.0f / sum_e;
        // Since sum_k w_k = 1 and sparse[k] = grid + (k>0 ? (source_kp[k-1] - dkp[k-1]) : 0):
        // sum_k w_k * sparse[k] = grid + sum_{k=1..21} w_k * (source_kp[k-1] - dkp[k-1])!
        float dx = grid[v * 3 + 0];
        float dy = grid[v * 3 + 1];
        float dz = grid[v * 3 + 2];
        for (int k = 1; k < 22; ++k) {
            const float w = logits[k] * inv;
            const int j = (k - 1) * 3;
            dx += w * s_dkp_diff[j + 0];
            dy += w * s_dkp_diff[j + 1];
            dz += w * s_dkp_diff[j + 2];
        }
        def_b[v * 3 + 0] = dx;
        def_b[v * 3 + 1] = dy;
        def_b[v * 3 + 2] = dz;
    }
}

static __global__ void apply_occlusion_f16_kernel(
    const __half* __restrict__ warp_feat, const __half* __restrict__ occ_logits,
    __half* __restrict__ out, int C, int HW, int B = 1) {
    const size_t total = static_cast<size_t>(C) * B * HW;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t t = idx / HW;
        const int b = static_cast<int>(t % B);
        const int hw = static_cast<int>(idx - t * HW);
        const float occ_l = __half2float(occ_logits[static_cast<size_t>(b) * HW + hw]);
        const float occ = 1.0f / (1.0f + exp2f(-occ_l * 1.4426950408889634f));
        out[idx] = __float2half(__half2float(warp_feat[idx]) * occ);
    }
}

[[maybe_unused]] static __global__ void instnorm_stats_f16_kernel(
    const __half* __restrict__ x, float* __restrict__ out_mean, float* __restrict__ out_inv_std,
    int C, int HW) {
    const int c = blockIdx.x;
    if (c >= C) return;
    const __half* xc = x + static_cast<size_t>(c) * HW;

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    if ((HW & 7) == 0 && (reinterpret_cast<uintptr_t>(xc) & 15) == 0) {
        const int n8 = HW >> 3;
        const uint4* xc8 = reinterpret_cast<const uint4*>(xc);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            U4H8 v8;
            v8.u = xc8[i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __half2float(v8.h[j]);
                local_sum += v;
                local_sq += v * v;
            }
        }
    } else {
        for (int i = threadIdx.x; i < HW; i += blockDim.x) {
            const float v = __half2float(xc[i]);
            local_sum += v;
            local_sq += v * v;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down(local_sum, offset);
        local_sq += __shfl_down(local_sq, offset);
    }

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_sum[wid] = local_sum;
        s_sq[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float w_sum = (lane < 8) ? s_sum[lane] : 0.0f;
        float w_sq = (lane < 8) ? s_sq[lane] : 0.0f;
        w_sum += __shfl_down(w_sum, 4);
        w_sq += __shfl_down(w_sq, 4);
        w_sum += __shfl_down(w_sum, 2);
        w_sq += __shfl_down(w_sq, 2);
        w_sum += __shfl_down(w_sum, 1);
        w_sq += __shfl_down(w_sq, 1);
        if (lane == 0) {
            const float mean = w_sum / static_cast<float>(HW);
            const float var = fmaxf(0.0f, w_sq / static_cast<float>(HW) - mean * mean);
            out_mean[c] = mean;
            out_inv_std[c] = rsqrtf(var + 1e-5f);
        }
    }
}

[[maybe_unused]] static __global__ void spade_apply_gb_tile_f16_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    const float* __restrict__ gb_bias,
    const __half* __restrict__ gb_tile,
    __half* __restrict__ out,
    int C, int HW, int n0, int cur_n, int leaky_relu) {
    const int c = static_cast<int>(blockIdx.y);
    if (c >= C) return;

    const float m = mean[c];
    const float is = inv_std[c];
    const float bg = gb_bias[c];
    const float bb = gb_bias[C + c];

    const __half* x_row = x + static_cast<size_t>(c) * HW + n0;
    const __half* g_row = gb_tile + static_cast<size_t>(c) * cur_n;
    const __half* b_row = gb_tile + static_cast<size_t>(C + c) * cur_n;
    __half* out_row = out + static_cast<size_t>(c) * HW + n0;

    if ((cur_n & 3) == 0 && (n0 & 3) == 0 && (HW & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(g_row) |
          reinterpret_cast<uintptr_t>(b_row) | reinterpret_cast<uintptr_t>(out_row)) & 7) == 0) {
        const int n4 = cur_n >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x_row);
        const uint2* g4 = reinterpret_cast<const uint2*>(g_row);
        const uint2* b4 = reinterpret_cast<const uint2*>(b_row);
        uint2* out4 = reinterpret_cast<uint2*>(out_row);

        for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n4;
             i += static_cast<int>(gridDim.x) * blockDim.x) {
            U2H4 xv, gv, bv, ov;
            xv.u = x4[i];
            gv.u = g4[i];
            bv.u = b4[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float nx = (__half2float(xv.h[j]) - m) * is;
                const float g = __half2float(gv.h[j]) + bg;
                const float b = __half2float(bv.h[j]) + bb;
                float v = nx * (1.0f + g) + b;
                if (leaky_relu && v < 0.0f) v *= 0.2f;
                ov.h[j] = __float2half(v);
            }
            out4[i] = ov.u;
        }
        return;
    }

    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < cur_n;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        const float nx = (__half2float(x_row[i]) - m) * is;
        const float g = __half2float(g_row[i]) + bg;
        const float b = __half2float(b_row[i]) + bb;
        float v = nx * (1.0f + g) + b;
        if (leaky_relu && v < 0.0f) v *= 0.2f;
        out_row[i] = __float2half(v);
    }
}

[[maybe_unused]] static __global__ void leaky_relu_f16_kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                             size_t n, float slope) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float v = __half2float(src[i]);
        if (v < 0.0f) v *= slope;
        dst[i] = __float2half(v);
    }
}

static __global__ void add_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                      __half* __restrict__ out, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
    }
}

[[maybe_unused]] static __global__ void pixel_shuffle_2x_sigmoid_f32_kernel(
    const __half* __restrict__ src, float* __restrict__ dst, int H, int W, int B = 1) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int oH = H * 2;
    const int oW = W * 2;
    const size_t frame_elems = static_cast<size_t>(3) * oH * oW;
    const int HW = H * W;
    float* dst_b = dst + static_cast<size_t>(b) * frame_elems;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < frame_elems;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx / (oH * oW));
        const int rem = static_cast<int>(idx - static_cast<size_t>(c) * (oH * oW));
        const int oy = rem / oW;
        const int ox = rem - oy * oW;
        const int ry = oy & 1;
        const int rx = ox & 1;
        const int y = oy >> 1;
        const int x = ox >> 1;
        const int sc = (c * 2 + ry) * 2 + rx;
        const float v = __half2float(src[(static_cast<size_t>(sc) * B + b) * HW + y * W + x]);
        dst_b[idx] = 1.0f / (1.0f + expf(-v));
    }
}

[[maybe_unused]] static __global__ void pixel_shuffle_2x_sigmoid_u8_kernel(
    const __half* __restrict__ src, uint8_t* __restrict__ dst, int H, int W, int B = 1) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int oH = H * 2;
    const int oW = W * 2;
    const size_t frame_elems = static_cast<size_t>(3) * oH * oW;
    const int HW = H * W;
    uint8_t* dst_b = dst + static_cast<size_t>(b) * frame_elems;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < frame_elems;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx / (oH * oW));
        const int rem = static_cast<int>(idx - static_cast<size_t>(c) * (oH * oW));
        const int oy = rem / oW;
        const int ox = rem - oy * oW;
        const int ry = oy & 1;
        const int rx = ox & 1;
        const int y = oy >> 1;
        const int x = ox >> 1;
        const int sc = (c * 2 + ry) * 2 + rx;
        const float v = __half2float(src[(static_cast<size_t>(sc) * B + b) * HW + y * W + x]);
        const float p = 1.0f / (1.0f + expf(-v));
        const int q = __float2int_rn(p * 255.0f);
        dst_b[idx] = static_cast<uint8_t>(q < 0 ? 0 : (q > 255 ? 255 : q));
    }
}

static __global__ void stitch_mlp_kernel(
    const float* __restrict__ source_kp, const float* __restrict__ driving_kp,
    const __half* __restrict__ w0, const float* __restrict__ b0,
    const __half* __restrict__ w2, const float* __restrict__ b2,
    const __half* __restrict__ w4, const float* __restrict__ b4,
    const __half* __restrict__ w6, const float* __restrict__ b6,
    float* __restrict__ out_kp) {
    __shared__ float buf_a[128];
    __shared__ float buf_b[128];
    const int tid = threadIdx.x;
    const int b = static_cast<int>(blockIdx.x);
    const float* dkp_b = driving_kp + static_cast<size_t>(b) * 63;
    float* out_b = out_kp + static_cast<size_t>(b) * 63;

    if (tid < 128) {
        const __half* row = w0 + tid * 126;
        float acc = b0[tid];
        for (int k = 0; k < 63; ++k) acc += __half2float(row[k]) * source_kp[k];
        for (int k = 0; k < 63; ++k) acc += __half2float(row[63 + k]) * dkp_b[k];
        buf_a[tid] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();

    if (tid < 128) {
        const __half* row = w2 + tid * 128;
        float acc = b2[tid];
        for (int k = 0; k < 128; ++k) acc += __half2float(row[k]) * buf_a[k];
        buf_b[tid] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();

    if (tid < 64) {
        const __half* row = w4 + tid * 128;
        float acc = b4[tid];
        for (int k = 0; k < 128; ++k) acc += __half2float(row[k]) * buf_b[k];
        buf_a[tid] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();

    if (tid < 65) {
        const __half* row = w6 + tid * 64;
        float acc = b6[tid];
        for (int k = 0; k < 64; ++k) acc += __half2float(row[k]) * buf_a[k];
        buf_b[tid] = acc;
    }
    __syncthreads();

    if (tid < 63) {
        const int axis = tid % 3;
        const float tr = axis < 2 ? buf_b[63 + axis] : 0.0f;
        out_b[tid] = dkp_b[tid] + buf_b[tid] + tr;
    }
}

// -----------------------------------------------------------------------------
// Appearance & Motion (ConvNeXt V2) extractor kernels
// -----------------------------------------------------------------------------
static __global__ void avgpool2d_2x2_s2_f16_kernel(const __half* __restrict__ src,
                                                   __half* __restrict__ dst,
                                                   int C, int in_H, int in_W) {
    const int out_H = in_H >> 1;
    const int out_W = in_W >> 1;
    const size_t total = static_cast<size_t>(C) * out_H * out_W;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int ow = static_cast<int>(idx % out_W);
        const size_t t = idx / out_W;
        const int oh = static_cast<int>(t % out_H);
        const int c = static_cast<int>(t / out_H);
        const size_t base = (static_cast<size_t>(c) * in_H + (oh << 1)) * in_W + (ow << 1);
        const float sum = __half2float(src[base]) + __half2float(src[base + 1]) +
                          __half2float(src[base + in_W]) + __half2float(src[base + in_W + 1]);
        dst[idx] = __float2half(sum * 0.25f);
    }
}

static __global__ void bn_relu_out_f16_kernel(const __half* __restrict__ src,
                                              const float* __restrict__ scale,
                                              const float* __restrict__ shift,
                                              __half* __restrict__ dst,
                                              int C, int spatial) {
    const size_t total = static_cast<size_t>(C) * spatial;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx / spatial);
        const float v = __half2float(src[idx]) * scale[c] + shift[c];
        dst[idx] = __float2half(v > 0.0f ? v : 0.0f);
    }
}

static __global__ void nchw_f16_to_nhwc_f32_kernel(const __half* __restrict__ src,
                                                   float* __restrict__ dst,
                                                   int C, int HW) {
    const size_t total = static_cast<size_t>(C) * HW;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % C);
        const int hw = static_cast<int>(idx / C);
        dst[idx] = __half2float(src[static_cast<size_t>(c) * HW + hw]);
    }
}

static __global__ void nhwc_f32_to_nchw_f16_kernel(const float* __restrict__ src,
                                                   __half* __restrict__ dst,
                                                   int C, int HW) {
    const size_t total = static_cast<size_t>(C) * HW;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int hw = static_cast<int>(idx % HW);
        const int c = static_cast<int>(idx / HW);
        dst[idx] = __float2half(src[static_cast<size_t>(hw) * C + c]);
    }
}

// Two-pass LayerNorm over NHWC last dim C (eps = 1e-6), Grid: HW blocks, Block: 256 threads
static __global__ void layernorm_nhwc_eps1e6_kernel(const float* __restrict__ src,
                                                    const float* __restrict__ w,
                                                    const float* __restrict__ b,
                                                    float* __restrict__ dst_f32,
                                                    __half* __restrict__ dst_f16,
                                                    int HW, int C) {
    const int row = blockIdx.x;
    if (row >= HW) return;
    const int tid = threadIdx.x;
    const float* xr = src + static_cast<size_t>(row) * C;

    float sum = 0.0f;
    for (int c = tid; c < C; c += 256) sum += xr[c];
    __shared__ float s_buf[256];
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float mean = s_buf[0] / static_cast<float>(C);
    __syncthreads();

    float sq = 0.0f;
    for (int c = tid; c < C; c += 256) {
        const float d = xr[c] - mean;
        sq += d * d;
    }
    s_buf[tid] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + 1e-6f);

    const size_t base = static_cast<size_t>(row) * C;
    for (int c = tid; c < C; c += 256) {
        const float outv = (xr[c] - mean) * inv_std * w[c] + b[c];
        if (dst_f32) dst_f32[base + c] = outv;
        if (dst_f16) dst_f16[base + c] = __float2half(outv);
    }
}

// ConvNeXt Depthwise 7x7 Conv2D on NHWC F32 input with F16 weights [C, 7, 7] + F32 bias [C]
static __global__ void convnext_dw7x7_f32_kernel(const float* __restrict__ src,
                                                 const __half* __restrict__ w,
                                                 const float* __restrict__ bias,
                                                 float* __restrict__ dst,
                                                 int H, int W, int C) {
    const size_t total = static_cast<size_t>(H) * W * C;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % C);
        const int hw = static_cast<int>(idx / C);
        const int oh = hw / W;
        const int ow = hw - oh * W;

        const __half* wc = w + static_cast<size_t>(c) * 49;
        float acc = bias[c];
        for (int kh = 0; kh < 7; ++kh) {
            const int ih = oh - 3 + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < 7; ++kw) {
                const int iw = ow - 3 + kw;
                if (iw < 0 || iw >= W) continue;
                acc += src[(static_cast<size_t>(ih) * W + iw) * C + c] *
                       __half2float(wc[kh * 7 + kw]);
            }
        }
        dst[idx] = acc;
    }
}

static __global__ void add_bias_gelu_inplace_f32_kernel(float* __restrict__ data,
                                                        const float* __restrict__ bias,
                                                        size_t total, int C) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float x = data[idx] + bias[idx % C];
        data[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
}

// GRN step 1: energy[c] = sqrt(sum_hw x[hw, c]^2), Grid: C4 blocks, Block: 256 threads
static __global__ void grn_energy_f32_kernel(const float* __restrict__ x,
                                             float* __restrict__ energy,
                                             int HW, int C4) {
    const int c = blockIdx.x;
    if (c >= C4) return;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int hw = tid; hw < HW; hw += 256) {
        const float v = x[static_cast<size_t>(hw) * C4 + c];
        sum += v * v;
    }
    __shared__ float s_buf[256];
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    if (tid == 0) energy[c] = sqrtf(s_buf[0]);
}

// GRN step 2: resp[c] = energy[c] / (mean_c(energy) + 1e-6f), Grid: 1 block, Block: 256 threads
static __global__ void grn_resp_f32_kernel(const float* __restrict__ energy,
                                           float* __restrict__ resp,
                                           int C4) {
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int c = tid; c < C4; c += 256) sum += energy[c];
    __shared__ float s_buf[256];
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float denom = s_buf[0] / static_cast<float>(C4) + 1e-6f;
    for (int c = tid; c < C4; c += 256) {
        resp[c] = energy[c] / denom;
    }
}

// GRN step 3: out_f16[hw, c] = x * (1 + gamma[c] * resp[c]) + beta[c]
static __global__ void grn_apply_to_f16_kernel(const float* __restrict__ x,
                                               const float* __restrict__ resp,
                                               const float* __restrict__ gamma,
                                               const float* __restrict__ beta,
                                               __half* __restrict__ out_f16,
                                               size_t total, int C4) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % C4);
        const float v = x[idx];
        out_f16[idx] = __float2half(v * (1.0f + gamma[c] * resp[c]) + beta[c]);
    }
}

static __global__ void residual_add_bias_f32_kernel(float* __restrict__ x,
                                                    const float* __restrict__ y,
                                                    const float* __restrict__ bias,
                                                    size_t total, int C) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        x[idx] += y[idx] + bias[idx % C];
    }
}

static __global__ void spatial_mean_nhwc_f32_kernel(const float* __restrict__ src,
                                                    float* __restrict__ dst,
                                                    int HW, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sum = 0.0f;
    for (int hw = 0; hw < HW; ++hw) {
        sum += src[static_cast<size_t>(hw) * C + c];
    }
    dst[c] = sum / static_cast<float>(HW);
}

static __global__ void residual_add_gamma_bias_f32_kernel(float* __restrict__ x,
                                                          const float* __restrict__ y,
                                                          const float* __restrict__ bias,
                                                          const float* __restrict__ gamma,
                                                          size_t total, int C) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % C);
        x[idx] += (y[idx] + bias[c]) * gamma[c];
    }
}

static __global__ void add_bias_1d_f32_kernel(float* __restrict__ dst,
                                              const float* __restrict__ bias,
                                              int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += bias[idx];
}

// -----------------------------------------------------------------------------
// Winograd F(2x2, 3x3) 2D & 3D transforms (F32 internal math, F16 I/O)
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void wino_btdb_4x4(const float d[4][4], float v[4][4]) {
    float t[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        t[0][c] = d[0][c] - d[2][c];
        t[1][c] = d[1][c] + d[2][c];
        t[2][c] = d[2][c] - d[1][c];
        t[3][c] = d[1][c] - d[3][c];
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        v[r][0] = t[r][0] - t[r][2];
        v[r][1] = t[r][1] + t[r][2];
        v[r][2] = t[r][2] - t[r][1];
        v[r][3] = t[r][1] - t[r][3];
    }
}

static __device__ __forceinline__ void wino_atma_4x4(const float m[4][4], float y[4]) {
    float t[2][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        t[0][c] = m[0][c] + m[1][c] + m[2][c];
        t[1][c] = m[1][c] - m[2][c] - m[3][c];
    }
    y[0] = t[0][0] + t[0][1] + t[0][2];
    y[1] = t[0][1] - t[0][2] - t[0][3];
    y[2] = t[1][0] + t[1][1] + t[1][2];
    y[3] = t[1][1] - t[1][2] - t[1][3];
}

// kMode: 0 = normal [I, out_H, out_W], 1 = 2x upsample [I, out_H/2, out_W/2], 2 = compact [I, 192, 192] -> 256x256
template <int kMode>
static __global__ void winograd_in_2d_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ V,
    int I, int out_H, int out_W, int tw_shift, int p_start, int p_tile,
    int B = 1, int p1_shift = 0) {
    const int p_local = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p_local >= p_tile) return;
    const int ic = static_cast<int>(blockIdx.y);
    if (ic >= I) return;

    const uint32_t p = static_cast<uint32_t>(p_start + p_local);
    int b = 0;
    uint32_t pf = p;
    if (B > 1) {
        b = static_cast<int>(p >> p1_shift);
        pf = p & ((1u << p1_shift) - 1u);
    }
    const int ty = static_cast<int>(pf >> tw_shift);
    const int tx = static_cast<int>(pf & ((1u << tw_shift) - 1u));

    const int src_H = (kMode == 2) ? 192 : (out_H >> (kMode == 1 ? 1 : 0));
    const int src_W = (kMode == 2) ? 192 : (out_W >> (kMode == 1 ? 1 : 0));
    const __half* src_ic = src + (static_cast<size_t>(ic) * B + b) * (static_cast<size_t>(src_H) * src_W);

    const __half* rows[4];
    int iw_idx[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ih = (ty << 1) - 1 + r;
        if (ih >= 0 && ih < out_H) {
            int sy = ih;
            if constexpr (kMode == 1) sy = ih >> 1;
            else if constexpr (kMode == 2) sy = (ih >> 2) * 3 + (((ih & 3) + 1) >> 1);
            rows[r] = src_ic + sy * src_W;
        } else {
            rows[r] = nullptr;
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int iw = (tx << 1) - 1 + c;
        if (iw >= 0 && iw < out_W) {
            int sx = iw;
            if constexpr (kMode == 1) sx = iw >> 1;
            else if constexpr (kMode == 2) sx = (iw >> 2) * 3 + (((iw & 3) + 1) >> 1);
            iw_idx[c] = sx;
        } else {
            iw_idx[c] = -1;
        }
    }

    float d[4][4];
    if constexpr (kMode == 0) {
        const int x_base = (tx << 1) - 1;
        const bool interior_x = (x_base >= 0 && x_base + 3 < out_W);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __half* row = rows[r];
            if (row == nullptr) {
                d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;
            } else if (interior_x) {
                d[r][0] = __half2float(row[x_base]);
                const __half2 mid = *reinterpret_cast<const __half2*>(row + x_base + 1);
                d[r][1] = __low2float(mid);
                d[r][2] = __high2float(mid);
                d[r][3] = __half2float(row[x_base + 3]);
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    d[r][c] = (iw_idx[c] >= 0) ? __half2float(row[iw_idx[c]]) : 0.0f;
                }
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __half* row = rows[r];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                d[r][c] = (row != nullptr && iw_idx[c] >= 0) ? __half2float(row[iw_idx[c]]) : 0.0f;
            }
        }
    }

    float v[4][4];
    wino_btdb_4x4(d, v);

    const size_t chan_off = static_cast<size_t>(ic) * p_tile + p_local;
    const size_t freq_stride = static_cast<size_t>(I) * p_tile;
    #pragma unroll
    for (int freq = 0; freq < 16; ++freq) {
        V[static_cast<size_t>(freq) * freq_stride + chan_off] = __float2half(v[freq >> 2][freq & 3]);
    }
}

template <bool kCollectStats = false>
static __global__ void winograd_out_2d_f16_kernel(
    const __half* __restrict__ M, const float* __restrict__ bias, const __half* __restrict__ sc,
    __half* __restrict__ out, int O, int out_H, int out_W, int tw_shift,
    int p_start, int p_tile, int act_mode, float slope,
    int B = 1, int p1_shift = 0,
    float* __restrict__ part_sum = nullptr, float* __restrict__ part_sq = nullptr,
    int total_p_blocks = 0, int p_block_off = 0) {
    (void)out_H;
    const int p_local = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int o = static_cast<int>(blockIdx.y);
    if (o >= O) return;

    float t_sum = 0.0f;
    float t_sq = 0.0f;
    if (p_local < p_tile) {
        const size_t chan_off = static_cast<size_t>(o) * p_tile + p_local;
        const size_t freq_stride = static_cast<size_t>(O) * p_tile;
        float m[4][4];
        #pragma unroll
        for (int freq = 0; freq < 16; ++freq) {
            m[freq >> 2][freq & 3] = __half2float(M[static_cast<size_t>(freq) * freq_stride + chan_off]);
        }

        float y[4];
        wino_atma_4x4(m, y);

        const float b = bias ? bias[o] : 0.0f;
        y[0] += b; y[1] += b; y[2] += b; y[3] += b;

        const uint32_t p = static_cast<uint32_t>(p_start + p_local);
        int batch_i = 0;
        uint32_t pf = p;
        if (B > 1) {
            batch_i = static_cast<int>(p >> p1_shift);
            pf = p & ((1u << p1_shift) - 1u);
        }
        const int ty = static_cast<int>(pf >> tw_shift);
        const int tx = static_cast<int>(pf & ((1u << tw_shift) - 1u));
        const size_t hw = static_cast<size_t>(out_H) * out_W;
        const size_t plane = static_cast<size_t>(o) * B + batch_i;

        if (sc != nullptr) {
            const __half* sc_o = sc + plane * hw;
            const __half2 s0 = reinterpret_cast<const __half2*>(sc_o + static_cast<size_t>(ty << 1) * out_W)[tx];
            const __half2 s1 = reinterpret_cast<const __half2*>(sc_o + static_cast<size_t>((ty << 1) + 1) * out_W)[tx];
            y[0] += __low2float(s0);
            y[1] += __high2float(s0);
            y[2] += __low2float(s1);
            y[3] += __high2float(s1);
        }

        if (act_mode == 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = y[i] > 0.0f ? y[i] : 0.0f;
        } else if (act_mode == 2) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = y[i] > 0.0f ? y[i] : y[i] * slope;
        }

        const __half2 h0 = __halves2half2(__float2half(y[0]), __float2half(y[1]));
        const __half2 h1 = __halves2half2(__float2half(y[2]), __float2half(y[3]));
        __half* out_o = out + plane * hw;
        reinterpret_cast<__half2*>(out_o + static_cast<size_t>(ty << 1) * out_W)[tx] = h0;
        reinterpret_cast<__half2*>(out_o + static_cast<size_t>((ty << 1) + 1) * out_W)[tx] = h1;

        if constexpr (kCollectStats) {
            const float v0 = __low2float(h0), v1 = __high2float(h0);
            const float v2 = __low2float(h1), v3 = __high2float(h1);
            t_sum = (v0 + v1) + (v2 + v3);
            t_sq = (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
        }
    }

    if constexpr (kCollectStats) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t_sum += __shfl_down(t_sum, off);
            t_sq += __shfl_down(t_sq, off);
        }
        __shared__ float s_sum[8];
        __shared__ float s_sq[8];
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int wid = tid >> 5;
        if (lane == 0) {
            s_sum[wid] = t_sum;
            s_sq[wid] = t_sq;
        }
        __syncthreads();
        if (wid == 0) {
            float ws = (lane < 8) ? s_sum[lane] : 0.0f;
            float wq = (lane < 8) ? s_sq[lane] : 0.0f;
            ws += __shfl_down(ws, 4); wq += __shfl_down(wq, 4);
            ws += __shfl_down(ws, 2); wq += __shfl_down(wq, 2);
            ws += __shfl_down(ws, 1); wq += __shfl_down(wq, 1);
            if (lane == 0) {
                const int bidx = p_block_off + static_cast<int>(blockIdx.x);
                part_sum[static_cast<size_t>(o) * total_p_blocks + bidx] = ws;
                part_sq[static_cast<size_t>(o) * total_p_blocks + bidx] = wq;
            }
        }
    }
}

static __global__ void instnorm_finalize_f32_kernel(
    const float* __restrict__ part_sum, const float* __restrict__ part_sq,
    float* __restrict__ out_mean, float* __restrict__ out_inv_std,
    int C, int n_blocks, int HW) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= C) return;
    const int lane = static_cast<int>(threadIdx.x);
    float s = 0.0f, q = 0.0f;
    const float* ps = part_sum + static_cast<size_t>(c) * n_blocks;
    const float* pq = part_sq + static_cast<size_t>(c) * n_blocks;
    for (int i = lane; i < n_blocks; i += 32) {
        s += ps[i];
        q += pq[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down(s, off);
        q += __shfl_down(q, off);
    }
    if (lane == 0) {
        const float mean = s / static_cast<float>(HW);
        const float var = fmaxf(0.0f, q / static_cast<float>(HW) - mean * mean);
        out_mean[c] = mean;
        out_inv_std[c] = rsqrtf(var + 1e-5f);
    }
}

template <bool kOutputU8>
static __global__ void winograd_out_2d_ps_sigmoid_kernel(
    const __half* __restrict__ M, const float* __restrict__ bias,
    void* __restrict__ out_raw, int O, int out_H, int out_W, int tw_shift,
    int p_start, int p_tile, int B = 1, int p1_shift = 0) {
    const int p_local = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p_local >= p_tile) return;
    const int o = static_cast<int>(blockIdx.y);
    if (o >= O) return;

    const size_t chan_off = static_cast<size_t>(o) * p_tile + p_local;
    const size_t freq_stride = static_cast<size_t>(O) * p_tile;
    float m[4][4];
    #pragma unroll
    for (int freq = 0; freq < 16; ++freq) {
        m[freq >> 2][freq & 3] = __half2float(M[static_cast<size_t>(freq) * freq_stride + chan_off]);
    }

    float y[4];
    wino_atma_4x4(m, y);

    const float b = bias ? bias[o] : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = y[i] + b;
        y[i] = 1.0f / (1.0f + exp2f(-v * 1.4426950408889634f));
    }

    const uint32_t p = static_cast<uint32_t>(p_start + p_local);
    int batch_i = 0;
    uint32_t pf = p;
    if (B > 1) {
        batch_i = static_cast<int>(p >> p1_shift);
        pf = p & ((1u << p1_shift) - 1u);
    }
    const int ty = static_cast<int>(pf >> tw_shift);
    const int tx = static_cast<int>(pf & ((1u << tw_shift) - 1u));

    const int rgb = o >> 2;
    const int ry = (o >> 1) & 1;
    const int rx = o & 1;
    const int oH = out_H << 1;
    const int oW = out_W << 1;
    const size_t plane_off = (static_cast<size_t>(batch_i) * 3 + rgb) * (static_cast<size_t>(oH) * oW);
    const size_t oy0 = static_cast<size_t>((ty << 2) + ry);
    const size_t oy1 = oy0 + 2;
    const size_t ox0 = static_cast<size_t>((tx << 2) + rx);
    const size_t ox1 = ox0 + 2;
    const size_t idx00 = plane_off + oy0 * oW + ox0;
    const size_t idx01 = plane_off + oy0 * oW + ox1;
    const size_t idx10 = plane_off + oy1 * oW + ox0;
    const size_t idx11 = plane_off + oy1 * oW + ox1;

    if constexpr (kOutputU8) {
        uint8_t* dst = static_cast<uint8_t*>(out_raw);
        auto to_u8 = [](float pv) -> uint8_t {
            const int q = __float2int_rn(pv * 255.0f);
            return static_cast<uint8_t>(q < 0 ? 0 : (q > 255 ? 255 : q));
        };
        dst[idx00] = to_u8(y[0]);
        dst[idx01] = to_u8(y[1]);
        dst[idx10] = to_u8(y[2]);
        dst[idx11] = to_u8(y[3]);
    } else {
        float* dst = static_cast<float*>(out_raw);
        dst[idx00] = y[0];
        dst[idx01] = y[1];
        dst[idx10] = y[2];
        dst[idx11] = y[3];
    }
}

template <bool kUpsampleX>
static __global__ void winograd_out_spade_gb_f16_kernel(
    const __half* __restrict__ M, const __half* __restrict__ x,
    const float* __restrict__ mean, const float* __restrict__ inv_std,
    const float* __restrict__ gb_bias, __half* __restrict__ out,
    int C, int out_H, int out_W, int tw_shift, int p_start, int p_tile, int leaky_relu,
    int B = 1, int p1_shift = 0) {
    const int p_local = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (p_local >= p_tile) return;
    const int c = static_cast<int>(blockIdx.y);
    if (c >= C) return;

    const int O2 = 2 * C;
    const size_t freq_stride = static_cast<size_t>(O2) * p_tile;
    const size_t g_off = static_cast<size_t>(c) * p_tile + p_local;
    const size_t b_off = static_cast<size_t>(C + c) * p_tile + p_local;

    float mg[4][4], mb[4][4];
    #pragma unroll
    for (int freq = 0; freq < 16; ++freq) {
        const size_t fbase = static_cast<size_t>(freq) * freq_stride;
        mg[freq >> 2][freq & 3] = __half2float(M[fbase + g_off]);
        mb[freq >> 2][freq & 3] = __half2float(M[fbase + b_off]);
    }
    float yg[4], yb[4];
    wino_atma_4x4(mg, yg);
    wino_atma_4x4(mb, yb);

    const uint32_t p = static_cast<uint32_t>(p_start + p_local);
    int batch_i = 0;
    uint32_t pf = p;
    if (B > 1) {
        batch_i = static_cast<int>(p >> p1_shift);
        pf = p & ((1u << p1_shift) - 1u);
    }
    const int ty = static_cast<int>(pf >> tw_shift);
    const int tx = static_cast<int>(pf & ((1u << tw_shift) - 1u));
    const size_t hw = static_cast<size_t>(out_H) * out_W;
    const size_t plane = static_cast<size_t>(c) * B + batch_i;

    const float mean_c = mean[plane];
    const float inv_c = inv_std[plane];
    const float bg = gb_bias[c];
    const float bb = gb_bias[C + c];

    float ov[4];
    if constexpr (kUpsampleX) {
        const size_t half_hw = static_cast<size_t>(out_H >> 1) * (out_W >> 1);
        const float xv = __half2float(x[plane * half_hw + pf]);
        const float nx = (xv - mean_c) * inv_c;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = nx * (1.0f + yg[i] + bg) + (yb[i] + bb);
            if (leaky_relu && v < 0.0f) v *= 0.2f;
            ov[i] = v;
        }
    } else {
        const __half* x_c = x + plane * hw;
        const __half2 x0 = reinterpret_cast<const __half2*>(x_c + static_cast<size_t>(ty << 1) * out_W)[tx];
        const __half2 x1 = reinterpret_cast<const __half2*>(x_c + static_cast<size_t>((ty << 1) + 1) * out_W)[tx];
        const float xv[4] = {__low2float(x0), __high2float(x0), __low2float(x1), __high2float(x1)};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float nx = (xv[i] - mean_c) * inv_c;
            float v = nx * (1.0f + yg[i] + bg) + (yb[i] + bb);
            if (leaky_relu && v < 0.0f) v *= 0.2f;
            ov[i] = v;
        }
    }

    __half* out_c = out + plane * hw;
    reinterpret_cast<__half2*>(out_c + static_cast<size_t>(ty << 1) * out_W)[tx] =
        __halves2half2(__float2half(ov[0]), __float2half(ov[1]));
    reinterpret_cast<__half2*>(out_c + static_cast<size_t>((ty << 1) + 1) * out_W)[tx] =
        __halves2half2(__float2half(ov[2]), __float2half(ov[3]));
}

template <int kUpsampleHW>
static __global__ void winograd_in_3d_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ V,
    int I, int D, int out_H, int out_W, int tw_shift,
    int p_start, int p_tile, int p_tile_shift,
    int B = 1, int b_shift = 0) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int bp_tile = p_tile << b_shift;
    const int ld_in = D * bp_tile;
    if (idx >= ld_in) return;
    const int ic = static_cast<int>(blockIdx.y);
    if (ic >= I) return;

    const size_t chan_off = static_cast<size_t>(ic) * ld_in + idx;
    const size_t freq_stride = static_cast<size_t>(I) * ld_in;

    const int bp_shift = b_shift + p_tile_shift;
    const int id = idx >> bp_shift;
    const int rem = idx & ((1 << bp_shift) - 1);
    const int b = (B > 1) ? (rem >> p_tile_shift) : 0;
    const int p_local = rem & (p_tile - 1);
    const uint32_t p = static_cast<uint32_t>(p_start + p_local);
    const int ty = static_cast<int>(p >> tw_shift);
    const int tx = static_cast<int>(p & ((1u << tw_shift) - 1u));

    const int src_H = out_H >> kUpsampleHW;
    const int src_W = out_W >> kUpsampleHW;
    const __half* src_slice = src + ((static_cast<size_t>(ic) * B + b) * D + id) * (static_cast<size_t>(src_H) * src_W);

    const __half* rows[4];
    int iw_idx[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ih = (ty << 1) - 1 + r;
        rows[r] = (ih >= 0 && ih < out_H) ? (src_slice + (ih >> kUpsampleHW) * src_W) : nullptr;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int iw = (tx << 1) - 1 + c;
        iw_idx[c] = (iw >= 0 && iw < out_W) ? (iw >> kUpsampleHW) : -1;
    }

    float d[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const __half* row = rows[r];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            d[r][c] = (row != nullptr && iw_idx[c] >= 0) ? __half2float(row[iw_idx[c]]) : 0.0f;
        }
    }

    float v[4][4];
    wino_btdb_4x4(d, v);

    #pragma unroll
    for (int freq = 0; freq < 16; ++freq) {
        V[static_cast<size_t>(freq) * freq_stride + chan_off] = __float2half(v[freq >> 2][freq & 3]);
    }
}

template <bool kFuseAvgPool>
static __global__ void winograd_out_3d_f16_kernel(
    const __half* __restrict__ M, const float* __restrict__ bias,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_shift,
    __half* __restrict__ out, int O, int D, int out_H, int out_W, int tw_shift,
    int p_start, int p_tile, int p_tile_shift, int act_mode, float slope,
    int B = 1, int b_shift = 0) {
    const int bp_tile = p_tile << b_shift;
    const int ld_out = D * bp_tile;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= ld_out) return;
    const int o = static_cast<int>(blockIdx.y);
    if (o >= O) return;

    const size_t chan_off = static_cast<size_t>(o) * ld_out + idx;
    const size_t freq_stride = static_cast<size_t>(O) * ld_out;
    float m[4][4];
    #pragma unroll
    for (int freq = 0; freq < 16; ++freq) {
        m[freq >> 2][freq & 3] = __half2float(M[static_cast<size_t>(freq) * freq_stride + chan_off]);
    }

    float y[4];
    wino_atma_4x4(m, y);

    const float b = bias ? bias[o] : 0.0f;
    if (bn_scale != nullptr) {
        const float sc = bn_scale[o];
        const float sh = bn_shift[o];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = (y[i] + b) * sc + sh;
            if (act_mode == 1) v = v > 0.0f ? v : 0.0f;
            else if (act_mode == 2) v = v > 0.0f ? v : v * slope;
            y[i] = v;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = y[i] + b;
            if (act_mode == 1) v = v > 0.0f ? v : 0.0f;
            else if (act_mode == 2) v = v > 0.0f ? v : v * slope;
            y[i] = v;
        }
    }

    const int bp_shift = b_shift + p_tile_shift;
    const int od = idx >> bp_shift;
    const int rem = idx & ((1 << bp_shift) - 1);
    const int batch_i = (B > 1) ? (rem >> p_tile_shift) : 0;
    const int p_local = rem & (p_tile - 1);
    const uint32_t p = static_cast<uint32_t>(p_start + p_local);

    if constexpr (kFuseAvgPool) {
        const size_t pool_hw = static_cast<size_t>(out_H >> 1) * (out_W >> 1);
        out[((static_cast<size_t>(o) * B + batch_i) * D + od) * pool_hw + p] =
            __float2half(0.25f * (y[0] + y[1] + y[2] + y[3]));
    } else {
        const int ty = static_cast<int>(p >> tw_shift);
        const int tx = static_cast<int>(p & ((1u << tw_shift) - 1u));
        __half* out_slice = out + ((static_cast<size_t>(o) * B + batch_i) * D + od) * (static_cast<size_t>(out_H) * out_W);
        reinterpret_cast<__half2*>(out_slice + static_cast<size_t>(ty << 1) * out_W)[tx] =
            __halves2half2(__float2half(y[0]), __float2half(y[1]));
        reinterpret_cast<__half2*>(out_slice + static_cast<size_t>((ty << 1) + 1) * out_W)[tx] =
            __halves2half2(__float2half(y[2]), __float2half(y[3]));
    }
}

// -----------------------------------------------------------------------------
// Wave32 32x32 2D R2C/C2R FFT for 7x7x7 mask Conv3D + Factored 64x64 combines
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void fft32_wave_f32(float& re, float& im, int lane, bool inverse) {
    const float sign = inverse ? 1.0f : -1.0f;
    constexpr float kTwoPiOver32 = 0.19634954084936207f;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int half = 16 >> step;
        const float p_re = __shfl_xor(re, half, 32);
        const float p_im = __shfl_xor(im, half, 32);
        const bool hi = (lane & half) != 0;
        if (!hi) {
            re += p_re;
            im += p_im;
        } else {
            const float dr = p_re - re;
            const float di = p_im - im;
            const int tw_k = (lane & (half - 1)) << step;
            float wr = 1.0f, wi = 0.0f;
            if (tw_k != 0) {
                __sincosf(sign * kTwoPiOver32 * static_cast<float>(tw_k), &wi, &wr);
            }
            re = dr * wr - di * wi;
            im = dr * wi + di * wr;
        }
    }
}

// Input [142, B, 16, 64, 64] -> [544, B, 144, cur_I] complex _Float16 (scaled by 1/4)
// Stores only the 16 valid depth slices (d_pad 3..18 -> id 0..15, 16*9=144 tiles).
static __global__ void __launch_bounds__(128) fft32_2d_r2c_mask_in_f16_kernel(
    const __half* __restrict__ src, _Float16* __restrict__ X_re, _Float16* __restrict__ X_im,
    int ic_start, int cur_I, int I_total, int B = 1) {
    constexpr int t_off[3] = {0, 22, 38};
    const int id = static_cast<int>(blockIdx.x) / 9;
    const int tile = static_cast<int>(blockIdx.x) - id * 9;
    const int ic_l = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int ic = ic_start + ic_l;
    const int tid = static_cast<int>(threadIdx.x);

    const size_t col_off = static_cast<size_t>(blockIdx.x) * cur_I + ic_l;
    const size_t x_b_off = static_cast<size_t>(b) * (144ull * cur_I);
    const size_t freq_stride = static_cast<size_t>(B) * (144ull * cur_I);

    if (ic >= I_total) {
        const _Float16 z = static_cast<_Float16>(0.0f);
        for (int freq = tid; freq < 544; freq += 128) {
            const size_t idx = static_cast<size_t>(freq) * freq_stride + x_b_off + col_off;
            X_re[idx] = z;
            X_im[idx] = z;
        }
        return;
    }

    const int ty = tile / 3;
    const int tx = tile - ty * 3;
    const int y0 = t_off[ty] - 3;
    const int x0 = t_off[tx] - 3;
    const __half* src_slice = src + ((static_cast<size_t>(ic) * B + b) * 16 + id) * 4096;

    __shared__ float s_re[32][33];
    __shared__ float s_im[32][33];

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bitrev_k = static_cast<int>(__brev(static_cast<unsigned int>(lane)) >> 27);
    const int ix = x0 + lane;
    const bool x_ok = (ix >= 0 && ix < 64);

    // Row FFT (32 rows / 4 warps = 8 passes)
    #pragma unroll
    for (int r_blk = 0; r_blk < 32; r_blk += 4) {
        const int row = r_blk + wid;
        const int iy = y0 + row;
        float re = (x_ok && iy >= 0 && iy < 64) ? (__half2float(src_slice[iy * 64 + ix]) * 0.25f) : 0.0f;
        float im = 0.0f;
        fft32_wave_f32(re, im, lane, false);
        s_re[bitrev_k][row] = re;
        s_im[bitrev_k][row] = im;
    }
    __syncthreads();

    // Column FFT over columns 0..16 (17 columns across 4 warps)
    for (int col = wid; col < 17; col += 4) {
        float re = s_re[col][lane];
        float im = s_im[col][lane];
        fft32_wave_f32(re, im, lane, false);
        const int freq = bitrev_k * 17 + col;
        const size_t dst_idx = static_cast<size_t>(freq) * freq_stride + x_b_off + col_off;
        X_re[dst_idx] = static_cast<_Float16>(re);
        X_im[dst_idx] = static_cast<_Float16>(im);
    }
}

// Fused Wave32 WMMA complex matmul + kd=0..6 accumulation into F32 Y_re/Y_im [544, B, 22, 144]
// Reads only valid depth slices X [544, B, 144, 48] and skips zero-padded kd bounds.
template <int kB>
static __global__ void __launch_bounds__(32) fft32_complex_accum_wmma_kernel(
    const _Float16* __restrict__ X_re,  // [544, B, 144, 48]
    const _Float16* __restrict__ X_im,  // [544, B, 144, 48]
    const _Float16* __restrict__ W_re,  // [544, 7, 3, 32, 16]
    const _Float16* __restrict__ W_im,  // [544, 7, 3, 32, 16]
    float* __restrict__ Y_re,           // [544, B, 22, 144]
    float* __restrict__ Y_im,           // [544, B, 22, 144]
    int chunk, int B = 1) {
    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int freq = static_cast<int>(blockIdx.y);
    const int b_base = static_cast<int>(blockIdx.z) * kB;
    const int lane = static_cast<int>(threadIdx.x);
    const int m = lane & 15;
    const int n = lane & 15;
    const int half_id = lane >> 4;

    const _Float16* x_re_f[kB];
    const _Float16* x_im_f[kB];
    #pragma unroll
    for (int bi = 0; bi < kB; ++bi) {
        const size_t x_off = (static_cast<size_t>(freq) * B + b_base + bi) * (144 * 48);
        x_re_f[bi] = X_re + x_off;
        x_im_f[bi] = X_im + x_off;
    }
    const _Float16* w_re_f = W_re + static_cast<size_t>(freq) * (7 * 3 * 32 * 16);
    const _Float16* w_im_f = W_im + static_cast<size_t>(freq) * (7 * 3 * 32 * 16);

    f32x8 acc_re0[kB];
    f32x8 acc_re1[kB];
    f32x8 acc_im0[kB];
    f32x8 acc_im1[kB];
    #pragma unroll
    for (int bi = 0; bi < kB; ++bi) {
        acc_re0[bi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_re1[bi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_im0[bi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_im1[bi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const f16x16 zero16 = {};
    #pragma unroll
    for (int kd = 0; kd < 7; ++kd) {
        // Uniform skip if entire 16-row block [n0..n0+15] is outside valid [0..143]
        const int base_col = n0 + (kd - 3) * 9;
        if (base_col + 15 < 0 || base_col >= 144) continue;
        const int col_m = base_col + m;
        const bool valid_m = (col_m >= 0 && col_m < 144);
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            const size_t w_off = static_cast<size_t>(kd * 3 + kb) * (32 * 16);
            const f16x16 bre0 = *reinterpret_cast<const f16x16*>(w_re_f + w_off + n * 16);
            const f16x16 bre1 = *reinterpret_cast<const f16x16*>(w_re_f + w_off + (16 + n) * 16);
            const f16x16 bim0 = *reinterpret_cast<const f16x16*>(w_im_f + w_off + n * 16);
            const f16x16 bim1 = *reinterpret_cast<const f16x16*>(w_im_f + w_off + (16 + n) * 16);

            #pragma unroll
            for (int bi = 0; bi < kB; ++bi) {
                const f16x16 a_re = valid_m ? *reinterpret_cast<const f16x16*>(x_re_f[bi] + col_m * 48 + kb * 16) : zero16;
                const f16x16 a_im = valid_m ? *reinterpret_cast<const f16x16*>(x_im_f[bi] + col_m * 48 + kb * 16) : zero16;
                const f16x16 neg_a_im = -a_im;

                acc_re0[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_re, bre0, acc_re0[bi]);
                acc_re0[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(neg_a_im, bim0, acc_re0[bi]);
                acc_re1[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_re, bre1, acc_re1[bi]);
                acc_re1[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(neg_a_im, bim1, acc_re1[bi]);

                acc_im0[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_re, bim0, acc_im0[bi]);
                acc_im0[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_im, bre0, acc_im0[bi]);
                acc_im1[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_re, bim1, acc_im1[bi]);
                acc_im1[bi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_im, bre1, acc_im1[bi]);
            }
        }
    }

    const size_t y0_base = static_cast<size_t>(n) * 144 + n0 + half_id;
    const size_t y1_base = static_cast<size_t>(16 + n) * 144 + n0 + half_id;
    #pragma unroll
    for (int bi = 0; bi < kB; ++bi) {
        const size_t y_off = (static_cast<size_t>(freq) * B + b_base + bi) * (22 * 144);
        float* y_re_f = Y_re + y_off;
        float* y_im_f = Y_im + y_off;
        if (chunk == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                y_re_f[y0_base + r * 2] = acc_re0[bi][r];
                y_im_f[y0_base + r * 2] = acc_im0[bi][r];
            }
            if (16 + n < 22) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    y_re_f[y1_base + r * 2] = acc_re1[bi][r];
                    y_im_f[y1_base + r * 2] = acc_im1[bi][r];
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                y_re_f[y0_base + r * 2] += acc_re0[bi][r];
                y_im_f[y0_base + r * 2] += acc_im0[bi][r];
            }
            if (16 + n < 22) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    y_re_f[y1_base + r * 2] += acc_re1[bi][r];
                    y_im_f[y1_base + r * 2] += acc_im1[bi][r];
                }
            }
        }
    }
}

// Output [544, B, 22, 16*9] complex F32 -> [22, B, 16, 64, 64] F16 + bias
static __global__ void __launch_bounds__(128) fft32_2d_c2r_mask_out_f16_kernel(
    const float* __restrict__ Y_re, const float* __restrict__ Y_im,
    const float* __restrict__ bias, __half* __restrict__ dst, int B = 1) {
    constexpr int t_off[3] = {0, 22, 38};
    constexpr int lo_bound[3] = {0, 22, 44};
    constexpr int hi_bound[3] = {22, 44, 64};

    const int od = static_cast<int>(blockIdx.x) / 9;
    const int tile = static_cast<int>(blockIdx.x) - od * 9;
    const int o = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bitrev_k = static_cast<int>(__brev(static_cast<unsigned int>(lane)) >> 27);

    const size_t col_off = static_cast<size_t>(o) * 144 + blockIdx.x;
    const size_t y_b_off = static_cast<size_t>(b) * (22ull * 144);
    const size_t freq_stride = static_cast<size_t>(B) * (22ull * 144);

    __shared__ float s_re[32][33];
    __shared__ float s_im[32][33];

    // Load 544 half-spectrum bins + populate full 32x32 Hermitian spectrum in s_re/s_im
    for (int idx = tid; idx < 544; idx += 128) {
        const int row = idx / 17;
        const int col = idx - row * 17;
        const size_t src_i = static_cast<size_t>(idx) * freq_stride + y_b_off + col_off;
        const float re = Y_re[src_i];
        const float im = Y_im[src_i];
        s_re[col][row] = re;
        s_im[col][row] = im;
        if (col >= 1 && col <= 15) {
            const int row_c = (32 - row) & 31;
            const int col_c = 32 - col;
            s_re[col_c][row_c] = re;
            s_im[col_c][row_c] = -im;
        }
    }
    __syncthreads();

    // Inverse Column FFT (all 32 columns / 4 warps = 8 passes)
    #pragma unroll
    for (int c_blk = 0; c_blk < 32; c_blk += 4) {
        const int col = c_blk + wid;
        float re = s_re[col][lane];
        float im = s_im[col][lane];
        fft32_wave_f32(re, im, lane, true);
        s_re[col][bitrev_k] = re;
        s_im[col][bitrev_k] = im;
    }
    __syncthreads();

    // Inverse Row FFT (32 rows / 4 warps = 8 passes) + coalesced non-overlapping tile write
    const int ty = tile / 3;
    const int tx = tile - ty * 3;
    const int y_lo = lo_bound[ty], y_hi = hi_bound[ty], y_org = t_off[ty];
    const int x_lo = lo_bound[tx], x_hi = hi_bound[tx], x_org = t_off[tx];
    const float b_o = bias ? bias[o] : 0.0f;
    __half* dst_slice = dst + ((static_cast<size_t>(o) * B + b) * 16 + od) * 4096;

    #pragma unroll
    for (int r_blk = 0; r_blk < 32; r_blk += 4) {
        const int row = r_blk + wid;
        float re = s_re[lane][row];
        float im = s_im[lane][row];
        fft32_wave_f32(re, im, lane, true);
        const int oy = y_org + row;
        const int ox = x_org + bitrev_k;
        if (oy >= y_lo && oy < y_hi && ox >= x_lo && ox < x_hi) {
            dst_slice[oy * 64 + ox] = __float2half(re + b_o);
        }
    }
}

// Factored 3x3 2x-upsampled combine: P [O, 9, B, 64, 64] -> out [O, B, 128, 128] + bias + ReLU
static __global__ void factored_3x3_up2x_combine_f16_kernel(
    const __half* __restrict__ P, const float* __restrict__ bias,
    __half* __restrict__ out, int O, int B = 1) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= 4096) return;
    const int o = static_cast<int>(blockIdx.y);
    if (o >= O) return;
    const int b_idx = static_cast<int>(blockIdx.z);
    if (b_idx >= B) return;

    const int y = idx >> 6;
    const int x = idx & 63;
    const float b = bias ? bias[o] : 0.0f;
    __half* out_o = out + (static_cast<size_t>(o) * B + b_idx) * 16384;

    const int iy_0[3] = {y - 1, y, y};
    const int iy_1[3] = {y, y, y + 1};
    const int ix_0[3] = {x - 1, x, x};
    const int ix_1[3] = {x, x, x + 1};

    float s00 = b, s01 = b, s10 = b, s11 = b;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const int y0 = iy_0[kh], y1 = iy_1[kh];
        const bool y0_ok = (y0 >= 0);
        const bool y1_ok = (y1 < 64);
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const __half* Pk = P + (static_cast<size_t>(o * 9 + kh * 3 + kw) * B + b_idx) * 4096;
            const int x0 = ix_0[kw], x1 = ix_1[kw];
            const bool x0_ok = (x0 >= 0);
            const bool x1_ok = (x1 < 64);
            if (y0_ok && x0_ok) s00 += __half2float(Pk[y0 * 64 + x0]);
            if (y0_ok && x1_ok) s01 += __half2float(Pk[y0 * 64 + x1]);
            if (y1_ok && x0_ok) s10 += __half2float(Pk[y1 * 64 + x0]);
            if (y1_ok && x1_ok) s11 += __half2float(Pk[y1 * 64 + x1]);
        }
    }
    s00 = s00 > 0.0f ? s00 : 0.0f;
    s01 = s01 > 0.0f ? s01 : 0.0f;
    s10 = s10 > 0.0f ? s10 : 0.0f;
    s11 = s11 > 0.0f ? s11 : 0.0f;

    reinterpret_cast<__half2*>(out_o + (y << 1) * 128)[x] = __halves2half2(__float2half(s00), __float2half(s01));
    reinterpret_cast<__half2*>(out_o + ((y << 1) + 1) * 128)[x] = __halves2half2(__float2half(s10), __float2half(s11));
}

// Factored 3x3 4x-upsampled compact combine: P [O, 9, B, 64, 64] -> out [O, B, 192, 192] + bias + ReLU
static __global__ void factored_3x3_up4x_to192_combine_f16_kernel(
    const __half* __restrict__ P, const float* __restrict__ bias,
    __half* __restrict__ out_192, int O, int B = 1) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= 4096) return;
    const int o = static_cast<int>(blockIdx.y);
    if (o >= O) return;
    const int b_idx = static_cast<int>(blockIdx.z);
    if (b_idx >= B) return;

    const int y = idx >> 6;
    const int x = idx & 63;
    const float b = bias ? bias[o] : 0.0f;
    __half* out_o = out_192 + (static_cast<size_t>(o) * B + b_idx) * 36864;

    float acc[3][3];
    #pragma unroll
    for (int ry = 0; ry < 3; ++ry)
        #pragma unroll
        for (int rx = 0; rx < 3; ++rx)
            acc[ry][rx] = b;

    const int y_opts[3] = {y - 1, y, y + 1};
    const int x_opts[3] = {x - 1, x, x + 1};

    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const __half* Pk = P + (static_cast<size_t>(o * 9 + kh * 3 + kw) * B + b_idx) * 4096;
            const int yi[3] = {kh == 0 ? y_opts[0] : y_opts[1], y_opts[1], kh == 2 ? y_opts[2] : y_opts[1]};
            const int xi[3] = {kw == 0 ? x_opts[0] : x_opts[1], x_opts[1], kw == 2 ? x_opts[2] : x_opts[1]};

            const float vc = __half2float(Pk[y * 64 + x]);
            const float vyr = (kh == 0) ? ((y > 0) ? __half2float(Pk[(y - 1) * 64 + x]) : 0.0f)
                            : (kh == 2) ? ((y < 63) ? __half2float(Pk[(y + 1) * 64 + x]) : 0.0f) : vc;
            const float vxc = (kw == 0) ? ((x > 0) ? __half2float(Pk[y * 64 + (x - 1)]) : 0.0f)
                            : (kw == 2) ? ((x < 63) ? __half2float(Pk[y * 64 + (x + 1)]) : 0.0f) : vc;
            const float vcor = (yi[0] != y && xi[0] != x) ? ((yi[0] >= 0 && xi[0] >= 0) ? __half2float(Pk[yi[0] * 64 + xi[0]]) : 0.0f)
                             : (yi[0] != y && xi[2] != x) ? ((yi[0] >= 0 && xi[2] < 64) ? __half2float(Pk[yi[0] * 64 + xi[2]]) : 0.0f)
                             : (yi[2] != y && xi[0] != x) ? ((yi[2] < 64 && xi[0] >= 0) ? __half2float(Pk[yi[2] * 64 + xi[0]]) : 0.0f)
                             : (yi[2] != y && xi[2] != x) ? ((yi[2] < 64 && xi[2] < 64) ? __half2float(Pk[yi[2] * 64 + xi[2]]) : 0.0f)
                             : 0.0f;

            #pragma unroll
            for (int ry = 0; ry < 3; ++ry) {
                const bool yd = (yi[ry] != y);
                #pragma unroll
                for (int rx = 0; rx < 3; ++rx) {
                    const bool xd = (xi[rx] != x);
                    acc[ry][rx] += yd ? (xd ? vcor : vyr) : (xd ? vxc : vc);
                }
            }
        }
    }

    const int oy_base = y * 3;
    const int ox_base = x * 3;
    #pragma unroll
    for (int ry = 0; ry < 3; ++ry) {
        __half* dst_row = out_o + static_cast<size_t>(oy_base + ry) * 192 + ox_base;
        #pragma unroll
        for (int rx = 0; rx < 3; ++rx) {
            const float v = acc[ry][rx] > 0.0f ? acc[ry][rx] : 0.0f;
            dst_row[rx] = __float2half(v);
        }
    }
}

    // GPU affine paste-back compositor matching prep.rs composite_frame_impl bit-for-bit
    static __global__ void composite_paste_back_u8_kernel(
        const uint8_t* __restrict__ rendered_u8,  // [3, 512, 512]
        const uint8_t* __restrict__ bg_rgb24,     // [H, W, 3]
        const float* __restrict__ mask,           // [H, W]
        const int64_t* __restrict__ delta_x,      // [W]
        const int64_t* __restrict__ delta_y,      // [W]
        const int64_t* __restrict__ row_x_arr,    // [H]
        const int64_t* __restrict__ row_y_arr,    // [H]
        uint8_t* __restrict__ out_rgb24,          // [H, W, 3]
        int W, int H) {
        const int x = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
        const int y = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
        if (x >= W || y >= H) return;
        const size_t i = static_cast<size_t>(y) * W + x;
        const float alpha = mask[i];
        const size_t rgb_i = i * 3;
        if (alpha == 0.0f) {
            out_rgb24[rgb_i + 0] = bg_rgb24[rgb_i + 0];
            out_rgb24[rgb_i + 1] = bg_rgb24[rgb_i + 1];
            out_rgb24[rgb_i + 2] = bg_rgb24[rgb_i + 2];
            return;
        }
        const int64_t xx = row_x_arr[y] + delta_x[x];
        const int64_t yy = row_y_arr[y] + delta_y[x];
        const int x0 = static_cast<int>(xx >= 0 ? (xx / 1024) : -((1023 - xx) / 1024));
        const int y0 = static_cast<int>(yy >= 0 ? (yy / 1024) : -((1023 - yy) / 1024));
        const float wx = static_cast<float>((xx - static_cast<int64_t>(x0) * 1024) / 32) * (1.0f / 32.0f);
        const float wy = static_cast<float>((yy - static_cast<int64_t>(y0) * 1024) / 32) * (1.0f / 32.0f);
        const float w00 = (1.0f - wx) * (1.0f - wy);
        const float w10 = wx * (1.0f - wy);
        const float w01 = (1.0f - wx) * wy;
        const float w11 = wx * wy;
        const bool interior = (x0 >= 0 && x0 + 1 < 512 && y0 >= 0 && y0 + 1 < 512);
        constexpr size_t kPlane = 512ull * 512ull;
        const float inv_a = 1.0f - alpha;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = 0.0f;
            const uint8_t* plane = rendered_u8 + static_cast<size_t>(c) * kPlane;
            if (interior) {
                const size_t p00 = static_cast<size_t>(y0) * 512 + x0;
                val = static_cast<float>(plane[p00]) * w00 +
                      static_cast<float>(plane[p00 + 1]) * w10 +
                      static_cast<float>(plane[p00 + 512]) * w01 +
                      static_cast<float>(plane[p00 + 513]) * w11;
            } else {
                #pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    const int iy = y0 + dy;
                    if (iy < 0 || iy >= 512) continue;
                    const float wy_i = dy ? wy : (1.0f - wy);
                    #pragma unroll
                    for (int dx = 0; dx < 2; ++dx) {
                        const int ix = x0 + dx;
                        if (ix < 0 || ix >= 512) continue;
                        const float wx_i = dx ? wx : (1.0f - wx);
                        val += static_cast<float>(plane[static_cast<size_t>(iy) * 512 + ix]) * (wx_i * wy_i);
                    }
                }
            }
            const float blended = alpha * val + inv_a * static_cast<float>(bg_rgb24[rgb_i + c]);
            const float clamped = blended < 0.0f ? 0.0f : (blended > 255.0f ? 255.0f : blended);
            out_rgb24[rgb_i + c] = static_cast<uint8_t>(clamped);
        }
    }

}  // namespace dittoc
