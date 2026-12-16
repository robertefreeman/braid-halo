#include "halo_ditto.h"
#include "ditto_common.h"
#include "ditto_lp_kernels.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kVoxels = 16 * 64 * 64;          // 65,536
constexpr size_t kColScratchElems = 14u << 20; // 14M F16 = 28 MiB reusable im2col scratch
constexpr size_t kArenaBytes = 96u << 20;      // 96 MiB shared warp/decoder arena

struct RenderCtx {
    int B = 1;
    __half* col = nullptr;
    size_t col_elems = 0;
    __half* warp_out = nullptr;
    float* sparse = nullptr;
    float* deform = nullptr;
    __half* skip_concat[5] = {};
    __half* skip[5] = {};
    __half* hg_a = nullptr;
    __half* hg_b = nullptr;
    __half* mask = nullptr;
    float* fft_y_re = nullptr;
    float* fft_y_im = nullptr;
    float* occ_f32 = nullptr;
    __half* occ = nullptr;
    __half* warp_tmp = nullptr;
    __half* dec_a = nullptr;
    __half* dec_b = nullptr;
    __half* sp_g = nullptr;
    __half* sp_h_mid = nullptr;
    __half* dec_c_mid = nullptr;
    float* out_rgb = nullptr;
    uint8_t* out_rgb_u8 = nullptr;
};

inline dim3 grid_for(size_t n, int block = 256) {
    const size_t blocks = (n + block - 1) / block;
    return dim3(static_cast<unsigned int>(blocks > 65535 ? 65535 : (blocks == 0 ? 1 : blocks)));
}

inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((1 << s) < v) ++s;
    return s;
}

struct Conv2dWeights {
    const __half* w = nullptr;
    const float* b = nullptr;
    const float* bn_scale = nullptr;
    const float* bn_shift = nullptr;
    int O = 0, I = 0, kH = 0, kW = 0, padH = 0, padW = 0, stride = 1;
};

struct Conv3dWeights {
    const __half* w = nullptr;
    const float* b = nullptr;
    const float* bn_scale = nullptr;
    const float* bn_shift = nullptr;
    int O = 0, I = 0, kD = 0, kH = 0, kW = 0, padD = 0, padH = 0, padW = 0;
};

struct Wino2dWeights {
    const __half* u_w = nullptr;  // [16, O, I] F16
    const float* b = nullptr;
    int O = 0, I = 0;
};

struct Wino3dWeights {
    const __half* u_w[3] = {};    // kd=0,1,2 each [16, O, I] F16
    const float* b = nullptr;
    const float* bn_scale = nullptr;
    const float* bn_shift = nullptr;
    int O = 0, I = 0;
};

struct Factored3x3Weights {
    const __half* w = nullptr;  // [O * 9, I] F16
    const float* b = nullptr;   // [O] F32
    int O = 0, I = 0;
};

struct SpadeNormWeights {
    Wino2dWeights gb;  // concatenated [gamma, beta]: O = 2*C, I = 128, 3x3
};

struct SpadeBlockWeights {
    bool has_shortcut = false;
    SpadeNormWeights norm_0, norm_1, norm_s;
    Wino2dWeights conv_0, conv_1;
    Conv2dWeights conv_s;
};

struct ResBlock3dWeights {
    const float* n1_scale = nullptr;
    const float* n1_shift = nullptr;
    const float* n2_scale = nullptr;
    const float* n2_shift = nullptr;
    Conv3dWeights conv1, conv2;
};

struct MotionLinearW {
    const __half* w = nullptr;
    const float* b = nullptr;
    int out = 0, in = 0;
};

struct MotionLnW {
    const float* w = nullptr;
    const float* b = nullptr;
};

struct MotionBlockW {
    const __half* dw_w = nullptr;
    const float* dw_b = nullptr;
    MotionLnW norm;
    MotionLinearW pw1, pw2;
    const float* grn_gamma = nullptr;
    const float* grn_beta = nullptr;
    const float* v1_gamma = nullptr;
};

struct ConvNeXtW {
    Conv2dWeights down0_conv;
    MotionLnW down0_ln;
    MotionLnW down_ln[3];
    Conv2dWeights down_conv[3];
    std::vector<MotionBlockW> stages[4];
    MotionLnW norm;
};

}  // namespace

struct HaloDittoRenderer {
    dittoc::Gemm gemm;
    dittoc::AllocMode alloc_mode = dittoc::parse_alloc_mode();
    hipStream_t stream = nullptr;
    hipStream_t occ_stream = nullptr;
    hipStream_t copy_stream = nullptr;
    hipEvent_t ev_hg_done = nullptr;
    hipEvent_t ev_occ_done = nullptr;
    hipEvent_t ev_comp_done[2] = {};
    hipEvent_t ev_d2h_done[2] = {};
    std::vector<void*> owned_weights;
    std::vector<void*> owned_coh_weights;
    std::vector<void*> owned_buffers;
    size_t scratch_bytes = 0;
    bool mask_fft_coh = false;

    // Graph capture state for B=1: [0]=F32, [1]=U8
    hipGraphExec_t graph_execs[2] = {};
    bool graph_warmed[2] = {};
    bool graph_ok[2] = {true, true};
    bool graph_enabled = std::getenv("DITTO_NO_GRAPH") == nullptr;
    bool profile = std::getenv("DITTO_PROFILE") != nullptr;

    // Weights: stitch
    const __half* stitch_w[4] = {};
    const float* stitch_b[4] = {};

    // Weights: warp
    Conv3dWeights warp_compress;
    Wino3dWeights hg_down_wino[4];
    Conv3dWeights hg_down_last;
    Conv3dWeights hg_up_first;
    Wino3dWeights hg_up_wino[4];  // l=1..4
    Wino3dWeights hg_dec_conv_wino;
    Conv3dWeights warp_mask;
    _Float16* d_mask_fft_re = nullptr;  // [3][544][7][3][32][16] _Float16 (~33.46 MiB)
    _Float16* d_mask_fft_im = nullptr;  // [3][544][7][3][32][16] _Float16 (~33.46 MiB)
    Conv2dWeights warp_third;
    Conv2dWeights warp_fourth;
    Conv2dWeights warp_occ;

    // Weights: decoder
    Wino2dWeights dec_fc_wino;
    SpadeBlockWeights dec_mid[6];
    SpadeBlockWeights dec_up[2];
    Wino2dWeights dec_mid_shared_wino;
    Factored3x3Weights dec_up0_shared_fac;
    Factored3x3Weights dec_up1_shared_fac;
    int mid_shared_idx[6][3] = {};
    Wino2dWeights dec_conv_img_wino;

    // Weights: appearance extractor
    Conv2dWeights app_first;
    Conv2dWeights app_down[2];
    Conv2dWeights app_second;
    ResBlock3dWeights app_res[6];

    // Weights: motion extractor (ConvNeXt V2 + 7 heads) & landmarks203 (ConvNeXt V1 + head)
    ConvNeXtW mot_cn;
    MotionLinearW mot_heads[7];
    ConvNeXtW lm_cn;
    MotionLnW lm_norm_s3;
    MotionLinearW lm_fc_pts;

    // Persistent source & frame state buffers
    float* d_grid = nullptr;            // [65536, 3] F32
    __half* d_app_f16 = nullptr;        // [32, 16, 64, 64] F16
    __half* d_compressed = nullptr;     // [4, 16, 64, 64] F16
    float* d_source_kp = nullptr;       // [21, 3] F32
    float* d_source_hm = nullptr;       // [21, 65536] F32
    float* d_driving_kp = nullptr;      // [21, 3] F32
    float* d_stitched_kp = nullptr;     // [21, 3] F32
    float* d_out_rgb = nullptr;         // [3, 512, 512] F32
    uint8_t* d_out_rgb_u8 = nullptr;    // [3, 512, 512] U8

    // GPU paste-back compositor state (allocated on demand via set_composition)
    int comp_w = 0;
    int comp_h = 0;
    uint8_t* d_comp_bg = nullptr;
    float* d_comp_mask = nullptr;
    int64_t* d_comp_dx = nullptr;
    int64_t* d_comp_dy = nullptr;
    int64_t* d_comp_rx = nullptr;
    int64_t* d_comp_ry = nullptr;
    uint8_t* d_comp_out[2] = {};
    uint8_t* h_pinned_comp_out[2] = {};
    size_t comp_cap_pixels = 0;

    // Pinned host staging buffers
    float* h_pinned_dkp[2] = {};        // 2x [63] F32 for double-buffered H2D
    uint8_t* h_pinned_out_u8 = nullptr; // [3, 512, 512] U8

    // Reusable bounded scratch (28 MiB col + 96 MiB arena + 2 MiB warp_out = 126 MiB)
    __half* d_col = nullptr;
    uint8_t* d_arena = nullptr;
    __half* d_warp_out = nullptr;       // [256, 64, 64] F16 (2 MiB)
    float* d_in_mean = nullptr;         // [512] F32
    float* d_in_inv_std = nullptr;      // [512] F32
    float* d_in_part_sum = nullptr;     // [512 * 64] F32 non-atomic block partials
    float* d_in_part_sq = nullptr;      // [512 * 64] F32 non-atomic block partials

    bool source_ready = false;

    template <typename T>
    T* alloc_buf(size_t count, bool count_scratch = true) {
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(alloc_mode, reinterpret_cast<void**>(&p), bytes));
        owned_buffers.push_back(p);
        if (count_scratch) scratch_bytes += bytes;
        return p;
    }

    template <typename T>
    T* upload_weight_bytes(const void* src, size_t bytes, bool coherent_override = false) {
        T* dev = nullptr;
        const dittoc::AllocMode mode = coherent_override ? dittoc::AllocMode::GttCoherent : alloc_mode;
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(mode, reinterpret_cast<void**>(&dev), bytes));
        (coherent_override ? owned_coh_weights : owned_weights).push_back(dev);
        HALO_HIP_CHECK(hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice));
        return dev;
    }

    __half* upload_f16(const HaloStFile& st, const std::string& name) {
        const auto* item = st.tensor(name);
        if (!item) return nullptr;
        if (item->dtype == "F16") {
            const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
            return upload_weight_bytes<__half>(st.data_base + item->off0, bytes);
        }
        std::vector<__half> tmp;
        if (!append_tensor_f16(st, name, tmp)) return nullptr;
        return upload_weight_bytes<__half>(tmp.data(), tmp.size() * sizeof(__half));
    }

    float* upload_f32(const HaloStFile& st, const std::string& name) {
        const auto* item = st.tensor(name);
        if (!item) return nullptr;
        if (item->dtype == "F32") {
            const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
            return upload_weight_bytes<float>(st.data_base + item->off0, bytes);
        }
        std::vector<float> tmp;
        if (!append_tensor_f32(st, name, tmp)) return nullptr;
        return upload_weight_bytes<float>(tmp.data(), tmp.size() * sizeof(float));
    }

    template <typename T>
    T* arena_ptr(size_t byte_offset) const {
        return reinterpret_cast<T*>(d_arena + byte_offset);
    }

    RenderCtx make_ctx(int B, size_t* out_warp_arena_used = nullptr) const {
        RenderCtx ctx;
        ctx.B = B;
        ctx.col = d_col;
        ctx.col_elems = kColScratchElems;
        ctx.warp_out = d_warp_out;
        ctx.out_rgb = d_out_rgb;
        ctx.out_rgb_u8 = d_out_rgb_u8;

        const size_t b_sz = static_cast<size_t>(B);
        size_t off = 0;
        auto take = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off += (bytes + 255) & ~size_t(255);
            return cur;
        };

        ctx.sparse = arena_ptr<float>(take(b_sz * 22ull * kVoxels * 3 * sizeof(float)));
        ctx.deform = arena_ptr<float>(take(b_sz * static_cast<size_t>(kVoxels) * 3 * sizeof(float)));
        ctx.hg_a = arena_ptr<__half>(take(b_sz * 142ull * kVoxels * sizeof(__half)));
        ctx.hg_b = arena_ptr<__half>(take(b_sz * 88ull * kVoxels * sizeof(__half)));
        ctx.mask = arena_ptr<__half>(take(b_sz * 22ull * kVoxels * sizeof(__half)));
        ctx.occ_f32 = arena_ptr<float>(take(b_sz * 4096ull * sizeof(float)));
        ctx.occ = arena_ptr<__half>(take(b_sz * 4096ull * sizeof(__half)));
        ctx.warp_tmp = arena_ptr<__half>(take(b_sz * 256ull * 64 * 64 * sizeof(__half)));

        const size_t skip_base = off;
        ctx.skip_concat[0] = arena_ptr<__half>(take(b_sz * (32ull + 110ull) * kVoxels * sizeof(__half)));
        ctx.skip[0] = ctx.skip_concat[0] + b_sz * 32ull * kVoxels;
        ctx.skip_concat[1] = arena_ptr<__half>(take(b_sz * (64ull + 64ull) * 16 * 32 * 32 * sizeof(__half)));
        ctx.skip[1] = ctx.skip_concat[1] + b_sz * 64ull * 16 * 32 * 32;
        ctx.skip_concat[2] = arena_ptr<__half>(take(b_sz * (128ull + 128ull) * 16 * 16 * 16 * sizeof(__half)));
        ctx.skip[2] = ctx.skip_concat[2] + b_sz * 128ull * 16 * 16 * 16;
        ctx.skip_concat[3] = arena_ptr<__half>(take(b_sz * (256ull + 256ull) * 16 * 8 * 8 * sizeof(__half)));
        ctx.skip[3] = ctx.skip_concat[3] + b_sz * 256ull * 16 * 8 * 8;
        ctx.skip_concat[4] = arena_ptr<__half>(take(b_sz * (512ull + 512ull) * 16 * 4 * 4 * sizeof(__half)));
        ctx.skip[4] = ctx.skip_concat[4] + b_sz * 512ull * 16 * 4 * 4;

        size_t y_off = skip_base;
        ctx.fft_y_re = arena_ptr<float>(y_off);
        y_off += (b_sz * 544ull * 22 * 144 * sizeof(float) + 255) & ~size_t(255);
        ctx.fft_y_im = arena_ptr<float>(y_off);
        y_off += (b_sz * 544ull * 22 * 144 * sizeof(float) + 255) & ~size_t(255);
        if (out_warp_arena_used != nullptr) *out_warp_arena_used = std::max(off, y_off);

        ctx.dec_a = arena_ptr<__half>(0);
        ctx.sp_h_mid = arena_ptr<__half>(8ull << 20);
        ctx.dec_c_mid = arena_ptr<__half>(24ull << 20);
        ctx.dec_b = arena_ptr<__half>(32ull << 20);
        ctx.sp_g = arena_ptr<__half>(64ull << 20);
        return ctx;
    }

    bool load_conv2d(const HaloStFile& st, const std::string& prefix, Conv2dWeights& c,
                     bool with_bn = false, int stride = 1, int pad = -1, bool require_bias = true) {
        const std::string wname = "renderer/" + prefix + ".weight";
        const auto* wm = st.tensor(wname);
        if (!wm || wm->shape.size() != 4) {
            std::fprintf(stderr, "ditto: missing or bad Conv2d weight %s\n", wname.c_str());
            return false;
        }
        c.O = static_cast<int>(wm->shape[0]);
        c.I = static_cast<int>(wm->shape[1]);
        c.kH = static_cast<int>(wm->shape[2]);
        c.kW = static_cast<int>(wm->shape[3]);
        c.stride = stride;
        c.padH = pad < 0 ? c.kH / 2 : pad;
        c.padW = pad < 0 ? c.kW / 2 : pad;
        c.w = upload_f16(st, wname);
        if (!c.w) return false;
        const std::string bname = "renderer/" + prefix + ".bias";
        if (st.tensor(bname)) {
            c.b = upload_f32(st, bname);
            if (!c.b) return false;
        } else if (require_bias) {
            std::fprintf(stderr, "ditto: missing bias %s\n", bname.c_str());
            return false;
        }
        if (with_bn) {
            const std::string base = prefix.substr(0, prefix.rfind('.'));
            c.bn_scale = upload_f32(st, "renderer/" + base + ".norm.scale");
            c.bn_shift = upload_f32(st, "renderer/" + base + ".norm.shift");
            if (!c.bn_scale || !c.bn_shift) return false;
        }
        return true;
    }

    bool load_conv3d(const HaloStFile& st, const std::string& prefix, Conv3dWeights& c,
                     int in_channels, bool with_bn = false, const std::string& bn_prefix = "", int pad = -1) {
        const std::string wname = "renderer/" + prefix + ".weight";
        const auto* wm = st.tensor(wname);
        if (!wm || wm->shape.size() != 4) {
            std::fprintf(stderr, "ditto: missing or bad Conv3d weight %s\n", wname.c_str());
            return false;
        }
        c.I = in_channels;
        c.O = static_cast<int>(wm->shape[0]) / in_channels;
        c.kD = static_cast<int>(wm->shape[1]);
        c.kH = static_cast<int>(wm->shape[2]);
        c.kW = static_cast<int>(wm->shape[3]);
        c.padD = pad < 0 ? c.kD / 2 : pad;
        c.padH = pad < 0 ? c.kH / 2 : pad;
        c.padW = pad < 0 ? c.kW / 2 : pad;
        c.w = upload_f16(st, wname);
        if (!c.w) return false;
        c.b = upload_f32(st, "renderer/" + prefix + ".bias");
        if (!c.b) return false;
        if (with_bn) {
            c.bn_scale = upload_f32(st, "renderer/" + bn_prefix + ".scale");
            c.bn_shift = upload_f32(st, "renderer/" + bn_prefix + ".shift");
            if (!c.bn_scale || !c.bn_shift) return false;
        }
        return true;
    }

    bool pack_warp_mask_fft(const HaloStFile& st) {
        const std::string wname = "renderer/warp.dense_motion_network.mask.weight";
        const auto* wm = st.tensor(wname);
        if (!wm) return false;
        std::vector<__half> raw_h;
        if (!append_tensor_f16(st, wname, raw_h) || raw_h.size() != 22ull * 142 * 7 * 7 * 7) return false;

        // Precompute exp(-2*pi*i * f * ((32 - k) & 31) / 32) for f in 0..31, k in 0..6
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        float c_tab[32][7], s_tab[32][7];
        for (int f = 0; f < 32; ++f) {
            for (int k = 0; k < 7; ++k) {
                const int kc = (32 - k) & 31;
                const double ang = -kTwoPi * static_cast<double>(f * kc) / 32.0;
                c_tab[f][k] = static_cast<float>(std::cos(ang));
                s_tab[f][k] = static_cast<float>(std::sin(ang));
            }
        }

        // Layout: [3 chunks][544 freq][7 kd][3 kb][32 o][16 ic16] (keeps X_re+X_im = 15 MiB inside 32 MiB MALL)
        constexpr size_t kChunkStride = 544ull * 7 * 3 * 32 * 16;
        constexpr size_t kTotalElems = 3ull * kChunkStride;
        std::vector<_Float16> host_re(kTotalElems, static_cast<_Float16>(0.0f));
        std::vector<_Float16> host_im(kTotalElems, static_cast<_Float16>(0.0f));

        constexpr float kScale = 4.0f / 1024.0f;
        for (int o = 0; o < 22; ++o) {
            for (int ic = 0; ic < 142; ++ic) {
                const int chunk = ic / 48;
                const int ic_l = ic - chunk * 48;
                const int kb = ic_l >> 4;
                const int ic16 = ic_l & 15;
                for (int kd = 0; kd < 7; ++kd) {
                    const __half* w77 = raw_h.data() + ((static_cast<size_t>(o) * 142 + ic) * 7 + kd) * 49;
                    // 1D DFT along kw (only 17 positive cols needed)
                    float row_re[7][17], row_im[7][17];
                    for (int kh = 0; kh < 7; ++kh) {
                        float w_row[7];
                        for (int kw = 0; kw < 7; ++kw) w_row[kw] = __half2float(w77[kh * 7 + kw]);
                        for (int fx = 0; fx < 17; ++fx) {
                            float sr = 0.0f, si = 0.0f;
                            for (int kw = 0; kw < 7; ++kw) {
                                sr += w_row[kw] * c_tab[fx][kw];
                                si += w_row[kw] * s_tab[fx][kw];
                            }
                            row_re[kh][fx] = sr;
                            row_im[kh][fx] = si;
                        }
                    }
                    // 1D DFT along kh (all 32 rows)
                    for (int fy = 0; fy < 32; ++fy) {
                        for (int fx = 0; fx < 17; ++fx) {
                            float zr = 0.0f, zi = 0.0f;
                            for (int kh = 0; kh < 7; ++kh) {
                                const float rr = row_re[kh][fx];
                                const float ri = row_im[kh][fx];
                                const float cr = c_tab[fy][kh];
                                const float ci = s_tab[fy][kh];
                                zr += rr * cr - ri * ci;
                                zi += rr * ci + ri * cr;
                            }
                            const int freq = fy * 17 + fx;
                            const size_t dst_i =
                                (((((static_cast<size_t>(chunk) * 544 + freq) * 7 + kd) * 3 + kb) * 32 + o) * 16 + ic16);
                            host_re[dst_i] = static_cast<_Float16>(zr * kScale);
                            host_im[dst_i] = static_cast<_Float16>(zi * kScale);
                        }
                    }
                }
            }
        }
        const char* coh_env = std::getenv("DITTO_MASK_FFT_COH");
        const bool use_coh = (alloc_mode == dittoc::AllocMode::GttNonCoherent) &&
                             (coh_env == nullptr || std::strcmp(coh_env, "0") != 0);
        mask_fft_coh = use_coh;
        d_mask_fft_re = upload_weight_bytes<_Float16>(host_re.data(), kTotalElems * sizeof(_Float16), use_coh);
        d_mask_fft_im = upload_weight_bytes<_Float16>(host_im.data(), kTotalElems * sizeof(_Float16), use_coh);
        return true;
    }

    bool load_concat_factored3x3(const HaloStFile& st, const std::vector<std::string>& prefixes, Factored3x3Weights& f) {
        if (prefixes.empty()) return false;
        std::vector<__half> w_raw;
        std::vector<float> b_host;
        int total_O = 0, I0 = 0;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const std::string wn = "renderer/" + prefixes[i] + ".weight";
            const std::string bn = "renderer/" + prefixes[i] + ".bias";
            const auto* wm = st.tensor(wn);
            if (!wm || wm->shape.size() != 4 || wm->shape[2] != 3 || wm->shape[3] != 3) {
                std::fprintf(stderr, "ditto: bad Factored3x3 weight %s\n", wn.c_str());
                return false;
            }
            const int Oi = static_cast<int>(wm->shape[0]);
            const int Ii = static_cast<int>(wm->shape[1]);
            if (i == 0) I0 = Ii;
            else if (Ii != I0) return false;
            total_O += Oi;
            if (!append_tensor_f16(st, wn, w_raw) || !append_tensor_f32(st, bn, b_host)) return false;
        }
        // Transpose [total_O, I0, 9] -> [total_O * 9, I0]
        std::vector<__half> w_trans(static_cast<size_t>(total_O) * 9 * I0);
        for (int o = 0; o < total_O; ++o) {
            for (int ic = 0; ic < I0; ++ic) {
                for (int tap = 0; tap < 9; ++tap) {
                    w_trans[(static_cast<size_t>(o) * 9 + tap) * I0 + ic] =
                        w_raw[(static_cast<size_t>(o) * I0 + ic) * 9 + tap];
                }
            }
        }
        f.O = total_O;
        f.I = I0;
        f.w = upload_weight_bytes<__half>(w_trans.data(), w_trans.size() * sizeof(__half));
        f.b = upload_weight_bytes<float>(b_host.data(), b_host.size() * sizeof(float));
        return true;
    }

    static bool append_tensor_f16(const HaloStFile& st, const std::string& name, std::vector<__half>& dst) {
        const auto* item = st.tensor(name);
        if (!item) {
            std::fprintf(stderr, "ditto: missing F16 weight %s\n", name.c_str());
            return false;
        }
        const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
        if (item->dtype == "F16") {
            const size_t n = bytes / sizeof(__half);
            const auto* src = reinterpret_cast<const __half*>(st.data_base + item->off0);
            dst.insert(dst.end(), src, src + n);
            return true;
        }
        if (item->dtype == "F32") {
            const size_t n = bytes / sizeof(float);
            const auto* src = reinterpret_cast<const float*>(st.data_base + item->off0);
            dst.reserve(dst.size() + n);
            for (size_t i = 0; i < n; ++i) dst.push_back(__float2half(src[i]));
            return true;
        }
        return false;
    }

    static bool append_tensor_f32(const HaloStFile& st, const std::string& name, std::vector<float>& dst) {
        const auto* item = st.tensor(name);
        if (!item) {
            std::fprintf(stderr, "ditto: missing F32 tensor %s\n", name.c_str());
            return false;
        }
        const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
        if (item->dtype == "F32") {
            const size_t n = bytes / sizeof(float);
            const auto* src = reinterpret_cast<const float*>(st.data_base + item->off0);
            dst.insert(dst.end(), src, src + n);
            return true;
        }
        if (item->dtype == "F16") {
            const size_t n = bytes / sizeof(__half);
            const auto* src = reinterpret_cast<const __half*>(st.data_base + item->off0);
            dst.reserve(dst.size() + n);
            for (size_t i = 0; i < n; ++i) dst.push_back(__half2float(src[i]));
            return true;
        }
        return false;
    }

    bool load_concat_conv2d(const HaloStFile& st, const std::vector<std::string>& prefixes, Conv2dWeights& c) {
        if (prefixes.empty()) return false;
        std::vector<__half> w_host;
        std::vector<float> b_host;
        int total_O = 0, I0 = 0, kH0 = 0, kW0 = 0;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const std::string wn = "renderer/" + prefixes[i] + ".weight";
            const std::string bn = "renderer/" + prefixes[i] + ".bias";
            const auto* wm = st.tensor(wn);
            if (!wm || wm->shape.size() != 4) {
                std::fprintf(stderr, "ditto: missing or bad Conv2d weight %s\n", wn.c_str());
                return false;
            }
            const int Oi = static_cast<int>(wm->shape[0]);
            const int Ii = static_cast<int>(wm->shape[1]);
            const int kHi = static_cast<int>(wm->shape[2]);
            const int kWi = static_cast<int>(wm->shape[3]);
            if (i == 0) {
                I0 = Ii; kH0 = kHi; kW0 = kWi;
            } else if (Ii != I0 || kHi != kH0 || kWi != kW0) {
                std::fprintf(stderr, "ditto: incompatible concat Conv2d %s\n", wn.c_str());
                return false;
            }
            total_O += Oi;
            if (!append_tensor_f16(st, wn, w_host) || !append_tensor_f32(st, bn, b_host)) return false;
        }
        c.O = total_O;
        c.I = I0;
        c.kH = kH0;
        c.kW = kW0;
        c.stride = 1;
        c.padH = kH0 / 2;
        c.padW = kW0 / 2;
        c.w = upload_weight_bytes<__half>(w_host.data(), w_host.size() * sizeof(__half));
        c.b = upload_weight_bytes<float>(b_host.data(), b_host.size() * sizeof(float));
        return true;
    }

    static void transform_3x3_to_wino_u(const __half* raw_o_i_3_3, int O, int I,
                                        std::vector<__half>& u_out) {
        u_out.resize(16ull * static_cast<size_t>(O) * I);
        const size_t oi_stride = static_cast<size_t>(O) * I;
        for (int o = 0; o < O; ++o) {
            for (int i = 0; i < I; ++i) {
                const __half* g_h = raw_o_i_3_3 + (static_cast<size_t>(o) * I + i) * 9;
                float g[3][3];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        g[r][c] = __half2float(g_h[r * 3 + c]);
                float t[4][3];
                for (int c = 0; c < 3; ++c) {
                    t[0][c] = g[0][c];
                    t[1][c] = 0.5f * (g[0][c] + g[1][c] + g[2][c]);
                    t[2][c] = 0.5f * (g[0][c] - g[1][c] + g[2][c]);
                    t[3][c] = g[2][c];
                }
                const size_t base = static_cast<size_t>(o) * I + i;
                for (int r = 0; r < 4; ++r) {
                    const float u0 = t[r][0];
                    const float u1 = 0.5f * (t[r][0] + t[r][1] + t[r][2]);
                    const float u2 = 0.5f * (t[r][0] - t[r][1] + t[r][2]);
                    const float u3 = t[r][2];
                    u_out[static_cast<size_t>(r * 4 + 0) * oi_stride + base] = __float2half(u0);
                    u_out[static_cast<size_t>(r * 4 + 1) * oi_stride + base] = __float2half(u1);
                    u_out[static_cast<size_t>(r * 4 + 2) * oi_stride + base] = __float2half(u2);
                    u_out[static_cast<size_t>(r * 4 + 3) * oi_stride + base] = __float2half(u3);
                }
            }
        }
    }

    bool load_concat_wino2d(const HaloStFile& st, const std::vector<std::string>& prefixes, Wino2dWeights& w) {
        if (prefixes.empty()) return false;
        std::vector<__half> w_raw;
        std::vector<float> b_host;
        int total_O = 0, I0 = 0;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            const std::string wn = "renderer/" + prefixes[i] + ".weight";
            const std::string bn = "renderer/" + prefixes[i] + ".bias";
            const auto* wm = st.tensor(wn);
            if (!wm || wm->shape.size() != 4 || wm->shape[2] != 3 || wm->shape[3] != 3) {
                std::fprintf(stderr, "ditto: bad Winograd Conv2d weight %s\n", wn.c_str());
                return false;
            }
            const int Oi = static_cast<int>(wm->shape[0]);
            const int Ii = static_cast<int>(wm->shape[1]);
            if (i == 0) I0 = Ii;
            else if (Ii != I0) {
                std::fprintf(stderr, "ditto: incompatible concat Winograd %s\n", wn.c_str());
                return false;
            }
            total_O += Oi;
            if (!append_tensor_f16(st, wn, w_raw) || !append_tensor_f32(st, bn, b_host)) return false;
        }
        std::vector<__half> u_host;
        transform_3x3_to_wino_u(w_raw.data(), total_O, I0, u_host);
        w.O = total_O;
        w.I = I0;
        w.u_w = upload_weight_bytes<__half>(u_host.data(), u_host.size() * sizeof(__half));
        w.b = upload_weight_bytes<float>(b_host.data(), b_host.size() * sizeof(float));
        return true;
    }

    bool load_wino2d(const HaloStFile& st, const std::string& prefix, Wino2dWeights& w) {
        return load_concat_wino2d(st, {prefix}, w);
    }

    bool load_wino3d(const HaloStFile& st, const std::string& prefix, int in_channels,
                    const std::string& bn_prefix, Wino3dWeights& w) {
        const std::string wn = "renderer/" + prefix + ".weight";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->shape.size() != 4 || wm->shape[1] != 3 || wm->shape[2] != 3 || wm->shape[3] != 3) {
            std::fprintf(stderr, "ditto: bad Winograd Conv3d weight %s\n", wn.c_str());
            return false;
        }
        w.I = in_channels;
        w.O = static_cast<int>(wm->shape[0]) / in_channels;
        std::vector<__half> raw;
        if (!append_tensor_f16(st, wn, raw)) return false;

        std::vector<float> b_host;
        if (!append_tensor_f32(st, "renderer/" + prefix + ".bias", b_host)) return false;
        std::vector<float> bn_sc, bn_sh;
        const bool has_bn = !bn_prefix.empty();
        if (has_bn) {
            if (!append_tensor_f32(st, "renderer/" + bn_prefix + ".scale", bn_sc) ||
                !append_tensor_f32(st, "renderer/" + bn_prefix + ".shift", bn_sh)) {
                return false;
            }
            for (int o = 0; o < w.O; ++o) {
                b_host[o] = b_host[o] * bn_sc[o] + bn_sh[o];
            }
        }

        const size_t oi_stride = static_cast<size_t>(w.O) * w.I;
        std::vector<__half> slice_raw(oi_stride * 9);
        std::vector<__half> u_host;
        for (int kd = 0; kd < 3; ++kd) {
            for (int o = 0; o < w.O; ++o) {
                const float sc = has_bn ? bn_sc[o] : 1.0f;
                for (int ic = 0; ic < w.I; ++ic) {
                    const size_t oi = static_cast<size_t>(o) * w.I + ic;
                    const __half* src = raw.data() + (oi * 3 + static_cast<size_t>(kd)) * 9;
                    __half* dst = slice_raw.data() + oi * 9;
                    if (has_bn) {
                        for (int k = 0; k < 9; ++k) dst[k] = __float2half(__half2float(src[k]) * sc);
                    } else {
                        std::memcpy(dst, src, 9 * sizeof(__half));
                    }
                }
            }
            transform_3x3_to_wino_u(slice_raw.data(), w.O, w.I, u_host);
            w.u_w[kd] = upload_weight_bytes<__half>(u_host.data(), u_host.size() * sizeof(__half));
        }
        w.b = upload_weight_bytes<float>(b_host.data(), b_host.size() * sizeof(float));
        w.bn_scale = nullptr;
        w.bn_shift = nullptr;
        return w.b != nullptr;
    }

    bool load_spade_norm(const HaloStFile& st, const std::string& prefix, SpadeNormWeights& n) {
        return load_concat_wino2d(st, {prefix + ".mlp_gamma", prefix + ".mlp_beta"}, n.gb);
    }

    bool load_spade_block(const HaloStFile& st, const std::string& prefix, SpadeBlockWeights& b) {
        b.has_shortcut = st.tensor("renderer/" + prefix + ".conv_s.weight") != nullptr;
        if (!load_spade_norm(st, prefix + ".norm_0", b.norm_0) ||
            !load_spade_norm(st, prefix + ".norm_1", b.norm_1) ||
            !load_wino2d(st, prefix + ".conv_0", b.conv_0) ||
            !load_wino2d(st, prefix + ".conv_1", b.conv_1)) {
            return false;
        }
        if (b.has_shortcut) {
            if (!load_spade_norm(st, prefix + ".norm_s", b.norm_s) ||
                !load_conv2d(st, prefix + ".conv_s", b.conv_s, false, 1, 0, false)) {
                return false;
            }
        }
        return true;
    }

    bool load_mot_ln(const HaloStFile& st, const std::string& prefix, MotionLnW& ln) {
        ln.w = upload_f32(st, "renderer/" + prefix + ".weight");
        ln.b = upload_f32(st, "renderer/" + prefix + ".bias");
        return ln.w != nullptr && ln.b != nullptr;
    }

    bool load_mot_lin(const HaloStFile& st, const std::string& prefix, MotionLinearW& lw) {
        const std::string wn = "renderer/" + prefix + ".weight";
        const std::string bn = "renderer/" + prefix + ".bias";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->shape.size() != 2) {
            std::fprintf(stderr, "ditto: bad motion linear weight %s\n", wn.c_str());
            return false;
        }
        lw.out = static_cast<int>(wm->shape[0]);
        lw.in = static_cast<int>(wm->shape[1]);
        lw.w = upload_f16(st, wn);
        lw.b = upload_f32(st, bn);
        return lw.w != nullptr && lw.b != nullptr;
    }

    bool load_convnext(const HaloStFile& st, const std::string& root, bool is_v2, ConvNeXtW& cn) {
        bool ok = load_conv2d(st, root + "downsample_layers.0.0", cn.down0_conv, false, 4, 0) &&
                  load_mot_ln(st, root + "downsample_layers.0.1", cn.down0_ln);
        for (int s = 1; s < 4 && ok; ++s) {
            const std::string d = root + "downsample_layers." + std::to_string(s);
            ok = ok && load_mot_ln(st, d + ".0", cn.down_ln[s - 1]);
            ok = ok && load_conv2d(st, d + ".1", cn.down_conv[s - 1], false, 2, 0);
        }
        const int stage_blocks[4] = {3, 3, 9, 3};
        for (int s = 0; s < 4 && ok; ++s) {
            cn.stages[s].resize(stage_blocks[s]);
            for (int b = 0; b < stage_blocks[s] && ok; ++b) {
                const std::string bp = root + "stages." + std::to_string(s) + "." + std::to_string(b);
                auto& blk = cn.stages[s][b];
                blk.dw_w = upload_f16(st, "renderer/" + bp + ".dwconv.weight");
                blk.dw_b = upload_f32(st, "renderer/" + bp + ".dwconv.bias");
                ok = ok && blk.dw_w && blk.dw_b;
                ok = ok && load_mot_ln(st, bp + ".norm", blk.norm);
                ok = ok && load_mot_lin(st, bp + ".pwconv1", blk.pw1);
                ok = ok && load_mot_lin(st, bp + ".pwconv2", blk.pw2);
                if (is_v2) {
                    blk.grn_gamma = upload_f32(st, "renderer/" + bp + ".grn.gamma");
                    blk.grn_beta = upload_f32(st, "renderer/" + bp + ".grn.beta");
                    ok = ok && blk.grn_gamma && blk.grn_beta;
                } else {
                    blk.v1_gamma = upload_f32(st, "renderer/" + bp + ".gamma");
                    ok = ok && blk.v1_gamma;
                }
            }
        }
        ok = ok && load_mot_ln(st, root + "norm", cn.norm);
        return ok;
    }

    void run_convnext(const ConvNeXtW& cn, bool is_v2, const float* rgb_3xHxW, int in_HW,
                      const MotionLnW* tap_s2_ln, __half* d_out_pool_f16) {
        // Non-overlapping slices inside d_arena (peak < 24 MiB)
        float* d_in_f32 = arena_ptr<float>(0);                  // 0..0.75 MiB
        __half* d_in_f16 = arena_ptr<__half>(1ull << 20);       // 1..1.5 MiB
        __half* d_nchw_f16 = arena_ptr<__half>(2ull << 20);     // 2..3 MiB
        float* d_x_f32 = arena_ptr<float>(4ull << 20);          // 4..6 MiB
        float* d_dw_f32 = arena_ptr<float>(6ull << 20);         // 6..8 MiB
        __half* d_ln_f16 = arena_ptr<__half>(8ull << 20);       // 8..9 MiB
        float* d_pw1_f32 = arena_ptr<float>(10ull << 20);       // 10..16 MiB
        __half* d_pw1_f16 = arena_ptr<__half>(16ull << 20);     // 16..19 MiB
        float* d_pw2_f32 = arena_ptr<float>(20ull << 20);       // 20..22 MiB
        float* d_energy = arena_ptr<float>(22ull << 20);        // 22..22.5 MiB
        float* d_resp = arena_ptr<float>(22ull << 20) + 4096;   // 22.5 MiB
        float* d_pool_f32 = arena_ptr<float>(23ull << 20);

        const size_t in_elems = static_cast<size_t>(3) * in_HW * in_HW;
        HALO_HIP_CHECK(hipMemcpyAsync(d_in_f32, rgb_3xHxW, in_elems * sizeof(float),
                                      hipMemcpyHostToDevice, stream));
        dittoc::f32_to_f16_kernel<<<grid_for(in_elems), 256, 0, stream>>>(d_in_f32, d_in_f16, in_elems);

        const int stage_c[4] = {96, 192, 384, 768};
        const int s0 = in_HW / 4;

        run_conv2d(d_in_f16, cn.down0_conv, in_HW, in_HW, d_nchw_f16);
        dittoc::nchw_f16_to_nhwc_f32_kernel<<<grid_for(static_cast<size_t>(s0) * s0 * 96), 256, 0, stream>>>(
            d_nchw_f16, d_dw_f32, 96, s0 * s0);
        dittoc::layernorm_nhwc_eps1e6_kernel<<<s0 * s0, 256, 0, stream>>>(
            d_dw_f32, cn.down0_ln.w, cn.down0_ln.b, d_x_f32, nullptr, s0 * s0, 96);

        for (int s = 0; s < 4; ++s) {
            const int C = stage_c[s];
            const int S = s0 >> s;
            const int HW = S * S;
            const int C4 = C * 4;

            if (s > 0) {
                const int prev_C = stage_c[s - 1];
                const int prev_S = s0 >> (s - 1);
                const int prev_HW = prev_S * prev_S;
                dittoc::layernorm_nhwc_eps1e6_kernel<<<prev_HW, 256, 0, stream>>>(
                    d_x_f32, cn.down_ln[s - 1].w, cn.down_ln[s - 1].b, d_dw_f32, nullptr, prev_HW, prev_C);
                dittoc::nhwc_f32_to_nchw_f16_kernel<<<grid_for(static_cast<size_t>(prev_HW) * prev_C), 256, 0, stream>>>(
                    d_dw_f32, d_nchw_f16, prev_C, prev_HW);
                run_conv2d(d_nchw_f16, cn.down_conv[s - 1], prev_S, prev_S, d_ln_f16);
                dittoc::nchw_f16_to_nhwc_f32_kernel<<<grid_for(static_cast<size_t>(HW) * C), 256, 0, stream>>>(
                    d_ln_f16, d_x_f32, C, HW);
            }

            const size_t n_c = static_cast<size_t>(HW) * C;
            const size_t n_c4 = static_cast<size_t>(HW) * C4;
            for (const auto& blk : cn.stages[s]) {
                dittoc::convnext_dw7x7_f32_kernel<<<grid_for(n_c), 256, 0, stream>>>(
                    d_x_f32, blk.dw_w, blk.dw_b, d_dw_f32, S, S, C);
                dittoc::layernorm_nhwc_eps1e6_kernel<<<HW, 256, 0, stream>>>(
                    d_dw_f32, blk.norm.w, blk.norm.b, nullptr, d_ln_f16, HW, C);
                gemm.run_linear_f32(d_ln_f16, blk.pw1.w, d_pw1_f32, HW, C4, C, stream);
                dittoc::add_bias_gelu_inplace_f32_kernel<<<grid_for(n_c4), 256, 0, stream>>>(
                    d_pw1_f32, blk.pw1.b, n_c4, C4);
                if (is_v2) {
                    dittoc::grn_energy_f32_kernel<<<C4, 256, 0, stream>>>(d_pw1_f32, d_energy, HW, C4);
                    dittoc::grn_resp_f32_kernel<<<1, 256, 0, stream>>>(d_energy, d_resp, C4);
                    dittoc::grn_apply_to_f16_kernel<<<grid_for(n_c4), 256, 0, stream>>>(
                        d_pw1_f32, d_resp, blk.grn_gamma, blk.grn_beta, d_pw1_f16, n_c4, C4);
                } else {
                    dittoc::f32_to_f16_kernel<<<grid_for(n_c4), 256, 0, stream>>>(d_pw1_f32, d_pw1_f16, n_c4);
                }
                gemm.run_linear_f32(d_pw1_f16, blk.pw2.w, d_pw2_f32, HW, C, C4, stream);
                if (is_v2) {
                    dittoc::residual_add_bias_f32_kernel<<<grid_for(n_c), 256, 0, stream>>>(
                        d_x_f32, d_pw2_f32, blk.pw2.b, n_c, C);
                } else {
                    dittoc::residual_add_gamma_bias_f32_kernel<<<grid_for(n_c), 256, 0, stream>>>(
                        d_x_f32, d_pw2_f32, blk.pw2.b, blk.v1_gamma, n_c, C);
                }
            }

            if (s == 2 && tap_s2_ln != nullptr) {
                dittoc::spatial_mean_nhwc_f32_kernel<<<2, 256, 0, stream>>>(d_x_f32, d_pool_f32, HW, C);
                dittoc::layernorm_nhwc_eps1e6_kernel<<<1, 256, 0, stream>>>(
                    d_pool_f32, tap_s2_ln->w, tap_s2_ln->b, nullptr, d_out_pool_f16, 1, C);
            }
        }

        const int hw3 = (s0 >> 3) * (s0 >> 3);
        dittoc::spatial_mean_nhwc_f32_kernel<<<3, 256, 0, stream>>>(d_x_f32, d_pool_f32, hw3, 768);
        __half* dst768 = (tap_s2_ln != nullptr) ? (d_out_pool_f16 + 384) : d_out_pool_f16;
        dittoc::layernorm_nhwc_eps1e6_kernel<<<1, 256, 0, stream>>>(
            d_pool_f32, cn.norm.w, cn.norm.b, nullptr, dst768, 1, 768);
    }

    bool load_app_res3d(const HaloStFile& st, const std::string& prefix, ResBlock3dWeights& rb) {
        rb.n1_scale = upload_f32(st, "renderer/" + prefix + ".norm1.scale");
        rb.n1_shift = upload_f32(st, "renderer/" + prefix + ".norm1.shift");
        rb.n2_scale = upload_f32(st, "renderer/" + prefix + ".norm2.scale");
        rb.n2_shift = upload_f32(st, "renderer/" + prefix + ".norm2.shift");
        return rb.n1_scale && rb.n1_shift && rb.n2_scale && rb.n2_shift &&
               load_conv3d(st, prefix + ".conv1", rb.conv1, 32, false, "", 1) &&
               load_conv3d(st, prefix + ".conv2", rb.conv2, 32, false, "", 1);
    }

    void launch_bias_act_2d(__half* out, const Conv2dWeights& c, int N,
                            int act_mode, float slope, const __half* residual_add) {
        const bool can_vec4 = (N & 3) == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0 &&
                              (residual_add == nullptr || (reinterpret_cast<uintptr_t>(residual_add) & 7) == 0);
        const int work_x = can_vec4 ? (N >> 2) : N;
        const int bx = std::min(65535, std::max(1, (work_x + 255) / 256));
        const dim3 g(static_cast<unsigned int>(bx), static_cast<unsigned int>(c.O));
        if (residual_add != nullptr && c.bn_scale == nullptr && act_mode == 0) {
            dittoc::bias_add_f16_kernel<<<g, 256, 0, stream>>>(out, c.b, residual_add, c.O, N);
        } else if (c.bn_scale != nullptr) {
            dittoc::bias_bn_act_f16_kernel<<<g, 256, 0, stream>>>(
                out, c.b, c.bn_scale, c.bn_shift, c.O, N, act_mode, slope);
        } else if (c.b != nullptr || act_mode != 0) {
            dittoc::bias_act_f16_kernel<<<g, 256, 0, stream>>>(out, c.b, c.O, N, act_mode, slope);
        }
    }

    void run_conv2d(const __half* in, const Conv2dWeights& c, int src_H, int src_W, __half* out,
                    int act_mode = 0, float slope = 0.0f, int upsample_shift = 0, float beta = 0.0f,
                    const __half* residual_add = nullptr, int B = 1,
                    __half* col_buf = nullptr, size_t col_cap = 0) {
        if (col_buf == nullptr) {
            col_buf = d_col;
            col_cap = kColScratchElems;
        }
        const int eff_H = src_H << upsample_shift;
        const int eff_W = src_W << upsample_shift;
        const int outH = (eff_H + 2 * c.padH - c.kH) / c.stride + 1;
        const int outW = (eff_W + 2 * c.padW - c.kW) / c.stride + 1;
        const int out_HW = outH * outW;
        const int N = B * out_HW;
        const int K = c.I * c.kH * c.kW;
        if (upsample_shift == 0 && c.kH == 1 && c.kW == 1 && c.padH == 0 && c.padW == 0 && c.stride == 1) {
            gemm.run_conv_nn_f16(in, c.w, out, c.O, N, K, N, stream, beta);
        } else {
            const int outW_shift = pow2_shift(outW);
            const int out_HW_shift = pow2_shift(out_HW);
            const bool vec4 = (c.stride == 1 && outW_shift >= 2);
            int tile_n = static_cast<int>(col_cap / static_cast<size_t>(K));
            if (tile_n > N) tile_n = N;
            if (tile_n >= 1024) tile_n = (tile_n / 256) * 256;
            else if (vec4 && tile_n >= 4) tile_n = (tile_n / 4) * 4;
            if (tile_n < 1) tile_n = 1;
            for (int n0 = 0; n0 < N; n0 += tile_n) {
                const int cur_n = std::min(tile_n, N - n0);
                const bool use_vec4 = vec4 && ((n0 & 3) == 0) && ((cur_n & 3) == 0);
                const int thr_n = use_vec4 ? (cur_n >> 2) : cur_n;
                const dim3 grid(static_cast<unsigned int>((thr_n + 255) / 256), static_cast<unsigned int>(K));
                dittoc::im2col_2d_tile_fast_f16_kernel<<<grid, 256, 0, stream>>>(
                    in, col_buf, src_H, src_W, outW, outW_shift,
                    c.kH, c.kW, c.padH, c.padW, c.stride, upsample_shift, n0, cur_n,
                    B, out_HW_shift, out_HW);
                gemm.run_conv_nn_f16(col_buf, c.w, out + n0, c.O, cur_n, K, N, stream, beta);
            }
        }
        launch_bias_act_2d(out, c, N, act_mode, slope, residual_add);
    }

    [[maybe_unused]] void run_conv2d_64to192(const __half* seg_64, const Conv2dWeights& c, __half* out,
                                             int act_mode = 0, float slope = 0.0f) {
        constexpr int N = 192 * 192;
        const int K = c.I * 9;
        // 6144 * 2304 = 14,155,776 <= 14 MiB; 36864 / 6144 = 6 uniform tiles
        constexpr int tile_n = 6144;
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int cur_n = std::min(tile_n, N - n0);
            const dim3 grid(static_cast<unsigned int>(((cur_n >> 2) + 255) / 256), static_cast<unsigned int>(K));
            dittoc::im2col_2d_64to192_tile_f16_kernel<<<grid, 256, 0, stream>>>(seg_64, d_col, n0, cur_n);
            gemm.run_conv_nn_f16(d_col, c.w, out + n0, c.O, cur_n, K, N, stream, 0.0f);
        }
        launch_bias_act_2d(out, c, N, act_mode, slope, nullptr);
    }

    void run_conv3d(const __half* in, const Conv3dWeights& c, int D, int H, int W, __half* out,
                    int act_mode = 0, float slope = 0.0f, int upsample_hw_shift = 0,
                    int B = 1, __half* col_buf = nullptr, size_t col_cap = 0) {
        if (col_buf == nullptr) {
            col_buf = d_col;
            col_cap = kColScratchElems;
        }
        const int eff_H = H << upsample_hw_shift;
        const int eff_W = W << upsample_hw_shift;
        const int out_DHW = D * eff_H * eff_W;
        const int N = B * out_DHW;
        const int K = c.I * c.kD * c.kH * c.kW;
        if (upsample_hw_shift == 0 && c.kD == 1 && c.kH == 1 && c.kW == 1 &&
            c.padD == 0 && c.padH == 0 && c.padW == 0) {
            gemm.run_conv_nn_f16(in, c.w, out, c.O, N, K, N, stream);
        } else {
            const int out_W_shift = pow2_shift(eff_W);
            const int out_HW_shift = pow2_shift(eff_H * eff_W);
            const int out_DHW_shift = pow2_shift(out_DHW);
            const bool vec4 = (out_W_shift >= 2);
            int tile_n = static_cast<int>(col_cap / static_cast<size_t>(K));
            if (tile_n > N) tile_n = N;
            if (tile_n >= 1024) tile_n = (tile_n / 512) * 512;
            else if (tile_n >= 256) tile_n = (tile_n / 256) * 256;
            else if (vec4 && tile_n >= 4) tile_n = (tile_n / 4) * 4;
            if (tile_n < 1) tile_n = 1;
            for (int n0 = 0; n0 < N; n0 += tile_n) {
                const int cur_n = std::min(tile_n, N - n0);
                const bool use_vec4 = vec4 && ((n0 & 3) == 0) && ((cur_n & 3) == 0);
                const int thr_n = use_vec4 ? (cur_n >> 2) : cur_n;
                const dim3 grid(static_cast<unsigned int>((thr_n + 255) / 256), static_cast<unsigned int>(K));
                dittoc::im2col_3d_tile_fast_f16_kernel<<<grid, 256, 0, stream>>>(
                    in, col_buf, D, eff_H, eff_W, out_W_shift, out_HW_shift, upsample_hw_shift,
                    c.kD, c.kH, c.kW, c.padD, c.padH, c.padW, n0, cur_n,
                    B, out_DHW_shift, out_DHW);
                gemm.run_conv_nn_f16(col_buf, c.w, out + n0, c.O, cur_n, K, N, stream);
            }
        }
        const bool can_vec4 = (N & 3) == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0;
        const int bx = std::min(65535, std::max(1, ((can_vec4 ? (N >> 2) : N) + 255) / 256));
        const dim3 g(static_cast<unsigned int>(bx), static_cast<unsigned int>(c.O));
        if (c.bn_scale != nullptr) {
            dittoc::bias_bn_act_f16_kernel<<<g, 256, 0, stream>>>(
                out, c.b, c.bn_scale, c.bn_shift, c.O, N, act_mode, slope);
        } else if (c.b != nullptr || act_mode != 0) {
            dittoc::bias_act_f16_kernel<<<g, 256, 0, stream>>>(
                out, c.b, c.O, N, act_mode, slope);
        }
    }

    template <int kMode, bool kCollectStats = false>
    void run_wino2d(const RenderCtx& ctx, const __half* in, const Wino2dWeights& w, int out_H, int out_W,
                    __half* out, int act_mode = 0, float slope = 0.0f, const __half* residual_add = nullptr) {
        const int B = ctx.B;
        const int tw = out_W >> 1;
        const int tw_shift = pow2_shift(tw);
        const int P1 = (out_H >> 1) * tw;
        const int p1_shift = pow2_shift(P1);
        const int P = B * P1;
        const size_t elems_per_p = 16ull * static_cast<size_t>(w.I + w.O);
        int max_p = static_cast<int>(ctx.col_elems / elems_per_p);
        if (max_p > P) max_p = P;
        int p_tile = 1;
        while ((p_tile << 1) <= max_p) p_tile <<= 1;

        const int blocks_per_tile = (p_tile + 255) / 256;
        const int num_tiles = P / p_tile;
        const int total_p_blocks = num_tiles * blocks_per_tile;

        int tile_idx = 0;
        for (int p0 = 0; p0 < P; p0 += p_tile, ++tile_idx) {
            __half* V = ctx.col;
            __half* M = ctx.col + 16ull * static_cast<size_t>(w.I) * p_tile;
            const dim3 in_grid(static_cast<unsigned int>(blocks_per_tile), static_cast<unsigned int>(w.I));
            dittoc::winograd_in_2d_f16_kernel<kMode><<<in_grid, 256, 0, stream>>>(
                in, V, w.I, out_H, out_W, tw_shift, p0, p_tile, B, p1_shift);
            gemm.run_batched_conv_nn_f16(
                V, w.u_w, M, 16, w.O, p_tile, w.I, p_tile, p_tile,
                static_cast<int64_t>(w.I) * p_tile,
                static_cast<int64_t>(w.O) * w.I,
                static_cast<int64_t>(w.O) * p_tile,
                stream, 0.0f);
            const dim3 out_grid(static_cast<unsigned int>(blocks_per_tile), static_cast<unsigned int>(w.O));
            if constexpr (kCollectStats) {
                dittoc::winograd_out_2d_f16_kernel<true><<<out_grid, 256, 0, stream>>>(
                    M, w.b, residual_add, out, w.O, out_H, out_W, tw_shift, p0, p_tile, act_mode, slope, B, p1_shift,
                    d_in_part_sum, d_in_part_sq, total_p_blocks, tile_idx * blocks_per_tile);
            } else {
                dittoc::winograd_out_2d_f16_kernel<false><<<out_grid, 256, 0, stream>>>(
                    M, w.b, residual_add, out, w.O, out_H, out_W, tw_shift, p0, p_tile, act_mode, slope, B, p1_shift);
            }
        }
        if constexpr (kCollectStats) {
            dittoc::instnorm_finalize_f32_kernel<<<static_cast<unsigned int>(w.O), 32, 0, stream>>>(
                d_in_part_sum, d_in_part_sq, d_in_mean, d_in_inv_std, w.O, total_p_blocks, out_H * out_W);
        }
    }

    template <int kMode, bool kUpsampleX = false, bool kSkipStats = false>
    void run_spade_gb_wino(const RenderCtx& ctx, const __half* x, const __half* sp_h, const Wino2dWeights& gb,
                           int C, int H, int W, __half* out_buf, int leaky_relu) {
        const int B = ctx.B;
        const int HW = H * W;
        if constexpr (!kSkipStats) {
            const int stats_hw = kUpsampleX ? ((H >> 1) * (W >> 1)) : HW;
            dittoc::instnorm_stats_f16_kernel<<<C * B, 256, 0, stream>>>(x, d_in_mean, d_in_inv_std, C * B, stats_hw);
        }
        const int tw = W >> 1;
        const int tw_shift = pow2_shift(tw);
        const int P1 = (H >> 1) * tw;
        const int p1_shift = pow2_shift(P1);
        const int P = B * P1;
        const size_t elems_per_p = 16ull * static_cast<size_t>(gb.I + gb.O);
        int max_p = static_cast<int>(ctx.col_elems / elems_per_p);
        if (max_p > P) max_p = P;
        int p_tile = 1;
        while ((p_tile << 1) <= max_p) p_tile <<= 1;

        for (int p0 = 0; p0 < P; p0 += p_tile) {
            __half* V = ctx.col;
            __half* M = ctx.col + 16ull * static_cast<size_t>(gb.I) * p_tile;
            const dim3 in_grid(static_cast<unsigned int>((p_tile + 255) / 256), static_cast<unsigned int>(gb.I));
            dittoc::winograd_in_2d_f16_kernel<kMode><<<in_grid, 256, 0, stream>>>(
                sp_h, V, gb.I, H, W, tw_shift, p0, p_tile, B, p1_shift);
            gemm.run_batched_conv_nn_f16(
                V, gb.u_w, M, 16, gb.O, p_tile, gb.I, p_tile, p_tile,
                static_cast<int64_t>(gb.I) * p_tile,
                static_cast<int64_t>(gb.O) * gb.I,
                static_cast<int64_t>(gb.O) * p_tile,
                stream, 0.0f);
            const dim3 out_grid(static_cast<unsigned int>((p_tile + 255) / 256), static_cast<unsigned int>(C));
            dittoc::winograd_out_spade_gb_f16_kernel<kUpsampleX><<<out_grid, 256, 0, stream>>>(
                M, x, d_in_mean, d_in_inv_std, gb.b, out_buf, C, H, W, tw_shift, p0, p_tile, leaky_relu, B, p1_shift);
        }
    }

    template <int kUpsampleHW, bool kFuseAvgPool>
    void run_wino3d(const RenderCtx& ctx, const __half* in, const Wino3dWeights& w, int D, int src_H, int src_W,
                    __half* out, int act_mode = 0, float slope = 0.0f) {
        const int B = ctx.B;
        const int b_shift = pow2_shift(B);
        const int out_H = src_H << kUpsampleHW;
        const int out_W = src_W << kUpsampleHW;
        const int tw = out_W >> 1;
        const int tw_shift = pow2_shift(tw);
        const int P_hw = (out_H >> 1) * tw;
        // No zero-padded depth slices in V: only D slices instead of D+2 (saves 11% V traffic + 7.4% GEMM FLOPs)
        const size_t elems_per_p =
            16ull * static_cast<size_t>(B) * static_cast<size_t>(D) * static_cast<size_t>(w.I + w.O);
        int max_p = static_cast<int>(ctx.col_elems / elems_per_p);
        if (max_p > P_hw) max_p = P_hw;
        int p_tile = 1;
        while ((p_tile << 1) <= max_p) p_tile <<= 1;

        const int p_tile_shift = pow2_shift(p_tile);
        const int bp_tile = B * p_tile;
        const int N_gemm = D * bp_tile;
        const int N_edge = (D - 1) * bp_tile;
        const int64_t strideV = static_cast<int64_t>(w.I) * N_gemm;
        const int64_t strideU = static_cast<int64_t>(w.O) * w.I;
        const int64_t strideM = static_cast<int64_t>(w.O) * N_gemm;

        for (int p0 = 0; p0 < P_hw; p0 += p_tile) {
            __half* V = ctx.col;
            __half* M = ctx.col + 16ull * static_cast<size_t>(w.I) * N_gemm;
            const dim3 in_grid(static_cast<unsigned int>((N_gemm + 255) / 256), static_cast<unsigned int>(w.I));
            dittoc::winograd_in_3d_f16_kernel<kUpsampleHW><<<in_grid, 256, 0, stream>>>(
                in, V, w.I, D, out_H, out_W, tw_shift, p0, p_tile, p_tile_shift, B, b_shift);
            // kd=1 (center depth): writes full M[0..D-1] with beta=0
            gemm.run_batched_conv_nn_f16(
                V, w.u_w[1], M,
                16, w.O, N_gemm, w.I, N_gemm, N_gemm,
                strideV, strideU, strideM,
                stream, 0.0f);
            // kd=0 (prev depth): V[0..D-2] -> M[1..D-1] with beta=1
            gemm.run_batched_conv_nn_f16(
                V, w.u_w[0], M + static_cast<size_t>(bp_tile),
                16, w.O, N_edge, w.I, N_gemm, N_gemm,
                strideV, strideU, strideM,
                stream, 1.0f);
            // kd=2 (next depth): V[1..D-1] -> M[0..D-2] with beta=1
            gemm.run_batched_conv_nn_f16(
                V + static_cast<size_t>(bp_tile), w.u_w[2], M,
                16, w.O, N_edge, w.I, N_gemm, N_gemm,
                strideV, strideU, strideM,
                stream, 1.0f);
            const dim3 out_grid(static_cast<unsigned int>((N_gemm + 255) / 256), static_cast<unsigned int>(w.O));
            dittoc::winograd_out_3d_f16_kernel<kFuseAvgPool><<<out_grid, 256, 0, stream>>>(
                M, w.b, w.bn_scale, w.bn_shift, out, w.O, D, out_H, out_W, tw_shift,
                p0, p_tile, p_tile_shift, act_mode, slope, B, b_shift);
        }
    }

    template <int kSpadeMode, bool kInputStatsReady = false, bool kCollectOutStats = false>
    void run_spade_block_wino(const RenderCtx& ctx, const __half* x,
                              const __half* sp_h_0, const __half* sp_h_1, const __half* sp_h_s,
                              const SpadeBlockWeights& blk,
                              int C_in, int C_out, int H, int W,
                              __half* out, __half* dec_c_buf) {
        const __half* sc = x;
        if (blk.has_shortcut) {
            run_spade_gb_wino<kSpadeMode, false, kInputStatsReady>(ctx, x, sp_h_s, blk.norm_s.gb, C_in, H, W, ctx.sp_g, 0);
            run_conv2d(ctx.sp_g, blk.conv_s, H, W, dec_c_buf, 0, 0.0f, 0, 0.0f, nullptr,
                       ctx.B, ctx.col, ctx.col_elems);
            sc = dec_c_buf;
            run_spade_gb_wino<kSpadeMode, false, true>(ctx, x, sp_h_0, blk.norm_0.gb, C_in, H, W, ctx.sp_g, 1);
        } else {
            run_spade_gb_wino<kSpadeMode, false, kInputStatsReady>(ctx, x, sp_h_0, blk.norm_0.gb, C_in, H, W, ctx.sp_g, 1);
        }
        run_wino2d<0, true>(ctx, ctx.sp_g, blk.conv_0, H, W, out);
        run_spade_gb_wino<kSpadeMode, false, true>(ctx, out, sp_h_1, blk.norm_1.gb, C_out, H, W, ctx.sp_g, 1);
        run_wino2d<0, kCollectOutStats>(ctx, ctx.sp_g, blk.conv_1, H, W, out, 0, 0.0f, sc);
    }

    void run_warp_core(const RenderCtx& ctx, bool use_stitch, bool do_profile = false) {
        const int B = ctx.B;
        hipEvent_t ev[8] = {};
        if (do_profile) {
            for (int i = 0; i < 8; ++i) hipEventCreate(&ev[i]);
            hipEventRecord(ev[0], stream);
        }
        const float* dkp = d_driving_kp;
        if (use_stitch) {
            dittoc::stitch_mlp_kernel<<<static_cast<unsigned int>(B), 128, 0, stream>>>(
                d_source_kp, d_driving_kp,
                stitch_w[0], stitch_b[0],
                stitch_w[1], stitch_b[1],
                stitch_w[2], stitch_b[2],
                stitch_w[3], stitch_b[3],
                d_stitched_kp);
            dkp = d_stitched_kp;
        }

        // Fused sparse grid + sample_volume(compressed) + assemble_hourglass_input (eliminates 28.8 MiB DRAM)
        for (int b = 0; b < B; ++b) {
            dittoc::build_and_assemble_hourglass_input_kernel<<<grid_for(static_cast<size_t>(22) * kVoxels), 256, 0, stream>>>(
                d_grid, d_source_kp, dkp, d_source_hm, d_compressed, ctx.skip[0], kVoxels, b, B);
        }
        if (do_profile) hipEventRecord(ev[1], stream);

        // Hourglass encoder (l=0..3 fused Winograd 3D + BN+ReLU+AvgPool directly into ctx.skip[l+1]; l=4 4x4 via Conv3D)
        const int enc_H[5] = {64, 32, 16, 8, 4};
        const __half* cur = ctx.skip[0];
        for (int l = 0; l < 4; ++l) {
            const int H = enc_H[l];
            run_wino3d<0, true>(ctx, cur, hg_down_wino[l], 16, H, H, ctx.skip[l + 1], 1, 0.0f);
            cur = ctx.skip[l + 1];
        }
        {
            run_conv3d(cur, hg_down_last, 16, 4, 4, ctx.hg_a, 1, 0.0f, 0, B, ctx.col, ctx.col_elems);
            const int cd = hg_down_last.O * B * 16;
            dittoc::avgpool_2d_hw_f16_kernel<<<grid_for(static_cast<size_t>(cd) * 2 * 2), 256, 0, stream>>>(
                ctx.hg_a, ctx.hg_b, cd, 4, 4);
            cur = ctx.hg_b;
        }
        if (do_profile) hipEventRecord(ev[2], stream);

        // Hourglass decoder (l=0 2->4 via Conv3D, l=1..4 via Winograd 3D with upsample folded into transform)
        run_conv3d(cur, hg_up_first, 16, 2, 2, ctx.skip_concat[4], 1, 0.0f, 1, B, ctx.col, ctx.col_elems);
        cur = ctx.skip_concat[4];
        const int dec_H[5] = {2, 4, 8, 16, 32};
        for (int l = 1; l < 5; ++l) {
            const int H = dec_H[l];
            const int skip_idx = 4 - l;
            run_wino3d<1, false>(ctx, cur, hg_up_wino[l - 1], 16, H, H, ctx.skip_concat[skip_idx], 1, 0.0f);
            cur = ctx.skip_concat[skip_idx];
        }

        // hourglass.decoder.conv [142 -> 142] + BN + ReLU -> ctx.hg_a (Winograd 3D)
        run_wino3d<0, false>(ctx, cur, hg_dec_conv_wino, 16, 64, 64, ctx.hg_a, 1, 0.0f);
        if (do_profile) hipEventRecord(ev[3], stream);

        // Launch 7x7 occlusion on occ_stream overlapped with mask FFT -> deform -> sample -> third/fourth
        hipStream_t occ_s = stream;
        if (!do_profile && occ_stream != nullptr) {
            HALO_HIP_CHECK(hipEventRecord(ev_hg_done, stream));
            HALO_HIP_CHECK(hipStreamWaitEvent(occ_stream, ev_hg_done, 0));
            occ_s = occ_stream;
        }
        HALO_HIP_CHECK(hipMemsetAsync(ctx.occ_f32, 0, static_cast<size_t>(B) * 4096 * sizeof(float), occ_s));
        for (int b = 0; b < B; ++b) {
            dittoc::direct_occ_conv7x7_accum_kernel<<<dim3(16, 64), 64, 0, occ_s>>>(
                ctx.hg_a, warp_occ.w, ctx.occ_f32, 2272, 142, b, B);
        }
        dittoc::occ_bias_f16_kernel<<<grid_for(static_cast<size_t>(B) * 4096), 256, 0, occ_s>>>(
            ctx.occ_f32, warp_occ.b, ctx.occ, B * 4096);
        if (!do_profile && occ_stream != nullptr) {
            HALO_HIP_CHECK(hipEventRecord(ev_occ_done, occ_stream));
        }

        // 2D 32x32 Wave32 FFT x fused pure-register WMMA complex accum [142 -> 22] -> ctx.mask
        {
            const size_t kXElems = 544ull * static_cast<size_t>(B) * 144 * 48;
            constexpr size_t kChunkStride = 544ull * 7 * 3 * 32 * 16;
            _Float16* X_re = reinterpret_cast<_Float16*>(ctx.col);
            _Float16* X_im = X_re + kXElems;
            for (int chunk = 0; chunk < 3; ++chunk) {
                dittoc::fft32_2d_r2c_mask_in_f16_kernel<<<dim3(16u * 9u, 48u, static_cast<unsigned int>(B)), 128, 0, stream>>>(
                    ctx.hg_a, X_re, X_im, chunk * 48, 48, 142, B);
                const _Float16* W_re = d_mask_fft_re + static_cast<size_t>(chunk) * kChunkStride;
                const _Float16* W_im = d_mask_fft_im + static_cast<size_t>(chunk) * kChunkStride;
                dittoc::fft32_complex_accum_wmma_kernel<1><<<dim3(9u, 544u, static_cast<unsigned int>(B)), 32, 0, stream>>>(
                    X_re, X_im, W_re, W_im, ctx.fft_y_re, ctx.fft_y_im, chunk, B);
            }
            dittoc::fft32_2d_c2r_mask_out_f16_kernel<<<dim3(16u * 9u, 22u, static_cast<unsigned int>(B)), 128, 0, stream>>>(
                ctx.fft_y_re, ctx.fft_y_im, warp_mask.b, ctx.mask, B);
        }
        if (do_profile) hipEventRecord(ev[4], stream);

        // softmax + weighted deformation -> ctx.deform [B, 65536, 3] + sample_volume -> ctx.hg_b [512, B, 64, 64]
        for (int b = 0; b < B; ++b) {
            dittoc::mask_softmax_deform_kernel<<<grid_for(kVoxels), 256, 0, stream>>>(
                ctx.mask, d_grid, d_source_kp, dkp, ctx.deform, kVoxels, b, B);
            dittoc::sample_volume_3d_f16_kernel<<<grid_for(kVoxels), 256, 0, stream>>>(
                d_app_f16, ctx.deform, ctx.hg_b, 1, 32, 16, 64, 64, kVoxels, b, B, true);
        }
        if (do_profile) hipEventRecord(ev[5], stream);

        // warp.third (512 -> 256, BN + LeakyReLU 0.01) -> ctx.warp_tmp
        run_conv2d(ctx.hg_b, warp_third, 64, 64, ctx.warp_tmp, 2, 0.01f, 0, 0.0f, nullptr, B, ctx.col, ctx.col_elems);

        // warp.fourth (256 -> 256, 1x1) -> ctx.warp_out
        run_conv2d(ctx.warp_tmp, warp_fourth, 64, 64, ctx.warp_out, 0, 0.0f, 0, 0.0f, nullptr, B, ctx.col, ctx.col_elems);
        if (do_profile) hipEventRecord(ev[6], stream);

        // Wait for overlapped occlusion branch and apply sigmoid * ctx.warp_out
        if (!do_profile && occ_stream != nullptr) {
            HALO_HIP_CHECK(hipStreamWaitEvent(stream, ev_occ_done, 0));
        }
        dittoc::apply_occlusion_f16_kernel<<<grid_for(static_cast<size_t>(256) * B * 64 * 64), 256, 0, stream>>>(
            ctx.warp_out, ctx.occ, ctx.warp_out, 256, 64 * 64, B);
        if (do_profile) {
            hipEventRecord(ev[7], stream);
            hipEventSynchronize(ev[7]);
            float ms[7] = {};
            for (int i = 0; i < 7; ++i) hipEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
            for (int i = 0; i < 8; ++i) hipEventDestroy(ev[i]);
            std::printf("PROFILE warp: prep+sample=%.2f hg_enc=%.2f hg_dec=%.2f mask_7x7x7=%.2f deform+sample32=%.2f third+fourth=%.2f occ=%.2f\n",
                        ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6]);
        }
    }

    void run_decoder_core(const RenderCtx& ctx, const __half* seg_64, bool output_u8, bool do_profile = false) {
        const int B = ctx.B;
        hipEvent_t ev[5] = {};
        if (do_profile) {
            for (int i = 0; i < 5; ++i) hipEventCreate(&ev[i]);
            hipEventRecord(ev[0], stream);
        }
        // Deduplicate Winograd transform of seg_64 across dec_fc AND dec_mid_shared_wino (64x64 -> P=1024*B)
        {
            constexpr int P1 = 1024;
            constexpr int p1_shift = 10;
            const int P = B * P1;
            const int max_O = std::max(dec_fc_wino.O, dec_mid_shared_wino.O);
            const size_t elems_per_p = 16ull * static_cast<size_t>(dec_fc_wino.I + max_O);
            int max_p = static_cast<int>(ctx.col_elems / elems_per_p);
            if (max_p > P) max_p = P;
            int p_tile = 1;
            while ((p_tile << 1) <= max_p) p_tile <<= 1;

            const int blocks_per_tile = (p_tile + 255) / 256;
            const int total_p_blocks = (P / p_tile) * blocks_per_tile;
            int tile_idx = 0;
            for (int p0 = 0; p0 < P; p0 += p_tile, ++tile_idx) {
                __half* V = ctx.col;
                __half* M = ctx.col + 16ull * static_cast<size_t>(dec_fc_wino.I) * p_tile;
                const dim3 in_grid(static_cast<unsigned int>(blocks_per_tile),
                                   static_cast<unsigned int>(dec_fc_wino.I));
                dittoc::winograd_in_2d_f16_kernel<0><<<in_grid, 256, 0, stream>>>(
                    seg_64, V, dec_fc_wino.I, 64, 64, 5, p0, p_tile, B, p1_shift);

                gemm.run_batched_conv_nn_f16(
                    V, dec_fc_wino.u_w, M, 16, dec_fc_wino.O, p_tile, dec_fc_wino.I, p_tile, p_tile,
                    static_cast<int64_t>(dec_fc_wino.I) * p_tile,
                    static_cast<int64_t>(dec_fc_wino.O) * dec_fc_wino.I,
                    static_cast<int64_t>(dec_fc_wino.O) * p_tile,
                    stream, 0.0f);
                const dim3 fc_out_grid(static_cast<unsigned int>(blocks_per_tile),
                                       static_cast<unsigned int>(dec_fc_wino.O));
                dittoc::winograd_out_2d_f16_kernel<true><<<fc_out_grid, 256, 0, stream>>>(
                    M, dec_fc_wino.b, nullptr, ctx.dec_a, dec_fc_wino.O, 64, 64, 5, p0, p_tile, 0, 0.0f, B, p1_shift,
                    d_in_part_sum, d_in_part_sq, total_p_blocks, tile_idx * blocks_per_tile);

                gemm.run_batched_conv_nn_f16(
                    V, dec_mid_shared_wino.u_w, M, 16, dec_mid_shared_wino.O, p_tile,
                    dec_mid_shared_wino.I, p_tile, p_tile,
                    static_cast<int64_t>(dec_mid_shared_wino.I) * p_tile,
                    static_cast<int64_t>(dec_mid_shared_wino.O) * dec_mid_shared_wino.I,
                    static_cast<int64_t>(dec_mid_shared_wino.O) * p_tile,
                    stream, 0.0f);
                const dim3 mid_out_grid(static_cast<unsigned int>(blocks_per_tile),
                                        static_cast<unsigned int>(dec_mid_shared_wino.O));
                dittoc::winograd_out_2d_f16_kernel<false><<<mid_out_grid, 256, 0, stream>>>(
                    M, dec_mid_shared_wino.b, nullptr, ctx.sp_h_mid, dec_mid_shared_wino.O,
                    64, 64, 5, p0, p_tile, 1, 0.0f, B, p1_shift);
            }
            dittoc::instnorm_finalize_f32_kernel<<<static_cast<unsigned int>(dec_fc_wino.O), 32, 0, stream>>>(
                d_in_part_sum, d_in_part_sq, d_in_mean, d_in_inv_std, dec_fc_wino.O, total_p_blocks, 64 * 64);
        }

        // G_middle_0..5 at 64x64 (Winograd 2D, non-atomic fused InstanceNorm stats carried between blocks)
        __half* cur = ctx.dec_a;
        __half* nxt = ctx.dec_b;
        const size_t kMidSpStride = 128ull * static_cast<size_t>(B) * 4096;
        for (int i = 0; i < 6; ++i) {
            const __half* sp_h_0 = ctx.sp_h_mid + static_cast<size_t>(mid_shared_idx[i][0]) * kMidSpStride;
            const __half* sp_h_1 = ctx.sp_h_mid + static_cast<size_t>(mid_shared_idx[i][1]) * kMidSpStride;
            const __half* sp_h_s = (mid_shared_idx[i][2] >= 0)
                ? (ctx.sp_h_mid + static_cast<size_t>(mid_shared_idx[i][2]) * kMidSpStride)
                : nullptr;
            run_spade_block_wino<0, true, true>(ctx, cur, sp_h_0, sp_h_1, sp_h_s, dec_mid[i],
                                                512, 512, 64, 64, nxt, ctx.dec_c_mid);
            std::swap(cur, nxt);
        }
        if (do_profile) hipEventRecord(ev[1], stream);

        // up_0: 64 -> 128, 512 -> 256 (d_in_mean/d_in_inv_std already computed by G_middle_5.conv_1!)
        gemm.run_conv_nn_f16(seg_64, dec_up0_shared_fac.w, ctx.col,
                             dec_up0_shared_fac.O * 9, B * 4096, dec_up0_shared_fac.I, B * 4096, stream, 0.0f);
        dittoc::factored_3x3_up2x_combine_f16_kernel<<<dim3(16u, static_cast<unsigned int>(dec_up0_shared_fac.O),
                                                            static_cast<unsigned int>(B)),
                                                        256, 0, stream>>>(
            ctx.col, dec_up0_shared_fac.b, ctx.sp_h_mid, dec_up0_shared_fac.O, B);
        const size_t kUp0SpStride = 128ull * static_cast<size_t>(B) * 128 * 128;
        const __half* up0_sps = ctx.sp_h_mid;
        const __half* up0_sp0 = ctx.sp_h_mid + kUp0SpStride;
        const __half* up0_sp1 = ctx.sp_h_mid + 2 * kUp0SpStride;
        run_spade_gb_wino<0, true, true>(ctx, cur, up0_sps, dec_up[0].norm_s.gb, 512, 128, 128, ctx.sp_g, 0);
        run_conv2d(ctx.sp_g, dec_up[0].conv_s, 128, 128, ctx.dec_c_mid, 0, 0.0f, 0, 0.0f, nullptr, B, ctx.col, ctx.col_elems);
        run_spade_gb_wino<0, true, true>(ctx, cur, up0_sp0, dec_up[0].norm_0.gb, 512, 128, 128, ctx.sp_g, 1);
        run_wino2d<0, true>(ctx, ctx.sp_g, dec_up[0].conv_0, 128, 128, ctx.dec_b);
        run_spade_gb_wino<0, false, true>(ctx, ctx.dec_b, up0_sp1, dec_up[0].norm_1.gb, 256, 128, 128, ctx.sp_g, 1);
        run_wino2d<0, true>(ctx, ctx.sp_g, dec_up[0].conv_1, 128, 128, ctx.dec_b, 0, 0.0f, ctx.dec_c_mid);
        if (do_profile) hipEventRecord(ev[2], stream);

        // up_1: 128 -> 256, 256 -> 64 (d_in_mean/d_in_inv_std already computed by up_0.conv_1!)
        gemm.run_conv_nn_f16(seg_64, dec_up1_shared_fac.w, ctx.col,
                             dec_up1_shared_fac.O * 9, B * 4096, dec_up1_shared_fac.I, B * 4096, stream, 0.0f);
        dittoc::factored_3x3_up4x_to192_combine_f16_kernel<<<dim3(16u, static_cast<unsigned int>(dec_up1_shared_fac.O),
                                                                 static_cast<unsigned int>(B)),
                                                             256, 0, stream>>>(
            ctx.col, dec_up1_shared_fac.b, ctx.dec_a, dec_up1_shared_fac.O, B);
        const size_t kUp1SpStride = 128ull * static_cast<size_t>(B) * 192 * 192;  // exact 9*B MiB
        const __half* up1_sp0 = ctx.dec_a;
        const __half* up1_sp1 = ctx.dec_a + kUp1SpStride;
        const __half* up1_sps = ctx.dec_a + 2 * kUp1SpStride;
        run_spade_gb_wino<2, true, true>(ctx, ctx.dec_b, up1_sps, dec_up[1].norm_s.gb, 256, 256, 256, ctx.sp_g, 0);
        run_conv2d(ctx.sp_g, dec_up[1].conv_s, 256, 256, ctx.dec_c_mid, 0, 0.0f, 0, 0.0f, nullptr, B, ctx.col, ctx.col_elems);
        run_spade_gb_wino<2, true, true>(ctx, ctx.dec_b, up1_sp0, dec_up[1].norm_0.gb, 256, 256, 256, ctx.sp_g, 1);
        run_wino2d<0, true>(ctx, ctx.sp_g, dec_up[1].conv_0, 256, 256, ctx.dec_a);
        run_spade_gb_wino<2, false, true>(ctx, ctx.dec_a, up1_sp1, dec_up[1].norm_1.gb, 64, 256, 256, ctx.sp_g, 1);
        run_wino2d<0, false>(ctx, ctx.sp_g, dec_up[1].conv_1, 256, 256, ctx.dec_a, 2, 0.2f, ctx.dec_c_mid);
        if (do_profile) hipEventRecord(ev[3], stream);

        // Winograd conv_img.0 [64 -> 12] + PixelShuffle(2) + Sigmoid -> out_rgb / out_rgb_u8
        {
            const int out_H = 256;
            const int out_W = 256;
            const int tw = out_W >> 1;
            const int tw_shift = pow2_shift(tw);
            const int P1 = (out_H >> 1) * tw;
            const int p1_shift = pow2_shift(P1);
            const int P = B * P1;
            const size_t elems_per_p = 16ull * static_cast<size_t>(dec_conv_img_wino.I + dec_conv_img_wino.O);
            int max_p = static_cast<int>(ctx.col_elems / elems_per_p);
            if (max_p > P) max_p = P;
            int p_tile = 1;
            while ((p_tile << 1) <= max_p) p_tile <<= 1;

            for (int p0 = 0; p0 < P; p0 += p_tile) {
                __half* V = ctx.col;
                __half* M = ctx.col + 16ull * static_cast<size_t>(dec_conv_img_wino.I) * p_tile;
                const dim3 in_grid(static_cast<unsigned int>((p_tile + 255) / 256),
                                   static_cast<unsigned int>(dec_conv_img_wino.I));
                dittoc::winograd_in_2d_f16_kernel<0><<<in_grid, 256, 0, stream>>>(
                    ctx.dec_a, V, dec_conv_img_wino.I, out_H, out_W, tw_shift, p0, p_tile, B, p1_shift);
                gemm.run_batched_conv_nn_f16(
                    V, dec_conv_img_wino.u_w, M, 16, dec_conv_img_wino.O, p_tile, dec_conv_img_wino.I,
                    p_tile, p_tile,
                    static_cast<int64_t>(dec_conv_img_wino.I) * p_tile,
                    static_cast<int64_t>(dec_conv_img_wino.O) * dec_conv_img_wino.I,
                    static_cast<int64_t>(dec_conv_img_wino.O) * p_tile,
                    stream, 0.0f);
                const dim3 out_grid(static_cast<unsigned int>((p_tile + 255) / 256),
                                    static_cast<unsigned int>(dec_conv_img_wino.O));
                if (output_u8) {
                    dittoc::winograd_out_2d_ps_sigmoid_kernel<true><<<out_grid, 256, 0, stream>>>(
                        M, dec_conv_img_wino.b, ctx.out_rgb_u8, dec_conv_img_wino.O, out_H, out_W,
                        tw_shift, p0, p_tile, B, p1_shift);
                } else {
                    dittoc::winograd_out_2d_ps_sigmoid_kernel<false><<<out_grid, 256, 0, stream>>>(
                        M, dec_conv_img_wino.b, ctx.out_rgb, dec_conv_img_wino.O, out_H, out_W,
                        tw_shift, p0, p_tile, B, p1_shift);
                }
            }
        }
        if (do_profile) {
            hipEventRecord(ev[4], stream);
            hipEventSynchronize(ev[4]);
            float ms[4] = {};
            for (int i = 0; i < 4; ++i) hipEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
            for (int i = 0; i < 5; ++i) hipEventDestroy(ev[i]);
            std::printf("PROFILE dec : fc+G_mid=%.2f up_0=%.2f up_1=%.2f conv_img=%.2f\n",
                        ms[0], ms[1], ms[2], ms[3]);
        }
    }

    void run_full_frame_gpu(const RenderCtx& ctx, bool output_u8, bool do_profile = false) {
        run_warp_core(ctx, true, do_profile);
        run_decoder_core(ctx, ctx.warp_out, output_u8, do_profile);
    }

    ~HaloDittoRenderer() {
        for (int j = 0; j < 2; ++j) {
            if (graph_execs[j] != nullptr) hipGraphExecDestroy(graph_execs[j]);
        }
        if (ev_occ_done != nullptr) hipEventDestroy(ev_occ_done);
        if (ev_hg_done != nullptr) hipEventDestroy(ev_hg_done);
        for (int s = 0; s < 2; ++s) {
            if (ev_comp_done[s] != nullptr) hipEventDestroy(ev_comp_done[s]);
            if (ev_d2h_done[s] != nullptr) hipEventDestroy(ev_d2h_done[s]);
            if (h_pinned_comp_out[s] != nullptr) hipHostFree(h_pinned_comp_out[s]);
            if (d_comp_out[s] != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_out[s]);
            if (h_pinned_dkp[s] != nullptr) hipHostFree(h_pinned_dkp[s]);
        }
        if (copy_stream != nullptr) hipStreamDestroy(copy_stream);
        if (occ_stream != nullptr) hipStreamDestroy(occ_stream);
        if (stream != nullptr) hipStreamDestroy(stream);
        if (h_pinned_out_u8 != nullptr) hipHostFree(h_pinned_out_u8);
        if (d_comp_bg != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_bg);
        if (d_comp_mask != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_mask);
        if (d_comp_dx != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_dx);
        if (d_comp_dy != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_dy);
        if (d_comp_rx != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_rx);
        if (d_comp_ry != nullptr) dittoc::halo_gpu_free(alloc_mode, d_comp_ry);
        for (void* p : owned_buffers) dittoc::halo_gpu_free(alloc_mode, p);
        for (void* p : owned_weights) dittoc::halo_gpu_free(alloc_mode, p);
        for (void* p : owned_coh_weights) dittoc::halo_gpu_free(dittoc::AllocMode::GttCoherent, p);
        gemm.destroy();
    }
};

extern "C" {

void halo_ditto_set_tune_cache(const char* path) {
    dittoc::tune_store_set_path(path);
}

HaloDittoRenderer* halo_ditto_renderer_create(const char* renderer_safetensors_path) {
    HaloStFile st;
    if (!st.open_file(renderer_safetensors_path)) {
        std::fprintf(stderr, "ditto: failed to open %s\n",
                     renderer_safetensors_path ? renderer_safetensors_path : "(null)");
        return nullptr;
    }

    auto* r = new HaloDittoRenderer();
    if (!r->gemm.init()) {
        std::fprintf(stderr, "ditto: hipBLASLt init failed\n");
        delete r;
        return nullptr;
    }
    if (hipStreamCreateWithFlags(&r->stream, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&r->occ_stream, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&r->copy_stream, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_hg_done, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_occ_done, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_comp_done[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_comp_done[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_d2h_done[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&r->ev_d2h_done[1], hipEventDisableTiming) != hipSuccess) {
        delete r;
        return nullptr;
    }

    if (hipHostMalloc(reinterpret_cast<void**>(&r->h_pinned_dkp[0]), 63 * sizeof(float)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&r->h_pinned_dkp[1]), 63 * sizeof(float)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&r->h_pinned_out_u8), 3ull * 512 * 512) != hipSuccess) {
        delete r;
        return nullptr;
    }

    // 2. Load cold one-shot prep weights FIRST (appearance, motion, landmarks203)
    //    so hot per-frame weights and scratch are newest in VRAM under amdgpu LRU.
    bool ok = true;
    ok = ok && r->load_conv2d(st, "appearance.first.conv", r->app_first, true, 1, 1);
    ok = ok && r->load_conv2d(st, "appearance.down_blocks.0.conv", r->app_down[0], true, 1, 1);
    ok = ok && r->load_conv2d(st, "appearance.down_blocks.1.conv", r->app_down[1], true, 1, 1);
    ok = ok && r->load_conv2d(st, "appearance.second", r->app_second, false, 1, 0);
    for (int i = 0; i < 6; ++i) {
        ok = ok && r->load_app_res3d(st, "appearance.resblocks_3d.3dr" + std::to_string(i), r->app_res[i]);
    }

    {
        const std::string mroot = "motion.detector.";
        ok = ok && r->load_convnext(st, mroot, true, r->mot_cn);
        const char* head_names[7] = {"pitch", "yaw", "roll", "t", "exp", "scale", "kp"};
        for (int i = 0; i < 7; ++i) {
            ok = ok && r->load_mot_lin(st, mroot + "fc_" + head_names[i], r->mot_heads[i]);
        }
    }

    ok = ok && r->load_convnext(st, "landmarks.", false, r->lm_cn);
    ok = ok && r->load_mot_ln(st, "landmarks.norm_s3", r->lm_norm_s3);
    ok = ok && r->load_mot_lin(st, "landmarks.fc_pts", r->lm_fc_pts);

    // 3. Load hot per-frame weights SECOND: stitch, warp, decoder
    const int stitch_layers[4] = {0, 2, 4, 6};
    for (int i = 0; i < 4; ++i) {
        const std::string p = "renderer/stitch.mlp." + std::to_string(stitch_layers[i]);
        r->stitch_w[i] = r->upload_f16(st, p + ".weight");
        r->stitch_b[i] = r->upload_f32(st, p + ".bias");
        if (!r->stitch_w[i] || !r->stitch_b[i]) {
            delete r;
            return nullptr;
        }
    }

    ok = ok && r->load_conv3d(st, "warp.dense_motion_network.compress", r->warp_compress, 32,
                              true, "warp.dense_motion_network.norm", 0);
    const int hg_in[5] = {110, 64, 128, 256, 512};
    for (int l = 0; l < 4; ++l) {
        const std::string p = "warp.dense_motion_network.hourglass.encoder.down_blocks." + std::to_string(l);
        ok = ok && r->load_wino3d(st, p + ".conv", hg_in[l], p + ".norm", r->hg_down_wino[l]);
    }
    {
        const std::string p = "warp.dense_motion_network.hourglass.encoder.down_blocks.4";
        ok = ok && r->load_conv3d(st, p + ".conv", r->hg_down_last, hg_in[4], true, p + ".norm");
    }
    const int hg_up_in[5] = {1024, 1024, 512, 256, 128};
    {
        const std::string p = "warp.dense_motion_network.hourglass.decoder.up_blocks.0";
        ok = ok && r->load_conv3d(st, p + ".conv", r->hg_up_first, hg_up_in[0], true, p + ".norm");
    }
    for (int l = 1; l < 5; ++l) {
        const std::string p = "warp.dense_motion_network.hourglass.decoder.up_blocks." + std::to_string(l);
        ok = ok && r->load_wino3d(st, p + ".conv", hg_up_in[l], p + ".norm", r->hg_up_wino[l - 1]);
    }
    ok = ok && r->load_wino3d(st, "warp.dense_motion_network.hourglass.decoder.conv", 142,
                              "warp.dense_motion_network.hourglass.decoder.norm", r->hg_dec_conv_wino);
    r->warp_mask.b = r->upload_f32(st, "renderer/warp.dense_motion_network.mask.bias");
    ok = ok && (r->warp_mask.b != nullptr);
    ok = ok && r->pack_warp_mask_fft(st);
    ok = ok && r->load_conv2d(st, "warp.third.conv", r->warp_third, true, 1, 1);
    ok = ok && r->load_conv2d(st, "warp.fourth", r->warp_fourth, false, 1, 0);
    ok = ok && r->load_conv2d(st, "warp.dense_motion_network.occlusion", r->warp_occ, false, 1, 3);

    ok = ok && r->load_wino2d(st, "decoder.fc", r->dec_fc_wino);
    {
        std::vector<std::string> mid_shared_prefixes;
        int mid_idx = 0;
        for (int i = 0; i < 6; ++i) {
            const std::string p = "decoder.G_middle_" + std::to_string(i);
            ok = ok && r->load_spade_block(st, p, r->dec_mid[i]);
            r->mid_shared_idx[i][0] = mid_idx++;
            mid_shared_prefixes.push_back(p + ".norm_0.mlp_shared.0");
            r->mid_shared_idx[i][1] = mid_idx++;
            mid_shared_prefixes.push_back(p + ".norm_1.mlp_shared.0");
            if (r->dec_mid[i].has_shortcut) {
                r->mid_shared_idx[i][2] = mid_idx++;
                mid_shared_prefixes.push_back(p + ".norm_s.mlp_shared.0");
            } else {
                r->mid_shared_idx[i][2] = -1;
            }
        }
        if (mid_idx > 16) {
            std::fprintf(stderr, "ditto: too many G_middle norms (%d > 16)\n", mid_idx);
            delete r;
            return nullptr;
        }
        ok = ok && r->load_concat_wino2d(st, mid_shared_prefixes, r->dec_mid_shared_wino);
    }
    for (int i = 0; i < 2; ++i) {
        ok = ok && r->load_spade_block(st, "decoder.up_" + std::to_string(i), r->dec_up[i]);
        if (!r->dec_up[i].has_shortcut) {
            std::fprintf(stderr, "ditto: expected shortcut in decoder.up_%d\n", i);
            delete r;
            return nullptr;
        }
    }
    ok = ok && r->load_concat_factored3x3(st, {
        "decoder.up_0.norm_s.mlp_shared.0",
        "decoder.up_0.norm_0.mlp_shared.0",
        "decoder.up_0.norm_1.mlp_shared.0",
    }, r->dec_up0_shared_fac);
    ok = ok && r->load_concat_factored3x3(st, {
        "decoder.up_1.norm_0.mlp_shared.0",
        "decoder.up_1.norm_1.mlp_shared.0",
        "decoder.up_1.norm_s.mlp_shared.0",
    }, r->dec_up1_shared_fac);
    ok = ok && r->load_concat_wino2d(st, {"decoder.conv_img.0"}, r->dec_conv_img_wino);

    if (!ok) {
        delete r;
        return nullptr;
    }

    // 4. Allocate persistent frame buffers & unified 126 MiB scratch LAST (newest in VRAM).
    r->d_grid = r->alloc_buf<float>(kVoxels * 3, false);
    r->d_app_f16 = r->alloc_buf<__half>(32 * kVoxels, false);
    r->d_compressed = r->alloc_buf<__half>(4 * kVoxels, false);
    r->d_source_kp = r->alloc_buf<float>(21 * 3, false);
    r->d_source_hm = r->alloc_buf<float>(21 * kVoxels, false);
    r->d_driving_kp = r->alloc_buf<float>(63, false);
    r->d_stitched_kp = r->alloc_buf<float>(63, false);
    r->d_out_rgb = r->alloc_buf<float>(3ull * 512 * 512, false);
    r->d_out_rgb_u8 = r->alloc_buf<uint8_t>(3ull * 512 * 512, false);
    r->d_in_mean = r->alloc_buf<float>(512, false);
    r->d_in_inv_std = r->alloc_buf<float>(512, false);
    r->d_in_part_sum = r->alloc_buf<float>(512 * 64, false);
    r->d_in_part_sq = r->alloc_buf<float>(512 * 64, false);
    r->d_col = r->alloc_buf<__half>(kColScratchElems);
    r->d_arena = r->alloc_buf<uint8_t>(kArenaBytes);
    r->d_warp_out = r->alloc_buf<__half>(256ull * 64 * 64);

    size_t warp_arena_b1 = 0;
    (void)r->make_ctx(1, &warp_arena_b1);
    if (warp_arena_b1 > kArenaBytes) {
        std::fprintf(stderr, "ditto: warp arena overflow (%zu > %zu)\n", warp_arena_b1, kArenaBytes);
        delete r;
        return nullptr;
    }

    dittoc::init_grid_3d_kernel<<<grid_for(kVoxels), 256, 0, r->stream>>>(r->d_grid, 16, 64, 64);
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));

    if (r->profile) {
        size_t vfree = 0, vtot = 0;
        if (hipMemGetInfo(&vfree, &vtot) == hipSuccess) {
            std::printf("VRAM free=%.1f / %.1f MiB (scratch=%.2f MiB, warp_arena=%.2f MiB)\n",
                        static_cast<double>(vfree) / (1024.0 * 1024.0),
                        static_cast<double>(vtot) / (1024.0 * 1024.0),
                        static_cast<double>(r->scratch_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(warp_arena_b1) / (1024.0 * 1024.0));
        }
    }

    std::fprintf(stderr, "[renderer] alloc_mode=%s mask_fft_coh=%d scratch=%.2f MiB\n",
                 dittoc::alloc_mode_name(r->alloc_mode),
                 r->mask_fft_coh ? 1 : 0,
                 static_cast<double>(r->scratch_bytes) / (1024.0 * 1024.0));

    return r;
}

void halo_ditto_renderer_destroy(HaloDittoRenderer* r) {
    delete r;
}

size_t halo_ditto_renderer_scratch_bytes(const HaloDittoRenderer* r) {
    return r ? r->scratch_bytes : 0;
}

int halo_ditto_renderer_uses_graph(const HaloDittoRenderer* r) {
    if (!r) return 0;
    return (r->graph_execs[0] != nullptr || r->graph_execs[1] != nullptr) ? 1 : 0;
}

int halo_ditto_renderer_set_source(HaloDittoRenderer* r, const float* appearance, const float* source_kp) {
    if (!r || !appearance || !source_kp) return -1;
    float* d_tmp = r->arena_ptr<float>(0);
    const size_t app_elems = 32 * kVoxels;
    HALO_HIP_CHECK(hipMemcpyAsync(d_tmp, appearance, app_elems * sizeof(float), hipMemcpyHostToDevice, r->stream));
    dittoc::f32_to_f16_kernel<<<grid_for(app_elems), 256, 0, r->stream>>>(d_tmp, r->d_app_f16, app_elems);
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_source_kp, source_kp, 21 * 3 * sizeof(float), hipMemcpyHostToDevice, r->stream));

    r->run_conv3d(r->d_app_f16, r->warp_compress, 16, 64, 64, r->d_compressed, 1, 0.0f);
    dittoc::gaussian_3d_kernel<<<grid_for(static_cast<size_t>(21) * kVoxels), 256, 0, r->stream>>>(
        r->d_source_kp, r->d_grid, r->d_source_hm, kVoxels);
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    r->source_ready = true;
    return 0;
}

namespace {

int render_batch_impl(HaloDittoRenderer* r, const float* driving_kp_bx63, int batch,
                      void* out_host, bool output_u8) {
    if (!r || !r->source_ready || !driving_kp_bx63 || !out_host ||
        batch != 1 || batch > HALO_DITTO_RENDER_MAX_BATCH) {
        return -1;
    }

    const int u_slot = output_u8 ? 1 : 0;
    const RenderCtx ctx = r->make_ctx(1);

    constexpr size_t kp_bytes = 63 * sizeof(float);
    std::memcpy(r->h_pinned_dkp[0], driving_kp_bx63, kp_bytes);
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_driving_kp, r->h_pinned_dkp[0], kp_bytes,
                                  hipMemcpyHostToDevice, r->stream));

    if (!r->graph_warmed[u_slot]) {
        r->run_full_frame_gpu(ctx, output_u8, r->profile);
        r->graph_warmed[u_slot] = true;
    } else if (r->graph_enabled && r->graph_ok[u_slot] && r->graph_execs[u_slot] == nullptr) {
        hipGraph_t graph = nullptr;
        const hipError_t cap_beg = hipStreamBeginCapture(r->stream, hipStreamCaptureModeThreadLocal);
        if (cap_beg == hipSuccess) {
            r->run_full_frame_gpu(ctx, output_u8, false);
            const hipError_t cap_end = hipStreamEndCapture(r->stream, &graph);
            if (cap_end == hipSuccess && graph != nullptr) {
                const hipError_t inst = hipGraphInstantiate(&r->graph_execs[u_slot], graph, nullptr, nullptr, 0);
                hipGraphDestroy(graph);
                if (inst == hipSuccess && r->graph_execs[u_slot] != nullptr) {
                    HALO_HIP_CHECK(hipGraphLaunch(r->graph_execs[u_slot], r->stream));
                } else {
                    std::fprintf(stderr, "ditto: hipGraphInstantiate failed (%d), falling back to eager\n",
                                 static_cast<int>(inst));
                    r->graph_execs[u_slot] = nullptr;
                    r->graph_ok[u_slot] = false;
                    r->run_full_frame_gpu(ctx, output_u8, false);
                }
            } else {
                std::fprintf(stderr, "ditto: hipStreamEndCapture failed (%d), falling back to eager\n",
                             static_cast<int>(cap_end));
                if (graph != nullptr) hipGraphDestroy(graph);
                r->graph_ok[u_slot] = false;
                r->run_full_frame_gpu(ctx, output_u8, false);
            }
        } else {
            r->graph_ok[u_slot] = false;
            r->run_full_frame_gpu(ctx, output_u8, false);
        }
    } else if (r->graph_execs[u_slot] != nullptr) {
        HALO_HIP_CHECK(hipGraphLaunch(r->graph_execs[u_slot], r->stream));
    } else {
        r->run_full_frame_gpu(ctx, output_u8, false);
    }

    if (output_u8) {
        constexpr size_t out_bytes = 3ull * 512 * 512;
        HALO_HIP_CHECK(hipMemcpyAsync(r->h_pinned_out_u8, ctx.out_rgb_u8, out_bytes,
                                      hipMemcpyDeviceToHost, r->stream));
        HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
        std::memcpy(out_host, r->h_pinned_out_u8, out_bytes);
    } else {
        constexpr size_t out_bytes = 3ull * 512 * 512 * sizeof(float);
        HALO_HIP_CHECK(hipMemcpyAsync(out_host, ctx.out_rgb, out_bytes,
                                      hipMemcpyDeviceToHost, r->stream));
        HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    }
    return 0;
}

}  // namespace

int halo_ditto_renderer_set_composition(HaloDittoRenderer* r, int width, int height,
                                        const uint8_t* bg_rgb24, const float* mask,
                                        const double* inv_affine) {
    if (!r || width <= 0 || height <= 0 || !bg_rgb24 || !mask || !inv_affine) return -1;
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (pixels > r->comp_cap_pixels || width > r->comp_w || height > r->comp_h) {
        for (int s = 0; s < 2; ++s) {
            if (r->h_pinned_comp_out[s] != nullptr) hipHostFree(r->h_pinned_comp_out[s]);
            if (r->d_comp_out[s] != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_out[s]);
            r->h_pinned_comp_out[s] = nullptr;
            r->d_comp_out[s] = nullptr;
        }
        if (r->d_comp_bg != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_bg);
        if (r->d_comp_mask != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_mask);
        if (r->d_comp_dx != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_dx);
        if (r->d_comp_dy != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_dy);
        if (r->d_comp_rx != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_rx);
        if (r->d_comp_ry != nullptr) dittoc::halo_gpu_free(r->alloc_mode, r->d_comp_ry);
        r->d_comp_bg = nullptr; r->d_comp_mask = nullptr;
        r->d_comp_dx = nullptr; r->d_comp_dy = nullptr;
        r->d_comp_rx = nullptr; r->d_comp_ry = nullptr;
        r->comp_cap_pixels = 0;

        if (dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_bg), pixels * 3) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_mask), pixels * sizeof(float)) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_dx), static_cast<size_t>(width) * sizeof(int64_t)) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_dy), static_cast<size_t>(width) * sizeof(int64_t)) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_rx), static_cast<size_t>(height) * sizeof(int64_t)) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_ry), static_cast<size_t>(height) * sizeof(int64_t)) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_out[0]), pixels * 3) != hipSuccess ||
            dittoc::halo_gpu_alloc(r->alloc_mode, reinterpret_cast<void**>(&r->d_comp_out[1]), pixels * 3) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&r->h_pinned_comp_out[0]), pixels * 3) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&r->h_pinned_comp_out[1]), pixels * 3) != hipSuccess) {
            return -1;
        }
        r->comp_cap_pixels = pixels;
    }
    r->comp_w = width;
    r->comp_h = height;

    std::vector<int64_t> h_dx(width), h_dy(width), h_rx(height), h_ry(height);
    for (int x = 0; x < width; ++x) {
        h_dx[x] = static_cast<int64_t>(std::nearbyint(inv_affine[0] * static_cast<double>(x) * 1024.0));
        h_dy[x] = static_cast<int64_t>(std::nearbyint(inv_affine[3] * static_cast<double>(x) * 1024.0));
    }
    for (int y = 0; y < height; ++y) {
        h_rx[y] = static_cast<int64_t>(std::nearbyint((inv_affine[1] * static_cast<double>(y) + inv_affine[2]) * 1024.0)) + 16;
        h_ry[y] = static_cast<int64_t>(std::nearbyint((inv_affine[4] * static_cast<double>(y) + inv_affine[5]) * 1024.0)) + 16;
    }

    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_bg, bg_rgb24, pixels * 3, hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_mask, mask, pixels * sizeof(float), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_dx, h_dx.data(), static_cast<size_t>(width) * sizeof(int64_t), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_dy, h_dy.data(), static_cast<size_t>(width) * sizeof(int64_t), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_rx, h_rx.data(), static_cast<size_t>(height) * sizeof(int64_t), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_comp_ry, h_ry.data(), static_cast<size_t>(height) * sizeof(int64_t), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_warmup_u8(HaloDittoRenderer* r) {
    if (!r) return -1;
    const int u_slot = 1;
    if (r->graph_execs[u_slot] != nullptr) return 0;
    const RenderCtx ctx = r->make_ctx(1);
    // Zero-init persistent source inputs for safe dummy warmup + capture
    HALO_HIP_CHECK(hipMemsetAsync(r->d_app_f16, 0, 32ull * kVoxels * sizeof(__half), r->stream));
    HALO_HIP_CHECK(hipMemsetAsync(r->d_compressed, 0, 4ull * kVoxels * sizeof(__half), r->stream));
    HALO_HIP_CHECK(hipMemsetAsync(r->d_source_kp, 0, 63 * sizeof(float), r->stream));
    HALO_HIP_CHECK(hipMemsetAsync(r->d_source_hm, 0, 21ull * kVoxels * sizeof(float), r->stream));
    HALO_HIP_CHECK(hipMemsetAsync(r->d_driving_kp, 0, 63 * sizeof(float), r->stream));
    if (!r->graph_warmed[u_slot]) {
        r->run_full_frame_gpu(ctx, true, false);
        r->graph_warmed[u_slot] = true;
    }
    if (r->graph_enabled && r->graph_ok[u_slot] && r->graph_execs[u_slot] == nullptr) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(r->stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            r->run_full_frame_gpu(ctx, true, false);
            if (hipStreamEndCapture(r->stream, &graph) == hipSuccess && graph != nullptr) {
                if (hipGraphInstantiate(&r->graph_execs[u_slot], graph, nullptr, nullptr, 0) != hipSuccess) {
                    r->graph_execs[u_slot] = nullptr;
                    r->graph_ok[u_slot] = false;
                }
                hipGraphDestroy(graph);
            } else {
                if (graph != nullptr) hipGraphDestroy(graph);
                r->graph_ok[u_slot] = false;
            }
        } else {
            r->graph_ok[u_slot] = false;
        }
    }
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_submit_composited(HaloDittoRenderer* r, const float* driving_kp, int slot) {
    if (!r || !r->source_ready || !driving_kp || r->comp_w <= 0 || r->comp_h <= 0 || (slot != 0 && slot != 1)) {
        return -1;
    }
    const int u_slot = 1;
    const RenderCtx ctx = r->make_ctx(1);

    constexpr size_t kp_bytes = 63 * sizeof(float);
    std::memcpy(r->h_pinned_dkp[slot], driving_kp, kp_bytes);
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_driving_kp, r->h_pinned_dkp[slot], kp_bytes,
                                  hipMemcpyHostToDevice, r->stream));

    if (!r->graph_warmed[u_slot]) {
        r->run_full_frame_gpu(ctx, true, r->profile);
        r->graph_warmed[u_slot] = true;
    } else if (r->graph_enabled && r->graph_ok[u_slot] && r->graph_execs[u_slot] == nullptr) {
        hipGraph_t graph = nullptr;
        const hipError_t cap_beg = hipStreamBeginCapture(r->stream, hipStreamCaptureModeThreadLocal);
        if (cap_beg == hipSuccess) {
            r->run_full_frame_gpu(ctx, true, false);
            const hipError_t cap_end = hipStreamEndCapture(r->stream, &graph);
            if (cap_end == hipSuccess && graph != nullptr) {
                const hipError_t inst = hipGraphInstantiate(&r->graph_execs[u_slot], graph, nullptr, nullptr, 0);
                hipGraphDestroy(graph);
                if (inst == hipSuccess && r->graph_execs[u_slot] != nullptr) {
                    HALO_HIP_CHECK(hipGraphLaunch(r->graph_execs[u_slot], r->stream));
                } else {
                    r->graph_execs[u_slot] = nullptr;
                    r->graph_ok[u_slot] = false;
                    r->run_full_frame_gpu(ctx, true, false);
                }
            } else {
                if (graph != nullptr) hipGraphDestroy(graph);
                r->graph_ok[u_slot] = false;
                r->run_full_frame_gpu(ctx, true, false);
            }
        } else {
            r->graph_ok[u_slot] = false;
            r->run_full_frame_gpu(ctx, true, false);
        }
    } else if (r->graph_execs[u_slot] != nullptr) {
        HALO_HIP_CHECK(hipGraphLaunch(r->graph_execs[u_slot], r->stream));
    } else {
        r->run_full_frame_gpu(ctx, true, false);
    }

    const dim3 cgrid(static_cast<unsigned int>((r->comp_w + 31) / 32),
                     static_cast<unsigned int>((r->comp_h + 7) / 8));
    const dim3 cblk(32, 8);
    dittoc::composite_paste_back_u8_kernel<<<cgrid, cblk, 0, r->stream>>>(
        ctx.out_rgb_u8, r->d_comp_bg, r->d_comp_mask,
        r->d_comp_dx, r->d_comp_dy, r->d_comp_rx, r->d_comp_ry,
        r->d_comp_out[slot], r->comp_w, r->comp_h);

    const size_t out_bytes = static_cast<size_t>(r->comp_w) * static_cast<size_t>(r->comp_h) * 3;
    HALO_HIP_CHECK(hipEventRecord(r->ev_comp_done[slot], r->stream));
    HALO_HIP_CHECK(hipStreamWaitEvent(r->copy_stream, r->ev_comp_done[slot], 0));
    HALO_HIP_CHECK(hipMemcpyAsync(r->h_pinned_comp_out[slot], r->d_comp_out[slot], out_bytes,
                                  hipMemcpyDeviceToHost, r->copy_stream));
    HALO_HIP_CHECK(hipEventRecord(r->ev_d2h_done[slot], r->copy_stream));
    return 0;
}

int halo_ditto_renderer_collect_composited(HaloDittoRenderer* r, int slot, uint8_t* out_rgb24) {
    if (!r || !out_rgb24 || (slot != 0 && slot != 1) || r->comp_w <= 0 || r->comp_h <= 0) {
        return -1;
    }
    const size_t out_bytes = static_cast<size_t>(r->comp_w) * static_cast<size_t>(r->comp_h) * 3;
    HALO_HIP_CHECK(hipEventSynchronize(r->ev_d2h_done[slot]));
    std::memcpy(out_rgb24, r->h_pinned_comp_out[slot], out_bytes);
    return 0;
}

int halo_ditto_renderer_render_composited_rgb24(HaloDittoRenderer* r, const float* driving_kp,
                                                uint8_t* out_rgb24) {
    if (halo_ditto_renderer_submit_composited(r, driving_kp, 0) != 0) return -1;
    return halo_ditto_renderer_collect_composited(r, 0, out_rgb24);
}

int halo_ditto_renderer_render_frame(HaloDittoRenderer* r, const float* driving_kp, float* out_rgb) {
    return render_batch_impl(r, driving_kp, 1, out_rgb, false);
}

int halo_ditto_renderer_render_batch(HaloDittoRenderer* r, const float* driving_kp_bx63, int batch,
                                     float* out_rgb_bx3x512x512) {
    return render_batch_impl(r, driving_kp_bx63, batch, out_rgb_bx3x512x512, false);
}

int halo_ditto_renderer_render_batch_u8(HaloDittoRenderer* r, const float* driving_kp_bx63, int batch,
                                        uint8_t* out_rgb_u8_bx3x512x512) {
    return render_batch_impl(r, driving_kp_bx63, batch, out_rgb_u8_bx3x512x512, true);
}

int halo_ditto_renderer_stitch(HaloDittoRenderer* r, const float* source_kp, const float* driving_kp, float* out_kp) {
    if (!r || !source_kp || !driving_kp || !out_kp) return -1;
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_source_kp, source_kp, 63 * sizeof(float), hipMemcpyHostToDevice, r->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_driving_kp, driving_kp, 63 * sizeof(float), hipMemcpyHostToDevice, r->stream));
    dittoc::stitch_mlp_kernel<<<1, 128, 0, r->stream>>>(
        r->d_source_kp, r->d_driving_kp,
        r->stitch_w[0], r->stitch_b[0],
        r->stitch_w[1], r->stitch_b[1],
        r->stitch_w[2], r->stitch_b[2],
        r->stitch_w[3], r->stitch_b[3],
        r->d_stitched_kp);
    HALO_HIP_CHECK(hipMemcpyAsync(out_kp, r->d_stitched_kp, 63 * sizeof(float), hipMemcpyDeviceToHost, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_warp_only(HaloDittoRenderer* r, const float* appearance, const float* source_kp,
                                  const float* driving_kp_stitched, float* out_warped) {
    if (!r || !appearance || !source_kp || !driving_kp_stitched || !out_warped) return -1;
    if (halo_ditto_renderer_set_source(r, appearance, source_kp) != 0) return -1;
    HALO_HIP_CHECK(hipMemcpyAsync(r->d_driving_kp, driving_kp_stitched, 63 * sizeof(float),
                                  hipMemcpyHostToDevice, r->stream));
    const RenderCtx ctx = r->make_ctx(1);
    r->run_warp_core(ctx, false, false);
    float* d_tmp = r->arena_ptr<float>(0);
    const size_t n = 256 * 64 * 64;
    dittoc::f16_to_f32_kernel<<<grid_for(n), 256, 0, r->stream>>>(ctx.warp_out, d_tmp, n);
    HALO_HIP_CHECK(hipMemcpyAsync(out_warped, d_tmp, n * sizeof(float), hipMemcpyDeviceToHost, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_decode_only(HaloDittoRenderer* r, const float* warped_256x64x64, float* out_rgb) {
    if (!r || !warped_256x64x64 || !out_rgb) return -1;
    const RenderCtx ctx = r->make_ctx(1);
    float* d_tmp = r->arena_ptr<float>(0);
    const size_t n = 256 * 64 * 64;
    HALO_HIP_CHECK(hipMemcpyAsync(d_tmp, warped_256x64x64, n * sizeof(float), hipMemcpyHostToDevice, r->stream));
    dittoc::f32_to_f16_kernel<<<grid_for(n), 256, 0, r->stream>>>(d_tmp, ctx.warp_out, n);
    r->run_decoder_core(ctx, ctx.warp_out, false, false);
    HALO_HIP_CHECK(hipMemcpyAsync(out_rgb, ctx.out_rgb, 3 * 512 * 512 * sizeof(float),
                                  hipMemcpyDeviceToHost, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_extract_appearance(HaloDittoRenderer* r,
                                           const float* crop_rgb_3x256x256,
                                           float* out_appearance) {
    if (!r || !crop_rgb_3x256x256 || !out_appearance) return -1;

    // Carve non-overlapping slices inside d_arena (96 MiB):
    //   d_app_a: 0..16 MiB, d_app_b: 16..32 MiB, d_app_c: 32..40 MiB, d_io_f32: 48..56 MiB
    __half* d_app_a = r->arena_ptr<__half>(0);
    __half* d_app_b = r->arena_ptr<__half>(16ull << 20);
    __half* d_app_c = r->arena_ptr<__half>(32ull << 20);
    float* d_io_f32 = r->arena_ptr<float>(48ull << 20);

    constexpr size_t kInElems = 3 * 256 * 256;
    HALO_HIP_CHECK(hipMemcpyAsync(d_io_f32, crop_rgb_3x256x256, kInElems * sizeof(float),
                                  hipMemcpyHostToDevice, r->stream));
    dittoc::f32_to_f16_kernel<<<grid_for(kInElems), 256, 0, r->stream>>>(d_io_f32, d_app_b, kInElems);

    // first: [3,256,256] -> [64,256,256] (BN+ReLU)
    r->run_conv2d(d_app_b, r->app_first, 256, 256, d_app_a, 1);
    // down_blocks.0: [64,256,256] -> [128,256,256] -> AvgPool2d -> [128,128,128]
    r->run_conv2d(d_app_a, r->app_down[0], 256, 256, d_app_b, 1);
    dittoc::avgpool2d_2x2_s2_f16_kernel<<<grid_for(128 * 128 * 128), 256, 0, r->stream>>>(
        d_app_b, d_app_a, 128, 256, 256);
    // down_blocks.1: [128,128,128] -> [256,128,128] -> AvgPool2d -> [256,64,64]
    r->run_conv2d(d_app_a, r->app_down[1], 128, 128, d_app_b, 1);
    dittoc::avgpool2d_2x2_s2_f16_kernel<<<grid_for(256 * 64 * 64), 256, 0, r->stream>>>(
        d_app_b, d_app_a, 256, 128, 128);
    // second: [256,64,64] -> [512,64,64] == [32,16,64,64]
    r->run_conv2d(d_app_a, r->app_second, 64, 64, d_app_b);

    // 6x pre-activation ResBlock3D: BN -> ReLU -> conv1 -> BN -> ReLU -> conv2 + residual
    constexpr size_t kAppElems = 32 * kVoxels;
    for (int i = 0; i < 6; ++i) {
        const auto& rb = r->app_res[i];
        dittoc::bn_relu_out_f16_kernel<<<grid_for(kAppElems), 256, 0, r->stream>>>(
            d_app_b, rb.n1_scale, rb.n1_shift, d_app_a, 32, kVoxels);
        r->run_conv3d(d_app_a, rb.conv1, 16, 64, 64, d_app_c, 0);
        dittoc::bn_relu_out_f16_kernel<<<grid_for(kAppElems), 256, 0, r->stream>>>(
            d_app_c, rb.n2_scale, rb.n2_shift, d_app_a, 32, kVoxels);
        r->run_conv3d(d_app_a, rb.conv2, 16, 64, 64, d_app_c, 0);
        dittoc::add_f16_kernel<<<grid_for(kAppElems), 256, 0, r->stream>>>(
            d_app_b, d_app_c, d_app_b, kAppElems);
    }

    dittoc::f16_to_f32_kernel<<<grid_for(kAppElems), 256, 0, r->stream>>>(d_app_b, d_io_f32, kAppElems);
    HALO_HIP_CHECK(hipMemcpyAsync(out_appearance, d_io_f32, kAppElems * sizeof(float),
                                  hipMemcpyDeviceToHost, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_extract_motion(HaloDittoRenderer* r,
                                       const float* crop_rgb_3x256x256,
                                       float* out_pitch_66, float* out_yaw_66,
                                       float* out_roll_66, float* out_t_3,
                                       float* out_exp_63, float* out_scale_1,
                                       float* out_kp_63) {
    if (!r || !crop_rgb_3x256x256 || !out_pitch_66 || !out_yaw_66 || !out_roll_66 ||
        !out_t_3 || !out_exp_63 || !out_scale_1 || !out_kp_63) {
        return -1;
    }

    __half* d_pool_f16 = r->arena_ptr<__half>(23ull << 20) + 2048;
    float* d_heads_out = r->arena_ptr<float>(24ull << 20);
    r->run_convnext(r->mot_cn, true, crop_rgb_3x256x256, 256, nullptr, d_pool_f16);

    float* host_ptrs[7] = {
        out_pitch_66, out_yaw_66, out_roll_66, out_t_3, out_exp_63, out_scale_1, out_kp_63
    };
    for (int i = 0; i < 7; ++i) {
        const auto& hd = r->mot_heads[i];
        float* dst_i = d_heads_out + i * 128;
        r->gemm.run_linear_f32(d_pool_f16, hd.w, dst_i, 1, hd.out, 768, r->stream);
        dittoc::add_bias_1d_f32_kernel<<<1, 128, 0, r->stream>>>(dst_i, hd.b, hd.out);
        HALO_HIP_CHECK(hipMemcpyAsync(host_ptrs[i], dst_i, hd.out * sizeof(float),
                                      hipMemcpyDeviceToHost, r->stream));
    }
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

int halo_ditto_renderer_extract_landmarks203(HaloDittoRenderer* r,
                                             const float* crop_rgb_3x224x224,
                                             float* out_406) {
    if (!r || !crop_rgb_3x224x224 || !out_406) return -1;

    __half* d_concat_f16 = r->arena_ptr<__half>(23ull << 20) + 2048;
    float* d_pts_out = r->arena_ptr<float>(24ull << 20);
    r->run_convnext(r->lm_cn, false, crop_rgb_3x224x224, 224, &r->lm_norm_s3, d_concat_f16);

    r->gemm.run_linear_f32(d_concat_f16, r->lm_fc_pts.w, d_pts_out, 1, 406, 1152, r->stream);
    dittoc::add_bias_1d_f32_kernel<<<4, 128, 0, r->stream>>>(d_pts_out, r->lm_fc_pts.b, 406);
    HALO_HIP_CHECK(hipMemcpyAsync(out_406, d_pts_out, 406 * sizeof(float),
                                  hipMemcpyDeviceToHost, r->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(r->stream));
    return 0;
}

}  // extern "C"
