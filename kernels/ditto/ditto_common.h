// Shared HIP helpers for DITTO: cached/autotuned hipBLASLt F16 GEMM (F32 accumulate),
// zero-division 2D-grid im2col Conv2D/Conv3D, WMMA 7x7x7 Conv3D, direct 7x7 Conv2D,
// 3D trilinear grid_sample, in-place SPADE InstanceNorm, and elementwise ops.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace dittoc {

using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));

static __global__ void maxdiff_kernel(const float* __restrict__ a, const float* __restrict__ b, size_t n, int* out) {
    float d = 0.0f, m = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        d = fmaxf(d, fabsf(a[i] - b[i]));
        m = fmaxf(m, fabsf(b[i]));
    }
    if (d > 0.0f) atomicMax(out, __float_as_int(d));
    if (m > 0.0f) atomicMax(out + 1, __float_as_int(m));
}

static __global__ void maxdiff_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b, size_t n, int* out) {
    float d = 0.0f, m = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float fa = __half2float(a[i]);
        const float fb = __half2float(b[i]);
        d = fmaxf(d, fabsf(fa - fb));
        m = fmaxf(m, fabsf(fb));
    }
    if (d > 0.0f) atomicMax(out, __float_as_int(d));
    if (m > 0.0f) atomicMax(out + 1, __float_as_int(m));
}

inline int bucket_m(int M) { return M <= 32 ? M : (M + 31) / 32 * 32; }

enum class AllocMode { Vram = 0, GttNonCoherent = 1, GttCoherent = 2, Managed = 3 };

inline AllocMode parse_alloc_mode() {
    const char* env = std::getenv("DITTO_ALLOC_MODE");
    if (!env || !*env || std::strcmp(env, "gtt_nc") == 0) return AllocMode::GttNonCoherent;
    if (std::strcmp(env, "vram") == 0) return AllocMode::Vram;
    if (std::strcmp(env, "gtt_coh") == 0) return AllocMode::GttCoherent;
    if (std::strcmp(env, "managed") == 0) return AllocMode::Managed;
    return AllocMode::GttNonCoherent;
}

inline const char* alloc_mode_name(AllocMode m) {
    switch (m) {
        case AllocMode::GttNonCoherent: return "gtt_nc";
        case AllocMode::GttCoherent: return "gtt_coh";
        case AllocMode::Managed: return "managed";
        default: return "vram";
    }
}

inline hipError_t halo_gpu_alloc(AllocMode m, void** p, size_t bytes) {
    switch (m) {
        case AllocMode::GttNonCoherent: return hipHostMalloc(p, bytes, hipHostMallocNonCoherent);
        case AllocMode::GttCoherent:    return hipHostMalloc(p, bytes, hipHostMallocDefault);
        case AllocMode::Managed:        return hipMallocManaged(p, bytes);
        default:                        return hipMalloc(p, bytes);
    }
}

inline void halo_gpu_free(AllocMode m, void* p) {
    if (!p) return;
    if (m == AllocMode::GttNonCoherent || m == AllocMode::GttCoherent) {
        hipHostFree(p);
    } else {
        hipFree(p);
    }
}

// -----------------------------------------------------------------------------
// Persistent hipBLASLt algorithm tune store
// -----------------------------------------------------------------------------
struct StoredAlgo {
    uint8_t data[16];
    uint64_t ws;
};

struct TuneStore {
    std::mutex mu;
    std::string path, fp;
    bool loaded = false;
    std::unordered_map<uint64_t, StoredAlgo> map;
};

inline TuneStore& tune_store() {
    static TuneStore s;
    return s;
}

inline uint64_t fnv1a(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline void tune_store_set_path(const char* path) {
    TuneStore& s = tune_store();
    std::lock_guard<std::mutex> lk(s.mu);
    s.path = path != nullptr ? path : "";
    s.loaded = false;
    s.map.clear();
}

inline std::string tune_fingerprint(hipblasLtHandle_t h) {
    int v = 0, rt = 0, dev = 0;
    hipblasLtGetVersion(h, &v);
    hipRuntimeGetVersion(&rt);
    hipGetDevice(&dev);
    hipDeviceProp_t pr;
    std::memset(&pr, 0, sizeof(pr));
    hipGetDeviceProperties(&pr, dev);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "ditto-gemm-tune/1 hipblaslt=%d hip=%d arch=%s", v, rt, pr.gcnArchName);
    return buf;
}

inline void tune_load_locked(TuneStore& s, const std::string& fp) {
    if (s.loaded) return;
    s.loaded = true;
    s.fp = fp;
    if (s.path.empty()) {
        if (const char* e = std::getenv("DITTO_TUNE_CACHE")) s.path = e;
        if (s.path.empty()) return;
    }
    FILE* f = std::fopen(s.path.c_str(), "rb");
    if (f == nullptr) return;
    std::vector<uint8_t> b;
    uint8_t chunk[4096];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) b.insert(b.end(), chunk, chunk + n);
    std::fclose(f);
    auto reject = [&](const char* why) {
        std::fprintf(stderr, "ditto tune cache %s ignored: %s\n", s.path.c_str(), why);
        s.map.clear();
    };
    if (b.size() < 8 + 4 + 4 + 8 || std::memcmp(b.data(), "DTOT", 4) != 0) return reject("bad header");
    uint64_t sum = 0;
    std::memcpy(&sum, b.data() + b.size() - 8, 8);
    if (fnv1a(b.data(), b.size() - 8) != sum) return reject("checksum mismatch");
    size_t o = 8;
    uint32_t fl = 0, cnt = 0;
    std::memcpy(&fl, b.data() + o, 4);
    o += 4;
    if (fl > 1024 || o + fl + 4 > b.size() - 8) return reject("bad fingerprint length");
    const std::string got(reinterpret_cast<const char*>(b.data() + o), fl);
    o += fl;
    if (got != fp) return reject("library or GPU changed since cache was written");
    std::memcpy(&cnt, b.data() + o, 4);
    o += 4;
    if (o + static_cast<size_t>(cnt) * 32 != b.size() - 8) return reject("bad entry count");
    for (uint32_t i = 0; i < cnt; ++i, o += 32) {
        uint64_t key = 0;
        StoredAlgo a{};
        std::memcpy(&key, b.data() + o, 8);
        std::memcpy(a.data, b.data() + o + 8, 16);
        std::memcpy(&a.ws, b.data() + o + 24, 8);
        s.map[key] = a;
    }
    if (std::getenv("DITTO_TUNE_LOG"))
        std::fprintf(stderr, "ditto tune cache %s: %u entries loaded\n", s.path.c_str(), cnt);
}

inline void tune_save_locked(TuneStore& s) {
    if (s.path.empty()) return;
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) {
        b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
    };
    const uint32_t ver = 1, fl = static_cast<uint32_t>(s.fp.size()), cnt = static_cast<uint32_t>(s.map.size());
    put("DTOT", 4);
    put(&ver, 4);
    put(&fl, 4);
    put(s.fp.data(), fl);
    put(&cnt, 4);
    for (const auto& kv : s.map) {
        put(&kv.first, 8);
        put(kv.second.data, 16);
        put(&kv.second.ws, 8);
    }
    const uint64_t sum = fnv1a(b.data(), b.size());
    put(&sum, 8);
    const std::string tmp = s.path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "ditto tune cache: cannot write %s (continuing without persistence)\n", tmp.c_str());
        s.path.clear();
        return;
    }
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!ok || std::rename(tmp.c_str(), s.path.c_str()) != 0) {
        std::remove(tmp.c_str());
        std::fprintf(stderr, "ditto tune cache: write failed (continuing)\n");
        s.path.clear();
    }
}

// -----------------------------------------------------------------------------
// hipBLASLt F16 GEMM (F32 accumulate)
// -----------------------------------------------------------------------------
struct GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

struct Gemm {
    hipblasLtHandle_t handle = nullptr;
    std::unordered_map<uint64_t, GemmPlan> cache;
    void* ws = nullptr;
    size_t ws_sz = 32u << 20;
    AllocMode gemm_alloc_mode = parse_alloc_mode();
    bool tune = std::getenv("DITTO_NOTUNE") == nullptr;
    bool tune_log = std::getenv("DITTO_TUNE_LOG") != nullptr;

    bool init() {
        if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) return false;
        return halo_gpu_alloc(gemm_alloc_mode, &ws, ws_sz) == hipSuccess;
    }
    void destroy() {
        for (auto& kv : cache) {
            hipblasLtMatmulDescDestroy(kv.second.desc);
            hipblasLtMatrixLayoutDestroy(kv.second.la);
            hipblasLtMatrixLayoutDestroy(kv.second.lb);
            hipblasLtMatrixLayoutDestroy(kv.second.lc);
        }
        cache.clear();
        if (ws != nullptr) halo_gpu_free(gemm_alloc_mode, ws);
        if (handle != nullptr) hipblasLtDestroy(handle);
        ws = nullptr;
        handle = nullptr;
    }

    hipblasLtMatmulAlgo_t select_algo(uint64_t bkey, hipblasLtMatmulDesc_t desc,
                                      hipblasLtMatrixLayout_t la, hipblasLtMatrixLayout_t lb,
                                      hipblasLtMatrixLayout_t lc,
                                      const void* A, const void* B, void* C,
                                      size_t out_elems, bool out_is_f16,
                                      int tag_m, int tag_n, int tag_k, hipStream_t stream) {
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        constexpr int kReq = 64;
        hipblasLtMatmulHeuristicResult_t heur[kReq];
        int ret = 0;
        hipblasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, lc, pref, kReq, heur, &ret);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            std::fprintf(stderr, "ditto hipBLASLt: no heuristic for M=%d N=%d K=%d\n", tag_m, tag_n, tag_k);
            std::exit(1);
        }

        const float alpha = 1.0f, beta = 0.0f;
        {
            TuneStore& ts = tune_store();
            std::lock_guard<std::mutex> lk(ts.mu);
            tune_load_locked(ts, tune_fingerprint(handle));
            const auto it2 = ts.map.find(bkey);
            if (it2 != ts.map.end() && it2->second.ws <= ws_sz) {
                hipblasLtMatmulAlgo_t cand{};
                std::memcpy(cand.data, it2->second.data, 16);
                cand.max_workspace_bytes = static_cast<size_t>(it2->second.ws);
                const size_t elem_sz = out_is_f16 ? 2 : 4;
                void* ref = nullptr;
                void* cand_buf = nullptr;
                int* res = nullptr;
                bool good = halo_gpu_alloc(gemm_alloc_mode, &ref, out_elems * elem_sz) == hipSuccess &&
                            halo_gpu_alloc(gemm_alloc_mode, &cand_buf, out_elems * elem_sz) == hipSuccess &&
                            halo_gpu_alloc(gemm_alloc_mode, reinterpret_cast<void**>(&res), 8) == hipSuccess;
                if (good) {
                    hipMemsetAsync(ref, 0, out_elems * elem_sz, stream);
                    hipMemsetAsync(cand_buf, 0, out_elems * elem_sz, stream);
                    good = hipblasLtMatmul(handle, desc, &alpha, A, la, B, lb, &beta, ref, lc, ref, lc,
                                           &heur[0].algo, ws, ws_sz, stream) == HIPBLAS_STATUS_SUCCESS;
                }
                if (good)
                    good = hipblasLtMatmul(handle, desc, &alpha, A, la, B, lb, &beta, cand_buf, lc, cand_buf, lc,
                                           &cand, ws, ws_sz, stream) == HIPBLAS_STATUS_SUCCESS;
                if (good) {
                    hipMemsetAsync(res, 0, 8, stream);
                    if (out_is_f16)
                        maxdiff_f16_kernel<<<256, 256, 0, stream>>>(
                            static_cast<const __half*>(cand_buf), static_cast<const __half*>(ref), out_elems, res);
                    else
                        maxdiff_kernel<<<256, 256, 0, stream>>>(
                            static_cast<const float*>(cand_buf), static_cast<const float*>(ref), out_elems, res);
                    int h[2] = {0, 0};
                    hipMemcpyAsync(h, res, 8, hipMemcpyDeviceToHost, stream);
                    hipStreamSynchronize(stream);
                    float d = 0.0f, m = 0.0f;
                    std::memcpy(&d, &h[0], 4);
                    std::memcpy(&m, &h[1], 4);
                    good = hipGetLastError() == hipSuccess && (m == 0.0f ? d == 0.0f : d <= 5e-3f * m);
                }
                if (ref != nullptr) halo_gpu_free(gemm_alloc_mode, ref);
                if (cand_buf != nullptr) halo_gpu_free(gemm_alloc_mode, cand_buf);
                if (res != nullptr) halo_gpu_free(gemm_alloc_mode, res);
                hipGetLastError();
                if (good) return cand;
                ts.map.erase(bkey);
            }
        }

        int best = 0;
        if (tune && ret > 1) {
            void* tmp = nullptr;
            if (halo_gpu_alloc(gemm_alloc_mode, &tmp, out_elems * (out_is_f16 ? 2 : 4)) != hipSuccess) tmp = nullptr;
            void* dst = tmp ? tmp : C;
            hipEvent_t ev0, ev1;
            hipEventCreate(&ev0);
            hipEventCreate(&ev1);
            constexpr int reps = 5;
            float best_ms = 1e30f;
            for (int i = 0; i < ret; ++i) {
                if (hipblasLtMatmul(handle, desc, &alpha, A, la, B, lb, &beta, dst, lc, dst, lc,
                                    &heur[i].algo, ws, ws_sz, stream) != HIPBLAS_STATUS_SUCCESS)
                    continue;
                hipStreamSynchronize(stream);
                float samples[reps];
                for (int r = 0; r < reps; ++r) {
                    hipEventRecord(ev0, stream);
                    hipblasLtMatmul(handle, desc, &alpha, A, la, B, lb, &beta, dst, lc, dst, lc,
                                    &heur[i].algo, ws, ws_sz, stream);
                    hipEventRecord(ev1, stream);
                    hipEventSynchronize(ev1);
                    hipEventElapsedTime(&samples[r], ev0, ev1);
                }
                std::sort(samples, samples + reps);
                const float ms = samples[reps / 2];
                if (ms < best_ms) {
                    best_ms = ms;
                    best = i;
                }
            }
            hipEventDestroy(ev0);
            hipEventDestroy(ev1);
            if (tmp) halo_gpu_free(gemm_alloc_mode, tmp);
            if (tune_log)
                std::fprintf(stderr, "DITTO_TUNE M=%d N=%d K=%d algos=%d best=#%d %.3f ms\n",
                             tag_m, tag_n, tag_k, ret, best, best_ms);
        }

        hipblasLtMatmulAlgo_t chosen = heur[best].algo;
        TuneStore& ts = tune_store();
        std::lock_guard<std::mutex> lk(ts.mu);
        StoredAlgo sa{};
        std::memcpy(sa.data, chosen.data, 16);
        sa.ws = static_cast<uint64_t>(chosen.max_workspace_bytes);
        ts.map[bkey] = sa;
        tune_save_locked(ts);
        return chosen;
    }

    // Row-major Linear: C[M, N] (F32) = A[M, K] (F16) @ W[N, K]^T (F16)
    void run_linear_f32(const __half* A, const __half* W, float* C, int M, int N, int K, hipStream_t stream) {
        const uint64_t key = (1ull << 62) | (static_cast<uint64_t>(M) << 40) |
                             (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        const uint64_t bkey = (1ull << 62) | (static_cast<uint64_t>(bucket_m(M)) << 40) |
                              (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, K, N, K);
            hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16F, K, M, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_32F, N, M, N);
            p.algo = select_algo(bkey, p.desc, p.la, p.lb, p.lc, W, A, C,
                                 static_cast<size_t>(M) * N, false, M, N, K, stream);
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const float alpha = 1.0f, beta = 0.0f;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, W, p.la, A, p.lb, &beta,
                                                   C, p.lc, C, p.lc, &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ditto hipBLASLt linear failed (%d) M=%d N=%d K=%d\n",
                         static_cast<int>(st), M, N, K);
            std::exit(1);
        }
    }

    // Row-major Linear: C[M, N] (F32) = A[M, K] (F32) @ W[N, K]^T (F32)
    void run_linear_f32_f32(const float* A, const float* W, float* C, int M, int N, int K, hipStream_t stream) {
        const uint64_t key = (3ull << 62) | (static_cast<uint64_t>(M) << 40) |
                             (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        const uint64_t bkey = (3ull << 62) | (static_cast<uint64_t>(bucket_m(M)) << 40) |
                              (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            hipblasLtMatrixLayoutCreate(&p.la, HIP_R_32F, K, N, K);
            hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_32F, K, M, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_32F, N, M, N);
            p.algo = select_algo(bkey, p.desc, p.la, p.lb, p.lc, W, A, C,
                                 static_cast<size_t>(M) * N, false, M, N, K, stream);
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const float alpha = 1.0f, beta = 0.0f;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, W, p.la, A, p.lb, &beta,
                                                   C, p.lc, C, p.lc, &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ditto hipBLASLt f32 linear failed (%d) M=%d N=%d K=%d\n",
                         static_cast<int>(st), M, N, K);
            std::exit(1);
        }
    }

    // Strided batched F32 GEMM (row-major):
    //   transB == true : C[b, M, N] = A[b, M, K] @ B[b, N, K]^T
    //   transB == false: C[b, M, N] = A[b, M, K] @ B[b, K, N]
    void run_batched_f32(const float* A, const float* B, float* C,
                         int batch, int M, int N, int K, bool transB,
                         int64_t strideA, int64_t strideB, int64_t strideC,
                         hipStream_t stream) {
        const uint64_t key = 0xE000000000000000ull ^
                             (static_cast<uint64_t>(batch) << 48) ^
                             (static_cast<uint64_t>(transB ? 1 : 0) << 44) ^
                             (static_cast<uint64_t>(M) << 30) ^
                             (static_cast<uint64_t>(N) << 15) ^
                             static_cast<uint64_t>(K);
        const uint64_t bkey = 0xE000000000000000ull ^
                              (static_cast<uint64_t>(batch) << 48) ^
                              (static_cast<uint64_t>(transB ? 1 : 0) << 44) ^
                              (static_cast<uint64_t>(bucket_m(M)) << 30) ^
                              (static_cast<uint64_t>(N) << 15) ^
                              static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = transB ? HIPBLAS_OP_T : HIPBLAS_OP_N;
            const hipblasOperation_t opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            if (transB) {
                hipblasLtMatrixLayoutCreate(&p.la, HIP_R_32F, K, N, K);
            } else {
                hipblasLtMatrixLayoutCreate(&p.la, HIP_R_32F, N, K, N);
            }
            hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_32F, K, M, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_32F, N, M, N);

            const int32_t b32 = batch;
            hipblasLtMatrixLayoutSetAttribute(p.la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.lb, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.lc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
            hipblasLtMatrixLayoutSetAttribute(p.lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
            hipblasLtMatrixLayoutSetAttribute(p.lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof(strideC));

            p.algo = select_algo(bkey, p.desc, p.la, p.lb, p.lc, B, A, C,
                                 static_cast<size_t>(batch) * M * N, false, M, N, K, stream);
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const float alpha = 1.0f, beta = 0.0f;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, B, p.la, A, p.lb, &beta,
                                                   C, p.lc, C, p.lc, &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ditto hipBLASLt batched f32 failed (%d) B=%d M=%d N=%d K=%d transB=%d\n",
                         static_cast<int>(st), batch, M, N, K, transB ? 1 : 0);
            std::exit(1);
        }
    }

    // Row-major NCHW/NCDHW Conv GEMM: C_row[O, N] (ld=ldc_n) = W_row[O, K] @ Col_row[K, N] + beta * C_row
    void run_conv_nn_f16(const __half* Col, const __half* W, __half* C_tile,
                         int O, int N, int K, int ldc_n, hipStream_t stream, float beta = 0.0f) {
        const uint64_t key = (2ull << 62) ^ (static_cast<uint64_t>(O) << 42) ^
                             (static_cast<uint64_t>(N) << 21) ^ static_cast<uint64_t>(K) ^
                             (static_cast<uint64_t>(ldc_n) * 0x9e3779b97f4a7c15ull);
        const uint64_t bkey = (2ull << 62) ^ (static_cast<uint64_t>(ldc_n == N ? 0 : 1) << 60) ^
                              (static_cast<uint64_t>(O) << 42) ^
                              (static_cast<uint64_t>(bucket_m(N)) << 21) ^ static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = HIPBLAS_OP_N, opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, N, K, N);
            hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16F, K, O, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16F, N, O, ldc_n);
            p.algo = select_algo(bkey, p.desc, p.la, p.lb, p.lc, Col, W, C_tile,
                                 static_cast<size_t>(O) * ldc_n, true, O, N, K, stream);
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const float alpha = 1.0f;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, Col, p.la, W, p.lb, &beta,
                                                   C_tile, p.lc, C_tile, p.lc, &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ditto hipBLASLt conv failed (%d) O=%d N=%d K=%d ldc=%d\n",
                         static_cast<int>(st), O, N, K, ldc_n);
            std::exit(1);
        }
    }

    // Strided batched row-major Conv GEMM (F16 inputs/output, F32 accumulate):
    //   M_row[b, O, N] (ld=ldc_n) = alpha * U_row[b, O, K] (ld=K) @ V_row[b, K, N] (ld=lda_n) + beta * M_row[b]
    void run_batched_conv_nn_f16(const __half* V, const __half* U, __half* M,
                                 int batch, int O, int N, int K,
                                 int lda_n, int ldc_n,
                                 int64_t strideV, int64_t strideU, int64_t strideM,
                                 hipStream_t stream, float beta = 0.0f, float alpha = 1.0f) {
        const uint64_t key = 0xD000000000000000ull ^
                             (static_cast<uint64_t>(batch) << 48) ^
                             (static_cast<uint64_t>(O) << 34) ^
                             (static_cast<uint64_t>(N) << 18) ^
                             static_cast<uint64_t>(K) ^
                             (static_cast<uint64_t>(lda_n) * 0x9e3779b97f4a7c15ull) ^
                             (static_cast<uint64_t>(ldc_n) * 0xbf58476d1ce4e5b9ull) ^
                             (static_cast<uint64_t>(strideV) * 0x94d049bb133111ebull) ^
                             (static_cast<uint64_t>(strideM) * 0xd6e8feb86659fd93ull);
        const uint64_t bkey = 0xD000000000000000ull ^
                              (static_cast<uint64_t>(lda_n == N ? 0 : 1) << 56) ^
                              (static_cast<uint64_t>(ldc_n == N ? 0 : 1) << 55) ^
                              (static_cast<uint64_t>(batch) << 48) ^
                              (static_cast<uint64_t>(O) << 34) ^
                              (static_cast<uint64_t>(bucket_m(N)) << 18) ^
                              static_cast<uint64_t>(K);
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = HIPBLAS_OP_N, opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, N, K, lda_n);
            hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16F, K, O, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16F, N, O, ldc_n);

            const int32_t b32 = batch;
            hipblasLtMatrixLayoutSetAttribute(p.la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.lb, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.lc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32));
            hipblasLtMatrixLayoutSetAttribute(p.la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideV, sizeof(strideV));
            hipblasLtMatrixLayoutSetAttribute(p.lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideU, sizeof(strideU));
            hipblasLtMatrixLayoutSetAttribute(p.lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideM, sizeof(strideM));

            p.algo = select_algo(bkey, p.desc, p.la, p.lb, p.lc, V, U, M,
                                 static_cast<size_t>(batch) * O * ldc_n, true, O, N, K, stream);
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, V, p.la, U, p.lb, &beta,
                                                   M, p.lc, M, p.lc, &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ditto hipBLASLt batched conv failed (%d) B=%d O=%d N=%d K=%d lda=%d ldc=%d\n",
                         static_cast<int>(st), batch, O, N, K, lda_n, ldc_n);
            std::exit(1);
        }
    }
};

// -----------------------------------------------------------------------------
// Type conversions & elementwise kernels
// -----------------------------------------------------------------------------
[[maybe_unused]] static __global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __float2half(src[i]);
    }
}

[[maybe_unused]] static __global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __half2float(src[i]);
    }
}

}  // namespace dittoc
