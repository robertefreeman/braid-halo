// Shared helpers for the SFX kernels: cached, autotuned hipBLASLt F16 GEMM (F32 accumulate, F32 output).
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sfxc {

// out[0] = max |a - b|, out[1] = max |b|  (non-negative floats compare correctly as ints; out is zeroed beforehand)
static __global__ void maxdiff_kernel(const float* __restrict__ a, const float* __restrict__ b, size_t n, int* out) {
    float d = 0.0f, m = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        d = fmaxf(d, fabsf(a[i] - b[i]));
        m = fmaxf(m, fabsf(b[i]));
    }
    if (d > 0.0f) atomicMax(out, __float_as_int(d));
    if (m > 0.0f) atomicMax(out + 1, __float_as_int(m));
}

// Rows are bucketed so one tuned algorithm serves a range of request durations (M = tokens or latent frames changes with every
// 0.19 s of audio). The tuned choice is stored per bucket; each new exact M adopts it only after it launches and matches the
// heuristic default numerically.
inline int bucket_m(int M) { return M <= 32 ? M : (M + 31) / 32 * 32; }

// Streams `n` float4 through the memory system to evict the weight matrix from the 32 MB infinity cache between timings.
static __global__ void flush_kernel(const float4* __restrict__ p, size_t n, float* out) {
    float s = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float4 v = p[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 1234567.0f) *out = s;
}

// ---------------------------------------------------------------------------------------------
// hipBLASLt F16 GEMM, F32 accumulate, F32 output:  C[M,N] = A[M,K] @ W[N,K]^T   (all row-major)
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Process-wide, persisted table of tuned hipBLASLt algorithms (shape -> serialized algo), shared by the DiT, text encoder
// and decoder. The file is only trusted if its fingerprint (hipBLASLt version, GPU arch, HIP runtime) and checksum match;
// every stored algo is additionally re-validated by a real launch before first use, and falls back to tuning if rejected.
// inline functions + function-local statics => one instance across translation units.
// ---------------------------------------------------------------------------------------------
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
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// Where to persist. Empty / nullptr disables persistence (the SFX_TUNE_CACHE env var is used as a fallback for tests).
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
    std::memset(&pr, 0, sizeof pr);
    hipGetDeviceProperties(&pr, dev);
    char buf[512];
    std::snprintf(buf, sizeof buf, "sfx-gemm-tune/1 hipblaslt=%d hip=%d arch=%s", v, rt, pr.gcnArchName);
    return buf;
}

inline void tune_load_locked(TuneStore& s, const std::string& fp) {
    if (s.loaded) return;
    s.loaded = true;
    s.fp = fp;
    if (s.path.empty()) {
        if (const char* e = std::getenv("SFX_TUNE_CACHE")) s.path = e;
        if (s.path.empty()) return;
    }
    FILE* f = std::fopen(s.path.c_str(), "rb");
    if (f == nullptr) return;  // first run: nothing saved yet
    std::vector<uint8_t> b;
    uint8_t chunk[4096];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof chunk, f)) > 0) b.insert(b.end(), chunk, chunk + n);
    std::fclose(f);
    auto reject = [&](const char* why) { std::fprintf(stderr, "sfx tune cache %s ignored: %s\n", s.path.c_str(), why); s.map.clear(); };
    if (b.size() < 8 + 4 + 4 + 8 || std::memcmp(b.data(), "SFXT", 4) != 0) return reject("bad header");
    uint64_t sum;
    std::memcpy(&sum, b.data() + b.size() - 8, 8);
    if (fnv1a(b.data(), b.size() - 8) != sum) return reject("checksum mismatch");
    size_t o = 8;
    uint32_t fl = 0, cnt = 0;
    std::memcpy(&fl, b.data() + o, 4); o += 4;
    if (fl > 1024 || o + fl + 4 > b.size() - 8) return reject("bad fingerprint length");
    const std::string got(reinterpret_cast<const char*>(b.data() + o), fl);
    o += fl;
    if (got != fp) return reject("library or GPU changed since it was written");
    std::memcpy(&cnt, b.data() + o, 4); o += 4;
    if (o + static_cast<size_t>(cnt) * 32 != b.size() - 8) return reject("bad entry count");
    for (uint32_t i = 0; i < cnt; ++i, o += 32) {
        uint64_t key;
        StoredAlgo a;
        std::memcpy(&key, b.data() + o, 8);
        std::memcpy(a.data, b.data() + o + 8, 16);
        std::memcpy(&a.ws, b.data() + o + 24, 8);
        s.map[key] = a;
    }
    if (std::getenv("SFX_TUNE_LOG")) std::fprintf(stderr, "sfx tune cache %s: %u entries loaded\n", s.path.c_str(), cnt);
}

inline void tune_save_locked(TuneStore& s) {
    if (s.path.empty()) return;
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    const uint32_t ver = 1, fl = static_cast<uint32_t>(s.fp.size()), cnt = static_cast<uint32_t>(s.map.size());
    put("SFXT", 4); put(&ver, 4); put(&fl, 4); put(s.fp.data(), fl); put(&cnt, 4);
    for (const auto& kv : s.map) { put(&kv.first, 8); put(kv.second.data, 16); put(&kv.second.ws, 8); }
    const uint64_t sum = fnv1a(b.data(), b.size());
    put(&sum, 8);
    const std::string tmp = s.path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { std::fprintf(stderr, "sfx tune cache: cannot write %s (continuing without persistence)\n", tmp.c_str()); s.path.clear(); return; }
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!ok || std::rename(tmp.c_str(), s.path.c_str()) != 0) { std::remove(tmp.c_str()); std::fprintf(stderr, "sfx tune cache: write failed (continuing)\n"); s.path.clear(); }
}

struct GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t lw = nullptr, la = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

struct Gemm {
    hipblasLtHandle_t handle = nullptr;
    std::unordered_map<uint64_t, GemmPlan> cache;
    void* ws = nullptr;
    size_t ws_sz = 32u << 20;
    bool tune = std::getenv("SFX_NOTUNE") == nullptr;
    bool tune_log = std::getenv("SFX_TUNE_LOG") != nullptr;
    bool hot_tune = std::getenv("SFX_TUNE_HOT") != nullptr;  // force hot-cache tuning everywhere (A/B)
    // Tune with the weight matrix flushed from the 32 MB cache between timings. Right for the DiT (memory-bound, every weight
    // streamed from DRAM once per evaluation); engines that are compute-bound or have small fixed shapes set this to false.
    bool cold_tune = true;

    bool init() {
        if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) return false;
        return hipMalloc(&ws, ws_sz) == hipSuccess;
    }
    void destroy() {
        for (auto& kv : cache) {
            hipblasLtMatmulDescDestroy(kv.second.desc);
            hipblasLtMatrixLayoutDestroy(kv.second.lw);
            hipblasLtMatrixLayoutDestroy(kv.second.la);
            hipblasLtMatrixLayoutDestroy(kv.second.lc);
        }
        cache.clear();
        if (ws != nullptr) hipFree(ws);
        if (handle != nullptr) hipblasLtDestroy(handle);
        ws = nullptr; handle = nullptr;
    }
    void run(const __half* A, const __half* W, float* C, int M, int N, int K, hipStream_t stream) {
        const bool cold = cold_tune && !hot_tune;
        const uint64_t base = (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K) | (cold ? (1ull << 63) : 0ull);
        const uint64_t key = base | (static_cast<uint64_t>(M) << 40);                    // exact plan
        const uint64_t bkey = base | (static_cast<uint64_t>(bucket_m(M)) << 40);         // tuned-algorithm bucket
        auto it = cache.find(key);
        if (it == cache.end()) {
            GemmPlan p{};
            const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            hipblasLtMatrixLayoutCreate(&p.lw, HIP_R_16F, K, N, K);
            hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, K, M, K);
            hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_32F, N, M, N);

            hipblasLtMatmulPreference_t pref;
            hipblasLtMatmulPreferenceCreate(&pref);
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
            constexpr int kReq = 16;
            hipblasLtMatmulHeuristicResult_t heur[kReq];
            int ret = 0;
            hipblasLtMatmulAlgoGetHeuristic(handle, p.desc, p.lw, p.la, p.lc, p.lc, pref, kReq, heur, &ret);
            hipblasLtMatmulPreferenceDestroy(pref);
            if (ret == 0) {
                std::fprintf(stderr, "sfx hipBLASLt: no heuristic for M=%d N=%d K=%d\n", M, N, K);
                std::exit(1);
            }
            const float alpha = 1.0f, beta = 0.0f;
            bool have = false;
            {   // 1) a stored choice for this bucket: adopt it only if it launches AND reproduces the default algorithm's result
                TuneStore& ts = tune_store();
                std::lock_guard<std::mutex> lk(ts.mu);
                tune_load_locked(ts, tune_fingerprint(handle));
                const auto it2 = ts.map.find(bkey);
                if (it2 != ts.map.end() && it2->second.ws <= ws_sz) {
                    hipblasLtMatmulAlgo_t cand{};
                    std::memcpy(cand.data, it2->second.data, 16);
                    cand.max_workspace_bytes = static_cast<size_t>(it2->second.ws);
                    const size_t cn = static_cast<size_t>(M) * N;
                    float* ref = nullptr;
                    int* res = nullptr;
                    bool good = hipMalloc(reinterpret_cast<void**>(&ref), cn * 4) == hipSuccess && hipMalloc(reinterpret_cast<void**>(&res), 8) == hipSuccess;
                    if (good) good = hipblasLtMatmul(handle, p.desc, &alpha, W, p.lw, A, p.la, &beta, ref, p.lc, ref, p.lc, &heur[0].algo, ws, ws_sz, stream) == HIPBLAS_STATUS_SUCCESS;
                    if (good) good = hipblasLtMatmul(handle, p.desc, &alpha, W, p.lw, A, p.la, &beta, C, p.lc, C, p.lc, &cand, ws, ws_sz, stream) == HIPBLAS_STATUS_SUCCESS;
                    if (good) {
                        hipMemsetAsync(res, 0, 8, stream);
                        maxdiff_kernel<<<256, 256, 0, stream>>>(C, ref, cn, res);
                        int h[2] = {0, 0};
                        hipMemcpyAsync(h, res, 8, hipMemcpyDeviceToHost, stream);
                        hipStreamSynchronize(stream);
                        float d, m;
                        std::memcpy(&d, &h[0], 4);
                        std::memcpy(&m, &h[1], 4);
                        good = hipGetLastError() == hipSuccess && m > 0.0f && d <= 2e-3f * m;   // F16 inputs, F32 accumulate: algos agree far below this
                        if (!good && tune_log) std::fprintf(stderr, "SFX_TUNE M=%d N=%d K=%d stored algo differs: max|d|=%g max|ref|=%g\n", M, N, K, d, m);
                    }
                    if (ref != nullptr) hipFree(ref);
                    if (res != nullptr) hipFree(res);
                    hipGetLastError();
                    if (good) {
                        p.algo = cand;
                        have = true;
                        if (tune_log) std::fprintf(stderr, "SFX_TUNE M=%d N=%d K=%d adopted stored algo (bucket %d)\n", M, N, K, bucket_m(M));
                    } else {
                        std::fprintf(stderr, "sfx tune cache: stored algo rejected for M=%d N=%d K=%d, re-tuning\n", M, N, K);
                        ts.map.erase(bkey);
                    }
                }
            }
            if (!have) {
                int best = 0;
                if (tune && ret > 1) {
                    // Benchmark every returned algorithm on the real operands. cold: flush the 32 MB cache before each timed run
                    // (right for memory-bound DiT shapes, where every weight comes from DRAM once per evaluation; a hot-cache
                    // benchmark picks algorithms up to 4x slower in service). Compute-bound engines tune hot, which is much cheaper.
                    constexpr size_t kFlush = 160u << 20;  // 5x the 32 MB cache
                    float4* fb = nullptr;
                    float* fs = nullptr;
                    const bool can_flush = cold && hipMalloc(reinterpret_cast<void**>(&fb), kFlush) == hipSuccess && hipMalloc(reinterpret_cast<void**>(&fs), 4) == hipSuccess;
                    if (can_flush) hipMemsetAsync(fb, 1, kFlush, stream);
                    hipEvent_t ev0, ev1;
                    hipEventCreate(&ev0); hipEventCreate(&ev1);
                    const int reps = can_flush ? 9 : 5;
                    float best_ms = 1e30f, first_ms = 0.0f;
                    for (int i = 0; i < ret; ++i) {
                        if (hipblasLtMatmul(handle, p.desc, &alpha, W, p.lw, A, p.la, &beta, C, p.lc, C, p.lc, &heur[i].algo, ws, ws_sz, stream) != HIPBLAS_STATUS_SUCCESS) continue;
                        hipStreamSynchronize(stream);
                        float samples[9];
                        int ns = 0;
                        for (int r = 0; r < reps; ++r) {
                            if (can_flush) flush_kernel<<<4096, 256, 0, stream>>>(fb, kFlush / 16, fs);
                            hipEventRecord(ev0, stream);
                            hipblasLtMatmul(handle, p.desc, &alpha, W, p.lw, A, p.la, &beta, C, p.lc, C, p.lc, &heur[i].algo, ws, ws_sz, stream);
                            hipEventRecord(ev1, stream);
                            hipEventSynchronize(ev1);
                            float ms = 0.0f;
                            hipEventElapsedTime(&ms, ev0, ev1);
                            samples[ns++] = ms;
                        }
                        for (int a2 = 1; a2 < ns; ++a2)  // median
                            for (int b2 = a2; b2 > 0 && samples[b2] < samples[b2 - 1]; --b2) { float t = samples[b2]; samples[b2] = samples[b2 - 1]; samples[b2 - 1] = t; }
                        const float ms = samples[ns / 2];
                        if (i == 0) first_ms = ms;
                        if (tune_log) std::fprintf(stderr, "SFX_TUNE   M=%d N=%d K=%d algo #%d %.3f ms\n", M, N, K, i, ms);
                        if (ms < best_ms) { best_ms = ms; best = i; }
                    }
                    hipEventDestroy(ev0); hipEventDestroy(ev1);
                    if (fb != nullptr) hipFree(fb);
                    if (fs != nullptr) hipFree(fs);
                    if (tune_log) std::fprintf(stderr, "SFX_TUNE M=%d N=%d K=%d algos=%d best=#%d %.3f ms (default #0 %.3f ms) %.1f TFLOPS %s\n",
                                               M, N, K, ret, best, best_ms, first_ms, 2.0 * M * N * K / (best_ms * 1e-3) / 1e12, can_flush ? "cold" : "hot");
                }
                p.algo = heur[best].algo;
                TuneStore& ts = tune_store();   // 2) remember it for the whole bucket and for the next process
                std::lock_guard<std::mutex> lk(ts.mu);
                StoredAlgo sa;
                std::memcpy(sa.data, p.algo.data, 16);
                sa.ws = static_cast<uint64_t>(p.algo.max_workspace_bytes);
                ts.map[bkey] = sa;
                tune_save_locked(ts);
            }
            it = cache.emplace(key, p).first;
        }
        const GemmPlan& p = it->second;
        const float alpha = 1.0f, beta = 0.0f;
        const hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, W, p.lw, A, p.la, &beta, C, p.lc, C, p.lc,
                                                   &p.algo, ws, ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "sfx hipBLASLtMatmul failed (%d) M=%d N=%d K=%d\n", static_cast<int>(st), M, N, K);
            std::exit(1);
        }
    }
};


}  // namespace sfxc
