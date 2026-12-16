#include "halo_ditto.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> load_bin(const std::string& path, size_t expected_count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Failed to open golden file: %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<float> buf(expected_count);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected_count * sizeof(float)));
    if (!in) {
        std::fprintf(stderr, "Short read on golden file: %s\n", path.c_str());
        std::exit(2);
    }
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string models_dir = argc > 1 ? argv[1] : "/models";
    const std::string golden_dir = argc > 2 ? argv[2] : "/golden/components";

    halo_ditto_set_tune_cache("/out/ditto/ditto_tune.bin");
    const std::string hubert_path = models_dir + "/ditto_hubert.safetensors";

    const auto t0 = std::chrono::steady_clock::now();
    HaloDittoHubert* h = halo_ditto_hubert_create(hubert_path.c_str());
    if (!h) {
        std::fprintf(stderr, "halo_ditto_hubert_create failed\n");
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    float mean = 0.0f, std_val = 0.0f;
    halo_ditto_hubert_input_norm(h, &mean, &std_val);
    std::printf("Loaded HuBERT in %.1f ms (input mean=%.6f std=%.6f)\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(), mean, std_val);

    const auto in_pcm = load_bin(golden_dir + "/hubert_in_w0.bin", HALO_DITTO_HUBERT_IN_SAMPLES);
    const auto expected = load_bin(golden_dir + "/hubert_out_w0.bin",
                                   HALO_DITTO_HUBERT_OUT_TOKENS * HALO_DITTO_HUBERT_HIDDEN);
    std::vector<float> actual(HALO_DITTO_HUBERT_OUT_TOKENS * HALO_DITTO_HUBERT_HIDDEN);

    if (halo_ditto_hubert_encode(h, in_pcm.data(), actual.data()) != 0) {
        return 1;
    }

    double dot = 0.0, aa = 0.0, bb = 0.0, max_abs = 0.0, sq_err = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double b = expected[i];
        if (!std::isfinite(a)) {
            std::fprintf(stderr, "Non-finite HuBERT output at %zu\n", i);
            return 1;
        }
        dot += a * b;
        aa += a * a;
        bb += b * b;
        const double d = a - b;
        max_abs = std::max(max_abs, std::abs(d));
        sq_err += d * d;
    }
    const double cos_sim = dot / std::sqrt(aa * bb);
    const double rmse = std::sqrt(sq_err / actual.size());
    std::printf("[hubert w0] cos=%.6f max_abs=%.6f rmse=%.6f graph=%d\n",
                cos_sim, max_abs, rmse, halo_ditto_hubert_uses_graph(h));

    if (cos_sim < 0.9995) {
        std::fprintf(stderr, "HUBERT PARITY FAILED (cos=%.6f < 0.9995)\n", cos_sim);
        halo_ditto_hubert_destroy(h);
        return 1;
    }

    // Warm benchmark: 50 chunks
    std::vector<double> times_ms;
    times_ms.reserve(50);
    for (int i = 0; i < 50; ++i) {
        const auto a = std::chrono::steady_clock::now();
        if (halo_ditto_hubert_encode(h, in_pcm.data(), actual.data()) != 0) return 1;
        const auto b = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    double sum = 0.0;
    for (double t : times_ms) sum += t;
    std::sort(times_ms.begin(), times_ms.end());
    std::printf("[bench 50 HuBERT chunks B=1] graph=%d mean=%.2f ms p50=%.2f ms p95=%.2f ms\n",
                halo_ditto_hubert_uses_graph(h), sum / times_ms.size(),
                times_ms[times_ms.size() / 2],
                times_ms[static_cast<size_t>(times_ms.size() * 0.95)]);

    // Test & benchmark B=8 batched HuBERT
    std::vector<float> in_b8(8 * HALO_DITTO_HUBERT_IN_SAMPLES);
    for (int b = 0; b < 8; ++b) {
        std::copy(in_pcm.begin(), in_pcm.end(), in_b8.begin() + b * HALO_DITTO_HUBERT_IN_SAMPLES);
    }
    std::vector<float> out_b8(8 * HALO_DITTO_HUBERT_OUT_TOKENS * HALO_DITTO_HUBERT_HIDDEN);
    if (halo_ditto_hubert_encode_batch(h, in_b8.data(), 8, out_b8.data()) != 0) return 1;
    for (int b = 0; b < 8; ++b) {
        double bd = 0.0, baa = 0.0, bbb = 0.0;
        const float* sl = out_b8.data() + b * expected.size();
        for (size_t i = 0; i < expected.size(); ++i) {
            bd += static_cast<double>(sl[i]) * expected[i];
            baa += static_cast<double>(sl[i]) * sl[i];
            bbb += static_cast<double>(expected[i]) * expected[i];
        }
        const double bcos = bd / std::sqrt(baa * bbb);
        if (bcos < 0.9995) {
            std::fprintf(stderr, "HUBERT B=8 PARITY FAILED on slice %d (cos=%.6f)\n", b, bcos);
            halo_ditto_hubert_destroy(h);
            return 1;
        }
        if (b == 0 || b == 7) std::printf("[hubert B=8 slice %d] cos=%.6f\n", b, bcos);
    }
    std::vector<double> b8_ms;
    b8_ms.reserve(20);
    for (int i = 0; i < 20; ++i) {
        const auto a = std::chrono::steady_clock::now();
        if (halo_ditto_hubert_encode_batch(h, in_b8.data(), 8, out_b8.data()) != 0) return 1;
        const auto b = std::chrono::steady_clock::now();
        b8_ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    double b8_sum = 0.0;
    for (double t : b8_ms) b8_sum += t;
    std::sort(b8_ms.begin(), b8_ms.end());
    std::printf("[bench 20 HuBERT B=8 (160 chunks)] mean=%.2f ms/batch (%.2f ms/chunk) p50=%.2f ms\n",
                b8_sum / b8_ms.size(), (b8_sum / b8_ms.size()) / 8.0, b8_ms[b8_ms.size() / 2]);

    halo_ditto_hubert_destroy(h);
    std::printf("HUBERT PARITY CHECK PASSED\n");
    return 0;
}
