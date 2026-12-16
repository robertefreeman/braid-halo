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
    const std::string lmdm_path = models_dir + "/ditto_lmdm.safetensors";

    const auto t0 = std::chrono::steady_clock::now();
    HaloDittoLmdm* m = halo_ditto_lmdm_create(lmdm_path.c_str());
    if (!m) {
        std::fprintf(stderr, "halo_ditto_lmdm_create failed\n");
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("Loaded LMDM in %.1f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());

    const auto noise = load_bin(golden_dir + "/lmdm_noise_w0.bin", 80 * 265);
    const auto initial = load_bin(golden_dir + "/lmdm_initial_w0.bin", 265);
    const auto audio = load_bin(golden_dir + "/lmdm_audio_w0.bin", 80 * 1103);
    const auto step_noise = load_bin(golden_dir + "/lmdm_step_noise_w0.bin", 49 * 80 * 265);
    const auto expected = load_bin(golden_dir + "/lmdm_out_w0.bin", 80 * 265);

    std::vector<float> actual(80 * 265);
    if (halo_ditto_lmdm_sample_ddim(m, noise.data(), initial.data(), audio.data(),
                                    step_noise.data(), 50, 2.0f, actual.data()) != 0) {
        return 1;
    }

    double dot = 0.0, aa = 0.0, bb = 0.0, max_abs = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double b = expected[i];
        if (!std::isfinite(a)) {
            std::fprintf(stderr, "Non-finite LMDM output at %zu\n", i);
            return 1;
        }
        dot += a * b;
        aa += a * a;
        bb += b * b;
        const double d = std::abs(a - b);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
    }
    const double cos_sim = dot / std::sqrt(aa * bb);
    std::printf("[lmdm w0 50-step] cos=%.6f max_abs=%.6f mae=%.6f graph=%d\n",
                cos_sim, max_abs, sum_abs / actual.size(), halo_ditto_lmdm_uses_graph(m));

    if (cos_sim < 0.9995) {
        std::fprintf(stderr, "LMDM PARITY FAILED (cos=%.6f < 0.9995)\n", cos_sim);
        halo_ditto_lmdm_destroy(m);
        return 1;
    }

    // Warm benchmark: 20 windows (50 DDIM steps each)
    std::vector<double> times_ms;
    times_ms.reserve(20);
    for (int i = 0; i < 20; ++i) {
        const auto a = std::chrono::steady_clock::now();
        if (halo_ditto_lmdm_sample_ddim(m, noise.data(), initial.data(), audio.data(),
                                        step_noise.data(), 50, 2.0f, actual.data()) != 0)
            return 1;
        const auto b = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    double sum = 0.0;
    for (double t : times_ms) sum += t;
    std::sort(times_ms.begin(), times_ms.end());
    std::printf("[bench 20 LMDM windows] graph=%d mean=%.2f ms/window p50=%.2f ms (baseline: 518 ms/window)\n",
                halo_ditto_lmdm_uses_graph(m), sum / times_ms.size(), times_ms[times_ms.size() / 2]);

    halo_ditto_lmdm_destroy(m);
    std::printf("LMDM PARITY CHECK PASSED\n");
    return 0;
}
