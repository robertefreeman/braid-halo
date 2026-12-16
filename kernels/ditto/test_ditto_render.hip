#include "halo_ditto.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct Metrics {
    double cosine = 0.0;
    double max_abs = 0.0;
    double mae = 0.0;
    double psnr = 0.0;
};

Metrics compare_f32(const std::vector<float>& actual, const std::vector<float>& expected) {
    double dot = 0.0, aa = 0.0, bb = 0.0, max_abs = 0.0, sum_abs = 0.0, mse = 0.0;
    const size_t n = actual.size();
    for (size_t i = 0; i < n; ++i) {
        const double a = actual[i];
        const double b = expected[i];
        if (!std::isfinite(a)) {
            std::fprintf(stderr, "Non-finite output at index %zu\n", i);
            std::exit(3);
        }
        dot += a * b;
        aa += a * a;
        bb += b * b;
        const double d = std::abs(a - b);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        mse += d * d;
    }
    Metrics m{};
    m.cosine = dot / std::sqrt(aa * bb);
    m.max_abs = max_abs;
    m.mae = sum_abs / static_cast<double>(n);
    mse /= static_cast<double>(n);
    m.psnr = mse > 0.0 ? 10.0 * std::log10(1.0 / mse) : 999.0;
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string models_dir = argc > 1 ? argv[1] : "/models";
    const std::string golden_dir = argc > 2 ? argv[2] : "/golden/components";

    halo_ditto_set_tune_cache("/out/ditto/ditto_tune.bin");
    const std::string renderer_path = models_dir + "/ditto_renderer.safetensors";

    const auto t0 = std::chrono::steady_clock::now();
    HaloDittoRenderer* r = halo_ditto_renderer_create(renderer_path.c_str());
    if (!r) {
        std::fprintf(stderr, "halo_ditto_renderer_create failed\n");
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double scratch_mib = static_cast<double>(halo_ditto_renderer_scratch_bytes(r)) / (1024.0 * 1024.0);
    std::printf("Loaded renderer in %.1f ms (scratch=%.2f MiB vs audio.cpp 6199.50 MiB)\n",
                load_ms, scratch_mib);

    if (scratch_mib >= 128.0) {
        std::fprintf(stderr, "ERROR: scratch %.2f MiB >= 128 MiB limit\n", scratch_mib);
        return 1;
    }

    const auto appearance = load_bin(golden_dir + "/source_appearance.bin", 32 * 16 * 64 * 64);
    const auto source_kp = load_bin(golden_dir + "/source_kp.bin", 21 * 3);
    const auto prepared_crop = load_bin(golden_dir + "/prepared_crop.bin", 3 * 256 * 256);

    bool all_pass = true;
    const int frames[3] = {0, 50, 100};

    // 0a. Test extract_appearance
    {
        std::vector<float> act_app(32 * 16 * 64 * 64);
        const auto ta0 = std::chrono::steady_clock::now();
        if (halo_ditto_renderer_extract_appearance(r, prepared_crop.data(), act_app.data()) != 0) return 1;
        const auto ta1 = std::chrono::steady_clock::now();
        const Metrics m = compare_f32(act_app, appearance);
        std::printf("[extract_app] cos=%.6f max_abs=%.6f mae=%.6f ms=%.2f\n",
                    m.cosine, m.max_abs, m.mae, std::chrono::duration<double, std::milli>(ta1 - ta0).count());
        if (m.cosine < 0.999) all_pass = false;
    }

    // 0b. Test extract_motion (7 heads)
    {
        const int dims[7] = {66, 66, 66, 3, 63, 1, 63};
        std::vector<float> pitch(66), yaw(66), roll(66), t(3), exp(63), scale(1), kp(63);
        const auto tm0 = std::chrono::steady_clock::now();
        if (halo_ditto_renderer_extract_motion(r, prepared_crop.data(),
                                               pitch.data(), yaw.data(), roll.data(),
                                               t.data(), exp.data(), scale.data(), kp.data()) != 0)
            return 1;
        const auto tm1 = std::chrono::steady_clock::now();
        const double mot_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        const std::vector<float>* actuals[7] = {&pitch, &yaw, &roll, &t, &exp, &scale, &kp};
        for (int i = 0; i < 7; ++i) {
            const auto exp_h = load_bin(golden_dir + "/source_motion_" + std::to_string(i) + ".bin", dims[i]);
            const Metrics m = compare_f32(*actuals[i], exp_h);
            std::printf("[extract_mot %d (%2d)] cos=%.6f max_abs=%.6f mae=%.6f%s\n",
                        i, dims[i], m.cosine, m.max_abs, m.mae, i == 0 ? "" : "");
            if (m.cosine < 0.9995 || (dims[i] == 1 && m.max_abs > 0.01)) all_pass = false;
        }
        std::printf("extract_motion elapsed: %.2f ms\n", mot_ms);
    }

    // 0c. Smoke test extract_landmarks203 (center 224x224 crop from prepared_crop)
    {
        std::vector<float> crop224(3 * 224 * 224);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 224; ++y)
                for (int x = 0; x < 224; ++x)
                    crop224[(c * 224 + y) * 224 + x] = prepared_crop[(c * 256 + (y + 16)) * 256 + (x + 16)];
        std::vector<float> pts406(406);
        const auto tl0 = std::chrono::steady_clock::now();
        if (halo_ditto_renderer_extract_landmarks203(r, crop224.data(), pts406.data()) != 0) return 1;
        const auto tl1 = std::chrono::steady_clock::now();
        float pmin = 1e9f, pmax = -1e9f;
        for (float v : pts406) {
            if (!std::isfinite(v)) { all_pass = false; break; }
            pmin = std::min(pmin, v);
            pmax = std::max(pmax, v);
        }
        std::printf("[extract_lm203] range=[%.4f, %.4f] ms=%.2f\n",
                    pmin, pmax, std::chrono::duration<double, std::milli>(tl1 - tl0).count());
    }

    // 1. Test stitch_keypoints
    for (int f : frames) {
        const std::string tag = "f" + std::to_string(f);
        const auto dkp = load_bin(golden_dir + "/driving_kp_" + tag + ".bin", 21 * 3);
        const auto exp_stitch = load_bin(golden_dir + "/stitch_out_" + tag + ".bin", 21 * 3);
        std::vector<float> act_stitch(21 * 3);
        if (halo_ditto_renderer_stitch(r, source_kp.data(), dkp.data(), act_stitch.data()) != 0) return 1;
        const Metrics m = compare_f32(act_stitch, exp_stitch);
        std::printf("[stitch %s] cos=%.6f max_abs=%.6f mae=%.6f\n", tag.c_str(), m.cosine, m.max_abs, m.mae);
        if (m.cosine < 0.99999) all_pass = false;
    }

    // 2. Test warp_only
    for (int f : frames) {
        const std::string tag = "f" + std::to_string(f);
        const auto exp_stitch = load_bin(golden_dir + "/stitch_out_" + tag + ".bin", 21 * 3);
        const auto exp_warp = load_bin(golden_dir + "/warp_out_" + tag + ".bin", 256 * 64 * 64);
        std::vector<float> act_warp(256 * 64 * 64);
        if (halo_ditto_renderer_warp_only(r, appearance.data(), source_kp.data(), exp_stitch.data(),
                                          act_warp.data()) != 0)
            return 1;
        const Metrics m = compare_f32(act_warp, exp_warp);
        std::printf("[warp   %s] cos=%.6f max_abs=%.6f mae=%.6f\n", tag.c_str(), m.cosine, m.max_abs, m.mae);
        if (m.cosine < 0.999) all_pass = false;
    }

    // 3. Test decode_only on f0
    {
        const auto exp_warp0 = load_bin(golden_dir + "/warp_out_f0.bin", 256 * 64 * 64);
        const auto exp_dec0 = load_bin(golden_dir + "/decode_from_warp_f0.bin", 3 * 512 * 512);
        std::vector<float> act_dec0(3 * 512 * 512);
        if (halo_ditto_renderer_decode_only(r, exp_warp0.data(), act_dec0.data()) != 0) return 1;
        const Metrics m = compare_f32(act_dec0, exp_dec0);
        std::printf("[decode f0] cos=%.6f max_abs=%.6f mae=%.6f psnr=%.2f dB\n",
                    m.cosine, m.max_abs, m.mae, m.psnr);
        if (m.cosine < 0.999 || m.psnr < 38.0) all_pass = false;
    }

    // 4. Test full set_source + render_frame (triggers warmup + HIP graph capture on 2nd call)
    const auto ts0 = std::chrono::steady_clock::now();
    if (halo_ditto_renderer_set_source(r, appearance.data(), source_kp.data()) != 0) return 1;
    const auto ts1 = std::chrono::steady_clock::now();
    std::printf("set_source: %.2f ms\n", std::chrono::duration<double, std::milli>(ts1 - ts0).count());

    std::vector<std::vector<float>> ref_dkp;
    std::vector<std::vector<float>> ref_ren;
    for (int f : frames) {
        const std::string tag = "f" + std::to_string(f);
        const auto dkp = load_bin(golden_dir + "/driving_kp_" + tag + ".bin", 21 * 3);
        const auto exp_ren = load_bin(golden_dir + "/render_out_" + tag + ".bin", 3 * 512 * 512);
        std::vector<float> act_ren(3 * 512 * 512);
        if (halo_ditto_renderer_render_frame(r, dkp.data(), act_ren.data()) != 0) return 1;
        const Metrics m = compare_f32(act_ren, exp_ren);
        std::printf("[render %s] cos=%.6f max_abs=%.6f mae=%.6f psnr=%.2f dB (graph=%d)\n",
                    tag.c_str(), m.cosine, m.max_abs, m.mae, m.psnr, halo_ditto_renderer_uses_graph(r));
        if (m.cosine < 0.999 || m.psnr < 38.0) all_pass = false;
        ref_dkp.push_back(dkp);
        ref_ren.push_back(std::move(act_ren));
    }

    // 5. Benchmark 100 warm render_frame iterations
    const auto dkp0 = load_bin(golden_dir + "/driving_kp_f0.bin", 21 * 3);
    std::vector<float> out_rgb(3 * 512 * 512);
    // Ensure graph is active if enabled
    halo_ditto_renderer_render_frame(r, dkp0.data(), out_rgb.data());

    std::vector<double> times_ms;
    times_ms.reserve(100);
    for (int i = 0; i < 100; ++i) {
        const auto a = std::chrono::steady_clock::now();
        if (halo_ditto_renderer_render_frame(r, dkp0.data(), out_rgb.data()) != 0) return 1;
        const auto b = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    double sum = 0.0;
    for (double t : times_ms) sum += t;
    std::sort(times_ms.begin(), times_ms.end());
    const double mean_ms = sum / times_ms.size();
    const double p50 = times_ms[times_ms.size() / 2];
    const double p95 = times_ms[(times_ms.size() * 95) / 100];
    std::printf("[bench 100 frames] graph=%d mean=%.2f ms (%.2f FPS) p50=%.2f ms p95=%.2f ms (baseline: 882.4 ms / 1.13 FPS)\n",
                halo_ditto_renderer_uses_graph(r), mean_ms, 1000.0 / mean_ms, p50, p95);

    // 6. Test B=1 U8 parity vs F32 across {f0, f50, f100}
    constexpr size_t kFrameElems = 3ull * 512 * 512;
    {
        std::vector<uint8_t> out_u8(kFrameElems);
        std::vector<float> slice(kFrameElems);
        for (size_t i = 0; i < 3; ++i) {
            if (halo_ditto_renderer_render_batch_u8(r, ref_dkp[i].data(), 1, out_u8.data()) != 0) return 1;
            for (size_t k = 0; k < kFrameElems; ++k) {
                slice[k] = static_cast<float>(out_u8[k]) / 255.0f;
            }
            const Metrics m = compare_f32(slice, ref_ren[i]);
            std::printf("[batch B=1 U8 (f%d)] cos=%.6f max_abs=%.6f mae=%.6f psnr=%.2f dB\n",
                        frames[i], m.cosine, m.max_abs, m.mae, m.psnr);
            if (m.cosine < 0.9999 || m.psnr < 48.0) all_pass = false;
        }
    }

    // 7. Benchmark 100 warm B=1 U8 iterations
    {
        std::vector<uint8_t> bench_u8(kFrameElems);
        // 2 calls ensure both warmup and HIP graph capture complete before timing
        for (int w = 0; w < 2; ++w) {
            if (halo_ditto_renderer_render_batch_u8(r, ref_dkp[0].data(), 1, bench_u8.data()) != 0) return 1;
        }
        constexpr int kIters = 100;
        double total_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            const auto a = std::chrono::steady_clock::now();
            if (halo_ditto_renderer_render_batch_u8(r, ref_dkp[0].data(), 1, bench_u8.data()) != 0) return 1;
            const auto b = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(b - a).count();
        }
        const double ms_batch = total_ms / kIters;
        const double ms_frame = ms_batch;
        const double fps = 1000.0 / ms_frame;
        std::printf("[bench B=1 U8 ] ms/batch=%.2f ms/frame=%.2f FPS=%.2f\n",
                    ms_batch, ms_frame, fps);
    }

    halo_ditto_renderer_destroy(r);
    if (!all_pass) {
        std::fprintf(stderr, "PARITY CHECK FAILED\n");
        return 1;
    }
    std::printf("ALL PARITY CHECKS PASSED\n");
    return 0;
}
