// Golden test for sfx_dit.hip: feeds sa3.cpp's own conditioning and per-step latents to the HIP DiT and compares
// the velocity against sa3.cpp's step<i>_v dump (F16 reference build, 8 steps, pad 3, seed 42).
#include "halo_sfx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
bool load(const std::string& path, std::vector<float>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(n) / sizeof(float));
    const bool ok = std::fread(out.data(), sizeof(float), out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}
// ExpoFourierFeatures(256, 0.5, 10000): [cos, sin](t * f * 2pi), f log-spaced
void expo(float t, std::vector<float>& out) {
    const int dim = HALO_SFX_TIME_DIM, half = dim / 2;
    const float lmin = std::log(0.5f), lmax = std::log(10000.0f), two_pi = 6.28318530717958648f;
    out.resize(dim);
    for (int i = 0; i < half; ++i) {
        const float ramp = static_cast<float>(i) / static_cast<float>(half - 1);
        const float freq = std::exp(ramp * (lmax - lmin) + lmin);
        out[i] = std::cos(t * freq * two_pi);
        out[half + i] = std::sin(t * freq * two_pi);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s sfx_dit_f16.safetensors golden_dir\n", argv[0]); return 2; }
    const std::string g = argv[2];
    std::vector<float> cross, glob, sig;
    if (!load(g + "/cross.f32", cross) || !load(g + "/global.f32", glob) || !load(g + "/sigmas.f32", sig)) {
        std::fprintf(stderr, "cannot read golden conditioning in %s\n", g.c_str()); return 2;
    }
    std::vector<float> x0;
    if (!load(g + "/step0_x.f32", x0)) return 2;
    const size_t frames = x0.size() / HALO_SFX_IO;
    std::printf("golden: frames=%zu cross=%zu floats glob=%zu sigmas=%zu\n", frames, cross.size(), glob.size(), sig.size());
    if (cross.size() != static_cast<size_t>(HALO_SFX_CTX_TOKENS) * HALO_SFX_COND_DIM || glob.size() != HALO_SFX_COND_DIM) {
        std::fprintf(stderr, "unexpected conditioning size\n"); return 2;
    }
    HaloSfxDit* e = halo_sfx_dit_create(argv[1]);
    if (e == nullptr) { std::fprintf(stderr, "halo_sfx_dit_create failed\n"); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    if (halo_sfx_dit_set_context(e, cross.data(), glob.data()) != 0) { std::fprintf(stderr, "set_context failed\n"); return 1; }
    const double ctx_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    bool pass = true;
    double worst_cos = 1.0, worst_snr = 1e9;
    std::vector<float> x, v_ref, vel(frames * HALO_SFX_IO), tf;
    for (int i = 0; i < 8; ++i) {
        if (!load(g + "/step" + std::to_string(i) + "_x.f32", x) || !load(g + "/step" + std::to_string(i) + "_v.f32", v_ref)) {
            std::fprintf(stderr, "missing step %d\n", i); return 2;
        }
        expo(sig[i], tf);
        t0 = std::chrono::steady_clock::now();
        const int rc = halo_sfx_dit_velocity(e, x.data(), frames, tf.data(), vel.data());
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc != 0) { std::fprintf(stderr, "velocity rc=%d at step %d\n", rc, i); return 1; }
        double dot = 0, na = 0, nb = 0, d2 = 0;
        for (size_t k = 0; k < v_ref.size(); ++k) {
            const double a = v_ref[k], b = vel[k];
            dot += a * b; na += a * a; nb += b * b; d2 += (a - b) * (a - b);
        }
        const double cs = dot / std::sqrt(na * nb), snr = 10.0 * std::log10(na / (d2 + 1e-30));
        worst_cos = std::min(worst_cos, cs); worst_snr = std::min(worst_snr, snr);
        std::printf("step %d sigma=%.4f  cos=%.6f snr=%.2f dB  %.1f ms\n", i, sig[i], cs, snr, dt * 1000.0);
        if (cs < 0.999 || snr < 30.0) pass = false;
    }
    // timing: 150 warm velocity evaluations; report median / min / p90 (GPU clocks need a sustained load to settle)
    expo(sig[3], tf);
    load(g + "/step3_x.f32", x);
    std::vector<double> ts;
    std::vector<int> clk;
    auto sclk = []() {  // actual sclk in MHz of the active DPM line (-1 if unreadable)
        int mhz = -1;
        if (FILE* f = std::fopen("/sys/class/drm/card0/device/pp_dpm_sclk", "r")) {
            char line[128];
            while (std::fgets(line, sizeof line, f)) { if (std::strchr(line, '*')) { const char* c = std::strchr(line, ':'); if (c) mhz = std::atoi(c + 1); } }
            std::fclose(f);
        }
        return mhz;
    };
    const int n_it = std::getenv("SFX_ITERS") ? std::atoi(std::getenv("SFX_ITERS")) : 150;
    for (int i = 0; i < n_it; ++i) {
        t0 = std::chrono::steady_clock::now();
        halo_sfx_dit_velocity(e, x.data(), frames, tf.data(), vel.data());
        ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0);
        clk.push_back(sclk());
    }
    {   // eval time bucketed by the sclk read right after each evaluation
        const int edges[5] = {0, 800, 1400, 2000, 100000};
        const char* nm[5] = {"<800MHz", "800-1400", "1400-2000", ">2000", "unknown"};
        double sum[5] = {0}; int cnt[5] = {0}; double mn[5] = {1e9, 1e9, 1e9, 1e9, 1e9};
        for (size_t i = 0; i < ts.size(); ++i) {
            int b = 4;
            if (clk[i] >= 0) for (int k = 0; k < 4; ++k) if (clk[i] >= edges[k] && clk[i] < edges[k + 1]) b = k;
            sum[b] += ts[i]; cnt[b]++; mn[b] = std::min(mn[b], ts[i]);
        }
        for (int b = 0; b < 5; ++b) if (cnt[b]) std::printf("sclk %-10s: %3d evals, mean %.2f ms, min %.2f ms\n", nm[b], cnt[b], sum[b] / cnt[b], mn[b]);
    }
    std::vector<double> sorted = ts;
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[sorted.size() / 2], mn = sorted.front(), p90 = sorted[sorted.size() * 9 / 10];
    double first50 = 0, last50 = 0;
    const int half_n = static_cast<int>(ts.size()) > 100 ? 50 : static_cast<int>(ts.size()) / 3;
    for (int i = 0; i < half_n; ++i) { first50 += ts[i]; last50 += ts[ts.size() - half_n + i]; }
    std::printf("context setup %.1f ms | warm DiT eval median %.2f min %.2f p90 %.2f ms (first50 avg %.2f, last50 avg %.2f) "
                "(frames=%zu, tokens=%zu) | worst cos=%.6f snr=%.2f dB\n",
                ctx_s * 1000.0, med, mn, p90, first50 / half_n, last50 / half_n, frames, frames + 64, worst_cos, worst_snr);
    halo_sfx_dit_destroy(e);
    std::printf(pass ? "PASS\n" : "FAIL\n");
    return pass ? 0 : 1;
}
