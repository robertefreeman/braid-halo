// Golden test: tokenised prompt ids -> T5Gemma encoder -> conditioner assembly, compared with sa3.cpp's cross.f32 / global.f32.
#include "halo_sfx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
template <typename T>
bool load(const std::string& path, std::vector<T>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(n) / sizeof(T));
    const bool ok = std::fread(out.data(), sizeof(T), out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}
void cmp(const char* name, const float* a, const float* b, size_t n, bool& pass, double min_cos, double min_snr) {
    double dot = 0, na = 0, nb = 0, d2 = 0;
    for (size_t i = 0; i < n; ++i) { dot += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; d2 += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]); }
    const double cs = dot / std::sqrt(na * nb + 1e-30), snr = 10.0 * std::log10(na / (d2 + 1e-30));
    std::printf("  %-22s cos=%.7f snr=%.2f dB\n", name, cs, snr);
    if (cs < min_cos || snr < min_snr) pass = false;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) { std::fprintf(stderr, "usage: %s te.safetensors embed.f16 cond.safetensors golden_dir secs [dit.safetensors]\n", argv[0]); return 2; }
    const std::string g = argv[4];
    const float secs = static_cast<float>(std::atof(argv[5]));
    std::vector<int32_t> ids; std::vector<float> cross_ref, glob_ref;
    if (!load(g + "/ids.i32", ids) || !load(g + "/cross.f32", cross_ref) || !load(g + "/global.f32", glob_ref)) { std::fprintf(stderr, "missing golden files in %s\n", g.c_str()); return 2; }
    const int n_valid = static_cast<int>(ids.size());
    ids.resize(HALO_SFX_TE_LEN, 0);
    std::printf("tokens=%d secs=%.1f\n", n_valid, secs);
    HaloSfxTe* te = halo_sfx_te_create(argv[1], argv[2]);
    HaloSfxCond* cond = halo_sfx_cond_create(argv[3]);
    if (te == nullptr || cond == nullptr) return 1;
    std::vector<float> hidden(static_cast<size_t>(HALO_SFX_TE_LEN) * HALO_SFX_TE_DIM), cross(257 * 768), glob(768);
    if (halo_sfx_te_encode(te, ids.data(), n_valid, hidden.data()) != 0) { std::fprintf(stderr, "encode failed\n"); return 1; }
    if (halo_sfx_cond_assemble(cond, hidden.data(), n_valid, secs, cross.data(), glob.data()) != 0) return 1;
    bool pass = true;
    cmp("hidden (valid tokens)", cross.data(), cross_ref.data(), static_cast<size_t>(n_valid) * 768, pass, 0.9998, 35.0);
    {   // where does the error live? per-token cosine of the valid rows
        double worst = 1.0; int wt = 0; double sum = 0;
        for (int t = 0; t < n_valid; ++t) {
            double dot = 0, na = 0, nb = 0;
            for (int c = 0; c < 768; ++c) { const double a = cross[static_cast<size_t>(t) * 768 + c], b = cross_ref[static_cast<size_t>(t) * 768 + c]; dot += a * b; na += a * a; nb += b * b; }
            const double cs = dot / std::sqrt(na * nb + 1e-30);
            sum += cs; if (cs < worst) { worst = cs; wt = t; }
        }
        std::printf("  per-token cosine: mean %.7f worst %.7f (token %d of %d)\n", sum / n_valid, worst, wt, n_valid);
        // largest single-element error relative to the row RMS
        double maxrel = 0;
        for (int t = 0; t < n_valid; ++t) {
            double rms = 0; for (int c = 0; c < 768; ++c) rms += static_cast<double>(cross_ref[static_cast<size_t>(t) * 768 + c]) * cross_ref[static_cast<size_t>(t) * 768 + c];
            rms = std::sqrt(rms / 768);
            for (int c = 0; c < 768; ++c) maxrel = std::max(maxrel, std::fabs(cross[static_cast<size_t>(t) * 768 + c] - cross_ref[static_cast<size_t>(t) * 768 + c]) / (rms + 1e-12));
        }
        std::printf("  max |err| / row RMS: %.4f\n", maxrel);
    }
    cmp("pad rows", cross.data() + static_cast<size_t>(n_valid) * 768, cross_ref.data() + static_cast<size_t>(n_valid) * 768, static_cast<size_t>(256 - n_valid) * 768, pass, 0.999999, 60.0);
    cmp("seconds token (row 256)", cross.data() + 256 * 768, cross_ref.data() + 256 * 768, 768, pass, 0.999999, 60.0);
    cmp("global", glob.data(), glob_ref.data(), 768, pass, 0.999999, 60.0);
    if (argc == 7) {   // downstream effect: same DiT, same latent, only the conditioning differs
        std::vector<float> sig, x0, vref(1), vo(1), vi(1), tf(HALO_SFX_TIME_DIM);
        if (!load(g + "/sigmas.f32", sig) || !load(g + "/step0_x.f32", x0) || !load(g + "/step0_v.f32", vref)) return 2;
        const size_t frames = x0.size() / HALO_SFX_IO;
        {   const int half = 128; const float lmin = std::log(0.5f), lmax = std::log(10000.0f), two_pi = 6.28318530717958648f;
            for (int i = 0; i < half; ++i) { const float a = sig[0] * std::exp(static_cast<float>(i) / (half - 1) * (lmax - lmin) + lmin) * two_pi; tf[i] = std::cos(a); tf[half + i] = std::sin(a); } }
        HaloSfxDit* dit = halo_sfx_dit_create(argv[6]);
        if (dit == nullptr) return 1;
        vo.resize(x0.size()); vi.resize(x0.size());
        halo_sfx_dit_set_context(dit, cross.data(), glob.data());
        halo_sfx_dit_velocity(dit, x0.data(), frames, tf.data(), vo.data());     // our conditioning
        halo_sfx_dit_set_context(dit, cross_ref.data(), glob_ref.data());
        halo_sfx_dit_velocity(dit, x0.data(), frames, tf.data(), vi.data());     // sa3.cpp conditioning
        std::printf("downstream DiT velocity, step 0 (same DiT, same latent):\n");
        cmp("ours-cond vs ref-cond", vo.data(), vi.data(), vo.size(), pass, 0.0, -1e9);
        cmp("ours-cond vs sa3 v", vo.data(), vref.data(), vo.size(), pass, 0.0, -1e9);
        cmp("ref-cond  vs sa3 v", vi.data(), vref.data(), vi.size(), pass, 0.0, -1e9);
        halo_sfx_dit_destroy(dit);
    }
    halo_sfx_te_destroy(te);
    halo_sfx_cond_destroy(cond);
    std::printf(pass ? "PASS\n" : "FAIL\n");
    return pass ? 0 : 1;
}
