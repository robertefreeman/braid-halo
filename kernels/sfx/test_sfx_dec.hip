// Golden test: sa3.cpp's final latent -> our SAME-S decoder -> our output chain, compared with sa3.cpp's final WAV.
#include "halo_sfx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
template <typename T>
bool load(const std::string& path, std::vector<T>& out, size_t skip = 0) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, static_cast<long>(skip), SEEK_SET);
    out.resize((static_cast<size_t>(n) - skip) / sizeof(T));
    const bool ok = std::fread(out.data(), sizeof(T), out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) { std::fprintf(stderr, "usage: %s dec.safetensors golden_dir duration_seconds [reference_wav_name]\n", argv[0]); return 2; }
    const std::string g = argv[2];
    const size_t n_out = static_cast<size_t>(std::llround(std::atof(argv[3]) * 44100.0));
    std::vector<float> lat;
    std::vector<int16_t> ref;
    if (!load(g + "/latent.f32", lat) || !load(g + "/" + (argc == 5 ? argv[4] : "final.wav"), ref, 44)) { std::fprintf(stderr, "missing golden files\n"); return 2; }
    const size_t T = lat.size() / 256;
    std::printf("frames=%zu canvas=%zu samples n_out=%zu ref=%zu samples\n", T, T * 4096, n_out, ref.size() / 2);
    HaloSfxDec* d = halo_sfx_dec_create(argv[1]);
    if (d == nullptr) return 1;
    std::vector<float> planar(2 * T * 4096);
    if (halo_sfx_dec_decode(d, lat.data(), T, planar.data()) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<int16_t> pcm(n_out * 2);
    float peak = 0, gain = 0;
    if (halo_sfx_finalize_pcm16(planar.data(), T * 4096, n_out, pcm.data(), &peak, &gain) != 0) return 1;
    if (pcm.size() != ref.size()) { std::fprintf(stderr, "length mismatch %zu vs %zu\n", pcm.size(), ref.size()); return 1; }
    double dot = 0, na = 0, nb = 0, d2 = 0;
    int maxd = 0; size_t nbig = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const double a = ref[i], b = pcm[i];
        dot += a * b; na += a * a; nb += b * b; d2 += (a - b) * (a - b);
        const int df = std::abs(static_cast<int>(ref[i]) - static_cast<int>(pcm[i]));
        maxd = std::max(maxd, df); if (df > 64) ++nbig;
    }
    const double cs = dot / std::sqrt(na * nb + 1e-30), snr = 10.0 * std::log10(na / (d2 + 1e-30));
    std::printf("pre-normalise peak %.4f gain %.4f | int16 cos=%.7f snr=%.2f dB maxdiff=%d (>64 LSB: %zu samples)\n", peak, gain, cs, snr, maxd, nbig);
    std::vector<double> ts;
    for (int i = 0; i < 20; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        halo_sfx_dec_decode(d, lat.data(), T, planar.data());
        ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0);
    }
    std::sort(ts.begin(), ts.end());
    std::printf("decode (GPU + copies) median %.1f ms min %.1f ms\n", ts[ts.size() / 2], ts.front());
    halo_sfx_dec_destroy(d);
    // vs the sa3.cpp F32-decoder WAV (final_ae32.wav) this decoder measures 50-53 dB; vs sa3.cpp's own F16 decoder only ~29-30 dB,
    // because ggml's F16 activations are the noisier side. Gate on the F32 reference when given, else the looser F16 one.
    const bool vs_f32 = argc == 5 && std::strstr(argv[4], "ae32") != nullptr;
    const bool pass = vs_f32 ? (cs >= 0.99999 && snr >= 45.0) : (cs >= 0.999 && snr >= 28.0);
    std::printf(pass ? "PASS\n" : "FAIL\n");
    return pass ? 0 : 1;
}
