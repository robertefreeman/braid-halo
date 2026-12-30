#include "halo_dory2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static int argmax(const std::vector<float>& v) {
    int best_i = 0;
    float best_v = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best_i = static_cast<int>(i);
        }
    }
    return best_i;
}

static void print_profile(const char* label, const HaloDory2ProfileStats& st, double wall_ms, int divisor) {
    const double d = static_cast<double>(divisor > 0 ? divisor : 1);
    const double tot = st.total_ms > 0.0 ? st.total_ms : 1.0;
    std::printf(
        "[profile:%s] wall=%.2f ms/step | gpu_sum=%.2f ms/step | launches=%lld\n"
        "  gemv_gemm=%7.2f ms (%5.1f%%) | dequant=%7.2f ms (%5.1f%%) | lm_head=%7.2f ms (%5.1f%%)\n"
        "  gdp_conv =%7.2f ms (%5.1f%%) | gdp_rec=%7.2f ms (%5.1f%%) | gdp_norm=%6.2f ms (%5.1f%%)\n"
        "  gqa      =%7.2f ms (%5.1f%%) | norm_seam=%6.2f ms (%5.1f%%)\n",
        label, wall_ms / d, st.total_ms / d, static_cast<long long>(st.launches / divisor),
        st.gemv_gemm_ms / d, 100.0 * st.gemv_gemm_ms / tot,
        st.dequant_ms / d, 100.0 * st.dequant_ms / tot,
        st.lm_head_ms / d, 100.0 * st.lm_head_ms / tot,
        st.gdp_conv_ms / d, 100.0 * st.gdp_conv_ms / tot,
        st.gdp_rec_ms / d, 100.0 * st.gdp_rec_ms / tot,
        st.gdp_norm_ms / d, 100.0 * st.gdp_norm_ms / tot,
        st.gqa_ms / d, 100.0 * st.gqa_ms / tot,
        st.norm_seam_ms / d, 100.0 * st.norm_seam_ms / tot);
}

int main(int argc, char** argv) {
    const char* weights = nullptr;
    const char* embed = nullptr;
    const char* tokens_arg = "1";
    const char* dump_logits = nullptr;
    const char* eval_file = nullptr;
    const char* eval_logits = nullptr;
    int loops = 2;
    int gen_steps = 16;
    int max_ctx = 4096;
    int prefill_len = 0;
    int spec_k = 0;
    int verify_spec_k = 0;
    bool verify_pld = false;
    int bench_smallm = 0;
    bool test_prefix_cache = false;
    bool profile = false;
    int kv_mode = HALO_DORY2_KV_LAST_LOOP;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights = argv[++i];
        else if (std::strcmp(argv[i], "--embed") == 0 && i + 1 < argc) embed = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_arg = argv[++i];
        else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits = argv[++i];
        else if (std::strcmp(argv[i], "--eval-file") == 0 && i + 1 < argc) eval_file = argv[++i];
        else if (std::strcmp(argv[i], "--eval-logits") == 0 && i + 1 < argc) eval_logits = argv[++i];
        else if (std::strcmp(argv[i], "--loops") == 0 && i + 1 < argc) loops = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prefill-len") == 0 && i + 1 < argc) prefill_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--spec") == 0 && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--verify-spec") == 0 && i + 1 < argc) verify_spec_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--verify-pld") == 0) verify_pld = true;
        else if (std::strcmp(argv[i], "--bench-smallm") == 0 && i + 1 < argc) bench_smallm = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--test-prefix-cache") == 0) test_prefix_cache = true;
        else if (std::strcmp(argv[i], "--profile") == 0) profile = true;
        else if (std::strcmp(argv[i], "--kv-mode") == 0 && i + 1 < argc) {
            kv_mode = (std::strcmp(argv[++i], "per_loop") == 0) ? HALO_DORY2_KV_PER_LOOP : HALO_DORY2_KV_LAST_LOOP;
        }
    }

    if (!weights || !embed) {
        std::fprintf(stderr, "usage: %s --weights <dory2.safetensors> --embed <dory2.embed.bf16> [--loops 1..4] [--kv-mode last_loop|per_loop] [--tokens 1,10,...] [--prefill-len N] [--gen 16] [--spec K] [--verify-spec K] [--bench-smallm M] [--test-prefix-cache] [--profile] [--dump-logits out.bin] [--eval-file p.txt --eval-logits out.f32]\n", argv[0]);
        return 1;
    }

    std::vector<int32_t> prompt;
    if (prefill_len > 0) {
        prompt.resize(static_cast<size_t>(prefill_len));
        for (int i = 0; i < prefill_len; ++i) {
            prompt[static_cast<size_t>(i)] = 100 + (i * 37) % 10000;
        }
    } else {
        std::stringstream ss(tokens_arg);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt.push_back(std::atoi(item.c_str()));
        }
        if (prompt.empty()) prompt.push_back(1);
    }

    HaloDory2Config cfg{};
    cfg.max_ctx = max_ctx;
    cfg.default_loops = loops;
    cfg.kv_mode = kv_mode;

    auto t0 = std::chrono::steady_clock::now();
    HaloDory2Engine* eng = halo_dory2_create(weights, embed, &cfg);
    if (!eng) return 2;
    auto t1 = std::chrono::steady_clock::now();
    std::printf("loaded in %.2f ms (loops=%d, kv_mode=%s)\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                loops, kv_mode == HALO_DORY2_KV_PER_LOOP ? "per_loop" : "last_loop");

    std::vector<float> logits(static_cast<size_t>(halo_dory2_vocab_size(eng)));

    if (eval_file && eval_logits) {
        FILE* fin = std::fopen(eval_file, "r");
        FILE* fout = std::fopen(eval_logits, "wb");
        if (!fin || !fout) {
            std::fprintf(stderr, "failed to open eval files\n");
            if (fin) std::fclose(fin);
            if (fout) std::fclose(fout);
            halo_dory2_destroy(eng);
            return 6;
        }
        char* line = nullptr;
        size_t cap = 0;
        ssize_t nread = 0;
        int n_seqs = 0;
        int64_t n_rows = 0;
        while ((nread = ::getline(&line, &cap, fin)) != -1) {
            std::vector<int32_t> vals;
            char* p = line;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
                if (!*p) break;
                char* endp = nullptr;
                long v = std::strtol(p, &endp, 10);
                if (endp == p) break;
                vals.push_back(static_cast<int32_t>(v));
                p = endp;
            }
            if (vals.size() < 2) continue;
            const int plen = vals[0];
            if (plen <= 0 || plen >= static_cast<int>(vals.size())) continue;
            if (halo_dory2_reset(eng, loops) != 0) return 3;
            if (halo_dory2_prefill(eng, &vals[1], plen, logits.data()) != 0) return 4;
            std::fwrite(logits.data(), sizeof(float), logits.size(), fout);
            ++n_rows;
            for (size_t i = static_cast<size_t>(plen) + 1; i + 1 < vals.size(); ++i) {
                if (halo_dory2_decode_step(eng, vals[i], logits.data()) != 0) return 5;
                std::fwrite(logits.data(), sizeof(float), logits.size(), fout);
                ++n_rows;
            }
            ++n_seqs;
        }
        std::free(line);
        std::fclose(fin);
        std::fclose(fout);
        std::printf("eval complete: %d sequences, %lld logit rows\n", n_seqs, static_cast<long long>(n_rows));
        halo_dory2_destroy(eng);
        return 0;
    }

    if (profile) {
        std::vector<int32_t> warm_toks(16, 100);
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, warm_toks.data(), 16, logits.data()) != 0) return 4;
        if (halo_dory2_decode_step(eng, argmax(logits), logits.data()) != 0) return 5;

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        auto np0 = std::chrono::steady_clock::now();
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        auto np1 = std::chrono::steady_clock::now();
        const double np_prefill_ms = std::chrono::duration<double, std::milli>(np1 - np0).count();
        int next_tok = argmax(logits);
        auto nd0 = std::chrono::steady_clock::now();
        for (int s = 0; s < gen_steps; ++s) {
            if (halo_dory2_decode_step(eng, next_tok, logits.data()) != 0) return 5;
            next_tok = argmax(logits);
        }
        auto nd1 = std::chrono::steady_clock::now();
        const double np_dec_ms = std::chrono::duration<double, std::milli>(nd1 - nd0).count();
        std::printf("[unprofiled] prefill %zu tok = %.2f ms (%.2f tok/s) | graph decode %d steps = %.2f ms (%.2f tok/s)\n",
                    prompt.size(), np_prefill_ms, prompt.size() * 1000.0 / np_prefill_ms,
                    gen_steps, np_dec_ms, gen_steps > 0 ? (gen_steps * 1000.0 / np_dec_ms) : 0.0);

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        halo_dory2_set_profiling(eng, 1);
        halo_dory2_reset_profile(eng);
        auto pp0 = std::chrono::steady_clock::now();
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        auto pp1 = std::chrono::steady_clock::now();
        HaloDory2ProfileStats st_pre{};
        halo_dory2_get_profile(eng, &st_pre);
        print_profile("prefill", st_pre, std::chrono::duration<double, std::milli>(pp1 - pp0).count(), 1);

        if (gen_steps > 0) {
            halo_dory2_reset_profile(eng);
            next_tok = argmax(logits);
            auto pd0 = std::chrono::steady_clock::now();
            for (int s = 0; s < gen_steps; ++s) {
                if (halo_dory2_decode_step(eng, next_tok, logits.data()) != 0) return 5;
                next_tok = argmax(logits);
            }
            auto pd1 = std::chrono::steady_clock::now();
            HaloDory2ProfileStats st_dec{};
            halo_dory2_get_profile(eng, &st_dec);
            print_profile("decode", st_dec, std::chrono::duration<double, std::milli>(pd1 - pd0).count(), gen_steps);
        }
        halo_dory2_set_profiling(eng, 0);
        halo_dory2_destroy(eng);
        return 0;
    }

    if (test_prefix_cache) {
        std::vector<int32_t> full_toks(1600);
        for (int i = 0; i < 1600; ++i) full_toks[i] = 100 + (i * 37) % 10000;
        std::vector<float> ref_logits(logits.size());
        std::vector<float> cached_logits(logits.size());

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, full_toks.data(), 16, logits.data()) != 0) return 4;

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        auto f0 = std::chrono::steady_clock::now();
        if (halo_dory2_prefill(eng, full_toks.data(), 1600, ref_logits.data()) != 0) return 4;
        auto f1 = std::chrono::steady_clock::now();
        const double fresh_ms = std::chrono::duration<double, std::milli>(f1 - f0).count();

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, full_toks.data(), 1536, logits.data()) != 0) return 4;
        if (halo_dory2_prefix_save(eng, full_toks.data(), 1536, logits.data()) != 0) return 7;
        if (halo_dory2_prefill(eng, full_toks.data() + 1536, 64, ref_logits.data()) != 0) return 4;

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        auto c0 = std::chrono::steady_clock::now();
        const int32_t matched = halo_dory2_prefix_match_restore(eng, full_toks.data(), 1600, cached_logits.data());
        if (matched != 1536) {
            std::fprintf(stderr, "prefix match failed: matched=%d\n", matched);
            return 8;
        }
        if (halo_dory2_prefill(eng, full_toks.data() + 1536, 64, cached_logits.data()) != 0) return 4;
        auto c1 = std::chrono::steady_clock::now();
        const double cached_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

        float max_diff = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref_logits[i] - cached_logits[i]));
        }
        const int ref_top = argmax(ref_logits);
        const int cache_top = argmax(cached_logits);
        std::printf("[prefix-cache L=%d] fresh_1600=%.2f ms | cached_restore+64=%.2f ms (%.2fx speedup) | max_diff=%.3e | argmax_match=%s (%d vs %d)\n",
                    loops, fresh_ms, cached_ms, fresh_ms / cached_ms, max_diff,
                    ref_top == cache_top ? "YES" : "NO", ref_top, cache_top);
        halo_dory2_destroy(eng);
        return (max_diff < 1e-4f && ref_top == cache_top) ? 0 : 9;
    }

    if (bench_smallm >= 1 && bench_smallm <= 6) {
        std::vector<int32_t> toks(static_cast<size_t>(bench_smallm), 123);
        std::vector<float> multi_logits(static_cast<size_t>(bench_smallm) * logits.size());
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (bench_smallm == 1) {
            if (halo_dory2_decode_step(eng, 123, logits.data()) != 0) return 5;
        } else {
            if (halo_dory2_verify_begin(eng, toks.data(), bench_smallm, multi_logits.data()) != 0) return 5;
            if (halo_dory2_verify_commit(eng, bench_smallm) != 0) return 5;
        }
        const int iters = 10;
        double tot_ms = 0.0;
        for (int it = 0; it < iters; ++it) {
            if (halo_dory2_reset(eng, loops) != 0) return 3;
            auto b0 = std::chrono::steady_clock::now();
            if (bench_smallm == 1) {
                if (halo_dory2_decode_step(eng, 123, logits.data()) != 0) return 5;
            } else {
                if (halo_dory2_verify_begin(eng, toks.data(), bench_smallm, multi_logits.data()) != 0) return 5;
                if (halo_dory2_verify_commit(eng, bench_smallm) != 0) return 5;
            }
            auto b1 = std::chrono::steady_clock::now();
            tot_ms += std::chrono::duration<double, std::milli>(b1 - b0).count();
        }
        std::printf("[smallm L=%d M=%d] %.2f ms/pass (%.2f ms/tok)\n",
                    loops, bench_smallm, tot_ms / iters, (tot_ms / iters) / bench_smallm);
        halo_dory2_destroy(eng);
        return 0;
    }

    if (verify_spec_k > 0) {
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        if (halo_dory2_decode_step(eng, argmax(logits), logits.data()) != 0) return 5;

        std::vector<int32_t> base_toks;
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        int next_tok = argmax(logits);
        auto b0 = std::chrono::steady_clock::now();
        for (int s = 0; s < gen_steps; ++s) {
            base_toks.push_back(next_tok);
            if (s + 1 == gen_steps) break;
            if (halo_dory2_decode_step(eng, next_tok, logits.data()) != 0) return 5;
            next_tok = argmax(logits);
        }
        auto b1 = std::chrono::steady_clock::now();
        const double base_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
        const double base_tps = gen_steps * 1000.0 / base_ms;

        std::vector<int32_t> spec_toks;
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        int pending = argmax(logits);
        spec_toks.push_back(pending);
        HaloDory2SpecStats st{};
        int32_t out_buf[8]{};
        auto s0 = std::chrono::steady_clock::now();
        while (static_cast<int>(spec_toks.size()) < gen_steps) {
            const int n_emit = halo_dory2_spec_decode_greedy(eng, pending, verify_spec_k, out_buf, &st);
            if (n_emit <= 0) return 5;
            for (int j = 0; j < n_emit && static_cast<int>(spec_toks.size()) < gen_steps; ++j) {
                spec_toks.push_back(out_buf[j]);
            }
            pending = out_buf[n_emit - 1];
        }
        auto s1 = std::chrono::steady_clock::now();
        const double spec_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        const double spec_tps = gen_steps * 1000.0 / spec_ms;

        int first_mismatch = -1;
        int matches = 0;
        for (int i = 0; i < gen_steps; ++i) {
            if (base_toks[i] == spec_toks[i]) ++matches;
            else if (first_mismatch < 0) first_mismatch = i;
        }
        const double alpha = st.total_drafted > 0 ? (100.0 * st.total_accepted / st.total_drafted) : 0.0;
        const double avg_emit = st.total_cycles > 0 ? (static_cast<double>(st.total_emitted) / st.total_cycles) : 0.0;
        std::printf("[verify-spec L=%d K=%d] base=%.2f tok/s (%.2f ms) | spec=%.2f tok/s (%.2f ms, %.2fx) | "
                    "match=%d/%d (first_mismatch=%d) | cycles=%lld alpha=%.1f%% avg_emit=%.2f\n",
                    loops, verify_spec_k, base_tps, base_ms, spec_tps, spec_ms, spec_tps / base_tps,
                    matches, gen_steps, first_mismatch,
                    static_cast<long long>(st.total_cycles), alpha, avg_emit);
        halo_dory2_destroy(eng);
        return 0;
    }

    if (verify_pld) {
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        int32_t warm_tok = argmax(logits);
        if (halo_dory2_decode_greedy(eng, warm_tok, &warm_tok) != 0) return 5;
        int32_t warm_in[4] = {warm_tok, warm_tok, warm_tok, warm_tok};
        int32_t warm_out[4]{};
        if (halo_dory2_spec_verify_greedy(eng, warm_in, 4, warm_out, nullptr) <= 0) return 5;

        std::vector<int32_t> base_toks;
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        int32_t next_tok = argmax(logits);
        auto b0 = std::chrono::steady_clock::now();
        for (int s = 0; s < gen_steps; ++s) {
            base_toks.push_back(next_tok);
            if (s + 1 == gen_steps) break;
            if (halo_dory2_decode_greedy(eng, next_tok, &next_tok) != 0) return 5;
        }
        auto b1 = std::chrono::steady_clock::now();
        const double base_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
        const double base_tps = gen_steps * 1000.0 / base_ms;

        if (halo_dory2_reset(eng, loops) != 0) return 3;
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        std::vector<int32_t> history = prompt;
        int32_t pending = argmax(logits);
        std::vector<int32_t> pld_toks;
        pld_toks.push_back(pending);
        history.push_back(pending);

        HaloDory2SpecStats st{};
        int64_t pld_hits = 0, pld_misses = 0;
        int32_t in_buf[4]{};
        int32_t out_buf[4]{};
        auto p0 = std::chrono::steady_clock::now();
        while (static_cast<int>(pld_toks.size()) < gen_steps) {
            const int rem = gen_steps - static_cast<int>(pld_toks.size());
            const int max_k = std::min(3, rem);
            int draft_len = 0;
            const int hlen = static_cast<int>(history.size());
            const int win_start = std::max(0, hlen - 4096);
            for (int n = 4; n >= 2 && draft_len == 0; --n) {
                if (hlen < n + 1) continue;
                for (int i = hlen - n - 1; i >= win_start; --i) {
                    bool eq = true;
                    for (int k = 0; k < n; ++k) {
                        if (history[i + k] != history[hlen - n + k]) { eq = false; break; }
                    }
                    if (eq) {
                        const int avail = std::min(max_k, hlen - (i + n));
                        if (avail >= 1) {
                            in_buf[0] = pending;
                            for (int k = 0; k < avail; ++k) in_buf[1 + k] = history[i + n + k];
                            draft_len = avail;
                            break;
                        }
                    }
                }
            }

            if (draft_len >= 1) {
                ++pld_hits;
                const int n_emit = halo_dory2_spec_verify_greedy(eng, in_buf, draft_len + 1, out_buf, &st);
                if (n_emit <= 0) return 5;
                for (int j = 0; j < n_emit && static_cast<int>(pld_toks.size()) < gen_steps; ++j) {
                    pld_toks.push_back(out_buf[j]);
                    history.push_back(out_buf[j]);
                }
                pending = out_buf[n_emit - 1];
            } else {
                ++pld_misses;
                int32_t tok = 0;
                if (halo_dory2_decode_greedy(eng, pending, &tok) != 0) return 5;
                pld_toks.push_back(tok);
                history.push_back(tok);
                pending = tok;
            }
        }
        auto p1 = std::chrono::steady_clock::now();
        const double pld_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
        const double pld_tps = gen_steps * 1000.0 / pld_ms;

        int first_mismatch = -1, matches = 0;
        for (int i = 0; i < gen_steps; ++i) {
            if (base_toks[i] == pld_toks[i]) ++matches;
            else if (first_mismatch < 0) first_mismatch = i;
        }
        const double alpha = st.total_drafted > 0 ? (100.0 * st.total_accepted / st.total_drafted) : 0.0;
        const double avg_emit = st.total_cycles > 0 ? (static_cast<double>(st.total_emitted) / st.total_cycles) : 0.0;
        std::printf("[verify-pld L=%d] base=%.2f tok/s (%.2f ms) | pld=%.2f tok/s (%.2f ms, %.2fx) | "
                    "match=%d/%d (first_mismatch=%d) | hits=%lld misses=%lld alpha=%.1f%% avg_emit=%.2f\n",
                    loops, base_tps, base_ms, pld_tps, pld_ms, pld_tps / base_tps,
                    matches, gen_steps, first_mismatch,
                    static_cast<long long>(pld_hits), static_cast<long long>(pld_misses), alpha, avg_emit);
        halo_dory2_destroy(eng);
        return 0;
    }

    if (spec_k > 0) {
        if (halo_dory2_reset(eng, loops) != 0) return 3;
        auto tp0 = std::chrono::steady_clock::now();
        if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
        auto tp1 = std::chrono::steady_clock::now();
        std::printf("prefill %zu tokens in %.2f ms\n", prompt.size(),
                    std::chrono::duration<double, std::milli>(tp1 - tp0).count());

        int pending = argmax(logits);
        std::vector<int32_t> emitted_all;
        emitted_all.push_back(pending);
        HaloDory2SpecStats st{};
        int32_t out_buf[8]{};
        auto td0 = std::chrono::steady_clock::now();
        while (static_cast<int>(emitted_all.size()) < gen_steps) {
            const int n_emit = halo_dory2_spec_decode_greedy(eng, pending, spec_k, out_buf, &st);
            if (n_emit <= 0) return 5;
            bool hit_eos = false;
            for (int j = 0; j < n_emit && static_cast<int>(emitted_all.size()) < gen_steps; ++j) {
                emitted_all.push_back(out_buf[j]);
                if (out_buf[j] == 2 || out_buf[j] == 11) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos) break;
            pending = out_buf[n_emit - 1];
        }
        auto td1 = std::chrono::steady_clock::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        const double alpha = st.total_drafted > 0 ? (100.0 * st.total_accepted / st.total_drafted) : 0.0;
        const double avg_emit = st.total_cycles > 0 ? (static_cast<double>(st.total_emitted) / st.total_cycles) : 0.0;
        std::printf("gen:");
        for (int32_t t : emitted_all) std::printf(" %d", t);
        std::printf("\nspec decode (K=%d) %zu tokens in %.2f ms (%.2f tok/s) | cycles=%lld alpha=%.1f%% avg_emit=%.2f\n",
                    spec_k, emitted_all.size(), dec_ms, emitted_all.size() * 1000.0 / dec_ms,
                    static_cast<long long>(st.total_cycles), alpha, avg_emit);
        halo_dory2_destroy(eng);
        return 0;
    }

    if (halo_dory2_reset(eng, loops) != 0) return 3;

    auto tp0 = std::chrono::steady_clock::now();
    if (halo_dory2_prefill(eng, prompt.data(), static_cast<int32_t>(prompt.size()), logits.data()) != 0) return 4;
    auto tp1 = std::chrono::steady_clock::now();
    std::printf("prefill %zu tokens in %.2f ms\n", prompt.size(),
                std::chrono::duration<double, std::milli>(tp1 - tp0).count());

    if (dump_logits) {
        FILE* f = std::fopen(dump_logits, "wb");
        if (f) {
            std::fwrite(logits.data(), sizeof(float), logits.size(), f);
            std::fclose(f);
        }
    }

    int next_tok = argmax(logits);
    std::printf("gen:");
    auto td0 = std::chrono::steady_clock::now();
    for (int s = 0; s < gen_steps; ++s) {
        std::printf(" %d", next_tok);
        if (next_tok == 2 || next_tok == 11) break;
        if (halo_dory2_decode_step(eng, next_tok, logits.data()) != 0) return 5;
        next_tok = argmax(logits);
    }
    auto td1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    std::printf("\ndecode %d steps in %.2f ms (%.2f tok/s)\n",
                gen_steps, dec_ms, gen_steps > 0 ? (gen_steps * 1000.0 / dec_ms) : 0.0);

    halo_dory2_destroy(eng);
    return 0;
}
