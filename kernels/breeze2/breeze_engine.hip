// End-to-end Breeze-TTS-2 HIP Engine (C ABI: halo_breeze.h) for AMD Strix Halo (gfx1151).
// Orchestrates:
//   1. T5Gemma2 Text Encoder (CPU embed_tokens + GPU W8A16)
//   2. Reference audio RVQ code embedding merge (for saved .voice.json profiles)
//   3. Qwen3 28L Semantic Backbone (prefill + HIP Graph decode, B=1 and CFG-fused B=2)
//   4. BreezeDepthDecoder 12L Llama-3 (single-graph 15-step unrolled HIP Graph, B=1 and B=2)
//   5. Qwen3TTSTokenizerV2 MIOpen-free FP16 Audio Codec Decoder (causal chunked streaming)

#include "halo_breeze.h"
#include "text_encoder.hip"
#include "backbone_engine.hip"
#include "depth_engine.hip"
#include "codec_engine.hip"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kBackboneEosId = 2051;     // config.vocab_size = 2051 (index 2051 in lm_head[2052])
constexpr int kCodebookPadId = 2050;
constexpr int kNumCodebooks = 16;
constexpr int kCodebookVocab = 2051;
constexpr int kBackboneHidden = 2048;
// Left context for chunked codec decode. The pre-transformer stacks 8 layers, each with a
// 72-frame window, so one window is not enough to match a full decode: measured on two
// distinct voices, 72 frames gives ~28 dB SNR and 144 gives ~50 dB. Streaming keeps 72 for speed.
constexpr int kCodecContextFrames = 144;
constexpr int kCodecContextStreamFrames = 72;
constexpr int kMaxPromptRows = 1024;

// Embed the <|audio_eos|> separator frame as 16 codebook-EOS (token 0) entries,
// matching the reference model (not a text-encoder token embedding).
__global__ void embed_eos_frame_kernel(
    const hip_bfloat16* __restrict__ audio_embed,
    hip_bfloat16* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kBackboneHidden) return;
    float sum = 0.0f;
    #pragma unroll
    for (int cb = 0; cb < kNumCodebooks; ++cb) {
        const size_t idx = static_cast<size_t>(cb) * kCodebookVocab * kBackboneHidden + c;
        sum += static_cast<float>(audio_embed[idx]);
    }
    out[c] = hip_bfloat16(sum);
}

// Embed a sequence of reference audio frames [ref_frames, 16] int16 -> [ref_frames, 2048] BF16
__global__ void embed_ref_frames_kernel(
    const hip_bfloat16* __restrict__ audio_embed,
    const int16_t* __restrict__ ref_codes,
    hip_bfloat16* __restrict__ out,
    int ref_frames) {
    const int f = blockIdx.x;
    const int c = threadIdx.x + blockIdx.y * blockDim.x;
    if (f >= ref_frames || c >= kBackboneHidden) return;
    float sum = 0.0f;
    #pragma unroll
    for (int cb = 0; cb < kNumCodebooks; ++cb) {
        const int tok = static_cast<int>(ref_codes[f * kNumCodebooks + cb]);
        const int idx = cb * kCodebookVocab + tok;
        sum += static_cast<float>(audio_embed[static_cast<size_t>(idx) * kBackboneHidden + c]);
    }
    out[static_cast<size_t>(f) * kBackboneHidden + c] = hip_bfloat16(sum);
}

static bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

static int32_t sample_backbone_logits(
    const float* cond_logits,
    const float* uncond_logits,
    float cfg_scale,
    float temperature,
    int32_t top_k,
    float top_p,
    float repetition_penalty,
    const std::vector<int32_t>& history,
    std::mt19937_64& rng) {
    float logits[2052];
    for (int i = 0; i < 2052; ++i) {
        float v = cond_logits[i];
        if (uncond_logits != nullptr) {
            v = uncond_logits[i] + cfg_scale * (v - uncond_logits[i]);
        }
        logits[i] = v;
    }
    // Suppress reserved codec tokens [2048, 2049, 2050] (keep 0..2047 and EOS=2051!)
    logits[2048] = -INFINITY;
    logits[2049] = -INFINITY;
    logits[2050] = -INFINITY;

    // Repetition penalty on generated cb0 history
    if (repetition_penalty > 1.0f && !history.empty()) {
        bool seen[2052]{};
        for (int32_t tok : history) {
            if (tok >= 0 && tok < 2052 && !seen[tok]) {
                seen[tok] = true;
                logits[tok] = (logits[tok] > 0.0f) ? (logits[tok] / repetition_penalty)
                                                   : (logits[tok] * repetition_penalty);
            }
        }
    }

    if (temperature <= 1e-6f || top_k == 1) {
        int best = 0;
        for (int i = 1; i < 2052; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }

    // Collect valid candidates
    std::vector<std::pair<float, int>> cands;
    cands.reserve(2052);
    for (int i = 0; i < 2052; ++i) {
        if (std::isfinite(logits[i])) cands.push_back({logits[i], i});
    }
    const int k = (top_k > 0 && top_k < static_cast<int>(cands.size())) ? top_k : static_cast<int>(cands.size());
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cands.resize(k);

    const float max_v = cands[0].first;
    std::vector<float> probs(k);
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((cands[i].first - max_v) / temperature);
        sum_p += probs[i];
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = k;
        for (int i = 0; i < k; ++i) {
            cum += probs[i] / sum_p;
            if (cum >= top_p) { keep = i + 1; break; }
        }
        cands.resize(keep);
        probs.resize(keep);
        sum_p = 0.0f;
        for (float p : probs) sum_p += p;
    }
    std::uniform_real_distribution<float> dist(0.0f, sum_p);
    float u = dist(rng);
    float cdf = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (u <= cdf) return cands[i].second;
    }
    return cands.back().second;
}

}  // namespace

struct HaloBreezeEngine {
    std::string profile_name;
    halo_breeze_te::TextEncoderState te;
    halo_breeze_bb::BackboneState bb;
    halo_breeze_dd::DepthDecoderState dd;
    halo_breeze_codec::CodecDecoderState codec;
    hipStream_t stream = nullptr;

    // Reusable prefill merge buffers
    hip_bfloat16* d_prefill_emb = nullptr;  // [2, 1024, 2048]
    hip_bfloat16* d_seg_emb = nullptr;      // [1024, 2048]
    hip_bfloat16* d_neg_emb = nullptr;      // [1024, 2048]
    hip_bfloat16* d_ref_emb = nullptr;      // [1024, 2048]
    hip_bfloat16* d_eos_emb = nullptr;      // [1, 2048] (audio frame of 16 codebook-EOS 0s)
    int16_t* d_ref_codes = nullptr;         // [1024 * 16]

    ~HaloBreezeEngine() {
        if (d_prefill_emb) hipFree(d_prefill_emb);
        if (d_seg_emb) hipFree(d_seg_emb);
        if (d_neg_emb) hipFree(d_neg_emb);
        if (d_ref_emb) hipFree(d_ref_emb);
        if (d_eos_emb) hipFree(d_eos_emb);
        if (d_ref_codes) hipFree(d_ref_codes);
        if (stream) hipStreamDestroy(stream);
    }

    // Build one branch's merged embeddings [seq_len, 2048] on GPU.
    // Layout:
    //   - If num_text_segs == 1 (no ref audio): [text_seg_0]
    //   - If num_text_segs == 2 (with ref audio): [text_seg_0, ref_audio_embeds, audio_eos_emb, text_seg_1]
    int build_branch_embeds(const int32_t* text_ids, const int32_t* seg_lens, int num_segs,
                            const hip_bfloat16* ref_emb, int ref_frames,
                            hip_bfloat16* d_dst, int& out_len) {
        if (num_segs <= 0 || num_segs > 2) return -1;
        if (num_segs == 2 && (ref_frames <= 0 || ref_emb == nullptr)) return -1;
        int offset = 0;
        int id_off = 0;

        // Segment 0 (ref_text if cloning, else main text)
        int len0 = seg_lens[0];
        if (len0 <= 0 || offset + len0 > kMaxPromptRows) return -1;
        if (te.encode(text_ids + id_off, len0, d_dst + static_cast<size_t>(offset) * kBackboneHidden, stream) != 0)
            return -1;
        offset += len0;
        id_off += len0;

        if (num_segs == 2) {
            if (offset + ref_frames + 1 > kMaxPromptRows) return -1;
            HALO_HIP_CHECK(hipMemcpyAsync(
                d_dst + static_cast<size_t>(offset) * kBackboneHidden,
                ref_emb,
                static_cast<size_t>(ref_frames) * kBackboneHidden * sizeof(hip_bfloat16),
                hipMemcpyDeviceToDevice, stream));
            offset += ref_frames;

            // Append audio_eos frame embedding (sum of codebook-EOS code 0 embeddings)
            HALO_HIP_CHECK(hipMemcpyAsync(
                d_dst + static_cast<size_t>(offset) * kBackboneHidden,
                d_eos_emb,
                kBackboneHidden * sizeof(hip_bfloat16),
                hipMemcpyDeviceToDevice, stream));
            offset += 1;

            int len1 = seg_lens[1];
            if (len1 <= 0 || offset + len1 > kMaxPromptRows) return -1;
            if (te.encode(text_ids + id_off, len1, d_dst + static_cast<size_t>(offset) * kBackboneHidden, stream) != 0)
                return -1;
            offset += len1;
        }
        out_len = offset;
        return 0;
    }
};

extern "C" {

HaloBreezeEngine* halo_breeze_load(const char* model_dir) {
    if (!model_dir) return nullptr;
    std::string dir(model_dir);
    auto* eng = new HaloBreezeEngine();

    std::string te_path = dir + "/breeze_te_w8a16.safetensors";
    std::string bb_path = file_exists(dir + "/breeze_bb_u4a16.safetensors")
        ? (dir + "/breeze_bb_u4a16.safetensors")
        : (dir + "/breeze_bb_w8a16.safetensors");
    std::string dd_path = file_exists(dir + "/breeze_dd_u4a16.safetensors")
        ? (dir + "/breeze_dd_u4a16.safetensors")
        : (dir + "/breeze_dd_w8a16.safetensors");
    std::string codec_path = dir + "/breeze_codec_fp16.safetensors";

    eng->profile_name = (bb_path.find("u4a16") != std::string::npos) ? "breeze2-ms" : "breeze2-hp";

    if (hipStreamCreate(&eng->stream) != hipSuccess) { delete eng; return nullptr; }
    if (!eng->te.load(te_path.c_str()) ||
        !eng->bb.load(bb_path.c_str()) ||
        !eng->dd.load(dd_path.c_str(), eng->bb.audio_embed) ||
        !eng->codec.load(codec_path.c_str())) {
        delete eng;
        return nullptr;
    }

    if (hipMalloc(&eng->d_prefill_emb, static_cast<size_t>(2) * 1024 * kBackboneHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&eng->d_seg_emb, static_cast<size_t>(1024) * kBackboneHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&eng->d_neg_emb, static_cast<size_t>(1024) * kBackboneHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&eng->d_ref_emb, static_cast<size_t>(1024) * kBackboneHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&eng->d_eos_emb, static_cast<size_t>(kBackboneHidden) * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&eng->d_ref_codes, static_cast<size_t>(1024) * kNumCodebooks * sizeof(int16_t)) != hipSuccess) {
        delete eng;
        return nullptr;
    }

    // Pre-encode the audio_eos frame as the sum of the 16 codebook-EOS (token 0)
    // audio embeddings, matching the reference model and audio.cpp.
    embed_eos_frame_kernel<<<dim3((kBackboneHidden + 255) / 256), dim3(256), 0, eng->stream>>>(
        eng->bb.audio_embed, eng->d_eos_emb);
    // Pre-capture HIP Graphs for B=1 and B=2 so first request has zero graph-capture latency
    eng->bb.ensure_graph(1);
    eng->bb.ensure_graph(2);
    eng->dd.ensure_graph(1);
    eng->dd.ensure_graph(2);
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));

    std::fprintf(stderr, "[breeze2-halo] loaded profile=%s (bb=%s, dd=%s)\n",
                 eng->profile_name.c_str(),
                 eng->bb.is_u4 ? "u4a16" : "w8a16",
                 eng->dd.is_u4 ? "u4a16" : "w8a16");
    return eng;
}

void halo_breeze_free(HaloBreezeEngine* engine) {
    delete engine;
}

const char* halo_breeze_profile(const HaloBreezeEngine* engine) {
    return engine ? engine->profile_name.c_str() : "unknown";
}

int halo_breeze_generate(
    HaloBreezeEngine* engine,
    const int32_t* pos_text_ids,
    const int32_t* pos_text_seg_lens,
    int32_t pos_num_text_segs,
    const int32_t* neg_text_ids,
    const int32_t* neg_text_seg_lens,
    int32_t neg_num_text_segs,
    const int16_t* ref_codes,
    int32_t ref_frames,
    float cfg_scale,
    float temperature,
    int32_t top_k,
    float top_p,
    float repetition_penalty,
    uint64_t seed,
    int32_t max_new_tokens,
    int32_t chunk_frames,
    HaloBreezeChunkCb chunk_cb,
    void* user_data,
    HaloBreezeMetrics* out_metrics) {
    if (!engine || !pos_text_ids || !pos_text_seg_lens || pos_num_text_segs <= 0) return -1;
    if (max_new_tokens <= 0 || max_new_tokens > 1500) max_new_tokens = 750;
    if (chunk_frames <= 0) chunk_frames = 8;
    const int codec_context = chunk_frames >= 16 ? kCodecContextFrames : kCodecContextStreamFrames;

    auto t_start = std::chrono::steady_clock::now();
    auto ms_since = [](auto t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const bool use_cfg = (std::fabs(cfg_scale - 1.0f) > 1e-4f) && (neg_text_ids != nullptr) && (neg_num_text_segs > 0);
    const int batch = use_cfg ? 2 : 1;

    // 1. Embed reference audio frames (if provided)
    auto t_te = std::chrono::steady_clock::now();
    const hip_bfloat16* d_ref_ptr = nullptr;
    if (ref_codes != nullptr && ref_frames > 0) {
        if (ref_frames > 1024) ref_frames = 1024;
        HALO_HIP_CHECK(hipMemcpyAsync(engine->d_ref_codes, ref_codes,
                                      static_cast<size_t>(ref_frames) * kNumCodebooks * sizeof(int16_t),
                                      hipMemcpyHostToDevice, engine->stream));
        embed_ref_frames_kernel<<<dim3(ref_frames, (kBackboneHidden + 255) / 256), dim3(256), 0, engine->stream>>>(
            engine->bb.audio_embed, engine->d_ref_codes, engine->d_ref_emb, ref_frames);
        d_ref_ptr = engine->d_ref_emb;
    }

    // Build cond branch embeddings
    int pos_len = 0;
    if (engine->build_branch_embeds(pos_text_ids, pos_text_seg_lens, pos_num_text_segs,
                                    d_ref_ptr, ref_frames, engine->d_seg_emb, pos_len) != 0) {
        return -1;
    }
    int prefill_len = pos_len;
    int neg_len = pos_len;
    int32_t left_pad[2] = {0, 0};

    if (use_cfg) {
        if (engine->build_branch_embeds(neg_text_ids, neg_text_seg_lens, neg_num_text_segs,
                                        d_ref_ptr, ref_frames, engine->d_neg_emb, neg_len) != 0) {
            return -1;
        }
        prefill_len = std::max(pos_len, neg_len);
        if (prefill_len > kMaxPromptRows) return -1;
        // Left-pad both branches to prefill_len in d_prefill_emb [2, prefill_len, 2048].
        // Pads are excluded from attention and from RoPE positions via d_left_pad.
        HALO_HIP_CHECK(hipMemsetAsync(engine->d_prefill_emb, 0,
                                      static_cast<size_t>(2) * prefill_len * kBackboneHidden * sizeof(hip_bfloat16),
                                      engine->stream));
        const int pad_pos = prefill_len - pos_len;
        const int pad_neg = prefill_len - neg_len;
        left_pad[0] = pad_pos;
        left_pad[1] = pad_neg;
        if (pos_len > 0) {
            HALO_HIP_CHECK(hipMemcpyAsync(
                engine->d_prefill_emb + static_cast<size_t>(pad_pos) * kBackboneHidden,
                engine->d_seg_emb,
                static_cast<size_t>(pos_len) * kBackboneHidden * sizeof(hip_bfloat16),
                hipMemcpyDeviceToDevice, engine->stream));
        }
        if (neg_len > 0) {
            HALO_HIP_CHECK(hipMemcpyAsync(
                engine->d_prefill_emb + static_cast<size_t>(prefill_len + pad_neg) * kBackboneHidden,
                engine->d_neg_emb,
                static_cast<size_t>(neg_len) * kBackboneHidden * sizeof(hip_bfloat16),
                hipMemcpyDeviceToDevice, engine->stream));
        }
    } else {
        if (pos_len > kMaxPromptRows) return -1;
        HALO_HIP_CHECK(hipMemcpyAsync(
            engine->d_prefill_emb, engine->d_seg_emb,
            static_cast<size_t>(pos_len) * kBackboneHidden * sizeof(hip_bfloat16),
            hipMemcpyDeviceToDevice, engine->stream));
    }
    HALO_HIP_CHECK(hipStreamSynchronize(engine->stream));
    double text_enc_ms = ms_since(t_te);

    // 2. Backbone prefill
    auto t_pf = std::chrono::steady_clock::now();
    if (engine->bb.prefill(engine->d_prefill_emb, prefill_len, batch, use_cfg ? left_pad : nullptr,
                           engine->stream) != 0) return -1;
    float h_logits[2 * 2052];
    HALO_HIP_CHECK(hipMemcpyAsync(h_logits, engine->bb.d_logits,
                                  static_cast<size_t>(batch) * 2052 * sizeof(float),
                                  hipMemcpyDeviceToHost, engine->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(engine->stream));
    double prefill_ms = ms_since(t_pf);

    std::mt19937_64 rng(seed);
    std::vector<int32_t> cb0_history;
    cb0_history.reserve(max_new_tokens);
    std::vector<int32_t> all_frames;  // flat [T * 16]
    all_frames.reserve(static_cast<size_t>(max_new_tokens) * kNumCodebooks);

    int32_t cur_cb0 = sample_backbone_logits(
        h_logits, use_cfg ? (h_logits + 2052) : nullptr,
        cfg_scale, temperature, top_k, top_p, repetition_penalty, cb0_history, rng);

    double backbone_ms = 0.0, depth_ms = 0.0, codec_ms = 0.0, ttfa_ms = 0.0;
    int decoded_frames = 0;
    std::vector<float> pcm_f32;
    std::vector<int16_t> pcm_s16;

    auto flush_codec = [&](bool is_final) -> int {
        const int total_f = static_cast<int>(all_frames.size()) / kNumCodebooks;
        const int new_f = total_f - decoded_frames;
        if (new_f <= 0) {
            if (is_final && chunk_cb) chunk_cb(nullptr, 0, 1, user_data);
            return 0;
        }
        auto tc0 = std::chrono::steady_clock::now();
        const int ctx = std::min(decoded_frames, codec_context);
        const int start_f = decoded_frames - ctx;
        const int run_f = ctx + new_f;
        pcm_f32.resize(static_cast<size_t>(run_f) * 1920);
        if (engine->codec.decode(&all_frames[static_cast<size_t>(start_f) * kNumCodebooks],
                                 run_f, pcm_f32.data(), engine->stream) != 0) {
            return -1;
        }
        HALO_HIP_CHECK(hipStreamSynchronize(engine->stream));
        codec_ms += ms_since(tc0);

        const int out_samples = new_f * 1920;
        const float* src = pcm_f32.data() + static_cast<size_t>(ctx) * 1920;
        pcm_s16.resize(out_samples);
        for (int i = 0; i < out_samples; ++i) {
            float v = std::max(-1.0f, std::min(1.0f, src[i]));
            pcm_s16[i] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
        }
        decoded_frames = total_f;
        if (ttfa_ms == 0.0) ttfa_ms = ms_since(t_start);
        if (chunk_cb) {
            int cb_rc = chunk_cb(pcm_s16.data(), out_samples, is_final ? 1 : 0, user_data);
            if (cb_rc != 0) return 1;  // caller aborted stream
        }
        return 0;
    };

    // 3. Autoregressive frame loop (12.5 Hz -> 80 ms/frame)
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cur_cb0 == kBackboneEosId) break;
        if (prefill_len + step >= 2047) break;

        // Depth decoder 15-step single HIP Graph
        auto td0 = std::chrono::steady_clock::now();
        int32_t depth15[15]{};
        uint64_t step_seed = rng();
        if (engine->dd.run_15steps(engine->bb.d_norm, cur_cb0, cfg_scale, temperature, top_k, top_p,
                                   step_seed, batch, depth15, engine->stream) != 0) {
            return -1;
        }
        HALO_HIP_CHECK(hipStreamSynchronize(engine->stream));
        depth_ms += ms_since(td0);

        int32_t frame[16];
        frame[0] = cur_cb0;
        bool all_pad = (cur_cb0 == kCodebookPadId);
        for (int i = 0; i < 15; ++i) {
            frame[i + 1] = depth15[i];
            if (depth15[i] != kCodebookPadId) all_pad = false;
        }
        if (!all_pad) {
            all_frames.insert(all_frames.end(), frame, frame + 16);
        }

        // Stream chunk if ready (first chunk = 1 frame = 80ms for minimal TTFA!)
        const int cur_total = static_cast<int>(all_frames.size()) / kNumCodebooks;
        const int target_chunk = (decoded_frames == 0) ? 1 : chunk_frames;
        if (cur_total - decoded_frames >= target_chunk) {
            int rc = flush_codec(false);
            if (rc < 0) return -1;
            if (rc > 0) break;  // client disconnected
        }

        // Next backbone decode step (HIP Graph)
        auto tb0 = std::chrono::steady_clock::now();
        const int pos_cond = pos_len + step;
        const int pos_uncond = use_cfg ? (neg_len + step) : pos_cond;
        if (engine->bb.decode_step(frame, pos_cond, pos_uncond, batch, engine->stream) != 0) return -1;
        HALO_HIP_CHECK(hipMemcpyAsync(h_logits, engine->bb.d_logits,
                                      static_cast<size_t>(batch) * 2052 * sizeof(float),
                                      hipMemcpyDeviceToHost, engine->stream));
        HALO_HIP_CHECK(hipStreamSynchronize(engine->stream));
        backbone_ms += ms_since(tb0);

        cb0_history.push_back(cur_cb0);
        cur_cb0 = sample_backbone_logits(
            h_logits, use_cfg ? (h_logits + 2052) : nullptr,
            cfg_scale, temperature, top_k, top_p, repetition_penalty, cb0_history, rng);
    }

    if (flush_codec(true) < 0) return -1;

    if (out_metrics) {
        out_metrics->text_enc_ms = text_enc_ms;
        out_metrics->prefill_ms = prefill_ms;
        out_metrics->backbone_ms = backbone_ms;
        out_metrics->depth_ms = depth_ms;
        out_metrics->codec_ms = codec_ms;
        out_metrics->ttfa_ms = ttfa_ms;
        out_metrics->total_ms = ms_since(t_start);
        out_metrics->num_frames = decoded_frames;
        out_metrics->sample_rate = 24000;
    }
    return 0;
}

int halo_breeze_encode_ref_audio(
    HaloBreezeEngine* /*engine*/,
    const float* /*pcm_24k*/,
    int32_t /*num_samples*/,
    int16_t* /*out_codes*/,
    int32_t /*max_frames*/) {
    // Mimi encoder stub: saved .voice.json profiles carry pre-encoded 16-RVQ codes.
    // Inline WAV cloning will be wired next if needed.
    return -1;
}

}  // extern "C"
