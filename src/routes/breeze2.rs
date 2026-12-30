use crate::config::ModelId;
use crate::engines::breeze2::ffi::HaloBreezeMetrics;
use crate::engines::breeze2::voices::SavedVoice;
use crate::manager::{LoadedBreeze, LoadedEngine};
use crate::scheduler::Priority;
use crate::state::AppState;
use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::IntoResponse,
    Json,
};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const DEFAULT_INSTRUCT: &str = "Speak clearly and naturally.";

fn encode_wav_s16le(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[derive(Deserialize)]
pub struct SpeechBody {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub saved_voice: Option<String>,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub voice_design: Option<String>,
    #[serde(default)]
    pub voice_description: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
}

struct SynthParams {
    text: String,
    instruction: Option<String>,
    saved_voice: Option<SavedVoice>,
    cfg_scale: f32,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
    max_new_tokens: i32,
    chunk_frames: i32,
}

/// Stage timings of one non-streaming synthesis, for the `x-braid-timings` response header.
fn stage_timings(m: &HaloBreezeMetrics) -> String {
    format!(
        "text_enc_ms={:.2};prefill_ms={:.2};backbone_ms={:.2};depth_ms={:.2};codec_ms={:.2};ttfa_ms={:.2};total_ms={:.2};frames={}",
        m.text_enc_ms, m.prefill_ms, m.backbone_ms, m.depth_ms, m.codec_ms, m.ttfa_ms, m.total_ms, m.num_frames
    )
}

fn tokenize_segments(
    b: &LoadedBreeze,
    params: &SynthParams,
) -> Result<(Vec<i32>, Vec<i32>, Option<Vec<i32>>, Option<Vec<i32>>), String> {
    let tokenize = |s: &str| -> Result<Vec<i32>, String> {
        let enc = b.tokenizer.encode(s, true).map_err(|e| format!("tok: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    };
    let ins = params
        .instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pos_main = match ins {
        Some(i) => format!("[S0]<ins_bos>{i}<ins_eos>{}", params.text),
        None => format!("[S0]{}", params.text),
    };
    let neg_main = format!("[S0]{}", params.text);

    if let Some(sv) = &params.saved_voice {
        let ref_seg = tokenize(&format!("[S0]{}", sv.ref_text))?;
        let main_seg = tokenize(&pos_main)?;
        let mut pos_ids = Vec::with_capacity(ref_seg.len() + main_seg.len());
        pos_ids.extend_from_slice(&ref_seg);
        pos_ids.extend_from_slice(&main_seg);
        let pos_lens = vec![ref_seg.len() as i32, main_seg.len() as i32];
        if (params.cfg_scale - 1.0).abs() > 1e-4 && ins.is_some() {
            let neg_seg = tokenize(&neg_main)?;
            let mut neg_ids = Vec::with_capacity(ref_seg.len() + neg_seg.len());
            neg_ids.extend_from_slice(&ref_seg);
            neg_ids.extend_from_slice(&neg_seg);
            let neg_lens = vec![ref_seg.len() as i32, neg_seg.len() as i32];
            Ok((pos_ids, pos_lens, Some(neg_ids), Some(neg_lens)))
        } else {
            Ok((pos_ids, pos_lens, None, None))
        }
    } else {
        let main_seg = tokenize(&pos_main)?;
        let pos_lens = vec![main_seg.len() as i32];
        if (params.cfg_scale - 1.0).abs() > 1e-4 && ins.is_some() {
            let neg_seg = tokenize(&neg_main)?;
            let neg_lens = vec![neg_seg.len() as i32];
            Ok((main_seg, pos_lens, Some(neg_seg), Some(neg_lens)))
        } else {
            Ok((main_seg, pos_lens, None, None))
        }
    }
}

/// Longest conditional prompt (text tokens + reference audio frames) the engine can hold.
const MAX_PROMPT_ROWS: usize = 1024;
const PROMPT_TOO_LONG: &str = "prompt too long";

fn build_segments(
    b: &LoadedBreeze,
    params: &SynthParams,
) -> Result<(Vec<i32>, Vec<i32>, Option<Vec<i32>>, Option<Vec<i32>>), String> {
    let segments = tokenize_segments(b, params)?;
    // +1 for the audio_eos separator that follows the reference frames.
    let ref_rows = params.saved_voice.as_ref().map_or(0, |sv| sv.frames as usize + 1);
    let rows = segments.0.len() + ref_rows;
    if rows > MAX_PROMPT_ROWS {
        return Err(format!(
            "{PROMPT_TOO_LONG}: {rows} rows, limit {MAX_PROMPT_ROWS}; shorten the text or instruction"
        ));
    }
    Ok(segments)
}

pub async fn list_voices(State(st): State<AppState>) -> Json<Value> {
    let voices_dir = st.manager.config.read().await.server.voices_dir.clone();
    let store = crate::engines::breeze2::voices::VoiceStore::load_dir(std::path::Path::new(&voices_dir));
    let mut ids: Vec<Value> = store
        .map
        .values()
        .map(|v| json!({ "id": v.id, "frames": v.frames }))
        .collect();
    ids.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    Json(json!({ "object": "list", "data": ids }))
}

pub async fn speech(State(st): State<AppState>, Json(body): Json<SpeechBody>) -> impl IntoResponse {
    handle_speech(st, body, false).await
}

pub async fn speech_stream(
    State(st): State<AppState>,
    Json(body): Json<SpeechBody>,
) -> impl IntoResponse {
    handle_speech(st, body, true).await
}

async fn handle_speech(
    st: AppState,
    body: SpeechBody,
    force_stream: bool,
) -> axum::response::Response {
    let cfg = st.manager.config.read().await.clone();
    let limits = cfg.model(ModelId::Breeze2).limits;
    let max_chars = limits.max_chars.unwrap_or(4000);
    let max_dur = limits.max_duration_sec.unwrap_or(120.0);

    let text = body.input.or(body.text).unwrap_or_default();
    if text.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "input text is required" }))).into_response();
    }
    if text.chars().count() > max_chars {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("input exceeds max_chars ({max_chars})") })),
        )
            .into_response();
    }

    let fmt = body
        .response_format
        .as_deref()
        .unwrap_or(if force_stream { "pcm" } else { "wav" });
    let is_stream = force_stream || body.stream.unwrap_or(false) || fmt == "pcm";
    if !is_stream && fmt != "wav" {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "only wav or pcm response_format supported" })),
        )
            .into_response();
    }

    let permit = match st.scheduler.acquire(Priority::High).await {
        Ok(p) => p,
        Err(e) => return (StatusCode::TOO_MANY_REQUESTS, Json(json!({ "detail": e }))).into_response(),
    };
    let guard = match st.manager.acquire(ModelId::Breeze2).await {
        Ok(g) => g,
        Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "detail": e }))).into_response(),
    };
    let breeze_arc: Arc<Mutex<LoadedBreeze>> = match &guard.engine {
        LoadedEngine::Breeze2(a) => a.clone(),
        _ => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "detail": "engine mismatch" }))).into_response(),
    };

    let voice_name = body.saved_voice.or(body.voice_id).or(body.voice);
    let instruction = body
        .instructions
        .or(body.voice_design)
        .or(body.voice_description)
        .or_else(|| Some(DEFAULT_INSTRUCT.to_string()));
    let saved_voice = {
        let locked = breeze_arc.lock().unwrap();
        voice_name.as_deref().and_then(|v| locked.voices.map.get(v).cloned())
    };
    if let Some(ref vn) = voice_name {
        if saved_voice.is_none() && vn != "default" && vn != "alloy" && !vn.is_empty() {
            // Allow voice design if model == breeze-design, else warn and fall back to design
            tracing::debug!("Voice '{vn}' not in saved voices; using voice design");
        }
    }

    let cfg_scale = body.cfg_scale.unwrap_or(if saved_voice.is_some() { 1.0 } else { 3.0 });
    let max_frames = (max_dur * 12.5).round().clamp(16.0, 2000.0) as i32;
    let params = SynthParams {
        text,
        instruction,
        saved_voice,
        cfg_scale,
        temperature: body.temperature.unwrap_or(0.9).max(0.0),
        top_k: body.top_k.unwrap_or(50),
        top_p: body.top_p.unwrap_or(1.0).clamp(1e-4, 1.0),
        repetition_penalty: body.repetition_penalty.unwrap_or(1.1).max(1.0),
        seed: body.seed.unwrap_or(42),
        max_new_tokens: max_frames,
        chunk_frames: if is_stream { 4 } else { 32 },
    };

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _guard = guard;
            let mut b = breeze_arc.lock().unwrap();
            let (pos_ids, pos_lens, neg_ids, neg_lens) = match build_segments(&b, &params) {
                Ok(segments) => segments,
                Err(e) => {
                    // Fail the body rather than return an empty 200.
                    let _ = tx.blocking_send(Err(std::io::Error::other(e)));
                    return;
                }
            };
            let (ref_codes, ref_frames) = match &params.saved_voice {
                Some(sv) => (Some(sv.codes.as_slice()), sv.frames),
                None => (None, 0),
            };
            let _ = b.engine.generate(
                &pos_ids,
                &pos_lens,
                neg_ids.as_deref(),
                neg_lens.as_deref(),
                ref_codes,
                ref_frames,
                params.cfg_scale,
                params.temperature,
                params.top_k,
                params.top_p,
                params.repetition_penalty,
                params.seed,
                params.max_new_tokens,
                params.chunk_frames,
                |chunk, _is_final| {
                    if chunk.is_empty() {
                        return true;
                    }
                    let mut raw = Vec::with_capacity(chunk.len() * 2);
                    for &s in chunk {
                        raw.extend_from_slice(&s.to_le_bytes());
                    }
                    tx.blocking_send(Ok(Bytes::from(raw))).is_ok()
                },
            );
        });
        let stream = ReceiverStream::new(rx);
        return (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "audio/pcm;rate=24000;encoding=signed-integer;bits=16;channels=1"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
    }

    let res: Result<(Vec<u8>, HaloBreezeMetrics), String> = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _guard = guard;
        let mut b = breeze_arc.lock().unwrap();
        let (pos_ids, pos_lens, neg_ids, neg_lens) = build_segments(&b, &params)?;
        let (ref_codes, ref_frames) = match &params.saved_voice {
            Some(sv) => (Some(sv.codes.as_slice()), sv.frames),
            None => (None, 0),
        };
        let mut all_pcm = Vec::new();
        let m = b.engine.generate(
            &pos_ids,
            &pos_lens,
            neg_ids.as_deref(),
            neg_lens.as_deref(),
            ref_codes,
            ref_frames,
            params.cfg_scale,
            params.temperature,
            params.top_k,
            params.top_p,
            params.repetition_penalty,
            params.seed,
            params.max_new_tokens,
            params.chunk_frames,
            |chunk, _| {
                all_pcm.extend_from_slice(chunk);
                true
            },
        )?;
        Ok((encode_wav_s16le(&all_pcm, 24000), m))
    })
    .await
    .map_err(|e| format!("join: {e}"))
    .and_then(|r| r);

    match res {
        Ok((wav, m)) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "audio/wav".to_string()),
                (header::HeaderName::from_static("x-braid-timings"), stage_timings(&m)),
            ],
            wav,
        )
            .into_response(),
        Err(e) => (
            if e.starts_with(PROMPT_TOO_LONG) {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            },
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}
