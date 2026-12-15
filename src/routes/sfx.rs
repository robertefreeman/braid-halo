//! POST /v1/audio/sound-effects: Stable Audio 3 Small-SFX, answering exactly like the retired `audio-sfx` front so existing
//! clients only change their base URL (or nothing, while :8233 is mapped to this app):
//!   202 {id, status, status_url, audio_url}; 429 + Retry-After when the GPU queue is full; 422 {detail:[...]} on bad bodies;
//!   GET /v1/jobs/{id} (model "stable-audio-3-small-sfx", audio_url only once succeeded); GET /v1/jobs/{id}/audio (409 until ready);
//!   DELETE /v1/jobs/{id} (only queued jobs cancel, otherwise 409). Those job routes are shared with music (see routes/music.rs).
//!
//! Body rules: `prompt` (1..=max_chars), `duration_seconds`, optional `seed` (0..=2^32-1 or null); any other field is rejected
//! with 422 `extra_forbidden`. Unlike the old service `duration_seconds` may be fractional (>= 0.5).

use crate::config::ModelId;
use crate::engines::sfx::pipeline::{max_supported_duration, SfxRequest, DEFAULT_PADDING_SEC};
use crate::manager::LoadedEngine;
use crate::scheduler::Priority;
use crate::state::{unix_now, AppState, MusicJobRecord};
use axum::{
    extract::State,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use uuid::Uuid;

type ApiErr = (StatusCode, Json<Value>);

fn invalid(field: &str, kind: &str) -> ApiErr {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({ "detail": [{ "loc": ["body", field], "type": kind }] })),
    )
}

pub struct ParsedSfx {
    pub prompt: String,
    pub duration_seconds: f64,
    pub seed: Option<u64>,
}

pub fn parse_body(body: &Value, max_chars: usize, max_duration: f64) -> Result<ParsedSfx, ApiErr> {
    let Some(obj) = body.as_object() else {
        return Err(invalid("body", "model_attributes_type"));
    };
    for k in obj.keys() {
        if !matches!(k.as_str(), "prompt" | "duration_seconds" | "seed") {
            return Err(invalid(k, "extra_forbidden"));
        }
    }
    let prompt = match obj.get("prompt") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(_) => return Err(invalid("prompt", "string_type")),
        None => return Err(invalid("prompt", "missing")),
    };
    if prompt.is_empty() || prompt.chars().count() > max_chars {
        return Err(invalid("prompt", "string_length"));
    }
    let duration_seconds = match obj.get("duration_seconds") {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(_) => return Err(invalid("duration_seconds", "number_type")),
        None => return Err(invalid("duration_seconds", "missing")),
    };
    let cap = max_duration.min(max_supported_duration(DEFAULT_PADDING_SEC));
    if !duration_seconds.is_finite() || duration_seconds < 0.5 || duration_seconds > cap {
        return Err(invalid("duration_seconds", "range"));
    }
    let seed = match obj.get("seed") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(s) if s <= u32::MAX as u64 => Some(s),
            _ => return Err(invalid("seed", "range")),
        },
        Some(_) => return Err(invalid("seed", "int_type")),
    };
    Ok(ParsedSfx { prompt, duration_seconds, seed })
}

/// The legacy front's queue-full answer: 429, `Retry-After: 1`, `{"detail": ...}`.
pub fn queue_full_response(detail: String) -> Response {
    let mut r = (StatusCode::TOO_MANY_REQUESTS, Json(json!({ "detail": detail }))).into_response();
    r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    r
}

pub async fn create_sound_effect(State(st): State<AppState>, Json(body): Json<Value>) -> Result<Response, ApiErr> {
    let cfg = st.manager.config.read().await.clone();
    let entry = cfg.model(ModelId::Sfx);
    if !entry.enabled {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "model 'sfx' is disabled" })),
        ));
    }
    let parsed = parse_body(
        &body,
        entry.limits.max_chars.unwrap_or(2000),
        entry.limits.max_duration_sec.unwrap_or(20.0),
    )?;

    // Take a place in the GPU queue now: a full queue is answered with 429 instead of an accepted job that fails later.
    let ticket = match st.scheduler.enqueue(Priority::High) {
        Ok(t) => t,
        Err(e) => return Ok(queue_full_response(e)),
    };

    let job_id = Uuid::new_v4().simple().to_string();
    let rec = MusicJobRecord {
        id: job_id.clone(),
        job_id: job_id.clone(),
        model: ModelId::Sfx.as_str().to_string(),
        status: "queued".to_string(),
        created_at: unix_now(),
        completed_at: None,
        status_url: format!("/v1/jobs/{job_id}"),
        audio_url: format!("/v1/jobs/{job_id}/audio"),
        metrics: None,
        error: None,
        wav: None,
        legacy_sfx: true,
    };
    st.insert_job(rec.clone());

    let req = SfxRequest {
        prompt: parsed.prompt,
        duration_seconds: parsed.duration_seconds,
        seed: parsed.seed,
        steps: None,
    };
    let st_bg = st.clone();
    let jid = job_id.clone();
    tokio::spawn(async move {
        let fail = |st: &AppState, e: String| {
            if let Some(j) = st.jobs.lock().unwrap().get_mut(&jid) {
                j.status = "failed".to_string();
                j.error = Some(e);
                j.completed_at = Some(unix_now());
            }
        };
        // Short interactive jobs queue ahead of long music renders (no preemption of a render already running).
        let permit = match ticket.wait().await {
            Ok(p) => p,
            Err(e) => return fail(&st_bg, e),
        };
        {
            let mut jobs = st_bg.jobs.lock().unwrap();
            let Some(j) = jobs.get_mut(&jid) else { return };
            if j.status == "cancelled" {
                return;
            }
            j.status = "running".to_string();
        }
        let guard = match st_bg.manager.acquire(ModelId::Sfx).await {
            Ok(g) => g,
            Err(e) => {
                drop(permit);
                return fail(&st_bg, e);
            }
        };
        let result = match &guard.engine {
            LoadedEngine::Sfx(arc) => {
                let arc = arc.clone();
                tokio::task::spawn_blocking(move || arc.lock().unwrap().generate(&req))
                    .await
                    .map_err(|e| format!("join: {e}"))
                    .and_then(|r| r)
            }
            _ => Err("wrong engine type".to_string()),
        };
        drop(guard);
        drop(permit);
        let mut map = st_bg.jobs.lock().unwrap();
        if let Some(j) = map.get_mut(&jid) {
            j.completed_at = Some(unix_now());
            match result {
                Ok((wav, metrics)) => {
                    j.status = "succeeded".to_string();
                    j.metrics = serde_json::to_value(&metrics).ok();
                    j.wav = Some(wav);
                }
                Err(e) => {
                    j.status = "failed".to_string();
                    j.error = Some(e);
                }
            }
        }
    });

    Ok((StatusCode::ACCEPTED, Json(rec.legacy_submit_view())).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(v: Value) -> ParsedSfx {
        parse_body(&v, 2000, 20.0).unwrap_or_else(|e| panic!("rejected: {:?}", e.1 .0))
    }
    fn err_type(v: Value) -> String {
        let e = parse_body(&v, 2000, 20.0).err().expect("should reject");
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
        e.1 .0["detail"][0]["type"].as_str().unwrap().to_string()
    }

    #[test]
    fn queue_full_is_429_with_retry_after_and_detail() {
        let r = queue_full_response("GPU queue full (16/16 queued, 1/1 active)".to_string());
        assert_eq!(r.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(r.headers().get(header::RETRY_AFTER).unwrap(), "1");
    }

    #[test]
    fn accepts_the_legacy_contract() {
        let p = ok(json!({ "prompt": " door slam ", "duration_seconds": 5, "seed": 42 }));
        assert_eq!((p.prompt.as_str(), p.duration_seconds, p.seed), ("door slam", 5.0, Some(42)));
        assert_eq!(ok(json!({ "prompt": "x", "duration_seconds": 2, "seed": null })).seed, None);
        assert_eq!(ok(json!({ "prompt": "x", "duration_seconds": 20 })).duration_seconds, 20.0);
        assert_eq!(ok(json!({ "prompt": "x", "duration_seconds": 1.5 })).duration_seconds, 1.5);
    }

    #[test]
    fn rejects_like_the_legacy_service() {
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 5, "steps": 8 })), "extra_forbidden");
        assert_eq!(err_type(json!({ "prompt": "", "duration_seconds": 5 })), "string_length");
        assert_eq!(err_type(json!({ "prompt": "   ", "duration_seconds": 5 })), "string_length");
        assert_eq!(err_type(json!({ "duration_seconds": 5 })), "missing");
        assert_eq!(err_type(json!({ "prompt": "x" })), "missing");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 21 })), "range");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 0 })), "range");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": "5" })), "number_type");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 5, "seed": -1 })), "range");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 5, "seed": 4294967296u64 })), "range");
        assert_eq!(err_type(json!({ "prompt": "x", "duration_seconds": 5, "seed": "7" })), "int_type");
        assert_eq!(err_type(json!([1, 2])), "model_attributes_type");
        let long = "a".repeat(2001);
        assert_eq!(err_type(json!({ "prompt": long, "duration_seconds": 5 })), "string_length");
    }
}
