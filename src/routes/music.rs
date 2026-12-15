use crate::config::ModelId;
use crate::engines::music::ace_pipeline::GenerationRequest;
use crate::manager::LoadedEngine;
use crate::scheduler::Priority;
use crate::state::{unix_now, AppState, MusicJobRecord};
use axum::{
    extract::{Path as AxumPath, State},
    http::{header, StatusCode},
    response::IntoResponse,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

#[derive(Deserialize)]
pub struct MusicGenBody {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub lyrics: Option<String>,
    #[serde(default)]
    pub duration_seconds: Option<f64>,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub generate_score: Option<bool>,
}

pub async fn create_music_generation(
    State(st): State<AppState>,
    headers: axum::http::HeaderMap,
    Json(body): Json<MusicGenBody>,
) -> Result<(StatusCode, Json<MusicJobRecord>), (StatusCode, Json<Value>)> {
    let host_default = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|h| h.to_ascii_lowercase())
        .unwrap_or_default();
    let default_model = if host_default.starts_with("yue2.") {
        "yue2"
    } else {
        "ace"
    };
    let model_str = body.model.as_deref().unwrap_or(default_model);
    let model_id = match ModelId::from_str_loose(model_str) {
        Some(ModelId::Ace) => ModelId::Ace,
        Some(ModelId::Yue2) => ModelId::Yue2,
        _ => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("unsupported music model '{model_str}' (use 'ace' or 'yue2')") })),
            ));
        }
    };

    let cfg = st.manager.config.read().await.clone();
    let entry = cfg.model(model_id);
    if !entry.enabled {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": format!("model '{model_id}' is disabled") })),
        ));
    }

    let style = body.style.or(body.prompt).unwrap_or_default();
    if style.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "style or prompt is required" })),
        ));
    }

    let max_dur = entry.limits.max_duration_sec.unwrap_or(240.0);
    let dur = body.duration_seconds.or(body.duration).unwrap_or(30.0);
    if dur <= 0.0 || dur > max_dur {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("duration_seconds must be in (0, {max_dur}]") })),
        ));
    }

    let job_id = Uuid::new_v4().simple().to_string();
    let rec = MusicJobRecord {
        id: job_id.clone(),
        job_id: job_id.clone(),
        model: model_id.as_str().to_string(),
        status: "queued".to_string(),
        created_at: unix_now(),
        completed_at: None,
        status_url: format!("/v1/jobs/{job_id}"),
        audio_url: format!("/v1/jobs/{job_id}/audio"),
        metrics: None,
        error: None,
        wav: None,
        legacy_sfx: false,
    };
    st.insert_job(rec.clone());

    let req = GenerationRequest {
        style,
        lyrics: body.lyrics.unwrap_or_default(),
        duration_seconds: dur,
        seed: body.seed.unwrap_or(42),
        generate_score: body.generate_score.unwrap_or(true),
    };

    let st_bg = st.clone();
    let jid_bg = job_id.clone();
    tokio::spawn(async move {
        let permit = match st_bg.scheduler.acquire(Priority::Normal).await {
            Ok(p) => p,
            Err(e) => {
                if let Some(j) = st_bg.jobs.lock().unwrap().get_mut(&jid_bg) {
                    j.status = "failed".to_string();
                    j.error = Some(e);
                    j.completed_at = Some(unix_now());
                }
                return;
            }
        };
        {
            let mut jobs = st_bg.jobs.lock().unwrap();
            let Some(j) = jobs.get_mut(&jid_bg) else { return };
            if j.status == "cancelled" {
                return;
            }
            j.status = "running".to_string();
        }
        let guard = match st_bg.manager.acquire(model_id).await {
            Ok(g) => g,
            Err(e) => {
                drop(permit);
                if let Some(j) = st_bg.jobs.lock().unwrap().get_mut(&jid_bg) {
                    j.status = "failed".to_string();
                    j.error = Some(e);
                    j.completed_at = Some(unix_now());
                }
                return;
            }
        };

        let result = match &guard.engine {
            LoadedEngine::Ace(arc) => {
                let arc = arc.clone();
                tokio::task::spawn_blocking(move || {
                    let mut p = arc.lock().unwrap();
                    p.generate(&req)
                })
                .await
                .map_err(|e| format!("join: {e}"))
                .and_then(|r| r)
            }
            LoadedEngine::Yue2(arc) => {
                let arc = arc.clone();
                tokio::task::spawn_blocking(move || {
                    let mut p = arc.lock().unwrap();
                    p.generate(&req)
                })
                .await
                .map_err(|e| format!("join: {e}"))
                .and_then(|r| r)
            }
            _ => Err("wrong engine type".to_string()),
        };

        drop(guard);
        drop(permit);

        let mut map = st_bg.jobs.lock().unwrap();
        if let Some(j) = map.get_mut(&jid_bg) {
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

    Ok((StatusCode::ACCEPTED, Json(rec)))
}

fn legacy_err(status: StatusCode, detail: String) -> (StatusCode, Json<Value>) {
    (status, Json(json!({ "detail": detail })))
}

/// GET /v1/jobs/{id}. Sound-effect jobs answer in the retired `audio-sfx` shape; music jobs keep the braid shape.
pub async fn get_job(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let map = st.jobs.lock().unwrap();
    match map.get(&id) {
        Some(j) if j.legacy_sfx => Ok(Json(j.legacy_view())),
        Some(j) => Ok(Json(serde_json::to_value(j).unwrap_or(Value::Null))),
        None => Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" })))),
    }
}

/// DELETE /v1/jobs/{id}. Legacy (sound-effect) jobs: only queued jobs cancel, anything else is 409 with `detail`.
pub async fn delete_job(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut map = st.jobs.lock().unwrap();
    let Some(j) = map.get_mut(&id) else {
        return Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" }))));
    };
    if j.legacy_sfx {
        if j.status == "queued" {
            j.status = "cancelled".to_string();
            j.completed_at = Some(unix_now());
        }
        if j.status != "cancelled" {
            return Err(legacy_err(StatusCode::CONFLICT, format!("job is {}; only queued jobs can be canceled", j.status)));
        }
        return Ok(Json(json!({ "id": id, "status": "cancelled" })));
    }
    if j.status == "running" {
        return Err((StatusCode::CONFLICT, Json(json!({ "error": "job already running" }))));
    }
    if j.status == "queued" {
        j.status = "cancelled".to_string();
        j.completed_at = Some(unix_now());
    }
    Ok(Json(json!({ "id": id, "status": j.status })))
}

pub async fn get_job_audio(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    let map = st.jobs.lock().unwrap();
    let Some(j) = map.get(&id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" }))).into_response();
    };
    match &j.wav {
        Some(wav) => (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], wav.clone()).into_response(),
        None if j.legacy_sfx => legacy_err(StatusCode::CONFLICT, format!("job is {}; audio is not available", j.status)).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": "audio not ready" }))).into_response(),
    }
}
