use crate::engines::sam31::session::{
    decode_rgb_u8, detect_oneshot_unlocked, detect_session_unlocked, segment_oneshot_unlocked,
    segment_session_unlocked, DetectParams, DetectResponse, SegmentParams, SegmentResponse,
    SessionInfoResponse, SessionMode, SharedRuntime,
};
use crate::manager::LoadedEngine;
use crate::state::AppState;
use axum::{
    body::Bytes,
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::{FromRequest, Multipart, Path as AxumPath, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::Response,
    Json,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
pub struct SamErrorBody {
    pub error: String,
}

pub type SamApiError = (StatusCode, Json<SamErrorBody>);

fn sam_err(status: StatusCode, msg: impl Into<String>) -> SamApiError {
    (status, Json(SamErrorBody { error: msg.into() }))
}

fn decode_b64_image(raw: &str) -> Result<Vec<u8>, String> {
    let trimmed = raw.trim();
    let b64 = match trimmed.find("base64,") {
        Some(idx) => &trimmed[idx + 7..],
        None => trimmed,
    };
    STANDARD.decode(b64).map_err(|e| format!("Invalid base64 image: {e}"))
}

async fn run_task<F, T>(f: F) -> Result<T, SamApiError>
where
    F: FnOnce() -> Result<T, String> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| sam_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Worker join: {e}")))?
        .map_err(|e| {
            if e.contains("not found") {
                sam_err(StatusCode::NOT_FOUND, e)
            } else {
                sam_err(StatusCode::BAD_REQUEST, e)
            }
        })
}

fn extract_sam(eng: &LoadedEngine) -> Result<SharedRuntime, SamApiError> {
    match eng {
        LoadedEngine::Sam31(rt) => Ok(rt.clone()),
        _ => Err(sam_err(StatusCode::INTERNAL_SERVER_ERROR, "SAM engine mismatch")),
    }
}

#[derive(Deserialize, Default)]
pub struct CreateSessionQuery {
    pub mode: Option<String>,
}

#[derive(Deserialize)]
struct CreateSessionJson {
    image_base64: String,
    #[serde(default)]
    mode: Option<String>,
}

pub async fn create_session(
    State(st): State<AppState>,
    Query(query): Query<CreateSessionQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<SessionInfoResponse>, SamApiError> {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (img_bytes, mode_str) = if ct.starts_with("multipart/form-data") {
        let mut mp = Multipart::from_request(request, &st)
            .await
            .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Invalid multipart: {e}")))?;
        let mut bytes_opt: Option<Vec<u8>> = None;
        let mut field_mode = query.mode.clone();
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Multipart read: {e}")))?
        {
            match field.name() {
                Some("image") | Some("file") => {
                    let b = field
                        .bytes()
                        .await
                        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Image read: {e}")))?;
                    bytes_opt = Some(b.to_vec());
                }
                Some("mode") => {
                    let txt = field
                        .text()
                        .await
                        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Mode read: {e}")))?;
                    if !txt.trim().is_empty() {
                        field_mode = Some(txt.trim().to_string());
                    }
                }
                _ => {}
            }
        }
        let img = bytes_opt.ok_or_else(|| sam_err(StatusCode::BAD_REQUEST, "Missing 'image' field"))?;
        (img, field_mode)
    } else if ct.starts_with("application/json") {
        let body = Bytes::from_request(request, &st)
            .await
            .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Body read: {e}")))?;
        let parsed: CreateSessionJson = serde_json::from_slice(&body)
            .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Invalid JSON: {e}")))?;
        let img = decode_b64_image(&parsed.image_base64).map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;
        (img, parsed.mode.or(query.mode))
    } else {
        let body = Bytes::from_request(request, &st)
            .await
            .map_err(|e| sam_err(StatusCode::BAD_REQUEST, format!("Body read: {e}")))?;
        (body.to_vec(), query.mode)
    };

    let mode = SessionMode::from_str_opt(mode_str.as_deref())
        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;

    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img_bytes))
        .await
        .map_err(|e| sam_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode join: {e}")))?
        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;

    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let resp = run_task(move || {
        let mut g = rt.blocking_lock();
        g.create_session(&rgb, w, h, mode)
    })
    .await?;
    Ok(Json(resp))
}

#[derive(Serialize)]
pub struct DeleteSessionResponse {
    pub deleted: bool,
    pub session_id: String,
}

pub async fn delete_session(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<DeleteSessionResponse>, SamApiError> {
    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let id_c = id.clone();
    let deleted = run_task(move || {
        let mut g = rt.blocking_lock();
        Ok(g.delete_session(&id_c))
    })
    .await?;
    if !deleted {
        return Err(sam_err(StatusCode::NOT_FOUND, format!("Session '{id}' not found")));
    }
    Ok(Json(DeleteSessionResponse {
        deleted: true,
        session_id: id,
    }))
}

pub async fn segment_session(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(params): Json<SegmentParams>,
) -> Result<Json<SegmentResponse>, SamApiError> {
    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let resp = run_task(move || segment_session_unlocked(&rt, &id, &params)).await?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
pub struct OneshotSegmentReq {
    pub image_base64: String,
    #[serde(flatten)]
    pub params: SegmentParams,
}

pub async fn segment_oneshot(
    State(st): State<AppState>,
    Json(req): Json<OneshotSegmentReq>,
) -> Result<Json<SegmentResponse>, SamApiError> {
    let img = decode_b64_image(&req.image_base64).map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;
    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img))
        .await
        .map_err(|e| sam_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode join: {e}")))?
        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;
    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let params = req.params;
    let resp = run_task(move || segment_oneshot_unlocked(&rt, &rgb, w, h, &params)).await?;
    Ok(Json(resp))
}

pub async fn detect_session(
    State(st): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(params): Json<DetectParams>,
) -> Result<Json<DetectResponse>, SamApiError> {
    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let resp = run_task(move || detect_session_unlocked(&rt, &id, &params)).await?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
pub struct OneshotDetectReq {
    pub image_base64: String,
    #[serde(flatten)]
    pub params: DetectParams,
}

pub async fn detect_oneshot(
    State(st): State<AppState>,
    Json(req): Json<OneshotDetectReq>,
) -> Result<Json<DetectResponse>, SamApiError> {
    let img = decode_b64_image(&req.image_base64).map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;
    let (rgb, w, h) = tokio::task::spawn_blocking(move || decode_rgb_u8(&img))
        .await
        .map_err(|e| sam_err(StatusCode::INTERNAL_SERVER_ERROR, format!("Decode join: {e}")))?
        .map_err(|e| sam_err(StatusCode::BAD_REQUEST, e))?;
    let (guard, _permit) = st.acquire_sam31().await.map_err(|(s, e)| sam_err(s, e))?;
    let rt = extract_sam(&guard.engine)?;
    let params = req.params;
    let resp = run_task(move || detect_oneshot_unlocked(&rt, &rgb, w, h, &params)).await?;
    Ok(Json(resp))
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WsReq {
    Encode {
        #[serde(default)]
        id: Option<String>,
        image_base64: String,
        #[serde(default)]
        mode: Option<String>,
    },
    Segment {
        #[serde(default)]
        id: Option<String>,
        session_id: String,
        #[serde(flatten)]
        params: SegmentParams,
    },
    Detect {
        #[serde(default)]
        id: Option<String>,
        session_id: String,
        #[serde(flatten)]
        params: DetectParams,
    },
    Close {
        #[serde(default)]
        id: Option<String>,
        session_id: String,
    },
}

pub async fn ws_handler(ws: WebSocketUpgrade, State(st): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, st))
}

async fn handle_ws(socket: WebSocket, st: AppState) {
    let (mut tx, mut rx) = socket.split();
    while let Some(Ok(msg)) = rx.next().await {
        let Message::Text(text) = msg else { continue };
        let parsed: Result<WsReq, _> = serde_json::from_str(&text);
        let reply = match parsed {
            Err(e) => serde_json::json!({ "ok": false, "error": format!("Invalid WS JSON: {e}") }),
            Ok(WsReq::Encode { id, image_base64, mode }) => {
                match (decode_b64_image(&image_base64), SessionMode::from_str_opt(mode.as_deref())) {
                    (Ok(img), Ok(m)) => {
                        match tokio::task::spawn_blocking(move || decode_rgb_u8(&img)).await {
                            Ok(Ok((rgb, w, h))) => match st.acquire_sam31().await {
                                Ok((guard, _permit)) => match extract_sam(&guard.engine) {
                                    Ok(rt) => match run_task(move || {
                                        let mut g = rt.blocking_lock();
                                        g.create_session(&rgb, w, h, m)
                                    })
                                    .await
                                    {
                                        Ok(res) => serde_json::json!({ "id": id, "ok": true, "op": "encode", "data": res }),
                                        Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                                    },
                                    Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                                },
                                Err((_, e)) => serde_json::json!({ "id": id, "ok": false, "error": e }),
                            },
                            _ => serde_json::json!({ "id": id, "ok": false, "error": "Image decode failed" }),
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => serde_json::json!({ "id": id, "ok": false, "error": e }),
                }
            }
            Ok(WsReq::Segment { id, session_id, params }) => match st.acquire_sam31().await {
                Ok((guard, _permit)) => match extract_sam(&guard.engine) {
                    Ok(rt) => match run_task(move || segment_session_unlocked(&rt, &session_id, &params)).await {
                        Ok(res) => serde_json::json!({ "id": id, "ok": true, "op": "segment", "data": res }),
                        Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                    },
                    Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                },
                Err((_, e)) => serde_json::json!({ "id": id, "ok": false, "error": e }),
            },
            Ok(WsReq::Detect { id, session_id, params }) => match st.acquire_sam31().await {
                Ok((guard, _permit)) => match extract_sam(&guard.engine) {
                    Ok(rt) => match run_task(move || detect_session_unlocked(&rt, &session_id, &params)).await {
                        Ok(res) => serde_json::json!({ "id": id, "ok": true, "op": "detect", "data": res }),
                        Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                    },
                    Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                },
                Err((_, e)) => serde_json::json!({ "id": id, "ok": false, "error": e }),
            },
            Ok(WsReq::Close { id, session_id }) => match st.acquire_sam31().await {
                Ok((guard, _permit)) => match extract_sam(&guard.engine) {
                    Ok(rt) => {
                        let sid = session_id.clone();
                        let deleted = run_task(move || Ok(rt.blocking_lock().delete_session(&sid)))
                            .await
                            .unwrap_or(false);
                        serde_json::json!({ "id": id, "ok": true, "op": "close", "deleted": deleted })
                    }
                    Err((_, Json(e))) => serde_json::json!({ "id": id, "ok": false, "error": e.error }),
                },
                Err((_, e)) => serde_json::json!({ "id": id, "ok": false, "error": e }),
            },
        };
        if tx.send(Message::Text(reply.to_string())).await.is_err() {
            break;
        }
    }
}
