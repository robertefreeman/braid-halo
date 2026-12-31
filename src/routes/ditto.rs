use crate::config::ModelId;
use crate::engines::ditto::audio;
#[cfg(feature = "ditto-mp4")]
use crate::engines::ditto::mp4::{Mp4Audio, Mp4Options, Mp4Writer};
use crate::engines::ditto::pipeline::{
    DittoEngine, FrameRendererState, MotionStreamer, PortraitSession, RenderOptions,
};
use crate::manager::LoadedEngine;
use crate::scheduler::Priority;
use crate::state::AppState;
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequest, Multipart, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum JobOutput {
    Mjpeg,
    Mp4,
}

impl JobOutput {
    fn parse(value: Option<&str>) -> Result<Self, &'static str> {
        match value {
            None | Some("mjpeg") => Ok(Self::Mjpeg),
            Some("mp4") => Ok(Self::Mp4),
            _ => Err("output must be mjpeg or mp4"),
        }
    }
}

/// Sentinel error a frame callback returns to abort a cancelled render.
const CANCELLED: &str = "cancelled";

fn mark_cancelled(rec: &Arc<Mutex<DittoJobRecord>>) {
    let mut j = rec.lock().unwrap_or_else(|e| e.into_inner());
    j.status = "cancelled".into();
    j.error = Some(CANCELLED.into());
    j.finished = true;
    j.notify.notify_waiters();
}

#[cfg(feature = "ditto-mp4")]
const ENCODER_GONE: &str = "mp4 encoder thread closed";

#[cfg(feature = "ditto-mp4")]
enum Mp4EncodeMsg {
    Frame(Vec<u8>),
    Finish,
    Cancel,
}

#[cfg(feature = "ditto-mp4")]
const MAX_MP4_JOBS: usize = 8;
/// Longest audio accepted for an MP4 job (3 minutes).
#[cfg(feature = "ditto-mp4")]
const MAX_MP4_AUDIO_SECONDS: usize = 180;

pub struct DittoJobRecord {
    output: JobOutput,
    /// Set by `DELETE /v1/avatar/jobs/:id`; checked before the GPU slot is used and on every frame.
    cancel: Arc<AtomicBool>,
    #[cfg(feature = "ditto-mp4")]
    created: Instant,
    #[cfg(feature = "ditto-mp4")]
    mp4: Option<Bytes>,
    pub id: String,
    pub status: String, // queued | running | done | error
    pub frames_rendered: usize,
    pub total_frames: usize,
    pub elapsed_ms: f64,
    pub fps: f64,
    pub rtf: f64,
    pub audio_seconds: f64,
    pub error: Option<String>,
    pub frames: Vec<Bytes>,
    pub finished: bool,
    pub notify: Arc<Notify>,
}

#[derive(Default)]
pub struct DittoStore {
    pub sessions: Mutex<HashMap<String, Arc<PortraitSession>>>,
    pub jobs: Mutex<HashMap<String, Arc<Mutex<DittoJobRecord>>>>,
}

#[derive(Clone, Serialize)]
pub struct SessionSummary {
    session_id: String,
    width: usize,
    height: usize,
}

#[derive(Deserialize)]
pub struct RenderQuery {
    quality: Option<u8>,
    steps: Option<usize>,
    seed: Option<u64>,
    guidance: Option<f32>,
}

#[derive(Deserialize)]
pub(crate) struct JobQuery {
    output: Option<String>,
    qp: Option<u8>,
}

impl RenderQuery {
    fn apply(&self, opts: &mut RenderOptions) {
        if let Some(q) = self.quality {
            opts.quality = q.clamp(1, 100);
        }
        if let Some(s) = self.steps {
            opts.steps = s.clamp(1, 1000);
        }
        if let Some(seed) = self.seed {
            opts.seed = seed;
        }
        if let Some(g) = self.guidance {
            opts.guidance = g;
        }
    }
}

fn format_mjpeg_part(frame_idx: usize, jpeg: &[u8]) -> Bytes {
    let hdr = format!(
        "--frame\r\nContent-Type: image/jpeg\r\nX-Frame-Index: {frame_idx}\r\nContent-Length: {}\r\n\r\n",
        jpeg.len()
    );
    let mut out = Vec::with_capacity(hdr.len() + jpeg.len() + 2);
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(jpeg);
    out.extend_from_slice(b"\r\n");
    Bytes::from(out)
}

async fn extract_multipart_field(
    mut mp: Multipart,
    wanted: &[&str],
) -> Result<HashMap<String, Vec<u8>>, Response> {
    let mut out = HashMap::new();
    while let Some(field) = mp.next_field().await.map_err(|e| e.into_response())? {
        let name = field.name().unwrap_or("").to_string();
        if wanted.contains(&name.as_str()) {
            let data = field.bytes().await.map_err(|e| {
                (StatusCode::BAD_REQUEST, format!("multipart read failed: {e}")).into_response()
            })?;
            out.insert(name, data.to_vec());
        }
    }
    Ok(out)
}

async fn acquire_ditto(
    st: &AppState,
    prio: Priority,
) -> Result<
    (
        crate::manager::ModelGuard,
        crate::scheduler::SlotPermit,
        Arc<DittoEngine>,
    ),
    Response,
> {
    let permit = st
        .scheduler
        .acquire(prio)
        .await
        .map_err(|e| (StatusCode::TOO_MANY_REQUESTS, e).into_response())?;
    let guard = st
        .manager
        .acquire(ModelId::Ditto)
        .await
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e).into_response())?;
    let engine = match &guard.engine {
        LoadedEngine::Ditto(e) => e.clone(),
        _ => {
            return Err(
                (StatusCode::INTERNAL_SERVER_ERROR, "wrong engine type").into_response()
            );
        }
    };
    Ok((guard, permit, engine))
}

pub async fn create_session(
    State(st): State<AppState>,
    headers: axum::http::HeaderMap,
    request: axum::extract::Request,
) -> Response {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let image_bytes = if ct.starts_with("multipart/form-data") {
        let mp = match Multipart::from_request(request, &st).await {
            Ok(m) => m,
            Err(r) => return r.into_response(),
        };
        let mut fields = match extract_multipart_field(mp, &["image", "file"]).await {
            Ok(f) => f,
            Err(r) => return r,
        };
        match fields.remove("image").or_else(|| fields.remove("file")) {
            Some(b) => b,
            None => return (StatusCode::BAD_REQUEST, "missing image field").into_response(),
        }
    } else {
        match axum::body::to_bytes(request.into_body(), 64 * 1024 * 1024).await {
            Ok(b) => b.to_vec(),
            Err(e) => {
                return (StatusCode::BAD_REQUEST, format!("body read failed: {e}")).into_response()
            }
        }
    };

    let (_guard, _permit, engine) = match acquire_ditto(&st, Priority::High).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let sid = Uuid::new_v4().simple().to_string();
    let sid_clone = sid.clone();
    let res =
        tokio::task::spawn_blocking(move || engine.prepare_session(sid_clone, &image_bytes)).await;
    match res {
        Ok(Ok((session, prep_ms))) => {
            let (w, h) = (session.width, session.height);
            let max_sessions = st
                .manager
                .config
                .read()
                .await
                .model(ModelId::Ditto)
                .limits
                .max_sessions
                .unwrap_or(4);
            let mut map = st.ditto.sessions.lock().unwrap();
            if map.len() >= max_sessions {
                if let Some(evict_key) = map.keys().next().cloned() {
                    map.remove(&evict_key);
                }
            }
            map.insert(sid.clone(), Arc::new(session));
            Json(serde_json::json!({
                "session_id": sid,
                "width": w,
                "height": h,
                "prep_ms": prep_ms,
            }))
            .into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub async fn list_sessions(State(st): State<AppState>) -> Json<Vec<SessionSummary>> {
    let map = st.ditto.sessions.lock().unwrap();
    let list = map
        .values()
        .map(|s| SessionSummary {
            session_id: s.id.clone(),
            width: s.width,
            height: s.height,
        })
        .collect();
    Json(list)
}

pub async fn delete_session(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    let removed = st.ditto.sessions.lock().unwrap().remove(&id).is_some();
    if removed {
        Json(serde_json::json!({"deleted": true})).into_response()
    } else {
        (StatusCode::NOT_FOUND, "session not found").into_response()
    }
}

pub async fn render_session(
    State(st): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<RenderQuery>,
    headers: axum::http::HeaderMap,
    request: axum::extract::Request,
) -> Response {
    let session = match st.ditto.sessions.lock().unwrap().get(&id).cloned() {
        Some(s) => s,
        None => return (StatusCode::NOT_FOUND, "session not found").into_response(),
    };

    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let audio_bytes = if ct.starts_with("multipart/form-data") {
        let mp = match Multipart::from_request(request, &st).await {
            Ok(m) => m,
            Err(r) => return r.into_response(),
        };
        let mut fields = match extract_multipart_field(mp, &["audio", "file"]).await {
            Ok(f) => f,
            Err(r) => return r,
        };
        match fields.remove("audio").or_else(|| fields.remove("file")) {
            Some(b) => b,
            None => return (StatusCode::BAD_REQUEST, "missing audio field").into_response(),
        }
    } else {
        match axum::body::to_bytes(request.into_body(), 128 * 1024 * 1024).await {
            Ok(b) => b.to_vec(),
            Err(e) => {
                return (StatusCode::BAD_REQUEST, format!("body read failed: {e}")).into_response()
            }
        }
    };

    let (sr, samples) = match audio::decode_wav(&audio_bytes) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };
    let pcm16k = audio::resample_to_16k(&samples, sr);
    let default_steps = st
        .manager
        .config
        .read()
        .await
        .model(ModelId::Ditto)
        .limits
        .default_steps;

    let (guard, permit, engine) = match acquire_ditto(&st, Priority::Normal).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let mut opts = RenderOptions::from_config(&engine.cfg);
    if let Some(s) = default_steps {
        opts.steps = s.clamp(1, 1000);
    }
    query.apply(&mut opts);

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let _permit = permit;
        let res = engine.run_overlapped_pipeline_with_tap(
            &session,
            &pcm16k,
            &opts,
            true,
            None::<Arc<dyn Fn(usize, &[u8]) -> Result<(), String> + Send + Sync>>,
            |fidx, jpeg| {
                let part = format_mjpeg_part(fidx, &jpeg);
                tx.blocking_send(Ok(part))
                    .map_err(|_| "client disconnected".to_string())
            },
        );
        if let Err(e) = res {
            let _ = tx.blocking_send(Err(std::io::Error::other(e)));
        }
    });

    let stream = ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(stream))
        .unwrap()
}

pub(crate) async fn create_job(
    State(st): State<AppState>,
    Query(query): Query<RenderQuery>,
    Query(job): Query<JobQuery>,
    mp: Multipart,
) -> Response {
    let mut fields = match extract_multipart_field(
        mp,
        &["image", "session_id", "audio", "output"],
    )
    .await
    {
        Ok(f) => f,
        Err(r) => return r,
    };

    let audio_bytes = match fields.remove("audio") {
        Some(b) => b,
        None => return (StatusCode::BAD_REQUEST, "missing audio field").into_response(),
    };
    let field_output = match fields.get("output").map(|v| std::str::from_utf8(v)).transpose() {
        Ok(format) => format,
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid output field").into_response(),
    };
    if matches!((job.output.as_deref(), field_output), (Some(a), Some(b)) if a != b) {
        return (StatusCode::BAD_REQUEST, "conflicting output values").into_response();
    }
    let output = match JobOutput::parse(job.output.as_deref().or(field_output)) {
        Ok(format) => format,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };
    if job.qp.is_some_and(|q| output != JobOutput::Mp4 || q > 51) {
        return (StatusCode::BAD_REQUEST, "qp (0–51) applies only to MP4").into_response();
    }
    #[cfg(not(feature = "ditto-mp4"))]
    if output == JobOutput::Mp4 {
        return (StatusCode::NOT_IMPLEMENTED, "this build does not enable ditto-mp4").into_response();
    }
    let session_id = fields
        .remove("session_id")
        .and_then(|b| String::from_utf8(b).ok());
    let image_bytes = fields.remove("image");
    if session_id.is_none() && image_bytes.is_none() {
        return (StatusCode::BAD_REQUEST, "provide either session_id or image").into_response();
    }
    let existing_session = if let Some(ref sid) = session_id {
        match st.ditto.sessions.lock().unwrap().get(sid).cloned() {
            Some(s) => Some(s),
            None => return (StatusCode::NOT_FOUND, "session_id not found").into_response(),
        }
    } else {
        None
    };

    let audio = match tokio::task::spawn_blocking(move || {
        let wav = audio::parse_wav(&audio_bytes)?;
        #[cfg(feature = "ditto-mp4")]
        let source = if output == JobOutput::Mp4 {
            if !(1..=2).contains(&wav.channels) || rusty_aac::sf_index_for_rate(wav.sample_rate).is_none() {
                return Err("MP4 requires a mono or stereo WAV at a standard AAC sample rate".into());
            }
            if wav.frame_count() > MAX_MP4_AUDIO_SECONDS * wav.sample_rate as usize {
                return Err(format!("MP4 jobs support at most {MAX_MP4_AUDIO_SECONDS} seconds of audio"));
            }
            Some(Mp4Audio {
                sample_rate: wav.sample_rate,
                channels: wav.channels,
                interleaved: wav.interleaved(),
            })
        } else {
            None
        };
        let mono = wav.mono();
        if mono.is_empty() {
            return Err("WAV contains no audio samples".to_string());
        }
        let pcm16k = audio::resample_to_16k(&mono, wav.sample_rate);
        #[cfg(feature = "ditto-mp4")]
        return Ok((pcm16k, source));
        #[cfg(not(feature = "ditto-mp4"))]
        Ok(pcm16k)
    }).await {
        Ok(Ok(audio)) => audio,
        Ok(Err(e)) => return (StatusCode::BAD_REQUEST, e).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    #[cfg(feature = "ditto-mp4")]
    let (pcm16k, source_audio) = audio;
    #[cfg(not(feature = "ditto-mp4"))]
    let pcm16k = audio;
    let audio_seconds = pcm16k.len() as f64 / 16000.0;
    let total_frames = (pcm16k.len() + 639) / 640;

    let ticket = match st.scheduler.enqueue(Priority::Normal) {
        Ok(t) => t,
        Err(e) => return (StatusCode::TOO_MANY_REQUESTS, e).into_response(),
    };

    let jid = Uuid::new_v4().simple().to_string();
    let rec = Arc::new(Mutex::new(DittoJobRecord {
        output,
        cancel: Arc::new(AtomicBool::new(false)),
        #[cfg(feature = "ditto-mp4")]
        created: Instant::now(),
        #[cfg(feature = "ditto-mp4")]
        mp4: None,
        id: jid.clone(),
        status: "queued".into(),
        frames_rendered: 0,
        total_frames,
        elapsed_ms: 0.0,
        fps: 0.0,
        rtf: 0.0,
        audio_seconds,
        error: None,
        frames: Vec::new(),
        finished: false,
        notify: Arc::new(Notify::new()),
    }));
    {
        let mut jobs = st.ditto.jobs.lock().unwrap();
        #[cfg(feature = "ditto-mp4")]
        if output == JobOutput::Mp4 {
            let mut count = 0;
            let mut oldest_finished = None;
            for (id, record) in jobs.iter() {
                let record = record.lock().unwrap();
                if record.output == JobOutput::Mp4 {
                    count += 1;
                    if record.finished && oldest_finished.as_ref().is_none_or(|(_, t)| record.created < *t) {
                        oldest_finished = Some((id.clone(), record.created));
                    }
                }
            }
            if count >= MAX_MP4_JOBS {
                if let Some((id, _)) = oldest_finished {
                    jobs.remove(&id);
                } else {
                    return (StatusCode::TOO_MANY_REQUESTS, "too many MP4 jobs").into_response();
                }
            }
        }
        jobs.insert(jid.clone(), rec.clone());
    }

    let st_bg = st.clone();
    let cancel = rec.lock().unwrap().cancel.clone();
    tokio::spawn(async move {
        let permit = match ticket.wait().await {
            Ok(p) => p,
            Err(e) => {
                let mut j = rec.lock().unwrap();
                j.status = "error".into();
                j.error = Some(e);
                j.finished = true;
                j.notify.notify_waiters();
                return;
            }
        };
        // Cancelled while queued: give the slot straight back without loading the model.
        if cancel.load(Ordering::SeqCst) {
            drop(permit);
            mark_cancelled(&rec);
            return;
        }
        let guard = match st_bg.manager.acquire(ModelId::Ditto).await {
            Ok(g) => g,
            Err(e) => {
                drop(permit);
                let mut j = rec.lock().unwrap();
                j.status = "error".into();
                j.error = Some(e);
                j.finished = true;
                j.notify.notify_waiters();
                return;
            }
        };
        let engine = match &guard.engine {
            LoadedEngine::Ditto(e) => e.clone(),
            _ => {
                drop(guard);
                drop(permit);
                let mut j = rec.lock().unwrap();
                j.status = "error".into();
                j.error = Some("wrong engine type".into());
                j.finished = true;
                j.notify.notify_waiters();
                return;
            }
        };
        let default_steps = st_bg
            .manager
            .config
            .read()
            .await
            .model(ModelId::Ditto)
            .limits
            .default_steps;
        let mut opts = RenderOptions::from_config(&engine.cfg);
        if let Some(s) = default_steps {
            opts.steps = s.clamp(1, 1000);
        }
        query.apply(&mut opts);

        let worker_rec = rec.clone();
        let worker_cancel = cancel.clone();
        let worker = tokio::task::spawn_blocking(move || {
            let rec = worker_rec;
            let cancel = worker_cancel;
            let _guard = guard;
            let _permit = permit;
            let started = Instant::now();
            {
                let mut j = rec.lock().unwrap();
                j.status = "running".into();
            }
            let session = match existing_session {
                Some(s) => s,
                None => match engine.prepare_session("job".into(), image_bytes.as_ref().unwrap()) {
                    Ok((s, _)) => Arc::new(s),
                    Err(e) => {
                        let mut j = rec.lock().unwrap();
                        j.status = "error".into();
                        j.error = Some(e);
                        j.finished = true;
                        j.notify.notify_waiters();
                        return;
                    }
                },
            };

            let notify = rec.lock().unwrap().notify.clone();
            let rres = (|| -> Result<Option<Bytes>, String> {
                #[cfg(feature = "ditto-mp4")]
                if let Some(audio) = source_audio {
                    let mut mp4_opts = Mp4Options::new(session.width, session.height);
                    if let Some(qp) = job.qp {
                        mp4_opts.qp = qp;
                    }
                    let writer = Mp4Writer::new(mp4_opts, audio)?;
                    // Encode on a dedicated thread so H.264 encoding overlaps GPU
                    // rendering instead of stalling the frame-submitting thread.
                    // The bounded, ordered queue preserves presentation order and
                    // bounds backpressure to one queue depth of frames.
                    let (enc_tx, enc_rx) =
                        std::sync::mpsc::sync_channel::<Mp4EncodeMsg>(8);
                    let enc_rec = rec.clone();
                    let enc_handle = std::thread::spawn(move || -> Result<Option<Bytes>, String> {
                        let mut writer = writer;
                        while let Ok(msg) = enc_rx.recv() {
                            match msg {
                                Mp4EncodeMsg::Frame(rgb) => {
                                    writer.push_rgb24(&rgb)?;
                                    enc_rec
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .frames_rendered = writer.frames_pushed();
                                }
                                Mp4EncodeMsg::Finish => {
                                    return writer.finish().map(|bytes| Some(Bytes::from(bytes)));
                                }
                                Mp4EncodeMsg::Cancel => return Err(CANCELLED.into()),
                            }
                        }
                        // Channel closed without Finish: the pipeline aborted;
                        // drop the writer without producing an MP4.
                        Err("mp4 encoder channel closed".into())
                    });
                    let enc_tx_finish = enc_tx.clone();
                    // the closure takes its own handle: `cancel` is read again after the job ends
                    let cancel = cancel.clone();
                    let pipe_res = engine.run_overlapped_pipeline_with_tap(
                        &session,
                        &pcm16k,
                        &opts,
                        false,
                        None::<Arc<dyn Fn(usize, &[u8]) -> Result<(), String> + Send + Sync>>,
                        move |_, rgb| {
                            if cancel.load(Ordering::Relaxed) {
                                let _ = enc_tx.send(Mp4EncodeMsg::Cancel);
                                return Err(CANCELLED.into());
                            }
                            enc_tx
                                .send(Mp4EncodeMsg::Frame(rgb))
                                .map_err(|_| ENCODER_GONE.to_string())
                        },
                    );
                    return match pipe_res {
                        Ok(_) => {
                            let _ = enc_tx_finish.send(Mp4EncodeMsg::Finish);
                            match enc_handle.join() {
                                Ok(res) => res,
                                Err(_) => Err("mp4 encoder thread panicked".into()),
                            }
                        }
                        Err(e) => {
                            let _ = enc_tx_finish.send(Mp4EncodeMsg::Cancel);
                            match enc_handle.join() {
                                // the send failed because the encoder died first: report why it died
                                Ok(Err(cause)) if e == ENCODER_GONE => Err(cause),
                                _ => Err(e),
                            }
                        }
                    };
                }
                engine.run_overlapped_pipeline_with_tap(
                &session,
                &pcm16k,
                &opts,
                true,
                None::<Arc<dyn Fn(usize, &[u8]) -> Result<(), String> + Send + Sync>>,
                |fidx, jpeg| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(CANCELLED.into());
                    }
                    let part = format_mjpeg_part(fidx, &jpeg);
                    let mut j = rec.lock().unwrap();
                    j.frames.push(part);
                    j.frames_rendered = j.frames.len();
                    notify.notify_waiters();
                    Ok(())
                },
            )?;
                Ok(None)
            })();

            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut j = rec.lock().unwrap();
            j.elapsed_ms = elapsed_ms;
            j.fps = if elapsed_ms > 0.0 {
                (j.frames_rendered as f64) / (elapsed_ms / 1000.0)
            } else {
                0.0
            };
            j.rtf = if audio_seconds > 0.0 {
                (elapsed_ms / 1000.0) / audio_seconds
            } else {
                0.0
            };
            match rres {
                Ok(_artifact) => {
                    #[cfg(feature = "ditto-mp4")]
                    { j.mp4 = _artifact; }
                    j.status = "done".into();
                }
                Err(_) if cancel.load(Ordering::SeqCst) => {
                    // The motion thread's "channel closed" error can mask the sentinel, so trust the flag.
                    j.status = "cancelled".into();
                    j.error = Some(CANCELLED.into());
                }
                Err(e) => {
                    j.status = "error".into();
                    j.error = Some(e);
                }
            }
            j.finished = true;
            j.notify.notify_waiters();
        });
        if let Err(e) = worker.await {
            let mut j = rec.lock().unwrap_or_else(|e| e.into_inner());
            j.status = "error".into();
            j.error = Some(format!("avatar worker failed: {e}"));
            j.finished = true;
            j.notify.notify_waiters();
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "job_id": jid,
            "output": output,
            "status": "queued",
            "total_frames": total_frames,
        })),
    )
        .into_response()
}

pub async fn get_job(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    let rec = match st.ditto.jobs.lock().unwrap().get(&id).cloned() {
        Some(r) => r,
        None => return (StatusCode::NOT_FOUND, "job not found").into_response(),
    };
    let j = rec.lock().unwrap();
    Json(serde_json::json!({
        "job_id": j.id,
        "output": j.output,
        "status": j.status,
        "frames_rendered": j.frames_rendered,
        "total_frames": j.total_frames,
        "audio_seconds": j.audio_seconds,
        "elapsed_ms": j.elapsed_ms,
        "fps": j.fps,
        "rtf": j.rtf,
        "error": j.error,
    }))
    .into_response()
}

/// `DELETE /v1/avatar/jobs/:id`: cancel a queued or running job. Idempotent; a finished job is left as is.
/// A queued job releases its GPU slot before the model loads; a running one stops at the next frame.
pub async fn cancel_job(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    let rec = match st.ditto.jobs.lock().unwrap().get(&id).cloned() {
        Some(r) => r,
        None => return (StatusCode::NOT_FOUND, "job not found").into_response(),
    };
    let j = rec.lock().unwrap();
    if !j.finished {
        j.cancel.store(true, Ordering::SeqCst);
    }
    Json(serde_json::json!({
        "job_id": j.id,
        "status": j.status,
        "cancel_requested": j.cancel.load(Ordering::SeqCst),
        "finished": j.finished,
    }))
    .into_response()
}

pub async fn get_job_mp4(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    #[cfg(not(feature = "ditto-mp4"))]
    {
        let _ = (st, id);
        (StatusCode::NOT_IMPLEMENTED, "this build does not enable ditto-mp4").into_response()
    }
    #[cfg(feature = "ditto-mp4")]
    {
        let rec = match st.ditto.jobs.lock().unwrap().get(&id).cloned() {
            Some(r) => r,
            None => return (StatusCode::NOT_FOUND, "job not found").into_response(),
        };
        let j = rec.lock().unwrap();
        if j.output != JobOutput::Mp4 {
            return (StatusCode::NOT_FOUND, "job has no MP4 output").into_response();
        }
        match &j.mp4 {
            Some(mp4) => (
                [(header::CONTENT_TYPE, "video/mp4"), (header::CACHE_CONTROL, "private, no-store"),
                 (header::CONTENT_DISPOSITION, "attachment; filename=avatar.mp4")],
                mp4.clone(),
            ).into_response(),
            None if j.finished => (StatusCode::CONFLICT, "MP4 job failed; see job status").into_response(),
            None => (StatusCode::CONFLICT, "MP4 job is not ready").into_response(),
        }
    }
}

pub async fn stream_job(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    let rec = match st.ditto.jobs.lock().unwrap().get(&id).cloned() {
        Some(r) => r,
        None => return (StatusCode::NOT_FOUND, "job not found").into_response(),
    };

    if rec.lock().unwrap().output != JobOutput::Mjpeg {
        return (StatusCode::NOT_FOUND, "job has no MJPEG stream").into_response();
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        let notify = rec.lock().unwrap().notify.clone();
        let mut cursor = 0usize;
        loop {
            let notified = notify.notified();
            let (batch, finished, err) = {
                let j = rec.lock().unwrap();
                let slice = if cursor < j.frames.len() {
                    j.frames[cursor..].to_vec()
                } else {
                    Vec::new()
                };
                (slice, j.finished, j.error.clone())
            };
            for part in batch {
                cursor += 1;
                if tx.send(Ok(part)).await.is_err() {
                    return;
                }
            }
            if finished {
                if let Some(e) = err {
                    let _ = tx.send(Err(std::io::Error::other(e))).await;
                }
                break;
            }
            notified.await;
        }
    });

    let stream = ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[derive(Deserialize)]
struct WsControlMsg {
    #[serde(rename = "type")]
    kind: String,
    sample_rate: Option<u32>,
    steps: Option<usize>,
    guidance: Option<f32>,
    seed: Option<u64>,
    quality: Option<u8>,
}

enum WsWorkerCmd {
    Config(WsControlMsg),
    Audio(Vec<u8>),
    Flush,
}

pub async fn ws_stream(
    State(st): State<AppState>,
    Path(id): Path<String>,
    ws: WebSocketUpgrade,
) -> Response {
    let session = match st.ditto.sessions.lock().unwrap().get(&id).cloned() {
        Some(s) => s,
        None => return (StatusCode::NOT_FOUND, "session not found").into_response(),
    };
    let (guard, permit, engine) = match acquire_ditto(&st, Priority::High).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    ws.on_upgrade(move |socket| handle_ws_socket(socket, guard, permit, engine, session))
}

async fn handle_ws_socket(
    mut socket: WebSocket,
    guard: crate::manager::ModelGuard,
    permit: crate::scheduler::SlotPermit,
    engine: Arc<DittoEngine>,
    session: Arc<PortraitSession>,
) {
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WsWorkerCmd>(32);
    let (out_tx, mut out_rx) = mpsc::channel::<Message>(32);
    let done_flag = Arc::new(AtomicBool::new(false));
    let frames_sent = Arc::new(AtomicUsize::new(0));
    let frames_sent_w = frames_sent.clone();
    let done_w = done_flag.clone();

    let worker = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let _permit = permit;
        let started = Instant::now();
        let mut opts = RenderOptions::from_config(&engine.cfg);
        let mut sr = 16_000u32;
        let mut streamer: Option<MotionStreamer> = None;
        let mut ren = FrameRendererState::new();

        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WsWorkerCmd::Config(c) => {
                    if let Some(rate) = c.sample_rate {
                        sr = rate;
                    }
                    if let Some(steps) = c.steps {
                        opts.steps = steps.clamp(1, 1000);
                    }
                    if let Some(g) = c.guidance {
                        opts.guidance = g;
                    }
                    if let Some(seed) = c.seed {
                        opts.seed = seed;
                    }
                    if let Some(q) = c.quality {
                        opts.quality = q.clamp(1, 100);
                    }
                }
                WsWorkerCmd::Audio(bytes) => {
                    let s = streamer.get_or_insert_with(|| {
                        MotionStreamer::new(engine.cfg.clone(), engine.cond.clone(), opts)
                    });
                    let raw = audio::pcm16le_to_f32(&bytes);
                    let pcm = audio::resample_to_16k(&raw, sr);
                    let poses = {
                        let mut m = engine.motion.lock().unwrap();
                        match s.push_audio(&mut m, &pcm, false) {
                            Ok(p) => p,
                            Err(e) => {
                                let _ = out_tx.blocking_send(Message::Text(
                                    serde_json::json!({"type":"error","message":e}).to_string(),
                                ));
                                break;
                            }
                        }
                    };
                    if !poses.is_empty() {
                        let res = ren.render_poses(
                            &engine,
                            &session,
                            &poses,
                            &opts,
                            0,
                            true,
                            |fidx, jpeg| {
                                let mut pkt = Vec::with_capacity(8 + jpeg.len());
                                pkt.extend_from_slice(&(fidx as u32).to_le_bytes());
                                pkt.extend_from_slice(&((fidx as u32) * 40).to_le_bytes());
                                pkt.extend_from_slice(&jpeg);
                                frames_sent_w.fetch_add(1, Ordering::Relaxed);
                                out_tx
                                    .blocking_send(Message::Binary(pkt))
                                    .map_err(|_| "ws closed".to_string())
                            },
                        );
                        if let Err(e) = res {
                            let _ = out_tx.blocking_send(Message::Text(
                                serde_json::json!({"type":"error","message":e}).to_string(),
                            ));
                            break;
                        }
                    }
                }
                WsWorkerCmd::Flush => {
                    if let Some(ref mut s) = streamer {
                        let poses = {
                            let mut m = engine.motion.lock().unwrap();
                            s.push_audio(&mut m, &[], true).unwrap_or_default()
                        };
                        let total = s.total_frames_for_received();
                        if !poses.is_empty() {
                            let _ = ren.render_poses(
                                &engine,
                                &session,
                                &poses,
                                &opts,
                                total,
                                true,
                                |fidx, jpeg| {
                                    let mut pkt = Vec::with_capacity(8 + jpeg.len());
                                    pkt.extend_from_slice(&(fidx as u32).to_le_bytes());
                                    pkt.extend_from_slice(&((fidx as u32) * 40).to_le_bytes());
                                    pkt.extend_from_slice(&jpeg);
                                    frames_sent_w.fetch_add(1, Ordering::Relaxed);
                                    out_tx
                                        .blocking_send(Message::Binary(pkt))
                                        .map_err(|_| "ws closed".to_string())
                                },
                            );
                        }
                    }
                    let count = frames_sent_w.load(Ordering::Relaxed);
                    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                    let _ = out_tx.blocking_send(Message::Text(
                        serde_json::json!({
                            "type": "done",
                            "frames": count,
                            "elapsed_ms": elapsed,
                        })
                        .to_string(),
                    ));
                    done_w.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }
    });

    loop {
        tokio::select! {
            msg_out = out_rx.recv() => {
                match msg_out {
                    Some(m) => {
                        if socket.send(m).await.is_err() {
                            break;
                        }
                        if done_flag.load(Ordering::Relaxed) && out_rx.is_empty() {
                            let _ = socket.close().await;
                            break;
                        }
                    }
                    None => break,
                }
            }
            msg_in = socket.next() => {
                match msg_in {
                    Some(Ok(Message::Binary(data))) => {
                        if cmd_tx.send(WsWorkerCmd::Audio(data)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Text(txt))) => {
                        if let Ok(ctrl) = serde_json::from_str::<WsControlMsg>(&txt) {
                            if ctrl.kind == "flush" {
                                let _ = cmd_tx.send(WsWorkerCmd::Flush).await;
                            } else if ctrl.kind == "config" {
                                let _ = cmd_tx.send(WsWorkerCmd::Config(ctrl)).await;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        let _ = cmd_tx.send(WsWorkerCmd::Flush).await;
                    }
                    _ => {}
                }
            }
        }
    }

    drop(cmd_tx);
    let _ = worker.await;
}
