//! OpenAI-compatible HTTP routes for NVIDIA Dory 2.0 4B (`POST /v1/chat/completions`, `POST /v1/completions`).

use crate::config::ModelId;
use crate::engines::dory2::pipeline::Dory2Request;
use crate::engines::dory2::sampler::SamplingParams;
use crate::engines::dory2::template::{
    ParsedToolCall,
    parse_assistant_output, render_chat_prompt, ChatMessage, TemplateOptions, ThinkStreamSplitter, ToolCallStreamFilter,
};
use crate::manager::LoadedEngine;
use crate::scheduler::Priority;
use crate::state::{unix_now, AppState};
use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

/// The request's `model` picks the weights: only the abliterated names select them,
/// every other value (including none) stays on the standard `dory2`.
fn requested_model(name: Option<&str>) -> ModelId {
    match name.and_then(ModelId::from_str_loose) {
        Some(ModelId::Dory2Abliterated) => ModelId::Dory2Abliterated,
        _ => ModelId::Dory2,
    }
}

#[derive(Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Deserialize)]
pub struct ChatCompletionBody {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    // Dory 2.0 elastic loop & reasoning controls
    #[serde(default)]
    pub loops: Option<i32>,
    #[serde(default)]
    pub n_recurrent_loops: Option<i32>,
    #[serde(default)]
    pub num_loops: Option<i32>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub truncate_history_thinking: Option<bool>,
    #[serde(default)]
    pub speculative: Option<bool>,
}

#[derive(Deserialize)]
pub struct CompletionBody {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: Value,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub loops: Option<i32>,
    #[serde(default)]
    pub n_recurrent_loops: Option<i32>,
    #[serde(default)]
    pub num_loops: Option<i32>,
    #[serde(default)]
    pub speculative: Option<bool>,
}

fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "error": { "message": msg.into(), "type": "invalid_request_error" } })),
    )
        .into_response()
}

fn tool_call_delta(index: usize, call: &ParsedToolCall) -> Value {
    json!({ "tool_calls": [{
        "index": index,
        "id": call.id,
        "type": call.kind,
        "function": call.function,
    }] })
}

fn parse_stops(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn sse_bytes(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

pub async fn chat_completions(
    State(st): State<AppState>,
    Json(body): Json<ChatCompletionBody>,
) -> Response {
    if body.messages.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "messages must not be empty");
    }

    let cfg = st.manager.config.read().await.clone();
    let id = requested_model(body.model.as_deref());
    if !cfg.model(id).enabled {
        return err_resp(StatusCode::SERVICE_UNAVAILABLE, format!("model '{id}' is disabled"));
    }

    let permit = match st.scheduler.acquire(Priority::High).await {
        Ok(p) => p,
        Err(e) => return err_resp(StatusCode::TOO_MANY_REQUESTS, e),
    };
    let guard = match st.manager.acquire(id).await {
        Ok(g) => g,
        Err(e) => return err_resp(StatusCode::SERVICE_UNAVAILABLE, e),
    };

    let pipe_arc = match &guard.engine {
        LoadedEngine::Dory2(p) => p.clone(),
        _ => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "wrong engine type"),
    };

    let default_loops = {
        let p = pipe_arc.lock().unwrap();
        p.default_loops()
    };
    let loops = body
        .loops
        .or(body.n_recurrent_loops)
        .or(body.num_loops)
        .unwrap_or(default_loops)
        .clamp(1, 4);

    let enable_thinking = body.enable_thinking.unwrap_or(true);
    let medium_effort = body
        .reasoning_effort
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("medium") || s.eq_ignore_ascii_case("efficient"));
    let truncate_history_thinking = body.truncate_history_thinking.unwrap_or(true);

    let prompt_text = render_chat_prompt(
        &body.messages,
        body.tools.as_deref().unwrap_or(&[]),
        &TemplateOptions {
            enable_thinking,
            medium_effort,
            truncate_history_thinking,
        },
    );

    let max_tokens = body
        .max_completion_tokens
        .or(body.max_tokens)
        .unwrap_or(2048)
        .max(1);
    let sampling = SamplingParams {
        temperature: body.temperature.unwrap_or(0.7),
        top_p: body.top_p.unwrap_or(0.95),
        top_k: body.top_k.unwrap_or(40),
        repetition_penalty: body.repetition_penalty.unwrap_or(1.0),
        presence_penalty: body.presence_penalty.unwrap_or(0.0),
        frequency_penalty: body.frequency_penalty.unwrap_or(0.0),
        seed: body.seed.unwrap_or_else(|| rand::random::<u64>()),
    };

    let req = Dory2Request {
        prompt_text,
        max_tokens,
        loops,
        sampling,
        stop: parse_stops(body.stop.as_ref()),
        speculative: body.speculative,
    };

    let tools = body.tools.clone().unwrap_or_default();
    let model_name = body.model.unwrap_or_else(|| id.as_str().to_string());
    let chat_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_now() as u64;
    let stream = body.stream.unwrap_or(false);
    let include_usage = body.stream_options.as_ref().is_some_and(|o| o.include_usage);

    if !stream {
        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _guard = guard;
            let mut pipe = pipe_arc.lock().unwrap();
            pipe.generate_streaming(&req, |_| true)
        })
        .await;

        return match res {
            Ok(Ok((raw_text, m))) => {
                let (reasoning, content, tool_calls) =
                    parse_assistant_output(&raw_text, enable_thinking, &tools);
                let finish_reason = if !tool_calls.is_empty() {
                    "tool_calls".to_string()
                } else {
                    m.finish_reason
                };
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) },
                });
                if let Some(r) = reasoning {
                    msg.as_object_mut()
                        .unwrap()
                        .insert("reasoning_content".into(), json!(r));
                }
                if !tool_calls.is_empty() {
                    msg.as_object_mut()
                        .unwrap()
                        .insert("tool_calls".into(), json!(tool_calls));
                }

                Json(json!({
                    "id": chat_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": m.prompt_tokens,
                        "completion_tokens": m.completion_tokens,
                        "total_tokens": m.prompt_tokens + m.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": m.cached_tokens,
                        },
                    },
                    "x_braid": {
                        "loops": m.loops,
                        "cached_tokens": m.cached_tokens,
                        "spec_drafted": m.spec_drafted,
                        "spec_accepted": m.spec_accepted,
                        "prefill_ms": (m.prefill_ms * 100.0).round() / 100.0,
                        "decode_ms": (m.decode_ms * 100.0).round() / 100.0,
                    }
                }))
                .into_response()
            }
            Ok(Err(e)) => err_resp(StatusCode::BAD_REQUEST, e),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")),
        };
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _guard = guard;

        let role_chunk = json!({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }]
        });
        if tx.blocking_send(Ok(sse_bytes(&role_chunk))).is_err() {
            return;
        }

        let mut splitter = ThinkStreamSplitter::new(enable_thinking);
        let mut tool_filter = ToolCallStreamFilter::new(tools);
        let mut call_count = 0usize;
        // One chunk per delta: content text, or a whole tool call once it has been parsed.
        let delta_chunk = |delta: Value| {
            sse_bytes(&json!({
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": null }]
            }))
        };
        let mut pipe = pipe_arc.lock().unwrap();
        let gen_res = pipe.generate_streaming(&req, |delta| {
            let (r_delta, c_delta) = splitter.push(delta);
            if !r_delta.is_empty() {
                let ev = json!({
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{ "index": 0, "delta": { "reasoning_content": r_delta }, "finish_reason": null }]
                });
                if tx.blocking_send(Ok(sse_bytes(&ev))).is_err() {
                    return false;
                }
            }
            let (text, calls) = tool_filter.push(&c_delta);
            if !text.is_empty()
                && tx
                    .blocking_send(Ok(delta_chunk(json!({ "content": text }))))
                    .is_err()
            {
                return false;
            }
            for call in calls {
                let delta = tool_call_delta(call_count, &call);
                call_count += 1;
                if tx.blocking_send(Ok(delta_chunk(delta))).is_err() {
                    return false;
                }
            }
            true
        });

        match gen_res {
            Ok((_raw, m)) => {
                let (r_rem, c_rem) = splitter.flush();
                if !r_rem.is_empty() {
                    let ev = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "index": 0, "delta": { "reasoning_content": r_rem }, "finish_reason": null }]
                    });
                    let _ = tx.blocking_send(Ok(sse_bytes(&ev)));
                }
                let (mut text, calls) = tool_filter.push(&c_rem);
                for call in calls {
                    let delta = tool_call_delta(call_count, &call);
                    call_count += 1;
                    let _ = tx.blocking_send(Ok(delta_chunk(delta)));
                }
                text.push_str(&tool_filter.flush());
                if !text.is_empty() {
                    let _ = tx.blocking_send(Ok(delta_chunk(json!({ "content": text }))));
                }
                let finish_reason = if call_count > 0 {
                    "tool_calls".to_string()
                } else {
                    m.finish_reason
                };
                let stop_chunk = json!({
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
                });
                let _ = tx.blocking_send(Ok(sse_bytes(&stop_chunk)));
                if include_usage {
                    let usage_chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": m.prompt_tokens,
                            "completion_tokens": m.completion_tokens,
                            "total_tokens": m.prompt_tokens + m.completion_tokens,
                        }
                    });
                    let _ = tx.blocking_send(Ok(sse_bytes(&usage_chunk)));
                }
            }
            Err(e) => {
                let err_chunk = json!({ "error": { "message": e, "type": "server_error" } });
                let _ = tx.blocking_send(Ok(sse_bytes(&err_chunk)));
            }
        }
        let _ = tx.blocking_send(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

pub async fn completions(
    State(st): State<AppState>,
    Json(body): Json<CompletionBody>,
) -> Response {
    let prompt_text = match &body.prompt {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .first()
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        _ => return err_resp(StatusCode::BAD_REQUEST, "prompt must be a string"),
    };
    if prompt_text.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "prompt must not be empty");
    }

    let cfg = st.manager.config.read().await.clone();
    let id = requested_model(body.model.as_deref());
    if !cfg.model(id).enabled {
        return err_resp(StatusCode::SERVICE_UNAVAILABLE, format!("model '{id}' is disabled"));
    }

    let permit = match st.scheduler.acquire(Priority::High).await {
        Ok(p) => p,
        Err(e) => return err_resp(StatusCode::TOO_MANY_REQUESTS, e),
    };
    let guard = match st.manager.acquire(id).await {
        Ok(g) => g,
        Err(e) => return err_resp(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let pipe_arc = match &guard.engine {
        LoadedEngine::Dory2(p) => p.clone(),
        _ => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "wrong engine type"),
    };

    let default_loops = {
        let p = pipe_arc.lock().unwrap();
        p.default_loops()
    };
    let loops = body
        .loops
        .or(body.n_recurrent_loops)
        .or(body.num_loops)
        .unwrap_or(default_loops)
        .clamp(1, 4);

    let req = Dory2Request {
        prompt_text,
        max_tokens: body.max_tokens.unwrap_or(512).max(1),
        loops,
        sampling: SamplingParams {
            temperature: body.temperature.unwrap_or(0.7),
            top_p: body.top_p.unwrap_or(0.95),
            top_k: body.top_k.unwrap_or(40),
            repetition_penalty: body.repetition_penalty.unwrap_or(1.0),
            presence_penalty: body.presence_penalty.unwrap_or(0.0),
            frequency_penalty: body.frequency_penalty.unwrap_or(0.0),
            seed: body.seed.unwrap_or_else(|| rand::random::<u64>()),
        },
        stop: parse_stops(body.stop.as_ref()),
        speculative: body.speculative,
    };

    let model_name = body.model.unwrap_or_else(|| id.as_str().to_string());
    let cmpl_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_now() as u64;
    let stream = body.stream.unwrap_or(false);
    let include_usage = body.stream_options.as_ref().is_some_and(|o| o.include_usage);

    if !stream {
        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _guard = guard;
            let mut pipe = pipe_arc.lock().unwrap();
            pipe.generate_streaming(&req, |_| true)
        })
        .await;

        return match res {
            Ok(Ok((text, m))) => Json(json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "text": text,
                    "index": 0,
                    "finish_reason": m.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": m.prompt_tokens,
                    "completion_tokens": m.completion_tokens,
                    "total_tokens": m.prompt_tokens + m.completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": m.cached_tokens,
                    },
                },
                "x_braid": {
                    "loops": m.loops,
                    "cached_tokens": m.cached_tokens,
                    "spec_drafted": m.spec_drafted,
                    "spec_accepted": m.spec_accepted,
                    "prefill_ms": (m.prefill_ms * 100.0).round() / 100.0,
                    "decode_ms": (m.decode_ms * 100.0).round() / 100.0,
                }
            }))
            .into_response(),
            Ok(Err(e)) => err_resp(StatusCode::BAD_REQUEST, e),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("join: {e}")),
        };
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _guard = guard;
        let mut pipe = pipe_arc.lock().unwrap();
        let gen_res = pipe.generate_streaming(&req, |delta| {
            let ev = json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{ "text": delta, "index": 0, "finish_reason": null }]
            });
            tx.blocking_send(Ok(sse_bytes(&ev))).is_ok()
        });
        match gen_res {
            Ok((_text, m)) => {
                let stop_chunk = json!({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{ "text": "", "index": 0, "finish_reason": m.finish_reason }]
                });
                let _ = tx.blocking_send(Ok(sse_bytes(&stop_chunk)));
                if include_usage {
                    let usage_chunk = json!({
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": m.prompt_tokens,
                            "completion_tokens": m.completion_tokens,
                            "total_tokens": m.prompt_tokens + m.completion_tokens,
                        }
                    });
                    let _ = tx.blocking_send(Ok(sse_bytes(&usage_chunk)));
                }
            }
            Err(e) => {
                let err_chunk = json!({ "error": { "message": e, "type": "server_error" } });
                let _ = tx.blocking_send(Ok(sse_bytes(&err_chunk)));
            }
        }
        let _ = tx.blocking_send(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BraidConfig;

    #[test]
    fn only_abliterated_names_select_the_abliterated_weights() {
        assert_eq!(requested_model(None), ModelId::Dory2);
        assert_eq!(requested_model(Some("dory2")), ModelId::Dory2);
        assert_eq!(requested_model(Some("some-gateway-alias")), ModelId::Dory2);
        assert_eq!(requested_model(Some("sam31")), ModelId::Dory2);
        assert_eq!(requested_model(Some("Dory2-Abliterated")), ModelId::Dory2Abliterated);
        assert_eq!(requested_model(Some("dory2-uncensored")), ModelId::Dory2Abliterated);
    }

    #[test]
    fn existing_settings_gain_a_disabled_abliterated_entry() {
        let mut cfg = BraidConfig::default();
        cfg.models.remove("dory2-abliterated");
        cfg.ensure_all_models();
        let entry = cfg.model(ModelId::Dory2Abliterated);
        assert!(!entry.enabled);
        assert_eq!(entry.limits.default_loops, Some(2));
        let text = toml::to_string(&cfg).unwrap();
        let back: BraidConfig = toml::from_str(&text).unwrap();
        assert!(back.models.contains_key("dory2-abliterated"));
    }
}
