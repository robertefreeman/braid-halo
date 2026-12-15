use crate::catalog::catalog_entry;
use crate::config::{BraidConfig, ModelId, Residency};
use crate::state::AppState;
use crate::sysinfo::read_system_memory;
use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    Json,
};
use serde_json::{json, Value};

pub async fn health_live() -> Json<Value> {
    Json(json!({ "status": "ok", "engine": "braid-halo" }))
}

pub async fn health_ready(State(st): State<AppState>) -> Json<Value> {
    let models = st.manager.status_views().await;
    let loaded: Vec<String> = models
        .iter()
        .filter(|m| m.loaded)
        .map(|m| m.id.as_str().to_string())
        .collect();
    Json(json!({
        "status": "ready",
        "engine": "braid-halo",
        "loaded_models": loaded,
        "scheduler": st.scheduler.stats(),
    }))
}

pub async fn list_models(State(st): State<AppState>) -> Json<Value> {
    let models = st.manager.status_views().await;
    let data: Vec<Value> = models
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id.as_str(),
                "object": "model",
                "display_name": m.display_name,
                "category": m.category,
                "profile": m.profile.as_str(),
                "enabled": m.enabled,
                "residency": m.residency,
                "downloaded": m.downloaded,
                "loaded": m.loaded,
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

pub async fn admin_status(State(st): State<AppState>) -> Json<Value> {
    let models = st.manager.status_views().await;
    let cfg = st.manager.config.read().await.clone();
    let auth_enabled = cfg.resolved_api_token().is_some();
    let auth_managed_by_env = cfg.token_managed_by_env();
    let mem = read_system_memory();
    Json(json!({
        "engine": "braid-halo",
        "version": env!("CARGO_PKG_VERSION"),
        "auth": {
            "enabled": auth_enabled,
            "managed_by_env": auth_managed_by_env,
            // Whether a token is stored in braid.toml. The token itself is never sent to clients.
            "file_token_set": cfg.file_token_set(),
        },
        "memory": mem,
        "scheduler": st.scheduler.stats(),
        "config": cfg.redacted(),
        "models": models,
    }))
}

pub async fn admin_get_config(State(st): State<AppState>) -> Json<BraidConfig> {
    Json(st.manager.config.read().await.redacted())
}

pub async fn admin_put_config(
    State(st): State<AppState>,
    Json(mut new_cfg): Json<BraidConfig>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    new_cfg.ensure_all_models();
    // Preserve server bind/data_dir and the bearer token if the client omitted them (see BraidConfig::merge_token).
    {
        let cur = st.manager.config.read().await;
        new_cfg.server.api_token = BraidConfig::merge_token(
            cur.server.api_token.clone(),
            cur.token_managed_by_env(),
            new_cfg.server.api_token.as_deref(),
        );
        if new_cfg.server.host.is_empty() {
            new_cfg.server.host = cur.server.host.clone();
        }
        if new_cfg.server.port == 0 {
            new_cfg.server.port = cur.server.port;
        }
        if new_cfg.server.data_dir.is_empty() {
            new_cfg.server.data_dir = cur.server.data_dir.clone();
        }
        if new_cfg.server.voices_dir.is_empty() {
            new_cfg.server.voices_dir = cur.server.voices_dir.clone();
        }
    }

    if let Err(e) = new_cfg.save(&st.manager.config_path) {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        ));
    }

    st.scheduler.reconfigure(
        new_cfg.scheduler.max_concurrent_slots,
        new_cfg.scheduler.max_queued_jobs,
    );

    let prev = {
        let mut guard = st.manager.config.write().await;
        std::mem::replace(&mut *guard, new_cfg.clone())
    };

    // React to disabled models (evict) or newly hot-enabled models (async load)
    for id in ModelId::ALL {
        let old_m = prev.model(id);
        let new_m = new_cfg.model(id);
        if !new_m.enabled && old_m.enabled {
            let _ = st.manager.evict(id).await;
        } else if new_m.enabled && new_m.residency == Residency::Hot {
            let mgr = st.manager.clone();
            tokio::spawn(async move {
                if let Err(e) = mgr.ensure_loaded(id).await {
                    tracing::error!("Hot-load after config update failed for {id}: {e}");
                }
            });
        }
    }

    Ok(Json(json!({ "ok": true, "config": new_cfg.redacted() })))
}

pub async fn admin_model_action(
    State(st): State<AppState>,
    AxumPath((model_str, action)): AxumPath<(String, String)>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let Some(id) = ModelId::from_str_loose(&model_str) else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("unknown model '{model_str}'") })),
        ));
    };

    match action.as_str() {
        "download" => {
            let cfg = st.manager.config.read().await.clone();
            let entry = cfg.model(id);
            let dir = cfg.model_dir(id);
            let cat = catalog_entry(id, entry.profile);
            let dl = st.manager.downloads.clone();
            tokio::spawn(async move {
                if let Err(e) = dl.download_model(id, entry.profile, dir).await {
                    tracing::error!("Background download failed for {id}: {e}");
                }
            });
            Ok(Json(json!({
                "ok": true,
                "action": "download_started",
                "model": id.as_str(),
                "profile": entry.profile.as_str(),
                "hf_repo": cat.hf_repo,
            })))
        }
        "load" => {
            // Ensure enabled before loading
            {
                let mut cfg = st.manager.config.write().await;
                if let Some(m) = cfg.models.get_mut(id.as_str()) {
                    m.enabled = true;
                }
                let _ = cfg.save(&st.manager.config_path);
            }
            let mgr = st.manager.clone();
            tokio::spawn(async move {
                if let Err(e) = mgr.ensure_loaded(id).await {
                    tracing::error!("Manual load failed for {id}: {e}");
                }
            });
            Ok(Json(json!({ "ok": true, "action": "load_started", "model": id.as_str() })))
        }
        "evict" => match st.manager.evict(id).await {
            Ok(evicted) => Ok(Json(json!({ "ok": true, "evicted": evicted, "model": id.as_str() }))),
            Err(e) => Err((StatusCode::CONFLICT, Json(json!({ "error": e })))),
        },
        _ => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("unknown action '{action}' (expected download|load|evict)") })),
        )),
    }
}
