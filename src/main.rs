mod auth;
mod catalog;
mod config;
mod downloader;
mod engines;
mod manager;
mod routes;
mod scheduler;
mod state;
mod sysinfo;
mod ui;

use crate::auth::optional_bearer_auth;
use crate::config::BraidConfig;
use crate::manager::ModelManager;
use crate::state::AppState;
use axum::{
    extract::DefaultBodyLimit,
    middleware,
    routing::{delete, get, post},
    Router,
};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tower_http::cors::{Any, CorsLayer};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("braid_halo=info")),
        )
        .init();

    let config_path = std::env::var("BRAID_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let data_dir = std::env::var("BRAID_DATA_DIR").unwrap_or_else(|_| "/data".to_string());
            PathBuf::from(data_dir).join("braid.toml")
        });

    let cfg = match BraidConfig::load_or_create(&config_path) {
        Ok(c) => c,
        Err(e) => {
            tracing::error!("Failed to load config {}: {e}", config_path.display());
            std::process::exit(1);
        }
    };

    let bind_addr: SocketAddr = format!("{}:{}", cfg.server.host, cfg.server.port)
        .parse()
        .expect("valid host:port");

    let manager = Arc::new(ModelManager::new(cfg.clone(), config_path.clone()));
    let app_state = AppState::new(manager.clone(), &cfg);

    // Spawn background idle eviction reaper
    manager.clone().spawn_eviction_reaper();

    // Boot enabled `hot` models asynchronously so Web UI & /health/live come up immediately
    let boot_mgr = manager.clone();
    tokio::spawn(async move {
        boot_mgr.boot_hot_models().await;
    });

    let app = Router::new()
        // Web UI & Health
        .route("/", get(ui::index))
        .route("/health", get(routes::admin::health_live))
        .route("/health/live", get(routes::admin::health_live))
        .route("/health/ready", get(routes::admin::health_ready))
        .route("/v1/models", get(routes::admin::list_models))
        // Admin Control Plane
        .route("/v1/admin/status", get(routes::admin::admin_status))
        .route(
            "/v1/admin/config",
            get(routes::admin::admin_get_config).put(routes::admin::admin_put_config),
        )
        .route(
            "/v1/admin/models/:model/:action",
            post(routes::admin::admin_model_action),
        )
        // SAM 3.1 Vision (canonical + /v1/sessions aliases)
        .route("/v1/vision/sessions", post(routes::sam31::create_session))
        .route("/v1/vision/sessions/:id", delete(routes::sam31::delete_session))
        .route("/v1/vision/sessions/:id/segment", post(routes::sam31::segment_session))
        .route("/v1/vision/sessions/:id/detect", post(routes::sam31::detect_session))
        .route("/v1/vision/segment", post(routes::sam31::segment_oneshot))
        .route("/v1/vision/detect", post(routes::sam31::detect_oneshot))
        .route("/v1/vision/ws", get(routes::sam31::ws_handler))
        .route("/v1/sessions", post(routes::sam31::create_session))
        .route("/v1/sessions/:id", delete(routes::sam31::delete_session))
        .route("/v1/sessions/:id/segment", post(routes::sam31::segment_session))
        .route("/v1/sessions/:id/detect", post(routes::sam31::detect_session))
        .route("/v1/segment", post(routes::sam31::segment_oneshot))
        .route("/v1/detect", post(routes::sam31::detect_oneshot))
        .route("/v1/ws", get(routes::sam31::ws_handler))
        // Breeze-TTS-2 Speech
        .route("/v1/audio/speech", post(routes::breeze2::speech))
        .route("/v1/audio/speech/stream", post(routes::breeze2::speech_stream))
        .route("/v1/audio/voices", get(routes::breeze2::list_voices))
        // ACE Music & YuE2 Music
        .route("/v1/music/generations", post(routes::music::create_music_generation))
        .route(
            "/v1/jobs/:id",
            get(routes::music::get_job).delete(routes::music::delete_job),
        )
        .route("/v1/jobs/:id/audio", get(routes::music::get_job_audio))
        .layer(middleware::from_fn_with_state(
            manager.config.clone(),
            optional_bearer_auth,
        ))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(app_state);

    tracing::info!(
        "braid-halo v{} listening on http://{} (config: {})",
        env!("CARGO_PKG_VERSION"),
        bind_addr,
        config_path.display()
    );

    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .expect("bind listener");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("Shutting down braid-halo...");
        })
        .await
        .expect("serve");
}
