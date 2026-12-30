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

fn run_healthcheck() -> ! {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let port = std::env::var("BRAID_PORT").unwrap_or_else(|_| "8000".to_string());
    let addr = format!("127.0.0.1:{port}");
    let ok = TcpStream::connect(&addr)
        .and_then(|mut stream| {
            stream.set_read_timeout(Some(Duration::from_secs(3)))?;
            stream.set_write_timeout(Some(Duration::from_secs(3)))?;
            stream.write_all(b"GET /health/live HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")?;
            let mut buf = [0u8; 512];
            let n = stream.read(&mut buf)?;
            let resp = std::str::from_utf8(&buf[..n]).unwrap_or("");
            Ok(resp.contains("200") && resp.contains("ok"))
        })
        .unwrap_or(false);
    std::process::exit(if ok { 0 } else { 1 });
}

fn main() {
    if std::env::args().any(|a| a == "--healthcheck") {
        run_healthcheck();
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
        .block_on(async_main());
}

async fn async_main() {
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
    app_state.spawn_job_reaper();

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
        // Stable Audio 3 Small-SFX sound effects (same async job contract as music)
        .route("/v1/audio/sound-effects", post(routes::sfx::create_sound_effect))
        // DITTO Talking-Head Avatar (sessions, MJPEG render, async jobs, WebSocket streaming)
        .route(
            "/v1/avatar/sessions",
            post(routes::ditto::create_session).get(routes::ditto::list_sessions),
        )
        .route("/v1/avatar/sessions/:id", delete(routes::ditto::delete_session))
        .route("/v1/avatar/sessions/:id/render", post(routes::ditto::render_session))
        .route("/v1/avatar/sessions/:id/stream", get(routes::ditto::ws_stream))
        .route("/v1/avatar/jobs", post(routes::ditto::create_job))
        .route("/v1/avatar/jobs/:id", get(routes::ditto::get_job).delete(routes::ditto::cancel_job))
        .route("/v1/avatar/jobs/:id/stream", get(routes::ditto::stream_job))
        .route("/v1/avatar/jobs/:id/mp4", get(routes::ditto::get_job_mp4))
        // Dory 2.0 4B Looped Hybrid LLM (OpenAI-compatible)
        .route("/v1/chat/completions", post(routes::dory2::chat_completions))
        .route("/v1/completions", post(routes::dory2::completions))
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
