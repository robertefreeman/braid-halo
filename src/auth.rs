use crate::config::BraidConfig;
use axum::{
    extract::{Request, State},
    http::{header, StatusCode},
    middleware::Next,
    response::Response,
};
use std::sync::Arc;
use tokio::sync::RwLock;

pub async fn optional_bearer_auth(
    State(cfg): State<Arc<RwLock<BraidConfig>>>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    let path = req.uri().path();
    // Always allow liveness & Web UI static page (admin API enforces token if configured)
    if path == "/health/live" || path == "/" {
        return Ok(next.run(req).await);
    }
    let expected = cfg.read().await.resolved_api_token();
    if let Some(tok) = expected {
        let got = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .map(str::trim);
        if got != Some(tok.as_str()) {
            return Err(StatusCode::UNAUTHORIZED);
        }
    }
    Ok(next.run(req).await)
}
