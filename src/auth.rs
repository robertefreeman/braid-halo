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
        // Also allow Cloudflare Access-authenticated SAM requests from RobGen when SAM calls without Bearer
        let is_sam_path = path.starts_with("/v1/sessions")
            || path.starts_with("/v1/vision/")
            || path == "/v1/segment"
            || path == "/v1/detect"
            || path == "/v1/ws";
        let has_cf_access_jwt = req.headers().contains_key("cf-access-jwt-assertion");
        if is_sam_path && has_cf_access_jwt {
            return Ok(next.run(req).await);
        }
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
