use crate::config::{BraidConfig, ModelId};
use crate::manager::{LoadedEngine, ModelManager};
use crate::scheduler::{Priority, PriorityScheduler};
use crate::engines::music::ace_pipeline::StageMetrics;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, serde::Serialize)]
pub struct MusicJobRecord {
    pub id: String,
    pub job_id: String,
    pub model: String,
    pub status: String,
    pub created_at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<f64>,
    pub status_url: String,
    pub audio_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<StageMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip)]
    pub wav: Option<Vec<u8>>,
}

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<ModelManager>,
    pub scheduler: PriorityScheduler,
    pub jobs: Arc<Mutex<HashMap<String, MusicJobRecord>>>,
}

impl AppState {
    pub fn new(manager: Arc<ModelManager>, cfg: &BraidConfig) -> Self {
        Self {
            manager,
            scheduler: PriorityScheduler::new(
                cfg.scheduler.max_concurrent_slots,
                cfg.scheduler.max_queued_jobs,
            ),
            jobs: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn acquire_sam31(&self) -> Result<(crate::manager::ModelGuard, crate::scheduler::SlotPermit), (axum::http::StatusCode, String)> {
        let permit = self
            .scheduler
            .acquire(Priority::High)
            .await
            .map_err(|e| (axum::http::StatusCode::TOO_MANY_REQUESTS, e))?;
        let guard = self
            .manager
            .acquire(ModelId::Sam31)
            .await
            .map_err(|e| (axum::http::StatusCode::SERVICE_UNAVAILABLE, e))?;
        if !matches!(guard.engine, LoadedEngine::Sam31(_)) {
            return Err((axum::http::StatusCode::INTERNAL_SERVER_ERROR, "wrong engine type".to_string()));
        }
        Ok((guard, permit))
    }
}
