use crate::config::{BraidConfig, ModelId};
use crate::manager::{LoadedEngine, ModelManager};
use crate::scheduler::{Priority, PriorityScheduler};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Finished jobs (and their WAVs) are dropped after this long, ...
pub const JOB_TTL_SECS: f64 = 3600.0;
/// ... when more than this many finished jobs exist (oldest first), ...
pub const MAX_FINISHED_JOBS: usize = 200;
/// ... or when their audio together exceeds this many bytes (oldest first). Queued and running jobs are never dropped.
pub const MAX_FINISHED_BYTES: usize = 1 << 30;

/// Model name the retired `audio-sfx` front reported; sound-effect jobs keep answering in its shape.
pub const LEGACY_SFX_MODEL: &str = "stable-audio-3-small-sfx";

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
    pub metrics: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip)]
    pub wav: Option<Vec<u8>>,
    /// Sound-effect jobs answer in the legacy `audio-sfx` shape (see `legacy_view`).
    #[serde(skip)]
    pub legacy_sfx: bool,
}

impl MusicJobRecord {
    pub fn is_finished(&self) -> bool {
        matches!(self.status.as_str(), "succeeded" | "failed" | "cancelled")
    }

    /// The JSON the retired `audio-sfx` front returned for GET /v1/jobs/{id}: `audio_url` only once the job succeeded.
    pub fn legacy_view(&self) -> Value {
        let mut v = json!({
            "id": self.id,
            "model": LEGACY_SFX_MODEL,
            "status": self.status,
            "created_at": self.created_at,
        });
        let o = v.as_object_mut().unwrap();
        if let Some(c) = self.completed_at {
            o.insert("completed_at".into(), json!(c));
        }
        if let Some(e) = &self.error {
            o.insert("error".into(), json!(e));
        }
        if self.status == "succeeded" {
            o.insert("audio_url".into(), json!(self.audio_url));
        }
        if let Some(m) = &self.metrics {
            o.insert("metrics".into(), m.clone());
        }
        v
    }

    /// The 202 body of the legacy front: id, status, status_url and audio_url (always present at submit time).
    pub fn legacy_submit_view(&self) -> Value {
        json!({ "id": self.id, "status": self.status, "status_url": self.status_url, "audio_url": self.audio_url })
    }
}

/// Drop finished jobs that are too old, too many, or hold too much audio. Returns how many were removed.
pub fn prune_jobs(map: &mut HashMap<String, MusicJobRecord>, now: f64) -> usize {
    let before = map.len();
    map.retain(|_, j| !(j.is_finished() && now - j.completed_at.unwrap_or(j.created_at) > JOB_TTL_SECS));
    let mut finished: Vec<(f64, String, usize)> = map
        .values()
        .filter(|j| j.is_finished())
        .map(|j| (j.completed_at.unwrap_or(j.created_at), j.id.clone(), j.wav.as_ref().map_or(0, |w| w.len())))
        .collect();
    finished.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)); // oldest first
    let mut bytes: usize = finished.iter().map(|f| f.2).sum();
    let mut count = finished.len();
    for (_, id, size) in &finished {
        if count <= MAX_FINISHED_JOBS && bytes <= MAX_FINISHED_BYTES {
            break;
        }
        map.remove(id);
        count -= 1;
        bytes -= size;
    }
    before - map.len()
}

pub fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<ModelManager>,
    pub scheduler: PriorityScheduler,
    pub jobs: Arc<Mutex<HashMap<String, MusicJobRecord>>>,
    pub ditto: Arc<crate::routes::ditto::DittoStore>,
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
            ditto: Arc::new(crate::routes::ditto::DittoStore::default()),
        }
    }

    /// Store a new job, first pruning finished ones so the map (and the WAVs in it) stays bounded.
    pub fn insert_job(&self, rec: MusicJobRecord) {
        let mut map = self.jobs.lock().unwrap();
        let dropped = prune_jobs(&mut map, unix_now());
        if dropped > 0 {
            tracing::info!("pruned {dropped} finished job(s); {} kept", map.len());
        }
        map.insert(rec.id.clone(), rec);
    }

    pub fn spawn_job_reaper(&self) {
        let jobs = self.jobs.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(30));
            loop {
                tick.tick().await;
                prune_jobs(&mut jobs.lock().unwrap(), unix_now());
            }
        });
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

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: &str, status: &str, created: f64, done: Option<f64>, wav: usize) -> MusicJobRecord {
        MusicJobRecord {
            id: id.into(),
            job_id: id.into(),
            model: "sfx".into(),
            status: status.into(),
            created_at: created,
            completed_at: done,
            status_url: format!("/v1/jobs/{id}"),
            audio_url: format!("/v1/jobs/{id}/audio"),
            metrics: None,
            error: None,
            wav: if wav > 0 { Some(vec![0; wav]) } else { None },
            legacy_sfx: true,
        }
    }

    fn store(v: Vec<MusicJobRecord>) -> HashMap<String, MusicJobRecord> {
        v.into_iter().map(|r| (r.id.clone(), r)).collect()
    }

    #[test]
    fn ttl_drops_old_finished_jobs_but_never_active_ones() {
        let now = 100_000.0;
        let mut m = store(vec![
            rec("old-done", "succeeded", 1000.0, Some(1010.0), 10),
            rec("old-failed", "failed", 1000.0, Some(1010.0), 0),
            rec("old-running", "running", 1000.0, None, 0),
            rec("old-queued", "queued", 1000.0, None, 0),
            rec("fresh-done", "succeeded", now - 60.0, Some(now - 50.0), 10),
        ]);
        assert_eq!(prune_jobs(&mut m, now), 2);
        let mut ids: Vec<_> = m.keys().cloned().collect();
        ids.sort();
        assert_eq!(ids, vec!["fresh-done", "old-queued", "old-running"]);
    }

    #[test]
    fn count_cap_drops_oldest_finished_first() {
        let now = 10_000.0;
        let mut v = Vec::new();
        for i in 0..(MAX_FINISHED_JOBS + 5) {
            v.push(rec(&format!("j{i:04}"), "succeeded", now - 1000.0 + i as f64, Some(now - 900.0 + i as f64), 1));
        }
        v.push(rec("active", "running", now - 5000.0, None, 0));
        let mut m = store(v);
        assert_eq!(prune_jobs(&mut m, now), 5);
        assert!(!m.contains_key("j0000") && !m.contains_key("j0004"));
        assert!(m.contains_key("j0005") && m.contains_key("active"));
        assert_eq!(m.len(), MAX_FINISHED_JOBS + 1);
    }

    #[test]
    fn byte_cap_drops_oldest_until_under_budget() {
        let now = 10_000.0;
        let big = MAX_FINISHED_BYTES / 2 + 1;
        let mut m = store(vec![
            rec("a", "succeeded", now - 300.0, Some(now - 300.0), big),
            rec("b", "succeeded", now - 200.0, Some(now - 200.0), big),
            rec("c", "succeeded", now - 100.0, Some(now - 100.0), 1000),
        ]);
        assert_eq!(prune_jobs(&mut m, now), 1);
        assert!(!m.contains_key("a") && m.contains_key("b") && m.contains_key("c"));
    }

    #[test]
    fn legacy_view_matches_the_retired_front() {
        let queued = rec("q1", "queued", 5.0, None, 0);
        let v = queued.legacy_view();
        assert_eq!(v["model"], LEGACY_SFX_MODEL);
        assert_eq!(v["status"], "queued");
        assert!(v.get("audio_url").is_none(), "audio_url must not appear before the job succeeded");
        assert!(v.get("completed_at").is_none());
        let ok = rec("s1", "succeeded", 5.0, Some(7.5), 4);
        let v = ok.legacy_view();
        assert_eq!(v["audio_url"], "/v1/jobs/s1/audio");
        assert_eq!(v["completed_at"], 7.5);
        let mut bad = rec("f1", "failed", 5.0, Some(6.0), 0);
        bad.error = Some("boom".into());
        let v = bad.legacy_view();
        assert_eq!(v["error"], "boom");
        assert!(v.get("audio_url").is_none());
        let sub = queued.legacy_submit_view();
        assert_eq!(sub["audio_url"], "/v1/jobs/q1/audio");
        assert_eq!(sub["status_url"], "/v1/jobs/q1");
        assert!(sub.get("model").is_none());
    }
}
