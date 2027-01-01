use crate::catalog::{catalog_entry, is_downloaded};
use crate::config::{BraidConfig, ModelId, QuantProfile, Residency};
use crate::downloader::{DownloadProgress, DownloadTracker};
use crate::engines::breeze2::ffi::BreezeEngine;
use crate::engines::breeze2::voices::VoiceStore;
use crate::engines::ditto::pipeline::DittoEngine;
use crate::engines::dory2::pipeline::Dory2Pipeline;
use crate::engines::music::ace_pipeline::AcePipeline;
use crate::engines::music::yue2_pipeline::Yue2Pipeline;
use crate::engines::sam31::session::GpuRuntime as SamRuntime;
use crate::engines::sfx::pipeline::SfxPipeline;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;
use tokio::sync::{Mutex, RwLock};

pub struct LoadedBreeze {
    pub engine: BreezeEngine,
    pub tokenizer: Tokenizer,
    pub voices: VoiceStore,
}

pub enum LoadedEngine {
    Sam31(Arc<Mutex<SamRuntime>>),
    Breeze2(Arc<StdMutex<LoadedBreeze>>),
    Ace(Arc<StdMutex<AcePipeline>>),
    Yue2(Arc<StdMutex<Yue2Pipeline>>),
    Sfx(Arc<StdMutex<SfxPipeline>>),
    Ditto(Arc<DittoEngine>),
    Dory2(Arc<StdMutex<Dory2Pipeline>>),
}

struct SlotState {
    loaded: Option<LoadedEngine>,
    loaded_profile: Option<QuantProfile>,
    last_used: Instant,
    in_flight: usize,
    loading: bool,
    last_error: Option<String>,
}

impl Default for SlotState {
    fn default() -> Self {
        Self {
            loaded: None,
            loaded_profile: None,
            last_used: Instant::now(),
            in_flight: 0,
            loading: false,
            last_error: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatusView {
    pub id: ModelId,
    pub display_name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub hf_repo: &'static str,
    pub est_disk_gib: f64,
    pub est_gtt_gib: f64,
    pub enabled: bool,
    pub profile: QuantProfile,
    pub residency: Residency,
    pub evict_after_sec: u64,
    pub evict_override: Option<u64>,
    pub downloaded: bool,
    pub loaded: bool,
    pub loading: bool,
    pub in_flight: usize,
    pub idle_sec: Option<u64>,
    pub last_error: Option<String>,
    pub download: Option<DownloadProgress>,
}

pub struct ModelGuard {
    id: ModelId,
    slots: Arc<StdMutex<HashMap<ModelId, SlotState>>>,
    pub engine: LoadedEngine,
}

impl Drop for ModelGuard {
    fn drop(&mut self) {
        let mut map = self.slots.lock().unwrap();
        if let Some(st) = map.get_mut(&self.id) {
            st.in_flight = st.in_flight.saturating_sub(1);
            st.last_used = Instant::now();
        }
    }
}

impl LoadedEngine {
    fn clone_handle(&self) -> Self {
        match self {
            LoadedEngine::Sam31(a) => LoadedEngine::Sam31(a.clone()),
            LoadedEngine::Breeze2(a) => LoadedEngine::Breeze2(a.clone()),
            LoadedEngine::Ace(a) => LoadedEngine::Ace(a.clone()),
            LoadedEngine::Yue2(a) => LoadedEngine::Yue2(a.clone()),
            LoadedEngine::Sfx(a) => LoadedEngine::Sfx(a.clone()),
            LoadedEngine::Ditto(a) => LoadedEngine::Ditto(a.clone()),
            LoadedEngine::Dory2(a) => LoadedEngine::Dory2(a.clone()),
        }
    }
}

#[derive(Clone)]
pub struct ModelManager {
    pub config: Arc<RwLock<BraidConfig>>,
    pub config_path: PathBuf,
    pub downloads: DownloadTracker,
    slots: Arc<StdMutex<HashMap<ModelId, SlotState>>>,
    load_lock: Arc<Mutex<()>>,
}

impl ModelManager {
    pub fn new(config: BraidConfig, config_path: PathBuf) -> Self {
        let mut map = HashMap::new();
        for id in ModelId::ALL {
            map.insert(id, SlotState::default());
        }
        Self {
            config: Arc::new(RwLock::new(config)),
            config_path,
            downloads: DownloadTracker::default(),
            slots: Arc::new(StdMutex::new(map)),
            load_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Startup hook: load all enabled `hot` models whose weights are present (or download first).
    pub async fn boot_hot_models(&self) {
        let cfg = self.config.read().await.clone();
        for id in ModelId::ALL {
            let m = cfg.model(id);
            if m.enabled && m.residency == Residency::Hot {
                let dir = cfg.model_dir(id);
                let cat = catalog_entry(id, m.profile);
                if !is_downloaded(&dir, &cat) {
                    tracing::info!("Hot model {id} ({}) not found locally; downloading from {}", m.profile.as_str(), cat.hf_repo);
                    if let Err(e) = self.downloads.download_model(id, m.profile, dir).await {
                        tracing::error!("Hot model {id} download failed: {e}");
                        let mut s = self.slots.lock().unwrap();
                        if let Some(st) = s.get_mut(&id) {
                            st.last_error = Some(e);
                        }
                        continue;
                    }
                }
                if let Err(e) = self.ensure_loaded(id).await {
                    tracing::error!("Hot model {id} load failed: {e}");
                }
            }
        }
    }

    /// Background reaper: evicts idle `cold` models once idle >= effective_evict_after_sec.
    pub fn spawn_eviction_reaper(self: Arc<Self>) {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(5));
            loop {
                ticker.tick().await;
                let cfg = self.config.read().await.clone();
                let mut to_evict = Vec::new();
                {
                    let map = self.slots.lock().unwrap();
                    for id in ModelId::ALL {
                        let m = cfg.model(id);
                        if m.residency != Residency::Cold {
                            continue;
                        }
                        if let Some(st) = map.get(&id) {
                            if st.loaded.is_some() && st.in_flight == 0 && !st.loading {
                                let timeout = cfg.effective_evict_after_sec(id);
                                if st.last_used.elapsed().as_secs() >= timeout {
                                    to_evict.push(id);
                                }
                            }
                        }
                    }
                }
                for id in to_evict {
                    tracing::info!("Idle-evicting cold model {id}");
                    let _ = self.evict(id).await;
                }
            }
        });
    }

    pub async fn evict(&self, id: ModelId) -> Result<bool, String> {
        let _g = self.load_lock.lock().await;
        let dropped = {
            let mut map = self.slots.lock().unwrap();
            let st = map.get_mut(&id).unwrap();
            if st.in_flight > 0 {
                return Err(format!("model {id} has {} in-flight request(s)", st.in_flight));
            }
            st.loaded_profile = None;
            st.loaded.take()
        };
        if let Some(engine) = dropped {
            // Drop on blocking thread so HIP frees don't stall tokio runtime
            tokio::task::spawn_blocking(move || {
                drop(engine);
            })
            .await
            .map_err(|e| format!("evict join error: {e}"))?;
            tracing::info!("Evicted model {id} from GPU");
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Enforce optional GTT budget before loading a new model by evicting LRU idle cold models.
    async fn enforce_gtt_budget(&self, incoming: ModelId, incoming_gtt: f64, cfg: &BraidConfig) {
        let Some(budget) = cfg.scheduler.gtt_budget_gib else {
            return;
        };
        loop {
            let (current_est, lru_cold) = {
                let map = self.slots.lock().unwrap();
                let mut sum = 0.0;
                let mut oldest: Option<(ModelId, Instant)> = None;
                for id in ModelId::ALL {
                    if let Some(st) = map.get(&id) {
                        if st.loaded.is_some() {
                            let prof = st.loaded_profile.unwrap_or_else(|| cfg.model(id).profile);
                            sum += catalog_entry(id, prof).est_gtt_gib;
                            if id != incoming
                                && cfg.model(id).residency == Residency::Cold
                                && st.in_flight == 0
                            {
                                if oldest.map(|(_, t)| st.last_used < t).unwrap_or(true) {
                                    oldest = Some((id, st.last_used));
                                }
                            }
                        }
                    }
                }
                (sum, oldest.map(|(id, _)| id))
            };
            if current_est + incoming_gtt <= budget {
                break;
            }
            let Some(victim) = lru_cold else {
                break;
            };
            tracing::info!(
                "GTT budget ({budget:.1} GiB) pressure loading {incoming}; evicting LRU cold model {victim}"
            );
            let dropped = {
                let mut map = self.slots.lock().unwrap();
                let st = map.get_mut(&victim).unwrap();
                if st.in_flight == 0 {
                    st.loaded_profile = None;
                    st.loaded.take()
                } else {
                    None
                }
            };
            if let Some(eng) = dropped {
                let _ = tokio::task::spawn_blocking(move || drop(eng)).await;
            } else {
                break;
            }
        }
    }

    pub async fn ensure_loaded(&self, id: ModelId) -> Result<(), String> {
        let _ = self.acquire(id).await?;
        Ok(())
    }

    pub async fn acquire(&self, id: ModelId) -> Result<ModelGuard, String> {
        let cfg = self.config.read().await.clone();
        let entry = cfg.model(id);
        if !entry.enabled {
            return Err(format!("model '{id}' is disabled in braid.toml"));
        }

        // Fast path: already loaded with matching profile
        {
            let mut map = self.slots.lock().unwrap();
            let st = map.get_mut(&id).unwrap();
            if st.loaded_profile == Some(entry.profile) {
                if let Some(ref eng) = st.loaded {
                    st.in_flight += 1;
                    st.last_used = Instant::now();
                    return Ok(ModelGuard {
                        id,
                        slots: self.slots.clone(),
                        engine: eng.clone_handle(),
                    });
                }
            }
        }

        // Slow path: serialize loads
        let _load_guard = self.load_lock.lock().await;
        let cfg = self.config.read().await.clone();
        let entry = cfg.model(id);
        if !entry.enabled {
            return Err(format!("model '{id}' is disabled"));
        }

        // Re-check under load lock
        let old_to_drop: Option<LoadedEngine> = {
            let mut map = self.slots.lock().unwrap();
            let st = map.get_mut(&id).unwrap();
            if st.loaded_profile == Some(entry.profile) {
                if let Some(ref eng) = st.loaded {
                    st.in_flight += 1;
                    st.last_used = Instant::now();
                    return Ok(ModelGuard {
                        id,
                        slots: self.slots.clone(),
                        engine: eng.clone_handle(),
                    });
                }
            }
            st.loading = true;
            st.loaded_profile = None;
            st.loaded.take()
        };
        if let Some(old) = old_to_drop {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }

        let dir = cfg.model_dir(id);
        let cat = catalog_entry(id, entry.profile);
        if !is_downloaded(&dir, &cat) {
            tracing::info!("Model {id} ({}) missing locally; auto-downloading from {}", entry.profile.as_str(), cat.hf_repo);
            if let Err(e) = self.downloads.download_model(id, entry.profile, dir.clone()).await {
                let mut map = self.slots.lock().unwrap();
                let st = map.get_mut(&id).unwrap();
                st.loading = false;
                st.last_error = Some(e.clone());
                return Err(e);
            }
        }

        self.enforce_gtt_budget(id, cat.est_gtt_gib, &cfg).await;

        let voices_dir = PathBuf::from(&cfg.server.voices_dir);
        let data_dir = PathBuf::from(&cfg.server.data_dir);
        let limits = entry.limits.clone();
        let profile = entry.profile;
        let load_res = tokio::task::spawn_blocking(move || -> Result<LoadedEngine, String> {
            match id {
                ModelId::Sam31 => {
                    let vision_file = match profile {
                        QuantProfile::Ms => "sam3.1_vision_w4a4_convrot.safetensors",
                        QuantProfile::Hp => "sam3.1_vision_hybrid_w4a4_fp16global.safetensors",
                    };
                    let enable_pcs = limits.enable_pcs.unwrap_or(true);
                    let max_sessions = limits.max_sessions.unwrap_or(4);
                    let rt = SamRuntime::load(&dir, vision_file, enable_pcs, max_sessions)?;
                    Ok(LoadedEngine::Sam31(Arc::new(Mutex::new(rt))))
                }
                ModelId::Breeze2 => {
                    let tok_path = dir.join("tokenizer.json");
                    let tokenizer = Tokenizer::from_file(&tok_path)
                        .map_err(|e| format!("breeze tokenizer {}: {e}", tok_path.display()))?;
                    let voices = VoiceStore::load_dir(&voices_dir);
                    let engine = BreezeEngine::load(&dir)?;
                    Ok(LoadedEngine::Breeze2(Arc::new(StdMutex::new(LoadedBreeze {
                        engine,
                        tokenizer,
                        voices,
                    }))))
                }
                ModelId::Ace => {
                    let steps = limits.default_steps.map(|v| v as i32);
                    let pipe = AcePipeline::load_with_steps(&dir, steps)?;
                    Ok(LoadedEngine::Ace(Arc::new(StdMutex::new(pipe))))
                }
                ModelId::Yue2 => {
                    let steps = limits.default_steps.map(|v| v as i32);
                    let max_ctx = limits.max_ctx;
                    let pipe = Yue2Pipeline::load_with_opts(&dir, steps, max_ctx)?;
                    Ok(LoadedEngine::Yue2(Arc::new(StdMutex::new(pipe))))
                }
                ModelId::Sfx => {
                    let steps = limits.default_steps;
                    let tune_cache = data_dir.join("cache").join("sfx-gemm-tune.bin");
                    let pipe = SfxPipeline::load(&dir, steps, Some(&tune_cache))?;
                    Ok(LoadedEngine::Sfx(Arc::new(StdMutex::new(pipe))))
                }
                ModelId::Ditto => {
                    let bundled_tune = dir.join("ditto_tune.bin");
                    let cache_tune = data_dir.join("cache").join("ditto-gemm-tune.bin");
                    let tune_path = if cache_tune.is_file() {
                        cache_tune
                    } else if bundled_tune.is_file() {
                        bundled_tune
                    } else {
                        cache_tune
                    };
                    let engine = DittoEngine::load_with_tune(&dir, &dir, Some(&tune_path))?;
                    Ok(LoadedEngine::Ditto(Arc::new(engine)))
                }
                ModelId::Dory2 | ModelId::Dory2Abliterated => {
                    let pipe = Dory2Pipeline::load(
                        &dir,
                        limits.max_ctx,
                        limits.default_loops,
                        limits.kv_cache_mode.as_deref(),
                    )?;
                    Ok(LoadedEngine::Dory2(Arc::new(StdMutex::new(pipe))))
                }
            }
        })
        .await
        .map_err(|e| format!("load task panic: {e}"))?;

        let mut map = self.slots.lock().unwrap();
        let st = map.get_mut(&id).unwrap();
        st.loading = false;
        match load_res {
            Ok(eng) => {
                let handle = eng.clone_handle();
                st.loaded = Some(eng);
                st.loaded_profile = Some(profile);
                st.last_error = None;
                st.in_flight += 1;
                st.last_used = Instant::now();
                tracing::info!("Loaded model {id} ({}) into GPU", profile.as_str());
                Ok(ModelGuard {
                    id,
                    slots: self.slots.clone(),
                    engine: handle,
                })
            }
            Err(e) => {
                st.last_error = Some(e.clone());
                Err(e)
            }
        }
    }

    pub async fn status_views(&self) -> Vec<ModelStatusView> {
        let cfg = self.config.read().await.clone();
        let map = self.slots.lock().unwrap();
        ModelId::ALL
            .iter()
            .map(|&id| {
                let entry = cfg.model(id);
                let cat = catalog_entry(id, entry.profile);
                let dir = cfg.model_dir(id);
                let st = map.get(&id).unwrap();
                ModelStatusView {
                    id,
                    display_name: cat.display_name,
                    category: cat.category,
                    description: cat.description,
                    hf_repo: cat.hf_repo,
                    est_disk_gib: cat.est_disk_gib,
                    est_gtt_gib: cat.est_gtt_gib,
                    enabled: entry.enabled,
                    profile: entry.profile,
                    residency: entry.residency,
                    evict_after_sec: cfg.effective_evict_after_sec(id),
                    evict_override: entry.evict_after_sec,
                    downloaded: is_downloaded(&dir, &cat),
                    loaded: st.loaded.is_some(),
                    loading: st.loading,
                    in_flight: st.in_flight,
                    idle_sec: if st.loaded.is_some() && st.in_flight == 0 {
                        Some(st.last_used.elapsed().as_secs())
                    } else {
                        None
                    },
                    last_error: st.last_error.clone(),
                    download: self.downloads.snapshot(id),
                }
            })
            .collect()
    }
}
