use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelId {
    Sam31,
    Breeze2,
    Ace,
    Yue2,
    Sfx,
    Ditto,
    Dory2,
    /// Dory 2.0 with refusals removed; same engine, separate weights.
    #[serde(rename = "dory2-abliterated")]
    Dory2Abliterated,
}

impl ModelId {
    pub const ALL: [ModelId; 8] = [
        ModelId::Sam31,
        ModelId::Breeze2,
        ModelId::Ace,
        ModelId::Yue2,
        ModelId::Sfx,
        ModelId::Ditto,
        ModelId::Dory2,
        ModelId::Dory2Abliterated,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            ModelId::Sam31 => "sam31",
            ModelId::Breeze2 => "breeze2",
            ModelId::Ace => "ace",
            ModelId::Yue2 => "yue2",
            ModelId::Sfx => "sfx",
            ModelId::Ditto => "ditto",
            ModelId::Dory2 => "dory2",
            ModelId::Dory2Abliterated => "dory2-abliterated",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sam31" | "sam3.1" | "sam" => Some(ModelId::Sam31),
            "breeze2" | "breeze" | "breeze-tts-2" | "refm4-breeze-mixed" | "breeze-design" => {
                Some(ModelId::Breeze2)
            }
            "ace" | "ace-music" | "ace-music-v1-flash" | "ace-ms" | "ace-hp" => Some(ModelId::Ace),
            "yue2" | "yue2-3b" | "yue2-ms" | "yue2-hp" => Some(ModelId::Yue2),
            "sfx" | "sa3" | "sound-effects" | "stable-audio-3-small-sfx" => Some(ModelId::Sfx),
            "ditto" | "ditto-talkinghead" | "avatar" => Some(ModelId::Ditto),
            "dory2" | "dory2.0" | "dory2-4b" | "dory" | "nvidia-nemotron-labs-dory2.0-4b" => {
                Some(ModelId::Dory2)
            }
            "dory2-abliterated" | "dory-abliterated" | "dory2-uncensored" => {
                Some(ModelId::Dory2Abliterated)
            }
            _ => None,
        }
    }

    pub fn is_high_priority(&self) -> bool {
        matches!(
            self,
            ModelId::Sam31
                | ModelId::Breeze2
                | ModelId::Sfx
                | ModelId::Dory2
                | ModelId::Dory2Abliterated
        )
    }
}

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantProfile {
    /// Max-Speed (U4A16 / W4A4 ConvRot) — default for Strix Halo
    Ms,
    /// High-Precision (W8A16 / Hybrid FP16)
    Hp,
}

impl Default for QuantProfile {
    fn default() -> Self {
        QuantProfile::Ms
    }
}

impl QuantProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuantProfile::Ms => "ms",
            QuantProfile::Hp => "hp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Residency {
    /// Loaded at startup and kept resident (never auto-evicted)
    Hot,
    /// Loaded on demand and evicted after idle timeout
    Cold,
}

impl Default for Residency {
    fn default() -> Self {
        Residency::Cold
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub data_dir: String,
    pub voices_dir: String,
    /// Optional bearer token (also overridable via BRAID_API_TOKEN / BRAID_API_TOKEN_FILE)
    pub api_token: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8000,
            data_dir: "/data".to_string(),
            voices_dir: "/data/voices".to_string(),
            api_token: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedulerConfig {
    /// Number of simultaneous active GPU render slots (1 recommended for lowest peak GTT; 2+ allows overlap)
    pub max_concurrent_slots: usize,
    /// Maximum number of queued jobs waiting for a slot
    pub max_queued_jobs: usize,
    /// Global idle timeout before evicting cold models (seconds)
    pub default_evict_after_sec: u64,
    /// Optional GTT budget (GiB); when loading a cold model would exceed this, LRU idle cold models are evicted first
    pub gtt_budget_gib: Option<f64>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_concurrent_slots: 1,
            max_queued_jobs: 16,
            default_evict_after_sec: 300,
            gtt_budget_gib: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelLimits {
    /// Max generation duration in seconds (Breeze TTS, ACE Music, YuE2)
    pub max_duration_sec: Option<f64>,
    /// Max input characters (Breeze TTS)
    pub max_chars: Option<usize>,
    /// Max concurrent image sessions (SAM 3.1)
    pub max_sessions: Option<usize>,
    /// Enable open-vocabulary PCS text detection (SAM 3.1)
    pub enable_pcs: Option<bool>,
    /// Default diffusion / NAR steps (ACE DiT or YuE2 NAR)
    pub default_steps: Option<usize>,
    /// Max AR context tokens (YuE2, Dory 2.0)
    pub max_ctx: Option<i32>,
    /// Default recurrent loop budget (1..4) for Dory 2.0
    pub default_loops: Option<i32>,
    /// KV cache mode ("last_loop" | "per_loop") for Dory 2.0
    pub kv_cache_mode: Option<String>,
}

impl Default for ModelLimits {
    fn default() -> Self {
        Self {
            max_duration_sec: None,
            max_chars: None,
            max_sessions: None,
            enable_pcs: None,
            default_steps: None,
            max_ctx: None,
            default_loops: None,
            kv_cache_mode: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelEntryConfig {
    pub enabled: bool,
    pub profile: QuantProfile,
    pub residency: Residency,
    /// Optional per-model eviction override (seconds); falls back to scheduler.default_evict_after_sec
    pub evict_after_sec: Option<u64>,
    /// Optional local directory override (if user pre-mounted weights instead of HF auto-download)
    pub local_dir: Option<String>,
    pub limits: ModelLimits,
}

impl Default for ModelEntryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            profile: QuantProfile::Ms,
            residency: Residency::Cold,
            evict_after_sec: None,
            local_dir: None,
            limits: ModelLimits::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BraidConfig {
    pub server: ServerConfig,
    pub scheduler: SchedulerConfig,
    pub models: BTreeMap<String, ModelEntryConfig>,
}

impl Default for BraidConfig {
    fn default() -> Self {
        let mut models = BTreeMap::new();
        models.insert(
            "sam31".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Hot,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_sessions: Some(4),
                    enable_pcs: Some(true),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "breeze2".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Hot,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_duration_sec: Some(120.0),
                    max_chars: Some(4000),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "ace".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Cold,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_duration_sec: Some(240.0),
                    default_steps: Some(9),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "yue2".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Cold,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_duration_sec: Some(240.0),
                    default_steps: Some(8),
                    max_ctx: Some(8192),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "sfx".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Cold,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_duration_sec: Some(20.0),
                    max_chars: Some(2000),
                    default_steps: Some(8),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "ditto".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Cold,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_duration_sec: Some(120.0),
                    max_sessions: Some(4),
                    default_steps: Some(50),
                    ..Default::default()
                },
            },
        );
        models.insert(
            "dory2".to_string(),
            ModelEntryConfig {
                enabled: false,
                profile: QuantProfile::Ms,
                residency: Residency::Cold,
                evict_after_sec: None,
                local_dir: None,
                limits: ModelLimits {
                    max_ctx: Some(32768),
                    default_loops: Some(2),
                    kv_cache_mode: Some("last_loop".to_string()),
                    ..Default::default()
                },
            },
        );
        let dory2 = models["dory2"].clone();
        models.insert("dory2-abliterated".to_string(), dory2);
        Self {
            server: ServerConfig::default(),
            scheduler: SchedulerConfig::default(),
            models,
        }
    }
}

impl BraidConfig {
    pub fn ensure_all_models(&mut self) {
        let defaults = BraidConfig::default();
        for (k, v) in defaults.models {
            self.models.entry(k).or_insert(v);
        }
        if self.scheduler.max_concurrent_slots == 0 {
            self.scheduler.max_concurrent_slots = 1;
        }
        if self.scheduler.max_queued_jobs == 0 {
            self.scheduler.max_queued_jobs = 16;
        }
    }

    pub fn model(&self, id: ModelId) -> ModelEntryConfig {
        self.models
            .get(id.as_str())
            .cloned()
            .unwrap_or_default()
    }

    pub fn effective_evict_after_sec(&self, id: ModelId) -> u64 {
        self.model(id)
            .evict_after_sec
            .unwrap_or(self.scheduler.default_evict_after_sec)
    }

    pub fn model_dir(&self, id: ModelId) -> PathBuf {
        let entry = self.model(id);
        if let Some(ref custom) = entry.local_dir {
            if !custom.trim().is_empty() {
                return PathBuf::from(custom);
            }
        }
        Path::new(&self.server.data_dir)
            .join("models")
            .join(format!("{}-{}", id.as_str(), entry.profile.as_str()))
    }

    pub fn load_or_create(path: &Path) -> Result<Self, String> {
        let mut cfg = if path.is_file() {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
            toml::from_str::<BraidConfig>(&text)
                .map_err(|e| format!("failed parsing {}: {e}", path.display()))?
        } else {
            let def = BraidConfig::default();
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = def.save(path);
            def
        };
        cfg.ensure_all_models();
        // Env overrides for container convenience
        if let Ok(p) = std::env::var("BRAID_PORT").or_else(|_| std::env::var("HALO_PORT")) {
            if let Ok(port) = p.parse::<u16>() {
                cfg.server.port = port;
            }
        }
        if let Ok(d) = std::env::var("BRAID_DATA_DIR") {
            if !d.trim().is_empty() {
                cfg.server.data_dir = d;
            }
        }
        if let Ok(v) = std::env::var("BRAID_VOICES_DIR") {
            if !v.trim().is_empty() {
                cfg.server.voices_dir = v;
            }
        }
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
        let content = toml::to_string_pretty(self)
            .map_err(|e| format!("failed serializing config: {e}"))?;
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, content)
            .map_err(|e| format!("failed writing {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("failed renaming config: {e}"))?;
        Ok(())
    }

    pub fn resolved_api_token(&self) -> Option<String> {
        if let Ok(path) = std::env::var("BRAID_API_TOKEN_FILE") {
            if let Ok(t) = std::fs::read_to_string(&path) {
                let s = t.trim().to_string();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
        if let Ok(t) = std::env::var("BRAID_API_TOKEN") {
            let s = t.trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        self.server
            .api_token
            .as_ref()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Copy that is safe to send to a client: the bearer token never leaves the server.
    pub fn redacted(&self) -> Self {
        let mut c = self.clone();
        c.server.api_token = None;
        c
    }

    /// Token to store after a client PUT. Clients never receive the token, so they cannot echo it back:
    /// `None` keeps the stored one, a blank string clears it, anything else replaces it.
    /// When the token is locked by env, the stored value is always kept.
    pub fn merge_token(stored: Option<String>, env_managed: bool, incoming: Option<&str>) -> Option<String> {
        if env_managed {
            return stored;
        }
        match incoming.map(str::trim) {
            None => stored,
            Some("") => None,
            Some(t) => Some(t.to_string()),
        }
    }

    /// True if a non-empty token is stored in braid.toml (says nothing about env-managed tokens).
    pub fn file_token_set(&self) -> bool {
        self.server
            .api_token
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    /// True if the active bearer token is locked by env (`BRAID_API_TOKEN` / `BRAID_API_TOKEN_FILE`)
    pub fn token_managed_by_env(&self) -> bool {
        if let Ok(path) = std::env::var("BRAID_API_TOKEN_FILE") {
            if let Ok(t) = std::fs::read_to_string(&path) {
                if !t.trim().is_empty() {
                    return true;
                }
            }
        }
        if let Ok(t) = std::env::var("BRAID_API_TOKEN") {
            if !t.trim().is_empty() {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod token_tests {
    use super::*;

    fn s(v: &str) -> Option<String> {
        Some(v.to_string())
    }

    #[test]
    fn redacted_drops_only_the_token() {
        let mut c = BraidConfig::default();
        c.server.api_token = s("secret");
        c.scheduler.max_queued_jobs = 7;
        let r = c.redacted();
        assert_eq!(r.server.api_token, None);
        assert_eq!(r.scheduler.max_queued_jobs, 7);
        assert_eq!(r.server.port, c.server.port);
        assert_eq!(c.server.api_token, s("secret")); // original untouched
        let json = serde_json::to_string(&r).unwrap();
        assert!(!json.contains("secret"));
    }

    #[test]
    fn file_token_set_ignores_blank() {
        let mut c = BraidConfig::default();
        assert!(!c.file_token_set());
        c.server.api_token = s("  ");
        assert!(!c.file_token_set());
        c.server.api_token = s("abc");
        assert!(c.file_token_set());
    }

    #[test]
    fn merge_token_rules() {
        // missing keeps stored
        assert_eq!(BraidConfig::merge_token(s("old"), false, None), s("old"));
        assert_eq!(BraidConfig::merge_token(None, false, None), None);
        // blank clears
        assert_eq!(BraidConfig::merge_token(s("old"), false, Some("")), None);
        assert_eq!(BraidConfig::merge_token(s("old"), false, Some("   ")), None);
        // value replaces (trimmed)
        assert_eq!(BraidConfig::merge_token(s("old"), false, Some(" new ")), s("new"));
        assert_eq!(BraidConfig::merge_token(None, false, Some("new")), s("new"));
        // env-managed: client can neither set nor clear
        assert_eq!(BraidConfig::merge_token(s("old"), true, Some("new")), s("old"));
        assert_eq!(BraidConfig::merge_token(s("old"), true, Some("")), s("old"));
        assert_eq!(BraidConfig::merge_token(None, true, Some("new")), None);
    }
}
