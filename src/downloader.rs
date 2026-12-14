use crate::catalog::{catalog_entry, is_downloaded};
use crate::config::{ModelId, QuantProfile};
use futures_util::StreamExt;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub model: ModelId,
    pub profile: QuantProfile,
    pub hf_repo: String,
    pub state: String, // "downloading" | "completed" | "failed"
    pub current_file: String,
    pub files_done: usize,
    pub files_total: usize,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub error: Option<String>,
}

#[derive(Clone, Default)]
pub struct DownloadTracker {
    inner: Arc<Mutex<HashMap<ModelId, DownloadProgress>>>,
}

impl DownloadTracker {
    pub fn snapshot(&self, id: ModelId) -> Option<DownloadProgress> {
        self.inner.lock().unwrap().get(&id).cloned()
    }

    pub fn is_active(&self, id: ModelId) -> bool {
        self.inner
            .lock()
            .unwrap()
            .get(&id)
            .map(|p| p.state == "downloading")
            .unwrap_or(false)
    }

    fn update(&self, prog: DownloadProgress) {
        self.inner.lock().unwrap().insert(prog.model, prog);
    }

    pub async fn download_model(
        &self,
        id: ModelId,
        profile: QuantProfile,
        dest_dir: PathBuf,
    ) -> Result<(), String> {
        let entry = catalog_entry(id, profile);
        if is_downloaded(&dest_dir, &entry) {
            self.update(DownloadProgress {
                model: id,
                profile,
                hf_repo: entry.hf_repo.to_string(),
                state: "completed".to_string(),
                current_file: String::new(),
                files_done: entry.required_files.len(),
                files_total: entry.required_files.len(),
                bytes_done: 0,
                bytes_total: 0,
                error: None,
            });
            return Ok(());
        }

        if self.is_active(id) {
            return Err(format!("download already in progress for {id}"));
        }

        tokio::fs::create_dir_all(&dest_dir)
            .await
            .map_err(|e| format!("mkdir {}: {e}", dest_dir.display()))?;

        let client = reqwest::Client::builder()
            .user_agent("braid-halo/0.1")
            .build()
            .map_err(|e| format!("http client: {e}"))?;

        let hf_token = std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let total_files = entry.required_files.len();
        let mut prog = DownloadProgress {
            model: id,
            profile,
            hf_repo: entry.hf_repo.to_string(),
            state: "downloading".to_string(),
            current_file: String::new(),
            files_done: 0,
            files_total: total_files,
            bytes_done: 0,
            bytes_total: 0,
            error: None,
        };
        self.update(prog.clone());

        let base_url = format!("https://huggingface.co/{}/resolve/main", entry.hf_repo);

        for (idx, rel) in entry.required_files.iter().enumerate() {
            let final_path = dest_dir.join(rel);
            if final_path.is_file() {
                prog.files_done = idx + 1;
                self.update(prog.clone());
                continue;
            }
            if let Some(parent) = final_path.parent() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }

            prog.current_file = (*rel).to_string();
            self.update(prog.clone());

            let url = format!("{base_url}/{rel}");
            let mut req = client.get(&url);
            if let Some(ref tok) = hf_token {
                req = req.bearer_auth(tok);
            }

            let resp = match req.send().await {
                Ok(r) if r.status().is_success() => r,
                Ok(r) => {
                    let msg = format!("HF HTTP {} for {url}", r.status());
                    prog.state = "failed".to_string();
                    prog.error = Some(msg.clone());
                    self.update(prog);
                    return Err(msg);
                }
                Err(e) => {
                    let msg = format!("HF request failed for {url}: {e}");
                    prog.state = "failed".to_string();
                    prog.error = Some(msg.clone());
                    self.update(prog);
                    return Err(msg);
                }
            };

            if let Some(cl) = resp.content_length() {
                prog.bytes_total += cl;
                self.update(prog.clone());
            }

            let part_path = final_path.with_extension("part");
            let mut file = tokio::fs::File::create(&part_path)
                .await
                .map_err(|e| format!("create {}: {e}", part_path.display()))?;

            let mut stream = resp.bytes_stream();
            let mut since_update: u64 = 0;
            while let Some(chunk) = stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tokio::fs::remove_file(&part_path).await;
                        let msg = format!("stream error on {rel}: {e}");
                        prog.state = "failed".to_string();
                        prog.error = Some(msg.clone());
                        self.update(prog);
                        return Err(msg);
                    }
                };
                if let Err(e) = file.write_all(&bytes).await {
                    let _ = tokio::fs::remove_file(&part_path).await;
                    let msg = format!("write error on {rel}: {e}");
                    prog.state = "failed".to_string();
                    prog.error = Some(msg.clone());
                    self.update(prog);
                    return Err(msg);
                }
                prog.bytes_done += bytes.len() as u64;
                since_update += bytes.len() as u64;
                if since_update >= 4 * 1024 * 1024 {
                    since_update = 0;
                    self.update(prog.clone());
                }
            }
            file.flush().await.map_err(|e| format!("flush {rel}: {e}"))?;
            drop(file);
            tokio::fs::rename(&part_path, &final_path)
                .await
                .map_err(|e| format!("rename {rel}: {e}"))?;

            prog.files_done = idx + 1;
            self.update(prog.clone());
            tracing::info!("Downloaded {}/{} ({})", entry.hf_repo, rel, prog.files_done);
        }

        prog.state = "completed".to_string();
        prog.current_file.clear();
        self.update(prog);
        Ok(())
    }
}
