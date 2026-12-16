use super::ffi::{
    set_tune_cache, Hubert, Lmdm, Renderer, HUBERT_HIDDEN, HUBERT_IN_SAMPLES, HUBERT_MAX_BATCH,
    HUBERT_OUT_TOKENS, LMDM_AUDIO_DIM, LMDM_FRAMES, LMDM_MOTION_DIM, OUT_RGB_ELEMS,
};
use super::prep::{self, PortraitPrep, SourceComposition};
use super::rng;
use super::safetensors::SafetensorsFile;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

const LIP_KEYPOINTS: [usize; 6] = [6, 12, 14, 17, 19, 20];

#[derive(Clone, Deserialize)]
pub struct DittoConfig {
    pub sampling_steps: usize,
    pub guidance_scale: f32,
    pub eye_first_frame: bool,
    pub fix_condition_interval: usize,
    pub fix_condition_range: [usize; 2],
    pub overlap: usize,
    pub blink_frames: usize,
    pub delta_pitch: f32,
    pub crop_scale: f32,
    pub crop_vy_ratio: f32,
}

impl DittoConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let s = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        serde_json::from_str(&s).map_err(|e| format!("bad JSON {}: {e}", path.display()))
    }
}

#[derive(Clone)]
pub struct LmdmConditioning {
    pub emotion_cond: Vec<f32>,     // [rows * 8]
    pub shape_cond: Vec<f32>,       // [63]
    pub eye_open_cond: Vec<f32>,    // [rows * 2]
    pub eye_ball_cond: Vec<f32>,    // [rows * 6]
    pub clip_bounds: Vec<f32>,      // [4 * 265]
    pub reference_motion: Vec<f32>, // [265]
    pub blink_delta: Vec<f32>,      // [blink_frames * 63]
}

impl LmdmConditioning {
    pub fn load(lmdm_st_path: &Path, blink_frames: usize) -> Result<Self, String> {
        let st = SafetensorsFile::open(lmdm_st_path)?;
        let _ = st.shape("lmdm/conditioning.emotion")?;
        let blink_delta = if blink_frames > 0 {
            st.tensor_f32("lmdm/conditioning.eye_delta")?
        } else {
            Vec::new()
        };
        Ok(Self {
            emotion_cond: st.tensor_f32("lmdm/conditioning.emotion")?,
            shape_cond: st.tensor_f32("lmdm/conditioning.shape")?,
            eye_open_cond: st.tensor_f32("lmdm/conditioning.eye_open")?,
            eye_ball_cond: st.tensor_f32("lmdm/conditioning.eye_ball")?,
            clip_bounds: st.tensor_f32("lmdm/conditioning.clip_bounds")?,
            reference_motion: st.tensor_f32("lmdm/conditioning.initial")?,
            blink_delta,
        })
    }
}

pub struct MotionEngines {
    pub lmdm: Lmdm,
    pub hubert: Hubert,
    pub audio_mean: f32,
    pub audio_std: f32,
    pub step_noise_cache: Mutex<HashMap<(usize, u64), Arc<Vec<f32>>>>,
}

impl MotionEngines {
    /// Returns the concatenated DDIM step noise for `(steps, seed)`,
    /// generating and caching it in parallel on the first request.
    pub fn get_or_init_step_noise(&self, steps: usize, seed: u64) -> Arc<Vec<f32>> {
        let key = (steps, seed);
        {
            let cache = self.step_noise_cache.lock().unwrap();
            if let Some(cached) = cache.get(&key) {
                return Arc::clone(cached);
            }
        }
        let chunk_elems = LMDM_FRAMES * LMDM_MOTION_DIM;
        let num_chunks = steps.saturating_sub(1);
        let chunks = rng::generate_torch_cuda_tensor_iterator_randn_chunks(
            chunk_elems,
            num_chunks,
            seed,
            0,
        );
        let mut flat = Vec::with_capacity(num_chunks * chunk_elems);
        for chunk in chunks {
            flat.extend_from_slice(&chunk);
        }
        let arc = Arc::new(flat);
        let mut cache = self.step_noise_cache.lock().unwrap();
        let entry = cache.entry(key).or_insert_with(|| Arc::clone(&arc));
        Arc::clone(entry)
    }
}

#[derive(Clone)]
pub struct PortraitSession {
    pub id: String,
    pub width: usize,
    pub height: usize,
    pub appearance: Vec<f32>,
    pub source_motion: [Vec<f32>; 7],
    pub source_kp: Vec<f32>,
    pub composition: SourceComposition,
}

#[derive(Clone, Copy)]
pub struct RenderOptions {
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub quality: u8,
    pub relative_motion: bool,
    pub drive_eyes: bool,
    pub fade_in_frames: usize,
    pub fade_out_frames: usize,
}

impl RenderOptions {
    pub fn from_config(cfg: &DittoConfig) -> Self {
        Self {
            steps: cfg.sampling_steps,
            guidance: cfg.guidance_scale,
            seed: 2026,
            quality: 85,
            relative_motion: true,
            drive_eyes: true,
            fade_in_frames: 0,
            fade_out_frames: 0,
        }
    }
}

pub fn head_pose_degrees(bins: &[f32]) -> f32 {
    if bins.len() == 1 {
        return bins[0];
    }
    let max_v = bins.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    let mut weighted = 0.0f32;
    for (i, &b) in bins.iter().enumerate() {
        let w = (b - max_v).exp();
        total += w;
        weighted += w * (i as f32);
    }
    weighted / total * 3.0 - 97.5
}

pub fn transform_keypoints(info: &[Vec<f32>; 7]) -> Vec<f32> {
    let mut angles = [0.0f32; 3];
    for axis in 0..3 {
        angles[axis] = head_pose_degrees(&info[axis]) * (std::f32::consts::PI / 180.0);
    }
    let (cx, sx) = (angles[0].cos(), angles[0].sin());
    let (cy, sy) = (angles[1].cos(), angles[1].sin());
    let (cz, sz) = (angles[2].cos(), angles[2].sin());
    let rot = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ];
    let mut points = vec![0.0f32; 63];
    for pt in 0..21 {
        for axis in 0..3 {
            let mut val = 0.0f32;
            for k in 0..3 {
                val += info[6][pt * 3 + k] * rot[axis][k];
            }
            points[pt * 3 + axis] = (val + info[4][pt * 3 + axis]) * info[5][0]
                + if axis < 2 { info[3][axis] } else { 0.0 };
        }
    }
    points
}

pub struct DittoEngine {
    pub renderer: Arc<Mutex<Renderer>>,
    pub motion: Arc<Mutex<MotionEngines>>,
    pub prep: PortraitPrep,
    pub cfg: DittoConfig,
    pub cond: LmdmConditioning,
}

impl DittoEngine {
    pub fn load_with_tune(
        models_dir: &Path,
        configs_dir: &Path,
        tune_cache: Option<&Path>,
    ) -> Result<Self, String> {
        if let Some(p) = tune_cache {
            set_tune_cache(p.to_str());
        } else {
            let bundled = models_dir.join("ditto_tune.bin");
            if bundled.is_file() {
                set_tune_cache(bundled.to_str());
            }
        }
        Self::load(models_dir, configs_dir)
    }

    pub fn load(models_dir: &Path, configs_dir: &Path) -> Result<Self, String> {
        let cfg = DittoConfig::load(&configs_dir.join("config.json"))?;
        let cond = LmdmConditioning::load(
            &models_dir.join("ditto_lmdm.safetensors"),
            cfg.blink_frames,
        )?;
        let prep = PortraitPrep::load(models_dir, configs_dir)?;
        let hubert = Hubert::create(
            models_dir
                .join("ditto_hubert.safetensors")
                .to_str()
                .ok_or("bad path")?,
        )?;
        let lmdm = Lmdm::create(
            models_dir
                .join("ditto_lmdm.safetensors")
                .to_str()
                .ok_or("bad path")?,
        )?;
        // Load renderer last so its hot weights + scratch occupy the newest UMA VRAM slots
        // and are never LRU-evicted into GTT by HuBERT/LMDM allocations.
        let mut renderer = Renderer::create(
            models_dir
                .join("ditto_renderer.safetensors")
                .to_str()
                .ok_or("bad path")?,
        )?;
        // Pre-warm and capture the U8 HIP graph once at engine load so Frame 0/1 have zero cold-start lag.
        if std::env::var("DITTO_NO_LOAD_WARMUP").is_err() {
            let _ = renderer.warmup_u8();
        }
        let (audio_mean, audio_std) = hubert.input_norm();
        let motion_engines = MotionEngines {
            lmdm,
            hubert,
            audio_mean,
            audio_std,
            step_noise_cache: Mutex::new(HashMap::new()),
        };
        let default_opts = RenderOptions::from_config(&cfg);
        let _ = motion_engines.get_or_init_step_noise(default_opts.steps, default_opts.seed);
        Ok(Self {
            renderer: Arc::new(Mutex::new(renderer)),
            motion: Arc::new(Mutex::new(motion_engines)),
            prep,
            cfg,
            cond,
        })
    }

    pub fn prepare_session(&self, id: String, image_bytes: &[u8]) -> Result<(PortraitSession, f64), String> {
        let t0 = Instant::now();
        let mut r = self.renderer.lock().map_err(|_| "renderer lock poisoned")?;
        let prepared = self.prep.prepare_image_bytes(
            image_bytes,
            &mut r,
            self.cfg.crop_scale,
            self.cfg.crop_vy_ratio,
        )?;
        let source_motion = r.extract_motion(&prepared.crop_3x256x256)?;
        let appearance = r.extract_appearance(&prepared.crop_3x256x256)?;
        drop(r);
        let source_kp = transform_keypoints(&source_motion);
        let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let session = PortraitSession {
            id,
            width: prepared.composition.width,
            height: prepared.composition.height,
            appearance,
            source_motion,
            source_kp,
            composition: prepared.composition,
        };
        Ok((session, prep_ms))
    }

    pub fn run_overlapped_pipeline_with_tap<F, T>(
        &self,
        session: &PortraitSession,
        pcm_16k: &[f32],
        opts: &RenderOptions,
        encode_jpeg: bool,
        rgb_tap: Option<Arc<T>>,
        on_frame: F,
    ) -> Result<(f64, usize, f64, f64), String>
    where
        F: FnMut(usize, Vec<u8>) -> Result<(), String>,
        T: Fn(usize, &[u8]) -> Result<(), String> + Send + Sync + 'static + ?Sized,
    {
        let overlap_motion = std::env::var("DITTO_NO_OVERLAP_MOTION").is_err();
        if !overlap_motion {
            let mut streamer = MotionStreamer::new(self.cfg.clone(), self.cond.clone(), *opts);
            let t_motion = Instant::now();
            let poses = {
                let mut motion = self.motion.lock().map_err(|_| "motion lock poisoned")?;
                streamer.push_audio(&mut motion, pcm_16k, true)?
            };
            let motion_ms = t_motion.elapsed().as_secs_f64() * 1000.0;
            let total_frames = streamer.total_frames_for_received();

            let mut ren = FrameRendererState::new();
            let (neural_ms, host_ms) = ren.render_poses_with_tap(
                self,
                session,
                &poses,
                opts,
                total_frames,
                encode_jpeg,
                rgb_tap,
                on_frame,
            )?;
            return Ok((motion_ms, total_frames, neural_ms, host_ms));
        }

        // True motion <-> render overlap under GTT-first allocation:
        // Producer thread runs HuBERT+LMDM window-by-window and streams ready poses to renderer.
        let total_frames = (pcm_16k.len() + 639) / 640;
        let (tx_poses, rx_poses) = mpsc::channel::<(Vec<f32>, Option<usize>)>();
        let motion_arc = self.motion.clone();
        let cfg = self.cfg.clone();
        let cond = self.cond.clone();
        let opts_c = *opts;
        let pcm_vec = pcm_16k.to_vec();

        let motion_handle = std::thread::spawn(move || -> Result<f64, String> {
            let t0 = Instant::now();
            let mut streamer = MotionStreamer::new(cfg, cond, opts_c);
            let mut motion = motion_arc.lock().map_err(|_| "motion lock poisoned")?;
            streamer.push_audio_streaming(&mut motion, &pcm_vec, true, |poses| {
                tx_poses
                    .send((poses, Some(total_frames)))
                    .map_err(|_| "render pose channel closed".to_string())
            })?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        });

        let mut ren = FrameRendererState::new();
        let ren_res = ren.render_pose_stream_with_tap(
            &self.renderer,
            &self.cond,
            &self.cfg,
            session,
            opts,
            rx_poses,
            encode_jpeg,
            rgb_tap,
            on_frame,
        );
        let motion_ms = motion_handle
            .join()
            .map_err(|_| "motion thread panicked".to_string())??;
        let (neural_ms, host_ms) = ren_res?;
        Ok((motion_ms, total_frames, neural_ms, host_ms))
    }
}

pub struct MotionStreamer {
    audio_buffer: Vec<f32>,
    conditioning_buffer: Vec<f32>,
    motion_buffer: Vec<f32>,
    initial_motion: Vec<f32>,
    step_noise: Option<Arc<Vec<f32>>>,
    noise_offset: u64,
    received_samples: usize,
    encoded_frames: usize,
    window_start_frame: usize,
    motion_base_frame: usize,
    emitted_frames: usize,
    sampled_windows: usize,
    cfg: DittoConfig,
    cond: LmdmConditioning,
    opts: RenderOptions,
}

impl MotionStreamer {
    pub fn new(cfg: DittoConfig, cond: LmdmConditioning, opts: RenderOptions) -> Self {
        let chunk_elems = LMDM_FRAMES * LMDM_MOTION_DIM;
        let num_chunks = opts.steps.saturating_sub(1);
        let off = (num_chunks as u64) * rng::tensor_iterator_offset_blocks(chunk_elems);
        Self {
            audio_buffer: vec![0.0f32; 2000],
            conditioning_buffer: Vec::new(),
            motion_buffer: Vec::new(),
            initial_motion: cond.reference_motion.clone(),
            step_noise: None,
            noise_offset: off,
            received_samples: 0,
            encoded_frames: 0,
            window_start_frame: 0,
            motion_base_frame: 0,
            emitted_frames: 0,
            sampled_windows: 0,
            cfg,
            cond,
            opts,
        }
    }

    fn smooth_motion(&mut self, start: usize, end: usize) {
        let original = self.motion_buffer.clone();
        let len = self.motion_buffer.len() / LMDM_MOTION_DIM;
        for frame in start..end {
            let first = frame.saturating_sub(1);
            let last = len.min(frame + 2);
            let count = (last - first) as f32;
            for feat in 0..202 {
                let mut sum = 0.0f32;
                for i in first..last {
                    sum += original[i * LMDM_MOTION_DIM + feat];
                }
                self.motion_buffer[frame * LMDM_MOTION_DIM + feat] = sum / count;
            }
        }
    }

    fn append_hubert_conditioning(&mut self, hidden_all: &[f32], n_chunks: usize) {
        let emo_rows = self.cond.emotion_cond.len() / 8;
        let eo_rows = self.cond.eye_open_cond.len() / 2;
        let eb_rows = self.cond.eye_ball_cond.len() / 6;
        let chunk_out_elems = HUBERT_OUT_TOKENS * HUBERT_HIDDEN;
        for cb in 0..n_chunks {
            let hidden = &hidden_all[cb * chunk_out_elems..(cb + 1) * chunk_out_elems];
            for i in 0..5 {
                let mut row = vec![0.0f32; LMDM_AUDIO_DIM];
                for j in 0..1024 {
                    row[j] = (hidden[(6 + i * 2) * 1024 + j] + hidden[(7 + i * 2) * 1024 + j]) * 0.5;
                }
                let frame = self.encoded_frames + i;
                let emo_row = frame % emo_rows;
                row[1024..1032]
                    .copy_from_slice(&self.cond.emotion_cond[emo_row * 8..emo_row * 8 + 8]);

                let eo_idx = if self.cfg.eye_first_frame {
                    0
                } else if (frame / eo_rows) % 2 == 1 {
                    eo_rows - (frame % eo_rows) - 1
                } else {
                    frame % eo_rows
                };
                row[1032..1034]
                    .copy_from_slice(&self.cond.eye_open_cond[eo_idx * 2..eo_idx * 2 + 2]);

                let eb_idx = if self.cfg.eye_first_frame {
                    0
                } else if (frame / eb_rows) % 2 == 1 {
                    eb_rows - (frame % eb_rows) - 1
                } else {
                    frame % eb_rows
                };
                row[1034..1040]
                    .copy_from_slice(&self.cond.eye_ball_cond[eb_idx * 6..eb_idx * 6 + 6]);
                row[1040..1103].copy_from_slice(&self.cond.shape_cond);
                self.conditioning_buffer.extend_from_slice(&row);
            }
            self.encoded_frames += 5;
        }
    }

    fn take_ready_poses(&mut self, final_flush: bool, total_frames: usize, cap_total: bool) -> Vec<f32> {
        if self.motion_buffer.is_empty() {
            return Vec::new();
        }
        let len = self.motion_buffer.len() / LMDM_MOTION_DIM;
        let hold = 11usize.max(self.opts.fade_out_frames + 1);
        let mut stable = if final_flush {
            total_frames
        } else {
            self.motion_base_frame + len.saturating_sub(hold)
        };
        if !final_flush && cap_total {
            stable = stable.min(total_frames.saturating_sub(1));
        }
        if stable <= self.emitted_frames {
            return Vec::new();
        }
        let count = stable - self.emitted_frames;
        let mut poses = vec![0.0f32; count * LMDM_MOTION_DIM];
        for i in 0..count {
            let row = self.emitted_frames - self.motion_base_frame + i;
            poses[i * LMDM_MOTION_DIM..(i + 1) * LMDM_MOTION_DIM].copy_from_slice(
                &self.motion_buffer[row * LMDM_MOTION_DIM..(row + 1) * LMDM_MOTION_DIM],
            );
            let first = row.saturating_sub(1);
            let last = len.min(row + 2);
            let n = (last - first) as f32;
            for c in 0..202 {
                let mut s = 0.0f32;
                for j in first..last {
                    s += self.motion_buffer[j * LMDM_MOTION_DIM + c];
                }
                poses[i * LMDM_MOTION_DIM + c] = s / n;
            }
        }
        self.emitted_frames += count;
        let trim = (self.emitted_frames - self.motion_base_frame).saturating_sub(2);
        if trim > 0 {
            self.motion_buffer.drain(0..trim * LMDM_MOTION_DIM);
            self.motion_base_frame += trim;
        }
        poses
    }

    pub fn push_audio_streaming<F>(
        &mut self,
        motion: &mut MotionEngines,
        pcm_16k: &[f32],
        is_final: bool,
        mut on_poses: F,
    ) -> Result<(), String>
    where
        F: FnMut(Vec<f32>) -> Result<(), String>,
    {
        self.received_samples += pcm_16k.len();
        self.audio_buffer.extend_from_slice(pcm_16k);

        let total_frames = (self.received_samples + 639) / 640;
        let target_frames = if is_final {
            ((total_frames + 4) / 5) * 5
        } else {
            self.received_samples / 640
        };

        let mut audio_window = vec![0.0f32; LMDM_FRAMES * LMDM_AUDIO_DIM];
        let win_stride = LMDM_FRAMES - self.cfg.overlap; // 70

        loop {
            if is_final && self.window_start_frame >= total_frames {
                break;
            }

            // 1. Encode HuBERT chunks incrementally, only as needed for the next LMDM window.
            while (self.conditioning_buffer.len() / LMDM_AUDIO_DIM) < LMDM_FRAMES {
                if is_final {
                    if self.encoded_frames >= target_frames {
                        break;
                    }
                } else if self.audio_buffer.len() < HUBERT_IN_SAMPLES {
                    break;
                }
                let avail = self.conditioning_buffer.len() / LMDM_AUDIO_DIM;
                let need_chunks = ((LMDM_FRAMES - avail) + 4) / 5;
                let max_batch = need_chunks.min(HUBERT_MAX_BATCH);
                let mut batch_chunks = 0usize;
                let mut batched_pcm = Vec::with_capacity(max_batch * HUBERT_IN_SAMPLES);
                while batch_chunks < max_batch {
                    if is_final {
                        if self.encoded_frames + batch_chunks * 5 >= target_frames {
                            break;
                        }
                        if self.audio_buffer.len() < HUBERT_IN_SAMPLES {
                            self.audio_buffer.resize(HUBERT_IN_SAMPLES, 0.0);
                        }
                    } else if self.audio_buffer.len() < HUBERT_IN_SAMPLES {
                        break;
                    }
                    let base = batched_pcm.len();
                    batched_pcm.resize(base + HUBERT_IN_SAMPLES, 0.0);
                    for i in 0..HUBERT_IN_SAMPLES {
                        batched_pcm[base + i] =
                            (self.audio_buffer[i] - motion.audio_mean) / motion.audio_std;
                    }
                    self.audio_buffer.drain(0..3200);
                    batch_chunks += 1;
                }
                if batch_chunks == 0 {
                    break;
                }
                let hidden_all = motion.hubert.encode_batch(&batched_pcm, batch_chunks)?;
                self.append_hubert_conditioning(&hidden_all, batch_chunks);
            }

            if is_final && total_frames > 0 && self.encoded_frames >= target_frames {
                let need =
                    (total_frames - self.window_start_frame.min(total_frames)) * LMDM_AUDIO_DIM;
                if self.conditioning_buffer.len() > need {
                    self.conditioning_buffer.truncate(need);
                }
            }

            let available = self.conditioning_buffer.len() / LMDM_AUDIO_DIM;
            if is_final {
                if self.window_start_frame >= total_frames || available == 0 {
                    break;
                }
            } else if available < LMDM_FRAMES {
                break;
            }

            // 2. Run 1 LMDM 80-frame DDIM window (10-frame overlap, 70-frame advance).
            for i in 0..LMDM_FRAMES {
                let src_idx = i.min(available - 1);
                audio_window[i * LMDM_AUDIO_DIM..(i + 1) * LMDM_AUDIO_DIM].copy_from_slice(
                    &self.conditioning_buffer
                        [src_idx * LMDM_AUDIO_DIM..(src_idx + 1) * LMDM_AUDIO_DIM],
                );
            }
            let noise = rng::generate_torch_cuda_tensor_iterator_randn(
                LMDM_FRAMES * LMDM_MOTION_DIM,
                self.opts.seed,
                self.noise_offset,
            );
            self.noise_offset += rng::tensor_iterator_offset_blocks(LMDM_FRAMES * LMDM_MOTION_DIM);

            if self.step_noise.is_none() {
                self.step_noise =
                    Some(motion.get_or_init_step_noise(self.opts.steps, self.opts.seed));
            }
            let step_noise = self
                .step_noise
                .as_ref()
                .expect("step_noise initialized")
                .as_slice();

            let prediction = motion.lmdm.sample_ddim(
                &noise,
                &self.initial_motion,
                &audio_window,
                step_noise,
                self.opts.steps,
                self.opts.guidance,
            )?;

            if self.motion_buffer.is_empty() {
                self.motion_buffer = prediction;
                self.smooth_motion(0, LMDM_FRAMES);
            } else {
                let prev_len = self.motion_buffer.len() / LMDM_MOTION_DIM;
                let ov = self.cfg.overlap;
                for i in 0..ov {
                    let alpha = (i as f32) / (ov as f32);
                    for j in 0..LMDM_MOTION_DIM {
                        let idx = (prev_len - ov + i) * LMDM_MOTION_DIM + j;
                        self.motion_buffer[idx] = self.motion_buffer[idx] * (1.0 - alpha)
                            + prediction[i * LMDM_MOTION_DIM + j] * alpha;
                    }
                }
                self.motion_buffer
                    .extend_from_slice(&prediction[ov * LMDM_MOTION_DIM..]);
                self.smooth_motion(prev_len - ov, prev_len + 1);
            }

            let index = self.motion_buffer.len() / LMDM_MOTION_DIM - (self.cfg.overlap + 1);
            self.sampled_windows += 1;
            if self.cfg.fix_condition_interval > 0
                && self.sampled_windows % self.cfg.fix_condition_interval == 0
            {
                self.initial_motion = self.cond.reference_motion.clone();
                let lo = self.cfg.fix_condition_range[0];
                let hi = self.cfg.fix_condition_range[1];
                self.initial_motion[lo..hi].copy_from_slice(
                    &self.motion_buffer[index * LMDM_MOTION_DIM + lo..index * LMDM_MOTION_DIM + hi],
                );
            } else {
                self.initial_motion.copy_from_slice(
                    &self.motion_buffer[index * LMDM_MOTION_DIM..(index + 1) * LMDM_MOTION_DIM],
                );
            }
            self.window_start_frame += win_stride;
            let drop = win_stride.min(available) * LMDM_AUDIO_DIM;
            self.conditioning_buffer.drain(0..drop);

            // 3. Emit ready frames from this window immediately unless this was the final window.
            if !is_final || self.window_start_frame < total_frames {
                let poses = self.take_ready_poses(false, total_frames, is_final);
                if !poses.is_empty() {
                    on_poses(poses)?;
                }
            }
        }

        if is_final && !self.motion_buffer.is_empty() {
            self.motion_buffer
                .resize((total_frames - self.motion_base_frame) * LMDM_MOTION_DIM, 0.0);
            let poses = self.take_ready_poses(true, total_frames, true);
            if !poses.is_empty() {
                on_poses(poses)?;
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn push_audio(
        &mut self,
        motion: &mut MotionEngines,
        pcm_16k: &[f32],
        is_final: bool,
    ) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        self.push_audio_streaming(motion, pcm_16k, is_final, |poses| {
            out.extend_from_slice(&poses);
            Ok(())
        })?;
        Ok(out)
    }

    pub fn total_frames_for_received(&self) -> usize {
        (self.received_samples + 639) / 640
    }
}

pub struct FrameRendererState {
    rendered: usize,
    first_driving: Option<[Vec<f32>; 7]>,
    fade_destination: Option<[Vec<f32>; 7]>,
    blink_indices: Vec<usize>,
    source_set: bool,
}

impl FrameRendererState {
    pub fn new() -> Self {
        Self {
            rendered: 0,
            first_driving: None,
            fade_destination: None,
            blink_indices: Vec::new(),
            source_set: false,
        }
    }

    fn ensure_blink_capacity(&mut self, target_frames: usize, blink_frames: usize, seed: u64) {
        if blink_frames == 0 {
            return;
        }
        if self.blink_indices.len() >= target_frames {
            return;
        }
        let frames = target_frames.max(self.blink_indices.len() + 400);
        let mut bi = vec![0usize; frames];
        let rnd = rng::generate_torch_cuda_uniform(frames / 60 + 3, seed);
        let interval = |i: usize| 60usize + ((rnd[i] * 41.0) as usize);
        let end_open = interval(1).max(blink_frames);
        if frames > end_open {
            let mut next = interval(0);
            let mut idx = 2usize;
            while next < frames - end_open {
                for i in 0..blink_frames {
                    bi[next + i] = i;
                }
                next += blink_frames + interval(idx);
                idx += 1;
            }
        }
        self.blink_indices = bi;
    }

    fn mix_driving_keypoints(
        &mut self,
        session: &PortraitSession,
        cond: &LmdmConditioning,
        cfg: &DittoConfig,
        opts: &RenderOptions,
        pose: &[f32],
        total_frames: usize,
    ) -> Vec<f32> {
        let mut driving = session.source_motion.clone();
        let mut values = [0.0f32; LMDM_MOTION_DIM];
        for i in 0..LMDM_MOTION_DIM {
            values[i] = pose[i].clamp(cond.clip_bounds[i], cond.clip_bounds[265 + i]);
        }
        driving[5][0] = values[0] + 1.0;
        for axis in 0..3 {
            driving[axis].copy_from_slice(&values[1 + axis * 66..1 + (axis + 1) * 66]);
        }
        driving[3].copy_from_slice(&values[199..202]);
        driving[4].copy_from_slice(&values[202..265]);

        if opts.drive_eyes && !cond.blink_delta.is_empty() {
            self.ensure_blink_capacity(self.rendered + 1, cfg.blink_frames, opts.seed);
        }
        if self.first_driving.is_none() {
            self.first_driving = Some(driving.clone());
        }
        let first_d = self.first_driving.as_ref().unwrap();
        let src = &session.source_motion;
        let ratio = (cond.reference_motion[0] + 1.0) / src[5][0];
        let mut mixed = src.clone();

        let mix = |field: usize, feat: usize, scaled: bool| -> f32 {
            let mul = if scaled { ratio } else { 1.0 };
            if opts.relative_motion {
                src[field][feat] + (driving[field][feat] - first_d[field][feat]) * mul
            } else {
                driving[field][feat] * mul
            }
        };

        for axis in 0..3 {
            for i in 0..66 {
                mixed[axis][i] = mix(axis, i, true);
            }
        }
        for i in 0..3 {
            mixed[3][i] = mix(3, i, false);
        }

        for point in 0..21 {
            let is_lip = LIP_KEYPOINTS.contains(&point);
            let is_eye = matches!(point, 11 | 13 | 15 | 16 | 18);
            for axis in 0..3 {
                let i = point * 3 + axis;
                if is_lip || (is_eye && opts.drive_eyes && cond.blink_delta.is_empty()) {
                    mixed[4][i] = mix(4, i, true);
                } else if is_eye && opts.drive_eyes {
                    let blink = self.blink_indices[self.rendered];
                    mixed[4][i] = src[4][i] + cond.blink_delta[blink * 63 + i];
                }
            }
        }

        mixed[0] = vec![head_pose_degrees(&mixed[0]) + cfg.delta_pitch];
        if self.fade_destination.is_none() {
            self.fade_destination = Some(mixed.clone());
        }
        let mut alpha = 1.0f32;
        if opts.fade_in_frames > 0 && self.rendered < opts.fade_in_frames {
            alpha = (self.rendered as f32) / (opts.fade_in_frames as f32);
        }
        if opts.fade_out_frames > 0 && total_frames > 0 && self.rendered + opts.fade_out_frames + 1 >= total_frames {
            let tail = ((total_frames - 1 - self.rendered) as f32) / (opts.fade_out_frames as f32);
            alpha = alpha.min(tail);
        }
        if alpha < 1.0 {
            let fd = self.fade_destination.as_ref().unwrap();
            for i in 0..63 {
                mixed[4][i] = mixed[4][i] * alpha + fd[4][i] * (1.0 - alpha);
            }
        }

        if opts.drive_eyes {
            let dx = (head_pose_degrees(&mixed[1]) - head_pose_degrees(&src[1])) * 0.26;
            let dy = (head_pose_degrees(&mixed[0]) - head_pose_degrees(&src[0])) * 0.28;
            mixed[4][33] += dx * if dx > 0.0 { 0.0007 } else { 0.001 };
            mixed[4][45] += dx * if dx > 0.0 { 0.001 } else { 0.0007 };
            mixed[4][34] -= dy * 0.001;
            mixed[4][46] -= dy * 0.001;
        }

        transform_keypoints(&mixed)
    }

    /// Render a slice of poses, overlapping GPU render_batch_u8 with a 4-worker compositor/JPEG pool.
    #[allow(dead_code)]
    pub fn render_poses<F>(
        &mut self,
        engine: &DittoEngine,
        session: &PortraitSession,
        poses: &[f32],
        opts: &RenderOptions,
        total_frames: usize,
        encode_jpeg: bool,
        on_frame: F,
    ) -> Result<(f64, f64), String>
    where
        F: FnMut(usize, Vec<u8>) -> Result<(), String>,
    {
        self.render_poses_with_tap(
            engine,
            session,
            poses,
            opts,
            total_frames,
            encode_jpeg,
            None::<Arc<dyn Fn(usize, &[u8]) -> Result<(), String> + Send + Sync>>,
            on_frame,
        )
    }

    #[allow(dead_code)]
    pub fn render_poses_with_tap<F, T>(
        &mut self,
        engine: &DittoEngine,
        session: &PortraitSession,
        poses: &[f32],
        opts: &RenderOptions,
        total_frames: usize,
        encode_jpeg: bool,
        rgb_tap: Option<Arc<T>>,
        on_frame: F,
    ) -> Result<(f64, f64), String>
    where
        F: FnMut(usize, Vec<u8>) -> Result<(), String>,
        T: Fn(usize, &[u8]) -> Result<(), String> + Send + Sync + 'static + ?Sized,
    {
        if poses.is_empty() {
            return Ok((0.0, 0.0));
        }
        let (tx, rx) = mpsc::channel();
        let _ = tx.send((poses.to_vec(), Some(total_frames)));
        drop(tx);
        self.render_pose_stream_with_tap(
            &engine.renderer,
            &engine.cond,
            &engine.cfg,
            session,
            opts,
            rx,
            encode_jpeg,
            rgb_tap,
            on_frame,
        )
    }

    pub fn render_pose_stream_with_tap<F, T>(
        &mut self,
        renderer_lock: &Mutex<Renderer>,
        cond: &LmdmConditioning,
        cfg: &DittoConfig,
        session: &PortraitSession,
        opts: &RenderOptions,
        rx_poses: mpsc::Receiver<(Vec<f32>, Option<usize>)>,
        encode_jpeg: bool,
        rgb_tap: Option<Arc<T>>,
        mut on_frame: F,
    ) -> Result<(f64, f64), String>
    where
        F: FnMut(usize, Vec<u8>) -> Result<(), String>,
        T: Fn(usize, &[u8]) -> Result<(), String> + Send + Sync + 'static + ?Sized,
    {
        let use_gpu_comp = std::env::var("DITTO_CPU_COMPOSITE").is_err();
        let inv_affine = if use_gpu_comp {
            Some(prep::inverse_affine_pub(&session.composition.crop_to_source)?)
        } else {
            None
        };
        let comp_bytes = session.composition.width * session.composition.height * 3;

        let (tx_job, rx_job) = mpsc::sync_channel::<(usize, Vec<u8>)>(8);
        let rx_job = Arc::new(Mutex::new(rx_job));
        let (tx_res, rx_res) = mpsc::channel::<Result<(usize, Vec<u8>, f64), String>>();
        let comp = Arc::new(session.composition.clone());
        let quality = opts.quality;

        let num_workers = 4usize;
        let mut workers = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let rx_w = rx_job.clone();
            let tx_w = tx_res.clone();
            let comp_w = comp.clone();
            let tap_w = rgb_tap.clone();
            workers.push(std::thread::spawn(move || loop {
                let job = {
                    let guard = rx_w.lock().unwrap();
                    guard.recv()
                };
                let Ok((fidx, frame_buf)) = job else { break };
                let t0 = Instant::now();
                let res = if use_gpu_comp {
                    (|| -> Result<Vec<u8>, String> {
                        if let Some(ref tap) = tap_w {
                            tap(fidx, &frame_buf)?;
                        }
                        if encode_jpeg {
                            prep::encode_rgb24_jpeg(&frame_buf, comp_w.width, comp_w.height, quality)
                        } else {
                            Ok(frame_buf)
                        }
                    })()
                } else {
                    prep::composite_frame_u8(&frame_buf, &comp_w).and_then(|rgb| {
                        if let Some(ref tap) = tap_w {
                            tap(fidx, &rgb)?;
                        }
                        if encode_jpeg {
                            prep::encode_rgb24_jpeg(&rgb, comp_w.width, comp_w.height, quality)
                        } else {
                            Ok(rgb)
                        }
                    })
                };
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if tx_w.send(res.map(|b| (fidx, b, ms))).is_err() {
                    break;
                }
            }));
        }
        drop(tx_res);

        let mut neural_ms = 0.0f64;
        let mut host_ms = 0.0f64;
        let mut in_flight = 0usize;
        let mut next_emit = self.rendered;
        let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut known_total_frames = 0usize;
        // Double-buffered GPU submission state: (fidx, slot)
        let mut prev_gpu: Option<(usize, usize)> = None;
        let mut cur_slot = 0usize;

        while let Ok((poses, maybe_total)) = rx_poses.recv() {
            if let Some(t) = maybe_total {
                known_total_frames = t;
            }
            let n_frames = poses.len() / LMDM_MOTION_DIM;
            for f in 0..n_frames {
                while in_flight >= 8 {
                    let (done_idx, bytes, hm) = rx_res
                        .recv()
                        .map_err(|_| "compositor result channel closed")??;
                    host_ms += hm;
                    in_flight -= 1;
                    pending.insert(done_idx, bytes);
                    while let Some(ready) = pending.remove(&next_emit) {
                        on_frame(next_emit, ready)?;
                        next_emit += 1;
                    }
                }

                let pose = &poses[f * LMDM_MOTION_DIM..(f + 1) * LMDM_MOTION_DIM];
                let dkp = self.mix_driving_keypoints(
                    session,
                    cond,
                    cfg,
                    opts,
                    pose,
                    known_total_frames,
                );
                let fidx = self.rendered;
                self.rendered += 1;

                if use_gpu_comp {
                    // Async double-buffered path: submit frame N into cur_slot, then collect frame N-1
                    // from prev_slot while the GPU is already executing frame N.
                    let slot = cur_slot;
                    cur_slot ^= 1;
                    let t0 = Instant::now();
                    let collected = {
                        let mut r = renderer_lock
                            .lock()
                            .map_err(|_| "renderer lock poisoned")?;
                        if !self.source_set {
                            r.set_source(&session.appearance, &session.source_kp)?;
                            if let Some(ref inv) = inv_affine {
                                r.set_composition(
                                    session.composition.width,
                                    session.composition.height,
                                    &session.composition.background,
                                    &session.composition.mask,
                                    inv,
                                )?;
                            }
                            self.source_set = true;
                        }
                        r.submit_composited(&dkp, slot)?;
                        if let Some((prev_fidx, prev_slot)) = prev_gpu.take() {
                            let mut prev_buf = vec![0u8; comp_bytes];
                            r.collect_composited(prev_slot, &mut prev_buf)?;
                            Some((prev_fidx, prev_buf))
                        } else {
                            None
                        }
                    };
                    neural_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    prev_gpu = Some((fidx, slot));
                    if let Some((prev_fidx, prev_buf)) = collected {
                        tx_job
                            .send((prev_fidx, prev_buf))
                            .map_err(|_| "compositor channel closed")?;
                        in_flight += 1;
                    }
                } else {
                    let mut frame_buf = vec![0u8; OUT_RGB_ELEMS];
                    {
                        let mut r = renderer_lock
                            .lock()
                            .map_err(|_| "renderer lock poisoned")?;
                        if !self.source_set {
                            r.set_source(&session.appearance, &session.source_kp)?;
                            self.source_set = true;
                        }
                        let t0 = Instant::now();
                        r.render_batch_u8(&dkp, 1, &mut frame_buf)?;
                        neural_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    tx_job
                        .send((fidx, frame_buf))
                        .map_err(|_| "compositor channel closed")?;
                    in_flight += 1;
                }

                while let Ok(msg) = rx_res.try_recv() {
                    let (done_idx, bytes, hm) = msg?;
                    host_ms += hm;
                    in_flight -= 1;
                    pending.insert(done_idx, bytes);
                }
                while let Some(ready) = pending.remove(&next_emit) {
                    on_frame(next_emit, ready)?;
                    next_emit += 1;
                }
            }
        }

        // Collect final double-buffered frame from GPU
        if let Some((prev_fidx, prev_slot)) = prev_gpu.take() {
            let t0 = Instant::now();
            let mut prev_buf = vec![0u8; comp_bytes];
            {
                let mut r = renderer_lock
                    .lock()
                    .map_err(|_| "renderer lock poisoned")?;
                r.collect_composited(prev_slot, &mut prev_buf)?;
            }
            neural_ms += t0.elapsed().as_secs_f64() * 1000.0;
            tx_job
                .send((prev_fidx, prev_buf))
                .map_err(|_| "compositor channel closed")?;
            in_flight += 1;
        }

        drop(tx_job);
        while in_flight > 0 {
            let (done_idx, bytes, hm) = rx_res
                .recv()
                .map_err(|_| "compositor result channel closed")??;
            host_ms += hm;
            in_flight -= 1;
            pending.insert(done_idx, bytes);
            while let Some(ready) = pending.remove(&next_emit) {
                on_frame(next_emit, ready)?;
                next_emit += 1;
            }
        }
        for w in workers {
            let _ = w.join();
        }
        Ok((neural_ms, host_ms))
    }
}
