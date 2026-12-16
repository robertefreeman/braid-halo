use std::ffi::CString;
use std::os::raw::{c_char, c_float, c_int};

pub const APP_C: usize = 32;
pub const APP_D: usize = 16;
pub const APP_H: usize = 64;
pub const APP_W: usize = 64;
pub const APP_ELEMS: usize = APP_C * APP_D * APP_H * APP_W; // 2,097,152
pub const KP_ELEMS: usize = 21 * 3;
pub const OUT_H: usize = 512;
pub const OUT_W: usize = 512;
pub const OUT_RGB_ELEMS: usize = 3 * OUT_H * OUT_W;
pub const RENDER_MAX_BATCH: usize = 1;

pub const LMDM_FRAMES: usize = 80;
pub const LMDM_MOTION_DIM: usize = 265;
pub const LMDM_AUDIO_DIM: usize = 1103;

pub const HUBERT_IN_SAMPLES: usize = 6480;
pub const HUBERT_OUT_TOKENS: usize = 20;
pub const HUBERT_HIDDEN: usize = 1024;
pub const HUBERT_MAX_BATCH: usize = 8;

#[repr(C)]
struct HaloDittoRendererRaw {
    _private: [u8; 0],
}
#[repr(C)]
struct HaloDittoLmdmRaw {
    _private: [u8; 0],
}
#[repr(C)]
struct HaloDittoHubertRaw {
    _private: [u8; 0],
}

extern "C" {
    fn halo_ditto_set_tune_cache(path: *const c_char);

    fn halo_ditto_renderer_create(path: *const c_char) -> *mut HaloDittoRendererRaw;
    fn halo_ditto_renderer_destroy(r: *mut HaloDittoRendererRaw);
    fn halo_ditto_renderer_scratch_bytes(r: *const HaloDittoRendererRaw) -> usize;
    fn halo_ditto_renderer_uses_graph(r: *const HaloDittoRendererRaw) -> c_int;
    fn halo_ditto_renderer_set_source(
        r: *mut HaloDittoRendererRaw,
        appearance: *const c_float,
        source_kp: *const c_float,
    ) -> c_int;
    fn halo_ditto_renderer_set_composition(
        r: *mut HaloDittoRendererRaw,
        width: c_int,
        height: c_int,
        bg_rgb24: *const u8,
        mask: *const c_float,
        inv_affine: *const f64,
    ) -> c_int;
    fn halo_ditto_renderer_render_composited_rgb24(
        r: *mut HaloDittoRendererRaw,
        driving_kp: *const c_float,
        out_rgb24: *mut u8,
    ) -> c_int;
    fn halo_ditto_renderer_submit_composited(
        r: *mut HaloDittoRendererRaw,
        driving_kp: *const c_float,
        slot: c_int,
    ) -> c_int;
    fn halo_ditto_renderer_collect_composited(
        r: *mut HaloDittoRendererRaw,
        slot: c_int,
        out_rgb24: *mut u8,
    ) -> c_int;
    fn halo_ditto_renderer_warmup_u8(r: *mut HaloDittoRendererRaw) -> c_int;
    fn halo_ditto_renderer_render_frame(
        r: *mut HaloDittoRendererRaw,
        driving_kp: *const c_float,
        out_rgb: *mut c_float,
    ) -> c_int;
    #[allow(dead_code)]
    fn halo_ditto_renderer_render_batch(
        r: *mut HaloDittoRendererRaw,
        driving_kp_bx63: *const c_float,
        batch: c_int,
        out_rgb_bx3x512x512: *mut c_float,
    ) -> c_int;
    fn halo_ditto_renderer_render_batch_u8(
        r: *mut HaloDittoRendererRaw,
        driving_kp_bx63: *const c_float,
        batch: c_int,
        out_rgb_u8_bx3x512x512: *mut u8,
    ) -> c_int;
    fn halo_ditto_renderer_extract_appearance(
        r: *mut HaloDittoRendererRaw,
        crop_rgb_3x256x256: *const c_float,
        out_appearance: *mut c_float,
    ) -> c_int;
    fn halo_ditto_renderer_extract_motion(
        r: *mut HaloDittoRendererRaw,
        crop_rgb_3x256x256: *const c_float,
        out_pitch_66: *mut c_float,
        out_yaw_66: *mut c_float,
        out_roll_66: *mut c_float,
        out_t_3: *mut c_float,
        out_exp_63: *mut c_float,
        out_scale_1: *mut c_float,
        out_kp_63: *mut c_float,
    ) -> c_int;
    fn halo_ditto_renderer_extract_landmarks203(
        r: *mut HaloDittoRendererRaw,
        crop_rgb_3x224x224: *const c_float,
        out_406: *mut c_float,
    ) -> c_int;

    fn halo_ditto_lmdm_create(path: *const c_char) -> *mut HaloDittoLmdmRaw;
    fn halo_ditto_lmdm_destroy(m: *mut HaloDittoLmdmRaw);
    fn halo_ditto_lmdm_uses_graph(m: *const HaloDittoLmdmRaw) -> c_int;
    fn halo_ditto_lmdm_sample_ddim(
        m: *mut HaloDittoLmdmRaw,
        noise_80x265: *const c_float,
        initial_265: *const c_float,
        audio_80x1103: *const c_float,
        step_noise_stepsm1x80x265: *const c_float,
        steps: c_int,
        guidance: c_float,
        out_80x265: *mut c_float,
    ) -> c_int;

    fn halo_ditto_hubert_create(path: *const c_char) -> *mut HaloDittoHubertRaw;
    fn halo_ditto_hubert_destroy(h: *mut HaloDittoHubertRaw);
    fn halo_ditto_hubert_uses_graph(h: *const HaloDittoHubertRaw) -> c_int;
    fn halo_ditto_hubert_input_norm(
        h: *const HaloDittoHubertRaw,
        out_mean: *mut c_float,
        out_std: *mut c_float,
    );
    #[allow(dead_code)]
    fn halo_ditto_hubert_encode(
        h: *mut HaloDittoHubertRaw,
        norm_pcm_6480: *const c_float,
        out_20x1024: *mut c_float,
    ) -> c_int;
    fn halo_ditto_hubert_encode_batch(
        h: *mut HaloDittoHubertRaw,
        norm_pcm_bx6480: *const c_float,
        batch: c_int,
        out_bx20x1024: *mut c_float,
    ) -> c_int;
}

pub fn set_tune_cache(path: Option<&str>) {
    match path {
        Some(p) if !p.is_empty() => {
            if let Ok(cs) = CString::new(p) {
                unsafe { halo_ditto_set_tune_cache(cs.as_ptr()) };
            }
        }
        _ => unsafe { halo_ditto_set_tune_cache(std::ptr::null()) },
    }
}

pub struct Renderer {
    ptr: *mut HaloDittoRendererRaw,
}
unsafe impl Send for Renderer {}

impl Renderer {
    pub fn create(path: &str) -> Result<Self, String> {
        let cs = CString::new(path).map_err(|_| "invalid path".to_string())?;
        let ptr = unsafe { halo_ditto_renderer_create(cs.as_ptr()) };
        if ptr.is_null() {
            Err(format!("halo_ditto_renderer_create failed for {path}"))
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn scratch_bytes(&self) -> usize {
        unsafe { halo_ditto_renderer_scratch_bytes(self.ptr) }
    }

    pub fn uses_graph(&self) -> bool {
        unsafe { halo_ditto_renderer_uses_graph(self.ptr) != 0 }
    }

    pub fn set_source(&mut self, appearance: &[f32], source_kp: &[f32]) -> Result<(), String> {
        if appearance.len() != APP_ELEMS || source_kp.len() != KP_ELEMS {
            return Err("invalid appearance/source_kp buffer length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_set_source(self.ptr, appearance.as_ptr(), source_kp.as_ptr())
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_set_source failed ({rc})"))
        } else {
            Ok(())
        }
    }

    #[allow(dead_code)]
    pub fn render_frame(&mut self, driving_kp: &[f32], out_rgb: &mut [f32]) -> Result<(), String> {
        if driving_kp.len() != KP_ELEMS || out_rgb.len() != OUT_RGB_ELEMS {
            return Err("invalid driving_kp/out_rgb buffer length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_render_frame(self.ptr, driving_kp.as_ptr(), out_rgb.as_mut_ptr())
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_render_frame failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn render_batch_u8(
        &mut self,
        driving_kps: &[f32],
        batch: usize,
        out_u8: &mut [u8],
    ) -> Result<(), String> {
        if batch == 0
            || batch > RENDER_MAX_BATCH
            || driving_kps.len() != batch * KP_ELEMS
            || out_u8.len() != batch * OUT_RGB_ELEMS
        {
            return Err("invalid render_batch_u8 buffer length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_render_batch_u8(
                self.ptr,
                driving_kps.as_ptr(),
                batch as c_int,
                out_u8.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_render_batch_u8 failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn set_composition(
        &mut self,
        width: usize,
        height: usize,
        bg_rgb24: &[u8],
        mask: &[f32],
        inv_affine: &[f64; 6],
    ) -> Result<(), String> {
        if bg_rgb24.len() != width * height * 3 || mask.len() != width * height {
            return Err("invalid set_composition buffer length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_set_composition(
                self.ptr,
                width as c_int,
                height as c_int,
                bg_rgb24.as_ptr(),
                mask.as_ptr(),
                inv_affine.as_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_set_composition failed ({rc})"))
        } else {
            Ok(())
        }
    }

    #[allow(dead_code)]
    pub fn render_composited_rgb24(
        &mut self,
        driving_kp: &[f32],
        out_rgb24: &mut [u8],
    ) -> Result<(), String> {
        if driving_kp.len() != KP_ELEMS {
            return Err("invalid driving_kp length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_render_composited_rgb24(
                self.ptr,
                driving_kp.as_ptr(),
                out_rgb24.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!(
                "halo_ditto_renderer_render_composited_rgb24 failed ({rc})"
            ))
        } else {
            Ok(())
        }
    }

    pub fn submit_composited(&mut self, driving_kp: &[f32], slot: usize) -> Result<(), String> {
        if driving_kp.len() != KP_ELEMS {
            return Err("invalid driving_kp length".into());
        }
        let rc = unsafe {
            halo_ditto_renderer_submit_composited(self.ptr, driving_kp.as_ptr(), slot as c_int)
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_submit_composited failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn collect_composited(&mut self, slot: usize, out_rgb24: &mut [u8]) -> Result<(), String> {
        let rc = unsafe {
            halo_ditto_renderer_collect_composited(self.ptr, slot as c_int, out_rgb24.as_mut_ptr())
        };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_collect_composited failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn warmup_u8(&mut self) -> Result<(), String> {
        let rc = unsafe { halo_ditto_renderer_warmup_u8(self.ptr) };
        if rc != 0 {
            Err(format!("halo_ditto_renderer_warmup_u8 failed ({rc})"))
        } else {
            Ok(())
        }
    }

    pub fn extract_appearance(&mut self, crop_3x256x256: &[f32]) -> Result<Vec<f32>, String> {
        if crop_3x256x256.len() != 3 * 256 * 256 {
            return Err("invalid crop_3x256x256 length".into());
        }
        let mut out = vec![0.0f32; APP_ELEMS];
        let rc = unsafe {
            halo_ditto_renderer_extract_appearance(
                self.ptr,
                crop_3x256x256.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("extract_appearance failed ({rc})"))
        } else {
            Ok(out)
        }
    }

    pub fn extract_motion(&mut self, crop_3x256x256: &[f32]) -> Result<[Vec<f32>; 7], String> {
        if crop_3x256x256.len() != 3 * 256 * 256 {
            return Err("invalid crop_3x256x256 length".into());
        }
        let mut pitch = vec![0.0f32; 66];
        let mut yaw = vec![0.0f32; 66];
        let mut roll = vec![0.0f32; 66];
        let mut t = vec![0.0f32; 3];
        let mut exp = vec![0.0f32; 63];
        let mut scale = vec![0.0f32; 1];
        let mut kp = vec![0.0f32; 63];
        let rc = unsafe {
            halo_ditto_renderer_extract_motion(
                self.ptr,
                crop_3x256x256.as_ptr(),
                pitch.as_mut_ptr(),
                yaw.as_mut_ptr(),
                roll.as_mut_ptr(),
                t.as_mut_ptr(),
                exp.as_mut_ptr(),
                scale.as_mut_ptr(),
                kp.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("extract_motion failed ({rc})"))
        } else {
            Ok([pitch, yaw, roll, t, exp, scale, kp])
        }
    }

    pub fn extract_landmarks203(&mut self, crop_3x224x224: &[f32]) -> Result<Vec<f32>, String> {
        if crop_3x224x224.len() != 3 * 224 * 224 {
            return Err("invalid crop_3x224x224 length".into());
        }
        let mut out = vec![0.0f32; 406];
        let rc = unsafe {
            halo_ditto_renderer_extract_landmarks203(
                self.ptr,
                crop_3x224x224.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("extract_landmarks203 failed ({rc})"))
        } else {
            Ok(out)
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_ditto_renderer_destroy(self.ptr) };
        }
    }
}

pub struct Lmdm {
    ptr: *mut HaloDittoLmdmRaw,
}
unsafe impl Send for Lmdm {}

impl Lmdm {
    pub fn create(path: &str) -> Result<Self, String> {
        let cs = CString::new(path).map_err(|_| "invalid path".to_string())?;
        let ptr = unsafe { halo_ditto_lmdm_create(cs.as_ptr()) };
        if ptr.is_null() {
            Err(format!("halo_ditto_lmdm_create failed for {path}"))
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn uses_graph(&self) -> bool {
        unsafe { halo_ditto_lmdm_uses_graph(self.ptr) != 0 }
    }

    pub fn sample_ddim(
        &mut self,
        noise_80x265: &[f32],
        initial_265: &[f32],
        audio_80x1103: &[f32],
        step_noise: &[f32],
        steps: usize,
        guidance: f32,
    ) -> Result<Vec<f32>, String> {
        if noise_80x265.len() != LMDM_FRAMES * LMDM_MOTION_DIM
            || initial_265.len() != LMDM_MOTION_DIM
            || audio_80x1103.len() != LMDM_FRAMES * LMDM_AUDIO_DIM
            || step_noise.len() < steps.saturating_sub(1) * LMDM_FRAMES * LMDM_MOTION_DIM
        {
            return Err("invalid lmdm input dimensions".into());
        }
        let mut out = vec![0.0f32; LMDM_FRAMES * LMDM_MOTION_DIM];
        let sn_ptr = if steps > 1 {
            step_noise.as_ptr()
        } else {
            std::ptr::null()
        };
        let rc = unsafe {
            halo_ditto_lmdm_sample_ddim(
                self.ptr,
                noise_80x265.as_ptr(),
                initial_265.as_ptr(),
                audio_80x1103.as_ptr(),
                sn_ptr,
                steps as c_int,
                guidance,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("halo_ditto_lmdm_sample_ddim failed ({rc})"))
        } else {
            Ok(out)
        }
    }
}

impl Drop for Lmdm {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_ditto_lmdm_destroy(self.ptr) };
        }
    }
}

pub struct Hubert {
    ptr: *mut HaloDittoHubertRaw,
}
unsafe impl Send for Hubert {}

impl Hubert {
    pub fn create(path: &str) -> Result<Self, String> {
        let cs = CString::new(path).map_err(|_| "invalid path".to_string())?;
        let ptr = unsafe { halo_ditto_hubert_create(cs.as_ptr()) };
        if ptr.is_null() {
            Err(format!("halo_ditto_hubert_create failed for {path}"))
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn uses_graph(&self) -> bool {
        unsafe { halo_ditto_hubert_uses_graph(self.ptr) != 0 }
    }

    pub fn input_norm(&self) -> (f32, f32) {
        let mut mean = 0.0f32;
        let mut std = 1.0f32;
        unsafe { halo_ditto_hubert_input_norm(self.ptr, &mut mean, &mut std) };
        (mean, std)
    }

    #[allow(dead_code)]
    pub fn encode(&mut self, norm_pcm_6480: &[f32]) -> Result<Vec<f32>, String> {
        if norm_pcm_6480.len() != HUBERT_IN_SAMPLES {
            return Err("invalid hubert input length (expected 6480)".into());
        }
        let mut out = vec![0.0f32; HUBERT_OUT_TOKENS * HUBERT_HIDDEN];
        let rc = unsafe {
            halo_ditto_hubert_encode(self.ptr, norm_pcm_6480.as_ptr(), out.as_mut_ptr())
        };
        if rc != 0 {
            Err(format!("halo_ditto_hubert_encode failed ({rc})"))
        } else {
            Ok(out)
        }
    }

    pub fn encode_batch(&mut self, norm_pcm_bx6480: &[f32], batch: usize) -> Result<Vec<f32>, String> {
        if batch == 0 || batch > HUBERT_MAX_BATCH || norm_pcm_bx6480.len() != batch * HUBERT_IN_SAMPLES {
            return Err("invalid hubert batch input".into());
        }
        let mut out = vec![0.0f32; batch * HUBERT_OUT_TOKENS * HUBERT_HIDDEN];
        let rc = unsafe {
            halo_ditto_hubert_encode_batch(
                self.ptr,
                norm_pcm_bx6480.as_ptr(),
                batch as c_int,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("halo_ditto_hubert_encode_batch failed ({rc})"))
        } else {
            Ok(out)
        }
    }
}

impl Drop for Hubert {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_ditto_hubert_destroy(self.ptr) };
        }
    }
}
