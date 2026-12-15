//! Safe wrappers over the `kernels/sfx` C API (libhalo_sfx.a): T5Gemma encoder + conditioner, DiT, SAME-S decoder.

use std::ffi::CString;
use std::os::raw::{c_char, c_int};
use std::path::Path;

pub const IO: usize = 256;
pub const CTX_TOKENS: usize = 257;
pub const COND_DIM: usize = 768;
pub const TIME_DIM: usize = 256;
pub const TE_LEN: usize = 256;
pub const TE_DIM: usize = 768;
pub const MAX_FRAMES: usize = 512;
pub const SAMPLES_PER_FRAME: usize = 4096;

#[repr(C)]
pub struct HaloSfxDit {
    _p: [u8; 0],
}
#[repr(C)]
pub struct HaloSfxTe {
    _p: [u8; 0],
}
#[repr(C)]
pub struct HaloSfxCond {
    _p: [u8; 0],
}
#[repr(C)]
pub struct HaloSfxDec {
    _p: [u8; 0],
}

extern "C" {
    fn halo_sfx_set_tune_cache(path: *const c_char);
    fn halo_sfx_dit_create(path: *const c_char) -> *mut HaloSfxDit;
    fn halo_sfx_dit_destroy(e: *mut HaloSfxDit);
    fn halo_sfx_dit_set_context(e: *mut HaloSfxDit, cross: *const f32, glob: *const f32) -> c_int;
    fn halo_sfx_dit_velocity(e: *mut HaloSfxDit, x: *const f32, frames: usize, t_feat: *const f32, velocity: *mut f32) -> c_int;

    fn halo_sfx_te_create(te: *const c_char, embed: *const c_char) -> *mut HaloSfxTe;
    fn halo_sfx_te_destroy(t: *mut HaloSfxTe);
    fn halo_sfx_te_encode(t: *mut HaloSfxTe, ids: *const i32, n_valid: c_int, hidden: *mut f32) -> c_int;

    fn halo_sfx_cond_create(path: *const c_char) -> *mut HaloSfxCond;
    fn halo_sfx_cond_destroy(c: *mut HaloSfxCond);
    fn halo_sfx_cond_assemble(c: *const HaloSfxCond, hidden: *const f32, n_valid: c_int, secs: f32, cross: *mut f32, glob: *mut f32) -> c_int;

    fn halo_sfx_dec_create(path: *const c_char) -> *mut HaloSfxDec;
    fn halo_sfx_dec_destroy(d: *mut HaloSfxDec);
    fn halo_sfx_dec_decode(d: *mut HaloSfxDec, latent: *const f32, frames: usize, planar: *mut f32) -> c_int;

    fn halo_sfx_finalize_pcm16(planar: *const f32, n_total: usize, n_out: usize, out: *mut i16, peak: *mut f32, gain: *mut f32) -> c_int;
}

fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|_| format!("invalid path {}", p.display()))
}

/// Persist tuned hipBLASLt algorithms to `path` (process-wide; call before loading engines). `None` disables persistence.
pub fn set_tune_cache(path: Option<&Path>) {
    let c = path.and_then(|p| CString::new(p.to_string_lossy().as_bytes()).ok());
    unsafe { halo_sfx_set_tune_cache(c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())) };
}

pub struct Dit(*mut HaloSfxDit);
pub struct TextEncoder(*mut HaloSfxTe);
pub struct Conditioner(*mut HaloSfxCond);
pub struct Decoder(*mut HaloSfxDec);

// Each engine owns its own HIP stream and device buffers; access is serialised by the pipeline's mutex.
unsafe impl Send for Dit {}
unsafe impl Send for TextEncoder {}
unsafe impl Send for Conditioner {}
unsafe impl Send for Decoder {}

impl Drop for Dit {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { halo_sfx_dit_destroy(self.0) };
        }
    }
}
impl Drop for TextEncoder {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { halo_sfx_te_destroy(self.0) };
        }
    }
}
impl Drop for Conditioner {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { halo_sfx_cond_destroy(self.0) };
        }
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { halo_sfx_dec_destroy(self.0) };
        }
    }
}

impl Dit {
    pub fn load(path: &Path) -> Result<Self, String> {
        let c = cpath(path)?;
        let p = unsafe { halo_sfx_dit_create(c.as_ptr()) };
        if p.is_null() {
            return Err(format!("halo_sfx_dit_create failed for {}", path.display()));
        }
        Ok(Self(p))
    }

    /// Per-request, step-independent work. `cross` is [257][768], `glob` is [768].
    pub fn set_context(&mut self, cross: &[f32], glob: &[f32]) -> Result<(), String> {
        if cross.len() != CTX_TOKENS * COND_DIM || glob.len() != COND_DIM {
            return Err("sfx dit: conditioning has the wrong size".to_string());
        }
        let rc = unsafe { halo_sfx_dit_set_context(self.0, cross.as_ptr(), glob.as_ptr()) };
        if rc != 0 {
            return Err(format!("halo_sfx_dit_set_context failed ({rc})"));
        }
        Ok(())
    }

    /// One velocity evaluation. `x` and `velocity` are [frames][256], time-major.
    pub fn velocity(&mut self, x: &[f32], frames: usize, t_feat: &[f32; TIME_DIM], velocity: &mut [f32]) -> Result<(), String> {
        if x.len() != frames * IO || velocity.len() != frames * IO {
            return Err("sfx dit: latent has the wrong size".to_string());
        }
        let rc = unsafe { halo_sfx_dit_velocity(self.0, x.as_ptr(), frames, t_feat.as_ptr(), velocity.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("halo_sfx_dit_velocity failed ({rc})"));
        }
        Ok(())
    }
}

impl TextEncoder {
    pub fn load(weights: &Path, embed_f16: &Path) -> Result<Self, String> {
        let (a, b) = (cpath(weights)?, cpath(embed_f16)?);
        let p = unsafe { halo_sfx_te_create(a.as_ptr(), b.as_ptr()) };
        if p.is_null() {
            return Err(format!("halo_sfx_te_create failed for {}", weights.display()));
        }
        Ok(Self(p))
    }

    /// `ids` is padded to 256 with the pad id; returns the final hidden state [256][768].
    pub fn encode(&mut self, ids: &[i32; TE_LEN], n_valid: usize, hidden: &mut [f32]) -> Result<(), String> {
        if hidden.len() != TE_LEN * TE_DIM || n_valid == 0 || n_valid > TE_LEN {
            return Err("sfx te: bad encode arguments".to_string());
        }
        let rc = unsafe { halo_sfx_te_encode(self.0, ids.as_ptr(), n_valid as c_int, hidden.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("halo_sfx_te_encode failed ({rc})"));
        }
        Ok(())
    }
}

impl Conditioner {
    pub fn load(path: &Path) -> Result<Self, String> {
        let c = cpath(path)?;
        let p = unsafe { halo_sfx_cond_create(c.as_ptr()) };
        if p.is_null() {
            return Err(format!("halo_sfx_cond_create failed for {}", path.display()));
        }
        Ok(Self(p))
    }

    pub fn assemble(&self, hidden: &[f32], n_valid: usize, secs: f32, cross: &mut [f32], glob: &mut [f32]) -> Result<(), String> {
        if hidden.len() != TE_LEN * TE_DIM || cross.len() != CTX_TOKENS * COND_DIM || glob.len() != COND_DIM {
            return Err("sfx cond: bad buffer sizes".to_string());
        }
        let rc = unsafe { halo_sfx_cond_assemble(self.0, hidden.as_ptr(), n_valid as c_int, secs, cross.as_mut_ptr(), glob.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("halo_sfx_cond_assemble failed ({rc})"));
        }
        Ok(())
    }
}

impl Decoder {
    pub fn load(path: &Path) -> Result<Self, String> {
        let c = cpath(path)?;
        let p = unsafe { halo_sfx_dec_create(c.as_ptr()) };
        if p.is_null() {
            return Err(format!("halo_sfx_dec_create failed for {}", path.display()));
        }
        Ok(Self(p))
    }

    /// latent [frames][256] (frames even) -> planar stereo [2][frames * 4096].
    pub fn decode(&mut self, latent: &[f32], frames: usize, planar: &mut [f32]) -> Result<(), String> {
        if latent.len() != frames * IO || planar.len() != 2 * frames * SAMPLES_PER_FRAME {
            return Err("sfx dec: bad buffer sizes".to_string());
        }
        let rc = unsafe { halo_sfx_dec_decode(self.0, latent.as_ptr(), frames, planar.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("halo_sfx_dec_decode failed ({rc})"));
        }
        Ok(())
    }
}

/// Peak-normalise (+2 dB), soft-limit, and interleave the first `n_out` samples of each channel to 16-bit PCM.
/// Returns (peak before normalisation, applied gain).
pub fn finalize_pcm16(planar: &[f32], n_total: usize, n_out: usize, out: &mut [i16]) -> Result<(f32, f32), String> {
    if planar.len() != 2 * n_total || n_out == 0 || n_out > n_total || out.len() != 2 * n_out {
        return Err("sfx finalize: bad buffer sizes".to_string());
    }
    let (mut peak, mut gain) = (0f32, 0f32);
    let rc = unsafe { halo_sfx_finalize_pcm16(planar.as_ptr(), n_total, n_out, out.as_mut_ptr(), &mut peak, &mut gain) };
    if rc != 0 {
        return Err(format!("halo_sfx_finalize_pcm16 failed ({rc})"));
    }
    Ok((peak, gain))
}
