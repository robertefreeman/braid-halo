//! Safe FFI bindings over `kernels/dory2/libhalo_dory2.a`.

use std::ffi::CString;
use std::os::raw::{c_char, c_int};
use std::path::Path;

#[repr(C)]
pub struct HaloDory2Engine {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheMode {
    LastLoop = 0,
    PerLoop = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Dory2InitConfig {
    pub max_ctx: i32,
    pub default_loops: i32,
    pub kv_mode: i32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Dory2SpecStats {
    pub total_cycles: i64,
    pub total_drafted: i64,
    pub total_accepted: i64,
    pub total_emitted: i64,
}

extern "C" {
    fn halo_dory2_create(
        weights_path: *const c_char,
        embed_path: *const c_char,
        cfg: *const Dory2InitConfig,
    ) -> *mut HaloDory2Engine;
    fn halo_dory2_destroy(engine: *mut HaloDory2Engine);
    fn halo_dory2_reset(engine: *mut HaloDory2Engine, num_loops: i32) -> c_int;
    fn halo_dory2_prefill(
        engine: *mut HaloDory2Engine,
        token_ids: *const i32,
        n_tokens: i32,
        logits_out: *mut f32,
    ) -> c_int;
    fn halo_dory2_decode_step(
        engine: *mut HaloDory2Engine,
        token_id: i32,
        logits_out: *mut f32,
    ) -> c_int;
    fn halo_dory2_decode_greedy(
        engine: *mut HaloDory2Engine,
        token_id: i32,
        out_token: *mut i32,
    ) -> c_int;
    fn halo_dory2_vocab_size(engine: *const HaloDory2Engine) -> i32;
    fn halo_dory2_max_ctx(engine: *const HaloDory2Engine) -> i32;
    fn halo_dory2_seq_pos(engine: *const HaloDory2Engine) -> i32;
    fn halo_dory2_spec_decode_greedy(
        engine: *mut HaloDory2Engine,
        pending_token: i32,
        draft_k: i32,
        out_tokens: *mut i32,
        stats_accum: *mut Dory2SpecStats,
    ) -> c_int;
    fn halo_dory2_spec_verify_greedy(
        engine: *mut HaloDory2Engine,
        tokens: *const i32,
        n_tokens: i32,
        out_tokens: *mut i32,
        stats_accum: *mut Dory2SpecStats,
    ) -> c_int;
    fn halo_dory2_prefix_save(
        engine: *mut HaloDory2Engine,
        tokens: *const i32,
        n_tokens: i32,
        last_logits: *const f32,
    ) -> c_int;
    fn halo_dory2_prefix_match_restore(
        engine: *mut HaloDory2Engine,
        tokens: *const i32,
        n_tokens: i32,
        logits_out: *mut f32,
    ) -> i32;
    fn halo_dory2_prefix_clear(engine: *mut HaloDory2Engine);
}

fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes())
        .map_err(|_| format!("invalid path {}", p.display()))
}

pub struct Dory2Engine {
    ptr: *mut HaloDory2Engine,
}

unsafe impl Send for Dory2Engine {}

impl Drop for Dory2Engine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_dory2_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl Dory2Engine {
    pub fn load(
        weights_path: &Path,
        embed_path: &Path,
        max_ctx: i32,
        default_loops: i32,
        kv_mode: KvCacheMode,
    ) -> Result<Self, String> {
        let w = cpath(weights_path)?;
        let e = cpath(embed_path)?;
        let cfg = Dory2InitConfig {
            max_ctx,
            default_loops,
            kv_mode: kv_mode as i32,
        };
        let ptr = unsafe { halo_dory2_create(w.as_ptr(), e.as_ptr(), &cfg) };
        if ptr.is_null() {
            return Err(format!(
                "halo_dory2_create failed for {}",
                weights_path.display()
            ));
        }
        Ok(Self { ptr })
    }

    pub fn vocab_size(&self) -> usize {
        unsafe { halo_dory2_vocab_size(self.ptr) as usize }
    }

    pub fn max_ctx(&self) -> usize {
        unsafe { halo_dory2_max_ctx(self.ptr) as usize }
    }

    pub fn seq_pos(&self) -> usize {
        unsafe { halo_dory2_seq_pos(self.ptr) as usize }
    }

    pub fn reset(&mut self, num_loops: i32) -> Result<(), String> {
        let rc = unsafe { halo_dory2_reset(self.ptr, num_loops) };
        if rc != 0 {
            return Err(format!("halo_dory2_reset(loops={num_loops}) failed: {rc}"));
        }
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[i32], logits_out: &mut [f32]) -> Result<(), String> {
        let vs = self.vocab_size();
        if logits_out.len() != vs {
            return Err(format!(
                "logits_out len {} != vocab_size {}",
                logits_out.len(),
                vs
            ));
        }
        if tokens.is_empty() {
            return Err("prefill requires at least 1 token".to_string());
        }
        let rc = unsafe {
            halo_dory2_prefill(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as i32,
                logits_out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_dory2_prefill failed: {rc}"));
        }
        Ok(())
    }

    pub fn decode_step(&mut self, token_id: i32, logits_out: &mut [f32]) -> Result<(), String> {
        let vs = self.vocab_size();
        if logits_out.len() != vs {
            return Err(format!(
                "logits_out len {} != vocab_size {}",
                logits_out.len(),
                vs
            ));
        }
        let rc = unsafe { halo_dory2_decode_step(self.ptr, token_id, logits_out.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("halo_dory2_decode_step failed: {rc}"));
        }
        Ok(())
    }

    pub fn spec_decode_greedy(
        &mut self,
        pending_token: i32,
        draft_k: i32,
        out_tokens: &mut [i32],
        stats: &mut Dory2SpecStats,
    ) -> Result<usize, String> {
        if out_tokens.len() < (draft_k.max(1) as usize + 1) {
            return Err("out_tokens buffer too small".to_string());
        }
        let rc = unsafe {
            halo_dory2_spec_decode_greedy(
                self.ptr,
                pending_token,
                draft_k,
                out_tokens.as_mut_ptr(),
                stats as *mut Dory2SpecStats,
            )
        };
        if rc <= 0 {
            return Err(format!("halo_dory2_spec_decode_greedy failed: {rc}"));
        }
        Ok(rc as usize)
    }

    pub fn decode_greedy(&mut self, token_id: i32) -> Result<i32, String> {
        let mut out_tok = 0i32;
        let rc = unsafe { halo_dory2_decode_greedy(self.ptr, token_id, &mut out_tok) };
        if rc != 0 {
            return Err(format!("halo_dory2_decode_greedy failed: {rc}"));
        }
        Ok(out_tok)
    }

    pub fn spec_verify_greedy(
        &mut self,
        tokens: &[i32],
        out_tokens: &mut [i32],
        stats: &mut Dory2SpecStats,
    ) -> Result<usize, String> {
        if tokens.len() < 2 || out_tokens.len() < tokens.len() {
            return Err("invalid spec_verify_greedy buffer sizes".to_string());
        }
        let rc = unsafe {
            halo_dory2_spec_verify_greedy(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as i32,
                out_tokens.as_mut_ptr(),
                stats as *mut Dory2SpecStats,
            )
        };
        if rc <= 0 {
            return Err(format!("halo_dory2_spec_verify_greedy failed: {rc}"));
        }
        Ok(rc as usize)
    }

    pub fn prefix_save(&mut self, tokens: &[i32], last_logits: &[f32]) -> Result<(), String> {
        if last_logits.len() != self.vocab_size() {
            return Err("last_logits length mismatch".to_string());
        }
        let rc = unsafe {
            halo_dory2_prefix_save(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as i32,
                last_logits.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_dory2_prefix_save failed: {rc}"));
        }
        Ok(())
    }

    pub fn prefix_match_restore(
        &mut self,
        tokens: &[i32],
        logits_out: &mut [f32],
    ) -> Result<usize, String> {
        if logits_out.len() != self.vocab_size() {
            return Err("logits_out length mismatch".to_string());
        }
        if tokens.is_empty() {
            return Ok(0);
        }
        let matched = unsafe {
            halo_dory2_prefix_match_restore(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as i32,
                logits_out.as_mut_ptr(),
            )
        };
        if matched < 0 {
            return Err(format!("halo_dory2_prefix_match_restore failed: {matched}"));
        }
        Ok(matched as usize)
    }

    pub fn prefix_clear(&mut self) {
        unsafe { halo_dory2_prefix_clear(self.ptr) };
    }
}
