//! High-level Dory 2.0 4B inference pipeline (tokenizer + HIP engine + streaming decode).

use super::ffi::{Dory2Engine, Dory2SpecStats, KvCacheMode};
use super::sampler::{Sampler, SamplingParams};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

const EOS_TOKEN_ID_1: i32 = 2; // </s>
const EOS_TOKEN_ID_2: i32 = 11; // <|im_end|>

pub struct Dory2Request {
    pub prompt_text: String,
    pub max_tokens: usize,
    pub loops: i32,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub speculative: Option<bool>,
}

pub struct Dory2Metrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub loops: i32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub spec_drafted: i64,
    pub spec_accepted: i64,
    pub finish_reason: String,
}

pub struct Dory2Pipeline {
    engine: Dory2Engine,
    tokenizer: Tokenizer,
    default_loops: i32,
}

impl Dory2Pipeline {
    pub fn load(
        dir: &Path,
        max_ctx: Option<i32>,
        default_loops: Option<i32>,
        kv_mode: Option<&str>,
    ) -> Result<Self, String> {
        let weights_path = [
            "dory2_nvfp4_q6.safetensors",
            "dory2_ms.safetensors",
            "dory2_q6.safetensors",
            "dory2_hp.safetensors",
            "dory2_bf16.safetensors",
        ]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file())
        .ok_or_else(|| format!("no dory2_*.safetensors found in {}", dir.display()))?;

        let embed_path = dir.join("dory2.embed.bf16");
        if !embed_path.is_file() {
            return Err(format!("missing {}", embed_path.display()));
        }

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("dory2 tokenizer {}: {e}", tok_path.display()))?;

        let dloops = default_loops.unwrap_or(2).clamp(1, 4);
        let ctx = max_ctx.unwrap_or(32768).clamp(1024, 262144);
        let mode = match kv_mode.unwrap_or("last_loop") {
            "per_loop" => KvCacheMode::PerLoop,
            _ => KvCacheMode::LastLoop,
        };

        let engine = Dory2Engine::load(&weights_path, &embed_path, ctx, dloops, mode)?;
        Ok(Self {
            engine,
            tokenizer,
            default_loops: dloops,
        })
    }

    pub fn default_loops(&self) -> i32 {
        self.default_loops
    }

    pub fn generate_streaming<F>(
        &mut self,
        req: &Dory2Request,
        mut on_delta: F,
    ) -> Result<(String, Dory2Metrics), String>
    where
        F: FnMut(&str) -> bool,
    {
        let enc = self
            .tokenizer
            .encode(req.prompt_text.as_str(), false)
            .map_err(|e| format!("tokenize prompt: {e}"))?;
        let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
        if prompt_ids.is_empty() {
            return Err("prompt tokenized to 0 tokens".to_string());
        }
        let max_ctx = self.engine.max_ctx();
        if prompt_ids.len() >= max_ctx {
            return Err(format!(
                "prompt length {} exceeds max_ctx {}",
                prompt_ids.len(),
                max_ctx
            ));
        }

        let loops = req.loops.clamp(1, 4);
        self.engine.reset(loops)?;

        let mut logits = vec![0.0f32; self.engine.vocab_size()];
        let tp0 = Instant::now();
        let matched = self.engine.prefix_match_restore(&prompt_ids, &mut logits)?;
        if matched == prompt_ids.len() {
            // Exact prompt cache hit: logits and state are already restored
        } else if matched > 0 {
            self.engine.prefill(&prompt_ids[matched..], &mut logits)?;
        } else {
            self.engine.prefill(&prompt_ids, &mut logits)?;
        }
        if prompt_ids.len() >= 16 && matched < prompt_ids.len() {
            let _ = self.engine.prefix_save(&prompt_ids, &logits);
        }
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(req.sampling.clone());
        let avail = max_ctx.saturating_sub(prompt_ids.len());
        let max_gen = req.max_tokens.min(avail);

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_gen.min(4096));
        let mut emitted_text = String::new();
        let mut finish_reason = "length".to_string();
        let mut spec_stats = Dory2SpecStats::default();

        let use_spec = req.sampling.temperature <= 0.0
            && req.speculative.unwrap_or(true)
            && max_gen > 1;

        let td0 = Instant::now();
        if use_spec {
            let mut emit_one = |tok: i32| -> Result<bool, String> {
                if tok == EOS_TOKEN_ID_1 || tok == EOS_TOKEN_ID_2 {
                    finish_reason = "stop".to_string();
                    return Ok(false);
                }
                generated_ids.push(tok as u32);
                let full = self
                    .tokenizer
                    .decode(&generated_ids, true)
                    .map_err(|e| format!("decode: {e}"))?;
                if let Some(hit_pos) = find_earliest_stop(&full, &req.stop) {
                    let final_slice = &full[..hit_pos];
                    if final_slice.len() > emitted_text.len()
                        && final_slice.is_char_boundary(emitted_text.len())
                    {
                        let delta = &final_slice[emitted_text.len()..];
                        let _ = on_delta(delta);
                    }
                    emitted_text = final_slice.to_string();
                    finish_reason = "stop".to_string();
                    return Ok(false);
                }
                if full.len() > emitted_text.len()
                    && !full.ends_with('\u{FFFD}')
                    && full.is_char_boundary(emitted_text.len())
                {
                    let delta = &full[emitted_text.len()..];
                    if !delta.is_empty() {
                        if !on_delta(delta) {
                            finish_reason = "cancelled".to_string();
                            emitted_text = full;
                            return Ok(false);
                        }
                        emitted_text = full;
                    }
                }
                Ok(generated_ids.len() < max_gen)
            };

            let mut history = prompt_ids.clone();
            let first_tok = sampler.sample(&mut logits);
            let mut keep_going = emit_one(first_tok)?;
            history.push(first_tok);
            let mut gen_count = 1usize;
            let mut pending_tok = first_tok;
            let mut out_buf = [0i32; 4];
            let mut in_buf = [0i32; 4];
            while keep_going {
                let rem = max_gen.saturating_sub(gen_count);
                let max_k = 3usize.min(rem);
                let draft = if max_k >= 1 {
                    find_ngram_draft(&history, max_k)
                } else {
                    Vec::new()
                };
                let n_emit = if !draft.is_empty()
                    && self.engine.seq_pos() + draft.len() + 1 <= max_ctx
                {
                    in_buf[0] = pending_tok;
                    for (idx, &d) in draft.iter().enumerate() {
                        in_buf[1 + idx] = d;
                    }
                    self.engine.spec_verify_greedy(
                        &in_buf[..1 + draft.len()],
                        &mut out_buf,
                        &mut spec_stats,
                    )?
                } else if loops >= 3 {
                    self.engine.spec_decode_greedy(
                        pending_tok,
                        3,
                        &mut out_buf,
                        &mut spec_stats,
                    )?
                } else {
                    out_buf[0] = self.engine.decode_greedy(pending_tok)?;
                    1
                };
                for &tok in &out_buf[..n_emit] {
                    history.push(tok);
                    gen_count += 1;
                    if !emit_one(tok)? {
                        keep_going = false;
                        break;
                    }
                }
                pending_tok = out_buf[n_emit - 1];
            }
        } else {
            for step in 0..max_gen {
                let next_tok = sampler.sample(&mut logits);
                if next_tok == EOS_TOKEN_ID_1 || next_tok == EOS_TOKEN_ID_2 {
                    finish_reason = "stop".to_string();
                    break;
                }
                generated_ids.push(next_tok as u32);

                let full = self
                    .tokenizer
                    .decode(&generated_ids, true)
                    .map_err(|e| format!("decode: {e}"))?;

                // Check stop sequences before emitting
                if let Some(hit_pos) = find_earliest_stop(&full, &req.stop) {
                    let final_slice = &full[..hit_pos];
                    if final_slice.len() > emitted_text.len()
                        && final_slice.is_char_boundary(emitted_text.len())
                    {
                        let delta = &final_slice[emitted_text.len()..];
                        let _ = on_delta(delta);
                    }
                    emitted_text = final_slice.to_string();
                    finish_reason = "stop".to_string();
                    break;
                }

                if full.len() > emitted_text.len()
                    && !full.ends_with('\u{FFFD}')
                    && full.is_char_boundary(emitted_text.len())
                {
                    let delta = &full[emitted_text.len()..];
                    if !delta.is_empty() {
                        if !on_delta(delta) {
                            finish_reason = "cancelled".to_string();
                            emitted_text = full;
                            break;
                        }
                        emitted_text = full;
                    }
                }

                if step + 1 < max_gen {
                    self.engine.decode_step(next_tok, &mut logits)?;
                }
            }
        }
        let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;

        Ok((
            emitted_text,
            Dory2Metrics {
                prompt_tokens: prompt_ids.len(),
                completion_tokens: generated_ids.len(),
                cached_tokens: matched,
                loops,
                prefill_ms,
                decode_ms,
                spec_drafted: spec_stats.total_drafted,
                spec_accepted: spec_stats.total_accepted,
                finish_reason,
            },
        ))
    }
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(match best {
                Some(b) => b.min(pos),
                None => pos,
            });
        }
    }
    best
}

/// Prompt / N-gram Lookup Drafting (PLD): scans trailing `<= 4096` tokens of `history`
/// for the longest (n = 4, 3, 2), most recent suffix match and returns up to `max_k`
/// following tokens as speculative draft candidates.
fn find_ngram_draft(history: &[i32], max_k: usize) -> Vec<i32> {
    if max_k == 0 || history.len() < 3 {
        return Vec::new();
    }
    let hlen = history.len();
    let win_start = hlen.saturating_sub(4096);
    for n in (2..=4).rev() {
        if hlen < n + 1 {
            continue;
        }
        let suffix = &history[hlen - n..hlen];
        for i in (win_start..=hlen - n - 1).rev() {
            if &history[i..i + n] == suffix {
                let avail = max_k.min(hlen - (i + n));
                if avail >= 1 {
                    return history[i + n..i + n + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::find_ngram_draft;

    #[test]
    fn pld_prefers_longest_and_most_recent_match() {
        let hist = vec![10, 20, 30, 40, 50, 99, 10, 20, 30, 40, 77, 88, 10, 20, 30, 40];
        assert_eq!(find_ngram_draft(&hist, 3), vec![77, 88, 10]);
        assert_eq!(find_ngram_draft(&hist, 2), vec![77, 88]);
    }

    #[test]
    fn pld_falls_back_to_2gram_and_returns_empty_on_miss() {
        let hist = vec![1, 2, 3, 4, 5, 3, 4];
        assert_eq!(find_ngram_draft(&hist, 3), vec![5, 3, 4]);
        let miss = vec![1, 2, 3, 4, 5, 6];
        assert!(find_ngram_draft(&miss, 3).is_empty());
    }
}
