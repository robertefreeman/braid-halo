//! Token sampler (greedy, temperature, top-k, top-p, repetition/presence/frequency penalties).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng: StdRng,
    counts: HashMap<i32, usize>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = StdRng::seed_from_u64(params.seed);
        Self {
            params,
            rng,
            counts: HashMap::new(),
        }
    }

    pub fn observe(&mut self, token_id: i32) {
        *self.counts.entry(token_id).or_insert(0) += 1;
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> i32 {
        // Apply repetition / presence / frequency penalties in place
        let use_rep = (self.params.repetition_penalty - 1.0).abs() > 1e-6;
        let use_pres = self.params.presence_penalty.abs() > 1e-6;
        let use_freq = self.params.frequency_penalty.abs() > 1e-6;
        if use_rep || use_pres || use_freq {
            for (&tok, &cnt) in &self.counts {
                let idx = tok as usize;
                if idx < logits.len() {
                    let mut v = logits[idx];
                    if use_rep {
                        v = if v > 0.0 {
                            v / self.params.repetition_penalty
                        } else {
                            v * self.params.repetition_penalty
                        };
                    }
                    if use_pres {
                        v -= self.params.presence_penalty;
                    }
                    if use_freq {
                        v -= self.params.frequency_penalty * (cnt as f32);
                    }
                    logits[idx] = v;
                }
            }
        }

        if self.params.temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            let tok = best_i as i32;
            self.observe(tok);
            return tok;
        }

        let inv_t = 1.0 / self.params.temperature.max(1e-5);
        let k = if self.params.top_k > 0 {
            self.params.top_k.min(logits.len())
        } else {
            logits.len().min(256)
        };

        let mut cand: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        if k < cand.len() {
            cand.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            cand.truncate(k);
        }
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = cand[0].1;
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(cand.len());
        let mut sum = 0.0f32;
        for &(i, l) in &cand {
            let p = (l - max_l).exp();
            sum += p;
            probs.push((i, p));
        }

        // Top-p nucleus filter
        let mut cum = 0.0f32;
        let cutoff = self.params.top_p.clamp(0.0, 1.0);
        let mut keep = probs.len();
        if cutoff < 1.0 {
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p / sum;
                if cum >= cutoff && idx + 1 >= 1 {
                    keep = idx + 1;
                    break;
                }
            }
            probs.truncate(keep);
            sum = probs.iter().map(|x| x.1).sum();
        }

        let mut r = self.rng.gen::<f32>() * sum;
        let mut chosen = probs[0].0;
        for &(i, p) in &probs {
            r -= p;
            if r <= 0.0 {
                chosen = i;
                break;
            }
        }
        let tok = chosen as i32;
        self.observe(tok);
        tok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(SamplingParams {
            temperature: 0.0,
            ..Default::default()
        });
        let mut logits = vec![-1.0, 3.5, 2.0, 0.0];
        assert_eq!(s.sample(&mut logits), 1);
    }

    #[test]
    fn top_k_restricts_candidates() {
        let mut s = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            seed: 7,
            ..Default::default()
        });
        let mut logits = vec![1.0, 5.0, 2.0];
        assert_eq!(s.sample(&mut logits), 1);
    }
}
