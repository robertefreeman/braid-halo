//! Gemma byte-fallback BPE tokenizer for the T5Gemma text encoder (Stable Audio 3 conditioning).
//!
//! Same algorithm as sa3.cpp `tokenizer.h` and `tools/sa3_tokenizer_ref.py`: space becomes U+2581, split into
//! code points, greedy lowest-rank pair merge, byte fallback `<0xHH>` for symbols missing from the vocabulary.
//! Data comes from `sfx_tok.bin` (written by `tools/convert_sa3_vocab.py`).

use std::collections::HashMap;
use std::path::Path;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    rank: HashMap<String, u32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub unk_id: u32,
    pub add_bos: bool,
}

struct Reader<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Reader<'a> {
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.b.get(self.o..self.o + 4).ok_or("sfx_tok.bin truncated")?;
        self.o += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let s = self.b.get(self.o..self.o + n).ok_or("sfx_tok.bin truncated")?;
        self.o += n;
        String::from_utf8(s.to_vec()).map_err(|_| "sfx_tok.bin: invalid utf-8".to_string())
    }
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || &bytes[..4] != b"SA3T" {
            return Err("sfx_tok.bin: bad magic".to_string());
        }
        let mut r = Reader { b: bytes, o: 4 };
        let version = r.u32()?;
        if version != 1 {
            return Err(format!("sfx_tok.bin: unsupported version {version}"));
        }
        let bos_id = r.u32()?;
        let eos_id = r.u32()?;
        let pad_id = r.u32()?;
        let unk_id = r.u32()?;
        let add_bos = r.u32()? != 0;
        let n_tok = r.u32()? as usize;
        let mut vocab = HashMap::with_capacity(n_tok * 2);
        for i in 0..n_tok {
            vocab.entry(r.string()?).or_insert(i as u32);
        }
        let n_merge = r.u32()? as usize;
        let mut rank = HashMap::with_capacity(n_merge * 2);
        for i in 0..n_merge {
            rank.entry(r.string()?).or_insert(i as u32);
        }
        Ok(Self { vocab, rank, bos_id, eos_id, pad_id, unk_id, add_bos })
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let norm: String = text.chars().map(|c| if c == ' ' { '\u{2581}' } else { c }).collect();
        let mut sym: Vec<String> = norm.chars().map(|c| c.to_string()).collect();
        let mut key = String::new();
        while sym.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_i = usize::MAX;
            for i in 0..sym.len() - 1 {
                key.clear();
                key.push_str(&sym[i]);
                key.push(' ');
                key.push_str(&sym[i + 1]);
                if let Some(&r) = self.rank.get(key.as_str()) {
                    if r < best_rank {
                        best_rank = r;
                        best_i = i;
                    }
                }
            }
            if best_i == usize::MAX {
                break;
            }
            let next = sym.remove(best_i + 1);
            sym[best_i].push_str(&next);
        }
        let mut ids: Vec<i32> = Vec::with_capacity(sym.len() + 1);
        if self.add_bos {
            ids.push(self.bos_id as i32);
        }
        for s in &sym {
            if let Some(&id) = self.vocab.get(s.as_str()) {
                ids.push(id as i32);
            } else {
                for b in s.bytes() {
                    let id = self.vocab.get(format!("<0x{b:02X}>").as_str()).copied().unwrap_or(self.unk_id);
                    ids.push(id as i32);
                }
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tokenizer {
        let mut vocab = HashMap::new();
        for (i, t) in ["<pad>", "<eos>", "<bos>", "<unk>", "\u{2581}", "a", "b", "ab", "\u{2581}ab", "<0xC3>", "<0xA9>"].iter().enumerate() {
            vocab.insert(t.to_string(), i as u32);
        }
        let mut rank = HashMap::new();
        rank.insert("a b".to_string(), 0);
        rank.insert("\u{2581} ab".to_string(), 1);
        Tokenizer { vocab, rank, bos_id: 2, eos_id: 1, pad_id: 0, unk_id: 3, add_bos: false }
    }

    #[test]
    fn merges_by_rank_and_maps_ids() {
        let t = tiny();
        assert_eq!(t.encode("ab"), vec![7]);
        assert_eq!(t.encode(" ab"), vec![8]);
        assert_eq!(t.encode("a b"), vec![5, 4, 6]);
    }

    #[test]
    fn byte_fallback_for_unknown_symbols() {
        let t = tiny();
        assert_eq!(t.encode("\u{e9}"), vec![9, 10]);
        assert_eq!(t.encode("z"), vec![3]);
    }

    /// Needs sfx_tok.bin and the golden prompt ids (SFX_MODELS, SFX_GOLDEN); skipped otherwise.
    #[test]
    fn golden_prompts_match_reference_ids() {
        let (Some(models), Some(golden)) = (std::env::var_os("SFX_MODELS"), std::env::var_os("SFX_GOLDEN")) else {
            eprintln!("skipped: set SFX_MODELS and SFX_GOLDEN");
            return;
        };
        let tok = Tokenizer::load(&Path::new(&models).join("sfx_tok.bin")).expect("load tokenizer");
        for case in ["door5", "glass2", "rain20"] {
            let dir = Path::new(&golden).join(case);
            let req: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
            let want: Vec<i32> = std::fs::read(dir.join("ids.i32"))
                .unwrap()
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let got = tok.encode(req["prompt"].as_str().unwrap());
            assert_eq!(got, want, "ids differ for {case}");
        }
    }
}
