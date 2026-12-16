use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafetensorsFile {
    bytes: Vec<u8>,
    data_start: usize,
    entries: HashMap<String, StEntry>,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|e| format!("failed to read {}: {e}", path_ref.display()))?;
        if bytes.len() < 8 {
            return Err(format!("file too short: {}", path_ref.display()));
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > bytes.len() {
            return Err(format!("invalid safetensors header: {}", path_ref.display()));
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + hdr_len])
                .map_err(|e| format!("invalid safetensors JSON: {e}"))?;
        let mut entries = HashMap::with_capacity(raw_map.len());
        let data_start = 8 + hdr_len;
        let data_len = bytes.len() - data_start;
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let entry: StEntry = serde_json::from_value(v)
                .map_err(|e| format!("bad tensor metadata for {k}: {e}"))?;
            if entry.data_offsets[1] < entry.data_offsets[0] || entry.data_offsets[1] > data_len {
                return Err(format!("out-of-bounds tensor offsets for {k}"));
            }
            entries.insert(k, entry);
        }
        Ok(Self {
            bytes,
            data_start,
            entries,
        })
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        self.entries
            .get(name)
            .map(|e| e.shape.as_slice())
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let slice = &self.bytes[self.data_start + e.data_offsets[0]..self.data_start + e.data_offsets[1]];
        match e.dtype.as_str() {
            "F32" => {
                if slice.len() % 4 != 0 {
                    return Err(format!("misaligned F32 tensor {name}"));
                }
                let mut out = Vec::with_capacity(slice.len() / 4);
                for ch in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes(ch.try_into().unwrap()));
                }
                Ok(out)
            }
            "F16" => {
                if slice.len() % 2 != 0 {
                    return Err(format!("misaligned F16 tensor {name}"));
                }
                let mut out = Vec::with_capacity(slice.len() / 2);
                for ch in slice.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes(ch.try_into().unwrap())));
                }
                Ok(out)
            }
            other => Err(format!("unsupported dtype {other} for {name}")),
        }
    }
}
