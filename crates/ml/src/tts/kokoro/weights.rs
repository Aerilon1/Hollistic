//! Loading the Kokoro-82M checkpoint, its config and voice styles. Ported from FilmCraft's
//! `filmcraft-tts` (MIT OR Apache-2.0); the tensors go to the model's device.
//!
//! The official release is a PyTorch zip checkpoint (`kokoro-v1_0.pth`) holding five state
//! dictionaries (`bert`, `bert_encoder`, `predictor`, `text_encoder`, `decoder`), each with a
//! `module.` prefix. They are read with candle's restricted pickle reader (it only rebuilds
//! tensors and never runs code from the file), and only after the file's size and SHA-256 match
//! the official release. Weight-normalised layers (`weight_g`, `weight_v`) are fused on load.
//! Voice styles come from the host as raw float32 `[510, 256]` (it reads the voice pack).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The official checkpoint (hexgrad/Kokoro-82M at f3ff3571791e39611d31c381e3a41a3af07b4987).
pub const WEIGHTS: &str = "kokoro-v1_0.pth";
pub const WEIGHTS_SIZE: u64 = 327_212_226;
pub const WEIGHTS_SHA256: &str = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4";
pub const CONFIG: &str = "config.json";

/// Values of `config.json` this implementation is written for.
const EXPECT: &[(&str, &str)] = &[
    ("hidden_dim", "512"),
    ("style_dim", "128"),
    ("n_token", "178"),
    ("max_dur", "50"),
    ("n_layer", "3"),
    ("text_encoder_kernel_size", "5"),
    ("istftnet.gen_istft_n_fft", "20"),
    ("istftnet.gen_istft_hop_size", "5"),
    ("istftnet.upsample_rates", "[10,6]"),
    ("istftnet.upsample_kernel_sizes", "[20,12]"),
    ("istftnet.resblock_kernel_sizes", "[3,7,11]"),
    ("istftnet.upsample_initial_channel", "512"),
    ("plbert.hidden_size", "768"),
    ("plbert.num_attention_heads", "12"),
    ("plbert.num_hidden_layers", "12"),
    ("plbert.intermediate_size", "2048"),
];

/// The phoneme vocabulary of `config.json`.
pub(crate) fn read_config(path: &Path) -> Result<HashMap<char, u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() > 1 << 20 {
        return Err("config.json is too large".into());
    }
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(err)?;
    for (key, want) in EXPECT {
        let mut cur = &v;
        for part in key.split('.') {
            cur = cur.get(part).ok_or_else(|| format!("config.json: missing `{key}`"))?;
        }
        let got = serde_json::to_string(cur).map_err(err)?;
        if got != *want {
            return Err(format!("config.json: `{key}` is {got}, this build supports {want}"));
        }
    }
    let table = v.get("vocab").and_then(|t| t.as_object()).ok_or("config.json: missing `vocab`")?;
    let mut vocab = HashMap::new();
    for (sym, id) in table {
        let mut chars = sym.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else { continue };
        let Some(id) = id.as_u64().filter(|i| *i > 0 && *i < 178) else { continue };
        vocab.insert(c, id as u32);
    }
    if vocab.len() < 100 {
        return Err("config.json: the phoneme vocabulary is incomplete".into());
    }
    Ok(vocab)
}

/// All model tensors by full name (`decoder.generator.conv_post.weight`…), weight norm fused,
/// on one device.
pub(crate) struct Weights {
    map: HashMap<String, Tensor>,
}

const PARTS: [&str; 5] = ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"];

impl Weights {
    pub(crate) fn load(path: &Path, dev: &Device) -> Result<Weights, String> {
        verify_checkpoint(path)?;
        let mut raw: HashMap<String, Tensor> = HashMap::new();
        for part in PARTS {
            let tensors = candle_core::pickle::read_all_with_key(path, Some(part)).map_err(|e| format!("{}: {e}", path.display()))?;
            if tensors.is_empty() {
                return Err(format!("{}: no `{part}` weights", path.display()));
            }
            for (name, t) in tensors {
                let name = name.strip_prefix("module.").unwrap_or(&name);
                let t = t.to_dtype(DType::F32).map_err(err)?;
                raw.insert(format!("{part}.{name}"), t);
            }
        }
        // fuse weight norm: w = g · v / ‖v‖ (norm over every dim but the first), on the CPU
        let mut map = HashMap::with_capacity(raw.len());
        let gs: Vec<String> = raw.keys().filter(|k| k.ends_with(".weight_g")).cloned().collect();
        for g_name in gs {
            let base = g_name.trim_end_matches("_g").to_string();
            let v_name = format!("{base}_v");
            let (Some(g), Some(v)) = (raw.remove(&g_name), raw.remove(&v_name)) else {
                return Err(format!("{g_name} without {v_name}"));
            };
            let norm = v.sqr().map_err(err)?.sum_keepdim(1).map_err(err)?.sum_keepdim(2).map_err(err)?.sqrt().map_err(err)?;
            let w = v.broadcast_div(&norm).map_err(err)?.broadcast_mul(&g).map_err(err)?;
            map.insert(base, w);
        }
        map.extend(raw);
        let mut on = HashMap::with_capacity(map.len());
        for (k, t) in map {
            on.insert(k, t.to_device(dev).map_err(err)?);
        }
        Ok(Weights { map: on })
    }

    pub(crate) fn get(&self, name: &str) -> Result<Tensor, String> {
        self.map.get(name).cloned().ok_or_else(|| format!("missing weight `{name}`"))
    }

    /// `get` with an expected shape.
    pub(crate) fn shaped(&self, name: &str, dims: &[usize]) -> Result<Tensor, String> {
        let t = self.get(name)?;
        if t.dims() != dims {
            return Err(format!("weight `{name}` is {:?}, expected {dims:?}", t.dims()));
        }
        Ok(t)
    }
}

/// Candle's pickle reader is used only for the official checkpoint: its size and digest are
/// checked before any pickle object is expanded.
fn verify_checkpoint(path: &Path) -> Result<(), String> {
    let metadata = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if metadata.len() != WEIGHTS_SIZE {
        return Err(format!("{}: not the official Kokoro-82M checkpoint (its size differs)", path.display()));
    }
    let mut reader = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(buf.get(..n).unwrap_or(&[]));
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != WEIGHTS_SHA256 {
        return Err(format!("{}: not the official Kokoro-82M checkpoint (its SHA-256 differs)", path.display()));
    }
    Ok(())
}

/// Number of style vectors in a voice pack (one per input length 1..=510) and their size.
pub const PACK_LEN: usize = 510;
pub const STYLE: usize = 256;

/// A voice's styles as the host sends them: raw little-endian float32 `[510, 256]`.
pub(crate) fn read_styles(path: &Path) -> Result<Vec<f32>, String> {
    let want = PACK_LEN * STYLE * 4;
    let len = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    if len != want as u64 {
        return Err(format!("{}: a voice is {want} bytes of styles, not {len}", path.display()));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if v.len() != PACK_LEN * STYLE || v.iter().any(|x| !x.is_finite()) {
        return Err(format!("{}: the voice's styles aren't usable", path.display()));
    }
    Ok(v)
}

/// The style vector for an input of `n` phonemes: `[1, 256]`.
pub(crate) fn style_for(pack: &[f32], n: usize, dev: &Device) -> Result<Tensor, String> {
    let row = n.clamp(1, PACK_LEN) - 1;
    let s = pack.get(row * STYLE..(row + 1) * STYLE).ok_or("voice pack too short")?;
    Tensor::from_slice(s, (1, STYLE), dev).map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ec-kokoro-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn styles_are_checked_and_picked_by_length() {
        let d = tmp("styles");
        let p = d.join("v.f32");
        let mut v = vec![0f32; PACK_LEN * STYLE];
        v[4 * STYLE] = 7.0;
        std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let s = read_styles(&p).unwrap();
        assert_eq!(style_for(&s, 5, &Device::Cpu).unwrap().to_vec2::<f32>().unwrap()[0][0], 7.0);
        assert!(style_for(&s, 0, &Device::Cpu).is_ok() && style_for(&s, 100_000, &Device::Cpu).is_ok());
        std::fs::write(&p, [0u8; 12]).unwrap();
        assert!(read_styles(&p).is_err(), "short");
        v[0] = f32::NAN;
        std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        assert!(read_styles(&p).is_err(), "NaN");
        // A checkpoint that isn't the official one is never unpickled.
        std::fs::write(d.join(WEIGHTS), b"PK\x03\x04 not a checkpoint").unwrap();
        assert!(Weights::load(&d.join(WEIGHTS), &Device::Cpu).err().unwrap().contains("official"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
