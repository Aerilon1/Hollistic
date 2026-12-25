//! A `safetensors` reader that loads one tensor at a time.
//!
//! Candle's own loaders either read the whole file into memory first (`safetensors::load`: a
//! 1.6 GB Whisper checkpoint would sit in RAM next to its copy on the GPU) or memory-map it
//! (`unsafe`, which the workspace forbids). The format is simple enough to read directly: an
//! 8-byte little-endian header length, a JSON header `{name: {dtype, shape, data_offsets}}`,
//! then the tensor bytes. Each tensor is read with one seek + read and converted on the target
//! device, so the peak host memory is the largest single tensor.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};

/// Headers above this are not a checkpoint (the format's own limit is 100 MB).
const MAX_HEADER: u64 = 100 << 20;

#[derive(Clone, Debug)]
struct Entry {
    dtype: DType,
    shape: Vec<usize>,
    /// Absolute byte range in the file.
    start: u64,
    end: u64,
}

/// The words of the error a weight past f16's range gives an f16 load
/// ([`SafeTensors::load`]); the model loaders then load f32 instead ([`is_not_finite_in_f16`]).
pub const NOT_FINITE_IN_F16: &str = "is not finite in f16";

/// Whether `message` is an f16 load refused for a weight past its range.
pub fn is_not_finite_in_f16(message: &str) -> bool {
    message.contains(NOT_FINITE_IN_F16)
}

/// Whether every element of `t` is finite (summed in f32: an inf or a NaN anywhere
/// makes the sum non-finite).
pub fn finite(t: &Tensor) -> candle_core::Result<bool> {
    let s = t.to_dtype(DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
    Ok(s.is_finite())
}

/// An open `.safetensors` file.
pub struct SafeTensors {
    path: PathBuf,
    file: File,
    entries: HashMap<String, Entry>,
}

fn dtype(name: &str) -> Option<DType> {
    Some(match name {
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => return None,
    })
}

impl SafeTensors {
    /// Read the header of `path`.
    pub fn open(path: &Path) -> Result<SafeTensors, String> {
        let bad = |m: &str| format!("{}: {m}", path.display());
        let mut file = File::open(path).map_err(|e| bad(&e.to_string()))?;
        let file_len = file.metadata().map_err(|e| bad(&e.to_string()))?.len();
        let mut n = [0u8; 8];
        file.read_exact(&mut n).map_err(|e| bad(&format!("not a safetensors file ({e})")))?;
        let n = u64::from_le_bytes(n);
        if n > MAX_HEADER || n.saturating_add(8) > file_len {
            return Err(bad("not a safetensors file (bad header length)"));
        }
        let mut header = vec![0u8; n as usize];
        file.read_exact(&mut header).map_err(|e| bad(&e.to_string()))?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header).map_err(|e| bad(&format!("not a safetensors file ({e})")))?;
        let base = 8 + n;
        let mut entries = HashMap::new();
        for (name, v) in header {
            if name == "__metadata__" {
                continue;
            }
            let dt = v.get("dtype").and_then(|d| d.as_str()).ok_or_else(|| bad(&format!("{name}: no dtype")))?;
            let dt = dtype(dt).ok_or_else(|| bad(&format!("{name}: unsupported dtype {dt}")))?;
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
                .ok_or_else(|| bad(&format!("{name}: no shape")))?;
            let offsets: Vec<u64> = v.get("data_offsets").and_then(|s| s.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            let (Some(&a), Some(&b)) = (offsets.first(), offsets.get(1)) else {
                return Err(bad(&format!("{name}: no data_offsets")));
            };
            let elems = shape.iter().try_fold(1usize, |acc, d| acc.checked_mul(*d));
            let bytes = elems.and_then(|e| e.checked_mul(dt.size_in_bytes())).map(|b| b as u64);
            let (start, end) = (base.saturating_add(a), base.saturating_add(b));
            if b < a || bytes != Some(b - a) || end > file_len {
                return Err(bad(&format!("{name}: data offsets don't match its shape or the file")));
            }
            entries.insert(name, Entry { dtype: dt, shape, start, end });
        }
        Ok(SafeTensors { path: path.to_path_buf(), file, entries })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    /// Tensor `name` as `dtype` on `device`.
    pub fn load(&mut self, name: &str, dtype: DType, device: &Device) -> candle_core::Result<Tensor> {
        let e = self.entries.get(name).ok_or_else(|| candle_core::Error::Msg(format!("{}: no tensor \"{name}\"", self.path.display())))?.clone();
        let mut bytes = vec![0u8; (e.end - e.start) as usize];
        self.file.seek(SeekFrom::Start(e.start))?;
        self.file.read_exact(&mut bytes)?;
        let t = Tensor::from_raw_buffer(&bytes, e.dtype, &e.shape, device)?;
        if t.dtype() == dtype {
            return Ok(t);
        }
        let t = t.to_dtype(dtype)?;
        // A wider checkpoint narrowed to f16 (bf16 / f32 weights past 65504 turn
        // infinite): refused, so the model loads f32 instead of computing garbage.
        if dtype == DType::F16 && !finite(&t)? {
            candle_core::bail!("{}: \"{name}\" {NOT_FINITE_IN_F16}", self.path.display());
        }
        Ok(t)
    }

    /// Tensor `name`, checked to have `shape`.
    pub fn load_shaped(&mut self, name: &str, shape: &[usize], dtype: DType, device: &Device) -> candle_core::Result<Tensor> {
        match self.shape(name) {
            Some(s) if s == shape => self.load(name, dtype, device),
            Some(s) => candle_core::bail!("{}: \"{name}\" is {s:?}, expected {shape:?}", self.path.display()),
            None => candle_core::bail!("{}: no tensor \"{name}\"", self.path.display()),
        }
    }
}

/// A Candle `VarBuilder` backend over [`SafeTensors`]: each tensor is read when the
/// model asks for it (models written against `VarBuilder`, like the vendored Qwen3-TTS port, load
/// with the same peak host memory as the hand-written loaders).
pub struct Streamed(std::sync::Mutex<SafeTensors>);

impl Streamed {
    /// A `VarBuilder` reading `path` (tensors converted to `dtype` on `device`).
    pub fn var_builder(path: &Path, dtype: DType, device: &Device) -> Result<candle_nn::VarBuilder<'static>, String> {
        let st = SafeTensors::open(path)?;
        Ok(candle_nn::VarBuilder::from_backend(Box::new(Streamed(std::sync::Mutex::new(st))), dtype, device.clone()))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SafeTensors> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl candle_nn::var_builder::SimpleBackend for Streamed {
    fn get(&self, s: candle_core::Shape, name: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        self.lock().load_shaped(name, s.dims(), dtype, dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        self.lock().load(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.lock().contains(name)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn write(path: &Path, header: &str, data: &[u8]) {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(data);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn tensors_load_one_at_a_time_and_bad_files_are_refused() {
        let dir = crate::testutil::temp("safetensors");
        let p = dir.join("a.safetensors");
        let mut data = Vec::new();
        for v in [1f32, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for v in [half_one(), half_one()] {
            data.extend_from_slice(&v);
        }
        write(
            &p,
            r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"h":{"dtype":"F16","shape":[2],"data_offsets":[16,20]}}"#,
            &data,
        );
        let mut st = SafeTensors::open(&p).unwrap();
        assert_eq!(st.shape("w"), Some(&[2usize, 2][..]));
        let w = st.load("w", DType::F32, &Device::Cpu).unwrap();
        assert_eq!(w.to_vec2::<f32>().unwrap(), vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let h = st.load_shaped("h", &[2], DType::F32, &Device::Cpu).unwrap();
        assert_eq!(h.to_vec1::<f32>().unwrap(), vec![1.0, 1.0]);
        assert!(st.load_shaped("h", &[3], DType::F32, &Device::Cpu).is_err());
        assert!(st.load("missing", DType::F32, &Device::Cpu).is_err());
        // Offsets past the end, a shape that doesn't match its bytes, garbage.
        write(&p, r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,64]}}"#, &data);
        assert!(SafeTensors::open(&p).is_err());
        write(&p, r#"{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,16]}}"#, &data);
        assert!(SafeTensors::open(&p).is_err());
        std::fs::write(&p, b"not a checkpoint at all").unwrap();
        assert!(SafeTensors::open(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A weight past f16's range refuses an f16 load (the model then loads f32);
    /// the same tensor loads as f32 / bf16, and an in-range one as f16.
    #[test]
    fn a_weight_beyond_f16_refuses_an_f16_load() {
        let dir = crate::testutil::temp("safetensors-f16");
        let p = dir.join("c.safetensors");
        let data: Vec<u8> = [1f32, 1.0e6, 0.5, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        write(&p, r#"{"big":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"ok":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#, &data);
        let mut st = SafeTensors::open(&p).unwrap();
        let e = st.load("big", DType::F16, &Device::Cpu).unwrap_err().to_string();
        assert!(e.contains(NOT_FINITE_IN_F16) && e.contains("big"), "{e}");
        assert_eq!(st.load("big", DType::F32, &Device::Cpu).unwrap().to_vec1::<f32>().unwrap(), vec![1.0, 1.0e6]);
        assert!(st.load("big", DType::BF16, &Device::Cpu).is_ok());
        let ok = st.load("ok", DType::F16, &Device::Cpu).unwrap().to_dtype(DType::F32).unwrap();
        assert_eq!(ok.to_vec1::<f32>().unwrap(), vec![0.5, -2.0]);
        assert!(is_not_finite_in_f16(&e));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streamed_var_builder_reads_named_tensors_with_their_shape() {
        let dir = crate::testutil::temp("safetensors-vb");
        let p = dir.join("b.safetensors");
        let data: Vec<u8> = [1f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        write(&p, r#"{"layer.w":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}"#, &data);
        let vb = Streamed::var_builder(&p, DType::F32, &Device::Cpu).unwrap();
        assert!(vb.contains_tensor("layer.w"));
        assert!(!vb.contains_tensor("layer.b"));
        assert_eq!(vb.pp("layer").get(3, "w").unwrap().to_vec1::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);
        assert!(vb.get(4, "layer.w").is_err());
        assert!(vb.get(3, "layer.b").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 1.0 as IEEE half, little-endian.
    fn half_one() -> [u8; 2] {
        0x3c00u16.to_le_bytes()
    }
}
