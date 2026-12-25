//! The Candle dtype a speech model loads in on the engine's device: the table is
//! [`effectcraft_ml_protocol::precision`] (bf16 where the card has it, Whisper f16 and Qwen3-TTS
//! its rung without, f32 on the CPU). An f16 load that meets a weight past f16's range
//! ([`crate::weights::NOT_FINITE_IN_F16`]) loads f32 instead ([`load`]).

use candle_core::DType;
pub use effectcraft_ml_protocol::precision::{Precision, SpeechModel};

use crate::engine::JobError;

/// What `model` runs in on `device`.
pub fn of(device: &crate::device::Device, model: SpeechModel) -> Precision {
    effectcraft_ml_protocol::precision::speech_precision(model, device.is_cuda(), device.kernels.bf16)
}

pub fn dtype(p: Precision) -> DType {
    match p {
        Precision::Bf16 => DType::BF16,
        Precision::F16 => DType::F16,
        Precision::F32 => DType::F32,
    }
}

/// `load` at `p`; at f16, a load refused for a weight past f16's range is done again at f32.
/// Returns the model and the precision it loaded at.
pub fn load<T>(p: Precision, what: &str, load: impl Fn(DType) -> Result<T, JobError>) -> Result<(T, Precision), JobError> {
    match load(dtype(p)) {
        Err(e) if p == Precision::F16 && crate::weights::is_not_finite_in_f16(&e.to_string()) => {
            log::warn!("{what}: {e}; loading it in f32");
            Ok((load(DType::F32)?, Precision::F32))
        }
        r => r.map(|m| (m, p)),
    }
}

/// `t` (a model's output) unless it holds an inf or a NaN: a half-precision run
/// that overflowed fails its job instead of returning garbage.
pub fn finite_or_fail(t: candle_core::Tensor, what: &str, p: &str) -> candle_core::Result<candle_core::Tensor> {
    if crate::weights::finite(&t)? {
        return Ok(t);
    }
    candle_core::bail!("{what} came out non-finite in {p} (the model overflowed this precision)")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// A Turing-like device (CUDA, no bf16) runs Whisper in f16; the CPU f32.
    #[test]
    fn the_device_decides_the_precision() {
        assert_eq!(of(&crate::device::Device::cpu(), SpeechModel::Whisper), Precision::F32);
        assert_eq!(dtype(Precision::F16), DType::F16);
        assert_eq!(dtype(Precision::Bf16), DType::BF16);
    }

    /// An inf or a NaN in an output fails; a finite one passes through.
    #[test]
    fn a_non_finite_output_fails() {
        let dev = candle_core::Device::Cpu;
        let ok = candle_core::Tensor::new(&[1f32, -2.0], &dev).unwrap();
        assert!(finite_or_fail(ok, "x", "f16").is_ok());
        for bad in [f32::INFINITY, f32::NAN] {
            let t = candle_core::Tensor::new(&[1f32, bad], &dev).unwrap();
            let e = finite_or_fail(t, "Whisper's logits", "f16").unwrap_err().to_string();
            assert!(e.contains("non-finite in f16") && e.contains("Whisper"), "{e}");
        }
    }

    /// An f16 load refused for a weight past f16's range loads f32; other errors stay errors.
    #[test]
    fn an_f16_load_past_its_range_falls_back_to_f32() {
        let refused = |d: DType| if d == DType::F16 { Err(JobError::from_message(format!("w {}", crate::weights::NOT_FINITE_IN_F16))) } else { Ok(d) };
        assert_eq!(load(Precision::F16, "m", refused).unwrap(), (DType::F32, Precision::F32));
        assert_eq!(load(Precision::Bf16, "m", Ok::<_, JobError>).unwrap(), (DType::BF16, Precision::Bf16));
        assert!(load(Precision::F16, "m", |_| Err::<DType, _>(JobError::internal("disk"))).is_err());
    }
}
