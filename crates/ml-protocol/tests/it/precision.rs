//! The precision table, its names and the bf16 fit.

use effectcraft_ml_protocol::precision::{Precision, QWEN3_WITHOUT_BF16, SpeechModel, bf16_fits, cost_suffix, engine_tag, speech_precision, whisper_tag};
use effectcraft_ml_protocol::{GpuKernels, KernelProbe};

/// The CPU runs f32; a bf16 card (and an unprobed one) keeps bf16; a card without bf16 runs
/// Whisper in f16 and Qwen3 in its rung.
#[test]
fn each_model_runs_in_the_cards_precision() {
    use SpeechModel::{Qwen3, Whisper};
    for m in [Whisper, Qwen3] {
        assert_eq!(speech_precision(m, false, None), Precision::F32);
        assert_eq!(speech_precision(m, false, Some(false)), Precision::F32);
        assert_eq!(speech_precision(m, true, Some(true)), Precision::Bf16);
        assert_eq!(speech_precision(m, true, None), Precision::Bf16, "unprobed: as before 3424");
    }
    assert_eq!(speech_precision(Whisper, true, Some(false)), Precision::F16);
    assert_eq!(speech_precision(Qwen3, true, Some(false)), QWEN3_WITHOUT_BF16);
    assert_ne!(QWEN3_WITHOUT_BF16, Precision::Bf16);
}

/// bf16 and the CPU carry no word (their names stay those of earlier versions); f16 / f32 on CUDA do,
/// and the word is read back from an engine string (also after the aligner's suffix).
#[test]
fn only_what_isnt_bf16_on_cuda_is_named() {
    assert_eq!(Precision::Bf16.tag(true), None);
    assert_eq!(Precision::F32.tag(false), None);
    assert_eq!(Precision::F16.tag(true), Some("f16"));
    assert_eq!(Precision::F32.tag(true), Some("f32"));
    assert_eq!(engine_tag("whisper large-v3-turbo accurate"), "");
    assert_eq!(engine_tag("whisper large-v3-turbo accurate f16 + mms-fa"), "f16");
    assert_eq!(engine_tag("whisper small fast f32"), "f32");
    assert_eq!(engine_tag(""), "");
}

/// The read's guess from a worker's `ready`: f16 only for a CUDA worker whose kernels lack bf16.
#[test]
fn the_whisper_tag_follows_ready() {
    let turing = GpuKernels { bf16: Some(false), kernel_probe: Some(KernelProbe::pass()), ..GpuKernels::default() };
    assert_eq!(whisper_tag(&turing), "f16");
    assert_eq!(whisper_tag(&GpuKernels { bf16: Some(true), ..turing.clone() }), "");
    assert_eq!(whisper_tag(&GpuKernels::default()), "", "an older worker or the CPU");
    let failed = GpuKernels { kernel_probe: Some(KernelProbe::fail(effectcraft_ml_protocol::ProbeKind::Arch, "x")), ..turing };
    assert_eq!(whisper_tag(&failed), "", "the self-test failed: Candle on the CPU");
}

/// bf16 is decided from the fit: compute 8.0+ and kernels built for sm_80+ that load there.
#[test]
fn bf16_follows_the_fit() {
    assert!(bf16_fits((12, 0), "sm_120a"));
    assert!(bf16_fits((8, 6), "sm_80"));
    assert!(!bf16_fits((7, 5), "sm_75"));
    assert!(!bf16_fits((12, 0), "sm_75"), "the sm75 worker on a bf16 card has no bf16 arithmetic");
    assert!(!bf16_fits((7, 5), "sm_120a"));
    assert!(!bf16_fits((8, 9), "sm_120a"), "an arch-specific target on another card");
    assert!(!bf16_fits((12, 0), "garbage"));
}

/// The cost key's suffix: none with bf16 (the key of earlier versions), the rung of each model without.
#[test]
fn the_cost_suffix_names_the_rungs() {
    assert_eq!(cost_suffix(Some(true)), "");
    assert_eq!(cost_suffix(None), "");
    let s = cost_suffix(Some(false));
    assert_eq!(s, format!("+bf16:false+whisper:f16+qwen3:{}", QWEN3_WITHOUT_BF16.name()));
}
