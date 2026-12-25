//! The precision the worker's Candle speech models run in on a card, one table for
//! the worker (which loads them) and the host (which names the transcript cache after it).
//!
//! Candle's kernels have bf16 arithmetic only for `__CUDA_ARCH__ >= 800` (the vendored
//! `candle-kernels`), so a card below compute 8.0 (Turing: the sm75 worker) runs Whisper in f16
//! (f32 large-v3 doesn't fit 6 GB) and Qwen3-TTS in [`QWEN3_WITHOUT_BF16`]. A card with
//! bf16 keeps it, as in earlier versions; the CPU runs f32. What isn't bf16 on CUDA is named: a `" f16"`
//! word in the recogniser's `engine` and a tag in the transcript cache name, so a transcript or a
//! cost measured at one precision is never taken for another's. Alignment and ECAPA always
//! run f32 and aren't in the table.

use crate::kernels::{GpuKernels, kernel_arch_fits};

/// A Candle speech model whose precision follows the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechModel {
    Whisper,
    Qwen3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    F16,
    F32,
}

/// Qwen3-TTS on a card without bf16: f32, as the GPU-turn trial decided (2026-11-08,
/// the sm75 worker on the 2080 Ti against the 5060 Ti's bf16): in f16 every 0.6B take overflowed
/// (its logits went non-finite at once) and two of ten 1.7B takes (VoiceDesign) drifted past the
/// thresholds. f32 takes twice the video memory: a later step picks 0.6B on cards under 8 GB.
pub const QWEN3_WITHOUT_BF16: Precision = Precision::F32;

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Bf16 => "bf16",
            Precision::F16 => "f16",
            Precision::F32 => "f32",
        }
    }

    /// The word a model run at this precision on CUDA (`cuda`) is named by: none for bf16 and for
    /// the CPU, so their names are those of earlier versions.
    pub fn tag(self, cuda: bool) -> Option<&'static str> {
        (cuda && self != Precision::Bf16).then(|| self.name())
    }
}

/// What `model` runs in: f32 on the CPU; on CUDA bf16 unless the kernels lack it (`bf16 ==
/// Some(false)`; `None`, not probed, keeps bf16 as in earlier versions), then the model's half precision.
pub fn speech_precision(model: SpeechModel, cuda: bool, bf16: Option<bool>) -> Precision {
    match (cuda, bf16, model) {
        (false, _, _) => Precision::F32,
        (true, Some(false), SpeechModel::Whisper) => Precision::F16,
        (true, Some(false), SpeechModel::Qwen3) => QWEN3_WITHOUT_BF16,
        (true, _, _) => Precision::Bf16,
    }
}

/// Whether kernels built for `arch` have bf16 arithmetic on a card of compute capability `cc`:
/// both at 8.0 or newer, and the kernels load there. Decided from the fit, not from a probe, so a
/// transient probe failure never moves a bf16 card to f16.
pub fn bf16_fits(cc: (u32, u32), arch: &str) -> bool {
    let a = arch.trim().to_ascii_lowercase();
    let a = a.strip_prefix("sm_").or_else(|| a.strip_prefix("compute_")).unwrap_or(&a);
    let digits: String = a.chars().take_while(char::is_ascii_digit).collect();
    let built = digits.parse::<u32>().unwrap_or(0);
    cc.0 >= 8 && built >= 80 && kernel_arch_fits(cc, arch)
}

/// The precision word of a recogniser `engine` (`"whisper large-v3-turbo accurate f16 + mms"` →
/// `"f16"`); `""` when it names none (bf16, the CPU, in earlier versions).
pub fn engine_tag(engine: &str) -> &str {
    engine.split_whitespace().find(|w| matches!(*w, "f16" | "f32")).unwrap_or("")
}

/// The tag Whisper's transcripts get from a worker whose `ready` said `k` (Candle on CUDA when the
/// self-test passed and bf16 was decided); `""` for bf16, the CPU or an older worker.
pub fn whisper_tag(k: &GpuKernels) -> &'static str {
    let cuda = k.kernel_probe.as_ref().is_some_and(|p| p.pass) && k.bf16.is_some();
    speech_precision(SpeechModel::Whisper, cuda, k.bf16).tag(cuda).unwrap_or("")
}

/// The cost table's build suffix for a worker whose kernels say `bf16`: none with bf16 (the key of
/// in earlier versions), else the precision of each speech model (`+bf16:false+whisper:f16+qwen3:f16`), so
/// numbers measured at another precision start fresh.
pub fn cost_suffix(bf16: Option<bool>) -> String {
    if bf16 != Some(false) {
        return String::new();
    }
    let w = speech_precision(SpeechModel::Whisper, true, bf16).name();
    let q = speech_precision(SpeechModel::Qwen3, true, bf16).name();
    format!("+bf16:false+whisper:{w}+qwen3:{q}")
}
