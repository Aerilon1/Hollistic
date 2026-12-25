//! The hardware allowance as the worker gets it (`hello.allowance`, and
//! `EFFECTCRAFT_ALLOWANCE` as JSON when the host starts a worker): how much of the machine the AI
//! models may use. Every field is optional and absent means "as before", so Settings ▸ Memory &
//! CPU ▸ Hardware Allowance ▸ Automatic is `{}` and changes nothing. [`crate::PROTOCOL`] stays 1.
//!
//! [`duty_rest`] is the GPU % rule both sides pace their background work by.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// What the worker may use (see the module docs). Bytes are bytes; the host has already applied
/// the presets' shares and the clamps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Allowance {
    /// The video memory Hollistic as a whole may use (bytes), the editor's share included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram: Option<u64>,
    /// The same as a share of the card in per mille, when the host doesn't know the card's size
    /// yet (the worker does). [`Allowance::vram`] wins when both are given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_permille: Option<u32>,
    /// The editor's own GPU budgets (bytes): the AI models get the allowance less this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_vram: Option<u64>,
    /// The system RAM the AI models may plan with on a worker without CUDA (bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram: Option<u64>,
    /// The share of the time the worker's model work may keep the GPU busy, 10-100 (a duty
    /// cycle: it rests between requests, see [`duty_rest`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_percent: Option<u8>,
    /// CPU threads for the models' CPU work, of the logical cores (Candle's through
    /// `RAYON_NUM_THREADS` when the host starts the worker; ONNX Runtime's intra-op threads get
    /// the same share of the physical cores, its own default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u32>,
}

impl Allowance {
    /// Automatic: nothing limited.
    pub fn is_unlimited(&self) -> bool {
        *self == Allowance::default()
    }

    /// The GPU share in effect (100 without one), clamped to 10-100.
    pub fn gpu_share(&self) -> u8 {
        self.gpu_percent.map_or(100, |p| p.clamp(MIN_PERCENT, 100))
    }
}

/// The least GPU or CPU share a setting may ask for.
pub const MIN_PERCENT: u8 = 10;

/// The longest single rest (a very long request at a low share would otherwise hold the next one
/// back for many minutes).
pub const MAX_REST: Duration = Duration::from_secs(60);

/// How long to rest after `busy` of work so the busy share stays near `percent`:
/// `busy × (100 − p) / p`, at most [`MAX_REST`]; 100 % (or more) rests not at all.
pub fn duty_rest(busy: Duration, percent: u8) -> Duration {
    let p = u32::from(percent.clamp(MIN_PERCENT, 100));
    if p >= 100 {
        return Duration::ZERO;
    }
    let rest = busy.saturating_mul(100 - p) / p;
    rest.min(MAX_REST)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_is_an_empty_object_and_round_trips() {
        assert_eq!(serde_json::to_string(&Allowance::default()).ok().as_deref(), Some("{}"));
        assert!(Allowance::default().is_unlimited());
        let a = Allowance { vram: Some(8 << 30), editor_vram: Some(1 << 30), ram: None, gpu_percent: Some(50), cpu_threads: Some(6), vram_permille: None };
        let text = serde_json::to_string(&a).unwrap_or_default();
        assert_eq!(text, r#"{"vram":8589934592,"editorVram":1073741824,"gpuPercent":50,"cpuThreads":6}"#);
        assert_eq!(serde_json::from_str::<Allowance>(&text).ok(), Some(a));
        // An older host's (or a newer one's) unknown field is ignored.
        assert_eq!(serde_json::from_str::<Allowance>(r#"{"later":1}"#).ok(), Some(Allowance::default()));
    }

    #[test]
    fn the_rest_keeps_the_busy_share_near_the_percentage() {
        let t = Duration::from_millis(200);
        assert_eq!(duty_rest(t, 100), Duration::ZERO);
        assert_eq!(duty_rest(t, 50), t, "50 %: as long as the work");
        assert_eq!(duty_rest(t, 80), Duration::from_millis(50));
        assert_eq!(duty_rest(t, 25), Duration::from_millis(600));
        assert_eq!(duty_rest(t, 1), duty_rest(t, MIN_PERCENT), "clamped to 10 %");
        assert_eq!(duty_rest(Duration::from_secs(600), 10), MAX_REST);
        assert_eq!(Allowance { gpu_percent: Some(5), ..Allowance::default() }.gpu_share(), 10);
        assert_eq!(Allowance::default().gpu_share(), 100);
    }
}
