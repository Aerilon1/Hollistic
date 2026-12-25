//! per-stage timers for the speech commands. A request with `timings: true`
//! makes `recognise` and `align` fill a [`Timings`] and return it in the reply; the Captions
//! benchmarks (and the speed packages after them) read the stages from there. Without the flag
//! no timer exists, so the normal path pays one `Option` check per stage.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// The stage names the speech commands use.
pub const VAD: &str = "vad";
pub const MEL: &str = "mel";
pub const ENCODER: &str = "encoder";
pub const DECODE: &str = "decode";
pub const DTW: &str = "dtw";
pub const EMISSION: &str = "emission";
pub const VITERBI: &str = "viterbi";

/// Seconds and call count per stage name.
#[derive(Debug, Default)]
pub struct Timings {
    stages: Mutex<BTreeMap<&'static str, (f64, u64)>>,
}

impl Timings {
    pub fn new() -> Timings {
        Timings::default()
    }

    /// Start timing `name`; the elapsed time is added when the guard drops.
    pub fn stage(&self, name: &'static str) -> Guard<'_> {
        Guard { timings: self, name, start: Instant::now() }
    }

    /// Add `seconds` to `name` (one more call).
    pub fn add(&self, name: &'static str, seconds: f64) {
        let mut stages = self.stages.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = stages.entry(name).or_insert((0.0, 0));
        entry.0 += seconds;
        entry.1 += 1;
    }

    /// Total seconds of `name`; `None` when the stage never ran.
    pub fn seconds(&self, name: &str) -> Option<f64> {
        self.stages.lock().unwrap_or_else(PoisonError::into_inner).get(name).map(|s| s.0)
    }

    /// How many times `name` ran.
    pub fn calls(&self, name: &str) -> u64 {
        self.stages.lock().unwrap_or_else(PoisonError::into_inner).get(name).map_or(0, |s| s.1)
    }

    /// The reply's `timings` object: stage → seconds, the stages that ran.
    pub fn to_map(&self) -> BTreeMap<String, f64> {
        self.stages.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|(k, v)| ((*k).to_string(), v.0)).collect()
    }
}

/// Adds the time since [`Timings::stage`] to its stage when dropped.
#[must_use = "the stage is timed until the guard drops"]
pub struct Guard<'a> {
    timings: &'a Timings,
    name: &'static str,
    start: Instant,
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.timings.add(self.name, self.start.elapsed().as_secs_f64());
    }
}

/// [`Timings::stage`] when timings are on, else nothing.
pub fn stage<'a>(timings: Option<&'a Timings>, name: &'static str) -> Option<Guard<'a>> {
    timings.map(|t| t.stage(name))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn timings_add_up() {
        let t = Timings::new();
        {
            let _a = t.stage(ENCODER);
            std::thread::sleep(Duration::from_millis(15));
        }
        {
            let _b = t.stage(ENCODER);
            std::thread::sleep(Duration::from_millis(15));
        }
        {
            let _c = t.stage(DECODE);
        }
        assert_eq!(t.calls(ENCODER), 2);
        assert!(t.seconds(ENCODER).unwrap() >= 0.029, "two guards of one stage sum: {:?}", t.seconds(ENCODER));
        assert_eq!(t.calls(DECODE), 1);
        // An unused stage is absent, from the accessors and from the reply's map.
        assert_eq!(t.seconds(DTW), None);
        assert_eq!(t.calls(DTW), 0);
        let map = t.to_map();
        assert_eq!(map.keys().map(String::as_str).collect::<Vec<_>>(), vec!["decode", "encoder"]);
        assert!((map["encoder"] - t.seconds(ENCODER).unwrap()).abs() < 1e-12);
    }

    #[test]
    fn no_timings_means_no_guard() {
        assert!(stage(None, VAD).is_none());
        let t = Timings::new();
        drop(stage(Some(&t), VAD));
        assert_eq!(t.calls(VAD), 1);
    }
}
