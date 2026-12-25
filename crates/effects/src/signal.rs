//! The signature effects' continuous-time random signal.
//!
//! [`sig`] is a pure function of (seed, time, settings): Flicker, Jolt and Pin Field read one value
//! per frame from it, and motion-blur sub-samples read it between frames. It never keeps state,
//! so frames rendered in any order, on any thread or at any frame rate agree:
//!
//! - Time is cut into cells of `1 / frequency` seconds (lattice index `floor(t · frequency)`).
//! - Every random number is a hash of (seed, cell index, stream), never a running generator.
//! - The value of a cell interpolates to the next one ([`SignalParams::smoothness`]), so times
//!   between frames are defined too.
//!
//! The arithmetic is `f64` throughout; the result is handed to a GPU kernel as a uniform (one
//! value per frame), so there is no WGSL port.
//!
//! The seed of an effect instance is [`seed`]`(Seed parameter, EffectCtx::seed)`, its time
//! `EffectCtx::time` (layer time).

/// The waveform of a [`SignalMode::Periodic`] signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wave {
    /// `0.5 − 0.5 cos(2π x)`: 0 at the start of each cell, 1 half-way.
    Sine,
    /// 1 for the first half of each cell, 0 for the second.
    Square,
    /// Rises from 0 to 1 over each cell.
    Saw,
}

/// How [`sig`] moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalMode {
    /// Fractal noise: [`SignalParams::octaves`] layers of value noise, each twice the frequency
    /// of the one before, weighted by [`SignalParams::roughness`].
    Smooth,
    /// A new random value every cell (one octave), gliding into the next one over the last
    /// [`SignalParams::smoothness`] of the cell.
    RandomHold,
    /// Random events: a cell starts one with [`SignalParams::probability`]; an event rises over
    /// [`SignalParams::attack`] seconds, holds to the end of its cell and falls over
    /// [`SignalParams::decay`] seconds (overlapping events take the larger value).
    Burst,
    /// A regular wave, one period per cell.
    Periodic(Wave),
    /// A flash in the first half of each cell, each flash happening with
    /// [`SignalParams::probability`] (1 = a regular strobe), hard edges.
    Strobe,
}

/// The settings of [`sig`] (the shared parameter group of the effects that use it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalParams {
    pub mode: SignalMode,
    /// Cells per second (Hz). 0 or less holds one value forever.
    pub frequency: f64,
    /// The fraction of each cell spent gliding to the next value, 0..=1 (0 = steps, 1 = a
    /// continuous quintic curve). Smooth and Random Hold.
    pub smoothness: f64,
    /// Noise layers, 1..=8 (Smooth).
    pub octaves: u32,
    /// The weight of each further octave relative to the one before, 0..=1 (Smooth).
    pub roughness: f64,
    /// −1..=1: pushes values towards `min` (< 0) or `max` (> 0); 0 leaves them.
    pub bias: f64,
    /// The output range.
    pub min: f64,
    pub max: f64,
    /// The chance that a cell has an event (Burst) or a flash (Strobe), 0..=1.
    pub probability: f64,
    /// Burst rise and fall times in seconds.
    pub attack: f64,
    pub decay: f64,
}

impl Default for SignalParams {
    fn default() -> Self {
        SignalParams {
            mode: SignalMode::Smooth,
            frequency: 2.0,
            smoothness: 1.0,
            octaves: 1,
            roughness: 0.5,
            bias: 0.0,
            min: 0.0,
            max: 1.0,
            probability: 0.5,
            attack: 0.0,
            decay: 0.0,
        }
    }
}

/// Burst events looked back over for their decay tails (cells; bounds the work per value).
const MAX_TAIL_CELLS: i64 = 256;

/// Random streams (so the octaves and the event rolls don't share numbers).
const STREAM_BURST: u64 = 0x100;
const STREAM_STROBE: u64 = 0x200;

/// The instance seed of an effect: its Seed parameter mixed with `EffectCtx::seed` (stable per
/// instance), so two instances with the same Seed still differ, and changing Seed changes it.
pub fn seed(user_seed: f64, instance: u32) -> u64 {
    let user = if user_seed.is_finite() { user_seed.round() as i64 as u64 } else { 0 };
    mix(mix(user) ^ (u64::from(instance) << 1 | 1))
}

/// The signal at layer time `t_seconds` (see the module docs). The result lies in
/// `[min, max]` (or `[max, min]` when `max < min`); a time that is not finite gives `min`.
pub fn sig(seed: u64, t_seconds: f64, p: &SignalParams) -> f32 {
    let x = t_seconds * p.frequency.max(0.0);
    if !x.is_finite() {
        return p.min as f32;
    }
    let v = match p.mode {
        SignalMode::Smooth => smooth(seed, x, p),
        SignalMode::RandomHold => glide(seed, x, 0, p.smoothness),
        SignalMode::Burst => burst(seed, t_seconds, p),
        SignalMode::Periodic(w) => periodic(w, x),
        SignalMode::Strobe => strobe(seed, x, p.probability),
    };
    let v = bias(v.clamp(0.0, 1.0), p.bias);
    (p.min + (p.max - p.min) * v) as f32
}

/// splitmix64's finaliser.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A uniform number in `[0, 1)` from (seed, cell index, stream).
fn hash01(seed: u64, index: i64, stream: u64) -> f64 {
    let h = mix(mix(seed.wrapping_add(stream.wrapping_mul(0x9e37_79b9_7f4a_7c15))) ^ index as u64);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Lattice index and position inside the cell of `x`.
fn cell(x: f64) -> (i64, f64) {
    let i = x.floor();
    (i as i64, x - i)
}

/// 6t⁵ − 15t⁴ + 10t³.
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Inside a cell (`f` in [0, 1)): 0 while held, then a quintic ramp over the last `smoothness`
/// of the cell.
fn ease(f: f64, smoothness: f64) -> f64 {
    let s = smoothness.clamp(0.0, 1.0);
    if s <= 0.0 {
        return 0.0;
    }
    quintic(((f - (1.0 - s)) / s).clamp(0.0, 1.0))
}

/// One octave of value noise at `x`.
fn glide(seed: u64, x: f64, octave: u64, smoothness: f64) -> f64 {
    let (i, f) = cell(x);
    let a = hash01(seed, i, octave);
    let b = hash01(seed, i.wrapping_add(1), octave);
    a + (b - a) * ease(f, smoothness)
}

fn smooth(seed: u64, x: f64, p: &SignalParams) -> f64 {
    let octaves = p.octaves.clamp(1, 8);
    let rough = p.roughness.clamp(0.0, 1.0);
    let (mut sum, mut total, mut amp, mut freq) = (0.0, 0.0, 1.0, 1.0);
    for o in 0..octaves {
        sum += amp * glide(seed, x * freq, u64::from(o), p.smoothness);
        total += amp;
        amp *= rough;
        freq *= 2.0;
    }
    if total > 0.0 { sum / total } else { 0.0 }
}

/// Whether cell `i` starts a Burst event.
fn event(seed: u64, i: i64, probability: f64) -> bool {
    hash01(seed, i, STREAM_BURST) < probability.clamp(0.0, 1.0)
}

/// Whether Burst cell `i` starts an event (Jolt's Generator reads the cells one
/// by one: each event gets its own targets).
pub fn burst_event(seed: u64, i: i64, probability: f64) -> bool {
    event(seed, i, probability)
}

/// A uniform number in `[0, 1)` from (seed, index, stream): per-event random
/// targets (Jolt). Streams below `0x100` are the octaves, `0x100` / `0x200` Burst and Strobe.
pub fn hash_unit(seed: u64, index: i64, stream: u64) -> f64 {
    hash01(seed, index, stream)
}

fn burst(seed: u64, t: f64, p: &SignalParams) -> f64 {
    let freq = p.frequency;
    if freq <= 0.0 {
        return if event(seed, 0, p.probability) { 1.0 } else { 0.0 };
    }
    let (i, _) = cell(t * freq);
    let decay = p.decay.max(0.0);
    let attack = p.attack.max(0.0);
    let back = ((decay * freq).ceil() as i64).clamp(0, MAX_TAIL_CELLS);
    let mut v: f64 = 0.0;
    for k in (0..=back).map(|d| i.saturating_sub(d)) {
        if !event(seed, k, p.probability) {
            continue;
        }
        let start = k as f64 / freq;
        let end = (k as f64 + 1.0) / freq;
        let e = if t < end {
            if attack > 0.0 { ((t - start) / attack).clamp(0.0, 1.0) } else { 1.0 }
        } else if decay > 0.0 {
            // The level the attack reached by the end of the cell, then a linear fall.
            let top = if attack > 0.0 { ((end - start) / attack).min(1.0) } else { 1.0 };
            top * (1.0 - (t - end) / decay).max(0.0)
        } else {
            0.0
        };
        v = v.max(e);
        if v >= 1.0 {
            break;
        }
    }
    v
}

fn periodic(w: Wave, x: f64) -> f64 {
    let f = x - x.floor();
    match w {
        Wave::Sine => 0.5 - 0.5 * (std::f64::consts::TAU * f).cos(),
        Wave::Square => {
            if f < 0.5 {
                1.0
            } else {
                0.0
            }
        }
        Wave::Saw => f,
    }
}

fn strobe(seed: u64, x: f64, probability: f64) -> f64 {
    let (i, f) = cell(x);
    if f < 0.5 && hash01(seed, i, STREAM_STROBE) < probability.clamp(0.0, 1.0) { 1.0 } else { 0.0 }
}

/// Schlick's bias curve with `g = (bias + 1) / 2` (0.5 = identity); keeps 0 and 1.
fn bias(v: f64, bias: f64) -> f64 {
    if bias == 0.0 || !bias.is_finite() {
        return v;
    }
    let g = ((bias.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.001, 0.999);
    v / ((1.0 / g - 2.0) * (1.0 - v) + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_MODES: [SignalMode; 7] = [
        SignalMode::Smooth,
        SignalMode::RandomHold,
        SignalMode::Burst,
        SignalMode::Periodic(Wave::Sine),
        SignalMode::Periodic(Wave::Square),
        SignalMode::Periodic(Wave::Saw),
        SignalMode::Strobe,
    ];

    fn params(mode: SignalMode) -> SignalParams {
        SignalParams {
            mode,
            frequency: 3.0,
            octaves: 3,
            smoothness: 0.6,
            attack: 0.05,
            decay: 0.4,
            probability: 0.4,
            min: -2.0,
            max: 5.0,
            ..Default::default()
        }
    }

    /// A deterministic permutation of `0..n` (Fisher–Yates on an LCG; no `rand` here).
    fn shuffled(n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        let mut s: u64 = 0x2545_f491_4f6c_dd1d;
        for i in (1..n).rev() {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let j = (s >> 33) as usize % (i + 1);
            v.swap(i, j);
        }
        v
    }

    #[test]
    fn same_inputs_same_output() {
        for mode in ALL_MODES {
            let p = params(mode);
            for k in 0..500 {
                let t = k as f64 * 0.0137 - 1.0;
                assert_eq!(sig(77, t, &p).to_bits(), sig(77, t, &p).to_bits(), "{mode:?} at {t}");
            }
        }
        // Another seed gives another signal.
        let p = params(SignalMode::Smooth);
        assert!((0..100).any(|k| sig(1, k as f64 * 0.1, &p) != sig(2, k as f64 * 0.1, &p)));
    }

    #[test]
    fn random_order_equals_in_order() {
        for mode in ALL_MODES {
            let p = params(mode);
            let s = seed(5.0, 1234);
            let in_order: Vec<u32> = (0..10_000).map(|f| sig(s, f as f64 / 30.0, &p).to_bits()).collect();
            for f in shuffled(10_000) {
                assert_eq!(sig(s, f as f64 / 30.0, &p).to_bits(), in_order[f], "{mode:?} frame {f}");
            }
        }
    }

    #[test]
    fn fps_independent() {
        // 24 and 60 fps share every 12th of a second: frame 2k at 24 fps and 5k at 60 fps.
        for mode in ALL_MODES {
            let p = params(mode);
            for k in 0..2_000i64 {
                let a = sig(9, (2 * k) as f64 / 24.0, &p);
                let b = sig(9, (5 * k) as f64 / 60.0, &p);
                assert_eq!(a.to_bits(), b.to_bits(), "{mode:?} at {k}/12 s");
            }
        }
    }

    #[test]
    fn sub_frame_times_are_defined() {
        for mode in ALL_MODES {
            let p = params(mode);
            for k in 0..24 * 8 * 4 {
                let v = sig(3, k as f64 / (24.0 * 8.0), &p);
                assert!(v.is_finite() && (-2.0..=5.0).contains(&v), "{mode:?}: {v} at sub-sample {k}");
            }
        }
        // Smooth noise interpolates between frames: no jump larger than its slope allows.
        let p = SignalParams { frequency: 2.0, octaves: 3, ..Default::default() };
        let step = 1.0 / (24.0 * 8.0);
        for k in 0..24 * 8 * 10 {
            let t = k as f64 * step;
            let d = (sig(3, t + step, &p) - sig(3, t, &p)).abs();
            assert!(d < 0.1, "a jump of {d} between sub-samples at {t}");
        }
    }

    #[test]
    fn burst_on_fraction() {
        for prob in [0.1, 0.3, 0.7] {
            let p = SignalParams { mode: SignalMode::Burst, frequency: 1.0, probability: prob, attack: 0.0, decay: 0.0, ..Default::default() };
            let on = (0..10_000).filter(|k| sig(42, *k as f64 + 0.5, &p) > 0.5).count();
            let frac = on as f64 / 10_000.0;
            assert!((frac - prob).abs() <= 0.02, "probability {prob}: on {frac}");
        }
    }

    #[test]
    fn burst_envelope_rises_and_falls() {
        let p = SignalParams { mode: SignalMode::Burst, frequency: 1.0, probability: 1.0, attack: 0.5, decay: 0.0, ..Default::default() };
        // Every cell has an event (no tails): half-way up the attack is 0.5, after it 1.
        assert!((sig(1, 10.25, &p) - 0.5).abs() < 1e-6);
        assert!((sig(1, 10.75, &p) - 1.0).abs() < 1e-6);
        // An isolated event (a cell found by hash with no event in the three after it).
        let q = SignalParams { probability: 0.05, attack: 0.0, decay: 2.0, ..p };
        let k = (0..10_000i64).find(|k| event(8, *k, 0.05) && !(1..=3).any(|d| event(8, k + d, 0.05))).expect("an isolated event");
        let t_end = (k + 1) as f64;
        assert!((sig(8, t_end - 0.1, &q) - 1.0).abs() < 1e-6, "held to the end of its cell");
        assert!((sig(8, t_end + 1.0, &q) - 0.5).abs() < 1e-6, "half-way through the decay");
        assert!(sig(8, t_end + 2.5, &q).abs() < 1e-6, "gone after the decay");
    }

    #[test]
    fn periodic_and_strobe_shapes() {
        let sine = SignalParams { mode: SignalMode::Periodic(Wave::Sine), frequency: 1.0, ..Default::default() };
        assert!(sig(0, 0.0, &sine).abs() < 1e-6);
        assert!((sig(0, 0.5, &sine) - 1.0).abs() < 1e-6);
        let saw = SignalParams { mode: SignalMode::Periodic(Wave::Saw), frequency: 2.0, ..Default::default() };
        assert!((sig(0, 0.125, &saw) - 0.25).abs() < 1e-6);
        let strobe = SignalParams { mode: SignalMode::Strobe, frequency: 4.0, probability: 1.0, ..Default::default() };
        assert_eq!(sig(0, 0.05, &strobe), 1.0);
        assert_eq!(sig(0, 0.2, &strobe), 0.0);
    }

    #[test]
    fn hold_steps_without_smoothness() {
        let p = SignalParams { mode: SignalMode::RandomHold, frequency: 1.0, smoothness: 0.0, ..Default::default() };
        assert_eq!(sig(4, 3.1, &p), sig(4, 3.9, &p), "held inside a cell");
        assert_ne!(sig(4, 3.9, &p), sig(4, 4.1, &p), "a new value in the next cell");
    }

    #[test]
    fn bias_keeps_the_range_and_moves_the_middle() {
        assert_eq!(bias(0.0, 0.7), 0.0);
        assert!((bias(1.0, -0.7) - 1.0).abs() < 1e-12);
        assert!(bias(0.5, 0.5) > 0.5 && bias(0.5, -0.5) < 0.5);
        assert_eq!(bias(0.3, 0.0), 0.3);
    }

    #[test]
    fn seed_mixes_both_parts() {
        assert_ne!(seed(1.0, 7), seed(2.0, 7));
        assert_ne!(seed(1.0, 7), seed(1.0, 8));
        assert_eq!(seed(1.0, 7), seed(1.0, 7));
        assert_eq!(seed(f64::NAN, 7), seed(0.0, 7));
    }

    #[test]
    fn odd_settings_stay_in_range() {
        for mode in ALL_MODES {
            for freq in [0.0, -3.0, 1e-9, 1e9] {
                let p = SignalParams { mode, frequency: freq, decay: 1e12, attack: -1.0, octaves: 0, roughness: 5.0, ..Default::default() };
                for t in [0.0, -1e6, 1e6, f64::NAN, f64::INFINITY] {
                    let v = sig(1, t, &p);
                    assert!((0.0..=1.0).contains(&v), "{mode:?} f {freq} t {t}: {v}");
                }
            }
        }
    }
}
