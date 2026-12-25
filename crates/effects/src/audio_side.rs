//! **Auto Duck** (Effect ▸ Audio), a rack effect ([`crate::audio_rack`]) that turns
//! its own audio down while another layer or track bus (its **sidechain** key, a Layer parameter)
//! plays: music under dialogue. The mixdown hands the key over sample for sample with the buffer
//! ([`RackEffect::process_keyed`]: the key layer's audio after its effects, before its levels; a
//! bus key is the track's sum after its bus effects, before its fader), so muting the key stops
//! the ducking and the key's fader doesn't change it.
//!
//! The key goes through two detector filters (`keyLowCut`, `keyHighCut`: its rumble and hiss
//! don't trigger it) into a peak follower; above `threshold` the key is "present". A 0 … 1 envelope
//! follows presence with `attack`, stays up for `hold` after the key drops and falls with
//! `release`; the gain is envelope × `amount` dB. Without a key (none set, a missing or muted key
//! layer, a cycle) the audio passes through bit-exact.

use std::f64::consts::FRAC_1_SQRT_2;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::audio_dsp::{Svf, SvfMode, settle_seconds};
use crate::audio_rack::{Piece, RackEffect, Step, passthrough, pieces};
use crate::loudness::flush;
use crate::{EffectSpec, Params, num, p, slider};

pub const AUTODUCK_ID: &str = "ec.audio.autoduck";
/// The Layer parameter naming the key.
pub const SIDECHAIN: &str = "sidechain";

/// Release of the key's peak follower (instant attack).
const DETECTOR_RELEASE_MS: f64 = 20.0;

#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

#[inline]
fn sane(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

/// One-pole smoothing coefficient for a time constant of `ms` milliseconds (0 ms: instant).
fn smoothing(ms: f64, sr: f64) -> f64 {
    if ms > 0.0 && sr > 0.0 { (-1.0 / (ms / 1000.0 * sr)).exp() } else { 0.0 }
}

fn amount(v: f64) -> f64 {
    fin(v, -12.0).clamp(-48.0, 0.0)
}
fn attack_ms(v: f64) -> f64 {
    fin(v, 40.0).clamp(0.0, 2000.0)
}
fn hold_ms(v: f64) -> f64 {
    fin(v, 150.0).clamp(0.0, 5000.0)
}
fn release_ms(v: f64) -> f64 {
    fin(v, 400.0).clamp(1.0, 4000.0)
}
/// A detector cut-off; 0 (or less) turns that filter off.
fn cut(v: f64) -> f64 {
    let v = fin(v, 0.0);
    if v > 0.0 { v.min(20_000.0) } else { 0.0 }
}

/// The settings of one sub-block.
struct Settings {
    amount: f64,
    threshold: f64,
    attack: f64,
    release: f64,
    hold: usize,
    low_cut: f64,
    high_cut: f64,
    detector: f64,
}

impl Settings {
    fn at(pc: &Piece, sr: f64) -> Settings {
        Settings {
            amount: amount(pc.lin("amount")),
            threshold: fin(pc.lin("threshold"), -36.0).clamp(-96.0, 0.0),
            attack: smoothing(attack_ms(pc.lin("attack")), sr),
            release: smoothing(release_ms(pc.lin("release")), sr),
            hold: (hold_ms(pc.lin("hold")) / 1000.0 * sr) as usize,
            low_cut: cut(pc.log("keyLowCut")),
            high_cut: cut(pc.log("keyHighCut")),
            detector: smoothing(DETECTOR_RELEASE_MS, sr),
        }
    }
}

/// The running state: the key's detector filters and level, the hold count and the envelope.
#[derive(Clone, Copy, Debug, Default)]
struct State {
    low_cut: [Svf; 2],
    high_cut: [Svf; 2],
    level: f64,
    hold_left: usize,
    env: f64,
}

impl State {
    fn set(&mut self, sr: f64, s: &Settings) {
        for f in &mut self.low_cut {
            if s.low_cut > 0.0 { f.set(SvfMode::HighPass, sr, s.low_cut, FRAC_1_SQRT_2) } else { f.reset() }
        }
        for f in &mut self.high_cut {
            if s.high_cut > 0.0 { f.set(SvfMode::LowPass, sr, s.high_cut, FRAC_1_SQRT_2) } else { f.reset() }
        }
    }

    /// The linear gain of the frame whose key frame is `k`.
    #[inline]
    fn gain(&mut self, s: &Settings, k: [f64; 2]) -> f64 {
        let mut peak = 0.0f64;
        for (c, v) in k.into_iter().enumerate() {
            let mut d = v;
            if s.low_cut > 0.0 {
                d = self.low_cut[c].tick(d);
            }
            if s.high_cut > 0.0 {
                d = self.high_cut[c].tick(d);
            }
            peak = peak.max(d.abs());
        }
        self.level = if peak > self.level { peak } else { flush(peak + (self.level - peak) * s.detector) };
        let db = 20.0 * self.level.max(1e-12).log10();
        let present = if db >= s.threshold {
            self.hold_left = s.hold;
            true
        } else if self.hold_left > 0 {
            self.hold_left -= 1;
            true
        } else {
            false
        };
        let target = if present { 1.0 } else { 0.0 };
        let k = if target > self.env { s.attack } else { s.release };
        self.env = flush(target + (self.env - target) * k);
        if (self.env - target).abs() < 1e-9 {
            self.env = target;
        }
        if self.env == 0.0 { 1.0 } else { 10f64.powf(self.env * s.amount / 20.0) }
    }
}

/// `ec.audio.autoduck`: ducks its audio by `amount` while the sidechain key is above `threshold`.
pub struct AutoDuck;

impl RackEffect for AutoDuck {
    fn spec(&self) -> EffectSpec {
        EffectSpec {
            id: AUTODUCK_ID,
            name: "Auto Duck",
            category: "Audio",
            params: vec![
                p(SIDECHAIN, "Sidechain", Value::Layer(None), ParamUi::Layer),
                p("amount", "Amount (dB)", num(-12.0), slider(-48.0, 0.0, -48.0, 0.0, 1)),
                p("threshold", "Threshold (dB)", num(-36.0), slider(-96.0, 0.0, -72.0, 0.0, 1)),
                p("attack", "Attack (ms)", num(40.0), slider(0.0, 2000.0, 0.0, 500.0, 0)),
                p("hold", "Hold (ms)", num(150.0), slider(0.0, 5000.0, 0.0, 1000.0, 0)),
                p("release", "Release (ms)", num(400.0), slider(1.0, 4000.0, 1.0, 2000.0, 0)),
                p("keyLowCut", "Key Low Cut (Hz)", num(120.0), slider(0.0, 20000.0, 0.0, 1000.0, 0)),
                p("keyHighCut", "Key High Cut (Hz)", num(6000.0), slider(0.0, 20000.0, 1000.0, 20000.0, 0)),
            ],
            render: passthrough,
            gpu: false,
            float: true,
        }
    }

    /// 9 × release + 9 × attack + hold (the envelope is then within e⁻⁹ of a continuous run), the
    /// key's peak follower and its detector filters.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let ms = 9.0 * release_ms(p.f("release")) + 9.0 * attack_ms(p.f("attack")) + hold_ms(p.f("hold")) + 9.0 * DETECTOR_RELEASE_MS;
        let filt = |f: f64| if f > 0.0 { settle_seconds(f, FRAC_1_SQRT_2) } else { 0.0 };
        ms / 1000.0 + filt(cut(p.f("keyLowCut"))) + filt(cut(p.f("keyHighCut")))
    }

    fn sidechain_param(&self) -> Option<&'static str> {
        Some(SIDECHAIN)
    }

    /// No key: the audio passes through.
    fn process(&self, _steps: &[Step], _buf: &mut [f32], _rate: u32, _start: f64) {}

    fn process_keyed(&self, steps: &[Step], buf: &mut [f32], key: Option<&[f32]>, rate: u32, _start: f64) {
        let Some(key) = key else { return };
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut st = State::default();
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let s = Settings::at(&pc, sr);
            st.set(sr, &s);
            for i in pc.start..pc.end.min(frames) {
                let k = [key.get(2 * i).copied().map_or(0.0, sane), key.get(2 * i + 1).copied().map_or(0.0, sane)];
                let g = st.gain(&s, k);
                if g != 1.0
                    && let Some(fr) = buf.get_mut(2 * i..2 * i + 2)
                {
                    for v in fr {
                        *v = (sane(*v) * g) as f32;
                    }
                }
            }
        });
    }
}
