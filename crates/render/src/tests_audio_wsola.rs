//! Preserve Pitch through the mixdown: the pitch stays, the length follows the
//! stretch, any block split gives the same bytes, and off is the resampler.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, audio_pitch, build};
use effectcraft_time::{FrameRate, Tick};

use super::super::{mix_comp, sample_tick};
use crate::{FootageSource, Image};

const SR: u32 = 48_000;

/// A 1 kHz sine (L) and a 1.5 kHz one (R) by source sample, silent outside `0 … len`.
struct Tone {
    len: i64,
}

impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    if !(0..self.len).contains(&j) {
                        return [0.0, 0.0];
                    }
                    let t = j as f64 / f64::from(rate);
                    [(0.5 * (TAU * 1000.0 * t).sin()) as f32, (0.3 * (TAU * 1500.0 * t).sin()) as f32]
                })
                .collect(),
        )
    }
}

/// A comp holding one layer of `src_secs` of [`Tone`] footage stretched to `stretch` %, Preserve
/// Pitch `on`; the comp is as long as the stretched layer.
fn scene(path: &str, src_secs: f64, stretch: f64, on: bool) -> (Project, ItemId, Tone, f64) {
    let secs = src_secs * stretch / 100.0;
    let mut p = Project::default();
    let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(secs));
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(src_secs),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = p.add_item(path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let mut l = build::layer(&mut p, &comp, "Tone", LayerSource::Footage { item }, (64, 64), None);
    l.stretch = stretch;
    l.out_point = Tick::from_seconds_f64(secs);
    let mut next = p.next_id;
    audio_pitch::set_preserve_pitch(&mut l, on, || {
        next += 1;
        next
    });
    p.next_id = next + 1;
    let mut comp = comp;
    comp.layers = vec![l].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid, Tone { len: (src_secs * f64::from(SR)) as i64 }, secs)
}

/// The frequency of channel `c` of `x` by its upward zero crossings.
fn freq(x: &[f32], c: usize) -> f64 {
    let v: Vec<f32> = x.iter().skip(c).step_by(2).copied().collect();
    let ups: Vec<usize> = (1..v.len()).filter(|i| v[i - 1] < 0.0 && v[*i] >= 0.0).collect();
    let (Some(a), Some(b)) = (ups.first(), ups.last()) else { return 0.0 };
    (ups.len() - 1) as f64 / ((b - a) as f64 / f64::from(SR))
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn span(x: &[f32], a: f64, b: f64) -> &[f32] {
    &x[(a * f64::from(SR)) as usize * 2..(b * f64::from(SR)) as usize * 2]
}

#[test]
fn half_speed_keeps_the_pitch_and_doubles_the_length() {
    let (p, cid, src, secs) = scene("wsola-50.wav", 2.0, 200.0, true);
    let y = mix_comp(&p, &src, None, cid, Tick::ZERO, (secs * f64::from(SR)) as usize, SR);
    let mid = span(&y, 0.5, 3.5);
    assert!((freq(mid, 0) / 1000.0 - 1.0).abs() <= 0.01, "{} Hz", freq(mid, 0));
    assert!((freq(mid, 1) / 1500.0 - 1.0).abs() <= 0.01, "{} Hz", freq(mid, 1));
    // It plays to the stretched out point (4 s), at the source's level.
    assert!(rms(span(&y, 3.5, 3.95)) > 0.25, "{}", rms(span(&y, 3.5, 3.95)));
    // Off: the tape-speed pitch (500 Hz).
    let (p, cid, src, _) = scene("wsola-50-off.wav", 2.0, 200.0, false);
    let y = mix_comp(&p, &src, None, cid, Tick::ZERO, (secs * f64::from(SR)) as usize, SR);
    assert!((freq(span(&y, 0.5, 3.5), 0) / 500.0 - 1.0).abs() <= 0.01);
}

#[test]
fn speeding_up_keeps_the_pitch_too() {
    let (p, cid, src, secs) = scene("wsola-150.wav", 3.0, 100.0 / 1.5, true);
    let y = mix_comp(&p, &src, None, cid, Tick::ZERO, (secs * f64::from(SR)) as usize, SR);
    let mid = span(&y, 0.2, 1.8);
    assert!((freq(mid, 0) / 1000.0 - 1.0).abs() <= 0.01, "{} Hz", freq(mid, 0));
    assert!(rms(span(&y, 1.6, 1.95)) > 0.25);
}

#[test]
fn wsola_is_block_independent() {
    let (p, cid, src, _) = scene("wsola-blocks.wav", 2.0, 173.0, true);
    for from in [317i64, 4099] {
        let n = 3 * SR as usize / 2;
        let one = mix_comp(&p, &src, None, cid, sample_tick(from, SR), n, SR);
        let mut blocks = Vec::with_capacity(n * 2);
        let mut i = 0;
        while i < n {
            let k = 1024.min(n - i);
            blocks.extend(mix_comp(&p, &src, None, cid, sample_tick(from + i as i64, SR), k, SR));
            i += k;
        }
        assert_eq!(blocks.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "from {from}");
    }
}

#[test]
fn without_the_setting_the_stretch_is_the_resampler() {
    let (p, cid, src, secs) = scene("wsola-off.wav", 1.0, 150.0, false);
    let mut on = p.clone();
    let l = &mut on.comp_mut(cid).unwrap().layers[0];
    audio_pitch::set_preserve_pitch(l, true, || 777_777);
    audio_pitch::set_preserve_pitch(l, false, || 0);
    let n = (secs * f64::from(SR)) as usize;
    let a = mix_comp(&p, &src, None, cid, Tick::ZERO, n, SR);
    let b = mix_comp(&on, &src, None, cid, Tick::ZERO, n, SR);
    assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    // 100 % with the setting on is the exact copy path.
    let (p1, c1, s1, _) = scene("wsola-100.wav", 1.0, 100.0, true);
    let (p0, c0, s0, _) = scene("wsola-100-off.wav", 1.0, 100.0, false);
    assert_eq!(mix_comp(&p1, &s1, None, c1, Tick::ZERO, SR as usize, SR), mix_comp(&p0, &s0, None, c0, Tick::ZERO, SR as usize, SR));
}

/// The cost check: a stretched stereo 48 kHz layer in 1024-frame blocks should take under 10 % of
/// one core. `cargo test -p effectcraft-render --profile gate --lib wsola_cost -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn wsola_cost() {
    let (p, cid, src, _) = scene("wsola-cost.wav", 10.0, 160.0, true);
    let n = 10 * SR as usize;
    let t0 = std::time::Instant::now();
    let mut i = 0;
    while i < n {
        let k = 1024.min(n - i);
        std::hint::black_box(mix_comp(&p, &src, None, cid, sample_tick(i as i64, SR), k, SR));
        i += k;
    }
    let share = t0.elapsed().as_secs_f64() / 10.0;
    eprintln!("WSOLA: {:.1} % of one core", share * 100.0);
    assert!(share <= 0.10, "{share}");
}
