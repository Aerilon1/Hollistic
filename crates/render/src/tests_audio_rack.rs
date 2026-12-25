//! The audio effect framework through the mixdown: per-step parameters, the
//! pre-roll, latency compensation, smoothness and the unchanged upstream path. A child of
//! `audio_rack_host.rs` (so of `audio.rs`): it reaches `MixEnv` to compare `layer_audio` with a
//! copy of upstream's.

use std::sync::Arc;

use effectcraft_effects::audio_dsp::{Butterworth, Svf, SvfMode, butterworth_max_q, settle_seconds};
use effectcraft_effects::audio_rack::{self, RackEffect, Step, passthrough, pieces};
use effectcraft_effects::{EffectSpec, ParamSpec, Params, audio_fx};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, Keyframe, Layer, LayerSource, ParamUi, Project, Value};
use effectcraft_time::{FrameRate, Tick};

use super::super::{MixEnv, audio_effect_groups, mix_comp, sample_tick};
use super::{audio_effect_index, layer_audio_until};
use crate::{FootageSource, Image};

const SR: u32 = 48_000;
const ID: &str = "ec.audio.test.rack";

/// The framework's test effect: a gain, an optional filter (1 notch, 2 band-pass, 3 Butterworth
/// high-pass of `order` poles) and an optional delay of `delay` frames that it reports as latency.
/// It never reaches the registry (`audio_rack::install_test_effect`).
struct TestRack;

impl RackEffect for TestRack {
    fn spec(&self) -> EffectSpec {
        let p = |id, default| ParamSpec { id, name: id, default, ui: ParamUi::Number };
        EffectSpec {
            id: ID,
            name: "Test Rack",
            category: "Audio",
            params: vec![
                p("gain", Value::Scalar(1.0)),
                p("filter", Value::Enum(0)),
                p("frequency", Value::Scalar(1000.0)),
                p("q", Value::Scalar(std::f64::consts::FRAC_1_SQRT_2)),
                p("order", Value::Scalar(4.0)),
                p("delay", Value::Scalar(0.0)),
            ],
            render: passthrough,
            gpu: false,
            float: true,
        }
    }
    fn preroll(&self, p: &Params, _: u32) -> f64 {
        match p.e("filter") {
            1 | 2 => settle_seconds(p.f("frequency"), p.f("q")),
            3 => settle_seconds(p.f("frequency"), butterworth_max_q(p.f("order") as u32)),
            _ => 0.0,
        }
    }
    fn latency(&self, p: &Params, _: u32) -> usize {
        p.f("delay").max(0.0) as usize
    }
    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        let Some(first) = steps.first() else { return };
        let sr = f64::from(rate);
        let frames = buf.len() / 2;
        let mode = first.params.e("filter");
        let order = first.params.f("order") as u32;
        let mut svf = [Svf::default(); 2];
        let mut bw = [Butterworth::new(true, order, sr, first.params.f("frequency")), Butterworth::new(true, order, sr, first.params.f("frequency"))];
        pieces(steps, frames, |pc| {
            let gain = pc.lin("gain");
            let (f, q) = (pc.log("frequency"), pc.lin("q"));
            for (s, b) in svf.iter_mut().zip(bw.iter_mut()) {
                match mode {
                    1 => s.set(SvfMode::Notch, sr, f, q),
                    2 => s.set(SvfMode::BandPass, sr, f, q),
                    3 => b.set(sr, f),
                    _ => {}
                }
            }
            for fr in buf[pc.start * 2..pc.end * 2].as_chunks_mut::<2>().0 {
                for (c, v) in fr.iter_mut().enumerate() {
                    let x = f64::from(*v);
                    let y = match mode {
                        1 | 2 => svf[c].tick(x),
                        3 => bw[c].tick(x),
                        _ => x,
                    };
                    *v = (y * gain) as f32;
                }
            }
        });
        let d = self.latency(&first.params, rate);
        if d > 0 {
            let d = d.min(frames);
            buf.copy_within(0..(frames - d) * 2, d * 2);
            buf[..d * 2].fill(0.0);
        }
    }
}

static TEST_RACK: TestRack = TestRack;

/// Footage audio as a function of the source sample index at [`SR`]: (L, R) = (f(j), −f(j) / 2),
/// silent outside 0 … `len`.
struct Src {
    f: fn(i64) -> f32,
    len: i64,
}

impl FootageSource for Src {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = if (0..self.len).contains(&j) { (self.f)(j) } else { 0.0 };
                    [v, -v / 2.0]
                })
                .collect(),
        )
    }
}

const SECONDS: f64 = 8.0;

fn src(f: fn(i64) -> f32) -> Src {
    Src { f, len: (SECONDS * f64::from(SR)) as i64 }
}

/// Deterministic white noise in −0.5 … 0.5.
fn noise(j: i64) -> f32 {
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn dc(_: i64) -> f32 {
    0.5
}

fn click(j: i64) -> f32 {
    if j == i64::from(SR) { 1.0 } else { 0.0 }
}

fn footage() -> Footage {
    Footage {
        path: "x.wav".into(),
        kind: FootageKind::Audio,
        width: 0,
        height: 0,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::new(25, 1),
        native_rate: None,
        duration: Tick::from_seconds_f64(SECONDS),
        has_video: false,
        has_audio: true,
        alpha: Default::default(),
        premul_color: [0.0; 3],
        loop_count: 1,
        codec: String::new(),
        missing: false,
        sequence: vec![],
        color_profile: None,
        ..Default::default()
    }
}

/// An effect on the layer: its spec, the values to set and the keys to give.
struct Fx<'a> {
    spec: Spec,
    vals: &'a [(&'a str, Value)],
    keys: &'a [(&'a str, Vec<Keyframe>)],
}

enum Spec {
    Rack(EffectSpec),
    Registry(&'static EffectSpec),
}

impl Spec {
    fn get(&self) -> &EffectSpec {
        match self {
            Spec::Rack(s) => s,
            Spec::Registry(s) => s,
        }
    }
}

fn rack<'a>(vals: &'a [(&'a str, Value)], keys: &'a [(&'a str, Vec<Keyframe>)]) -> Fx<'a> {
    audio_rack::install_test_effect(&TEST_RACK);
    Fx { spec: Spec::Rack(TEST_RACK.spec()), vals, keys }
}

fn upstream<'a>(id: &str, vals: &'a [(&'a str, Value)]) -> Fx<'a> {
    let spec = effectcraft_effects::find(id).unwrap_or_else(|| panic!("{id}"));
    Fx { spec: Spec::Registry(spec), vals, keys: &[] }
}

/// An 8 s comp with one audio layer (in 0, out 8 s) carrying `chain`.
fn comp_with(chain: &[Fx]) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(SECONDS));
    let src = LayerSource::Footage { item: p.add_item("x.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage())) };
    let mut l = build::layer(&mut p, &comp, "a", src, (64, 64), None);
    l.out_point = Tick::from_seconds_f64(SECONDS);
    for fx in chain {
        let mut next = p.next_id;
        let spec = fx.spec.get();
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        for (k, v) in fx.vals {
            g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).value = v.clone();
        }
        for (k, keys) in fx.keys {
            g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).keys = keys.clone();
        }
        l.props.sub_mut("effects").unwrap().children.push(g.into());
    }
    let mut comp = comp;
    comp.layers = vec![l].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// `frames` frames of the mix from comp sample `from`, in blocks of `block` frames.
fn render(p: &Project, s: &Src, cid: ItemId, from: i64, frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    let mut i = 0;
    while i < frames {
        let k = block.min(frames - i);
        out.extend(mix_comp(p, s, None, cid, Tick::from_units(from + i as i64, i64::from(SR)), k, SR));
        i += k;
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn secs(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

#[test]
fn rack_params_follow_keys_through_the_block() {
    // Gain 1.0 at 0 s → 0.2 at 1 s on DC 0.5: the output at every 64-sample grid point is the key
    // curve there, and in between it stays within one 16-frame sub-block's change of it.
    let keys = [("gain", vec![Keyframe::new(Tick::ZERO, Value::Scalar(1.0)), Keyframe::new(secs(1.0), Value::Scalar(0.2))])];
    let (p, cid) = comp_with(&[rack(&[], &keys)]);
    let s = src(dc);
    let from = 9_613i64;
    let n = 1024usize;
    let out = render(&p, &s, cid, from, n, n);
    let curve = |j: i64| 1.0 - 0.8 * j as f64 / f64::from(SR);
    let mut grid_points = 0;
    for i in 0..n {
        let j = from + i as i64;
        let want = 0.5 * curve(j);
        let (l, r) = (f64::from(out[i * 2]), f64::from(out[i * 2 + 1]));
        if j % 64 == 0 {
            grid_points += 1;
            assert!((l - want).abs() < 1e-6, "sample {j}: {l} vs {want}");
            assert!((r + want / 2.0).abs() < 1e-6, "sample {j}: {r} vs {}", -want / 2.0);
        }
        assert!((l - want).abs() < 2e-4, "sample {j}: {l} vs {want}");
    }
    assert!(grid_points >= 15);
    // The same samples in 100-frame blocks.
    let small = render(&p, &s, cid, from, n, 100);
    assert!(max_diff(&out, &small) < 1e-7, "{}", max_diff(&out, &small));
}

/// Upstream's `layer_audio` as it was in earlier versions, copied verbatim (minus the hook).
fn old_layer_audio(env: &MixEnv, l: &Layer, i0: i64, n: usize) -> Vec<f32> {
    let t = sample_tick(i0, env.rate);
    let fx: Vec<(&str, Params)> = audio_effect_groups(l).map(|(id, g)| (id, env.params(l, g, t))).collect();
    if fx.is_empty() {
        return env.layer_raw(l, i0, n, false);
    }
    let reversed = fx.iter().any(|(id, _)| audio_fx::reverses(id));
    let pre_s: f64 = fx.iter().map(|(id, p)| audio_fx::preroll(id, p)).sum();
    let pre = (pre_s * env.rate as f64).ceil() as usize;
    let mut buf = env.layer_raw(l, i0 - pre as i64, n + pre, reversed);
    let start = l.layer_time(sample_tick(i0 - pre as i64, env.rate)).seconds();
    for (id, p) in &fx {
        audio_fx::process(id, p, &mut buf, env.rate, start);
    }
    buf.drain(..pre * 2);
    buf
}

fn env<'a>(p: &'a Project, s: &'a Src, cid: ItemId) -> MixEnv<'a> {
    let comp = p.comp(cid).unwrap();
    MixEnv { project: p, footage: s, expr: None, comp_id: cid, comp, rate: SR, depth: 0 }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn upstream_chain_is_unchanged() {
    let comp_vals = [("threshold", Value::Scalar(-30.0)), ("ratio", Value::Scalar(4.0))];
    let eq_vals = [
        ("band1Enable", Value::Bool(true)),
        ("band1Frequency", Value::Scalar(1000.0)),
        ("band1BoostCut", Value::Scalar(6.0)),
        ("band2Enable", Value::Bool(true)),
        ("band2Frequency", Value::Scalar(120.0)),
        ("band2BoostCut", Value::Scalar(-9.0)),
    ];
    let (p, cid) = comp_with(&[upstream("ec.audio.compressor", &comp_vals), upstream("ec.audio.parametriceq", &eq_vals)]);
    let s = src(noise);
    let e = env(&p, &s, cid);
    let l = &e.comp.layers[0];
    let fx: Vec<&str> = audio_effect_groups(l).map(|(id, _)| id).collect();
    assert_eq!(fx, ["ec.audio.compressor", "ec.audio.parametriceq"]);
    for (i0, n) in [(4_800i64, 1024usize), (100, 4096), (0, 333), (95_000, 2048)] {
        let new = e.layer_audio(l, i0, n);
        let old = old_layer_audio(&e, l, i0, n);
        assert_eq!(bits(&new), bits(&old), "block {i0} + {n}");
    }
}

#[test]
fn identity_rack_effect_leaves_an_upstream_chain_alone() {
    // A rack effect at unity gain in front of a Compressor: the Compressor runs with its block-start
    // parameters over the same pre-roll, so the mix is bit-identical to the Compressor alone.
    let comp_vals = [("threshold", Value::Scalar(-30.0)), ("ratio", Value::Scalar(4.0))];
    let (with, cw) = comp_with(&[rack(&[], &[]), upstream("ec.audio.compressor", &comp_vals)]);
    let (without, co) = comp_with(&[upstream("ec.audio.compressor", &comp_vals)]);
    let s = src(noise);
    let a = render(&with, &s, cw, 30_000, 4096, 1024);
    let b = render(&without, &s, co, 30_000, 4096, 1024);
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn notch_seams_are_inaudible() {
    // A 50 Hz notch at Q 30 needs ~2.6 s to settle: rendered in 1024- and 4096-frame blocks from 3 s
    // into the noise, the two agree within the stateful-chain tolerance.
    let vals = [("filter", Value::Enum(1)), ("frequency", Value::Scalar(50.0)), ("q", Value::Scalar(30.0))];
    let (p, cid) = comp_with(&[rack(&vals, &[])]);
    let s = src(noise);
    let from = 3 * i64::from(SR);
    let a = render(&p, &s, cid, from, 4 * 4096, 1024);
    let b = render(&p, &s, cid, from, 4 * 4096, 4096);
    let d = max_diff(&a, &b);
    assert!(d <= 1e-4, "{d}");
    // And it is a notch: the output is not the input.
    let (dry_p, dry_c) = comp_with(&[]);
    let dry = render(&dry_p, &s, dry_c, from, 4096, 4096);
    assert!(max_diff(&a[..4096 * 2], &dry) > 1e-3);
}

#[test]
fn latency_keeps_a_click_on_its_sample() {
    // A 64-frame delay that reports 64 frames of latency: the click at 1.000 s comes out on the same
    // sample as without the effect, also when it falls on a block boundary.
    let vals = [("delay", Value::Scalar(64.0))];
    let (p, cid) = comp_with(&[rack(&vals, &[])]);
    let (dry_p, dry_c) = comp_with(&[]);
    let s = src(click);
    let from = i64::from(SR) - 1024;
    let wet = render(&p, &s, cid, from, 2048, 1024);
    let dry = render(&dry_p, &s, dry_c, from, 2048, 1024);
    assert_eq!(bits(&wet), bits(&dry));
    assert_eq!(wet[1024 * 2], 1.0);
    assert_eq!(wet.iter().filter(|v| **v != 0.0).count(), 2);
    // One block across the click, and a block that ends just before it.
    let one = render(&p, &s, cid, i64::from(SR) - 500, 1000, 1000);
    assert_eq!(one[500 * 2], 1.0);
    let before = render(&p, &s, cid, i64::from(SR) - 64, 64, 64);
    assert!(before.iter().all(|v| *v == 0.0));
}

#[test]
fn band_pass_sweep_is_smooth() {
    // A 1 s automated band-pass sweep from 100 Hz to 10 kHz (Q 2) on white noise.
    let vals = [("filter", Value::Enum(2)), ("q", Value::Scalar(2.0))];
    let keys = [("frequency", vec![Keyframe::new(Tick::ZERO, Value::Scalar(100.0)), Keyframe::new(secs(1.0), Value::Scalar(10_000.0))])];
    let (p, cid) = comp_with(&[rack(&vals, &keys)]);
    let s = src(noise);
    let frames = 48 * 1024;
    let one = render(&p, &s, cid, 0, frames, frames);
    let blocks = render(&p, &s, cid, 0, frames, 1024);
    // The block split doesn't change the sound.
    let d = max_diff(&one, &blocks);
    assert!(d <= 1e-4, "one block vs 1024-frame blocks: {d}");
    // No zipper noise: against the same filter moved every sample along the key curve, the residual
    // above 15 kHz stays under −60 dBFS.
    let sr = f64::from(SR);
    let mut svf = [Svf::new(SvfMode::BandPass, sr, 100.0, 2.0); 2];
    let mut hp = [Butterworth::new(true, 4, sr, 15_000.0), Butterworth::new(true, 4, sr, 15_000.0)];
    let mut worst: f64 = 0.0;
    for j in 0..frames {
        let f = 100.0 + 9_900.0 * (j as f64 / sr).min(1.0);
        let v = noise(j as i64);
        let input = [f64::from(v), f64::from(-v / 2.0)];
        for (c, (filt, high)) in svf.iter_mut().zip(hp.iter_mut()).enumerate() {
            filt.set(SvfMode::BandPass, sr, f, 2.0);
            let want = filt.tick(input[c]);
            let r = high.tick(f64::from(one[j * 2 + c]) - want);
            worst = worst.max(r.abs());
        }
    }
    assert!(worst < 1e-3, "high-passed residual {worst} (> −60 dBFS)");
}

#[test]
fn test_rack_effect_is_not_in_the_registry() {
    audio_rack::install_test_effect(&TEST_RACK);
    assert!(effectcraft_effects::find(ID).is_none());
    assert!(audio_rack::specs().iter().all(|s| s.id != ID));
    assert!(audio_rack::get(ID).is_some() && audio_fx::is_audio_effect(ID));
}

/// Item 9's cost check: a 20 Hz 48 dB/oct high-pass (pre-roll ~0.56 s) on a stereo 48 kHz layer,
/// mixed in 1024-frame preview blocks, must stay under 15 % of one core. Run it in an optimised
/// build: `cargo test -p effectcraft-render --profile gate --lib rack_preroll_cost -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn rack_preroll_cost_in_preview_blocks() {
    let vals = [("filter", Value::Enum(3)), ("frequency", Value::Scalar(20.0)), ("order", Value::Scalar(8.0))];
    let (p, cid) = comp_with(&[rack(&vals, &[])]);
    let s = src(noise);
    let seconds = 4usize;
    let t = std::time::Instant::now();
    let out = render(&p, &s, cid, 2 * i64::from(SR), seconds * SR as usize, 1024);
    let load = t.elapsed().as_secs_f64() / seconds as f64;
    assert_eq!(out.len(), seconds * SR as usize * 2);
    println!("rack pre-roll cost: {:.1} % of one core", load * 100.0);
    assert!(load < 0.15, "{:.1} % of one core", load * 100.0);
}

// The audio dynamics effects through the mixdown.

/// A +6 dBFS 1 kHz sine.
fn loud_sine(j: i64) -> f32 {
    (2.0 * (std::f64::consts::TAU * 1000.0 * j as f64 / f64::from(SR)).sin()) as f32
}

/// Noise whose level swells and fades three times a second (peaks near 0 dBFS, troughs near
/// silence), so every dynamics effect acts.
fn pulsed(j: i64) -> f32 {
    let swell = 0.5 + 0.5 * (std::f64::consts::TAU * 3.0 * j as f64 / f64::from(SR)).sin();
    noise(j) * 2.0 * swell as f32
}

#[test]
fn limiter_click_stays_on_its_sample() {
    // A full-scale click at 1.000 s through the Limiter (1.5 ms lookahead + the true-peak
    // interpolator's delay) comes out on the same sample as without the effect, limited.
    let (p, cid) = comp_with(&[upstream("ec.audio.limiter", &[])]);
    let (dry_p, dry_c) = comp_with(&[]);
    let s = src(click);
    let from = i64::from(SR) - 1024;
    let wet = render(&p, &s, cid, from, 2048, 1024);
    let dry = render(&dry_p, &s, dry_c, from, 2048, 1024);
    let at = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(i, _)| i);
    assert_eq!(at(&wet), at(&dry));
    assert_eq!(at(&wet), Some(1024 * 2));
    assert!(wet[1024 * 2] > 0.85 && wet[1024 * 2] < 0.9, "the click came out at {}", wet[1024 * 2]);
    assert_eq!(wet.iter().filter(|v| **v != 0.0).count(), 2, "the click spread");
    // A block that ends just before the click is silent.
    let before = render(&p, &s, cid, i64::from(SR) - 64, 64, 64);
    assert!(before.iter().all(|v| *v == 0.0));
}

/// 1024- and 4096-frame blocks of `fx` on the pulsed noise from 3 s agree within the stateful-chain
/// tolerance.
fn assert_blocks_agree(id: &str, vals: &[(&str, Value)]) {
    let (p, cid) = comp_with(&[upstream(id, vals)]);
    let s = src(pulsed);
    let from = 3 * i64::from(SR);
    let a = render(&p, &s, cid, from, 4 * 4096, 1024);
    let b = render(&p, &s, cid, from, 4 * 4096, 4096);
    let d = max_diff(&a, &b);
    assert!(d <= 1e-4, "{id}: 1024- vs 4096-frame blocks differ by {d}");
    let (dry_p, dry_c) = comp_with(&[]);
    let dry = render(&dry_p, &s, dry_c, from, 4 * 4096, 4096);
    assert!(max_diff(&a, &dry) > 1e-3, "{id} did nothing");
}

#[test]
fn limiter_blocks_agree() {
    assert_blocks_agree("ec.audio.limiter", &[("inputGain", Value::Scalar(6.0)), ("ceiling", Value::Scalar(-3.0))]);
}

#[test]
fn dynamics_blocks_agree() {
    assert_blocks_agree("ec.audio.deesser", &[("threshold", Value::Scalar(-40.0))]);
    assert_blocks_agree("ec.audio.expander", &[("threshold", Value::Scalar(-12.0)), ("hold", Value::Scalar(10.0))]);
    assert_blocks_agree("ec.audio.multiband", &[]);
    assert_blocks_agree("ec.audio.stereowidth", &[("width", Value::Scalar(150.0)), ("monoBelow", Value::Scalar(120.0))]);
}

/// The utility effects through the mixdown. Their flat parameters reach `process`
/// (the effect does something) and any block split gives the same sound.
#[test]
fn utility_blocks_agree() {
    assert_blocks_agree("ec.audio.multitap", &[("tap2Enable", Value::Bool(false)), ("tap1Time", Value::Scalar(100.0)), ("feedback", Value::Scalar(40.0))]);
    assert_blocks_agree("ec.audio.phaser", &[("rate", Value::Scalar(3.0)), ("depth", Value::Scalar(100.0)), ("feedback", Value::Scalar(40.0))]);
    assert_blocks_agree("ec.audio.wah", &[("rate", Value::Scalar(3.0)), ("depth", Value::Scalar(100.0))]);
    assert_blocks_agree("ec.audio.wah", &[("mode", Value::Enum(1)), ("sensitivity", Value::Scalar(-20.0))]);
}

#[test]
fn limiter_follows_a_keyed_ceiling() {
    // The ceiling keyed from −1 to −6 dBTP over 1 s on a +6 dBFS sine: the output peak follows the
    // key, without a step over 0.5 dB between adjacent 64-sample grid points.
    let keys = [("ceiling", vec![Keyframe::new(Tick::ZERO, Value::Scalar(-1.0)), Keyframe::new(secs(1.0), Value::Scalar(-6.0))])];
    let fx = Fx { spec: Spec::Registry(effectcraft_effects::find("ec.audio.limiter").unwrap()), vals: &[], keys: &keys };
    let (p, cid) = comp_with(&[fx]);
    let s = src(loud_sine);
    let n = SR as usize;
    let out = render(&p, &s, cid, 0, n, 4096);
    let mut last: Option<f64> = None;
    for w in (SR as usize / 20..n - 64).step_by(64) {
        let peak = out[w * 2..(w + 64) * 2].iter().step_by(2).fold(0.0f32, |m, v| m.max(v.abs()));
        let peak_db = 20.0 * f64::from(peak).log10();
        let key = -1.0 - 5.0 * (w as f64 + 32.0) / f64::from(SR);
        assert!((peak_db - key).abs() < 0.5, "at frame {w}: {peak_db:.2} dB, key {key:.2}");
        if let Some(prev) = last {
            assert!((peak_db - prev).abs() <= 0.5, "at frame {w}: {prev:.2} → {peak_db:.2} dB");
        }
        last = Some(peak_db);
    }
}

/// The layer of `cid`'s first (only) layer.
fn first_layer(p: &Project, cid: ItemId) -> effectcraft_project::LayerId {
    p.comp(cid).and_then(|c| c.layers.first()).map(|l| l.id).unwrap_or_else(|| panic!("no layer"))
}

/// A 0.5-amplitude 1 kHz sine at [`SR`].
fn tone_1k(j: i64) -> f32 {
    (0.5 * (std::f64::consts::TAU * 1000.0 * j as f64 / f64::from(SR)).sin()) as f32
}

#[test]
fn layer_audio_until_stops_at_the_effect_it_is_asked_for() {
    // EQ (−12 dB at 1 kHz), then a Test Rack gain of 0.5.
    let eq = [("band3Gain", Value::Scalar(-12.0))];
    let gain = [("gain", Value::Scalar(0.5))];
    let (both, cid) = comp_with(&[upstream("ec.audio.eq", &eq), rack(&gain, &[])]);
    let (only_eq, cid_eq) = comp_with(&[upstream("ec.audio.eq", &eq)]);
    let s = src(noise);
    let (lid, lid_eq) = (first_layer(&both, cid), first_layer(&only_eq, cid_eq));
    let from = i64::from(SR) + 77;
    let n = 4096usize;
    let t = Tick::from_units(from, i64::from(SR));
    let until = |p: &Project, c, l, upto| layer_audio_until(p, &s, None, c, l, upto, t, n, SR);

    // All effects: the layer's contribution to the mix at 0 dB (the one layer, away from its ends).
    let all = until(&both, cid, lid, usize::MAX);
    assert_eq!(bits(&all), bits(&mix_comp(&both, &s, None, cid, t, n, SR)));
    assert_eq!(bits(&until(&both, cid, lid, 2)), bits(&all), "exactly the chain's length is all of it");
    // None: the layer's own audio.
    let e = env(&both, &s, cid);
    assert_eq!(bits(&until(&both, cid, lid, 0)), bits(&e.layer_raw(&e.comp.layers[0], from, n, false)));
    // One: what a chain of the EQ alone does.
    let one = until(&both, cid, lid, 1);
    assert_eq!(bits(&one), bits(&mix_comp(&only_eq, &s, None, cid_eq, t, n, SR)));
    assert_eq!(bits(&one), bits(&until(&only_eq, cid_eq, lid_eq, usize::MAX)));
    assert!(max_diff(&one, &all) > 0.01, "the second effect changes the audio");

    // Positions in the chain by effect uid.
    let groups: Vec<u64> = audio_effect_groups(&e.comp.layers[0]).map(|(_, g)| g.uid).collect();
    assert_eq!(groups.len(), 2);
    assert_eq!((audio_effect_index(&e.comp.layers[0], groups[0]), audio_effect_index(&e.comp.layers[0], groups[1])), (Some(0), Some(1)));
    assert_eq!(audio_effect_index(&e.comp.layers[0], 123_456_789), None);

    // A missing layer, comp or rate is silence of the right length.
    let gone = effectcraft_project::LayerId(987_654);
    assert_eq!(until(&both, cid, gone, 1), vec![0.0; n * 2]);
    assert_eq!(layer_audio_until(&both, &s, None, cid, lid, 1, t, n, 0), vec![0.0; n * 2]);
}

#[test]
fn pre_and_post_of_a_tone_through_a_minus_12_db_bell_differ_by_12_db() {
    // The analyser's pure function: layer_audio_until before and after the EQ, through Spectrum.
    let eq = [("band3Gain", Value::Scalar(-12.0))];
    let (p, cid) = comp_with(&[upstream("ec.audio.eq", &eq)]);
    let s = src(tone_1k);
    let lid = first_layer(&p, cid);
    let t = Tick::from_seconds_f64(2.0);
    let sp = effectcraft_effects::audio_spectrum::Spectrum::new(4096);
    let pre = sp.magnitudes_db(&layer_audio_until(&p, &s, None, cid, lid, 0, t, 4096, SR));
    let post = sp.magnitudes_db(&layer_audio_until(&p, &s, None, cid, lid, 1, t, 4096, SR));
    let k = sp.bin_of(1000.0, SR);
    let diff = pre[k] - post[k];
    assert!((diff - 12.0).abs() <= 1.0, "pre {} dB, post {} dB at the 1 kHz bin ({k})", pre[k], post[k]);
    // Away from the bell the two agree.
    let far = sp.bin_of(8000.0, SR);
    assert!((pre[far] - post[far]).abs() < 3.0 || pre[far] < -80.0, "{} vs {}", pre[far], post[far]);
}

/// A rack effect whose only parameter sits in a twirl-down group (`band1/gain`, a
/// spec id `effects::instantiate` nests in a `band1` sub-group): a gain.
struct GroupedRack;

impl RackEffect for GroupedRack {
    fn spec(&self) -> EffectSpec {
        EffectSpec {
            id: "ec.audio.test.rackgrouped",
            name: "Test Grouped Rack",
            category: "Audio",
            params: vec![ParamSpec { id: "band1/gain", name: "Gain", default: Value::Scalar(1.0), ui: ParamUi::Number }],
            render: passthrough,
            gpu: false,
            float: true,
        }
    }
    fn preroll(&self, _: &Params, _: u32) -> f64 {
        0.0
    }
    fn process(&self, steps: &[Step], buf: &mut [f32], _rate: u32, _start: f64) {
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let gain = pc.lin("band1/gain");
            for v in &mut buf[pc.start * 2..pc.end * 2] {
                *v = (f64::from(*v) * gain) as f32;
            }
        });
    }
}

static GROUPED_RACK: GroupedRack = GroupedRack;

fn grouped<'a>(vals: &'a [(&'a str, Value)], keys: &'a [(&'a str, Vec<Keyframe>)]) -> Fx<'a> {
    audio_rack::install_test_effect(&GROUPED_RACK);
    Fx { spec: Spec::Rack(GROUPED_RACK.spec()), vals, keys }
}

#[test]
fn a_grouped_rack_parameter_reaches_the_effect_with_its_value_and_keys() {
    // DC 0.5 through `band1/gain`: a set value arrives, and a keyed one follows its keys (the
    // host used to read only direct properties: the effect saw 0 and silenced the layer).
    let s = src(dc);
    let set = [("band1/gain", Value::Scalar(0.5))];
    let (p, cid) = comp_with(&[grouped(&set, &[])]);
    let out = render(&p, &s, cid, 20_000, 256, 256);
    assert!(out.iter().step_by(2).all(|v| (v - 0.25).abs() < 1e-6), "left {:?}", &out[..4]);
    let keys = [("band1/gain", vec![Keyframe::new(Tick::ZERO, Value::Scalar(1.0)), Keyframe::new(secs(1.0), Value::Scalar(0.2))])];
    let (p, cid) = comp_with(&[grouped(&[], &keys)]);
    let early = render(&p, &s, cid, 0, 256, 256);
    let late = render(&p, &s, cid, 3 * i64::from(SR), 256, 256);
    assert!(early[0] > 0.45, "{}", early[0]);
    assert!(late.iter().step_by(2).all(|v| (v - 0.1).abs() < 1e-6), "left {:?}", &late[..4]);
}
