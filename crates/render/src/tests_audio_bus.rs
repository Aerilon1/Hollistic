//! Track and master buses and track pan through the mixdown: signal order, identity
//! without processing, the constant-level fast path, block independence, latency, nesting, pan, and
//! a sequence without buses mixing exactly as the code before buses did. A child of `audio_bus.rs`
//! (so of `audio.rs`): it reaches `MixEnv` and `plan`.

use std::collections::HashMap;
use std::sync::Arc;

use effectcraft_effects::audio_rack::{self, RackEffect, Step, passthrough};
use effectcraft_effects::{EffectSpec, Params};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::edit_sequence::{ClipMeta, EditLayout, Track};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use super::super::{MixEnv, audible, db_to_gain, level_step, mix_comp, sample_tick, units_ceil};
use super::{TapStats, Taps, mix_comp_tapped, plan};
use crate::{FootageSource, Image};

const SR: u32 = 48_000;
const SECONDS: f64 = 8.0;
const THRESHOLD: f32 = 0.5;

/// A hard clip at ±[`THRESHOLD`] (test only).
struct HardClip;
impl RackEffect for HardClip {
    fn spec(&self) -> EffectSpec {
        EffectSpec { id: "ec.audio.test.busclip", name: "Bus Clip", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
    }
    fn preroll(&self, _: &Params, _: u32) -> f64 {
        0.0
    }
    fn process(&self, _: &[Step], buf: &mut [f32], _: u32, _: f64) {
        buf.iter_mut().for_each(|v| *v = v.clamp(-THRESHOLD, THRESHOLD));
    }
}

/// A 64-frame delay that reports its latency (test only).
struct Late;
impl RackEffect for Late {
    fn spec(&self) -> EffectSpec {
        EffectSpec { id: "ec.audio.test.buslate", name: "Bus Late", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
    }
    fn preroll(&self, _: &Params, _: u32) -> f64 {
        0.0
    }
    fn latency(&self, _: &Params, _: u32) -> usize {
        64
    }
    fn process(&self, _: &[Step], buf: &mut [f32], _: u32, _: f64) {
        let frames = buf.len() / 2;
        let d = 64.min(frames);
        buf.copy_within(0..(frames - d) * 2, d * 2);
        buf[..d * 2].fill(0.0);
    }
}

/// Silences everything, but only works on layers (passes through on a bus).
struct LayersOnly;
impl RackEffect for LayersOnly {
    fn spec(&self) -> EffectSpec {
        EffectSpec { id: "ec.audio.test.layersonly", name: "Layers Only", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
    }
    fn preroll(&self, _: &Params, _: u32) -> f64 {
        0.0
    }
    fn layers_only(&self) -> bool {
        true
    }
    fn process(&self, _: &[Step], buf: &mut [f32], _: u32, _: f64) {
        buf.fill(0.0);
    }
}

static HARD_CLIP: HardClip = HardClip;
static LATE: Late = Late;
static LAYERS_ONLY: LayersOnly = LayersOnly;

fn install() {
    audio_rack::install_test_effect(&HARD_CLIP);
    audio_rack::install_test_effect(&LATE);
    audio_rack::install_test_effect(&LAYERS_ONLY);
}

/// Footage items as functions of the source sample index at [`SR`] (the same on L and R), silent
/// outside 0 … [`SECONDS`].
#[derive(Default)]
struct Srcs(HashMap<ItemId, fn(i64) -> f32>);

impl FootageSource for Srcs {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let f = *self.0.get(&item)?;
        let j0 = start.to_units_floor(i64::from(rate));
        let len = (SECONDS * f64::from(SR)) as i64;
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = if (0..len).contains(&j) { f(j) } else { 0.0 };
                    [v, v]
                })
                .collect(),
        )
    }
}

fn dc02(_: i64) -> f32 {
    0.2
}
fn dc03(_: i64) -> f32 {
    0.3
}
fn dc04(_: i64) -> f32 {
    0.4
}
fn dc08(_: i64) -> f32 {
    0.8
}

/// Deterministic white noise in −0.5 … 0.5, in 50 ms bursts every 200 ms (dynamics move).
fn pulsed(j: i64) -> f32 {
    if (j / 2400) % 4 != 0 {
        return 0.0;
    }
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn click(j: i64) -> f32 {
    if j == i64::from(SR) { 1.0 } else { 0.0 }
}

fn secs(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

/// A comp (a sequence with `tracks` audio tracks when `tracks > 0`) being built.
struct Fx {
    p: Project,
    src: Srcs,
    comp: Comp,
}

impl Fx {
    fn new(tracks: usize) -> Fx {
        let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS));
        if tracks > 0 {
            comp.edit = Some(EditLayout { audio_tracks: (0..tracks).map(|k| Track::new(&format!("A{}", k + 1))).collect(), ..EditLayout::default() });
        }
        Fx { p: Project::default(), src: Srcs::default(), comp }
    }

    /// A clip playing `f` over the whole comp on audio track `lane` (`None`: a plain layer).
    fn clip(&mut self, f: fn(i64) -> f32, lane: Option<u16>) -> usize {
        let footage = Footage {
            path: "x.wav".into(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(25, 1),
            duration: secs(SECONDS),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        };
        let item = self.p.add_item("x.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage));
        self.src.0.insert(item, f);
        let mut l = build::layer(&mut self.p, &self.comp, "clip", LayerSource::Footage { item }, (64, 64), None);
        l.out_point = secs(SECONDS);
        l.clip = lane.map(|a| ClipMeta { audio: Some(a), ..ClipMeta::default() });
        self.comp.layers.push(l);
        self.comp.layers.len() - 1
    }

    /// A bus layer for `key` at the bottom of the stack with `fx` (effect ids) on it.
    fn bus(&mut self, key: AudioBus, fx: &[&str]) -> usize {
        install();
        let mut l = build::layer(&mut self.p, &self.comp, &key.layer_name(), LayerSource::Null, (64, 64), None);
        l.audio_bus = Some(key);
        let mut ids = Ids(&mut self.p.next_id);
        l.props.children.push(build::audio(&mut ids).into());
        for id in fx {
            let mut next = self.p.next_id;
            let g = match audio_rack::get(id) {
                Some(e) => {
                    let spec = e.spec();
                    effectcraft_effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [64.0, 64.0])
                }
                None => {
                    let spec = effectcraft_effects::find(id).unwrap_or_else(|| panic!("{id}"));
                    effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0])
                }
            };
            self.p.next_id = next;
            l.props.sub_mut("effects").expect("effects").children.push(g.into());
        }
        self.comp.layers.push(l);
        self.comp.layers.len() - 1
    }

    fn levels(&mut self, i: usize, db: f64) {
        self.comp.layers[i].props.prop_mut("audio/levels").expect("levels").value = Value::Vec2([db, db]);
    }

    fn effect_param(&mut self, i: usize, nth: usize, k: &str, v: Value) {
        let fx = self.comp.layers[i].props.sub_mut("effects").expect("effects");
        let g = fx.children.get_mut(nth).and_then(|c| c.as_group_mut()).expect("group");
        g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).value = v;
    }

    fn track(&mut self, n: usize) -> &mut Track {
        &mut self.comp.edit.as_mut().expect("sequence").audio_tracks[n]
    }

    fn done(self) -> (Project, Srcs, ItemId) {
        let mut p = self.p;
        let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(self.comp.into()));
        (p, self.src, cid)
    }
}

/// `frames` frames of the mix from comp sample `from`, in blocks of `block` frames.
fn render(p: &Project, s: &Srcs, cid: ItemId, from: i64, frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    let mut i = 0;
    while i < frames {
        let k = block.min(frames - i);
        out.extend(mix_comp(p, s, None, cid, Tick::from_units(from + i as i64, i64::from(SR)), k, SR));
        i += k;
    }
    out
}

fn at_1s(p: &Project, s: &Srcs, cid: ItemId) -> Vec<f32> {
    render(p, s, cid, i64::from(SR), 256, 256)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn has_plan(p: &Project, s: &Srcs, cid: ItemId) -> bool {
    let comp = p.comp(cid).expect("comp");
    plan(&MixEnv { project: p, footage: s, expr: None, comp_id: cid, comp, rate: SR, depth: 0 }).is_some()
}

#[test]
fn clip_levels_go_into_the_bus_effects_and_the_track_volume_after_them() {
    let mut fx = Fx::new(1);
    let c = fx.clip(dc02, Some(0));
    fx.levels(c, 12.0);
    fx.bus(AudioBus::Track(0), &["ec.audio.test.busclip"]);
    let (p, s, cid) = fx.done();
    assert!(has_plan(&p, &s, cid));
    let out = at_1s(&p, &s, cid);
    assert!(out.iter().all(|v| (v - THRESHOLD).abs() < 1e-6), "0.2 at +12 dB is clipped at the threshold: {}", out[0]);

    let mut fx = Fx::new(1);
    let c = fx.clip(dc02, Some(0));
    fx.levels(c, 12.0);
    fx.bus(AudioBus::Track(0), &["ec.audio.test.busclip"]);
    fx.track(0).gain_db = -12.0;
    let (p, s, cid) = fx.done();
    let out = at_1s(&p, &s, cid);
    let want = THRESHOLD * db_to_gain(-12.0);
    assert!(out.iter().all(|v| (v - want).abs() < 1e-6), "the fader after the clip: {} vs {want} (≈ threshold × 0.25)", out[0]);
}

#[test]
fn the_master_clips_the_sum_of_the_tracks_once() {
    let mut fx = Fx::new(2);
    fx.clip(dc04, Some(0));
    fx.clip(dc04, Some(1));
    fx.bus(AudioBus::Master, &["ec.audio.test.busclip"]);
    let (p, s, cid) = fx.done();
    let out = at_1s(&p, &s, cid);
    assert!(out.iter().all(|v| (v - THRESHOLD).abs() < 1e-6), "0.4 + 0.4 clipped once: {}", out[0]);
}

#[test]
fn a_bus_without_processing_changes_no_sample() {
    let build = |bus: Option<(AudioBus, bool)>| {
        let mut fx = Fx::new(2);
        fx.clip(pulsed, Some(0));
        let c = fx.clip(dc03, Some(1));
        fx.levels(c, -3.0);
        fx.track(1).gain_db = -4.5;
        fx.clip(dc02, None);
        if let Some((key, disabled)) = bus {
            let b = fx.bus(key, if disabled { &["ec.audio.test.busclip", "ec.audio.compressor"] } else { &[] });
            if disabled {
                for g in fx.comp.layers[b].props.sub_mut("effects").expect("fx").children.iter_mut().filter_map(|c| c.as_group_mut()) {
                    g.enabled = false;
                }
            }
        }
        fx.done()
    };
    let (p, s, cid) = build(None);
    let reference = bits(&render(&p, &s, cid, 3 * i64::from(SR), 4096, 1024));
    for bus in [(AudioBus::Track(0), false), (AudioBus::Track(1), true), (AudioBus::Master, false), (AudioBus::Master, true)] {
        let (p, s, cid) = build(Some(bus));
        assert!(!has_plan(&p, &s, cid), "{bus:?}: no plan");
        assert_eq!(bits(&render(&p, &s, cid, 3 * i64::from(SR), 4096, 1024)), reference, "{bus:?} is bit-identical to no bus");
    }
}

#[test]
fn a_layers_only_effect_passes_through_on_a_bus() {
    let (p, s, cid) = {
        let mut fx = Fx::new(1);
        fx.clip(dc03, Some(0));
        fx.bus(AudioBus::Master, &["ec.audio.test.layersonly"]);
        fx.done()
    };
    assert!(!has_plan(&p, &s, cid), "a layers-only effect doesn't make the bus process");
    assert!(at_1s(&p, &s, cid).iter().all(|v| (v - 0.3).abs() < 1e-6));
    let comp = p.comp(cid).expect("comp");
    let listed = super::layers_only_on_buses(comp);
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].1, "ec.audio.test.layersonly");
}

#[test]
fn a_constant_master_level_takes_the_fast_path() {
    let build = |db: Option<f64>| {
        let mut fx = Fx::new(2);
        fx.clip(pulsed, Some(0));
        fx.clip(dc03, Some(1));
        if let Some(db) = db {
            let b = fx.bus(AudioBus::Master, &[]);
            fx.levels(b, db);
        }
        fx.done()
    };
    let (p, s, cid) = build(None);
    let dry = render(&p, &s, cid, 3 * i64::from(SR), 4096, 1024);
    let (p, s, cid) = build(Some(-6.0));
    assert!(!has_plan(&p, &s, cid), "a constant master level needs no bus mix");
    let wet = render(&p, &s, cid, 3 * i64::from(SR), 4096, 1024);
    let g = db_to_gain(-6.0);
    assert!((g - 0.501).abs() < 1e-3);
    // Within 1e-6 of full scale, not of the mixed sample: the level folds
    // into each layer's gain (`bus::fold_master`), so where the pulses cancel the 0.3 DC (a mix
    // of 0.0012) f32 rounds the two 0.15-sized gained terms, 1e-8 apart from `d × g`.
    for (w, d) in wet.iter().zip(&dry) {
        assert!((w - d * g).abs() <= 1e-6, "{w} vs {d} × {g}");
    }
}

#[test]
fn a_keyed_master_fader_follows_its_curve_on_the_absolute_grid() {
    let mut fx = Fx::new(1);
    fx.clip(dc04, Some(0));
    let b = fx.bus(AudioBus::Master, &[]);
    fx.comp.layers[b].props.prop_mut("audio/levels").expect("levels").keys =
        vec![Keyframe::new(secs(1.0), Value::Vec2([0.0, 0.0])), Keyframe::new(secs(2.0), Value::Vec2([-96.0, -96.0]))];
    let (p, s, cid) = fx.done();
    assert!(has_plan(&p, &s, cid), "an animated fader goes through the bus mix");
    let a = render(&p, &s, cid, i64::from(SR), SR as usize, 1000);
    let c = render(&p, &s, cid, i64::from(SR), SR as usize, 4096);
    assert_eq!(bits(&a), bits(&c), "the fader's grid is absolute");
    assert!((a[0] - 0.4).abs() < 1e-6 && a[a.len() - 2].abs() < 1e-3, "{} … {}", a[0], a[a.len() - 2]);
}

#[test]
fn bus_dynamics_are_block_independent() {
    let mut fx = Fx::new(2);
    fx.clip(pulsed, Some(0));
    fx.clip(pulsed, Some(1));
    let t = fx.bus(AudioBus::Track(0), &["ec.audio.compressor"]);
    fx.effect_param(t, 0, "threshold", Value::Scalar(-30.0));
    let m = fx.bus(AudioBus::Master, &["ec.audio.limiter"]);
    fx.effect_param(m, 0, "inputGain", Value::Scalar(6.0));
    fx.effect_param(m, 0, "ceiling", Value::Scalar(-6.0));
    let (p, s, cid) = fx.done();
    let from = 3 * i64::from(SR);
    let a = render(&p, &s, cid, from, 4 * 4096, 1024);
    let b = render(&p, &s, cid, from, 4 * 4096, 4096);
    let d = max_diff(&a, &b);
    assert!(d <= 1e-4, "1024- vs 4096-frame blocks differ by {d}");
    let mut dry = Fx::new(2);
    dry.clip(pulsed, Some(0));
    dry.clip(pulsed, Some(1));
    let (dp, ds, dc) = dry.done();
    assert!(max_diff(&a, &render(&dp, &ds, dc, from, 4 * 4096, 4096)) > 1e-3, "the buses did something");
}

#[test]
fn latency_on_a_bus_keeps_a_click_on_its_sample() {
    for key in [AudioBus::Track(0), AudioBus::Master] {
        let mut fx = Fx::new(1);
        fx.clip(click, Some(0));
        fx.bus(key, &["ec.audio.test.buslate"]);
        let (p, s, cid) = fx.done();
        for block in [100, 1024] {
            let out = render(&p, &s, cid, i64::from(SR) - 500, 1000, block);
            let peak = out.as_chunks::<2>().0.iter().position(|f| f[0] != 0.0);
            assert_eq!(peak, Some(500), "{key:?}, blocks of {block}: the click stays on its sample");
            assert!(out.iter().filter(|v| **v != 0.0).count() == 2, "{key:?}: one click, both channels");
        }
    }
}

#[test]
fn a_precomps_master_bus_applies_to_that_precomp_only() {
    let mut inner = Fx::new(0);
    inner.clip(dc08, None);
    inner.bus(AudioBus::Master, &["ec.audio.test.busclip"]);
    let (p, src, inner_id) = inner.done();
    let mut outer = Fx { p, src, comp: Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS)) };
    let mut pre = build::layer(&mut outer.p, &outer.comp, "inner", LayerSource::Comp { item: inner_id }, (64, 64), None);
    pre.out_point = secs(SECONDS);
    outer.comp.layers.push(pre);
    outer.clip(dc03, None);
    let (p, s, cid) = outer.done();
    let out = at_1s(&p, &s, cid);
    assert!(out.iter().all(|v| (v - 0.8).abs() < 1e-6), "the precomp's 0.8 clipped to 0.5, plus 0.3 unclipped: {}", out[0]);
}

#[test]
fn pan_is_a_balance_and_zero_changes_nothing() {
    let build = |pan: Option<f64>, bus: bool| {
        let mut fx = Fx::new(1);
        let c = fx.clip(dc04, Some(0));
        fx.levels(c, -2.0);
        fx.track(0).gain_db = -3.0;
        if let Some(pan) = pan {
            fx.track(0).pan = pan;
        }
        if bus {
            fx.bus(AudioBus::Track(0), &["ec.audio.test.busclip"]);
        }
        fx.done()
    };
    let (p, s, cid) = build(None, false);
    let centre = at_1s(&p, &s, cid);
    let (p, s, cid) = build(Some(0.0), false);
    assert_eq!(bits(&at_1s(&p, &s, cid)), bits(&centre), "pan 0 is bit-identical");
    let (p, s, cid) = build(Some(100.0), false);
    let right = at_1s(&p, &s, cid);
    for (f, c) in right.as_chunks::<2>().0.iter().zip(centre.as_chunks::<2>().0) {
        assert_eq!((f[0], f[1].to_bits()), (0.0, c[1].to_bits()), "pan +100: L silent, R unchanged");
    }
    let (p, s, cid) = build(Some(-50.0), false);
    let left = at_1s(&p, &s, cid);
    for (f, c) in left.as_chunks::<2>().0.iter().zip(centre.as_chunks::<2>().0) {
        assert_eq!((f[0].to_bits(), f[1].to_bits()), (c[0].to_bits(), (c[1] * 0.5).to_bits()), "pan −50 halves R only");
    }
    // With a track bus the pan applies after it: the clip (0.4 at −2 dB) is under the clip
    // threshold, so the result is the same as without the bus.
    let (p, s, cid) = build(Some(-50.0), true);
    assert!(max_diff(&at_1s(&p, &s, cid), &left) < 1e-6);
}

/// `mix_into` as it was in earlier versions (the loop body inline, the track volume only).
fn old_mix(p: &Project, s: &Srcs, cid: ItemId, start: Tick, frames: usize) -> Vec<f32> {
    let comp = p.comp(cid).expect("comp");
    let env = MixEnv { project: p, footage: s, expr: None, comp_id: cid, comp, rate: SR, depth: 0 };
    let rate = SR;
    let mut out = vec![0.0f32; frames * 2];
    let old_levels = |l: &Layer, t: Tick| -> (f32, f32) {
        let Some(g) = l.props.sub("audio") else { return (1.0, 1.0) };
        let [a, b] = env.ctx(t).v2(l, g, "levels", [0.0, 0.0]);
        let track = db_to_gain(effectcraft_project::edit_sequence::track_gain_db(env.comp, l));
        (db_to_gain(a) * track, db_to_gain(b) * track)
    };
    let any_solo = comp.layers.iter().any(|l| l.switches.solo && audible(p, l));
    let s0 = start.to_units_floor(rate as i64);
    for l in &comp.layers {
        if !audible(p, l) || (any_solo && !l.switches.solo) || l.stretch == 0.0 || l.stretch.is_nan() {
            continue;
        }
        let a = (units_ceil(l.in_point, rate) - s0).clamp(0, frames as i64) as usize;
        let b = (units_ceil(l.out_point, rate) - s0).clamp(0, frames as i64) as usize;
        if a >= b {
            continue;
        }
        let t_a = sample_tick(s0 + a as i64, rate);
        if let Some(step) = level_step(l) {
            let (i_a, i_b) = (s0 + a as i64, s0 + b as i64);
            let k0 = i_a.div_euclid(step);
            let gains: Vec<(f32, f32)> = (k0..=(i_b - 1).div_euclid(step) + 1).map(|k| old_levels(l, sample_tick(k * step, rate))).collect();
            if gains.iter().all(|g| g.0 == 0.0 && g.1 == 0.0) {
                continue;
            }
            let mut buf = env.layer_audio(l, i_a, b - a);
            env.declick(l, i_a, &mut buf);
            for (i, f) in buf.as_chunks::<2>().0.iter().enumerate() {
                let s = i_a + i as i64;
                let k = usize::try_from(s.div_euclid(step) - k0).unwrap_or(0);
                let (Some(p), Some(q)) = (gains.get(k), gains.get(k + 1)) else { continue };
                let x = s.rem_euclid(step) as f32 / step as f32;
                out[(a + i) * 2] += f[0] * (p.0 + (q.0 - p.0) * x);
                out[(a + i) * 2 + 1] += f[1] * (p.1 + (q.1 - p.1) * x);
            }
            continue;
        }
        let (ll, lr) = old_levels(l, t_a);
        if ll == 0.0 && lr == 0.0 {
            continue;
        }
        let mut buf = env.layer_audio(l, s0 + a as i64, b - a);
        env.declick(l, s0 + a as i64, &mut buf);
        for (i, f) in buf.as_chunks::<2>().0.iter().enumerate() {
            out[(a + i) * 2] += f[0] * ll;
            out[(a + i) * 2 + 1] += f[1] * lr;
        }
    }
    out
}

#[test]
fn a_four_track_sequence_without_buses_mixes_as_before() {
    let mut fx = Fx::new(4);
    let a = fx.clip(pulsed, Some(0));
    fx.comp.layers[a].props.prop_mut("audio/levels").expect("levels").keys =
        vec![Keyframe::new(secs(2.0), Value::Vec2([-20.0, -20.0])), Keyframe::new(secs(4.0), Value::Vec2([0.0, -6.0]))];
    let b = fx.clip(dc03, Some(1));
    fx.levels(b, -4.0);
    fx.comp.layers[b].in_point = secs(2.5);
    fx.clip(dc02, Some(2));
    fx.clip(click, Some(3));
    fx.clip(dc04, None);
    fx.track(1).gain_db = -6.0;
    fx.track(2).gain_db = 3.5;
    let (p, s, cid) = fx.done();
    for (start, frames) in [(2 * i64::from(SR) - 300, 4096), (i64::from(SR) - 10, 64), (3 * i64::from(SR) + 17, 1500)] {
        let t = Tick::from_units(start, i64::from(SR));
        assert_eq!(bits(&mix_comp(&p, &s, None, cid, t, frames, SR)), bits(&old_mix(&p, &s, cid, t, frames)), "block at {start}");
    }
}

/// 4 tracks with a Compressor (200 ms release, ≈ 1.8 s pre-roll) on every
/// track bus and the Limiter on the master mix at least 10× real time (release builds).
#[test]
#[ignore = "timing: run with --release -- --ignored"]
fn bus_mix_is_ten_times_real_time() {
    let mut fx = Fx::new(4);
    for k in 0..4 {
        fx.clip(pulsed, Some(k));
        let b = fx.bus(AudioBus::Track(k), &["ec.audio.compressor"]);
        fx.effect_param(b, 0, "release", Value::Scalar(200.0));
    }
    fx.bus(AudioBus::Master, &["ec.audio.limiter"]);
    let (p, s, cid) = fx.done();
    let seconds = 4.0;
    let frames = (seconds * f64::from(SR)) as usize;
    let t = std::time::Instant::now();
    // Preview-sized blocks (one 25 fps frame each).
    let out = render(&p, &s, cid, 2 * i64::from(SR), frames, 1920);
    let took = t.elapsed().as_secs_f64();
    eprintln!("bus mix, per-block pre-roll: {:.1}× real time ({took:.2} s for {seconds} s)", seconds / took);
    assert!(out.iter().any(|v| *v != 0.0));
    // Preview and export mix through the chunk cache (no per-block
    // pre-roll): that is the path the 10× is for.
    let chunks = crate::audio::AudioChunks::default();
    let t = std::time::Instant::now();
    let mut i = 0;
    while i < frames {
        let k = 1920.min(frames - i);
        let at = Tick::from_units(2 * i64::from(SR) + i as i64, i64::from(SR));
        crate::audio::mix_comp_cached(&p, &s, None, cid, at, k, SR, &chunks);
        i += k;
    }
    let took = t.elapsed().as_secs_f64();
    let speed = seconds / took;
    eprintln!("bus mix, chunk cache: {speed:.1}× real time ({took:.2} s for {seconds} s)");
    assert!(speed >= 10.0, "{speed:.1}× real time");
}

// ---- meter taps

/// A 4-track fixture: animated levels on A1, a late clip on A2, a Tone-less plain layer (no lane),
/// pulses and clicks; `bus` adds a Compressor-free clip-limiting track bus on A1 and a master bus.
/// `only`: just that track's clips.
fn tap_fixture(bus: bool, only: Option<u16>) -> (Project, Srcs, ItemId) {
    let mut fx = Fx::new(4);
    let keep = |lane: u16| only.is_none_or(|o| o == lane);
    if keep(0) {
        let a = fx.clip(pulsed, Some(0));
        fx.comp.layers[a].props.prop_mut("audio/levels").expect("levels").keys =
            vec![Keyframe::new(secs(2.0), Value::Vec2([-20.0, -20.0])), Keyframe::new(secs(4.0), Value::Vec2([0.0, -6.0]))];
    }
    if keep(1) {
        let b = fx.clip(dc03, Some(1));
        fx.levels(b, -4.0);
        fx.comp.layers[b].in_point = secs(2.5);
    }
    if keep(2) {
        fx.clip(dc02, Some(2));
    }
    if keep(3) {
        fx.clip(click, Some(3));
    }
    if only.is_none() {
        fx.clip(dc04, None);
    }
    fx.track(1).gain_db = -6.0;
    fx.track(2).gain_db = 3.5;
    fx.track(2).pan = -40.0;
    if bus {
        fx.bus(AudioBus::Track(0), &["ec.audio.test.busclip"]);
        fx.bus(AudioBus::Master, &["ec.audio.test.busclip"]);
    }
    fx.done()
}

#[test]
fn tapped_mix_is_bit_identical() {
    for bus in [false, true] {
        let (p, s, cid) = tap_fixture(bus, None);
        assert_eq!(has_plan(&p, &s, cid), bus);
        for (start, frames) in [(2 * i64::from(SR) - 300, 4096), (i64::from(SR) - 10, 64), (3 * i64::from(SR) + 17, 1500), (0, 1)] {
            let t = Tick::from_units(start, i64::from(SR));
            let mut taps = Taps::default();
            let tapped = mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut taps);
            assert_eq!(bits(&tapped), bits(&mix_comp(&p, &s, None, cid, t, frames, SR)), "bus {bus}, block at {start}");
            assert_eq!(taps.tracks.len(), 4);
            assert_eq!(taps.master, TapStats::of(&tapped, 1.0, 1.0), "the master tap is the output");
        }
    }
}

#[test]
fn tap_peaks_match_a_direct_computation() {
    for bus in [false, true] {
        let t = Tick::from_units(3 * i64::from(SR), i64::from(SR));
        let frames = 4800;
        let (p, s, cid) = tap_fixture(bus, None);
        let mut taps = Taps::default();
        mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut taps);
        for lane in 0..4u16 {
            // The track mixed alone (no other clip, no master bus effect on its own sum).
            let (p1, s1, cid1) = tap_fixture(false, Some(lane));
            let alone = if bus && lane == 0 {
                // Track 0's bus clips at the threshold: the clip's own mix, clipped by hand.
                let mut v = mix_comp(&p1, &s1, None, cid1, t, frames, SR);
                v.iter_mut().for_each(|x| *x = x.clamp(-THRESHOLD, THRESHOLD));
                v
            } else {
                mix_comp(&p1, &s1, None, cid1, t, frames, SR)
            };
            let want = TapStats::of(&alone, 1.0, 1.0);
            let got = taps.tracks[usize::from(lane)];
            assert_eq!(got.frames, frames);
            for c in 0..2 {
                assert!((got.peak[c] - want.peak[c]).abs() < 1e-5, "bus {bus}, track {lane}, channel {c}: peak {} vs {}", got.peak[c], want.peak[c]);
                assert!((got.mean_square[c] - want.mean_square[c]).abs() < 1e-6, "bus {bus}, track {lane}, channel {c}: mean square");
            }
        }
    }
}

#[test]
fn a_muted_track_taps_silence_and_the_others_keep_their_levels() {
    let t = Tick::from_units(3 * i64::from(SR), i64::from(SR));
    let (p, s, cid) = tap_fixture(false, None);
    let mut loud = Taps::default();
    mix_comp_tapped(&p, &s, None, cid, t, 2400, SR, &mut loud);
    assert!(loud.tracks[1].peak[0] > 0.0);
    // What `tracks.set {off}` does to the track's clips (the sequence sync).
    let (mut p, s, cid) = tap_fixture(false, None);
    let comp = p.comp_mut(cid).expect("comp");
    for l in comp.layers.iter_mut().filter(|l| l.clip.as_ref().and_then(|c| c.audio) == Some(1)) {
        l.switches.audio = false;
    }
    let mut quiet = Taps::default();
    mix_comp_tapped(&p, &s, None, cid, t, 2400, SR, &mut quiet);
    assert_eq!(quiet.tracks[1], TapStats::silent(2400), "the muted track meters nothing");
    assert_eq!(quiet.tracks[0], loud.tracks[0]);
    assert_eq!(quiet.tracks[2], loud.tracks[2]);
}

/// A track's tap is before the master fader whether a bus processes or not
/// (a constant master level folded into the gains used to lower the track meters, and a silent
/// master emptied them, only while no bus processed).
#[test]
fn track_taps_are_before_the_master_fader_with_and_without_a_plan() {
    let t = Tick::from_units(3 * i64::from(SR), i64::from(SR));
    let frames = 2400;
    let (p, s, cid) = tap_fixture(false, None);
    let mut want = Taps::default();
    mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut want);
    for (db, processing) in [(-6.0, false), (-96.0, false), (-6.0, true)] {
        let (p, s, cid) = tap_fixture(false, None);
        let comp = p.comp(cid).expect("comp").clone();
        let mut fx = Fx { p, src: s, comp };
        let m = fx.bus(AudioBus::Master, if processing { &["ec.audio.test.busclip"] } else { &[] });
        fx.levels(m, db);
        let Fx { mut p, src: s, comp } = fx;
        *p.comp_mut(cid).expect("comp") = comp;
        assert_eq!(has_plan(&p, &s, cid), processing);
        let mut got = Taps::default();
        let out = mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut got);
        assert_eq!(bits(&out), bits(&mix_comp(&p, &s, None, cid, t, frames, SR)), "{db} dB: the samples are unchanged");
        for lane in 0..4 {
            for c in 0..2 {
                let (g, w) = (got.tracks[lane].peak[c], want.tracks[lane].peak[c]);
                assert!((g - w).abs() <= 1e-5 * w.max(1.0), "{db} dB master, plan {processing}, track {lane}, channel {c}: {g} vs {w}");
            }
        }
    }
    assert!(want.tracks[1].peak[0] > 0.0);
}

/// A muted track (or one another track's solo silences) is silent
/// after its bus too: its bus doesn't run, so a Tone on it, or an effect's tail, isn't heard and
/// its meter reads nothing. Mute / solo used to act on the clips only.
#[test]
fn a_muted_or_unsoloed_tracks_bus_is_silent() {
    let t = Tick::from_units(i64::from(SR), i64::from(SR));
    let frames = 2400;
    let build = |tone: bool, silence: Option<&str>| {
        let mut fx = Fx::new(2);
        fx.clip(dc02, Some(0));
        let b = fx.clip(dc03, Some(1));
        if tone {
            fx.bus(AudioBus::Track(1), &["ec.audio.tone"]);
        }
        match silence {
            Some("mute") => fx.track(1).off = true,
            Some("solo") => fx.track(0).solo = true,
            _ => {}
        }
        // What the sequence sync does to the silenced track's clips.
        if silence.is_some() {
            fx.comp.layers[b].switches.audio = false;
        }
        fx.done()
    };
    let (p, s, cid) = build(false, Some("mute"));
    let want = mix_comp(&p, &s, None, cid, t, frames, SR);
    let (p, s, cid) = build(true, None);
    assert!(max_diff(&mix_comp(&p, &s, None, cid, t, frames, SR), &want) > 0.01, "the Tone sounds while the track plays");
    for how in ["mute", "solo"] {
        let (p, s, cid) = build(true, Some(how));
        let mut taps = Taps::default();
        let got = mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut taps);
        assert_eq!(bits(&got), bits(&want), "{how}: only the other track sounds");
        assert_eq!(taps.tracks[1], TapStats::silent(frames), "{how}: the silenced track meters nothing");
        let chunks = crate::audio::AudioChunks::default();
        let cached = crate::audio::mix_comp_cached(&p, &s, None, cid, t, frames, SR, &chunks);
        assert_eq!(bits(&cached), bits(&want), "{how}: through the chunk cache too");
    }
}

/// A clip's own Solo switch (not only the Edit view's track solo) silences the other tracks'
/// buses: a Tone on track 1's bus isn't heard while a clip on track 0 is soloed, and is while a
/// clip on track 1 is.
#[test]
fn a_soloed_clip_silences_the_other_tracks_bus() {
    let t = Tick::from_units(i64::from(SR), i64::from(SR));
    let frames = 2400;
    // Which track's clip has the Solo switch on (None: no solo), and whether track 1 has the Tone.
    let build = |tone: bool, solo: Option<usize>| {
        let mut fx = Fx::new(2);
        let a = fx.clip(dc02, Some(0));
        let b = fx.clip(dc03, Some(1));
        if tone {
            fx.bus(AudioBus::Track(1), &["ec.audio.tone"]);
        }
        match solo {
            Some(0) => fx.comp.layers[a].switches.solo = true,
            Some(_) => fx.comp.layers[b].switches.solo = true,
            None => {}
        }
        fx.done()
    };
    let (p, s, cid) = build(false, Some(0));
    let want = mix_comp(&p, &s, None, cid, t, frames, SR);
    let (p, s, cid) = build(true, Some(0));
    let mut taps = Taps::default();
    let got = mix_comp_tapped(&p, &s, None, cid, t, frames, SR, &mut taps);
    assert_eq!(bits(&got), bits(&want), "only the soloed clip sounds, not track 1's Tone");
    assert_eq!(taps.tracks[1], TapStats::silent(frames), "the unsoloed track meters nothing");
    let chunks = crate::audio::AudioChunks::default();
    assert_eq!(bits(&crate::audio::mix_comp_cached(&p, &s, None, cid, t, frames, SR, &chunks)), bits(&want), "through the chunk cache too");
    // The soloed clip's own track keeps its bus.
    let (p, s, cid) = build(true, Some(1));
    let (p0, s0, cid0) = build(false, Some(1));
    assert!(
        max_diff(&mix_comp(&p, &s, None, cid, t, frames, SR), &mix_comp(&p0, &s0, None, cid0, t, frames, SR)) > 0.01,
        "the Tone sounds on the soloed clip's track"
    );
    // Nothing soloed: the Tone sounds as before.
    let (p, s, cid) = build(true, None);
    let (p0, s0, cid0) = build(false, None);
    assert!(max_diff(&mix_comp(&p, &s, None, cid, t, frames, SR), &mix_comp(&p0, &s0, None, cid0, t, frames, SR)) > 0.01);
}

// ---------------------------------------------------------------- sidechain keys

use effectcraft_effects::audio_side::{AUTODUCK_ID, SIDECHAIN};

use super::super::rack_host::{NOTE_BUS_FOR_LAYER, NOTE_CYCLE, NOTE_MISSING};

/// A 1 kHz "dialogue" at −6 dBFS (48 samples a period).
fn dialogue(j: i64) -> f32 {
    0.5 * (std::f64::consts::TAU * j as f64 / 48.0).sin() as f32
}

impl Fx {
    /// Rack effect `id` added to the layer at stack index `i` (its next effect).
    fn add_fx(&mut self, i: usize, id: &str) {
        install();
        let spec = audio_rack::get(id).map(|e| e.spec()).unwrap_or_else(|| panic!("{id}"));
        let mut next = self.p.next_id;
        let g = effectcraft_effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        self.p.next_id = next;
        let l = &mut self.comp.layers[i];
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
    }

    /// Auto Duck (the `nth` effect of layer `i`) listens to the layer at stack index `key`.
    fn key(&mut self, i: usize, nth: usize, key: usize) {
        let id = self.comp.layers[key].id.0;
        self.effect_param(i, nth, SIDECHAIN, Value::Layer(Some(id)));
    }

    /// The clip at stack index `i` plays only between `a` and `b` seconds.
    fn span(&mut self, i: usize, a: f64, b: f64) {
        self.comp.layers[i].in_point = secs(a);
        self.comp.layers[i].out_point = secs(b);
    }
}

/// Dialogue on A1 from 2 to 4 s, music (0.2 DC) on A2 through Auto Duck keyed by the A1 bus.
fn duck_fixture(edit: impl FnOnce(&mut Fx, usize, usize)) -> (Project, Srcs, ItemId) {
    let mut fx = Fx::new(2);
    let d = fx.clip(dialogue, Some(0));
    fx.span(d, 2.0, 4.0);
    fx.clip(dc02, Some(1));
    let a1 = fx.bus(AudioBus::Track(0), &[]);
    let a2 = fx.bus(AudioBus::Track(1), &[AUTODUCK_ID]);
    fx.key(a2, 0, a1);
    edit(&mut fx, a1, a2);
    fx.done()
}

/// The RMS of track `n`'s tap over 0.5 s from `at` seconds.
fn track_rms(p: &Project, s: &Srcs, cid: ItemId, n: usize, at: f64) -> f32 {
    let mut taps = Taps::default();
    mix_comp_tapped(p, s, None, cid, secs(at), (SR / 2) as usize, SR, &mut taps);
    taps.tracks[n].rms()[0]
}

fn db(x: f32) -> f32 {
    20.0 * x.max(1e-9).log10()
}

fn sidechain_notes_of(p: &Project, cid: ItemId) -> Vec<crate::audio::SidechainNote> {
    crate::audio::sidechain_notes(p.comp(cid).expect("comp"))
}

#[test]
fn music_ducks_under_dialogue_by_the_amount_and_comes_back() {
    let (p, s, cid) = duck_fixture(|_, _, _| {});
    let during = track_rms(&p, &s, cid, 1, 3.0);
    let after = track_rms(&p, &s, cid, 1, 7.0);
    let before = track_rms(&p, &s, cid, 1, 0.5);
    assert!((db(after) - db(0.2)).abs() < 0.1 && (db(before) - db(0.2)).abs() < 0.1, "{before} {after}");
    assert!((db(during) - db(after) + 12.0).abs() <= 1.0, "ducked by {} dB", db(during) - db(after));
    // The dialogue track itself is untouched.
    assert!((track_rms(&p, &s, cid, 0, 3.0) - 0.5 / 2f32.sqrt()).abs() < 1e-3);
    assert!(sidechain_notes_of(&p, cid).is_empty());
}

#[test]
fn a_muted_key_track_stops_the_ducking_and_its_fader_does_not_change_it() {
    let (p, s, cid) = duck_fixture(|_, _, _| {});
    let ducked = track_rms(&p, &s, cid, 1, 3.0);
    let (p, s, cid) = duck_fixture(|fx, _, _| fx.track(0).off = true);
    assert!((db(track_rms(&p, &s, cid, 1, 3.0)) - db(0.2)).abs() < 0.1, "muting the dialogue stops the ducking");
    // The key is pre-fader: A1 at −20 dB ducks the music exactly as at 0 dB.
    let (p, s, cid) = duck_fixture(|fx, _, _| fx.track(0).gain_db = -20.0);
    assert!((track_rms(&p, &s, cid, 1, 3.0) - ducked).abs() < 1e-6, "the key's fader changes the ducking");
    // Nor does the key bus's own Audio Levels.
    let (p, s, cid) = duck_fixture(|fx, a1, _| fx.levels(a1, -20.0));
    assert!((track_rms(&p, &s, cid, 1, 3.0) - ducked).abs() < 1e-6, "the key bus's level changes the ducking");
}

#[test]
fn a_key_cycle_passes_both_through_with_a_note_and_never_hangs() {
    let (p, s, cid) = duck_fixture(|fx, a1, a2| {
        fx.add_fx(a1, AUTODUCK_ID);
        fx.key(a1, 0, a2);
    });
    assert!((db(track_rms(&p, &s, cid, 1, 3.0)) - db(0.2)).abs() < 0.1, "A2 passes through");
    assert!((track_rms(&p, &s, cid, 0, 3.0) - 0.5 / 2f32.sqrt()).abs() < 1e-3, "A1 passes through");
    let notes = sidechain_notes_of(&p, cid);
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(notes.iter().all(|n| n.note == NOTE_CYCLE));
    // A bus keyed by itself too.
    let (p, s, cid) = duck_fixture(|fx, _, a2| fx.key(a2, 0, a2));
    assert!((db(track_rms(&p, &s, cid, 1, 3.0)) - db(0.2)).abs() < 0.1);
    assert_eq!(sidechain_notes_of(&p, cid).len(), 1);
    // A missing key layer: no ducking, a note.
    let (p, s, cid) = duck_fixture(|fx, _, a2| fx.effect_param(a2, 0, SIDECHAIN, Value::Layer(Some(987_654))));
    assert!((db(track_rms(&p, &s, cid, 1, 3.0)) - db(0.2)).abs() < 0.1);
    assert_eq!(sidechain_notes_of(&p, cid)[0].note, NOTE_MISSING);
}

/// A plain comp: music (0.2 DC) with Auto Duck keyed by the dialogue layer. The dialogue is a whole
/// number of sine periods per window, so the mean of the mix is the music alone.
fn layer_fixture(edit: impl FnOnce(&mut Fx, usize, usize)) -> (Project, Srcs, ItemId) {
    let mut fx = Fx::new(0);
    let d = fx.clip(dialogue, None);
    fx.span(d, 2.0, 4.0);
    let m = fx.clip(dc02, None);
    fx.add_fx(m, AUTODUCK_ID);
    fx.key(m, 0, d);
    edit(&mut fx, d, m);
    fx.done()
}

fn mean_l(v: &[f32]) -> f32 {
    let n = v.len() / 2;
    (v.iter().step_by(2).map(|x| f64::from(*x)).sum::<f64>() / n.max(1) as f64) as f32
}

#[test]
fn a_layer_keyed_by_another_layer_ducks_in_a_plain_comp() {
    let (p, s, cid) = layer_fixture(|_, _, _| {});
    let during = mean_l(&mix_comp(&p, &s, None, cid, secs(3.0), 24_000, SR));
    let after = mean_l(&mix_comp(&p, &s, None, cid, secs(7.0), 24_000, SR));
    assert!((db(after) - db(0.2)).abs() < 0.05, "{after}: the release is over");
    assert!((db(during) - db(0.2) + 12.0).abs() <= 1.0, "{} dB", db(during) - db(0.2));
    // The key layer's Audio switch off: no ducking.
    let (p, s, cid) = layer_fixture(|fx, d, _| fx.comp.layers[d].switches.audio = false);
    assert!((mean_l(&mix_comp(&p, &s, None, cid, secs(3.0), 24_000, SR)) - 0.2).abs() < 1e-4);
}

#[test]
fn a_layer_keyed_by_a_bus_gets_no_key_and_a_note() {
    let mut fx = Fx::new(1);
    let d = fx.clip(dialogue, Some(0));
    fx.span(d, 2.0, 4.0);
    let m = fx.clip(dc02, None);
    let a1 = fx.bus(AudioBus::Track(0), &[]);
    fx.add_fx(m, AUTODUCK_ID);
    fx.key(m, 0, a1);
    let (p, s, cid) = fx.done();
    // The dialogue averages out: the music passes through.
    assert!((mean_l(&mix_comp(&p, &s, None, cid, secs(3.0), 24_000, SR)) - 0.2).abs() < 1e-4);
    assert_eq!(sidechain_notes_of(&p, cid)[0].note, NOTE_BUS_FOR_LAYER);
}

#[test]
fn ducking_is_the_same_in_1024_and_4096_frame_blocks() {
    let (p, s, cid) = duck_fixture(|_, _, _| {});
    let from = (1.95 * f64::from(SR)) as i64; // across the dialogue's start
    let a = render(&p, &s, cid, from, 16_384, 1024);
    let b = render(&p, &s, cid, from, 16_384, 4096);
    assert!(max_diff(&a, &b) <= 1e-4, "{}", max_diff(&a, &b));
    let from = (4.1 * f64::from(SR)) as i64; // in the hold and the release
    assert!(max_diff(&render(&p, &s, cid, from, 16_384, 1024), &render(&p, &s, cid, from, 16_384, 4096)) <= 1e-4);
    // A layer key too.
    let (p, s, cid) = layer_fixture(|_, _, _| {});
    assert!(max_diff(&render(&p, &s, cid, from, 8192, 1024), &render(&p, &s, cid, from, 8192, 4096)) <= 1e-4);
}

/// The chunk cache follows the key: a layer keyed by another layer is cached under the whole comp's
/// sound, so muting the key (a new snapshot) stops the ducking through the same cache.
#[test]
fn the_chunk_cache_follows_a_layer_key() {
    let chunks = crate::audio::AudioChunks::new(64 << 20, crate::audio::ChunkSize::Seconds(1.0));
    let (p, s, cid) = layer_fixture(|_, _, _| {});
    let cached = mean_l(&crate::audio::mix_comp_cached(&p, &s, None, cid, secs(3.0), 24_000, SR, &chunks));
    assert!((db(cached) - db(0.2) + 12.0).abs() <= 1.0, "{cached}");
    let (p, s, cid) = layer_fixture(|fx, d, _| fx.comp.layers[d].switches.audio = false);
    let cached = mean_l(&crate::audio::mix_comp_cached(&p, &s, None, cid, secs(3.0), 24_000, SR, &chunks));
    assert!((cached - 0.2).abs() < 1e-4, "a stale chunk ducks under a muted key: {cached}");
}

/// A duplicated key bus: the copy above it in the stack is the live one and
/// the original (the layer the sidechain names) goes inert. The key is the track, so the music
/// still ducks, through the live copy, with no note (it stopped ducking while the badge said
/// "◂A1").
#[test]
fn a_duplicated_key_bus_still_ducks_through_the_live_copy() {
    let (p, s, cid) = duck_fixture(|_, _, _| {});
    let ducked = track_rms(&p, &s, cid, 1, 3.0);
    let (p, s, cid) = duck_fixture(|fx, a1, _| {
        let mut copy = fx.comp.layers[a1].clone();
        copy.id = effectcraft_project::LayerId(fx.p.next_id);
        fx.p.next_id += 1;
        fx.comp.layers.insert(a1, copy);
    });
    let comp = p.comp(cid).expect("comp");
    let original = comp.layers.iter().filter(|l| l.audio_bus == Some(AudioBus::Track(0))).nth(1).expect("the original").id;
    assert!(!effectcraft_project::audio_mix::is_live(comp, comp.layers.iter().position(|l| l.id == original).expect("index")), "the original is inert");
    assert!((track_rms(&p, &s, cid, 1, 3.0) - ducked).abs() < 1e-6, "still ducks under A1");
    assert!(sidechain_notes_of(&p, cid).is_empty(), "{:?}", sidechain_notes_of(&p, cid));
    // A cycle through the live copy is still one.
    let (p, s, cid) = duck_fixture(|fx, a1, a2| {
        fx.add_fx(a1, AUTODUCK_ID);
        fx.key(a1, 0, a2);
        let mut copy = fx.comp.layers[a1].clone();
        copy.id = effectcraft_project::LayerId(fx.p.next_id);
        fx.p.next_id += 1;
        fx.comp.layers.insert(a1, copy);
    });
    assert!((db(track_rms(&p, &s, cid, 1, 3.0)) - db(0.2)).abs() < 0.1, "A2 passes through");
    assert!(sidechain_notes_of(&p, cid).iter().all(|n| n.note == NOTE_CYCLE) && !sidechain_notes_of(&p, cid).is_empty());
}

/// Export (the chunk cache) and per-block playback duck the same.
#[test]
fn bus_ducking_through_the_chunk_cache_matches_the_per_block_mix() {
    let (p, s, cid) = duck_fixture(|_, _, _| {});
    let chunks = crate::audio::AudioChunks::new(64 << 20, crate::audio::ChunkSize::Seconds(1.0));
    for at in [1.9, 3.0, 4.1] {
        let t = secs(at);
        let cached = crate::audio::mix_comp_cached(&p, &s, None, cid, t, 8192, SR, &chunks);
        let plain = mix_comp(&p, &s, None, cid, t, 8192, SR);
        assert!(max_diff(&cached, &plain) <= 1e-4, "at {at} s: {}", max_diff(&cached, &plain));
    }
}
