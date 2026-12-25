//! The audio chunk cache: the same bytes for any block size and start point, close
//! to the per-block mix, animated upstream parameters kept per block, edits re-rendered, the byte
//! bound, taps, nesting; and (ignored) the chunk-length measurement. A child of
//! `audio_chunks.rs` (so of `audio.rs`). a kept cache read again, a peeking mix,
//! parallel builds, a failed read and a clear during a build, export chunks (they use the
//! private helpers here, so they stay in this module rather than a `tests/it` binary).

use std::collections::HashMap;
use std::sync::Arc;

use effectcraft_effects::audio_rack;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::edit_sequence::{ClipMeta, EditLayout, Track};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use super::super::{Taps, mix_comp};
use super::{AudioChunks, ChunkSize, DEFAULT_BUDGET, export_chunk, mix_comp_cached, mix_comp_peek, mix_comp_tapped_cached, set_serial_builds, set_warm_ups};
use crate::{FootageSource, Image};

const SR: u32 = 48_000;
const SECONDS: f64 = 10.0;

/// Speech-like sources: deterministic noise and a tone in syllable-length bursts, a different
/// rhythm per item (so dynamics keep moving).
#[derive(Default)]
struct Voices(HashMap<ItemId, u64>);

fn voice(seed: u64, j: i64) -> f32 {
    let syll = 4800 + (seed as i64 % 3) * 1200;
    let on = (j / syll + seed as i64) % 5 < 3;
    let mut x = (j as u64 ^ seed.wrapping_mul(0x9E37_79B9)).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    let noise = ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
    let tone = (std::f64::consts::TAU * (180.0 + 40.0 * seed as f64) * j as f64 / f64::from(SR)).sin() as f32;
    if on { 0.3 * tone + 0.2 * noise } else { 0.01 * noise }
}

impl FootageSource for Voices {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        // A replaced file (another path) sounds different; an offline one is silent.
        if f.missing {
            return None;
        }
        let seed = *self.0.get(&item)? + if f.path.contains("replaced") { 10 } else { 0 };
        let j0 = start.to_units_floor(i64::from(rate));
        let len = (SECONDS * f64::from(rate)) as i64;
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = if (0..len).contains(&j) { voice(seed, j) } else { 0.0 };
                    [v, v * 0.9]
                })
                .collect(),
        )
    }
}

fn secs(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

struct Fx {
    p: Project,
    src: Voices,
    comp: Comp,
}

impl Fx {
    fn new(tracks: usize) -> Fx {
        let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS));
        if tracks > 0 {
            comp.edit = Some(EditLayout { audio_tracks: (0..tracks).map(|k| Track::new(&format!("A{}", k + 1))).collect(), ..EditLayout::default() });
        }
        Fx { p: Project::default(), src: Voices::default(), comp }
    }

    fn effects(&mut self, i: usize, fx: &[&str]) {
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
            self.comp.layers[i].props.sub_mut("effects").expect("effects").children.push(g.into());
        }
    }

    /// A voice clip over the whole comp on audio track `lane` with `fx` on it.
    fn clip(&mut self, seed: u64, lane: Option<u16>, fx: &[&str]) -> usize {
        let footage = Footage {
            path: format!("v{seed}.wav"),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(25, 1),
            duration: secs(SECONDS),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        };
        let item = self.p.add_item("v.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage));
        self.src.0.insert(item, seed);
        let mut l = build::layer(&mut self.p, &self.comp, "clip", LayerSource::Footage { item }, (64, 64), None);
        l.out_point = secs(SECONDS);
        l.clip = lane.map(|a| ClipMeta { audio: Some(a), ..ClipMeta::default() });
        self.comp.layers.push(l);
        let i = self.comp.layers.len() - 1;
        self.effects(i, fx);
        i
    }

    fn bus(&mut self, key: AudioBus, fx: &[&str]) -> usize {
        let mut l = build::layer(&mut self.p, &self.comp, &key.layer_name(), LayerSource::Null, (64, 64), None);
        l.audio_bus = Some(key);
        let mut ids = Ids(&mut self.p.next_id);
        l.props.children.push(build::audio(&mut ids).into());
        self.comp.layers.push(l);
        let i = self.comp.layers.len() - 1;
        self.effects(i, fx);
        i
    }

    fn param(&mut self, i: usize, nth: usize, k: &str, v: Value) {
        let fx = self.comp.layers[i].props.sub_mut("effects").expect("effects");
        let g = fx.children.get_mut(nth).and_then(|c| c.as_group_mut()).expect("group");
        g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).value = v;
    }

    fn done(self) -> (Project, Voices, ItemId) {
        let mut p = self.p;
        let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(self.comp.into()));
        (p, self.src, cid)
    }
}

const DYN: &[&str] = &["ec.audio.compressor", "ec.audio.parametriceq", "ec.audio.gate"];

/// Three voices with Compressor (300 ms release) + Parametric EQ + Gate, two on a track bus with
/// a Compressor and a Limiter (rack), one on a plain track, and a master bus with a Limiter.
fn scene() -> (Project, Voices, ItemId) {
    let mut fx = Fx::new(2);
    for (seed, lane) in [(1, 0), (2, 0), (3, 1)] {
        let c = fx.clip(seed, Some(lane), DYN);
        fx.param(c, 0, "release", Value::Scalar(300.0));
        fx.param(c, 0, "autoRelease", Value::Bool(false));
        fx.param(c, 0, "threshold", Value::Scalar(-24.0));
        fx.param(c, 2, "threshold", Value::Scalar(-30.0));
    }
    fx.bus(AudioBus::Track(0), &["ec.audio.compressor", "ec.audio.limiter"]);
    fx.bus(AudioBus::Master, &["ec.audio.limiter"]);
    fx.done()
}

/// Three plain layers (no buses) with the `audio-dyn` workload's chains.
fn layers_scene() -> (Project, Voices, ItemId) {
    let mut fx = Fx::new(0);
    fx.clip(1, None, &["ec.audio.compressor", "ec.audio.parametriceq", "ec.audio.gate"]);
    fx.clip(2, None, &["ec.audio.multiband", "ec.audio.parametriceq", "ec.audio.expander"]);
    fx.clip(3, None, &["ec.audio.compressor", "ec.audio.parametriceq", "ec.audio.limiter"]);
    fx.done()
}

/// `frames` frames from comp sample `from` in blocks of `block`, through `chunks` (or per block).
fn render(p: &Project, s: &dyn FootageSource, cid: ItemId, from: i64, frames: usize, block: usize, chunks: Option<&AudioChunks>) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    let mut i = 0;
    while i < frames {
        let k = block.min(frames - i);
        let t = Tick::from_units(from + i as i64, i64::from(SR));
        out.extend(match chunks {
            Some(c) => mix_comp_cached(p, s, None, cid, t, k, SR, c),
            None => mix_comp(p, s, None, cid, t, k, SR),
        });
        i += k;
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn peak(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

#[test]
fn any_block_size_and_start_point_mixes_the_same_bytes() {
    let (p, s, cid) = scene();
    let n = (SECONDS * f64::from(SR)) as usize;
    let device = render(&p, &s, cid, 0, n, 1024, Some(&AudioChunks::default()));
    assert!(peak(&device) > 0.05, "the scene is audible: {}", peak(&device));
    for block in [480usize, 1920] {
        let other = render(&p, &s, cid, 0, n, block, Some(&AudioChunks::default()));
        assert!(bits(&other) == bits(&device), "{block}-frame blocks differ by {}", max_diff(&other, &device));
    }
    // A seek (a fresh cache from 3.3 s) and a loop wrap (the same cache reading 2 s again).
    let from = (3.3 * f64::from(SR)) as usize;
    let seek = render(&p, &s, cid, from as i64, 2 * SR as usize, 1024, Some(&AudioChunks::default()));
    assert!(bits(&seek) == bits(&device[from * 2..(from + 2 * SR as usize) * 2]), "a seek differs");
    let cache = AudioChunks::default();
    let _ = render(&p, &s, cid, 5 * i64::from(SR), SR as usize, 1024, Some(&cache));
    let again = render(&p, &s, cid, 2 * i64::from(SR), SR as usize, 1000, Some(&cache));
    assert!(bits(&again) == bits(&device[2 * SR as usize * 2..3 * SR as usize * 2]), "a loop wrap differs");
}

#[test]
fn the_cached_mix_matches_the_per_block_mix_within_the_settle_tolerance() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let n = 4 * SR as usize;
        let from = i64::from(SR);
        let cache = AudioChunks::default();
        let cached = render(&p, &s, cid, from, n, 1024, Some(&cache));
        let st = cache.stats();
        assert!(st.hits > 0 && st.misses > 0 && st.per_block == 0, "{name}: the chunks are used: {st:?}");
        let per_block = render(&p, &s, cid, from, n, 1024, None);
        let d = max_diff(&cached, &per_block);
        let db = 20.0 * f64::from(d.max(1e-12)).log10();
        eprintln!("{name}: max |cached - per block| = {d:e} ({db:.1} dBFS), peak {}", peak(&per_block));
        assert!(d < 1e-3, "{name}: {d} ({db:.1} dBFS)");
    }
}

#[test]
fn an_animated_upstream_parameter_keeps_the_per_block_path() {
    let mut fx = Fx::new(0);
    let c = fx.clip(1, None, DYN);
    let pr = fx.comp.layers[c]
        .props
        .sub_mut("effects")
        .and_then(|g| g.children.get_mut(0))
        .and_then(|g| g.as_group_mut())
        .and_then(|g| g.prop_mut("threshold"))
        .expect("threshold");
    pr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(-40.0)), Keyframe::new(secs(4.0), Value::Scalar(-6.0))];
    let (p, s, cid) = fx.done();
    let cache = AudioChunks::default();
    let cached = render(&p, &s, cid, 0, SR as usize, 1024, Some(&cache));
    let st = cache.stats();
    assert!(st.per_block > 0 && st.hits + st.misses == 0, "{st:?}");
    assert!(bits(&cached) == bits(&render(&p, &s, cid, 0, SR as usize, 1024, None)), "the per-block path is today's");
}

/// An expression anywhere in a layer's sound (here its Audio Levels) can read anything the key
/// doesn't cover: the layer stays per block.
#[test]
fn an_audio_expression_keeps_the_per_block_path() {
    let mut fx = Fx::new(0);
    let c = fx.clip(1, None, DYN);
    if let Some(pr) = fx.comp.layers[c].props.prop_mut("audio/levels") {
        pr.expr = Some(effectcraft_project::Expression { text: "[0, 0]".into(), enabled: true });
    }
    let (p, s, cid) = fx.done();
    let cache = AudioChunks::default();
    let _ = render(&p, &s, cid, 0, 4096, 1024, Some(&cache));
    let st = cache.stats();
    assert!(st.per_block > 0 && st.hits + st.misses == 0, "{st:?}");
}

#[test]
fn an_edit_mid_stream_misses_and_renders_again() {
    let (p, s, cid) = layers_scene();
    let cache = AudioChunks::default();
    let _ = render(&p, &s, cid, 0, 2 * SR as usize, 1024, Some(&cache));
    let before = cache.stats();
    // Edit layer 0's compressor (a new comp snapshot, as an edit makes).
    let mut edited = p.clone();
    if let Some(c) = edited.comp_mut(cid)
        && let Some(g) = c.layers[0].props.sub_mut("effects").and_then(|g| g.children.get_mut(0)).and_then(|g| g.as_group_mut())
        && let Some(pr) = g.prop_mut("ratio")
    {
        pr.value = Value::Scalar(20.0);
    }
    let from = 2 * i64::from(SR) - 512;
    let after = render(&edited, &s, cid, from, SR as usize, 1024, Some(&cache));
    let fresh = render(&edited, &s, cid, from, SR as usize, 1024, Some(&AudioChunks::default()));
    let stale = render(&p, &s, cid, from, SR as usize, 1024, Some(&AudioChunks::default()));
    assert!(bits(&after) == bits(&fresh), "the edit is heard: {}", max_diff(&after, &fresh));
    assert!(max_diff(&after, &stale) > 1e-3, "the edit changes the sound");
    let st = cache.stats();
    // The edited layer's chunks around 2 s miss; the other two layers' chunks there hit.
    assert!(st.misses > before.misses && st.hits > before.hits, "{before:?} → {st:?}");
}

/// An edit on a bus (the track bus's compressor) or on a clip feeding it is heard in the next
/// block: the bus chunks are keyed by the comp's sound.
#[test]
fn a_bus_edit_mid_stream_is_heard() {
    let (p, s, cid) = scene();
    let from = 2 * i64::from(SR);
    for (layer, nth, k, v) in [(3usize, 0usize, "ratio", 20.0), (0, 0, "threshold", -6.0)] {
        let cache = AudioChunks::default();
        let _ = render(&p, &s, cid, from - SR as i64, SR as usize, 1024, Some(&cache));
        let mut edited = p.clone();
        if let Some(c) = edited.comp_mut(cid)
            && let Some(g) = c.layers[layer].props.sub_mut("effects").and_then(|g| g.children.get_mut(nth)).and_then(|g| g.as_group_mut())
            && let Some(pr) = g.prop_mut(k)
        {
            pr.value = Value::Scalar(v);
        }
        let after = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&cache));
        let fresh = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&AudioChunks::default()));
        let stale = render(&p, &s, cid, from, SR as usize / 2, 1024, Some(&AudioChunks::default()));
        assert!(bits(&after) == bits(&fresh), "layer {layer}: the edit is heard: {}", max_diff(&after, &fresh));
        assert!(max_diff(&after, &stale) > 1e-4, "layer {layer}: the edit changes the sound");
    }
}

#[test]
fn the_cache_stays_inside_its_byte_bound() {
    let (p, s, cid) = layers_scene();
    let budget = 8 * SR as usize * 2 * 4 / 4; // about 2 s of chunks
    let small = AudioChunks::new(budget, ChunkSize::Seconds(0.5));
    let n = 6 * SR as usize;
    let a = render(&p, &s, cid, 0, n, 1024, Some(&small));
    let st = small.stats();
    assert!(st.bytes <= budget && st.entries > 0, "{st:?}");
    let b = render(&p, &s, cid, 0, n, 1024, Some(&AudioChunks::new(DEFAULT_BUDGET, ChunkSize::Seconds(0.5))));
    assert!(bits(&a) == bits(&b), "eviction doesn't change the samples");
}

#[test]
fn taps_keep_the_cached_samples() {
    let (p, s, cid) = scene();
    let (a, b) = (AudioChunks::default(), AudioChunks::default());
    let t = secs(3.0);
    let plain = mix_comp_cached(&p, &s, None, cid, t, 4096, SR, &a);
    let mut taps = Taps::default();
    let tapped = mix_comp_tapped_cached(&p, &s, None, cid, t, 4096, SR, &mut taps, &b);
    assert!(bits(&plain) == bits(&tapped));
    assert_eq!(taps.tracks.len(), 2);
    assert!(taps.tracks.iter().all(|t| t.peak[0] > 0.0) && taps.master.peak[0] > 0.0, "{taps:?}");
}

#[test]
fn a_precomp_with_effects_inside_is_the_same_in_any_blocks() {
    let (inner, s, inner_id) = {
        let mut fx = Fx::new(0);
        fx.clip(1, None, DYN);
        fx.done()
    };
    let mut p = inner;
    let base = Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS));
    let mut l = build::layer(&mut p, &base, "pre", LayerSource::Comp { item: inner_id }, (64, 64), None);
    l.out_point = secs(SECONDS);
    let mut outer = base;
    outer.layers = vec![l].into();
    let mut fx = Fx { p, src: s, comp: outer };
    fx.effects(0, &["ec.audio.gate", "ec.audio.compressor"]);
    let (p, s, cid) = fx.done();
    let n = 3 * SR as usize;
    let a = render(&p, &s, cid, 0, n, 1024, Some(&AudioChunks::default()));
    let b = render(&p, &s, cid, 0, n, 777, Some(&AudioChunks::default()));
    assert!(peak(&a) > 0.01);
    assert!(bits(&a) == bits(&b), "{}", max_diff(&a, &b));
}

/// Keyframes `threshold` of effect `nth` of layer `i` from -40 dB at 0 s to -6 dB at 4 s.
fn animate_threshold(fx: &mut Fx, i: usize, nth: usize) {
    let pr = fx.comp.layers[i]
        .props
        .sub_mut("effects")
        .and_then(|g| g.children.get_mut(nth))
        .and_then(|g| g.as_group_mut())
        .and_then(|g| g.prop_mut("threshold"))
        .expect("threshold");
    pr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(-40.0)), Keyframe::new(secs(4.0), Value::Scalar(-6.0))];
}

/// A 50 ms release on Compressor `nth` of layer `i` (a short pre-roll, so the sound before the
/// block is read from inside the keyframed span).
fn short_release(fx: &mut Fx, i: usize, nth: usize) {
    fx.param(i, nth, "autoRelease", Value::Bool(false));
    fx.param(i, nth, "release", Value::Scalar(50.0));
}

/// A clip whose upstream effect is keyframed takes one parameter value per call.
/// Inside a bus chunk that call spans the whole chunk (and its pre-roll), so the sweep would step
/// once a chunk instead of once a block: a bus whose sum holds such a clip mixes per block.
#[test]
fn a_bus_over_a_clip_with_animated_upstream_parameters_mixes_per_block() {
    let mut fx = Fx::new(1);
    let a = fx.clip(1, Some(0), DYN);
    animate_threshold(&mut fx, a, 0);
    let b = fx.clip(2, None, DYN);
    fx.param(b, 0, "release", Value::Scalar(300.0));
    for key in [AudioBus::Track(0), AudioBus::Master] {
        let bus = fx.bus(key, &["ec.audio.compressor"]);
        short_release(&mut fx, bus, 0);
    }
    let (p, s, cid) = fx.done();
    let (from, n) = (3 * i64::from(SR) / 2, 2 * SR as usize);
    let cache = AudioChunks::default();
    let cached = render(&p, &s, cid, from, n, 1024, Some(&cache));
    let per_block = render(&p, &s, cid, from, n, 1024, None);
    let st = cache.stats();
    assert!(st.per_block > 0, "{st:?}");
    assert!(max_diff(&cached, &per_block) < 1e-4, "the sweep follows the blocks: {}", max_diff(&cached, &per_block));
}

/// The same inside a precomp: an outer layer's chunk mixes its precomp over the
/// whole chunk, so a keyframed upstream effect in the precomp keeps the outer layer per block.
#[test]
fn a_precomp_with_animated_upstream_parameters_inside_keeps_the_per_block_path() {
    let (inner, s, inner_id) = {
        let mut fx = Fx::new(0);
        let c = fx.clip(1, None, DYN);
        animate_threshold(&mut fx, c, 0);
        fx.done()
    };
    let mut p = inner;
    let base = Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS));
    let mut l = build::layer(&mut p, &base, "pre", LayerSource::Comp { item: inner_id }, (64, 64), None);
    l.out_point = secs(SECONDS);
    let mut outer = base;
    outer.layers = vec![l].into();
    let mut fx = Fx { p, src: s, comp: outer };
    fx.effects(0, &["ec.audio.compressor"]);
    short_release(&mut fx, 0, 0);
    let (p, s, cid) = fx.done();
    let (from, n) = (3 * i64::from(SR) / 2, 2 * SR as usize);
    let cache = AudioChunks::default();
    let cached = render(&p, &s, cid, from, n, 1024, Some(&cache));
    let per_block = render(&p, &s, cid, from, n, 1024, None);
    assert!(cache.stats().per_block > 0, "{:?}", cache.stats());
    assert!(max_diff(&cached, &per_block) < 1e-4, "the sweep follows the blocks: {}", max_diff(&cached, &per_block));
}

type Edit = Box<dyn Fn(&mut Project, ItemId)>;

/// The layers of comp `cid` of `p`, for an edit.
fn layers_of(p: &mut Project, cid: ItemId) -> &mut effectcraft_project::Layers {
    &mut p.comp_mut(cid).expect("comp").layers
}

/// Edit-then-hear for each input of a bus comp's sound, through one cache that
/// lived through the edit (as one kept across playbacks would): the edited mix equals a fresh
/// cache's and differs from the old sound.
#[test]
fn every_input_of_a_bus_comp_is_heard_after_an_edit() {
    let (p, s, cid) = scene();
    let footage_of = |p: &Project, cid: ItemId, i: usize| match p.comp(cid).map(|c| &c.layers[i].source) {
        Some(LayerSource::Footage { item }) => *item,
        _ => panic!("footage layer"),
    };
    let edits: Vec<(&str, Edit)> = vec![
        ("track volume", Box::new(|p, cid| p.comp_mut(cid).and_then(|c| c.edit.as_mut()).expect("edit").audio_tracks[0].gain_db = -12.0)),
        ("track pan", Box::new(|p, cid| p.comp_mut(cid).and_then(|c| c.edit.as_mut()).expect("edit").audio_tracks[1].pan = 80.0)),
        ("clip solo", Box::new(|p, cid| layers_of(p, cid)[2].switches.solo = true)),
        ("clip audio off", Box::new(|p, cid| layers_of(p, cid)[1].switches.audio = false)),
        ("clip effects off", Box::new(|p, cid| layers_of(p, cid)[0].switches.effects = false)),
        ("clip start", Box::new(|p, cid| layers_of(p, cid)[0].start_time = secs(0.37))),
        ("clip in point", Box::new(|p, cid| layers_of(p, cid)[2].in_point = secs(3.2))),
        ("clip stretch", Box::new(|p, cid| layers_of(p, cid)[1].stretch = 125.0)),
        (
            "clip effect disabled",
            Box::new(|p, cid| {
                if let Some(g) = layers_of(p, cid)[0].props.sub_mut("effects").and_then(|g| g.children.get_mut(0)).and_then(|g| g.as_group_mut()) {
                    g.enabled = false;
                }
            }),
        ),
        ("track bus effects off", Box::new(|p, cid| layers_of(p, cid)[3].switches.effects = false)),
        (
            "master bus level",
            Box::new(|p, cid| {
                if let Some(pr) = layers_of(p, cid)[4].props.prop_mut("audio/levels") {
                    pr.value = Value::Vec2([-9.0, -3.0]);
                }
            }),
        ),
        (
            "replace footage",
            Box::new(move |p, cid| {
                let item = footage_of(p, cid, 2);
                if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
                    f.path = "replaced.wav".into();
                }
            }),
        ),
        (
            "footage goes offline",
            Box::new(move |p, cid| {
                let item = footage_of(p, cid, 0);
                if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
                    f.missing = true;
                }
            }),
        ),
    ];
    let from = 3 * i64::from(SR);
    for (name, edit) in edits {
        let cache = AudioChunks::default();
        let _ = render(&p, &s, cid, from - SR as i64, 2 * SR as usize, 1024, Some(&cache));
        let mut edited = p.clone();
        edit(&mut edited, cid);
        let after = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&cache));
        let fresh = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&AudioChunks::default()));
        let old = render(&p, &s, cid, from, SR as usize / 2, 1024, Some(&cache));
        assert!(bits(&after) == bits(&fresh), "{name}: the edit is heard: {}", max_diff(&after, &fresh));
        assert!(max_diff(&after, &old) > 1e-4, "{name}: the edit changes the sound");
    }
}

/// An edit inside a precomp (two levels deep) is heard through the outer layer's
/// chunks.
#[test]
fn an_edit_inside_a_nested_precomp_is_heard() {
    let (inner, s, inner_id) = {
        let mut fx = Fx::new(0);
        let c = fx.clip(1, None, DYN);
        fx.param(c, 0, "release", Value::Scalar(300.0));
        fx.done()
    };
    let mut p = inner;
    let wrap = |p: &mut Project, item: ItemId, name: &str| {
        let base = Comp::new(64, 64, FrameRate::new(25, 1), secs(SECONDS));
        let mut l = build::layer(p, &base, name, LayerSource::Comp { item }, (64, 64), None);
        l.out_point = secs(SECONDS);
        let mut c = base;
        c.layers = vec![l].into();
        c
    };
    let mid = wrap(&mut p, inner_id, "inner");
    let mid_id = p.add_item("mid", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(mid.into()));
    let outer = wrap(&mut p, mid_id, "mid");
    let mut fx = Fx { p, src: s, comp: outer };
    fx.effects(0, &["ec.audio.compressor", "ec.audio.gate"]);
    let (p, s, cid) = fx.done();
    let from = 3 * i64::from(SR);
    let cache = AudioChunks::default();
    let _ = render(&p, &s, cid, from - SR as i64, SR as usize, 1024, Some(&cache));
    assert!(cache.stats().hits > 0, "{:?}", cache.stats());
    let mut edited = p.clone();
    if let Some(g) = layers_of(&mut edited, inner_id)[0].props.sub_mut("effects").and_then(|g| g.children.get_mut(1)).and_then(|g| g.as_group_mut())
        && let Some(pr) = g.prop_mut("band1BoostCut")
    {
        pr.value = Value::Scalar(12.0);
    }
    if let Some(g) = layers_of(&mut edited, inner_id)[0].props.sub_mut("effects").and_then(|g| g.children.get_mut(1)).and_then(|g| g.as_group_mut())
        && let Some(pr) = g.prop_mut("band1Enable")
    {
        pr.value = Value::Bool(true);
    }
    let after = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&cache));
    let fresh = render(&edited, &s, cid, from, SR as usize / 2, 1024, Some(&AudioChunks::default()));
    let old = render(&p, &s, cid, from, SR as usize / 2, 1024, Some(&AudioChunks::default()));
    assert!(bits(&after) == bits(&fresh), "the edit is heard: {}", max_diff(&after, &fresh));
    assert!(max_diff(&after, &old) > 1e-4, "the edit changes the sound");
}

/// Effects whose sound follows the clock without keyframes (LFOs: Flange & Chorus,
/// Modulator, Phaser, Wah; the Distortion's noise) read the layer time they are given, so a
/// chunk gives the same samples in any blocks and stays within rounding of the per-block mix.
#[test]
fn clock_driven_effects_are_the_same_in_any_blocks_and_close_to_per_block() {
    let mut fx = Fx::new(0);
    fx.clip(1, None, &["ec.audio.flangechorus", "ec.audio.compressor"]);
    fx.clip(2, None, &["ec.audio.modulator", "ec.audio.phaser", "ec.audio.gate"]);
    fx.clip(3, None, &["ec.audio.distortion", "ec.audio.wah", "ec.audio.reverb"]);
    let (p, s, cid) = fx.done();
    let (from, n) = (i64::from(SR), 2 * SR as usize);
    let cache = AudioChunks::default();
    let a = render(&p, &s, cid, from, n, 1024, Some(&cache));
    assert!(cache.stats().hits > 0 && cache.stats().per_block == 0, "{:?}", cache.stats());
    let b = render(&p, &s, cid, from, n, 777, Some(&AudioChunks::default()));
    assert!(bits(&a) == bits(&b), "{}", max_diff(&a, &b));
    let d = max_diff(&a, &render(&p, &s, cid, from, n, 1024, None));
    assert!(d < 1e-3, "cached vs per block: {d}");
}

/// The chunk-length table (K vs mix speed vs memory): `cargo test -p effectcraft-render --profile
/// gate measure_chunk_lengths -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn measure_chunk_lengths() {
    let n = 10 * SR as usize;
    for (name, (p, s, cid)) in [("audio-dyn layers", layers_scene()), ("layers + buses", scene())] {
        let t = std::time::Instant::now();
        let first = std::time::Instant::now();
        let _ = render(&p, &s, cid, 0, 1024, 1024, None);
        let first = first.elapsed().as_secs_f64();
        let _ = render(&p, &s, cid, 1024, 2 * SR as usize, 1024, None);
        let rtf = t.elapsed().as_secs_f64() / (2.0 + 1024.0 / f64::from(SR));
        eprintln!("{name}: per block: first block {:.0} ms, rtf {rtf:.3}", first * 1e3);
        for size in [ChunkSize::Seconds(0.25), ChunkSize::Seconds(0.5), ChunkSize::Seconds(1.0), ChunkSize::Seconds(2.0), ChunkSize::Auto] {
            let cache = AudioChunks::new(DEFAULT_BUDGET, size);
            let t = std::time::Instant::now();
            let _ = render(&p, &s, cid, 0, 1024, 1024, Some(&cache));
            let first = t.elapsed().as_secs_f64();
            let mut worst = 0.0f64;
            let mut i = 1024;
            while i < n {
                let b = std::time::Instant::now();
                let _ = render(&p, &s, cid, i as i64, 1024, 1024, Some(&cache));
                worst = worst.max(b.elapsed().as_secs_f64());
                i += 1024;
            }
            let rtf = t.elapsed().as_secs_f64() / (n as f64 / f64::from(SR));
            let st = cache.stats();
            eprintln!(
                "{name}: {size:?}: first block {:.0} ms, worst block {:.0} ms, rtf {rtf:.3}, {} chunks, {:.1} MiB",
                first * 1e3,
                worst * 1e3,
                st.entries,
                st.bytes as f64 / f64::from(1 << 20)
            );
        }
    }
}

/// A kept cache (the app's, across playbacks): a second pass over the same span reads every chunk
/// it needs and builds none, with the same bytes.
#[test]
fn a_second_pass_over_the_same_span_reads_the_kept_chunks() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let cache = AudioChunks::default();
        let from = 3 * i64::from(SR) / 2;
        let first = render(&p, &s, cid, from, SR as usize, 1024, Some(&cache));
        let before = cache.stats();
        let second = render(&p, &s, cid, from, SR as usize, 1024, Some(&cache));
        let after = cache.stats();
        assert_eq!(after.misses, before.misses, "{name}: the second pass built nothing: {before:?} → {after:?}");
        assert!(after.hits > before.hits, "{name}: {before:?} → {after:?}");
        assert!(bits(&first) == bits(&second), "{name}");
    }
}

/// A peeking mix (an audio scrub) builds no chunk: with none there it is the per-block mix, bit
/// for bit; over a span a cached pass made, it is that pass's bytes.
#[test]
fn a_peeking_mix_reads_held_chunks_and_builds_none() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let cache = AudioChunks::default();
        let t = secs(2.0);
        let n = 1600;
        let cold = mix_comp_peek(&p, &s, None, cid, t, n, SR, &cache);
        assert_eq!((cache.stats().entries, cache.stats().bytes), (0, 0), "{name}: nothing built");
        assert!(bits(&cold) == bits(&mix_comp(&p, &s, None, cid, t, n, SR)), "{name}: without chunks it is the per-block mix");
        let played = render(&p, &s, cid, i64::from(SR), 2 * SR as usize, 1024, Some(&cache));
        let held = cache.stats();
        let warm = mix_comp_peek(&p, &s, None, cid, t, n, SR, &cache);
        let after = cache.stats();
        assert_eq!((after.entries, after.bytes, after.misses), (held.entries, held.bytes, held.misses), "{name}: every chunk was there");
        let at = SR as usize * 2;
        assert!(bits(&warm) == bits(&played[at..at + n * 2]), "{name}: the snippet is the playback's sound");
    }
}

/// Parallel builds (the default) and serial builds give the same bytes and the same chunks, for
/// plain layers, buses and a seek into the middle.
#[test]
fn parallel_builds_give_the_serial_bytes() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        for from in [0, 37 * i64::from(SR) / 10] {
            let (a, b) = (AudioChunks::default(), AudioChunks::default());
            set_serial_builds(true);
            let serial = render(&p, &s, cid, from, 2 * SR as usize, 1024, Some(&a));
            set_serial_builds(false);
            let parallel = render(&p, &s, cid, from, 2 * SR as usize, 1024, Some(&b));
            assert!(bits(&serial) == bits(&parallel), "{name} from {from}: {}", max_diff(&serial, &parallel));
            assert_eq!(a.stats().entries, b.stats().entries, "{name} from {from}");
        }
    }
}

/// [`Voices`] whose first audio read fails (a decode failure, a file locked for a moment).
struct FailsOnce(Voices, std::sync::atomic::AtomicBool);

impl FootageSource for FailsOnce {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if !self.1.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return None;
        }
        self.0.audio(item, f, start, frames, rate)
    }
}

/// A chunk built while a source read failed isn't kept: the next read of it reads the file again
/// and keeps the real samples (in earlier versions the silence was kept and served again every loop).
/// Here the failed build is the parallel warm-up's, so the block itself already reads the file
/// again.
#[test]
fn a_failed_read_is_not_cached() {
    let (p, s, cid) = layers_scene();
    let fresh = render(&p, &s, cid, 0, SR as usize, 1024, Some(&AudioChunks::default()));
    let failing = FailsOnce(s, std::sync::atomic::AtomicBool::new(false));
    let cache = AudioChunks::default();
    set_serial_builds(true);
    let first = render(&p, &failing, cid, 0, SR as usize, 1024, Some(&cache));
    set_serial_builds(false);
    assert!(failing.1.load(std::sync::atomic::Ordering::SeqCst), "a read failed");
    assert!(bits(&first) == bits(&fresh), "the failed chunk was built again: {}", max_diff(&first, &fresh));
    let before = cache.stats();
    let again = render(&p, &failing, cid, 0, SR as usize, 1024, Some(&cache));
    assert!(bits(&again) == bits(&fresh), "the next pass has the real samples: {}", max_diff(&again, &fresh));
    let after = cache.stats();
    assert_eq!(after.misses, before.misses, "the chunk was read again within the first pass and kept: {before:?} → {after:?}");
}

/// [`Voices`] that clears `cache` during its first read (Purge, or a reloaded file, while a chunk
/// is being built).
struct ClearsOnce(Voices, AudioChunks, std::sync::atomic::AtomicBool);

impl FootageSource for ClearsOnce {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if !self.2.swap(true, std::sync::atomic::Ordering::SeqCst) {
            self.1.clear();
        }
        self.0.audio(item, f, start, frames, rate)
    }
}

/// A chunk whose build started before a clear isn't inserted after it (it may hold the replaced
/// file's sound); the chunks built after the clear are.
#[test]
fn a_chunk_built_across_a_clear_is_not_kept() {
    let (p, s, cid) = layers_scene();
    let cache = AudioChunks::default();
    let src = ClearsOnce(s, cache.clone(), std::sync::atomic::AtomicBool::new(false));
    set_serial_builds(true);
    let _ = render(&p, &src, cid, 0, 1024, 1024, Some(&cache));
    set_serial_builds(false);
    // Three layers, one chunk each under the first block: the first build (the warm-up's) saw the
    // clear, so the block built that chunk again (a fourth miss; 3 when it was kept).
    let st = cache.stats();
    assert_eq!((st.entries, st.misses), (3, 4), "{st:?}");
}

/// Exports cut chunks of half the pre-roll, at least 4 s (no 1 s cap), and stay within the settle
/// tolerance of the per-block mix (they no longer share the preview's grid).
#[test]
fn export_chunks_are_long_and_close_to_the_per_block_mix() {
    let r = i64::from(SR);
    assert_eq!(export_chunk(0, SR), 4 * r);
    assert_eq!(export_chunk(3 * r, SR), 4 * r, "a 300 ms release: 4 s");
    assert_eq!(export_chunk(164 * r / 10, SR), 82 * r / 10, "an 8.2 s pre-roll × 2: half of it");
    assert_eq!(export_chunk(1000 * r, SR), 60 * r, "at most a minute");
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let n = 6 * SR as usize;
        let cache = AudioChunks::new(DEFAULT_BUDGET, ChunkSize::Export);
        let export = render(&p, &s, cid, 0, n, 4800, Some(&cache));
        let per_block = render(&p, &s, cid, 0, n, 4800, None);
        let d = max_diff(&export, &per_block);
        eprintln!("{name}: export chunks: max |export - per block| = {d:e}; {:?}", cache.stats());
        assert!(d < 1e-3, "{name}: {d}");
        let preview = AudioChunks::default();
        let _ = render(&p, &s, cid, 0, n, 4800, Some(&preview));
        assert!(cache.stats().misses * 3 <= preview.stats().misses, "{name}: a few long chunks: {:?} vs {:?}", cache.stats(), preview.stats());
    }
}

/// The first block of a bus comp (the master chunk → its pre-roll's track chunks → their clips'
/// chunks) and of plain layers, built serially and in parallel, alternating; and `comp_fp`'s cost
/// on a sequence of 2000 clips. `cargo test -p effectcraft-render --profile
/// gate --lib measure_parallel_first_block -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn measure_parallel_first_block() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let mut times = [vec![], vec![]];
        for round in 0..10 {
            let serial = round % 2 == 0;
            set_serial_builds(serial);
            let t = std::time::Instant::now();
            let _ = render(&p, &s, cid, 0, 1024, 1024, Some(&AudioChunks::default()));
            times[usize::from(!serial)].push(t.elapsed().as_secs_f64() * 1e3);
        }
        set_serial_builds(false);
        for v in &mut times {
            v.sort_by(f64::total_cmp);
        }
        eprintln!("{name}: first block, median of 5: serial {:.0} ms, parallel {:.0} ms", times[0][2], times[1][2]);
    }
    let mut fx = Fx::new(1);
    for k in 0..2000 {
        fx.clip(k % 7 + 1, Some(0), &[]);
    }
    fx.bus(AudioBus::Master, &["ec.audio.limiter"]);
    let (p, _, cid) = fx.done();
    let cache = AudioChunks::default();
    let _ = super::comp_fp(&cache, &p, cid, 0);
    let t = std::time::Instant::now();
    for _ in 0..20 {
        let _ = super::comp_fp(&cache, &p, cid, 0);
    }
    eprintln!("comp_fp of 2000 clips: {:.2} ms per bus block", t.elapsed().as_secs_f64() * 1e3 / 20.0);
}

/// The warm-up changes nothing but who builds: the same bytes and the same chunks as the earlier path
/// (chunks built only as the mix reads them), for plain layers, buses and a seek.
#[test]
fn warm_ups_give_the_bytes_and_the_chunks_of_the_mix_alone() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        for from in [0, 37 * i64::from(SR) / 10] {
            let (a, b) = (AudioChunks::default(), AudioChunks::default());
            set_warm_ups(false);
            let alone = render(&p, &s, cid, from, 2 * SR as usize, 1024, Some(&a));
            set_warm_ups(true);
            let warmed = render(&p, &s, cid, from, 2 * SR as usize, 1024, Some(&b));
            assert!(bits(&alone) == bits(&warmed), "{name} from {from}: {}", max_diff(&alone, &warmed));
            assert_eq!((a.stats().entries, a.stats().misses), (b.stats().entries, b.stats().misses), "{name} from {from}");
        }
    }
}

/// A cache too small for one block's chunks: the warm-up's chunks were evicted before the block
/// read them, so it built them again (layers: 6 builds for 3 chunks; buses: every track's).
/// Now it builds what the mix alone builds.
#[test]
fn a_small_cache_builds_no_more_than_the_mix_alone() {
    for (name, (p, s, cid)) in [("layers", layers_scene()), ("buses", scene())] {
        let (a, b) = (AudioChunks::new(1, ChunkSize::Auto), AudioChunks::new(1, ChunkSize::Auto));
        set_warm_ups(false);
        let alone = render(&p, &s, cid, 0, 1024, 1024, Some(&a));
        set_warm_ups(true);
        let warmed = render(&p, &s, cid, 0, 1024, 1024, Some(&b));
        assert!(bits(&alone) == bits(&warmed), "{name}");
        assert_eq!(b.stats().misses, a.stats().misses, "{name}: {:?} vs {:?}", b.stats(), a.stats());
    }
}

/// A source whose every audio read fails (a codec it can't decode).
struct AlwaysFails;

impl FootageSource for AlwaysFails {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
}

/// A file that can't be decoded: its chunks were never kept, so every block built them again
/// (288 builds for a second of 3 layers, against 6). Now a failed chunk serves the rest of its
/// pass: at most two builds each (the warm-up's and the block's), and the next pass reads again.
#[test]
fn a_file_that_cant_be_decoded_is_not_rebuilt_every_block() {
    let (p, s, cid) = layers_scene();
    let good = AudioChunks::default();
    let _ = render(&p, &s, cid, 0, SR as usize, 1024, Some(&good));
    let bad = AudioChunks::default();
    let first = render(&p, &AlwaysFails, cid, 0, SR as usize, 1024, Some(&bad));
    let per_block = render(&p, &AlwaysFails, cid, 0, SR as usize, 1024, None);
    assert!(bits(&first) == bits(&per_block), "{}", max_diff(&first, &per_block));
    let once = bad.stats();
    assert!(once.misses <= 2 * good.stats().misses, "{once:?} vs {:?}", good.stats());
    let _ = render(&p, &AlwaysFails, cid, 0, SR as usize, 1024, Some(&bad));
    assert!(bad.stats().misses > once.misses, "the next pass reads the file again: {once:?} → {:?}", bad.stats());
    assert!(bad.stats().misses <= 2 * once.misses, "{once:?} → {:?}", bad.stats());
}

/// The mix's footage wrapper forwards every method.
#[test]
fn the_watched_source_forwards_every_method() {
    let rec = crate::footage_forward::Recorder::default();
    crate::footage_forward::call_every_method(&super::Watched(&rec));
    assert!(rec.missed().is_empty(), "not forwarded: {:?}", rec.missed());
}

/// A layer's chunks follow its cached effect's impulse response layer (muted, so
/// the comp's sound doesn't hold it): after the room's file is swapped the owner's chunk misses
/// and the reverb's new chunk is requested; with a master bus over it, the bus's chunk too.
/// Before, the chunk kept hitting, the cached step never ran and the old reverb played until
/// something else moved the processed epoch.
#[test]
fn an_impulse_response_layer_edit_misses_the_owners_chunks() {
    use super::super::processed_audio;
    use effectcraft_effects::audio_convreverb as conv;
    for (bus, seed) in [(false, 42), (true, 45)] {
        let mut fx = Fx::new(0);
        let voice = fx.clip(seed, None, &[conv::ID]);
        let room = fx.clip(seed + 1, None, &[]);
        fx.comp.layers[room].switches.audio = false;
        fx.comp.layers[room].out_point = secs(0.25);
        let room_id = fx.comp.layers[room].id;
        fx.param(voice, 0, "ir", Value::Enum(conv::IR_LAYER));
        fx.param(voice, 0, "irLayer", Value::Layer(Some(room_id.0)));
        if bus {
            fx.bus(AudioBus::Master, &["ec.audio.limiter"]);
        }
        let (mut p, mut s, cid) = fx.done();
        let cache = AudioChunks::default();
        let (from, n) = (i64::from(SR), SR as usize / 2);
        render(&p, &s, cid, from, n, 4800, Some(&cache));
        render(&p, &s, cid, from, n, 4800, Some(&cache));
        let before = cache.stats();
        assert!(before.hits > 0 && before.per_block == 0, "bus {bus}: the second pass reads the chunks: {before:?}");
        let path = format!("v{}.wav", seed + 2);
        let footage = Footage { path: path.clone(), kind: FootageKind::Audio, duration: secs(SECONDS), has_audio: true, loop_count: 1, ..Default::default() };
        let other = p.add_item(&path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage));
        s.0.insert(other, seed + 2);
        layers_of(&mut p, cid)[room].source = LayerSource::Footage { item: other };
        let plan = processed_audio::plans(&p, cid, SR).into_iter().next().expect("the reverb");
        let key = plan.key(processed_audio::chunk_of(from, SR));
        assert!(!processed_audio::queued(key));
        render(&p, &s, cid, from, n, 4800, Some(&cache));
        let after = cache.stats();
        assert!(after.misses > before.misses, "bus {bus}: the owner's chunk misses: {before:?} → {after:?}");
        assert!(processed_audio::queued(key), "bus {bus}: the reverb's new chunk is requested");
    }
}

/// A layer's fingerprint is made every block: with its chunks there, a layer
/// with a cached effect after an Auto Duck reads no file (its own fields and its key's sound are in
/// the fingerprint already; only an impulse response layer is walked). Before, every block planned
/// the effect: a file stat for the layer and one for each clip of its key's sound (8 ms a block
/// under a key precomp of 500 clips).
#[test]
fn a_chunk_hit_reads_no_file_for_a_cached_effects_inputs() {
    use effectcraft_effects::audio_convreverb as conv;
    use effectcraft_effects::audio_side as side;
    let mut fx = Fx::new(0);
    let voice = fx.clip(51, None, &[]);
    let music = fx.clip(52, None, &[side::AUTODUCK_ID, conv::ID]);
    let key = fx.comp.layers[voice].id;
    fx.param(music, 0, side::SIDECHAIN, Value::Layer(Some(key.0)));
    let (p, s, cid) = fx.done();
    let cache = AudioChunks::default();
    let (from, n) = (i64::from(SR), SR as usize / 2);
    render(&p, &s, cid, from, n, 4800, Some(&cache));
    let before = (cache.stats(), crate::ai_fx_host::footage_stats_here());
    render(&p, &s, cid, from, n, 4800, Some(&cache));
    let after = (cache.stats(), crate::ai_fx_host::footage_stats_here());
    assert!(after.0.hits > before.0.hits && after.0.misses == before.0.misses, "the second pass hits: {before:?} → {after:?}");
    assert_eq!(after.1, before.1, "files stat'ed on chunk hits");
}
