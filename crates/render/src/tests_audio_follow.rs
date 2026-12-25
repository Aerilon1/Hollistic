//! `audio_feat_host::audio_source` maps comp time to the source time the *mixer*
//! plays (`audio::mix_comp`, the reference), for a reversed layer and one with Time Remap, and
//! React to's audio sources are quiet where the layer isn't heard.

use std::sync::Arc;

use effectcraft_effects::EffectHost;
use effectcraft_effects::audio_feat::{self, AudioSource};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Node, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::audio::mix_comp;
use crate::audio_feat_host::audio_source;
use crate::{EvalCtx, FootageSource, Image};

const RATE: u32 = 48_000;

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// Audio whose sample at source time `t` is `t / 100`: the mix of a layer shows the source time it
/// plays (a ramp survives the mixer's linear blend exactly).
struct Ramp;
impl FootageSource for Ramp {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = start.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|k| [((first + k) as f64 / f64::from(rate) / 100.0) as f32; 2]).collect())
    }
}

/// A full-scale 1 kHz tone at every source time.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = start.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|k| [(0.8 * (std::f64::consts::TAU * 1000.0 * (first + k) as f64 / f64::from(rate)).sin()) as f32; 2]).collect())
    }
}

/// A 25 fps, 10 s comp "C" with one audio footage layer "a" (`path`) and a solid "s": returns the
/// project, the comp and the ids of both layers.
fn project(path: &str, stretch: f64, start: f64, in_out: [f64; 2]) -> (Project, ItemId, [u64; 2]) {
    let mut p = Project::default();
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: secs(20.0),
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    };
    let fid = p.add_item("a", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), secs(10.0));
    let mut a = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: fid }, (0, 0), None);
    a.stretch = stretch;
    a.start_time = secs(start);
    a.in_point = secs(in_out[0]);
    a.out_point = secs(in_out[1]);
    let sid = p.add_item(
        "S",
        effectcraft_color::Label::Red,
        None,
        ItemKind::Solid(effectcraft_project::Solid { color: [0.0; 3], width: 64, height: 64, pixel_aspect: 1.0 }),
    );
    let s = build::layer(&mut p, &comp, "s", LayerSource::Solid { item: sid }, (64, 64), None);
    let ids = [a.id.0, s.id.0];
    comp.layers = vec![a, s].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid, ids)
}

/// Gives layer "a" a Time Remap through `keys` (layer time s, source time s).
fn remap(p: &mut Project, cid: ItemId, keys: &[(f64, f64)]) {
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = keys.iter().map(|&(t, v)| Keyframe::new(secs(t), Value::Scalar(v))).collect();
    if let Some(l) = p.comp_mut(cid).and_then(|c| c.layers.first_mut()) {
        l.props.children.push(Node::Prop(tr));
    }
}

fn source_of(p: &Project, cid: ItemId, id: u64) -> AudioSource {
    let comp = p.comp(cid).expect("comp");
    audio_source(&EvalCtx::new(p, cid, comp, Tick::ZERO), id).expect("a footage layer with sound")
}

/// The mixer's left channel over the whole comp (one block), `RATE` samples per second.
fn mixed(p: &Project, cid: ItemId, seconds: f64) -> Vec<f32> {
    let m = mix_comp(p, &Ramp, None, cid, Tick::ZERO, (seconds * f64::from(RATE)) as usize, RATE);
    m.as_chunks::<2>().0.iter().map(|f| f[0]).collect()
}

/// What the mixer plays at comp times `times` against what `src` says, for the times at least
/// `margin` s away from every one of `edges`: the source time (as the ramp shows it), or 0 where
/// `src` says the layer is silent.
fn assert_matches_mixer(m: &[f32], src: &AudioSource, times: impl Iterator<Item = f64>, edges: &[f64], margin: f64, what: &str) {
    let mut checked = 0;
    for c in times.filter(|c| edges.iter().all(|e| (c - e).abs() > margin)) {
        let got = f64::from(m[(c * f64::from(RATE)).round() as usize]) * 100.0;
        let want = if src.plays_at(c) { src.source_time(c) } else { 0.0 };
        assert!((got - want).abs() < 2e-3, "{what}: at comp {c} the mixer plays source {got}, the audio source says {want}");
        checked += 1;
    }
    assert!(checked > 20, "{what}: only {checked} times compared");
}

#[test]
fn a_reversed_layers_source_times_are_what_the_mixer_plays() {
    // Stretch -100 % from comp 2 s: the mixer reads one comp frame (40 ms)
    // earlier than the layer time says.
    let (p, cid, [a, _]) = project("reversed.wav", -100.0, 2.0, [0.0, 2.0]);
    let src = source_of(&p, cid, a);
    assert!((src.back - 0.04).abs() < 1e-12, "{src:?}");
    assert_eq!(src.to_source, (2.0, -1.0), "samples are still addressed by the layer's own mapping");
    let m = mixed(&p, cid, 2.0);
    assert_matches_mixer(&m, &src, (5..=190).map(|k| f64::from(k) * 0.01), &[0.0, 2.0], 0.06, "reversed");
}

#[test]
fn a_time_remapped_layers_source_times_are_what_the_mixer_plays() {
    // Half speed, a hold, a backward run, then faster than normal.
    let (mut p, cid, [a, _]) = project("remapped.wav", 100.0, 0.0, [0.0, 4.0]);
    remap(&mut p, cid, &[(0.0, 0.0), (1.0, 0.5), (1.5, 0.5), (2.0, 0.2), (3.0, 1.5)]);
    let src = source_of(&p, cid, a);
    assert!(src.remap.is_some(), "the layer's Time Remap is read");
    let m = mixed(&p, cid, 4.0);
    assert!(m[(0.5 * f64::from(RATE)) as usize] > 0.0, "the first segment sounds");
    assert_matches_mixer(&m, &src, (1..400).map(|k| f64::from(k) * 0.01 + 0.003), &[0.0, 1.0, 1.5, 2.0, 3.0, 4.0], 0.03, "remapped");
    // The hold and the backward run are silent in the mixer and for the effects.
    assert!(!src.plays_at(1.25) && !src.plays_at(1.75) && src.plays_at(0.5) && src.plays_at(2.5));
    assert_eq!(m[(1.25 * f64::from(RATE)) as usize], 0.0);
}

/// Puts Effect ▸ Audio ▸ Backwards on layer "a".
fn backwards(p: &mut Project, cid: ItemId) {
    let spec = effectcraft_effects::find("ec.audio.backwards").expect("Backwards");
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    let l = p.comp_mut(cid).and_then(|c| c.layers.first_mut()).expect("layer a");
    l.props.sub_mut("effects").expect("effects").children.push(g.into());
}

#[test]
fn a_backwards_effects_source_times_are_what_the_mixer_plays() {
    // In 1 s, out 3 s with Backwards: the mixer plays the
    // span mirrored, so at comp 1.25 s it plays source 2.75 s (the audio source said 1.25 s).
    let (mut p, cid, [a, _]) = project("backwards-fx.wav", 100.0, 0.0, [1.0, 3.0]);
    backwards(&mut p, cid);
    let src = source_of(&p, cid, a);
    let m = mixed(&p, cid, 4.0);
    let at = |t: f64| f64::from(m[(t * f64::from(RATE)).round() as usize]) * 100.0;
    for t in [1.25, 1.5, 2.5, 2.75] {
        assert!((at(t) - src.source_time(t)).abs() < 2e-3, "comp {t}: the mixer plays source {:.4}, audio_source says {:.4}", at(t), src.source_time(t));
        assert!((src.comp_time(src.source_time(t)) - t).abs() < 1e-9, "comp_time inverts source_time at {t}");
    }
    assert_matches_mixer(&m, &src, (5..395).map(|k| f64::from(k) * 0.01 + 0.003), &[1.0, 3.0], 0.01, "Backwards");
    assert!(src.backwards(), "heard in decreasing source time");
    assert!((src.heard_from(2.0) - 3.0).abs() < 1e-3, "heard from the out point's source down: {}", src.heard_from(2.0));
    let spans = src.source_spans(1.25, 1.5);
    assert!(spans.len() == 1 && (spans[0][0].max(spans[0][1]) - 2.75).abs() < 1e-3, "{spans:?}");
    // A disabled Backwards plays forwards, and so does the audio source.
    if let Some(Node::Group(g)) =
        p.comp_mut(cid).and_then(|c| c.layers.first_mut()).and_then(|l| l.props.sub_mut("effects")).and_then(|e| e.children.last_mut())
    {
        g.enabled = false;
    }
    let src = source_of(&p, cid, a);
    assert!(src.mirror.is_none() && (src.source_time(1.25) - 1.25).abs() < 1e-9, "{src:?}");
    // Backwards on a reversed layer (Stretch −100 %): heard forwards again.
    let (mut p, cid, [a, _]) = project("backwards-reversed.wav", -100.0, 4.0, [1.0, 3.0]);
    backwards(&mut p, cid);
    let src = source_of(&p, cid, a);
    assert!(!src.backwards(), "{src:?}");
    assert_matches_mixer(&mixed(&p, cid, 4.0), &src, (5..395).map(|k| f64::from(k) * 0.01 + 0.003), &[1.0, 3.0], 0.06, "Backwards on a reversed layer");
}

#[test]
fn a_backwards_effect_over_a_time_remap_is_what_the_mixer_plays() {
    // The mixer mirrors the remapped sound: half speed, a hold, then
    // faster than normal, heard from the end. Edges mirrored over in + out = 4 s.
    let (mut p, cid, [a, _]) = project("backwards-remap.wav", 100.0, 0.0, [0.0, 4.0]);
    remap(&mut p, cid, &[(0.0, 0.0), (1.0, 0.5), (1.5, 0.5), (3.0, 2.5)]);
    backwards(&mut p, cid);
    let src = source_of(&p, cid, a);
    assert!(src.remap.is_some() && src.mirror.is_some(), "{src:?}");
    let m = mixed(&p, cid, 4.0);
    assert_matches_mixer(&m, &src, (1..400).map(|k| f64::from(k) * 0.01 + 0.003), &[0.0, 1.0, 2.5, 3.0, 4.0], 0.03, "Backwards over a remap");
    // Forward, the hold at the end (comp 3 .. 4 s) and the one at 1 .. 1.5 s are heard at comp
    // 0 .. 1 s and 2.5 .. 3 s: silent; the half-speed start is heard last.
    assert!(!src.plays_at(0.5) && !src.plays_at(2.75) && src.plays_at(1.5) && src.plays_at(3.5));
    assert!(src.backwards(), "a remap's sounding runs are heard backwards");
    // The run heard at comp 1.5 s (forward 1.5 .. 3 s, source 0.5 .. 2.5 s) is heard from 2.5 s down.
    assert!((src.heard_from(1.5) - 2.5).abs() < 0.011, "{}", src.heard_from(1.5));
    let heard = src.heard_times(2.0, 0.0, 4.0);
    assert!(heard.len() == 1 && (heard[0] - (4.0 - 1.0 / f64::from(RATE) - 2.625)).abs() < 1e-3, "{heard:?}");
}

#[test]
fn backwards_over_a_keyframed_remap_matches_the_mixer_at_44_1_khz() {
    // What the mixer plays at 44.1 kHz (its own mirror: in + out less one
    // 44.1 kHz sample) against `audio_source` (mirrored at 48 kHz), over a keyframed remap with a
    // 1:1 run, a hold, a faster run, a backward run and an off-grid in point. Layer in 0.5013 s,
    // out 4.5 s; forward t ↔ heard comp ≈ 5.0013 − t.
    const R: u32 = 44_100;
    let (mut p, cid, [a, _]) = project("backwards-remap-441.wav", 100.0, 0.0, [0.5013, 4.5]);
    remap(&mut p, cid, &[(0.5013, 1.0), (1.5, 2.0), (2.0, 2.0), (3.0, 3.5), (3.5, 3.0), (4.5, 4.0)]);
    backwards(&mut p, cid);
    let src = source_of(&p, cid, a);
    let m: Vec<f32> = mix_comp(&p, &Ramp, None, cid, Tick::ZERO, 5 * R as usize, R).as_chunks::<2>().0.iter().map(|f| f[0]).collect();
    let at = |c: f64| f64::from(m[(c * f64::from(R)).round() as usize]) * 100.0;
    let mm = 5.0013;
    let edges = [0.5013, mm - 4.5, mm - 3.5, mm - 3.0, mm - 2.0, mm - 1.5, 4.5];
    let mut checked = 0;
    for c in (1..500).map(|k| f64::from(k) * 0.01 + 0.0037).filter(|c| edges.iter().all(|e| (c - e).abs() > 0.03)) {
        let want = if src.plays_at(c) { src.source_time(c) } else { 0.0 };
        assert!((at(c) - want).abs() < 2e-3, "at comp {c} the mixer plays source {}, the audio source says {want}", at(c));
        checked += 1;
    }
    assert!(checked > 300, "{checked}");
    // Silent where the mirrored remap holds (forward 1.5 .. 2 s) or runs backwards (3 .. 3.5 s).
    assert!(!src.plays_at(mm - 1.75) && !src.plays_at(mm - 3.25) && src.plays_at(mm - 4.0) && src.plays_at(mm - 2.5) && src.plays_at(mm - 1.0));
    // Every comp time at which a source time is heard is one at which the mixer plays it: 3.2 s
    // twice (the 1:1 run, then the faster one), and `comp_time` is the first of them.
    let heard = src.heard_times(3.2, 0.0, 5.0);
    assert_eq!(heard.len(), 2, "{heard:?}");
    for c in &heard {
        assert!((at(*c) - 3.2).abs() < 2e-3, "heard at {c}: the mixer plays {}", at(*c));
    }
    assert!((src.comp_time(3.2) - heard[0]).abs() < 1e-9 && heard[0] < heard[1], "{} {heard:?}", src.comp_time(3.2));
    let numbered = src.heard(3.2, 0.0, 5.0);
    assert!(numbered.iter().map(|(n, _)| *n).eq([0, 1]) && numbered[0].1 < numbered[1].1, "replay 0 is the first heard: {numbered:?}");
    // Each run is heard from its highest source time down, as the mixer shows at the run's first
    // heard sample: the 1:1 run at the in point, the faster one after the backward run.
    assert!(src.backwards());
    assert!((src.heard_from(1.0) - at(0.5013 + 1e-4)).abs() < 0.011, "{} vs {}", src.heard_from(1.0), at(0.5014));
    assert!((src.heard_from(mm - 2.5) - at(mm - 3.0 + 1e-3)).abs() < 0.011, "{} vs {}", src.heard_from(mm - 2.5), at(mm - 3.0 + 1e-3));
    assert!((src.heard_from(mm - 1.0) - 2.0).abs() < 0.011, "after the hold: {}", src.heard_from(mm - 1.0));
}

#[test]
fn react_to_audio_is_quiet_outside_the_layers_in_and_out_points() {
    // A tone layer trimmed to comp 2 .. 4 s.
    let (p, cid, _) = project("trimmed.wav", 100.0, 0.0, [2.0, 4.0]);
    let comp = p.comp(cid).expect("comp");
    let spec: crate::react::ReactSpec = serde_json::from_value(serde_json::json!({"src": {"audio": {"layer": "a", "feature": "level"}}})).expect("spec");
    let own = comp.layer(LayerId(comp.layers[1].id.0)).expect("the solid");
    let mut ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
    ctx.footage = Some(&Tone);
    let level = |t: f64| crate::react::raw(&ctx, own, &spec, t).expect("analysed")[0];
    assert!(level(3.0) > 0.5, "heard: {}", level(3.0));
    assert_eq!(level(1.0), 0.0, "before the in point");
    assert_eq!(level(4.5), 0.0, "from the out point");
    assert!(audio_feat::AudioSource::affine(1, 0, (0.0, 1.0), [2.0, 4.0]).plays_at(2.0));
}

#[test]
fn fetching_samples_of_a_reversed_or_remapped_layer_addresses_the_source_exactly() {
    // The offset the mixer reads a reversed layer at, and a remap, are for what is heard; fetching
    // source samples through the host still lands on the requested ones.
    let (mut p, cid, [a, s]) = project("fetch-follow.wav", -100.0, 6.0, [0.0, 6.0]);
    let (p2, cid2, [a2, _]) = {
        let (mut q, c, ids) = project("fetch-follow2.wav", 100.0, 0.0, [0.0, 6.0]);
        remap(&mut q, c, &[(0.0, 0.0), (6.0, 3.0)]);
        (q, c, ids)
    };
    let _ = &mut p;
    for (p, cid, a, s) in [(&p, cid, a, s), (&p2, cid2, a2, s)] {
        let r = crate::Renderer::new(p, &Ramp, crate::RenderOpts::default());
        let comp = p.comp(cid).expect("comp");
        let ctx = EvalCtx::new(p, cid, comp, Tick::ZERO);
        let layer = comp.layer(LayerId(s)).expect("solid");
        let host = crate::FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        let (_, fetch) = audio_feat::fetch_from_host(&host, a).expect("footage sound");
        for first in [0i64, 1, 47_999, 480_000] {
            let got = fetch(first, 2).expect("samples");
            let want = (first as f64 / f64::from(audio_feat::RATE) / 100.0) as f32;
            assert!((got[0] - want).abs() < 1e-6, "sample {first}: {} vs {want}", got[0]);
        }
        assert!(host.audio_source(a).is_some());
    }
}

#[test]
fn a_keyframed_remap_grid_is_built_once_per_state_and_rebuilt_when_it_changes() {
    // The grid was rebuilt (thousands of property reads) on every call.
    let (mut p, cid, [a, _]) = project("grid-memo.wav", 100.0, 0.0, [0.0, 8.0]);
    remap(&mut p, cid, &[(0.0, 0.0), (8.0, 4.0)]);
    let (g1, g2) = (source_of(&p, cid, a).remap.expect("remap"), source_of(&p, cid, a).remap.expect("remap"));
    assert!(Arc::ptr_eq(&g1, &g2), "the same remap state reuses its grid");
    assert!((g1.source_time(2.0) - 1.0).abs() < 1e-9);
    // A changed key, and a moved layer, read the new curve.
    if let Some(l) = p.comp_mut(cid).and_then(|c| c.layers.first_mut())
        && let Some(Node::Prop(pr)) = l.props.children.iter_mut().find(|n| matches!(n, Node::Prop(pr) if pr.match_id == "timeRemap"))
    {
        pr.keys[1] = Keyframe::new(secs(8.0), Value::Scalar(8.0));
    }
    let g3 = source_of(&p, cid, a).remap.expect("remap");
    assert!(!Arc::ptr_eq(&g1, &g3) && (g3.source_time(2.0) - 2.0).abs() < 1e-9, "the edited key is read");
    if let Some(l) = p.comp_mut(cid).and_then(|c| c.layers.first_mut()) {
        l.start_time = secs(1.0);
    }
    let g4 = source_of(&p, cid, a).remap.expect("remap");
    assert!((g4.source_time(3.0) - 2.0).abs() < 1e-9, "keys are in layer time: moving the layer moves the curve");
}

#[test]
fn a_long_remapped_layer_keeps_a_fine_grid() {
    // A 200 s layer whose remap holds from comp 150.03 s: with 4096 points
    // (a 49 ms step) the hold began up to 49 ms late; the mixer is silent from 150.03 s.
    let (mut p, cid, [a, _]) = project("grid-long.wav", 100.0, 0.0, [0.0, 200.0]);
    remap(&mut p, cid, &[(0.0, 0.0), (150.03, 150.03), (200.0, 150.03)]);
    let src = source_of(&p, cid, a);
    assert!(src.plays_at(150.0) && (src.source_time(150.0) - 150.0).abs() < 1e-6);
    assert!(!src.plays_at(150.045), "held at comp 150.045 s");
}

#[test]
fn react_to_a_smoothed_level_attacks_from_silence_at_the_in_point_and_after_a_jump() {
    // A tone layer trimmed to comp 2 .. 6 s: the follower started from
    // the trimmed-away tone, so the level at the in point was already full. Along a remap that
    // jumps at comp 4 s to source 9 s, the level after the jump starts from silence too.
    let (mut p, cid, _) = project("smoothed.wav", 100.0, 0.0, [2.0, 6.0]);
    remap(&mut p, cid, &[(0.0, 0.0), (4.0, 4.0), (4.01, 9.0), (6.0, 11.0)]);
    let comp = p.comp(cid).expect("comp");
    let spec: crate::react::ReactSpec = serde_json::from_value(serde_json::json!({
        "src": {"audio": {"layer": "a", "feature": "level"}}, "smooth": {"attack": 0.02, "release": 0.1}
    }))
    .expect("spec");
    let own = comp.layer(LayerId(comp.layers[1].id.0)).expect("the solid");
    let mut ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
    ctx.footage = Some(&Tone);
    let level = |t: f64| crate::react::raw(&ctx, own, &spec, t).expect("analysed")[0];
    assert!(level(3.0) > 0.5, "heard and settled: {}", level(3.0));
    assert!(level(2.0) < 0.05, "at the in point: {}", level(2.0));
    assert!(level(2.005) < 0.5 * level(3.0), "5 ms after it: {} of {}", level(2.005), level(3.0));
    assert!(level(4.01) < 0.05, "at the jump's target: {}", level(4.01));
    assert!(level(4.015) < 0.5 * level(5.0), "5 ms after it: {} of {}", level(4.015), level(5.0));
    assert!(level(5.0) > 0.5, "settled: {}", level(5.0));
}
