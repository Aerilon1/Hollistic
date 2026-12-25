//! The processed-audio cache through the mixdown: keys and their two domains, the
//! chunk grid, the cached step (pass-through, block independence, stretched layers, Layer mode)
//! and the strict scope. A child of `processed_audio.rs` (so of `audio.rs`). The cache is
//! process-wide: every test imports its own footage path, so their keys never meet.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_effects::audio_rack::RackEffect;
use effectcraft_effects::audio_rack::cached::{TEST_CACHED, TEST_ID, install_test_effects, test_lowpass};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, Keyframe, LayerSource, Project, Value};
use effectcraft_time::{FrameRate, Tick};

use super::super::mix_comp;
use super::*;
use crate::{FootageSource, Image};

const SR: u32 = 48_000;

/// A sweep-ish signal: a chirp plus some noise (L), its negative half (R).
fn sig(j: i64) -> f32 {
    let t = j as f64 / f64::from(SR);
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    ((2.0 * std::f64::consts::PI * (50.0 + 400.0 * t) * t).sin() * 0.4) as f32 + ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
}

/// Footage audio from [`sig`] (or a processed copy), silent outside `0 … len`.
struct Src {
    len: i64,
    data: Option<Arc<Vec<f32>>>,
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
                    if !(0..self.len).contains(&j) {
                        return [0.0, 0.0];
                    }
                    match &self.data {
                        Some(d) => [d[j as usize * 2], d[j as usize * 2 + 1]],
                        None => [sig(j), -sig(j) / 2.0],
                    }
                })
                .collect(),
        )
    }
}

fn src(secs: f64) -> Src {
    Src { len: (secs * f64::from(SR)) as i64, data: None }
}

/// The whole source, interleaved.
fn whole(s: &Src) -> Vec<f32> {
    s.audio(ItemId(0), &Footage::default(), Tick::ZERO, s.len as usize, SR).unwrap()
}

fn footage(path: &str, secs: f64) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(secs),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    }
}

/// A comp of `secs` with one audio layer of footage `path` (in 0, out `secs`) carrying `chain`
/// (effect id, values): `None` as an id is the cached test effect.
fn comp_with(path: &str, secs: f64, chain: &[(Option<&str>, &[(&str, Value)])]) -> (Project, ItemId) {
    install_test_effects();
    let mut p = Project::default();
    let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(secs));
    let item = p.add_item(path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage(path, secs)));
    let mut l = build::layer(&mut p, &comp, "Voice", LayerSource::Footage { item }, (64, 64), None);
    l.out_point = Tick::from_seconds_f64(secs);
    for (id, vals) in chain {
        let owned;
        let spec = match id {
            Some(id) => effectcraft_effects::find(id).unwrap(),
            None => {
                owned = TEST_CACHED.spec();
                &owned
            }
        };
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        for (k, v) in *vals {
            g.prop_mut(k).unwrap().value = v.clone();
        }
        l.props.sub_mut("effects").unwrap().children.push(g.into());
    }
    let mut comp = comp;
    comp.layers = vec![l].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn cutoff(c: f64) -> Vec<(&'static str, Value)> {
    vec![("cutoff", Value::Scalar(c)), ("amount", Value::Scalar(1.0))]
}

fn plan(p: &Project, cid: ItemId) -> Plan {
    plans(p, cid, SR).into_iter().next().expect("a cached effect")
}

fn layer_mut(p: &mut Project, cid: ItemId) -> &mut effectcraft_project::Layer {
    &mut p.comp_mut(cid).unwrap().layers[0]
}

/// The layer's first effect.
fn fx_mut(p: &mut Project, cid: ItemId) -> &mut effectcraft_project::PropGroup {
    let fx = layer_mut(p, cid).props.sub_mut("effects").unwrap();
    fx.children
        .iter_mut()
        .find_map(|c| match c {
            effectcraft_project::Node::Group(g) => Some(g),
            _ => None,
        })
        .unwrap()
}

/// Build every chunk the layer's span needs.
fn build_all(p: &Project, s: &dyn FootageSource, cid: ItemId) -> usize {
    let (mut reqs, mut bad) = (vec![], vec![]);
    needed(p, cid, None, SR, 0, &mut reqs, &mut bad);
    assert!(bad.is_empty(), "{bad:?}");
    let r = run(p, s, None, reqs, true, &mut |_, _, _| true, &|| false).unwrap();
    assert!(r.deferred.is_empty() && r.failed.is_empty());
    r.built
}

fn mix_blocks(p: &Project, s: &dyn FootageSource, cid: ItemId, from: i64, frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    let mut i = 0;
    while i < frames {
        let k = block.min(frames - i);
        out.extend(mix_comp(p, s, None, cid, sample_tick(from + i as i64, SR), k, SR));
        i += k;
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------- keys

#[test]
fn source_key_survives_a_move_and_trim() {
    let dir = std::env::temp_dir().join(format!("ec-pa-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("move-trim.wav");
    std::fs::write(&file, b"RIFF one").unwrap();
    let path = file.to_string_lossy().to_string();
    let (mut p, cid) = comp_with(&path, 4.0, &[(None, &cutoff(500.0))]);
    let a = plan(&p, cid);
    assert_eq!(a.mode, Mode::Source);
    {
        let l = layer_mut(&mut p, cid);
        l.start_time = Tick::from_seconds_f64(1.5);
        l.in_point = Tick::from_seconds_f64(2.0);
        l.out_point = Tick::from_seconds_f64(3.0);
        l.stretch = 50.0;
    }
    let b = plan(&p, cid);
    assert_eq!(a.key(0), b.key(0), "moved, trimmed and sped up: the same entries");
    // A changed file is new audio.
    std::fs::write(&file, b"RIFF two, longer").unwrap();
    assert_ne!(plan(&p, cid).key(0), a.key(0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_param_change_keeps_the_key() {
    let (mut p, cid) = comp_with("pa-live.wav", 4.0, &[(None, &cutoff(500.0))]);
    let a = plan(&p, cid);
    let g = fx_mut(&mut p, cid);
    g.prop_mut("amount").unwrap().value = Value::Scalar(0.25);
    g.prop_mut("amount").unwrap().keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(1.0))];
    let b = plan(&p, cid);
    assert_eq!(b.mode, Mode::Source, "an animated live parameter keeps Source mode");
    assert_eq!(a.key(3), b.key(3));
}

#[test]
fn key_param_change_moves_the_key() {
    let (mut p, cid) = comp_with("pa-keyparam.wav", 4.0, &[(None, &cutoff(500.0))]);
    let a = plan(&p, cid);
    let g = fx_mut(&mut p, cid);
    g.prop_mut("cutoff").unwrap().value = Value::Scalar(800.0);
    let b = plan(&p, cid);
    assert_ne!(a.key(0), b.key(0));
    assert_eq!(b.mode, Mode::Source);
    // Keyframed: Layer mode (the entry follows the curve in comp samples).
    let g = fx_mut(&mut p, cid);
    g.prop_mut("cutoff").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Scalar(200.0)), Keyframe::new(Tick::from_seconds_f64(2.0), Value::Scalar(900.0))];
    let c = plan(&p, cid);
    assert_eq!(c.mode, Mode::Layer);
    assert_ne!(c.key(0), b.key(0));
    // Not first in the chain: Layer mode too.
    let (p2, cid2) = comp_with("pa-keyparam.wav", 4.0, &[(Some("ec.audio.stereomixer"), &[]), (None, &cutoff(800.0))]);
    assert_eq!(plan(&p2, cid2).mode, Mode::Layer);
}

#[test]
fn a_precomp_layer_is_unsupported() {
    install_test_effects();
    let (mut p, inner) = comp_with("pa-precomp.wav", 4.0, &[]);
    let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(4.0));
    let mut l = build::layer(&mut p, &comp, "Nested", LayerSource::Comp { item: inner }, (64, 64), None);
    l.out_point = Tick::from_seconds_f64(4.0);
    let spec = TEST_CACHED.spec();
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    l.props.sub_mut("effects").unwrap().children.push(g.into());
    let mut comp = comp;
    comp.layers = vec![l].into();
    let outer = p.add_item("Outer", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    assert_eq!(plan(&p, outer).mode, Mode::Unsupported);
    let st = status(&p, outer, None, SR, true);
    assert_eq!(st[0].state, State::Unsupported);
    // It plays unprocessed, and an export (prepare) stops naming it.
    let s = src(4.0);
    let e = prepare(&p, &s, None, &[(outer, Tick::ZERO, Tick::from_seconds_f64(4.0))], SR, &mut |_| {}, &|| false).unwrap_err();
    assert!(e.contains("Test Cached on Nested") && e.contains("precomp"), "{e}");
}

// ---------------------------------------------------------------- the grid

#[test]
fn chunk_seams_are_inaudible() {
    // A low cutoff: the filter remembers ~80 ms; the 2 s context covers it.
    let secs = 70.0;
    let (p, cid) = comp_with("pa-seams.wav", secs, &[(None, &cutoff(2.0))]);
    let s = src(secs);
    assert_eq!(build_all(&p, &s, cid), 3);
    let pl = plan(&p, cid);
    let mut chunked: Vec<f32> = vec![];
    for k in 0..3 {
        chunked.extend(lookup(pl.key(k)).unwrap().iter());
    }
    let one = test_lowpass(&whole(&s), SR, 2.0);
    let c = chunk_frames(SR) as usize;
    for seam in [c, 2 * c] {
        let (a, b) = ((seam - 4800) * 2, (seam + 4800) * 2);
        let d = max_diff(&chunked[a..b], &one[a..b]);
        assert!(d <= 1e-4, "seam at {seam}: {d}");
    }
}

#[test]
fn chunk_starts_match_the_writers() {
    for rate in [44_100u32, 48_000] {
        // A span starting on a 29.97 fps frame: the writers mix from `block_start(sample)`.
        let fps = FrameRate::new(30_000, 1001);
        let t = fps.tick_of(1799);
        let first = t.to_units_floor(i64::from(rate));
        let writer = {
            let w = Tick::from_units(first, i64::from(rate));
            if w.to_units_floor(i64::from(rate)) < first { Tick(w.0 + 1) } else { w }
        };
        assert_eq!(writer, sample_tick(first, rate));
        for k in [0i64, 1, 2, 7, 120] {
            let start = chunk_start(k, rate);
            assert_eq!(start.to_units_floor(i64::from(rate)), k * chunk_frames(rate), "{rate} Hz chunk {k}");
            assert_eq!(chunk_of(k * chunk_frames(rate), rate), k);
            assert_eq!(chunk_of(k * chunk_frames(rate) - 1, rate), k - 1);
        }
    }
}

// ---------------------------------------------------------------- the mixer step

#[test]
fn every_chunk_present_mixes_the_processed_sound_in_any_blocks() {
    let secs = 40.0;
    let (p, cid) = comp_with("pa-present.wav", secs, &[(None, &cutoff(300.0))]);
    let s = src(secs);
    build_all(&p, &s, cid);
    let n = s.len as usize;
    let one = mix_comp(&p, &s, None, cid, Tick::ZERO, n, SR);
    let offline = test_lowpass(&whole(&s), SR, 300.0);
    assert!(max_diff(&one, &offline) <= 1e-6, "{}", max_diff(&one, &offline));
    // 1024-frame blocks from an odd offset, across the seam: byte-equal to one block.
    let from = chunk_frames(SR) - 7_777;
    let blocks = mix_blocks(&p, &s, cid, from, 20_000, 1024);
    let single = mix_comp(&p, &s, None, cid, sample_tick(from, SR), 20_000, SR);
    assert_eq!(bits(&blocks), bits(&single));
}

#[test]
fn no_chunk_present_plays_the_chain_without_the_cached_effect() {
    // It reads the process-wide AI failure count: the AI turn keeps the
    // strict-miss tests (and the depth / AI tests' failing steps) from counting meanwhile.
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let secs = 8.0;
    let (p, cid) = comp_with("pa-absent.wav", secs, &[(Some("ec.audio.stereomixer"), &[("leftLevel", Value::Scalar(50.0))]), (None, &cutoff(300.0))]);
    let (dry, dcid) = comp_with("pa-absent.wav", secs, &[(Some("ec.audio.stereomixer"), &[("leftLevel", Value::Scalar(50.0))])]);
    let s = src(secs);
    let failures = crate::ai::failures();
    for (from, block) in [(0i64, 1024usize), (3_333, 1024), (0, 48_000)] {
        let got = mix_blocks(&p, &s, cid, from, 96_000, block);
        let want = mix_blocks(&dry, &s, dcid, from, 96_000, 1024);
        assert_eq!(bits(&got), bits(&want), "from {from}, blocks of {block}");
    }
    // The misses were queued, not counted as failures (a preview mix).
    assert_eq!(crate::ai::failures(), failures);
    let pl = plan(&p, cid);
    assert!(lock(&BOOK).queued.contains(&pl.key(0).0));
}

#[test]
fn a_stretched_layer_reads_the_processed_source_through_the_resampler() {
    let secs = 12.0;
    let (mut p, cid) = comp_with("pa-stretch.wav", secs, &[(None, &cutoff(300.0))]);
    {
        let l = layer_mut(&mut p, cid);
        l.stretch = 200.0;
        l.out_point = Tick::from_seconds_f64(secs);
    }
    if let Some(c) = p.comp_mut(cid) {
        c.duration = Tick::from_seconds_f64(secs);
    }
    let s = src(secs);
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    build_all(&p, &s, cid);
    // The same layer without the effect over the processed source.
    let processed = Src { len: s.len, data: Some(Arc::new(test_lowpass(&whole(&s), SR, 300.0))) };
    let mut plain = p.clone();
    layer_mut(&mut plain, cid).props.sub_mut("effects").unwrap().children.clear();
    let n = (secs * f64::from(SR)) as usize;
    let got = mix_comp(&p, &s, None, cid, Tick::ZERO, n, SR);
    let want = mix_comp(&plain, &processed, None, cid, Tick::ZERO, n, SR);
    assert!(max_diff(&got, &want) <= 1e-6, "{}", max_diff(&got, &want));
}

#[test]
fn layer_mode_processes_the_chain_before_it() {
    let secs = 8.0;
    let mixer: &[(&str, Value)] = &[("leftLevel", Value::Scalar(50.0)), ("rightLevel", Value::Scalar(150.0))];
    let (p, cid) = comp_with("pa-layer.wav", secs, &[(Some("ec.audio.stereomixer"), mixer), (None, &cutoff(300.0))]);
    let (dry, dcid) = comp_with("pa-layer.wav", secs, &[(Some("ec.audio.stereomixer"), mixer)]);
    let s = src(secs);
    assert_eq!(plan(&p, cid).mode, Mode::Layer);
    build_all(&p, &s, cid);
    let n = s.len as usize;
    let got = mix_comp(&p, &s, None, cid, Tick::ZERO, n, SR);
    let want = test_lowpass(&mix_comp(&dry, &s, None, dcid, Tick::ZERO, n, SR), SR, 300.0);
    assert!(max_diff(&got, &want) <= 1e-6, "{}", max_diff(&got, &want));
    let st = status(&p, cid, None, SR, false);
    assert_eq!((st[0].state, st[0].ready, st[0].total), (State::Ready, 1, 1));
}

#[test]
fn a_strict_miss_counts_a_failure_and_queues_nothing() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (p, cid) = comp_with("pa-strict.wav", 4.0, &[(None, &cutoff(300.0))]);
    let s = src(4.0);
    let before = crate::ai::failures();
    {
        let _strict = strict();
        mix_comp(&p, &s, None, cid, Tick::ZERO, 4800, SR);
    }
    assert!(crate::ai::failures() > before);
    assert!(crate::ai::last_failure().contains("processed audio for Voice"), "{}", crate::ai::last_failure());
    assert!(!lock(&BOOK).queued.contains(&plan(&p, cid).key(0).0));
    // Out of the scope the miss is queued again.
    mix_comp(&p, &s, None, cid, Tick::ZERO, 4800, SR);
    assert!(lock(&BOOK).queued.contains(&plan(&p, cid).key(0).0));
}

#[test]
fn a_failed_chunk_is_remembered_and_not_requested_again() {
    let spec = effectcraft_effects::audio_rack::cached::TEST_CACHED_FAIL.spec();
    let (mut p, cid) = comp_with("pa-fail.wav", 4.0, &[]);
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    layer_mut(&mut p, cid).props.sub_mut("effects").unwrap().children.push(g.into());
    let s = src(4.0);
    let pl = plan(&p, cid);
    let e = build(&p, &s, None, &pl.request(0), &|| false).unwrap_err();
    assert_eq!(e, effectcraft_effects::audio_rack::cached::TEST_FAIL_MESSAGE);
    let st = status(&p, cid, None, SR, true);
    assert_eq!(st[0].state, State::Failed);
    assert!(!lock(&BOOK).queued.contains(&pl.key(0).0));
    let e = prepare(&p, &s, None, &[(cid, Tick::ZERO, Tick::from_seconds_f64(4.0))], SR, &mut |_| {}, &|| false).unwrap_err();
    assert!(e.starts_with("Test Cached Fail on Voice"), "{e}");
    let _ = TEST_ID;
}

/// The chunk cache keys a layer with a cached effect by the processed epoch: a chunk
/// that lands is heard on the next block, not after the cached dry chunk ages out.
#[test]
fn the_chunk_cache_hears_a_chunk_that_lands() {
    let secs = 6.0;
    let (p, cid) = comp_with("pa-landed.wav", secs, &[(Some("ec.audio.highlowpass"), &[]), (None, &cutoff(300.0))]);
    let (dry, dcid) = comp_with("pa-landed.wav", secs, &[(Some("ec.audio.highlowpass"), &[])]);
    let s = src(secs);
    let chunks = super::super::AudioChunks::default();
    let at = sample_tick(48_000, SR);
    let before = super::super::mix_comp_cached(&p, &s, None, cid, at, 4800, SR, &chunks);
    let plain = super::super::mix_comp_cached(&dry, &s, None, dcid, at, 4800, SR, &super::super::AudioChunks::default());
    assert_eq!(bits(&before), bits(&plain), "nothing processed yet: the dry chain");
    build_all(&p, &s, cid);
    let after = super::super::mix_comp_cached(&p, &s, None, cid, at, 4800, SR, &chunks);
    assert!(max_diff(&after, &before) > 1e-3, "the processed chunk is heard");
}

// ---------------------------------------------------------------- the aux layer

/// Convolution Reverb with a Layer impulse response: the entries are keyed by that
/// layer (its timing here), the build reads its audio from its In point (its audio switch off),
/// and the mix is the offline convolution with it.
#[test]
fn a_layer_impulse_response_is_read_and_keys_the_entries() {
    use effectcraft_effects::audio_convreverb as conv;
    let secs = 3.0;
    let mix100 = [("ir", Value::Enum(conv::IR_LAYER)), ("mix", Value::Scalar(100.0))];
    let (mut p, cid) = comp_with("pa-ir-voice.wav", secs, &[(Some(conv::ID), &mix100)]);
    // The "room": a second layer of other footage, 0.25 s long, silent in the mix.
    let item = p.add_item("pa-ir-room.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage("pa-ir-room.wav", 0.25)));
    let comp = p.comp(cid).unwrap().clone();
    let mut room = build::layer(&mut p, &comp, "Room", LayerSource::Footage { item }, (64, 64), None);
    room.out_point = Tick::from_seconds_f64(0.25);
    room.switches.audio = false;
    let room_id = room.id;
    p.comp_mut(cid).unwrap().layers.push(room);
    let unset = plan(&p, cid).key(0);
    fx_mut(&mut p, cid).prop_mut("irLayer").unwrap().value = Value::Layer(Some(room_id.0));
    let k0 = plan(&p, cid).key(0);
    assert_ne!(unset, k0, "choosing the layer moves the key");
    let s = Src { len: (secs * f64::from(SR)) as i64, data: None };
    build_all(&p, &s, cid);
    let wet = mix_comp(&p, &s, None, cid, Tick::ZERO, s.len as usize, SR);
    // Offline: the voice convolved with the room's first 0.25 s, normalised.
    let room_audio = s.audio(ItemId(0), &Footage::default(), Tick::ZERO, (0.25 * f64::from(SR)) as usize, SR).unwrap();
    let mut pr = effectcraft_effects::Params::default();
    pr.values.insert("ir".into(), Value::Enum(conv::IR_LAYER));
    pr.values.insert("highCut".into(), Value::Scalar(20000.0));
    let ir = conv::impulse_response(&pr, SR, Some(&room_audio)).unwrap();
    let dry = whole(&s);
    for c in 0..2 {
        let x: Vec<f64> = dry.iter().skip(c).step_by(2).map(|v| f64::from(*v)).collect();
        let y = conv::convolve(&x, &ir[c], &|| false).unwrap();
        let d = y.iter().enumerate().map(|(i, v)| (f64::from(wet[2 * i + c]) - v).abs()).fold(0.0, f64::max);
        assert!(d <= 1e-4, "side {c}: {d}");
    }
    // Trimming the room layer moves the key; the voice's own move doesn't change the room part.
    p.comp_mut(cid).unwrap().layers[1].in_point = Tick::from_seconds_f64(0.05);
    assert_ne!(plan(&p, cid).key(0), k0, "the room's In point is part of the key");
}

// ---------------------------------------------------------------- crossfaded seams

/// Pitch Shift's chunks crossfade at their seams: across the 30 s seam a steady
/// vowel shifted +5 semitones has no sample step above the interior's largest (+3 dB), and the
/// level of 100 ms around the seam stays within 1 dB of the interior's (overall and in its main bands).
#[test]
fn pitch_seams_are_smooth() {
    use effectcraft_effects::audio_pitch as ap;
    use effectcraft_effects::audio_spectrum::Spectrum;
    let secs = 40.0;
    let n = (secs * f64::from(SR)) as usize;
    let vowel: Vec<f32> = (0..n)
        .flat_map(|i| {
            let t = i as f64 / f64::from(SR);
            let v: f64 = (1..=20)
                .map(|k| {
                    let f = 150.0 * k as f64;
                    let formant = (-((f - 700.0) / 250.0).powi(2)).exp() + 0.5 * (-((f - 1200.0) / 300.0).powi(2)).exp() + 0.03;
                    0.3 * formant / k as f64 * (2.0 * std::f64::consts::PI * f * t + k as f64).sin()
                })
                .sum();
            [v as f32, v as f32]
        })
        .collect();
    let s = Src { len: n as i64, data: Some(Arc::new(vowel)) };
    let (p, cid) = comp_with("pa-pitch-seam.wav", secs, &[(Some(ap::ID), &[("semitones", Value::Scalar(5.0))])]);
    assert_eq!(build_all(&p, &s, cid), 2);
    let seam = chunk_frames(SR);
    let around = mix_comp(&p, &s, None, cid, sample_tick(seam - 2400, SR), 4800, SR);
    let inside = mix_comp(&p, &s, None, cid, sample_tick(20 * i64::from(SR), SR), 4800, SR);
    let step = |x: &[f32]| x.as_chunks::<2>().0.windows(2).map(|w| (w[1][0] - w[0][0]).abs()).fold(0.0f32, f32::max);
    let (seam_step, own) = (step(&around[2400 - 480..2400 + 480]), step(&inside));
    assert!(seam_step <= own * 1.413, "seam step {seam_step} vs {own}");
    // Band levels (octaves from 125 Hz) of the 100 ms around the seam and of the interior.
    let sp = Spectrum::new(4096);
    let bands = |x: &[f32]| -> Vec<f64> {
        let db = sp.magnitudes_db(&x[(4800 - 4096)..]);
        (0..6)
            .map(|o| {
                let (lo, hi) = (sp.bin_of(125.0 * f64::from(1u32 << o), SR), sp.bin_of(250.0 * f64::from(1u32 << o), SR));
                10.0 * (db[lo..hi].iter().map(|v| 10f64.powf(f64::from(*v) / 10.0)).sum::<f64>()).log10()
            })
            .collect()
    };
    let (a, b) = (bands(&around), bands(&inside));
    let total = |v: &[f64]| 10.0 * v.iter().map(|d| 10f64.powf(d / 10.0)).sum::<f64>().log10();
    assert!((total(&a) - total(&b)).abs() <= 1.0, "level {} vs {} dB", total(&a), total(&b));
    // The two chunks start their own vocoder phase paths, so single weak bands can still dip
    // across the 40 ms fade (2-4 kHz here, 22 dB under the vowel's main bands, −4.5 dB); the bands
    // that carry the sound (within 10 dB of the strongest) hold.
    let top = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (o, (x, y)) in a.iter().zip(&b).enumerate() {
        if *y > top - 10.0 {
            assert!((x - y).abs() <= 1.0, "band {o}: {x} vs {y} dB");
        }
    }
}

/// Click Removal's analysis grid is the comp-sample grid: on a stretched
/// layer (its `start` in layer time moves at half the rate) any split into blocks gives the same
/// samples.
#[test]
fn declick_on_a_stretched_layer_is_block_independent() {
    let secs = 3.0;
    let (mut p, cid) =
        comp_with("pa-declick-stretch.wav", secs, &[(Some(effectcraft_effects::audio_restore::DECLICK_ID), &[("threshold", Value::Scalar(4.0))])]);
    {
        let l = layer_mut(&mut p, cid);
        l.stretch = 200.0;
        l.out_point = Tick::from_seconds_f64(secs * 2.0);
    }
    p.comp_mut(cid).unwrap().duration = Tick::from_seconds_f64(secs * 2.0);
    let s = src(secs);
    let n = 4 * SR as usize;
    let a = mix_blocks(&p, &s, cid, 0, n, 1024);
    let b = mix_blocks(&p, &s, cid, 0, n, 4096);
    let c = mix_blocks(&p, &s, cid, 0, n, 1000);
    assert!(max_diff(&a, &b) <= 1e-6 && max_diff(&a, &c) <= 1e-6, "{} / {}", max_diff(&a, &b), max_diff(&a, &c));
}

/// Preserve Pitch changes what a Layer-mode entry and a Layer impulse
/// response hear (WSOLA instead of the resampler), so it keys both.
#[test]
fn preserve_pitch_keys_layer_entries_and_the_impulse_response_layer() {
    use effectcraft_effects::audio_convreverb as conv;
    let mixer: &[(&str, Value)] = &[("leftLevel", Value::Scalar(50.0))];
    let (mut p, cid) = comp_with("pa-pp-layer.wav", 4.0, &[(Some("ec.audio.stereomixer"), mixer), (None, &cutoff(300.0))]);
    layer_mut(&mut p, cid).stretch = 200.0;
    assert_eq!(plan(&p, cid).mode, Mode::Layer);
    let k0 = plan(&p, cid).key(0);
    effectcraft_project::audio_pitch::set_preserve_pitch(layer_mut(&mut p, cid), true, || 900_001);
    assert_ne!(plan(&p, cid).key(0), k0, "Preserve Pitch on a Layer-mode entry");
    // Source mode: the entry is the processed source; Preserve Pitch only changes how it's read.
    let (mut p, cid) = comp_with("pa-pp-source.wav", 4.0, &[(None, &cutoff(300.0))]);
    layer_mut(&mut p, cid).stretch = 200.0;
    let k0 = plan(&p, cid).key(0);
    effectcraft_project::audio_pitch::set_preserve_pitch(layer_mut(&mut p, cid), true, || 900_002);
    assert_eq!(plan(&p, cid).key(0), k0);
    // The impulse response layer.
    let ir = [("ir", Value::Enum(conv::IR_LAYER))];
    let (mut p, cid) = comp_with("pa-pp-voice.wav", 3.0, &[(Some(conv::ID), &ir)]);
    let item = p.add_item("pa-pp-room.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage("pa-pp-room.wav", 1.0)));
    let comp = p.comp(cid).unwrap().clone();
    let mut room = build::layer(&mut p, &comp, "Room", LayerSource::Footage { item }, (64, 64), None);
    room.out_point = Tick::from_seconds_f64(0.5);
    room.stretch = 50.0;
    let room_id = room.id;
    p.comp_mut(cid).unwrap().layers.push(room);
    fx_mut(&mut p, cid).prop_mut("irLayer").unwrap().value = Value::Layer(Some(room_id.0));
    let k0 = plan(&p, cid).key(0);
    effectcraft_project::audio_pitch::set_preserve_pitch(&mut p.comp_mut(cid).unwrap().layers[1], true, || 900_003);
    assert_ne!(plan(&p, cid).key(0), k0, "Preserve Pitch on the impulse response layer");
}

/// An export's chunks cover what Preserve Pitch reads past the layer's
/// source span (WSOLA's frames and search, ≈ 40 ms): a stretched Preserve Pitch layer whose Out
/// point plays source up to 10 ms before a chunk seam exports without a strict miss.
#[test]
fn prepare_covers_what_preserve_pitch_reads() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let secs = 40.0;
    let (mut p, cid) = comp_with("pa-pp-export.wav", 2.0 * secs, &[(None, &cutoff(300.0))]);
    let out = Tick::from_seconds_f64(2.0 * (CHUNK_SECONDS as f64 - 0.01));
    {
        let l = layer_mut(&mut p, cid);
        l.stretch = 200.0;
        l.out_point = out;
        effectcraft_project::audio_pitch::set_preserve_pitch(l, true, || 900_004);
    }
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    let s = src(secs);
    let from = out - Tick::from_seconds_f64(0.5);
    prepare(&p, &s, None, &[(cid, from, out)], SR, &mut |_| {}, &|| false).unwrap();
    let before = crate::ai::failures();
    {
        let _strict = strict();
        mix_comp(&p, &s, None, cid, from, SR as usize / 2, SR);
    }
    assert_eq!(crate::ai::failures(), before, "{}", crate::ai::last_failure());
}

/// An export builds the processed chunks of a muted impulse response layer
/// too (its own cached effect): before, the reverb's build waited on chunks nobody asked for and
/// the export stopped ("its input couldn't be processed").
#[test]
fn prepare_builds_a_muted_impulse_response_layers_own_cached_effect() {
    use effectcraft_effects::audio_convreverb as conv;
    let ir = [("ir", Value::Enum(conv::IR_LAYER)), ("mix", Value::Scalar(100.0))];
    let (mut p, cid) = comp_with("pa-aux-cached-voice.wav", 3.0, &[(Some(conv::ID), &ir)]);
    let (room_p, room_cid) = comp_with("pa-aux-cached-room.wav", 3.0, &[(None, &cutoff(500.0))]);
    let mut room = room_p.comp(room_cid).unwrap().layers[0].clone();
    let room_item = p.add_item("pa-aux-cached-room.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage("pa-aux-cached-room.wav", 3.0)));
    room.source = LayerSource::Footage { item: room_item };
    room.id = effectcraft_project::LayerId(p.next_id);
    p.next_id += 1;
    room.out_point = Tick::from_seconds_f64(0.5);
    room.switches.audio = false;
    let room_id = room.id;
    p.comp_mut(cid).unwrap().layers.push(room);
    fx_mut(&mut p, cid).prop_mut("irLayer").unwrap().value = Value::Layer(Some(room_id.0));
    let s = src(3.0);
    let built = prepare(&p, &s, None, &[(cid, Tick::ZERO, Tick::from_seconds_f64(3.0))], SR, &mut |_| {}, &|| false).unwrap();
    assert_eq!(built, 2, "the room's chunk and the reverb's");
}

/// An export's strict scope reaches the chunk threads: a miss in a chunk
/// built there counted no failure and queued a build, and the export wrote the dry sound.
#[test]
fn a_strict_miss_on_the_chunk_threads_counts_a_failure() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (p, cid) = comp_with("pa-strict-pool.wav", 4.0, &[(None, &cutoff(300.0))]);
    let s = src(4.0);
    let before = crate::ai::failures();
    {
        let _strict = strict();
        let _ = super::super::mix_comp_cached(&p, &s, None, cid, Tick::ZERO, 2 * SR as usize, SR, &super::super::AudioChunks::default());
    }
    assert!(crate::ai::failures() > before, "the export's miss counted");
    assert!(!lock(&BOOK).queued.contains(&plan(&p, cid).key(0).0), "and queued nothing");
}

// ---------------------------------------------------------------- the export grid's reach

/// `prepare` over `[from, to)` seconds, then the export's mix of it (one-second blocks through an
/// export chunk cache, under the strict scope): no miss.
fn export_span(p: &Project, s: &dyn FootageSource, cid: ItemId, from: f64, to: f64) {
    let (a, b) = (Tick::from_seconds_f64(from), Tick::from_seconds_f64(to));
    prepare(p, s, None, &[(cid, a, b)], SR, &mut |_| {}, &|| false).unwrap();
    let before = crate::ai::failures();
    {
        let _strict = strict();
        let chunks = super::super::AudioChunks::for_export();
        let (mut i, end) = (a.to_units_floor(i64::from(SR)), b.to_units_floor(i64::from(SR)));
        while i < end {
            let n = (end - i).min(i64::from(SR));
            super::super::mix_comp_cached(p, s, None, cid, sample_tick(i, SR), n as usize, SR, &chunks);
            i += n;
        }
    }
    assert_eq!(crate::ai::failures(), before, "{}", crate::ai::last_failure());
}

/// An export's layer chunk starts up to one export chunk (half the pre-roll, at
/// least 4 s) before a block and is built from the chain's pre-roll before that: with the cached
/// effect then two Limiters (release 1 s: about 18 s of pre-roll, 9 s chunks), an export from 43 s
/// reads the processed sound before 30 s (chunk 0), which the old 12 s margin never prepared
/// (from 42 s it did: Source mode adds a comp frame of reach, 30 s minus a frame is chunk 0).
#[test]
fn prepare_covers_the_export_chunk_grid_of_a_long_chain() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let lim: &[(&str, Value)] = &[("release", Value::Scalar(1000.0))];
    let lim_id = Some(effectcraft_effects::audio_dyn::LIMITER_ID);
    let (p, cid) = comp_with("pa-reach-layer.wav", 60.0, &[(None, &cutoff(300.0)), (lim_id, lim), (lim_id, lim)]);
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    export_span(&p, &src(60.0), cid, 43.0, 60.0);
}

/// The bus levels above a layer add their own reach: a master Limiter (release
/// 1 s) cuts 4.5 s chunks built from 9 s before them, the track bus's EQ 4 s chunks from its
/// pre-roll before them, then the layer's own 4 s chunks. An export from 43 s reads before 30 s.
#[test]
fn prepare_covers_the_export_chunk_grid_of_the_buses_above_a_layer() {
    use effectcraft_project::audio_mix::AudioBus;
    use effectcraft_project::edit_sequence::{ClipMeta, EditLayout, Track};
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut p, cid) = comp_with("pa-reach-bus.wav", 60.0, &[(None, &cutoff(300.0))]);
    {
        let c = p.comp_mut(cid).unwrap();
        c.edit = Some(EditLayout { audio_tracks: vec![Track::new("A1")], ..EditLayout::default() });
        c.layers[0].clip = Some(ClipMeta { audio: Some(0), ..ClipMeta::default() });
    }
    for (key, id, vals) in [
        (AudioBus::Track(0), effectcraft_effects::audio_eq::ID, vec![]),
        (AudioBus::Master, effectcraft_effects::audio_dyn::LIMITER_ID, vec![("release", Value::Scalar(1000.0))]),
    ] {
        let comp = p.comp(cid).unwrap().clone();
        let mut l = build::layer(&mut p, &comp, &key.layer_name(), LayerSource::Null, (64, 64), None);
        l.audio_bus = Some(key);
        l.props.children.push(build::audio(&mut Ids(&mut p.next_id)).into());
        let spec = effectcraft_effects::find(id).unwrap();
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        for (k, v) in vals {
            g.prop_mut(k).unwrap().value = v;
        }
        l.props.sub_mut("effects").unwrap().children.push(g.into());
        p.comp_mut(cid).unwrap().layers.push(l);
    }
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    export_span(&p, &src(60.0), cid, 43.0, 60.0);
}

/// 2344 extra (2340 writer follow-up) — a bus whose Auto Duck listens to a track bus reads
/// that bus's key from before its own chunks (9 s chunks built from 18 s of pre-roll: two
/// Limiters, release 1 s), the key bus's clips summed from the key's own 18 s pre-roll before
/// that, each clip from its own chunks. The voice clip on A1 carries the cached effect. An export
/// from 130 s reads its processed sound before 90 s (chunk 2): without the owner's reach in the
/// margin the prepare starts at chunk 3. Covered already: the key bus is the clip's own track bus,
/// whose level (its chunk, pre-roll and latency) the clip's reach holds.
#[test]
fn prepare_covers_a_track_bus_key_read_before_the_owners_chunks() {
    use effectcraft_project::audio_mix::AudioBus;
    use effectcraft_project::edit_sequence::{ClipMeta, EditLayout, Track};
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut p, cid) = comp_with("pa-reach-trackkey.wav", 150.0, &[(None, &cutoff(300.0))]);
    {
        let c = p.comp_mut(cid).unwrap();
        c.edit = Some(EditLayout { audio_tracks: vec![Track::new("A1"), Track::new("A2")], ..EditLayout::default() });
        c.layers[0].clip = Some(ClipMeta { audio: Some(0), ..ClipMeta::default() });
    }
    let item = footage_item(&mut p, "pa-reach-trackkey-music.wav", 150.0);
    let music = add_layer(&mut p, cid, LayerSource::Footage { item }, 150.0, true);
    p.comp_mut(cid).unwrap().layer_mut(music).unwrap().clip = Some(ClipMeta { audio: Some(1), ..ClipMeta::default() });
    let bus = |p: &mut Project, key: AudioBus| {
        let comp = p.comp(cid).unwrap().clone();
        let mut l = build::layer(p, &comp, &key.layer_name(), LayerSource::Null, (64, 64), None);
        l.audio_bus = Some(key);
        l.props.children.push(build::audio(&mut Ids(&mut p.next_id)).into());
        p.comp_mut(cid).unwrap().layers.push(l);
        p.comp(cid).unwrap().layers.len() - 1
    };
    let (a1, a2) = (bus(&mut p, AudioBus::Track(0)), bus(&mut p, AudioBus::Track(1)));
    let lim: &[(&str, Value)] = &[("release", Value::Scalar(1000.0))];
    let lim_id = effectcraft_effects::audio_dyn::LIMITER_ID;
    for _ in 0..2 {
        push_fx(&mut p, cid, a1, lim_id, lim);
    }
    let key = p.comp(cid).unwrap().layers[a1].id;
    push_fx(&mut p, cid, a2, effectcraft_effects::audio_side::AUTODUCK_ID, &[(effectcraft_effects::audio_side::SIDECHAIN, Value::Layer(Some(key.0)))]);
    for _ in 0..2 {
        push_fx(&mut p, cid, a2, lim_id, lim);
    }
    assert!(super::super::chunks::keyed(&p.comp(cid).unwrap().layers[a2]), "the A2 bus listens to the A1 bus");
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    export_span(&p, &src(150.0), cid, 130.0, 150.0);
}

/// A chunk inside the span builds from the pre-roll at its own start: three
/// Limiters whose release is 10 ms at the span's ends but keyframed to 1 s from 45 s to 52 s
/// (about 27 s of pre-roll there) read the processed sound before 30 s (chunk 0) from a chunk
/// starting before 49 s. The margin measured only at the span's ends (about 12 s) missed it.
#[test]
fn prepare_covers_a_pre_roll_keyframed_up_inside_the_span() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let lim_id = Some(effectcraft_effects::audio_dyn::LIMITER_ID);
    let (mut p, cid) = comp_with("pa-reach-keys.wav", 60.0, &[(None, &cutoff(300.0)), (lim_id, &[]), (lim_id, &[]), (lim_id, &[])]);
    let keys: Vec<Keyframe> = [(43.0, 10.0), (45.0, 1000.0), (52.0, 1000.0), (54.0, 10.0)]
        .iter()
        .map(|(t, v)| Keyframe::new(Tick::from_seconds_f64(*t), Value::Scalar(*v)))
        .collect();
    let fx = layer_mut(&mut p, cid).props.sub_mut("effects").unwrap();
    for c in fx.children.iter_mut().skip(1) {
        if let effectcraft_project::Node::Group(g) = c {
            g.prop_mut("release").unwrap().keys = keys.clone();
        }
    }
    assert_eq!(plan(&p, cid).mode, Mode::Source);
    export_span(&p, &src(60.0), cid, 43.0, 60.0);
}

// ---------------------------------------------------------------- every input keys the entries

/// A footage item of `path`, `secs` long.
fn footage_item(p: &mut Project, path: &str, secs: f64) -> ItemId {
    p.add_item(path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage(path, secs)))
}

/// A layer of `source` added to comp `cid` (in 0, out `secs`, its Audio switch
/// `audio`); its id.
fn add_layer(p: &mut Project, cid: ItemId, source: LayerSource, secs: f64, audio: bool) -> effectcraft_project::LayerId {
    let comp = p.comp(cid).unwrap().clone();
    let mut l = build::layer(p, &comp, "Other", source, (64, 64), None);
    l.out_point = Tick::from_seconds_f64(secs);
    l.switches.audio = audio;
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    id
}

/// Every chunk of comp `cid`'s first layer built and ready; then after `edit` the
/// key has moved and the effect is pending again (`lookup` can't serve the old sound).
fn edit_rekeys(mut p: Project, cid: ItemId, s: &dyn FootageSource, what: &str, edit: impl FnOnce(&mut Project)) {
    build_all(&p, s, cid);
    assert_eq!(status(&p, cid, None, SR, false)[0].state, State::Ready, "{what}: built");
    let k0 = plan(&p, cid).key(0);
    edit(&mut p);
    assert_ne!(plan(&p, cid).key(0), k0, "{what}: the key moves");
    assert_eq!(status(&p, cid, None, SR, false)[0].state, State::Pending, "{what}: pending again");
}

/// A Convolution Reverb whose impulse response layer is a precomp: an edit inside
/// the precomp (its room file swapped) moves the key. Before, the key held only the precomp
/// layer's own fields and the old reverb played on (preview and export).
#[test]
fn an_impulse_response_precomp_keys_the_entries_by_its_sound() {
    use effectcraft_effects::audio_convreverb as conv;
    let ir = [("ir", Value::Enum(conv::IR_LAYER)), ("mix", Value::Scalar(100.0))];
    let (mut p, cid) = comp_with("pa-irc-voice.wav", 3.0, &[(Some(conv::ID), &ir)]);
    let room = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(1.0));
    let inner = p.add_item("Room", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(room.into()));
    let item = footage_item(&mut p, "pa-irc-room.wav", 1.0);
    add_layer(&mut p, inner, LayerSource::Footage { item }, 1.0, true);
    let pre = add_layer(&mut p, cid, LayerSource::Comp { item: inner }, 0.25, false);
    fx_mut(&mut p, cid).prop_mut("irLayer").unwrap().value = Value::Layer(Some(pre.0));
    edit_rekeys(p, cid, &src(3.0), "the room swapped inside the precomp", |p| {
        let other = footage_item(p, "pa-irc-room-2.wav", 1.0);
        p.comp_mut(inner).unwrap().layers[0].source = LayerSource::Footage { item: other };
    });
}

/// An Auto Duck before the cached effect hears its key layer: an edit to the key
/// (its file swapped) moves the key of the Layer-mode entries.
#[test]
fn a_sidechain_key_before_the_cached_effect_keys_the_entries() {
    let duck = effectcraft_effects::audio_side::AUTODUCK_ID;
    let (mut p, cid) = comp_with("pa-key-voice.wav", 3.0, &[(Some(duck), &[]), (None, &cutoff(300.0))]);
    let item = footage_item(&mut p, "pa-key-music.wav", 3.0);
    let key = add_layer(&mut p, cid, LayerSource::Footage { item }, 3.0, true);
    fx_mut(&mut p, cid).prop_mut(effectcraft_effects::audio_side::SIDECHAIN).unwrap().value = Value::Layer(Some(key.0));
    assert_eq!(plan(&p, cid).mode, Mode::Layer);
    edit_rekeys(p, cid, &src(3.0), "the key layer's file swapped", |p| {
        let other = footage_item(p, "pa-key-music-2.wav", 3.0);
        p.comp_mut(cid).unwrap().layers[1].source = LayerSource::Footage { item: other };
    });
}

/// A reversed layer reads its sound one comp frame early, so the comp's frame rate
/// keys its Layer-mode entries; a forward layer's keys hold.
#[test]
fn a_reversed_layer_keys_its_entries_by_the_comp_frame_rate() {
    let mixer: &[(&str, Value)] = &[("leftLevel", Value::Scalar(50.0))];
    let cut = cutoff(300.0);
    let chain = [(Some("ec.audio.stereomixer"), mixer), (None, &cut[..])];
    let (mut fwd, fcid) = comp_with("pa-rev-fwd.wav", 3.0, &chain);
    let k0 = plan(&fwd, fcid).key(0);
    fwd.comp_mut(fcid).unwrap().frame_rate = FrameRate::new(30, 1);
    assert_eq!(plan(&fwd, fcid).key(0), k0, "a forward layer's key holds");
    let (mut p, cid) = comp_with("pa-rev.wav", 3.0, &chain);
    {
        let l = layer_mut(&mut p, cid);
        l.stretch = -100.0;
        l.start_time = Tick::from_seconds_f64(3.0);
    }
    assert_eq!(plan(&p, cid).mode, Mode::Layer);
    edit_rekeys(p, cid, &src(3.0), "the comp's frame rate", |p| p.comp_mut(cid).unwrap().frame_rate = FrameRate::new(30, 1));
}

/// A layer of footage `path` with an Auto Duck keyed to a second layer (its
/// own footage), then the cached test effect (Layer mode).
fn ducked(path: &str) -> (Project, ItemId) {
    let duck = effectcraft_effects::audio_side::AUTODUCK_ID;
    let (mut p, cid) = comp_with(path, 3.0, &[(Some(duck), &[]), (None, &cutoff(300.0))]);
    let item = footage_item(&mut p, &format!("{path}-key.wav"), 3.0);
    let key = add_layer(&mut p, cid, LayerSource::Footage { item }, 3.0, true);
    fx_mut(&mut p, cid).prop_mut(effectcraft_effects::audio_side::SIDECHAIN).unwrap().value = Value::Layer(Some(key.0));
    (p, cid)
}

/// Soloing the ducked layer silences its key (a sidechain hears only a key
/// layer that plays): the key moves. Before, it hashed the key layer's sound as if it played.
#[test]
fn a_key_silenced_by_another_layers_solo_moves_the_key() {
    let (p, cid) = ducked("pa-solo-voice.wav");
    edit_rekeys(p, cid, &src(3.0), "the ducked layer soloed", |p| layer_mut(p, cid).switches.solo = true);
}

/// A sidechain hears its key before the key layer's Audio Levels, and the
/// Effects switch of a key layer without audio effects changes nothing it hears: the key holds.
/// Before, both moved it (the processed effect after the duck ran again).
#[test]
fn a_key_layers_levels_and_effects_switch_hold_the_key() {
    let (mut p, cid) = ducked("pa-lvl-voice.wav");
    let k0 = plan(&p, cid).key(0);
    let k = &mut p.comp_mut(cid).unwrap().layers[1];
    k.props.sub_mut("audio").unwrap().prop_mut("levels").unwrap().value = Value::Vec2([-6.0, -6.0]);
    k.switches.effects = false;
    assert_eq!(plan(&p, cid).key(0), k0);
}

/// Effect `id` with `vals` added to layer `li` of comp `cid`.
fn push_fx(p: &mut Project, cid: ItemId, li: usize, id: &str, vals: &[(&str, Value)]) {
    let spec = effectcraft_effects::find(id).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    for (k, v) in vals {
        g.prop_mut(k).unwrap().value = v.clone();
    }
    p.comp_mut(cid).unwrap().layers[li].props.sub_mut("effects").unwrap().children.push(g.into());
}

/// The key layer's own Convolution Reverb reads an impulse response layer:
/// an edit to that layer moves the ducked layer's key too (the key's reverb is built again, and
/// the ducked entries were built over the old one). Before, only the reverb's own key moved.
#[test]
fn a_key_layers_impulse_response_keys_the_entries() {
    use effectcraft_effects::audio_convreverb as conv;
    let (mut p, cid) = ducked("pa-kir-voice.wav");
    let item = footage_item(&mut p, "pa-kir-room.wav", 1.0);
    let room = add_layer(&mut p, cid, LayerSource::Footage { item }, 0.25, false);
    push_fx(&mut p, cid, 1, conv::ID, &[("ir", Value::Enum(conv::IR_LAYER)), ("irLayer", Value::Layer(Some(room.0)))]);
    edit_rekeys(p, cid, &src(3.0), "the key's room swapped", |p| {
        let other = footage_item(p, "pa-kir-room-2.wav", 1.0);
        p.comp_mut(cid).unwrap().layers[2].source = LayerSource::Footage { item: other };
    });
}

/// An earlier Convolution Reverb on the same layer reads an impulse response
/// layer: an edit to it moves the key of the cached effect after the reverb too (its input).
#[test]
fn an_earlier_reverbs_impulse_response_keys_the_later_entries() {
    use effectcraft_effects::audio_convreverb as conv;
    let ir = [("ir", Value::Enum(conv::IR_LAYER))];
    let (mut p, cid) = comp_with("pa-pir-voice.wav", 3.0, &[(Some(conv::ID), &ir), (None, &cutoff(300.0))]);
    let item = footage_item(&mut p, "pa-pir-room.wav", 1.0);
    let room = add_layer(&mut p, cid, LayerSource::Footage { item }, 0.25, false);
    fx_mut(&mut p, cid).prop_mut("irLayer").unwrap().value = Value::Layer(Some(room.0));
    let later = |p: &Project| plans(p, cid, SR)[1].key(0);
    let k0 = later(&p);
    let other = footage_item(&mut p, "pa-pir-room-2.wav", 1.0);
    p.comp_mut(cid).unwrap().layers[1].source = LayerSource::Footage { item: other };
    assert_ne!(later(&p), k0);
}

// ---------------------------------------------------------------- forwarding

/// `Processed` processes only the plan's own audio read; every other
/// footage method reaches the wrapped source (it answered the trait defaults before).
#[test]
fn processed_forwards_every_method() {
    let (p, cid) = comp_with("pa-forward.wav", 1.0, &[(None, &cutoff(500.0))]);
    let mut pl = plan(&p, cid);
    pl.source = None; // not the plan's read: `call_every_method` asks for item 1 at track 0 too
    let rec = crate::footage_forward::Recorder::default();
    crate::footage_forward::call_every_method(&Processed { inner: &rec, plan: &pl, pair: 0, hits: AtomicU64::new(0) });
    assert!(rec.missed().is_empty(), "not forwarded: {:?}", rec.missed());
}
