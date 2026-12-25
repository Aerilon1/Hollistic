//! audio-driven effects follow what is heard:
//! Pin Field's audio rows on a stretched effect layer, outside a trimmed audio layer's in / out
//! points and along a Time Remap, and the `AudioSource` / `RemapGrid` mappings themselves. Jolt's
//! hits are in `jolt_onsets.rs`; the mixer parity of the host's mapping is in `effectcraft-render`
//! (`tests_audio_follow.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_effects::audio_feat::{AudioSource, RemapGrid};
use effectcraft_effects::pinfield::{self as pf, ID, Settings};
use effectcraft_effects::{EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_keyframe::Value;

const AUDIO: u64 = 7;

/// A full-scale 1 kHz tone from source 1 s to 2 s (silence around it) on layer [`AUDIO`], whose
/// comp-to-source mapping and playback are `src`; the effect's own layer runs at `own`.
struct Host {
    src: AudioSource,
    own: (f64, f64),
    burst: [f64; 2],
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if id != AUDIO {
            return None;
        }
        let first = ((start - self.src.to_source.0) * self.src.to_source.1 * f64::from(rate)).floor() as i64;
        let (a, b) = (self.burst[0], self.burst[1]);
        Some(
            (first..first + frames as i64)
                .flat_map(|k| {
                    let t = k as f64 / f64::from(rate);
                    let v = if (a..b).contains(&t) { (0.8 * (std::f64::consts::TAU * 1000.0 * t).sin()) as f32 } else { 0.0 };
                    [v, v]
                })
                .collect(),
        )
    }
    fn audio_source(&self, id: u64) -> Option<AudioSource> {
        (id == AUDIO).then(|| self.src.clone())
    }
    fn comp_time_of(&self, layer_time: f64) -> Option<f64> {
        Some(self.own.0 + layer_time * self.own.1)
    }
}

fn host(src: AudioSource, own: (f64, f64), burst: [f64; 2]) -> Host {
    Host { src, own, burst }
}

fn plain(file: u128, plays: [f64; 2]) -> AudioSource {
    AudioSource::affine(file, 0, (0.0, 1.0), plays)
}

/// Pin Field's audio levels (one per travel row, front row first) at layer time `t`, with Travel
/// over 1 s in 20 rows.
fn levels(h: &Host, t: f64) -> Vec<f32> {
    let size = [64.0, 36.0];
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in [
        ("mapTo", Value::Enum(pf::MAP_AUDIO_LUMA)),
        ("audioLayer", Value::Layer(Some(AUDIO))),
        ("columns", Value::Scalar(8.0)),
        ("rows", Value::Scalar(20.0)),
        ("travel", Value::Bool(true)),
        ("travelSeconds", Value::Scalar(1.0)),
    ] {
        p.values.insert(k.to_string(), v);
    }
    let env = EffectEnv { host: Some(h), comp_time: h.own.0 + t * h.own.1, frame_rate: 30.0, ..Default::default() };
    let c = EffectCtx { params: &p, time: t, layer_size: size, seed: 11, adjustment: false, env };
    let s = Settings::new(&c);
    pf::audio_rows(&c, &s).expect("the host's sound is read").levels
}

#[test]
fn pin_field_rows_on_a_stretched_layer_read_the_comp_times_they_stand_for() {
    // The effect's layer starts at comp 0 and runs at 200 %: layer time t is comp 2t. The burst
    // sounds in comp 1..2 s. At layer time 0.8 (comp 1.6 s) travel row k (layer time 0.8 - k / 20)
    // stands for comp 1.6 - k / 10: inside the burst for rows 0 ..= 6, before it from row 7 on
    // (read 1:1 the rows would stand for comp 1.6 - k / 20, in the burst down to row 12).
    let h = host(plain(0x3276_1001, [f64::NEG_INFINITY, f64::INFINITY]), (0.0, 2.0), [1.0, 2.0]);
    let l = levels(&h, 0.8);
    assert!(l[..=5].iter().all(|v| *v > 0.4), "rows 0 ..= 5 are in the burst: {l:?}");
    assert!(l[8..].iter().all(|v| *v < 0.01), "rows 8.. are before it: {l:?}");
}

#[test]
fn pin_field_rows_are_quiet_outside_the_audio_layers_in_and_out_points() {
    // The tone sounds all along, the audio layer is heard in comp 2.5 .. 4 s
    // only. At comp 3 s travel row k is comp 3 - k / 20: heard for rows 0 ..= 10, trimmed away after.
    let h = host(plain(0x3276_1002, [2.5, 4.0]), (0.0, 1.0), [0.0, 100.0]);
    let l = levels(&h, 3.0);
    assert!(l[..=9].iter().all(|v| *v > 0.4), "heard rows: {l:?}");
    assert!(l[12..].iter().all(|v| *v == 0.0), "rows before the in point: {l:?}");
    // From the out point too.
    let l = levels(&h, 4.2);
    assert!(l[..3].iter().all(|v| *v == 0.0), "rows from the out point: {l:?}");
    assert!(l[5..14].iter().all(|v| *v > 0.4), "rows between: {l:?}");
}

#[test]
fn pin_field_rows_follow_a_time_remap_and_are_quiet_in_its_hold() {
    // Comp 0..4 plays source 0..2 at half speed, comp 4..6 holds, 6..10
    // plays source 2..6. The burst is source 1..2 s: comp 2..4 s. At comp 5 s (the hold) every
    // row from 4 s on is quiet, rows in comp 2..4 are loud.
    let grid = RemapGrid::new(vec![(0.0, 0.0), (4.0, 2.0), (6.0, 2.0), (10.0, 6.0)]).unwrap();
    let src = AudioSource { remap: Some(Arc::new(grid)), ..plain(0x3276_1003, [f64::NEG_INFINITY, f64::INFINITY]) };
    let h = host(src, (0.0, 1.0), [1.0, 2.0]);
    let l = levels(&h, 5.0);
    assert!(l[..10].iter().all(|v| *v == 0.0), "rows in the hold (comp 4.5 ..= 5): {l:?}");
    let l = levels(&h, 3.9);
    assert!(l[0] > 0.4 && l[5] > 0.4, "rows inside the burst (comp 3.9, 3.65): {l:?}");
}

#[test]
fn the_remap_grid_maps_both_ways_and_is_silent_where_it_holds_or_runs_backwards() {
    // Half speed, a hold, backwards, then a jump, then normal speed.
    let g = RemapGrid::new(vec![(0.0, 0.0), (2.0, 1.0), (3.0, 1.0), (4.0, 0.5), (5.0, 200.0), (6.0, 201.0)]).unwrap();
    assert!((g.source_time(1.0) - 0.5).abs() < 1e-12 && (g.source_time(5.5) - 200.5).abs() < 1e-12);
    assert!((g.source_time(-1.0)).abs() < 1e-12 && (g.source_time(9.0) - 201.0).abs() < 1e-12, "the end values outside the grid");
    assert!(g.plays_at(1.0) && g.plays_at(5.5), "the half-speed and the normal segments sound");
    assert!(!g.plays_at(2.5) && !g.plays_at(3.5) && !g.plays_at(4.5), "hold, backwards and jump are silent");
    assert!(!g.plays_at(-0.1) && !g.plays_at(6.0), "outside the grid is silent");
    assert_eq!(g.comp_times(0.5), vec![1.0]);
    assert_eq!(g.comp_times(200.5), vec![5.5]);
    assert!(g.comp_times(100.0).is_empty(), "a jumped-over source time is never heard");
    assert_eq!(g.hull(0.5, 1.5), Some([0.25, 0.75]));
    assert_eq!(g.hull(2.2, 3.8), None, "nothing sounds in the hold and the backward run");
    assert!(RemapGrid::new(vec![(0.0, 0.0)]).is_none() && RemapGrid::new(vec![(1.0, 0.0), (0.5, 1.0)]).is_none());
}

#[test]
fn a_remap_that_replays_a_stretch_hears_it_each_time() {
    // Source 0..2 over comp 0..2, a jump back, source 1..3 over comp 3..5: source 1.5 sounds at
    // comp 1.5 and at comp 3.5.
    let g = RemapGrid::new(vec![(0.0, 0.0), (2.0, 2.0), (2.5, 1.0), (3.0, 1.0), (5.0, 3.0)]).unwrap();
    let c = g.comp_times(1.5);
    assert_eq!(c.len(), 2, "{c:?}");
    assert!((c[0] - 1.5).abs() < 1e-12 && (c[1] - 3.5).abs() < 1e-12, "{c:?}");
    let src = AudioSource { remap: Some(Arc::new(g)), ..plain(0x3276_1004, [0.0, 4.0]) };
    assert_eq!(src.heard_times(1.5, 0.0, 10.0).len(), 2);
    assert_eq!(src.heard_times(1.5, 2.0, 10.0).len(), 1, "only the replay in the window");
    assert!(src.heard_times(1.5, 0.0, 10.0).iter().all(|c| src.plays_at(*c)));
}

#[test]
fn a_reversed_layer_is_read_one_frame_earlier_but_addressed_exactly() {
    let mut src = AudioSource::affine(1, 0, (6.0, -1.0), [0.0, 6.0]);
    let at = |s: &AudioSource, c: f64| s.source_time(c);
    assert!((at(&src, 2.0) - 4.0).abs() < 1e-12);
    src.back = 1.0 / 30.0;
    assert!((at(&src, 2.0) - (4.0 + 1.0 / 30.0)).abs() < 1e-12, "heard one frame earlier in the comp");
    // The comp time a source time is heard, and the comp time its samples are fetched at.
    assert!((src.comp_time(4.0) - (2.0 + 1.0 / 30.0)).abs() < 1e-12);
    assert!((src.fetch_comp_time(4.0) - 2.0).abs() < 1e-12, "addressing ignores the offset");
}

#[test]
fn remap_spans_leave_out_what_a_jump_skips_and_merge_a_replay() {
    // A jump from source 1 to 100 and a replay of source 0.5..1.5.
    let g = RemapGrid::new(vec![(0.0, 0.0), (1.0, 1.0), (1.001, 100.0), (2.0, 101.0), (2.001, 0.5), (3.0, 1.5)]).unwrap();
    let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6;
    let s = g.spans(0.5, 1.5);
    assert!(s.len() == 2 && close(s[0], [0.5, 1.0]) && close(s[1], [100.0, 100.0 + 0.499 / 0.999]), "{s:?}");
    let s = g.spans(0.0, 3.0);
    assert!(s.len() == 2 && close(s[0], [0.0, 1.5]) && close(s[1], [100.0, 101.0]), "the replay overlaps: one span: {s:?}");
    assert!(g.spans(5.0, 6.0).is_empty() && g.spans(-2.0, -1.0).is_empty());
    let src = AudioSource { remap: Some(Arc::new(g)), ..plain(0x3276_1005, [0.0, 3.0]) };
    assert_eq!(src.source_spans(0.0, 3.0).len(), 2);
    assert_eq!(plain(1, [0.0, 1.0]).source_spans(0.25, 0.5), vec![[0.25, 0.5]], "no remap: the plain span");
}

// ---------------------------------------------------------------- smoothed features start where the sound is heard

#[test]
fn heard_from_is_where_the_run_of_sound_under_a_time_began() {
    // Plain layer, heard from comp 2: the run began at its in point (source 2).
    // reversed: at the in point's source time too (source 3.04, one frame early), which is
    // *after* the source time it plays later (it was no bound at all).
    let plain = plain(0x3374_0001, [2.0, 5.0]);
    assert_eq!(plain.heard_from(3.0), 2.0);
    let reversed = AudioSource { back: 0.04, to_source: (5.0, -1.0), ..plain.clone() };
    assert!((reversed.heard_from(3.0) - 3.04).abs() < 1e-12, "{}", reversed.heard_from(3.0));
    // A hold, a jump and a replay: the run under a time began after the silent segment before it.
    let g = RemapGrid::new(vec![(0.0, 0.0), (1.0, 1.0), (2.0, 1.0), (3.0, 2.0), (3.01, 50.0), (5.0, 52.0), (5.5, 51.0), (6.5, 52.0)]).unwrap();
    let src = AudioSource { remap: Some(Arc::new(g)), ..self::plain(0x3374_0002, [0.0, 7.0]) };
    assert_eq!(src.heard_from(0.5), 0.0, "the first run began at the in point");
    assert_eq!(src.heard_from(2.5), 1.0, "after the hold, the run began where it ended");
    assert_eq!(src.heard_from(4.0), 50.0, "after the jump, at the jump's target");
    assert_eq!(src.heard_from(6.0), 51.0, "a replay after a backward run, at its start");
    assert_eq!(src.heard_from(1.5), f64::NEG_INFINITY, "nothing is heard in the hold");
    // A run that began long ago is no bound at all (further back than a follower looks).
    let long = RemapGrid::new((0..=100).map(|k| (f64::from(k) * 0.5, f64::from(k) * 0.5)).collect()).unwrap();
    let src = AudioSource { remap: Some(Arc::new(long)), ..self::plain(0x3374_0003, [0.0, 50.0]) };
    assert_eq!(src.heard_from(1.0), 0.0);
    assert_eq!(src.heard_from(40.0), f64::NEG_INFINITY);
    // A grid that covers only part of the layer doesn't know where a run reaching its edge began.
    let pts = vec![(10.0, 10.0), (11.0, 11.0), (12.0, 12.0)];
    let open = AudioSource { remap: Some(Arc::new(RemapGrid::windowed(pts.clone(), true).unwrap())), ..self::plain(0x3374_0004, [0.0, 50.0]) };
    assert_eq!(open.heard_from(11.5), f64::NEG_INFINITY);
    let closed = AudioSource { remap: Some(Arc::new(RemapGrid::windowed(pts, false).unwrap())), ..self::plain(0x3374_0005, [0.0, 50.0]) };
    assert_eq!(closed.heard_from(11.5), 10.0);
}

#[test]
fn windowed_grids_number_a_replay_by_where_it_is_not_by_the_window() {
    // The same hit heard twice (a replay): with a window that doesn't see the first play, the
    // second still gets its own number, and the same one whatever the window.
    let pts = vec![(0.0, 0.0), (1.0, 1.0), (1.5, 0.5), (2.5, 1.5)];
    let src = AudioSource { remap: Some(Arc::new(RemapGrid::windowed(pts, false).unwrap())), ..plain(0x3374_0006, [0.0, 3.0]) };
    let wide = src.heard(0.75, 0.0, 3.0);
    let narrow = src.heard(0.75, 1.5, 3.0);
    assert_eq!(wide.len(), 2);
    assert_eq!(narrow.len(), 1);
    assert_eq!(narrow[0], wide[1], "the replay keeps its number as the window moves");
    assert_ne!(wide[0].0, wide[1].0);
}

#[test]
fn pin_field_level_just_after_the_in_point_is_the_attack_from_silence() {
    // The tone sounds all along but the layer is heard from comp 2.5: the
    // follower starts from silence there, not from the trimmed-away sound.
    let h = host(plain(0x3374_1001, [2.5, 4.0]), (0.0, 1.0), [0.0, 100.0]);
    assert!(levels(&h, 2.5)[0] < 0.05, "at the in point: {}", levels(&h, 2.5)[0]);
    assert!(levels(&h, 2.5005)[0] < levels(&h, 2.52)[0] && levels(&h, 2.52)[0] > 0.9, "the level attacks from there");
    assert!(levels(&h, 3.2)[0] > 0.9, "steady further on");
}

#[test]
fn pin_field_level_after_a_remap_jump_is_a_fresh_start_at_the_target() {
    // Comp 0..1 plays source 0..1, a jump at 1.0 to source 50, then on. The
    // tone is source 49..60: before the jump's target the source is silent for the layer (the jump
    // is never heard), and just after the jump the level attacks from silence.
    let grid = RemapGrid::new(vec![(0.0, 0.0), (1.0, 1.0), (1.01, 50.0), (3.0, 52.0)]).unwrap();
    let src = AudioSource { remap: Some(Arc::new(grid)), ..plain(0x3374_1002, [f64::NEG_INFINITY, f64::INFINITY]) };
    let h = host(src, (0.0, 1.0), [49.0, 60.0]);
    assert!(levels(&h, 1.01)[0] < 0.05, "at the jump's target: {}", levels(&h, 1.01)[0]);
    assert!(levels(&h, 1.5)[0] > 0.9, "settled half a second on");
}

#[test]
fn windowed_grids_number_replays_before_comp_zero_apart() {
    // A windowed grid numbered every replay before comp 0 (a layer that
    // starts before the comp, Jolt's look-back at its start) 1, so two plays of one hit there
    // were one event id.
    let pts = vec![(-3.0, 0.0), (-2.0, 1.0), (-1.5, 0.5), (-0.5, 1.5)];
    let src = AudioSource { remap: Some(Arc::new(RemapGrid::windowed(pts, false).unwrap())), ..plain(0x3374_0007, [-3.0, 3.0]) };
    let both = src.heard(0.75, -3.0, 0.0);
    assert_eq!(both.len(), 2);
    assert_ne!(both[0].0, both[1].0, "{both:?}");
}

// ---------------------------------------------------------------- a reversed layer's follower runs backwards

#[test]
fn pin_field_level_on_a_reversed_layer_follows_the_sound_in_the_order_it_is_heard() {
    // Reversed (source = 5 − comp): the burst (source 1 .. 2 s) is heard
    // in comp 3 .. 4 s from its end to its start. The follower ran forwards along the source, so
    // its level carried sound heard *after* the frame and released at the wrong end.
    let rev = |file: u128, plays: [f64; 2]| AudioSource { to_source: (5.0, -1.0), ..plain(file, plays) };
    let h = host(rev(0x3384_1001, [0.0, 5.0]), (0.0, 1.0), [1.0, 2.0]);
    let at = |t: f64| levels(&h, t)[0];
    assert!(at(2.95) < 0.05, "50 ms before the burst is heard (source 2.05): {}", at(2.95));
    assert!(at(3.0005) < at(3.02) && at(3.2) > 0.9, "the attack where it begins to be heard: {} {}", at(3.0005), at(3.2));
    assert!(at(4.05) > 0.4, "the release after it is heard (source 0.95): {}", at(4.05));
    assert!(at(4.8) < at(4.05), "and it fades: {}", at(4.8));
    // Trimmed to be heard from comp 3.5 (source 1.5, inside the burst): the attack from silence.
    let h = host(rev(0x3384_1002, [3.5, 5.0]), (0.0, 1.0), [1.0, 2.0]);
    let at = |t: f64| levels(&h, t)[0];
    assert!(at(3.5) < 0.05, "at the in point: {}", at(3.5));
    assert!(at(3.5005) < at(3.52) && at(3.52) > 0.9, "the level attacks from there: {} {}", at(3.5005), at(3.52));
}
