//! Cut to Active Speaker's planner on synthetic activity: a cut at each turn, short
//! replies held through, the minimum shot, the wide picture for crosstalk and long silences,
//! bleed ignored by the dominance rule, and the same input giving the same shots.

use effectcraft_captions::silence::HOP;
use effectcraft_cuts::speaker_cut::{Pick, Shot, ShotOpts, bridge, dominant, plan};

fn picks(shots: &[Shot]) -> Vec<(f64, f64, Pick)> {
    shots.iter().map(|s| ((s.start * 100.0).round() / 100.0, (s.end * 100.0).round() / 100.0, s.pick)).collect()
}

use Pick::{Speaker as S, Wide as W};

#[test]
fn each_turn_gets_its_speakers_picture_cut_at_its_first_word() {
    // A talks 0.5-4, B 4.6-9, A 9.3-14 of a 15 s span.
    let act = vec![vec![(0.5, 4.0), (9.3, 14.0)], vec![(4.6, 9.0)]];
    let shots = plan(&act, 0.0, 15.0, &ShotOpts::default());
    // The opening silence takes A's picture, a pause holds the last speaker, the end holds A.
    assert_eq!(picks(&shots), vec![(0.0, 4.6, S(0)), (4.6, 9.3, S(1)), (9.3, 15.0, S(0))]);
}

#[test]
fn a_short_reply_is_held_through() {
    // B's "yeah" (0.6 s) inside A's long turn, then B for real.
    let act = vec![vec![(0.0, 5.0), (5.8, 9.0)], vec![(5.1, 5.7), (9.5, 14.0)]];
    let o = ShotOpts { hold_short: 1.0, ..ShotOpts::default() };
    assert_eq!(picks(&plan(&act, 0.0, 14.0, &o)), vec![(0.0, 9.5, S(0)), (9.5, 14.0, S(1))]);
    // With a shorter hold the reply gets its shot, and the minimum shot still keeps it.
    let o = ShotOpts { hold_short: 0.2, min_shot: 0.5, ..ShotOpts::default() };
    assert_eq!(picks(&plan(&act, 0.0, 14.0, &o)), vec![(0.0, 5.1, S(0)), (5.1, 5.8, S(1)), (5.8, 9.5, S(0)), (9.5, 14.0, S(1))]);
}

#[test]
fn no_shot_is_shorter_than_the_minimum() {
    // B 1.2 s between two A turns: long enough to take a cut, too short a shot.
    let act = vec![vec![(0.0, 4.0), (5.2, 9.0)], vec![(4.0, 5.2)]];
    let o = ShotOpts { hold_short: 1.0, min_shot: 1.5, ..ShotOpts::default() };
    assert_eq!(picks(&plan(&act, 0.0, 9.0, &o)), vec![(0.0, 9.0, S(0))]);
    // A short first shot joins the next one; a short last one joins the one before.
    let act = vec![vec![(0.0, 1.0)], vec![(1.0, 8.0)], vec![(8.0, 9.0)]];
    let o = ShotOpts { hold_short: 0.5, min_shot: 1.5, ..ShotOpts::default() };
    assert_eq!(picks(&plan(&act, 0.0, 9.0, &o)), vec![(0.0, 9.0, S(1))]);
    let shots = plan(&act, 0.0, 9.0, &ShotOpts { min_shot: 0.5, hold_short: 0.5, ..o });
    assert!(shots.iter().all(|s| s.end - s.start >= 0.5 - 1e-9), "{shots:?}");
    assert_eq!(shots.len(), 3);
}

#[test]
fn crosstalk_and_long_silences_go_wide_when_there_is_a_wide_picture() {
    // A 0-4, both 4-6 (crosstalk), B 6-9, silence 9-13, A 13-16.
    let act = vec![vec![(0.0, 6.0), (13.0, 16.0)], vec![(4.0, 9.0)]];
    let o = ShotOpts { wide: true, wide_silence: 3.0, hold_short: 1.0, min_shot: 1.5 };
    assert_eq!(picks(&plan(&act, 0.0, 16.0, &o)), vec![(0.0, 4.0, S(0)), (4.0, 6.0, W), (6.0, 9.0, S(1)), (9.0, 13.0, W), (13.0, 16.0, S(0))]);
    // Without one: crosstalk holds the current speaker, the silence holds B.
    let o = ShotOpts { wide: false, ..o };
    assert_eq!(picks(&plan(&act, 0.0, 16.0, &o)), vec![(0.0, 6.0, S(0)), (6.0, 13.0, S(1)), (13.0, 16.0, S(0))]);
    // Nobody talking at all: one shot.
    assert_eq!(picks(&plan(&[vec![], vec![]], 0.0, 5.0, &o)), vec![(0.0, 5.0, S(0))]);
    assert_eq!(picks(&plan(&[vec![], vec![]], 0.0, 5.0, &ShotOpts { wide: true, ..o })), vec![(0.0, 5.0, W)]);
    assert!(plan(&act, 3.0, 3.0, &o).is_empty());
    assert!(plan(&act, 3.0, f64::NAN, &o).is_empty());
}

#[test]
fn the_same_activity_gives_the_same_shots() {
    let act = vec![vec![(0.2, 2.9), (6.1, 6.5), (8.0, 12.0)], vec![(3.1, 7.9), (12.2, 12.4)], vec![(12.5, 20.0)]];
    let o = ShotOpts { wide: true, ..ShotOpts::default() };
    let a = plan(&act, 0.0, 20.0, &o);
    for _ in 0..5 {
        assert_eq!(plan(&act, 0.0, 20.0, &o), a);
    }
    // The shots cover the span with no gaps.
    assert_eq!(a.first().map(|s| s.start), Some(0.0));
    assert_eq!(a.last().map(|s| s.end), Some(20.0));
    assert!(a.windows(2).all(|w| w[0].end == w[1].start && w[0].pick != w[1].pick), "{a:?}");
}

#[test]
fn bleed_into_the_other_microphone_is_not_talking() {
    // 10 ms windows over 6 s: A's mic -20 dB in 0-3 s (B's mic hears it at -38), B's mic -22 dB
    // in 3-6 s (A's at -40), both loud in 2.5-3 s; the rest -70.
    let n = (6.0 / HOP).round() as usize;
    let at = |k: usize| k as f64 * HOP;
    let a: Vec<f32> = (0..n).map(|k| if at(k) < 3.0 { -20.0 } else { -40.0 }).collect();
    let b: Vec<f32> = (0..n).map(|k| if at(k) >= 2.5 { -22.0 } else { -38.0 }).collect();
    let act = dominant(&[a, b], 10.0, -45.0, 6.0);
    assert_eq!(act.len(), 2);
    let r = |v: &[(f64, f64)]| v.iter().map(|s| ((s.0 * 100.0).round() / 100.0, (s.1 * 100.0).round() / 100.0)).collect::<Vec<_>>();
    // Times are from comp 10 s; the 50 ms smoothing moves each edge by under 30 ms.
    let (ra, rb) = (r(&act[0]), r(&act[1]));
    assert_eq!(ra.len(), 1, "{ra:?}");
    assert!((ra[0].0 - 10.0).abs() < 0.03 && (ra[0].1 - 13.0).abs() < 0.03, "{ra:?}");
    assert_eq!(rb.len(), 1, "{rb:?}");
    assert!((rb[0].0 - 12.5).abs() < 0.03 && (rb[0].1 - 16.0).abs() < 0.03, "{rb:?}");
    // NaN (not measured) is silence; a higher threshold than any voice: nobody talks.
    let none = dominant(&[vec![f32::NAN; 50], vec![-20.0; 50]], 0.0, -10.0, 6.0);
    assert!(none.iter().all(Vec::is_empty), "{none:?}");
}

#[test]
fn bridge_closes_short_pauses_and_drops_clicks() {
    let v = bridge(vec![(3.0, 4.0), (0.0, 1.0), (1.3, 2.0), (6.0, 6.05), (f64::NAN, 1.0), (9.0, 8.0)], 0.5, 0.1);
    assert_eq!(v, vec![(0.0, 2.0), (3.0, 4.0)]);
}

/// The planner sweeps each voice's spans; given unsorted, overlapping spans
/// it still finds who talks where (the same shots as the merged spans).
#[test]
fn unsorted_overlapping_spans_plan_like_merged_ones() {
    let messy = vec![vec![(9.3, 14.0), (0.5, 4.0), (1.0, 2.0), (2.0, 3.5), (10.0, 11.0)], vec![(6.0, 9.0), (4.6, 7.0)]];
    let clean = vec![vec![(0.5, 4.0), (9.3, 14.0)], vec![(4.6, 9.0)]];
    for o in [ShotOpts::default(), ShotOpts { wide: true, hold_short: 0.3, min_shot: 0.3, wide_silence: 0.5 }] {
        assert_eq!(plan(&messy, 0.0, 15.0, &o), plan(&clean, 0.0, 15.0, &o), "{o:?}");
    }
}

/// A voice's levels come only from where its clip plays (each clip now reads
/// only its own windows): measured inside the clip, `NaN` before and after it.
#[test]
fn voice_levels_cover_only_where_the_clip_plays() {
    use effectcraft_cuts::cuts::{begin, fill, sources};
    use effectcraft_cuts::speaker_cut::voice_levels;
    use effectcraft_time::Tick;
    let (p, mut comp, mut l, _) = crate::project_with_layer(64, 36, 10.0, true);
    l.in_point = Tick::from_seconds_f64(2.0);
    l.out_point = Tick::from_seconds_f64(5.0);
    comp.layers.push(l);
    let mut srcs = sources(&p, &comp, &[]);
    assert_eq!(srcs.len(), 1);
    srcs[0].footage.path = "speaker-levels-test.wav".into();
    let _ = begin(&srcs[0]);
    fill(&srcs[0], 0.0, &vec![0.25f32; 8_000 * 10], 8_000);
    let v = voice_levels(&comp, &srcs, 0.0, 10.0);
    assert_eq!(v.len(), 1000);
    let measured: Vec<usize> = (0..v.len()).filter(|k| !v[*k].is_nan()).collect();
    assert_eq!(measured.first(), Some(&200), "from the clip's in point");
    assert_eq!(measured.last(), Some(&499), "to its out point");
    assert_eq!(measured.len(), 300);
    assert!(v[300] > -20.0, "{}", v[300]);
    // A span that starts inside the clip: the windows line up from that start.
    let w = voice_levels(&comp, &srcs, 3.0, 6.0);
    assert_eq!((0..w.len()).filter(|k| !w[*k].is_nan()).count(), 200);
    assert!(w[0] > -20.0 && w[199] > -20.0 && w[200].is_nan());
}
