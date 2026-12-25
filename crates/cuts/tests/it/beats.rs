//! Detect Beats' markers: a grid on a moved, trimmed clip, the every / kind
//! choices, and a re-run that replaces only its own markers inside its clip.

use effectcraft_cuts::beats::{BEAT_LABEL, DOWNBEAT_LABEL, Every, Kind, is_beat_marker, markers, put, put_all};
use effectcraft_effects::beat_grid::Grid;
use effectcraft_project::Marker;
use effectcraft_time::Tick;

/// 120 bpm from source 0.27 s, 16 beats, the first downbeat on beat 1 (beat 0 is a pickup).
fn grid() -> Grid {
    Grid { bpm: 120.0, beats: (0..16).map(|k| 0.27 + 0.5 * f64::from(k)).collect(), phase: 1, beats_per_bar: 4, steady: true }
}

fn secs(ms: &[Marker]) -> Vec<f64> {
    ms.iter().map(|m| (m.time.seconds() * 1000.0).round() / 1000.0).collect()
}

#[test]
fn markers_sit_where_the_clip_plays_the_beats() {
    // A 10 s comp at 10 fps; the clip starts at comp 2 s and is trimmed to comp 2.5..6 s.
    let (_p, comp, mut l, _) = crate::project_with_layer(64, 36, 10.0, true);
    l.start_time = Tick::from_seconds_f64(2.0);
    l.in_point = Tick::from_seconds_f64(2.5);
    l.out_point = Tick::from_seconds_f64(6.0);
    let g = grid();
    let all = markers(&g, &comp, &l, Every::Beats(1), Kind::Both);
    // Source 0.77 + 0.5 k → comp 2.77 + 0.5 k, snapped to 0.1 s, before 6 s.
    assert_eq!(secs(&all), vec![2.8, 3.3, 3.8, 4.3, 4.8, 5.3, 5.8]);
    assert_eq!(all[0].comment, "Bar 1");
    assert_eq!(all[0].label, DOWNBEAT_LABEL);
    assert_eq!(all[1].comment, "Beat 1.2");
    assert_eq!(all[1].label, BEAT_LABEL);
    assert_eq!(all[4].comment, "Bar 2");
    assert!(all.iter().all(is_beat_marker));
    let downs = markers(&g, &comp, &l, Every::Beats(1), Kind::Downbeats);
    assert_eq!(secs(&downs), vec![2.8, 4.8]);
    assert!(downs.iter().all(|m| m.label == DOWNBEAT_LABEL));
    let halves = markers(&g, &comp, &l, Every::Beats(2), Kind::Both);
    assert_eq!(secs(&halves), vec![2.8, 3.8, 4.8, 5.8], "beats 1 and 3 of each bar");
    assert_eq!(secs(&markers(&g, &comp, &l, Every::Bar, Kind::Both)), vec![2.8, 4.8]);
    let plain = markers(&g, &comp, &l, Every::Beats(1), Kind::Beats);
    assert!(plain.iter().all(|m| m.label == BEAT_LABEL), "beats only: one label");
    assert_eq!(plain[0].comment, "Beat 1.1");
}

#[test]
fn the_pickup_is_bar_zero() {
    let (_p, comp, l, _) = crate::project_with_layer(64, 36, 10.0, true);
    let all = markers(&grid(), &comp, &l, Every::Beats(1), Kind::Both);
    assert_eq!(all[0].comment, "Beat 0.4", "the beat before the first downbeat");
    assert_eq!(all[1].comment, "Bar 1");
}

#[test]
fn only_its_own_markers_are_beat_markers() {
    let m = |c: &str| Marker { comment: c.into(), label: own_label(c), ..Default::default() };
    for c in ["Bar 1", "Bar 120", "Beat 0.4", "Beat 12.3"] {
        assert!(is_beat_marker(&m(c)), "{c}");
    }
    for c in ["", "Bar", "Bar one", "Bar 1 chorus", "Beat 3", "Beat .2", "Beat 1.", "Chorus", "Beat 1.2x", "bar 1"] {
        assert!(!is_beat_marker(&m(c)), "{c}");
    }
}

#[test]
fn a_rerun_replaces_only_its_own_markers_in_its_clip() {
    let at = |s: f64, c: &str| Marker { time: Tick::from_seconds_f64(s), comment: c.into(), label: own_label(c), ..Default::default() };
    let mut ms = vec![at(1.0, "Chorus"), at(1.5, "Bar 1"), at(2.0, "Beat 1.2"), at(9.0, "Bar 1")];
    let new = vec![at(1.5, "Bar 1"), at(2.0, "Beat 1.2"), at(2.5, "Beat 1.3")];
    let (added, removed) = put(&mut ms, (Tick::from_seconds_f64(1.0), Tick::from_seconds_f64(5.0)), new.clone(), true);
    assert_eq!((added, removed), (3, 2));
    assert_eq!(secs(&ms), vec![1.0, 1.5, 2.0, 2.5, 9.0], "the other clip's beat at 9 s and the user's Chorus stay");
    // Without replace, beats already there aren't doubled.
    let (added, removed) = put(&mut ms, (Tick::ZERO, Tick::from_seconds_f64(5.0)), new, false);
    assert_eq!((added, removed), (0, 0));
    assert_eq!(ms.len(), 5);
}

/// The label Detect Beats gives a marker with comment `c`.
fn own_label(c: &str) -> effectcraft_color::Label {
    if c.starts_with("Bar ") { DOWNBEAT_LABEL } else { BEAT_LABEL }
}

/// The user's own "Bar 3" / "Beat 1.2" (the marker dialog's default Red, or with a
/// duration, a chapter, protection) aren't Detect Beats' markers, so a re-run never deletes them.
#[test]
fn the_users_bar_and_beat_markers_are_not_beat_markers() {
    let user = |c: &str| Marker { comment: c.into(), ..Default::default() };
    assert!(!is_beat_marker(&user("Bar 3")), "Red, the default label");
    assert!(!is_beat_marker(&user("Beat 1.2")));
    assert!(!is_beat_marker(&Marker { label: BEAT_LABEL, ..user("Bar 3") }), "a Bar in the beat colour");
    for edited in [
        Marker { duration: Tick::from_seconds_f64(1.0), ..user("Bar 3") },
        Marker { chapter: "Verse".into(), ..user("Bar 3") },
        Marker { protected: true, ..user("Bar 3") },
        Marker { url: "x".into(), ..user("Bar 3") },
    ] {
        assert!(!is_beat_marker(&Marker { label: DOWNBEAT_LABEL, ..edited.clone() }), "{edited:?}");
    }
    let at = |s: f64, c: &str| Marker { time: Tick::from_seconds_f64(s), comment: c.into(), ..Default::default() };
    let mut ms = vec![at(1.5, "Bar 3"), at(2.0, "Beat 1.2")];
    let new = vec![Marker { label: DOWNBEAT_LABEL, ..at(2.5, "Bar 1") }];
    assert_eq!(put(&mut ms, (Tick::ZERO, Tick::from_seconds_f64(5.0)), new, true), (1, 0));
    assert_eq!(secs(&ms), vec![1.5, 2.0, 2.5], "the user's markers stay");
}

/// Two overlapping clips in one run (a crossfade): the second clip's replace keeps
/// the first clip's new markers in the overlap.
#[test]
fn overlapping_clips_keep_each_others_markers() {
    let at = |s: f64, c: &str| Marker { time: Tick::from_seconds_f64(s), comment: c.into(), label: own_label(c), ..Default::default() };
    let span = |a: f64, b: f64| (Tick::from_seconds_f64(a), Tick::from_seconds_f64(b));
    let mut ms = vec![at(0.5, "Bar 9"), at(7.0, "Bar 9")];
    let a = vec![at(1.0, "Bar 1"), at(2.0, "Beat 1.2"), at(3.0, "Beat 1.3")];
    let b = vec![at(2.5, "Bar 1"), at(3.5, "Beat 1.2"), at(4.5, "Beat 1.3")];
    let (added, removed) = put_all(&mut ms, vec![(span(1.0, 4.0), a), (span(2.5, 6.0), b)], true);
    assert_eq!((added, removed), (6, 0));
    assert_eq!(secs(&ms), vec![0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.5, 7.0]);
    // A re-run replaces both clips' markers and nothing outside them.
    let a = vec![at(1.0, "Bar 1")];
    let b = vec![at(2.5, "Bar 1")];
    assert_eq!(put_all(&mut ms, vec![(span(1.0, 4.0), a), (span(2.5, 6.0), b)], true), (2, 6));
    assert_eq!(secs(&ms), vec![0.5, 1.0, 2.5, 7.0]);
}
