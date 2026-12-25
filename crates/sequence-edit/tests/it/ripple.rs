use std::collections::{HashMap, HashSet};

use effectcraft_project::edit_sequence::RippleMode;
use effectcraft_sequence_edit::{Edge, ripple_close, ripple_shift};

use crate::{fixture, secs};

#[test]
fn a_track_ripple_closes_the_gap_on_its_own_track_only() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    let after = fx.clip(6.0, 9.0, 0, false, None);
    let other = fx.clip(6.0, 9.0, 1, false, None);
    // The span [4, 6) was cut from video track 0 only.
    let cuts = HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]);
    let cid = fx.cid;
    ripple_close(fx.p.comp_mut(cid).expect("comp"), RippleMode::Track, &cuts, &HashSet::new());
    assert_eq!(fx.span(a), (0.0, 4.0));
    assert_eq!(fx.span(after), (4.0, 7.0), "the clip after the cut closes up");
    assert_eq!(fx.span(other), (6.0, 9.0), "a track without cuts stays");
}

#[test]
fn ripple_off_moves_nothing_and_all_tracks_close_together() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    let b = fx.clip(6.0, 9.0, 0, false, None);
    let c = fx.clip(6.0, 9.0, 1, false, None);
    let cuts = HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]);
    let cid = fx.cid;
    ripple_close(fx.p.comp_mut(cid).expect("comp"), RippleMode::Off, &cuts, &HashSet::new());
    assert_eq!(fx.span(b), (6.0, 9.0));
    ripple_close(fx.p.comp_mut(cid).expect("comp"), RippleMode::All, &cuts, &HashSet::new());
    assert_eq!(fx.span(a), (0.0, 4.0));
    assert_eq!(fx.span(b), (4.0, 7.0));
    assert_eq!(fx.span(c), (4.0, 7.0), "every track closes up with Ripple All");
}

#[test]
fn a_locked_clip_stays_where_a_ripple_leaves_it() {
    let mut fx = fixture();
    let b = fx.clip(6.0, 9.0, 0, false, None);
    fx.lock(b);
    let cuts = HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]);
    let cid = fx.cid;
    ripple_close(fx.p.comp_mut(cid).expect("comp"), RippleMode::Track, &cuts, &HashSet::new());
    assert_eq!(fx.span(b), (6.0, 9.0));
}

#[test]
fn ripple_shift_pushes_the_clips_after_an_edit_on_its_tracks() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    let b = fx.clip(4.0, 6.0, 0, false, None);
    let c = fx.clip(4.0, 6.0, 1, false, None);
    let edge = Edge { lanes: vec![(false, 0)], t0: secs(4.0), after_in: secs(0.0) };
    let cid = fx.cid;
    ripple_shift(fx.p.comp_mut(cid).expect("comp"), RippleMode::Track, std::slice::from_ref(&edge), secs(2.0), &HashSet::from([a]));
    assert_eq!(fx.span(a), (0.0, 4.0));
    assert_eq!(fx.span(b), (6.0, 8.0));
    assert_eq!(fx.span(c), (4.0, 6.0), "another track doesn't ripple");
}

/// A sound-only clip of `[a, b)` on audio lane `lane` (`link` joins it).
fn sound(fx: &mut crate::Fx, a: f64, b: f64, lane: u16, link: Option<u64>) -> effectcraft_project::LayerId {
    let id = fx.clip(a, b, lane, true, link);
    if let Some(m) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(id)).and_then(|l| l.clip.as_mut()) {
        m.video = None;
    }
    id
}

/// `A` (picture + sound, group 1) 0-1, `B` (picture) 1-2, `C` (picture +
/// sound, group 2) 2-3, and an ungrouped leftover sound piece ending at `piece_end` under `B`.
/// The shifts `clip_transition` builds for a 0.5 s dissolve on `B`.
fn dissolve_layout(piece_end: f64) -> (crate::Fx, HashMap<effectcraft_project::LayerId, effectcraft_time::Tick>, HashSet<effectcraft_project::LayerId>) {
    let mut fx = fixture();
    let a = fx.clip(0.0, 1.0, 0, false, Some(1));
    let a_snd = sound(&mut fx, 0.0, 1.0, 0, Some(1));
    sound(&mut fx, 1.0, piece_end, 0, None);
    let b = fx.clip(1.0, 2.0, 0, false, None);
    let c = fx.clip(2.0, 3.0, 0, false, Some(2));
    sound(&mut fx, 2.0, 3.0, 0, Some(2));
    let shifts = HashMap::from([(b, secs(-0.5)), (c, secs(-0.5))]);
    (fx, shifts, HashSet::from([a, a_snd]))
}

#[test]
fn followable_shift_is_the_largest_left_move_every_group_follows() {
    use effectcraft_sequence_edit::followable_shift;
    use effectcraft_time::{FrameRate, Tick};
    let fr = FrameRate::FPS_30;
    // Room for the whole move: unchanged, and a push right is never probed.
    let (fx, shifts, ab) = dissolve_layout(1.25);
    assert_eq!(followable_shift(fx.comp(), &shifts, secs(-0.5), &ab, &ab, fr, secs(1.0)), secs(-0.5));
    assert_eq!(followable_shift(fx.comp(), &shifts, secs(0.5), &ab, &ab, fr, secs(1.0)), secs(0.5));
    // The piece ends 0.25 s before C's sound: C's group follows 0.25 s; B's new in (0.75 s) is
    // between frames, so the move is rounded to 7 frames.
    let (fx, shifts, ab) = dissolve_layout(1.75);
    let got = followable_shift(fx.comp(), &shifts, secs(-0.5), &ab, &ab, fr, secs(1.0));
    assert_eq!(got, Tick::ZERO - fr.tick_of(7));
    let mut t = fx.comp().clone();
    let probe: HashMap<_, _> = shifts.keys().map(|k| (*k, got)).collect();
    effectcraft_sequence_edit::apply_shifts_over(&mut t, &probe, &ab, &ab);
    for l in &fx.comp().layers {
        let moved = t.layer(l.id).map(|n| n.in_point - l.in_point);
        if shifts.contains_key(&l.id) || l.clip.as_ref().and_then(|m| m.link) == Some(2) {
            assert_eq!(moved, Some(got), "every later clip follows by the same amount");
        }
    }
    // The piece ends at C's sound: nothing can follow.
    let (fx, shifts, ab) = dissolve_layout(2.0);
    assert_eq!(followable_shift(fx.comp(), &shifts, secs(-0.5), &ab, &ab, fr, secs(1.0)), Tick::ZERO);
}

/// A locked clip that would have to follow a left move stays, so nothing
/// moves, and `locked_follower` names it.
#[test]
fn a_locked_follower_leaves_no_room_and_is_named() {
    use effectcraft_sequence_edit::{followable_shift, locked_follower};
    use effectcraft_time::{FrameRate, Tick};
    let fr = FrameRate::FPS_30;
    let (mut fx, shifts, ab) = dissolve_layout(1.25);
    assert_eq!(locked_follower(fx.comp(), &shifts, &ab), None);
    let c_sound = fx.comp().layers.iter().find(|l| l.clip.as_ref().is_some_and(|m| m.link == Some(2) && m.video.is_none())).map(|l| l.id).expect("C's sound");
    fx.lock(c_sound);
    assert_eq!(followable_shift(fx.comp(), &shifts, secs(-0.5), &ab, &ab, fr, secs(1.0)), Tick::ZERO, "a locked part of a later group");
    assert_eq!(locked_follower(fx.comp(), &shifts, &ab), Some(fx.name(c_sound)));
    // A locked later clip of `shifts` itself (unlinked).
    let (mut fx, shifts, ab) = dissolve_layout(1.25);
    let last = fx.clip(3.0, 4.0, 0, false, None);
    fx.lock(last);
    let mut shifts = shifts;
    shifts.insert(last, secs(-0.5));
    assert_eq!(followable_shift(fx.comp(), &shifts, secs(-0.5), &ab, &ab, fr, secs(1.0)), Tick::ZERO, "the next clip stays: black in front of it");
    assert!(locked_follower(fx.comp(), &shifts, &ab).is_some());
}

/// Ripple All moved the markers by the whole gap where a clip on
/// each track held the clips back, so they left the picture they mark.
#[test]
fn markers_follow_the_clips_a_ripple_moves() {
    // (the other track's clip, where the marker at 10 s ends up)
    for (other, want) in [((0.0, 5.0), 8.0), ((5.5, 8.0), 8.0)] {
        let mut fx = fixture();
        fx.clip(0.0, 4.0, 0, false, None);
        let b = fx.clip(6.0, 9.0, 0, false, None);
        fx.clip(other.0, other.1, 1, false, None);
        let cid = fx.cid;
        let c = fx.p.comp_mut(cid).expect("comp");
        c.markers.push(effectcraft_project::Marker { time: secs(10.0), ..Default::default() });
        ripple_close(c, RippleMode::All, &HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]), &HashSet::new());
        assert_eq!(c.markers[0].time, secs(want), "V1 closes the whole gap: its marker too");
        assert_eq!(fx.span(b), (4.0, 7.0));
    }
    // Only the held-back track has clips after the cut: half of it closes, or none.
    for (next, want) in [(5.0, 9.0), (4.0, 10.0)] {
        let mut fx = fixture();
        let n = fx.clip(next, 9.0, 1, false, None);
        let cid = fx.cid;
        let c = fx.p.comp_mut(cid).expect("comp");
        c.markers.push(effectcraft_project::Marker { time: secs(10.0), ..Default::default() });
        ripple_close(c, RippleMode::All, &HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]), &HashSet::new());
        assert_eq!(c.markers[0].time, secs(want));
        assert_eq!(fx.span(n).0, 4.0);
    }
    // Nothing after the cut: the marker closes up with the gap.
    let mut fx = fixture();
    let cid = fx.cid;
    let c = fx.p.comp_mut(cid).expect("comp");
    c.markers.push(effectcraft_project::Marker { time: secs(10.0), ..Default::default() });
    ripple_close(c, RippleMode::All, &HashMap::from([((false, 0u16), vec![(secs(4.0), secs(6.0))])]), &HashSet::new());
    assert_eq!(c.markers[0].time, secs(8.0));
}
