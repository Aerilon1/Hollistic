//! Overrides (precedence, durations, follow) and problem frames.

use super::confidence::{self, FrameStat, Reason};
use super::overrides::{self, Duration, OverrideKind};
use super::*;

fn ov(id: u32, kind: OverrideKind, frame: i64, duration: Duration) -> Override {
    Override { id, object: 1, kind, frame, duration, follow: false, radius: 4.0, points: vec![[10.0, 10.0]] }
}

fn data(anchors: &[i64], overrides: Vec<Override>) -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, ..Default::default() }],
        anchors: anchors
            .iter()
            .map(|f| Anchor { frame: *f, object: 1, points: vec![Prompt { x: 1.0, y: 1.0, positive: true }], ..Default::default() })
            .collect(),
        overrides,
        ..Default::default()
    }
}

#[test]
fn cutout_override_precedence_model_then_masks_then_overrides_the_latest_wins() {
    use OverrideKind::{In, Out};
    // The model says in; Force Out says out.
    assert_eq!(overrides::resolve(1.0, &[], &[(Out, 1.0)]), 0.0);
    // The model says out; Force In says in.
    assert_eq!(overrides::resolve(0.0, &[], &[(In, 1.0)]), 1.0);
    // An include mask is undone by a later Force Out (overrides come after the masks).
    assert_eq!(overrides::resolve(0.0, &[(In, 1.0)], &[(Out, 1.0)]), 0.0);
    // Two overlapping overrides: the later one wins, whichever way.
    assert_eq!(overrides::resolve(0.3, &[], &[(In, 1.0), (Out, 1.0)]), 0.0);
    assert_eq!(overrides::resolve(0.3, &[], &[(Out, 1.0), (In, 1.0)]), 1.0);
    // Outside the stroke nothing changes.
    assert_eq!(overrides::resolve(0.3, &[], &[(Out, 0.0)]), 0.3);
    // On a plane: the stroke's coverage is soft at the edge and full inside.
    let cov = overrides::coverage(&[[8.0, 8.0], [24.0, 8.0]], 3.0, 32, 16, 1.0);
    assert_eq!(cov[8 * 32 + 16], 1.0);
    assert_eq!(cov[0], 0.0);
    assert!(cov.iter().any(|c| *c > 0.0 && *c < 1.0), "a soft edge");
    let mut a = vec![1.0; 32 * 16];
    overrides::apply(&mut a, &cov, Out);
    assert_eq!((a[8 * 32 + 16], a[0]), (0.0, 1.0));
}

#[test]
fn cutout_override_durations() {
    // Frames(3) covers exactly 3 frames from its own.
    let d = data(&[0, 20], vec![ov(1, OverrideKind::In, 5, Duration::Frames(3))]);
    let covered: Vec<i64> = (0..30).filter(|f| d.override_covers(&d.overrides[0], *f)).collect();
    assert_eq!(covered, [5, 6, 7]);
    // Frame: its own only.
    let d = data(&[0, 20], vec![ov(1, OverrideKind::In, 5, Duration::Frame)]);
    assert_eq!((0..30).filter(|f| d.override_covers(&d.overrides[0], *f)).collect::<Vec<_>>(), [5]);
    // UntilNextAnchor stops before the next anchor (20), and is open after the last one.
    let d = data(&[0, 20], vec![ov(1, OverrideKind::Out, 5, Duration::UntilNextAnchor), ov(2, OverrideKind::Out, 25, Duration::UntilNextAnchor)]);
    let covered: Vec<i64> = (0..40).filter(|f| d.override_covers(&d.overrides[0], *f)).collect();
    assert_eq!(covered, (5..20).collect::<Vec<_>>());
    assert!(d.override_covers(&d.overrides[1], 1_000_000));
    assert!(!d.override_covers(&d.overrides[1], 24));
    // Another object's anchors don't stop it; overrides_at is in order and per object.
    let mut e = d.clone();
    e.anchors.push(Anchor { frame: 10, object: 2, points: vec![Prompt::default()], ..Default::default() });
    assert!(e.override_covers(&e.overrides[0], 15));
    assert_eq!(e.overrides_at(1, 30).iter().map(|o| o.id).collect::<Vec<_>>(), [2]);
    assert!(e.overrides_at(2, 30).is_empty());
    assert_eq!(e.next_override_id(), 3);
    // Round trip (and the earlier shape {frame, object} still reads).
    assert_eq!(CutoutData::from_json(&e.to_json()), e);
    let old = CutoutData::from_json(r#"{"overrides": [{"frame": 4, "object": 1}]}"#);
    assert_eq!((old.overrides[0].frame, old.overrides[0].duration), (4, Duration::Frame));
    assert!(old.overrides[0].is_empty(), "nothing painted");
}

/// A `w × h` frame with a textured `side` square at `(x, y)` on grey.
fn square_frame(w: u32, h: u32, x: i64, y: i64, side: i64) -> effectcraft_raster::Image {
    let mut img = effectcraft_raster::Image::new(w, h);
    for py in 0..h as i64 {
        for px in 0..w as i64 {
            let (u, v) = (px - x, py - y);
            let c = if (0..side).contains(&u) && (0..side).contains(&v) {
                let n = (u.wrapping_mul(73_856_093) ^ v.wrapping_mul(19_349_663)) as u64;
                0.2 + 0.6 * ((n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % 1000) as f32 / 1000.0
            } else {
                0.5
            };
            img.data[(py * w as i64 + px) as usize] = [c, c, c, 1.0];
        }
    }
    img
}

#[test]
fn cutout_follow_subject_keeps_an_override_on_a_translating_square() {
    let (w, h, side) = (160u32, 96u32, 40i64);
    let at = |k: i64| (20 + 3 * k, 24 + k);
    let frames: Vec<_> = (0..=10).map(|k| square_frame(w, h, at(k).0, at(k).1, side)).collect();
    let flows: Vec<effectcraft_raster::flow::Flow> = frames.windows(2).map(|p| effectcraft_raster::flow::block_flow(&p[0], &p[1], 8, 4)).collect();
    // A stroke on the square's centre, carried frame by frame.
    let start = [(at(0).0 + side / 2) as f32, (at(0).1 + side / 2) as f32];
    for k in 1..=10usize {
        let refs: Vec<&_> = flows[..k].iter().collect();
        let q = overrides::follow_points(&[start], &refs, 1.0)[0];
        let want = [(at(k as i64).0 + side / 2) as f32, (at(k as i64).1 + side / 2) as f32];
        let drift = (q[0] - want[0]).hypot(q[1] - want[1]);
        assert!(drift <= 1.0, "frame {k}: {q:?} vs {want:?} ({drift} px)");
    }
}

fn stats(areas: &[f32]) -> Vec<FrameStat> {
    areas.iter().enumerate().map(|(i, a)| FrameStat { frame: i as i64, area: Some(*a), ..Default::default() }).collect()
}

#[test]
fn cutout_problem_frames_area_jump_lost_iou_and_disagreement() {
    // A steady object whose area jumps at frame 12.
    let mut a = vec![0.2; 30];
    a[12] = 0.5;
    let p = confidence::problems(&stats(&a));
    assert_eq!(p.len(), 1, "{p:?}");
    assert_eq!((p[0].frame, p[0].reasons.clone()), (12, vec![Reason::Area]));
    assert!(p[0].confidence < confidence::THRESHOLD);
    // Lost: empty after non-empty neighbours (not "area").
    let mut a = vec![0.2; 10];
    a[4] = 0.0;
    let p = confidence::problems(&stats(&a));
    assert_eq!((p[0].frame, p[0].reasons.clone()), (4, vec![Reason::Lost]));
    // An object that was never there isn't lost.
    assert!(confidence::problems(&stats(&[0.0; 8])).is_empty());
    // A low IoU estimate and a disagreement of the two passes.
    let mut s = stats(&[0.2; 6]);
    s[2].iou = Some(0.4);
    s[3].agreement = Some(0.5);
    s[4].area = None; // no mask: not judged
    let p = confidence::problems(&s);
    assert_eq!(p.iter().map(|p| (p.frame, p.reasons.clone())).collect::<Vec<_>>(), [(2, vec![Reason::Iou]), (3, vec![Reason::Disagreement])]);
    assert_eq!(Reason::Area.key(), "area");
}

#[test]
fn cutout_problem_steps_stop_at_the_ends_as_markers_do() {
    let f = [12, 3, 40];
    assert_eq!(confidence::step(&f, 0, true), Some(3));
    assert_eq!(confidence::step(&f, 3, true), Some(12));
    assert_eq!(confidence::step(&f, 40, true), None);
    assert_eq!(confidence::step(&f, 40, false), Some(12));
    assert_eq!(confidence::step(&f, 3, false), None);
    assert_eq!(confidence::step(&[], 3, false), None);
}
