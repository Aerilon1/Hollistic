//! The shot event detectors on synthetic thumb sequences.

use super::*;
use crate::tests_support::texture;

const S: usize = effectcraft_raster::dedup::SIDE;

fn thumb(f: impl Fn(f64, f64) -> f32) -> Vec<u8> {
    let mut t = vec![0u8; S * S];
    for (i, v) in t.iter_mut().enumerate() {
        let (x, y) = ((i % S) as f64 + 0.5, (i / S) as f64 + 0.5);
        *v = (f(x, y).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    t
}

/// A texture seen through a camera at `dx` (thumb pixels), seed `o` moving the pattern.
fn tex(dx: f64, o: f64) -> Vec<u8> {
    thumb(|x, y| texture(x + dx + o, y + 3.0 * o))
}

fn mix(a: &[u8], b: &[u8], alpha: f32) -> Vec<u8> {
    a.iter().zip(b).map(|(p, q)| (alpha * f32::from(*p) + (1.0 - alpha) * f32::from(*q)).round() as u8).collect()
}

fn run(frames: &[Vec<u8>], kept: &[u32]) -> Vec<Event> {
    let refs: Vec<Option<&[u8]>> = frames.iter().map(|f| Some(f.as_slice())).collect();
    detect(&refs, S, 100, kept, &EventOpts::default())
}

fn every(n: usize) -> Vec<u32> {
    (100..100 + n as u32).collect()
}

fn kinds(ev: &[Event]) -> Vec<(&'static str, u32, u32)> {
    ev.iter().map(|e| (e.kind.name(), e.from, e.to)).collect()
}

#[test]
fn a_cut_is_found_at_the_first_frame_of_the_new_shot() {
    // Shot A on twos with a slight pan, shot B after frame 10.
    let frames: Vec<Vec<u8>> = (0..20).map(|i| if i < 10 { tex((i / 2) as f64, 0.0) } else { tex((i / 2) as f64, 900.0) }).collect();
    let kept: Vec<u32> = (0..20).step_by(2).map(|i| 100 + i).collect();
    assert_eq!(kinds(&run(&frames, &kept)), [("cut", 110, 110)]);
}

#[test]
fn a_flash_is_found_with_its_frames() {
    let base = tex(0.0, 0.0);
    let bright: Vec<u8> = base.iter().map(|v| v.saturating_add(110)).collect();
    let dark: Vec<u8> = base.iter().map(|v| v.saturating_sub(120)).collect();
    let mut frames = vec![base.clone(); 20];
    frames[5] = bright.clone();
    frames[12] = dark.clone();
    frames[13] = dark;
    let ev = run(&frames, &every(20));
    assert_eq!(kinds(&ev), [("flash", 105, 105), ("flash", 112, 113)]);
    // A brighter shot that stays bright is no flash.
    let mut stays = vec![base; 10];
    stays.extend(vec![bright; 10]);
    assert!(run(&stays, &every(20)).iter().all(|e| e.kind != EventKind::Flash));
}

#[test]
fn a_dissolve_is_found_with_its_pure_ends() {
    let (a, b) = (tex(0.0, 0.0), tex(0.0, 700.0));
    // A until 8, five mixes, B from 14.
    let frames: Vec<Vec<u8>> = (0..20)
        .map(|i| match i {
            0..=8 => a.clone(),
            9..=13 => mix(&a, &b, 1.0 - (i - 8) as f32 / 6.0),
            _ => b.clone(),
        })
        .collect();
    let ev = run(&frames, &every(20));
    assert_eq!(kinds(&ev), [("dissolve", 108, 114)], "{ev:?}");
    let EventKind::Dissolve { alpha } = &ev[0].kind else { panic!("a dissolve") };
    assert_eq!(alpha.len(), 7);
    assert!((alpha[3] - 0.5).abs() < 0.02, "the middle frame is half and half: {alpha:?}");
    assert!(alpha.windows(2).all(|w| w[1] <= w[0]));
}

#[test]
fn a_fade_to_black_is_a_dissolve_ending_on_the_black_frame() {
    let a = tex(0.0, 0.0);
    let black = vec![0u8; S * S];
    let frames: Vec<Vec<u8>> = (0..16)
        .map(|i| match i {
            0..=5 => a.clone(),
            6..=9 => mix(&a, &black, 1.0 - (i - 5) as f32 / 5.0),
            _ => black.clone(),
        })
        .collect();
    assert_eq!(kinds(&run(&frames, &every(16))), [("dissolve", 105, 110)]);
}

#[test]
fn a_hard_subtitle_over_a_pan_is_an_overlay() {
    // The camera pans 1 px a frame; a white bar (the subtitle) stays put.
    let bar = |x: usize, y: usize| (60..164).contains(&x) && (180..190).contains(&y);
    let frames: Vec<Vec<u8>> = (0..16)
        .map(|i| {
            let mut t = tex(i as f64, 0.0);
            for (j, v) in t.iter_mut().enumerate() {
                if bar(j % S, j / S) {
                    *v = 250;
                }
            }
            t
        })
        .collect();
    let ev = run(&frames, &every(16));
    assert_eq!(kinds(&ev), [("overlay", 100, 115)], "{ev:?}");
    let EventKind::Overlay { mask } = &ev[0].kind else { panic!("an overlay") };
    let inside = (0..S * S).filter(|j| bar(j % S, j / S)).filter(|j| mask.get(*j)).count();
    assert!(inside * 100 >= 104 * 10 * 95, "most of the bar is masked: {inside}");
    assert!(mask.count() < 104 * 10 * 2, "and little else: {}", mask.count());
}

#[test]
fn a_slow_pan_without_overlays_has_no_events() {
    // A textured band over a flat sky (flat pixels stay the same under a pan, but the camera
    // explains them).
    let frames: Vec<Vec<u8>> = (0..16).map(|i| thumb(|x, y| if y < 100.0 { 0.6 } else { texture(x + i as f64, y) })).collect();
    let ev = run(&frames, &every(16));
    assert!(ev.is_empty(), "{:?}", kinds(&ev));
    // Still frames: nothing either.
    assert!(run(&vec![tex(0.0, 0.0); 12], &every(12)).is_empty());
}

/// A disc of texture at `cx` on a flat background, blurred along x over `blur` px.
fn blob(cx: f64, blur: usize) -> Vec<u8> {
    let sharp = |x: f64, y: f64| {
        let (dx, dy) = (x - cx, y - 112.0);
        if dx * dx + dy * dy < 40.0 * 40.0 { texture(x - cx, y) } else { 0.5 }
    };
    thumb(|x, y| {
        let n = blur.max(1);
        (0..n).map(|k| sharp(x - k as f64 + n as f64 / 2.0, y)).sum::<f32>() / n as f32
    })
}

#[test]
fn a_motion_smeared_drawing_is_a_smear_and_a_sharp_fast_pan_is_not() {
    let smear = smear_score(&blob(70.0, 1), &blob(94.0, 24), S);
    let moved = smear_score(&blob(70.0, 1), &blob(94.0, 1), S);
    let pan = smear_score(&tex(0.0, 0.0), &tex(24.0, 0.0), S);
    assert!(smear > SMEAR_GATE, "smear {smear}");
    assert!(moved < SMEAR_GATE, "sharp move {moved}");
    assert!(pan < SMEAR_GATE, "sharp pan {pan}");
    // A texture that changes at random from drawing to drawing (boiling) is no smear.
    let boil = |o: i64| thumb(|x, y| 0.1 + 0.3 * (((x / 14.0) as i64 * 31 + (y / 28.0) as i64 * 17 + o * 5).rem_euclid(23)) as f32 / 23.0);
    for o in 0..6 {
        let s = smear_score(&boil(o), &boil(o + 1), S);
        assert!(s < SMEAR_GATE, "boiling {o}: {s}");
    }
    // In `detect`: the pair is a smear event.
    let frames = vec![blob(70.0, 1), blob(70.0, 1), blob(94.0, 24), blob(94.0, 24)];
    assert_eq!(kinds(&run(&frames, &[100, 102])), [("smear", 100, 102)]);
}

#[test]
fn detection_is_deterministic_and_survives_missing_frames() {
    let frames: Vec<Vec<u8>> = (0..12).map(|i| if i < 6 { tex(0.0, 0.0) } else { tex(0.0, 900.0) }).collect();
    let mut refs: Vec<Option<&[u8]>> = frames.iter().map(|f| Some(f.as_slice())).collect();
    refs[3] = None;
    let a = detect(&refs, S, 0, &[0, 6], &EventOpts::default());
    let b = detect(&refs, S, 0, &[0, 6], &EventOpts::default());
    assert_eq!(a, b);
    assert_eq!(kinds(&a), [("cut", 6, 6)]);
    assert!(detect(&[None, None], S, 0, &[0], &EventOpts::default()).is_empty());
    assert!(detect(&[Some(&[1u8, 2][..])], S, 0, &[0], &EventOpts::default()).is_empty(), "a malformed thumb");
}

#[test]
fn events_round_trip_through_json() {
    let mut mask = OverlayMask::new(S);
    mask.set(5);
    mask.set(S * S - 1);
    let ev = vec![
        Event { kind: EventKind::Cut, from: 3, to: 3 },
        Event { kind: EventKind::Dissolve { alpha: vec![1.0, 0.5, 0.0] }, from: 4, to: 6 },
        Event { kind: EventKind::Overlay { mask: mask.clone() }, from: 0, to: 9 },
    ];
    let back: Vec<Event> = serde_json::from_slice(&serde_json::to_vec(&ev).unwrap()).unwrap();
    assert_eq!(back, ev);
    assert!(back.iter().all(Event::valid));
    assert!(mask.get(5) && mask.get(S * S - 1) && !mask.get(6) && mask.count() == 2);
    assert!(mask.at(5.5 / S as f64, 0.5 / S as f64) && !mask.at(1.0, 0.0));
    assert!(!Event { kind: EventKind::Dissolve { alpha: vec![1.0] }, from: 4, to: 6 }.valid());
}

/// Flat frames that brighten a few levels with each drawing (on 2's, and on 1's) are no event: no
/// cut (a fine luma histogram called the first change one), no flash, no dissolve (no picture to
/// cross-fade).
#[test]
fn a_brightness_ramp_is_no_cut() {
    for step in [1usize, 2] {
        let frames: Vec<Vec<u8>> = (0..48).map(|k| vec![(k / step * 5) as u8; S * S]).collect();
        let kinds = kinds(&run(&frames, &(100..148).step_by(step).collect::<Vec<u32>>()));
        assert!(kinds.is_empty(), "on {step}'s: {kinds:?}");
    }
}

/// A small frame panned fast (each source pixel a block of the thumb, the move near the Draft
/// flow's search range) is no smear: its flow fails there, but B is as sharp as A.
#[test]
fn a_fast_blocky_pan_is_no_smear() {
    let pan = |k: f64| {
        let mut img = Image::new(16, 8);
        for y in 0..8 {
            for x in 0..16 {
                let (u, v) = (f64::from(x) + 0.5 - 2.0 * k, f64::from(y) + 0.5);
                let g = (0.5 + 0.2 * (u * 0.41 + v * 0.17).sin() + 0.15 * (u * 0.13 - v * 0.37).cos()) as f32;
                img.set(x, y, [g, g * 0.8, 1.0 - g, 1.0]);
            }
        }
        effectcraft_raster::dedup::thumb_u8(&img).luma
    };
    for k in 0..4 {
        let s = smear_score(&pan(f64::from(k)), &pan(f64::from(k + 1)), S);
        assert!(s < SMEAR_GATE, "pan {k}: {s}");
    }
}

/// A smooth picture panned a few pixels a frame is nearly a mix of its two
/// ends (each frame a linear blend of them, the residual small): the camera's motion explains it,
/// so it is no dissolve (it was one, and the pan cross-faded instead of moving). A cross-fade
/// between two smooth pictures still is.
#[test]
fn a_smooth_slow_pan_is_no_dissolve() {
    let smooth = |dx: f64| thumb(|x, y| 0.5 + 0.3 * ((x + dx) / 30.0).sin() as f32 * (y / 40.0).cos() as f32);
    for len in [6usize, 10] {
        let frames: Vec<Vec<u8>> = (0..20).map(|i| smooth(2.0 * i.min(len) as f64)).collect();
        let ev = run(&frames, &every(20));
        assert!(ev.is_empty(), "a {len}-frame pan: {:?}", kinds(&ev));
    }
    let other = thumb(|x, y| 0.4 + 0.3 * (y / 25.0).sin() as f32 * (x / 50.0).cos() as f32);
    let frames: Vec<Vec<u8>> = (0..12)
        .map(|i| match i {
            0..=2 => smooth(0.0),
            3..=7 => mix(&smooth(0.0), &other, 1.0 - (i - 2) as f32 / 6.0),
            _ => other.clone(),
        })
        .collect();
    assert_eq!(kinds(&run(&frames, &every(12))), [("dissolve", 102, 108)]);
}
