//! The animation assist's prompt, All Characters' parts and the J&F scores.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::animation::{self, ASSIST_LOGIT, LOW};
use super::score::{self, next_click};

/// A `w × h` plane with discs `(cx, cy, r)` at 1.0.
fn discs(w: usize, h: usize, d: &[(f32, f32, f32)]) -> Vec<f32> {
    (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            if d.iter().any(|(cx, cy, r)| (x - cx).hypot(y - cy) <= *r) { 1.0 } else { 0.0 }
        })
        .collect()
}

fn on(p: &[f32]) -> Vec<bool> {
    p.iter().map(|v| *v >= 0.5).collect()
}

#[test]
fn the_assist_prompt_keeps_the_matte_inside_the_box_only() {
    let (w, h) = (512, 256);
    let m = discs(w, h, &[(128.0, 128.0, 60.0), (384.0, 128.0, 60.0)]);
    // A box around the left character, in source pixels of a 1024 × 512 frame (twice the matte).
    let p = animation::prior(&m, w, h, &[[100.0, 100.0, 400.0, 400.0]], &[], (1024, 512)).unwrap();
    assert_eq!(p.len(), LOW * LOW);
    let cell = |x: usize, y: usize| p[y * LOW + x];
    // The left disc's centre is at cell (64, 128); the right one's at (192, 128).
    assert!(cell(64, 128) > ASSIST_LOGIT - 0.01, "inside: {}", cell(64, 128));
    assert!(cell(192, 128) < -ASSIST_LOGIT + 0.01, "the other character is background: {}", cell(192, 128));
    assert!(p.iter().all(|v| v.abs() <= ASSIST_LOGIT));
    // No box: the part under the positive point.
    let p = animation::prior(&m, w, h, &[], &[[768.0, 256.0]], (1024, 512)).unwrap();
    assert!(p[128 * LOW + 192] > ASSIST_LOGIT - 0.01 && p[128 * LOW + 64] < -ASSIST_LOGIT + 0.01);
    // A point off the matte, or nothing: no prompt.
    assert!(animation::prior(&m, w, h, &[], &[[10.0, 10.0]], (1024, 512)).is_none());
    assert!(animation::prior(&m, w, h, &[], &[], (1024, 512)).is_none());
    // A box on empty matte: no prompt either.
    assert!(animation::prior(&m, w, h, &[[0.0, 0.0, 20.0, 20.0]], &[], (1024, 512)).is_none());
}

#[test]
fn two_characters_give_two_parts_with_boxes_and_interior_points() {
    let (w, h) = (640, 360);
    // Two characters and a speck (under 2 %).
    let m = discs(w, h, &[(150.0, 180.0, 90.0), (480.0, 200.0, 70.0), (600.0, 30.0, 8.0)]);
    let c = animation::characters(&m, w, h, (1280, 720), animation::MIN_SHARE);
    assert_eq!(c.len(), 2, "{c:?}");
    // Largest first; boxes and points in source pixels (twice the matte).
    assert!((c[0].bbox[0] - 120.0).abs() < 6.0 && (c[0].bbox[2] - 480.0).abs() < 6.0, "{:?}", c[0].bbox);
    assert!((c[1].bbox[0] - 820.0).abs() < 6.0, "{:?}", c[1].bbox);
    for ch in &c {
        assert_eq!(ch.points.len(), animation::CHARACTER_POINTS);
        for p in &ch.points {
            let (x, y) = ((p[0] / 2.0) as usize, (p[1] / 2.0) as usize);
            assert_eq!(m[y * w + x], 1.0, "a point on the character: {p:?}");
        }
    }
    assert!(c[0].share > c[1].share && c[1].share > 0.02);
}

#[test]
fn jf_of_a_mask_is_one_against_itself_and_its_complement_scores_no_region() {
    let (w, h) = (96, 64);
    let m = on(&discs(w, h, &[(40.0, 30.0, 18.0)]));
    let s = score::score(&m, &m, w, h);
    assert_eq!((s.j, s.f, s.jf()), (1.0, 1.0, 1.0));
    let inv: Vec<bool> = m.iter().map(|v| !v).collect();
    let s = score::score(&inv, &m, w, h);
    assert_eq!(s.j, 0.0);
    // The complement's boundary lies on the same edge: F can't tell, J can.
    assert!(s.jf() <= 0.5 + 1e-9, "{s:?}");
    // Nothing found: J and F are 0.
    let none = vec![false; w * h];
    assert_eq!(score::score(&none, &m, w, h).jf(), 0.0);
    // A disc shifted by 1 px keeps F at 1 (within tolerance) and J below 1; by 10 px F falls.
    let near = on(&discs(w, h, &[(41.0, 30.0, 18.0)]));
    let far = on(&discs(w, h, &[(50.0, 30.0, 18.0)]));
    let (a, b) = (score::score(&near, &m, w, h), score::score(&far, &m, w, h));
    assert!(a.f == 1.0 && a.j < 1.0 && a.j > 0.9, "{a:?}");
    assert!(b.f < 0.5, "{b:?}");
}

#[test]
fn the_scripted_click_lands_in_the_largest_error_region() {
    let (w, h) = (120, 80);
    let truth = on(&discs(w, h, &[(40.0, 40.0, 25.0)]));
    // Found a small part of the disc plus a blob of background on the right.
    let pred = on(&discs(w, h, &[(30.0, 40.0, 6.0), (100.0, 40.0, 10.0)]));
    let c = next_click(&pred, &truth, w, h).unwrap();
    assert!(c.positive, "the missed disc is the largest error");
    assert!((c.x - 40.0).hypot(c.y - 40.0) < 25.0, "{c:?}");
    // Only the extra blob is wrong: a negative click on it.
    let pred: Vec<bool> = truth.iter().zip(on(&discs(w, h, &[(100.0, 40.0, 10.0)]))).map(|(a, b)| *a || b).collect();
    let c = next_click(&pred, &truth, w, h).unwrap();
    assert!(!c.positive && (c.x - 100.0).hypot(c.y - 40.0) < 2.0, "{c:?}");
    assert!(c.radius > 8.0 && c.radius <= 11.0, "{c:?}");
    assert!(next_click(&truth, &truth, w, h).is_none());
}

#[test]
fn the_depth_is_the_euclidean_distance_to_the_outside() {
    let (w, h) = (9, 7);
    let mut inside = vec![true; w * h];
    inside[3 * w + 4] = false;
    let d = animation::inner_depth(&inside, w, h);
    assert_eq!(d[3 * w + 4], 0.0);
    assert_eq!(d[3 * w + 5], 1.0);
    assert_eq!(d[4 * w + 5], 2.0);
    // The border counts as outside: a corner pixel is 1 away.
    assert_eq!(d[0], 1.0);
}

/// An anchor's correction base as text: letters and digits only, small, and
/// back within one level; the field doesn't reach a JSON without a base or the masks' keys.
#[test]
fn a_correction_base_round_trips_as_compact_text() {
    use super::model::{Anchor, decode_base, encode_base};
    let n = 256usize;
    let logits: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32 - 128.0, (i / n) as f32 - 128.0);
            ((60.0 - x.hypot(y)) * 2.0).clamp(-9.0, 9.0)
        })
        .collect();
    let text = encode_base(&logits);
    assert!(text.chars().all(|c| c.is_ascii_alphanumeric()), "safe in JSON");
    assert!(text.len() < 12_000, "{} bytes", text.len());
    let back = decode_base(&text).unwrap();
    assert_eq!(back.len(), n * n);
    let p = |l: f32| 1.0 / (1.0 + (-l).exp());
    for (a, b) in logits.iter().zip(&back) {
        assert!((p(*a) - p(*b)).abs() <= 1.01 / 51.0, "{a} {b}");
    }
    assert!(decode_base("A5").is_none(), "too short");
    assert!(decode_base("A5!").is_none(), "damaged");
    assert!(encode_base(&[]).is_empty());
    let a = Anchor { frame: 1, object: 1, ..Default::default() };
    assert!(!serde_json::to_string(&a).unwrap().contains("base"));
    let b = Anchor { base: Some(text), ..a.clone() };
    assert_eq!(b.prompt_hash(), a.prompt_hash(), "not a prompt: the masks' keys don't move");
    assert_eq!(serde_json::from_str::<Anchor>(&serde_json::to_string(&b).unwrap()).unwrap(), b);
}

/// The worst case of a correction base: a noise mask is one byte a cell at
/// most (64 KiB), never more than the plane has cells.
#[test]
fn a_noisy_correction_base_stays_within_a_byte_a_cell() {
    use super::model::{CutoutData, decode_base, encode_base};
    let n = 256usize * 256;
    let mut state = 0x2950u32;
    let logits: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as f32 / 65_535.0 - 0.5) * 18.0
        })
        .collect();
    let noise = encode_base(&logits);
    assert!(noise.len() <= n, "{} bytes", noise.len());
    assert_eq!(decode_base(&noise).unwrap().len(), n);
    let checker: Vec<f32> = (0..n).map(|i| if (i + i / 256) % 2 == 0 { 9.0 } else { -9.0 }).collect();
    let checker = encode_base(&checker);
    assert_eq!(checker.len(), n, "alternating cells: one letter each");
    // 40 such anchors: 2.5 MB of JSON, read in about 1 ms (measured in the earlier review).
    let d = CutoutData {
        anchors: (0..40).map(|i| super::model::Anchor { frame: i, object: 1, base: Some(noise.clone()), ..Default::default() }).collect(),
        ..Default::default()
    };
    assert_eq!(CutoutData::from_json(&d.to_json()).anchors.len(), 40);
}
