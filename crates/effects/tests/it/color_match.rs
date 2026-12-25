//! Match Colour (`effectcraft_effects::color_match`): a target made by a known
//! Lumetri grade of the reference comes back within ΔE 2; two different shots meet in their
//! statistics; flat frames leave Contrast / Saturation alone.

use effectcraft_effects::Params;
use effectcraft_effects::color_match::{self as cm, Basic, Encoding};
use effectcraft_raster::Image;

/// A colourful synthetic shot: a lit gradient over hue bands, a sky-like top and a darker floor,
/// with some fine texture (`seed` moves the pattern).
fn scene(w: u32, h: u32, seed: f32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            let light = 0.25 + 0.6 * (1.0 - v) * (0.6 + 0.4 * (u * 3.1 + seed).sin().abs());
            let hue = (u * 2.0 + v * 0.7 + seed * 0.1).fract();
            let sat = 0.25 + 0.45 * (v * 5.0 + seed).cos().abs();
            let tex = 0.04 * ((x * 7 + y * 13) % 11) as f32 / 11.0;
            let (r, g, b) = effectcraft_color::hsl_to_rgb(hue, sat, (light + tex).clamp(0.02, 0.95));
            img.set(x, y, [r, g, b, 1.0]);
        }
    }
    img
}

fn defaults(img: &Image) -> Params {
    cm::lumetri_params(None, [f64::from(img.width), f64::from(img.height)])
}

#[test]
fn a_known_grade_is_matched_back_within_delta_e_2() {
    let enc = Encoding::default();
    let reference = scene(160, 90, 0.3);
    let base = defaults(&reference);
    for grade in [
        Basic { temperature: 30.0, tint: -12.0, exposure: -0.35, contrast: 18.0, saturation: 130.0 },
        Basic { temperature: -25.0, tint: 15.0, exposure: 0.4, contrast: -15.0, saturation: 75.0 },
    ] {
        let target = cm::lumetri(&reference, &grade.applied_to(&base), enc);
        let before = cm::mean_delta_e(&target, &reference, enc).unwrap();
        let goal = cm::stats(&cm::sample(&reference), enc).unwrap();
        let solved = cm::solve(&target, &base, &goal, enc).unwrap();
        let matched = cm::lumetri(&target, &solved.basic.applied_to(&base), enc);
        let after = cm::mean_delta_e(&matched, &reference, enc).unwrap();
        eprintln!("{grade:?} → {:?}: ΔE {before:.2} → {after:.2}", solved.basic);
        assert!(before > 6.0, "the grade should be visible: ΔE {before:.2}");
        assert!(after <= 2.0, "{grade:?} → {:?}: ΔE {before:.2} → {after:.2}", solved.basic);
        // It undoes the grade's direction: a warmed shot is cooled, a darkened one lifted.
        assert!(solved.basic.temperature.signum() == -grade.temperature.signum(), "{:?}", solved.basic);
        assert!(solved.basic.exposure.signum() == -grade.exposure.signum(), "{:?}", solved.basic);
    }
}

#[test]
fn two_different_shots_meet_in_their_statistics() {
    let enc = Encoding::default();
    // A warm, contrasty reference and a cold, flat, darker shot of something else.
    let warm = Basic { temperature: 40.0, tint: 5.0, exposure: 0.1, contrast: 25.0, saturation: 120.0 };
    let reference = cm::lumetri(&scene(200, 112, 1.7), &warm.applied_to(&defaults(&scene(4, 4, 0.0))), enc);
    let cold = Basic { temperature: -35.0, tint: -8.0, exposure: -0.5, contrast: -20.0, saturation: 80.0 };
    let target = cm::lumetri(&scene(120, 68, 4.2), &cold.applied_to(&defaults(&scene(4, 4, 0.0))), enc);
    let goal = cm::stats(&cm::sample(&reference), enc).unwrap();
    let own = cm::stats(&cm::sample(&target), enc).unwrap();
    let solved = cm::solve(&target, &defaults(&target), &goal, enc).unwrap();
    let gap = |s: &cm::Stats| (0..3).map(|k| (s.mean[k] - goal.mean[k]).powi(2)).sum::<f64>().sqrt();
    assert!(gap(&own) > 8.0, "the shots should differ: {own:?} vs {goal:?}");
    assert!(gap(&solved.after) < 1.0, "means: {:?} vs {goal:?} ({:?})", solved.after, solved.basic);
    assert!((solved.after.l_spread - goal.l_spread).abs() < 1.0, "{:?} vs {goal:?}", solved.after);
    assert!((solved.after.chroma_spread - goal.chroma_spread).abs() < 1.0, "{:?} vs {goal:?}", solved.after);
    assert!(!solved.flat_tone && !solved.flat_colour);
}

#[test]
fn a_flat_frame_keeps_contrast_and_saturation() {
    let enc = Encoding::default();
    // A solid grey reference: its brightness and cast are matched, its missing spread is not.
    let mut grey = Image::new(32, 18);
    grey.data.iter_mut().for_each(|p| *p = [0.55, 0.5, 0.45, 1.0]);
    let target = scene(64, 36, 0.9);
    let goal = cm::stats(&grey, enc).unwrap();
    let solved = cm::solve(&target, &defaults(&target), &goal, enc).unwrap();
    assert!(solved.flat_tone && solved.flat_colour);
    assert_eq!((solved.basic.contrast, solved.basic.saturation), (0.0, 100.0));
    assert!((solved.after.mean[0] - goal.mean[0]).abs() < 1.0, "{:?} vs {goal:?}", solved.after);
    // A transparent target has nothing to match.
    assert!(cm::solve(&Image::new(8, 8), &defaults(&target), &goal, enc).is_none());
    assert!(cm::stats(&Image::new(8, 8), enc).is_none());
}

#[test]
fn the_target_s_other_lumetri_settings_are_kept_in_the_solve() {
    let enc = Encoding::default();
    let reference = scene(96, 54, 2.2);
    // The target's own Lumetri has a Faded Film look the match works through.
    let mut own = defaults(&reference);
    own.values.insert("creative/adjustments/fadedFilm".into(), effectcraft_keyframe::Value::Scalar(40.0));
    let target = cm::lumetri(&reference, &Basic { exposure: -0.6, ..Basic::default() }.applied_to(&defaults(&reference)), enc);
    let goal = cm::stats(&cm::sample(&reference), enc).unwrap();
    let solved = cm::solve(&target, &own, &goal, enc).unwrap();
    let shown = cm::stats(&cm::lumetri(&target, &solved.basic.applied_to(&own), enc), enc).unwrap();
    assert!((shown.mean[0] - goal.mean[0]).abs() < 1.0, "{shown:?} vs {goal:?}");
    // The values are rounded to what Effect Controls shows.
    for (_, v) in solved.basic.values() {
        assert_eq!(v, (v * 100.0).round() / 100.0);
    }
}
