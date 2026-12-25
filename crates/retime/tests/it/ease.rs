//! `keys.easePreset`'s bezier presets and their conversion to temporal ease (moved from
//! `engine::commands::ai_retime`'s unit tests, 3115).

use effectcraft_retime::ease::{bezier_eases, parse_bezier};

#[test]
fn bezier_conversion_matches_the_reference_formula() {
    // Reference: influence x1·100 / (1 − x2)·100, speed ±y1·avg/x1 / ±(1 − y2)·avg/(1 − x2).
    let (o, i) = bezier_eases([0.65, 0.0, 0.35, 1.0], 10.0, 2.0);
    assert!((o.influence - 0.65).abs() < 1e-12 && o.speed.abs() < 1e-12);
    assert!((i.influence - 0.65).abs() < 1e-12 && i.speed.abs() < 1e-12);
    let (o, i) = bezier_eases([0.34, 1.56, 0.64, 1.0], 10.0, 2.0);
    assert!((o.speed - 1.56 * 5.0 / 0.34).abs() < 1e-9);
    assert!(i.speed.abs() < 1e-12 && (i.influence - 0.36).abs() < 1e-12);
    // Falling values ease with negative speeds; x1 = 0 and x2 = 1 are clamped.
    let (o, i) = bezier_eases([0.0, 0.5, 1.0, 0.5], -4.0, 1.0);
    assert!((o.influence - 0.001).abs() < 1e-12 && (o.speed - 0.5 * -4.0 / 0.001).abs() < 1e-6);
    assert!((i.influence - 0.001).abs() < 1e-9 && (i.speed - 0.5 * -4.0 / 0.001).abs() < 1e-3);
}

#[test]
fn bezier_strings_parse() {
    assert_eq!(parse_bezier("cubic-bezier(0.4, 0, 0.2, 1)"), Some([0.4, 0.0, 0.2, 1.0]));
    assert_eq!(parse_bezier("0.1,0.2,0.3,0.4"), Some([0.1, 0.2, 0.3, 0.4]));
    assert_eq!(parse_bezier("Material Standard"), Some([0.4, 0.0, 0.2, 1.0]));
    assert_eq!(parse_bezier("easeInOutCubic"), Some([0.65, 0.0, 0.35, 1.0]));
    assert_eq!(parse_bezier("0.1, 0.2"), None);
}

#[test]
fn ease_spec_is_linear_for_linear_or_none_and_names_an_unknown_ease() {
    use effectcraft_retime::ease::ease_spec;
    assert_eq!(ease_spec("Linear"), Ok(None));
    assert_eq!(ease_spec("none"), Ok(None));
    assert_eq!(ease_spec("easeInOutCubic"), Ok(Some([0.65, 0.0, 0.35, 1.0])));
    assert!(ease_spec("bouncy").unwrap_err().contains("unknown ease `bouncy`"));
}
