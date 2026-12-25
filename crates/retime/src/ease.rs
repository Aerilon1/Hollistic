//! `keys.easePreset`'s cubic-bezier presets, their parsing and their conversion to the
//! temporal ease the frame engine's graph editor uses.

use effectcraft_keyframe::{Ease, Interp, Keyframe};

/// Cubic-bezier presets: (id, label, [x1, y1, x2, y2]).
pub const PRESETS: &[(&str, &str, [f64; 4])] = &[
    ("linear", "Linear", [0.0, 0.0, 1.0, 1.0]),
    ("ease", "Ease", [0.25, 0.1, 0.25, 1.0]),
    ("easeIn", "Ease In", [0.42, 0.0, 1.0, 1.0]),
    ("easeOut", "Ease Out", [0.0, 0.0, 0.58, 1.0]),
    ("easeInOut", "Ease In Out", [0.42, 0.0, 0.58, 1.0]),
    ("easeInSine", "Sine In", [0.12, 0.0, 0.39, 0.0]),
    ("easeOutSine", "Sine Out", [0.61, 1.0, 0.88, 1.0]),
    ("easeInOutSine", "Sine In Out", [0.37, 0.0, 0.63, 1.0]),
    ("easeInQuad", "Quad In", [0.11, 0.0, 0.5, 0.0]),
    ("easeOutQuad", "Quad Out", [0.5, 1.0, 0.89, 1.0]),
    ("easeInOutQuad", "Quad In Out", [0.45, 0.0, 0.55, 1.0]),
    ("easeInCubic", "Cubic In", [0.32, 0.0, 0.67, 0.0]),
    ("easeOutCubic", "Cubic Out", [0.33, 1.0, 0.68, 1.0]),
    ("easeInOutCubic", "Cubic In Out", [0.65, 0.0, 0.35, 1.0]),
    ("easeInQuart", "Quart In", [0.5, 0.0, 0.75, 0.0]),
    ("easeOutQuart", "Quart Out", [0.25, 1.0, 0.5, 1.0]),
    ("easeInOutQuart", "Quart In Out", [0.76, 0.0, 0.24, 1.0]),
    ("easeInQuint", "Quint In", [0.64, 0.0, 0.78, 0.0]),
    ("easeOutQuint", "Quint Out", [0.22, 1.0, 0.36, 1.0]),
    ("easeInOutQuint", "Quint In Out", [0.83, 0.0, 0.17, 1.0]),
    ("easeInExpo", "Expo In", [0.7, 0.0, 0.84, 0.0]),
    ("easeOutExpo", "Expo Out", [0.16, 1.0, 0.3, 1.0]),
    ("easeInOutExpo", "Expo In Out", [0.87, 0.0, 0.13, 1.0]),
    ("easeInCirc", "Circ In", [0.55, 0.0, 1.0, 0.45]),
    ("easeOutCirc", "Circ Out", [0.0, 0.55, 0.45, 1.0]),
    ("easeInOutCirc", "Circ In Out", [0.85, 0.0, 0.15, 1.0]),
    ("easeInBack", "Back In", [0.36, 0.0, 0.66, -0.56]),
    ("easeOutBack", "Back Out", [0.34, 1.56, 0.64, 1.0]),
    ("easeInOutBack", "Back In Out", [0.68, -0.6, 0.32, 1.6]),
    ("materialStandard", "Material Standard", [0.4, 0.0, 0.2, 1.0]),
    ("materialDecelerate", "Material Decelerate", [0.0, 0.0, 0.2, 1.0]),
    ("materialAccelerate", "Material Accelerate", [0.4, 0.0, 1.0, 1.0]),
    ("materialSharp", "Material Sharp", [0.4, 0.0, 0.6, 1.0]),
    ("materialEmphasizedDecelerate", "Material Emphasized Decelerate", [0.05, 0.7, 0.1, 1.0]),
    ("materialEmphasizedAccelerate", "Material Emphasized Accelerate", [0.3, 0.0, 0.8, 0.15]),
    ("fluentStandard", "Fluent Standard", [0.8, 0.0, 0.2, 1.0]),
    ("fluentDecelerate", "Fluent Decelerate", [0.1, 0.9, 0.2, 1.0]),
    ("fluentAccelerate", "Fluent Accelerate", [0.9, 0.1, 1.0, 0.2]),
];

/// A preset id/label, or `cubic-bezier(x1, y1, x2, y2)` / `x1, y1, x2, y2`.
pub fn parse_bezier(s: &str) -> Option<[f64; 4]> {
    let t = s.trim();
    if let Some((_, _, b)) = PRESETS.iter().find(|(id, label, _)| id.eq_ignore_ascii_case(t) || label.eq_ignore_ascii_case(t)) {
        return Some(*b);
    }
    let inner = t.strip_prefix("cubic-bezier").map(str::trim).unwrap_or(t).trim_start_matches('(').trim_end_matches(')');
    let v: Vec<f64> = inner.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let b: [f64; 4] = v.try_into().ok()?;
    b.iter().all(|x| x.is_finite()).then_some(b)
}

/// A cubic-bezier curve → temporal ease, for a segment that changes by `dv` over `dt`
/// seconds: (out ease of the first key, in ease of the second).
pub fn bezier_eases(b: [f64; 4], dv: f64, dt: f64) -> (Ease, Ease) {
    let x1 = b[0].clamp(0.001, 1.0);
    let x2 = b[2].clamp(0.001, 0.999);
    let avg = if dt > 0.0 { dv / dt } else { 0.0 };
    (Ease { speed: b[1] * avg / x1, influence: x1 }, Ease { speed: (1.0 - b[3]) * avg / (1.0 - x2), influence: 1.0 - x2 })
}

/// Ease the segment from `keys[i]` to `keys[i + 1]` with bezier `b` (`None` = linear).
pub fn ease_segment(keys: &mut [Keyframe], i: usize, spatial: bool, b: Option<[f64; 4]>) {
    let (Some(a), Some(z)) = (keys.get(i), keys.get(i + 1)) else { return };
    let dt = (z.time - a.time).seconds();
    let (va, vz) = (a.value.components(), z.value.components());
    // Spatial values ease along the path (one speed); others per dimension.
    let deltas: Vec<f64> = if spatial && va.len() > 1 {
        vec![va.iter().zip(&vz).map(|(p, q)| (q - p).powi(2)).sum::<f64>().sqrt()]
    } else {
        va.iter().zip(&vz).map(|(p, q)| q - p).collect()
    };
    let Some(b) = b else {
        keys[i].out_interp = Interp::Linear;
        keys[i + 1].in_interp = Interp::Linear;
        return;
    };
    let eases: Vec<(Ease, Ease)> = deltas.iter().map(|dv| bezier_eases(b, *dv, dt)).collect();
    let k = &mut keys[i];
    k.out_interp = Interp::Bezier;
    k.out_ease = eases.iter().map(|e| e.0).collect();
    k.auto_bezier = false;
    k.continuous = false;
    let k = &mut keys[i + 1];
    k.in_interp = Interp::Bezier;
    k.in_ease = eases.iter().map(|e| e.1).collect();
    k.auto_bezier = false;
    k.continuous = false;
}

/// `linear` / `none` → `Ok(None)` (true linear keys), else the bezier of a preset id or
/// `cubic-bezier(…)`; the error is the text for an unknown ease.
pub fn ease_spec(v: &str) -> Result<Option<[f64; 4]>, String> {
    if v.eq_ignore_ascii_case("linear") || v.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    parse_bezier(v).map(Some).ok_or_else(|| format!("unknown ease `{v}` (a preset id or cubic-bezier(x1, y1, x2, y2))"))
}
