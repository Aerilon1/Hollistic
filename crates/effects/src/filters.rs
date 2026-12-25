//! The built-in colour Filters (the Effects panel's Filters tab).
//! Each filter is a colour LUT computed here, in code (original work: simple tone and colour
//! curves, no third-party LUT data). Apply Color LUT reads one when its LUT parameter is
//! `filter:<id>` ([`SCHEME`]), so a project stores a few bytes, not a table, and needs no file.

/// The LUT parameter prefix that names a built-in filter.
pub const SCHEME: &str = "filter:";

/// The lattice size of a filter's 3D LUT.
const SIZE: usize = 17;

/// The filters, in the grid's order: (id, English name).
pub const FILTERS: &[(&str, &str)] = &[
    ("warm", "Warm"),
    ("cool", "Cool"),
    ("vivid", "Vivid"),
    ("fade", "Fade"),
    ("film", "Film"),
    ("vintage", "Vintage"),
    ("tealOrange", "Teal & Orange"),
    ("dramatic", "Dramatic"),
    ("matte", "Matte"),
    ("sepia", "Sepia"),
    ("bw", "Black & White"),
    ("noir", "Noir"),
];

/// The LUT parameter value for filter `id`.
pub fn param(id: &str) -> String {
    format!("{SCHEME}{id}")
}

/// The filter a LUT parameter value names (`filter:<id>` of a known filter).
pub fn named(src: &str) -> Option<&'static str> {
    let id = src.trim().strip_prefix(SCHEME)?;
    FILTERS.iter().find(|(f, _)| *f == id).map(|(f, _)| *f)
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Saturation: `k` = 1 keeps the colour, 0 is grey.
fn saturate(c: [f32; 3], k: f32) -> [f32; 3] {
    let y = luma(c);
    c.map(|v| y + (v - y) * k)
}

/// A smooth S-curve around mid grey; `k` = 0 is the identity.
fn contrast(v: f32, k: f32) -> f32 {
    let s = v * v * (3.0 - 2.0 * v);
    v + (s - v) * k
}

/// Lift the blacks to `lo` and pull the whites down to `hi`.
fn range(v: f32, lo: f32, hi: f32) -> f32 {
    lo + v * (hi - lo)
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t)
}

/// Filter `id` applied to a colour (display values, 0-1).
pub fn grade(id: &str, c: [f32; 3]) -> Option<[f32; 3]> {
    let out = match id {
        "warm" => saturate([c[0] * 1.06 + 0.02, c[1] * 1.01, c[2] * 0.88], 1.05),
        "cool" => saturate([c[0] * 0.9, c[1] * 1.0, c[2] * 1.08 + 0.02], 1.0),
        "vivid" => saturate(c.map(|v| contrast(v, 0.25)), 1.4),
        "fade" => saturate(c.map(|v| range(v, 0.1, 0.94)), 0.8),
        "film" => {
            let g = c.map(|v| range(contrast(v, 0.3), 0.04, 0.97));
            saturate([g[0] * 1.03, g[1], g[2] * 0.96], 0.9)
        }
        "vintage" => {
            let g = saturate(c.map(|v| range(v, 0.08, 0.92)), 0.7);
            [g[0] * 1.05 + 0.02, g[1] * 1.0 + 0.01, g[2] * 0.85]
        }
        "tealOrange" => {
            let y = luma(c);
            let tint = mix([-0.04, 0.03, 0.06], [0.07, 0.02, -0.06], y.clamp(0.0, 1.0));
            saturate([c[0] + tint[0], c[1] + tint[1], c[2] + tint[2]].map(|v| contrast(v, 0.15)), 1.1)
        }
        "dramatic" => saturate(c.map(|v| contrast(contrast(v, 0.6), 0.3)), 0.75),
        "matte" => saturate(c.map(|v| range(contrast(v, 0.1), 0.12, 0.88)), 0.9),
        "sepia" => {
            let y = luma(c);
            [y * 1.07 + 0.03, y * 0.95 + 0.01, y * 0.78]
        }
        "bw" => [luma(c); 3],
        "noir" => [contrast(contrast(luma(c), 0.8), 0.5); 3],
        _ => return None,
    };
    Some(out.map(|v| v.clamp(0.0, 1.0)))
}

/// Filter `id` as a `.cube` 3D LUT (red fastest), or `None` for an unknown id.
pub fn cube(id: &str) -> Option<String> {
    grade(id, [0.0; 3])?;
    let mut text = format!("TITLE \"Hollistic {id}\"\nLUT_3D_SIZE {SIZE}\n");
    let step = 1.0 / (SIZE - 1) as f32;
    for b in 0..SIZE {
        for g in 0..SIZE {
            for r in 0..SIZE {
                let o = grade(id, [r as f32 * step, g as f32 * step, b as f32 * step])?;
                text.push_str(&format!("{:.5} {:.5} {:.5}\n", o[0], o[1], o[2]));
            }
        }
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_filter_is_a_valid_lut_that_changes_colours() {
        for (id, _) in FILTERS {
            let lut = crate::utility::parse_cube(&cube(id).unwrap()).unwrap_or_else(|| panic!("{id}"));
            assert_eq!(lut.n3, SIZE);
            let skin = [0.8, 0.6, 0.5];
            let out = lut.apply(skin);
            assert!(out.iter().zip(skin).any(|(a, b)| (a - b).abs() > 0.01), "{id} changes a skin tone: {out:?}");
            assert!(out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{id}");
            assert_eq!(named(&param(id)), Some(*id));
        }
        assert!(cube("nope").is_none() && named("filter:nope").is_none() && named("warm").is_none());
    }

    #[test]
    fn the_black_and_white_filters_are_grey() {
        for id in ["bw", "noir", "sepia"] {
            let o = grade(id, [0.9, 0.2, 0.1]).unwrap();
            if id == "sepia" {
                assert!(o[0] > o[1] && o[1] > o[2], "{o:?}");
            } else {
                assert!(o[0] == o[1] && o[1] == o[2], "{id}: {o:?}");
            }
        }
    }

    #[test]
    fn apply_color_lut_reads_a_filter_by_name() {
        let img = crate::Image::filled(2, 2, [0.8, 0.6, 0.5, 1.0]);
        let out = crate::run_fx("ec.utility.applylut", &[("lut", effectcraft_keyframe::Value::Str(param("bw")))], img, 0.0, crate::EffectEnv::default());
        let p = out.img.get(0, 0);
        assert!((p[0] - p[1]).abs() < 1e-4 && (p[1] - p[2]).abs() < 1e-4 && p[3] == 1.0, "{p:?}");
        assert!(crate::lut_file(&param("bw")).is_none(), "a filter is no file (Find Missing doesn't list it)");
    }
}
