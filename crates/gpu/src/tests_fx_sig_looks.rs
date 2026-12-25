//! The looks of the signature effects (`crates/engine/tests/data/sig_looks/*.json`:
//! test data since Hollistic took them out of the app): one golden image per look (B33d) and the
//! GPU against the CPU for every look. A look's values are read straight from its file (a scalar with keys is
//! evaluated at the render time, keys relative to the look's start), so a golden fails when the
//! look's file changes as well as when the effect's rendering does.
//!
//! The goldens are CPU renders of a fixed generated plate (point lights, a face-like gradient,
//! text) at 256 × 144, layer time 0.5 s, seed 11 (the kit's), under
//! `crates/gpu/tests/golden/sig/<effect id with _>-<look slug>.png`. Write or move them only with
//! `EFFECTCRAFT_BLESS_SIG=1 cargo test -p effectcraft-gpu --profile gate tests_fx_sig_looks`, and review
//! the PNGs before committing them (each needs an `.attribution` sidecar and an `ATTRIBUTION.md` row:
//! `cargo xtask assets`). Run with `WGPU_BACKEND=dx12` too (FXC compiles the kernels there).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use std::path::Path;

use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_raster::Image;

use crate::tests_fx_sig::{KICK_LAYER, assert_close, golden_on, on_each_device, run_cpu, run_gpu};

/// The look files (the engine's test data).
const FILES: [(&str, &str); 5] = [
    ("radiant_glow.json", include_str!("../../engine/tests/data/sig_looks/radiant_glow.json")),
    ("flicker.json", include_str!("../../engine/tests/data/sig_looks/flicker.json")),
    ("bokeh.json", include_str!("../../engine/tests/data/sig_looks/bokeh.json")),
    ("facet_trace.json", include_str!("../../engine/tests/data/sig_looks/facet_trace.json")),
    ("pin_field.json", include_str!("../../engine/tests/data/sig_looks/pin_field.json")),
];

/// Where the goldens are rendered: the plate's size and the layer time.
const SIZE: (u32, u32) = (256, 144);
const TIME: f64 = 0.5;

/// A look read from its file: its id, effect, slug and its values at [`TIME`].
struct SigLook {
    id: String,
    effect: String,
    slug: String,
    vals: Vec<(String, Value)>,
}

impl SigLook {
    fn vals(&self) -> Vec<(&str, Value)> {
        self.vals.iter().map(|(k, v)| (k.as_str(), v.clone())).collect()
    }
}

/// The value of a keyed scalar at `t` seconds after the look's start: linear between its keys,
/// held outside them.
fn keyed(id: &str, path: &str, keys: &[Keyframe], t: f64) -> Value {
    let scalar = |k: &Keyframe| match k.value {
        Value::Scalar(v) => v,
        ref other => panic!("{id}: `{path}` has a key that is not a scalar: {other:?}"),
    };
    let mut keys: Vec<&Keyframe> = keys.iter().collect();
    keys.sort_by_key(|k| k.time);
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else { panic!("{id}: `{path}` has no keys") };
    if t <= first.time.seconds() {
        return Value::Scalar(scalar(first));
    }
    if t >= last.time.seconds() {
        return Value::Scalar(scalar(last));
    }
    let i = keys.iter().position(|k| k.time.seconds() > t).expect("t is inside the keys");
    let (a, b) = (keys[i - 1], keys[i]);
    let f = (t - a.time.seconds()) / (b.time.seconds() - a.time.seconds());
    Value::Scalar(scalar(a) + (scalar(b) - scalar(a)) * f)
}

/// Every look of the four files, in file order, with its values at `t`.
fn sig_looks(t: f64) -> Vec<SigLook> {
    let mut out = vec![];
    for (file, text) in FILES {
        let doc: serde_json::Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{file}: {e}"));
        for l in doc["looks"].as_array().unwrap_or_else(|| panic!("{file}: no looks")) {
            let id = l["id"].as_str().unwrap_or_else(|| panic!("{file}: a look without an id")).to_string();
            let effect = l["effect"].as_str().unwrap_or_else(|| panic!("{id}: no effect")).to_string();
            let slug = id.strip_prefix(&format!("{effect}/")).unwrap_or_else(|| panic!("{id}: not `<effect>/<slug>`")).to_string();
            let mut vals = vec![];
            for p in l["params"].as_array().unwrap_or_else(|| panic!("{id}: no params")) {
                let path = p["path"].as_str().unwrap_or_else(|| panic!("{id}: a param without a path"));
                let value: Value = serde_json::from_value(p["value"].clone()).unwrap_or_else(|e| panic!("{id}: `{path}`: {e}"));
                let keys: Vec<Keyframe> = match p.get("keys") {
                    Some(k) => serde_json::from_value(k.clone()).unwrap_or_else(|e| panic!("{id}: `{path}` keys: {e}")),
                    None => vec![],
                };
                let value = if keys.is_empty() { value } else { keyed(&id, path, &keys, t) };
                vals.push((path.to_string(), value));
            }
            // Pin Field's audio looks read the kick track too.
            if effect == effectcraft_effects::pinfield::ID && vals.iter().any(|(k, v)| {
                k == "mapTo"
                    && matches!(v, Value::Enum(m) if *m == effectcraft_effects::pinfield::MAP_SPECTRUM || *m == effectcraft_effects::pinfield::MAP_AUDIO_LUMA)
            }) {
                vals.push(("audioLayer".to_string(), Value::Layer(Some(KICK_LAYER))));
            }
            out.push(SigLook { id, effect, slug, vals });
        }
    }
    out
}

// ---------------------------------------------------------------- the plate

/// Rows of a 3 × 5 letter, top first (`#` = ink).
fn glyph(c: char) -> [&'static str; 5] {
    match c {
        'L' => ["#..", "#..", "#..", "#..", "###"],
        'O' => ["###", "#.#", "#.#", "#.#", "###"],
        'K' => ["#.#", "#.#", "##.", "#.#", "#.#"],
        'S' => ["###", "#..", "###", "..#", "###"],
        _ => ["...", "...", "...", "...", "..."],
    }
}

/// A fixed plate: a dark ground, a face-like shaded ellipse with eyes and a mouth, a few HDR
/// point lights (small round spots over 1.0) and white text. Opaque, smooth where it should be,
/// with hard edges and over-range lights so every effect has something to work on.
fn plate(w: u32, h: u32) -> Image {
    let (wf, hf) = (w as f32, h as f32);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / wf, (y as f32 + 0.5) / hf);
            // Ground: a dusk gradient with a faint diagonal.
            let g = [0.03 + 0.05 * v + 0.02 * u, 0.04 + 0.06 * v, 0.10 + 0.10 * v];
            let mut c = g;
            // The face: an ellipse centred at (0.5, 0.52), shaded from its upper left.
            let (dx, dy) = ((u - 0.5) * wf / hf / 0.30, (v - 0.52) / 0.40);
            let r2 = dx * dx + dy * dy;
            if r2 < 1.0 {
                let shade = 0.55 + 0.45 * (1.0 - ((dx + 0.35).powi(2) + (dy + 0.35).powi(2)).sqrt().min(1.4) / 1.4);
                let edge = ((1.0 - r2.sqrt()) * 24.0).clamp(0.0, 1.0);
                let skin = [0.78 * shade, 0.56 * shade, 0.45 * shade];
                for k in 0..3 {
                    c[k] = c[k] + (skin[k] - c[k]) * edge;
                }
                // Eyes and mouth.
                for (ex, ey, rx, ry) in [(-0.38, -0.12, 0.17, 0.10), (0.38, -0.12, 0.17, 0.10)] {
                    let e = ((dx - ex) / rx).powi(2) + ((dy - ey) / ry).powi(2);
                    if e < 1.0 {
                        c = [0.06, 0.05, 0.07];
                    }
                }
                if dx.abs() < 0.34 && (dy - 0.42).abs() < 0.045 {
                    c = [0.45, 0.12, 0.14];
                }
            }
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    // Point lights: (x, y) in 0..1, peak, colour, spot radius in px.
    for (fx, fy, peak, col, rad) in [
        (0.12, 0.18, 12.0, [1.0, 0.85, 0.6], 2.2),
        (0.86, 0.22, 30.0, [0.7, 0.85, 1.0], 2.6),
        (0.20, 0.80, 6.0, [1.0, 0.5, 0.4], 2.0),
        (0.78, 0.74, 18.0, [0.6, 1.0, 0.7], 2.4),
        (0.93, 0.50, 40.0, [1.0, 1.0, 1.0], 1.6),
        (0.05, 0.50, 8.0, [1.0, 0.7, 0.9], 1.8),
    ] {
        let (cx, cy) = (fx * wf, fy * hf);
        let reach = (rad * 3.0_f32).ceil() as i64;
        for y in (cy as i64 - reach)..=(cy as i64 + reach) {
            for x in (cx as i64 - reach)..=(cx as i64 + reach) {
                if x < 0 || y < 0 || x >= i64::from(w) || y >= i64::from(h) {
                    continue;
                }
                let d2 = (x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2);
                let s = peak * (-d2 / (2.0 * rad * rad / 4.0)).exp();
                let p = img.get(x, y);
                img.set(x as u32, y as u32, [p[0] + s * col[0], p[1] + s * col[1], p[2] + s * col[2], 1.0]);
            }
        }
    }
    // Text: "LOOKS" in 3 × 5 letters, 3 px cells, near the lower left.
    let (cell, x0, y0) = (3u32, 10u32, h.saturating_sub(30));
    for (i, c) in "LOOKS".chars().enumerate() {
        for (row, bits) in glyph(c).iter().enumerate() {
            for (col, b) in bits.chars().enumerate() {
                if b != '#' {
                    continue;
                }
                for dy in 0..cell {
                    for dx in 0..cell {
                        let (x, y) = (x0 + (i as u32 * 4 + col as u32) * cell + dx, y0 + row as u32 * cell + dy);
                        if x < w && y < h {
                            img.set(x, y, [0.95, 0.95, 0.95, 1.0]);
                        }
                    }
                }
            }
        }
    }
    img
}

// ---------------------------------------------------------------- tests

#[test]
fn the_files_hold_the_looks_the_engine_lists() {
    let ids: Vec<String> = sig_looks(TIME).into_iter().map(|l| l.id).collect();
    assert_eq!(ids.len(), 32, "{ids:?}"); // 1100 (+3 Facet Trace looks), 1110 (+4 Pin Field looks), 1120 (+2: Pin Screen, Wire Mesh); Hollistic: Jolt's 14 gone
    for (effect, n) in
        [("ec.stylize.radiantglow", 7), ("ec.stylize.flicker", 7), ("ec.blur.bokeh", 5), ("ec.stylize.facettrace", 7), ("ec.generate.pinfield", 6)]
    {
        assert_eq!(ids.iter().filter(|i| i.starts_with(&format!("{effect}/"))).count(), n, "{effect}");
    }
}

#[test]
fn defocus_pull_is_evaluated_between_its_keys() {
    let pull = sig_looks(0.5).into_iter().find(|l| l.slug == "defocus-pull").expect("defocus-pull");
    let Some((_, Value::Scalar(r))) = pull.vals.iter().find(|(k, _)| k == "radius") else { panic!("no radius") };
    assert!((r - 32.0).abs() < 1e-9, "radius at 0.5 s of 60 -> 4 over 1 s: {r}");
}

/// Each look's CPU render against its golden PNG (written with `EFFECTCRAFT_BLESS_SIG=1`).
#[test]
fn every_signature_look_matches_its_golden() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/sig");
    let bless = std::env::var_os("EFFECTCRAFT_BLESS_SIG").is_some_and(|v| v == "1");
    let plate = plate(SIZE.0, SIZE.1);
    let mut failures = vec![];
    for l in sig_looks(TIME) {
        if let Err(e) = golden_on(&dir, bless, &plate, &l.effect, &l.slug, &l.vals()) {
            failures.push(format!("{}: {e}", l.id));
        }
    }
    assert!(failures.is_empty(), "{} of the looks differ from their goldens:\n{}", failures.len(), failures.join("\n"));
}

/// A look changes the picture: its render is not the plate, and no two looks of an effect render
/// the same (the goldens would otherwise not tell them apart).
#[test]
fn looks_change_the_picture_and_differ_from_each_other() {
    let plate = plate(SIZE.0, SIZE.1);
    let mut seen: Vec<(String, Vec<[f32; 4]>)> = vec![];
    for l in sig_looks(TIME) {
        let out = run_cpu(&l.effect, &l.vals(), &plate, 1.0, TIME, false);
        assert!(out.img.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{}: not finite", l.id);
        if out.img.width == plate.width && out.img.height == plate.height {
            assert!(out.img.data != plate.data, "{} leaves the plate untouched at {TIME} s", l.id);
        }
        if let Some((other, _)) = seen.iter().find(|(id, px)| id.split('/').next() == l.id.split('/').next() && *px == out.img.data) {
            panic!("{} and {other} render the same", l.id);
        }
        seen.push((l.id.clone(), out.img.data.clone()));
    }
}

/// The GPU renders every look like the CPU (the kit's tolerance), on the test device and on
/// Direct3D 12 (FXC).
#[test]
fn every_signature_look_renders_the_same_on_the_gpu() {
    let plate = plate(SIZE.0, SIZE.1);
    on_each_device(|g| {
        for l in sig_looks(TIME) {
            let cpu = run_cpu(&l.effect, &l.vals(), &plate, 1.0, TIME, false);
            let out = run_gpu(g, &l.effect, &l.vals(), &plate, 1.0, TIME, false).unwrap_or_else(|| panic!("{}: the GPU declined the look", l.id));
            assert_close(&cpu, &out, 1e-3, &format!("{} on {}", l.id, g.ctx.name));
        }
    });
}
