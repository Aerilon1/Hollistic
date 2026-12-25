//! Pin Field 3D: the grid plan, the heights, the camera, the audio modes and the
//! look (`effectcraft_effects::pinfield`). The GPU against the CPU is in `effectcraft-gpu`
//! (`tests_fx_sig_pinfield`).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::pinfield::{self as pf, ID, Inputs, Settings};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params, Shape};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

fn n(v: f64) -> Value {
    Value::Scalar(v)
}

fn e(v: u32) -> Value {
    Value::Enum(v)
}

fn params(vals: &[(&str, Value)], size: [f64; 2]) -> Params {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn ctx<'a>(p: &'a Params, size: [f64; 2], time: f64, host: Option<&'a dyn EffectHost>) -> EffectCtx<'a> {
    EffectCtx {
        params: p,
        time,
        layer_size: size,
        seed: 11,
        adjustment: false,
        env: EffectEnv { host, comp_time: time, frame_rate: 30.0, ..Default::default() },
    }
}

fn render(vals: &[(&str, Value)], img: &Image, time: f64, host: Option<&dyn EffectHost>) -> Image {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let size = [img.width as f64, img.height as f64];
    let p = params(vals, size);
    (spec.render)(&ctx(&p, size, time, host), Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img
}

/// The lifts of `img` under `vals` (the CPU grid).
fn lifts(vals: &[(&str, Value)], img: &Image) -> Vec<f64> {
    let size = [img.width as f64, img.height as f64];
    let p = params(vals, size);
    let c = ctx(&p, size, 0.5, None);
    pf::cpu_plan(&c, &Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).lifts
}

/// An audio layer (id 7) playing `f(t)` on both channels; source time = comp time. The second
/// field is its file stamp (the feature cache is process-wide).
struct Sound(fn(f64) -> f32, u128);

impl EffectHost for Sound {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if id != 7 {
            return None;
        }
        let first = (start * f64::from(rate)).floor() as i64;
        Some((first..first + frames as i64).flat_map(|k| [(self.0)(k as f64 / f64::from(rate)); 2]).collect())
    }
    fn audio_source(&self, id: u64) -> Option<effectcraft_effects::audio_feat::AudioSource> {
        (id == 7).then_some(effectcraft_effects::audio_feat::AudioSource::affine(self.1, 0, (0.0, 1.0), [f64::NEG_INFINITY, f64::INFINITY]))
    }
}

fn tone_1k(t: f64) -> f32 {
    (0.8 * (std::f64::consts::TAU * 1000.0 * t).sin()) as f32
}

/// A tone whose pitch steps every 0.1 s (so the spectrum changes over time).
fn steps(t: f64) -> f32 {
    let f = 200.0 + 300.0 * ((t / 0.1).floor() % 17.0);
    (0.7 * (std::f64::consts::TAU * f * t).sin()) as f32
}

#[test]
fn pinfield_popups_are_append_only() {
    assert_eq!(pf::MODES, ["Lines", "Points", "Pins", "Mesh"]); // 1120 appended Pins, Mesh
    assert_eq!(pf::LINES, ["Horizontal", "Vertical", "Both"]);
    // 1120 appended Depth; Hollistic removed it again (the last row, so saved indices hold).
    assert_eq!(pf::MAP_TO, ["Luminance", "Red", "Green", "Blue", "Alpha", "Saturation", "Layer", "Spectrum across X", "Audio × Luminance"]);
    assert_eq!(pf::COLOURS, ["Source", "Gradient by Height", "Solid"]);
    assert_eq!(pf::BACKGROUNDS, ["Transparent", "Source", "Black"]);
    assert_eq!(pf::PIN_SHAPES, ["Box", "Cylinder", "Sphere"]);
    assert_eq!(pf::MESH_STYLES, ["Wireframe", "Solid"]);
    assert_eq!((pf::MODE_PINS, pf::MODE_MESH, pf::MAP_DEPTH, pf::PIN_SPHERE, pf::MESH_SOLID), (2, 3, 9, 2, 1));
}

#[test]
fn pinfield_is_registered_on_the_gpu_and_time_dependent() {
    let spec = effectcraft_effects::find(ID).expect("registered");
    assert_eq!((spec.name, spec.category, spec.gpu, spec.float), ("Pin Field 3D", "Generate", true, true));
    assert!(effectcraft_effects::GPU_EFFECTS.contains(&ID));
    assert!(effectcraft_effects::is_time_dependent(ID));
    assert!(effectcraft_effects::smooth_spectrum::AUDIO_VISUALISERS.contains(&ID), "reads an audio layer's own sound");
}

#[test]
fn a_flat_source_gives_a_flat_plane() {
    let black = Image::filled(40, 24, [0.0, 0.0, 0.0, 1.0]);
    let l = lifts(&[("baseOffset", n(12.5)), ("columns", n(10.0)), ("rows", n(6.0))], &black);
    assert_eq!(l.len(), 60);
    assert!(l.iter().all(|v| *v == 12.5), "black: every lift is Base Offset: {l:?}");
    let grey = Image::filled(40, 24, [0.5, 0.5, 0.5, 1.0]);
    let l = lifts(&[("columns", n(10.0)), ("rows", n(6.0))], &grey);
    assert!(l.iter().all(|v| *v == l[0]) && l[0] > 50.0, "grey: one height everywhere: {l:?}");
}

#[test]
fn one_bright_pixel_lifts_exactly_its_grid_vertex() {
    let mut img = Image::filled(32, 18, [0.0, 0.0, 0.0, 1.0]);
    img.set(5, 7, [1.0, 1.0, 1.0, 1.0]);
    // 16 × 9 cells of 2 × 2 pixels: (5, 7) is in cell (2, 3).
    let l = lifts(&[("columns", n(16.0)), ("rows", n(9.0)), ("height", n(100.0))], &img);
    let lifted: Vec<usize> = (0..l.len()).filter(|k| l[*k] != 0.0).collect();
    assert_eq!(lifted, vec![3 * 16 + 2]);
    assert!((l[3 * 16 + 2] - 25.0).abs() < 1e-4, "a quarter of the cell is white: {}", l[3 * 16 + 2]);
}

#[test]
fn cells_cover_the_buffer_once() {
    for (len, cells) in [(1u32, 4usize), (7, 3), (100, 512), (3840, 500), (5, 5)] {
        let mut next = 0;
        for i in 0..cells {
            let (lo, hi) = pf::cell_bounds(i, cells, len);
            assert!(hi > lo && hi <= len, "{len}/{cells} cell {i}: {lo}..{hi}");
            assert!(lo <= next, "{len}/{cells} cell {i} leaves a gap");
            next = hi;
        }
        assert_eq!(next, len, "{len}/{cells}");
    }
}

#[test]
fn orbit_0_and_90_give_the_expected_extents_of_a_known_grid() {
    let size = [320.0, 180.0];
    for (orbit, want) in [(0.0, [320.0, 180.0]), (90.0, [180.0, 320.0])] {
        let p = params(&[("camera/orbit", n(orbit)), ("camera/tilt", n(90.0)), ("camera/distance", n(100.0))], size);
        let s = Settings::new(&ctx(&p, size, 0.0, None));
        let cam = pf::Camera::new(&s, size);
        let pts: Vec<[f64; 2]> = [(0, 0), (s.cols - 1, 0), (0, s.rows - 1), (s.cols - 1, s.rows - 1)]
            .iter()
            .map(|(i, j)| cam.project(pf::vertex(*i, *j, s.cols, s.rows, size, 0.0)).expect("in front").0)
            .collect();
        let ext = |a: usize| pts.iter().map(|q| q[a]).fold(f64::NEG_INFINITY, f64::max) - pts.iter().map(|q| q[a]).fold(f64::INFINITY, f64::min);
        assert!((ext(0) - want[0]).abs() < 1e-6 && (ext(1) - want[1]).abs() < 1e-6, "orbit {orbit}: {} × {}", ext(0), ext(1));
        // Centred on Target.
        let cx = pts.iter().map(|q| q[0]).sum::<f64>() / 4.0;
        assert!((cx - 160.0).abs() < 1e-6, "{cx}");
    }
}

/// A side view (Tilt 0) of a flat grid lifted 40 px: the front row is a horizontal line whose
/// edge coverage is the analytic box-filtered area within 1/255.
#[test]
fn a_single_horizontal_line_covers_its_pixels_with_analytic_aa() {
    let (w, h) = (320u32, 180u32);
    let black = Image::filled(w, h, [0.0, 0.0, 0.0, 1.0]);
    let (lift, lw) = (40.0, 3.0);
    let vals = [
        ("columns", n(4.0)),
        ("rows", n(2.0)),
        ("baseOffset", n(lift)),
        ("lineWidth", n(lw)),
        ("colour", e(pf::COLOUR_SOLID)),
        ("light", n(0.0)),
        ("depthFade", n(0.0)),
        ("camera/tilt", n(0.0)),
        ("camera/distance", n(100.0)),
        ("camera/fov", n(40.0)),
    ];
    let out = render(&vals, &black, 0.0, None);
    // The camera sits at the focal distance F in front of the grid's centre; the front row is at
    // depth F − 90.
    let f = 90.0 / 20f64.to_radians().tan();
    let z = f - 90.0;
    let y = 90.0 - f * lift / z;
    let r = lw * 0.5 * f / z;
    let mut checked = 0;
    for py in 0..h {
        let c = f64::from(py) + 0.5;
        if (c - y).abs() > r + 2.0 {
            continue;
        }
        let want = ((c + 0.5).min(y + r) - (c - 0.5).max(y - r)).clamp(0.0, 1.0);
        let got = f64::from(out.get(160, i64::from(py))[3]);
        assert!((got - want).abs() <= 1.0 / 255.0, "row {py}: coverage {got}, analytic {want} (line at {y}, half-width {r})");
        checked += 1;
    }
    assert!(checked >= 6, "{checked}");
}

#[test]
fn depth_fade_100_makes_the_farthest_row_the_fog_colour() {
    let (w, h) = (200u32, 120u32);
    let black = Image::filled(w, h, [0.0, 0.0, 0.0, 1.0]);
    let vals = |fade: f64| {
        vec![
            ("columns", n(5.0)),
            ("rows", n(6.0)),
            ("lineWidth", n(3.0)),
            ("colour", e(pf::COLOUR_SOLID)),
            ("depthFade", n(fade)),
            ("background", e(pf::BG_BLACK)),
            ("camera/tilt", n(35.0)),
        ]
    };
    let size = [f64::from(w), f64::from(h)];
    let p = params(&vals(100.0), size);
    let s = Settings::new(&ctx(&p, size, 0.0, None));
    let cam = pf::Camera::new(&s, size);
    let (a, _) = cam.project(pf::vertex(1, 0, s.cols, s.rows, size, 0.0)).expect("in front");
    let (b, _) = cam.project(pf::vertex(2, 0, s.cols, s.rows, size, 0.0)).expect("in front");
    let (x, y) = (((a[0] + b[0]) * 0.5) as i64, ((a[1] + b[1]) * 0.5) as i64);
    let lit = render(&vals(0.0), &black, 0.0, None);
    assert!(lit.get(x, y)[0] > 0.5, "without fade the back row is drawn: {:?}", lit.get(x, y));
    let fogged = render(&vals(100.0), &black, 0.0, None);
    assert_eq!(fogged.get(x, y), [0.0, 0.0, 0.0, 1.0], "the back row is the fog (black)");
}

#[test]
fn glow_0_leaves_the_items_pixels_unchanged() {
    let img = Image::filled(96, 54, [0.0, 0.0, 0.0, 1.0]);
    let base = [("columns", n(8.0)), ("rows", n(5.0)), ("lineWidth", n(2.0)), ("colour", e(pf::COLOUR_SOLID))];
    let size = [96.0, 54.0];
    let p = params(&base, size);
    let s = Settings::new(&ctx(&p, size, 0.0, None));
    assert!(pf::glow_plan(&s, 1, 1.0, 96, 54).is_none(), "Glow 0: no glow pass");
    let plain = render(&base, &img, 0.0, None);
    let mut with = base.to_vec();
    with.push(("glow", n(0.0)));
    with.push(("glowRadius", n(300.0)));
    assert_eq!(render(&with, &img, 0.0, None).data, plain.data, "a radius alone changes nothing");
    with.push(("glow", n(100.0)));
    let glowing = render(&with, &img, 0.0, None);
    let halo = plain.data.iter().zip(&glowing.data).filter(|(a, b)| a[3] == 0.0 && b[3] > 0.0).count();
    assert!(halo > 0, "Glow lights the empty pixels around the items");
}

#[test]
fn points_are_discs_and_lines_are_capsules_back_to_front() {
    let img = Image::filled(64, 36, [0.0, 0.0, 0.0, 1.0]);
    let size = [64.0, 36.0];
    for (mode, lines, want) in [
        (pf::MODE_POINTS, 0, 8 * 5),
        (pf::MODE_LINES, pf::LINES_H, 7 * 5),
        (pf::MODE_LINES, pf::LINES_V, 8 * 4),
        (pf::MODE_LINES, pf::LINES_BOTH, 7 * 5 + 8 * 4),
    ] {
        let p = params(
            &[("columns", n(8.0)), ("rows", n(5.0)), ("mode", e(mode)), ("lines", e(lines)), ("depthFade", n(0.0)), ("colour", e(pf::COLOUR_SOLID))],
            size,
        );
        let c = ctx(&p, size, 0.0, None);
        let plan = pf::cpu_plan(&c, &Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
        assert_eq!(plan.sprites.sprites.len(), want, "mode {mode} lines {lines}");
        let disc = mode == pf::MODE_POINTS;
        assert!(plan.sprites.sprites.iter().all(|s| matches!(s.shape, Shape::Disc) == disc));
        // Back to front.
        let ys: Vec<f32> = plan.sprites.sprites.iter().map(|s| s.y).collect();
        assert!(ys.windows(2).all(|w| w[0] <= w[1] + 1e-3), "a flat grid seen from the front draws the top rows first: {ys:?}");
    }
}

#[test]
fn a_1khz_tone_lifts_the_column_of_its_band() {
    let host = Sound(tone_1k, 0x1110_0001);
    let size = [128.0, 72.0];
    let p = params(&[("mapTo", e(pf::MAP_SPECTRUM)), ("audioLayer", Value::Layer(Some(7))), ("columns", n(32.0)), ("rows", n(4.0))], size);
    let c = ctx(&p, size, 1.0, Some(&host));
    let s = Settings::new(&c);
    let inp = Inputs { audio: pf::audio_rows(&c, &s), ..Default::default() };
    assert!(inp.audio.is_some(), "the host's sound is read");
    let (_, h) = pf::heights(&s, &inp, size, 1.0);
    let edges = effectcraft_effects::audio_feat::Layout::default().edges();
    let band = edges.windows(2).position(|w| w[0] <= 1000.0 && 1000.0 < w[1]).expect("a band holds 1 kHz");
    let row: Vec<f32> = h[..32].to_vec();
    let peak = (0..32).max_by(|a, b| row[*a].total_cmp(&row[*b])).expect("columns");
    assert!(peak.abs_diff(band) <= 1 && row[band] > 0.7, "band {band}: {row:?}");
    for (i, v) in row.iter().enumerate() {
        if i.abs_diff(band) > 1 {
            assert!(*v < 0.3, "column {i} (band {band}) is lifted: {row:?}");
        }
    }
    // Every row of a field without Travel shows the same spectrum.
    assert!((1..4).all(|j| h[j * 32..(j + 1) * 32] == h[..32]));
}

#[test]
fn travel_row_10_at_t_equals_row_0_ten_steps_earlier() {
    let host = Sound(steps, 0x1110_0002);
    let size = [96.0, 96.0];
    let rows = 20usize;
    let vals = [
        ("mapTo", e(pf::MAP_SPECTRUM)),
        ("audioLayer", Value::Layer(Some(7))),
        ("columns", n(24.0)),
        ("rows", n(rows as f64)),
        ("travel", Value::Bool(true)),
        ("travelSeconds", n(2.0)),
    ];
    let p = params(&vals, size);
    let at = |t: f64| {
        let c = ctx(&p, size, t, Some(&host));
        let s = Settings::new(&c);
        let inp = Inputs { audio: pf::audio_rows(&c, &s), ..Default::default() };
        pf::heights(&s, &inp, size, t).1
    };
    // Travel row k (from the front) is grid row rows − 1 − k; one step = 2 s / 20 rows.
    let grid_row = |h: &[f32], k: usize| h[(rows - 1 - k) * 24..(rows - k) * 24].to_vec();
    let (now, before) = (at(3.0), at(2.0));
    assert_eq!(grid_row(&now, 10), grid_row(&before, 0));
    assert_ne!(grid_row(&now, 10), grid_row(&now, 0), "the rows differ (the pitch moves)");
}

#[test]
fn audio_luma_scales_the_picture_by_the_level_and_silence_is_flat() {
    let img = Image::filled(48, 27, [0.6, 0.6, 0.6, 1.0]);
    let vals = [("mapTo", e(pf::MAP_AUDIO_LUMA)), ("audioLayer", Value::Layer(Some(7))), ("columns", n(6.0)), ("rows", n(3.0))];
    let size = [48.0, 27.0];
    let p = params(&vals, size);
    let loud = Sound(tone_1k, 0x1110_0001);
    let c = ctx(&p, size, 1.0, Some(&loud));
    let plan = pf::cpu_plan(&c, &Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
    assert!(plan.lifts.iter().all(|v| *v > 30.0 && *v == plan.lifts[0]), "{:?}", plan.lifts);
    let c = ctx(&p, size, 1.0, None);
    let plan = pf::cpu_plan(&c, &Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
    assert!(plan.lifts.iter().all(|v| *v == 0.0), "no sound: flat");
}

#[test]
fn noise_moves_with_time_and_is_deterministic() {
    let black = Image::filled(40, 24, [0.0, 0.0, 0.0, 1.0]);
    let vals = [("noise", n(20.0)), ("noiseSpeed", n(2.0)), ("columns", n(20.0)), ("rows", n(12.0))];
    let size = [40.0, 24.0];
    let p = params(&vals, size);
    let at = |t: f64| pf::cpu_plan(&ctx(&p, size, t, None), &Buf { img: black.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).lifts;
    let (a, b) = (at(0.3), at(0.9));
    assert_eq!(a, at(0.3));
    assert_ne!(a, b);
    assert!(a.iter().all(|v| v.abs() <= 20.0 + 1e-9) && a.iter().any(|v| *v != a[0]));
}

#[test]
fn odd_inputs_do_not_panic() {
    let img = Image::filled(9, 7, [0.4, 0.2, 0.9, 0.5]);
    for vals in [
        vec![("columns", n(f64::NAN)), ("rows", n(1e9)), ("height", n(f64::INFINITY))],
        vec![("camera/distance", n(0.0)), ("camera/fov", n(179.0)), ("camera/tilt", n(-90.0)), ("lineWidth", n(1e9))],
        vec![("mode", e(9)), ("mapTo", e(99)), ("colour", e(5)), ("background", e(7)), ("smoothing", n(1e9)), ("glow", n(400.0))],
        vec![("travel", Value::Bool(true)), ("travelSeconds", n(1e9)), ("mapTo", e(pf::MAP_SPECTRUM)), ("noise", n(1e6))],
    ] {
        let out = render(&vals, &img, 0.4, None);
        assert_eq!((out.width, out.height), (9, 7));
        assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{vals:?}");
    }
    assert!(render(&[], &Image::new(0, 0), 0.0, None).is_empty());
    let one = render(&[], &Image::filled(1, 1, [1.0; 4]), 0.0, None);
    assert_eq!((one.width, one.height), (1, 1));
}

// ---------------------------------------------------------------- Pins, Mesh, light, depth, comp camera

fn plan_of(vals: &[(&str, Value)], img: &Image, host: Option<&dyn EffectHost>) -> pf::Plan {
    let size = [img.width as f64, img.height as f64];
    let p = params(vals, size);
    let c = ctx(&p, size, 0.5, host);
    pf::cpu_plan(&c, &Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 })
}

#[test]
fn pins_keep_a_256_grid_and_meshes_512() {
    let size = [64.0, 36.0];
    for (mode, want) in [(pf::MODE_PINS, 256), (pf::MODE_MESH, 512), (pf::MODE_LINES, 512)] {
        let p = params(&[("mode", e(mode)), ("columns", n(512.0)), ("rows", n(9999.0))], size);
        let s = Settings::new(&ctx(&p, size, 0.0, None));
        assert_eq!((s.cols, s.rows), (want, want), "mode {mode}");
    }
}

#[test]
fn wireframe_mesh_draws_every_grid_edge_exactly_once() {
    let img = Image::filled(64, 36, [0.3, 0.6, 0.2, 1.0]);
    // Lines ▸ Horizontal is ignored by the mesh.
    let vals =
        [("mode", e(pf::MODE_MESH)), ("meshStyle", e(pf::MESH_WIRE)), ("lines", e(pf::LINES_H)), ("columns", n(7.0)), ("rows", n(5.0)), ("depthFade", n(0.0))];
    let plan = plan_of(&vals, &img, None);
    assert!(plan.solids.is_none());
    let sp = &plan.sprites.sprites;
    assert_eq!(sp.len(), 5 * 6 + 7 * 4, "every horizontal and vertical edge");
    let mut keys: Vec<String> = sp
        .iter()
        .map(|s| {
            let Shape::Line { dx, dy } = s.shape else { panic!("a line: {s:?}") };
            // An edge either way round is the same edge.
            let (a, b) = ((s.x, s.y), (s.x + dx, s.y + dy));
            let (a, b) = if (a.0, a.1) <= (b.0, b.1) { (a, b) } else { (b, a) };
            format!("{:.3},{:.3},{:.3},{:.3}", a.0, a.1, b.0, b.1)
        })
        .collect();
    keys.sort();
    let before = keys.len();
    keys.dedup();
    assert_eq!(keys.len(), before, "no edge twice");
}

/// Top down at Distance 100 % the grid covers the layer: a solid mesh fills it with no seam
/// between its triangles.
#[test]
fn a_solid_mesh_is_two_triangles_per_cell_and_leaves_no_seams() {
    let (w, h) = (96u32, 54u32);
    let img = Image::filled(w, h, [0.0, 0.0, 0.0, 1.0]);
    let vals = [
        ("mode", e(pf::MODE_MESH)),
        ("meshStyle", e(pf::MESH_SOLID)),
        ("columns", n(9.0)),
        ("rows", n(6.0)),
        ("colour", e(pf::COLOUR_SOLID)),
        ("light", n(0.0)),
        ("depthFade", n(0.0)),
        ("camera/tilt", n(90.0)),
        ("camera/distance", n(100.0)),
    ];
    let plan = plan_of(&vals, &img, None);
    let so = plan.solids.as_ref().expect("solid items");
    assert_eq!(so.items.len(), 2 * 8 * 5);
    assert!(so.items.iter().all(|it| it.kind == pf::SOLID_POLY && it.n == 3));
    let out = render(&vals, &img, 0.5, None);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let px = out.get(i64::from(x), i64::from(y));
            assert!((px[3] - 1.0).abs() < 1e-5 && (px[0] - 1.0).abs() < 1e-5, "({x}, {y}): {px:?}");
        }
    }
}

#[test]
fn one_bright_pixel_lifts_exactly_its_pin() {
    let mut img = Image::filled(32, 18, [0.0, 0.0, 0.0, 1.0]);
    img.set(5, 7, [1.0, 1.0, 1.0, 1.0]);
    let vals = [
        ("mode", e(pf::MODE_PINS)),
        ("pinShape", e(pf::PIN_BOX)),
        ("columns", n(16.0)),
        ("rows", n(9.0)),
        // A lift of 10 px: the eye stays above the pin's top.
        ("height", n(40.0)),
        ("camera/orbit", n(30.0)),
        ("depthFade", n(0.0)),
    ];
    let plan = plan_of(&vals, &img, None);
    let lifted: Vec<usize> = (0..plan.lifts.len()).filter(|k| plan.lifts[*k] != 0.0).collect();
    assert_eq!(lifted, vec![3 * 16 + 2]);
    // Every flat pin is its top face; the lifted one adds the two sides facing the eye.
    assert!(pf::View::Orbit(pf::Camera::new(&Settings::new(&ctx(&params(&vals, [32.0, 18.0]), [32.0, 18.0], 0.5, None)), [32.0, 18.0])).eye()[1] < -10.0);
    let so = plan.solids.expect("solid items");
    assert_eq!(so.items.len(), 16 * 9 + 2);
}

/// Two pins of the same height in one column, a red one in the front row and a green one in the
/// back row (every other pin is transparent), seen almost edge on: the near pin hides the far one.
#[test]
fn a_near_pin_occludes_a_far_one() {
    let field = |near: bool| {
        let mut img = Image::filled(120, 80, [0.0; 4]);
        for y in 0..80 {
            for x in 40..80 {
                if y < 26 {
                    img.set(x, y, [0.0, 1.0, 0.0, 1.0]);
                } else if y >= 53 && near {
                    img.set(x, y, [1.0, 0.0, 0.0, 1.0]);
                }
            }
        }
        img
    };
    let vals = [
        ("mode", e(pf::MODE_PINS)),
        ("pinSize", n(100.0)),
        ("columns", n(3.0)),
        ("rows", n(3.0)),
        ("mapTo", e(pf::MAP_ALPHA)),
        ("height", n(60.0)),
        ("light", n(0.0)),
        ("depthFade", n(0.0)),
        ("camera/tilt", n(5.0)),
    ];
    // The near pin's front face, 10 px above the target.
    let (x, y) = (60, 30);
    let both = render(&vals, &field(true), 0.0, None);
    let px = both.get(x, y);
    assert!(px[0] > 0.99 && px[1] < 0.01 && px[3] > 0.99, "the near pin's red face: {px:?}");
    let far = render(&vals, &field(false), 0.0, None);
    let px = far.get(x, y);
    assert!(px[1] > 0.99 && px[0] < 0.01, "the far pin is behind it: {px:?}");
}

#[test]
fn cylinders_and_spheres_draw_one_band_and_cap_or_one_disc_per_pin() {
    let img = Image::filled(64, 36, [0.5, 0.5, 0.5, 1.0]);
    // Short pins (lift 5 px): the eye sees their tops.
    let base = [("mode", e(pf::MODE_PINS)), ("columns", n(8.0)), ("rows", n(5.0)), ("height", n(10.0)), ("depthFade", n(0.0)), ("specular", n(60.0))];
    let mut cyl = base.to_vec();
    cyl.push(("pinShape", e(pf::PIN_CYLINDER)));
    let so = plan_of(&cyl, &img, None).solids.expect("solids");
    assert_eq!(so.items.len(), 2 * 40, "the side band and the top cap of each pin");
    assert!(so.max_n >= pf::CIRCLE);
    let mut sph = base.to_vec();
    sph.push(("pinShape", e(pf::PIN_SPHERE)));
    let so = plan_of(&sph, &img, None).solids.expect("solids");
    assert_eq!(so.items.len(), 40);
    assert!(so.items.iter().all(|i| i.kind == pf::SOLID_SPHERE && i.r > 0.0));
}

#[test]
fn a_face_towards_the_light_is_brighter_than_one_at_90_degrees() {
    let size = [64.0, 36.0];
    let p = params(&[("light", n(100.0)), ("specular", n(0.0))], size);
    let s = Settings::new(&ctx(&p, size, 0.0, None));
    let l = pf::light_dir(&s);
    // A normal at 90° to the light (in its vertical plane).
    let side = {
        let c = [l[1] * l[0], -(l[0] * l[0] + l[2] * l[2]), l[1] * l[2]];
        let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        [c[0] / len, c[1] / len, c[2] / len]
    };
    let eye = [0.0, -500.0, 300.0];
    let rgb = [0.5, 0.5, 0.5];
    let lit = pf::face_colour(&s, rgb, l, [0.0; 3], eye);
    let dark = pf::face_colour(&s, rgb, side, [0.0; 3], eye);
    assert!(lit[0] > dark[0] + 0.3, "{lit:?} vs {dark:?}");
    // Light 100 %: a face at 90° gets no light at all.
    assert!(dark[0].abs() < 1e-6, "{dark:?}");
}

#[test]
fn specular_0_is_lambert_only() {
    let size = [64.0, 36.0];
    let at = |spec: f64| {
        let p = params(&[("light", n(60.0)), ("specular", n(spec)), ("shininess", n(8.0))], size);
        Settings::new(&ctx(&p, size, 0.0, None))
    };
    let s0 = at(0.0);
    let l = pf::light_dir(&s0);
    // The eye at the light's mirror image about an up-facing face: the highlight's spot.
    let n_up = [0.0, -1.0, 0.0];
    let eye = [-l[0] * 400.0, l[1] * 400.0, -l[2] * 400.0];
    let rgb = [0.4, 0.2, 0.1];
    // The flat field's Lambert term is normalised to 1.
    let flat = pf::face_colour(&s0, rgb, n_up, [0.0; 3], eye);
    for c in 0..3 {
        assert!((flat[c] - rgb[c]).abs() < 1e-6, "{flat:?}");
    }
    let shiny = pf::face_colour(&at(80.0), rgb, n_up, [0.0; 3], eye);
    assert!(shiny.iter().zip(flat).all(|(a, b)| *a > b + 0.5), "the highlight adds white: {shiny:?} vs {flat:?}");
}

/// A comp whose camera is `m` (layer pixels → layer pixels); `layer`: an active camera layer.
struct Cam {
    m: [[f64; 4]; 3],
    layer: bool,
}

impl EffectHost for Cam {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn comp_scene(&self) -> Option<effectcraft_effects::CompScene> {
        Some(effectcraft_effects::CompScene { camera: Some(self.m), camera_layer: self.layer, light: None })
    }
}

/// A camera 500 px in front of the layer, looking at it off-centre.
const CAM: [[f64; 4]; 3] = [[500.0, 0.0, 80.0, 1500.0], [0.0, 520.0, 45.0, -800.0], [0.0, 0.0, 1.0, 500.0]];

#[test]
fn the_comp_camera_projects_a_known_grid_point() {
    let mut img = Image::filled(160, 90, [0.0, 0.0, 0.0, 1.0]);
    for x in 0..80 {
        for y in 0..45 {
            img.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        }
    }
    let size = [160.0, 90.0];
    let host = Cam { m: CAM, layer: true };
    let vals =
        [("mode", e(pf::MODE_POINTS)), ("useCompCamera", Value::Bool(true)), ("columns", n(4.0)), ("rows", n(3.0)), ("height", n(50.0)), ("depthFade", n(0.0))];
    let plan = plan_of(&vals, &img, Some(&host));
    assert_eq!(plan.sprites.sprites.len(), 12);
    for k in 0..12 {
        let (i, j) = (k % 4, k / 4);
        let q = pf::View::layer_point(pf::vertex(i, j, 4, 3, size, plan.lifts[k]), size);
        let r: Vec<f64> = CAM.iter().map(|m| m[0] * q[0] + m[1] * q[1] + m[2] * q[2] + m[3]).collect();
        let want = [r[0] / r[2], r[1] / r[2]];
        assert!(
            plan.sprites.sprites.iter().any(|s| (f64::from(s.x) - want[0]).abs() <= 0.5 && (f64::from(s.y) - want[1]).abs() <= 0.5),
            "vertex ({i}, {j}) at {want:?}"
        );
    }
    assert!(plan.lifts[0] > 40.0 && plan.lifts[11] == 0.0, "the top-left corner is lifted: {:?}", plan.lifts);
}

#[test]
fn without_a_camera_layer_the_orbit_camera_is_used() {
    let img = Image::filled(64, 36, [0.4, 0.4, 0.4, 1.0]);
    let base = [("mode", e(pf::MODE_POINTS)), ("columns", n(6.0)), ("rows", n(4.0))];
    let orbit = format!("{:?}", plan_of(&base, &img, None).sprites);
    let mut on = base.to_vec();
    on.push(("useCompCamera", Value::Bool(true)));
    assert_eq!(format!("{:?}", plan_of(&on, &img, Some(&Cam { m: CAM, layer: false })).sprites), orbit, "the comp's default view");
    assert_eq!(format!("{:?}", plan_of(&on, &img, None).sprites), orbit, "no host");
    assert_ne!(format!("{:?}", plan_of(&on, &img, Some(&Cam { m: CAM, layer: true })).sprites), orbit, "a camera layer");
}

#[test]
fn pins_and_meshes_take_odd_inputs() {
    let img = Image::filled(9, 7, [0.4, 0.2, 0.9, 0.5]);
    for shape in [pf::PIN_BOX, pf::PIN_CYLINDER, pf::PIN_SPHERE, 9] {
        for vals in [
            vec![("mode", e(pf::MODE_PINS)), ("pinShape", e(shape)), ("pinSize", n(f64::NAN)), ("height", n(1e9))],
            vec![("mode", e(pf::MODE_PINS)), ("pinShape", e(shape)), ("camera/tilt", n(-90.0)), ("camera/distance", n(1.0)), ("shininess", n(1e9))],
            vec![("mode", e(pf::MODE_MESH)), ("meshStyle", e(shape)), ("camera/tilt", n(0.0)), ("specular", n(100.0)), ("glow", n(200.0))],
            vec![("mode", e(pf::MODE_PINS)), ("pinShape", e(shape)), ("useCompCamera", Value::Bool(true)), ("mapTo", e(pf::MAP_DEPTH))],
        ] {
            let out = render(&vals, &img, 0.4, Some(&Cam { m: CAM, layer: true }));
            assert_eq!((out.width, out.height), (9, 7));
            assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{vals:?}");
        }
    }
    // A camera that sees the layer from behind: the orbit camera.
    let behind = Cam { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -10.0]], layer: true };
    let out = render(&[("mode", e(pf::MODE_MESH)), ("useCompCamera", Value::Bool(true))], &img, 0.0, Some(&behind));
    assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())));
}

/// Use Comp Camera hides the orbit rows in Effect Controls, and the
/// viewer's orbit ring with them (it edited a camera the frame no longer uses).
#[test]
fn use_comp_camera_hides_the_orbit_ring() {
    use effectcraft_effects::handles;
    assert!(matches!(handles::handles(ID), [handles::Handle::Orbit { .. }]));
    for (on, want) in [(None, true), (Some(false), true), (Some(true), false)] {
        let value = |id: &str| (id == pf::USE_COMP_CAMERA).then_some(on.map(Value::Bool)).flatten();
        assert_eq!(handles::visible(ID, 0, &value), want, "Use Comp Camera {on:?}");
        // The ring follows the rows Effect Controls shows.
        let shown = pf::shown(pf::ORBIT, &|_| 0, &|id| id == pf::USE_COMP_CAMERA && on == Some(true));
        assert_eq!(shown, want);
    }
}
