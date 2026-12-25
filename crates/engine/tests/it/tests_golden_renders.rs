//! Golden renders — the safety net for making every comp a
//! sequence and removing the layer timeline. Fixed frames of a few projects, rendered on the CPU
//! renderer at a small scale, must stay identical to the stored expectations:
//!
//! - the demo project's three comps (`file.openDemoProject`);
//! - a built-in Home template (`templates.create`);
//! - a purpose-built plain-comp project ("Golden": masks, a parenting chain to a null, alpha and
//!   luma track mattes, a classic 3D camera and light with 3D layers, expressions, a text animator,
//!   a shape with fill/stroke/trim paths, a Paint stroke, an adjustment layer, a precomp, time
//!   remapping, blend modes and motion blur), every piece made by an engine command;
//! - a sequence: clips on two video tracks, a dissolve, an adjustment clip, a title and a nested
//!   sequence;
//! - a synthetic Filmora project (`file.importFilmora`).
//!
//! Footage is procedural (no files are read: [`Synth`] draws each frame from the footage's file
//! name and the frame number), so the projects need no media.
//!
//! The expectations live in `tests/data/golden/<case>.json`: per frame the comp, time and size,
//! an FNV-1a 64 hash of the frame quantised to 8-bit RGBA, and a 32-pixel-wide thumbnail (hex
//! RGBA) that explains a failure (where the picture changed and by how much). After a change
//! that is meant to change the picture, regenerate them with
//! `UPDATE_GOLDEN=1 cargo test -p effectcraft-engine --profile gate --test it golden_` and review the
//! diff. A failing frame is written as a PNG to the test target's temp dir (the path is in the
//! failure message); `GOLDEN_FRAMES=1` writes every frame there (`golden-frames/`) to look at.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId};
use effectcraft_render::{FootageSource, Image, RenderOpts};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

// ------------------------------------------------------------------------------------- media

/// `*.png`: a 640×360 still; anything else: a 10 s 640×360 30 fps movie without sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let still = path.ends_with(".png");
        Ok(Footage {
            path: path.to_string(),
            kind: if still { FootageKind::Still } else { FootageKind::Video },
            width: 640,
            height: 360,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(if still { 0.0 } else { 10.0 }),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Procedural footage: a gradient in a colour picked by the file name (not its folder), a faint
/// checkerboard and a white square that moves one step per source frame (so time remapping,
/// trims and transitions show in the picture).
struct Synth;
impl FootageSource for Synth {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let name = f.path.rsplit(['/', '\\']).next().unwrap_or(&f.path);
        let seed = fnv(name.as_bytes());
        let (w, h) = (f.width.max(1), f.height.max(1));
        let fps = f.frame_rate.as_f64().max(1.0);
        let frame = if f.kind == FootageKind::Still { 0 } else { (t.seconds() * fps + 1e-6).floor().max(0.0) as i64 };
        let hue = [(seed & 0xff) as f32 / 255.0, ((seed >> 8) & 0xff) as f32 / 255.0, ((seed >> 16) & 0xff) as f32 / 255.0];
        let side = i64::from(h / 4);
        let sx = (frame * 9).rem_euclid(i64::from(w) - side);
        let sy = i64::from(h) / 3;
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let g = x as f32 / w as f32;
                let check = if ((x / 16) + (y / 16)) % 2 == 0 { 0.06 } else { 0.0 };
                let mut px = [0.15 + 0.7 * hue[0] * g + check, 0.15 + 0.7 * hue[1] * (1.0 - g) + check, 0.2 + 0.6 * hue[2] + check, 1.0];
                let (xi, yi) = (i64::from(x), i64::from(y));
                if xi >= sx && xi < sx + side && yi >= sy && yi < sy + side {
                    px = [0.95, 0.95, 0.95, 1.0];
                }
                img.set(x, y, px);
            }
        }
        Some(Arc::new(img))
    }
}

pub(crate) fn session() -> Session {
    Session {
        importer: Some(Arc::new(Media)),
        footage: Arc::new(Synth),
        expr: Some(Arc::new(effectcraft_expr::Expressions)),
        expr_check: Some(effectcraft_expr::check_syntax),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------- command helpers

/// Run a command; a failure names the command and its params.
pub(crate) fn ex(s: &mut Session, cmd: &str, p: Value) -> Value {
    match s.execute(cmd, p.clone()) {
        Ok(v) => v,
        Err(e) => panic!("{cmd} {p}: {e}"),
    }
}

pub(crate) fn layer_of(v: &Value) -> u64 {
    v["layer"].as_u64().unwrap_or_else(|| panic!("no layer in {v}"))
}

/// Every property path of a layer (for failure messages).
pub(crate) fn paths(s: &mut Session, layer: u64) -> Vec<String> {
    fn walk(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Object(m) => {
                if let Some(Value::String(p)) = m.get("path") {
                    out.push(p.clone());
                }
                m.values().for_each(|c| walk(c, out));
            }
            Value::Array(a) => a.iter().for_each(|c| walk(c, out)),
            _ => {}
        }
    }
    let mut out = vec![];
    if let Ok(t) = s.execute("layer.tree", json!({"layer": layer})) {
        walk(&t, &mut out);
    }
    out
}

/// `prop.set`; a failure lists the layer's property paths.
pub(crate) fn set(s: &mut Session, layer: u64, path: &str, value: Value) {
    if let Err(e) = s.execute("prop.set", json!({"layer": layer, "path": path, "value": value})) {
        panic!("prop.set {path} = {value}: {e}\npaths: {:?}", paths(s, layer));
    }
}

/// Keyframes `(seconds, value)` on a property (layer time).
pub(crate) fn keys(s: &mut Session, layer: u64, path: &str, list: &[(f64, Value)]) {
    for (t, v) in list {
        if let Err(e) = s.execute("prop.addKey", json!({"layer": layer, "path": path, "time": t, "value": v})) {
            panic!("prop.addKey {path} @ {t} = {v}: {e}\npaths: {:?}", paths(s, layer));
        }
    }
}

fn comp_named(s: &Session, name: &str) -> ItemId {
    s.project
        .items
        .values()
        .find(|i| i.name == name && matches!(i.kind, effectcraft_project::ItemKind::Comp(_)))
        .map(|i| i.id)
        .unwrap_or_else(|| panic!("no comp {name}"))
}

// -------------------------------------------------------------------------------- the check

const THUMB_W: u32 = 32;

/// One rendered frame, quantised to 8-bit RGBA.
struct Shot {
    comp: String,
    time: f64,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Shot {
    fn hash(&self) -> String {
        let mut b = Vec::with_capacity(self.rgba.len() + 8);
        b.extend_from_slice(&self.width.to_le_bytes());
        b.extend_from_slice(&self.height.to_le_bytes());
        b.extend_from_slice(&self.rgba);
        format!("{:016x}", fnv(&b))
    }

    /// A box-filtered thumbnail `THUMB_W` wide, as (width, height, RGBA).
    fn thumb(&self) -> (u32, u32, Vec<u8>) {
        let tw = THUMB_W.min(self.width).max(1);
        let th = ((f64::from(self.height) * f64::from(tw) / f64::from(self.width)).round() as u32).max(1);
        let mut out = Vec::with_capacity((tw * th * 4) as usize);
        for ty in 0..th {
            let (y0, y1) = (ty * self.height / th, ((ty + 1) * self.height / th).max(ty * self.height / th + 1));
            for tx in 0..tw {
                let (x0, x1) = (tx * self.width / tw, ((tx + 1) * self.width / tw).max(tx * self.width / tw + 1));
                let mut sum = [0u64; 4];
                for y in y0..y1.min(self.height) {
                    for x in x0..x1.min(self.width) {
                        let i = ((y * self.width + x) * 4) as usize;
                        for c in 0..4 {
                            sum[c] += u64::from(self.rgba[i + c]);
                        }
                    }
                }
                let n = u64::from((y1.min(self.height) - y0) * (x1.min(self.width) - x0)).max(1);
                out.extend(sum.map(|v| ((v + n / 2) / n) as u8));
            }
        }
        (tw, th, out)
    }

    fn json(&self) -> Value {
        let (tw, th, thumb) = self.thumb();
        let mut hex = String::with_capacity(thumb.len() * 2);
        for b in &thumb {
            let _ = write!(hex, "{b:02x}");
        }
        json!({"comp": self.comp, "time": self.time, "width": self.width, "height": self.height, "hash": self.hash(), "thumbWidth": tw, "thumbHeight": th, "thumb": hex})
    }
}

/// Render `comp` at each time (seconds, snapped to its frames) at `scale`.
fn shoot(s: &Session, comp: &str, times: &[f64], scale: f64) -> Vec<Shot> {
    let cid = comp_named(s, comp);
    let rate = s.project.comp(cid).map(|c| c.frame_rate).unwrap_or(FrameRate::FPS_30);
    times
        .iter()
        .map(|&sec| {
            let t = rate.snap_nearest(Tick::from_seconds_f64(sec));
            let img = s.render(cid, t, RenderOpts { scale, ..Default::default() });
            let rgba = img.data.iter().flat_map(|p| p.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
            Shot { comp: comp.to_string(), time: sec, width: img.width, height: img.height, rgba }
        })
        .collect()
}

fn golden_path(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join("golden").join(format!("{case}.json"))
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).filter_map(|i| s.get(i * 2..i * 2 + 2).and_then(|h| u8::from_str_radix(h, 16).ok())).collect()
}

/// Where a frame is written for a look (`folder` in the test target's temp dir).
fn dump(folder: &str, case: &str, shot: &Shot) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(folder);
    let _ = std::fs::create_dir_all(&dir);
    let safe: String = shot.comp.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let path = dir.join(format!("{case}-{safe}-{:.3}.png", shot.time));
    if let Some(img) = image::RgbaImage::from_raw(shot.width, shot.height, shot.rgba.clone()) {
        let _ = img.save(&path);
    }
    path
}

/// Compare the shots with `tests/data/golden/<case>.json`, or write it with `UPDATE_GOLDEN=1`.
fn check(case: &str, note: &str, scale: f64, shots: &[Shot]) {
    let path = golden_path(case);
    let actual: Vec<Value> = shots.iter().map(Shot::json).collect();
    // `GOLDEN_FRAMES=1` writes every frame as a PNG, to look at what the expectations hold.
    if std::env::var_os("GOLDEN_FRAMES").is_some_and(|v| v == "1") {
        for shot in shots {
            dump("golden-frames", case, shot);
        }
    }
    if std::env::var_os("UPDATE_GOLDEN").is_some_and(|v| v == "1") {
        let doc = json!({"case": case, "note": note, "scale": scale, "frames": actual});
        let mut text = serde_json::to_string_pretty(&doc).unwrap();
        text.push('\n');
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}; write it with UPDATE_GOLDEN=1", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap();
    let expected = doc["frames"].as_array().cloned().unwrap_or_default();
    let mut report = String::new();
    if expected.len() != actual.len() {
        let _ = writeln!(report, "{} frames rendered, {} expected (UPDATE_GOLDEN=1 rewrites the list)", actual.len(), expected.len());
    }
    for (shot, (a, e)) in shots.iter().zip(actual.iter().zip(&expected)) {
        let what = format!("{} @ {} s", shot.comp, shot.time);
        if a["comp"] != e["comp"] || a["time"] != e["time"] {
            let _ = writeln!(report, "{what}: expected {} @ {} (the frame list changed)", e["comp"], e["time"]);
            continue;
        }
        if a["width"] != e["width"] || a["height"] != e["height"] {
            let _ = writeln!(report, "{what}: size {}×{}, expected {}×{}", a["width"], a["height"], e["width"], e["height"]);
            continue;
        }
        if a["hash"] == e["hash"] {
            continue;
        }
        // Explain it with the thumbnails: the largest change and where it is.
        let (ta, te) = (unhex(a["thumb"].as_str().unwrap_or("")), unhex(e["thumb"].as_str().unwrap_or("")));
        let tw = a["thumbWidth"].as_u64().unwrap_or(1).max(1) as usize;
        let (mut worst, mut at, mut sum) = (0u8, 0usize, 0u64);
        for (i, (x, y)) in ta.iter().zip(&te).enumerate() {
            let d = x.abs_diff(*y);
            sum += u64::from(d);
            if d > worst {
                (worst, at) = (d, i / 4);
            }
        }
        let mean = sum as f64 / ta.len().max(1) as f64;
        let png = dump("golden-failures", case, shot);
        let _ = writeln!(
            report,
            "{what}: pixels changed (hash {} → {}); thumbnail: largest change {worst}/255 at cell ({}, {}) of {tw} wide, mean {mean:.2}; frame written to {}",
            e["hash"],
            a["hash"],
            at % tw,
            at / tw,
            png.display()
        );
    }
    assert!(report.is_empty(), "golden renders `{case}` differ from {}:\n{report}", path.display());
}

/// Times at 10 %, 35 %, 60 % and 85 % of a comp's duration.
fn spread(s: &Session, comp: &str) -> Vec<f64> {
    let cid = comp_named(s, comp);
    let d = s.project.comp(cid).map(|c| c.duration.seconds()).unwrap_or(1.0);
    [0.1, 0.35, 0.6, 0.85].iter().map(|f| (d * f * 1000.0).round() / 1000.0).collect()
}

// ------------------------------------------------------------------------------------ cases

/// The demo project's three comps (plain comps today).
#[test]
fn golden_demo_project() {
    let mut s = session();
    ex(&mut s, "file.openDemoProject", json!({}));
    let mut shots = vec![];
    for comp in ["Hollistic Intro", "3D Showcase", "Lower Third"] {
        let times = spread(&s, comp);
        shots.extend(shoot(&s, comp, &times, 0.25));
    }
    check("demo", "Help ▸ Open Demo Project: its three comps", 0.25, &shots);
}

/// A built-in Home template (Title Card) and one with 3D (3D Text Orbit).
#[test]
fn golden_templates() {
    let mut shots = vec![];
    for id in ["title-card", "text-orbit-3d"] {
        let mut s = session();
        let r = ex(&mut s, "templates.create", json!({"id": id}));
        let cid = ItemId(r["comp"].as_u64().unwrap());
        let name = s.project.item(cid).unwrap().name.clone();
        let times = spread(&s, &name);
        shots.extend(shoot(&s, &name, &times, 0.25));
    }
    check("templates", "templates.create title-card and text-orbit-3d: their main comps", 0.25, &shots);
}

/// The plain-comp golden project (see [`build_golden`]).
#[test]
fn golden_plain_comps() {
    let s = build_golden();
    let mut shots = vec![];
    for comp in ["Golden", "Golden 3D", "Golden Nest"] {
        shots.extend(shoot(&s, comp, &[0.0, 0.5, 1.4, 2.2, 3.5], 0.5));
    }
    check("golden", "the purpose-built plain comps (build_golden)", 0.5, &shots);
    // Hollistic: built as sequences (what comp.new makes now), the same frames.
    let s = build_golden_new();
    let mut shots = vec![];
    for comp in ["Golden", "Golden 3D", "Golden Nest"] {
        shots.extend(shoot(&s, comp, &[0.0, 0.5, 1.4, 2.2, 3.5], 0.5));
    }
    check("golden", "the purpose-built comps built as sequences (build_golden_new)", 0.5, &shots);
}

/// The sequence (Edit view) project (see [`build_sequence`]).
#[test]
fn golden_sequence() {
    let s = build_sequence();
    let mut shots = shoot(&s, "Golden Edit", &[0.5, 2.5, 3.2, 4.6, 7.0], 0.5);
    shots.extend(shoot(&s, "Golden Nested", &[0.5, 1.5], 0.5));
    check("sequence", "the purpose-built sequence (build_sequence)", 0.5, &shots);
}

/// A synthetic Filmora project: two clips with a dissolve on V1, a half-size clip on V2, a title.
#[test]
fn golden_filmora() {
    let dir = tempfile::tempdir().unwrap();
    let path = filmora_fixture(dir.path());
    let mut s = session();
    let r = ex(&mut s, "file.importFilmora", json!({"path": path}));
    let cid = ItemId(r["comp"].as_u64().unwrap());
    let name = s.project.item(cid).unwrap().name.clone();
    let shots = shoot(&s, &name, &[0.4, 1.9, 2.4, 3.6], 0.25);
    check("filmora", "file.importFilmora of a synthetic .wfp (filmora_fixture)", 0.25, &shots);
}

/// The same frames come out of a second, separately built project (the builders and the
/// renderer hold no hidden state), and on one rayon thread as on many.
#[test]
fn golden_renders_are_repeatable() {
    let render = |s: &Session| shoot(s, "Golden", &[0.5, 2.2], 0.5).iter().map(Shot::hash).collect::<Vec<_>>();
    let a = render(&build_golden());
    let b = render(&build_golden());
    assert_eq!(a, b, "two builds of the golden project render differently");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let one = pool.install(|| render(&build_golden()));
    assert_eq!(a, one, "one rendering thread gives other pixels than many");
}

// ---------------------------------------------------------------------------- the builders

/// The plain-comp golden project, every piece made by a command:
///
/// - "Golden Nest" (precomp): a wiggling solid (expression, fixed by its seed) and a painted solid
///   (Paint brush stroke), moved there by `layer.precompose`;
/// - "Golden 3D": a two-node camera with an animated position, a spot light casting shadows, a
///   3D floor and two 3D cards (one rotating by expression), a 2D layer between them;
/// - "Golden": time-remapped footage (backwards), a solid with an Add mask and a feathered
///   Subtract mask in Screen mode, a null → shape → solid parenting chain (the shape with fill,
///   stroke and animated trim paths; the solid motion blurred), an alpha matte (text over a
///   gradient), a luma matte (a ramp over footage), a text layer with a position/opacity
///   animator and keyed range, the precomp, the 3D comp as a layer, and a masked adjustment
///   layer with a blur in Multiply mode.
pub(crate) fn build_golden() -> Session {
    build_golden_as(true)
}

/// [`build_golden`] with its comps made as `comp.new` makes them now (sequences, every layer a
/// clip as it is made), not turned back into plain comps.
pub(crate) fn build_golden_new() -> Session {
    build_golden_as(false)
}

fn build_golden_as(plain: bool) -> Session {
    // Hollistic: `comp.new` makes a sequence; the plain comps are made the old way.
    let plain_comp = |s: &mut Session, id: u64| {
        if plain {
            ex(s, "sequence.convert", json!({"comp": id, "on": false}));
        }
    };
    let mut s = session();
    let plate = ex(&mut s, "file.import", json!({"paths": ["/golden/plate.mp4"]}))["items"][0].as_u64().unwrap();
    let grade = ex(&mut s, "file.import", json!({"paths": ["/golden/grade.mp4"]}))["items"][0].as_u64().unwrap();

    // ---- Golden 3D
    let c3 = ex(
        &mut s,
        "comp.new",
        json!({"name": "Golden 3D", "width": 640, "height": 360, "frameRate": 30, "duration": 4, "background": [0.05, 0.05, 0.08]}),
    )["comp"]
        .as_u64()
        .unwrap();
    plain_comp(&mut s, c3);
    let floor = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Floor", "color": "#808890", "width": 800, "height": 800})));
    ex(&mut s, "layer.setSwitch", json!({"layers": [floor], "switch": "threeD", "value": true}));
    set(&mut s, floor, "transform/rotationX", json!(90));
    set(&mut s, floor, "transform/position", json!([320, 300, 0]));
    let card = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Card A", "color": "#d04040", "width": 160, "height": 100})));
    ex(&mut s, "layer.setSwitch", json!({"layers": [card], "switch": "threeD", "value": true}));
    set(&mut s, card, "transform/position", json!([250, 200, 0]));
    keys(&mut s, card, "transform/rotationY", &[(0.0, json!(-30)), (3.5, json!(60))]);
    ex(&mut s, "layer.castsShadows", json!({"layers": [card], "value": true}));
    let flat = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Flat 2D", "color": "#40c0a0", "width": 80, "height": 80})));
    set(&mut s, flat, "transform/position", json!([560, 60]));
    let card_b = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Card B", "color": "#4060d0", "width": 120, "height": 120})));
    ex(&mut s, "layer.setSwitch", json!({"layers": [card_b], "switch": "threeD", "value": true}));
    set(&mut s, card_b, "transform/position", json!([400, 180, 120]));
    ex(&mut s, "prop.setExpression", json!({"layer": card_b, "path": "transform/rotation", "expression": "time * 45"}));
    ex(&mut s, "layer.castsShadows", json!({"layers": [card_b], "value": true}));
    let light = layer_of(&ex(
        &mut s,
        "layer.newLight",
        json!({"kind": "Spot", "name": "Key", "intensity": 140, "coneAngle": 80, "castsShadows": true, "position": [200, -100, -300], "poi": [320, 220, 0]}),
    ));
    let _ = light;
    let cam = layer_of(&ex(&mut s, "layer.newCamera", json!({"name": "Cam", "preset": "35mm", "position": [320, 120, -700], "poi": [320, 200, 0]})));
    keys(&mut s, cam, "transform/position", &[(0.0, json!([320, 120, -700])), (4.0, json!([420, 60, -560]))]);

    // ---- Golden (main)
    let main =
        ex(&mut s, "comp.new", json!({"name": "Golden", "width": 640, "height": 360, "frameRate": 30, "duration": 4, "background": [0.1, 0.1, 0.14]}))["comp"]
            .as_u64()
            .unwrap();
    plain_comp(&mut s, main);
    // Time-remapped footage: plays from 3 s back to 0.5 s.
    let bg = layer_of(&ex(&mut s, "layer.addItem", json!({"item": plate})));
    ex(&mut s, "layer.enableTimeRemap", json!({"layers": [bg], "value": true}));
    keys(&mut s, bg, "timeRemap", &[(0.0, json!(3.0)), (4.0, json!(0.5))]);

    // The 3D comp as a layer, half transparent.
    let three = layer_of(&ex(&mut s, "layer.addItem", json!({"item": c3})));
    set(&mut s, three, "transform/opacity", json!(70));

    // Masks: Add rectangle, feathered Subtract ellipse; Screen mode.
    let masked = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Masked", "color": "#e08020"})));
    ex(&mut s, "layer.addMask", json!({"layer": masked, "shape": "rect", "rect": [40, 30, 260, 180]}));
    ex(&mut s, "layer.addMask", json!({"layer": masked, "shape": "ellipse", "rect": [110, 70, 120, 110], "mode": "Subtract"}));
    set(&mut s, masked, "masks/#2/feather", json!([18, 18]));
    keys(&mut s, masked, "masks/#1/expansion", &[(0.0, json!(0)), (4.0, json!(-20))]);
    ex(&mut s, "layer.setBlendMode", json!({"layers": [masked], "mode": "Screen"}));

    // Parenting chain: null → shape → solid (motion blurred).
    let rig = layer_of(&ex(&mut s, "layer.newNull", json!({"name": "Rig"})));
    set(&mut s, rig, "transform/position", json!([470, 120]));
    keys(&mut s, rig, "transform/rotation", &[(0.0, json!(0)), (4.0, json!(120))]);
    let star = ex(&mut s, "layer.newShape", json!({"kind": "star", "name": "Star", "size": 90, "fill": "#f0d020", "stroke": "#202020", "strokeWidth": 6}));
    let star = layer_of(&star);
    let trim = ex(&mut s, "layer.addShapeItem", json!({"layer": star, "kind": "trim"}));
    let trim_path = trim["path"].as_str().unwrap_or_else(|| panic!("no trim path in {trim}")).to_string();
    keys(&mut s, star, &format!("{trim_path}/end"), &[(0.0, json!(10)), (3.0, json!(100))]);
    ex(&mut s, "layer.setParent", json!({"layers": [star], "parent": rig}));
    set(&mut s, star, "transform/position", json!([80, 0]));
    let moon = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Moon", "color": "#f0f0ff", "width": 30, "height": 30})));
    ex(&mut s, "layer.setParent", json!({"layers": [moon], "parent": star}));
    set(&mut s, moon, "transform/position", json!([60, 0]));
    keys(&mut s, moon, "transform/rotation", &[(0.0, json!(0)), (4.0, json!(720))]);
    ex(&mut s, "layer.setSwitch", json!({"layers": [moon], "switch": "motionBlur", "value": true}));
    ex(&mut s, "comp.setSwitch", json!({"switch": "motionBlur", "value": true}));

    // Alpha matte: big text over a gradient solid.
    let ramp = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Ramp Fill", "color": "#000000"})));
    ex(&mut s, "effect.apply", json!({"layers": [ramp], "effect": "ec.generate.gradientramp"}));
    let matte = layer_of(&ex(&mut s, "layer.newText", json!({"text": "MATTE", "size": 110, "fill": "#ffffff", "position": [320, 330]})));
    ex(&mut s, "layer.setTrackMatte", json!({"layer": ramp, "matte": matte, "kind": "alpha"}));

    // Luma matte: footage seen through a moving ramp's brightness.
    let lumafill = layer_of(&ex(&mut s, "layer.addItem", json!({"item": grade})));
    set(&mut s, lumafill, "transform/scale", json!([50, 50]));
    set(&mut s, lumafill, "transform/position", json!([500, 280]));
    let luma = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Luma Key", "color": "#000000"})));
    ex(&mut s, "effect.apply", json!({"layers": [luma], "effect": "ec.generate.gradientramp"}));
    ex(&mut s, "layer.setTrackMatte", json!({"layer": lumafill, "matte": luma, "kind": "luma"}));

    // Text with an animator (position + opacity) whose range start is keyed.
    let title = layer_of(&ex(&mut s, "layer.newText", json!({"text": "Golden frames", "size": 48, "fill": "#20e0ff", "position": [200, 60]})));
    ex(&mut s, "layer.addTextAnimator", json!({"layer": title, "properties": ["position", "opacity"]}));
    set(&mut s, title, "text/animators/#1/properties/position", json!([0, -40]));
    set(&mut s, title, "text/animators/#1/properties/opacity", json!(0));
    keys(&mut s, title, "text/animators/#1/selectors/#1/start", &[(0.0, json!(0)), (3.0, json!(100))]);

    // Precomp: a wiggling solid and a painted solid.
    let wig = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Wiggle", "color": "#a040e0", "width": 50, "height": 50})));
    set(&mut s, wig, "transform/position", json!([120, 280]));
    ex(&mut s, "prop.setExpression", json!({"layer": wig, "path": "transform/position", "expression": "seedRandom(7, true); wiggle(3, 40)"}));
    let canvas = layer_of(&ex(&mut s, "layer.newSolid", json!({"name": "Canvas", "color": "#204030", "width": 200, "height": 120})));
    set(&mut s, canvas, "transform/position", json!([180, 250]));
    ex(
        &mut s,
        "paint.stroke",
        json!({"layer": canvas, "kind": "brush", "points": [[20, 20], [60, 80], [120, 40], [180, 100]], "time": 0, "color": [1, 0.3, 0.6, 1], "diameter": 14, "hardness": 80, "durationMode": "constant"}),
    );
    ex(&mut s, "layer.precompose", json!({"layers": [wig, canvas], "name": "Golden Nest", "mode": "move", "adjustDuration": true}));

    // A masked adjustment layer with a blur, in Multiply mode.
    let adj = layer_of(&ex(&mut s, "layer.newAdjustment", json!({"name": "Adjust"})));
    ex(&mut s, "effect.apply", json!({"layers": [adj], "effect": "ec.blur.gaussian"}));
    set(&mut s, adj, "effects/#1/blurriness", json!(6));
    ex(&mut s, "layer.addMask", json!({"layer": adj, "shape": "rect", "rect": [0, 0, 320, 360]}));
    ex(&mut s, "layer.setBlendMode", json!({"layers": [adj], "mode": "Multiply"}));

    // The pieces are really there (a command that silently did nothing would weaken the check).
    let comp = s.project.comp(ItemId(main)).unwrap();
    let get = |id: u64| comp.layer(effectcraft_project::LayerId(id)).unwrap_or_else(|| panic!("layer {id} missing from Golden"));
    assert_eq!(comp.edit.is_none(), plain, "Golden is a plain comp, or a sequence as comp.new makes it now");
    assert!(get(bg).props.get("timeRemap").is_some(), "time remapping");
    assert_eq!(get(masked).props.group("masks").map(|m| m.groups().count()), Some(2), "two masks");
    assert_eq!((get(star).parent, get(moon).parent), (Some(effectcraft_project::LayerId(rig)), Some(effectcraft_project::LayerId(star))), "parenting chain");
    assert!(get(ramp).track_matte.is_some() && get(lumafill).track_matte.is_some(), "track mattes");
    assert!(get(moon).switches.motion_blur && comp.enable_motion_blur, "motion blur");
    assert!(get(adj).switches.adjustment, "adjustment layer");
    assert!(comp.layers.iter().any(|l| matches!(l.source, effectcraft_project::LayerSource::Comp { .. }) && l.name == "Golden Nest"), "the precomp layer");
    let c3 = s.project.comp(ItemId(c3)).unwrap();
    assert!(
        c3.layers.iter().any(|l| l.switches.three_d) && c3.layers.iter().any(|l| matches!(l.source, effectcraft_project::LayerSource::Camera)),
        "3D layers and a camera"
    );
    s
}

/// The sequence (Edit view) golden project:
///
/// - "Golden Nested": a still and a title clip;
/// - "Golden Edit": two movie clips on V1 joined by a dissolve, a still at half size on V2, the
///   nested sequence on V2 later, a title on V3, and an adjustment clip (Hue/Saturation) over
///   part of it on V4.
pub(crate) fn build_sequence() -> Session {
    let mut s = session();
    ex(
        &mut s,
        "project.setup",
        json!({"name": "Golden Edit", "width": 640, "height": 360, "frameRate": 30, "duration": 10, "kind": "sequence", "background": [0.0, 0.0, 0.0]}),
    );
    let master = s.active_comp_id().unwrap().0;
    let a = ex(&mut s, "file.import", json!({"paths": ["/golden/a.mp4"]}))["items"][0].as_u64().unwrap();
    let b = ex(&mut s, "file.import", json!({"paths": ["/golden/b.mp4"]}))["items"][0].as_u64().unwrap();
    let still = ex(&mut s, "file.import", json!({"paths": ["/golden/still.png"]}))["items"][0].as_u64().unwrap();

    // The nested sequence.
    let nest = ex(&mut s, "sequence.new", json!({"name": "Golden Nested", "width": 640, "height": 360, "frameRate": 30, "duration": 3, "open": false}))["comp"]
        .as_u64()
        .unwrap_or_else(|| s.project.items.values().find(|i| i.name == "Golden Nested").map(|i| i.id.0).unwrap());
    ex(&mut s, "clip.add", json!({"comp": nest, "item": still, "lane": 0, "time": 0.0, "in": 0.0, "out": 3.0}));
    ex(&mut s, "clip.addTitle", json!({"comp": nest, "text": "Nested", "time": 0.5, "duration": 2.0, "lane": 1, "size": 60}));

    // V1: a then b, with a dissolve on the cut.
    let ca = layer_of(&ex(&mut s, "clip.add", json!({"comp": master, "item": a, "lane": 0, "time": 0.0, "in": 1.0, "out": 4.0})));
    let cb = layer_of(&ex(&mut s, "clip.add", json!({"comp": master, "item": b, "lane": 0, "time": 3.0, "in": 2.0, "out": 7.0})));
    let _ = ca;
    ex(&mut s, "clip.transition", json!({"comp": master, "layer": cb, "kind": "dissolve", "length": 1.0}));
    // V2: the still at half size, later the nested sequence.
    let st = layer_of(&ex(&mut s, "clip.add", json!({"comp": master, "item": still, "lane": 1, "time": 1.0, "in": 0.0, "out": 2.0})));
    set(&mut s, st, "transform/scale", json!([50, 50]));
    set(&mut s, st, "transform/position", json!([480, 120]));
    ex(&mut s, "clip.add", json!({"comp": master, "item": nest, "lane": 1, "time": 6.0}));
    // V3: a title; V4: an adjustment clip over 2–5 s.
    ex(&mut s, "clip.addTitle", json!({"comp": master, "text": "Edit view", "time": 2.0, "duration": 3.0, "lane": 2, "size": 48}));
    ex(&mut s, "clip.addAdjustment", json!({"comp": master, "time": 2.0, "duration": 3.0, "track": 4, "effect": "ec.color.huesaturation"}));
    let adj = s.active_comp().unwrap().layers.iter().find(|l| l.clip.as_ref().is_some_and(|c| c.video == Some(3))).map(|l| l.id.0).unwrap();
    set(&mut s, adj, "effects/#1/hue", json!(120));
    let comp = s.active_comp().unwrap();
    assert!(comp.layer(effectcraft_project::LayerId(cb)).and_then(|l| l.clip.as_ref()).is_some_and(|c| c.transition_in.is_some()), "the dissolve");
    assert!(comp.layers.iter().any(|l| matches!(l.source, effectcraft_project::LayerSource::Comp { item } if item.0 == nest)), "the nested sequence");
    s
}

/// A synthetic Filmora 9+ project (`.wfp`): V1 two clips of one movie with a dissolve, V2 the
/// other movie at half size and half opacity, V3 a title.
fn filmora_fixture(dir: &std::path::Path) -> String {
    use std::io::Write as _;
    const S: i64 = effectcraft_filmora::UNITS_PER_SECOND;
    let movie = |n: &str| {
        let p = dir.join(n).to_string_lossy().replace('\\', "/");
        std::fs::write(&p, b"synthetic").unwrap();
        p
    };
    let (one, two) = (movie("one.mp4"), movie("two.mp4"));
    let clip = |file: &str, tl: (i64, i64), src: (i64, i64)| json!({"type": 1, "filename": format!("file:/{file}"), "tlBegin": tl.0, "tlEnd": tl.1, "inPoint": src.0, "outPoint": src.1, "effectChainList": []});
    let mut a = clip(&one, (0, 2 * S), (0, 2 * S));
    a["postTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "Dissolve", "tlBegin": 2 * S - S / 2, "tlEnd": 2 * S});
    let mut b = clip(&one, (2 * S, 4 * S), (5 * S, 7 * S));
    b["preTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "", "tlBegin": 2 * S, "tlEnd": 2 * S + S / 2});
    let mut pip = clip(&two, (S, 3 * S), (0, 2 * S));
    pip["pipBuf"] = json!("{\"Opacity\":50.0}");
    pip["effectChainList"] = json!([{"name": "Basic", "effectList": [{"id": "video/effect/transform", "paramList": [
        {"name": "Position_x", "fxParam": {"unValue": 0.25}}, {"name": "Scale_x", "fxParam": {"unValue": 50.0}}, {"name": "Scale_y", "fxParam": {"unValue": 50.0}}]}]}]);
    let script =
        json!({"Text": "Hello", "ViewSize": "1920:1080", "TextData": [{"Basic": {"FontName": "Inter", "FontSize": 60.0, "TextColor": [{"Color": 16776960}]}}]});
    let title = json!({"type": 4, "tlBegin": 0, "tlEnd": 3 * S, "inPoint": 0, "outPoint": 3 * S, "scriptBuf": script.to_string(), "effectChainList": []});
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1}, "trackInfos": [
        {"trackType": 1, "trackTag": 1, "clipList": [a, b]},
        {"trackType": 1, "trackTag": 2, "clipList": [pip]},
        {"trackType": 1, "trackTag": 3, "clipList": [title]},
    ]});
    let info = json!({"project_timeline_resolution": [1920, 1080], "project_timeline_framerate": [30, 1], "timeline_mediaId": "{t}"});
    let wes = json!({"currentTimelineId": 1, "resources": [], "timelineInfos": [main]});
    let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, v) in [("ProjectFolder/project_info.json", info), ("ProjectFolder/Medias/{t}/timeline.wesproj", wes)] {
        w.start_file(name, opts).unwrap();
        w.write_all(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
    let path = dir.join("Golden Edit.wfp");
    std::fs::write(&path, w.finish().unwrap().into_inner()).unwrap();
    path.to_string_lossy().to_string()
}
