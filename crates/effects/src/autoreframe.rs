//! Auto Reframe — keeps the subject of a clip framed in a narrower comp (a 16:9 clip in
//! a 9:16 sequence) by panning the clip under the comp.
//!
//! The clip's own transform fills the comp (Layer ▸ Auto Reframe scales it to the comp's
//! height); this effect only **offsets** the image so the solved window's centre lands on the
//! layer centre, so it never resamples (the GPU path moves the same offset), and keeps only that
//! window ([`kept`]). The analysis (faces,
//! motion, shot cuts per frame, see [`effectcraft_track::reframe`]) is stored as JSON in a hidden
//! parameter; solved paths are cached per analysis and settings, so the sliders re-solve
//! instantly.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_keyframe::Value;
use effectcraft_track::reframe::{self, Analysis, Axis, Path, Settings, Subject};

use crate::{Buf, EffectCtx, EffectSpec, ParamUi, Params, num, p, popup, slider};

pub const ID: &str = "ec.distort.autoreframe";
/// Hidden parameters: the analysis (JSON) and the key of the clip timing it was made for.
pub const ANALYSIS: &str = "analysis";
pub const ANALYSIS_KEY: &str = "analysisKey";
/// Hidden parameter: the Anchor Point before Bake (`[x, y, z]` JSON), empty when not baked.
pub const BAKED: &str = "baked";
/// The COCO class of the "Detected Object" subject.
pub const OBJECT_CLASS: &str = "objectClass";

pub const ASPECTS: [&str; 5] = ["9:16", "1:1", "4:5", "16:9", "4:3"];
pub const SUBJECTS: [&str; 5] = ["Auto", "Faces", "Motion", "Centre", "Detected Object"];
pub const AXES: [&str; 3] = ["Both", "Pan", "Tilt"];
/// Tracking presets (Layer ▸ Auto Reframe's `tracking`): (smoothness, dead zone %, max speed).
pub const PRESETS: [(&str, f64, f64, f64); 3] = [("slower", 80.0, 18.0, 0.3), ("default", 60.0, 12.0, 0.6), ("faster", 35.0, 6.0, 1.2)];

/// Width ÷ height of aspect choice `i`.
pub fn aspect_ratio(i: u32) -> f64 {
    match i {
        1 => 1.0,
        2 => 4.0 / 5.0,
        3 => 16.0 / 9.0,
        4 => 4.0 / 3.0,
        _ => 9.0 / 16.0,
    }
}

/// The aspect choice closest to `w:h`.
pub fn aspect_index(w: f64, h: f64) -> u32 {
    let r = if h > 0.0 { w / h } else { 1.0 };
    (0..ASPECTS.len() as u32).min_by(|a, b| (aspect_ratio(*a) / r).ln().abs().total_cmp(&(aspect_ratio(*b) / r).ln().abs())).unwrap_or(0)
}

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Auto Reframe",
        category: "Distort",
        params: vec![
            p("aspect", "Target Aspect", Value::Enum(0), popup(&ASPECTS)),
            p("subject", "Subject", Value::Enum(0), popup(&SUBJECTS)),
            p("group", "Group Faces", Value::Bool(true), ParamUi::Checkbox),
            p("smoothness", "Smoothness", num(60.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("deadZone", "Dead Zone %", num(12.0), slider(0.0, 40.0, 0.0, 40.0, 0)),
            p("maxSpeed", "Max Speed", num(0.6), slider(0.05, 4.0, 0.05, 2.0, 2)),
            p("eyeLine", "Eye Line %", num(33.0), slider(20.0, 50.0, 20.0, 50.0, 0)),
            p("headRoom", "Head Room %", num(10.0), slider(0.0, 25.0, 0.0, 25.0, 0)),
            p("axis", "Axis", Value::Enum(0), popup(&AXES)),
            // The class the "Detected Object" subject follows (Layer ▸ Detect
            // Objects' boxes).
            p(OBJECT_CLASS, "Object Class", Value::Enum(0), popup(&crate::ai_detect::COCO)),
            p(ANALYSIS, "Analysis", Value::Str(String::new()), ParamUi::Hidden),
            p(ANALYSIS_KEY, "Analysis Key", Value::Str(String::new()), ParamUi::Hidden),
            p(BAKED, "Baked Anchor", Value::Str(String::new()), ParamUi::Hidden),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// The window (normalised source size) a layer of `size` shows in a comp of the aspect: the
/// full height when the source is wider than the target, else the full width.
pub fn window(size: [f64; 2], aspect: f64) -> [f64; 2] {
    let (w, h) = (size[0].max(1.0), size[1].max(1.0));
    let ww = h * aspect / w;
    if ww <= 1.0 { [ww, 1.0] } else { [1.0, (w / aspect / h).min(1.0)] }
}

/// The solver settings of an instance for a layer of `size`.
pub fn settings(params: &Params, size: [f64; 2]) -> Settings {
    let win = window(size, aspect_ratio(params.e("aspect")));
    let mut s = Settings::preset(1, win);
    s.smooth = reframe::smoothness_sigma(params.f("smoothness"));
    s.dead_zone = params.f("deadZone").clamp(0.0, 40.0) / 100.0;
    s.max_speed = params.f("maxSpeed").clamp(0.05, 4.0);
    s.subject = match params.e("subject") {
        1 => Subject::Faces,
        2 => Subject::Motion,
        3 => Subject::Centre,
        4 => Subject::Object(params.e(OBJECT_CLASS).min(crate::ai_detect::COCO.len() as u32 - 1) as u16),
        _ => Subject::Auto,
    };
    s.group = params.get("group").map(Value::as_bool).unwrap_or(true);
    s.eye_line = params.f("eyeLine").clamp(20.0, 50.0) / 100.0;
    s.head_room = params.f("headRoom").clamp(0.0, 25.0) / 100.0;
    s.axis = match params.e("axis") {
        1 => Axis::Pan,
        2 => Axis::Tilt,
        _ => Axis::Both,
    };
    s
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

type Analyses = Mutex<HashMap<u64, Arc<Analysis>>>;
type Paths = Mutex<HashMap<(u64, u64), Arc<Path>>>;

/// The stored analysis of an instance (`None` when not analysed), parsed once per content.
pub fn analysis(params: &Params) -> Option<(u64, Arc<Analysis>)> {
    let j = params.s(ANALYSIS);
    if j.is_empty() {
        return None;
    }
    static C: OnceLock<Analyses> = OnceLock::new();
    let key = fnv(j.as_bytes());
    let c = C.get_or_init(Default::default);
    if let Some(a) = c.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some((key, a.clone()));
    }
    let a = Arc::new(Analysis::from_json(j)?);
    let mut m = c.lock().unwrap_or_else(|e| e.into_inner());
    if m.len() > 8 {
        m.clear();
    }
    m.insert(key, a.clone());
    Some((key, a))
}

/// The solved path of an instance for a layer of `size` (cached per analysis and settings).
pub fn path(params: &Params, size: [f64; 2]) -> Option<Arc<Path>> {
    let (akey, a) = analysis(params)?;
    if a.frames.is_empty() {
        return None;
    }
    let mut s = settings(params, size);
    // "Faces" analysed without a face model has no faces to follow: it frames as
    // Auto (what moves) instead of holding the centre (`reframe.info` says why).
    if s.subject == Subject::Faces && !a.faces {
        s.subject = Subject::Auto;
    }
    let skey = fnv(format!("{s:?}").as_bytes());
    static C: OnceLock<Paths> = OnceLock::new();
    let c = C.get_or_init(Default::default);
    if let Some(p) = c.lock().unwrap_or_else(|e| e.into_inner()).get(&(akey, skey)) {
        return Some(p.clone());
    }
    let p = Arc::new(reframe::solve(&a, &s));
    let mut m = c.lock().unwrap_or_else(|e| e.into_inner());
    if m.len() > 32 {
        m.clear();
    }
    m.insert((akey, skey), p.clone());
    Some(p)
}

/// The note for the "Faces" subject without faces to follow: no face model is
/// loaded (`face_model`), or the analysis was made without one. `None` for every other subject.
pub fn faces_note(params: &Params, face_model: bool) -> Option<&'static str> {
    if params.e("subject") != 1 {
        return None;
    }
    // An analysis made with faces follows them, whatever model is loaded now.
    match (analysis(params).map(|(_, a)| a.faces), face_model) {
        (Some(true), _) | (None, true) => None,
        (Some(false), true) => Some("Faces: analysed without a face model, following Auto: Analyze again"),
        (_, false) => Some("Faces needs a face model (Settings > Face Tracking): following Auto"),
    }
}

/// How far (layer pixels) the image moves at layer time `time`: the window's centre to the
/// layer centre. `None` before the clip is analysed.
pub fn shift(params: &Params, size: [f64; 2], time: f64) -> Option<[f64; 2]> {
    let c = path(params, size)?.at(time)?;
    Some([(0.5 - c[0]) * size[0], (0.5 - c[1]) * size[1]])
}

/// The layer rectangle `[x0, y0, x1, y1]` (layer pixels) the effect keeps:
/// the target aspect's window, which [`shift`] has moved to the layer centre. Only the window
/// leaves the effect, so a transition or an In / Out slide that moves or scales the layer moves
/// the reframed picture: a Push brought the rest of a 16:9 clip across a 9:16 frame from its
/// first frame, and a Zoom In showed the clip's 16:9 strip. Before the analysis the window holds
/// the centre. A baked Auto Reframe (Anchor Point keys, the effect off) still shows the whole layer.
pub fn kept(params: &Params, size: [f64; 2]) -> [f64; 4] {
    let win = window(size, aspect_ratio(params.e("aspect")));
    let (w, h) = (win[0] * size[0], win[1] * size[1]);
    let (cx, cy) = (size[0] / 2.0, size[1] / 2.0);
    [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
}

/// The pixels `(x, y, w, h)` of a buffer (`offset`, `scale`, `img_w` ×
/// `img_h`) that hold the `keep` layer rectangle, its edges rounded out to whole pixels (nothing
/// is resampled, and the frame's edge pixels stay whole) and clipped to the buffer; one
/// transparent pixel outside it when they don't meet.
/// `None` when the buffer already lies inside the rectangle. The CPU (`Image::crop`) and the GPU
/// (`Enc::crop`) crop the same pixels.
pub fn crop_plan(offset: [f64; 2], scale: f64, keep: [f64; 4], img_w: u32, img_h: u32) -> Option<(i64, i64, u32, u32)> {
    let span = |a: f64, b: f64, o: f64, len: u32| {
        // (A hair of slack: an edge on a pixel boundary up to float noise takes no extra pixel.)
        let (a, b) = ((a * scale + o + 1e-6).floor().max(0.0), (b * scale + o - 1e-6).ceil().min(len as f64));
        // (`max` / `min` drop a NaN for the buffer's own edge.)
        if b > a { (a as i64, (b - a) as u32) } else { (-1, 1) }
    };
    let (x, w) = span(keep[0], keep[2], offset[0], img_w);
    let (y, h) = span(keep[1], keep[3], offset[1], img_h);
    (x != 0 || y != 0 || w != img_w || h != img_h).then_some((x, y, w, h))
}

/// Keep only the `keep` layer rectangle of `b` ([`crop_plan`]).
pub fn crop_to(b: &mut Buf, keep: [f64; 4]) {
    if let Some((x, y, w, h)) = crop_plan(b.offset, b.scale, keep, b.img.width, b.img.height) {
        b.img = b.img.crop(x, y, w, h);
        b.offset[0] -= x as f64;
        b.offset[1] -= y as f64;
    }
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if let Some(d) = shift(ctx.params, ctx.layer_size, ctx.time) {
        b.offset[0] -= d[0] * b.scale;
        b.offset[1] -= d[1] * b.scale;
    }
    crop_to(&mut b, kept(ctx.params, ctx.layer_size));
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_track::reframe::{Det, Obs};

    #[test]
    fn windows_and_aspects() {
        let w = window([1920.0, 1080.0], 9.0 / 16.0);
        assert!((w[0] - 0.3164).abs() < 1e-3 && w[1] == 1.0);
        let w = window([1080.0, 1920.0], 16.0 / 9.0);
        assert!(w[0] == 1.0 && (w[1] - 0.3164).abs() < 1e-3);
        assert_eq!(aspect_index(1080.0, 1920.0), 0);
        assert_eq!(aspect_index(1080.0, 1350.0), 2);
        assert_eq!(aspect_index(1920.0, 1080.0), 3);
    }

    #[test]
    fn the_image_moves_the_subject_to_the_centre() {
        // A face at 70 % across a 16:9 clip, still.
        let frames =
            (0..60).map(|i| Obs { t: i as f64 / 30.0, faces: vec![Det { b: [0.65, 0.3, 0.75, 0.5], s: 0.9 }], motion: None, ..Obs::default() }).collect();
        let a = Analysis { w: 1920, h: 1080, frames, cuts: vec![], faces: true };
        let mut params = Params::default();
        for sp in &specs()[0].params {
            params.values.insert(sp.id.to_string(), sp.default.clone());
        }
        params.values.insert(ANALYSIS.into(), Value::Str(a.to_json()));
        let d = shift(&params, [1920.0, 1080.0], 1.0).unwrap_or([0.0; 2]);
        assert!((d[0] + 0.2 * 1920.0).abs() < 30.0, "{d:?}");
        // Unanalysed: nothing moves.
        let mut fresh = params.clone();
        fresh.values.insert(ANALYSIS.into(), Value::Str(String::new()));
        assert_eq!(shift(&fresh, [1920.0, 1080.0], 1.0), None);
    }
}
