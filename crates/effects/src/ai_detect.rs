//! AI object detection: the results of Layer ▸ Detect Objects… (`detect.run`) and
//! their review drawing.
//!
//! - **AI Object Detection** (`ec.ai.detect`, Utility): stores the per-frame boxes of a COCO
//!   detector (YOLOv9) in hidden `Str` parameters ([`DETECTIONS`], [`DETECT_KEY`]: the Auto
//!   Reframe pattern) and draws them for review: a box per object in its class's colour with its
//!   label and score (Show Boxes / Show Labels, a class filter, a minimum score, the line width).
//!   With Show Boxes off the layer passes through. Auto Reframe's "Detected Object" subject and
//!   Layer ▸ Add Markers per Detected Class read the same boxes.
//! - **Storage** ([`Detections`]): compact text, one line per analysed frame (`index` then
//!   `class,x0,y0,x1,y1,score` per box: coordinates in 1/10000 of the layer size, the score in
//!   1/1000), frames on a grid of `rate` per second of layer time. Bounded: at most
//!   [`MAX_PER_FRAME`] boxes per frame (the best) and [`MAX_BOXES`] in all (the best), so a long
//!   clip stays a few megabytes.
//! - **The detector slot** ([`set_detector`]): what runs the models (the desktop app and the CLI
//!   install the ML worker's through `effectcraft-aibridge`).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::generate3::{poly_segs, raster_segs};
use crate::{Buf, EffectCtx, EffectSpec, ParamUi, Params, num, p, popup, slider};

pub const DETECT_ID: &str = "ec.ai.detect";
/// Hidden parameters: the boxes ([`Detections::encode`]) and the key of the layer they were
/// made from (like Auto Reframe's analysis key: a changed source makes them stale).
pub const DETECTIONS: &str = "detections";
pub const DETECT_KEY: &str = "detectKey";

/// The detectors (wire name, label): the ML worker's `detect` models in its order
/// (`effectcraft_ml_protocol::DETECT_MODELS`). The weights are GPL-3.0 (personal use).
pub const MODELS: &[(&str, &str)] = &[("yolov9-s", "YOLOv9 S (fast)"), ("yolov9-m", "YOLOv9 M"), ("yolov9-c", "YOLOv9 C (large, most accurate)")];

/// COCO's 80 classes (the detectors' class indices).
pub const COCO: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// The COCO index of class `name` (case-insensitive).
pub fn class_index(name: &str) -> Option<u16> {
    let n = name.trim();
    COCO.iter().position(|c| c.eq_ignore_ascii_case(n)).map(|i| i as u16)
}

/// Most boxes kept per frame and in all.
pub const MAX_PER_FRAME: usize = 32;
pub const MAX_BOXES: usize = 150_000;
/// Most frames stored.
pub const MAX_FRAMES: usize = 100_000;
/// The analysed frames' rate (per second of layer time) a stored text may
/// have.
pub const MIN_RATE: f64 = 1e-6;
pub const MAX_RATE: f64 = 1e6;

/// One detected object: COCO class, score 0..1, box `[x0, y0, x1, y1]` normalised to the layer
/// size (0..1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obj {
    pub c: u16,
    pub s: f32,
    pub b: [f32; 4],
}

impl Obj {
    pub fn area(&self) -> f32 {
        (self.b[2] - self.b[0]).max(0.0) * (self.b[3] - self.b[1]).max(0.0)
    }
}

/// The boxes of an analysed layer: per frame index `i` (layer time `i / rate`), its objects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Detections {
    pub rate: f64,
    /// The layer size the boxes are normalised to.
    pub w: u32,
    pub h: u32,
    pub model: String,
    pub frames: BTreeMap<i64, Vec<Obj>>,
}

const HEADER: &str = "ecdet1";

impl Detections {
    /// The boxes in their compact text form (bounded: see the module docs).
    pub fn encode(&self) -> String {
        let mut frames: Vec<(i64, Vec<Obj>)> = self
            .frames
            .iter()
            .take(MAX_FRAMES)
            .map(|(i, v)| {
                let mut v: Vec<Obj> =
                    v.iter().copied().filter(|o| o.s.is_finite() && o.b.iter().all(|x| x.is_finite()) && (o.c as usize) < COCO.len()).collect();
                v.sort_by(|a, b| b.s.total_cmp(&a.s));
                v.truncate(MAX_PER_FRAME);
                (*i, v)
            })
            .collect();
        let total: usize = frames.iter().map(|(_, v)| v.len()).sum();
        if total > MAX_BOXES {
            let mut scores: Vec<f32> = frames.iter().flat_map(|(_, v)| v.iter().map(|o| o.s)).collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            let floor = scores.get(MAX_BOXES - 1).copied().unwrap_or(0.0);
            // Exactly MAX_BOXES: every box above the floor score, then boxes
            // at the floor (ties: the quantised scores of re-encoded boxes) while room is left.
            let mut left = MAX_BOXES - scores.iter().take_while(|s| **s > floor).count();
            for (_, v) in &mut frames {
                v.retain(|o| {
                    if o.s > floor {
                        return true;
                    }
                    let keep = o.s == floor && left > 0;
                    left -= keep as usize;
                    keep
                });
            }
        }
        let model: String = self.model.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')).collect();
        let mut s = format!("{HEADER} rate={} w={} h={} model={model}", self.rate, self.w, self.h);
        let q = |v: f32| (v.clamp(0.0, 1.0) * 10_000.0).round() as u32;
        for (i, v) in frames {
            s.push('\n');
            s.push_str(&i.to_string());
            for o in v {
                s.push_str(&format!(" {},{},{},{},{},{}", o.c, q(o.b[0]), q(o.b[1]), q(o.b[2]), q(o.b[3]), (o.s.clamp(0.0, 1.0) * 1000.0).round() as u32));
            }
        }
        s
    }

    /// Read [`encode`](Self::encode)'s text (`None`: not boxes, or empty).
    pub fn decode(text: &str) -> Option<Detections> {
        let mut lines = text.lines();
        let head = lines.next()?;
        let mut parts = head.split_whitespace();
        if parts.next()? != HEADER {
            return None;
        }
        let mut d = Detections::default();
        for kv in parts {
            let (k, v) = kv.split_once('=')?;
            match k {
                "rate" => d.rate = v.parse().ok()?,
                "w" => d.w = v.parse().ok()?,
                "h" => d.h = v.parse().ok()?,
                "model" => d.model = v.to_string(),
                _ => {}
            }
        }
        // A sane grid (a hand-edited rate of 1e30 would overflow
        // the frame indices).
        if !(d.rate.is_finite() && (MIN_RATE..=MAX_RATE).contains(&d.rate)) {
            return None;
        }
        for line in lines.take(MAX_FRAMES) {
            let mut it = line.split_whitespace();
            let Some(i) = it.next().and_then(|x| x.parse::<i64>().ok()) else { continue };
            let mut v = Vec::new();
            for b in it.take(MAX_PER_FRAME) {
                // A box whose numbers don't all parse is skipped (dropping
                // only the bad number would shift the others into the wrong fields).
                let Ok(n) = b.split(',').map(str::parse::<u32>).collect::<Result<Vec<u32>, _>>() else { continue };
                let [c, x0, y0, x1, y1, s] = n.as_slice() else { continue };
                if *c as usize >= COCO.len() {
                    continue;
                }
                let f = |x: &u32| (*x).min(10_000) as f32 / 10_000.0;
                v.push(Obj { c: *c as u16, s: (*s).min(1000) as f32 / 1000.0, b: [f(x0), f(y0), f(x1), f(y1)] });
            }
            d.frames.insert(i, v);
        }
        Some(d)
    }

    /// The frame index of layer time `t` (seconds).
    pub fn index(&self, t: f64) -> i64 {
        (t * self.rate).round() as i64
    }

    /// The layer time of frame index `i`.
    pub fn time(&self, i: i64) -> f64 {
        i as f64 / self.rate.max(1e-9)
    }

    /// The boxes at layer time `t`: the nearest analysed frame within one step (`None`: not
    /// analysed there).
    pub fn at(&self, t: f64) -> Option<&[Obj]> {
        if !t.is_finite() {
            return None;
        }
        let i = self.index(t);
        // saturating: no overflow (or an inverted range) at the extremes.
        let near = self.frames.range(i.saturating_sub(1)..=i.saturating_add(1)).min_by_key(|(k, _)| k.abs_diff(i))?;
        Some(near.1.as_slice())
    }

    /// The largest box of class `c` at layer time `t`.
    pub fn largest(&self, t: f64, c: u16) -> Option<Obj> {
        self.at(t)?.iter().filter(|o| o.c == c).max_by(|a, b| a.area().total_cmp(&b.area())).copied()
    }
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The stored boxes of an instance's text (parsed once per content).
pub fn parse_cached(text: &str) -> Option<Arc<Detections>> {
    if text.is_empty() {
        return None;
    }
    static C: OnceLock<Mutex<HashMap<u64, Arc<Detections>>>> = OnceLock::new();
    let key = fnv(text.as_bytes());
    let c = C.get_or_init(Default::default);
    if let Some(d) = c.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return Some(d.clone());
    }
    let d = Arc::new(Detections::decode(text)?);
    let mut m = c.lock().unwrap_or_else(PoisonError::into_inner);
    if m.len() > 8 {
        m.clear();
    }
    m.insert(key, d.clone());
    Some(d)
}

/// The stored boxes of an instance (`None` before Detect Objects ran).
pub fn detections(params: &Params) -> Option<Arc<Detections>> {
    parse_cached(params.s(DETECTIONS))
}

// ---------------------------------------------------------------- the detector slot

/// What runs the detectors (the app installs one; see the module docs).
pub trait Detector: Send + Sync {
    /// The objects in each of `frames` (premultiplied RGBA, the model sees their colour), boxes
    /// normalised to the frame size, with model `model` ([`MODELS`] wire name) and scores of at
    /// least `confidence`; `None` when it failed.
    fn detect(&self, model: &str, confidence: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>>;
}

fn slot() -> &'static RwLock<Option<Arc<dyn Detector>>> {
    static S: OnceLock<RwLock<Option<Arc<dyn Detector>>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(None))
}

/// Install (or remove) the process-wide detector.
pub fn set_detector(d: Option<Arc<dyn Detector>>) {
    match slot().write() {
        Ok(mut g) => *g = d,
        Err(p) => *p.into_inner() = d,
    }
}

/// The installed detector.
pub fn detector() -> Option<Arc<dyn Detector>> {
    match slot().read() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    }
}

// ---------------------------------------------------------------- the effect

pub fn specs() -> Vec<EffectSpec> {
    let models: Vec<&str> = MODELS.iter().map(|(_, l)| *l).collect();
    let classes: Vec<&str> = std::iter::once("All Classes").chain(COCO.iter().copied()).collect();
    vec![EffectSpec {
        id: DETECT_ID,
        name: "AI Object Detection",
        category: "AI",
        params: vec![
            p("model", "Model", Value::Enum(0), popup(&models)),
            p("showBoxes", "Show Boxes", Value::Bool(true), ParamUi::Checkbox),
            p("showLabels", "Show Labels", Value::Bool(true), ParamUi::Checkbox),
            p("class", "Class", Value::Enum(0), popup(&classes)),
            p("minScore", "Minimum Score", num(25.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("lineWidth", "Line Width", num(3.0), slider(1.0, 20.0, 1.0, 10.0, 1)),
            p(DETECTIONS, "Detections", Value::Str(String::new()), ParamUi::Hidden),
            p(DETECT_KEY, "Detections Key", Value::Str(String::new()), ParamUi::Hidden),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// A class's drawing colour (straight RGB, bright and distinct per class).
pub fn colour(c: u16) -> [f32; 3] {
    let h = (c as f32 * 0.618_034).fract() * 6.0;
    let (s, v) = (0.75f32, 1.0f32);
    let f = h.fract();
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match h as u32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Paint `rgb` at `alpha` over the buffer pixels of the rectangle `[x0, x1) × [y0, y1)`.
fn fill(img: &mut Image, r: [i64; 4], rgb: [f32; 3], alpha: f32) {
    let (w, h) = (img.width as i64, img.height as i64);
    let (x0, y0, x1, y1) = (r[0].clamp(0, w), r[1].clamp(0, h), r[2].clamp(0, w), r[3].clamp(0, h));
    for y in y0..y1 {
        for x in x0..x1 {
            if let Some(px) = img.data.get_mut((y * w + x) as usize) {
                let k = 1.0 - alpha;
                *px = [rgb[0] * alpha + px[0] * k, rgb[1] * alpha + px[1] * k, rgb[2] * alpha + px[2] * k, alpha + px[3] * k];
            }
        }
    }
}

/// Glyph polylines (buffer px) of `text` with its baseline-left at `origin`, cap height `size`.
fn text_polys(text: &str, origin: [f64; 2], size: f64, out: &mut Vec<Vec<[f64; 2]>>) -> f64 {
    let u = size / 6.0;
    let mut x = origin[0];
    for ch in text.chars() {
        if ch != ' ' {
            for s in crate::textfx::glyph_strokes(ch) {
                out.push(s.iter().map(|q| [x + q[0] * u, origin[1] + (q[1] - 6.0) * u]).collect());
            }
        }
        x += if ch == ' ' { 3.0 * u } else { 5.6 * u };
    }
    x - origin[0]
}

/// The boxes `objs` drawn on `b` (boxes normalised to a layer of `size`).
pub fn draw(b: &mut Buf, size: [f64; 2], objs: &[Obj], line: f64, labels: bool) {
    let t = (line * b.scale).max(1.0).round() as i64;
    let mut polys: Vec<Vec<[f64; 2]>> = vec![];
    let mut radius = 1.0;
    for o in objs {
        let (x0, y0) = b.to_px([o.b[0] as f64 * size[0], o.b[1] as f64 * size[1]]);
        let (x1, y1) = b.to_px([o.b[2] as f64 * size[0], o.b[3] as f64 * size[1]]);
        let (x0, y0, x1, y1) = (x0.round() as i64, y0.round() as i64, x1.round() as i64, y1.round() as i64);
        let rgb = colour(o.c);
        for r in [[x0, y0, x1, y0 + t], [x0, y1 - t, x1, y1], [x0, y0, x0 + t, y1], [x1 - t, y0, x1, y1]] {
            fill(&mut b.img, r, rgb, 1.0);
        }
        if labels {
            let name = COCO.get(o.c as usize).copied().unwrap_or("?");
            let text = format!("{name} {}%", (o.s * 100.0).round() as u32);
            let cap = (12.0 * b.scale).max(8.0) + t as f64;
            radius = (cap * 0.09).max(0.6);
            let pad = (cap * 0.35).round() as i64;
            let width = text.chars().map(|c| if c == ' ' { 3.0 } else { 5.6 }).sum::<f64>() * cap / 6.0;
            let hgt = cap.round() as i64 + 2 * pad;
            // Above the box, or inside it at the top of the frame.
            let top = if y0 - hgt >= 0 { y0 - hgt } else { y0 };
            fill(&mut b.img, [x0, top, x0 + width.ceil() as i64 + 2 * pad, top + hgt], rgb, 0.85);
            text_polys(&text, [(x0 + pad) as f64, (top + pad) as f64 + cap], cap, &mut polys);
        }
    }
    if polys.is_empty() {
        return;
    }
    let mut segs = vec![];
    for pl in &polys {
        poly_segs(pl, false, radius, 1.0, &mut segs);
    }
    let cov = raster_segs(b.img.width as usize, b.img.height as usize, &segs, 1.0);
    b.img.data.par_iter_mut().zip(cov.data.par_iter()).for_each(|(px, a)| {
        if *a > 0.0 {
            let k = 1.0 - a;
            *px = [a + px[0] * k, a + px[1] * k, a + px[2] * k, a + px[3] * k];
        }
    });
}

/// The boxes an instance shows at layer time `t` (its class filter and minimum score).
pub fn shown(params: &Params, t: f64) -> Vec<Obj> {
    let Some(d) = detections(params) else { return vec![] };
    let class = params.e("class");
    let min = (params.f("minScore") / 100.0) as f32;
    d.at(t).unwrap_or_default().iter().filter(|o| o.s >= min && (class == 0 || o.c as u32 + 1 == class)).copied().collect()
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if !ctx.params.b("showBoxes") || b.img.is_empty() {
        return b;
    }
    let objs = shown(ctx.params, ctx.time);
    if objs.is_empty() {
        return b;
    }
    draw(&mut b, ctx.layer_size, &objs, ctx.params.f("lineWidth").clamp(1.0, 20.0), ctx.params.b("showLabels"));
    b
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    fn obj(c: u16, s: f32, b: [f32; 4]) -> Obj {
        Obj { c, s, b }
    }

    #[test]
    fn the_text_form_round_trips_and_stays_bounded() {
        let mut d = Detections { rate: 23.976, w: 1920, h: 1080, model: "yolov9-s".into(), frames: BTreeMap::new() };
        d.frames.insert(0, vec![obj(0, 0.876, [0.1, 0.2, 0.3, 0.9]), obj(2, 0.5, [0.5, 0.5, 0.75, 0.6])]);
        d.frames.insert(1, vec![]);
        d.frames.insert(5, vec![obj(79, 1.0, [0.0, 0.0, 1.0, 1.0])]);
        let text = d.encode();
        assert!(
            text.starts_with(
                "ecdet1 rate=23.976 w=1920 h=1080 model=yolov9-s\n0 0,1000,2000,3000,9000,876 2,5000,5000,7500,6000,500\n1\n5 79,0,0,10000,10000,1000"
            ),
            "{text}"
        );
        let back = Detections::decode(&text).unwrap();
        assert_eq!(back.frames.len(), 3);
        assert!(back.frames[&1].is_empty(), "an analysed frame without objects stays");
        assert_eq!(back.frames[&0][0].c, 0);
        assert!((back.frames[&0][0].s - 0.876).abs() < 1e-6);
        assert!((back.frames[&0][0].b[3] - 0.9).abs() < 1e-4);
        assert_eq!(back.model, "yolov9-s");
        // Nearest analysed frame within one step.
        assert_eq!(back.at(0.04).map(<[Obj]>::len), Some(0), "t = 0.04 is frame 1");
        assert_eq!(back.at(2.0 / 23.976).map(<[Obj]>::len), Some(0), "frame 2 isn't analysed: frame 1 is near");
        assert!(back.at(3.0 / 23.976).is_none());
        assert_eq!(back.largest(0.0, 0).unwrap().c, 0);
        assert!(back.largest(0.0, 5).is_none());
        // Bounded: per frame, best first.
        let mut big = Detections { rate: 30.0, ..Detections::default() };
        big.frames.insert(0, (0..100).map(|k| obj(1, k as f32 / 100.0, [0.0, 0.0, 0.5, 0.5])).collect());
        let b = Detections::decode(&big.encode()).unwrap();
        assert_eq!(b.frames[&0].len(), MAX_PER_FRAME);
        assert!(b.frames[&0].iter().all(|o| o.s >= 0.68));
        // Garbage and damaged text.
        for t in ["", "nonsense", "ecdet1 rate=0", "ecdet1 rate=x", "ecdet1 rate=nan"] {
            assert!(Detections::decode(t).is_none(), "{t}");
        }
        let d = Detections::decode("ecdet1 rate=25\n3 0,1,2\nx 1,2,3,4,5,6\n4 99,0,0,1,1,1000 1,0,0,20000,1,5000").unwrap();
        assert!(d.frames[&3].is_empty());
        assert_eq!(d.frames[&4], vec![obj(1, 1.0, [0.0, 0.0, 1.0, 0.0001])], "unknown classes dropped, values clamped");
        assert_eq!(class_index("Teddy Bear"), Some(77));
        assert_eq!(class_index("dragon"), None);
    }

    /// hand-edited text: a box with a bad number is skipped (not shifted),
    /// an absurd rate is refused, extreme times don't overflow; the total bound is exact even
    /// when many boxes share the floor score.
    #[test]
    fn damaged_text_and_the_exact_bound() {
        let d = Detections::decode(
            "ecdet1 rate=25
0 0,-1,2,3,4,5,500 0,x,1,2,3,4,900 2,1,2,3,4,700 1,2,3,4,5,6,7",
        )
        .unwrap();
        assert_eq!(d.frames[&0], vec![obj(2, 0.7, [0.0001, 0.0002, 0.0003, 0.0004])], "only the clean box");
        for t in [
            "ecdet1 rate=1e30
0",
            "ecdet1 rate=1e-30
0",
        ] {
            assert!(Detections::decode(t).is_none(), "{t}");
        }
        let mut edge = Detections { rate: MAX_RATE, ..Detections::default() };
        edge.frames.insert(i64::MAX, vec![]);
        edge.frames.insert(i64::MIN, vec![]);
        assert!(edge.at(1e300).is_some() && edge.at(-1e300).is_some());
        // 150 001 boxes, all at score 0.5: exactly MAX_BOXES stored.
        let mut big = Detections { rate: 30.0, ..Detections::default() };
        let per = MAX_PER_FRAME as i64;
        let frames = (MAX_BOXES as i64 + per) / per;
        for i in 0..frames {
            let n = if i == frames - 1 { (MAX_BOXES as i64 + 1) - per * (frames - 1) } else { per };
            big.frames.insert(i, (0..n).map(|_| obj(0, 0.5, [0.0, 0.0, 0.5, 0.5])).collect());
        }
        // A better box late in the clip stays.
        big.frames.get_mut(&(frames - 1)).unwrap()[0].s = 0.9;
        let back = Detections::decode(&big.encode()).unwrap();
        assert_eq!(back.frames.values().map(Vec::len).sum::<usize>(), MAX_BOXES);
        assert!(back.frames[&(frames - 1)].iter().any(|o| o.s == 0.9));
    }

    fn run(vals: &[(&str, Value)], img: Image) -> Image {
        crate::run_fx(DETECT_ID, vals, img, 0.0, crate::EffectEnv::default()).img
    }

    /// The effect draws the stored boxes in their class colour (filters apply); without boxes,
    /// or with Show Boxes off, the layer passes through.
    #[test]
    fn draws_the_boxes_for_review() {
        let img = Image::new(64, 48);
        assert_eq!(run(&[], img.clone()).data, img.data, "no detections");
        let mut d = Detections { rate: 25.0, w: 64, h: 48, model: "yolov9-s".into(), frames: BTreeMap::new() };
        d.frames.insert(0, vec![obj(0, 0.9, [0.25, 0.5, 0.75, 0.9]), obj(16, 0.2, [0.0, 0.0, 0.2, 0.2])]);
        let text = Value::Str(d.encode());
        let out = run(&[(DETECTIONS, text.clone()), ("showLabels", Value::Bool(false))], img.clone());
        let c = colour(0);
        // The box's top-left corner (16, 24) is drawn; its inside isn't.
        assert_eq!(out.get(16, 24), [c[0], c[1], c[2], 1.0]);
        assert_eq!(out.get(32, 34), [0.0; 4]);
        // The dog scores under the default 25 %: not drawn.
        assert_eq!(out.get(1, 1), [0.0; 4]);
        let low = run(&[(DETECTIONS, text.clone()), ("showLabels", Value::Bool(false)), ("minScore", num(10.0))], img.clone());
        assert_ne!(low.get(1, 1), [0.0; 4]);
        // Class filter: only dogs (index 16 + 1).
        let dogs = run(&[(DETECTIONS, text.clone()), ("minScore", num(0.0)), ("class", Value::Enum(17)), ("showLabels", Value::Bool(false))], img.clone());
        assert_eq!(dogs.get(16, 24), [0.0; 4]);
        let off = run(&[(DETECTIONS, text.clone()), ("showBoxes", Value::Bool(false))], img.clone());
        assert_eq!(off.data, img.data);
        // Labels add text above the box.
        let lab = run(&[(DETECTIONS, text)], img.clone());
        assert!(lab.data.iter().filter(|p| p[3] > 0.0).count() > out.data.iter().filter(|p| p[3] > 0.0).count());
    }
}
