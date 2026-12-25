//! Face Blur — hides the faces of a clip (Blur, Pixelate or a Solid colour), or everything
//! but the faces (Invert).
//!
//! The faces come from stored tracks (`effectcraft_track::faceblur`, made by Layer ▸ Blur Faces
//! in the background), never from a detector at render time: each frame reads the tracked boxes
//! at its layer time, interpolated between the analysed samples, so playback and export are fast
//! and give the same picture every time. The tracks are JSON in a hidden parameter, parsed once
//! per content. Faces can be switched off one by one (a hidden list of face ids).
//!
//! Size grows each box (percent of the face), Feather softens its edge outwards (the face itself
//! stays fully covered), Amount sets the blur strength or the mosaic size relative to the face
//! (a Solid colour is always opaque). CPU only: the GPU compositor hands the effect to the CPU,
//! as for every effect outside `GPU_EFFECTS`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px, gaussian_blur};
use effectcraft_track::faceblur::{FaceTracks, parse_off};

use crate::{Buf, EffectCtx, EffectSpec, Params, col, num, p, popup, slider};

pub const ID: &str = "ec.blur.faceblur";
/// Hidden parameters: the tracks (JSON), the key of the clip timing they were made for, and the
/// face ids switched off (`"2,5"`).
pub const TRACKS: &str = "faceTracks";
pub const TRACKS_KEY: &str = "faceTracksKey";
pub const OFF: &str = "facesOff";

pub const STYLES: [&str; 3] = ["Blur", "Pixelate", "Solid Colour"];
pub const SHAPES: [&str; 2] = ["Ellipse", "Rounded Box"];

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Face Blur",
        category: "Blur & Sharpen",
        params: vec![
            p("style", "Style", Value::Enum(0), popup(&STYLES)),
            p("amount", "Amount", num(70.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("colour", "Colour", col(0.0, 0.0, 0.0), ParamUi::Color),
            p("size", "Size %", num(30.0), slider(-25.0, 200.0, 0.0, 100.0, 0)),
            p("feather", "Feather %", num(25.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("shape", "Shape", Value::Enum(0), popup(&SHAPES)),
            p("invert", "Invert (Blur All but Faces)", Value::Bool(false), ParamUi::Checkbox),
            p(TRACKS, "Face Tracks", Value::Str(String::new()), ParamUi::Hidden),
            p(TRACKS_KEY, "Face Tracks Key", Value::Str(String::new()), ParamUi::Hidden),
            p(OFF, "Faces Off", Value::Str(String::new()), ParamUi::Hidden),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

type Cache = Mutex<HashMap<u64, Arc<FaceTracks>>>;

/// The tracks stored in `json`, parsed once per content (`None` when empty or unreadable).
pub fn parse_cached(json: &str) -> Option<Arc<FaceTracks>> {
    if json.is_empty() {
        return None;
    }
    static C: OnceLock<Cache> = OnceLock::new();
    let key = fnv(json.as_bytes());
    let c = C.get_or_init(Default::default);
    if let Some(t) = c.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(t.clone());
    }
    let t = Arc::new(FaceTracks::from_json(json)?);
    let mut m = c.lock().unwrap_or_else(|e| e.into_inner());
    if m.len() > 16 {
        m.clear();
    }
    m.insert(key, t.clone());
    Some(t)
}

/// An instance's tracks (`None` before the clip is analysed).
pub fn tracks(params: &Params) -> Option<Arc<FaceTracks>> {
    parse_cached(params.s(TRACKS))
}

/// What the faces become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Blur,
    Pixelate,
    Solid,
}

/// The look of an instance at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub style: Style,
    /// 0–100.
    pub amount: f64,
    /// Straight RGBA.
    pub colour: [f32; 4],
    /// Percent of the face's size the box grows by.
    pub size: f64,
    /// Percent of the face's (smaller) half-size the edge fades over, outwards.
    pub feather: f64,
    pub ellipse: bool,
    pub invert: bool,
}

impl Look {
    pub fn of(params: &Params) -> Look {
        let finite = |v: f64, lo: f64, hi: f64, d: f64| if v.is_finite() { v.clamp(lo, hi) } else { d };
        Look {
            style: match params.e("style") {
                1 => Style::Pixelate,
                2 => Style::Solid,
                _ => Style::Blur,
            },
            amount: finite(params.f("amount"), 0.0, 100.0, 70.0),
            colour: params.get("colour").map(Value::as_color).unwrap_or([0.0, 0.0, 0.0, 1.0]),
            size: finite(params.f("size"), -25.0, 200.0, 30.0),
            feather: finite(params.f("feather"), 0.0, 100.0, 25.0),
            ellipse: params.e("shape") == 0,
            invert: params.b("invert"),
        }
    }
}

/// A face region in buffer pixels: centre and half-sizes (Size applied).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub cx: f64,
    pub cy: f64,
    pub hx: f64,
    pub hy: f64,
}

/// The largest half-size a region may have (pixels): beyond it a box is not a face.
const MAX_HALF: f64 = 65_536.0;

/// Face boxes (fractions of a `layer` px layer) as buffer [`Shape`]s for a buffer with layer
/// origin `offset` at `scale`, grown by `size` percent. Boxes that are not finite, inverted or
/// absurdly far or large are dropped.
pub fn shapes(boxes: &[[f32; 4]], layer: [f64; 2], offset: [f64; 2], scale: f64, size: f64) -> Vec<Shape> {
    let grow = 1.0 + size.clamp(-25.0, 200.0) / 100.0;
    let ok = |v: f64| v.is_finite() && v.abs() < 1e7;
    boxes
        .iter()
        .filter_map(|b| {
            let [x0, y0, x1, y1] = b.map(f64::from);
            let px = |x: f64, y: f64| (x * layer[0] * scale + offset[0], y * layer[1] * scale + offset[1]);
            let (ax, ay) = px(x0, y0);
            let (bx, by) = px(x1, y1);
            let s = Shape { cx: (ax + bx) * 0.5, cy: (ay + by) * 0.5, hx: (bx - ax) * 0.5 * grow, hy: (by - ay) * 0.5 * grow };
            (ok(s.cx) && ok(s.cy) && s.hx > 0.25 && s.hy > 0.25 && s.hx < MAX_HALF && s.hy < MAX_HALF).then_some(s)
        })
        .collect()
}

/// Feather width (pixels) of `s`: at least a pixel, for a clean edge.
fn feather_px(s: &Shape, look: &Look) -> f64 {
    (look.feather / 100.0 * s.hx.min(s.hy)).max(1.0)
}

/// Signed distance (pixels, negative inside) from `(x, y)` to the shape's edge.
fn distance(s: &Shape, ellipse: bool, x: f64, y: f64) -> f64 {
    let (dx, dy) = ((x - s.cx).abs(), (y - s.cy).abs());
    if ellipse {
        let d = ((dx / s.hx).powi(2) + (dy / s.hy).powi(2)).sqrt();
        (d - 1.0) * s.hx.min(s.hy)
    } else {
        let r = 0.35 * s.hx.min(s.hy);
        let (qx, qy) = (dx - s.hx + r, dy - s.hy + r);
        (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r
    }
}

/// How much of pixel `(x, y)` (its centre) the shape covers: 1 inside, a smooth fall to 0 over
/// the feather outside.
pub fn coverage(s: &Shape, look: &Look, x: f64, y: f64) -> f32 {
    let d = distance(s, look.ellipse, x, y);
    let f = feather_px(s, look);
    if d <= 0.0 {
        1.0
    } else if d >= f {
        0.0
    } else {
        let u = 1.0 - d / f;
        (u * u * (3.0 - 2.0 * u)) as f32
    }
}

/// The pixel rectangle `[x0, y0, x1)` × `[y0, y1)` of a `w` × `h` image the shape (and its
/// feather and a `margin`) touches; `None` when it misses the image.
fn rect(s: &Shape, look: &Look, margin: f64, w: u32, h: u32) -> Option<[usize; 4]> {
    let e = feather_px(s, look) + margin + 1.0;
    let clamp = |v: f64, hi: u32| if v.is_finite() { v.clamp(0.0, f64::from(hi)) as usize } else { 0 };
    let r = [clamp((s.cx - s.hx - e).floor(), w), clamp((s.cy - s.hy - e).floor(), h), clamp((s.cx + s.hx + e).ceil(), w), clamp((s.cy + s.hy + e).ceil(), h)];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// Mosaic of the image's `r` rectangle: blocks of `block` pixels on a grid through `origin`,
/// each the average of its pixels (inside the image). Row-major over `r`.
fn pixelate(img: &Image, r: [usize; 4], block: f64, origin: [f64; 2]) -> Vec<Px> {
    let (w, h) = (img.width as usize, img.height as usize);
    let block = if block.is_finite() { block.clamp(2.0, 4096.0) } else { 2.0 };
    let cell = |v: usize, o: f64| ((v as f64 + 0.5 - o) / block).floor() as i64;
    let span = |i: i64, o: f64, hi: usize| {
        let a = (o + i as f64 * block).round().clamp(0.0, hi as f64) as usize;
        let b = (o + (i + 1) as f64 * block).round().clamp(0.0, hi as f64) as usize;
        (a, b.max(a))
    };
    let (bx0, by0) = (cell(r[0], origin[0]), cell(r[1], origin[1]));
    let (bx1, by1) = (cell(r[2].saturating_sub(1), origin[0]), cell(r[3].saturating_sub(1), origin[1]));
    let nbx = (bx1 - bx0 + 1).max(0) as usize;
    let nby = (by1 - by0 + 1).max(0) as usize;
    let mut avg = vec![[0.0f32; 4]; nbx.saturating_mul(nby).min(1 << 24)];
    for j in 0..nby {
        let (ya, yb) = span(by0 + j as i64, origin[1], h);
        for i in 0..nbx {
            let (xa, xb) = span(bx0 + i as i64, origin[0], w);
            let mut acc = [0.0f32; 4];
            let mut n = 0.0f32;
            for y in ya..yb {
                for x in xa..xb {
                    if let Some(p) = img.data.get(y * w + x) {
                        for c in 0..4 {
                            acc[c] += p[c];
                        }
                        n += 1.0;
                    }
                }
            }
            if let Some(a) = avg.get_mut(j * nbx + i) {
                *a = if n > 0.0 { acc.map(|v| v / n) } else { [0.0; 4] };
            }
        }
    }
    let mut out = Vec::with_capacity((r[2] - r[0]) * (r[3] - r[1]));
    for y in r[1]..r[3] {
        let j = (cell(y, origin[1]) - by0).max(0) as usize;
        for x in r[0]..r[2] {
            let i = (cell(x, origin[0]) - bx0).max(0) as usize;
            out.push(avg.get(j * nbx + i).copied().unwrap_or([0.0; 4]));
        }
    }
    out
}

/// The solid colour over a pixel of alpha `a` (premultiplied, the layer's alpha kept).
fn solid(c: [f32; 4], a: f32) -> Px {
    [c[0] * a, c[1] * a, c[2] * a, a]
}

fn mix(a: Px, b: Px, m: f32) -> Px {
    if m >= 1.0 {
        return b;
    }
    if m <= 0.0 {
        return a;
    }
    [a[0] + (b[0] - a[0]) * m, a[1] + (b[1] - a[1]) * m, a[2] + (b[2] - a[2]) * m, a[3] + (b[3] - a[3]) * m]
}

/// The blur sigma for a face of half-size `half` (pixels) at `amount`.
fn face_sigma(amount: f64, half: f64) -> f64 {
    (amount / 100.0 * 0.15 * 2.0 * half).min(1000.0)
}

/// The mosaic block for a face of half-size `half` at `amount`.
fn face_block(amount: f64, half: f64) -> f64 {
    (amount / 100.0 * 0.18 * 2.0 * half).max(2.0)
}

/// Hide `shapes` in `img` with `look`; `frame` is the layer's longer side in buffer pixels
/// (Invert's blur and mosaic scale with it) and `origin` the layer origin in the buffer (Invert's
/// mosaic grid). No shapes and no Invert: nothing changes.
pub fn apply(img: &mut Image, shapes: &[Shape], look: &Look, frame: f64, origin: [f64; 2]) {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 || img.data.len() < w as usize * h as usize {
        return;
    }
    if look.invert {
        return apply_inverted(img, shapes, look, frame, origin);
    }
    let wu = w as usize;
    for s in shapes {
        let half = s.hx.max(s.hy);
        let sigma = face_sigma(look.amount, half);
        let margin = if look.style == Style::Blur { (sigma * 3.0).ceil() } else { 0.0 };
        let Some(r) = rect(s, look, 0.0, w, h) else { continue };
        let (rw, rh) = (r[2] - r[0], r[3] - r[1]);
        // The hidden picture over `r`, row-major.
        let hidden: Vec<Px> = match look.style {
            Style::Solid => (r[1]..r[3])
                .flat_map(|y| (r[0]..r[2]).map(move |x| (x, y)))
                .map(|(x, y)| solid(look.colour, img.data.get(y * wu + x).map_or(0.0, |p| p[3])))
                .collect(),
            Style::Pixelate => pixelate(img, r, face_block(look.amount, half), [s.cx - s.hx, s.cy - s.hy]),
            Style::Blur => {
                if sigma < 0.3 {
                    continue;
                }
                let Some(c) = rect(s, look, margin, w, h) else { continue };
                let crop = img.crop(c[0] as i64, c[1] as i64, (c[2] - c[0]) as u32, (c[3] - c[1]) as u32);
                let blurred = gaussian_blur(&crop, sigma, sigma, true);
                let cw = crop.width as usize;
                (r[1]..r[3])
                    .flat_map(|y| (r[0]..r[2]).map(move |x| (x, y)))
                    .map(|(x, y)| blurred.data.get((y - c[1]) * cw + (x - c[0])).copied().unwrap_or([0.0; 4]))
                    .collect()
            }
        };
        if hidden.len() != rw * rh {
            continue;
        }
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                let m = coverage(s, look, x as f64 + 0.5, y as f64 + 0.5);
                if m <= 0.0 {
                    continue;
                }
                let (Some(px), Some(hp)) = (img.data.get(y * wu + x).copied(), hidden.get((y - r[1]) * rw + (x - r[0]))) else { continue };
                if let Some(o) = img.data.get_mut(y * wu + x) {
                    *o = mix(px, *hp, m);
                }
            }
        }
    }
}

/// Invert: everything but the faces is hidden.
fn apply_inverted(img: &mut Image, shapes: &[Shape], look: &Look, frame: f64, origin: [f64; 2]) {
    let (w, h) = (img.width, img.height);
    let wu = w as usize;
    let frame = if frame.is_finite() && frame > 0.0 { frame } else { f64::from(w.max(h)) };
    let hidden: Vec<Px> = match look.style {
        Style::Solid => img.data.iter().map(|p| solid(look.colour, p[3])).collect(),
        Style::Pixelate => pixelate(img, [0, 0, wu, h as usize], (look.amount / 100.0 * 0.03 * frame).max(2.0), origin),
        Style::Blur => {
            let sigma = look.amount / 100.0 * 0.02 * frame;
            if sigma < 0.3 {
                return;
            }
            gaussian_blur(img, sigma, sigma, true).data
        }
    };
    if hidden.len() != img.data.len() {
        return;
    }
    // How much each pixel is a face: the most any shape covers it.
    let mut keep = vec![0.0f32; img.data.len()];
    for s in shapes {
        let Some(r) = rect(s, look, 0.0, w, h) else { continue };
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                if let Some(k) = keep.get_mut(y * wu + x) {
                    *k = k.max(coverage(s, look, x as f64 + 0.5, y as f64 + 0.5));
                }
            }
        }
    }
    for ((o, hp), k) in img.data.iter_mut().zip(&hidden).zip(&keep) {
        *o = mix(*hp, *o, *k);
    }
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let Some(ft) = tracks(ctx.params) else { return b };
    let off = parse_off(ctx.params.s(OFF));
    let boxes: Vec<[f32; 4]> = ft.at(ctx.time).into_iter().filter(|r| !off.contains(&r.id)).map(|r| r.b).collect();
    let look = Look::of(ctx.params);
    if boxes.is_empty() && !look.invert {
        return b;
    }
    let found = shapes(&boxes, ctx.layer_size, b.offset, b.scale, look.size);
    let frame = ctx.layer_size[0].max(ctx.layer_size[1]) * b.scale;
    let origin = b.offset;
    apply(&mut b.img, &found, &look, frame, origin);
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_track::faceblur::{Options, Sample};
    use effectcraft_track::reframe::Det;

    /// A 64 × 48 checkerboard of 2-px cells (busy detail a blur flattens).
    fn checker() -> Image {
        let mut img = Image::new(64, 48);
        for y in 0..48u32 {
            for x in 0..64u32 {
                let v = if (x / 2 + y / 2) % 2 == 0 { 0.9 } else { 0.1 };
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        img
    }

    fn look(style: Style) -> Look {
        Look { style, amount: 80.0, colour: [1.0, 0.0, 0.0, 1.0], size: 0.0, feather: 0.0, ellipse: false, invert: false }
    }

    /// A face box in the middle-left: x 8..28, y 12..32.
    fn face() -> Vec<Shape> {
        vec![Shape { cx: 18.0, cy: 22.0, hx: 10.0, hy: 10.0 }]
    }

    fn changed(a: &Image, b: &Image, x: u32, y: u32) -> bool {
        let (p, q) = (a.get(x as i64, y as i64), b.get(x as i64, y as i64));
        p.iter().zip(&q).any(|(u, v)| (u - v).abs() > 1e-4)
    }

    #[test]
    fn every_style_changes_the_face_and_nothing_else() {
        for style in [Style::Blur, Style::Pixelate, Style::Solid] {
            let src = checker();
            let mut img = src.clone();
            apply(&mut img, &face(), &look(style), 64.0, [0.0; 2]);
            assert!(changed(&src, &img, 18, 22), "{style:?}: the face's centre");
            assert!(changed(&src, &img, 12, 16), "{style:?}");
            // Far from the face (beyond the 1-px anti-aliased edge): untouched.
            for (x, y) in [(40, 22), (63, 0), (18, 40), (0, 0), (31, 22)] {
                assert!(!changed(&src, &img, x, y), "{style:?}: ({x}, {y})");
            }
        }
        let mut img = checker();
        apply(&mut img, &face(), &look(Style::Solid), 64.0, [0.0; 2]);
        assert_eq!(img.get(18, 22), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn blur_flattens_the_detail_inside() {
        let src = checker();
        let mut img = src.clone();
        apply(&mut img, &face(), &look(Style::Blur), 64.0, [0.0; 2]);
        let spread = |im: &Image| {
            let v: Vec<f32> = (14..22).map(|x| im.get(x, 22)[0]).collect();
            v.iter().fold(f32::MIN, |a, b| a.max(*b)) - v.iter().fold(f32::MAX, |a, b| a.min(*b))
        };
        assert!(spread(&img) < 0.2 * spread(&src), "{} vs {}", spread(&img), spread(&src));
    }

    #[test]
    fn feather_falls_off_smoothly_outside_the_face() {
        let mut l = look(Style::Solid);
        l.feather = 100.0;
        let s = face()[0];
        // Inside: full; then a monotone fall over 10 px outside, no jumps bigger than a step.
        assert_eq!(coverage(&s, &l, 18.0, 22.0), 1.0);
        let row: Vec<f32> = (0..16).map(|i| coverage(&s, &l, 28.0 + i as f64, 22.0)).collect();
        assert_eq!(row[0], 1.0);
        for w in row.windows(2) {
            assert!(w[1] <= w[0] && w[0] - w[1] < 0.35, "{row:?}");
        }
        assert_eq!(*row.last().unwrap(), 0.0);
        // In the picture: the feathered edge blends.
        let src = checker();
        let mut img = src.clone();
        apply(&mut img, &face(), &l, 64.0, [0.0; 2]);
        let m = coverage(&s, &l, 33.5, 22.5);
        assert!(m > 0.0 && m < 1.0, "{m}");
        let want = src.get(33, 22)[0] * (1.0 - m) + m;
        assert!((img.get(33, 22)[0] - want).abs() < 1e-5);
    }

    #[test]
    fn invert_hides_everything_but_the_face() {
        for style in [Style::Blur, Style::Pixelate, Style::Solid] {
            let src = checker();
            let mut img = src.clone();
            let mut l = look(style);
            l.invert = true;
            // As if the layer were 400 px: a mosaic coarser than the checker, a visible blur.
            apply(&mut img, &face(), &l, 400.0, [0.0; 2]);
            assert!(!changed(&src, &img, 18, 22) && !changed(&src, &img, 12, 16), "{style:?}: the face stays");
            assert!(changed(&src, &img, 50, 22) || changed(&src, &img, 51, 23), "{style:?}: the rest is hidden");
        }
    }

    #[test]
    fn no_faces_change_nothing() {
        for style in [Style::Blur, Style::Pixelate, Style::Solid] {
            let src = checker();
            let mut img = src.clone();
            apply(&mut img, &[], &look(style), 64.0, [0.0; 2]);
            assert_eq!(img, src);
        }
        // Through the effect: no tracks at all, or tracks with no face at this time.
        let out = crate::run_fx(ID, &[], checker(), 0.0, crate::EffectEnv::default());
        assert_eq!(out.img, checker());
        let ft = FaceTracks::build(&[Sample { t: 5.0, faces: vec![Det { b: [0.2, 0.2, 0.4, 0.5], s: 0.9 }] }], &[], &Options::default());
        let vals = [(TRACKS, Value::Str(ft.to_json()))];
        assert_eq!(crate::run_fx(ID, &vals, checker(), 0.0, crate::EffectEnv::default()).img, checker());
        assert_ne!(crate::run_fx(ID, &vals, checker(), 5.0, crate::EffectEnv::default()).img, checker());
        // Switched off: nothing.
        let off = [(TRACKS, Value::Str(ft.to_json())), (OFF, Value::Str("1".into()))];
        assert_eq!(crate::run_fx(ID, &off, checker(), 5.0, crate::EffectEnv::default()).img, checker());
    }

    #[test]
    fn absurd_regions_dont_panic() {
        let bad = [
            [f32::NAN, 0.0, 1.0, 1.0],
            [0.0, 0.0, f32::INFINITY, 1.0],
            [0.5, 0.5, 0.4, 0.6],
            [-1e30, -1e30, 1e30, 1e30],
            [0.0, 0.0, 0.0, 0.0],
            [-5.0, -5.0, -4.0, -4.0],
            [0.99, 0.99, 50.0, 50.0],
        ];
        let found = shapes(&bad, [64.0, 48.0], [0.0; 2], 1.0, 30.0);
        assert!(found.iter().all(|s| s.hx.is_finite() && s.hy.is_finite() && s.hx < MAX_HALF));
        for style in [Style::Blur, Style::Pixelate, Style::Solid] {
            for invert in [false, true] {
                let mut l = look(style);
                l.invert = invert;
                let mut img = checker();
                apply(&mut img, &found, &l, 64.0, [0.0; 2]);
                let weird = [Shape { cx: f64::NAN, cy: 1.0, hx: 1.0, hy: f64::INFINITY }, Shape { cx: 1e300, cy: -1e300, hx: 1e300, hy: 0.0 }];
                apply(&mut img, &weird, &l, f64::NAN, [f64::NAN; 2]);
                let mut empty = Image::new(0, 0);
                apply(&mut empty, &face(), &l, 64.0, [0.0; 2]);
                let mut short = Image { width: 64, height: 48, data: vec![] };
                apply(&mut short, &face(), &l, 64.0, [0.0; 2]);
            }
        }
        let mut params = Params::default();
        params.values.insert("amount".into(), Value::Scalar(f64::NAN));
        params.values.insert("size".into(), Value::Scalar(f64::INFINITY));
        let l = Look::of(&params);
        assert!(l.amount.is_finite() && l.size.is_finite());
    }

    #[test]
    fn faces_follow_the_buffer_offset_and_scale() {
        // A face at the layer's centre, the buffer drawn at half size and moved 10 px right.
        let s = shapes(&[[0.4, 0.4, 0.6, 0.6]], [100.0, 100.0], [10.0, 0.0], 0.5, 0.0);
        assert_eq!(s.len(), 1);
        assert!((s[0].cx - 35.0).abs() < 1e-4 && (s[0].cy - 25.0).abs() < 1e-4 && (s[0].hx - 5.0).abs() < 1e-4, "{s:?}");
        let grown = shapes(&[[0.4, 0.4, 0.6, 0.6]], [100.0, 100.0], [0.0; 2], 1.0, 50.0);
        assert!((grown[0].hx - 15.0).abs() < 1e-4);
    }
}
