//! The Library's stickers: five animated vector shapes (arrow, circle highlight,
//! star burst, speech bubble, underline swipe) and a handful of one-emoji text stickers. Shapes are
//! drawn for a 1080-pixel-high sequence, centred on the layer, and scaled by the sequence's height.
//! Every sticker pops in (scale 0 → 118 → 100 %) and fades out over its last 0.2 s; the strokes
//! draw themselves on (Trim Paths), the arrow nudges and the star turns.

use effectcraft_keyframe::ShapePath;

/// What a sticker is made of.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Ellipse { size: [f64; 2] },
    Star { points: f64, outer: f64, inner: f64 },
    Path(ShapePath),
}

/// One shape of a sticker, with its paint.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub shape: Shape,
    /// Fill colour (RGBA, 0 .. 1).
    pub fill: Option<[f64; 4]>,
    /// Stroke colour and width in pixels.
    pub stroke: Option<([f64; 4], f64)>,
}

/// A vector sticker.
#[derive(Clone, Debug, PartialEq)]
pub struct Sticker {
    pub id: &'static str,
    pub name: &'static str,
    pub parts: Vec<Part>,
    /// The strokes draw themselves on over this many seconds (Trim Paths end 0 → 100 %).
    pub draw_on: Option<f64>,
    /// The sticker slides this many pixels right and back, twice.
    pub nudge: f64,
    /// The sticker turns this many degrees over its length.
    pub spin: f64,
    /// How long it stays, in seconds.
    pub seconds: f64,
}

/// The emoji stickers (one emoji each, as written escapes so no file encoding matters).
pub const EMOJI: [(&str, &str, &str); 6] = [
    ("fire", "Fire", "\u{1F525}"),
    ("star", "Star", "\u{2B50}"),
    ("thumbs-up", "Thumbs Up", "\u{1F44D}"),
    ("laugh", "Laughing", "\u{1F602}"),
    ("party", "Party", "\u{1F389}"),
    ("hundred", "One Hundred", "\u{1F4AF}"),
];

/// The emoji of an emoji sticker id.
pub fn emoji(id: &str) -> Option<&'static str> {
    EMOJI.iter().find(|e| e.0 == id).map(|e| e.2)
}

const YELLOW: [f64; 4] = [1.0, 0.84, 0.04, 1.0];
const RED: [f64; 4] = [1.0, 0.23, 0.19, 1.0];
const ORANGE: [f64; 4] = [1.0, 0.58, 0.0, 1.0];
const INK: [f64; 4] = [0.11, 0.11, 0.11, 1.0];
const WHITE: [f64; 4] = [1.0; 4];

/// A closed polygon whose listed corners are rounded by their radius (0: sharp): each rounded
/// corner becomes two vertices with tangents toward the corner, a cubic close to a circular arc.
pub fn rounded_polygon(corners: &[([f64; 2], f64)]) -> ShapePath {
    const K: f64 = 0.5523;
    let n = corners.len();
    let mut path = ShapePath { closed: true, ..ShapePath::default() };
    for i in 0..n {
        let Some(&(p, r)) = corners.get(i) else { continue };
        let prev = corners.get((i + n - 1) % n).map_or(p, |c| c.0);
        let next = corners.get((i + 1) % n).map_or(p, |c| c.0);
        if r <= 0.0 {
            path.vertices.push(p);
            path.in_tangents.push([0.0; 2]);
            path.out_tangents.push([0.0; 2]);
            continue;
        }
        let toward = |q: [f64; 2]| {
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            let len = dx.hypot(dy).max(1e-9);
            // Never round past the middle of an edge.
            let d = r.min(len / 2.0);
            [dx / len * d, dy / len * d]
        };
        let (a, b) = (toward(prev), toward(next));
        path.vertices.push([p[0] + a[0], p[1] + a[1]]);
        path.in_tangents.push([0.0; 2]);
        path.out_tangents.push([-a[0] * K, -a[1] * K]);
        path.vertices.push([p[0] + b[0], p[1] + b[1]]);
        path.in_tangents.push([-b[0] * K, -b[1] * K]);
        path.out_tangents.push([0.0; 2]);
    }
    path
}

/// An open smooth path through `points` (Catmull-Rom tangents).
pub fn smooth_line(points: &[[f64; 2]]) -> ShapePath {
    let n = points.len();
    let mut path = ShapePath { closed: false, ..ShapePath::default() };
    for i in 0..n {
        let Some(&p) = points.get(i) else { continue };
        let a = points.get(i.saturating_sub(1)).copied().unwrap_or(p);
        let b = points.get(i + 1).copied().unwrap_or(p);
        let t = [(b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0];
        path.vertices.push(p);
        path.in_tangents.push([-t[0], -t[1]]);
        path.out_tangents.push(t);
    }
    path
}

fn sticker(id: &'static str, name: &'static str, parts: Vec<Part>) -> Sticker {
    Sticker { id, name, parts, draw_on: None, nudge: 0.0, spin: 0.0, seconds: 2.0 }
}

/// Every vector sticker, in the panel's order.
pub fn stickers() -> Vec<Sticker> {
    let arrow = rounded_polygon(&[
        ([-200.0, -32.0], 8.0),
        ([50.0, -32.0], 0.0),
        ([50.0, -95.0], 10.0),
        ([205.0, 0.0], 14.0),
        ([50.0, 95.0], 10.0),
        ([50.0, 32.0], 0.0),
        ([-200.0, 32.0], 8.0),
    ]);
    let bubble = rounded_polygon(&[
        ([-220.0, -120.0], 50.0),
        ([220.0, -120.0], 50.0),
        ([220.0, 90.0], 50.0),
        ([-30.0, 90.0], 0.0),
        ([-120.0, 175.0], 0.0),
        ([-110.0, 90.0], 0.0),
        ([-220.0, 90.0], 50.0),
    ]);
    let swipe = smooth_line(&[[-230.0, 8.0], [-110.0, -10.0], [20.0, 9.0], [130.0, -8.0], [230.0, 6.0]]);
    vec![
        Sticker { nudge: 18.0, ..sticker("arrow", "Arrow", vec![Part { shape: Shape::Path(arrow), fill: Some(YELLOW), stroke: Some((INK, 8.0)) }]) },
        Sticker {
            draw_on: Some(0.5),
            ..sticker("circle", "Circle Highlight", vec![Part { shape: Shape::Ellipse { size: [440.0, 300.0] }, fill: None, stroke: Some((RED, 14.0)) }])
        },
        Sticker {
            spin: 30.0,
            ..sticker(
                "star-burst",
                "Star Burst",
                vec![Part { shape: Shape::Star { points: 10.0, outer: 200.0, inner: 130.0 }, fill: Some(YELLOW), stroke: Some((ORANGE, 10.0)) }],
            )
        },
        sticker("speech-bubble", "Speech Bubble", vec![Part { shape: Shape::Path(bubble), fill: Some(WHITE), stroke: Some((INK, 8.0)) }]),
        Sticker {
            draw_on: Some(0.35),
            ..sticker("underline", "Underline Swipe", vec![Part { shape: Shape::Path(swipe), fill: None, stroke: Some((YELLOW, 18.0)) }])
        },
    ]
}

/// The vector sticker called `id`.
pub fn find(id: &str) -> Option<Sticker> {
    stickers().into_iter().find(|s| s.id == id)
}

/// The scale keys of the pop (seconds, percent): in, overshoot, settle.
pub fn pop_keys(seconds: f64) -> [(f64, f64); 3] {
    [(0.0, 0.0), (0.18, 118.0), (0.32, 100.0)].map(|(t, v)| (f64::min(t, seconds), v))
}

/// The opacity keys of the fade-out (seconds, percent): full until 0.2 s before the end.
pub fn fade_keys(seconds: f64) -> [(f64, f64); 2] {
    [((seconds - 0.2).max(0.0), 100.0), (seconds, 0.0)]
}
