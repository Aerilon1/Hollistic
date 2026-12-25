//! Procedural test media for the golden workflows: seeded, deterministic, drawn
//! with `tiny-skia`, and never committed. Each generator's output is cached in
//! `<media root>\<generator>-<params hash>\` (the shared `regression\media\` for bin runs,
//! `target\regress\media\` for `cargo test`), so `cargo xtask assets` never sees it and nothing
//! needs an `.attribution` sidecar.
//!
//! - [`animation_twos`]: a 24 fps PNG sequence in the style of flat-colour cel animation: a character
//!   with 2–3 px line art and two-tone cel shading in a 12-colour palette ([`ANIMATION_PALETTE`]),
//!   animated on 2's with a 6-frame hold and a cut at 1.5 s, over a background that pans on 1's.
//!   The character's colours are the foreground depth plane ([`ANIMATION_FG_DEPTH`]), the rest the
//!   background plane ([`ANIMATION_BG_DEPTH`]).
//! - [`bars_clip`]: a colour-coded clip with its frame number drawn as 7-segment shapes (no
//!   fonts) and a WAV tone of its own (440 / 660 / 880 Hz for clips 0 / 1 / 2).
//!
//! - [`ExportPlate`] (`export_plate`, the export matrix's source: the `animation_twos`
//!   drawing (barcode included) as 16-bit RGBA PNGs, with a 16-bit horizontal gradient strip, a
//!   half-transparent band, and a stereo WAV (440 Hz left, 660 Hz right) with a noise click at 1.000 s.
//!
//! - [`SynthVoice`] (`synth_voice`, deterministic formant "speech", written as a
//!   Speech Studio take (`<speaker> - <words>.wav` in a `… Speech` folder) with its [`Script`]
//!   (words and pauses) beside it; [`MouthStrip`] (`mouth_strip`): a 3-frame mouth strip (closed /
//!   half / open) for Lip Flap. Neither carries a barcode. (A new generator draws nothing the old
//!   ones did, so [`GEN_VERSION`] stays: its cache folders are new names.)
//!
//! Every frame carries a frame-id barcode in its top-left corner ([`draw_barcode`],
//! [`decode_barcode`]): a black guard cell, 16 data cells and a white guard cell, encoding
//! (source frame, tag), the tag being the drawing (animation) or the clip number (bars).

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Mask, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform};

use crate::compare::{self, Audio};

/// The generators' version: bump it whenever any generator draws differently. It is part of
/// every media cache key and of every checkpoint's STALE hash, so references made from the old
/// pixels are reported STALE instead of failing in confusing ways.
pub const GEN_VERSION: u32 = 1;

/// The locked `tiny-skia` version (`Cargo.lock`) that draws the media. It is part
/// of every media cache key and, when it differs from [`DRAWING_LIB_BASELINE`], of every
/// checkpoint's STALE hash, so a drawing-library upgrade (which can change pixels without a
/// [`GEN_VERSION`] bump) marks references STALE instead of FAIL. The unit test
/// `the_drawing_library_version_matches_the_lock` fails after an upgrade until this is updated.
pub const DRAWING_LIB_VERSION: &str = "0.12.0";

/// The `tiny-skia` version the current references were blessed with. After an upgrade, check the
/// media still draws the same pixels (the `cpu` run says so): if it does, move this to the new
/// version; if not, leave it, re-bless, then move it.
pub const DRAWING_LIB_BASELINE: &str = "0.12.0";

/// What the STALE hash adds for the drawing library: nothing while it is the blessed one (so the
/// existing hashes stay valid), the version otherwise.
pub fn drawing_lib_stamp(version: &str) -> Option<&str> {
    (version != DRAWING_LIB_BASELINE).then_some(version)
}

/// Data cells of the barcode (plus a black guard cell before and a white one after).
pub const BARCODE_CELLS: u32 = 16;
/// Bits of the barcode's frame field (the remaining `16 - FRAME_BITS` are the tag).
pub const FRAME_BITS: u32 = 10;
const TAG_BITS: u32 = BARCODE_CELLS - FRAME_BITS;

/// The barcode's cell size for a frame `height` pixels tall: 1/36 of the height (5 px at 180),
/// so the strip scales with the frame and decodes at any size of the same aspect.
pub fn cell_size(height: u32) -> f32 {
    height as f32 / 36.0
}

/// What the barcode says: the source frame and a tag (drawing or clip number).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameId {
    pub frame: u32,
    pub tag: u32,
}

impl FrameId {
    pub fn new(frame: u32, tag: u32) -> FrameId {
        FrameId { frame: frame & ((1 << FRAME_BITS) - 1), tag: tag & ((1 << TAG_BITS) - 1) }
    }
    fn bits(self) -> u32 {
        (self.frame << TAG_BITS) | self.tag
    }
    fn from_bits(b: u32) -> FrameId {
        FrameId { frame: b >> TAG_BITS, tag: b & ((1 << TAG_BITS) - 1) }
    }
    pub fn to_json(self) -> Value {
        json!([self.frame, self.tag])
    }
    pub fn from_json(v: &Value) -> Option<FrameId> {
        let a = v.as_array()?;
        Some(FrameId::new(a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32))
    }
}

fn cell_rect(i: u32, c: f32) -> Option<Rect> {
    Rect::from_xywh(c + i as f32 * c, c, c, c)
}

/// Draw the barcode of `id` into the top-left corner.
pub fn draw_barcode(pm: &mut Pixmap, id: FrameId) {
    let c = cell_size(pm.height());
    let bits = id.bits();
    for i in 0..BARCODE_CELLS + 2 {
        let on = match i {
            0 => false,
            i if i == BARCODE_CELLS + 1 => true,
            i => (bits >> (BARCODE_CELLS - i)) & 1 == 1,
        };
        let v = if on { 255 } else { 0 };
        if let Some(r) = cell_rect(i, c) {
            pm.fill_rect(r, &solid([v, v, v]), Transform::identity(), None);
        }
    }
}

/// Mean luma (0..1) of the middle of cell `i`.
fn cell_luma(img: &image::RgbaImage, i: u32, c: f32) -> Option<f32> {
    let x0 = c + i as f32 * c;
    let (a, b) = ((x0 + c * 0.3).round() as u32, (x0 + c * 0.7).round() as u32);
    let (ya, yb) = ((c * 1.3).round() as u32, (c * 1.7).round() as u32);
    let (mut sum, mut n) = (0.0f32, 0u32);
    for y in ya..yb.max(ya + 1) {
        for x in a..b.max(a + 1) {
            let p = img.get_pixel_checked(x, y)?;
            sum += (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
            n += 1;
        }
    }
    (n > 0).then(|| sum / n as f32)
}

/// Read the barcode of a rendered frame (any size of the media's aspect). `None` when the strip
/// isn't there or isn't clean black and white: a cross-fade of two frames with different ids
/// leaves grey cells, so in-betweens decode as `None` rather than as a wrong id.
pub fn decode_barcode(img: &image::RgbaImage) -> Option<FrameId> {
    decode_barcode_with(img, 0.1)
}

/// [`decode_barcode`] with a wider grey zone: a cell reads black below `margin`
/// and white above `1 - margin` (0.1 is the strict reading, 0.3 reads a lossy codec's ringing).
pub fn decode_barcode_with(img: &image::RgbaImage, margin: f32) -> Option<FrameId> {
    let c = cell_size(img.height());
    if c < 2.0 {
        return None;
    }
    let level = |i: u32| -> Option<bool> {
        let v = cell_luma(img, i, c)?;
        if v < margin {
            Some(false)
        } else if v > 1.0 - margin {
            Some(true)
        } else {
            None
        }
    };
    if level(0)? || !level(BARCODE_CELLS + 1)? {
        return None;
    }
    let mut bits = 0u32;
    for i in 1..=BARCODE_CELLS {
        bits = (bits << 1) | u32::from(level(i)?);
    }
    Some(FrameId::from_bits(bits))
}

// ---------------------------------------------------------------- drawing helpers

fn solid(rgb: [u8; 3]) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color_rgba8(rgb[0], rgb[1], rgb[2], 255);
    // Hard edges: every pixel is exactly a palette colour.
    p.anti_alias = false;
    p
}

fn oval(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<tiny_skia::Path> {
    PathBuilder::from_oval(Rect::from_xywh(cx - rx, cy - ry, rx * 2.0, ry * 2.0)?)
}

fn fill(pm: &mut Pixmap, path: &Option<tiny_skia::Path>, rgb: [u8; 3], mask: Option<&Mask>) {
    if let Some(p) = path {
        pm.fill_path(p, &solid(rgb), FillRule::Winding, Transform::identity(), mask);
    }
}

fn stroke(pm: &mut Pixmap, path: &Option<tiny_skia::Path>, rgb: [u8; 3], width: f32) {
    if let Some(p) = path {
        let st = Stroke { width, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() };
        pm.stroke_path(p, &solid(rgb), &st, Transform::identity(), None);
    }
}

fn mask_of(w: u32, h: u32, path: &Option<tiny_skia::Path>) -> Option<Mask> {
    let mut m = Mask::new(w, h)?;
    m.fill_path(path.as_ref()?, FillRule::Winding, false, Transform::identity());
    Some(m)
}

fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> Option<tiny_skia::Path> {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    pb.finish()
}

/// SplitMix64: a seeded, portable generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in 0..1.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn png_rgb(pm: &Pixmap) -> image::RgbImage {
    let mut img = image::RgbImage::new(pm.width(), pm.height());
    for (o, px) in img.pixels_mut().zip(pm.data().as_chunks::<4>().0) {
        // Opaque: premultiplied equals straight.
        *o = image::Rgb([px[0], px[1], px[2]]);
    }
    img
}

fn save_png(pm: &Pixmap, path: &Path) -> Result<(), String> {
    png_rgb(pm).save_with_format(path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- animation_twos

/// The 12 colours of [`animation_twos`]: the character's seven (line, skin, skin shadow, shirt,
/// shirt shadow, hair, hair shadow), then the background's five (sky, cloud, far hill, near
/// hill, ground). The barcode's black and white are the only other colours in a frame.
pub const ANIMATION_PALETTE: [[u8; 3]; 12] = [
    [34, 28, 46],
    [246, 214, 186],
    [214, 168, 140],
    [232, 86, 92],
    [176, 52, 72],
    [70, 60, 120],
    [46, 38, 86],
    [150, 200, 240],
    [244, 248, 252],
    [120, 170, 150],
    [80, 140, 100],
    [170, 140, 90],
];
/// How many of [`ANIMATION_PALETTE`]'s colours (from the start) are the character's.
pub const ANIMATION_FG_COLOURS: usize = 7;
/// Nearness (1 = near) of the foreground plane (the character).
pub const ANIMATION_FG_DEPTH: f32 = 0.9;
/// Nearness of the background plane.
pub const ANIMATION_BG_DEPTH: f32 = 0.2;

const LINE: [u8; 3] = ANIMATION_PALETTE[0];
const SKIN: [u8; 3] = ANIMATION_PALETTE[1];
const SKIN_SH: [u8; 3] = ANIMATION_PALETTE[2];
const SHIRT: [u8; 3] = ANIMATION_PALETTE[3];
const SHIRT_SH: [u8; 3] = ANIMATION_PALETTE[4];
const HAIR: [u8; 3] = ANIMATION_PALETTE[5];
const HAIR_SH: [u8; 3] = ANIMATION_PALETTE[6];
const SKY: [u8; 3] = ANIMATION_PALETTE[7];
const CLOUD: [u8; 3] = ANIMATION_PALETTE[8];
const HILL_FAR: [u8; 3] = ANIMATION_PALETTE[9];
const HILL_NEAR: [u8; 3] = ANIMATION_PALETTE[10];
const GROUND: [u8; 3] = ANIMATION_PALETTE[11];

/// `animation_twos` at 24 fps: what's drawn on each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationFrame {
    pub frame: u32,
    pub drawing: u32,
    /// 0 before the cut, 1 after.
    pub shot: u32,
    /// The frame repeats the drawing of the frame before it (on 2's, or the hold).
    pub repeat: bool,
}

/// The first frame of the 6-frame hold, its length, and the cut (1.5 s at 24 fps).
pub const ANIMATION_HOLD: (u32, u32) = (18, 6);
pub const ANIMATION_CUT: u32 = 36;
pub const ANIMATION_FPS: u32 = 24;

/// The drawing on frame `f`: on 2's, except the hold (one drawing for 6 frames) and the cut
/// (a new drawing starts on the cut frame).
pub fn animation_frame(f: u32) -> AnimationFrame {
    let (hs, hl) = ANIMATION_HOLD;
    let (drawing, start) = if f < hs {
        (f / 2, f - f % 2)
    } else if f < hs + hl {
        (hs / 2, hs)
    } else if f < ANIMATION_CUT {
        let k = (f - hs - hl) / 2;
        (hs / 2 + 1 + k, hs + hl + 2 * k)
    } else {
        let before = hs / 2 + 1 + (ANIMATION_CUT - hs - hl).div_ceil(2);
        let k = (f - ANIMATION_CUT) / 2;
        (before + k, ANIMATION_CUT + 2 * k)
    };
    AnimationFrame { frame: f, drawing, shot: u32::from(f >= ANIMATION_CUT), repeat: f != start }
}

/// Parameters of [`animation_twos`] (CPU tier default 320×180 for 2 s).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationTwos {
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub seed: u64,
    /// The clean plate: everything but the character (W6's fill checkpoint).
    pub plate: bool,
}

impl Default for AnimationTwos {
    fn default() -> Self {
        AnimationTwos { width: 320, height: 180, seconds: 2.0, seed: 1, plate: false }
    }
}

impl AnimationTwos {
    pub fn frames(&self) -> u32 {
        (self.seconds * ANIMATION_FPS as f64).round().max(1.0) as u32
    }

    /// Frame `f` drawn (deterministic in `f` and the seed).
    pub fn draw(&self, f: u32) -> Option<Pixmap> {
        let (w, h) = (self.width, self.height);
        let mut pm = Pixmap::new(w, h)?;
        let (wf, hf) = (w as f32, h as f32);
        let s = hf / 180.0;
        let af = animation_frame(f);
        let mut rng = Rng(self.seed ^ (u64::from(af.shot) << 32));
        // Background, panning on 1's (a new layout after the cut).
        pm.fill(Color::from_rgba8(SKY[0], SKY[1], SKY[2], 255));
        let pan = f as f32 * 2.0 * s;
        let wrap = |x: f32, period: f32| x.rem_euclid(period) - period * 0.15;
        let period = wf * 1.3;
        for _ in 0..4 {
            let (bx, by) = (rng.unit() * period, (0.08 + rng.unit() * 0.25) * hf);
            let x = wrap(bx - pan * 0.5, period);
            fill(&mut pm, &oval(x, by, 22.0 * s, 8.0 * s), CLOUD, None);
            fill(&mut pm, &oval(x + 14.0 * s, by - 4.0 * s, 14.0 * s, 7.0 * s), CLOUD, None);
        }
        for _ in 0..5 {
            let bx = rng.unit() * period;
            let x = wrap(bx - pan * 0.8, period);
            fill(&mut pm, &oval(x, 0.72 * hf, (40.0 + rng.unit() * 30.0) * s, (26.0 + rng.unit() * 16.0) * s), HILL_FAR, None);
        }
        for _ in 0..4 {
            let bx = rng.unit() * period;
            let x = wrap(bx - pan, period);
            fill(&mut pm, &oval(x, 0.8 * hf, (36.0 + rng.unit() * 20.0) * s, (18.0 + rng.unit() * 8.0) * s), HILL_NEAR, None);
        }
        if let Some(r) = Rect::from_xywh(0.0, 0.84 * hf, wf, 0.16 * hf + 1.0) {
            pm.fill_rect(r, &solid(GROUND), Transform::identity(), None);
        }
        if !self.plate {
            self.draw_character(&mut pm, af, s);
        }
        draw_barcode(&mut pm, FrameId::new(f, af.drawing));
        Some(pm)
    }

    fn draw_character(&self, pm: &mut Pixmap, af: AnimationFrame, s: f32) {
        let (w, h) = (pm.width(), pm.height());
        let (wf, hf) = (w as f32, h as f32);
        let d = af.drawing as f32;
        // The character walks a few pixels per drawing; after the cut it stands on the left,
        // facing the other way.
        let (cx, dir) =
            if af.shot == 0 { (wf * 0.55 + ((af.drawing % 8) as f32 - 4.0) * 3.0 * s, 1.0) } else { (wf * 0.3 + ((af.drawing % 6) as f32) * 2.0 * s, -1.0) };
        let bob = (d * 0.9).sin() * 3.0 * s;
        let cy = hf * 0.55 + bob;
        let lw = 2.5 * s;
        let swing = (d * 1.3).sin() * 0.6;
        // Arms behind the torso: an outline stroke, then skin.
        let ty = cy + 18.0 * s;
        for side in [-1.0f32, 1.0] {
            let (sx, sy) = (cx + side * 11.0 * s, ty - 10.0 * s);
            // Angle from straight down; the two arms swing in opposite directions.
            let a = side * 0.35 + swing * dir;
            let (ex, ey) = (sx + a.sin() * 22.0 * s, sy + a.cos() * 22.0 * s);
            let arm = line(sx, sy, ex, ey);
            stroke(pm, &arm, LINE, 5.0 * s + 2.0 * lw);
            stroke(pm, &arm, SKIN, 5.0 * s);
        }
        // Torso with a cel shadow on the side away from the light.
        let torso = oval(cx, ty, 13.0 * s, 18.0 * s);
        fill(pm, &torso, SHIRT, None);
        if let Some(m) = mask_of(w, h, &torso) {
            fill(pm, &oval(cx + dir * 8.0 * s, ty + 3.0 * s, 9.0 * s, 18.0 * s), SHIRT_SH, Some(&m));
        }
        stroke(pm, &torso, LINE, lw);
        // Head, its shadow, hair.
        let (hx, hy) = (cx, cy - 12.0 * s);
        let head = oval(hx, hy, 12.0 * s, 12.0 * s);
        fill(pm, &head, SKIN, None);
        if let Some(m) = mask_of(w, h, &head) {
            fill(pm, &oval(hx + dir * 9.0 * s, hy + 2.0 * s, 8.0 * s, 13.0 * s), SKIN_SH, Some(&m));
            if let Some(r) = Rect::from_xywh(hx - 13.0 * s, hy - 13.0 * s, 26.0 * s, (8.0 + (d * 0.7).sin()) * s) {
                pm.fill_rect(r, &solid(HAIR), Transform::identity(), Some(&m));
            }
            if let Some(r) = Rect::from_xywh(hx + dir.min(0.0) * 13.0 * s + dir.max(0.0) * 4.0 * s, hy - 13.0 * s, 9.0 * s, 6.0 * s) {
                pm.fill_rect(r, &solid(HAIR_SH), Transform::identity(), Some(&m));
            }
        }
        stroke(pm, &head, LINE, lw);
        // Eyes.
        for e in [-4.0f32, 3.0] {
            if let Some(r) = Rect::from_xywh(hx + dir * e * s - s, hy - 1.0 * s, 2.0 * s, 3.0 * s) {
                pm.fill_rect(r, &solid(LINE), Transform::identity(), None);
            }
        }
    }

    pub fn to_params(&self) -> Value {
        let mut v = json!({"width": self.width, "height": self.height, "seconds": self.seconds, "seed": self.seed});
        // Only when set: every other medium keeps its parameters (and its hash).
        if self.plate {
            v["plate"] = json!(true);
        }
        v
    }

    pub fn from_params(p: &Value) -> Result<AnimationTwos, String> {
        let d = AnimationTwos::default();
        let a = AnimationTwos {
            width: u_param(p, "width", d.width)?,
            height: u_param(p, "height", d.height)?,
            seconds: f_param(p, "seconds", d.seconds)?,
            seed: p.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
            plate: match p.get("plate") {
                None | Some(Value::Null) => false,
                Some(v) => v.as_bool().ok_or("animation_twos: plate: true or false")?,
            },
        };
        if a.frames() > 1 << FRAME_BITS || animation_frame(a.frames().saturating_sub(1)).drawing >= 1 << TAG_BITS {
            return Err(format!("animation_twos: {} s is too long for the barcode", a.seconds));
        }
        Ok(a)
    }
}

// ---------------------------------------------------------------- GPU crops

/// The side of a GPU reference crop ([`animation_regions`]).
pub const CROP: u32 = 512;

/// The names of [`animation_regions`], in order.
pub const REGIONS: [&str; 4] = ["barcode", "lineart", "flat", "edge"];

/// One region of an [`animation_twos`] frame: the crop stored for GPU references
/// (`x, y, w, h`: [`CROP`]² placed around the feature and kept inside the frame) and its core,
/// the feature itself (a box of a fixed size in the frame's own scale, inside the crop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: &'static str,
    pub crop: (u32, u32, u32, u32),
    pub core: (u32, u32, u32, u32),
}

/// Where `animation_twos`' features are in a `w`×`h` frame of it (or of a comp that
/// shows it full frame, upscaled or not), from the generator's own geometry scaled to the size:
/// `barcode` (the frame-id strip's first cells, top left), `lineart` (the head's outline), `flat`
/// (the flat ground fill, bottom right) and `edge` (the torso's edge against the background).
/// Placed for the first shot (before the cut at 1.5 s), around the character's mean position.
pub fn animation_regions(w: u32, h: u32) -> Vec<Region> {
    let (wf, hf) = (w as f32, h as f32);
    let s = hf / 180.0;
    let c = cell_size(h);
    // The character's mean centre on the first shot (`draw_character`: 0.55 w ± 12 s, 0.55 h).
    let (cx, cy) = (wf * 0.55, hf * 0.55);
    let core_half = 20.0 * s;
    let place = |x: f32, y: f32| -> (u32, u32, u32, u32) {
        let (cw, ch) = (CROP.min(w), CROP.min(h));
        let x0 = (x - cw as f32 / 2.0).round().clamp(0.0, (w - cw) as f32) as u32;
        let y0 = (y - ch as f32 / 2.0).round().clamp(0.0, (h - ch) as f32) as u32;
        (x0, y0, cw, ch)
    };
    let core = |x: f32, y: f32, half: f32| -> (u32, u32, u32, u32) {
        let x0 = (x - half).max(0.0).round() as u32;
        let y0 = (y - half).max(0.0).round() as u32;
        let side = (2.0 * half).round() as u32;
        (x0, y0, side.min(w.saturating_sub(x0)), side.min(h.saturating_sub(y0)))
    };
    // The ground band is 0.84 h – h: its core stays inside it (half 12 s = 0.067 h).
    let (fx, fy) = (wf * 0.85, hf * 0.92);
    let (hx, hy) = (cx, cy - 12.0 * s);
    let (ex, ey) = (cx + 13.0 * s, cy + 18.0 * s);
    let cs = c.round() as u32;
    vec![
        Region { name: REGIONS[0], crop: (0, 0, CROP.min(w), CROP.min(h)), core: (cs, cs, cs, cs) },
        Region { name: REGIONS[1], crop: place(hx, hy), core: core(hx, hy, core_half) },
        Region { name: REGIONS[2], crop: place(fx, fy), core: core(fx, fy, 12.0 * s) },
        Region { name: REGIONS[3], crop: place(ex, ey), core: core(ex, ey, core_half) },
    ]
}

// ---------------------------------------------------------------- bars_clip

/// Background colours of the clips, by number.
pub const BARS_COLOURS: [[u8; 3]; 3] = [[180, 50, 50], [40, 150, 70], [50, 80, 190]];
/// The colour bars along the bottom of every bars clip.
const BARS: [[u8; 3]; 7] = [[192, 192, 192], [192, 192, 0], [0, 192, 192], [0, 192, 0], [192, 0, 192], [192, 0, 0], [0, 0, 192]];
/// Sample rate of the clips' WAV tones.
pub const BARS_RATE: u32 = 48_000;

/// The tone of clip `n`: 440, 660, 880 Hz, … (220 Hz apart).
pub fn bars_tone(n: u32) -> f64 {
    440.0 + 220.0 * n as f64
}

/// Parameters of [`bars_clip`].
#[derive(Clone, Debug, PartialEq)]
pub struct BarsClip {
    pub n: u32,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
}

impl Default for BarsClip {
    fn default() -> Self {
        BarsClip { n: 0, fps: 30.0, width: 320, height: 180, seconds: 2.0 }
    }
}

/// The segments (a b c d e f g) lit for each digit.
const SEGMENTS: [u8; 10] = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F];

fn draw_digit(pm: &mut Pixmap, digit: u32, x: f32, y: f32, dw: f32, dh: f32, t: f32, rgb: [u8; 3]) {
    let Some(&lit) = SEGMENTS.get(digit as usize) else { return };
    let half = dh / 2.0;
    // (x, y, w, h) of segments a..g.
    let segs = [
        (x, y, dw, t),
        (x + dw - t, y, t, half),
        (x + dw - t, y + half, t, half),
        (x, y + dh - t, dw, t),
        (x, y + half, t, half),
        (x, y, t, half),
        (x, y + half - t / 2.0, dw, t),
    ];
    for (i, (sx, sy, sw, sh)) in segs.into_iter().enumerate() {
        if lit >> i & 1 == 1
            && let Some(r) = Rect::from_xywh(sx, sy, sw, sh)
        {
            pm.fill_rect(r, &solid(rgb), Transform::identity(), None);
        }
    }
}

impl BarsClip {
    pub fn frames(&self) -> u32 {
        (self.seconds * self.fps).round().max(1.0) as u32
    }

    pub fn draw(&self, f: u32) -> Option<Pixmap> {
        let (w, h) = (self.width, self.height);
        let mut pm = Pixmap::new(w, h)?;
        let (wf, hf) = (w as f32, h as f32);
        let base = BARS_COLOURS[(self.n % 3) as usize];
        let k = 1.0 - 0.25 * (self.n / 3).min(3) as f32;
        let bg = base.map(|c| (c as f32 * k).round() as u8);
        pm.fill(Color::from_rgba8(bg[0], bg[1], bg[2], 255));
        let bw = wf / BARS.len() as f32;
        for (i, c) in BARS.iter().enumerate() {
            if let Some(r) = Rect::from_xywh(i as f32 * bw, 0.82 * hf, bw + 1.0, 0.18 * hf + 1.0) {
                pm.fill_rect(r, &solid(*c), Transform::identity(), None);
            }
        }
        let text = f.to_string();
        let (dh, dw, t) = (0.42 * hf, 0.2 * hf, 0.055 * hf);
        let gap = 0.06 * hf;
        let total = text.len() as f32 * (dw + gap) - gap;
        let (x0, y0) = ((wf - total) / 2.0, 0.24 * hf);
        for (i, ch) in text.chars().enumerate() {
            draw_digit(&mut pm, ch.to_digit(10).unwrap_or(0), x0 + i as f32 * (dw + gap), y0, dw, dh, t, [255, 255, 255]);
        }
        draw_barcode(&mut pm, FrameId::new(f, self.n));
        Some(pm)
    }

    /// The clip's tone, as long as its frames, stereo 16-bit at [`BARS_RATE`].
    pub fn tone(&self) -> Audio {
        let n = (self.frames() as f64 / self.fps * BARS_RATE as f64).round() as usize;
        let freq = bars_tone(self.n);
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (0.3 * (std::f64::consts::TAU * freq * i as f64 / BARS_RATE as f64).sin()) as f32;
            samples.extend([v, v]);
        }
        Audio { rate: BARS_RATE, channels: 2, samples }
    }

    pub fn to_params(&self) -> Value {
        json!({"n": self.n, "fps": self.fps, "width": self.width, "height": self.height, "seconds": self.seconds})
    }

    pub fn from_params(p: &Value) -> Result<BarsClip, String> {
        let d = BarsClip::default();
        let b = BarsClip {
            n: u_param(p, "n", d.n)?,
            fps: f_param(p, "fps", d.fps)?,
            width: u_param(p, "width", d.width)?,
            height: u_param(p, "height", d.height)?,
            seconds: f_param(p, "seconds", d.seconds)?,
        };
        if !(1.0..=240.0).contains(&b.fps) {
            return Err(format!("bars_clip: fps {} out of range", b.fps));
        }
        if b.frames() > 1 << FRAME_BITS || b.n >= 1 << TAG_BITS {
            return Err("bars_clip: too many frames or clips for the barcode".into());
        }
        Ok(b)
    }
}

fn u_param(p: &Value, k: &str, d: u32) -> Result<u32, String> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(d),
        Some(v) => v.as_u64().filter(|x| (1..=8192).contains(x) || k == "n").map(|x| x as u32).ok_or_else(|| format!("{k}: a whole number, not {v}")),
    }
}

fn f_param(p: &Value, k: &str, d: f64) -> Result<f64, String> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(d),
        Some(v) => v.as_f64().filter(|x| *x > 0.0 && *x <= 600.0).ok_or_else(|| format!("{k}: a positive number, not {v}")),
    }
}

// ---------------------------------------------------------------- export_plate

/// The two tones of the plate's audio (left, right).
pub const PLATE_TONES: [f64; 2] = [440.0, 660.0];
/// Where the plate's audio click starts (s) and how long it lasts (ms).
pub const PLATE_CLICK_S: f64 = 1.0;
pub const PLATE_CLICK_MS: f64 = 5.0;
/// The half-transparent band's alpha (of 65535).
pub const PLATE_BAND_ALPHA: u16 = 32_768;

/// Parameters of [`ExportPlate`] (`export_plate`): the export matrix's source.
/// Frames are the [`AnimationTwos`] drawing at 24 fps (barcode included), stored as 16-bit RGBA PNGs
/// with, drawn over them:
/// - a **gradient strip**: grey, one 16-bit step per column (`x / (width - 1)` of full scale), in
///   the ground band below the character ([`ExportPlate::strip`]): 10-bit and float outputs have
///   something to keep that 8 bits cannot;
/// - a **half-transparent band** ([`ExportPlate::band`]): alpha 32768 of 65535, opaque elsewhere,
///   for the formats that carry alpha;
///
/// and a stereo WAV: 440 Hz on the left, 660 Hz on the right, 0.3 full scale, with a 5 ms burst
/// of seeded noise on both channels starting at exactly 1.000 s (the alignment click).
#[derive(Clone, Debug, PartialEq)]
pub struct ExportPlate {
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub seed: u64,
}

impl Default for ExportPlate {
    fn default() -> Self {
        ExportPlate { width: 320, height: 180, seconds: 2.0, seed: 1 }
    }
}

impl ExportPlate {
    pub fn frames(&self) -> u32 {
        (self.seconds * ANIMATION_FPS as f64).round().max(1.0) as u32
    }

    fn animation(&self) -> AnimationTwos {
        AnimationTwos { width: self.width, height: self.height, seconds: self.seconds, seed: self.seed, plate: false }
    }

    /// The gradient strip `[x, y, w, h]`: the full width, rows 0.86 h to 0.93 h (inside the ground
    /// band, which starts at 0.84 h, below everything the character draws).
    pub fn strip(&self) -> [u32; 4] {
        let (y0, y1) = ((0.86 * self.height as f64).round() as u32, (0.93 * self.height as f64).round() as u32);
        [0, y0, self.width, y1.saturating_sub(y0).max(1)]
    }

    /// The half-transparent band `[x, y, w, h]`: columns 0.80 w to 0.92 w, rows 0.10 h to 0.80 h
    /// (clear of the barcode, which is at the top left, and of the gradient strip).
    pub fn band(&self) -> [u32; 4] {
        let (x0, x1) = ((0.80 * self.width as f64).round() as u32, (0.92 * self.width as f64).round() as u32);
        let (y0, y1) = ((0.10 * self.height as f64).round() as u32, (0.80 * self.height as f64).round() as u32);
        [x0, y0, x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1)]
    }

    /// Frame `f` as 16-bit RGBA (straight alpha).
    pub fn draw(&self, f: u32) -> Option<image::ImageBuffer<image::Rgba<u16>, Vec<u16>>> {
        let pm = self.animation().draw(f)?;
        let (w, h) = (pm.width(), pm.height());
        let mut out: image::ImageBuffer<image::Rgba<u16>, Vec<u16>> = image::ImageBuffer::new(w, h);
        for (o, px) in out.pixels_mut().zip(pm.data().as_chunks::<4>().0) {
            // Opaque: premultiplied equals straight. 8 bits widened exactly (v * 257).
            *o = image::Rgba([px[0], px[1], px[2], 255].map(|v| u16::from(v) * 257));
        }
        let [bx, by, bw, bh] = self.band();
        for y in by..(by + bh).min(h) {
            for x in bx..(bx + bw).min(w) {
                if let Some(p) = out.get_pixel_mut_checked(x, y) {
                    p[3] = PLATE_BAND_ALPHA;
                }
            }
        }
        let [sx, sy, sw, sh] = self.strip();
        let last = f64::from(w.max(2) - 1);
        for x in sx..(sx + sw).min(w) {
            let g = (f64::from(x) / last * 65535.0).round() as u16;
            for y in sy..(sy + sh).min(h) {
                if let Some(p) = out.get_pixel_mut_checked(x, y) {
                    *p = image::Rgba([g, g, g, u16::MAX]);
                }
            }
        }
        Some(out)
    }

    /// The plate's stereo audio at [`BARS_RATE`], as long as its frames.
    pub fn audio(&self) -> Audio {
        let n = (self.seconds * BARS_RATE as f64).round() as usize;
        let start = (PLATE_CLICK_S * BARS_RATE as f64).round() as usize;
        let click = start..start + (PLATE_CLICK_MS / 1000.0 * BARS_RATE as f64).round() as usize;
        let mut rng = Rng(self.seed ^ 0xC11C_C11C);
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f64 / BARS_RATE as f64;
            let mut lr = PLATE_TONES.map(|f| (0.3 * (std::f64::consts::TAU * f * t).sin()) as f32);
            if click.contains(&i) {
                for v in &mut lr {
                    *v += 0.6 * (rng.unit() * 2.0 - 1.0);
                }
            }
            samples.extend(lr);
        }
        Audio { rate: BARS_RATE, channels: 2, samples }
    }

    pub fn to_params(&self) -> Value {
        json!({"width": self.width, "height": self.height, "seconds": self.seconds, "seed": self.seed})
    }

    pub fn from_params(p: &Value) -> Result<ExportPlate, String> {
        let d = ExportPlate::default();
        let e = ExportPlate {
            width: u_param(p, "width", d.width)?,
            height: u_param(p, "height", d.height)?,
            seconds: f_param(p, "seconds", d.seconds)?,
            seed: p.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
        };
        if e.width < 32 || e.height < 36 {
            return Err("export_plate: at least 32×36 (the barcode needs 2 px cells)".into());
        }
        // The same limits as the drawing it is made of (barcode field widths).
        AnimationTwos::from_params(&e.animation().to_params()).map(|_| e)
    }
}

// ---------------------------------------------------------------- synth_voice, mouth_strip

/// The folder [`SynthVoice`] writes its takes into: `tts.place` treats a
/// `<speaker> - <words>.wav` in a folder whose name ends in "Speech" as a Speech Studio take.
pub const SPEECH_FOLDER: &str = "Dialogue Speech";
/// The sample rate of `synth_voice` takes (48 kHz mono 16-bit WAV).
pub const VOICE_RATE: u32 = 48_000;
/// Silence before the first word and after the last one (s).
pub const VOICE_LEAD: f64 = 0.1;
pub const VOICE_TAIL: f64 = 0.1;
/// The silence between two words of a phrase (s): longer than the scripted
/// recogniser's 120 ms run split, far shorter than Remove Silence's 0.5 s minimum.
pub const VOICE_WORD_GAP: f64 = 0.15;
/// The default length of a scripted pause is seeded in this range (s).
pub const VOICE_PAUSE: (f64, f64) = (0.3, 0.8);
/// RMS of a word's voiced part (about −14 dBFS) and of a fricative (−20 dBFS).
const VOICE_LEVEL: f64 = 0.2;
const FRICATIVE_LEVEL: f64 = 0.1;
/// The optional mains hum: a 50 Hz sine peaking at −30 dBFS (the EQ check).
pub const HUM_HZ: f64 = 50.0;
pub const HUM_PEAK: f64 = 0.031_622_776;
/// The optional room tone (RMS, −50 dBFS) and music bed (each chord's peak, −12 dBFS).
const ROOM_RMS: f64 = 0.003_162_278;
const MUSIC_PEAK: f64 = 0.251_188_64;

/// One scripted word of a take (seconds from the start of the WAV).
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// What a `synth_voice` take says and when: its words, its scripted pauses
/// (`[start, end)` between two words) and its length. Written next to the WAV (`<take>.json`)
/// and into `media.json` (`$take.script`), so every check reads the same truth.
#[derive(Clone, Debug, PartialEq)]
pub struct Script {
    pub words: Vec<ScriptWord>,
    pub pauses: Vec<(f64, f64)>,
    pub seconds: f64,
}

impl Script {
    pub fn to_json(&self) -> Value {
        json!({
            "words": self.words.iter().map(|w| json!({"text": w.text, "start": w.start, "end": w.end})).collect::<Vec<_>>(),
            "pauses": self.pauses.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(),
            "seconds": self.seconds,
        })
    }

    /// The script written by [`Script::to_json`] (`$take.script` in a workflow).
    pub fn from_json(v: &Value) -> Result<Script, String> {
        let words = v
            .get("words")
            .and_then(Value::as_array)
            .ok_or("script: no `words`")?
            .iter()
            .map(|w| Some(ScriptWord { text: w.get("text")?.as_str()?.to_string(), start: w.get("start")?.as_f64()?, end: w.get("end")?.as_f64()? }))
            .collect::<Option<Vec<_>>>()
            .ok_or("script: each word is {text, start, end}")?;
        let pauses = v
            .get("pauses")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()?)))
            .collect::<Option<Vec<_>>>()
            .ok_or("script: each pause is [start, end]")?;
        Ok(Script { words, pauses, seconds: v.get("seconds").and_then(Value::as_f64).unwrap_or(0.0) })
    }
}

/// Parameters of `synth_voice`: deterministic formant "speech". A
/// glottal pulse train (110 Hz for speaker A, 210 Hz for B, `pitch` for anyone else) through
/// three formant resonators, one vowel per syllable (the word's vowel groups), a noise burst
/// before words that start with a fricative, 150 ms between the words of a phrase and a scripted
/// pause wherever `text` has a `/` (`pauses`, seconds, else seeded in [`VOICE_PAUSE`]). Optional
/// mixes: `hum` ([`HUM_HZ`] at −30 dBFS), `room` (room tone at −50 dBFS) and `music` (a bed of
/// enveloped sine chords at −12 dBFS). The take is `<speaker> - <words>.wav` in a
/// [`SPEECH_FOLDER`] folder, the way Speech Studio names its takes.
#[derive(Clone, Debug, PartialEq)]
pub struct SynthVoice {
    pub speaker: String,
    pub text: String,
    pub seed: u64,
    pub pitch: f64,
    pub pauses: Option<Vec<f64>>,
    pub hum: bool,
    pub room: bool,
    pub music: bool,
}

impl Default for SynthVoice {
    fn default() -> Self {
        SynthVoice { speaker: "A".into(), text: "hello there / how are you".into(), seed: 1, pitch: 110.0, pauses: None, hum: false, room: false, music: false }
    }
}

/// One word as [`SynthVoice`] lays it out (in samples).
struct WordPlan {
    text: String,
    start: usize,
    fricative: usize,
    /// Each syllable's length and vowel (F1, F2, F3 in Hz).
    syllables: Vec<(usize, [f64; 3])>,
}

impl WordPlan {
    fn len(&self) -> usize {
        self.fricative + self.syllables.iter().map(|s| s.0).sum::<usize>()
    }
}

/// The formants (Hz) of a vowel letter.
fn formants(v: char) -> [f64; 3] {
    match v {
        'a' => [730.0, 1090.0, 2440.0],
        'e' => [530.0, 1840.0, 2480.0],
        'i' | 'y' => [270.0, 2290.0, 3010.0],
        'o' => [570.0, 840.0, 2410.0],
        _ => [300.0, 870.0, 2240.0],
    }
}

/// The first letter of each vowel group of `word` (its syllables), at least one, at most four.
fn vowel_groups(word: &str) -> Vec<char> {
    let mut out = vec![];
    let mut in_group = false;
    for c in word.chars().map(|c| c.to_ascii_lowercase()) {
        let v = "aeiouy".contains(c);
        if v && !in_group {
            out.push(c);
        }
        in_group = v;
    }
    if out.is_empty() {
        out.push('u');
    }
    out.truncate(4);
    out
}

fn starts_fricative(word: &str) -> bool {
    let w = word.to_ascii_lowercase();
    w.starts_with(['s', 'f', 'h', 'z', 'c', 'x']) || w.starts_with("th")
}

/// A two-pole resonator (Klatt): unity gain at 0 Hz, a peak at its formant.
#[derive(Default)]
struct Resonator {
    a: f64,
    b: f64,
    c: f64,
    y1: f64,
    y2: f64,
}

impl Resonator {
    fn tune(&mut self, f: f64, bw: f64, rate: f64) {
        self.c = -(-std::f64::consts::TAU * bw / rate).exp();
        self.b = 2.0 * (-std::f64::consts::PI * bw / rate).exp() * (std::f64::consts::TAU * f / rate).cos();
        self.a = 1.0 - self.b - self.c;
    }
    fn step(&mut self, x: f64) -> f64 {
        let y = self.a * x + self.b * self.y1 + self.c * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The glottal pulse (Rosenberg) at phase `p` (0–1): open 40 %, closing 16 %, closed after.
fn glottal(p: f64) -> f64 {
    if p < 0.4 {
        0.5 * (1.0 - (std::f64::consts::PI * p / 0.4).cos())
    } else if p < 0.56 {
        (std::f64::consts::PI * (p - 0.4) / 0.32).cos()
    } else {
        0.0
    }
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// A raised-cosine ramp from 0 (at `i = 0`) to 1 (at `i >= n`).
fn ramp(i: usize, n: usize) -> f64 {
    if i >= n { 1.0 } else { 0.5 - 0.5 * (std::f64::consts::PI * i as f64 / n.max(1) as f64).cos() }
}

impl SynthVoice {
    /// The words of `text` (the `/` pause markers left out).
    pub fn words(&self) -> Vec<&str> {
        self.text.split_whitespace().filter(|t| *t != "/").collect()
    }

    /// The take's file name: `<speaker> - <words>.wav`.
    pub fn file_name(&self) -> String {
        format!("{} - {}.wav", self.speaker, self.words().join(" "))
    }

    fn samples_of(s: f64) -> usize {
        (s * VOICE_RATE as f64).round().max(0.0) as usize
    }

    /// Every word's place and shape, the pauses (samples) and the length (samples).
    fn layout(&self) -> (Vec<WordPlan>, Vec<(usize, usize)>, usize) {
        let mut rng = Rng(self.seed ^ 0x5EED_0730_5EED_0730);
        let tokens: Vec<&str> = self.text.split_whitespace().collect();
        // The word shapes are drawn first, so given pauses don't move them.
        let mut shapes: Vec<(String, usize, Vec<(usize, [f64; 3])>)> = vec![];
        for t in tokens.iter().filter(|t| **t != "/") {
            let fric = if starts_fricative(t) { Self::samples_of(0.06) } else { 0 };
            let syl = vowel_groups(t).into_iter().map(|v| (Self::samples_of(0.14 + 0.06 * f64::from(rng.unit())), formants(v))).collect();
            shapes.push((t.to_string(), fric, syl));
        }
        let markers = tokens.iter().filter(|t| **t == "/").count();
        let seeded: Vec<f64> =
            (0..markers).map(|_| ((VOICE_PAUSE.0 + (VOICE_PAUSE.1 - VOICE_PAUSE.0) * f64::from(rng.unit())) * 100.0).round() / 100.0).collect();
        let pauses_s = self.pauses.clone().unwrap_or(seeded);
        let mut words: Vec<WordPlan> = vec![];
        let mut pauses = vec![];
        let mut pos = Self::samples_of(VOICE_LEAD);
        let (mut shape, mut marker, mut pending) = (shapes.into_iter(), 0usize, false);
        for t in &tokens {
            if *t == "/" {
                pending = true;
                continue;
            }
            let Some((text, fricative, syllables)) = shape.next() else { break };
            if !words.is_empty() {
                if pending {
                    let p = Self::samples_of(pauses_s.get(marker).copied().unwrap_or(VOICE_PAUSE.0));
                    pauses.push((pos, pos + p));
                    pos += p;
                    marker += 1;
                } else {
                    pos += Self::samples_of(VOICE_WORD_GAP);
                }
            }
            pending = false;
            let w = WordPlan { text, start: pos, fricative, syllables };
            pos += w.len();
            words.push(w);
        }
        (words, pauses, pos + Self::samples_of(VOICE_TAIL))
    }

    /// What the take says and when.
    pub fn script(&self) -> Script {
        let (words, pauses, len) = self.layout();
        let s = |n: usize| n as f64 / VOICE_RATE as f64;
        Script {
            words: words.iter().map(|w| ScriptWord { text: w.text.clone(), start: s(w.start), end: s(w.start + w.len()) }).collect(),
            pauses: pauses.iter().map(|(a, b)| (s(*a), s(*b))).collect(),
            seconds: s(len),
        }
    }

    /// The take's samples (mono, [`VOICE_RATE`]); exactly 0 between words unless a mix is on.
    pub fn samples(&self) -> Vec<f32> {
        let (words, _, len) = self.layout();
        let rate = VOICE_RATE as f64;
        let mut out = vec![0.0f64; len];
        let mut noise = Rng(self.seed ^ 0xF41C_A71E);
        for w in &words {
            let n = w.len();
            let mut buf = vec![0.0f64; n];
            // Fricative: first-differenced noise at its level.
            let mut prev = 0.0;
            for v in buf.iter_mut().take(w.fricative) {
                let x = f64::from(noise.unit()) * 2.0 - 1.0;
                *v = x - prev;
                prev = x;
            }
            let fr = rms(buf.get(..w.fricative).unwrap_or(&[]));
            if fr > 0.0 {
                buf.iter_mut().take(w.fricative).for_each(|v| *v *= FRICATIVE_LEVEL / fr);
            }
            // Voiced: glottal pulses (differentiated: lip radiation) through three resonators,
            // one vowel per syllable.
            let mut res: [Resonator; 3] = Default::default();
            let (mut phase, mut g_prev, mut at) = (0.0f64, 0.0f64, w.fricative);
            for (len, f) in &w.syllables {
                for (r, (fq, bw)) in res.iter_mut().zip(f.iter().zip([60.0, 90.0, 120.0])) {
                    r.tune(*fq, bw, rate);
                }
                for i in at..at + len {
                    let t = (i - w.fricative) as f64 / rate;
                    let decl = 1.0 - 0.1 * (i as f64 / n.max(1) as f64);
                    let f0 = self.pitch * decl * (1.0 + 0.04 * (std::f64::consts::TAU * 4.0 * t).sin());
                    phase = (phase + f0 / rate).fract();
                    let g = glottal(phase);
                    let mut y = g - g_prev;
                    g_prev = g;
                    for r in res.iter_mut() {
                        y = r.step(y);
                    }
                    if let Some(v) = buf.get_mut(i) {
                        *v = y;
                    }
                }
                at += len;
            }
            let vr = rms(buf.get(w.fricative..).unwrap_or(&[]));
            let mut at = w.fricative;
            for (len, _) in &w.syllables {
                for i in 0..*len {
                    // Each syllable swells from 75 % to full and back.
                    let swell = 0.75 + 0.25 * (std::f64::consts::PI * i as f64 / (*len).max(1) as f64).sin();
                    if let Some(v) = buf.get_mut(at + i) {
                        *v = if vr > 0.0 { *v * VOICE_LEVEL / vr * swell } else { 0.0 };
                    }
                }
                at += len;
            }
            // The word's envelope: 8 ms in, 15 ms out (exact silence around it).
            let (attack, release) = (Self::samples_of(0.008), Self::samples_of(0.015));
            for (i, v) in buf.iter_mut().enumerate() {
                *v *= ramp(i, attack) * ramp(n - i, release);
            }
            for (o, v) in out.iter_mut().skip(w.start).zip(&buf) {
                *o += v;
            }
        }
        if self.hum {
            for (i, o) in out.iter_mut().enumerate() {
                *o += HUM_PEAK * (std::f64::consts::TAU * HUM_HZ * i as f64 / rate).sin();
            }
        }
        if self.room {
            // White noise through a one-pole low-pass, scaled to −50 dBFS.
            let mut rng = Rng(self.seed ^ 0x0700_3700);
            let mut lp = 0.0;
            let tone: Vec<f64> = (0..len)
                .map(|_| {
                    lp += 0.2 * ((f64::from(rng.unit()) * 2.0 - 1.0) - lp);
                    lp
                })
                .collect();
            let k = ROOM_RMS / rms(&tone).max(1e-12);
            out.iter_mut().zip(&tone).for_each(|(o, t)| *o += t * k);
        }
        if self.music {
            // A minor, F major, C major, G major: a 2 s chord each, 0.3 s fades.
            const CHORDS: [[f64; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
            let chord = Self::samples_of(2.0).max(1);
            let fade = Self::samples_of(0.3);
            for (i, o) in out.iter_mut().enumerate() {
                let (k, j) = (i / chord, i % chord);
                let env = ramp(j, fade) * ramp(chord - j, fade);
                let c = CHORDS[k % CHORDS.len()];
                let t = i as f64 / rate;
                *o += env * MUSIC_PEAK / 3.0 * c.iter().map(|f| (std::f64::consts::TAU * f * t).sin()).sum::<f64>();
            }
        }
        out.into_iter().map(|v| v.clamp(-1.0, 1.0) as f32).collect()
    }

    pub fn to_params(&self) -> Value {
        json!({
            "speaker": self.speaker, "text": self.text, "seed": self.seed, "pitch": self.pitch,
            "pauses": self.pauses, "hum": self.hum, "room": self.room, "music": self.music,
        })
    }

    pub fn from_params(p: &Value) -> Result<SynthVoice, String> {
        let speaker = p.get("speaker").and_then(Value::as_str).unwrap_or("A").trim().to_string();
        if speaker.is_empty() || !speaker.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ') {
            return Err("synth_voice: speaker: letters, digits and spaces".into());
        }
        let text = p.get("text").and_then(Value::as_str).ok_or("synth_voice: text: the words, `/` for a pause")?;
        let tokens: Vec<&str> = text.split_whitespace().collect();
        if tokens.iter().any(|t| *t != "/" && !t.chars().all(|c| c.is_ascii_alphanumeric() || c == '\'')) {
            return Err("synth_voice: text: words of letters, digits and `'`, and `/` for a pause".into());
        }
        if tokens.first().is_none_or(|t| *t == "/") || tokens.last().is_none_or(|t| *t == "/") || tokens.windows(2).any(|w| w[0] == "/" && w[1] == "/") {
            return Err("synth_voice: text: a `/` pause goes between two words".into());
        }
        let default_pitch = match speaker.as_str() {
            "A" => 110.0,
            "B" => 210.0,
            _ => 160.0,
        };
        let pitch = match p.get("pitch") {
            None | Some(Value::Null) => default_pitch,
            Some(v) => v.as_f64().filter(|x| (60.0..=400.0).contains(x)).ok_or("synth_voice: pitch: 60–400 Hz")?,
        };
        let markers = tokens.iter().filter(|t| **t == "/").count();
        let pauses = match p.get("pauses") {
            None | Some(Value::Null) => None,
            Some(Value::Array(a)) => {
                let v: Vec<f64> =
                    a.iter().map(|x| x.as_f64().filter(|s| (0.2..=2.0).contains(s))).collect::<Option<_>>().ok_or("synth_voice: pauses: seconds, 0.2–2")?;
                if v.len() != markers {
                    return Err(format!("synth_voice: {} pauses for {markers} `/`", v.len()));
                }
                Some(v)
            }
            Some(_) => return Err("synth_voice: pauses: a list of seconds".into()),
        };
        let flag = |k: &str| -> Result<bool, String> {
            match p.get(k) {
                None | Some(Value::Null) => Ok(false),
                Some(Value::Bool(b)) => Ok(*b),
                Some(_) => Err(format!("synth_voice: {k}: true or false")),
            }
        };
        let v = SynthVoice {
            speaker,
            text: tokens.join(" "),
            seed: p.get("seed").and_then(Value::as_u64).unwrap_or(1),
            pitch,
            pauses,
            hum: flag("hum")?,
            room: flag("room")?,
            music: flag("music")?,
        };
        if v.script().seconds > 60.0 {
            return Err("synth_voice: a take is at most 60 s".into());
        }
        Ok(v)
    }
}

/// The script of `synth_voice` media with `params`, without writing the take (the
/// scripted recogniser's truth, worked out when the workflow loads).
pub fn synth_voice_script(params: &Value) -> Result<Script, String> {
    SynthVoice::from_params(params).map(|v| v.script())
}

/// The `music_bed` hook step's audio (a step, not media: new media would mark
/// every checkpoint of the workflow STALE): `seconds` (0.5-60, default 10) of a dense bed with
/// no speech in it: four chords (A minor, F, C, G; 1 s each, 50 ms fades) whose notes carry
/// their first four harmonics, peaking at −12 dBFS, over seeded low-passed noise at −30 dBFS.
/// The "music between two lines" of W3's no-words-over-music check (mono, 48 kHz).
#[derive(Clone, Debug, PartialEq)]
pub struct MusicBed {
    pub seconds: f64,
    pub seed: u64,
}

impl MusicBed {
    pub fn to_params(&self) -> Value {
        json!({"seconds": self.seconds, "seed": self.seed})
    }

    pub fn from_params(p: &Value) -> Result<MusicBed, String> {
        let seconds = match p.get("seconds") {
            None | Some(Value::Null) => 10.0,
            Some(v) => v.as_f64().filter(|s| (0.5..=60.0).contains(s)).ok_or("music_bed: seconds: 0.5 to 60")?,
        };
        Ok(MusicBed { seconds, seed: p.get("seed").and_then(Value::as_u64).unwrap_or(1) })
    }

    /// The samples (mono, [`VOICE_RATE`]).
    pub fn samples(&self) -> Vec<f32> {
        const CHORDS: [[f64; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
        let rate = f64::from(VOICE_RATE);
        let n = (self.seconds * rate).round() as usize;
        let chord = VOICE_RATE as usize;
        let fade = (0.05 * rate) as usize;
        let mut rng = Rng(self.seed ^ 0x1810_b0ed);
        let mut lp = 0.0f64;
        let noise: Vec<f64> = (0..n)
            .map(|_| {
                lp += 0.3 * ((f64::from(rng.unit()) * 2.0 - 1.0) - lp);
                lp
            })
            .collect();
        let k = 0.031_622_776 / rms(&noise).max(1e-12);
        // Each note with harmonics 1..4 at 1/h: the chord's peak is at most 3 × 2.08.
        let norm = MUSIC_PEAK / (3.0 * (1.0 + 0.5 + 1.0 / 3.0 + 0.25));
        (0..n)
            .map(|i| {
                let (c, j) = (CHORDS[(i / chord) % CHORDS.len()], i % chord);
                let env = ramp(j, fade) * ramp(chord - j, fade);
                let t = i as f64 / rate;
                let tone: f64 = c.iter().map(|f| (1..=4).map(|h| (std::f64::consts::TAU * f * f64::from(h) * t).sin() / f64::from(h)).sum::<f64>()).sum();
                (env * norm * tone + noise.get(i).copied().unwrap_or(0.0) * k).clamp(-1.0, 1.0) as f32
            })
            .collect()
    }
}

/// Parameters of `mouth_strip`: a 3-frame PNG sequence (closed / half / open, frame
/// 0 closed) of a mouth drawn on a `colour` patch: the frame strip `lipflap.rig` drives.
#[derive(Clone, Debug, PartialEq)]
pub struct MouthStrip {
    pub colour: [u8; 3],
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

/// The mouth shapes of a [`MouthStrip`].
pub const MOUTH_FRAMES: u32 = 3;

impl Default for MouthStrip {
    fn default() -> Self {
        MouthStrip { colour: [224, 172, 140], width: 128, height: 64, fps: 30.0 }
    }
}

impl MouthStrip {
    /// Frame `f` (0 closed, 1 half open, 2 open).
    pub fn draw(&self, f: u32) -> Option<Pixmap> {
        let mut pm = Pixmap::new(self.width, self.height)?;
        let [r, g, b] = self.colour;
        pm.fill(Color::from_rgba8(r, g, b, 255));
        let (w, h) = (self.width as f32, self.height as f32);
        let (cx, cy, rx) = (w / 2.0, h / 2.0, 0.3 * w);
        const LIP: [u8; 3] = [120, 30, 40];
        const INSIDE: [u8; 3] = [40, 8, 12];
        if f == 0 {
            stroke(&mut pm, &line(cx - rx, cy, cx + rx, cy), LIP, (0.08 * h).max(2.0));
        } else {
            let ry = if f == 1 { 0.15 * h } else { 0.35 * h };
            fill(&mut pm, &oval(cx, cy, rx, ry), LIP, None);
            fill(&mut pm, &oval(cx, cy, rx * 0.85, ry * 0.7), INSIDE, None);
        }
        Some(pm)
    }

    pub fn to_params(&self) -> Value {
        json!({"colour": self.colour, "width": self.width, "height": self.height, "fps": self.fps})
    }

    pub fn from_params(p: &Value) -> Result<MouthStrip, String> {
        let d = MouthStrip::default();
        let colour = match p.get("colour") {
            None | Some(Value::Null) => d.colour,
            Some(v) => {
                let c: Vec<u8> =
                    v.as_array().into_iter().flatten().map(|x| x.as_u64().and_then(|x| u8::try_from(x).ok())).collect::<Option<_>>().unwrap_or_default();
                <[u8; 3]>::try_from(c).map_err(|_| "mouth_strip: colour: [r, g, b], 0–255".to_string())?
            }
        };
        let m = MouthStrip { colour, width: u_param(p, "width", d.width)?, height: u_param(p, "height", d.height)?, fps: f_param(p, "fps", d.fps)? };
        if m.width < 16 || m.height < 8 || m.width > 1024 || m.height > 1024 {
            return Err("mouth_strip: 16×8 to 1024×1024".into());
        }
        Ok(m)
    }
}

// ---------------------------------------------------------------- beat_bed

/// `beat_bed` (the walks' music with clear beats): `bpm` (40-240, default 120),
/// `bars` (1-256, default 32) of 4/4 in A minor / F / C / G (a bar each): a kick on every beat, a
/// snare on 2 and 4, closed hats on the eighths, a crash at each 8-bar section start. Stereo, 48 kHz.
#[derive(Clone, Debug, PartialEq)]
pub struct BeatBed {
    pub bpm: f64,
    pub bars: u32,
    pub seed: u64,
}

/// Bars per section of a [`BeatBed`] (a crash on each start).
pub const BEAT_SECTION_BARS: u32 = 8;

impl BeatBed {
    pub fn to_params(&self) -> Value {
        json!({"bpm": self.bpm, "bars": self.bars, "seed": self.seed})
    }

    pub fn from_params(p: &Value) -> Result<BeatBed, String> {
        let bpm = match p.get("bpm") {
            None | Some(Value::Null) => 120.0,
            Some(v) => v.as_f64().filter(|b| (40.0..=240.0).contains(b)).ok_or("beat_bed: bpm: 40 to 240")?,
        };
        let bars = match p.get("bars") {
            None | Some(Value::Null) => 32,
            Some(v) => v.as_u64().filter(|b| (1..=256).contains(b)).ok_or("beat_bed: bars: 1 to 256")? as u32,
        };
        Ok(BeatBed { bpm, bars, seed: p.get("seed").and_then(Value::as_u64).unwrap_or(1) })
    }

    /// The sample where beat `k` (0-based, counted from the start) lies.
    pub fn beat_sample(&self, k: u32) -> usize {
        (f64::from(k) * 60.0 * f64::from(VOICE_RATE) / self.bpm).round() as usize
    }

    /// Beat `k`'s time in seconds: its sample over the rate, so it is exact to the sample.
    pub fn beat_time(&self, k: u32) -> f64 {
        self.beat_sample(k) as f64 / f64::from(VOICE_RATE)
    }

    pub fn beats(&self) -> u32 {
        self.bars * 4
    }

    /// The truth a walk checks cuts and hits against, in seconds.
    pub fn truth(&self) -> Value {
        let beats: Vec<f64> = (0..self.beats()).map(|k| self.beat_time(k)).collect();
        let downbeats: Vec<f64> = (0..self.bars).map(|b| self.beat_time(b * 4)).collect();
        let sections: Vec<f64> = (0..self.bars).step_by(BEAT_SECTION_BARS as usize).map(|b| self.beat_time(b * 4)).collect();
        json!({"beats": beats, "downbeats": downbeats, "sections": sections})
    }

    pub fn seconds(&self) -> f64 {
        self.beat_time(self.beats())
    }

    /// The audio (stereo, [`VOICE_RATE`]).
    pub fn audio(&self) -> Audio {
        const CHORDS: [[f64; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
        let rate = f64::from(VOICE_RATE);
        let n = self.beat_sample(self.beats());
        let (mut left, mut right) = (vec![0.0f64; n], vec![0.0f64; n]);
        let mut rng = Rng(self.seed ^ 0x8991_beef);
        // Chords: one per bar, 30 ms fades, peak about -20 dBFS.
        let fade = (0.03 * rate) as usize;
        for bar in 0..self.bars {
            let (a, b) = (self.beat_sample(bar * 4), self.beat_sample(bar * 4 + 4).min(n));
            let c = CHORDS[(bar % 4) as usize];
            for i in a..b {
                let (j, t) = (i - a, i as f64 / rate);
                let env = ramp(j, fade) * ramp(b - i, fade);
                let tone: f64 = c.iter().map(|f| (1..=3).map(|h| (std::f64::consts::TAU * f * f64::from(h) * t).sin() / f64::from(h)).sum::<f64>()).sum();
                let v = env * 0.1 * tone / 5.5;
                left[i] += v;
                right[i] += v;
            }
        }
        // Puts `shape(t)` at sample `at` into both channels with gains `(l, r)`.
        let mut hit = |at: usize, len: usize, gains: (f64, f64), shape: &mut dyn FnMut(f64) -> f64| {
            for j in 0..len {
                let (Some(l), Some(r)) = (left.get_mut(at + j), right.get_mut(at + j)) else { break };
                let v = shape(j as f64 / rate);
                *l += v * gains.0;
                *r += v * gains.1;
            }
        };
        let tau = std::f64::consts::TAU;
        for k in 0..self.beats() {
            let at = self.beat_sample(k);
            hit(at, (0.25 * rate) as usize, (1.0, 1.0), &mut beat_kick);
            // Snare on 2 and 4: noise and a 200 Hz tone.
            if k % 2 == 1 {
                hit(at, (0.2 * rate) as usize, (0.9, 0.9), &mut |t| {
                    (0.18 * (f64::from(rng.unit()) * 2.0 - 1.0) + 0.1 * (tau * 200.0 * t).sin()) * (-t / 0.06).exp()
                });
            }
            // Crash on each section start.
            if k % (4 * BEAT_SECTION_BARS) == 0 {
                let mut prev = 0.0;
                hit(at, (1.2 * rate) as usize, (1.0, 0.7), &mut |t| {
                    let x = f64::from(rng.unit()) * 2.0 - 1.0;
                    let hp = x - prev;
                    prev = x;
                    0.12 * hp * (-t / 0.4).exp()
                });
            }
        }
        // Closed hats on every eighth (the half-beats and the beats), a little to the right.
        for e in 0..self.beats() * 2 {
            let at = (f64::from(e) * 30.0 * rate / self.bpm).round() as usize;
            let mut prev = 0.0;
            hit(at, (0.04 * rate) as usize, (0.7, 1.0), &mut |t| {
                let x = f64::from(rng.unit()) * 2.0 - 1.0;
                let hp = x - prev;
                prev = x;
                0.06 * hp * (-t / 0.012).exp()
            });
        }
        // The levels add up to under 1 even when every peak lines up (kick
        // 0.5, snare 0.25, hat 0.12, chord 0.1; the crash never meets a snare), so the clamp is
        // only a guard: the old mix (kick 0.8) clipped on loud beats.
        let samples: Vec<f32> = left.iter().zip(&right).flat_map(|(l, r)| [l.clamp(-1.0, 1.0) as f32, r.clamp(-1.0, 1.0) as f32]).collect();
        Audio { rate: VOICE_RATE, channels: 2, samples }
    }
}

/// `beat_bed`'s kick `t` s after its beat: a sine sweeping 150 -> 50 Hz, decaying
/// over about 80 ms (its own function so the tests can look for it at the truth's beats).
pub fn beat_kick(t: f64) -> f64 {
    let phase = std::f64::consts::TAU * (50.0 * t + 100.0 * 0.03 * (1.0 - (-t / 0.03).exp()));
    0.5 * phase.sin() * (-t / 0.08).exp()
}

// ---------------------------------------------------------------- character_parts

/// The two characters of `character_parts` (`Speaker A`, `Speaker B`): colours
/// as `(background, skin, shirt, hair)`.
pub const PARTS_LOOKS: [(&str, [u8; 3], [u8; 3], [u8; 3], [u8; 3]); 2] =
    [("Speaker A", [92, 140, 176], [236, 190, 160], [200, 70, 60], [70, 40, 30]), ("Speaker B", [200, 170, 110], [150, 100, 70], [50, 120, 90], [20, 20, 30])];

/// The mouth shapes of the strip, frame by frame.
pub const MOUTH_SHAPES: [&str; 6] = ["closed", "half", "open", "wide", "round", "fv"];

/// The lip and mouth-inside colours of the strip.
pub const MOUTH_LIP: [u8; 3] = [150, 40, 50];
pub const MOUTH_INSIDE: [u8; 3] = [40, 8, 12];
const MOUTH_TEETH: [u8; 3] = [245, 245, 240];

/// `character_parts`: layered RGBA art at `width`×`height` (default 1920×1080) for
/// two characters, each in a `<name> Parts` folder: `background`, `body`, `head`, `eyes-open`,
/// `eyes-closed`, `brows` and a `mouth\mouth_0000…0005.png` strip (closed, half, open, wide,
/// round, F/V) placed on the head. Every part is the whole frame, transparent where nothing is
/// drawn, so the layers stack at the origin.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterParts {
    pub width: u32,
    pub height: u32,
}

impl CharacterParts {
    pub fn to_params(&self) -> Value {
        json!({"width": self.width, "height": self.height})
    }

    pub fn from_params(p: &Value) -> Result<CharacterParts, String> {
        let c = CharacterParts { width: u_param(p, "width", 1920)?, height: u_param(p, "height", 1080)? };
        if c.width < 64 || c.height < 64 {
            return Err("character_parts: at least 64×64".into());
        }
        Ok(c)
    }

    /// The part names, in stacking order (the mouth is a strip beside them).
    pub const PARTS: [&'static str; 6] = ["background", "body", "head", "eyes-open", "eyes-closed", "brows"];

    /// Where the mouth sits (the head's lower middle).
    pub fn mouth_centre(&self) -> (f32, f32) {
        (self.width as f32 / 2.0, 0.55 * self.height as f32)
    }

    /// Part `name` of character `who` (0 or 1); `None` for an unknown name or empty size.
    pub fn draw(&self, who: usize, name: &str) -> Option<Pixmap> {
        let (_, bg, skin, shirt, hair) = *PARTS_LOOKS.get(who)?;
        let (w, h) = (self.width as f32, self.height as f32);
        let mut pm = Pixmap::new(self.width, self.height)?;
        let (cx, head_y) = (w / 2.0, 0.42 * h);
        // Speaker B's head is a little narrower.
        let rx = if who == 0 { 0.2 * h } else { 0.17 * h };
        let ry = 0.24 * h;
        const INK: [u8; 3] = [30, 24, 28];
        let eye = |dir: f32| (cx + dir * 0.45 * rx, head_y - 0.12 * ry);
        match name {
            "background" => pm.fill(Color::from_rgba8(bg[0], bg[1], bg[2], 255)),
            "body" => {
                fill(&mut pm, &oval(cx, h * 1.02, 0.3 * h, 0.4 * h), shirt, None);
                fill(&mut pm, &Rect::from_xywh(cx - 0.05 * h, head_y + ry * 0.8, 0.1 * h, 0.12 * h).map(PathBuilder::from_rect), skin, None);
            }
            "head" => {
                fill(&mut pm, &oval(cx, head_y, rx, ry), skin, None);
                // Hair: a cap over the top of the head, above the brows (it
                // came down to the eyes and hid the brows, drawn in the hair colour).
                let cap = mask_of(self.width, self.height, &oval(cx, head_y, rx, ry));
                fill(&mut pm, &oval(cx, head_y - 0.95 * ry, rx * 1.1, ry * 0.5), hair, cap.as_ref());
            }
            "eyes-open" => {
                for dir in [-1.0, 1.0] {
                    let (ex, ey) = eye(dir);
                    fill(&mut pm, &oval(ex, ey, 0.17 * rx, 0.14 * ry), [250, 250, 250], None);
                    fill(&mut pm, &oval(ex, ey, 0.08 * rx, 0.09 * ry), INK, None);
                }
            }
            "eyes-closed" => {
                for dir in [-1.0, 1.0] {
                    let (ex, ey) = eye(dir);
                    stroke(&mut pm, &line(ex - 0.17 * rx, ey, ex + 0.17 * rx, ey), INK, (0.012 * h).max(2.0));
                }
            }
            "brows" => {
                for dir in [-1.0, 1.0] {
                    let (ex, ey) = eye(dir);
                    let y = ey - 0.22 * ry;
                    stroke(&mut pm, &line(ex - 0.2 * rx, y + dir * 0.02 * ry, ex + 0.2 * rx, y - dir * 0.02 * ry), hair, (0.016 * h).max(2.0));
                }
            }
            _ => return None,
        }
        Some(pm)
    }

    /// Mouth frame `f` (see [`MOUTH_SHAPES`]), the whole frame, drawn on the head.
    pub fn mouth(&self, f: usize) -> Option<Pixmap> {
        let mut pm = Pixmap::new(self.width, self.height)?;
        let h = self.height as f32;
        let (cx, cy) = self.mouth_centre();
        let rx = 0.07 * h;
        let lw = (0.012 * h).max(2.0);
        match f {
            0 => stroke(&mut pm, &line(cx - rx, cy, cx + rx, cy), MOUTH_LIP, lw),
            1 => {
                fill(&mut pm, &oval(cx, cy, rx, 0.025 * h), MOUTH_LIP, None);
                fill(&mut pm, &oval(cx, cy, rx * 0.85, 0.015 * h), MOUTH_INSIDE, None);
            }
            2 => {
                fill(&mut pm, &oval(cx, cy, rx, 0.06 * h), MOUTH_LIP, None);
                fill(&mut pm, &oval(cx, cy, rx * 0.85, 0.05 * h), MOUTH_INSIDE, None);
            }
            3 => {
                fill(&mut pm, &oval(cx, cy, rx * 1.4, 0.035 * h), MOUTH_LIP, None);
                fill(&mut pm, &oval(cx, cy, rx * 1.25, 0.025 * h), MOUTH_INSIDE, None);
                fill(&mut pm, &Rect::from_xywh(cx - rx, cy - 0.025 * h, rx * 2.0, 0.012 * h).map(PathBuilder::from_rect), MOUTH_TEETH, None);
            }
            4 => {
                fill(&mut pm, &oval(cx, cy, 0.04 * h, 0.05 * h), MOUTH_LIP, None);
                fill(&mut pm, &oval(cx, cy, 0.028 * h, 0.038 * h), MOUTH_INSIDE, None);
            }
            5 => {
                stroke(&mut pm, &line(cx - rx, cy + 0.008 * h, cx + rx, cy + 0.008 * h), MOUTH_LIP, lw * 1.6);
                fill(&mut pm, &Rect::from_xywh(cx - rx * 0.7, cy - 0.022 * h, rx * 1.4, 0.016 * h).map(PathBuilder::from_rect), MOUTH_TEETH, None);
            }
            _ => return None,
        }
        Some(pm)
    }
}

/// An RGBA PNG (straight alpha) of `pm`.
fn save_png_rgba(pm: &Pixmap, path: &Path) -> Result<(), String> {
    let mut img = image::RgbaImage::new(pm.width(), pm.height());
    for (o, px) in img.pixels_mut().zip(pm.pixels()) {
        let c = px.demultiply();
        *o = image::Rgba([c.red(), c.green(), c.blue(), c.alpha()]);
    }
    img.save_with_format(path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- generation and the cache

// ---------------------------------------------------------------- live_pan

/// A live-action-like clip for Flow Retime's classic flow (`live_pan`): a
/// photographic-looking colour texture (value noise, features 4-128 px) the camera pans across
/// ([`LivePan::pan`] px a frame, sub-pixel), and a textured disc of its own crossing it the other
/// way ([`LivePan::object`]): motion everywhere, an occluding edge, uncovered background behind
/// it. Opaque 8-bit RGB PNGs, no barcode (a retime warps it). Seeded and analytic: every frame is
/// sampled from the same continuous scene, so a dropped frame is exactly the one between.
#[derive(Clone, Debug, PartialEq)]
pub struct LivePan {
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub fps: f64,
    pub seed: u64,
}

impl Default for LivePan {
    fn default() -> Self {
        LivePan { width: 320, height: 180, seconds: 1.0, fps: 24.0, seed: 1 }
    }
}

impl LivePan {
    pub fn frames(&self) -> u32 {
        (self.seconds * self.fps).round().max(2.0) as u32
    }

    /// The camera's motion a frame (px of the frame's width / height): the scene moves left and
    /// slightly up.
    pub fn pan(&self) -> [f64; 2] {
        [f64::from(self.width) * 0.0125, f64::from(self.height) * 0.003]
    }

    /// The disc's centre at frame `f` and its radius (px): it crosses left to right, a little
    /// over half the width in the clip.
    pub fn object(&self, f: u32) -> ([f64; 2], f64) {
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        let n = f64::from(self.frames().max(2) - 1);
        let k = f64::from(f) / n;
        ([w * (0.2 + 0.55 * k), h * (0.55 - 0.08 * k)], h * 0.2)
    }

    fn noise(&self, x: f64, y: f64, channel: u64) -> f64 {
        let hash = |i: i64, j: i64, o: u64| -> f64 {
            let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
            v ^= v >> 29;
            v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            v ^= v >> 32;
            (v % 10_000) as f64 / 10_000.0
        };
        let (mut v, mut amp, mut norm) = (0.0, 0.5, 0.0);
        for (k, period) in [128.0, 64.0, 32.0, 16.0, 8.0, 4.0].into_iter().enumerate() {
            let o = self.seed.wrapping_mul(31).wrapping_add(channel * 7 + k as u64);
            let (fx, fy) = (x / period, y / period);
            let (i, j) = (fx.floor(), fy.floor());
            let s = |t: f64| t * t * (3.0 - 2.0 * t);
            let (sx, sy) = (s(fx - i), s(fy - j));
            let (i, j) = (i as i64, j as i64);
            let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
            let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
            v += amp * (a + (b - a) * sy);
            norm += amp;
            amp *= 0.65;
        }
        v / norm
    }

    /// The scene's colour (0..1) at scene point `(x, y)`: a warm wall-like background, or the
    /// disc's cooler texture (`disc`: its own coordinates).
    fn colour(&self, x: f64, y: f64, disc: bool) -> [f64; 3] {
        let base = if disc { [0.25, 0.45, 0.6] } else { [0.62, 0.52, 0.4] };
        let o = if disc { 3 } else { 0 };
        let l = self.noise(x, y, o);
        [0, 1, 2].map(|c| (base[c] + 0.55 * (l - 0.5) + 0.12 * (self.noise(x, y, o + 1 + c as u64) - 0.5)).clamp(0.0, 1.0))
    }

    /// Frame `f`, 3 × 3 supersampled (the disc's edge antialiased).
    pub fn draw(&self, f: u32) -> Option<image::RgbImage> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let [px, py] = self.pan();
        let (cam_x, cam_y) = (px * f64::from(f), py * f64::from(f));
        let ([ox, oy], r) = self.object(f);
        let mut img = image::RgbImage::new(self.width, self.height);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let mut acc = [0.0f64; 3];
            for sj in 0..3 {
                for si in 0..3 {
                    let (sx, sy) = (f64::from(x) + (f64::from(si) + 0.5) / 3.0, f64::from(y) + (f64::from(sj) + 0.5) / 3.0);
                    let inside = (sx - ox).hypot(sy - oy) < r;
                    let c = if inside { self.colour(sx - ox + 1000.0, sy - oy + 1000.0, true) } else { self.colour(sx + cam_x, sy + cam_y, false) };
                    for (a, v) in acc.iter_mut().zip(c) {
                        *a += v / 9.0;
                    }
                }
            }
            *p = image::Rgb(acc.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8));
        }
        Some(img)
    }

    pub fn to_params(&self) -> Value {
        json!({"width": self.width, "height": self.height, "seconds": self.seconds, "fps": self.fps, "seed": self.seed})
    }

    pub fn from_params(p: &Value) -> Result<LivePan, String> {
        let d = LivePan::default();
        let l = LivePan {
            width: u_param(p, "width", d.width)?,
            height: u_param(p, "height", d.height)?,
            seconds: f_param(p, "seconds", d.seconds)?,
            fps: f_param(p, "fps", d.fps)?,
            seed: p.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
        };
        if l.width < 32 || l.height < 32 || l.frames() > 2400 {
            return Err("live_pan: at least 32×32, at most 2400 frames".into());
        }
        Ok(l)
    }
}

// ---------------------------------------------------------------- shadow_text

/// A title over a blue background for Generative Fill's Cover shadows and Tighten mask
/// (`shadow_text`): white block letters with a soft dark-violet drop shadow (offset 3 px, gone 12 px
/// out: the user's "purple" residue), over a vertical blue gradient with fresh grain on every frame
/// (so no frame is a repeat). `plate: true` draws the background alone (the clean plate the fill is
/// scored against). Opaque 8-bit RGB PNGs; every size scales from 320 × 180.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowText {
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub fps: f64,
    pub plate: bool,
}

impl Default for ShadowText {
    fn default() -> Self {
        ShadowText { width: 320, height: 180, seconds: 0.5, fps: 24.0, plate: false }
    }
}

/// The letters' strokes at 320 × 180 (x0, y0, x1, y1): "TILT" in a 40 px line.
const SHADOW_TEXT_STROKES: [[f64; 4]; 7] = [
    [100.0, 70.0, 140.0, 78.0],
    [116.0, 70.0, 124.0, 110.0],
    [150.0, 70.0, 158.0, 110.0],
    [168.0, 70.0, 176.0, 110.0],
    [168.0, 102.0, 200.0, 110.0],
    [210.0, 70.0, 250.0, 78.0],
    [226.0, 70.0, 234.0, 110.0],
];

impl ShadowText {
    pub fn frames(&self) -> u32 {
        (self.seconds * self.fps).round().max(2.0) as u32
    }

    /// The letters' box at this size (x0, y0, x1, y1).
    pub fn text_box(&self) -> [f64; 4] {
        let (sx, sy) = (f64::from(self.width) / 320.0, f64::from(self.height) / 180.0);
        [100.0 * sx, 70.0 * sy, 250.0 * sx, 110.0 * sy]
    }

    /// Frame `f`, 3 × 3 supersampled.
    pub fn draw(&self, f: u32) -> Option<image::RgbImage> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let (sx, sy) = (f64::from(self.width) / 320.0, f64::from(self.height) / 180.0);
        let strokes: Vec<[f64; 4]> = SHADOW_TEXT_STROKES.iter().map(|r| [r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy]).collect();
        let (off, reach) = (3.0 * sy, 12.0 * sy);
        let mut img = image::RgbImage::new(self.width, self.height);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let mut acc = [0.0f64; 3];
            for sj in 0..3 {
                for si in 0..3 {
                    let (px, py) = (f64::from(x) + (f64::from(si) + 0.5) / 3.0, f64::from(y) + (f64::from(sj) + 0.5) / 3.0);
                    let k = py / f64::from(self.height);
                    let bg = [0.10 + 0.06 * k, 0.22 + 0.08 * k, 0.60 + 0.10 * k];
                    let inside = |r: &[f64; 4]| px >= r[0] && px < r[2] && py >= r[1] && py < r[3];
                    let c = if !self.plate && strokes.iter().any(inside) {
                        [0.96, 0.95, 0.92]
                    } else if self.plate {
                        bg
                    } else {
                        // The distance to the shadow's letters (the strokes moved by `off`).
                        let d = strokes
                            .iter()
                            .map(|r| {
                                let (ex, ey) = ((r[0] + off - px).max(px - (r[2] + off)).max(0.0), (r[1] + off - py).max(py - (r[3] + off)).max(0.0));
                                ex.hypot(ey)
                            })
                            .fold(f64::MAX, f64::min);
                        let s = 0.35 * (1.0 - d / reach).max(0.0).powi(2);
                        let tint = [0.8, 1.0, 0.6];
                        [0, 1, 2].map(|c| bg[c] * (1.0 - s * tint[c]))
                    };
                    for (a, v) in acc.iter_mut().zip(c) {
                        *a += v / 9.0;
                    }
                }
            }
            // Grain: ±1 level, fresh on every frame.
            let grain = |c: u64| {
                let mut v = u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ u64::from(y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                    ^ (u64::from(f) * 3 + c).wrapping_mul(0x1656_67B1_9E37_79F9);
                v ^= v >> 29;
                v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                v ^= v >> 32;
                (v % 1000) as f64 / 1000.0 * 2.0 - 1.0
            };
            *p = image::Rgb([0, 1, 2].map(|c| (acc[c] * 255.0 + grain(c as u64)).round().clamp(0.0, 255.0) as u8));
        }
        Some(img)
    }

    pub fn to_params(&self) -> Value {
        let mut v = json!({"width": self.width, "height": self.height, "seconds": self.seconds, "fps": self.fps});
        if self.plate {
            v["plate"] = json!(true);
        }
        v
    }

    pub fn from_params(p: &Value) -> Result<ShadowText, String> {
        let d = ShadowText::default();
        let t = ShadowText {
            width: u_param(p, "width", d.width)?,
            height: u_param(p, "height", d.height)?,
            seconds: f_param(p, "seconds", d.seconds)?,
            fps: f_param(p, "fps", d.fps)?,
            plate: match p.get("plate") {
                None | Some(Value::Null) => false,
                Some(v) => v.as_bool().ok_or("shadow_text: plate: true or false")?,
            },
        };
        if t.width < 64 || t.height < 36 || t.frames() > 2400 {
            return Err("shadow_text: at least 64×36, at most 2400 frames".into());
        }
        Ok(t)
    }
}

/// Generated media: its folder and `media.json` (what workflow steps read as `$name.field`:
/// `dir`, `first` (the first file), `frames`, `fps`, `width`, `height`, `wav` for bars clips,
/// `truth` per frame for animation).
#[derive(Clone, Debug)]
pub struct Media {
    pub dir: PathBuf,
    pub info: Value,
}

/// The generators.
pub const GENERATORS: &[&str] =
    &["animation_twos", "bars_clip", "export_plate", "synth_voice", "mouth_strip", "beat_bed", "character_parts", "live_pan", "shadow_text"]; // live_pan; shadow_text

/// The normalised parameters of `generator` (defaults filled in), or why they're wrong.
pub fn normalise(generator: &str, params: &Value) -> Result<Value, String> {
    match generator {
        "animation_twos" => Ok(AnimationTwos::from_params(params)?.to_params()),
        "bars_clip" => Ok(BarsClip::from_params(params)?.to_params()),
        "export_plate" => Ok(ExportPlate::from_params(params)?.to_params()),
        "synth_voice" => Ok(SynthVoice::from_params(params)?.to_params()),
        "mouth_strip" => Ok(MouthStrip::from_params(params)?.to_params()),
        "beat_bed" => Ok(BeatBed::from_params(params)?.to_params()),
        "character_parts" => Ok(CharacterParts::from_params(params)?.to_params()),
        "live_pan" => Ok(LivePan::from_params(params)?.to_params()),
        "shadow_text" => Ok(ShadowText::from_params(params)?.to_params()),
        other => Err(format!("unknown generator `{other}` (generators: {})", GENERATORS.join(", "))),
    }
}

/// The cache folder name: `<generator>-<16 hex digits>` of the generator, [`GEN_VERSION`],
/// [`DRAWING_LIB_VERSION`] and the normalised parameters.
pub fn cache_name(generator: &str, params: &Value) -> Result<String, String> {
    cache_name_for(generator, params, DRAWING_LIB_VERSION)
}

/// [`cache_name`] for a given drawing-library version.
pub fn cache_name_for(generator: &str, params: &Value, lib_version: &str) -> Result<String, String> {
    let p = normalise(generator, params)?;
    let mut h = Sha256::new();
    h.update(format!("{generator}\n{GEN_VERSION}\ntiny-skia {lib_version}\n{}", crate::workflow::canonical(&p)));
    let d = h.finalize();
    Ok(format!("{generator}-{}", d.iter().take(8).map(|b| format!("{b:02x}")).collect::<String>()))
}

/// Generate `generator` with `params` under `root` (or reuse the cached copy).
pub fn generate(generator: &str, params: &Value, root: &Path) -> Result<Media, String> {
    let name = cache_name(generator, params)?;
    let dir = root.join(&name);
    let info_path = dir.join("media.json");
    if let Ok(text) = std::fs::read_to_string(&info_path)
        && let Ok(mut info) = serde_json::from_str::<Value>(&text)
        && info.get("genVersion").and_then(Value::as_u64) == Some(u64::from(GEN_VERSION))
    {
        info["dir"] = json!(dir.to_string_lossy());
        relocate(&mut info, &dir);
        return Ok(Media { dir, info });
    }
    // Write into a fresh folder and move it into place when complete, so an interrupted run
    // never leaves a half-written cache entry.
    let tmp = root.join(format!(".{name}.tmp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let mut info = write_media(generator, params, &tmp)?;
    let text = serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?;
    std::fs::write(tmp.join("media.json"), text).map_err(|e| format!("media.json: {e}"))?;
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::rename(&tmp, &dir) {
        // Another process made it first: use theirs.
        let _ = std::fs::remove_dir_all(&tmp);
        if !info_path.exists() {
            return Err(format!("{}: {e}", dir.display()));
        }
    }
    info["dir"] = json!(dir.to_string_lossy());
    relocate(&mut info, &dir);
    Ok(Media { dir, info })
}

/// Turn the file names in `info` into paths inside `dir`.
fn relocate(info: &mut Value, dir: &Path) {
    for k in ["first", "wav"] {
        if let Some(n) = info.get(k).and_then(Value::as_str).map(str::to_string) {
            info[k] = json!(dir.join(n).to_string_lossy());
        }
    }
}

fn write_media(generator: &str, params: &Value, dir: &Path) -> Result<Value, String> {
    match generator {
        // The live-action-like pan with a crossing disc.
        "live_pan" => {
            let l = LivePan::from_params(params)?;
            let n = l.frames();
            for f in 0..n {
                let img = l.draw(f).ok_or("live_pan: empty frame size")?;
                let path = dir.join(format!("live_{f:04}.png"));
                img.save_with_format(&path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": l.to_params(),
                "first": "live_0000.png", "frames": n, "fps": l.fps, "width": l.width, "height": l.height, "pan": l.pan(),
            }))
        }
        // Shadowed text over blue, or its clean plate.
        "shadow_text" => {
            let t = ShadowText::from_params(params)?;
            let n = t.frames();
            for f in 0..n {
                let img = t.draw(f).ok_or("shadow_text: empty frame size")?;
                let path = dir.join(format!("text_{f:04}.png"));
                img.save_with_format(&path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": t.to_params(),
                "first": "text_0000.png", "frames": n, "fps": t.fps, "width": t.width, "height": t.height, "textBox": t.text_box(),
            }))
        }
        "animation_twos" => {
            let a = AnimationTwos::from_params(params)?;
            let n = a.frames();
            let mut truth = Vec::with_capacity(n as usize);
            for f in 0..n {
                let pm = a.draw(f).ok_or("animation_twos: empty frame size")?;
                save_png(&pm, &dir.join(format!("animation_{f:04}.png")))?;
                let af = animation_frame(f);
                truth.push(json!({"frame": f, "drawing": af.drawing, "shot": af.shot, "repeat": af.repeat}));
            }
            let palette: Vec<Value> = ANIMATION_PALETTE.iter().map(|c| json!(c)).collect();
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": a.to_params(),
                "first": "animation_0000.png", "frames": n, "fps": ANIMATION_FPS, "width": a.width, "height": a.height,
                "hold": {"start": ANIMATION_HOLD.0, "length": ANIMATION_HOLD.1}, "cut": ANIMATION_CUT,
                "palette": palette, "foregroundColours": ANIMATION_FG_COLOURS,
                "depth": {"foreground": ANIMATION_FG_DEPTH, "background": ANIMATION_BG_DEPTH},
                "truth": truth,
            }))
        }
        "bars_clip" => {
            let b = BarsClip::from_params(params)?;
            let n = b.frames();
            for f in 0..n {
                let pm = b.draw(f).ok_or("bars_clip: empty frame size")?;
                save_png(&pm, &dir.join(format!("bars{}_{f:04}.png", b.n)))?;
            }
            let wav = format!("bars{}.wav", b.n);
            compare::write_wav(&dir.join(&wav), &b.tone())?;
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": b.to_params(),
                "first": format!("bars{}_0000.png", b.n), "frames": n, "fps": b.fps, "width": b.width, "height": b.height,
                "wav": wav, "tone": bars_tone(b.n), "rate": BARS_RATE, "colour": BARS_COLOURS[(b.n % 3) as usize],
            }))
        }
        "export_plate" => {
            let p = ExportPlate::from_params(params)?;
            let n = p.frames();
            for f in 0..n {
                let img = p.draw(f).ok_or("export_plate: empty frame size")?;
                let path = dir.join(format!("plate_{f:04}.png"));
                img.save_with_format(&path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            compare::write_wav(&dir.join("plate.wav"), &p.audio())?;
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": p.to_params(),
                "first": "plate_0000.png", "frames": n, "fps": ANIMATION_FPS, "width": p.width, "height": p.height,
                "wav": "plate.wav", "rate": BARS_RATE, "tones": PLATE_TONES, "click": PLATE_CLICK_S, "clickMs": PLATE_CLICK_MS,
                "strip": p.strip(), "band": p.band(), "cut": ANIMATION_CUT,
            }))
        }
        // The take in a `… Speech` folder, its script beside it.
        "synth_voice" => {
            let v = SynthVoice::from_params(params)?;
            let folder = dir.join(SPEECH_FOLDER);
            std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            let name = v.file_name();
            compare::write_wav(&folder.join(&name), &Audio { rate: VOICE_RATE, channels: 1, samples: v.samples() })?;
            let script = v.script();
            let side = folder.join(Path::new(&name).with_extension("json"));
            let text = serde_json::to_string_pretty(&script.to_json()).map_err(|e| e.to_string())?;
            std::fs::write(&side, text).map_err(|e| format!("{}: {e}", side.display()))?;
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": v.to_params(),
                "wav": Path::new(SPEECH_FOLDER).join(&name).to_string_lossy(), "rate": VOICE_RATE, "speaker": v.speaker,
                "words": v.words().join(" "), "script": script.to_json(), "seconds": script.seconds,
            }))
        }
        "mouth_strip" => {
            let m = MouthStrip::from_params(params)?;
            for f in 0..MOUTH_FRAMES {
                let pm = m.draw(f).ok_or("mouth_strip: empty frame size")?;
                save_png(&pm, &dir.join(format!("mouth_{f:04}.png")))?;
            }
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": m.to_params(),
                "first": "mouth_0000.png", "frames": MOUTH_FRAMES, "fps": m.fps, "width": m.width, "height": m.height,
            }))
        }
        // Music with clear beats; the truth in seconds.
        "beat_bed" => {
            let b = BeatBed::from_params(params)?;
            compare::write_wav(&dir.join("beat_bed.wav"), &b.audio())?;
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": b.to_params(),
                "wav": "beat_bed.wav", "rate": VOICE_RATE, "channels": 2, "seconds": b.seconds(),
                "bpm": b.bpm, "bars": b.bars, "sectionBars": BEAT_SECTION_BARS, "truth": b.truth(),
            }))
        }
        // Layered character art, one `<name> Parts` folder per speaker.
        "character_parts" => {
            let c = CharacterParts::from_params(params)?;
            let mut speakers = vec![];
            for (who, look) in PARTS_LOOKS.iter().enumerate() {
                let folder = dir.join(format!("{} Parts", look.0));
                let mouth = folder.join("mouth");
                std::fs::create_dir_all(&mouth).map_err(|e| format!("{}: {e}", mouth.display()))?;
                for name in CharacterParts::PARTS {
                    let pm = c.draw(who, name).ok_or("character_parts: empty frame size")?;
                    save_png_rgba(&pm, &folder.join(format!("{name}.png")))?;
                }
                for f in 0..MOUTH_SHAPES.len() {
                    let pm = c.mouth(f).ok_or("character_parts: empty frame size")?;
                    save_png_rgba(&pm, &mouth.join(format!("mouth_{f:04}.png")))?;
                }
                speakers.push(json!({"name": look.0, "folder": format!("{} Parts", look.0)}));
            }
            Ok(json!({
                "generator": generator, "genVersion": GEN_VERSION, "params": c.to_params(),
                "width": c.width, "height": c.height, "parts": CharacterParts::PARTS, "mouthShapes": MOUTH_SHAPES,
                "mouthFrames": MOUTH_SHAPES.len(), "mouthCentre": [c.mouth_centre().0, c.mouth_centre().1], "speakers": speakers,
            }))
        }
        other => Err(format!("unknown generator `{other}`")),
    }
}

/// `params` as an object (an absent value is `{}`).
pub fn params_or_empty(v: Option<&Value>) -> Value {
    match v {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        _ => Value::Object(Map::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("media-test-{name}"))
    }

    fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap())
            .filter(|e| e.file_name() != "media.json")
            .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap()))
            .collect();
        v.sort();
        v
    }

    #[test]
    fn two_runs_give_byte_identical_files() {
        for (g, p) in [("animation_twos", json!({})), ("bars_clip", json!({"n": 1, "fps": 23.976, "seconds": 0.5}))] {
            let (a, b) = (scratch(&format!("{g}-a")), scratch(&format!("{g}-b")));
            let ma = generate(g, &p, &a).unwrap();
            let mb = generate(g, &p, &b).unwrap();
            let (fa, fb) = (files(&ma.dir), files(&mb.dir));
            assert!(!fa.is_empty());
            assert_eq!(fa.len(), fb.len());
            for (x, y) in fa.iter().zip(&fb) {
                assert_eq!(x.0, y.0);
                assert!(x.1 == y.1, "{g}: {} differs between runs", x.0);
            }
            // The cache is reused.
            let again = generate(g, &p, &a).unwrap();
            assert_eq!(again.dir, ma.dir);
            let _ = std::fs::remove_dir_all(&a);
            let _ = std::fs::remove_dir_all(&b);
        }
    }

    #[test]
    fn media_key_changes_with_the_drawing_library_version() {
        let p = json!({});
        let a = cache_name_for("bars_clip", &p, "0.12.0").unwrap();
        let b = cache_name_for("bars_clip", &p, "0.13.0").unwrap();
        assert_ne!(a, b, "an upgrade of the drawing library must not reuse the old media");
        assert_eq!(a, cache_name_for("bars_clip", &p, "0.12.0").unwrap());
        assert_eq!(cache_name("bars_clip", &p).unwrap(), cache_name_for("bars_clip", &p, DRAWING_LIB_VERSION).unwrap());
        // The STALE hash adds nothing for the blessed version, the version for any other.
        assert_eq!(drawing_lib_stamp(DRAWING_LIB_BASELINE), None);
        assert_eq!(drawing_lib_stamp("0.13.0"), Some("0.13.0"));
    }

    #[test]
    fn the_drawing_library_version_matches_the_lock() {
        let lock = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("Cargo.lock")).unwrap();
        // The lock may hold an older tiny-skia too (a dependency's own, 0.11);
        // the media are drawn with the workspace's, which must be one of them.
        let mut lines = lock.lines().map(str::trim_end);
        let mut found = vec![];
        while let Some(l) = lines.next() {
            if l == "name = \"tiny-skia\"" {
                found.extend(lines.next().and_then(|v| v.strip_prefix("version = \"")).and_then(|v| v.strip_suffix('"')).map(str::to_string));
            }
        }
        assert!(found.iter().any(|v| v == DRAWING_LIB_VERSION), "Cargo.lock's tiny-skia changed ({found:?}): update DRAWING_LIB_VERSION (see its doc)");
    }

    #[test]
    fn barcode_decodes_back_to_frame_and_drawing() {
        let a = AnimationTwos::default();
        for f in [0, 1, 5, 18, 23, 24, 35, 36, 47] {
            let img = image::DynamicImage::ImageRgb8(png_rgb(&a.draw(f).unwrap())).to_rgba8();
            let id = decode_barcode(&img).unwrap_or_else(|| panic!("frame {f}: no barcode"));
            assert_eq!(id, FrameId::new(f, animation_frame(f).drawing), "frame {f}");
            // A 2× bilinear upscale still decodes.
            let big = image::imageops::resize(&img, img.width() * 2, img.height() * 2, image::imageops::FilterType::Triangle);
            assert_eq!(decode_barcode(&big), Some(id), "frame {f} at 2×");
        }
        let b = BarsClip { n: 2, fps: 60.0, ..Default::default() };
        for f in [0, 7, 59, 119] {
            let img = image::DynamicImage::ImageRgb8(png_rgb(&b.draw(f).unwrap())).to_rgba8();
            assert_eq!(decode_barcode(&img), Some(FrameId::new(f, 2)));
        }
        // A 50 % cross-fade of two different ids is not a clean barcode.
        let (x, y) = (png_rgb(&a.draw(2).unwrap()), png_rgb(&a.draw(3).unwrap()));
        let x = image::DynamicImage::ImageRgb8(x).to_rgba8();
        let mut y = image::DynamicImage::ImageRgb8(y).to_rgba8();
        let z = png_rgb(&a.draw(4).unwrap());
        let z = image::DynamicImage::ImageRgb8(z).to_rgba8();
        for ((p, q), r) in y.pixels_mut().zip(x.pixels()).zip(z.pixels()) {
            for c in 0..3 {
                p[c] = ((q[c] as u16 + r[c] as u16) / 2) as u8;
            }
        }
        assert_eq!(decode_barcode(&y), None);
    }

    #[test]
    fn animation_cadence_is_on_twos_with_a_hold_and_a_cut() {
        let seq: Vec<u32> = (0..48).map(|f| animation_frame(f).drawing).collect();
        // On 2's at the start.
        assert_eq!(&seq[..6], &[0, 0, 1, 1, 2, 2]);
        // The 6-frame hold.
        assert!(seq[18..24].iter().all(|d| *d == seq[18]));
        assert_ne!(seq[17], seq[18]);
        assert_ne!(seq[23], seq[24]);
        // A new drawing on the cut frame, and the shot changes.
        assert_ne!(seq[35], seq[36]);
        assert_eq!((animation_frame(35).shot, animation_frame(36).shot), (0, 1));
        assert!(!animation_frame(36).repeat && animation_frame(37).repeat);
        // Drawings are consecutive.
        assert!(seq.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
    }

    #[test]
    fn animation_frames_use_only_the_palette_and_the_barcode() {
        let a = AnimationTwos::default();
        let img = png_rgb(&a.draw(10).unwrap());
        let mut fg = 0;
        for p in img.pixels() {
            let c = [p[0], p[1], p[2]];
            let i = ANIMATION_PALETTE.iter().position(|q| *q == c);
            assert!(i.is_some() || c == [0, 0, 0] || c == [255, 255, 255], "{c:?} is off the palette");
            fg += usize::from(i.is_some_and(|i| i < ANIMATION_FG_COLOURS));
        }
        assert!(fg > 500, "the character is drawn ({fg} px)");
    }

    #[test]
    fn bars_tone_has_the_clip_frequency() {
        let b = BarsClip { n: 1, fps: 23.976, ..Default::default() };
        let t = b.tone();
        let mono = compare::mono(&t);
        assert_eq!(mono.len(), (b.frames() as f64 / 23.976 * 48_000.0).round() as usize);
        let ids = compare::tone_ids(&mono, t.rate, &[440.0, 660.0, 880.0], 0.01);
        // Every whole 10 ms window (a short last one isn't judged).
        let whole = mono.len() / 480;
        assert!(whole > 100 && ids[..whole].iter().all(|i| *i == Some(1)), "{ids:?}");
    }

    /// The plate is deterministic, its gradient has a new 16-bit value per column
    /// (a 320-pixel row cannot hold 1024 of them: that needs a 1920-pixel one), its band is
    /// half-transparent and nothing else is, and its audio has the two tones and the click.
    #[test]
    fn the_export_plate_is_deterministic_and_keeps_its_gradient_band_and_click() {
        let p = json!({"seconds": 1.25});
        let (a, b) = (scratch("plate-a"), scratch("plate-b"));
        let (ma, mb) = (generate("export_plate", &p, &a).unwrap(), generate("export_plate", &p, &b).unwrap());
        let (fa, fb) = (files(&ma.dir), files(&mb.dir));
        assert_eq!(fa.len(), 30 + 1, "30 frames and the wav");
        assert_eq!(fa.len(), fb.len());
        for (x, y) in fa.iter().zip(&fb) {
            assert_eq!(x.0, y.0);
            assert!(x.1 == y.1, "{} differs between runs", x.0);
        }
        assert_eq!(ma.info["frames"], json!(30));
        assert_eq!(ma.info["fps"], json!(24));
        assert_eq!(ma.info["strip"], json!(ExportPlate::default().strip()));
        let _ = (std::fs::remove_dir_all(&a), std::fs::remove_dir_all(&b));

        // The gradient: one new value per column, not representable in 8 bits, opaque and grey.
        let plate = ExportPlate::default();
        let img = plate.draw(0).unwrap();
        let [sx, sy, sw, sh] = plate.strip();
        assert_eq!((sx, sw), (0, 320));
        for y in sy..sy + sh {
            let row: Vec<u16> = (sx..sx + sw).map(|x| img.get_pixel(x, y)[0]).collect();
            assert!(row.windows(2).all(|w| w[1] > w[0]), "row {y}: a new 16-bit value on every column");
            assert_eq!(row.iter().collect::<std::collections::BTreeSet<_>>().len(), 320);
            assert!(row.iter().any(|v| v % 257 != 0), "row {y}: 8 bits cannot hold it");
            assert!((sx..sx + sw).all(|x| {
                let px = img.get_pixel(x, y);
                px[0] == px[1] && px[1] == px[2] && px[3] == u16::MAX
            }));
        }
        assert_eq!((img.get_pixel(0, sy)[0], img.get_pixel(319, sy)[0]), (0, u16::MAX));
        // A 1920-pixel row holds more than 1024 distinct values.
        let wide = ExportPlate { width: 1920, height: 1080, seconds: 1.0, seed: 1 };
        let big = wide.draw(0).unwrap();
        let [wx, wy, ww, _] = wide.strip();
        let distinct: std::collections::BTreeSet<u16> = (wx..wx + ww).map(|x| big.get_pixel(x, wy)[0]).collect();
        assert!(distinct.len() >= 1024, "{} distinct 16-bit values", distinct.len());

        // The band is half-transparent; every other pixel is opaque (barcode and strip included).
        let [bx, by, bw, bh] = plate.band();
        for (x, y, px) in img.enumerate_pixels() {
            let inside = (bx..bx + bw).contains(&x) && (by..by + bh).contains(&y);
            assert_eq!(px[3], if inside { PLATE_BAND_ALPHA } else { u16::MAX }, "pixel {x},{y}");
        }
        assert!(by + bh < sy && bx > 0, "the band clears the strip and the barcode");

        // The drawing is the animation drawing: its barcode reads back (8-bit view of the 16-bit frame).
        let eight = image::DynamicImage::ImageRgba16(plate.draw(5).unwrap()).to_rgba8();
        assert_eq!(decode_barcode(&eight), Some(FrameId::new(5, animation_frame(5).drawing)));

        // Audio: 440 Hz left, 660 Hz right, a click that only starts at 1.000 s.
        let w = plate_audio_check_input();
        assert_eq!((w.rate, w.channels, w.samples.len()), (48_000, 2, 60_000 * 2));
        let (l, r): (Vec<f32>, Vec<f32>) = (w.samples.iter().step_by(2).copied().collect(), w.samples.iter().skip(1).step_by(2).copied().collect());
        let ids = |x: &[f32]| compare::tone_ids(&x[..4800], 48_000, &PLATE_TONES, 0.01);
        assert!(ids(&l).iter().all(|i| *i == Some(0)) && ids(&r).iter().all(|i| *i == Some(1)), "{:?} {:?}", ids(&l), ids(&r));
        let second_diff = |x: &[f32], n: usize| (x[n] - 2.0 * x[n - 1] + x[n - 2]).abs();
        let before = (2..48_000).map(|n| second_diff(&l, n)).fold(0.0f32, f32::max);
        let at = (48_000..48_240).map(|n| second_diff(&l, n)).fold(0.0f32, f32::max);
        let after = (48_240 + 2..60_000).map(|n| second_diff(&l, n)).fold(0.0f32, f32::max);
        assert!(before < 0.01 && after < 0.01 && at > 0.2, "second differences: {before} / {at} / {after}");
    }

    /// The plate's audio for the test above (written through the WAV format, like the generator).
    fn plate_audio_check_input() -> compare::Audio {
        let d = scratch("plate-wav");
        let path = d.join("plate.wav");
        compare::write_wav(&path, &ExportPlate { seconds: 1.25, ..Default::default() }.audio()).unwrap();
        let w = compare::read_wav(&path).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        w
    }

    /// A wider grey zone reads a barcode that a codec has softened.
    #[test]
    fn a_softened_barcode_reads_only_with_the_wide_margin() {
        let a = AnimationTwos::default();
        let mut img = image::DynamicImage::ImageRgb8(png_rgb(&a.draw(7).unwrap())).to_rgba8();
        let id = FrameId::new(7, animation_frame(7).drawing);
        assert_eq!(decode_barcode(&img), Some(id));
        // Black cells lift to 0.15, white cells drop to 0.85: neither is clean any more.
        for p in img.pixels_mut() {
            for c in 0..3 {
                p[c] = (f32::from(p[c]) * 0.7 + 0.15 * 255.0).round() as u8;
            }
        }
        assert_eq!(decode_barcode(&img), None);
        assert_eq!(decode_barcode_with(&img, 0.3), Some(id));
    }

    /// RMS (dBFS) of the 10 ms windows of `x` that lie wholly inside `[a, b)` seconds.
    fn window_levels(x: &[f32], a: f64, b: f64) -> Vec<f64> {
        let hop = (VOICE_RATE / 100) as usize;
        let (i0, i1) = ((a * VOICE_RATE as f64).ceil() as usize, ((b * VOICE_RATE as f64).floor() as usize).min(x.len()));
        let mut out = vec![];
        let mut i = i0;
        while i + hop <= i1 {
            let ms = x[i..i + hop].iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / hop as f64;
            out.push(if ms <= 1e-12 { -120.0 } else { 10.0 * ms.log10() });
            i += hop;
        }
        out
    }

    /// `synth_voice`: two runs write byte-identical takes and scripts; every word
    /// is loud inside its span and every pause is silent (room tone off).
    #[test]
    fn synth_voice_is_deterministic_and_loud_only_inside_its_words() {
        let p = json!({"speaker": "B", "text": "fine thanks / and you / see", "seed": 7, "pauses": [0.8, 0.4]});
        let (a, b) = (scratch("voice-a"), scratch("voice-b"));
        let (ma, mb) = (generate("synth_voice", &p, &a).unwrap(), generate("synth_voice", &p, &b).unwrap());
        let read = |m: &Media| {
            let folder = m.dir.join(SPEECH_FOLDER);
            (std::fs::read(folder.join("B - fine thanks and you see.wav")).unwrap(), std::fs::read(folder.join("B - fine thanks and you see.json")).unwrap())
        };
        assert_eq!(read(&ma), read(&mb), "two runs differ");
        assert_eq!(ma.info["script"], mb.info["script"]);
        assert!(ma.info["wav"].as_str().unwrap().ends_with("B - fine thanks and you see.wav"));
        let script = Script::from_json(&ma.info["script"]).unwrap();
        assert_eq!(script.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["fine", "thanks", "and", "you", "see"]);
        assert_eq!(script.pauses.len(), 2);
        assert!(((script.pauses[0].1 - script.pauses[0].0) - 0.8).abs() < 1e-3 && ((script.pauses[1].1 - script.pauses[1].0) - 0.4).abs() < 1e-3);
        // What the WAV holds (16-bit, as written) against the script.
        let wav = compare::read_wav(&ma.dir.join(SPEECH_FOLDER).join("B - fine thanks and you see.wav")).unwrap();
        assert_eq!((wav.rate, wav.channels), (VOICE_RATE, 1));
        assert!((wav.samples.len() as f64 / VOICE_RATE as f64 - script.seconds).abs() < 1e-3);
        for w in &script.words {
            let lv = window_levels(&wav.samples, w.start, w.end);
            assert!(!lv.is_empty());
            let min = lv.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(min > -30.0, "`{}` ({:.3}–{:.3} s): a window at {min:.1} dBFS", w.text, w.start, w.end);
        }
        for (pa, pb) in &script.pauses {
            let max = window_levels(&wav.samples, *pa, *pb).into_iter().fold(f64::NEG_INFINITY, f64::max);
            assert!(max < -45.0, "the pause {pa:.3}–{pb:.3} s reaches {max:.1} dBFS");
        }
        // Seeded pauses stay in 0.3–0.8 s; the hum is the only thing in a pause when it's on.
        let seeded = SynthVoice::from_params(&json!({"text": "a / b / c / d", "seed": 3})).unwrap().script();
        assert!(seeded.pauses.iter().all(|(a, b)| (0.3 - 1e-9..=0.8 + 1e-9).contains(&(b - a))), "{:?}", seeded.pauses);
        let hum = SynthVoice::from_params(&json!({"text": "hello / there", "hum": true})).unwrap();
        let (x, s) = (hum.samples(), hum.script());
        let pause = &x[(s.pauses[0].0 * 48_000.0) as usize..(s.pauses[0].1 * 48_000.0) as usize];
        let g = compare::goertzel(pause, VOICE_RATE, HUM_HZ);
        assert!((10.0 * g.log10() - (20.0 * HUM_PEAK.log10() - 6.0)).abs() < 1.0, "hum power {g}");
        // Bad parameters.
        assert!(SynthVoice::from_params(&json!({"text": "/ hello"})).is_err());
        assert!(SynthVoice::from_params(&json!({"text": "hello / / there"})).is_err());
        assert!(SynthVoice::from_params(&json!({"text": "hello / there", "pauses": [0.5, 0.5]})).is_err());
        assert!(SynthVoice::from_params(&json!({"text": "hi.there"})).is_err());
        let _ = (std::fs::remove_dir_all(&a), std::fs::remove_dir_all(&b));
    }

    /// `mouth_strip`: three frames, closed first, each shape different.
    #[test]
    fn mouth_strip_has_three_different_shapes() {
        let m = MouthStrip::default();
        let frames: Vec<Vec<u8>> = (0..MOUTH_FRAMES).map(|f| png_rgb(&m.draw(f).unwrap()).into_raw()).collect();
        assert_eq!(frames.len(), 3);
        assert!(frames[0] != frames[1] && frames[1] != frames[2] && frames[0] != frames[2]);
        // The open mouth shows more of its dark inside than the half-open one.
        let dark = |f: &Vec<u8>| f.chunks(3).filter(|p| p[0] < 60).count();
        assert!(dark(&frames[0]) == 0 && dark(&frames[1]) < dark(&frames[2]));
        let d = scratch("mouth");
        let md = generate("mouth_strip", &json!({"colour": [200, 160, 120]}), &d).unwrap();
        assert_eq!((md.info["frames"].as_u64(), md.info["fps"].as_f64()), (Some(3), Some(30.0)));
        assert!(md.dir.join("mouth_0002.png").is_file() && !md.dir.join("mouth_0003.png").exists());
        assert!(MouthStrip::from_params(&json!({"colour": [1, 2]})).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Remove Background's Edge Mode ▸ Auto calls `animation_twos` animation (Hard edges):
    /// its 5 detector frames sit on a 16-colour palette and carry ink lines.
    #[test]
    fn animation_twos_looks_like_animation_to_auto_cutouts_edge_detector() {
        use effectcraft_effects::autocutout::edges::{detect_frames, verdict_of};
        let animation = AnimationTwos::default();
        let frames: Vec<std::sync::Arc<effectcraft_raster::Image>> = detect_frames([0, animation.frames() as i64 - 1])
            .into_iter()
            .map(|f| {
                let pm = animation.draw(f as u32).expect("drawn");
                let mut img = effectcraft_raster::Image::new(pm.width(), pm.height());
                for (o, p) in img.data.iter_mut().zip(pm.pixels()) {
                    *o = [p.red(), p.green(), p.blue(), p.alpha()].map(|v| f32::from(v) / 255.0);
                }
                std::sync::Arc::new(img)
            })
            .collect();
        let v = verdict_of(&frames).expect("a verdict");
        assert!(v.animation(), "{v:?}");
    }

    /// The clean plate is the frame without its character: every pixel outside the
    /// character's box is the frame's, and inside it the character is gone; its parameters appear
    /// only when set.
    #[test]
    fn the_plate_is_the_frame_without_its_character() {
        let a = AnimationTwos::default();
        let p = AnimationTwos::from_params(&json!({"plate": true})).unwrap();
        assert!(p.plate && !a.plate);
        assert_eq!(a.to_params().get("plate"), None, "other media keep their parameters");
        assert_eq!(p.to_params()["plate"], json!(true));
        assert!(AnimationTwos::from_params(&json!({"plate": 1})).is_err());
        let (fa, fp) = (a.draw(12).unwrap(), p.draw(12).unwrap());
        let (w, h) = (fa.width() as usize, fa.height() as usize);
        let mut inside = 0;
        for (k, (x, y)) in fa.pixels().iter().zip(fp.pixels()).enumerate() {
            let (px, py) = (k % w, k / w);
            // The character: x = 0.55 w ± 40 px, from y = 0.55 h − 30 to the ground (s = 1 at 180 px).
            let near = (px as f32 - 0.55 * w as f32).abs() < 45.0 && (py as f32) > 0.55 * h as f32 - 32.0;
            if near {
                inside += usize::from(x != y);
            } else {
                assert_eq!(x, y, "({px}, {py}) is the frame's");
            }
        }
        assert!(inside > 500, "the character is gone: {inside} pixels differ");
    }

    /// `beat_bed`: the truth's beats are exact to the sample, and each beat has a
    /// kick onset within 5 ms of it (the energy after the beat dwarfs the energy before it).
    #[test]
    fn beat_bed_has_its_beats_where_the_truth_says() {
        for bpm in [100.0, 120.0, 128.0] {
            let b = BeatBed::from_params(&json!({"bpm": bpm, "bars": 4})).unwrap();
            let t = b.truth();
            let beats: Vec<f64> = t["beats"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            assert_eq!(beats.len(), 16);
            for (k, s) in beats.iter().enumerate() {
                let exact = (k as f64 * 60.0 * 48_000.0 / bpm).round();
                assert_eq!((s * 48_000.0).round(), exact, "beat {k} at {bpm} bpm: {s}");
                assert!((s * 48_000.0 - exact).abs() < 1e-6, "beat {k}: not on a sample");
            }
            assert_eq!(t["downbeats"].as_array().unwrap().len(), 4);
            assert_eq!(t["sections"].as_array().unwrap().len(), 1);
            let a = b.audio();
            assert_eq!((a.rate, a.channels), (48_000, 2));
            assert_eq!(a.samples.len(), b.beat_sample(16) * 2);
            let left: Vec<f32> = a.samples.iter().step_by(2).copied().collect();
            let win = (0.005 * 48_000.0) as usize;
            let rms = |x: &[f32]| (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
            for k in 1..16 {
                let at = b.beat_sample(k);
                let (before, after) = (rms(&left[at - win..at]), rms(&left[at..at + win]));
                assert!(after > 4.0 * before, "beat {k} at {bpm} bpm: before {before:.4}, after {after:.4}");
            }
            // The rise above is the snare's too on 2 and 4; the kick itself
            // is where the truth says: its 20 ms shape matches best within 1 ms of the beat, of every
            // shift within 5 ms, and almost all of it is there (a snare alone scores a fraction).
            let template: Vec<f64> = (0..960).map(|j| beat_kick(j as f64 / 48_000.0)).collect();
            for k in 1..16 {
                let at = b.beat_sample(k);
                let score = |lag: isize| -> f64 { template.iter().enumerate().map(|(j, v)| v * f64::from(left[(at as isize + lag) as usize + j])).sum() };
                let best = (-(win as isize)..=win as isize).max_by(|x, y| score(*x).total_cmp(&score(*y))).unwrap();
                assert!(best.abs() <= 48, "beat {k} at {bpm} bpm: the kick lines up {best} samples off the truth");
                let energy: f64 = template.iter().map(|v| v * v).sum();
                assert!(score(0) > 0.8 * energy, "beat {k} at {bpm} bpm: no kick at the truth ({:.1} of {energy:.1})", score(0));
            }
        }
        // The mix doesn't clip: the loudest bar (a crash on a kick, and a
        // snare beat) peaks below -1 dBFS, so the clamp never cuts anything.
        for bpm in [40.0, 100.0, 120.0, 128.0, 240.0] {
            let a = BeatBed::from_params(&json!({"bpm": bpm, "bars": 9, "seed": 7})).unwrap().audio();
            let peak = a.samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(peak < 0.89, "{bpm} bpm peaks at {peak}");
        }
        let long = BeatBed::from_params(&json!({"bars": 32})).unwrap().truth();
        assert_eq!(long["sections"].as_array().unwrap().len(), 4);
        assert_eq!(long["sections"][1].as_f64(), Some(16.0));
        assert!(BeatBed::from_params(&json!({"bpm": 10})).is_err() && BeatBed::from_params(&json!({"bars": 0})).is_err());
        let (a, b2) = (scratch("beat-a"), scratch("beat-b"));
        let p = json!({"bars": 2});
        let (ma, mb) = (generate("beat_bed", &p, &a).unwrap(), generate("beat_bed", &p, &b2).unwrap());
        assert_eq!(files(&ma.dir), files(&mb.dir));
        let _ = (std::fs::remove_dir_all(&a), std::fs::remove_dir_all(&b2));
    }

    /// `character_parts`: every part has the frame's size and is opaque only where
    /// it's drawn; the mouth strip's frame 0 is the closed shape and the mouths sit on the head.
    #[test]
    fn character_parts_have_the_frame_size_and_draw_only_their_own_pixels() {
        let c = CharacterParts::from_params(&json!({"width": 480, "height": 270})).unwrap();
        let alpha = |pm: &Pixmap| pm.pixels().iter().filter(|p| p.alpha() > 0).count();
        let total = 480 * 270;
        for who in 0..2 {
            for name in CharacterParts::PARTS {
                let pm = c.draw(who, name).unwrap();
                assert_eq!((pm.width(), pm.height()), (480, 270), "{name}");
                let n = alpha(&pm);
                if name == "background" {
                    assert_eq!(n, total);
                } else {
                    assert!(n > 100 && n < total / 2, "{name}: {n} of {total} pixels drawn");
                }
            }
            // The head covers the mouth spot, and the eyes sit on the head.
            let (mx, my) = c.mouth_centre();
            let head = c.draw(who, "head").unwrap();
            assert_eq!(head.pixel(mx as u32, my as u32).map(|p| p.alpha()), Some(255));
            let eyes = c.draw(who, "eyes-open").unwrap();
            assert!(
                eyes.pixels()
                    .iter()
                    .enumerate()
                    .all(|(i, p)| p.alpha() == 0 || head.pixel((i % 480) as u32, (i / 480) as u32).is_some_and(|h| h.alpha() == 255)),
                "eyes sit on the head"
            );
            // The brows, the closed eyes and every mouth sit on skin, not on
            // the hair (the brows are hair-coloured: on the hair they were invisible).
            let skin = PARTS_LOOKS[who].2;
            let on_skin = |pm: &Pixmap| {
                let solid: Vec<usize> = pm.pixels().iter().enumerate().filter(|(_, p)| p.alpha() == 255).map(|(i, _)| i).collect();
                let skinned = solid
                    .iter()
                    .filter(|i| {
                        head.pixel((**i % 480) as u32, (**i / 480) as u32).is_some_and(|h| {
                            let d = h.demultiply();
                            h.alpha() == 255 && [d.red(), d.green(), d.blue()] == skin
                        })
                    })
                    .count();
                (skinned, solid.len())
            };
            let mut layers: Vec<(String, Pixmap)> = ["brows", "eyes-closed"].iter().map(|n| ((*n).to_string(), c.draw(who, n).unwrap())).collect();
            layers.extend((0..MOUTH_SHAPES.len()).map(|f| (format!("mouth {f}"), c.mouth(f).unwrap())));
            for (name, pm) in &layers {
                let (skinned, solid) = on_skin(pm);
                assert!(solid > 0 && skinned * 10 >= solid * 9, "{name} of {who}: {skinned} of {solid} solid pixels on skin");
            }
        }
        // Frame 0 is the closed shape: lip colour only, and smaller than every other shape.
        let closed = c.mouth(0).unwrap();
        assert!(closed.pixels().iter().filter(|p| p.alpha() > 0).all(|p| {
            let d = p.demultiply();
            [d.red(), d.green(), d.blue()] == MOUTH_LIP
        }));
        let areas: Vec<usize> = (0..MOUTH_SHAPES.len()).map(|f| alpha(&c.mouth(f).unwrap())).collect();
        assert!(areas[0] > 0 && areas[1..].iter().all(|a| *a > areas[0]), "{areas:?}");
        assert!(c.mouth(MOUTH_SHAPES.len()).is_none());
        // The two characters differ; the generator writes both folders, RGBA.
        assert_ne!(c.draw(0, "body").unwrap().data(), c.draw(1, "body").unwrap().data());
        let d = scratch("parts");
        let m = generate("character_parts", &json!({"width": 160, "height": 90}), &d).unwrap();
        for who in ["Speaker A Parts", "Speaker B Parts"] {
            for f in ["background.png", "body.png", "head.png", "eyes-open.png", "eyes-closed.png", "brows.png", "mouth/mouth_0000.png", "mouth/mouth_0005.png"]
            {
                let img = image::open(m.dir.join(who).join(f)).unwrap();
                assert_eq!((img.width(), img.height(), img.color().has_alpha()), (160, 90, true), "{who}/{f}");
            }
        }
        assert!(CharacterParts::from_params(&json!({"width": 10})).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The title's frames and their plate agree away from the letters and the shadow;
    /// the letters are white, the shadow darker than the plate, and the grain changes every frame.
    #[test]
    fn shadow_text_and_its_plate() {
        let t = ShadowText::default();
        let p = ShadowText { plate: true, ..ShadowText::default() };
        let (a, b) = (t.draw(0).unwrap(), p.draw(0).unwrap());
        assert_eq!(a.get_pixel(10, 10), b.get_pixel(10, 10), "far from the text: the plate");
        assert!(a.get_pixel(120, 90).0.iter().all(|v| *v > 230), "a letter: {:?}", a.get_pixel(120, 90));
        // Just past the I's lower right corner (158, 110), inside the shadow.
        let (s, c) = (a.get_pixel(160, 112).0, b.get_pixel(160, 112).0);
        assert!(i32::from(c[1]) - i32::from(s[1]) >= 10, "the shadow: {s:?} vs the plate {c:?}");
        assert_ne!(t.draw(1).unwrap().as_raw(), a.as_raw(), "fresh grain on every frame");
        assert_eq!(t.to_params().get("plate"), None);
        assert_eq!(ShadowText::from_params(&p.to_params()).unwrap(), p);
        assert!(ShadowText::from_params(&json!({"plate": 1})).is_err());
        assert!(normalise("shadow_text", &json!({})).is_ok());
    }
}
