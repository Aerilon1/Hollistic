//! Colour glyphs (COLR v0 layers and COLR v1 paints, with their CPAL colours).
//!
//! A colour glyph (the system's colour emoji font, a colour display font) is drawn as a stack of
//! layers, each an outline filled with a solid colour or a linear / radial gradient. This module
//! reads them from the font (skrifa's paint traversal, palette 0) into plain data in font units
//! (y up, like [`crate::outline_units`]); the renderer fills them in order. A palette entry 0xFFFF
//! is the text's own fill colour ([`LayerColor::Foreground`]). Anything this does not draw
//! (sweep gradients, composite modes other than source-over, a clip inside a clip glyph) makes the
//! whole glyph `None`, so it falls back to its plain outline.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use kurbo::{Affine, BezPath, Rect, Shape};
use skrifa::color::{Brush, ColorPainter, CompositeMode, Extend, Transform};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::DrawSettings;
use skrifa::raw::types::BoundingBox;
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::fonts::{self, FaceId};

/// The colour emoji families, in the order the platforms ship them (Windows, macOS, then the
/// Linux / Noto name). A missing one costs one name lookup.
pub(crate) const EMOJI_FAMILIES: &[&str] = &["Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji"];

/// Code points a font fallback should look for in a colour emoji font first: the pictographic
/// blocks (emoticons, symbols and pictographs, transport, supplemental symbols, flags' regional
/// indicators, mahjong / playing cards) and the BMP's emoji-capable dingbats and symbols. Only
/// consulted when the text's own font lacks the character.
pub(crate) fn is_emoji(c: u32) -> bool {
    matches!(c, 0x2300..=0x23FF | 0x2600..=0x27BF | 0x2B00..=0x2BFF | 0x1F000..=0x1F2FF | 0x1F300..=0x1FAFF)
}

/// The most layers one glyph may have (a hostile font cannot make a glyph cost without bound).
const MAX_LAYERS: usize = 2048;

/// A colour from the font's palette, or the text's fill colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerColor {
    /// Straight (not premultiplied) RGBA, 0..1, the alpha already multiplied by the paint's.
    Rgba([f32; 4]),
    /// The text's fill colour, its alpha multiplied by this.
    Foreground(f32),
}

impl LayerColor {
    /// Straight RGBA, with `fg` standing in for the text's fill colour.
    pub fn resolve(self, fg: [f32; 4]) -> [f32; 4] {
        match self {
            LayerColor::Rgba(c) => c,
            LayerColor::Foreground(a) => [fg[0], fg[1], fg[2], fg[3] * a],
        }
    }
}

/// A gradient's colour stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub offset: f32,
    pub color: LayerColor,
}

/// What happens past a gradient's ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    Pad,
    Repeat,
    Reflect,
}

/// How a layer is filled. Gradient geometry is in paint space ([`ColorLayer::paint_xf`]).
#[derive(Clone, Debug, PartialEq)]
pub enum LayerPaint {
    Solid(LayerColor),
    /// From `p0` (t = 0) to `p1` (t = 1), constant across.
    Linear {
        p0: [f64; 2],
        p1: [f64; 2],
        stops: Vec<Stop>,
        spread: Spread,
    },
    /// A two-point conical gradient from the circle (`c0`, `r0`) (t = 0) to (`c1`, `r1`) (t = 1).
    Radial {
        c0: [f64; 2],
        r0: f64,
        c1: [f64; 2],
        r1: f64,
        stops: Vec<Stop>,
        spread: Spread,
    },
}

/// One filled layer of a colour glyph.
#[derive(Clone, Debug)]
pub struct ColorLayer {
    /// The area filled (non-zero winding), in font units, y up.
    pub path: BezPath,
    pub paint: LayerPaint,
    /// Paint space → font units (gradients only).
    pub paint_xf: Affine,
}

/// A colour glyph's layers, bottom first.
#[derive(Clone, Debug, Default)]
pub struct ColorGlyph {
    pub layers: Vec<ColorLayer>,
}

impl ColorGlyph {
    /// Every layer's outline in one path (font units): the glyph's shape.
    pub fn union_outline(&self) -> BezPath {
        let mut out = BezPath::new();
        for l in &self.layers {
            out.extend(l.path.elements().iter().copied());
        }
        out
    }
}

/// The colour layers of glyph `gid` of `face`, cached; `None` for a plain glyph or one this
/// module cannot draw (it then draws as its outline).
pub fn color_glyph(face: FaceId, gid: u32) -> Option<Arc<ColorGlyph>> {
    static C: OnceLock<Mutex<HashMap<(FaceId, u32), Option<Arc<ColorGlyph>>>>> = OnceLock::new();
    let c = C.get_or_init(Default::default);
    if let Some(v) = c.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(face, gid)) {
        return v.clone();
    }
    let f = fonts::face(face);
    let v = f.font().and_then(|font| read_color_glyph(&font, gid)).map(Arc::new);
    let mut m = c.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if m.len() > 4096 {
        m.clear();
    }
    m.insert((face, gid), v.clone());
    v
}

/// Read glyph `gid`'s colour layers from `font` (palette 0).
pub fn read_color_glyph(font: &FontRef, gid: u32) -> Option<ColorGlyph> {
    let glyph = font.color_glyphs().get(GlyphId::new(gid))?;
    let palettes = font.color_palettes();
    let palette: Vec<[f32; 4]> = palettes
        .get(0)
        .map(|p| {
            p.colors().iter().map(|c| [f32::from(c.red) / 255.0, f32::from(c.green) / 255.0, f32::from(c.blue) / 255.0, f32::from(c.alpha) / 255.0]).collect()
        })
        .unwrap_or_default();
    if !paint_graph_bounded(font, gid) {
        return None;
    }
    let mut painter = Painter { font, palette, xf: vec![Affine::IDENTITY], clips: vec![], layers: vec![], unsupported: false, elements: 0 };
    glyph.paint(LocationRef::default(), &mut painter).ok()?;
    if painter.unsupported || painter.layers.is_empty() {
        return None;
    }
    Some(ColorGlyph { layers: painter.layers })
}

/// The most paint nodes one COLR v1 glyph's graph may expand to (shared sub-graphs counted each
/// time they are reached, as a traversal reaches them). Segoe UI Emoji's largest needs a few
/// thousand.
const MAX_PAINT_NODES: usize = 1 << 16;

/// The deepest paint graph skrifa walks (its own limit: deeper graphs are an error there).
const MAX_PAINT_DEPTH: usize = 64;

/// The most path elements one glyph may outline (its clip glyphs and layers together): Segoe UI
/// Emoji's largest has about 10 000.
const MAX_ELEMENTS: usize = 1 << 18;

/// Whether skrifa's paint traversal of glyph `gid` ends in bounded time. It only
/// guards against cycles along one path and depth, and a painter can't stop it: a DAG that
/// reaches one sub-graph twice per level (layers sharing a paint, nested `PaintColrGlyph`s), or
/// a chain of `PaintGlyph`s (each traversed twice, once to try its fill-glyph shortcut), costs
/// 2^64 callbacks. This walks the same graph first with a node budget and refuses a clip glyph
/// inside a clip glyph (the painter can't draw one anyway). A COLR v0 glyph (at most 65535 flat
/// layers) and a plain glyph are bounded already.
fn paint_graph_bounded(font: &FontRef, gid: u32) -> bool {
    use skrifa::raw::TableProvider;
    let Ok(colr) = font.colr() else { return true };
    match colr.v1_base_glyph(GlyphId::new(gid)) {
        Ok(Some((root, _))) => {
            let mut budget = MAX_PAINT_NODES;
            walk_paint(&colr, &root, 0, false, &mut budget).is_some()
        }
        // Not a v1 glyph: skrifa uses its v0 layers (or nothing); an unreadable list fails there.
        Ok(None) | Err(_) => true,
    }
}

/// One node of [`paint_graph_bounded`]'s walk; `None` when over budget, too deep, unreadable or
/// a clip glyph nested in another.
fn walk_paint(colr: &skrifa::raw::tables::colr::Colr, p: &skrifa::raw::tables::colr::Paint, depth: usize, in_glyph: bool, budget: &mut usize) -> Option<()> {
    use skrifa::raw::tables::colr::Paint as P;
    if depth >= MAX_PAINT_DEPTH {
        return None;
    }
    *budget = budget.checked_sub(1)?;
    let next = |c: Result<P, skrifa::raw::ReadError>, in_glyph: bool, budget: &mut usize| walk_paint(colr, &c.ok()?, depth + 1, in_glyph, budget);
    match p {
        P::ColrLayers(l) => {
            let first = usize::try_from(l.first_layer_index()).ok()?;
            for i in first..first.saturating_add(usize::from(l.num_layers())) {
                next(colr.v1_layer(i).map(|(c, _)| c), in_glyph, budget)?;
            }
            Some(())
        }
        P::Glyph(g) => {
            if in_glyph {
                return None;
            }
            next(g.paint(), true, budget)
        }
        P::ColrGlyph(g) => match colr.v1_base_glyph(g.glyph_id().into()) {
            Ok(Some((c, _))) => next(Ok(c), in_glyph, budget),
            _ => None,
        },
        P::Composite(c) => {
            next(c.backdrop_paint(), in_glyph, budget)?;
            next(c.source_paint(), in_glyph, budget)
        }
        P::Transform(t) => next(t.paint(), in_glyph, budget),
        P::VarTransform(t) => next(t.paint(), in_glyph, budget),
        P::Translate(t) => next(t.paint(), in_glyph, budget),
        P::VarTranslate(t) => next(t.paint(), in_glyph, budget),
        P::Scale(t) => next(t.paint(), in_glyph, budget),
        P::VarScale(t) => next(t.paint(), in_glyph, budget),
        P::ScaleAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::VarScaleAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::ScaleUniform(t) => next(t.paint(), in_glyph, budget),
        P::VarScaleUniform(t) => next(t.paint(), in_glyph, budget),
        P::ScaleUniformAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::VarScaleUniformAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::Rotate(t) => next(t.paint(), in_glyph, budget),
        P::VarRotate(t) => next(t.paint(), in_glyph, budget),
        P::RotateAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::VarRotateAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::Skew(t) => next(t.paint(), in_glyph, budget),
        P::VarSkew(t) => next(t.paint(), in_glyph, budget),
        P::SkewAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::VarSkewAroundCenter(t) => next(t.paint(), in_glyph, budget),
        P::Solid(_)
        | P::VarSolid(_)
        | P::LinearGradient(_)
        | P::VarLinearGradient(_)
        | P::RadialGradient(_)
        | P::VarRadialGradient(_)
        | P::SweepGradient(_)
        | P::VarSweepGradient(_) => Some(()),
    }
}

/// One entry of the painter's clip stack (already in font units).
enum Clip {
    Glyph(BezPath),
    Box(BezPath),
}

struct Painter<'a, 'f> {
    font: &'a FontRef<'f>,
    palette: Vec<[f32; 4]>,
    xf: Vec<Affine>,
    clips: Vec<Clip>,
    layers: Vec<ColorLayer>,
    unsupported: bool,
    /// Path elements outlined so far (clip glyphs and layers), against [`MAX_ELEMENTS`].
    elements: usize,
}

fn affine(t: Transform) -> Affine {
    Affine::new([t.xx, t.yx, t.xy, t.yy, t.dx, t.dy].map(f64::from))
}

impl Painter<'_, '_> {
    fn current(&self) -> Affine {
        self.xf.last().copied().unwrap_or(Affine::IDENTITY)
    }
    fn color(&self, index: u16, alpha: f32) -> LayerColor {
        let a = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
        if index == 0xFFFF {
            return LayerColor::Foreground(a);
        }
        match self.palette.get(usize::from(index)) {
            Some(c) => LayerColor::Rgba([c[0], c[1], c[2], c[3] * a]),
            // A palette index past the palette: the text colour (what renderers usually do).
            None => LayerColor::Foreground(a),
        }
    }
    fn stops(&self, stops: &[skrifa::color::ColorStop]) -> Vec<Stop> {
        let mut v: Vec<Stop> =
            stops.iter().filter(|s| s.offset.is_finite()).map(|s| Stop { offset: s.offset, color: self.color(s.palette_index, s.alpha) }).collect();
        v.sort_by(|a, b| a.offset.total_cmp(&b.offset));
        v
    }
    fn outline(&self, gid: GlyphId) -> Option<BezPath> {
        let g = self.font.outline_glyphs().get(gid)?;
        let mut pen = crate::Pen(BezPath::new());
        g.draw(DrawSettings::unhinted(Size::unscaled(), LocationRef::default()), &mut pen).ok()?;
        Some(pen.0)
    }
}

fn spread(e: Extend) -> Spread {
    match e {
        Extend::Repeat => Spread::Repeat,
        Extend::Reflect => Spread::Reflect,
        _ => Spread::Pad,
    }
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl ColorPainter for Painter<'_, '_> {
    fn push_transform(&mut self, transform: Transform) {
        let t = self.current() * affine(transform);
        self.xf.push(t);
    }
    fn pop_transform(&mut self) {
        if self.xf.len() > 1 {
            self.xf.pop();
        }
    }
    fn push_clip_glyph(&mut self, glyph_id: GlyphId) {
        // Once the glyph can't be drawn, its remaining layers aren't outlined (a COLR v0 glyph may
        // list 65535 of them).
        let path = if self.unsupported { None } else { self.outline(glyph_id) };
        let path = path.map(|p| self.current() * p).unwrap_or_default();
        self.elements = self.elements.saturating_add(path.elements().len());
        if self.elements > MAX_ELEMENTS {
            self.unsupported = true;
        }
        self.clips.push(Clip::Glyph(path));
    }
    fn push_clip_box(&mut self, b: BoundingBox<f32>) {
        let r = Rect::new(f64::from(b.x_min), f64::from(b.y_min), f64::from(b.x_max), f64::from(b.y_max));
        self.clips.push(Clip::Box(self.current() * r.to_path(0.1)));
    }
    fn pop_clip(&mut self) {
        self.clips.pop();
    }
    fn fill(&mut self, brush: Brush<'_>) {
        if self.unsupported {
            return;
        }
        // The area: the innermost clip glyph (a clip box only bounds it); two clip glyphs would
        // need their intersection, which plain outlines cannot carry.
        let glyphs = self.clips.iter().filter(|c| matches!(c, Clip::Glyph(_))).count();
        let area = match (glyphs, self.clips.iter().rev().find(|c| matches!(c, Clip::Glyph(_))), self.clips.last()) {
            (1, Some(Clip::Glyph(p)), _) => p.clone(),
            (0, _, Some(Clip::Box(p))) => p.clone(),
            _ => {
                self.unsupported = true;
                return;
            }
        };
        if self.layers.len() >= MAX_LAYERS {
            self.unsupported = true;
            return;
        }
        let paint_xf = self.current();
        let paint = match brush {
            Brush::Solid { palette_index, alpha } => LayerPaint::Solid(self.color(palette_index, alpha)),
            Brush::LinearGradient { p0, p1, color_stops, extend } => {
                let (p0, p1) = ([f64::from(p0.x), f64::from(p0.y)], [f64::from(p1.x), f64::from(p1.y)]);
                if !finite(&[p0[0], p0[1], p1[0], p1[1]]) || color_stops.is_empty() {
                    self.unsupported = true;
                    return;
                }
                LayerPaint::Linear { p0, p1, stops: self.stops(color_stops), spread: spread(extend) }
            }
            Brush::RadialGradient { c0, r0, c1, r1, color_stops, extend } => {
                let (c0, c1) = ([f64::from(c0.x), f64::from(c0.y)], [f64::from(c1.x), f64::from(c1.y)]);
                let (r0, r1) = (f64::from(r0), f64::from(r1));
                if !finite(&[c0[0], c0[1], c1[0], c1[1], r0, r1]) || color_stops.is_empty() {
                    self.unsupported = true;
                    return;
                }
                LayerPaint::Radial { c0, r0, c1, r1, stops: self.stops(color_stops), spread: spread(extend) }
            }
            Brush::SweepGradient { .. } => {
                self.unsupported = true;
                return;
            }
        };
        if area.elements().is_empty() || !area.bounding_box().is_finite() {
            return;
        }
        // The layers are wound one way: a mirrored clip glyph reverses its contours,
        // and Segoe UI Emoji mixes both directions in most glyphs, so their union (outline,
        // silhouette under the stroke) cancelled to holes where opposite layers overlap (non-zero).
        // A layer's own fill doesn't depend on its direction.
        let area = if area.area() < 0.0 { area.reverse_subpaths() } else { area };
        self.elements = self.elements.saturating_add(area.elements().len());
        if self.elements > MAX_ELEMENTS {
            self.unsupported = true;
            return;
        }
        self.layers.push(ColorLayer { path: area, paint, paint_xf });
    }
    fn push_layer(&mut self, composite_mode: CompositeMode) {
        // Source-over groups paint the same as painting straight onto the glyph.
        if composite_mode != CompositeMode::SrcOver {
            self.unsupported = true;
        }
    }
}

/// The colour of `stops` at gradient position `t` (straight RGBA), interpolated premultiplied.
pub fn stop_color(stops: &[Stop], spread: Spread, t: f64, fg: [f32; 4]) -> [f32; 4] {
    let (Some(first), Some(last)) = (stops.first(), stops.last()) else { return [0.0; 4] };
    let (lo, hi) = (f64::from(first.offset), f64::from(last.offset));
    let span = hi - lo;
    let t = if !t.is_finite() {
        lo
    } else if span <= 1e-9 {
        t
    } else {
        match spread {
            Spread::Pad => t,
            Spread::Repeat => lo + (t - lo).rem_euclid(span),
            Spread::Reflect => {
                let u = (t - lo).rem_euclid(2.0 * span);
                lo + if u > span { 2.0 * span - u } else { u }
            }
        }
    };
    if t <= lo {
        return first.color.resolve(fg);
    }
    if t >= hi {
        return last.color.resolve(fg);
    }
    let k = stops.partition_point(|s| f64::from(s.offset) <= t);
    let (Some(a), Some(b)) = (stops.get(k.saturating_sub(1)), stops.get(k)) else { return last.color.resolve(fg) };
    let w = f64::from(b.offset - a.offset);
    let f = if w > 1e-12 { ((t - f64::from(a.offset)) / w) as f32 } else { 1.0 };
    let (ca, cb) = (a.color.resolve(fg), b.color.resolve(fg));
    let pa = [ca[0] * ca[3], ca[1] * ca[3], ca[2] * ca[3], ca[3]];
    let pb = [cb[0] * cb[3], cb[1] * cb[3], cb[2] * cb[3], cb[3]];
    let p: [f32; 4] = std::array::from_fn(|i| pa[i] + (pb[i] - pa[i]) * f);
    if p[3] <= 1e-6 { [0.0; 4] } else { [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]] }
}

impl LayerPaint {
    /// The gradient position of paint-space point `p` (`None` where a radial gradient is not
    /// defined: nothing is painted there).
    pub fn position(&self, p: [f64; 2]) -> Option<f64> {
        match self {
            LayerPaint::Solid(_) => Some(0.0),
            LayerPaint::Linear { p0, p1, .. } => {
                let d = [p1[0] - p0[0], p1[1] - p0[1]];
                let n = d[0] * d[0] + d[1] * d[1];
                (n > 1e-12).then(|| ((p[0] - p0[0]) * d[0] + (p[1] - p0[1]) * d[1]) / n)
            }
            LayerPaint::Radial { c0, r0, c1, r1, .. } => {
                // The largest t with |p − c(t)| = r(t) ≥ 0, c(t) = c0 + t (c1 − c0), r(t) = r0 + t (r1 − r0).
                let (dc, dr) = ([c1[0] - c0[0], c1[1] - c0[1]], r1 - r0);
                let cd = [p[0] - c0[0], p[1] - c0[1]];
                let a = dc[0] * dc[0] + dc[1] * dc[1] - dr * dr;
                let b = cd[0] * dc[0] + cd[1] * dc[1] + r0 * dr;
                let c = cd[0] * cd[0] + cd[1] * cd[1] - r0 * r0;
                let ok = |t: f64| (r0 + t * dr >= 0.0).then_some(t);
                if a.abs() < 1e-9 {
                    if b.abs() < 1e-12 {
                        return None;
                    }
                    return ok(c / (2.0 * b));
                }
                let disc = b * b - a * c;
                if disc < 0.0 {
                    return None;
                }
                let s = disc.sqrt();
                let (t1, t2) = ((b + s) / a, (b - s) / a);
                ok(t1.max(t2)).or_else(|| ok(t1.min(t2)))
            }
        }
    }

    /// The straight RGBA at paint-space point `p`.
    pub fn color_at(&self, p: [f64; 2], fg: [f32; 4]) -> [f32; 4] {
        match self {
            LayerPaint::Solid(c) => c.resolve(fg),
            LayerPaint::Linear { stops, spread, .. } | LayerPaint::Radial { stops, spread, .. } => match self.position(p) {
                Some(t) => stop_color(stops, *spread, t, fg),
                None => [0.0; 4],
            },
        }
    }
}
