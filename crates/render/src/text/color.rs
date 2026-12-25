//! Colour glyphs (colour emoji) in text layers and captions.
//!
//! A character whose glyph has colour layers ([`effectcraft_text::color_glyphs`]) fills with
//! them instead of the flat fill colour: each layer's outline is filled in order with its solid
//! colour or gradient (palette entry 0xFFFF = the character's fill colour), then the character's
//! opacity, fill alpha, blur and the layer's Inter-Character Blending apply as for a plain
//! fill. The stroke rings the picture's silhouette (the union of its layers), outside it
//! (judgment call: a base glyph of Segoe UI Emoji is a different drawing, up to 14 % of an em off
//! the colour one, and a stroke along every layer's edge would cut through the picture). The
//! glyph's outline (bounds, hit tests, caption boxes) is that union too. Anything the colour
//! reader cannot draw stays a plain outline.

use effectcraft_color::BlendMode;
use effectcraft_geom::{Mat3, Rect, vec2};
use effectcraft_path::FillRule;
use effectcraft_raster::Image;
use effectcraft_text::CharGlyph;
use effectcraft_text::color_glyphs::{self, ColorGlyph};
use effectcraft_text::fonts::FaceId;
use effectcraft_text::kurbo::{self, Affine, Point};

use super::{PlacedGlyph, TextGeom, axis_reach, blit};

/// A placed character's colour glyph: which glyph, and font units → the character's own space
/// (the space of [`PlacedGlyph::local`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorRef {
    pub face: FaceId,
    pub gid: u32,
    pub units: Affine,
}

/// The colour glyph of laid-out character `g` drawn from its own outline (`plain`: not
/// substituted, not redrawn at animated variable-font axes), whose outline was moved by `shift`
/// into character space. `None` for a plain glyph.
pub fn placed(g: &CharGlyph, plain: bool, shift: [f64; 2]) -> Option<ColorRef> {
    if !plain || !g.variations.is_empty() {
        return None;
    }
    color_glyphs::color_glyph(g.face, g.gid)?;
    Some(ColorRef { face: g.face, gid: g.gid, units: Affine::translate((shift[0], shift[1])) * g.outline_xf })
}

fn affine(m: &Mat3) -> Affine {
    let a = &m.0;
    Affine::new([a[0][0], a[1][0], a[0][1], a[1][1], a[0][2], a[1][2]])
}

/// Splits every multi-glyph fill run (glyphs merged into one outline) around its colour glyphs,
/// which are drawn on their own, keeping the painting order.
pub(super) fn split_runs(geom: &TextGeom, runs: Vec<(Vec<usize>, bool)>) -> Vec<(Vec<usize>, bool)> {
    let colour = |gi: usize| geom.glyphs.get(gi).is_some_and(|g| g.color.is_some());
    if !runs.iter().any(|(run, stroke)| !stroke && run.len() > 1 && run.iter().any(|&gi| colour(gi))) {
        return runs;
    }
    let mut out = Vec::with_capacity(runs.len());
    for (run, stroke) in runs {
        if stroke || run.len() < 2 || !run.iter().any(|&gi| colour(gi)) {
            out.push((run, stroke));
            continue;
        }
        let mut plain = vec![];
        for gi in run {
            if colour(gi) {
                if !plain.is_empty() {
                    out.push((std::mem::take(&mut plain), false));
                }
                out.push((vec![gi], false));
            } else {
                plain.push(gi);
            }
        }
        if !plain.is_empty() {
            out.push((plain, false));
        }
    }
    out
}

/// Draws pass `stroke` of glyph `gi` from its colour layers (`to_px` as in `draw_glyphs`): the
/// fill as the layers, the stroke round their silhouette. False when it is not a colour glyph:
/// the caller draws its outline.
pub(super) fn draw(geom: &TextGeom, gi: usize, stroke: bool, img: &mut Image, to_px: &Mat3, s: f64, only: Option<usize>) -> bool {
    let Some(g) = geom.glyphs.get(gi) else { return false };
    let Some(cr) = g.color else { return false };
    let Some(cg) = color_glyphs::color_glyph(cr.face, cr.gid) else { return false };
    let m = if only.is_some() { *to_px } else { *to_px * g.m2() };
    let mode = if only.is_some() { BlendMode::Normal } else { geom.blend };
    let Some((patch, at)) = rasterize(g, &cg, &cr, stroke, &m, s, [img.width, img.height]) else { return true };
    blit(img, &patch, at, mode);
    true
}

/// Pass `stroke` of `g`'s colour layers mapped by `m` (character space → target pixels) into a
/// premultiplied patch over the target `size`, and where the patch goes. `None` when nothing
/// shows.
fn rasterize(g: &PlacedGlyph, cg: &ColorGlyph, cr: &ColorRef, stroke: bool, m: &Mat3, s: f64, size: [u32; 2]) -> Option<(Image, [i64; 2])> {
    let to_px = affine(m) * cr.units;
    let det = to_px.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    // The layers in character space (the stroke width is in that space).
    let local: Vec<kurbo::BezPath> = cg.layers.iter().map(|l| cr.units * l.path.clone()).collect();
    let b = effectcraft_path::bounds(&local)?;
    let blur = [g.xf.blur[0] * s, g.xf.blur[1] * s];
    let [px, py] = if stroke { axis_reach(m, g.stroke_width) } else { [0.0; 2] };
    let pad = 2.0 + blur[0].max(blur[1]) * 1.5;
    let r = m.map_rect(&Rect::new(b.x0, b.y0, b.x1, b.y1));
    let rect = [
        ((r.x0 - px - pad).floor() as i64).max(0),
        ((r.y0 - py - pad).floor() as i64).max(0),
        ((r.x1 + px + pad).ceil() as i64).min(i64::from(size[0])),
        ((r.y1 + py + pad).ceil() as i64).min(i64::from(size[1])),
    ];
    if rect[2] <= rect[0] || rect[3] <= rect[1] {
        return None;
    }
    let (w, h) = ((rect[2] - rect[0]) as u32, (rect[3] - rect[1]) as u32);
    let mm = Mat3::translate(vec2(-rect[0] as f64, -rect[1] as f64)) * *m;
    let op = (g.xf.opacity / 100.0).clamp(0.0, 1.0) as f32;
    let mut img = Image::new(w, h);
    if stroke {
        // The band round the picture's silhouette (its layers' union), as far out as a plain
        // glyph's stroke reaches; the picture itself stays whole. Every layer's own edge would
        // cut lines through it.
        let outer = super::grown_coverage(&local, &mm, w, h, g.stroke_width / 2.0);
        let inner = effectcraft_path::fill_coverage(&local, &mm, w, h, FillRule::NonZero);
        let a = g.stroke[3] * op;
        for ((p, o), i) in img.data.iter_mut().zip(&outer.data).zip(&inner.data) {
            let k = (o - i).max(0.0) * a;
            if k > 0.0 {
                *p = [g.stroke[0] * k, g.stroke[1] * k, g.stroke[2] * k, k];
            }
        }
    } else {
        // The character's fill colour stands in for palette entry 0xFFFF; its alpha (fill
        // opacity) and the character's opacity apply to every layer.
        let fg = [g.fill[0], g.fill[1], g.fill[2], 1.0];
        let k = (g.fill[3] * op).max(0.0);
        for (layer, path) in cg.layers.iter().zip(&local) {
            let cov = effectcraft_path::fill_coverage(std::slice::from_ref(path), &mm, w, h, FillRule::NonZero);
            let solid = match &layer.paint {
                color_glyphs::LayerPaint::Solid(c) => Some(c.resolve(fg)),
                _ => None,
            };
            // Target pixel → paint space (gradients).
            let inv = (to_px * layer.paint_xf).inverse();
            for (i, (p, &c)) in img.data.iter_mut().zip(&cov.data).enumerate() {
                if c <= 0.0 {
                    continue;
                }
                let col = match solid {
                    Some(col) => col,
                    None => {
                        let (x, y) = ((i as u32 % w) as f64 + 0.5 + rect[0] as f64, (i as u32 / w) as f64 + 0.5 + rect[1] as f64);
                        let q = inv * Point::new(x, y);
                        layer.paint.color_at([q.x, q.y], fg)
                    }
                };
                let a = col[3] * c;
                if a <= 0.0 {
                    continue;
                }
                for ch in 0..3 {
                    p[ch] = col[ch] * a + p[ch] * (1.0 - a);
                }
                p[3] = a + p[3] * (1.0 - a);
            }
        }
        if k < 1.0 {
            for p in &mut img.data {
                *p = p.map(|v| v * k);
            }
        }
    }
    if blur[0] > 0.05 || blur[1] > 0.05 {
        img = effectcraft_raster::gaussian_blur(&img, blur[0] / 2.0, blur[1] / 2.0, false);
    }
    Some((img, [rect[0], rect[1]]))
}
