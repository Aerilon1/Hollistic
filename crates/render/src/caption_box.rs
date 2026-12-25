//! The caption box: rounded boxes behind a text layer's letters, drawn from its
//! `layerStyles/captionBox` group (`effectcraft_project::caption_box`).
//!
//! The boxes come from the **laid-out, animated** letters ([`crate::text::text_geom`]): each
//! drawn character gets its em box (its advance across, the font's ascent and descent down), moved
//! by the character's animation, so a rising word drags its pill along. They are grouped per line
//! (`Lines`), all together (`Block`), or the spoken word only (`Word`, and the active word's Box /
//! Underline: the word `activeWord` names, every word when it is negative), padded, and filled as
//! rounded rectangles. Characters that are fully transparent (still to come in a reveal) take no
//! box. Positions are the glyphs' visual ones, so right-to-left and combining scripts are covered
//! as they are drawn.
//!
//! The result is one exterior pass composited **under** the text (and under its other exterior
//! passes); `styles::render` adds it and `styles::pass_modes` names it. GPU compositing uses the
//! same CPU styles, so there is no kernel.

use std::collections::{BTreeMap, HashMap};

use effectcraft_effects::Buf;
use effectcraft_geom::vec2;
use effectcraft_project::caption_box as cb;
use effectcraft_project::{Layer, PropGroup};
use effectcraft_raster::Image;
use effectcraft_text::fonts::{self, FaceId, VMetrics};
use effectcraft_text::layout_doc;
use rayon::prelude::*;

use crate::eval::EvalCtx;
use crate::text::{PlacedGlyph, text_geom};

/// Underline thickness at least, as a fraction of the font size.
const UNDERLINE_MIN: f64 = 0.07;

/// A rounded rectangle in layer space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundRect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub radius: f64,
}

impl RoundRect {
    fn union(a: Option<[f64; 4]>, b: [f64; 4]) -> [f64; 4] {
        match a {
            Some(a) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
            None => b,
        }
    }
    fn around(r: [f64; 4], pad: [f64; 2], radius: f64, offset: [f64; 2]) -> RoundRect {
        let (x0, y0, x1, y1) = (r[0] - pad[0] + offset[0], r[1] - pad[1] + offset[1], r[2] + pad[0] + offset[0], r[3] + pad[1] + offset[1]);
        let most = ((x1 - x0).min(y1 - y0) / 2.0).max(0.0);
        RoundRect { x0, y0, x1, y1, radius: radius.clamp(0.0, most) }
    }
}

/// What a caption box draws at the context time (layer space).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Boxes {
    /// The background boxes (lines, the block or the spoken word's pill), filled with `colour`
    /// (straight, its alpha times the group's Opacity) as one shape: overlaps don't darken.
    pub back: Vec<RoundRect>,
    pub colour: [f32; 4],
    /// The spoken word's Box or Underline, over the background, in `active_colour`.
    pub active: Vec<RoundRect>,
    pub active_colour: [f32; 4],
    /// A box behind each emphasised word, between the background and the active word.
    pub emphasis: Vec<RoundRect>,
    pub emphasis_colour: [f32; 4],
    /// The layer's effect-space origin (not used to place the boxes: the content buffer maps layer space itself).
    pub origin: [f64; 2],
}

/// The layer's caption box group when it draws something: a text layer with switched-on Layer
/// Styles and an enabled `captionBox` whose box or active word isn't None.
fn group<'a>(ctx: &EvalCtx, layer: &'a Layer) -> Option<&'a PropGroup> {
    layer.props.sub("text")?;
    let g = crate::styles::group(layer)?.sub(cb::GROUP).filter(|g| g.enabled)?;
    (ctx.e(layer, g, "kind") != cb::KIND_NONE || ctx.e(layer, g, "activeKind") != cb::ACTIVE_NONE || ctx.f(layer, g, "emphasisMask", 0.0) >= 1.0).then_some(g)
}

/// Whether the layer has a caption box pass (`styles::pass_modes` counts it; [`boxes`] may still
/// be empty, when no letter is showing).
pub fn on(ctx: &EvalCtx, layer: &Layer) -> bool {
    group(ctx, layer).is_some()
}

/// One drawn character's boxes (layer space, animated).
struct Glyph {
    line: usize,
    word: usize,
    size: f64,
    /// Its em box: advance across, ascent to descent.
    em: [f64; 4],
    /// Its piece of an underline.
    under: [f64; 4],
}

fn visible(g: &PlacedGlyph) -> bool {
    g.xf.opacity > 0.0 && ((g.apply_fill && g.fill[3] > 0.0) || (g.stroke_width > 0.0 && g.stroke[3] > 0.0))
}

fn glyphs(ctx: &EvalCtx, layer: &Layer) -> Vec<Glyph> {
    let Some(geom) = text_geom(ctx, layer) else { return vec![] };
    let lay = layout_doc(&geom.doc);
    let mut by_char: HashMap<usize, usize> = HashMap::new();
    for (i, g) in lay.glyphs.iter().enumerate() {
        by_char.entry(g.char_index).or_insert(i);
    }
    let mut metrics: HashMap<(FaceId, u64), VMetrics> = HashMap::new();
    let mut out = Vec::with_capacity(geom.glyphs.len());
    for pg in geom.glyphs.iter().filter(|g| visible(g)) {
        let Some(cg) = by_char.get(&pg.char_index).and_then(|&i| lay.glyphs.get(i)) else { continue };
        let m = *metrics.entry((cg.face, cg.size.to_bits())).or_insert_with(|| fonts::face(cg.face).metrics(cg.size as f32));
        let (asc, desc) = (f64::from(m.ascent), f64::from(m.descent));
        let (upos, uth) = (f64::from(m.underline_pos), f64::from(m.underline_thickness).max(cg.size * UNDERLINE_MIN));
        let (x0, x1, base) = (cg.origin.x, cg.origin.x + cg.advance.max(0.0), cg.origin.y);
        // A point of the static layout → where the animation puts it (`PlacedGlyph::rest`).
        let m2 = pg.m2();
        let rest = pg.rest;
        let bbox = |y0: f64, y1: f64| -> [f64; 4] {
            let mut r = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let q = m2.apply(vec2(x - rest[0], y - rest[1]));
                r = [r[0].min(q.x), r[1].min(q.y), r[2].max(q.x), r[3].max(q.y)];
            }
            r
        };
        let em = bbox(base - asc, base + desc);
        let under = bbox(base + upos, base + upos + uth);
        if em.iter().chain(&under).all(|v| v.is_finite()) {
            out.push(Glyph { line: cg.line_index, word: cg.word_index, size: cg.size, em, under });
        }
    }
    out
}

/// The boxes the layer's caption box draws at the context time (`None`: it has none).
pub fn boxes(ctx: &EvalCtx, layer: &Layer) -> Option<Boxes> {
    let g = group(ctx, layer)?;
    let kind = ctx.e(layer, g, "kind");
    let active = ctx.e(layer, g, "activeKind");
    let mut colour = ctx.color(layer, g, "color");
    colour[3] *= (ctx.f(layer, g, "opacity", 60.0) / 100.0).clamp(0.0, 1.0) as f32;
    let active_colour = ctx.color(layer, g, "activeColor");
    let pad = ctx.f(layer, g, "padding", 0.2).clamp(0.0, 2.0);
    let radius = ctx.f(layer, g, "radius", 0.15).clamp(0.0, 2.0);
    let offset = ctx.v2(layer, g, "offset", [0.0, 0.0]);
    let word = ctx.f(layer, g, "activeWord", 0.0).round();
    let origin = ctx.effect_bounds(layer).1;
    let gs = glyphs(ctx, layer);
    let in_word = |x: &Glyph| word < 0.0 || x.word as f64 == word;
    // A group's box: its letters' union, padded; sizes are fractions of its largest letter.
    let shape = |sel: &mut dyn Iterator<Item = &Glyph>, under: bool| -> Option<RoundRect> {
        let mut r: Option<[f64; 4]> = None;
        let mut size: f64 = 0.0;
        for x in sel {
            r = Some(RoundRect::union(r, if under { x.under } else { x.em }));
            size = size.max(x.size);
        }
        let r = r?;
        let off = [offset[0] * size, offset[1] * size];
        Some(if under {
            // A bar: no padding, round ends.
            RoundRect::around(r, [0.0, 0.0], (r[3] - r[1]) / 2.0, off)
        } else {
            RoundRect::around(r, [pad * size, pad * size], radius * size, off)
        })
    };
    // A pill behind each emphasised word (bit `i` of the mask is word `i`).
    let mask = ctx.f(layer, g, "emphasisMask", 0.0).max(0.0) as u64;
    let mut emphasis_colour = ctx.color(layer, g, "emphasisColor");
    emphasis_colour[3] *= (ctx.f(layer, g, "emphasisOpacity", 60.0) / 100.0).clamp(0.0, 1.0) as f32;
    let (epad, eradius) = (ctx.f(layer, g, "emphasisPadding", 0.2).clamp(0.0, 2.0), ctx.f(layer, g, "emphasisRadius", 0.15).clamp(0.0, 2.0));
    let mut emphasis = vec![];
    if mask != 0 {
        let words: std::collections::BTreeSet<usize> = gs.iter().map(|x| x.word).filter(|w| *w < 52 && mask >> w & 1 == 1).collect();
        for w in words {
            let mut sel = gs.iter().filter(|x| x.word == w);
            let (mut r, mut size): (Option<[f64; 4]>, f64) = (None, 0.0);
            for x in &mut sel {
                r = Some(RoundRect::union(r, x.em));
                size = size.max(x.size);
            }
            if let Some(r) = r {
                emphasis.push(RoundRect::around(r, [epad * size, epad * size], eradius * size, [0.0, 0.0]));
            }
        }
    }
    let mut back = vec![];
    match kind {
        cb::KIND_LINES => {
            let mut lines: BTreeMap<usize, Vec<&Glyph>> = BTreeMap::new();
            for x in &gs {
                lines.entry(x.line).or_default().push(x);
            }
            back.extend(lines.values().filter_map(|v| shape(&mut v.iter().copied(), false)));
        }
        cb::KIND_BLOCK => back.extend(shape(&mut gs.iter(), false)),
        cb::KIND_WORD => back.extend(shape(&mut gs.iter().filter(|x| in_word(x)), false)),
        _ => {}
    }
    let act: Vec<RoundRect> = match active {
        cb::ACTIVE_BOX => shape(&mut gs.iter().filter(|x| in_word(x)), false).into_iter().collect(),
        cb::ACTIVE_UNDERLINE => shape(&mut gs.iter().filter(|x| in_word(x)), true).into_iter().collect(),
        _ => vec![],
    };
    Some(Boxes { back, colour, active: act, active_colour, emphasis, emphasis_colour, origin })
}

impl Boxes {
    /// `r` in `buf`'s pixels: (x0, y0, x1, y1, radius).
    fn px(&self, r: &RoundRect, buf: &Buf) -> [f64; 5] {
        // The content buffer maps layer space (`p × scale + offset`): the boxes were
        // moved by the effect-space origin (half the comp) too, off the text.
        let (x0, y0) = buf.to_px([r.x0, r.y0]);
        let (x1, y1) = buf.to_px([r.x1, r.y1]);
        [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1), r.radius * buf.scale.abs()]
    }

    /// Transparent pixels `buf` needs on each side so every box fits.
    pub fn pad(&self, buf: &Buf) -> f64 {
        let (w, h) = (f64::from(buf.img.width), f64::from(buf.img.height));
        let mut need: f64 = 0.0;
        for r in self.back.iter().chain(&self.emphasis).chain(&self.active) {
            let p = self.px(r, buf);
            need = need.max(-p[0]).max(-p[1]).max(p[2] - w).max(p[3] - h);
        }
        if need > 0.0 { need.ceil() + 1.0 } else { 0.0 }
    }

    /// The boxes as an image the size of `buf` (premultiplied; transparent where there is none).
    pub fn draw(&self, buf: &Buf) -> Image {
        let (w, h) = (buf.img.width as usize, buf.img.height as usize);
        let back = coverage(self.back.iter().map(|r| self.px(r, buf)).collect(), w, h);
        let act = coverage(self.active.iter().map(|r| self.px(r, buf)).collect(), w, h);
        let emp = coverage(self.emphasis.iter().map(|r| self.px(r, buf)).collect(), w, h);
        let mut img = Image::new(w as u32, h as u32);
        let (c, ec, ac) = (self.colour, self.emphasis_colour, self.active_colour);
        img.data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let a = back.get(i).copied().unwrap_or(0.0) * c[3].clamp(0.0, 1.0);
                let e = emp.get(i).copied().unwrap_or(0.0) * ec[3].clamp(0.0, 1.0);
                let b = act.get(i).copied().unwrap_or(0.0) * ac[3].clamp(0.0, 1.0);
                // The emphasised words' boxes over the background, the active word's shape over
                // both (premultiplied "over").
                let ke = 1.0 - e;
                let under = [ec[0] * e + c[0] * a * ke, ec[1] * e + c[1] * a * ke, ec[2] * e + c[2] * a * ke, e + a * ke];
                let k = 1.0 - b;
                *d = [ac[0] * b + under[0] * k, ac[1] * b + under[1] * k, ac[2] * b + under[2] * k, b + under[3] * k];
            }
        });
        img
    }
}

/// Antialiased coverage of the union of rounded rectangles `(x0, y0, x1, y1, radius)` (pixels).
fn coverage(rects: Vec<[f64; 5]>, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    if rects.is_empty() || w == 0 || h == 0 {
        return out;
    }
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let py = y as f64 + 0.5;
        for r in &rects {
            if py < r[1] - 1.0 || py > r[3] + 1.0 {
                continue;
            }
            let (cx, cy) = ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
            let (hx, hy) = ((r[2] - r[0]) / 2.0, (r[3] - r[1]) / 2.0);
            let rad = r[4].clamp(0.0, hx.min(hy).max(0.0));
            let xa = (r[0] - 1.0).floor().max(0.0) as usize;
            let xb = ((r[2] + 1.0).ceil().max(0.0) as usize).min(w);
            for (x, v) in row.iter_mut().enumerate().take(xb).skip(xa) {
                let px = x as f64 + 0.5;
                // Signed distance to the rounded rectangle.
                let qx = (px - cx).abs() - (hx - rad);
                let qy = (py - cy).abs() - (hy - rad);
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                let sd = outside + qx.max(qy).min(0.0) - rad;
                let a = (0.5 - sd).clamp(0.0, 1.0) as f32;
                if a > *v {
                    *v = a;
                }
            }
        }
    });
    out
}

/// The caption box pass for `layer` over `buf` (the padded content buffer): `None` when the layer
/// has no caption box. A layer whose box has nothing to cover gets a transparent pass, so the pass
/// count always matches `styles::pass_modes`.
pub fn draw(ctx: &EvalCtx, layer: &Layer, buf: &Buf) -> Option<Image> {
    boxes(ctx, layer).map(|b| b.draw(buf))
}
