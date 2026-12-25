//! Colour glyphs: the colour emoji font is the fallback for emoji, its COLR layers
//! are read with their CPAL colours, and gradients evaluate along their geometry.

use effectcraft_text::color_glyphs::{self, LayerColor, LayerPaint, Spread, Stop};
use effectcraft_text::fonts;

/// The face the fallback gives "🔥" in Inter text and that face's glyph, when the machine has a
/// colour emoji font (Windows ships Segoe UI Emoji); `None` elsewhere (the test then has nothing
/// to check).
fn fire() -> Option<(fonts::FaceId, u32)> {
    fonts::scan_system();
    let inter = fonts::resolve("Inter", "Regular").face;
    let colour_font =
        ["Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji"].iter().any(|f| fonts::families().iter().any(|(n, _)| n.eq_ignore_ascii_case(f)));
    if !colour_font {
        eprintln!("no colour emoji font installed: nothing to check");
        return None;
    }
    let id = fonts::fallback_for('🔥', inter);
    let gid = fonts::face(id).glyph('🔥')?;
    Some((id, gid))
}

/// An installed icon font that maps U+1F525 to a flat icon can come before the colour emoji font
/// in the scan (it did on the user's machine): emoji now look in the colour emoji families first.
#[test]
fn emoji_fall_back_to_the_colour_emoji_font() {
    let Some((id, _)) = fire() else { return };
    let family = fonts::face(id).info.family.clone();
    assert!(["Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji"].iter().any(|f| family.eq_ignore_ascii_case(f)), "🔥 → {family}");
    // Plain characters keep their face.
    let inter = fonts::resolve("Inter", "Regular").face;
    assert_eq!(fonts::fallback_for('A', inter), inter);
}

#[test]
fn the_fire_emoji_has_coloured_layers() {
    let Some((id, gid)) = fire() else { return };
    let g = color_glyphs::color_glyph(id, gid).expect("🔥 is a colour glyph");
    assert!(g.layers.len() > 3, "{} layers", g.layers.len());
    // Some layer paints a saturated colour (fire is orange / red, not the text colour).
    let white = [1.0, 1.0, 1.0, 1.0];
    let saturated = g.layers.iter().any(|l| {
        let b = kurbo::Shape::bounding_box(&l.path);
        let c = l.paint.color_at(paint_point(l, [(b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0]), white);
        c[3] > 0.2 && c[0] - c[2] > 0.3
    });
    assert!(saturated, "no orange layer");
    // A colour glyph read twice is the cached one.
    assert!(std::sync::Arc::ptr_eq(&g, &color_glyphs::color_glyph(id, gid).unwrap()));
}

/// Font units → the layer's paint space.
fn paint_point(l: &color_glyphs::ColorLayer, p: [f64; 2]) -> [f64; 2] {
    let q = l.paint_xf.inverse() * kurbo::Point::new(p[0], p[1]);
    [q.x, q.y]
}

/// COLR v1 (Segoe UI Emoji is): a gradient layer's two ends differ in colour.
#[test]
fn a_gradient_layer_changes_colour_along_it() {
    let Some((id, gid)) = fire() else { return };
    let g = color_glyphs::color_glyph(id, gid).unwrap();
    // Windows 10's Segoe UI Emoji is COLR v0: flat layers only.
    if g.layers.iter().all(|l| matches!(l.paint, LayerPaint::Solid(_))) {
        eprintln!("this machine's colour emoji font has no gradients: nothing to check");
        return;
    }
    let white = [1.0; 4];
    let differs = g.layers.iter().any(|l| match &l.paint {
        LayerPaint::Linear { p0, p1, .. } => l.paint.color_at(*p0, white) != l.paint.color_at(*p1, white),
        LayerPaint::Radial { c0, c1, r0, r1, .. } => {
            let a = l.paint.color_at([c0[0] + r0, c0[1]], white);
            let b = l.paint.color_at([c1[0] + r1, c1[1]], white);
            a != b
        }
        LayerPaint::Solid(_) => false,
    });
    assert!(differs, "no gradient layer with two different ends");
}

#[test]
fn the_plain_glyphs_of_a_text_font_have_no_colour_layers() {
    let inter = fonts::resolve("Inter", "Regular").face;
    let gid = fonts::face(inter).glyph('A').unwrap();
    assert!(color_glyphs::color_glyph(inter, gid).is_none());
}

fn rgba(c: [f32; 4]) -> LayerColor {
    LayerColor::Rgba(c)
}

#[test]
fn linear_and_radial_gradients_follow_their_geometry() {
    let stops = vec![Stop { offset: 0.0, color: rgba([1.0, 0.0, 0.0, 1.0]) }, Stop { offset: 1.0, color: rgba([0.0, 0.0, 1.0, 1.0]) }];
    let fg = [1.0; 4];
    let lin = LayerPaint::Linear { p0: [0.0, 0.0], p1: [10.0, 0.0], stops: stops.clone(), spread: Spread::Pad };
    assert_eq!(lin.color_at([0.0, 5.0], fg), [1.0, 0.0, 0.0, 1.0], "constant across the gradient");
    assert_eq!(lin.color_at([10.0, -3.0], fg), [0.0, 0.0, 1.0, 1.0]);
    let mid = lin.color_at([5.0, 0.0], fg);
    assert!((mid[0] - 0.5).abs() < 1e-6 && (mid[2] - 0.5).abs() < 1e-6, "{mid:?}");
    assert_eq!(lin.color_at([20.0, 0.0], fg), [0.0, 0.0, 1.0, 1.0], "pad keeps the end colour");
    let rep = LayerPaint::Linear { p0: [0.0, 0.0], p1: [10.0, 0.0], stops: stops.clone(), spread: Spread::Repeat };
    assert_eq!(rep.position([12.5, 0.0]).map(|t| (t * 100.0).round()), Some(125.0));
    let r = rep.color_at([12.5, 0.0], fg);
    assert!((r[0] - 0.75).abs() < 1e-5, "repeat starts over: {r:?}");
    let refl = LayerPaint::Linear { p0: [0.0, 0.0], p1: [10.0, 0.0], stops: stops.clone(), spread: Spread::Reflect };
    let r = refl.color_at([12.5, 0.0], fg);
    assert!((r[0] - 0.25).abs() < 1e-5, "reflect comes back: {r:?}");
    // Concentric radial: by distance from the centre.
    let rad = LayerPaint::Radial { c0: [0.0, 0.0], r0: 0.0, c1: [0.0, 0.0], r1: 10.0, stops: stops.clone(), spread: Spread::Pad };
    assert_eq!(rad.color_at([0.0, 0.0], fg), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(rad.color_at([0.0, -10.0], fg), [0.0, 0.0, 1.0, 1.0]);
    let q = rad.color_at([3.0, 4.0], fg);
    assert!((q[0] - 0.5).abs() < 1e-6, "{q:?}");
    // Two-point conical: a circle growing to the right; left of the start circle nothing.
    let cone = LayerPaint::Radial { c0: [0.0, 0.0], r0: 1.0, c1: [10.0, 0.0], r1: 5.0, stops, spread: Spread::Pad };
    assert!(cone.position([10.0, 0.0]).is_some_and(|t| (t - 1.0).abs() < 1e-9 || t > 1.0));
    assert!(cone.position([-50.0, 0.0]).is_none(), "outside every circle of the cone");
}

#[test]
fn stops_interpolate_premultiplied_and_the_text_colour_stands_in_for_0xffff() {
    // A transparent stop of another colour doesn't tint the way to an opaque one.
    let stops = vec![Stop { offset: 0.0, color: rgba([0.0, 1.0, 0.0, 0.0]) }, Stop { offset: 1.0, color: rgba([1.0, 0.0, 0.0, 1.0]) }];
    let c = color_glyphs::stop_color(&stops, Spread::Pad, 0.5, [1.0; 4]);
    assert!((c[0] - 1.0).abs() < 1e-6 && c[1].abs() < 1e-6 && (c[3] - 0.5).abs() < 1e-6, "{c:?}");
    let fg = LayerColor::Foreground(0.5);
    assert_eq!(fg.resolve([0.2, 0.4, 0.6, 1.0]), [0.2, 0.4, 0.6, 0.5]);
    // Unsorted or empty stop lists don't panic.
    assert_eq!(color_glyphs::stop_color(&[], Spread::Pad, 0.5, [1.0; 4]), [0.0; 4]);
    let one = [Stop { offset: 0.3, color: rgba([0.1, 0.2, 0.3, 1.0]) }];
    assert_eq!(color_glyphs::stop_color(&one, Spread::Repeat, 7.0, [1.0; 4]), [0.1, 0.2, 0.3, 1.0]);
    assert_eq!(color_glyphs::stop_color(&one, Spread::Reflect, f64::NAN, [1.0; 4]), [0.1, 0.2, 0.3, 1.0]);
}

/// Segoe UI Emoji's own outline of a glyph is a different drawing from its colour layers (U+1F508
/// SPEAKER: about 280 units of a 2048 em apart): the laid-out outline (bounds, the layer's buffer,
/// caption boxes) is the colour layers' union, so the picture isn't cut off.
#[test]
fn a_colour_glyphs_outline_is_its_layers_union() {
    let Some((id, _)) = fire() else { return };
    let f = fonts::face(id);
    let Some(gid) = f.glyph('\u{1F508}') else { return };
    let Some(cg) = color_glyphs::color_glyph(id, gid) else { return };
    let style = effectcraft_text::TextStyle { family: f.info.family.clone(), style: f.info.style.clone(), size: 100.0, ..Default::default() };
    let lay = effectcraft_text::layout_text("\u{1F508}", &style, &Default::default());
    let g = lay.glyphs.first().unwrap();
    let got = kurbo::Shape::bounding_box(&effectcraft_text::glyph_outline(g));
    let want = kurbo::Shape::bounding_box(&(effectcraft_text::glyph_affine(g) * cg.union_outline()));
    for (a, b) in [(got.x0, want.x0), (got.y0, want.y0), (got.x1, want.x1), (got.y1, want.y1)] {
        assert!((a - b).abs() < 1e-6, "outline {got:?}, colour layers {want:?}");
    }
}

// --- Hostile COLR tables: any installed font is read, so a malformed, truncated,
// cyclic or exponentially shared paint graph must end quickly with "no colour glyph". ---

/// A font file holding only `tables` (tag-sorted; no outlines, so every clip glyph is empty).
fn font_with(mut tables: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|t| t.0);
    let n = tables.len() as u16;
    let mut out = vec![0, 1, 0, 0];
    for v in [n, 16, 0, 0] {
        out.extend(v.to_be_bytes());
    }
    let mut at = 12 + 16 * tables.len();
    let mut body = vec![];
    for (tag, data) in &tables {
        out.extend(tag);
        out.extend(0u32.to_be_bytes());
        out.extend((at as u32).to_be_bytes());
        out.extend((data.len() as u32).to_be_bytes());
        let mut d = data.clone();
        d.resize(data.len().div_ceil(4) * 4, 0);
        at += d.len();
        body.extend(d);
    }
    out.extend(body);
    out
}

/// A COLR v1 table: glyph 1's root paint is `paints[0]`; `layers` index into `paints`; a paint's
/// child offsets are filled in by `link` (paint index → its children's paint indices).
struct Colr {
    paints: Vec<Vec<u8>>,
    /// (paint index, byte position of its Offset24, child paint index)
    links: Vec<(usize, usize, usize)>,
    layers: Vec<usize>,
}

impl Colr {
    fn bytes(&self) -> Vec<u8> {
        let header = 34usize;
        let bgl = header;
        let ll = bgl + 10;
        let pool = ll + 4 + 4 * self.layers.len();
        let mut pos = vec![];
        let mut at = pool;
        for p in &self.paints {
            pos.push(at);
            at += p.len();
        }
        let mut out = vec![];
        out.extend(1u16.to_be_bytes()); // version
        out.extend(0u16.to_be_bytes());
        out.extend(0u32.to_be_bytes());
        out.extend(0u32.to_be_bytes());
        out.extend(0u16.to_be_bytes());
        out.extend((bgl as u32).to_be_bytes());
        out.extend((ll as u32).to_be_bytes());
        for _ in 0..3 {
            out.extend(0u32.to_be_bytes());
        }
        out.extend(1u32.to_be_bytes()); // one base glyph: glyph 1 → paints[0]
        out.extend(1u16.to_be_bytes());
        out.extend(((pos[0] - bgl) as u32).to_be_bytes());
        out.extend((self.layers.len() as u32).to_be_bytes());
        for &l in &self.layers {
            out.extend(((pos[l] - ll) as u32).to_be_bytes());
        }
        let mut paints = self.paints.clone();
        for &(p, at, child) in &self.links {
            let rel = (pos[child] - pos[p]) as u32;
            paints[p][at..at + 3].copy_from_slice(&rel.to_be_bytes()[1..]);
        }
        for p in paints {
            out.extend(p);
        }
        out
    }
}

fn colr_layers(num: u8, first: u32) -> Vec<u8> {
    let mut v = vec![1, num];
    v.extend(first.to_be_bytes());
    v
}
fn solid(palette: u16) -> Vec<u8> {
    let mut v = vec![2];
    v.extend(palette.to_be_bytes());
    v.extend(0x4000u16.to_be_bytes());
    v
}
/// PaintGlyph of glyph 1; its child offset at byte 1.
fn paint_glyph() -> Vec<u8> {
    vec![10, 0, 0, 0, 0, 1]
}
fn colr_glyph(gid: u16) -> Vec<u8> {
    let mut v = vec![11];
    v.extend(gid.to_be_bytes());
    v
}
fn cpal() -> Vec<u8> {
    // version 0, 1 entry, 1 palette, 1 record, records at 14, palette 0 starts at record 0: red.
    let mut v = vec![];
    for x in [0u16, 1, 1, 1] {
        v.extend(x.to_be_bytes());
    }
    v.extend(14u32.to_be_bytes());
    v.extend(0u16.to_be_bytes());
    v.extend([0, 0, 255, 255]);
    v
}

/// Reads glyphs 0..4 of a font with `colr` on another thread; fails if that takes over 20 s.
fn read_in_time(colr: Vec<u8>, what: &str) -> Vec<bool> {
    let data = font_with(vec![(*b"COLR", colr), (*b"CPAL", cpal())]);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let Ok(font) = skrifa::FontRef::new(&data) else {
            let _ = tx.send(vec![]);
            return;
        };
        let _ = tx.send((0..4).map(|g| color_glyphs::read_color_glyph(&font, g).is_some()).collect());
    });
    rx.recv_timeout(std::time::Duration::from_secs(20)).unwrap_or_else(|_| panic!("{what}: reading the colour glyph did not end"))
}

/// Layers 2k and 2k + 1 both point at level k + 1: a traversal reaches the last level 2^59 times.
#[test]
fn a_shared_paint_graph_ends_quickly() {
    let levels = 60;
    let mut paints = vec![colr_layers(2, 0)];
    let mut layers = vec![];
    for k in 0..levels {
        paints.push(if k + 1 < levels { colr_layers(2, 2 * (k as u32 + 1)) } else { solid(0) });
        layers.extend([k + 1, k + 1]);
    }
    let colr = Colr { paints, links: vec![], layers };
    assert_eq!(read_in_time(colr.bytes(), "shared layers"), [false; 4]);
}

/// A chain of clip glyphs: skrifa tries each one's fill-glyph shortcut first, so it walks the
/// rest of the chain twice per link.
#[test]
fn a_chain_of_clip_glyphs_ends_quickly() {
    let n = 60;
    let mut paints: Vec<Vec<u8>> = (0..n).map(|_| paint_glyph()).collect();
    paints.push(solid(0));
    let links = (0..n).map(|i| (i, 1, i + 1)).collect();
    let colr = Colr { paints, links, layers: vec![] };
    assert_eq!(read_in_time(colr.bytes(), "clip glyph chain"), [false; 4]);
}

/// Glyph 1 paints glyph 1 (a cycle), or a layer list claims more layers than it holds.
#[test]
fn cyclic_and_overlong_paint_graphs_are_no_colour_glyph() {
    let cycle = Colr { paints: vec![colr_glyph(1)], links: vec![], layers: vec![] };
    assert_eq!(read_in_time(cycle.bytes(), "cycle"), [false; 4]);
    let wide = Colr { paints: vec![colr_layers(255, 0), solid(0)], links: vec![], layers: vec![1] };
    assert_eq!(read_in_time(wide.bytes(), "255 layers of 1"), [false; 4]);
    let missing = Colr { paints: vec![colr_glyph(7)], links: vec![], layers: vec![] };
    assert_eq!(read_in_time(missing.bytes(), "missing base glyph"), [false; 4]);
}

/// Every truncation of a small valid table (and a palette index past the palette) reads without a
/// panic.
#[test]
fn truncated_colr_tables_dont_panic() {
    let colr = Colr { paints: vec![colr_layers(2, 0), paint_glyph(), solid(0), solid(0xFFFE)], links: vec![(1, 1, 2)], layers: vec![1, 3] }.bytes();
    for len in 0..=colr.len() {
        read_in_time(colr[..len].to_vec(), "truncated");
    }
}

/// Segoe UI Emoji winds most glyphs' layers both ways (mirrored clip glyphs): the layers come out
/// wound one way, so their union (the outline, the silhouette under a stroke) has no holes where
/// opposite layers overlap (2842 of its 3416 colour glyphs were mixed).
#[test]
fn a_colour_glyphs_layers_wind_one_way() {
    let Some((id, _)) = fire() else { return };
    let f = fonts::face(id);
    let mut checked = 0;
    for c in ['😀', '👍', '🔥', '🎉', '🙂', '🚗'] {
        let Some(cg) = f.glyph(c).and_then(|g| color_glyphs::color_glyph(id, g)) else { continue };
        checked += 1;
        let areas: Vec<f64> = cg.layers.iter().map(|l| kurbo::Shape::area(&l.path)).collect();
        assert!(areas.iter().all(|a| *a >= 0.0), "{c}: layer areas {areas:?}");
    }
    assert!(checked > 0);
}
