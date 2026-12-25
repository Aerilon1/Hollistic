//! Colour emoji in text layers: "🔥" fills with its colour layers, plain text is
//! drawn as before, the stroke rings the picture and the buffer holds all of it.

use effectcraft_color::Label;
use effectcraft_keyframe::{TextDoc, Value};
use effectcraft_project::build;
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project};
use effectcraft_render::{EvalCtx, Image, text};
use effectcraft_text::fonts;
use effectcraft_time::{FrameRate, Tick};

/// Whether the machine has a colour emoji font for "🔥" (Windows ships Segoe UI Emoji).
fn colour_emoji_font() -> bool {
    fonts::scan_system();
    let inter = fonts::resolve("Inter", "Regular").face;
    let id = fonts::fallback_for('🔥', inter);
    let ok = fonts::face(id).glyph('🔥').is_some_and(|g| effectcraft_text::color_glyphs::color_glyph(id, g).is_some());
    if !ok {
        eprintln!("no colour emoji font installed: nothing to check");
    }
    ok
}

fn project(doc: TextDoc) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(640, 360, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let mut l = build::layer(&mut p, &comp, "Text", LayerSource::Text, (comp.width, comp.height), None);
    if let Some(pr) = l.props.prop_mut("text/sourceText") {
        pr.value = Value::Text(Box::new(doc));
    }
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

/// The text layer drawn at scale 1, and where layer x = 0 falls in the buffer.
fn draw(doc: TextDoc) -> (Image, f64) {
    let (p, cid) = project(doc);
    let comp = p.comp(cid).unwrap();
    let ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
    let l: &Layer = &comp.layers[0];
    let b = text::render(&ctx, l, 1.0);
    (b.img, b.offset[0])
}

/// Straight colour of an opaque-enough pixel.
fn straight(px: [f32; 4]) -> Option<[f32; 3]> {
    (px[3] > 0.6).then(|| [px[0] / px[3], px[1] / px[3], px[2] / px[3]])
}

/// Saturated (not white, grey or black) pixels in columns `x0..x1` of `img`.
fn saturated(img: &Image, x0: usize, x1: usize) -> (usize, usize) {
    let (mut opaque, mut coloured) = (0, 0);
    for (i, px) in img.data.iter().enumerate() {
        let x = i % img.width as usize;
        if x < x0 || x >= x1 {
            continue;
        }
        if let Some(c) = straight(*px) {
            opaque += 1;
            let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
            if hi - lo > 0.25 {
                coloured += 1;
            }
        }
    }
    (opaque, coloured)
}

fn doc(text: &str) -> TextDoc {
    TextDoc { text: text.into(), size: 120.0, ..Default::default() }
}

#[test]
fn a_fire_emoji_title_draws_in_colour() {
    if !colour_emoji_font() {
        return;
    }
    let (img, _) = draw(doc("🔥"));
    let (opaque, coloured) = saturated(&img, 0, img.width as usize);
    assert!(opaque > 500, "the emoji is drawn: {opaque} opaque pixels");
    assert!(coloured * 2 > opaque, "most of it is coloured: {coloured} of {opaque}");
    // Fire is warm: more red than blue over the ink.
    let (mut r, mut b) = (0.0, 0.0);
    for px in &img.data {
        r += px[0];
        b += px[2];
    }
    assert!(r > 1.5 * b, "red {r} blue {b}");
}

/// Plain text keeps its fill colour; a colour emoji between plain letters of the same fill (which
/// are drawn as one merged outline) still draws in colour, and the letters stay white.
#[test]
fn plain_letters_around_an_emoji_keep_their_fill() {
    if !colour_emoji_font() {
        return;
    }
    let (plain, _) = draw(doc("HH"));
    let (opaque, coloured) = saturated(&plain, 0, plain.width as usize);
    assert!(opaque > 500 && coloured == 0, "plain text: {coloured} coloured of {opaque}");
    let (img, x0) = draw(doc("H🔥H"));
    let w = img.width as usize;
    // The first H: the left 50 px of ink; the emoji in the middle.
    let left = x0.max(0.0) as usize;
    let (o, c) = saturated(&img, left, left + 50);
    assert!(o > 100 && c == 0, "the first H stays white: {c} coloured of {o}");
    let (o, c) = saturated(&img, w / 2 - 30, w / 2 + 30);
    assert!(o > 100 && c * 2 > o, "the emoji is coloured: {c} of {o}");
}

/// The stroke rings the colour picture (outside its silhouette); the picture stays whole.
#[test]
fn a_stroked_emoji_keeps_its_colours_inside_the_stroke() {
    if !colour_emoji_font() {
        return;
    }
    let mut d = doc("🔥");
    d.apply_stroke = true;
    d.stroke = [0.0, 0.0, 1.0, 1.0];
    d.stroke_width = 6.0;
    let (img, _) = draw(d);
    let blue = img.data.iter().filter_map(|p| straight(*p)).filter(|c| c[2] > 0.8 && c[0] < 0.2 && c[1] < 0.2).count();
    assert!(blue > 100, "a blue stroke round the glyph: {blue} pixels");
    // The stroke rings the picture from outside: none of it is painted over.
    let (plain, _) = draw(doc("🔥"));
    let warm = |img: &Image| img.data.iter().filter_map(|p| straight(*p)).filter(|c| c[0] - c[2] > 0.3).count();
    let (with, without) = (warm(&img), warm(&plain));
    assert!(with * 100 >= without * 97, "the warm picture stays whole: {with} of {without} pixels");
}

/// The character's fill opacity (and the layer's character opacity) fade the colour layers too.
#[test]
fn fill_alpha_fades_a_colour_emoji() {
    if !colour_emoji_font() {
        return;
    }
    let (full, _) = draw(doc("🔥"));
    let mut d = doc("🔥");
    d.fill = [1.0, 1.0, 1.0, 0.5];
    let (half, _) = draw(d);
    let sum = |img: &Image| img.data.iter().map(|p| f64::from(p[3])).sum::<f64>();
    let k = sum(&half) / sum(&full);
    assert!((k - 0.5).abs() < 0.02, "alpha ratio {k}");
}

/// The layer's buffer holds the whole picture: Segoe UI Emoji draws U+1F508 SPEAKER's colour
/// layers well right of its own outline, which sized the buffer and cut the picture off.
#[test]
fn the_buffer_holds_the_whole_colour_picture() {
    if !colour_emoji_font() {
        return;
    }
    let mut d = doc("\u{1F508}");
    d.apply_stroke = true;
    d.stroke_width = 8.0;
    for d in [doc("\u{1F508}"), d] {
        let (img, _) = draw(d);
        let (w, h) = (img.width as usize, img.height as usize);
        let edge = (0..w).flat_map(|x| [(x, 0), (x, h - 1)]).chain((0..h).flat_map(|y| [(0, y), (w - 1, y)]));
        let touching = edge.filter(|&(x, y)| img.data[y * w + x][3] > 0.01).count();
        assert_eq!(touching, 0, "the picture reaches the buffer's edge ({w}x{h})");
        assert!(img.data.iter().filter(|p| p[3] > 0.6).count() > 500);
    }
}

/// The stroke stays outside the picture even where Segoe UI Emoji's layers are wound both ways
/// (mirrored halves of a face): their union cancelled to holes there, and the stroke band drew
/// lines through the picture.
#[test]
fn a_stroke_never_crosses_the_colour_picture() {
    if !colour_emoji_font() {
        return;
    }
    let buf = |d: TextDoc| {
        let (p, cid) = project(d);
        let comp = p.comp(cid).unwrap();
        let ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
        text::render(&ctx, &comp.layers[0], 1.0)
    };
    for c in ["😀", "👍", "🎉"] {
        let plain = buf(doc(c));
        let mut d = doc(c);
        d.apply_stroke = true;
        d.stroke = [0.0, 0.0, 1.0, 1.0];
        d.stroke_width = 6.0;
        let stroked = buf(d);
        // The same layer point in both buffers (whole-pixel offsets: both are `-x0 + 2`).
        let (dx, dy) = ((stroked.offset[0] - plain.offset[0]).round() as i64, (stroked.offset[1] - plain.offset[1]).round() as i64);
        let (pw, sw, sh) = (plain.img.width as i64, stroked.img.width as i64, stroked.img.height as i64);
        let mut crossed = 0;
        for (i, p) in plain.img.data.iter().enumerate() {
            let (x, y) = (i as i64 % pw + dx, i as i64 / pw + dy);
            if p[3] <= 0.99 || x < 0 || y < 0 || x >= sw || y >= sh {
                continue;
            }
            let q = stroked.img.data[(y * sw + x) as usize];
            if (p[2] - q[2]).abs() > 0.2 {
                crossed += 1;
            }
        }
        assert!(crossed < 20, "{c}: the stroke crosses {crossed} pixels of the picture");
    }
}
