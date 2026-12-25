//! The caption box: boxes from the laid-out, animated glyphs (`caption_box`), one
//! exterior pass under the text, and a project whose box group the renderer doesn't know draws as
//! if it had none.

use effectcraft_color::Label;
use effectcraft_effects::Buf;
use effectcraft_keyframe::text_doc::Direction;
use effectcraft_keyframe::{Interp, Keyframe, TextDoc, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::caption_box as cb;
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project, PropGroup};
use effectcraft_raster::Image;
use effectcraft_text::{fonts, layout_doc};
use effectcraft_time::{FrameRate, Tick};
use kurbo::Shape;

use crate::caption_box::{self, Boxes, RoundRect};
use crate::eval::EvalCtx;
use crate::render_frame;
use crate::text::text_geom;

const SIZE: f64 = 30.0;

fn setup() -> (Project, ItemId, Comp) {
    let mut p = Project::default();
    let comp = Comp::new(400, 200, FrameRate::FPS_30, Tick::from_seconds_f64(4.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    (p, cid, comp)
}

fn doc(text: &str) -> TextDoc {
    TextDoc { text: text.into(), size: SIZE, ..Default::default() }
}

fn text_layer(p: &mut Project, comp: &Comp, d: TextDoc) -> Layer {
    let mut l = build::layer(p, comp, "Text", LayerSource::Text, (comp.width, comp.height), None);
    l.props.prop_mut("text/sourceText").unwrap().value = Value::Text(Box::new(d));
    l
}

/// The layer's caption box, set by `f`.
fn with_box(p: &mut Project, l: &mut Layer, f: impl FnOnce(&mut PropGroup)) {
    let mut next = p.next_id;
    let g = cb::ensure(l, &mut Ids(&mut next)).unwrap();
    f(g);
    p.next_id = next;
}

fn set(g: &mut PropGroup, m: &str, v: Value) {
    g.get_mut(m).unwrap_or_else(|| panic!("no {m}")).value = v;
}

fn hold(t: f64, v: f64) -> Keyframe {
    let mut k = Keyframe::new(Tick::from_seconds_f64(t), Value::Scalar(v));
    k.in_interp = Interp::Hold;
    k.out_interp = Interp::Hold;
    k
}

/// A scene: one text layer with `d`, its caption box set by `f`.
fn scene(d: TextDoc, f: impl FnOnce(&mut PropGroup)) -> (Project, ItemId) {
    let (mut p, cid, comp) = setup();
    let mut l = text_layer(&mut p, &comp, d);
    with_box(&mut p, &mut l, f);
    p.comp_mut(cid).unwrap().layers = vec![l].into();
    (p, cid)
}

fn ctx(p: &Project, cid: ItemId, t: f64) -> EvalCtx<'_> {
    EvalCtx::new(p, cid, p.comp(cid).unwrap(), Tick::from_seconds_f64(t))
}

fn boxes(p: &Project, cid: ItemId, t: f64) -> Boxes {
    let c = ctx(p, cid, t);
    caption_box::boxes(&c, &p.comp(cid).unwrap().layers[0]).expect("a caption box")
}

/// Ink bounds (layer space, animated) of the drawn glyphs whose character is in `word` (layout
/// word index) or on `line`.
fn ink(p: &Project, cid: ItemId, t: f64, keep: impl Fn(usize, usize) -> bool) -> Vec<[f64; 4]> {
    let c = ctx(p, cid, t);
    let l = &p.comp(cid).unwrap().layers[0];
    let geom = text_geom(&c, l).unwrap();
    let lay = layout_doc(&geom.doc);
    geom.glyphs
        .iter()
        .filter(|g| lay.glyphs.iter().find(|cg| cg.char_index == g.char_index).is_some_and(|cg| keep(cg.word_index, cg.line_index)))
        .map(|g| {
            let r = g.path().bounding_box();
            [r.x0, r.y0, r.x1, r.y1]
        })
        .collect()
}

fn encloses(r: &RoundRect, b: [f64; 4]) -> bool {
    r.x0 <= b[0] + 0.5 && r.y0 <= b[1] + 0.5 && r.x1 >= b[2] - 0.5 && r.y1 >= b[3] - 0.5
}

fn centre_x(b: [f64; 4]) -> f64 {
    (b[0] + b[2]) / 2.0
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 0.5
}

/// Each line's box is its letters' em boxes (first origin to last advance, ascent to descent)
/// grown by the padding, and it encloses every letter's ink; drawn, it fills inside and leaves
/// the outside clear, and a full render shows it under the text.
#[test]
fn line_box_encloses_its_glyphs() {
    let red = [1.0, 0.0, 0.0, 1.0];
    let (p, cid) = scene(doc("AB CD\nEF GH"), |g| {
        set(g, "kind", Value::Enum(cb::KIND_LINES));
        set(g, "color", Value::Color(red));
        set(g, "opacity", Value::Scalar(50.0));
        set(g, "padding", Value::Scalar(0.2));
        set(g, "radius", Value::Scalar(0.1));
    });
    let b = boxes(&p, cid, 0.0);
    assert_eq!(b.back.len(), 2, "{b:?}");
    assert!(b.active.is_empty());
    assert_eq!(b.colour, [1.0, 0.0, 0.0, 0.5], "colour alpha × opacity");
    let lay = layout_doc(&doc("AB CD\nEF GH"));
    let pad = 0.2 * SIZE;
    for (li, r) in b.back.iter().enumerate() {
        let gs: Vec<_> = lay.glyphs.iter().filter(|g| g.line_index == li && !g.is_space).collect();
        let m = fonts::face(gs[0].face).metrics(SIZE as f32);
        let x0 = gs.iter().map(|g| g.origin.x).fold(f64::INFINITY, f64::min) - pad;
        let x1 = gs.iter().map(|g| g.origin.x + g.advance).fold(f64::NEG_INFINITY, f64::max) + pad;
        let base = gs[0].origin.y;
        let (y0, y1) = (base - f64::from(m.ascent) - pad, base + f64::from(m.descent) + pad);
        assert!(near(r.x0, x0) && near(r.x1, x1) && near(r.y0, y0) && near(r.y1, y1), "line {li}: {r:?} vs {:?}", [x0, y0, x1, y1]);
        assert!((r.radius - 0.1 * SIZE).abs() < 1e-6);
        for g in ink(&p, cid, 0.0, |_, line| line == li) {
            assert!(encloses(r, g), "line {li}: {r:?} doesn't enclose {g:?}");
        }
    }
    assert!(b.back[1].y0 > b.back[0].y0, "line 2 below line 1");
    // Drawn into a buffer whose pixel = layer point + 100.
    let buf = Buf { img: Image::new(400, 300), offset: [100.0, 100.0], scale: 1.0, draw_scale: 1.0 };
    let img = b.draw(&buf);
    let px = |x: f64, y: f64| img.data[(y as usize) * 400 + x as usize];
    let r = b.back[0];
    let inside = px((r.x0 + r.x1) / 2.0 + 100.0, (r.y0 + r.y1) / 2.0 + 100.0);
    assert!((inside[3] - 0.5).abs() < 1e-3 && (inside[0] - 0.5).abs() < 1e-3 && inside[1] == 0.0, "{inside:?}");
    assert_eq!(px(r.x0 + 100.0 - 3.0, (r.y0 + r.y1) / 2.0 + 100.0)[3], 0.0, "outside the box");
    assert_eq!(px(5.0, 5.0)[3], 0.0);
    // A buffer that doesn't reach the box asks for room.
    let tight = Buf { img: Image::new(10, 10), offset: [100.0, 100.0], scale: 1.0, draw_scale: 1.0 };
    assert!(b.pad(&tight) > 0.0);
    assert_eq!(b.pad(&buf), 0.0);
    // Rendered: red under the white letters; none without the box.
    let reddish = |img: &Image| img.data.iter().filter(|c| c[0] > c[1] + 0.2).count();
    let with = render_frame(&p, cid, Tick::ZERO, 1.0);
    assert!(reddish(&with) > 100, "the box shows: {}", reddish(&with));
    let mut plain = p.clone();
    cb::remove(&mut plain.comp_mut(cid).unwrap().layers[0]);
    assert_eq!(reddish(&render_frame(&plain, cid, Tick::ZERO, 1.0)), 0);
}

/// The pill covers the word `activeWord` holds at each time, and only it; the active word's Box
/// is the same shape in the active colour, its Underline a bar under it.
#[test]
fn pill_follows_the_keyed_word() {
    let (mut p, cid) = scene(doc("ONE TWO THREE FOUR"), |g| {
        set(g, "kind", Value::Enum(cb::KIND_WORD));
        g.get_mut("activeWord").unwrap().keys = vec![hold(0.0, 0.0), hold(1.0, 1.0), hold(2.0, 2.0)];
    });
    for (t, word) in [(0.5, 0usize), (1.5, 1), (2.5, 2), (3.5, 2)] {
        let b = boxes(&p, cid, t);
        assert_eq!(b.back.len(), 1, "t {t}");
        let pill = b.back[0];
        let mine = ink(&p, cid, t, |w, _| w == word);
        assert!(!mine.is_empty());
        assert!(mine.iter().all(|g| encloses(&pill, *g)), "t {t}: word {word}: {pill:?} vs {mine:?}");
        for other in ink(&p, cid, t, |w, _| w != word) {
            let cx = centre_x(other);
            assert!(cx < pill.x0 || cx > pill.x1, "t {t}: the pill {pill:?} covers another word's letter at {cx}");
        }
    }
    // The active word's Box: the same shape over no background.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    let g = l.props.group_mut("layerStyles/captionBox").unwrap();
    set(g, "kind", Value::Enum(cb::KIND_NONE));
    set(g, "activeKind", Value::Enum(cb::ACTIVE_BOX));
    set(g, "activeColor", Value::Color([0.0, 1.0, 0.0, 1.0]));
    let b = boxes(&p, cid, 1.5);
    assert!(b.back.is_empty());
    assert_eq!(b.active.len(), 1);
    assert_eq!(b.active_colour, [0.0, 1.0, 0.0, 1.0]);
    assert!(ink(&p, cid, 1.5, |w, _| w == 1).iter().all(|g| encloses(&b.active[0], *g)));
    // Underline: a bar below the word's baseline, as wide as its letters.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    set(l.props.group_mut("layerStyles/captionBox").unwrap(), "activeKind", Value::Enum(cb::ACTIVE_UNDERLINE));
    let u = boxes(&p, cid, 1.5).active[0];
    let lay = layout_doc(&doc("ONE TWO THREE FOUR"));
    let two: Vec<_> = lay.glyphs.iter().filter(|g| g.word_index == 1 && !g.is_space).collect();
    let base = two[0].origin.y;
    assert!(u.y0 >= base - 0.5 && u.y1 - u.y0 >= 0.06 * SIZE && u.y1 - u.y0 < 0.3 * SIZE, "{u:?} (baseline {base})");
    assert!(near(u.x0, two[0].origin.x) && near(u.x1, two.last().map(|g| g.origin.x + g.advance).unwrap()), "{u:?}");
    assert!((u.radius - (u.y1 - u.y0) / 2.0).abs() < 1e-6, "round ends");
}

/// The pill is built from the animated letters: a word animated upward (a Rise word-in's
/// position) takes its pill with it, and a scaled word's pill grows.
#[test]
fn pill_moves_with_an_animated_word() {
    let make = |offset: Option<[f64; 3]>| {
        let (mut p, cid, comp) = setup();
        let mut l = text_layer(&mut p, &comp, doc("ONE TWO THREE"));
        with_box(&mut p, &mut l, |g| {
            set(g, "kind", Value::Enum(cb::KIND_WORD));
            set(g, "activeWord", Value::Scalar(1.0));
        });
        if let Some(o) = offset {
            let mut next = p.next_id;
            let mut ids = Ids(&mut next);
            let props = build::text_anim_props(&mut ids, "position", false);
            let g = build::text_animator(&mut ids, "Animator", props);
            p.next_id = next;
            l.props.group_mut("text/animators").unwrap().children.push(g.into());
            l.props.prop_mut("text/animators/#1/properties/position").unwrap().value = Value::Vec3(o);
        }
        p.comp_mut(cid).unwrap().layers = vec![l].into();
        (p, cid)
    };
    let (p0, c0) = make(None);
    let (p1, c1) = make(Some([0.0, -40.0, 0.0]));
    let (a, b) = (boxes(&p0, c0, 0.0).back[0], boxes(&p1, c1, 0.0).back[0]);
    assert!(near(b.y0, a.y0 - 40.0) && near(b.y1, a.y1 - 40.0), "{a:?} → {b:?}");
    assert!(near(b.x0, a.x0) && near(b.x1, a.x1));
    assert!(ink(&p1, c1, 0.0, |w, _| w == 1).iter().all(|g| encloses(&b, *g)));
}

/// Right-to-left text: the pill covers the logical word's letters where they are drawn (the
/// first word on the right).
#[test]
fn rtl_pill_covers_the_right_word() {
    let text = "\u{05e9}\u{05dc}\u{05d5}\u{05dd} \u{05e2}\u{05d5}\u{05dc}\u{05dd} \u{05d9}\u{05e4}\u{05d4}";
    let rtl = TextDoc { direction: Direction::Rtl, ..doc(text) };
    let pill = |word: f64| {
        let (p, cid) = scene(rtl.clone(), |g| {
            set(g, "kind", Value::Enum(cb::KIND_WORD));
            set(g, "activeWord", Value::Scalar(word));
        });
        let b = boxes(&p, cid, 0.0);
        assert_eq!(b.back.len(), 1, "word {word}: no letters drawn (is a Hebrew font installed?)");
        let mine = ink(&p, cid, 0.0, |w, _| w as f64 == word);
        assert!(mine.iter().all(|g| encloses(&b.back[0], *g)), "word {word}: {:?} vs {mine:?}", b.back[0]);
        b.back[0]
    };
    let (first, last) = (pill(0.0), pill(2.0));
    assert!(first.x0 > last.x1, "RTL: the first word is drawn on the right: {first:?} vs {last:?}");
    // Every word at once (a single-word caption's pill).
    let (p, cid) = scene(rtl.clone(), |g| {
        set(g, "kind", Value::Enum(cb::KIND_WORD));
        set(g, "activeWord", Value::Scalar(cb::ALL_WORDS));
    });
    let all = boxes(&p, cid, 0.0).back[0];
    assert!(all.x0 <= last.x0 + 0.5 && all.x1 >= first.x1 - 0.5);
}

/// Item 5 (C-17): the renderer's style code skips a Layer Styles subgroup it doesn't know, as
/// upstream's does with `captionBox` (its renderer has no caption box hook): the same pixels as
/// without the group, no panic. A caption box with nothing to draw is the same.
#[test]
fn unknown_style_group_is_ignored_by_the_renderer() {
    let lines = |g: &mut PropGroup| {
        set(g, "kind", Value::Enum(cb::KIND_LINES));
        set(g, "opacity", Value::Scalar(100.0));
    };
    let (p, cid) = scene(doc("AB CD"), lines);
    let mut plain = p.clone();
    cb::remove(&mut plain.comp_mut(cid).unwrap().layers[0]);
    let want = render_frame(&plain, cid, Tick::ZERO, 1.0);
    // The same group under a match id this renderer doesn't know (upstream's view of ours).
    let mut unknown = p.clone();
    let l = &mut unknown.comp_mut(cid).unwrap().layers[0];
    l.props.group_mut("layerStyles/captionBox").unwrap().match_id = "someLaterStyle".into();
    assert!(crate::styles::active(&ctx(&unknown, cid, 0.0), &unknown.comp(cid).unwrap().layers[0]), "it still takes the styled path");
    assert_eq!(render_frame(&unknown, cid, Tick::ZERO, 1.0).data, want.data, "an unknown style group draws nothing");
    assert!(crate::styles::pass_modes(&ctx(&unknown, cid, 0.0), &unknown.comp(cid).unwrap().layers[0]).is_empty());
    // Ours with no box and no active word: nothing either.
    let (off, cid) = scene(doc("AB CD"), |_| {});
    assert!(!caption_box::on(&ctx(&off, cid, 0.0), &off.comp(cid).unwrap().layers[0]));
    assert_eq!(render_frame(&off, cid, Tick::ZERO, 1.0).data, want.data);
    // And ours drawn is one Normal pass, first.
    assert_eq!(crate::styles::pass_modes(&ctx(&p, cid, 0.0), &p.comp(cid).unwrap().layers[0]), vec![effectcraft_color::BlendMode::Normal]);
    assert_ne!(render_frame(&p, cid, Tick::ZERO, 1.0).data, want.data);
}

/// A pill behind each word the `emphasisMask` names (bit `i` is word `i`), between
/// the background and the active word; with no mask and no other box the layer draws nothing.
#[test]
fn emphasis_pills_cover_the_masked_words() {
    let red = [1.0, 0.0, 0.0, 1.0];
    let (p, cid) = scene(doc("ONE TWO THREE FOUR"), |g| {
        set(g, "emphasisMask", Value::Scalar(f64::from(0b0101u32)));
        set(g, "emphasisColor", Value::Color(red));
        set(g, "emphasisOpacity", Value::Scalar(100.0));
        set(g, "emphasisPadding", Value::Scalar(0.1));
        set(g, "emphasisRadius", Value::Scalar(0.1));
    });
    assert!(caption_box::on(&ctx(&p, cid, 0.0), &p.comp(cid).unwrap().layers[0]), "the mask alone makes a pass");
    let b = boxes(&p, cid, 0.0);
    assert!(b.back.is_empty() && b.active.is_empty());
    assert_eq!(b.emphasis.len(), 2, "{b:?}");
    for (r, word) in b.emphasis.iter().zip([0usize, 2]) {
        for g in ink(&p, cid, 0.0, |w, _| w == word) {
            assert!(encloses(r, g), "word {word}: {r:?} doesn't enclose {g:?}");
        }
    }
    assert!(b.emphasis[1].x0 > b.emphasis[0].x1, "two separate pills");
    // Drawn: red inside a pill, clear between them.
    let buf = Buf { img: Image::new(400, 300), offset: [100.0, 100.0], scale: 1.0, draw_scale: 1.0 };
    let img = b.draw(&buf);
    let r = b.emphasis[0];
    let at = img.data[(((r.y0 + r.y1) / 2.0 + 100.0) as usize) * 400 + ((r.x0 + r.x1) / 2.0 + 100.0) as usize];
    assert!(at[3] > 0.99 && at[0] > 0.99, "{at:?}");
    // Rendered, and gone with the mask.
    let reddish = |img: &Image| img.data.iter().filter(|c| c[0] > c[1] + 0.2).count();
    let with = reddish(&render_frame(&p, cid, Tick::ZERO, 1.0));
    assert!(with > 1000, "the pills show: {with}");
    let mut off = p.clone();
    cb::remove(&mut off.comp_mut(cid).unwrap().layers[0]);
    assert_eq!(reddish(&render_frame(&off, cid, Tick::ZERO, 1.0)), 0);
}

/// A rendered box sits where the text is (it was drawn half a comp to the right and
/// below, so the earlier "some red shows" checks passed on a sliver at the corner): its pixels
/// enclose the letters' pixels wherever the layer is, and at a preview scale too.
#[test]
fn the_rendered_box_encloses_the_rendered_text() {
    for (pos, scale) in [([200.0, 100.0], 1.0), ([120.0, 150.0], 1.0), ([260.0, 60.0], 1.0), ([200.0, 100.0], 0.5)] {
        let (mut p, cid) = scene(doc("ONE TWO"), |g| {
            set(g, "kind", Value::Enum(cb::KIND_LINES));
            set(g, "color", Value::Color([0.0, 0.0, 1.0, 1.0]));
            set(g, "opacity", Value::Scalar(100.0));
        });
        let l = &mut p.comp_mut(cid).unwrap().layers[0];
        l.props.prop_mut("transform/position").unwrap().value = Value::Vec3([pos[0], pos[1], 0.0]);
        let boxed = render_frame(&p, cid, Tick::ZERO, scale);
        cb::remove(&mut p.comp_mut(cid).unwrap().layers[0]);
        let text = render_frame(&p, cid, Tick::ZERO, scale);
        let w = boxed.width as usize;
        let bounds = |keep: &dyn Fn(&[f32; 4]) -> bool, img: &Image| {
            let mut b = [usize::MAX, usize::MAX, 0, 0];
            for (i, _) in img.data.iter().enumerate().filter(|(_, c)| keep(c)) {
                let (x, y) = (i % w, i / w);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
            b
        };
        let blue = bounds(&|c| c[2] > 0.5 && c[0] < 0.3, &boxed);
        let ink = bounds(&|c| c[3] > 0.5 && c[0] > 0.8, &text);
        assert!(blue[2] > blue[0] + 40, "{pos:?} @{scale}: the box shows: {blue:?}");
        assert!(
            blue[0] <= ink[0] && blue[1] <= ink[1] && blue[2] >= ink[2] && blue[3] >= ink[3],
            "{pos:?} @{scale}: box {blue:?} doesn't enclose the text {ink:?}"
        );
    }
}
