//! Hollistic — the pictures on the Transitions and Titles pages' tiles: each is rendered by our
//! own renderer from a scratch session that runs the same command the tile runs (`clip.transition`
//! between two sample clips, `clip.addTitle` over a sample background), so a tile shows exactly
//! what it makes. They are made once per process and cached; the UI asks for at most one missing
//! picture per frame.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_color::Label;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::edit_sequence::{KindFade, TransitionKind};
use effectcraft_project::{ItemId, ItemKind, LayerId, Solid};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::{EngineError, Result, Session};

/// The title styles the Titles page offers (`clip.addTitle {style}`).
pub use effectcraft_sequence_edit::title_styles;

/// A preview's size (RGB).
pub const PREVIEW_W: usize = 160;
pub const PREVIEW_H: usize = 90;

/// The scratch sequence's size: big enough for the effects' sizes to look as they do at 1080p.
const SEQ: (u32, u32) = (640, 360);

type Cache = Mutex<HashMap<String, Arc<Vec<u8>>>>;
fn cache() -> &'static Cache {
    static C: OnceLock<Cache> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn cached(key: String, make: impl FnOnce() -> Result<Vec<u8>>) -> Result<Arc<Vec<u8>>> {
    if let Some(v) = cache().lock().ok().and_then(|c| c.get(&key).cloned()) {
        return Ok(v);
    }
    let v = Arc::new(make()?);
    if let Ok(mut c) = cache().lock() {
        c.insert(key, v.clone());
    }
    Ok(v)
}

fn other(e: &str) -> EngineError {
    EngineError::Other(format!("preview: {e}"))
}

/// A scratch session with an empty sequence of [`SEQ`].
fn sequence() -> Result<Session> {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Preview", "width": SEQ.0, "height": SEQ.1, "frameRate": 30, "duration": 10}))?;
    Ok(s)
}

/// A sample picture as a clip on track 1 at `[time, time + 3 s)`: a diagonal gradient from `a` to
/// `b` with a circle of `dot` at `at` (fractions of the frame).
fn picture(s: &mut Session, time: f64, a: [f64; 3], b: [f64; 3], dot: [f64; 3], at: [f64; 2]) -> Result<LayerId> {
    picture_on(s, 0, time, a, b, dot, at)
}

/// [`picture`] on video lane `lane`.
fn picture_on(s: &mut Session, lane: u16, time: f64, a: [f64; 3], b: [f64; 3], dot: [f64; 3], at: [f64; 2]) -> Result<LayerId> {
    let (w, h) = (f64::from(SEQ.0), f64::from(SEQ.1));
    let item = s.edit("Preview", None, |p, _| {
        Ok(p.add_item("Sample", Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: SEQ.0, height: SEQ.1, pixel_aspect: 1.0 })))
    })?;
    let r = s.execute("clip.add", json!({"item": item.0, "lane": lane, "time": time}))?;
    let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| other("no clip"))?;
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.generate.gradientramp"}))?;
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.generate.circle"}))?;
    let colour = |c: [f64; 3]| KV::Color([c[0], c[1], c[2], 1.0]);
    let sets = [
        ("effects/#1/start", KV::Vec2([0.0, 0.0])),
        ("effects/#1/end", KV::Vec2([w, h])),
        ("effects/#1/startColor", colour(a)),
        ("effects/#1/endColor", colour(b)),
        ("effects/#2/center", KV::Vec2([at[0] * w, at[1] * h])),
        ("effects/#2/radius", KV::Scalar(0.16 * h)),
        ("effects/#2/color", colour(dot)),
        ("effects/#2/blendingMode", KV::Enum(1)),
    ];
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    s.edit("Preview", None, |p, _| {
        if let Some(l) = p.comp_mut(cid).and_then(|c| c.layer_mut(id)) {
            l.out_point = l.in_point + Tick::from_seconds_f64(3.0);
            for (path, v) in sets {
                if let Some(pr) = l.props.prop_mut(path) {
                    pr.value = v;
                }
            }
        }
        Ok(())
    })?;
    Ok(id)
}

const WARM: ([f64; 3], [f64; 3], [f64; 3], [f64; 2]) = ([1.0, 0.72, 0.28], [0.86, 0.22, 0.36], [1.0, 0.95, 0.75], [0.7, 0.36]);
const COOL: ([f64; 3], [f64; 3], [f64; 3], [f64; 2]) = ([0.16, 0.75, 0.9], [0.1, 0.2, 0.55], [0.85, 1.0, 0.9], [0.3, 0.62]);

/// A frame of the scratch session as [`PREVIEW_W`] × [`PREVIEW_H`] RGB.
fn grab(s: &Session, cid: ItemId, at: Tick) -> Result<Vec<u8>> {
    let (w, h, rgba) = s.render_rgba8(cid, at, PREVIEW_W as u32)?;
    if (w as usize, h as usize) != (PREVIEW_W, PREVIEW_H) || rgba.len() != PREVIEW_W * PREVIEW_H * 4 {
        return Err(other("unexpected size"));
    }
    Ok(rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect())
}

/// What a Transitions tile shows: transition `params` (`clip.transition`'s `kind`, `direction`,
/// `colour`) part way through, from a warm picture to a cool one. Renders on the GPU when the
/// session has one (`Backend::Auto`), else on the CPU: both draw the same frame.
pub fn transition(params: &Value) -> Result<Arc<Vec<u8>>> {
    cached(format!("transition {params}"), || {
        let mut s = sequence()?;
        let a = picture(&mut s, 0.0, WARM.0, WARM.1, WARM.2, WARM.3)?;
        let b = picture(&mut s, 3.0, COOL.0, COOL.1, COOL.2, COOL.3)?;
        let mut q = params.clone();
        q["layer"] = json!(b.0);
        q["length"] = json!(2.0);
        q["curve"] = json!("linear");
        s.execute("clip.transition", q)?;
        let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
        let c = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let (la, lb) = (c.layer(a).ok_or_else(|| other("no clip"))?, c.layer(b).ok_or_else(|| other("no clip"))?);
        let (o0, o1) = (lb.in_point, la.out_point);
        // A cut kind is shown before its cut, where its effect is strongest; a dip on its way down
        // (its middle is the plain colour); the others half way.
        let kind = params.get("kind").and_then(Value::as_str).and_then(TransitionKind::from_id).unwrap_or_default();
        let f = match kind.fade() {
            KindFade::Cut => 0.42,
            KindFade::Dip => 0.3,
            _ => 0.5,
        };
        let at = Tick(o0.0 + ((o1.0 - o0.0) as f64 * f) as i64);
        grab(&s, cid, at)
    })
}

/// Hollistic (In / Out animations): what an Animations tile shows: In / Out preset `preset` on a
/// sample picture (a card over a dark backdrop) `frac` (0..1) of the way through its 1-second
/// animation. Cached per (edge, preset, frac).
pub fn inout(edge: &str, preset: &str, frac: f64) -> Result<Arc<Vec<u8>>> {
    let frac = if frac.is_finite() { frac.clamp(0.0, 1.0) } else { 0.5 };
    // Keyed to the hundredth: a hover animation asks for a few steps, not every float.
    let step = (frac * 100.0).round() / 100.0;
    cached(format!("inout {edge} {preset} {step}"), || {
        let mut s = sequence()?;
        picture(&mut s, 0.0, [0.08, 0.1, 0.16], [0.02, 0.03, 0.06], [0.14, 0.18, 0.28], [0.15, 0.8])?;
        let card = picture_on(&mut s, 1, 0.0, WARM.0, WARM.1, WARM.2, WARM.3)?;
        let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
        s.edit("Preview", None, |p, _| {
            if let Some(pr) = p.comp_mut(cid).and_then(|c| c.layer_mut(card)).and_then(|l| l.props.prop_mut("transform/scale")) {
                pr.value = KV::Vec3([55.0, 55.0, 100.0]);
            }
            Ok(())
        })?;
        if preset != "none" {
            s.execute("anim.applyInOut", json!({"layers": [card.0], "preset": preset, "edge": edge, "duration": 1.0}))?;
        }
        let at = if edge == "out" { 2.0 + step } else { step };
        grab(&s, cid, Tick::from_seconds_f64(at))
    })
}

/// What a Titles tile shows: `clip.addTitle` with `params` over a sample picture, once its parts
/// are in. a lower third shows the region around its parts, scaled to the
/// tile (the whole frame left its words a few pixels tall in the tile's bottom-left corner).
pub fn title(params: &Value) -> Result<Arc<Vec<u8>>> {
    cached(format!("title {params}"), || {
        let mut s = sequence()?;
        let backdrop = picture(&mut s, 0.0, COOL.1, [0.05, 0.06, 0.12], COOL.0, [0.8, 0.25])?;
        let mut q = params.clone();
        q["time"] = json!(0.0);
        q["duration"] = json!(3.0);
        s.execute("clip.addTitle", q)?;
        let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
        let at = Tick::from_seconds_f64(1.5);
        if !lower_third(params) {
            return grab(&s, cid, at);
        }
        // Where the title draws: its own pixels, the backdrop off.
        let show = |s: &mut Session, on: bool| {
            s.edit("Preview", None, |p, _| {
                if let Some(l) = p.comp_mut(cid).and_then(|c| c.layer_mut(backdrop)) {
                    l.switches.video = on;
                }
                Ok(())
            })
        };
        show(&mut s, false)?;
        let (w, h, alone) = s.render_rgba8_alpha(cid, at, 0, true)?;
        show(&mut s, true)?;
        let (w, h) = (w as usize, h as usize);
        let Some(region) = title_region(&alone, w, h) else { return grab(&s, cid, at) };
        let (fw, fh, frame) = s.render_rgba8(cid, at, 0)?;
        if (fw as usize, fh as usize) != (w, h) || frame.len() != w * h * 4 {
            return Err(other("unexpected size"));
        }
        Ok(crop_to_tile(&frame, w, h, region))
    })
}

/// A lower third's tile (`clip.addTitle {preset: lowerThird}` or a style of
/// that group).
fn lower_third(params: &Value) -> bool {
    params.get("preset").and_then(Value::as_str) == Some("lowerThird")
        || params.get("style").and_then(Value::as_str).and_then(title_styles::find).is_some_and(|st| st.group == title_styles::StyleGroup::LowerThird)
}

/// The part of a `w` × `h` frame a lower third's tile shows, `[x, y, w, h]` in
/// pixels: the box of the title's own pixels (`rgba`, the title alone over nothing) plus a margin,
/// widened to the tile's 16:9, at most half the frame wide (from the title's left: a strip across
/// the frame shows its start), kept inside the frame. `None` when the title drew nothing.
fn title_region(rgba: &[u8], w: usize, h: usize) -> Option<[f64; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate().take(w * h) {
        if px[3] > 16 {
            let (x, y) = (i % w.max(1), i / w.max(1));
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let (fw, fh) = (w as f64, h as f64);
    let m = fh * 0.04;
    let (bx, by, bw, bh) = (x0 as f64 - m, y0 as f64 - m, (x1 - x0) as f64 + 2.0 * m, (y1 - y0) as f64 + 2.0 * m);
    let aspect = PREVIEW_W as f64 / PREVIEW_H as f64;
    let rw = bw.max(bh * aspect).max(PREVIEW_W as f64).min(fw / 2.0);
    let rh = rw / aspect;
    let x = if bw > rw { bx } else { bx + (bw - rw) / 2.0 };
    let y = by + (bh - rh) / 2.0;
    Some([x.clamp(0.0, (fw - rw).max(0.0)), y.clamp(0.0, (fh - rh).max(0.0)), rw.min(fw), rh.min(fh)])
}

/// `region` of a `w` × `h` RGBA frame as [`PREVIEW_W`] × [`PREVIEW_H`] RGB,
/// each tile pixel the mean of the frame pixels under it.
fn crop_to_tile(rgba: &[u8], w: usize, h: usize, region: [f64; 4]) -> Vec<u8> {
    let [rx, ry, rw, rh] = region;
    let (sx, sy) = (rw / PREVIEW_W as f64, rh / PREVIEW_H as f64);
    let span = |start: f64, step: f64, k: usize, end: usize| {
        let a = ((start + k as f64 * step).floor().max(0.0) as usize).min(end.saturating_sub(1));
        let b = ((start + (k + 1) as f64 * step).ceil().max(0.0) as usize).clamp(a + 1, end.max(a + 1));
        a..b
    };
    let mut out = Vec::with_capacity(PREVIEW_W * PREVIEW_H * 3);
    for oy in 0..PREVIEW_H {
        let ys = span(ry, sy, oy, h);
        for ox in 0..PREVIEW_W {
            let xs = span(rx, sx, ox, w);
            let (mut sum, mut n) = ([0u64; 3], 0u64);
            for y in ys.clone() {
                for x in xs.clone() {
                    if let Some(px) = rgba.get((y * w + x) * 4..(y * w + x) * 4 + 3) {
                        for (s, v) in sum.iter_mut().zip(px) {
                            *s += u64::from(*v);
                        }
                        n += 1;
                    }
                }
            }
            out.extend(sum.map(|s| (s / n.max(1)) as u8));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(px: &[u8]) -> usize {
        px.as_chunks::<3>().0.iter().filter(|p| p.iter().any(|v| *v > 40)).count()
    }

    #[test]
    fn transition_previews_differ_by_kind_and_show_both_pictures() {
        let half = transition(&json!({"kind": "dissolve"})).unwrap();
        assert_eq!(half.len(), PREVIEW_W * PREVIEW_H * 3);
        let wipe = transition(&json!({"kind": "wipe", "direction": "left"})).unwrap();
        assert_ne!(half, wipe);
        // Half way through a Wipe Left: the left edge is still the warm picture, the right one the cool.
        let px = |img: &[u8], x: usize, y: usize| {
            let i = (y * PREVIEW_W + x) * 3;
            [img[i], img[i + 1], img[i + 2]]
        };
        let (l, r) = (px(&wipe, 4, PREVIEW_H / 2), px(&wipe, PREVIEW_W - 4, PREVIEW_H / 2));
        assert!(l[0] > l[2] && r[2] > r[0], "{l:?} {r:?}");
        assert!(Arc::ptr_eq(&wipe, &transition(&json!({"kind": "wipe", "direction": "left"})).unwrap()), "cached");
    }

    #[test]
    fn inout_previews_show_the_animation_and_end_on_the_card() {
        let rest = inout("in", "none", 0.5).unwrap();
        assert_eq!(rest.len(), PREVIEW_W * PREVIEW_H * 3);
        for (edge, preset) in [("in", "slide.left"), ("in", "pop"), ("out", "wipe.right"), ("in", "blur")] {
            let early = inout(edge, preset, if edge == "in" { 0.2 } else { 0.8 }).unwrap();
            let done = inout(edge, preset, if edge == "in" { 1.0 } else { 0.0 }).unwrap();
            assert_ne!(early, rest, "{edge} {preset}");
            assert_eq!(done, rest, "{edge} {preset}: at rest it is the card as it is");
        }
    }

    #[test]
    fn title_previews_draw_the_words() {
        let plain = title(&json!({})).unwrap();
        let styled = title(&json!({"style": "boxed"})).unwrap();
        assert_ne!(plain, styled);
        assert!(lit(&styled) > PREVIEW_W * PREVIEW_H / 2);
    }
}
