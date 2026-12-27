//! Titles that land on the captions: `captions.titleClashes` lists them (the Captions
//! panel warns with it) and `captions.clearTitles` moves them just above or below the captions
//! they cover, whichever is the shorter way that stays in the picture. One undo step.

use effectcraft_geom::{Mat4, Vec3};
use effectcraft_keyframe::Value as KValue;
use effectcraft_project::{Comp, ItemId, Layer, LayerId, LayerSource, Property};
use effectcraft_render::EvalCtx;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, comp_id, f_p};
use crate::{EngineError, Result, Session, cmd, query};

const CMD: &str = "captions.clearTitles";

type Rect = [f64; 4];

/// A title over captions.
struct Clash {
    title: LayerId,
    /// The first moment it covers one (comp time), and the captions it covers.
    at: Tick,
    captions: Vec<LayerId>,
    /// The title's box, and the box around those captions, in comp pixels.
    title_box: Rect,
    caption_box: Rect,
}

fn drawn(l: &Layer) -> bool {
    matches!(l.source, LayerSource::Text) && l.switches.video && l.out_point > l.in_point && l.transform().is_some()
}

/// The layer's box in comp pixels at `t`.
fn box_at(s: &Session, cid: ItemId, comp: &Comp, l: &Layer, t: Tick) -> Option<Rect> {
    let ctx = EvalCtx { footage: Some(s.footage.as_ref()), expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, t) };
    let b = effectcraft_render::content_bounds(&ctx, l)?;
    let w = ctx.world_matrix(l);
    let mut r = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] {
        let q = w.apply(Vec3::from([p[0], p[1], 0.0]));
        r = [r[0].min(q.x), r[1].min(q.y), r[2].max(q.x), r[3].max(q.y)];
    }
    r.iter().all(|v| v.is_finite()).then_some(r)
}

fn meet(a: Rect, b: Rect) -> bool {
    a[2].min(b[2]) - a[0].max(b[0]) > 1.0 && a[3].min(b[3]) - a[1].max(b[1]) > 1.0
}

fn around(a: Rect, b: Rect) -> Rect {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// The titles over captions, each looked at halfway through the time it shares with a caption
/// (in and out animations are over by then). With `only`, just that title or caption is looked at.
fn clashes(s: &Session, cid: ItemId, only: Option<LayerId>) -> Result<Vec<Clash>> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let off = |l: &Layer| {
        l.caption.as_ref().is_some_and(|m| {
            comp.captions.as_ref().and_then(|c| c.track(m.track)).is_some_and(|t| t.video_off)
                || comp.edit.as_ref().is_some_and(|e| e.video_tracks.iter().any(|v| v.captions == Some(m.track) && v.off))
        })
    };
    let captions: Vec<&Layer> = comp.layers.iter().filter(|l| l.caption.is_some() && drawn(l) && !off(l)).collect();
    let mut out: Vec<Clash> = vec![];
    for t in comp.layers.iter().filter(|l| l.caption.is_none() && drawn(l)) {
        for c in &captions {
            let (a, b) = (t.in_point.max(c.in_point), t.out_point.min(c.out_point));
            if b <= a || only.is_some_and(|id| id != t.id && id != c.id) {
                continue;
            }
            let mid = Tick(a.0 + (b.0 - a.0) / 2);
            let (Some(tb), Some(cb)) = (box_at(s, cid, comp, t, mid), box_at(s, cid, comp, c, mid)) else { continue };
            if !meet(tb, cb) {
                continue;
            }
            match out.last_mut().filter(|x| x.title == t.id) {
                Some(x) => {
                    x.at = x.at.min(a);
                    x.captions.push(c.id);
                    (x.title_box, x.caption_box) = (around(x.title_box, tb), around(x.caption_box, cb));
                }
                None => out.push(Clash { title: t.id, at: a, captions: vec![c.id], title_box: tb, caption_box: cb }),
            }
        }
    }
    Ok(out)
}

/// Tells in `out` (a command's reply) when titles cover captions in comp `cid`: `titleClashes` (how
/// many titles) and `warning`. With `only`, just the clashes that layer (a title or a caption) is
/// part of. Nobody saw them before the export unless they ran `captions.titleClashes`.
pub(crate) fn warn_clashes(s: &Session, cid: ItemId, only: Option<LayerId>, out: &mut Value) {
    let Some(comp) = s.project.comp(cid) else { return };
    if comp.captions.is_none() {
        return;
    }
    let found = clashes(s, cid, only).unwrap_or_default();
    let Some(first) = found.iter().min_by_key(|c| c.at) else { return };
    let name = comp.layer(first.title).map(|l| l.name.as_str()).unwrap_or_default();
    let (n, at) = (found.len(), first.at.seconds());
    let what = if n == 1 {
        format!("The title \"{name}\" covers a caption at {at:.1} s")
    } else {
        format!("{n} titles cover captions, the first (\"{name}\") at {at:.1} s")
    };
    out["titleClashes"] = json!(n);
    out["warning"] = json!(format!("{what}. captions.titleClashes lists them; Keep Titles Clear of Captions (captions.clearTitles) moves them."));
}

fn title_clashes(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let name = |id: LayerId| comp.layer(id).map(|l| l.name.clone()).unwrap_or_default();
    let v: Vec<Value> = clashes(s, cid, None)?
        .iter()
        .map(|c| {
            let ids: Vec<u64> = c.captions.iter().map(|l| l.0).collect();
            json!({"title": c.title.0, "name": name(c.title), "at": c.at.seconds(), "captions": ids, "titleBox": c.title_box, "captionBox": c.caption_box})
        })
        .collect();
    Ok(json!({"clashes": v}))
}

/// How far down (negative: up) a title goes to leave `gap` pixels between it and the captions:
/// the shorter way that keeps it in a picture `h` pixels high, else the way with more room.
fn way_out(title: Rect, caption: Rect, gap: f64, h: f64) -> f64 {
    let (up, down) = (caption[1] - gap - title[3], caption[3] + gap - title[1]);
    match (title[1] + up >= 0.0, title[3] + down <= h) {
        (true, false) => up,
        (false, true) => down,
        (true, true) if -up <= down => up,
        (true, true) => down,
        (false, false) if caption[1] >= h - caption[3] => up,
        (false, false) => down,
    }
}

/// Add `d` to the whole property: its value, or every key of an animated one.
fn shift(p: &mut Property, d: &[f64]) {
    let moved = |v: &KValue| match v {
        KValue::Scalar(x) => KValue::Scalar(x + d.first().copied().unwrap_or(0.0)),
        _ => {
            let j = v.to_json();
            let n: Vec<f64> =
                j.as_array().into_iter().flatten().enumerate().map(|(i, x)| x.as_f64().unwrap_or(0.0) + d.get(i).copied().unwrap_or(0.0)).collect();
            v.coerce_json(&json!(n)).unwrap_or_else(|| v.clone())
        }
    };
    p.value = moved(&p.value);
    for k in &mut p.keys {
        k.value = moved(&k.value);
    }
}

fn clear_titles(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let found = clashes(s, cid, None)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let h = f64::from(comp.height.max(1));
    let gap = match f_p(p, "gap") {
        Some(g) if g.is_finite() && g >= 0.0 => g,
        Some(_) => return Err(bad(CMD, "`gap` is a distance in pixels, 0 or more")),
        None => h * 0.02,
    };
    let (mut moves, mut left): (Vec<(LayerId, Mat4, f64)>, Vec<u64>) = (vec![], vec![]);
    for c in &found {
        let Some(l) = comp.layer(c.title) else { continue };
        let driven = l.transform().is_none_or(|t| ["position", "positionX", "positionY"].iter().any(|k| t.get(k).is_some_and(Property::has_expression)));
        if l.switches.locked || driven {
            left.push(l.id.0);
            continue;
        }
        let ctx = EvalCtx { footage: Some(s.footage.as_ref()), expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, c.at) };
        moves.push((l.id, crate::commands::align::to_parent(&ctx, l), way_out(c.title_box, c.caption_box, gap, h)));
    }
    if !moves.is_empty() {
        s.edit("Keep Titles Clear of Captions", None, |proj, _| {
            for (id, m, dy) in &moves {
                let (o, q) = (m.apply(Vec3::from([0.0; 3])), m.apply(Vec3::from([0.0, *dy, 0.0])));
                let d = [q.x - o.x, q.y - o.y, q.z - o.z];
                let l = proj.comp_mut(cid).and_then(|c| c.layer_mut(*id)).ok_or(EngineError::NoComp)?;
                let Some(t) = l.transform_mut() else { continue };
                if t.get("positionX").is_some() {
                    for (k, v) in ["positionX", "positionY", "positionZ"].iter().zip(d) {
                        if let Some(p) = t.get_mut(k) {
                            shift(p, &[v]);
                        }
                    }
                } else if let Some(p) = t.get_mut("position") {
                    shift(p, &d);
                }
            }
            Ok(())
        })?;
    }
    Ok(json!({"moved": moves.iter().map(|m| m.0.0).collect::<Vec<_>>(), "left": left}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "captions.titleClashes",
            "Titles over Captions",
            "{comp?} → {clashes: [{title (layer), name, at (seconds), captions: [layer], titleBox, captionBox}]} — the titles that cover a caption shown at the same time",
            title_clashes
        ),
        cmd!(
            "captions.clearTitles",
            "Keep Titles Clear of Captions",
            [],
            None,
            "{comp?, gap? (pixels; default 2 % of the height)} → {moved: [layer], left: [layer] (locked, or placed by an expression)} — moves every title that covers a caption just above or below it",
            super::has_captions,
            clear_titles
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_goes_the_shorter_way_that_stays_in_the_picture() {
        let cap = [100.0, 900.0, 900.0, 960.0];
        assert_eq!(way_out([200.0, 880.0, 800.0, 940.0], cap, 10.0, 1080.0), -50.0);
        assert_eq!(way_out([200.0, 940.0, 800.0, 1000.0], cap, 10.0, 1080.0), 30.0);
        // No room below: up, however far.
        assert_eq!(way_out([200.0, 940.0, 800.0, 1070.0], cap, 10.0, 1080.0), -180.0);
        // No room either way: the side with more of it.
        assert_eq!(way_out([0.0, 0.0, 900.0, 1080.0], cap, 10.0, 1080.0), -190.0);
    }

    /// With `justify: left`, a title's `position` is where its text starts, however long it is.
    #[test]
    fn a_left_justified_title_starts_at_its_position() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
        let mut left = |text: &str| {
            let r = s.execute("clip.addTitle", json!({"text": text, "time": 1.0, "duration": 2.0, "position": [400, 300], "justify": "left"})).unwrap();
            let cid = s.active_comp_id().unwrap();
            let comp = s.active_comp().unwrap();
            let l = comp.layers.iter().find(|l| l.id.0 == r["layer"].as_u64().unwrap()).unwrap();
            box_at(&s, cid, comp, l, Tick::from_seconds_f64(2.0)).unwrap()
        };
        let (short, long) = (left("Hi"), left("Hello, a much longer name"));
        assert!((short[0] - 400.0).abs() < 15.0 && (long[0] - short[0]).abs() < 1.0, "{short:?} {long:?}");
        assert!(long[2] > short[2] + 300.0, "{short:?} {long:?}");
    }
}
