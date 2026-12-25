//! Hollistic: volume points on an audio clip's level line, as in CapCut and Premiere.
//!
//! The line is the clip's Audio Levels property (`audio/levels`, dB): flat while it has no keys,
//! its curve once it has some. A point is one of its keyframes: only the hand-made ones (the keys a
//! fade or a transition bakes in are drawn by the fade, not as points). Everything runs the usual
//! property commands, so it is one undo step each and agents can do the same:
//!
//! - a click on the line adds a point there at the line's level (`prop.addKey`, from `mod.rs`'s
//!   click handling: the line's hit test is [`db_at`]); a drag on the line still moves the whole
//!   line, points and all (`clip.gain`). A point never goes inside a sound fade or transition
//!   (`edit_sequence::level_points_span`): a click there adds it a frame after the fade;
//! - a drag on a point changes its level (up / down) and its time (sideways, whole frames, kept
//!   between its neighbours; Shift: the level only) (`keys.set`, one undo step per drag);
//! - a click selects the point (Delete removes it, as selected keys anywhere); a double-click
//!   removes it (`keys.select` + `keys.delete`);
//! - hovering a point shows its level in dB.
//!
//! Automation ids: `edit.clip.<layer>.level` (the line, label: its level), `edit.clip.<layer>.level.<i>`
//! (the i-th point from the left, label: its level in dB).

use effectcraft_engine::keyframe::Keyframe;
use effectcraft_engine::project::Value as PV;

use super::*;

/// How far (points) from a point's centre the pointer grabs it.
const POINT_R: f32 = 5.0;

/// The clip's hand-made Audio Levels keys (not a fade's or a transition's), in layer-time order.
pub(super) fn hand_keys(l: &Layer) -> Vec<Keyframe> {
    let Some(pr) = l.props.prop(edit_sequence::LEVELS) else { return vec![] };
    let baked = l.clip.as_ref().map(|c| c.baked.as_slice()).unwrap_or(&[]);
    pr.keys.iter().filter(|k| !baked.iter().any(|b| b.is(edit_sequence::LEVELS, k))).cloned().collect()
}

/// Left and right dB of a levels value.
fn lr(v: &PV) -> Option<[f64; 2]> {
    match v {
        PV::Vec2(v) => Some(*v),
        PV::Scalar(v) => Some([*v, *v]),
        _ => None,
    }
}

/// The level line's value (left, right dB) at comp time `t` seconds: the static level, or the
/// hand-made keys' curve. `None`: the clip has no Audio Levels.
pub(super) fn lr_at(l: &Layer, t: f64) -> Option<[f64; 2]> {
    let pr = l.props.prop(edit_sequence::LEVELS)?;
    let keys = hand_keys(l);
    if keys.is_empty() {
        return lr(&pr.value);
    }
    let lt = l.layer_time(Tick::from_seconds_f64(t));
    effectcraft_engine::keyframe::evaluate(&keys, lt, false).as_ref().and_then(lr).or_else(|| lr(&pr.value))
}

/// The level line's dB (left channel) at comp time `t` seconds.
pub(super) fn db_at(l: &Layer, t: f64) -> Option<f64> {
    lr_at(l, t).map(|v| v[0])
}

/// The y of `db` in an audio bar `r`.
fn y_of(r: Rect, db: f64) -> f32 {
    r.max.y - r.height() * level_frac(db)
}

const LINE: Color32 = Color32::from_rgb(0x4d, 0xc3, 0xff);
const LABEL: Color32 = Color32::from_rgb(0x9f, 0xe0, 0xff);

/// Draw the level line of audio bar `r` (from `draw_clip`): flat with its level when it isn't
/// 0 dB, or the points' curve.
pub(super) fn paint_line(p: &egui::Painter, r: Rect, tm: &TMap, l: &Layer) {
    let Some(pr) = l.props.prop(edit_sequence::LEVELS) else { return };
    let keys = hand_keys(l);
    if keys.is_empty() {
        let Some([db, _]) = lr(&pr.value) else { return };
        let y = y_of(r, db);
        p.line_segment([pos2(r.min.x, y), pos2(r.max.x, y)], Stroke::new(1.5, LINE));
        if db.abs() > 0.05 {
            p.text(pos2(r.max.x - 4.0, y - 2.0), Align2::RIGHT_BOTTOM, format!("{db:+.1} dB"), Tokens::ui(9.5), LABEL);
        }
        return;
    }
    // The visible part only, a sample every 3 points.
    let clip = p.clip_rect();
    let (x0, x1) = (r.min.x.max(clip.min.x), r.max.x.min(clip.max.x));
    if x1 <= x0 {
        return;
    }
    let n = ((x1 - x0) / 3.0).ceil().clamp(1.0, 4000.0) as i32;
    let pts: Vec<Pos2> = (0..=n)
        .map(|k| {
            let x = (x0 + k as f32 * 3.0).min(x1);
            let lt = l.layer_time(Tick::from_seconds_f64(tm.t(x)));
            let db = effectcraft_engine::keyframe::evaluate(&keys, lt, false).as_ref().and_then(lr).map_or(0.0, |v| v[0]);
            pos2(x, y_of(r, db))
        })
        .collect();
    p.add(Shape::line(pts, Stroke::new(1.5, LINE)));
}

/// The `prop.addKey` a click on the line at comp time `t` seconds runs: a point on the line's
/// level at that frame. `None`: no Audio Levels, or a locked clip.
pub(super) fn add_action(comp: &Comp, l: &Layer, t: f64) -> Option<(String, Value)> {
    if l.switches.locked {
        return None;
    }
    // Never inside a sound fade or transition (heard there unfaded): just after it.
    let (lo, hi) = point_room(comp, l)?;
    let at = comp.frame_rate.snap_nearest(Tick::from_seconds_f64(t)).clamp(lo, hi);
    let v = lr_at(l, at.seconds())?;
    let v = [(v[0] * 10.0).round() / 10.0, (v[1] * 10.0).round() / 10.0];
    Some(("prop.addKey".into(), json!({"layer": l.id.0, "path": edit_sequence::LEVELS, "time": at.seconds(), "timeBase": "comp", "value": v})))
}

/// The comp times (whole frames) a volume point of `l` can take: outside its
/// sound fades and transitions ([`edit_sequence::level_points_span`]), a frame clear of a ramp (a
/// point on a ramp's last key, at its level, would read as the fade's own key and go at the next
/// bake). `None`: no room.
fn point_room(comp: &Comp, l: &Layer) -> Option<(Tick, Tick)> {
    let (a, b) = edit_sequence::level_points_span(comp, l.id)?;
    let (fr, fd) = (comp.frame_rate, comp.frame_duration());
    let lo = match fr.snap_nearest(a) {
        _ if a <= l.in_point => l.in_point,
        s if s <= a => s + fd,
        s => s,
    };
    let hi = match fr.snap_nearest(b) {
        _ if b >= l.out_point => l.out_point,
        s if s >= b => s - fd,
        s => s,
    };
    (lo <= hi).then_some((lo, hi))
}

/// A point drag in progress.
#[derive(Clone, Debug)]
struct PointDrag {
    layer: u64,
    index: usize,
    /// The key's layer time now (it moves with the drag).
    time: Tick,
    merge: String,
}

fn drag_id() -> egui::Id {
    egui::Id::unique("edit-level-point-drag")
}

/// A point just added by a click (layer, comp time): the second click of a double-click on the
/// line lands on it, and must not remove it again.
fn added_id() -> egui::Id {
    egui::Id::unique("edit-level-point-added")
}

/// Note that a click on the line added a point on `layer` at about comp time `t` seconds.
pub(super) fn note_added(ctx: &egui::Context, layer: u64, t: f64) {
    let now = ctx.input(|i| i.time);
    ctx.data_mut(|d| d.insert_temp(added_id(), (layer, t, now)));
}

/// The points of the audio bars in `hits` (drawn on top of the lanes, with their own widgets so
/// they win over the lanes' gestures), and the line's automation id. True while the pointer presses
/// or clicks a point (the keyframe lane then leaves the key focus alone).
pub(super) fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, comp: &Comp, hits: &[(Rect, Bar)], tm: &TMap, lanes_rect: Rect) -> bool {
    let mut pressed = false;
    let ctx = ui.ctx().clone();
    let p = p.with_clip_rect(lanes_rect);
    let mods = ctx.input(|i| i.modifiers);
    let ptr = ctx.input(|i| i.pointer.interact_pos());
    let mut drag: Option<PointDrag> = ctx.data(|d| d.get_temp(drag_id()));
    if drag.is_some() && !ctx.input(|i| i.pointer.primary_down()) {
        drag = None;
        ctx.data_mut(|d| d.remove::<PointDrag>(drag_id()));
    }
    let selected: Vec<(u64, u64, Tick)> = app.session.state.selected_keys.iter().map(|k| (k.layer.0, k.prop, k.time)).collect();
    let mut actions: Vec<(String, Value)> = vec![];
    for (r, b) in hits.iter().filter(|(r, b)| b.kind == BarKind::Audio && r.height() >= 12.0 && r.intersects(lanes_rect)) {
        let Some(l) = comp.layer(b.layer) else { continue };
        let Some(pr) = l.props.prop(edit_sequence::LEVELS) else { continue };
        let uid = pr.uid;
        let keys = hand_keys(l);
        // The line: its level where the bar is widest on screen (the middle of its visible part).
        let mid = (r.min.x.max(lanes_rect.min.x) + r.max.x.min(lanes_rect.max.x)) / 2.0;
        if let Some(db) = db_at(l, tm.t(mid)) {
            let (lo, hi) = keys.iter().filter_map(|k| lr(&k.value)).fold((db, db), |(a, b), v| (a.min(v[0]), b.max(v[0])));
            let band = Rect::from_min_max(pos2(r.min.x, y_of(*r, hi) - 4.0), pos2(r.max.x, y_of(*r, lo) + 4.0)).intersect(r.intersect(lanes_rect));
            if band.is_positive() {
                let y = y_of(*r, db);
                let line = Rect::from_min_max(pos2(band.min.x, (y - 4.0).max(band.min.y)), pos2(band.max.x, (y + 4.0).min(band.max.y)));
                app.auto.add(
                    &format!("edit.clip.{}.level", l.id.0),
                    if keys.is_empty() { line } else { band },
                    &format!("Volume {db:+.1} dB: click to add a point"),
                );
            }
        }
        for (i, k) in keys.iter().enumerate() {
            let Some(v) = lr(&k.value) else { continue };
            let x = tm.x(l.comp_time(k.time).seconds());
            if x < r.min.x - POINT_R || x > r.max.x + POINT_R || x < lanes_rect.min.x - POINT_R || x > lanes_rect.max.x + POINT_R {
                continue;
            }
            let c = pos2(x, y_of(*r, v[0]));
            let hit = Rect::from_center_size(c, vec2(POINT_R * 2.0, POINT_R * 2.0));
            let id = egui::Id::unique(("edit-level-point", l.id.0, i));
            let resp = ui.interact(hit, id, if l.switches.locked { Sense::hover() } else { Sense::click_and_drag() });
            pressed |= resp.is_pointer_button_down_on() || resp.clicked();
            let text = format!("{:+.1} dB", v[0]);
            app.auto.add(&format!("edit.clip.{}.level.{i}", l.id.0), hit, &text);
            let mine = drag.as_ref().is_some_and(|d| d.layer == l.id.0 && d.index == i);
            let is_sel = selected.contains(&(l.id.0, uid, k.time));
            let hot = resp.hovered() || mine;
            p.circle(c, if hot { 4.5 } else { 3.5 }, if is_sel { app.tokens.accent } else { Color32::WHITE }, Stroke::new(1.0, Color32::from_black_alpha(200)));
            if resp.hovered() && !mine {
                ctx.set_cursor_icon(egui::CursorIcon::Grab);
                resp.clone().on_hover_text_at_pointer(format!("{text} · drag to change, double-click to remove"));
            }
            if resp.drag_started() {
                let merge = format!("edit-level-point-{}-{}", l.id.0, ctx.cumulative_frame_nr());
                drag = Some(PointDrag { layer: l.id.0, index: i, time: k.time, merge });
            }
            if resp.dragged()
                && let Some(d) = drag.as_mut().filter(|d| d.layer == l.id.0 && d.index == i)
                && let Some(pos) = ptr
            {
                ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                let db = (frac_level((r.max.y - pos.y) / r.height().max(1.0)) * 10.0).round() / 10.0;
                let value = [db, (v[1] + db - v[0]).clamp(edit_sequence::SILENT_DB, 12.0)];
                // Sideways: whole frames, between the neighbours (a frame from each) and inside the clip.
                let fd = comp.frame_duration();
                let mut ct = if mods.shift { l.comp_time(d.time) } else { comp.frame_rate.snap_nearest(Tick::from_seconds_f64(tm.t(pos.x))) };
                let own = l.comp_time(d.time);
                // And outside the sound's fades and transitions.
                let (mut lo, mut hi) = point_room(comp, l).unwrap_or((l.in_point, l.out_point));
                for o in keys.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, o)| o) {
                    let oc = l.comp_time(o.time);
                    if oc < own {
                        lo = lo.max(oc + fd);
                    } else if oc > own {
                        hi = hi.min(oc - fd);
                    }
                }
                if lo <= hi {
                    ct = ct.clamp(lo, hi);
                } else {
                    ct = own;
                }
                let lt = l.layer_time(ct);
                if lt != d.time || (v[0] - db).abs() > 1e-9 {
                    let q = json!({"layer": l.id.0, "path": edit_sequence::LEVELS, "time": d.time.seconds(), "newTime": lt.seconds(), "value": value, "merge": d.merge});
                    match app.session.execute("keys.set", q) {
                        Ok(res) => {
                            if let Some(t) = res["layerTime"].as_f64() {
                                d.time = Tick::from_seconds_f64(t);
                            }
                        }
                        Err(e) => app.ui.status = e.to_string(),
                    }
                }
                resp.clone().on_hover_text_at_pointer(format!("{db:+.1} dB"));
            }
            if resp.drag_stopped() {
                drag = None;
                app.session.history.merge_key = None;
            }
            let select = json!({"keys": [{"layer": l.id.0, "prop": uid, "time": k.time.seconds()}]});
            if resp.double_clicked() {
                // Not the point the first click of this double-click just made on the line.
                let now = ctx.input(|i| i.time);
                let just: Option<(u64, f64, f64)> = ctx.data(|d| d.get_temp(added_id()));
                let fresh = just.is_some_and(|(jl, jt, at)| jl == l.id.0 && (jt - l.comp_time(k.time).seconds()).abs() < 0.5 && now - at < 0.8);
                if !fresh {
                    actions.push(("keys.select".into(), select.clone()));
                    actions.push(("keys.delete".into(), json!({})));
                }
            } else if resp.clicked() {
                actions.push(("keys.select".into(), select));
                app.ui.timeline.keys_focus = true;
            }
            if resp.clicked() || resp.drag_started() {
                ctx.data_mut(|d| d.remove::<(u64, f64, f64)>(added_id()));
            }
        }
    }
    ctx.data_mut(|m| match drag {
        Some(d) => {
            m.insert_temp(drag_id(), d);
        }
        None => m.remove::<PointDrag>(drag_id()),
    });
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
    pressed
}
