//! Title presets, the built-in lower third as a clip, end credits.

use effectcraft_engine::Session;
use effectcraft_geom::Vec3;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{ItemId, LayerId};
use effectcraft_render::EvalCtx;
use effectcraft_time::Tick;
use serde_json::json;

fn session(w: u32, h: u32) -> Session {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 120, "width": w, "height": h})).unwrap();
    s
}

fn cid(s: &Session) -> ItemId {
    s.active_comp_id().unwrap()
}

/// A text layer's ink in comp space `[x0, y0, x1, y1]` at time `t`.
fn ink(s: &Session, id: u64, t: f64) -> [f64; 4] {
    let c = cid(s);
    let comp = s.project.comp(c).unwrap();
    let ctx = EvalCtx::new(&s.project, c, comp, Tick::from_seconds_f64(t));
    let l = comp.layer(LayerId(id)).unwrap();
    let b = effectcraft_render::content_bounds(&ctx, l).expect("ink");
    let m = ctx.world_matrix(l);
    let mut r = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] {
        let q = m.apply(Vec3::from([p[0], p[1], 0.0]));
        r = [r[0].min(q.x), r[1].min(q.y), r[2].max(q.x), r[3].max(q.y)];
    }
    r
}

fn text_doc(s: &Session, id: u64) -> effectcraft_engine::keyframe::TextDoc {
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap();
    let KV::Text(d) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    d.as_ref().clone()
}

#[test]
fn each_title_preset_lands_inside_the_title_safe_area_with_its_style() {
    for (w, h) in [(1920u32, 1080u32), (1280, 720)] {
        let mut s = session(w, h);
        let (w, h) = (f64::from(w), f64::from(h));
        let mut first = 0;
        for (i, (preset, justify)) in [("lowerThird", "left"), ("centred", "center"), ("captionSafe", "center")].into_iter().enumerate() {
            let t = 10.0 * i as f64;
            let id = s.execute("clip.addTitle", json!({"preset": preset, "time": t, "duration": 3.0})).unwrap()["layer"].as_u64().unwrap();
            if i == 0 {
                first = id;
            }
            let b = ink(&s, id, t + 1.0);
            assert!(b[0] >= 0.1 * w - 1.0 && b[2] <= 0.9 * w + 1.0, "{preset} {w}: x {b:?}");
            assert!(b[1] >= 0.1 * h - 1.0 && b[3] <= 0.9 * h + 1.0, "{preset} {h}: y {b:?}");
            let d = text_doc(&s, id);
            assert_eq!(format!("{:?}", d.justify).to_ascii_lowercase(), justify, "{preset}");
            assert!(d.apply_stroke, "{preset} keeps the readable stroke");
        }
        // The lower third sits in the lower left, as two lines.
        let b = ink(&s, first, 1.0);
        assert!(b[0] < 0.3 * w && b[1] > 0.6 * h, "{b:?}");
        assert_eq!(text_doc(&s, first).text, "Name\nTitle");
    }
}

#[test]
fn a_preset_takes_the_callers_text_size_and_rejects_an_unknown_name() {
    let mut s = session(1920, 1080);
    let id = s.execute("clip.addTitle", json!({"preset": "centred", "text": "Hello", "size": 50.0})).unwrap()["layer"].as_u64().unwrap();
    let d = text_doc(&s, id);
    assert_eq!((d.text.as_str(), d.size), ("Hello", 50.0));
    assert!(s.execute("clip.addTitle", json!({"preset": "nope"})).is_err());
}

#[test]
fn the_built_in_lower_third_is_one_clip_whose_controls_edit_its_name_and_title() {
    let mut s = session(1920, 1080);
    let items0 = s.project.items.len();
    let r = s.execute("clip.addTemplate", json!({"id": "lower-third", "time": 2.0})).unwrap();
    let layer = LayerId(r["layer"].as_u64().unwrap());
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.layers.len(), 1, "one clip");
    assert_eq!(comp.layer(layer).unwrap().in_point, Tick::from_seconds_f64(2.0));
    let inner = ItemId(r["comp"].as_u64().unwrap());
    let tc = s.project.comp(inner).unwrap();
    assert!(!tc.layers.iter().any(|l| l.name.starts_with("Preview Background")), "no preview background");
    assert!(tc.essential.as_ref().is_some_and(|e| e.flat().iter().any(|c| c.name == "Name")));
    s.execute("essential.set", json!({"layer": layer.0, "control": "Name", "value": "Jane Doe"})).unwrap();
    s.execute("essential.set", json!({"layer": layer.0, "control": "Title", "value": "Editor"})).unwrap();
    let l = s.active_comp().unwrap().layer(layer).unwrap();
    assert_eq!(effectcraft_project::essential::overridden(l).len(), 2);
    // Two undos take the two control edits back, a third the whole clip with its import.
    for _ in 0..3 {
        s.execute("edit.undo", json!({})).unwrap();
    }
    assert_eq!((s.active_comp().unwrap().layers.len(), s.project.items.len()), (0, items0));
}

#[test]
fn one_undo_removes_the_whole_lower_third_clip() {
    let mut s = session(1920, 1080);
    let items0 = s.project.items.len();
    s.execute("clip.addTemplate", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((s.active_comp().unwrap().layers.len(), s.project.items.len()), (0, items0));
}

const CREDITS: &str = "Directed by: Alex Rivera\nProduced by: Sam Lee\n\nCast\nLead: Jordan Park\nSupporting: Riley Chen\n\nMusic by: Casey Moore";

fn pos_keys(s: &Session, id: u64) -> Vec<(Tick, [f64; 3])> {
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap();
    l.props
        .prop("transform/position")
        .unwrap()
        .keys
        .iter()
        .map(|k| match k.value {
            KV::Vec3(v) => (k.time, v),
            ref o => panic!("{o:?}"),
        })
        .collect()
}

#[test]
fn a_credits_roll_enters_at_the_clips_start_and_has_left_at_its_end() {
    let mut s = session(1280, 720);
    let r = s.execute("clip.addCredits", json!({"text": CREDITS, "mode": "roll", "time": 3.0, "duration": 10.0})).unwrap();
    let ids: Vec<u64> = r["layers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(ids.len(), 3, "headings, roles and names");
    let comp = s.active_comp().unwrap();
    let h = 720.0;
    let mut lanes = vec![];
    for id in &ids {
        let l = comp.layer(LayerId(*id)).unwrap();
        assert_eq!((l.in_point, l.out_point), (Tick::from_seconds_f64(3.0), Tick::from_seconds_f64(13.0)));
        lanes.push(l.clip.as_ref().unwrap().video.unwrap());
        let k = pos_keys(&s, *id);
        assert_eq!(k.len(), 2);
        assert_eq!((k[0].0, k[1].0), (Tick::ZERO, Tick::from_seconds_f64(10.0)));
        assert!(k[0].1[1] > h && k[1].1[1] < 0.0, "starts below the frame, ends above it: {k:?}");
        assert_eq!(k[0].1[0], k[1].1[0], "a roll moves straight up");
        // The first line enters at the start: its ink is below the frame; the last line's ink has left at the end.
        let start = ink(&s, *id, 3.0);
        let end = ink(&s, *id, 12.999);
        assert!(start[1] >= h - 0.5, "ink top {start:?}");
        assert!(end[3] <= 0.5, "ink bottom {end:?}");
        assert!(start[0] >= 0.1 * 1280.0 - 1.0 && start[2] <= 0.9 * 1280.0 + 1.0, "inside the safe width {start:?}");
    }
    lanes.sort_unstable();
    lanes.dedup();
    assert_eq!(lanes.len(), 3, "each column on its own track");
    // Roles are right-aligned left of the centre gap, names left-aligned right of it.
    let roles = ink(&s, ids[1], 8.0);
    let names = ink(&s, ids[2], 8.0);
    assert!(roles[2] < 640.0 && names[0] > 640.0, "{roles:?} {names:?}");
}

#[test]
fn a_credits_crawl_moves_horizontally_and_a_speed_sets_its_length() {
    let mut s = session(1280, 720);
    let r = s.execute("clip.addCredits", json!({"text": CREDITS, "mode": "crawl", "time": 0.0, "speed": 200.0})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    let k = pos_keys(&s, id);
    assert_eq!(k[0].1[1], k[1].1[1], "a crawl keeps its height");
    assert!(k[0].1[0] > 1280.0 && k[1].1[0] < 0.0);
    let start = ink(&s, id, 0.0);
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap();
    let len = (l.out_point - l.in_point).seconds();
    let end = ink(&s, id, len - 0.001);
    assert!(start[0] >= 1280.0 - 0.5, "enters from the right: {start:?}");
    assert!(end[2] <= 0.5, "has left on the left: {end:?}");
    let width = start[2] - start[0];
    assert!((len - (1280.0 + width) / 200.0).abs() < 1.0, "{len} s for {width} px");
    assert!(start[1] > 0.6 * 720.0 && end[3] < 0.9 * 720.0 + 1.0, "in the lower title-safe band");
}

#[test]
fn editing_the_credits_text_rebuilds_the_clip_once_keeping_its_timing() {
    let mut s = session(1280, 720);
    let r = s.execute("clip.addCredits", json!({"text": CREDITS, "time": 4.0, "duration": 9.0})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    let before = s.history.undo.len();
    let text = effectcraft_engine::credits_text(s.active_comp().unwrap(), LayerId(id)).unwrap();
    assert_eq!(text, CREDITS);
    let r = s.execute("clip.setCredits", json!({"layers": [id], "text": "Directed by: Someone Else\nMusic by: Casey Moore"})).unwrap();
    assert_eq!(s.history.undo.len(), before + 1, "one undo step");
    let ids: Vec<u64> = r["layers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(ids.len(), 2, "no headings left: roles and names");
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.layers.len(), 2, "the old layers are gone");
    for i in &ids {
        let l = comp.layer(LayerId(*i)).unwrap();
        assert_eq!((l.in_point, l.out_point), (Tick::from_seconds_f64(4.0), Tick::from_seconds_f64(13.0)));
    }
    assert!(effectcraft_engine::credits_text(comp, LayerId(ids[0])).unwrap().contains("Someone Else"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 3);
    assert!(s.active_comp().unwrap().layer(LayerId(id)).is_some());
}

#[test]
fn credits_refuse_empty_text_and_an_unknown_mode_and_have_a_layer_new_row() {
    let mut s = session(640, 360);
    assert!(s.execute("clip.addCredits", json!({"text": "  \n "})).is_err());
    assert!(s.execute("clip.addCredits", json!({"mode": "spin"})).is_err());
    s.execute("clip.addCredits", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layers.len() >= 2, "the sample text builds");
    let row = effectcraft_engine::menus::entries().into_iter().any(|(path, e)| e.command == "clip.addCredits" && path == ["Clip", "New"]);
    assert!(row, "Clip > New > Credits");
}

// ----------------------------------------------------------------

fn credits_ids(r: &serde_json::Value) -> Vec<u64> {
    r["layers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect()
}

/// Review: a rebuild used to drop what the user added to the credits layers by hand.
#[test]
fn editing_the_credits_text_keeps_the_effects_and_looks_the_user_gave_its_layers() {
    let mut s = session(1280, 720);
    let ids = credits_ids(&s.execute("clip.addCredits", json!({"text": CREDITS, "time": 0.0, "duration": 8.0})).unwrap());
    let names = ids[2];
    s.execute("effect.apply", json!({"layers": [names], "effect": "ec.blur.gaussian"})).unwrap();
    s.execute("layer.setText", json!({"layer": names, "font": "Georgia", "fill": "#FFCC00"})).unwrap();
    s.execute("layer.rename", json!({"layer": names, "name": "Names (gold)"})).unwrap();
    let gold = text_doc(&s, names).fill;
    let before = s.history.undo.len();
    let ids2 = credits_ids(&s.execute("clip.setCredits", json!({"layers": [names], "text": CREDITS.replace("Sam Lee", "Sam Leigh")})).unwrap());
    assert_eq!(s.history.undo.len(), before + 1);
    let comp = s.active_comp().unwrap();
    let l = comp.layers.iter().find(|l| l.name == "Names (gold)").expect("the renamed names layer");
    assert!(ids2.contains(&l.id.0));
    assert_eq!(l.effects().map_or(0, |e| e.groups().count()), 1, "the blur stays");
    let d = text_doc(&s, l.id.0);
    assert!(d.text.contains("Sam Leigh"), "{:?}", d.text);
    assert_eq!(d.font, "Georgia");
    assert_eq!(d.fill, gold);
    assert_ne!(gold, [1.0, 1.0, 1.0, 1.0], "the fill was changed from the white default");
    // The other columns kept their own look.
    let roles = comp.layers.iter().find(|l| l.name == "Credits (roles)").unwrap();
    assert!(roles.effects().map_or(0, |e| e.groups().count()) == 0);
    // Position is still the credits' own: it rolls through the clip.
    let k = pos_keys(&s, l.id.0);
    assert!(k[0].1[1] > 720.0 && k[1].1[1] < 0.0, "{k:?}");
}

/// Review: a copy of a credits clip carries the same tag; editing one must not delete the other.
#[test]
fn editing_a_copied_credits_clip_leaves_the_original_alone() {
    let mut s = session(1280, 720);
    let ids = credits_ids(&s.execute("clip.addCredits", json!({"text": CREDITS, "time": 0.0, "duration": 8.0})).unwrap());
    let r = s.execute("edit.duplicate", json!({"layers": ids.clone()})).unwrap();
    let comp = s.active_comp().unwrap();
    let copies: Vec<u64> = comp.layers.iter().map(|l| l.id.0).filter(|i| !ids.contains(i)).collect();
    assert_eq!(copies.len(), 3, "{r:?}");
    s.execute("clip.setCredits", json!({"layers": [copies[0]], "text": "Directed by: Someone Else"})).unwrap();
    let comp = s.active_comp().unwrap();
    for id in &ids {
        let l = comp.layer(LayerId(*id)).expect("the original clip's layers stay");
        assert_eq!(effectcraft_engine::credits_text(comp, l.id).unwrap(), CREDITS);
    }
    assert_eq!(comp.layers.len(), 3 + 2, "the original (3) and the edited copy (roles, names)");
}

/// Review: an empty text (the field cleared) used to delete the clip and then fail.
#[test]
fn clearing_the_credits_text_is_refused_and_leaves_the_clip() {
    let mut s = session(1280, 720);
    let ids = credits_ids(&s.execute("clip.addCredits", json!({"text": CREDITS})).unwrap());
    let before = (s.history.undo.len(), s.active_comp().unwrap().layers.clone());
    assert!(s.execute("clip.setCredits", json!({"layers": [ids[0]], "text": " \n "})).is_err());
    assert_eq!((s.history.undo.len(), s.active_comp().unwrap().layers.clone()), before, "nothing changed, no undo step");
}

/// Review: the tag lives in a user-visible comment; an edited comment fails safely.
#[test]
fn a_credits_layer_whose_comment_was_edited_is_no_longer_rebuilt() {
    let mut s = session(1280, 720);
    let ids = credits_ids(&s.execute("clip.addCredits", json!({"text": CREDITS})).unwrap());
    // The tag line broken on one layer: that layer is a plain text layer again, the others still rebuild.
    s.execute("layer.setComment", json!({"layers": [ids[0]], "comment": "my note"})).unwrap();
    assert!(effectcraft_engine::credits_text(s.active_comp().unwrap(), LayerId(ids[0])).is_none());
    assert!(s.execute("clip.setCredits", json!({"layers": [ids[0]], "text": "A: B"})).is_err());
    s.execute("clip.setCredits", json!({"layers": [ids[1]], "text": "A: B"})).unwrap();
    let comp = s.active_comp().unwrap();
    assert!(comp.layer(LayerId(ids[0])).is_some(), "the untagged layer is the user's now");
    assert_eq!(comp.layers.len(), 1 + 2);
}

/// "Lower Third with Bar" in a vertical (or square) sequence: the 1920 × 1080
/// template was fitted whole and centred, so its bar sat mid-frame (59 % down) and small. It now
/// fits the width with its title-safe bottom on the sequence's: the bar lies in the lower 15 % of
/// the title-safe area (40 % let the old centred bar, 59 % down, pass). 16:9 is
/// unchanged.
#[test]
fn a_lower_third_template_stays_low_in_a_vertical_sequence() {
    // The bar's centre in the template (1920 × 1080) once it has slid in, and the frame's edges.
    let place = |w: u32, h: u32| {
        let mut s = session(w, h);
        let r = s.execute("clip.addTemplate", json!({"id": "lower-third", "time": 0.0})).unwrap();
        let c = cid(&s);
        let comp = s.project.comp(c).unwrap();
        let ctx = EvalCtx::new(&s.project, c, comp, Tick::from_seconds_f64(2.0));
        let m = ctx.world_matrix(comp.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap());
        let at = |x: f64, y: f64| {
            let q = m.apply(Vec3::from([x, y, 0.0]));
            [q.x, q.y]
        };
        (at(520.0, 860.0), at(0.0, 0.0), at(1920.0, 1080.0))
    };
    let (bar, _, _) = place(1920, 1080);
    assert!((bar[0] - 520.0).abs() < 1e-6 && (bar[1] - 860.0).abs() < 1e-6, "16:9 as before: {bar:?}");
    for (w, h) in [(1080u32, 1920u32), (1080, 1080), (1080, 1350)] {
        let (bar, tl, br) = place(w, h);
        let (wf, hf) = (f64::from(w), f64::from(h));
        assert!(tl[0].abs() < 1e-6 && (br[0] - wf).abs() < 1e-6, "{w} × {h}: the template spans the width: {tl:?} {br:?}");
        let (safe_top, safe_bottom) = (0.1 * hf, 0.9 * hf);
        let low = safe_bottom - 0.15 * (safe_bottom - safe_top);
        assert!(
            bar[1] > low && bar[1] < safe_bottom,
            "{w} × {h}: the bar at {:.0} lies in the lower 15 % of the title-safe area ({low:.0} … {safe_bottom:.0})",
            bar[1]
        );
    }
}

/// Only the lower third goes to the bottom of a taller sequence: the other
/// templates `clip.addTemplate` takes (a centred title card, a square post, a logo reveal) were
/// moved down there too, off the frame's centre. They stay centred, as before.
#[test]
fn other_templates_stay_centred_in_a_vertical_sequence() {
    for id in ["title-card", "social-square", "logo-reveal"] {
        for (w, h) in [(1080u32, 1920u32), (1080, 1080)] {
            let mut s = session(w, h);
            let r = s.execute("clip.addTemplate", json!({"id": id, "time": 0.0})).unwrap();
            let c = cid(&s);
            let comp = s.project.comp(c).unwrap();
            let t = s.project.comp(ItemId(r["comp"].as_u64().unwrap())).unwrap();
            let ctx = EvalCtx::new(&s.project, c, comp, Tick::from_seconds_f64(2.0));
            let m = ctx.world_matrix(comp.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap());
            let q = m.apply(Vec3::from([f64::from(t.width) / 2.0, f64::from(t.height) / 2.0, 0.0]));
            assert!((q.x - f64::from(w) / 2.0).abs() < 1e-6 && (q.y - f64::from(h) / 2.0).abs() < 1e-6, "{id} in {w} × {h}: its centre at {q:?}");
        }
    }
}
