//! Hollistic: `clip.addTitle {style}` — the ready-made title and lower-third styles are ordinary
//! text and shape clips, linked, on free tracks at the playhead, in one undo step.

use effectcraft_engine::Session;
use effectcraft_project::{Layer, LayerId, LayerSource};
use serde_json::json;

fn session() -> Session {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    s
}

fn layer(s: &Session, id: u64) -> Layer {
    s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone()
}

#[test]
fn every_style_adds_editable_linked_clips_in_one_undo_step() {
    let list = session().execute("titles.styles", json!({})).unwrap();
    let styles = list.as_array().unwrap().clone();
    assert!(styles.iter().filter(|s| s["group"] == "title").count() >= 8);
    assert!(styles.iter().filter(|s| s["group"] == "lowerThird").count() >= 6);
    for st in &styles {
        let id = st["id"].as_str().unwrap();
        let mut s = session();
        let (n, before) = (s.history.undo.len(), s.active_comp().unwrap().layers.len());
        let r = s.execute("clip.addTitle", json!({"style": id, "time": 2.0, "text": "Hello"})).unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(s.history.undo.len(), n + 1, "{id}: one undo step");
        let ids: Vec<u64> = r["layers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(s.active_comp().unwrap().layers.len(), before + ids.len(), "{id}");
        let parts: Vec<Layer> = ids.iter().map(|i| layer(&s, *i)).collect();
        let link = parts[0].clip.as_ref().unwrap().link;
        assert!(link.is_some(), "{id}: linked");
        let mut lanes = vec![];
        for l in &parts {
            let c = l.clip.as_ref().unwrap();
            assert_eq!(c.link, link, "{id} {}", l.name);
            lanes.push(c.video.unwrap());
            assert_eq!(l.in_point, effectcraft_time::Tick::from_seconds_f64(2.0), "{id} {}", l.name);
            // Ordinary clips: a text layer or a shape layer, nothing locked.
            assert!(!l.switches.locked);
            assert!(matches!(l.source, LayerSource::Text | LayerSource::Shape), "{id} {}: {:?}", l.name, l.source);
        }
        lanes.dedup();
        assert_eq!(lanes.len(), parts.len(), "{id}: one track each");
        // The caller's words replace the first text part's.
        let first = layer(&s, r["layer"].as_u64().unwrap());
        let doc = first.props.prop("text/sourceText").unwrap().value.clone();
        assert!(format!("{doc:?}").contains("Hello"), "{id}: {doc:?}");
        // The frame draws something there.
        let cid = s.active_comp_id().unwrap();
        let (_, _, px) = s.render_rgba8(cid, effectcraft_time::Tick::from_seconds_f64(3.5), 320).unwrap();
        assert!(px.as_chunks::<4>().0.iter().any(|p| p[0] > 100 || p[1] > 100 || p[2] > 100), "{id}: nothing drawn");
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.active_comp().unwrap().layers.len(), before, "{id}: undo takes it all away");
    }
}

#[test]
fn an_unknown_style_lists_the_styles_and_adds_nothing() {
    let mut s = session();
    let n = s.active_comp().unwrap().layers.len();
    let e = s.execute("clip.addTitle", json!({"style": "sparkles"})).unwrap_err().to_string();
    assert!(e.contains("boxed") && e.contains("ltNews"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
}

/// A second style at the same time goes on the tracks above the first; a vertical sequence keeps
/// the words in the frame.
#[test]
fn styles_take_free_tracks_and_fit_a_vertical_frame() {
    let mut s = session();
    let a = s.execute("clip.addTitle", json!({"style": "ltTwoTone", "time": 0.0})).unwrap();
    let b = s.execute("clip.addTitle", json!({"style": "ltTwoTone", "time": 0.0})).unwrap();
    let top = |r: &serde_json::Value, s: &Session| {
        r["layers"].as_array().unwrap().iter().map(|v| layer(s, v.as_u64().unwrap()).clip.unwrap().video.unwrap()).max().unwrap()
    };
    let low = |r: &serde_json::Value, s: &Session| {
        r["layers"].as_array().unwrap().iter().map(|v| layer(s, v.as_u64().unwrap()).clip.unwrap().video.unwrap()).min().unwrap()
    };
    assert!(low(&b, &s) > top(&a, &s), "the second above the first");
    let mut v = Session::default();
    v.execute("project.setup", json!({"name": "Story", "width": 1080, "height": 1920, "frameRate": 30, "duration": 10})).unwrap();
    let r = v.execute("clip.addTitle", json!({"style": "cinematic", "time": 0.0})).unwrap();
    assert!(r["layer"].as_u64().is_some());
    // Drawn over black: the words light the middle of the frame and never reach its sides.
    let cid = v.active_comp_id().unwrap();
    let (w, h, px) = v.render_rgba8(cid, effectcraft_time::Tick::from_seconds_f64(1.5), 0).unwrap();
    let lit = |x: u32, y: u32| px.get(((y * w + x) * 4) as usize).is_some_and(|v| *v > 60);
    let band = h / 2 - 60..h / 2 + 60;
    assert!(band.clone().any(|y| (0..w).any(|x| lit(x, y))), "the words are drawn");
    assert!(band.clone().all(|y| !lit(0, y) && !lit(1, y) && !lit(w - 1, y) && !lit(w - 2, y)), "the words fit the width");
}

/// A lower third's Titles tile shows the region around its parts, so its
/// words fill far more of the tile than in the whole frame (they were a few pixels tall in its
/// bottom-left corner); a title's tile keeps the whole frame.
#[test]
fn a_lower_third_tile_shows_its_parts_up_close() {
    use effectcraft_engine::previews::{self, PREVIEW_H, PREVIEW_W, title_styles};
    let white = |rgb: &[u8]| rgb.as_chunks::<3>().0.iter().filter(|p| p.iter().all(|v| *v > 90)).count();
    let whole = |params: serde_json::Value| {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "Preview", "width": 640, "height": 360, "frameRate": 30, "duration": 10})).unwrap();
        let mut q = params;
        q["time"] = json!(0.0);
        q["duration"] = json!(3.0);
        s.execute("clip.addTitle", q).unwrap();
        let cid = s.active_comp_id().unwrap();
        let (w, h, rgba) = s.render_rgba8(cid, effectcraft_time::Tick::from_seconds_f64(1.5), PREVIEW_W as u32).unwrap();
        assert_eq!((w as usize, h as usize), (PREVIEW_W, PREVIEW_H));
        rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect::<Vec<u8>>()
    };
    let mut lower: Vec<serde_json::Value> = vec![json!({"preset": "lowerThird"})];
    lower.extend(title_styles::STYLES.iter().filter(|s| s.group == title_styles::StyleGroup::LowerThird).map(|s| json!({"style": s.id})));
    for params in lower {
        let tile = previews::title(&params).unwrap();
        assert_eq!(tile.len(), PREVIEW_W * PREVIEW_H * 3);
        let (near, far) = (white(&tile), white(&whole(params.clone())));
        assert!(near > 0, "{params}: the words show in the tile");
        let k = if params["style"] == "ltAccent" { 3.0 } else { 1.5 };
        assert!(near as f64 >= k * far as f64, "{params}: {near} light pixels in the tile vs {far} in the whole frame");
    }
    let (near, far) = (white(&previews::title(&json!({"style": "cinematic"})).unwrap()), white(&whole(json!({"style": "cinematic"}))));
    assert!((near as f64) < 1.5 * far as f64 + 20.0, "{near} vs {far}");
}

mod title_tests {
    use effectcraft_engine::Session;
    use effectcraft_keyframe::Keyframe;
    use effectcraft_project::{Layer, LayerId};
    use effectcraft_time::Tick;
    use serde_json::{Value, json};

    fn t(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }
    fn session() -> Session {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        s
    }
    fn layer(s: &Session, id: LayerId) -> Layer {
        s.active_comp().unwrap().layer(id).unwrap().clone()
    }
    fn val(s: &Session, id: LayerId, path: &str, at: f64) -> Vec<f64> {
        let l = layer(s, id);
        l.props.prop(path).unwrap().value_at(l.layer_time(t(at))).components()
    }
    fn keys(s: &Session, id: LayerId, path: &str) -> Vec<Keyframe> {
        layer(s, id).props.prop(path).unwrap().keys.clone()
    }
    fn close(a: &[f64], b: &[f64], eps: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= eps)
    }
    fn styled(s: &mut Session, style: &str) -> Vec<(String, LayerId)> {
        let r = s.execute("clip.addTitle", json!({"style": style, "time": 2.0, "duration": 4.0})).unwrap();
        r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).map(|id| (layer(s, id).name.clone(), id)).collect()
    }
    fn part(parts: &[(String, LayerId)], name: &str) -> LayerId {
        parts.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no part {name}: {parts:?}")).1
    }
    fn apply(s: &mut Session, id: LayerId, preset: &str, edge: &str) -> Value {
        s.execute("anim.applyInOut", json!({"layers": [id.0], "preset": preset, "edge": edge})).unwrap_or_else(|e| panic!("{preset} {edge}: {e}"))
    }
    fn words(s: &Session, id: LayerId) -> String {
        match &layer(s, id).props.prop("text/sourceText").unwrap().value {
            effectcraft_keyframe::Value::Text(d) => d.text.clone(),
            v => panic!("not text: {v:?}"),
        }
    }
    fn styled_text(s: &mut Session, style: &str, text: &str) -> Vec<(String, LayerId)> {
        let r = s.execute("clip.addTitle", json!({"style": style, "time": 2.0, "text": text})).unwrap();
        r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).map(|id| (layer(s, id).name.clone(), id)).collect()
    }

    #[test]
    fn pop_in_on_a_boxed_title_moves_text_and_box_as_one() {
        let mut s = session();
        let parts = styled(&mut s, "boxed");
        let (bx, text) = (part(&parts, "Box"), part(&parts, "Title"));
        let before = keys(&s, text, "transform/opacity");
        assert!(layer(&s, text).clip.as_ref().unwrap().style_in.is_some());
        let steps = s.history.undo.len();
        let r = apply(&mut s, text, "pop", "in");
        assert_eq!(r["clips"].as_array().unwrap().len(), 2);
        assert_eq!(s.history.undo.len(), steps + 1);
        for at in [2.1, 2.3] {
            for path in ["transform/opacity", "transform/scale"] {
                let (a, b) = (val(&s, text, path, at), val(&s, bx, path, at));
                assert!(close(&a, &b, 0.01), "{path} at {at}: text {a:?} box {b:?}");
            }
        }
        assert!(val(&s, text, "transform/opacity", 2.1)[0] > 0.0);
        assert!(close(&val(&s, text, "transform/opacity", 4.0), &[100.0], 0.01));
        assert!(close(&val(&s, bx, "transform/scale", 4.0)[..2], &[100.0, 100.0], 0.01));
        assert!(val(&s, text, "transform/opacity", 5.95)[0] < 50.0);
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(keys(&s, text, "transform/opacity"), before);
        assert!(layer(&s, text).clip.as_ref().unwrap().style_in.is_some());
        assert!(layer(&s, text).clip.as_ref().unwrap().anim_in.is_none());
    }

    #[test]
    fn zoom_in_on_a_badge_scales_text_and_circle_alike() {
        let mut s = session();
        let parts = styled(&mut s, "badge");
        let (circle, text) = (part(&parts, "Circle"), part(&parts, "Text"));
        apply(&mut s, circle, "zoomIn", "in");
        for at in [2.1, 2.2, 2.4] {
            let (a, b) = (val(&s, text, "transform/scale", at), val(&s, circle, "transform/scale", at));
            assert!(close(&a, &b, 0.01));
            let (a, b) = (val(&s, text, "transform/opacity", at), val(&s, circle, "transform/opacity", at));
            assert!(close(&a, &b, 0.01));
        }
        apply(&mut s, circle, "none", "in");
        assert!(close(&val(&s, circle, "transform/scale", 2.0)[..2], &[100.0, 100.0], 0.01));
        assert!(close(&val(&s, text, "transform/opacity", 2.0), &[100.0], 0.01));
    }

    #[test]
    fn out_spin_replaces_the_styles_fade_out() {
        let mut s = session();
        let parts = styled(&mut s, "boxed");
        let (bx, text) = (part(&parts, "Box"), part(&parts, "Title"));
        let r = apply(&mut s, text, "spin", "out");
        let len = r["clips"][0]["duration"].as_f64().unwrap();
        let at = 6.0 - len / 2.0;
        for path in ["transform/opacity", "transform/scale", "transform/rotation"] {
            let (a, b) = (val(&s, text, path, at), val(&s, bx, path, at));
            assert!(close(&a, &b, 0.01));
        }
        assert!(val(&s, text, "transform/rotation", 5.99)[0].abs() > 1.0);
        assert!(close(&val(&s, text, "transform/opacity", 6.0 - len - 0.05), &[100.0], 0.01));
        assert!(val(&s, text, "transform/opacity", 2.1)[0] < 1.0);
        assert!(layer(&s, text).clip.as_ref().unwrap().style_in.is_some());
        assert!(layer(&s, text).clip.as_ref().unwrap().style_out.is_none());
    }

    #[test]
    fn a_lower_thirds_text_fills_name_then_role() {
        let mut s = session();
        let parts = styled_text(&mut s, "ltAccent", "Dwight\nSales");
        assert_eq!(words(&s, part(&parts, "Name")), "Dwight");
        assert_eq!(words(&s, part(&parts, "Role")), "Sales");
        let mut s = session();
        let parts = styled_text(&mut s, "ltAccent", "Dwight\r\nSales\nNorth");
        assert_eq!(words(&s, part(&parts, "Name")), "Dwight");
        assert_eq!(words(&s, part(&parts, "Role")), "Sales\nNorth");
    }

    #[test]
    fn one_line_sets_the_name_and_leaves_the_role_out() {
        let mut s = session();
        let parts = styled_text(&mut s, "ltAccent", "Dwight");
        assert_eq!(words(&s, part(&parts, "Name")), "Dwight");
        assert!(!parts.iter().any(|(name, _)| name == "Role"), "no sample words nobody typed: {parts:?}");
    }

    #[test]
    fn a_style_with_one_text_part_keeps_the_whole_text() {
        let mut s = session();
        let parts = styled_text(&mut s, "cinematic", "A\nB");
        assert_eq!(words(&s, part(&parts, "Title")), "A\nB");
    }

    #[test]
    fn style_marks_survive_save_load_and_a_split_tail_takes_an_in_animation() {
        let mut s = session();
        let parts = styled(&mut s, "boxed");
        let (bx, text) = (part(&parts, "Box"), part(&parts, "Title"));
        let json = s.project.to_json();
        let p = effectcraft_project::Project::from_json(&json).unwrap();
        let m = p.comp(s.active_comp_id().unwrap()).unwrap().layer(text).unwrap().clip.clone().unwrap();
        assert_eq!((m.style_in, m.style_out), (layer(&s, text).clip.unwrap().style_in, layer(&s, text).clip.unwrap().style_out));
        let old = json.replace("\"style_in\"", "\"x_in\"").replace("\"style_out\"", "\"x_out\"");
        let p = effectcraft_project::Project::from_json(&old).unwrap();
        let m = p.comp(s.active_comp_id().unwrap()).unwrap().layer(text).unwrap().clip.clone().unwrap();
        assert_eq!((m.style_in, m.style_out), (None, None));
        s.execute("clip.split", json!({"layers": [bx.0, text.0], "time": 4.0})).unwrap();
        let tails: Vec<LayerId> = s
            .active_comp()
            .unwrap()
            .layers
            .iter()
            .filter(|l| l.in_point == t(4.0) && l.clip.as_ref().is_some_and(|c| c.style_in.is_some()))
            .map(|l| l.id)
            .collect();
        assert_eq!(tails.len(), 2);
        apply(&mut s, tails[0], "pop", "in");
        for at in [4.1, 4.3] {
            for path in ["transform/opacity", "transform/scale"] {
                let (a, b) = (val(&s, tails[0], path, at), val(&s, tails[1], path, at));
                assert!(close(&a, &b, 0.01));
            }
        }
        assert!(close(&val(&s, tails[0], "transform/opacity", 5.0), &[100.0], 0.01));
        assert!(val(&s, text, "transform/opacity", 2.1)[0] < 1.0);
    }
}

/// A title's outline is behind its letters: over them it ate half its width into the fill.
#[test]
fn a_titles_outline_is_behind_its_letters() {
    use effectcraft_engine::keyframe::Value as V;
    let styles = session().execute("titles.styles", json!({})).unwrap();
    let mut asks = vec![json!({"text": "Hi"}), json!({"preset": "lowerThird"})];
    asks.extend(styles.as_array().unwrap().iter().map(|s| json!({"style": s["id"]})));
    let mut outlined = 0;
    for p in asks {
        let mut s = session();
        let r = s.execute("clip.addTitle", p.clone()).unwrap();
        let ids: Vec<u64> = r["layers"].as_array().map_or_else(|| vec![r["layer"].as_u64().unwrap()], |a| a.iter().filter_map(|v| v.as_u64()).collect());
        for id in ids {
            let l = layer(&s, id);
            let Some(V::Text(doc)) = l.props.prop("text/sourceText").map(|p| p.value.clone()) else { continue };
            if doc.apply_stroke && doc.stroke_width > 0.0 {
                outlined += 1;
                assert!(!doc.stroke_over_fill, "{p} {}", l.name);
            }
        }
    }
    assert!(outlined >= 3, "titles with an outline were checked: {outlined}");
}
