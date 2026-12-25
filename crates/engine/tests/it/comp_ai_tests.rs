//! `comp.aiOptions`, the `ai` object of `comp.new` / `comp.settings`, Render Queue
//! At render and the save note (commands/comp_ai.rs).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_project::comp_ai::{CompAi, Fill, Upscale};
use effectcraft_project::{Comp, ItemId};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// A session with a `w × h` 24 fps comp, open.
fn session(w: u32, h: u32) -> (Session, ItemId) {
    let mut s = Session::default();
    let id = s.execute("comp.new", json!({"name": "Main", "width": w, "height": h, "frameRate": 24, "duration": 2})).unwrap()["comp"].as_u64().unwrap();
    (s, ItemId(id))
}

fn comp(s: &Session, cid: ItemId) -> Comp {
    s.project.comp(cid).unwrap().clone()
}

fn steps(s: &Session) -> usize {
    s.history.undo.len()
}

#[test]
fn each_value_is_set_and_undone() {
    let (mut s, cid) = session(1920, 1080);
    let n = steps(&s);
    let r = s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "auto"})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    assert_eq!(comp(&s, cid).ai.as_ref(), Some(&CompAi { fill: Fill::Auto, ..CompAi::default() }));
    assert_eq!(r["fill"], json!("auto"));
    assert_eq!(r["upscale"], json!("off"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp(&s, cid).ai, None);
    // auto and render store and return off. With no footage and every option still default, the
    // project does not change, so there is no undo step. The reply names the replacement.
    for p in [json!({"upscale": "auto"}), json!({"upscale": "render"})] {
        let n = steps(&s);
        let mut p = p;
        p["comp"] = json!(cid.0);
        let r = s.execute("comp.aiOptions", p).unwrap();
        assert_eq!(steps(&s), n, "off was already stored");
        assert_eq!(comp(&s, cid).ai, None);
        assert_eq!(r["upscale"], json!("off"));
        assert_eq!(r["deprecated"], json!(true));
    }
    assert_eq!(s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "render"})).unwrap()["warnings"], json!(["renderQueue.setRenderSettings"]));
    // A model is stored. The upscale flag stays off, and a model-only call is not deprecated.
    let n = steps(&s);
    let r = s.execute("comp.aiOptions", json!({"comp": cid.0, "upscaleModel": "span"})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    assert_eq!(comp(&s, cid).ai.as_ref().map(|a| (a.upscale, a.upscale_model.as_str())), Some((Upscale::Off, "span")));
    assert_eq!(r["upscale"], json!("off"));
    assert!(r.get("deprecated").is_none(), "{r}");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp(&s, cid).ai, None);
    // Neural is the default quality (already set): no change, no step.
    let n = steps(&s);
    s.execute("comp.aiOptions", json!({"comp": cid.0, "fillQuality": "neural"})).unwrap();
    assert_eq!(steps(&s), n);
    // Everything back to Off stores nothing.
    s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "auto"})).unwrap();
    s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "off"})).unwrap();
    assert_eq!(comp(&s, cid).ai, None);
    // No field: a query, no step.
    let n = steps(&s);
    let r = s.execute("comp.aiOptions", json!({"comp": cid.0})).unwrap();
    assert_eq!(steps(&s), n);
    assert_eq!(r["fill"], json!("off"));
    assert_eq!(r["upscaleModel"], json!("auto"));
}

#[test]
fn uhd_resizes_and_stores_auto_in_one_undo_step() {
    let (mut s, cid) = session(1920, 1080);
    let n = steps(&s);
    s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "uhd", "upscaleModel": "compact"})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    let c = comp(&s, cid);
    assert_eq!((c.width, c.height), (3840, 2160));
    assert_eq!(c.ai.as_ref().map(|a| a.upscale), Some(Upscale::Off), "the flag is stored off");
    assert_eq!(c.ai.as_ref().map(|a| a.upscale_model.as_str()), Some("compact"));
    s.execute("edit.undo", json!({})).unwrap();
    let c = comp(&s, cid);
    assert_eq!((c.width, c.height), (1920, 1080));
    assert_eq!(c.ai, None);
}

/// Good is accepted (one undo step, undone in one).
#[test]
fn good_quality_is_set_and_undone_in_one_step() {
    let (mut s, cid) = session(1920, 1080);
    let n = steps(&s);
    let r = s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "auto", "fillQuality": "good"})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    assert_eq!(r["fillQuality"], json!("good"));
    assert_eq!(comp(&s, cid).ai.map(|a| (a.fill, a.fill_quality)), Some((Fill::Auto, effectcraft_project::comp_ai::FillQuality::Good)));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp(&s, cid).ai, None);
}

/// Best is accepted now (Flow Retime's Quality ▸ Best); bad values are refused.
#[test]
fn best_quality_is_accepted_and_bad_values_are_refused() {
    let (mut s, cid) = session(1920, 1080);
    let n = steps(&s);
    assert!(s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "sometimes"})).is_err());
    assert!(s.execute("comp.aiOptions", json!({"comp": cid.0, "fillQuality": "great"})).is_err());
    assert!(s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "8k"})).is_err());
    assert!(s.execute("comp.aiOptions", json!({"comp": cid.0, "upscaleModel": "nope"})).is_err());
    assert_eq!(steps(&s), n, "no step");
    assert_eq!(comp(&s, cid).ai, None);
    let r = s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "auto", "fillQuality": "best"})).unwrap();
    assert_eq!(r["fillQuality"], json!("best"));
    assert_eq!(comp(&s, cid).ai.map(|a| a.fill_quality), Some(effectcraft_project::comp_ai::FillQuality::Best));
    s.execute("comp.settings", json!({"comp": cid.0, "ai": {"fillQuality": "good"}})).unwrap();
    assert_eq!(comp(&s, cid).ai.map(|a| a.fill_quality), Some(effectcraft_project::comp_ai::FillQuality::Good));
}

#[test]
fn comp_settings_with_ai_is_one_undo_step() {
    let (mut s, cid) = session(1920, 1080);
    let n = steps(&s);
    s.execute("comp.settings", json!({"comp": cid.0, "name": "Renamed", "width": 1280, "height": 720, "ai": {"fill": "auto", "upscale": "render"}})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    let c = comp(&s, cid);
    assert_eq!((c.width, c.ai.as_ref().map(|a| (a.fill, a.upscale))), (1280, Some((Fill::Auto, Upscale::Off))));
    s.execute("edit.undo", json!({})).unwrap();
    let c = comp(&s, cid);
    assert_eq!((c.width, c.ai), (1920, None));
    // Whole composition to 4K UHD from the dialog: the settings, then the resize, one step.
    let n = steps(&s);
    let r = s.execute("comp.settings", json!({"comp": cid.0, "width": 1920, "height": 1080, "ai": {"upscale": "uhd"}})).unwrap();
    assert_eq!(steps(&s), n + 1, "one undo step");
    assert_eq!(r["width"], json!(3840));
    let c = comp(&s, cid);
    assert_eq!((c.width, c.height, c.ai.as_ref().map(|a| a.upscale)), (3840, 2160, None));
    // A new comp with options stores them.
    let id = s.execute("comp.new", json!({"name": "New", "ai": {"fill": "auto"}})).unwrap()["comp"].as_u64().unwrap();
    assert_eq!(comp(&s, ItemId(id)).ai.map(|a| a.fill), Some(Fill::Auto));
}

#[test]
fn at_render_gives_new_queue_items_ai_upscale_output() {
    let (mut s, cid) = session(1920, 1080);
    let before = s.execute("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(before["settings"].get("ai_upscale").is_none_or(Value::is_null), "{before}");
    s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "render", "upscaleModel": "compact"})).unwrap();
    s.execute("renderQueue.add", json!({"comp": cid.0})).unwrap();
    let q = &s.project.render_queue;
    assert_eq!(q[0].settings.ai_upscale, None, "items already queued are untouched");
    assert_eq!(q[1].settings.ai_upscale, None, "At render no longer stamps a queue item");
    // An explicit choice wins.
    s.execute("renderQueue.add", json!({"comp": cid.0, "aiUpscale": "off"})).unwrap();
    assert_eq!(s.project.render_queue[2].settings.ai_upscale, None);
    // 960 × 540 needs 4× for 4K UHD.
    let (mut s, cid) = session(960, 540);
    s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "render", "upscaleModel": "span"})).unwrap();
    s.execute("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert_eq!(s.project.render_queue[0].settings.ai_upscale, None);
}

#[test]
fn the_save_note_names_composition_ai_options() {
    let (mut s, cid) = session(1920, 1080);
    let (_, dropped) = effectcraft_engine::fork_compat::features(&s.project);
    assert!(!dropped.contains(&"Timeline Settings ▸ AI"), "{dropped:?}");
    s.execute("comp.aiOptions", json!({"comp": cid.0, "fill": "auto"})).unwrap();
    let (blocking, dropped) = effectcraft_engine::fork_compat::features(&s.project);
    assert!(blocking.is_empty(), "{blocking:?}");
    assert!(dropped.contains(&"Timeline Settings ▸ AI"), "{dropped:?}");
    let note = effectcraft_engine::fork_compat::save_note(&blocking, &dropped, true).unwrap_or_default();
    assert!(note.contains("Timeline Settings ▸ AI"), "{note}");
}

#[test]
fn comp_settings_and_new_mark_deprecated_case_insensitively() {
    let (mut s, cid) = session(1920, 1080);
    let r = s.execute("comp.new", json!({"name": "Case", "width": 640, "height": 360, "ai": {"upscale": "AUTO"}})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    let r = s.execute("comp.settings", json!({"comp": cid.0, "ai": {"upscale": "RENDER"}})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    assert_eq!(r["warnings"], json!(["renderQueue.setRenderSettings"]));
}
