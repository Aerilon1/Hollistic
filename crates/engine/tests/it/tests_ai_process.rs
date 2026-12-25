//! File ▸ Interpret Footage ▸ AI Processing (commands/ai_process.rs).

use effectcraft_color::Label;
use effectcraft_project::{Footage, FootageKind, FrameProcess, ItemId, ItemKind, LayerId, LayerSource, Solid, build};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// A comp with a 1080p clip, a solid and an audio file.
fn setup() -> (Session, ItemId, LayerId, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "frameRate": 24, "duration": 10})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let (lid, item) = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "clip.mov".into(),
                kind: FootageKind::Video,
                width: 1920,
                height: 1080,
                frame_rate: FrameRate::FPS_24,
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
            let audio = Footage { path: "voice.wav".into(), kind: FootageKind::Audio, has_audio: true, ..Default::default() };
            p.add_item("voice", Label::Aqua, None, ItemKind::Footage(audio));
            p.add_item("red", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 100, height: 100, pixel_aspect: 1.0 }));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "clip", LayerSource::Footage { item }, (1920, 1080), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok((id, item))
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid, item)
}

fn chain(s: &Session, item: ItemId) -> Vec<FrameProcess> {
    match &s.project.item(item).unwrap().kind {
        ItemKind::Footage(f) => f.ai.clone(),
        _ => panic!("not footage"),
    }
}

fn find(s: &Session, name: &str) -> ItemId {
    *s.project.items.iter().find(|(_, it)| it.name == name).unwrap().0
}

/// The selected layer's footage gets the chain in one undo step; nothing else in the project
/// changes (the item keeps its size, the layer its scale); undo and redo; clearing.
#[test]
fn ai_process_sets_the_chain_in_one_undo_step_and_nothing_else() {
    let (mut s, _, _, item) = setup();
    let before = serde_json::to_value(&*s.project).unwrap();
    let steps = s.history.undo.len();
    // An upscale step is dropped. An upscale-only call changes nothing and does not clear a chain.
    let r = s.execute("footage.setAiProcessing", json!({"chain": [{"kind": "upscale", "model": "compact", "factor": 2}]})).unwrap();
    assert_eq!((r["items"][0].as_u64(), r["changed"].as_u64()), (Some(item.0), Some(0)), "{r}");
    assert_eq!(r["deprecated"], json!(true));
    assert_eq!(r["instead"], json!(["effect.apply ec.ai.upscale"]));
    assert!(chain(&s, item).is_empty());
    assert_eq!(s.history.undo.len(), steps);
    // Restore is kept, in order, and the upscale step beside it is dropped. Only the chain differs.
    let c = json!([{"kind": "restore", "method": "denoise", "params": {"strength": 0.5}}, {"kind": "upscale", "model": "compact", "factor": 4}]);
    let r = s.execute("footage.setAiProcessing", json!({"item": item.0, "chain": c})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    assert!(matches!(chain(&s, item).as_slice(), [FrameProcess::Restore { method, .. }] if method == "denoise"));
    assert_eq!(s.history.undo.len(), steps + 1);
    let mut cleared = (*s.project).clone();
    if let Some(ItemKind::Footage(f)) = cleared.item_mut(item).map(|x| &mut x.kind) {
        f.ai.clear();
    }
    assert_eq!(serde_json::to_value(&cleared).unwrap(), before);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(chain(&s, item).is_empty());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(chain(&s, item).len(), 1);
    let r = s.execute("footage.setAiProcessing", json!({"item": item.0, "chain": []})).unwrap();
    assert_eq!(r["changed"], 1);
    assert!(chain(&s, item).is_empty());
    match &s.project.item(item).unwrap().kind {
        ItemKind::Footage(f) => assert_eq!((f.width, f.height), (1920, 1080), "the declared size stays the file's"),
        _ => panic!("not footage"),
    }
}

/// Preview (the dialog) folds its changes into one undo step with a merge key.
#[test]
fn ai_process_previews_fold_into_one_step() {
    let (mut s, _, _, item) = setup();
    let steps = s.history.undo.len();
    for method in ["denoise", "deband", "denoise"] {
        s.execute("footage.setAiProcessing", json!({"item": item.0, "chain": [{"kind": "restore", "method": method}], "merge": "ai-process-dialog"})).unwrap();
    }
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(chain(&s, item).is_empty());
}

#[test]
fn ai_process_refuses_bad_chains_and_footage_without_pixels() {
    let (mut s, _, _, item) = setup();
    let err = |s: &mut Session, p: serde_json::Value| s.execute("footage.setAiProcessing", p).unwrap_err().to_string();
    let i = item.0;
    assert!(err(&mut s, json!({"item": i})).contains("chain"));
    assert!(err(&mut s, json!({"item": i, "chain": [{"kind": "upscale", "model": "nope", "factor": 2}]})).contains("unknown upscaling model"));
    assert!(err(&mut s, json!({"item": i, "chain": [{"kind": "upscale", "model": "compact", "factor": 3}]})).contains("factor"));
    assert!(
        err(&mut s, json!({"item": i, "chain": [{"kind": "upscale", "model": "compact", "factor": 2}, {"kind": "upscale", "model": "span", "factor": 2}]}))
            .contains("one upscaling")
    );
    assert!(err(&mut s, json!({"item": i, "chain": [{"kind": "restore", "method": "Bad Name"}]})).contains("restoration method"));
    assert!(err(&mut s, json!({"item": i, "chain": [{"kind": "sharpen"}]})).contains("chain"));
    // Audio and solids have no frames to process.
    let voice = find(&s, "voice").0;
    assert!(err(&mut s, json!({"item": voice, "chain": []})).contains("footage"));
    let red = find(&s, "red").0;
    assert!(err(&mut s, json!({"item": red, "chain": []})).contains("footage"));
    // 16K is the limit: 4× of a 4096-wide frame is too large.
    s.edit("big", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|x| &mut x.kind) {
            f.width = 4097;
        }
        Ok(())
    })
    .unwrap();
    // An upscale step is not stored, so a huge frame is not rejected for a factor that will not run.
    let r = s.execute("footage.setAiProcessing", json!({"item": i, "chain": [{"kind": "upscale", "model": "compact", "factor": 4}]})).unwrap();
    assert_eq!(r["changed"], 0);
    assert!(chain(&s, item).is_empty());
}

/// Upstream Hollistic opens such a project without the chain: Save As says so.
#[test]
fn ai_process_is_named_in_the_save_note() {
    let (mut s, _, _, item) = setup();
    assert!(!effectcraft_engine::fork_compat::features(&s.project).1.contains(&"Clip Properties ▸ AI Processing"));
    s.execute("footage.setAiProcessing", json!({"item": item.0, "chain": [{"kind": "restore", "method": "denoise"}]})).unwrap();
    let (blocking, dropped) = effectcraft_engine::fork_compat::features(&s.project);
    assert!(blocking.is_empty() && dropped.contains(&"Clip Properties ▸ AI Processing"), "{dropped:?}");
}

/// The AI effects are this build's own: Save As names them; a restoration
/// chain (filters and models by name) is stored as given.
#[test]
fn ai_effects_are_named_in_the_save_note_and_restore_chains_are_kept() {
    let (mut s, cid, layer, item) = setup();
    for (id, label) in [
        (effectcraft_effects::ai_filters::SHARPEN_ID, "the CAS Sharpen effect"),
        (effectcraft_effects::ai_filters::RESTORE_ID, "the AI Restore effect"),
        (effectcraft_effects::ai_filters::LINE_DARKEN_ID, "the Line Darken effect"),
        (effectcraft_effects::ai_filters::LINE_THIN_ID, "the Line Thin effect"),
        (effectcraft_effects::ai_upscale::ID, "the AI Upscale effect"),
    ] {
        s.execute("effect.apply", json!({"comp": cid.0, "layers": [layer.0], "effect": id})).unwrap();
        assert!(effectcraft_engine::fork_compat::features(&s.project).1.contains(&label), "{label}");
    }
    let c = json!([{"kind": "restore", "method": "cas", "params": {"sharpness": 80.0}}, {"kind": "restore", "method": "deh264_span"}, {"kind": "restore", "method": "linethin"}]);
    s.execute("footage.setAiProcessing", json!({"item": item.0, "chain": c})).unwrap();
    let methods: Vec<String> = chain(&s, item)
        .iter()
        .map(|p| match p {
            FrameProcess::Restore { method, .. } => method.clone(),
            other => other.label(),
        })
        .collect();
    assert_eq!(methods, ["cas", "deh264_span", "linethin"]);
}

/// The menu row: File ▸ Interpret Footage ▸ AI Processing…, enabled with footage selected.
#[test]
fn ai_process_is_in_the_interpret_footage_menu() {
    let spec = effectcraft_engine::commands::command_specs().iter().find(|c| c.id == "footage.setAiProcessing").unwrap();
    assert_eq!((spec.label, spec.menu), ("AI Processing...", &["File", "Clip Properties"][..]));
    assert!(effectcraft_engine::menus::TREE.contains("AI Processing... | footage.setAiProcessing"));
    let (s, ..) = setup();
    assert!((spec.enabled)(&s).is_ok());
    assert!((spec.enabled)(&Session::default()).is_err());
}
