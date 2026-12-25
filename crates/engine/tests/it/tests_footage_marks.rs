//! In / Out marks saved on footage items, the add paths that honour them and
//! Make Subclip (commands/footage_marks.rs, footage_panel.rs).

use effectcraft_color::Label;
use effectcraft_project::footage_marks::{Marks, SourceRange};
use effectcraft_project::{DedupMap, Footage, FootageKind, FrameProcess, ItemId, ItemKind, Layer, Project};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_engine::commands::footage_marks::footage_marks_range;

const FPS24: FrameRate = FrameRate { num: 24, den: 1 };

fn f24(n: i64) -> Tick {
    FPS24.tick_of(n)
}

fn movie(name: &str, rate: FrameRate, frames: i64) -> Footage {
    Footage {
        path: format!("/media/{name}"),
        kind: FootageKind::Video,
        width: 64,
        height: 36,
        frame_rate: rate,
        duration: rate.tick_of(frames),
        has_video: true,
        codec: "SYN".into(),
        ..Default::default()
    }
}

fn add(s: &mut Session, name: &str, f: Footage) -> ItemId {
    s.edit("add", None, |p, _| Ok(p.add_item(name, Label::Aqua, None, ItemKind::Footage(f)))).unwrap()
}

/// A session with one 96-frame, 24 fps movie.
fn session() -> (Session, ItemId) {
    let mut s = Session::default();
    let item = add(&mut s, "clip.mov", movie("clip.mov", FPS24, 96));
    (s, item)
}

fn footage(s: &Session, item: ItemId) -> Footage {
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.clone(),
        _ => panic!("item {} is not footage", item.0),
    }
}

fn marks(s: &Session, item: ItemId) -> Option<(i64, i64)> {
    footage(s, item).marks.0.map(|m| (m.in_frame, m.out_frame))
}

fn mark(s: &mut Session, item: ItemId, a: i64, b: i64) {
    s.execute("footage.setIn", json!({"item": item.0, "frame": a})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": b})).unwrap();
}

fn layer_of(s: &Session, comp: ItemId, layer: &serde_json::Value) -> Layer {
    let id = effectcraft_project::LayerId(layer.as_u64().unwrap());
    s.project.comp(comp).unwrap().layer(id).unwrap().clone()
}

/// The source frame (24 fps) a layer shows at comp time `t`.
fn src_frame(l: &Layer, t: Tick) -> i64 {
    FPS24.frame_at(l.layer_time(t))
}

// ---------------------------------------------------------------- item 1: saved marks

#[test]
fn set_in_and_out_with_the_panel_closed_save_frames_on_the_item() {
    let (mut s, item) = session();
    assert!(s.state.footage_panel.is_none());
    let r = s.execute("footage.setIn", json!({"item": item.0, "frame": 30})).unwrap();
    assert_eq!(r["inPoint"], json!(f24(30)), "setIn returns the panel state shape (inPoint)");
    let r = s.execute("footage.setOut", json!({"item": item.0, "time": 69.0 / 24.0})).unwrap();
    assert_eq!(r["outPoint"], json!(f24(70)), "Out is exclusive in the panel state: the frame after the Out frame");
    assert_eq!(marks(&s, item), Some((30, 69)));
    assert!(s.state.footage_panel.is_none(), "marking doesn't open the panel");
    // Without a time and with the panel closed there is nothing to mark at.
    assert!(s.execute("footage.setIn", json!({"item": item.0})).is_err());
    // The Project selection is the default item.
    s.execute("project.select", json!({"items": [item.0]})).unwrap();
    s.execute("footage.setIn", json!({"frame": 31})).unwrap();
    assert_eq!(marks(&s, item), Some((31, 69)));
    s.execute("footage.clearInOut", json!({})).unwrap();
    assert_eq!(marks(&s, item), None);
}

#[test]
fn marks_round_trip_through_save_and_load() {
    let (mut s, item) = session();
    mark(&mut s, item, 12, 40);
    let text = s.project.to_json();
    assert!(text.contains("\"inFrame\": 12") && text.contains("\"outFrame\": 40"), "{text}");
    let back = Project::from_json(&text).unwrap();
    match back.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => assert_eq!(f.marks, Marks(Some(SourceRange { in_frame: 12, out_frame: 40, ..Default::default() }))),
        _ => panic!("the footage item is gone"),
    }
    assert_eq!(back.to_json(), text);
}

#[test]
fn an_old_project_without_marks_loads_and_saves_byte_identically() {
    let (s, _) = session();
    let text = s.project.to_json();
    assert!(!text.contains("\"marks\""), "no marks: the field stays out of the file");
    let back = Project::from_json(&text).unwrap();
    assert_eq!(back.to_json(), text);
}

#[test]
fn undo_restores_marks_and_a_burst_of_presses_is_one_step() {
    let (mut s, item) = session();
    s.execute("footage.open", json!({"item": item.0})).unwrap();
    let steps = s.history.undo.len();
    s.execute("footage.setTime", json!({"frame": 10})).unwrap();
    s.execute("footage.setIn", json!({})).unwrap();
    s.execute("footage.setOut", json!({"frame": 20})).unwrap();
    s.execute("footage.setIn", json!({"frame": 12})).unwrap();
    assert_eq!(marks(&s, item), Some((12, 20)));
    assert_eq!(s.history.undo.len(), steps + 1, "I / O presses on one item merge into one undo step");
    // Another edit in between ends the burst.
    s.execute("project.rename", json!({"item": item.0, "name": "renamed.mov"})).unwrap();
    s.execute("footage.setIn", json!({"frame": 15})).unwrap();
    assert!(s.undo());
    assert_eq!(marks(&s, item), Some((12, 20)), "undo brings the earlier marks back");
    let v = s.state.footage_panel.clone().unwrap();
    assert_eq!((v.in_point, v.out_point), (Some(f24(12)), Some(f24(21))), "the open panel follows the undo");
    assert!(s.undo());
    assert!(s.undo());
    assert_eq!(marks(&s, item), None);
    assert_eq!(s.state.footage_panel.as_ref().unwrap().in_point, None);
    assert!(s.redo());
    assert_eq!(marks(&s, item), Some((12, 20)));
}

#[test]
fn opening_another_item_keeps_the_marks() {
    let (mut s, a) = session();
    let b = add(&mut s, "other.mov", movie("other.mov", FPS24, 48));
    s.execute("footage.open", json!({"item": a.0})).unwrap();
    s.execute("footage.setIn", json!({"frame": 5})).unwrap();
    s.execute("footage.setOut", json!({"frame": 9})).unwrap();
    let r = s.execute("footage.open", json!({"item": b.0})).unwrap();
    assert_eq!((r["inPoint"].clone(), r["outPoint"].clone()), (json!(null), json!(null)), "the other item has none");
    let r = s.execute("footage.open", json!({"item": a.0})).unwrap();
    assert_eq!((r["inPoint"].clone(), r["outPoint"].clone()), (json!(f24(5)), json!(f24(10))));
    let info = s.execute("footage.info", json!({})).unwrap();
    assert_eq!((info["in"].as_f64(), info["out"].as_f64()), (Some(5.0 / 24.0), Some(10.0 / 24.0)));
}

#[test]
fn conforming_the_frame_rate_keeps_the_marked_frames() {
    let mut s = Session::default();
    let item = add(&mut s, "ntsc.mov", movie("ntsc.mov", FrameRate::FPS_23_976, 48));
    mark(&mut s, item, 12, 35);
    s.execute("file.interpretFootage", json!({"items": [item.0], "frameRate": 24})).unwrap();
    assert_eq!(footage(&s, item).frame_rate, FPS24);
    assert_eq!(marks(&s, item), Some((12, 35)), "frames, not times");
    assert_eq!(footage_marks_range(&s.project, item), Some((f24(12), f24(36))));
}

#[test]
fn stills_keep_session_marks_and_image_sequences_save_theirs() {
    let mut s = Session::default();
    let still = add(
        &mut s,
        "still.png",
        Footage { path: "/media/still.png".into(), kind: FootageKind::Still, width: 8, height: 8, has_video: true, ..Default::default() },
    );
    s.execute("footage.open", json!({"item": still.0})).unwrap();
    s.execute("footage.setIn", json!({"time": 1.0})).unwrap();
    assert_eq!(s.state.footage_panel.as_ref().unwrap().in_point, Some(Tick::from_seconds_f64(1.0)), "a still keeps the panel's own In");
    assert_eq!(footage(&s, still).marks, Marks(None), "a still has no duration: no saved marks");
    assert!(s.execute("footage.makeSubclip", json!({"item": still.0})).is_err());
    let frames: Vec<String> = (0..24).map(|i| format!("/media/seq_{i:04}.png")).collect();
    let seq = Footage { kind: FootageKind::Sequence, sequence: frames, ..movie("seq_0000.png", FPS24, 24) };
    let seq = add(&mut s, "seq_[0000-0023].png", seq);
    mark(&mut s, seq, 3, 7);
    assert_eq!(marks(&s, seq), Some((3, 7)), "an image sequence saves its marks");
}

#[test]
fn an_out_before_the_in_clears_the_in_and_the_whole_file_is_no_marks() {
    let (mut s, item) = session();
    mark(&mut s, item, 30, 60);
    s.execute("footage.setOut", json!({"item": item.0, "frame": 20})).unwrap();
    assert_eq!(marks(&s, item), Some((0, 20)));
    s.execute("footage.setIn", json!({"item": item.0, "frame": 50})).unwrap();
    assert_eq!(marks(&s, item), Some((50, 95)), "an In after the Out clears the Out");
    s.execute("footage.setIn", json!({"item": item.0, "frame": 0})).unwrap();
    assert_eq!(marks(&s, item), None, "In at the first frame and Out at the last: the whole file");
}

#[test]
fn loops_keep_marks_in_the_first_loop_and_a_shorter_file_clamps_them() {
    let (mut s, item) = session();
    s.execute("file.interpretFootage", json!({"items": [item.0], "loop": 3})).unwrap();
    s.execute("footage.setIn", json!({"item": item.0, "frame": 10})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 250})).unwrap();
    assert_eq!(marks(&s, item), Some((10, 95)), "the Out stays within the first loop");
    // The file is replaced by a shorter one: the saved frames stay, their use is clamped.
    mark(&mut s, item, 60, 80);
    s.edit("shorter", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.duration = f24(50);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(marks(&s, item), Some((60, 80)));
    assert_eq!(footage_marks_range(&s.project, item), Some((f24(49), f24(50))), "clamped to the last frame, no panic");
    let cid = s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 4})).unwrap()["comp"].clone();
    let cid = ItemId(cid.as_u64().unwrap());
    let r = s.execute("layer.addItem", json!({"comp": cid.0, "item": item.0, "time": 0})).unwrap();
    let l = layer_of(&s, cid, &r["layer"]);
    assert_eq!(l.out_point - l.in_point, f24(1));
}

// The label test moved to `effectcraft-sequence-edit` (`tests/it/footage_marks.rs`).

// ---------------------------------------------------------------- item 2: the add paths

#[test]
fn layer_add_item_uses_the_marks_and_runs_past_the_comp_end() {
    let (mut s, item) = session();
    mark(&mut s, item, 10, 89);
    // A 2 s comp: the 80-frame range runs past its end, which footage layers keep.
    let cid = ItemId(s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap()["comp"].as_u64().unwrap());
    let r = s.execute("layer.addItem", json!({"comp": cid.0, "item": item.0, "time": 0})).unwrap();
    let l = layer_of(&s, cid, &r["layer"]);
    assert_eq!((l.in_point, l.out_point, l.start_time), (Tick::ZERO, f24(80), Tick::ZERO - f24(10)));
    assert_eq!(src_frame(&l, l.in_point), 10);
    assert_eq!(src_frame(&l, l.out_point - FPS24.frame_duration()), 89);
    // At another time: the same range, starting there.
    let r = s.execute("layer.addItem", json!({"comp": cid.0, "item": item.0, "time": 0.5})).unwrap();
    let l = layer_of(&s, cid, &r["layer"]);
    assert_eq!((l.in_point, l.out_point), (f24(12), f24(92)));
    assert_eq!(src_frame(&l, l.in_point), 10);
    // Unmarked footage is unchanged: the whole file.
    s.execute("footage.clearInOut", json!({"item": item.0})).unwrap();
    let r = s.execute("layer.addItem", json!({"comp": cid.0, "item": item.0, "time": 0})).unwrap();
    let l = layer_of(&s, cid, &r["layer"]);
    assert_eq!((l.in_point, l.out_point, l.start_time), (Tick::ZERO, f24(96), Tick::ZERO));
}

#[test]
fn new_comp_from_selection_is_as_long_as_the_marked_range() {
    let (mut s, a) = session();
    let b = add(&mut s, "b.mov", movie("b.mov", FPS24, 96));
    mark(&mut s, a, 24, 47);
    mark(&mut s, b, 10, 69);
    // One comp per item.
    s.execute("project.select", json!({"items": [a.0]})).unwrap();
    let r = s.execute("file.newCompFromSelection", json!({})).unwrap();
    let cid = ItemId(r["comps"][0].as_u64().unwrap());
    let c = s.project.comp(cid).unwrap().clone();
    assert_eq!(c.duration, f24(24));
    let l = &c.layers[0];
    assert_eq!((l.in_point, l.out_point, l.start_time), (Tick::ZERO, f24(24), Tick::ZERO - f24(24)), "the layer starts at -In");
    assert_eq!(src_frame(l, Tick::ZERO), 24);
    // `single`: one comp as long as the longest range.
    s.execute("project.select", json!({"items": [a.0, b.0]})).unwrap();
    let r = s.execute("file.newCompFromSelection", json!({"single": true})).unwrap();
    let c = s.project.comp(ItemId(r["comps"][0].as_u64().unwrap())).unwrap().clone();
    assert_eq!(c.duration, f24(60));
    // `sequence`: the ranges one after another.
    s.execute("project.select", json!({"items": [a.0, b.0]})).unwrap();
    let r = s.execute("file.newCompFromSelection", json!({"single": true, "sequence": true})).unwrap();
    let c = s.project.comp(ItemId(r["comps"][0].as_u64().unwrap())).unwrap().clone();
    assert_eq!(c.duration, f24(84));
    let (la, lb) = (c.layers.iter().find(|l| l.source.item() == Some(a)).unwrap(), c.layers.iter().find(|l| l.source.item() == Some(b)).unwrap());
    assert_eq!((la.in_point, la.out_point), (Tick::ZERO, f24(24)));
    assert_eq!((lb.in_point, lb.out_point), (f24(24), f24(84)));
    assert_eq!(src_frame(lb, lb.in_point), 10);
}

fn new_sequence(s: &mut Session) -> ItemId {
    ItemId(s.execute("sequence.new", json!({"name": "Edit", "frameRate": 24, "duration": 10})).unwrap()["comp"].as_u64().unwrap())
}

#[test]
fn clip_add_uses_the_marks_and_its_in_out_params_in_an_edit_view_sequence() {
    let (mut s, a) = session();
    let b = add(&mut s, "b.mov", movie("b.mov", FPS24, 48));
    mark(&mut s, a, 30, 69);
    let seq = new_sequence(&mut s);
    let r = s.execute("clip.add", json!({"comp": seq.0, "item": a.0, "lane": 0, "time": 0, "mode": "overwrite"})).unwrap();
    let l = layer_of(&s, seq, &r["layer"]);
    assert_eq!((l.in_point, l.out_point, l.start_time), (Tick::ZERO, f24(40), Tick::ZERO - f24(30)));
    assert_eq!(src_frame(&l, Tick::ZERO), 30);
    // `in` / `out` (source seconds) override the marks.
    let seq = new_sequence(&mut s);
    let r = s.execute("clip.add", json!({"comp": seq.0, "item": a.0, "lane": 0, "time": 0, "mode": "overwrite", "in": 0.5, "out": 1.0})).unwrap();
    let l = layer_of(&s, seq, &r["layer"]);
    assert_eq!((l.in_point, l.out_point), (Tick::ZERO, f24(12)));
    assert_eq!(src_frame(&l, Tick::ZERO), 12);
    assert!(s.execute("clip.add", json!({"comp": seq.0, "item": a.0, "lane": 0, "time": 5, "in": 1.0, "out": 0.5})).is_err());
    // Ripple insert of the marked range through an unmarked clip.
    let seq = new_sequence(&mut s);
    s.execute("clip.add", json!({"comp": seq.0, "item": b.0, "lane": 0, "time": 0, "mode": "overwrite"})).unwrap();
    let r = s.execute("clip.add", json!({"comp": seq.0, "item": a.0, "lane": 0, "time": 1.0, "mode": "insert"})).unwrap();
    let ins = layer_of(&s, seq, &r["layer"]);
    assert_eq!((ins.in_point, ins.out_point), (f24(24), f24(64)), "the inserted clip is the marked range");
    assert_eq!(src_frame(&ins, ins.in_point), 30);
    let c = s.project.comp(seq).unwrap();
    let mut parts: Vec<&Layer> = c.layers.iter().filter(|l| l.source.item() == Some(b)).collect();
    parts.sort_by_key(|l| l.in_point);
    assert_eq!(parts.len(), 2, "the clip under the insert point is split");
    assert_eq!((parts[0].in_point, parts[0].out_point), (Tick::ZERO, f24(24)));
    assert_eq!((parts[1].in_point, parts[1].out_point), (f24(64), f24(88)), "the rest of the clip moves back by the range");
    assert_eq!(src_frame(parts[1], parts[1].in_point), 24);
}

#[test]
fn sequence_from_footage_is_as_long_as_the_marks() {
    let (mut s, item) = session();
    mark(&mut s, item, 30, 69);
    let r = s.execute("sequence.fromFootage", json!({"item": item.0})).unwrap();
    let seq = ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.project.comp(seq).unwrap().duration, f24(40));
    let l = layer_of(&s, seq, &r["layer"]);
    assert_eq!((l.in_point, l.out_point), (Tick::ZERO, f24(40)));
    assert_eq!(src_frame(&l, Tick::ZERO), 30);
}

#[test]
fn footage_panel_edits_use_the_saved_marks_with_the_panel_closed() {
    let (mut s, item) = session();
    mark(&mut s, item, 24, 47);
    let cid = ItemId(s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 4})).unwrap()["comp"].as_u64().unwrap());
    let r = s.execute("footage.overlayEdit", json!({"item": item.0, "comp": cid.0, "at": 0.0})).unwrap();
    assert_eq!(r["duration"], json!(1.0));
    let l = layer_of(&s, cid, &r["layer"]);
    assert_eq!(src_frame(&l, l.in_point), 24);
}

// ---------------------------------------------------------------- item 3: Make Subclip

#[test]
fn subclips_keep_independent_marks_and_copy_the_footage_settings() {
    let mut s = Session::default();
    let mut f = movie("long.mov", FPS24, 96);
    f.ai = vec![FrameProcess::Upscale { model: "x".into(), factor: 2 }];
    f.dedup = Some(DedupMap { kept: vec![0, 2, 4], total: 96, method: "ssim".into(), sensitivity: 50.0, timed: true, packed_from: None });
    let item = add(&mut s, "long.mov", f);
    mark(&mut s, item, 10, 20);
    let one = s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap();
    let one_id = ItemId(one["item"].as_u64().unwrap());
    assert_eq!((one["inFrame"].as_i64(), one["outFrame"].as_i64()), (Some(10), Some(20)));
    let src = footage(&s, item);
    let name = format!("long.mov [{}–{}]", src.timecode(10), src.timecode(20));
    assert_eq!(one["name"], json!(name));
    assert_eq!(s.state.project_selection, vec![one_id], "the subclip is selected");
    mark(&mut s, item, 30, 40);
    let two_id = ItemId(s.execute("footage.makeSubclip", json!({"item": item.0, "name": "Take 2"})).unwrap()["item"].as_u64().unwrap());
    // Independent marks.
    s.execute("footage.setIn", json!({"item": one_id.0, "frame": 12})).unwrap();
    assert_eq!(marks(&s, one_id), Some((12, 20)));
    assert_eq!(marks(&s, two_id), Some((30, 40)));
    assert_eq!(marks(&s, item), Some((30, 40)));
    // The footage-level settings come along; the same folder; the same file.
    let sub = footage(&s, one_id);
    assert_eq!(sub.ai, src.ai, "Interpret Footage ▸ AI Processing is copied");
    assert_eq!(sub.dedup, src.dedup, "the dead-frame map is copied");
    assert_eq!(sub.path, src.path);
    assert_eq!(s.project.item(two_id).unwrap().name, "Take 2");
    assert_eq!(s.project.item(one_id).unwrap().parent, s.project.item(item).unwrap().parent);
    // The same range again gets a numbered name; one undo step each.
    mark(&mut s, item, 10, 20);
    let again = s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap();
    assert_ne!(again["name"], json!(name));
    let n = s.project.items.len();
    assert!(s.undo());
    assert_eq!(s.project.items.len(), n - 1);
    // Unmarked footage has nothing to make a subclip of.
    s.execute("footage.clearInOut", json!({"item": item.0})).unwrap();
    assert!(s.execute("footage.makeSubclip", json!({"item": item.0})).is_err());
}

/// Replace Footage keeps the saved In / Out marks and the logged markers (a shorter
/// file clamps the marks when they are used).
#[test]
fn replacing_footage_keeps_the_marks_and_the_logged_markers() {
    struct Probe;
    impl effectcraft_engine::Importer for Probe {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            let frames = if path.ends_with("short.mov") { 40 } else { 96 };
            Ok(movie(path.rsplit('/').next().unwrap_or(path), FPS24, frames))
        }
    }
    let (mut s, item) = session();
    s.importer = Some(std::sync::Arc::new(Probe));
    mark(&mut s, item, 30, 60);
    s.execute("footage.addMarker", json!({"item": item.0, "frame": 50, "comment": "keep"})).unwrap();
    s.execute("file.replaceFootage", json!({"items": [item.0], "path": "/m/same.mov"})).unwrap();
    assert_eq!(marks(&s, item), Some((30, 60)));
    assert_eq!(footage(&s, item).user_markers.0.len(), 1);
    s.execute("file.replaceFootage", json!({"items": [item.0], "path": "/m/short.mov"})).unwrap();
    assert_eq!(marks(&s, item), Some((30, 60)), "kept as saved");
    assert_eq!(effectcraft_engine::commands::footage_marks::marked_frames(&footage(&s, item)), Some((30, 39)), "clamped when used");
    assert_eq!(footage(&s, item).user_markers.0[0].comment, "keep");
    // Undo restores the replaced item with its log.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((marks(&s, item), footage(&s, item).user_markers.0.len(), footage(&s, item).path.ends_with("same.mov")), (Some((30, 60)), 1, true));
}

/// Replace Footage renames the clips still named after the old file; a renamed clip keeps
/// its name.
#[test]
fn replacing_footage_renames_the_clips_named_after_the_old_file() {
    struct Probe;
    impl effectcraft_engine::Importer for Probe {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            Ok(movie(path.rsplit('/').next().unwrap_or(path), FPS24, 96))
        }
    }
    let (mut s, item) = session();
    s.importer = Some(std::sync::Arc::new(Probe));
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 24, "duration": 4})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let a = s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    let b = s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    assert_eq!(layer_of(&s, cid, &a["layer"]).name, "clip.mov");
    s.execute("layer.rename", json!({"layer": b["layer"], "name": "Mine"})).unwrap();
    s.execute("file.replaceFootage", json!({"items": [item.0], "path": "/m/other.mov"})).unwrap();
    assert_eq!(s.project.item(item).unwrap().name, "other.mov");
    assert_eq!(layer_of(&s, cid, &a["layer"]).name, "other.mov");
    assert_eq!(layer_of(&s, cid, &b["layer"]).name, "Mine");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer_of(&s, cid, &a["layer"]).name, "clip.mov");
}
