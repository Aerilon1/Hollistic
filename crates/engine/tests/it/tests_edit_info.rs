//! The Footage panel's Ripple Insert / Overlay into a sequence, and the sequence
//! facts agents read (`commands/edit_info.rs`).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

/// `*.mp4`: 10 s of picture and sound at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        // `*_24.mp4`: 30 s at 24 fps (a subclip of it ends between a 30 fps sequence's frames).
        let (frame_rate, duration) =
            if path.ends_with("_24.mp4") { (FrameRate::FPS_24, Tick::from_seconds_f64(30.0)) } else { (FrameRate::FPS_30, Tick::from_seconds_f64(10.0)) };
        // `*.png`: a still.
        let kind = if path.ends_with(".png") { FootageKind::Still } else { FootageKind::Video };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate,
            duration,
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 60 s sequence and a footage item (10 s, picture and sound) in the Project panel.
fn session() -> (Session, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    (s, item)
}

fn clips(s: &Session) -> Vec<(u64, f64, f64, Option<u16>, Option<u16>)> {
    let mut v: Vec<_> = s
        .active_comp()
        .unwrap()
        .layers
        .iter()
        .map(|l| {
            let m = l.clip.clone().unwrap_or_default();
            (l.id.0, l.in_point.seconds(), l.out_point.seconds(), m.video, m.audio)
        })
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v
}

/// Overlay Edit into a sequence is a clip on a track with its sound; marks (`in` / `out`) pick the range.
#[test]
fn overlay_edit_into_a_sequence_adds_a_clip_with_its_sound() {
    let (mut s, item) = session();
    let r = s.execute("footage.overlayEdit", json!({"item": item, "at": 5.0, "in": 1.0, "out": 4.0})).unwrap();
    assert_eq!((r["in"].as_f64(), r["duration"].as_f64()), (Some(5.0), Some(3.0)), "{r}");
    let c = clips(&s);
    assert_eq!(c.len(), 1, "{c:?}");
    assert_eq!((c[0].1, c[0].2, c[0].3, c[0].4), (5.0, 8.0, Some(0), Some(0)), "V1 and A1 at 5-8 s");
    assert_eq!(r["layer"].as_u64(), Some(c[0].0));
    // It is a clip edit: one undo step, named like the clip command.
    assert_eq!(s.history.undo.last().map(|u| u.0.as_str()), Some("Add Clip"));
    // A second overlay on top of the first replaces what it covers (no layer inserted at index 0 over the tracks).
    s.execute("footage.overlayEdit", json!({"item": item, "at": 6.0, "in": 0.0, "out": 1.0})).unwrap();
    let c = clips(&s);
    assert!(c.iter().all(|x| x.3 == Some(0) && x.4 == Some(0)), "{c:?}");
}

/// Ripple Insert pushes later clips along the tracks, and refuses like `clip.add` does when a locked clip
/// would be run onto (a locked clip stays where it is).
#[test]
fn ripple_insert_into_a_sequence_respects_locked_clips() {
    let (mut s, item) = session();
    let a = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 10.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("footage.rippleInsertEdit", json!({"item": item, "at": 2.0, "in": 0.0, "out": 3.0})).unwrap();
    let c = clips(&s);
    assert_eq!(c.len(), 2, "{c:?}");
    assert_eq!((c[0].1, c[0].2), (2.0, 5.0));
    assert_eq!((c[1].0, c[1].1, c[1].2), (a, 13.0, 23.0), "the later clip moved 3 s");
    // Locked: an insert that would land on it is refused and nothing changes (a locked clip stays put).
    s.execute("layer.setSwitch", json!({"layers": [a], "switch": "lock", "value": true})).unwrap();
    let before = clips(&s);
    let steps = s.history.undo.len();
    let err = s.execute("footage.rippleInsertEdit", json!({"item": item, "at": 11.0, "in": 0.0, "out": 3.0}));
    assert!(err.is_err(), "an insert onto a locked clip is refused");
    assert_eq!(clips(&s), before);
    assert_eq!(s.history.undo.len(), steps);
}

/// A plain composition keeps the old behaviour: a layer at the top of the stack.
#[test]
fn a_plain_composition_still_gets_a_layer() {
    let (mut s, item) = session();
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let r = s.execute("footage.overlayEdit", json!({"item": item, "at": 2.0, "in": 0.0, "out": 3.0})).unwrap();
    let c = s.active_comp().unwrap();
    assert!(c.edit.is_none());
    assert_eq!(c.layers.len(), 1);
    assert!(c.layers[0].clip.is_none());
    assert_eq!(r["duration"].as_f64(), Some(3.0));
    let _: Value = r;
}

// ---------------------------------------------------------------- item 3: agents

/// V1: A 0-10 s, B 8-18 s (a dissolve over 8-10 s), C 30-40 s (a gap 18-30 s); sound on A1.
fn dissolve_and_gap() -> (Session, u64, u64, u64) {
    let (mut s, item) = session();
    let a = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 12.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("clip.move", json!({"layers": [b], "delta": -4.0, "resolve": true})).unwrap();
    let c = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 30.0})).unwrap()["layer"].as_u64().unwrap();
    (s, a, b, c)
}

fn clip_of(info: &Value, layer: u64) -> &Value {
    info["clips"].as_array().unwrap().iter().find(|c| c["layer"] == json!(layer)).unwrap_or_else(|| panic!("no clip {layer}: {info}"))
}

#[test]
fn sequence_info_reports_the_transition_partner_the_source_and_the_gap() {
    let (mut s, a, b, c) = dissolve_and_gap();
    let info = s.execute("sequence.info", json!({})).unwrap();
    let t = &clip_of(&info, b)["transitionInfo"];
    assert_eq!(t["kind"], json!("dissolve"), "{info}");
    assert_eq!(t["partner"], json!(a), "{info}");
    assert_eq!(t["length"].as_f64(), Some(2.0), "{info}");
    assert!(clip_of(&info, a).get("transitionInfo").is_none(), "only B has one");
    assert_eq!(clip_of(&info, b)["transition"], json!("dissolve"), "the old field stays");
    let src = &clip_of(&info, c)["source"];
    assert_eq!((src["in"].as_f64(), src["out"].as_f64()), (Some(0.0), Some(10.0)), "{src}");
    assert!(src["item"].is_u64());
    assert!(clip_of(&info, c)["switches"]["video"].is_boolean());
    let gaps: Vec<&Value> = info["gaps"].as_array().unwrap().iter().filter(|g| g["audio"] == json!(false) && g["lane"] == json!(0)).collect();
    assert_eq!(gaps.len(), 1, "{info}");
    assert_eq!((gaps[0]["from"].as_f64(), gaps[0]["to"].as_f64()), (Some(18.0), Some(30.0)));
    assert_eq!(info["view"], json!("edit"));
    assert_eq!(info["workArea"][0].as_f64(), Some(0.0));
    assert_eq!(info["defaults"]["ripple"], json!("off"));
    assert_eq!(info["videoTracks"][0]["height"], json!("Normal"));
    assert!(info["audioTracks"][0]["gain"].is_number());
    // The Layer view and `sequence.view` are gone.
    assert!(s.execute("sequence.view", json!({"view": "layer"})).is_err());
}

#[test]
fn comp_info_and_the_summary_name_the_sequences() {
    let (mut s, a, _, _) = dissolve_and_gap();
    let master = s.active_comp_id().unwrap().0;
    let info = s.execute("comp.info", json!({})).unwrap();
    assert_eq!((info["sequence"].as_bool(), info["master"].as_bool()), (Some(true), Some(true)), "{info}");
    let l = info["layers"].as_array().unwrap().iter().find(|l| l["id"] == json!(a)).unwrap();
    assert_eq!(l["clip"]["lane"]["video"], json!(0), "{l}");
    assert_eq!(l["clip"]["lane"]["audio"], json!(0));
    assert_eq!(l["clip"]["kind"], json!("av"));
    let b = info["layers"].as_array().unwrap().iter().find(|l| l["clip"]["transition"] == json!("dissolve")).expect("B's transition");
    assert!(b["clip"]["link"].is_u64() || b["clip"]["link"].is_null());
    let sum = s.execute("project.summary", json!({})).unwrap();
    let seqs = sum["sequences"].as_array().unwrap();
    assert_eq!(seqs.len(), 1, "{sum}");
    assert_eq!((seqs[0]["id"].as_u64(), seqs[0]["master"].as_bool(), seqs[0]["clips"].as_u64()), (Some(master), Some(true), Some(3)));
    // A plain comp: no sequence, and its layers have no `clip`.
    let plain = s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 30, "duration": 5})).unwrap()["comp"].as_u64().unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"width": 10, "height": 10, "color": "#ff0000"})).unwrap();
    let info = s.execute("comp.info", json!({"comp": plain})).unwrap();
    assert_eq!((info["sequence"].as_bool(), info["master"].as_bool()), (Some(false), Some(false)), "{info}");
    assert!(info["layers"][0].get("clip").is_none(), "{info}");
    assert_eq!(s.execute("project.summary", json!({})).unwrap()["sequences"].as_array().map(Vec::len), Some(1));
}

// ---------------------------------------------------------------- item 2: docs and the Help row

/// `docs/automation.md` and `docs/mcp.md` have a Sequences section, and the first names every `sequence.*` command
/// (like the Tools-table test of the automation crate for the tools).
#[test]
fn the_agents_doc_names_every_sequence_command() {
    let doc = include_str!("../../../../docs/automation.md").replace("\r\n", "\n");
    let section = doc.split("\n## Sequences\n").nth(1).expect("automation.md has a Sequences section");
    let missing: Vec<&str> =
        effectcraft_engine::command_specs().iter().map(|c| c.id).filter(|id| id.starts_with("sequence.")).filter(|id| !section.contains(id)).collect();
    assert!(missing.is_empty(), "docs/automation.md's Sequences section is missing: {missing:?}");
    assert!(section.contains("sequence.info") && section.contains("outcome is unknown"));
    let mcp = include_str!("../../../../docs/mcp.md").replace("\r\n", "\n");
    assert!(mcp.contains("\n## Sequences\n"), "docs/mcp.md has a Sequences section");
}

/// The Help menu has the Edit View Help row, a frontend command the UI answers.
#[test]
fn the_help_menu_has_the_edit_view_help_row() {
    use effectcraft_engine::Event;
    let mut s = Session::default();
    let in_menu = effectcraft_engine::menus::entries()
        .iter()
        .any(|(path, e)| path.first().is_some_and(|p| p == "Help") && e.command == "help.editView" && e.label == "Edit View Help...");
    assert!(in_menu);
    s.execute("help.editView", json!({})).unwrap();
    assert!(s.events.iter().any(|e| matches!(e, Event::Frontend { command, .. } if command == "help.editView")));
}

// ---------------------------------------------------------------- the pages say what exists

/// The full command ids (`clip.x`, `sequence.x`, `tracks.x`, `layer.x`, `help.x`) written in `text`.
fn command_ids(text: &str) -> Vec<String> {
    let mut out = vec![];
    for prefix in ["clip.", "sequence.", "tracks.", "layer.", "help."] {
        for (at, _) in text.match_indices(prefix) {
            if text[..at].chars().next_back().is_some_and(|c| c.is_alphanumeric()) {
                continue;
            }
            let rest: String = text[at + prefix.len()..].chars().take_while(char::is_ascii_alphanumeric).collect();
            if !rest.is_empty() {
                out.push(format!("{prefix}{rest}"));
            }
        }
    }
    out
}

/// Every command id the Edit View help, the agents' Sequences section and the MCP one name is a
/// registered command (the help and the agents docs are read by people and agents who type them).
#[test]
fn the_sequence_docs_name_only_commands_that_exist() {
    let section = |doc: &str| doc.replace("\r\n", "\n").split("\n## Sequences\n").nth(1).map(str::to_string).unwrap_or_default();
    let pages = [
        ("docs/editing.md", include_str!("../../../../docs/editing.md").to_string()),
        ("docs/automation.md", section(include_str!("../../../../docs/automation.md"))),
        ("docs/mcp.md", section(include_str!("../../../../docs/mcp.md"))),
    ];
    let specs = effectcraft_engine::command_specs();
    for (page, text) in pages {
        assert!(!text.is_empty(), "{page}");
        let unknown: Vec<String> = command_ids(&text).into_iter().filter(|id| !specs.iter().any(|c| c.id == id)).collect();
        assert!(unknown.is_empty(), "{page} names commands that don't exist: {unknown:?}");
    }
}

/// The menu paths and the ripple key the Edit View help names are the app's: File ▸ New ▸ Project
/// Setup... (the page said "File ▸ New Project ▸ Project Setup"), Help ▸ Edit View Help..., Edit ▸
/// Keyboard Shortcuts; Alt+L toggles ripple between
/// Track and Off (the page said it cycles the three modes).
#[test]
fn the_edit_view_help_names_real_menu_rows_and_keys() {
    let doc = include_str!("../../../../docs/editing.md").replace("\r\n", "\n").replace('\n', " ");
    let menus = effectcraft_engine::menus::entries();
    for (said, path, label) in [
        ("File ▸ New ▸ Project Setup...", &["File", "New"][..], "Project Setup..."),
        ("Help ▸ Edit View Help", &["Help"][..], "Edit View Help..."),
        ("Edit ▸ Keyboard Shortcuts", &["Edit"][..], "Keyboard Shortcuts"),
    ] {
        assert!(doc.contains(said), "the page says {said}");
        assert!(menus.iter().any(|(p, e)| p == path && e.label == label), "{path:?} ▸ {label} is a menu row");
    }
    let toggle = effectcraft_engine::command_specs().iter().find(|c| c.id == "sequence.toggleRipple").expect("registered");
    assert_eq!(toggle.shortcut, Some("Alt+L"));
    assert!(doc.contains("Alt+L toggles ripple between Track and Off"), "the page says what Alt+L does");
    let (mut s, _) = session();
    for want in ["track", "off"] {
        s.execute("sequence.toggleRipple", json!({})).unwrap();
        assert_eq!(s.execute("sequence.info", json!({})).unwrap()["ripple"], json!(want));
    }
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.execute("sequence.toggleRipple", json!({})).unwrap();
    assert_eq!(s.execute("sequence.info", json!({})).unwrap()["ripple"], json!("off"), "not a cycle: All goes Off");
}

/// The Edit View help names the marker keys the app has (M, Alt+K / Alt+J) and no
/// longer sends people to agents.md.
#[test]
fn the_edit_view_help_names_the_marker_keys() {
    let doc = include_str!("../../../../docs/editing.md").replace("\r\n", "\n").replace('\n', " ");
    let specs = effectcraft_engine::command_specs();
    for (id, key) in [("time.nextMarker", "Alt+K"), ("time.previousMarker", "Alt+J")] {
        assert_eq!(specs.iter().find(|c| c.id == id).and_then(|c| c.shortcut), Some(key));
    }
    assert!(doc.contains("**Alt+K / Alt+J** jump to the next / previous marker") && doc.contains("## Cutting to music"));
    assert!(!doc.contains("agents.md"));
}

// ---------------------------------------------------------------- the playhead and the frame grid

fn short_session(secs: u32) -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": secs})).unwrap();
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

/// A Footage-panel insert into a sequence leaves the playhead at the new clip's end, so the next
/// insert goes after it (a string-out in the order it was inserted), also when the sequence ends there.
#[test]
fn footage_panel_inserts_in_a_sequence_move_the_playhead_past_the_clip() {
    let mut s = short_session(2);
    let a = import(&mut s, "/m/a.mp4");
    let b = import(&mut s, "/m/b.mp4");
    let c = import(&mut s, "/m/c.mp4");
    for (item, out) in [(a, 3.0), (b, 2.0), (c, 1.0)] {
        s.execute("footage.rippleInsertEdit", json!({"item": item, "in": 0.0, "out": out})).unwrap();
    }
    let v = clips(&s);
    assert_eq!(v.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(), vec![(0.0, 3.0), (3.0, 5.0), (5.0, 6.0)], "{v:?}");
    let ids: Vec<u64> = v.iter().map(|x| x.0).collect();
    assert_eq!(ids.len(), 3);
}

/// Overlay Edit moves the playhead the same way; a plain composition's time stays.
#[test]
fn overlay_edit_moves_the_playhead_only_in_a_sequence() {
    let (mut s, item) = session();
    s.execute("footage.overlayEdit", json!({"item": item, "in": 0.0, "out": 4.0})).unwrap();
    let cid = s.active_comp_id().unwrap();
    assert_eq!(s.time_of(cid).seconds(), 4.0);
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("footage.overlayEdit", json!({"item": item, "in": 0.0, "out": 3.0})).unwrap();
    assert_eq!(s.time_of(s.active_comp_id().unwrap()).seconds(), 0.0, "a layer-view comp keeps its time");
}

/// A 601-frame 24 fps subclip in a 30 fps sequence ends between the sequence's frames; Next Edit and the
/// next insert leave two whole clips, none shorter than a frame.
#[test]
fn a_subclip_edge_off_the_frame_grid_never_leaves_a_sliver() {
    let mut s = short_session(2);
    let a = import(&mut s, "/m/a_24.mp4");
    let b = import(&mut s, "/m/b_24.mp4");
    let len = 601.0 / 24.0;
    s.execute("footage.rippleInsertEdit", json!({"item": a, "in": 0.0, "out": len})).unwrap();
    s.execute("time.go", json!({"to": "nextEdit"})).unwrap();
    s.execute("footage.rippleInsertEdit", json!({"item": b, "in": 0.0, "out": len})).unwrap();
    let v = clips(&s);
    let frame = 1.0 / 30.0;
    assert_eq!(v.len(), 2, "{v:?}");
    assert!(v.iter().all(|x| x.2 - x.1 >= frame - 1e-6), "no sliver: {v:?}");
    assert!((v[1].1 - v[0].2).abs() < 1e-6, "the second follows the first: {v:?}");
    for x in &v {
        for t in [x.1, x.2] {
            let f = t * 30.0;
            assert!((f - f.round()).abs() < 1e-3, "on the frame grid: {v:?}");
        }
    }
}

/// Fill with Black Solid on an empty track covers it from 0 to the sequence end.
#[test]
fn fill_gap_on_an_empty_track_runs_to_the_sequence_end() {
    let mut s = short_session(8);
    let cid = s.active_comp_id().unwrap();
    let r = s.execute("clip.fillGap", json!({"lane": 0, "time": 0.0, "with": "solid"})).unwrap();
    let v = clips(&s);
    assert_eq!(v.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(), vec![(0.0, 8.0)], "{r} {v:?}");
    assert!(s.execute("clip.fillGap", json!({"lane": 0, "time": 8.0, "with": "solid"})).is_err(), "nothing after the end");
    let _ = cid;
}

/// A still from the Footage panel is cut to the still length by `clip.add`; the playhead goes to
/// that clip's end (it went to the sequence end), so the next insert follows it.
#[test]
fn a_still_from_the_footage_panel_leaves_the_playhead_at_its_own_end() {
    let (mut s, item) = session();
    let still = import(&mut s, "/m/p.png");
    s.execute("footage.rippleInsertEdit", json!({"item": still})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let end = clips(&s)[0].2;
    assert!(end < 59.0, "the still is a short clip: {:?}", clips(&s));
    assert_eq!(s.time_of(cid).seconds(), end, "the playhead at the still's end");
    s.execute("footage.rippleInsertEdit", json!({"item": item, "in": 0.0, "out": 2.0})).unwrap();
    let v = clips(&s);
    assert!(v.iter().any(|x| x.1 == end && x.2 == end + 2.0), "the next clip follows the still: {v:?}");
}

/// Undoing an insert that grew the sequence leaves the playhead past its new end; the next
/// insert still goes right after the last clip (no gap).
#[test]
fn an_insert_after_undo_still_follows_the_last_clip() {
    let mut s = short_session(2);
    let a = import(&mut s, "/m/a.mp4");
    for out in [3.0, 2.0] {
        s.execute("footage.rippleInsertEdit", json!({"item": a, "in": 0.0, "out": out})).unwrap();
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(clips(&s).len(), 1);
    s.execute("footage.rippleInsertEdit", json!({"item": a, "in": 0.0, "out": 1.0})).unwrap();
    let v = clips(&s);
    assert_eq!(v.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(), vec![(0.0, 3.0), (3.0, 4.0)], "{v:?}");
}
