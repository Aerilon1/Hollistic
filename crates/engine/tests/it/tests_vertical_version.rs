//! `sequence.makeVersion`: a 9:16 / 1:1 / 4:5 copy of a sequence in one step: the
//! clips reframed, the captions in the platform safe zone, clips added later filling the frame;
//! the original untouched.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::captions::SafeZone;
use effectcraft_project::{Footage, FootageKind, ItemId, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*_wide.mp4`: 320x180; `*_tall.mp4`: 180x320. 5 s at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (w, h) = if path.ends_with("_tall.mp4") { (180, 320) } else { (320, 180) };
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: w,
            height: h,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(5.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 320x180 sequence with one wide clip: (session, wide item, tall item, the clip).
fn landscape() -> (Session, u64, u64, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Edit", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let wide = s.execute("file.import", json!({"paths": ["/m/a_wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let tall = s.execute("file.import", json!({"paths": ["/m/b_tall.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    (s, wide, tall, clip)
}

fn scale(s: &Session, comp: ItemId, id: LayerId) -> f64 {
    match &s.project.comp(comp).unwrap().layer(id).unwrap().props.prop("transform/scale").unwrap().value {
        KV::Vec3(v) => v[0],
        KV::Vec2(v) => v[0],
        _ => f64::NAN,
    }
}

fn size(s: &Session, comp: ItemId) -> (u32, u32) {
    let c = s.project.comp(comp).unwrap();
    (c.width, c.height)
}

fn version(s: &mut Session, aspect: &str) -> serde_json::Value {
    s.execute("sequence.makeVersion", json!({"aspect": aspect, "analyze": false})).unwrap()
}

#[test]
fn the_copy_is_reframed_and_the_original_is_untouched() {
    let (mut s, _, _, clip) = landscape();
    let orig = s.active_comp_id().unwrap();
    let orig_name = s.project.item(orig).unwrap().name.clone();
    let before = s.project.comp(orig).unwrap().clone();
    let steps = s.history.undo.len();
    let r = version(&mut s, "9:16");
    let copy = ItemId(r["sequence"].as_u64().unwrap());
    assert_ne!(copy, orig);
    assert_eq!(s.project.item(copy).unwrap().name, format!("{orig_name} 9x16"));
    assert_eq!(size(&s, copy), (180, 320));
    // The copy's clip fills the new frame (a wide clip on a tall frame: 320/180 = 178 %).
    let copy_clip = s.project.comp(copy).unwrap().layers.iter().find(|l| l.has_video()).unwrap().id;
    assert!((scale(&s, copy, copy_clip) - 320.0 / 180.0 * 100.0).abs() < 0.1);
    // The original is the same comp it was.
    assert_eq!(size(&s, orig), (320, 180));
    assert!(*s.project.comp(orig).unwrap() == before, "the original is not touched");
    assert!((scale(&s, orig, clip) - 100.0).abs() < 0.1);
    // The copy is the open sequence, and the whole thing is one undo step.
    assert_eq!(s.active_comp_id(), Some(copy));
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.item(copy).is_none(), "undo takes the copy away");
    assert_eq!(size(&s, orig), (320, 180));
}

#[test]
fn each_aspect_gets_its_size_and_name() {
    for (aspect, suffix, want) in [("9:16", "9x16", (180, 320)), ("1:1", "1x1", (180, 180)), ("4:5", "4x5", (180, 226))] {
        let (mut s, ..) = landscape();
        let r = version(&mut s, aspect);
        let copy = ItemId(r["sequence"].as_u64().unwrap());
        assert_eq!(size(&s, copy), want, "{aspect}");
        assert!(s.project.item(copy).unwrap().name.ends_with(&format!(" {suffix}")), "{aspect}");
    }
}

#[test]
fn a_version_of_a_clip_already_reframed_is_reframed_afresh() {
    // regression: a clip with Auto Reframe (here for 9:16, in its own sequence) made
    // the version fail naming the internal `layer.autoReframe` command.
    let (mut s, _, _, clip) = landscape();
    let orig = s.active_comp_id().unwrap();
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "aspect": "9:16", "analyze": false})).unwrap();
    let r = s.execute("sequence.makeVersion", json!({"aspect": "1:1", "comp": orig.0, "analyze": false})).unwrap();
    let copy = ItemId(r["sequence"].as_u64().unwrap());
    assert_eq!(size(&s, copy), (180, 180));
    let reframes = |c: ItemId| {
        s.project
            .comp(c)
            .unwrap()
            .layers
            .iter()
            .filter_map(|l| l.effects())
            .flat_map(|f| f.groups())
            .filter(|g| effectcraft_cuts::detect::is_reframe(g))
            .count()
    };
    assert_eq!(reframes(copy), 1, "one Auto Reframe, for the version's shape");
    assert_eq!(reframes(orig), 1, "the original keeps its own");
}

#[test]
fn a_second_version_gets_its_own_name() {
    let (mut s, ..) = landscape();
    let orig = s.active_comp_id().unwrap();
    let a = version(&mut s, "9:16");
    let b = s.execute("sequence.makeVersion", json!({"aspect": "9:16", "comp": orig.0, "analyze": false})).unwrap();
    assert_ne!(a["name"], b["name"]);
    assert_ne!(a["sequence"], b["sequence"]);
}

#[test]
fn refusals_leave_nothing_behind() {
    let (mut s, ..) = landscape();
    assert!(s.execute("sequence.makeVersion", json!({})).is_err(), "no aspect");
    assert!(s.execute("sequence.makeVersion", json!({"aspect": "7:3"})).is_err());
    assert!(s.execute("sequence.makeVersion", json!({"aspect": "16:9"})).is_err(), "not a version aspect");
    // An empty sequence has nothing to reframe: the duplicate made on the way is taken back.
    s.execute("sequence.new", json!({"name": "Empty", "width": 320, "height": 180})).unwrap();
    let empty = s.active_comp_id().unwrap();
    let (items, steps) = (s.project.items.len(), s.history.undo.len());
    assert!(s.execute("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false})).is_err());
    assert_eq!(s.project.items.len(), items, "no stray copy");
    assert_eq!(s.history.undo.len(), steps, "no stray undo step");
    assert_eq!(s.active_comp_id(), Some(empty));
    assert_eq!(size(&s, empty), (320, 180));
}

#[test]
fn a_sequence_that_already_has_the_aspect_is_refused() {
    let (mut s, ..) = landscape();
    let copy = ItemId(version(&mut s, "9:16")["sequence"].as_u64().unwrap());
    let (items, steps) = (s.project.items.len(), s.history.undo.len());
    let e = s.execute("sequence.makeVersion", json!({"aspect": "9:16", "comp": copy.0, "analyze": false})).unwrap_err().to_string();
    assert!(e.contains("already"), "{e}");
    assert_eq!((s.project.items.len(), s.history.undo.len()), (items, steps));
}

#[test]
fn caption_tracks_of_the_copy_get_the_safe_zone() {
    let (mut s, ..) = landscape();
    let orig = s.active_comp_id().unwrap();
    s.execute("captions.addTrack", json!({})).unwrap();
    let zone = |s: &Session, c: ItemId| s.project.comp(c).unwrap().captions.as_ref().unwrap().tracks[0].placement.safe_zone;
    assert_eq!(zone(&s, orig), SafeZone::None);
    let copy = ItemId(version(&mut s, "9:16")["sequence"].as_u64().unwrap());
    assert_eq!(zone(&s, copy), SafeZone::TikTok, "9:16 defaults to the TikTok zone");
    assert_eq!(zone(&s, orig), SafeZone::None, "the original keeps its placement");
    // A square copy keeps the placement; the zone can be asked for.
    let sq = s.execute("sequence.makeVersion", json!({"aspect": "1:1", "comp": orig.0, "analyze": false})).unwrap();
    assert_eq!(zone(&s, ItemId(sq["sequence"].as_u64().unwrap())), SafeZone::None);
    let r = s.execute("sequence.makeVersion", json!({"aspect": "9:16", "comp": orig.0, "safeZone": "reels", "analyze": false})).unwrap();
    assert_eq!(zone(&s, ItemId(r["sequence"].as_u64().unwrap())), SafeZone::Reels);
}

/// A 9:16 copy of a sequence with several caption tracks stacks the shown ones instead of
/// putting them all in one place, sizes their text for the tall frame, and keeps a hidden track
/// hidden (track and lane).
#[test]
fn caption_tracks_of_the_copy_are_stacked_and_hidden_ones_stay_hidden() {
    use effectcraft_project::captions::Anchor;
    let (mut s, ..) = landscape();
    let a = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    let b = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    let c = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    s.execute("captions.setVisible", json!({"track": b, "visible": false})).unwrap();
    let orig = s.active_comp_id().unwrap();
    let size_before = s.project.comp(orig).unwrap().captions.as_ref().unwrap().track(a).unwrap().track_theme().text.size;
    let copy = ItemId(version(&mut s, "9:16")["sequence"].as_u64().unwrap());
    let comp = s.project.comp(copy).unwrap();
    let caps = comp.captions.as_ref().unwrap();
    let top = |id: u64| match caps.track(id).unwrap().placement.anchor {
        Anchor::Custom(f) => f,
        other => panic!("{other:?}"),
    };
    assert!((top(a) - top(c)).abs() > 0.05, "the shown tracks are apart: {} {}", top(a), top(c));
    assert!(caps.track(b).unwrap().video_off, "the hidden track stays hidden");
    if let Some(e) = comp.edit.as_ref() {
        assert!(e.video_tracks.iter().filter(|t| t.captions == Some(b)).all(|t| t.off), "its lane too");
    }
    // 180 px high before, 320 px now: the text keeps (a little more than) its pixel size.
    let size_after = caps.track(a).unwrap().track_theme().text.size;
    assert!((size_after * 320.0 / (size_before * 180.0) - 1.2).abs() < 1e-6, "{size_before} {size_after}");
}

/// With captions on screen (the spoken words and their English translation stacked above),
/// the copy's tracks keep the places the version gives them: the resize moved the caption layers
/// and the sync took that for captions placed by hand, so both tracks ended up a line apart.
#[test]
fn shown_captions_of_the_copy_keep_their_stacked_places() {
    use effectcraft_project::captions::{Anchor, Task};
    let (mut s, wide, ..) = landscape();
    let words: Vec<serde_json::Value> = ["Hello", "and", "welcome", "to", "the", "show."]
        .iter()
        .enumerate()
        .map(|(i, w)| json!({"text": w, "start": 0.2 + i as f64 * 0.5, "end": 0.6 + i as f64 * 0.5}))
        .collect();
    s.execute("captions.setTranscript", json!({"item": wide, "words": words, "covered": [[0, 5]], "language": "en"})).unwrap();
    let a = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    let b = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    // The second one reads as the translation (it goes above).
    let orig = s.active_comp_id().unwrap();
    s.edit("as translation", None, |p, _| {
        let t = p.comp_mut(orig).and_then(|c| c.captions.as_mut()).and_then(|c| c.track_mut(b)).unwrap();
        t.task = Task::Translate;
        Ok(())
    })
    .unwrap();
    let copy = ItemId(version(&mut s, "9:16")["sequence"].as_u64().unwrap());
    let caps = s.project.comp(copy).unwrap().captions.as_ref().unwrap();
    let at = |id: u64| match caps.track(id).unwrap().placement.anchor {
        Anchor::Custom(f) => f,
        other => panic!("{other:?}"),
    };
    assert!((at(a) - 0.65).abs() < 1e-9, "the spoken track where the version put it: {}", at(a));
    let t = caps.track(a).unwrap();
    let block = t.track_theme().text.size * (2.0 * t.track_theme().text.leading + 0.3);
    assert!(at(a) - at(b) >= block - 1e-9, "a whole two-line block apart: {} {} ({block})", at(a), at(b));
}

#[test]
fn clips_added_to_the_copy_later_fill_it_and_the_original_still_fits() {
    let (mut s, wide, tall, _) = landscape();
    let orig = s.active_comp_id().unwrap();
    let copy = ItemId(version(&mut s, "9:16")["sequence"].as_u64().unwrap());
    // A wide clip on the 9:16 copy: Fill = 320/180 (Fit would be 56 %).
    let c = LayerId(s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 6})).unwrap()["layer"].as_u64().unwrap());
    assert!((scale(&s, copy, c) - 320.0 / 180.0 * 100.0).abs() < 0.1, "{}", scale(&s, copy, c));
    // A tall clip on the landscape original still fits (the global setting, Fit).
    s.open_comp(orig);
    let o = LayerId(s.execute("clip.add", json!({"item": tall, "lane": 0, "time": 6})).unwrap()["layer"].as_u64().unwrap());
    assert!((scale(&s, orig, o) - 180.0 / 320.0 * 100.0).abs() < 0.1, "{}", scale(&s, orig, o));
    assert!(!s.project.comp(orig).unwrap().edit.as_ref().unwrap().fill_clips);
}

#[test]
fn the_fill_setting_is_saved_only_when_set() {
    use effectcraft_project::edit_sequence::EditLayout;
    let off = serde_json::to_value(EditLayout::default()).unwrap();
    assert!(off.get("fill_clips").is_none(), "{off}");
    let back: EditLayout = serde_json::from_value(off).unwrap();
    assert!(!back.fill_clips, "a sequence saved before 2580 follows the setting");
    let on = EditLayout { fill_clips: true, ..EditLayout::default() };
    let back: EditLayout = serde_json::from_value(serde_json::to_value(&on).unwrap()).unwrap();
    assert!(back.fill_clips);
}

#[test]
fn the_sequence_menu_rows_make_each_version() {
    use effectcraft_engine::menus::{MenuNode, TREE, parse};
    let tree = parse(TREE, false).unwrap();
    fn find<'a>(nodes: &'a [MenuNode], name: &str) -> Option<&'a [MenuNode]> {
        nodes.iter().find_map(|n| match n {
            MenuNode::Submenu { label, children } if label == name => Some(children.as_slice()),
            MenuNode::Submenu { children, .. } => find(children, name),
            _ => None,
        })
    }
    let rows: Vec<(String, String)> = find(&tree, "Make Versions")
        .expect("Clip > Make Versions")
        .iter()
        .filter_map(|n| match n {
            MenuNode::Item(e) if e.command == "sequence.makeVersion" => Some((e.command.clone(), e.params["aspect"].as_str().unwrap_or("").to_string())),
            _ => None,
        })
        .collect();
    assert_eq!(rows, ["9:16", "1:1", "4:5"].map(|a| ("sequence.makeVersion".to_string(), a.to_string())));
}

/// A version that fails after the duplicate gives the user's history back as it was:
/// the redo step they had (not moved to a History-panel branch), and every undo step (none trimmed
/// by the undo-levels limit on the way).
#[test]
fn a_failed_version_keeps_the_users_undo_and_redo() {
    let (mut s, ..) = landscape();
    s.execute("sequence.new", json!({"name": "Empty", "width": 320, "height": 180})).unwrap();
    let empty = s.active_comp_id().unwrap();
    s.execute("sequence.toggleAutoCrossfade", json!({})).unwrap();
    s.execute("sequence.toggleAutoCrossfade", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    // The history is at its limit: each sub-step of the command would trim the oldest step.
    s.prefs.general.undo_levels = s.history.undo.len() as _;
    let key = |h: &Vec<(String, Arc<effectcraft_project::Project>)>| h.iter().map(|(l, p)| (l.clone(), Arc::as_ptr(p) as usize)).collect::<Vec<_>>();
    let (undo, redo, branches) = (key(&s.history.undo), key(&s.history.redo), s.history.branches.len());
    let (project, items) = (s.project.clone(), s.project.items.len());
    assert_eq!(redo.len(), 1);
    assert!(s.execute("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false})).is_err());
    assert!(Arc::ptr_eq(&s.project, &project), "the project is the one before the command");
    assert_eq!(s.project.items.len(), items, "no stray copy");
    assert_eq!(key(&s.history.undo), undo, "the user's undo steps are all there");
    assert_eq!(key(&s.history.redo), redo, "the user's redo step is still a redo");
    assert_eq!(s.history.branches.len(), branches, "no branch left behind");
    assert_eq!(s.active_comp_id(), Some(empty));
    s.execute("edit.redo", json!({})).unwrap();
    assert!(!Arc::ptr_eq(&s.project, &project), "redo still redoes the user's step");
}

/// A bad `safeZone` is refused before anything is made (it used to fail after the
/// copy's reframe had started its analysis jobs).
#[test]
fn a_bad_safe_zone_is_refused_before_the_copy() {
    let (mut s, ..) = landscape();
    s.execute("captions.addTrack", json!({})).unwrap();
    let (project, steps) = (s.project.clone(), s.history.undo.len());
    let e = s.execute("sequence.makeVersion", json!({"aspect": "9:16", "safeZone": "cinema"})).unwrap_err().to_string();
    assert!(e.contains("safeZone"), "{e}");
    assert!(Arc::ptr_eq(&s.project, &project));
    assert_eq!(s.history.undo.len(), steps);
    assert!(s.jobs().is_empty(), "no analysis started for a copy that was taken back: {:?}", s.jobs().iter().map(|j| &j.id).collect::<Vec<_>>());
}
