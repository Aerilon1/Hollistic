//! Settings ▸ Editing (`Prefs::editing`) feeds new sequences, stills and the automatic
//! Frame Mix, and a project file remembers which sequences were open in Layer view.

use std::sync::Arc;

use effectcraft_project::edit_sequence::RippleMode;
use effectcraft_project::{Footage, FootageKind, FrameBlend};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound at 30 fps; `*_23976.mp4`: the same at 23.976 fps;
/// `*_24.mp4` at 24 fps; `*.png`: a still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        if path.ends_with(".png") {
            return Ok(Footage { path: path.into(), kind: FootageKind::Still, width: 64, height: 36, loop_count: 1, ..Default::default() });
        }
        let frame_rate = if path.ends_with("_23976.mp4") {
            FrameRate::FPS_23_976
        } else if path.ends_with("_24.mp4") {
            FrameRate::FPS_24
        } else {
            FrameRate::FPS_30
        };
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn session() -> Session {
    Session { importer: Some(Arc::new(Media)), ..Default::default() }
}

fn set(s: &mut Session, key: &str, value: serde_json::Value) {
    s.execute("prefs.set", json!({"key": key, "value": value})).unwrap_or_else(|e| panic!("{key}: {e}"));
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn edit_of(s: &Session, comp: u64) -> effectcraft_project::edit_sequence::EditLayout {
    s.project.comp(effectcraft_project::ItemId(comp)).and_then(|c| c.edit.clone()).unwrap()
}

/// A folder of its own in the system temp folder (never the user's settings or config folders).
fn temp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-0650-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn the_editing_page_opens_and_is_listed() {
    let mut s = session();
    s.execute("prefs.open", json!({"page": "Editing"})).unwrap();
    let opened = s
        .drain_events()
        .iter()
        .any(|e| matches!(e, effectcraft_engine::Event::Frontend { command, params } if command == "app.settings" && params["page"] == "editing"));
    assert!(opened, "prefs.open names the page `editing`");
    let pages = s.execute("prefs.pages", json!({})).unwrap();
    let page = pages.as_array().unwrap().iter().find(|p| p["id"] == "editing").expect("the Editing page");
    let keys: Vec<&str> = page["items"].as_array().unwrap().iter().filter_map(|i| i["key"].as_str()).collect();
    assert_eq!(
        keys,
        [
            "editing.videoTracks",
            "editing.audioTracks",
            "editing.ripple",
            "editing.autoCrossfade",
            "editing.transitionS",
            "editing.transitionCurve",
            "editing.stillS",
            "editing.showSetupForNew",
            "editing.blendMismatched",
            "editing.scaleClips",
            "editing.removeEmptyText"
        ]
    );
    for k in keys {
        assert!(s.prefs.get(k).is_some(), "{k} is a real setting");
    }
}

#[test]
fn a_new_sequence_starts_with_the_editing_prefs() {
    let mut s = session();
    // The defaults are what a sequence always started with.
    let id = s.execute("sequence.new", json!({})).unwrap()["comp"].as_u64().unwrap();
    let e = edit_of(&s, id);
    assert_eq!((e.video_tracks.len(), e.audio_tracks.len(), e.ripple, e.auto_crossfade), (2, 2, RippleMode::Off, true));
    set(&mut s, "editing.videoTracks", json!(4));
    set(&mut s, "editing.audioTracks", json!(1));
    set(&mut s, "editing.ripple", json!("all"));
    set(&mut s, "editing.autoCrossfade", json!(false));
    set(&mut s, "editing.transitionS", json!(0.5));
    set(&mut s, "editing.transitionCurve", json!("fast"));
    let id = s.execute("sequence.new", json!({})).unwrap()["comp"].as_u64().unwrap();
    let e = edit_of(&s, id);
    assert_eq!(e.video_tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["V1", "V2", "V3", "V4"]);
    assert_eq!(e.audio_tracks.len(), 1);
    assert_eq!((e.ripple, e.auto_crossfade, e.default_fade_curve.id()), (RippleMode::All, false, "fast"));
    assert_eq!(e.default_transition, Tick::from_seconds_f64(0.5));
    // Explicit params still win (agents unchanged).
    let id = s
        .execute(
            "sequence.new",
            json!({"ripple": "off", "videoTracks": 1, "audioTracks": 3, "autoCrossfade": true, "defaultTransition": 2.0, "defaultCurve": "linear"}),
        )
        .unwrap()["comp"]
        .as_u64()
        .unwrap();
    let e = edit_of(&s, id);
    assert_eq!((e.video_tracks.len(), e.audio_tracks.len(), e.ripple, e.auto_crossfade), (1, 3, RippleMode::Off, true));
    assert_eq!((e.default_transition, e.default_fade_curve.id()), (Tick::from_seconds_f64(2.0), "linear"));
    // A bad value is an error, not a silently ignored one.
    assert!(s.execute("sequence.new", json!({"ripple": "sideways"})).is_err());
    // The sequences made before keep what they had.
    let first = s.project.comps().find(|(_, c)| c.edit.is_some()).map(|(id, _)| id.0).unwrap();
    assert_eq!(edit_of(&s, first).video_tracks.len(), 2);
}

#[test]
fn project_setup_and_new_sequence_from_footage_use_them_too() {
    let mut s = session();
    set(&mut s, "editing.videoTracks", json!(3));
    set(&mut s, "editing.ripple", json!("track"));
    s.execute("project.setup", json!({"name": "Master"})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    assert_eq!((edit_of(&s, master).video_tracks.len(), edit_of(&s, master).ripple), (3, RippleMode::Track));
    // The classic start is a sequence too, with the same tracks, on tracks.
    s.execute("project.setup", json!({"kind": "comp"})).unwrap();
    let classic = s.active_comp_id().unwrap();
    assert_eq!(edit_of(&s, classic.0).video_tracks.len(), 3);
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s));
    // New Sequence from Footage.
    let item = import(&mut s, "/m/a.mp4");
    let r = s.execute("sequence.fromFootage", json!({"item": item})).unwrap();
    let id = r["comp"].as_u64().unwrap();
    assert_eq!((edit_of(&s, id).video_tracks.len(), edit_of(&s, id).ripple), (3, RippleMode::Track));
    // The setup dialog's choices ride along as params.
    s.execute("project.setup", json!({"name": "Master", "videoTracks": 5, "ripple": "off", "defaultTransition": 0.25})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let e = edit_of(&s, master);
    assert_eq!((e.video_tracks.len(), e.ripple, e.default_transition), (5, RippleMode::Off, Tick::from_seconds_f64(0.25)));
}

/// Convert to Sequence starts from the Editing prefs, as New Sequence does.
#[test]
fn convert_to_sequence_uses_the_editing_prefs() {
    let mut s = session();
    set(&mut s, "editing.videoTracks", json!(3));
    set(&mut s, "editing.audioTracks", json!(3));
    set(&mut s, "editing.ripple", json!("track"));
    set(&mut s, "editing.transitionS", json!(0.5));
    s.execute("project.setup", json!({"kind": "comp", "name": "Plain"})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // the classic start is a sequence now
    let id = s.active_comp_id().unwrap().0;
    assert!(s.active_comp().unwrap().edit.is_none());
    s.execute("sequence.convert", json!({})).unwrap();
    let e = edit_of(&s, id);
    assert_eq!((e.video_tracks.len(), e.audio_tracks.len(), e.ripple), (3, 3, RippleMode::Track));
    assert_eq!(e.default_transition, Tick::from_seconds_f64(0.5));
}

/// A title lasts the Editing still length, else the Import one; a `duration` wins.
#[test]
fn a_title_lasts_the_editing_still_length() {
    let mut s = session();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 60})).unwrap();
    let len = |s: &mut Session, p: serde_json::Value| {
        let l = s.execute("clip.addTitle", p).unwrap()["layer"].as_u64().unwrap();
        let l = s.active_comp().unwrap().layer(effectcraft_project::LayerId(l)).unwrap().clone();
        l.out_point - l.in_point
    };
    assert_eq!(len(&mut s, json!({"time": 0.0})), Tick::from_seconds_f64(5.0), "the Import still length is 5 s");
    set(&mut s, "editing.stillS", json!(3.0));
    assert_eq!(len(&mut s, json!({"time": 10.0})), Tick::from_seconds_f64(3.0));
    assert_eq!(len(&mut s, json!({"time": 20.0, "duration": 1.0})), Tick::from_seconds_f64(1.0), "an explicit duration wins");
}

#[test]
fn a_still_lasts_the_editing_length_or_the_import_one() {
    let mut s = session();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 60})).unwrap();
    let png = import(&mut s, "/m/still.png");
    let len = |s: &mut Session, time: f64| {
        let l = s.execute("clip.add", json!({"item": png, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap();
        let l = s.active_comp().unwrap().layer(effectcraft_project::LayerId(l)).unwrap().clone();
        l.out_point - l.in_point
    };
    set(&mut s, "import.stillSeconds", json!(4.0));
    assert_eq!(len(&mut s, 0.0), Tick::from_seconds_f64(4.0), "0 follows Settings > Import");
    set(&mut s, "editing.stillS", json!(2.0));
    assert_eq!(len(&mut s, 10.0), Tick::from_seconds_f64(2.0));
    // A new sequence from a still takes it too.
    let r = s.execute("sequence.fromFootage", json!({"item": png})).unwrap();
    let c = s.project.comp(effectcraft_project::ItemId(r["comp"].as_u64().unwrap())).unwrap();
    assert_eq!(c.duration, Tick::from_seconds_f64(2.0));
}

#[test]
fn frame_mix_for_a_clip_of_another_frame_rate_only_when_the_pref_is_on() {
    let mut s = session();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 24, "duration": 60})).unwrap();
    let odd = import(&mut s, "/m/a_23976.mp4");
    let same = import(&mut s, "/m/b_24.mp4");
    let thirty = import(&mut s, "/m/c.mp4");
    let png = import(&mut s, "/m/still.png");
    let blend = |s: &mut Session, item: u64, lane: u64, time: f64| {
        let l = s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap();
        s.active_comp().unwrap().layer(effectcraft_project::LayerId(l)).unwrap().switches.frame_blend
    };
    // Hollistic: on by default; turned off, nothing changes.
    assert!(s.prefs.editing.blend_mismatched, "on by default");
    set(&mut s, "editing.blendMismatched", json!(false));
    assert_eq!(blend(&mut s, odd, 0, 0.0), FrameBlend::Off);
    set(&mut s, "editing.blendMismatched", json!(true));
    assert_eq!(blend(&mut s, odd, 0, 20.0), FrameBlend::FrameMix);
    assert!(s.active_comp().unwrap().enable_frame_blending);
    assert_eq!(blend(&mut s, thirty, 1, 0.0), FrameBlend::FrameMix);
    // 24 in 24 and a still never change.
    assert_eq!(blend(&mut s, same, 1, 20.0), FrameBlend::Off);
    assert_eq!(blend(&mut s, png, 2, 0.0), FrameBlend::Off);
    // The clip and its blending are one undo step: undoing the four clips added after the first
    // leaves it alone, unblended.
    for _ in 0..4 {
        s.execute("edit.undo", json!({})).unwrap();
    }
    let c = s.active_comp().unwrap();
    assert_eq!(c.layers.len(), 1);
    assert!(c.layers.iter().all(|l| l.switches.frame_blend == FrameBlend::Off));
}

// ---------------------------------------------------------------- saved view

/// A project with the master sequence and a second one, "B".
fn two_sequences() -> (Session, u64, u64) {
    let mut s = session();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let b = s.execute("sequence.new", json!({"name": "B", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap()["comp"].as_u64().unwrap();
    (s, master, b)
}

/// upstream's saved `compTimes` come back: each sequence reopens at its own
/// time.
#[test]
fn a_project_reopens_each_sequence_at_its_time() {
    let (mut s, master, b) = two_sequences();
    let (m_id, b_id) = (effectcraft_project::ItemId(master), effectcraft_project::ItemId(b));
    s.set_time_of(m_id, Tick::from_seconds_f64(3.0));
    s.set_time_of(b_id, Tick::from_seconds_f64(2.0));
    let d = temp_dir("view_time");
    let path = d.join("ViewTime.ecproj");
    s.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    let mut o = session();
    o.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    assert_eq!(o.time_of(m_id), Tick::from_seconds_f64(3.0), "the master's time");
    assert_eq!(o.time_of(b_id), Tick::from_seconds_f64(2.0), "B's time");
    let _ = std::fs::remove_dir_all(d);
}
