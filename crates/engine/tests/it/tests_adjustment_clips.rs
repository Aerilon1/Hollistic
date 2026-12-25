//! Adjustment clips — an adjustment layer as a clip on a video track of the Edit view
//! (`clip.addAdjustment`): placement, the ordinary clip edits, what it refuses, the two views and
//! what it does to the picture (effects on the tracks below it, for its length, nothing above).

use std::sync::Arc;

use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound; `*.png`: a still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, audio, secs) = if path.ends_with(".png") { (FootageKind::Still, true, false, 0.0) } else { (FootageKind::Video, true, true, 10.0) };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: audio,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

fn span(s: &Session, id: LayerId) -> (f64, f64) {
    let l = layer(s, id);
    (l.in_point.seconds(), l.out_point.seconds())
}

fn lane(s: &Session, id: LayerId) -> Option<u16> {
    layer(s, id).clip.and_then(|c| c.video)
}

fn id_of(v: &Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// A full-frame solid clip of `color` on video lane `lane` over `[a, b)`.
fn solid(s: &mut Session, color: &str, lane: u64, a: f64, b: f64) -> LayerId {
    id_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": color, "lane": lane, "time": a, "duration": b - a})).unwrap())
}

fn adjust(s: &mut Session, p: Value) -> LayerId {
    id_of(&s.execute("clip.addAdjustment", p).unwrap())
}

fn invert(s: &mut Session, id: LayerId) {
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.channel.invert"})).unwrap();
}

/// The centre pixel's colour at comp time `at` (CPU render), rounded to 0..=255.
fn px(s: &Session, at: f64) -> [u8; 3] {
    let img = s.render(s.active_comp_id().unwrap(), t(at), effectcraft_render::RenderOpts::default());
    let p = img.get(i64::from(img.width / 2), i64::from(img.height / 2));
    [0, 1, 2].map(|c| (p[c].clamp(0.0, 1.0) * 255.0).round() as u8)
}

const RED: [u8; 3] = [255, 0, 0];
const CYAN: [u8; 3] = [0, 255, 255];
const BLUE: [u8; 3] = [0, 0, 255];
const YELLOW: [u8; 3] = [255, 255, 0];

fn stack(s: &Session) -> Vec<LayerId> {
    s.active_comp().unwrap().layers.iter().map(|l| l.id).collect()
}

#[test]
fn added_at_the_playhead_on_a_free_track_above_the_clips_without_moving_any() {
    let mut s = session();
    let a = solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let b = solid(&mut s, "#0000ff", 1, 2.0, 4.0);
    s.execute("layer.select", json!({"layers": []})).unwrap(); // nothing selected: the playhead and 5 s
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    let before: Vec<(f64, f64)> = [a, b].iter().map(|id| span(&s, *id)).collect();
    let steps = s.history.undo.len();
    let r = s.execute("clip.addAdjustment", json!({})).unwrap();
    let adj = id_of(&r);
    let l = layer(&s, adj);
    assert!(l.switches.adjustment);
    assert_eq!(l.name, "Adjustment layer");
    assert_eq!(span(&s, adj), (3.0, 8.0), "at the playhead, 5 s");
    assert_eq!(lane(&s, adj), Some(2), "V3: above the clips there (V1, V2)");
    assert_eq!(r["track"], json!(3));
    assert_eq!(before, [a, b].iter().map(|id| span(&s, *id)).collect::<Vec<_>>(), "nothing moved or cut");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(s.state.selected_layers, vec![adj]);
    // It is a clip on V3 (a video bar), not on the FX lane, and on top of the stack.
    let c = s.active_comp().unwrap();
    assert!(edit_sequence::is_adjustment_clip(&l) && !edit_sequence::is_fx(&l));
    let lay = edit_sequence::layout(&s.project, c);
    assert!(lay.bar(adj, BarKind::Video).is_some_and(|b| b.lane == 2 && b.row == 0));
    assert!(lay.bar(adj, BarKind::Fx).is_none() && lay.bar(adj, BarKind::Audio).is_none());
    assert_eq!(stack(&s)[0], adj);
    // sequence.info says what it is.
    let info = s.execute("comp.info", json!({})).unwrap();
    let li = info["layers"].as_array().unwrap().iter().find(|x| x["id"] == json!(adj.0)).unwrap().clone();
    assert_eq!(li["clip"]["kind"], json!("adjustment"));
    // Undo takes it away, redo brings it back where it was.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(adj).is_none());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!((span(&s, adj), lane(&s, adj)), ((3.0, 8.0), Some(2)));
}

#[test]
fn a_busy_track_gets_a_new_one_and_locked_and_caption_free_rules_hold() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    // V2 is busy at 1-2 s, V3 is locked: the first free unlocked track above is V4 (a new one).
    solid(&mut s, "#00ff00", 1, 1.0, 2.0);
    s.execute("tracks.add", json!({})).unwrap();
    let n = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    s.execute("tracks.set", json!({"index": n - 1, "locked": true})).unwrap();
    let adj = adjust(&mut s, json!({"time": 0.0, "duration": 4.0}));
    assert_eq!(lane(&s, adj), Some(n as u16), "past the locked track, on a new one");
    // An explicit track: refused when busy, locked or past V65, nothing made.
    let count = s.active_comp().unwrap().layers.len();
    let e = s.execute("clip.addAdjustment", json!({"track": 2, "time": 1.5})).unwrap_err().to_string();
    assert!(e.contains("V2 already has a clip"), "{e}");
    let e = s.execute("clip.addAdjustment", json!({"track": n, "time": 20.0})).unwrap_err().to_string();
    assert!(e.contains("locked"), "{e}");
    let e = s.execute("clip.addAdjustment", json!({"track": 0})).unwrap_err().to_string();
    assert!(e.contains("track"), "{e}");
    let e = s.execute("clip.addAdjustment", json!({"duration": -1})).unwrap_err().to_string();
    assert!(e.contains("duration"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), count, "a refusal leaves nothing behind");
    // "V2" as text, where V2 is free.
    let b = adjust(&mut s, json!({"track": "V2", "time": 5.0, "duration": 1.0}));
    assert_eq!(lane(&s, b), Some(1));
}

#[test]
fn defaults_to_the_selected_clips_or_the_work_area() {
    let mut s = session();
    let a = solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let b = solid(&mut s, "#00ff00", 1, 4.0, 7.0);
    s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    let adj = adjust(&mut s, json!({}));
    assert_eq!(span(&s, adj), (4.0, 7.0), "over the selected clip");
    assert_eq!(lane(&s, adj), Some(2));
    // Nothing selected and a work area set: over the work area.
    s.execute("layer.select", json!({"layers": []})).unwrap();
    s.execute("comp.workArea", json!({"start": 1.0, "end": 3.0})).unwrap();
    assert_eq!(s.active_comp().unwrap().work_area, (t(1.0), t(3.0)));
    let w = adjust(&mut s, json!({}));
    assert_eq!(span(&s, w), (1.0, 3.0));
    let _ = a;
}

#[test]
fn moves_trims_to_any_length_splits_copies_and_deletes_like_a_clip() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let adj = adjust(&mut s, json!({"time": 2.0, "duration": 2.0}));
    assert_eq!(lane(&s, adj), Some(1));
    // Trim both ends far past 5 s: no footage to run out of.
    s.execute("clip.trim", json!({"layers": [adj.0], "edge": "out", "delta": 30.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [adj.0], "edge": "in", "delta": -2.0})).unwrap();
    assert_eq!(span(&s, adj), (0.0, 34.0));
    // Move later and to another track.
    s.execute("clip.move", json!({"layers": [adj.0], "delta": 1.0, "lanes": 1})).unwrap();
    assert_eq!((span(&s, adj), lane(&s, adj)), ((1.0, 35.0), Some(2)));
    // Split at 5 s: two adjustment clips, both with the switch, on the same track.
    s.execute("clip.split", json!({"layers": [adj.0], "time": 5.0})).unwrap();
    let parts: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.switches.adjustment).cloned().collect();
    assert_eq!(parts.len(), 2);
    assert!(parts.iter().all(edit_sequence::is_adjustment_clip));
    assert!(parts.iter().all(|l| l.clip.as_ref().and_then(|c| c.video) == Some(2)));
    let mut spans: Vec<(f64, f64)> = parts.iter().map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(spans, vec![(1.0, 5.0), (5.0, 35.0)]);
    // Copy and paste at the playhead, duplicate: still adjustment clips.
    let n = parts.len();
    s.execute("clip.copy", json!({"layers": [adj.0]})).unwrap();
    s.execute("time.set", json!({"time": 40.0})).unwrap();
    let count = |s: &Session| s.active_comp().unwrap().layers.iter().filter(|l| l.switches.adjustment).count();
    let r = s.execute("clip.paste", json!({"lane": 2})).unwrap();
    assert_eq!(count(&s), n + 1, "pasted: {r}");
    s.execute("time.set", json!({"time": 50.0})).unwrap(); // a duplicate also lands at the playhead
    let r = s.execute("clip.duplicate", json!({"layers": [adj.0]})).unwrap();
    assert_eq!(count(&s), n + 2, "duplicated: {r}");
    let adjs: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.switches.adjustment).cloned().collect();
    assert!(adjs.iter().all(edit_sequence::is_adjustment_clip), "pasted and duplicated ones are clips too");
    // Delete.
    s.execute("clip.delete", json!({"layers": [adj.0]})).unwrap();
    assert!(s.active_comp().unwrap().layer(adj).is_none());
}

#[test]
fn dropped_over_another_adjustment_clip_it_trims_it_and_makes_no_crossfade() {
    let mut s = session();
    let a = adjust(&mut s, json!({"time": 0.0, "duration": 4.0, "track": 2}));
    let b = adjust(&mut s, json!({"time": 5.0, "duration": 4.0, "track": 2}));
    // B's head 0.5 s over A's tail: with Auto Crossfade on, an ordinary clip would cross-dissolve.
    s.execute("clip.move", json!({"layers": [b.0], "delta": -1.5, "resolve": true})).unwrap();
    let bl = layer(&s, b);
    assert!(bl.clip.as_ref().unwrap().transition_in.is_none(), "no transition");
    assert_eq!(span(&s, a), (0.0, 3.5), "A is trimmed where B starts");
    // A transition asked for is refused, saying why.
    let e = s.execute("clip.transition", json!({"layer": b.0})).unwrap_err().to_string();
    assert!(e.contains("Fade"), "{e}");
    let e = s.execute("clip.transition", json!({"layer": a.0, "edge": "out"})).unwrap_err().to_string();
    assert!(e.contains("transitions"), "{e}");
}

#[test]
fn what_needs_footage_or_sound_is_refused_with_the_reason_and_changes_nothing() {
    let mut s = session();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let v = id_of(&s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap());
    let adj = adjust(&mut s, json!({"time": 1.0, "duration": 2.0}));
    let before = s.project.clone();
    let one = json!({"layers": [adj.0]});
    for (cmd, word) in [
        ("clip.freezeFrame", "freeze"),
        ("clip.holdLastFrame", "hold"),
        ("clip.reverse", "backwards"),
        ("clip.enableTimeRemap", "retime"),
        ("clip.retimeToTime", "retime"),
        ("clip.addSpeedPoint", "retime"),
        ("clip.slip", "slip"),
        ("clip.replace", "replace"),
        ("layer.autoFaceBlur", "faces"),
        ("layer.autoReframe", "reframe"),
        ("clip.detachAudio", "sound"),
        ("clip.gain", "sound"),
        ("audio.isolateVoice", "sound"),
        ("clip.precompose", "precomp"),
    ] {
        s.execute("layer.select", one.clone()).unwrap();
        let e = s.execute(cmd, json!({"layers": [adj.0]})).unwrap_err().to_string();
        assert!(e.contains(word) && e.to_lowercase().contains("adjustment"), "{cmd}: {e}");
    }
    assert!(Arc::ptr_eq(&s.project, &before) || *s.project == *before, "nothing changed");
    // A picture refusal holds for a mix with a footage clip too; a sound one doesn't.
    let e = s.execute("clip.freezeFrame", json!({"layers": [adj.0, v.0]})).unwrap_err().to_string();
    assert!(e.contains("adjustment"), "{e}");
    let r = s.execute("clip.gain", json!({"layers": [adj.0, v.0], "db": -3.0}));
    assert!(r.as_ref().map_or_else(|e| !e.to_string().contains("adjustment"), |_| true), "{r:?}");
    // What works on it: speed / duration, fades, hide, rename.
    s.execute("clip.fade", json!({"layers": [adj.0], "edge": "in", "length": 0.5})).unwrap();
    s.execute("clip.enable", json!({"layers": [adj.0], "on": false})).unwrap();
    assert!(!layer(&s, adj).switches.video);
}

#[test]
fn an_adjustment_clip_is_an_adjustment_layer_and_a_new_adjustment_layer_becomes_a_clip() {
    let mut s = session();
    let red = solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let green = solid(&mut s, "#00ff00", 1, 0.0, 10.0);
    // Made in the Edit view: an adjustment layer, on top of the stack.
    let adj = adjust(&mut s, json!({"time": 0.0, "duration": 10.0}));
    let c = s.active_comp().unwrap();
    assert_eq!(stack(&s), vec![adj, green, red]);
    assert!(c.layer(adj).unwrap().switches.adjustment);
    // Made by Layer ▸ New ▸ Adjustment Layer (above the green one; the Layer view is
    // gone, scripts still run it): a clip on a track that keeps its place in the stack, above both clips.
    s.execute("layer.select", json!({"layers": [green.0]})).unwrap();
    let r = s.execute("layer.newAdjustment", json!({})).unwrap();
    let made = id_of(&r);
    let l = layer(&s, made);
    assert!(edit_sequence::is_adjustment_clip(&l), "a clip on a video track: {:?}", l.clip);
    let pos = |id: LayerId| stack(&s).iter().position(|x| *x == id).unwrap();
    assert!(pos(made) < pos(green) && pos(made) < pos(red), "above both clips");
    assert!(lane(&s, made).unwrap() > lane(&s, green).unwrap());
    let lay = edit_sequence::layout(&s.project, s.active_comp().unwrap());
    assert!(lay.bar(made, BarKind::Video).is_some(), "an adjustment clip in the Edit view");
    // The switch turned on for an ordinary clip: it stays on its track.
    s.execute("layer.setSwitch", json!({"layers": [green.0], "switch": "adjustment", "value": true})).unwrap();
    let g = layer(&s, green);
    assert!(edit_sequence::is_adjustment_clip(&g));
    assert_eq!(lane(&s, green), Some(1));
}

#[test]
fn moving_between_tracks_keeps_the_stack_in_track_order() {
    let mut s = session();
    let red = solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let blue = solid(&mut s, "#0000ff", 1, 0.0, 10.0);
    let adj = adjust(&mut s, json!({"time": 0.0, "duration": 10.0, "track": 3}));
    assert_eq!(stack(&s), vec![adj, blue, red]);
    // The blue clip moved up past it: blue (V4) over the adjustment (V3) over red (V1).
    s.execute("clip.move", json!({"layers": [blue.0], "lanes": 2})).unwrap();
    assert_eq!(lane(&s, blue), Some(3));
    assert_eq!(stack(&s), vec![blue, adj, red]);
    // The adjustment down to V2: still between them.
    s.execute("clip.move", json!({"layers": [adj.0], "lanes": -1})).unwrap();
    assert_eq!(lane(&s, adj), Some(1));
    assert_eq!(stack(&s), vec![blue, adj, red]);
    // And up to V5: over both.
    s.execute("clip.move", json!({"layers": [adj.0], "lanes": 3})).unwrap();
    assert_eq!(lane(&s, adj), Some(4));
    assert_eq!(stack(&s), vec![adj, blue, red]);
}

#[test]
fn it_survives_save_and_reopen() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let adj = adjust(&mut s, json!({"time": 1.0, "duration": 3.0}));
    invert(&mut s, adj);
    s.execute("clip.fade", json!({"layers": [adj.0], "edge": "out", "length": 1.0})).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("adj.ecproj");
    s.execute("file.save", json!({"path": path.to_string_lossy()})).unwrap();
    let mut s2 = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s2.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let cid = s2.project.settings.master.unwrap();
    s2.execute("comp.open", json!({"comp": cid.0})).unwrap();
    let l = s2.active_comp().unwrap().layer(adj).unwrap().clone();
    assert!(edit_sequence::is_adjustment_clip(&l));
    assert_eq!((l.in_point, l.out_point), (t(1.0), t(4.0)));
    assert!(l.clip.as_ref().unwrap().fade_out.is_some());
    assert_eq!(px(&s2, 2.0), CYAN, "its effect still renders");
}

// ---------------------------------------------------------------- the picture

#[test]
fn its_effects_change_the_tracks_below_for_its_length_and_nothing_above() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    // Blue on V3 from 4 to 5 s; the adjustment (Invert) on V2 from 2 to 6 s.
    let blue = solid(&mut s, "#0000ff", 2, 4.0, 5.0);
    let adj = adjust(&mut s, json!({"time": 2.0, "duration": 4.0, "track": 2}));
    invert(&mut s, adj);
    assert_eq!(px(&s, 1.0), RED, "before it");
    assert_eq!(px(&s, 3.0), CYAN, "under it: the red clip inverted");
    assert_eq!(px(&s, 4.5), BLUE, "the clip above it is left alone");
    assert_eq!(px(&s, 7.0), RED, "after it");
    // Trimmed longer: its new length counts.
    s.execute("clip.trim", json!({"layers": [adj.0], "edge": "out", "delta": 2.0})).unwrap();
    assert_eq!(px(&s, 7.0), CYAN);
    // Moved above the blue clip: now that one is inverted too.
    s.execute("clip.move", json!({"layers": [adj.0], "lanes": 2})).unwrap();
    assert_eq!(lane(&s, adj), Some(3));
    assert_eq!(px(&s, 4.5), YELLOW);
    // Split at 5 s and the second part deleted: from 5 s on the picture is plain again.
    s.execute("clip.split", json!({"layers": [adj.0], "time": 5.0})).unwrap();
    let tail = s.active_comp().unwrap().layers.iter().find(|l| l.switches.adjustment && l.in_point == t(5.0)).unwrap().id;
    s.execute("clip.delete", json!({"layers": [tail.0]})).unwrap();
    assert_eq!(px(&s, 3.0), CYAN, "the first part still inverts");
    assert_eq!(px(&s, 5.5), RED);
    // Hiding its track turns it off.
    s.execute("tracks.set", json!({"index": 3, "off": true})).unwrap();
    assert_eq!(px(&s, 3.0), RED);
    let _ = blue;
}

#[test]
fn a_fade_ramps_the_strength_of_its_effects() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let adj = adjust(&mut s, json!({"time": 0.0, "duration": 10.0}));
    invert(&mut s, adj);
    s.execute("clip.fade", json!({"layers": [adj.0], "edge": "in", "length": 2.0, "curve": "linear"})).unwrap();
    assert_eq!(px(&s, 0.0), RED, "fully faded: no effect");
    let mid = px(&s, 1.0);
    assert!(mid[0] > 60 && mid[0] < 200 && mid[1] > 60 && mid[1] < 200, "half way: {mid:?}");
    assert_eq!(px(&s, 3.0), CYAN);
}

#[test]
fn an_effect_given_with_the_command_is_one_undo_step() {
    let mut s = session();
    solid(&mut s, "#ff0000", 0, 0.0, 10.0);
    let steps = s.history.undo.len();
    let adj = adjust(&mut s, json!({"time": 0.0, "effect": "ec.channel.invert"}));
    assert_eq!(px(&s, 1.0), CYAN);
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(adj).is_none());
    assert_eq!(px(&s, 1.0), RED);
    // An unknown effect: nothing is left behind.
    let n = s.active_comp().unwrap().layers.len();
    assert!(s.execute("clip.addAdjustment", json!({"effect": "no such effect"})).is_err());
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
}

#[test]
fn a_vertical_version_keeps_the_whole_frame_adjusted() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Edit", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap();
    let adj = adjust(&mut s, json!({"time": 0.0, "duration": 5.0}));
    let orig = s.active_comp_id().unwrap();
    let r = s.execute("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false})).unwrap();
    let copy = effectcraft_project::ItemId(r["sequence"].as_u64().unwrap());
    let c = s.project.comp(copy).unwrap();
    let l = c.layers.iter().find(|l| l.switches.adjustment).unwrap();
    assert!(edit_sequence::is_adjustment_clip(l));
    let scale = match &l.props.prop("transform/scale").unwrap().value {
        effectcraft_keyframe::Value::Vec3(v) => v[0],
        effectcraft_keyframe::Value::Vec2(v) => v[0],
        _ => f64::NAN,
    };
    // A 64x36 solid in a 36x64 frame: 64/36 = 178 % covers it.
    assert!((scale - 64.0 / 36.0 * 100.0).abs() < 0.5, "{scale}");
    // The original's adjustment clip is untouched.
    let o = s.project.comp(orig).unwrap().layer(adj).unwrap();
    assert!(matches!(&o.props.prop("transform/scale").unwrap().value, effectcraft_keyframe::Value::Vec3(v) if (v[0] - 100.0).abs() < 1e-6));
}
