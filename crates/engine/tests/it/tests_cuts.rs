//! The cut engine and Remove Silence.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// Speech (a −20 dBFS tone) except in quiet stretches (−70 dBFS): `talk.mp4` is quiet in
/// [2, 3) and [5, 6) s; `music.wav` is loud all the time.
struct Speech;
impl FootageSource for Speech {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, f: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let music = f.path.ends_with(".wav");
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = t.seconds() + i as f64 / rate as f64;
            let quiet = !music && ((2.0..3.0).contains(&s) || (5.0..6.0).contains(&s));
            let amp = if quiet { 0.000_45 } else { 0.14 };
            let v = amp * (i as f32 * 0.3).sin();
            out.push(v);
            out.push(v);
        }
        Some(out)
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, secs) = if path.ends_with(".wav") { (FootageKind::Audio, false, 30.0) } else { (FootageKind::Video, true, 10.0) };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn sequence() -> Session {
    let mut s = Session { footage: Arc::new(Speech), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, item: u64, lane: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

/// The comp's clips from `item`, by in point.
fn pieces(s: &Session, item: u64) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

fn near(a: Tick, b: f64) -> bool {
    (a.seconds() - b).abs() < 0.05
}

#[test]
fn preview_finds_the_quiet_stretches_without_editing() {
    let mut s = sequence();
    // Its own file: the envelopes are cached for the session (other tests measure talk.mp4).
    let mp4 = import(&mut s, "/m/preview-only.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let rev = s.revision;
    let r = s.execute("edit.removeSilence", json!({"layers": [a.0], "preview": true})).unwrap();
    // Not analysed yet: the dialog runs edit.analyzeSilence first.
    assert_eq!(r["analysed"], false);
    s.execute("edit.analyzeSilence", json!({"layers": [a.0], "wait": true})).unwrap();
    let r = s.execute("edit.removeSilence", json!({"layers": [a.0], "preview": true})).unwrap();
    assert_eq!(r["cuts"], 2, "{r}");
    let ranges = r["ranges"].as_array().unwrap();
    // Padding: 150 ms kept after speech, 100 ms before it (shrunk to whole frames).
    assert!((ranges[0][0].as_f64().unwrap() - 2.17).abs() < 0.05, "{r}");
    assert!((ranges[0][1].as_f64().unwrap() - 2.88).abs() < 0.05, "{r}");
    assert_eq!(s.revision, rev);
    // A higher threshold than the quiet level finds the same, a lower one nothing.
    let r = s.execute("edit.removeSilence", json!({"layers": [a.0], "preview": true, "threshold": -75})).unwrap();
    assert_eq!(r["cuts"], 0, "{r}");
    let h = s.execute("edit.silenceLevels", json!({"layers": [a.0]})).unwrap();
    assert_eq!(h["bins"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).sum::<u64>(), 1000);
}

#[test]
fn remove_silence_cuts_and_closes_the_gaps_in_one_undo_step() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("comp.addMarker", json!({"time": 12.0})).unwrap();
    let markers_before: Vec<Tick> = s.active_comp().unwrap().markers.iter().map(|m| m.time).collect();
    let r = s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0]})).unwrap();
    assert_eq!(r["cuts"], 2, "{r}");
    let removed = r["removed"].as_f64().unwrap();
    assert!((removed - 1.42).abs() < 0.1, "{r}");
    let p = pieces(&s, mp4);
    // a → three pieces back to back, then b moved left by what was removed.
    assert_eq!(p.len(), 4, "{:?}", p.iter().map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect::<Vec<_>>());
    for w in p.windows(2) {
        assert_eq!(w[0].out_point, w[1].in_point);
    }
    assert!(near(p[3].in_point, 10.0 - removed));
    assert_eq!(p[3].id, b);
    // The media continues where the cut ended: piece 2 starts at the media after the cut.
    assert!(near(p[1].layer_time(p[1].in_point), 2.88));
    // One-frame audio fades at the new edges, none at the untouched ones.
    let one = FrameRate::FPS_30.frame_duration();
    assert_eq!(p[0].clip.as_ref().unwrap().fade_out.map(|f| (f.len, f.video, f.audio)), Some((one, false, true)));
    assert_eq!(p[1].clip.as_ref().unwrap().fade_in.map(|f| f.len), Some(one));
    assert!(p[0].clip.as_ref().unwrap().fade_in.is_none());
    // A joined clip has no link group; its pieces don't get one either.
    assert!(p.iter().all(|l| l.clip.as_ref().unwrap().link.is_none()));
    // Markers after the cuts moved with the clips.
    let markers: Vec<Tick> = s.active_comp().unwrap().markers.iter().map(|m| m.time).collect();
    assert_eq!(markers_before.len(), 1);
    assert!(near(markers[0], markers_before[0].seconds() - removed), "{markers:?}");
    // One undo step restores the clip.
    assert!(s.undo());
    let p = pieces(&s, mp4);
    assert_eq!(p.len(), 2);
    assert_eq!((p[0].in_point, p[0].out_point), (t(0.0), t(10.0)));
}

#[test]
fn applying_again_finds_nothing() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    add(&mut s, mp4, 0, 0.0);
    s.execute("edit.removeSilence", json!({"wait": true, "scope": "all"})).unwrap();
    let n = pieces(&s, mp4).len();
    let r = s.execute("edit.removeSilence", json!({"wait": true, "scope": "all"})).unwrap();
    assert_eq!(r["cuts"], 0, "{r}");
    assert_eq!(pieces(&s, mp4).len(), n);
}

#[test]
fn a_locked_music_bed_stays_and_its_sound_does_not_hide_the_pauses() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let wav = import(&mut s, "/m/music.wav");
    let a = add(&mut s, mp4, 0, 0.0);
    let m = add(&mut s, wav, 1, 0.0);
    s.execute("tracks.set", json!({"audio": true, "index": 1, "locked": true})).unwrap();
    let r = s.execute("edit.removeSilence", json!({"wait": true, "scope": "all"})).unwrap();
    assert_eq!(r["cuts"], 2, "{r}");
    let music = s.active_comp().unwrap().layer(m).unwrap().clone();
    assert_eq!((music.in_point, music.out_point), (t(0.0), t(30.0)));
    assert!(pieces(&s, mp4).len() == 3);
    let _ = a;
}

#[test]
fn disable_keeps_the_gaps_and_markers_mode_cuts_nothing() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0], "apply": "disable"})).unwrap();
    let p = pieces(&s, mp4);
    assert_eq!(p.len(), 5);
    assert_eq!(p.last().unwrap().out_point, t(10.0));
    assert!(!p[1].switches.audio && !p[1].switches.video);
    assert!(p[0].switches.audio && p[2].switches.video);
    assert!(s.undo());
    s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0], "apply": "markers"})).unwrap();
    assert_eq!(pieces(&s, mp4).len(), 1);
    let m: Vec<(String, f64)> = s.active_comp().unwrap().markers.iter().map(|m| (m.comment.clone(), m.duration.seconds())).collect();
    assert_eq!(m.len(), 2, "{m:?}");
    assert_eq!(m[0].0, "silence");
}

#[test]
fn punch_in_scales_every_second_piece() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.transform", json!({"layers": [a.0], "op": "fitWidth"})).ok();
    let base = match s.active_comp().unwrap().layer(a).unwrap().props.prop("transform/scale").unwrap().value {
        KV::Vec3(v) => v[0],
        KV::Vec2(v) => v[0],
        _ => 100.0,
    };
    s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0], "join": "punchIn"})).unwrap();
    let sc: Vec<f64> = pieces(&s, mp4)
        .iter()
        .map(|l| match l.props.prop("transform/scale").unwrap().value {
            KV::Vec3(v) => v[0],
            KV::Vec2(v) => v[0],
            _ => 0.0,
        })
        .collect();
    assert_eq!(sc.len(), 3);
    assert!((sc[0] - base).abs() < 1e-9 && (sc[1] - base * 1.08).abs() < 1e-9 && (sc[2] - base).abs() < 1e-9, "{sc:?}");
}

#[test]
fn dissolve_joins_overlap_through_a_transition() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0], "join": "dissolve"})).unwrap();
    let p = pieces(&s, mp4);
    assert_eq!(p.len(), 3);
    let one = FrameRate::FPS_30.frame_duration();
    assert_eq!(p[0].out_point - p[1].in_point, Tick(one.0 * 6));
    assert!(p[1].clip.as_ref().unwrap().transition_in.is_some());
}

#[test]
fn detached_audio_cuts_its_picture_too() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap();
    let audio: Vec<LayerId> = s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().is_some_and(|c| c.video.is_none())).map(|l| l.id).collect();
    assert_eq!(audio.len(), 1);
    s.execute("edit.removeSilence", json!({"wait": true, "layers": [audio[0].0]})).unwrap();
    let p = pieces(&s, mp4);
    // Three video pieces and three audio pieces, pairwise aligned.
    assert_eq!(p.len(), 6);
    let v: Vec<(Tick, Tick)> = p.iter().filter(|l| l.clip.as_ref().unwrap().video.is_some()).map(|l| (l.in_point, l.out_point)).collect();
    // Each video piece is linked to its audio piece only (pieces don't move together).
    let mut links: Vec<u64> = p.iter().map(|l| l.clip.as_ref().unwrap().link.unwrap()).collect();
    links.sort();
    links.dedup();
    assert_eq!(links.len(), 3);
    let au: Vec<(Tick, Tick)> = p.iter().filter(|l| l.clip.as_ref().unwrap().video.is_none()).map(|l| (l.in_point, l.out_point)).collect();
    assert_eq!(v, au);
}

#[test]
fn classic_comps_shift_later_layers_and_key_audio_fades() {
    let mut s = Session { footage: Arc::new(Speech), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "duration": 30, "frameRate": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a classic comp
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = LayerId(s.execute("layer.addItem", json!({"item": mp4})).unwrap()["layer"].as_u64().unwrap());
    let later = LayerId(s.execute("layer.newSolid", json!({"name": "Later"})).unwrap()["layer"].as_u64().unwrap());
    let cid = s.active_comp_id().unwrap();
    s.edit("t", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, later)?;
        l.start_time = t(8.0);
        l.in_point = t(8.0);
        Ok(())
    })
    .unwrap();
    let r = s.execute("edit.removeSilence", json!({"wait": true, "layers": [a.0]})).unwrap();
    let removed = r["removed"].as_f64().unwrap();
    assert_eq!(r["cuts"], 2);
    let p = pieces(&s, mp4);
    assert_eq!(p.len(), 3);
    for w in p.windows(2) {
        assert_eq!(w[0].out_point, w[1].in_point);
    }
    // Fades are Audio Levels keys: the middle piece fades in and out.
    let keys = &p[1].props.prop("audio/levels").unwrap().keys;
    assert_eq!(keys.len(), 4);
    let l = s.active_comp().unwrap().layer(later).unwrap();
    assert!(near(l.in_point, 8.0 - removed), "{} {removed}", l.in_point.seconds());
}

#[test]
fn apply_cuts_takes_explicit_ranges() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let r: Value = s.execute("edit.applyCuts", json!({"layers": [a.0], "ranges": [[1.0, 2.0], [4.0, 4.5]]})).unwrap();
    assert_eq!(r["cuts"], 2);
    let p = pieces(&s, mp4);
    assert_eq!(p.len(), 3);
    assert_eq!(p.last().unwrap().out_point, t(8.5));
    // Locked clips aren't cut.
    s.execute("layer.setSwitch", json!({"layers": [p[0].id.0], "switch": "locked", "value": true})).unwrap();
    assert!(s.active_comp().unwrap().layer(p[0].id).unwrap().switches.locked);
    let r = s.execute("edit.applyCuts", json!({"layers": [p[0].id.0], "ranges": [[0.2, 0.5]]})).unwrap();
    assert_eq!(r["cuts"], 0);
}

/// Audio that isn't measured yet is measured in a background job (not on the
/// calling thread, the app's UI thread for scripts and agents), then cut in one step.
#[test]
fn remove_silence_measures_unmeasured_audio_in_the_background() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk-measured-later.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let r = s.execute("edit.removeSilence", json!({"layers": [a.0]})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(r["job"].as_str().is_some_and(|j| j.starts_with("task:")), "{r}");
    s.execute("jobs.wait", json!({})).unwrap();
    assert_eq!(pieces(&s, mp4).len(), 3);
    // One undo step restores the clip.
    assert!(s.undo());
    assert_eq!(pieces(&s, mp4).len(), 1);
}

/// The background Remove Silence cuts the clips it measured, not whatever
/// is selected when the measuring ends (the user kept editing meanwhile).
#[test]
fn background_remove_silence_cuts_the_clips_it_measured() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/m/talk-selection-moves.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 20.0);
    s.state.selected_layers = vec![a];
    let r = s.execute("edit.removeSilence", json!({})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    // The same file: measured by the job too, so it could be cut.
    s.state.selected_layers = vec![b];
    s.execute("jobs.wait", json!({})).unwrap();
    let job = s.job_log.last().map(|j| (j.status.clone(), j.message.clone()));
    assert_eq!(pieces(&s, mp4).len(), 4, "{job:?}");
    let comp = s.active_comp().unwrap();
    let kept = comp.layer(b).unwrap();
    assert!(near(kept.out_point - kept.in_point, 10.0), "the clip selected meanwhile was cut: {job:?}");
    assert!(job.is_some_and(|(st, m)| st == "done" && m.contains("2 cut")));
}
