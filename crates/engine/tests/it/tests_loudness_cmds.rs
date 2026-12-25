//! `audio.analyzeLoudness`, `audio.lastLoudness`, `audio.meter`,
//! `audio.resetLoudness` and `audio.normalize` through a `Session` (moved here from the engine
//! lib's `commands/audio.rs`; the pure planning tests are in `effectcraft-audio`'s `tests/it`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use effectcraft_effects::loudness::LoudnessMeter;
use effectcraft_engine::Session;
use effectcraft_project::edit_sequence;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

/// A 997 Hz sine, the same in both channels, with a phase that follows the source time; each
/// `audio` call can be slowed (the cancel test).
struct Tone {
    amp: f32,
    delay: Duration,
}
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let t0 = start.seconds();
        Some(
            (0..frames)
                .flat_map(|i| {
                    let v = self.amp * (std::f64::consts::TAU * 997.0 * (t0 + i as f64 / f64::from(rate))).sin() as f32;
                    [v, v]
                })
                .collect(),
        )
    }
}

/// −23 dBFS peak: a stereo 1 kHz-ish sine at this level reads −23.0 LUFS (EBU Tech 3341).
fn minus_23() -> f32 {
    10f32.powf(-23.0 / 20.0)
}

/// A session whose active comp (`comp_secs` long) holds one tone layer (`None`: no layers).
fn scene(tone: Option<Tone>, comp_secs: f64) -> (Session, ItemId) {
    static N: AtomicU32 = AtomicU32::new(0);
    let have = tone.is_some();
    let mut s = Session { footage: Arc::new(tone.unwrap_or(Tone { amp: 0.0, delay: Duration::ZERO })), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "duration": comp_secs, "frameRate": 10})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; a plain comp keeps its length under longer footage
    if have {
        let f = Footage {
            path: format!("engine-loudness-{}-{}.wav", std::process::id(), N.fetch_add(1, Ordering::Relaxed)),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(10, 1),
            duration: Tick::from_seconds_f64(comp_secs * 2.0),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        };
        let item = Arc::make_mut(&mut s.project).add_item("Tone", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
        s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    }
    let cid = s.active_comp_id().unwrap();
    (s, cid)
}

fn near(v: &Value, want: f64, tol: f64) -> bool {
    v.as_f64().is_some_and(|x| (x - want).abs() <= tol)
}

#[test]
fn analyzing_a_minus_23_dbfs_tone_reads_minus_23_lufs() {
    let (mut s, cid) = scene(Some(Tone { amp: minus_23(), delay: Duration::ZERO }), 6.0);
    let r = s.execute("audio.analyzeLoudness", json!({"wait": true, "curve": true})).unwrap();
    assert!(near(&r["integrated"], -23.0, 0.1), "{r}");
    assert!(near(&r["maxShortTerm"], -23.0, 0.1), "{r}");
    assert!(near(&r["seconds"], 6.0, 1e-9), "{r}");
    assert_eq!(r["curve"].as_array().map(Vec::len), Some(6), "one value per second: {r}");
    // The last result is kept per comp, fresh until the project changes.
    let last = s.execute("audio.lastLoudness", json!({})).unwrap();
    assert_eq!(last["stale"], json!(false));
    assert!(near(&last["result"]["integrated"], -23.0, 0.1), "{last}");
    assert_eq!(last["result"]["comp"], json!(cid.0));
    s.edit("Change", None, |p, _| {
        p.settings.comment = "changed".into();
        Ok(())
    })
    .unwrap();
    let last = s.execute("audio.lastLoudness", json!({})).unwrap();
    assert_eq!(last["stale"], json!(true), "an edit makes the result stale");
}

#[test]
fn an_empty_comp_has_no_integrated_loudness() {
    let (mut s, _) = scene(None, 3.0);
    let r = s.execute("audio.analyzeLoudness", json!({"wait": true})).unwrap();
    assert!(r["integrated"].is_null() && r["lra"].is_null(), "{r}");
    assert!(near(&r["seconds"], 3.0, 1e-9), "{r}");
}

#[test]
fn nothing_is_stored_before_an_analysis_and_headless_has_no_preview_meter() {
    let (mut s, _) = scene(Some(Tone { amp: 0.1, delay: Duration::ZERO }), 2.0);
    assert!(s.execute("audio.lastLoudness", json!({})).unwrap().is_null());
    assert!(s.execute("audio.meter", json!({})).unwrap().is_null());
}

#[test]
fn cancelling_an_analysis_stores_no_result() {
    // 60 one-second chunks of 30 ms each: still running when it is cancelled.
    let (mut s, _) = scene(Some(Tone { amp: 0.1, delay: Duration::from_millis(30) }), 60.0);
    let r = s.execute("audio.analyzeLoudness", json!({})).unwrap();
    let id = r["job"].as_str().unwrap().to_string();
    assert_eq!(s.execute("jobs.cancel", json!({"job": id})).unwrap()["cancelled"], json!(true));
    s.execute("jobs.wait", json!({})).unwrap();
    assert_eq!(s.job_log.last().map(|j| j.status.as_str()), Some("cancelled"));
    assert!(s.execute("audio.lastLoudness", json!({})).unwrap().is_null(), "a cancelled analysis keeps no result");
}

#[test]
fn a_dropped_sessions_result_is_never_read_by_a_later_session() {
    // The results are keyed by the session's layer cache address: a freed address must not be
    // handed to a new session that then reads the old session's result.
    for _ in 0..40 {
        let (mut a, _) = scene(Some(Tone { amp: 0.1, delay: Duration::ZERO }), 2.0);
        a.execute("audio.analyzeLoudness", json!({"wait": true})).unwrap();
        assert!(!a.execute("audio.lastLoudness", json!({})).unwrap().is_null());
        drop(a);
        let (mut b, _) = scene(None, 1.0);
        assert!(b.execute("audio.lastLoudness", json!({})).unwrap().is_null(), "a new session saw a dropped session's result");
    }
}

#[test]
fn chunked_analysis_equals_one_meter_over_the_whole_span() {
    let (mut s, cid) = scene(Some(Tone { amp: 0.2, delay: Duration::ZERO }), 6.0);
    let rate = 44_100u32;
    // Three whole chunks and a half one, starting off the second grid.
    let r = s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "custom", "start": 0.25, "end": 3.75, "rate": rate})).unwrap();
    let first = Tick::from_seconds_f64(0.25).to_units_floor(i64::from(rate));
    let n = (Tick::from_seconds_f64(3.75).to_units_floor(i64::from(rate)) - first) as usize;
    assert_eq!(n, 154_350);
    let whole = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), None, cid, Tick::from_units(first, i64::from(rate)), n, rate);
    let mut meter = LoudnessMeter::new(rate, 2, false).unwrap();
    meter.push(&whole);
    let want = meter.snapshot();
    for (key, want) in [("integrated", want.integrated), ("lra", want.lra), ("truePeak", want.true_peak), ("maxShortTerm", want.max_short_term)] {
        match want {
            Some(w) => assert!(near(&r[key], w, 1e-6), "{key}: {} against {w}", r[key]),
            None => assert!(r[key].is_null(), "{key}: {}", r[key]),
        }
    }
    assert!(near(&r["seconds"], want.seconds, 1e-9));
}

#[test]
fn span_and_rate_are_validated() {
    let (mut s, _) = scene(Some(Tone { amp: 0.1, delay: Duration::ZERO }), 4.0);
    assert!(s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "nonsense"})).is_err());
    assert!(s.execute("audio.analyzeLoudness", json!({"wait": true, "start": 3.0, "end": 2.0})).is_err());
    let r = s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "comp", "rate": 1})).unwrap();
    assert_eq!(r["rate"], json!(8_000), "the rate is clamped");
}

// ----------------------------------------------------------------------------------------
// audio.normalize
// ----------------------------------------------------------------------------------------

/// A quiet 997 Hz sine with a full-scale-ish single-sample click (0.5) every second: a spiky
/// clip whose true peak is far above its loudness.
struct Spiky {
    amp: f32,
}
impl FootageSource for Spiky {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = (start.seconds() * f64::from(rate)).round() as i64;
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let idx = first + i;
                    let click = if idx > 0 && idx % i64::from(rate) == 0 { 0.5 } else { 0.0 };
                    let v = self.amp * (std::f64::consts::TAU * 997.0 * idx as f64 / f64::from(rate)).sin() as f32 + click;
                    [v, v]
                })
                .collect(),
        )
    }
}

/// A session whose active comp (`comp_secs` long) holds `n` layers of one footage item that
/// plays `source`; the layer ids.
fn scene_n(source: impl FootageSource + 'static, comp_secs: f64, n: usize) -> (Session, Vec<LayerId>) {
    static N: AtomicU32 = AtomicU32::new(0);
    let mut s = Session { footage: Arc::new(source), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "duration": comp_secs, "frameRate": 10})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; a plain comp keeps its length under longer footage
    let f = Footage {
        path: format!("engine-normalize-{}-{}.wav", std::process::id(), N.fetch_add(1, Ordering::Relaxed)),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(10, 1),
        duration: Tick::from_seconds_f64(comp_secs * 2.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Tone", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    for _ in 0..n {
        s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    }
    let ids = s.active_comp().unwrap().layers.iter().map(|l| l.id).collect();
    (s, ids)
}

fn levels_of(s: &Session, id: LayerId) -> [f64; 2] {
    match s.active_comp().and_then(|c| c.layer(id)).and_then(|l| l.props.prop(edit_sequence::LEVELS)).map(|p| p.value.clone()) {
        Some(effectcraft_keyframe::Value::Vec2(v)) => v,
        other => panic!("Audio Levels: {other:?}"),
    }
}

/// The comp measured as a whole (one clip in it: the clip alone).
fn analyzed(s: &mut Session) -> Value {
    s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "comp"})).unwrap()
}

/// −30 LUFS: 7 dB under the −23 dBFS tone.
fn minus_30() -> f32 {
    minus_23() * 10f32.powf(-7.0 / 20.0)
}

#[test]
fn normalizing_a_quiet_clip_to_minus_16_lufs_measures_minus_16_afterwards() {
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::ZERO }, 6.0, 1);
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0], "target": -16.0, "wait": true})).unwrap();
    let row = &r["layers"][0];
    assert!(near(&row["measured"], -30.0, 0.1), "{r}");
    assert!(near(&row["gain"], 14.0, 0.15), "{r}");
    assert!(row.get("limited").is_none(), "{r}");
    assert_eq!(r["skipped"], json!([]));
    let a = analyzed(&mut s);
    assert!(near(&a["integrated"], -16.0, 0.1), "{a}");
    let v = levels_of(&s, ids[0]);
    assert!(near(&json!(v[0]), row["gain"].as_f64().unwrap(), 1e-9) && v[0] == v[1], "{v:?}");
}

#[test]
fn peak_mode_lands_on_the_peak_target() {
    let (mut s, ids) = scene_n(Tone { amp: 10f32.powf(-10.0 / 20.0), delay: Duration::ZERO }, 4.0, 1);
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0], "mode": "peak", "wait": true})).unwrap();
    assert_eq!(r["mode"], json!("peak"));
    assert!(near(&r["layers"][0]["measured"], -10.0, 0.05), "{r}");
    let a = analyzed(&mut s);
    assert!(near(&a["truePeak"], -1.0, 0.05), "{a}");
    // Sample peak instead of true peak, another target.
    let (mut s, ids) = scene_n(Tone { amp: 10f32.powf(-10.0 / 20.0), delay: Duration::ZERO }, 4.0, 1);
    s.execute("audio.normalize", json!({"layers": [ids[0].0], "mode": "peak", "truePeak": false, "target": -3.0, "wait": true})).unwrap();
    let a = analyzed(&mut s);
    assert!(near(&a["samplePeak"], -3.0, 0.05), "{a}");
}

#[test]
fn a_spiky_clip_stops_at_the_ceiling_and_says_so() {
    let (mut s, ids) = scene_n(Spiky { amp: 0.005 }, 5.0, 1);
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0], "target": -16.0, "wait": true})).unwrap();
    let row = &r["layers"][0];
    assert_eq!(row["limited"], json!(true), "{r}");
    assert!(row["gain"].as_f64().unwrap() < -16.0 - row["measured"].as_f64().unwrap(), "held back: {r}");
    assert!(r["toast"].as_str().unwrap_or_default().contains("limited by the ceiling"), "{r}");
    let a = analyzed(&mut s);
    assert!(near(&a["truePeak"], -1.0, 0.1), "{a}");
    assert!(a["integrated"].as_f64().unwrap() < -16.5, "the loudness stayed under its target: {a}");
    // A higher ceiling lets it go further.
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0], "target": -16.0, "ceiling": -0.0, "wait": true})).unwrap();
    assert!(near(&r["layers"][0]["gain"], row["gain"].as_f64().unwrap() + 1.0, 0.1), "{r}");
}

#[test]
fn two_clips_in_one_call_are_one_undo_step() {
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::ZERO }, 4.0, 2);
    let steps = s.history.undo.len();
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0, ids[1].0], "wait": true})).unwrap();
    assert_eq!(r["layers"].as_array().map(Vec::len), Some(2), "{r}");
    assert_eq!(s.history.undo.len(), steps + 1);
    for id in &ids {
        assert!(near(&json!(levels_of(&s, *id)[0]), 14.0, 0.2), "{:?}", levels_of(&s, *id));
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert!(ids.iter().all(|id| levels_of(&s, *id) == [0.0, 0.0]));
    assert_eq!(s.history.undo.len(), steps);
}

#[test]
fn an_empty_clip_is_skipped_without_an_edit() {
    let (mut s, ids) = scene_n(Tone { amp: 0.0, delay: Duration::ZERO }, 3.0, 1);
    let steps = s.history.undo.len();
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0], "wait": true})).unwrap();
    assert_eq!(r["layers"], json!([]), "{r}");
    assert_eq!(r["skipped"][0]["layer"], json!(ids[0].0), "{r}");
    assert_eq!(s.history.undo.len(), steps);
    assert_eq!(levels_of(&s, ids[0]), [0.0, 0.0]);
    // Nothing with sound at all is an error.
    s.execute("layer.setSwitch", json!({"layers": [ids[0].0], "switch": "audio"})).unwrap();
    assert!(s.execute("audio.normalize", json!({"layers": [ids[0].0], "wait": true})).is_err());
}

#[test]
fn a_clip_edited_while_it_is_measured_makes_the_result_refuse() {
    // 30 one-second chunks of 20 ms: still running when the levels are edited.
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::from_millis(20) }, 30.0, 1);
    let steps = s.history.undo.len();
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0]})).unwrap();
    assert!(r["job"].is_string(), "{r}");
    s.execute("prop.set", json!({"layer": ids[0].0, "path": edit_sequence::LEVELS, "value": [-3.0, -3.0]})).unwrap();
    s.execute("jobs.wait", json!({})).unwrap();
    let last = s.job_log.last().unwrap();
    assert_eq!(last.status, "failed", "{last:?}");
    assert!(last.message.contains("changed while it was measured"), "{}", last.message);
    assert_eq!(levels_of(&s, ids[0]), [-3.0, -3.0], "the user's edit stays");
    assert_eq!(s.history.undo.len(), steps + 1, "only the user's edit");
}

#[test]
fn cancelling_a_normalize_leaves_the_project_untouched() {
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::from_millis(30) }, 60.0, 1);
    let steps = s.history.undo.len();
    let r = s.execute("audio.normalize", json!({"layers": [ids[0].0]})).unwrap();
    let id = r["job"].as_str().unwrap().to_string();
    assert_eq!(s.execute("jobs.cancel", json!({"job": id})).unwrap()["cancelled"], json!(true));
    s.execute("jobs.wait", json!({})).unwrap();
    assert_eq!(s.job_log.last().map(|j| j.status.as_str()), Some("cancelled"));
    assert_eq!(levels_of(&s, ids[0]), [0.0, 0.0]);
    assert_eq!(s.history.undo.len(), steps);
}

#[test]
fn bad_parameters_are_refused() {
    let (mut s, ids) = scene_n(Tone { amp: 0.1, delay: Duration::ZERO }, 2.0, 1);
    for p in [json!({"mode": "rms"}), json!({"target": 3.0}), json!({"target": -90.0}), json!({"ceiling": -31.0}), json!({"ceiling": 2.0})] {
        let mut p = p;
        p["layers"] = json!([ids[0].0]);
        p["wait"] = json!(true);
        assert!(s.execute("audio.normalize", p.clone()).is_err(), "{p}");
    }
    // No layer selected or given (the scene selects the layer it adds).
    s.state.selected_layers.clear();
    assert!(s.execute("audio.normalize", json!({"wait": true})).is_err());
}

/// A sequence: `*.mp4` is 10 s of picture and sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

#[test]
fn a_clip_with_a_baked_fade_keeps_its_fade_and_gains_on_the_rest() {
    let mut s = Session { importer: Some(Arc::new(Media)), footage: Arc::new(Tone { amp: minus_30(), delay: Duration::ZERO }), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("prop.addKey", json!({"layer": a.0, "path": edit_sequence::LEVELS, "time": 5.0, "value": [-3.0, -3.0]})).unwrap();
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    let keys = |s: &Session| -> Vec<(Tick, f64)> {
        let l = s.active_comp().unwrap().layer(a).unwrap();
        l.props
            .prop(edit_sequence::LEVELS)
            .map(|p| {
                p.keys
                    .iter()
                    .map(|k| match &k.value {
                        effectcraft_keyframe::Value::Vec2(v) => (k.time, v[0]),
                        other => panic!("{other:?}"),
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let at = |keys: &[(Tick, f64)], secs: f64| keys.iter().find(|(t, _)| *t == Tick::from_seconds_f64(secs)).map(|(_, v)| *v).unwrap_or(f64::NAN);
    let baked = |s: &Session| {
        s.active_comp().unwrap().layer(a).unwrap().clip.as_ref().map_or(0, |m| m.baked.iter().filter(|b| b.path == edit_sequence::LEVELS).count())
    };
    let before = keys(&s);
    // An audio fade is baked as a sampled gain curve (several keys), plus the hand key.
    assert!(before.len() >= 3 && at(&before, 5.0) == -3.0, "the fade's keys and the hand key: {before:?}");
    assert_eq!(baked(&s), before.len() - 1, "every key but the hand key is the fade's");
    let steps = s.history.undo.len();
    let r = s.execute("audio.normalize", json!({"layers": [a.0], "wait": true})).unwrap();
    let d = r["layers"][0]["gain"].as_f64().unwrap();
    assert!(d.abs() > 1.0, "{r}");
    assert_eq!(s.history.undo.len(), steps + 1);
    let after = keys(&s);
    assert_eq!(after.iter().map(|k| k.0).collect::<Vec<_>>(), before.iter().map(|k| k.0).collect::<Vec<_>>(), "{after:?}");
    assert!((at(&after, 5.0) - (at(&before, 5.0) + d)).abs() < 1e-6, "the hand key moved by the gain: {before:?} -> {after:?}");
    assert_eq!(at(&after, 0.0), at(&before, 0.0), "the fade starts where it did");
    // The fade is re-baked up to the new level: in dB every key past the silent start moves by
    // the gain (the curve scales the level).
    for (b, a) in before.iter().zip(&after).filter(|(b, _)| b.0 > Tick::ZERO) {
        assert!((a.1 - (b.1 + d)).abs() < 1e-6, "the fade's key at {:?} moved by the gain: {before:?} -> {after:?}", b.0);
    }
    assert_eq!(baked(&s), before.len() - 1, "the fade is still baked");
}

#[test]
fn a_sequence_clips_track_volume_is_not_part_of_the_measurement() {
    let mut s = Session { importer: Some(Arc::new(Media)), footage: Arc::new(Tone { amp: minus_30(), delay: Duration::ZERO }), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let plain = s.execute("audio.normalize", json!({"layers": [a.0], "wait": true})).unwrap()["layers"][0]["measured"].as_f64().unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("tracks.set", json!({"audio": true, "index": 0, "gain": -6.0})).unwrap();
    // The track volume is audible in the mix...
    let heard = s.execute("audio.analyzeLoudness", json!({"wait": true, "start": 0.0, "end": 10.0})).unwrap();
    assert!(near(&heard["integrated"], plain - 6.0, 0.3), "{heard} against {plain}");
    // ...but not part of what is normalized.
    let quieter = s.execute("audio.normalize", json!({"layers": [a.0], "wait": true})).unwrap()["layers"][0]["measured"].as_f64().unwrap();
    assert!((plain - quieter).abs() < 0.05, "{plain} against {quieter}");
}

#[test]
fn reset_is_a_frontend_command() {
    let (mut s, _) = scene(None, 2.0);
    s.drain_events();
    s.execute("audio.resetLoudness", json!({})).unwrap();
    let events = s.drain_events();
    assert!(events.iter().any(|e| matches!(e, effectcraft_engine::Event::Frontend { command, .. } if command == "audio.resetLoudness")), "{events:?}");
}

#[test]
fn the_audio_crates_cancel_text_is_the_render_queues() {
    // A cancelled measurement ends a job with this text; the job code recognises the queue's.
    assert_eq!(effectcraft_audio::measure::CANCELLED, effectcraft_engine::render_queue::CANCELLED);
}

// ----------------------------------------------------------------------------------------
// audio.normalize `together`
// ----------------------------------------------------------------------------------------

/// A sequence with three pieces of one take at different volumes (as Remove Silence leaves them
/// after a hand edit): the clip layers and the integrated loudness over their spans.
fn three_pieces() -> (Session, Vec<LayerId>) {
    let mut s = Session { importer: Some(Arc::new(Media)), footage: Arc::new(Tone { amp: minus_30(), delay: Duration::ZERO }), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 40})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/take.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let mut ids = vec![];
    for (k, db) in [(0.0, -6.0), (12.0, 3.0), (24.0, 0.0)] {
        let a = s.execute("clip.add", json!({"item": item, "lane": 0, "time": k})).unwrap()["layer"].as_u64().unwrap();
        s.execute("clip.gain", json!({"layers": [a], "db": db})).unwrap();
        ids.push(LayerId(a));
    }
    (s, ids)
}

#[test]
fn together_gives_every_piece_one_gain_and_the_whole_the_target() {
    let (mut s, ids) = three_pieces();
    let steps = s.history.undo.len();
    let layers: Vec<u64> = ids.iter().map(|i| i.0).collect();
    let r = s.execute("audio.normalize", json!({"layers": layers, "target": -23.0, "together": true, "wait": true})).unwrap();
    let rows = r["layers"].as_array().unwrap();
    assert!(rows.len() >= 3, "{r}");
    let gain = rows[0]["gain"].as_f64().unwrap();
    assert!(rows.iter().all(|row| row["gain"].as_f64() == Some(gain) && row["measured"] == rows[0]["measured"]), "one gain for all: {r}");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    // The three pieces, played as they sit, now measure the target.
    let a = s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "custom", "start": 0.0, "end": 34.0})).unwrap();
    assert!(near(&a["integrated"], -23.0, 0.3), "{a}");
}

#[test]
fn without_together_each_piece_keeps_its_own_gain() {
    let (mut s, ids) = three_pieces();
    let layers: Vec<u64> = ids.iter().map(|i| i.0).collect();
    let r = s.execute("audio.normalize", json!({"layers": layers, "target": -23.0, "wait": true})).unwrap();
    let gains: Vec<f64> =
        ids.iter().map(|id| r["layers"].as_array().unwrap().iter().find(|row| row["layer"] == json!(id.0)).unwrap()["gain"].as_f64().unwrap()).collect();
    assert!((gains[0] - gains[1]).abs() > 5.0 && (gains[1] - gains[2]).abs() > 1.0, "per-clip gains differ: {gains:?}");
}

/// Measured together, a clip without sound and one outside the composition are
/// skipped (they get no gain) as they are per clip; the rest share one gain, undone in one step.
#[test]
fn together_skips_silent_and_outside_clips_and_undoes_in_one_step() {
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::ZERO }, 4.0, 4);
    s.execute("layer.setSwitch", json!({"layers": [ids[2].0], "switch": "audio"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    if let Some(l) = Arc::make_mut(&mut s.project).comp_mut(cid).and_then(|c| c.layer_mut(ids[3])) {
        (l.start_time, l.in_point, l.out_point) = (Tick::from_seconds_f64(10.0), Tick::from_seconds_f64(10.0), Tick::from_seconds_f64(14.0));
    }
    let steps = s.history.undo.len();
    let all: Vec<u64> = ids.iter().map(|i| i.0).collect();
    let r = s.execute("audio.normalize", json!({"layers": all, "target": -23.0, "together": true, "wait": true})).unwrap();
    let mut rows: Vec<u64> = r["layers"].as_array().unwrap().iter().map(|row| row["layer"].as_u64().unwrap()).collect();
    rows.sort_unstable();
    let mut want = vec![ids[0].0, ids[1].0];
    want.sort_unstable();
    assert_eq!(rows, want, "{r}");
    assert_eq!(r["skipped"], json!([{"layer": ids[2].0, "reason": "no audio"}, {"layer": ids[3].0, "reason": "outside the composition"}]), "{r}");
    assert_eq!(r["toast"], json!("Normalized 2 clips together to -23.0 LUFS, 2 skipped"), "{r}");
    // (the two play at once: one tone 6 dB louder than either, -24 LUFS)
    assert!(near(&json!(levels_of(&s, ids[0])[0]), 1.0, 0.2) && levels_of(&s, ids[0]) == levels_of(&s, ids[1]), "{r}");
    assert_eq!(levels_of(&s, ids[3]), [0.0, 0.0], "the clip outside the comp keeps its level");
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(ids.iter().all(|id| levels_of(&s, *id) == [0.0, 0.0]), "one undo restores every clip");
}

// ----------------------------------------------------------------------------------------
// A ducked clip is measured before its ducking, and says so
// ----------------------------------------------------------------------------------------

#[test]
fn a_ducked_clip_says_it_was_measured_before_ducking() {
    // Music (ids[0]) with Auto Duck keyed to the dialogue (ids[1]): measured alone, the key is
    // silent, so the music is measured unducked (D96's default) and the result says so.
    let (mut s, ids) = scene_n(Tone { amp: minus_30(), delay: Duration::ZERO }, 4.0, 2);
    let (music, dialogue) = (ids[0], ids[1]);
    let cid = s.active_comp_id().unwrap();
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [music.0], "effect": "ec.audio.autoduck"})).unwrap();
    s.edit("Key", None, |p, _| {
        let l = p.comp_mut(cid).and_then(|c| c.layer_mut(music)).expect("music");
        let Some(effectcraft_project::Node::Group(g)) = l.props.sub_mut("effects").and_then(|e| e.children.last_mut()) else { panic!("Auto Duck") };
        g.prop_mut("sidechain").expect("sidechain").value = effectcraft_keyframe::Value::Layer(Some(dialogue.0));
        Ok(())
    })
    .unwrap();
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    assert_eq!(list["sidechainNotes"], json!([]), "the key works in the mix: {list}");
    let r = s.execute("audio.normalize", json!({"layers": [music.0, dialogue.0], "target": -16.0, "wait": true})).unwrap();
    let row = |id: LayerId| r["layers"].as_array().unwrap().iter().find(|row| row["layer"] == json!(id.0)).cloned().unwrap();
    assert_eq!(row(music)["note"], json!("measured before ducking: Auto Duck's key was silent"), "{r}");
    assert!(near(&row(music)["measured"], -30.0, 0.1), "measured unducked: {r}");
    assert!(row(dialogue).get("note").is_none(), "a clip without Auto Duck gets no note: {r}");
    let toast = r["toast"].as_str().unwrap_or_default();
    let name = s.active_comp().and_then(|c| c.layer(music)).map(|l| l.name.clone()).unwrap();
    assert_eq!(toast, format!("Normalized 2 clips to -16.0 LUFS; {name} measured before ducking: Auto Duck's key was silent"), "the clip is named");
    assert_eq!(s.job_log.last().map(|j| j.message.as_str()), Some(toast), "the task's status line says it too");
    // Measured together, the key sounds in the measurement: no note.
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("audio.normalize", json!({"layers": [music.0, dialogue.0], "together": true, "wait": true})).unwrap();
    assert!(r["layers"].as_array().unwrap().iter().all(|row| row.get("note").is_none()), "{r}");
    assert!(!r["toast"].as_str().unwrap_or_default().contains("ducking"), "{r}");
}
