//! Auto Captions — captions follow their clips through edits, keep the user's edits, and
//! switch modes without recognising again.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::captions::Field;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// Speech everywhere except [4, 5) s (for Remove Silence).
struct Audio;
impl FootageSource for Audio {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some(
            (0..frames)
                .flat_map(|i| {
                    let s = t.seconds() + i as f64 / rate as f64;
                    let v = if (4.0..5.0).contains(&s) { 0.000_45 } else { 0.14 } * (i as f32 * 0.3).sin();
                    [v, v]
                })
                .collect(),
        )
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(12.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// Two sentences, a pause at [4, 5), then a third.
const WORDS: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("about", 2.65, 2.9),
    ("rivers", 2.95, 3.4),
    ("and", 3.45, 3.6),
    ("valleys.", 3.65, 3.95),
    ("They", 5.1, 5.3),
    ("take", 5.35, 5.6),
    ("millions", 5.65, 6.1),
    ("of", 6.15, 6.25),
    ("years.", 6.3, 6.8),
];

fn words_json() -> Value {
    json!(WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect::<Vec<_>>())
}

struct Fx {
    s: Session,
    item: u64,
    clip: LayerId,
}

fn sequence(w: u32, h: u32) -> Fx {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": w, "height": h, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("captions.setTranscript", json!({"item": item, "words": words_json(), "covered": [[0, 12]]})).unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    Fx { s, item, clip }
}

fn captions(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

/// Caption texts, lines joined with spaces.
fn texts(s: &Session) -> Vec<String> {
    captions(s).iter().map(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

fn near(a: Tick, b: f64) -> bool {
    (a.seconds() - b).abs() < 0.04
}

#[test]
fn a_track_captions_the_clip_on_its_own_lane() {
    let mut f = sequence(1920, 1080);
    let r = f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    assert!(r["track"].as_u64().is_some());
    let tx = texts(&f.s);
    assert_eq!(tx, vec!["Welcome to the show.", "Today we talk about rivers and valleys.", "They take millions of years."], "{tx:?}");
    let c = captions(&f.s);
    assert!(near(c[0].in_point, 0.2));
    // On the caption lane: the top video track, flagged for this caption track.
    let comp = f.s.active_comp().unwrap();
    let edit = comp.edit.as_ref().unwrap();
    let lane = c[0].clip.as_ref().unwrap().video.unwrap();
    assert_eq!(edit.video_tracks[lane as usize].captions, Some(r["track"].as_u64().unwrap()));
    assert_eq!(lane as usize, edit.video_tracks.len() - 1);
    // Faded in and out (baked by the sequence sync into Opacity keys).
    assert!(c[0].clip.as_ref().unwrap().fade_in.is_some());
    assert!(!c[0].props.prop("transform/opacity").unwrap().keys.is_empty());
    // Hemmed to the bottom with a 10 % gap: the text's bottom is above 972 px.
    let pos = match c[0].props.prop("transform/position").unwrap().value {
        KV::Vec3(v) => v,
        _ => [0.0; 3],
    };
    assert_eq!(pos[0], 960.0);
    assert!(pos[1] > 850.0 && pos[1] < 972.0, "{pos:?}");
    // Point text, centred, white with a stroke.
    let doc = match &c[0].props.prop("text/sourceText").unwrap().value {
        KV::Text(d) => d.clone(),
        _ => panic!(),
    };
    assert_eq!(doc.justify, effectcraft_keyframe::text_doc::Justify::Center);
    assert!(doc.box_size.is_none() && doc.apply_stroke);
    assert!((doc.size - 48.6).abs() < 0.01);
}

#[test]
fn captions_follow_trims_moves_and_splits() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let ids: Vec<LayerId> = captions(&f.s).iter().map(|l| l.id).collect();
    // Move the clip 2 s later: every caption moves, same layers.
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 2.0})).unwrap();
    let c = captions(&f.s);
    assert_eq!(c.iter().map(|l| l.id).collect::<Vec<_>>(), ids);
    assert!(near(c[0].in_point, 2.2));
    // Split the clip at 6 s (comp): nothing changes for the captions.
    f.s.execute("clip.split", json!({"layers": [f.clip.0], "time": 6.0})).unwrap();
    let c2 = captions(&f.s);
    assert_eq!(c2.iter().map(|l| (l.id, l.in_point)).collect::<Vec<_>>(), c.iter().map(|l| (l.id, l.in_point)).collect::<Vec<_>>());
    // Trim the head past the first sentence: its caption goes, the others stay.
    f.s.execute("clip.trim", json!({"layers": [f.clip.0], "edge": "in", "delta": 1.6})).unwrap();
    let tx = texts(&f.s);
    assert_eq!(tx.first().map(String::as_str), Some("Today we talk about rivers and valleys."), "{tx:?}");
}

#[test]
fn a_deleted_caption_stays_gone_until_restored() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let first = captions(&f.s)[0].id;
    f.s.execute("layer.delete", json!({"layers": [first.0]})).or_else(|_| f.s.execute("edit.clear", json!({"layers": [first.0]}))).unwrap();
    assert_eq!(texts(&f.s).len(), 2);
    // Later edits don't bring it back.
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 1.0})).unwrap();
    assert_eq!(texts(&f.s).len(), 2);
    f.s.execute("captions.restoreHidden", json!({})).unwrap();
    assert_eq!(texts(&f.s).len(), 3);
}

#[test]
fn a_duplicated_caption_becomes_plain_text() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let first = captions(&f.s)[0].id;
    f.s.execute("edit.duplicate", json!({"layers": [first.0]})).unwrap();
    let comp = f.s.active_comp().unwrap();
    // The original keeps the caption; the copy is an ordinary text layer.
    assert_eq!(captions(&f.s).len(), 3);
    assert!(comp.layer(first).unwrap().caption.is_some());
    let plain = comp.layers.iter().filter(|l| l.caption.is_none() && matches!(l.source, effectcraft_project::LayerSource::Text)).count();
    assert_eq!(plain, 1);
}

#[test]
fn modes_resegment_without_recognising_again() {
    let mut f = sequence(1080, 1920);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let tx = texts(&f.s);
    assert!(tx.len() >= 5, "{tx:?}");
    assert!(tx.iter().all(|t| t.split_whitespace().count() <= 4), "{tx:?}");
    assert!(tx.iter().all(|t| t.to_uppercase() == *t), "{tx:?}");
    // Vertical: inside TikTok's safe zone, at about 65 % height.
    let c = captions(&f.s);
    let pos = match c[0].props.prop("transform/position").unwrap().value {
        KV::Vec3(v) => v,
        _ => [0.0; 3],
    };
    assert!((pos[1] - 1248.0).abs() < 1.0, "{pos:?}");
    assert!((pos[0] - 501.2).abs() < 0.5, "{pos:?}");
    // Short: the spoken word is highlighted (animators with held selector keys) on pages of two
    // words or more.
    let multi = c.iter().find(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().count() >= 2).unwrap();
    let an = multi.props.group("text/animators").unwrap();
    assert!(an.children.iter().any(|n| n.name() == "Caption Active Word"));
    // Single word: one layer per phrase, a Source Text key per word.
    f.s.execute("captions.resegment", json!({"mode": "single"})).unwrap();
    let c = captions(&f.s);
    let keys = c.iter().map(|l| l.props.prop("text/sourceText").unwrap().keys.len()).max().unwrap_or(0);
    assert!(keys >= 2, "{keys}");
    assert!(c.iter().all(|l| l.caption.is_some()));
    // Back to long: the original pages.
    f.s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    assert_eq!(texts(&f.s).len(), 3);
}

#[test]
fn a_style_change_on_one_caption_updates_all_or_only_that_one() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let first = captions(&f.s)[0].id;
    // As the Character panel would: the first caption's size → 60 px.
    let set_size = |s: &mut Session, id: LayerId, px: f64| {
        s.edit("Size", None, |p, _| {
            let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
            if let Some(pr) = l.props.prop_mut("text/sourceText")
                && let KV::Text(d) = &mut pr.value
            {
                d.size = px;
            }
            Ok(())
        })
        .unwrap();
    };
    set_size(&mut f.s, first, 60.0);
    let sizes: Vec<f64> = captions(&f.s)
        .iter()
        .map(|l| match &l.props.prop("text/sourceText").unwrap().value {
            KV::Text(d) => d.size,
            _ => 0.0,
        })
        .collect();
    assert!(sizes.iter().all(|s| (s - 60.0).abs() < 1e-6), "{sizes:?}");
    // Scope This: only that caption, marked as overridden.
    f.s.execute("captions.setScope", json!({"scope": "this"})).unwrap();
    let second = captions(&f.s)[1].id;
    set_size(&mut f.s, second, 80.0);
    let c = captions(&f.s);
    let size = |l: &Layer| match &l.props.prop("text/sourceText").unwrap().value {
        KV::Text(d) => d.size,
        _ => 0.0,
    };
    assert!((size(&c[1]) - 80.0).abs() < 1e-6);
    assert!((size(&c[0]) - 60.0).abs() < 1e-6 && (size(&c[2]) - 60.0).abs() < 1e-6);
    assert!(c[1].caption.as_ref().unwrap().overrides.contains(&Field::Size));
    // A track-wide change later keeps the override.
    f.s.execute("captions.setStyle", json!({"sizePx": 40})).unwrap();
    let c = captions(&f.s);
    assert!((size(&c[1]) - 80.0).abs() < 1e-6 && (size(&c[0]) - 40.0).abs() < 1e-6);
    f.s.execute("captions.resetStyle", json!({"layers": [second.0]})).unwrap();
    assert!((size(&captions(&f.s)[1]) - 40.0).abs() < 1e-6);
}

#[test]
fn a_caption_moved_by_hand_keeps_its_offset_when_the_clip_moves() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let first = captions(&f.s)[0].id;
    let base = captions(&f.s)[0].in_point;
    // The user drags the caption half a second later.
    f.s.edit("Drag", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, first)?;
        let d = t(0.5);
        l.start_time += d;
        l.in_point += d;
        l.out_point += d;
        Ok(())
    })
    .unwrap();
    let l = captions(&f.s).into_iter().find(|l| l.id == first).unwrap();
    assert_eq!(l.in_point, base + t(0.5));
    assert!(l.caption.as_ref().unwrap().overrides.contains(&Field::Timing));
    // The clip moves 2 s: the caption follows its words and keeps the half second.
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 2.0})).unwrap();
    let l = captions(&f.s).into_iter().find(|l| l.id == first).unwrap();
    assert_eq!(l.in_point, base + t(2.5));
    f.s.execute("captions.resyncTiming", json!({"layers": [first.0]})).unwrap();
    let l = captions(&f.s).into_iter().find(|l| l.id == first).unwrap();
    assert_eq!(l.in_point, base + t(2.0));
}

#[test]
fn text_edits_write_back_into_the_transcript() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let second = captions(&f.s)[1].id;
    let r = f.s.execute("captions.editText", json!({"layer": second.0, "text": "Today we talk about rivers and canyons."})).unwrap();
    assert_eq!(r["detached"], false);
    assert_eq!(texts(&f.s)[1], "Today we talk about rivers and canyons.");
    let tr = f.s.execute("captions.transcript", json!({"item": f.item})).unwrap();
    assert_eq!(tr["words"][10]["text"], "canyons.");
    // A word or two more is written back with spread-out times.
    f.s.execute("captions.editText", json!({"layer": second.0, "text": "Today we talk about the rivers and the canyons."})).unwrap();
    assert_eq!(texts(&f.s)[1], "Today we talk about the rivers and the canyons.");
    // Rewriting most of it is written back too (it used to detach the caption).
    let r = f.s.execute("captions.editText", json!({"layer": second.0, "text": "Nope."})).unwrap();
    assert_eq!(r["detached"], false);
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 0.5})).unwrap();
    assert_eq!(texts(&f.s)[1], "Nope.");
}

#[test]
fn split_and_merge_by_hand() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let second = captions(&f.s)[1].id;
    f.s.execute("captions.split", json!({"layer": second.0, "at": 3})).unwrap();
    let tx = texts(&f.s);
    assert_eq!(tx[1], "Today we talk");
    assert_eq!(tx[2], "about rivers and valleys.");
    let ids: Vec<u64> = captions(&f.s).iter().map(|l| l.id.0).collect();
    f.s.execute("captions.merge", json!({"layers": [ids[0], ids[1]]})).unwrap();
    assert_eq!(texts(&f.s)[0], "Welcome to the show. Today we talk");
}

#[test]
fn silence_cuts_keep_the_captions_in_sync() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let third = captions(&f.s)[2].in_point;
    let r = f.s.execute("edit.removeSilence", json!({"wait": true, "layers": [f.clip.0]})).unwrap();
    assert_eq!(r["cuts"], 1, "{r}");
    let removed = r["removed"].as_f64().unwrap();
    let c = captions(&f.s);
    assert_eq!(c.len(), 3);
    assert!(near(c[2].in_point, third.seconds() - removed), "{} {removed}", c[2].in_point.seconds());
}

#[test]
fn srt_export_and_import() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let dir = std::env::temp_dir().join(format!("ec-captions-{}", std::process::id()));
    let path = dir.join("out.srt");
    let r = f.s.execute("captions.export", json!({"path": path.to_string_lossy()})).unwrap();
    assert_eq!(r["captions"], 3);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with("1\n00:00:00,200 --> "), "{text}");
    assert!(text.contains("Today we talk about rivers and valleys."));
    // Imported into another comp: the same three cues.
    f.s.execute("comp.new", json!({"name": "Other", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let r = f.s.execute("captions.import", json!({"path": path.to_string_lossy()})).unwrap();
    assert_eq!(r["cues"], 3);
    assert_eq!(texts(&f.s), vec!["Welcome to the show.", "Today we talk about rivers and valleys.", "They take millions of years."]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn undo_takes_the_captions_away_and_redo_brings_them_back() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    assert_eq!(texts(&f.s).len(), 3);
    assert!(f.s.undo());
    assert!(texts(&f.s).is_empty());
    assert!(f.s.redo());
    assert_eq!(texts(&f.s).len(), 3);
}

#[test]
fn classic_comps_get_captions_on_top_with_opacity_fades() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let item = s.execute("file.import", json!({"paths": ["/m/captions-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("captions.setTranscript", json!({"item": item, "words": words_json()})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    s.execute("captions.addTrack", json!({})).unwrap();
    let comp = s.active_comp().unwrap();
    assert!(comp.layers[0].caption.is_some(), "captions sit at the top of the stack");
    let c = captions(&s);
    assert_eq!(c.len(), 3);
    assert!(c[0].clip.is_none());
    assert_eq!(c[0].props.prop("transform/opacity").unwrap().keys.len(), 4);
}

#[test]
fn an_unrelated_edit_leaves_the_captioned_comp_alone() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let before = f.s.project.items.get(&cid).cloned();
    f.s.execute("comp.new", json!({"name": "Other", "width": 64, "height": 64, "duration": 2, "frameRate": 30})).unwrap();
    let after = f.s.project.items.get(&cid).cloned();
    match (before.map(|i| i.kind), after.map(|i| i.kind)) {
        (Some(effectcraft_project::ItemKind::Comp(a)), Some(effectcraft_project::ItemKind::Comp(b))) => assert!(Arc::ptr_eq(&a, &b)),
        _ => panic!("comp missing"),
    }
    // Re-applying the same settings is no undo step.
    let n = f.s.history.undo.len();
    f.s.execute("comp.open", json!({"comp": cid.0})).unwrap();
    f.s.execute("captions.setAnimation", json!({"preset": "fade"})).unwrap();
    assert_eq!(f.s.history.undo.len(), n);
}

/// A recogniser that reports the WAV it was given: one "word" per second whose confidence is
/// that second's RMS level.
struct Meter;
impl effectcraft_captions::speech::Recognizer for Meter {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        req: &effectcraft_captions::speech::Request,
        _: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        let b = std::fs::read(&req.wav).map_err(|e| e.to_string())?;
        let pcm: Vec<f32> = b.get(44..).unwrap_or(&[]).chunks(2).map(|c| i16::from_le_bytes([c[0], c.get(1).copied().unwrap_or(0)]) as f32 / 32768.0).collect();
        let words = pcm
            .chunks(16_000)
            .enumerate()
            .map(|(i, c)| {
                let rms = (c.iter().map(|v| v * v).sum::<f32>() / c.len().max(1) as f32).sqrt();
                effectcraft_captions::speech::RWord { text: format!("w{i}"), start: i as f64 + 0.1, end: i as f64 + 0.5, conf: rms }
            })
            .collect();
        Ok(effectcraft_captions::speech::Recognised { words, language: "en".into(), engine: "meter".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// Runs `f` with [`Meter`] installed as the process's recogniser; tests that use
/// the slot take turns (one test's `install(None)` used to pull it from under another).
fn with_meter<T>(f: impl FnOnce() -> T) -> T {
    with_recogniser(Some(Arc::new(Meter)), f)
}

pub(crate) fn with_recogniser<T>(rec: Option<Arc<dyn effectcraft_captions::speech::Recognizer>>, f: impl FnOnce() -> T) -> T {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    effectcraft_captions::speech::install(rec);
    let r = f();
    effectcraft_captions::speech::install(None);
    r
}

#[test]
fn generate_hands_the_recogniser_the_clips_audio_at_full_level() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/meter.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let r = with_meter(|| s.execute("captions.generate", json!({"wait": true, "model": "meter"}))).unwrap();
    assert!(r["words"].as_u64().unwrap() >= 10, "{r}");
    let tr = s.execute("captions.transcript", json!({"item": item})).unwrap();
    let levels: Vec<f64> = tr["words"].as_array().unwrap().iter().map(|w| w["conf"].as_f64().unwrap()).collect();
    // The tone (0.1 RMS) everywhere but [4, 5) is brought to the −12 dBFS speech level. The quiet
    // second's "word" lies in silence and is dropped.
    assert!(levels.iter().all(|l| (*l - 0.25).abs() < 0.02), "{levels:?}");
    let starts: Vec<f64> = tr["words"].as_array().unwrap().iter().map(|w| w["start"].as_f64().unwrap()).collect();
    assert!(!starts.iter().any(|s| (4.0..5.0).contains(s)), "{starts:?}");
}

/// A [`Meter`] whose aligner couldn't run (as the ML worker's recogniser reports a failed
/// aligner download): the recogniser's own word times, `aligned: false` and a note.
struct Unaligned;
impl effectcraft_captions::speech::Recognizer for Unaligned {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        req: &effectcraft_captions::speech::Request,
        p: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        let r = Meter.recognise(req, p)?;
        Ok(effectcraft_captions::speech::Recognised { aligned: false, note: "alignment skipped: no network".into(), ..r })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// A skipped alignment is told (the task's toast) and its transcript isn't
/// written to the transcript cache under the aligned settings, so a later run aligns once the
/// aligner works; an aligned run is cached as before.
#[test]
fn a_skipped_alignment_is_told_and_not_cached() {
    let dir = std::env::temp_dir().join(format!("ec-captions-unaligned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let run = |rec: Arc<dyn effectcraft_captions::speech::Recognizer>| {
        let config: Arc<dyn effectcraft_engine::config::ConfigStore> = Arc::new(effectcraft_engine::config::DirConfig::new(&dir));
        let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), config: Some(config), ..Default::default() };
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        let item = s.execute("file.import", json!({"paths": ["/m/meter.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
        with_recogniser(Some(rec), || s.execute("captions.generate", json!({"wait": true, "model": "meter"}))).unwrap()
    };
    let cached = || std::fs::read_dir(dir.join("transcripts")).map(|d| d.count()).unwrap_or(0);
    let r = run(Arc::new(Unaligned));
    assert!(r["words"].as_u64().unwrap() >= 10, "{r}");
    assert!(r["toast"].as_str().is_some_and(|t| t.contains("without exact word timing") && t.contains("no network")), "{r}");
    assert_eq!(cached(), 0, "not cached");
    let r = run(Arc::new(Meter));
    // (an aligned run's toast only says what was made.)
    assert!(r["toast"].as_str().is_some_and(|t| !t.contains("without exact word timing")), "{r}");
    assert_eq!(cached(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- Remove Filler Words

/// Speech inside `SPOKEN`'s words and a held "uhh" at [1.45, 1.75) s; near silence elsewhere.
struct Hesitant;
const SPOKEN: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("the", 2.2, 2.3),
    ("the", 2.4, 2.5),
    ("river,", 2.55, 2.9),
    ("um,", 3.2, 3.5),
    ("runs", 3.8, 4.1),
    ("south.", 4.15, 4.6),
];
impl FootageSource for Hesitant {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some(
            (0..frames)
                .flat_map(|i| {
                    let s = t.seconds() + i as f64 / rate as f64;
                    let loud = (1.45..1.75).contains(&s) || SPOKEN.iter().any(|w| (w.1..w.2).contains(&s));
                    // A 150 Hz voice (held sounds must be voiced).
                    let v = if loud { 0.14 } else { 0.000_45 } * (s * 150.0 * std::f64::consts::TAU).sin() as f32;
                    [v, v]
                })
                .collect(),
        )
    }
}

fn hesitant() -> (Session, u64, LayerId) {
    let mut s = Session { footage: Arc::new(Hesitant), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-hesitant.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = SPOKEN.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    (s, item, clip)
}

#[test]
fn remove_fillers_finds_held_sounds_kept_fillers_and_stutters() {
    let (mut s, _, clip) = hesitant();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    s.execute("edit.analyzeSilence", json!({"wait": true})).unwrap();
    let r = s.execute("edit.fillerPreview", json!({})).unwrap();
    assert_eq!(r["analysed"], true);
    let hits = r["hits"].as_array().unwrap();
    let got: Vec<(&str, &str)> = hits.iter().map(|h| (h["kind"].as_str().unwrap(), h["text"].as_str().unwrap())).collect();
    assert_eq!(got, vec![("filler", "(um)"), ("stutter", "the the"), ("filler", "um,")], "{r}");
    assert_eq!(r["counts"]["filler"], 2);
    // The held sound and its pause go, a short natural gap stays.
    let (a, b) = (hits[0]["start"].as_f64().unwrap(), hits[0]["end"].as_f64().unwrap());
    assert!(a > 1.4 && a < 1.46 && b > 1.74 && b < 1.8, "{a} {b}");
    // Keep the stutter; cut the rest in one undo step.
    let keep = hits[1]["id"].as_str().unwrap().to_string();
    let undo_before = s.history.undo.len();
    let r = s.execute("edit.removeFillers", json!({"skip": [keep]})).unwrap();
    assert_eq!(r["cuts"], 2, "{r}");
    assert_eq!(s.history.undo.len(), undo_before + 1);
    let left: Vec<Value> = s.execute("edit.fillerPreview", json!({"scope": "all"})).unwrap()["hits"].as_array().unwrap().clone();
    let kinds: Vec<&str> = left.iter().map(|h| h["text"].as_str().unwrap()).collect();
    assert_eq!(kinds, vec!["the the"], "only the kept stutter is left: {left:?}");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.iter().filter(|l| l.clip.is_some()).count(), 1);
}

#[test]
fn remove_fillers_asks_for_a_transcript_and_transcribe_only_makes_no_captions() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/fillers-untranscribed.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let r = s.execute("edit.fillerPreview", json!({"scope": "all"})).unwrap();
    assert_eq!(r["untranscribed"], json!([clip]));
    let e = s.execute("edit.removeFillers", json!({"scope": "all"})).unwrap_err().to_string();
    assert!(e.contains("transcript"), "{e}");
    let r = with_meter(|| s.execute("captions.generate", json!({"wait": true, "model": "meter", "caption": false, "scope": "all"})));
    let r = r.unwrap();
    assert!(r["words"].as_u64().unwrap() > 0 && r.get("track").is_none(), "{r}");
    assert!(s.active_comp().unwrap().captions.as_ref().is_none_or(|c| c.tracks.is_empty()));
    assert!(s.execute("edit.fillerPreview", json!({"scope": "all"})).unwrap()["untranscribed"].as_array().unwrap().is_empty());
}

// ---------------------------------------------------------------- review regressions

#[test]
fn ripple_all_leaves_captions_on_their_words() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    // A title on V2 in the pause between the 2nd and 3rd captions.
    let title = f.s.execute("clip.addTitle", json!({"text": "B-roll", "time": 4.2, "duration": 0.5, "lane": 1})).unwrap()["layer"].as_u64().unwrap();
    f.s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    let before: Vec<(LayerId, Tick)> = captions(&f.s).iter().map(|l| (l.id, l.in_point)).collect();
    f.s.execute("clip.delete", json!({"layers": [title]})).unwrap();
    let after: Vec<(LayerId, Tick)> = captions(&f.s).iter().map(|l| (l.id, l.in_point)).collect();
    // The dialogue spans the cut, so nothing moves; the captions don't slide off their words.
    assert_eq!(after, before);
    assert!(captions(&f.s).iter().all(|l| !l.caption.as_ref().unwrap().overrides.contains(&Field::Timing)));
}

#[test]
fn a_cut_caption_pasted_back_returns() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let first = captions(&f.s)[0].id;
    f.s.execute("edit.cut", json!({"layers": [first.0]})).unwrap();
    assert_eq!(texts(&f.s).len(), 2);
    f.s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(texts(&f.s), vec!["Welcome to the show.", "Today we talk about rivers and valleys.", "They take millions of years."]);
    // And it stays (the tombstone went with the paste).
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 1.0})).unwrap();
    assert_eq!(texts(&f.s).len(), 3);
}

#[test]
fn export_applies_deleted_captions_only_to_the_tracks_own_segmentation() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let shorts = captions(&f.s).len();
    let first = captions(&f.s)[0].id;
    f.s.execute("layer.delete", json!({"layers": [first.0]})).or_else(|_| f.s.execute("edit.clear", json!({"layers": [first.0]}))).unwrap();
    let dir = std::env::temp_dir().join(format!("ec-export-test-{}", std::process::id()));
    let path = dir.join("long.srt");
    let path = path.to_string_lossy().to_string();
    // As full subtitles (Long): the deleted short caption doesn't remove a Long block.
    f.s.execute("captions.export", json!({"path": path})).unwrap();
    let cues = effectcraft_captions::export::parse(&std::fs::read_to_string(&path).unwrap());
    assert_eq!(cues.len(), 3, "{cues:?}");
    assert!(cues[0].text.starts_with("Welcome"), "{cues:?}");
    // As the track shows it: the deleted one stays out.
    f.s.execute("captions.export", json!({"path": path, "mode": "track"})).unwrap();
    let cues = effectcraft_captions::export::parse(&std::fs::read_to_string(&path).unwrap());
    assert_eq!(cues.len(), shorts - 1, "{cues:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merging_across_a_long_pause_sticks() {
    let mut f = sequence(1920, 1080);
    let words = json!([
        {"text": "One", "start": 0.2, "end": 0.4},
        {"text": "two.", "start": 0.45, "end": 0.7},
        {"text": "Three", "start": 1.7, "end": 1.9},
        {"text": "four.", "start": 1.95, "end": 2.2},
    ]);
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words, "covered": [[0, 12]]})).unwrap();
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let c = captions(&f.s);
    assert_eq!(c.len(), 2, "{:?}", texts(&f.s));
    let undo = f.s.history.undo.len();
    f.s.execute("captions.merge", json!({"layers": [c[0].id.0, c[1].id.0]})).unwrap();
    assert_eq!(texts(&f.s), vec!["ONE TWO. THREE FOUR."]);
    assert_eq!(f.s.history.undo.len(), undo + 1);
}

#[test]
fn a_dragged_slide_up_caption_moves_the_track() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    f.s.execute("captions.setAnimation", json!({"preset": "slideUp", "inFrames": 6})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let c = captions(&f.s);
    assert!(!c[0].props.prop("transform/position").unwrap().keys.is_empty(), "slide-up keys position");
    let rest = |l: &Layer| {
        let p = l.props.prop("transform/position").unwrap();
        match &p.keys.last().map(|k| k.value.clone()).unwrap_or(p.value.clone()) {
            KV::Vec3(v) => v[1],
            _ => f64::NAN,
        }
    };
    let (first, second_y) = (c[0].id, rest(&c[1]));
    // The viewer drags the caption up 300 px: every key and the value move.
    f.s.edit("Drag", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, first)?;
        if let Some(pr) = l.props.prop_mut("transform/position") {
            for k in pr.keys.iter_mut() {
                if let KV::Vec3(v) = &mut k.value {
                    v[1] -= 300.0;
                }
            }
            if let KV::Vec3(v) = &mut pr.value {
                v[1] -= 300.0;
            }
        }
        Ok(())
    })
    .unwrap();
    let c = captions(&f.s);
    assert!((rest(&c[1]) - (second_y - 300.0)).abs() < 10.0, "the other captions follow: {} vs {}", rest(&c[1]), second_y);
}

#[test]
fn importing_again_replaces_the_previous_import() {
    let mut f = sequence(1920, 1080);
    let dir = std::env::temp_dir().join(format!("ec-import-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("a.srt");
    let b = dir.join("b.srt");
    std::fs::write(&a, "1\n00:00:01,000 --> 00:00:02,000\nFirst file.\n\n").unwrap();
    std::fs::write(&b, "1\n00:00:01,000 --> 00:00:02,000\nSecond file.\n\n2\n00:00:03,000 --> 00:00:04,000\nMore.\n\n").unwrap();
    let t1 = f.s.execute("captions.import", json!({"path": a.to_string_lossy()})).unwrap()["track"].as_u64().unwrap();
    let t2 = f.s.execute("captions.import", json!({"path": b.to_string_lossy()})).unwrap()["track"].as_u64().unwrap();
    assert_eq!(t1, t2);
    let mut imported: Vec<String> =
        captions(&f.s).iter().filter(|l| l.caption.as_ref().unwrap().track == t2).map(effectcraft_captions::sync::layer_text).collect();
    imported.sort();
    assert_eq!(imported, vec!["More.", "Second file."]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn short_captions_get_a_drop_shadow_that_can_be_switched_off() {
    let mut f = sequence(1080, 1920);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let shadow = |s: &Session| captions(s).iter().filter(|l| l.layer_styles().and_then(|g| g.sub("dropShadow")).is_some()).count();
    let n = captions(&f.s).len();
    assert_eq!(shadow(&f.s), n);
    let ds = captions(&f.s)[0].layer_styles().unwrap().sub("dropShadow").unwrap().get("distance").unwrap().value.clone();
    assert!(matches!(ds, KV::Scalar(d) if d >= 2.0), "{ds:?}");
    // The user's own shadow settings survive later style changes.
    let cid = f.s.active_comp_id().unwrap();
    let first = captions(&f.s)[0].id;
    f.s.edit("Shadow", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, first)?;
        if let Some(pr) = l.props.sub_mut("layerStyles").and_then(|g| g.sub_mut("dropShadow")).and_then(|g| g.get_mut("distance")) {
            pr.value = KV::Scalar(40.0);
        }
        Ok(())
    })
    .unwrap();
    f.s.execute("captions.setStyle", json!({"sizePx": 70})).unwrap();
    let d =
        captions(&f.s).into_iter().find(|l| l.id == first).unwrap().layer_styles().unwrap().sub("dropShadow").unwrap().get("distance").unwrap().value.clone();
    assert_eq!(d, KV::Scalar(40.0));
    f.s.execute("captions.setStyle", json!({"shadow": false})).unwrap();
    assert_eq!(shadow(&f.s), 0);
    // An idle edit leaves them alone (no churn from the style).
    let before = f.s.project.next_id;
    f.s.execute("captions.setStyle", json!({"shadow": true})).unwrap();
    let after = f.s.project.next_id;
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 0.0})).ok();
    assert_eq!(f.s.project.next_id, after);
    assert!(after > before);
}

#[test]
fn remove_silence_can_cut_the_gaps_between_words() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    f.s.execute("layer.select", json!({"layers": [f.clip.0]})).unwrap();
    f.s.execute("edit.analyzeSilence", json!({"wait": true})).unwrap();
    // The audio is loud everywhere but [4, 5): by level only that goes; by the transcript the
    // pauses before "Today" (1.4–1.8), "They" (3.95–5.1) and after the last word go too.
    let level = f.s.execute("edit.silencePreview", json!({})).unwrap();
    let words = f.s.execute("edit.silencePreview", json!({"basedOn": "transcript"})).unwrap();
    assert!(words["cuts"].as_u64().unwrap() > level["cuts"].as_u64().unwrap(), "{level} {words}");
    let r: Vec<(f64, f64)> = words["ranges"].as_array().unwrap().iter().map(|r| (r[0].as_f64().unwrap(), r[1].as_f64().unwrap())).collect();
    assert!(r.iter().any(|(a, b)| *a > 3.95 && *b < 5.1), "{r:?}");
    f.s.execute("edit.removeSilence", json!({"wait": true, "basedOn": "transcript"})).unwrap();
    // Captions follow: the last caption now starts right after the second.
    assert_eq!(texts(&f.s), vec!["Welcome to the show.", "Today we talk about rivers and valleys.", "They take millions of years."]);
}

/// Recognition finishing after its caption track was cleared captions the clips on
/// a new track (it used to report the gone track and make no captions); a clip whose footage was
/// replaced meanwhile doesn't get the old file's words.
#[test]
fn generate_finishing_after_the_track_was_cleared_makes_a_new_one() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    assert!(!captions(&f.s).is_empty());
    with_meter(|| {
        f.s.execute("captions.generate", json!({"model": "meter", "mode": "long", "again": true})).unwrap();
        f.s.execute("captions.clear", json!({})).unwrap();
        assert!(captions(&f.s).is_empty());
        f.s.wait_jobs();
    });
    let info = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().map(Vec::len), Some(1), "{info}");
    assert!(!captions(&f.s).is_empty(), "the clip is captioned again");
    // Replaced while recognising: the new file keeps its own (empty) transcript.
    let item = f.item;
    with_meter(|| {
        f.s.execute("captions.generate", json!({"model": "meter", "again": true})).unwrap();
        f.s.edit("Replace Footage", None, |p, _| {
            if let Some(effectcraft_project::ItemKind::Footage(ft)) = p.item_mut(ItemId(item)).map(|i| &mut i.kind) {
                ft.path = "/m/other-take.mp4".into();
                ft.transcripts.clear();
            }
            Ok(())
        })
        .unwrap();
        f.s.wait_jobs();
    });
    let tr = f.s.execute("captions.transcript", json!({"item": item})).unwrap();
    assert!(tr["words"].as_array().is_none_or(|w| w.is_empty()), "{tr}");
}

/// Writing a transcript to the cache deletes the entries of the file's earlier
/// versions (another size or time), and keeps other files' and other settings' entries.
#[test]
fn the_transcript_cache_drops_entries_of_a_changed_file() {
    let dir = std::env::temp_dir().join(format!("ec-transcripts-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let old = ["00aa-100-5-t0-base-en-0000beef.json", "00aa-100-5-t1-tiny-auto-0000cafe.json"];
    let keep = ["00aa-200-9-t0-tiny-en-00000001.json", "00bb-100-5-t0-base-en-0000beef.json", "00aa-notes.txt"];
    for n in old.iter().chain(&keep) {
        std::fs::write(dir.join(n), "{}").unwrap();
    }
    effectcraft_engine::commands::captions::prune_cache(&dir, "00aa-200-9-t0-base-en-0000beef.json");
    for n in old {
        assert!(!dir.join(n).exists(), "{n} is stale");
    }
    for n in keep {
        assert!(dir.join(n).exists(), "{n} stays");
    }
    // A file that couldn't be read (stamp 0-0) names no version: the
    // entries of the version last read stay.
    effectcraft_engine::commands::captions::prune_cache(&dir, "00aa-0-0-t0-base-en-0000beef.json");
    assert!(dir.join(keep[0]).exists(), "an unreadable file doesn't drop the cache");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- P8a untested commands

fn y_of(l: &Layer) -> f64 {
    match l.props.prop("transform/position").unwrap().value {
        KV::Vec3(v) => v[1],
        _ => f64::NAN,
    }
}

/// `captions.setPlacement` moves the track's captions (top, centre, a fraction; safe zones;
/// margins), refuses unknown anchors and zones, and folds a slider drag into one step.
#[test]
fn placement_moves_the_captions_and_refuses_bad_values() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let bottom = y_of(&captions(&f.s)[0]);
    assert!(bottom > 850.0, "{bottom}");
    f.s.execute("captions.setPlacement", json!({"anchor": "top"})).unwrap();
    let top = y_of(&captions(&f.s)[0]);
    assert!(top < 230.0, "{top}");
    f.s.execute("captions.setPlacement", json!({"anchor": "centre"})).unwrap();
    assert!((y_of(&captions(&f.s)[0]) - 540.0).abs() < 60.0);
    f.s.execute("captions.setPlacement", json!({"anchor": 0.25})).unwrap();
    assert!((y_of(&captions(&f.s)[0]) - 270.0).abs() < 60.0);
    let info = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["placement"]["anchor"], json!({"custom": 0.25}), "{}", info["tracks"][0]["placement"]);
    // Margins are clamped to 45 %.
    f.s.execute("captions.setPlacement", json!({"anchor": "bottom", "marginY": 0.9, "safeZone": "reels"})).unwrap();
    let pl = &f.s.execute("captions.info", json!({})).unwrap()["tracks"][0]["placement"];
    assert_eq!(pl["marginY"].as_f64(), Some(0.45), "{pl}");
    // Hollistic: pixels given by mistake (above 1) are refused with the fraction they meant; 60
    // was clamped to 0.45 and put the captions near the middle of the frame.
    for k in ["marginX", "marginY", "maxWidth"] {
        // Through the parameter check, as agents call it (a doc string that hid `marginY` from
        // the accepted keys passed here when the check was skipped).
        f.s.execute_checked("captions.setPlacement", json!({k: 0.05})).unwrap();
        let e = f.s.execute_checked("captions.setPlacement", json!({k: 60})).unwrap_err().to_string();
        assert!(e.contains("fraction") && e.contains("0.056"), "{k}: {e}");
    }
    // A refused value changes nothing: the margin is the last one accepted.
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap()["tracks"][0]["placement"]["marginY"].as_f64(), Some(0.05));
    for bad in [json!({"anchor": "left"}), json!({"safeZone": "imax"})] {
        assert!(f.s.execute("captions.setPlacement", bad).is_err());
    }
    // A drag with a merge key is one undo step.
    let n = f.s.history.undo.len();
    for m in [0.1, 0.12, 0.14] {
        f.s.execute("captions.setPlacement", json!({"marginY": m, "merge": "drag-margin"})).unwrap();
    }
    assert_eq!(f.s.history.undo.len(), n + 1);
}

/// `captions.vocabulary` keeps the trimmed, non-empty words (one undo step), refuses a missing
/// list, and Auto Captions hands them to the recogniser.
#[test]
fn vocabulary_is_stored_and_handed_to_the_recogniser() {
    let mut f = sequence(1920, 1080);
    let n = f.s.history.undo.len();
    let r = f.s.execute("captions.vocabulary", json!({"words": [" Ankh-Morpork ", "", "Vetinari", 7]})).unwrap();
    assert_eq!(r["words"], 2);
    assert_eq!(f.s.history.undo.len(), n + 1);
    assert!(f.s.execute("captions.vocabulary", json!({})).is_err());
    f.s.execute("captions.addTrack", json!({})).unwrap();
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap()["vocabulary"], json!(["Ankh-Morpork", "Vetinari"]));
    // Clearing the vocabulary of a comp without tracks drops its captions data.
    let mut g = sequence(1080, 1920);
    g.s.execute("captions.vocabulary", json!({"words": ["x"]})).unwrap();
    g.s.execute("captions.vocabulary", json!({"words": []})).unwrap();
    assert_eq!(g.s.execute("captions.info", json!({})).unwrap()["vocabulary"], json!([]));
}

/// `captions.reattach` puts a caption rewritten by hand back on its transcript words.
#[test]
fn reattach_follows_the_transcript_again() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let second = captions(&f.s)[1].id;
    // An edit is written back now, so the caption is detached directly.
    let cid = f.s.active_comp_id().unwrap();
    f.s.edit("Detach", None, |p, _| Ok(effectcraft_captions::sync::detach(p, cid, second, "Nope."))).unwrap();
    assert_eq!(texts(&f.s)[1], "Nope.");
    let r = f.s.execute("captions.reattach", json!({"layers": [second.0]})).unwrap();
    assert_eq!(r["captions"], 1);
    assert_eq!(texts(&f.s)[1], "Today we talk about rivers and valleys.");
    let l = captions(&f.s).into_iter().find(|l| l.id == second).unwrap();
    assert!(!l.caption.as_ref().unwrap().overrides.contains(&Field::Text));
    // Nothing detached: nothing to do.
    assert_eq!(f.s.execute("captions.reattach", json!({"layers": [second.0]})).unwrap()["captions"], 0);
}

/// `captions.clear` removes the track and its captions (and the comp's captions data once
/// empty), frees the caption lane, and one undo brings everything back.
#[test]
fn clear_removes_the_track_and_undo_restores_it() {
    let mut f = sequence(1920, 1080);
    let id = f.s.execute("captions.addTrack", json!({})).unwrap()["track"].as_u64().unwrap();
    let n = captions(&f.s).len();
    assert!(n >= 2);
    assert!(f.s.is_enabled("captions.clear") && f.s.is_enabled("captions.exportDialog"));
    let r = f.s.execute("captions.clear", json!({})).unwrap();
    assert_eq!(r["cleared"], id);
    assert!(captions(&f.s).is_empty());
    let comp = f.s.active_comp().unwrap();
    assert!(comp.captions.is_none());
    assert!(comp.edit.as_ref().unwrap().video_tracks.iter().all(|t| t.captions.is_none()));
    assert!(!f.s.is_enabled("captions.clear") && !f.s.is_enabled("captions.exportDialog"));
    assert!(f.s.execute("captions.clear", json!({})).is_err());
    // An unrelated edit doesn't bring them back (the transcript stays on the footage).
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 0.5})).unwrap();
    assert!(captions(&f.s).is_empty());
    f.s.execute("edit.undo", json!({})).unwrap();
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(captions(&f.s).len(), n);
    // Only the named track goes; the vocabulary keeps the captions data.
    f.s.execute("captions.vocabulary", json!({"words": ["river"]})).unwrap();
    let short = f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap()["track"].as_u64().unwrap();
    f.s.execute("captions.clear", json!({"track": id})).unwrap();
    let info = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().unwrap().len(), 1);
    assert_eq!(info["tracks"][0]["id"], short);
    f.s.execute("captions.clear", json!({"track": short})).unwrap();
    assert!(f.s.active_comp().unwrap().captions.is_some(), "the vocabulary stays");
    assert!(f.s.execute("captions.clear", json!({"track": 99_999})).is_err());
}

/// `captions.models`: unavailable without a recogniser, else its models and the default.
#[test]
fn models_report_the_recogniser() {
    let mut s = Session::default();
    let r = with_meter(|| s.execute("captions.models", json!({}))).unwrap();
    assert_eq!(r["available"], true, "{r}");
    assert_eq!(r["default"], effectcraft_captions::speech::DEFAULT_MODEL);
    let r = with_recogniser(None, || s.execute("captions.models", json!({}))).unwrap();
    assert_eq!(r, json!({"available": false, "models": []}));
}

/// An hour of talk (`LongMedia`).
struct LongMedia;
impl effectcraft_engine::Importer for LongMedia {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: Tick::from_seconds_f64(3600.0), ..Media.probe(path)? })
    }
}

/// A sequence of 500 clips (one take cut into pieces) under 5000 caption words.
fn big_sequence() -> (Session, Vec<LayerId>) {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(LongMedia)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 3600})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-long.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = (0..5000)
        .map(|i| {
            let a = i as f64 * 0.6 + (i / 40) as f64 * 1.0;
            let w = if i % 10 == 9 { format!("word{i}.") } else { format!("word{i}") };
            json!({"text": w, "start": a, "end": a + 0.4})
        })
        .collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 3600]]})).unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("captions.addTrack", json!({})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let ids = s
        .edit("Split", None, |p, _| {
            let mut next = p.next_id;
            let comp = p.comp_mut(cid).unwrap();
            let i = comp.layers.iter().position(|l| l.id == clip).unwrap();
            let base = comp.layers.remove(i);
            let piece = Tick::from_seconds_f64(3600.0 / 500.0);
            let mut ids = vec![];
            for k in 0..500 {
                let mut l = base.clone();
                l.id = LayerId(next);
                next += 1;
                l.in_point = Tick(piece.0 * k);
                l.out_point = Tick(piece.0 * (k + 1));
                ids.push(l.id);
                comp.layers.push(l);
            }
            p.next_id = next;
            Ok(ids)
        })
        .unwrap();
    (s, ids)
}

#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --lib big_sequence_edit_cost -- --ignored --nocapture"]
fn big_sequence_edit_cost() {
    let t0 = std::time::Instant::now();
    let (mut s, ids) = big_sequence();
    println!("setup {:?}, captions {}", t0.elapsed(), captions(&s).len());
    let time = |s: &mut Session, what: &str, cmd: &str, p: Value| {
        let t = std::time::Instant::now();
        s.execute(cmd, p).unwrap();
        println!("{what}: {:?}", t.elapsed());
    };
    let cid = s.active_comp_id().unwrap();
    time(&mut s, "unrelated comp.new", "comp.new", json!({"name": "Other", "width": 64, "height": 64, "duration": 2, "frameRate": 30}));
    s.execute("comp.open", json!({"comp": cid.0})).unwrap();
    time(&mut s, "clip opacity", "prop.set", json!({"layer": ids[3].0, "path": "transform/opacity", "value": 50}));
    time(&mut s, "clip opacity again", "prop.set", json!({"layer": ids[3].0, "path": "transform/opacity", "value": 40}));
    let cap = captions(&s)[10].id;
    time(&mut s, "caption opacity", "prop.set", json!({"layer": cap.0, "path": "transform/opacity", "value": 50}));
    time(&mut s, "move last clip", "clip.move", json!({"layers": [ids[499].0], "delta": 1.0}));
    time(&mut s, "style", "captions.setStyle", json!({"size": 0.05}));
    // The syncs alone, for a clip's opacity change.
    let before = s.project.clone();
    let mut p = (*before).clone();
    p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == ids[5]).unwrap().name = "Renamed".into();
    let t = std::time::Instant::now();
    effectcraft_captions::sync::sync(&before, &mut p, Default::default());
    println!("captions sync: {:?}", t.elapsed());
    let t = std::time::Instant::now();
    effectcraft_project::edit_sequence::sync(&before, &mut p);
    println!("sequence sync: {:?}", t.elapsed());
    let comp = p.comp(cid).unwrap().clone();
    let t = std::time::Instant::now();
    for tr in &comp.captions.as_ref().unwrap().tracks {
        effectcraft_captions::sync::plan(&p, &comp, tr);
    }
    println!("plan: {:?}", t.elapsed());
    let t = std::time::Instant::now();
    let _ = p.same_content(&before);
    println!("same_content: {:?}", t.elapsed());
    let t = std::time::Instant::now();
    let _ = (*before).clone();
    println!("project clone: {:?}", t.elapsed());
}

/// A caption sync skips captions whose layer, block and track look are unchanged,
/// relying on rendering being a fixed point: rendering every caption again from scratch (no
/// `before` comp) writes nothing, for each mode, highlight, animation and comp kind.
#[test]
fn rendering_captions_again_changes_nothing() {
    let check = |s: &Session, what: &str| {
        let cid = s.active_comp_id().unwrap();
        let mut p = (*s.project).clone();
        let mut before = (*s.project).clone();
        before.items.remove(&cid);
        let changed = effectcraft_captions::sync::sync_comp(&before, &mut p, cid, effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false });
        assert!(!changed, "{what}: a second render changed the captions");
        assert!(p.same_content(&s.project), "{what}");
    };
    let setups: &[(&str, Value, Value, Value)] = &[
        ("long", json!({}), json!({}), json!({"preset": "fade"})),
        ("short colour slide", json!({"mode": "short"}), json!({"highlight": "colour", "futureAlpha": 0.5}), json!({"preset": "slideUp"})),
        ("short karaoke pop", json!({"mode": "short"}), json!({"highlight": "karaoke", "shadow": true}), json!({"preset": "pop"})),
        ("single supersize", json!({"mode": "single"}), json!({"highlight": "supersize", "shadow": false}), json!({"preset": "cut", "wordPop": true})),
    ];
    for (what, track, style, anim) in setups {
        let mut f = sequence(1920, 1080);
        f.s.execute("captions.addTrack", track.clone()).unwrap();
        f.s.execute("captions.setStyle", style.clone()).unwrap();
        f.s.execute("captions.setAnimation", anim.clone()).unwrap();
        assert!(!captions(&f.s).is_empty(), "{what}");
        check(&f.s, what);
        // A caption moved by hand and one restyled on its own keep their overrides.
        let c = captions(&f.s);
        f.s.execute("clip.move", json!({"layers": [c[0].id.0], "delta": 0.2}))
            .or_else(|_| f.s.execute("layer.move", json!({"layers": [c[0].id.0], "delta": 0.2})))
            .ok();
        f.s.execute("captions.setStyle", json!({"layers": [c[1].id.0], "fill": [1.0, 0.0, 0.0, 1.0]})).unwrap();
        check(&f.s, &format!("{what}, with overrides"));
    }
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("captions.setTranscript", json!({"item": item, "words": words_json()})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    s.execute("captions.addTrack", json!({})).unwrap();
    check(&s, "classic comp");
}

/// An edit to a clip that doesn't change what it plays (its opacity, an effect)
/// doesn't sync the comp's captions at all (it used to render every caption again: 160 ms per
/// slider step in an hour-long sequence). Seen here by a caption layer changed behind the
/// sync's back: only a real sync puts it back.
#[test]
fn a_clips_look_doesnt_sync_the_captions() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let first = captions(&f.s)[0].id;
    let tamper = |s: &mut Session| {
        let p = Arc::make_mut(&mut s.project);
        p.comp_mut(cid).unwrap().layer_mut(first).unwrap().name = "Tampered".into();
    };
    tamper(&mut f.s);
    f.s.execute("prop.set", json!({"layer": f.clip.0, "path": "transform/opacity", "value": 50})).unwrap();
    assert_eq!(f.s.active_comp().unwrap().layer(first).unwrap().name, "Tampered");
    // Moving the clip moves its words: the captions sync (and render the moved blocks again).
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 0.5})).unwrap();
    assert_ne!(f.s.active_comp().unwrap().layer(first).unwrap().name, "Tampered");
    assert!(near(captions(&f.s)[0].in_point, 0.7), "{:?}", captions(&f.s)[0].in_point);
}

/// With the skip, a caption whose block didn't change keeps its layer as it is,
/// while the blocks that moved follow; deleting one caption leaves the others alone.
#[test]
fn only_changed_blocks_are_rendered_again() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let before = captions(&f.s);
    assert_eq!(before.len(), 3);
    f.s.execute("edit.clear", json!({"layers": [before[0].id.0]})).unwrap();
    let after = captions(&f.s);
    assert_eq!(after.len(), 2);
    assert_eq!(after[0], before[1]);
    assert_eq!(after[1], before[2]);
    // Style for all: every caption renders again.
    f.s.execute("captions.setStyle", json!({"fill": [1.0, 1.0, 0.0, 1.0]})).unwrap();
    assert!(captions(&f.s).iter().zip(&after).all(|(a, b)| a != b));
}

/// The reply lists this build's additions the project uses (what an upstream
/// EffectCraft build can't open or would drop). Hollistic (M2): the toast only says "Saved": the
/// note about another release confused users and sat on top of dialogs.
#[test]
fn saving_names_what_upstream_effectcraft_cant_read() {
    let toasts = |s: &mut Session| -> Vec<String> {
        s.drain_events()
            .into_iter()
            .filter_map(|e| match e {
                effectcraft_engine::Event::Toast { message, .. } => Some(message),
                _ => None,
            })
            .collect()
    };
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let dir = std::env::temp_dir().join(format!("ec-p8a-fork-save-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("talk.ecproj").to_string_lossy().to_string();
    toasts(&mut f.s);
    let r = f.s.execute("file.save", json!({"path": path})).unwrap();
    assert_eq!(r["forkOnly"], json!(["Edit mode sequences", "Auto Captions", "transcripts"]), "{r}");
    let t = toasts(&mut f.s);
    assert_eq!(t, [format!("Saved {path}")], "no note about another release");
    let note = effectcraft_engine::fork_compat::save_note(&["x"; 0], &["Edit mode sequences"], true).unwrap_or_default();
    assert!(note.contains("opens this project without Edit mode sequences"), "the log line: {note}");
    // Saving again to the same file: just "Saved".
    f.s.execute("file.save", json!({})).unwrap();
    assert_eq!(toasts(&mut f.s), [format!("Saved {path}")]);
    // AI frame blending makes the file unreadable upstream: said on every save.
    f.s.execute("layer.frameBlending", json!({"layers": [f.clip.0], "mode": "ai"})).unwrap();
    let r = f.s.execute("file.save", json!({})).unwrap();
    assert_eq!(r["forkOnly"][0], "Smooth Motion ▸ AI");
    assert_eq!(toasts(&mut f.s), [format!("Saved {path}")]);
    // Effects of this build only.
    f.s.execute("effect.apply", json!({"layers": [f.clip.0], "effect": effectcraft_effects::autoreframe::ID})).unwrap();
    assert!(effectcraft_engine::fork_compat::features(&f.s.project).1.contains(&"the Auto Reframe effect"));
    // A plain project says nothing.
    let plain = dir.join("plain.ecproj").to_string_lossy().to_string();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 2, "frameRate": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence (upstream opens it as a plain comp)
    toasts(&mut s);
    let r = s.execute("file.save", json!({"path": plain})).unwrap();
    assert_eq!(r["forkOnly"], json!([]));
    assert_eq!(toasts(&mut s), [format!("Saved {plain}")]);
    let _ = std::fs::remove_dir_all(dir);
}

/// The captioned comps whose captions aren't what a sync from scratch (no
/// `before` comp, so nothing is skipped) makes of the current project.
fn stale_comps(s: &Session) -> Vec<ItemId> {
    let comps: Vec<ItemId> = s.project.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty())).map(|(id, _)| *id).collect();
    assert!(!comps.is_empty(), "no captioned comp");
    comps
        .into_iter()
        .filter(|cid| {
            let mut p = (*s.project).clone();
            let mut before = (*s.project).clone();
            before.items.remove(cid);
            let opts = effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false };
            effectcraft_captions::sync::sync_comp(&before, &mut p, *cid, opts) || !p.same_content(&s.project)
        })
        .collect()
}

fn assert_fresh(s: &Session, what: &str) {
    let stale = stale_comps(s);
    assert!(stale.is_empty(), "{what}: stale captions in {stale:?}");
}

/// The sync skips clips' looks and unchanged captions; every input the
/// captions read still brings them up to date.
#[test]
fn captions_follow_every_input_they_read() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    assert_fresh(&f.s, "start");
    let cid = f.s.active_comp_id().unwrap();
    // The check sees a caption changed behind the sync's back.
    let mut tampered = f.s.project.clone();
    Arc::make_mut(&mut tampered).comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.caption.is_some()).unwrap().name = "Tampered".into();
    let real = std::mem::replace(&mut f.s.project, tampered);
    assert_eq!(stale_comps(&f.s), [cid]);
    f.s.project = real;
    let steps: Vec<(&str, &str, Value)> = vec![
        ("trim in", "clip.trim", json!({"layers": [f.clip.0], "edge": "in", "delta": 0.5})),
        ("trim out", "clip.trim", json!({"layers": [f.clip.0], "edge": "out", "delta": -1.0})),
        ("rate stretch", "clip.stretch", json!({"layers": [f.clip.0], "edge": "out", "delta": 2.0})),
        ("move", "clip.move", json!({"layers": [f.clip.0], "delta": 0.4})),
        ("slip", "layer.slip", json!({"layers": [f.clip.0], "delta": 0.3})),
        ("clip opacity", "prop.set", json!({"layer": f.clip.0, "path": "transform/opacity", "value": 50})),
        ("time remap", "layer.enableTimeRemap", json!({"layers": [f.clip.0]})),
        ("placement", "captions.setPlacement", json!({"anchor": "top"})),
        ("style", "captions.setStyle", json!({"size": 0.06})),
        ("animation", "captions.setAnimation", json!({"preset": "pop"})),
        ("mode", "captions.resegment", json!({"mode": "short"})),
        ("comp size", "comp.settings", json!({"comp": cid.0, "width": 1080, "height": 1920})),
        ("comp rate", "comp.settings", json!({"comp": cid.0, "frameRate": 25})),
        (
            "transcript",
            "captions.setTranscript",
            json!({"item": f.item, "words": [{"text": "Brand", "start": 0.9, "end": 1.2}, {"text": "new.", "start": 1.3, "end": 1.6}], "covered": [[0, 12]]}),
        ),
        ("mute clip", "clip.enable", json!({"layers": [f.clip.0], "audio": true, "on": false})),
        ("unmute clip", "clip.enable", json!({"layers": [f.clip.0], "audio": true, "on": true})),
        ("audio track off", "tracks.set", json!({"audio": true, "index": 0, "off": true})),
        ("audio track on", "tracks.set", json!({"audio": true, "index": 0, "off": false})),
        ("other audio track off", "tracks.set", json!({"audio": true, "index": 1, "off": true})),
        ("onto the muted track", "clip.move", json!({"layers": [f.clip.0], "audioLanes": 1})),
        ("back", "clip.move", json!({"layers": [f.clip.0], "audioLanes": -1})),
        ("solo another track", "tracks.set", json!({"audio": true, "index": 1, "off": false, "solo": true})),
        ("unsolo", "tracks.set", json!({"audio": true, "index": 1, "solo": false})),
        ("split", "clip.split", json!({"layers": [f.clip.0], "time": 3.0})),
        ("time reverse", "layer.timeReverse", json!({"layers": [f.clip.0]})),
    ];
    for (what, cmd, p) in steps {
        f.s.execute(cmd, p).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_fresh(&f.s, what);
        // The track switches take the captions away and give them back.
        let silent = ["mute clip", "audio track off", "onto the muted track", "solo another track", "time reverse"].contains(&what);
        assert_eq!(texts(&f.s).is_empty(), silent, "{what}: {:?}", texts(&f.s));
    }
    // Undo and redo restore earlier, synced states; the next edit syncs from them.
    for what in ["undo", "undo", "redo"] {
        assert!(if what == "undo" { f.s.undo() } else { f.s.redo() });
        assert_fresh(&f.s, what);
    }
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 0.3})).unwrap();
    assert_fresh(&f.s, "move after undo");
    // Replacing the footage drops its transcript: the captions go.
    f.s.execute("file.replaceFootage", json!({"items": [f.item], "path": "/m/other.mp4"})).unwrap();
    assert_fresh(&f.s, "replace footage");
    assert!(texts(&f.s).is_empty(), "{:?}", texts(&f.s));
}

/// Two sequences showing one take both follow an edit to its transcript,
/// including a caption edit in one of them (written back into the shared transcript).
#[test]
fn two_sequences_sharing_footage_follow_its_transcript() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    f.s.execute("sequence.new", json!({"name": "Second", "width": 1280, "height": 720, "frameRate": 30, "duration": 20})).unwrap();
    f.s.execute("clip.add", json!({"item": f.item, "lane": 0, "time": 1})).unwrap();
    f.s.execute("captions.addTrack", json!({})).unwrap();
    assert_fresh(&f.s, "two sequences");
    let first = captions(&f.s)[0].id;
    f.s.execute("captions.editText", json!({"layer": first.0, "text": "Welcome to our show."})).unwrap();
    assert_fresh(&f.s, "caption edit in the second");
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words_json(), "covered": [[0, 12]]})).unwrap();
    assert_fresh(&f.s, "transcript set again");
    f.s.execute("clip.delete", json!({"layers": [captions(&f.s)[0].id.0]})).ok();
    assert_fresh(&f.s, "caption deleted");
}

/// Speech pieces' temp files carry the process id and a counter: two instances
/// (both projects' first item is item 1) or two jobs never write the same file.
#[test]
fn speech_piece_files_are_unique_per_process_and_job() {
    let dir = std::path::Path::new("C:/tmp");
    let (a, b) = (effectcraft_engine::commands::captions::piece_path(dir, 1, 0), effectcraft_engine::commands::captions::piece_path(dir, 1, 0));
    assert_ne!(a, b);
    let name = a.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with(&format!("piece-{}-", std::process::id())) && name.ends_with("-1-0.wav"), "{name}");
}

/// A Short track over `words` ((text, start, end) seconds).
fn short_track(words: &[(&str, f64, f64)]) -> Fx {
    let mut f = sequence(1920, 1080);
    let w = json!(words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect::<Vec<_>>());
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": w, "covered": [[0, 12]]})).unwrap();
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    f
}

const PROTECTING: &[(&str, f64, f64)] = &[
    ("We", 0.2, 0.3),
    ("do", 0.35, 0.45),
    ("it", 0.5, 0.6),
    ("and", 0.65, 0.75),
    ("go.", 0.8, 1.0),
    ("Then", 1.2, 1.35),
    ("we", 1.4, 1.5),
    ("walk", 1.55, 1.75),
    ("far", 1.8, 1.95),
    ("away", 2.0, 2.2),
    ("today.", 2.25, 2.6),
];

/// The caption layers holding word `w` (upper case) of their text.
fn holding(s: &Session, w: &str) -> Vec<Layer> {
    captions(s).into_iter().filter(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().any(|x| x == w)).collect()
}

/// Merge holds past Short's word limit when the line fits; one that can't
/// fit says so (`held: false`) and the run's other hand splits stay.
#[test]
fn merges_hold_past_the_word_limit() {
    let mut f = short_track(PROTECTING);
    let ids: Vec<u64> = captions(&f.s)
        .iter()
        .filter(|l| {
            effectcraft_captions::sync::layer_text(l).split_whitespace().any(|x| ["WE", "DO", "IT", "AND", "GO."].contains(&x))
                && !effectcraft_captions::sync::layer_text(l).contains("THEN")
        })
        .map(|l| l.id.0)
        .collect();
    assert!(ids.len() >= 2, "{:?}", texts(&f.s));
    let r = f.s.execute("captions.merge", json!({"layers": ids})).unwrap();
    assert_eq!(r["held"], true, "{r}");
    assert_eq!(texts(&f.s)[0], "WE DO IT AND GO.", "{:?}", texts(&f.s));
    // A hand split in the last caption, then a merge too wide for one line: not recorded (the
    // earlier merge and the split stay), with a status line.
    let last = captions(&f.s).last().unwrap().clone();
    assert!(effectcraft_captions::sync::layer_text(&last).split_whitespace().count() >= 2, "{:?}", texts(&f.s));
    f.s.execute("captions.split", json!({"layer": last.id.0, "at": 1})).unwrap();
    let before = texts(&f.s);
    let c = captions(&f.s);
    f.s.drain_events();
    let undo = f.s.history.undo.len();
    let r = f.s.execute("captions.merge", json!({"layers": [c[0].id.0, c[1].id.0]})).unwrap();
    assert_eq!(r["held"], false, "{r}: {:?}", texts(&f.s));
    assert!(f.s.drain_events().iter().any(|e| matches!(e, effectcraft_engine::Event::Toast { message, .. } if message.contains("don't fit"))));
    assert_eq!(texts(&f.s), before);
    assert_eq!(f.s.history.undo.len(), undo, "nothing recorded");
}

/// The user's case: "AND | PROTECTING." merged by hand when the merge
/// couldn't hold (here: too wide for Short's line; an old merge kept in the track), then
/// "PROTECTING." edited to "and protecting.": the new word took the merge's place and was paged
/// next to the "AND" before it ("AND AND"). The edited caption's words now stay its own.
#[test]
fn edit_text_keeps_added_words_on_the_edited_caption() {
    let words: &[(&str, f64, f64)] = &[
        ("We", 0.2, 0.3),
        ("are", 0.35, 0.5),
        ("and", 0.55, 0.65),
        ("incomprehensibilities.", 0.7, 1.7),
        ("Then", 1.9, 2.05),
        ("we", 2.1, 2.2),
        ("walk.", 2.25, 2.6),
    ];
    let mut f = short_track(words);
    let cid = f.s.active_comp_id().unwrap();
    let long = "INCOMPREHENSIBILITIES.";
    let meta = holding(&f.s, long)[0].caption.clone().unwrap();
    f.s.edit("old merge", None, |p, _| {
        let t = p.comp_mut(cid).unwrap().captions.as_mut().unwrap().track_mut(meta.track).unwrap();
        t.breaks.push(effectcraft_project::captions::Break { source: meta.key.source, before: Tick::from_seconds_f64(0.7), split: false });
        Ok(())
    })
    .unwrap();
    let tx = texts(&f.s);
    assert!(tx.iter().any(|t| t.ends_with("AND")) && tx.contains(&long.to_string()), "{tx:?}");
    let edited = holding(&f.s, long)[0].clone();
    let r = f.s.execute("captions.editText", json!({"layer": edited.id.0, "text": "and incomprehensibilities."})).unwrap();
    assert_eq!(r["detached"], false);
    let tx = texts(&f.s);
    assert!(!tx.iter().any(|t| t.contains("AND AND")), "{tx:?}");
    assert_eq!(tx.iter().filter(|t| t.split_whitespace().any(|w| w == "AND")).count(), 2, "{tx:?}");
    assert!(tx.contains(&long.to_string()), "{tx:?}");
}

/// A one-word caption highlights its word (Long / Short); Single Word mode
/// still doesn't.
#[test]
fn one_word_captions_highlight() {
    let mut f = short_track(PROTECTING);
    f.s.execute("captions.setStyle", json!({"highlight": "colour"})).unwrap();
    let go = holding(&f.s, "GO.")[0].clone();
    let n = effectcraft_captions::sync::layer_text(&go).split_whitespace().position(|x| x == "GO.").unwrap();
    if n > 0 {
        f.s.execute("captions.split", json!({"layer": go.id.0, "at": n})).unwrap();
    }
    let one = holding(&f.s, "GO.")[0].clone();
    assert_eq!(effectcraft_captions::sync::layer_text(&one), "GO.");
    let an = one.props.group("text/animators").unwrap();
    assert!(an.children.iter().any(|n| n.name() == "Caption Active Word"), "the one-word caption highlights");
    f.s.execute("captions.resegment", json!({"mode": "single"})).unwrap();
    assert!(captions(&f.s).iter().all(|l| l.props.group("text/animators").is_none_or(|a| !a.children.iter().any(|n| n.name() == "Caption Active Word"))));
}

/// A hand-edited Scale key survives a per-caption style change;
/// `popAmount` sets Pop's overshoot.
#[test]
fn hand_edited_scale_keys_survive_a_caption_style_change_and_pop_has_an_amount() {
    let mut f = short_track(PROTECTING);
    let cid = f.s.active_comp_id().unwrap();
    let scale_mid = |l: &Layer| match &l.props.prop("transform/scale").unwrap().keys.get(1).map(|k| k.value.clone()) {
        Some(KV::Vec3(v)) => v[0],
        _ => f64::NAN,
    };
    let c = captions(&f.s);
    assert_eq!(scale_mid(&c[0]), 103.0, "Pop: 90 → 103 → 100");
    // The user's own pop on the first caption: 90 → 110 → 100.
    let id = c[0].id;
    f.s.edit("Scale", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
        if let Some(k) = l.props.prop_mut("transform/scale").and_then(|p| p.keys.get_mut(1)) {
            k.value = KV::Vec3([110.0, 110.0, 100.0]);
        }
        Ok(())
    })
    .unwrap();
    let first = |s: &Session| captions(s).into_iter().find(|l| l.id == id).unwrap();
    assert_eq!(scale_mid(&first(&f.s)), 110.0, "the hand edit stays");
    f.s.execute("captions.setStyle", json!({"layers": [id.0], "fill": [1.0, 0.0, 0.0, 1.0]})).unwrap();
    assert_eq!(scale_mid(&first(&f.s)), 110.0, "a style change keeps the hand-edited key");
    // Pop amount: 10 % → 90 → 110 → 100 on the other captions.
    f.s.execute("captions.setAnimation", json!({"popAmount": 10})).unwrap();
    let other = captions(&f.s).into_iter().find(|l| l.id != id).unwrap();
    let keys: Vec<f64> = other
        .props
        .prop("transform/scale")
        .unwrap()
        .keys
        .iter()
        .map(|k| match &k.value {
            KV::Vec3(v) => v[0],
            _ => f64::NAN,
        })
        .collect();
    assert_eq!(keys, vec![90.0, 110.0, 100.0]);
    assert!(f.s.execute("captions.setAnimation", json!({"popAmount": 31})).is_err());
}

/// The "AND AND" case of item 6 edited on the caption layer itself (the
/// text tool / Character panel: the sync writes it back), not through `captions.editText`.
#[test]
fn a_word_added_on_the_caption_layer_stays_on_that_caption() {
    let words: &[(&str, f64, f64)] = &[
        ("We", 0.2, 0.3),
        ("are", 0.35, 0.5),
        ("and", 0.55, 0.65),
        ("incomprehensibilities.", 0.7, 1.7),
        ("Then", 1.9, 2.05),
        ("we", 2.1, 2.2),
        ("walk.", 2.25, 2.6),
    ];
    let mut f = short_track(words);
    let cid = f.s.active_comp_id().unwrap();
    let long = "INCOMPREHENSIBILITIES.";
    let meta = holding(&f.s, long)[0].caption.clone().unwrap();
    f.s.edit("old merge", None, |p, _| {
        let t = p.comp_mut(cid).unwrap().captions.as_mut().unwrap().track_mut(meta.track).unwrap();
        t.breaks.push(effectcraft_project::captions::Break { source: meta.key.source, before: Tick::from_seconds_f64(0.7), split: false });
        Ok(())
    })
    .unwrap();
    let edited = holding(&f.s, long)[0].clone();
    f.s.edit("Text", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, edited.id)?;
        if let Some(pr) = l.props.prop_mut("text/sourceText")
            && let KV::Text(d) = &mut pr.value
        {
            d.text = "AND INCOMPREHENSIBILITIES.".into();
        }
        Ok(())
    })
    .unwrap();
    let tx = texts(&f.s);
    assert!(!tx.iter().any(|t| t.contains("AND AND")), "{tx:?}");
    assert_eq!(tx.iter().filter(|t| t.split_whitespace().any(|w| w == "AND")).count(), 2, "{tx:?}");
}

// ---------------------------------------------------------------- captions engine bugs

/// A recogniser whose words name its model (`"<model>3"` at 3.1 s into a piece), `shift` seconds
/// late; it records the requests it gets and answers language detections from `langs` in turn.
struct Scripted {
    shift: f64,
    langs: std::sync::Mutex<Vec<&'static str>>,
    seen: std::sync::Mutex<Vec<effectcraft_captions::speech::Request>>,
    detected: std::sync::Mutex<usize>,
}

impl Scripted {
    fn new(shift: f64) -> Arc<Scripted> {
        Self::detecting(shift, &[])
    }
    fn detecting(shift: f64, langs: &[&'static str]) -> Arc<Scripted> {
        Arc::new(Scripted { shift, langs: std::sync::Mutex::new(langs.to_vec()), seen: Default::default(), detected: Default::default() })
    }
    fn seen(&self) -> Vec<effectcraft_captions::speech::Request> {
        self.seen.lock().unwrap().clone()
    }
}

impl effectcraft_captions::speech::Recognizer for Scripted {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        req: &effectcraft_captions::speech::Request,
        _: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        self.seen.lock().unwrap().push(req.clone());
        let secs = std::fs::metadata(&req.wav).map_err(|e| e.to_string())?.len().saturating_sub(44) as f64 / 32_000.0;
        let words = (0..secs as usize)
            .map(|i| i as f64 + 0.1 + self.shift)
            .filter(|s| s + 0.4 <= secs)
            .enumerate()
            .map(|(i, s)| effectcraft_captions::speech::RWord { text: format!("{}{i}", req.model), start: s, end: s + 0.4, conf: 0.9 })
            .collect();
        let language = req.language.clone().unwrap_or_else(|| "xx".into());
        // Named with its quality when one was asked for, as the worker names it.
        let engine = if req.quality.is_empty() { format!("mock {}", req.model) } else { format!("mock {} {}", req.model, req.quality) };
        Ok(effectcraft_captions::speech::Recognised { words, language, engine, ..Default::default() })
    }
    fn detect(&self, _: &effectcraft_captions::speech::Request, _: &dyn Fn(f64, &str) -> bool) -> Result<String, String> {
        *self.detected.lock().unwrap() += 1;
        let mut l = self.langs.lock().unwrap();
        Ok(if l.is_empty() { "en".into() } else { l.remove(0).into() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// A 12 s clip of [`Audio`] in a Long comp, not transcribed yet.
fn untranscribed() -> (Session, u64) {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/again.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    (s, item)
}

fn transcript_words(s: &mut Session, item: u64) -> Vec<(String, f64)> {
    let tr = s.execute("captions.transcript", json!({"item": item})).unwrap();
    tr["words"].as_array().unwrap().iter().map(|w| (w["text"].as_str().unwrap().to_string(), w["start"].as_f64().unwrap())).collect()
}

fn generate(s: &mut Session, rec: &Arc<Scripted>, params: Value) -> Value {
    let mut p = json!({"wait": true, "language": "en"});
    for (k, v) in params.as_object().unwrap() {
        p[k] = v.clone();
    }
    with_recogniser(Some(rec.clone() as Arc<dyn effectcraft_captions::speech::Recognizer>), || s.execute("captions.generate", p)).unwrap()
}

/// Another model or language recognises again (`again: auto`, the default); the same
/// settings don't; `again: false` keeps the words.
#[test]
fn another_model_or_language_recognises_again() {
    let (mut s, item) = untranscribed();
    let a = Scripted::new(0.0);
    generate(&mut s, &a, json!({"model": "a"}));
    assert!(transcript_words(&mut s, item).iter().all(|w| w.0.starts_with('a')));
    // The same model and language: nothing to recognise.
    generate(&mut s, &a, json!({"model": "a"}));
    assert_eq!(a.seen().len(), 1, "same settings, no second recognition");
    // Another model: the words are replaced.
    let b = Scripted::new(0.0);
    let r = generate(&mut s, &b, json!({"model": "b"}));
    assert_eq!(b.seen().len(), 1, "{r}");
    let words = transcript_words(&mut s, item);
    assert!(!words.is_empty() && words.iter().all(|w| w.0.starts_with('b')), "{words:?}");
    // `again: false` keeps them, whatever the model.
    let c = Scripted::new(0.0);
    generate(&mut s, &c, json!({"model": "c", "again": false}));
    assert!(c.seen().is_empty());
    assert!(transcript_words(&mut s, item).iter().all(|w| w.0.starts_with('b')));
    // No model asked for (an agent, Remove Filler Words): any model's words do.
    generate(&mut s, &c, json!({}));
    assert!(c.seen().is_empty());
    // Another language recognises again; Detect accepts any.
    let d = Scripted::new(0.0);
    generate(&mut s, &d, json!({"model": "b", "language": "auto"}));
    assert!(d.seen().is_empty(), "Detect takes the English words");
    generate(&mut s, &d, json!({"model": "b", "language": "de"}));
    assert_eq!(d.seen().len(), 1);
    assert_eq!(s.execute("captions.transcript", json!({"item": item})).unwrap()["language"], "de");
    // Another vocabulary too.
    s.execute("captions.vocabulary", json!({"words": ["Ankh-Morpork"]})).unwrap();
    generate(&mut s, &d, json!({"model": "b", "language": "de"}));
    assert_eq!(d.seen().len(), 2);
    assert!(s.execute("captions.generate", json!({"again": "sometimes"})).is_err());
}

/// The Captions panel's Recognise again and Transcribe N s more
/// send `{scope: all, track}`: the track takes only the clips it reads or no other caption track
/// reads, so a clip another track captions isn't added to its sources or recognised again.
#[test]
fn generate_for_a_track_leaves_another_tracks_clips_alone() {
    use effectcraft_project::captions::SourceKey;
    let (mut s, first) = untranscribed();
    let second = s.execute("file.import", json!({"paths": ["/m/other.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": second, "lane": 0, "time": 14})).unwrap();
    let a = Scripted::new(0.0);
    generate(&mut s, &a, json!({"model": "a"}));
    let b = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    let cid = s.active_comp_id().unwrap();
    let key = |item: u64| SourceKey::Footage { item: ItemId(item), track: 0 };
    s.edit("Sources", None, |p, _| {
        for t in p.comp_mut(cid).and_then(|c| c.captions.as_mut()).unwrap().tracks.iter_mut() {
            t.sources = vec![key(if t.id == b { second } else { first })];
        }
        Ok(())
    })
    .unwrap();
    let track_a = s.project.comp(cid).unwrap().captions.as_ref().unwrap().tracks.iter().find(|t| t.id != b).unwrap().id;
    let sources = |s: &Session, id: u64| s.project.comp(cid).unwrap().captions.as_ref().unwrap().track(id).unwrap().sources.clone();
    // Recognise again on track A (the Settings tab's parameters).
    let again = Scripted::new(0.0);
    generate(&mut s, &again, json!({"model": "b", "scope": "all", "track": track_a, "again": true}));
    assert_eq!(again.seen().len(), 1, "only A's clip is recognised again");
    assert!(transcript_words(&mut s, first).iter().all(|w| w.0.starts_with('b')));
    assert!(transcript_words(&mut s, second).iter().all(|w| w.0.starts_with('a')), "B's clip keeps its words");
    assert_eq!(sources(&s, track_a), vec![key(first)]);
    assert_eq!(sources(&s, b), vec![key(second)]);
    // A clip no track reads yet joins the track it's transcribed for (Transcribe N s more).
    let third = s.execute("file.import", json!({"paths": ["/m/third.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": third, "lane": 0, "time": 28})).unwrap();
    generate(&mut s, &again, json!({"model": "b", "scope": "all", "track": track_a, "again": false}));
    assert_eq!(sources(&s, track_a), vec![key(first), key(third)]);
    assert_eq!(sources(&s, b), vec![key(second)]);
}

/// A clip using part of a longer file, recognised again with another model: the
/// transcript is `mixed`, so a later check recognises the rest too.
#[test]
fn recognising_part_of_a_file_again_makes_it_mixed() {
    let (mut s, item) = untranscribed();
    // The whole file recognised with model a (as from another clip of it).
    let a = Scripted::new(0.0);
    generate(&mut s, &a, json!({"model": "a"}));
    // The clip trimmed to its first 4 s (with 2 s handles, the transcript's [0, 6)).
    let cid = s.active_comp_id().unwrap();
    let clip = s.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).unwrap().id;
    s.edit("trim", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
        l.out_point = l.in_point + t(4.0);
        Ok(())
    })
    .unwrap();
    let b = Scripted::new(0.0);
    generate(&mut s, &b, json!({"model": "b"}));
    assert_eq!(b.seen().len(), 1);
    let tr = s.execute("captions.transcript", json!({"item": item})).unwrap();
    assert_eq!(tr["engine"], "mixed", "{tr}");
    let words = transcript_words(&mut s, item);
    assert!(words.iter().any(|w| w.0.starts_with('a')) && words.iter().any(|w| w.0.starts_with('b')), "{words:?}");
    // The clip again with b: its words are b's already (each span keeps its own recipe).
    generate(&mut s, &b, json!({"model": "b"}));
    assert_eq!(b.seen().len(), 1, "nothing to recognise");
    // The whole clip again: the rest is a's, so all of it is recognised with b.
    s.edit("untrim", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
        l.out_point = l.in_point + t(12.0);
        Ok(())
    })
    .unwrap();
    generate(&mut s, &b, json!({"model": "b"}));
    assert_eq!(b.seen().len(), 2);
    assert_eq!(s.execute("captions.transcript", json!({"item": item})).unwrap()["engine"], "mock b");
}

/// A manual split follows its word when a new recognition moves it by 80 ms; one
/// whose word moved 400 ms is dropped and reported.
#[test]
fn hand_edits_follow_their_words_through_a_new_recognition() {
    let (mut s, item) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a"}));
    let cid = s.active_comp_id().unwrap();
    let src = effectcraft_project::captions::SourceKey::Footage { item: ItemId(item), track: 0 };
    let word = transcript_words(&mut s, item)[2].1;
    s.edit("split", None, |p, _| {
        let tr = &mut p.comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0];
        tr.breaks.push(effectcraft_project::captions::Break { source: src, before: t(word), split: true });
        Ok(())
    })
    .unwrap();
    let breaks = |s: &Session| s.project.comp(cid).unwrap().captions.as_ref().unwrap().tracks[0].breaks.clone();
    let r = generate(&mut s, &Scripted::new(0.08), json!({"model": "b"}));
    assert!(r.get("lost").is_none(), "{r}");
    let b = breaks(&s);
    assert_eq!(b.len(), 1);
    assert!((b[0].before.seconds() - (word + 0.08)).abs() < 1e-6, "{b:?}");
    assert!(transcript_words(&mut s, item).iter().any(|w| (w.1 - b[0].before.seconds()).abs() < 1e-6));
    // 400 ms further: too far to follow.
    let r = generate(&mut s, &Scripted::new(0.48), json!({"model": "c"}));
    assert_eq!(r["lost"], 1, "{r}");
    assert!(r["toast"].as_str().is_some_and(|m| m.contains("1 manual split or merge couldn't be kept")), "{r}");
    assert!(breaks(&s).is_empty());
}

/// Generating again with another length resegments the comp's track; `newTrack`
/// makes a second one.
#[test]
fn another_length_updates_the_track_instead_of_adding_one() {
    let (mut s, _) = untranscribed();
    let rec = Scripted::new(0.0);
    let long = generate(&mut s, &rec, json!({"model": "a", "mode": "long"}));
    let short = generate(&mut s, &rec, json!({"model": "a", "mode": "short"}));
    assert_eq!(long["track"], short["track"]);
    let info = s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().map(Vec::len), Some(1), "{info}");
    assert_eq!(info["tracks"][0]["mode"], "short");
    assert_eq!(rec.seen().len(), 1, "no second recognition");
    assert!(texts(&s).iter().all(|t| t.to_uppercase() == *t), "the Short look: {:?}", texts(&s));
    let again = generate(&mut s, &rec, json!({"model": "a", "mode": "long", "newTrack": true}));
    assert_ne!(again["track"], short["track"]);
    let info = s.execute("captions.info", json!({})).unwrap();
    let modes: Vec<&str> = info["tracks"].as_array().unwrap().iter().map(|t| t["mode"].as_str().unwrap()).collect();
    assert_eq!(modes, vec!["short", "long"]);
}

/// A long recording: 650 s of [`Audio`].
struct Lecture;
impl effectcraft_engine::Importer for Lecture {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: t(650.0), ..Media.probe(path)? })
    }
}

/// With Detect, the language is detected once from three windows of the first piece
/// (en, de, en: English) and every piece of a long file is recognised in it.
#[test]
fn a_long_file_gets_one_language() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Lecture)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 700})).unwrap();
    // The recogniser's own rate: nothing to resample (the test stays quick).
    s.edit("rate", None, |p, _| {
        p.settings.audio_sample_rate = 16_000;
        Ok(())
    })
    .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/lecture.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let rec = Scripted::detecting(0.0, &["en", "de", "en"]);
    generate(&mut s, &rec, json!({"model": "a", "language": "auto"}));
    let seen = rec.seen();
    assert!(seen.len() >= 2, "a long file is recognised in pieces: {}", seen.len());
    assert!(seen.iter().all(|r| r.language.as_deref() == Some("en")), "{:?}", seen.iter().map(|r| r.language.clone()).collect::<Vec<_>>());
    assert_eq!(*rec.detected.lock().unwrap(), 3, "three windows, once");
    assert_eq!(s.execute("captions.transcript", json!({"item": item})).unwrap()["language"], "en");
}

/// Progress is weighted by seconds of audio: after a 10 s clip of 10 + 90 s, a tenth.
#[test]
fn progress_counts_seconds_of_audio() {
    let f = effectcraft_engine::commands::captions::job_fraction;
    let secs = [10.0, 90.0];
    assert!((f(&secs, 0, 1.0) - 0.1).abs() < 1e-9);
    assert!((f(&secs, 1, 0.0) - 0.1).abs() < 1e-9);
    assert!((f(&secs, 1, 0.5) - 0.55).abs() < 1e-9);
    assert!((f(&secs, 1, 1.0) - 1.0).abs() < 1e-9);
    assert_eq!(f(&[], 0, 0.5), 0.0);
    // A background task says when it started.
    let (mut s, _) = untranscribed();
    let rec = Scripted::new(0.0);
    with_recogniser(Some(rec as Arc<dyn effectcraft_captions::speech::Recognizer>), || {
        s.execute("captions.generate", json!({"model": "a"})).unwrap();
        let j = s.jobs().into_iter().find(|j| j.kind == "captions").unwrap();
        assert!(j.started.is_some_and(|t| t >= 0.0));
        assert!(serde_json::to_value(&j).unwrap().get("started").is_some());
        s.wait_jobs();
    });
}

/// The finished task says what it made ("N captions on “Captions 1”"), with the note
/// of a skipped alignment after it; a transcription only is not an Auto Captions job.
#[test]
fn the_finished_task_names_the_count_and_the_track() {
    let (mut s, _) = untranscribed();
    let r = generate(&mut s, &Scripted::new(0.0), json!({"model": "a"}));
    let n = r["captions"].as_u64().unwrap();
    assert!(n >= 1, "{r}");
    let name = s.execute("captions.info", json!({})).unwrap()["tracks"][0]["name"].as_str().unwrap().to_string();
    let want = format!("{n} {} on “{name}”", if n == 1 { "caption" } else { "captions" });
    assert_eq!(r["toast"], want.as_str(), "{r}");
    // The task record's message is what the app shows as the toast.
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.kind.as_str(), rec.status.as_str(), rec.message.as_str()), ("captions", "done", want.as_str()));
    // Transcribe only: no captions made, no count in the message; its job isn't labelled Auto Captions.
    let (mut s2, _) = untranscribed();
    with_recogniser(Some(Scripted::new(0.0) as Arc<dyn effectcraft_captions::speech::Recognizer>), || {
        s2.execute("captions.generate", json!({"model": "a", "caption": false})).unwrap();
        let j = s2.jobs().into_iter().find(|j| j.kind == "captions").unwrap();
        assert!(j.label.starts_with("Transcribe"), "{}", j.label);
        s2.wait_jobs();
    });
    assert!(s2.job_log.last().unwrap().result.get("toast").is_none());
}

/// A caption clip stays on its lane. `clip.move` keeps the whole selection on its
/// lanes when a caption is in it (and says so); time moves still work.
#[test]
fn a_caption_clip_keeps_its_lane() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let cap = captions(&f.s)[0].id;
    let lane_of = |s: &Session, id: LayerId| s.active_comp().unwrap().layer(id).unwrap().clip.as_ref().unwrap().video;
    let (cap_lane, clip_lane) = (lane_of(&f.s, cap), lane_of(&f.s, f.clip));
    let r = f.s.execute("clip.move", json!({"layers": [cap.0], "lanes": 1})).unwrap();
    assert_eq!(r["lanes"], 0, "{r}");
    assert_eq!(r["note"], "captions stay on their lane", "{r}");
    assert_eq!(lane_of(&f.s, cap), cap_lane);
    // Down too.
    let r = f.s.execute("clip.move", json!({"layers": [cap.0], "lanes": -1})).unwrap();
    assert_eq!((r["lanes"].as_i64(), r["note"].as_str()), (Some(0), Some("captions stay on their lane")), "{r}");
    assert_eq!(lane_of(&f.s, cap), cap_lane);
    // A normal clip in the selection stays too (one lane change for the whole selection).
    let r = f.s.execute("clip.move", json!({"layers": [f.clip.0, cap.0], "lanes": 1})).unwrap();
    assert_eq!(r["lanes"], 0, "{r}");
    assert_eq!((lane_of(&f.s, f.clip), lane_of(&f.s, cap)), (clip_lane, cap_lane));
    // Time moves still work.
    let r = f.s.execute("clip.move", json!({"layers": [cap.0], "delta": 1.0})).unwrap();
    assert!((r["delta"].as_f64().unwrap() - 1.0).abs() < 0.04, "{r}");
    assert!(r.get("note").is_none(), "no lane asked, nothing to say: {r}");
}

/// Deleting the caption lane deletes its caption track and captions (the sync no
/// longer makes the lane again); without `clips: true` the error names the captions; one undo
/// brings the track, the captions and the lane back.
#[test]
fn deleting_the_caption_lane_deletes_its_caption_track() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let track = f.s.execute("captions.info", json!({})).unwrap()["tracks"][0]["name"].as_str().unwrap().to_string();
    let n_captions = captions(&f.s).len();
    assert!(n_captions >= 2);
    let lanes = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    let before = lanes(&f.s);
    let lane = captions(&f.s)[0].clip.as_ref().unwrap().video.unwrap();
    let e = f.s.execute("tracks.delete", json!({"index": lane})).unwrap_err().to_string();
    assert!(e.contains("holds the captions") && e.contains(&track) && e.contains("clips: true"), "{e}");
    assert_eq!(captions(&f.s).len(), n_captions, "nothing changed");
    f.s.execute("tracks.delete", json!({"index": lane, "clips": true})).unwrap();
    let gone = |s: &Session| {
        let c = s.active_comp().unwrap();
        c.captions.is_none() && c.layers.iter().all(|l| l.caption.is_none()) && c.edit.as_ref().unwrap().video_tracks.iter().all(|t| t.captions.is_none())
    };
    assert!(gone(&f.s));
    assert_eq!(lanes(&f.s), before - 1);
    // The next edit doesn't bring a lane back for the orphaned track.
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 1.0})).unwrap();
    assert!(gone(&f.s));
    assert_eq!(lanes(&f.s), before - 1);
    // Undo the move, then the delete: track, captions and lane are back.
    f.s.execute("edit.undo", json!({})).unwrap();
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(lanes(&f.s), before);
    assert_eq!(captions(&f.s).len(), n_captions);
    let info = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().map(Vec::len), Some(1), "{info}");
    let c = f.s.active_comp().unwrap();
    assert!(c.edit.as_ref().unwrap().video_tracks.iter().any(|t| t.captions.is_some()));
}

/// With Detect, each file gets its own language (found once for it): a comp with
/// an English clip and a German one recognises each in its own.
#[test]
fn detect_finds_each_files_language() {
    let (mut s, a) = untranscribed();
    let b = s.execute("file.import", json!({"paths": ["/m/other.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": b, "lane": 1, "time": 0})).unwrap();
    let rec = Scripted::detecting(0.0, &["en", "de"]);
    generate(&mut s, &rec, json!({"model": "a", "language": "auto", "scope": "all"}));
    assert_eq!(*rec.detected.lock().unwrap(), 2, "once per file");
    let mut langs: Vec<Option<String>> = rec.seen().iter().map(|r| r.language.clone()).collect();
    langs.sort();
    assert_eq!(langs, vec![Some("de".to_string()), Some("en".to_string())]);
    let lang = |s: &mut Session, item: u64| s.execute("captions.transcript", json!({"item": item})).unwrap()["language"].clone();
    assert_ne!(lang(&mut s, a), lang(&mut s, b));
}

/// Two hand edits that land on one new word keep one; the other is reported lost,
/// not dropped silently.
#[test]
fn hand_edits_landing_on_one_word_are_reported() {
    let (mut s, item) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a"}));
    let cid = s.active_comp_id().unwrap();
    let src = effectcraft_project::captions::SourceKey::Footage { item: ItemId(item), track: 0 };
    let word = transcript_words(&mut s, item)[2].1;
    s.edit("splits", None, |p, _| {
        let tr = &mut p.comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0];
        tr.breaks.push(effectcraft_project::captions::Break { source: src, before: t(word), split: true });
        tr.breaks.push(effectcraft_project::captions::Break { source: src, before: t(word + 0.1), split: false });
        Ok(())
    })
    .unwrap();
    // The new words start 50 ms later: both edits are nearest to the same word.
    let r = generate(&mut s, &Scripted::new(0.05), json!({"model": "b"}));
    assert_eq!(r["lost"], 1, "{r}");
    let b = s.project.comp(cid).unwrap().captions.as_ref().unwrap().tracks[0].breaks.clone();
    assert_eq!(b.len(), 1, "{b:?}");
    assert!(!b[0].split, "the later edit wins: {b:?}");
}

// -- the Captions benchmarks ---------------------------------------------------------
//
// `caption_host_prep_cost`: what the host does before the recogniser hears a word (decode,
// resample, normalise, write the piece) on 20 minutes of audio. `two_hour_single_word_sync`: a
// 2-hour Single-word track through the caption sync. Both `#[ignore]`d, no worker needed:
// `cargo test -p effectcraft-engine --profile gate --lib caption_host_prep_cost two_hour_single_word_sync -- --ignored --nocapture`
// (run them one at a time).

use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};

/// A footage whose audio is a generated WAV file (PCM16 stereo): reading it is the stand-in for
/// a decoder, and the time spent inside `audio_track` is counted.
struct WavSource {
    path: std::path::PathBuf,
    rate: u32,
    /// Nanoseconds inside `audio_track`, and how many calls.
    nanos: AtomicU64,
    calls: AtomicU64,
}

impl WavSource {
    /// Write `secs` of a speech-like tone (louder and quieter every few seconds, a pause every 30 s
    /// for the piece cutter) at `rate`, one second at a time.
    fn generate(path: &std::path::Path, rate: u32, secs: u32) -> WavSource {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let bytes = secs * rate * 4;
        f.write_all(b"RIFF").unwrap();
        f.write_all(&(36 + bytes).to_le_bytes()).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&[1, 0, 2, 0]).unwrap();
        f.write_all(&rate.to_le_bytes()).unwrap();
        f.write_all(&(rate * 4).to_le_bytes()).unwrap();
        f.write_all(&[4, 0, 16, 0]).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&bytes.to_le_bytes()).unwrap();
        for s in 0..secs {
            let level = if s % 30 == 29 { 0.0004 } else { 0.05 + 0.1 * ((s % 7) as f32 / 7.0) };
            for i in 0..rate {
                let v = ((level * (i as f32 * 0.07).sin()).clamp(-1.0, 1.0) * 32767.0) as i16;
                f.write_all(&v.to_le_bytes()).unwrap();
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
        WavSource { path: path.to_path_buf(), rate, nanos: AtomicU64::new(0), calls: AtomicU64::new(0) }
    }

    fn seconds(&self) -> f64 {
        self.nanos.load(Ordering::Relaxed) as f64 / 1e9
    }
}

impl FootageSource for WavSource {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let started = std::time::Instant::now();
        // The file is written at the project's rate: the bench builds both from one number.
        if rate != self.rate {
            return None;
        }
        let mut file = std::fs::File::open(&self.path).ok()?;
        file.seek(SeekFrom::Start(44 + (t.seconds() * f64::from(self.rate)).round() as u64 * 4)).ok()?;
        let mut raw = vec![0u8; frames * 4];
        let n = file.read(&mut raw).ok()?;
        raw.truncate(n);
        let out: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0).collect();
        self.nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Some(out)
    }
}

/// A footage of the given length.
struct Minutes(f64);
impl effectcraft_engine::Importer for Minutes {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: Tick::from_seconds_f64(self.0), ..Media.probe(path)? })
    }
}

/// Seconds of `f`.
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = std::time::Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

/// The host's share of Auto Captions on 20 minutes: `captions.generate {wait: true}` end to end
/// with a recogniser that answers at once (so the time is the host's), and the same stages run
/// one by one on the same audio, as `commands::captions::recognise` runs them (1 s reads, 16 kHz
/// mono, envelope, normalise, pieces of up to 10 minutes, a WAV per piece). The "decode" is a
/// WAV file read and converted, not a codec: the codec's share is in `auto_captions_twenty_minutes`.
#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --profile gate --lib caption_host_prep_cost -- --ignored --nocapture"]
fn caption_host_prep_cost() {
    const SECS: u32 = 20 * 60;
    let dir = std::env::temp_dir().join(format!("ec-host-prep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let probe = Session::default();
    let rate = probe.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let (src, gen_s) = timed(|| WavSource::generate(&dir.join("twenty.wav"), rate, SECS));
    println!("generated {SECS} s of {rate} Hz stereo audio in {gen_s:.2} s");
    let src = Arc::new(src);

    // The command, end to end.
    let mut s = Session { footage: src.clone(), importer: Some(Arc::new(Minutes(f64::from(SECS)))), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": SECS})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/twenty-minutes.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let rec = Scripted::new(0.0);
    let (r, total) = timed(|| generate(&mut s, &rec, json!({"model": "bench", "caption": false})));
    println!(
        "captions.generate (host only, answering recogniser): {total:.2} s for {SECS} s of audio ({:.0}x real time); {} words; {} pieces; decode inside it {:.2} s in {} reads",
        f64::from(SECS) / total,
        r["words"],
        rec.seen().len(),
        src.seconds(),
        src.calls.load(Ordering::Relaxed)
    );

    // The same stages, one by one.
    let footage = Footage { duration: Tick::from_seconds_f64(f64::from(SECS)), ..Footage::default() };
    src.nanos.store(0, Ordering::Relaxed);
    let (mut decode, mut resample) = (0.0, 0.0);
    let mut pcm: Vec<f32> = vec![];
    for sec in 0..SECS {
        let (buf, d) = timed(|| src.audio_track(ItemId(1), &footage, 0, Tick::from_seconds_f64(f64::from(sec)), rate as usize, rate).unwrap());
        let (x, r) = timed(|| effectcraft_captions::clean::to_16k(&buf, rate));
        decode += d;
        resample += r;
        pcm.extend(x);
    }
    // And as `read_span` reads now: 30 s blocks through one resampler (the
    // stages below go on with the 1 s pieces' samples, as the earlier baseline did).
    let (mut decode30, mut resample30) = (0.0, 0.0);
    let mut rs = effectcraft_resample::Resampler::new(rate, effectcraft_captions::clean::RATE);
    let mut at = 0;
    while at < SECS {
        let n = (SECS - at).min(30);
        let (buf, d) = timed(|| src.audio_track(ItemId(1), &footage, 0, Tick::from_seconds_f64(f64::from(at)), (n * rate) as usize, rate).unwrap());
        let (_, r30) = timed(|| rs.push(&effectcraft_captions::clean::downmix(&buf)));
        decode30 += d;
        resample30 += r30;
        at += n;
    }
    let (_, r30) = timed(|| rs.finish());
    resample30 += r30;
    println!(
        "reading: 1 s pieces, one resample each (the old reading, with the new filter) decode {decode:.3} s + resample {resample:.3} s; 30 s blocks, one resampler (0770) decode {decode30:.3} s + resample {resample30:.3} s"
    );
    let mut env = effectcraft_captions::silence::Envelope::default();
    let (_, envelope) = timed(|| env.fill(0.0, &pcm, effectcraft_captions::clean::RATE));
    let (_, normalise) = timed(|| effectcraft_captions::clean::normalise(&mut pcm));
    let len = pcm.len() as f64 / f64::from(effectcraft_captions::clean::RATE);
    let (cuts, pieces) = timed(|| effectcraft_captions::clean::pieces(&env, len, 600.0));
    let mut write = 0.0;
    let mut bytes = 0usize;
    for w in cuts.windows(2) {
        let (i0, i1) = ((w[0] * 16_000.0) as usize, ((w[1] * 16_000.0) as usize).min(pcm.len()));
        let Some(slice) = pcm.get(i0..i1) else { continue };
        let (wav, make) = timed(|| effectcraft_engine::commands::captions::wav_bytes(slice, effectcraft_captions::clean::RATE));
        let path = dir.join(format!("piece-{i0}.wav"));
        let (_, put) = timed(|| std::fs::write(&path, &wav).unwrap());
        write += make + put;
        bytes += wav.len();
    }
    let stages = [
        ("decode (WAV read)", decode),
        ("resample to 16 kHz mono", resample),
        ("envelope", envelope),
        ("normalise", normalise),
        ("pieces", pieces),
        ("WAV write", write),
    ];
    let sum: f64 = stages.iter().map(|s| s.1).sum();
    println!("stage by stage on {SECS} s of audio ({} pieces, {:.1} MB written):", cuts.len().saturating_sub(1), bytes as f64 / 1e6);
    for (name, s) in stages {
        println!("    {name:<24} {s:>8.3} s {:>5.1}%", 100.0 * s / sum.max(1e-9));
    }
    println!("    {:<24} {sum:>8.3} s", "sum");
    assert!(r["words"].as_u64().is_some_and(|w| w >= 1000), "{r}");
    assert!(cuts.len() >= 3, "20 minutes are cut into at least two pieces: {cuts:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 2-hour clip under ~18 000 words, captioned Single word: the first sync, a sync that changes
/// nothing, a clip move, a style change and `captions.resegment` Long, Single word, Long; the page
/// cache's size and hit counts after each (the cache once cleared itself at 20 000
/// entries). A pause of 1 s follows every 12 words and one of 2.5 s every 120, so Single word
/// splits its runs at the short pauses and Long only at the long ones.
#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --profile gate --lib two_hour_single_word_sync -- --ignored --nocapture"]
fn two_hour_single_word_sync() {
    use effectcraft_captions::sync::page_cache_stats;
    let (mut s, clip) = two_hour_session();
    let before = page_cache_stats();
    let report = |what: &str, secs: f64, since: effectcraft_captions::sync::PageCacheStats| {
        let now = page_cache_stats();
        println!(
            "{what}: {secs:.3} s; page cache {} entries (+{} hits, +{} misses), {:.1} MB, {} bytes per entry",
            now.entries,
            now.hits - since.hits,
            now.misses - since.misses,
            now.bytes as f64 / 1e6,
            now.bytes / now.entries.max(1)
        );
    };
    let (r, secs) = timed(|| s.execute("captions.addTrack", json!({"mode": "single"})).unwrap());
    report("first sync (captions.addTrack, Single word)", secs, before);
    let cid = s.active_comp_id().unwrap();
    println!("{} caption layers", captions(&s).len());
    assert!(!captions(&s).is_empty(), "{r}");

    // A sync that changes nothing: the plan finds every run in the cache.
    let since = page_cache_stats();
    let base = s.project.clone();
    let mut p = (*base).clone();
    p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == clip).unwrap().name = "Renamed".into();
    let (_, secs) = timed(|| effectcraft_captions::sync::sync(&base, &mut p, Default::default()));
    report("no-op sync", secs, since);
    let since = page_cache_stats();
    let comp = p.comp(cid).unwrap().clone();
    let (_, secs) = timed(|| {
        for tr in &comp.captions.as_ref().unwrap().tracks {
            effectcraft_captions::sync::plan(&p, &comp, tr);
        }
    });
    report("plan alone", secs, since);
    let after = page_cache_stats();
    assert_eq!(after.misses, since.misses, "every run of the plan comes from the cache");
    assert!(after.hits > since.hits, "the plan asked the cache");

    let since = page_cache_stats();
    let (_, secs) = timed(|| s.execute("clip.move", json!({"layers": [clip.0], "delta": 1.0})).unwrap());
    report("clip move (+1 s)", secs, since);
    let since = page_cache_stats();
    let (_, secs) = timed(|| s.execute("captions.setStyle", json!({"size": 0.05})).unwrap());
    report("style change", secs, since);
    for mode in ["long", "single", "long"] {
        let since = page_cache_stats();
        let (_, secs) = timed(|| s.execute("captions.resegment", json!({"mode": mode})).unwrap());
        report(&format!("resegment {mode}"), secs, since);
    }
    let end = page_cache_stats();
    println!("page cache at the end: {} of {} entries, {:.1} MB", end.entries, effectcraft_captions::sync::PAGE_CACHE_CAP, end.bytes as f64 / 1e6);
    assert!(end.entries <= effectcraft_captions::sync::PAGE_CACHE_CAP);
}

/// What an entry of the caption page cache costs, measured on the 2-hour clip of
/// [`two_hour_single_word_sync`]: its runs under Single word, then under Long, then under a few
/// style changes (each a new settings hash); bytes per entry ([`effectcraft_captions::sync::PageCache::bytes`])
/// and what `PAGE_CACHE_CAP` entries take.
#[test]
#[ignore = "measure: cargo test -p effectcraft-engine --profile gate --lib caption_page_cache_cost -- --ignored --nocapture"]
fn caption_page_cache_cost() {
    use effectcraft_captions::sync::{PAGE_CACHE_CAP, PageCacheStats, page_cache_stats};
    let (mut s, _) = two_hour_session();
    let per_entry = |a: PageCacheStats, b: PageCacheStats| (b.bytes.saturating_sub(a.bytes)) as f64 / (b.entries.saturating_sub(a.entries)).max(1) as f64;
    let start = page_cache_stats();
    s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    let single = page_cache_stats();
    s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    let long = page_cache_stats();
    for k in 0..4 {
        s.execute("captions.setStyle", json!({"size": 0.05 + 0.002 * k as f64})).unwrap();
    }
    let end = page_cache_stats();
    println!("Single word: {} entries, {:.0} bytes each", single.entries - start.entries, per_entry(start, single));
    println!("Long: {} entries, {:.0} bytes each", long.entries - single.entries, per_entry(single, long));
    println!("four style changes (Long): {} entries, {:.0} bytes each", end.entries - long.entries, per_entry(long, end));
    let all = end.bytes as f64 / end.entries.max(1) as f64;
    println!(
        "all: {} entries, {:.1} MB, {all:.0} bytes each; {PAGE_CACHE_CAP} entries ≈ {:.0} MB",
        end.entries,
        end.bytes as f64 / 1e6,
        all * PAGE_CACHE_CAP as f64 / 1e6
    );
    assert!(end.entries > single.entries && single.entries > start.entries);
}

/// The 2-hour clip of [`two_hour_single_word_sync`] (18 000 words, a 1 s pause every 12 and a
/// 2.5 s one every 120) on a sequence, not captioned yet; its clip.
fn two_hour_session() -> (Session, LayerId) {
    const SECS: f64 = 7200.0;
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Minutes(SECS))), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": SECS})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/two-hours.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let mut at = 0.5;
    let words: Vec<Value> = (0..18_000)
        .map(|i| {
            let a = at;
            let pause = if i % 120 == 119 {
                2.5
            } else if i % 12 == 11 {
                1.0
            } else {
                0.0
            };
            at += 0.3 + pause;
            let w = if i % 12 == 11 { format!("word{i}.") } else { format!("word{i}") };
            json!({"text": w, "start": a, "end": a + 0.25})
        })
        .collect();
    assert!(at < SECS, "the transcript fits the clip: {at}");
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, SECS]]})).unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    (s, clip)
}

// ---------------------------------------------------------------- popover and entry points

/// `highlight` sets the captioned track's look in the same edit; a second run
/// without it keeps it; a bad value is refused.
#[test]
fn generate_sets_the_highlight_and_a_second_run_keeps_it() {
    let (mut s, _item) = untranscribed();
    let a = Scripted::new(0.0);
    let highlight = |s: &mut Session| s.execute("captions.info", json!({})).unwrap()["tracks"][0]["style"]["highlight"].clone();
    let r = generate(&mut s, &a, json!({"model": "a", "highlight": "karaoke"}));
    assert!(r["track"].as_u64().is_some(), "{r}");
    assert_eq!(highlight(&mut s), "karaoke");
    // The same settings, no highlight asked for: the track keeps Karaoke.
    generate(&mut s, &a, json!({"model": "a"}));
    assert_eq!(highlight(&mut s), "karaoke");
    // Another highlight changes it.
    generate(&mut s, &a, json!({"model": "a", "highlight": "supersize"}));
    assert_eq!(highlight(&mut s), "supersize");
    // Every active-word kind is a highlight now; an unknown name isn't.
    generate(&mut s, &a, json!({"model": "a", "highlight": "glow"}));
    assert_eq!(highlight(&mut s), "glow");
    assert!(s.execute("captions.generate", json!({"highlight": "sparkle"})).is_err());
}

/// `theme` gives the captioned track a library theme (copied in, in the same edit,
/// before `highlight`); an unknown theme is refused before anything runs.
#[test]
fn generate_gives_the_track_the_chosen_theme() {
    let (mut s, _item) = untranscribed();
    let a = Scripted::new(0.0);
    let r = generate(&mut s, &a, json!({"model": "a", "theme": "neon", "highlight": "karaoke"}));
    assert!(r["track"].as_u64().is_some(), "{r}");
    let t = &s.execute("captions.info", json!({})).unwrap()["tracks"][0];
    assert_eq!(t["theme"], "neon");
    assert_eq!(t["themes"]["neon"]["libraryId"], "neon");
    assert_eq!(t["style"]["highlight"], "karaoke", "the highlight edits the chosen theme");
    let e = s.execute("captions.generate", json!({"theme": "no-such-theme", "wait": true})).unwrap_err().to_string();
    assert!(e.contains("no-such-theme"), "{e}");
}

/// The names and terms set with `captions.vocabulary` reach the recogniser as
/// hotwords, and `captions.info` lists them.
#[test]
fn names_and_terms_reach_the_recogniser_and_the_info() {
    let (mut s, _item) = untranscribed();
    s.execute("captions.vocabulary", json!({"words": ["Kaito", " Mirei ", ""]})).unwrap();
    let a = Scripted::new(0.0);
    generate(&mut s, &a, json!({"model": "a"}));
    assert_eq!(a.seen()[0].hotwords, ["Kaito", "Mirei"]);
    assert_eq!(s.execute("captions.info", json!({})).unwrap()["vocabulary"], json!(["Kaito", "Mirei"]));
}

/// `captions.openPopover` is a frontend command carrying its parameters.
#[test]
fn the_popover_command_goes_to_the_frontend() {
    let (mut s, _item) = untranscribed();
    s.drain_events();
    s.execute("captions.openPopover", json!({"scope": "all", "of": "track"})).unwrap();
    let ev = s.drain_events();
    assert!(
        ev.iter().any(|e| matches!(e, effectcraft_engine::Event::Frontend { command, params } if command == "captions.openPopover" && params["of"] == "track")),
        "{ev:?}"
    );
}

/// Auto Captions is bound to Alt+C by default.
#[test]
fn auto_captions_has_the_alt_c_shortcut() {
    let s = Session::default();
    assert_eq!(s.shortcuts().shortcut_of("captions.generate", &json!({})), Some("Alt+C"));
}

/// Auto Captions shows Alt+C in the menus (one row, in the AI menu).
#[test]
fn auto_captions_is_in_the_ai_menu() {
    let rows: Vec<_> = effectcraft_engine::menus::entries().into_iter().filter(|(_, e)| e.command == "captions.generate").collect();
    let paths: Vec<String> = rows.iter().map(|(p, _)| p.join(" ▸ ")).collect();
    assert_eq!(paths, ["AI"]);
    assert!(rows.iter().all(|(_, e)| e.label == "Auto Captions..."));
}

// -- host prep in 30 s blocks, the piece pipeline, pre-warm ------------------------

use effectcraft_engine::commands::captions::{Need, read_span, recognise_needs};

/// Stereo audio at any rate whose samples follow the absolute sample index (reads of any size
/// line up); `delay` per `audio_track` call stands in for a decoder.
struct Tone {
    delay: std::time::Duration,
}

impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        std::thread::sleep(self.delay);
        let i0 = (t.seconds() * f64::from(rate)).round() as usize;
        Some(
            (i0..i0 + frames)
                .flat_map(|i| {
                    let l = 0.3 * (i as f32 * 0.031).sin() + 0.05 * ((i * 7919) % 101) as f32 / 101.0;
                    let r = 0.2 * (i as f32 * 0.017).cos();
                    [l, r]
                })
                .collect(),
        )
    }
}

fn need_of(item: u64, secs: f64) -> Need {
    Need { item: ItemId(item), footage: Footage::default(), track: 0, spans: vec![(t(0.0), t(secs))] }
}

/// The piece WAVs in `dir`.
fn pieces_in(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir).map(|d| d.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("piece-")).count()).unwrap_or(0)
}

/// A recogniser that takes `delay` per piece and hears one word in each; it notes how many piece
/// WAVs were waiting in `dir` while it worked, and the models it was asked to pre-warm.
struct Sleepy {
    delay: std::time::Duration,
    dir: std::path::PathBuf,
    done: std::sync::Mutex<usize>,
    most_waiting: std::sync::Mutex<usize>,
    prewarmed: std::sync::Mutex<Vec<String>>,
}

impl Sleepy {
    fn new(delay_ms: u64, dir: &std::path::Path) -> Sleepy {
        Sleepy {
            delay: std::time::Duration::from_millis(delay_ms),
            dir: dir.to_path_buf(),
            done: Default::default(),
            most_waiting: Default::default(),
            prewarmed: Default::default(),
        }
    }
    fn done(&self) -> usize {
        *self.done.lock().unwrap()
    }
}

impl effectcraft_captions::speech::Recognizer for Sleepy {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        _: &effectcraft_captions::speech::Request,
        progress: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        if !progress(-1.0, "") {
            return Err(effectcraft_engine::render_queue::CANCELLED.to_string());
        }
        std::thread::sleep(self.delay);
        let waiting = pieces_in(&self.dir);
        {
            let mut most = self.most_waiting.lock().unwrap();
            *most = (*most).max(waiting);
        }
        *self.done.lock().unwrap() += 1;
        let words = vec![effectcraft_captions::speech::RWord { text: "w".into(), start: 0.1, end: 0.5, conf: 0.9 }];
        Ok(effectcraft_captions::speech::Recognised { words, language: "en".into(), engine: "sleepy".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn prewarm(&self, model: &str) {
        self.prewarmed.lock().unwrap().push(model.to_string());
    }
}

fn speech_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ec-0770-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A 40 s span read in 30 s blocks through one resampler is the one-shot resample of
/// the whole span (no seams), at 48 and 44.1 kHz; the reader stops when asked.
#[test]
fn host_prep_matches_one_shot_resample() {
    let src = Tone { delay: std::time::Duration::ZERO };
    for rate in [48_000u32, 44_100] {
        let n = need_of(1, 40.0);
        let got = read_span(&src, &n, t(0.0), t(40.0), rate, &|_| true).unwrap();
        let whole = src.audio_track(ItemId(1), &n.footage, 0, t(0.0), 40 * rate as usize, rate).unwrap();
        let want = effectcraft_resample::resample(&effectcraft_captions::clean::downmix(&whole), rate, effectcraft_captions::clean::RATE);
        assert_eq!(got.len(), want.len(), "{rate}");
        assert_eq!(got.len(), 40 * 16_000);
        let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-5, "{rate} Hz: {diff}");
    }
    assert!(read_span(&src, &need_of(1, 40.0), t(0.0), t(40.0), 48_000, &|s| s < 30.0).is_none(), "stopped after the first block");
}

/// One object that is both the audio source and the recogniser of
/// [`pieces_are_prepared_while_recognising`] and logs, in order, when each piece's read started
/// and when each piece's recognition ended. Recognising piece `k` does not finish until the read
/// of piece `k + 1` has started (or `WAIT` passes), so the order of the log shows the overlap
/// whatever the machine's load; a pipeline that reads after recognising never gets its next read
/// started and shows it as a timeout.
struct Overlap {
    log: std::sync::Mutex<Vec<Ev>>,
    seen: std::sync::Condvar,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ev {
    /// The read of piece `i` (item `i + 1`) started.
    ReadStarted(usize),
    /// The recognition of piece `i` ended.
    Recognised(usize),
    /// Recognising piece `i` gave up waiting for the read of piece `i + 1` to start.
    TimedOut(usize),
}

impl Overlap {
    const WAIT: std::time::Duration = std::time::Duration::from_secs(10);
    fn new() -> Overlap {
        Overlap { log: Default::default(), seen: Default::default() }
    }
    fn push(&self, e: Ev) {
        self.log.lock().unwrap().push(e);
        self.seen.notify_all();
    }
    fn events(&self) -> Vec<Ev> {
        self.log.lock().unwrap().clone()
    }
}

impl FootageSource for Overlap {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, item: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.push(Ev::ReadStarted(item.0 as usize - 1));
        let i0 = (t.seconds() * f64::from(rate)).round() as usize;
        Some((i0..i0 + frames).flat_map(|i| [0.3 * (i as f32 * 0.031).sin(), 0.2 * (i as f32 * 0.017).cos()]).collect())
    }
}

impl effectcraft_captions::speech::Recognizer for Overlap {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        _: &effectcraft_captions::speech::Request,
        progress: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        if !progress(-1.0, "") {
            return Err(effectcraft_engine::render_queue::CANCELLED.to_string());
        }
        // Pieces are recognised in order: this is the one after those already ended.
        let mut log = self.log.lock().unwrap();
        let k = log.iter().filter(|e| matches!(e, Ev::Recognised(_))).count();
        let next = k + 1;
        // The last piece has no next read to wait for.
        if next < 4 {
            let (mut log2, res) = self.seen.wait_timeout_while(log, Self::WAIT, |l| !l.contains(&Ev::ReadStarted(next))).unwrap();
            if res.timed_out() {
                log2.push(Ev::TimedOut(k));
            }
            log2.push(Ev::Recognised(k));
        } else {
            log.push(Ev::Recognised(k));
        }
        let words = vec![effectcraft_captions::speech::RWord { text: "w".into(), start: 0.1, end: 0.5, conf: 0.9 }];
        Ok(effectcraft_captions::speech::Recognised { words, language: "en".into(), engine: "overlap".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// The next piece is read and written while the recogniser works on this one: the read
/// of each next piece starts before the previous piece's recognition ends (an ordering
/// check on a log, not a wall-clock speed-up); the results keep their order and no piece WAV is
/// left.
#[test]
fn pieces_are_prepared_while_recognising() {
    let dir = speech_dir("pipeline");
    let ov = Overlap::new();
    let todo: Vec<Need> = (1..=4).map(|i| need_of(i, 2.0)).collect();
    let req = effectcraft_captions::speech::Request { model: "overlap".into(), language: Some("en".into()), ..Default::default() };
    let mut got: Vec<(usize, usize)> = vec![];
    recognise_needs(&ov, &todo, 48_000, &req, &dir, &ov, &|_: usize, _: f64, _: &str| true, &mut |k, tr, _| got.push((k, tr.words.len()))).unwrap();
    assert_eq!(got, vec![(0, 1), (1, 1), (2, 1), (3, 1)]);
    let log = ov.events();
    assert!(!log.iter().any(|e| matches!(e, Ev::TimedOut(_))), "a read did not start while the previous piece was recognised: {log:?}");
    let at = |e: Ev| log.iter().position(|x| *x == e).unwrap_or_else(|| panic!("{e:?} missing from {log:?}"));
    for k in 0..3 {
        assert!(at(Ev::ReadStarted(k + 1)) < at(Ev::Recognised(k)), "read {} started only after recognition {k} ended: {log:?}", k + 1);
    }
    assert_eq!(pieces_in(&dir), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cancel stops the producer and removes the pieces it had prepared ahead.
#[test]
fn cancel_removes_prepared_pieces() {
    let dir = speech_dir("cancel");
    let src = Tone { delay: std::time::Duration::from_millis(5) };
    let rec = Sleepy::new(50, &dir);
    let todo: Vec<Need> = (1..=4).map(|i| need_of(i, 2.0)).collect();
    let req = effectcraft_captions::speech::Request { model: "sleepy".into(), language: Some("en".into()), ..Default::default() };
    let mut got = 0;
    let r = recognise_needs(&src, &todo, 48_000, &req, &dir, &rec, &|_: usize, _: f64, _: &str| rec.done() < 1, &mut |_, _, _| got += 1);
    assert_eq!(r, Err(effectcraft_engine::render_queue::CANCELLED.to_string()));
    assert_eq!(rec.done(), 1);
    assert!(got <= 1);
    assert!(*rec.most_waiting.lock().unwrap() >= 2, "pieces were prepared ahead");
    assert_eq!(pieces_in(&dir), 0, "the prepared pieces are gone");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `captions.prewarm` hands the model to the recogniser (the default model when none
/// is named) and is a no-op without one.
#[test]
fn prewarm_asks_the_recogniser() {
    let mut s = Session::default();
    let rec = Arc::new(Sleepy::new(0, &std::env::temp_dir()));
    let r = with_recogniser(Some(rec.clone() as Arc<dyn effectcraft_captions::speech::Recognizer>), || {
        s.execute("captions.prewarm", json!({"model": "small"})).unwrap();
        s.execute("captions.prewarm", json!({}))
    })
    .unwrap();
    assert_eq!(r["prewarm"], true);
    assert_eq!(*rec.prewarmed.lock().unwrap(), vec!["small".to_string(), effectcraft_captions::speech::DEFAULT_MODEL.to_string()]);
    let r = with_recogniser(None, || s.execute("captions.prewarm", json!({}))).unwrap();
    assert_eq!(r["prewarm"], false);
}

// ---------------------------------------------------------------- progressive captions

/// A recogniser that answers piece `n` only once `n + 1` pieces were released (it watches the
/// job's cancel while it waits): one word (a sentence) every 10 s of the piece.
struct Gate {
    open: std::sync::Mutex<usize>,
    cv: std::sync::Condvar,
    calls: std::sync::atomic::AtomicUsize,
}

impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate { open: std::sync::Mutex::new(0), cv: std::sync::Condvar::new(), calls: Default::default() })
    }
    fn release(&self) {
        *self.open.lock().unwrap() += 1;
        self.cv.notify_all();
    }
}

impl effectcraft_captions::speech::Recognizer for Gate {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(
        &self,
        req: &effectcraft_captions::speech::Request,
        progress: &dyn Fn(f64, &str) -> bool,
    ) -> Result<effectcraft_captions::speech::Recognised, String> {
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut open = self.open.lock().unwrap();
        while *open <= n {
            open = self.cv.wait_timeout(open, std::time::Duration::from_millis(10)).unwrap().0;
            if !progress(0.0, "") {
                return Err(effectcraft_engine::render_queue::CANCELLED.to_string());
            }
        }
        drop(open);
        let secs = std::fs::metadata(&req.wav).map_err(|e| e.to_string())?.len().saturating_sub(44) as f64 / 32_000.0;
        let words = (0..(secs / 10.0) as usize)
            .map(|i| effectcraft_captions::speech::RWord { text: format!("w{i}."), start: i as f64 * 10.0 + 1.0, end: i as f64 * 10.0 + 1.5, conf: 0.9 })
            .collect();
        Ok(effectcraft_captions::speech::Recognised { words, language: "en".into(), engine: "gate".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// A 1300 s clip: three pieces of up to 10 min (cut near 570 s and 1140 s).
struct Interview;
impl effectcraft_engine::Importer for Interview {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: t(1300.0), ..Media.probe(path)? })
    }
}

/// A Long comp with the [`Interview`] clip, not transcribed, at the recogniser's rate.
fn interview() -> (Session, u64, LayerId) {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Interview)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 1400})).unwrap();
    s.edit("rate", None, |p, _| {
        p.settings.audio_sample_rate = 16_000;
        Ok(())
    })
    .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/interview.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    (s, item, clip)
}

/// Poll the session's jobs until `f` holds.
fn poll_until(s: &mut Session, what: &str, f: impl Fn(&Session) -> bool) {
    let t0 = std::time::Instant::now();
    loop {
        s.poll_jobs();
        if f(s) {
            return;
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(120), "timed out waiting for {what}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Start Auto Captions with `gate` installed (not waiting); returns the job id. Call it inside
/// `with_recogniser`, which takes the recogniser slot's turn.
fn start_gated(s: &mut Session, gate: &Arc<Gate>) -> String {
    effectcraft_captions::speech::install(Some(gate.clone() as Arc<dyn effectcraft_captions::speech::Recognizer>));
    let r = s.execute("captions.generate", json!({"model": "gate", "language": "en"})).unwrap();
    r["job"].as_str().unwrap().to_string()
}

fn caption_tracks(s: &Session) -> usize {
    s.active_comp().unwrap().captions.as_ref().map_or(0, |c| c.tracks.len())
}

/// Release one piece and wait until its captions are on the timeline.
fn next_piece(s: &mut Session, gate: &Gate) -> usize {
    let before = captions(s).len();
    gate.release();
    poll_until(s, "the captions of a piece", |s| captions(s).len() > before);
    captions(s).len()
}

/// Captions appear piece by piece while the job runs.
#[test]
fn captions_appear_per_piece() {
    let (mut s, _, _) = interview();
    let gate = Gate::new();
    with_recogniser(None, || {
        start_gated(&mut s, &gate);
        let n1 = next_piece(&mut s, &gate);
        assert!(n1 > 0);
        assert_eq!(s.tasks.len(), 1, "still running");
        let n2 = next_piece(&mut s, &gate);
        assert!(n2 > n1);
        gate.release();
        s.wait_jobs();
        assert!(captions(&s).len() > n2);
    });
    let rec = s.job_log.last().unwrap();
    assert_eq!(rec.status, "done", "{}", rec.message);
    assert_eq!(caption_tracks(&s), 1, "one track for the whole run");
}

/// An uninterrupted run is one undo step.
#[test]
fn one_undo_removes_the_whole_run() {
    let (mut s, item, _) = interview();
    let gate = Gate::new();
    with_recogniser(None, || {
        start_gated(&mut s, &gate);
        next_piece(&mut s, &gate);
        next_piece(&mut s, &gate);
        gate.release();
        s.wait_jobs();
    });
    assert!(!captions(&s).is_empty());
    assert!(s.undo());
    assert!(captions(&s).is_empty());
    assert_eq!(caption_tracks(&s), 0);
    assert!(transcript_words(&mut s, item).is_empty());
}

/// An edit between two pieces starts a new step: Undo removes the captions added
/// since that edit.
#[test]
fn an_edit_between_pieces_splits_the_undo() {
    let (mut s, _, clip) = interview();
    let gate = Gate::new();
    let n1 = with_recogniser(None, || {
        start_gated(&mut s, &gate);
        let n1 = next_piece(&mut s, &gate);
        s.execute("prop.set", json!({"layer": clip.0, "path": "transform/opacity", "value": 50})).unwrap();
        next_piece(&mut s, &gate);
        gate.release();
        s.wait_jobs();
        n1
    });
    assert!(captions(&s).len() > n1);
    assert!(s.undo());
    assert_eq!(captions(&s).len(), n1, "the captions added after the edit went");
    let opacity = |s: &Session| s.active_comp().unwrap().layers.iter().find(|l| l.id == clip).unwrap().props.prop("transform/opacity").unwrap().value.clone();
    assert_eq!(opacity(&s), KV::Scalar(50.0));
    assert!(s.undo());
    assert_eq!(captions(&s).len(), n1);
    assert!(s.undo());
    assert!(captions(&s).is_empty());
}

/// Undoing the run's first piece removes its track; the next piece stops the job
/// instead of making the track again.
#[test]
fn undo_during_a_run_doesnt_resurrect_the_track() {
    let (mut s, item, _) = interview();
    let gate = Gate::new();
    with_recogniser(None, || {
        start_gated(&mut s, &gate);
        next_piece(&mut s, &gate);
        assert_eq!(caption_tracks(&s), 1);
        assert!(s.undo());
        assert_eq!(caption_tracks(&s), 0);
        gate.release();
        poll_until(&mut s, "the job to stop", |s| s.tasks.is_empty());
    });
    assert_eq!(caption_tracks(&s), 0);
    assert!(captions(&s).is_empty());
    assert!(transcript_words(&mut s, item).is_empty());
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.status.as_str(), rec.message.as_str()), ("cancelled", "Auto Captions stopped: the caption track was removed"));
}

/// Footage replaced during a run gets none of the old file's words.
#[test]
fn replaced_footage_is_skipped() {
    let (mut s, item, _) = interview();
    let gate = Gate::new();
    with_recogniser(None, || {
        start_gated(&mut s, &gate);
        next_piece(&mut s, &gate);
        s.edit("Replace Footage", None, |p, _| {
            if let Some(effectcraft_project::ItemKind::Footage(ft)) = p.item_mut(ItemId(item)).map(|i| &mut i.kind) {
                ft.path = "/m/other-take.mp4".into();
                ft.transcripts.clear();
            }
            Ok(())
        })
        .unwrap();
        gate.release();
        gate.release();
        s.wait_jobs();
    });
    assert!(transcript_words(&mut s, item).is_empty());
    assert!(captions(&s).is_empty());
}

/// A cancel keeps the pieces already captioned and says how much was done.
#[test]
fn cancel_keeps_the_finished_pieces() {
    let (mut s, item, _) = interview();
    let gate = Gate::new();
    let n1 = with_recogniser(None, || {
        let job = start_gated(&mut s, &gate);
        let n1 = next_piece(&mut s, &gate);
        assert!(s.cancel_job(&job));
        s.wait_jobs();
        n1
    });
    assert_eq!(captions(&s).len(), n1, "the first piece's captions stay");
    let words = transcript_words(&mut s, item);
    assert!(!words.is_empty() && words.iter().all(|w| w.1 < 600.0), "only the first piece's words");
    let rec = s.job_log.last().unwrap();
    assert_eq!(rec.status, "cancelled");
    // The first piece ends at its cut, between 570 s and 600 s, of 1300 s.
    let done = rec.message.strip_prefix("Auto Captions cancelled: captioned ").and_then(|m| m.strip_suffix(" of 21:40"));
    assert!(done.is_some_and(|d| d.starts_with("9:") || d == "10:00"), "{}", rec.message);
    assert_eq!(effectcraft_engine::commands::captions::clock(4500.0), "1:15:00");
    // Still one step.
    assert!(s.undo());
    assert!(captions(&s).is_empty());
}

// ---------------------------------------------------------------- caption render cost

/// A one-hour clip of [`Audio`] in a `w`×`h` comp, transcribed (a word every 0.6 s, a sentence
/// every ten words, a 1 s pause every 40), captioned in `mode`.
fn hour_captions(w: u32, h: u32, mode: &str) -> Session {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(LongMedia)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": w, "height": h, "frameRate": 30, "duration": 3600})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-hour.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = (0..5800)
        .map(|i| {
            let a = i as f64 * 0.6 + (i / 40) as f64 * 1.0;
            let w = if i % 10 == 9 { format!("word{i}.") } else { format!("word{i}") };
            json!({"text": w, "start": a, "end": a + 0.4})
        })
        .collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 3600]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    s
}

/// Median milliseconds of `n` CPU renders of the comp at `t` and `scale` (no layer cache: what a
/// frame costs the first time it is drawn).
fn render_ms(p: &effectcraft_project::Project, cid: ItemId, t: Tick, scale: f64, n: usize) -> f64 {
    let mut v: Vec<f64> = (0..n.max(1))
        .map(|_| {
            let t0 = std::time::Instant::now();
            let _ = effectcraft_render::render_frame(p, cid, t, scale);
            t0.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The project with `cid`'s layers cut to those active at `t` (what the render would cost if
/// layers outside their time range cost nothing).
fn only_active(p: &effectcraft_project::Project, cid: ItemId, t: Tick) -> effectcraft_project::Project {
    let mut q = p.clone();
    if let Some(c) = q.comp_mut(cid) {
        c.layers.retain(|l| l.in_point <= t && t < l.out_point);
    }
    q
}

/// A frame of an hour of Single-word captions (thousands of caption layers, an
/// animator each) at the start, middle and end, at Full and Half, against the same frame with
/// only the layers active then. Fix only if the difference (the layers outside their time
/// range) is over 2 ms a frame (try `Renderer::layer_is_static` first, then one early-out line in
/// the scene build).
#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --profile gate --lib hour_single_word_render_cost -- --ignored --nocapture"]
fn hour_single_word_render_cost() {
    let t0 = std::time::Instant::now();
    let mut s = hour_captions(1920, 1080, "single");
    s.execute("captions.setAnimation", json!({"preset": "pop", "wordPop": true})).unwrap();
    let cid = s.active_comp_id().unwrap();
    println!("setup {:?}, {} caption layers", t0.elapsed(), captions(&s).len());
    println!("{:>8} {:>6} {:>10} {:>12} {:>10}", "time", "scale", "full ms", "active ms", "overhead");
    for secs in [10.0, 1800.0, 3590.0] {
        let t = t(secs);
        let active = only_active(&s.project, cid, t);
        for scale in [1.0, 0.5] {
            let full = render_ms(&s.project, cid, t, scale, 7);
            let alone = render_ms(&active, cid, t, scale, 7);
            println!("{secs:>8.0} {scale:>6} {full:>10.2} {alone:>12.2} {:>10.2}", full - alone);
        }
    }
}

/// Short captions at 4K with Drop Shadow and Outer Glow layer styles on every
/// caption layer and the word pop on: ms a frame, and per visible caption. Budget: 8 ms at 4K
/// Full. Measured after upstream's continuous rasterisation and `cover` (a styled text layer
/// costs its whole layer rectangle). If over: bound the style pass to the content's alpha bounds
/// plus the style's reach (`render/src/styles.rs`).
#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --profile gate --lib styled_captions_4k_cost -- --ignored --nocapture"]
fn styled_captions_4k_cost() {
    let mut s = hour_captions(3840, 2160, "short");
    s.execute("captions.setAnimation", json!({"preset": "pop", "wordPop": true})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let plain = s.project.clone();
    let ids: Vec<u64> = captions(&s).iter().map(|l| l.id.0).collect();
    s.execute("layer.style.dropShadow", json!({"layers": ids})).unwrap();
    s.execute("layer.style.outerGlow", json!({"layers": ids})).unwrap();
    let styled = captions(&s).iter().filter(|l| l.layer_styles().and_then(|g| g.sub("outerGlow")).is_some()).count();
    println!("{} caption layers, {styled} with layer styles", ids.len());
    println!("{:>8} {:>8} {:>10} {:>10} {:>12}", "time", "visible", "plain ms", "styled ms", "ms/caption");
    for secs in [30.0, 1800.0, 3500.0] {
        let t = t(secs);
        let visible = s.project.comp(cid).unwrap().layers.iter().filter(|l| l.caption.is_some() && l.in_point <= t && t < l.out_point).count();
        let a = render_ms(&plain, cid, t, 1.0, 5);
        let b = render_ms(&s.project, cid, t, 1.0, 5);
        println!("{secs:>8.0} {visible:>8} {a:>10.2} {b:>10.2} {:>12.2}", b / visible.max(1) as f64);
    }
}

/// Short captions at 4K under the Subtitle Box and Highlighter themes (a
/// caption box pass on every caption layer): ms a frame against the same captions in Classic.
/// Budget: 8 ms at 4K Full. Review 2026-10-18 (times moved into spoken words: 1800 s fell in a gap and drew nothing): the box adds about 25 ms a frame at 1080p and 100-180 ms at 4K, mostly a full-size pass (the styled buffer is layer-sized); a styled frame is cached, so it is paid when the caption changes. If it matters: crop the pass to the boxes (`styles::Styled::flatten` assumes equal-size passes) or cache the glyph boxes in `render/src/caption_box.rs`.
#[test]
#[ignore = "timing: cargo test -p effectcraft-engine --profile gate --lib box_captions_4k_cost -- --ignored --nocapture"]
fn box_captions_4k_cost() {
    let mut s = hour_captions(3840, 2160, "short");
    s.execute("captions.applyTheme", json!({"theme": "classic", "target": "track"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let plain = s.project.clone();
    println!("{:>14} {:>8} {:>8} {:>10} {:>10} {:>12}", "theme", "time", "visible", "classic ms", "boxed ms", "ms/caption");
    for theme in ["subtitle-box", "highlighter"] {
        s.execute("captions.applyTheme", json!({"theme": theme, "target": "track"})).unwrap();
        let boxed = captions(&s).iter().filter(|l| effectcraft_project::caption_box::get(l).is_some()).count();
        assert!(boxed > 0, "{theme}: no caption box");
        for secs in [31.2, 1875.2, 3500.2] {
            let t = t(secs);
            let visible = s.project.comp(cid).unwrap().layers.iter().filter(|l| l.caption.is_some() && l.in_point <= t && t < l.out_point).count();
            let a = render_ms(&plain, cid, t, 1.0, 5);
            let b = render_ms(&s.project, cid, t, 1.0, 5);
            println!("{theme:>14} {secs:>8.0} {visible:>8} {a:>10.2} {b:>10.2} {:>12.2}", b / visible.max(1) as f64);
        }
    }
}

// ---------------------------------------------------------------- the Transcript tab

/// Three captions that say "colour" in their own ways.
const COLOUR: &[(&str, f64, f64)] = &[
    ("The", 0.2, 0.4),
    ("colour", 0.45, 0.9),
    ("of", 0.95, 1.1),
    ("the", 1.15, 1.3),
    ("sea.", 1.35, 1.8),
    ("Colourful", 4.0, 4.5),
    ("skies", 4.55, 5.0),
    ("need", 5.05, 5.3),
    ("colour", 5.35, 5.8),
    ("too.", 5.85, 6.2),
    ("Pure", 8.5, 8.8),
    ("COLOUR", 8.85, 9.4),
    ("wins.", 9.45, 9.9),
];

fn colour_track() -> Fx {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/colour.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = COLOUR.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    Fx { s, item, clip }
}

/// Replace all "colour" with "color" in a 3-caption track is one undo step; whole word leaves
/// "Colourful" alone; match case leaves "COLOUR" alone; the result says what it did.
#[test]
fn replace_all_is_one_undo_step_and_respects_whole_word_and_case() {
    let mut f = colour_track();
    let before = texts(&f.s);
    assert_eq!(before, vec!["The colour of the sea.", "Colourful skies need colour too.", "Pure COLOUR wins."]);
    let steps = f.s.history.undo.len();
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color", "wholeWord": true})).unwrap();
    assert_eq!((r["replaced"].as_u64(), r["captions"].as_u64()), (Some(3), Some(3)), "{r}");
    assert_eq!(texts(&f.s), vec!["The color of the sea.", "Colourful skies need color too.", "Pure color wins."]);
    assert_eq!(f.s.history.undo.len(), steps + 1, "one undo step for all three captions");
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(texts(&f.s), before);
    // Match case: "COLOUR" stays.
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color", "wholeWord": true, "matchCase": true})).unwrap();
    assert_eq!(r["replaced"].as_u64(), Some(2));
    assert_eq!(texts(&f.s), vec!["The color of the sea.", "Colourful skies need color too.", "Pure COLOUR wins."]);
    f.s.execute("edit.undo", json!({})).unwrap();
    // Without whole word the "Colour" of "Colourful" goes too (replaced as typed: the replacement
    // doesn't take the match's case, as "COLOUR" -> "color" above).
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color"})).unwrap();
    assert_eq!(r["replaced"].as_u64(), Some(4));
    assert_eq!(texts(&f.s)[1], "colorful skies need color too.");
    f.s.execute("edit.undo", json!({})).unwrap();
    // Nothing found: nothing changes, no undo step.
    let steps = f.s.history.undo.len();
    let r = f.s.execute("captions.replace", json!({"find": "zebra", "replace": "horse"})).unwrap();
    assert_eq!(r["replaced"].as_u64(), Some(0));
    assert_eq!(f.s.history.undo.len(), steps);
    assert_eq!(texts(&f.s), before);
}

/// A replacement that changes the word count keeps the caption's timing (as `captions.editText`
/// does), and `all: false` / `layer` replace only one caption's first match.
#[test]
fn replace_keeps_the_caption_timing_and_can_take_one_match() {
    let mut f = colour_track();
    let times = |f: &Fx| captions(&f.s).iter().map(|l| (l.in_point, l.out_point)).collect::<Vec<_>>();
    let before = times(&f);
    f.s.execute("captions.replace", json!({"find": "colour", "replace": "very bright colour", "wholeWord": true, "matchCase": true})).unwrap();
    assert_eq!(texts(&f.s)[0], "The very bright colour of the sea.");
    assert_eq!(times(&f)[0], before[0], "the first caption keeps its timing with three words more");
    assert_eq!(times(&f)[2], before[2]);
    f.s.execute("edit.undo", json!({})).unwrap();
    // The first match only (of the first caption that has one).
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color", "all": false})).unwrap();
    assert_eq!(r["replaced"].as_u64(), Some(1));
    assert_eq!(texts(&f.s), vec!["The color of the sea.", "Colourful skies need colour too.", "Pure COLOUR wins."]);
    f.s.execute("edit.undo", json!({})).unwrap();
    // One caption only (its first match with all: false, every match with all).
    let second = captions(&f.s)[1].id.0;
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color", "layer": second, "all": true})).unwrap();
    assert_eq!((r["replaced"].as_u64(), r["layers"].clone()), (Some(2), json!([second])));
    assert_eq!(texts(&f.s), vec!["The colour of the sea.", "colorful skies need color too.", "Pure COLOUR wins."]);
    f.s.execute("edit.undo", json!({})).unwrap();
    let r = f.s.execute("captions.replace", json!({"find": "colour", "replace": "color", "layer": second, "all": false})).unwrap();
    assert_eq!(r["replaced"].as_u64(), Some(1));
    assert_eq!(texts(&f.s)[1], "colorful skies need colour too.");
    // Bad calls.
    assert!(f.s.execute("captions.replace", json!({"replace": "x"})).is_err(), "no find");
    assert!(f.s.execute("captions.replace", json!({"find": ""})).is_err(), "an empty find");
    assert!(f.s.execute("captions.replace", json!({"find": "a", "layer": f.clip.0})).is_err(), "not a caption");
}

/// `captions.info` gives each caption its `source` and each word its media span: they map back to
/// the transcript's words exactly, and a span built from them is what `captions.applyTheme` takes
/// (the Transcript tab's Theme ▸ on a selection): one undo step, `themeFrom: words`.
#[test]
fn info_media_times_map_back_to_the_transcripts_words() {
    let mut f = colour_track();
    let info = f.s.execute("captions.info", json!({})).unwrap();
    let blocks = info["tracks"][0]["blocks"].as_array().unwrap().clone();
    assert_eq!(blocks.len(), 3);
    let mut k = 0;
    for b in &blocks {
        for w in b["words"].as_array().unwrap() {
            let (text, a, e) = COLOUR[k];
            assert_eq!(w["text"].as_str(), Some(text));
            let m = w["media"].as_array().unwrap();
            assert!((m[0].as_f64().unwrap() - a).abs() < 1e-3 && (m[1].as_f64().unwrap() - e).abs() < 1e-3, "word {k}: {m:?} vs {a}-{e}");
            k += 1;
        }
    }
    assert_eq!(k, COLOUR.len());
    // All the second caption's words as the tab would send them (a span inside a caption makes
    // it its own caption, which `tests_caption_themes` covers).
    let b = &blocks[1];
    let last = b["words"].as_array().unwrap().len() - 1;
    let (from, to) = (b["words"][0]["media"][0].clone(), b["words"][last]["media"][0].clone());
    let steps = f.s.history.undo.len();
    f.s.execute("captions.applyTheme", json!({"theme": "quote-gradient", "target": {"words": {"source": b["source"].clone(), "from": from, "to": to}}}))
        .unwrap();
    assert_eq!(f.s.history.undo.len(), steps + 1);
    let info = f.s.execute("captions.info", json!({})).unwrap();
    let from_of = |i: usize| info["tracks"][0]["blocks"][i]["themeFrom"].as_str().unwrap_or("").to_string();
    assert_eq!((from_of(0), from_of(1), from_of(2)), ("track".to_string(), "words".to_string(), "track".to_string()));
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"][1]["themeFrom"], "track");
}

/// A caption layer's own edits (a "This caption" colour, a dragged Position and a
/// hand keyframe) stay on it through a recognition with another model that moves its words by
/// 80 ms; 400 ms further its word can't be followed, and the caption is counted as lost.
#[test]
fn caption_layers_keep_their_own_edits_through_a_new_recognition() {
    let (mut s, _) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a"}));
    let cid = s.active_comp_id().unwrap();
    let n = captions(&s).len();
    assert!(n >= 2, "{n}");
    let id = captions(&s)[1].id;
    s.execute("captions.setStyle", json!({"layers": [id.0], "fill": [1.0, 0.0, 0.0, 1.0]})).unwrap();
    s.execute("captions.setScope", json!({"scope": "this"})).unwrap();
    s.edit("Drag", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
        let pos = l.props.prop_mut("transform/position").unwrap();
        pos.keys.clear();
        pos.value = KV::Vec3([111.0, 222.0, 0.0]);
        let rot = l.props.prop_mut("transform/rotation").unwrap();
        rot.keys = vec![effectcraft_keyframe::Keyframe::new(t(0.0), KV::Scalar(0.0)), effectcraft_keyframe::Keyframe::new(t(0.3), KV::Scalar(45.0))];
        Ok(())
    })
    .unwrap();
    s.execute("captions.setScope", json!({"scope": "all"})).unwrap();
    let kept = |s: &Session| -> Option<(bool, bool, [f64; 3], usize)> {
        let l = captions(s).into_iter().find(|l| l.id == id)?;
        let m = l.caption.as_ref()?;
        let red = match &l.props.prop("text/sourceText")?.value {
            KV::Text(d) => d.fill == [1.0, 0.0, 0.0, 1.0],
            _ => false,
        };
        let pos = match l.props.prop("transform/position")?.value {
            KV::Vec3(v) => v,
            _ => [0.0; 3],
        };
        Some((red && m.overrides.contains(&Field::Fill), m.overrides.contains(&Field::Position), pos, l.props.prop("transform/rotation")?.keys.len()))
    };
    let before = kept(&s).expect("the caption");
    assert_eq!(before, (true, true, [111.0, 222.0, 0.0], 2));
    let r = generate(&mut s, &Scripted::new(0.08), json!({"model": "b"}));
    assert!(r.get("lost").is_none(), "{r}");
    assert_eq!(kept(&s), Some(before), "the same layer, its own edits kept");
    assert_eq!(captions(&s).len(), n);
    assert!(texts(&s).iter().all(|t| t.starts_with('b')), "the new words: {:?}", texts(&s));
    // 400 ms further: too far to follow; only the caption with its own edits is counted.
    let r = generate(&mut s, &Scripted::new(0.48), json!({"model": "c"}));
    assert_eq!(r["lost"], 1, "{r}");
    assert!(r["toast"].as_str().is_some_and(|m| m.contains("1 caption with its own edits couldn't be kept")), "{r}");
    assert!(kept(&s).is_none());
}

/// Another Length clears the manual splits and says how many.
#[test]
fn another_length_counts_the_splits_it_clears() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    let src = effectcraft_project::captions::SourceKey::Footage { item: ItemId(f.item), track: 0 };
    f.s.edit("split", None, |p, _| {
        let tr = &mut p.comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0];
        for w in [WORDS[2].1, WORDS[7].1] {
            tr.breaks.push(effectcraft_project::captions::Break { source: src, before: t(w), split: true });
        }
        Ok(())
    })
    .unwrap();
    let r = f.s.execute("captions.resegment", json!({"mode": "short"})).unwrap();
    assert_eq!(r["lost"], 2, "{r}");
    assert!(r["toast"].as_str().is_some_and(|m| m.contains("2 manual splits or merges couldn't be kept (another length)")), "{r}");
    assert!(f.s.drain_events().iter().any(|e| matches!(e, effectcraft_engine::Event::Toast { message, .. } if message.contains("2 manual splits"))));
    // Nothing to clear: nothing said.
    let r = f.s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    assert!(r.get("lost").is_none() && r.get("toast").is_none(), "{r}");
}

/// Auto Captions on a precomp with sound says why it can't caption it.
#[test]
fn auto_captions_on_a_precomp_says_to_caption_inside() {
    let (mut s, _) = untranscribed();
    let inner = s.active_comp_id().unwrap();
    let outer = s.execute("comp.new", json!({"name": "Outer", "width": 1920, "height": 1080, "duration": 20})).unwrap();
    let outer = outer["comp"].as_u64().unwrap();
    let layer = s.execute("layer.addItem", json!({"comp": outer, "item": inner.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let pre = s.project.comp(ItemId(outer)).unwrap().layer(LayerId(layer)).unwrap().clone();
    assert!(effectcraft_engine::commands::captions::precomp_has_sound(&s.project, &pre));
    let e = s.execute("captions.generate", json!({"comp": outer, "wait": true})).unwrap_err().to_string();
    assert!(e.contains(effectcraft_engine::commands::captions::PRECOMP_SOUND), "{e}");
    let e = s.execute("captions.generate", json!({"comp": outer, "layers": [layer], "wait": true})).unwrap_err().to_string();
    assert!(e.contains("open it and caption inside"), "{e}");
    // A comp with nothing to caption at all keeps the old message.
    let empty = s.execute("comp.new", json!({"name": "Empty", "width": 64, "height": 36, "duration": 2})).unwrap();
    let empty = empty["comp"].as_u64().unwrap();
    let e = s.execute("captions.generate", json!({"comp": empty, "wait": true})).unwrap_err().to_string();
    assert!(e.contains("no clip with sound"), "{e}");
}

/// Two hours of footage (the timing test's).
struct TwoHours;
impl effectcraft_engine::Importer for TwoHours {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: t(7300.0), ..Media.probe(path)? })
    }
}

/// `captions.info` on a two-hour Single-word track (about 10 000 captions): the
/// first call, a second at the same revision and one after an edit of one caption. Run by hand:
/// `cargo test -p effectcraft-engine --profile gate --lib info_timing_two_hours -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn info_timing_two_hours() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(TwoHours)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Long", "width": 1920, "height": 1080, "frameRate": 30, "duration": 7300})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/two-hours.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = (0..20_000).map(|i| json!({"text": format!("word{i}"), "start": i as f64 * 0.36, "end": i as f64 * 0.36 + 0.3})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 7200]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    let ms = |t0: std::time::Instant| t0.elapsed().as_secs_f64() * 1000.0;
    let cid = s.active_comp_id().unwrap();
    let t0 = std::time::Instant::now();
    let comp = s.project.comp(cid).unwrap();
    let specs = effectcraft_captions::sync::plan(&s.project, comp, &comp.captions.as_ref().unwrap().tracks[0]);
    let plan_ms = ms(t0);
    let t0 = std::time::Instant::now();
    let info = s.execute("captions.info", json!({})).unwrap();
    let first = ms(t0);
    let n = info["tracks"][0]["blocks"].as_array().map_or(0, Vec::len);
    let t0 = std::time::Instant::now();
    let copy = info.clone();
    println!("clone {:.1} ms", ms(t0));
    drop(copy);
    let t0 = std::time::Instant::now();
    s.execute("captions.info", json!({})).unwrap();
    let again = ms(t0);
    let layer = info["tracks"][0]["blocks"][n / 2]["layer"].as_u64().unwrap();
    s.execute("captions.editText", json!({"layer": layer, "text": "changed"})).unwrap();
    let t0 = std::time::Instant::now();
    s.execute("captions.info", json!({})).unwrap();
    let edited = ms(t0);
    let built = s.captions_info.built;
    // As the Captions panel asks: shared, nothing copied.
    s.execute("captions.editText", json!({"layer": layer, "text": "again"})).unwrap();
    let t0 = std::time::Instant::now();
    let shared = effectcraft_engine::commands::captions::info_shared(&mut s, cid).unwrap();
    let shared_ms = ms(t0);
    drop(shared);
    println!("after one edit: {built} blocks built; shared (the panel's way) {shared_ms:.1} ms, {} built", s.captions_info.built);
    println!(
        "{n} captions ({} planned in {plan_ms:.1} ms): captions.info first {first:.1} ms, again {again:.1} ms, after one edit {edited:.1} ms (budget 30)",
        specs.len()
    );
    assert!(n > 5_000, "{n}");
}

/// `captions.info` at the same revision reuses every block; an edit of one caption
/// builds that block again and reuses the rest; the result is what a fresh build gives.
#[test]
fn info_reuses_the_blocks_an_edit_did_not_touch() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let first = f.s.execute("captions.info", json!({})).unwrap();
    let n = first["tracks"][0]["blocks"].as_array().unwrap().len();
    assert!(n >= 4, "{n}");
    assert_eq!(f.s.captions_info.built, n, "the first call builds every block");
    let again = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(f.s.captions_info.built, 0, "the same revision: every block reused");
    assert_eq!(again, first);
    let layer = first["tracks"][0]["blocks"][1]["layer"].as_u64().unwrap();
    f.s.execute("captions.editText", json!({"layer": layer, "text": "Changed words"})).unwrap();
    let edited = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(f.s.captions_info.built, 1, "one caption edited, one block built");
    assert_eq!(edited["tracks"][0]["blocks"][1]["text"].as_str().map(str::to_lowercase).as_deref(), Some("changed words"));
    // What a build from scratch gives.
    f.s.captions_info = Default::default();
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap(), edited);
    // The scope is part of the answer.
    f.s.execute("captions.setScope", json!({"scope": "this"})).unwrap();
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap()["scope"], "this");
    // Undo: back to the first answer.
    f.s.execute("edit.undo", json!({})).unwrap();
    f.s.execute("captions.setScope", json!({"scope": "all"})).unwrap();
    assert_eq!(f.s.execute("captions.info", json!({})).unwrap(), first);
}

/// `fillers_for` (the Transcript tab's scan off the UI thread) finds what
/// `edit.fillerPreview {scope: "all"}` finds, and nothing for a comp without clips.
#[test]
fn fillers_for_matches_the_filler_preview() {
    let (mut s, _, _) = hesitant();
    s.execute("edit.analyzeSilence", json!({"wait": true, "scope": "all"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let r = s.execute("edit.fillerPreview", json!({"scope": "all"})).unwrap();
    let want: Vec<(f64, f64)> = r["hits"].as_array().unwrap().iter().map(|h| (h["start"].as_f64().unwrap(), h["end"].as_f64().unwrap())).collect();
    assert_eq!(want.len(), 3, "{r}");
    let project = s.project.clone();
    let got = std::thread::spawn(move || effectcraft_engine::commands::cuts::fillers_for(&project, cid)).join().unwrap();
    assert_eq!(got, want);
    let empty = s.execute("comp.new", json!({"name": "Empty", "width": 64, "height": 36, "duration": 2})).unwrap()["comp"].as_u64().unwrap();
    assert!(effectcraft_engine::commands::cuts::fillers_for(&s.project, ItemId(empty)).is_empty());
}

/// A caption with its own edits whose first word follows the new words but
/// no longer starts a page (longer words make other pages) is replaced by the sync: it is counted
/// as lost too (it was replaced without a word).
#[test]
fn a_caption_whose_page_changed_is_counted_as_lost() {
    let (mut s, _) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a", "mode": "long"}));
    let ids: Vec<LayerId> = captions(&s).iter().map(|l| l.id).collect();
    assert_eq!(ids.len(), 2, "two pages of short words");
    s.execute("captions.setStyle", json!({"layers": [ids[1].0], "fill": [1.0, 0.0, 0.0, 1.0]})).unwrap();
    // Words 80 ms later (every one followed), each one much longer: other pages.
    let r = generate(&mut s, &Scripted::new(0.08), json!({"model": "averyveryverylongmodelname"}));
    assert!(!captions(&s).iter().any(|l| l.id == ids[1]), "its page is gone: the layer was replaced");
    assert_eq!(r["lost"], 1, "{r}");
    assert!(r["toast"].as_str().is_some_and(|m| m.contains("1 caption with its own edits couldn't be kept")), "{r}");
}

/// A panic while building `captions.info` for the Captions panel (which calls
/// `info_shared` directly, outside `Session::execute`) is an error naming it, not a crash; the
/// next build works again.
#[test]
fn a_panicking_info_build_is_an_error() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    effectcraft_engine::commands::captions::fail_next_info_build();
    let e = effectcraft_engine::commands::captions::info_shared(&mut f.s, cid).unwrap_err().to_string();
    assert!(e.contains("captions.info") && e.contains("injected"), "{e}");
    let v = effectcraft_engine::commands::captions::info_shared(&mut f.s, cid).unwrap();
    assert!(v["tracks"][0]["blocks"].as_array().is_some_and(|b| !b.is_empty()), "{v}");
}

/// fix-flaky 19: the persistent failure hook fails every build (and every new revision's) on its
/// thread until it is cleared; nothing is left armed afterwards.
#[test]
fn the_persistent_info_failure_hook_fails_every_build_until_cleared() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    let cid = f.s.active_comp_id().unwrap();
    effectcraft_engine::commands::captions::fail_info_builds(true);
    for size in [0.05, 0.06, 0.07] {
        f.s.execute("captions.setStyle", json!({"size": size})).unwrap();
        let e = effectcraft_engine::commands::captions::info_shared(&mut f.s, cid).unwrap_err().to_string();
        assert!(e.contains("injected"), "{e}");
        // (a second reader of the same revision fails too: nobody takes the failure for the others)
        assert!(effectcraft_engine::commands::captions::info_shared(&mut f.s, cid).is_err());
    }
    effectcraft_engine::commands::captions::fail_info_builds(false);
    f.s.execute("captions.setStyle", json!({"size": 0.08})).unwrap();
    assert!(effectcraft_engine::commands::captions::info_shared(&mut f.s, cid).is_ok());
}

/// Auto Captions again with another Length replaces a caption with its own edits
/// because its page changed with the length: the toast says so ("another length"), not that the
/// words moved.
#[test]
fn a_caption_replaced_by_another_length_is_said_as_such() {
    let (mut s, _) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a", "mode": "single"}));
    let ids: Vec<LayerId> = captions(&s).iter().map(|l| l.id).collect();
    assert!(ids.len() > 2, "a page a word: {}", ids.len());
    // The second word's page: no Long page starts there.
    s.execute("captions.setStyle", json!({"layers": [ids[1].0], "fill": [1.0, 0.0, 0.0, 1.0]})).unwrap();
    let r = generate(&mut s, &Scripted::new(0.0), json!({"model": "a", "mode": "long"}));
    assert!(!captions(&s).iter().any(|l| l.id == ids[1]), "its page is gone: the layer was replaced");
    assert_eq!(r["lost"], 1, "{r}");
    let toast = r["toast"].as_str().unwrap_or_default();
    assert!(toast.contains("1 caption with its own edits couldn't be kept (another length)"), "{r}");
    assert!(!toast.contains("the words moved"), "{r}");
}

/// Show captions is remembered: a hidden track's captions made later (a
/// resegment to another length) are hidden too, one undo shows them again, a sequence hides the
/// caption lane, and the flag survives a save while old files read it as shown.
#[test]
fn a_hidden_track_hides_its_later_captions_too() {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/captions-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("captions.setTranscript", json!({"item": item, "words": words_json()})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let track = |s: &Session| s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone();
    assert!(!track(&s).video_off);
    let undo = s.history.undo.len();
    s.execute("captions.setVisible", json!({"visible": false})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    assert!(track(&s).video_off);
    assert!(captions(&s).iter().all(|l| !l.switches.video), "the track's captions are hidden");
    let before = captions(&s).len();
    s.execute("captions.resegment", json!({"mode": "single"})).unwrap();
    let now = captions(&s);
    assert!(now.len() > before, "{} single-word captions from {before}", now.len());
    assert!(now.iter().all(|l| !l.switches.video), "every new caption is hidden too");
    // Saved and loaded: the flag and the deleted captions stay.
    s.execute("edit.clear", json!({"layers": [now[0].id.0]})).unwrap();
    let hidden = track(&s).hidden.clone();
    assert!(!hidden.is_empty());
    let saved = serde_json::to_value(&s.project).unwrap();
    let back: effectcraft_project::Project = serde_json::from_value(saved.clone()).unwrap();
    let t = back.comp(s.active_comp_id().unwrap()).unwrap().captions.as_ref().unwrap().tracks[0].clone();
    assert!(t.video_off);
    assert_eq!(t.hidden, hidden);
    // An old file (no `videoOff`) reads as shown.
    let mut old = serde_json::to_value(&t).unwrap();
    assert_eq!(old["videoOff"], json!(true));
    old.as_object_mut().unwrap().remove("videoOff");
    let t: effectcraft_project::captions::CaptionTrack = serde_json::from_value(old).unwrap();
    assert!(!t.video_off);
    assert!(serde_json::to_value(&t).unwrap().get("videoOff").is_none(), "written only when on");
    // Shown again: the layers too, and undo hides them again.
    s.execute("captions.setVisible", json!({"visible": true})).unwrap();
    assert!(captions(&s).iter().all(|l| l.switches.video) && !track(&s).video_off);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(captions(&s).iter().all(|l| !l.switches.video) && track(&s).video_off, "one undo hides them again");

    // A sequence: the caption lane is hidden.
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    let lane_off = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().any(|t| t.captions.is_some() && t.off);
    f.s.execute("captions.setVisible", json!({"visible": false})).unwrap();
    assert!(lane_off(&f.s));
    f.s.execute("edit.undo", json!({})).unwrap();
    assert!(!lane_off(&f.s), "one undo shows the lane again");
}

// ---------------------------------------------------------------- recognition quality

/// `captions.generate {quality}` reaches the recogniser's request (`auto` and absent: empty, the
/// recogniser's default); another value is refused.
#[test]
fn the_quality_reaches_the_recogniser() {
    let (mut s, _) = untranscribed();
    let rec = Scripted::new(0.0);
    generate(&mut s, &rec, json!({"model": "a", "quality": "fast", "again": true}));
    generate(&mut s, &rec, json!({"model": "a", "quality": "Accurate", "again": true}));
    generate(&mut s, &rec, json!({"model": "a", "quality": "auto", "again": true}));
    generate(&mut s, &rec, json!({"model": "a", "again": true}));
    let q: Vec<String> = rec.seen().into_iter().map(|r| r.quality).collect();
    assert_eq!(q, ["fast", "accurate", "", ""]);
    let e = s.execute("captions.generate", json!({"wait": true, "quality": "slow"})).unwrap_err().to_string();
    assert!(e.contains("quality"), "{e}");
}

/// Fast and Accurate keep their own cached transcripts of a clip; asking for neither keeps the
/// cache name of before (the transcripts cached until now).
#[test]
fn fast_and_accurate_cache_separately() {
    let (s, item) = untranscribed();
    let Some(effectcraft_project::ItemKind::Footage(f)) = s.project.item(effectcraft_project::ItemId(item)).map(|i| &i.kind) else { panic!("no footage") };
    let req = |q: &str| effectcraft_captions::speech::Request { model: "large-v3-turbo".into(), align: true, quality: q.into(), ..Default::default() };
    let names: Vec<String> = ["", "fast", "accurate"].iter().map(|q| effectcraft_engine::commands::captions::cache_name(f, 0, &req(q))).collect();
    assert_ne!(names[1], names[2]);
    assert_ne!(names[0], names[1]);
    assert_ne!(names[0], names[2]);
    // The name of before: the recipe hash of `r3` + align + verbatim + vocabulary.
    let mut o: u64 = 0xcbf2_9ce4_8422_2325;
    for b in "r3truefalse".bytes() {
        o = (o ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    assert!(names[0].ends_with(&format!("-{:08x}.json", o as u32)), "{}", names[0]);
}

/// A 44.1 kHz file: its samples at 44.1 kHz (`audio_native`), and at
/// any other rate the footage pool's linear resample of them (as `MediaPool` reads).
struct NativeTone;

impl NativeTone {
    const RATE: u32 = 44_100;

    fn sample(i: i64) -> [f32; 2] {
        let x = i as f32;
        [0.3 * (x * 0.031).sin() + 0.1 * (x * 0.29).sin(), 0.2 * (x * 0.017).cos()]
    }
}

impl FootageSource for NativeTone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let s0 = t.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|k| {
                    let pos = (s0 + k) as f64 * f64::from(Self::RATE) / f64::from(rate);
                    let (i, f) = (pos.floor() as i64, (pos - pos.floor()) as f32);
                    let (a, b) = (Self::sample(i), Self::sample(i + 1));
                    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
                })
                .collect(),
        )
    }
    fn audio_native(&self, _: ItemId, _: &Footage, _: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        let s0 = t.to_units_floor(i64::from(Self::RATE));
        let n = (seconds * f64::from(Self::RATE)).round() as i64;
        Some((Self::RATE, (s0..s0 + n).flat_map(Self::sample).collect()))
    }
}

/// On a 44.1 kHz file in a 48 kHz project the 16 kHz speech is the one
/// resample of the file's own samples (no linear 44.1 → 48 kHz step before it), across blocks.
#[test]
fn speech_is_read_at_the_files_own_rate() {
    let src = NativeTone;
    let n = need_of(1, 40.0);
    let got = read_span(&src, &n, t(0.0), t(40.0), 48_000, &|_| true).unwrap();
    let (_, whole) = src.audio_native(ItemId(1), &n.footage, 0, t(0.0), 40.0).unwrap();
    let want = effectcraft_resample::resample(&effectcraft_captions::clean::downmix(&whole), NativeTone::RATE, effectcraft_captions::clean::RATE);
    assert_eq!(got.len(), want.len());
    assert_eq!(got.len(), 40 * 16_000);
    let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff <= 1e-5, "{diff}");
    // The project-rate read (what it was before) is measurably different: two resamples.
    let projected = src.audio_track(ItemId(1), &n.footage, 0, t(0.0), 40 * 48_000, 48_000).unwrap();
    let twice = effectcraft_resample::resample(&effectcraft_captions::clean::downmix(&projected), 48_000, effectcraft_captions::clean::RATE);
    let old = twice.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(old > 1e-3, "the linear step changes the samples ({old})");
}

/// One stale stretch of a file is recognised again on its own; the rest
/// keeps its words (here told apart by a recogniser that times its words 0.2 s later).
#[test]
fn only_the_stale_stretch_is_recognised_again() {
    let (mut s, item) = untranscribed();
    generate(&mut s, &Scripted::new(0.0), json!({"model": "a"}));
    // The clip's first 4 s (with handles [0, 6)) again with model b: the rest stays a's.
    let cid = s.active_comp_id().unwrap();
    let clip = s.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).unwrap().id;
    let trim = |s: &mut Session, secs: f64| {
        s.edit("trim", None, |p, _| {
            let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
            l.out_point = l.in_point + t(secs);
            Ok(())
        })
        .unwrap()
    };
    trim(&mut s, 4.0);
    generate(&mut s, &Scripted::new(0.0), json!({"model": "b"}));
    let before: Vec<(String, f64)> = transcript_words(&mut s, item).into_iter().filter(|w| w.1 < 6.0).collect();
    assert!(!before.is_empty() && before.iter().all(|w| w.0.starts_with('b')), "{before:?}");
    // The whole clip with b: only the a stretch is sent.
    trim(&mut s, 12.0);
    let late = Scripted::new(0.2);
    generate(&mut s, &late, json!({"model": "b"}));
    assert_eq!(late.seen().len(), 1);
    let words = transcript_words(&mut s, item);
    let kept: Vec<(String, f64)> = words.iter().filter(|w| w.1 < 6.0).cloned().collect();
    assert_eq!(kept, before, "the fresh stretch keeps its words");
    let again: Vec<&(String, f64)> = words.iter().filter(|w| w.1 >= 6.0).collect();
    assert!(!again.is_empty() && again.iter().all(|w| w.0.starts_with('b') && ((w.1 - 6.0).fract() - 0.3).abs() < 1e-6), "{again:?}");
}

/// The same footage in two comps with different names and terms:
/// switching between them recognises each once (both transcripts stay in the transcript cache).
#[test]
fn two_vocabularies_are_recognised_once_each() {
    let dir = std::env::temp_dir().join(format!("ec-1810-vocab-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let config: Arc<dyn effectcraft_engine::config::ConfigStore> = Arc::new(effectcraft_engine::config::DirConfig::new(&dir));
    let (mut s, item) = untranscribed();
    s.config = Some(config);
    let a = s.active_comp_id().unwrap().0;
    let b = s.execute("comp.new", json!({"name": "B", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap()["comp"].as_u64().unwrap();
    s.execute("layer.addItem", json!({"comp": b, "item": item, "time": 0.0})).unwrap();
    s.execute("captions.vocabulary", json!({"comp": a, "words": ["Ankh-Morpork"]})).unwrap();
    s.execute("captions.vocabulary", json!({"comp": b, "words": ["Lancre"]})).unwrap();
    let rec = Scripted::new(0.0);
    for comp in [a, b, a, b, a] {
        generate(&mut s, &rec, json!({"model": "m", "comp": comp, "scope": "all"}));
    }
    let hot: Vec<Vec<String>> = rec.seen().into_iter().map(|r| r.hotwords).collect();
    assert_eq!(hot, [vec!["Ankh-Morpork".to_string()], vec!["Lancre".to_string()]], "each vocabulary once");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Another quality is another recipe: with `again: auto`, Fast → Accurate (and
/// back) recognises again; the same quality, or none asked for, reuses the words.
#[test]
fn another_quality_recognises_again() {
    let (mut s, _) = untranscribed();
    let rec = Scripted::new(0.0);
    let n = |rec: &Scripted| rec.seen().len();
    generate(&mut s, &rec, json!({"model": "a", "quality": "fast"}));
    generate(&mut s, &rec, json!({"model": "a", "quality": "fast"}));
    assert_eq!(n(&rec), 1, "the same quality keeps the words");
    generate(&mut s, &rec, json!({"model": "a", "quality": "accurate"}));
    assert_eq!(n(&rec), 2, "Fast -> Accurate recognises again");
    generate(&mut s, &rec, json!({"model": "a"}));
    generate(&mut s, &rec, json!({"model": "a", "quality": "accurate"}));
    assert_eq!(n(&rec), 2, "no quality asked for, or the same one: nothing to do");
    generate(&mut s, &rec, json!({"model": "a", "quality": "fast"}));
    assert_eq!(n(&rec), 3, "and back");
    // Words of before (an engine that names no quality) were greedy: Fast keeps them.
    let (mut s, _) = untranscribed();
    let old = Scripted::new(0.0);
    generate(&mut s, &old, json!({"model": "a"}));
    generate(&mut s, &old, json!({"model": "a", "quality": "fast"}));
    assert_eq!(n(&old), 1);
    generate(&mut s, &old, json!({"model": "a", "quality": "accurate"}));
    assert_eq!(n(&old), 2);
}

/// A talk with one word ("prime", 4.4-5.2 s, midpoint 4.8 s) and a cut at [4.6, 4.9) s
/// (the clip split there, the later piece trimmed in).
fn cut_through_a_word() -> Fx {
    let mut f = sequence(1920, 1080);
    let words = json!([
        {"text": "who", "start": 3.8, "end": 4.1},
        {"text": "prime", "start": 4.4, "end": 5.2},
        {"text": "minister", "start": 5.3, "end": 5.8},
        {"text": "gone", "start": 4.65, "end": 4.85}
    ]);
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words, "covered": [[0, 12]]})).unwrap();
    f.s.execute("clip.split", json!({"layers": [f.clip.0], "time": 4.6})).unwrap();
    let right = f.s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_none()).max_by_key(|l| l.in_point).unwrap().id;
    f.s.execute("clip.trim", json!({"layers": [right.0], "edge": "in", "delta": 0.3})).unwrap();
    f.s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    f
}

/// A word whose midpoint is in a cut stays with the clip that plays most of it (times clamped to
/// that clip); a word wholly inside the cut goes; a word inside one clip is unchanged.
#[test]
fn a_word_whose_middle_is_in_a_cut_stays_with_its_clip() {
    let f = cut_through_a_word();
    let tx: Vec<String> = texts(&f.s).iter().flat_map(|x| x.to_lowercase().split_whitespace().map(String::from).collect::<Vec<_>>()).collect();
    assert!(tx.contains(&"prime".to_string()), "{tx:?}");
    assert!(!tx.contains(&"gone".to_string()), "{tx:?}");
    assert!(tx.contains(&"who".to_string()) && tx.contains(&"minister".to_string()), "{tx:?}");
    let c = captions(&f.s);
    let has = |l: &Layer, w: &str| effectcraft_captions::sync::layer_text(l).to_lowercase().split_whitespace().any(|x| x == w);
    let prime = c.iter().find(|l| has(l, "prime")).unwrap();
    assert!(near(prime.in_point, 4.9), "clamped to the clip that plays the end of the word: {}", prime.in_point.seconds());
    let who = c.iter().find(|l| has(l, "who")).unwrap();
    assert!(near(who.in_point, 3.8), "a word inside one clip is unchanged: {}", who.in_point.seconds());
}

/// The talk cut into three pieces: A to 4.6 s, B from 4.9 s to 5.0 s and C
/// from 5.5 s (two cuts, the pieces left where they played), captioned a word at a time.
fn cut_twice(words: Value) -> Fx {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words, "covered": [[0, 12]]})).unwrap();
    let last = |s: &Session| s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_none()).max_by_key(|l| l.in_point).unwrap().id;
    for (at, by) in [(4.6, 0.3), (5.0, 0.5)] {
        let piece = last(&f.s);
        f.s.execute("clip.split", json!({"layers": [piece.0], "time": at})).unwrap();
        let right = last(&f.s);
        f.s.execute("clip.trim", json!({"layers": [right.0], "edge": "in", "delta": by})).unwrap();
    }
    f.s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    f
}

/// A word whose middle is in a cut goes to one clip only: on a tie the
/// earlier piece; a word across both cuts to the piece that plays most of it. Its times stay in
/// that piece and it is never zero-length.
#[test]
fn a_cut_word_goes_to_one_clip_on_a_tie_and_across_two_cuts() {
    // "tie" 4.5-5.0 s: 0.1 s in A, 0.1 s in B. "across" 4.7-5.8 s: 0.1 s in B, 0.3 s in C. A
    // single-word caption may stay up after its word, but not past the end of A for "tie".
    for (word, from, to, a, b, cap) in [("tie", 4.5, 5.0, 4.5, 4.6, 4.6), ("across", 4.7, 5.8, 5.5, 5.8, 30.0)] {
        let f = cut_twice(json!([{"text": "before", "start": 1.0, "end": 1.5}, {"text": word, "start": from, "end": to}]));
        let clips: Vec<(f64, f64)> =
            f.s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_none()).map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
        assert_eq!(clips.len(), 3, "{clips:?}");
        let has = |l: &Layer| effectcraft_captions::sync::layer_text(l).to_lowercase().split_whitespace().any(|x| x == word);
        let c: Vec<Layer> = captions(&f.s).into_iter().filter(has).collect();
        assert_eq!(c.len(), 1, "{word}: one caption, {:?}", texts(&f.s));
        assert!(
            near(c[0].in_point, a) && c[0].out_point.seconds() > b - 0.04 && c[0].out_point.seconds() < cap + 0.04,
            "{word}: {} - {}",
            c[0].in_point.seconds(),
            c[0].out_point.seconds()
        );
        assert!(c[0].out_point > c[0].in_point);
    }
}

/// Hollistic: `captions.setStyle` sets the track's letter and line spacing (the Captions panel's
/// Tracking and Leading had no command: a thick outline outside the letters left the fills almost
/// touching, and an agent couldn't open them up). Whole-track only.
#[test]
fn set_style_sets_tracking_and_leading() {
    let mut f = sequence(1920, 1080);
    f.s.execute("captions.addTrack", json!({})).unwrap();
    f.s.execute_checked("captions.setStyle", json!({"tracking": 60, "leading": 1.3})).unwrap();
    let st = &f.s.execute("captions.info", json!({})).unwrap()["tracks"][0]["style"];
    assert_eq!((st["tracking"].as_f64(), st["leading"].as_f64()), (Some(60.0), Some(1.3)), "{st}");
    let first = captions(&f.s)[0].clone();
    let doc = match &first.props.prop("text/sourceText").unwrap().value {
        KV::Text(d) => d.clone(),
        v => panic!("{v:?}"),
    };
    assert_eq!(doc.style_at(0).tracking, 60.0, "the captions are laid out with it");
    let e = f.s.execute_checked("captions.setStyle", json!({"layers": [first.id.0], "tracking": 10})).unwrap_err().to_string();
    assert!(e.contains("whole track"), "{e}");
}
