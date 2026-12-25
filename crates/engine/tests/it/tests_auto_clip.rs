//! Edit ▸ Clean Up ▸ Auto Clip (`edit.autoClip*`).

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;
use effectcraft_engine::commands::auto_clip::{self, Method};

const W: u32 = 128;
const H: u32 = 72;

/// `*.mp4`: 10 s of picture and sound at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        // `*.wav`: 10 s of sound only.
        if path.ends_with(".wav") {
            return Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Audio,
                duration: Tick::from_seconds_f64(10.0),
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            });
        }
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A textured shot: `kind` picks the palette and texture, panned by `dx` pixels.
fn shot(kind: u32, dx: f32) -> Image {
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let fx = x as f32 + dx;
            let v = match kind {
                0 => 0.5 + 0.4 * (fx * 0.15).sin() * (y as f32 * 0.11).cos(),
                1 => {
                    if ((fx / 12.0).floor() as i32 + (y / 12) as i32) % 2 == 0 {
                        0.85
                    } else {
                        0.15
                    }
                }
                _ => effectcraft_raster::hash_noise((fx.floor() as i64 / 4) as u32, y / 4, 7),
            };
            let c = match kind {
                0 => [v, v * 0.6, 0.2],
                1 => [0.1, v * 0.8, v],
                _ => [v * 0.9, v * 0.9, v * 0.4 + 0.5],
            };
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// The clip's picture by source time: shot A panning [0, 3), a hard cut to B (moving fast)
/// [3, 6), a one-second cross-fade to C [6, 7), C [7, 8), a hard cut back to A elsewhere [8, 10).
/// Cuts: 3 s and 8 s.
struct Shots;
impl FootageSource for Shots {
    fn frame(&self, _item: ItemId, _f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let s = t.seconds();
        let i = (s * 30.0).round() as f32;
        let img = if s < 3.0 {
            shot(0, i * 2.0)
        } else if s < 6.0 {
            shot(1, i * 4.0)
        } else if s < 7.0 {
            let k = ((s - 6.0) * 30.0).round() as f32 / 30.0;
            let (b, c) = (shot(1, 180.0 * 4.0), shot(2, 0.0));
            let mut m = b.clone();
            for (p, q) in m.data.iter_mut().zip(&c.data) {
                for j in 0..3 {
                    p[j] = p[j] * (1.0 - k) + q[j] * k;
                }
            }
            m
        } else if s < 8.0 {
            shot(2, -(i - 210.0) * 2.0)
        } else {
            shot(0, 400.0 + i * 2.0)
        };
        Some(Arc::new(img))
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// The analysis store (`commands::auto_clip::store`) is process-wide and keyed
/// by comp id, and every test's session starts with the same ids: two tests that analyse at once
/// replace each other's entry (stamps differ) and `edit.autoClipPreview` then says "not analysed".
/// A test holds this lock from its first `session()` until its thread ends, so they take turns.
fn serial() {
    static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
    thread_local! {
        static HELD: std::cell::RefCell<Option<std::sync::MutexGuard<'static, ()>>> = const { std::cell::RefCell::new(None) };
    }
    HELD.with(|h| {
        let mut h = h.borrow_mut();
        if h.is_none() {
            *h = Some(M.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        }
    });
}

fn session(kind: &str) -> Session {
    serial();
    let mut s = Session { importer: Some(Arc::new(Media)), footage: Arc::new(Shots), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "kind": kind, "width": W, "height": H, "frameRate": 30, "duration": 12})).unwrap();
    if kind == "comp" {
        // A "classic composition" is a sequence now; these test a plain comp.
        s.execute("sequence.convert", json!({"on": false})).unwrap();
    }
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn layers(s: &Session) -> Vec<Layer> {
    let mut v = s.active_comp().unwrap().layers.to_vec();
    v.sort_by_key(|l| (l.switches.video, l.in_point));
    v
}

fn link(l: &Layer) -> Option<u64> {
    l.clip.as_ref().and_then(|m| m.link)
}

fn secs(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| (x.as_f64().unwrap() * 1000.0).round() / 1000.0).collect()
}

#[test]
fn auto_clip_splits_a_sequence_at_its_scene_cuts_in_one_step() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let v = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("clip.detachAudio", json!({"layers": [v.0], "keepLink": true})).unwrap();
    s.execute("clip.fade", json!({"layers": [v.0], "edge": "in", "length": 0.5})).unwrap();
    s.execute("clip.fade", json!({"layers": [v.0], "edge": "out", "length": 0.5})).unwrap();
    let before = layers(&s);
    assert_eq!(before.len(), 2);
    let original_link = link(&before[0]);
    assert!(original_link.is_some() && original_link == link(&before[1]), "picture and sound linked");
    let cid = s.active_comp_id().unwrap();

    // Analysis, then the live preview at two sensitivities.
    s.execute("edit.autoClipAnalyze", json!({"wait": true})).unwrap();
    let p = s.execute("edit.autoClipPreview", json!({})).unwrap();
    assert_eq!(p["analysed"], true);
    assert_eq!(p["sensitivity"], 75.0);
    let times: Vec<f64> = p["cuts"].as_array().unwrap().iter().map(|c| c["time"].as_f64().unwrap()).collect();
    assert_eq!(times.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(), [3.0, 8.0], "{p}");
    let none = s.execute("edit.autoClipPreview", json!({"sensitivity": 0})).unwrap();
    assert_eq!(none["count"], 0);
    // The pictures of the cuts (and the frames before them) are kept for the dialog.
    let th = auto_clip::thumbnail(cid.0, None, Method::Fast, 90).expect("a picture of the cut at 3 s");
    assert_eq!((th.width, th.height, th.rgba.len()), (auto_clip::THUMB_W, 54, 96 * 54 * 4));
    assert!(auto_clip::thumbnail(cid.0, None, Method::Fast, 89).is_some());
    assert!(auto_clip::thumbnail(cid.0, None, Method::Fast, 40).is_none());

    // Apply: one undo step.
    let steps = s.history.undo.len();
    let r = s.execute("edit.autoClip", json!({"wait": true})).unwrap();
    assert_eq!(secs(&r["cuts"]), [3.0, 8.0]);
    assert_eq!(r["split"], 4, "picture and sound split twice each");
    assert_eq!(s.history.undo.len(), steps + 1);
    assert_eq!(s.history.undo.last().unwrap().0, "Auto Clip");
    let after = layers(&s);
    assert_eq!(after.len(), 6);
    let (sound, picture): (Vec<&Layer>, Vec<&Layer>) = after.iter().partition(|l| !l.switches.video);
    let spans = |v: &[&Layer]| v.iter().map(|l| (l.in_point, l.out_point)).collect::<Vec<_>>();
    let want = vec![(t(0.0), t(3.0)), (t(3.0), t(8.0)), (t(8.0), t(10.0))];
    assert_eq!(spans(&picture), want);
    assert_eq!(spans(&sound), want);
    // Each part's picture is linked to its own sound, and to nothing else.
    for (pv, pa) in picture.iter().zip(&sound) {
        assert!(link(pv).is_some() && link(pv) == link(pa), "{:?} {:?}", link(pv), link(pa));
    }
    let links: std::collections::HashSet<Option<u64>> = picture.iter().map(|l| link(l)).collect();
    assert_eq!(links.len(), 3, "three link groups");
    // The fades stay on the outer ends.
    let fade = |l: &Layer| (l.clip.as_ref().unwrap().fade_in.is_some(), l.clip.as_ref().unwrap().fade_out.is_some());
    assert_eq!(picture.iter().map(|l| fade(l)).collect::<Vec<_>>(), [(true, false), (false, false), (false, true)]);
    // The pieces play on where they were: the source time of the middle piece's start is 3 s.
    let mid = picture[1];
    assert_eq!(mid.start_time, Tick::ZERO);

    // Undo puts the two clips back.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(
        layers(&s).iter().map(|l| (l.id, l.in_point, l.out_point)).collect::<Vec<_>>(),
        before.iter().map(|l| (l.id, l.in_point, l.out_point)).collect::<Vec<_>>()
    );

    // Markers instead: comp markers at the cuts, nothing split.
    let r = s.execute("edit.autoClip", json!({"apply": "markers", "wait": true})).unwrap();
    assert_eq!(r["markers"], 2);
    let m: Vec<(Tick, String)> = s.active_comp().unwrap().markers.iter().map(|m| (m.time, m.comment.clone())).collect();
    assert_eq!(m, [(t(3.0), "Scene 2".to_string()), (t(8.0), "Scene 3".to_string())]);
    assert_eq!(layers(&s).len(), 2);
    assert_eq!(s.history.undo.len(), steps + 1);

    // A changed sequence is analysed again (the stored scores were for the old one).
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("clip.move", json!({"layers": [v.0], "delta": 1.0})).unwrap();
    let p = s.execute("edit.autoClipPreview", json!({})).unwrap();
    assert_eq!(p["analysed"], false);
    let r = s.execute("edit.autoClip", json!({"wait": true})).unwrap();
    assert_eq!(secs(&r["cuts"]), [4.0, 9.0], "the clip now starts at 1 s");
}

#[test]
fn auto_clip_in_a_classic_comp_splits_or_marks_the_layer() {
    let mut s = session("comp");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let cid = s.active_comp_id().unwrap();
    let lid = s.execute("layer.addItem", json!({"item": mp4})).unwrap()["layer"].as_u64().unwrap();
    // Nothing selected and no `layer`: an error, not a guess.
    s.execute("layer.select", json!({"layers": []})).unwrap();
    assert!(s.execute("edit.autoClip", json!({"wait": true})).is_err());
    let steps = s.history.undo.len();
    let r = s.execute("edit.autoClip", json!({"layer": lid, "wait": true})).unwrap();
    assert_eq!(secs(&r["cuts"]), [3.0, 8.0]);
    let comp = s.project.comp(cid).unwrap();
    let mut spans: Vec<(Tick, Tick)> = comp.layers.iter().map(|l| (l.in_point, l.out_point)).collect();
    spans.sort();
    assert_eq!(spans, [(t(0.0), t(3.0)), (t(3.0), t(8.0)), (t(8.0), t(10.0))]);
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layers.len(), 1);
    // Markers: on the layer (Scene Edit Detection's markers), from the stored analysis.
    let r = s.execute("edit.autoClip", json!({"layer": lid, "apply": "markers"})).unwrap();
    assert_eq!(secs(&r["cuts"]), [3.0, 8.0]);
    let l = &s.project.comp(cid).unwrap().layers[0];
    assert_eq!(l.markers.iter().map(|m| m.time).collect::<Vec<_>>(), [t(3.0), t(8.0)]);
    assert_eq!(s.history.undo.len(), steps + 1);
}

/// A stand-in for the ML worker's classifier: a cut where the mean colour jumps.
struct FakeAnalyser;
impl effectcraft_render::ai::FrameAnalyser for FakeAnalyser {
    fn cut_scores(&self, _model: Option<&str>, frames: &[Image], progress: &dyn Fn(usize, usize) -> bool) -> Result<Vec<f32>, String> {
        let mean = |i: &Image| i.data.iter().map(|p| p[0] + p[1] * 2.0 + p[2] * 4.0).sum::<f32>() / i.data.len().max(1) as f32;
        let _ = progress(frames.len(), frames.len());
        Ok(frames.windows(2).map(|w| if (mean(&w[0]) - mean(&w[1])).abs() > 0.4 { 0.97 } else { 0.02 }).collect())
    }
    fn motion_dedup(&self, _model: Option<&str>, _frames: &[Image], _threshold: f32) -> Result<(Vec<usize>, Vec<f32>), String> {
        Err("not here".into())
    }
}

/// The frame analyser slot is process-wide: tests that install one take turns.
pub(crate) fn analyser_slot() -> std::sync::MutexGuard<'static, ()> {
    static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
    M.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn auto_clip_model_method_uses_the_installed_analyser() {
    let _slot = analyser_slot();
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots-model-method.mp4");
    s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0})).unwrap();
    // Without an analyser the accurate method explains what it needs.
    effectcraft_render::ai::set_analyser(None);
    let e = s.execute("edit.autoClip", json!({"method": "model", "wait": true})).unwrap_err().to_string();
    assert!(e.contains("AI runtime"), "{e}");
    effectcraft_render::ai::set_analyser(Some(Arc::new(FakeAnalyser)));
    s.execute("edit.autoClipAnalyze", json!({"method": "model", "wait": true})).unwrap();
    let p = s.execute("edit.autoClipPreview", json!({"method": "model"})).unwrap();
    assert_eq!(p["sensitivity"], 75.0, "the model method's default");
    let times = secs(&Value::Array(p["cuts"].as_array().unwrap().iter().map(|c| c["time"].clone()).collect()));
    assert_eq!(times, [3.0, 8.0], "{p}");
    // The fast analysis of the same sequence is separate.
    assert_eq!(s.execute("edit.autoClipPreview", json!({})).unwrap()["analysed"], false);
    let r = s.execute("edit.autoClip", json!({"method": "model", "apply": "markers"})).unwrap();
    assert_eq!(secs(&r["cuts"]), [3.0, 8.0]);
    effectcraft_render::ai::set_analyser(None);
}

// Cuts inside a transition, on a sped-up clip, and an analysis that
// finishes after the sequence changed.

fn add(s: &mut Session, item: u64, lane: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

fn toasts(s: &mut Session) -> Vec<String> {
    s.drain_events().into_iter().filter_map(|e| if let effectcraft_engine::Event::Toast { message, .. } = e { Some(message) } else { None }).collect()
}

/// Hollistic: Split Scenes (the clip menu and the Edit toolbar): analysis and the split in one
/// click, one undo step, "N cuts · Undo"; the second time the stored analysis is used at once.
#[test]
fn split_scenes_analyses_splits_in_one_step_and_says_how_many_cuts() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let v = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.select", json!({"layers": [v.0]})).unwrap();
    let steps = s.history.undo.len();
    toasts(&mut s);
    let r = s.execute("edit.splitScenes", json!({"wait": true})).unwrap();
    assert_eq!(secs(&r["cuts"]), [3.0, 8.0]);
    assert_eq!(r["made"], 2);
    assert_eq!(s.history.undo.len(), steps + 1);
    assert_eq!(s.history.undo.last().unwrap().0, "Split Scenes");
    assert!(toasts(&mut s).iter().any(|t| t == "2 cuts · Undo"));
    let picture: Vec<(Tick, Tick)> = layers(&s).iter().filter(|l| l.switches.video).map(|l| (l.in_point, l.out_point)).collect();
    assert_eq!(picture, [(t(0.0), t(3.0)), (t(3.0), t(8.0)), (t(8.0), t(10.0))]);
    // One undo puts the clip back whole.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layers(&s).len(), 1, "one clip, picture and sound");
    // Analysed already: no job, the same cuts and the same note.
    let r = s.execute("edit.splitScenes", json!({"layers": [v.0]})).unwrap();
    assert_eq!(r["made"], 2);
    assert!(s.jobs().iter().all(|j| j.kind != "autoClip" || !j.running));
    assert!(toasts(&mut s).iter().any(|t| t == "2 cuts · Undo"));
    assert_eq!(auto_clip::split_toast(1), "1 cut · Undo");
    assert_eq!(auto_clip::split_toast(0), "Split Scenes found no scene change in these clips");
}

/// Hollistic: Split Scenes cuts a sequence's clips; in a classic comp it says so.
#[test]
fn split_scenes_needs_a_sequence() {
    let mut s = session("comp");
    let e = s.execute("edit.splitScenes", json!({})).unwrap_err();
    assert!(e.to_string().contains("Edit view"), "{e}");
}

fn span_of(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = s.active_comp().unwrap().layer(id).unwrap();
    (l.in_point, l.out_point)
}

#[test]
fn auto_clip_leaves_a_transition_whole() {
    use effectcraft_engine::commands::auto_clip::ApplyAs;
    let mut s = session("sequence");
    s.execute("comp.settings", json!({"duration": 30})).unwrap();
    let mp4 = import(&mut s, "/m/shots.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(span_of(&s, a), (t(0.0), t(10.0)));
    assert_eq!(span_of(&s, b), (t(9.0), t(19.0)));
    let cid = s.active_comp_id().unwrap();
    // A cut inside the dissolve (and one on each of its edges) leaves both clips and the
    // transition as they were; a cut later in b splits it.
    let r = auto_clip::apply(&mut s, cid, None, ApplyAs::Split, &[t(9.0), t(9.5), t(10.0), t(15.0)], None, false).unwrap();
    assert_eq!(r["split"], 1, "{r}");
    assert_eq!(span_of(&s, a), (t(0.0), t(10.0)));
    assert_eq!(span_of(&s, b), (t(9.0), t(15.0)));
    assert!(s.active_comp().unwrap().layer(b).unwrap().clip.as_ref().unwrap().transition_in.is_some(), "the dissolve stays");
    assert_eq!(s.active_comp().unwrap().layers.len(), 3);
}

#[test]
fn auto_clip_cuts_a_sped_up_clip_where_its_shots_change() {
    let mut s = session("sequence");
    s.execute("comp.settings", json!({"duration": 30})).unwrap();
    let mp4 = import(&mut s, "/m/shots.mp4");
    let v = add(&mut s, mp4, 0, 0.0);
    // Half speed: the source's cuts at 3 s and 8 s play at 6 s and 16 s.
    s.execute("layer.timeStretch", json!({"layers": [v.0], "percent": 200.0})).unwrap();
    assert_eq!(span_of(&s, v), (t(0.0), t(20.0)));
    let before = s.active_comp().unwrap().layer(v).unwrap().clone();
    let r = s.execute("edit.autoClip", json!({"wait": true})).unwrap();
    assert_eq!(secs(&r["cuts"]), [6.0, 16.0], "{r}");
    let comp = s.active_comp().unwrap();
    let mut pieces: Vec<&Layer> = comp.layers.iter().collect();
    pieces.sort_by_key(|l| l.in_point);
    assert_eq!(pieces.iter().map(|l| (l.in_point, l.out_point)).collect::<Vec<_>>(), [(t(0.0), t(6.0)), (t(6.0), t(16.0)), (t(16.0), t(20.0))]);
    // Every piece shows the same source frames as before.
    for l in pieces {
        for at in [l.in_point, l.out_point - Tick(1)] {
            assert_eq!(l.layer_time(at), before.layer_time(at));
        }
    }
}

#[test]
fn a_background_auto_clip_is_not_applied_to_a_sequence_edited_meanwhile() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let v = add(&mut s, mp4, 0, 0.0);
    let r = s.execute("edit.autoClip", json!({})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    // Moved while the analysis runs: its cut times (3 s, 8 s) are the old picture's.
    s.execute("clip.move", json!({"layers": [v.0], "delta": 1.0})).unwrap();
    s.wait_jobs();
    let rec = s.job_log.last().unwrap();
    assert_eq!(rec.status, "failed", "{rec:?}");
    assert!(rec.message.contains("changed"), "{rec:?}");
    assert_eq!(s.active_comp().unwrap().layers.len(), 1, "nothing split");
    assert_eq!(span_of(&s, v), (t(1.0), t(11.0)));
}

#[test]
fn each_scene_change_model_has_its_own_analysis() {
    let _slot = analyser_slot();
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    add(&mut s, mp4, 0, 0.0);
    effectcraft_render::ai::set_analyser(Some(Arc::new(FakeAnalyser)));
    s.execute("edit.autoClipAnalyze", json!({"method": "model", "model": "maxxvit", "wait": true})).unwrap();
    assert_eq!(s.execute("edit.autoClipPreview", json!({"method": "model", "model": "maxxvit"})).unwrap()["analysed"], true);
    assert_eq!(s.execute("edit.autoClipPreview", json!({"method": "model", "model": "other"})).unwrap()["analysed"], false);
    effectcraft_render::ai::set_analyser(None);
}

/// Auto Clip cuts picture clips and the sound linked to them; music and other sound
/// with no picture stay whole (cutting it at every scene change only makes pieces), unless
/// `unlinkedAudio` asks for it.
#[test]
fn auto_clip_leaves_unlinked_sound_whole() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let wav = import(&mut s, "/m/music.wav");
    let v = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.detachAudio", json!({"layers": [v.0], "keepLink": true})).unwrap();
    let music = add(&mut s, wav, 1, 0.0);
    assert!(
        !s.active_comp().unwrap().layer(music).unwrap().switches.video || s.active_comp().unwrap().layer(music).unwrap().clip.as_ref().unwrap().video.is_none()
    );
    assert_eq!(s.active_comp().unwrap().layers.len(), 3);
    let r = s.execute("edit.autoClip", json!({"wait": true})).unwrap();
    assert_eq!(r["split"], 4, "picture and its sound, twice: {r}");
    assert_eq!(r["skipped"], json!([]));
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.layers.len(), 7, "the music is one clip");
    assert_eq!(span_of(&s, music), (t(0.0), t(10.0)));
    // The option cuts it too.
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("edit.autoClip", json!({"unlinkedAudio": true, "wait": true})).unwrap();
    assert_eq!(r["split"], 6, "{r}");
    assert_eq!(s.active_comp().unwrap().layers.len(), 9);
}

/// A picture clip whose linked sound is on a locked track is not cut alone (it would
/// lose sync): the pair is left whole and reported; unlocked pairs are cut as before.
#[test]
fn auto_clip_skips_a_pair_with_a_locked_half_and_says_so() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 0.0);
    s.execute("clip.detachAudio", json!({"layers": [a.0, b.0], "keepLink": true})).unwrap();
    // `a`'s sound is on a locked track.
    let cid = s.active_comp_id().unwrap();
    let a_link = link(s.active_comp().unwrap().layer(a).unwrap());
    let a_sound = s.active_comp().unwrap().layers.iter().find(|l| !l.switches.video && link(l) == a_link).map(|l| l.id).unwrap();
    s.edit("lock", None, |p, _| {
        effectcraft_engine::test_support::layer_mut(p, cid, a_sound)?.switches.locked = true;
        Ok(())
    })
    .unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 4);
    let r = s.execute("edit.autoClip", json!({"wait": true})).unwrap();
    assert_eq!(r["split"], 4, "only b's picture and sound, twice: {r}");
    let skipped = r["skipped"].as_array().unwrap();
    assert_eq!(skipped.len(), 2, "one report per cut: {r}");
    assert!(skipped[0]["layers"].as_array().unwrap().iter().any(|x| x.as_u64() == Some(a.0)), "{r}");
    assert_eq!(span_of(&s, a), (t(0.0), t(10.0)), "a's picture is whole");
    assert_eq!(span_of(&s, a_sound), (t(0.0), t(10.0)), "and its sound");
    assert_eq!(s.active_comp().unwrap().layers.len(), 8);
}

/// A locked *picture* with unlocked sound is left whole too (reported once per
/// cut), also when the clips are named in `layers` (the link expansion brings the locked half in).
#[test]
fn auto_clip_skips_a_pair_with_a_locked_picture_even_when_named() {
    let mut s = session("sequence");
    let mp4 = import(&mut s, "/m/shots.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("lock", None, |p, _| {
        effectcraft_engine::test_support::layer_mut(p, cid, a)?.switches.locked = true;
        Ok(())
    })
    .unwrap();
    for params in [json!({"wait": true}), json!({"layers": [a.0], "wait": true})] {
        let r = s.execute("edit.autoClip", params).unwrap();
        assert_eq!(r["split"], 0, "{r}");
        assert_eq!(r["skipped"].as_array().map(Vec::len), Some(2), "one report per cut: {r}");
        assert_eq!(span_of(&s, a), (t(0.0), t(10.0)));
        assert_eq!(s.active_comp().unwrap().layers.len(), 2);
    }
}
