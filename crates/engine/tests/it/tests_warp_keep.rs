//! A Warp Stabilizer keeps its analysis: opening the project (which resolves the
//! footage path) and the next edit, a move of the clip, Undo after an edit made while a
//! background analysis ran, and an export started while an analysis is still queued. Synthetic
//! shaky footage (a textured frame under a jittering pan), small enough to analyse in a second.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_effects::warp_stab::{ANALYSIS, ANALYSIS_KEY};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::render_queue::OutputFormat;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Project, Uid, build};
use effectcraft_raster::Image;
use effectcraft_render::{FootageSource, RenderOpts};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

const W: u32 = 160;
const H: u32 = 120;
const FPS: u32 = 25;

fn texture(x: f64, y: f64) -> f32 {
    let mut v = 0.0f64;
    let mut s: u32 = 0x9e37_79b9;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s % 10_000) as f64 / 10_000.0
    };
    for _ in 0..6 {
        let ang = rnd() * std::f64::consts::TAU;
        let period = 9.0 + rnd() * 25.0;
        let phase = rnd() * std::f64::consts::TAU;
        let k = std::f64::consts::TAU / period;
        v += (k * (x * ang.cos() + y * ang.sin()) + phase).sin() * (0.4 + rnd()) * 0.1;
    }
    (0.5 + v).clamp(0.0, 1.0) as f32
}

/// Source frame `f`: a slow pan plus jitter.
fn shaky(f: u32) -> Image {
    let c = [0.8 * f as f64 + ((f * 7919) % 9) as f64 - 4.0, 0.4 * f as f64 + ((f * 104_729) % 7) as f64 - 3.0];
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let v = texture(x as f64 + 0.5 + c[0], y as f64 + 0.5 + c[1]);
            img.set(x, y, [v, v * 0.9, v * 0.8, 1.0]);
        }
    }
    img
}

/// The footage, by source frame, whatever its path (cached).
#[derive(Default)]
struct Shaky(Mutex<HashMap<u32, Arc<Image>>>);

impl FootageSource for Shaky {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let f = (t.seconds() * FPS as f64).round().max(0.0) as u32;
        let mut c = self.0.lock().unwrap();
        Some(c.entry(f).or_insert_with(|| Arc::new(shaky(f))).clone())
    }
}

/// A 2 s comp with a 1 s clip of 2 s footage at `path` (as an agent imports it: relative) and a
/// Warp Stabilizer on it, not analysed yet. (Hollistic (warp reuse): the footage is longer than the
/// clip so a trim can lengthen it: a shorter trim keeps the analysis.)
fn setup(path: &str) -> (Session, ItemId, LayerId, Uid) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Shot", "width": W, "height": H, "frameRate": FPS, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let clip = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: W,
                height: H,
                pixel_aspect: 1.0,
                frame_rate: FrameRate::new(FPS as i64, 1),
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let mut l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (W, H), None);
            l.out_point = Tick::from_seconds_f64(1.0);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Shaky::default());
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    let fx = s.execute("effect.apply", json!({"effect": "Warp Stabilizer"})).unwrap()["effects"][0].as_u64().unwrap();
    (s, cid, clip, fx)
}

fn analysed(s: &mut Session, clip: LayerId, fx: Uid) -> bool {
    s.execute("warp.status", json!({"layer": clip.0, "effect": fx})).unwrap()["analyzed"] == true
}

fn pending(s: &mut Session, clip: LayerId, fx: Uid) -> bool {
    s.execute("warp.status", json!({"layer": clip.0, "effect": fx})).unwrap()["pending"] == true
}

/// Run queued analyses in the background, as the app does each frame, until none is left.
fn settle(s: &mut Session) {
    let t0 = std::time::Instant::now();
    s.poll_warp(true);
    while s.warp_job.is_some() || !s.warp_pending.is_empty() {
        assert!(t0.elapsed().as_secs() < 120, "the analysis never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_warp(true);
    }
}

fn group_str(p: &Project, cid: ItemId, clip: LayerId, fx: Uid, m: &str) -> String {
    match p.comp(cid).and_then(|c| c.layer(clip)).and_then(|l| l.props.find_group(fx)).and_then(|g| g.get(m)).map(|p| &p.value) {
        Some(KV::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn out_point(s: &Session, cid: ItemId, clip: LayerId) -> Tick {
    s.project.comp(cid).unwrap().layer(clip).unwrap().out_point
}

/// A fresh folder for a test's project file.
fn dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join("effectcraft-2440").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Item 1 (a): a relative / forward-slash footage path, analysed, saved and opened again: the path
/// is resolved on open, and the next edit (Add to Render Queue) keeps the analysis.
#[test]
fn an_opened_project_keeps_its_analysis_after_the_next_edit() {
    for (n, path) in ["clip.mov", "media/clip.mov"].into_iter().enumerate() {
        let (mut s, cid, clip, fx) = setup(path);
        s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
        assert!(analysed(&mut s, clip, fx));
        let file = dir(&format!("open-{n}")).join("film.ecproj");
        let file = file.to_string_lossy().into_owned();
        s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
        s.execute_checked("file.open", json!({"path": file})).unwrap();
        let resolved = match &s.project.item(s.project.comp(cid).unwrap().layer(clip).unwrap().source.item().unwrap()).unwrap().kind {
            ItemKind::Footage(f) => f.path.clone(),
            _ => unreachable!(),
        };
        assert_ne!(resolved, path, "file.open resolves the stored path");
        assert!(analysed(&mut s, clip, fx), "{path}: analysed as opened");
        s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
        assert!(analysed(&mut s, clip, fx), "{path}: still analysed after the next edit");
        assert!(!pending(&mut s, clip, fx), "{path}: nothing queued");
    }
}

/// Store `key` as the analysis key, as a project file would carry it (no edit: an edit would check it).
fn set_key(s: &mut Session, cid: ItemId, clip: LayerId, fx: Uid, key: &str) {
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
    g.get_mut(ANALYSIS_KEY).unwrap().value = KV::Str(key.into());
}

/// Item 1 (b): a project saved by an older build (its key is the older signature of the footage
/// item as stored) opens analysed and stays so after the next edit.
#[test]
fn a_key_made_by_an_older_build_is_migrated_on_open() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    // The older key: the whole footage item and the comp-time timing.
    let old = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::warp::signature(&s.project, cid, l)
    };
    set_key(&mut s, cid, clip, fx, &old);
    assert!(!group_str(&s.project, cid, clip, fx, ANALYSIS).is_empty(), "the analysis is still stored");
    let file = dir("older").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(analysed(&mut s, clip, fx), "the older key was migrated");
    assert!(!pending(&mut s, clip, fx));
    // A key that never matched (made from other frames) is not taken for one.
    set_key(&mut s, cid, clip, fx, "0123456789abcdef");
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(!analysed(&mut s, clip, fx), "a stale key is cleared by the next edit, as before");
    assert!(pending(&mut s, clip, fx));
}

/// Item 2: moving the clip (its frames stay the same) keeps the analysis; a trim that shows new
/// frames clears it (Hollistic (warp reuse): a shorter one cuts it, `tests_warp_reuse`).
#[test]
fn a_move_keeps_the_analysis_and_a_trim_clears_it() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let before = group_str(&s.project, cid, clip, fx, ANALYSIS);
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "delta": 0.4})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layer(clip).unwrap().start_time, Tick::from_seconds_f64(0.4));
    assert!(analysed(&mut s, clip, fx), "a move keeps the analysis");
    assert!(!pending(&mut s, clip, fx));
    assert_eq!(group_str(&s.project, cid, clip, fx, ANALYSIS), before);
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.2})).unwrap();
    assert!(analysed(&mut s, clip, fx), "a shorter trim keeps what is still shown");
    assert!(!pending(&mut s, clip, fx));
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.6})).unwrap();
    assert!(!analysed(&mut s, clip, fx), "a longer trim clears it");
    assert!(pending(&mut s, clip, fx), "and queues it again");
}

/// Item 3: a background analysis is no undo step: Undo after a trim that was re-analysed undoes
/// the trim and brings the old analysis back.
#[test]
fn undo_after_a_reanalysed_trim_undoes_the_trim() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let first = group_str(&s.project, cid, clip, fx, ANALYSIS);
    let out = out_point(&s, cid, clip);
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.2})).unwrap();
    assert!(!analysed(&mut s, clip, fx));
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx), "re-analysed in the background");
    assert_ne!(group_str(&s.project, cid, clip, fx, ANALYSIS), first);
    assert!(s.is_dirty(), "a landed analysis leaves the project modified");
    assert!(s.undo());
    assert_eq!(out_point(&s, cid, clip), out, "the trim is undone");
    assert_eq!(group_str(&s.project, cid, clip, fx, ANALYSIS), first, "with the analysis it had");
    assert!(analysed(&mut s, clip, fx));
    assert!(s.redo());
    assert_eq!(out_point(&s, cid, clip), Tick::from_seconds_f64(1.2));
    assert!(analysed(&mut s, clip, fx), "redo brings the trim back analysed");
}

/// Item 3: edit A clears the analysis, edit B follows while it is re-analysed; once it lands,
/// Undo undoes B and the state after A is analysed (the result was patched into it).
#[test]
fn undo_of_an_edit_made_during_the_analysis_keeps_the_result() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.2})).unwrap();
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "transform/opacity", "value": 50})).unwrap();
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
    assert!(s.undo());
    assert_eq!(out_point(&s, cid, clip), Tick::from_seconds_f64(1.2), "B is undone, not A");
    assert!(analysed(&mut s, clip, fx), "the state after A has the analysis");
    assert!(!pending(&mut s, clip, fx));
}

/// Item 3: Undo to a state whose analysis never ran (two trims before it started) queues it again.
#[test]
fn undo_to_a_state_never_analysed_queues_it() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.2})).unwrap();
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.4})).unwrap();
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
    assert!(s.undo());
    assert_eq!(out_point(&s, cid, clip), Tick::from_seconds_f64(1.2), "the second trim is undone");
    assert!(!analysed(&mut s, clip, fx));
    assert!(pending(&mut s, clip, fx), "queued again");
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
}

/// Keeps a copy of the project each export renders.
#[derive(Default)]
struct Capture(Mutex<Vec<Project>>);

impl Exporter for Capture {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        self.0.lock().unwrap().push(job.project.clone());
        progress(1, 1);
        Ok(ExportResult { path: job.path.to_string(), frames: 1, ..Default::default() })
    }
}

/// Item 4: `file.open`, `renderQueue.add`, `renderQueue.render` with the
/// analysis still queued: the export runs it first and renders the stabilised frames, equal to
/// `render.frame`'s.
#[test]
fn an_export_runs_a_queued_analysis_first() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    assert!(pending(&mut s, clip, fx), "applying queues an analysis");
    let file = dir("export").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    s.footage = Arc::new(Shaky::default());
    let cap = Arc::new(Capture::default());
    s.exporter = Some(cap.clone());
    let out = dir("export").join("film.png").to_string_lossy().into_owned();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": out})).unwrap();
    let r = s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    // (the synthetic clip's file isn't on disk: "Done with warnings", naming it as missing)
    assert!(r["items"][0]["statusLabel"].as_str().is_some_and(|l| l.starts_with("Done")), "{r}");
    let exported = cap.0.lock().unwrap().pop().expect("exported");
    assert!(!group_str(&exported, cid, clip, fx, ANALYSIS).is_empty(), "the export rendered the analysed effect");
    assert!(analysed(&mut s, clip, fx), "the session has the analysis too");
    // A frame of the stabilised span, as exported and as `render.frame` renders it.
    let t = Tick::from_seconds_f64(0.48);
    let mut e = Session { footage: s.footage.clone(), ..Default::default() };
    e.replace_project(exported, None);
    let a = e.render(cid, t, RenderOpts::default());
    let b = s.render(cid, t, RenderOpts::default());
    assert_eq!(a.data, b.data);
    let plain = shaky(12);
    assert_ne!(a.data, plain.data, "stabilised, not the source");
}

/// A second footage item like the clip's (same size, rate and length) at `path`.
fn twin(s: &mut Session, path: &str) -> ItemId {
    s.edit("twin", None, |p, _| {
        let f = Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::new(FPS as i64, 1),
            duration: Tick::from_seconds_f64(1.0),
            has_video: true,
            ..Default::default()
        };
        Ok(p.add_item("twin", Label::Aqua, None, ItemKind::Footage(f)))
    })
    .unwrap()
}

fn set_path(s: &mut Session, item: ItemId, path: &str) {
    s.edit("path", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.items.get_mut(&item).map(|i| &mut i.kind) {
            f.path = path.into();
        }
        Ok(())
    })
    .unwrap();
}

/// Other frames of the same size and length are other frames: Replace Source with
/// another item, or the item's file replaced by another file, clears the analysis; the same file
/// found in another folder (a relink) keeps it.
#[test]
fn another_source_of_the_same_size_clears_the_analysis() {
    let (mut s, cid, clip, fx) = setup("media/clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let item = s.project.comp(cid).unwrap().layer(clip).unwrap().source.item().unwrap();
    set_path(&mut s, item, "D:/moved/CLIP.mov");
    assert!(analysed(&mut s, clip, fx), "a relinked file keeps it");
    set_path(&mut s, item, "D:/moved/take2.mov");
    assert!(!analysed(&mut s, clip, fx), "another file clears it");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let other = twin(&mut s, "D:/moved/take2.mov");
    s.execute_checked("layer.replaceSource", json!({"layers": [clip.0], "item": other.0})).unwrap();
    assert!(!analysed(&mut s, clip, fx), "another item clears it");
    assert!(pending(&mut s, clip, fx));
}

/// Import Project renumbers the items, layers and effects: the analysis stays.
#[test]
fn an_imported_project_keeps_its_analysis() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let file = dir("import").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    let (mut t, ..) = setup("other.mov");
    let r = t.execute_checked("file.importProject", json!({"path": file})).unwrap();
    let ncid = ItemId(r["comps"][0]["id"].as_u64().unwrap());
    let base = ncid.0 - cid.0;
    let (nclip, nfx) = (LayerId(clip.0 + base), fx + base);
    assert!(t.project.comp(ncid).unwrap().layer(nclip).is_some(), "ids offset by {base}");
    t.execute_checked("renderQueue.add", json!({"comp": ncid.0})).unwrap();
    let st = t.execute_checked("warp.status", json!({"comp": ncid.0, "layer": nclip.0, "effect": nfx})).unwrap();
    assert_eq!(st["analyzed"], true, "imported analysed, kept by the next edit: {st}");
    assert_eq!(st["pending"], false);
}

/// Undo queues only what the step left unanalysed: an analysis the user cancelled
/// (or one that failed) isn't started by an unrelated Undo.
#[test]
fn undo_does_not_restart_a_cancelled_analysis() {
    let (mut s, _, clip, fx) = setup("clip.mov");
    s.warp_pending.clear(); // as Cancel leaves it: unanalysed, not queued
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "transform/opacity", "value": 50})).unwrap();
    assert!(!pending(&mut s, clip, fx));
    assert!(s.undo());
    assert!(!pending(&mut s, clip, fx), "the Undo started nothing");
    assert!(s.redo());
    assert!(!pending(&mut s, clip, fx), "nor the Redo");
}

// ------------------------------------------------------------------------------------------
// The other analyses keep their keys too.

/// A Roto Brush stroke on the clip of [`setup`]: its instance, nothing queued, and `tracked` stored
/// as its saved tracking (as a Propagate with a tracker leaves it; no edit).
fn roto_on(s: &mut Session, cid: ItemId, clip: LayerId, tracked: &str) -> Uid {
    use effectcraft_effects::roto::TRACKED;
    s.execute_checked("roto.stroke", json!({"layer": clip.0, "frame": 0, "points": [[80, 60], [84, 62]], "radius": 6})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
    let uid = l
        .effects()
        .unwrap()
        .groups()
        .find(|g| matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::roto::ID))
        .unwrap()
        .uid;
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(TRACKED).unwrap().value = KV::Str(tracked.into());
    s.roto_pending.clear();
    uid
}

/// Item 1: a Roto Brush on footage with a relative path keeps its Input Key and saved tracking
/// through save, `file.open` (which resolves the path), the next edit and a move; a trim still
/// changes the key and drops the tracking.
#[test]
fn roto_brush_keeps_its_tracking_after_open_and_a_move() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED};
    for (n, path) in ["clip.mov", "media/clip.mov"].into_iter().enumerate() {
        let (mut s, cid, clip, _) = setup(path);
        let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
        let key = group_str(&s.project, cid, clip, uid, INPUT_KEY);
        assert!(!key.is_empty(), "the stroke keyed the instance");
        let file = dir(&format!("roto-open-{n}")).join("film.ecproj").to_string_lossy().into_owned();
        s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
        s.execute_checked("file.open", json!({"path": file})).unwrap();
        s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
        assert_eq!(group_str(&s.project, cid, clip, uid, INPUT_KEY), key, "{path}: the Input Key stays after the next edit");
        assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}", "{path}: the tracking stays");
        assert!(s.roto_pending.is_empty(), "{path}: nothing is propagated again");
        s.execute_checked("layer.timing", json!({"layers": [clip.0], "delta": 0.4})).unwrap();
        assert_eq!(group_str(&s.project, cid, clip, uid, INPUT_KEY), key, "{path}: a move keeps the key");
        assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}");
        assert!(s.roto_pending.is_empty());
        s.execute_checked("layer.timing", json!({"layers": [clip.0], "out": 1.2})).unwrap();
        assert_ne!(group_str(&s.project, cid, clip, uid, INPUT_KEY), key, "{path}: a trim changes the frames");
        assert!(group_str(&s.project, cid, clip, uid, TRACKED).is_empty(), "and drops the tracking");
        assert!(!s.roto_pending.is_empty(), "and propagates again");
    }
}

/// Item 1: a Roto Brush keyed by an older build (the older Input Key of the footage path as
/// stored) is migrated on open: its seed stays (so its tracking applies) and the next edit and a
/// move keep it. A key that never held stays one that the next edit replaces.
#[test]
fn a_roto_key_made_by_an_older_build_is_migrated_on_open() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED, input_seed};
    let (mut s, cid, clip, _) = setup("clip.mov");
    let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
    let old = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::roto::input_key(&s.project, cid, l, uid)
    };
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(INPUT_KEY).unwrap().value = KV::Str(old.clone());
    let file = dir("roto-older").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    let opened = group_str(&s.project, cid, clip, uid, INPUT_KEY);
    assert_eq!(input_seed(&opened), old, "migrated with its seed: {opened}");
    assert!(!s.is_dirty(), "opening is no change");
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "delta": 0.4})).unwrap();
    assert_eq!(group_str(&s.project, cid, clip, uid, INPUT_KEY), opened);
    assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}");
    assert!(s.roto_pending.is_empty());
    // A key that never held is not taken for one.
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(INPUT_KEY).unwrap().value = KV::Str("0123456789abcdef".into());
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(group_str(&s.project, cid, clip, uid, TRACKED).is_empty(), "a stale key drops the tracking, as before");
    assert!(!s.roto_pending.is_empty());
}

/// Item 1: an older-form key that held is kept through a move made in the session (no open): it
/// names the moved frames after a `~`, with its seed.
#[test]
fn an_older_roto_key_survives_a_move_in_the_session() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED, input_seed};
    let (mut s, cid, clip, _) = setup("clip.mov");
    let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
    let old = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::roto::input_key(&s.project, cid, l, uid)
    };
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(INPUT_KEY).unwrap().value = KV::Str(old.clone());
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "delta": 0.4})).unwrap();
    let k = group_str(&s.project, cid, clip, uid, INPUT_KEY);
    assert_eq!(input_seed(&k), old, "{k}");
    assert_ne!(k, old);
    assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}");
    assert!(s.roto_pending.is_empty());
}

/// The clip of [`setup`] analysed, then given the analysis key an older build stored (the older
/// signature), as a project or template saved by that build carries it.
fn analysed_with_an_older_key(s: &mut Session, cid: ItemId, clip: LayerId, fx: Uid) {
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let old = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::warp::signature(&s.project, cid, l)
    };
    set_key(s, cid, clip, fx, &old);
}

/// Item 2: New Project from Template (a user template saved by an older build) keeps the Warp
/// Stabilizer's analysis through the next edit.
#[test]
fn a_template_with_an_older_key_keeps_its_analysis() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.config = Some(Arc::new(effectcraft_engine::config::MemoryConfig::default()));
    analysed_with_an_older_key(&mut s, cid, clip, fx);
    let id = s.execute_checked("templates.saveAs", json!({"name": "Older"})).unwrap()["id"].as_str().unwrap().to_string();
    s.execute_checked("file.newProject", json!({})).unwrap();
    s.execute_checked("templates.create", json!({"id": id})).unwrap();
    assert!(s.project.comp(cid).and_then(|c| c.layer(clip)).is_some(), "the template's ids");
    assert!(analysed(&mut s, clip, fx), "made analysed");
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(analysed(&mut s, clip, fx), "still analysed after the next edit");
    assert!(!pending(&mut s, clip, fx));
}

/// Item 2: Settings ▸ New Project Loads Template with a project saved by an older build keeps the
/// Warp Stabilizer's analysis through the next edit (desktop session restore is `file.open`).
#[test]
fn a_new_project_template_with_an_older_key_keeps_its_analysis() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    analysed_with_an_older_key(&mut s, cid, clip, fx);
    let file = dir("new-project-template").join("template.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.prefs.project.use_template = true;
    s.prefs.project.template_path = file;
    s.execute_checked("file.newProject", json!({})).unwrap();
    assert!(s.path.is_none(), "an untitled project from the template");
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(analysed(&mut s, clip, fx), "still analysed after the next edit");
    assert!(!pending(&mut s, clip, fx));
}

/// [`Shaky`] footage that counts the frames read, each read taking `delay` (so an analysis is
/// still running when the next command comes).
#[derive(Default)]
struct Counted {
    inner: Shaky,
    reads: std::sync::atomic::AtomicUsize,
    delay_ms: u64,
}

impl FootageSource for Counted {
    fn frame(&self, id: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
        self.inner.frame(id, f, t)
    }
}

/// Item 3: an export started while the background analysis of the same Warp Stabilizer runs
/// waits for it and renders its result: the clip's frames are read for one analysis, not two.
#[test]
fn an_export_waits_for_the_background_analysis_of_the_same_effect() {
    // One analysis alone: how many frames it reads.
    let (mut s, _, clip, fx) = setup("clip.mov");
    let once = Arc::new(Counted::default());
    s.footage = once.clone();
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let one = once.reads.load(std::sync::atomic::Ordering::Relaxed);
    assert!(one >= 25, "{one}");

    let (mut s, cid, clip, fx) = setup("clip.mov");
    let src = Arc::new(Counted { delay_ms: 15, ..Default::default() });
    s.footage = src.clone();
    s.warp_pending.clear();
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx})).unwrap();
    assert!(s.is_warp_analyzing(), "the analysis runs in the background");
    let cap = Arc::new(Capture::default());
    s.exporter = Some(cap.clone());
    let out = dir("export-waits").join("film.png").to_string_lossy().into_owned();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": out})).unwrap();
    let r = s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    // (the synthetic clip's file isn't on disk: "Done with warnings", naming it as missing)
    assert!(r["items"][0]["statusLabel"].as_str().is_some_and(|l| l.starts_with("Done")), "{r}");
    let exported = cap.0.lock().unwrap().pop().expect("exported");
    let reads = src.reads.load(std::sync::atomic::Ordering::Relaxed);
    assert!(reads < one + one / 2, "one analysis: {reads} frames read (one analysis reads {one})");
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
    let mine = group_str(&exported, cid, clip, fx, ANALYSIS);
    assert!(!mine.is_empty(), "the export rendered the analysed effect");
    assert_eq!(mine, group_str(&s.project, cid, clip, fx, ANALYSIS), "the background analysis's result");
}

/// Item 3: a Warp Stabilizer an export's pre-stage is analysing isn't started in the background
/// too; it stays queued until the export lands its result.
#[test]
fn a_queued_analysis_waits_for_the_export_analysing_it() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    let src = Arc::new(Counted { delay_ms: 15, ..Default::default() });
    s.footage = src.clone();
    assert!(pending(&mut s, clip, fx), "applying queues an analysis");
    let cap = Arc::new(Capture::default());
    s.exporter = Some(cap.clone());
    let out = dir("queued-waits").join("film.png").to_string_lossy().into_owned();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": out})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": false})).unwrap();
    assert!(s.is_rendering(), "the export runs in the background");
    let t0 = std::time::Instant::now();
    // The pre-stage is analysing the effect (its progress shows; as the app polls, a frame later).
    let stage = |s: &Session| s.render_job.as_ref().and_then(|j| j.shared.snapshot().stage).unwrap_or_default();
    while !(stage(&s).starts_with("Analysing Warp Stabilizer") && stage(&s).contains('%')) {
        assert!(t0.elapsed().as_secs() < 60, "the pre-stage never started: {:?}", stage(&s));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut started = false;
    while s.is_rendering() {
        assert!(t0.elapsed().as_secs() < 120, "the export never finished");
        s.poll_warp(true);
        started |= s.warp_job.is_some();
        s.poll_render();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    assert!(!started, "no background analysis ran beside the export's");
    let reads = src.reads.load(std::sync::atomic::Ordering::Relaxed);
    assert!(reads < 38, "one analysis: {reads} frames read (one analysis reads 25)");
    assert!(analysed(&mut s, clip, fx), "the export's analysis landed");
    assert!(!pending(&mut s, clip, fx));
}

/// A second 1 s clip of its own footage item at `path`, above the first, with a Warp Stabilizer
/// (queued, not analysed).
fn second_clip(s: &mut Session, cid: ItemId, path: &str) -> (LayerId, Uid) {
    let clip = s
        .edit("clip 2", None, |p, _| {
            let footage = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: W,
                height: H,
                pixel_aspect: 1.0,
                frame_rate: FrameRate::new(FPS as i64, 1),
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip 2", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let mut l = build::layer(p, &comp, "Clip 2", LayerSource::Footage { item }, (W, H), None);
            l.out_point = Tick::from_seconds_f64(1.0);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    let fx = s.execute("effect.apply", json!({"effect": "Warp Stabilizer"})).unwrap()["effects"][0].as_u64().unwrap();
    (clip, fx)
}

/// Item 3: a Warp Stabilizer the session starts analysing in the background while
/// an export runs (its pre-stage busy with another one) is waited for by the pre-stage when it gets
/// there, not analysed a second time: two effects, two analyses' worth of frames read.
#[test]
fn an_analysis_started_during_an_export_is_waited_for() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    let (clip2, fx2) = second_clip(&mut s, cid, "other.mov");
    let src = Arc::new(Counted { delay_ms: 15, ..Default::default() });
    s.footage = src.clone();
    assert!(pending(&mut s, clip, fx) && pending(&mut s, clip2, fx2), "both queued");
    let cap = Arc::new(Capture::default());
    s.exporter = Some(cap.clone());
    let out = dir("started-during").join("film.png").to_string_lossy().into_owned();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": out})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": false})).unwrap();
    assert!(s.is_rendering(), "the export runs in the background");
    let t0 = std::time::Instant::now();
    let stage = |s: &Session| s.render_job.as_ref().and_then(|j| j.shared.snapshot().stage).unwrap_or_default();
    while !(stage(&s).starts_with("Analysing Warp Stabilizer") && stage(&s).contains('%')) {
        assert!(t0.elapsed().as_secs() < 60, "the pre-stage never started: {:?}", stage(&s));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // As the app polls: the session starts the effect the pre-stage hasn't reached yet.
    let mut started = None;
    while s.is_rendering() {
        assert!(t0.elapsed().as_secs() < 120, "the export never finished");
        s.poll_warp(true);
        started = started.or(s.warp_target());
        s.poll_render();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    settle(&mut s);
    assert!(started.is_some(), "the session analysed the other effect in the background");
    let reads = src.reads.load(std::sync::atomic::Ordering::Relaxed);
    assert!(reads < 63, "two analyses: {reads} frames read (one analysis reads 25)");
    assert!(analysed(&mut s, clip, fx) && analysed(&mut s, clip2, fx2), "both landed");
    assert!(!pending(&mut s, clip, fx) && !pending(&mut s, clip2, fx2));
}

/// Import Project keeps a Roto Brush's saved tracking (and so its frozen mattes):
/// the ids are renumbered, its Input Key keeps its seed and names the renumbered frames.
#[test]
fn an_imported_roto_brush_keeps_its_tracking() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED, input_seed};
    let (mut s, cid, clip, _) = setup("clip.mov");
    let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
    let key = group_str(&s.project, cid, clip, uid, INPUT_KEY);
    let file = dir("roto-import").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    let (mut t, ..) = setup("other.mov");
    let r = t.execute_checked("file.importProject", json!({"path": file})).unwrap();
    let ncid = ItemId(r["comps"][0]["id"].as_u64().unwrap());
    let base = ncid.0 - cid.0;
    let (nclip, nuid) = (LayerId(clip.0 + base), uid + base);
    t.execute_checked("renderQueue.add", json!({"comp": ncid.0})).unwrap();
    let now = group_str(&t.project, ncid, nclip, nuid, INPUT_KEY);
    assert_eq!(input_seed(&now), key, "the seed stays: {now}");
    // (It is queued, as a pasted or duplicated instance is.)
    assert_eq!(group_str(&t.project, ncid, nclip, nuid, TRACKED), "{\"key\":\"saved\"}", "the tracking stays");
}

/// Two Roto Brushes on one layer, keyed by an older build: both are migrated on open
/// and keep their tracking through the next edit (the lower one's frames include the upper one,
/// so it names them as the upper one is after its migration).
#[test]
fn stacked_roto_keys_made_by_an_older_build_are_migrated_on_open() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED, input_seed};
    let (mut s, cid, clip, _) = setup("clip.mov");
    let upper = roto_on(&mut s, cid, clip, "{\"key\":\"upper\"}");
    let lower = s.execute("effect.apply", json!({"comp": cid.0, "layers": [clip.0], "effect": "ec.matte.rotobrush"})).unwrap()["effects"][0].as_u64().unwrap();
    let mut olds = vec![];
    for (uid, tracked) in [(upper, "{\"key\":\"upper\"}"), (lower, "{\"key\":\"lower\"}")] {
        let old = {
            let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
            effectcraft_engine::roto::input_key(&s.project, cid, l, uid)
        };
        let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut(INPUT_KEY).unwrap().value = KV::Str(old.clone());
        g.get_mut(TRACKED).unwrap().value = KV::Str(tracked.into());
        olds.push(old);
    }
    s.roto_pending.clear();
    let file = dir("roto-stacked").join("film.ecproj").to_string_lossy().into_owned();
    s.execute_checked("file.saveAs", json!({"path": file})).unwrap();
    s.execute_checked("file.open", json!({"path": file})).unwrap();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    for ((uid, tracked), old) in [(upper, "{\"key\":\"upper\"}"), (lower, "{\"key\":\"lower\"}")].into_iter().zip(olds) {
        let k = group_str(&s.project, cid, clip, uid, INPUT_KEY);
        assert_eq!(input_seed(&k), old, "{tracked}: {k}");
        assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), tracked);
    }
    assert!(s.roto_pending.is_empty());
}

/// Item 2 with the footage embedded in the template (the default when the file is
/// there): New Project from Template extracts it under another folder, and a Warp Stabilizer's
/// analysis and a Roto Brush's tracking made by this build stay through the next edit.
#[test]
fn a_template_with_embedded_footage_keeps_its_analyses() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED, input_seed};
    let media = dir("template-embedded");
    let clip_file = media.join("clip.mov");
    std::fs::write(&clip_file, b"not really a movie").unwrap();
    let (mut s, cid, clip, fx) = setup(&clip_file.to_string_lossy());
    s.config = Some(Arc::new(effectcraft_engine::config::MemoryConfig::default()));
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    assert!(analysed(&mut s, clip, fx));
    // (Roto Brush below the analysed Warp Stabilizer: its frames are the stabilised ones.)
    let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
    let key = group_str(&s.project, cid, clip, uid, INPUT_KEY);
    let r = s.execute_checked("templates.saveAs", json!({"name": "Embedded"})).unwrap();
    assert_eq!(r["embedded"], 1, "the footage is embedded: {r}");
    let id = r["id"].as_str().unwrap().to_string();
    s.execute_checked("file.newProject", json!({})).unwrap();
    let out = media.join("extracted").to_string_lossy().into_owned();
    s.execute_checked("templates.create", json!({"id": id, "footageDir": out})).unwrap();
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(analysed(&mut s, clip, fx), "the Warp Stabilizer is still analysed");
    assert!(!pending(&mut s, clip, fx));
    let now = group_str(&s.project, cid, clip, uid, INPUT_KEY);
    assert_eq!(input_seed(&now), key, "{now}");
    assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}");
}

// ---------------------------------------------------------------- precomp footage

/// The clip of [`setup`] pre-composed with its attributes left in (the Warp Stabilizer stays on
/// the precomp layer, not analysed yet): the precomp and the footage item inside it.
fn precomposed(path: &str) -> (Session, LayerId, Uid, ItemId, ItemId) {
    let (mut s, _, clip, fx) = setup(path);
    let r = s.execute_checked("layer.precompose", json!({"layers": [clip.0], "mode": "leave"})).unwrap();
    let inner = ItemId(r["comp"].as_u64().unwrap());
    let item = s.project.comp(inner).unwrap().layers[0].source.item().unwrap();
    (s, clip, fx, inner, item)
}

fn edit_footage(s: &mut Session, item: ItemId, f: impl FnOnce(&mut Footage)) {
    s.edit("footage", None, |p, _| {
        if let Some(ItemKind::Footage(ft)) = p.items.get_mut(&item).map(|i| &mut i.kind) {
            f(ft);
        }
        Ok(())
    })
    .unwrap();
}

fn dedup() -> effectcraft_project::DedupMap {
    effectcraft_project::DedupMap { kept: (0..25).step_by(2).collect(), total: 25, method: "ssim".into(), sensitivity: 50.0, ..Default::default() }
}

/// A Warp Stabilizer on a precomp layer follows the precomp's contents
/// in the fork's form: a relink of the footage inside (the same file in another folder) keeps its
/// analysis, as on the layer itself; Remove Duplicate Frames on that footage (a fork field
/// upstream's text left out) and an opacity edit inside clear it.
#[test]
fn a_precomp_analysis_survives_a_relink_inside_and_follows_fork_edits() {
    let (mut s, pre, fx, inner, item) = precomposed("media/clip.mov");
    s.execute_checked("warp.analyze", json!({"layer": pre.0, "effect": fx, "wait": true})).unwrap();
    assert!(analysed(&mut s, pre, fx));
    set_path(&mut s, item, "D:/moved/CLIP.mov");
    assert!(analysed(&mut s, pre, fx), "a relink inside the precomp keeps it");
    assert!(!pending(&mut s, pre, fx));
    edit_footage(&mut s, item, |f| f.dedup = Some(dedup()));
    assert!(!analysed(&mut s, pre, fx), "Remove Duplicate Frames inside the precomp clears it");
    assert!(pending(&mut s, pre, fx));
    s.execute_checked("warp.analyze", json!({"layer": pre.0, "effect": fx, "wait": true})).unwrap();
    assert!(analysed(&mut s, pre, fx));
    let il = s.project.comp(inner).unwrap().layers[0].id;
    s.edit("opacity", None, |p, _| {
        let pr = p.comp_mut(inner).unwrap().layer_mut(il).unwrap().props.prop_mut("transform/opacity").unwrap();
        pr.value = KV::Scalar(50.0);
        Ok(())
    })
    .unwrap();
    assert!(!analysed(&mut s, pre, fx), "an opacity edit inside clears it");
}

/// 9400 final review: keys an upstream build saved hold as they do there, until an edit of a
/// fork field that changes the frames (AI Processing, Remove Duplicate Frames): upstream never
/// wrote a key with them, so such a key doesn't hold for them.
#[test]
fn an_upstream_saved_key_stops_holding_after_a_fork_only_edit() {
    use effectcraft_effects::roto::{INPUT_KEY, TRACKED};
    let (mut s, cid, clip, fx) = setup("clip.mov");
    let item = s.project.comp(cid).unwrap().layer(clip).unwrap().source.item().unwrap();
    s.execute_checked("warp.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let upstream = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::test_support::upstream_analysis_key(&s.project, cid, l, fx)
    };
    set_key(&mut s, cid, clip, fx, &upstream);
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert!(analysed(&mut s, clip, fx), "an upstream-saved key holds");
    edit_footage(&mut s, item, |f| f.ai = vec![effectcraft_project::FrameProcess::Upscale { model: "auto".into(), factor: 2 }]);
    assert!(!analysed(&mut s, clip, fx), "AI Processing clears the analysis its key was made without");
    assert!(pending(&mut s, clip, fx));
    // Roto Brush: the same for an upstream-saved Input Key.
    let (mut s, cid, clip, _) = setup("clip.mov");
    let item = s.project.comp(cid).unwrap().layer(clip).unwrap().source.item().unwrap();
    let uid = roto_on(&mut s, cid, clip, "{\"key\":\"saved\"}");
    let upstream = {
        let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
        effectcraft_engine::test_support::upstream_input_key(&s.project, cid, l, uid)
    };
    let g = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(INPUT_KEY).unwrap().value = KV::Str(upstream.clone());
    s.execute_checked("renderQueue.add", json!({"comp": cid.0})).unwrap();
    assert_eq!(group_str(&s.project, cid, clip, uid, INPUT_KEY), upstream, "an upstream-saved Input Key holds");
    assert_eq!(group_str(&s.project, cid, clip, uid, TRACKED), "{\"key\":\"saved\"}");
    edit_footage(&mut s, item, |f| f.dedup = Some(dedup()));
    assert!(group_str(&s.project, cid, clip, uid, TRACKED).is_empty(), "Remove Duplicate Frames drops the tracking");
    assert_ne!(group_str(&s.project, cid, clip, uid, INPUT_KEY), upstream);
}

fn mask(s: &mut Session, clip: LayerId, x: f64) {
    s.execute_checked("mask.new", json!({"layer": clip.0, "vertices": [[x, 10.0], [150.0, 10.0], [150.0, 110.0]]})).unwrap();
}

/// 9400 final review: a mask added while the analysis runs (the effect is unanalysed, so the edit
/// clears nothing) doesn't get the analysis made without it: it is analysed again.
#[test]
fn an_analysis_made_before_a_mask_edit_does_not_land_on_it() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    s.warp_pending.clear();
    s.start_warp(cid, clip, fx, false).unwrap();
    mask(&mut s, clip, 10.0);
    let t0 = std::time::Instant::now();
    while !s.warp_job.as_ref().is_some_and(|j| j.is_finished()) {
        assert!(t0.elapsed().as_secs() < 120, "the analysis never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_warp(false);
    assert!(!analysed(&mut s, clip, fx), "made from the layer without its mask");
    assert!(pending(&mut s, clip, fx), "queued again");
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
}

/// 9400 final review: an analysis lands in the history states only where the input is the one it
/// was made from: Undo to the state before a mask (added while it was queued) doesn't show the
/// analysis made with the mask.
#[test]
fn undo_to_another_input_does_not_get_the_analysis() {
    let (mut s, cid, clip, fx) = setup("clip.mov");
    mask(&mut s, clip, 10.0);
    settle(&mut s);
    assert!(analysed(&mut s, clip, fx));
    assert!(s.undo());
    assert!(s.project.comp(cid).unwrap().layer(clip).unwrap().masks().is_none_or(|m| m.children.is_empty()), "the mask is undone");
    assert!(!analysed(&mut s, clip, fx), "the analysis made with the mask isn't the one without");
}

/// 9400 final review: the 3D Camera Tracker's tracks land only on the input they were made from.
#[test]
fn camera_tracks_made_before_a_mask_edit_do_not_land_on_it() {
    use effectcraft_effects::camera_tracker::TRACKS;
    let (mut s, cid, clip, _) = setup("clip.mov");
    let cam = s.execute("effect.apply", json!({"effect": "3D Camera Tracker"})).unwrap()["effects"][0].as_u64().unwrap();
    let run = |s: &mut Session, add_mask: bool| {
        s.camera_pending.clear();
        s.start_camera(cid, clip, cam, false).unwrap();
        if add_mask {
            mask(s, clip, 10.0);
        }
        let t0 = std::time::Instant::now();
        while !s.camera_job.as_ref().is_some_and(|j| j.is_finished()) {
            assert!(t0.elapsed().as_secs() < 120, "the analysis never finished");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        s.poll_camera(false);
    };
    run(&mut s, false);
    assert!(!group_str(&s.project, cid, clip, cam, TRACKS).is_empty(), "tracked");
    mask(&mut s, clip, 20.0);
    assert!(group_str(&s.project, cid, clip, cam, TRACKS).is_empty(), "a mask edit clears the tracks");
    run(&mut s, true);
    assert!(group_str(&s.project, cid, clip, cam, TRACKS).is_empty(), "made from the layer without its new mask");
    assert!(s.camera_pending.contains(&(cid, clip, cam)), "queued again");
}
