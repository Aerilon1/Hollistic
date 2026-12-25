//! Remove Background's Animation Assist through the commands (the decode's mask prompt:
//! On sends the animation matte, Off none, Auto follows the shot's verdict), `cutout.auto {kind:
//! allCharacters}` and Roto Brush 4.0's engine (installed by the session). The model, matte and
//! detector slots are process-wide: the tests take `tests_cutout`'s and `tests_detect`'s turns.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_effects::ai_matte::{self, Matte, Matter};
use effectcraft_effects::autocutout::{self as ac, CutoutData};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_store::Embedding;
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const W: u32 = 160;
const H: u32 = 120;
const FPS: i64 = 10;
const SKIN: [f32; 3] = [0.96, 0.84, 0.73];

/// Footage: a cel (skin discs with an ink outline over sky, as `animation_twos` draws), or grey.
struct Cel(Vec<(f64, f64, f64)>);

impl FootageSource for Cel {
    fn frame(&self, _: ItemId, ft: &Footage, _: Tick) -> Option<Arc<Image>> {
        let (line, sky) = ([0.13f32, 0.11, 0.18], [0.59f32, 0.78, 0.94]);
        let mut img = Image::new(ft.width, ft.height);
        for (i, p) in img.data.iter_mut().enumerate() {
            let (x, y) = ((i % ft.width as usize) as f64 + 0.5, (i / ft.width as usize) as f64 + 0.5);
            let c = if self.0.is_empty() {
                [0.5, 0.5, 0.5]
            } else if self.0.iter().any(|(cx, cy, r)| ((x - cx).hypot(y - cy) - r).abs() <= 1.5) {
                line
            } else if self.0.iter().any(|(cx, cy, r)| (x - cx).hypot(y - cy) < *r) {
                SKIN
            } else {
                sky
            };
            *p = [c[0], c[1], c[2], 1.0];
        }
        Some(Arc::new(img))
    }
}

/// The animation matte: the skin.
struct SkinMatte(AtomicUsize);

impl Matter for SkinMatte {
    fn fingerprint(&self) -> u64 {
        0x1560_5c1e
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Some(
            frames
                .iter()
                .map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| if p[0] > 0.9 { 1.0 } else { 0.0 }).collect() })
                .collect(),
        )
    }
}

/// A mock SAM that records what it was asked: the mask is the left half.
#[derive(Default)]
struct Sam {
    decodes: Mutex<Vec<Decode>>,
}

impl CutoutModel for Sam {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        self.decodes.lock().unwrap_or_else(|p| p.into_inner()).push(d.clone());
        let (w, h) = (w as usize, h as usize);
        let matte = (0..w * h).map(|i| if i % w < w / 2 { 255 } else { 0 }).collect();
        Ok(Decoded { mask: ac::Mask { w, h, matte, ..Default::default() }, logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
}

/// The slots, emptied when this goes.
struct Slots;

impl Drop for Slots {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
        ai_matte::set_matter(None);
    }
}

/// The 2 s clip of `path` [`setup`] adds (also what [`Clips`] probes).
fn clip(path: &str) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: W,
        height: H,
        frame_rate: FrameRate::new(FPS, 1),
        duration: Tick::from_seconds_f64(2.0),
        has_video: true,
        codec: "SYN".into(),
        ..Default::default()
    }
}

/// A 160 × 120 comp at 10 fps with a 2 s clip of `path` drawn by `cel` (selected).
fn setup(path: &str, cel: Cel) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Animation", "width": W, "height": H, "frameRate": FPS, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip(path)));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (W, H), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(cel);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid)
}

/// The layer's Remove Background data.
fn data(s: &Session, cid: ItemId, lid: LayerId) -> Option<CutoutData> {
    let l = s.project.comp(cid)?.layer(lid)?;
    let g = l.effects()?.groups().find(|g| g.match_id == ac::ID)?;
    match g.get(ac::DATA).map(|p| &p.value) {
        Some(KV::Str(j)) => Some(CutoutData::from_json(j)),
        _ => Some(CutoutData::default()),
    }
}

/// Set Animation Assist (0 Auto, 1 On, 2 Off) of instance `uid` through `prop.set`.
fn set_assist(s: &mut Session, cid: ItemId, lid: LayerId, uid: u64, v: u32) {
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    let g = l.props.find_group(uid).unwrap();
    let prop = g.get("animeAssist").unwrap().uid;
    s.execute_checked("prop.set", json!({"layer": lid.0, "prop": prop, "value": v})).unwrap();
}

fn last_prompt(m: &Sam) -> Option<Vec<f32>> {
    m.decodes.lock().unwrap().last().and_then(|d| d.mask_input.clone())
}

#[test]
fn cutout_animation_assist_on_sends_the_matte_off_none_and_auto_follows_the_shot() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    ac::edges::purge_verdicts();
    ai_matte::purge();
    ai_matte::set_matter(Some(Arc::new(SkinMatte(AtomicUsize::new(0)))));
    let m = Arc::new(Sam::default());
    effectcraft_render::cutout_model::set_model(Some(m.clone()));
    // Grey footage looks like live action: Auto sends no mask prompt.
    let (mut s, _, lid) = setup("cutout-1560-grey.mov", Cel(vec![]));
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [40, 60], "wait": true})).unwrap();
    assert_eq!(r["mask"]["state"], "ready");
    assert!(last_prompt(&m).is_none(), "Auto on live action: no hint");
    let a = ac::animation::last_assist(r["effect"].as_u64().unwrap()).unwrap();
    assert!(a.auto && !a.on && a.verdict.is_some_and(|v| !v.animation()), "{a:?}");
    // A cel: Auto sends the matte (a pick starts the frame's prompts over: no earlier logits).
    let (mut s, cid, lid) = setup("cutout-1560-cel.mov", Cel(vec![(50.0, 60.0, 30.0)]));
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    let auto = last_prompt(&m).expect("Auto on animation: the matte is the mask prompt");
    assert!(auto[128 * 256 + 80] > 1.9, "the character's centre is foreground: {}", auto[128 * 256 + 80]);
    assert!(auto[128 * 256 + 230] < -1.9, "the sky is background");
    assert!(ac::animation::last_assist(uid).is_some_and(|a| a.auto && a.on));
    set_assist(&mut s, cid, lid, uid, 2);
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
    assert!(last_prompt(&m).is_none(), "Off: none");
    set_assist(&mut s, cid, lid, uid, 1);
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
    assert!(last_prompt(&m).is_some(), "On: the matte");
    // A correction on the anchor: its own logits steer it, not the matte (Hollistic: the copy the
    // anchor keeps, rounded to its 52 levels).
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 0.0, "x": 10, "y": 10, "positive": false, "wait": true})).unwrap();
    let kept = effectcraft_track::cutout::model::decode_base(&effectcraft_track::cutout::model::encode_base(&[1.0; 256 * 256])).unwrap();
    assert_eq!(last_prompt(&m).unwrap(), kept, "the previous logits");
}

#[test]
fn cutout_all_characters_adds_one_object_per_character_in_one_undo_step() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    ai_matte::purge();
    let (mut s, cid, lid) = setup("cutout-1560-two.mov", Cel(vec![(45.0, 60.0, 30.0), (118.0, 60.0, 25.0)]));
    ai_matte::set_matter(None);
    assert!(s.execute_checked("cutout.auto", json!({"layer": lid.0, "kind": "allCharacters", "wait": true})).is_err(), "no AI runtime");
    let matter = Arc::new(SkinMatte(AtomicUsize::new(0)));
    ai_matte::set_matter(Some(matter.clone()));
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "allCharacters", "wait": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "effect + characters: one undo step");
    assert_eq!(r["objects"], json!([1, 2]), "{r}");
    assert_eq!(r["mask"]["state"], "ready");
    let d = data(&s, cid, lid).unwrap();
    assert_eq!(d.objects.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["Character 1", "Character 2"]);
    for (a, cx) in d.anchors.iter().zip([45.0f32, 118.0]) {
        assert_eq!((a.frame, a.boxes.len(), a.points.len()), (5, 1, 3));
        let b = a.boxes[0];
        assert!(b[0] < cx && cx < b[2], "{b:?} holds the character at x = {cx}");
        assert!(a.points.iter().all(|p| p.positive && (p.x - cx).abs() < 30.0), "{:?}", a.points);
    }
    // Without `wait`: a background task (Window ▸ Progress) that adds them when it ends.
    let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "allCharacters"})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    let t0 = std::time::Instant::now();
    while data(&s, cid, lid).map(|d| d.objects.len()) != Some(4) {
        s.poll_jobs();
        assert!(t0.elapsed().as_secs() < 20, "the task never finished");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // A speck only: nothing found, nothing added.
    let (mut s, cid, lid) = setup("cutout-1560-none.mov", Cel(vec![(150.0, 110.0, 4.0)]));
    assert!(s.execute_checked("cutout.auto", json!({"layer": lid.0, "kind": "allCharacters", "wait": true})).is_err());
    assert!(data(&s, cid, lid).is_none(), "no effect applied");
    assert!(matter.0.load(Ordering::SeqCst) >= 2);
}

/// A matter held on a gate until the test lets it answer (`fails`: `None`).
struct GatedMatte {
    gate: Mutex<bool>,
    open: std::sync::Condvar,
    fails: bool,
}

impl GatedMatte {
    fn new(fails: bool) -> Arc<GatedMatte> {
        Arc::new(GatedMatte { gate: Mutex::new(false), open: std::sync::Condvar::new(), fails })
    }
    fn release(&self) {
        *self.gate.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.open.notify_all();
    }
}

impl Matter for GatedMatte {
    fn fingerprint(&self) -> u64 {
        0x1560_6a7e
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        let mut g = self.gate.lock().unwrap_or_else(|p| p.into_inner());
        while !*g {
            g = self.open.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        if self.fails {
            return None;
        }
        Some(
            frames
                .iter()
                .map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| if p[0] > 0.9 { 1.0 } else { 0.0 }).collect() })
                .collect(),
        )
    }
}

/// The Cut Out menu's Animation rows: Remove Background keeps the main character (the one near the
/// centre, even beside a bigger one at the edge), Isolate adds each; both turn the assist On and
/// carry the cutout through the clip.
#[test]
fn cutout_the_animation_rows_pick_the_main_character_or_each_one() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    for (kind, names) in [("character", vec!["Main Character"]), ("characters", vec!["Character 1", "Character 2"])] {
        ai_matte::purge();
        ai_matte::set_matter(Some(Arc::new(SkinMatte(AtomicUsize::new(0)))));
        effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
        let (mut s, cid, lid) = setup(&format!("cutout-animation-{kind}.mov"), Cel(vec![(80.0, 60.0, 22.0), (24.0, 60.0, 24.0)]));
        s.execute_checked("clip.removeBackground", json!({"layers": [lid.0], "time": 0.5, "kind": kind})).unwrap();
        finish_tasks(&mut s);
        let d = data(&s, cid, lid).expect("the effect is on the clip");
        assert_eq!(d.objects.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), names, "{kind}");
        if kind == "character" {
            let b = d.anchors[0].boxes[0];
            assert!((b[0] + b[2]) / 2.0 > 60.0, "the central one: {b:?}");
        }
        let layer = s.project.comp(cid).unwrap().layer(lid).unwrap();
        let g = layer.effects().unwrap().groups().next().unwrap();
        assert_eq!(g.get("animeAssist").map(|p| p.value.clone()), Some(KV::Enum(1)), "{kind}: the assist is On");
    }
}

/// Run the background tasks until none is left (at most 20 s).
fn finish_tasks(s: &mut Session) {
    let t0 = std::time::Instant::now();
    while !s.tasks.is_empty() {
        s.poll_jobs();
        assert!(t0.elapsed().as_secs() < 20, "the task never finished");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// All Characters as a background task: a second pick while it runs is
/// refused (it would add everything twice), the finished task is one undo step that undo takes
/// back, a cancelled one and a failed one add nothing.
#[test]
fn cutout_all_characters_in_the_background_refuses_a_second_run_and_cancel_or_failure_add_nothing() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    let two = || Cel(vec![(45.0, 60.0, 30.0), (118.0, 60.0, 25.0)]);
    let pick = |lid: LayerId| json!({"layer": lid.0, "time": 0.5, "kind": "allCharacters"});

    // Finished: once, in one undo step.
    ai_matte::purge();
    let (mut s, cid, lid) = setup("cutout-1560-bg-once.mov", two());
    let m = GatedMatte::new(false);
    ai_matte::set_matter(Some(m.clone()));
    let steps = s.history.undo.len();
    assert_eq!(s.execute_checked("cutout.auto", pick(lid)).unwrap()["started"], true);
    let again = s.execute_checked("cutout.auto", pick(lid)).unwrap_err().to_string();
    assert!(again.contains("running already"), "{again}");
    m.release();
    finish_tasks(&mut s);
    assert_eq!(data(&s, cid, lid).map(|d| d.objects.len()), Some(2), "not twice");
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute_checked("edit.undo", json!({})).unwrap();
    assert!(data(&s, cid, lid).is_none(), "undo takes the effect and its objects back");

    // The matte fails: nothing added, the task says so. (Before the cancelled one, whose matte can still land in the cache.)
    ai_matte::purge();
    let (mut s, cid, lid) = setup("cutout-1560-bg-fail.mov", two());
    let m = GatedMatte::new(true);
    ai_matte::set_matter(Some(m.clone()));
    s.execute_checked("cutout.auto", pick(lid)).unwrap();
    m.release();
    finish_tasks(&mut s);
    assert!(data(&s, cid, lid).is_none(), "a failed pick adds nothing");
    let last = s.job_log.last().expect("the task's record");
    assert_eq!(last.status, "failed", "{}", last.message);
    assert!(last.message.contains("animation matte failed"), "{}", last.message);

    // Cancelled while the matte runs: nothing added.
    ai_matte::purge();
    let (mut s, cid, lid) = setup("cutout-1560-bg-cancel.mov", two());
    let m = GatedMatte::new(false);
    ai_matte::set_matter(Some(m.clone()));
    let steps = s.history.undo.len();
    let job = s.execute_checked("cutout.auto", pick(lid)).unwrap()["job"].clone();
    s.execute_checked("jobs.cancel", json!({"job": job})).unwrap();
    m.release();
    finish_tasks(&mut s);
    assert!(data(&s, cid, lid).is_none(), "a cancelled pick adds nothing");
    assert_eq!(s.history.undo.len(), steps);
}

#[test]
fn roto_brush_4_runs_on_the_auto_cutout_engine_the_session_installs() {
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    let _s = Session::default();
    let params = |v: u32| effectcraft_engine::effects::Params { values: [("version".to_string(), KV::Enum(v))].into_iter().collect() };
    assert!(effectcraft_engine::effects::roto::model_for(&params(3)).is_none(), "no Remove Background model: the classic engine");
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    assert_eq!(effectcraft_engine::effects::roto::model_for(&params(3)).map(|m| m.info().id), Some("autocutout-sam2.1-tiny"));
    assert!(effectcraft_engine::effects::roto::model_for(&params(2)).is_none_or(|m| !m.info().id.starts_with("autocutout")), "3.0 keeps its model");
}

/// What the animation matte and SAM see of a frame: its pixel inside the
/// character (red).
#[derive(Default)]
struct Seen(Mutex<Vec<f32>>);

impl Seen {
    fn note(&self, f: &Image) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).push(f.data[60 * f.width as usize + 50][0]);
    }
}

struct SeenMatte(Arc<Seen>);

impl Matter for SeenMatte {
    fn fingerprint(&self) -> u64 {
        0x2950_0005
    }
    fn matte(&self, m: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        frames.iter().for_each(|f| self.0.note(f));
        SkinMatte(AtomicUsize::new(0)).matte(m, frames)
    }
}

struct SeenSam(Arc<Seen>);

impl CutoutModel for SeenSam {
    fn embed(&self, m: &str, f: &Image, k: u64, v: bool) -> Result<Embedding, String> {
        self.0.note(f);
        Sam::default().embed(m, f, k, v)
    }
    fn decode(&self, m: &str, e: &Embedding, k: u64, z: (u32, u32), d: &Decode, v: bool) -> Result<Decoded, String> {
        Sam::default().decode(m, e, k, z, d, v)
    }
}

/// Animation Assist, All Characters and SAM are trained on sRGB: a linear working
/// space's frames reach them encoded, so the same clip gives the same answer in both.
#[test]
fn cutout_a_linear_working_space_sends_the_models_encoded_frames() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    for (linear, path) in [(false, "cutout-2950-srgb.mov"), (true, "cutout-2950-linear.mov")] {
        ai_matte::purge();
        let matter = Arc::new(Seen::default());
        let sam = Arc::new(Seen::default());
        ai_matte::set_matter(Some(Arc::new(SeenMatte(matter.clone()))));
        effectcraft_render::cutout_model::set_model(Some(Arc::new(SeenSam(sam.clone()))));
        let (mut s, cid, lid) = setup(path, Cel(vec![(50.0, 60.0, 30.0)]));
        s.edit("space", None, |p, _| {
            p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
            p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
            p.settings.linearize = linear;
            Ok(())
        })
        .unwrap();
        let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "allCharacters", "wait": true})).unwrap();
        let uid = r["effect"].as_u64().unwrap();
        set_assist(&mut s, cid, lid, uid, 1);
        ai_matte::purge();
        s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
        let (m, a) = (matter.0.lock().unwrap().clone(), sam.0.lock().unwrap().clone());
        assert!(m.len() >= 2 && !a.is_empty(), "All Characters and Animation Assist read the matte, SAM the frame: {m:?} {a:?}");
        for v in m.iter().chain(&a) {
            assert!((v - SKIN[0]).abs() < 0.01, "linear {linear}: the model saw {v}, not {}", SKIN[0]);
        }
    }
}

/// An embedding made in earlier versions encoded a linear project's frames (kept on
/// disk under the source's plain stamp) isn't taken for the encoded frame's: the encoder runs.
#[test]
fn cutout_an_embedding_of_the_raw_frames_isnt_reused_in_a_linear_space() {
    use effectcraft_effects::EffectHost;
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    let sam = Arc::new(Seen::default());
    effectcraft_render::cutout_model::set_model(Some(Arc::new(SeenSam(sam.clone()))));
    let (mut s, cid, lid) = setup("cutout-2950-stale.mov", Cel(vec![(50.0, 60.0, 30.0)]));
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
        p.settings.linearize = true;
        Ok(())
    })
    .unwrap();
    let raw = {
        let comp = s.project.comp(cid).unwrap();
        let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
        let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::ZERO);
        effectcraft_render::LayerDepthHost::new(&r, ctx, comp.layer(lid).unwrap()).source_frame_at(0).unwrap().source
    };
    for m in ac::MODELS {
        let old = Sam::default().embed(m, &Image::new(W, H), 0, false).unwrap();
        effectcraft_render::cutout_store::put_embedding(raw, 0, m, old);
    }
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
    assert_eq!(sam.0.lock().unwrap().len(), 1, "the encoder ran on the encoded frame");
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 61], "object": 1, "wait": true})).unwrap();
    assert_eq!(sam.0.lock().unwrap().len(), 1, "and its own embedding is reused");
}

/// What the people detector sees when `cutout.auto` runs in the foreground.
struct SeenDetector(Arc<Seen>);

impl effectcraft_effects::ai_detect::Detector for SeenDetector {
    fn detect(&self, _: &str, _: f32, frames: &[&Image]) -> Option<Vec<Vec<effectcraft_effects::ai_detect::Obj>>> {
        frames.iter().for_each(|f| self.0.note(f));
        Some(frames.iter().map(|_| vec![]).collect())
    }
}

/// Item 5's encoding on `cutout.auto`'s foreground path too.
#[test]
fn cutout_auto_in_the_foreground_sends_the_detector_encoded_frames() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let seen = Arc::new(Seen::default());
    effectcraft_effects::ai_detect::set_detector(Some(Arc::new(SeenDetector(seen.clone()))));
    let (mut s, _, lid) = setup("cutout-2950-det.mov", Cel(vec![(50.0, 60.0, 30.0)]));
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
        p.settings.linearize = true;
        Ok(())
    })
    .unwrap();
    let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "mainSubject"}));
    effectcraft_effects::ai_detect::set_detector(None);
    assert!(r.is_err(), "no person on the frame");
    let v = seen.0.lock().unwrap().clone();
    assert_eq!(v.len(), 1);
    assert!((v[0] - SKIN[0]).abs() < 0.01, "the detector saw {}, not {}", v[0], SKIN[0]);
}

/// SAM on a worker that's down.
struct DeadSam;

impl CutoutModel for DeadSam {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Err("the worker is down".into())
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Err("the worker is down".into())
    }
}

/// A Roto Brush 4.0 on the clip, painted on frame 0 and spanning frames 0-3: (session, comp, layer, effect).
fn roto_4(path: &str) -> (Session, ItemId, LayerId, u64) {
    let (mut s, cid, lid) = setup(path, Cel(vec![(50.0, 60.0, 30.0)]));
    s.execute("time.set", json!({"time": 0})).unwrap();
    let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    s.execute_checked("roto.span", json!({"layer": lid.0, "end": 3})).unwrap();
    s.edit("4.0", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut("version").unwrap().value = KV::Enum(3);
        Ok(())
    })
    .unwrap();
    (s, cid, lid, uid)
}

fn wait_for_roto(s: &mut Session) {
    let t0 = std::time::Instant::now();
    while s.is_roto_running() {
        assert!(t0.elapsed().as_secs() < 300);
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_roto(false);
    }
    s.poll_roto(false);
}

/// Freeze of a Roto Brush 4.0 whose model fails refuses, naming the
/// layer and the reason, and freezes nothing; the same Freeze goes through once the worker is back.
#[test]
fn roto_brush_4_freeze_refuses_after_a_failed_model_call() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(DeadSam)));
    let (mut s, _, lid, _) = roto_4("cutout-2954-freeze.mov");
    s.execute_checked("roto.freeze", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    assert_eq!(s.execute("roto.status", json!({"layer": lid.0})).unwrap()["frozen"], false, "nothing frozen");
    let said: Vec<String> = s
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            effectcraft_engine::Event::Toast { message, error: true } => Some(message),
            _ => None,
        })
        .collect();
    assert!(said.iter().any(|m| m.contains("“Clip”") && m.contains("the worker is down")), "{said:?}");

    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    s.execute_checked("roto.freeze", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    assert_eq!(s.execute("roto.status", json!({"layer": lid.0})).unwrap()["frozen"], true, "the worker is back");
}

/// A propagation of a Roto Brush 4.0 whose model fails ends with an error
/// naming the layer, the frame and the reason, not "propagated N frame(s)": its frames aren't kept.
#[test]
fn roto_brush_4_propagation_reports_a_failed_model_call() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(DeadSam)));
    let (mut s, cid, lid, uid) = roto_4("cutout-2958-propagate.mov");
    s.drain_events();
    s.execute_checked("roto.propagate", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    let toasts: Vec<(String, bool)> = s
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            effectcraft_engine::Event::Toast { message, error } => Some((message, error)),
            _ => None,
        })
        .collect();
    assert!(!toasts.iter().any(|(m, _)| m.contains("propagated")), "{toasts:?}");
    assert!(
        toasts.iter().any(|(m, error)| *error
            && m.contains("propagation stopped")
            && m.contains("“Clip”")
            && m.contains("frame 0")
            && m.contains("the worker is down")),
        "{toasts:?}"
    );
    assert!(s.roto_computed(cid, lid, uid).values().all(|kept| !kept), "nothing classic kept under the model's key");

    // The worker is back: the same propagation goes through and says how many frames.
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    s.execute_checked("roto.propagate", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    let said = s.drain_events();
    assert!(said.iter().any(|e| matches!(e, effectcraft_engine::Event::Toast { message, error: false } if message.contains("propagated"))), "{said:?}");
}

/// An export of a Roto Brush 4.0 whose model fails stops, saying so.
#[test]
fn roto_brush_4_export_stops_on_a_failed_model_call() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(DeadSam)));
    let (mut s, _, _, _) = roto_4("cutout-2954-export.mov");
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(crate::tests_cutout_prop::Hashing(hashes)));
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2954/r.mov")})).unwrap();
    let _ = s.execute("renderQueue.render", json!({"wait": true}));
    let text = s.execute_checked("renderQueue.list", json!({})).unwrap().to_string();
    assert!(text.contains("Roto Brush 4.0 on “Clip”") && text.contains("the worker is down"), "{text}");
}

/// The session's chain keys follow the working space for 4.0.
#[test]
fn roto_brush_4_keys_follow_a_linear_working_space() {
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Sam::default())));
    let (mut s, cid, lid, uid) = roto_4("cutout-2954-keys.mov");
    let srgb = s.roto_keys(cid, lid, uid).unwrap();
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
        p.settings.linearize = true;
        Ok(())
    })
    .unwrap();
    assert_ne!(s.roto_keys(cid, lid, uid).unwrap(), srgb);
}

/// The whole way on a linear project: Freeze's frames reach SAM encoded, and
/// the render takes the frozen mattes (the job's and the render's keys agree): no further encode.
#[test]
fn roto_brush_4_in_a_linear_space_freezes_on_encoded_frames_and_the_render_takes_them() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    let sam = Arc::new(Seen::default());
    effectcraft_render::cutout_model::set_model(Some(Arc::new(SeenSam(sam.clone()))));
    let (mut s, _, lid, _) = roto_4("cutout-2954-linear.mov");
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
        p.settings.linearize = true;
        Ok(())
    })
    .unwrap();
    wait_for_roto(&mut s);
    s.execute_checked("roto.freeze", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    assert_eq!(s.execute("roto.status", json!({"layer": lid.0})).unwrap()["frozen"], true);
    let seen = sam.0.lock().unwrap().clone();
    assert!(!seen.is_empty(), "SAM ran");
    for v in &seen {
        assert!((v - SKIN[0]).abs() < 0.01, "SAM saw {v}, not {}", SKIN[0]);
    }
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(crate::tests_cutout_prop::Hashing(hashes.clone())));
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2954/f.mov")})).unwrap();
    let _ = s.execute("renderQueue.render", json!({"wait": true}));
    assert!(!hashes.lock().unwrap().is_empty(), "it rendered");
    assert_eq!(sam.0.lock().unwrap().len(), seen.len(), "the render used the frozen mattes");
}

/// A Roto Brush 4.0 propagation over a model that fails midway: the frames made
/// before the failure stay (the next run starts from them), the failed frame and those after it
/// aren't kept, and the toast names the frame it stopped on.
#[test]
fn roto_brush_4_propagation_keeps_the_frames_before_a_failed_model_call() {
    struct DiesAfter(AtomicUsize, Sam);
    impl CutoutModel for DiesAfter {
        fn embed(&self, m: &str, i: &Image, k: u64, b: bool) -> Result<Embedding, String> {
            self.1.embed(m, i, k, b)
        }
        fn decode(&self, m: &str, e: &Embedding, k: u64, s: (u32, u32), d: &Decode, b: bool) -> Result<Decoded, String> {
            if self.0.fetch_add(1, Ordering::SeqCst) >= 2 {
                return Err("the worker is down".into());
            }
            self.1.decode(m, e, k, s, d, b)
        }
    }
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let _slots = Slots;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(DiesAfter(AtomicUsize::new(0), Sam::default()))));
    let (mut s, cid, lid, uid) = roto_4("cutout-2958-midway.mov");
    s.drain_events();
    s.execute_checked("roto.propagate", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    let said = s.drain_events();
    assert!(
        said.iter().any(
            |e| matches!(e, effectcraft_engine::Event::Toast { message, error: true } if message.contains("propagation stopped") && message.contains("frame 2"))
        ),
        "{said:?}"
    );
    let kept = |s: &Session| s.roto_computed(cid, lid, uid).into_iter().filter(|(_, k)| *k).map(|(f, _)| f).collect::<Vec<i64>>();
    assert_eq!(kept(&s), [0, 1], "the frames before the failure");
    // The worker is back: only what's missing is asked of it.
    let back = Arc::new(Sam::default());
    effectcraft_render::cutout_model::set_model(Some(back.clone()));
    s.execute_checked("roto.propagate", json!({"layer": lid.0})).unwrap();
    wait_for_roto(&mut s);
    assert_eq!(kept(&s), [0, 1, 2, 3]);
    assert_eq!(back.decodes.lock().unwrap().len(), 2, "frames 2 and 3");
}

/// A trained model as Settings ▸ Roto Brush installs it: the left half of the
/// frame (the right half once `flip` is set), and what it read at the subject.
#[derive(Default)]
struct HalfModel {
    flip: std::sync::atomic::AtomicBool,
    calls: AtomicUsize,
    seen: Mutex<Vec<f32>>,
}

impl effectcraft_segment::MaskModel for HalfModel {
    fn info(&self) -> &'static effectcraft_segment::ModelInfo {
        &effectcraft_segment::MOBILE_SAM
    }
    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, _: &effectcraft_segment::Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap().push(rgb[60 * w + 50][0]);
        let flip = self.flip.load(Ordering::SeqCst);
        Ok((0..w * h).map(|i| ((i % w < w / 2) != flip) as u8 as f32).collect())
    }
}

/// The process-wide model slot of Roto Brush 2.0 / 3.0 and Object Matte, emptied when this goes
/// (the tests of this binary that read it hold the Roto Brush cache lock).
struct ModelSlot;

impl ModelSlot {
    fn install(m: &Arc<HalfModel>) -> ModelSlot {
        effectcraft_engine::test_support::hold_roto_cache_test_lock();
        effectcraft_effects::roto::set_model(Some(m.clone()));
        ModelSlot
    }
}

impl Drop for ModelSlot {
    fn drop(&mut self) {
        effectcraft_effects::roto::set_model(None);
    }
}

fn go_linear(s: &mut Session) {
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(effectcraft_color::ColorSpace::Srgb);
        p.settings.linearize = true;
        Ok(())
    })
    .unwrap();
}

/// An Object Matte on the disc, tracked over frames 0-2: its uid.
fn object_matte(s: &mut Session, lid: LayerId) -> u64 {
    let r = s.execute_checked("objectMatte.apply", json!({"layer": lid.0, "point": [50, 60], "before": 0, "after": 2, "frame": 0})).unwrap();
    r["effect"].as_u64().unwrap()
}

/// The `linear` wiring of Object Matte in the engine: the job's step and its
/// keys go by the project's working space, and the render finds what the job stored.
#[test]
fn object_matte_in_a_linear_project_tracks_on_encoded_frames_and_the_render_takes_them() {
    let _turn = crate::tests_cutout::turn();
    let m = Arc::new(HalfModel::default());
    let _slot = ModelSlot::install(&m);
    let (mut s, cid, lid) = setup("cutout-2958-om-linear.mov", Cel(vec![(50.0, 60.0, 30.0)]));
    let uid = object_matte(&mut s, lid);
    let srgb = s.roto_keys(cid, lid, uid).unwrap();
    go_linear(&mut s);
    assert_ne!(s.roto_keys(cid, lid, uid).unwrap(), srgb, "a linear space's frames are its own");
    s.execute_checked("objectMatte.propagate", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
    let seen = m.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3, "{seen:?}");
    for v in &seen {
        assert!((v - SKIN[0]).abs() < 0.01, "the model saw {v}, not {}", SKIN[0]);
    }
    let computed = s.roto_computed(cid, lid, uid);
    assert!(computed.len() == 3 && computed.values().all(|k| *k), "{computed:?}");
    let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
    for f in 0..3 {
        let img = r.comp_frame(cid, Tick::from_seconds_f64((f as f64 + 0.25) / FPS as f64));
        assert!(img.data[60 * W as usize + 20][3] > 0.99 && img.data[60 * W as usize + 140][3] < 0.01, "frame {f}: the model's half");
    }
    assert_eq!(m.calls.load(Ordering::SeqCst), 3, "the render's keys are the job's");
}

/// The frozen decision, the whole way on a linear project: a matte frozen on
/// Roto Brush 2.0 and on Object Matte is what an export writes, through a save and a reload, with no
/// model call, though the model would now answer otherwise and no segmentation is left.
#[test]
fn a_frozen_matte_holds_through_an_export_and_a_reload_in_a_linear_project() {
    frozen_holds_through_an_export_and_a_reload("2958", go_linear);
}

/// The same in a wide-gamut project (ACEScg): Freeze's frames reach the model
/// as sRGB, and the frozen key (which doesn't take the space) holds through a save, a reload and an
/// export with no model call.
#[test]
fn a_frozen_matte_holds_through_an_export_and_a_reload_in_a_wide_gamut_project() {
    frozen_holds_through_an_export_and_a_reload("2964", |s| go_wide(s, (effectcraft_color::ColorSpace::AcesCg, true)));
}

fn frozen_holds_through_an_export_and_a_reload(tag: &str, space: fn(&mut Session)) {
    // (The cutout turn, as this binary's export tests: without it this export made
    // `cutout_decodes_in_the_background_without_wait` time out.)
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-{tag}-frozen-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        space(&mut s);
        if object {
            let uid = object_matte(&mut s, lid);
            s.execute_checked("objectMatte.freeze", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
            assert_eq!(s.execute("objectMatte.status", json!({"layer": lid.0, "effect": uid})).unwrap()["frozen"], true);
        } else {
            let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
            let uid = r["effect"].as_u64().unwrap();
            s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
            s.edit("2.0", None, |p, _| {
                p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap().get_mut("version").unwrap().value = KV::Enum(1);
                Ok(())
            })
            .unwrap();
            s.execute_checked("roto.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
            assert_eq!(s.execute("roto.status", json!({"layer": lid.0})).unwrap()["frozen"], true);
        }
        wait_for_roto(&mut s);
        for v in m.seen.lock().unwrap().iter() {
            assert!((v - SKIN[0]).abs() < 0.01, "Freeze's frames are encoded: {v}");
        }
        let calls = m.calls.load(Ordering::SeqCst);
        assert!(calls > 0, "Freeze ran the model");
        m.flip.store(true, Ordering::SeqCst);
        effectcraft_effects::roto::purge();
        let export = |s: &mut Session, name: &str| {
            let hashes = Arc::new(Mutex::new(vec![]));
            s.exporter = Some(Arc::new(crate::tests_cutout_prop::Hashing(hashes.clone())));
            s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out(&format!("cutout{tag}/{name}.mov"))})).unwrap();
            let _ = s.execute("renderQueue.render", json!({"wait": true}));
            let h = hashes.lock().unwrap().clone();
            assert_eq!(h.len(), 1, "{name}: it rendered");
            h[0].clone()
        };
        let first = export(&mut s, &format!("first-{object}"));
        let project = Arc::new(effectcraft_project::Project::from_json(&s.project.to_json()).unwrap());
        let mut again = Session { project, footage: s.footage.clone(), ..Default::default() };
        again.execute_checked("comp.open", json!({"comp": cid.0})).unwrap();
        assert_eq!(export(&mut again, &format!("again-{object}")), first, "object {object}: the same picture after a reload");
        let r = effectcraft_render::Renderer::new(&again.project, again.footage.as_ref(), effectcraft_render::RenderOpts::default());
        let img = r.comp_frame(cid, Tick::from_seconds_f64(1.25 / FPS as f64));
        assert!(img.data[60 * W as usize + 20][3] > 0.99 && img.data[60 * W as usize + 140][3] < 0.01, "object {object}: the frozen half");
        assert_eq!(m.calls.load(Ordering::SeqCst), calls, "object {object}: no model call");
    }
}

/// Another trained model chosen in Settings ▸ Roto Brush: the right half
/// (what the frozen left half isn't), counting its calls.
#[derive(Default)]
struct OtherModel(AtomicUsize);

static OTHER_INFO: effectcraft_segment::ModelInfo = effectcraft_segment::ModelInfo { id: "test-2966-other", ..effectcraft_segment::MOBILE_SAM };

impl effectcraft_segment::MaskModel for OtherModel {
    fn info(&self) -> &'static effectcraft_segment::ModelInfo {
        &OTHER_INFO
    }
    fn segment(&self, _: &[[f32; 3]], w: usize, h: usize, _: &effectcraft_segment::Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok((0..w * h).map(|i| (i % w >= w / 2) as u8 as f32).collect())
    }
}

/// Freeze (the Freeze job writes the key) with MobileSAM, then the project
/// rendered with the model slot empty (opened before the model loads, or its file missing) and
/// with another model chosen: an export, a reload and its export, and a fresh renderer all show
/// the frozen picture, and no model is asked. Roto Brush 2.0 and Object Matte.
#[test]
fn a_frozen_matte_holds_through_a_model_change_an_export_and_a_reload() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let other = Arc::new(OtherModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2966-frozen-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        if object {
            let uid = object_matte(&mut s, lid);
            s.execute_checked("objectMatte.freeze", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
        } else {
            let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
            let uid = r["effect"].as_u64().unwrap();
            s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
            s.edit("2.0", None, |p, _| {
                p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap().get_mut("version").unwrap().value = KV::Enum(1);
                Ok(())
            })
            .unwrap();
            s.execute_checked("roto.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
        }
        wait_for_roto(&mut s);
        let calls = m.calls.load(Ordering::SeqCst);
        assert!(calls > 0, "Freeze ran the model");
        let export = |s: &mut Session, name: &str| {
            let hashes = Arc::new(Mutex::new(vec![]));
            s.exporter = Some(Arc::new(crate::tests_cutout_prop::Hashing(hashes.clone())));
            s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out(&format!("cutout2966/{name}.mov"))})).unwrap();
            let _ = s.execute("renderQueue.render", json!({"wait": true}));
            let h = hashes.lock().unwrap().clone();
            assert_eq!(h.len(), 1, "{name}: it rendered");
            h[0].clone()
        };
        let shows_frozen = |s: &Session, what: &str| {
            let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
            let img = r.comp_frame(cid, Tick::from_seconds_f64(1.25 / FPS as f64));
            assert!(img.data[60 * W as usize + 20][3] > 0.99 && img.data[60 * W as usize + 140][3] < 0.01, "object {object}, {what}: the frozen half");
        };
        let first = export(&mut s, &format!("first-{object}"));
        shows_frozen(&s, "frozen");
        for (what, model) in [("no model loaded", None), ("another model chosen", Some(other.clone() as Arc<dyn effectcraft_segment::MaskModel>))] {
            effectcraft_effects::roto::set_model(model);
            effectcraft_effects::roto::purge();
            shows_frozen(&s, what);
            assert_eq!(export(&mut s, &format!("{what}-{object}")), first, "object {object}, {what}: the export");
            let project = Arc::new(effectcraft_project::Project::from_json(&s.project.to_json()).unwrap());
            let mut again = Session { project, footage: s.footage.clone(), ..Default::default() };
            again.execute_checked("comp.open", json!({"comp": cid.0})).unwrap();
            assert_eq!(export(&mut again, &format!("{what}-again-{object}")), first, "object {object}, {what}: after a reload");
            shows_frozen(&again, &format!("{what}, reloaded"));
        }
        assert_eq!(m.calls.load(Ordering::SeqCst), calls, "object {object}: no model call");
        assert_eq!(other.0.load(Ordering::SeqCst), 0, "object {object}: no call of the other model");
    }
}

/// A Freeze from an older session whose key no later session can rebuild (the Animation
/// matte in earlier versions; here a key no form gives): the status says stale and the render cuts live
/// (another model, the right half) until `keepFrozen`, one undo step, after which the frozen half
/// shows with no model call; undo makes it stale again. Roto Brush 2.0 and Object Matte.
#[test]
fn a_stale_frozen_matte_is_cut_live_until_keep_and_keep_undoes() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let other = Arc::new(OtherModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2970-stale-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        let (uid, prefix) = if object {
            let uid = object_matte(&mut s, lid);
            s.execute_checked("objectMatte.freeze", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
            (uid, "objectMatte")
        } else {
            let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
            let uid = r["effect"].as_u64().unwrap();
            s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
            s.edit("2.0", None, |p, _| {
                p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap().get_mut("version").unwrap().value = KV::Enum(1);
                Ok(())
            })
            .unwrap();
            s.execute_checked("roto.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
            (uid, "roto")
        };
        wait_for_roto(&mut s);
        let at = json!({"layer": lid.0, "effect": uid});
        let stale = |s: &mut Session| s.execute_checked(&format!("{prefix}.status"), at.clone()).unwrap()["stale"].as_bool().unwrap();
        assert!(!stale(&mut s), "object {object}: a Freeze made now isn't stale");
        // The export of the frozen matte, to compare with one after Keep.
        let export = |s: &mut Session, name: &str| {
            let hashes = Arc::new(Mutex::new(vec![]));
            s.exporter = Some(Arc::new(crate::tests_cutout_prop::Hashing(hashes.clone())));
            s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out(&format!("cutout2970/{name}.mov"))})).unwrap();
            let _ = s.execute("renderQueue.render", json!({"wait": true}));
            let h = hashes.lock().unwrap().clone();
            assert_eq!(h.len(), 1, "{name}: it rendered");
            h[0].clone()
        };
        let first = export(&mut s, &format!("first-{object}"));
        let frozen_json = |s: &Session| {
            let g = s.project.comp(cid).unwrap().layer(lid).unwrap().props.find_group(uid).unwrap();
            match g.get(effectcraft_effects::roto::FROZEN).map(|p| &p.value) {
                Some(KV::Str(j)) => j.clone(),
                _ => String::new(),
            }
        };
        // The older session's key (an older build's Frozen parameter: no key form).
        s.edit("old", None, |p, _| {
            let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
            let pr = g.get_mut(effectcraft_effects::roto::FROZEN).unwrap();
            let KV::Str(j) = &pr.value else { panic!("the Frozen parameter is a string") };
            let mut fc = effectcraft_effects::roto::FrozenCache::from_json(j).unwrap();
            fc.key = "0123456789abcdef".into();
            fc.form = 0;
            fc.frames.values_mut().for_each(|fr| fr.k.clear()); // No frame keys then
            pr.value = KV::Str(fc.to_json());
            Ok(())
        })
        .unwrap();
        effectcraft_effects::roto::set_model(Some(other.clone()));
        effectcraft_effects::roto::purge();
        let half = |s: &Session| {
            let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
            let img = r.comp_frame(cid, Tick::from_seconds_f64(0.25 / FPS as f64));
            (img.data[60 * W as usize + 20][3] > 0.99, img.data[60 * W as usize + 140][3] > 0.99)
        };
        assert!(stale(&mut s), "object {object}: frozen in an older session: stale");
        assert_eq!(half(&s), (false, true), "object {object}: until Keep the render cuts live");
        assert!(other.0.load(Ordering::SeqCst) > 0, "object {object}: the live cut asked the model");
        let old = frozen_json(&s);
        let steps = s.history.undo.len();
        let r = s.execute_checked(&format!("{prefix}.keepFrozen"), at.clone()).unwrap();
        assert_eq!((r["kept"].as_bool(), r["stale"].as_bool()), (Some(true), Some(false)), "object {object}: {r}");
        assert_eq!(s.history.undo.len(), steps + 1, "object {object}: Keep is one undo step");
        assert!(!stale(&mut s));
        effectcraft_effects::roto::purge();
        let calls = other.0.load(Ordering::SeqCst);
        assert_eq!(half(&s), (true, false), "object {object}: kept, the frozen half shows");
        assert_eq!(other.0.load(Ordering::SeqCst), calls, "object {object}: no model call once kept");
        let r = s.execute_checked(&format!("{prefix}.keepFrozen"), at.clone()).unwrap();
        assert_eq!(r["kept"].as_bool(), Some(false), "object {object}: nothing more to keep");
        assert_eq!(s.history.undo.len(), steps + 1, "object {object}: no step for nothing");
        s.execute_checked("edit.undo", json!({})).unwrap();
        assert!(stale(&mut s), "object {object}: undo: stale again");
        assert_eq!(frozen_json(&s), old, "object {object}: undo restores the old key exactly");
        // Redone, an export is the frozen matte's, also after a reload.
        s.execute_checked("edit.redo", json!({})).unwrap();
        assert!(!stale(&mut s), "object {object}: redo: kept");
        effectcraft_effects::roto::purge();
        assert_eq!(export(&mut s, &format!("kept-{object}")), first, "object {object}: the export after Keep");
        let project = Arc::new(effectcraft_project::Project::from_json(&s.project.to_json()).unwrap());
        let mut again = Session { project, footage: s.footage.clone(), ..Default::default() };
        again.execute_checked("comp.open", json!({"comp": cid.0})).unwrap();
        assert!(!stale(&mut again), "object {object}: kept, reloaded: not stale");
        assert_eq!(export(&mut again, &format!("kept-again-{object}")), first, "object {object}: the export after Keep and a reload");
        assert_eq!(other.0.load(Ordering::SeqCst), calls, "object {object}: no model call in the exports");
    }
}

/// Keep is for a Freeze an older build made, not for one whose settings or
/// footage changed since: a Freeze made now whose Feather changes is cut live (as before) but not
/// called "frozen with an older build", and Keep (which would lay the old matte over the new
/// settings) does nothing; replacing the footage drops even an older build's frozen mattes, so
/// nothing is offered.
#[test]
fn a_freeze_whose_settings_or_footage_changed_is_not_offered_keep() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2970-changed-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        let (uid, prefix, feather) = if object {
            let uid = object_matte(&mut s, lid);
            s.execute_checked("objectMatte.freeze", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
            (uid, "objectMatte", "effects/#1/objectMatte/feather")
        } else {
            let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
            let uid = r["effect"].as_u64().unwrap();
            s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
            s.execute_checked("roto.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
            (uid, "roto", "effects/#1/rotoBrushMatte/feather")
        };
        wait_for_roto(&mut s);
        let at = json!({"layer": lid.0, "effect": uid});
        let status = |s: &mut Session| {
            let r = s.execute_checked(&format!("{prefix}.status"), at.clone()).unwrap();
            (r["frozen"].as_bool().unwrap(), r["stale"].as_bool().unwrap())
        };
        assert_eq!(status(&mut s), (true, false), "object {object}: frozen now");
        s.execute_checked("prop.set", json!({"layer": lid.0, "path": feather, "value": 7.0})).unwrap();
        assert_eq!(status(&mut s), (true, false), "object {object}: Feather changed after a Freeze made now: not stale");
        let steps = s.history.undo.len();
        let r = s.execute_checked(&format!("{prefix}.keepFrozen"), at.clone()).unwrap();
        assert_eq!(r["kept"].as_bool(), Some(false), "object {object}: nothing to keep: {r}");
        assert_eq!(s.history.undo.len(), steps, "object {object}: no step");
        // An older build's Freeze (no key form, a key no form gives), then the footage replaced.
        s.edit("old", None, |p, _| {
            let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
            let pr = g.get_mut(effectcraft_effects::roto::FROZEN).unwrap();
            let KV::Str(j) = &pr.value else { panic!("the Frozen parameter is a string") };
            let mut fc = effectcraft_effects::roto::FrozenCache::from_json(j).unwrap();
            fc.key = "0123456789abcdef".into();
            fc.form = 0;
            fc.frames.values_mut().for_each(|fr| fr.k.clear()); // No frame keys then
            pr.value = KV::Str(fc.to_json());
            Ok(())
        })
        .unwrap();
        assert_eq!(status(&mut s), (true, true), "object {object}: an older build's Freeze: stale");
        s.edit("replace", None, |p, _| {
            let item = p.items.values_mut().find_map(|it| if let ItemKind::Footage(f) = &mut it.kind { Some(f) } else { None }).unwrap();
            item.path = format!("cutout-2970-replaced-{object}.mov");
            item.duration = Tick::from_seconds_f64(3.0); // Other frames, not a copy
            Ok(())
        })
        .unwrap();
        assert_eq!(status(&mut s), (false, false), "object {object}: other footage: the frozen mattes are dropped, nothing offered");
    }
}

/// Every file is [`clip`] (an importer for Replace Footage).
struct Clips;

impl effectcraft_engine::Importer for Clips {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(clip(path))
    }
}

/// A Roto Brush 2.0 (`object` false) or an Object Matte on the disc, frozen over
/// frames 0-2: its uid and command prefix.
fn frozen_one(s: &mut Session, cid: ItemId, lid: LayerId, object: bool) -> (u64, &'static str) {
    let r = if object {
        let uid = object_matte(s, lid);
        s.execute_checked("objectMatte.freeze", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
        (uid, "objectMatte")
    } else {
        let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
        let uid = r["effect"].as_u64().unwrap();
        s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
        s.edit("2.0", None, |p, _| {
            p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap().get_mut("version").unwrap().value = KV::Enum(1);
            Ok(())
        })
        .unwrap();
        s.execute_checked("roto.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
        (uid, "roto")
    };
    wait_for_roto(s);
    r
}

/// Instance `uid`'s Input Key and Frozen parameter.
fn keys_of(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> (String, String) {
    let g = s.project.comp(cid).unwrap().layer(lid).unwrap().props.find_group(uid).unwrap();
    let st = |m: &str| match g.get(m).map(|p| &p.value) {
        Some(KV::Str(j)) => j.clone(),
        _ => String::new(),
    };
    (st(effectcraft_effects::roto::INPUT_KEY), st(effectcraft_effects::roto::FROZEN))
}

/// The footage item of the clip.
fn clip_item(s: &Session) -> ItemId {
    s.project.items.values().find(|it| matches!(&it.kind, ItemKind::Footage(f) if f.path.contains("2972"))).unwrap().id
}

/// The same frames from another file keep the frozen mattes: File ▸
/// Relink (`footage.relink`) and Replace Footage to a copy of the clip, the project opened from
/// another folder with the file offline and then edited, and a duplicate of the relinked layer all
/// keep the Input Key and the Frozen parameter, and the render shows the frozen half with no model
/// call (the model would now answer the other half). Roto Brush 2.0 and Object Matte.
#[test]
fn a_frozen_matte_holds_through_a_relink_a_replace_and_a_reload_with_the_file_offline() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let file = |dir: &str| {
            let path = effectcraft_engine::test_support::tmp_out(&format!("cutout2972/{dir}-{object}/clip-2972.mov"));
            std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
            std::fs::write(&path, b"the same frames").unwrap();
            path
        };
        let (a, b) = (file("a"), file("b"));
        let (mut s, cid, lid) = setup(&a, Cel(vec![(50.0, 60.0, 30.0)]));
        s.importer = Some(Arc::new(Clips));
        let (uid, prefix) = frozen_one(&mut s, cid, lid, object);
        let at = json!({"layer": lid.0, "effect": uid});
        let frozen = |s: &mut Session| s.execute_checked(&format!("{prefix}.status"), at.clone()).unwrap()["frozen"].as_bool().unwrap();
        assert!(frozen(&mut s), "object {object}: frozen");
        let kept = keys_of(&s, cid, lid, uid);
        let calls = m.calls.load(Ordering::SeqCst);
        m.flip.store(true, Ordering::SeqCst);
        let shows_frozen = |s: &Session, what: &str| {
            effectcraft_effects::roto::purge();
            let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
            for t in [0.0, 1.0, 2.0] {
                let img = r.comp_frame(cid, Tick::from_seconds_f64(t / FPS as f64));
                assert!(
                    img.data[60 * W as usize + 20][3] > 0.99 && img.data[60 * W as usize + 140][3] < 0.01,
                    "object {object}, {what}, frame {t}: the frozen half"
                );
            }
        };
        shows_frozen(&s, "frozen");
        let item = clip_item(&s);
        s.execute_checked("footage.relink", json!({"item": item.0, "path": b})).unwrap();
        assert!(matches!(&s.project.item(item).unwrap().kind, ItemKind::Footage(f) if f.path == b), "object {object}: relinked");
        assert_eq!(keys_of(&s, cid, lid, uid), kept, "object {object}: relinked to a copy: the Input Key and the frozen mattes stay");
        assert!(frozen(&mut s));
        shows_frozen(&s, "relinked");
        s.execute_checked("file.replaceFootage", json!({"item": item.0, "path": a})).unwrap();
        assert!(matches!(&s.project.item(item).unwrap().kind, ItemKind::Footage(f) if f.path == a), "object {object}: replaced");
        assert_eq!(keys_of(&s, cid, lid, uid), kept, "object {object}: replaced with a copy: the Input Key and the frozen mattes stay");
        shows_frozen(&s, "replaced");
        // A duplicate of the layer (its Input Key is the one stored before the relink).
        s.execute_checked("edit.duplicate", json!({"layers": [lid.0]})).unwrap();
        let comp = s.project.comp(cid).unwrap();
        let copy = comp.layers.iter().find(|l| l.id != lid && l.source == comp.layer(lid).unwrap().source).unwrap();
        let g = copy.effects().unwrap().groups().last().unwrap();
        let (copy_id, copy_uid) = (copy.id, g.uid);
        assert_eq!(keys_of(&s, cid, copy_id, copy_uid), kept, "object {object}: a duplicate keeps the frozen mattes");
        // Saved, then opened from another folder with the file offline, and edited.
        let mut p = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|it| &mut it.kind) {
            f.path = "D:/Elsewhere/clip-2972.mov".into();
            f.missing = true;
        }
        let mut again = Session { project: Arc::new(p), footage: s.footage.clone(), ..Default::default() };
        again.execute_checked("comp.open", json!({"comp": cid.0})).unwrap();
        again
            .edit("rename", None, |p, _| {
                p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().name = "Renamed".into();
                Ok(())
            })
            .unwrap();
        assert_eq!(keys_of(&again, cid, lid, uid), kept, "object {object}: opened with the file offline, then edited: still frozen");
        shows_frozen(&again, "offline");
        assert_eq!(m.calls.load(Ordering::SeqCst), calls, "object {object}: no model call");
    }
}

/// Other frames still drop the frozen mattes, as before: a trim of the layer's In
/// point, Interpret Footage ▸ Conform Frame Rate, and a frozen effect pasted on a layer of other
/// footage. Roto Brush 2.0 and Object Matte.
#[test]
fn a_frozen_matte_is_dropped_by_other_frames_and_on_other_footage() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2972-other-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        let (uid, _) = frozen_one(&mut s, cid, lid, object);
        let frozen = |s: &Session, l: LayerId, u: u64| !keys_of(s, cid, l, u).1.is_empty();
        assert!(frozen(&s, lid, uid), "object {object}: frozen");
        s.edit("trim", None, |p, _| {
            p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().in_point = Tick::from_seconds_f64(0.1);
            Ok(())
        })
        .unwrap();
        assert!(!frozen(&s, lid, uid), "object {object}: a trimmed In point: other frames");
        s.execute_checked("edit.undo", json!({})).unwrap();
        assert!(frozen(&s, lid, uid));
        s.edit("conform", None, |p, _| {
            for it in p.items.values_mut() {
                if let ItemKind::Footage(f) = &mut it.kind {
                    f.native_rate = Some(f.frame_rate);
                    f.frame_rate = FrameRate::new(20, 1);
                }
            }
            Ok(())
        })
        .unwrap();
        assert!(!frozen(&s, lid, uid), "object {object}: a conformed frame rate: other frames");
        s.execute_checked("edit.undo", json!({})).unwrap();
        assert!(frozen(&s, lid, uid));
        // Pasted on a layer of other footage.
        let other = s
            .edit("other", None, |p, _| {
                let mut f = clip(&format!("cutout-2972-elsewhere-{object}.mov"));
                f.duration = Tick::from_seconds_f64(3.0);
                let item = p.add_item("other", Label::Aqua, None, ItemKind::Footage(f));
                let comp = p.comp(cid).unwrap().clone();
                let l = build::layer(p, &comp, "Other", LayerSource::Footage { item }, (W, H), None);
                let id = l.id;
                p.comp_mut(cid).unwrap().layers.insert(0, l);
                Ok(id)
            })
            .unwrap();
        s.execute_checked("effect.copy", json!({"layer": lid.0, "effect": uid})).unwrap();
        s.execute_checked("effect.paste", json!({"layers": [other.0]})).unwrap();
        let g = s.project.comp(cid).unwrap().layer(other).unwrap().effects().unwrap().groups().last().unwrap().uid;
        assert!(!frozen(&s, other, g), "object {object}: pasted on other footage: not frozen");
        assert!(frozen(&s, lid, uid), "object {object}: the original stays frozen");
    }
}

/// An image sequence's frames are its numbering, not its file names: the
/// same files in another folder, numbered from elsewhere, keep the frozen matte; the same count of
/// files over the same span with the gap moved (other frames shown as the placeholder) drops it.
#[test]
fn a_frozen_matte_on_a_sequence_follows_its_numbering_not_its_names() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    let m = Arc::new(HalfModel::default());
    let _slot = ModelSlot::install(&m);
    let (mut s, cid, lid) = setup("cutout-2972-sequence.mov", Cel(vec![(50.0, 60.0, 30.0)]));
    // 20 files over frames 1-21, 11 missing.
    let files =
        |dir: &str, from: i64, gap: i64| -> Vec<String> { (from..=from + 20).filter(|n| *n != from + gap).map(|n| format!("{dir}/shot_{n:04}.png")).collect() };
    let set = |s: &mut Session, seq: Vec<String>| {
        s.edit("sequence", None, |p, _| {
            for it in p.items.values_mut() {
                if let ItemKind::Footage(f) = &mut it.kind {
                    f.kind = FootageKind::Sequence;
                    f.path = seq[0].clone();
                    f.sequence = seq.clone();
                }
            }
            Ok(())
        })
        .unwrap();
    };
    set(&mut s, files("C:/a", 1, 10));
    let (uid, _) = frozen_one(&mut s, cid, lid, false);
    let frozen = |s: &Session| !keys_of(s, cid, lid, uid).1.is_empty();
    assert!(frozen(&s), "frozen");
    set(&mut s, files("D:/b", 101, 10));
    assert!(frozen(&s), "the same frames in another folder, numbered from 101: still frozen");
    set(&mut s, files("D:/b", 101, 14));
    assert!(!frozen(&s), "the gap moved: other frames");
}

/// A Freeze with an animated matte setting (Feather keyed 0, 6, 12 on frames 0-2):
/// each frame is cut and keyed with its own Feather, so every frame renders the frozen matte, which
/// is what the live cut gave there, with no model call (the model would now answer the other half);
/// Feather edited at frame 2's keyframe after the Freeze re-cuts frame 2 only. Roto Brush 2.0 and
/// Object Matte.
#[test]
fn a_freeze_with_an_animated_feather_is_used_on_every_frame() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = crate::tests_cutout::turn();
    for object in [false, true] {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2972-feather-{object}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        let (uid, prefix, feather) = if object {
            (object_matte(&mut s, lid), "objectMatte", "effects/#1/objectMatte/feather")
        } else {
            let r = s.execute_checked("roto.stroke", json!({"layer": lid.0, "points": [[40, 60], [60, 60]], "radius": 6})).unwrap();
            let uid = r["effect"].as_u64().unwrap();
            s.execute_checked("roto.span", json!({"layer": lid.0, "end": 2})).unwrap();
            s.edit("2.0", None, |p, _| {
                p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap().get_mut("version").unwrap().value = KV::Enum(1);
                Ok(())
            })
            .unwrap();
            (uid, "roto", "effects/#1/rotoBrushMatte/feather")
        };
        for (f, v) in [(0, 0.0), (1, 6.0), (2, 12.0)] {
            s.execute_checked("prop.addKey", json!({"layer": lid.0, "path": feather, "time": f as f64 / FPS as f64, "value": v})).unwrap();
        }
        let alphas = |s: &Session| -> Vec<Vec<f32>> {
            effectcraft_effects::roto::purge();
            let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
            (0..3).map(|f| r.comp_frame(cid, Tick::from_seconds_f64(f as f64 / FPS as f64)).data.iter().map(|p| p[3]).collect()).collect()
        };
        let live = alphas(&s);
        assert!(live[0] != live[1] && live[1] != live[2], "object {object}: the Feather moves the matte");
        s.execute_checked(&format!("{prefix}.freeze"), json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
        wait_for_roto(&mut s);
        assert_eq!(s.execute_checked(&format!("{prefix}.status"), json!({"layer": lid.0, "effect": uid})).unwrap()["frozen"], true);
        let calls = m.calls.load(Ordering::SeqCst);
        m.flip.store(true, Ordering::SeqCst);
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1.5 / 255.0);
        let frozen = alphas(&s);
        for f in 0..3 {
            assert!(same(&frozen[f], &live[f]), "object {object}, frame {f}: the frozen matte is the live cut with that frame's Feather");
        }
        assert_eq!(m.calls.load(Ordering::SeqCst), calls, "object {object}: no model call");
        s.execute_checked("prop.addKey", json!({"layer": lid.0, "path": feather, "time": 0.2, "value": 3.0})).unwrap();
        let edited = alphas(&s);
        for f in 0..2 {
            assert!(same(&edited[f], &live[f]), "object {object}, frame {f}: still frozen");
        }
        let row = 60 * W as usize;
        assert!(edited[2][row + 20] < 0.01 && edited[2][row + 140] > 0.99, "object {object}: frame 2 re-cut (the model's other half)");
        assert!(m.calls.load(Ordering::SeqCst) > calls, "object {object}: frame 2's cut asked the model");
    }
}

/// wide-gamut working spaces (ACEScg is linear by definition).
const WIDE: [(effectcraft_color::ColorSpace, bool); 3] =
    [(effectcraft_color::ColorSpace::AcesCg, false), (effectcraft_color::ColorSpace::DisplayP3, true), (effectcraft_color::ColorSpace::Rec2020, false)];

fn go_wide(s: &mut Session, (ws, linear): (effectcraft_color::ColorSpace, bool)) {
    s.edit("space", None, |p, _| {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        p.settings.working_space = Some(ws);
        p.settings.linearize = linear;
        Ok(())
    })
    .unwrap();
}

/// The engine's paths take the project's working space, not only its `linear`: in a
/// wide-gamut project Remove Background's matte and SAM (the pick job) see the clip's sRGB colour.
#[test]
fn cutout_a_wide_gamut_working_space_sends_the_models_srgb_frames() {
    let _turn = crate::tests_cutout::turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let _slots = Slots;
    for (i, space) in WIDE.into_iter().enumerate() {
        ai_matte::purge();
        let matter = Arc::new(Seen::default());
        let sam = Arc::new(Seen::default());
        ai_matte::set_matter(Some(Arc::new(SeenMatte(matter.clone()))));
        effectcraft_render::cutout_model::set_model(Some(Arc::new(SeenSam(sam.clone()))));
        let (mut s, cid, lid) = setup(&format!("cutout-2964-wide-{i}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        go_wide(&mut s, space);
        let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "allCharacters", "wait": true})).unwrap();
        let uid = r["effect"].as_u64().unwrap();
        set_assist(&mut s, cid, lid, uid, 1);
        ai_matte::purge();
        s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [50, 60], "wait": true})).unwrap();
        let (m, a) = (matter.0.lock().unwrap().clone(), sam.0.lock().unwrap().clone());
        assert!(m.len() >= 2 && !a.is_empty(), "{space:?}: All Characters and Animation Assist read the matte, SAM the frame: {m:?} {a:?}");
        for v in m.iter().chain(&a) {
            assert!((v - SKIN[0]).abs() < 0.01, "{space:?}: the model saw {v}, not {}", SKIN[0]);
        }
    }
}

/// Object Matte's job and render in a wide-gamut project: the model sees sRGB
/// colour, the keys are the space's own, and the render finds what the job stored.
#[test]
fn object_matte_in_a_wide_gamut_project_tracks_on_srgb_frames_and_the_render_takes_them() {
    let _turn = crate::tests_cutout::turn();
    for (i, space) in WIDE.into_iter().enumerate() {
        let m = Arc::new(HalfModel::default());
        let _slot = ModelSlot::install(&m);
        let (mut s, cid, lid) = setup(&format!("cutout-2964-om-{i}.mov"), Cel(vec![(50.0, 60.0, 30.0)]));
        let uid = object_matte(&mut s, lid);
        go_linear(&mut s);
        let linear = s.roto_keys(cid, lid, uid).unwrap();
        go_wide(&mut s, space);
        assert_ne!(s.roto_keys(cid, lid, uid).unwrap(), linear, "{space:?}: its frames are its own");
        s.execute_checked("objectMatte.propagate", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
        let seen = m.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3, "{space:?}: {seen:?}");
        for v in &seen {
            assert!((v - SKIN[0]).abs() < 0.01, "{space:?}: the model saw {v}, not {}", SKIN[0]);
        }
        let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
        for f in 0..3 {
            let img = r.comp_frame(cid, Tick::from_seconds_f64((f as f64 + 0.25) / FPS as f64));
            assert!(img.data[60 * W as usize + 20][3] > 0.99 && img.data[60 * W as usize + 140][3] < 0.01, "{space:?}, frame {f}: the model's half");
        }
        assert_eq!(m.calls.load(Ordering::SeqCst), 3, "{space:?}: the render's keys are the job's");
    }
}
