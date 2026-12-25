//! propagation's passes and runner with a mock model that propagates.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_effects::autocutout::{Anchor, Object, Prompt};

use super::*;
use crate::cutout_model::Decoded;

/// A mock that propagates: every mask is full except its first pixel, which holds the pass's seed
/// frame (so a test reads which pass made it); it reads each frame's pixels as the worker's host
/// does, and records its passes.
#[derive(Default)]
pub struct PropMock {
    pub passes: Mutex<Vec<(i64, bool, usize)>>,
}

const W: u32 = 16;
const H: u32 = 8;

fn mask_of(seed: i64) -> Mask {
    let mut matte = vec![255u8; (W * H) as usize];
    matte[0] = seed as u8;
    Mask { w: W as usize, h: H as usize, matte, ..Default::default() }
}

impl CutoutModel for PropMock {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Ok(Decoded { mask: mask_of(255), logits: vec![0.0; 256 * 256], iou: 1.0 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.passes.lock().unwrap().push((pass.seed, pass.backward, pass.frames.len()));
        for f in &pass.frames {
            (src.pixels)(*f).ok_or(PassError::Failed("no pixels".into()))?;
            if !out(PassFrame { index: *f, mask: mask_of(pass.seed), iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

fn anchor(frame: i64, x: f32) -> Anchor {
    Anchor { frame, object: 1, points: vec![Prompt { x, y: 2.0, positive: true }], ..Default::default() }
}

fn data() -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), visible: true, ..Default::default() }],
        anchors: vec![anchor(10, 4.0), anchor(40, 5.0)],
        ..Default::default()
    }
}

fn work(d: &CutoutData, stamp: u64) -> LayerWork<'_> {
    LayerWork { data: d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 60], playhead: None, class: PassClass::User, animation: &|_| false }
}

fn pixels(_: i64) -> Option<Arc<Image>> {
    Some(Arc::new(Image::new(W, H)))
}

fn no_embedding(_: i64) -> Option<Arc<Embedding>> {
    None
}

fn never() -> bool {
    false
}

fn src() -> PassSource<'static> {
    PassSource { pixels: &pixels, embedding: &no_embedding, cancel: &never }
}

fn stored(d: &CutoutData, stamp: u64, f: i64) -> Option<Arc<Mask>> {
    cutout_store::mask(&req_of(d, stamp, f, "sam2.1-tiny", 1)?)
}

fn run(m: &Arc<dyn CutoutModel>, d: &CutoutData, stamp: u64) -> Report {
    run_layer(m, &work(d, stamp), &src(), &Ticket::local(), &|| false, &mut |_, _| {}).unwrap()
}

/// Anchors at 10 and 40 over frames 0-60: back from 10 to the start, both ways between them,
/// forward from 40 to the end; the playhead's pass goes first.
#[test]
fn every_segment_gets_its_passes_both_ways() {
    let d = data();
    let p = passes(&d, [0, 60], None);
    let shape: Vec<(i64, bool, i64, i64)> = p.iter().map(|x| (x.seed, x.backward, x.frames[0], *x.frames.last().unwrap())).collect();
    assert_eq!(shape, [(10, true, 9, 0), (10, false, 11, 39), (40, true, 39, 11), (40, false, 41, 60)]);
    assert_eq!(p[1].governed(&d), (11..=25).collect::<Vec<_>>());
    assert_eq!(p[2].governed(&d), (26..=39).rev().collect::<Vec<_>>());
    let first = passes(&d, [0, 60], Some(50));
    assert_eq!((first[0].seed, first[0].backward), (40, false));
    // A span narrows the open ends.
    let narrow = passes(&d, [5, 45], None);
    assert_eq!((narrow[0].frames[0], *narrow[0].frames.last().unwrap()), (9, 5));
    assert_eq!(*narrow[3].frames.last().unwrap(), 45);
}

/// The nearest anchor governs: frame 25 comes from 10's pass, 26 from 40's; the other pass's
/// mask gives the frame's disagreement.
#[test]
fn the_nearest_anchor_governs_each_frame() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x1510_0001;
    let rep = run(&m, &d, stamp);
    assert_eq!((rep.passes, rep.skipped, rep.fallback), (4, 0, 0));
    assert_eq!(rep.ready, rep.total);
    assert_eq!(rep.total, 61);
    assert_eq!(stored(&d, stamp, 25).unwrap().matte[0], 10);
    assert_eq!(stored(&d, stamp, 26).unwrap().matte[0], 40);
    assert_eq!(stored(&d, stamp, 5).unwrap().matte[0], 10);
    assert_eq!(stored(&d, stamp, 55).unwrap().matte[0], 40);
    let r25 = req_of(&d, stamp, 25, "sam2.1-tiny", 1).unwrap();
    let dis = cutout_store::disagreement(&r25).expect("both passes ran over frame 25");
    assert!(dis > 0.99, "{dis}");
    // Nothing left to do: a second run sends nothing.
    let rep = run(&m, &d, stamp);
    assert_eq!((rep.passes, rep.skipped), (0, 4));
}

/// A prompt edit on anchor 40 re-runs the passes of 10-40 and 40-end only: the frames before 10
/// keep their keys and aren't sent again.
#[test]
fn a_prompt_edit_on_one_anchor_reruns_only_the_passes_next_to_it() {
    let mock = Arc::new(PropMock::default());
    let m: Arc<dyn CutoutModel> = mock.clone();
    let mut d = data();
    let stamp = 0x1510_0002;
    run(&m, &d, stamp);
    let key5 = cutout_store::mask_key(&req_of(&d, stamp, 5, "sam2.1-tiny", 1).unwrap());
    mock.passes.lock().unwrap().clear();
    d.anchors[1].points[0].x = 7.0;
    let rep = run(&m, &d, stamp);
    let mut ran: Vec<(i64, bool)> = mock.passes.lock().unwrap().iter().map(|p| (p.0, p.1)).collect();
    ran.sort();
    assert_eq!(ran, [(10, false), (40, false), (40, true)]);
    assert_eq!(rep.skipped, 1);
    assert_eq!(cutout_store::mask_key(&req_of(&d, stamp, 5, "sam2.1-tiny", 1).unwrap()), key5, "frames before 10 keep their keys");
}

/// A pass whose frames were read once an AI step had failed keeps none of its masks; the
/// passes finished before it keep theirs.
#[test]
fn a_pass_that_read_frames_without_a_failed_ai_step_keeps_nothing() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x1510_0003;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 30 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let rep = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    assert!(stored(&d, stamp, 5).is_some(), "the pass back from 10 finished before the failure");
    assert!(stored(&d, stamp, 20).is_none(), "the pass forward from 10 read frame 30 after the failure");
    assert!(stored(&d, stamp, 45).is_none(), "no later pass ran");
}

/// 3388 on an anchor: a decode of an anchor frame read once an AI step had
/// failed keeps neither its mask nor the embedding and logits it made (the next run's anchor and
/// passes would start from them).
#[test]
fn a_degraded_anchor_keeps_no_embedding_or_logits() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x1510_0005;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 10 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let rep = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    assert!(stored(&d, stamp, 10).is_none());
    assert!(cutout_store::embedding(stamp, 10, "sam2.1-tiny").is_none(), "the anchor's embedding isn't kept");
    assert!(cutout_model::logits(stamp, 1, 10, "sam2.1-tiny", d.anchors[0].prompt_hash()).is_none(), "nor its logits");
    // A clean run makes them.
    run(&m, &d, stamp);
    assert!(cutout_store::embedding(stamp, 10, "sam2.1-tiny").is_some());
}

/// A cancel stops the run; the masks stored before it stay.
#[test]
fn a_cancel_keeps_the_finished_frames() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x1510_0004;
    let n = AtomicUsize::new(0);
    let r = run_layer(&m, &work(&d, stamp), &src(), &Ticket::local(), &|| n.load(Ordering::SeqCst) >= 6, &mut |_, _| {
        n.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(r.unwrap_err(), CANCELLED);
    assert!(stored(&d, stamp, 9).is_some() && stored(&d, stamp, 10).is_some());
    assert!(stored(&d, stamp, 50).is_none());
}

/// A frame whose mask's area jumps is a problem ("area"), and the IoU estimates
/// the model gave are kept with the masks.
#[test]
fn cutout_problem_frames_come_from_the_stored_masks() {
    let d = data();
    let stamp = 0x1520_0100;
    let model = "sam2.1-tiny";
    for f in 0..=20 {
        let r = req_of(&d, stamp, f, model, 1).unwrap();
        // A quarter of the frame, but frame 12 covers all of it.
        let matte = (0..(W * H) as usize).map(|i| if f == 12 || i % W as usize >= 12 { 255 } else { 0 }).collect();
        cutout_store::put_mask(&r, Mask { w: W as usize, h: H as usize, matte, ..Default::default() }).unwrap();
        cutout_store::note_iou(&r, if f == 3 { 0.5 } else { 0.95 });
    }
    let p = problems(&d, [0, 20], stamp, model);
    let frames: Vec<(i64, Vec<&str>)> = p.iter().map(|(_, p)| (p.frame, p.reasons.iter().map(|r| r.key()).collect())).collect();
    assert_eq!(frames, [(3, vec!["iou"]), (12, vec!["area"])], "{p:?}");
    assert_eq!(cutout_store::iou(&req_of(&d, stamp, 3, model, 1).unwrap()), Some(0.5));
    // Frames without a mask aren't judged.
    assert!(problems(&d, [30, 39], stamp, model).is_empty());
}

/// 3388 on the problem frames: a pass that read frames without a failed AI
/// step keeps none of the stats it noted (the IoU estimates of the masks it lost, its masks of
/// the frames it doesn't govern, waiting to be compared), and neither does a degraded anchor;
/// the pass that finished before the failure keeps its own.
#[test]
fn a_degraded_pass_keeps_no_problem_frame_stats() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x1520_0105;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 30 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let rep = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    let r = |f: i64| req_of(&d, stamp, f, "sam2.1-tiny", 1).unwrap();
    assert_eq!(cutout_store::iou(&r(5)), Some(0.9), "the pass back from 10 finished before the failure");
    assert_eq!(cutout_store::iou(&r(20)), None, "the degraded pass's estimate went with its mask");
    // Its mask of frame 27 (governed by the anchor at 40) isn't compared with a later one.
    cutout_store::note_pass_mask(&r(27), Arc::new(mask_of(40)), true);
    assert_eq!(cutout_store::disagreement(&r(27)), None);

    // A degraded anchor's IoU estimate goes with its mask.
    let stamp = 0x1520_0106;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 10 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let rep = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    assert_eq!(cutout_store::iou(&req_of(&d, stamp, 10, "sam2.1-tiny", 1).unwrap()), None);
}

/// [`PropMock`] that notes the mask [`cutout_store::epoch`] after each frame
/// it hands over (after the runner stored or refused it).
#[derive(Default)]
struct EpochMock {
    inner: PropMock,
    last: Mutex<u64>,
}

impl CutoutModel for EpochMock {
    fn embed(&self, model: &str, img: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        self.inner.embed(model, img, key, viewer)
    }
    fn decode(&self, model: &str, emb: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        self.inner.decode(model, emb, key, size, d, viewer)
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        for f in &pass.frames {
            (src.pixels)(*f).ok_or(PassError::Failed("no pixels".into()))?;
            let more = out(PassFrame { index: *f, mask: mask_of(pass.seed), iou: 0.9, occluded: false, embedding: None });
            *self.last.lock().unwrap() = cutout_store::epoch();
            if !more {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

/// The masks a degraded pass drops bump the mask
/// epoch, so the viewer's and the layer cache's frames drawn from them before the failure was
/// noticed are drawn again (they'd show the dropped mask). (Under parallel tests another test's
/// mask can bump it too: this never fails falsely; alone it fails without the bump.)
#[test]
fn a_degraded_pass_re_keys_the_frames_drawn_from_its_masks() {
    let mock = Arc::new(EpochMock::default());
    let m: Arc<dyn CutoutModel> = mock.clone();
    let d = data();
    let stamp = 0x2940_0001;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 30 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let rep = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    assert!(stored(&d, stamp, 20).is_none(), "the degraded pass's masks are gone");
    let last = *mock.last.lock().unwrap();
    assert!(cutout_store::epoch() > last, "forgetting them bumped the epoch ({} vs {last})", cutout_store::epoch());
}

/// The same for a degraded anchor's decode (`forget_anchor`: the runner's
/// and `cutout.pick`'s).
#[test]
fn forgetting_a_degraded_anchor_re_keys_the_frames_drawn_from_it() {
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x2940_0002;
    let px = || pixels(10);
    let made = cutout_model::decode_anchor(m.as_ref(), &d, "sam2.1-tiny", 1, 10, stamp, (W, H), &px, None, false).unwrap();
    assert!(stored(&d, stamp, 10).is_some());
    let before = cutout_store::epoch();
    forget_anchor(&made);
    assert!(stored(&d, stamp, 10).is_none());
    assert!(cutout_store::epoch() > before, "the anchor's mask went: the epoch moved");
}

/// A model whose encoder runs but whose decoder fails.
struct DecodeFails;

impl CutoutModel for DecodeFails {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Err("the decoder failed".into())
    }
}

/// 3388 when the anchor's decode fails after its frame was read with a
/// failed AI step: the embedding the encoder made from that read isn't kept either (the next click
/// would decode from it without reading the frame again, and keep its mask).
#[test]
fn a_failed_decode_of_a_degraded_anchor_keeps_no_embedding() {
    let m: Arc<dyn CutoutModel> = Arc::new(DecodeFails);
    let d = data();
    let stamp = 0x2940_0003;
    let ticket = Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 10 {
            ai::with_ticket(t.clone(), ai::note_unkept_step_failure);
        }
        Some(Arc::new(Image::new(W, H)))
    };
    let src = PassSource { pixels: &px, embedding: &no_embedding, cancel: &never };
    let r = run_layer(&m, &work(&d, stamp), &src, &ticket, &|| false, &mut |_, _| {});
    assert!(r.is_err());
    assert!(cutout_store::embedding(stamp, 10, "sam2.1-tiny").is_none(), "the degraded read's embedding isn't kept");
    // A clean read's embedding stays when the decoder fails (it's fine to decode from later).
    let r = run_layer(&m, &work(&d, stamp), &self::src(), &Ticket::local(), &|| false, &mut |_, _| {});
    assert!(r.is_err());
    assert!(cutout_store::embedding(stamp, 10, "sam2.1-tiny").is_some());
}

/// A mock whose decode depends on its mask prompt, as a real one does: the logits are the point
/// count plus half the prompt's value, and the mask's first pixel shows them.
#[derive(Default)]
struct Seeded {
    decoded_from: Mutex<Vec<Option<f32>>>,
    passes_from: Mutex<Vec<Option<f32>>>,
}

impl CutoutModel for Seeded {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        let from = d.mask_input.as_ref().map(|v| v[0]);
        self.decoded_from.lock().unwrap().push(from);
        let l = d.points.len() as f32 + from.unwrap_or(0.0) / 2.0;
        Ok(Decoded { mask: mask_of((l * 10.0) as i64), logits: vec![l; 256 * 256], iou: 1.0 })
    }
    fn propagate(&self, pass: &PassReq, _: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.passes_from.lock().unwrap().push(pass.prompt.mask_input.as_ref().map(|v| v[0]));
        for f in &pass.frames {
            out(PassFrame { index: *f, mask: mask_of(pass.seed), iou: 0.9, occluded: false, embedding: None });
        }
        Ok(())
    }
    fn can_propagate(&self, _: &str) -> bool {
        true
    }
}

/// Two clicks, a restart, the masks gone, a run: the anchor's
/// decode starts from what the second click's did, so the mask is the same (and the logits don't
/// drift); the passes start from the anchor's logits. Prompts with no entry fall back as before.
#[test]
fn cutout_a_many_click_anchor_redecodes_to_the_same_mask_after_a_restart() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::temp_dir().join(format!("ec-cutout-redo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    effectcraft_cachestore::set_root(Some(&dir));
    let (model, stamp) = ("sam2.1-tiny", 0x2956_0002);
    let seeded = Arc::new(Seeded::default());
    let m: Arc<dyn CutoutModel> = seeded.clone();
    let one = CutoutData { anchors: vec![anchor(10, 4.0)], ..data() };
    let mut two = one.clone();
    two.anchors[0].points.push(Prompt { x: 9.0, y: 2.0, positive: false });
    let px = || pixels(10);
    let h1 = one.anchors[0].prompt_hash();
    cutout_model::decode_anchor(m.as_ref(), &one, model, 1, 10, stamp, (W, H), &px, None, false).unwrap();
    let made = cutout_model::decode_anchor(m.as_ref(), &two, model, 1, 10, stamp, (W, H), &px, Some(h1), false).unwrap();
    let r = req_of(&two, stamp, 10, model, 1).unwrap();
    let before = cutout_store::mask(&r).unwrap().matte.clone();
    let logits_before = cutout_model::logits(stamp, 1, 10, model, made.prompts).unwrap();
    // A restart: nothing in RAM, the mask evicted.
    cutout_model::forget_logits_in_ram(stamp);
    cutout_store::forget_masks([cutout_store::mask_key(&r)]);
    assert!(cutout_store::mask(&r).is_none());
    seeded.decoded_from.lock().unwrap().clear();
    let run_span = |d: &CutoutData, span: [i64; 2]| {
        let w = LayerWork { span, ..work(d, stamp) };
        run_layer(&m, &w, &src(), &Ticket::local(), &|| false, &mut |_, _| {}).unwrap()
    };
    run_span(&two, [10, 11]);
    let decoded = seeded.decoded_from.lock().unwrap().clone();
    let (after, passes) = (cutout_store::mask(&r).map(|m| m.matte.clone()), seeded.passes_from.lock().unwrap().clone());
    let logits_after = cutout_model::logits(stamp, 1, 10, model, made.prompts);
    // Other prompts (an undo after the restart): prompts only, as before.
    let other = CutoutData { anchors: vec![anchor(10, 6.0)], ..data() };
    seeded.decoded_from.lock().unwrap().clear();
    run_span(&other, [10, 10]);
    let fell_back = seeded.decoded_from.lock().unwrap().clone();
    effectcraft_cachestore::set_root(None);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(decoded, [Some(1.0)], "the prompt the second click's decode started from");
    assert_eq!(after, Some(before), "the same mask");
    assert_eq!(logits_after, Some(logits_before), "no drift");
    assert_eq!(passes, [Some(2.5)], "the pass starts from the anchor's logits");
    assert_eq!(fell_back, [None]);
}

/// Only the anchor's logits evicted (its mask still cached): an anchor with
/// a stored mask prompt is decoded again from that prompt before the passes, so they start from
/// the logits the viewer's decode made (not from the prompt), and the progress counts its frame
/// once. An older project's refined anchor (no stored prompt) keeps its cached mask.
#[test]
fn cutout_evicted_anchor_logits_are_made_again_from_the_stored_prompt() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (model, stamp) = ("sam2.1-tiny", 0x2642_0001);
    let seeded = Arc::new(Seeded::default());
    let m: Arc<dyn CutoutModel> = seeded.clone();
    let mut d = CutoutData { anchors: vec![anchor(10, 4.0)], ..data() };
    d.anchors[0].base = Some(effectcraft_track::cutout::model::encode_base(&[1.0; 256 * 256]));
    let b = effectcraft_track::cutout::model::decode_base(d.anchors[0].base.as_deref().unwrap()).unwrap()[0];
    let px = || pixels(10);
    let run_span = |d: &CutoutData, progress: &mut Vec<(usize, usize)>| {
        let w = LayerWork { span: [10, 11], ..work(d, stamp) };
        run_layer(&m, &w, &src(), &Ticket::local(), &|| false, &mut |r, t| progress.push((r, t))).unwrap()
    };
    // The viewer's decode, then its logits evicted (RAM and disk), the mask kept.
    let made = cutout_model::decode_anchor(m.as_ref(), &d, model, 1, 10, stamp, (W, H), &px, None, true).unwrap();
    cutout_model::forget_logits(stamp, 1, 10, model);
    assert!(stored(&d, stamp, 10).is_some());
    seeded.decoded_from.lock().unwrap().clear();
    seeded.passes_from.lock().unwrap().clear();
    let mut progress = vec![];
    let rep = run_span(&d, &mut progress);
    let (decoded, passes) = (seeded.decoded_from.lock().unwrap().clone(), seeded.passes_from.lock().unwrap().clone());
    assert_eq!(decoded, [Some(b)], "decoded again from the stored prompt");
    assert_eq!(passes, [Some(1.0 + b / 2.0)], "the pass starts from the anchor's logits");
    assert!(cutout_model::logits(stamp, 1, 10, model, made.prompts).is_some());
    assert_eq!((rep.ready, rep.total), (2, 2));
    assert_eq!(progress.first(), Some(&(1, 2)), "{progress:?}");
    assert!(progress.windows(2).all(|p| p[0].0 <= p[1].0) && progress.iter().all(|(r, t)| r <= t), "{progress:?}");
    // An older refined anchor: two clicks, no stored prompt: its cached mask stays.
    let mut old = CutoutData { anchors: vec![anchor(10, 4.0)], ..data() };
    old.anchors[0].points.push(Prompt { x: 9.0, y: 2.0, positive: false });
    let stamp_old = stamp + 1;
    let w = LayerWork { span: [10, 11], ..work(&old, stamp_old) };
    cutout_model::decode_anchor(m.as_ref(), &old, model, 1, 10, stamp_old, (W, H), &px, None, true).unwrap();
    cutout_model::forget_logits(stamp_old, 1, 10, model);
    seeded.decoded_from.lock().unwrap().clear();
    run_layer(&m, &w, &src(), &Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    assert!(seeded.decoded_from.lock().unwrap().is_empty(), "no decode");
}

/// A mock whose run the test sets: every mask covers the first `cover` columns; every IoU estimate
/// is `iou`, frame `low`'s 0.3.
struct Runs {
    run: Mutex<(usize, f32, i64)>,
}

fn columns(cover: usize) -> Mask {
    let matte = (0..(W * H) as usize).map(|i| if i % (W as usize) < cover { 255 } else { 0 }).collect();
    Mask { w: W as usize, h: H as usize, matte, ..Default::default() }
}

impl Runs {
    fn new() -> Arc<Runs> {
        Arc::new(Runs { run: Mutex::new((W as usize, 0.95, -1)) })
    }
    fn set(&self, cover: usize, iou: f32, low: i64) {
        *self.run.lock().unwrap() = (cover, iou, low);
    }
}

impl CutoutModel for Runs {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        let (cover, iou, _) = *self.run.lock().unwrap();
        Ok(Decoded { mask: columns(cover), logits: vec![0.0; 256 * 256], iou })
    }
    fn propagate(&self, pass: &PassReq, _: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        let (cover, iou, low) = *self.run.lock().unwrap();
        for f in &pass.frames {
            if !out(PassFrame { index: *f, mask: columns(cover), iou: if *f == low { 0.3 } else { iou }, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
    fn can_propagate(&self, _: &str) -> bool {
        true
    }
}

const MODEL: &str = "sam2.1-tiny";

fn covered(d: &CutoutData, stamp: u64, f: i64) -> usize {
    stored(d, stamp, f).expect("a mask").matte.iter().filter(|v| **v >= 128).count() / H as usize
}

fn forget_frames(d: &CutoutData, stamp: u64, frames: &[i64]) {
    cutout_store::forget_masks(frames.iter().map(|f| cutout_store::mask_key(&req_of(d, stamp, *f, MODEL, 1).unwrap())));
}

fn listed(d: &CutoutData, span: [i64; 2], stamp: u64) -> Vec<(i64, Vec<&'static str>)> {
    problems(d, span, stamp, MODEL).iter().map(|(_, p)| (p.frame, p.reasons.iter().map(|r| r.key()).collect())).collect()
}

/// Both passes between two anchors run again over frames that have their masks (each frame's
/// governing pass first or second): every frame's mask, IoU estimate and agreement are the new
/// run's, a frame that had no mask is no different, and the problem frames are the new run's.
#[test]
fn cutout_two_passes_over_made_frames_leave_one_runs_mask_and_stats() {
    let runs = Runs::new();
    let m: Arc<dyn CutoutModel> = runs.clone();
    let d = data();
    let stamp = 0x2962_0001;
    let r = |f: i64| req_of(&d, stamp, f, MODEL, 1).unwrap();
    runs.set(W as usize, 0.95, 15);
    run(&m, &d, stamp);
    assert_eq!(listed(&d, [13, 37], stamp), [(15, vec!["iou"])]);
    forget_frames(&d, stamp, &[20, 30]);

    runs.set(8, 0.9, 17);
    let rep = run(&m, &d, stamp);
    assert_eq!((rep.passes, rep.skipped), (2, 2), "{rep:?}");
    for f in [15, 20, 25, 26, 30, 35] {
        assert_eq!(covered(&d, stamp, f), 8, "frame {f}: the new run's mask");
        assert_eq!(cutout_store::iou(&r(f)), Some(0.9), "frame {f}: its IoU estimate");
        assert_eq!(cutout_store::disagreement(&r(f)), Some(1.0), "frame {f}: the new run's two passes agree");
    }
    assert_eq!((covered(&d, stamp, 5), cutout_store::iou(&r(5))), (W as usize, Some(0.95)), "no pass covered frame 5");
    assert_eq!(listed(&d, [13, 37], stamp), [(17, vec!["iou"])], "the masks on show");
}

/// Only one of the two passes runs again: the frames it governs take the new run's mask and IoU,
/// their old agreement goes with their old mask; the frames it doesn't govern keep their mask and
/// everything noted about it.
#[test]
fn cutout_one_pass_over_made_frames_judges_no_kept_mask() {
    let runs = Runs::new();
    let m: Arc<dyn CutoutModel> = runs.clone();
    let d = data();
    let stamp = 0x2962_0002;
    let r = |f: i64| req_of(&d, stamp, f, MODEL, 1).unwrap();
    run(&m, &d, stamp);
    forget_frames(&d, stamp, &[20]);

    runs.set(8, 0.3, -1);
    let rep = run(&m, &d, stamp);
    assert_eq!((rep.passes, rep.skipped), (1, 3), "{rep:?}");
    for f in [15, 20] {
        assert_eq!(covered(&d, stamp, f), 8, "frame {f}");
        assert_eq!(cutout_store::iou(&r(f)), Some(0.3), "frame {f}");
        assert_eq!(cutout_store::disagreement(&r(f)), None, "frame {f}: no second pass this run");
    }
    assert_eq!(covered(&d, stamp, 30), W as usize, "kept");
    assert_eq!(cutout_store::iou(&r(30)), Some(0.95), "kept");
    assert_eq!(cutout_store::disagreement(&r(30)), Some(1.0), "kept: not its mask against the new run's");
    assert!(listed(&d, [27, 37], stamp).is_empty());
}

/// A frame's first score stays while its mask does: a mask with none yet (the other pass was
/// cancelled) takes one; a later pass over it doesn't move it.
#[test]
fn cutout_a_kept_masks_first_agreement_stays() {
    let d = data();
    let stamp = 0x2962_0003;
    let r = req_of(&d, stamp, 3, MODEL, 1).unwrap();
    cutout_store::put_mask(&r, columns(16)).unwrap();
    cutout_store::note_pass_mask(&r, Arc::new(columns(8)), false);
    assert_eq!(cutout_store::disagreement(&r), Some(0.5));
    cutout_store::note_pass_mask(&r, Arc::new(columns(4)), false);
    assert_eq!(cutout_store::disagreement(&r), Some(0.5));
}

/// An anchor decoded again under the same prompts: the mask on show is the one its IoU is about.
#[test]
fn cutout_an_anchor_decoded_again_shows_the_mask_its_iou_is_about() {
    let runs = Runs::new();
    let m: Arc<dyn CutoutModel> = runs.clone();
    let d = data();
    let stamp = 0x2962_0004;
    let px = || pixels(10);
    let decode = || cutout_model::decode_anchor(m.as_ref(), &d, MODEL, 1, 10, stamp, (W, H), &px, None, false).unwrap();
    decode();
    runs.set(8, 0.4, -1);
    decode();
    assert_eq!(covered(&d, stamp, 10), 8);
    assert_eq!(cutout_store::iou(&req_of(&d, stamp, 10, MODEL, 1).unwrap()), Some(0.4));
}

/// A second-level store counting the calls on `ours` (the other tests of
/// the binary share the slot).
#[derive(Default)]
struct Counted {
    segs: Mutex<std::collections::HashMap<u64, effectcraft_effects::roto::FrameSeg>>,
    ours: Mutex<std::collections::HashSet<u64>>,
    /// get (a hit: a file read), put, forget, has
    calls: Mutex<[usize; 4]>,
}

impl Counted {
    fn count(&self, key: u64, i: usize) {
        if self.ours.lock().unwrap().contains(&key) {
            self.calls.lock().unwrap()[i] += 1;
        }
    }
    fn take(&self) -> [usize; 4] {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

impl roto::SegStore for Counted {
    fn get_seg(&self, key: u64, _: f64) -> Option<effectcraft_effects::roto::FrameSeg> {
        // A miss is the disk cache's index answering: only a hit reads a file.
        let s = self.segs.lock().unwrap().get(&key).cloned();
        if s.is_some() {
            self.count(key, 0);
        }
        s
    }
    fn put_seg(&self, key: u64, _: f64, seg: &effectcraft_effects::roto::FrameSeg) {
        self.count(key, 1);
        self.segs.lock().unwrap().insert(key, seg.clone());
    }
    fn forget_seg(&self, key: u64, _: f64) {
        self.count(key, 2);
        self.segs.lock().unwrap().remove(&key);
    }
    fn has_seg(&self, key: u64, _: f64) -> bool {
        self.count(key, 3);
        self.segs.lock().unwrap().contains_key(&key)
    }
}

/// What replacing costs the disk queue and the span bar, by count: a run
/// after a restart (masks on disk only) whose one dirty pass replaces 14 made masks and makes one
/// writes each of the 15 once and drops each old copy once (the queue's lock once per mask, a
/// wait only for that key's write in flight), reads no mask file the run wouldn't read anyway (each
/// frame at most once: `other_to_come` reads the sibling's frames before its own `is_done` would),
/// and the span bar (`mask_known`) reads none.
#[test]
fn cutout_replacing_costs_one_write_and_one_drop_per_mask() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let m: Arc<dyn CutoutModel> = Arc::new(PropMock::default());
    let d = data();
    let stamp = 0x2962_c000_0001;
    let r = |f: i64| req_of(&d, stamp, f, "sam2.1-tiny", 1).unwrap();
    let counted = Arc::new(Counted::default());
    counted.ours.lock().unwrap().extend((0..=60).flat_map(|f| [cutout_store::mask_key(&r(f)), cutout_store::fallback_key(&r(f))]));
    let store: Arc<dyn roto::SegStore> = counted.clone();
    roto::set_seg_store(Some(Arc::downgrade(&store)));
    run(&m, &d, stamp);
    let keys: Vec<u64> = (0..=60).map(|f| cutout_store::mask_key(&r(f))).collect();
    roto::forget(keys.iter().copied()); // a restart: the masks are on disk only
    cutout_store::forget_masks([cutout_store::mask_key(&r(20))]);
    counted.take();

    let rep = run(&m, &d, stamp);
    let [get, put, forget, _] = counted.take();
    let ready = (0..=60).filter(|f| cutout_store::mask_known(&r(*f))).count();
    let [span_get, ..] = counted.take();
    roto::set_seg_store(None);
    drop(store);
    roto::forget(keys);
    assert_eq!((rep.passes, rep.skipped), (1, 3), "{rep:?}");
    assert_eq!(put, 15, "one write per mask the pass made");
    assert_eq!(forget, 15, "one drop of the old copy per mask");
    assert_eq!(get, 60, "each frame on disk read once");
    assert_eq!((ready, span_get), (61, 0), "the span bar reads no mask");
}

/// A mock with two cards: `split_passes` runs the first half of the segments on
/// this thread (lane 0) and the rest on another (lane 1), as the AI bridge's coordinator does;
/// each pass records its lane and thread.
#[derive(Default)]
struct LaneMock {
    inner: PropMock,
    split: bool,
    ran: Mutex<Vec<(i64, bool, Option<ai::Lane>, std::thread::ThreadId)>>,
}

impl CutoutModel for LaneMock {
    fn embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        self.inner.embed(model, frame, key, viewer)
    }
    fn decode(&self, model: &str, emb: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        self.inner.decode(model, emb, key, size, d, viewer)
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.ran.lock().unwrap().push((pass.seed, pass.backward, ai::lane(), std::thread::current().id()));
        self.inner.propagate(pass, src, out)
    }
    fn can_propagate(&self, _: &str) -> bool {
        true
    }
    fn split_passes(
        &self,
        weights: &[f64],
        progress: &dyn Fn(f64) -> bool,
        work: &(dyn Fn(std::ops::Range<usize>, &dyn Fn(f64) -> bool) -> Result<(), String> + Sync),
    ) -> Option<Result<(), String>> {
        if !self.split {
            return None;
        }
        let (k, n) = (weights.len() / 2, weights.len());
        std::thread::scope(|s| {
            let h = s.spawn(|| ai::on_lane(1, || work(k..n, &|_| true)));
            let a = ai::on_lane(0, || work(0..k, &|_| progress(0.5)));
            while !h.is_finished() {
                let _ = progress(0.5);
                std::thread::yield_now();
            }
            Some(a.and(h.join().unwrap()))
        })
    }
}

/// Split across two cards, a layer's passes make the masks one card makes: whole
/// segments per lane (a segment's two passes on one lane, in one card's order), every pass once,
/// the reports equal, the progress never going back; an export's pre-stage doesn't split.
#[test]
fn a_split_runs_whole_segments_on_two_lanes_as_one_card_does() {
    let d = CutoutData { anchors: vec![anchor(10, 4.0), anchor(30, 5.0), anchor(45, 6.0)], ..data() };
    let (one, two) = (Arc::new(LaneMock::default()), Arc::new(LaneMock { split: true, ..LaneMock::default() }));
    let (s1, s2, s3) = (0x3454_0001, 0x3454_0002, 0x3454_0003);
    let m1: Arc<dyn CutoutModel> = one.clone();
    let r1 = run(&m1, &d, s1);
    let m2: Arc<dyn CutoutModel> = two.clone();
    let mut seen = vec![];
    let r2 = run_layer(&m2, &work(&d, s2), &src(), &Ticket::local(), &|| false, &mut |r, t| seen.push((r, t))).unwrap();
    assert_eq!(r1, r2);
    assert_eq!((r2.passes, r2.ready, r2.total), (6, 61, 61));
    for f in 0..=60 {
        assert_eq!(stored(&d, s1, f).map(|m| m.matte.clone()), stored(&d, s2, f).map(|m| m.matte.clone()), "frame {f}");
    }
    let (a, b) = (one.ran.lock().unwrap().clone(), two.ran.lock().unwrap().clone());
    assert!(a.iter().all(|p| p.2.is_none()), "one card: no lane");
    let lane = |seed: i64, back: bool| b.iter().find(|p| (p.0, p.1) == (seed, back)).and_then(|p| p.2);
    assert_eq!(b.len(), 6, "every pass once");
    assert!(lane(10, true) == Some(0) && lane(45, false) == Some(1), "{b:?}");
    assert_eq!(lane(10, false), lane(30, true), "segment 11-29 on one lane");
    assert_eq!(lane(30, false), lane(45, true), "segment 31-44 on one lane");
    for l in [0, 1] {
        let on: Vec<(i64, bool)> = b.iter().filter(|p| p.2 == Some(l)).map(|p| (p.0, p.1)).collect();
        let order: Vec<(i64, bool)> = a.iter().map(|p| (p.0, p.1)).filter(|k| on.contains(k)).collect();
        assert_eq!(on, order, "lane {l} keeps one card's order");
        let threads: std::collections::HashSet<_> = b.iter().filter(|p| p.2 == Some(l)).map(|p| p.3).collect();
        assert_eq!(threads.len(), 1);
    }
    assert_ne!(b.iter().find(|p| p.2 == Some(0)).map(|p| p.3), b.iter().find(|p| p.2 == Some(1)).map(|p| p.3));
    assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0), "{seen:?}");
    assert_eq!(seen.last(), Some(&(61, 61)));
    // An export's pre-stage runs on one card.
    two.ran.lock().unwrap().clear();
    let r3 = run_layer(&m2, &LayerWork { class: PassClass::Export, ..work(&d, s3) }, &src(), &Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    assert_eq!(r3.passes, 6);
    assert!(two.ran.lock().unwrap().iter().all(|p| p.2.is_none()));
}

/// A segment's passes are one unit: consecutive, also after the playhead's sort.
#[test]
fn segment_groups_keep_a_segments_passes_together() {
    let d = CutoutData { anchors: vec![anchor(10, 4.0), anchor(30, 5.0), anchor(45, 6.0)], ..data() };
    for playhead in [None, Some(0), Some(20), Some(50)] {
        let all = passes(&d, [0, 60], playhead);
        let g = segment_groups(&all);
        assert_eq!(g.iter().map(|r| r.len()).sum::<usize>(), all.len());
        assert_eq!(g.len(), 4, "{playhead:?}");
        let mut segs: Vec<[i64; 2]> = g.iter().map(|r| all[r.start].segment.frames).collect();
        segs.sort();
        segs.dedup();
        assert_eq!(segs.len(), 4, "no segment in two groups ({playhead:?})");
    }
}
