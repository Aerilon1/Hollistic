//! The prompt-carried fallback with a mock model that segments the bright blob the
//! prompt touches.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_effects::autocutout::{Anchor, CutoutData, Object, Prompt as CPrompt};

use super::*;
use crate::cutout_model::Decoded;
use crate::cutout_prop::{LayerWork, PassClass, run_layer};

const W: u32 = 128;
const H: u32 = 64;

/// Frame `f`: a 12 px square moving 4 px a frame to the right (from x = 20), and a still one at
/// the right edge.
fn frame(f: i64) -> Image {
    let mut img = Image::new(W, H);
    let x0 = 20 + 4 * f as u32;
    for y in 0..H {
        for x in 0..W {
            let moving = (x0..x0 + 12).contains(&x) && (20..32).contains(&y);
            let still = (110..120).contains(&x) && (40..50).contains(&y);
            let v = if moving || still { 1.0 } else { 0.1 };
            img.data[(y * W + x) as usize] = [v, v, v, 1.0];
        }
    }
    img
}

/// The mock: the embedding is the frame's brightness (and its size); the decoder returns the
/// bright blob holding a positive point, else the one the mask prompt overlaps most.
struct Blobs;

fn blob_at(lum: &[f32], w: usize, h: usize, seed: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let mut stack = vec![seed];
    while let Some(i) = stack.pop() {
        if i >= w * h || out[i] || lum[i] < 0.5 {
            continue;
        }
        out[i] = true;
        let (x, y) = (i % w, i / w);
        if x > 0 {
            stack.push(i - 1);
        }
        if x + 1 < w {
            stack.push(i + 1);
        }
        if y > 0 {
            stack.push(i - w);
        }
        if y + 1 < h {
            stack.push(i + w);
        }
    }
    out
}

impl CutoutModel for Blobs {
    fn embed(&self, _: &str, frame: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: frame.data.iter().map(|p| p[0]).collect(), high_res_0: vec![frame.width as f32, frame.height as f32], high_res_1: vec![] })
    }
    fn decode(&self, _: &str, e: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        let (ew, eh) = (e.high_res_0[0] as usize, e.high_res_0[1] as usize);
        let lum = &e.top;
        let blob = if let Some(p) = d.points.iter().find(|p| p.positive) {
            blob_at(lum, ew, eh, (p.y as usize).min(eh - 1) * ew + (p.x as usize).min(ew - 1))
        } else if let Some(m) = &d.mask_input {
            // The bright pixel under the prior's strongest logit.
            let (mut best, mut at) = (f32::MIN, 0);
            for (i, v) in lum.iter().enumerate() {
                let (x, y) = (i % ew, i / ew);
                let l = m[(y * 256 / eh) * 256 + x * 256 / ew];
                if *v >= 0.5 && l > best {
                    best = l;
                    at = i;
                }
            }
            blob_at(lum, ew, eh, at)
        } else {
            return Err("no prompt".into());
        };
        let (w, h) = (w as usize, h as usize);
        let matte = (0..w * h).map(|i| if blob[(i / w) * eh / h * ew + (i % w) * ew / w] { 255 } else { 0 }).collect();
        Ok(Decoded { mask: Mask { w, h, matte, ..Default::default() }, logits: vec![0.0; 256 * 256], iou: 1.0 })
    }
}

fn centroid(m: &Mask) -> Option<(f32, f32)> {
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for (i, v) in m.matte.iter().enumerate() {
        if *v >= 128 {
            sx += (i % m.w) as f32;
            sy += (i / m.w) as f32;
            n += 1.0;
        }
    }
    (n > 0.0).then(|| (sx / n, sy / n))
}

/// The carried mask of frame n + 1 follows the moving square (never the still one), through the
/// whole layer runner when the model can't propagate.
#[test]
fn the_carried_mask_follows_a_translating_square() {
    let m: Arc<dyn CutoutModel> = Arc::new(Blobs);
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let px = |f: i64| Some(Arc::new(frame(f)));
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let stamp = 0x1510_fa11;
    let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
    let rep = run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    assert_eq!((rep.passes, rep.fallback), (1, 1), "{rep:?}");
    assert_eq!(rep.ready, rep.total);
    for f in 1..=4i64 {
        let req = effectcraft_effects::autocutout::requests(&d, stamp, f, "sam2.1-tiny").into_iter().next().unwrap();
        let mask = crate::cutout_store::mask(&req).expect("the fallback's mask is stored");
        assert!(roto_cached_main(&req).is_none(), "the fallback's masks have keys of their own");
        let (cx, cy) = centroid(&mask).expect("a mask");
        let want = 20.0 + 4.0 * f as f32 + 5.5;
        assert!((cx - want).abs() < 2.5 && (cy - 25.5).abs() < 2.5, "frame {f}: centroid ({cx}, {cy}), want ({want}, 25.5)");
    }
}

fn never() -> bool {
    false
}

fn roto_cached_main(req: &effectcraft_effects::autocutout::CutoutReq) -> Option<Arc<Mask>> {
    effectcraft_effects::roto::cached_through(crate::cutout_store::mask_key(req), 1.0)
}

/// 3388 on the fallback: a pass that read a frame once an AI step had failed
/// keeps neither its masks nor the chain's own segmentations (under its chain keys, which a later
/// run would carry the mask on from).
#[test]
fn a_degraded_fallback_pass_keeps_no_chain_segmentation() {
    let m: Arc<dyn CutoutModel> = Arc::new(Blobs);
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let ticket = crate::ai::Ticket::local();
    let t = ticket.clone();
    let px = move |f: i64| {
        if f == 3 {
            crate::ai::with_ticket(t.clone(), crate::ai::note_unkept_step_failure);
        }
        Some(Arc::new(frame(f)))
    };
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let stamp = 0x1510_fa12;
    let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
    let rep = run_layer(&m, &w, &src, &ticket, &|| false, &mut |_, _| {}).unwrap();
    assert!(rep.degraded.is_some(), "{rep:?}");
    let req = PassReq {
        model: "sam2.1-tiny",
        key: 0,
        object: 1,
        stamp,
        size: (W, H),
        seed: 0,
        prompt: crate::cutout_model::prompts(&d, 1, 0).unwrap(),
        frames: (1..=4).collect(),
        backward: false,
        class: PassClass::User,
    };
    let keys = chain_keys(&m, &req);
    assert_eq!(keys.len(), 5, "frames 0-4");
    for k in &keys {
        assert!(fx::cached_through(*k, 1.0).is_none(), "chain key {k:x} was kept");
    }
    for f in 1..=4i64 {
        let req = effectcraft_effects::autocutout::requests(&d, stamp, f, "sam2.1-tiny").into_iter().next().unwrap();
        assert!(crate::cutout_store::mask(&req).is_none(), "frame {f}");
    }
    // The same keys hold a clean run's segmentations (they are the run's chain's).
    let clean = |f: i64| Some(Arc::new(frame(f)));
    let src = PassSource { pixels: &clean, embedding: &none, cancel: &never };
    run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    assert!(keys.iter().all(|k| fx::cached_through(*k, 1.0).is_some()), "a clean run keeps them");
}

/// The adaptor's id is in the chain's seed: another model re-keys every frame.
#[test]
fn the_adaptors_model_is_in_the_chain_keys() {
    let req = PassReq {
        model: "sam2.1-tiny",
        key: 1,
        object: 1,
        stamp: 2,
        size: (W, H),
        seed: 0,
        prompt: Decode { points: vec![Point { x: 26.0, y: 26.0, positive: true }], ..Default::default() },
        frames: vec![1, 2],
        backward: false,
        class: PassClass::User,
    };
    let m: Arc<dyn CutoutModel> = Arc::new(Blobs);
    let tiny = chain_for(&req, Arc::new(SamMaskModel::new(m.clone(), "sam2.1-tiny")), (128, 64), 1.0);
    let base = chain_for(&req, Arc::new(SamMaskModel::new(m, "sam2.1-base-plus")), (128, 64), 1.0);
    assert_eq!(info_of("sam2.1-tiny").id, "autocutout-sam2.1-tiny");
    for f in [0, 1, 2] {
        assert_ne!(tiny.keys.get(&f), base.keys.get(&f), "frame {f}");
    }
    assert_eq!(grid_of((1920, 1080)), (1024, 576));
    assert_eq!(grid_of((128, 64)), (128, 64));
}

/// [`Blobs`] whose memory graphs come and go: without them a pass answers
/// `Unsupported` (the fallback runs); with them it tracks every frame with the seed's decode.
#[derive(Default)]
struct Graphs {
    memory: std::sync::atomic::AtomicBool,
    passes: std::sync::atomic::AtomicUsize,
}

impl CutoutModel for Graphs {
    fn embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        Blobs.embed(model, frame, key, viewer)
    }
    fn decode(&self, model: &str, e: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        Blobs.decode(model, e, key, size, d, viewer)
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        if !self.can_propagate(pass.model) {
            return Err(PassError::Unsupported("the memory graphs aren't installed".into()));
        }
        self.passes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        for f in &pass.frames {
            let img = (src.pixels)(*f).ok_or(PassError::Failed("no pixels".into()))?;
            let e = Blobs.embed(pass.model, &img, 0, false).map_err(PassError::Failed)?;
            let d = Blobs.decode(pass.model, &e, 0, pass.size, &pass.prompt, false).map_err(PassError::Failed)?;
            if !out(PassFrame { index: *f, mask: d.mask, iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
    fn can_propagate(&self, _: &str) -> bool {
        self.memory.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// A pass done on the fallback (no memory graphs) runs again on the model once it
/// has them, and not again after that; the model's masks replace the fallback's.
#[test]
fn a_fallback_pass_is_redone_once_the_memory_graphs_exist() {
    let g = Arc::new(Graphs::default());
    let m: Arc<dyn CutoutModel> = g.clone();
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let px = |f: i64| Some(Arc::new(frame(f)));
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let stamp = 0x2940_fa11;
    let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
    let run = || run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    let rep = run();
    assert_eq!((rep.passes, rep.fallback), (1, 1), "{rep:?}");
    // Without the graphs the fallback's masks count as done: nothing runs again.
    assert_eq!((run().passes, crate::cutout_prop::counts(&d, [0, 4], stamp, "sam2.1-tiny", false)), (0, (5, 5)));
    // The graphs are installed: those frames are to be redone.
    g.memory.store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(crate::cutout_prop::counts(&d, [0, 4], stamp, "sam2.1-tiny", true), (5, 1), "only the anchor's own mask counts");
    let rep = run();
    assert_eq!((rep.passes, rep.fallback, rep.stored, rep.ready, rep.total), (1, 0, 4, 5, 5), "{rep:?}");
    assert_eq!(g.passes.load(std::sync::atomic::Ordering::SeqCst), 1);
    for f in 1..=4i64 {
        let req = effectcraft_effects::autocutout::requests(&d, stamp, f, "sam2.1-tiny").into_iter().next().unwrap();
        assert!(roto_cached_main(&req).is_some(), "frame {f}: the model's own mask");
        assert!(fx::cached_through(crate::cutout_store::fallback_key(&req), 1.0).is_none(), "frame {f}: the fallback's is dropped");
    }
    // Done: not again.
    let rep = run();
    assert_eq!((rep.passes, rep.skipped), (0, 1), "{rep:?}");
    assert_eq!(g.passes.load(std::sync::atomic::Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------- Roto Brush 4.0

/// A model whose files aren't installed.
struct Uninstalled;

impl CutoutModel for Uninstalled {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Err("no files".into())
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Err("no files".into())
    }
    fn installed(&self, _: &str) -> bool {
        false
    }
}

/// [`Blobs`], counting its decodes.
#[derive(Default)]
struct Counted(std::sync::atomic::AtomicUsize);

impl CutoutModel for Counted {
    fn embed(&self, m: &str, f: &Image, k: u64, v: bool) -> Result<Embedding, String> {
        Blobs.embed(m, f, k, v)
    }
    fn decode(&self, m: &str, e: &Embedding, k: u64, s: (u32, u32), d: &Decode, v: bool) -> Result<Decoded, String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Blobs.decode(m, e, k, s, d, v)
    }
}

/// Roto Brush 4.0's model is the adaptor over Remove Background's model (Quality picks the size), and a
/// Roto Brush segmentation runs through it: the stroked square, not the other one.
#[test]
fn roto_brush_4_segments_through_the_auto_cutout_engine() {
    let counted = Arc::new(Counted::default());
    let m: Arc<dyn CutoutModel> = counted.clone();
    let tiny = roto_engine_with(Some(m.clone()), 0).unwrap();
    assert_eq!(tiny.info().id, "autocutout-sam2.1-tiny");
    assert_eq!(roto_engine_with(Some(m.clone()), 1).unwrap().info().id, "autocutout-sam2.1-base-plus");
    assert!(Arc::ptr_eq(&tiny, &roto_engine_with(Some(m.clone()), 0).unwrap()), "the adaptor is kept (its embeddings)");
    assert!(roto_engine_with(None, 0).is_none(), "no model: the classic engine");
    assert!(roto_engine_with(Some(Arc::new(Uninstalled)), 0).is_none(), "no files: the classic engine");
    let img = frame(0);
    let fg = effectcraft_track::roto::Stroke { kind: StrokeKind::Fg, object: 0, frame: 0, radius: 2.0, points: vec![[26.0, 26.0], [27.0, 26.0]] };
    let seg = effectcraft_track::roto::segment_with(&img, &[&fg], None, &SegOpts::default(), 0.0, Some(tiny.as_ref()));
    let on = |x: usize, y: usize| seg.matte[y * seg.w + x] != 0;
    assert!(on(26, 26), "the stroked square");
    assert!(!on(115, 45), "not the still one");
    assert!(counted.0.load(std::sync::atomic::Ordering::SeqCst) >= 1, "segmented through Remove Background's model");
}

/// SAM whose worker dies after `left` encodes.
struct DiesAfter {
    left: std::sync::atomic::AtomicUsize,
}

impl CutoutModel for DiesAfter {
    fn embed(&self, m: &str, frame: &Image, k: u64, v: bool) -> Result<Embedding, String> {
        use std::sync::atomic::Ordering::SeqCst;
        self.left.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1)).map_err(|_| "the worker is down".to_string())?;
        Blobs.embed(m, frame, k, v)
    }
    fn decode(&self, m: &str, e: &Embedding, k: u64, z: (u32, u32), d: &Decode, v: bool) -> Result<Decoded, String> {
        Blobs.decode(m, e, k, z, d, v)
    }
}

/// The worker dies during a fallback pass: the pass stops, saying why,
/// and no frame from there on gets the classic engine's mask (kept, an export would write it). The
/// job's thread has no ticket for `SamMaskModel`'s note, so only the chain knows.
#[test]
fn a_failed_model_call_stops_the_fallback_pass() {
    let m: Arc<dyn CutoutModel> = Arc::new(DiesAfter { left: 3.into() });
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let px = |f: i64| Some(Arc::new(frame(f)));
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let stamp = 0x2954_fa11;
    let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
    let err = run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).expect_err("the pass stops");
    assert!(err.contains("the worker is down"), "{err}");
    let req = effectcraft_effects::autocutout::requests(&d, stamp, 4, "sam2.1-tiny").into_iter().next().unwrap();
    assert!(crate::cutout_store::mask(&req).is_none(), "no classic mask");
}

/// The fallback's pass over frames that have the model's own mask: the frame shows
/// the model's ([`crate::cutout_store::mask`] prefers it), so its stats stay the model's. A frame
/// with no mask takes the fallback's.
#[test]
fn cutout_a_fallback_pass_judges_no_mask_of_the_model() {
    let m: Arc<dyn CutoutModel> = Arc::new(Blobs);
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let px = |f: i64| Some(Arc::new(frame(f)));
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let stamp = 0x2962_fa11;
    let req = |f: i64| effectcraft_effects::autocutout::requests(&d, stamp, f, "sam2.1-tiny").into_iter().next().unwrap();
    let full = || Mask { w: W as usize, h: H as usize, matte: vec![255; (W * H) as usize], ..Default::default() };
    for f in [1, 2, 4] {
        crate::cutout_store::put_mask(&req(f), full()).unwrap();
        crate::cutout_store::note_iou(&req(f), 0.95);
    }
    let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
    let rep = run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).unwrap();
    assert_eq!((rep.passes, rep.fallback), (1, 1), "{rep:?}");
    assert_eq!(crate::cutout_store::mask(&req(1)).expect("kept").matte, full().matte);
    assert_eq!(crate::cutout_store::iou(&req(1)), Some(0.95), "the model's own mask's");
    assert_ne!(crate::cutout_store::mask(&req(3)).expect("the fallback's").matte, full().matte);
    assert_ne!(crate::cutout_store::iou(&req(3)), Some(0.95));
}

/// A model that propagates with the seed's decode, its IoU estimate 0.3 on frame
/// `.0` and 0.9 elsewhere.
struct LowAt(i64);

impl CutoutModel for LowAt {
    fn embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        Blobs.embed(model, frame, key, viewer)
    }
    fn decode(&self, model: &str, e: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        Blobs.decode(model, e, key, size, d, viewer)
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        for f in &pass.frames {
            let img = (src.pixels)(*f).ok_or(PassError::Failed("no pixels".into()))?;
            let e = Blobs.embed(pass.model, &img, 0, false).map_err(PassError::Failed)?;
            let d = Blobs.decode(pass.model, &e, 0, pass.size, &pass.prompt, false).map_err(PassError::Failed)?;
            if !out(PassFrame { index: *f, mask: d.mask, iou: if *f == self.0 { 0.3 } else { 0.9 }, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
    fn can_propagate(&self, _: &str) -> bool {
        true
    }
}

/// The fallback has no IoU estimate: a fallback run over a clean clip lists no
/// frame as an "iou" problem (it listed every frame it made); a model run still lists its
/// low-IoU frame.
#[test]
fn cutout_a_fallback_pass_lists_no_iou_problem_and_a_model_pass_still_does() {
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Square".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![CPrompt { x: 26.0, y: 26.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let px = |f: i64| Some(Arc::new(frame(f)));
    let none = |_: i64| None;
    let src = PassSource { pixels: &px, embedding: &none, cancel: &never };
    let iou_frames = |stamp: u64| -> Vec<i64> {
        let listed = crate::cutout_prop::problems(&d, [0, 4], stamp, "sam2.1-tiny");
        listed.iter().filter(|(_, p)| p.reasons.iter().any(|r| r.key() == "iou")).map(|(_, p)| p.frame).collect()
    };
    let run = |m: Arc<dyn CutoutModel>, stamp: u64| {
        let w = LayerWork { data: &d, model: "sam2.1-tiny", stamp, size: (W, H), span: [0, 4], playhead: None, class: PassClass::User, animation: &|_| false };
        run_layer(&m, &w, &src, &crate::ai::Ticket::local(), &|| false, &mut |_, _| {}).unwrap()
    };
    let stamp = 0x2968_fa11;
    let rep = run(Arc::new(Blobs), stamp);
    assert_eq!((rep.passes, rep.fallback, rep.ready, rep.total), (1, 1, 5, 5), "{rep:?}");
    assert_eq!(iou_frames(stamp), Vec::<i64>::new(), "the fallback's frames");
    for f in 1..=4i64 {
        let req = effectcraft_effects::autocutout::requests(&d, stamp, f, "sam2.1-tiny").into_iter().next().unwrap();
        assert_eq!(crate::cutout_store::iou(&req), None, "frame {f}: no estimate");
    }
    let stamp = 0x2968_0de1;
    let rep = run(Arc::new(LowAt(3)), stamp);
    assert_eq!((rep.passes, rep.fallback), (1, 0), "{rep:?}");
    assert_eq!(iou_frames(stamp), [3], "the model's low-IoU frame");
}
