//! The embedding cache and the anchor decode, with a mock model.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_effects::autocutout::{Anchor, Object, Prompt, Stroke};

use super::*;

/// A mock model: the embedding is the frame's first pixel; the mask is everything left of the
/// first positive point (minus a disc around each negative one); it records what it was asked.
#[derive(Default)]
pub struct Mock {
    pub embeds: AtomicUsize,
    pub decodes: AtomicUsize,
    pub last: Mutex<Option<Decode>>,
}

impl CutoutModel for Mock {
    fn embed(&self, _: &str, frame: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        self.embeds.fetch_add(1, Ordering::SeqCst);
        Ok(Embedding { top: vec![frame.data[0][0]], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        self.decodes.fetch_add(1, Ordering::SeqCst);
        *self.last.lock().unwrap() = Some(d.clone());
        let (mw, mh) = (w as usize, h as usize);
        let x0 = d.points.iter().find(|p| p.positive).map_or(0.0, |p| p.x);
        let matte = (0..mw * mh)
            .map(|i| {
                let (x, y) = ((i % mw) as f32 + 0.5, (i / mw) as f32 + 0.5);
                let cut = d.points.iter().any(|p| !p.positive && (x - p.x).hypot(y - p.y) < 3.0);
                if x < x0 && !cut { 255 } else { 0 }
            })
            .collect();
        Ok(Decoded { mask: Mask { w: mw, h: mh, matte, ..Default::default() }, logits: vec![0.5; 256 * 256], iou: 0.9 })
    }
}

fn data() -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), ..Default::default() }],
        anchors: vec![Anchor { frame: 4, object: 1, points: vec![Prompt { x: 10.0, y: 2.0, positive: true }], ..Default::default() }],
        ..Default::default()
    }
}

fn pixels() -> Option<Arc<Image>> {
    Some(Arc::new(Image::new(16, 8)))
}

#[test]
fn a_second_click_on_a_frame_runs_no_encoder_and_a_touched_source_does() {
    let m = Mock::default();
    let d = data();
    let r = decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1500_0001, (16, 8), &pixels, None, true).unwrap();
    assert!(r.embedded);
    let mask = cutout_store::mask(&r.req).expect("the frame's mask is stored");
    assert_eq!((mask.w, mask.h), (16, 8));
    assert_eq!(mask.matte[2 * 16 + 5], 255);
    assert_eq!(mask.matte[2 * 16 + 12], 0);
    // The same frame again: decoded from the stored embedding.
    let r = decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1500_0001, (16, 8), &pixels, Some(d.anchors[0].prompt_hash()), true).unwrap();
    assert!(!r.embedded);
    assert_eq!((m.embeds.load(Ordering::SeqCst), m.decodes.load(Ordering::SeqCst)), (1, 2));
    // A correction sends the previous logits as the mask prompt; a fresh pick doesn't.
    assert_eq!(m.last.lock().unwrap().as_ref().unwrap().mask_input.as_ref().map(Vec::len), Some(256 * 256));
    decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1500_0001, (16, 8), &pixels, None, true).unwrap();
    assert!(m.last.lock().unwrap().as_ref().unwrap().mask_input.is_none());
    // The source file touched (a new stamp): the encoder runs again.
    let r = decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1500_0002, (16, 8), &pixels, None, true).unwrap();
    assert!(r.embedded);
    assert_eq!(m.embeds.load(Ordering::SeqCst), 2);
    // No prompt on that frame: an error, no model call.
    assert!(decode_anchor(&m, &d, "sam2.1-tiny", 1, 5, 0x1500_0002, (16, 8), &pixels, None, true).is_err());
    assert_eq!(m.decodes.load(Ordering::SeqCst), 4);
}

#[test]
fn strokes_become_points_along_them() {
    let mut d = data();
    d.anchors[0].strokes.push(Stroke { positive: false, radius: 2.0, points: vec![[0.0, 0.0], [20.0, 0.0]] });
    d.anchors[0].boxes.push([1.0, 1.0, 9.0, 7.0]);
    let p = prompts(&d, 1, 4).unwrap();
    let neg: Vec<&Point> = p.points.iter().filter(|q| !q.positive).collect();
    assert!(neg.len() >= 5 && neg.len() <= 16, "{}", neg.len());
    assert_eq!(neg.first().map(|q| q.x), Some(0.0));
    assert_eq!(neg.last().map(|q| q.x), Some(20.0));
    assert_eq!(p.boxes, [[1.0, 1.0, 9.0, 7.0]]);
    assert!(prompts(&d, 1, 5).is_none());
    assert!(prompts(&d, 2, 4).is_none());
}

#[test]
fn cutout_a_minus_stroke_lowers_the_mask_prompt_inside_it_only() {
    // A 256 × 128 frame (each prompt cell 1 × 0.5 px); a confident "in" everywhere.
    let s = Stroke { positive: false, radius: 8.0, points: vec![[40.0, 64.0], [200.0, 64.0]] };
    let v = stroke_prior(Some(vec![10.0; 256 * 256]), std::slice::from_ref(&s), (256, 128)).unwrap();
    let cell = |x: f32, y: f32| v[(y / 0.5) as usize * 256 + x as usize];
    assert!(cell(120.0, 64.0) <= -STROKE_LOGIT, "inside: {}", cell(120.0, 64.0));
    assert_eq!(cell(120.0, 20.0), 10.0, "outside: untouched");
    assert!(cell(120.0, 71.8) < 10.0 && cell(120.0, 71.8) > -STROKE_LOGIT, "a soft edge");
    // Idempotent: a refine runs it again over its own output.
    assert_eq!(stroke_prior(Some(v.clone()), std::slice::from_ref(&s), (256, 128)).unwrap(), v);
    // A + stroke with no prior: in inside, neutral outside.
    let p = stroke_prior(None, &[Stroke { positive: true, ..s.clone() }], (256, 128)).unwrap();
    assert!(p[128 * 256 + 120] >= STROKE_LOGIT && p[0] == 0.0);
    // No strokes: the prior as it was.
    assert_eq!(stroke_prior(None, &[], (256, 128)), None);
}

#[test]
fn cutout_a_stroke_and_a_correction_base_reach_the_decode_as_its_mask_prompt() {
    let m = Mock::default();
    let mut d = data();
    d.anchors[0].strokes.push(Stroke { positive: false, radius: 2.0, points: vec![[4.0, 4.0]] });
    decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1520_0001, (16, 8), &pixels, None, true).unwrap();
    let mi = m.last.lock().unwrap().as_ref().unwrap().mask_input.clone().expect("the stroke is a mask prompt");
    assert!(mi[(4 * 32) * 256 + 64] <= -STROKE_LOGIT, "lowered under the stroke");
    // A correction anchor without logits (a restart) starts from its base mask.
    let d = data();
    let base_mask = Mask { w: 16, h: 8, matte: (0..128).map(|i| if i % 16 < 8 { 255 } else { 0 }).collect(), ..Default::default() };
    put_base(0x1520_0002, 1, 4, "sam2.1-tiny", &base_mask);
    decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1520_0002, (16, 8), &pixels, None, true).unwrap();
    let mi = m.last.lock().unwrap().as_ref().unwrap().mask_input.clone().expect("the base is the mask prompt");
    assert!(mi[128 * 256 + 10] > 0.0 && mi[128 * 256 + 250] < 0.0, "in on the left, out on the right");
    forget_base(0x1520_0002, 1, 4, "sam2.1-tiny");
    assert!(base(0x1520_0002, 1, 4, "sam2.1-tiny").is_none());
    decode_anchor(&m, &d, "sam2.1-tiny", 1, 4, 0x1520_0002, (16, 8), &pixels, None, true).unwrap();
    assert!(m.last.lock().unwrap().as_ref().unwrap().mask_input.is_none());
}

/// A mock whose logits record the decode's negative points (`n` → every logit `-n`), so a test
/// reads which decode's logits a refine started from.
#[derive(Default)]
struct Counting {
    last: Mutex<Option<Decode>>,
}

impl CutoutModel for Counting {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        *self.last.lock().unwrap() = Some(d.clone());
        let neg = d.points.iter().filter(|p| !p.positive).count() as f32;
        let (w, h) = (w as usize, h as usize);
        Ok(Decoded { mask: Mask { w, h, matte: vec![255; w * h], ..Default::default() }, logits: vec![-neg; 256 * 256], iou: 0.9 })
    }
}

/// An undone prompt never steers the anchor's next
/// refine: a − point, undone, then a + point refines from the logits the prompts before the − point
/// made, as if the − point had never been there.
#[test]
fn cutout_an_undone_prompt_doesnt_steer_the_next_refine() {
    let m = Counting::default();
    let stamp = 0x2940_0001;
    let p0 = data();
    decode_anchor(&m, &p0, "sam2.1-tiny", 1, 4, stamp, (16, 8), &pixels, None, true).unwrap();
    let mut p1 = p0.clone();
    p1.anchors[0].points.push(Prompt { x: 3.0, y: 3.0, positive: false });
    let made = decode_anchor(&m, &p1, "sam2.1-tiny", 1, 4, stamp, (16, 8), &pixels, Some(p0.anchors[0].prompt_hash()), true).unwrap();
    assert_eq!(made.prompts, p1.anchors[0].prompt_hash());
    assert_eq!(logits(stamp, 1, 4, "sam2.1-tiny", made.prompts).unwrap()[0], -1.0);
    // Undo: the anchor's prompts are p0's again; a + point refines from p0's logits.
    let mut p2 = p0.clone();
    p2.anchors[0].points.push(Prompt { x: 12.0, y: 3.0, positive: true });
    decode_anchor(&m, &p2, "sam2.1-tiny", 1, 4, stamp, (16, 8), &pixels, Some(p0.anchors[0].prompt_hash()), true).unwrap();
    let mi = m.last.lock().unwrap().as_ref().unwrap().mask_input.clone().expect("a refine");
    assert!(mi.iter().all(|v| *v == 0.0), "the logits p0's decode made, not the undone − point's");
    // A pass seeded from the anchor as it is now (p2) starts from p2's own logits.
    assert!(seed_prior(&p2, 1, 4, stamp, "sam2.1-tiny", (16, 8), prompt_hash(&p2, 1, 4)).is_some());
    // A degraded decode forgets only its own logits.
    forget_logits_of(stamp, 1, 4, "sam2.1-tiny", made.prompts);
    assert!(logits(stamp, 1, 4, "sam2.1-tiny", made.prompts).is_none());
    assert!(logits(stamp, 1, 4, "sam2.1-tiny", p0.anchors[0].prompt_hash()).is_some());
}

// ---------------------------------------------------------------- Animation Assist

/// The matte: the frame's red channel.
struct RedMatte;

impl effectcraft_effects::ai_matte::Matter for RedMatte {
    fn fingerprint(&self) -> u64 {
        0x1560_00a1
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<effectcraft_effects::ai_matte::Matte>> {
        Some(
            frames
                .iter()
                .map(|f| effectcraft_effects::ai_matte::Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| p[0]).collect() })
                .collect(),
        )
    }
}

/// A 64 × 32 frame whose left half is the character (red 1).
fn character() -> Option<Arc<Image>> {
    let mut img = Image::new(64, 32);
    img.data.iter_mut().enumerate().for_each(|(i, p)| *p = [if i % 64 < 32 { 1.0 } else { 0.0 }, 0.2, 0.2, 1.0]);
    Some(Arc::new(img))
}

#[test]
fn animation_assist_sends_the_matte_as_the_mask_prompt_and_off_sends_none() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    effectcraft_effects::ai_matte::set_matter(Some(Arc::new(RedMatte)));
    let m = Mock::default();
    let mut d = data();
    d.anchors[0].points[0].x = 10.0;
    let last = || m.last.lock().unwrap().clone().unwrap();
    // Off: no mask prompt on a first click.
    decode_anchor_assisted(&m, &d, "sam2.1-tiny", 1, 4, 0x1560_0001, (64, 32), &character, None, true, false).unwrap();
    assert!(last().mask_input.is_none());
    // On: the matte's part under the point, as logits (inside high, the rest low), with the points.
    decode_anchor_assisted(&m, &d, "sam2.1-tiny", 1, 4, 0x1560_0002, (64, 32), &character, None, true, true).unwrap();
    let dec = last();
    let mi = dec.mask_input.expect("a mask prompt");
    assert_eq!(mi.len(), 256 * 256);
    assert!(mi[128 * 256 + 64] > 1.9 && mi[128 * 256 + 192] < -1.9, "{} {}", mi[128 * 256 + 64], mi[128 * 256 + 192]);
    assert_eq!(dec.points.len(), 1, "the user's point still goes");
    // A correction (the logits are known) is steered by them, not by the matte.
    decode_anchor_assisted(&m, &d, "sam2.1-tiny", 1, 4, 0x1560_0002, (64, 32), &character, Some(d.anchors[0].prompt_hash()), true, true).unwrap();
    assert!(last().mask_input.unwrap().iter().all(|v| (*v - 0.5).abs() < 1e-6), "the previous logits");
    // On without the AI runtime: the decode goes without a hint, no error.
    effectcraft_effects::ai_matte::set_matter(None);
    decode_anchor_assisted(&m, &d, "sam2.1-tiny", 1, 4, 0x1560_0003, (64, 32), &character, None, true, true).unwrap();
    assert!(last().mask_input.is_none());
}

/// An anchor's logits live on disk beside its embedding: after a restart (RAM
/// empty) a refine and a pass's seed start from the same mask prompt as before, not from the
/// prompts alone; other prompts' logits and a forgotten anchor's never come back.
#[test]
fn cutout_a_many_click_anchor_seeds_from_its_logits_after_a_restart() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-logits-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fs = FileStore::open(&dir, effectcraft_cachestore::Kind::CutoutEmbeddings).unwrap();
    let (m, stamp, model) = (Counting::default(), 0x2956_0001, "sam2.1-tiny");
    let p0 = data();
    decode_anchor_assisted_in(Some(&fs), &m, &p0, model, 1, 4, stamp, (16, 8), &pixels, None, true, false).unwrap();
    let mut p1 = p0.clone();
    p1.anchors[0].points.push(Prompt { x: 3.0, y: 3.0, positive: false });
    let h0 = p0.anchors[0].prompt_hash();
    let made = decode_anchor_assisted_in(Some(&fs), &m, &p1, model, 1, 4, stamp, (16, 8), &pixels, Some(h0), true, false).unwrap();
    let before = seed_prior_with_in(Some(&fs), &p1, 1, 4, stamp, model, (16, 8), Some(made.prompts), &|| None).expect("RAM logits");
    assert_eq!(before[0], -1.0);
    // A restart: RAM is empty.
    forget_logits_in_ram(stamp);
    assert!(logits_in(None, stamp, 1, 4, model, made.prompts).is_none(), "RAM only: gone");
    let after = seed_prior_with_in(Some(&fs), &p1, 1, 4, stamp, model, (16, 8), Some(made.prompts), &|| None);
    assert_eq!(after, Some(before), "the same mask prompt from the disk entry");
    // Another prompt set's logits aren't these.
    forget_logits_in_ram(stamp);
    assert!(logits_in(Some(&fs), stamp, 1, 4, model, h0).is_none(), "the disk keeps the latest decode's only");
    // A refine after the restart starts from them.
    forget_logits_in_ram(stamp);
    let mut p2 = p1.clone();
    p2.anchors[0].points.push(Prompt { x: 12.0, y: 3.0, positive: true });
    decode_anchor_assisted_in(Some(&fs), &m, &p2, model, 1, 4, stamp, (16, 8), &pixels, Some(made.prompts), true, false).unwrap();
    let mi = m.last.lock().unwrap().as_ref().unwrap().mask_input.clone().expect("a refine");
    assert!(mi.iter().all(|v| *v == -1.0));
    // A damaged entry reads as none.
    fs.put(cutout_store::logits_key(stamp, 1, 4, model), effectcraft_cachestore::Codec::RAW, &[1, 2, 3]);
    forget_logits_in_ram(stamp);
    assert!(logits_in(Some(&fs), stamp, 1, 4, model, made.prompts).is_none());
    // Forgetting drops the disk entry too.
    put_logits(Some(&fs), stamp, 1, 4, model, 7, vec![0.25; 4], None);
    forget_logits_in_ram(stamp);
    assert!(logits_in(Some(&fs), stamp, 1, 4, model, 7).is_some());
    cutout_store::forget_logits_in(Some(&fs), stamp, 1, 4, model, Some(8));
    assert!(logits_in(Some(&fs), stamp, 1, 4, model, 7).is_some(), "other prompts: kept");
    cutout_store::forget_logits_in(Some(&fs), stamp, 1, 4, model, None);
    forget_logits_in_ram(stamp);
    assert!(logits_in(Some(&fs), stamp, 1, 4, model, 7).is_none());
    drop(fs);
    let _ = std::fs::remove_dir_all(&dir);
}
