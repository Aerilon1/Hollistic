//! Remove Background's render with a stub host (no model: masks are given).

use std::collections::HashMap;
use std::sync::Mutex;

use effectcraft_track::cutout::{Anchor, Object, Prompt};

use super::*;
use crate::source_frame::SourceFrame;
use crate::{EffectEnv, LayerPixels};

const W: u32 = 40;
const H: u32 = 20;

/// A mask (model resolution 20 × 10, half the layer) with `f(x, y)` in 0–255.
fn mask(f: impl Fn(usize, usize) -> u8) -> Arc<Mask> {
    let (w, h) = (20, 10);
    let matte = (0..w * h).map(|i| f(i % w, i / w)).collect();
    Arc::new(Mask { w, h, matte, refine: vec![0; w * h], ..Default::default() })
}

#[derive(Default)]
struct Stub {
    /// (object, frame) → mask; a frame without one is pending, with `nearest` as its nearest.
    masks: HashMap<(u32, i64), Arc<Mask>>,
    nearest: Option<Arc<Mask>>,
    missing: bool,
    failed: Mutex<Vec<String>>,
    asked: Mutex<Vec<CutoutReq>>,
    provisional: std::sync::atomic::AtomicUsize,
}

impl EffectHost for Stub {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_frame(&self) -> Option<SourceFrame> {
        Some(SourceFrame { source: 77, index: 5, frame: 1, size: (W, H), comp: false, frames: 100, linear: false, space: None })
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
    fn provisional(&self) {
        self.provisional.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    fn cutout_mask(&self, req: &CutoutReq) -> CutoutFrame {
        self.asked.lock().unwrap().push(*req);
        if self.missing {
            return CutoutFrame::Missing;
        }
        match self.masks.get(&(req.object, req.frame)) {
            Some(m) => CutoutFrame::Ready(m.clone()),
            None => CutoutFrame::Pending { nearest: self.nearest.clone() },
        }
    }
}

fn data_json(objects: &[(u32, bool)]) -> String {
    let d = CutoutData {
        objects: objects.iter().map(|(id, visible)| Object { id: *id, name: format!("Object {id}"), visible: *visible, ..Default::default() }).collect(),
        anchors: objects
            .iter()
            .map(|(id, _)| Anchor { frame: 5, object: *id, points: vec![Prompt { x: 1.0, y: 1.0, positive: true }], ..Default::default() })
            .collect(),
        ..Default::default()
    };
    d.to_json()
}

fn params(vals: &[(&str, Value)]) -> Params {
    let s = &specs()[0];
    let mut p = Params { values: s.params.iter().map(|p| (p.id.to_string(), crate::default_value(p, [W as f64, H as f64]))).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn input() -> Image {
    let mut img = Image::new(W, H);
    for p in img.data.iter_mut() {
        *p = [0.5, 0.25, 1.0, 1.0];
    }
    img
}

fn run_with(host: &Stub, p: &Params, seed: u32) -> Image {
    let ctx = EffectCtx {
        params: p,
        time: 0.2,
        layer_size: [W as f64, H as f64],
        seed,
        adjustment: false,
        env: EffectEnv { host: Some(host), frame_rate: 25.0, ..Default::default() },
    };
    crate::apply(&specs()[0], &ctx, Buf { img: input(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

fn alpha(img: &Image, x: u32, y: u32) -> f32 {
    img.data[(y * W + x) as usize][3]
}

/// Left half of the frame in the mask (model pixels 0..10 of 20 = layer pixels 0..20 of 40).
fn left() -> Arc<Mask> {
    mask(|x, _| if x < 10 { 255 } else { 0 })
}

#[test]
fn autocutout_replace_alpha_takes_the_mask_and_show_background_is_its_inverse() {
    let mut host = Stub::default();
    host.masks.insert((1, 5), left());
    let d = Value::Str(data_json(&[(1, true)]));
    let out = run_with(&host, &params(&[(DATA, d.clone())]), 1);
    assert!(alpha(&out, 5, 10) > 0.99 && alpha(&out, 35, 10) < 0.01);
    // The request names the source frame, the stamp, the model and the object.
    let r = host.asked.lock().unwrap()[0];
    assert_eq!((r.stamp, r.frame, r.object, r.model), (77, 5, 1, MODELS[1]));
    let bg = run_with(&host, &params(&[(DATA, d.clone()), ("output", Value::Enum(2))]), 1);
    assert!(alpha(&bg, 5, 10) < 0.01 && alpha(&bg, 35, 10) > 0.99);
    let m = run_with(&host, &params(&[(DATA, d), ("output", Value::Enum(1))]), 1);
    assert!(m.data[(10 * W + 5) as usize][0] > 0.99 && m.data[(10 * W + 35) as usize][0] < 0.01 && alpha(&m, 35, 10) == 1.0);
    assert!(host.failed.lock().unwrap().is_empty());
    assert_eq!(last_status(1), Some(Status::Ready));
}

#[test]
fn autocutout_two_objects_union_and_a_hidden_one_is_left_out() {
    let mut host = Stub::default();
    host.masks.insert((1, 5), left());
    host.masks.insert((2, 5), mask(|x, _| if x >= 15 { 255 } else { 0 }));
    let both = run_with(&host, &params(&[(DATA, Value::Str(data_json(&[(1, true), (2, true)])))]), 2);
    assert!(alpha(&both, 5, 10) > 0.99 && alpha(&both, 35, 10) > 0.99 && alpha(&both, 25, 10) < 0.01);
    let hidden = run_with(&host, &params(&[(DATA, Value::Str(data_json(&[(1, true), (2, false)])))]), 2);
    assert!(alpha(&hidden, 5, 10) > 0.99 && alpha(&hidden, 35, 10) < 0.01);
}

#[test]
fn autocutout_a_pending_frame_draws_the_nearest_mask_and_reports_the_step() {
    // Pending: the nearest finished mask of the segment is drawn; the step is reported (the host
    // counts it in a final render only) and the header says Propagating.
    let host = Stub { nearest: Some(left()), ..Default::default() };
    let d = Value::Str(data_json(&[(1, true)]));
    let out = run_with(&host, &params(&[(DATA, d.clone())]), 3);
    assert!(alpha(&out, 5, 10) > 0.99 && alpha(&out, 35, 10) < 0.01);
    assert_eq!(host.failed.lock().unwrap().as_slice(), ["Remove Background: source frame 5 isn't ready"]);
    assert_eq!(last_status(3), Some(Status::Propagating));
    // Missing (no store): nothing is cut and the step is reported too.
    let host = Stub { missing: true, ..Default::default() };
    let out = run_with(&host, &params(&[(DATA, d)]), 3);
    assert!(out.data.iter().all(|p| p[3] == 0.0));
    assert_eq!(host.failed.lock().unwrap().len(), 1);
}

/// A frame drawn while a mask is pending (or missing) is provisional, so
/// the renderer keeps it out of its layer and disk caches; a frame of ready masks isn't.
#[test]
fn autocutout_a_pending_frame_is_provisional_and_a_ready_one_is_not() {
    use std::sync::atomic::Ordering;
    let d = Value::Str(data_json(&[(1, true)]));
    let mut ready = Stub::default();
    ready.masks.insert((1, 5), left());
    run_with(&ready, &params(&[(DATA, d.clone())]), 6);
    assert_eq!(ready.provisional.load(Ordering::SeqCst), 0);
    let pending = Stub { nearest: Some(left()), ..Default::default() };
    run_with(&pending, &params(&[(DATA, d.clone())]), 6);
    assert!(pending.provisional.load(Ordering::SeqCst) > 0, "a frame of the nearest mask is provisional");
    let missing = Stub { missing: true, ..Default::default() };
    run_with(&missing, &params(&[(DATA, d)]), 6);
    assert!(missing.provisional.load(Ordering::SeqCst) > 0);
}

#[test]
fn autocutout_without_prompts_passes_the_layer_through() {
    let host = Stub::default();
    let out = run_with(&host, &params(&[]), 4);
    assert_eq!(out.data, input().data);
    assert!(host.asked.lock().unwrap().is_empty());
    assert_eq!(last_status(4), None);
}

#[test]
fn autocutout_choke_shrinks_and_feather_softens_the_edge() {
    let mut host = Stub::default();
    host.masks.insert((1, 5), left());
    let d = Value::Str(data_json(&[(1, true)]));
    let hard = run_with(&host, &params(&[(DATA, d.clone())]), 5);
    let choked = run_with(&host, &params(&[(DATA, d.clone()), ("choke", Value::Scalar(4.0))]), 5);
    assert!(alpha(&hard, 17, 10) > 0.99 && alpha(&choked, 17, 10) < 0.01 && alpha(&choked, 5, 10) > 0.99);
    let soft = run_with(&host, &params(&[(DATA, d), ("feather", Value::Scalar(8.0))]), 5);
    let e = alpha(&soft, 20, 10);
    assert!(e > 0.1 && e < 0.9, "{e}");
}

#[test]
fn autocutout_popups_are_append_only() {
    // The saved indices mean these entries: new ones only go at the end.
    assert_eq!(QUALITIES, ["Best (Base+)", "Fast (Tiny)"]);
    assert_eq!(OUTPUTS[..3], ["Replace Alpha", "Show Matte", "Keep Everything Except the Pick"]);
    assert_eq!(model(&params(&[("quality", Value::Enum(1))])), "sam2.1-tiny");
    assert_eq!(model(&params(&[("quality", Value::Enum(9))])), MODELS[0]);
    // The other model when the asked one's files aren't here; the asked one when neither is.
    assert_eq!(usable(MODELS[0], |m| m == MODELS[1]), MODELS[1]);
    assert_eq!(usable(MODELS[1], |m| m == MODELS[0]), MODELS[0]);
    assert_eq!(usable(MODELS[0], |_| true), MODELS[0]);
    assert_eq!(usable(MODELS[0], |_| false), MODELS[0]);
}

#[test]
fn autocutout_a_mask_fits_roto_brushs_segmentation_store() {
    // A mask is a FrameSeg without GMMs: its 0–255 matte survives the disk format exactly.
    let m = mask(|x, y| (x * 12 + y) as u8);
    let back = Mask::from_bytes(&m.to_bytes()).expect("the mask reads back");
    assert_eq!(back.matte, m.matte);
    assert_eq!((back.w, back.h), (20, 10));
}

// ---------------------------------------------------------------- the edges

/// A layer of `w × h` with a white subject left of `edge` (layer px) on black, rendered at
/// `scale` (each pixel the subject's coverage of its footprint, as a downscaled render).
fn plate(w: usize, h: usize, edge: f64, scale: f64) -> Buf {
    let (bw, bh) = ((w as f64 * scale).round() as u32, (h as f64 * scale).round() as u32);
    let mut img = Image::new(bw, bh);
    for (i, p) in img.data.iter_mut().enumerate() {
        let x0 = (i % bw as usize) as f64 / scale;
        let v = ((edge - x0) * scale).clamp(0.0, 1.0) as f32;
        *p = [v, v, v, 1.0];
    }
    Buf { img, offset: [0.0, 0.0], scale, draw_scale: 1.0 }
}

/// The model's view of that edge: a mask at a quarter of the layer's width, soft over the low
/// pixel the edge crosses.
fn coarse(w: usize, h: usize, edge: f64) -> Arc<Mask> {
    let (mw, mh) = (w / 4, h / 4);
    let matte = (0..mw * mh)
        .map(|i| {
            let x0 = (i % mw) as f64 * 4.0;
            (((edge - x0) / 4.0).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect();
    Arc::new(Mask { w: mw, h: mh, matte, refine: vec![0; mw * mh], ..Default::default() })
}

fn edge_error(a: &Plane, edge: f64, scale: f64) -> f64 {
    a.data
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = ((i % a.w) as f64 + 0.5) / scale;
            (f64::from(*v) - if x < edge { 1.0 } else { 0.0 }).abs()
        })
        .sum::<f64>()
        / a.h as f64
}

#[test]
fn guided_edges_follow_the_picture_better_than_bilinear() {
    let (w, h, edge) = (64, 16, 29.0);
    let m = [coarse(w, h, edge)];
    let buf = plate(w, h, edge, 1.0);
    let guide = guide_on_grid(&buf, w, h);
    let guided = union_on_grid(&m, w, h, Some(&guide));
    let bilinear = union_on_grid(&m, w, h, None);
    let (eg, eb) = (edge_error(&guided, edge, 1.0), edge_error(&bilinear, edge, 1.0));
    assert!(eg < eb * 0.5, "guided {eg:.3} px per row vs bilinear {eb:.3}");
    // A flat picture gives the bilinear result.
    let flat = guide_on_grid(&plate(w, h, 1000.0, 1.0), w, h);
    let same = union_on_grid(&m, w, h, Some(&flat));
    assert!(same.data.iter().zip(&bilinear.data).all(|(a, b)| (a - b).abs() < 1e-5));
}

#[test]
fn a_half_preview_matches_full_resolution_downsampled() {
    let (w, h, edge) = (64, 16, 29.0);
    let m = [coarse(w, h, edge)];
    let full = union_on_grid(&m, w, h, Some(&guide_on_grid(&plate(w, h, edge, 1.0), w, h)));
    let half = union_on_grid(&m, w / 2, h / 2, Some(&guide_on_grid(&plate(w, h, edge, 0.5), w / 2, h / 2)));
    let (mut worst, mut sum) = (0f32, 0f32);
    for y in 0..h / 2 {
        for x in 0..w / 2 {
            let down = (full.get(2 * x, 2 * y) + full.get(2 * x + 1, 2 * y) + full.get(2 * x, 2 * y + 1) + full.get(2 * x + 1, 2 * y + 1)) / 4.0;
            let d = (half.get(x, y) - down).abs();
            worst = worst.max(d);
            sum += d;
        }
    }
    let mean = sum / (w * h / 4) as f32;
    // The edge column may differ by a quarter (the half guide sees the edge pixel as grey).
    assert!(worst < 0.3 && mean < 0.01, "worst difference {worst}, mean {mean}");
}

#[test]
fn the_guide_sits_where_the_buffer_does() {
    let mut buf = plate(8, 4, 4.0, 1.0);
    buf.offset = [2.0, 1.0];
    let g = guide_on_grid(&buf, 8, 4);
    // Layer x maps to buffer x + 2: layer x = 0, 1 are buffer 2, 3 (white); layer 2.. black;
    // the last buffer row is past the layer, layer row 3 is past the buffer.
    assert_eq!((g.get(0, 0), g.get(1, 0), g.get(2, 0)), (1.0, 1.0, 0.0));
    assert_eq!(g.get(0, 3), 0.0);
}

// ---------------------------------------------------------------- masks, Freeze

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> crate::MaskShape {
    crate::MaskShape { name: "Mask".into(), points: vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed: true, inverted: false }
}

fn run_masked(host: &Stub, p: &Params, seed: u32, masks: &[crate::MaskShape]) -> Image {
    let ctx = EffectCtx {
        params: p,
        time: 0.2,
        layer_size: [W as f64, H as f64],
        seed,
        adjustment: false,
        env: EffectEnv { host: Some(host), frame_rate: 25.0, masks, ..Default::default() },
    };
    crate::apply(&specs()[0], &ctx, Buf { img: input(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

/// Include adds its area, Exclude takes its own away, and a Force In override inside the
/// Exclude mask still wins (model < masks < overrides).
#[test]
fn autocutout_include_and_exclude_masks_come_after_the_model_and_before_the_overrides() {
    let mut host = Stub::default();
    host.masks.insert((1, 5), left());
    let masks = [rect(25.0, 0.0, 35.0, 20.0), rect(0.0, 0.0, 10.0, 20.0)];
    let mut d = CutoutData::from_json(&data_json(&[(1, true)]));
    let base = params(&[(DATA, Value::Str(d.to_json())), ("include/mask1", num(1.0)), ("exclude/mask1", num(2.0))]);
    let out = run_masked(&host, &base, 1540, &masks);
    assert!(alpha(&out, 30, 10) > 0.99, "the include mask adds its area");
    assert!(alpha(&out, 5, 10) < 0.01, "the exclude mask removes the model's");
    assert!(alpha(&out, 15, 10) > 0.99, "the model's area outside the masks stays");
    assert!(alpha(&out, 22, 10) < 0.01);
    // A Force In override inside the exclude mask wins.
    d.overrides.push(Override { id: 1, object: 1, kind: OverrideKind::In, frame: 5, radius: 2.0, points: vec![[5.0, 10.0]], ..Default::default() });
    let p = params(&[(DATA, Value::Str(d.to_json())), ("include/mask1", num(1.0)), ("exclude/mask1", num(2.0))]);
    let out = run_masked(&host, &p, 1540, &masks);
    assert!(alpha(&out, 5, 10) > 0.99, "Force In wins inside the exclude mask");
    assert!(alpha(&out, 1, 10) < 0.01);
    // A slot naming a mask the layer doesn't have is ignored.
    let gone = params(&[(DATA, Value::Str(data_json(&[(1, true)]))), ("include/mask1", num(9.0))]);
    let out = run_masked(&host, &gone, 1540, &masks);
    assert!(alpha(&out, 30, 10) < 0.01 && alpha(&out, 5, 10) > 0.99);
}

/// With nothing prompted, an include mask alone still cuts the layer to its area.
#[test]
fn autocutout_an_include_mask_works_without_prompts() {
    let host = Stub::default();
    let p = params(&[("include/mask1", num(1.0))]);
    let out = run_masked(&host, &p, 1541, &[rect(25.0, 0.0, 35.0, 20.0)]);
    assert!(alpha(&out, 30, 10) > 0.99 && alpha(&out, 5, 10) < 0.01);
}

/// A fresh folder under the temporary folder for a frozen-frames test.
fn sidecar(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-1540-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Freeze `matte` (W × H) as source frame 5 of `dir`, with the key of `p`: the Frozen JSON.
fn freeze_into(dir: &std::path::Path, p: &Params, matte: &Plane) -> String {
    let v = frozen::quantize(matte);
    std::fs::write(dir.join(frozen::file_name(5)), frozen::encode(&v, W, H).unwrap()).unwrap();
    let mut idx = frozen::Index { size: [W, H], ..Default::default() };
    idx.frames.insert(5, frozen::Entry { sum: frozen::plane_sum(&v), key: frozen::key(p, [W as f64, H as f64], 25.0) });
    let bytes = serde_json::to_vec(&idx).unwrap();
    std::fs::write(dir.join(frozen::INDEX), &bytes).unwrap();
    let folder = dir.to_string_lossy().to_string();
    frozen::forget(&folder);
    frozen::Frozen { folder, rel: String::new(), frames: [0, 9], checksum: frozen::checksum(&bytes), auto: false }.to_json()
}

/// A frozen frame renders from the sidecar (no mask asked), a prompt edit changes nothing, a
/// changed setting or a deleted frame renders live (FrozenLive).
#[test]
fn autocutout_frozen_frames_render_from_the_sidecar_until_they_cant() {
    let dir = sidecar("render");
    let mut host = Stub::default();
    host.masks.insert((1, 5), left());
    let d = Value::Str(data_json(&[(1, true)]));
    let p = params(&[(DATA, d.clone())]);
    // The frozen matte: the right quarter only (not what the model says).
    let matte = Plane { w: W as usize, h: H as usize, data: (0..W * H).map(|i| if i % W >= 30 { 1.0 } else { 0.0 }).collect() };
    let fz = freeze_into(&dir, &p, &matte);
    let fp = params(&[(DATA, d.clone()), (frozen::FROZEN, Value::Str(fz.clone()))]);
    let out = run_with(&host, &fp, 1542);
    assert!(alpha(&out, 35, 10) > 0.99 && alpha(&out, 5, 10) < 0.01, "the frozen matte, not the model's");
    assert_eq!(last_status(1542), Some(Status::Frozen));
    let asked = host.asked.lock().unwrap().len();
    assert_eq!(asked, 0, "no mask asked for");
    // A prompt edit (Data) changes nothing; Output is view-only.
    let edited = params(&[(DATA, Value::Str(data_json(&[(1, true), (2, true)]))), (frozen::FROZEN, Value::Str(fz.clone())), ("output", Value::Enum(2))]);
    let bg = run_with(&host, &edited, 1542);
    assert!(alpha(&bg, 35, 10) < 0.01 && alpha(&bg, 5, 10) > 0.99, "Show Background of the frozen matte");
    // A changed setting: live.
    let choked = params(&[(DATA, d.clone()), (frozen::FROZEN, Value::Str(fz.clone())), ("choke", num(1.0))]);
    let live = run_with(&host, &choked, 1542);
    assert!(alpha(&live, 5, 10) > 0.99, "live: the model's mask");
    assert_eq!(last_status(1542), Some(Status::FrozenLive));
    // A deleted frame: live, with the status saying so.
    std::fs::remove_file(dir.join(frozen::file_name(5))).unwrap();
    frozen::forget(&dir.to_string_lossy());
    let live = run_with(&host, &fp, 1543);
    assert!(alpha(&live, 5, 10) > 0.99 && alpha(&live, 35, 10) < 0.01);
    assert_eq!(last_status(1543), Some(Status::FrozenLive));
    // A frame outside the frozen ones isn't frozen at all.
    assert!(matches!(frozen::lookup(&fp, [W as f64, H as f64], 25.0, 50), frozen::Found::No));
    let _ = std::fs::remove_dir_all(&dir);
}

/// PNG chunk CRC (for the hand-made header below).
fn crc32(b: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for x in b {
        c ^= u32::from(*x);
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// A sidecar PNG of another size, or one whose header claims a huge plane, is refused before
/// decoding; a changed index is refused too. The frame renders live.
#[test]
fn autocutout_a_wrong_sized_or_oversized_frozen_frame_is_refused() {
    let dir = sidecar("size");
    let host = Stub::default();
    let p = params(&[]);
    let full = Plane { w: W as usize, h: H as usize, data: vec![1.0; (W * H) as usize] };
    let fz = freeze_into(&dir, &p, &full);
    let fp = params(&[(frozen::FROZEN, Value::Str(fz.clone()))]);
    assert!(matches!(frozen::lookup(&fp, [W as f64, H as f64], 25.0, 5), frozen::Found::Frame(_)));
    // Another size.
    let small = frozen::encode(&[65535; 4], 2, 2).unwrap();
    assert!(frozen::decode(&small, W, H).unwrap_err().contains("2 × 2"));
    // A header claiming 70000 × 70000 (the IHDR patched, CRC fixed): refused unread.
    let mut big = small.clone();
    big[16..20].copy_from_slice(&70_000u32.to_be_bytes());
    big[20..24].copy_from_slice(&70_000u32.to_be_bytes());
    let crc = crc32(&big[12..29]);
    big[29..33].copy_from_slice(&crc.to_be_bytes());
    assert!(frozen::decode(&big, 70_000, 70_000).unwrap_err().contains("too large"));
    std::fs::write(dir.join(frozen::file_name(5)), &big).unwrap();
    frozen::forget(&dir.to_string_lossy());
    let out = run_with(&host, &fp, 1544);
    assert!(matches!(frozen::lookup(&fp, [W as f64, H as f64], 25.0, 5), frozen::Found::Live(_)));
    assert_eq!(out.data, input().data, "live: nothing prompted, the layer as it is");
    // A changed index.
    std::fs::write(dir.join(frozen::INDEX), b"{}").unwrap();
    frozen::forget(&dir.to_string_lossy());
    assert!(!frozen::intact(&fp));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Freeze's capture is keyed by the source frame: a render of another frame
/// of the same instance that runs nested on the capturing thread (rayon's work stealing) neither
/// hands its matte over nor bypasses the frozen frames, and the outer capture still gets its own.
#[test]
fn autocutout_a_nested_render_of_another_frame_is_not_captured() {
    let plane = |v: f32| Plane { w: 2, h: 1, data: vec![v; 2] };
    let ((), got) = frozen::capture(7, 3, || {
        assert!(frozen::capturing(7, 3) && !frozen::capturing(7, 4) && !frozen::capturing(8, 3));
        // A stolen job: frame 4 of the same instance, with its own (nested) capture or none.
        let ((), inner) = frozen::capture(7, 4, || frozen::captured(7, 4, &plane(0.25)));
        assert_eq!(inner.map(|p| p.data), Some(vec![0.25; 2]));
        frozen::captured(7, 4, &plane(0.5)); // no capture of frame 4 here: ignored
        frozen::captured(8, 3, &plane(0.5)); // another instance: ignored
        assert!(frozen::capturing(7, 3), "the outer capture is back");
        frozen::captured(7, 3, &plane(0.75));
    });
    assert_eq!(got.map(|p| p.data), Some(vec![0.75; 2]));
    let ((), none) = frozen::capture(7, 3, || frozen::captured(7, 9, &plane(1.0)));
    assert!(none.is_none(), "another frame's matte is never handed over");
    assert!(!frozen::capturing(7, 3), "nothing is captured afterwards");
}

// ---------------------------------------------------------------- Hollistic: the Edge section

/// A 64 × 64 plane with a hard square from 16 to 48, and a one-pixel spike sticking out of it.
fn square_with_spike() -> Plane {
    let (w, h) = (64usize, 64usize);
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let inside = (16..48).contains(&x) && (16..48).contains(&y);
            let spike = x == 32 && (6..16).contains(&y);
            if inside || spike { 1.0 } else { 0.0 }
        })
        .collect();
    Plane { w, h, data }
}

fn area(p: &Plane) -> f32 {
    p.data.iter().sum()
}

/// Smooth and Shift at 0 leave the matte exactly as Choke and Feather made it (old projects
/// render the same).
#[test]
fn smooth_and_shift_at_zero_change_nothing() {
    let a = square_with_spike();
    let old = shape(a.clone(), 2.0, 3.0, 1.0);
    let new = shape_edge(a, Edge { choke: 2.0, feather: 3.0, ..Edge::default() }, 1.0);
    assert_eq!(old.data, new.data);
}

/// Smooth rounds off the spike and keeps the square's edge sharp; the square stays about the same.
#[test]
fn smooth_removes_jaggies_and_keeps_a_sharp_edge() {
    let a = square_with_spike();
    let s = shape_edge(a.clone(), Edge { smooth: 50.0, ..Edge::default() }, 1.0);
    assert!(s.data[10 * 64 + 32] < 0.05, "the spike is gone: {}", s.data[10 * 64 + 32]);
    assert!(s.data[32 * 64 + 32] > 0.99, "the middle stays solid");
    let soft = s.data.iter().filter(|v| **v > 0.05 && **v < 0.95).count();
    let edge = s.data.iter().filter(|v| **v >= 0.5).count();
    assert!(soft < edge / 4, "the edge stays sharp ({soft} soft pixels)");
    let (before, after) = (32.0 * 32.0, area(&s));
    assert!((after - before).abs() < before * 0.1, "about the same area: {after} vs {before}");
}

/// Shift moves the edge out (more area) or in (less), with or without Feather.
#[test]
fn shift_moves_the_edge_out_and_in() {
    let a = square_with_spike();
    for feather in [0.0, 6.0] {
        let base = area(&shape_edge(a.clone(), Edge { feather, ..Edge::default() }, 1.0));
        let out = area(&shape_edge(a.clone(), Edge { feather, shift: 60.0, ..Edge::default() }, 1.0));
        let inn = area(&shape_edge(a.clone(), Edge { feather, shift: -60.0, ..Edge::default() }, 1.0));
        assert!(out > base + 10.0, "feather {feather}: out {out} vs {base}");
        assert!(inn < base - 10.0, "feather {feather}: in {inn} vs {base}");
    }
    // Hostile values are clamped, not trusted.
    let p = shape_edge(a, Edge { shift: f64::INFINITY, smooth: 1e9, ..Edge::default() }, 1.0);
    assert!(p.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
}

/// The instance's Smooth and Shift reach the render (a wider Shift draws more of the layer).
#[test]
fn edge_settings_are_read_from_the_parameters() {
    let p = params(&[("smooth", Value::Scalar(20.0)), ("shift", Value::Scalar(-30.0)), ("feather", Value::Scalar(4.0)), ("choke", Value::Scalar(1.0))]);
    assert_eq!(Edge::of(&p), Edge { smooth: 20.0, choke: 1.0, feather: 4.0, shift: -30.0 });
    let nan = params(&[("smooth", Value::Scalar(f64::NAN))]);
    assert_eq!(Edge::of(&nan).smooth, 0.0);
}

/// A Freeze made before Smooth and Shift existed keeps its key while they stay at 0; setting one
/// changes it (that frame renders live).
#[test]
fn smooth_and_shift_at_zero_keep_old_frozen_keys() {
    let mut old = params(&[]);
    old.values.remove("smooth");
    old.values.remove("shift");
    let now = params(&[]);
    assert_eq!(frozen::key(&old, [40.0, 20.0], 24.0), frozen::key(&now, [40.0, 20.0], 24.0));
    let set = params(&[("shift", Value::Scalar(10.0))]);
    assert_ne!(frozen::key(&set, [40.0, 20.0], 24.0), frozen::key(&now, [40.0, 20.0], 24.0));
}

/// Hollistic: an automatic Freeze says so in its JSON; a manual one's JSON is as before.
#[test]
fn auto_freezes_say_so() {
    let f = frozen::Frozen { folder: "x".into(), auto: true, ..Default::default() };
    assert!(frozen::Frozen::from_json(&f.to_json()).is_some_and(|g| g.auto));
    let m = frozen::Frozen { folder: "x".into(), ..Default::default() };
    assert!(!m.to_json().contains("auto"));
}
