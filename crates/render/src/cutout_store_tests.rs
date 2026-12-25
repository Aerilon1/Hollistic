//! Remove Background's store: mask keys, the render's use of them, embeddings.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_effects::autocutout::{self, CutoutReq, Mask};
use effectcraft_effects::autocutout::{Anchor, CutoutData, Object, Prompt};
use effectcraft_keyframe::Value;
use effectcraft_project::{AlphaMode, Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_time::{FrameRate, Tick};

use super::*;
use crate::{EvalCtx, FootageSource, Image, RenderOpts, Renderer};

/// The export-failure record and the AI slots are process-wide: take turns with the AI tests.
use crate::tests_ai::TURN;

struct Grey;

impl FootageSource for Grey {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(f.width, f.height);
        img.data.iter_mut().for_each(|p| *p = [0.5, 0.5, 0.5, 1.0]);
        Some(Arc::new(img))
    }
}

fn data(anchors: &[i64]) -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), ..Default::default() }],
        anchors: anchors
            .iter()
            .map(|f| Anchor { frame: *f, object: 1, points: vec![Prompt { x: 2.0, y: 2.0, positive: true }], ..Default::default() })
            .collect(),
        ..Default::default()
    }
}

/// A 16 × 8 comp with a 16 × 8 clip running Remove Background with `d`; `path` keeps the tests'
/// sources apart.
fn setup(path: &str, d: &CutoutData) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_30,
        duration: Tick::from_seconds_f64(1.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    p.comp_mut(cid).unwrap().layers.push(l);
    let spec = effectcraft_effects::find(autocutout::ID).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    g.prop_mut(autocutout::DATA).unwrap().value = Value::Str(d.to_json());
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(g.into());
    (p, cid)
}

/// The clip's source stamp, as the effect's host gives it.
fn stamp(p: &Project, cid: ItemId) -> u64 {
    let r = Renderer::new(p, &Grey, RenderOpts::default());
    let LayerSource::Footage { item } = p.comp(cid).unwrap().layers[0].source else { panic!() };
    let ItemKind::Footage(f) = &p.item(item).unwrap().kind else { panic!() };
    crate::ai_fx_host::footage_source(&r, f)
}

/// The mask request of object 1 on source frame `frame`.
fn req(p: &Project, cid: ItemId, d: &CutoutData, frame: i64) -> CutoutReq {
    autocutout::requests(d, stamp(p, cid), frame, autocutout::MODELS[1])[0]
}

/// A 16 × 8 mask: columns `cols` in.
fn mk(cols: std::ops::Range<usize>) -> Mask {
    let matte = (0..16 * 8).map(|i| if cols.contains(&(i % 16)) { 255 } else { 0 }).collect();
    Mask { w: 16, h: 8, matte, ..Default::default() }
}

fn alphas(p: &Project, cid: ItemId, frame: i64, draft: bool) -> Vec<f32> {
    let r = Renderer::new(p, &Grey, RenderOpts { draft, ..RenderOpts::default() });
    let img = r.comp_frame(cid, FrameRate::FPS_30.tick_of(frame));
    (0..16).map(|x| img.get(x, 4)[3]).collect()
}

#[test]
fn cutout_store_a_prompt_change_on_anchor_b_rekeys_its_two_segments_only() {
    let (p, cid) = setup("cutout-keys.mov", &data(&[10, 40, 70]));
    let d = data(&[10, 40, 70]);
    let mut e = d.clone();
    e.anchors[1].points[0].x = 3.0;
    // Frames in A-B, B-C and C..: the first two move, the last stays.
    let key = |d: &CutoutData, f: i64| mask_key(&req(&p, cid, d, f));
    assert_ne!(key(&d, 25), key(&e, 25));
    assert_ne!(key(&d, 55), key(&e, 55));
    assert_eq!(key(&d, 90), key(&e, 90));
    assert_eq!(key(&d, 5), key(&e, 5));
    // Another model or object is another mask.
    let mut r = req(&p, cid, &d, 25);
    let k = mask_key(&r);
    r.model = autocutout::MODELS[0];
    assert_ne!(mask_key(&r), k);
}

#[test]
fn cutout_store_the_render_uses_the_frames_mask_and_a_moved_layer_keeps_it() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let d = data(&[0]);
    let (mut p, cid) = setup("cutout-render.mov", &d);
    put_mask(&req(&p, cid, &d, 0), mk(0..8)).unwrap();
    let a = alphas(&p, cid, 0, true);
    assert!(a[..8].iter().all(|v| *v > 0.99) && a[8..].iter().all(|v| *v < 0.01), "{a:?}");
    // Moving the layer 4 px right keeps the key: the matte moves with the picture.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    let pos = l.props.prop_mut("transform/position").unwrap();
    let Value::Vec3(v) = pos.value.clone() else { panic!("{:?}", pos.value) };
    pos.value = Value::Vec3([v[0] + 4.0, v[1], v[2]]);
    let a = alphas(&p, cid, 0, true);
    assert!(a[4..12].iter().all(|v| *v > 0.99) && a[12..].iter().all(|v| *v < 0.01), "{a:?}");
}

#[test]
fn cutout_store_a_pending_frame_draws_the_nearest_mask_until_its_own_lands() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let d = data(&[0]);
    let (p, cid) = setup("cutout-pending.mov", &d);
    put_mask(&req(&p, cid, &d, 0), mk(0..8)).unwrap();
    // Frame 3 has no mask yet: a draft draws frame 0's (the nearest in its segment).
    let a = alphas(&p, cid, 3, true);
    assert!(a[0] > 0.99 && a[15] < 0.01, "{a:?}");
    // The layer's cache key follows the masks: putting frame 3's changes it, and the next render
    // uses the new mask.
    let comp = p.comp(cid).unwrap();
    let ctx = EvalCtx::new(&p, cid, comp, FrameRate::FPS_30.tick_of(3));
    let k0 = crate::cache::input_key(&ctx, &comp.layers[0], 1.0, true, false, 1);
    put_mask(&req(&p, cid, &d, 3), mk(8..16)).unwrap();
    assert_ne!(crate::cache::input_key(&ctx, &comp.layers[0], 1.0, true, false, 1), k0);
    let a = alphas(&p, cid, 3, true);
    assert!(a[0] < 0.01 && a[15] > 0.99, "{a:?}");
}

/// A viewer frame drawn with a pending mask is provisional (the layer and
/// disk caches don't keep it: the mask epoch in their keys starts anew in each process, so a
/// later session, or an export, would take it); once the frame's own mask is in, it isn't.
#[test]
fn cutout_store_a_viewer_frame_of_a_pending_mask_is_provisional() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let d = data(&[0]);
    let (p, cid) = setup("cutout-provisional.mov", &d);
    put_mask(&req(&p, cid, &d, 0), mk(0..8)).unwrap();
    let viewer = |frame: i64| {
        let r = Renderer::new(&p, &Grey, RenderOpts { draft: true, ..RenderOpts::default() });
        let t = Ticket::new(RANK_VIEWER);
        with_ticket(t.clone(), || r.comp_frame(cid, FrameRate::FPS_30.tick_of(frame)));
        t.is_provisional()
    };
    assert!(viewer(4), "frame 4 shows frame 0's mask: provisional");
    assert!(!viewer(0), "frame 0 has its own mask");
    put_mask(&req(&p, cid, &d, 4), mk(8..16)).unwrap();
    assert!(!viewer(4), "its own mask landed");
}

#[test]
fn cutout_store_a_final_render_with_a_missing_mask_stops_with_the_step_named() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let d = data(&[0]);
    let (p, cid) = setup("cutout-final.mov", &d);
    // A draft (a viewer's scrub) counts nothing.
    let n0 = crate::ai::export_failures();
    alphas(&p, cid, 2, true);
    assert_eq!(crate::ai::export_failures(), n0);
    // A final render without a frame job (an export) counts the step and names it.
    alphas(&p, cid, 2, false);
    assert!(crate::ai::export_failures() > n0);
    assert!(crate::ai::last_failure().contains("Remove Background: source frame 2 isn't ready"), "{}", crate::ai::last_failure());
}

#[test]
fn cutout_store_a_mask_comes_back_from_the_disk_cache_after_the_memory_drops_it() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner()); // The store is process-wide
    let dir = std::env::temp_dir().join(format!("ec-cutout-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dc = crate::disk_cache::DiskCache::open(&dir, 1 << 30).unwrap();
    let store: Arc<dyn roto::SegStore> = dc.clone();
    roto::set_seg_store(Some(Arc::downgrade(&store)));
    let d = data(&[0]);
    let (p, cid) = setup("cutout-disk.mov", &d);
    let r = req(&p, cid, &d, 0);
    let mut m = mk(0..5);
    m.matte[3] = 77;
    // The disk cache is process-wide while it is set and its write queue holds 64
    // entries: the other tests' masks (stored meanwhile) can fill it and drop this write, so it
    // is put again until it lands (the flake seen 2 runs in 15 on the earlier tip).
    let mut back = None;
    for _ in 0..50 {
        put_mask(&r, m.clone()).unwrap();
        dc.flush();
        roto::forget([mask_key(&r)]);
        assert!(roto::cached(mask_key(&r), 1.0).is_none(), "out of memory");
        back = mask(&r);
        if back.is_some() {
            break;
        }
    }
    let back = back.expect("from the disk cache");
    assert_eq!(back.matte, m.matte);
    roto::set_seg_store(None);
    drop(store);
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
    // Without a disk cache (headless) the masks stay in memory.
    let r2 = CutoutReq { frame: 1, ..r };
    put_mask(&r2, mk(0..2)).unwrap();
    assert!(mask(&r2).is_some());
    // A damaged mask is refused.
    assert!(put_mask(&r2, Mask { w: 4, h: 4, matte: vec![0; 3], ..Default::default() }).is_none());
}

#[test]
fn cutout_store_embeddings_live_in_ram_without_a_store_and_on_disk_with_one() {
    let e = Embedding { top: vec![0.5, -1.25, 3.0], high_res_0: vec![0.125; 5], high_res_1: vec![2.0, 4.0] };
    // Headless: RAM.
    put_embedding_in(None, 901, 3, "m", e.clone());
    assert_eq!(embedding_in(None, 901, 3, "m").as_deref(), Some(&e));
    assert!(embedding_in(None, 901, 4, "m").is_none());
    assert!(embedding_in(None, 902, 3, "m").is_none());
    // A disk store keeps it across a RAM purge (float16: these values are exact).
    let dir = std::env::temp_dir().join(format!("ec-cutout-embed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    put_embedding_in(Some(&fs), 903, 7, "m", e.clone());
    purge_embeddings();
    assert_eq!(embedding_in(Some(&fs), 903, 7, "m").as_deref(), Some(&e));
    assert!(Embedding::decode(&[1, 0, 0, 0, 9]).is_none(), "a short entry");
    drop(fs);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A frame's two-pass score lives on disk beside the embeddings, so it survives a
/// restart (the store reopened, RAM empty); a score gone from both reads "not scored", never 1.
#[test]
fn cutout_store_the_two_pass_score_survives_a_store_reload() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-score-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (key, other) = (0x2940_5c0e_u64, 0x2940_5c0f_u64);
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    note_disagreement_in(Some(&fs), key, 0.42);
    note_disagreement_in(Some(&fs), other, 0.9);
    assert_eq!(disagreement_in(Some(&fs), key), Some(0.42));
    // A restart: RAM is empty, the store is opened again.
    drop(fs);
    forget_scores_in_ram(&[key, other]);
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    assert_eq!(disagreement_in(Some(&fs), key), Some(0.42), "from the disk entry");
    // Evicted from the store (and RAM): not scored.
    fs.remove(score_key(other));
    forget_scores_in_ram(&[other]);
    assert_eq!(disagreement_in(Some(&fs), other), None);
    // Headless (no store): RAM only, and a damaged entry reads as none.
    forget_scores_in_ram(&[key]);
    assert_eq!(disagreement_in(None, key), None);
    assert_eq!(score_of(&[1, 0, 0, 0]), None, "a short entry");
    assert_eq!(score_of(&score_bytes(f32::NAN)), None);
    drop(fs);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Soft alphas: kept in RAM and the `cutoutMasks` store (they survive a RAM purge),
/// a damaged plane is refused, a forgotten one is gone from both and the epoch moves.
#[test]
fn cutout_store_soft_alphas_round_trip_and_are_forgotten() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-soft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fs = FileStore::open(&dir, Kind::CutoutMasks).unwrap();
    let a = SoftAlpha { w: 4, h: 3, data: (0..12).map(|v| v * 20).collect() };
    let e0 = epoch();
    put_soft_in(Some(&fs), 15_501, a.clone()).unwrap();
    assert!(epoch() > e0, "a put moves the epoch");
    assert_eq!(soft_in(Some(&fs), 15_501).as_deref(), Some(&a));
    purge_soft();
    assert_eq!(soft_in(Some(&fs), 15_501).as_deref(), Some(&a), "from the disk store");
    assert!(soft_in(Some(&fs), 15_502).is_none());
    assert!(put_soft_in(Some(&fs), 15_503, SoftAlpha { w: 4, h: 3, data: vec![0; 5] }).is_none(), "damaged");
    let e1 = epoch();
    forget_soft_in(Some(&fs), &[15_501]);
    assert!(epoch() > e1, "a forget moves the epoch");
    assert!(soft_in(Some(&fs), 15_501).is_none(), "gone from RAM and disk");
    // A damaged disk entry reads as none.
    fs.put(soft_key(15_504), Codec::for_precision(Precision::U8), &[1, 0, 0, 0, 9]);
    assert!(soft_in(Some(&fs), 15_504).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The model's IoU estimate lives on disk beside the two-pass score: after a
/// restart the frame is still listed as a problem; forgetting its stats drops the entry.
#[test]
fn cutout_store_a_low_iou_frame_stays_a_problem_after_a_restart() {
    use effectcraft_effects::autocutout::{Anchor, CutoutData, Object, Prompt};
    let dir = std::env::temp_dir().join(format!("ec-cutout-iou-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    let d = CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), visible: true, ..Default::default() }],
        anchors: vec![Anchor { frame: 3, object: 1, points: vec![Prompt { x: 1.0, y: 1.0, positive: true }], ..Default::default() }],
        ..Default::default()
    };
    let r = autocutout::requests(&d, 0x2950_0002, 3, "sam2.1-tiny").into_iter().next().unwrap();
    put_mask(&r, Mask { w: 4, h: 4, matte: vec![255; 16], ..Default::default() }).unwrap();
    note_iou_in(Some(&fs), &r, 0.2);
    let listed = |fs: Option<&FileStore>| crate::cutout_prop::problems_in(fs, &d, [3, 3], 0x2950_0002, "sam2.1-tiny").len();
    assert_eq!(listed(Some(&fs)), 1, "this session");
    // A restart: RAM is empty, the store is opened again.
    drop(fs);
    forget_iou_in_ram(&[mask_key(&r)]);
    assert_eq!(listed(None), 0, "without the store: RAM only");
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    assert_eq!(listed(Some(&fs)), 1, "from the disk entry");
    assert_eq!(iou_in(Some(&fs), &r), Some(0.2));
    fs.remove(iou_key(mask_key(&r)));
    forget_iou_in_ram(&[mask_key(&r)]);
    assert_eq!(iou_in(Some(&fs), &r), None, "gone from both");
    drop(fs);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The span bar's recompute asks for the two-pass score of every frame
/// four times a second while masks stream in; a frame known to have none (no RAM entry, no disk
/// entry) isn't looked up on disk again until it is scored.
#[test]
fn cutout_store_an_unscored_frame_is_not_read_from_disk_twice() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-unscored-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let fs = FileStore::open(&dir, Kind::CutoutEmbeddings).unwrap();
    let keys: Vec<u64> = (0..1200u64).map(|k| 0x2952_0000_0000 + k).collect();
    let pass = |fs: &FileStore| {
        let t = std::time::Instant::now();
        let n = keys.iter().filter(|k| disagreement_in(Some(fs), **k).is_some()).count();
        (n, t.elapsed())
    };
    let (n1, t1) = pass(&fs);
    // Written to the store behind the cache's back: only a disk read could find them.
    for k in &keys {
        fs.put(score_key(*k), Codec::RAW, &score_bytes(0.3));
    }
    let (n2, t2) = pass(&fs);
    eprintln!("2952 item 8: 1200 unscored frames: first pass {t1:?} (disk), second {t2:?} (no read)");
    assert_eq!((n1, n2), (0, 0), "the second pass read no file");
    // Scoring a frame (a pass made its mask) lifts the mark.
    note_disagreement_in(Some(&fs), keys[7], 0.5);
    assert_eq!(disagreement_in(Some(&fs), keys[7]), Some(0.5));
    drop(fs);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The span bar's recompute (four times a
/// second while masks stream in) reads no mask file: an unmade frame and a frame with its mask on
/// disk are told from the index, and a frame whose area is noted needs no mask read.
#[test]
fn cutout_store_the_span_bar_reads_no_mask_file_for_frames_it_knows() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::temp_dir().join(format!("ec-cutout-known-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dc = crate::disk_cache::DiskCache::open(&dir, 1 << 30).unwrap();
    let store: Arc<dyn roto::SegStore> = dc.clone();
    roto::set_seg_store(Some(Arc::downgrade(&store)));
    let d = data(&[0]);
    let (p, cid) = setup("cutout-known.mov", &d);
    let r0 = req(&p, cid, &d, 0);
    let reqs: Vec<CutoutReq> = (0..1000).map(|f| CutoutReq { frame: 100_000 + f, ..r0 }).collect();
    let reads = || dc.stats().hits;
    let start = reads();
    assert!(reqs.iter().all(|r| !mask_known(r)), "nothing made");
    assert!(reqs.iter().all(|r| mask(r).is_none() && area(r).is_none()));
    assert_eq!(reads(), start, "an unmade frame reads no file");
    // A frame's mask on disk, out of memory (a write can be dropped by a full queue: put again).
    let r = &reqs[5];
    for _ in 0..50 {
        put_mask(r, mk(0..4)).unwrap();
        dc.flush();
        if roto::SegStore::has_seg(&*dc, mask_key(r), 1.0) {
            break;
        }
    }
    roto::forget([mask_key(r)]);
    let before = reads();
    assert!(mask_known(r), "known from the index");
    assert!(roto::cached(mask_key(r), 1.0).is_none(), "not brought into memory");
    assert_eq!(reads(), before, "no file read");
    // The first area reads the mask; the next, the mask out of memory again, doesn't.
    let a = area(r).expect("measured");
    assert_eq!(reads(), before + 1);
    roto::forget([mask_key(r)]);
    assert_eq!(area(r), Some(a));
    assert_eq!(reads(), before + 1, "the noted area");
    roto::set_seg_store(None);
    drop(store);
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A noted area counts only while the frame has a mask ("frames without a
/// mask aren't judged"), and a mask made again under the key is measured again.
#[test]
fn cutout_store_a_noted_area_goes_with_the_mask() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let d = data(&[0]);
    let (p, cid) = setup("cutout-area-gone.mov", &d);
    let r = CutoutReq { frame: 210_000, ..req(&p, cid, &d, 0) };
    put_mask(&r, mk(0..4)).unwrap();
    let a = area(&r).expect("measured");
    // Evicted, with no second-level store (or purged): gone.
    roto::forget([mask_key(&r)]);
    assert_eq!(area(&r), None, "not judged without its mask");
    // Made again, with another result: the new mask's area.
    put_mask(&r, mk(0..8)).unwrap();
    let b = area(&r).expect("measured");
    assert!(b > a, "{b} > {a}");
    // Forgotten through the store's own call, then made again: the same.
    forget_masks([mask_key(&r)]);
    assert_eq!(area(&r), None);
    put_mask(&r, mk(0..2)).unwrap();
    assert!(area(&r).expect("measured") < a);
    forget_masks([mask_key(&r)]);
}

/// A second-level store whose writes land later, like the disk cache's queue.
#[derive(Default)]
struct QueuedSegs {
    queued: std::sync::Mutex<Vec<(u64, effectcraft_track::roto::FrameSeg)>>,
    landed: std::sync::Mutex<std::collections::HashMap<u64, effectcraft_track::roto::FrameSeg>>,
}

impl roto::SegStore for QueuedSegs {
    fn get_seg(&self, key: u64, _: f64) -> Option<effectcraft_track::roto::FrameSeg> {
        self.landed.lock().unwrap().get(&key).cloned()
    }
    fn put_seg(&self, key: u64, _: f64, seg: &effectcraft_track::roto::FrameSeg) {
        self.queued.lock().unwrap().push((key, seg.clone()));
    }
}

/// A mask looked up while its write is still queued (out of memory, not yet in
/// the store) is found once the write lands: a miss is never remembered past the store's own answer.
#[test]
fn cutout_store_a_mask_looked_up_while_its_write_is_queued_is_found_later() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let segs = Arc::new(QueuedSegs::default());
    let dynamic: Arc<dyn roto::SegStore> = segs.clone();
    roto::set_seg_store(Some(Arc::downgrade(&dynamic)));
    let d = data(&[0]);
    let (p, cid) = setup("cutout-queued.mov", &d);
    let r = CutoutReq { frame: 200_000, ..req(&p, cid, &d, 0) };
    put_mask(&r, mk(0..4)).unwrap();
    roto::forget([mask_key(&r)]); // the memory cache evicts it first
    assert!(mask(&r).is_none(), "not in the store yet");
    let queued: Vec<_> = segs.queued.lock().unwrap().drain(..).collect();
    segs.landed.lock().unwrap().extend(queued);
    let back = mask(&r);
    roto::set_seg_store(None);
    assert!(back.is_some(), "the write landed: the mask is there");
}

/// A mask made again under a key that holds one replaces it in memory and on disk
/// (a restart reads the mask the stats were noted for), and what was noted about the old one goes.
#[test]
fn cutout_store_a_mask_made_again_replaces_both_copies() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::temp_dir().join(format!("ec-cutout-replace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dc = crate::disk_cache::DiskCache::open(&dir, 1 << 30).unwrap();
    let store: Arc<dyn roto::SegStore> = dc.clone();
    roto::set_seg_store(Some(Arc::downgrade(&store)));
    let d = data(&[0]);
    let (p, cid) = setup("cutout-replace.mov", &d);
    let r = CutoutReq { frame: 220_000, ..req(&p, cid, &d, 0) };
    // A write can be dropped by a full queue: put again.
    let put_on_disk = |key: u64, put: &dyn Fn()| {
        for _ in 0..50 {
            put();
            dc.flush();
            if roto::SegStore::has_seg(&*dc, key, 1.0) {
                return;
            }
        }
        panic!("the write never landed");
    };
    put_on_disk(mask_key(&r), &|| {
        put_mask(&r, mk(0..4)).unwrap();
    });
    note_iou(&r, 0.2);
    note_disagreement(mask_key(&r), 0.2);
    assert_eq!((iou(&r), disagreement(&r)), (Some(0.2), Some(0.2)));
    let before = epoch();
    put_on_disk(mask_key(&r), &|| {
        put_mask(&r, mk(0..8)).unwrap();
    });
    assert!(epoch() > before, "the viewer draws the new mask");
    assert_eq!((iou(&r), disagreement(&r)), (None, None), "the old mask's");
    assert_eq!(mask(&r).unwrap().matte, mk(0..8).matte, "in memory");
    roto::forget([mask_key(&r)]);
    assert_eq!(mask(&r).unwrap().matte, mk(0..8).matte, "on disk");

    // The fallback's too, its stats under the frame's key.
    let f = CutoutReq { frame: 220_001, ..r };
    put_on_disk(fallback_key(&f), &|| {
        put_fallback_mask(&f, mk(0..4)).unwrap();
    });
    note_iou(&f, 0.2);
    put_on_disk(fallback_key(&f), &|| {
        put_fallback_mask(&f, mk(0..8)).unwrap();
    });
    assert_eq!(iou(&f), None);
    roto::forget([fallback_key(&f)]);
    assert_eq!(mask(&f).unwrap().matte, mk(0..8).matte, "on disk");
    roto::set_seg_store(None);
    drop(store);
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A second-level store kept across "processes" (as the disk cache is).
#[derive(Default)]
struct MapSegs(std::sync::Mutex<std::collections::HashMap<u64, effectcraft_track::roto::FrameSeg>>);

impl roto::SegStore for MapSegs {
    fn get_seg(&self, key: u64, _: f64) -> Option<effectcraft_track::roto::FrameSeg> {
        self.0.lock().unwrap().get(&key).cloned()
    }
    fn put_seg(&self, key: u64, _: f64, seg: &effectcraft_track::roto::FrameSeg) {
        self.0.lock().unwrap().insert(key, seg.clone());
    }
    fn forget_seg(&self, key: u64, _: f64) {
        self.0.lock().unwrap().remove(&key);
    }
}

/// The comp disk key of a Remove Background layer holds across processes while
/// its masks don't change (the frames a session drew are read in the next: the multi-scale
/// pre-render survives a restart), and moves when one does, in this process and every later one,
/// also when this one ends before the masks settled (a later session at the same mask count
/// matched the dropped masks' frames). Regression test: a per-process salt in the
/// key missed every disk entry after a restart; in earlier versions the bare epoch matched across
/// sessions with other masks.
#[test]
fn cutout_store_the_disk_key_holds_across_processes_until_a_mask_changes() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let segs: Arc<dyn roto::SegStore> = Arc::new(MapSegs::default());
    roto::set_seg_store(Some(Arc::downgrade(&segs)));
    let d = data(&[0]);
    let (p, cid) = setup("2686-state.mov", &d);
    let key = || crate::disk_cache::comp_content_key(&p, cid);
    let settle = || std::thread::sleep(std::time::Duration::from_millis(60));
    let r = CutoutReq { frame: 240_000, ..req(&p, cid, &d, 0) };
    // Tests of other modules put masks meanwhile (the epoch is process-wide): a run one of them
    // moved is run again.
    for _ in 0..20 {
        let e0 = epoch();
        restart_mask_state();
        let k1 = key();
        let k1_again = key();
        restart_mask_state();
        let k1_next = key();

        put_mask(&r, mk(0..4)).unwrap();
        let k2 = key();
        settle();
        let k2_written = key();
        restart_mask_state();
        let k2_next = key();

        // A process that ends before its masks settled leaves no state behind.
        put_mask(&r, mk(0..8)).unwrap();
        let k3 = key();
        restart_mask_state();
        let k4 = key();
        forget_masks([mask_key(&r)]);
        let k5 = key();
        if epoch() != e0 + 3 {
            continue;
        }
        assert_eq!(k1_again, k1, "stable in a process");
        assert_eq!(k1_next, k1, "the next process, same masks: the same disk key");
        assert_ne!(k2, k1, "a mask landed: the key moves");
        assert_eq!(k2_written, k2, "writing the state down doesn't move it");
        assert_eq!(k2_next, k2, "the next process keys as this one ended");
        assert!(k4 != k3 && k4 != k2 && k4 != k1, "a process after an unsettled change keys apart");
        assert_ne!(k5, k4, "a forgotten mask moves the key");
        roto::set_seg_store(None);
        return;
    }
    roto::set_seg_store(None);
    panic!("other tests moved the mask epoch in every run");
}
