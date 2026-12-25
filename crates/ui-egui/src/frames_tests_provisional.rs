//! A viewer frame drawn with a stand-in (its job's ticket provisional: a draft's
//! flow or layered field missing, a pending depth map) is shown, but isn't kept as the final
//! frame of its key: it is drawn again once its wait is over.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_engine::render::{FootageSource, Image, RenderOpts};
use effectcraft_engine::time::Tick;
use serde_json::json;

use super::{FrameKey, Frames, RenderSource};

/// Footage whose frame is a stand-in while `pending` (the render marks its job provisional, as a
/// draft's flow miss does), counting its reads.
#[derive(Default)]
struct StandIn {
    pending: AtomicBool,
    reads: AtomicUsize,
}

impl FootageSource for StandIn {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if self.pending.load(Ordering::SeqCst) {
            effectcraft_engine::render::ai::mark_provisional();
        }
        Some(Arc::new(Image::new(8, 8)))
    }
}

fn settle(f: &Frames) {
    for _ in 0..2000 {
        if f.inflight() == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn a_provisional_viewer_frame_is_shown_but_drawn_again_once_due() {
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "A", "width": 8, "height": 8, "duration": 1})).unwrap()["comp"].as_u64().unwrap());
    let clip = Footage { kind: FootageKind::Still, width: 8, height: 8, has_video: true, ..Default::default() };
    let item = Arc::make_mut(&mut s.project).add_item("clip.png", Default::default(), None, ItemKind::Footage(clip));
    s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    let footage = Arc::new(StandIn::default());
    footage.pending.store(true, Ordering::SeqCst);
    let src = RenderSource {
        project: s.project.clone(),
        footage: footage.clone(),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: None,
    };
    let f = Frames::default();
    let key = FrameKey { revision: s.revision, content: f.content_of(&s.project, s.revision, cid), comp: cid.0, frame: 0, scale: 1000, view: 0, opts: 0 };
    let ask = || {
        f.request_urgent(&src, key, cid, Tick::ZERO, RenderOpts::default());
        settle(&f);
    };
    ask();
    let first = footage.reads.load(Ordering::SeqCst);
    assert!(first > 0, "the render read the footage");
    assert_eq!(f.get_for_viewer(&key, None).map(|(k, _)| k), Some(key), "the provisional frame is shown");
    // Asked again at once: no render loop.
    ask();
    assert_eq!(footage.reads.load(Ordering::SeqCst), first, "not drawn again before its wait");
    // The real input lands; once the frame's wait is over the viewer's next ask draws it again.
    footage.pending.store(false, Ordering::SeqCst);
    f.age_provisional_for_test(&key);
    ask();
    let second = footage.reads.load(Ordering::SeqCst);
    assert!(second > first, "a provisional frame isn't kept as the final frame of its key");
    assert!(f.get_for_viewer(&key, None).is_some());
    // Now final: kept, as any frame.
    f.age_provisional_for_test(&key);
    ask();
    assert_eq!(footage.reads.load(Ordering::SeqCst), second, "the final frame is kept");
}

#[test]
fn a_frame_that_stays_provisional_waits_longer_each_time() {
    let mut m = super::frames_provisional::Marks::default();
    let k = FrameKey { revision: 1, content: 1, comp: 1, frame: 0, scale: 1000, view: 0, opts: 0 };
    let first = m.finished(k, true).unwrap();
    let second = m.finished(k, true).unwrap();
    assert_eq!(second, first * 2);
    for _ in 0..10 {
        m.finished(k, true);
    }
    assert_eq!(m.finished(k, true), Some(super::frames_provisional::MAX_WAIT));
    assert_eq!(m.finished(k, false), None);
    assert!(!m.due(&k), "a final frame has no wait");
    assert_eq!(m.finished(k, true), Some(first), "a new run starts at the first wait");
}

#[test]
fn a_provisional_frame_is_due_soon_after_the_flow_or_depth_library_moves() {
    use std::time::Duration;
    let mut m = super::frames_provisional::Marks::default();
    let k = FrameKey { revision: 1, content: 1, comp: 1, frame: 0, scale: 1000, view: 0, opts: 0 };
    m.finished(k, true);
    assert_ne!(m.recheck_moved(&k, 7, 8), Some(Duration::ZERO), "not at once (an analysis stores flow after flow)");
    m.age_min(&k);
    assert_ne!(m.recheck_moved(&k, 7, 7), Some(Duration::ZERO), "nothing moved: it waits");
    assert_eq!(m.recheck_moved(&k, 7, 8), Some(Duration::ZERO), "the libraries moved: drawn again");
    assert!(m.recheck_moved(&k, 7, 7).is_some_and(|d| d <= super::frames_provisional::FIRST_WAIT), "looked at again within a second");
}

fn cpu() -> super::FrameImage {
    super::FrameImage::Cpu(Arc::new(egui::ColorImage::new([2, 2], vec![egui::Color32::BLACK; 4])))
}

/// The idle pass that writes RAM frames missing on disk
/// (`Frames::persist_missing`) wrote a provisional one too: on disk it is a final frame (a later
/// session, or the RAM frame evicted, showed the stand-in for good).
#[test]
fn a_provisional_frame_is_not_written_to_disk_by_the_idle_pass() {
    use super::{DiskCache, disk_cache, frame_disk_key, opts_hash};
    let dir = std::env::temp_dir().join(format!("ec-2604-persist-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let disk = DiskCache::open(&dir, 1 << 30).unwrap();
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "A", "width": 8, "height": 8, "duration": 1})).unwrap()["comp"].as_u64().unwrap());
    s.execute("layer.newSolid", json!({})).unwrap();
    let src = RenderSource {
        project: s.project.clone(),
        footage: Arc::new(effectcraft_engine::render::NoFootage),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: Some(disk.clone()),
    };
    let f = Frames::default();
    let series = FrameKey {
        revision: 1,
        content: f.content_of(&src.project, 1, cid),
        comp: cid.0,
        frame: 0,
        scale: 1000,
        view: 0,
        opts: opts_hash(&RenderOpts::default()) ^ 1,
    };
    let (fin, prov) = (FrameKey { frame: 0, ..series }, FrameKey { frame: 1, ..series });
    {
        let mut c = f.cache.lock().unwrap();
        // With their files and the disk's drop generation (a frame without
        // them is never written)
        let since = || Some(super::DiskSince::of(&disk, disk.drop_generation()));
        c.insert_with(fin, cpu(), Some(Arc::default()), since());
        c.insert_with(prov, cpu(), Some(Arc::default()), since());
        c.provisional.finished(prov, true);
    }
    let on_disk = |k: &FrameKey| {
        let dk = frame_disk_key(&f.content_keys, &src.project, k, opts_hash(&RenderOpts::default()));
        disk.contains(disk_cache::Kind::Frame, dk)
    };
    for _ in 0..1000 {
        f.persist_missing(&src, &series, &RenderOpts::default());
        disk.flush();
        if on_disk(&fin) && f.persisted.lock().unwrap().is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(on_disk(&fin), "the final frame is written");
    assert!(!on_disk(&prov), "the provisional frame isn't");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A frame drawn again because its mark was due is marked before its job is
/// released: a request in between saw the old, due mark and queued the frame once more.
#[test]
fn a_redrawn_frame_is_marked_before_its_job_is_released() {
    let f = Frames::default();
    let worker = f.worker();
    let k = FrameKey { revision: 1, content: 1, comp: 1, frame: 0, scale: 1000, view: 0, opts: 0 };
    {
        let mut c = f.cache.lock().unwrap();
        c.insert(k, cpu());
        c.provisional.finished(k, true);
        c.provisional.age(&k);
    }
    assert!(!f.provisional_kept(&k), "due: a request draws it again");
    // The new render finishes (final): from the job's release on, the old mark is gone.
    f.inflight.lock().unwrap().insert(k);
    worker.finish_key(k, false, cpu(), None, None, web_time::Instant::now(), false);
    assert_eq!(f.inflight(), 0, "released");
    assert!(f.provisional_kept(&k), "a request after the release sees the new frame's mark");
}

/// While a preview plays, the viewer asks for the frame on screen at every
/// UI frame: a due provisional frame was queued urgently each time, ahead of the frames playback
/// needs next (a draft over many flow misses rendered every frame twice). It is drawn again
/// once the preview stops.
#[test]
fn a_provisional_frame_is_not_drawn_again_while_a_preview_plays() {
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "A", "width": 8, "height": 8, "duration": 1})).unwrap()["comp"].as_u64().unwrap());
    let clip = Footage { kind: FootageKind::Still, width: 8, height: 8, has_video: true, ..Default::default() };
    let item = Arc::make_mut(&mut s.project).add_item("clip.png", Default::default(), None, ItemKind::Footage(clip));
    s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    let footage = Arc::new(StandIn::default());
    footage.pending.store(true, Ordering::SeqCst);
    let src = RenderSource {
        project: s.project.clone(),
        footage: footage.clone(),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: None,
    };
    let f = Frames::default();
    let key = FrameKey { revision: s.revision, content: f.content_of(&s.project, s.revision, cid), comp: cid.0, frame: 0, scale: 1000, view: 0, opts: 0 };
    let ask = || {
        f.request_urgent(&src, key, cid, Tick::ZERO, RenderOpts::default());
        settle(&f);
    };
    ask();
    let first = footage.reads.load(Ordering::SeqCst);
    assert!(first > 0);
    f.set_playing(true);
    f.age_provisional_for_test(&key);
    ask();
    assert_eq!(footage.reads.load(Ordering::SeqCst), first, "not drawn again while playing");
    f.set_playing(false);
    ask();
    assert!(footage.reads.load(Ordering::SeqCst) > first, "drawn again once stopped");
}
