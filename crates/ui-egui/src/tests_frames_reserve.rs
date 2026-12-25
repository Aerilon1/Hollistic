//! The playback reserve ([`super`]).

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_engine::render::{FootageSource, Image, RenderOpts};
use effectcraft_engine::time::{FrameRate, Tick};
use rayon::prelude::*;
use serde_json::json;

use super::super::{FrameKey, Frames, RenderSource};

/// A decoder that works in parallel, as the renderer does, and notes which threads did its work
/// and how many frames read at once.
#[derive(Default)]
struct Busy {
    running: AtomicUsize,
    most: AtomicUsize,
    threads: Mutex<HashSet<String>>,
    /// Threads inside a parallel loop's step at once, and the most seen.
    steps: AtomicUsize,
    most_steps: AtomicUsize,
    /// A frame whose read takes eight times as long.
    long: Option<i64>,
    /// While true, a frame ends only once released ([`Busy::hold_frames`]): the
    /// test then knows a frame is still running at the moment it switches sides.
    hold: Mutex<bool>,
    go: std::sync::Condvar,
}

impl Busy {
    /// Frames finishing from now on wait until [`Busy::release`] (or 30 s).
    fn hold_frames(&self) {
        *self.hold.lock().unwrap() = true;
    }

    fn release(&self) {
        *self.hold.lock().unwrap() = false;
        self.go.notify_all();
    }

    /// Waits until a thread whose name starts with `prefix` has worked on a frame.
    fn wait_for_thread(&self, prefix: &str) {
        for _ in 0..6000 {
            if self.threads.lock().unwrap().iter().any(|t| t.starts_with(prefix)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("no {prefix}* thread rendered: {:?}", self.threads.lock().unwrap());
    }
}

impl FootageSource for Busy {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let n = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(n, Ordering::SeqCst);
        let steps = if self.long == Some(FrameRate::FPS_30.frame_at(t)) { 256 } else { 32 };
        (0..steps).into_par_iter().for_each(|_| {
            let s = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_steps.fetch_max(s, Ordering::SeqCst);
            if let Ok(mut t) = self.threads.lock() {
                t.insert(std::thread::current().name().unwrap_or("?").to_string());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.steps.fetch_sub(1, Ordering::SeqCst);
        });
        drop(self.go.wait_timeout_while(self.hold.lock().unwrap(), std::time::Duration::from_secs(30), |held| *held).unwrap());
        self.running.fetch_sub(1, Ordering::SeqCst);
        Some(Arc::new(Image::new(4, 4)))
    }
}

/// A 4-thread frame pool and a comp of one movie read by [`Busy`].
fn setup() -> (Frames, Arc<Busy>, RenderSource, ItemId, u64, u64) {
    setup_with(Busy::default())
}

fn setup_with(busy: Busy) -> (Frames, Arc<Busy>, RenderSource, ItemId, u64, u64) {
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "A", "width": 8, "height": 8, "duration": 10})).unwrap()["comp"].as_u64().unwrap());
    let clip = Footage {
        kind: FootageKind::Video,
        width: 4,
        height: 4,
        has_video: true,
        frame_rate: FrameRate::FPS_30,
        duration: Tick::from_seconds_f64(10.0),
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("clip.mov", Default::default(), None, ItemKind::Footage(clip));
    s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    let busy = Arc::new(busy);
    let src =
        RenderSource { project: s.project.clone(), footage: busy.clone(), expr: None, layer_cache: Arc::default(), gpu: None, gpu_display: false, disk: None };
    let mut f = Frames::default();
    f.set_threads(4);
    let content = f.content_of(&s.project, s.revision, cid);
    (f, busy, src, cid, s.revision, content)
}

fn request(f: &Frames, src: &RenderSource, cid: ItemId, revision: u64, content: u64, frames: std::ops::Range<i64>) {
    for frame in frames {
        let key = FrameKey { revision, content, comp: cid.0, frame, scale: 1000, view: 0, opts: 0 };
        f.request(src, key, cid, FrameRate::FPS_30.tick_of(frame), RenderOpts::default());
    }
}

fn wait(f: &Frames) {
    for _ in 0..6000 {
        if f.inflight() == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("frames still rendering: {}", f.inflight());
}

/// While a preview plays, a 4-thread frame pool renders 20 queued frames on 3 threads, their
/// parallel loops included: one core stays free for the UI and the audio feeder.
#[test]
fn playing_frames_leave_one_thread_free() {
    let (f, busy, src, cid, revision, content) = setup();
    f.set_playing(true);
    assert_eq!(f.parallelism_now(), 3);
    request(&f, &src, cid, revision, content, 0..20);
    wait(&f);
    let threads = busy.threads.lock().unwrap().clone();
    assert!(busy.most.load(Ordering::SeqCst) <= 3, "at most 3 frames at once, saw {}", busy.most.load(Ordering::SeqCst));
    assert!(threads.len() <= 3 && threads.iter().all(|t| t.starts_with("ec-play-")), "only the play pool's 3 threads worked: {threads:?}");
    assert_eq!(f.queue.lock().unwrap().parked, 0);
}

/// While stopped (idle caching, Cache Before Playback) every thread renders, as before.
#[test]
fn stopped_frames_use_every_thread() {
    let (f, busy, src, cid, revision, content) = setup();
    assert_eq!(f.parallelism_now(), 4);
    request(&f, &src, cid, revision, content, 0..20);
    wait(&f);
    let threads = busy.threads.lock().unwrap().clone();
    assert!(threads.iter().all(|t| t.starts_with("ec-frame-")), "{threads:?}");
    assert_eq!(threads.len(), 4, "every frame thread worked: {threads:?}");
}

/// Play pressed and stopped while frames render: the queued turns move to the other pool, every
/// frame renders, and the two pools together never render more frames than the frame pool has
/// threads.
#[test]
fn switching_sides_hands_the_turns_over() {
    let (f, busy, src, cid, revision, content) = setup();
    // 3090: the first side's frames end only on release, so some are still running at the
    // switch whatever the machine's speed; the play pool has rendered before the switch back.
    busy.hold_frames();
    request(&f, &src, cid, revision, content, 0..12);
    busy.wait_for_thread("ec-frame-");
    f.set_playing(true);
    request(&f, &src, cid, revision, content, 12..24);
    busy.release();
    busy.wait_for_thread("ec-play-");
    f.set_playing(false);
    request(&f, &src, cid, revision, content, 24..36);
    wait(&f);
    let threads = busy.threads.lock().unwrap().clone();
    assert!(threads.iter().any(|t| t.starts_with("ec-play-")) && threads.iter().any(|t| t.starts_with("ec-frame-")), "{threads:?}");
    assert!(busy.most.load(Ordering::SeqCst) <= 4, "at most 4 frames at once, saw {}", busy.most.load(Ordering::SeqCst));
    let c = f.cache.lock().unwrap();
    assert_eq!(
        (0..36).filter(|i| c.map.contains_key(&FrameKey { revision, content, comp: cid.0, frame: *i, scale: 1000, view: 0, opts: 0 })).count(),
        36,
        "every frame rendered"
    );
}

/// One thread: no core to spare, so no play pool.
#[test]
fn one_thread_keeps_no_reserve() {
    assert!(super::play_pool(1).is_none());
    assert_eq!(super::play_pool(4).map(|p| p.current_num_threads()), Some(3));
}

/// Play pressed while the frame pool renders (Cache Before Playback's idle frames):
/// the play pool starts its frames once the frame pool's are done. Before, the play pool's 3
/// threads started while the frame pool's last frame kept its 4 threads busy (its parallel
/// loop): 7 threads on 4 cores, and the UI thread and the audio device lost theirs.
#[test]
fn play_starts_after_the_frame_pools_frames_without_oversubscribing() {
    let (f, busy, src, cid, revision, content) = setup_with(Busy { long: Some(3), ..Default::default() });
    request(&f, &src, cid, revision, content, 0..4);
    std::thread::sleep(std::time::Duration::from_millis(30));
    f.set_playing(true);
    request(&f, &src, cid, revision, content, 4..16);
    wait(&f);
    assert!(busy.most_steps.load(Ordering::SeqCst) <= 4, "at most 4 threads at work, saw {}", busy.most_steps.load(Ordering::SeqCst));
    let c = f.cache.lock().unwrap();
    assert_eq!(
        (0..16).filter(|i| c.map.contains_key(&FrameKey { revision, content, comp: cid.0, frame: *i, scale: 1000, view: 0, opts: 0 })).count(),
        16,
        "every frame rendered"
    );
    drop(c);
    assert_eq!(f.queue.lock().unwrap().parked, 0, "no turn left parked");
    assert!(busy.threads.lock().unwrap().iter().any(|t| t.starts_with("ec-play-")), "the play pool rendered the played frames");
}

/// A frame pool that already holds a whole core back gets a play pool of its size;
/// otherwise one thread fewer (today's).
#[test]
fn a_reserved_frame_pool_gets_an_equal_play_pool() {
    assert_eq!(super::play_threads(16, false), 15, "16 threads: today's");
    assert_eq!(super::play_threads(10, true), 10, "12 threads, one core held back: the same size");
    assert_eq!(super::play_pool_reserved(10, true).map(|p| p.current_num_threads()), Some(10));
    assert_eq!(super::play_pool_reserved(4, false).map(|p| p.current_num_threads()), Some(3));
    assert!(super::play_pool_reserved(1, true).is_none());
}

/// On a machine of 12 threads or fewer the launch doesn't wait for the
/// physical-core read: when it lands, the next settings pass applies the hardware allowance again
/// (the core reserve), once.
#[test]
fn the_core_reserve_applies_when_the_physical_core_read_lands() {
    let ctx = egui::Context::default();
    let mut app = crate::EffectcraftApp::new(Session::default());
    app.apply_prefs(&ctx);
    let threads = app.frames.parallelism();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while effectcraft_ml_protocol::emulate::physical_cores_if_read().is_none() {
        assert!(std::time::Instant::now() < deadline, "the physical-core read never landed");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // As on a 12-thread machine whose read landed after the first settings pass.
    app.frames.reserve_pending = true;
    app.frames.set_threads(threads.saturating_sub(1).max(1));
    app.apply_prefs(&ctx);
    assert!(!app.frames.reserve_pending, "the landing is taken");
    assert_eq!(app.frames.parallelism(), threads, "the hardware allowance applied again");
    assert!(!app.frames.take_reserve_landed(), "only once");
}
