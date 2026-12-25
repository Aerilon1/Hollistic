//! Preview concurrency admission, paused scrub cancellation, heavy time-fx memory
//! budgeting, and clean worker drain on device loss.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_engine::project::ItemId;
use effectcraft_engine::render::RenderOpts;
use effectcraft_engine::render::ai::Ticket;
use effectcraft_engine::time::Tick;

use super::{FrameKey, Frames, Job, Playhead, Queue, RemoteDone, RemoteFrames, RemoteJob, RenderSource, Running};

struct Idle;
impl RemoteFrames for Idle {
    fn slots(&self) -> usize {
        0
    }
    fn start(&self, _: RemoteJob, _: RemoteDone) {}
}

fn idle_frames() -> (Frames, RenderSource) {
    let mut f = Frames::default();
    f.set_remote(Some(Arc::new(Idle)));
    let src = RenderSource {
        project: Arc::default(),
        footage: Arc::new(effectcraft_engine::render::NoFootage),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: None,
    };
    (f, src)
}

fn key(content: u64, frame: i64, opts: u64) -> FrameKey {
    FrameKey { revision: content, content, comp: 1, frame, scale: 1000, view: 0, opts }
}

#[test]
fn cancelled_background_ai_jobs_count_in_ai_running_until_release() {
    use effectcraft_engine::render::ai::rank_ahead;
    let (_f, _src) = idle_frames();
    let mut q = Queue::default();
    let t1 = Ticket::new(rank_ahead(1));
    let t2 = Ticket::new(rank_ahead(2));
    t1.cancel();
    t2.cancel();
    q.running.insert(key(1, 10, 0), Running { ticket: t1, urgent: false, ai: true, cancel: Arc::default() });
    q.running.insert(key(1, 11, 0), Running { ticket: t2, urgent: false, ai: true, cancel: Arc::default() });
    assert_eq!(q.ai_running(), 2, "cancelled running AI jobs keep occupying slots until release");
    assert!(!q.ai_room(), "a third background AI job cannot start while 2 cancelled jobs are still running");
    q.running.remove(&key(1, 10, 0));
    assert_eq!(q.ai_running(), 1);
    assert!(q.ai_room());
}

#[test]
fn paused_scrub_cancels_superseded_running_urgent_frame() {
    let (f, src) = idle_frames();
    let ph = Playhead { comp: 1, frame: 10, range: (0, 100), window: 20 };
    {
        let mut q = f.queue.lock().unwrap();
        q.playing = false;
        q.playhead = Some(ph);
        q.running.insert(key(1, 12, 0), Running { ticket: Ticket::new(0), urgent: true, ai: true, cancel: Arc::default() });
    }
    // Even though frame 12 is inside `ph.window`, scrubbing while paused cancels it immediately.
    f.request_with(&src, key(1, 14, 0), ItemId(1), Tick::ZERO, RenderOpts::default(), true);
    let q = f.queue.lock().unwrap();
    let prev = &q.running[&key(1, 12, 0)];
    assert!(prev.cancel.load(Ordering::SeqCst));
    assert!(prev.ticket.cancelled());
}

#[test]
fn flow_retime_comp_uses_ai_and_charges_overhead_without_interpolator() {
    use effectcraft_engine::project::{GroupKind, PropGroup};
    use effectcraft_engine::render::frame_budget::effect_overhead_bytes;
    let mut s = effectcraft_engine::Session::default();
    s.execute("comp.new", serde_json::json!({"width": 3840, "height": 2160, "duration": 1, "name": "Main"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", serde_json::json!({"comp": cid.0, "color": "#ff0000"})).unwrap();
    let id = effectcraft_engine::effects::flow_retime::ID;
    let mut g = PropGroup::new(9_500_001, id, "Flow Retime");
    g.kind = GroupKind::Effect { effect: id.into() };
    let mut p = (*s.project).clone();
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(g.into());
    let (_, base_src) = idle_frames();
    let src = RenderSource {
        project: Arc::new(p),
        footage: base_src.footage.clone(),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: None,
    };
    let f = Frames::default();
    let fk = FrameKey { revision: 1, content: 1, comp: cid.0, frame: 0, scale: 250, view: 0, opts: 0 };
    assert!(f.uses_ai(&src.project, &fk), "Flow Retime throttles concurrency even without an ML interpolator");
    let overhead = effect_overhead_bytes(&src.project, cid, 0.25);
    assert!(overhead >= 960 * 540 * 200, "charges working flow footprint at Quarter ({overhead} B)");
}

#[test]
fn cancel_all_and_drain_running_stop_workers() {
    let (f, src) = idle_frames();
    let t_queued = Ticket::new(1);
    let c_queued = Arc::new(AtomicBool::new(false));
    let t_run = Ticket::new(0);
    let c_run = Arc::new(AtomicBool::new(false));
    {
        let mut q = f.queue.lock().unwrap();
        let mut inf = f.inflight.lock().unwrap();
        q.jobs.push(Job {
            key: key(1, 2, 0),
            src,
            comp: ItemId(1),
            t: Tick::ZERO,
            opts: RenderOpts::default(),
            urgent: false,
            seq: 1,
            ticket: t_queued.clone(),
            ai: true,
            cancel: c_queued.clone(),
        });
        inf.insert(key(1, 2, 0));
        q.running.insert(key(1, 1, 0), Running { ticket: t_run.clone(), urgent: true, ai: true, cancel: c_run.clone() });
    }
    f.cancel_all();
    assert!(t_queued.cancelled() && c_queued.load(Ordering::SeqCst));
    assert!(t_run.cancelled() && c_run.load(Ordering::SeqCst));
    assert_eq!(f.queue.lock().unwrap().jobs.len(), 0);
    // Worker releases in background -> drain_running observes 0.
    let worker = f.worker();
    let h = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        worker.release(key(1, 1, 0));
    });
    assert_eq!(f.drain_running(std::time::Duration::from_secs(2)), 0);
    h.join().unwrap();
}
