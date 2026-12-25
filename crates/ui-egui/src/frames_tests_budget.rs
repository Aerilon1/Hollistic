//! The preview queue renders no more frames at once than the in-flight frame
//! budget holds (`frames_budget`), keeps its floor of one, never strands or spins its parked
//! turns, and starts the viewer's frame first when room frees.
//!
//! The jobs are a small comp's frames against a ledger sized in those frames (the budget counts
//! bytes, so 2.5 frames of 64 × 64 behave as 2.5 frames of 8K without 8K's memory), rendered on
//! an eight-thread pool by footage that holds each frame until the test lets it go.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_engine::render::frame_budget::{FrameBudget, frame_bytes};
use effectcraft_engine::render::{FootageSource, Image, RenderOpts};
use effectcraft_engine::time::{FrameRate, Tick};

use super::{FrameKey, Frames, RenderSource};

const W: u32 = 64;
const FR: FrameRate = FrameRate::FPS_24;

#[derive(Default)]
struct HeldState {
    now: usize,
    peak: usize,
    /// Frames let go; `all` lets every frame go.
    open: HashSet<i64>,
    all: bool,
    /// Frames in the order their renders read their footage (first read only).
    order: Vec<i64>,
}

/// Footage that holds each frame's render until the test lets that frame go.
#[derive(Default)]
struct Held {
    st: Mutex<HeldState>,
    cv: Condvar,
}

impl Held {
    fn open(&self, frame: i64) {
        self.st.lock().unwrap().open.insert(frame);
        self.cv.notify_all();
    }

    fn open_all(&self) {
        self.st.lock().unwrap().all = true;
        self.cv.notify_all();
    }

    fn order(&self) -> Vec<i64> {
        self.st.lock().unwrap().order.clone()
    }

    fn peak(&self) -> usize {
        self.st.lock().unwrap().peak
    }

    fn holding(&self) -> usize {
        self.st.lock().unwrap().now
    }
}

impl FootageSource for Held {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = FR.frame_at(t);
        let mut st = self.st.lock().unwrap();
        if !st.order.contains(&k) {
            st.order.push(k);
        }
        st.now += 1;
        st.peak = st.peak.max(st.now);
        let t0 = Instant::now();
        while !(st.all || st.open.contains(&k)) && t0.elapsed() < Duration::from_secs(60) {
            st = self.cv.wait_timeout(st, Duration::from_millis(50)).unwrap().0;
        }
        st.now -= 1;
        Some(Arc::new(Image::filled(f.width, f.height, [0.5, 0.5, 0.5, 1.0])))
    }
}

/// A 64 × 64 comp with one footage layer, its frames read through `Held`; eight frame threads.
fn setup(frames_budget: f64) -> (Frames, RenderSource, ItemId, Arc<Held>, &'static FrameBudget) {
    let mut s = effectcraft_engine::Session::default();
    let c = s.execute("comp.new", serde_json::json!({"name": "C", "width": W, "height": W, "duration": 4, "fps": 24})).unwrap();
    let comp = ItemId(c["comp"].as_u64().unwrap());
    let clip =
        Footage { kind: FootageKind::Video, width: 8, height: 8, has_video: true, frame_rate: FR, duration: Tick::from_seconds_f64(4.0), ..Default::default() };
    let item = Arc::make_mut(&mut s.project).add_item("clip.mov", Default::default(), None, ItemKind::Footage(clip));
    s.execute("layer.addItem", serde_json::json!({"item": item.0})).unwrap();
    let held = Arc::new(Held::default());
    let src =
        RenderSource { project: s.project.clone(), footage: held.clone(), expr: None, layer_cache: Arc::default(), gpu: None, gpu_display: false, disk: None };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let f = Frames { pool: Some(Arc::new(pool)), ..Default::default() };
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new((frame_bytes(W, W, 1.0) as f64 * frames_budget) as u64)));
    f.set_frame_budget(ledger);
    (f, src, comp, held, ledger)
}

fn key(frame: i64, scale: u32) -> FrameKey {
    FrameKey { revision: 1, content: 1, comp: 1, frame, scale, view: 0, opts: 0 }
}

fn opts(scale: f64) -> RenderOpts {
    RenderOpts { scale, ..RenderOpts::default() }
}

fn request(f: &Frames, src: &RenderSource, comp: ItemId, frame: i64) {
    f.request(src, key(frame, 1000), comp, FR.tick_of(frame), opts(1.0));
}

/// Wait (at most 30 s) until `done`.
fn until(what: &str, done: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !done() {
        assert!(t0.elapsed() < Duration::from_secs(30), "timed out waiting: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn in_flight_frames_stay_within_the_memory_budget() {
    let (f, src, comp, held, ledger) = setup(2.5);
    for k in 0..12 {
        request(&f, &src, comp, k);
    }
    until("two frames render", || held.holding() == 2);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(f.rendering(), 2, "2.5 frames of budget: two at once, on eight threads");
    assert!(ledger.admitted() <= ledger.limit());
    // Let them go one at a time; never more than two at once.
    for k in 0..12 {
        until("the next frame renders", || held.order().contains(&k));
        assert!(f.rendering() <= 2 && ledger.admitted() <= ledger.limit(), "{} rendering", f.rendering());
        held.open(k);
    }
    until("every frame rendered", || f.inflight() == 0);
    assert_eq!(held.order().len(), 12, "every job rendered");
    assert!(held.peak() <= 2, "peak {}", held.peak());
    assert_eq!(ledger.admitted(), 0, "every frame's bytes went back");
    assert!(ledger.peak() <= ledger.limit());
    let q = f.queue.lock().unwrap();
    assert!(q.jobs.is_empty());
    assert_eq!(q.parked, 0, "no turn left parked");
}

#[test]
fn a_budget_below_one_frame_still_renders_one_at_a_time() {
    let (f, src, comp, held, ledger) = setup(0.5);
    for k in 0..6 {
        request(&f, &src, comp, k);
    }
    until("one frame renders", || held.holding() == 1);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(f.rendering(), 1, "the floor: one frame, past the budget");
    held.open_all();
    until("every frame rendered", || f.inflight() == 0);
    assert_eq!(held.order().len(), 6);
    assert_eq!(held.peak(), 1, "one at a time");
    assert_eq!(ledger.admitted(), 0);
}

#[test]
fn parked_turns_neither_spin_nor_strand_under_the_budget() {
    let (f, src, comp, held, ledger) = setup(2.5);
    for k in 0..12 {
        request(&f, &src, comp, k);
    }
    until("two frames render", || held.holding() == 2);
    let asked = || f.queue.lock().unwrap().budget.asked.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(300));
    let before = asked();
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(asked(), before, "while nothing finishes, no turn is handed out again (no spin)");
    assert!(f.queue.lock().unwrap().parked > 0, "the other turns parked");
    held.open_all();
    until("every frame rendered", || f.inflight() == 0);
    assert_eq!(held.order().len(), 12, "nothing stranded");
    assert!(asked() <= before + 4 * 12, "the turns handed on are bounded by the jobs: {} after {before}", asked());
    let q = f.queue.lock().unwrap();
    assert!(q.jobs.is_empty() && q.running.is_empty());
    assert_eq!(q.parked, 0);
    assert_eq!(ledger.admitted(), 0);
}

#[test]
fn the_viewer_frame_goes_first_when_room_frees() {
    let (f, src, comp, held, ledger) = setup(2.5);
    for k in 0..4 {
        request(&f, &src, comp, k);
    }
    until("two frames render", || held.holding() == 2);
    let first: Vec<i64> = held.order();
    // The viewer's frame doesn't fit; a small background frame (a Quarter proxy) would, but
    // waits behind it rather than start beside the frames holding the budget.
    f.request_urgent(&src, key(40, 1000), comp, FR.tick_of(40), opts(1.0));
    f.request(&src, key(50, 250), comp, FR.tick_of(50), opts(0.25));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(f.rendering(), 2, "nothing starts beside the two");
    assert_eq!(held.order(), first);
    // One finishes: the viewer's frame goes next.
    held.open(first[0]);
    until("the next frame starts", || held.order().len() > 2);
    assert_eq!(held.order()[2], 40, "the viewer's frame first: {:?}", held.order());
    held.open_all();
    until("every frame rendered", || f.inflight() == 0);
    assert_eq!(held.order().len(), 6);
    assert!(ledger.peak() <= ledger.limit(), "within the budget throughout");
}

/// A 1080p comp nesting an 8K comp at 2.5 8K frames of budget: a frame commits 8K
/// memory, so at most two start at once; it was charged for 1080p, so all sixteen did. A comp
/// without a bigger precomp stays charged for its own size. Only bytes here: nothing renders.
#[test]
fn a_precomp_larger_than_its_comp_is_charged_at_its_own_size() {
    use super::frames_budget::Admission;
    use super::{Job, Queue};
    use effectcraft_engine::project::{Comp, LayerSource, Project, build};
    use effectcraft_engine::render::ai::Ticket;
    use effectcraft_engine::render::frame_budget::eight_k_frame;

    let (_f, src, _comp, _held, _) = setup(1.0);
    let len = Tick::from_seconds_f64(1.0);
    let mut p = Project::default();
    let item = p.add_item("8K", effectcraft_engine::color::Label::Sandstone, None, ItemKind::Comp(Comp::new(7680, 4320, FR, len).into()));
    let mut top = Comp::new(1920, 1080, FR, len);
    let l = build::layer(&mut p, &top, "8K", LayerSource::Comp { item }, (7680, 4320), None);
    top.layers.push(l);
    let plain = p.add_item("1080p", effectcraft_engine::color::Label::Sandstone, None, ItemKind::Comp(Comp::new(1920, 1080, FR, len).into()));
    let comp = p.add_item("Top", effectcraft_engine::color::Label::Sandstone, None, ItemKind::Comp(top.into()));
    let src = RenderSource { project: Arc::new(p), ..src };
    let jobs = |comp: ItemId| -> Vec<Job> {
        (0..16)
            .map(|k| Job {
                key: key(k, 1000),
                src: src.clone(),
                comp,
                t: FR.tick_of(k),
                opts: opts(1.0),
                urgent: false,
                seq: k as u64,
                ticket: Ticket::new(k as u64),
                ai: false,
                cancel: Default::default(),
            })
            .collect()
    };
    let mut a = Admission::default();
    a.ledger = Box::leak(Box::new(FrameBudget::new(eight_k_frame() * 5 / 2)));

    let nesting = jobs(comp);
    assert_eq!(a.job_bytes(&nesting[0]), eight_k_frame());
    let pick = |take: &dyn Fn(&Job) -> bool| Queue::pick_where(&nesting, true, take);
    assert_eq!(a.startable(&nesting, 0, 16, pick), 2, "2.5 8K frames of budget: two at once");
    assert!(a.admit(&nesting[0], 0).is_some() && a.admit(&nesting[1], 1).is_some());
    assert_eq!(a.choose(&nesting, 2, 2, pick), None, "the third waits");
    assert!(a.admit(&nesting[2], 2).is_none());
    a.release(&nesting[0].key);
    a.release(&nesting[1].key);

    let ordinary = jobs(plain);
    assert_eq!(a.job_bytes(&ordinary[0]), frame_bytes(1920, 1080, 1.0), "no precomp: as before");
    let pick = |take: &dyn Fn(&Job) -> bool| Queue::pick_where(&ordinary, true, take);
    assert_eq!(a.startable(&ordinary, 0, 16, pick), 16, "an ordinary comp starts every frame");
}

/// Where the budget doesn't bite, `startable` answers without simulating
/// the starts: the simulation's `max × jobs` picks (each scanning the jobs it took) ran under the
/// queue's lock at every `resume_parked`, with hundreds of jobs queued (Cache Frames When Idle)
/// and as many turns parked. The answer is what the simulation gives: every one of them.
#[test]
fn startable_answers_at_once_when_every_queued_frame_fits() {
    use super::frames_budget::Admission;
    use super::{Job, Queue};
    use effectcraft_engine::render::ai::Ticket;
    let (_f, src, comp, _held, _) = setup(1.0);
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame_bytes(W, W, 1.0) * 1000)));
    let jobs: Vec<Job> = (0..300)
        .map(|k| Job {
            key: key(k, 1000),
            src: src.clone(),
            comp,
            t: FR.tick_of(k),
            opts: opts(1.0),
            urgent: false,
            seq: k as u64,
            ticket: Ticket::new(k as u64),
            ai: false,
            cancel: Default::default(),
        })
        .collect();
    let picks = std::sync::atomic::AtomicUsize::new(0);
    let pick = |take: &dyn Fn(&Job) -> bool| {
        picks.fetch_add(1, Ordering::Relaxed);
        Queue::pick_where(&jobs, true, take)
    };
    let mut a = Admission::default();
    a.ledger = roomy;
    assert_eq!(a.startable(&jobs, 0, 300, pick), 300);
    assert_eq!(picks.load(Ordering::Relaxed), 0, "no simulation where everything fits");
    // A budget that bites still simulates, and gives the same count as the starts would.
    let tight: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame_bytes(W, W, 1.0) * 5 / 2)));
    let mut b = Admission::default();
    b.ledger = tight;
    assert_eq!(b.startable(&jobs, 0, 300, pick), 2, "the floor, then one more in 2.5 frames");
    assert_eq!(b.startable(&jobs, 1, 300, pick), 2, "two more beside one that holds no permit here");
    assert!(picks.load(Ordering::Relaxed) > 0);
}

#[test]
fn frontier_job_holds_memory_instead_of_starting_distant_jobs() {
    use super::frames_budget::Admission;
    use super::{Job, Queue};
    use effectcraft_engine::color::Label;
    use effectcraft_engine::project::{Comp, GroupKind, LayerSource, Project, PropGroup, build};
    use effectcraft_engine::render::ai::{Ticket, rank_ahead};

    let (_f, src, _comp, _held, _) = setup(1.0);
    let len = Tick::from_seconds_f64(2.0);
    let mut p = Project::default();
    let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(Comp::new(W, W, FR, len).into()));
    let mut c = Comp::new(W, W, FR, len);
    let mut heavy = build::layer(&mut p, &c, "Flow", LayerSource::Comp { item: iid }, (W, W), None);
    heavy.in_point = FR.tick_of(0);
    heavy.out_point = FR.tick_of(2);
    let id = effectcraft_engine::effects::flow_retime::ID;
    let mut g = PropGroup::new(9_500_002, id, "Flow Retime");
    g.kind = GroupKind::Effect { effect: id.into() };
    g.enabled = true;
    heavy.props.sub_mut("effects").unwrap().children.push(effectcraft_engine::project::Node::Group(g));
    c.layers.push(heavy);
    let comp = p.add_item("C", Label::Sandstone, None, ItemKind::Comp(c.into()));
    let src = RenderSource { project: Arc::new(p), ..src };
    let frontier_job = Job {
        key: key(1, 1000),
        src: src.clone(),
        comp,
        t: FR.tick_of(1),
        opts: opts(1.0),
        urgent: false,
        seq: 1,
        ticket: Ticket::new(rank_ahead(1)),
        ai: true,
        cancel: Default::default(),
    };
    let distant_job = Job {
        key: key(10, 1000),
        src,
        comp,
        t: FR.tick_of(10),
        opts: opts(1.0),
        urgent: false,
        seq: 2,
        ticket: Ticket::new(rank_ahead(10)),
        ai: false,
        cancel: Default::default(),
    };
    let mut a = Admission::default();
    let f_bytes = a.job_bytes(&frontier_job);
    let d_bytes = a.job_bytes(&distant_job);
    assert!(f_bytes > d_bytes, "active flow layer makes frontier job larger than inactive distant job");
    // Budget fits distant_job beside running=1, but NOT frontier_job; choose must hold room for frontier_job.
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(d_bytes + 1024)));
    a.ledger = ledger;
    let _held_permit = ledger.try_admit(1024, 0).unwrap();
    let jobs = [frontier_job, distant_job];
    let pick = |take: &dyn Fn(&Job) -> bool| Queue::pick_where(&jobs, true, take);
    assert_eq!(a.choose(&jobs, 0, 1, pick), None, "frontier job waits rather than letting distant job cut in line");
    assert_eq!(a.choose(&jobs, 0, 0, pick), Some(0), "when idle (running=0), floor admits the frontier job");
}
