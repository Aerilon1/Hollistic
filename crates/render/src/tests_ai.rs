//! Frame Blending ▸ AI through the installed [`crate::ai::FrameInterpolator`].

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_project::build;
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::ai::{FrameInterpolator, set_interpolator};
use crate::{FootageSource, Image, LayerCache, RenderOpts, Renderer};

/// The interpolator is process-wide: these tests take turns.
pub(crate) static TURN: Mutex<()> = Mutex::new(()); // Shared with tests_depth.

/// Answers with a flat frame whose red channel is the requested fraction, or fails.
struct Mock {
    calls: AtomicUsize,
    /// The frame ids of the last request.
    frames: Mutex<Vec<[u64; 2]>>,
    print: AtomicU64,
    /// The identity (0: the fingerprint, the trait's default).
    ident: AtomicU64,
    /// The timesteps of each batched request (`interpolate_many`).
    many: Mutex<Vec<Vec<f32>>>,
    fail: bool,
    draft: bool,
}

impl Mock {
    fn new(fail: bool, draft: bool) -> Arc<Mock> {
        Arc::new(Mock {
            calls: AtomicUsize::new(0),
            frames: Mutex::new(vec![]),
            print: AtomicU64::new(1),
            ident: AtomicU64::new(0),
            many: Mutex::new(vec![]),
            fail,
            draft,
        })
    }
}

impl FrameInterpolator for Mock {
    fn fingerprint(&self) -> u64 {
        self.print.load(Ordering::SeqCst)
    }
    fn identity(&self) -> u64 {
        match self.ident.load(Ordering::SeqCst) {
            0 => self.fingerprint(),
            i => i,
        }
    }
    fn interpolate(&self, pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
        assert_ne!(pair, 0, "footage pairs are identified");
        self.calls.fetch_add(1, Ordering::SeqCst);
        (!self.fail).then(|| Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
    fn interpolate_frames(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, t: f32) -> Option<Image> {
        self.frames.lock().unwrap_or_else(|p| p.into_inner()).push(frames);
        self.interpolate(pair, a, b, t)
    }
    fn interpolate_many(&self, pair: u64, frames: [u64; 2], a: &Image, _b: &Image, ts: &[f32]) -> Vec<Option<Image>> {
        assert_ne!(pair, 0);
        assert!(frames.iter().all(|f| *f != 0));
        self.many.lock().unwrap_or_else(|p| p.into_inner()).push(ts.to_vec());
        ts.iter().map(|t| (!self.fail).then(|| Image::filled(a.width, a.height, [*t, 0.0, 0.0, 1.0]))).collect()
    }
    fn on_draft(&self) -> bool {
        self.draft
    }
}

/// Frame `i` is a flat grey of `i / 10` (24 fps).
struct Greys;

impl FootageSource for Greys {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let g = f.frame_rate.frame_at(t) as f32 / 10.0;
        Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
    }
}

fn setup() -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "clip.mov".into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    l.switches.frame_blend = FrameBlend::Ai;
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

/// What source frame 0.8 shows with AI frame blending: the in-between at 51/64.
const AI_08: f32 = 51.0 / 64.0;

/// Red at the centre of comp frame `k` (comp frame 1 → source frame 0.8).
fn red(p: &Project, cid: ItemId, k: i64, opts: RenderOpts, cache: Option<&LayerCache>) -> f32 {
    let mut r = Renderer::new(p, &Greys, opts);
    r.cache = cache;
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(k)).get(8, 4)[0]
}

#[test]
fn ai_frame_blending_uses_the_interpolator_and_falls_back() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid) = setup();
    let opts = RenderOpts::default();

    // No interpolator: Pixel Motion (flat greys blend to 0.2·0 + 0.8·0.1).
    set_interpolator(None);
    assert!((red(&p, cid, 1, opts, None) - 0.08).abs() < 1e-4);

    // The model's frame, cached per pair and fraction.
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let cache = LayerCache::default();
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    // Frames on exact source frames never ask the model (comp frame 4 = source frame 3.2,
    // comp frame 0 = source frame 0).
    let _ = red(&p, cid, 0, opts, Some(&cache));
    assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    // A new fingerprint (other model, host restarted) never reuses the old frames.
    m.print.store(2, Ordering::SeqCst);
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert_eq!(m.calls.load(Ordering::SeqCst), 2);

    // A failing model: custom — the nearer source frame (frame 1 for 0.8), no Pixel Motion, not
    // cached (the next render asks again).
    let f = Mock::new(true, true);
    set_interpolator(Some(f.clone()));
    let cache = LayerCache::default();
    assert!((red(&p, cid, 1, opts, Some(&cache)) - 0.1).abs() < 1e-4);
    let _ = red(&p, cid, 1, opts, Some(&cache));
    assert_eq!(f.calls.load(Ordering::SeqCst), 2);

    // Scrubbing without "AI while scrubbing": draft renders Frame Mix, full renders the model.
    let d = Mock::new(false, false);
    set_interpolator(Some(d.clone()));
    let cache = LayerCache::default();
    let draft = RenderOpts { draft: true, ..opts };
    assert!((red(&p, cid, 1, draft, Some(&cache)) - 0.08).abs() < 1e-4);
    assert_eq!(d.calls.load(Ordering::SeqCst), 0);
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert_eq!(d.calls.load(Ordering::SeqCst), 1);

    set_interpolator(None);
}

#[test]
fn ai_fingerprint_is_part_of_the_comp_content_key() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid) = setup();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let k1 = crate::disk_cache::comp_content_key(&p, cid);
    m.print.store(9, Ordering::SeqCst);
    let k2 = crate::disk_cache::comp_content_key(&p, cid);
    assert_ne!(k1, k2);
    // Comps without AI frame blending keep their key.
    let mut q = p.clone();
    q.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::PixelMotion;
    let k3 = crate::disk_cache::comp_content_key(&q, cid);
    m.print.store(10, Ordering::SeqCst);
    assert_eq!(k3, crate::disk_cache::comp_content_key(&q, cid));
    set_interpolator(None);
}

/// Footage with duplicate frames removed plays its kept frames back to back; blending happens
/// between kept frames.
#[test]
fn removed_duplicates_play_kept_frames_back_to_back() {
    use effectcraft_project::DedupMap;
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_24, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "held.mov".into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(0.5),
        has_video: true,
        alpha: AlphaMode::Ignore,
        dedup: Some(DedupMap { kept: vec![0, 2, 5, 9], total: 12, method: "ssim".into(), sensitivity: 35.0, ..Default::default() }),
        ..Default::default()
    };
    assert_eq!(f.play_duration(), FrameRate::FPS_24.tick_of(4));
    let fid = p.add_item("held", Label::Aqua, None, ItemKind::Footage(f));
    assert_eq!(p.item(fid).and_then(|i| i.duration()), Some(FrameRate::FPS_24.tick_of(4)));
    let l = build::layer(&mut p, &comp, "held", LayerSource::Footage { item: fid }, (16, 8), None);
    p.comp_mut(cid).unwrap().layers.push(l);
    let grey = |p: &Project, k: i64| Renderer::new(p, &Greys, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_24.tick_of(k)).get(8, 4)[0];
    // Virtual frames 0..3 show file frames 0, 2, 5, 9; past the end the last one holds.
    for (k, want) in [(0, 0.0), (1, 0.2), (2, 0.5), (3, 0.9), (5, 0.9)] {
        assert!((grey(&p, k) - want).abs() < 1e-4, "frame {k}: {}", grey(&p, k));
    }
    // Stretched to 200% with Frame Mix: comp frame 3 = virtual 1.5, halfway from file frame 2 to 5.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    l.stretch = 200.0;
    l.out_point = Tick::from_seconds_f64(2.0);
    l.switches.frame_blend = FrameBlend::FrameMix;
    assert!((grey(&p, 3) - 0.35).abs() < 1e-4, "{}", grey(&p, 3));
    // Looping footage wraps over the kept frames.
    let d = DedupMap { kept: vec![0, 2, 5], total: 6, method: "ssim".into(), sensitivity: 35.0, ..Default::default() };
    assert_eq!((d.real_frame(4, 2), d.real_frame(7, 2), d.real_frame(-1, 1)), (2, 5, 0));
}

/// A timed map (animation on twos, Remove Dead Frames ▸ On twos / threes) keeps the
/// file's timing: each kept frame holds until the next one, and frame blending goes between
/// drawings, not between a drawing and its repeat.
#[test]
fn timed_duplicate_maps_keep_the_file_timing() {
    use effectcraft_project::DedupMap;
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_24, Tick::from_seconds_f64(0.5));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "twos.mov".into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(0.5),
        has_video: true,
        alpha: AlphaMode::Ignore,
        dedup: Some(DedupMap { kept: vec![0, 1, 3, 5, 7, 9], total: 12, method: "cadence".into(), sensitivity: 2.0, timed: true, packed_from: None }),
        ..Default::default()
    };
    assert_eq!(f.play_duration(), Tick::from_seconds_f64(0.5), "the clip keeps its length");
    let fid = p.add_item("twos", Label::Aqua, None, ItemKind::Footage(f));
    let l = build::layer(&mut p, &comp, "twos", LayerSource::Footage { item: fid }, (16, 8), None);
    p.comp_mut(cid).unwrap().layers.push(l);
    let grey = |p: &Project, k: i64| Renderer::new(p, &Greys, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_24.tick_of(k)).get(8, 4)[0];
    // Without blending each drawing holds: frames 3 and 4 show 3, 10 and 11 the last one (9).
    for (k, want) in [(0, 0.0), (1, 0.1), (2, 0.1), (3, 0.3), (4, 0.3), (9, 0.9), (11, 0.9)] {
        assert!((grey(&p, k) - want).abs() < 1e-4, "frame {k}: {}", grey(&p, k));
    }
    // Frame Mix: frame 4 is halfway from drawing 3 to drawing 5.
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::FrameMix;
    assert!((grey(&p, 4) - 0.4).abs() < 1e-4, "{}", grey(&p, 4));
    assert!((grey(&p, 5) - 0.5).abs() < 1e-4, "{}", grey(&p, 5));
    // Positions: before the first kept frame it holds; past the last it holds; loops wrap.
    let d = DedupMap { kept: vec![1, 3, 5], total: 6, timed: true, ..Default::default() };
    assert_eq!(d.timed_position(0, 0.5, 1), (0, 0.0));
    assert_eq!(d.timed_position(4, 0.0, 1), (1, 0.5));
    assert_eq!(d.timed_position(5, 0.5, 1), (2, 0.0));
    assert_eq!(d.timed_position(6, 0.0, 2), (2, 0.5), "the last drawing goes towards the next lap's first");
    assert_eq!(d.timed_position(9, 0.0, 2), (4, 0.0));
}

/// Footage asks for AI frames with an id per source frame, so a host can keep
/// frames it already sent: consecutive pairs share one id.
#[test]
fn ai_footage_frames_carry_shared_frame_ids() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid) = setup();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    // Comp frames 1 and 2 (30 fps) are source frames 0.8 and 1.6 (24 fps): pairs (0, 1), (1, 2).
    let _ = red(&p, cid, 1, RenderOpts::default(), None);
    let _ = red(&p, cid, 2, RenderOpts::default(), None);
    let ids = m.frames.lock().unwrap_or_else(|p| p.into_inner()).clone();
    assert_eq!(ids.len(), 2, "{ids:?}");
    assert!(ids.iter().flatten().all(|i| *i != 0));
    assert_eq!(ids[0][1], ids[1][0], "the shared source frame has one id");
    assert_ne!(ids[0][0], ids[0][1]);
    set_interpolator(None);
}

// ---------------------------------------------------------------- footage processing

/// A processor that scales by the chain's factors (nearest neighbour) and marks green 0.5; or
/// fails.
struct Proc {
    calls: AtomicUsize,
    /// The red channel at the centre of each input it got, and its frame id.
    seen: Mutex<Vec<(f32, u64)>>,
    print: AtomicU64,
    /// The identity (0: the fingerprint, the trait's default).
    ident: AtomicU64,
    fail: bool,
    draft: bool,
}

impl Proc {
    fn new(fail: bool, draft: bool) -> Arc<Proc> {
        Arc::new(Proc { calls: AtomicUsize::new(0), seen: Mutex::new(vec![]), print: AtomicU64::new(7), ident: AtomicU64::new(0), fail, draft })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl crate::ai::FrameProcessor for Proc {
    fn fingerprint(&self) -> u64 {
        self.print.load(Ordering::SeqCst)
    }
    fn identity(&self) -> u64 {
        match self.ident.load(Ordering::SeqCst) {
            0 => self.fingerprint(),
            i => i,
        }
    }
    fn process(&self, frame: u64, chain: &[effectcraft_project::FrameProcess], img: &Image) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap_or_else(|p| p.into_inner()).push((img.get(img.width as i64 / 2, img.height as i64 / 2)[0], frame));
        if self.fail {
            return None;
        }
        let k: u32 = chain.iter().map(|s| s.factor()).product();
        let mut out = Image::new(img.width * k, img.height * k);
        for y in 0..out.height {
            for x in 0..out.width {
                let p = img.data[((y / k) * img.width + x / k) as usize];
                out.data[(y * out.width + x) as usize] = [p[0], 0.5 * p[3], p[2], p[3]];
            }
        }
        Some(out)
    }
    fn on_draft(&self) -> bool {
        self.draft
    }
}

fn upscale2() -> Vec<effectcraft_project::FrameProcess> {
    vec![effectcraft_project::FrameProcess::Upscale { model: "compact".into(), factor: 2 }]
}

/// A live footage step. Upscale is retired and must not be what these tests use to prove the
/// processor runs.
fn restore() -> Vec<effectcraft_project::FrameProcess> {
    vec![effectcraft_project::FrameProcess::Restore { method: "denoise".into(), params: Default::default() }]
}

/// The setup's footage with an AI chain.
fn with_chain(p: &mut Project, chain: Vec<effectcraft_project::FrameProcess>) {
    for it in p.items.values_mut() {
        if let ItemKind::Footage(f) = &mut it.kind {
            f.ai = chain.clone();
        }
    }
}

/// The comp pixel at (x, y) of comp frame `k`.
fn px(p: &Project, cid: ItemId, k: i64, (x, y): (i64, i64), opts: RenderOpts, cache: Option<&LayerCache>) -> [f32; 4] {
    let mut r = Renderer::new(p, &Greys, opts);
    r.cache = cache;
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(k)).get(x, y)
}

/// The chain runs on the frame after AI interpolation (the processor sees the interpolated
/// red), its result is cached by frame and chain, and the layer shows it at the same size.
#[test]
fn ai_processing_runs_after_interpolation_and_is_cached() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, restore());
    let opts = RenderOpts::default();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    // Without a processor: the frame as it is.
    crate::ai::set_processor(None);
    assert_eq!(px(&p, cid, 1, (8, 4), opts, None)[1], 0.0);
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let cache = LayerCache::default();
    m.calls.store(0, Ordering::SeqCst);
    let c = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert!((c[0] - AI_08).abs() < 1e-4 && (c[1] - 0.5).abs() < 1e-4, "{c:?}");
    assert!((pr.seen.lock().unwrap()[0].0 - AI_08).abs() < 1e-4, "the processor got the AI frame");
    // Cached: neither the model nor the processor runs again.
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!((m.calls.load(Ordering::SeqCst), pr.calls()), (1, 1));
    // A frame on an exact source frame (comp frame 0 = source frame 0) is processed too.
    let _ = px(&p, cid, 0, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), 2);
    // Another chain or another processor fingerprint: processed again.
    let mut q = p.clone();
    with_chain(&mut q, vec![effectcraft_project::FrameProcess::Restore { method: "deband".into(), params: Default::default() }]);
    let _ = px(&q, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), 3);
    pr.print.store(8, Ordering::SeqCst);
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), 4);
    // An AI frame that fell back to Pixel Motion is processed but never cached.
    let failing = Mock::new(true, true);
    failing.print.store(3, Ordering::SeqCst);
    set_interpolator(Some(failing));
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), 6);
    set_interpolator(None);
    crate::ai::set_processor(None);
}

/// A failing processor leaves the frame as it is, uncached (the next render tries again).
/// A Restore chain still runs below full size. A draft skips the chain when the processor says so.
#[test]
fn ai_processing_falls_back_uncached_and_skips_what_a_render_wont_use() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, restore());
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    set_interpolator(None);
    let opts = RenderOpts::default();
    let bad = Proc::new(true, true);
    crate::ai::set_processor(Some(bad.clone()));
    let cache = LayerCache::default();
    let c = px(&p, cid, 0, (8, 4), opts, Some(&cache));
    assert_eq!(c[1], 0.0, "the raw frame");
    let _ = px(&p, cid, 0, (8, 4), opts, Some(&cache));
    assert_eq!(bad.calls(), 2, "a failure is not cached");
    let pr = Proc::new(false, false);
    crate::ai::set_processor(Some(pr.clone()));
    // Half resolution still runs Restore. Footage upscale is not a step that gets skipped here;
    // it never runs.
    let half = RenderOpts { scale: 0.5, ..opts };
    let _ = px(&p, cid, 0, (4, 2), half, Some(&cache));
    assert_eq!(pr.calls(), 1);
    // Draft (scrubbing) with a processor that doesn't run then: the raw frame, and no new call.
    let draft = RenderOpts { draft: true, ..opts };
    assert_eq!(px(&p, cid, 0, (8, 4), draft, Some(&cache))[1], 0.0);
    assert_eq!(pr.calls(), 1);
    assert!((px(&p, cid, 0, (8, 4), opts, Some(&cache))[1] - 0.5).abs() < 1e-4);
    assert_eq!(pr.calls(), 1);
    crate::ai::set_processor(None);
}

/// [`Proc`], slow: each frame takes 200 ms.
struct SlowProc(Arc<Proc>);

impl crate::ai::FrameProcessor for SlowProc {
    fn fingerprint(&self) -> u64 {
        self.0.fingerprint()
    }
    fn process(&self, frame: u64, chain: &[effectcraft_project::FrameProcess], img: &Image) -> Option<Image> {
        let out = self.0.process(frame, chain, img);
        std::thread::sleep(std::time::Duration::from_millis(200));
        out
    }
}

/// A playback proxy renders the frame beside the exact one, on the
/// other background thread: the frame goes through the chain once (the second render waits and
/// takes the first one's from the cache), not once per render (every AI frame ahead went
/// through the GPU twice while playing behind).
#[test]
fn two_renders_of_a_frame_at_once_process_it_once() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, vec![effectcraft_project::FrameProcess::Restore { method: "denoise".into(), params: Default::default() }]);
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    set_interpolator(None);
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(Arc::new(SlowProc(pr.clone()))));
    let cache = LayerCache::default();
    let full = RenderOpts::default();
    let proxy = RenderOpts { scale: 0.25, ..full };
    let (a, b) = std::thread::scope(|s| {
        let exact = s.spawn(|| px(&p, cid, 0, (8, 4), full, Some(&cache)));
        // The proxy's render starts while the exact one's frame is in the processor.
        let t0 = std::time::Instant::now();
        while pr.calls() == 0 && t0.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let soft = s.spawn(|| px(&p, cid, 0, (2, 1), proxy, Some(&cache)));
        (exact.join().unwrap(), soft.join().unwrap())
    });
    crate::ai::set_processor(None);
    assert_eq!(pr.calls(), 1, "processed once for both renders");
    assert!((a[1] - 0.5).abs() < 1e-4 && (b[1] - 0.5).abs() < 1e-4, "both show the processed frame: {a:?} {b:?}");
}

/// A thread that makes a processed frame doesn't wait for
/// another's: rayon hands a thread waiting inside a frame's processing (a filter step's parallel
/// loop) another render's task (AI Depth's shot scan reads source frames in parallel), and two
/// such threads each waited for the other's frame for two minutes.
#[test]
fn a_thread_making_a_frame_never_waits_for_another() {
    use crate::ai_single_flight::claim;
    use std::time::Duration;
    // Addresses no layer cache has: the claims are process-wide.
    let (mine, theirs) = (usize::MAX - 0x2070, usize::MAX - 0x2071);
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let other = std::thread::spawn(move || {
        let _c = claim(theirs, 7);
        let _ = held_tx.send(());
        let _ = done_rx.recv_timeout(Duration::from_secs(20));
    });
    assert!(held_rx.recv_timeout(Duration::from_secs(10)).is_ok(), "the other thread claims its frame");
    let _making = claim(mine, 7);
    let t0 = std::time::Instant::now();
    let nested = claim(theirs, 7);
    let took = t0.elapsed();
    let _ = done_tx.send(());
    assert!(other.join().is_ok());
    assert!(took < Duration::from_secs(5), "no wait for the other thread's frame: {took:?}");
    assert!(!nested.waited());
}

/// The cache gets a second look only after a wait: a lookup
/// counts a miss and restarts its clock (which decides whether the frame goes to the disk cache).
#[test]
fn a_claim_says_whether_it_waited() {
    use crate::ai_single_flight::claim;
    use std::time::Duration;
    let cache = usize::MAX - 0x2072;
    assert!(!claim(cache, 1).waited(), "nobody else made it");
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        let _c = claim(cache, 2);
        let _ = held_tx.send(());
        std::thread::sleep(Duration::from_millis(100));
    });
    assert!(held_rx.recv_timeout(Duration::from_secs(10)).is_ok());
    let after = claim(cache, 2);
    assert!(other.join().is_ok());
    assert!(after.waited(), "it waited for the other thread's frame");
}

/// A leftover footage upscale step does not run: the layer buffer stays the footage's size
/// and the comp shows the same picture as without the step.
#[test]
fn upscaled_footage_keeps_its_size_with_a_finer_buffer() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    /// Left half dark, right half bright, with a bright pixel at (3, 2).
    struct Split;
    impl FootageSource for Split {
        fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
            let mut img = Image::new(f.width, f.height);
            for y in 0..f.height {
                for x in 0..f.width {
                    let v = if x >= f.width / 2 || (x, y) == (3, 2) { 1.0 } else { 0.0 };
                    img.data[(y * f.width + x) as usize] = [v, v, v, 1.0];
                }
            }
            Some(Arc::new(img))
        }
    }
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    set_interpolator(None);
    let render = |p: &Project| Renderer::new(p, &Split, RenderOpts::default()).comp_frame(cid, Tick::ZERO);
    crate::ai::set_processor(None);
    let plain = render(&p);
    with_chain(&mut p, upscale2());
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let up = render(&p);
    assert_eq!(pr.calls(), 0, "a leftover footage upscale step does not call the processor");
    assert_eq!((up.width, up.height), (plain.width, plain.height));
    for y in 0..8 {
        for x in 0..16 {
            let (a, b) = (plain.get(x, y), up.get(x, y));
            assert!((a[0] - b[0]).abs() < 1e-3, "({x}, {y}): {a:?} vs {b:?}");
        }
    }
    // The layer's source buffer: 32×16 pixels at scale 2.
    let comp = p.comp(cid).unwrap();
    let ctx = crate::EvalCtx {
        project: &p,
        property_overrides: &[],
        media_overrides: &[],
        comp_id: cid,
        comp,
        time: Tick::ZERO,
        expr: None,
        footage: None,
        reads: None,
    };
    let r = Renderer::new(&p, &Split, RenderOpts::default());
    let buf = r.layer_source(&ctx, &comp.layers[0]).unwrap();
    assert_eq!((buf.img.width, buf.img.height, buf.scale), (16, 8, 1.0), "a leftover footage upscale step does not run");
    crate::ai::set_processor(None);
}

/// Separate Fields: the chain runs on each field made a frame (not the interlaced frame), with
/// an id per field.
#[test]
fn separated_fields_are_processed_per_field() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, restore());
    for it in p.items.values_mut() {
        if let ItemKind::Footage(f) = &mut it.kind {
            f.fields = effectcraft_project::FieldOrder::UpperFirst;
        }
    }
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    set_interpolator(None);
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let cache = LayerCache::default();
    // Comp frames 0 and 1 (30 fps) are fields 0 and 1 (48 fields a second) of source frame 0.
    let c = px(&p, cid, 0, (8, 4), RenderOpts::default(), Some(&cache));
    assert!((c[1] - 0.5).abs() < 1e-4, "{c:?}");
    let _ = px(&p, cid, 1, (8, 4), RenderOpts::default(), Some(&cache));
    let seen = pr.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    assert_ne!(seen[0].1, seen[1].1, "each field has its own id");
    let _ = px(&p, cid, 0, (8, 4), RenderOpts::default(), Some(&cache));
    assert_eq!(pr.calls(), 2, "cached");
    crate::ai::set_processor(None);
}

/// The processor's fingerprint is part of the comp content key (disk cache) only for comps
/// that use AI-processed footage.
#[test]
fn processor_fingerprint_is_part_of_the_comp_content_key() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let plain = crate::disk_cache::comp_content_key(&p, cid);
    pr.print.store(99, Ordering::SeqCst);
    assert_eq!(plain, crate::disk_cache::comp_content_key(&p, cid), "no chain: the processor doesn't count");
    with_chain(&mut p, restore());
    let k1 = crate::disk_cache::comp_content_key(&p, cid);
    assert_ne!(k1, plain, "the chain changes the key");
    pr.print.store(100, Ordering::SeqCst);
    assert_ne!(k1, crate::disk_cache::comp_content_key(&p, cid));
    crate::ai::set_processor(None);
}

/// The cached input of an AI-processed footage layer (Time effects read it) follows the
/// processor's fingerprint; other footage layers' keys don't.
#[test]
fn processor_fingerprint_is_part_of_input_keys_with_a_chain() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let key = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: Tick::ZERO,
            expr: None,
            footage: None,
            reads: None,
        };
        crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 0)
    };
    let plain = key(&p);
    pr.print.store(11, Ordering::SeqCst);
    assert_eq!(key(&p), plain);
    with_chain(&mut p, restore());
    let k = key(&p);
    assert_ne!(k, plain);
    pr.print.store(12, Ordering::SeqCst);
    assert_ne!(key(&p), k);
    crate::ai::set_processor(None);
}

/// Processed frames are cached by the processor's identity: a fallback
/// elsewhere (which moves only the fingerprint, so composites made with it aren't reused) leaves
/// them cached, instead of sending every frame through the models again. A new identity (other
/// models) processes again.
#[test]
fn processed_frames_survive_a_fingerprint_move() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, restore());
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    set_interpolator(None);
    let pr = Proc::new(false, true);
    pr.ident.store(42, Ordering::SeqCst);
    crate::ai::set_processor(Some(pr.clone()));
    let cache = LayerCache::default();
    let opts = RenderOpts::default();
    for k in 0..3 {
        let _ = px(&p, cid, k, (8, 4), opts, Some(&cache));
    }
    let n = pr.calls();
    assert!(n >= 1);
    // A fallback moved the fingerprint: the composites are new, the processed frames are not.
    pr.print.store(1234, Ordering::SeqCst);
    for k in 0..3 {
        let c = px(&p, cid, k, (8, 4), opts, Some(&cache));
        assert!((c[1] - 0.5).abs() < 1e-4, "processed: {c:?}");
    }
    assert_eq!(pr.calls(), n, "no frame ran through the processor again");
    pr.ident.store(43, Ordering::SeqCst);
    let _ = px(&p, cid, 0, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), n + 1);
    crate::ai::set_processor(None);
}

/// AI frames are cached by the interpolator's identity: a fallback elsewhere
/// (which moves only the fingerprint, so composites made with it aren't reused) leaves the AI
/// frames and the processed frames made from them cached, instead of running the models again.
/// The composites' key (`comp_content_key`) follows the fingerprint.
#[test]
fn ai_frames_survive_a_fingerprint_move() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let m = Mock::new(false, true);
    m.ident.store(77, Ordering::SeqCst);
    set_interpolator(Some(m.clone()));
    crate::ai::set_processor(None);
    let cache = LayerCache::default();
    let opts = RenderOpts::default();
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    let k0 = crate::disk_cache::comp_content_key(&p, cid);
    m.print.store(5, Ordering::SeqCst);
    assert_ne!(crate::disk_cache::comp_content_key(&p, cid), k0, "composites follow the fingerprint");
    assert!((red(&p, cid, 1, opts, Some(&cache)) - AI_08).abs() < 1e-4);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1, "the AI frame came from the cache");
    // Another identity (other model or settings): the model runs again.
    m.ident.store(78, Ordering::SeqCst);
    let _ = red(&p, cid, 1, opts, Some(&cache));
    assert_eq!(m.calls.load(Ordering::SeqCst), 2);

    // With a processing chain: the processed AI frame's key follows the identity too.
    with_chain(&mut p, restore());
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let cache = LayerCache::default();
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    let (n, calls) = (pr.calls(), m.calls.load(Ordering::SeqCst));
    m.print.store(6, Ordering::SeqCst);
    let _ = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(pr.calls(), n, "the processed AI frame came from the cache");
    assert_eq!(m.calls.load(Ordering::SeqCst), calls);
    crate::ai::set_processor(None);
    set_interpolator(None);
}

// ---------------------------------------------------------------- AI Restore, motion blur

fn add_effect(p: &mut Project, cid: ItemId, id: &str, vals: &[(&str, effectcraft_keyframe::Value)]) {
    let spec = effectcraft_effects::find(id).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    for (k, v) in vals {
        g.prop_mut(k).unwrap().value = v.clone();
    }
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(g.into());
}

/// A restorer whose fingerprint the test moves.
struct Restore(AtomicU64);

impl effectcraft_effects::ai_filters::Restorer for Restore {
    fn fingerprint(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, img: &Image) -> Option<Image> {
        Some(img.clone())
    }
}

/// A layer with AI Restore is keyed by the installed restorer's fingerprint (a
/// fallback moves it, so a composite made with the unrestored layer isn't reused as restored);
/// other layers aren't.
#[test]
fn ai_restore_follows_the_restorer_in_layer_and_comp_keys() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    let r = Arc::new(Restore(AtomicU64::new(5)));
    effectcraft_effects::ai_filters::set_restorer(Some(r.clone()));
    let key = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: Tick::ZERO,
            expr: None,
            footage: None,
            reads: None,
        };
        (crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1), crate::disk_cache::comp_content_key(p, cid))
    };
    let plain = key(&p);
    r.0.store(6, Ordering::SeqCst);
    assert_eq!(key(&p), plain, "without the effect the restorer doesn't count");
    add_effect(&mut p, cid, effectcraft_effects::ai_filters::RESTORE_ID, &[]);
    let k1 = key(&p);
    r.0.store(7, Ordering::SeqCst);
    let k2 = key(&p);
    assert_ne!(k1.0, k2.0);
    assert_ne!(k1.1, k2.1);
    effectcraft_effects::ai_filters::set_restorer(None);
}

/// A layer with AI Upscale is keyed by the installed restorer's fingerprint too
/// (it runs the upscaler): a reinstall or a fallback re-keys it.
#[test]
fn ai_upscale_follows_the_restorer_in_layer_and_comp_keys() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    let r = Arc::new(Restore(AtomicU64::new(5)));
    effectcraft_effects::ai_filters::set_restorer(Some(r.clone()));
    let key = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: Tick::ZERO,
            expr: None,
            footage: None,
            reads: None,
        };
        (crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1), crate::disk_cache::comp_content_key(p, cid))
    };
    add_effect(&mut p, cid, effectcraft_effects::ai_upscale::ID, &[]);
    let k1 = key(&p);
    r.0.store(8, Ordering::SeqCst);
    let k2 = key(&p);
    assert_ne!(k1.0, k2.0, "the layer key follows the restorer");
    assert_ne!(k1.1, k2.1, "the comp key follows the restorer");
    effectcraft_effects::ai_filters::set_restorer(None);
}

/// Through the renderer's effect host: an AI Upscale that can't run (no
/// restorer here) in a final render without a frame job (an export) counts a failed AI step
/// that names it, and the layer passes through; a draft render or a viewer frame (a ticket)
/// counts nothing.
#[test]
fn a_failed_ai_upscale_counts_only_in_an_untagged_final_render() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    effectcraft_effects::ai_filters::set_restorer(None);
    // Explicit 2× (Auto passes this unscaled layer through: nothing to cover).
    add_effect(
        &mut p,
        cid,
        effectcraft_effects::ai_upscale::ID,
        &[("model", effectcraft_keyframe::Value::Enum(1)), ("scale", effectcraft_keyframe::Value::Enum(0))],
    );
    let n0 = crate::ai::failures();
    let draft = RenderOpts { draft: true, ..RenderOpts::default() };
    let _ = px(&p, cid, 0, (8, 4), draft, None);
    assert_eq!(crate::ai::failures(), n0, "a draft doesn't count");
    let _ = crate::ai::with_ticket(crate::ai::Ticket::new(crate::ai::RANK_VIEWER), || px(&p, cid, 0, (8, 4), RenderOpts::default(), None));
    assert_eq!(crate::ai::failures(), n0, "a viewer frame doesn't count");
    let c = px(&p, cid, 0, (8, 4), RenderOpts::default(), None);
    assert!(crate::ai::failures() > n0, "an export counts the failure");
    assert!(crate::ai::last_failure().starts_with("AI Upscale:"), "{}", crate::ai::last_failure());
    assert!(crate::ai::last_failure_is_step());
    // The layer as it is (frame 0 of the grey ramp is black, opaque).
    assert!((c[3] - 1.0).abs() < 1e-4 && c[0].abs() < 1e-4, "{c:?}");
}

/// Pixel Motion Blur over AI frames asks for each source pair's sub-frames in one
/// request (`interpolate_many`), the render then finds them cached (no request per sample), and
/// its weight curve changes the result.
#[test]
fn pixel_motion_blur_over_ai_frames_batches_the_requests() {
    use effectcraft_keyframe::Value;
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let vals = |w: u32| {
        vec![
            ("shutterControl", Value::Enum(1)),
            ("shutterAngle", Value::Scalar(360.0)),
            ("shutterSamples", Value::Scalar(8.0)),
            ("aiWeights", Value::Enum(w)),
            ("aiLinear", Value::Bool(false)),
        ]
    };
    add_effect(&mut p, cid, "ec.time.pixelmotionblur", &vals(3));
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let cache = LayerCache::default();
    // Comp frame 2 (30 fps) is source frame 1.6 (24 fps); the 360° window spans source frames
    // 1.2 … 2.0: eight samples, seven between frames 1 and 2 and the last one on frame 2 itself
    // (a real frame, no in-between needed). Time effects read the exact times they ask for;
    // before, the last one was rounded to a microsecond a hair before frame 2.
    let up = red(&p, cid, 2, RenderOpts::default(), Some(&cache));
    let many = m.many.lock().unwrap_or_else(|p| p.into_inner()).clone();
    assert_eq!(many.len(), 1, "one request for the pair: {many:?}");
    assert_eq!(many[0].len(), 7, "{many:?}");
    // One single request: the layer's own frame at 1.6, rendered before the effect runs.
    assert_eq!(m.calls.load(Ordering::SeqCst), 1, "no request per sample");
    // Again: everything cached.
    let again = red(&p, cid, 2, RenderOpts::default(), Some(&cache));
    assert_eq!(again, up);
    assert_eq!(m.many.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    // Descending weights favour the earlier samples (smaller fractions): less red.
    let fx = &mut p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children;
    fx.clear();
    add_effect(&mut p, cid, "ec.time.pixelmotionblur", &vals(4));
    let down = red(&p, cid, 2, RenderOpts::default(), Some(&cache));
    assert!(down < up - 0.01, "{down} vs {up}");
    // Without AI blending: no batched requests.
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::PixelMotion;
    let before = m.many.lock().unwrap_or_else(|p| p.into_inner()).len();
    let _ = red(&p, cid, 2, RenderOpts::default(), Some(&cache));
    assert_eq!(m.many.lock().unwrap_or_else(|p| p.into_inner()).len(), before);
    set_interpolator(None);
}

/// Pixel Motion Blur's prefetched AI in-betweens are read even when the layer cache can't
/// keep them (an export renders many frames at once into a bounded cache): no sample is made
/// again, one request per pair, and the same pixels as with a roomy cache.
#[test]
fn prefetched_ai_frames_outlive_a_full_cache() {
    use effectcraft_keyframe::Value;
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let vals = vec![
        ("shutterControl", Value::Enum(1)),
        ("shutterAngle", Value::Scalar(360.0)),
        ("shutterSamples", Value::Scalar(8.0)),
        ("aiLinear", Value::Bool(true)),
    ];
    add_effect(&mut p, cid, "ec.time.pixelmotionblur", &vals);
    let roomy = Mock::new(false, true);
    set_interpolator(Some(roomy.clone()));
    let want = red(&p, cid, 2, RenderOpts::default(), Some(&LayerCache::default()));
    // A 16×8 frame is 2 KiB: this cache keeps nothing.
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let tiny = LayerCache::new(4096);
    let got = red(&p, cid, 2, RenderOpts::default(), Some(&tiny));
    assert_eq!(tiny.stats().entries, 0);
    assert_eq!(got.to_bits(), want.to_bits(), "{got} vs {want}");
    assert_eq!(m.many.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
    assert_eq!(m.calls.load(Ordering::SeqCst), roomy.calls.load(Ordering::SeqCst), "no in-between made twice");
    set_interpolator(None);
}

// ---------------------------------------------------------------- protected regions

/// Greys for the clip; for the mask items, white with alpha 1 on the left half (`half`) or
/// nowhere (`none`).
struct WithMask;

impl FootageSource for WithMask {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        match f.path.as_str() {
            "half.png" => {
                let mut img = Image::new(f.width, f.height);
                for y in 0..f.height {
                    for x in 0..f.width / 2 {
                        img.set(x, y, [1.0, 1.0, 1.0, 1.0]);
                    }
                }
                Some(Arc::new(img))
            }
            "none.png" => Some(Arc::new(Image::new(f.width, f.height))),
            _ => Greys.frame(item, f, t),
        }
    }
}

/// [`setup`] plus a hidden still the size of the footage that marks the left half, chosen as the
/// AI layer's protect mask; returns the mask layer and a second mask item that marks nothing.
fn protect_setup() -> (Project, ItemId, effectcraft_project::LayerId, ItemId) {
    let (mut p, cid) = setup();
    let still = |path: &str| Footage {
        path: path.into(),
        kind: FootageKind::Still,
        width: 8,
        height: 4,
        pixel_aspect: 1.0,
        has_video: true,
        alpha: AlphaMode::Straight,
        loop_count: 1,
        ..Default::default()
    };
    let half = p.add_item("half", Label::Aqua, None, ItemKind::Footage(still("half.png")));
    let none = p.add_item("none", Label::Aqua, None, ItemKind::Footage(still("none.png")));
    let comp = p.comp(cid).unwrap().clone();
    let mut m = build::layer(&mut p, &comp, "HUD mask", LayerSource::Footage { item: half }, (8, 4), None);
    m.switches.video = false;
    let mid = m.id;
    let c = p.comp_mut(cid).unwrap();
    c.layers.insert(0, m);
    c.layers[1].switches.ai_protect = Some(mid);
    (p, cid, mid, none)
}

fn protect_px(p: &Project, cid: ItemId, x: u32, cache: Option<&LayerCache>) -> [f32; 4] {
    let mut r = Renderer::new(p, &WithMask, RenderOpts::default());
    r.cache = cache;
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(1)).get(x as i64, 4)
}

#[test]
fn protected_regions_show_the_nearest_source_frame_and_the_rest_is_ai() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid, mid, none) = protect_setup();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let cache = LayerCache::default();
    // Comp frame 1 = source frame 0.8: the AI frame is red 0.8; the nearest source frame is
    // frame 1, grey 0.1. The mask (8 × 4) covers the left half of the 16 × 8 frame.
    let left = protect_px(&p, cid, 3, Some(&cache));
    let right = protect_px(&p, cid, 12, Some(&cache));
    assert!((left[0] - 0.1).abs() < 1e-4 && (left[1] - 0.1).abs() < 1e-4, "protected: the anchor frame, {left:?}");
    assert!((right[0] - AI_08).abs() < 1e-4 && right[1].abs() < 1e-4, "elsewhere the AI frame, {right:?}");
    // The edge pixel is a blend (bilinear alpha).
    let edge = protect_px(&p, cid, 8, None);
    assert!(edge[1] < 0.1 && edge[0] > 0.1, "{edge:?}");
    // The mask's content is in the cache keys: a mask that marks nothing gives the AI frame
    // everywhere with the same cache (the in-between itself is not asked for again).
    let calls = m.calls.load(Ordering::SeqCst);
    let mask = p.comp_mut(cid).unwrap().layer_mut(mid).unwrap();
    mask.source = LayerSource::Footage { item: none };
    let left = protect_px(&p, cid, 3, Some(&cache));
    assert!((left[0] - AI_08).abs() < 1e-4 && left[1].abs() < 1e-4, "{left:?}");
    assert_eq!(m.calls.load(Ordering::SeqCst), calls, "the cached in-between is reused");
    // A layer can't protect with itself; frames without AI aren't touched.
    let c = p.comp_mut(cid).unwrap();
    let lid = c.layers[1].id;
    c.layers[1].switches.ai_protect = Some(lid);
    assert!((protect_px(&p, cid, 3, None)[0] - AI_08).abs() < 1e-4);
    set_interpolator(None);
}

#[test]
fn the_protect_mask_is_part_of_the_input_key() {
    let (mut p, cid, mid, none) = protect_setup();
    let key = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::eval::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: FrameRate::FPS_30.tick_of(1),
            expr: None,
            footage: None,
            reads: None,
        };
        crate::cache::input_key(&ctx, &comp.layers[1], 1.0, false, false, 0).unwrap()
    };
    let with = key(&p);
    p.comp_mut(cid).unwrap().layer_mut(mid).unwrap().source = LayerSource::Footage { item: none };
    let other = key(&p);
    p.comp_mut(cid).unwrap().layers[1].switches.ai_protect = None;
    let without = key(&p);
    assert!(with != other && other != without && with != without);
}

/// Without a mask (unset, deleted, or marking nothing) an AI layer renders
/// bit for bit as before, and a dangling mask id is no error.
#[test]
fn no_protect_mask_leaves_ai_frames_bit_identical() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid, mid, none) = protect_setup();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let frame = |p: &Project| {
        let r = Renderer::new(p, &WithMask, RenderOpts::default());
        r.comp_frame(cid, FrameRate::FPS_30.tick_of(1)).data.iter().flat_map(|px| px.map(f32::to_bits)).collect::<Vec<u32>>()
    };
    p.comp_mut(cid).unwrap().layers[1].switches.ai_protect = None;
    let plain = frame(&p);
    p.comp_mut(cid).unwrap().layers[1].switches.ai_protect = Some(effectcraft_project::LayerId(987_654));
    assert!(frame(&p) == plain, "a dangling mask id");
    p.comp_mut(cid).unwrap().layers[1].switches.ai_protect = Some(mid);
    p.comp_mut(cid).unwrap().layer_mut(mid).unwrap().source = LayerSource::Footage { item: none };
    assert!(frame(&p) == plain, "a mask that marks nothing");
    set_interpolator(None);
}

/// A protect mask whose effect reads the AI layer it protects (Set Matte
/// from it): the mask's key takes the AI layer's fork terms (`cache/dependencies.rs`), which take
/// the mask's key again (`ai_protect::protect_key`). The cycle is declined, not recursed into
/// (a stack overflow before the review).
#[test]
fn a_protect_mask_reading_its_ai_layer_is_keyed_without_recursion() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid, mid, _) = protect_setup();
    p.comp_mut(cid).unwrap().enable_frame_blending = true;
    let ai = p.comp(cid).unwrap().layers[1].id;
    let spec = effectcraft_effects::find("ec.channel.setmatte").unwrap();
    let mut next = p.next_id;
    let mut fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [8.0, 4.0]);
    p.next_id = next;
    fx.prop_mut("takeMatteFromLayer").unwrap().value = effectcraft_keyframe::Value::Layer(Some(ai.0));
    p.comp_mut(cid).unwrap().layer_mut(mid).unwrap().props.sub_mut("effects").unwrap().children.push(fx.into());
    let comp = p.comp(cid).unwrap();
    let ctx = crate::eval::EvalCtx::new(&p, cid, comp, FrameRate::FPS_30.tick_of(1));
    let mask = comp.layer(mid).unwrap();
    assert!(crate::ai::layer_uses_ai_frames(&p, comp, &comp.layers[1]), "the protected layer runs AI frames");
    let key = crate::cache::layer_key(&ctx, mask, 1.0, false, false);
    assert!(key.is_some(), "the mask (a still) stays cached");
    assert_eq!(crate::cache::layer_key(&ctx, mask, 1.0, false, false), key, "the same key again");
}

/// The AI weight rule: 1/64 steps, exact drawings stay exact, a frame next to a
/// drawing stays off it.
#[test]
fn ai_weights_round_to_sixty_fourths() {
    use crate::ai_weight;
    assert_eq!(ai_weight(0.0), 0.0);
    assert_eq!(ai_weight(1e-7), 0.0);
    assert_eq!(ai_weight(1.0), 1.0);
    assert_eq!(ai_weight(1.0 - 1e-7), 1.0);
    assert_eq!(ai_weight(0.001), 1.0 / 64.0, "next to a drawing isn't the drawing");
    assert_eq!(ai_weight(0.999), 63.0 / 64.0);
    assert_eq!(ai_weight(0.8), 51.0 / 64.0);
    assert_eq!(ai_weight(0.5), 0.5);
    // Off by at most 1/128 of the gap, except next to a drawing (kept off it).
    for k in 8..=992 {
        let w = k as f64 / 1000.0;
        assert!((ai_weight(w) - w).abs() <= 1.0 / 128.0 + 1e-12, "{w}");
    }
}

/// Two slightly different speeds (time remaps) ask for the same AI in-between, so
/// the second render reuses the first one's (interpolation and AI processing) instead of
/// running the models again.
#[test]
fn nearby_time_remaps_share_ai_in_betweens() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    with_chain(&mut p, restore());
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let pr = Proc::new(false, true);
    crate::ai::set_processor(Some(pr.clone()));
    let cache = LayerCache::default();
    let opts = RenderOpts::default();
    // Comp frame 1 = source frame 0.8: made at 51/64.
    let a = px(&p, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(a[0], 51.0 / 64.0);
    assert_eq!((m.calls.load(Ordering::SeqCst), pr.calls()), (1, 1));
    // 0.5 % slower: source frame 0.796, the same in-between.
    let mut q = p.clone();
    q.comp_mut(cid).unwrap().layers[0].stretch = 100.5;
    let b = px(&q, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(b, a);
    assert_eq!((m.calls.load(Ordering::SeqCst), pr.calls()), (1, 1), "reused, not made again");
    // A real change of speed asks for another one.
    q.comp_mut(cid).unwrap().layers[0].stretch = 110.0;
    let _ = px(&q, cid, 1, (8, 4), opts, Some(&cache));
    assert_eq!(m.calls.load(Ordering::SeqCst), 2);
    set_interpolator(None);
    crate::ai::set_processor(None);
}

/// Frames on a drawing stay that drawing (no model call), and Frame Mix and Pixel
/// Motion keep their exact weights.
#[test]
fn exact_drawings_and_other_blend_modes_keep_exact_weights() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let opts = RenderOpts::default();
    let cache = LayerCache::default();
    // Comp frame 0 = source frame 0, comp frame 5 = source frame 4: the drawings themselves.
    assert_eq!(red(&p, cid, 0, opts, Some(&cache)), 0.0);
    assert!((red(&p, cid, 5, opts, Some(&cache)) - 0.4).abs() < 1e-6);
    assert_eq!(m.calls.load(Ordering::SeqCst), 0);
    // Frame Mix and Pixel Motion: 0.8 of the way from grey 0 to grey 0.1, exactly.
    for mode in [FrameBlend::FrameMix, FrameBlend::PixelMotion] {
        p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = mode;
        let v = red(&p, cid, 1, opts, Some(&cache));
        assert!((v - 0.08).abs() < 1e-5, "{mode:?}: {v}");
    }
    assert_eq!(m.calls.load(Ordering::SeqCst), 0);
    set_interpolator(None);
}

/// A weight rounded up onto the next drawing past the clip's last one shows
/// the last drawing (it used to show nothing), without asking the model.
#[test]
fn a_weight_rounded_onto_a_missing_drawing_shows_the_last_one() {
    /// Frames 0 to 2 only.
    struct Three;
    impl FootageSource for Three {
        fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            let i = f.frame_rate.frame_at(t);
            (0..=2).contains(&i).then(|| Arc::new(Image::filled(f.width, f.height, [i as f32 / 10.0, 0.0, 0.0, 1.0])))
        }
    }
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    // Comp time 0 is one tick before source frame 3: frame 2 at a weight of almost 1.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    l.start_time = Tick(-(FrameRate::FPS_24.tick_of(3).0 - 1));
    let m = Mock::new(false, true);
    set_interpolator(Some(m.clone()));
    let cache = LayerCache::default();
    for c in [None, Some(&cache), Some(&cache)] {
        let mut r = Renderer::new(&p, &Three, RenderOpts::default());
        r.cache = c;
        let px = r.comp_frame(cid, Tick::ZERO).get(8, 4);
        assert!((px[0] - 0.2).abs() < 1e-6 && px[3] > 0.99, "{px:?}");
    }
    assert_eq!(m.calls.load(Ordering::SeqCst), 0);
    set_interpolator(None);
}

/// Roto Brush over a clip with a frame that doesn't decode, through the real
/// host: a final render's ticket gets the failed step (an export stops on it), a viewer frame's
/// doesn't and only stays out of the caches, and a clip that reads gets neither.
#[test]
fn roto_brush_over_an_unreadable_frame_stops_only_a_final_render() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
    /// Source frame 2 doesn't decode (layer frame 3 of a 30 fps comp).
    struct Gap;
    impl FootageSource for Gap {
        fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            if f.frame_rate.frame_at(t) == 2 { None } else { Greys.frame(item, f, t) }
        }
    }
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, object: 0, frame: 0, radius: 1.0, points: vec![[6.0, 4.0], [10.0, 4.0]] }, 10, [0, 10]);
    let strokes = effectcraft_keyframe::Value::Str(d.to_json());
    let (id, version, key) = (effectcraft_effects::roto::ID, effectcraft_keyframe::Value::Enum(0), effectcraft_keyframe::Value::Str("2960-gap".into()));
    add_effect(&mut p, cid, id, &[(effectcraft_effects::roto::STROKES, strokes), ("version", version), (effectcraft_effects::roto::INPUT_KEY, key)]);
    let render = |source: &dyn FootageSource, t: &Arc<Ticket>| {
        let r = Renderer::new(&p, source, RenderOpts::default());
        with_ticket(t.clone(), || r.comp_frame(cid, FrameRate::FPS_30.tick_of(6)))
    };

    let last = Ticket::local();
    let frame = render(&Gap, &last);
    assert!(frame.data.iter().all(|px| px[3] == 0.0), "a blank layer");
    assert_eq!(last.failures(), 1);
    let why = last.first_failure().unwrap_or_default();
    assert!(why.contains("Roto Brush on “clip”: layer frame 6 needs layer frame 3, which can't be read"), "{why}");

    let viewer = Ticket::new(RANK_VIEWER);
    assert!(render(&Gap, &viewer).data.iter().all(|px| px[3] == 0.0), "a viewer frame as before");
    assert_eq!(viewer.failures(), 0);
    assert!(viewer.is_provisional(), "kept out of the caches an export reads");

    let read = Ticket::local();
    render(&Greys, &read);
    assert_eq!(read.failures(), 0);
    assert!(!read.is_provisional());
}

/// Roto Brush 3.0 on layer 0, painted on layer frame `base`, its span `span`.
fn add_roto(p: &mut Project, cid: ItemId, key: &str, base: i64, span: [i64; 2]) {
    use effectcraft_keyframe::Value;
    use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, object: 0, frame: base, radius: 1.0, points: vec![[6.0, 4.0], [10.0, 4.0]] }, 10_000, span);
    add_effect(
        p,
        cid,
        effectcraft_effects::roto::ID,
        &[
            (effectcraft_effects::roto::STROKES, Value::Str(d.to_json())),
            ("version", Value::Enum(0)),
            (effectcraft_effects::roto::INPUT_KEY, Value::Str(key.into())),
        ],
    );
}

/// Comp frame `k` as an export renders it: the frame's total alpha, the
/// failed steps its ticket counted and the first one's words.
fn exported(p: &Project, source: &dyn FootageSource, cid: ItemId, k: i64) -> (f32, u64, String) {
    let t = crate::ai::Ticket::local();
    let r = Renderer::new(p, source, RenderOpts::default());
    let img = crate::ai::with_ticket(t.clone(), || r.comp_frame(cid, FrameRate::FPS_30.tick_of(k)));
    (img.data.iter().map(|px| px[3]).sum(), t.failures(), t.first_failure().unwrap_or_default())
}

/// A 2 s comp showing a 16×8 precomp `nested` seconds long.
fn over_a_precomp(nested: f64) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let outer = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let mut inner = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(nested));
    let sid =
        p.add_item("S", Label::Red, None, ItemKind::Solid(effectcraft_project::Solid { color: [1.0, 1.0, 1.0], width: 16, height: 8, pixel_aspect: 1.0 }));
    let l = build::layer(&mut p, &inner, "S", LayerSource::Solid { item: sid }, (16, 8), None);
    inner.layers.push(l);
    let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
    let cid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
    let pre = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: iid }, (16, 8), None);
    p.comp_mut(cid).unwrap().layers.push(pre);
    (p, cid)
}

/// A time remap on layer 0: (layer seconds, source seconds), linear.
fn remap(p: &mut Project, cid: ItemId, keys: &[(f64, f64)]) {
    use effectcraft_keyframe::{Keyframe, Value};
    let mut next = p.next_id;
    let mut tr = build::Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = keys.iter().map(|&(t, v)| Keyframe::new(Tick::from_seconds_f64(t), Value::Scalar(v))).collect();
    p.comp_mut(cid).unwrap().layers[0].props.children.push(effectcraft_project::Node::Prop(tr));
}

/// Trimming a layer leaves its base frame outside the layer, and a layer may
/// start late or be remapped: the source still reads there, so the walk crosses those frames and
/// the export has its matte.
#[test]
fn roto_brush_walks_over_frames_the_layer_trims_away() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let plain = |key: &str| {
        let (mut p, cid) = setup();
        p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
        add_roto(&mut p, cid, key, 0, [0, 40]);
        (p, cid)
    };
    let check = |what: &str, p: &Project, cid: ItemId, k: i64| {
        let (alpha, failures, why) = exported(p, &Greys, cid, k);
        assert!(alpha > 0.0, "{what}: the matte");
        assert_eq!(failures, 0, "{what}: {why}");
    };

    let (mut p, cid) = plain("2960-trim");
    p.comp_mut(cid).unwrap().layers[0].in_point = FrameRate::FPS_30.tick_of(10);
    check("in-point past the base frame", &p, cid, 15);

    let (mut p, cid) = plain("2960-late");
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    l.start_time = FrameRate::FPS_30.tick_of(12);
    l.in_point = l.start_time;
    check("a layer that starts late", &p, cid, 18);

    let (mut p, cid) = plain("2960-remap");
    remap(&mut p, cid, &[(0.0, 0.0), (1.0, 1.9)]);
    check("a remapped layer", &p, cid, 15);
}

/// A precomp shows nothing where its nested comp ends (`Comp::covers`), by
/// the project's timing: no frame failed to read, a retry never helps, and `roto.span` keeps such
/// strokes for a later untrim. So the frames that can't reach their base frame stay blank, as in
/// the viewer, cached, and the export goes on; a span the nested comp covers has its matte.
#[test]
fn roto_brush_on_a_precomp_goes_on_past_its_nested_comp() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());

    let (mut p, cid) = over_a_precomp(1.0);
    add_roto(&mut p, cid, "2960-covered", 5, [0, 50]);
    let (alpha, failures, why) = exported(&p, &Greys, cid, 12);
    assert!(alpha > 0.0, "the nested comp covers the walk");
    assert_eq!(failures, 0, "{why}");
    let (alpha, failures, why) = exported(&p, &Greys, cid, 40);
    assert_eq!((alpha, failures), (0.0, 0), "past the nested comp's end the layer isn't drawn: {why}");

    // The comp was shortened under the base frame.
    let (mut p, cid) = over_a_precomp(1.0);
    add_roto(&mut p, cid, "2960-shortened", 45, [0, 50]);
    let (alpha, failures, why) = exported(&p, &Greys, cid, 12);
    assert_eq!(alpha, 0.0, "no matte without the base frame");
    assert_eq!(failures, 0, "not a failed read: {why}");
    let viewer = Ticket::new(RANK_VIEWER);
    with_ticket(viewer.clone(), || Renderer::new(&p, &Greys, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_30.tick_of(12)));
    assert!(!viewer.is_provisional(), "the same frame every time: it may be kept");

    // A remap leaves the nested comp and comes back.
    let (mut p, cid) = over_a_precomp(1.0);
    add_roto(&mut p, cid, "2960-gap-remap", 0, [0, 50]);
    remap(&mut p, cid, &[(0.0, 0.0), (0.5, 3.0), (1.0, 0.5)]);
    let (_, failures, why) = exported(&p, &Greys, cid, 40);
    assert_eq!(failures, 0, "{why}");
}

/// A text or shape layer is drawn at its on-screen scale, and a mixed image
/// sequence at each frame's size: the buffers of two frames are other sizes, and both read. The
/// walk takes the frame on this frame's grid; the export has its matte.
#[test]
fn roto_brush_walks_over_a_layer_whose_grid_changes() {
    /// Source frame 2 is half the size of the others.
    struct Mixed;
    impl FootageSource for Mixed {
        fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            let i = f.frame_rate.frame_at(t);
            let (w, h) = if i == 2 { (f.width / 2, f.height / 2) } else { (f.width, f.height) };
            let g = i as f32 / 10.0;
            Some(Arc::new(Image::filled(w, h, [g, g, g, 1.0])))
        }
    }
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());

    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    add_roto(&mut p, cid, "2960-mixed", 0, [0, 40]);
    let (alpha, failures, why) = exported(&p, &Mixed, cid, 6);
    assert!(alpha > 0.0, "the matte");
    assert_eq!(failures, 0, "{why}");
}

/// A shape layer with animated Scale: each step of its raster scale is
/// another grid.
#[test]
fn roto_brush_walks_over_a_shape_layer_whose_scale_animates() {
    use effectcraft_keyframe::{Keyframe, Value};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    let comp = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let mut shape = build::layer(&mut p, &comp, "Shape", LayerSource::Shape, (16, 8), None);
    let mut next = p.next_id;
    let mut ids = build::Ids(&mut next);
    let rect = build::shape_rect(&mut ids, [40.0, 40.0], [8.0, 4.0], 0.0);
    let fill = build::shape_fill(&mut ids, [1.0, 0.0, 0.0, 1.0]);
    let g = build::shape_group(&mut ids, "Rectangle 1", vec![rect, fill]);
    p.next_id = next;
    shape.props.sub_mut("contents").unwrap().children.push(g.into());
    shape.props.prop_mut("transform/scale").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([100.0, 100.0, 100.0])), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Vec3([200.0, 200.0, 100.0]))];
    p.comp_mut(cid).unwrap().layers[0] = shape;
    add_roto(&mut p, cid, "2960-scaled", 0, [0, 40]);
    let (alpha, failures, why) = exported(&p, &Greys, cid, 20);
    assert!(alpha > 0.0, "the matte");
    assert_eq!(failures, 0, "{why}");
}

/// Roto Brush passes an adjustment layer's input through, and its host reads
/// no frames there (`self_at`): not a failure.
#[test]
fn roto_brush_on_an_adjustment_layer_reports_nothing() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = setup();
    p.comp_mut(cid).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    let plain = Renderer::new(&p, &Greys, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_30.tick_of(6));
    let comp = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let sid =
        p.add_item("S", Label::Red, None, ItemKind::Solid(effectcraft_project::Solid { color: [1.0, 1.0, 1.0], width: 16, height: 8, pixel_aspect: 1.0 }));
    let mut adj = build::layer(&mut p, &comp, "Adjustment", LayerSource::Solid { item: sid }, (16, 8), None);
    adj.switches.adjustment = true;
    p.comp_mut(cid).unwrap().layers.insert(0, adj);
    add_roto(&mut p, cid, "2960-adjustment", 0, [0, 40]);
    let t = crate::ai::Ticket::local();
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let img = crate::ai::with_ticket(t.clone(), || r.comp_frame(cid, FrameRate::FPS_30.tick_of(6)));
    assert_eq!(t.failures(), 0, "{:?}", t.first_failure());
    assert_eq!(img.data, plain.data, "the layer below as it is");
}

/// A frame that doesn't read, on a clip inside a precomp: an export of the
/// outer comp stops on one report, and it names the frame that doesn't read.
#[test]
fn roto_brush_in_a_precomp_reports_the_frame_it_cannot_read_once() {
    struct Gap;
    impl FootageSource for Gap {
        fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            if f.frame_rate.frame_at(t) == 2 { None } else { Greys.frame(item, f, t) }
        }
    }
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, inner) = setup();
    p.comp_mut(inner).unwrap().layers[0].switches.frame_blend = FrameBlend::Off;
    add_roto(&mut p, inner, "2960-nested-gap", 0, [0, 40]);
    let outer = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
    let pre = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: inner }, (16, 8), None);
    p.comp_mut(cid).unwrap().layers.push(pre);
    let (alpha, failures, why) = exported(&p, &Gap, cid, 6);
    assert_eq!(alpha, 0.0);
    assert_eq!(failures, 1, "{why}");
    assert!(why.contains("Roto Brush on “clip”: layer frame 6 needs layer frame 3, which can't be read"), "{why}");
}

/// A subject (a lighter square) on a darker ground: Object Matte's prompt
/// needs room, so 64×48 (24 fps), source frame `gap` missing.
struct Subject {
    gap: Option<i64>,
}

impl FootageSource for Subject {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        if self.gap == Some(f.frame_rate.frame_at(t)) {
            return None;
        }
        let mut img = Image::new(f.width, f.height);
        img.data.iter_mut().enumerate().for_each(|(i, p)| {
            let (x, y) = ((i % f.width as usize) as u32, (i / f.width as usize) as u32);
            let c = if (20..44).contains(&x) && (12..36).contains(&y) { 0.45 } else { 0.2 };
            *p = [c, c, c, 1.0];
        });
        Some(Arc::new(img))
    }
}

/// A 64×48 comp (30 fps, 2 s) over the 64×48 clip.
fn om_setup() -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "clip.mov".into(),
        kind: FootageKind::Video,
        width: 64,
        height: 48,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (64, 48), None);
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

/// Object Matte on layer 0 of `cid`: its point on the subject on reference
/// frame `base`, carried `before` / `after` frames, its own chain per `key`.
fn add_object_matte(p: &mut Project, cid: ItemId, key: &str, base: i64, [before, after]: [i64; 2]) {
    use effectcraft_effects::object_matte as om;
    use effectcraft_keyframe::Value;
    let spec = effectcraft_effects::find(om::ID).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [64.0, 48.0]);
    p.next_id = next;
    for (k, v) in [
        ("objectPoint", Value::Vec2([32.0, 24.0])),
        ("objectTracking/referenceFrame", Value::Scalar(base as f64)),
        ("objectTracking/framesBefore", Value::Scalar(before as f64)),
        ("objectTracking/framesAfter", Value::Scalar(after as f64)),
        (effectcraft_effects::roto::INPUT_KEY, Value::Str(key.into())),
    ] {
        g.prop_mut(k).unwrap().value = v;
    }
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(g.into());
}

/// Object Matte through the real renderer: a walk that can't
/// read a frame stops an export once, naming it; a viewer frame stays blank and out of the caches;
/// a clip that reads has its matte and says nothing.
#[test]
fn object_matte_over_an_unreadable_frame_stops_only_an_export() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = om_setup();
    add_object_matte(&mut p, cid, "2966-gap", 0, [0, 40]);
    let (alpha, failures, why) = exported(&p, &Subject { gap: Some(2) }, cid, 6);
    assert_eq!(alpha, 0.0);
    assert_eq!(failures, 1, "{why}");
    assert!(why.contains("Object Matte on “clip”: layer frame 6 needs layer frame 3, which can't be read"), "{why}");

    let viewer = Ticket::new(RANK_VIEWER);
    with_ticket(viewer.clone(), || Renderer::new(&p, &Subject { gap: Some(2) }, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_30.tick_of(6)));
    assert_eq!(viewer.failures(), 0);
    assert!(viewer.is_provisional(), "kept out of the caches an export reads");

    let (mut p, cid) = om_setup();
    add_object_matte(&mut p, cid, "2966-read", 0, [0, 40]);
    let (alpha, failures, why) = exported(&p, &Subject { gap: None }, cid, 6);
    assert!(alpha > 0.0, "the matte");
    assert_eq!(failures, 0, "{why}");
}

/// Object Matte on a precomp: past its nested comp (a comp
/// shortened under the reference frame) the frame stays blank, kept, and the export goes on; a
/// span the nested comp covers has its matte.
#[test]
fn object_matte_on_a_precomp_goes_on_past_its_nested_comp() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let over = |key: &str, base: i64| {
        let mut p = Project::default();
        p.settings.bit_depth = BitDepth::Bpc32;
        let inner = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
        let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.clone().into()));
        let f = Footage {
            path: "clip.mov".into(),
            kind: FootageKind::Video,
            width: 64,
            height: 48,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::FPS_24,
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            alpha: AlphaMode::Ignore,
            loop_count: 1,
            ..Default::default()
        };
        let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
        let l = build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (64, 48), None);
        p.comp_mut(iid).unwrap().layers.push(l);
        let outer = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        let cid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
        let pre = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: iid }, (64, 48), None);
        p.comp_mut(cid).unwrap().layers.push(pre);
        add_object_matte(&mut p, cid, key, base, [50, 50]);
        (p, cid)
    };
    let source = Subject { gap: None };
    let (p, cid) = over("2966-covered", 5);
    let (alpha, failures, why) = exported(&p, &source, cid, 12);
    assert!(alpha > 0.0, "the nested comp covers the walk");
    assert_eq!(failures, 0, "{why}");

    let (p, cid) = over("2966-shortened", 45);
    let (alpha, failures, why) = exported(&p, &source, cid, 12);
    assert_eq!(alpha, 0.0, "no matte without the reference frame");
    assert_eq!(failures, 0, "not a failed read: {why}");
    let viewer = Ticket::new(RANK_VIEWER);
    with_ticket(viewer.clone(), || Renderer::new(&p, &source, RenderOpts::default()).comp_frame(cid, FrameRate::FPS_30.tick_of(12)));
    assert!(!viewer.is_provisional(), "the same frame every time: it may be kept");
}

/// Object Matte on a shape layer whose Scale animates: each step of
/// its raster scale is another grid, and every frame reads; the export has its matte.
#[test]
fn object_matte_walks_over_a_shape_layer_whose_scale_animates() {
    use effectcraft_keyframe::{Keyframe, Value};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut p, cid) = om_setup();
    let comp = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let mut shape = build::layer(&mut p, &comp, "Shape", LayerSource::Shape, (64, 48), None);
    let mut next = p.next_id;
    let mut ids = build::Ids(&mut next);
    let rect = build::shape_rect(&mut ids, [24.0, 20.0], [0.0, 0.0], 0.0);
    let fill = build::shape_fill(&mut ids, [1.0, 0.0, 0.0, 1.0]);
    let g = build::shape_group(&mut ids, "Rectangle 1", vec![rect, fill]);
    p.next_id = next;
    shape.props.sub_mut("contents").unwrap().children.push(g.into());
    shape.props.prop_mut("transform/scale").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([100.0, 100.0, 100.0])), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Vec3([200.0, 200.0, 100.0]))];
    p.comp_mut(cid).unwrap().layers[0] = shape;
    add_object_matte(&mut p, cid, "2966-scaled", 0, [0, 40]);
    let (alpha, failures, why) = exported(&p, &Greys, cid, 20);
    assert!(alpha > 0.0, "the matte");
    assert_eq!(failures, 0, "{why}");
}
