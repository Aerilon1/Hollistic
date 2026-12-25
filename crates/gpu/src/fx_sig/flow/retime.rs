//! Flow Retime (`ec.time.flowRetime`) on the GPU compositor:
//! Motion Weighted and Cel Synth synthesise on the device; Hold,
//! Blend, Neural and Show ▸ Drawings Only (and ▸ Lines / Segments; ▸ Confidence) answer `None`
//! (the CPU path, unchanged).
//!
//! Like upstream's time effects, the frames come from the effect host on the CPU (the stack's
//! single input is not what Flow Retime reads: it reads its layer's source frames,
//! `EffectHost::self_frame`), with the same position math (`flow_retime::plan_at`) and the same
//! preparation (`classic::prepare`: the drawings, the pair's flow from `flow_lib` through the
//! registered estimator, the cut guard, a draft's cross-fade). Only the synthesis differs: the
//! pair is uploaded once ([`super::synth::resident`]) and each frame of it runs the synthesis
//! kernels, then `fr_store` copies the result into the effect's image. Any GPU failure falls back
//! to the CPU's synthesis for that frame (the same pixels within 1/255).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use effectcraft_effects::flow_retime::classic::{self, PairFlow, Prepared};
use effectcraft_effects::flow_retime::{self, Interp, Plan, Settings};
use effectcraft_effects::{Buf, EffectCtx, flow_lib};

use super::synth::{self, Mode};
use crate::context::{Enc, Params};
use crate::effects::GBuf;

/// In-betweens synthesised on the device so far (tests read it).
pub(crate) static GPU_SYNTHS: AtomicUsize = AtomicUsize::new(0);

/// Run Flow Retime on `b` (`None`: this mode renders on the CPU).
pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    // An adjustment layer has no source of its own (the CPU render passes it through too).
    let Some(h) = ctx.env.host.filter(|_| !ctx.adjustment) else { return Some(b) };
    let s = flow_retime::settings(ctx.params);
    // Show ▸ Lines / Segments render on the CPU too (and ▸ Warp;
    // And ▸ Flow, and Motion Blur: the CPU's path blurs through the estimator;
    // And ▸ Confidence).
    if !s.interp.classic() || s.drawings_only || s.cel_view.is_some() || s.show_warp || s.show_confidence || s.show_flow || s.motion_blur.is_some() {
        return None;
    }
    let d = flow_retime::drawings_state(h, ctx.params);
    let Some((sp, plan)) = flow_retime::plan_at(h, &s, &d, ctx.time, ctx.fps()) else { return Some(b) };
    // Drawings ▸ Per region composites several pairs: the CPU's path.
    if flow_retime::region_plans_at(h, &s, &d, ctx.time, ctx.fps()).is_some() {
        return None;
    }
    // Protect Overlays over this pair: the CPU's path (it refines the mask there).
    if let (Plan::Pair { a, b: bb, .. }, flow_retime::DrawingsState::Ready(dr)) = (plan, &d)
        && s.protect_overlays
        && flow_retime::overlays_over(&dr.events, a, bb).next().is_some()
    {
        return None;
    }
    // Warp Fix's Hold / Cross-fade masks over this pair: the CPU's path.
    if let Plan::Pair { a, b: bb, .. } = plan
        && let Some(set) = effectcraft_effects::flow_fix::active(&s, h)
        && !effectcraft_effects::flow_fix::masks(&classic::HostFrames { h, source: sp.id }, &effectcraft_effects::flow_fix::Shot::of(&d, sp.frames), set, a, bb)
            .is_empty()
    {
        return None;
    }
    e.flush_before_cpu_hop();
    let shown = match plan {
        Plan::Frame(k) => h.self_frame(k, 0),
        // A dissolve or a smear's cross-fade (no flow).
        Plan::Blend { a, b: bb, w } => match (h.self_frame(a, 0), h.self_frame(bb, 0)) {
            (Some(fa), Some(fb)) => Some(flow_retime::blend(fa, fb, w)),
            (fa, _) => fa,
        },
        Plan::Pair { a, b: bb, w, .. } => match classic::prepare(h, &s, &sp, a, bb, w, &*flow_lib::estimator()) {
            None => h.self_frame(a, 0),
            Some(Prepared::Done(buf)) => Some(buf),
            Some(Prepared::Synth { lo, hi, flow, t, drawings, source, depth }) => {
                // Cel Synth's drawing preparations (cached per drawing).
                let preps = classic::cel_preps(h, &s, source, drawings, &lo, &hi);
                // Warp Fix ▸ In front / Behind: the CPU's synthesis (its splat depth).
                if depth.is_some() {
                    let img = classic::synthesize_z(&lo.img, &hi.img, &flow.field, t, &s, preps.as_ref().map(|(x, y)| (&**x, &**y)), depth.as_deref());
                    return upload(e, &Buf { img, offset: lo.offset, scale: lo.scale, draw_scale: lo.draw_scale });
                }
                return synthesize(e, lo, hi, flow, t, &s, preps.as_ref().map(|(x, y)| (&**x, &**y)));
            }
        },
    };
    match shown {
        Some(buf) => upload(e, &buf),
        None => Some(b),
    }
}

fn upload(e: &mut Enc, buf: &Buf) -> Option<GBuf> {
    let img = e.g.upload_image(&buf.img)?;
    Some(GBuf { img, offset: buf.offset, scale: buf.scale, draw_scale: buf.draw_scale })
}

fn mode_of(s: &Settings) -> Mode {
    if s.interp == Interp::MotionWeighted { Mode::MotionWeighted } else { Mode::CelSynth }
}

/// The in-between `t` of `lo` → `hi` along `flow` on the device; the CPU's synthesis when the GPU
/// can't (logged once).
fn synthesize(
    e: &mut Enc,
    lo: Buf,
    hi: Buf,
    flow: Arc<PairFlow>,
    t: f32,
    s: &Settings,
    preps: Option<(&effectcraft_flow::DrawingPrep, &effectcraft_flow::DrawingPrep)>,
) -> Option<GBuf> {
    let (w, h) = (lo.img.width, lo.img.height);
    let (offset, scale, draw_scale) = (lo.offset, lo.scale, lo.draw_scale);
    let made = (|| -> Result<wgpu::Buffer, String> {
        let p = synth::synth_pipes(e.g)?;
        let owner: Arc<dyn std::any::Any + Send + Sync> = flow.clone();
        let pair = synth::resident(e.g, &p, &lo.img, &hi.img, &flow.field, &owner)?;
        // Cel Synth's Line Layer and Palette Snap.
        let look = synth::Look { line_layer: s.line_layer, palette_snap: s.palette_snap };
        let src = synth::CelSrc { preps, imgs: Some((&lo.img, &hi.img)), field: &flow.field };
        synth::run_look(e.g, &p, &pair, t, mode_of(s), s.hold_below, look, Some(&src))
    })();
    match made {
        Ok(data) => {
            let out = e.scratch(w, h);
            let mut p = Params::default();
            p.u[0] = [w, h, 0, 0];
            let src = e.zeros(1, 1);
            e.pixels("fr_store", &p, &src, None, &out, Some(&data));
            GPU_SYNTHS.fetch_add(1, Ordering::SeqCst);
            Some(GBuf { img: out, offset, scale, draw_scale })
        }
        Err(why) => {
            note_fallback(&why);
            let img = classic::synthesize_with(&lo.img, &hi.img, &flow.field, t, s, preps);
            upload(e, &Buf { img, offset, scale, draw_scale })
        }
    }
}

fn note_fallback(why: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        log::warn!("gpu: Flow Retime synthesises on the CPU: {why}");
    } else {
        log::debug!("gpu: Flow Retime synthesises on the CPU: {why}");
    }
}

/// The GPU estimator the desktop app registers with `flow_lib::set_estimator`:
/// Good fields on its device (`super::estimate_on`), the CPU's when a kernel is unavailable.
///
/// It keeps its buffers between pairs (`super::resident::Keep`: the pool and the
/// last two frames' pyramids; dropped by [`GpuEstimator::release`], a device loss or a failed
/// pair) and takes a seed made ahead (`flow_lib::Estimator::seed`). Two threads asking at once:
/// the second runs without the kept buffers rather than wait.
pub struct GpuEstimator {
    pub(crate) gpu: crate::Gpu,
    inner: std::sync::Arc<Inner>,
}

/// A request this long ago is the last one: the kept buffers go.
pub const IDLE_RELEASE: std::time::Duration = std::time::Duration::from_secs(60);

/// What the estimator keeps (shared with the idle watcher, which holds it weakly).
struct Inner {
    keep: std::sync::Mutex<super::resident::Keep>,
    /// A release asked for while a pair held the kept buffers: the pair drops
    /// them when it ends (the UI thread doesn't wait for it).
    released: std::sync::atomic::AtomicBool,
    idle: std::sync::Mutex<Idle>,
    /// The kept bytes when the last pair ended (or a release cleared them):
    /// what [`GpuEstimator::kept_bytes_now`] reports while a pair holds `keep`.
    held: std::sync::atomic::AtomicU64,
}

/// When the last request ended, and whether a watcher is waiting for the
/// [`IDLE_RELEASE`] to pass.
#[derive(Default)]
struct Idle {
    last: Option<std::time::Instant>,
    watching: bool,
}

impl Inner {
    /// Never waits: while a pair holds the kept buffers, that pair drops them when it ends.
    fn forget(&self) {
        use std::sync::atomic::Ordering::SeqCst;
        let now = |e: &Inner| match e.keep.try_lock() {
            Ok(mut k) => {
                k.clear();
                e.held.store(0, SeqCst);
                true
            }
            Err(std::sync::TryLockError::Poisoned(p)) => {
                p.into_inner().clear();
                e.held.store(0, SeqCst);
                true
            }
            Err(std::sync::TryLockError::WouldBlock) => false,
        };
        if now(self) {
            return;
        }
        self.released.store(true, SeqCst);
        // The pair may have ended meanwhile (before it looked at the flag): drop them here.
        if now(self) {
            self.released.store(false, SeqCst);
        }
    }

    /// A request ended at `now`. Whether the caller has to start the idle watcher.
    fn touch(&self, now: std::time::Instant) -> bool {
        let mut i = self.idle.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        i.last = Some(now);
        !std::mem::replace(&mut i.watching, true)
    }

    /// The watcher's step at `now`: `Ok(wait)` — not idle long enough yet; `Err(())` — the watcher
    /// is done (the buffers were released if the last request was [`IDLE_RELEASE`] ago).
    fn idle_step(&self, now: std::time::Instant) -> Result<std::time::Duration, ()> {
        let mut i = self.idle.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(last) = i.last else {
            i.watching = false;
            return Err(());
        };
        let left = IDLE_RELEASE.saturating_sub(now.saturating_duration_since(last));
        if !left.is_zero() {
            return Ok(left);
        }
        i.last = None;
        i.watching = false;
        drop(i);
        self.forget();
        Err(())
    }
}

/// A thread that sleeps (no polling) until the estimator has been idle
/// for [`IDLE_RELEASE`], releases its buffers and ends; it also ends when the estimator is gone.
fn watch_idle(inner: &std::sync::Arc<Inner>) {
    let weak = std::sync::Arc::downgrade(inner);
    let started = std::thread::Builder::new().name("flow-idle".into()).spawn(move || {
        let mut wait = IDLE_RELEASE;
        loop {
            std::thread::sleep(wait);
            let Some(inner) = weak.upgrade() else { return };
            match inner.idle_step(std::time::Instant::now()) {
                Ok(left) => wait = left,
                Err(()) => return,
            }
        }
    });
    if started.is_err() {
        // No watcher: the next request tries again.
        inner.idle.lock().unwrap_or_else(std::sync::PoisonError::into_inner).watching = false;
    }
}

impl GpuEstimator {
    pub fn new(gpu: &crate::Gpu) -> GpuEstimator {
        GpuEstimator {
            gpu: gpu.clone(),
            inner: std::sync::Arc::new(Inner { keep: Default::default(), released: Default::default(), idle: Default::default(), held: Default::default() }),
        }
    }

    /// The Good field of `a`, `b` with the kept buffers and `seed` (made ahead from
    /// the same frames; `None`: made here), every stage timed when `profile` (the bench).
    pub fn estimate(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        seed: Option<effectcraft_flow::Seed>,
        profile: bool,
    ) -> Result<super::FlowResult, effectcraft_flow::FlowError> {
        self.estimate_guided(a, b, seed, profile, None)
    }

    /// [`GpuEstimator::estimate`] honouring `guides` (`flow::guides`, on the
    /// frames' grid: they are working size; `None`: exactly [`GpuEstimator::estimate`]).
    pub fn estimate_guided(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        seed: Option<effectcraft_flow::Seed>,
        profile: bool,
        guides: Option<&effectcraft_flow::Guides>,
    ) -> Result<super::FlowResult, effectcraft_flow::FlowError> {
        self.estimate_opts(a, b, &effectcraft_flow::FlowOpts::good(), seed, profile, guides)
    }

    /// [`GpuEstimator::estimate_guided`] with `opts` (Tracking Prep's structure
    /// channels, `FlowOpts::prepped`; options the kernels don't take compute on the CPU).
    pub fn estimate_opts(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        opts: &effectcraft_flow::FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        profile: bool,
        guides: Option<&effectcraft_flow::Guides>,
    ) -> Result<super::FlowResult, effectcraft_flow::FlowError> {
        self.estimate_anchored(a, b, opts, seed, profile, guides, None)
    }

    /// [`GpuEstimator::estimate_opts`] with the segment anchors' field made ahead
    /// (matching on: `flow::anchors_of` of cached cels; `None`: made here).
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_anchored(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        opts: &effectcraft_flow::FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        profile: bool,
        guides: Option<&effectcraft_flow::Guides>,
        anchors: Option<&effectcraft_flow::FlowField>,
    ) -> Result<super::FlowResult, effectcraft_flow::FlowError> {
        let opts = *opts;
        let seed = if seed.is_none() && super::unsupported(&opts).is_none() { Some(effectcraft_flow::seed(a, b, &opts)) } else { seed };
        let with_keep = |k: &mut super::resident::Keep, seed| {
            let released = || self.inner.released.swap(false, std::sync::atomic::Ordering::SeqCst);
            if released() {
                k.clear();
            }
            let r = super::estimate_with(&self.gpu.ctx, a, b, &opts, super::With { seed, keep: Some(&mut *k), profile, guides, anchors });
            if released() {
                k.clear();
            }
            self.inner.held.store(k.bytes(), std::sync::atomic::Ordering::SeqCst);
            r
        };
        let r = match self.inner.keep.lock() {
            Ok(mut k) => with_keep(&mut k, seed),
            Err(p) => {
                let mut k = p.into_inner();
                k.clear();
                with_keep(&mut k, seed)
            }
        };
        // Idle for a minute: the kept buffers go.
        if self.inner.touch(std::time::Instant::now()) {
            watch_idle(&self.inner);
        }
        r
    }

    /// Forget the kept pyramids and buffers (Purge, Free GPU Memory, a project
    /// closing, a VRAM limit change, the idle timeout; the bench times new pairs with it).
    /// Never waits: while a pair holds them, that pair drops them when it ends.
    pub fn forget(&self) {
        self.inner.forget();
    }

    /// The idle watcher's step at `now` (tests inject the clock): whether
    /// the buffers were released because the last request is [`IDLE_RELEASE`] old.
    #[cfg(test)]
    pub(crate) fn release_if_idle(&self, now: std::time::Instant) -> bool {
        self.inner.idle_step(now).is_err()
    }

    /// A request ended at `at` (tests).
    #[cfg(test)]
    pub(crate) fn touched(&self, at: std::time::Instant) {
        self.inner.touch(at);
    }

    /// Forget the kept pyramids only (their buffers go to the pool): the next pair
    /// is new in both frames (the bench's new pair).
    pub fn forget_frames(&self) {
        self.inner.keep.lock().unwrap_or_else(std::sync::PoisonError::into_inner).forget_frames();
    }

    /// The kept buffers, as a running pair holds them (tests).
    #[cfg(test)]
    pub(crate) fn hold(&self) -> std::sync::MutexGuard<'_, super::resident::Keep> {
        self.inner.keep.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Buffers the pool has created and frames whose pyramid is kept (tests).
    #[cfg(test)]
    pub(crate) fn kept(&self) -> (usize, usize) {
        let k = self.inner.keep.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (k.pool.created, k.frames())
    }

    /// Bytes kept on the device now.
    pub fn resident_bytes(&self) -> u64 {
        self.inner.keep.lock().unwrap_or_else(std::sync::PoisonError::into_inner).bytes()
    }

    /// [`GpuEstimator::resident_bytes`] without waiting: while a pair holds
    /// the kept buffers, what they were when the last pair ended (the Hardware Allowance reads it
    /// on the UI thread, `hardware::apply`).
    pub fn kept_bytes_now(&self) -> u64 {
        match self.inner.keep.try_lock() {
            Ok(k) => k.bytes(),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().bytes(),
            Err(std::sync::TryLockError::WouldBlock) => self.inner.held.load(std::sync::atomic::Ordering::SeqCst),
        }
    }
}

fn backend_of(b: super::Backend) -> flow_lib::Backend {
    match b {
        super::Backend::Gpu => flow_lib::Backend::Gpu,
        super::Backend::Cpu => flow_lib::Backend::Cpu,
    }
}

impl flow_lib::Estimator for GpuEstimator {
    fn backend(&self) -> flow_lib::Backend {
        backend_of(super::backend_for(&self.gpu.ctx, &effectcraft_flow::FlowOpts::good()))
    }
    fn good(&self, a: &effectcraft_raster::Image, b: &effectcraft_raster::Image) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        self.good_seeded(a, b, None)
    }
    fn seed(&self, a: &effectcraft_raster::Image, b: &effectcraft_raster::Image) -> Option<effectcraft_flow::Seed> {
        Some(effectcraft_flow::seed(a, b, &effectcraft_flow::FlowOpts::good()))
    }
    fn good_seeded(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        seed: Option<effectcraft_flow::Seed>,
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        let r = self.estimate(a, b, seed, false).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    fn release(&self) {
        self.forget();
    }
    // The kept pool and pyramids plus the compositor's resident pairs on this device.
    fn held_bytes(&self) -> u64 {
        self.kept_bytes_now().saturating_add(super::synth::resident_bytes(&self.gpu.ctx)) // Never waits
    }
    // Tracking Prep's fields on the device too (any options the kernels take,
    // `super::unsupported`; others: the CPU's, as the trait's defaults compute them).
    fn backend_with(&self, opts: &effectcraft_flow::FlowOpts) -> flow_lib::Backend {
        backend_of(super::backend_for(&self.gpu.ctx, opts))
    }
    fn good_with(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        opts: &effectcraft_flow::FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        if super::unsupported(opts).is_some() {
            return effectcraft_flow::estimate_seeded(a, b, opts, seed).ok().map(|f| (f, flow_lib::Backend::Cpu));
        }
        let r = self.estimate_opts(a, b, opts, seed, false, None).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    fn seed_with(&self, a: &effectcraft_raster::Image, b: &effectcraft_raster::Image, opts: &effectcraft_flow::FlowOpts) -> Option<effectcraft_flow::Seed> {
        Some(effectcraft_flow::seed(a, b, opts))
    }
    // Segment Anchors' fields on the device (the anchor field a hint of DIS).
    fn good_anchored(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        opts: &effectcraft_flow::FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        anchors: Option<&effectcraft_flow::FlowField>,
        guides: &effectcraft_flow::Guides,
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        if super::unsupported(opts).is_some() {
            return effectcraft_flow::estimate_guided(a, b, opts, seed, anchors, guides).ok().map(|f| (f, flow_lib::Backend::Cpu));
        }
        let r = self.estimate_anchored(a, b, opts, seed, false, Some(guides), anchors).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    // Guided Good fields on the device (other options: the CPU's); and
    // Tracking Prep's.
    fn backend_guided(&self, opts: &effectcraft_flow::FlowOpts) -> flow_lib::Backend {
        self.backend_with(opts)
    }
    fn good_guided(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        opts: &effectcraft_flow::FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        guides: &effectcraft_flow::Guides,
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        if super::unsupported(opts).is_some() {
            return effectcraft_flow::estimate_guided(a, b, opts, seed, None, guides).ok().map(|f| (f, flow_lib::Backend::Cpu));
        }
        let r = self.estimate_opts(a, b, opts, seed, false, Some(guides)).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    // Quality ▸ Best's fusion on the device.
    fn fuse_backend(&self) -> flow_lib::Backend {
        if super::fuse::available(&self.gpu.ctx, &effectcraft_flow::FuseOpts::best()) { flow_lib::Backend::Gpu } else { flow_lib::Backend::Cpu }
    }
    fn fuse(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        candidates: &[effectcraft_flow::Candidate],
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        let r = super::fuse::fuse(&self.gpu.ctx, a, b, candidates, &effectcraft_flow::FuseOpts::best()).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    // Any fusion options the kernels take (Tracking Prep ▸ Lines: the line term).
    fn fuse_backend_with(&self, opts: &effectcraft_flow::FuseOpts) -> flow_lib::Backend {
        if super::fuse::available(&self.gpu.ctx, opts) { flow_lib::Backend::Gpu } else { flow_lib::Backend::Cpu }
    }
    fn fuse_with(
        &self,
        a: &effectcraft_raster::Image,
        b: &effectcraft_raster::Image,
        candidates: &[effectcraft_flow::Candidate],
        opts: &effectcraft_flow::FuseOpts,
    ) -> Option<(effectcraft_flow::FlowField, flow_lib::Backend)> {
        let r = super::fuse::fuse(&self.gpu.ctx, a, b, candidates, opts).ok()?;
        Some((r.field, backend_of(r.backend)))
    }
    // Vector motion blur on the device (a failure: the CPU's, the same pixels within
    // 1/255).
    fn vblur(&self, img: &effectcraft_raster::Image, m: &effectcraft_flow::Motion, o: &effectcraft_flow::VblurOpts) -> effectcraft_raster::Image {
        match super::vblur::vblur(&self.gpu.ctx, img, m, o) {
            Ok(out) => out,
            Err(why) => {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    log::warn!("gpu: motion blur runs on the CPU: {why}");
                }
                effectcraft_flow::vblur(img, m, o)
            }
        }
    }
}
