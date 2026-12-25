//! The streaming export pipeline. Frames render in a moving window instead of
//! fixed batches, and the export thread encodes each one the moment the next in order exists,
//! so one slow frame (a cut's seek, a crossfade, an AI in-between) no longer holds up the
//! frames after it, and progress, cancel and the estimate move every frame.
//!
//! Worker threads take the next frame index while fewer than `window` frames are taken but not
//! yet consumed, render it (at most `cap` renders at once: the GPU's frames in flight,
//! or the AI in-betweens', see [`Cx::render_cap`]), turn it into the writer's pixels outside
//! the cap, and put it in a reorder buffer. The calling thread takes frame `k` from the buffer
//! as soon as it is there and hands it to `consume` (encode, mux, audio, progress), strictly in
//! order. `consume` returning an error (a cancel too) stops the workers after their current
//! frame; a frame that panics fails the export with "a frame failed to render".
//!
//! The serial path ([`Cx::frames`] in batches, the next batch rendered by
//! [`Cx::frames_while`]) stays for deferred GPU readbacks and `set_render_overlap(false)`, and
//! `consume` sees the same frames in the same order either way, so the files are identical.

use std::collections::BTreeMap;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use effectcraft_project::Comp;
use effectcraft_project::render_queue::ResizeQuality;
use effectcraft_raster::Image;
use effectcraft_render::frame_budget::{FrameBudget, Permit};
use web_time::Instant;

use crate::timings::{Clock, Stage};
use crate::{Cx, ExportError, Result};

/// A waiting thread looks again after this long without a wake-up (a safety net: every change
/// that lets a waiter go on wakes it).
const RECHECK: Duration = Duration::from_millis(100);

/// The pipeline's shape: worker threads, frames taken but not yet consumed, renders at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub workers: usize,
    pub window: usize,
    pub cap: Option<usize>,
    /// The in-flight frame budget the renders count against (`None`: none).
    pub budget: Option<Budget>,
}

/// A stream's renders count `bytes` each against `ledger`
/// ([`effectcraft_render::frame_budget`]): a worker whose render doesn't fit waits (the floor:
/// one render of the export always may), and looks again every [`RECHECK`] for room another
/// consumer (the preview) freed.
/// A finished frame then keeps `converted` bytes until the encoder is done with it.
/// The floor needs nothing else of the stream to hold memory but the frame at the encoder
/// ([`State::holding`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    pub ledger: &'static FrameBudget,
    pub bytes: u64,
    pub converted: u64,
}

impl PartialEq for Budget {
    fn eq(&self, o: &Budget) -> bool {
        std::ptr::eq(self.ledger, o.ledger) && self.bytes == o.bytes && self.converted == o.converted
    }
}

impl Eq for Budget {}

impl Shape {
    /// `threads` workers, a window of twice as many frames, at most `cap` renders at once.
    pub(crate) fn new(threads: usize, cap: Option<usize>) -> Shape {
        let workers = threads.max(1);
        Shape { workers, window: workers.saturating_mul(2), cap: cap.map(|c| c.max(1)), budget: None }
    }

    /// Renders of `render_bytes` each count against `ledger`, and the window holds
    /// what its room keeps after the renders it allows: the converted frames waiting for the
    /// encoder (`converted_bytes` each: 133 MB at 8K 8-bit, 32 of them 4.2 GB) as long as they
    /// fit, between `workers` (every worker can hold a frame) and the usual `2 × workers`.
    /// This only sizes the window: the frames waiting hold permits, so a limit that
    /// falls later, or a preview beside the export, holds new renders back as well.
    pub(crate) fn within(self, ledger: &'static FrameBudget, render_bytes: u64, converted_bytes: u64) -> Shape {
        let limit = ledger.limit();
        let renders = usize::try_from(limit / render_bytes.max(1)).unwrap_or(usize::MAX).clamp(1, self.workers);
        let left = limit.saturating_sub(render_bytes.saturating_mul(renders as u64));
        let waiting = usize::try_from(left / converted_bytes.max(1)).unwrap_or(usize::MAX);
        let window = renders.saturating_add(waiting).clamp(self.workers, self.window.max(self.workers));
        Shape { window, budget: Some(Budget { ledger, bytes: render_bytes, converted: converted_bytes }), ..self }
    }

    /// The shape for 16-bit frames (twice an 8-bit frame's memory): a window of
    /// at most `workers + 2` frames instead of `2 × workers`.
    pub(crate) fn deep(self) -> Shape {
        Shape { window: self.window.min(self.workers.saturating_add(2)), ..self }
    }
}

/// Test instrumentation: a worker that woke from a timed-out wait and found work it could have
/// taken missed a wake-up (always 0 when every change notifies).
#[derive(Default)]
pub(crate) struct Probe {
    pub missed_wakeups: AtomicUsize,
}

struct State<T> {
    /// The next frame index a worker takes.
    next: u64,
    /// Frames before this one are consumed.
    emitted: u64,
    /// Finished frames waiting for their turn. each with its converted bytes' permit.
    ready: BTreeMap<u64, (T, Option<Permit>)>,
    /// Frame `emitted` is at the encoder.
    encoding: bool,
    /// Renders in progress (against the cap).
    rendering: usize,
    /// Workers still running.
    alive: usize,
    /// No more frames are taken (the end, an error or a cancel).
    stop: bool,
    /// A frame panicked.
    failed: bool,
}

struct Shared<T> {
    st: Mutex<State<T>>,
    /// Workers wait here for room in the window or a render slot.
    work: Condvar,
    /// The consumer waits here for its next frame.
    ready: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T> State<T> {
    /// Whether a worker may take frame `next` now.
    fn can_take(&self, end: u64, shape: Shape) -> bool {
        !self.stop && self.next < end && self.next - self.emitted < shape.window as u64 && shape.cap.is_none_or(|c| self.rendering < c)
    }

    /// Frames of this stream holding budget, the one at the encoder aside: the
    /// floor. Zero means the next render is the frame the encoder needs next (taken in order), so
    /// a worker waiting for room always has a frame ahead of it that will drain, and with none
    /// ahead it goes: nothing strands, and renders and the encoder still overlap.
    fn holding(&self) -> usize {
        let taken = self.next.saturating_sub(self.emitted).saturating_sub(u64::from(self.encoding));
        usize::try_from(taken).unwrap_or(usize::MAX)
    }
}

/// Admit the next render to the shape's budget (always without one), its permit
/// into `permit`, with `holding` frames of this stream holding budget (the floor at 0).
fn admit(shape: Shape, holding: usize, permit: &mut Option<Permit>) -> bool {
    let Some(b) = shape.budget else { return true };
    *permit = b.ledger.try_admit(b.bytes, holding);
    permit.is_some()
}

/// Counts a worker out when it leaves (normally or not), so the consumer never waits for a
/// frame no worker is left to make.
struct Alive<'a, T>(&'a Shared<T>);

impl<T> Drop for Alive<'_, T> {
    fn drop(&mut self) {
        let mut st = lock(&self.0.st);
        st.alive = st.alive.saturating_sub(1);
        drop(st);
        self.0.ready.notify_all();
    }
}

/// Frames `ks` through the pipeline: `render(k)` (capped), `map(k, rendered)` on the workers,
/// `consume(k, mapped)` on this thread in `ks` order. Returns `consume`'s first error, or
/// `ExportError::Encode("a frame failed to render")` when a frame panicked.
pub(crate) fn run_stream<I, T: Send>(
    ks: Range<u64>,
    shape: Shape,
    render: impl Fn(u64) -> I + Sync,
    map: impl Fn(u64, I) -> T + Sync,
    mut consume: impl FnMut(u64, T) -> Result<()>,
    clock: Option<&Clock>,
    probe: Option<&Probe>,
) -> Result<()> {
    if ks.is_empty() {
        return Ok(());
    }
    let sh = Shared {
        st: Mutex::new(State {
            next: ks.start,
            emitted: ks.start,
            ready: BTreeMap::new(),
            encoding: false,
            rendering: 0,
            alive: 0,
            stop: false,
            failed: false,
        }),
        work: Condvar::new(),
        ready: Condvar::new(),
    };
    let frames = usize::try_from(ks.end - ks.start).unwrap_or(usize::MAX);
    let workers = shape.workers.clamp(1, frames.max(1));
    let (render, map) = (&render, &map);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut spawn_error = None;
        for i in 0..workers {
            lock(&sh.st).alive += 1;
            let sh = &sh;
            let end = ks.end;
            match std::thread::Builder::new().name(format!("ec-stream-{i}")).spawn_scoped(s, move || worker(sh, end, shape, render, map, clock, probe)) {
                Ok(h) => handles.push(h),
                Err(e) => {
                    let mut st = lock(&sh.st);
                    st.alive = st.alive.saturating_sub(1);
                    spawn_error = Some(e.to_string());
                    break;
                }
            }
        }
        let result = if handles.is_empty() {
            Err(ExportError::Encode(format!("render thread: {}", spawn_error.unwrap_or_default())))
        } else {
            consume_in_order(&sh, ks.clone(), &mut consume, clock)
        };
        lock(&sh.st).stop = true;
        sh.work.notify_all();
        // Joined here, so a worker's panic (caught per frame already) is never re-raised by the
        // scope.
        let mut panicked = false;
        for h in handles {
            panicked |= h.join().is_err();
        }
        match result {
            Err(e) => Err(e),
            Ok(()) if panicked => Err(ExportError::Encode("a frame failed to render".into())),
            Ok(()) => Ok(()),
        }
    })
}

fn worker<I, T>(
    sh: &Shared<T>,
    end: u64,
    shape: Shape,
    render: &(impl Fn(u64) -> I + Sync),
    map: &(impl Fn(u64, I) -> T + Sync),
    clock: Option<&Clock>,
    probe: Option<&Probe>,
) {
    let _alive = Alive(sh);
    let mut st = lock(&sh.st);
    loop {
        // Take the next frame when the window and the render cap allow.
        let wait0 = Instant::now();
        let mut waited = false;
        let mut permit = None; // And when the frame budget has room
        while !st.can_take(end, shape) || !admit(shape, st.holding(), &mut permit) {
            if st.stop || st.next >= end {
                if waited && let Some(c) = clock {
                    c.add(Stage::RenderIdle, wait0.elapsed().as_secs_f64());
                }
                return;
            }
            let (g, timeout) = sh.work.wait_timeout(st, RECHECK).unwrap_or_else(|e| e.into_inner());
            st = g;
            waited = true;
            if timeout.timed_out()
                && st.can_take(end, shape)
                && let Some(p) = probe
            {
                p.missed_wakeups.fetch_add(1, Ordering::Relaxed);
            }
        }
        if waited && let Some(c) = clock {
            c.add(Stage::RenderIdle, wait0.elapsed().as_secs_f64());
        }
        let k = st.next;
        st.next += 1;
        st.rendering += 1;
        drop(st);
        let rendered = catch_unwind(AssertUnwindSafe(|| render(k)));
        // The render slot is free again before the frame is mapped (the cap is for renders).
        st = lock(&sh.st);
        st.rendering = st.rendering.saturating_sub(1);
        drop(st);
        sh.work.notify_all();
        let mapped = rendered.and_then(|img| catch_unwind(AssertUnwindSafe(|| map(k, img))));
        // The frame keeps only its converted bytes from here to the encoder's end
        // (its canvas is alive until the mapping is done; a panicked frame's permit goes below).
        if let (Some(p), Some(b)) = (permit.as_mut(), shape.budget) {
            p.shrink(b.converted);
        }
        st = lock(&sh.st);
        match mapped {
            Ok(t) => {
                st.ready.insert(k, (t, permit));
                sh.ready.notify_all();
                if shape.budget.is_some() {
                    sh.work.notify_all(); // Room freed
                }
            }
            Err(p) => {
                let why = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
                log::error!(target: "effectcraft_export", "frame {k} failed to render: {why}");
                st.failed = true;
                st.stop = true;
                drop(st);
                sh.ready.notify_all();
                sh.work.notify_all();
                return;
            }
        }
    }
}

/// A caught panic's message (empty when it isn't text).
fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default()
}

fn consume_in_order<T>(sh: &Shared<T>, ks: Range<u64>, consume: &mut impl FnMut(u64, T) -> Result<()>, clock: Option<&Clock>) -> Result<()> {
    for k in ks {
        let wait0 = Instant::now();
        let mut st = lock(&sh.st);
        let (item, permit) = loop {
            if let Some(t) = st.ready.remove(&k) {
                break t;
            }
            if st.failed {
                return Err(ExportError::Encode("a frame failed to render".into()));
            }
            if st.alive == 0 {
                return Err(ExportError::Encode(format!("frame {k} was not rendered (the render threads stopped)")));
            }
            st = sh.ready.wait_timeout(st, RECHECK).unwrap_or_else(|e| e.into_inner()).0;
        };
        // A worker at the floor goes on beside the encoder.
        st.encoding = true;
        let floor = st.holding() == 0;
        drop(st);
        if floor {
            sh.work.notify_all();
        }
        if let Some(c) = clock {
            c.add(Stage::EncoderIdle, wait0.elapsed().as_secs_f64());
        }
        // A panicking encoder / muxer fails the export like a panicking frame:
        // unwinding past here would leave `stop` unset, the window full and the scope waiting
        // forever for the workers.
        let r = catch_unwind(AssertUnwindSafe(|| consume(k, item))).unwrap_or_else(|p| {
            log::error!(target: "effectcraft_export", "frame {k} failed to encode: {}", panic_text(p.as_ref()));
            Err(ExportError::Encode("a frame failed to encode".into()))
        });
        drop(permit); // The encoder has the frame: its bytes go back
        let mut st = lock(&sh.st);
        st.emitted = k + 1;
        st.encoding = false;
        st.stop |= r.is_err();
        drop(st);
        sh.work.notify_all();
        r?;
    }
    Ok(())
}

/// Worker threads for the streaming pipeline set by [`set_stream_workers`] (0: the default).
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Worker threads (and so the window: twice as many frames) of the streaming pipeline; 0 goes
/// back to the default (the export render pool's threads). Process-wide; tests and the
/// regression suite export with other pipeline shapes, which must give the same files.
#[doc(hidden)]
pub fn set_stream_workers(n: usize) {
    WORKERS.store(n, Ordering::Relaxed);
}

/// Default worker threads at most, as `batch_size()`: the window then holds at most 32 finished
/// frames, what the overlapped 16-frame batches held (a frame's own work still spreads over the
/// whole render pool).
const MAX_WORKERS: usize = 16;

/// Threads the streaming pipeline renders on: the export render pool's, or the global pool's
/// (at most [`MAX_WORKERS`]), or what [`set_stream_workers`] set.
pub(crate) fn render_threads() -> usize {
    let n = WORKERS.load(Ordering::Relaxed);
    if n > 0 {
        return n;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(p) = crate::pipeline::render_pool() {
        return p.current_num_threads().min(MAX_WORKERS);
    }
    rayon::current_num_threads().min(MAX_WORKERS)
}

/// The most pixels `Cx::crop_resize` holds at once besides the frame it is given:
/// what its Crop makes (0 without one) and what its Resize makes from that. Padded, this can be
/// far more than the comp and the output.
/// Each buffer once, no `FACTOR`: they are plain copies, no layer or effect
/// runs here, and the render's own buffers are gone by now.
pub(crate) fn crop_resize_pixels(job: &crate::Job, comp: &Comp) -> u64 {
    let om = job.output;
    let (w, h) = job.settings.output_size(comp);
    let scale = job.settings.output_scale();
    let (t, l, b, r) = om.crop.edges(w, h, scale);
    let side = |n: u32, a: i32, z: i32| (i64::from(n) - i64::from(a) - i64::from(z)).clamp(1, i64::from(u32::MAX)) as u32;
    let area = |a: u32, b: u32| u64::from(a).saturating_mul(u64::from(b));
    let (sw, sh, cropped) = if (t, l, b, r) == (0, 0, 0, 0) {
        (w, h, 0)
    } else {
        let (sw, sh) = (side(w, l, r), side(h, t, b));
        (sw, sh, area(sw, sh))
    };
    if !om.resize.enabled {
        return cropped;
    }
    let (rw, rh) = om.frame_size(w, h, scale); // As `crop_resize` asks: of the uncropped frame
    if (rw, rh) == (sw, sh) {
        return cropped;
    }
    let out = area(rw, rh);
    // `warp::resample` below half the size: its pre-filter's halvings (a quarter of the source and
    // the next one at once, so below a third).
    let levels = |to: u64| if to.saturating_mul(4) < area(sw, sh) { area(sw, sh) / 3 } else { 0 };
    let resize = match om.resize.quality {
        ResizeQuality::Low => levels(out).saturating_add(out),
        // `bicubic` shrinking a lot goes through a frame of twice the size: that frame beside the
        // pre-filter, then beside the result.
        ResizeQuality::High if u64::from(sw) > u64::from(rw) * 2 && u64::from(sh) > u64::from(rh) * 2 => {
            let halfway = out.saturating_mul(4);
            halfway.saturating_add(levels(halfway).max(out))
        }
        ResizeQuality::High => out,
    };
    cropped.saturating_add(resize)
}

impl Cx<'_> {
    /// The in-flight frame budget this export counts against: the job's
    /// (`JobOptions::frame_budget`, tests), else the process's.
    pub(crate) fn frame_ledger(&self) -> &'static FrameBudget {
        self.job.options.frame_budget.unwrap_or_else(effectcraft_render::frame_budget::global)
    }

    /// The estimated memory of one of `comp`'s frames rendering: at the job's
    /// resolution, and the AI upscale output's size when it has one.
    /// Or the Output Module's size when its Resize (or a padding Crop) makes
    /// the frame bigger: `Cx::frame` holds that canvas, and the converted pixels are that size. A
    /// shared render's frames stop before the Output Module.
    fn top_bytes(&self, comp: &Comp) -> u64 {
        use effectcraft_render::frame_budget::frame_bytes;
        let s = self.job.settings;
        let up = s.ai_upscale.as_ref().map_or(1.0, |u| f64::from(u.factor.max(1)));
        let rendered = frame_bytes(comp.width, comp.height, s.resolution.clamp(0.01, 4.0) * up);
        if matches!(self.fan, crate::fanout::Role::Render) {
            return rendered;
        }
        let (w, h) = self.job.output.output_size(comp, s);
        rendered.max(frame_bytes(w, h, 1.0))
    }

    /// [`Cx::top_bytes`], or a bigger precomp's estimate
    /// ([`effectcraft_render::frame_budget::nested_bytes`]; a walk per batch at most, next to the
    /// frames' renders, so not cached).
    /// Or what `Cx::crop_resize` holds at its peak: the rendered frame (its parameter
    /// lives to the end of it) and [`crop_resize_pixels`], when a padding Crop makes that more. A max,
    /// not a sum: the render's own buffers are gone by then. Not in `top_bytes`: the converted
    /// pixels are the output's.
    pub(crate) fn frame_bytes(&self, comp: &Comp) -> u64 {
        use effectcraft_render::frame_budget::PIXEL_BYTES;
        let s = self.job.settings;
        let nested = effectcraft_render::frame_budget::nested_bytes(&self.project, self.job.comp, s.resolution.clamp(0.01, 4.0));
        let held = if matches!(self.fan, crate::fanout::Role::Render) {
            0
        } else {
            let (w, h) = s.output_size(comp);
            u64::from(w).saturating_mul(u64::from(h)).saturating_add(crop_resize_pixels(self.job, comp)).saturating_mul(PIXEL_BYTES)
        };
        self.top_bytes(comp).max(held).max(nested)
    }

    /// A converted frame's bytes (8-bit RGBA, or 16-bit when `deep`).
    /// The whole canvas for a shared render (its "converted" frame is the canvas,
    /// on its way to the feed); of the output's pixels, not a bigger precomp's.
    pub(crate) fn converted_bytes(&self, comp: &Comp, deep: bool) -> u64 {
        use effectcraft_render::frame_budget::{FACTOR, PIXEL_BYTES};
        let per_pixel = match (&self.fan, deep) {
            (crate::fanout::Role::Render, _) => PIXEL_BYTES,
            (_, true) => 8,
            (_, false) => 4,
        };
        (self.top_bytes(comp) / (PIXEL_BYTES * FACTOR)).saturating_mul(per_pixel)
    }

    /// Renders at once on the batch path (no admission there): what the budget's
    /// room holds at the start, when that is fewer than the pool's threads (`None`: no limit).
    pub(crate) fn budget_cap(&self, comp: &Comp) -> Option<usize> {
        let n = usize::try_from(self.frame_ledger().room() / self.frame_bytes(comp).max(1)).unwrap_or(usize::MAX).max(1);
        (n < rayon::current_num_threads()).then_some(n)
    }

    /// Output frames `ks` (in this order), each turned into `T` by `render` on the frame
    /// workers, handed to `consume` on this thread in order as soon as each exists (see the
    /// module docs). Serial batches ([`Cx::frames`] / [`Cx::frames_while`]) when readbacks are
    /// deferred or after `set_render_overlap(false)`; `consume` sees the same frames in the same
    /// order either way.
    /// `render` borrows the frame: its canvas then goes back to the canvas pool
    /// ([`effectcraft_render::canvas_pool::recycle_shared`]) for a later frame of the export.
    pub async fn stream<T: Send>(
        &self,
        comp: &Comp,
        ks: &[u64],
        render: impl Fn(u64, &Image) -> T + Sync + Send,
        consume: impl FnMut(u64, T) -> Result<()>,
    ) -> Result<()> {
        self.stream_deep(comp, ks, false, render, consume).await
    }

    /// [`Cx::stream`] whose frames are 16-bit when `deep`: the window is then
    /// [`Shape::deep`] (noted once in the timings line).
    pub(crate) async fn stream_deep<T: Send>(
        &self,
        comp: &Comp,
        ks: &[u64],
        deep: bool,
        render: impl Fn(u64, &Image) -> T + Sync + Send,
        consume: impl FnMut(u64, T) -> Result<()>,
    ) -> Result<()> {
        // Each frame's canvas is recycled once the writer has its pixels; the
        // export's kept canvases go when it ends.
        let recycled = |k: u64, img: Image| {
            let t = render(k, &img);
            effectcraft_render::canvas_pool::recycle_shared(img);
            t
        };
        // Released when the last export streaming at once ends, not each one's.
        let _hold = effectcraft_render::canvas_pool::SharedHold::new();
        self.stream_owned(comp, ks, deep, None, recycled, consume).await
    }

    /// [`Cx::stream_deep`] whose `render` takes the frame (the shared render of
    /// several Output Modules keeps it).
    /// With a `feed`, its frames count against the budget through the feed: they
    /// keep their permits after this stream is done with them, so its own floor can't know.
    pub(crate) async fn stream_owned<T: Send>(
        &self,
        comp: &Comp,
        ks: &[u64],
        deep: bool,
        feed: Option<&crate::fanout::Feed>,
        render: impl Fn(u64, Image) -> T + Sync + Send,
        mut consume: impl FnMut(u64, T) -> Result<()>,
    ) -> Result<()> {
        if ks.is_empty() {
            return Ok(());
        }
        let timed = |k: u64, img: Image| {
            let _t = self.clock.time(Stage::Pixels);
            render(k, img)
        };
        // An Output Module of a shared render takes its frames from the render.
        if let crate::fanout::Role::Module(feed, m) = &self.fan {
            return crate::fanout::stream_fed(self, feed, *m, ks, deep, &timed, &mut consume);
        }
        if self.deferred() || !crate::pipeline::overlap() || cfg!(target_arch = "wasm32") {
            return self.stream_batches(comp, ks, &timed, &mut consume).await;
        }
        // upstream's measured choice of compositor: a job that still has
        // to choose renders its first frames as the batches do (`Cx::par_frames` measures both
        // compositors on them), then streams the rest on the chosen one. (A shared render's
        // frames are admitted through its feed: it renders on the project's compositor.)
        let ks = match (self.choice(), feed) {
            (None, None) => {
                let (head, rest) = ks.split_at(ks.len().min(crate::pipeline::PROBE_PREFIX));
                for (k, t) in head.iter().copied().zip(self.par_frames(comp, head.to_vec(), &timed)) {
                    consume(k, t)?;
                }
                if rest.is_empty() {
                    return Ok(());
                }
                rest
            }
            _ => ks,
        };
        let shape = Shape::new(render_threads(), self.render_cap());
        // The renders count against the in-flight frame budget.
        let shape = if feed.is_some() { shape } else { shape.within(self.frame_ledger(), self.frame_bytes(comp), self.converted_bytes(comp, deep)) };
        let shape = if deep { shape.deep() } else { shape };
        self.clock.set_threads(shape.workers);
        if deep {
            self.clock.set_deep_window(shape.window);
        }
        // The pipeline runs over positions in `ks`.
        let at = |i: u64| usize::try_from(i).ok().and_then(|i| ks.get(i)).copied().unwrap_or(u64::MAX);
        // The next frames' movie frames are decoded ahead (`decode_ahead`).
        let planned = crate::decode_ahead::Planned::default();
        let frame = |i: u64| {
            let _stop = feed.map(crate::fanout::stop_on_panic);
            let k = at(i);
            // Room in the budget first. A render that stopped makes an empty frame in
            // this one's place: the feed refuses it.
            if let Some(f) = feed {
                let t0 = Instant::now();
                if !f.admit_render(k) {
                    return Image::new(0, 0);
                }
                self.clock.add(Stage::RenderIdle, t0.elapsed().as_secs_f64());
            }
            if let Some(next) = usize::try_from(i).ok().and_then(|i| ks.get(i..ks.len().min(i + 1 + crate::decode_ahead::AHEAD as usize))) {
                self.plan_ahead(comp, next, &planned);
            }
            // The frame's own parallel work runs on the export render pool, as the batches'
            // did: the encoder's (colour conversion, slices) stays on the global pool.
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(pool) = crate::pipeline::render_pool() {
                return pool.install(|| self.frame(comp, k));
            }
            self.frame(comp, k)
        };
        let r = run_stream(0..ks.len() as u64, shape, frame, |i, img| timed(at(i), img), |i, t| consume(at(i), t), Some(&self.clock), None);
        self.end_ahead(&planned);
        r
    }

    /// The serial path of [`Cx::stream`]: batches of [`crate::batch_size`] frames, the next one
    /// rendered by [`Cx::frames_while`] while this one is consumed (serial when readbacks are
    /// deferred or overlap is off), each frame consumed in order.
    async fn stream_batches<T: Send>(
        &self,
        comp: &Comp,
        ks: &[u64],
        f: &(impl Fn(u64, Image) -> T + Sync + Send),
        consume: &mut impl FnMut(u64, T) -> Result<()>,
    ) -> Result<()> {
        self.clock.set_threads(rayon::current_num_threads());
        let batch = usize::try_from(crate::batch_size()).unwrap_or(16).max(1);
        let mut batches = ks.chunks(batch);
        let mut cur_ks = batches.next().unwrap_or_default();
        let t0 = Instant::now();
        let mut cur = self.frames(comp, cur_ks.to_vec(), f).await;
        self.clock.add(Stage::EncoderIdle, t0.elapsed().as_secs_f64());
        loop {
            let next_ks = batches.next().unwrap_or_default();
            let t0 = Instant::now();
            let mut busy = 0.0;
            let (next, done) = self
                .frames_while(comp, next_ks.to_vec(), f, || -> Result<()> {
                    let w0 = Instant::now();
                    let r = cur_ks.iter().zip(cur).try_for_each(|(k, t)| consume(*k, t));
                    busy = w0.elapsed().as_secs_f64();
                    r
                })
                .await?;
            self.clock.add(Stage::EncoderIdle, (t0.elapsed().as_secs_f64() - busy).max(0.0));
            done?;
            if next_ks.is_empty() {
                return Ok(());
            }
            (cur, cur_ks) = (next, next_ks);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// A pseudo-random delay of 0–5 ms for frame `k`.
    fn jitter(k: u64) -> Duration {
        let h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) ^ 0xA5A5;
        Duration::from_micros(h % 5_000)
    }

    /// The most frames at once of a counter (`now` goes up and down).
    struct Peak {
        now: AtomicUsize,
        max: AtomicUsize,
    }
    impl Peak {
        fn new() -> Peak {
            Peak { now: AtomicUsize::new(0), max: AtomicUsize::new(0) }
        }
        fn up(&self) {
            let c = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.max.fetch_max(c, Ordering::SeqCst);
        }
        fn down(&self) {
            self.now.fetch_sub(1, Ordering::SeqCst);
        }
        fn max(&self) -> usize {
            self.max.load(Ordering::SeqCst)
        }
    }

    fn collect(n: u64, shape: Shape, render: impl Fn(u64) -> u64 + Sync) -> (Result<()>, Vec<u64>) {
        let mut seen = vec![];
        let r = run_stream(
            0..n,
            shape,
            render,
            |k, v| {
                assert_eq!(k, v, "frame {k} carried {v}");
                v * 10
            },
            |k, v| {
                assert_eq!(v, k * 10);
                seen.push(k);
                Ok(())
            },
            None,
            None,
        );
        (r, seen)
    }

    #[test]
    fn stream_emits_in_order_under_random_delays() {
        for shape in [Shape::new(8, None), Shape::new(3, None), Shape::new(1, None), Shape::new(8, Some(2))] {
            let (r, seen) = collect(120, shape, |k| {
                std::thread::sleep(jitter(k));
                k
            });
            assert!(r.is_ok(), "{shape:?}: {r:?}");
            assert_eq!(seen, (0..120).collect::<Vec<_>>(), "{shape:?}");
        }
        // No frames, and a range that doesn't start at 0.
        assert!(collect(0, Shape::new(4, None), |k| k).1.is_empty());
        let mut seen = vec![];
        run_stream(
            5..9,
            Shape::new(4, None),
            |k| k,
            |_, k| k,
            |k, v| {
                seen.push((k, v));
                Ok(())
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(seen, vec![(5, 5), (6, 6), (7, 7), (8, 8)]);
    }

    #[test]
    fn stream_stops_on_consume_error() {
        let shape = Shape::new(6, None);
        let last = AtomicU64::new(0);
        let mut seen = vec![];
        let r = run_stream(
            0..500,
            shape,
            |k| {
                last.fetch_max(k, Ordering::SeqCst);
                std::thread::sleep(jitter(k) / 4);
                k
            },
            |_, k| k,
            |k, _| {
                seen.push(k);
                if k == 10 { Err(ExportError::Cancelled) } else { Ok(()) }
            },
            None,
            None,
        );
        assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
        assert_eq!(seen, (0..=10).collect::<Vec<_>>(), "nothing is consumed after the error");
        let last = last.load(Ordering::SeqCst);
        assert!(last < 10 + shape.window as u64, "frame {last} rendered with a window of {}", shape.window);
    }

    #[test]
    fn stream_respects_the_window() {
        // A frame is alive from its render's start to the end of its consume.
        let shape = Shape::new(4, None);
        let alive = Peak::new();
        let r = run_stream(
            0..80,
            shape,
            |k| {
                alive.up();
                std::thread::sleep(jitter(k));
                k
            },
            |_, k| k,
            |k, _| {
                // A slow encoder: the workers run ahead until the window is full.
                if k % 7 == 0 {
                    std::thread::sleep(Duration::from_millis(15));
                }
                alive.down();
                Ok(())
            },
            None,
            None,
        );
        assert!(r.is_ok());
        assert!(alive.max() <= shape.window, "{} frames alive with a window of {}", alive.max(), shape.window);
        assert!(alive.max() > shape.workers, "the workers ran ahead of the encoder ({} alive)", alive.max());
    }

    /// 16-bit frames: the window holds at most `threads + 2` frames.
    #[test]
    fn deep_window_is_capped() {
        for (threads, cap) in [(1, None), (2, None), (4, None), (8, Some(1)), (16, None), (16, Some(2)), (64, None)] {
            let shape = Shape::new(threads, cap);
            let deep = shape.deep();
            assert!(deep.window <= threads + 2, "{threads} threads: a window of {}", deep.window);
            assert!(deep.window >= deep.workers, "every worker can still hold a frame");
            assert_eq!((deep.workers, deep.cap), (shape.workers, shape.cap));
            assert!(deep.window <= shape.window);
        }
        let shape = Shape::new(8, None).deep();
        let alive = Peak::new();
        let r = run_stream(
            0..80,
            shape,
            |k| {
                alive.up();
                std::thread::sleep(jitter(k));
                k
            },
            |_, k| k,
            |k, _| {
                if k % 7 == 0 {
                    std::thread::sleep(Duration::from_millis(15));
                }
                alive.down();
                Ok(())
            },
            None,
            None,
        );
        assert!(r.is_ok());
        assert!(alive.max() <= 10, "{} frames alive with a deep window of {}", alive.max(), shape.window);
    }

    #[test]
    fn capped_frames_keep_their_order() {
        for cap in [None, Some(1), Some(3), Some(7)] {
            let (r, seen) = collect(40, Shape::new(8, cap), |k| {
                std::thread::sleep(Duration::from_millis(1));
                k
            });
            assert!(r.is_ok());
            assert_eq!(seen, (0..40).collect::<Vec<_>>(), "cap {cap:?}");
        }
    }

    #[test]
    fn stream_respects_the_gpu_cap() {
        // Every GPU frame in flight holds its own working textures.
        for cap in [1, 2, 3] {
            let renders = Peak::new();
            let maps = Peak::new();
            let r = run_stream(
                0..30,
                Shape::new(8, Some(cap)),
                |k| {
                    renders.up();
                    std::thread::sleep(Duration::from_millis(2));
                    renders.down();
                    k
                },
                |k, _| {
                    // Turning frames into pixels is not capped with the render.
                    maps.up();
                    std::thread::sleep(Duration::from_millis(10));
                    maps.down();
                    k
                },
                |_, _| Ok(()),
                None,
                None,
            );
            assert!(r.is_ok());
            assert!(renders.max() <= cap, "cap {cap}: {} renders at once", renders.max());
            assert!(maps.max() > 1, "cap {cap}: the pixels were made one frame at a time");
        }
    }

    #[test]
    fn a_panicking_frame_fails_the_export_without_hanging() {
        for (shape, bad) in [(Shape::new(4, None), 5), (Shape::new(1, Some(1)), 0), (Shape::new(8, Some(2)), 39)] {
            let mut seen = vec![];
            let r = run_stream(
                0..40,
                shape,
                |k| {
                    if k == bad {
                        panic!("frame {k} broke");
                    }
                    k
                },
                |_, k| k,
                |k, _| {
                    seen.push(k);
                    Ok(())
                },
                None,
                None,
            );
            match r {
                Err(ExportError::Encode(m)) => assert_eq!(m, "a frame failed to render"),
                other => panic!("{shape:?}: {other:?}"),
            }
            assert!(seen.iter().all(|k| *k < bad), "frames after the failed one were consumed: {seen:?}");
        }
        // The same in the map step.
        let r = run_stream(0..10, Shape::new(3, None), |k| k, |k, _| if k == 4 { panic!("map") } else { k }, |_, _| Ok(()), None, None);
        assert!(matches!(r, Err(ExportError::Encode(_))));
    }

    /// A panicking encoder (in `consume`) used to unwind past the stop flag: the
    /// workers waited for room in the full window forever and the export hung.
    #[test]
    fn a_panicking_encoder_fails_the_export_without_hanging() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut seen = vec![];
            let r = run_stream(
                0..200,
                Shape::new(4, None),
                |k| k,
                |_, k| k,
                |k, _| {
                    if k == 3 {
                        panic!("encoder broke");
                    }
                    seen.push(k);
                    Ok(())
                },
                None,
                None,
            );
            let _ = tx.send((r, seen));
        });
        let (r, seen) = rx.recv_timeout(Duration::from_secs(60)).expect("the export hung after its encoder panicked");
        match r {
            Err(ExportError::Encode(m)) => assert_eq!(m, "a frame failed to encode"),
            other => panic!("{other:?}"),
        }
        assert_eq!(seen, vec![0, 1, 2], "nothing is consumed after the panic");
    }

    #[test]
    fn nested_parallelism_on_one_thread_does_not_deadlock() {
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut sums = vec![];
        let r = run_stream(
            0..12,
            Shape::new(3, Some(1)),
            |k| pool.install(|| (0..4u64).into_par_iter().map(|i| i + k).sum::<u64>()),
            |_, v| v,
            |_, v| {
                sums.push(v);
                Ok(())
            },
            None,
            None,
        );
        assert!(r.is_ok());
        assert_eq!(sums, (0..12).map(|k| 6 + 4 * k).collect::<Vec<_>>());
    }

    #[test]
    fn workers_never_sit_idle_while_the_window_has_room() {
        // D1's uneven frames: odd frames are slow. Every worker gets a frame at once, and no
        // worker misses a wake-up while the window has room.
        let shape = Shape::new(8, None);
        let busy = Peak::new();
        let probe = Probe::default();
        let clock = Clock::new(None);
        let r = run_stream(
            0..48,
            shape,
            |k| {
                busy.up();
                std::thread::sleep(Duration::from_millis(if k % 2 == 1 { 40 } else { 2 }));
                busy.down();
                k
            },
            |_, k| k,
            |_, _| Ok(()),
            Some(&clock),
            Some(&probe),
        );
        assert!(r.is_ok());
        assert_eq!(probe.missed_wakeups.load(Ordering::SeqCst), 0, "a worker waited while it could have rendered");
        assert_eq!(busy.max(), shape.workers, "not every worker rendered at once");
        let t = clock.snapshot();
        assert!(t.encoder_idle > 0.0 && t.render_idle >= 0.0, "{t:?}");
    }

    /// An accelerator that renders nothing (only whether frames are capped is checked).
    struct NoAccel;
    impl effectcraft_render::Accelerator for NoAccel {
        fn name(&self) -> String {
            "none".into()
        }
        fn comp_frame(&self, _r: &effectcraft_render::Renderer, _comp: effectcraft_project::ItemId, _t: effectcraft_time::Tick) -> Option<Image> {
            None
        }
        fn supports_effect(&self, _id: &str) -> bool {
            false
        }
        fn effects(&self, _chain: &[effectcraft_render::FxStep], _buf: &effectcraft_effects::Buf, _levels: Option<f32>) -> Option<effectcraft_effects::Buf> {
            None
        }
    }

    #[test]
    fn the_stream_takes_the_gpu_cap_of_gpu_projects() {
        use effectcraft_project::Project;
        use effectcraft_project::render_queue::{OutputFormat, OutputModule, RenderSettings};
        let (settings, output) = (RenderSettings::default(), OutputModule::for_format(OutputFormat::H264));
        let accel = NoAccel;
        for gpu in [false, true] {
            let mut p = Project::default();
            p.settings.gpu_acceleration = gpu;
            let job = crate::Job {
                project: &p,
                footage: &effectcraft_render::NoFootage,
                expr: None,
                accel: Some(&accel),
                comp: effectcraft_project::ItemId(0),
                settings: &settings,
                output: &output,
                path: "/c/x.mp4",
                sink: None,
                nested_switches: true,
                options: Default::default(),
            };
            let cap = Cx::new(&job).render_cap();
            assert_eq!(cap.is_some(), gpu, "gpu acceleration {gpu}");
            let shape = Shape::new(16, cap);
            assert_eq!(shape.window, 32, "the window of finished frames stays 2 x threads");
            if gpu && std::env::var_os(crate::pipeline::GPU_INFLIGHT_ENV).is_none() {
                assert_eq!(shape.cap, Some(crate::pipeline::GPU_INFLIGHT_DEFAULT));
            }
        }
    }

    /// A ledger of `frames` renders of 100 bytes each.
    fn ledger(frames: f64) -> &'static FrameBudget {
        Box::leak(Box::new(FrameBudget::new((frames * 100.0) as u64)))
    }

    /// Eight workers under a budget of 2.5 renders: at most two render at once
    /// (each holding its bytes in the ledger), and every frame is consumed once, in order.
    #[test]
    fn a_low_frame_budget_renders_fewer_frames_at_once() {
        let b = ledger(2.5);
        let shape = Shape::new(8, None).within(b, 100, 10);
        assert_eq!(shape.budget.map(|x| x.bytes), Some(100));
        let rendering = Peak::new();
        let held = AtomicU64::new(0);
        let (r, seen) = collect(60, shape, |k| {
            rendering.up();
            held.fetch_max(b.admitted(), Ordering::SeqCst);
            std::thread::sleep(jitter(k) + Duration::from_millis(1));
            rendering.down();
            k
        });
        assert!(r.is_ok());
        assert_eq!(seen, (0..60).collect::<Vec<_>>(), "every frame, in order");
        assert_eq!(rendering.max(), 2, "2.5 renders of budget: two at once on eight workers");
        assert!(held.load(Ordering::SeqCst) <= 250 && b.peak() <= 250, "renders and waiting frames stay in the budget");
        assert_eq!(b.admitted(), 0, "every render's bytes went back");
    }

    /// A preview holding the whole budget: the export still renders, one frame
    /// at a time (its floor), and finishes; a render that panics gives its bytes back.
    #[test]
    fn an_export_beside_a_preview_holding_the_budget_still_finishes() {
        let b = ledger(2.0);
        let preview = b.try_admit(200, 0).expect("the preview's frames");
        let shape = Shape::new(6, None).within(b, 100, 10);
        let rendering = Peak::new();
        let (r, seen) = collect(30, shape, |k| {
            rendering.up();
            std::thread::sleep(jitter(k));
            rendering.down();
            k
        });
        assert!(r.is_ok());
        assert_eq!(seen.len(), 30);
        assert_eq!(rendering.max(), 1, "one render at a time beside the preview");
        assert_eq!(b.admitted(), 200, "only the preview's bytes are left");
        drop(preview);
        let r = run_stream(0..10, shape, |k| if k == 3 { panic!("render") } else { k }, |_, k| k, |_, _| Ok(()), None, None);
        assert!(r.is_err());
        assert_eq!(b.admitted(), 0, "the panicked render's bytes went back");
    }

    /// The window holds the converted frames the budget keeps after its renders,
    /// between `workers` and `2 × workers`; a roomy budget changes nothing.
    #[test]
    fn the_window_follows_the_frame_budget() {
        let roomy = Shape::new(16, None).within(ledger(1000.0), 100, 25);
        assert_eq!((roomy.workers, roomy.window), (16, 32), "as without a budget");
        // 8K: 4 renders fit in 4.5, half a render left = two converted frames: never below the workers.
        let tight = Shape::new(16, None).within(ledger(4.5), 100, 25);
        assert_eq!(tight.window, 16);
        // 8 workers: room for their 8 renders and 5 converted frames: 13.
        let some = Shape::new(8, None).within(ledger(8.5), 100, 10);
        assert_eq!(some.window, 13);
        assert_eq!(some.deep().window, 10, "the 0570 rule still holds");
    }

    /// A slow encoder: the frames waiting for it hold their converted bytes, so
    /// what is alive (renders + waiting frames) never passes the limit. They used to hold nothing
    /// and renders went on beside them: 2 renders + 6 waiting = 350 of 250 here.
    #[test]
    fn converted_frames_waiting_for_the_encoder_count_against_the_budget() {
        let b = ledger(2.5);
        let shape = Shape::new(8, None).within(b, 100, 25);
        assert_eq!(shape.window, 8, "the window alone allows 8 frames beside the renders");
        let alive = AtomicU64::new(0);
        let most = AtomicU64::new(0);
        let waiting = Peak::new();
        let r = run_stream(
            0..60,
            shape,
            |k| {
                let now = alive.fetch_add(100, Ordering::SeqCst) + 100;
                most.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_micros(500));
                k
            },
            |_, k| {
                alive.fetch_sub(75, Ordering::SeqCst);
                waiting.up();
                k
            },
            |k, _| {
                std::thread::sleep(Duration::from_millis(if k < 30 { 8 } else { 0 }));
                assert!(b.admitted() >= 25, "the frame at the encoder still holds its bytes");
                alive.fetch_sub(25, Ordering::SeqCst);
                waiting.down();
                Ok(())
            },
            None,
            None,
        );
        assert!(r.is_ok());
        assert!(most.load(Ordering::SeqCst) <= 250, "{} bytes alive of 250", most.load(Ordering::SeqCst));
        assert!(b.peak() <= 250, "{} admitted of 250", b.peak());
        assert!(waiting.max() >= 2, "the frames did wait for the encoder");
        assert_eq!(b.admitted(), 0, "every frame's bytes went back");
    }

    /// A frame's permit also goes back when the export stops with frames waiting,
    /// and when the encoder panics.
    #[test]
    fn a_stopped_stream_gives_the_waiting_frames_bytes_back() {
        let b = ledger(100.0);
        let shape = Shape::new(4, None).within(b, 100, 25);
        let r = run_stream(0..50, shape, |k| k, |_, k| k, |k, _| if k == 5 { Err(ExportError::Cancelled) } else { Ok(()) }, None, None);
        assert!(matches!(r, Err(ExportError::Cancelled)));
        assert_eq!(b.admitted(), 0);
        let r = run_stream(0..50, shape, |k| k, |_, k| k, |k, _| if k == 5 { panic!("encoder") } else { Ok(()) }, None, None);
        assert!(r.is_err());
        assert_eq!(b.admitted(), 0);
    }

    /// No room at all (a preview holds the budget): one render at a time and the
    /// frame at the encoder, nothing more, no frame stranded, and no waiting for the [`RECHECK`]
    /// at each frame (a worker at the floor is woken: 200 frames would take 20 s).
    #[test]
    fn the_floor_is_one_render_beside_the_encoder() {
        let b = ledger(2.0);
        let _preview = b.try_admit(200, 0).expect("the preview's frames");
        let shape = Shape::new(8, None).within(b, 100, 25);
        let rendering = Peak::new();
        let t0 = Instant::now();
        let (r, seen) = collect(200, shape, |k| {
            rendering.up();
            assert!(b.admitted() <= 200 + 100 + 25, "{} admitted", b.admitted());
            rendering.down();
            k
        });
        assert!(r.is_ok());
        assert_eq!(seen.len(), 200);
        assert_eq!(rendering.max(), 1);
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}: the floor waited for its recheck", t0.elapsed());
        assert_eq!(b.admitted(), 200, "only the preview's bytes are left");
    }

    /// An ordinary comp under a budget with room: every worker renders at once and
    /// the frames fill the window, as without a budget: the permits change nothing it does.
    #[test]
    fn a_roomy_budget_changes_nothing() {
        let run = |shape: Shape| {
            let (rendering, alive) = (Peak::new(), Peak::new());
            let workers = shape.workers;
            let r = run_stream(
                0..80,
                shape,
                |k| {
                    rendering.up();
                    alive.up();
                    // The first renders wait (at most 2 s) for every worker to
                    // render at once: 2 ms renders on a loaded machine (a gate beside other builds)
                    // ended before the last workers started (6 of 8), with nothing holding them.
                    let t0 = std::time::Instant::now();
                    while rendering.max() < workers && t0.elapsed() < Duration::from_secs(2) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                    rendering.down();
                    k
                },
                |_, k| k,
                |k, _| {
                    if k % 2 == 0 {
                        std::thread::sleep(Duration::from_millis(8));
                    }
                    alive.down();
                    Ok(())
                },
                None,
                None,
            );
            assert!(r.is_ok());
            (rendering.max(), alive.max())
        };
        let plain = Shape::new(8, None);
        let roomy = plain.within(ledger(1000.0), 100, 25);
        assert_eq!(roomy.window, plain.window);
        assert_eq!(run(roomy), (8, plain.window));
        assert_eq!(run(plain), (8, plain.window));
    }

    /// What a frame is charged for: the bigger of the comp and the written
    /// output, and a shared render's frames are whole canvases of the comp, before any Output
    /// Module, not converted pixels.
    #[test]
    fn a_frame_is_charged_for_the_bigger_of_comp_and_output() {
        use effectcraft_project::render_queue::{OutputFormat, OutputModule, RenderSettings, Resize};
        use effectcraft_project::{Comp, ItemKind, Project};
        use effectcraft_render::frame_budget::frame_bytes;
        let comp = Comp::new(100, 50, effectcraft_time::FrameRate::new(24, 1), effectcraft_time::Tick::from_seconds_f64(1.0));
        let mut p = Project::default();
        let id = p.add_item("Comp", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let settings = RenderSettings::default();
        let resized = |width: u32, height: u32| OutputModule {
            resize: Resize { enabled: true, width, height, lock_aspect: false, ..Default::default() },
            ..OutputModule::for_format(OutputFormat::H264)
        };
        let check = |output: &OutputModule, bytes: u64, pixels: u64| {
            let job = crate::Job {
                project: &p,
                footage: &effectcraft_render::NoFootage,
                expr: None,
                accel: None,
                comp: id,
                settings: &settings,
                output,
                path: "/c/x.mp4",
                sink: None,
                nested_switches: true,
                options: Default::default(),
            };
            let mut cx = Cx::new(&job);
            assert_eq!(cx.frame_bytes(&comp), bytes);
            assert_eq!((cx.converted_bytes(&comp, false), cx.converted_bytes(&comp, true)), (pixels * 4, pixels * 8));
            cx.fan = crate::fanout::Role::Render;
            assert_eq!(cx.frame_bytes(&comp), frame_bytes(100, 50, 1.0), "before the Output Module");
            assert_eq!(cx.converted_bytes(&comp, false), 100 * 50 * 16, "a whole canvas, counted once");
        };
        check(&OutputModule::for_format(OutputFormat::H264), frame_bytes(100, 50, 1.0), 100 * 50);
        check(&resized(400, 200), frame_bytes(400, 200, 1.0), 400 * 200);
        check(&resized(50, 26), frame_bytes(100, 50, 1.0), 100 * 50); // smaller: as the comp (the render holds that)
        // Padded, then shrunk: what `crop_resize` holds, the output's converted pixels.
        // Each buffer once. The rendered frame, the padded one, `bicubic`'s
        // frame of twice the output's size, the output:
        let crop = effectcraft_project::render_queue::Crop { enabled: true, top: -50, bottom: -50, left: -100, right: -100, ..Default::default() };
        let padded = OutputModule { crop, ..resized(100, 50) };
        check(&padded, (5_000 + 45_000 + 20_000 + 5_000) * 16, 100 * 50);
        // Resize Quality Low: no such frame, but `resample`'s pre-filter (a third of the padded frame).
        let mut low = padded.clone();
        low.resize.quality = effectcraft_project::render_queue::ResizeQuality::Low;
        check(&low, (5_000 + 45_000 + 15_000 + 5_000) * 16, 100 * 50);
        // Shrunk by less than half: the padded frame and the output only.
        let wide = effectcraft_project::render_queue::Crop { enabled: true, top: -50, bottom: -50, ..Default::default() };
        check(&OutputModule { crop: wide, ..resized(80, 100) }, (5_000 + 15_000 + 8_000) * 16, 80 * 100);
        // Padded and written at that size: an output of that size, as ever.
        check(&OutputModule { crop, ..OutputModule::for_format(OutputFormat::H264) }, frame_bytes(300, 150, 1.0), 300 * 150);
    }
}
