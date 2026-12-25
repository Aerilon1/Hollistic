//! Background frame rendering and the RAM preview cache.
//!
//! Frames render on a dedicated thread pool from immutable `Arc<Project>` snapshots, so the UI
//! never waits for the compositor (ranked by the playhead, F1, with a play pool
//! that leaves a core to the UI and audio, `frames_reserve`). Results land in a memory-budgeted cache keyed by the comp's
//! *content* ([`comp_content`]: the comp and everything it uses), frame, scale, view and render
//! options; the timeline draws the cached range as the green cache bar. An edit keeps the frames
//! of every comp it doesn't touch, and undo finds the frames of the state it returns to.
//! Switches that don't change pixels (Audio, Lock, Shy, Hide Shy Layers) keep the frames too.
//! When the budget is full the least recently shown frames go first.
//!
//! wasm32 has no threads: jobs wait in the same priority queue and [`Frames::pump`] hands them
//! to a [`RemoteFrames`] (the browser's frame worker, a second engine instance fed with project
//! diffs, `effectcraft_engine::remote`) or, without one, renders them on the UI thread between
//! egui frames, within a time budget.
//!
//! With the disk cache on (Settings ▸ Media & Disk Cache), every CPU-rendered frame is also
//! written to disk under a content key (the comp's content hash from the project in memory,
//! frame, scale, view and render options) with the source files it read, and a job first looks
//! there: frames survive restarts and project reopenings. An entry is used only while the files
//! it lists are unchanged, checked by the frame worker when it reads the entry (a frame whose
//! files can't all be named is shown but not stored). The timeline shows disk-only frames as a
//! blue cache bar (present entries; their files are checked only when a frame is used).
//!
//! With Mercury GPU Acceleration (a [`Gpu`] on egui-wgpu's device and the project's renderer set
//! to the GPU) frames stay on the GPU: the compositor writes an RGBA8 texture that the viewer
//! registers with egui-wgpu and draws directly; pixels are read back only when something needs
//! them (Info panel, eyedroppers, histograms).
//!
//! 32 bpc projects keep half-float frames on the desktop ([`F16Frame`], rendered without the HDR
//! step): twice the bytes of an 8-bit frame, so the RAM preview holds half as many. The disk
//! cache keeps them as half-float entries.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::{Comp, Heard, ItemId, ItemKind, LayerSource, Node, Project, PropGroup};
use effectcraft_engine::render::ai::Ticket;
use effectcraft_engine::render::disk_cache::{self, DiskCache};
use effectcraft_engine::render::reads::{ReadFiles, ReadLog};
use effectcraft_engine::render::{AutoTicket, CancellableFootage, ExprHost, FootageSource, LayerCache, RenderOpts, Renderer};
use effectcraft_engine::time::Tick;
// GPU attempts report `effectcraft_gpu::ScopeError` (`within_scopes`), not upstream's `FrameError`.
use effectcraft_gpu::{DisplayFrame, Gpu};
use rayon::prelude::*;

/// Comp identities (and the project snapshots behind them) the RAM preview keeps frames of.
const MAX_KEEPERS: usize = 64;
/// Hollistic: frames one eviction pass drops at most while a preview plays ([`Cache::evict_some`]).
const EVICT_STEP: usize = 16;

/// GPU frames kept for RAM preview (bytes of video memory) at first. wgpu can't tell how much
/// video memory there is: allocation pressure halves the budget (to [`MIN_GPU_BUDGET`])
/// and the frame renders on the CPU. One burst is counted once; successful GPU
/// renders gradually restore the budget after pressure subsides (up to the
/// hardware allowance's, [`Frames::set_gpu_budget`]).
pub(crate) const GPU_BUDGET: usize = 1 << 30;
const MIN_GPU_BUDGET: usize = 64 << 20;
const GPU_PRESSURE_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(5);
const GPU_RECOVERY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);
/// Viewer frames submitted to the GPU and not finished, at most (with the ones
/// being recorded): one rendering and one queued behind it keep the GPU busy, and a deeper queue
/// only held intermediate video memory, padded the measured frames' times and stalled the UI
/// thread's queue calls (`effectcraft_gpu::DisplaySlot`).
const MAX_GPU_IN_FLIGHT: usize = 2;

/// The share of the GPU frame budget released viewer textures may keep
/// (1 / this).
const KEPT_SHARE: usize = 4;

mod f16;
pub use f16::{F16_PIXEL_BYTES, F16Frame};

/// A rendered viewer frame: 8-bit CPU pixels, half-float CPU pixels (32 bpc) or a GPU texture.
#[derive(Clone)]
pub enum FrameImage {
    Cpu(Arc<egui::ColorImage>),
    CpuF16(Arc<F16Frame>),
    Gpu(Arc<DisplayFrame>),
}

impl FrameImage {
    pub fn size(&self) -> [usize; 2] {
        match self {
            FrameImage::Cpu(c) => c.size,
            FrameImage::CpuF16(f) => f.size(),
            FrameImage::Gpu(f) => [f.width as usize, f.height as usize],
        }
    }
    /// Bytes the frame holds in the RAM preview (GPU frames: without their mips).
    pub fn bytes(&self) -> usize {
        let [w, h] = self.size();
        w * h * if matches!(self, FrameImage::CpuF16(_)) { F16_PIXEL_BYTES } else { 4 }
    }
    fn is_gpu(&self) -> bool {
        matches!(self, FrameImage::Gpu(_))
    }
}

/// A viewer frame: its comp's content, the frame, scale, view and render options. `revision` is
/// the project revision it was asked for at (job bookkeeping); it is not part of the identity, so
/// a later revision with the same content finds the frame.
#[derive(Clone, Copy, Debug)]
pub struct FrameKey {
    pub revision: u64,
    /// The comp's content key ([`Frames::content_of`]).
    pub content: u64,
    pub comp: u64,
    pub frame: i64,
    /// Render scale × 1000.
    pub scale: u32,
    /// Hash of the 3D view camera (0 = the comp's active camera).
    pub view: u64,
    /// Hash of the other render options (Draft / Fast Previews, shadows, nested switches…).
    pub opts: u64,
}

impl FrameKey {
    /// Everything but the revision.
    fn id(&self) -> (u64, u64, i64, u32, u64, u64) {
        (self.content, self.comp, self.frame, self.scale, self.view, self.opts)
    }

    /// Whether `self` is a frame of the same comp content, scale, view and options as `base`.
    pub fn same_series(&self, base: &FrameKey) -> bool {
        FrameKey { frame: base.frame, ..*self } == *base
    }
}

impl PartialEq for FrameKey {
    fn eq(&self, o: &FrameKey) -> bool {
        self.id() == o.id()
    }
}

impl Eq for FrameKey {}

impl std::hash::Hash for FrameKey {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.id().hash(h);
    }
}

/// Where a playing preview is and what it plays next (see [`Frames::set_preview_playhead`]): the
/// RAM preview keeps the frames it reaches first over frames it reaches later or not at all.
/// Renamed from upstream's `Playhead` (the fork's [`Playhead`] orders the queue).
#[derive(Clone, Copy, Debug)]
pub struct PreviewPlayhead {
    /// The frame series that plays ([`FrameKey::same_series`]; its `frame` is ignored).
    pub series: FrameKey,
    /// The frame on screen.
    pub cur: i64,
    /// The preview's range, skip step and looping (as in its `PreviewPlan`).
    pub start: i64,
    pub end: i64,
    pub step: i64,
    pub looping: bool,
    /// The frames it shows in one second: their stand-ins at other scales are kept
    /// ([`frames_passes::stand_in_reach`]).
    pub second: i64,
}

impl PreviewPlayhead {
    /// How many frames the preview shows before it reaches `k` (0: on screen); `None` for
    /// frames it doesn't reach (other series, outside the range, behind it without looping).
    pub fn ahead(&self, k: &FrameKey) -> Option<i64> {
        if !k.same_series(&self.series) || k.frame < self.start || k.frame > self.end {
            return None;
        }
        let step = self.step.max(1);
        if k.frame >= self.cur {
            return Some((k.frame - self.cur) / step);
        }
        // Looping: through the end of the range and around from its start.
        self.looping.then(|| (self.end.saturating_sub(self.cur) / step).saturating_add(1).saturating_add((k.frame - self.start) / step))
    }
}

/// A frame in the RAM preview and the source files it was made of (`None`: unknown, a frame
/// rendered elsewhere or kept on the GPU), so it can be written to the disk cache later
/// ([`Frames::persist_missing`]).
struct Cached {
    img: FrameImage,
    /// (the browser's frames are stored by its frame workers, not from here)
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    files: Option<Arc<ReadFiles>>,
    /// The disk cache its render started with and that cache's drop generation then: the frame
    /// is written to that cache only, and only while none of its files was dropped since
    /// (`None`: rendered without a disk cache, or elsewhere; never written from here).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    since: Option<DiskSince>,
}

/// A disk cache and its drop generation ([`DiskCache::drop_generation`]) when a render started.
#[derive(Clone)]
struct DiskSince(std::sync::Weak<DiskCache>, u64);

impl DiskSince {
    /// A marker for the drop generation of `dc` at the time of a render.
    fn of(dc: &Arc<DiskCache>, generation: u64) -> DiskSince {
        DiskSince(Arc::downgrade(dc), generation)
    }

    /// The generation, when `dc` is the cache it was taken from (the weak reference keeps that
    /// cache's address from being reused by another).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn for_cache(&self, dc: &Arc<DiskCache>) -> Option<u64> {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(dc)).then_some(self.1)
    }
}

struct Cache {
    map: HashMap<FrameKey, Cached>,
    order: VecDeque<FrameKey>,
    bytes: usize,
    /// Bytes of GPU frames (also counted in `bytes`).
    gpu_bytes: usize,
    budget: usize,
    /// Bytes of GPU frames to keep at most ([`GPU_BUDGET`]).
    gpu_budget: usize,
    /// What `gpu_budget` recovers to after memory pressure: the hardware
    /// allowance's VRAM ([`Frames::set_gpu_budget`]; [`GPU_BUDGET`] without one).
    gpu_ceiling: usize,
    /// Changes whenever a frame comes or goes (see [`Frames::cached_frames`]).
    generation: u64,
    /// GPU frames past their budget are read back into CPU frames (the desktop: the RAM
    /// preview keeps as many frames as on the CPU) instead of dropped ([`Cache::gpu_frames_to_read_back`]).
    demote: bool,
    /// GPU frames being read back.
    demoting: HashSet<FrameKey>,
    gpu_pressure: Option<web_time::Instant>,
    gpu_adjusted: Option<web_time::Instant>,
    /// The playing preview, if any: evictions spare the frames it shows next.
    playhead: Option<PreviewPlayhead>,
    /// The last playing preview's, where it stopped: paused evictions go by its
    /// distance ([`frames_passes::paused_victim`]).
    last_playhead: Option<PreviewPlayhead>,
    /// The cached scales of each frame and the derived stand-ins (`frames_scale`).
    scales: frames_scale::Scales,
    /// The proxy pre-render scale and series: eviction by level ([`frames_passes::victim`]).
    passes: frames_passes::Level,
    /// Render times by comp and scale (`frames_adaptive`).
    times: frames_adaptive::Times,
    /// Video memory the GPU keeps for reuse outside the frames (released viewer
    /// textures, `Gpu::display_free_bytes`): counted in `gpu_budget`.
    gpu_kept: usize,
    /// GPU frames read back: past their budget, and for the disk cache
    /// ([`Frames::readbacks_by_cause`]).
    readbacks: (u64, u64),
    /// Scale of the frame on screen (the newest urgent request): frames of other scales go first.
    scale: Option<u32>,
    /// The cached frames drawn with a stand-in, drawn again once due.
    provisional: frames_provisional::Marks,
}

impl Cache {
    /// A frame without its source files (tests).
    #[cfg(test)]
    fn insert(&mut self, k: FrameKey, img: FrameImage) {
        self.insert_with(k, img, None, None);
    }
    /// [`Cache::insert`] with the source files the frame was made of and the disk cache's drop
    /// generation when its render started.
    fn insert_with(&mut self, k: FrameKey, img: FrameImage, files: Option<Arc<ReadFiles>>, since: Option<DiskSince>) {
        self.generation += 1;
        let (sz, gpu) = (img.bytes(), img.is_gpu());
        if let Some(old) = self.map.insert(k, Cached { img, files, since }) {
            self.forget(&old.img);
        } else {
            self.order.push_back(k);
        }
        self.scales.added(&k);
        self.bytes += sz;
        if gpu {
            self.gpu_bytes += sz;
        }
        self.evict_to_budget();
        if !self.demote {
            self.evict_gpu();
        }
    }
    /// The oldest GPU frames past their budget not being read back yet, now marked as
    /// being read back ([`Worker::demote_gpu`]).
    fn gpu_frames_to_read_back(&mut self) -> Vec<(FrameKey, Arc<DisplayFrame>)> {
        let mut over = (self.gpu_bytes + self.gpu_kept).saturating_sub(self.gpu_budget);
        let mut out = Vec::new();
        for k in &self.order {
            if over == 0 {
                break;
            }
            if let Some(Cached { img: FrameImage::Gpu(f), .. }) = self.map.get(k) {
                over = over.saturating_sub(f.width as usize * f.height as usize * 4);
                if self.demoting.insert(*k) {
                    out.push((*k, f.clone()));
                }
            }
        }
        out
    }
    /// GPU frame `k` (`from`) read back as `to` (`None`: the readback failed, the frame
    /// goes), unless it changed meanwhile. It keeps its place in line.
    fn demoted(&mut self, k: FrameKey, from: &Arc<DisplayFrame>, to: Option<Arc<egui::ColorImage>>) {
        let is_from = |c: &Cache, k: &FrameKey| matches!(c.map.get(k), Some(Cached { img: FrameImage::Gpu(f), .. }) if Arc::ptr_eq(f, from));
        // re-keyed by an edit meanwhile (`Cache::rekey` carries the mark over).
        let k = if is_from(self, &k) { k } else { self.demoting.iter().copied().find(|d| is_from(self, d)).unwrap_or(k) };
        self.demoting.remove(&k);
        if !is_from(self, &k) {
            return;
        }
        let Some(img) = to else {
            self.remove(&k);
            return;
        };
        let img = FrameImage::Cpu(img);
        self.bytes += img.bytes();
        // (the same pixels: the files they were made of and the drop generation stay)
        let old = self.map.get_mut(&k).map(|c| std::mem::replace(&mut c.img, img));
        if let Some(old) = old {
            self.forget(&old);
        }
        self.generation += 1;
    }
    /// The frame to evict next: the least recently shown, but while a preview plays, the least
    /// recently shown of the frames it doesn't reach, then the one it reaches last. Plain LRU
    /// evicted the frames just ahead of the playhead first (rendered a while ago, not shown yet)
    /// to keep the ones just shown, so a preview longer than the cache played into a gap that
    /// prefetch kept refilling while it evicted the next frames. Frames of another scale
    /// than the one on screen go first (a zoom or resolution change).
    fn victim(&self) -> Option<usize> {
        if let Some(p) = self.passes.proxy {
            return frames_passes::victim(self, p);
        }
        // Not while a preview plays: then the frames it doesn't reach go first
        // below, and the stand-ins of the frames it shows within a second stay.
        if self.playhead.is_none()
            && let Some(s) = self.scale
            && let Some(i) = self.order.iter().position(|k| k.scale != s)
        {
            return Some(i);
        }
        let Some(p) = &self.playhead else { return (!self.order.is_empty()).then_some(0) };
        let mut farthest: Option<(i64, usize)> = None;
        for (i, k) in self.order.iter().enumerate() {
            // Or a stand-in of a frame it shows within a second.
            match p.ahead(k).or_else(|| frames_passes::stand_in_reach(self, p, k)) {
                None => return Some(i),
                Some(d) if farthest.is_none_or(|(f, _)| d > f) => farthest = Some((d, i)),
                Some(_) => {}
            }
        }
        farthest.map(|(_, i)| i)
    }
    /// Video memory: drop the oldest GPU frames past their own budget, frames of another scale
    /// than the one on screen first (a zoom or resolution change).
    fn evict_gpu(&mut self) {
        while self.gpu_bytes > 0 && self.gpu_bytes + self.gpu_kept > self.gpu_budget {
            let is_gpu = |k: &FrameKey| self.map.get(k).is_some_and(|c| c.img.is_gpu());
            let other_scale = self.order.iter().position(|k| Some(k.scale) != self.scale && is_gpu(k));
            let Some(i) = other_scale.or_else(|| self.order.iter().position(is_gpu)) else { break };
            if let Some(old) = self.order.remove(i) {
                self.remove(&old);
            }
        }
    }
    /// Several workers failing in one burst must not halve the shared budget repeatedly.
    fn gpu_out_of_memory(&mut self) {
        let now = web_time::Instant::now();
        if self.gpu_pressure.is_none_or(|last| now.duration_since(last) >= GPU_PRESSURE_COOLDOWN) {
            self.gpu_budget = (self.gpu_budget / 2).max(MIN_GPU_BUDGET);
            self.gpu_adjusted = Some(now);
        }
        self.gpu_pressure = Some(now);
        self.evict_gpu();
    }
    fn gpu_succeeded(&mut self) {
        let now = web_time::Instant::now();
        if self.gpu_pressure.is_some_and(|last| now.duration_since(last) >= GPU_RECOVERY_INTERVAL)
            && self.gpu_adjusted.is_some_and(|last| now.duration_since(last) >= GPU_RECOVERY_INTERVAL)
        {
            self.gpu_budget = self.gpu_budget.saturating_add(MIN_GPU_BUDGET).min(self.gpu_ceiling);
            self.gpu_adjusted = Some(now);
        }
    }
    fn gpu_ready(&self) -> bool {
        self.gpu_pressure.is_none_or(|last| last.elapsed() >= GPU_PRESSURE_COOLDOWN)
    }
    fn forget(&mut self, img: &FrameImage) {
        self.bytes = self.bytes.saturating_sub(img.bytes());
        if img.is_gpu() {
            self.gpu_bytes = self.gpu_bytes.saturating_sub(img.bytes());
        }
    }
    /// Removes the entry for `k` and releases its image.
    fn remove(&mut self, k: &FrameKey) {
        if let Some(i) = self.map.remove(k) {
            self.generation += 1;
            self.scales.removed(k);
            self.provisional.removed(k);
            self.forget(&i.img);
        }
    }
    /// Shown again: last in line for eviction.
    fn touch(&mut self, k: &FrameKey) {
        if let Some(i) = self.order.iter().rposition(|o| o == k)
            && let Some(k) = self.order.remove(i)
        {
            self.order.push_back(k);
        }
    }
    /// Drop every frame of the identities in `gone`.
    fn drop_contents(&mut self, gone: &HashSet<u64>) {
        let keys: Vec<FrameKey> = self.map.keys().filter(|k| gone.contains(&k.content)).copied().collect();
        for k in &keys {
            self.remove(k);
        }
        self.order.retain(|k| !gone.contains(&k.content));
    }
    /// Move the frames of identity `from` that `keep` accepts to identity `to` (in place in the
    /// eviction order), unless `to` already has them.
    fn carry(&mut self, from: u64, to: u64, keep: impl Fn(i64) -> bool) {
        for k in self.order.iter_mut().filter(|k| k.content == from && keep(k.frame)) {
            let moved = FrameKey { content: to, ..*k };
            if !self.map.contains_key(&moved)
                && let Some(img) = self.map.remove(k)
            {
                self.map.insert(moved, img);
                self.provisional.moved(k, moved);
                *k = moved;
            }
        }
    }
    fn evict_to_budget(&mut self) {
        // While a preview plays a few at a time; otherwise all at once, as before.
        self.evict_some(if self.playhead.is_some() { EVICT_STEP } else { usize::MAX });
    }

    /// Hollistic: evict towards the budget, at most `max` frames (each pick scans the order under
    /// the cache's lock, which the frame workers wait on): a budget lowered by the memory-pressure
    /// watcher during playback is reached a few frames at a time ([`Frames::trim_step`] and every
    /// insert), never in one long pass that held the lock for the frames playback was waiting
    /// on. Frames playback doesn't reach go first ([`Cache::victim`]). Returns whether it is done.
    fn evict_some(&mut self, max: usize) -> bool {
        for _ in 0..max {
            if self.bytes <= self.budget {
                return true;
            }
            let Some(old) = self.victim().and_then(|i| self.order.remove(i)) else { return true };
            self.remove(&old);
        }
        self.bytes <= self.budget
    }
}

/// What a render job needs (all cheap clones).
#[derive(Clone)]
pub struct RenderSource {
    pub project: Arc<Project>,
    pub footage: Arc<dyn FootageSource>,
    pub expr: Option<Arc<dyn ExprHost>>,
    pub layer_cache: Arc<LayerCache>,
    /// GPU compositor on the viewer's device (Mercury GPU Acceleration), if available.
    pub gpu: Option<Gpu>,
    /// Keep GPU frames on the GPU for the viewer (native egui-wgpu textures) while the viewer
    /// draws plainly (`EffectcraftApp::gpu_display`): Show Channel / exposure /
    /// region-of-interest drawing read the CPU frame texture, so then GPU frames are read back
    /// (the compositing still runs on the GPU). on the desktop too (was the browser
    /// only); pixels are read back on demand.
    pub gpu_display: bool,
    /// The persistent disk cache, when enabled.
    pub disk: Option<Arc<DiskCache>>,
}

/// A [`comp_content`] identity and, when it was found in another project, that project
/// ([`Frames::identity`]).
type Identity = (u64, Option<Arc<Project>>);

/// Disk-cache content keys ([`disk_cache::comp_content_key`]) of (project revision, comp). They
/// come from the project in memory alone: the files a frame read are checked by its entry
/// when it is read.
type ContentKeys = Arc<Mutex<HashMap<(u64, u64), u128>>>;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct ContentKeyJobs {
    running: bool,
    pending: VecDeque<(Arc<Project>, u64, u64)>,
}

/// The content key of `comp` at `revision`, memoised per revision.
fn content_key(keys: &ContentKeys, project: &Project, revision: u64, comp: u64) -> u128 {
    if let Some(k) = keys.lock().ok().and_then(|m| m.get(&(revision, comp)).copied()) {
        return k;
    }
    let k = disk_cache::comp_content_key(project, ItemId(comp));
    if let Ok(mut m) = keys.lock() {
        if m.len() > 256 {
            m.clear();
        }
        m.insert((revision, comp), k);
    }
    k
}

/// The identity of a comp's pixels in `project`, cheap enough to take at every revision: the
/// addresses of the comps it draws (an edit replaces a comp's `Arc`: `Arc::make_mut` copies it
/// while another snapshot holds it, and [`Frames::content_of`] keeps one for every identity it
/// hands out), and by value the project settings and the footage, solids and proxies it uses.
/// With expressions in its comps (which can read anything) every item counts.
pub fn comp_content(project: &Project, comp: ItemId) -> u64 {
    comp_content_with(project, comp, project, |_, c| c, true)
}

/// Whether the CJK fallback faces changed since the last call (a language
/// switch). [`comp_content`] and the disk keys fold them for comps with text but are taken once
/// per revision: the caller bumps the revision.
pub(crate) fn cjk_faces_changed() -> bool {
    static SEEN: Mutex<Option<&'static str>> = Mutex::new(None);
    let now = effectcraft_text::fonts::cjk_fallback_key();
    let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.replace(now).is_some_and(|old| old != now)
}

/// Frame ranges (inclusive) of `comp` in `new` that may draw differently than in `old`
/// ([`Project::dirty_spans`]), a frame wider either side for rounding.
fn dirty_frames(old: &Project, new: &Project, comp: ItemId, heard: &Heard, outside: bool) -> Option<Vec<(i64, i64)>> {
    let fr = new.comp(comp)?.frame_rate;
    Some(new.dirty_spans(old, comp, heard, outside)?.into_iter().map(|(s, e)| (fr.frame_at(s).saturating_sub(1), fr.frame_at(e).saturating_add(1))).collect())
}

/// Whether two versions of a comp draw the same pixels. Markers only count when an expression
/// could read them (`markers_count`). kept for `frames_identity` / `frame_migrate`
/// (upstream now calls [`Comp::same_pixels_with`] directly; nothing here hears audio).
fn same_pixels(a: &Comp, b: &Comp, markers_count: bool) -> bool {
    a.same_pixels_with(b, markers_count, &|_| false)
}

/// [`same_pixels`] once the layers' names, labels and comments are ignored too,
/// unless something can read them (`names_count`: an expression, [`frames_identity::ProjectFlags`]).
/// Layer by layer, without copying the whole comp ([`frames_identity`]).
fn same_pixels_but_names(a: &Comp, b: &Comp, markers_count: bool, names_count: bool) -> bool {
    frames_identity::comps_same_pixels(a, b, markers_count, names_count)
}

/// Whether a layer anywhere in the project has an expression, which can read markers.
fn project_has_expressions(project: &Project) -> bool {
    fn has_expression(g: &PropGroup) -> bool {
        g.children.iter().any(|c| match c {
            Node::Prop(p) => p.expr.is_some(),
            Node::Group(sub) => has_expression(sub),
        })
    }
    project.items.values().any(|i| matches!(&i.kind, ItemKind::Comp(c) if c.layers.iter().any(|l| has_expression(&l.props))))
}

/// Whether a layer with an enabled Flow Retime has markers: its `cut` / `hold`
/// markers force the drawings' events, so a marker edit there can change its pixels (any marker:
/// one renamed away from `cut` changes them too).
fn project_has_flow_markers(project: &Project) -> bool {
    use effectcraft_engine::effects::flow_retime::ID;
    project.items.values().any(|i| {
        matches!(&i.kind, ItemKind::Comp(c) if c.layers.iter().any(|l| !l.markers.is_empty() && l.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled && g.match_id == ID))))
    })
}

/// [`comp_content`] with each comp's version selected for both its sources and its address.
/// Sources removed by undo are read from `base`. Only the comps and items it draws count unless
/// `everything` and an expression (which can read any item) is among them.
fn comp_content_with<'a>(
    project: &'a Project,
    comp: ItemId,
    base: &'a Project,
    version: impl Fn(ItemId, &'a Arc<Comp>) -> &'a Arc<Comp>,
    everything: bool,
) -> u64 {
    use std::hash::{Hash, Hasher};
    fn has_expression(g: &PropGroup) -> bool {
        g.children.iter().any(|c| match c {
            Node::Prop(p) => p.expr.is_some(),
            Node::Group(sub) => has_expression(sub),
        })
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{:?}", project.settings).hash(&mut h);
    let item = |id| project.item(id).or_else(|| base.item(id));
    let mut seen = BTreeSet::new();
    let mut stack = vec![comp];
    let mut expressions = false;
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(ItemKind::Comp(c)) = item(id).map(|i| &i.kind) else { continue };
        let c = version(id, c);
        for l in &c.layers {
            // (a 3D model's item too)
            if let Some(item) = l.source.item() {
                stack.push(item);
            }
            expressions = expressions || (everything && has_expression(&l.props));
        }
    }
    let ids: Vec<ItemId> = if expressions { project.items.keys().copied().collect() } else { seen.into_iter().collect() };
    let names = expressions;
    for id in ids {
        let Some(it) = item(id) else { continue };
        id.0.hash(&mut h);
        if names {
            // (`comp("Name")`, `footage("Name")`)
            it.name.hash(&mut h);
        }
        match &it.kind {
            ItemKind::Comp(c) => (Arc::as_ptr(version(id, c)) as usize).hash(&mut h),
            k => format!("{k:?}").hash(&mut h),
        }
        // AI frame blending's pixels depend on the installed interpolator (
        // and Flow Retime's).
        if let ItemKind::Comp(c) = &it.kind
            && c.layers.iter().any(|l| effectcraft_engine::render::ai::layer_uses_ai_frames(project, c, l))
        {
            effectcraft_engine::render::ai::fingerprint().hash(&mut h);
        }
        if let ItemKind::Comp(c) = &it.kind {
            c.layers.iter().filter_map(|l| effectcraft_engine::render::flow_drawings::state_hash(project, id, l)).for_each(|v| v.hash(&mut h));
            c.layers.iter().filter_map(|l| effectcraft_engine::render::cutout_store::state_hash(l, None)).for_each(|v| v.hash(&mut h));
            c.layers.iter().filter_map(|l| effectcraft_engine::render::ai::best_model_key(project, c, l)).for_each(|v| v.hash(&mut h));
            c.layers.iter().filter_map(|l| effectcraft_engine::render::ai::cel_synth_key(project, c, l)).for_each(|v| v.hash(&mut h));
            c.layers.iter().filter_map(|l| effectcraft_engine::render::ai::flow_opts_key(project, c, l)).for_each(|v| v.hash(&mut h));
        }
        // AI-processed footage depends on the installed processor.
        if let ItemKind::Footage(f) = &it.kind
            && f.ai_live()
        {
            effectcraft_engine::render::ai::processor_fingerprint().hash(&mut h);
        }
        // Han text follows the CJK language's fallback faces (Settings ▸ Language),
        // as the layer and disk keys.
        if let ItemKind::Comp(c) = &it.kind
            && c.layers.iter().any(|l| matches!(l.source, LayerSource::Text))
        {
            effectcraft_text::fonts::cjk_fallback_key().hash(&mut h);
        }
        format!("{:?}", it.proxy).hash(&mut h);
    }
    comp.0.hash(&mut h);
    h.finish()
}

/// Hash of render options (part of [`FrameKey`] and of the disk key). The scale counts as the
/// key's thousandths ([`FrameKey::scale`]): a series rebuilt from the key (the cache bars) has
/// the same options as the frames rendered at 1/3 = 0.333….
pub fn opts_hash(o: &RenderOpts) -> u64 {
    let o = RenderOpts { scale: (o.scale * 1000.0).round() / 1000.0, ..*o };
    let mut h = disk_cache::Hash128::default();
    h.write(format!("{o:?}").as_bytes());
    h.finish() as u64
}

/// Disk key of a viewer frame (render options included: region of interest, draft…).
fn frame_disk_key(keys: &ContentKeys, project: &Project, key: &FrameKey, opts_hash: u64) -> u128 {
    let content = content_key(keys, project, key.revision, key.comp);
    disk_cache::frame_key(content, key.frame, key.scale, key.view ^ opts_hash)
}

/// Queue `img` for the disk cache under `dk` with the source files it was made of. `false` when
/// refused: a GPU frame (no CPU pixels), files that can't be checked when the entry is read
/// (an incomplete list: the frame is shown, not stored), a full queue, a file dropped
/// (File ▸ Reload Footage) after `since`, the drop generation its render started at; no room on
/// the disk (checked first: the conversion and compression would be wasted).
fn put_disk_frame(dc: &DiskCache, dk: u128, img: &FrameImage, files: &ReadFiles, virtual_id: Option<disk_cache::VirtualFileId<'_>>, since: u64) -> bool {
    if !files.is_complete() || !dc.accepts_writes() {
        return false;
    }
    match img {
        // (one copy; the disk cache's writer thread compresses it)
        FrameImage::Cpu(img) => dc.put_frame_owned(dk, img.size[0] as u32, img.size[1] as u32, img.as_raw().to_vec(), files, virtual_id, since),
        FrameImage::CpuF16(f) => dc.put_frame_f16(dk, f.width, f.height, f.bits(), files, virtual_id, since),
        FrameImage::Gpu(_) => false,
    }
}

/// A frame for a [`RemoteFrames`] renderer.
pub struct RemoteJob {
    pub project: Arc<Project>,
    pub revision: u64,
    pub comp: ItemId,
    pub t: Tick,
    pub opts: RenderOpts,
    /// The frame's disk-cache key, when the renderer keeps a disk cache
    /// ([`RemoteFrames::disk`]): served from it on a hit, stored there after a render.
    pub disk_key: Option<u128>,
}

/// Premultiplied RGBA8 pixels from a [`RemoteFrames`] renderer.
pub struct RemoteFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Render time (ms).
    pub ms: f64,
}

/// Called once with a remote frame (or why there is none).
pub type RemoteDone = Box<dyn FnOnce(Result<RemoteFrame, String>) + Send>;

/// Renders viewer frames elsewhere (the browser's frame worker), so the UI thread never does.
pub trait RemoteFrames: Send + Sync {
    /// Frames it can render at the same time (0 when it is not usable: frames then render on
    /// the UI thread again).
    fn slots(&self) -> usize;
    /// Start rendering `job`; `done` runs when the frame arrives.
    fn start(&self, job: RemoteJob, done: RemoteDone);
    /// Drop cached intermediate results (Edit ▸ Purge).
    fn purge(&self) {}
    /// It renders GPU effects (its own GPU device): frames with effects go to it rather than
    /// the UI thread's GPU compositor, which would run their effects on the CPU.
    fn gpu(&self) -> bool {
        false
    }
    /// It keeps a disk cache of frames (the browser's Origin Private File System).
    fn disk(&self) -> bool {
        false
    }
    /// The disk cache holds the frame of this key (the blue cache bar).
    fn disk_contains(&self, _key: u128) -> bool {
        false
    }
}

/// Whether a comp (or a comp it nests) has a layer with enabled effects.
pub fn comp_has_effects(project: &Project, comp: ItemId) -> bool {
    // Breadth first with a visited set: each comp is looked at once, at its shallowest level, so a
    // comp first met deep in one chain is still found by a shorter route (a result memoised by
    // comp alone would depend on the depth it was first reached at).
    let mut seen = std::collections::HashSet::from([comp]);
    let mut level = vec![comp];
    // Comps nested up to 16 levels below the first are searched.
    for _ in 0..=16 {
        let mut next = vec![];
        for id in level {
            let Some(c) = project.comp(id) else { continue };
            for l in &c.layers {
                if l.switches.effects && l.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled)) {
                    return true;
                }
                if let effectcraft_engine::project::LayerSource::Comp { item } = l.source
                    && seen.insert(item)
                {
                    next.push(item);
                }
            }
        }
        level = next;
    }
    false
}

pub struct Frames {
    cache: Arc<Mutex<Cache>>,
    /// Keys queued or rendering.
    inflight: Arc<Mutex<HashSet<FrameKey>>>,
    /// Pending jobs, picked by priority when a pool thread frees up (the viewer's frame first).
    queue: Arc<Mutex<Queue>>,
    #[cfg(not(target_arch = "wasm32"))]
    /// None if the OS refused the threads: jobs then go to rayon's global pool.
    pool: Option<Arc<rayon::ThreadPool>>, // Shared with the workers (`frames_reserve`)
    /// The play pool: one thread fewer, for frames a preview plays (made at the
    /// first Play).
    #[cfg(not(target_arch = "wasm32"))]
    play_pool: frames_reserve::PlayPool, // Shared with the workers made before it
    /// The frame pool already holds a whole core back (12 threads or fewer): the play
    /// pool is as large as it.
    #[cfg(not(target_arch = "wasm32"))]
    core_reserved: bool,
    /// The core reserve waits for the physical-core read
    /// ([`Self::take_reserve_landed`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) reserve_pending: bool,
    /// The frames rendering by side ([`frames_reserve::Started`]).
    #[cfg(not(target_arch = "wasm32"))]
    started: Arc<frames_reserve::Started>,
    // No upstream preview "lanes" (one-thread pools for playing and idle frames):
    // the fork's scheduler (F1 ranks, the earlier play pool, `frames_reserve`) orders the frames.
    ctx: Option<egui::Context>,
    /// Render time of the last viewer (urgent) frame in ms, for the Info panel / perf readout.
    pub last_ms: Arc<Mutex<f64>>,
    content_keys: ContentKeys,
    /// Size and content hash for paths with no native metadata (the browser's file table): to
    /// store and check the files of disk entries.
    virtual_id: Option<Arc<dyn Fn(&str) -> Option<(u64, u64)> + Send + Sync>>,
    #[cfg(not(target_arch = "wasm32"))]
    content_key_jobs: Arc<Mutex<ContentKeyJobs>>,
    gpu_retired: Arc<AtomicBool>,
    /// [`Frames::shutdown`] was called: the workers start no more frames.
    #[cfg(not(target_arch = "wasm32"))]
    closing: Arc<AtomicBool>,
    /// Pool threads inside [`Worker::drain`] (see [`Frames::shutdown`]).
    #[cfg(not(target_arch = "wasm32"))]
    draining: Arc<std::sync::atomic::AtomicUsize>,
    /// [`comp_content`] identities by (revision, comp), with the project that keeps an identity
    /// found by [`Frames::identity`] in another project.
    identities: Mutex<HashMap<(u64, u64), Identity>>,
    /// The last new identity of each comp and its project (see [`Frames::identity`]).
    bases: Mutex<HashMap<u64, (u64, Arc<Project>)>>,
    /// A project snapshot for each identity handed out, with when it was last asked for (see
    /// [`Frames::content_of`]); the counter.
    keepers: Mutex<(u64, HashMap<u64, (u64, Arc<Project>)>)>,
    /// Where frames render instead of the UI thread (wasm32), and how many it is rendering.
    remote: Option<Arc<dyn RemoteFrames>>,
    remote_busy: Arc<Mutex<usize>>,
    /// Disk keys [`Frames::persist_missing`] is converting (the disk cache tracks them once
    /// queued, so an evicted or refused frame is written again).
    #[cfg(not(target_arch = "wasm32"))]
    persisted: Arc<Mutex<HashSet<u128>>>,
    /// The disk limit and how often each disk key was written under it: a frame is rewritten
    /// once after an eviction, not again (a disk cache smaller than the RAM preview, or a frame
    /// that can't fit, would otherwise be rewritten on every idle pass). A new limit resets it.
    #[cfg(not(target_arch = "wasm32"))]
    written: Arc<Mutex<(u64, HashMap<u128, u8>)>>,
    /// Edits whose kept frames are still to be found on disk under the new content key
    /// ([`Frames::carry_disk`]), oldest first.
    #[cfg(not(target_arch = "wasm32"))]
    disk_carries: Arc<Mutex<VecDeque<DiskCarry>>>,
    /// A carry job is scheduled or running: at most one at a time, draining the edits in order.
    #[cfg(not(target_arch = "wasm32"))]
    carry_scheduled: Arc<AtomicBool>,
    /// The disk series (scale, view and options hash) each comp's frames are cached in.
    #[cfg(not(target_arch = "wasm32"))]
    disk_series: Arc<Mutex<HashMap<u64, Vec<(u32, u64)>>>>,
    /// [`comp_uses_ai`] by comp content identity.
    ai_comps: Mutex<HashMap<u64, bool>>,
    /// [`Frames::cached_frames`] of the last few series asked for (frame 0 keys) at a
    /// cache generation: it scanned and sorted every cached frame up to three times a repaint.
    series_memo: Mutex<Vec<(FrameKey, u64, Vec<i64>)>>,
    /// [`Frames::disk_frames`]' last answer: (series, revision, frames, options), the
    /// cache generation and when (it looked up every frame of the comp each repaint).
    /// Two answers: the viewer's series and its proxies' (`draw_proxy_band`).
    disk_memo: Mutex<Vec<(DiskQuery, u64, web_time::Instant, Vec<i64>)>>,
    /// Running average of the time a frame takes to render (ms; see
    /// [`Frames::avg_ms`]).
    avg_ms: Arc<Mutex<f64>>,
    /// The stand-ins handed out last ([`Frames::stand_in_of`]).
    stand_ins: frames_scale::Recent,
    /// What the disk cache's protected frames were last taken for, and the
    /// playhead then (`frames_disk_protect`).
    #[cfg(not(target_arch = "wasm32"))]
    disk_protect: Mutex<(Option<frames_disk_protect::Taken>, i64)>,
}

/// What [`Frames::disk_frames`] was asked: the series (frame 0), its revision, the
/// frame range and the render options' hash.
type DiskQuery = (FrameKey, u64, (i64, i64), u64);

/// [`Frames::disk_frames`] answers this old are asked again (frames written to the
/// disk cache meanwhile show up this late in the blue bar).
const DISK_MEMO_SECS: f64 = 0.25;

/// The running average `avg` (ms; 0: none yet) after a frame that took `ms`.
fn average_ms(avg: f64, ms: f64) -> f64 {
    if avg > 0.0 && avg.is_finite() { avg * 0.8 + ms * 0.2 } else { ms }
}

/// An edit's kept frames, to find on disk under the comp's new content key: those of `comp` in
/// `from` outside `dirty` (inclusive frame ranges) also draw `to`'s.
#[cfg(not(target_arch = "wasm32"))]
struct DiskCarry {
    comp: u64,
    from: Arc<Project>,
    to: Arc<Project>,
    dirty: Vec<(i64, i64)>,
}

/// Disk series remembered per comp (see [`Frames::disk_series`]).
#[cfg(not(target_arch = "wasm32"))]
const MAX_DISK_SERIES: usize = 8;

impl Default for Frames {
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let cores = effectcraft_ml_protocol::emulate::Emulation::active().cores(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
        #[cfg(not(target_arch = "wasm32"))]
        let core_reserved = effectcraft_engine::hardware::render_reserve_now(cores.clamp(2, 16)) > 0;
        #[cfg(not(target_arch = "wasm32"))]
        let threads = effectcraft_engine::hardware::automatic_render_threads(cores);
        #[cfg(not(target_arch = "wasm32"))]
        let reserve_pending = effectcraft_engine::hardware::render_reserve_pending(cores.clamp(2, 16));
        Frames {
            cache: Arc::new(Mutex::new(Cache {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                gpu_bytes: 0,
                budget: 3 << 30,
                gpu_budget: GPU_BUDGET,
                gpu_ceiling: GPU_BUDGET,
                generation: 0,
                // The browser can't wait for a readback.
                demote: cfg!(not(target_arch = "wasm32")),
                demoting: HashSet::new(),
                gpu_pressure: None,
                gpu_adjusted: None,
                playhead: None,
                last_playhead: None,
                scales: Default::default(),
                passes: Default::default(),
                times: Default::default(),
                gpu_kept: 0,
                readbacks: (0, 0),
                scale: None,
                provisional: Default::default(),
            })),
            inflight: Arc::new(Mutex::new(HashSet::new())),
            queue: Arc::new(Mutex::new(Queue::default())),
            #[cfg(not(target_arch = "wasm32"))]
            pool: frame_pool(threads).map(Arc::new),
            #[cfg(not(target_arch = "wasm32"))]
            play_pool: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            core_reserved,
            #[cfg(not(target_arch = "wasm32"))]
            reserve_pending,
            #[cfg(not(target_arch = "wasm32"))]
            started: Arc::default(),
            ctx: None,
            last_ms: Arc::new(Mutex::new(0.0)),
            content_keys: Arc::default(),
            virtual_id: None,
            #[cfg(not(target_arch = "wasm32"))]
            content_key_jobs: Arc::default(),
            gpu_retired: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            closing: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            draining: Arc::default(),
            identities: Mutex::default(),
            bases: Mutex::default(),
            keepers: Mutex::default(),
            remote: None,
            remote_busy: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            persisted: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            written: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            disk_carries: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            carry_scheduled: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            disk_series: Arc::default(),
            ai_comps: Mutex::default(),
            series_memo: Mutex::default(),
            disk_memo: Mutex::default(),
            avg_ms: Arc::default(),
            stand_ins: Mutex::default(),
            #[cfg(not(target_arch = "wasm32"))]
            disk_protect: Mutex::new((None, 0)),
        }
    }
}

/// The frame renders' pool of `threads` threads (`None` if the OS refused them).
#[cfg(not(target_arch = "wasm32"))]
fn frame_pool(threads: usize) -> Option<rayon::ThreadPool> {
    // A panicking job would abort the whole process (rayon's default for `spawn`): log it
    // and lose only that frame (the panic hook has logged the message).
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("ec-frame-{i}"))
        .start_handler(|_| frames_reserve::mark(frames_reserve::Side::Full))
        .panic_handler(|_| log::error!("a frame render panicked; that frame was skipped"))
        .build()
        .ok()
}

impl Frames {
    /// Whether the frame pool holds a whole core back ([`effectcraft_engine::hardware::Allowance::render_reserved`]); the play pool is made again when it changes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_core_reserved(&mut self, reserved: bool) {
        if self.core_reserved != reserved {
            self.core_reserved = reserved;
            self.play_pool = Arc::default();
        }
    }

    /// True once, when the physical-core read the core reserve waited for has
    /// landed: the app then applies the hardware allowance again (the launch never waits for it).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn take_reserve_landed(&mut self) -> bool {
        if !self.reserve_pending || effectcraft_ml_protocol::emulate::physical_cores_if_read().is_none() {
            return false;
        }
        self.reserve_pending = false;
        true
    }

    /// The preview render threads (Settings ▸ Memory & CPU ▸ Hardware Allowance ▸
    /// CPU): a pool of another size replaces this one at once; frames already handed to the old
    /// pool finish there before its threads end.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        if self.pool.as_ref().is_some_and(|p| p.current_num_threads() == threads) {
            return;
        }
        if let Some(pool) = frame_pool(threads) {
            log::info!("preview render threads: {threads}");
            self.pool = Some(Arc::new(pool));
            self.play_pool = Arc::default(); // Made again at the next Play
        }
    }

    /// Upstream's lane count: the pool's threads (the fork keeps its pool
    /// scheduler); upstream's benchmarks and tests ask for it.
    pub fn lanes(&self) -> usize {
        self.parallelism()
    }

    /// Upstream's lane-width constructor (its cache benchmark compares
    /// widths): the fork's pool has no lanes, so every width is [`Frames::default`].
    pub fn with_lane_width(_width: usize) -> Self {
        Self::default()
    }

    /// The viewer's GPU frames budget (the hardware allowance's VRAM): also the
    /// ceiling upstream's pressure recovery raises it back to.
    pub fn set_gpu_budget(&self, bytes: usize) {
        if let Ok(mut c) = self.cache.lock() {
            c.gpu_budget = bytes.max(MIN_GPU_BUDGET);
            c.gpu_ceiling = c.gpu_budget;
            c.evict_gpu();
        }
    }
}

/// Whether viewer frames of a project with `settings` are half floats ([`F16Frame`], rendered
/// with `RenderOpts::skip_hdr_step`): 32 bpc on the desktop. The browser's frames (its frame
/// worker's RGBA8, the GPU compositor's display textures) stay 8-bit for now.
pub fn f16_frames(settings: &effectcraft_engine::project::ProjectSettings) -> bool {
    cfg!(not(target_arch = "wasm32")) && settings.bit_depth.levels().is_none()
}

/// Bytes per pixel of the viewer frames of a project with `settings` (see [`f16_frames`]).
pub fn frame_pixel_bytes(settings: &effectcraft_engine::project::ProjectSettings) -> usize {
    if f16_frames(settings) { F16_PIXEL_BYTES } else { 4 }
}

/// A rendered frame as a cached viewer frame: half floats for `skip_hdr_step` renders (see
/// [`f16_frames`]), else 8-bit.
pub fn cpu_frame(img: &effectcraft_engine::render::Image, project: &Project, opts: &RenderOpts) -> FrameImage {
    if opts.skip_hdr_step {
        let encoding = effectcraft_engine::viewer::FrameEncoding::of(&project.settings, true);
        FrameImage::CpuF16(Arc::new(F16Frame::from_image(img, encoding)))
    } else {
        FrameImage::Cpu(Arc::new(to_color_image(img)))
    }
}

/// Premultiplied f32 → egui premultiplied Color32 (alpha kept, so the viewer can show the
/// transparency grid or the comp background colour underneath).
pub fn to_color_image(img: &effectcraft_engine::render::Image) -> egui::ColorImage {
    let px: Vec<egui::Color32> = img.data.par_iter().map(|p| display_pixel(*p)).collect();
    egui::ColorImage::new([img.width as usize, img.height as usize], px)
}

pub(crate) fn display_pixel(pixel: [f32; 4]) -> egui::Color32 {
    let alpha = if pixel[3].is_nan() { 0.0 } else { pixel[3].clamp(0.0, 1.0) };
    let component = |value: f32| (value.clamp(0.0, alpha) * 255.0 + 0.5) as u8;
    egui::Color32::from_rgba_premultiplied(component(pixel[0]), component(pixel[1]), component(pixel[2]), (alpha * 255.0 + 0.5) as u8)
}

/// [`to_color_image`] of a rendered frame, whose canvas then goes back to this
/// thread's free list for the next frame (`effectcraft_render::canvas_pool`).
#[cfg(test)] // The frames use [`display_frame`]; its test compares with this
fn display_image(img: effectcraft_engine::render::Image) -> egui::ColorImage {
    let c = to_color_image(&img);
    effectcraft_engine::render::canvas_pool::recycle(img);
    c
}

/// [`cpu_frame`] of a rendered frame (8-bit, or half floats at 32 bpc), whose
/// canvas then goes back to this thread's free list (as [`display_image`]).
fn display_frame(img: effectcraft_engine::render::Image, project: &Project, opts: &RenderOpts) -> FrameImage {
    let f = cpu_frame(&img, project, opts);
    effectcraft_engine::render::canvas_pool::recycle(img);
    f
}

/// The whole factor an image of `size` is averaged down by for a texture: at least `min_k`, and
/// the smallest that fits its sides in `max_side` (frames of comps wider than the GPU's texture
/// limit).
pub fn fit_factor(size: [usize; 2], max_side: usize, min_k: usize) -> usize {
    size[0].max(size[1]).div_ceil(max_side.max(1)).max(min_k).max(1)
}

/// The size `size` is shown at in a texture whose sides can't exceed `max_side`.
pub fn fitted_size(size: [usize; 2], max_side: usize) -> [usize; 2] {
    let k = fit_factor(size, max_side, 1);
    [size[0].div_ceil(k), size[1].div_ceil(k)]
}

/// The texture coordinates of the image within a texture averaged down by `k`: its last texels
/// cover fewer pixels than the factor, so drawn over the image's area with these the texels sit
/// exactly where their pixels are.
pub fn fitted_uv(size: [usize; 2], k: usize) -> egui::Rect {
    let k = k.max(1);
    let f = |n: usize| (n as f64 / (n.div_ceil(k).max(1) * k) as f64) as f32;
    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(f(size[0]), f(size[1])))
}

/// `img` as a texture the renderer accepts: unchanged when it fits in `max_side`, else averaged
/// down by a whole factor (premultiplied pixels average correctly). The viewer draws it over the
/// same area, so only detail beyond the GPU's texture limit is lost, instead of the upload
/// failing.
pub fn fit_texture(img: egui::ColorImage, max_side: usize) -> egui::ColorImage {
    fit_texture_by(img, max_side, 1)
}

/// [`fit_texture`] averaging down by at least `min_k` (see [`fit_factor`]).
pub fn fit_texture_by(img: egui::ColorImage, max_side: usize, min_k: usize) -> egui::ColorImage {
    let k = fit_factor(img.size, max_side, min_k);
    if k == 1 {
        return img;
    }
    average_down(&img, k)
}

/// A shared frame as texture data (see [`fit_texture_by`]): the frame itself when it needs no
/// averaging, without copying its pixels. The viewer puts every frame a preview shows on screen;
/// copying a 4K frame first held the UI thread for about a millisecond each time.
pub fn fit_shared_texture_by(img: &Arc<egui::ColorImage>, max_side: usize, min_k: usize) -> egui::ImageData {
    let k = fit_factor(img.size, max_side, min_k);
    if k == 1 {
        return egui::ImageData::Color(img.clone());
    }
    average_down(img, k).into()
}

/// `img` averaged down by `k` (rounded up at the edges).
fn average_down(img: &egui::ColorImage, k: usize) -> egui::ColorImage {
    frames_fit::average_down(img, k) // Row by row, about three times as fast
}

/// The largest texture side the renderer accepts.
pub fn max_texture_side(ctx: &egui::Context) -> usize {
    ctx.input(|i| i.max_texture_side)
}

/// `ctx.load_texture` for frame-sized images: fitted to the renderer's texture limit first.
pub fn load_fitted(ctx: &egui::Context, name: impl Into<String>, img: egui::ColorImage, opts: egui::TextureOptions) -> egui::TextureHandle {
    ctx.load_texture(name, fit_texture(img, max_texture_side(ctx)), opts)
}

impl Frames {
    /// Retire only GPU preview state; documents, CPU frames and running job leases survive.
    /// Publication checks the same latch while holding the cache lock, so a late GPU frame
    /// cannot restore an invalid texture after this removal.
    pub fn retire_gpu(&self) {
        self.gpu_retired.store(true, Ordering::Release);
        if let Ok(mut cache) = self.cache.lock() {
            let keys: Vec<_> = cache.map.iter().filter_map(|(key, c)| c.img.is_gpu().then_some(*key)).collect();
            for key in keys {
                cache.remove(&key);
            }
            let Cache { map, order, .. } = &mut *cache;
            order.retain(|key| map.contains_key(key));
        }
        if let Some(ctx) = &self.ctx {
            ctx.request_repaint();
        }
    }

    /// Actual native frame-worker capacity, including the OS fallback pool.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn parallelism(&self) -> usize {
        self.pool.as_deref().map_or_else(rayon::current_num_threads, rayon::ThreadPool::current_num_threads)
    }
    #[cfg(target_arch = "wasm32")]
    pub fn parallelism(&self) -> usize {
        self.remote_slots().max(1)
    }
    pub fn set_context(&mut self, ctx: &egui::Context) {
        if self.ctx.is_none() {
            self.ctx = Some(ctx.clone());
        }
    }

    /// The egui context (to request repaints from callbacks).
    pub fn context(&self) -> Option<egui::Context> {
        self.ctx.clone()
    }

    /// The cached frame, which becomes the most recently used.
    pub fn get(&self, k: &FrameKey) -> Option<FrameImage> {
        let mut c = self.cache.lock().ok()?;
        let img = c.map.get(k).map(|c| c.img.clone())?;
        c.touch(k);
        Some(img)
    }

    /// Prefer the exact requested frame. While an edit renders, advance to the newest completed
    /// revision of the same comp, time, scale, view and render options instead of freezing on the
    /// image from before the drag. Input may arrive before the viewer draws on every UI frame,
    /// so even a fast worker cannot always finish the *latest* revision in time.
    ///
    /// Never move backwards when workers finish out of order, and never substitute another time
    /// or view while scrubbing or switching comps. The exact content lookup above also means an
    /// undo can immediately reuse an old cache entry, regardless of its original revision.
    ///
    /// Else the same frame at another scale ([`frames_scale`]), returned with the
    /// key it came from (never stored under `wanted`), until the exact frame is cached.
    pub fn get_for_viewer(&self, wanted: &FrameKey, shown: Option<&FrameKey>) -> Option<(FrameKey, FrameImage)> {
        if let Some(img) = self.get(wanted) {
            self.shown_exact(wanted);
            return Some((*wanted, img));
        }
        self.revision_stand_in(wanted, shown).or_else(|| self.scale_stand_in(wanted))
    }

    /// [`Frames::get_for_viewer`] for a passive viewer: its exact frame doesn't
    /// clear the stand-in record of the same key (`frames_scale::Recent`), which is the main
    /// viewer's (its Resolution readout and cache bars lost it for a UI frame).
    pub fn get_for_passive_viewer(&self, wanted: &FrameKey, shown: Option<&FrameKey>) -> Option<(FrameKey, FrameImage)> {
        if let Some(img) = self.get(wanted) {
            return Some((*wanted, img));
        }
        self.revision_stand_in(wanted, shown).or_else(|| self.scale_stand_in(wanted))
    }

    /// [`Frames::get_for_viewer`]'s newest completed revision (split out).
    fn revision_stand_in(&self, wanted: &FrameKey, shown: Option<&FrameKey>) -> Option<(FrameKey, FrameImage)> {
        let shown = shown?;
        if shown.comp != wanted.comp || shown.frame != wanted.frame || shown.view != wanted.view || shown.revision >= wanted.revision {
            return None;
        }
        let mut c = self.cache.lock().ok()?;
        // For drags only: a playing preview never shows an older revision.
        if c.playhead.is_some() {
            return None;
        }
        let newest = c
            .map
            .keys()
            .filter(|k| {
                k.revision > shown.revision
                    && k.revision < wanted.revision
                    && k.comp == wanted.comp
                    && k.frame == wanted.frame
                    && k.scale == wanted.scale
                    && k.view == wanted.view
                    && k.opts == wanted.opts
            })
            .max_by_key(|k| k.revision)
            .copied()?;
        let img = c.map.get(&newest).map(|c| c.img.clone())?;
        c.touch(&newest);
        Some((newest, img))
    }

    /// The [`comp_content`] identity of `comp` in `project` at `revision` (taken once per
    /// revision). The project is kept while frames of that identity are cached or rendering, so
    /// the comp addresses it hashes can't be reused by other comps meanwhile.
    pub fn content_of(&self, project: &Arc<Project>, revision: u64, comp: ItemId) -> u64 {
        let known = self.identities.lock().ok().and_then(|m| m.get(&(revision, comp.0)).cloned());
        let (id, base) = known.unwrap_or_else(|| {
            let found = self.identity(project, comp);
            if let Ok(mut m) = self.identities.lock() {
                if m.len() > 256 {
                    m.clear();
                }
                m.insert((revision, comp.0), found.clone());
            }
            found
        });
        if let Ok(mut guard) = self.keepers.lock() {
            let (clock, k) = &mut *guard;
            *clock += 1;
            let now = *clock;
            k.entry(id).or_insert_with(|| (now, base.unwrap_or_else(|| project.clone()))).0 = now;
            if k.len() > MAX_KEEPERS {
                let inflight: HashSet<u64> = self.inflight.lock().map(|s| s.iter().map(|f| f.content).collect()).unwrap_or_default();
                if let Ok(mut c) = self.cache.lock() {
                    // Snapshots of identities without frames go; past the limit the least
                    // recently asked for go too, with their frames (a long drag leaves many).
                    let cached: HashSet<u64> = c.map.keys().map(|f| f.content).collect();
                    k.retain(|i, _| *i == id || cached.contains(i) || inflight.contains(i));
                    if k.len() > MAX_KEEPERS {
                        let mut ages: Vec<(u64, u64)> = k.iter().filter(|(i, _)| **i != id && !inflight.contains(i)).map(|(i, (t, _))| (*t, *i)).collect();
                        ages.sort_unstable();
                        let gone: HashSet<u64> = ages.into_iter().take(k.len().saturating_sub(MAX_KEEPERS / 2)).map(|(_, i)| i).collect();
                        k.retain(|i, _| !gone.contains(i));
                        c.drop_contents(&gone);
                    }
                }
            }
        }
        id
    }

    /// The [`comp_content`] identity of `comp` in `project`, or the comp's last new identity when
    /// every comp it draws is the same or draws the same pixels there ([`Comp::same_pixels`]:
    /// only Audio, Lock or Shy switches changed), so toggling those keeps the cached frames.
    /// That identity hashes the addresses of the comps in its project, which is
    /// returned to keep them.
    fn identity(&self, project: &Arc<Project>, comp: ItemId) -> Identity {
        let plain = comp_content(project, comp);
        let Ok(mut bases) = self.bases.lock() else { return (plain, None) };
        // And the last version's Flow Retime markers: removing a Flow Retime
        // layer's last marker (undo, delete) changes its pixels though this version has none.
        let base_flow_markers = bases.get(&comp.0).is_some_and(|(_, b)| project_has_flow_markers(b));
        // Markers can only change pixels through expressions, which read them.
        let flags = frames_identity::ProjectFlags::cached(project); // One walk per project version
        let markers_count = flags.expressions;
        // And layer names, labels and comments only when something reads names.
        let names_count = markers_count;
        // And Flow Retime's `cut` / `hold` markers.
        let markers_count = markers_count || flags.flow_markers;
        // And Flicker / Jolt's Trigger ▸ Sequence Markers (the comp's markers).
        let markers_count = markers_count || flags.beat_markers;
        // Markers are pixels only to the expressions that read them. and to the
        // fork's readers above (Lip Flap, Flow Retime, the last version's Flow Retime markers).
        let markers = project.reads_markers() || markers_count || base_flow_markers;
        // Whose audio is drawn, before or after the edit (a waveform added or removed counts).
        let heard = bases.get(&comp.0).map_or_else(|| project.heard_layers(), |(_, base)| project.heard_layers().union(&base.heard_layers()));
        // Names ignored unless read; a comp with a heard layer (an audio
        // visualiser's source) also compares as upstream does, with that layer's audio.
        let same = |id: ItemId, b: &Comp, c: &Comp| {
            same_pixels_but_names(b, c, markers, names_count)
                && (!c.layers.iter().any(|l| heard.contains(id, l.id)) || b.same_pixels_with(c, markers, &|l| heard.contains(id, l)))
        };
        if let Some((base_id, base)) = bases.get(&comp.0)
            && *base_id != plain
            && comp_content_with(
                project,
                comp,
                project,
                |id, c| match base.item(id).map(|i| &i.kind) {
                    Some(ItemKind::Comp(b)) if Arc::ptr_eq(b, c) || same(id, b, c) => b,
                    _ => c,
                },
                true,
            ) == *base_id
        {
            return (*base_id, Some(base.clone()));
        }
        let prev = bases.get(&comp.0).cloned();
        // Frames move to the new identity only while what it folds beyond the
        // project (the AI models' identities, Remove Background's masks, the drawings, the CJK faces) is
        // as it was: the base's identity taken again is the one it got. A revision bumped for that
        // state alone (`ai_panel`'s watches, a language switch) carried every frame drawn with it.
        let outside_same = || prev.as_ref().is_some_and(|(id, b)| comp_content(b, comp) == *id);
        // One rule moves the frames: upstream's dirty spans below, or, when either
        // version uses what those can't see (`ProjectFlags::fork_rules`), the fork's
        // `frame_migrate` after them. Both at once kept the frames either kept.
        let fork_rules = flags.fork_rules() || prev.as_ref().is_some_and(|(_, b)| frames_identity::ProjectFlags::cached(b).fork_rules());
        // Only comps changed (not the footage, solids or settings they draw): its frames outside
        // the spans the edit reaches (and a frame either side for rounding) keep drawing the same
        // pixels, so a nudge, cut or trim, here or in a precomp, recaches only the frames it
        // touched. Expressions can read anything at any time, so with them a change
        // elsewhere in the project (another comp, an item's name) reaches the frames of the
        // layers that have one.
        let base_comp = |id: ItemId| bases.get(&comp.0).and_then(|(_, base)| base.item(id)).map(|i| &i.kind);
        let base_tree = |id, c| match base_comp(id) {
            Some(ItemKind::Comp(b)) if id == comp || Arc::ptr_eq(b, c) || b.same_pixels_with(c, markers, &|l| heard.contains(id, l)) => b,
            _ => c,
        };
        let base_comps = |id, c| match base_comp(id) {
            Some(ItemKind::Comp(b)) => b,
            _ => c,
        };
        if !fork_rules
            && let Some((base_id, base)) = bases.get(&comp.0)
            && comp_content_with(project, comp, base, base_comps, false) == comp_content_with(base, comp, base, |_, c| c, false)
            && outside_same()
            && let Some(dirty) = dirty_frames(base, project, comp, &heard, comp_content_with(project, comp, base, base_tree, true) != *base_id)
            && let Ok(mut cache) = self.cache.lock()
        {
            cache.carry(*base_id, plain, |f| !dirty.iter().any(|(lo, hi)| (*lo..=*hi).contains(&f)));
            #[cfg(not(target_arch = "wasm32"))]
            if let Ok(mut q) = self.disk_carries.lock() {
                if q.len() >= MAX_KEEPERS {
                    q.pop_front();
                }
                q.push_back(DiskCarry { comp: comp.0, from: base.clone(), to: project.clone(), dirty });
            }
        }
        if bases.len() > MAX_KEEPERS {
            bases.clear();
        }
        bases.insert(comp.0, (plain, project.clone()));
        drop(bases);
        // The cached frames the edit can't have changed move to the new identity.
        if fork_rules
            && outside_same()
            && let Some(prev) = prev
        {
            self.migrate_frames(prev, project, plain, comp);
        }
        (plain, None)
    }

    pub fn is_cached(&self, k: &FrameKey) -> bool {
        self.cache.lock().map(|c| c.map.contains_key(k)).unwrap_or(false)
    }

    pub fn inflight(&self) -> usize {
        self.inflight.lock().map(|s| s.len()).unwrap_or(0)
    }

    /// Frames queued or rendering that the look-ahead still wants: within the
    /// [`Playhead`]'s window (frames the playhead left behind, or another comp's, don't hold up
    /// the frames in front of it), and not cancelled.
    pub fn pending_ahead(&self) -> usize {
        let Ok(q) = self.queue.lock() else { return 0 };
        let wanted = |k: &FrameKey| q.playhead.is_none_or(|p| p.distance(k.comp, k.frame).is_some_and(|d| d < p.window));
        q.jobs.iter().filter(|j| wanted(&j.key)).count() + q.running.iter().filter(|(k, r)| wanted(k) && !r.ticket.cancelled()).count()
    }

    /// Whether a preview plays in real time (every UI frame). Its frames aren't written
    /// to the disk cache: converting and compressing every played frame held the frame workers
    /// the next frames needed, mostly for writes the full write queue then dropped.
    pub fn set_playing(&self, playing: bool) {
        // The play pool, before the first frame that plays asks for it.
        #[cfg(not(target_arch = "wasm32"))]
        if playing {
            self.play_pool.get_or_init(|| frames_reserve::play_pool_reserved(self.parallelism(), self.core_reserved));
        }
        if let Ok(mut q) = self.queue.lock() {
            q.playing = playing;
        }
    }

    /// Where the viewer's playhead is now (every UI frame). Background frames go by
    /// their distance ahead of it in play order (in the frame queue, the AI interpolation queue
    /// and the upscaler); queued ones of its comp outside its window are dropped (the viewer asks
    /// again for what it still wants), and AI frames rendering outside it are cancelled: their
    /// requests that haven't started leave the AI queues and their frame isn't cached.
    pub fn set_playhead(&self, p: Playhead) {
        let Ok(mut q) = self.queue.lock() else { return };
        if q.playhead == Some(p) {
            return;
        }
        q.playhead = Some(p);
        let Ok(mut inf) = self.inflight.lock() else { return };
        let before = q.jobs.len();
        q.jobs.retain(|j| {
            let keep = j.urgent || p.wants(j.key.comp, j.key.frame);
            if !keep {
                inf.remove(&j.key);
                log::debug!(target: "effectcraft::prefetch", "frame {} dropped (outside the playhead's window at {})", j.key.frame, p.frame);
            }
            keep
        });
        drop(inf);
        if q.jobs.len() < before {
            q.parked = q.parked.min(q.jobs.len());
        }
        let ranks: Vec<u64> = q.jobs.iter().map(|j| if j.urgent { effectcraft_engine::render::ai::RANK_VIEWER } else { q.rank_of(&j.key) }).collect();
        for (j, r) in q.jobs.iter().zip(ranks) {
            j.ticket.set_rank(r);
        }
        let running: Vec<(FrameKey, bool, bool)> = q.running.iter().map(|(k, r)| (*k, r.urgent, r.ai)).collect();
        for (k, urgent, ai) in running {
            let rank = q.rank_of(&k);
            let Some(r) = q.running.get(&k) else { continue };
            if urgent {
                continue;
            }
            // A CPU frame can't stop part way: it finishes into the cache.
            if ai && !p.wants(k.comp, k.frame) {
                if !r.ticket.cancelled() {
                    log::debug!(target: "effectcraft::prefetch", "frame {} cancelled (outside the playhead's window at {})", k.frame, p.frame);
                }
                r.cancel.store(true, Ordering::SeqCst);
                r.ticket.cancel();
            } else {
                r.ticket.set_rank(rank);
            }
        }
    }

    /// [`comp_uses_ai`] or heavy optical-flow / vector-smear time effects in `comp`
    /// (comp presence cached by its content identity; when `time` is `Some(t)` and only heavy
    /// time effects are present, active layers are checked at `t`).
    #[allow(dead_code)]
    fn uses_ai(&self, project: &Project, key: &FrameKey) -> bool {
        self.uses_ai_at(project, key, None)
    }

    fn uses_ai_at(&self, project: &Project, key: &FrameKey, time: Option<Tick>) -> bool {
        let any_cached = self.ai_comps.lock().ok().and_then(|m| m.get(&key.content).copied());
        let any = match any_cached {
            Some(v) => v,
            None => {
                let v = comp_uses_ai(project, ItemId(key.comp)) || comp_uses_heavy_time_fx_at(project, ItemId(key.comp), None);
                if let Ok(mut m) = self.ai_comps.lock() {
                    if m.len() > 256 {
                        m.clear();
                    }
                    m.insert(key.content, v);
                }
                v
            }
        };
        if !any || time.is_none() {
            return any;
        }
        comp_uses_ai(project, ItemId(key.comp)) || comp_uses_heavy_time_fx_at(project, ItemId(key.comp), time)
    }

    /// Cached frame numbers of the series of `base` (its comp content, scale, view and render
    /// options) — for the cache bar.
    pub fn cached_frames(&self, base: &FrameKey) -> Vec<i64> {
        let Ok(c) = self.cache.lock() else { return vec![] };
        // From the memo while no frame came or went.
        let series = FrameKey { frame: 0, ..*base };
        let mut memo = self.series_memo.lock().ok();
        if let Some((_, _, v)) = memo.as_ref().and_then(|m| m.iter().find(|(k, g, _)| *k == series && *g == c.generation)) {
            return v.clone();
        }
        let mut v: Vec<i64> = c.map.keys().filter(|k| k.same_series(base)).map(|k| k.frame).collect();
        v.sort_unstable();
        if let Some(m) = memo.as_mut() {
            m.retain(|(k, _, _)| *k != series);
            if m.len() >= 4 {
                m.remove(0);
            }
            m.push((series, c.generation, v.clone()));
        }
        v
    }

    /// Frames of the series of `base` in the disk cache but not in RAM — the blue cache bar.
    /// `opts` are the viewer's render options (part of the disk key). Native queries return
    /// no blue frames until the content key is ready; hashing never blocks timeline painting.
    pub fn disk_frames(&self, src: &RenderSource, base: &FrameKey, range: std::ops::Range<i64>, opts: &RenderOpts) -> Vec<i64> {
        let start = range.start.clamp(0, 100_000);
        let end = range.end.clamp(0, 100_000);
        if start >= end {
            return vec![];
        }
        let remote = self.remote.as_ref().filter(|r| r.disk());
        let contains = |k: u128| match (&src.disk, remote) {
            (Some(dc), _) => dc.contains(disk_cache::Kind::Frame, k),
            (None, Some(r)) => r.disk_contains(k),
            (None, None) => false,
        };
        if src.disk.is_none() && remote.is_none() {
            return vec![];
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.note_disk_series(base.comp, base.scale, base.view ^ opts_hash(opts));
            self.carry_disk(src);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let content = {
            let known = self.content_keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(base.revision, base.comp)).copied();
            let Some(content) = known else {
                self.request_content_key(src.project.clone(), base.revision, base.comp);
                return vec![];
            };
            content
        };
        #[cfg(target_arch = "wasm32")]
        let content = content_key(&self.content_keys, &src.project, base.revision, base.comp);
        let oh = opts_hash(opts);
        // The same question asked again within `DISK_MEMO_SECS` while no frame came or
        // left the RAM cache gets the last answer.
        let query: DiskQuery = (FrameKey { frame: 0, ..*base }, base.revision, (start, end), oh);
        let generation = self.cache.lock().map(|c| c.generation).unwrap_or(0);
        if let Ok(m) = self.disk_memo.lock()
            && let Some((_, _, _, v)) = m.iter().find(|(q, g, at, _)| *q == query && *g == generation && at.elapsed().as_secs_f64() < DISK_MEMO_SECS)
        {
            return v.clone();
        }
        let ram: HashSet<i64> = self.cached_frames(base).into_iter().collect();
        let v: Vec<i64> =
            (start..end).filter(|f| !ram.contains(f)).filter(|f| contains(disk_cache::frame_key(content, *f, base.scale, base.view ^ oh))).collect();
        if let Ok(mut m) = self.disk_memo.lock() {
            m.retain(|(q, ..)| *q != query);
            if m.len() >= 2 {
                m.remove(0);
            }
            m.push((query, generation, web_time::Instant::now(), v.clone()));
        }
        v
    }

    /// The running average of the time a frame takes to render, in ms (0 before the
    /// first): how far ahead of the sound a sequence that drops frames aims its look-ahead.
    pub fn avg_ms(&self) -> f64 {
        self.avg_ms.lock().map(|a| *a).unwrap_or(0.0)
    }

    /// Write the RAM frames of `base`'s series that the disk cache lacks: frames an edit kept
    /// (written under the comp's previous content key) and writes the disk cache dropped. They
    /// are converted on the frame pool, each queued once. `true` while there may be more to
    /// write (a content key being computed, frames being converted): call again soon, since a
    /// refused write is only retried by a later call. Disk keys hash `opts` the way the worker
    /// writes them (`base.opts` also carries the Roto Brush model stamp). Only frames that know
    /// every source file they were made of are written (an entry is checked against them).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn persist_missing(&self, src: &RenderSource, base: &FrameKey, opts: &RenderOpts) -> bool {
        let Some(dc) = src.disk.clone() else { return false };
        let oh = opts_hash(opts);
        self.note_disk_series(base.comp, base.scale, base.view ^ oh);
        self.carry_disk(src);
        // Free disk space leaves the cache (next to) no room: nothing would be stored, so nothing
        // is converted (a refusal doesn't count as a try, so every idle pass would convert them
        // all again). A later idle pass writes them once there is room (`prefs_live::memory_watch`
        // keeps frames coming meanwhile).
        if !dc.accepts_writes() {
            return false;
        }
        let known = self.content_keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(base.revision, base.comp)).copied();
        let Some(content) = known else {
            self.request_content_key(src.project.clone(), base.revision, base.comp);
            return true;
        };
        let (missing, converting): (Vec<(u128, FrameImage, Arc<ReadFiles>, u64)>, bool) = {
            let (Ok(c), Ok(mut queued), Ok(mut written)) = (self.cache.lock(), self.persisted.lock(), self.written.lock()) else { return false };
            if queued.len() > 100_000 {
                queued.clear();
            }
            let limit = dc.limit_bytes();
            if written.0 != limit || written.1.len() > 100_000 {
                *written = (limit, HashMap::new());
            }
            let missing = c
                .map
                .iter()
                .filter(|(k, _)| k.same_series(base))
                .filter_map(|(k, e)| {
                    // Not a provisional frame (drawn with a stand-in)
                    if c.provisional.contains(k) {
                        return None;
                    }
                    // (GPU frames have no CPU pixels to write; a frame that can't name its files
                    // can't be checked when read)
                    let files = e.files.as_ref().filter(|f| f.is_complete() && !e.img.is_gpu())?;
                    // (only with the generation its render started at, for this cache: a frame
                    // made of a file Reload Footage dropped since holds the pixels from before)
                    let since = e.since.as_ref().and_then(|s| s.for_cache(&dc)).filter(|s| !dc.dropped_since(files, *s))?;
                    let dk = disk_cache::frame_key(content, k.frame, k.scale, k.view ^ oh);
                    let tries = written.1.get(&dk).copied().unwrap_or(0);
                    (tries < 2 && !dc.contains(disk_cache::Kind::Frame, dk) && !dc.frame_pending(dk) && queued.insert(dk))
                        .then(|| (dk, e.img.clone(), files.clone(), since))
                })
                .collect();
            (missing, !queued.is_empty())
        };
        if missing.is_empty() {
            return converting;
        }
        let (persisted, written, virtual_id) = (self.persisted.clone(), self.written.clone(), self.virtual_id.clone());
        let work = move || {
            for (dk, img, files, since) in missing {
                // (accepted: the disk cache tracks it until written, and it counts as a try;
                // refused by a full queue: retried, without counting)
                let accepted = put_disk_frame(&dc, dk, &img, &files, virtual_id.as_deref(), since);
                if accepted && let Ok(mut w) = written.lock() {
                    let n = w.1.entry(dk).or_default();
                    *n = n.saturating_add(1);
                }
                if let Ok(mut q) = persisted.lock() {
                    q.remove(&dk);
                }
            }
        };
        match &self.pool {
            Some(pool) => pool.spawn(work),
            None => rayon::spawn(work),
        }
        true
    }

    /// Remember that `comp`'s frames are cached on disk at `scale` with view and options hash
    /// `view` (the most recent [`MAX_DISK_SERIES`]).
    #[cfg(not(target_arch = "wasm32"))]
    fn note_disk_series(&self, comp: u64, scale: u32, view: u64) {
        if let Ok(mut m) = self.disk_series.lock() {
            let v = m.entry(comp).or_default();
            if v.first() != Some(&(scale, view)) {
                v.retain(|s| *s != (scale, view));
                v.insert(0, (scale, view));
                v.truncate(MAX_DISK_SERIES);
            }
        }
    }

    /// Find the frames edits kept ([`Frames::identity`]) on disk under their comps' new content
    /// keys: link each kept frame of every disk series of the comp to its new key, on the frame
    /// pool, oldest edit first.
    #[cfg(not(target_arch = "wasm32"))]
    fn carry_disk(&self, src: &RenderSource) {
        let Some(dc) = src.disk.clone() else { return };
        let pending = |q: &Mutex<VecDeque<DiskCarry>>| q.lock().is_ok_and(|q| !q.is_empty());
        // (called on every paint: one job drains every carry queued meanwhile)
        if !pending(&self.disk_carries) || self.carry_scheduled.swap(true, Ordering::AcqRel) {
            return;
        }
        let (carries, scheduled, series, ctx) = (self.disk_carries.clone(), self.carry_scheduled.clone(), self.disk_series.clone(), self.ctx.clone());
        let work = move || {
            let mut linked = false;
            loop {
                let todo: Vec<DiskCarry> = carries.lock().map(|mut q| q.drain(..).collect()).unwrap_or_default();
                if todo.is_empty() {
                    scheduled.store(false, Ordering::Release);
                    // (a carry queued after the drain and before the store: keep it, unless a new job took it)
                    if pending(&carries) && !scheduled.swap(true, Ordering::AcqRel) {
                        continue;
                    }
                    break;
                }
                for c in todo {
                    // (a panicking carry is skipped: the others still carry, and the flag is
                    // still cleared below)
                    let carry = || {
                        let Some(series) = series.lock().ok().and_then(|m| m.get(&c.comp).cloned()) else { return false };
                        let comp = ItemId(c.comp);
                        let n = c.to.comp(comp).map_or(0, |k| k.frame_rate.frame_at(k.duration)).clamp(0, 100_000);
                        let key = |p: &Project| disk_cache::comp_content_key(p, comp);
                        let (a, b) = (key(&c.from), key(&c.to));
                        if a == b {
                            return false;
                        }
                        let mut linked = false;
                        for f in (0..n).filter(|f| !c.dirty.iter().any(|(lo, hi)| (*lo..=*hi).contains(f))) {
                            for (scale, view) in &series {
                                linked |= dc.link_frame(disk_cache::frame_key(a, f, *scale, *view), disk_cache::frame_key(b, f, *scale, *view));
                            }
                        }
                        linked
                    };
                    linked |= std::panic::catch_unwind(std::panic::AssertUnwindSafe(carry)).unwrap_or(false);
                }
            }
            if linked && let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
        };
        match &self.pool {
            Some(pool) => pool.spawn(work),
            None => rayon::spawn(work),
        }
    }

    /// Queues a background hash of `comp` at `revision`, coalescing rapid edits so only a bounded number of snapshots are kept.
    #[cfg(not(target_arch = "wasm32"))]
    fn request_content_key(&self, project: Arc<Project>, revision: u64, comp: u64) {
        let mut jobs = self.content_key_jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Coalesce rapid edits. One worker hashes at most one revision at a time; retained
        // snapshots are bounded even with multiple timelines open.
        jobs.pending.retain(|(_, _, c)| *c != comp);
        if jobs.pending.len() >= 8 {
            jobs.pending.pop_front();
        }
        jobs.pending.push_back((project, revision, comp));
        if jobs.running {
            return;
        }
        jobs.running = true;
        drop(jobs);
        let (jobs, keys, ctx) = (self.content_key_jobs.clone(), self.content_keys.clone(), self.ctx.clone());
        let work = move || loop {
            let next = {
                let mut jobs = jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let next = jobs.pending.pop_back();
                if next.is_none() {
                    jobs.running = false;
                }
                next
            };
            let Some((project, revision, comp)) = next else { return };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| content_key(&keys, &project, revision, comp))).is_err() {
                log::error!("could not compute a preview disk-cache key; the cache indicator will retry");
            }
            if let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
        };
        match &self.pool {
            Some(pool) => pool.spawn(work),
            None => rayon::spawn(work),
        }
    }

    /// Change the RAM preview cache budget (Settings ▸ Memory & CPU), evicting the oldest
    /// frames when it shrinks.
    pub fn set_budget(&self, bytes: usize) {
        if let Ok(mut c) = self.cache.lock() {
            c.budget = bytes;
            c.evict_to_budget();
        }
    }

    /// Hollistic: continue a budget cut a few frames at a time (the UI calls it every frame);
    /// `true` when the cache is within its budget.
    pub fn trim_step(&self) -> bool {
        self.cache.lock().map(|mut c| c.evict_some(EVICT_STEP)).unwrap_or(true)
    }

    pub fn budget(&self) -> usize {
        self.cache.lock().map(|c| c.budget).unwrap_or(0)
    }

    /// Hollistic: the RAM preview's bytes held now (CPU frames; the memory report).
    pub fn held_bytes(&self) -> usize {
        self.cache.lock().map(|c| c.bytes.saturating_sub(c.gpu_bytes)).unwrap_or(0)
    }

    /// Drops every cached frame and purges the remote server, if there is one.
    pub fn clear(&self) {
        if let Some(r) = &self.remote {
            r.purge();
        }
        if let Ok(mut c) = self.cache.lock() {
            c.map.clear();
            c.scales = Default::default();
            c.provisional.clear();
            c.generation += 1;
            c.order.clear();
            c.bytes = 0;
            c.gpu_bytes = 0;
            c.gpu_budget = c.gpu_ceiling; // The hardware allowance's
            c.gpu_pressure = None;
            c.gpu_adjusted = None;
        }
        // (the disk keys of a revision don't depend on files: a file changed on disk is caught
        // when its frames' entries are read; they are forgotten with the frames all the same)
        if let Ok(mut k) = self.content_keys.lock() {
            k.clear();
        }
    }

    /// The playing preview's position (`None` when no preview plays): evictions spare the frames
    /// it shows next, and queued prefetch frames of its series it no longer reaches are dropped.
    /// The queue's order comes from the fork's [`Frames::set_playhead`].
    pub fn set_preview_playhead(&self, playhead: Option<PreviewPlayhead>) {
        if let Ok(mut c) = self.cache.lock() {
            c.playhead = playhead;
            c.last_playhead = playhead.or(c.last_playhead);
        }
        let Some(p) = playhead else { return };
        let Ok(mut q) = self.queue.lock() else { return };
        let Ok(mut inf) = self.inflight.lock() else { return };
        q.jobs.retain(|j| {
            let gone = !j.urgent && j.key.same_series(&p.series) && p.ahead(&j.key).is_none();
            if gone {
                inf.remove(&j.key);
            }
            !gone
        });
    }

    /// Queue a prefetch frame (no-op if cached or already queued/rendering).
    pub fn request(&self, src: &RenderSource, key: FrameKey, comp: ItemId, t: Tick, opts: RenderOpts) {
        self.request_with(src, key, comp, t, opts, false);
    }

    /// Queue a frame nobody waits for (Cache Frames When Idle). the fork's
    /// scheduler has no preview lanes: it is a prefetch frame, ranked by the playhead (F1) and on
    /// the side `frames_reserve` gives it.
    pub fn request_background(&self, src: &RenderSource, key: FrameKey, comp: ItemId, t: Tick, opts: RenderOpts) {
        self.request_with(src, key, comp, t, opts, false);
    }

    /// Queue the frame the viewer is showing: it jumps ahead of every prefetch job.
    pub fn request_urgent(&self, src: &RenderSource, key: FrameKey, comp: ItemId, t: Tick, opts: RenderOpts) {
        self.request_with(src, key, comp, t, opts, true);
    }

    /// Cancel all queued and running frame jobs (used on device loss so workers stop touching the
    /// retired GPU immediately).
    pub fn cancel_all(&self) {
        let Ok(mut q) = self.queue.lock() else { return };
        let mut inf = self.inflight.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for j in q.jobs.drain(..) {
            j.cancel.store(true, Ordering::SeqCst);
            j.ticket.cancel();
            inf.remove(&j.key);
        }
        q.parked = 0;
        for r in q.running.values() {
            r.cancel.store(true, Ordering::SeqCst);
            r.ticket.cancel();
        }
    }

    /// Wait up to `timeout` for running frame workers to finish (`Worker::release`), returning
    /// the count still running if the deadline expires.
    pub fn drain_running(&self, timeout: std::time::Duration) -> usize {
        let start = web_time::Instant::now();
        loop {
            let n = self.rendering();
            if n == 0 || start.elapsed() >= timeout {
                return n;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// An urgent (viewer) frame is queued or rendering.
    pub fn urgent_pending(&self) -> bool {
        self.queue.lock().map(|q| q.running.values().any(|r| r.urgent) || q.jobs.iter().any(|j| j.urgent)).unwrap_or(false)
    }

    /// Give exports the workers used by automatic preview caching. Already running frames finish
    /// normally; cached frames and explicit viewer requests remain available.
    pub fn suspend_background(&self, suspended: bool) {
        let Ok(mut q) = self.queue.lock() else { return };
        q.background_suspended = suspended;
        if suspended && let Ok(mut inf) = self.inflight.lock() {
            q.jobs.retain(|j| {
                if !j.urgent {
                    j.ticket.cancel();
                    inf.remove(&j.key);
                }
                j.urgent
            });
            q.parked = q.parked.min(q.jobs.len());
        }
    }

    /// Stops the frame workers before the app exits: queued frames are dropped, the viewer's
    /// running frames are called off, and this waits up to `limit` for the frames still
    /// rendering. Rayon's pools don't join their threads, so without it `main` returned while a
    /// worker was still polling or reading back from the GPU, and the exit handlers that tear the
    /// driver's device down crashed it (SIGSEGV or abort at exit). `false` if workers were still
    /// rendering at `limit`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn shutdown(&self, limit: std::time::Duration) -> bool {
        self.closing.store(true, Ordering::SeqCst);
        if let Ok(mut q) = self.queue.lock() {
            let mut inf = self.inflight.lock();
            for j in q.jobs.drain(..) {
                j.ticket.cancel();
                if let Ok(ref mut inf) = inf {
                    inf.remove(&j.key);
                }
            }
            q.parked = 0;
            for r in q.running.values() {
                r.cancel.store(true, Ordering::Relaxed);
                r.ticket.cancel();
            }
        }
        let end = std::time::Instant::now() + limit;
        while self.draining.load(Ordering::SeqCst) > 0 {
            if std::time::Instant::now() >= end {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        true
    }

    fn request_with(&self, src: &RenderSource, key: FrameKey, comp: ItemId, t: Tick, opts: RenderOpts, urgent: bool) {
        use effectcraft_engine::render::ai::RANK_VIEWER;
        // The frame on screen sets the scale evictions keep: a prefetch or a passive viewer at
        // another zoom must not evict the active viewer's frames.
        let cached = self
            .cache
            .lock()
            .map(|mut c| {
                if urgent {
                    c.scale = Some(key.scale);
                }
                c.map.contains_key(&key)
            })
            .unwrap_or(false);
        // A frame drawn with a stand-in is drawn again once due.
        if cached && self.provisional_kept(&key) {
            return;
        }
        let ai = self.uses_ai_at(&src.project, &key, Some(t));
        let Ok(mut q) = self.queue.lock() else { return };
        if q.background_suspended && !urgent {
            return;
        }
        let Ok(mut inf) = self.inflight.lock() else { return };
        // Jobs for an older project revision can never be shown: drop them.
        let before = q.jobs.len();
        q.jobs.retain(|j| j.key.revision >= key.revision);
        if q.jobs.len() < before {
            inf.retain(|k| k.revision >= key.revision || q.running.contains_key(k));
            q.parked = q.parked.min(q.jobs.len());
        }
        if urgent {
            // The comp's earlier viewer frames already rendering become background
            // frames (ranked by the playhead, cancelled outside its window when they wait on the
            // ML worker: `set_playhead`); this frame, if it already renders in the background,
            // goes first in the AI queues.
            let ranks: Vec<(FrameKey, u64)> = q.running.keys().map(|k| (*k, q.rank_of(k))).collect();
            let q_playhead = q.playhead;
            let playing = q.playing;
            let revive = q.reads.get(&key).cloned();
            for (k, rank) in ranks {
                let Some(r) = q.running.get_mut(&k) else { continue };
                if k == key {
                    r.urgent = true;
                    r.ticket.set_rank(RANK_VIEWER);
                    // Called off by a newer viewer frame and wanted again: it
                    // finishes, unless a footage read already came back empty (then it renders
                    // again, as a called-off frame does). `revived` goes first (`JobFootage`).
                    if r.cancel.load(Ordering::SeqCst)
                        && let Some(reads) = &revive
                        && !reads.empty.load(Ordering::SeqCst)
                    {
                        reads.revived.store(true, Ordering::SeqCst);
                        r.cancel.store(false, Ordering::SeqCst);
                        log::debug!(target: "effectcraft::prefetch", "frame {} wanted again: no longer called off", k.frame);
                    }
                } else if k.comp == key.comp {
                    if r.urgent {
                        log::debug!(target: "effectcraft::prefetch", "frame {} superseded by the viewer's frame {}", k.frame, key.frame);
                        r.urgent = false;
                        r.ticket.set_rank(rank);
                        // Upstream #329: a superseded viewer frame of another time is called
                        // off (a movie seeking for it held the decoder the frame under the
                        // pointer waits for). While paused, also cancel superseded viewer frames
                        // immediately so heavy Flow Retime scrubs do not stack behind the playhead.
                        if k.frame != key.frame && (!playing || !q_playhead.is_some_and(|p| p.wants(k.comp, k.frame))) {
                            r.cancel.store(true, Ordering::SeqCst);
                            if r.ai && !r.ticket.cancelled() {
                                log::debug!(
                                    target: "effectcraft::prefetch",
                                    "frame {} cancelled ({})",
                                    k.frame,
                                    if playing { "superseded outside the playhead's window" } else { "superseded while paused" }
                                );
                                r.ticket.cancel();
                            }
                        }
                    }
                    // An AI frame of the comp as it was before an edit
                    // (another content) can't be shown: it stops waiting on the ML worker, as a
                    // frame dropped from the window does (an edit doesn't move the playhead).
                    if r.ai && k.content != key.content && !r.ticket.cancelled() {
                        log::debug!(target: "effectcraft::prefetch", "frame {} cancelled (the comp changed)", k.frame);
                        r.ticket.cancel();
                    }
                }
            }
        }
        if urgent {
            // Only the newest viewer frame is urgent. The comp's earlier viewer frames that
            // haven't started are dropped (scrubbing: rendering every frame the pointer passed
            // would hold the workers the frame under it needs); frames already rendering finish
            // into the cache. During edits the viewer advances through compatible completed
            // revisions; scrubbing holds its last frame until the requested time is in.
            // Other comps' viewer frames become prefetch.
            let suspended = q.background_suspended;
            q.jobs.retain(|j| {
                let superseded = j.key != key && ((j.urgent && j.key.comp == key.comp) || suspended);
                if superseded {
                    j.ticket.cancel();
                    inf.remove(&j.key);
                }
                !superseded
            });
            q.parked = q.parked.min(q.jobs.len());
            let ranks: Vec<u64> = q.jobs.iter().map(|j| if j.key == key { RANK_VIEWER } else { q.rank_of(&j.key) }).collect();
            for (j, rank) in q.jobs.iter_mut().zip(ranks) {
                j.urgent = j.key == key;
                j.ticket.set_rank(rank);
            }
        }
        if !inf.insert(key) {
            return;
        }
        q.seq += 1;
        let seq = q.seq;
        let ticket = Ticket::new(if urgent { RANK_VIEWER } else { q.rank_of(&key) });
        log::debug!(target: "effectcraft::prefetch", "frame {} requested ({}, rank {}, {} queued)", key.frame, if urgent { "viewer" } else { "background" }, ticket.rank(), q.jobs.len());
        q.jobs.push(Job { key, src: src.clone(), comp, t, opts, urgent, seq, ticket, ai, cancel: Arc::default() });
        #[cfg(not(target_arch = "wasm32"))]
        let playing = q.playing;
        drop(inf);
        drop(q);
        #[cfg(not(target_arch = "wasm32"))]
        if self.remote.is_none() {
            let w = self.worker();
            // One spawn per job; each spawn renders whichever queued jobs matter most right now.
            // Then (F1) the tasks parked behind the AI cap start again.
            let job = move || {
                w.drain();
                w.resume_parked();
            };
            self.pools().spawn(playing, job); // On the play pool while playing
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(ctx) = &self.ctx {
            // rendered by `pump` after this UI frame
            ctx.request_repaint();
        }
    }

    /// A render worker sharing this cache's queue, cache and in-flight set.
    fn worker(&self) -> Worker {
        Worker {
            queue: self.queue.clone(),
            cache: self.cache.clone(),
            inflight: self.inflight.clone(),
            ctx: self.ctx.clone(),
            last: self.last_ms.clone(),
            content_keys: self.content_keys.clone(),
            virtual_id: self.virtual_id.clone(),
            gpu_retired: self.gpu_retired.clone(),
            avg: self.avg_ms.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            pools: self.pools(),
            #[cfg(not(target_arch = "wasm32"))]
            closing: self.closing.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            draining: self.draining.clone(),
        }
    }

    /// GPU frames the frame workers read back so far: (past the GPU frame budget,
    /// for the disk cache). The viewer's own readbacks (overlays, pixel readers) aren't here.
    pub fn readbacks_by_cause(&self) -> (u64, u64) {
        self.cache.lock().map(|c| c.readbacks).unwrap_or_default()
    }

    /// The frame pool and the play pool ([`frames_reserve`]).
    #[cfg(not(target_arch = "wasm32"))]
    fn pools(&self) -> frames_reserve::Pools {
        frames_reserve::Pools { full: self.pool.clone(), play: self.play_pool.clone(), started: self.started.clone() }
    }

    /// The threads that render frames at once now: one fewer than
    /// [`Frames::parallelism`] while a preview plays ([`frames_reserve`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn parallelism_now(&self) -> usize {
        let playing = self.queue.lock().map(|q| q.playing).unwrap_or(false);
        self.pools().threads(playing)
    }

    /// Count this preview's frames against `ledger` instead of the process's
    /// in-flight frame budget (tests: a low budget without process-wide state).
    pub fn set_frame_budget(&self, ledger: &'static effectcraft_engine::render::frame_budget::FrameBudget) {
        if let Ok(mut q) = self.queue.lock() {
            q.budget.ledger = ledger;
        }
    }

    /// The frames rendering now.
    pub fn rendering(&self) -> usize {
        self.queue.lock().map(|q| q.running.len()).unwrap_or(0)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn parallelism_now(&self) -> usize {
        self.parallelism()
    }

    /// Browser file table: `id` gives the size and content hash of a path served from memory,
    /// stored with the disk entries of the frames that read it and checked when they are read.
    pub fn set_virtual_id(&mut self, id: Arc<dyn Fn(&str) -> Option<(u64, u64)> + Send + Sync>) {
        self.virtual_id = Some(id);
    }

    /// Render frames with `remote` from now on (`None`: on this thread again).
    pub fn set_remote(&mut self, remote: Option<Arc<dyn RemoteFrames>>) {
        self.remote = remote;
    }

    /// The remote renderer keeps a disk cache (the browser's).
    pub fn remote_disk(&self) -> bool {
        self.remote.as_ref().is_some_and(|r| r.disk())
    }

    /// Whether frames go to a usable [`RemoteFrames`].
    pub fn remote_active(&self) -> bool {
        self.remote.as_ref().is_some_and(|r| r.slots() > 0)
    }

    /// Frames the remote renderer renders at once (0 without one).
    pub fn remote_slots(&self) -> usize {
        self.remote.as_ref().map(|r| r.slots()).unwrap_or(0)
    }

    /// Frames being rendered remotely.
    pub fn remote_busy(&self) -> usize {
        self.remote_busy.lock().map(|b| *b).unwrap_or(0)
    }

    /// Hand queued frames to the remote renderer while it has free slots, most important first
    /// (the viewer's frame, then prefetch in request order; a viewer frame requested while every
    /// slot is busy goes to the first one that frees up). Frames that the GPU compositor can keep
    /// on the GPU render here instead (no readback). Returns how many were started.
    pub fn dispatch_remote(&self) -> usize {
        let Some(remote) = self.remote.clone() else { return 0 };
        let slots = remote.slots();
        let w = self.worker();
        let mut started = 0;
        loop {
            let busy = self.remote_busy();
            if busy >= slots {
                break;
            }
            let job = {
                let Ok(mut q) = self.queue.lock() else { break };
                let Some(job) = q.start_next(false) else { break };
                job
            };
            // The GPU compositor here keeps the frame on the GPU, but runs layer effects on the
            // CPU (this thread can't wait for readbacks): frames with effects go to workers
            // that render them on their own GPU.
            let gpu_here = job.src.gpu.is_some() && job.src.gpu_display && !(remote.gpu() && comp_has_effects(&job.src.project, job.comp));
            if gpu_here {
                let t0 = web_time::Instant::now();
                // (A frame kept on the GPU is not written to the disk cache: its files are not
                // needed.)
                if let Some((img, _files)) = w.render_gpu(&job) {
                    w.finish(&job, img, None, None, t0);
                    continue;
                }
            }
            if let Ok(mut b) = self.remote_busy.lock() {
                *b += 1;
            }
            started += 1;
            let (key, urgent) = (job.key, job.urgent);
            let fw = self.worker();
            let busy = self.remote_busy.clone();
            let t0 = web_time::Instant::now();
            let disk_key = remote.disk().then(|| frame_disk_key(&w.content_keys, &job.src.project, &key, opts_hash(&job.opts)));
            let rj = RemoteJob { project: job.src.project.clone(), revision: key.revision, comp: job.comp, t: job.t, opts: job.opts, disk_key };
            remote.start(
                rj,
                Box::new(move |r: Result<RemoteFrame, String>| {
                    if let Ok(mut b) = busy.lock() {
                        *b = b.saturating_sub(1);
                    }
                    match r {
                        Ok(f) => {
                            let img = egui::ColorImage::from_rgba_premultiplied([f.width as usize, f.height as usize], &f.rgba);
                            fw.finish_key(key, urgent, FrameImage::Cpu(Arc::new(img)), None, None, t0, false);
                        }
                        Err(e) => {
                            // Not rendered (a stale revision, a lost worker): the viewer asks again.
                            log::debug!("remote frame: {e}");
                            fw.release(key);
                        }
                    }
                }),
            );
        }
        started
    }

    /// Render queued frames, most important first. With a usable [`RemoteFrames`] they are only
    /// handed over ([`Frames::dispatch_remote`]); otherwise they render on this thread until the
    /// queue is empty or `budget` has passed (at least one frame). Returns whether frames are
    /// still queued or rendering remotely. Only wasm32 needs this (native frames render on the
    /// pool); elsewhere it does nothing.
    pub fn pump(&self, budget: std::time::Duration) -> bool {
        if cfg!(not(target_arch = "wasm32")) {
            return false;
        }
        if self.remote_active() {
            self.dispatch_remote();
            return self.queue.lock().map(|q| !q.jobs.is_empty()).unwrap_or(false) || self.remote_busy() > 0;
        }
        let t0 = web_time::Instant::now();
        let w = self.worker();
        while w.run_next() {
            if t0.elapsed() >= budget {
                break;
            }
        }
        self.queue.lock().map(|q| !q.jobs.is_empty()).unwrap_or(false)
    }
}

/// Renders queued jobs (on a pool thread, or the UI thread on wasm32).
#[derive(Clone)]
struct Worker {
    queue: Arc<Mutex<Queue>>,
    cache: Arc<Mutex<Cache>>,
    inflight: Arc<Mutex<HashSet<FrameKey>>>,
    ctx: Option<egui::Context>,
    last: Arc<Mutex<f64>>,
    content_keys: ContentKeys,
    virtual_id: Option<Arc<dyn Fn(&str) -> Option<(u64, u64)> + Send + Sync>>,
    gpu_retired: Arc<AtomicBool>,
    /// [`Frames::avg_ms`].
    avg: Arc<Mutex<f64>>,
    /// Where turns go ([`frames_reserve`]).
    #[cfg(not(target_arch = "wasm32"))]
    pools: frames_reserve::Pools,
    #[cfg(not(target_arch = "wasm32"))]
    closing: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    draining: Arc<std::sync::atomic::AtomicUsize>,
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// This pool thread is inside [`Worker::drain`] (rendering a frame).
    static DRAINING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clears [`DRAINING`] and leaves the count of drains ([`Frames::shutdown`] waits for it) when
/// the drain ends, even by a panic.
#[cfg(not(target_arch = "wasm32"))]
struct Draining<'a>(&'a std::sync::atomic::AtomicUsize);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Draining<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
        DRAINING.set(false);
    }
}

impl Worker {
    /// Render queued jobs, most important first, until the queue is empty.
    ///
    /// A pool thread waiting inside a render (on a parallel loop's join) runs other pool work
    /// meanwhile, including the spawns of newer requests: each would start a whole frame render
    /// on top of the one waiting, with all of its buffers. Dragging a layer asks for a new frame
    /// every UI frame, so renders piled up on every thread until memory ran out. A spawn
    /// that lands inside a render returns at once instead; the render below it takes the queued
    /// jobs when it is done, so each thread renders one frame at a time.
    #[cfg(not(target_arch = "wasm32"))]
    fn drain(&self) {
        if DRAINING.replace(true) {
            return;
        }
        self.draining.fetch_add(1, Ordering::SeqCst);
        let _reset = Draining(&self.draining);
        // (`closing` is read after joining the count: `shutdown` sets it before reading the count)
        while !self.closing.load(Ordering::SeqCst) && self.run_next() {}
    }

    /// Render the queued job that matters most right now. `false` when the queue was empty.
    fn run_next(&self) -> bool {
        let Worker { queue, content_keys, .. } = self;
        // On the frame threads, at most `MAX_AI_BACKGROUND` background AI frames.
        let capped = cfg!(not(target_arch = "wasm32"));
        // This job's side counts until the end of its turn.
        #[cfg(not(target_arch = "wasm32"))]
        let _started;
        let job = {
            let Ok(mut q) = queue.lock() else { return false };
            // A frame pool's thread on the other side than playback asks for parks
            // its turn (`resume_parked` hands it to the right pool), and so does a turn while the
            // side's threads' worth of frames render (the other pool's last frames count: a switch
            // never renders more frames at once than the side has threads).
            // And while the other side's frames still render (`frames_reserve`).
            #[cfg(not(target_arch = "wasm32"))]
            if frames_reserve::wrong_side(q.playing, self.pools.reserve())
                || self.pools.reserve() && (q.running.len() >= self.pools.threads(q.playing) || self.pools.other_side_busy(q.playing))
            {
                if !q.jobs.is_empty() {
                    q.parked += 1;
                }
                return false;
            }
            match q.start_next(capped) {
                Some(job) => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        _started = self.pools.start(q.playing);
                    }
                    job
                }
                None => {
                    if !q.jobs.is_empty() {
                        q.parked += 1;
                    }
                    return false;
                }
            }
        };
        let t0 = web_time::Instant::now();
        // The job's timings, when the perf log is on.
        let perf = log::log_enabled!(target: "effectcraft::perf", log::Level::Debug).then(|| self.reads(&job.key));
        // (the drop generation before the frame reads anything: File ▸ Reload Footage meanwhile
        // makes what it read from a reloaded file stale)
        let disk =
            job.src.disk.as_ref().map(|dc| (dc.clone(), frame_disk_key(content_keys, &job.src.project, &job.key, opts_hash(&job.opts)), dc.drop_generation()));
        let from_disk = disk.as_ref().and_then(|(dc, k, _)| self.disk_frame(dc, *k, &job));
        let disk_hit = from_disk.is_some();
        // `files`: the source files the frame was made of (see `render::reads`).
        let (ci, files) = match from_disk {
            Some(hit) => hit,
            // The AI queues read the job's ticket on this thread.
            None => match effectcraft_engine::render::ai::with_ticket(job.ticket.clone(), || self.render_guarded(&job)) {
                // A cancelled frame's AI requests fell back: not cached; the viewer
                // asks for it again when it still wants it.
                // Or it was asked for again after a read was called off.
                Some(_) if job.ticket.cancelled() || job.cancel.load(Ordering::SeqCst) || self.reads(&job.key).lost() => {
                    log::debug!(target: "effectcraft::prefetch", "frame {} finished cancelled (not cached)", job.key.frame);
                    self.release(job.key);
                    return true;
                }
                Some(rendered) => rendered,
                // Called off (frames it read may be missing) or failed: not cached, and not
                // "in progress" forever: the viewer asks for it again.
                None => {
                    // Not "in progress" forever: the viewer asks for it again.
                    self.release(job.key);
                    return true;
                }
            },
        };
        log::debug!(target: "effectcraft::prefetch", "frame {} finished in {:.0} ms", job.key.frame, t0.elapsed().as_secs_f64() * 1000.0);
        if let Some(reads) = &perf {
            perf_log(&job.key, reads, disk_hit, ci.is_gpu(), t0);
        }
        // A frame whose reads were called off says nothing about the comp's cost
        // (as the timings); asked before `finish` releases its reads.
        let timed = !disk_hit && !job.footage(self.reads(&job.key)).called_off();
        let mut files = files;
        if let Some((dc, _, since)) = &disk
            && dc.dropped_since(&files, *since)
        {
            // Made of a file as it was before File ▸ Reload Footage dropped it: shown, but its
            // list can't vouch for it, so neither this worker nor `persist_missing` stores it.
            files.mark_incomplete();
        }
        let files = Arc::new(files);
        // Publish the shared frame and wake the viewer before optional RGBA conversion
        // and compression. Persistence still runs on this worker, using the same snapshot.
        let since = disk.as_ref().map(|(dc, _, since)| DiskSince::of(dc, *since));
        self.finish(&job, ci.clone(), Some(files.clone()), since, t0);
        if timed {
            Frames::note_render_of(&self.cache, &job.key, &ci, t0); // GPU frames up to their finish
        }
        // Skip synchronous GPU readback when queued playback/pre-render frames wait; still
        // persist CPU frames whenever not playing so disk cache stays up to date.
        let (playing, queued) = self.queue.lock().map(|q| (q.playing, !q.jobs.is_empty())).unwrap_or((false, false));
        if !disk_hit
            && !playing
            && !job.ticket.is_provisional() // A frame of a pending depth map isn't kept
            && job.ticket.failures() == 0 // Nor one whose AI step failed
            && let Some((dc, k, since)) = &disk
        {
            // A frame kept on the GPU is read back for it (the desktop), except when queued
            // work waits behind this thread (avoids stalling the queue).
            let skip_gpu = matches!(ci, FrameImage::Gpu(_)) && queued;
            let read_back = if skip_gpu {
                None
            } else {
                match &ci {
                    FrameImage::Gpu(f) => job.src.gpu.as_ref().filter(|_| cfg!(not(target_arch = "wasm32"))).and_then(|g| {
                        if let Ok(mut c) = self.cache.lock() {
                            c.readbacks.1 += 1;
                        }
                        let rgba = g.within_memory(|| g.read_display(f)).ok().flatten()?; // Scoped (`demote_gpu`)
                        Some(FrameImage::Cpu(Arc::new(egui::ColorImage::from_rgba_premultiplied([f.width as usize, f.height as usize], &rgba))))
                    }),
                    _ => None,
                }
            };
            if !skip_gpu
                && put_disk_frame(dc, *k, read_back.as_ref().unwrap_or(&ci), &files, self.virtual_id.as_deref(), *since)
                && let Some(ctx) = &self.ctx
            {
                ctx.request_repaint();
            }
        }
        true
    }

    /// The frame of `job` from the disk cache (key `k`), if its entry is there and the source
    /// files it lists are unchanged (checked here, on the frame worker: a few `metadata` calls
    /// for that frame's files). An entry whose files changed is deleted: the frame renders again
    /// and its new entry replaces it.
    fn disk_frame(&self, dc: &DiskCache, k: u128, job: &Job) -> Option<(FrameImage, ReadFiles)> {
        let virtual_id = self.virtual_id.as_deref();
        // Half-float frames (32 bpc) have entries of their own (their key has the options).
        if job.opts.skip_hdr_step {
            let (f, files) = dc.get_frame_f16(k, virtual_id)?;
            let encoding = effectcraft_engine::viewer::FrameEncoding::of(&job.src.project.settings, true);
            Some((FrameImage::CpuF16(Arc::new(F16Frame::from_bits(f.width, f.height, f.rgba, encoding))), files))
        } else {
            let (f, files) = dc.get_frame(k, virtual_id)?;
            Some((FrameImage::Cpu(Arc::new(egui::ColorImage::from_rgba_premultiplied([f.width as usize, f.height as usize], &f.rgba))), files))
        }
    }

    /// Store a finished frame (with the source files it was made of, when known) and release its
    /// job.
    fn finish(&self, job: &Job, img: FrameImage, files: Option<Arc<ReadFiles>>, since: Option<DiskSince>, t0: web_time::Instant) {
        let gpu = img.is_gpu();
        self.finish_key(job.key, job.urgent, img, files, since, t0, job.ticket.is_provisional());
        // GPU frames past their budget become CPU frames.
        if let Some(g) = job.src.gpu.as_ref().filter(|_| gpu) {
            if let Ok(mut c) = self.cache.lock() {
                // Kept viewer textures count in the budget. They yield
                // to the frames (the room the frames leave, at most a quarter of it, `KEPT_SHARE`).
                // Counted first, they pushed frames out: a 1 s 4K work area cached on the GPU
                // (about the whole budget) had frames read back, then uploaded again by the UI
                // thread when they played; with a budget of a few frames every GPU frame was.
                let room = c.gpu_budget.saturating_sub(c.gpu_bytes).min(c.gpu_budget / KEPT_SHARE);
                c.gpu_kept = g.trim_display_free(room);
                if !c.demote {
                    c.evict_gpu();
                }
            }
            self.demote_gpu(g);
        }
    }

    /// Read the oldest GPU frames past their budget back into CPU frames (desktop; the
    /// browser drops them as before). Outside the cache's lock: the viewer keeps drawing meanwhile.
    fn demote_gpu(&self, g: &Gpu) {
        let todo = match self.cache.lock() {
            Ok(mut c) if c.demote => c.gpu_frames_to_read_back(),
            _ => return,
        };
        for (k, f) in todo {
            // In the GPU attempt's error scopes: the readback's staging buffer
            // can fail to allocate just when frames go over their GPU budget, and unscoped that
            // error reached the device's uncaptured handler (a frame-thread panic in the harness,
            // the GPU compositor retired in the app). A failed read drops the frame, as before.
            let img = g
                .within_memory(|| g.read_display(&f))
                .ok()
                .flatten()
                .map(|b| Arc::new(egui::ColorImage::from_rgba_premultiplied([f.width as usize, f.height as usize], &b)));
            if let Ok(mut c) = self.cache.lock() {
                c.readbacks.0 += 1;
                c.demoted(k, &f, img);
            }
        }
    }

    /// Stores a finished frame in the cache with its read files, records the render time for urgent jobs, then releases the job.
    /// `provisional`: drawn with a stand-in (marked before the job's release).
    #[allow(clippy::too_many_arguments)]
    fn finish_key(
        &self,
        key: FrameKey,
        urgent: bool,
        img: FrameImage,
        files: Option<Arc<ReadFiles>>,
        since: Option<DiskSince>,
        t0: web_time::Instant,
        provisional: bool,
    ) {
        frames_renders::note(&key);
        if urgent && let Ok(mut l) = self.last.lock() {
            *l = t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Ok(mut a) = self.avg.lock() {
            *a = average_ms(*a, t0.elapsed().as_secs_f64() * 1000.0);
        }
        if let Ok(mut c) = self.cache.lock()
            && (!img.is_gpu() || !self.gpu_retired.load(Ordering::Acquire))
        {
            c.insert_with(key, img, files, since);
            Worker::mark_provisional(&mut c, key, provisional); // Before the release
        }
        self.release(key);
    }

    /// The job of `key` is no longer queued or running (rendered or dropped).
    fn release(&self, key: FrameKey) {
        if let Ok(mut inf) = self.inflight.lock() {
            inf.remove(&key);
        }
        if let Ok(mut q) = self.queue.lock() {
            q.running.remove(&key);
            q.reads.remove(&key);
            q.budget.release(&key); // Its frame memory goes back
        }
        if let Some(ctx) = &self.ctx {
            ctx.request_repaint();
        }
    }

    /// Give the turns of pool tasks that parked while background AI frames were at
    /// their limit to new pool tasks, as many as may start now (each drains the queue, as a
    /// request's task does). Not run on this thread: it may be waiting inside another frame's
    /// parallel work (rayon runs other tasks while it waits), and a run of jobs here held that
    /// frame back for as long as jobs kept coming (a viewer frame never finished during playback).
    #[cfg(not(target_arch = "wasm32"))]
    fn resume_parked(&self) {
        let (n, playing) = {
            let Ok(mut q) = self.queue.lock() else { return };
            // No more turns than waiting frames (a drain may have rendered
            // the frames parked turns were waiting for).
            q.parked = q.parked.min(q.jobs.len());
            let n = q.parked.min(q.startable());
            // No more turns than the side has free threads (`run_next`).
            // None while the other side's frames render: the last of them hands
            // the turns over when it is done (its thread parks and comes here).
            let n = if !self.pools.reserve() {
                n
            } else if self.pools.other_side_busy(q.playing) {
                0
            } else {
                n.min(self.pools.threads(q.playing).saturating_sub(q.running.len()))
            };
            q.parked -= n;
            (n, q.playing)
        };
        for _ in 0..n {
            let w = self.clone();
            // On a pool thread this spawns on its pool.
            // And drains as a request's task does : a
            // request's task that landed inside a render gave its turn to that render's drain,
            // so fewer turns park than frames wait, and a one-job turn stranded the rest.
            // On the pool of the side playback asks for (`frames_reserve`).
            self.pools.spawn(playing, move || {
                w.drain();
                w.resume_parked();
            });
        }
    }

    /// [`Worker::render_job`], again on the CPU if it panicked (the panic hook has logged it);
    /// `None` if that panicked too. With the source files the frame was made of.
    /// The footage reads of the running job of `key` ([`Reads`]).
    fn reads(&self, key: &FrameKey) -> Arc<Reads> {
        self.queue.lock().ok().and_then(|q| q.reads.get(key).cloned()).unwrap_or_default()
    }

    fn render_guarded(&self, job: &Job) -> Option<(FrameImage, ReadFiles)> {
        // Hollistic: a frame whose memory can't be had now isn't started (its buffers' allocations
        // would abort the app): not cached, the viewer asks for it again, by when the memory-pressure
        // watcher has emptied caches.
        let bytes = self.queue.lock().map(|q| q.budget.job_bytes(job)).unwrap_or(0);
        if !effectcraft_engine::render::frame_budget::headroom_for(bytes) {
            log::warn!("frame {} waits: its {} MB can't be had now (low memory)", job.key.frame, bytes >> 20);
            return None;
        }
        let attempt = |gpu: bool| {
            let files = ReadLog::new();
            let img = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.render_job(job, gpu, &files))).ok()?;
            Some((img, files.into_files()))
        };
        let img = attempt(true).or_else(|| {
            log::error!("a frame render panicked (frame {})", job.key.frame);
            job.src.gpu.as_ref().and_then(|_| attempt(false))
        });
        // A preview frame is done: the GPU pool ages the sizes it did not ask for.
        if let Some(g) = &job.src.gpu {
            effectcraft_engine::render::Accelerator::frame_end(g);
        }
        img
    }

    /// A failed scoped attempt retries on CPU. Retired contexts cannot recover by reducing
    /// their budget; only a healthy device's allocation failure uses the upstream backoff.
    fn gpu_attempt_failed(&self, gpu: &Gpu, e: &effectcraft_gpu::ScopeError) {
        if gpu.context().check_health().is_err() {
            log::warn!("the GPU context is retired ({e}); the frame renders on the CPU");
            return;
        }
        // A validation error (an invalid or oversized texture) says nothing about
        // video memory: the frame renders on the CPU and the GPU frame budget stays.
        if !e.is_out_of_memory() {
            log::warn!("{} ({e}); the frame renders on the CPU", e.kind());
            return;
        }
        log::warn!("the GPU ran out of memory ({e}); the frame renders on the CPU and fewer GPU frames are kept");
        if let Ok(mut c) = self.cache.lock() {
            c.gpu_out_of_memory();
        }
    }

    /// Tells the cache that a GPU render succeeded.
    fn gpu_succeeded(&self) {
        if let Ok(mut c) = self.cache.lock() {
            c.gpu_succeeded();
        }
    }

    /// Whether GPU rendering is available and has not been retired.
    fn gpu_ready(&self) -> bool {
        !self.gpu_retired.load(Ordering::Acquire) && self.cache.lock().is_ok_and(|c| c.gpu_ready())
    }

    /// The frame on the GPU, kept there for the viewer, if the compositor can do it alone, with
    /// the source files it was made of.
    fn render_gpu(&self, job: &Job) -> Option<(FrameImage, ReadFiles)> {
        if !self.gpu_ready() {
            return None;
        }
        let g = job.src.gpu.as_ref()?;
        let footage = job.footage(self.reads(&job.key));
        let files = ReadLog::new();
        let mut r = Renderer::new(&job.src.project, &footage, job.opts);
        r.expr = job.src.expr.as_deref();
        r.cache = Some(&job.src.layer_cache);
        r.reads = Some(&files);
        r.accel = Some(g as &dyn effectcraft_engine::render::Accelerator);
        r.active_accel()?;
        // `within_scopes`: which error it was (`gpu_attempt_failed`).
        let f = g.within_scopes(|| g.render_display(&r, job.comp, job.t));
        effectcraft_engine::render::Accelerator::frame_end(g);
        match f {
            Ok(f) => {
                if f.is_some() {
                    self.gpu_succeeded();
                }
                f.map(|f| (FrameImage::Gpu(Arc::new(f)), files.into_files()))
            }
            Err(e) => {
                self.gpu_attempt_failed(g, &e);
                None
            }
        }
    }

    /// Render a frame; `gpu: false` keeps it off the GPU compositor. The source files it reads
    /// are noted in `files` (a GPU attempt that falls back to the CPU notes both renders').
    fn render_job(&self, job: &Job, gpu: bool, files: &ReadLog) -> FrameImage {
        let footage = job.footage(self.reads(&job.key));
        let mut r = Renderer::new(&job.src.project, &footage, job.opts);
        r.expr = job.src.expr.as_deref();
        r.reads = Some(files);
        let gpu_allowed = gpu && self.gpu_ready();
        // A failed GPU attempt may have populated intermediate entries before its scope
        // reported failure. The CPU retry must compute its own pixels from the snapshot.
        r.cache = gpu_allowed.then_some(job.src.layer_cache.as_ref());
        let gpu = job.src.gpu.as_ref().filter(|_| gpu_allowed);
        r.accel = gpu.map(|g| g as &dyn effectcraft_engine::render::Accelerator);
        // The GPU leaves the frame in a texture for the viewer; otherwise (Software Only, no
        // adapter, or a frame the GPU cannot finish here) the CPU renders it.
        // Auto (Mercury GPU Acceleration) shows each comp on whichever compositor measured
        // faster for it (light comps composite faster on the CPU).
        if let (Some(g), Some(a)) = (gpu, r.active_accel())
            && job.src.gpu_display
        {
            // The browser cannot wait for the GPU to time it (and its CPU path is slow): always
            // the GPU there.
            let auto = if cfg!(target_arch = "wasm32") { None } else { r.frame_auto(a, job.comp, true) };
            // Only the frames Auto measures wait for the GPU, each for its own
            // submission (waiting for the whole device counted every other thread's frames).
            // One choice per frame, on upstream's ticket: every exit that
            // doesn't record ends the frame, unmeasured GPU frames included (`unmeasured`), so the
            // frames counted as running on each side (`AutoPick::record`) come back down.
            let (mut ticket, measured) = match auto.map(|(p, key)| p.ticket_measuring(key)) {
                Some((t, m)) => (Some(t), m),
                None => (None, false),
            };
            if ticket.as_ref().is_none_or(AutoTicket::gpu) {
                // While a preview plays, recorded once fewer than
                // `MAX_GPU_IN_FLIGHT` viewer frames are in flight: the job's time then includes
                // the wait, so Adaptive sees what a GPU-bound comp really costs.
                // Auto's measured time starts after it. Not while stopped: idle caching keeps its
                // throughput (a capped queue drained between frames: fx-1080 cached ~30 % slower).
                #[cfg(not(target_arch = "wasm32"))]
                if self.queue.lock().map(|q| q.playing).unwrap_or(false) {
                    g.wait_display_room(MAX_GPU_IN_FLIGHT);
                }
                let t0 = web_time::Instant::now();
                // `within_scopes`: which error it was (`gpu_attempt_failed`).
                match g.within_scopes(|| g.render_display(&r, job.comp, job.t)) {
                    Ok(Some(f)) => {
                        self.gpu_succeeded();
                        footage.reads.record_us.store(micros(t0), Ordering::Relaxed);
                        if let Some(t) = ticket.take() {
                            if measured {
                                // Time the GPU's work, not just its recording.
                                g.wait_frame(&f);
                                if g.context().check_health().is_err() {
                                    drop(t);
                                    return self.render_job(job, false, files);
                                }
                                // A called-off frame's reads came back empty: its
                                // time says nothing about the comp (dropped: ended unmeasured).
                                if !footage.called_off() {
                                    t.record(t0.elapsed().as_secs_f64() * 1000.0);
                                    footage.reads.gpu_us.store(micros(t0), Ordering::Relaxed);
                                }
                            } else {
                                t.unmeasured();
                            }
                        }
                        return FrameImage::Gpu(Arc::new(f));
                    }
                    Ok(None) => {
                        if let Some(t) = &mut ticket {
                            t.declined();
                        }
                    }
                    Err(e) => {
                        drop(ticket.take());
                        self.gpu_attempt_failed(g, &e);
                        return self.render_job(job, false, files);
                    }
                }
            }
            let t0 = web_time::Instant::now();
            // In the GPU attempt's scopes: Auto's CPU side runs layer effects on the
            // GPU (`Accelerator::effects`). One that failed renders on the CPU, and the frame is
            // rendered again without the GPU (as a failed GPU frame is), not timed for Auto.
            let img = match g.within_scopes(|| r.comp_frame_cpu(job.comp, job.t)) {
                Ok(img) => display_frame(img, &job.src.project, &job.opts),
                Err(e) => {
                    drop(ticket.take());
                    self.gpu_attempt_failed(g, &e);
                    return self.render_job(job, false, files);
                }
            };
            // Not for a called-off frame (see above; dropped: ended unmeasured).
            if let Some(t) = ticket
                && !footage.called_off()
            {
                t.record(t0.elapsed().as_secs_f64() * 1000.0);
            }
            return img;
        }
        if let Some(g) = gpu {
            // The GPU composites and the frame is read back.
            // `within_scopes`: which error it was (`gpu_attempt_failed`).
            return match g.within_scopes(|| r.comp_frame(job.comp, job.t)) {
                Ok(img) => {
                    self.gpu_succeeded();
                    display_frame(img, &job.src.project, &job.opts)
                }
                Err(e) => {
                    self.gpu_attempt_failed(g, &e);
                    self.render_job(job, false, files)
                }
            };
        }
        display_frame(r.comp_frame(job.comp, job.t), &job.src.project, &job.opts)
    }
}

struct Job {
    key: FrameKey,
    src: RenderSource,
    comp: ItemId,
    t: Tick,
    opts: RenderOpts,
    urgent: bool,
    seq: u64,
    /// Its place in line in the AI queues and whether it's still wanted.
    ticket: Arc<Ticket>,
    /// It waits on the ML worker ([`comp_uses_ai`]).
    ai: bool,
    /// Set when the viewer no longer waits for this frame (see [`Frames::request_urgent`]).
    cancel: Arc<AtomicBool>,
}

impl Job {
    /// The footage this job's render reads, called off with the job. its empty
    /// reads noted in `reads`.
    fn footage(&self, reads: Arc<Reads>) -> JobFootage<'_> {
        JobFootage { inner: CancellableFootage { inner: self.src.footage.as_ref(), cancel: self.cancel.clone() }, reads }
    }
}

/// A job a thread renders.
struct Running {
    ticket: Arc<Ticket>,
    /// The viewer's frame (a newer one makes it a background frame).
    urgent: bool,
    ai: bool,
    /// Calls the render off (a newer viewer frame the playhead's window doesn't need it for).
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct Queue {
    jobs: Vec<Job>,
    background_suspended: bool,
    running: HashMap<FrameKey, Running>,
    seq: u64,
    /// Where the viewer's playhead is ([`Frames::set_playhead`]).
    playhead: Option<Playhead>,
    /// Pool tasks that found only background AI frames while [`MAX_AI_BACKGROUND`]
    /// ran: a job that finishes spawns new tasks in their place ([`Worker::resume_parked`]).
    parked: usize,
    /// A preview plays in real time ([`Frames::set_playing`]): finished frames skip the
    /// disk cache.
    playing: bool,
    /// What the running jobs' footage reads did ([`Reads`]).
    reads: HashMap<FrameKey, Arc<Reads>>,
    /// The in-flight frame budget and the running frames' permits ([`frames_budget`]).
    budget: frames_budget::Admission,
}

/// What a running job's footage reads did, so a frame called off by a newer viewer
/// frame and then asked for again can finish instead of rendering again from the start.
#[derive(Debug, Default)]
struct Reads {
    /// A frame read came back empty (called off, or no frame there).
    empty: AtomicBool,
    /// Called off, then asked for again: its `cancel` was cleared.
    revived: AtomicBool,
    /// For the `effectcraft::perf` log ([`perf_log`]): time spent in footage reads
    /// (µs, summed over the threads reading), recording the GPU frame (µs, layer uploads
    /// included) and the GPU's own time (µs, measured frames only; 0: not measured).
    decode_us: std::sync::atomic::AtomicU64,
    record_us: std::sync::atomic::AtomicU64,
    gpu_us: std::sync::atomic::AtomicU64,
}

/// Microseconds since `t0`.
fn micros(t0: web_time::Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// One `effectcraft::perf` debug line per finished frame: where its time went.
/// `composite` is the render time outside footage reads (approximate when reads run in
/// parallel); `gpu` is the GPU's own time, `-` when Auto didn't measure the frame.
fn perf_log(key: &FrameKey, reads: &Reads, disk_hit: bool, gpu: bool, t0: web_time::Instant) {
    let ms = |us: u64| us as f64 / 1000.0;
    let total = micros(t0);
    let decode = reads.decode_us.load(Ordering::Relaxed);
    let measured = reads.gpu_us.load(Ordering::Relaxed);
    let gpu_ms = if measured > 0 { format!("{:.1} ms", ms(measured)) } else { "-".into() };
    log::debug!(
        target: "effectcraft::perf",
        "frame {} of comp {}: total {:.1} ms, {}, decode wait {:.1} ms, composite {:.1} ms, record+upload {:.1} ms, gpu {gpu_ms}",
        key.frame,
        key.comp,
        ms(total),
        if disk_hit { "disk cache hit" } else if gpu { "GPU" } else { "CPU" },
        ms(decode),
        ms(total.saturating_sub(decode)),
        ms(reads.record_us.load(Ordering::Relaxed)),
    );
}

impl Reads {
    /// A read of a revived job may have been called off: nothing of it may be kept.
    fn lost(&self) -> bool {
        self.revived.load(Ordering::SeqCst) && self.empty.load(Ordering::SeqCst)
    }
}

/// A job's footage ([`CancellableFootage`]) noting empty frame reads in [`Reads`].
struct JobFootage<'a> {
    inner: CancellableFootage<'a>,
    reads: Arc<Reads>,
}

impl JobFootage<'_> {
    /// `read`, timed (`decode_us`).
    fn read(&self, read: impl FnOnce() -> Option<Arc<effectcraft_engine::render::Image>>) -> Option<Arc<effectcraft_engine::render::Image>> {
        let t0 = web_time::Instant::now();
        let img = read();
        self.reads.decode_us.fetch_add(micros(t0), Ordering::Relaxed);
        if img.is_none() {
            self.reads.empty.store(true, Ordering::SeqCst);
        }
        img
    }
}

impl FootageSource for JobFootage<'_> {
    fn frame(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, t: Tick) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.read(|| self.inner.frame(item, footage, t))
    }
    // upstream's 8-bit levels and read files go through too (a forgotten
    // `recording` marks every render through this source incomplete: never kept on disk).
    fn frame8(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        t: Tick,
        float: effectcraft_engine::render::FloatCurve,
    ) -> Option<Arc<disk_cache::Frame8>> {
        // (timed; `None` is no empty read: the renderer then takes the float frame)
        let t0 = web_time::Instant::now();
        let fr = self.inner.frame8(item, footage, t, float);
        self.reads.decode_us.fetch_add(micros(t0), Ordering::Relaxed);
        fr
    }
    fn recording(&self, reads: &effectcraft_engine::render::reads::ReadLog, f: &mut dyn FnMut()) {
        self.inner.recording(reads, f)
    }
    fn frame_reduced(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        t: Tick,
        level: u8,
    ) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.read(|| self.inner.frame_reduced(item, footage, t, level))
    }
    fn frame_at_size(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        t: Tick,
        w: u32,
        h: u32,
    ) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.read(|| self.inner.frame_at_size(item, footage, t, w, h))
    }
    fn frame_with(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        t: Tick,
        size: Option<(u32, u32)>,
        float: effectcraft_engine::render::FloatCurve,
    ) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.read(|| self.inner.frame_with(item, footage, t, size, float))
    }
    fn audio(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.inner.audio(item, footage, t, frames, rate)
    }
    fn audio_track(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.inner.audio_track(item, footage, track, t, frames, rate)
    }
    fn model(&self, item: ItemId, footage: &effectcraft_engine::project::Footage) -> Option<Arc<effectcraft_model::Model>> {
        self.inner.model(item, footage)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.inner.set_cache_budget(bytes)
    }
    fn purge(&self) {
        self.inner.purge()
    }
    fn forget(&self, path: &str) {
        self.inner.forget(path)
    }
    fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        self.inner.set_conform_folder(folder)
    }
    fn set_hardware_decode(&self, on: effectcraft_render::HardwareDecode) {
        self.inner.set_hardware_decode(on)
    }
    fn cache_budget(&self) -> Option<usize> {
        self.inner.cache_budget()
    }
    fn vector_frame(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, scale: f64) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.inner.vector_frame(item, footage, scale)
    }
    fn cancellable(&self, cancel: &Arc<AtomicBool>, f: &mut dyn FnMut()) {
        self.inner.cancellable(cancel, f)
    }
    fn called_off(&self) -> bool {
        // (`revived` is set before `cancel` is cleared: one of the two shows a lost read)
        self.inner.cancel.load(Ordering::SeqCst) || self.reads.lost() || self.inner.called_off()
    }
    fn problem(&self, footage: &effectcraft_engine::project::Footage) -> Option<String> {
        self.inner.problem(footage)
    }
    // Forwarded too (the default would bypass the pool's own); not a frame of
    // this job's render, so not noted in `reads`.
    fn thumbnail_at(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        t: Tick,
        max_side: u32,
    ) -> Option<Arc<effectcraft_engine::render::Image>> {
        self.inner.thumbnail_at(item, footage, t, max_side)
    }
    fn audio_native(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        self.inner.audio_native(item, footage, track, t, seconds)
    }
    fn warm(&self, item: ItemId, footage: &effectcraft_engine::project::Footage, t: Tick, level: u8, float: effectcraft_engine::render::FloatCurve) -> bool {
        self.inner.warm(item, footage, t, level, float)
    }
    fn decode_ahead(
        &self,
        item: ItemId,
        footage: &effectcraft_engine::project::Footage,
        times: &[Tick],
        level: u8,
        size: Option<(u32, u32)>,
        float: effectcraft_engine::render::FloatCurve,
    ) {
        self.inner.decode_ahead(item, footage, times, level, size, float)
    }
    // And the fork's conformed audio and decode counters.
    fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        self.inner.conformed_path(path, rate)
    }
    fn decode_counters(&self) -> Option<effectcraft_engine::render::DecodeCounters> {
        self.inner.decode_counters()
    }
}

/// Background frames that wait on the ML worker rendering at once. More only
/// queued behind the one GPU, holding decoded frames and blocking newer work.
const MAX_AI_BACKGROUND: usize = 2;

impl Queue {
    /// The job that matters most: urgent first (newest), then (F1) the background frame
    /// nearest the playhead in play order ([`Ticket::rank`]), then in request order. Background
    /// AI frames only when `ai_ok`.
    fn pick(jobs: &[Job], ai_ok: bool) -> Option<usize> {
        Self::pick_where(jobs, ai_ok, &|_| true)
    }

    /// [`Queue::pick`] among the jobs `take` takes.
    fn pick_where(jobs: &[Job], ai_ok: bool, take: &dyn Fn(&Job) -> bool) -> Option<usize> {
        jobs.iter()
            .enumerate()
            .filter(|(_, j)| (j.urgent || ai_ok || !j.ai) && take(j))
            .min_by_key(|(_, j)| (!j.urgent, if j.urgent { u64::MAX - j.seq } else { j.ticket.rank() }, j.seq))
            .map(|(i, _)| i)
    }

    /// Background AI frames may start ([`MAX_AI_BACKGROUND`]).
    fn ai_room(&self) -> bool {
        self.ai_running() < MAX_AI_BACKGROUND
    }

    /// Background AI / heavy-flow frames rendering (cancelled ones still occupy their worker
    /// slot until `Worker::release` finishes).
    fn ai_running(&self) -> usize {
        self.running.values().filter(|r| r.ai && !r.urgent).count()
    }

    /// How many queued jobs may start now (background AI frames up to
    /// [`MAX_AI_BACKGROUND`]).
    #[cfg(not(target_arch = "wasm32"))]
    fn startable(&self) -> usize {
        let ai = self.jobs.iter().filter(|j| j.ai && !j.urgent).count();
        let n = self.jobs.len() - ai + ai.min(MAX_AI_BACKGROUND.saturating_sub(self.ai_running()));
        // And only the jobs that fit the frame memory budget, one after the other.
        let ai_ok = self.ai_room();
        n.min(self.budget.startable(&self.jobs, self.running.len(), n.min(self.parked), |take| Self::pick_where(&self.jobs, ai_ok, take)))
    }

    /// Take the next job a pool thread may start (native: at most [`MAX_AI_BACKGROUND`]
    /// background AI frames at once), marking it running.
    fn start_next(&mut self, capped: bool) -> Option<Job> {
        let ai_ok = !capped || self.ai_room();
        let i = Self::pick(&self.jobs, ai_ok)?;
        // The most important job that fits the frame memory budget (`frames_budget`).
        let i = self.budget.choose(&self.jobs, i, self.running.len(), |take| Self::pick_where(&self.jobs, ai_ok, take))?;
        self.budget.admit(self.jobs.get(i)?, self.running.len())?;
        let job = self.jobs.swap_remove(i);
        self.running.insert(job.key, Running { ticket: job.ticket.clone(), urgent: job.urgent, ai: job.ai, cancel: job.cancel.clone() });
        self.reads.insert(job.key, Arc::default());
        log::debug!(target: "effectcraft::prefetch", "frame {} started ({}, rank {}, {} queued)", job.key.frame, if job.urgent { "viewer" } else { "background" }, job.ticket.rank(), self.jobs.len());
        Some(job)
    }

    /// The rank of a background frame of `key` ([`Playhead::distance`]; other comps last).
    fn rank_of(&self, key: &FrameKey) -> u64 {
        match self.playhead.and_then(|p| p.distance(key.comp, key.frame)) {
            Some(d) => effectcraft_engine::render::ai::rank_ahead(d.max(0) as u64),
            None => u64::MAX / 2,
        }
    }
}

/// The viewer's playhead, for the order background frames render in: nearest ahead
/// of it in play order first, wrapping in the range playback loops in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Playhead {
    pub comp: u64,
    pub frame: i64,
    /// The frames playback wraps in (the work area or the preview's range), inclusive.
    pub range: (i64, i64),
    /// How many frames ahead the look-ahead wants. Background frames of the comp further away
    /// (or behind) are dropped when queued, and cancelled when rendering AI frames.
    pub window: i64,
}

impl Playhead {
    /// How many frames `frame` of `comp` is ahead of the playhead in play order (wrapping in the
    /// range; a frame behind it outside the range is farther than the whole range). `None` for
    /// another comp.
    pub fn distance(&self, comp: u64, frame: i64) -> Option<i64> {
        if comp != self.comp {
            return None;
        }
        let (a, b) = self.range;
        let n = b.saturating_sub(a).saturating_add(1).max(1);
        let ahead = frame.saturating_sub(self.frame);
        Some(if (a..=b).contains(&frame) && (a..=b).contains(&self.frame) {
            ahead.rem_euclid(n)
        } else if ahead >= 0 {
            ahead
        } else {
            n.saturating_sub(ahead)
        })
    }

    /// Frame `frame` of `comp` is wanted by the look-ahead.
    pub fn wants(&self, comp: u64, frame: i64) -> bool {
        self.distance(comp, frame).is_none_or(|d| d < self.window)
    }
}

/// Whether frames of `comp` wait on the ML worker: AI frame blending or AI-processed
/// footage (Interpret Footage ▸ AI Processing), in it or a comp it nests, with the AI installed.
pub fn comp_uses_ai(project: &Project, comp: ItemId) -> bool {
    use effectcraft_engine::render::ai;
    let (blend, process) = (ai::interpolator().is_some(), ai::processor().is_some());
    if !blend && !process {
        return false;
    }
    fn walk(p: &Project, comp: ItemId, depth: usize, blend: bool, process: bool) -> bool {
        let Some(c) = p.comp(comp) else { return false };
        c.layers.iter().any(|l| {
            // Frame Blending ▸ AI or Flow Retime.
            blend && ai::layer_uses_ai_frames(p, c, l)
                || match l.source {
                    LayerSource::Footage { item } => process && matches!(p.item(item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.ai_live()),
                    LayerSource::Comp { item } => depth < 16 && walk(p, item, depth + 1, blend, process),
                    _ => false,
                }
        })
    }
    walk(project, comp, 0, blend, process)
}

/// Whether `comp` or any nested comp (up to depth 16) has an enabled non-Hold `Flow Retime` or
/// `Pixel Motion Blur` (`Vector Smear`) active at `time` (`None` checks all layers across all time),
/// independent of whether an ML interpolator is installed.
fn comp_uses_heavy_time_fx_at(project: &Project, comp: ItemId, time: Option<Tick>) -> bool {
    fn walk(p: &Project, comp: ItemId, time: Option<Tick>, depth: usize) -> bool {
        let Some(c) = p.comp(comp) else { return false };
        c.layers.iter().any(|l| {
            if let Some(t) = time
                && (t < l.in_point || t >= l.out_point)
            {
                return false;
            }
            let heavy = l.switches.video
                && l.switches.effects
                && l.effects().is_some_and(|fx| {
                    fx.groups().filter(|g| g.enabled).any(|g| {
                        (g.match_id == effectcraft_engine::effects::flow_retime::ID
                            && (g.get("interp").is_none_or(|pr| pr.value.as_enum() != 0 || !pr.keys.is_empty())
                                || g.get("override").is_some_and(|pr| pr.value.as_enum() > 1 || !pr.keys.is_empty())))
                            || (g.match_id == "ec.time.pixelmotionblur"
                                && g.get(effectcraft_engine::effects::pmb_smear::METHOD)
                                    .is_some_and(|pr| pr.value.as_enum() == effectcraft_engine::effects::pmb_smear::SMEAR))
                    })
                });
            let nested_t = time.and_then(|t| {
                let simple = l.props.sub("timeRemap").is_none() && (l.effective_stretch() - 100.0).abs() < 1e-6;
                simple.then(|| l.layer_time(t))
            });
            heavy || matches!(l.source, LayerSource::Comp { item } if depth < 16 && walk(p, item, nested_t, depth + 1))
        })
    }
    walk(project, comp, time, 0)
}

// Edits keep the cached frames they can't have changed.
#[path = "frame_migrate.rs"]
pub mod frame_migrate;
#[path = "frames_adaptive.rs"]
pub mod frames_adaptive;
#[path = "frames_budget.rs"]
mod frames_budget;
#[cfg(not(target_arch = "wasm32"))]
#[path = "frames_disk_protect.rs"]
pub mod frames_disk_protect;
#[path = "frames_fit.rs"]
mod frames_fit;
#[path = "frames_identity.rs"]
pub mod frames_identity;
#[path = "frames_passes.rs"]
pub mod frames_passes;
#[path = "frames_provisional.rs"]
mod frames_provisional;
#[path = "frames_renders.rs"]
pub mod frames_renders;
#[cfg(not(target_arch = "wasm32"))]
#[path = "frames_reserve.rs"]
mod frames_reserve;
#[path = "frames_scale.rs"]
pub mod frames_scale;
#[cfg(test)]
#[path = "frames_tests_budget.rs"]
mod tests_budget;
#[cfg(test)]
#[path = "frames_tests_provisional.rs"]
mod tests_provisional;

// Cache identity across edits that change no pixels.
#[cfg(test)]
#[path = "frames_tests_kept.rs"]
mod tests_kept;

// GPU failures fall back.
#[cfg(test)]
#[path = "frames_tests_gpu_errors.rs"]
mod tests_gpu_errors;
// The GPU frames tests share one headless device.
#[cfg(test)]
#[path = "frames_tests_gpu.rs"]
pub(crate) mod tests_gpu;

// Preview concurrency admission, paused scrub cancellation, and device-loss worker drain.
#[cfg(test)]
#[path = "frames_tests_preview.rs"]
mod tests_preview;

/// The render scale a viewer frame's key stands for: it keeps thousandths, but the viewer
/// renders every n-th pixel, and 0.333 is not 1/3 (2 pixels off by row 1000 at Third). The
/// comp's own factor decides when two factors share the thousandths (from 1/34).
pub(crate) fn render_scale(thousandths: u32, factor: Option<u8>) -> f64 {
    let n = factor.map(f64::from).filter(|n| (1000.0 / n).round() == f64::from(thousandths));
    1.0 / n.unwrap_or_else(|| (1000.0 / f64::from(thousandths.max(1))).round()).max(1.0)
}

#[cfg(test)]
pub(crate) mod tests;
