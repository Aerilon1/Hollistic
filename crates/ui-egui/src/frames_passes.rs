//! multi-pass background pre-render.
//!
//! Cache Frames When Idle first fills the work area at the cheap Proxy Pre-render Resolution
//! (Settings ▸ Previews; pass 1), so it plays within seconds through the stand-ins
//! (`frames_scale`), then at the viewer's scale over it (pass 2). The order is strict: pass 2
//! starts once every frame of the range can play (cached at the viewer's scale, or a stand-in at
//! another). A frame the viewer asks for itself (urgent) still goes first.
//!
//! - Proxies are ordinary frames of the same content, comp, view and options at their own
//!   `scale` (no new key fields): a viewer at that Resolution finds them as its exact frames.
//! - The RAM preview keeps them longest ([`victim`]): finer frames go first.
//! - Cache Before Playback has no pass 1 (the user's decision): it exists so the
//!   preview plays fully cached, and started on proxies it held and dropped frames while the
//!   look-ahead rendered the exact ones. It still leaves room for the proxies a pass left.
//! - A held sound starts once the frames ahead can play, exact or as stand-ins
//!   ([`EffectcraftApp::playable_ahead`]).
//! - Off pre-renders the viewer's scale only, as before.

use effectcraft_engine::preview::PreviewPlan;
use effectcraft_engine::project::Comp;
use effectcraft_engine::render::RenderOpts;

use super::{Cache, FrameKey, Frames, PreviewPlayhead};
use crate::EffectcraftApp;

/// Settings ▸ Previews ▸ Proxy Pre-render Resolution as a render scale (`None`: Off).
pub fn proxy_scale(setting: &str) -> Option<f64> {
    match setting {
        "half" => Some(0.5),
        "third" => Some(1.0 / 3.0),
        "quarter" => Some(0.25),
        _ => None,
    }
}

/// A render scale in the keys' thousandths.
pub fn milli(scale: f64) -> u32 {
    (scale * 1000.0).round() as u32
}

/// The proxy pass's scale for a range at `viewer` ‰: the proxy scale when it is coarser (a viewer
/// at the proxy's Resolution or below has no pass 1).
pub fn proxy_for(viewer: u32, proxy: Option<f64>) -> Option<f64> {
    proxy.filter(|p| milli(*p) < viewer)
}

/// The RAM preview's pass state ([`Cache`]'s field): the proxy scale (‰; `None`: Off) and the
/// series the passes fill last ([`EffectcraftApp::prerender_pass`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Level {
    pub(super) proxy: Option<u32>,
    pub(super) series: Option<FrameKey>,
}

/// Whether `k` is a proxy of a frame of `series`: the same content, comp, view and options at the
/// proxy scale (`proxy` ‰) or coarser, and coarser than the series.
fn proxy_of(k: &FrameKey, series: &FrameKey, proxy: u32) -> bool {
    k.scale <= proxy && k.scale < series.scale && FrameKey { scale: series.scale, ..*k }.same_series(series)
}

/// The frame [`Cache::victim`] evicts next while a proxy scale is set (`proxy` ‰), by level:
/// the proxies of the series that plays or that the passes fill go last. While a preview plays,
/// the frames it doesn't reach go first, least recently shown first (the outer rule; a proxy
/// of a frame it plays counts as reached, it stands in for it), then the finer frames it reaches,
/// farthest first, then its proxies, farthest first. Paused: least recently shown first, but the
/// proxies of the passes' series after every other frame. Other proxies (another comp's, an
/// older content's) are plain frames: kept over the passes' own frames, a few dozen edits'
/// leftover proxies filled the budget and the passes evicted their own frames forever (1910
/// review).
///
/// A stand-in of a frame it shows within a second ([`stand_in_reach`]) counts as
/// reached (with the finer frames); paused, see [`paused_victim`].
pub(super) fn victim(c: &Cache, proxy: u32) -> Option<usize> {
    let Some(p) = &c.playhead else {
        return paused_victim(c, |k| c.passes.series.is_some_and(|s| proxy_of(k, &s, proxy)));
    };
    let stands_in = |k: &FrameKey| proxy_of(k, &p.series, proxy);
    let reach = |k: &FrameKey| {
        if stands_in(k) { p.ahead(&FrameKey { scale: p.series.scale, ..*k }) } else { p.ahead(k).or_else(|| stand_in_reach(c, p, k)) }
    };
    let (mut fine, mut proxies): (Option<(i64, usize)>, Option<(i64, usize)>) = (None, None);
    for (i, k) in c.order.iter().enumerate() {
        let Some(d) = reach(k) else { return Some(i) };
        let slot = if stands_in(k) { &mut proxies } else { &mut fine };
        if slot.is_none_or(|(f, _)| d > f) {
            *slot = Some((d, i));
        }
    }
    fine.or(proxies).map(|(_, i)| i)
}

/// How many frames before the playing preview `p` shows the frame `k` stands in
/// for, when `k` is the same frame at another scale, the exact one isn't cached and it comes within
/// a second (`p.second`): the stand-in candidates of the next second. Counting them as not reached
/// evicted them first under memory pressure, just before they were needed.
pub(super) fn stand_in_reach(c: &Cache, p: &PreviewPlayhead, k: &FrameKey) -> Option<i64> {
    if k.scale == p.series.scale {
        return None;
    }
    let exact = FrameKey { scale: p.series.scale, ..*k };
    let d = p.ahead(&exact)?;
    (d < p.second.max(1) && !c.map.contains_key(&exact)).then_some(d)
}

/// The frame to evict while no preview plays: the least recently shown (the
/// frames `kept` says, the passes' own proxies, after every other), but when that one is a frame
/// the last playing preview reaches from where it stopped (or a stand-in of one within its next
/// second), the least recently shown one it doesn't reach, else the one it reaches last instead:
/// the frames the next Play shows first stay.
/// The newest quarter (at least the newest frame) is left out: a frame just rendered for the
/// viewer (a scrub far from where the preview stopped) is never the one to go, or it would render
/// again forever. Without a last preview, least recently shown as before.
/// With Proxy Pre-render Off upstream's least recently shown stays (the test).
pub(super) fn paused_victim(c: &Cache, kept: impl Fn(&FrameKey) -> bool) -> Option<usize> {
    let i = c.order.iter().position(|k| !kept(k)).or_else(|| (!c.order.is_empty()).then_some(0))?;
    let Some(p) = &c.last_playhead else { return Some(i) };
    let reach = |k: &FrameKey| p.ahead(k).or_else(|| stand_in_reach(c, p, k));
    let first = c.order.get(i)?;
    if reach(first).is_none() {
        return Some(i);
    }
    let class = kept(first);
    let mut farthest = (-1, i);
    for (j, k) in c.order.iter().enumerate().take((c.order.len() - (c.order.len() / 4).max(1)).max(i + 1)) {
        if kept(k) != class {
            continue;
        }
        // A frame it doesn't reach goes first (least recently shown), as while
        // playing: evicting a reached one instead kept it, and Cache Frames When Idle rendered
        // the range's farthest frames again forever.
        let Some(d) = reach(k) else { return Some(j) };
        if d > farthest.0 {
            farthest = (d, j);
        }
    }
    Some(farthest.1)
}

impl Frames {
    /// Settings ▸ Previews ▸ Proxy Pre-render Resolution (`None`: Off): eviction by level.
    pub fn set_proxy_scale(&self, scale: Option<f64>) {
        if let Ok(mut c) = self.cache.lock() {
            c.passes.proxy = scale.map(milli);
        }
    }

    /// Paused, the viewer's series `series` (every UI frame): the last
    /// preview's position counts for its frames only ([`paused_victim`]), carried over a scale
    /// change (Adaptive played coarser, a Resolution change), dropped once the content, comp, view
    /// or options differ. An edit after Play left the old content's frames "reached" and kept
    /// over the new ones, and Cache Frames When Idle evicted and rendered its range forever.
    pub fn follow_viewer_series(&self, series: &FrameKey) {
        let Ok(mut c) = self.cache.lock() else { return };
        if c.playhead.is_some() {
            return;
        }
        let series = FrameKey { frame: 0, ..*series };
        c.last_playhead =
            c.last_playhead.and_then(|p| FrameKey { scale: series.scale, ..p.series }.same_series(&series).then_some(PreviewPlayhead { series, ..p }));
    }

    /// The series the passes fill now: paused, its proxies are evicted last ([`victim`]).
    pub fn set_prerender_series(&self, series: &FrameKey) {
        if let Ok(mut c) = self.cache.lock()
            && !c.passes.series.is_some_and(|s| s.same_series(series))
        {
            c.passes.series = Some(FrameKey { frame: 0, ..*series });
        }
    }

    /// Whether every frame of `frames` in the series of `series` can play now (cached, or a
    /// stand-in at another scale is: [`Frames::playable`]), under one lock.
    pub fn all_playable(&self, series: &FrameKey, frames: impl IntoIterator<Item = i64>) -> bool {
        let Ok(c) = self.cache.lock() else { return false };
        frames.into_iter().all(|f| {
            let k = FrameKey { frame: f, ..*series };
            c.map.contains_key(&k) || c.scales.others(&k).any(|s| c.map.contains_key(&FrameKey { scale: s, ..k }))
        })
    }

    /// The frames of the series of `series` cached at `proxy` ‰ only (not at the series' own
    /// scale): the cache bar's proxy band.
    pub fn proxy_only_frames(&self, series: &FrameKey, proxy: u32) -> Vec<i64> {
        if proxy == series.scale {
            return vec![];
        }
        let exact = self.cached_frames(series);
        let mut v = self.cached_frames(&FrameKey { scale: proxy, ..*series });
        v.retain(|f| exact.binary_search(f).is_err());
        v
    }
}

/// The pass a background pre-render of a range is in ([`EffectcraftApp::prerender_pass`]): the
/// series and options to request, and whether it is pass 1 (the proxies).
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub key: FrameKey,
    pub opts: RenderOpts,
    pub proxy: bool,
}

impl EffectcraftApp {
    /// The proxy scale for frames of `series` (Settings ▸ Previews ▸ Proxy Pre-render Resolution,
    /// when coarser than the series').
    pub fn proxy_scale_for(&self, series: &FrameKey) -> Option<f64> {
        proxy_for(series.scale, proxy_scale(&self.session.prefs.previews.proxy_prerender_resolution))
    }

    /// The pass the pre-render of `order` (frames of `series`, rendered with `opts`) is in:
    /// pass 1 at the proxy scale while a frame of it can't play, else pass 2 at the series' own.
    pub fn prerender_pass(&self, series: &FrameKey, opts: RenderOpts, order: &[i64]) -> Pass {
        self.frames.set_prerender_series(series); // its proxies are kept longest ([`victim`])
        if let Some(p) = self.proxy_scale_for(series)
            && !self.frames.all_playable(series, order.iter().copied())
        {
            return Pass { key: FrameKey { scale: milli(p), ..*series }, opts: RenderOpts { scale: p, ..opts }, proxy: true };
        }
        Pass { key: *series, opts, proxy: false }
    }

    /// Whether frame `f` of `series` needs nothing more in `pass`: pass 1, it can play; pass 2,
    /// it is cached at the series' scale.
    pub fn pass_done(&self, pass: &Pass, series: &FrameKey, f: i64) -> bool {
        if pass.proxy { self.frames.playable(&FrameKey { frame: f, ..*series }) } else { self.frames.is_cached(&FrameKey { frame: f, ..*series }) }
    }

    /// How many frames of `comp` at `scale` the RAM preview holds together with their proxies
    /// (90 % of the budget, at least one): the passes' range never evicts its own frames.
    pub(crate) fn frames_that_fit_passes(&self, comp: &Comp, scale: f64) -> i64 {
        let bytes = |s: f64| frame_bytes(comp, s);
        let proxy = self.proxy_scale_for(&FrameKey { revision: 0, content: 0, comp: 0, frame: 0, scale: milli(scale), view: 0, opts: 0 }).map_or(0.0, bytes);
        ((self.frames.budget() as f64 * 0.9 / (bytes(scale) + proxy)) as i64).max(1)
    }

    /// Cache Before Playback's range cut: how many frames of `series` (of `comp`) fit
    /// in 90 % of the RAM preview next to the proxies of `plan`'s range already cached (it makes
    /// none itself). Room for proxies that didn't exist cut ≈ 6 % of the range at Quarter, 20 % at
    /// Half.
    ///
    /// Integration 17 — a range that is cut counts only the proxies of the frames the cut
    /// keeps (the first ones from `plan.first`): the proxies of the frames cut off go first while
    /// it caches (`victim`: the cut preview doesn't reach them). Counting every proxy of the whole
    /// range cut a 240-frame range with 45 Quarter proxies cached to 7 frames where 10 fit.
    pub(crate) fn frames_that_fit_before_playback(&self, comp: &Comp, series: &FrameKey, plan: &PreviewPlan) -> i64 {
        let room = self.frames.budget() as f64 * 0.9;
        let full = frame_bytes(comp, f64::from(series.scale) / 1000.0);
        let fit = |held: f64| (((room - held).max(0.0) / full) as i64).max(1);
        let Some(p) = self.proxy_scale_for(series) else { return fit(0.0) };
        let proxies = self.frames.cached_frames(&FrameKey { scale: milli(p), ..*series });
        let proxy = frame_bytes(comp, p);
        let held = |f: i64| if proxies.binary_search(&f).is_ok() { proxy } else { 0.0 };
        // The cut keeps `plan.first`, `plan.first + step`, …: the most of them that fit next to
        // their own proxies.
        let (mut kept, mut kept_held) = (0i64, 0.0);
        for f in (plan.first..=plan.end).step_by(plan.step.max(1) as usize) {
            let h = kept_held + held(f);
            if fit(h) <= kept {
                return kept.max(1);
            }
            (kept, kept_held) = (kept + 1, h);
        }
        // Every frame from `first` on fits: the whole range (looping back to its start) is cached.
        fit(plan.frames().map(held).sum())
    }

    /// The proxies plain playback asks for while its exact frames fall behind
    /// (only the idle passes made proxies, so Play on an uncached range held or
    /// dropped): the series at Proxy Pre-render Resolution (when on and coarser) with its options.
    /// A proxy the disk cache holds is read from it (a reopened project's).
    pub(crate) fn playback_proxy(&self, series: &FrameKey, opts: RenderOpts) -> Option<(FrameKey, RenderOpts)> {
        let p = self.proxy_scale_for(series).filter(|_| self.playback.playing && !self.playback.caching)?;
        Some((FrameKey { scale: milli(p), ..*series }, RenderOpts { scale: p, ..opts }))
    }

    /// Paused, frame `f` of `series` (rendered with `opts`) not playable from RAM:
    /// the same frame at another scale in the disk cache (a reopened project's proxies) is read in
    /// to stand in until the exact one renders.
    pub(crate) fn disk_stand_in(&self, series: &FrameKey, opts: RenderOpts, f: i64) {
        let k = FrameKey { frame: f, ..*series };
        if self.session.disk_cache.is_none() || self.frames.playable(&k) {
            return;
        }
        let cid = effectcraft_engine::project::ItemId(series.comp);
        let Some(c) = self.session.project.comp(cid) else { return };
        #[cfg(not(target_arch = "wasm32"))]
        self.frames.request_disk_stand_in(&self.render_source(), &k, cid, c.frame_rate.tick_of(f), opts);
    }

    /// The Preview panel's cache bar (`bar`; `cached` of its `total` frames drawn
    /// green from the left): the frames of `plan` that play on proxies only, as a lighter band in
    /// the bar's lower half after the green part.
    pub fn draw_preview_proxy_band(
        &self,
        painter: &egui::Painter,
        bar: egui::Rect,
        plan: &PreviewPlan,
        comp: effectcraft_engine::project::ItemId,
        (cached, total): (usize, usize),
        green: egui::Color32,
    ) {
        let series = self.shown_series(comp);
        let Some(p) = self.proxy_scale_for(&series) else { return };
        let proxies = self.frames.proxy_only_frames(&series, milli(p));
        let n = plan.frames().filter(|f| proxies.binary_search(f).is_ok()).count();
        if n == 0 || total == 0 {
            return;
        }
        let w = bar.width() / total as f32;
        let x0 = (bar.min.x + w * cached.min(total) as f32).min(bar.max.x);
        let x1 = (x0 + w * n as f32).min(bar.max.x);
        let r = egui::Rect::from_min_max(egui::pos2(x0, bar.center().y), egui::pos2(x1, bar.max.y));
        painter.rect_filled(r, 0.0, lighter(green));
    }

    /// The frames of `plan` from `cur` on (as many as `fit`) can play now, exact or through a
    /// stand-in (a proxy): a held sound starts. Counting exact frames only kept the sound silent
    /// while the picture played at real time on stand-ins.
    pub(crate) fn playable_ahead(&self, plan: &effectcraft_engine::preview::PreviewPlan, series: &FrameKey, cur: i64, fit: i64) -> bool {
        self.frames.all_playable(series, (0..fit).map_while(|k| plan.frame_after(cur, k)).take_while(|f| *f >= cur))
    }

    /// The cache bar's proxy band: the frames of `series` cached at the proxy scale only, as a
    /// thinner, lighter band in the lower part of the bar (`y`: its top, `x_of`: a frame's left
    /// edge), under the green and blue ones.
    /// `blue`: the disk cache's colour, for the proxies only on disk.
    pub fn draw_proxy_band(
        &self,
        series: &FrameKey,
        painter: &egui::Painter,
        y: f32,
        x_of: impl Fn(i64) -> f32,
        (green, blue): (egui::Color32, egui::Color32),
    ) {
        let Some(p) = self.proxy_scale_for(series) else { return };
        let frames = self.frames.proxy_only_frames(series, milli(p));
        let band = |frames: &[i64], colour: egui::Color32| {
            for (a, b) in runs(frames) {
                painter.rect_filled(egui::Rect::from_min_max(egui::pos2(x_of(a), y + 1.25), egui::pos2(x_of(b + 1), y + 2.5)), 0.0, colour);
            }
        };
        band(&frames, lighter(green));
        // And the proxies only in the disk cache (a reopened project's), lighter
        // blue: read in when they stand in.
        if self.session.disk_cache.is_some() {
            let cid = effectcraft_engine::project::ItemId(series.comp);
            let Some(comp) = self.session.project.comp(cid) else { return };
            let n = comp.frame_rate.frame_at(comp.duration);
            let mut disk = self.frames.disk_frames(&self.render_source(), &FrameKey { scale: milli(p), ..*series }, 0..n, &self.frame_opts(cid, p));
            let exact = self.frames.cached_frames(series);
            disk.retain(|f| exact.binary_search(f).is_err());
            band(&disk, lighter(blue));
        }
    }
}

/// The viewer frame's texture options and GPU sampler (`opts`, `sampler`: Viewer Zoom Quality's)
/// while it shows a stand-in (`stand_in`): magnified bilinearly. Nearest magnification (a
/// chosen lower Resolution shows its pixels as blocks) drew a Quarter proxy at Full as 4 × 4
/// blocks until the exact frame came; smoothed it is closer to that frame. Minification as chosen.
pub fn stand_in_filtering(
    stand_in: bool,
    opts: egui::TextureOptions,
    sampler: eframe::wgpu::SamplerDescriptor<'static>,
) -> (egui::TextureOptions, eframe::wgpu::SamplerDescriptor<'static>) {
    if !stand_in {
        return (opts, sampler);
    }
    (
        egui::TextureOptions { magnification: egui::TextureFilter::Linear, ..opts },
        eframe::wgpu::SamplerDescriptor { mag_filter: eframe::wgpu::FilterMode::Linear, ..sampler },
    )
}

/// The bytes of a frame of `comp` at `scale` (`ceil(side × scale)` pixels a side, RGBA).
fn frame_bytes(comp: &Comp, scale: f64) -> f64 {
    let side = |n: u32| (n as f64 * scale).ceil().max(1.0);
    side(comp.width) * side(comp.height) * 4.0
}

/// The proxy bands' colour: `c` lightened, a little transparent.
fn lighter(c: egui::Color32) -> egui::Color32 {
    let light = |v: u8| v + ((255 - v) as f32 * 0.45) as u8;
    egui::Color32::from_rgba_unmultiplied(light(c.r()), light(c.g()), light(c.b()), 170)
}

/// Runs of consecutive frames in sorted `frames`, as (first, last).
pub fn runs(frames: &[i64]) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = vec![];
    for &f in frames {
        match out.last_mut() {
            Some((_, b)) if f == *b + 1 => *b = f,
            _ => out.push((f, f)),
        }
    }
    out
}

/// Pass 3 (Settings ▸ Previews ▸ Pre-render Full resolution for export):
/// once passes 1-2 have filled the work area, idle time renders it at Full as an export would
/// (`effectcraft_export::prerender` through the session's exporter), into the export's layer
/// entries in the disk cache only: no viewer frame is kept, and a later export reads them
/// instead of rendering those layers again. It runs in slices of [`EXPORT_SLICE`] frames on a
/// thread of its own, each slice alive only while Cache Frames When Idle keeps calling (a
/// heartbeat: a rest of the pacer, input, playback or an urgent frame stops it after the
/// frame in progress), and starts over when the comp's content or the work area changes.
#[derive(Default)]
pub struct ExportPass {
    /// What the pass fills: (content, comp, first frame, last frame) of the work area.
    spot: Option<(u64, u64, i64, i64)>,
    /// Frames of the range done, from its start.
    done: i64,
    slice: Option<ExportSlice>,
}

/// Frames one pass-3 slice renders at most.
pub(crate) const EXPORT_SLICE: i64 = 4;

/// How long a slice keeps going without a heartbeat (ms).
const HEARTBEAT_MS: u64 = 500;

struct ExportSlice {
    started: std::time::Instant,
    /// Milliseconds after `started` of the last heartbeat.
    alive: std::sync::Arc<std::sync::atomic::AtomicU64>,
    rendered: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finished: std::sync::Arc<std::sync::atomic::AtomicBool>,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl ExportSlice {
    fn beat(&self) {
        self.alive.store(self.started.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    fn stop(&self) {
        self.cancelled.store(true, std::sync::atomic::Ordering::Release);
        // A heartbeat far in the past: the slice stops before its next frame.
        self.alive.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

impl ExportPass {
    /// Immediately signal any active pass-3 slice to stop before its next frame.
    pub fn stop(&mut self) {
        if let Some(s) = &self.slice {
            s.stop();
        }
    }

    /// Whether a slice is rendering (the pacer counts it as busy).
    pub fn running(&self) -> bool {
        self.slice.as_ref().is_some_and(|s| !s.finished.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Frames of the current range done (tests).
    pub fn done(&self) -> i64 {
        self.done
    }

    /// Fold a finished slice into `done`; `true` while one still renders (it got a heartbeat).
    fn poll(&mut self) -> bool {
        let Some(s) = &self.slice else { return false };
        if s.finished.load(std::sync::atomic::Ordering::Acquire) {
            self.done += s.rendered.load(std::sync::atomic::Ordering::Acquire) as i64;
            self.slice = None;
            return false;
        }
        s.beat();
        true
    }

    /// The pass now fills `spot`: a different one stops the slice and starts from its start.
    fn aim(&mut self, spot: (u64, u64, i64, i64)) {
        if self.spot != Some(spot) {
            if let Some(s) = self.slice.take() {
                s.stop();
            }
            self.spot = Some(spot);
            self.done = 0;
        }
    }
}

impl EffectcraftApp {
    /// Pass 3 of the work area `(wa, wb)` of `series`' comp, called by Cache
    /// Frames When Idle once passes 1-2 are done ([`ExportPass`]): polls the running slice or
    /// starts the next one. `true` while a slice renders.
    pub(crate) fn export_pass(&mut self, series: &FrameKey, (wa, wb): (i64, i64)) -> bool {
        if self.playback.playing {
            self.export_pass.stop();
            return false;
        }
        let prefs = &self.session.prefs;
        let (Some(exporter), Some(disk)) = (self.session.exporter.clone(), self.session.disk_cache.clone()) else { return false };
        if !prefs.previews.prerender_full_for_export || wb < wa {
            return false;
        }
        self.export_pass.aim((series.content, series.comp, wa, wb));
        if self.export_pass.poll() {
            return true;
        }
        let n = wb - wa + 1;
        let first = self.export_pass.done;
        if first >= n {
            return false;
        }
        let cid = effectcraft_engine::project::ItemId(series.comp);
        let Some(rate) = self.session.project.comp(cid).map(|c| c.frame_rate) else { return false };
        let mut item = effectcraft_engine::project::render_queue::RenderQueueItem::new(0, cid);
        item.settings.time_span = effectcraft_engine::project::render_queue::TimeSpan::Custom { start: rate.tick_of(wa), end: rate.tick_of(wb + 1) };
        let frames: Vec<u64> = (first..(first + EXPORT_SLICE).min(n)).map(|k| k as u64).collect();
        let slice = ExportSlice {
            started: std::time::Instant::now(),
            alive: Default::default(),
            rendered: Default::default(),
            finished: Default::default(),
            cancelled: Default::default(),
        };
        slice.beat();
        let (alive, rendered, finished, cancelled, started) =
            (slice.alive.clone(), slice.rendered.clone(), slice.finished.clone(), slice.cancelled.clone(), slice.started);
        let (project, footage, expr, accel) =
            (self.session.project.clone(), self.session.footage.clone(), self.session.expr.clone(), self.session.accel.clone());
        let nested_switches = prefs.general.switches_affect_nested_comps;
        let gpu_frames = prefs.memory.gpu_frames(); // upstream's export field
        let spawned = std::thread::Builder::new().name("export-prerender".into()).spawn(move || {
            let job = effectcraft_engine::ExportJob {
                project: &project,
                footage: footage.as_ref(),
                expr: expr.as_deref(),
                accel: accel.as_deref(),
                item: &item,
                path: "",
                storage: None,
                label: "Pre-render for export".into(),
                nested_switches,
                disk: Some(disk),
                // (a one-off export: its own layer caches and compositor choice)
                caches: None,
                renderer: None,
                gpu_frames,
            };
            let mut go = || {
                !cancelled.load(std::sync::atomic::Ordering::Acquire)
                    && started.elapsed().as_millis() as u64 <= alive.load(std::sync::atomic::Ordering::Relaxed) + HEARTBEAT_MS
            };
            let done = exporter.prerender(&job, &frames, &mut go);
            rendered.store(done, std::sync::atomic::Ordering::Release);
            finished.store(true, std::sync::atomic::Ordering::Release);
        });
        if spawned.is_err() {
            return false;
        }
        self.export_pass.slice = Some(slice);
        true
    }
}

#[cfg(test)]
#[path = "tests_frames_passes.rs"]
mod tests;
