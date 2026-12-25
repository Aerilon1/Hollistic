use std::sync::atomic::Ordering;

use effectcraft_render::{CancellableFootage, FootageSource};

use super::{EngineError, Image, ItemId, RenderOpts, Renderer, Result, Session, ThumbnailJob, Tick};

impl Session {
    /// Render a comp frame with the session's footage + expression hosts.
    pub fn render(&self, comp: ItemId, t: Tick, opts: RenderOpts) -> Image {
        effectcraft_render::ai::locally(|| self.renderer(opts).comp_frame(comp, t)) // A failed AI step keeps no layer, stops no export
    }

    /// The renderer [`Session::render`] uses: the session's footage, expressions, layer cache and
    /// accelerator, and the render prefs (nested switches, draft shadows) over `opts`.
    pub fn renderer(&self, opts: RenderOpts) -> Renderer<'_> {
        let mut r = Renderer::new(&self.project, self.footage.as_ref(), self.render_opts(opts));
        r.expr = self.expr.as_deref();
        r.cache = Some(&self.layer_cache);
        r.accel = self.accel.as_deref();
        r
    }

    /// `opts` with the render prefs (nested switches, draft shadows), as [`Session::renderer`].
    pub fn render_opts(&self, opts: RenderOpts) -> RenderOpts {
        RenderOpts { nested_switches: self.prefs.general.switches_affect_nested_comps, draft_shadows: self.prefs.three_d.realtime_shadows, ..opts }
    }

    /// Render a comp frame (comp time `t`) as opaque 8-bit RGBA over the comp background, scaled
    /// so the longest side is at most `max_side` pixels (0 = full size). Returns (width, height, rgba).
    pub fn render_rgba8(&self, comp: ItemId, t: Tick, max_side: u32) -> Result<(u32, u32, Vec<u8>)> {
        let c = self.project.comp(comp).ok_or(EngineError::NoComp)?;
        let long = c.width.max(c.height).max(1) as f64;
        let scale = if max_side == 0 { 1.0 } else { (max_side as f64 / long).min(1.0) };
        check_frame_size(c, scale)?;
        let img = self.render(comp, t, RenderOpts { scale, backend: effectcraft_render::Backend::Auto, ..Default::default() });
        Ok((img.width, img.height, img.to_rgba8_over(c.background)))
    }

    /// A Project panel thumbnail of an item (a comp at `t`, footage at its first frame), longest
    /// side at most `max_side`, as a job that owns everything it reads: frontends run it off the
    /// UI thread (a big comp takes far longer than a frame). `None` for items without pixels.
    /// Once the project closes ([`Session::replace_project`]) the job reads no more and
    /// answers `None`, after letting go of what it read meanwhile: a thread that started late or
    /// decoded through Close can't fill the shared caches with the closed project's frames.
    pub fn thumbnail_job(&self, item: ItemId, t: Tick, max_side: u32) -> Option<ThumbnailJob> {
        let it = self.project.item(item)?;
        let (footage, closed) = (self.footage.clone(), self.project_closed.clone());
        match &it.kind {
            effectcraft_project::ItemKind::Comp(c) => {
                let (project, expr, cache) = (self.project.clone(), self.expr.clone(), self.layer_cache.clone());
                let long = c.width.max(c.height).max(1) as f64;
                let scale = if max_side == 0 { 1.0 } else { (max_side as f64 / long).min(1.0) };
                let opts = RenderOpts {
                    scale,
                    nested_switches: self.prefs.general.switches_affect_nested_comps,
                    draft_shadows: self.prefs.three_d.realtime_shadows,
                    ..Default::default()
                };
                let bg = c.background;
                Some(Box::new(move || {
                    if closed.load(Ordering::SeqCst) {
                        return None;
                    }
                    let src = CancellableFootage { inner: footage.as_ref(), cancel: closed.clone() };
                    let mut r = Renderer::new(&project, &src, opts);
                    r.expr = expr.as_deref();
                    r.cache = Some(&cache);
                    // Under a ticket: a failed AI step counts on it, so the layer
                    // cache keeps none of its layers. a one-off render's: it stops no export.
                    // The caller's own local ticket when it has one (it reads the count).
                    let img = effectcraft_render::ai::locally(|| r.comp_frame(item, t));
                    if closed.load(Ordering::SeqCst) {
                        project_footage(&project).for_each(|f| forget_files(footage.as_ref(), f));
                        cache.clear();
                        return None;
                    }
                    Some((img.width, img.height, img.to_rgba8_over(bg)))
                }))
            }
            effectcraft_project::ItemKind::Footage(f) if f.has_video => {
                let f = f.clone();
                Some(Box::new(move || {
                    if closed.load(Ordering::SeqCst) {
                        return None;
                    }
                    // Vector footage is drawn at the thumbnail's size: its declared size can be a
                    // 16384² canvas, gigabytes of pixels to point-sample down to a few dozen.
                    let scale = (max_side.max(1) as f64 / f.width.max(f.height).max(1) as f64).min(1.0);
                    // Other footage is decoded as small as the thumbnail allows, off the playback
                    // path (the `thumbnail_at`); a source without one falls back to the full frame.
                    // Read through the project's flag, so Close stops a decode in flight.
                    let read = CancellableFootage { inner: footage.as_ref(), cancel: closed.clone() };
                    let src = read
                        .vector_frame(item, &f, scale)
                        .or_else(|| read.thumbnail_at(item, &f, Tick(0), max_side.max(1)))
                        .or_else(|| read.frame(item, &f, Tick(0)));
                    if closed.load(Ordering::SeqCst) {
                        forget_files(footage.as_ref(), &f);
                        return None;
                    }
                    let img = effectcraft_render::cineon_frame(src?, &f);
                    // Point-sample down to at most `max_side` on the long side (a drawn size one
                    // pixel over it, from rounding, is shrunk by that pixel, not halved).
                    let (long, max) = (u64::from(img.width.max(img.height)), u64::from(max_side.max(1)));
                    let fit = |side: u32| if long <= max { side } else { ((u64::from(side) * max + long / 2) / long).max(1) as u32 };
                    let (w, h) = (fit(img.width), fit(img.height));
                    let full = img.to_rgba8();
                    let mut px = Vec::with_capacity((w * h * 4) as usize);
                    for y in 0..h {
                        for x in 0..w {
                            let (sx, sy) = (u64::from(x) * u64::from(img.width) / u64::from(w), u64::from(y) * u64::from(img.height) / u64::from(h));
                            let i = ((sy * u64::from(img.width) + sx) * 4) as usize;
                            px.extend_from_slice(full.get(i..i.saturating_add(4))?);
                        }
                    }
                    Some((w, h, px))
                }))
            }
            _ => None,
        }
    }

    /// [`Session::render_rgba8`], or with `transparent` the frame's own straight alpha (what a
    /// render with RGB + Alpha channels writes) instead of compositing over the background.
    pub fn render_rgba8_alpha(&self, comp: ItemId, t: Tick, max_side: u32, transparent: bool) -> Result<(u32, u32, Vec<u8>)> {
        if !transparent {
            return self.render_rgba8(comp, t, max_side);
        }
        let c = self.project.comp(comp).ok_or(EngineError::NoComp)?;
        let long = c.width.max(c.height).max(1) as f64;
        let scale = if max_side == 0 { 1.0 } else { (max_side as f64 / long).min(1.0) };
        check_frame_size(c, scale)?;
        let img = self.render(comp, t, RenderOpts { scale, backend: effectcraft_render::Backend::Auto, ..Default::default() });
        Ok((img.width, img.height, img.to_rgba8()))
    }

    /// Make the media layer and the layer cache let go of what they decoded from `footage`'s
    /// files (it keys frames by path, so an overwritten file would keep showing its old pixels).
    pub(crate) fn forget_decoded(&self, footage: &effectcraft_project::Footage) {
        forget_files(self.footage.as_ref(), footage);
        self.layer_cache.clear();
    }
}

/// Make `src` let go of what it decoded from `footage`'s files (its file, or a sequence's).
pub(crate) fn forget_files(src: &dyn FootageSource, footage: &effectcraft_project::Footage) {
    for p in std::iter::once(&footage.path).chain(&footage.sequence) {
        src.forget(p);
    }
}

/// Every footage `project` shows: its footage items and the proxies of its items.
pub(crate) fn project_footage(project: &effectcraft_project::Project) -> impl Iterator<Item = &effectcraft_project::Footage> {
    project.items.values().flat_map(|it| {
        let own = match &it.kind {
            effectcraft_project::ItemKind::Footage(f) => Some(f),
            _ => None,
        };
        own.into_iter().chain(it.proxy.as_deref().map(|px| &px.footage))
    })
}

/// Hollistic: refuse a one-off render (`render.frame`, the MCP and CLI frame renders) of `c` at
/// `scale` that this machine can't hold ([`effectcraft_render::frame_budget::check_frame_size`]):
/// a 30000 × 30000 comp at Full took 19 GB and aborted the app.
fn check_frame_size(c: &effectcraft_project::Comp, scale: f64) -> Result<()> {
    use effectcraft_render::frame_budget::{check_frame_size, single_frame_cap};
    check_frame_size(c.width, c.height, scale, single_frame_cap()).map_err(EngineError::Other)
}
