//! The fork's own [`Renderer`] methods and helpers (moved out of `lib.rs` when upstream
//! split it into `pipeline.rs`, `footage.rs`, `frames.rs` …): Interpret Footage ▸ AI Processing,
//! Frame Blending ▸ AI, Half / Quarter
//! reduced decode and the collapsed chain AI Upscale's Auto plans through.

use super::{
    Arc, Buf, DrawnThrough, EvalCtx, FloatCurve, Footage, FootageKind, FrameBlend, Image, ItemId, ItemKind, Layer, LayerSource, Renderer, Tick, ai, ai_protect,
    ai_single_flight, color, frame_blend_mode, frame_position,
};

impl<'a> Renderer<'a> {
    /// The collapsed precomp chain this renderer's layers are drawn through
    /// (its own, else the one it was made for nested work under).
    pub(crate) fn drawn_through(&self) -> Option<DrawnThrough<'a>> {
        if self.outer.is_some() || self.through.iter().any(Option::is_some) {
            return Some(DrawnThrough { outer: self.outer, through: self.through, lost: self.through_lost });
        }
        self.drawn_through
    }

    /// The reduced decode level (1: Half, 2: Quarter) this render can take `f`'s frames
    /// at: movies shown as decoded (no proxy, fields, AI processing, removed duplicates, frame
    /// blending, inverted alpha, linear light or (upstream) a Cineon conversion: those work on the
    /// full frame before [`Self::footage_buf`] resamples it), sides divisible by 2^level.
    pub(crate) fn reduced_level(&self, ctx: &EvalCtx, layer: &Layer, item: ItemId, f: &Footage) -> Option<u8> {
        let s = self.opts.scale;
        let level = if s == 0.5 {
            1u8
        } else if s == 0.25 {
            2
        } else {
            return None;
        };
        let n = 1u32 << level;
        let plain = f.kind == FootageKind::Video
            && self.proxy_for(item).is_none()
            && f.fields == effectcraft_project::FieldOrder::Off
            && !f.ai_live()
            && f.dedup.as_ref().is_none_or(|d| d.kept.is_empty())
            && !f.invert_alpha
            && !f.linear_light_applies()
            && !f.cineon_applies()
            && self.blend_mode(frame_blend_mode(ctx, layer)) == FrameBlend::Off;
        (plain && f.width > 0 && f.height > 0 && f.width.is_multiple_of(n) && f.height.is_multiple_of(n)).then_some(level)
    }

    /// [`Self::footage_buf`] of a frame from [`crate::FootageSource::frame_reduced`]: the
    /// same buffer the full frame makes (its resample to the render size), the reduced one as it is.
    pub(crate) fn reduced_buf(&self, img: &Image, f: &Footage, level: u8) -> Buf {
        if (img.width, img.height) != (f.width >> level, f.height >> level) {
            return self.footage_buf(img, f, f.width, f.height, false);
        }
        let mut buf = Buf { img: img.clone(), offset: [0.0; 2], scale: self.opts.scale, draw_scale: 1.0 };
        if let Some(c) = self.pipe.media_in(f) {
            color::convert(&mut buf.img, &c);
        }
        buf
    }

    /// Whether `Renderer::source`'s frame of footage layer `layer` is the decoded
    /// frame as it is: no forced source position, AI processing, duplicate removal, AI or
    /// fork frame blending, Fill frames or Half / Quarter reduced decode. Upstream's paths
    /// that skip `footage_frame` (the 8-bit footage buffer, `footage_picture`) take only such a
    /// layer, so the fork's footage steps still run.
    pub(crate) fn source_is_plain_decode(&self, ctx: &EvalCtx, layer: &Layer, item: ItemId, f: &Footage) -> bool {
        let pf = self.proxy_for(item).unwrap_or(f);
        // An Upscale-only chain is empty. Restore still counts. Depth does not change pixels.
        let plain = |f: &Footage| {
            !f.ai.iter().any(|s| s.changes_pixels() && !matches!(s, effectcraft_project::FrameProcess::Upscale { .. }))
                && f.dedup.as_ref().is_none_or(|d| d.kept.is_empty())
        };
        crate::flow_host::forced(self, layer).is_none()
            && plain(f)
            && plain(pf)
            && self.blend_mode(crate::frame_blend_mode(ctx, layer)) == FrameBlend::Off
            && !crate::comp_ai::fill_good(ctx.project, ctx.comp, layer)
            && self.reduced_level(ctx, layer, item, f).is_none()
    }

    /// What this render does with frame `raw` ([`raw_id`]) of `f`'s AI processing
    /// chain: the installed processor, the steps that run and the cache key. `None` without a
    /// chain or a processor, or while scrubbing with one that doesn't run then. Renders below
    /// 75 % resample footage to the render size ([`Self::footage_buf`]), so they leave the
    /// upscaling out.
    /// `float`: the curve the frame's float decode uses (hashed into the key).
    pub(crate) fn ai_plan(&self, item: ItemId, f: &Footage, raw: u64, float: FloatCurve) -> Option<AiPlan> {
        use effectcraft_project::FrameProcess;
        if f.ai.is_empty() {
            return None;
        }
        let p = ai::processor()?;
        if self.opts.draft && !p.on_draft() {
            return None;
        }
        // Footage upscale is retired. An Upscale step left in an old file does not run.
        let chain: Vec<FrameProcess> = f.ai.iter().filter(|s| s.changes_pixels() && !matches!(s, FrameProcess::Upscale { .. })).cloned().collect();
        if chain.is_empty() {
            return None;
        }
        let key = self.cache.map(|_| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // The processor's identity, not its fingerprint: a fallback
            // elsewhere moves the fingerprint, and the processed frames stay good.
            (0x00a1_9f0c_u64, item, raw, footage_identity(f), format!("{chain:?}"), p.identity(), float).hash(&mut h);
            h.finish()
        });
        Some(AiPlan { processor: p, chain, frame: raw, key })
    }

    /// The processed frame of `plan` from the cache (the files it
    /// was made of noted in [`Renderer::reads`]).
    pub(crate) fn ai_cached(&self, plan: &Option<AiPlan>) -> Option<Arc<Image>> {
        let k = plan.as_ref()?.key?;
        self.cached(Some(k)).map(|(b, _)| Arc::new(b.img.clone()))
    }

    /// The files of a buffer this render uses, noted in [`Renderer::reads`] (a
    /// buffer from an AI stash rather than the layer cache).
    pub(crate) fn note_files(&self, files: &crate::reads::ReadFiles) {
        if let Some(log) = self.reads {
            log.note_all(files);
        }
    }

    /// [`Renderer::keep`] through `LayerCache::insert_kept` (F1: also from a
    /// cancelled frame job, for pixels that don't depend on how its AI requests went).
    pub(crate) fn keep_kept(&self, key: Option<u64>, buf: Arc<Buf>, files: &Arc<crate::reads::ReadFiles>) -> (Arc<Buf>, Arc<crate::reads::ReadFiles>) {
        let (Some(c), Some(k)) = (self.cache_to_keep(), key) else { return (buf, files.clone()) };
        let (kept, kept_files) = c.insert_kept(k, buf, files.clone());
        if !Arc::ptr_eq(&kept_files, files) {
            self.note_files(&kept_files);
        }
        (kept, kept_files)
    }

    /// `img` through `plan`'s chain, cached under its key; the frame as it is
    /// without a plan or when the processor fails (not cached: the next render tries again).
    /// `files`: the source files `img` was made of ([`Renderer::recorded`]).
    pub(crate) fn ai_run(&self, plan: &Option<AiPlan>, img: Arc<Image>, files: &Arc<crate::reads::ReadFiles>) -> Arc<Image> {
        // After another render making the same frame (a playback
        // proxy beside the exact frame), its result from the cache (`ai_single_flight`).
        let flight = self.cache.zip(plan.as_ref().and_then(|p| p.key)).map(|(c, k)| ai_single_flight::claim(std::ptr::from_ref(c) as usize, k));
        if flight.as_ref().is_some_and(ai_single_flight::Claim::waited)
            && let Some(hit) = self.ai_cached(plan)
        {
            return hit;
        }
        let Some(plan) = plan else { return img };
        match plan.processor.process(plan.frame, &plan.chain, &img) {
            Some(out) => {
                let _kept = self.keep_kept(plan.key, Arc::new(Buf { img: out.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }), files);
                Arc::new(out)
            }
            None => img,
        }
    }

    /// Which frame `footage_frame_raw` makes of `f` at source time `t`
    /// ([`raw_id`]): a file frame (after duplicate removal), or a blend of two (mode, position
    /// and, for AI frames, the interpolator's fingerprint), or a still.
    pub(crate) fn raw_frame_id(&self, ctx: &EvalCtx, layer: &Layer, f: &Footage, t: Tick) -> u64 {
        let video = matches!(f.kind, FootageKind::Video | FootageKind::Sequence);
        if !video {
            return raw_id(3, 0, 0, 0.0);
        }
        let mode = self.blend_mode(frame_blend_mode(ctx, layer));
        let dedup = f.dedup.as_ref().filter(|d| !d.kept.is_empty());
        let real = |k: i64| dedup.map_or(k, |d| d.real_frame(k, f.loop_count));
        // AI in-betweens at the rounded weight (the key agrees with the frame made).
        let (i, w) = blend_position(mode, f, t);
        let (ia, ib) = (real(i), real(i + 1));
        if mode != FrameBlend::Off && w > 1e-6 && ia != ib {
            // The interpolator's identity (a processed AI frame is cached
            // only when the AI frame succeeded; a fallback elsewhere needn't re-key them all).
            let by = if mode == FrameBlend::Ai { (ai::identity() ^ AI_WEIGHT_TAG).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { mode as u64 };
            // And the protect mask's content.
            let protect = ai_protect::protect_key(ctx, layer, self.opts.scale, self.opts.draft).unwrap_or(0);
            return raw_id(2, ia, ib, w) ^ by ^ protect.rotate_left(17);
        }
        raw_id(0, ia, 0, 0.0)
    }

    /// The footage `layer` plays (its item and the footage decoded: the proxy when
    /// one is used) when its frames between file frames are AI in-betweens in this render.
    pub(crate) fn ai_footage(&self, ctx: &EvalCtx, layer: &Layer) -> Option<(ItemId, &'a Footage)> {
        let LayerSource::Footage { item } = &layer.source else { return None };
        // Upstream: a Media Replacement override shows another item.
        let item = ctx.media_item(layer, *item);
        let ItemKind::Footage(f) = &self.project.item(item)?.kind else { return None };
        let pf = self.proxy_for(item).unwrap_or(f);
        let video = matches!(pf.kind, FootageKind::Video | FootageKind::Sequence) && f.has_video;
        let fields = pf.fields != effectcraft_project::FieldOrder::Off;
        (video && !fields && self.blend_mode(frame_blend_mode(ctx, layer)) == FrameBlend::Ai).then_some((item, pf))
    }

    /// The AI in-betweens `layer` shows at comp times `times`, asked for in one
    /// request per pair of source frames ([`ai::FrameInterpolator::interpolate_many`]) and put
    /// where `footage_frame_raw` finds them (the frame-blend cache): Pixel Motion Blur's
    /// samples over AI frames. Pairs with a single new in-between are left to the render.
    /// Returns the in-betweens made or found in the cache, by key, for the caller to keep
    /// until the samples are read ([`Renderer::ai_stash`]).
    pub(crate) fn prefetch_ai(&self, ctx: &EvalCtx, layer: &Layer, times: &[Tick]) -> crate::AiMade {
        let mut got = std::collections::HashMap::new();
        let Some((item, f)) = self.ai_footage(ctx, layer) else { return got };
        let (Some(_), Some(ip)) = (self.cache, ai::interpolator()) else { return got };
        let float = self.pipe.float_curve(f);
        let dedup = f.dedup.as_ref().filter(|d| !d.kept.is_empty());
        let real = |k: i64| dedup.map_or(k, |d| d.real_frame(k, f.loop_count));
        let mut pairs: Vec<((i64, i64), i64, Vec<f32>)> = vec![];
        for t in times {
            let st = ctx.at(*t).source_time(layer);
            // The rounded weight the render asks for.
            let (i, w) = blend_position(FrameBlend::Ai, f, st);
            let (ia, ib) = (real(i), real(i + 1));
            if w <= 1e-6 || ia == ib {
                continue;
            }
            let key = blend_key(item, ia, ib, w, FrameBlend::Ai, f, float);
            if got.contains_key(&key) {
                continue;
            }
            if let Some(hit) = self.cached(Some(key)) {
                got.insert(key, hit);
                continue;
            }
            let w = w as f32;
            match pairs.iter_mut().find(|(p, ..)| *p == (ia, ib)) {
                Some((_, _, ws)) if !ws.contains(&w) => ws.push(w),
                Some(_) => {}
                None => pairs.push(((ia, ib), i, vec![w])),
            }
        }
        for ((ia, ib), i, ws) in pairs.into_iter().filter(|(.., ws)| ws.len() > 1) {
            // The pair's reads (its frames, the cut guard's) are its in-betweens' files.
            let first = ws.first().map(|w| blend_key(item, ia, ib, f64::from(*w), FrameBlend::Ai, f, float));
            let (outs, files) = self.recorded(first, |r| {
                let decode = |k: i64| r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(k), None, float));
                let (Some(a), Some(b)) = (decode(ia), decode(ib)) else { return None };
                // The frames on each side, for the scene-cut guard.
                let side = |k: i64| -> ai::NearFrame {
                    let fr = real(k);
                    if fr == ia || fr == ib {
                        return None;
                    }
                    decode(fr).map(|img| (ai_frame_id(item, fr, f), img))
                };
                let (before, after) = (|| side(i - 1), || side(i + 2));
                let near = ai::Near { before: &before, after: &after };
                Some(ip.interpolate_many_near(ai_pair_id(item, ia, ib, f), [ai_frame_id(item, ia, f), ai_frame_id(item, ib, f)], &a, &b, &ws, &near))
            });
            let Some(outs) = outs else { continue };
            for (w, out) in ws.iter().zip(outs) {
                if let Some(img) = out {
                    let (key, buf) = (
                        blend_key(item, ia, ib, f64::from(*w), FrameBlend::Ai, f, float),
                        Arc::new(Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }),
                    );
                    got.insert(key, self.keep_kept(Some(key), buf, &files));
                }
            }
        }
        got
    }

    /// The frame blending this render actually does. AI needs an installed interpolator
    /// (Pixel Motion without one) and, in draft renders, one that runs while scrubbing (Frame
    /// Mix otherwise).
    pub(crate) fn blend_mode(&self, mode: FrameBlend) -> FrameBlend {
        if mode != FrameBlend::Ai {
            return mode;
        }
        match ai::interpolator() {
            None => FrameBlend::PixelMotion,
            Some(i) if self.opts.draft && !i.on_draft() => FrameBlend::FrameMix,
            Some(_) => FrameBlend::Ai,
        }
    }
}

/// A footage frame's AI processing in one render ([`Renderer::ai_plan`]).
pub(crate) struct AiPlan {
    pub(crate) processor: Arc<dyn ai::FrameProcessor>,
    pub(crate) chain: Vec<effectcraft_project::FrameProcess>,
    /// The frame's [`raw_id`].
    pub(crate) frame: u64,
    /// Its cache key (`None`: not cached).
    pub(crate) key: Option<u64>,
}

/// An id for a footage frame as the renderer made it (`kind` 0: file frame `a`;
/// 1: field `a`; 2: `w` of the way from frame `a` to `b`; 3: a still).
pub(crate) fn raw_id(kind: u8, a: i64, b: i64, w: f64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00a1_7a3d_u64, kind, a, b, w.to_bits()).hash(&mut h);
    h.finish().max(1)
}

/// Everything about footage `f` that changes its decoded pixels before the AI
/// processing (the file and how it is read, duplicate removal, upstream's Cineon conversion),
/// hashed. Not its transcripts or the interpretation applied after the chain.
fn footage_identity(f: &Footage) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (&f.path, format!("{:?}", f.kind), &f.sequence, f.alphabetical, f.page, f.loop_count).hash(&mut h);
    (format!("{:?} {:?} {:?}", f.alpha, f.layer, f.dedup), f.premul_color.map(f32::to_bits), f.preserve_rgb, f.fields).hash(&mut h);
    (f.frame_rate.num, f.frame_rate.den, f.native_rate.map(|r| (r.num, r.den)), f.duration.0, f.width, f.height).hash(&mut h);
    cineon_hash(f, &mut h);
    h.finish()
}

/// Upstream's Cineon conversion settings when they apply (log scans are converted on decode).
fn cineon_hash(f: &Footage, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    if f.cineon_applies() {
        let c = &f.cineon;
        [c.converted_black, c.converted_white, c.black, c.white, c.gamma, c.rolloff].map(f32::to_bits).hash(h);
    }
}

/// The frame-blend cache key of the blend `w` of the way from file frame `ia` to `ib` of
/// footage `f` (item `item`) by `mode`. AI frames depend on the model and its settings.
/// Its identity, not the fingerprint: only successes are stored there, and a
/// fallback elsewhere (which moves the fingerprint) leaves them good. Upstream: the alpha
/// interpretation and the Cineon conversion are part of the blended frame too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_key(item: ItemId, ia: i64, ib: i64, w: f64, mode: FrameBlend, f: &Footage, float: FloatCurve) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00f8_a3e5_u64, item, ia, ib, (w as f32).to_bits(), mode as u8, f.frame_rate.num, f.frame_rate.den, &f.path, float).hash(&mut h);
    // Every file of a sequence : the key must tell two projects apart whose items
    // share an id and a first frame (on disk, no project-wide salt does).
    f.sequence.hash(&mut h);
    (f.alpha as u8).hash(&mut h);
    if f.alpha == effectcraft_project::AlphaMode::Premultiplied {
        f.premul_color.map(f32::to_bits).hash(&mut h);
    }
    cineon_hash(f, &mut h);
    if mode == FrameBlend::Ai {
        ai::identity().hash(&mut h);
        // Weights rounded to 1/64 since.
        AI_WEIGHT_TAG.hash(&mut h);
    }
    h.finish()
}

/// The interpolator's id of the pair of file frames `ia`, `ib` of footage `f`.
pub(crate) fn ai_pair_id(item: ItemId, ia: i64, ib: i64, f: &Footage) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00a1_9a12_u64, item, ia, ib, f.frame_rate.num, f.frame_rate.den, &f.path).hash(&mut h);
    h.finish()
}

/// The interpolator's id of file frame `i` of footage `f` (consecutive pairs share
/// one).
pub(crate) fn ai_frame_id(item: ItemId, i: i64, f: &Footage) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00a1_f4a3_u64, item, i, f.frame_rate.num, f.frame_rate.den, &f.path).hash(&mut h);
    h.finish().max(1)
}

/// The (virtual) frame of `f` at source time `t` and the position towards the next one:
/// [`frame_position`] at the footage's rate, or with a timed duplicate-frame map
/// ([`effectcraft_project::DedupMap::timed`]) the kept frame at or before `t`.
pub fn footage_position(f: &Footage, t: Tick) -> (i64, f64) {
    let (i, w) = frame_position(t, f.frame_rate);
    match f.dedup.as_ref().filter(|d| d.timed && !d.kept.is_empty() && matches!(f.kind, FootageKind::Video | FootageKind::Sequence)) {
        Some(d) => d.timed_position(i, w, f.loop_count),
        None => (i, w),
    }
}

/// The weight an AI in-between is made at: `w` rounded to the nearest 1/64 of the
/// gap between the two drawings (at most 1/128 of the gap off, under a millisecond at 24 fps), so
/// time remaps that differ slightly (a curve nudged, another speed) ask for the same in-betweens
/// and reuse them from the caches. Exactly on a drawing stays the drawing (0 or 1); next to one
/// stays off it (1/64 … 63/64).
pub fn ai_weight(w: f64) -> f64 {
    if w <= 1e-6 {
        0.0
    } else if w >= 1.0 - 1e-6 {
        1.0
    } else {
        ((w * 64.0).round() / 64.0).clamp(1.0 / 64.0, 63.0 / 64.0)
    }
}

/// [`footage_position`] with the weight an AI in-between is made at
/// ([`ai_weight`]): what Frame Blending ▸ AI shows at source time `t`.
pub fn ai_footage_position(f: &Footage, t: Tick) -> (i64, f64) {
    let (i, w) = footage_position(f, t);
    (i, ai_weight(w))
}

/// Part of the keys of AI frames made at [`ai_weight`]s (frames cached at exact
/// weights before aren't mixed in).
pub(crate) const AI_WEIGHT_TAG: u64 = 0x00a1_3e16_0064;

/// The frame and weight frame blending `mode` makes at source time `t`: AI at the
/// rounded weight (a weight rounded up to 1 is the next drawing itself), the others exact.
pub(crate) fn blend_position(mode: FrameBlend, f: &Footage, t: Tick) -> (i64, f64) {
    if mode != FrameBlend::Ai {
        return footage_position(f, t);
    }
    match ai_footage_position(f, t) {
        (i, w) if w >= 1.0 => (i + 1, 0.0),
        p => p,
    }
}
