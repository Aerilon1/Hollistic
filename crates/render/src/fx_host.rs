use super::{Arc, Buf, EffectHost, EvalCtx, ItemKind, Layer, LayerPixels, LayerSource, Params, Renderer, Tick, three_d};
// The fork's host methods (AI frames, depth library, Flow Retime, Remove Background).
use super::{AiStash, ai, ai_fx_host, audio_feat_host, cutout_model, cutout_store, flow_host, masks, vapor_host};

/// Layer parameters and audio for effects (see [`effectcraft_effects::EffectHost`]). What it
/// hands out is in effect space (see [`effect_bounds`]): the other layer's for its pixels, the
/// running layer's for its own frames and the comp scene.
pub(crate) struct FxHost<'r, 'a, 'c> {
    pub(crate) r: &'r Renderer<'a>,
    pub(crate) ctx: &'c EvalCtx<'a>,
    pub(crate) layer: &'c Layer,
    /// Where the stack's effect space starts in layer coordinates (zero on adjustment layers,
    /// whose effects run on the comp below).
    pub(crate) origin: [f64; 2],
    /// Index of the effect being rendered (bounds `self_at` to effects before it).
    pub(crate) index: std::sync::atomic::AtomicUsize,
    /// The AI in-betweens the last [`EffectHost::prefetch_at`] made or found, kept for
    /// its `self_at` reads (until the next prefetch or the end of the stack).
    pub(crate) stash: AiStash,
    pub(crate) original: Option<&'c Buf>,
}

impl FxHost<'_, '_, '_> {
    /// Another layer's pixels for a layer parameter, in its effect space; `layer_space`: `buf`
    /// is still in layer space (its source or its content).
    fn pixels(&self, other: &Layer, mut buf: Buf, layer_space: bool) -> LayerPixels {
        let (size, origin) = self.ctx.effect_bounds(other);
        if layer_space {
            buf.rebase(origin);
        }
        LayerPixels { buf, size }
    }
}

/// The comp's camera and first light relative to `layer`, in its layer pixels (see
/// [`EffectHost::comp_scene`]): the comp camera's view of the layer (as if 3D at its transform),
/// brought back into the layer's own pixel grid through the inverse of how the layer itself
/// composites.
pub(crate) fn comp_scene(ctx: &EvalCtx, layer: &Layer) -> Option<effectcraft_effects::CompScene> {
    let world = ctx.world_matrix(layer);
    let (cam, _, _) = ctx.camera();
    let p = (cam * world).0;
    let back = ctx.layer_to_comp(layer).0.inverse()?.0;
    let rows = [p[0], p[1], p[3]];
    let camera: [[f64; 4]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| back[i][k] * rows[k][j]).sum()));
    let inv = world.inverse();
    let light = three_d::light::lights_at(ctx).first().and_then(|l| {
        let inv = inv.as_ref()?;
        let pos = inv.apply(l.pos);
        let dir = inv.apply_vec(l.dir);
        let len = (dir.x * dir.x + dir.y * dir.y + dir.z * dir.z).sqrt().max(1e-12);
        let kind = match l.kind {
            effectcraft_project::LightKind::Parallel => 0,
            effectcraft_project::LightKind::Ambient => 2,
            _ => 1,
        };
        Some(effectcraft_effects::CompLight { pos: [pos.x, pos.y, pos.z], dir: [dir.x / len, dir.y / len, dir.z / len], color: l.color, kind })
    });
    let camera_layer = ctx.comp.active_camera(ctx.time).is_some();
    Some(effectcraft_effects::CompScene { camera: Some(camera), camera_layer, light })
}

/// Nesting limit for effects that render layers (other layers, other times).
pub(crate) const MAX_FX_DEPTH: usize = 8;

impl EffectHost for FxHost<'_, '_, '_> {
    fn original(&self) -> Option<&Buf> {
        self.original
    }

    fn particles(&self) -> Option<&dyn effectcraft_effects::psim::ParticleSim> {
        self.r.active_accel().and_then(|a| a.particles())
    }
    fn layer(&self, id: u64, masks_and_effects: bool) -> Option<LayerPixels> {
        let other = self.ctx.layer(effectcraft_project::LayerId(id))?;
        if (other.id == self.layer.id && masks_and_effects) || self.r.depth > MAX_FX_DEPTH {
            return None;
        }
        let sub = self.r.nested();
        // A 3D model or primitive layer has no 2D source of its own: an effect referencing one
        // reads it as After Effects does — the layer rendered on its own through the comp's
        // camera (Create 3D Layer Instance's effect), in the layer's effect space (the
        // comp, centred on the layer's anchor).
        if other.source.is_model() {
            let buf = sub.solo_3d(self.ctx, other);
            return Some(self.pixels(other, buf, false));
        }
        // The cached layer buffer is shared; effects get their own copy.
        let buf = if masks_and_effects { (*sub.content_buf(self.ctx, other)?).clone() } else { sub.source(self.ctx, other)? };
        Some(self.pixels(other, buf, true))
    }

    fn layer_masks(&self, id: u64) -> Option<LayerPixels> {
        let other = self.ctx.layer(effectcraft_project::LayerId(id))?;
        if self.r.depth > MAX_FX_DEPTH {
            return None;
        }
        let sub = self.r.nested();
        let buf = (*sub.layer_input(self.ctx, other, 0)?).clone();
        Some(self.pixels(other, buf, false))
    }

    /// The audio of footage layer `id` from `start`, or `None` when the layer is not footage.
    fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let other = self.ctx.layer(effectcraft_project::LayerId(id))?;
        let LayerSource::Footage { item } = &other.source else { return None };
        let item = self.ctx.media_item(other, *item);
        let ItemKind::Footage(f) = &self.r.project.item(item)?.kind else { return None };
        if !f.has_audio {
            return None;
        }
        let st = other.layer_time(Tick::from_seconds_f64(start));
        // Audio ▸ Audio Track.
        self.r.read(|| self.r.footage.audio_track(item, f, effectcraft_project::audio_tracks::layer_track(other), st, frames, rate))
    }

    // Audio Source ▸ Sequence Mix / All Audio Layers (`visualiser`).
    fn comp_audio(&self, from: u32, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
        crate::visualiser::comp_audio(self, from, start, frames, rate)
    }

    // Pixel Motion Blur over AI frames.
    fn ai_frames(&self) -> bool {
        // Also over a Neural Flow Retime before this effect (Neural
        // only; `ai_frames_through` counts every interpolating mode).
        (!self.layer.switches.adjustment && self.r.ai_footage(self.ctx, self.layer).is_some()) || flow_host::neural_through(self) > 0
    }
    // Pixel Motion Blur over Flow Retime's frames (`flow_host`).
    fn ai_frames_through(&self) -> usize {
        flow_host::ai_frames_through(self)
    }

    fn scene_depth(&self, w: u32, h: u32, offset: [f64; 2], scale: f64, behind: Option<u64>) -> Option<effectcraft_effects::depth3d::SceneDepth> {
        crate::scene_depth::scene_depth(self, w, h, offset, scale, behind)
    }

    // CC Particle World's Layer (3D) emitter.
    fn layer_mesh(&self, id: u64, layer_time: f64) -> Option<effectcraft_effects::emit3d::Mesh> {
        crate::emit_mesh::layer_mesh(self, id, layer_time)
    }
    fn layer_mesh_keys(&self, id: u64, layer_times: &[f64]) -> Option<(u64, Vec<u64>)> {
        crate::emit_mesh::layer_mesh_keys(self, id, layer_times)
    }

    // The AI effects skip their model in draft renders when "AI while scrubbing" is off.
    fn draft(&self) -> bool {
        self.r.opts.draft
    }

    // An AI effect's step that couldn't run stops an export.
    fn ai_step_failed(&self, why: &str) {
        ai_fx_host::step_failed(self.r.opts.draft, why);
    }

    fn layer_name(&self) -> Option<String> {
        Some(self.layer.name.clone())
    }

    // AI Upscale's Scale > Auto: how large the layer is drawn at most over its span.
    fn output_scale(&self) -> Option<f64> {
        Some(ai_fx_host::drawn_scale(self.r, self.ctx, self.layer))
    }

    // The depth library's source frames and steady passes.
    fn source_frame(&self) -> Option<effectcraft_effects::source_frame::SourceFrame> {
        ai_fx_host::source_frame(self.r, self.ctx, self.layer, None)
    }
    fn source_frame_at(&self, index: i64) -> Option<effectcraft_effects::source_frame::SourceFrame> {
        ai_fx_host::source_frame(self.r, self.ctx, self.layer, Some(index))
    }
    fn source_content(&self) -> u64 {
        ai_fx_host::source_content(self.r, self.ctx, self.layer)
    }
    fn source_pixels(&self, index: i64) -> Option<Arc<effectcraft_raster::Image>> {
        ai_fx_host::source_pixels(self.r, self.ctx, self.layer, index)
    }
    // In parallel under the caller's AI ticket.
    fn source_pixels_each(&self, idx: &[i64], f: &(dyn Fn(i64, Option<Arc<effectcraft_raster::Image>>) + Sync)) {
        ai_fx_host::source_pixels_each(self.r, self.ctx, self.layer, idx, f);
    }
    fn final_render(&self) -> bool {
        ai_fx_host::final_render(self.r.opts.draft)
    }
    fn provisional(&self) {
        ai::mark_provisional();
    }
    // AI Depth Map's In-Betweens.
    fn source_between(&self) -> bool {
        ai_fx_host::source_between(self.r, self.ctx, self.layer)
    }
    // Flow Retime's source position, frames and AI in-betweens (`flow_host`).
    fn source_position(&self, layer_time: f64) -> Option<effectcraft_effects::flow_retime::SourcePos> {
        flow_host::source_position(self.r, self.ctx, self.layer, layer_time)
    }
    fn self_frame(&self, frame: i64, effects: usize) -> Option<Buf> {
        flow_host::self_frame(self, frame, effects)
    }
    fn ai_inbetween(&self, a: i64, b: i64, w: f32, opts: &effectcraft_effects::flow_retime::InbetweenOpts) -> Option<Buf> {
        flow_host::ai_inbetween(self, a, b, w, opts)
    }
    fn ai_cut(&self, a: i64, b: i64, opts: &effectcraft_effects::flow_retime::InbetweenOpts) -> Option<bool> {
        flow_host::ai_cut(self, a, b, opts) // Neural's cut verdict, for depth
    }
    // The running Flow Retime's kept drawings, and Speed / Source Frame's frames.
    fn drawings(&self) -> effectcraft_effects::flow_retime::DrawingsState {
        flow_host::drawings(self)
    }
    fn source_frame_at_seconds(&self, seconds: f64) -> Option<f64> {
        flow_host::frame_at_seconds(self.r, self.ctx, self.layer, seconds)
    }
    // Motion Weighted / Cel Synth: the AI Engine's cut guard and the source frames.
    fn cut_threshold(&self) -> Option<f32> {
        ai::interpolator().and_then(|i| i.cut_threshold())
    }
    fn flow_pixels(&self, frame: i64) -> Option<Arc<effectcraft_raster::Image>> {
        flow_host::flow_pixels(self, frame)
    }
    fn flow_preview_size(&self) -> Option<(u32, u32)> {
        flow_host::flow_preview_size(self.r, self.ctx, self.layer)
    }
    fn flow_nominal_size(&self) -> Option<(u32, u32)> {
        flow_host::flow_nominal_size(self.r, self.ctx, self.layer)
    }
    fn cancelled(&self) -> bool {
        crate::ai::cancelled()
    }
    fn model_space(&self) -> effectcraft_effects::ai_matte::ModelSpace {
        effectcraft_effects::ai_matte::ModelSpace { space: self.r.pipe.space, linear: self.r.pipe.linear }
    }
    // The flow library's frame identities.
    fn flow_source(&self, frame: i64) -> Option<effectcraft_effects::source_frame::SourceFrame> {
        flow_host::flow_source(self.r, self.ctx, self.layer, frame)
    }
    fn flow_inbetween(&self) -> Option<effectcraft_effects::flow_retime::Inbetween> {
        flow_host::flow_inbetween(self) // Depth for In-betweens ▸ Flow-warped
    }
    fn flow_motion(&self) -> Option<Arc<effectcraft_effects::flow_retime::motion::MotionField>> {
        flow_host::flow_motion(self) // Pixel Motion Blur's fast path
    }
    // A stateful effect's keys (Facet Trace) and its start.
    fn input_identity(&self, layer: Option<u64>) -> Option<u64> {
        match layer {
            None => Some(vapor_host::input_identity(self.r, self.ctx, self.layer, Some(self.index.load(std::sync::atomic::Ordering::Relaxed)))),
            Some(id) => self.ctx.layer(effectcraft_project::LayerId(id)).map(|l| vapor_host::input_identity(self.r, self.ctx, l, None)),
        }
    }
    fn in_point(&self) -> Option<f64> {
        Some(self.layer.layer_time(self.layer.in_point).seconds())
    }
    fn span_markers(&self) -> Option<Vec<f64>> {
        Some(super::beat_host::span_markers(self.ctx, self.layer)) // Flicker / Jolt ▸ Sequence Markers
    }
    fn neural_flow(&self, source: u64, a: i64, b: i64) -> Option<(Arc<effectcraft_effects::flow_lib::PairFlow>, bool)> {
        flow_host::neural_flow(self, source, a, b)
    }
    fn flow_model(&self) -> Option<u64> {
        ai::interpolator().and_then(|i| i.flow_identity()) // Quality ▸ Best's key
    }
    fn neural_min_side(&self) -> u32 {
        ai::interpolator().map_or(0, |i| i.flow_min_side())
    }
    fn fix_source(&self) -> Option<u64> {
        effectcraft_effects::flow_fix::source_identity(self.ctx.project, self.layer)
    }
    // Flow Retime's guides: the time rendered and the masks at other times.
    fn layer_time(&self) -> Option<(f64, f64)> {
        Some((self.layer.layer_time(self.ctx.time).seconds(), self.ctx.comp.frame_rate.as_f64()))
    }
    fn mask_path_at(&self, index: usize, layer_time: f64) -> Option<effectcraft_keyframe::ShapePath> {
        masks::path_at(self.ctx, self.layer, index, layer_time)
    }
    fn comp_time_of(&self, layer_time: f64) -> Option<f64> {
        layer_time.is_finite().then(|| self.layer.comp_time(Tick::from_seconds_f64(layer_time)).seconds())
    }
    fn cutout_mask(&self, req: &effectcraft_effects::autocutout::CutoutReq) -> effectcraft_effects::autocutout::CutoutFrame {
        cutout_store::lookup(req)
    }
    // Remove Background's soft edges.
    fn cutout_soft(&self, key: u64) -> Option<Arc<effectcraft_effects::autocutout::edges::SoftAlpha>> {
        cutout_store::soft(key)
    }
    fn cutout_refine(&self, req: &effectcraft_effects::autocutout::edges::SoftReq) -> Result<Arc<effectcraft_effects::autocutout::edges::SoftAlpha>, String> {
        cutout_model::refine_soft(req)
    }
    fn matte_installed(&self, model: &str) -> bool {
        cutout_model::model().is_some_and(|m| m.matte_installed(model))
    }
    // Flow Retime's FG mattes, Track Layer and Vectors In at the working size.
    fn flow_layer(&self, id: u64, layer_time: f64, w: u32, h: u32) -> Option<(Arc<effectcraft_raster::Image>, [f64; 2])> {
        flow_host::flow_layer(self, id, layer_time, w, h)
    }
    // The audio feature cache's key and time mapping of a footage layer's sound.
    fn audio_source(&self, id: u64) -> Option<effectcraft_effects::audio_feat::AudioSource> {
        audio_feat_host::audio_source(self.ctx, id)
    }
    // And over the comp times the caller will read (an expression Time Remap).
    fn audio_source_over(&self, id: u64, span: [f64; 2]) -> Option<effectcraft_effects::audio_feat::AudioSource> {
        audio_feat_host::audio_source_over(self.ctx, id, span)
    }

    fn prefetch_at(&self, layer_times: &[f64]) {
        if self.r.depth > MAX_FX_DEPTH || self.layer.switches.adjustment {
            return;
        }
        let times: Vec<Tick> = layer_times.iter().map(|t| self.layer.comp_time(Tick::from_seconds_f64(*t))).collect();
        // Kept until read (the previous prefetch's frames go).
        let mut got = self.r.prefetch_ai(self.ctx, self.layer, &times);
        // A Neural Flow Retime before this effect: one request per source pair.
        got.extend(flow_host::prefetch_flow(self, layer_times));
        *self.stash.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = got;
    }

    fn self_at(&self, layer_time: f64, effects: usize) -> Option<Buf> {
        if self.r.depth > MAX_FX_DEPTH || self.layer.switches.adjustment {
            return None;
        }
        let caller = self.index.load(std::sync::atomic::Ordering::Relaxed);
        let n = effects.min(caller);
        let t = self.layer.comp_time(Tick::from_seconds_f64(layer_time));
        // With the prefetched AI in-betweens.
        let sub = Renderer { ai_stash: Some(&self.stash), ..self.r.nested() };
        // Before the first effect: Fill frames ▸ Good's retimed frame, as drawn on.
        if n == 0
            && caller != crate::comp_ai::IMPLICIT_INDEX
            && let Some(b) = crate::comp_ai::retimed_input(&sub, &self.ctx.at(t), self.layer)
        {
            return Some(b);
        }
        if n == 0 && caller != crate::comp_ai::IMPLICIT_INDEX && Renderer::plate_stays_open(self.ctx, self.layer, caller) {
            return sub.effect_stack_input(&self.ctx.at(t), self.layer).map(|b| (*b).clone());
        }
        sub.layer_input(&self.ctx.at(t), self.layer, n).map(|b| (*b).clone())
    }

    fn params_at(&self, layer_time: f64) -> Option<Params> {
        let i = self.index.load(std::sync::atomic::Ordering::Relaxed);
        let g = self.layer.effects()?.groups().nth(i)?;
        let ctx = self.ctx.at(self.layer.comp_time(Tick::from_seconds_f64(layer_time)));
        Some(effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(self.layer, pr)))
    }

    fn param_at(&self, effect_index: usize, id: &str, layer_time: f64) -> Option<effectcraft_keyframe::Value> {
        // Only the one property: a simulation samples it at every step. Its keyframes are read
        // at the requested layer time exactly (mapping it to comp time and back rounds under a
        // fractional stretch, so a Hold key there could read its previous value).
        let p = effect_param(self.layer, effect_index, id)?;
        let lt = Tick::from_seconds_f64(layer_time);
        Some(self.ctx.at(self.layer.comp_time(lt)).value_at_layer_time(self.layer, p, lt))
    }

    fn param_is_static(&self, effect_index: usize, id: &str) -> bool {
        effect_param(self.layer, effect_index, id).is_some_and(|p| p.keys.is_empty() && !p.has_expression())
    }

    fn comp_scene(&self) -> Option<effectcraft_effects::CompScene> {
        Some(comp_scene(self.ctx, self.layer)?.rebased(self.origin))
    }

    fn layer_at(&self, id: u64, comp_time: f64, masks_and_effects: bool) -> Option<LayerPixels> {
        let other = self.ctx.layer(effectcraft_project::LayerId(id))?;
        if (other.id == self.layer.id && masks_and_effects) || !comp_time.is_finite() || self.r.depth > MAX_FX_DEPTH {
            return None;
        }
        let ctx = self.ctx.at(Tick::from_seconds_f64(comp_time));
        let sub = self.r.nested();
        Some(if masks_and_effects {
            self.pixels(other, (*sub.content_buf(&ctx, other)?).clone(), true)
        } else if other.id == self.layer.id {
            self.pixels(other, sub.source(&ctx, other)?, true)
        } else {
            // Preserve other-layer reads: time effects historically see source + masks.
            self.pixels(other, (*sub.layer_input(&ctx, other, 0)?).clone(), false)
        })
    }

    // A layer parameter's read at another comp time (Facet Trace's Stable points
    // read the hold frame's Importance Layer): `layer` / `layer_masks` of a host at that time.
    fn layer_param_at(&self, id: u64, comp_time: f64, source: u32) -> Option<LayerPixels> {
        if !comp_time.is_finite() {
            return None;
        }
        let ctx = self.ctx.at(Tick::from_seconds_f64(comp_time));
        let index = std::sync::atomic::AtomicUsize::new(self.index.load(std::sync::atomic::Ordering::Relaxed));
        let at = FxHost { r: self.r, ctx: &ctx, layer: self.layer, origin: self.origin, index, stash: Default::default(), original: None };
        match source {
            0 => at.layer(id, false),
            1 => at.layer_masks(id),
            _ => at.layer(id, true),
        }
    }
}

/// Parameter `id` (a flattened id: match ids joined by `/`) of effect `effect_index` in
/// `layer`'s stack.
fn effect_param<'a>(layer: &'a Layer, effect_index: usize, id: &str) -> Option<&'a effectcraft_project::Property> {
    let mut g = layer.effects()?.groups().nth(effect_index)?;
    let mut path = id.split('/').peekable();
    while let Some(m) = path.next() {
        if path.peek().is_none() {
            return g.children.iter().find_map(|c| match c {
                effectcraft_project::Node::Prop(p) if p.match_id == m => Some(p),
                _ => None,
            });
        }
        g = g.children.iter().find_map(|c| match c {
            effectcraft_project::Node::Group(sg) if sg.match_id == m => Some(sg),
            _ => None,
        })?;
    }
    None
}

/// The Essential Properties overrides of a precomp layer, evaluated at the context time.
pub fn essential_overrides(ctx: &EvalCtx, layer: &Layer) -> Vec<effectcraft_project::essential::Override> {
    use effectcraft_project::essential;
    let over = essential::overridden(layer);
    let Some(g) = essential::group(layer).filter(|_| !over.is_empty()) else { return vec![] };
    let mut out = vec![];
    g.walk("", &mut |_, p| {
        if over.contains(&p.uid)
            && let Some(control) = essential::control_of(&p.match_id)
        {
            out.push(essential::Override { control, value: ctx.value(layer, p) });
        }
    });
    out
}
