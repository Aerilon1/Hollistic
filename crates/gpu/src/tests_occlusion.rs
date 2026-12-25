//! Occlusion culling on the GPU walk: renders with and without culling are
//! byte-identical, and a clip under an opaque full-frame clip is not decoded (also when its
//! effects would run resident, through `Renderer::layer_input`). Skips without an adapter.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use effectcraft_color::{BlendMode, Label};
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, MatteKind, Project, Solid, TrackMatte};
use effectcraft_raster::Image;
use effectcraft_render::occlusion::set_enabled;
use effectcraft_render::{Backend, FootageSource, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

use crate::tests::{gpu, set};

/// Textured frames, opaque for `AlphaMode::Ignore` footage; counts the frames asked per item.
#[derive(Default)]
struct Clips {
    asked: Mutex<HashMap<ItemId, usize>>,
}

impl Clips {
    fn asked(&self, item: ItemId) -> usize {
        self.asked.lock().unwrap().get(&item).copied().unwrap_or(0)
    }
}

impl FootageSource for Clips {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        *self.asked.lock().unwrap().entry(item).or_default() += 1;
        let seed = item.0 as f32 * 0.71 + f.frame_rate.frame_at(t) as f32 * 0.13;
        let opaque = f.alpha == AlphaMode::Ignore;
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let v = 0.5 + 0.45 * (x as f32 * 0.37 + y as f32 * 0.23 + seed).sin();
                let a = if opaque { 1.0 } else { (0.25 + 0.75 * ((x + y) as f32 * 0.2 + seed).cos().abs()).min(1.0) };
                img.set(x, y, [v * a, (1.0 - v) * a, 0.5 * a, a]);
            }
        }
        Some(Arc::new(img))
    }
}

struct Stack {
    p: Project,
    cid: ItemId,
    comp: Comp,
}

impl Stack {
    fn new(w: u32, h: u32, depth: BitDepth) -> Stack {
        let mut p = Project::default();
        p.settings.bit_depth = depth;
        let comp = Comp::new(w, h, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        Stack { p, cid, comp }
    }

    fn clip(&mut self, alpha: AlphaMode) -> Layer {
        let (w, h) = (self.comp.width, self.comp.height);
        let f = Footage {
            path: format!("clip{}.mp4", self.p.next_id),
            kind: FootageKind::Video,
            width: w,
            height: h,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            alpha,
            loop_count: 1,
            ..Default::default()
        };
        let fid = self.p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
        build::layer(&mut self.p, &self.comp, "clip", LayerSource::Footage { item: fid }, (w, h), None)
    }

    fn solid(&mut self, color: [f32; 3], w: u32, h: u32) -> Layer {
        let sid = self.p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
        build::layer(&mut self.p, &self.comp, "Solid", LayerSource::Solid { item: sid }, (w, h), None)
    }

    fn push(&mut self, l: Layer) -> effectcraft_project::LayerId {
        let id = l.id;
        self.p.comp_mut(self.cid).unwrap().layers.insert(0, l);
        id
    }

    fn effect(&mut self, l: &mut Layer, id: &str) {
        let spec = effectcraft_effects::find(id).unwrap();
        let mut next = self.p.next_id;
        let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        self.p.next_id = next;
        l.props.sub_mut("effects").unwrap().children.push(g.into());
    }
}

/// The GPU render of `s` at `t` with culling on or off (`None` without an adapter).
fn render(s: &Stack, src: &Clips, scale: f64, t: Tick, cull: bool) -> Option<Image> {
    let g = gpu()?;
    let mut r = Renderer::new(&s.p, src, RenderOpts { backend: Backend::Gpu, scale, ..Default::default() });
    r.accel = Some(g);
    set_enabled(cull);
    let img = g.render(&r, s.cid, t);
    set_enabled(true);
    Some(img.expect("the GPU renders the frame"))
}

#[test]
fn culled_render_is_byte_identical_on_the_gpu() {
    if gpu().is_none() {
        return;
    }
    for (i, depth) in [BitDepth::Bpc8, BitDepth::Bpc16, BitDepth::Bpc32].into_iter().enumerate() {
        for scale in [1.0, 0.5] {
            let mut s = Stack::new(48, 28, depth);
            let mut below = s.clip(AlphaMode::Straight);
            set(&mut below, "transform/position", Value::Vec3([24.5, 14.25, 0.0]));
            let below = s.push(below);
            let mut fx = s.clip(AlphaMode::Ignore);
            s.effect(&mut fx, "ec.channel.invert");
            s.push(fx);
            // The occluder: a clip or a solid.
            let occ = if i % 2 == 0 { s.clip(AlphaMode::Ignore) } else { s.solid([0.2, 0.5, 0.7], 48, 28) };
            s.push(occ);
            let mut over = s.solid([1.0, 0.0, 0.0], 48, 28);
            over.track_matte = Some(TrackMatte { layer: below, kind: MatteKind::Alpha });
            s.push(over);
            let mut adj = s.solid([1.0, 1.0, 1.0], 48, 28);
            adj.switches.adjustment = true;
            s.effect(&mut adj, "ec.channel.invert");
            s.push(adj);
            let mut mul = s.clip(AlphaMode::Straight);
            mul.blend_mode = BlendMode::Multiply;
            s.push(mul);
            let src = Clips::default();
            for t in [Tick::ZERO, Tick::from_seconds_f64(0.5)] {
                let (Some(a), Some(b)) = (render(&s, &src, scale, t, true), render(&s, &src, scale, t, false)) else { return };
                assert!(a == b, "{depth:?} at scale {scale}, {t:?}: the culled GPU render differs");
            }
        }
    }
}

#[test]
fn covered_footage_is_not_decoded_on_the_gpu() {
    if gpu().is_none() {
        return;
    }
    // A covered clip with effects would run them resident (`layer_input`); a plain one uploads.
    for effects in [false, true] {
        let mut s = Stack::new(48, 28, BitDepth::Bpc8);
        let mut below = s.clip(AlphaMode::Ignore);
        if effects {
            s.effect(&mut below, "ec.channel.invert");
        }
        let below = s.push(below);
        let top = s.clip(AlphaMode::Ignore);
        let top = s.push(top);
        let comp = s.p.comp(s.cid).unwrap();
        let (below, top) = (comp.layer(below).unwrap().source.item().unwrap(), comp.layer(top).unwrap().source.item().unwrap());
        let frames: Vec<Tick> = (0..24).map(|i| FrameRate::FPS_30.tick_of(i)).collect();
        let src = Clips::default();
        for &t in &frames {
            render(&s, &src, 1.0, t, true);
        }
        assert_eq!(src.asked(below), 0, "effects {effects}: the covered clip was decoded");
        assert!(src.asked(top) >= 24, "effects {effects}: the top clip draws");
        let src = Clips::default();
        for &t in &frames {
            render(&s, &src, 1.0, t, false);
        }
        assert!(src.asked(below) >= 24, "effects {effects}: without culling the covered clip decodes");
    }
}
