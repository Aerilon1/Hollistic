//! Occlusion culling: what is an occluder, renders with and without culling are
//! byte-identical, layers below an occluder that a layer above reads still work, and covered
//! footage is not decoded.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use effectcraft_color::{BlendMode, Label};
use effectcraft_keyframe::{ShapePath, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{
    AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource, MaskMode, MatteKind, Project, Solid, TrackMatte,
};
use effectcraft_time::{FrameRate, Tick};

use super::{drawn_layers, occludes, set_enabled};
use crate::{FootageSource, Image, RenderOpts, Renderer};

/// Tests that switch culling off, or count what it saves, run one at a time (the switch is
/// process-wide).
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Footage frames: a texture per item and frame, opaque for `AlphaMode::Ignore` footage (as the
/// media pool hands it over), with a soft alpha otherwise (premultiplied). Counts the frames
/// asked of each item.
#[derive(Default)]
struct Clips {
    asked: Mutex<HashMap<ItemId, usize>>,
    /// Items whose frames fail to decode.
    broken: Vec<ItemId>,
    /// Items whose frames come two pixels smaller than the footage says.
    small: Vec<ItemId>,
}

impl Clips {
    fn asked(&self, item: ItemId) -> usize {
        self.asked.lock().unwrap().get(&item).copied().unwrap_or(0)
    }

    fn texture(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Image> {
        *self.asked.lock().unwrap().entry(item).or_default() += 1;
        if self.broken.contains(&item) {
            return None;
        }
        let (w, h) = if self.small.contains(&item) { (f.width - 2, f.height - 2) } else { (f.width, f.height) };
        let seed = item.0 as f32 * 0.71 + f.frame_rate.frame_at(t) as f32 * 0.13;
        let opaque = f.alpha == AlphaMode::Ignore;
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = 0.5 + 0.45 * (x as f32 * 0.37 + y as f32 * 0.23 + seed).sin();
                let a = if opaque { 1.0 } else { (0.25 + 0.75 * ((x + y) as f32 * 0.2 + seed).cos().abs()).min(1.0) };
                img.set(x, y, [v * a, (1.0 - v) * a, 0.5 * a, a]);
            }
        }
        Some(img)
    }
}

impl FootageSource for Clips {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<std::sync::Arc<Image>> {
        self.texture(item, f, t).map(std::sync::Arc::new)
    }
    // Half / Quarter: the frame reduced exactly as `effectcraft_raster::resample` reduces it.
    fn frame_reduced(&self, item: ItemId, f: &Footage, t: Tick, level: u8) -> Option<std::sync::Arc<Image>> {
        let full = self.texture(item, f, t)?;
        Some(std::sync::Arc::new(effectcraft_raster::resample(&full, full.width >> level, full.height >> level)))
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

    /// A clip layer of `w` × `h` footage, centred.
    fn clip(&mut self, w: u32, h: u32, alpha: AlphaMode) -> Layer {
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

    /// A full-frame opaque clip.
    fn full_clip(&mut self) -> Layer {
        self.clip(self.comp.width, self.comp.height, AlphaMode::Ignore)
    }

    fn solid(&mut self, color: [f32; 3], w: u32, h: u32) -> Layer {
        let sid = self.p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
        build::layer(&mut self.p, &self.comp, "Solid", LayerSource::Solid { item: sid }, (w, h), None)
    }

    /// Add on top of the stack.
    fn push(&mut self, l: Layer) -> LayerId {
        let id = l.id;
        self.p.comp_mut(self.cid).unwrap().layers.insert(0, l);
        id
    }

    fn layer_mut(&mut self, id: LayerId) -> &mut Layer {
        self.p.comp_mut(self.cid).unwrap().layers.iter_mut().find(|l| l.id == id).unwrap()
    }

    fn item(&self, id: LayerId) -> ItemId {
        self.p.comp(self.cid).unwrap().layer(id).unwrap().source.item().unwrap()
    }
}

fn set(l: &mut Layer, path: &str, v: Value) {
    l.props.prop_mut(path).unwrap_or_else(|| panic!("no {path}")).value = v;
}

fn add_mask(p: &mut Project, l: &mut Layer) {
    let mut next = p.next_id;
    let m = build::mask(&mut Ids(&mut next), "Mask 1", ShapePath::rect([10.0, 10.0], 20.0, 12.0), MaskMode::Add, [255, 255, 0]);
    p.next_id = next;
    l.props.sub_mut("masks").unwrap().children.push(m.into());
}

fn add_invert(p: &mut Project, l: &mut Layer) {
    let spec = effectcraft_effects::find("ec.channel.invert").unwrap();
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    l.props.sub_mut("effects").unwrap().children.push(g.into());
}

fn opts(scale: f64) -> RenderOpts {
    RenderOpts { scale, ..Default::default() }
}

/// The canvas a top-level frame of the comp renders into.
fn canvas(comp: &Comp, scale: f64) -> (u32, u32) {
    (((comp.width as f64 * scale).round() as u32).max(1), ((comp.height as f64 * scale).round() as u32).max(1))
}

/// Whether layer `id` occludes at time `t` and `scale`.
fn occludes_at(s: &Stack, src: &Clips, scale: f64, t: Tick, id: LayerId) -> bool {
    let r = Renderer::new(&s.p, src, opts(scale));
    let ctx = r.eval_ctx(s.cid, t).unwrap();
    let comp = s.p.comp(s.cid).unwrap();
    occludes(&r, &ctx, comp.layer(id).unwrap(), canvas(comp, scale))
}

/// (layers the walk draws, layers visible) at time `t`.
fn walked(s: &Stack, src: &Clips, scale: f64, t: Tick) -> (usize, usize) {
    let r = Renderer::new(&s.p, src, opts(scale));
    let ctx = r.eval_ctx(s.cid, t).unwrap();
    let visible = r.visible_layers(&ctx);
    let n = visible.len();
    (drawn_layers(&r, &ctx, visible, canvas(s.p.comp(s.cid).unwrap(), scale)).len(), n)
}

fn render(s: &Stack, src: &Clips, scale: f64, t: Tick, cull: bool) -> Image {
    set_enabled(cull);
    let img = Renderer::new(&s.p, src, opts(scale)).comp_frame(s.cid, t);
    set_enabled(true);
    img
}

/// Culled and unculled renders are byte-identical.
fn assert_same(s: &Stack, src: &Clips, scale: f64, t: Tick, label: &str) {
    let a = render(s, src, scale, t, true);
    let b = render(s, src, scale, t, false);
    assert!(a == b, "{label}: the culled render differs");
}

/// A background, then `top` (changed by `edit`) on it: whether `top` occludes, and the render
/// matches the unculled one.
fn case(label: &str, w: u32, h: u32, scale: f64, expect: bool, make: impl FnOnce(&mut Stack, &mut Clips) -> LayerId) {
    let mut s = Stack::new(w, h, BitDepth::Bpc8);
    let bg = s.clip(w, h, AlphaMode::Ignore);
    s.push(bg);
    let mut src = Clips::default();
    let top = make(&mut s, &mut src);
    assert_eq!(occludes_at(&s, &src, scale, Tick::ZERO, top), expect, "{label}");
    assert_eq!(walked(&s, &src, scale, Tick::ZERO).0 < walked(&s, &src, scale, Tick::ZERO).1, expect, "{label}: culled");
    assert_same(&s, &src, scale, Tick::ZERO, label);
}

#[test]
fn occluder_rules() {
    let _g = serial();
    let plain = |s: &mut Stack, _: &mut Clips| {
        let l = s.full_clip();
        s.push(l)
    };
    case("an opaque full-frame clip at 100 %", 48, 28, 1.0, true, plain);
    let edited = |edit: fn(&mut Layer)| {
        move |s: &mut Stack, _: &mut Clips| {
            let mut l = s.full_clip();
            edit(&mut l);
            s.push(l)
        }
    };
    case("99.9 % opacity", 48, 28, 1.0, false, edited(|l| set(l, "transform/opacity", Value::Scalar(99.9))));
    case("scaled to 99 %", 48, 28, 1.0, false, edited(|l| set(l, "transform/scale", Value::Vec3([99.0, 99.0, 100.0]))));
    case("rotated 0.1°", 48, 28, 1.0, false, edited(|l| set(l, "transform/rotation", Value::Scalar(0.1))));
    case("offset half a pixel", 48, 28, 1.0, false, edited(|l| set(l, "transform/position", Value::Vec3([24.5, 14.0, 0.0]))));
    case("offset a whole pixel (an edge uncovered)", 48, 28, 1.0, false, edited(|l| set(l, "transform/position", Value::Vec3([25.0, 14.0, 0.0]))));
    case("Multiply", 48, 28, 1.0, false, edited(|l| l.blend_mode = BlendMode::Multiply));
    case("3D", 48, 28, 1.0, false, edited(|l| l.switches.three_d = true));
    case("Preserve Transparency", 48, 28, 1.0, false, edited(|l| l.preserve_transparency = true));
    case("adjustment layer", 48, 28, 1.0, false, edited(|l| l.switches.adjustment = true));
    case("with a mask", 48, 28, 1.0, false, |s, _| {
        let mut l = s.full_clip();
        add_mask(&mut s.p, &mut l);
        s.push(l)
    });
    case("with an effect", 48, 28, 1.0, false, |s, _| {
        let mut l = s.full_clip();
        add_invert(&mut s.p, &mut l);
        s.push(l)
    });
    case("footage with alpha (a PNG with transparency)", 48, 28, 1.0, false, |s, _| {
        let l = s.clip(48, 28, AlphaMode::Straight);
        s.push(l)
    });
    case("footage marked missing", 48, 28, 1.0, false, |s, _| {
        let l = s.full_clip();
        let item = l.source.item().unwrap();
        if let Some(ItemKind::Footage(f)) = s.p.item_mut(item).map(|i| &mut i.kind) {
            f.missing = true;
        }
        s.push(l)
    });
    case("a frame that fails to decode", 48, 28, 1.0, false, |s, src| {
        let id = plain(s, src);
        src.broken.push(s.item(id));
        id
    });
    case("a frame smaller than the footage says", 48, 28, 1.0, false, |s, src| {
        let id = plain(s, src);
        src.small.push(s.item(id));
        id
    });
    case("the track matte of a layer above", 48, 28, 1.0, false, |s, _| {
        let id = plain(s, &mut Clips::default());
        let mut fill = s.solid([1.0, 0.0, 0.0], 48, 28);
        fill.track_matte = Some(TrackMatte { layer: id, kind: MatteKind::Luma });
        s.push(fill);
        id
    });
    case("a layer with a track matte", 48, 28, 1.0, false, |s, _| {
        let m = s.solid([1.0, 1.0, 1.0], 20, 10);
        let mid = s.push(m);
        let mut l = s.full_clip();
        l.track_matte = Some(TrackMatte { layer: mid, kind: MatteKind::Alpha });
        s.push(l)
    });
    case("a full-frame solid", 48, 28, 1.0, true, |s, _| {
        let l = s.solid([0.2, 0.4, 0.6], 48, 28);
        s.push(l)
    });
    case("a larger solid covering the frame", 48, 28, 1.0, true, |s, _| {
        let l = s.solid([0.2, 0.4, 0.6], 60, 40);
        s.push(l)
    });
    case("a smaller solid", 48, 28, 1.0, false, |s, _| {
        let l = s.solid([0.2, 0.4, 0.6], 40, 28);
        s.push(l)
    });
    // Render scales: coverage at the scaled canvas.
    case("Half, even comp (the source's reduced frame)", 48, 28, 0.5, true, plain);
    case("Quarter, even comp", 48, 28, 0.25, true, plain);
    case("Half, odd comp (the renderer resamples the frame)", 47, 27, 0.5, false, plain);
    case("Half, odd comp, a solid", 47, 27, 0.5, true, |s, _| {
        let l = s.solid([0.2, 0.4, 0.6], 47, 27);
        s.push(l)
    });
    case("3/4 scale (the frame is scaled when placed)", 48, 28, 0.75, false, plain);
}

#[test]
fn motion_blur_and_frame_blending_disqualify() {
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let bg = s.full_clip();
    s.push(bg);
    let top = s.full_clip();
    let top = s.push(top);
    let src = Clips::default();
    assert!(occludes_at(&s, &src, 1.0, Tick::ZERO, top));
    s.p.comp_mut(s.cid).unwrap().enable_motion_blur = true;
    s.layer_mut(top).switches.motion_blur = true;
    let r = Renderer::new(&s.p, &src, RenderOpts { motion_blur: true, ..Default::default() });
    let ctx = r.eval_ctx(s.cid, Tick::ZERO).unwrap();
    let comp = s.p.comp(s.cid).unwrap();
    assert!(!occludes(&r, &ctx, comp.layer(top).unwrap(), canvas(comp, 1.0)), "motion blur");
    s.layer_mut(top).switches.motion_blur = false;
    s.p.comp_mut(s.cid).unwrap().enable_frame_blending = true;
    s.layer_mut(top).switches.frame_blend = effectcraft_project::FrameBlend::FrameMix;
    assert!(!occludes_at(&s, &src, 1.0, Tick::ZERO, top), "frame blending");
}

/// A Fill frames ▸ Good / Best layer (the implicit Flow Retime's in-between) over
/// another layer is never an occluder; with Fill frames off it is.
#[test]
fn a_fill_good_layer_is_never_an_occluder() {
    use effectcraft_project::comp_ai::{CompAi, Fill, FillQuality};
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let bg = s.full_clip();
    s.push(bg);
    let mut top = s.full_clip();
    // A 30 fps clip stretched to 200 %: Fill frames makes its in-betweens.
    top.stretch = 200.0;
    let top = s.push(top);
    let src = Clips::default();
    s.p.comp_mut(s.cid).unwrap().enable_frame_blending = true;
    assert!(occludes_at(&s, &src, 1.0, Tick::ZERO, top), "Fill frames off");
    for q in [FillQuality::Good, FillQuality::Best] {
        s.p.comp_mut(s.cid).unwrap().ai = Some(CompAi { fill: Fill::Auto, fill_quality: q, ..Default::default() });
        let comp = s.p.comp(s.cid).unwrap();
        assert!(crate::comp_ai::fill_good(&s.p, comp, comp.layer(top).unwrap()), "{q:?} applies");
        assert!(!occludes_at(&s, &src, 1.0, Tick::ZERO, top), "{q:?}");
    }
}

/// Small deterministic generator for the random stacks.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn culled_render_is_byte_identical() {
    let _g = serial();
    let mut rng = Rng(0x0700_c0ff_ee12_3457);
    let mut culled = 0;
    for i in 0..20 {
        let (w, h) = if rng.below(2) == 0 { (48, 28) } else { (47, 27) };
        let depth = [BitDepth::Bpc8, BitDepth::Bpc16, BitDepth::Bpc32][rng.below(3) as usize];
        let scale = if rng.below(3) == 0 { 0.5 } else { 1.0 };
        let mut s = Stack::new(w, h, depth);
        let n = 2 + rng.below(4) as usize;
        // Every other stack gets a plain occluder somewhere above the bottom.
        let forced = (i % 2 == 0).then(|| 1 + rng.below(n as u64 - 1) as usize);
        let mut ids: Vec<LayerId> = vec![];
        for k in 0..n {
            let kind = if forced == Some(k) { rng.below(2) } else { rng.below(8) };
            let mut l = match kind {
                0 => s.full_clip(),
                1 => s.solid([0.1 + 0.1 * k as f32, 0.7, 0.3], w, h),
                2 => {
                    let mut l = s.solid([0.9, 0.2 + 0.1 * k as f32, 0.1], 20, 12);
                    let (x, y) = (rng.below(30) as f64, rng.below(16) as f64);
                    set(&mut l, "transform/position", Value::Vec3([x, y, 0.0]));
                    l
                }
                3 => s.clip(w, h, AlphaMode::Straight),
                4 => {
                    let mut l = s.full_clip();
                    match rng.below(5) {
                        0 => set(&mut l, "transform/opacity", Value::Scalar(99.9)),
                        1 => set(&mut l, "transform/position", Value::Vec3([w as f64 / 2.0 + 0.5, h as f64 / 2.0, 0.0])),
                        2 => set(&mut l, "transform/scale", Value::Vec3([99.0, 99.0, 100.0])),
                        3 => l.blend_mode = BlendMode::Multiply,
                        _ => add_mask(&mut s.p, &mut l),
                    }
                    l
                }
                5 => {
                    let mut l = s.solid([1.0, 1.0, 1.0], w, h);
                    l.switches.adjustment = true;
                    add_invert(&mut s.p, &mut l);
                    l
                }
                6 => {
                    let mut l = s.solid([0.3, 0.9, 0.9], w, h);
                    if let Some(&m) = ids.get(rng.below(ids.len().max(1) as u64) as usize) {
                        l.track_matte = Some(TrackMatte { layer: m, kind: MatteKind::Alpha });
                    }
                    l
                }
                _ => {
                    let mut l = s.full_clip();
                    set(&mut l, "transform/rotation", Value::Scalar(0.1));
                    l
                }
            };
            l.name = format!("layer {k} ({kind})");
            ids.push(s.push(l));
        }
        let src = Clips::default();
        for t in [Tick::ZERO, Tick::from_seconds_f64(0.5)] {
            let (drawn, visible) = walked(&s, &src, scale, t);
            if drawn < visible {
                culled += 1;
            }
            assert_same(&s, &src, scale, t, &format!("stack {i} ({w}×{h}, {depth:?}, scale {scale}) at {t:?}"));
        }
    }
    assert!(culled >= 5, "only {culled} renders culled anything: the stacks don't exercise culling");
}

#[test]
fn matte_source_below_occluder_still_works() {
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    // Bottom: a small white solid, the matte of the red layer on top.
    let mut m = s.solid([1.0, 1.0, 1.0], 12, 8);
    set(&mut m, "transform/position", Value::Vec3([10.0, 8.0, 0.0]));
    let mid = s.push(m);
    let occ = s.full_clip();
    let occ = s.push(occ);
    let mut fill = s.solid([1.0, 0.0, 0.0], 48, 28);
    fill.track_matte = Some(TrackMatte { layer: mid, kind: MatteKind::Alpha });
    s.push(fill);
    let src = Clips::default();
    assert!(occludes_at(&s, &src, 1.0, Tick::ZERO, occ));
    assert_eq!(walked(&s, &src, 1.0, Tick::ZERO), (2, 3), "the matte source is culled from the walk");
    let img = render(&s, &src, 1.0, Tick::ZERO, true);
    assert_eq!(img, render(&s, &src, 1.0, Tick::ZERO, false));
    // Inside the matte: the red layer shows over the clip.
    let p = img.get(10, 8);
    assert!(p[0] > 0.99 && p[1] < 0.01, "{p:?}");
    // The same with a matte on an adjustment layer above the occluder.
    let mut adj = s.solid([1.0, 1.0, 1.0], 48, 28);
    adj.switches.adjustment = true;
    add_invert(&mut s.p, &mut adj);
    adj.track_matte = Some(TrackMatte { layer: mid, kind: MatteKind::Alpha });
    s.push(adj);
    assert_same(&s, &src, 1.0, Tick::ZERO, "a matted adjustment layer above the occluder");
}

#[test]
fn covered_footage_is_not_decoded() {
    let _g = serial();
    for scale in [1.0, 0.5] {
        let mut s = Stack::new(48, 28, BitDepth::Bpc8);
        let below = s.full_clip();
        let below = s.push(below);
        let top = s.full_clip();
        let top = s.push(top);
        let (below, top) = (s.item(below), s.item(top));
        let src = Clips::default();
        let frames: Vec<Tick> = (0..24).map(|i| FrameRate::FPS_30.tick_of(i)).collect();
        for &t in &frames {
            render(&s, &src, scale, t, true);
        }
        assert_eq!(src.asked(below), 0, "scale {scale}: the covered clip was decoded");
        assert!(src.asked(top) >= 24, "scale {scale}: the top clip draws");
        let src = Clips::default();
        for &t in &frames {
            render(&s, &src, scale, t, false);
        }
        assert!(src.asked(below) >= 24, "scale {scale}: without culling the covered clip decodes");
    }
}

/// The CPU walk's `blank` flag ("canvas untouched") goes to the first layer drawn: after
/// culling, the occluder. 8 and 16 bpc renders re-quantise only what a layer touched, so a wrong
/// flag shows as unquantised pixels.
#[test]
fn culled_stack_keeps_blank_right() {
    let _g = serial();
    for depth in [BitDepth::Bpc8, BitDepth::Bpc16, BitDepth::Bpc32] {
        let mut s = Stack::new(48, 28, depth);
        let mut soft = s.clip(48, 28, AlphaMode::Straight);
        set(&mut soft, "transform/position", Value::Vec3([24.5, 14.25, 0.0]));
        s.push(soft);
        let occ = s.full_clip();
        s.push(occ);
        // Above: a half-pixel, part-transparent layer the canvas re-quantises after.
        let mut over = s.clip(30, 20, AlphaMode::Straight);
        set(&mut over, "transform/position", Value::Vec3([20.5, 12.5, 0.0]));
        set(&mut over, "transform/opacity", Value::Scalar(63.0));
        s.push(over);
        let src = Clips::default();
        assert_eq!(walked(&s, &src, 1.0, Tick::ZERO), (2, 3), "{depth:?}");
        assert_same(&s, &src, 1.0, Tick::ZERO, &format!("{depth:?}"));
    }
}

#[test]
fn switched_off_culling_walks_every_layer() {
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    for _ in 0..3 {
        let l = s.full_clip();
        s.push(l);
    }
    let src = Clips::default();
    assert_eq!(walked(&s, &src, 1.0, Tick::ZERO), (1, 3));
    set_enabled(false);
    let off = walked(&s, &src, 1.0, Tick::ZERO);
    set_enabled(true);
    assert_eq!(off, (3, 3));
}

/// A comp nested as a precomp layer culls inside its own render; a collapsed precomp's layers
/// draw through the outer comp and are left alone.
#[test]
fn nested_comps_render_the_same() {
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let below = s.full_clip();
    s.push(below);
    let occ = s.full_clip();
    s.push(occ);
    let inner = s.cid;
    let outer_comp = Comp::new(48, 28, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
    let outer = s.p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer_comp.clone().into()));
    let bg = s.solid([0.0, 0.0, 1.0], 48, 28);
    s.p.comp_mut(outer).unwrap().layers.push(bg);
    for collapse in [false, true] {
        let mut pre = build::layer(&mut s.p, &outer_comp, "pre", LayerSource::Comp { item: inner }, (48, 28), None);
        pre.switches.collapse = collapse;
        set(&mut pre, "transform/position", Value::Vec3([26.0, 15.0, 0.0]));
        let pid = pre.id;
        s.p.comp_mut(outer).unwrap().layers.insert(0, pre);
        let src = Clips::default();
        set_enabled(true);
        let a = Renderer::new(&s.p, &src, opts(1.0)).comp_frame(outer, Tick::ZERO);
        set_enabled(false);
        let b = Renderer::new(&s.p, &src, opts(1.0)).comp_frame(outer, Tick::ZERO);
        set_enabled(true);
        assert!(a == b, "collapse {collapse}");
        s.p.comp_mut(outer).unwrap().layers.retain(|l| l.id != pid);
    }
}
