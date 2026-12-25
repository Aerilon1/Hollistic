//! Plain footage: which layers take the fast path, renders with and without it
//! are byte-identical, the source quantise is skipped only when it changes nothing, and
//! top-level canvases are recycled.

use std::sync::{Mutex, MutexGuard, PoisonError};

use effectcraft_color::{BlendMode, ColorSpace, Label};
use effectcraft_keyframe::{Keyframe, ShapePath, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{
    AlphaMode, BitDepth, Comp, FieldOrder, Footage, FootageKind, FrameBlend, ItemId, ItemKind, Layer, LayerId, LayerSource, MaskMode, MatteKind, Project,
    Solid, TrackMatte,
};
use effectcraft_time::{FrameRate, Tick};

use super::{drawn, on_grid, plain, quantized, set_enabled};
use crate::color::Pipe;
use crate::{FootageSource, Image, RenderOpts, Renderer, canvas_pool};

/// Tests that switch the fast path off run one at a time (the switch is process-wide).
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Footage frames: a texture per item and frame. Items in `grid` come on the 8-bit grid (an RGB
/// source), the others between its steps (a Y'CbCr conversion). Opaque for
/// `AlphaMode::Ignore`, a soft premultiplied alpha otherwise.
#[derive(Default)]
struct Clips {
    grid: Vec<ItemId>,
}

impl Clips {
    fn texture(&self, item: ItemId, f: &Footage, t: Tick) -> Image {
        let seed = item.0 as f32 * 0.71 + f.frame_rate.frame_at(t) as f32 * 0.13;
        let opaque = f.alpha == AlphaMode::Ignore;
        let eight = Pipe { levels: Some(255.0), ..Pipe::of(&Default::default()) };
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let v = 0.5 + 0.45 * (x as f32 * 0.37 + y as f32 * 0.23 + seed).sin();
                let a = if opaque { 1.0 } else { (0.25 + 0.75 * ((x + y) as f32 * 0.2 + seed).cos().abs()).min(1.0) };
                let px = [v * a, (1.0 - v) * a, 0.5 * a, a];
                img.set(x, y, if self.grid.contains(&item) { eight.quantize_px(px) } else { px });
            }
        }
        img
    }
}

impl FootageSource for Clips {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<std::sync::Arc<Image>> {
        Some(std::sync::Arc::new(self.texture(item, f, t)))
    }
    fn frame_reduced(&self, item: ItemId, f: &Footage, t: Tick, level: u8) -> Option<std::sync::Arc<Image>> {
        let full = self.texture(item, f, t);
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

    fn solid(&mut self, color: [f32; 3], w: u32, h: u32) -> Layer {
        let sid = self.p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
        build::layer(&mut self.p, &self.comp, "Solid", LayerSource::Solid { item: sid }, (w, h), None)
    }

    fn push(&mut self, l: Layer) -> LayerId {
        let id = l.id;
        self.p.comp_mut(self.cid).unwrap().layers.insert(0, l);
        id
    }

    fn footage_mut(&mut self, id: LayerId) -> &mut Footage {
        let item = self.p.comp(self.cid).unwrap().layer(id).unwrap().source.item().unwrap();
        match self.p.item_mut(item).map(|i| &mut i.kind) {
            Some(ItemKind::Footage(f)) => f,
            _ => panic!("not footage"),
        }
    }

    fn item(&self, id: LayerId) -> ItemId {
        self.p.comp(self.cid).unwrap().layer(id).unwrap().source.item().unwrap()
    }
}

fn set(l: &mut Layer, path: &str, v: Value) {
    l.props.prop_mut(path).unwrap_or_else(|| panic!("no {path}")).value = v;
}

fn keys(l: &mut Layer, path: &str, a: Value, b: Value) {
    l.props.prop_mut(path).unwrap_or_else(|| panic!("no {path}")).keys = vec![Keyframe::new(Tick::ZERO, a), Keyframe::new(Tick::from_seconds_f64(1.0), b)];
}

fn add_effect(p: &mut Project, l: &mut Layer, id: &str, enabled: bool) {
    let spec = effectcraft_effects::find(id).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    g.enabled = enabled;
    p.next_id = next;
    l.props.sub_mut("effects").unwrap().children.push(g.into());
}

fn add_mask(p: &mut Project, l: &mut Layer) {
    let mut next = p.next_id;
    let m = build::mask(&mut Ids(&mut next), "Mask 1", ShapePath::rect([10.0, 10.0], 20.0, 12.0), MaskMode::Add, [255, 255, 0]);
    p.next_id = next;
    l.props.sub_mut("masks").unwrap().children.push(m.into());
}

fn add_style(p: &mut Project, comp: &Comp, l: &mut Layer) {
    let mut next = p.next_id;
    effectcraft_project::styles::add_style(l, &mut Ids(&mut next), "dropShadow", &comp.global_light, true).unwrap();
    p.next_id = next;
}

/// Whether layer `id` takes the fast path at `scale`.
fn is_plain(s: &Stack, scale: f64, id: LayerId) -> bool {
    let src = Clips::default();
    let r = Renderer::new(&s.p, &src, RenderOpts { scale, ..Default::default() });
    let ctx = r.eval_ctx(s.cid, Tick::ZERO).unwrap();
    let layer = s.p.comp(s.cid).unwrap().layer(id).unwrap();
    let ItemKind::Footage(f) = &s.p.item(s.item(id)).unwrap().kind else { return false };
    plain(&r, &ctx, layer, s.item(id), f)
}

fn render(s: &Stack, src: &Clips, opts: RenderOpts, t: Tick, fast: bool) -> Image {
    set_enabled(fast);
    let img = Renderer::new(&s.p, src, opts).comp_frame(s.cid, t);
    set_enabled(true);
    img
}

/// A background clip and `top` (made by `make`): whether `top` is plain at `scale`, and the
/// renders with and without the fast path are the same bytes.
fn case(label: &str, w: u32, h: u32, scale: f64, expect: bool, make: impl FnOnce(&mut Stack) -> LayerId) {
    let mut s = Stack::new(w, h, BitDepth::Bpc8);
    let bg = s.clip(w, h, AlphaMode::Ignore);
    s.push(bg);
    let top = make(&mut s);
    assert_eq!(is_plain(&s, scale, top), expect, "{label}");
    let src = Clips::default();
    let opts = RenderOpts { scale, ..Default::default() };
    assert!(render(&s, &src, opts, Tick::ZERO, true) == render(&s, &src, opts, Tick::ZERO, false), "{label}: the fast path changed the render");
}

#[test]
fn plain_rules() {
    let _g = serial();
    let clip = |s: &mut Stack| {
        let l = s.clip(40, 20, AlphaMode::Straight);
        s.push(l)
    };
    let edited = |edit: fn(&mut Layer)| {
        move |s: &mut Stack| {
            let mut l = s.clip(40, 20, AlphaMode::Straight);
            edit(&mut l);
            s.push(l)
        }
    };
    let footage = |edit: fn(&mut Footage)| {
        move |s: &mut Stack| {
            let id = clip(s);
            edit(s.footage_mut(id));
            id
        }
    };
    case("a plain clip (an 8-bit H.264 movie)", 48, 28, 1.0, true, clip);
    case("transformed, faded, another blend mode", 48, 28, 1.0, true, |s| {
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        set(&mut l, "transform/position", Value::Vec3([20.5, 13.25, 0.0]));
        set(&mut l, "transform/rotation", Value::Scalar(12.0));
        set(&mut l, "transform/opacity", Value::Scalar(60.0));
        l.blend_mode = BlendMode::Screen;
        s.push(l)
    });
    case("a still", 48, 28, 1.0, true, footage(|f| f.kind = FootageKind::Still));
    case("3/4 scale (placed scaled, not resampled)", 48, 28, 0.75, true, clip);
    case("Half, even footage (the source's reduced frame)", 48, 28, 0.5, true, clip);
    case("Half, odd footage (the renderer resamples it)", 48, 28, 0.5, false, |s| {
        let l = s.clip(39, 21, AlphaMode::Straight);
        s.push(l)
    });
    case("a third (resampled)", 48, 28, 1.0 / 3.0, false, clip);
    case("with a mask", 48, 28, 1.0, false, |s| {
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        add_mask(&mut s.p, &mut l);
        s.push(l)
    });
    case("with an effect", 48, 28, 1.0, false, |s| {
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        add_effect(&mut s.p, &mut l, "ec.channel.invert", true);
        s.push(l)
    });
    case("with an effect switched off", 48, 28, 1.0, false, |s| {
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        add_effect(&mut s.p, &mut l, "ec.channel.invert", false);
        s.push(l)
    });
    case("with a layer style", 48, 28, 1.0, false, |s| {
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        let comp = s.comp.clone();
        add_style(&mut s.p, &comp, &mut l);
        s.push(l)
    });
    case("with a track matte", 48, 28, 1.0, false, |s| {
        let m = s.solid([1.0, 1.0, 1.0], 20, 10);
        let mid = s.push(m);
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        l.track_matte = Some(TrackMatte { layer: mid, kind: MatteKind::Alpha });
        s.push(l)
    });
    case("Preserve Transparency", 48, 28, 1.0, false, edited(|l| l.preserve_transparency = true));
    case("3D", 48, 28, 1.0, false, edited(|l| l.switches.three_d = true));
    case("Invert Alpha", 48, 28, 1.0, false, footage(|f| f.invert_alpha = true));
    case("Separate Fields", 48, 28, 1.0, false, footage(|f| f.fields = FieldOrder::UpperFirst));
    case("missing footage", 48, 28, 1.0, false, footage(|f| f.missing = true));
    case("frame blending", 48, 28, 1.0, false, |s| {
        s.p.comp_mut(s.cid).unwrap().enable_frame_blending = true;
        let mut l = s.clip(40, 20, AlphaMode::Straight);
        l.switches.frame_blend = FrameBlend::FrameMix;
        s.push(l)
    });
    // Project settings: a colour conversion, linear blending, the 2.4 float curve.
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let l = s.clip(40, 20, AlphaMode::Straight);
    let id = s.push(l);
    assert!(is_plain(&s, 1.0, id));
    s.p.settings.working_space = Some(ColorSpace::Rec2020);
    assert!(!is_plain(&s, 1.0, id), "colour managed (a conversion to the working space)");
    s.p.settings.working_space = Some(ColorSpace::Srgb);
    s.p.settings.blend_linear = true;
    assert!(!is_plain(&s, 1.0, id), "blending in linear light");
    s.p.settings = Default::default();
    s.p.settings.working_gamma = 2.4;
    assert!(!is_plain(&s, 1.0, id), "Working Gamma 2.4 (another float curve)");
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
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize]
    }
}

#[test]
fn plain_fast_path_is_byte_identical() {
    let _g = serial();
    let mut rng = Rng(0x0720_5eed_1234_5678);
    let modes = [BlendMode::Normal, BlendMode::Normal, BlendMode::Multiply, BlendMode::Screen, BlendMode::Add, BlendMode::Overlay, BlendMode::Dissolve];
    for seq in 0..30 {
        let depth = [BitDepth::Bpc8, BitDepth::Bpc16, BitDepth::Bpc32][seq % 3];
        let mut s = Stack::new(48, 28, depth);
        let mut src = Clips::default();
        let n = 2 + rng.next() % 3;
        for i in 0..n {
            let alpha = rng.pick(&[AlphaMode::Ignore, AlphaMode::Straight]);
            let (w, h) = rng.pick(&[(48, 28), (40, 20), (32, 16), (21, 13)]);
            let mut l = if i > 0 && rng.next().is_multiple_of(5) { s.solid([0.3, 0.6, 0.2], w, h) } else { s.clip(w, h, alpha) };
            match rng.next() % 4 {
                0 => {}
                1 => set(&mut l, "transform/position", Value::Vec3([20.0 + (rng.next() % 9) as f64, 12.0 + (rng.next() % 5) as f64, 0.0])),
                2 => keys(&mut l, "transform/position", Value::Vec3([10.5, 9.25, 0.0]), Value::Vec3([34.0, 18.75, 0.0])),
                _ => set(&mut l, "transform/scale", Value::Vec3([80.0, 120.0, 100.0])),
            }
            match rng.next() % 3 {
                0 => {}
                1 => set(&mut l, "transform/opacity", Value::Scalar(37.0)),
                _ => keys(&mut l, "transform/opacity", Value::Scalar(100.0), Value::Scalar(20.0)),
            }
            if rng.next().is_multiple_of(4) {
                keys(&mut l, "transform/rotation", Value::Scalar(0.0), Value::Scalar(30.0));
            }
            if rng.next().is_multiple_of(6) {
                l.switches.motion_blur = true;
            }
            l.blend_mode = rng.pick(&modes);
            let id = s.push(l);
            if rng.next().is_multiple_of(2) && matches!(s.p.comp(s.cid).unwrap().layer(id).unwrap().source, LayerSource::Footage { .. }) {
                src.grid.push(s.item(id));
            }
        }
        s.p.comp_mut(s.cid).unwrap().enable_motion_blur = true;
        for scale in [1.0, 0.5, 0.75] {
            for t in [Tick::ZERO, Tick::from_seconds_f64(0.4)] {
                let opts = RenderOpts { scale, motion_blur: seq.is_multiple_of(4), ..Default::default() };
                let before = drawn();
                let a = render(&s, &src, opts, t, true);
                let used = drawn() != before;
                let b = render(&s, &src, opts, t, false);
                assert!(a == b, "sequence {seq} ({depth:?}) at scale {scale}, {t:?}: the fast path changed the render (fast path used: {used})");
            }
        }
    }
}

#[test]
fn colour_managed_clips_take_the_usual_path_and_off_grid_frames_are_quantised_once() {
    let _g = serial();
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let l = s.clip(48, 28, AlphaMode::Ignore);
    let id = s.push(l);
    let mut src = Clips::default();
    let opts = RenderOpts::default();
    // Off the grid (a Y'CbCr movie): quantised into one copy.
    let (a, b) = drawn();
    render(&s, &src, opts, Tick::ZERO, true);
    assert_eq!(drawn(), (a, b + 1), "off-grid frame: one quantised copy");
    // On the grid (an RGB source): placed as decoded.
    src.grid.push(s.item(id));
    render(&s, &src, opts, Tick::ZERO, true);
    assert_eq!(drawn(), (a + 1, b + 1), "on-grid frame: placed as decoded");
    // 32 bpc: nothing to quantise.
    s.p.settings.bit_depth = BitDepth::Bpc32;
    src.grid.clear();
    render(&s, &src, opts, Tick::ZERO, true);
    assert_eq!(drawn(), (a + 2, b + 1), "32 bpc: placed as decoded");
    // Colour managed: converted into a copy, the usual path.
    s.p.settings.working_space = Some(ColorSpace::Rec2020);
    render(&s, &src, opts, Tick::ZERO, true);
    assert_eq!(drawn(), (a + 2, b + 1), "colour-managed clip: the usual path");
}

#[test]
fn the_source_quantise_is_skipped_only_when_it_changes_nothing() {
    let eight = Pipe { levels: Some(255.0), ..Pipe::of(&Default::default()) };
    let sixteen = Pipe { levels: Some(32768.0), ..eight };
    let float = Pipe { levels: None, ..eight };
    let mut img = Image::new(16, 8);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = (i as f32 * 0.137).sin() * 0.6 + 0.4;
        *p = [v, v * 0.5, 1.2 - v, 1.0];
    }
    img.data[3] = [-0.0, f32::NAN, 2.0, 1.0];
    img.data[5] = [0.5, 0.25, 0.75, 0.5];
    for pipe in [eight, sixteen] {
        assert!(!on_grid(&pipe, &img), "{:?}: decoded values between the steps", pipe.levels);
        let mut q = img.clone();
        pipe.quantize(&mut q);
        assert!(quantized(&pipe, &img) == q, "{:?}: one-pass copy = clone + quantise", pipe.levels);
        assert!(on_grid(&pipe, &q), "{:?}: quantised values are on the grid", pipe.levels);
    }
    assert!(on_grid(&float, &img), "32 bpc: nothing is quantised");
    // A frame on the 8-bit grid, resampled (Half of an odd size): off the grid again.
    let mut q = img.clone();
    eight.quantize(&mut q);
    let half = effectcraft_raster::resample(&q, 7, 3);
    assert!(!on_grid(&eight, &half), "a resampled frame is quantised");
}

/// The source quantise skip (`Renderer::masked_source`) outside the fast path: a clip with an
/// effect renders the same with and without it, on and off the grid.
#[test]
fn layers_with_effects_render_the_same_without_the_source_quantise() {
    let _g = serial();
    for depth in [BitDepth::Bpc8, BitDepth::Bpc16] {
        for grid in [false, true] {
            let mut s = Stack::new(48, 28, depth);
            let mut l = s.clip(40, 20, AlphaMode::Straight);
            add_effect(&mut s.p, &mut l, "ec.channel.invert", true);
            set(&mut l, "transform/position", Value::Vec3([22.5, 13.0, 0.0]));
            let id = s.push(l);
            let mut src = Clips::default();
            if grid {
                src.grid.push(s.item(id));
            }
            for scale in [1.0, 0.5] {
                let opts = RenderOpts { scale, ..Default::default() };
                assert!(render(&s, &src, opts, Tick::ZERO, true) == render(&s, &src, opts, Tick::ZERO, false), "{depth:?}, grid {grid}, scale {scale}");
            }
        }
    }
}

#[test]
fn fifty_frames_of_one_size_reuse_one_canvas() {
    let mut s = Stack::new(48, 28, BitDepth::Bpc8);
    let l = s.clip(48, 28, AlphaMode::Ignore);
    s.push(l);
    let src = Clips::default();
    let r = Renderer::new(&s.p, &src, RenderOpts::default());
    let before = canvas_pool::fresh();
    for i in 0..50 {
        let img = r.comp_frame(s.cid, FrameRate::FPS_30.tick_of(i % 30));
        canvas_pool::recycle(img);
    }
    assert!(canvas_pool::fresh() - before <= 2, "{} canvases allocated for 50 frames", canvas_pool::fresh() - before);
}
