//! Plain footage on the GPU walk: a decoded frame uploads once while the source
//! keeps it, a different frame, reduced level or bit depth uploads again, and renders are
//! byte-identical to the copying path (also when served from the cache). Skips without an
//! adapter.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use effectcraft_color::{BlendMode, Label};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build;
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, Project, Solid};
use effectcraft_raster::Image;
use effectcraft_render::color::Pipe;
use effectcraft_render::plain_footage::set_enabled;
use effectcraft_render::{Backend, FootageSource, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

use crate::tests::{gpu, set};

/// Textured frames kept per (item, frame, level) like the media pool keeps them: asking again
/// hands over the same `Arc`. Items in `grid` come on the 8-bit grid (an RGB source).
#[derive(Default)]
struct Pool {
    frames: Mutex<HashMap<(ItemId, i64, u8), Arc<Image>>>,
    grid: Vec<ItemId>,
}

impl Pool {
    fn get(&self, item: ItemId, f: &Footage, t: Tick, level: u8) -> Arc<Image> {
        let i = f.frame_rate.frame_at(t);
        let mut m = self.frames.lock().unwrap();
        m.entry((item, i, level))
            .or_insert_with(|| {
                let seed = item.0 as f32 * 0.71 + i as f32 * 0.13;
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
                if level > 0 {
                    img = effectcraft_raster::resample(&img, f.width >> level, f.height >> level);
                }
                Arc::new(img)
            })
            .clone()
    }
}

impl FootageSource for Pool {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        Some(self.get(item, f, t, 0))
    }
    fn frame_reduced(&self, item: ItemId, f: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        Some(self.get(item, f, t, level))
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

    fn push(&mut self, l: Layer) -> ItemId {
        let item = l.source.item().unwrap();
        self.p.comp_mut(self.cid).unwrap().layers.insert(0, l);
        item
    }
}

/// The GPU render of `s` at `t` with the fast path on or off (`None` without an adapter).
fn render(s: &Stack, src: &Pool, opts: RenderOpts, t: Tick, fast: bool) -> Option<Image> {
    let g = gpu()?;
    let mut r = Renderer::new(&s.p, src, RenderOpts { backend: Backend::Gpu, ..opts });
    r.accel = Some(g);
    set_enabled(fast);
    let img = g.render(&r, s.cid, t);
    set_enabled(true);
    Some(img.expect("the GPU renders the frame"))
}

/// Images uploaded while rendering `s` once, with the fast path on or off.
fn uploads(s: &Stack, src: &Pool, scale: f64, t: Tick, fast: bool) -> u64 {
    let Some(g) = gpu() else { return 0 };
    let before = g.ctx.transfer_stats().uploads;
    render(s, src, RenderOpts { scale, ..Default::default() }, t, fast);
    g.ctx.transfer_stats().uploads - before
}

/// What the copying path uploads for a frame (it copies, so uploads, every frame): rendered
/// twice, the first warming up anything else the walk keeps.
fn baseline(s: &Stack, src: &Pool, scale: f64, t: Tick) -> u64 {
    uploads(s, src, scale, t, false);
    uploads(s, src, scale, t, false)
}

#[test]
fn a_decoded_frame_uploads_once() {
    if gpu().is_none() {
        return;
    }
    for grid in [false, true] {
        let mut s = Stack::new(48, 28, BitDepth::Bpc8);
        let l = s.clip(40, 20, AlphaMode::Straight);
        let item = s.push(l);
        let src = Pool { grid: if grid { vec![item] } else { vec![] }, ..Default::default() };
        let off = baseline(&s, &src, 1.0, Tick::ZERO);
        assert!(off >= 1, "grid {grid}: the copying path uploads the frame");
        assert_eq!(uploads(&s, &src, 1.0, Tick::ZERO, true), off, "grid {grid}: the first time, the frame uploads");
        assert_eq!(uploads(&s, &src, 1.0, Tick::ZERO, true), off - 1, "grid {grid}: the same frame again uploads nothing new");
        let next = FrameRate::FPS_30.tick_of(1);
        assert_eq!(uploads(&s, &src, 1.0, next, true), off, "grid {grid}: the next frame uploads");
        // Half: the source's reduced frame (another level, another frame object).
        let half = baseline(&s, &src, 0.5, Tick::ZERO);
        assert_eq!(uploads(&s, &src, 0.5, Tick::ZERO, true), half, "grid {grid}: the reduced frame uploads");
        assert_eq!(uploads(&s, &src, 0.5, Tick::ZERO, true), half - 1, "grid {grid}: the reduced frame again uploads nothing new");
        // The same frame object at another bit depth is quantised differently: uploads again.
        s.p.settings.bit_depth = BitDepth::Bpc16;
        let off = baseline(&s, &src, 1.0, Tick::ZERO);
        assert_eq!(uploads(&s, &src, 1.0, Tick::ZERO, true), off, "grid {grid}: 16 bpc uploads its own texture");
        assert_eq!(uploads(&s, &src, 1.0, Tick::ZERO, true), off - 1, "grid {grid}: and keeps it");
    }
}

#[test]
fn plain_footage_renders_the_same_on_the_gpu() {
    if gpu().is_none() {
        return;
    }
    let modes = [BlendMode::Normal, BlendMode::Multiply, BlendMode::Screen, BlendMode::Add, BlendMode::Dissolve];
    for (i, depth) in [BitDepth::Bpc8, BitDepth::Bpc16, BitDepth::Bpc32].into_iter().enumerate() {
        for scale in [1.0, 0.5, 0.75] {
            let mut s = Stack::new(48, 28, depth);
            let bg = s.clip(48, 28, AlphaMode::Ignore);
            let bg = s.push(bg);
            let mut a = s.clip(40, 20, AlphaMode::Straight);
            set(&mut a, "transform/position", Value::Vec3([22.5, 13.25, 0.0]));
            a.props.prop_mut("transform/opacity").unwrap().keys =
                vec![Keyframe::new(Tick::ZERO, Value::Scalar(100.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(30.0))];
            a.blend_mode = modes[i % modes.len()];
            s.push(a);
            let sol = s.solid([0.2, 0.5, 0.7], 20, 10);
            s.push(sol);
            let mut b = s.clip(32, 16, AlphaMode::Straight);
            b.props.prop_mut("transform/rotation").unwrap().keys =
                vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(40.0))];
            b.blend_mode = modes[(i + 2) % modes.len()];
            b.switches.motion_blur = true;
            let b = s.push(b);
            s.p.comp_mut(s.cid).unwrap().enable_motion_blur = true;
            let src = Pool { grid: vec![bg, b], ..Default::default() };
            for t in [Tick::ZERO, Tick::from_seconds_f64(0.5)] {
                let opts = RenderOpts { scale, motion_blur: i == 1, ..Default::default() };
                let Some(want) = render(&s, &src, opts, t, false) else { return };
                // Twice: an upload, then the cached texture.
                for pass in 0..2 {
                    let Some(got) = render(&s, &src, opts, t, true) else { return };
                    assert!(got == want, "{depth:?} at scale {scale}, {t:?}, pass {pass}: the fast path changed the GPU render");
                }
            }
        }
    }
}

/// A footage frame the pool let go can never be hit again: its texture goes at
/// the next footage upload (as `upload_buf` drops a freed buffer's at once), not only once the
/// upload budget is full. Playback of a 4K clip held ~1.5 GB of such textures (11 frames at
/// 16 B/px) before.
#[test]
fn a_dropped_frames_texture_goes_at_the_next_upload() {
    let Some(g) = gpu() else { return };
    let ctx = &g.ctx;
    ctx.clear_uploads();
    let frame = |v: f32| Arc::new(Image::filled(8, 4, [v, v, v, 1.0]));
    let a = frame(0.25);
    assert!(ctx.upload_footage(&a, None, || std::borrow::Cow::Borrowed(a.as_ref())).is_some());
    drop(a);
    let b = frame(0.5);
    assert!(ctx.upload_footage(&b, None, || std::borrow::Cow::Borrowed(b.as_ref())).is_some());
    let u = ctx.uploads.lock().unwrap();
    assert_eq!(u.map.len(), 1, "only the live frame's texture is kept");
    assert_eq!(u.bytes, 8 * 4 * 16);
    drop(u);
    ctx.clear_uploads();
}
