//! Viewer frames carry their own submission (the viewer waits for it alone), and
//! their textures go back for the next frame of the same size once the viewer lets go of them.

use effectcraft_project::BitDepth;
use effectcraft_render::Renderer;
use effectcraft_time::Tick;

use crate::DisplayFrame;
use crate::tests::{Pattern, Scene, gpu, opts};

/// A 97 × 61 comp filled with an opaque solid of `color`.
fn solid_scene(color: [f32; 3]) -> Scene {
    let mut s = Scene::new(BitDepth::Bpc8);
    let l = s.solid(color, 97, 61);
    s.push(l);
    s
}

fn display(g: &crate::Gpu, s: &Scene) -> DisplayFrame {
    let mut r = Renderer::new(&s.p, &Pattern, opts());
    r.accel = Some(g);
    g.render_display(&r, s.cid, Tick::ZERO).expect("display frame")
}

/// The centre pixel of a display frame (premultiplied RGBA8).
fn centre(g: &crate::Gpu, f: &DisplayFrame) -> [u8; 4] {
    let bytes = g.read_display(f).expect("readback");
    let i = ((f.height / 2 * f.width + f.width / 2) * 4) as usize;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

#[test]
fn display_frames_carry_their_submission() {
    let Some(g) = gpu() else { return };
    let f = display(g, &solid_scene([1.0, 0.0, 0.0]));
    assert!(f.submission.is_some(), "the frame's own submission index");
    g.wait_frame(&f);
    assert_eq!(centre(g, &f), [255, 0, 0, 255]);
}

#[test]
fn displayed_frames_of_one_size_reuse_their_textures() {
    let Some(g) = gpu() else { return };
    let (red, blue) = (solid_scene([1.0, 0.0, 0.0]), solid_scene([0.0, 0.0, 1.0]));
    let before = g.display_textures_created();
    for i in 0..20 {
        let (s, want) = if i % 2 == 0 { (&red, [255, 0, 0, 255]) } else { (&blue, [0, 0, 255, 255]) };
        let f = display(g, s);
        assert_eq!(centre(g, &f), want, "frame {i} drawn into a reused texture");
    }
    let made = g.display_textures_created() - before;
    assert!(made <= 3, "{made} textures for 20 frames of one size");
    // A frame still held (the frame cache, a viewer) keeps its texture.
    let held = display(g, &red);
    let copy = held.clone();
    drop(held);
    let next = display(g, &blue);
    assert_eq!(centre(g, &copy), [255, 0, 0, 255], "a frame still referenced is not drawn over");
    assert_eq!(centre(g, &next), [0, 0, 255, 255]);
}

/// Review: a frame alive when the kept textures are cleared (the GPU ran out of memory:
/// `Gpu::within_memory` clears them, and the failed frame's texture may be invalid) does not come
/// back for later frames.
#[test]
fn a_frame_alive_at_a_clear_is_not_reused() {
    let Some(g) = gpu() else { return };
    let s = solid_scene([0.0, 1.0, 0.0]);
    let held = display(g, &s);
    g.context().clear_uploads();
    drop(held);
    let before = g.display_textures_created();
    let next = display(g, &s);
    assert_eq!(g.display_textures_created(), before + 1, "a new texture, not the one from before the clear");
    assert_eq!(centre(g, &next), [0, 255, 0, 255]);
}

/// With a cap of one, a frame is recorded only once the frames before are
/// finished; the waits run the finished frames' callbacks themselves (no blocking poll), and the
/// frames still read back right.
#[test]
fn capped_display_frames_wait_for_room() {
    let Some(g) = gpu() else { return };
    let s = solid_scene([0.0, 1.0, 0.0]);
    let mut frames: Vec<DisplayFrame> = vec![];
    for _ in 0..4 {
        g.wait_display_room(1);
        let f = display(g, &s);
        assert!(frames.iter().all(|f| f.done.as_ref().is_some_and(|d| d.at().is_some())), "the frames before were done");
        frames.push(f);
    }
    if let Some(last) = frames.last() {
        g.wait_frame(last);
    }
    assert!(frames.iter().all(|f| f.done.as_ref().is_some_and(|d| d.at().is_some())));
    assert_eq!(centre(g, &frames[0]), [0, 255, 0, 255]);
}

/// The kept textures' bytes count their mip chains.
#[test]
fn kept_textures_count_their_mips() {
    assert_eq!(crate::display_free::texture_bytes(1, 1), 4);
    assert_eq!(crate::display_free::texture_bytes(4, 2), (8 + 2 + 1) * 4);
    let Some(g) = gpu() else { return };
    // A list of its own (the shared device's list changes under the other tests).
    let free = std::sync::Arc::new(crate::display_free::DisplayFree::default());
    let tex = g.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 97, height: 61, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    drop(crate::display_free::Recycle::new(&free, (97, 61), tex.clone()));
    assert_eq!(free.bytes(), crate::display_free::texture_bytes(97, 61));
    // Trimmed oldest first to a byte limit.
    drop(crate::display_free::Recycle::new(&free, (97, 61), tex));
    let one = crate::display_free::texture_bytes(97, 61);
    assert_eq!(free.bytes(), 2 * one);
    assert_eq!(free.trim(2 * one), 2 * one, "within the limit: kept");
    assert_eq!(free.trim(2 * one - 1), one);
    assert_eq!(free.bytes(), one);
    assert_eq!(free.trim(0), 0);
    assert!(g.display_free_bytes() <= 4 * crate::display_free::texture_bytes(16384, 16384));
}
