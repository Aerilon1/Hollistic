//! GPU frames in flight by frame size and card, and a GPU export unchanged by them.

use effectcraft_color::Label;
use effectcraft_export::inflight::{BIG_CARD_BYTES, gpu_inflight_for, probes_streamed, vram_of};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_time::{FrameRate, Tick};

const GIB: u64 = 1 << 30;
const UHD: u64 = 3840 * 2160;
const HD: u64 = 1920 * 1080;

#[test]
fn a_1080p_frame_on_the_main_pcs_card_renders_two_at_once() {
    // The 5060 Ti reports 16 311 MiB.
    assert_eq!(gpu_inflight_for(HD, Some(16_311 << 20)), 2);
    assert_eq!(gpu_inflight_for(HD, Some(24 * GIB)), 2);
    assert_eq!(gpu_inflight_for(1280 * 720, Some(16 * GIB)), 2, "720p");
    assert_eq!(gpu_inflight_for(1080 * 1920, Some(16 * GIB)), 2, "vertical 1080p");
}

#[test]
fn bigger_frames_and_smaller_cards_keep_one_frame() {
    // 4K measured no faster with two.
    assert_eq!(gpu_inflight_for(UHD, Some(16 * GIB)), 1, "4K");
    assert_eq!(gpu_inflight_for(2560 * 1440, Some(16 * GIB)), 1, "1440p");
    assert_eq!(gpu_inflight_for(HD + 1, Some(16 * GIB)), 1);
    for vram in [Some(12 * GIB), Some(8 * GIB), Some(6 * GIB), Some(BIG_CARD_BYTES - 1), None] {
        assert_eq!(gpu_inflight_for(HD, vram), 1, "1080p, {vram:?}");
        assert_eq!(gpu_inflight_for(1280 * 720, vram), 1, "720p, {vram:?}");
    }
}

#[test]
fn the_card_memory_counts_only_for_the_card_the_export_renders_on() {
    let ti = "NVIDIA GeForce RTX 5060 Ti";
    assert_eq!(vram_of("NVIDIA GeForce RTX 5060 Ti (Vulkan)", ti, 16 * GIB), Some(16 * GIB));
    assert_eq!(vram_of("NVIDIA GeForce RTX 5060 Ti (Dx12)", ti, 16 * GIB), Some(16 * GIB));
    // Another card renders: the CUDA device's memory says nothing about it.
    assert_eq!(vram_of("NVIDIA GeForce RTX 2080 Ti (Vulkan)", ti, 16 * GIB), None);
    assert_eq!(vram_of("Intel(R) UHD Graphics 770 (Dx12)", ti, 16 * GIB), None);
    assert_eq!(vram_of("anything", "", 16 * GIB), None);
}

/// A 1080p comp of two moving solids, `frames` frames long.
fn hd_project(frames: u64) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.gpu_acceleration = true;
    let mut comp = Comp::new(1920, 1080, FrameRate::new(30, 1), Tick::from_seconds_f64(frames as f64 / 30.0));
    comp.background = [0.1, 0.2, 0.3];
    for (k, (color, width)) in [([1.0, 0.5, 0.0], 900), ([0.0, 0.8, 1.0], 300)].into_iter().enumerate() {
        let sid = p.add_item(&format!("Solid {k}"), Label::Red, None, ItemKind::Solid(Solid { color, width, height: 500, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("Solid {k}"), LayerSource::Solid { item: sid }, (width, 500), None);
        l.props.prop_mut("transform/position").unwrap().keys = vec![
            effectcraft_keyframe::Keyframe::new(Tick::ZERO, effectcraft_keyframe::Value::Vec3([100.0 + 200.0 * k as f64, 300.0, 0.0])),
            effectcraft_keyframe::Keyframe::new(comp.duration, effectcraft_keyframe::Value::Vec3([1700.0 - 350.0 * k as f64, 750.0, 0.0])),
        ];
        comp.layers.push(l);
    }
    let cid = p.add_item("HD", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// A 1080p GPU export writes the same bytes with one, two and the chooser's frames
/// in flight, H.264 (the GPU's YUV planes, rendered in batches) and ProRes (RGBA read back,
/// streamed). Skips without a GPU adapter.
#[test]
fn gpu_frames_in_flight_leave_a_1080p_export_unchanged() {
    use effectcraft_export::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan};
    use effectcraft_export::{Job, export};
    use effectcraft_render::{Accelerator, NoFootage};
    let Some(g) = effectcraft_gpu::Gpu::headless() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = hd_project(6);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    for format in [OutputFormat::H264, OutputFormat::ProRes] {
        let om = OutputModule::for_format(format);
        let mut files = vec![];
        for n in [1usize, 2, 0] {
            effectcraft_export::inflight::set_gpu_inflight(n);
            let files_in: std::sync::Arc<std::sync::Mutex<Vec<u8>>> = Default::default();
            let into = files_in.clone();
            let sink: Box<effectcraft_export::Sink> = Box::new(move |_: &str, bytes: Vec<u8>| into.lock().unwrap().extend(bytes));
            let job = Job {
                project: &p,
                footage: &NoFootage,
                expr: None,
                accel: Some(&g as &dyn Accelerator),
                comp: cid,
                settings: &s,
                output: &om,
                path: "/out/hd.mov",
                sink: Some(&*sink),
                options: Default::default(),
                nested_switches: true,
            };
            let r = export(&job, &mut |_| true);
            effectcraft_export::inflight::set_gpu_inflight(0);
            assert_eq!(r.expect("export").frames, 6);
            let bytes = std::mem::take(&mut *files_in.lock().unwrap());
            assert!(!bytes.is_empty(), "{format:?}: no output");
            files.push(bytes);
        }
        assert!(files.iter().all(|f| f == &files[0]), "{format:?}: frames in flight changed the file");
    }
}

/// A streamed export measures both compositors on a card below the big-card line
/// (or one not known); on a big card (an RTX 5060 Ti) it stays on the GPU unmeasured.
#[test]
fn streamed_exports_measure_their_compositor_below_the_big_card_line() {
    for vram in [None, Some(6 * GIB), Some(8 * GIB), Some(12 * GIB), Some(BIG_CARD_BYTES - 1)] {
        assert!(probes_streamed(vram), "{vram:?}");
    }
    for vram in [Some(BIG_CARD_BYTES), Some(16_311 << 20), Some(24 * GIB)] {
        assert!(!probes_streamed(vram), "{vram:?}");
    }
}

/// A GPU that fills the frame (no YUV kernel: an H.264 export streams, an image sequence renders
/// in batches).
struct Flat;

impl effectcraft_render::Accelerator for Flat {
    fn name(&self) -> String {
        "flat".into()
    }
    fn comp_frame(&self, r: &effectcraft_render::Renderer, comp: ItemId, _t: Tick) -> Option<effectcraft_render::Image> {
        let c = r.project.comp(comp)?;
        Some(effectcraft_render::Image::filled(c.width, c.height, [0.0, 1.0, 0.0, 1.0]))
    }
    fn supports_effect(&self, _id: &str) -> bool {
        false
    }
    fn effects(&self, _chain: &[effectcraft_render::FxStep], _buf: &effectcraft_effects::Buf, _levels: Option<f32>) -> Option<effectcraft_effects::Buf> {
        None
    }
}

/// The render log of a 20-frame GPU-project export of `om` to `path` on a card of `vram` bytes.
fn render_log(om: &effectcraft_export::render_queue::OutputModule, bpc16: bool, path: &str, vram: Option<u64>) -> String {
    use effectcraft_export::render_queue::{RenderLog, RenderSettings, TimeSpan};
    use effectcraft_export::{Job, JobOptions, Sink, export};
    use std::sync::{Arc, Mutex};
    let mut p = Project::default();
    p.settings.gpu_acceleration = true;
    if bpc16 {
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc16;
    }
    let mut comp = Comp::new(64, 48, FrameRate::new(10, 1), Tick::from_seconds_f64(2.0));
    comp.background = [0.1, 0.1, 0.4];
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.9, 0.3, 0.1], width: 40, height: 30, pixel_aspect: 1.0 }));
    let l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (40, 30), None);
    comp.layers.push(l);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let files: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Default::default();
    let f = files.clone();
    let sink: Box<Sink> = Box::new(move |path: &str, data: Vec<u8>| f.lock().unwrap().push((path.to_string(), data)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let r = pool.install(|| {
        let job = Job {
            project: &p,
            footage: &effectcraft_render::NoFootage,
            expr: None,
            accel: Some(&Flat),
            comp: cid,
            settings: &settings,
            output: om,
            path,
            sink: Some(&*sink),
            options: JobOptions { log: RenderLog::PlusSettings, ..Default::default() },
            nested_switches: true,
        };
        effectcraft_export::inflight::with_card_vram(vram, || export(&job, &mut |_| true))
    });
    assert_eq!(r.expect("export").frames, 20);
    let files = files.lock().unwrap();
    files.iter().find(|(p, _)| p.ends_with("_RenderLog.txt")).map(|(_, d)| String::from_utf8_lossy(d).into_owned()).expect("a render log")
}

/// A batched export (an image sequence; software H.264 and ProRes alike)
/// on a big card stays on the GPU without the probe, which on the 5060 Ti picked the CPU from its
/// cheap first frames and then rendered one CPU frame at a time; a smaller card still measures.
/// W1-Q6: the log says why, without nested parentheses.
#[test]
fn a_batched_export_on_a_big_card_stays_on_the_gpu_unmeasured() {
    use effectcraft_export::render_queue::{OutputFormat, OutputModule};
    if std::env::var_os(effectcraft_export::RENDERER_ENV).is_some() || std::env::var_os("EFFECTCRAFT_GPU_INFLIGHT").is_some() {
        return;
    }
    let png = OutputModule::for_format(OutputFormat::PngSequence);
    let big = render_log(&png, false, "/big/f_[#####].png", Some(16_311 << 20));
    assert!(big.contains("Renderer: GPU Acceleration (the project's renderer, a big card: not measured)"), "{big}");
    assert!(!big.contains("measured on the first frames"), "{big}");
    for vram in [Some(8 * GIB), None] {
        let small = render_log(&png, false, "/small/f_[#####].png", vram);
        assert!(small.contains("(measured on the first frames: GPU "), "{vram:?}: {small}");
    }
}

/// A streamed export on a big card (frame 0 alone first) names the big
/// card, not "too few pending frames to measure".
#[test]
fn a_streamed_export_on_a_big_card_says_why_it_is_unmeasured() {
    use effectcraft_export::render_queue::{OutputFormat, OutputModule, VideoEncoder};
    if std::env::var_os(effectcraft_export::RENDERER_ENV).is_some() || std::env::var_os("EFFECTCRAFT_GPU_INFLIGHT").is_some() {
        return;
    }
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.encoder = VideoEncoder::Software;
    let log = render_log(&om, true, "/big/a.mp4", Some(16 * GIB));
    assert!(log.contains("Renderer: GPU Acceleration (the project's renderer, a big card: not measured)"), "{log}");
    assert!(!log.contains("too few pending frames"), "{log}");
}
