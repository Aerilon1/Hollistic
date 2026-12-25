//! An export's GPU frames that fail (an invalid texture, an allocation) render on
//! the CPU and the export goes on: they ran outside any error scope, so wgpu's default handler
//! panicked the `ec-export` thread ("a frame failed to render") and the app's retired the GPU
//! compositor. Skips without a GPU adapter.

use effectcraft_color::Label;
use effectcraft_export::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, Sink, export};
use effectcraft_gpu::Gpu;
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::{Accelerator, NoFootage};
use effectcraft_time::{FrameRate, Tick};

const FRAMES: u64 = 10;

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.gpu_acceleration = true;
    let mut comp = Comp::new(64, 48, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    comp.background = [0.1, 0.1, 0.4];
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.9, 0.3, 0.1], width: 40, height: 30, pixel_aspect: 1.0 }));
    let l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (40, 30), None);
    comp.layers.insert(0, l);
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

#[test]
fn an_export_whose_gpu_frames_fail_finishes_with_every_frame() {
    let Some(g) = Gpu::headless() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let (p, cid) = project();
    let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = OutputModule::for_format(OutputFormat::H264);
    let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: Some(&g as &dyn Accelerator),
        comp: cid,
        settings: &settings,
        output: &om,
        path: "/gpu-fallback/export.mp4",
        sink: Some(&*sink),
        options: Default::default(),
        nested_switches: true,
    };
    // Three frames' GPU attempts meet a validation error (as a texture that is invalid).
    g.fail_next_scoped_calls(3);
    let r = export(&job, &mut |_| true).expect("the export finishes");
    assert_eq!(r.frames, FRAMES, "every frame");
    assert_eq!(g.scoped_failures_left(), 0, "the export's frames met the failures");
    assert!(g.available(), "the GPU compositor stays available");
    let again = export(&job, &mut |_| true).expect("a second export");
    assert_eq!(again.frames, FRAMES);
}
