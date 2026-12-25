//! An export hands each frame's canvas back to the canvas pool once the writer
//! has its pixels (`Cx::stream_deep` → `canvas_pool::recycle_shared`), so 50 frames of one size
//! allocate at most two canvases per frame worker, and the files stay what they were (a recycled
//! canvas is cleared: every worker count writes the same bytes).
//!
//! The count is per process and the test binary's other exports run beside this
//! one: the kept canvases are released when the last export streaming ends (`SharedHold`), not
//! when each one does, so a neighbour's end no longer makes this export allocate them again.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, export, set_render_overlap, set_stream_workers};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::{NoFootage, canvas_pool};
use effectcraft_time::{FrameRate, Tick};

/// A size no other test of this binary renders (the pool's counts are per size).
const W: u32 = 62;
const H: u32 = 34;
const FRAMES: u64 = 50;

fn out_dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/canvas_recycle");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// Two solids that move, so every frame differs and a canvas left dirty would show.
fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    comp.background = [0.2, 0.1, 0.3];
    for (k, (start, color, width)) in [(0, [1.0, 0.5, 0.0], 20), (13, [0.0, 0.8, 1.0], 9)].into_iter().enumerate() {
        let sid = p.add_item(&format!("Solid {k}"), Label::Red, None, ItemKind::Solid(Solid { color, width, height: H / 2, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("Solid {k}"), LayerSource::Solid { item: sid }, (width, H / 2), None);
        l.in_point = comp.frame_rate.tick_of(start);
        comp.layers.insert(0, l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn run(p: &Project, cid: ItemId, path: &Path) -> Vec<u8> {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = OutputModule::for_format(OutputFormat::H264);
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path_s,
        sink: None,
        options: Default::default(),
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES);
    std::fs::read(&r.path).expect("read output")
}

#[test]
fn an_export_recycles_its_canvases_and_writes_the_same_file() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = out_dir();
    let (p, cid) = project();
    set_render_overlap(true);
    let mut files = vec![];
    for workers in [3usize, 1, 6] {
        set_stream_workers(workers);
        let before = canvas_pool::fresh_of(W, H);
        files.push(run(&p, cid, &dir.join(format!("w{workers}.mp4"))));
        let fresh = canvas_pool::fresh_of(W, H) - before;
        assert!(fresh <= 2 * workers as u64, "{workers} worker(s): {fresh} canvases allocated for {FRAMES} frames");
    }
    set_stream_workers(0);
    assert!(files.iter().all(|f| f == &files[0]), "the worker count changed the file");
}

/// On the GPU the frames' readbacks fill the recycled canvases
/// (`canvas_pool::spare` in `Enc::download`): every worker count still writes the same file.
/// Skips without a GPU adapter.
#[test]
fn gpu_readbacks_reuse_the_recycled_frames() {
    use effectcraft_render::Accelerator;
    let Some(g) = effectcraft_gpu::Gpu::headless() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = out_dir();
    let (mut p, cid) = project();
    p.settings.gpu_acceleration = true;
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = OutputModule::for_format(OutputFormat::H264);
    let mut files = vec![];
    for workers in [1usize, 4] {
        set_stream_workers(workers);
        let path_s = dir.join(format!("gpu{workers}.mp4")).to_string_lossy().to_string();
        let job = Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: Some(&g as &dyn Accelerator),
            comp: cid,
            settings: &s,
            output: &om,
            path: &path_s,
            sink: None,
            options: Default::default(),
            nested_switches: true,
        };
        let r = export(&job, &mut |_| true).expect("export");
        assert_eq!(r.frames, FRAMES);
        files.push(std::fs::read(&r.path).expect("read output"));
    }
    set_stream_workers(0);
    assert!(files[0] == files[1], "the worker count changed the GPU export");
}
