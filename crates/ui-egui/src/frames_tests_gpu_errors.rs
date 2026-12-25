//! GPU failures on the frame workers fall back instead of panicking, and only real
//! out-of-memory errors shrink the GPU frame budget.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::render::ai::Ticket;
use effectcraft_engine::render::{Accelerator, AutoKey, Backend, RenderOpts, Renderer};
use effectcraft_engine::time::Tick;
use effectcraft_gpu::{Gpu, ScopeError};
use serde_json::json;

use super::{FrameImage, FrameKey, Frames, Job, RenderSource, display_image};

/// A 64 × 32 comp with a solid under Invert (an effect the GPU runs).
fn blurred() -> (Session, ItemId) {
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "A", "width": 64, "height": 32, "duration": 1})).unwrap()["comp"].as_u64().unwrap());
    let l = s.execute("layer.newSolid", json!({"comp": cid.0, "color": "#e04020", "width": 40, "height": 20})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "ec.channel.invert"})).unwrap();
    (s, cid)
}

fn job(s: &Session, cid: ItemId, g: &Gpu, opts: RenderOpts) -> Job {
    Job {
        src: RenderSource {
            project: s.project.clone(),
            footage: Arc::new(effectcraft_engine::render::NoFootage),
            expr: None,
            layer_cache: Arc::default(),
            gpu: Some(g.clone()),
            gpu_display: true,
            disk: None,
        },
        key: FrameKey { revision: 1, content: 1, comp: cid.0, frame: 0, scale: 1000, view: 0, opts: 0 },
        comp: cid,
        t: Tick::ZERO,
        opts,
        urgent: false,
        seq: 0,
        ticket: Ticket::new(0),
        ai: false,
        cancel: Arc::default(),
    }
}

fn pixels(img: &FrameImage) -> Option<Vec<u8>> {
    match img {
        FrameImage::Cpu(c) => Some(c.pixels.iter().flat_map(|p| p.to_array()).collect()),
        FrameImage::Gpu(_) | FrameImage::CpuF16(_) => None,
    }
}

/// Item 1: Auto shows the comp on the CPU compositor, whose layer effects run on the GPU. A chain
/// that fails there (validation, as an invalid texture) no longer reaches the device's uncaptured
/// handler: the frame comes back rendered on the CPU, the GPU compositor stays available, and
/// (item 5) the GPU frame budget stays as it was. Skips without a GPU adapter.
#[test]
fn a_failed_effect_on_autos_cpu_side_renders_the_frame_on_the_cpu() {
    let Some((g, _turn)) = super::tests_gpu::shared_gpu() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let (s, cid) = blurred();
    let opts = RenderOpts { backend: Backend::Auto, ..Default::default() };
    let want = display_image(
        Renderer::new(&s.project, &effectcraft_engine::render::NoFootage, RenderOpts { backend: Backend::Cpu, ..opts }).comp_frame_cpu(cid, Tick::ZERO),
    );
    let want: Vec<u8> = want.pixels.iter().flat_map(|p| p.to_array()).collect();
    // Auto picks the CPU side for this comp (the GPU declined it once).
    let auto = g.auto_pick().expect("the GPU keeps Auto's history");
    let key = AutoKey::new(cid, opts.scale, true);
    auto.declined(key);
    let f = Frames::default();
    let budget = f.cache.lock().unwrap().gpu_budget;
    let w = f.worker();
    let job = job(&s, cid, &g, opts);
    g.fail_next_scoped_calls(1);
    let img = w.render_job(&job, true, &effectcraft_engine::render::reads::ReadLog::new());
    assert_eq!(pixels(&img).as_deref(), Some(want.as_slice()), "the frame rendered on the CPU");
    assert!(g.context().check_health().is_ok(), "the GPU compositor stays available");
    assert!(!w.gpu_retired.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(f.cache.lock().unwrap().gpu_budget, budget, "a validation error keeps the GPU frame budget");
    // Rendered again without the GPU, not timed as Auto's CPU side (its effects failed there).
    assert_eq!(auto.stats(key).map(|st| st.cpu_frames), Some(0), "the failed CPU-side frame isn't timed");
    // The next frame: Auto's CPU side with the effects on the GPU again.
    let next = w.render_job(&job, true, &effectcraft_engine::render::reads::ReadLog::new());
    assert!(pixels(&next).is_some_and(|p| p.len() == want.len()), "a CPU-side frame");
    assert_eq!(auto.stats(key).map(|st| st.cpu_frames), Some(1), "timed for Auto");
    assert!(g.context().check_health().is_ok());
}

/// Item 5: only a real out-of-memory error halves the GPU frame budget. Skips without a GPU adapter.
#[test]
fn only_running_out_of_memory_shrinks_the_gpu_frame_budget() {
    let Some((g, _turn)) = super::tests_gpu::shared_gpu() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let f = Frames::default();
    let budget = f.cache.lock().unwrap().gpu_budget;
    let w = f.worker();
    w.gpu_attempt_failed(&g, &ScopeError::Validation("Texture with '' label is invalid".into()));
    assert_eq!(f.cache.lock().unwrap().gpu_budget, budget);
    w.gpu_attempt_failed(&g, &ScopeError::OutOfMemory("Out of Memory".into()));
    assert_eq!(f.cache.lock().unwrap().gpu_budget, budget / 2);
}
