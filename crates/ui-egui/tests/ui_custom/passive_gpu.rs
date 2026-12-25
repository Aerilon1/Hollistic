//! A passive Composition viewer shows a frame composited on the GPU with the same
//! display colour management as a CPU frame (egui_kittest with wgpu; skips without a GPU adapter).

#[allow(unused_imports)]
use crate::common::DockTest as _;
use craft_ui::docking::{Action, Placement, Zone};
use effectcraft_engine::Session;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use effectcraft_ui_egui::panels::viewers::{fail_next_passive_readbacks, shows_gpu_frame};
use effectcraft_ui_egui::{EffectcraftApp, menus};
use egui_kittest::Harness;
use serde_json::json;

/// Auto picks the GPU while it lives (`auto::prefer_gpu_for_tests`).
struct PreferGpu;

impl PreferGpu {
    fn on() -> PreferGpu {
        effectcraft_engine::render::auto::prefer_gpu_for_tests(true);
        PreferGpu
    }
}

impl Drop for PreferGpu {
    fn drop(&mut self) {
        effectcraft_engine::render::auto::prefer_gpu_for_tests(false);
    }
}

fn settle(h: &mut Harness<'_, EffectcraftApp>) {
    for _ in 0..600 {
        h.step();
        if h.state().frames.inflight() == 0 && h.state().frames.last_ms.lock().map(|v| *v > 0.0).unwrap_or(false) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    for _ in 0..8 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// egui_kittest's wgpu setup on the adapter the headless compositor picked (as `ui_gpu` does).
fn same_adapter(name: String) -> eframe::egui_wgpu::WgpuSetup {
    let mut setup = egui_kittest::wgpu::default_wgpu_setup();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut setup {
        let fallback = c.native_adapter_selector.take();
        c.native_adapter_selector = Some(std::sync::Arc::new(move |adapters, surface| {
            let named = |a: &&eframe::wgpu::Adapter| format!("{} ({:?})", a.get_info().name, a.get_info().backend) == name;
            match (adapters.iter().find(named), &fallback) {
                (Some(a), _) => Ok(a.clone()),
                (None, Some(f)) => f(adapters, surface),
                (None, None) => adapters.first().cloned().ok_or_else(|| "No adapter found".to_owned()),
            }
        }));
    }
    setup
}

/// The screenshot's pixel at the centre of automation element `id`.
fn centre_pixel(h: &mut Harness<'_, EffectcraftApp>, id: &str) -> [u8; 4] {
    let e = h.state().auto.find(id).unwrap_or_else(|| {
        let ids: Vec<_> = h.state().auto.previous.iter().map(|e| e.id.clone()).filter(|i| i.contains("iewer")).collect();
        panic!("no {id} in {ids:?}")
    });
    let e = e.rect;
    let shot = h.render().expect("render");
    let (x, y) = ((e[0] + e[2] / 2.0) as u32, (e[1] + e[3] / 2.0) as u32);
    shot.get_pixel(x, y).0
}

/// The harness of the two tests: a 64 px solid on a P3 monitor, the GPU compositor on, a second
/// viewer so the first is passive. `None` without a usable GPU adapter.
fn start() -> Option<Harness<'static, EffectcraftApp>> {
    let Some(probe) = effectcraft_gpu::Gpu::headless() else {
        eprintln!("no GPU adapter: skipping");
        return None;
    };
    let adapter = effectcraft_engine::render::Accelerator::name(&probe);
    let gl = adapter.ends_with("(Gl)");
    drop(probe);
    let mut s = Session::default();
    s.execute("file.projectSettings", json!({"workingSpace": "rec2020"})).unwrap();
    s.execute("prefs.set", json!({"key": "previews.displayProfile", "value": "p3"})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1400.0, 900.0))
        .with_pixels_per_point(1.0)
        .wgpu_setup(same_adapter(adapter))
        .build_eframe(|_| EffectcraftApp::new(s));
    // Upstream builds the compositor on a worker thread (57adb3e3e) and the
    // viewer composites on the CPU meanwhile; a frame rendered then stays a CPU frame. The comp
    // opens once the compositor is attached, so its frames are GPU frames (a test that ran
    // earlier in the process made the UI fast enough to ask for the frame before that).
    for i in 0..1500 {
        h.step();
        if h.state().gpu_adapter().is_some() || (i >= 10 && !h.state().gpu_initializing()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if gl && h.state().gpu_adapter().is_none() {
        eprintln!("egui-wgpu's GL device has WebGL2 limits: the viewer stays on the CPU, skipping");
        return None;
    }
    assert!(h.state().gpu_adapter().is_some(), "GPU compositor on egui-wgpu's device");
    let ctx = h.ctx.clone();
    menus::invoke(h.state_mut(), &ctx, "comp.new", json!({"name": "Display test", "width": 64, "height": 64, "duration": 1})).unwrap();
    menus::invoke(h.state_mut(), &ctx, "layer.newSolid", json!({"name": "Color", "color": "#406080", "width": 64, "height": 64})).unwrap();
    menus::invoke(h.state_mut(), &ctx, "edit.deselectAll", json!({})).unwrap();
    settle(&mut h);
    menus::invoke(h.state_mut(), &ctx, "view.newViewer", json!({})).unwrap();
    // Side by side, so both draw.
    h.state_mut().apply_dock(Action::Move { panel: PanelKind::Viewer(1), anchor: PanelKind::Composition, placement: Placement::Split(Zone::Right) }).unwrap();
    h.state_mut().ui.dock.activate(PanelKind::Composition);
    settle(&mut h);
    Some(h)
}

#[test]
fn a_passive_viewer_converts_a_gpu_frame_like_a_cpu_frame() {
    let _turn = crate::common::turn();
    let Some(mut h) = start() else { return };
    // The old viewer (0) is the passive one now.
    let on_gpu = centre_pixel(&mut h, "viewers.0");
    // The same frame from the CPU.
    h.state_mut().session.execute("render.backend", json!({"backend": "cpu"})).unwrap();
    settle(&mut h);
    let on_cpu = centre_pixel(&mut h, "viewers.0");
    assert!(on_cpu[0] >= 30, "the CPU frame is converted for the monitor: {on_cpu:?}");
    for c in 0..3 {
        assert!((i32::from(on_gpu[c]) - i32::from(on_cpu[c])).abs() <= 3, "GPU {on_gpu:?} vs CPU {on_cpu:?}");
    }
}

/// A readback that fails leaves the GPU frame on screen unconverted, and the next
/// repaint tries again (it used to take the display key as done and wait for another frame).
#[test]
fn a_failed_readback_of_a_passive_viewer_is_retried_on_the_next_repaint() {
    let _turn = crate::common::turn();
    let _gpu = PreferGpu::on(); // GPU frames for the readback to fail on
    let Some(mut h) = start() else { return };
    let shows_gpu = |h: &Harness<'_, EffectcraftApp>| shows_gpu_frame(h.state(), 0);
    assert_eq!(shows_gpu(&h), Some(false), "the GPU frame is converted (a CPU texture) to start with");
    // The monitor changes: the frame is converted again, and this readback fails once.
    fail_next_passive_readbacks(1);
    let ctx = h.ctx.clone();
    menus::invoke(h.state_mut(), &ctx, "prefs.set", json!({"key": "previews.displayProfile", "value": "rec2020"})).unwrap();
    h.step();
    let first = shows_gpu(&h);
    fail_next_passive_readbacks(0);
    assert_eq!(first, Some(true), "the failed readback shows the GPU frame as it is");
    // The frame is the same; the next repaint converts it.
    h.step();
    assert_eq!(shows_gpu(&h), Some(false), "the retry converted it");
}

/// A readback that keeps failing is retried with a back-off (0.1 s doubling
/// to 2 s), not on every repaint, and still converts the frame once it works again.
#[test]
fn a_readback_that_keeps_failing_is_not_retried_on_every_repaint() {
    let _turn = crate::common::turn();
    let _gpu = PreferGpu::on(); // GPU frames for the readback to fail on
    let Some(mut h) = start() else { return };
    const MANY: usize = 1000;
    fail_next_passive_readbacks(MANY);
    let ctx = h.ctx.clone();
    menus::invoke(h.state_mut(), &ctx, "prefs.set", json!({"key": "previews.displayProfile", "value": "rec2020"})).unwrap();
    // 21 repaints, 0.25 s apart (egui_kittest's step): 5 s.
    for _ in 0..21 {
        h.step();
    }
    let tries = MANY - fail_next_passive_readbacks(0);
    assert_eq!(shows_gpu_frame(h.state(), 0), Some(true), "the GPU frame stays on screen unconverted");
    assert!((2..=8).contains(&tries), "{tries} readbacks in 21 repaints (one per repaint without the back-off)");
    // The readback works again: the next try (at most 2 s later) converts the frame.
    for _ in 0..10 {
        h.step();
    }
    assert_eq!(shows_gpu_frame(h.state(), 0), Some(false), "the retry converted it");
}
