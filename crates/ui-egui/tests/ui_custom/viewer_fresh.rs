//! The viewer presents the frame of the comp as it is: after an effect is
//! added (CC Particle World on a solid in an Advanced 3D comp the presented
//! frame is the comp's current content at every time, its pixels are what the comp renders now,
//! and a freshly opened duplicate's first presented frame is drawn. On the CPU viewer and, with a
//! GPU adapter, on the GPU compositor's frames (egui_kittest with wgpu).

use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::config::MemoryConfig;
use effectcraft_engine::project::ItemId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::frames::to_color_image;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

fn wait_for(h: &mut Harness<'_, EffectcraftApp>, what: &str, mut done: impl FnMut(&mut Harness<'_, EffectcraftApp>) -> bool) {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(60) {
        h.step();
        if done(h) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let app = h.state();
    panic!(
        "timed out waiting for {what}: shown {:?}, wanted content {}",
        app.viewer_shown_key(),
        app.session.active_comp_id().map_or(0, |c| app.shown_series(c).content)
    );
}

/// The viewer of the active comp presents the frame of its current content at the current time,
/// and its pixels are the comp's now (a GPU frame read back; within a few levels of the CPU's).
fn presents_now(h: &mut Harness<'_, EffectcraftApp>) -> bool {
    let app = h.state_mut();
    let Some(cid) = app.session.active_comp_id() else { return false };
    let frame = app.session.active_comp().map_or(0, |c| c.frame_rate.frame_at(app.session.time()));
    let Some(k) = app.viewer_shown_key() else { return false };
    if app.frames.inflight() > 0 || k.comp != cid.0 || k.frame != frame || k.content != app.shown_series(cid).content {
        return false;
    }
    let Some(shown) = app.viewer_pixels() else { return false };
    let scale = f64::from(k.scale) / 1000.0;
    let now = to_color_image(&app.session.render(cid, app.session.time(), app.frame_opts(cid, scale)));
    now.size == shown.size && now.pixels.iter().zip(&shown.pixels).all(|(a, b)| a.to_array().iter().zip(b.to_array()).all(|(x, y)| x.abs_diff(y) <= 6))
}

fn invoke(h: &mut Harness<'_, EffectcraftApp>, id: &str, p: serde_json::Value) -> serde_json::Value {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, id, p).unwrap_or_else(|e| panic!("{id}: {e:?}"))
}

/// Steps for `ms` milliseconds (the background cache fills the comp's frames).
fn settle(h: &mut Harness<'_, EffectcraftApp>, ms: u64) {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(ms) {
        h.step();
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The steps in the app `h`: an Advanced 3D comp with a solid, its frames cached; CC
/// Particle World applied, then the time moved; a duplicate of the comp opened.
fn walk(mut h: Harness<'static, EffectcraftApp>) {
    let cid = invoke(&mut h, "comp.new", json!({"name": "Main", "width": 96, "height": 54, "frameRate": 30, "duration": 3, "renderer": "advanced3d"}))["comp"]
        .as_u64()
        .unwrap();
    let lid = invoke(&mut h, "layer.newSolid", json!({"name": "Plate", "color": "#808890"}))["layer"].as_u64().unwrap();
    wait_for(&mut h, "the first frame", presents_now);
    settle(&mut h, 3000);
    invoke(&mut h, "effect.apply", json!({"layer": lid, "effect": "ec.sim.ccparticleworld"}));
    for t in [0.0, 1.0, 2.0, 1.5] {
        invoke(&mut h, "time.set", json!({"time": t}));
        wait_for(&mut h, &format!("the frame at {t} s after the edit"), presents_now);
    }
    invoke(&mut h, "time.set", json!({"time": 0.0}));
    let dup = invoke(&mut h, "project.duplicate", json!({"items": [cid]}));
    let dup = dup["items"][0].as_u64().expect("the duplicate's id");
    invoke(&mut h, "comp.open", json!({"comp": dup}));
    assert_eq!(h.state().session.active_comp_id(), Some(ItemId(dup)));
    wait_for(&mut h, "the duplicate's first frame", presents_now);
}

/// A temporary disk cache folder (the app keeps one: a frame read back from it must be the comp's now).
struct Disk(std::path::PathBuf);

impl Drop for Disk {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn session(tag: &str) -> (Session, Disk) {
    let d = std::env::temp_dir().join(format!("ec-viewer-fresh-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let mut s = Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() };
    s.disk_cache = Some(effectcraft_engine::render::disk_cache::DiskCache::open(&d, 1 << 30).unwrap());
    (s, Disk(d))
}

#[test]
fn the_viewer_presents_the_current_content_after_an_effect_is_added() {
    let _turn = crate::common::turn();
    let (s, _disk) = session("cpu");
    let mut app = EffectcraftApp::new(s);
    app.ui.start_screen = false;
    app.show_panel(PanelKind::Composition);
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).build_eframe(|_| app);
    h.run_steps(4);
    walk(h);
}

#[test]
fn the_gpu_viewer_presents_the_current_content_after_an_effect_is_added() {
    let _turn = crate::common::turn();
    let Some(probe) = effectcraft_gpu::Gpu::headless() else {
        eprintln!("no GPU adapter: skipping");
        return;
    };
    let adapter = effectcraft_engine::render::Accelerator::name(&probe);
    drop(probe);
    let mut setup = egui_kittest::wgpu::default_wgpu_setup();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut setup {
        let fallback = c.native_adapter_selector.take();
        c.native_adapter_selector = Some(Arc::new(move |adapters, surface| {
            let named = |a: &&eframe::wgpu::Adapter| format!("{} ({:?})", a.get_info().name, a.get_info().backend) == adapter;
            match (adapters.iter().find(named), &fallback) {
                (Some(a), _) => Ok(a.clone()),
                (None, Some(f)) => f(adapters, surface),
                (None, None) => adapters.first().cloned().ok_or_else(|| "No adapter found".to_owned()),
            }
        }));
    }
    let (s, _disk) = session("gpu");
    let mut app = EffectcraftApp::new(s);
    app.ui.start_screen = false;
    app.show_panel(PanelKind::Composition);
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).with_pixels_per_point(1.0).wgpu_setup(setup).build_eframe(|_| app);
    for i in 0..1500 {
        h.step();
        if h.state().gpu_adapter().is_some() || (i >= 10 && !h.state().gpu_initializing()) {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if h.state().gpu_adapter().is_none() {
        eprintln!("no GPU compositor on egui-wgpu's device: skipping");
        return;
    }
    walk(h);
}
