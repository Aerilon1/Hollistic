//! Pass 3 of Cache Frames When Idle (Settings ▸ Previews ▸ Pre-render Full
//! resolution for export): after passes 1-2 the work area renders at Full into the export's
//! layer entries in the disk cache, and a Render Queue export then reads them. Off renders none.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui_kittest::Harness;
use serde_json::json;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-ui-1970-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 320 × 180, 10 fps, 1 s comp with a blurred solid; Cache Frames When Idle on (no proxies),
/// the disk cache in `dir` writing every layer, pass 3 `on` or off.
fn setup(dir: &Path, on: bool) -> Session {
    let mut s = Session { exporter: Some(Arc::new(effectcraft_host::FileExporter::default())), ..Default::default() };
    s.execute("comp.new", json!({"name": "P", "width": 320, "height": 180, "frameRate": 10, "duration": 1.0})).unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "Gaussian Blur"})).unwrap();
    s.execute("prop.set", json!({"layer": l, "path": "effects/#1/blurriness", "value": 30})).unwrap();
    s.execute("view.res.full", json!({})).unwrap();
    let folder = dir.join("Disk Cache").to_string_lossy().into_owned();
    s.execute_checked(
        "prefs.set",
        json!({"values": {
            "previews.cacheFramesWhenIdle": true,
            "previews.proxyPrerenderResolution": "off",
            "previews.prerenderFullForExport": on,
            "disk.diskCacheEnabled": true,
            "disk.diskCacheFolder": folder,
        }}),
    )
    .unwrap();
    s.disk_cache.as_ref().expect("disk cache").set_min_layer_ms(0);
    s
}

fn harness(app: EffectcraftApp) -> Harness<'static, EffectcraftApp> {
    Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app)
}

/// Step until `done` (or a minute passes).
fn until(h: &mut Harness<'_, EffectcraftApp>, done: impl Fn(&EffectcraftApp) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline && !done(h.state()) {
        h.step();
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn idle_pass_3_fills_the_disk_cache_and_the_export_reads_it() {
    let _turn = super::common::turn();
    let dir = scratch("on");
    let mut h = harness(EffectcraftApp::new(setup(&dir, true)));
    // The user's C: (1.86 TiB) with 93 GiB free leaves the cache its whole 30 GiB (the
    // reserve was 93 GiB, uncapped: a limit of 0). The next real reading replaces this one.
    let dc = h.state().session.disk_cache.clone().unwrap();
    dc.set_disk_space(Some((1905 << 30, 93 << 30)));
    assert!(dc.limit_bytes() >= 30 << 30, "{:?}", dc.stats());
    until(&mut h, |a| a.export_pass.done() >= 10);
    assert_eq!(h.state().export_pass.done(), 10, "pass 3 rendered the work area");
    until(&mut h, |a| !a.export_pass.running());
    let dc = h.state().session.disk_cache.clone().unwrap();
    dc.flush();
    let before = dc.stats();
    assert!(before.writes >= 10, "{before:?}{}", cache_reserve(&dc)); // integ54
    let out = dir.join("out.mp4").to_string_lossy().into_owned();
    let s = &mut h.state_mut().session;
    s.execute("renderQueue.add", json!({"format": "h264", "output": out})).unwrap();
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    assert!(Path::new(&out).is_file());
    let after = dc.stats();
    let low = low_space(&mut h.state_mut().session);
    // The layer is static: one entry serves every frame (memory hits after the first).
    assert!(after.hits > before.hits, "the export read the pre-rendered layer: {before:?} → {after:?}{low}");
    assert_eq!(after.writes, before.writes, "the export rendered nothing new: {before:?} → {after:?}{low}");
}

/// integ10 — why the disk cache can't hold the pass's entries when its volume is low on
/// space (below the volume's minimum free space the budget caps the render cache at
/// its current size, 0 for this new folder, so every write is evicted at once). A machine reason,
/// not a regression: free space on that volume and run the test again.
fn low_space(s: &mut Session) -> String {
    let Ok(st) = s.execute("cache.status", json!({})) else { return String::new() };
    let gib = |v: &serde_json::Value| v.as_f64().unwrap_or(0.0) / (1u64 << 30) as f64;
    st["volumes"].as_array().into_iter().flatten().filter(|v| v["blocked"] == true).fold(String::new(), |acc, v| {
        acc + &format!(
            "\n(machine: {} is low on space, {:.1} GB free and {:.1} GB must stay free, so the disk cache can't grow: free space there and rerun)",
            v["volume"].as_str().unwrap_or("?"),
            gib(&v["free"]),
            gib(&v["minFree"])
        )
    })
}

/// integ54 — why the disk cache refuses writes when its own volume is short of free
/// space: it keeps 5 % of the disk free, at least 2 GB and at most 50 GB
/// (`disk_cache::free_space_reserve`, the cap of the `min_free`), so its limit is 0 once the
/// volume has less than that free. A machine reason, not a regression: free space there and run
/// the test again.
fn cache_reserve(dc: &effectcraft_engine::render::disk_cache::DiskCache) -> String {
    let limit = dc.limit_bytes();
    let Some((total, free)) = effectcraft_engine::sysinfo::disk_space(dc.folder()).filter(|_| limit < dc.max_bytes()) else { return String::new() };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let reserve = effectcraft_engine::render::disk_cache::free_space_reserve(total);
    format!(
        "\n(machine: the disk cache's volume has {:.1} GB free and the cache keeps {:.1} GB free, so its limit is {:.1} GB and writes past it are refused: free space there and rerun)",
        gib(free),
        gib(reserve),
        gib(limit)
    )
}

#[test]
fn pass_3_off_renders_nothing_for_export() {
    let _turn = super::common::turn();
    let dir = scratch("off");
    let mut h = harness(EffectcraftApp::new(setup(&dir, false)));
    let full = h.state().frame_series(h.state().session.active_comp_id().unwrap(), 1.0);
    until(&mut h, |a| a.frames.cached_frames(&full).len() >= 10);
    h.run_steps(30);
    assert_eq!(h.state().export_pass.done(), 0);
    assert!(!h.state().export_pass.running());
}
