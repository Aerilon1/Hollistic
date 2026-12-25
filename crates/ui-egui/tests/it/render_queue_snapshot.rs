//! Headless look at the Render Queue panel (wgpu offscreen). Ignored by default (needs a GPU
//! adapter); run with
//! `RQ_SNAPSHOT=/abs/out.png cargo test -p effectcraft-ui-egui --test it render_queue_snapshot:: -- --ignored`.

use crate::gpu_test::RenderSerial;
use effectcraft_engine::Session;
use effectcraft_engine::project::render_queue::RenderStatus;
use effectcraft_ui_egui::EffectcraftApp;
use egui_kittest::Harness;
use serde_json::json;

#[test]
#[ignore]
fn render_queue_panel_snapshot() {
    let _turn = crate::turn::turn();
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.execute("renderQueue.add", json!({"output": "/renders/[compName].[fileExtension]", "resolution": "half", "timeSpan": "comp"})).unwrap();
    s.execute("renderQueue.add", json!({"format": "prores", "channels": "rgba", "output": "/renders/[compName]_alpha.mov"})).unwrap();
    s.execute("renderQueue.add", json!({"format": "png", "output": "/renders/frames/[compName]_[#####].png", "timeSpan": "workArea"})).unwrap();
    s.execute("renderQueue.add", json!({"format": "gif", "resolution": "quarter"})).unwrap();
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        p.render_queue[0].status = RenderStatus::Done;
        p.render_queue[0].started = Some(1_790_000_000);
        p.render_queue[0].render_time = Some(12.4);
        p.render_queue[1].status = RenderStatus::Failed("disk full".into());
        p.render_queue[1].started = Some(1_790_000_013);
        p.render_queue[1].render_time = Some(0.8);
        p.render_queue[3].render = false;
        p.render_queue[3].status = RenderStatus::Unqueued;
    }
    let ids: Vec<u64> = s.project.render_queue.iter().take(3).map(|i| i.id).collect();
    let mut app = Some(EffectcraftApp::new(s));
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| app.take().expect("app"));
    h.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("rq-ui"), (ids, None::<u64>)));
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::RenderQueue);
    h.run_steps(4);
    let img = h.render_serialized().expect("render");
    let out = std::env::var("RQ_SNAPSHOT").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out/render_queue.png").into());
    if let Some(d) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    img.save(&out).unwrap();
}

/// Edit ▸ Templates ▸ Output Module… (`RQ_TEMPLATES_SNAPSHOT=/abs/out.png`).
#[test]
#[ignore]
fn templates_dialog_snapshot() {
    let _turn = crate::turn::turn();
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.execute("renderQueue.add", json!({"output": "/renders/[compName].[fileExtension]"})).unwrap();
    s.execute("renderQueue.saveTemplate", json!({"kind": "outputModule", "name": "Web Delivery", "item": s.project.render_queue[0].id, "params": {"format": "webm", "resize": {"preset": "HDTV 720"}}}))
        .unwrap();
    let kind = std::env::var("RQ_TEMPLATES_KIND").unwrap_or_else(|_| "outputModule".into());
    s.execute("app.templates", json!({"kind": kind})).unwrap();
    let mut app = Some(EffectcraftApp::new(s));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| app.take().expect("app"));
    h.run_steps(4);
    assert!(h.state().dialog.is_some(), "the Templates dialog is open");
    let img = h.render_serialized().expect("render");
    let out = std::env::var("RQ_TEMPLATES_SNAPSHOT").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out/rq_templates.png").into());
    if let Some(d) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    img.save(&out).unwrap();
}

/// The settings panel at a narrow, a medium and a wide panel size, for H.264, ProRes,
/// WebM and a PNG sequence, and with several items open: `RQ_SETTINGS_DIR=/abs/dir` gets
/// `rq_<width>_<scene>.png`; `RQ_SETTINGS_SCENES=h264,several` limits the scenes.
#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn render_queue_settings_snapshots() {
    let _turn = crate::turn::turn();
    let dir = std::env::var("RQ_SETTINGS_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out").into());
    std::fs::create_dir_all(&dir).unwrap();
    let scenes = std::env::var("RQ_SETTINGS_SCENES").unwrap_or_else(|_| "h264,prores,webm,png,several".into());
    let widths = std::env::var("RQ_SETTINGS_WIDTHS").unwrap_or_else(|_| "560,900,1600".into());
    for scene in scenes.split(',') {
        for w in widths.split(',') {
            let w: f32 = w.parse().unwrap();
            let mut s = Session::default();
            s.execute("file.openDemoProject", json!({})).unwrap();
            let add = |s: &mut Session, p: serde_json::Value| s.execute("renderQueue.add", p).unwrap();
            let mut open = None;
            match scene {
                "h264" => {
                    add(&mut s, json!({"format": "h264", "output": "D:/renders/final/[compName].[fileExtension]"}));
                    add(&mut s, json!({"format": "prores", "output": "D:/renders/[compName]_alpha.mov"}));
                }
                "prores" => {
                    add(&mut s, json!({"format": "prores", "channels": "rgba", "output": "D:/renders/[compName]_alpha.mov"}));
                }
                "webm" => {
                    add(&mut s, json!({"format": "webm", "webmBitrate": true, "bitrate": 8000, "output": "D:/renders/[compName].webm"}));
                }
                "png" => {
                    add(&mut s, json!({"format": "png", "timeSpan": "custom", "start": 0.5, "end": 2.5, "output": "D:/renders/frames/[compName]_[#####].png"}));
                }
                _ => {
                    add(
                        &mut s,
                        json!({"format": "h264", "output": "D:/renders/[compName].[fileExtension]", "resize": {"preset": "HDTV 720"}, "loudness": "streaming"}),
                    );
                    add(&mut s, json!({"format": "hevc", "rateControl": "quality", "output": "D:/renders/[compName]_hevc.mp4"}));
                    add(&mut s, json!({"format": "wav", "output": "D:/renders/[compName].wav"}));
                    open = Some(s.project.render_queue.iter().map(|i| i.id).collect::<Vec<u64>>());
                }
            }
            let mut app = Some(EffectcraftApp::new(s));
            let height = if scene == "several" || w < 700.0 { 1500.0 } else { 900.0 };
            let mut h = Harness::builder().with_size(egui::vec2(w, height)).build_eframe(|_| app.take().expect("app"));
            if let Some(ids) = open {
                h.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("rq-ui"), (ids, None::<u64>)));
            }
            h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::RenderQueue);
            h.state_mut().ui.maximized = Some(effectcraft_ui_egui::dock::PanelKind::RenderQueue);
            h.run_steps(4);
            h.render().expect("render").save(format!("{dir}/rq_{w}_{scene}.png")).unwrap();
        }
    }
}
