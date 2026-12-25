//! A Render Queue export of a layer with AI Upscale whose model
//! can't run (here: no AI runtime installed) stops with the effect's reason instead of writing
//! un-upscaled frames. Its own test binary: the AI failure count is process-wide.

use std::sync::Arc;

use effectcraft_project::render_queue::OutputFormat;
use serde_json::json;

use effectcraft_engine::render_queue::CANCELLED;
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};
use effectcraft_time::Tick;

/// Renders each frame of the item's comp through the real renderer (no frame job: an export).
struct Rendering;

impl Exporter for Rendering {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        for k in 0..3u64 {
            let img = effectcraft_render::render_frame(job.project, job.item.comp, Tick::from_seconds_f64(k as f64 / 30.0), 1.0);
            if img.is_empty() {
                return Err("empty frame".into());
            }
            if !progress(k + 1, 3) {
                return Err(CANCELLED.into());
            }
        }
        Ok(ExportResult { path: job.path.to_string(), frames: 3, ..Default::default() })
    }
}

#[test]
fn an_export_with_an_ai_upscale_that_cannot_run_stops_with_its_reason() {
    effectcraft_effects::ai_filters::set_restorer(None);
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 1})).unwrap();
    let layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#336699"})).unwrap()["layer"].as_u64().unwrap();
    let r = s.execute("effect.apply", json!({"layers": [layer], "effect": effectcraft_effects::ai_upscale::ID})).unwrap();
    assert_eq!(r["effect"], json!(effectcraft_effects::ai_upscale::ID));
    // Compact explicitly (Auto would resolve to it too without a resolver).
    s.execute("prop.set", json!({"layer": layer, "path": "effects/#1/model", "value": 1})).unwrap();
    // And 2× explicitly (Scale > Auto passes this unscaled layer through).
    s.execute("prop.set", json!({"layer": layer, "path": "effects/#1/scale", "value": 0})).unwrap();
    s.exporter = Some(Arc::new(Rendering));
    s.execute("renderQueue.add", json!({"output": "/tmp/ai-upscale-fail/out.mp4"})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    let label = s.project.render_queue[0].status.label().to_string();
    let list = s.execute("renderQueue.list", json!({})).map(|v| v.to_string()).unwrap_or_default();
    assert!(label.starts_with("Failed"), "{label} {list}");
    assert!(list.contains("AI Upscale") || label.contains("AI Upscale"), "the effect's reason is reported: {label} {list}");
    assert!(list.contains("The render stopped") || label.contains("The render stopped"), "{label} {list}");
}
