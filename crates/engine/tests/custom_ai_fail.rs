//! An export stops when one of its AI frames fails (Frame Blending > AI): nothing stands
//! in for the frame (no Pixel Motion), and the render queue item fails with the reason. Its own
//! test binary: the failure count is process-wide, and other exports must not see these.

use std::sync::Arc;

use effectcraft_project::render_queue::OutputFormat;
use serde_json::json;

use effectcraft_engine::render_queue::{AiFailWatch, CANCELLED};
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

/// Renders three frames; the second one's AI frame fails (as the AI host reports it).
struct FailingAi;

impl Exporter for FailingAi {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        for k in 1..=3 {
            if k == 2 {
                effectcraft_render::ai::note_failure(1, "rife9.99: no ONNX export of this model is installed");
            }
            if !progress(k, 3) {
                return Err(CANCELLED.into());
            }
        }
        Ok(ExportResult { path: job.path.to_string(), frames: 3, ..Default::default() })
    }
}

#[test]
fn a_failed_ai_frame_fails_the_render_with_its_reason() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 1})).unwrap();
    s.exporter = Some(Arc::new(FailingAi));
    s.execute("renderQueue.add", json!({"output": "/tmp/ai-fail/out.mp4"})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    let label = s.project.render_queue[0].status.label().to_string();
    let r = s.execute("renderQueue.list", json!({})).map(|v| v.to_string()).unwrap_or_default();
    assert!(label.starts_with("Failed"), "{label} {r}");
    assert!(r.contains("rife9.99") || label.contains("rife9.99"), "the reason is reported: {label} {r}");

    // (One test: the failure count is shared by the tests of this binary.)
    let mut w = AiFailWatch::new();
    assert!(w.ok());
    assert_eq!(w.result(Ok::<u8, String>(1)), Ok(1));
    effectcraft_render::ai::note_failure(2, "the frame engine didn't answer in time");
    assert!(!w.ok());
    let e = w.result(Err::<u8, String>(CANCELLED.into())).unwrap_err();
    assert!(e.starts_with("AI frame blending failed:"), "{e}");
    // A watch started after the failure doesn't see it.
    assert!(AiFailWatch::new().ok());

    // Another AI step's failure stops the render under its own name.
    let mut w = AiFailWatch::new();
    effectcraft_render::ai::note_step_failure(1, "AI upscale failed: the ML worker did not answer within 30 s");
    let e = w.result(Ok::<u8, String>(1)).unwrap_err();
    // The step keeps its name; the reason is in plain words.
    assert!(e.starts_with("AI upscale failed: The AI helper took too long to answer"), "{e}");
    assert!(!e.contains("ML worker"), "{e}");
    // An AI frame's failure after it keeps the frame-blending wording.
    let mut w = AiFailWatch::new();
    effectcraft_render::ai::note_failure(1, "the frame engine didn't answer in time");
    assert!(w.result(Ok::<u8, String>(1)).unwrap_err().starts_with("AI frame blending failed:"));
}
