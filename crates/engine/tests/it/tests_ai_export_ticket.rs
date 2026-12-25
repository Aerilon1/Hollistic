//! The Render Queue's exports render under an AI ticket of their own: its Cancel
//! reaches a frame parked in an AI wait (no progress callback in between), a failed AI step
//! cancels the ticket (every parked frame ends), and a viewer frame's failure doesn't stop a
//! concurrent export.

use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_project::render_queue::OutputFormat;
use effectcraft_render::ai::{self, RANK_UNTAGGED, RANK_VIEWER, Ticket};
use serde_json::json;

use effectcraft_engine::render_queue::{AiFailWatch, CANCELLED};
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

/// An export whose frame waits for the ML worker (as the AI waits do: until its ticket is
/// cancelled, at most 20 s) without calling the progress callback.
struct Parked;

impl Exporter for Parked {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, _: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        let t = ai::ticket().ok_or("no AI ticket")?;
        if !t.is_export() {
            return Err("not an export's ticket".into());
        }
        // A frame on a pool thread, as the export renders them.
        let t0 = Instant::now();
        let parked = std::thread::scope(|s| {
            s.spawn(|| {
                ai::carry(Some(&t), || {
                    while !ai::cancelled() && t0.elapsed() < Duration::from_secs(20) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                })
            })
            .join()
        });
        parked.map_err(|_| "the frame panicked".to_string())?;
        Err(CANCELLED.into())
    }
}

#[test]
fn a_cancel_reaches_an_export_parked_in_an_ai_wait() {
    // Another test's failed AI step would turn the stop into a failure (`AiFailWatch`).
    let _l = effectcraft_engine::test_support::ai_failure_lock();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 1})).unwrap();
    s.exporter = Some(Arc::new(Parked));
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("ticket/parked.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let t0 = Instant::now();
    s.execute("renderQueue.stop", json!({})).unwrap();
    while s.is_rendering() {
        assert!(t0.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(t0.elapsed() < Duration::from_secs(2), "the Cancel ended the AI wait: {:?}", t0.elapsed());
    s.poll_render();
    assert_eq!(s.project.render_queue[0].status.label(), "User Stopped");
}

#[test]
fn a_failed_ai_step_cancels_the_exports_ticket() {
    let _l = effectcraft_engine::test_support::ai_failure_lock();
    let t = Ticket::new(RANK_UNTAGGED);
    let mut w = AiFailWatch::for_ticket(t.clone());
    assert!(w.ok());
    // A frame of the export fails: its ticket is cancelled at once (the other frames' AI waits
    // end), and the watch stops the export naming the step.
    ai::with_ticket(t.clone(), || ai::note_step_failure(1, "AI upscale failed: the ML worker did not answer"));
    assert!(t.cancelled(), "the failure cancels the export's ticket");
    assert!(!w.ok());
    assert!(w.result(Ok::<u8, String>(1)).unwrap_err().starts_with("AI upscale failed:"));
    // A failure outside a ticket (an older exporter's thread) still counts, and the watch cancels.
    let t = Ticket::new(RANK_UNTAGGED);
    let mut w = AiFailWatch::for_ticket(t.clone());
    std::thread::spawn(|| ai::note_failure(1, "the frame engine didn't answer in time")).join().unwrap();
    assert!(!w.ok());
    assert!(t.cancelled(), "the watch cancels its ticket");
}

#[test]
fn a_viewer_frames_ai_failure_does_not_stop_a_concurrent_export() {
    let _l = effectcraft_engine::test_support::ai_failure_lock();
    let export = Ticket::new(RANK_UNTAGGED);
    let mut w = AiFailWatch::for_ticket(export.clone());
    let viewer = Ticket::new(RANK_VIEWER);
    // The viewer's frame fails an AI frame on a pool thread of its render (the ticket carried).
    use rayon::prelude::*;
    ai::with_ticket(viewer.clone(), || {
        let t = ai::ticket();
        (0..4).into_par_iter().for_each(|_| ai::carry(t.as_ref(), || ai::note_failure(1, "viewer frame")));
    });
    assert_eq!(viewer.failures(), 4);
    assert!(!viewer.cancelled(), "a viewer frame's ticket isn't cancelled by its failure");
    assert!(w.ok(), "the export keeps going");
    assert!(!export.cancelled());
}
