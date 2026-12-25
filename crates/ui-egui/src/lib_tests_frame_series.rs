//! A repaint's frame requests share one frame series.

use std::cell::Cell;

use serde_json::json;

use crate::EffectcraftApp;

thread_local! {
    /// [`EffectcraftApp::frame_series`] calls on this thread.
    pub(crate) static SERIES: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn a_playing_repaint_computes_the_frame_series_once() {
    let mut s = effectcraft_engine::Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 16, "height": 16, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#ff0000"})).unwrap();
    let mut app = EffectcraftApp::new(s);
    let ctx = egui::Context::default();
    app.playback.playing = true;
    let cid = app.session.active_comp_id().unwrap();
    SERIES.with(|n| n.set(0));
    app.advance_playback(&ctx, 1.0, 0.0, false, cid);
    let computed = SERIES.with(Cell::get);
    // (A frame being finished may count twice here, none is missed.)
    let asked = app.frames.inflight() + app.frames.cached_frames(&app.frame_series(cid, 1.0)).len();
    assert!(asked >= 2, "{asked} frames asked for");
    assert_eq!(computed, 1, "one series for {asked} requests");
}
