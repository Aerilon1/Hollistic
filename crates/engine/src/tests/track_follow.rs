//! Hollistic: Follow an Object (`track.follow`) on a synthetic clip with a textured square
//! moving on a known path: the follower's Position keys follow the square, keep the follower where
//! it was at the playhead, and the whole follow is one undo step; a stopped follow changes nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_project::{Footage, ItemId, LayerId};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::Tick;
use serde_json::json;

use super::track::{FPS, frame_time, patch_frames, setup};
use crate::Session;

/// The square's centre on frame `f` (the patch is 100 × 100 px).
fn square_pose(f: u32) -> ([f64; 2], f64, f64) {
    let t = f as f64;
    ([100.0 + 3.1 * t, 110.0 + 1.4 * t + 3.0 * (t * 0.3).sin()], 0.0, 1.0)
}

fn position(s: &Session, l: LayerId) -> effectcraft_project::Property {
    s.active_comp().unwrap().layer(l).unwrap().props.prop("transform/position").unwrap().clone()
}

fn trackers(s: &Session, l: LayerId) -> usize {
    s.active_comp().unwrap().layer(l).unwrap().trackers().count()
}

/// The box around the square on frame 0, a little inside it (comp pixels; the clip fills the comp).
fn square_box() -> serde_json::Value {
    let c = square_pose(0).0;
    json!([c[0] - 40.0, c[1] - 40.0, c[0] + 40.0, c[1] + 40.0])
}

#[test]
fn the_follower_follows_the_moving_square_in_one_undo_step() {
    let (mut s, clip, solid) = setup(patch_frames(square_pose));
    s.execute("time.set", json!({"time": 0.0})).unwrap();
    s.execute("layer.select", json!({"layers": [solid.0]})).unwrap();
    assert!(s.is_enabled("track.followObject"), "the menu entry is on for a colour clip over a clip");
    let start = position(&s, solid).value.as_vec3();
    let steps = s.history.undo.len();
    let r = s.execute("track.follow", json!({"box": square_box(), "wait": true})).unwrap();
    assert_eq!(r["source"], json!(clip.0), "the clip under it: {r}");
    assert_eq!(r["running"], json!(false), "{r}");
    assert!(s.following().is_none() && !s.is_tracking());
    // Position keys on every analysed frame, following the square from where the solid was.
    let pos = position(&s, solid);
    assert_eq!(pos.keys.len(), 25, "frames 0 to 24");
    let c0 = square_pose(0).0;
    let mut worst: f64 = 0.0;
    for f in 0..25 {
        let c = square_pose(f).0;
        let want = [start[0] + c[0] - c0[0], start[1] + c[1] - c0[1]];
        let got = pos.value_at(frame_time(f)).as_vec2();
        worst = worst.max(((got[0] - want[0]).powi(2) + (got[1] - want[1]).powi(2)).sqrt());
    }
    assert!(worst < 1.0, "the follower is {worst:.2} px off the square's path at worst");
    let at0 = pos.value_at(frame_time(0)).as_vec2();
    assert!((at0[0] - start[0]).abs() < 0.5 && (at0[1] - start[1]).abs() < 0.5, "it doesn't jump at the playhead: {at0:?}");
    // The tracker stays on the clip below (the Tracker panel can refine it); the follower stays selected.
    assert_eq!(trackers(&s, clip), 1);
    assert_eq!(s.state.selected_layers, vec![solid]);
    // One undo step takes it all back; redo brings it all again.
    assert_eq!(s.history.undo.len(), steps + 1);
    assert_eq!(s.history.undo.last().map(|(n, _)| n.as_str()), Some("Follow an Object"));
    assert!(s.undo());
    assert!(position(&s, solid).keys.is_empty());
    assert_eq!(trackers(&s, clip), 0);
    assert!(s.redo());
    assert_eq!(position(&s, solid).keys.len(), 25);
}

#[test]
fn follow_refuses_what_it_cannot_follow() {
    let (mut s, clip, solid) = setup(patch_frames(square_pose));
    // The footage clip can't follow (it is not a title, sticker, image or shape), and nothing is under the bottom clip.
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    assert!(!s.is_enabled("track.followObject"));
    assert!(s.execute("track.follow", json!({"layer": clip.0, "box": square_box()})).is_err());
    // A box too small, or not four numbers.
    for b in [json!([10, 10, 11, 11]), json!([1, 2, 3]), json!("x"), json!([0, 0, f64::NAN, 5])] {
        assert!(s.execute("track.follow", json!({"layer": solid.0, "box": b})).is_err(), "{b}");
    }
    // Following something in itself.
    assert!(s.execute("track.follow", json!({"layer": solid.0, "source": solid.0, "box": square_box()})).is_err());
    // Nothing was left behind by the refusals.
    assert_eq!(trackers(&s, clip), 0);
    assert!(position(&s, solid).keys.is_empty());
}

/// Footage that holds every frame until `open`: the analysis can be stopped before it reads one.
struct Gated<F: Fn(u32) -> Image + Send + Sync> {
    make: F,
    open: Arc<AtomicBool>,
}

impl<F: Fn(u32) -> Image + Send + Sync> FootageSource for Gated<F> {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let t0 = std::time::Instant::now();
        while !self.open.load(Ordering::Relaxed) && t0.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Some(Arc::new((self.make)((t.seconds() * FPS as f64).round().max(0.0) as u32)))
    }
}

#[test]
fn a_stopped_follow_changes_nothing() {
    let (mut s, clip, solid) = setup(patch_frames(square_pose));
    let open = Arc::new(AtomicBool::new(false));
    s.footage = Arc::new(Gated { make: patch_frames(square_pose), open: open.clone() });
    s.execute("time.set", json!({"time": 0.0})).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("track.follow", json!({"layer": solid.0, "box": square_box()})).unwrap();
    assert_eq!(r["running"], json!(true), "a background job: {r}");
    assert_eq!(s.following().map(|(_, l)| l), Some(solid));
    let j = s.execute("jobs.list", json!({})).unwrap();
    assert!(j.to_string().contains("Follow an Object"), "the Background Jobs list names it: {j}");
    // Stop, then let the frames through: the analysis ends without a frame.
    s.execute("track.stop", json!({})).unwrap();
    open.store(true, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    while s.is_tracking() {
        assert!(t0.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_track();
    }
    s.poll_track();
    assert!(s.following().is_none());
    assert_eq!(trackers(&s, clip), 0, "the tracker it made is gone");
    assert!(position(&s, solid).keys.is_empty());
    assert_eq!(s.history.undo.len(), steps, "no undo step is left behind");
}
