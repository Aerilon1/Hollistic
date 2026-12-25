//! The Adaptive chooser against a simulated machine.

use std::collections::HashMap;

use super::*;

/// A machine rendering `at_once` frames at a time, a frame at pixel step `n` taking
/// `full_ms / n^exp` ms (`exp` 2: in proportion to the pixels; 1: to the side).
struct Machine {
    full_ms: f64,
    exp: f64,
    at_once: f64,
}

impl Machine {
    fn ms(&self, n: u32) -> f64 {
        self.full_ms / f64::from(n).powf(self.exp)
    }
}

/// Plays `secs` at 60 UI frames per second at a 24 fps preview, starting at `t0`. Returns the
/// render scale (‰) at each second's end.
struct Run {
    a: Adaptive,
    t: f64,
    rendered: f64,
    measured: HashMap<u32, Cost>,
    floor: f64,
}

impl Run {
    fn new(viewer: f64) -> Run {
        let a = Adaptive::start(None, 1);
        a.set_viewer(viewer);
        Run { a, t: 0.0, rendered: 0.0, measured: HashMap::new(), floor: 0.125 }
    }

    fn play(&mut self, m: &Machine, secs: f64) {
        let dt = 1.0 / 60.0;
        let interval = 1000.0 / 24.0;
        let end = self.t + secs;
        while self.t < end {
            let scale = self.a.render_milli();
            let n = (1000.0 / f64::from(scale)).round() as u32;
            let period = m.ms(n) / m.at_once;
            // Saturated when rendering can't keep up with the frames played.
            let saturated = period > interval * 0.98;
            self.rendered += dt * 1000.0 / period.max(interval);
            let c = self.measured.entry(scale).or_insert(Cost { ms: m.ms(n), samples: 0, at: self.t });
            c.ms = m.ms(n);
            c.samples += 1;
            c.at = self.t;
            let s = Sample { now: self.t, floor: self.floor, interval_ms: interval, workers: 16, rendered: self.rendered as u64, cost_now: self.t, saturated };
            let measured = self.measured.clone();
            self.a.tick(&s, &|ms| measured.get(&ms).copied());
            self.t += dt;
        }
    }

    fn steps(&self) -> usize {
        self.a.changes().len().saturating_sub(1)
    }
}

#[test]
fn candidates_go_from_the_viewers_scale_down_to_the_limit() {
    assert_eq!(candidates(1, 0.125), vec![1, 2, 3, 4]);
    assert_eq!(candidates(2, 0.125), vec![2, 3, 4]);
    assert_eq!(candidates(1, 0.5), vec![1, 2], "Adaptive Resolution Limit 1/2");
    assert_eq!(candidates(1, 0.25), vec![1, 2, 3, 4]);
    assert_eq!(candidates(4, 0.125), vec![4]);
    assert_eq!(candidates(6, 0.125), vec![6], "a Custom viewer below Quarter stays");
    assert_eq!(candidates(4, 0.5), vec![4], "a viewer below the limit stays");
    assert_eq!((milli(1), milli(2), milli(3), milli(4)), (1000, 500, 333, 250));
    assert_eq!((step_of(1.0), step_of(0.5), step_of(1.0 / 3.0), step_of(0.25), step_of(0.0)), (1, 2, 3, 4, 1));
}

#[test]
fn a_preview_that_keeps_up_plays_at_the_viewers_scale() {
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 60.0, exp: 2.0, at_once: 4.0 }, 20.0);
    assert_eq!(r.a.render_milli(), 1000);
    assert_eq!(r.steps(), 0);
}

#[test]
fn a_preview_that_cant_keep_up_steps_down_to_the_finest_scale_it_sustains() {
    // Full: 400 ms / 4 at once = 100 ms a frame (24 fps needs 41.7). Half (100 ms / 4 = 25) fits.
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 400.0, exp: 2.0, at_once: 4.0 }, 30.0);
    assert_eq!(r.a.render_milli(), 500, "{:?}", r.a.changes());
    assert!(r.steps() <= 3, "settles without flapping: {:?}", r.a.changes());
    assert!(r.a.at_once().is_some_and(|a| (a - 4.0).abs() < 0.5), "frames at once measured: {:?}", r.a.at_once());
    // It stepped down within the first seconds.
    assert!(r.a.changes().get(1).is_some_and(|c| c.0 < 3.0), "{:?}", r.a.changes());
}

#[test]
fn a_heavy_preview_never_goes_below_the_limit() {
    let mut r = Run::new(1.0);
    r.floor = 0.5;
    r.play(&Machine { full_ms: 4000.0, exp: 1.0, at_once: 2.0 }, 20.0);
    assert_eq!(r.a.render_milli(), 500, "Adaptive Resolution Limit 1/2: {:?}", r.a.changes());
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 4000.0, exp: 1.0, at_once: 2.0 }, 20.0);
    assert_eq!(r.a.render_milli(), 250, "Quarter at most (limit 1/8): {:?}", r.a.changes());
    assert!(r.a.changes().iter().all(|c| c.1 >= 250));
}

#[test]
fn it_steps_back_up_when_rendering_gets_faster() {
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 400.0, exp: 2.0, at_once: 4.0 }, 10.0);
    assert_eq!(r.a.render_milli(), 500);
    // The heavy part is over: Full takes 60 ms / 4.
    r.play(&Machine { full_ms: 60.0, exp: 2.0, at_once: 4.0 }, 20.0);
    assert_eq!(r.a.render_milli(), 1000, "{:?}", r.a.changes());
}

#[test]
fn a_borderline_scale_doesnt_flap() {
    // Costs grow with the side only (exp 1): the area prediction is pessimistic, so it doesn't
    // step up into a scale that would be too slow, and if it ever does the waits double.
    for full_ms in [150.0, 170.0, 190.0, 210.0, 250.0] {
        let mut r = Run::new(1.0);
        r.play(&Machine { full_ms, exp: 1.0, at_once: 4.0 }, 120.0);
        assert!(r.steps() <= 4, "full {full_ms} ms: {:?}", r.a.changes());
    }
    // Costs grow faster than the pixels (exp 2.6): a step up predicted to fit doesn't; the wait
    // before the next try doubles each time.
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 150.0, exp: 2.6, at_once: 1.0 }, 120.0);
    let ups = r.a.changes().windows(2).filter(|w| w[1].1 > w[0].1).count();
    assert!(ups <= 5, "{:?}", r.a.changes());
}

#[test]
fn the_next_preview_of_the_same_comp_starts_where_the_last_ended() {
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 400.0, exp: 2.0, at_once: 4.0 }, 10.0);
    let next = Adaptive::start(Some(&r.a), 1);
    next.set_viewer(1.0);
    assert_eq!(next.render_milli(), 500);
    assert_eq!(next.at_once(), r.a.at_once());
    let other = Adaptive::start(Some(&r.a), 2);
    other.set_viewer(1.0);
    assert_eq!(other.render_milli(), 1000, "another comp starts at the viewer's scale");
    assert_eq!(other.at_once(), None);
}

#[test]
fn the_playing_scale_follows_the_viewers_and_the_limit() {
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 4000.0, exp: 1.0, at_once: 2.0 }, 10.0);
    assert_eq!(r.a.render_milli(), 250);
    assert_eq!(r.a.render_scale(1.0), 0.25);
    // The viewer zoomed out to Quarter's own scale or below: the viewer's.
    assert_eq!(r.a.render_scale(0.2), 0.2);
    // The limit raised to 1/2: Half.
    r.floor = 0.5;
    r.play(&Machine { full_ms: 4000.0, exp: 1.0, at_once: 2.0 }, 1.0);
    assert_eq!(r.a.render_milli(), 500);
}

#[test]
fn without_measurements_it_plays_at_the_viewers_scale() {
    let mut a = Adaptive::start(None, 1);
    a.set_viewer(0.5);
    let s = Sample { now: 0.0, floor: 0.125, interval_ms: 41.7, workers: 8, rendered: 0, cost_now: 0.0, saturated: true };
    for k in 0..300 {
        assert!(!a.tick(&Sample { now: f64::from(k) / 60.0, ..s }, &|_| None));
    }
    assert_eq!(a.render_milli(), 500);
}

// ---------------------------------------------------------------- in the app

use std::sync::Arc;

use serde_json::json;

use crate::frames::FrameImage;

fn app() -> (EffectcraftApp, ItemId) {
    let mut s = effectcraft_engine::Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 32, "frameRate": 24, "duration": 4})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#336699"})).unwrap();
    s.execute("view.res.full", json!({})).unwrap();
    let app = EffectcraftApp::new(s);
    let cid = app.session.active_comp_id().unwrap();
    (app, cid)
}

fn img() -> FrameImage {
    FrameImage::Cpu(Arc::new(egui::ColorImage::new([2, 2], vec![egui::Color32::BLACK; 4])))
}

/// Playing at Adaptive, capped at pixel step `cap`, the viewer at Full.
fn playing(app: &mut EffectcraftApp, cap: u32) {
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Spacebar);
    let a = app.playback.adaptive.as_mut().expect("the default shortcut plays at Adaptive");
    a.cap = cap;
    a.set_viewer(1.0);
}

#[test]
fn the_default_preview_plays_at_adaptive_and_a_chosen_resolution_doesnt() {
    let (mut app, cid) = app();
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Spacebar);
    assert!(app.playback.adaptive.as_ref().is_some_and(|a| a.comp == cid.0));
    assert_eq!(app.viewer_scale(1.0, 1.0), 1.0, "the viewer's scale until it can't keep up");
    if let Some(a) = app.playback.adaptive.as_mut() {
        a.cap = 2;
    }
    assert_eq!(app.viewer_scale(1.0, 1.0), 0.5);
    assert_eq!(app.adaptive_viewer_scale(), Some(1.0));
    app.stop();
    assert_eq!(app.viewer_scale(1.0, 1.0), 1.0, "paused: the viewer's own");
    assert_eq!(app.adaptive_viewer_scale(), None);
    // The next preview of the comp starts at Half.
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Spacebar);
    assert_eq!(app.viewer_scale(1.0, 1.0), 0.5);
    app.stop();
    // Numpad 0 at Full: no Adaptive.
    app.session.execute("playback.settings.set", json!({"shortcut": "numpad0", "resolution": "full"})).unwrap();
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Numpad0);
    assert!(app.playback.adaptive.is_none());
    assert_eq!(app.viewer_scale(0.2, 1.0), 1.0);
}

#[test]
fn a_cached_finer_frame_wins_over_a_coarser_render_and_a_cached_coarser_frame() {
    let (mut app, cid) = app();
    playing(&mut app, 4);
    let full = app.frame_key(cid, 3, 1.0);
    let half = app.frame_key(cid, 3, 0.5);
    let quarter = app.frame_key(cid, 3, 0.25);
    app.frames.insert_for_test(full, img());
    app.frames.insert_for_test(quarter, img());
    assert_eq!(app.adaptive_shown_scale(cid, 3, 0.25), 1.0, "Full cached: shown over the cached Quarter");
    assert_eq!(app.adaptive_shown_scale(cid, 4, 0.25), 0.25, "nothing finer cached: the playing scale");
    assert!(app.adaptive_covered(&quarter), "the look-ahead doesn't render it");
    assert!(app.adaptive_covered(&half), "nor at Half");
    assert!(!app.adaptive_covered(&app.frame_key(cid, 4, 0.25)));
    // Third: the exact 1/3 scale, not 0.333.
    app.frames.insert_for_test(app.frame_key(cid, 5, 1.0 / 3.0), img());
    assert_eq!(app.adaptive_shown_scale(cid, 5, 0.25), 1.0 / 3.0);
    // Finer than the viewer's own scale doesn't count (it plays at most at the viewer's).
    if let Some(a) = app.playback.adaptive.as_ref() {
        a.set_viewer(0.5);
    }
    assert_eq!(app.adaptive_shown_scale(cid, 3, 0.25), 0.25);
    // Not playing: exactly the cache.
    app.stop();
    assert!(!app.adaptive_covered(&half));
    assert_eq!(app.adaptive_shown_scale(cid, 3, 0.25), 0.25);
}

#[test]
fn the_readout_names_the_scale_it_plays_at_below_the_viewers() {
    let (mut app, cid) = app();
    playing(&mut app, 2);
    app.viewer_shown = Some((Some(egui::TextureId::default()), app.frame_key(cid, 0, 0.5)));
    assert_eq!(app.adaptive_readout().as_deref(), Some("Half \u{2192} Full"));
    app.viewer_shown = Some((Some(egui::TextureId::default()), app.frame_key(cid, 0, 1.0)));
    assert_eq!(app.adaptive_readout(), None, "a cached Full frame shows as Full");
    app.stop();
    app.viewer_shown = Some((Some(egui::TextureId::default()), app.frame_key(cid, 0, 0.5)));
    assert_eq!(app.adaptive_readout(), None);
}

#[test]
fn slow_frames_step_the_playing_preview_down_and_never_below_the_limit() {
    let (mut app, cid) = app();
    app.session.prefs.previews.adaptive_resolution_limit = "1/2".into();
    playing(&mut app, 1);
    if let Some(a) = app.playback.adaptive.as_mut() {
        a.at_once = Some(1.0);
    }
    let plan = app.playback.plan;
    // Full frames take 500 ms each (24 fps needs 41.7 ms).
    for f in 0..3 {
        app.frames.note_render_for_test(&app.frame_key(cid, f, 1.0), 500.0);
    }
    let mut scale = 1.0;
    for k in 0..120 {
        scale = app.adaptive_tick(cid, plan, f64::from(k) / 60.0, scale, 0, 8);
    }
    assert_eq!(scale, 0.5, "Half: the limit");
    assert_eq!(app.playback.adaptive.as_ref().map(Adaptive::render_milli), Some(500));
    // While Cache Before Playback renders, nothing changes.
    app.playback.caching = true;
    assert_eq!(app.adaptive_tick(cid, plan, 10.0, 0.75, 0, 8), 0.75);
}

#[test]
fn a_viewer_that_goes_finer_plays_at_its_new_scale() {
    // 1920 measurement: a preview started at Auto (Third by the zoom) stayed capped at Third after
    // View ▸ Resolution ▸ Full, and stepped up through Half to Full, rendering every frame three times.
    let mut r = Run::new(1.0 / 3.0);
    r.play(&Machine { full_ms: 20.0, exp: 2.0, at_once: 4.0 }, 1.0);
    assert_eq!(r.a.render_milli(), 333);
    r.a.set_viewer(1.0);
    assert_eq!(r.a.render_milli(), 1000, "at once");
    r.play(&Machine { full_ms: 20.0, exp: 2.0, at_once: 4.0 }, 3.0);
    assert_eq!(r.a.render_milli(), 1000);
    assert_eq!(r.steps(), 0, "{:?}", r.a.changes());
    // Stepped down below a viewer, then the viewer goes back coarser than the cap: the viewer's.
    let mut r = Run::new(1.0);
    r.play(&Machine { full_ms: 400.0, exp: 2.0, at_once: 4.0 }, 5.0);
    assert_eq!(r.a.render_milli(), 500);
    r.a.set_viewer(0.25);
    assert_eq!(r.a.render_milli(), 250);
}

#[test]
fn cache_before_playback_renders_at_the_viewers_scale_after_a_capped_preview() {
    // 1920 review: the next preview of a comp starts where the last ended (capped at Half here);
    // one that caches first rendered the whole range at that cap and played it soft.
    let (mut app, _cid) = app();
    playing(&mut app, 2);
    app.stop();
    app.session.execute("playback.settings.set", json!({"shortcut": "spacebar", "cacheBeforePlayback": true})).unwrap();
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Spacebar);
    assert!(app.playback.caching, "caches first");
    assert_eq!(app.viewer_scale(1.0, 1.0), 1.0, "the range caches at the viewer's scale");
    app.stop();
    // Without Cache Before Playback it still starts where the last ended.
    playing(&mut app, 2);
    app.stop();
    app.session.execute("playback.settings.set", json!({"shortcut": "spacebar", "cacheBeforePlayback": false})).unwrap();
    app.play_with(0.0, effectcraft_engine::preview::PreviewShortcut::Spacebar);
    assert_eq!(app.viewer_scale(1.0, 1.0), 0.5);
}

/// GPU frames published at their submission and finished by the GPU 500 ms later: before they
/// finish nothing counts; once they do, the GPU-bound comp steps down (timed at
/// the submission, it never did).
#[test]
fn a_gpu_bound_comp_steps_down() {
    use std::time::Duration;
    let (mut app, cid) = app();
    app.session.prefs.previews.adaptive_resolution_limit = "1/2".into();
    playing(&mut app, 1);
    if let Some(a) = app.playback.adaptive.as_mut() {
        a.at_once = Some(1.0);
    }
    let plan = app.playback.plan;
    let t0 = web_time::Instant::now() - Duration::from_millis(600);
    let done: Vec<_> = (0..3).map(|_| effectcraft_gpu::FrameDone::default()).collect();
    for (f, d) in done.iter().enumerate() {
        app.frames.note_gpu_render_for_test(&app.frame_key(cid, f as i64, 1.0), t0, d.clone());
    }
    let mut scale = 1.0;
    for k in 0..60 {
        scale = app.adaptive_tick(cid, plan, f64::from(k) / 60.0, scale, 0, 8);
    }
    assert_eq!(scale, 1.0, "submitted, not finished: nothing measured");
    for d in &done {
        d.set(t0 + Duration::from_millis(500));
    }
    for k in 60..180 {
        scale = app.adaptive_tick(cid, plan, f64::from(k) / 60.0, scale, 0, 8);
    }
    assert_eq!(scale, 0.5, "the GPU's 500 ms a frame: Half (the limit)");
    // The viewer took its scale before the step; the frame shown follows the step.
    assert_eq!(app.adaptive_shown_scale(cid, 9, 1.0), 0.5);
}

/// Another comp made active mid-preview starts over at the viewer's scale
/// with its own costs, not the first comp's cap.
#[test]
fn a_comp_switch_mid_preview_resets_the_cap() {
    let (mut app, cid) = app();
    playing(&mut app, 4);
    let plan = app.playback.plan;
    assert_eq!(app.adaptive_tick(cid, plan, 0.0, 0.25, 0, 8), 0.25, "the same comp keeps its cap");
    let other =
        app.session.execute("comp.new", json!({"name": "D", "width": 64, "height": 32, "frameRate": 24, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    let other = ItemId(other);
    assert_eq!(app.adaptive_tick(other, plan, 0.1, 0.25, 0, 8), 1.0, "the new comp plays at the viewer's scale");
    let a = app.playback.adaptive.as_ref().expect("still Adaptive");
    assert_eq!((a.comp, a.cap, a.viewer_scale()), (other.0, 1, 1.0));
}

/// Only the viewer that drives playback sets Adaptive's viewer scale; another
/// caller at another zoom doesn't move it.
#[test]
fn only_the_viewer_driving_playback_sets_the_viewer_scale() {
    let (mut app, _cid) = app();
    app.session.execute("view.res.auto", json!({})).unwrap();
    playing(&mut app, 1);
    let (full, small) = (app.viewer_res().scale(1.0, 1.0), app.viewer_res().scale(0.25, 1.0));
    assert!(small < full, "Auto follows the zoom: {small} {full}");
    app.playing_viewer_scale(1.0, 1.0);
    assert_eq!(app.adaptive_viewer_scale(), Some(full));
    app.viewer_scale(0.25, 1.0);
    assert_eq!(app.adaptive_viewer_scale(), Some(full), "another caller's zoom doesn't count");
    app.playing_viewer_scale(0.25, 1.0);
    assert_eq!(app.adaptive_viewer_scale(), Some(small));
}

/// While Adaptive plays, the cache bars count the viewer's scale, whichever
/// scale the frame on screen is at (a cached Full frame, then a Quarter one).
#[test]
fn the_cache_bars_count_the_viewers_scale_while_adaptive_plays() {
    let (mut app, cid) = app();
    playing(&mut app, 4);
    for s in [0.25, 1.0, 0.25] {
        app.viewer_shown = Some((Some(egui::TextureId::default()), app.frame_key(cid, 0, s)));
        assert_eq!(app.shown_series(cid).scale, 1000, "shown at {s}");
    }
    app.stop();
    assert_eq!(app.shown_series(cid).scale, 250, "stopped: the frame shown");
}

/// A preview of `start..=end` at `fps`, `step` frames at a time.
fn held_plan(start: i64, end: i64, step: i64, fps: f64) -> PreviewPlan {
    PreviewPlan {
        start,
        end,
        first: start,
        step,
        fps,
        looping: false,
        cache_first: false,
        video: true,
        audio: true,
        origin: effectcraft_engine::time::Tick::ZERO,
    }
}

/// A held sound waits as long as its lead takes to play, never more than the rest of the
/// preview. 3398: and never more than 1.5 s.
#[test]
fn a_held_sound_waits_as_long_as_its_lead_takes_to_play() {
    let p = held_plan(0, 239, 1, 24.0);
    assert_eq!(held_sound_wait(&p, 0, 24), 1.0, "24 frames at 24 fps");
    assert_eq!(held_sound_wait(&p, 0, 48), 1.5, "48 frames at 24 fps is capped");
    assert_eq!(held_sound_wait(&p, 0, 100_000), 1.5, "a 10 s preview with a huge cache waits the cap, not 10 s");
    assert_eq!(held_sound_wait(&p, 216, 100_000), 1.0, "the rest of it, from the frame on screen");
    assert_eq!(held_sound_wait(&p, 0, 0), 1.0 / 24.0, "at least a frame");
    let skip = held_plan(0, 239, 2, 24.0);
    assert_eq!(held_sound_wait(&skip, 0, 10), 10.0 * 2.0 / 24.0, "Skip: each step spans two frames");
    assert_eq!(held_sound_wait(&skip, 0, 100_000), 1.5, "120 steps of two frames, capped");
    assert_eq!(held_sound_wait(&held_plan(0, 29, 1, 30.0), 99, 1000), 1.0 / 30.0, "a frame past the end clamps");
    assert_eq!(held_sound_wait(&held_plan(0, 29, 1, 0.5), 0, 1000), 2.0, "never below one frame, even past the cap");
}

/// The hold gives up once, after its wait, and the next hold times afresh.
#[test]
fn a_held_sound_gives_up_after_its_wait_and_times_each_hold_afresh() {
    let mut h = HeldSound::default();
    assert!(!h.gives_up(10.0, 2.0, true) && !h.gives_up(11.9, 2.0, true), "not before the wait is up");
    assert!(!h.dropping());
    assert!(h.gives_up(12.0, 2.0, true), "at it");
    assert!(h.dropping() && h.finish(), "the preview plays its sound over dropped frames");
    // A hold that ends by starting its sound doesn't count towards the next one.
    let mut h = HeldSound::default();
    assert!(!h.gives_up(0.0, 2.0, true));
    assert!(!h.finish(), "it started in time");
    assert!(!h.gives_up(5.0, 2.0, true) && !h.gives_up(6.9, 2.0, true), "timed from its own start");
    assert!(!h.dropping());
}

/// The wait counts from the first frame on screen, not from the first tick: a 2 s
/// first frame then real-time frames doesn't give up; a comp that never renders still does.
#[test]
fn a_held_sound_is_timed_from_the_first_frame_shown() {
    let mut h = HeldSound::default();
    // 1.5 s wait; the first frame takes 2 s: no give-up while nothing is on screen.
    for k in 0..=20 {
        assert!(!h.gives_up(10.0 + f64::from(k) * 0.1, 1.5, false), "no frame yet at +{:.1} s", f64::from(k) * 0.1);
    }
    assert!(!h.dropping());
    // The frame lands at +2.0 s: the wait starts there.
    assert!(!h.gives_up(12.0, 1.5, true) && !h.gives_up(13.4, 1.5, true), "1.4 s after the first frame");
    assert!(h.gives_up(13.5, 1.5, true), "1.5 s after the first frame, not after the first tick");
    // A comp that never renders: gives up after the wait plus the grace.
    let mut h = HeldSound::default();
    assert!(!h.gives_up(0.0, 1.5, false));
    assert!(!h.gives_up(1.5 + HELD_NO_FRAME_GRACE_S - 0.01, 1.5, false), "still waiting for the first frame");
    assert!(h.gives_up(1.5 + HELD_NO_FRAME_GRACE_S, 1.5, false), "no endless silence");
    assert!(h.dropping());
}

/// Drop mode ends once the preview has kept real time for 1 s; falling behind in
/// between starts the timing over; a preview that never dropped is unaffected.
#[test]
fn drop_mode_ends_once_the_preview_keeps_up_for_a_second() {
    let mut h = HeldSound::default();
    h.keeping_up(0.0, true);
    assert!(!h.dropping(), "not dropping: nothing to end");
    assert!(h.gives_up(0.0, 0.0, true) && h.finish() && h.dropping(), "a slow first second");
    h.keeping_up(1.0, true);
    h.keeping_up(1.9, true);
    assert!(h.dropping(), "0.9 s of real time isn't enough");
    h.keeping_up(2.0, false);
    h.keeping_up(2.5, true);
    h.keeping_up(3.4, true);
    assert!(h.dropping(), "a slow moment restarted the timing");
    h.keeping_up(3.5, true);
    assert!(!h.dropping() && !h.finish(), "1 s of real time: drop mode is over");
    // A later stall gives up afresh.
    assert!(h.gives_up(10.0, 1.0, true) || h.gives_up(11.0, 1.0, true));
    assert!(h.dropping());
    // A looping comp: slow in loop 1, keeping up from its wrap on: nothing drops in loop 2.
    let mut h = HeldSound::default();
    assert!(h.gives_up(0.0, 0.0, true));
    for k in 0..40 {
        h.keeping_up(1.0 + f64::from(k) * 0.05, true);
    }
    assert!(!h.dropping(), "loop 2 keeps up for 2 s");
}

/// A Play that gave up once and left drop mode goes straight back to it on
/// the next missed frame (its sound plays on), with no second hold; a Play that never gave up
/// still holds its sound on a miss (the composition rule).
#[test]
fn a_missed_frame_after_drop_mode_drops_again_without_a_new_hold() {
    let mut h = HeldSound::default();
    assert!(!h.missed() && !h.dropping(), "never gave up: the miss holds the sound");
    assert!(h.gives_up(0.0, 0.0, true) && h.finish());
    h.keeping_up(1.0, true);
    h.keeping_up(2.0, true);
    assert!(!h.dropping(), "kept up: drop mode over");
    assert!(h.missed() && h.dropping(), "a miss goes back to drop mode at once");
    h.keeping_up(2.5, true);
    h.keeping_up(3.4, true);
    assert!(h.dropping(), "and leaves it again only after another full second");
    h.keeping_up(3.5, true);
    assert!(!h.dropping());
}
