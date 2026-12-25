//! View ▸ Show Playback Stats during a real preview (egui_kittest, no rendering):
//! the app plays a tone through a fake output the test drains itself, like a device callback; the
//! device starves once, and the overlay and the finished playback's counts say so.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable as _;
use serde_json::json;

/// An output that hands over the feed it is given; the test plays the device.
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Option<Arc<AudioFeed>>>>);

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        *self.0.lock().unwrap() = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {}
}

#[test]
fn the_overlay_counts_an_underrun_and_keeps_the_last_playback() {
    // The playing preview writes the process-wide meter (`audio.meter`)
    // every frame, which `loudness` reads.
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Tone", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    let fake = Fake::default();
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).build_eframe(|_| {
        let mut app = EffectcraftApp::new(s);
        let f = fake.clone();
        app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(f.clone()) as Box<dyn AudioDevice>)));
        app
    });
    h.run_steps(3);
    // The menu command turns the overlay on; stopped, it asks for a preview.
    h.state_mut().session.execute("view.playbackStats", json!({})).unwrap();
    h.run_steps(2);
    assert!(h.state().ui.viewer.playback_stats);
    assert!(h.query_by_label_contains("Play a preview to measure it").is_some(), "the overlay is drawn");

    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    // Play the device a frame's worth per step until 0.5 s were heard; then the device takes
    // 5 s at once, more than is queued: one starved pull.
    let started = Instant::now();
    let mut starved = false;
    loop {
        assert!(started.elapsed() < Duration::from_secs(90), "the preview's sound never delivered");
        let feed = fake.0.lock().unwrap().clone();
        if let Some(feed) = feed {
            if feed.consumed() >= 24_000 && !starved {
                let mut buf = vec![0.0f32; 48_000 * 5 * 2];
                feed.pull(&mut buf);
                starved = true;
            } else if starved && feed.consumed() >= 24_000 + 24_000 {
                break;
            } else {
                let n = feed.queued_frames().min(1_600);
                let mut buf = vec![0.0f32; n * 2];
                feed.pull(&mut buf);
            }
        }
        h.step();
        std::thread::sleep(Duration::from_millis(8));
    }
    h.run_steps(2);
    assert!(h.query_by_label_contains("Audio underruns: 1").is_some(), "the overlay shows the underrun");
    assert!(h.query_by_label_contains("Dropped frames:").is_some());
    let run = h.state().playback_stats.run.clone().expect("the playback is counted");
    assert_eq!(run.underruns, 1);
    assert!(run.clocked, "the audio clock drove the frames");
    assert_eq!(run.comp, "Tone");

    // Stop: the overlay keeps the finished playback's counts.
    h.state_mut().stop();
    h.run_steps(2);
    assert!(h.state().playback_stats.run.is_none());
    assert_eq!(h.state().playback_stats.last.as_ref().map(|r| r.underruns), Some(1));
    assert!(h.state().playback_stats.last.as_ref().and_then(|r| r.warning()).is_some(), "a bad playback has its log line");
    assert!(h.query_by_label_contains("Playback Stats (last playback)").is_some());
}

/// A silent preview plays; with another panel maximized the
/// viewer isn't drawn and its UI frames are left out of the counts, not counted as drops.
#[test]
fn a_maximized_panel_leaves_the_hidden_viewers_frames_out() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Silent", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    let started = Instant::now();
    while h.state().playback_stats.run.as_ref().is_none_or(|r| r.tally.steps < 5) {
        assert!(started.elapsed() < Duration::from_secs(60), "the preview never ran");
        h.step();
        std::thread::sleep(Duration::from_millis(8));
    }
    let skipped = |h: &Harness<'_, EffectcraftApp>| h.state().playback_stats.run.as_ref().map_or(0, |r| r.tally.skipped);
    assert_eq!(skipped(&h), 0, "the viewer is drawn");
    h.state_mut().ui.maximized = Some(effectcraft_ui_egui::dock::PanelKind::Project);
    h.run_steps(6);
    assert!(skipped(&h) >= 3, "the hidden viewer's frames are left out: {}", skipped(&h));
}

mod follow_ups {
    use effectcraft_engine::Session;
    use effectcraft_engine::render::audio::ChunkStats;
    use effectcraft_ui_egui::EffectcraftApp;
    use effectcraft_ui_egui::playback_stats::{Obs, PlaybackStats, RunKey, lines, run_key};
    use serde_json::json;

    fn key(play: u64) -> Option<RunKey> {
        Some(RunKey { start: 1, comp: 1, play })
    }

    /// A UI step at 30 fps / 60 Hz that shows exactly what the clock asks for.
    fn step(run: Option<RunKey>, k: u32, feed: (u64, u64)) -> Obs<'static> {
        let f = i64::from(k / 2);
        Obs {
            run,
            comp: "C",
            now: f64::from(k) / 60.0,
            want: Some((f, f)),
            shown: Some((f, 500)),
            ui_ms: Some(2.0),
            av_ms: Some(0.0),
            underruns: Some(feed),
            ..Obs::default()
        }
    }

    fn app_with_comp() -> EffectcraftApp {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 16, "height": 16, "frameRate": 30, "duration": 4})).expect("comp");
        EffectcraftApp::new(s)
    }

    /// Item 7: Play while already playing (the control API's `play`): a new playback, the held
    /// sound's new feed is no restart and the old feed's count before it isn't added again.
    #[test]
    fn two_plays_in_a_row_log_nothing_for_a_clean_playback() {
        let mut s = PlaybackStats::default();
        let mut reports = vec![];
        for k in 0..30 {
            reports.extend(s.observe(&step(key(1), k, (7, 0))));
        }
        // The second Play: same start time, a new feed (the held sound started).
        for k in 0..30 {
            reports.extend(s.observe(&step(key(2), k, (8, 0))));
        }
        assert_eq!(s.run.as_ref().map(|r| (r.underruns, r.restarts)), Some((0, 0)));
        reports.extend(s.finish());
        assert!(reports.is_empty(), "{reports:?}");
        assert_eq!(s.last.as_ref().map(|r| r.key.play), Some(2));
    }

    /// The second Play's held sound starts a few UI frames late, the first feed
    /// still read meanwhile; the feed change is the held start, no "sound restart" (the baseline
    /// lasted one read). A stall after it still is one.
    #[test]
    fn the_held_sound_after_a_second_play_is_no_restart() {
        let mut s = PlaybackStats::default();
        let mut reports = vec![];
        for k in 0..30 {
            reports.extend(s.observe(&step(key(1), k, (7, 0))));
        }
        for k in 0..30 {
            reports.extend(s.observe(&step(key(2), k, if k < 5 { (7, 0) } else { (8, 0) })));
        }
        assert_eq!(s.run.as_ref().map(|r| (r.underruns, r.restarts)), Some((0, 0)));
        // A stall: the sound stops and starts again on a new feed.
        for k in 30..40 {
            reports.extend(s.observe(&step(key(2), k, (9, 0))));
        }
        assert_eq!(s.run.as_ref().map(|r| r.restarts), Some(1), "a real restart counts");
        assert!(reports.is_empty(), "{reports:?}");
    }

    /// A hold still going on when the viewer is hidden counts toward the longest
    /// hold (it was forgotten).
    #[test]
    fn a_hold_cut_short_by_hiding_the_viewer_counts() {
        let mut s = PlaybackStats::default();
        for k in 0..20u32 {
            let f = i64::from(k);
            let shown = if (5..8).contains(&k) { f - 1 } else { f };
            s.observe(&Obs {
                run: key(1),
                comp: "C",
                now: f64::from(k) / 10.0,
                want: Some((f, f)),
                shown: Some((shown, 500)),
                hidden: (8..12).contains(&k),
                ..Obs::default()
            });
        }
        let r = s.run.as_ref().expect("running");
        assert!((r.longest_hold_ms() - 300.0).abs() < 1e-6, "{}", r.longest_hold_ms());
    }

    /// The loop wraps while the viewer is hidden; the next pass's dropped frames
    /// count (the first pass's frames were taken for shown, so none of them did).
    #[test]
    fn a_wrap_while_hidden_still_counts_the_next_pass() {
        let mut s = PlaybackStats::default();
        // A 40-frame loop at 30 fps on a 60 Hz display.
        for k in 0..140u32 {
            let f = i64::from(k / 2) % 40;
            // Back in view at frame 10: frames 15-17 never show (the picture holds on 14).
            let shown = if (15..18).contains(&f) && k >= 100 { 14 } else { f };
            s.observe(&Obs { hidden: (60..100).contains(&k), want: Some((f, f)), shown: Some((shown, 500)), ..step(key(1), k, (7, 0)) });
        }
        let t = &s.run.as_ref().expect("running").tally;
        assert_eq!((t.dropped, t.skipped), (3, 40), "{t:?}");
    }

    #[test]
    fn a_second_play_does_not_add_the_first_feeds_underruns_again() {
        let mut s = PlaybackStats::default();
        let mut reports = vec![];
        for k in 0..30 {
            reports.extend(s.observe(&step(key(1), k, (7, if k > 10 { 3 } else { 0 }))));
        }
        // Play again: the first sound is still the one playing when the new run reads it.
        for k in 0..30 {
            reports.extend(s.observe(&step(key(2), k, (7, 3))));
        }
        assert_eq!(reports.len(), 1, "the first playback's own line: {reports:?}");
        assert!(reports[0].contains("3 audio underruns"), "{}", reports[0]);
        assert_eq!(s.run.as_ref().map(|r| (r.underruns, r.restarts)), Some((0, 0)), "the old count is a baseline");
        reports.extend(s.finish());
        assert_eq!(reports.len(), 1, "{reports:?}");
    }

    #[test]
    fn play_counts_up_so_a_second_play_is_another_run() {
        let _turn = crate::common::turn();
        let mut app = app_with_comp();
        app.play(0.0);
        let first = run_key(&app);
        assert!(first.is_some());
        app.play(0.0);
        let second = run_key(&app);
        assert!(second.is_some() && second != first, "{first:?} {second:?}");
        assert_eq!(first.map(|k| k.start), second.map(|k| k.start), "from the same start time");
    }

    /// Item 8: the viewer isn't drawn for a second (another panel maximized): the frames the
    /// clock passes meanwhile aren't dropped when it comes back.
    #[test]
    fn a_hidden_viewer_drops_nothing() {
        let mut s = PlaybackStats::default();
        for k in 0..40 {
            s.observe(&step(key(1), k, (7, 0)));
        }
        // 60 UI frames with the viewer hidden: the picture stays on frame 19, the clock moves on.
        for k in 40..100 {
            let f = i64::from(k / 2);
            s.observe(&Obs { hidden: true, shown: Some((19, 500)), want: Some((f, f)), ..step(key(1), k, (7, 0)) });
        }
        for k in 100..140 {
            s.observe(&step(key(1), k, (7, 0)));
        }
        let t = &s.run.as_ref().expect("running").tally;
        assert_eq!((t.dropped, t.skipped), (0, 60), "{t:?}");
        // The same frames with the viewer drawn are dropped (the test would pass for nothing).
        let mut s = PlaybackStats::default();
        for k in 0..40 {
            s.observe(&step(key(1), k, (7, 0)));
        }
        for k in 100..140 {
            s.observe(&step(key(1), k, (7, 0)));
        }
        assert!(s.run.as_ref().expect("running").tally.dropped > 0);
    }

    /// Item 4: the longest hold, in wall time, from the first step behind the clock to the first
    /// one that isn't (the harness's `longest_hold_ms`).
    #[test]
    fn the_longest_hold_is_measured_in_wall_time() {
        let mut s = PlaybackStats::default();
        for k in 0..40u32 {
            let f = i64::from(k);
            // Behind the clock for steps 5..8 (0.5 s .. 0.8 s) and again for 20..22.
            let shown = if (5..8).contains(&k) || (20..22).contains(&k) { f - 1 } else { f };
            s.observe(&Obs {
                run: key(1),
                comp: "C",
                now: f64::from(k) / 10.0,
                want: Some((f, f)),
                shown: Some((shown, 500)),
                underruns: Some((7, 1)),
                ..Obs::default()
            });
        }
        let r = s.run.as_ref().expect("running");
        assert_eq!(r.tally.holds, 2);
        assert!((r.longest_hold_ms() - 300.0).abs() < 1e-6, "{}", r.longest_hold_ms());
        let line = s.finish().expect("an underrun is logged");
        assert!(line.contains("longest 300 ms"), "{line}");
    }

    /// Item 3: stand-ins are counted per playback.
    #[test]
    fn stand_ins_shown_are_counted() {
        let mut app = app_with_comp();
        for k in 0..20 {
            let stand_in = (5..9).contains(&k);
            app.playback_stats.observe(&Obs { stand_in, ..step(key(1), k, (7, 0)) });
        }
        assert_eq!(app.playback_stats.run.as_ref().map(|r| r.stand_ins), Some(4));
        assert!(lines(&app).iter().any(|l| l == "Stand-ins shown: 4"), "{:?}", lines(&app));
    }

    /// Item 2: the audio chunk cache's hits, misses and per-block chains since the playback began.
    #[test]
    fn chunk_counters_count_from_the_start_of_the_playback() {
        let mut app = app_with_comp();
        let c = |hits, misses, per_block| Some(ChunkStats { hits, misses, per_block, entries: 3, bytes: 100, budget: 1000 });
        app.playback_stats.observe(&Obs { chunks: c(5, 2, 0), ..step(key(1), 0, (7, 0)) });
        assert!(!lines(&app).iter().any(|l| l.starts_with("Audio chunks")), "nothing yet");
        app.playback_stats.observe(&Obs { chunks: c(9, 3, 1), ..step(key(1), 1, (7, 0)) });
        let r = app.playback_stats.run.as_ref().expect("running");
        assert_eq!(r.chunks.map(|c| (c.hits, c.misses, c.per_block)), Some((4, 1, 1)));
        assert!(lines(&app).iter().any(|l| l == "Audio chunks: 4 hits, 1 built, 1 per-block chains"), "{:?}", lines(&app));
    }

    /// Item 1: the decoder sessions come from the host's hook.
    #[test]
    fn decoder_sessions_come_from_the_hosts_hook() {
        let mut app = app_with_comp();
        app.playback_stats.observe(&step(key(1), 0, (7, 0)));
        assert!(!lines(&app).iter().any(|l| l.starts_with("Decoder sessions")), "no hook");
        app.hooks.decoder_sessions = Some(Box::new(|| (3, 1)));
        assert!(lines(&app).iter().any(|l| l == "Decoder sessions: 3 (1 on the GPU)"), "{:?}", lines(&app));
    }

    /// Item 6: an audio-only preview counts its underruns and nothing about frames.
    #[test]
    fn an_audio_only_preview_counts_its_underruns() {
        let _turn = crate::common::turn();
        let mut app = app_with_comp();
        app.play(0.0);
        if let Some(p) = app.playback.plan.as_mut() {
            (p.video, p.audio) = (false, true);
        }
        let k = run_key(&app);
        assert!(k.is_some(), "an audio-only preview is a playback");
        let mut s = PlaybackStats::default();
        for n in 0..20u32 {
            let o = Obs { run: k, comp: "C", now: f64::from(n) / 60.0, audio_only: true, underruns: Some((7, u64::from(n >= 10) * 2)), ..Obs::default() };
            s.observe(&o);
            s.lookup(500, false);
        }
        let r = s.run.as_ref().expect("running");
        assert_eq!((r.underruns, r.tally.steps, r.tally.dropped, r.cache.len()), (2, 0, 0, 0));
        let line = s.finish().expect("logged");
        assert!(line.starts_with("audio-only playback of \"C\"") && line.contains("2 audio underruns"), "{line}");
        // A clean one logs nothing.
        let mut s = PlaybackStats::default();
        s.observe(&Obs { run: k, audio_only: true, underruns: Some((7, 0)), ..Obs::default() });
        assert_eq!(s.finish(), None);
    }

    /// Item 5: quitting mid-playback writes the line once.
    #[test]
    fn quitting_mid_playback_flushes_the_line_once() {
        let mut s = PlaybackStats::default();
        assert_eq!(s.finish(), None, "nothing playing");
        for k in 0..20 {
            s.observe(&step(key(1), k, (7, if k > 5 { 1 } else { 0 })));
        }
        let line = s.finish();
        assert!(line.as_deref().is_some_and(|l| l.contains("1 audio underruns")), "{line:?}");
        assert_eq!(s.finish(), None, "once");
        // A clean playback has no line to flush.
        for k in 0..20 {
            s.observe(&step(key(2), k, (8, 0)));
        }
        assert_eq!(s.finish(), None);
    }
}
