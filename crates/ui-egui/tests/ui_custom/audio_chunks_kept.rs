//! The app's audio chunk cache outlives a playback: Play, Stop, Play the same span
//! and the second playback's first block comes from memory; an edit in between misses; a scrub
//! over the span that played reads its chunks and builds none. No window is drawn.

use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::render::audio::ChunkStats;
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed, AudioPlayback};
use serde_json::json;

/// `*.wav`: 10 s of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: false,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A tone in bursts (so the Compressor moves).
struct Voice;
impl FootageSource for Voice {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = t.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let on = (j / 4800) % 3 != 0;
                    let v = if on { 0.4 * (j as f32 * 0.03).sin() } else { 0.01 };
                    [v, v]
                })
                .collect(),
        )
    }
}

/// A device nobody pulls from: the feeder fills its queue and waits.
struct Silent;
impl AudioDevice for Silent {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
        Ok(())
    }
    fn stop(&mut self) {}
}

/// A 20 s sequence with one sound clip carrying a Compressor (a pre-roll, so it is mixed in chunks).
fn app() -> (EffectcraftApp, ItemId, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 20, "videoTracks": 1, "audioTracks": 1}))
        .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let layer = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [layer], "effect": "ec.audio.compressor"})).unwrap();
    s.footage = Arc::new(Voice);
    let cid = s.active_comp_id().unwrap();
    (EffectcraftApp::new(s), cid, layer)
}

/// Play from 0 s until the feeder has queued `frames` (the whole queue it keeps, 0.5 s: every run
/// mixes the same span), then stop; the cache's counters after.
fn play(app: &EffectcraftApp, cid: ItemId, frames: usize) -> ChunkStats {
    let mut p = AudioPlayback::start_with_chunks(
        Box::new(Silent),
        app.render_source(),
        cid,
        Tick::ZERO,
        Tick::ZERO,
        Tick::from_seconds_f64(20.0),
        false,
        0,
        app.audio_chunks.clone(),
    )
    .expect("the preview starts");
    let t = Instant::now();
    while p.feed.queued_frames() < frames {
        assert!(t.elapsed() < Duration::from_secs(60), "the feeder never delivered");
        std::thread::sleep(Duration::from_millis(2));
    }
    p.stop();
    // The feeder may still be finishing a block: wait for the counters to settle.
    let mut last = app.audio_chunks.stats();
    loop {
        std::thread::sleep(Duration::from_millis(60));
        let now = app.audio_chunks.stats();
        if now == last {
            return now;
        }
        last = now;
    }
}

#[test]
fn a_replay_of_the_same_span_starts_from_the_kept_chunks() {
    let _turn = crate::common::turn();
    let (mut app, cid, layer) = app();
    let first = play(&app, cid, 24_000);
    assert!(first.misses > 0 && first.entries > 0, "the first playback builds its chunks: {first:?}");
    // The same span again: every chunk it reads is there.
    let second = play(&app, cid, 24_000);
    assert_eq!(second.misses, first.misses, "the replay built nothing: {first:?} → {second:?}");
    assert!(second.hits > first.hits, "the replay read the kept chunks: {first:?} → {second:?}");
    // An edit to the chain between the two: its chunks miss.
    app.session.execute("effect.apply", json!({"layers": [layer], "effect": "ec.audio.parametriceq"})).unwrap();
    let third = play(&app, cid, 24_000);
    assert!(third.misses > second.misses, "an edit is heard: {second:?} → {third:?}");
}

#[test]
fn a_scrub_over_a_span_that_played_reads_its_chunks_and_builds_none() {
    let _turn = crate::common::turn();
    let (mut app, cid, _) = app();
    // Half a second mixed, so the chunks around 0.3 s are there.
    let played = play(&app, cid, 24_000);
    app.hooks.audio_device = Some(Box::new(|_| Some(Box::new(Silent) as Box<dyn AudioDevice>)));
    app.scrub_audio(cid, Tick::from_seconds_f64(0.3), 0.0);
    let scrub = app.scrub.as_ref().expect("the scrub output opened");
    let t = Instant::now();
    while scrub.feed.queued_frames() == 0 {
        assert!(t.elapsed() < Duration::from_secs(30), "the snippet never came");
        std::thread::sleep(Duration::from_millis(2));
    }
    let after = app.audio_chunks.stats();
    assert!(after.hits > played.hits, "the snippet read the playback's chunks: {played:?} → {after:?}");
    assert_eq!((after.entries, after.bytes), (played.entries, played.bytes), "the snippet built no chunk");
    // Past what played: nothing to read, still nothing built.
    app.scrub_audio(cid, Tick::from_seconds_f64(8.0), 0.1);
    let t = Instant::now();
    while app.audio_chunks.stats().misses == after.misses {
        assert!(t.elapsed() < Duration::from_secs(30), "the second snippet never looked");
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(100));
    let late = app.audio_chunks.stats();
    assert_eq!((late.entries, late.bytes), (played.entries, played.bytes), "a snippet past the playback builds no chunk: {late:?}");
}
