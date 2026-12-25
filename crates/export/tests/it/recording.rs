//! Hollistic: the recorder's movie writer. Synthetic frames (a white bar moving across a
//! dark picture, a few dropped on the way) and a tone go in; Hollistic's own media layer reads
//! the MP4 back: the size, the length, the sound, and the bar where each frame put it, with the
//! frame before a gap shown for its whole length.

use std::path::{Path, PathBuf};

use effectcraft_export::record::{MovieOptions, MovieWriter, RecordEncoder, fit_size, scale_bgra};
use effectcraft_media::MediaPool;
use effectcraft_time::Tick;

const W: u32 = 320;
const H: u32 = 240;
const FPS: u32 = 30;

fn out(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/recording");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// A BGRA capture of `w`×`h` with a white bar at column `x` (a tenth of the width).
fn capture(w: u32, h: u32, x: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..h {
        for c in 0..w {
            let on = c >= x && c < x + w / 10;
            v.extend_from_slice(if on { &[240, 240, 240, 255] } else { &[40, 20, 10, 255] });
        }
    }
    v
}

/// Where the bar is in frame `k`: it moves a twentieth of the width per frame.
fn bar_at(k: u64) -> u32 {
    (k as u32 * W / 20) % (W - W / 10)
}

/// The brightest column's x in row `y` of a decoded frame.
fn brightest(img: &effectcraft_raster::Image, y: u32) -> u32 {
    (0..img.width).max_by(|a, b| img.data[img.idx(*a, y)][0].total_cmp(&img.data[img.idx(*b, y)][0])).unwrap()
}

fn record(path: &Path, encoder: RecordEncoder, skip: &[u64]) -> effectcraft_export::record::MovieDone {
    let opts = MovieOptions { width: W, height: H, fps: FPS, kbps: 0, audio: Some((48_000, 1)), encoder };
    let mut m = MovieWriter::create(path, opts).unwrap();
    eprintln!("encoder: {}", m.encoder());
    // 2 s: 60 frame slots, a 440 Hz tone in pieces as a microphone would send it.
    let mut t = 0usize;
    for k in 0..60u64 {
        let tone: Vec<f32> = (0..1600).map(|i| (((t + i) as f32) * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.3).collect();
        t += 1600;
        m.write_audio(&tone).unwrap();
        if skip.contains(&k) {
            continue;
        }
        // The capture is twice the size: the writer's frames are scaled down to W x H.
        let rgba = scale_bgra(&capture(W * 2, H * 2, bar_at(k) * 2), W * 2, H * 2, W, H);
        m.write_frame(rgba, k).unwrap();
    }
    m.finish(60).unwrap()
}

fn check(path: &Path, done: &effectcraft_export::record::MovieDone, skip: &[u64]) {
    assert_eq!(done.frames, 60 - skip.len() as u64);
    assert!((done.seconds - 2.0).abs() < 1e-9, "{done:?}");
    let f = effectcraft_media::probe(path).expect("probe the recording");
    assert_eq!((f.width, f.height), (W, H));
    assert!(f.has_video && f.has_audio, "{f:?}");
    let secs = f.duration.seconds();
    assert!((secs - 2.0).abs() < 0.05, "length {secs} s");
    let pool = MediaPool::new();
    for k in [0u64, 5, 9, 10, 11, 30, 59] {
        let img = pool.frame_at(&f, Tick::from_seconds_f64((k as f64 + 0.5) / f64::from(FPS))).expect("decode");
        // A dropped frame shows the one before it.
        let shown = (0..=k).rev().find(|j| !skip.contains(j)).unwrap();
        let x = brightest(&img, H / 2);
        let want = bar_at(shown);
        assert!(x >= want && x < want + W / 10, "frame {k}: the bar is at {x}, want {want} (frame {shown})");
    }
    let sound = pool.audio_samples(&f, Tick::from_seconds_f64(0.5), 4800, 48_000);
    let rms = (sound.iter().map(|s| s * s).sum::<f32>() / sound.len().max(1) as f32).sqrt();
    assert!((0.15..0.3).contains(&rms), "the tone is there: rms {rms}");
}

#[test]
fn a_recording_with_dropped_frames_plays_back_in_time() {
    let skip = [10u64, 11, 12, 40];
    let path = out("software.mp4");
    let done = record(&path, RecordEncoder::Software, &skip);
    assert_eq!(done.encoder, "software");
    check(&path, &done, &skip);
}

#[test]
fn a_recording_on_the_automatic_encoder_plays_back() {
    // NVENC when this machine has it, software otherwise: the same file either way.
    let path = out("auto.mp4");
    let done = record(&path, RecordEncoder::Auto, &[]);
    eprintln!("written by {}", done.encoder);
    check(&path, &done, &[]);
}

#[test]
fn a_recording_without_a_frame_leaves_no_file() {
    let path = out("empty.mp4");
    let m = MovieWriter::create(&path, MovieOptions { width: W, height: H, fps: FPS, kbps: 0, audio: None, encoder: RecordEncoder::Software }).unwrap();
    assert!(m.finish(10).is_err());
    assert!(!path.exists());
    // Odd or silly sizes are refused before anything is written.
    let bad = MovieOptions { width: 321, height: H, fps: FPS, kbps: 0, audio: None, encoder: RecordEncoder::Software };
    assert!(MovieWriter::create(&out("odd.mp4"), bad).is_err());
    assert_eq!(fit_size(2560, 1440, 1080), (1920, 1080));
}

/// The software encoder's speed on a 1080p screen picture (the fallback without NVENC): run by
/// hand with `--ignored --nocapture`.
#[test]
#[ignore = "a speed measurement"]
fn software_encoder_speed_at_1080p() {
    let path = out("speed.mp4");
    let opts = MovieOptions { width: 1920, height: 1080, fps: 30, kbps: 0, audio: None, encoder: RecordEncoder::Software };
    let caps: Vec<Vec<u8>> = (0..4u32).map(|k| capture(2560, 1440, k * 300)).collect();
    let t0 = std::time::Instant::now();
    let frames: Vec<Vec<u8>> = (0..30usize).map(|k| scale_bgra(&caps[k % 4], 2560, 1440, 1920, 1080)).collect();
    let scale = t0.elapsed().as_secs_f64() / 30.0;
    let t2 = std::time::Instant::now();
    let _same: Vec<Vec<u8>> = (0..30usize).map(|k| scale_bgra(&caps[k % 4], 2560, 1440, 2560, 1440)).collect();
    eprintln!("same-size swizzle: {:.1} ms a frame", t2.elapsed().as_secs_f64() / 30.0 * 1000.0);
    let mut m = MovieWriter::create(&path, opts).unwrap();
    let t1 = std::time::Instant::now();
    for (k, rgba) in frames.into_iter().enumerate() {
        m.write_frame(rgba, k as u64).unwrap();
    }
    m.finish(30).unwrap();
    let enc = t1.elapsed().as_secs_f64() / 30.0;
    eprintln!("1440p -> 1080p scale: {:.1} ms a frame; software H.264 1080p: {:.1} ms a frame ({:.1} fps)", scale * 1000.0, enc * 1000.0, 1.0 / enc);
}
