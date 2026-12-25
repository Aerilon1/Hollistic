//! The recorder with the synthetic capture through the `record.*` commands (placement, sound,
//! one undo step, a source that ends, cancel, bad parameters, dropped frames), and the real
//! screen of this machine.

use std::path::Path;

use effectcraft_engine::Session;
use effectcraft_engine::commands::screen_record::set_session_capture;
use effectcraft_engine::commands::voice_record::{rec, set_session_mic};
use effectcraft_engine::time::Tick;
use serde_json::{Value, json};

use super::*;

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hollistic-rec-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 1280x720 30 fps sequence with the synthetic capture and a tone for the microphone.
fn sequence(cap: SyntheticCapture) -> Session {
    let mut s = crate::session();
    s.execute("project.setup", json!({"name": "Rec", "width": 1280, "height": 720, "frameRate": 30, "duration": 60})).unwrap();
    set_session_capture(&s, Arc::new(cap));
    let mut m = rec::SyntheticMic::new(rec::SyntheticMic::sine_then_silence(1.0, 0.4, 44_100), 44_100);
    m.realtime = true;
    m.then_silence = true;
    set_session_mic(&s, Arc::new(m));
    s
}

fn wait(s: &mut Session, until: impl Fn(&Value) -> bool) -> Value {
    let t0 = Instant::now();
    loop {
        let v = s.execute("record.status", json!({})).unwrap();
        if until(&v) || t0.elapsed() > Duration::from_secs(20) {
            return v;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_screen_recording_lands_at_the_playhead_with_its_sound_in_one_undo_step() {
    let dir = temp("place");
    let mut s = sequence(SyntheticCapture { width: 320, height: 180, fail_after: None });
    let src = s.execute("record.sources", json!({})).unwrap();
    assert_eq!(src["screens"][0]["id"], "test-screen", "{src}");
    assert_eq!(src["systemAudio"], true);
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    let r = s.execute("record.start", json!({"folder": dir.to_string_lossy(), "systemAudio": true, "countIn": 0.3})).unwrap();
    assert!(r["path"].as_str().unwrap().ends_with("Screen recording 1.mp4"), "{r}");
    assert_eq!((r["width"].as_u64(), r["height"].as_u64(), r["fps"].as_u64()), (Some(320), Some(180), Some(30)), "{r}");
    assert_eq!(r["time"], 2.0);
    // One recording at a time, and no voice-over beside it.
    assert!(s.execute("record.start", json!({"folder": dir.to_string_lossy()})).is_err_and(|e| e.to_string().contains("already")));
    assert!(s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).is_err_and(|e| e.to_string().contains("screen")));
    let st = wait(&mut s, |v| v["state"] == "countIn");
    assert_eq!(st["state"], "countIn", "{st}");
    // The microphone's tone plays for its first second: the meter shows it early on.
    let st = wait(&mut s, |v| v["level"].as_f64().unwrap_or(0.0) > 0.1);
    assert!(st["level"].as_f64().unwrap() > 0.1, "the microphone is heard: {st}");
    let st = wait(&mut s, |v| v["frames"].as_u64().unwrap_or(0) >= 45);
    assert_eq!(st["state"], "recording", "{st}");
    let undo = s.history.undo.len();
    let out = s.execute("record.stop", json!({})).unwrap();
    eprintln!("{out}");
    assert!(out["layer"].is_u64(), "{out}");
    assert_eq!((out["track"].as_u64(), out["audioTrack"].as_u64()), (Some(0), Some(0)), "{out}");
    assert_eq!(out["audio"], true);
    let secs = out["seconds"].as_f64().unwrap();
    assert!(secs >= 1.4, "{out}");
    assert_eq!(s.history.undo.len(), undo + 1);
    assert_eq!(s.history.undo.last().map(|u| u.0.as_str()), Some("Record Screen"));
    let path = PathBuf::from(out["path"].as_str().unwrap());
    let f = effectcraft_media::probe(&path).unwrap();
    assert_eq!((f.width, f.height), (320, 180));
    assert!(f.has_video && f.has_audio);
    assert!((f.duration.seconds() - secs).abs() < 0.1, "{} vs {secs}", f.duration.seconds());
    let lid = out["layer"].as_u64().unwrap();
    let l = s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == lid).unwrap().clone();
    assert!((l.in_point.seconds() - 2.0).abs() < 1e-6, "{:?}", l.in_point);
    // The microphone's tone (its first second) and the computer's 660 Hz are both in it.
    let pool = effectcraft_media::MediaPool::new();
    let snd = pool.audio_samples(&f, Tick::from_seconds_f64(0.2), 4800, 48_000);
    let rms = (snd.iter().map(|v| v * v).sum::<f32>() / snd.len().max(1) as f32).sqrt();
    assert!(rms > 0.1, "rms {rms}");
    assert_eq!(s.execute("record.status", json!({})).unwrap()["state"], "idle");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_window_that_closes_stops_the_recording_and_keeps_it() {
    let dir = temp("closed");
    let mut s = sequence(SyntheticCapture { width: 160, height: 90, fail_after: Some(20) });
    // A window needs its id.
    assert!(s.execute("record.start", json!({"kind": "window", "folder": dir.to_string_lossy()})).is_err_and(|e| e.to_string().contains("source")));
    s.execute("record.start", json!({"kind": "window", "source": "test-window", "mic": false, "folder": dir.to_string_lossy()})).unwrap();
    let st = wait(&mut s, |v| v["state"] == "stopped");
    assert!(st["error"].as_str().unwrap_or("").contains("closed"), "{st}");
    let out = s.execute("record.stop", json!({})).unwrap();
    assert!(out["layer"].is_u64() && out["stoppedBecause"].is_string(), "{out}");
    assert_eq!(out["audio"], false, "no microphone, no sound track: {out}");
    // Cancel deletes the file.
    s.execute("record.start", json!({"kind": "webcam", "mic": false, "folder": dir.to_string_lossy()})).unwrap();
    wait(&mut s, |v| v["frames"].as_u64().unwrap_or(0) >= 3);
    let c = s.execute("record.cancel", json!({})).unwrap();
    assert!(c["deleted"].as_str().unwrap().ends_with("Webcam recording 1.mp4"), "{c}");
    assert!(!Path::new(c["deleted"].as_str().unwrap()).exists());
    // Bad parameters are refused with the range.
    for (p, word) in
        [(json!({"fps": 5}), "fps"), (json!({"maxHeight": 100}), "maxHeight"), (json!({"countIn": 11}), "countIn"), (json!({"kind": "tv"}), "kind")]
    {
        let e = s.execute("record.start", p.clone()).unwrap_err().to_string();
        assert!(e.contains(word), "{p}: {e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn request(path: &Path, fps: u32, max_height: u32, system_audio: bool) -> Request {
    Request {
        kind: Kind::Screen,
        source: String::new(),
        path: path.to_path_buf(),
        fps,
        max_height,
        cursor: true,
        count_in: 0.0,
        mic: None,
        system_audio,
        free_space: None,
        min_free: 0,
    }
}

#[test]
fn a_slow_encoder_drops_frames_and_counts_them() {
    // 4K pictures at 60 fps: the scaler and encoder can't keep up everywhere; what is dropped is
    // counted, memory stays at the queue's few frames, and the movie lasts as long as it ran.
    let dir = temp("drops");
    let path = dir.join("drops.mp4");
    let open: Opener = Box::new(|| Ok(Box::new(SynthSource { w: 3840, h: 2160, n: 0, fail_after: None }) as Box<dyn VideoSource>));
    let r = start(open, None, request(&path, 60, 0, false)).unwrap();
    // Time from the first frame: a loaded machine (a debug build making 4K pictures, other builds)
    // can take a while to deliver it, and the movie starts there.
    let t = std::time::Instant::now();
    while r.status().phase != "recording" && t.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(1500));
    let fin = r.stop().unwrap();
    eprintln!("frames {} dropped {} seconds {:.2} encoder {}", fin.frames, fin.dropped, fin.seconds, fin.encoder);
    assert!(fin.frames > 0);
    assert!(fin.seconds > 1.0, "{fin:?}");
    // Every slot of the frame clock is either in the movie or counted as dropped.
    assert_eq!(fin.frames + fin.dropped, (fin.seconds * 60.0).round() as u64, "{fin:?}");
    let f = effectcraft_media::probe(&path).unwrap();
    assert!((f.duration.seconds() - fin.seconds).abs() < 0.1, "{} vs {}", f.duration.seconds(), fin.seconds);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A screen where nothing moves: Windows sends its picture once.
struct StillScreen(bool);
impl VideoSource for StillScreen {
    fn size(&self) -> (u32, u32) {
        (320, 180)
    }
    fn grab(&mut self) -> Result<Option<Picture>, String> {
        let first = !std::mem::replace(&mut self.0, true);
        Ok(first.then(|| Picture { width: 320, height: 180, bgra: vec![128; 320 * 180 * 4] }))
    }
}

/// The one picture of a still screen comes during the count-in: the recording starts with it.
#[test]
fn a_still_screen_records_after_a_count_in() {
    let dir = temp("still");
    let path = dir.join("still.mp4");
    let open: Opener = Box::new(|| Ok(Box::new(StillScreen(false)) as Box<dyn VideoSource>));
    let r = start(open, None, Request { count_in: 0.3, ..request(&path, 30, 0, false) }).unwrap();
    let t = Instant::now();
    while r.status().frames < 5 && t.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let fin = r.stop().unwrap();
    assert!(fin.frames >= 5, "{fin:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The real screen of this machine for 1.5 s through Windows.Graphics.Capture (and its sound
/// through WASAPI loopback), NVENC or the software encoder, into an MP4 the media layer reads
/// back. Skips without a desktop session (or with `HOLLISTIC_NO_DISPLAY=1`).
#[test]
fn the_real_screen_records_to_an_mp4() {
    if std::env::var_os("HOLLISTIC_NO_DISPLAY").is_some()
        || !effectcraft_wincapture::supported()
        || effectcraft_wincapture::displays().map_or(true, |d| d.is_empty())
    {
        eprintln!("skipped: no screen to record here");
        return;
    }
    let dir = temp("real");
    let path = dir.join("screen.mp4");
    let r = DesktopCapture.start(request(&path, 30, 1080, true)).unwrap();
    std::thread::sleep(Duration::from_millis(1500));
    let st = r.status();
    let fin = r.stop().unwrap();
    eprintln!(
        "{}x{} {} frames, {} dropped, {:.2} s, {}, sound {}, notes {:?}",
        fin.width, fin.height, fin.frames, fin.dropped, fin.seconds, fin.encoder, fin.audio, fin.notes
    );
    assert_eq!(st.phase, "recording", "{st:?}");
    assert!(fin.height <= 1080 && fin.width.is_multiple_of(2) && fin.height.is_multiple_of(2));
    assert!(fin.frames >= 20, "{fin:?}");
    let f = effectcraft_media::probe(&path).unwrap();
    assert_eq!((f.width, f.height), (fin.width, fin.height));
    assert!(f.has_video);
    assert_eq!(f.has_audio, fin.audio);
    let img = effectcraft_media::MediaPool::new().frame_at(&f, Tick::from_seconds_f64(0.5)).unwrap();
    assert!(img.data.iter().any(|p| p[0] > 0.02 || p[1] > 0.02 || p[2] > 0.02), "the screen isn't black");
    let _ = std::fs::remove_dir_all(&dir);
}
