//! Hollistic: Record Voice-Over (`audio.record.*`) with a synthetic microphone: the file and its
//! exact length, where the take lands (the start position, a free audio track, never over other
//! clips), one undo step, a lost device, an empty take, one take at a time, cancel, the folder
//! next to the project and recovering a take cut short.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::commands::voice_record::{rec, set_session_mic};
use effectcraft_project::{Footage, FootageKind, ItemId, Layer};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some(vec![0.0; frames * 2])
    }
}

/// Probes the recorder's WAVs for real (their length from the header) and fakes movies.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, secs) = if path.ends_with(".wav") {
            let (rate, bits, data, _) = rec::inspect(Path::new(path)).map_err(|e| e.to_string())?;
            (FootageKind::Audio, false, data as f64 / f64::from(bits / 8) / f64::from(rate.max(1)))
        } else {
            (FootageKind::Video, true, 10.0)
        };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn temp(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("hollistic-vo-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sequence(mic: rec::SyntheticMic) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    set_session_mic(&s, Arc::new(mic));
    s
}

/// One second at 48 kHz: half a second of tone, half of silence.
fn mic() -> rec::SyntheticMic {
    rec::SyntheticMic::new(rec::SyntheticMic::sine_then_silence(0.5, 0.5, 48_000), 48_000)
}

fn wait_frames(s: &mut Session, n: u64) -> Value {
    let t0 = Instant::now();
    loop {
        let v = s.execute("audio.record.status", json!({})).unwrap();
        if v["frames"].as_u64().unwrap_or(0) >= n || v["state"] == "stopped" || t0.elapsed() > Duration::from_secs(10) {
            return v;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn layers(s: &Session) -> Vec<Layer> {
    s.active_comp().unwrap().layers.iter().cloned().collect()
}

#[test]
fn a_take_lands_where_recording_started_on_a_free_track_in_one_undo_step() {
    let dir = temp("place");
    let mut s = sequence(mic());
    // A movie with its sound on A1 over 0-10 s; the playhead at 2 s.
    let movie = s.execute("file.import", json!({"paths": ["/vo/movie.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": movie, "lane": 0, "time": 0.0})).unwrap();
    let before: Vec<(u64, Tick, Tick)> = layers(&s).iter().map(|l| (l.id.0, l.in_point, l.out_point)).collect();
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    let r = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap();
    assert_eq!(r["time"], 2.0, "{r}");
    assert_eq!((r["rate"].as_u64(), r["bits"].as_u64()), (Some(48_000), Some(24)));
    assert!(r["path"].as_str().unwrap().ends_with("Voice-over 1.wav"), "{r}");
    // One take at a time.
    let again = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()}));
    assert!(again.is_err_and(|e| e.to_string().contains("already")));
    // The playhead moving while recording doesn't move the take.
    s.execute("time.set", json!({"time": 7.0})).unwrap();
    let st = wait_frames(&mut s, 48_000);
    assert_eq!(st["state"], "recording", "{st}");
    let undo_before = s.history.undo.len();
    let items_before = s.project.items.len();
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    assert_eq!(out["frames"], 48_000, "exactly what the microphone sent: {out}");
    assert_eq!(out["track"], 1, "A1 is taken there: the next free track: {out}");
    let path = PathBuf::from(out["path"].as_str().unwrap());
    let (rate, bits, data, on_disk) = rec::inspect(&path).unwrap();
    assert_eq!((rate, bits, data, on_disk), (48_000, 24, 144_000, 144_000));
    let lid = out["layer"].as_u64().unwrap();
    let l = layers(&s).into_iter().find(|l| l.id.0 == lid).unwrap();
    assert_eq!(l.in_point, Tick::from_seconds_f64(2.0));
    assert!(((l.out_point - l.in_point).seconds() - 1.0).abs() < 0.04, "{}", (l.out_point - l.in_point).seconds());
    assert_eq!(l.clip.as_ref().and_then(|m| m.audio), Some(1));
    assert_eq!(s.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>(), vec![lid], "the take is selected");
    // Nothing else moved.
    for (id, a, b) in &before {
        let o = layers(&s).into_iter().find(|l| l.id.0 == *id).unwrap();
        assert_eq!((o.in_point, o.out_point), (*a, *b));
    }
    // One undo step: import and placement together.
    assert_eq!(s.history.undo.len(), undo_before + 1);
    assert_eq!(s.history.undo.last().map(|u| u.0.as_str()), Some("Record Voice-Over"));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(layers(&s).iter().all(|l| l.id.0 != lid));
    assert_eq!(s.project.items.len(), items_before, "the import is undone too");
    s.execute("edit.redo", json!({})).unwrap();
    assert!(layers(&s).iter().any(|l| l.id.0 == lid));
    assert_eq!(s.execute("audio.record.status", json!({})).unwrap()["state"], "idle");
    // The next take gets the next name, and A1 where it is free.
    let r = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy(), "time": 12.0})).unwrap();
    assert!(r["path"].as_str().unwrap().ends_with("Voice-over 2.wav"), "{r}");
    wait_frames(&mut s, 48_000);
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    assert_eq!(out["track"], 0, "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_lost_device_an_empty_take_and_cancel() {
    let dir = temp("lost");
    let mut m = mic();
    m.fail_after = Some(24_000);
    let mut s = sequence(m);
    s.execute("audio.record.start", json!({"folder": dir.to_string_lossy(), "time": 1.0})).unwrap();
    let st = wait_frames(&mut s, 1_000_000);
    assert_eq!(st["state"], "stopped", "{st}");
    assert!(st["error"].as_str().unwrap().contains("unplugged"), "{st}");
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    assert_eq!(out["frames"], 24_000, "what came before the device went is kept: {out}");
    assert!(out["layer"].is_u64() && out["stoppedBecause"].is_string(), "{out}");
    // Nothing sent: no file, no clip.
    let mut s = sequence(rec::SyntheticMic::new(vec![], 48_000));
    let n = layers(&s).len();
    let r = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap();
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    assert_eq!(out["empty"], true, "{out}");
    assert!(!Path::new(r["path"].as_str().unwrap()).exists());
    assert_eq!(layers(&s).len(), n);
    // Cancel deletes the take.
    let mut s = sequence(mic());
    let r = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap();
    wait_frames(&mut s, 10_000);
    let c = s.execute("audio.record.cancel", json!({})).unwrap();
    assert_eq!(c["cancelled"], true);
    assert!(!Path::new(r["path"].as_str().unwrap()).exists());
    assert!(s.execute("audio.record.stop", json!({})).is_err(), "nothing is recording");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn takes_go_next_to_the_project_and_refusals_are_errors() {
    let dir = temp("folder");
    let mut s = sequence(mic());
    s.path = Some(dir.join("My film.ecproj").to_string_lossy().to_string());
    // A take cut short by a crash in that folder: its header is repaired on the next start.
    let vo = dir.join("Voice-overs");
    std::fs::create_dir_all(&vo).unwrap();
    {
        let mut w = rec::WavWriter::create(&vo.join("Voice-over 1.wav"), 48_000, 24).unwrap();
        w.write(&[0.1; 4_800]).unwrap();
        w.flush().unwrap();
        w.write(&[0.1; 4_800]).unwrap();
        // Dropped without finishing: the buffered half reaches the disk, the header doesn't.
    }
    let r = s.execute("audio.record.start", json!({})).unwrap();
    assert_eq!(Path::new(r["folder"].as_str().unwrap()), vo.as_path(), "{r}");
    assert!(r["note"].is_null());
    assert_eq!(r["recovered"].as_array().map(Vec::len), Some(1), "{r}");
    assert_eq!(rec::inspect(&vo.join("Voice-over 1.wav")).unwrap().2, 9_600 * 3);
    assert!(r["path"].as_str().unwrap().ends_with("Voice-over 2.wav"));
    s.execute("audio.record.cancel", json!({})).unwrap();
    // Bad parameters.
    for p in [json!({"countIn": 99}), json!({"bits": 8}), json!({"time": -1}), json!({"device": "No such mic"})] {
        let mut q = p.clone();
        q["folder"] = json!(dir.to_string_lossy());
        assert!(s.execute("audio.record.start", q).is_err(), "{p}");
    }
    // A refused microphone (permission, exclusive mode) says why.
    let mut m = mic();
    m.refuse = Some("Windows is blocking the microphone.".into());
    set_session_mic(&s, Arc::new(m));
    let e = s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap_err().to_string();
    assert!(e.contains("blocking"), "{e}");
    assert_eq!(s.execute("audio.record.status", json!({})).unwrap()["state"], "idle");
    // Unsaved, with no data folder: says to save first.
    let mut s = sequence(mic());
    assert!(s.execute("audio.record.start", json!({})).unwrap_err().to_string().contains("save the project"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Another project opened mid-take: the take is kept as a file and not put into the new
/// project (whose sequence may reuse the old one's id).
#[test]
fn a_take_outlives_its_project() {
    let dir = temp("closed");
    let mut s = sequence(mic());
    s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap();
    wait_frames(&mut s, 10_000);
    s.execute("file.newProject", json!({})).unwrap();
    s.execute("project.setup", json!({"name": "Other", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    assert!(out["layer"].is_null(), "{out}");
    assert!(out["toast"].as_str().unwrap().contains("wasn't added"), "{out}");
    assert!(Path::new(out["path"].as_str().unwrap()).is_file());
    assert!(layers(&s).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_device_format_records_the_same_take() {
    let dir = temp("formats");
    for (rate, channels, format) in [(44_100, 2, rec::SynthFormat::I16), (96_000, 4, rec::SynthFormat::U16), (16_000, 1, rec::SynthFormat::I32)] {
        let mut m = rec::SyntheticMic::new(rec::SyntheticMic::sine_then_silence(0.25, 0.5, rate), rate);
        (m.channels, m.format) = (channels, format);
        let mut s = sequence(m);
        s.execute("audio.record.start", json!({"folder": dir.to_string_lossy(), "countIn": 0.1})).unwrap();
        let want = u64::from(rate) / 2 - u64::from(rate) / 10;
        wait_frames(&mut s, want);
        let out = s.execute("audio.record.stop", json!({})).unwrap();
        assert_eq!((out["frames"].as_u64(), out["rate"].as_u64()), (Some(want), Some(u64::from(rate))), "{out}");
        assert!(out["layer"].is_u64());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hollistic (integration): a take recorded while an adjustment clip is selected and covers the
/// playhead lands on an audio track like any other; Clean Up Voice on the adjustment clip alone
/// says it has no sound, and with the take beside it works on the take only.
#[test]
fn takes_and_clean_up_voice_beside_an_adjustment_clip() {
    let dir = temp("adjust");
    let mut s = sequence(mic());
    let adj = s.execute("clip.addAdjustment", json!({"time": 0.0, "duration": 5.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [adj]})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    s.execute("audio.record.start", json!({"folder": dir.to_string_lossy()})).unwrap();
    wait_frames(&mut s, 48_000);
    let out = s.execute("audio.record.stop", json!({})).unwrap();
    let take = out["layer"].as_u64().unwrap();
    let l = layers(&s).into_iter().find(|l| l.id.0 == take).unwrap();
    assert!(l.clip.as_ref().is_some_and(|m| m.audio.is_some() && m.video.is_none()), "an audio clip");
    // The adjustment clip alone: no sound to clean up, a plain error.
    let e = s.execute("audio.cleanUpVoice.preview", json!({"layers": [adj]})).unwrap_err().to_string();
    assert!(e.contains("sound"), "{e}");
    let e = s.execute("audio.cleanUpVoice", json!({"layers": [adj], "wait": true})).unwrap_err().to_string();
    assert!(e.contains("sound"), "{e}");
    // Both: the take is the clip with sound.
    let p = s.execute("audio.cleanUpVoice.preview", json!({"layers": [adj, take]})).unwrap();
    assert_eq!(p["clips"], 1, "{p}");
    let _ = std::fs::remove_dir_all(&dir);
}
