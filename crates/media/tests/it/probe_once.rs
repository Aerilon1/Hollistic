//! A movie's probe parses its header once (the turn, the alpha, the frame rate and
//! the edit list all read one parse; they were four parses of a long movie's sample tables), and
//! says the same as before: the size, the rate, the edit-trimmed length, the audio tracks, read in
//! place or from the file's bytes alike.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use effectcraft_media::{probe, probe_bytes, thread_io_counts};

/// A 2 s 320 × 240 H.264 (B-frames, so an edit list) + AAC movie, made once with ffmpeg (once per
/// process: both tests ask at once); `None`
/// without it.
fn movie() -> Option<PathBuf> {
    static MOVIE: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    MOVIE.get_or_init(make_movie).clone()
}

fn make_movie() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media");
    let out = dir.join("probe_once_2004.mp4");
    if out.exists() {
        return Some(out);
    }
    if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("ffmpeg not found: skipping");
        return None;
    }
    std::fs::create_dir_all(&dir).unwrap();
    let tmp = dir.join(format!("probe_once_2004_tmp_{}.mp4", std::process::id()));
    let st = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=2"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2"])
        .args(["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"])
        .arg(&tmp)
        .status()
        .unwrap();
    if !st.success() {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("this ffmpeg can't make the fixture: skipping");
        return None;
    }
    std::fs::rename(&tmp, &out).unwrap();
    Some(out)
}

#[test]
fn a_movie_probe_parses_its_header_once() {
    let Some(path) = movie() else { return };
    let before = thread_io_counts();
    let f = probe(&path).unwrap();
    let io = thread_io_counts().since(before);
    assert_eq!(io.header_parses, 1, "one parse for the turn, alpha, rate and edits: {io:?}");
    assert_eq!(io.indexes, 1, "the demuxer opened once: {io:?}");
    assert!(f.has_video && f.has_audio);
    // Read whole, the same file parses once too.
    let bytes: Arc<[u8]> = std::fs::read(&path).unwrap().into();
    let before = thread_io_counts();
    let g = probe_bytes(&path.to_string_lossy(), bytes).unwrap();
    assert_eq!(thread_io_counts().since(before).header_parses, 1);
    assert_eq!((g.width, g.height, g.frame_rate, g.duration, &g.audio_tracks), (f.width, f.height, f.frame_rate, f.duration, &f.audio_tracks));
}

#[test]
fn a_movie_probe_still_reads_the_size_rate_edits_and_tracks() {
    let Some(path) = movie() else { return };
    let f = probe(&path).unwrap();
    assert_eq!((f.width, f.height), (320, 240));
    assert!((f.frame_rate.as_f64() - 30.0).abs() < 1e-6, "{:?}", f.frame_rate);
    // The edit list trims the encoder delay: 60 frames at 30 fps.
    let secs = f.duration.seconds();
    assert!((secs - 2.0).abs() < 0.04, "{secs}");
    assert_eq!(f.audio_tracks.len(), 1, "{:?}", f.audio_tracks);
    assert!(f.audio_tracks[0].starts_with("1: AAC"), "{:?}", f.audio_tracks);
}
