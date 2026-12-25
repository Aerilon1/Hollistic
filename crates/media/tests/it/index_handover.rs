//! An imported movie's container index is built once: the probe's source
//! is handed to the media pool's first open of the same unchanged file (it was built twice, by
//! the probe and again by the first decode, the thumbnail's). A file changed since the probe is
//! opened afresh.

use std::path::{Path, PathBuf};
use std::process::Command;

use effectcraft_media::{MediaPool, probe, thread_io_counts};
use effectcraft_time::Tick;

/// These tests take turns: `MediaPool::clear` drops every probe hand-over (a
/// process-wide list), which would take the one another test is about to open.
fn turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media")
}

/// A 1 s 320 × 240 H.264 movie (once, with ffmpeg), copied to a name of `tag`'s own; `None`
/// without ffmpeg.
fn movie(tag: &str) -> Option<PathBuf> {
    static MOVIE: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    let src = MOVIE
        .get_or_init(|| {
            let out = fixtures().join("index_handover_2009.mp4");
            if out.exists() {
                return Some(out);
            }
            if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
                eprintln!("ffmpeg not found: skipping");
                return None;
            }
            std::fs::create_dir_all(fixtures()).unwrap();
            let tmp = fixtures().join(format!("index_handover_tmp_{}.mp4", std::process::id()));
            let st = Command::new("ffmpeg")
                .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1"])
                .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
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
        })
        .clone()?;
    let dst = fixtures().join(format!("index_handover_{tag}_{}.mp4", std::process::id()));
    std::fs::copy(&src, &dst).unwrap();
    Some(dst)
}

#[test]
fn a_probed_movie_builds_its_index_once_for_the_probe_and_the_first_decode() {
    let _turn = turn();
    let Some(path) = movie("once") else { return };
    let before = thread_io_counts();
    let f = probe(&path).unwrap();
    let pool = MediaPool::new();
    pool.set_read_ahead(false);
    let frame = pool.frame_at(&f, Tick::ZERO).unwrap();
    let io = thread_io_counts().since(before);
    assert_eq!(io.indexes, 1, "the probe's index serves the first decode: {io:?}");
    // The same frame as a pool that opened the file itself.
    let again = MediaPool::new();
    again.set_read_ahead(false);
    let before = thread_io_counts();
    assert_eq!(again.frame_at(&f, Tick::ZERO).unwrap(), frame);
    assert_eq!(thread_io_counts().since(before).indexes, 1, "nothing handed over twice");
    drop((pool, again));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_movie_changed_after_its_probe_is_opened_afresh() {
    let _turn = turn();
    let Some(path) = movie("changed") else { return };
    let f = probe(&path).unwrap();
    // Rewritten since the probe: one byte longer (a trailing `free` box would be valid too; the
    // size alone tells the change).
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(&[0, 0, 0, 8, b'f', b'r', b'e', b'e']);
    std::fs::write(&path, &bytes).unwrap();
    let pool = MediaPool::new();
    pool.set_read_ahead(false);
    let before = thread_io_counts();
    pool.frame_at(&f, Tick::ZERO).unwrap();
    assert_eq!(thread_io_counts().since(before).indexes, 1, "the changed file's own index");
    drop(pool);
    let _ = std::fs::remove_file(&path);
}

/// `MediaPool::forget` of a file changed since its probe drops the
/// probe's hand-over (it stayed open until a later hand-over or take). An unchanged file's stays:
/// an import forgets each file it just probed, and the first decode still takes the index.
#[test]
fn forget_drops_a_changed_files_hand_over_and_keeps_an_unchanged_ones() {
    let _turn = turn();
    let Some(path) = movie("forget") else { return };
    let f = probe(&path).unwrap();
    assert!(effectcraft_media::handed_over(&path), "the probe hands its source over");
    let pool = MediaPool::new();
    pool.set_read_ahead(false);
    pool.forget(&f.path);
    assert!(effectcraft_media::handed_over(&path), "an unchanged file keeps its hand-over");
    let before = thread_io_counts();
    pool.frame_at(&f, Tick::ZERO).unwrap();
    assert_eq!(thread_io_counts().since(before).indexes, 0, "the import's first decode takes the probe's index");
    let f = probe(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(&[0, 0, 0, 8, b'f', b'r', b'e', b'e']);
    std::fs::write(&path, &bytes).unwrap();
    pool.forget(&f.path);
    assert!(!effectcraft_media::handed_over(&path), "a changed file's hand-over is dropped");
    drop(pool);
    let _ = std::fs::remove_file(&path);
}

/// `MediaPool::clear` drops every probe hand-over.
#[test]
fn clear_drops_every_probe_hand_over() {
    let _turn = turn();
    let (Some(a), Some(b)) = (movie("clear_a"), movie("clear_b")) else { return };
    let _ = (probe(&a).unwrap(), probe(&b).unwrap());
    assert!(effectcraft_media::handed_over(&a) && effectcraft_media::handed_over(&b));
    MediaPool::new().clear();
    assert!(!effectcraft_media::handed_over(&a) && !effectcraft_media::handed_over(&b), "clear drops them");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
}
