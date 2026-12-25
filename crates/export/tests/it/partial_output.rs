//! An export writes its file under a `.partial` name and puts it in
//! place only once it is complete: a cancelled or failed export over an existing file leaves that
//! file byte-identical (it left a stub), a finished one replaces it, and no `.partial` file stays.
//!
//! The comp: 320×180 @ 24 fps, 2 s (48 frames), a red solid on dark blue; H.264 MP4.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan, VideoEncoder};
use effectcraft_export::{ExportError, Job, JobOptions, Progress, Result, export};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 320;
const H: u32 = 180;
const OLD: &[u8] = b"the earlier render, which must survive";

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/partial_output").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(24, 1), Tick::from_seconds_f64(2.0));
    comp.background = [0.1, 0.1, 0.4];
    let sid = p.add_item("Red", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: W / 2, height: H, pixel_aspect: 1.0 }));
    let l = build::layer(&mut p, &comp, "Red", LayerSource::Solid { item: sid }, (W / 2, H), None);
    comp.layers.push(l);
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn module(encoder: VideoEncoder) -> OutputModule {
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.audio = AudioOutput::Off;
    om.encoder = encoder;
    om
}

/// Export the comp to `path` (which already holds [`OLD`]).
fn run(om: &OutputModule, path: &Path, progress: &mut dyn FnMut(&Progress) -> bool) -> Result<effectcraft_export::Report> {
    std::fs::write(path, OLD).expect("the earlier render");
    export_to(om, path, progress)
}

/// Export the comp to `path` as it is.
fn export_to(om: &OutputModule, path: &Path, progress: &mut dyn FnMut(&Progress) -> bool) -> Result<effectcraft_export::Report> {
    export_with(om, path, false, progress)
}

/// [`export_to`], with Skip Existing on or off.
fn export_with(om: &OutputModule, path: &Path, skip_existing: bool, progress: &mut dyn FnMut(&Progress) -> bool) -> Result<effectcraft_export::Report> {
    let (p, cid) = project();
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, skip_existing, ..Default::default() };
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path: &path_s,
        sink: None,
        options: JobOptions::default(),
        nested_switches: true,
    };
    export(&job, progress)
}

fn partial(path: &Path) -> PathBuf {
    let mut name = path.file_name().expect("name").to_os_string();
    name.push(".partial");
    path.with_file_name(name)
}

/// No `.partial` file anywhere in `dir`.
fn no_partials(dir: &Path) {
    let left: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".partial"))
        .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
}

/// Cancelled while the movie is being written (its `.partial` file is on disk): the earlier file
/// at the output path is untouched.
#[test]
fn a_cancelled_export_keeps_the_file_it_would_replace() {
    let dir = out_dir("cancelled");
    let path = dir.join("movie.mp4");
    let tmp = partial(&path);
    let mut seen = false;
    let r = run(&module(VideoEncoder::Software), &path, &mut |_| {
        seen |= tmp.exists();
        !seen
    });
    assert!(seen, "the movie was being written under its .partial name when cancelled");
    assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
    assert_eq!(std::fs::read(&path).expect("the earlier file"), OLD, "byte-identical");
    no_partials(&dir);
}

/// The encoder fails at frame 10 (an explicit NVIDIA NVENC choice reports it): the earlier file at
/// the output path is untouched.
#[test]
fn a_failed_export_keeps_the_file_it_would_replace() {
    let dir = out_dir("failed");
    let path = dir.join("movie.mp4");
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let r = run(&module(VideoEncoder::Nvenc), &path, &mut |_| true);
    effectcraft_export::force_nvenc_failure_after(None);
    let e = r.expect_err("the failure is reported").to_string();
    assert!(e.contains("failed at frame 10"), "{e}");
    assert_eq!(std::fs::read(&path).expect("the earlier file"), OLD, "byte-identical");
    no_partials(&dir);
}

/// A finished export replaces the earlier file with the new movie.
#[test]
fn a_finished_export_replaces_the_file() {
    let dir = out_dir("finished");
    let path = dir.join("movie.mp4");
    let r = run(&module(VideoEncoder::Software), &path, &mut |_| true).expect("export");
    assert_eq!(Path::new(&r.path), path);
    let new = std::fs::read(&path).expect("the new movie");
    assert_ne!(new, OLD);
    assert_eq!(new.len() as u64, r.bytes, "the report's size is the file's");
    let f = effectcraft_media::probe(&path).expect("probe the new movie");
    assert_eq!((f.width, f.height), (W, H));
    no_staging_files(&dir);
}

/// A `.partial` file a crash left behind is written over and goes once the
/// export is complete.
#[test]
fn a_partial_file_left_by_a_crash_is_replaced() {
    let dir = out_dir("crash_leftover");
    let path = dir.join("movie.mp4");
    std::fs::write(partial(&path), b"a crashed render's leftover, longer than nothing").expect("leftover");
    let r = run(&module(VideoEncoder::Software), &path, &mut |_| true).expect("export");
    assert_eq!(std::fs::read(&path).expect("the new movie").len() as u64, r.bytes);
    no_staging_files(&dir);
}

/// The output is open in a player that doesn't share deleting it: the
/// render fails with a message that says so, the file stays byte-identical, no `.partial` stays.
#[cfg(windows)]
#[test]
fn an_output_open_in_another_program_fails_the_render_and_stays() {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    let dir = out_dir("locked");
    let path = dir.join("movie.mp4");
    std::fs::write(&path, OLD).expect("the earlier render");
    let player = std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(&path).expect("the player's handle");
    let r = export_to(&module(VideoEncoder::Software), &path, &mut |_| true);
    drop(player);
    let e = r.expect_err("the file can't be replaced").to_string();
    assert!(e.contains("is it open in another program?") && e.contains("movie.mp4"), "{e}");
    assert_eq!(std::fs::read(&path).expect("the earlier file"), OLD, "byte-identical");
    no_partials(&dir);
}

/// No `.partial` or `.previous` (a frame moved aside) file anywhere in `dir`.
fn no_staging_files(dir: &Path) {
    no_partials(dir);
    let left: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".previous"))
        .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
}

fn png_sequence() -> OutputModule {
    let mut om = OutputModule::for_format(OutputFormat::PngSequence);
    om.audio = AudioOutput::Off;
    om
}

/// The earlier sequence: frames `0..48` for which `has` holds, each holding [`OLD`].
fn earlier_sequence(dir: &Path, has: impl Fn(u32) -> bool) -> impl Fn(u32) -> PathBuf {
    let frame = {
        let dir = dir.to_path_buf();
        move |n: u32| dir.join(format!("f_{n:02}.png"))
    };
    for n in (0..48).filter(|&n| has(n)) {
        std::fs::write(frame(n), OLD).expect("an earlier frame");
    }
    frame
}

/// The earlier sequence is exactly as it was: its frames byte-identical, no other frame.
fn earlier_sequence_intact(frame: &dyn Fn(u32) -> PathBuf, has: impl Fn(u32) -> bool) {
    for n in 0..48 {
        if has(n) {
            assert!(std::fs::read(frame(n)).expect("the earlier frame") == OLD, "frame {n} byte-identical");
        } else {
            assert!(!frame(n).exists(), "frame {n} wasn't there before the render");
        }
    }
}

/// A PNG sequence over an earlier one (with gaps), cancelled
/// part-way after frames were replaced: every earlier frame is back byte-identical, the frames
/// the earlier sequence didn't have are gone, and no `.partial` or `.previous` file stays.
#[test]
fn a_cancelled_sequence_leaves_no_partial_frames() {
    let dir = out_dir("sequence");
    let pattern = dir.join("f_[##].png");
    let has = |n: u32| n % 3 != 2;
    let frame = earlier_sequence(&dir, has);
    let mut replaced = false;
    let r = export_to(&png_sequence(), &pattern, &mut |p| {
        replaced |= std::fs::read(frame(0)).is_ok_and(|b| b != OLD);
        p.done < 6
    });
    assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
    assert!(replaced, "frame 0 was replaced before the cancel");
    earlier_sequence_intact(&frame, has);
    no_staging_files(&dir);
}

/// A PNG sequence over an earlier one fails at frame 20 (open in a
/// program that doesn't share deleting it) after frames were put in place: the finished frames
/// stay (as before the follow-up: hours of frames aren't thrown away), every other frame is as it
/// was (frame 20 too), no `.partial` or `.previous` file stays, and Skip Existing then resumes
/// without writing the finished frames again. (Frames are written on parallel workers, so which
/// frames besides frame 0 finished before the failure varies.)
#[cfg(windows)]
#[test]
fn a_failed_sequence_keeps_its_finished_frames() {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    let dir = out_dir("sequence_failed");
    let pattern = dir.join("f_[##].png");
    let has = |n: u32| n.is_multiple_of(2);
    let frame = earlier_sequence(&dir, has);
    let player = std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(frame(20)).expect("the player's handle");
    let r = export_to(&png_sequence(), &pattern, &mut |_| true);
    drop(player);
    let e = r.expect_err("frame 20 can't be replaced").to_string();
    assert!(e.contains("f_20.png"), "{e}");
    let png = |n: u32| std::fs::read(frame(n)).is_ok_and(|b| b.starts_with(b"\x89PNG"));
    assert!(png(0), "finished frame 0 kept");
    assert!(std::fs::read(frame(20)).expect("frame 20") == OLD, "frame 20 byte-identical");
    let kept: Vec<u32> = (0..48).filter(|&n| png(n)).collect();
    for n in (0..48).filter(|n| !kept.contains(n)) {
        if has(n) {
            assert!(std::fs::read(frame(n)).expect("the earlier frame") == OLD, "frame {n} byte-identical");
        } else {
            assert!(!frame(n).exists(), "frame {n} wasn't written");
        }
    }
    no_staging_files(&dir);
    for n in (0..48).filter(|n| !kept.contains(n) && has(*n)) {
        std::fs::remove_file(frame(n)).expect("the user clears the earlier frames");
    }
    let mtime = |n: u32| std::fs::metadata(frame(n)).and_then(|m| m.modified()).expect("mtime");
    let finished: Vec<(Vec<u8>, std::time::SystemTime)> = kept.iter().map(|&n| (std::fs::read(frame(n)).expect("frame"), mtime(n))).collect();
    export_with(&png_sequence(), &pattern, true, &mut |_| true).expect("the resumed export");
    for n in 0..48 {
        assert!(png(n), "frame {n} after the resume");
    }
    for (&n, (bytes, t)) in kept.iter().zip(&finished) {
        assert!(std::fs::read(frame(n)).expect("frame") == *bytes, "frame {n} not written again");
        assert_eq!(mtime(n), *t, "frame {n} skipped");
    }
    no_staging_files(&dir);
}

/// `.previous` files already beside the earlier frames (a crashed
/// render's leftovers, or the user's own: one beside a frame, one where no frame is) are never
/// taken for a frame: a cancelled render puts back the frames as they are on disk, and a finished
/// one writes every frame. 2622 follow-up review: neither render writes over or removes them.
#[test]
fn aside_named_files_already_there_are_never_touched() {
    let dir = out_dir("sequence_crash_leftover");
    let pattern = dir.join("f_[##].png");
    let has = |n: u32| n != 4;
    let frame = earlier_sequence(&dir, has);
    let aside = |n: u32| dir.join(format!("f_{n:02}.png.previous"));
    let theirs = b"a file already at the aside name";
    std::fs::write(aside(2), theirs).expect("leftover");
    std::fs::write(aside(4), theirs).expect("leftover");
    let untouched = || {
        for n in [2, 4] {
            assert!(std::fs::read(aside(n)).expect("their file") == theirs, "f_{n:02}.png.previous untouched");
        }
    };
    let r = export_to(&png_sequence(), &pattern, &mut |p| p.done < 6);
    assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
    earlier_sequence_intact(&frame, has);
    untouched();
    no_partials(&dir);
    let r = export_to(&png_sequence(), &pattern, &mut |_| true).expect("export");
    assert!(r.bytes > 0);
    for n in 0..48 {
        let b = std::fs::read(frame(n)).expect("the new frame");
        assert!(b.starts_with(b"\x89PNG"), "frame {n} is the new render's");
    }
    untouched();
    std::fs::remove_file(aside(2)).expect("remove theirs");
    std::fs::remove_file(aside(4)).expect("remove theirs");
    no_staging_files(&dir);
}
