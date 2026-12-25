//! An export's renders count against the in-flight frame budget
//! (`JobOptions::frame_budget`): under a low budget it renders fewer frames at once and writes
//! the same file.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{Crop, OutputFormat, OutputModule, RenderSettings, Resize, TimeSpan};
use effectcraft_export::{Job, JobOptions, can_share, export, export_many, set_feed_bytes, set_render_overlap, set_stream_workers};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::NoFootage;
use effectcraft_render::frame_budget::{FrameBudget, frame_bytes};
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 160;
const H: u32 = 96;
const FRAMES: u64 = 30;

fn out_dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/frame_budget");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// Solids that start at different frames, so a frame out of order would change the file.
fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    for (k, (start, color, width)) in [(3, [1.0, 0.0, 0.0], 120), (11, [0.0, 1.0, 0.0], 80), (19, [0.2, 0.4, 1.0], 40)].into_iter().enumerate() {
        let sid = p.add_item(&format!("Solid {k}"), Label::Red, None, ItemKind::Solid(Solid { color, width, height: H, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("Solid {k}"), LayerSource::Solid { item: sid }, (width, H), None);
        l.in_point = comp.frame_rate.tick_of(start);
        comp.layers.insert(0, l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn run(p: &Project, cid: ItemId, path: &Path, ledger: &'static FrameBudget) -> Vec<u8> {
    run_module(p, cid, &OutputModule::for_format(OutputFormat::H264), path, ledger)
}

fn run_module(p: &Project, cid: ItemId, om: &OutputModule, path: &Path, ledger: &'static FrameBudget) -> Vec<u8> {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path: &path_s,
        sink: None,
        options: JobOptions { frame_budget: Some(ledger), ..Default::default() },
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES);
    std::fs::read(&r.path).expect("read output")
}

#[test]
fn a_low_frame_budget_renders_fewer_frames_at_once_and_the_same_file() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (p, cid) = project();
    let frame = frame_bytes(W, H, 1.0);
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let low: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame * 3 / 2)));
    let below: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame / 2)));
    let want = run(&p, cid, &dir.join("roomy.mp4"), roomy);
    let got = run(&p, cid, &dir.join("low.mp4"), low);
    let one = run(&p, cid, &dir.join("below.mp4"), below);
    set_stream_workers(0);
    assert!(got == want && one == want, "the same file under any budget");
    // The peaks now hold the frames waiting for the encoder too.
    assert!(low.peak() >= frame && low.peak() <= frame * 3 / 2, "1.5 frames of budget: one render at a time ({})", low.peak());
    let converted = u64::from(W * H) * 4;
    assert!(below.peak() >= frame && below.peak() <= frame + converted, "below one frame: the floor, one render beside the encoder ({})", below.peak());
    assert_eq!((roomy.admitted(), low.admitted(), below.admitted()), (0, 0, 0), "every render's bytes went back");
}

/// A precomp renders into a canvas of its own size (checked: `comp_frame_cpu` at
/// the nested comp's size), so a frame of a small comp nesting a big one is charged for the big
/// one: at 2.5 of those, at most two at once, and the same file.
#[test]
fn a_precomp_larger_than_its_comp_is_charged_at_its_own_size() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (mut p, nested) = project();
    let mut top = Comp::new(W / 2, H / 2, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    let l = build::layer(&mut p, &top, "Nested", LayerSource::Comp { item: nested }, (W, H), None);
    top.layers.push(l);
    let cid = p.add_item("Top", Label::Sandstone, None, ItemKind::Comp(top.into()));
    let big = frame_bytes(W, H, 1.0);
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let low: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(big * 5 / 2)));
    // Below one of them, the floor's single render shows the charge: eight
    // renders charged for the comp also reach `big`, so the room above can't tell.
    let below: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(big / 2)));
    let want = run(&p, cid, &dir.join("roomy.mp4"), roomy);
    let got = run(&p, cid, &dir.join("low.mp4"), low);
    let one = run(&p, cid, &dir.join("below.mp4"), below);
    set_stream_workers(0);
    assert!(got == want && one == want, "the same file under any budget");
    assert!(below.peak() >= big, "charged for the precomp, not the comp ({} of {big})", below.peak());
    assert!(low.peak() <= big * 5 / 2, "at most two at once ({} of {big})", low.peak());
}

/// The batch path (`set_render_overlap(false)`) holds a permit for each render, so
/// a preview started during the export sees the room they use: they held none, `peak` stayed at
/// the preview's own bytes. Under the cap, beside a preview, nothing waits and the file is the
/// same.
#[test]
fn the_batch_path_holds_permits_while_it_renders() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (p, cid) = project();
    let frame = frame_bytes(W, H, 1.0);
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let want = run(&p, cid, &dir.join("stream.mp4"), roomy);
    set_stream_workers(0);
    set_render_overlap(false);
    let batch: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let got = run(&p, cid, &dir.join("batch.mp4"), batch);
    let tight: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame * 2)));
    let preview = tight.try_admit(frame * 2, 0).expect("the preview's frames");
    let beside = run(&p, cid, &dir.join("beside.mp4"), tight);
    set_render_overlap(true);
    assert!(got == want && beside == want, "the same file on the batch path");
    assert!(batch.peak() >= frame, "the renders were admitted ({} of {frame})", batch.peak());
    assert_eq!(batch.admitted(), 0, "every render's bytes went back");
    assert_eq!(tight.peak(), frame * 3, "the preview's and one render, its cap");
    assert_eq!(tight.admitted(), frame * 2, "only the preview's bytes are left");
    drop(preview);
}

/// An Output Module that resizes up holds a canvas and converted pixels of
/// the output's size: charged for the comp, an 8K output of a 1080p comp committed 8K memory per
/// frame on a budget that counted 1080p. Below one of the output's frames, the floor's single render
/// shows the charge.
#[test]
fn an_output_resized_up_is_charged_at_the_output_size() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (p, cid) = project();
    let om = OutputModule {
        resize: Resize { enabled: true, width: W * 2, height: H * 2, lock_aspect: false, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::H264)
    };
    let big = frame_bytes(W * 2, H * 2, 1.0);
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let below: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(big / 2)));
    let want = run_module(&p, cid, &om, &dir.join("roomy.mp4"), roomy);
    let got = run_module(&p, cid, &om, &dir.join("below.mp4"), below);
    set_stream_workers(0);
    assert!(got == want, "the same file under any budget");
    let converted = u64::from(W * H) * 4 * 4;
    assert!(below.peak() >= big && below.peak() <= big + converted, "charged for the output, not the comp ({} of {big})", below.peak());
    assert_eq!(below.admitted(), 0);
}

/// A shared render below one frame of budget, with a feed that holds one
/// frame: the render's frame at the feed waits for the modules while its permit is held, and
/// nothing wedges. The same files, at most one render beside the frame at the feed, and every
/// byte back.
#[test]
fn a_shared_render_under_a_tiny_budget_finishes_with_the_same_files() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    set_feed_bytes(1);
    let dir = out_dir();
    let (p, cid) = project();
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let modules = [OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::ProRes)];
    let frame = frame_bytes(W, H, 1.0);
    let many = |name: &str, ledger: &'static FrameBudget| -> Vec<Vec<u8>> {
        let paths: Vec<String> = ["mp4", "mov"].iter().map(|e| dir.join(format!("{name}.{e}")).to_string_lossy().to_string()).collect();
        let jobs: Vec<Job> = modules
            .iter()
            .zip(&paths)
            .map(|(om, path)| Job {
                project: &p,
                footage: &NoFootage,
                expr: None,
                accel: None,
                comp: cid,
                settings: &s,
                output: om,
                path,
                sink: None,
                options: JobOptions { frame_budget: Some(ledger), ..Default::default() },
                nested_switches: true,
            })
            .collect();
        assert!(can_share(&jobs));
        export_many(&jobs, &mut |_| true).into_iter().map(|r| std::fs::read(r.expect("module").path).expect("read output")).collect()
    };
    let roomy: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(u64::MAX / 2)));
    let tiny: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(frame / 2)));
    let want = many("roomy", roomy);
    let got = many("tiny", tiny);
    set_feed_bytes(0);
    set_stream_workers(0);
    assert!(got == want, "the same files under any budget");
    // Below the floors the render and the modules go in lock step: the next
    // render only once the frame has left the feed, so never a render beside a frame. The most is
    // the render, or the frame in the feed beside each module's copy and pixels (H.264 8-bit: a
    // quarter of a canvas, ProRes 16-bit: half).
    let canvas = u64::from(W * H) * 16;
    let most = frame.max(canvas + (canvas + canvas / 4) + (canvas + canvas / 2));
    assert!(tiny.peak() >= frame && tiny.peak() <= most, "lock step ({} of {frame}, at most {most})", tiny.peak());
    assert_eq!((roomy.admitted(), tiny.admitted()), (0, 0), "every frame's bytes went back");
}

/// `modules` through one render, on a thread of its own: a wedge fails here instead
/// of hanging the gate. Each module's file, if it finished. `progress` answers as `export_many`'s
/// callback does.
fn shared_run(
    modules: &[OutputModule],
    dir: &Path,
    name: &str,
    ledger: &'static FrameBudget,
    progress: fn(&effectcraft_export::Progress) -> bool,
) -> Vec<Option<Vec<u8>>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let (modules, name, dir) = (modules.to_vec(), name.to_string(), dir.to_path_buf());
    std::thread::spawn(move || {
        let (p, cid) = project();
        let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
        let paths: Vec<String> = (0..modules.len()).map(|i| dir.join(format!("{name}{i}.mp4")).to_string_lossy().to_string()).collect();
        let jobs: Vec<Job> = modules
            .iter()
            .zip(&paths)
            .map(|(om, path)| Job {
                project: &p,
                footage: &NoFootage,
                expr: None,
                accel: None,
                comp: cid,
                settings: &s,
                output: om,
                path,
                sink: None,
                options: JobOptions { frame_budget: Some(ledger), ..Default::default() },
                nested_switches: true,
            })
            .collect();
        assert!(can_share(&jobs));
        let files: Vec<_> =
            export_many(&jobs, &mut |pr| progress(pr)).into_iter().map(|r| r.ok().map(|r| std::fs::read(r.path).expect("read output"))).collect();
        drop(tx.send(files));
    });
    rx.recv_timeout(std::time::Duration::from_secs(120)).expect("the shared render finished (it wedged)")
}

/// A same-size module and one that resizes up.
fn same_and_up() -> [OutputModule; 2] {
    let up = OutputModule {
        resize: Resize { enabled: true, width: W * 2, height: H * 2, lock_aspect: false, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::H264)
    };
    [OutputModule::for_format(OutputFormat::H264), up]
}

fn leaked(limit: u64) -> &'static FrameBudget {
    Box::leak(Box::new(FrameBudget::new(limit)))
}

/// Two modules, one resizing up, beside a ledger of 2.5 output frames: the feed's
/// frames and the modules' are in the ledger, nothing passes it, and the files are the unlimited
/// run's.
#[test]
fn a_shared_render_with_a_module_resizing_up_stays_inside_the_budget() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let modules = same_and_up();
    let limit = frame_bytes(W * 2, H * 2, 1.0) * 5 / 2;
    let (roomy, low) = (leaked(u64::MAX / 2), leaked(limit));
    let want = shared_run(&modules, &dir, "roomy", roomy, |_| true);
    let got = shared_run(&modules, &dir, "low", low, |_| true);
    set_stream_workers(0);
    assert!(want.iter().all(Option::is_some) && got == want, "the same files under any budget");
    let canvas = u64::from(W * H) * 16;
    // Its copy, its 4 canvases of output and its converted pixels (1 canvas).
    assert!(low.peak() >= canvas * 6, "the module's frame is in the ledger ({} of {canvas})", low.peak());
    assert!(low.peak() <= limit, "inside the budget ({} of {limit})", low.peak());
    assert_eq!((roomy.admitted(), low.admitted()), (0, 0), "every frame's bytes went back");
}

/// A module's frame alone over the budget: no deadlock. It goes at its floor (it
/// wasn't charged at all: the render's floor was the peak), with the same files and every byte back.
#[test]
fn a_module_frame_over_the_budget_runs_at_its_floor() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let modules = same_and_up();
    let (roomy, below) = (leaked(u64::MAX / 2), leaked(frame_bytes(W * 2, H * 2, 1.0) / 2));
    let want = shared_run(&modules, &dir, "roomy", roomy, |_| true);
    let got = shared_run(&modules, &dir, "below", below, |_| true);
    set_stream_workers(0);
    assert!(want.iter().all(Option::is_some) && got == want, "the same files under any budget");
    let canvas = u64::from(W * H) * 16;
    assert!(below.peak() >= canvas * 6, "charged for the module's frame ({} of {canvas})", below.peak());
    // Lock step: the frame in the feed (1), the same-size module's copy and
    // pixels (1.25), the other's copy, output and pixels (1 + 4 + 1).
    assert!(below.peak() <= canvas * 33 / 4, "lock step ({} of {canvas})", below.peak());
    assert_eq!(below.admitted(), 0, "every frame's bytes went back");
}

/// The render's workers waiting for room leave when the progress callback cancels:
/// the stream joins them before it returns.
#[test]
fn a_shared_render_waiting_for_room_stops_on_a_cancel() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let tiny = leaked(1);
    let cancelled = shared_run(&same_and_up(), &dir, "cancel", tiny, |pr| pr.done < 2);
    set_stream_workers(0);
    assert!(cancelled.iter().all(Option::is_none), "every module cancelled");
    assert_eq!(tiny.admitted(), 0, "every frame's bytes went back");
}

/// A Crop that pads and a Resize that shrinks again: the padded frame between
/// the two is bigger than the comp and the output, and it is what the module's frame charges.
#[test]
fn a_module_frame_is_charged_for_the_padded_frame_before_its_resize() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (w, h) = (W as i32, H as i32);
    let padded = OutputModule {
        crop: Crop { enabled: true, top: -h, bottom: -h, left: -w, right: -w, ..Default::default() },
        resize: Resize { enabled: true, width: W, height: H, lock_aspect: false, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::H264)
    };
    let below = leaked(1);
    let got = shared_run(&[OutputModule::for_format(OutputFormat::H264), padded], &dir, "padded", below, |_| true);
    set_stream_workers(0);
    assert!(got.iter().all(Option::is_some));
    let canvas = u64::from(W * H) * 16;
    // Its copy, 9 canvases padded, `bicubic`'s 4 on the way down and its output, beside the frame in
    // the feed.
    assert!(below.peak() >= canvas * 16, "the padded frame is in the ledger ({} of {canvas})", below.peak());
    assert_eq!(below.admitted(), 0, "every frame's bytes went back");
}

/// The same padded Crop and shrinking Resize on a single export: `crop_resize` holds
/// the padded frame, bigger than the comp and the output, so a frame charges it. The converted
/// pixels are still the output's, and the file is the unlimited run's.
/// And it charges what is alive at once, not `FACTOR` padded frames (27
/// canvases here), which would cost such an export its workers.
#[test]
fn a_single_export_is_charged_for_the_padded_frame_before_its_resize() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (p, cid) = project();
    let (w, h) = (W as i32, H as i32);
    let om = OutputModule {
        crop: Crop { enabled: true, top: -h, bottom: -h, left: -w, right: -w, ..Default::default() },
        resize: Resize { enabled: true, width: W, height: H, lock_aspect: false, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::H264)
    };
    let roomy = leaked(u64::MAX / 2);
    let below = leaked(1);
    let want = run_module(&p, cid, &om, &dir.join("padded_roomy.mp4"), roomy);
    let got = run_module(&p, cid, &om, &dir.join("padded_below.mp4"), below);
    set_stream_workers(0);
    assert!(got == want, "the same file under any budget");
    let canvas = u64::from(W * H) * 16;
    // The rendered frame, 9 canvases padded, `bicubic`'s 4 on the way down, the output.
    let held = canvas * 15;
    let converted = u64::from(W * H) * 4;
    assert!(below.peak() >= held, "the padded frame is in the ledger ({} of {held})", below.peak());
    assert!(below.peak() <= held + converted, "one frame at the floor, its converted pixels the output's ({})", below.peak());
    assert_eq!(below.admitted(), 0, "every frame's bytes went back");
}

/// A padded Crop and a locked Resize: a frame is charged for the Resize that
/// `crop_resize` runs, the size `output_size` names, not one that takes the Crop's edges off again
/// (40x120 here, its `bicubic` frame 80x240).
#[test]
fn a_locked_resize_of_a_padded_crop_is_charged_at_the_size_it_writes() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    set_stream_workers(8);
    let dir = out_dir();
    let (p, cid) = project();
    let h = H as i32;
    let om = OutputModule {
        crop: Crop { enabled: true, top: -h, bottom: -h, ..Default::default() },
        resize: Resize { enabled: true, width: 40, height: 0, lock_aspect: true, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::H264)
    };
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    assert_eq!(om.output_size(p.comp(cid).unwrap(), &s), (40, 72));
    let below = leaked(1);
    run_module(&p, cid, &om, &dir.join("locked_below.mp4"), below);
    set_stream_workers(0);
    // The rendered frame, 160x288 padded, `bicubic`'s 80x144 on the way down, the output's 40x72.
    let held = u64::from(W * H + 160 * 288 + 80 * 144 + 40 * 72) * 16;
    // Converted pixels are charged at the rendered frame's size when the output is smaller (`top_bytes`).
    let converted = u64::from(W * H) * 4;
    assert!(below.peak() >= held && below.peak() <= held + converted, "the output's own Resize in the ledger ({} of {held})", below.peak());
    assert_eq!(below.admitted(), 0, "every frame's bytes went back");
}
