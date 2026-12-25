//! `perf`'s import workloads: files dropped on the app, timed until they are in
//! the Project panel and the selected one's thumbnail shows.
//!
//! Each run starts the real app headless ([`sim::harness`]) on an empty project with the Project
//! panel shown, then imports the workload's files as a drop on the window does
//! (`file.import` through `menus::invoke`, `drag` and `background` on) and steps the UI at the
//! fake display's rate until the import's job has applied and the Project panel has drawn the
//! first selected item's thumbnail. Measured: the `file.import` call itself (the drop's frame
//! does it on the UI thread), the job's own time, the frame that adds the items, the time to the
//! items and to the thumbnail, every UI frame meanwhile, and what the media layer read
//! ([`effectcraft_media::io_counts`], per imported file). Then each file is probed alone, one
//! after another, on this thread (`import_probe_ms`, its share of the time to the items, and the
//! reads of one probe).
//!
//! The media are generated once into `regression\media\perf_import-*` (the folder names carry
//! [`IMPORT_MEDIA_VERSION`]); `import-user` imports the files `EFFECTCRAFT_PERF_IMPORT` names
//! (`;`-separated, read in place, never copied).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::ItemId;
use serde_json::{Value, json};

use super::workloads::{Ctx, take, texture, voices};
use super::{Args, sim};

/// Bumped when the generated import media change.
pub const IMPORT_MEDIA_VERSION: u32 = 1;
/// The environment variable `import-user` reads its files from.
pub const USER_FILES_VAR: &str = "EFFECTCRAFT_PERF_IMPORT";
/// How long the import may take to land, and then its thumbnail.
const ITEMS_TIMEOUT: f64 = 600.0;
const THUMB_TIMEOUT: f64 = 120.0;
/// The long movie: two hours of a small picture with sound.
const LONG_SECONDS: f64 = 7200.0;
const LONG_FPS: u32 = 5;
const STILLS: usize = 50;

/// The files a workload imports.
pub type Files = fn(&Ctx) -> Result<Vec<PathBuf>, String>;

/// What an import workload measures.
#[derive(Clone, Copy)]
pub enum Measure {
    /// The files dropped on the app ([`run_once`]).
    Drop(Files),
    /// The Media Browser opened on the files' folder until their thumbnails settle ([`run_browse`]).
    Browse(Files),
}

/// The metrics of one run and its notes.
pub type Run = (BTreeMap<&'static str, Option<f64>>, Vec<String>);

impl Measure {
    pub fn run(&self, ctx: &Ctx, a: &Args, adapter: Option<&str>) -> Result<Run, String> {
        match self {
            Measure::Drop(files) => run_once(&files(ctx)?, ctx, a, adapter),
            Measure::Browse(files) => run_browse(&files(ctx)?, ctx, a, adapter),
        }
    }
}

fn ex(s: &mut effectcraft_engine::Session, cmd: &str, params: Value) -> Result<Value, String> {
    s.execute(cmd, params).map_err(|e| format!("{cmd}: {e}"))
}

fn id(v: &Value, ptr: &str) -> Result<u64, String> {
    v.pointer(ptr).and_then(Value::as_u64).ok_or_else(|| format!("no id at {ptr} in {v}"))
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// `dir` when its `done` file exists, else made by `make` in a temporary folder beside it and
/// moved into place (an interrupted run never leaves a half-made folder).
pub(crate) fn cached(dir: &Path, done: &str, make: impl FnOnce(&Path) -> Result<(), String>) -> Result<PathBuf, String> {
    if dir.join(done).is_file() {
        return Ok(dir.to_path_buf());
    }
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    make(&tmp)?;
    let _ = std::fs::remove_dir_all(dir);
    if let Err(e) = std::fs::rename(&tmp, dir) {
        let _ = std::fs::remove_dir_all(&tmp);
        if !dir.join(done).is_file() {
            return Err(format!("{}: {e}", dir.display()));
        }
    }
    Ok(dir.to_path_buf())
}

/// Export comp `c` of `s` to `out` (`format`, the software encoder) and check it finished.
pub(crate) fn export(s: &mut effectcraft_engine::Session, c: u64, format: &str, out: &Path) -> Result<(), String> {
    ex(s, "renderQueue.add", json!({"comp": c, "format": format, "encoder": "software", "output": path_str(out)}))?;
    let r = ex(s, "renderQueue.render", json!({"wait": true}))?;
    let status = r.pointer("/items/0/status").and_then(Value::as_str).unwrap_or("");
    if status != "Done" || !out.is_file() {
        return Err(format!("the {format} export didn't finish: {r}"));
    }
    Ok(())
}

/// A 2 s 4K HEVC movie (software encoder, no sound) of the perf texture, slowly zoomed.
pub fn hevc_4k(media: &Path) -> Result<PathBuf, String> {
    let dir = media.join(format!("perf_import-hevc4k-v{IMPORT_MEDIA_VERSION}"));
    let dir = cached(&dir, "take.mp4", |tmp| {
        eprintln!("perf: generating the 4K HEVC movie (once) in {}", tmp.display());
        let (w, h) = (3840u32, 2160u32);
        let tex = tmp.join("texture.png");
        texture(w, h).save(&tex).map_err(|e| format!("{}: {e}", tex.display()))?;
        let mut s = crate::session::cpu_session(tmp)?;
        let c = id(&ex(&mut s, "comp.new", json!({"name": "HEVC", "width": w, "height": h, "frameRate": 30, "duration": 2.0}))?, "/comp")?;
        let ti = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&tex)]}))?, "/items/0")?;
        let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": ti}))?, "/layer")?;
        for (t, sc) in [(0.0, 105.0), (2.0, 115.0)] {
            ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/scale", "time": t, "value": [sc, sc]}))?;
        }
        export(&mut s, c, "hevc", &tmp.join("take.mp4"))?;
        let _ = std::fs::remove_file(&tex);
        Ok(())
    })?;
    Ok(dir.join("take.mp4"))
}

/// A two-hour H.264 movie (128 × 72, 5 fps) with AAC sound: a long file's sample tables.
pub fn long_movie(media: &Path) -> Result<PathBuf, String> {
    let dir = media.join(format!("perf_import-long-v{IMPORT_MEDIA_VERSION}"));
    let dir = cached(&dir, "long.mp4", |tmp| {
        eprintln!("perf: generating the two-hour movie (once; a few minutes) in {}", tmp.display());
        let [wav, ..] = voices(media)?;
        let mut s = crate::session::cpu_session(tmp)?;
        let c = id(&ex(&mut s, "comp.new", json!({"name": "Long", "width": 128, "height": 72, "frameRate": LONG_FPS, "duration": LONG_SECONDS}))?, "/comp")?;
        let l = id(&ex(&mut s, "layer.newSolid", json!({"comp": c, "color": "#405060"}))?, "/layer")?;
        ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/rotation", "time": 0.0, "value": 0.0}))?;
        ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/rotation", "time": LONG_SECONDS, "value": 3600.0}))?;
        let wi = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&wav)]}))?, "/items/0")?;
        let loops = (LONG_SECONDS / super::workloads::TAKE_SECONDS).ceil();
        ex(&mut s, "file.interpretFootage", json!({"item": wi, "loop": loops}))?;
        ex(&mut s, "layer.addItem", json!({"comp": c, "item": wi}))?;
        export(&mut s, c, "h264", &tmp.join("long.mp4"))
    })?;
    Ok(dir.join("long.mp4"))
}

/// The file name of still `k`: letters only, so the stills never group as an image sequence
/// (numbered stills ask how to import them).
fn still_name(k: usize) -> String {
    let a = |n: usize| char::from(b'a' + (n % 26) as u8);
    format!("still-{}{}.png", a(k / 26), a(k))
}

/// [`STILLS`] 1080p PNG stills (the perf texture) in their own folder; the folder's path.
pub fn stills_dir(media: &Path) -> Result<PathBuf, String> {
    let dir = media.join(format!("perf_import-stills-v{IMPORT_MEDIA_VERSION}"));
    let last = still_name(STILLS - 1);
    cached(&dir, &last, |tmp| {
        let first = tmp.join(still_name(0));
        texture(1920, 1080).save(&first).map_err(|e| format!("{}: {e}", first.display()))?;
        for k in 1..STILLS {
            let p = tmp.join(still_name(k));
            std::fs::copy(&first, &p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        Ok(())
    })
}

fn stills(media: &Path, n: usize) -> Result<Vec<PathBuf>, String> {
    let dir = stills_dir(media)?;
    Ok((0..n.min(STILLS)).map(|k| dir.join(still_name(k))).collect())
}

/// `n` copies of `src` under their own names (a different path is a different item).
pub(crate) fn copies(media: &Path, src: &Path, tag: &str, n: usize) -> Result<Vec<PathBuf>, String> {
    let dir = media.join(format!("perf_import-copies-{tag}-v{IMPORT_MEDIA_VERSION}"));
    let ext = src.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
    let name = |k: usize| format!("{tag}-{k:02}.{ext}");
    let dir = cached(&dir, &name(n), |tmp| {
        for k in 1..=n {
            let p = tmp.join(name(k));
            std::fs::copy(src, &p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        Ok(())
    })?;
    Ok((1..=n).map(|k| dir.join(name(k))).collect())
}

// ---------------------------------------------------------------- the workloads' files

pub fn files_1080(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    Ok(vec![take(&ctx.media, 1920, 1080)?])
}

pub fn files_hevc(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    Ok(vec![hevc_4k(&ctx.media)?])
}

pub fn files_long(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    Ok(vec![long_movie(&ctx.media)?])
}

pub fn files_stills(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    stills(&ctx.media, STILLS)
}

pub fn files_folder(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    Ok(vec![stills_dir(&ctx.media)?])
}

/// Twenty files of every kind: 12 1080p H.264 takes, 2 4K HEVC movies, the long movie, 4
/// stills and a WAV.
pub fn files_20(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    let take = take(&ctx.media, 1920, 1080)?;
    let mut v = copies(&ctx.media, &take, "take1080", 12)?;
    v.extend(copies(&ctx.media, &hevc_4k(&ctx.media)?, "hevc4k", 2)?);
    v.push(long_movie(&ctx.media)?);
    v.extend(stills(&ctx.media, 4)?);
    v.push(voices(&ctx.media)?[0].clone());
    Ok(v)
}

/// The files [`USER_FILES_VAR`] names.
pub fn files_user(_ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    let v = std::env::var(USER_FILES_VAR).map_err(|_| format!("import-user: set {USER_FILES_VAR} to the files to import (`;`-separated)"))?;
    let files: Vec<PathBuf> = v.split(';').map(str::trim).filter(|p| !p.is_empty()).map(PathBuf::from).collect();
    if files.is_empty() {
        return Err(format!("import-user: {USER_FILES_VAR} names no file"));
    }
    if let Some(missing) = files.iter().find(|p| !p.exists()) {
        return Err(format!("import-user: {} doesn't exist", missing.display()));
    }
    Ok(files)
}

// ---------------------------------------------------------------- one run

/// The per-file averages of `io` over `files` files, as metrics named `<prefix>_<what>`.
fn per_file(m: &mut BTreeMap<&'static str, Option<f64>>, names: [&'static str; 4], io: effectcraft_media::IoCounts, files: usize) {
    let n = files.max(1) as f64;
    for (name, v) in names.into_iter().zip([io.opens, io.indexes, io.header_parses, io.track_scans]) {
        m.insert(name, Some(v as f64 / n));
    }
}

/// One import of `files` and its metrics.
pub fn run_once(files: &[PathBuf], ctx: &Ctx, a: &Args, adapter: Option<&str>) -> Result<Run, String> {
    let session = crate::session::cpu_session(&ctx.run_dir)?;
    effectcraft_media::set_hardware_decode(ctx.gpu);
    let clock = sim::Clock::start();
    let log = Arc::new(Mutex::new(sim::DeviceLog::default()));
    let mut h = sim::harness(session, adapter.map(str::to_string), log, clock);
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::Project);
    let interval = 1.0 / a.display_hz;
    // The empty project settles (the first frames lay out the window).
    for _ in 0..30 {
        sim::step(&mut h, clock);
        clock.wait_until(clock.now() + interval);
    }
    let mut notes = vec![];
    let jobs_before = h.state().session.job_log.len();
    let io_before = effectcraft_media::io_counts();
    let paths: Vec<String> = files.iter().map(|p| path_str(p)).collect();
    let import_as = h.state().session.prefs.drag_import_as().to_string();
    let params = json!({"paths": paths, "drag": true, "addToComp": false, "background": true, "importAs": import_as});
    let ectx = h.ctx.clone();
    let t0 = clock.now();
    let r = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ectx, "file.import", params)?;
    let cmd_ms = (clock.now() - t0) * 1000.0;
    if r.get("dialog").is_some() {
        return Err(format!("the import opened a dialog: {r}"));
    }
    // The drop's frame: the call, then the rest of that frame.
    let mut frames = vec![cmd_ms + sim::step(&mut h, clock)];
    let (mut items_ms, mut apply_ms, mut job_ms, mut thumb_ms) = (None, None, None, None);
    let mut first: Option<ItemId> = None;
    let mut next = clock.now() + interval;
    loop {
        let now = clock.now();
        if items_ms.is_none() && now - t0 > ITEMS_TIMEOUT {
            return Err(format!("the import didn't land within {ITEMS_TIMEOUT:.0} s"));
        }
        if items_ms.is_some_and(|i: f64| now - t0 - i / 1000.0 > THUMB_TIMEOUT) {
            notes.push(format!("the selected item's thumbnail didn't show within {THUMB_TIMEOUT:.0} s of the items"));
            break;
        }
        clock.wait_until(next);
        let ms = sim::step(&mut h, clock);
        h.state_mut().dialog = None;
        frames.push(ms);
        next = (next + interval).max(clock.now());
        let app = h.state();
        if items_ms.is_none()
            && let Some(rec) = app.session.job_log.iter().skip(jobs_before).find(|j| j.kind == "import")
        {
            if rec.status != "done" {
                return Err(format!("the import {}: {}", rec.status, rec.message));
            }
            items_ms = Some((clock.now() - t0) * 1000.0);
            apply_ms = Some(ms);
            job_ms = Some(rec.seconds * 1000.0);
            let errors = rec.result.get("errors").and_then(Value::as_array).map_or(0, Vec::len);
            if errors > 0 {
                notes.push(format!("{errors} file(s) didn't import: {}", rec.result["errors"]));
            }
            first = app.session.state.project_selection.first().copied();
            if first.is_none() {
                notes.push("nothing was selected after the import (no thumbnail to wait for)".into());
                break;
            }
        }
        if let Some(item) = first {
            let thumb_kind = app.session.project.item(item).is_some_and(|it| match &it.kind {
                effectcraft_engine::project::ItemKind::Footage(f) => f.has_video,
                effectcraft_engine::project::ItemKind::Comp(_) => true,
                _ => false,
            });
            if !thumb_kind {
                notes.push("the first selected item has no picture (no thumbnail to wait for)".into());
                break;
            }
            if effectcraft_ui_egui::panels::project::thumbnail_shown(&h.ctx, item) {
                thumb_ms = Some((clock.now() - t0) * 1000.0);
                break;
            }
        }
    }
    let io = effectcraft_media::io_counts().since(io_before);
    // The leftover work (a thumbnail, a waveform) doesn't run into the probes below.
    sim::drain(&mut h, clock, 30.0);
    drop(h);
    let mut m = BTreeMap::new();
    let display_ms = interval * 1000.0;
    let hitches = frames.iter().filter(|f| **f > display_ms).count() as f64;
    m.insert("import_cmd_ms", Some(cmd_ms));
    m.insert("import_items_ms", items_ms);
    m.insert("import_job_ms", job_ms);
    m.insert("import_apply_ms", apply_ms);
    m.insert("import_thumb_ms", thumb_ms);
    m.insert("import_ui_max_ms", frames.iter().copied().reduce(f64::max));
    m.insert("import_ui_p99_ms", super::metrics::quantile(&frames, 0.99));
    m.insert("import_ui_hitches", Some(hitches));
    // `--ui-check` fails a run on any (`perf::run`).
    m.insert("ui_slow_frames", Some(hitches));
    if a.ui_check {
        for (k, f) in frames.iter().enumerate().filter(|(_, f)| **f > display_ms) {
            notes.push(format!("ui-check: import frame {k}: {f:.1} ms"));
        }
    }
    per_file(&mut m, ["import_opens", "import_indexes", "import_header_parses", "import_track_scans"], io, files.len());
    // Each file probed alone, one after another, on this thread.
    let (mut probe_s, mut probe_io) = (0.0, effectcraft_media::IoCounts::default());
    let mut probed = 0usize;
    for f in files.iter().filter(|f| f.is_file()) {
        let before = effectcraft_media::thread_io_counts();
        let t = std::time::Instant::now();
        let r = effectcraft_media::probe(f);
        probe_s += t.elapsed().as_secs_f64();
        let d = effectcraft_media::thread_io_counts().since(before);
        probe_io = effectcraft_media::IoCounts {
            opens: probe_io.opens + d.opens,
            indexes: probe_io.indexes + d.indexes,
            header_parses: probe_io.header_parses + d.header_parses,
            track_scans: probe_io.track_scans + d.track_scans,
        };
        probed += 1;
        if let Err(e) = r {
            notes.push(format!("probe {}: {e}", f.display()));
        }
    }
    if probed > 0 {
        m.insert("import_probe_ms", Some(probe_s * 1000.0));
        m.insert("import_probe_pct", items_ms.map(|i| probe_s * 1000.0 * 100.0 / i.max(1e-9)));
        per_file(&mut m, ["probe_opens", "probe_indexes", "probe_header_parses", "probe_track_scans"], probe_io, probed);
    }
    Ok((m, notes))
}

/// The folder of 12 1080p takes ([`files_20`]'s), for the Media Browser.
pub fn files_browse_1080(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    copies(&ctx.media, &take(&ctx.media, 1920, 1080)?, "take1080", 12)
}

/// The folder of 2 4K HEVC movies ([`files_20`]'s), for the Media Browser.
pub fn files_browse_hevc(ctx: &Ctx) -> Result<Vec<PathBuf>, String> {
    copies(&ctx.media, &hevc_4k(&ctx.media)?, "hevc4k", 2)
}

/// How long the Media Browser's thumbnails may take, and the quiet time after the last one that
/// ends a run whose tiles aren't all in view.
const BROWSE_TIMEOUT: f64 = 120.0;
const BROWSE_QUIET: f64 = 3.0;

/// The Media Browser opened on the folder of `files` (all in one folder), the UI stepped at the
/// display's rate until every file's thumbnail has settled (or none more for [`BROWSE_QUIET`] s:
/// the tiles out of view never ask for theirs).
pub fn run_browse(files: &[PathBuf], ctx: &Ctx, a: &Args, adapter: Option<&str>) -> Result<Run, String> {
    let dir = files.first().and_then(|f| f.parent()).ok_or("browse: no files")?.to_path_buf();
    let session = crate::session::cpu_session(&ctx.run_dir)?;
    effectcraft_media::set_hardware_decode(ctx.gpu);
    let clock = sim::Clock::start();
    let log = Arc::new(Mutex::new(sim::DeviceLog::default()));
    let mut h = sim::harness(session, adapter.map(str::to_string), log, clock);
    h.state_mut().show_page(effectcraft_ui_egui::dock::Page::MediaBrowser);
    let interval = 1.0 / a.display_hz;
    for _ in 0..30 {
        sim::step(&mut h, clock);
        clock.wait_until(clock.now() + interval);
    }
    let io_before = effectcraft_media::io_counts();
    let t0 = clock.now();
    ex(&mut h.state_mut().session, "mediaBrowser.go", json!({"path": path_str(&dir), "importableOnly": true}))?;
    let paths: Vec<String> = files.iter().map(|p| path_str(p)).collect();
    let (mut frames, mut notes) = (vec![], vec![]);
    let (mut shown, mut last_at) = (0usize, t0);
    let mut next = clock.now();
    loop {
        clock.wait_until(next);
        frames.push(sim::step(&mut h, clock));
        next = (next + interval).max(clock.now());
        let now_shown = paths.iter().filter(|p| effectcraft_ui_egui::panels::media_panels::thumbnail_settled(&h.ctx, p)).count();
        let now = clock.now();
        if now_shown > shown {
            (shown, last_at) = (now_shown, now);
        }
        if shown == paths.len() {
            break;
        }
        if shown > 0 && now - last_at > BROWSE_QUIET {
            notes.push(format!("{shown} of {} thumbnails settled (the others out of view)", paths.len()));
            break;
        }
        if now - t0 > BROWSE_TIMEOUT {
            notes.push(format!("{shown} of {} thumbnails settled within {BROWSE_TIMEOUT:.0} s", paths.len()));
            break;
        }
    }
    let io = effectcraft_media::io_counts().since(io_before);
    sim::drain(&mut h, clock, 30.0);
    drop(h);
    let display_ms = interval * 1000.0;
    let hitches = frames.iter().filter(|f| **f > display_ms).count() as f64;
    let mut m = BTreeMap::new();
    m.insert("browse_thumbs", Some(shown as f64));
    m.insert("browse_thumbs_ms", (shown > 0).then_some((last_at - t0) * 1000.0));
    m.insert("browse_ui_max_ms", frames.iter().copied().reduce(f64::max));
    m.insert("browse_ui_p99_ms", super::metrics::quantile(&frames, 0.99));
    m.insert("browse_ui_hitches", Some(hitches));
    m.insert("ui_slow_frames", Some(hitches));
    if a.ui_check {
        for (k, f) in frames.iter().enumerate().filter(|(_, f)| **f > display_ms) {
            notes.push(format!("ui-check: browse frame {k}: {f:.1} ms"));
        }
    }
    per_file(&mut m, ["browse_opens", "browse_indexes", "browse_header_parses", "browse_track_scans"], io, shown);
    Ok((m, notes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_names_never_make_a_sequence_and_are_unique() {
        let names: Vec<String> = (0..STILLS).map(still_name).collect();
        assert!(names.iter().all(|n| !n.chars().any(|c| c.is_ascii_digit())), "{names:?}");
        let mut u = names.clone();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), STILLS);
    }

    #[test]
    fn the_user_files_come_from_the_variable_only() {
        // (the variable isn't set in tests unless the developer set it; an empty one names nothing)
        if std::env::var_os(USER_FILES_VAR).is_none() {
            let ctx = Ctx { media: PathBuf::new(), run_dir: PathBuf::new(), gpu: false };
            assert!(files_user(&ctx).is_err_and(|e| e.contains(USER_FILES_VAR)));
        }
    }
}
