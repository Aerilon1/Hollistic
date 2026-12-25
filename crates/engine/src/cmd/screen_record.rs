//! Hollistic: File ▸ Record ▸ Screen… and Webcam…: the whole screen, one window or a
//! webcam, with the microphone and (screens and windows) the computer's own sound, recorded to
//! an MP4 in `Recordings` next to the project and placed on the timeline where recording
//! started, as one undo step. Mirrors Record Voice-Over (`voice_record`).
//!
//! The engine has no capture API: the desktop app registers one ([`cap::CaptureHost`], built on
//! `native/wincapture` and the export layer's movie writer in `effectcraft_host::recorder`) with
//! [`set_capture_host`]; tests register one per session with [`set_session_capture`]. The
//! microphone is Record Voice-Over's (`voice_record::set_mic_host`).
//!
//! - `record.sources`: the screens, windows and cameras, and whether the computer's sound can be
//!   recorded.
//! - `record.start`: starts one recording (and only one: a voice-over take blocks it too).
//! - `record.status`: the time, frames written and dropped, the microphone level, the phase.
//! - `record.stop` (imports and places the movie), `record.cancel` (deletes it).
//! - `record.hideApp`: leave Hollistic's own windows out of screen recordings (or show them).
//! - `record.screen` / `record.webcam`: the recorder dialog (frontend).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use effectcraft_project::{Comp, ItemId};
use effectcraft_render::LayerCache;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, comp_id, f_p, frontend, has_comp, str_p};
use crate::tracking::lock;
use crate::{EngineError, Result, Session, cmd, query};

pub const DIALOG_SCREEN: &str = "record.screen";
pub const DIALOG_WEBCAM: &str = "record.webcam";
/// The folder recordings go into, next to the project.
pub const FOLDER: &str = "Recordings";
/// Free space needed to start (a few minutes of 1080p).
const START_FREE: u64 = 512 << 20;
/// A recording stops when less than this is free.
const MIN_FREE: u64 = 128 << 20;

/// What a capture host provides (the desktop app's: `effectcraft_host::recorder`).
pub mod cap {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    pub use crate::cmd::voice_record::rec::{FreeSpace, MicHost};
    use serde_json::{Value, json};

    /// What is recorded.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        Screen,
        Window,
        Webcam,
    }

    impl Kind {
        pub fn parse(s: &str) -> Option<Kind> {
            match s {
                "screen" => Some(Kind::Screen),
                "window" => Some(Kind::Window),
                "webcam" | "camera" => Some(Kind::Webcam),
                _ => None,
            }
        }
        pub fn id(self) -> &'static str {
            match self {
                Kind::Screen => "screen",
                Kind::Window => "window",
                Kind::Webcam => "webcam",
            }
        }
    }

    /// A screen, window or camera.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Source {
        pub id: String,
        pub name: String,
        pub width: u32,
        pub height: u32,
        /// The main screen.
        pub primary: bool,
        /// Something to say next to it ("minimized: restore it to record").
        pub note: Option<String>,
    }

    impl Source {
        pub fn to_json(&self) -> Value {
            json!({"id": self.id, "name": self.name, "width": self.width, "height": self.height, "primary": self.primary, "note": self.note})
        }
    }

    /// Everything that can be recorded now.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Sources {
        pub screens: Vec<Source>,
        pub windows: Vec<Source>,
        pub cameras: Vec<Source>,
        /// The computer's own sound can be recorded.
        pub system_audio: bool,
        /// Why screens can't be recorded here (old Windows, not Windows).
        pub screen_error: Option<String>,
        /// Why cameras can't be listed.
        pub camera_error: Option<String>,
    }

    /// A recording to start.
    pub struct Request {
        pub kind: Kind,
        /// A [`Source::id`] ("": the main screen / the first camera).
        pub source: String,
        /// The MP4 to write.
        pub path: PathBuf,
        pub fps: u32,
        /// The tallest picture (0: the source's own size).
        pub max_height: u32,
        pub cursor: bool,
        /// Seconds before recording begins.
        pub count_in: f64,
        /// The microphone (its host and device name; "" the default), or none.
        pub mic: Option<(Arc<dyn MicHost>, String)>,
        pub system_audio: bool,
        pub free_space: Option<FreeSpace>,
        /// Stop when less than this is free.
        pub min_free: u64,
    }

    /// Where a recording is.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Status {
        /// `countIn`, `waiting` (no picture from the source yet), `recording`, `stopped` (on its
        /// own: stop to keep it).
        pub phase: &'static str,
        /// Seconds of count-in left.
        pub count_in: f64,
        pub seconds: f64,
        pub frames: u64,
        /// Frames left out because the encoder fell behind.
        pub dropped: u64,
        pub width: u32,
        pub height: u32,
        pub fps: u32,
        /// "NVENC" or "software".
        pub encoder: String,
        /// The microphone's level, 0 … 1 (recent peak).
        pub level: f32,
        pub mic: Option<String>,
        pub system_audio: bool,
        /// Why it stopped on its own.
        pub error: Option<String>,
        /// Things that went wrong without stopping it (the computer's sound stopped…).
        pub notes: Vec<String>,
    }

    impl Status {
        pub fn to_json(&self) -> Value {
            json!({
                "state": self.phase,
                "countIn": self.count_in,
                "seconds": self.seconds,
                "frames": self.frames,
                "dropped": self.dropped,
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "encoder": self.encoder,
                "level": self.level,
                "levelDb": if self.level > 0.0 { 20.0 * f64::from(self.level).log10() } else { -120.0 },
                "mic": self.mic,
                "systemAudio": self.system_audio,
                "error": self.error,
                "notes": self.notes,
            })
        }
    }

    /// A finished recording.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Finished {
        pub path: PathBuf,
        pub seconds: f64,
        pub frames: u64,
        pub dropped: u64,
        pub width: u32,
        pub height: u32,
        pub audio: bool,
        pub encoder: String,
        /// Why it stopped on its own, if it did.
        pub error: Option<String>,
        pub notes: Vec<String>,
    }

    /// A small picture of what is being recorded, for the dialog (RGBA).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Preview {
        pub width: u32,
        pub height: u32,
        pub rgba: Arc<Vec<u8>>,
        /// Changes with every new picture.
        pub serial: u64,
    }

    /// A recording in progress.
    pub trait Recording: Send {
        fn status(&self) -> Status;
        /// The newest small picture, if there is one.
        fn preview(&self) -> Option<Preview> {
            None
        }
        /// Stop and finish the file.
        fn stop(self: Box<Self>) -> Result<Finished, String>;
        /// Stop and delete the file; its path.
        fn cancel(self: Box<Self>) -> PathBuf;
    }

    /// The screens, windows, cameras and system sound a host can record.
    pub trait CaptureHost: Send + Sync {
        fn sources(&self) -> Sources;
        fn start(&self, req: Request) -> Result<Box<dyn Recording>, String>;
        /// Leave this app's windows out of screen recordings (`true`) or show them again.
        fn hide_own_windows(&self, hide: bool) -> usize {
            let _ = hide;
            0
        }
    }

    /// `Path::exists` for a finished file.
    pub fn exists(p: &Path) -> bool {
        p.is_file()
    }
}

use cap::{CaptureHost, Kind, Recording, Request};

fn session_key(s: &Session) -> usize {
    Arc::as_ptr(&s.layer_cache) as *const () as usize
}

static DEFAULT_HOST: Mutex<Option<Arc<dyn CaptureHost>>> = Mutex::new(None);
static SESSION_HOSTS: Mutex<BTreeMap<usize, (Weak<LayerCache>, Arc<dyn CaptureHost>)>> = Mutex::new(BTreeMap::new());

struct Running {
    rec: Box<dyn Recording>,
    kind: Kind,
    comp: ItemId,
    at: f64,
    note: Option<String>,
    owner: Weak<LayerCache>,
    epoch: u64,
}

static RUNNING: Mutex<BTreeMap<usize, Running>> = Mutex::new(BTreeMap::new());
static LAST: Mutex<BTreeMap<usize, (Weak<LayerCache>, Value)>> = Mutex::new(BTreeMap::new());

/// The app's capture (the desktop app registers `effectcraft_host::recorder::host()`).
pub fn set_capture_host(host: Arc<dyn CaptureHost>) {
    *lock(&DEFAULT_HOST) = Some(host);
}

/// A capture host for one session only (tests, demos).
pub fn set_session_capture(s: &Session, host: Arc<dyn CaptureHost>) {
    let mut m = lock(&SESSION_HOSTS);
    m.retain(|_, (w, _)| w.strong_count() > 0);
    m.insert(session_key(s), (Arc::downgrade(&s.layer_cache), host));
}

fn host(s: &Session) -> Option<Arc<dyn CaptureHost>> {
    lock(&SESSION_HOSTS).get(&session_key(s)).map(|(_, h)| h.clone()).or_else(|| lock(&DEFAULT_HOST).clone())
}

fn reap() {
    let dead: Vec<Running> = {
        let mut m = lock(&RUNNING);
        let keys: Vec<usize> = m.iter().filter(|(_, r)| r.owner.strong_count() == 0).map(|(k, _)| *k).collect();
        keys.into_iter().filter_map(|k| m.remove(&k)).collect()
    };
    for r in dead {
        let _ = r.rec.stop();
    }
}

/// Stop every recording and keep its file (the app is closing). The paths kept.
pub fn stop_all_and_keep() -> Vec<PathBuf> {
    let all: Vec<Running> = std::mem::take(&mut *lock(&RUNNING)).into_values().collect();
    all.into_iter().filter_map(|r| r.rec.stop().ok().map(|f| f.path)).collect()
}

/// Whether this session is recording the screen or a webcam.
pub fn recording(s: &Session) -> bool {
    lock(&RUNNING).contains_key(&session_key(s))
}

/// The recording's newest small picture (the dialog's preview).
pub fn preview(s: &Session) -> Option<cap::Preview> {
    lock(&RUNNING).get(&session_key(s)).and_then(|r| r.rec.preview())
}

/// Leave the app's windows out of screen recordings, or show them again (the dialog calls it
/// while a screen records, so windows opened meanwhile are covered too).
pub fn hide_app_windows(s: &Session, hide: bool) -> usize {
    host(s).map_or(0, |h| h.hide_own_windows(hide))
}

/// Where recordings go: `Recordings` next to the saved project, else in the app's data folder
/// (and a note saying so).
fn folder(s: &Session, p: &Value) -> Result<(PathBuf, Option<String>)> {
    if let Some(f) = str_p(p, "folder").filter(|f| !f.trim().is_empty()) {
        return Ok((PathBuf::from(f), None));
    }
    if let Some(dir) = s.path.as_deref().map(Path::new).and_then(Path::parent) {
        return Ok((dir.join(FOLDER), None));
    }
    let data = s.config.as_ref().and_then(|c| c.dir()).ok_or_else(|| bad("record.start", "save the project first: recordings are kept next to it"))?;
    let dir = data.join(FOLDER);
    let note = format!(
        "This project isn't saved yet, so the recording is kept in {}. Save the project to keep new recordings in a Recordings folder next to it.",
        dir.display()
    );
    Ok((dir, Some(note)))
}

/// Where the next recording goes, and the note for an unsaved project (the dialog shows it).
pub fn recording_folder(s: &Session) -> std::result::Result<(PathBuf, Option<String>), String> {
    folder(s, &Value::Null).map_err(|e| e.to_string())
}

/// `Screen recording N.mp4` / `Webcam recording N.mp4`, the first number not taken.
fn next_name(dir: &Path, kind: Kind) -> PathBuf {
    let stem = if kind == Kind::Webcam { "Webcam recording" } else { "Screen recording" };
    (1..100_000u32).map(|n| dir.join(format!("{stem} {n}.mp4"))).find(|p| !p.exists()).unwrap_or_else(|| dir.join(format!("{stem}.mp4")))
}

fn sources(s: &mut Session, _: &Value) -> Result<Value> {
    let Some(h) = host(s) else {
        return Ok(
            json!({"available": false, "screens": [], "windows": [], "cameras": [], "systemAudio": false, "error": "Recording needs the Hollistic desktop app."}),
        );
    };
    let src = h.sources();
    let list = |v: &[cap::Source]| v.iter().map(cap::Source::to_json).collect::<Vec<_>>();
    Ok(json!({
        "available": src.screen_error.is_none() || !src.cameras.is_empty(),
        "screens": list(&src.screens),
        "windows": list(&src.windows),
        "cameras": list(&src.cameras),
        "systemAudio": src.system_audio,
        "screenError": src.screen_error,
        "cameraError": src.camera_error,
        "error": if src.cameras.is_empty() { Some(src.camera_error.clone().unwrap_or_else(|| "No camera found. Plug one in (or switch it on), then press Refresh.".into())) } else { None },
    }))
}

fn start(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "record.start";
    reap();
    if recording(s) {
        return Err(bad(C, "a recording is already running: stop it first"));
    }
    if super::voice_record::recording(s) {
        return Err(bad(C, "a voice-over is recording: stop it first"));
    }
    let h = host(s).ok_or_else(|| bad(C, "recording needs the Hollistic desktop app"))?;
    let kind = match str_p(p, "kind") {
        None => Kind::Screen,
        Some(k) => Kind::parse(k).ok_or_else(|| bad(C, "kind: screen | window | webcam"))?,
    };
    let source = str_p(p, "source").unwrap_or("").to_string();
    if kind == Kind::Window && source.trim().is_empty() {
        return Err(bad(C, "source: pick the window to record (an id from record.sources)"));
    }
    let cid = comp_id(s, p)?;
    let at = match f_p(p, "time") {
        Some(t) if t.is_finite() && t >= 0.0 => t,
        Some(_) => return Err(bad(C, "time: seconds from the start, 0 or more")),
        None => s.time_of(cid).seconds().max(0.0),
    };
    let fps = match p.get("fps") {
        None | Some(Value::Null) => 30,
        Some(v) => match v.as_u64() {
            Some(f @ 10..=60) => f as u32,
            _ => return Err(bad(C, "fps: 10 to 60 frames a second")),
        },
    };
    let max_height = match p.get("maxHeight") {
        None | Some(Value::Null) => 1080,
        Some(v) => match v.as_u64() {
            Some(0) => 0,
            Some(m @ 240..=4320) => m as u32,
            _ => return Err(bad(C, "maxHeight: 240 to 4320 pixels, or 0 for the source's own size")),
        },
    };
    let count_in = f_p(p, "countIn").unwrap_or(0.0);
    if !count_in.is_finite() || !(0.0..=10.0).contains(&count_in) {
        return Err(bad(C, "countIn: seconds of count-down, 0 to 10"));
    }
    let mic = if b_p(p, "mic").unwrap_or(true) {
        let mh = super::voice_record::mic_host(s);
        match mh {
            Some(m) => Some((m, str_p(p, "device").unwrap_or("").to_string())),
            None => return Err(bad(C, "no microphone is available here: turn the microphone off to record without sound")),
        }
    } else {
        None
    };
    let system_audio = b_p(p, "systemAudio").unwrap_or(false) && kind != Kind::Webcam;
    let (dir, note) = folder(s, p)?;
    std::fs::create_dir_all(&dir).map_err(|e| bad(C, format!("can't create the folder {}: {e}", dir.display())))?;
    let free: cap::FreeSpace = Arc::new(|path: &Path| {
        effectcraft_cachestore::space::refresh();
        effectcraft_cachestore::space::volume_space(path).map(|v| v.free)
    });
    if let Some(f) = free(&dir)
        && f < START_FREE
    {
        return Err(bad(
            C,
            format!(
                "there isn't enough free space on {} to record ({} MB free): free some space, or save the project on another drive",
                effectcraft_cachestore::space::volume_label(&dir),
                f >> 20
            ),
        ));
    }
    let path = next_name(&dir, kind);
    let req = Request {
        kind,
        source,
        path: path.clone(),
        fps,
        max_height,
        cursor: b_p(p, "cursor").unwrap_or(true),
        count_in,
        mic,
        system_audio,
        free_space: Some(free),
        min_free: MIN_FREE,
    };
    let rec = h.start(req).map_err(|e| bad(C, e))?;
    let st = rec.status();
    let out = json!({
        "path": path.to_string_lossy(),
        "folder": dir.to_string_lossy(),
        "kind": kind.id(),
        "width": st.width,
        "height": st.height,
        "fps": st.fps,
        "encoder": st.encoder,
        "mic": st.mic,
        "systemAudio": st.system_audio,
        "comp": cid.0,
        "time": at,
        "countIn": count_in,
        "note": note,
    });
    lock(&LAST).remove(&session_key(s));
    lock(&RUNNING).insert(session_key(s), Running { rec, kind, comp: cid, at, note, owner: Arc::downgrade(&s.layer_cache), epoch: s.script_ui.project_epoch });
    Ok(out)
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    reap();
    if let Some(r) = lock(&RUNNING).get(&session_key(s)) {
        let mut v = r.rec.status().to_json();
        v["kind"] = json!(r.kind.id());
        v["comp"] = json!(r.comp.0);
        v["time"] = json!(r.at);
        v["note"] = json!(r.note);
        return Ok(v);
    }
    let last = lock(&LAST).get(&session_key(s)).map(|(_, v)| v.clone());
    Ok(json!({"state": "idle", "last": last}))
}

fn cancel(s: &mut Session, _: &Value) -> Result<Value> {
    let r = lock(&RUNNING).remove(&session_key(s)).ok_or_else(|| bad("record.cancel", "nothing is recording"))?;
    let path = r.rec.cancel();
    Ok(json!({"cancelled": true, "deleted": path.to_string_lossy()}))
}

/// The lowest track of the kind with nothing over `[from, to)` that isn't locked or switched off.
fn free_lane(c: &Comp, audio: bool, from: Tick, to: Tick) -> u16 {
    let on = |m: &effectcraft_project::edit_sequence::ClipMeta| if audio { m.audio } else { m.video };
    let busy = |lane: u16| c.layers.iter().any(|o| o.in_point < to && from < o.out_point && o.clip.as_ref().is_some_and(|m| on(m) == Some(lane)));
    let closed = |lane: u16| {
        c.edit
            .as_ref()
            .and_then(|e| if audio { e.audio_tracks.get(usize::from(lane)) } else { e.video_tracks.get(usize::from(lane)) })
            .is_some_and(|t| t.locked || t.off)
    };
    (0..64u16).find(|l| !busy(*l) && !closed(*l)).unwrap_or(64)
}

fn id_in(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(|x| x.as_u64().or_else(|| x.as_array().and_then(|a| a.first()).and_then(Value::as_u64)))
}

/// Import the movie and put it at `at` on comp `cid`, on free tracks: one undo step.
fn place(s: &mut Session, cid: ItemId, at: f64, path: &Path, seconds: f64, label: &str) -> Result<Value> {
    const C: &str = "record.stop";
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lanes = if comp.edit.is_some() {
        let fr = comp.frame_rate;
        let from = fr.snap_nearest(Tick::from_seconds_f64(at));
        let to = from + Tick::from_seconds_f64(seconds) + fr.frame_duration();
        Some((free_lane(comp, false, from, to), free_lane(comp, true, from, to)))
    } else {
        None
    };
    let path_s = path.to_string_lossy().to_string();
    super::app_more::grouped(s, label, move |s| {
        let r = s.execute("file.import", json!({"paths": [path_s]}))?;
        let item = id_in(&r, "items").ok_or_else(|| {
            let why = r["errors"].as_array().and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("it couldn't be read").to_string();
            bad(C, format!("the recording was saved but couldn't be imported: {why}"))
        })?;
        let added = match lanes {
            Some((v, a)) => s.execute("clip.add", json!({"comp": cid.0, "item": item, "time": at, "lane": v, "audioLane": a, "mode": "overwrite"}))?,
            None => s.execute("layer.addItem", json!({"comp": cid.0, "item": item, "time": at}))?,
        };
        let layer = id_in(&added, "layer").ok_or_else(|| bad(C, "the recording couldn't be added to the timeline"))?;
        s.state.selected_layers = vec![effectcraft_project::LayerId(layer)];
        Ok(json!({"item": item, "layer": layer, "track": lanes.map(|l| l.0), "audioTrack": lanes.map(|l| l.1)}))
    })
}

fn stop(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "record.stop";
    let r = lock(&RUNNING).remove(&session_key(s)).ok_or_else(|| bad(C, "nothing is recording"))?;
    let (kind, cid, at, note, same_project) = (r.kind, r.comp, r.at, r.note.clone(), r.epoch == s.script_ui.project_epoch);
    let what = if kind == Kind::Webcam { "Webcam recording" } else { "Screen recording" };
    let fin = r.rec.stop();
    let mut out = json!({"kind": kind.id(), "comp": cid.0, "time": at, "note": note});
    match fin {
        Err(e) => {
            // Nothing usable was written (no picture ever came).
            out["empty"] = json!(true);
            out["stoppedBecause"] = json!(e);
            out["toast"] = json!(format!("Nothing was recorded, so nothing was added ({e})."));
        }
        Ok(fin) => {
            for (k, v) in [
                ("path", json!(fin.path.to_string_lossy())),
                ("seconds", json!(fin.seconds)),
                ("frames", json!(fin.frames)),
                ("dropped", json!(fin.dropped)),
                ("width", json!(fin.width)),
                ("height", json!(fin.height)),
                ("audio", json!(fin.audio)),
                ("encoder", json!(fin.encoder)),
                ("stoppedBecause", json!(fin.error)),
                ("notes", json!(fin.notes)),
            ] {
                out[k] = v;
            }
            if !b_p(p, "place").unwrap_or(true) {
                out["toast"] = json!(format!("Recording saved: {}", fin.path.display()));
            } else if !same_project || s.project.comp(cid).is_none() {
                out["toast"] = json!(format!(
                    "Recording saved as {} (its project or timeline was closed, so it wasn't added: bring it in with File > Import Media).",
                    fin.path.display()
                ));
            } else {
                match place(s, cid, at, &fin.path, fin.seconds, &format!("Record {}", if kind == Kind::Webcam { "Webcam" } else { "Screen" })) {
                    Ok(v) => {
                        for k in ["item", "layer", "track", "audioTrack"] {
                            out[k] = v[k].clone();
                        }
                        out["toast"] = json!(format!("{what} added: {:.1} s", fin.seconds));
                    }
                    Err(e) => {
                        out["placeError"] = json!(e.to_string());
                        out["toast"] = json!(format!("Recording saved as {}, but it couldn't be added: {e}", fin.path.display()));
                    }
                }
            }
        }
    }
    {
        let mut m = lock(&LAST);
        m.retain(|_, (w, _)| w.strong_count() > 0);
        m.insert(session_key(s), (Arc::downgrade(&s.layer_cache), out.clone()));
    }
    Ok(out)
}

fn hide_app(s: &mut Session, p: &Value) -> Result<Value> {
    let hide = b_p(p, "hide").unwrap_or(true);
    Ok(json!({"hidden": hide, "windows": hide_app_windows(s, hide)}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "record.sources",
            "Recording Sources",
            "{} → {available, screens: [{id, name, width, height, primary}], windows: [{id, name, width, height, note?}], cameras: [{id, name}], systemAudio (the computer's sound can be recorded), screenError?, cameraError?, error? (no camera)}: what File ▸ Record can record",
            sources
        ),
        cmd!(
            "record.start",
            "Start Recording",
            [],
            None,
            "{kind?: screen|window|webcam (default screen), source? (an id from record.sources; default the main screen / first camera; required for window), mic?: bool (default true: the microphone), device? (a microphone from audio.record.devices; default the system's), systemAudio?: bool (default false; screen and window only: what the computer plays), fps? (10-60, default 30), maxHeight? (240-4320, default 1080; 0: the source's size), cursor?: bool (default true), countIn? (s, 0-10, default 0), comp?, time? (s, where the clip goes; default the playhead), folder? (default Recordings next to the saved project, else in the app's data folder)} → {path, folder, kind, width, height, fps, encoder, mic?, systemAudio, comp, time, countIn, note?}: records an H.264 + AAC MP4 as it goes (NVENC when available); frames the encoder can't keep up with are dropped and counted; one recording at a time",
            has_comp,
            start
        ),
        query!(
            "record.status",
            "Recording Status",
            "{} → {state: idle|countIn|waiting|recording|stopped, countIn, seconds, frames, dropped, width, height, fps, encoder, level (0-1), levelDb, mic?, systemAudio, error? (why it stopped on its own: stop to keep it), notes, kind, comp, time, last? (the last stop's result when idle)}",
            status
        ),
        cmd!(
            "record.stop",
            "Stop Recording",
            [],
            None,
            "{place?: bool (default true)} → {path, seconds, frames, dropped, width, height, audio, encoder, stoppedBecause?, notes, item, layer, track (video track, 0-based), audioTrack, comp, time, toast, empty?}: finishes the MP4, imports it and puts it where recording started on free tracks (never over other clips), selected; one undo step",
            always,
            stop
        ),
        cmd!("record.cancel", "Cancel Recording", [], None, "{} → {cancelled, deleted}: stops and deletes the recording", always, cancel),
        cmd!(
            "record.hideApp",
            "Hide Hollistic from Recordings",
            [],
            None,
            "{hide?: bool (default true)} → {hidden, windows}: leave Hollistic's own windows out of screen recordings (or show them again)",
            always,
            hide_app
        ),
        cmd!("record.screen", "Record Screen...", [], None, "{time? (s)}: the recorder, set to the screen", has_comp, |s, p| frontend(s, DIALOG_SCREEN, p)),
        cmd!("record.webcam", "Record Webcam...", [], None, "{time? (s)}: the recorder, set to the webcam", has_comp, |s, p| frontend(s, DIALOG_WEBCAM, p)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_count_up() {
        let dir = std::env::temp_dir().join(format!("hollistic-rec-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(next_name(&dir, Kind::Screen).file_name().unwrap(), "Screen recording 1.mp4");
        std::fs::write(dir.join("Screen recording 1.mp4"), b"x").unwrap();
        assert_eq!(next_name(&dir, Kind::Window).file_name().unwrap(), "Screen recording 2.mp4");
        assert_eq!(next_name(&dir, Kind::Webcam).file_name().unwrap(), "Webcam recording 1.mp4");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(Kind::parse("camera"), Some(Kind::Webcam));
        assert_eq!(Kind::parse("tv"), None);
        assert!(cap::exists(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml").as_path()));
    }
}
