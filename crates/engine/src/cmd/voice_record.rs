//! Hollistic: Record Voice-Over: a take from the microphone, streamed to a WAV file and placed
//! on the timeline where recording started, on a free audio track, as one undo step.
//!
//! The engine has no audio API: the desktop app registers its microphones (cpal) with
//! [`set_mic_host`]; tests and demos register an [`effectcraft_audio::record::SyntheticMic`]
//! for one session with [`set_session_mic`]. The take itself ([`Take`]: the writer thread, the
//! meter, the count-in, a full disk or a lost device) lives in `effectcraft_audio::record`.
//!
//! - `audio.record.devices`: the microphones.
//! - `audio.record.start`: opens one and records into `Voice-overs` next to the saved project
//!   (an unsaved project: the app's data folder, and the result says so).
//! - `audio.record.status`: the meter, the time, the count-in, why it stopped on its own.
//! - `audio.record.pause`, `audio.record.stop` (imports and places the take), `audio.record.cancel`.
//! - `audio.recordVoiceOver`: the dialog (frontend).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

pub use effectcraft_audio::record as rec;
use effectcraft_project::{Comp, ItemId};
use effectcraft_render::LayerCache;
use effectcraft_time::Tick;
use rec::{MicHost, Take, TakeOptions};
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, comp_id, f_p, frontend, has_comp, str_p};
use crate::tracking::lock;
use crate::{EngineError, Result, Session, cmd, query};

pub const DIALOG: &str = "audio.recordVoiceOver";
/// The folder takes go into, next to the project.
pub const FOLDER: &str = "Voice-overs";
/// Free space needed to start (about 6 minutes of 48 kHz 24-bit mono above the stop margin).
const START_FREE: u64 = 96 << 20;
/// The take stops when less than this is free.
const MIN_FREE: u64 = 48 << 20;

fn session_key(s: &Session) -> usize {
    Arc::as_ptr(&s.layer_cache) as *const () as usize
}

static DEFAULT_HOST: Mutex<Option<Arc<dyn MicHost>>> = Mutex::new(None);
static SESSION_HOSTS: Mutex<BTreeMap<usize, (Weak<LayerCache>, Arc<dyn MicHost>)>> = Mutex::new(BTreeMap::new());

/// A take in progress, and where it goes.
struct Running {
    take: Take,
    comp: ItemId,
    at: f64,
    note: Option<String>,
    owner: Weak<LayerCache>,
    /// The project it belongs to (`ScriptUi::project_epoch` changes when another one is opened).
    epoch: u64,
}

static TAKES: Mutex<BTreeMap<usize, Running>> = Mutex::new(BTreeMap::new());
/// The last finished take's result per session (`status` after a stop).
static LAST: Mutex<BTreeMap<usize, (Weak<LayerCache>, Value)>> = Mutex::new(BTreeMap::new());

/// The app's microphones (the desktop app registers cpal's).
pub fn set_mic_host(host: Arc<dyn MicHost>) {
    *lock(&DEFAULT_HOST) = Some(host);
}

/// Microphones for one session only (tests, demos).
pub fn set_session_mic(s: &Session, host: Arc<dyn MicHost>) {
    let mut m = lock(&SESSION_HOSTS);
    m.retain(|_, (w, _)| w.strong_count() > 0);
    m.insert(session_key(s), (Arc::downgrade(&s.layer_cache), host));
}

fn host(s: &Session) -> Option<Arc<dyn MicHost>> {
    lock(&SESSION_HOSTS).get(&session_key(s)).map(|(_, h)| h.clone()).or_else(|| lock(&DEFAULT_HOST).clone())
}

/// Hollistic: the microphones Record Screen / Webcam uses (the same as the voice-over's).
pub(crate) fn mic_host(s: &Session) -> Option<Arc<dyn MicHost>> {
    host(s)
}

/// Finish every take whose session is gone (their files stay).
fn reap() {
    let dead: Vec<Running> = {
        let mut m = lock(&TAKES);
        let keys: Vec<usize> = m.iter().filter(|(_, r)| r.owner.strong_count() == 0).map(|(k, _)| *k).collect();
        keys.into_iter().filter_map(|k| m.remove(&k)).collect()
    };
    for r in dead {
        let _ = r.take.stop();
    }
}

/// Stop every take and keep its file (the app is closing). The paths kept.
pub fn stop_all_and_keep() -> Vec<PathBuf> {
    let all: Vec<Running> = std::mem::take(&mut *lock(&TAKES)).into_values().collect();
    all.into_iter().filter_map(|r| r.take.stop().ok().map(|f| f.path)).collect()
}

/// Whether this session is recording.
pub fn recording(s: &Session) -> bool {
    lock(&TAKES).contains_key(&session_key(s))
}

/// Where takes go: `Voice-overs` next to the saved project, else in the app's data folder (and
/// a note saying so).
fn folder(s: &Session, p: &Value) -> Result<(PathBuf, Option<String>)> {
    if let Some(f) = str_p(p, "folder").filter(|f| !f.trim().is_empty()) {
        return Ok((PathBuf::from(f), None));
    }
    if let Some(dir) = s.path.as_deref().map(Path::new).and_then(Path::parent) {
        return Ok((dir.join(FOLDER), None));
    }
    let data = s.config.as_ref().and_then(|c| c.dir()).ok_or_else(|| bad("audio.record.start", "save the project first: recordings are kept next to it"))?;
    let dir = data.join(FOLDER);
    let note = format!(
        "This project isn't saved yet, so the recording is kept in {}. Save the project to keep new recordings in a Voice-overs folder next to it.",
        dir.display()
    );
    Ok((dir, Some(note)))
}

/// Where the next take goes, and the note for an unsaved project (the dialog shows it).
pub fn take_folder(s: &Session) -> std::result::Result<(PathBuf, Option<String>), String> {
    folder(s, &Value::Null).map_err(|e| e.to_string())
}

/// `Voice-over N.wav`, the first number not taken.
fn next_name(dir: &Path) -> PathBuf {
    (1..100_000u32).map(|n| dir.join(format!("Voice-over {n}.wav"))).find(|p| !p.exists()).unwrap_or_else(|| dir.join("Voice-over.wav"))
}

/// Recordings in `dir` cut short by a crash: their headers are made to cover what reached the disk.
fn recover(dir: &Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out = vec![];
    for e in rd.flatten().take(10_000) {
        let path = e.path();
        let ours = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("Voice-over") && n.ends_with(".wav"));
        if !ours {
            continue;
        }
        if let Ok((_, bits, said, on_disk)) = rec::inspect(&path)
            && on_disk >= said + u64::from(bits / 8) * 2
            && rec::repair(&path).is_ok()
        {
            out.push(path.to_string_lossy().to_string());
        }
    }
    out
}

fn devices(s: &mut Session, _: &Value) -> Result<Value> {
    let Some(h) = host(s) else {
        return Ok(json!({"available": false, "devices": [], "error": "Recording needs the Hollistic desktop app."}));
    };
    match h.devices() {
        Ok(d) => Ok(json!({
            "available": !d.is_empty(),
            "devices": d.iter().map(|d| json!({"name": d.name, "default": d.default})).collect::<Vec<_>>(),
            "default": d.iter().find(|d| d.default).map(|d| d.name.clone()),
            "error": if d.is_empty() { Some("No microphone found. Plug one in (or switch it on), then press Refresh.") } else { None },
        })),
        Err(e) => Ok(json!({"available": false, "devices": [], "error": e})),
    }
}

fn start(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "audio.record.start";
    reap();
    if recording(s) {
        return Err(bad(C, "a recording is already running: stop it first"));
    }
    if super::screen_record::recording(s) {
        return Err(bad(C, "a screen or webcam recording is running: stop it first")); // Hollistic
    }
    let h = host(s).ok_or_else(|| bad(C, "recording needs the Hollistic desktop app"))?;
    let cid = comp_id(s, p)?;
    let at = match f_p(p, "time") {
        Some(t) if t.is_finite() && t >= 0.0 => t,
        Some(_) => return Err(bad(C, "time: seconds from the start, 0 or more")),
        None => s.time_of(cid).seconds().max(0.0),
    };
    let count_in = f_p(p, "countIn").unwrap_or(0.0);
    if !count_in.is_finite() || !(0.0..=10.0).contains(&count_in) {
        return Err(bad(C, "countIn: seconds of count-in, 0 to 10"));
    }
    let bits = match p.get("bits").and_then(Value::as_u64) {
        None | Some(24) => 24,
        Some(16) => 16,
        Some(_) => return Err(bad(C, "bits: 16 or 24")),
    };
    let device = str_p(p, "device").unwrap_or("").to_string();
    let (dir, note) = folder(s, p)?;
    std::fs::create_dir_all(&dir).map_err(|e| bad(C, format!("can't create the folder {}: {e}", dir.display())))?;
    let recovered = recover(&dir);
    let free: rec::FreeSpace = Arc::new(|path: &Path| {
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
    let path = next_name(&dir);
    let mut o = TakeOptions::new(path.clone());
    o.count_in = count_in;
    o.bits = bits;
    o.free_space = Some(free);
    o.min_free = MIN_FREE;
    let take = Take::start(h.as_ref(), &device, o).map_err(|e| bad(C, e))?;
    let st = take.status();
    let out = json!({
        "path": path.to_string_lossy(),
        "folder": dir.to_string_lossy(),
        "device": st.device,
        "rate": st.rate,
        "channels": st.channels,
        "bits": st.bits,
        "comp": cid.0,
        "time": at,
        "countIn": count_in,
        "note": note,
        "recovered": recovered,
    });
    lock(&LAST).remove(&session_key(s));
    lock(&TAKES).insert(session_key(s), Running { take, comp: cid, at, note, owner: Arc::downgrade(&s.layer_cache), epoch: s.script_ui.project_epoch });
    Ok(out)
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    reap();
    if let Some(r) = lock(&TAKES).get(&session_key(s)) {
        let mut v = r.take.status().to_json();
        v["comp"] = json!(r.comp.0);
        v["time"] = json!(r.at);
        v["note"] = json!(r.note);
        return Ok(v);
    }
    let last = lock(&LAST).get(&session_key(s)).map(|(_, v)| v.clone());
    Ok(json!({"state": "idle", "last": last}))
}

fn pause(s: &mut Session, p: &Value) -> Result<Value> {
    let m = lock(&TAKES);
    let r = m.get(&session_key(s)).ok_or_else(|| bad("audio.record.pause", "nothing is recording"))?;
    let on = b_p(p, "on").unwrap_or_else(|| r.take.status().phase != rec::Phase::Paused);
    r.take.pause(on);
    Ok(json!({"paused": on, "state": r.take.status().phase.id()}))
}

fn cancel(s: &mut Session, _: &Value) -> Result<Value> {
    let r = lock(&TAKES).remove(&session_key(s)).ok_or_else(|| bad("audio.record.cancel", "nothing is recording"))?;
    let path = r.take.cancel();
    Ok(json!({"cancelled": true, "deleted": path.to_string_lossy()}))
}

/// The lowest audio track with nothing over `[from, to)` that isn't locked or muted.
fn free_lane(c: &Comp, from: Tick, to: Tick) -> u16 {
    let busy = |lane: u16| c.layers.iter().any(|o| o.in_point < to && from < o.out_point && o.clip.as_ref().is_some_and(|m| m.audio == Some(lane)));
    let closed = |lane: u16| c.edit.as_ref().and_then(|e| e.audio_tracks.get(usize::from(lane))).is_some_and(|t| t.locked || t.off);
    (0..64u16).find(|l| !busy(*l) && !closed(*l)).unwrap_or(64)
}

fn id_in(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(|x| x.as_u64().or_else(|| x.as_array().and_then(|a| a.first()).and_then(Value::as_u64)))
}

/// Import the take and put it at `at` (comp seconds) on comp `cid`: one undo step.
fn place(s: &mut Session, cid: ItemId, at: f64, path: &Path, seconds: f64) -> Result<Value> {
    const C: &str = "audio.record.stop";
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let sequence = comp.edit.is_some();
    let lane = if sequence {
        let fr = comp.frame_rate;
        let from = fr.snap_nearest(Tick::from_seconds_f64(at));
        Some(free_lane(comp, from, from + Tick::from_seconds_f64(seconds) + fr.frame_duration()))
    } else {
        None
    };
    let path_s = path.to_string_lossy().to_string();
    super::app_more::grouped(s, "Record Voice-Over", move |s| {
        let r = s.execute("file.import", json!({"paths": [path_s]}))?;
        let item = id_in(&r, "items").ok_or_else(|| {
            let why = r["errors"].as_array().and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("it couldn't be read").to_string();
            bad(C, format!("the recording was saved but couldn't be imported: {why}"))
        })?;
        let added = match lane {
            Some(l) => s.execute("clip.add", json!({"comp": cid.0, "item": item, "time": at, "audioLane": l, "mode": "overwrite"}))?,
            None => s.execute("layer.addItem", json!({"comp": cid.0, "item": item, "time": at}))?,
        };
        let layer = id_in(&added, "layer").ok_or_else(|| bad(C, "the recording couldn't be added to the timeline"))?;
        s.state.selected_layers = vec![effectcraft_project::LayerId(layer)];
        Ok(json!({"item": item, "layer": layer, "track": lane}))
    })
}

fn stop(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "audio.record.stop";
    let r = lock(&TAKES).remove(&session_key(s)).ok_or_else(|| bad(C, "nothing is recording"))?;
    let (cid, at, note, same_project) = (r.comp, r.at, r.note.clone(), r.epoch == s.script_ui.project_epoch);
    let fin = r.take.stop().map_err(|e| bad(C, e))?;
    let mut out = json!({
        "path": fin.path.to_string_lossy(),
        "frames": fin.frames,
        "rate": fin.rate,
        "bits": fin.bits,
        "seconds": fin.seconds(),
        "device": fin.device,
        "clipped": fin.clipped,
        "stoppedBecause": fin.error,
        "comp": cid.0,
        "time": at,
        "note": note,
    });
    let place_it = b_p(p, "place").unwrap_or(true);
    if fin.frames == 0 {
        let _ = std::fs::remove_file(&fin.path);
        out["empty"] = json!(true);
        out["toast"] = json!("Nothing was recorded, so nothing was added.");
    } else if !place_it {
        out["toast"] = json!(format!("Recording saved: {}", fin.path.display()));
    } else if !same_project || s.project.comp(cid).is_none() {
        out["toast"] = json!(format!(
            "Recording saved as {} (its project or sequence was closed, so it wasn't added: bring it in with File > Import).",
            fin.path.display()
        ));
    } else {
        match place(s, cid, at, &fin.path, fin.seconds()) {
            Ok(v) => {
                for k in ["item", "layer", "track"] {
                    out[k] = v[k].clone();
                }
                out["toast"] = json!(format!("Voice-over added: {:.1} s", fin.seconds()));
            }
            Err(e) => {
                out["placeError"] = json!(e.to_string());
                out["toast"] = json!(format!("Recording saved as {}, but it couldn't be added: {e}", fin.path.display()));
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

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "audio.record.devices",
            "Microphones",
            "{} → {available, devices: [{name, default}], default?, error?}: the microphones Record Voice-Over can use",
            devices
        ),
        cmd!(
            "audio.record.start",
            "Start Recording Voice-Over",
            [],
            None,
            "{device? (a name from audio.record.devices; default the system's), comp?, time? (s, where the take goes; default the playhead), countIn? (s of count-in, 0-10, default 0: not kept), bits?: 16|24 (default 24), folder? (default Voice-overs next to the saved project, else in the app's data folder)} → {path, folder, device, rate, channels, bits, comp, time, countIn, note?, recovered}: records mono WAV at the microphone's own rate, streamed to disk (valid up to the last second if the app dies); one take at a time",
            has_comp,
            start
        ),
        query!(
            "audio.record.status",
            "Voice-Over Status",
            "{} → {state: idle|countIn|recording|paused|stopped, seconds, frames, countIn, level (0-1), levelDb, clipped, dropped, path, device, rate, channels, error? (why it stopped on its own: stop to keep it), comp, time, last? (the last stop's result when idle)}",
            status
        ),
        cmd!("audio.record.pause", "Pause Recording", [], None, "{on?: bool (default: toggle)} → {paused, state}", always, pause),
        cmd!(
            "audio.record.stop",
            "Stop Recording",
            [],
            None,
            "{place?: bool (default true)} → {path, frames, rate, bits, seconds, clipped, stoppedBecause?, item, layer, track (audio track, 0-based; a free one), comp, time, toast, empty?}: finishes the WAV, imports it and puts it where recording started on a free audio track (never over other clips), selected; one undo step. A take with nothing in it is deleted",
            always,
            stop
        ),
        cmd!("audio.record.cancel", "Cancel Recording", [], None, "{} → {cancelled, deleted}: stops and deletes the take", always, cancel),
        cmd!("audio.recordVoiceOver", "Record Voice-Over...", [], Some("Alt+Shift+V"), "{time? (s)}", has_comp, |s, p| frontend(s, DIALOG, p)),
    ]
}
