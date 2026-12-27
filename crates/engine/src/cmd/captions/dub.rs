//! Dub to English (`captions.dubToEnglish`): the English lines of the selected clip (or the whole
//! sequence) spoken by a preset Kokoro voice, each at its own time, on an audio track named
//! "English dub", with the original voice muted (or, keeping the background sound, separated
//! out by Voice Isolation's Background output; without the separator, turned down under the dub).
//! One undo step; running it again replaces the previous dub and puts back what it changed.
//!
//! The English lines come from a translated caption track that covers the clips (its words as
//! edited, as SRT export reads them); without one, the clips are recognised with Whisper's
//! translate task in the same background job (the Translate to English recognition, cached the
//! same way). The voice runs in this process on the CPU (`effectcraft_dub::kokoro`), on the job's
//! thread: the UI never waits, the job shows its progress and Cancel changes nothing.
//!
//! The pure parts (line clean-up and timing, fitting, mixing, the WAV) are `effectcraft_dub`.
//! Also `captions.dubInfo` (what the dialog shows) and `captions.dubVoice.download` (the voice
//! model, only when the user asks: FilmCraft's pinned files, each checked against its SHA-256).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock};

use effectcraft_captions::cache::{cache_name, write_cache};
use effectcraft_captions::plan::{Again, needs};
use effectcraft_captions::speech::{self, Request};
use effectcraft_captions::sync as csync;
use effectcraft_captions::translate as tr;
use effectcraft_dub::{self as dub, Line};
use effectcraft_project::captions::{CaptionTrack, Captions, Mode, SourceKey, Task, Transcript};
use effectcraft_project::edit_sequence::{self, BarKind, LEVELS, SILENT_DB};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{Got, cache_dir, recognise_pieces};
use crate::commands::{CommandSpec, b_p, bad, comp_id, f_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd, query};

const CMD: &str = "captions.dubToEnglish";
/// The job's kind (the dialog follows it).
pub const JOB_KIND: &str = "dub";
/// The dub's track, clip and layer name.
pub const TRACK_NAME: &str = "English dub";
/// The start of the dub layer's comment; the rest is what the dub changed (JSON), so a later run
/// or a reopened project can put it back.
pub const TAG: &str = "Dub to English: ";
/// The start of the error when the voice model is missing (the dialog then offers it).
pub const NEEDS_VOICE: &str = "This needs the English voice model";
/// How far the original sound is turned down when its voice can't be separated (dB).
pub const DUCK_DB: f64 = -15.0;

// ---------------------------------------------------------------- the voice

fn synth_slot() -> &'static RwLock<Option<Arc<dyn dub::Synth>>> {
    static S: std::sync::OnceLock<RwLock<Option<Arc<dyn dub::Synth>>>> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

/// Use `s` instead of the Kokoro voice (tests, scripts); `None` goes back to Kokoro.
pub fn install_synth(s: Option<Arc<dyn dub::Synth>>) {
    *synth_slot().write().unwrap_or_else(PoisonError::into_inner) = s;
}

/// The Voice Isolation mode that takes the original voice out from under the dub: Music (the
/// separation network keeps the music) when its model is on disk, else Fast. A package without the
/// separation model asked for Music anyway, and the audio and the export failed with "Voice
/// Isolation Best and Music need their separation model". Unknown (no add-on manager): Music.
fn background_mode() -> &'static str {
    let best = crate::commands::setup_components::manager().zip(effectcraft_components::component("voice-isolation-best")).map(|(m, c)| m.installed(c));
    if best == Some(false) { "fast" } else { "music" }
}

fn installed_synth() -> Option<Arc<dyn dub::Synth>> {
    synth_slot().read().unwrap_or_else(PoisonError::into_inner).clone()
}

fn root_slot() -> &'static RwLock<Option<PathBuf>> {
    static S: std::sync::OnceLock<RwLock<Option<PathBuf>>> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

/// The models folder (`runtime.json`'s `modelsDir`), set by the desktop host.
pub fn set_models_root(dir: Option<PathBuf>) {
    *root_slot().write().unwrap_or_else(PoisonError::into_inner) = dir;
}

/// Where the voice model is looked for: the host's models folder, else the session's (the hosts
/// point that at its `roto` subfolder, so the folder above it: the command-line tool never found
/// the bundled voice).
fn models_root(s: &Session) -> Option<PathBuf> {
    let host = root_slot().read().unwrap_or_else(PoisonError::into_inner).clone();
    host.or_else(|| s.models_dir().map(above_roto))
}

fn above_roto(dir: PathBuf) -> PathBuf {
    match dir.parent() {
        Some(up) if dir.file_name().is_some_and(|n| n == "roto") => up.to_path_buf(),
        _ => dir,
    }
}

/// Where the lines were spoken, as the message says it.
const ON_CARD: &str = "on the graphics card";
const ON_CPU: &str = "on the processor";

/// Kokoro in the AI helper (on the graphics card when it has one), many lines a request,
/// each spoken once at the pace that fits it; the processor's voice when the helper can't (no
/// helper, an older one, no usable card, not enough memory), with the reason in the log.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct CardVoice {
    dir: PathBuf,
    remote: Arc<dyn effectcraft_captions::voice::RemoteVoice>,
    cpu: dub::kokoro::KokoroSynth,
    /// The voice's styles (read once) and where the last lines were spoken.
    styles: std::sync::Mutex<Option<Arc<Vec<f32>>>>,
    on: std::sync::Mutex<Option<String>>,
    /// The helper failed once: the rest of the job speaks on the processor.
    failed: std::sync::atomic::AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
impl CardVoice {
    pub(crate) fn new(dir: PathBuf, remote: Arc<dyn effectcraft_captions::voice::RemoteVoice>) -> CardVoice {
        CardVoice {
            cpu: dub::kokoro::KokoroSynth::new(dir.clone()),
            dir,
            remote,
            styles: Default::default(),
            on: Default::default(),
            failed: Default::default(),
        }
    }

    fn styles(&self, voice: &dub::Voice) -> std::result::Result<Arc<Vec<f32>>, String> {
        let mut g = self.styles.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = g.as_ref() {
            return Ok(s.clone());
        }
        let s = Arc::new(dub::kokoro::voice_styles(&self.dir, voice)?);
        *g = Some(s.clone());
        Ok(s)
    }

    fn on_card(&self, lines: &[dub::LineReq], voice: &dub::Voice) -> std::result::Result<Vec<(Vec<f32>, f64)>, String> {
        use effectcraft_captions::voice::{Part, RemoteLine};
        let styles = self.styles(voice)?;
        let mut req = Vec::with_capacity(lines.len());
        for l in lines {
            let parts = dub::kokoro::line_parts(&self.dir, l.text)?
                .into_iter()
                .map(|p| match p {
                    dub::kokoro::Part::Phonemes(s) => Part::Phonemes(s),
                    dub::kokoro::Part::Pause { millis } => Part::Pause { millis },
                })
                .collect();
            req.push(RemoteLine { parts, speed: l.speed, room: Some(l.room + dub::render::SPARE_ROOM), max_speedup: dub::MAX_SPEEDUP });
        }
        let spoken = self.remote.speak(&self.dir, &styles, &req, &|| false)?;
        if spoken.lines.len() != lines.len() {
            return Err(format!("the AI helper spoke {} lines of {}", spoken.lines.len(), lines.len()));
        }
        *self.on.lock().unwrap_or_else(PoisonError::into_inner) = Some(if spoken.device == "cuda" { ON_CARD } else { ON_CPU }.to_string());
        Ok(spoken.lines.into_iter().map(|(x, pace)| (dub::render::without_silence(x), pace)).collect())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl dub::Synth for CardVoice {
    fn speak(&self, text: &str, voice: &dub::Voice, speed: f64) -> std::result::Result<Vec<f32>, String> {
        self.cpu.speak(text, voice, speed)
    }

    fn speak_lines(&self, lines: &[dub::LineReq], voice: &dub::Voice) -> std::result::Result<Vec<(Vec<f32>, f64)>, String> {
        use std::sync::atomic::Ordering;
        if !self.failed.load(Ordering::Relaxed) {
            match self.on_card(lines, voice) {
                Ok(v) => return Ok(v),
                Err(e) => {
                    log::warn!("Dub to English: the AI helper couldn't speak the lines ({e}); speaking them on the processor");
                    self.failed.store(true, Ordering::Relaxed);
                }
            }
        }
        *self.on.lock().unwrap_or_else(PoisonError::into_inner) = Some(ON_CPU.to_string());
        lines.iter().map(|l| dub::speak_fitted(&self.cpu, l, voice)).collect()
    }

    fn spoken_on(&self) -> Option<String> {
        self.on.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn batch(&self) -> usize {
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) { 1 } else { dub::render::BATCH }
    }
}

/// The voice that speaks `voice`, or why there is none.
pub(super) fn synth_for(s: &Session, voice: &dub::Voice) -> std::result::Result<Arc<dyn dub::Synth>, String> {
    if let Some(x) = installed_synth() {
        return Ok(x);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let root = models_root(s).ok_or_else(|| format!("{NEEDS_VOICE}, and there is no folder to keep it in (Help ▸ AI Add-ons ▸ Change folder…)"))?;
        match dub::kokoro::find(&root, voice) {
            // On the graphics card through the AI helper when it is there.
            Some(dir) => {
                let voice: Arc<dyn dub::Synth> = match effectcraft_captions::voice::remote_voice() {
                    Some(remote) => Arc::new(CardVoice::new(dir, remote)),
                    None => Arc::new(dub::kokoro::KokoroSynth::new(dir)),
                };
                // Lines spoken before, in any project, are read back instead of spoken again.
                Ok(match s.config.as_ref().and_then(|c| c.dir()) {
                    Some(d) => Arc::new(dub::kept::KeptVoice::new(voice, d.join("voice"))),
                    None => voice,
                })
            }
            None => Err(format!("{NEEDS_VOICE} (Kokoro-82M, about 335 MB): {}", dub::kokoro::missing(&root, voice).unwrap_or_default())),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, voice);
        Err("Dub to English works in the desktop app".into())
    }
}

// ---------------------------------------------------------------- what a dub changed

/// The previous dubs of comp `comp`: (layer, what it changed).
fn dubs(comp: &Comp) -> Vec<(LayerId, Value)> {
    comp.layers.iter().filter_map(|l| l.comment.strip_prefix(TAG).map(|r| (l.id, serde_json::from_str::<Value>(r).unwrap_or(Value::Null)))).collect()
}

/// Put back what a dub changed (`rec`) in comp `cid`: the effect that muted the original
/// (`silenced`), the Audio Levels it set (a dub made earlier muted with -96 dB, keeping its old
/// levels here) and the Voice Isolation it added or changed. Clips that are gone are skipped.
fn put_back(proj: &mut Project, cid: ItemId, rec: &Value) {
    let Some(comp) = proj.comp_mut(cid) else { return };
    for row in rec["silenced"].as_array().into_iter().flatten() {
        let (Some(id), Some(uid)) = (row["layer"].as_u64(), row["effect"].as_u64()) else { continue };
        if let Some(fx) = comp.layer_mut(LayerId(id)).and_then(|l| l.props.sub_mut("effects")) {
            fx.children.retain(|c| c.uid() != uid);
        }
    }
    for row in rec["levels"].as_array().into_iter().flatten() {
        let (Some(id), Ok(old)) = (row["layer"].as_u64(), serde_json::from_value::<effectcraft_project::Property>(row["was"].clone())) else { continue };
        if let Some(p) = comp.layer_mut(LayerId(id)).and_then(|l| l.props.prop_mut(LEVELS)) {
            p.value = old.value;
            p.keys = old.keys;
            p.expr = old.expr;
        }
    }
    for row in rec["isolated"].as_array().into_iter().flatten() {
        let (Some(id), Some(uid)) = (row["layer"].as_u64(), row["effect"].as_u64()) else { continue };
        let Some(l) = comp.layer_mut(LayerId(id)) else { continue };
        if row["added"] == true {
            if let Some(fx) = l.props.sub_mut("effects") {
                fx.children.retain(|c| c.uid() != uid);
            }
            continue;
        }
        let Some(g) = l.props.find_group_mut(uid) else { continue };
        for (k, v) in row["was"].as_object().into_iter().flatten() {
            if let (Some(p), Ok(old)) = (g.prop_mut(k), serde_json::from_value::<effectcraft_project::Property>(v.clone())) {
                p.value = old.value;
                p.keys = old.keys;
                p.expr = old.expr;
            }
        }
    }
}

/// `proj` with comp `cid`'s previous dubs put back and their layers gone (what the new dub is
/// planned on).
fn without_dubs(proj: &Project, cid: ItemId) -> Project {
    let mut p = proj.clone();
    let old = p.comp(cid).map(dubs).unwrap_or_default();
    for (_, rec) in &old {
        put_back(&mut p, cid, rec);
    }
    if let Some(c) = p.comp_mut(cid) {
        c.layers.retain(|l| !l.comment.starts_with(TAG));
    }
    p
}

// ---------------------------------------------------------------- the lines

/// The footage clips with sound a dub of `comp` speaks for: `only` (the chosen clips), else all.
fn source_clips(p: &Project, comp: &Comp, only: Option<&[LayerId]>) -> Vec<(LayerId, SourceKey)> {
    comp.layers
        .iter()
        .filter(|l| only.is_none_or(|o| o.contains(&l.id)))
        .filter(|l| l.caption.is_none() && !l.comment.starts_with(TAG) && l.stretch > 0.0 && l.out_point > l.in_point)
        .filter_map(|l| {
            let LayerSource::Footage { item } = &l.source else { return None };
            let Some(ItemKind::Footage(f)) = p.item(*item).map(|i| &i.kind) else { return None };
            (f.has_audio && !f.missing).then_some((l.id, SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) }))
        })
        .collect()
}

/// The time the clips `ids` cover in `comp`.
fn span_of(comp: &Comp, ids: &[LayerId]) -> (Tick, Tick) {
    let ls: Vec<&Layer> = ids.iter().filter_map(|id| comp.layer(*id)).collect();
    let a = ls.iter().map(|l| l.in_point).min().unwrap_or(Tick::ZERO);
    let b = ls.iter().map(|l| l.out_point).max().unwrap_or(Tick::ZERO);
    (a, b)
}

/// The translated caption track that covers `keys`, if any.
fn translation_track(comp: &Comp, keys: &BTreeSet<SourceKey>) -> Option<CaptionTrack> {
    let caps = comp.captions.as_ref()?;
    let t = caps.tracks.iter().filter(|t| t.task == Task::Translate);
    let mut t: Vec<&CaptionTrack> = t.collect();
    t.sort_by_key(|t| std::cmp::Reverse(t.sources.iter().filter(|k| keys.contains(k)).count()));
    t.into_iter().find(|t| t.sources.is_empty() || t.sources.iter().any(|k| keys.contains(k))).cloned()
}

/// The lines `track` shows for the sources `keys` (`None`: all of them) within `span`, as whole subtitles (a Short or
/// Single-word track is read as Long, as the SRT export reads it; hand edits are its words).
pub(super) fn lines_of(p: &Project, comp: &Comp, track: &CaptionTrack, keys: Option<&BTreeSet<SourceKey>>, span: (Tick, Tick)) -> Vec<Line> {
    let mut t = track.clone();
    let converted = t.mode != Mode::Long;
    if converted {
        t.mode = Mode::Long;
        t.rules = effectcraft_project::captions::Rules::for_mode(Mode::Long);
        t.breaks.clear();
    }
    csync::plan(p, comp, &t)
        .into_iter()
        .filter(|b| converted || !t.hidden.contains(&b.key))
        .filter(|b| keys.is_none_or(|k| k.contains(&b.source)) && b.end > span.0 && b.start < span.1)
        .map(|b| Line::new(b.start.seconds(), b.end.seconds(), b.text()))
        .collect()
}

/// The lines a dub speaks: cleaned, short pages joined into sentences.
pub(super) fn speakable(lines: Vec<Line>) -> Vec<Line> {
    dub::plan::sentences(&dub::plan::clean(lines), dub::plan::JOIN_GAP, dub::plan::JOIN_MAX)
}

/// The lines of recognised translations `results` (comp `cid` of `base`): read through a
/// translating track over `keys`, made for the purpose and never stored.
fn lines_from(base: &Project, cid: ItemId, results: &[(ItemId, u32, Transcript)], keys: &BTreeSet<SourceKey>, span: (Tick, Tick)) -> Vec<Line> {
    let mut p = base.clone();
    let Some(comp) = p.comp_mut(cid) else { return vec![] };
    let (w, h) = (comp.width, comp.height);
    let caps = comp.captions.get_or_insert_with(Captions::default);
    for (item, track, t) in results {
        caps.put_translation(SourceKey::Footage { item: *item, track: *track }, t);
    }
    let id = caps.tracks.iter().map(|t| t.id).max().unwrap_or(0).saturating_add(1);
    let mut t = CaptionTrack::new(id, Mode::Long, w, h);
    t.task = Task::Translate;
    t.sources = keys.iter().copied().collect();
    let Some(comp) = p.comp(cid) else { return vec![] };
    lines_of(&p, comp, &t, Some(keys), span)
}

// ---------------------------------------------------------------- where the audio goes

/// The folder a dub's WAV is written to: `<project> Dub` beside a saved project, else `dub` in the
/// settings folder, else the temp folder.
pub(super) fn dub_dir(s: &Session) -> PathBuf {
    if let Some(p) = s.path.as_deref().map(Path::new)
        && let (Some(dir), Some(stem)) = (p.parent(), p.file_stem())
    {
        return dir.join(format!("{} Dub", stem.to_string_lossy()));
    }
    s.config.as_ref().and_then(|c| c.dir()).map(|d| d.join("dub")).unwrap_or_else(|| std::env::temp_dir().join("effectcraft-dub"))
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3))
}

/// Hollistic: an FNV-1a hash ([`fnv`]) of the bytes written through it.
struct Hashing<W> {
    inner: W,
    hash: u64,
}

impl<W: std::io::Write> std::io::Write for Hashing<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hash = buf.get(..n).unwrap_or_default().iter().fold(self.hash, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3));
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Write the WAV of dub `name` under `dir` (named by its bytes, so an earlier dub's file stays for undo):
/// `silence` zero samples, then `samples`. Hollistic: streamed to the file a block at a time
/// (it held a padded copy of the dub and the whole file's bytes beside the dub), named by the same
/// hash as before.
pub(super) fn write_wav(dir: &Path, name: &str, silence: usize, samples: &[f32]) -> std::result::Result<PathBuf, String> {
    use std::io::Write;
    std::fs::create_dir_all(dir).map_err(|e| format!("can't make {}: {e}", dir.display()))?;
    let tmp = dir.join(format!("{name}.{}.part", std::process::id()));
    let written = (|| -> std::result::Result<(u64, u64), String> {
        let file = std::fs::File::create(&tmp).map_err(|e| format!("can't write {}: {e}", tmp.display()))?;
        let mut w = Hashing { inner: std::io::BufWriter::new(file), hash: fnv(&[]) };
        let len = dub::write_wav(&mut w, silence, samples, dub::RATE)?;
        w.flush().map_err(|e| format!("can't write {}: {e}", tmp.display()))?;
        Ok((len, w.hash))
    })();
    let (len, hash) = match written {
        Ok(x) => x,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    let path = dir.join(format!("{name} {hash:016x}.wav"));
    if std::fs::metadata(&path).is_ok_and(|m| m.len() == len) {
        let _ = std::fs::remove_file(&tmp);
        return Ok(path);
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("can't write {}: {e}", path.display()));
    }
    Ok(path)
}

/// Fold the steps since `snap` into one; on failure take them back.
pub(super) fn fold<T>(s: &mut Session, label: &str, snap: &Arc<Project>, r: Result<T>) -> Result<T> {
    if Arc::ptr_eq(&s.project, snap) {
        return r;
    }
    s.collapse_undo(label, snap);
    if r.is_err() && s.undo() {
        s.history.redo.pop();
    }
    r
}

// ---------------------------------------------------------------- the command

/// The dub's settings.
#[derive(Clone)]
struct Settings {
    voice: &'static dub::Voice,
    speed: f64,
    keep_background: bool,
}

/// What the finished job hands the UI thread.
struct Made {
    path: PathBuf,
    /// Where sample 0 goes (seconds, on a frame).
    start: f64,
    seconds: f64,
    lines: usize,
    faster: usize,
    /// Where the voice spoke ("on the graphics card"), when the voice says.
    on: Option<String>,
}

/// Put the dub into comp `cid`: the old dubs put back and removed, the WAV on the English dub
/// track, the original voice muted / separated / turned down. One undo step.
fn finish(s: &mut Session, cid: ItemId, clips: Vec<LayerId>, set: Settings, made: Made) -> Result<Value> {
    let snap = s.project.clone();
    let r = place(s, cid, &clips, &set, &made);
    let r = fold(s, "Dub to English", &snap, r)?;
    let how = match r["original"].as_str() {
        Some("separated") => "the original voice is separated out, the background stays",
        Some("lowered") => "the original sound is turned down under it",
        _ => "the original voice is muted",
    };
    let mut out = r;
    out["toast"] = json!(format!("English dub added: {} lines, {:.0} s ({how})", made.lines, made.seconds));
    // And where the voice ran.
    if let Some(on) = &made.on {
        out["spokenOn"] = json!(on);
        out["toast"] = json!(format!("English dub added: {} lines, {:.0} s, spoken {on} ({how})", made.lines, made.seconds));
    }
    Ok(out)
}

/// Whether audio track `name` is one of `base`'s: `base`, or `base 2`… ([`dub_lane`]).
fn is_dub_track(name: &str, base: &str) -> bool {
    name == base || name.strip_prefix(base).and_then(|r| r.strip_prefix(' ')).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The audio lane a dub (its tracks named `base`, its layers' comments starting with `tag`) over `[a, b)` goes on, and the name of the new
/// track when it needs one: the first unlocked dub track ([`is_dub_track`]) with no other clip
/// over that span, else a new track at the end named `base` (`base 2`… when that
/// name is taken). The dub is placed with overwrite: it never lands on the user's own clips.
/// `None`: too many tracks.
pub(super) fn dub_lane(p: &Project, comp: &Comp, (base, tag): (&str, &str), a: Tick, b: Tick) -> Option<(u16, Option<String>)> {
    let tracks = comp.edit.as_ref().map(|e| e.audio_tracks.as_slice()).unwrap_or_default();
    let lay = edit_sequence::layout(p, comp);
    let busy = |lane: u16| {
        lay.bars.iter().any(|bar| {
            bar.kind == BarKind::Audio
                && bar.lane == lane
                && comp.layer(bar.layer).is_some_and(|l| !l.comment.starts_with(tag) && l.in_point < b && a < l.out_point)
        })
    };
    let free =
        tracks.iter().enumerate().filter(|(_, t)| is_dub_track(&t.name, base) && !t.locked).find_map(|(i, _)| u16::try_from(i).ok().filter(|l| !busy(*l)));
    if let Some(lane) = free {
        return Some((lane, None));
    }
    let used = lay.bars.iter().filter(|bar| bar.kind == BarKind::Audio).map(|bar| usize::from(bar.lane) + 1).max().unwrap_or(0);
    let lane = u16::try_from(tracks.len().max(lay.audio_rows.len()).max(used)).ok()?;
    let name = (1..=tracks.len() + 1)
        .map(|k| if k == 1 { base.to_string() } else { format!("{base} {k}") })
        .find(|n| !tracks.iter().any(|t| t.name == *n))
        .unwrap_or_else(|| format!("{base} {}", tracks.len() + 2));
    Some((lane, Some(name)))
}

/// What mutes the original under a muted dub: a Stereo Mixer at
/// 0 %, named for the dub, at the end of the clip's effects. Its Levels keep their keys (-96 dB
/// cleared them, lost with a dub deleted by hand) and its Audio switch stays on (off, the clip
/// stopped feeding its caption tracks: their captions, the English ones too, went).
const MUTE_FX: &str = "ec.audio.stereomixer";
const MUTE_NAME: &str = "Muted under the English dub";

/// Mute `clips` of comp `cid` with [`MUTE_FX`]; the dub's record rows (`{layer, effect}`) that
/// `put_back` removes.
fn silence(proj: &mut Project, cid: ItemId, clips: &[LayerId]) -> Result<Vec<Value>> {
    let spec = effectcraft_effects::lookup(MUTE_FX).ok_or_else(|| bad(CMD, "the Stereo Mixer effect is missing"))?;
    let mut next = proj.next_id;
    let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
    let mut rows = vec![];
    for id in clips {
        let Some(fx) = comp.layer_mut(*id).and_then(|l| l.props.sub_mut("effects")) else { continue };
        let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), MUTE_NAME, [0.0, 0.0]);
        for k in ["leftLevel", "rightLevel"] {
            if let Some(p) = g.prop_mut(k) {
                p.value = effectcraft_project::Value::Scalar(0.0);
            }
        }
        rows.push(json!({"layer": id.0, "effect": g.uid}));
        fx.children.push(g.into());
    }
    proj.next_id = next;
    Ok(rows)
}

fn place(s: &mut Session, cid: ItemId, clips: &[LayerId], set: &Settings, made: &Made) -> Result<Value> {
    // The previous dubs: what they changed put back, their clips removed.
    let old = s.project.comp(cid).map(dubs).unwrap_or_default();
    if !old.is_empty() {
        s.edit("Dub to English", None, |proj, _| {
            for (_, rec) in &old {
                put_back(proj, cid, rec);
            }
            Ok(())
        })?;
        let ids: Vec<u64> = old.iter().map(|(l, _)| l.0).collect();
        s.execute("edit.clear", json!({"comp": cid.0, "layers": ids}))?;
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if comp.edit.is_none() {
        return Err(bad(CMD, "the composition is not a sequence"));
    }
    // A dub track holding the user's own clips over the dub's span is
    // left alone (overwrite trimmed or removed them): the dub goes on a new track.
    let fd = comp.frame_rate.frame_duration();
    let (a, b) = (Tick::from_seconds_f64(made.start), Tick::from_seconds_f64(made.start + made.seconds) + fd + fd);
    let (lane, new_track) = dub_lane(&s.project, comp, (TRACK_NAME, TAG), a, b).ok_or_else(|| bad(CMD, "too many audio tracks"))?;
    let path = made.path.to_string_lossy().to_string();
    let r = s.execute("file.import", json!({"paths": [path]}))?;
    let err = r.get("errors").and_then(|e| e.get(0)).and_then(Value::as_str).unwrap_or("the dub's audio didn't import").to_string();
    let item = r.get("items").and_then(|a| a.get(0)).and_then(Value::as_u64).ok_or_else(|| bad(CMD, err))?;
    let r = s.execute("clip.add", json!({"comp": cid.0, "item": item, "time": made.start, "mode": "overwrite", "lane": lane, "audioLane": lane}))?;
    let layer = r.get("layer").and_then(Value::as_u64).map(LayerId).ok_or_else(|| bad(CMD, "the dub clip could not be added"))?;
    // The original voice: separated out (keeping the background), else muted or turned down.
    let separator = effectcraft_effects::audio_rack::cached::separator().is_some();
    let mut isolated: Vec<Value> = vec![];
    let original = if set.keep_background && separator {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let mut before: Vec<(LayerId, Option<(u64, Value)>)> = vec![];
        for id in clips {
            let g =
                comp.layer(*id).and_then(|l| l.props.group("effects")).and_then(|g| g.groups().find(|g| g.match_id == effectcraft_effects::audio_voice::ID));
            let was = g.map(|g| {
                let props: serde_json::Map<String, Value> =
                    ["mode", "output", "amount"].iter().filter_map(|k| Some(((*k).to_string(), serde_json::to_value(g.prop(k)?).ok()?))).collect();
                (g.uid, Value::Object(props))
            });
            before.push((*id, was));
        }
        let ids: Vec<u64> = clips.iter().map(|l| l.0).collect();
        let r = s.execute(
            "audio.isolateVoice",
            json!({"comp": cid.0, "layers": ids, "mode": background_mode(), "output": "background", "amount": 100, "wait": false}),
        )?;
        let (ls, fx, added) = (
            r["layers"].as_array().cloned().unwrap_or_default(),
            r["effects"].as_array().cloned().unwrap_or_default(),
            r["added"].as_array().cloned().unwrap_or_default(),
        );
        for ((l, e), a) in ls.iter().zip(&fx).zip(&added) {
            let was = before.iter().find(|(id, _)| Some(id.0) == l.as_u64()).and_then(|(_, w)| w.as_ref()).map(|(_, v)| v.clone()).unwrap_or(Value::Null);
            isolated.push(json!({"layer": l, "effect": e, "added": a, "was": was}));
        }
        "separated"
    } else if set.keep_background {
        "lowered"
    } else {
        "muted"
    };
    // Lowered: DUCK_DB down; separated: the levels stay; muted: the levels stay too and a silent
    // Stereo Mixer goes on the clip (`silence`).
    let duck = if original == "lowered" { Some(DUCK_DB) } else { None };
    s.edit("Dub to English", None, |proj, _| {
        let silenced = if original == "muted" { silence(proj, cid, clips)? } else { vec![] };
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut levels: Vec<Value> = vec![];
        if let Some(d) = duck {
            for id in clips {
                let Some(p) = comp.layer_mut(*id).and_then(|l| l.props.prop_mut(LEVELS)) else { continue };
                levels.push(json!({"layer": id.0, "was": serde_json::to_value(&*p).unwrap_or(Value::Null)}));
                let shift = |v: &mut effectcraft_project::Value| {
                    if let effectcraft_project::Value::Vec2(x) = v {
                        *x = [(x[0] + d).max(SILENT_DB), (x[1] + d).max(SILENT_DB)];
                    }
                };
                shift(&mut p.value);
                p.keys.iter_mut().for_each(|k| shift(&mut k.value));
                p.expr = None;
            }
        }
        let rec = json!({"levels": levels, "silenced": silenced, "isolated": isolated, "voice": set.voice.id, "speed": set.speed, "keepBackground": set.keep_background});
        if let Some(e) = comp.edit.as_mut() {
            e.ensure(true, lane);
            if let (Some(t), Some(name)) = (e.audio_tracks.get_mut(lane as usize), &new_track) {
                t.name = name.clone();
            }
        }
        let l = comp.layer_mut(layer).ok_or(EngineError::NoComp)?;
        l.name = TRACK_NAME.into();
        l.comment = format!("{TAG}{rec}");
        Ok(())
    })?;
    if let Some(ItemKind::Footage(_)) = s.project.item(ItemId(item)).map(|i| &i.kind) {
        s.edit("Dub to English", None, |proj, _| {
            if let Some(i) = proj.item_mut(ItemId(item)) {
                i.name = format!("{TRACK_NAME}.wav");
            }
            Ok(())
        })?;
    }
    Ok(
        json!({"layer": layer.0, "item": item, "lane": lane, "path": made.path.to_string_lossy(), "start": made.start, "seconds": made.seconds, "lines": made.lines, "spedUp": made.faster, "original": original, "replaced": old.len()}),
    )
}

/// `captions.dubToEnglish`.
fn dub_to_english(s: &mut Session, p: &Value) -> Result<Value> {
    let vram = crate::hardware::facts(s).vram_total; // The same Whisper choice as Translate
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if comp.edit.is_none() {
        return Err(bad(CMD, "Dub to English works in a sequence (the Edit view)"));
    }
    let voice_id = str_p(p, "voice").unwrap_or(dub::DEFAULT_VOICE);
    let voice = dub::voice(voice_id).ok_or_else(|| bad(CMD, format!("voice: {}", dub::VOICES.iter().map(|v| v.id).collect::<Vec<_>>().join(" | "))))?;
    let speed = match f_p(p, "speed") {
        None => 1.0,
        Some(x) if x.is_finite() && (dub::MIN_SPEED..=dub::MAX_SPEED).contains(&x) => x,
        Some(_) => return Err(bad(CMD, format!("speed: {} to {}", dub::MIN_SPEED, dub::MAX_SPEED))),
    };
    let keep_background = b_p(p, "keepBackground").unwrap_or(true);
    let wait = b_p(p, "wait").unwrap_or(false);
    // Which clips: `layers`, else with `source: clip` (or nothing said) the selected clips with sound, else the sequence.
    let named: Option<Vec<LayerId>> = p.get("layers").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(LayerId).collect());
    let source = str_p(p, "source").unwrap_or(if named.is_some() { "clip" } else { "auto" });
    if !matches!(source, "clip" | "sequence" | "auto") {
        return Err(bad(CMD, "source: clip | sequence"));
    }
    if s.jobs().iter().any(|j| j.kind == JOB_KIND && j.running) {
        return Err(bad(CMD, "a dub is already being made"));
    }
    // Before anything is made: the voice.
    let synth = synth_for(s, voice).map_err(|e| bad(CMD, e))?;
    let base = without_dubs(&s.project, cid);
    let comp = base.comp(cid).ok_or(EngineError::NoComp)?;
    let chosen = named.clone().unwrap_or_else(|| s.state.selected_layers.clone());
    let picked = source_clips(&base, comp, Some(&chosen));
    let found = match source {
        "sequence" => source_clips(&base, comp, None),
        "clip" if picked.is_empty() => return Err(bad(CMD, "select a clip with speech first")),
        "clip" => picked,
        _ if picked.is_empty() => source_clips(&base, comp, None),
        _ => picked,
    };
    if found.is_empty() {
        return Err(bad(CMD, "there's no clip with sound to dub (to hear captions or titles spoken, use AI ▸ Read Text Aloud...)"));
    }
    let locked: Vec<String> = found.iter().filter_map(|(id, _)| comp.layer(*id)).filter(|l| l.switches.locked).map(|l| l.name.clone()).collect();
    if !locked.is_empty() {
        return Err(bad(CMD, format!("unlock the clip first: {}", locked.join(", "))));
    }
    // Where the dub goes must be free too: a locked English dub track or
    // earlier dub refused the dub only once it had been spoken.
    if let Some(now) = s.project.comp(cid) {
        let track = now.edit.as_ref().and_then(|e| e.audio_tracks.iter().find(|t| is_dub_track(&t.name, TRACK_NAME) && t.locked));
        let old_locked = dubs(now).iter().any(|(id, _)| now.layer(*id).is_some_and(|l| l.switches.locked));
        if track.is_some() || old_locked {
            return Err(bad(CMD, format!("unlock the {TRACK_NAME} track and its clip first")));
        }
    }
    let clips: Vec<LayerId> = found.iter().map(|(l, _)| *l).collect();
    let keys: BTreeSet<SourceKey> = found.iter().map(|(_, k)| *k).collect();
    let span = span_of(comp, &clips);
    let fps = comp.frame_rate.as_f64().max(1.0);
    let set = Settings { voice, speed, keep_background };
    let dir = dub_dir(s);
    // The English lines: a translated caption track's, else recognised in the job.
    let (lines, recognise) = match translation_track(comp, &keys) {
        Some(t) => {
            let lines = speakable(lines_of(&base, comp, &t, Some(&keys), span));
            if lines.is_empty() {
                return Err(bad(CMD, format!("the English captions (“{}”) have no words over these clips", t.name)));
            }
            (lines, None)
        }
        None => {
            let asked = str_p(p, "model").map(|m| m.trim().trim_start_matches("whisper-").to_string()).filter(|m| !m.is_empty());
            if let Some(model) = asked.as_deref().filter(|m| !tr::MODELS.contains(m)) {
                return Err(bad(CMD, format!("model: large-v3|medium, not `{model}`")));
            }
            let rec = speech::recognizer().ok_or_else(|| bad(CMD, "speech recognition isn't available here (it runs in Hollistic's AI engine)"))?;
            rec.check().map_err(|e| bad(CMD, e))?;
            let listed = rec.models();
            // None asked for: medium on a card under 8 GB, else large-v3 (whichever is
            // installed when the other isn't), as Translate to English chooses.
            let model =
                asked.unwrap_or_else(|| super::translate::default_model(vram, |m| listed.iter().any(|(name, have, _)| *name == m && *have)).to_string());
            if !listed.is_empty() && !listed.iter().any(|(m, have, _)| *m == model && *have) {
                let mb = listed.iter().find(|(m, ..)| *m == model).map_or(tr::MODEL_MB, |(_, _, mb)| *mb);
                return Err(bad(CMD, format!("{}{:.1} GB download first (Whisper {model}).", super::translate::NOT_DOWNLOADED, f64::from(mb) / 1000.0)));
            }
            let req = Request {
                wav: Default::default(),
                model,
                language: None,
                hotwords: vec![],
                verbatim: false,
                align: false,
                quality: String::new(),
                translate: true,
                precision: super::whisper_precision(),
            };
            let mut todo = needs(&base, comp, &clips, Again::Yes, &req);
            let cache = cache_dir(s);
            let mut cached: Vec<(ItemId, u32, Transcript)> = vec![];
            if let Some(d) = cache.as_ref() {
                todo.retain(|n| {
                    let path = d.join(cache_name(&n.footage, n.track, &req));
                    let Some(t) = std::fs::read_to_string(&path).ok().and_then(|x| serde_json::from_str::<Transcript>(&x).ok()) else { return true };
                    if n.spans.iter().all(|(a, b)| t.covers(*a, *b)) {
                        cached.push((n.item, n.track, t));
                        false
                    } else {
                        true
                    }
                });
            }
            (vec![], Some((rec, req, todo, cached, cache)))
        }
    };
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let label = format!("Dub to English ({})", voice.name);
    s.spawn_task(JOB_KIND, label, wait, move |ctl| {
        let share = if recognise.is_some() { 0.4 } else { 0.0 };
        let lines = match recognise {
            None => lines,
            Some((rec, req, todo, mut results, cache)) => {
                if !todo.is_empty() {
                    ctl.message("Translating the speech".to_string());
                    let secs: Vec<f64> = todo.iter().map(|n| n.spans.iter().map(|(a, b)| (*b - *a).seconds()).sum()).collect();
                    let tmp = std::env::temp_dir().join("effectcraft-speech");
                    let progress = |k: usize, f: f64, _: &str| ctl.progress((super::job_fraction(&secs, k, f) * share * 1000.0) as u64, 1000);
                    recognise_pieces(footage.as_ref(), &todo, rate, &req, &tmp, rec.as_ref(), &progress, &mut |k, got| {
                        let Some(need) = todo.get(k) else { return };
                        match got {
                            Got::Piece(t, _) => write_cache(cache.as_deref(), need, &req, &t),
                            Got::Need(t, _) => {
                                write_cache(cache.as_deref(), need, &req, &t);
                                results.push((need.item, need.track, t));
                            }
                        }
                    })?;
                }
                let lines = speakable(lines_from(&base, cid, &results, &keys, span));
                if lines.is_empty() {
                    return Err("no English speech was found in these clips".to_string());
                }
                lines
            }
        };
        if ctl.cancelled() {
            return Err(crate::render_queue::CANCELLED.to_string());
        }
        ctl.message("Speaking the English lines".to_string());
        let r = dub::render(&lines, set.voice, set.speed, synth.as_ref(), &mut |i, n| {
            // The progress line says where the voice runs once it knows.
            if let Some(on) = synth.spoken_on() {
                ctl.message(format!("Speaking the English lines {on}"));
            }
            ctl.progress(((share + (1.0 - share) * i as f64 / n.max(1) as f64) * 1000.0) as u64, 1000)
        });
        #[cfg(not(target_arch = "wasm32"))]
        dub::kokoro::unload();
        let r = r.map_err(|e| if e == dub::render::CANCELLED { crate::render_queue::CANCELLED.to_string() } else { e })?;
        // The clip starts on a frame: the audio starts that much earlier, with silence.
        let start = (r.start * fps).floor() / fps;
        let pad = ((r.start - start).max(0.0) * f64::from(dub::RATE)).round() as usize;
        let faster = r.placed.iter().filter(|p| p.speed > set.speed + 1e-6).count();
        let path = write_wav(&dir, TRACK_NAME, pad, &r.samples)?; // Hollistic: the silence written, not copied in
        let made = Made { path, start, seconds: r.seconds(), lines: r.placed.len(), faster, on: synth.spoken_on() };
        let apply: Apply = Box::new(move |s: &mut Session| finish(s, cid, clips, set, made));
        Ok(apply)
    })
}

// ---------------------------------------------------------------- info and the voice download

/// `captions.dubInfo`: what the dialog shows.
fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let voice = dub::voice(str_p(p, "voice").unwrap_or(dub::DEFAULT_VOICE)).unwrap_or(&dub::VOICES[0]);
    let ready = synth_for(s, voice);
    let cid = comp_id(s, p).ok();
    let comp = cid.and_then(|c| s.project.comp(c));
    let selected = comp.map(|c| source_clips(&s.project, c, Some(&s.state.selected_layers)).len()).unwrap_or(0);
    let all = comp.map(|c| source_clips(&s.project, c, None)).unwrap_or_default();
    let keys: BTreeSet<SourceKey> = all.iter().map(|(_, k)| *k).collect();
    let translated = comp.and_then(|c| translation_track(c, &keys)).map(|t| t.name);
    let running = s.jobs().into_iter().find(|j| j.kind == JOB_KIND && j.running);
    #[cfg(not(target_arch = "wasm32"))]
    let download = models_root(s).map(|r| {
        let d = dub::kokoro::package_dir(&r);
        let left: u64 =
            dub::kokoro::package_files().iter().filter(|f| !std::fs::metadata(d.join(f.name)).is_ok_and(|m| m.len() == f.size)).map(|f| f.size).sum();
        json!({"folder": d.to_string_lossy(), "bytes": left})
    });
    #[cfg(target_arch = "wasm32")]
    let download: Option<Value> = None;
    Ok(json!({
        "voices": dub::VOICES.iter().map(|v| json!({"id": v.id, "name": v.name})).collect::<Vec<_>>(),
        "voice": voice.id,
        "ready": ready.is_ok(),
        "why": ready.err(),
        "download": download,
        "sequence": comp.is_some_and(|c| c.edit.is_some()),
        "selectedClips": selected,
        "clips": all.len(),
        "translation": translated,
        "separator": effectcraft_effects::audio_rack::cached::separator().is_some(),
        "dubbed": comp.map(|c| !dubs(c).is_empty()).unwrap_or(false),
        "running": running.is_some(),
        "progress": running.as_ref().and_then(|j| j.fraction),
        "message": running.as_ref().map(|j| j.message.clone()),
        "job": running.map(|j| j.id),
        "speed": [dub::MIN_SPEED, dub::MAX_SPEED],
    }))
}

/// `captions.dubVoice.download`: FilmCraft's Kokoro package (pinned files, SHA-256 checked) into
/// `kokoro-82m` in the models folder, with the system's curl, in the background. Only when asked.
fn download(s: &mut Session, p: &Value) -> Result<Value> {
    const D: &str = "captions.dubVoice.download";
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, p);
        Err(bad(D, "the voice model is for the desktop app"))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let root = models_root(s).ok_or_else(|| bad(D, "there is no folder to keep the voice in (Help ▸ AI Add-ons ▸ Change folder…)"))?;
        if s.jobs().iter().any(|j| j.kind == JOB_KIND && j.running) {
            return Err(bad(D, "already busy: wait for it to finish"));
        }
        let dir = dub::kokoro::package_dir(&root);
        let todo: Vec<&'static dub::kokoro::ModelFile> =
            dub::kokoro::package_files().iter().filter(|f| !std::fs::metadata(dir.join(f.name)).is_ok_and(|m| m.len() == f.size)).collect();
        if todo.is_empty() {
            return Ok(json!({"downloaded": 0, "toast": "The English voice model is already here"}));
        }
        let total: u64 = todo.iter().map(|f| f.size).sum();
        let wait = b_p(p, "wait").unwrap_or(false);
        s.spawn_task(JOB_KIND, format!("Getting the English voice ({} MB)", total / 1_000_000), wait, move |ctl| {
            std::fs::create_dir_all(&dir).map_err(|e| format!("can't make {}: {e}", dir.display()))?;
            let mut done = 0u64;
            for f in &todo {
                if !ctl.progress(done, total) {
                    return Err(crate::render_queue::CANCELLED.to_string());
                }
                ctl.message(format!("Downloading {}", f.name));
                // The shared verified download (size and SHA-256 checked while streaming, a
                // full disk said plainly, the part file removed on any failure).
                let dest = dir.join(f.name);
                let job = effectcraft_components::fetch::Fetch { url: f.url, dest: &dest, size: f.size, sha256: f.sha256 };
                effectcraft_components::fetch::fetch(&job, &|| false, &mut |_, _, _| {}).map_err(|e| format!("{}: {e}", f.name))?;
                done += f.size;
            }
            ctl.progress(total, total);
            let n = todo.len();
            let apply: Apply = Box::new(move |_: &mut Session| Ok(json!({"downloaded": n, "toast": "The English voice model is ready"})));
            Ok(apply)
        })
    }
}

pub(super) fn has_sequence(s: &Session) -> std::result::Result<(), String> {
    crate::commands::has_comp(s)?;
    if s.active_comp().is_some_and(|c| c.edit.is_some()) { Ok(()) } else { Err("open a sequence in the Edit view".into()) }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "captions.dubToEnglish",
            "Dub to English...",
            [],
            None,
            "{comp?, source?: clip|sequence (default: the selected clips with sound, else the sequence), layers?, voice?: heart|bella|nicole|michael|fenrir|puck (heart), speed?: 0.8..1.25 (1), keepBackground? (true: the original voice is separated out with Voice Isolation ▸ Background, or turned down 15 dB without the AI engine; false: the original sound is muted), model?: large-v3|medium (when there is no English caption track), wait?} → {layer, item, lane, path, start, seconds, lines, spedUp, original: separated|lowered|muted, replaced}. Speaks the English lines (an English caption track's, else recognised with Whisper's translate task) with a Kokoro voice on an audio track named English dub, each line at its time (a line too long for its room is sped up to 1.35x, then overlaps slightly). In the background (Cancel changes nothing); one undo step; running it again replaces the dub. Needs the Kokoro-82M voice model (captions.dubVoice.download)",
            has_sequence,
            dub_to_english
        ),
        query!("captions.dubInfo", "Dub to English Info", "{comp?, voice?}", info),
        cmd!(
            "captions.dubVoice.download",
            "Get the English Voice Model",
            [],
            None,
            "{wait?} — Kokoro-82M (about 335 MB, Apache-2.0) and the CMU pronouncing dictionary into kokoro-82m in the models folder, each file checked against its SHA-256 (uses the system curl)",
            crate::commands::always,
            download
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hosts keep `<models>/roto` as the session's folder; the voice is in `<models>/kokoro-82m`.
    #[test]
    fn the_voice_is_looked_for_beside_the_roto_folder() {
        assert_eq!(above_roto(PathBuf::from("models").join("roto")), PathBuf::from("models"));
        assert_eq!(above_roto(PathBuf::from("models")), PathBuf::from("models"));
    }

    #[test]
    fn a_dub_record_puts_back_levels_and_isolation() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "Seq", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        s.execute("layer.newSolid", json!({"color": "#ff0000", "width": 64, "height": 36})).unwrap();
        let cid = s.active_comp_id().unwrap();
        let lid = s.active_comp().unwrap().layers[0].id;
        // Without the property nothing breaks.
        let rec = json!({"levels": [{"layer": lid.0, "was": {"bad": 1}}], "isolated": [{"layer": 999, "effect": 1, "added": true}]});
        let mut p = (*s.project).clone();
        put_back(&mut p, cid, &rec);
        put_back(&mut p, cid, &Value::Null);
        assert_eq!(p, *s.project);
        assert!(dubs(s.active_comp().unwrap()).is_empty());
    }

    /// Hollistic: the streamed WAV is the padded track's file, under the name its bytes had.
    #[test]
    fn the_dub_wav_is_streamed_under_the_same_name() {
        let dir = std::env::temp_dir().join(format!("ec-dub-wav-{}", std::process::id()));
        let samples: Vec<f32> = (0..50_000).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        let mut padded = vec![0f32; 1234];
        padded.extend_from_slice(&samples);
        let bytes = dub::wav_bytes(&padded, dub::RATE).unwrap();
        let p = write_wav(&dir, TRACK_NAME, 1234, &samples).unwrap();
        assert_eq!(p, dir.join(format!("{TRACK_NAME} {:016x}.wav", fnv(&bytes))));
        assert_eq!(std::fs::read(&p).unwrap(), bytes);
        assert_eq!(write_wav(&dir, TRACK_NAME, 1234, &samples).unwrap(), p, "again: the same file");
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left.len(), 1, "no part file left: {left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
