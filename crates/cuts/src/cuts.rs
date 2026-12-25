//! The pure parts of the cut engine and Edit ▸ Remove Silence / Remove Filler
//! Words (moved out of `effectcraft-engine`'s `commands/cuts.rs`, which keeps the specs, the
//! parsers, the decoding loop and the `Session` code, and re-exports what callers name).
//!
//! - [`CutOpts`], [`ApplyAs`], [`Join`], [`CutReport`]: what a cut does and reports.
//! - [`Source`] / [`sources`]: the clips whose own audio is measured.
//! - The per-file silence envelope store ([`missing_seconds`], [`begin`], [`fill`],
//!   [`with_envelope`]): a 10 ms RMS envelope per footage file and audio track, kept for the
//!   process and filled only where clips use the file.
//! - [`comp_fillers`] / [`fillers_for`]: the filler hits of a comp (comp time).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

use effectcraft_captions::fillers::{self, FillerOpts, Hit};
use effectcraft_captions::silence::{self, Envelope};
use effectcraft_project::{Comp, Footage, ItemId, ItemKind, LayerId, LayerSource, Project};
use effectcraft_time::Tick;

/// What happens to the ranges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ApplyAs {
    /// Cut and close the gaps.
    #[default]
    Delete,
    /// Split and switch the middles off (gaps stay).
    Disable,
    /// Comp markers over the ranges; nothing is cut.
    Markers,
}

/// How kept pieces meet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Join {
    #[default]
    Jump,
    /// Every second kept piece of a clip is scaled up 8 % (clips with Scale keys are left alone).
    PunchIn,
    /// A short dissolve over the join (the head plays on into the removed range underneath).
    Dissolve,
}

#[derive(Clone, Debug, Default)]
pub struct CutOpts {
    pub apply: ApplyAs,
    pub join: Join,
    /// Marker comment for [`ApplyAs::Markers`].
    pub marker: String,
}

/// What a cut did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CutReport {
    pub cuts: usize,
    pub removed: Tick,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ---------------------------------------------------------------- silence envelopes

/// A footage file's audio track.
type EnvKey = (String, u32);

struct EnvEntry {
    /// (size, modified seconds) of the file when analysed: a changed file starts over.
    stamp: (u64, u64),
    env: Envelope,
}

fn envelopes() -> &'static Mutex<HashMap<EnvKey, EnvEntry>> {
    static ENV: OnceLock<Mutex<HashMap<EnvKey, EnvEntry>>> = OnceLock::new();
    ENV.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Files whose envelopes are kept at most (each ≈ 1.4 MB per hour of audio).
const MAX_FILES: usize = 64;

fn stamp(path: &str) -> (u64, u64) {
    std::fs::metadata(path)
        .map(|m| (m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0)))
        .unwrap_or((0, 0))
}

/// One clip's audio to analyse: its footage and the media span it plays.
#[derive(Clone)]
pub struct Source {
    pub layer: LayerId,
    pub item: ItemId,
    pub footage: Footage,
    pub track: u32,
    /// Media seconds the clip plays, `[a, b)`.
    pub span: (f64, f64),
}

impl Source {
    fn key(&self) -> EnvKey {
        (self.footage.path.clone(), self.track)
    }
}

/// The clips of `ids` (or every clip of the comp when empty) whose own audio Remove Silence
/// measures: unlocked footage layers with sound, playing forwards.
pub fn sources(p: &Project, comp: &Comp, ids: &[LayerId]) -> Vec<Source> {
    sources_with(p, comp, ids, false)
}

/// [`sources`] for sound that is only listened to (Cut to Active Speaker's
/// voices): locked clips count too (a locked microphone track was refused).
pub fn heard_sources(p: &Project, comp: &Comp, ids: &[LayerId]) -> Vec<Source> {
    sources_with(p, comp, ids, true)
}

fn sources_with(p: &Project, comp: &Comp, ids: &[LayerId], locked: bool) -> Vec<Source> {
    comp.layers
        .iter()
        .filter(|l| ids.is_empty() || ids.contains(&l.id))
        .filter(|l| l.switches.audio && (locked || !l.switches.locked) && l.stretch > 0.0 && l.out_point > l.in_point)
        .filter_map(|l| {
            let LayerSource::Footage { item } = &l.source else { return None };
            let Some(ItemKind::Footage(f)) = p.item(*item).map(|i| &i.kind) else { return None };
            if !f.has_audio || f.missing {
                return None;
            }
            let (a, b) = (l.layer_time(l.in_point).seconds(), l.layer_time(l.out_point).seconds());
            let end = f.duration.seconds();
            let span = (a.max(0.0), if end > 0.0 { b.min(end) } else { b });
            (span.1 > span.0).then(|| Source { layer: l.id, item: *item, footage: f.clone(), track: effectcraft_project::audio_tracks::layer_track(l), span })
        })
        .collect()
}

/// Seconds of audio not analysed yet for `srcs`.
pub fn missing_seconds(srcs: &[Source]) -> f64 {
    let map = lock(envelopes());
    srcs.iter()
        .map(|s| match map.get(&s.key()).filter(|e| e.stamp == stamp(&s.footage.path)) {
            Some(e) => silence::total(&e.env.missing(s.span.0, s.span.1)),
            None => s.span.1 - s.span.0,
        })
        .sum()
}

/// Start analysing `s`: drop its envelope when the file changed (and the oldest file's when the
/// store is full), and return the media spans `[a, b)` (seconds) not measured yet.
pub fn begin(s: &Source) -> Vec<(f64, f64)> {
    let (key, st) = (s.key(), stamp(&s.footage.path));
    let mut map = lock(envelopes());
    if map.get(&key).is_some_and(|e| e.stamp != st) {
        map.remove(&key);
    }
    if !map.contains_key(&key)
        && map.len() >= MAX_FILES
        && let Some(k) = map.keys().next().cloned()
    {
        map.remove(&k);
    }
    let e = map.entry(key).or_insert_with(|| EnvEntry { stamp: st, env: Envelope::default() });
    e.env.missing(s.span.0, s.span.1)
}

/// Add the mono samples `mono` (at `rate`), starting at media second `t`, to `s`'s envelope.
pub fn fill(s: &Source, t: f64, mono: &[f32], rate: u32) {
    if let Some(e) = lock(envelopes()).get_mut(&s.key()) {
        e.env.fill(t, mono, rate);
    }
}

/// Run `f` on `s`'s measured envelope (`None`: not measured).
pub fn with_envelope<R>(s: &Source, f: impl FnOnce(Option<&Envelope>) -> R) -> R {
    f(lock(envelopes()).get(&s.key()).map(|e| &e.env))
}

// ---------------------------------------------------------------- filler words

/// One hit of one clip, comp time.
pub struct CompHit {
    pub id: String,
    pub layer: LayerId,
    pub hit: Hit,
    pub range: (Tick, Tick),
}

/// The filler hits of `srcs` (comp time, clamped to each clip) and the clips without a
/// transcript.
pub fn comp_fillers(comp: &Comp, srcs: &[Source], o: &FillerOpts) -> (Vec<CompHit>, Vec<LayerId>) {
    let mut out: Vec<CompHit> = vec![];
    let mut untranscribed = vec![];
    for s in srcs {
        let Some(l) = comp.layer(s.layer) else { continue };
        let (a, b) = (Tick::from_seconds_f64(s.span.0), Tick::from_seconds_f64(s.span.1));
        let Some(t) = s.footage.transcripts.get(&s.track).filter(|t| !t.missing(a, b).iter().any(|(x, y)| *y - *x > Tick::from_seconds_f64(0.25))) else {
            untranscribed.push(s.layer);
            continue;
        };
        for hit in with_envelope(s, |env| fillers::find(t, env, a, b, o)) {
            let range = (l.comp_time(hit.start).max(l.in_point), l.comp_time(hit.end).min(l.out_point));
            // A linked pair playing the same audio finds everything twice.
            if range.1 <= range.0 || out.iter().any(|h| h.range == range) {
                continue;
            }
            out.push(CompHit { id: format!("{}:{}", l.id.0, hit.at.0), layer: l.id, hit, range });
        }
    }
    out.sort_by_key(|h| h.range.0);
    (out, untranscribed)
}

/// The filler hits of every clip of comp `cid` (comp seconds, by start) as
/// `edit.fillerPreview {scope: "all"}` finds them with its defaults: a pure scan of the project, so
/// the Captions panel's Transcript tab runs it on a worker thread (`Session` is not `Send`).
pub fn fillers_for(project: &Project, cid: ItemId) -> Vec<(f64, f64)> {
    let Some(comp) = project.comp(cid) else { return vec![] };
    let srcs = sources(project, comp, &[]);
    let (hits, _) = comp_fillers(comp, &srcs, &FillerOpts::default());
    hits.iter().map(|h| (h.range.0.seconds(), h.range.1.seconds())).collect()
}
