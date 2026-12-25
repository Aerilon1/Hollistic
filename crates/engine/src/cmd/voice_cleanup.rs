//! Hollistic: Clean Up Voice (Layer ▸ Audio ▸ Clean Up Voice..., Edit ▸ Clean Up, the Edit
//! timeline's clip menu): one command for the "record, normalise, denoise, cut the silences,
//! EQ" routine of a voice recording, built from what the editor already has
//! ([`effectcraft_audio::voice`] holds the recipe and the order, and why).
//!
//! - `audio.cleanUpVoice`: a background job on a working copy of the composition (Remove
//!   Silence's cut engine, Noise Reduction with a learned profile or Voice Isolation, an EQ and a
//!   Limiter on every piece, the loudness measured after all of them), then **one undo step**
//!   that puts the copy in place. Everything it adds is an effect named "Clean Up Voice: …" that
//!   can be switched off or deleted later; the cuts are ordinary cuts.
//! - `audio.cleanUpVoice.analyze`: measures what the dialog shows (the clips' level envelope,
//!   their loudness as they play now).
//! - `audio.cleanUpVoice.preview`: the dialog's live numbers (noise floor, suggested threshold,
//!   how many pauses and how much time the silence step removes, the noise sample).
//! - `audio.cleanUpVoice.compare`: switches the added effects off or on (an A/B while playing).

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use effectcraft_audio::measure;
use effectcraft_audio::normalize::MeasuringCopy;
use effectcraft_audio::voice::{self as v, NoiseMode, Recipe};
use effectcraft_captions::silence::{Envelope, HOP, SilenceOpts};
use effectcraft_cuts::cuts::{self, Source, missing_seconds, sources};
use effectcraft_effects::audio_restore::{self as ar, Profile};
use effectcraft_effects::{audio_dyn, audio_eq, audio_fx, audio_voice};
use effectcraft_project::build::Ids;
use effectcraft_project::{Comp, ItemId, LayerId, Project};
use effectcraft_render::audio::processed_audio as pa;
use effectcraft_render::{ExprHost, FootageSource, LayerCache};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::cuts::{ApplyAs, CutOpts, Join, analyse, comp_silence, cut_in_project, cut_targets, frame_ranges};
use super::edit_tracks::expand_links;
use super::{CommandSpec, b_p, bad, frontend, has_comp, layers_p};
use crate::jobs::Apply;
use crate::tracking::lock;
use crate::{EngineError, Result, Session, cmd, query};

pub const CMD: &str = "audio.cleanUpVoice";
pub const ANALYZE: &str = "audio.cleanUpVoice.analyze";
pub const PREVIEW: &str = "audio.cleanUpVoice.preview";
pub const COMPARE: &str = "audio.cleanUpVoice.compare";
pub const DIALOG: &str = "audio.cleanUpVoiceDialog";
/// The background jobs' kinds (the dialog finds its progress by them).
pub const JOB_KIND: &str = "voiceCleanup";
pub const ANALYZE_KIND: &str = "voiceCleanupAnalyze";

/// The rate everything is measured at.
const RATE: u32 = 48_000;
/// The noise sample's length (seconds).
const SAMPLE_SECONDS: f64 = 0.5;
/// Without a level envelope (a precomp layer), the noise sample is searched in this much audio.
const SEARCH_SECONDS: f64 = 120.0;
/// Kept pieces shorter than this between two cuts go too (a breath, a click).
const MIN_KEEP: f64 = 0.2;

// ---------------------------------------------------------------- per-session results

/// Identifies a session within the process: its layer cache is its own `Arc` (as `audio.rs`).
fn session_key(s: &Session) -> usize {
    Arc::as_ptr(&s.layer_cache) as *const () as usize
}

/// What the dialog shows: the last measurement of the clips "before", and the last result.
#[derive(Clone)]
struct Stored {
    comp: u64,
    layers: Vec<u64>,
    revision: u64,
    value: Value,
    owner: Weak<LayerCache>,
}

static BEFORE: Mutex<BTreeMap<usize, Stored>> = Mutex::new(BTreeMap::new());
static LAST: Mutex<BTreeMap<usize, Stored>> = Mutex::new(BTreeMap::new());

fn store(map: &Mutex<BTreeMap<usize, Stored>>, s: &Session, comp: ItemId, layers: &[LayerId], revision: u64, value: Value) {
    let mut m = lock(map);
    m.retain(|_, st| st.owner.strong_count() > 0);
    let mut layers: Vec<u64> = layers.iter().map(|l| l.0).collect();
    layers.sort_unstable();
    m.insert(session_key(s), Stored { comp: comp.0, layers, revision, value, owner: Arc::downgrade(&s.layer_cache) });
}

fn stored(map: &Mutex<BTreeMap<usize, Stored>>, s: &Session) -> Option<Stored> {
    lock(map).get(&session_key(s)).cloned()
}

/// The last result in composition `comp` (with the revision it left the project at, so running
/// the same clean-up again is told apart). Unlike the preview it needs no clip: the clean-up may
/// have cut away every clip the dialog was opened on.
pub fn last(s: &Session, comp: u64) -> Option<(u64, Value)> {
    stored(&LAST, s).filter(|b| b.comp == comp).map(|b| (b.revision, b.value))
}

// ---------------------------------------------------------------- the clips

/// The clips a call works on: `(comp, the clips that sound, every clip they cut with)`. The
/// selection (or `layers`) link-expanded in a sequence (a video clip's own sound counts), locked
/// ones and buses left out.
fn targets(s: &Session, p: &Value, c: &str) -> Result<(ItemId, Vec<LayerId>, Vec<LayerId>)> {
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = if comp.edit.is_some() { expand_links(comp, &ids) } else { ids };
    let all = cut_targets(comp, &ids);
    let voice: Vec<LayerId> = all.iter().copied().filter(|id| comp.layer(*id).is_some_and(|l| effectcraft_render::audio::audible(&s.project, l))).collect();
    if voice.is_empty() {
        return Err(bad(c, "select a clip with sound (unlocked)"));
    }
    Ok((cid, voice, all))
}

/// The span `[first in, last out)` of `ids` within the comp.
fn span_of(comp: &Comp, ids: &[LayerId]) -> Option<(Tick, Tick)> {
    let (a, b) = ids.iter().filter_map(|id| comp.layer(*id)).fold((Tick::MAX, Tick::MIN), |(a, b), l| (a.min(l.in_point), b.max(l.out_point)));
    let (a, b) = (a.max(Tick::ZERO), b.min(comp.duration));
    (b > a).then_some((a, b))
}

/// The measured 10 ms levels of `srcs` over the spans they play.
fn window_levels(srcs: &[Source]) -> Vec<f32> {
    let mut out = Vec::new();
    for s in srcs {
        cuts::with_envelope(s, |e| {
            if let Some(e) = e {
                let (i0, i1) = (Envelope::index(s.span.0), Envelope::index(s.span.1));
                out.extend(e.db.get(i0..i1.min(e.db.len())).unwrap_or(&[]).iter().copied());
            }
        });
    }
    out
}

/// The quietest half second of a clip from its level envelope, in comp time.
fn quietest_from_envelope(comp: &Comp, src: &Source) -> Option<(Tick, Tick)> {
    let l = comp.layer(src.layer)?;
    let n = (SAMPLE_SECONDS / HOP).round() as usize;
    let (i0, i1) = (Envelope::index(src.span.0), Envelope::index(src.span.1));
    let start = cuts::with_envelope(src, |e| e.and_then(|e| v::quietest_run(e.db.get(i0..i1.min(e.db.len()))?, n)))?;
    let media = (i0 + start) as f64 * HOP;
    let (x, y) = (l.comp_time(Tick::from_seconds_f64(media)), l.comp_time(Tick::from_seconds_f64(media + SAMPLE_SECONDS)));
    let (a, b) = (x.min(y).max(l.in_point), x.max(y).min(l.out_point));
    (b > a).then_some((a, b))
}

/// Layer `lid`'s own sound (before its effects) over comp time `[a, b)` at [`RATE`].
fn raw_audio(project: &Project, footage: &dyn FootageSource, expr: Option<&dyn ExprHost>, cid: ItemId, lid: LayerId, a: Tick, b: Tick) -> Vec<f32> {
    let r = i64::from(RATE);
    let frames = usize::try_from(b.to_units_floor(r).saturating_sub(a.to_units_floor(r))).unwrap_or(0).min(RATE as usize * SEARCH_SECONDS as usize);
    effectcraft_render::audio::layer_audio_until(project, footage, expr, cid, lid, 0, a, frames, RATE)
}

/// The noise sample of layer `lid` (comp time): its quietest half second by its envelope, else
/// by its first [`SEARCH_SECONDS`] of sound.
fn auto_sample(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    lid: LayerId,
    srcs: &[Source],
) -> Option<(Tick, Tick)> {
    let comp = project.comp(cid)?;
    if let Some(src) = srcs.iter().find(|s| s.layer == lid)
        && let Some(span) = quietest_from_envelope(comp, src)
    {
        return Some(span);
    }
    let l = comp.layer(lid)?;
    let end = l.out_point.min(l.in_point + Tick::from_seconds_f64(SEARCH_SECONDS));
    let audio = raw_audio(project, footage, expr, cid, lid, l.in_point, end);
    let (start, len) = ar::quietest_span(&audio, RATE, SAMPLE_SECONDS)?;
    let at = |f: usize| l.in_point + Tick::from_seconds_f64(f as f64 / f64::from(RATE));
    Some((at(start), at(start + len)))
}

/// Whether the Voice Isolation model (DeepFilterNet3, "Fast") is on disk.
///
/// The Voice isolation add-on's state when the app has a download manager; else the files in
/// the models folder. Without a models folder the answer is "unknown" (`None`): the job then tries
/// and names a missing model.
pub fn voice_isolation_installed(s: &Session) -> Option<bool> {
    if let (Some(m), Some(c)) = (crate::commands::setup_components::manager(), effectcraft_components::component("voice-isolation")) {
        return Some(m.installed(c));
    }
    let dir = s.models_dir.as_ref()?;
    // The desktop app points `models_dir` at the models folder's `roto` subfolder (Roto Brush's
    // models); the add-on's files are in the models folder itself.
    let roots = [Some(dir.as_path()), dir.file_name().filter(|n| n.eq_ignore_ascii_case("roto")).and(dir.parent())];
    Some(roots.iter().flatten().any(|r| {
        let d = r.join("audio").join("dfn3");
        ["enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini"].iter().all(|f| d.join(f).is_file())
    }))
}

// ---------------------------------------------------------------- the effects

/// Add a "Clean Up Voice: …" effect `id` named `name` to `fx` at `at` (`None`: the end) with
/// `values`; its uid.
fn add_effect(
    fx: &mut effectcraft_project::PropGroup,
    next: &mut u64,
    id: &str,
    name: &str,
    at: Option<usize>,
    values: &[(&str, effectcraft_project::Value)],
) -> Result<u64> {
    let spec = effectcraft_effects::lookup(id).ok_or_else(|| bad(CMD, format!("the effect {id} is missing from this build")))?;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(next), name, [64.0, 64.0]);
    for (k, val) in values {
        if let Some(pr) = g.prop_mut(k) {
            pr.keys.clear();
            pr.value = val.clone();
        }
    }
    let uid = g.uid;
    match at {
        Some(i) if i <= fx.children.len() => fx.children.insert(i, g.into()),
        _ => fx.children.push(g.into()),
    }
    Ok(uid)
}

/// Put the recipe's effects on layer `lid` (replacing those of an earlier run): noise reduction
/// (or Voice Isolation) and the EQ first among its audio effects (Noise Reduction is then keyed by
/// the file, so its processed sound survives every cut and trim), the Limiter last.
fn install(proj: &mut Project, cid: ItemId, lid: LayerId, r: &Recipe, profile: Option<&Profile>) -> Result<()> {
    let mut next = proj.next_id;
    {
        let l = proj.comp_mut(cid).and_then(|c| c.layer_mut(lid)).ok_or(EngineError::NoComp)?;
        let fx = l.props.sub_mut("effects").ok_or_else(|| bad(CMD, format!("{} can't hold effects", l.name)))?;
        fx.children.retain(|c| !c.as_group().is_some_and(|g| g.name.starts_with(v::TAG)));
        let first_audio = fx.children.iter().position(|c| c.as_group().is_some_and(|g| audio_fx::is_audio_effect(&g.match_id))).unwrap_or(fx.children.len());
        let mut at = first_audio;
        match r.noise {
            NoiseMode::Learn => {
                let mut vals = v::noise_values(r.strength);
                vals.push((ar::PROFILE, effectcraft_project::Value::Str(profile.map(Profile::to_json).unwrap_or_default())));
                add_effect(fx, &mut next, ar::NOISE_ID, v::NOISE_NAME, Some(at), &vals)?;
                at += 1;
            }
            NoiseMode::Ai => {
                add_effect(fx, &mut next, audio_voice::ID, v::NOISE_NAME, Some(at), &v::isolation_values(r.strength))?;
                at += 1;
            }
            NoiseMode::Off => {}
        }
        let bands = v::eq_bands(r);
        if !bands.is_empty() {
            add_effect(fx, &mut next, audio_eq::ID, v::EQ_NAME, Some(at), &v::eq_values(&bands))?;
        }
        if let Some((_, ceiling)) = r.loudness {
            add_effect(fx, &mut next, audio_dyn::LIMITER_ID, v::LOUDNESS_NAME, None, &v::limiter_values(0.0, ceiling))?;
        }
    }
    proj.next_id = next;
    Ok(())
}

/// Set the Limiter input gain of the recipe's Limiter on `pieces`.
fn set_gain(proj: &mut Project, cid: ItemId, pieces: &[LayerId], gain: f64) {
    let Some(c) = proj.comp_mut(cid) else { return };
    for l in c.layers.iter_mut().filter(|l| pieces.contains(&l.id)) {
        let Some(fx) = l.props.sub_mut("effects") else { continue };
        for g in fx.children.iter_mut().filter_map(|c| c.as_group_mut()).filter(|g| g.name == v::LOUDNESS_NAME) {
            if let Some(pr) = g.prop_mut("inputGain") {
                pr.keys.clear();
                pr.value = effectcraft_project::Value::Scalar(v::clamp_gain(gain));
            }
        }
    }
}

// ---------------------------------------------------------------- the loudness gain

/// At most this many measurements of the processed sound after the first one.
const LOUDNESS_PASSES: u64 = 5;
/// The loudness gain is close enough this near the target (LU).
const LOUDNESS_CLOSE: f64 = 0.15;
/// The most loudness the Limiter may take away by holding peaks back (LU): beyond it the voice
/// is squashed, so the gain stays lower and the result says the target was not reached.
const MAX_LIMITER_LOSS: f64 = 3.0;

/// The gain [`fit_gain`] chose and the last measurement of the processed sound at it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    gain: f64,
    /// `(integrated LUFS, true peak dBTP)` measured with `gain` applied (`None`: too quiet).
    after: Option<(f64, Option<f64>)>,
    /// The gain was held back below what the target needs (squashing, the ceiling, the range).
    held: bool,
}

impl Fit {
    fn reached(&self, target: f64, ceiling: f64) -> bool {
        self.after.is_some_and(|(l, tp)| (target - l).abs() <= 0.5 && tp.is_none_or(|t| t <= ceiling + 0.01))
    }

    /// What the result says when the target or the ceiling was not met.
    fn note(&self, target: f64, ceiling: f64, measured: f64) -> Option<String> {
        let (l, tp) = self.after?;
        if let Some(t) = tp.filter(|t| *t > ceiling + 0.01) {
            return Some(format!("the peaks reach {t:.1} dBTP where clips play together, over the {ceiling:.1} dBTP ceiling: lower one of them"));
        }
        if (target - l).abs() <= 0.5 {
            return None;
        }
        Some(if (target - measured).abs() > v::MAX_GAIN_DB {
            format!("the recording is {:.0} dB away from the target: the gain stops at {} dB ({l:.1} LUFS)", (target - measured).abs(), v::MAX_GAIN_DB)
        } else if self.held && l < target {
            format!("the loudness stops at {l:.1} LUFS, short of {target:.1}: louder would squash the voice against the {ceiling:.1} dBTP ceiling")
        } else {
            format!("the loudness ends at {l:.1} LUFS, not exactly {target:.1}")
        })
    }
}

/// The Limiter input gain that brings the processed sound (measured at `measured` LUFS without
/// it) to `target` LUFS with its true peak at or under `ceiling`. `measure(gain, pass)` applies
/// the gain and measures the result (integrated, true peak); the Limiter holding peaks back
/// lowers the loudness, and clips that overlap can add up past the ceiling, so the gain is
/// corrected from measurements (at most [`LOUDNESS_PASSES`]) and the last one is reported. The
/// gain is never raised where the Limiter would take more than [`MAX_LIMITER_LOSS`] away.
fn fit_gain(
    measured: f64,
    target: f64,
    ceiling: f64,
    mut measure: impl FnMut(f64, u64) -> std::result::Result<Option<(f64, Option<f64>)>, String>,
) -> std::result::Result<Fit, String> {
    let mut gain = v::clamp_gain(target - measured);
    let mut held = (target - measured).abs() > v::MAX_GAIN_DB;
    // The highest gain allowed so far (lowered by squashing or overs, never raised again).
    let mut cap = v::MAX_GAIN_DB;
    let mut after = None;
    for k in 0..LOUDNESS_PASSES {
        let Some((l, tp)) = measure(gain, k)? else {
            after = None;
            break;
        };
        after = Some((l, tp));
        let over = tp.map_or(0.0, |t| t - ceiling);
        let loss = measured + gain - l;
        let mut next = gain + (target - l);
        if loss > MAX_LIMITER_LOSS {
            cap = cap.min(gain - (loss - MAX_LIMITER_LOSS));
        }
        if over > 0.0 {
            cap = cap.min(gain - over - 0.05);
        }
        if next > cap {
            next = cap;
            held = true;
        }
        let next = v::clamp_gain(next);
        let close = (target - l).abs() < LOUDNESS_CLOSE && over <= 0.0 && loss <= MAX_LIMITER_LOSS;
        if close || (next - gain).abs() < 0.01 {
            break;
        }
        if k + 1 == LOUDNESS_PASSES {
            // Out of passes: keep the measured gain unless it is over the ceiling.
            if over > 0.0 {
                gain = next;
                after = measure(gain, k)?;
            }
            break;
        }
        gain = next;
    }
    Ok(Fit { gain, after, held })
}

// ---------------------------------------------------------------- the job

/// What the job hands to its apply step.
struct Done {
    comp: Comp,
    next_id: u64,
    pieces: Vec<LayerId>,
    report: Value,
}

/// Progress over the job's stages (0 … 1000).
struct Stages<'a> {
    ctl: &'a crate::jobs::TaskCtl,
}

impl Stages<'_> {
    fn at(&self, msg: &str, from: u64, to: u64, done: u64, total: u64) -> bool {
        if !msg.is_empty() {
            self.ctl.message(msg);
        }
        let f = (to.saturating_sub(from) * done.min(total)).checked_div(total).unwrap_or(0);
        self.ctl.progress(from + f, 1000)
    }
    fn check(&self) -> std::result::Result<(), String> {
        if self.ctl.cancelled() { Err(crate::render_queue::CANCELLED.to_string()) } else { Ok(()) }
    }
}

/// The noise profile of the recipe (`Learn`): from the user's sample, else the quietest half
/// second of the first clip that has one. `(None, None)` for the other modes or without a quiet part.
#[allow(clippy::type_complexity)]
fn learn_noise(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    voice: &[LayerId],
    srcs: &[Source],
    r: &Recipe,
) -> std::result::Result<(Option<Profile>, Option<(Tick, Tick)>), String> {
    if r.noise != NoiseMode::Learn {
        return Ok((None, None));
    }
    let comp0 = project.comp(cid).ok_or("the composition is gone")?;
    let mut found = None;
    if let Some((a, b)) = r.noise_sample {
        let (a, b) = (Tick::from_seconds_f64(a), Tick::from_seconds_f64(b));
        found =
            voice.iter().filter_map(|id| comp0.layer(*id)).find(|l| l.in_point < b && l.out_point > a).map(|l| (l.id, a.max(l.in_point), b.min(l.out_point)));
        if found.is_none() {
            return Err("the noise sample is outside the selected clips: select a quiet part of them (or let it find one)".into());
        }
    } else {
        for id in voice {
            if let Some((a, b)) = auto_sample(project, footage, expr, cid, *id, srcs) {
                found = Some((*id, a, b));
                break;
            }
        }
    }
    if let Some((lid, a, b)) = found {
        let audio = raw_audio(project, footage, expr, cid, lid, a, b);
        if !audio.is_empty() {
            return Ok((Some(ar::noise_profile(&audio, RATE)), Some((a, b))));
        }
    }
    Ok((None, None))
}

#[allow(clippy::too_many_arguments)]
fn work(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    voice: &[LayerId],
    all: &[LayerId],
    srcs: &[Source],
    r: &Recipe,
    st: &Stages,
) -> std::result::Result<Done, String> {
    let mut notes: Vec<String> = Vec::new();
    // 0. The clips' level envelope (Remove Silence's, cached for the session).
    analyse(footage, srcs, RATE, &|d, t| st.at("Measuring the audio", 0, 150, d, t))?;
    let comp0 = project.comp(cid).ok_or("the composition is gone")?;
    let levels = v::levels(&window_levels(srcs));
    // The noise sample, from the clips as they are (before any cut).
    if r.noise == NoiseMode::Learn {
        st.at("Learning the noise", 150, 160, 0, 1);
    }
    let (profile, sample) = learn_noise(project, footage, expr, cid, voice, srcs, r)?;
    if r.noise == NoiseMode::Learn && profile.is_none() {
        notes.push("no quiet part to learn the noise from: noise reduction waits for a profile (Effect Controls ▸ Get Noise Profile)".into());
    }
    st.check()?;
    // 1. Silences: cut on the working copy.
    let mut proj = project.clone();
    let threshold = r.threshold.unwrap_or_else(|| v::suggested_threshold(levels));
    let (mut cuts_n, mut removed) = (0usize, 0.0f64);
    let mut origins = super::cuts::Origins::new();
    if r.silence {
        st.at("Finding the silences", 160, 180, 0, 1);
        let (pad_before, pad_after) = v::keep_pads(r.keep);
        let o = SilenceOpts { threshold_db: threshold as f32, min_silence: r.min_silence, pad_before, pad_after, min_keep: MIN_KEEP };
        let ranges = frame_ranges(comp0, &comp_silence(comp0, srcs, &o, false));
        let quiet: f64 = ranges.iter().map(|(a, b)| (*b - *a).seconds()).sum();
        let heard = span_of(comp0, voice).map_or(0.0, |(a, b)| (b - a).seconds());
        if ranges.is_empty() {
            notes.push("no pause was long and quiet enough to shorten".into());
        } else if quiet >= heard - 0.05 {
            notes.push("the clips are silent at this level: nothing was cut".into());
        } else {
            let opts = CutOpts { apply: ApplyAs::Delete, join: Join::Jump, marker: "silence".into() };
            let (report, o) = cut_in_project(&mut proj, cid, &cut_targets(comp0, all), &ranges, &opts).map_err(|e| e.to_string())?;
            (cuts_n, removed, origins) = (report.cuts, report.removed.seconds(), o);
        }
    }
    // 2-4. The effects on every piece that sounds.
    let comp1 = proj.comp(cid).ok_or("the composition is gone")?;
    let voice_set: HashSet<LayerId> = voice.iter().copied().collect();
    let pieces: Vec<LayerId> = comp1
        .layers
        .iter()
        .filter(|l| voice_set.contains(&origins.get(&l.id).copied().unwrap_or(l.id)) && effectcraft_render::audio::audible(&proj, l))
        .map(|l| l.id)
        .collect();
    if pieces.is_empty() {
        return Err("nothing with sound is left to clean up".into());
    }
    for id in &pieces {
        install(&mut proj, cid, *id, r, profile.as_ref()).map_err(|e| e.to_string())?;
    }
    st.check()?;
    let span = proj.comp(cid).and_then(|c| span_of(c, &pieces));
    // The processed sound of noise reduction / voice isolation, built before it is measured (and
    // kept: the preview and the export read the same chunks).
    if r.noise != NoiseMode::Off
        && let Some((a, b)) = span
    {
        let msg = if r.noise == NoiseMode::Ai { "Isolating the voice" } else { "Reducing the background noise" };
        st.at(msg, 180, 180, 0, 1);
        pa::prepare(&proj, footage, expr, &[(cid, a, b)], RATE, &mut |_| {}, &|| st.ctl.cancelled())?;
    }
    st.check()?;
    // 5. Loudness, measured after the cuts, the noise reduction and the EQ.
    let mut loud = Value::Null;
    if let (Some((target, ceiling)), Some((a, b))) = (r.loudness, span) {
        let measure_now = |p: &Project, from: u64, to: u64| -> std::result::Result<effectcraft_effects::loudness::Snapshot, String> {
            let mut copy = MeasuringCopy::new(p, cid);
            copy.only(&pieces);
            Ok(measure::measure(copy.project(), footage, expr, cid, a, b, RATE, false, &|d, t| st.at("Measuring the loudness", from, to, d, t))?.snapshot)
        };
        let m = measure_now(&proj, 500, 650)?;
        match m.integrated.filter(|x| x.is_finite()) {
            None => notes.push("too quiet or too short to measure the loudness: no gain was set".into()),
            Some(measured) => {
                let fit = fit_gain(measured, target, ceiling, |gain, k| {
                    set_gain(&mut proj, cid, &pieces, gain);
                    let from = 650 + k * (350 / LOUDNESS_PASSES);
                    let mk = measure_now(&proj, from, from + 350 / LOUDNESS_PASSES)?;
                    Ok(mk.integrated.filter(|x| x.is_finite()).map(|lk| (lk, mk.true_peak)))
                })?;
                set_gain(&mut proj, cid, &pieces, fit.gain);
                if let Some(n) = fit.note(target, ceiling, measured) {
                    notes.push(n);
                }
                loud = json!({
                    "target": target,
                    "ceiling": ceiling,
                    "measured": measured,
                    "gain": fit.gain,
                    "after": fit.after.map_or(measured + fit.gain, |a| a.0),
                    "afterMeasured": fit.after.is_some(),
                    "truePeak": m.true_peak,
                    "truePeakAfter": fit.after.and_then(|a| a.1),
                    "reached": fit.reached(target, ceiling),
                });
            }
        }
    }
    st.at("", 1000, 1000, 1, 1);
    let comp = proj.comp(cid).ok_or("the composition is gone")?.clone();
    let report = json!({
        "layers": pieces.iter().map(|l| l.0).collect::<Vec<_>>(),
        "order": v::ORDER,
        "recipe": r.to_json(),
        "silence": {"on": r.silence, "threshold": threshold, "floor": levels.map(|l| l.floor), "cuts": cuts_n, "removed": removed},
        "noise": {"mode": r.noise.id(), "strength": r.strength, "sample": sample.map(|(a, b)| [a.seconds(), b.seconds()])},
        "eq": {"rolloffHz": r.rolloff, "bassDb": r.bass, "trebleDb": r.treble},
        "loudness": loud,
        "notes": notes,
    });
    Ok(Done { comp, next_id: proj.next_id, pieces, report })
}

/// The result's one-line summary.
fn toast(report: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    let cuts = report["silence"]["cuts"].as_u64().unwrap_or(0);
    if cuts > 0 {
        parts.push(format!(
            "removed {:.1} s of silence in {cuts} cut{}",
            report["silence"]["removed"].as_f64().unwrap_or(0.0),
            if cuts == 1 { "" } else { "s" }
        ));
    }
    if report["noise"]["mode"] != "off" {
        parts.push("reduced the noise".into());
    }
    if report["eq"]["rolloffHz"].is_number() || report["eq"]["bassDb"].is_number() || report["eq"]["trebleDb"].is_number() {
        parts.push("added the voice EQ".into());
    }
    if let Some(after) = report["loudness"]["after"].as_f64() {
        if report["loudness"]["reached"] == json!(false) {
            parts.push(format!("set the loudness to {after:.1} LUFS (the target couldn't be fully reached: see the notes)"));
        } else {
            parts.push(format!("set the loudness to {after:.1} LUFS"));
        }
    }
    if parts.is_empty() { "Clean Up Voice: nothing to change".into() } else { format!("Clean Up Voice: {}", parts.join(", ")) }
}

/// `audio.cleanUpVoice`.
fn clean_up(s: &mut Session, p: &Value) -> Result<Value> {
    let r = Recipe::from_json(p).map_err(|m| bad(CMD, m))?;
    if !r.any() {
        return Err(bad(CMD, "tick at least one step"));
    }
    if r.noise == NoiseMode::Ai && voice_isolation_installed(s) == Some(false) {
        return Err(bad(CMD, "AI voice isolation needs the Voice Isolation add-on: use noise \"learn\", or install the add-on first"));
    }
    let (cid, voice, all) = targets(s, p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let srcs = sources(&s.project, comp, &voice);
    if r.silence && srcs.is_empty() {
        return Err(bad(CMD, "Remove silences works on clips of audio or video files: untick it for this clip"));
    }
    let before = comp.clone();
    let name = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let project = s.project.as_ref().clone();
    let (footage, expr) = (s.footage.clone(), s.expr.clone());
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task(JOB_KIND, format!("Clean Up Voice: {name}"), wait, move |ctl| {
        let d = work(&project, footage.as_ref(), expr.as_deref(), cid, &voice, &all, &srcs, &r, &Stages { ctl })?;
        let apply: Apply = Box::new(move |s: &mut Session| {
            if s.project.comp(cid) != Some(&before) {
                return Err(bad(CMD, "the composition changed while the voice was being cleaned up: nothing was changed, run it again"));
            }
            let Done { comp, next_id, pieces, mut report } = d;
            s.edit("Clean Up Voice", None, |proj, st| {
                *proj.comp_mut(cid).ok_or(EngineError::NoComp)? = comp;
                proj.next_id = proj.next_id.max(next_id);
                st.selected_layers = pieces.clone();
                Ok(())
            })?;
            // The preview's chunks at its own rate, in the background (no undo step).
            if r.noise != NoiseMode::Off {
                let layers: Vec<u64> = pieces.iter().map(|l| l.0).collect();
                let _ = s.execute("audio.buildCache", json!({"comp": cid.0, "layers": layers}));
            }
            if let Some(b) = stored(&BEFORE, s).filter(|b| b.comp == cid.0) {
                report["before"] = b.value;
            }
            report["toast"] = json!(toast(&report));
            store(&LAST, s, cid, &pieces, s.revision, report.clone());
            Ok(report)
        });
        Ok(apply)
    })
}

/// `audio.cleanUpVoice.analyze`: measure the clips' level envelope and their loudness as they
/// play now (the dialog's "before").
fn analyze(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, voice, _) = targets(s, p, ANALYZE)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let srcs = sources(&s.project, comp, &voice);
    let span = span_of(comp, &voice).ok_or_else(|| bad(ANALYZE, "the clips are outside the composition"))?;
    let project = s.project.as_ref().clone();
    let (footage, expr) = (s.footage.clone(), s.expr.clone());
    let revision = s.revision;
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task(ANALYZE_KIND, "Clean Up Voice: measuring", wait, move |ctl| {
        ctl.quiet();
        let st = Stages { ctl };
        analyse(footage.as_ref(), &srcs, RATE, &|d, t| st.at("Measuring the audio", 0, 400, d, t))?;
        let mut copy = MeasuringCopy::new(&project, cid);
        copy.only(&voice);
        let m = measure::measure(copy.project(), footage.as_ref(), expr.as_deref(), cid, span.0, span.1, RATE, false, &|d, t| {
            st.at("Measuring the loudness", 400, 1000, d, t)
        })?;
        let before = json!({"integrated": m.snapshot.integrated, "truePeak": m.snapshot.true_peak, "lra": m.snapshot.lra, "seconds": m.snapshot.seconds});
        let apply: Apply = Box::new(move |s: &mut Session| {
            store(&BEFORE, s, cid, &voice, revision, before.clone());
            Ok(json!({"before": before}))
        });
        Ok(apply)
    })
}

/// `audio.cleanUpVoice.preview`: the dialog's live numbers, from what is measured already.
fn preview(s: &mut Session, p: &Value) -> Result<Value> {
    let r = Recipe::from_json(p).map_err(|m| bad(PREVIEW, m))?;
    let (cid, voice, _) = targets(s, p, PREVIEW)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let srcs = sources(&s.project, comp, &voice);
    let missing = missing_seconds(&srcs);
    let measuring = s.tasks.iter().any(|t| t.kind == ANALYZE_KIND);
    let mut ids: Vec<u64> = voice.iter().map(|l| l.0).collect();
    ids.sort_unstable();
    let before = stored(&BEFORE, s).filter(|b| b.comp == cid.0 && b.layers == ids).map(|b| json!({"value": b.value, "stale": b.revision != s.revision}));
    let last = stored(&LAST, s).filter(|b| b.comp == cid.0).map(|b| b.value);
    let mut out = json!({
        "analysed": missing <= 0.0,
        "missing": missing,
        "clips": voice.len(),
        "measuring": measuring,
        "files": !srcs.is_empty(),
        "before": before,
        "last": last,
        "ai": voice_isolation_installed(s),
        "workArea": [comp.work_area.0.seconds(), comp.work_area.1.seconds()],
        "span": span_of(comp, &voice).map(|(a, b)| [a.seconds(), b.seconds()]),
    });
    if missing > 0.0 {
        return Ok(out);
    }
    let levels = v::levels(&window_levels(&srcs));
    let suggested = v::suggested_threshold(levels);
    let threshold = r.threshold.unwrap_or(suggested);
    let (pad_before, pad_after) = v::keep_pads(r.keep);
    let o = SilenceOpts { threshold_db: threshold as f32, min_silence: r.min_silence, pad_before, pad_after, min_keep: MIN_KEEP };
    let ranges = frame_ranges(comp, &comp_silence(comp, &srcs, &o, false));
    let removed: f64 = ranges.iter().map(|(a, b)| (*b - *a).seconds()).sum();
    out["floor"] = json!(levels.map(|l| l.floor));
    out["speech"] = json!(levels.map(|l| l.speech));
    out["suggested"] = json!(suggested);
    out["threshold"] = json!(threshold);
    out["cuts"] = json!(ranges.len());
    out["removed"] = json!(removed);
    out["ranges"] = json!(ranges.iter().map(|(a, b)| [a.seconds(), b.seconds()]).collect::<Vec<_>>());
    out["length"] = json!(span_of(comp, &voice).map_or(0.0, |(a, b)| (b - a).seconds()));
    out["noiseSample"] = json!(match r.noise_sample {
        Some((a, b)) => Some([a, b]),
        None => voice
            .iter()
            .find_map(|id| srcs.iter().find(|x| x.layer == *id).and_then(|x| quietest_from_envelope(comp, x)))
            .map(|(a, b)| [a.seconds(), b.seconds()]),
    });
    Ok(out)
}

/// `audio.cleanUpVoice.compare {original}`: the recipe's effects off (`original: true`, hear the
/// recording as it was) or on again. The cuts stay. One undo step per change, merged.
fn compare(s: &mut Session, p: &Value) -> Result<Value> {
    let original = b_p(p, "original").ok_or_else(|| bad(COMPARE, "`original`: true (hear the recording as it was) or false"))?;
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let tagged = |l: &effectcraft_project::Layer| l.effects().is_some_and(|fx| fx.groups().any(|g| g.name.starts_with(v::TAG)));
    let mut ids: Vec<LayerId> = if comp.edit.is_some() { expand_links(comp, &ids) } else { ids };
    ids.retain(|id| comp.layer(*id).is_some_and(tagged));
    if ids.is_empty() {
        // Nothing selected that was cleaned up: every clip of the comp that was.
        ids = comp.layers.iter().filter(|l| tagged(l)).map(|l| l.id).collect();
    }
    if ids.is_empty() {
        return Err(bad(COMPARE, "no clip here was cleaned up with Clean Up Voice"));
    }
    let mut n = 0usize;
    s.edit(if original { "Hear Original Voice" } else { "Hear Cleaned Voice" }, Some(COMPARE), |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
            let Some(fx) = l.props.sub_mut("effects") else { continue };
            for g in fx.children.iter_mut().filter_map(|c| c.as_group_mut()).filter(|g| g.name.starts_with(v::TAG)) {
                g.enabled = !original;
                n += 1;
            }
        }
        Ok(())
    })?;
    Ok(json!({"original": original, "layers": ids.iter().map(|l| l.0).collect::<Vec<_>>(), "effects": n}))
}

// ---------------------------------------------------------------- the before / after preview

/// A few seconds rendered with the recipe and without it (`audio.cleanUpVoice.snippet`): the
/// dialog plays one and switches to the other at the same spot.
#[derive(Clone)]
pub struct Snippet {
    /// Comp seconds of the first sample.
    pub start: f64,
    pub rate: u32,
    /// Mono, the voice clips only, the recipe's effects on (no cuts).
    pub processed: Arc<Vec<f32>>,
    /// The same span as it plays now.
    pub original: Arc<Vec<f32>>,
    /// What the job returned.
    pub report: Value,
}

static SNIPPETS: Mutex<BTreeMap<usize, (Weak<LayerCache>, Snippet)>> = Mutex::new(BTreeMap::new());

/// The last preview rendered for this session.
pub fn snippet(s: &Session) -> Option<Snippet> {
    lock(&SNIPPETS).get(&session_key(s)).map(|(_, v)| v.clone())
}

/// The job kind of `audio.cleanUpVoice.snippet`.
pub const SNIPPET_KIND: &str = "voiceCleanupSnippet";
/// The longest preview.
const SNIPPET_MAX: f64 = 15.0;

/// The voice clips (only) of `p` over `[a, a + frames)` as mono.
fn voice_mono(p: &Project, footage: &dyn FootageSource, expr: Option<&dyn ExprHost>, cid: ItemId, voice: &[LayerId], a: Tick, frames: usize) -> Vec<f32> {
    let mut copy = MeasuringCopy::new(p, cid);
    copy.only(voice);
    let st = effectcraft_render::audio::mix_comp(copy.project(), footage, expr, cid, a, frames, RATE);
    let (pairs, _) = st.as_chunks::<2>();
    pairs.iter().map(|[l, r]| (l + r) * 0.5).collect()
}

/// `audio.cleanUpVoice.snippet`: render a few seconds around the playhead with the recipe and
/// without it, in the background, without changing the project.
fn snippet_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "audio.cleanUpVoice.snippet";
    let r = Recipe::from_json(p).map_err(|m| bad(C, m))?;
    if r.noise == NoiseMode::Ai && voice_isolation_installed(s) == Some(false) {
        return Err(bad(C, "AI voice isolation needs the Voice Isolation add-on"));
    }
    let (cid, voice, _) = targets(s, p, C)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (va, vb) = span_of(comp, &voice).ok_or_else(|| bad(C, "the clips are outside the composition"))?;
    let secs = super::f_p(p, "seconds").filter(|x| x.is_finite()).unwrap_or(6.0).clamp(1.0, SNIPPET_MAX);
    let center = super::f_p(p, "time").filter(|x| x.is_finite()).map(Tick::from_seconds_f64).unwrap_or_else(|| s.time_of(cid));
    let len = Tick::from_seconds_f64(secs);
    // A third before the playhead, the rest after, inside the clips.
    let mut a = (center - Tick::from_seconds_f64(secs / 3.0)).max(va);
    let b = (a + len).min(vb);
    a = (b - len).max(va);
    let frames = usize::try_from(b.to_units_floor(i64::from(RATE)).saturating_sub(a.to_units_floor(i64::from(RATE)))).unwrap_or(0);
    if frames == 0 {
        return Err(bad(C, "nothing to preview here"));
    }
    let srcs = sources(&s.project, comp, &voice);
    let project = s.project.as_ref().clone();
    let (footage, expr) = (s.footage.clone(), s.expr.clone());
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task(SNIPPET_KIND, "Clean Up Voice: preview", wait, move |ctl| {
        ctl.quiet();
        let st = Stages { ctl };
        st.at("Preparing the preview", 0, 100, 0, 1);
        let (profile, _) = learn_noise(&project, footage.as_ref(), expr.as_deref(), cid, &voice, &srcs, &r)?;
        let mut proj = project.clone();
        for id in &voice {
            install(&mut proj, cid, *id, &r, profile.as_ref()).map_err(|e| e.to_string())?;
        }
        st.check()?;
        if r.noise != NoiseMode::Off {
            st.at("Preparing the preview", 100, 100, 0, 1);
            pa::prepare(&proj, footage.as_ref(), expr.as_deref(), &[(cid, a, b)], RATE, &mut |_| {}, &|| st.ctl.cancelled())?;
        }
        st.check()?;
        let mut gain = Value::Null;
        if let Some((target, _)) = r.loudness {
            let mut copy = MeasuringCopy::new(&proj, cid);
            copy.only(&voice);
            let m = measure::measure(copy.project(), footage.as_ref(), expr.as_deref(), cid, a, b, RATE, false, &|d, t| {
                st.at("Preparing the preview", 600, 800, d, t)
            })?;
            if let Some(x) = m.snapshot.integrated.filter(|x| x.is_finite()) {
                let g = v::clamp_gain(target - x);
                set_gain(&mut proj, cid, &voice, g);
                gain = json!(g);
            }
        }
        st.check()?;
        let processed = voice_mono(&proj, footage.as_ref(), expr.as_deref(), cid, &voice, a, frames);
        let original = voice_mono(&project, footage.as_ref(), expr.as_deref(), cid, &voice, a, frames);
        let peak = |x: &[f32]| x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let report = json!({
            "start": a.seconds(),
            "end": b.seconds(),
            "seconds": frames as f64 / f64::from(RATE),
            "rate": RATE,
            "gain": gain,
            "peakProcessed": peak(&processed),
            "peakOriginal": peak(&original),
            "note": "the silences aren't cut in the preview: the red shading on the timeline shows them",
        });
        let snip = Snippet { start: a.seconds(), rate: RATE, processed: Arc::new(processed), original: Arc::new(original), report: report.clone() };
        let apply: Apply = Box::new(move |s: &mut Session| {
            let mut m = lock(&SNIPPETS);
            m.retain(|_, (w, _)| w.strong_count() > 0);
            m.insert(session_key(s), (Arc::downgrade(&s.layer_cache), snip));
            Ok(report)
        });
        Ok(apply)
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "audio.cleanUpVoice",
            "Clean Up Voice",
            [],
            None,
            "{comp?, layers?, loudness?: bool (match a loudness target, default true), target? (LUFS, -14 YouTube, -16 podcast, -23 broadcast), ceiling? (dBTP, -2: room for lossy encoding's overshoot under -1), noise?: off|learn|ai (default learn: Noise Reduction with a profile from the quietest half second; ai: Voice Isolation, needs its add-on), strength? (0-100, 50), noiseStart? (s, comp time: your noise sample), noiseEnd? (s), silence?: bool (shorten pauses, default true), threshold? (dBFS; default from the clips' noise floor), minSilence? (s, 0.6: shorter pauses stay), keep? (s of each pause that stays, 0.3), rolloff?: bool (low roll-off), rolloffHz? (80), bass?: bool, bassDb? (3), treble?: bool, trebleDb? (3), wait?: bool} → {layers, order, recipe, silence: {threshold, floor, cuts, removed}, noise: {mode, strength, sample}, eq, loudness: {measured, gain, after, truePeak}, before?, notes, toast}. Absent keys take the recommended recipe. Runs in the background (job `voiceCleanup`): silences cut (ripple, linked clips together), then the effects \"Clean Up Voice: Noise / EQ / Loudness\" on every piece, the loudness measured last; one undo step",
            has_comp,
            clean_up
        ),
        cmd!(
            "audio.cleanUpVoice.analyze",
            "Measure Voice",
            [],
            None,
            "{comp?, layers?, wait?: bool} → {before: {integrated, truePeak, lra, seconds}}: measures the clips' levels and loudness as they play now (Clean Up Voice's dialog); no undo step",
            has_comp,
            analyze
        ),
        query!(
            "audio.cleanUpVoice.preview",
            "Clean Up Voice Preview",
            "{comp?, layers?, loudness?, target?, ceiling?, noise?, strength?, noiseStart?, noiseEnd?, silence?, threshold?, minSilence?, keep?, rolloff?, rolloffHz?, bass?, bassDb?, treble?, trebleDb?} → {analysed, missing, measuring, files, before, last, ai, workArea, span, floor?, speech?, suggested?, threshold?, cuts?, removed?, ranges?, length?, noiseSample?}",
            preview
        ),
        cmd!(
            "audio.cleanUpVoice.compare",
            "Compare With Original Voice",
            [],
            None,
            "{comp?, layers?, original: bool} → {original, layers, effects}: switches Clean Up Voice's effects off (true: hear the recording as it was) or on; the cuts stay. One undo step",
            has_comp,
            compare
        ),
        cmd!(
            "audio.cleanUpVoice.snippet",
            "Preview Clean Up Voice",
            [],
            None,
            "{comp?, layers?, the recipe as audio.cleanUpVoice, time? (s; default the playhead), seconds? (1-15, default 6), wait?: bool} → {start, end, seconds, rate, gain, peakProcessed, peakOriginal, note}: renders that many seconds around the time with the recipe's noise, EQ and loudness and without them (the voice clips only; no cuts), in the background (job `voiceCleanupSnippet`), for the dialog's before/after preview; the project doesn't change",
            has_comp,
            snippet_cmd
        ),
        cmd!("audio.cleanUpVoiceDialog", "Clean Up Voice...", [], None, "{}", has_comp, |s, p| frontend(s, DIALOG, p)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of the Limiter on a recording at `measured` LUFS whose peaks sit `crest` dB above
    /// it: what the gain doesn't push over the ceiling passes; above it the loudness drops by
    /// `bite` LU per dB of limiting. `overlap` dB is added to the true peak (clips summing).
    fn model(
        measured: f64,
        crest: f64,
        bite: f64,
        overlap: f64,
        ceiling: f64,
    ) -> impl FnMut(f64, u64) -> std::result::Result<Option<(f64, Option<f64>)>, String> {
        move |gain, _| {
            let limited = (measured + crest + gain - ceiling).max(0.0);
            Ok(Some((measured + gain - bite * limited, Some((measured + crest + gain).min(ceiling) + overlap))))
        }
    }

    #[test]
    fn the_gain_is_corrected_from_measurements_until_the_target() {
        // The TV clip's numbers: −32.5 LUFS, true peak −5.7 dBTP; limiting costs a little loudness.
        let fit = fit_gain(-32.5, -14.0, -1.5, model(-32.5, 26.8, 0.05, 0.0, -1.5)).unwrap();
        let (l, tp) = fit.after.unwrap();
        assert!((l + 14.0).abs() < LOUDNESS_CLOSE, "{fit:?}");
        assert!(tp.unwrap() <= -1.5, "{fit:?}");
        assert!(fit.reached(-14.0, -1.5) && fit.note(-14.0, -1.5, -32.5).is_none(), "{fit:?}");
    }

    #[test]
    fn a_voice_the_limiter_would_squash_stays_short_of_the_target_and_says_so() {
        // Dense peaks: every dB of limiting costs 0.9 LU, so reaching −14 is out of reach without
        // squashing the voice flat against the ceiling.
        let fit = fit_gain(-30.0, -14.0, -1.5, model(-30.0, 16.0, 0.9, 0.0, -1.5)).unwrap();
        let (l, tp) = fit.after.unwrap();
        assert!(tp.unwrap() <= -1.5);
        assert!(l < -14.5 && fit.held, "{fit:?}");
        assert!(-30.0 + fit.gain - l <= MAX_LIMITER_LOSS + 0.3, "the limiter takes at most about {MAX_LIMITER_LOSS} LU: {fit:?}");
        assert!(!fit.reached(-14.0, -1.5));
        assert!(fit.note(-14.0, -1.5, -30.0).unwrap().contains("squash"), "{fit:?}");
    }

    #[test]
    fn clips_that_add_up_past_the_ceiling_get_less_gain() {
        // Two cleaned clips playing together: 2 dB over the ceiling at any gain that limits.
        let mut overlap = model(-30.0, 14.0, 0.0, 0.0, -1.5);
        let fit = fit_gain(-30.0, -14.0, -1.5, |g, k| {
            let r = overlap(g, k)?;
            Ok(r.map(|(l, tp)| (l, tp.map(|t| if t > -3.5 { t + 2.0 } else { t }))))
        })
        .unwrap();
        let (_, tp) = fit.after.unwrap();
        assert!(tp.unwrap() <= -1.5, "{fit:?}");
        // Too quiet to measure: no gain is reported as measured.
        let none = fit_gain(-70.0, -14.0, -1.5, |_, _| Ok(None)).unwrap();
        assert!(none.after.is_none() && none.note(-14.0, -1.5, -70.0).is_none());
    }
}
