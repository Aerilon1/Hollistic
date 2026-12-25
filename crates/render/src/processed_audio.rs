//! The processed-audio cache: the mixdown's side of the cached audio effects
//! ([`effectcraft_effects::audio_rack::cached`]). A child of `audio.rs` (it uses its private mix
//! types), kept in its own file so upstream's changes there merge cleanly.
//!
//! - **Two key domains.** *Source mode* (the cached effect is the first enabled audio effect of a
//!   footage layer with audio, none of its key parameters moves, nothing in the chain plays
//!   backwards): an entry is the effect applied to the footage's own audio track, keyed by the
//!   file (path, size, modified time), the track, the rate, the effect's id, version, key
//!   parameters and model, so it survives moves, trims, speed changes and duplicates. *Layer mode*
//!   otherwise: the effect applied to the output of the effects before it in comp samples, keyed
//!   by the comp, the layer, its timing, those effects and the key parameters with their keys.
//!   Precomp layers are not supported (their nested sound has no cheap identity): they play
//!   unprocessed and an export stops.
//! - **Chunks on an absolute grid.** Chunk k covers samples `[k·C, (k+1)·C)` of its domain
//!   (`C` = [`CHUNK_SECONDS`]) and is rendered from `[k·C − ctx, (k+1)·C + ctx)` (the effect's
//!   [`CachedAudio::context`], silence before the source), then cropped, so it never depends on
//!   which block asked first. Sample ↔ tick conversions are the writers' (`sample_tick`).
//! - **Store.** Entries go to the `processedAudio` cache kind (raw f32, LZ4, 4-byte shuffle) behind
//!   a process-wide RAM LRU of [`RAM_BYTES`], which holds them alone in sessions without a cache
//!   root (CLI, MCP, the regression CPU tier).
//! - **The mixer step.** At a cached effect the rack host hands the dry input here; the processed
//!   signal over the same samples comes from the cache (Source mode: the layer's own fetch over the
//!   processed source, through the same resampling) and [`CachedAudio::mix`] combines them with the
//!   live parameters. A missing chunk plays the dry input and queues one [`Request`]; under
//!   [`strict`] (an export's mix) a miss counts an AI step failure instead, which stops the render.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use effectcraft_cachestore::{Codec, FileStore, Key, KeyHasher, Kind, PinGuard, Precision};
use effectcraft_effects::Params;
use effectcraft_effects::audio_dsp::MAX_PREROLL;
use effectcraft_effects::audio_fx;
use effectcraft_effects::audio_rack::cached::{self as audio_cached, AudioJob, CachedAudio};
use effectcraft_effects::audio_rack::{self, Step};
use effectcraft_project::render_queue::{AudioOutput, OutputFormat, OutputModule};
use effectcraft_project::{Comp, Footage, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Node, Project, PropGroup};
use effectcraft_time::Tick;

use super::{MAX_DEPTH, MixEnv, audio_effect_groups, sample_tick, units_ceil};
use crate::{ExprHost, FootageSource, Image};

/// Seconds per chunk.
pub const CHUNK_SECONDS: i64 = 30;

/// The RAM cache's size (bytes): about 22 chunks of 48 kHz stereo.
pub const RAM_BYTES: usize = 256 << 20;

/// The most context a cached effect may ask for (seconds each side).
const MAX_CONTEXT: f64 = 60.0;

/// Seconds around a span that a per-block mix of it may read (the chain's pre-roll, latency and
/// the parameter grid): [`prepare`] builds at least these too (and an export's
/// chunk grid's reach, [`export_margin`]), so an export's first block never misses.
const MARGIN_SECONDS: f64 = MAX_PREROLL + 2.0;

/// What [`prepare`] and the build job return when they were stopped.
pub const CANCELLED: &str = "cancelled";

/// Frames per chunk at `rate`.
pub fn chunk_frames(rate: u32) -> i64 {
    CHUNK_SECONDS * i64::from(rate.max(1))
}

/// The chunk sample `i` falls in at `rate`.
pub fn chunk_of(i: i64, rate: u32) -> i64 {
    i.div_euclid(chunk_frames(rate))
}

/// The tick chunk `k` starts at (its first sample is exactly `k · C`, the writers' rounding).
pub fn chunk_start(k: i64, rate: u32) -> Tick {
    sample_tick(k.saturating_mul(chunk_frames(rate)), rate)
}

/// How a cached effect's entries are keyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    /// The effect over the footage's own audio (source samples).
    Source,
    /// The effect over the chain before it (comp samples).
    Layer,
    /// A precomp layer: plays unprocessed, an export stops.
    Unsupported,
}

impl Mode {
    pub fn id(self) -> &'static str {
        match self {
            Mode::Source => "source",
            Mode::Layer => "layer",
            Mode::Unsupported => "unsupported",
        }
    }
}

/// One cached effect on a layer, keyed.
#[derive(Clone, Debug)]
pub struct Plan {
    pub comp: ItemId,
    pub layer: LayerId,
    pub layer_name: String,
    /// The effect group's uid.
    pub effect: u64,
    pub id: String,
    /// The effect's display name.
    pub name: String,
    /// Its position among the layer's enabled audio effects.
    pub index: usize,
    pub mode: Mode,
    pub rate: u32,
    /// Context frames each side.
    ctx: i64,
    /// Source mode: the footage item, its audio track and its length (source samples).
    source: Option<(ItemId, u32, i64)>,
    /// The layer whose audio the render also reads ([`CachedAudio::aux_layer`]) and
    /// how many frames of it.
    aux: Option<(LayerId, usize)>,
    /// Frames each entry holds past its chunk on both sides (a crossfaded seam).
    fade: i64,
    /// Samples per frame of an entry ([`CachedAudio::channels`]: 2, 4, …).
    chans: usize,
    base: u128,
}

impl Plan {
    /// The key of chunk `k`.
    pub fn key(&self, k: i64) -> Key {
        let mut h = KeyHasher::new();
        h.write(&self.base.to_le_bytes());
        h.write_u64(k as u64);
        h.finish()
    }

    fn request(&self, k: i64) -> Request {
        Request { key: self.key(k), mode: self.mode, comp: self.comp, layer: self.layer, effect: self.effect, index: self.index, chunk: k, rate: self.rate }
    }
}

/// A chunk the mixdown wanted and didn't find.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub key: Key,
    pub mode: Mode,
    pub comp: ItemId,
    pub layer: LayerId,
    /// The effect group's uid.
    pub effect: u64,
    /// The effect's position in the layer's audio chain.
    pub index: usize,
    pub chunk: i64,
    pub rate: u32,
}

// ---------------------------------------------------------------- planning

/// The values of a group's direct properties as they stand (no keyframes or expressions read).
fn static_params(g: &PropGroup) -> Params {
    let mut p = Params::default();
    for c in &g.children {
        if let Node::Prop(pr) = c {
            p.values.insert(pr.match_id.clone(), pr.value.clone());
        }
    }
    p
}

fn hash_debug(h: &mut KeyHasher, v: &impl std::fmt::Debug) {
    h.write_str(&format!("{v:?}"));
}

/// Footage `f`'s file identity: its path(s), size and modified time.
fn hash_file(h: &mut KeyHasher, f: &Footage) {
    h.write_str(&f.path);
    crate::ai_fx_host::stamp(h, &f.path);
    h.write_u64(f.loop_count.into());
}

/// The plan of cached effect `g` (position `index` in `l`'s audio chain) of comp `comp_id` at
/// `rate`; `None` when `g` is not a cached effect.
fn plan_effect(project: &Project, comp_id: ItemId, l: &Layer, index: usize, g: &PropGroup, rate: u32) -> Option<Plan> {
    restore_fast_flag();
    let GroupKind::Effect { effect } = &g.kind else { return None };
    let c = audio_cached::get(effect)?;
    let name = audio_rack::get(effect).map_or_else(|| effect.clone(), |e| e.spec().name.to_string());
    let p = static_params(g);
    let key_props: Vec<_> = c.key_params().iter().filter_map(|k| g.get(k).map(|pr| (*k, pr))).collect();
    let moving = key_props.iter().any(|(_, pr)| pr.is_animated() || pr.has_expression());
    let footage = match &l.source {
        LayerSource::Footage { item } => match project.item(*item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) if f.has_audio && !f.missing => Some((*item, f)),
            _ => None,
        },
        _ => None,
    };
    let backwards = audio_effect_groups(l).any(|(id, _)| audio_fx::reverses(id));
    let mode = if matches!(l.source, LayerSource::Comp { .. }) {
        Mode::Unsupported
    } else if footage.is_some() && index == 0 && !moving && !backwards {
        Mode::Source
    } else {
        Mode::Layer
    };
    let ctx_s = c.context(&p, rate);
    let ctx_s = if ctx_s.is_finite() { ctx_s.clamp(0.0, MAX_CONTEXT) } else { MAX_CONTEXT };
    let ctx = (ctx_s * f64::from(rate)).ceil() as i64;
    // A crossfaded seam stores `fade` frames more each side (inside the context).
    let fade = match c.seam() {
        audio_cached::Seam::Crop => 0,
        audio_cached::Seam::Crossfade(ms) => (i64::from(ms.min(1000)) * i64::from(rate) + 999) / 1000,
    };
    let ctx = ctx.max(fade);
    let track = effectcraft_project::audio_tracks::layer_track(l);
    let mut h = KeyHasher::new();
    h.write_str("ec.processedAudio");
    h.write_u64(1);
    h.write_str(mode.id());
    h.write_u64(rate.into());
    h.write_str(effect);
    h.write_u64(c.version().into());
    if fade > 0 {
        h.write_str("fade");
        h.write_u64(fade as u64);
    }
    // Entries with stems side by side (stereo entries keep their keys).
    let chans = (c.channels(&p).clamp(2, 16) / 2) * 2;
    if chans != 2 {
        h.write_str("channels");
        h.write_u64(chans as u64);
    }
    match c.model(&p) {
        Some(m) => h.write_str(&m),
        None => h.write(&[0]),
    }
    let mut source = None;
    // The layer the render also reads (its audio from its In point) keys the entries too.
    let aux = aux_layer(project, comp_id, l, c, &p, rate);
    if let Some((al, _)) = aux.and_then(|(id, n)| project.comp(comp_id)?.layer(id).map(|al| (al, n))) {
        h.write_str("aux");
        hash_debug(&mut h, &(al.id, &al.source, al.in_point, al.out_point, al.start_time, al.stretch.to_bits(), al.props.get("timeRemap")));
        // Preserve Pitch changes the layer's sound (only when on: old keys hold).
        if effectcraft_project::audio_pitch::preserve_pitch(al) {
            h.write_str("preservePitch");
        }
        if let LayerSource::Footage { item } = &al.source
            && let Some(ItemKind::Footage(f)) = project.item(*item).map(|i| &i.kind)
        {
            hash_file(&mut h, f);
            h.write_u64(effectcraft_project::audio_tracks::layer_track(al).into());
        }
        for (_, g) in audio_effect_groups(al) {
            hash_debug(&mut h, g);
        }
        // What else the layer's sound reads (each only when there: other keys hold).
        let mut seen = vec![(comp_id, l.id), (comp_id, al.id)];
        hash_reversed(&mut h, project, comp_id, al);
        if let LayerSource::Comp { item } = &al.source {
            h.write_str("auxComp");
            hash_comp_sound(&mut h, project, *item, 1, &mut seen);
        }
        for (id, g) in audio_effect_groups(al) {
            hash_keys(&mut h, project, comp_id, id, g, 1, &mut seen);
        }
    }
    match mode {
        Mode::Source => {
            if let Some((item, f)) = footage {
                hash_file(&mut h, f);
                h.write_u64(track.into());
                let len = units_ceil(Tick(f.duration.0.saturating_mul(i64::from(f.loop_count.max(1)))), rate);
                source = Some((item, track, len));
            }
            for (k, pr) in &key_props {
                h.write_str(k);
                hash_debug(&mut h, &pr.value);
            }
        }
        Mode::Layer | Mode::Unsupported => {
            h.write_u64(comp_id.0);
            h.write_u64(l.id.0);
            hash_debug(&mut h, &(l.in_point, l.out_point, l.start_time, l.stretch.to_bits(), l.props.get("timeRemap")));
            // Preserve Pitch changes the chain's input (only when on: old keys hold).
            if effectcraft_project::audio_pitch::preserve_pitch(l) {
                h.write_str("preservePitch");
            }
            // Backwards after the effect mirrors its input too.
            if backwards {
                h.write_str("backwards");
            }
            if let Some((_, f)) = footage {
                hash_file(&mut h, f);
                h.write_u64(track.into());
            }
            for (_, prev) in audio_effect_groups(l).take(index) {
                hash_debug(&mut h, prev);
            }
            // An earlier sidechain's key layer and a reversed layer's frame offset
            // (each only when there: other keys hold).
            let mut seen = vec![(comp_id, l.id)];
            for (id, prev) in audio_effect_groups(l).take(index) {
                hash_keys(&mut h, project, comp_id, id, prev, 1, &mut seen);
            }
            hash_reversed(&mut h, project, comp_id, l);
            for (k, pr) in &key_props {
                h.write_str(k);
                hash_debug(&mut h, pr);
            }
        }
    }
    Some(Plan {
        comp: comp_id,
        layer: l.id,
        layer_name: l.name.clone(),
        effect: g.uid,
        id: effect.clone(),
        name,
        index,
        mode,
        rate,
        ctx,
        source,
        aux,
        fade,
        chans,
        base: h.finish().0,
    })
}

/// A reversed layer `l` of comp `comp_id` reads its sound one comp frame early
/// (`layer_resampled`): the comp's frame rate (nothing for a forward layer).
fn hash_reversed(h: &mut KeyHasher, project: &Project, comp_id: ItemId, l: &Layer) {
    if let Some(c) = project.comp(comp_id).filter(|_| l.stretch < 0.0) {
        h.write_str("reversed");
        h.write_u64(c.frame_rate.as_f64().to_bits());
    }
}

/// The sound of the key layers sidechain effect `id` (group `g`) of a layer of comp
/// `comp_id` listens to: its value's and every keyframe's ([`hash_layer_sound`]); nothing without
/// a key. (and a cached effect's impulse response layer, [`hash_aux`].)
fn hash_keys(h: &mut KeyHasher, project: &Project, comp_id: ItemId, id: &str, g: &PropGroup, depth: usize, seen: &mut Vec<(ItemId, LayerId)>) {
    let Some(comp) = project.comp(comp_id) else { return };
    hash_aux(h, project, comp_id, id, g, depth, seen);
    let Some(prop) = audio_rack::sidechain_param(id).and_then(|pid| g.get(pid)) else { return };
    // Another layer's solo silences a key layer (`sidechain_key`).
    let any_solo = comp.layers.iter().any(|x| x.switches.solo && super::audible(project, x));
    for k in std::iter::once(&prop.value).chain(prop.keys.iter().map(|k| &k.value)).filter_map(effectcraft_project::Value::as_layer) {
        h.write_str("sidechain");
        h.write_u64(k);
        match comp.layer(LayerId(k)) {
            Some(kl) if any_solo && !kl.switches.solo => h.write_str("silenced"),
            Some(kl) => hash_layer_sound(h, project, comp_id, kl, depth, seen, false),
            None => {}
        }
    }
}

/// The sound of the impulse response layer cached effect `id` (group `g`) on
/// a layer of comp `comp_id` reads (its own key holds that layer, so an entry built over the
/// effect's output must too); `false` and nothing written without one.
fn hash_aux(h: &mut KeyHasher, project: &Project, comp_id: ItemId, id: &str, g: &PropGroup, depth: usize, seen: &mut Vec<(ItemId, LayerId)>) -> bool {
    let Some(c) = audio_cached::get(id) else { return false };
    let p = static_params(g);
    let Some(effectcraft_project::Value::Layer(Some(a))) = c.aux_layer(&p).and_then(|k| p.get(k)) else { return false };
    let Some(al) = project.comp(comp_id).and_then(|comp| comp.layer(LayerId(*a))) else { return false };
    h.write_str("aux");
    hash_layer_sound(h, project, comp_id, al, depth, seen, false);
    true
}

/// What layer `l`'s cached effects read that the chunk fingerprints don't
/// follow on their own: their impulse response layers' sound (a muted layer, a precomp); `None`
/// without one. The layer's own fields, its sidechain keys' sound (a keyed layer's fingerprint
/// holds the whole comp) and the comp's frame rate are in those fingerprints already. A
/// fingerprint is made every block, so a layer without an impulse response layer walks nothing.
pub(super) fn aux_sound(project: &Project, comp_id: ItemId, l: &Layer) -> Option<u128> {
    let (mut h, mut any) = (KeyHasher::new(), false);
    let mut seen = vec![(comp_id, l.id)];
    for (id, g) in audio_effect_groups(l) {
        any |= hash_aux(&mut h, project, comp_id, id, g, 1, &mut seen);
    }
    any.then(|| h.finish().0)
}

/// Layer `l` of comp `comp_id`'s sound as far as the project shows it: its timing,
/// switches, Audio group, clip, effects (and their sidechain keys), its footage file or its
/// precomp's sound, and the frame offset when reversed. `seen` (comp, layer) pairs are hashed
/// once (a cycle or a shared precomp ends there), and the walk stops at [`MAX_DEPTH`].
/// (`heard`: mixed with its Audio Levels, as a precomp's layer; a sidechain
/// key is read before them, so they don't key it. The Effects switch only gates the effects hashed
/// below.)
fn hash_layer_sound(h: &mut KeyHasher, project: &Project, comp_id: ItemId, l: &Layer, depth: usize, seen: &mut Vec<(ItemId, LayerId)>, heard: bool) {
    if depth >= MAX_DEPTH || seen.contains(&(comp_id, l.id)) {
        h.write(&[0]);
        return;
    }
    seen.push((comp_id, l.id));
    let audio: Option<Vec<&Node>> =
        l.props.sub("audio").map(|g| g.children.iter().filter(|c| heard || !matches!(c, Node::Prop(p) if p.match_id == "levels")).collect());
    hash_debug(h, &(l.id, &l.source, l.in_point, l.out_point, l.start_time, l.stretch.to_bits(), l.props.get("timeRemap"), audio, &l.audio_bus, &l.clip));
    hash_debug(h, &(l.switches.audio, l.switches.solo));
    if effectcraft_project::audio_pitch::preserve_pitch(l) {
        h.write_str("preservePitch");
    }
    hash_reversed(h, project, comp_id, l);
    match &l.source {
        LayerSource::Footage { item } => {
            if let Some(ItemKind::Footage(f)) = project.item(*item).map(|i| &i.kind) {
                hash_file(h, f);
                h.write_u64(effectcraft_project::audio_tracks::layer_track(l).into());
            }
        }
        LayerSource::Comp { item } => hash_comp_sound(h, project, *item, depth + 1, seen),
        _ => {}
    }
    for (id, g) in audio_effect_groups(l) {
        hash_debug(h, g);
        hash_keys(h, project, comp_id, id, g, depth + 1, seen);
    }
}

/// Comp `id`'s sound (what a layer playing it hears): its frame rate, its
/// sequence's audio tracks and every layer or bus it mixes ([`hash_layer_sound`]). Unlike the
/// chunk fingerprints it holds no processed-audio epoch, so a chunk landing never re-keys.
fn hash_comp_sound(h: &mut KeyHasher, project: &Project, id: ItemId, depth: usize, seen: &mut Vec<(ItemId, LayerId)>) {
    let Some(c) = project.comp(id).filter(|_| depth < MAX_DEPTH) else {
        h.write(&[0]);
        return;
    };
    h.write_u64(id.0);
    h.write_u64(c.frame_rate.as_f64().to_bits());
    hash_debug(h, &c.edit.as_ref().map(|e| &e.audio_tracks));
    for (i, l) in c.layers.iter().enumerate().filter(|(_, l)| l.audio_bus.is_some() || super::audible(project, l)) {
        h.write_u64(i as u64);
        hash_layer_sound(h, project, id, l, depth, seen, true);
    }
}

/// Comp `id`'s sound as [`hash_comp_sound`] keys it: what an audio visualiser
/// hearing the comp (Audio Source ▸ Sequence Mix / All Audio Layers) draws from.
pub fn comp_sound_key(project: &Project, id: ItemId) -> u128 {
    let mut h = KeyHasher::new();
    hash_comp_sound(&mut h, project, id, 0, &mut Vec::new());
    h.finish().0
}

/// The layer cached effect `c` (static parameters `p`) on layer `l` also reads, and
/// how many frames of it at `rate` (its span, at most [`CachedAudio::aux_seconds`]); never `l`.
fn aux_layer(project: &Project, comp_id: ItemId, l: &Layer, c: &dyn CachedAudio, p: &Params, rate: u32) -> Option<(LayerId, usize)> {
    let effectcraft_project::Value::Layer(Some(id)) = p.get(c.aux_layer(p)?)? else { return None };
    let al = project.comp(comp_id)?.layer(LayerId(*id)).filter(|al| al.id != l.id)?;
    let span = units_ceil(al.out_point, rate).saturating_sub(units_ceil(al.in_point, rate)).max(0);
    let max = (c.aux_seconds(p).clamp(0.0, MAX_CONTEXT) * f64::from(rate)).ceil() as i64;
    usize::try_from(span.min(max)).ok().filter(|n| *n > 0).map(|n| (al.id, n))
}

/// The cached effects of layer `l` of comp `comp_id` at `rate`.
fn layer_plans(project: &Project, comp_id: ItemId, l: &Layer, rate: u32) -> Vec<Plan> {
    audio_effect_groups(l).enumerate().filter_map(|(i, (_, g))| plan_effect(project, comp_id, l, i, g, rate)).collect()
}

/// Every cached effect of comp `comp`'s audible layers (not its nested comps) at `rate`.
pub fn plans(project: &Project, comp: ItemId, rate: u32) -> Vec<Plan> {
    let Some(c) = project.comp(comp) else { return vec![] };
    c.layers.iter().filter(|l| super::audible(project, l)).flat_map(|l| layer_plans(project, comp, l, rate)).collect()
}

/// Does layer `l` carry a cached audio effect?
fn has_cached(l: &Layer) -> bool {
    audio_effect_groups(l).any(|(id, _)| audio_cached::is_cached(id))
}

/// The chunks plan `p` of layer `l` needs to mix comp samples `[a, b)` (clipped to the layer's
/// span; `None`: the whole span).
fn chunks_over(comp: &Comp, l: &Layer, p: &Plan, span: Option<(i64, i64)>) -> Vec<i64> {
    let rate = p.rate;
    let (in_i, out_i) = (units_ceil(l.in_point, rate), units_ceil(l.out_point, rate));
    let (a, b) = match span {
        Some((a, b)) => (a.max(in_i), b.min(out_i)),
        None => (in_i, out_i),
    };
    if a >= b || p.mode == Mode::Unsupported {
        return vec![];
    }
    let (a, b) = match (p.mode, p.source) {
        (Mode::Source, Some((_, _, len))) => {
            let range = if l.props.get("timeRemap").is_some() {
                (0, len)
            } else {
                // A reversed layer reads one comp frame earlier (`layer_resampled`).
                let back = comp.frame_rate.frame_duration();
                // Preserve Pitch (WSOLA) reads frames and a search around them.
                let speed = 100.0 / l.stretch;
                let (before, after, pad) = if (speed - 1.0).abs() >= 1e-9 && speed > 0.0 && effectcraft_project::audio_pitch::preserve_pitch(l) {
                    super::wsola::reach(rate)
                } else {
                    (0, 0, 2)
                };
                let js: Vec<i64> = [a.saturating_sub(before), a, b, b.saturating_add(after)]
                    .iter()
                    .flat_map(|s| [sample_tick(*s, rate), Tick(sample_tick(*s, rate).0.saturating_sub(back.0))])
                    .map(|t| l.layer_time(t).to_units_floor(i64::from(rate)))
                    .collect();
                let lo = js.iter().copied().min().unwrap_or(0);
                let hi = js.iter().copied().max().unwrap_or(0);
                (lo.saturating_sub(pad), hi.saturating_add(pad))
            };
            (range.0.max(0), range.1.min(len))
        }
        _ => (a, b),
    };
    if a >= b {
        return vec![];
    }
    (chunk_of(a, rate)..=chunk_of(b - 1, rate)).collect()
}

// ---------------------------------------------------------------- the store

struct Ram {
    map: BTreeMap<u128, (Arc<[f32]>, u64)>,
    bytes: usize,
    clock: u64,
}

struct Book {
    requests: Vec<Request>,
    queued: BTreeSet<u128>,
    /// Failed chunks: (comp, layer, effect uid, why).
    failed: BTreeMap<u128, (ItemId, LayerId, u64, String)>,
    building: BTreeSet<u128>,
}

static RAM: Mutex<Ram> = Mutex::new(Ram { map: BTreeMap::new(), bytes: 0, clock: 0 });
static BOOK: Mutex<Book> = Mutex::new(Book { requests: Vec::new(), queued: BTreeSet::new(), failed: BTreeMap::new(), building: BTreeSet::new() });
static EPOCH: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The disk store (`None` without a cache root: RAM only).
fn disk() -> Option<Arc<FileStore>> {
    effectcraft_cachestore::store(Kind::ProcessedAudio)
}

/// The disk entry remembering whether Voice Isolation Best runs Fast on this machine
/// (`[1.0]`) or as itself (`[0.0]`), so the chunks a fallback stored are found again after the
/// project is reopened (the session's flag starts unset).
fn fast_marker() -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.processedAudio.bestRunsFast");
    h.finish()
}

/// Restore the session's flag from [`fast_marker`] once a disk store exists.
fn restore_fast_flag() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.load(Ordering::Relaxed) {
        return;
    }
    let Some(d) = disk() else { return };
    DONE.store(true, Ordering::Relaxed);
    if d.get(fast_marker()).is_some_and(|b| from_bytes(&b).first() == Some(&1.0)) {
        audio_cached::note_best_runs_fast();
    }
}

/// Write the session's flag to [`fast_marker`].
fn remember_fast_flag() {
    if let Some(d) = disk() {
        let v = if audio_cached::best_runs_fast() { 1.0f32 } else { 0.0 };
        d.put(fast_marker(), Codec::for_precision(Precision::F32), &to_bytes(&[v]));
    }
}

/// Moves every time a chunk is stored or fails: chunk caches of layers with a cached effect key
/// by it ([`fp_salt`]).
pub fn epoch() -> u64 {
    EPOCH.load(Ordering::SeqCst)
}

/// The chunk cache salts layer `l`'s fingerprint with this: the [`epoch`] when the
/// layer has a cached effect (its sound changes when a chunk lands), else 0.
pub fn fp_salt(l: &Layer) -> u64 {
    if has_cached(l) { epoch().wrapping_add(1) } else { 0 }
}

fn ram_get(key: Key) -> Option<Arc<[f32]>> {
    let mut r = lock(&RAM);
    r.clock += 1;
    let now = r.clock;
    r.map.get_mut(&key.0).map(|e| {
        e.1 = now;
        e.0.clone()
    })
}

fn ram_put(key: Key, buf: Arc<[f32]>) {
    let size = |b: &Arc<[f32]>| b.len() * std::mem::size_of::<f32>();
    let mut r = lock(&RAM);
    r.clock += 1;
    let now = r.clock;
    let add = size(&buf);
    if let Some(old) = r.map.insert(key.0, (buf, now)) {
        r.bytes = r.bytes.saturating_sub(size(&old.0));
    }
    r.bytes = r.bytes.saturating_add(add);
    while r.bytes > RAM_BYTES && r.map.len() > 1 {
        let Some(oldest) = r.map.iter().filter(|(_, e)| e.1 != now).min_by_key(|(_, e)| e.1).map(|(k, _)| *k) else { break };
        if let Some(e) = r.map.remove(&oldest) {
            r.bytes = r.bytes.saturating_sub(size(&e.0));
        }
    }
}

fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_bytes(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Chunk `key`: RAM, then the disk store (then kept in RAM).
pub fn lookup(key: Key) -> Option<Arc<[f32]>> {
    if let Some(b) = ram_get(key) {
        return Some(b);
    }
    let raw = disk()?.get(key)?;
    let buf: Arc<[f32]> = from_bytes(&raw).into();
    ram_put(key, buf.clone());
    Some(buf)
}

/// Is chunk `key` stored (RAM or disk)?
pub fn present(key: Key) -> bool {
    lock(&RAM).map.contains_key(&key.0) || disk().is_some_and(|d| d.contains(key))
}

/// Store chunk `key` (RAM and disk) and move the epoch.
fn put(key: Key, buf: Vec<f32>) {
    if let Some(d) = disk() {
        d.put(key, Codec::for_precision(Precision::F32), &to_bytes(&buf));
    }
    ram_put(key, buf.into());
    {
        let mut b = lock(&BOOK);
        b.failed.remove(&key.0);
        b.queued.remove(&key.0);
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
}

fn fail(r: &Request, why: &str) {
    lock(&BOOK).failed.insert(r.key.0, (r.comp, r.layer, r.effect, why.to_string()));
    EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Why chunk `key` failed, if it did (it isn't requested again until [`clear_failures`]).
pub fn failure(key: Key) -> Option<String> {
    lock(&BOOK).failed.get(&key.0).map(|f| f.3.clone())
}

/// Forget the failures of the effects `which(comp, layer, effect uid)` picks (Retry, an explicit build).
pub fn clear_failures(which: impl Fn(ItemId, LayerId, u64) -> bool) {
    lock(&BOOK).failed.retain(|_, f| !which(f.0, f.1, f.2));
}

/// Queue chunk `r` for the build job (once; never a failed one).
pub fn request(r: Request) {
    let mut b = lock(&BOOK);
    if b.failed.contains_key(&r.key.0) || b.building.contains(&r.key.0) || !b.queued.insert(r.key.0) {
        return;
    }
    b.requests.push(r);
}

/// The queued requests, taken.
pub fn take_requests() -> Vec<Request> {
    let mut b = lock(&BOOK);
    b.queued.clear();
    std::mem::take(&mut b.requests)
}

/// Is chunk `key` queued? (A test's view of one key: [`take_requests`] would take
/// the other tests' requests too.)
#[cfg(test)]
pub(super) fn queued(key: Key) -> bool {
    lock(&BOOK).queued.contains(&key.0)
}

/// Are chunks queued?
pub fn has_requests() -> bool {
    !lock(&BOOK).requests.is_empty()
}

/// Drop the queued requests `which` picks (Cancel).
pub fn drop_requests(which: impl Fn(&Request) -> bool) {
    let mut b = lock(&BOOK);
    let (drop, keep): (Vec<Request>, Vec<Request>) = std::mem::take(&mut b.requests).into_iter().partition(|r| which(r));
    for r in &drop {
        b.queued.remove(&r.key.0);
    }
    b.requests = keep;
}

/// Pin every key of `keys` in `store` (the guards keep them from eviction and purge).
pub fn pin_in(store: &FileStore, keys: &[Key]) -> Vec<PinGuard> {
    keys.iter().map(|k| store.pin(*k)).collect()
}

/// Pin `keys` in the `processedAudio` store (none without a cache root).
pub fn pin(keys: &[Key]) -> Vec<PinGuard> {
    if keys.is_empty() {
        return vec![]; // no store opened for a project without cached effects
    }
    disk().map_or_else(Vec::new, |d| pin_in(&d, keys))
}

/// Every chunk key of every cached effect over its layer's span, in every comp of `project`, at
/// each of `rates` (the open project's entries, pinned by the cache budget).
pub fn keys_in_use(project: &Project, rates: &[u32]) -> Vec<Key> {
    let mut out = BTreeSet::new();
    for (id, item) in &project.items {
        let ItemKind::Comp(comp) = &item.kind else { continue };
        for rate in rates.iter().copied().filter(|r| *r > 0) {
            for l in comp.layers.iter().filter(|l| has_cached(l) && super::audible(project, l)) {
                for p in layer_plans(project, *id, l, rate) {
                    out.extend(chunks_over(comp, l, &p, None).into_iter().map(|k| p.key(k)));
                }
            }
        }
    }
    out.into_iter().collect()
}

// ---------------------------------------------------------------- strict scope and misses

thread_local! {
    static STRICT: Cell<u32> = const { Cell::new(0) };
    /// Misses on this thread since [`Misses::start`]: (count, a missed chunk had failed).
    static MISSES: Cell<(u64, bool)> = const { Cell::new((0, false)) };
}

/// While held, a miss on this thread is an export's: it counts an AI step failure
/// ([`crate::ai::note_step_failure`]) and queues nothing. The export's mix holds it.
pub struct Strict(());

/// Enter the strict scope (see [`Strict`]).
pub fn strict() -> Strict {
    STRICT.with(|s| s.set(s.get().saturating_add(1)));
    Strict(())
}

impl Drop for Strict {
    fn drop(&mut self) {
        STRICT.with(|s| s.set(s.get().saturating_sub(1)));
    }
}

pub(super) fn is_strict() -> bool {
    STRICT.with(Cell::get) > 0
}

/// A chunk of `p` isn't there.
fn miss(p: &Plan, k: i64) {
    let key = p.key(k);
    let failed = failure(key).is_some();
    MISSES.with(|m| {
        let (n, f) = m.get();
        m.set((n.saturating_add(1), f || failed));
    });
    if is_strict() {
        crate::ai::note_step_failure(1, &format!("processed audio for {} isn't ready ({})", p.layer_name, p.name));
    } else {
        request(p.request(k));
    }
}

fn misses_reset() {
    MISSES.with(|m| m.set((0, false)));
}

/// (also read by a visualiser hearing its comp's mix, `crate::visualiser`.)
pub(crate) fn misses() -> (u64, bool) {
    MISSES.with(Cell::get)
}

// ---------------------------------------------------------------- the mixer step

/// Frames `from .. from + m` (of `0 .. C`) of chunk `k` of plan `p`, whose stored
/// entry is `w`. With a crossfaded seam the entry holds [`Plan::fade`] frames more on each side,
/// and the frames within `fade` of either seam are crossfaded with the neighbouring chunk's
/// overlap when that chunk is stored (otherwise this chunk's own frames play): a raised cosine,
/// scaled by the two overlaps' correlation so the level holds whether they agree (a sum of 1) or
/// not (equal power).
fn chunk_span(p: &Plan, k: i64, w: &[f32], from: usize, m: usize) -> Vec<f32> {
    let f = usize::try_from(p.fade).unwrap_or(0);
    // `n_ch` samples per frame (stems side by side).
    let n_ch = p.chans.max(2);
    let mut out = w.get((f + from) * n_ch..(f + from + m) * n_ch).map_or_else(|| vec![0.0; m * n_ch], <[f32]>::to_vec);
    if f == 0 {
        return out;
    }
    let c = usize::try_from(chunk_frames(p.rate)).unwrap_or(0);
    // (neighbour entry, where the shared 2·fade frames start in it, where they start in `w`)
    let prev = (from < f).then(|| lookup(p.key(k - 1))).flatten().map(|n| (n, c, 0usize));
    let next = (from + m + f > c).then(|| lookup(p.key(k + 1))).flatten().map(|n| (n, 0usize, c));
    let corr = |side: &Option<(Arc<[f32]>, usize, usize)>| -> Vec<f64> {
        let Some((n, at_n, at_w)) = side else { return vec![1.0; n_ch] };
        let mut r = vec![1.0; n_ch];
        for (ch, rc) in r.iter_mut().enumerate() {
            let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..2 * f {
                let (Some(x), Some(y)) = (n.get((at_n + i) * n_ch + ch), w.get((at_w + i) * n_ch + ch)) else { continue };
                let (x, y) = (f64::from(*x), f64::from(*y));
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            *rc = if aa > 0.0 && bb > 0.0 { (ab / (aa * bb).sqrt()).clamp(-0.5, 1.0) } else { 1.0 };
        }
        r
    };
    let (rp, rn) = (corr(&prev), corr(&next));
    let span = (2 * f) as f64;
    for i in 0..m {
        let o = from + i;
        // (the neighbour, its stored frame, the neighbour's weight, this chunk's weight, ρ)
        let (side, j, wn, wo, rho) = if o < f {
            let (a, b) = effectcraft_effects::audio_pitch::seam_weights((o + f) as f64 / span);
            (&prev, f + c + o, a, b, &rp)
        } else if o + f >= c {
            let (a, b) = effectcraft_effects::audio_pitch::seam_weights((o + f - c) as f64 / span);
            (&next, o + f - c, b, a, &rn)
        } else {
            continue;
        };
        let Some((nb, _, _)) = side else { continue };
        for (ch, r) in rho.iter().enumerate() {
            let g = 1.0 / (wn * wn + wo * wo + 2.0 * r * wn * wo).max(0.25).sqrt();
            if let (Some(n), Some(v)) = (nb.get(j * n_ch + ch), out.get_mut(i * n_ch + ch)) {
                *v = (g * (f64::from(*n) * wn + f64::from(*v) * wo)) as f32;
            }
        }
    }
    out
}

/// The processed source of a Source-mode plan in place of the footage's audio (any other read
/// goes to `inner`): chunks from the cache, the dry source where one is missing.
struct Processed<'a> {
    inner: &'a dyn FootageSource,
    plan: &'a Plan,
    /// The stereo stem of the entries it plays (frame samples `2·pair`, `2·pair + 1`).
    pair: usize,
    hits: AtomicU64,
}

impl FootageSource for Processed<'_> {
    fn frame(&self, item: ItemId, footage: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.inner.frame(item, footage, t)
    }
    // upstream's 8-bit levels and read files go through too (a forgotten
    // `recording` marks every render through this source incomplete: never kept on disk).
    fn frame8(&self, item: ItemId, footage: &Footage, t: Tick, float: crate::FloatCurve) -> Option<Arc<crate::disk_cache::Frame8>> {
        self.inner.frame8(item, footage, t, float)
    }
    fn recording(&self, reads: &crate::reads::ReadLog, f: &mut dyn FnMut()) {
        self.inner.recording(reads, f)
    }
    fn audio(&self, item: ItemId, footage: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        // Only the plan's own read is processed; any other goes to `inner` as asked.
        match self.plan.source {
            Some((p_item, 0, _)) if item == p_item && rate == self.plan.rate => self.audio_track(item, footage, 0, t, frames, rate),
            _ => self.inner.audio(item, footage, t, frames, rate),
        }
    }
    fn audio_track(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let Some((p_item, p_track, len)) = self.plan.source else { return self.inner.audio_track(item, footage, track, t, frames, rate) };
        if item != p_item || track != p_track || rate != self.plan.rate {
            return self.inner.audio_track(item, footage, track, t, frames, rate);
        }
        let j0 = t.to_units_floor(i64::from(rate));
        let n = i64::try_from(frames).unwrap_or(0);
        let c = chunk_frames(rate);
        let mut dry: Option<Option<Vec<f32>>> = None;
        let mut out = vec![0.0f32; frames.saturating_mul(2)];
        if n == 0 {
            return Some(out);
        }
        for k in chunk_of(j0, rate)..=chunk_of(j0 + n - 1, rate) {
            let (a, b) = ((k * c).max(j0), ((k + 1) * c).min(j0 + n));
            let wet = if b <= 0 || a >= len {
                None
            } else {
                let w = lookup(self.plan.key(k));
                if w.is_none() {
                    miss(self.plan, k);
                }
                w
            };
            let (dst, m) = (usize::try_from(a - j0).unwrap_or(0) * 2, usize::try_from(b - a).unwrap_or(0) * 2);
            match wet {
                Some(w) => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    let s = chunk_span(self.plan, k, &w, usize::try_from(a - k * c).unwrap_or(0), m / 2);
                    // This source's stem of the entry.
                    let (n_ch, at) = (self.plan.chans.max(2), 2 * self.pair);
                    if let Some(d) = out.get_mut(dst..dst + m) {
                        for (i, v) in d.iter_mut().enumerate() {
                            *v = s.get((i / 2) * n_ch + at + i % 2).copied().unwrap_or(0.0);
                        }
                    }
                }
                None => {
                    let d = dry.get_or_insert_with(|| self.inner.audio_track(item, footage, track, t, frames, rate));
                    if let (Some(s), Some(o)) = (d.as_ref().and_then(|d| d.get(dst..dst + m)), out.get_mut(dst..dst + m)) {
                        o.copy_from_slice(s);
                    }
                }
            }
        }
        Some(out)
    }
    // The rest forwarded to `inner` (a forgotten one answers the default).
    fn audio_native(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        self.inner.audio_native(item, footage, track, t, seconds)
    }
    fn frame_reduced(&self, item: ItemId, footage: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        self.inner.frame_reduced(item, footage, t, level)
    }
    fn frame_at_size(&self, item: ItemId, footage: &Footage, t: Tick, width: u32, height: u32) -> Option<Arc<Image>> {
        self.inner.frame_at_size(item, footage, t, width, height)
    }
    fn frame_with(&self, item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: crate::FloatCurve) -> Option<Arc<Image>> {
        self.inner.frame_with(item, footage, t, size, float)
    }
    fn model(&self, item: ItemId, footage: &Footage) -> Option<Arc<effectcraft_model::Model>> {
        self.inner.model(item, footage)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.inner.set_cache_budget(bytes);
    }
    fn purge(&self) {
        self.inner.purge();
    }
    fn forget(&self, path: &str) {
        self.inner.forget(path);
    }
    fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        self.inner.set_conform_folder(folder);
    }
    fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        self.inner.conformed_path(path, rate)
    }
    fn set_hardware_decode(&self, on: crate::HardwareDecode) {
        self.inner.set_hardware_decode(on);
    }
    fn cache_budget(&self) -> Option<usize> {
        self.inner.cache_budget()
    }
    fn vector_frame(&self, item: ItemId, footage: &Footage, scale: f64) -> Option<Arc<Image>> {
        self.inner.vector_frame(item, footage, scale)
    }
    fn cancellable(&self, cancel: &Arc<std::sync::atomic::AtomicBool>, f: &mut dyn FnMut()) {
        self.inner.cancellable(cancel, f);
    }
    fn called_off(&self) -> bool {
        self.inner.called_off()
    }
    fn problem(&self, footage: &Footage) -> Option<String> {
        self.inner.problem(footage)
    }
    fn decode_counters(&self) -> Option<crate::DecodeCounters> {
        self.inner.decode_counters()
    }
    fn thumbnail_at(&self, item: ItemId, footage: &Footage, t: Tick, max_side: u32) -> Option<Arc<Image>> {
        self.inner.thumbnail_at(item, footage, t, max_side)
    }
    fn warm(&self, item: ItemId, footage: &Footage, t: Tick, level: u8, float: crate::FloatCurve) -> bool {
        self.inner.warm(item, footage, t, level, float)
    }
    fn decode_ahead(&self, item: ItemId, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: crate::FloatCurve) {
        self.inner.decode_ahead(item, footage, times, level, size, float);
    }
}

impl MixEnv<'_> {
    /// The cached step of rack effect group `g` of layer `l` (class `c`): `buf` holds its dry
    /// input, frame 0 at comp sample `origin`; `steps` its live parameters over `buf`. Leaves `buf`
    /// as it is when nothing processed is there (pass-through).
    pub(super) fn cached_step(&self, l: &Layer, g: &PropGroup, c: &dyn CachedAudio, steps: &[Step], buf: &mut [f32], origin: i64) {
        let Some(index) = super::audio_effect_index(l, g.uid) else { return };
        let Some(p) = plan_effect(self.project, self.comp_id, l, index, g, self.rate) else { return };
        let m = buf.len() / 2;
        let wet = match p.mode {
            Mode::Unsupported => None,
            Mode::Source => {
                // One pass per stereo stem, interleaved back side by side.
                let n_ch = p.chans.max(2);
                let mut wet = vec![0.0f32; m * n_ch];
                let mut hits = 0;
                for pair in 0..n_ch / 2 {
                    let src = Processed { inner: self.footage, plan: &p, pair, hits: AtomicU64::new(0) };
                    let env = MixEnv { footage: &src, ..*self };
                    let w = env.layer_raw(l, origin, m, false);
                    hits += src.hits.load(Ordering::Relaxed);
                    for (i, v) in w.iter().enumerate().take(m * 2) {
                        if let Some(o) = wet.get_mut((i / 2) * n_ch + 2 * pair + i % 2) {
                            *o = *v;
                        }
                    }
                }
                (hits > 0).then_some(wet)
            }
            Mode::Layer => self.layer_wet(l, &p, buf, origin),
        };
        let Some(wet) = wet else { return };
        let mut out = vec![0.0f32; buf.len()];
        c.mix(buf, &wet, steps, &mut out);
        buf.copy_from_slice(&out);
    }

    /// Layer mode: the processed signal over `dry`'s samples (frame 0 at comp sample `origin`),
    /// the dry input where a chunk is missing; `None` when none is there.
    fn layer_wet(&self, l: &Layer, p: &Plan, dry: &[f32], origin: i64) -> Option<Vec<f32>> {
        let rate = self.rate;
        let n = i64::try_from(dry.len() / 2).unwrap_or(0);
        if n == 0 {
            return None;
        }
        let (in_i, out_i) = (units_ceil(l.in_point, rate), units_ceil(l.out_point, rate));
        let c = chunk_frames(rate);
        // `n_ch` samples per frame: the dry input in every stem where a chunk is missing.
        let n_ch = p.chans.max(2);
        let mut out: Vec<f32> = dry.chunks(2).flat_map(|fr| fr.iter().copied().cycle().take(n_ch)).collect();
        let mut any = false;
        for k in chunk_of(origin, rate)..=chunk_of(origin + n - 1, rate) {
            let (a, b) = ((k * c).max(origin), ((k + 1) * c).min(origin + n));
            // Outside the layer's span the mix never hears it.
            if b <= in_i || a >= out_i {
                continue;
            }
            let Some(w) = lookup(p.key(k)) else {
                miss(p, k);
                continue;
            };
            any = true;
            let (dst, m) = (usize::try_from(a - origin).unwrap_or(0) * n_ch, usize::try_from(b - a).unwrap_or(0) * n_ch);
            let s = chunk_span(p, k, &w, usize::try_from(a - k * c).unwrap_or(0), m / n_ch);
            if let Some(d) = out.get_mut(dst..dst + m) {
                d.copy_from_slice(&s);
            }
        }
        any.then_some(out)
    }
}

// ---------------------------------------------------------------- building

/// What one chunk's build did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Built {
    Stored,
    /// Stored, made by another separator than asked (Voice Isolation Best ran Fast).
    StoredFallback,
    /// The project changed since it was requested: nothing to do.
    Stale,
    /// Its input (the chain before it) still misses a processed chunk: try again later.
    Deferred,
}

struct Job<'a> {
    cancel: &'a dyn Fn() -> bool,
}

impl AudioJob for Job<'_> {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        (self.cancel)()
    }
}

/// Marks a key as building until dropped.
struct Building(u128);

impl Drop for Building {
    fn drop(&mut self) {
        lock(&BOOK).building.remove(&self.0);
    }
}

/// Build the chunk `r` asks for (a failure is remembered and returned).
pub fn build(project: &Project, footage: &dyn FootageSource, expr: Option<&dyn ExprHost>, r: &Request, cancel: &dyn Fn() -> bool) -> Result<Built, String> {
    let Some(comp) = project.comp(r.comp) else { return Ok(Built::Stale) };
    let Some(l) = comp.layers.iter().find(|l| l.id == r.layer) else { return Ok(Built::Stale) };
    let Some((index, g)) = audio_effect_groups(l).enumerate().find(|(_, (_, g))| g.uid == r.effect).map(|(i, (_, g))| (i, g)) else { return Ok(Built::Stale) };
    let Some(p) = plan_effect(project, r.comp, l, index, g, r.rate) else { return Ok(Built::Stale) };
    // A request made before (or after) the session found that Voice Isolation Best runs
    // Fast here is the same chunk under the other key: still current.
    let same = |fast: bool| audio_cached::keyed_as(fast, || plan_effect(project, r.comp, l, index, g, r.rate).map(|q| q.key(r.chunk))) == Some(r.key);
    if (p.key(r.chunk) != r.key && !same(true) && !same(false)) || p.mode == Mode::Unsupported {
        return Ok(Built::Stale);
    }
    if present(p.key(r.chunk)) {
        return Ok(Built::Stored);
    }
    let Some(c) = audio_cached::get(&p.id) else { return Ok(Built::Stale) };
    lock(&BOOK).building.insert(r.key.0);
    let _building = Building(r.key.0);
    let rate = r.rate;
    let cf = chunk_frames(rate);
    let start = r.chunk.saturating_mul(cf).saturating_sub(p.ctx);
    let n = usize::try_from(cf.saturating_add(p.ctx.saturating_mul(2))).unwrap_or(0);
    let env = MixEnv { project, footage, expr, comp_id: r.comp, comp, rate, depth: 0 };
    let (input, steps) = match p.source {
        Some((item, track, _)) if p.mode == Mode::Source => {
            let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return Ok(Built::Stale) };
            // Silence before the source.
            let skip = usize::try_from((-start).max(0)).unwrap_or(0).min(n);
            let mut input = vec![0.0f32; skip * 2];
            match footage.audio_track(item, f, track, sample_tick(start.max(0), rate), n - skip, rate) {
                Some(a) => input.extend(a),
                None => {
                    let why = format!("the audio of {} can't be read", f.path);
                    fail(r, &why);
                    return Err(why);
                }
            }
            input.resize(n * 2, 0.0);
            (input, vec![Step { at: 0, params: env.params(l, g, sample_tick(start, rate)) }])
        }
        _ => {
            misses_reset();
            let input = super::layer_audio_until(project, footage, expr, r.comp, r.layer, index, sample_tick(start, rate), n, rate);
            match misses() {
                (_, true) => {
                    let why = "an earlier processed effect on this layer failed".to_string();
                    fail(r, &why);
                    return Err(why);
                }
                (k, _) if k > 0 => return Ok(Built::Deferred),
                _ => {}
            }
            (input, env.rack_steps(l, g, start, n))
        }
    };
    // The other layer's audio the effect reads (Convolution Reverb's IR layer).
    let aux = match p.aux.and_then(|(id, n)| comp.layer(id).map(|al| (al, n))) {
        Some((al, n)) => {
            misses_reset();
            let a = super::layer_audio_until(project, footage, expr, r.comp, al.id, usize::MAX, al.in_point, n, rate);
            match misses() {
                (_, true) => {
                    let why = format!("the processed audio of layer {} failed", al.name);
                    fail(r, &why);
                    return Err(why);
                }
                (k, _) if k > 0 => return Ok(Built::Deferred),
                _ => {}
            }
            Some(a)
        }
        None => None,
    };
    let job = Job { cancel };
    let _ = audio_cached::take_fell_back_here();
    let fast_before = audio_cached::best_runs_fast();
    let out = match c.render_aux(&job, &input, rate, &steps, aux.as_deref()) {
        // `chans` samples per input frame.
        Ok(o) if o.len() == input.len() / 2 * p.chans => o,
        Ok(o) => {
            let why = format!("{} returned {} samples for {}", p.name, o.len(), input.len() / 2 * p.chans);
            fail(r, &why);
            return Err(why);
        }
        Err(_) if cancel() => return Err(CANCELLED.to_string()),
        Err(e) => {
            fail(r, &e);
            return Err(e);
        }
    };
    // With the crossfade margins.
    let from = usize::try_from(p.ctx - p.fade).unwrap_or(0) * p.chans;
    let to = from + usize::try_from(cf + 2 * p.fade).unwrap_or(0) * p.chans;
    let Some(chunk) = out.get(from..to) else { return Ok(Built::Stale) };
    // A separator that ran another model than asked (Voice Isolation Best on a card without
    // room for it ran Fast): the chunk is stored under the key of what ran (the effect keys that
    // mode as Fast from now on), never under the asked model's.
    // Always under the key the effect has now, after this render told the session
    // what runs (a request made before that keeps its old key, which nothing reads any more).
    let fell = audio_cached::take_fell_back_here();
    if audio_cached::best_runs_fast() != fast_before {
        remember_fast_flag();
    }
    let key = plan_effect(project, r.comp, l, index, g, r.rate).map_or(r.key, |p| p.key(r.chunk));
    put(key, chunk.to_vec());
    Ok(if fell { Built::StoredFallback } else { Built::Stored })
}

/// What [`run`] did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub built: usize,
    /// Of those, chunks made by another separator than asked ([`Built::StoredFallback`]).
    pub fell_back: usize,
    /// Requests that failed, with why.
    pub failed: Vec<(Request, String)>,
    /// Requests still waiting for an earlier processed chunk.
    pub deferred: Vec<Request>,
}

/// Build `reqs`: one effect's chunks in order (the ones asked for first first), earlier effects
/// of a layer before later ones (a later one's input needs them), deferred ones again after the
/// others. `before(request, done, total)` runs before each build and returns `false` to stop
/// (`Err(CANCELLED)`); with `stop_on_fail` the first failure ends the run with
/// `"<effect> on <layer>: <why>"`.
pub fn run(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    mut reqs: Vec<Request>,
    stop_on_fail: bool,
    before: &mut dyn FnMut(&Request, usize, usize) -> bool,
    cancel: &dyn Fn() -> bool,
) -> Result<Report, String> {
    reqs.sort_by_key(|r| (r.comp.0, r.layer.0, r.index));
    let mut seen = BTreeSet::new();
    reqs.retain(|r| seen.insert(r.key.0));
    let total = reqs.len();
    let mut report = Report::default();
    let mut done = 0usize;
    for _pass in 0..4 {
        let this_pass = reqs.len();
        let mut again = vec![];
        for r in reqs {
            if !before(&r, done, total) || cancel() {
                return Err(CANCELLED.to_string());
            }
            match build(project, footage, expr, &r, cancel) {
                Ok(Built::Stored) => {
                    report.built += 1;
                    done += 1;
                }
                Ok(Built::StoredFallback) => {
                    report.built += 1;
                    report.fell_back += 1;
                    done += 1;
                }
                Ok(Built::Stale) => done += 1,
                Ok(Built::Deferred) => again.push(r),
                Err(e) if e == CANCELLED => return Err(e),
                Err(e) => {
                    done += 1;
                    if stop_on_fail {
                        return Err(named(project, &r, &e));
                    }
                    report.failed.push((r, e));
                }
            }
        }
        let progressed = again.len() < this_pass;
        reqs = again;
        if reqs.is_empty() || !progressed {
            break;
        }
    }
    report.deferred = reqs;
    Ok(report)
}

/// "<effect> on <layer>: <why>".
fn named(project: &Project, r: &Request, why: &str) -> String {
    let l = project.comp(r.comp).and_then(|c| c.layers.iter().find(|l| l.id == r.layer));
    let layer = l.map_or_else(|| "a layer".to_string(), |l| l.name.clone());
    let effect = l
        .and_then(|l| audio_effect_groups(l).find(|(_, g)| g.uid == r.effect))
        .and_then(|(id, _)| audio_rack::get(id))
        .map_or_else(|| "A processed audio effect".to_string(), |e| e.spec().name.to_string());
    format!("{effect} on {layer}: {why}")
}

/// The chunks a mix of comp `comp` over comp samples `[a, b)` at `rate` needs that are not stored
/// (its nested comps' over their whole length), and the unsupported effects it would hear.
fn needed(project: &Project, comp: ItemId, span: Option<(i64, i64)>, rate: u32, depth: usize, out: &mut Vec<Request>, bad: &mut Vec<String>) {
    let Some(c) = project.comp(comp) else { return };
    if depth >= MAX_DEPTH {
        return;
    }
    for l in c.layers.iter().filter(|l| super::audible(project, l)) {
        for p in layer_plans(project, comp, l, rate) {
            if p.mode == Mode::Unsupported {
                bad.push(format!("{} on {}: not supported on precomp layers", p.name, p.layer_name));
                continue;
            }
            for k in chunks_over(c, l, &p, span) {
                if !present(p.key(k)) {
                    out.push(p.request(k));
                }
            }
            // A muted aux layer's own cached effects over what the render
            // reads of it (its build would otherwise wait on chunks nobody asks for).
            if let Some(al) = p.aux.and_then(|(id, n)| c.layer(id).map(|al| (al, n))).filter(|(al, _)| !super::audible(project, al)) {
                let (al, n) = al;
                let margin = (MARGIN_SECONDS * f64::from(rate)).ceil() as i64;
                let a = units_ceil(al.in_point, rate);
                let b = a.saturating_add(i64::try_from(n).unwrap_or(0));
                for ap in layer_plans(project, comp, al, rate).into_iter().filter(|ap| ap.mode != Mode::Unsupported) {
                    for k in chunks_over(c, al, &ap, Some((a.saturating_sub(margin), b.saturating_add(margin)))) {
                        if !present(ap.key(k)) {
                            out.push(ap.request(k));
                        }
                    }
                }
            }
        }
        if let LayerSource::Comp { item } = &l.source
            && !project.comp_contains(*item, comp)
        {
            needed(project, *item, None, rate, depth + 1, out, bad);
        }
    }
}

/// The sample rate an export of output module `om` mixes and writes its sound at
/// (the export's `loudness::written_format` reads it; a test there pins its movie writer and
/// `wants_audio` to these two): Opus's 48 kHz for WebM (the panel hides the rate there, and a
/// module switched from H.264 keeps its 44.1 kHz), else the module's rate clamped to 8-192 kHz.
pub fn written_audio_rate(om: &OutputModule) -> u32 {
    if om.format == OutputFormat::WebM { 48_000 } else { om.audio_sample_rate.clamp(8_000, 192_000) }
}

/// Can an export of `om` write sound (`export::wants_audio` before its Auto
/// check): WAV / AIFF always (their file is the sound), a movie unless Audio Output is Off, an
/// image sequence or GIF never.
pub fn writes_audio(om: &OutputModule) -> bool {
    om.format.is_audio_only() || (om.format.supports_audio() && om.audio != AudioOutput::Off)
}

/// The frames around a span of comp `comp` at `rate` (whose ends are `times`) that
/// [`prepare`] builds: the farthest an export's chunked mix reads a layer with a cached effect
/// ([`super::chunks::export_reach`]: its own and its buses' export chunks, pre-rolls and
/// latencies; plus a sidechain owner's, whose key is read from before its own chunks), plus two
/// seconds of slack (the chains' parameter grids, as [`MARGIN_SECONDS`]'s); at least
/// [`MARGIN_SECONDS`] (the per-block mix's reach).
fn export_margin(project: &Project, footage: &dyn FootageSource, expr: Option<&dyn ExprHost>, comp: ItemId, times: &[Tick], rate: u32) -> i64 {
    let base = (MARGIN_SECONDS * f64::from(rate)).ceil() as i64;
    let Some(c) = project.comp(comp) else { return base };
    let env = MixEnv { project, footage, expr, comp_id: comp, comp: c, rate, depth: 0 };
    let reach = |l: &Layer| super::chunks::export_reach(&env, l, times);
    let cached = c.layers.iter().filter(|l| super::audible(project, l) && has_cached(l)).map(&reach).max();
    // A layer or bus whose sidechain listens to one reads its sound from before its own chunks.
    let key = c.layers.iter().filter(|l| super::chunks::keyed(l)).map(&reach).max().unwrap_or(0);
    cached.map_or(base, |r| r.saturating_add(key).saturating_add(2 * i64::from(rate)).max(base))
}

/// Before an export or a measurement: build every missing chunk the mix of each `(comp, start,
/// end)` at `rate` hears (and its margin). `note` gets "Processing audio for <layer>" before each
/// layer's chunks. A failure, or a cached effect on a precomp layer, ends it with
/// `"<effect> on <layer>: <why>"`; `cancel` returning true with [`CANCELLED`]. Returns the number
/// of chunks built.
pub fn prepare(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    spans: &[(ItemId, Tick, Tick)],
    rate: u32,
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<usize, String> {
    if rate == 0 {
        return Ok(0);
    }
    let (mut reqs, mut bad) = (vec![], vec![]);
    for (comp, a, b) in spans {
        let margin = export_margin(project, footage, expr, *comp, &[*a, *b], rate);
        let (a, b) = (a.to_units_floor(i64::from(rate)).saturating_sub(margin), b.to_units_floor(i64::from(rate)).saturating_add(margin));
        needed(project, *comp, Some((a, b)), rate, 0, &mut reqs, &mut bad);
    }
    if let Some(e) = bad.into_iter().next() {
        return Err(e);
    }
    if reqs.is_empty() {
        return Ok(0);
    }
    // An export tries again what failed in the preview.
    let keys: BTreeSet<u128> = reqs.iter().map(|r| r.key.0).collect();
    lock(&BOOK).failed.retain(|k, _| !keys.contains(k));
    let mut last: Option<LayerId> = None;
    let report = run(
        project,
        footage,
        expr,
        reqs,
        true,
        &mut |r, _, _| {
            if last != Some(r.layer) {
                last = Some(r.layer);
                let name = project.comp(r.comp).and_then(|c| c.layers.iter().find(|l| l.id == r.layer)).map_or_else(String::new, |l| l.name.clone());
                note(&format!("Processing audio for {name}"));
            }
            true
        },
        cancel,
    )?;
    if let Some(r) = report.deferred.first() {
        return Err(named(project, r, "its input couldn't be processed"));
    }
    Ok(report.built)
}

// ---------------------------------------------------------------- status

/// How far a cached effect is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ready,
    Building,
    Pending,
    Failed,
    Unsupported,
}

impl State {
    pub fn id(self) -> &'static str {
        match self {
            State::Ready => "ready",
            State::Building => "building",
            State::Pending => "pending",
            State::Failed => "failed",
            State::Unsupported => "unsupported",
        }
    }
}

/// A cached effect's status over its layer's whole span.
#[derive(Clone, Debug)]
pub struct Status {
    pub plan: Plan,
    pub state: State,
    pub ready: usize,
    pub total: usize,
    pub why: Option<String>,
}

impl Status {
    /// 0 … 1.
    pub fn progress(&self) -> f64 {
        if self.total == 0 { 1.0 } else { self.ready as f64 / self.total as f64 }
    }
}

/// The status of every cached effect of comp `comp`'s layers that `layers` picks (all when
/// `None`) at `rate`. With `queue`, missing chunks are requested (the build job then starts).
pub fn status(project: &Project, comp: ItemId, layers: Option<&[LayerId]>, rate: u32, queue: bool) -> Vec<Status> {
    let Some(c) = project.comp(comp) else { return vec![] };
    let mut out = vec![];
    for l in c.layers.iter().filter(|l| layers.is_none_or(|ids| ids.contains(&l.id))) {
        for p in layer_plans(project, comp, l, rate) {
            if p.mode == Mode::Unsupported {
                out.push(Status { plan: p, state: State::Unsupported, ready: 0, total: 0, why: Some("not supported on precomp layers".into()) });
                continue;
            }
            let chunks = chunks_over(c, l, &p, None);
            let (mut ready, mut why, mut building) = (0, None, false);
            for k in &chunks {
                let key = p.key(*k);
                if present(key) {
                    ready += 1;
                    continue;
                }
                let b = lock(&BOOK);
                if let Some(f) = b.failed.get(&key.0) {
                    why.get_or_insert_with(|| f.3.clone());
                } else if b.building.contains(&key.0) {
                    building = true;
                } else if queue {
                    drop(b);
                    request(p.request(*k));
                }
            }
            let state = if why.is_some() {
                State::Failed
            } else if ready == chunks.len() {
                State::Ready
            } else if building {
                State::Building
            } else {
                State::Pending
            };
            out.push(Status { plan: p, state, ready, total: chunks.len(), why });
        }
    }
    out
}

#[cfg(test)]
#[path = "tests_processed_audio.rs"]
mod tests;
