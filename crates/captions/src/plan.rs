//! Thin commands — what an Auto Captions run works on: the footage tracks that need
//! recognising ([`needs`]), which earlier recognitions are stale ([`stale_parts`]), and the small
//! helpers around a run (progress, a clock string, the precomp-with-sound check). Moved from the
//! engine's `commands/captions.rs`; they need no `Session`.

use std::collections::BTreeMap;

use effectcraft_project::captions::{Recipe, Transcript};
use effectcraft_project::{Comp, Footage, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;

use crate::speech::{self, Request};

/// What one footage track needs recognised: media spans.
#[derive(Clone)]
pub struct Need {
    pub item: ItemId,
    pub footage: Footage,
    pub track: u32,
    pub spans: Vec<(Tick, Tick)>,
}

/// Merge `[a, b)` spans.
pub fn merged(mut v: Vec<(Tick, Tick)>) -> Vec<(Tick, Tick)> {
    v.retain(|(a, b)| b > a);
    v.sort();
    let mut out: Vec<(Tick, Tick)> = vec![];
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Why a precomp / nested-sequence clip can't be captioned (Auto Captions
/// listens to footage clips only): the popover, the menus and `captions.generate` say it.
pub const PRECOMP_SOUND: &str = "This clip's sound comes from a precomp: open it and caption inside";

/// `l` is a precomp / nested-sequence clip with sound, which
/// `speech_clips` skips.
pub fn precomp_has_sound(project: &Project, l: &Layer) -> bool {
    l.caption.is_none() && l.switches.audio && matches!(l.source, LayerSource::Comp { .. }) && effectcraft_project::edit_sequence::source_has_audio(project, l)
}

/// `captions.generate`'s `again`: `true` recognises afresh, `false` only
/// what no transcript covers yet, `auto` (the default) also what was recognised with other
/// settings ([`stale_parts`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Again {
    Auto,
    Yes,
    No,
}

/// A hash of a vocabulary (stored on the transcripts it was recognised with).
pub fn vocab_hash(words: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in words.join("\u{1f}").bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Whether `r` isn't `req`'s: another model (its `engine` doesn't name
/// it; no model asked for takes any), another language (Detect takes any) or another vocabulary
/// (when its hash is known); or another quality.
/// Words set by hand or imported aren't recognitions: they stay.
pub fn other_recipe(r: &Recipe, req: &Request) -> bool {
    let engine = r.engine.trim();
    if engine.is_empty() || engine == "manual" || engine.starts_with("imported") {
        return false;
    }
    if engine == effectcraft_project::captions::MIXED {
        return true;
    }
    let model = req.model.trim();
    let model = model.strip_prefix("whisper-").unwrap_or(model);
    let other_model = !model.is_empty() && !engine.split_whitespace().any(|w| w == model);
    let other_language = req.language.as_deref().is_some_and(|l| !r.language.is_empty() && !r.language.eq_ignore_ascii_case(l));
    let other_vocabulary = r.vocabulary_hash.is_some_and(|h| h != vocab_hash(&req.hotwords));
    // Another quality (Fast / Accurate) asked for: the engine names the one it
    // recognised at; one that names none was greedy, Fast. No quality asked for takes any.
    let other_quality = !req.quality.is_empty() && {
        let had = engine.split_whitespace().find(|w| speech::QUALITIES.contains(w)).unwrap_or("fast");
        had != req.quality
    };
    other_model || other_language || other_vocabulary || other_quality
}

/// The parts of `spans` to recognise for `req`: what `t` doesn't cover
/// and the covered stretches whose recipe isn't `req`'s ([`other_recipe`]), merged.
pub fn stale_parts(t: &Transcript, req: &Request, spans: &[(Tick, Tick)]) -> Vec<(Tick, Tick)> {
    let recipes = t.recipe_spans();
    let mut out = vec![];
    for &(a, b) in spans {
        out.extend(t.missing(a, b));
        for (x, y, r) in &recipes {
            let (lo, hi) = ((*x).max(a), (*y).min(b));
            if hi > lo && other_recipe(r, req) {
                out.push((lo, hi));
            }
        }
    }
    merged(out)
}

/// Media spans each footage track of `clips` needs transcribed (2 s handles), minus what its
/// transcript covers already (all of it with `again`; with `auto`, also what was
/// recognised with other settings than `req`; only those stretches, [`stale_parts`]).
pub fn needs(p: &Project, comp: &Comp, clips: &[LayerId], again: Again, req: &Request) -> Vec<Need> {
    let mut by: BTreeMap<(ItemId, u32), Vec<(Tick, Tick)>> = BTreeMap::new();
    for l in comp.layers.iter().filter(|l| clips.contains(&l.id)) {
        let LayerSource::Footage { item } = &l.source else { continue };
        let Some((a, b)) = crate::stream::media_span(l) else { continue };
        let h = Tick::from_seconds_f64(2.0);
        by.entry((*item, effectcraft_project::audio_tracks::layer_track(l))).or_default().push(((a - h).max(Tick::ZERO), b + h));
    }
    let mut out = vec![];
    for ((item, track), spans) in by {
        let Some(ItemKind::Footage(f)) = p.item(item).map(|i| &i.kind) else { continue };
        let end = f.duration;
        let spans: Vec<(Tick, Tick)> = merged(spans.into_iter().map(|(a, b)| (a, if end > Tick::ZERO { b.min(end) } else { b })).collect());
        let missing: Vec<(Tick, Tick)> = match f.transcripts.get(&track) {
            Some(t) if again == Again::No => spans.iter().flat_map(|&(a, b)| t.missing(a, b)).filter(|(a, b)| *b - *a > Tick::from_seconds_f64(0.25)).collect(),
            // What isn't covered and the stretches recognised with other
            // settings; the rest of the file keeps its words.
            Some(t) if again == Again::Auto => stale_parts(t, req, &spans).into_iter().filter(|(a, b)| *b - *a > Tick::from_seconds_f64(0.25)).collect(),
            _ => spans,
        };
        if !missing.is_empty() {
            out.push(Need { item, footage: f.clone(), track, spans: missing });
        }
    }
    out
}

/// Of `clips`, the ones caption track `track` may take when it is
/// filled from the whole comp (`captions.generate {track}` without `layers`: the Captions panel's
/// Recognise again and Transcribe N s more): those it reads already and those no other caption
/// track reads. Their footage joins the track's sources, so a clip another track captions would
/// show on both and be recognised again. A track that reads every clip (no sources) keeps all.
pub fn track_clips(comp: &Comp, track: u64, clips: &mut Vec<LayerId>) {
    use effectcraft_project::captions::SourceKey;
    let Some(caps) = comp.captions.as_ref() else { return };
    let Some(own) = caps.track(track).filter(|t| !t.sources.is_empty()) else { return };
    let elsewhere = |key: &SourceKey| caps.tracks.iter().any(|t| t.id != track && (t.sources.is_empty() || t.sources.contains(key)));
    clips.retain(|id| {
        let Some(l) = comp.layer(*id) else { return false };
        let LayerSource::Footage { item } = &l.source else { return false };
        let key = SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) };
        own.sources.contains(&key) || !elsewhere(&key)
    });
}

/// The job's progress (0–1) when need `k` of needs lasting `secs` seconds is
/// `f` done: weighted by seconds of audio, so a short clip doesn't count as much as a long one.
pub fn job_fraction(secs: &[f64], k: usize, f: f64) -> f64 {
    let total: f64 = secs.iter().sum::<f64>().max(1e-9);
    let before: f64 = secs.iter().take(k).sum();
    let this = secs.get(k).copied().unwrap_or(0.0);
    ((before + this * f.clamp(0.0, 1.0)) / total).clamp(0.0, 1.0)
}

/// "12:30", "1:02:05".
pub fn clock(secs: f64) -> String {
    let s = if secs.is_finite() { secs.max(0.0).round() as u64 } else { 0 };
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}
