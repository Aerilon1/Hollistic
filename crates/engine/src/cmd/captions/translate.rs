//! `captions.translate`: Translate to English. The source track's clips are
//! recognised in the background with Whisper's translate task (`large-v3`: English only), the
//! English transcripts go into `Captions::translations` (the footage's own transcripts stay as
//! recognised), and a second track that reads them (`task: Translate`) is made above the source
//! track, in one undo step. The pure parts are `effectcraft_captions::translate`.

use effectcraft_captions::cache::{cache_name, write_cache};
use effectcraft_captions::plan::{Again, needs, vocab_hash};
use effectcraft_captions::speech::{self, Request};
use effectcraft_captions::stream;
use effectcraft_captions::translate as tr;
use effectcraft_project::captions::{Captions, SourceKey, Transcript};
use effectcraft_project::{ItemId, ItemKind, LayerId, LayerSource};
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::{Got, cache_dir, caps, has_captions, quality_p, quiet, recognise_pieces, track_id};
use crate::commands::{CommandSpec, b_p, bad, comp_id, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

/// The start of the error when the translating model isn't downloaded (the add-on's
/// `needs_download_text`): the app offers the Translate to English add-on (nothing downloads on
/// its own).
pub const NOT_DOWNLOADED: &str = "Translate to English needs a ";

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "captions.translate",
        "Translate Captions to English",
        [],
        None,
        "{comp?, track? (the captions to translate; default the comp's first track), model?: large-v3|medium (default: large-v3, or medium on a graphics card under 8 GB; whichever of the two is installed when the other isn't), quality?: auto|fast|accurate, again? (true: recognise afresh, not from the cache), wait?} → {track, source, words, note}. Recognises the source track's footage clips with Whisper's translate task in the background (progress, Cancel changes nothing) and makes a second caption track above it that shows the English words (the source's length, rules and look; hand edits stay with the source). Run again: the translation is replaced, on the same track. Word times come from Whisper's attention, not the aligner. Needs the large-v3 model (3.1 GB: the `translate` AI add-on, setup.download; never downloaded on its own); a track already in English can't be translated",
        has_captions,
        translate
    )]
}

/// The footage clips with sound that feed `track` (what the translation recognises).
fn clips_of(s: &Session, cid: ItemId, track: u64) -> Vec<(LayerId, SourceKey)> {
    let Some(comp) = s.project.comp(cid) else { return vec![] };
    let Some(t) = comp.captions.as_ref().and_then(|c| c.track(track)) else { return vec![] };
    comp.layers
        .iter()
        .filter(|l| l.caption.is_none() && l.stretch > 0.0 && l.out_point > l.in_point)
        .filter_map(|l| {
            let LayerSource::Footage { item } = &l.source else { return None };
            let Some(ItemKind::Footage(f)) = s.project.item(*item).map(|i| &i.kind) else { return None };
            let key = SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) };
            (f.has_audio && !f.missing && stream::feeds(t, l, key)).then_some((l.id, key))
        })
        .collect()
}

fn translate(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.translate";
    let vram = crate::hardware::facts(s).vram_total;
    let cid = comp_id(s, p)?;
    let src_id = track_id(s, p, cid, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let src = caps(&s.project, cid).and_then(|c| c.track(src_id)).cloned().ok_or_else(|| bad(CMD, format!("no caption track {src_id}")))?;
    if let Some(why) = tr::cannot_translate(&s.project, comp, &src) {
        return Err(bad(CMD, why));
    }
    let asked = str_p(p, "model").map(|m| m.trim().trim_start_matches("whisper-").to_string()).filter(|m| !m.is_empty());
    if let Some(model) = asked.as_deref().filter(|m| !tr::MODELS.contains(m)) {
        return Err(bad(CMD, format!("model: large-v3|medium, not `{model}` (translation needs Whisper large-v3 or medium)")));
    }
    let found = clips_of(s, cid, src_id);
    if found.is_empty() {
        return Err(bad(CMD, "the track has no footage clip with sound to translate (the comp mix and precomps aren't translated)"));
    }
    let clips: Vec<LayerId> = found.iter().map(|(l, _)| *l).collect();
    let mut sources: Vec<SourceKey> = found.iter().map(|(_, k)| *k).collect();
    sources.sort();
    sources.dedup();
    let rec = speech::recognizer().ok_or_else(|| {
        bad(CMD, "speech recognition isn't available here (it runs in Hollistic's AI helper, which only the Hollistic app and its command-line tool start)")
    })?;
    rec.check().map_err(|e| bad(CMD, e))?;
    // Asked before the download: a host that lists its models and hasn't this one says so.
    let listed = rec.models();
    // No model asked for: the one that fits the card (medium under 8 GB) and is installed.
    let model = match asked {
        Some(m) => m,
        None => default_model(vram, |m| listed.iter().any(|(name, have, _)| *name == m && *have)).to_string(),
    };
    if !listed.is_empty() && !listed.iter().any(|(m, have, _)| *m == model && *have) {
        let mb = listed.iter().find(|(m, ..)| *m == model).map_or(tr::MODEL_MB, |(_, _, mb)| *mb);
        return Err(bad(CMD, format!("{NOT_DOWNLOADED}{:.1} GB download first (Whisper {model}).", f64::from(mb) / 1000.0)));
    }
    let language = Some(tr::track_language(&s.project, comp, &src)).filter(|l| !l.is_empty());
    let req = Request {
        wav: Default::default(),
        model: model.clone(),
        language,
        hotwords: caps(&s.project, cid).map(|c| c.vocabulary.clone()).unwrap_or_default(),
        verbatim: false,
        align: false,
        quality: quality_p(CMD, p)?,
        translate: true,
        precision: super::whisper_precision(),
    };
    let mut todo = needs(&s.project, comp, &clips, Again::Yes, &req);
    // The files recognised, so words never land on footage replaced meanwhile.
    let files: BTreeMap<ItemId, String> = todo.iter().map(|n| (n.item, n.footage.path.clone())).collect();
    let cache = cache_dir(s);
    let mut cached: Vec<(ItemId, u32, Transcript)> = vec![];
    if let Some(dir) = cache.as_ref().filter(|_| !b_p(p, "again").unwrap_or(false)) {
        let vocab = vocab_hash(&req.hotwords);
        todo.retain(|n| {
            let path = dir.join(cache_name(&n.footage, n.track, &req));
            let Some(mut t) = std::fs::read_to_string(&path).ok().and_then(|x| serde_json::from_str::<Transcript>(&x).ok()) else { return true };
            if n.spans.iter().all(|(a, b)| t.covers(*a, *b)) {
                t.vocabulary_hash = Some(vocab);
                cached.push((n.item, n.track, t));
                false
            } else {
                true
            }
        });
    }
    let finish = move |s: &mut Session, results: Vec<(ItemId, u32, Transcript)>| -> Result<Value> {
        let words: usize = results.iter().map(|r| r.2.words.len()).sum();
        let id = quiet(s, "Translate to English", |proj, _| {
            let existing = proj.comp(cid).and_then(|c| c.captions.as_ref()).and_then(|c| tr::existing(c, &sources));
            let fresh = if existing.is_none() { proj.alloc() } else { 0 };
            let same_file = |proj: &effectcraft_project::Project, item: ItemId| match proj.item(item).map(|i| &i.kind) {
                Some(ItemKind::Footage(f)) => files.get(&item).is_none_or(|p| *p == f.path),
                _ => false,
            };
            let kept: Vec<&(ItemId, u32, Transcript)> = results.iter().filter(|r| same_file(proj, r.0)).collect();
            let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
            let caps = comp.captions.get_or_insert_with(Captions::default);
            for (item, track, t) in kept {
                caps.put_translation(SourceKey::Footage { item: *item, track: *track }, t);
            }
            // Run again: the same track gets the new words (and reads the
            // clips the source track has now).
            if let Some(id) = existing {
                if let Some(t) = caps.tracks.iter_mut().find(|t| t.id == id) {
                    t.sources.clone_from(&sources);
                }
                return Ok(id);
            }
            // The source as it is now (it may have been restyled while the job ran).
            let from = caps.track(src_id).unwrap_or(&src);
            let t = tr::translation_track(from, fresh, sources.clone());
            caps.tracks.push(t);
            Ok(fresh)
        })?;
        let name = caps(&s.project, cid).and_then(|c| c.track(id)).map(|t| t.name.clone()).unwrap_or_default();
        Ok(json!({"track": id, "source": src_id, "words": words, "note": tr::TIMING_NOTE, "toast": format!("{words} English words on “{name}”")}))
    };
    if todo.is_empty() {
        return finish(s, cached);
    }
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task("captions", format!("Translate to English ({model})"), wait, move |ctl| {
        let secs: Vec<f64> = todo.iter().map(|n| n.spans.iter().map(|(a, b)| (*b - *a).seconds()).sum()).collect();
        let mut results = cached;
        let dir = std::env::temp_dir().join("effectcraft-speech");
        let progress = |k: usize, f: f64, m: &str| {
            if !m.is_empty() {
                ctl.message(m.to_string());
            }
            ctl.progress((super::job_fraction(&secs, k, f) * 1000.0) as u64, 1000)
        };
        recognise_pieces(footage.as_ref(), &todo, rate, &req, &dir, rec.as_ref(), &progress, &mut |k, got| {
            let Some(need) = todo.get(k) else { return };
            // Each piece is merged into the cache as it comes (as Auto Captions does).
            match got {
                Got::Piece(t, _) => write_cache(cache.as_deref(), need, &req, &t),
                Got::Need(t, _) => {
                    write_cache(cache.as_deref(), need, &req, &t);
                    results.push((need.item, need.track, t));
                }
            }
        })?;
        let apply: Apply = Box::new(move |s: &mut Session| finish(s, results));
        Ok(apply)
    })
}

/// A card with less memory than this translates with Whisper `medium` (about half of `large-v3`'s
/// 3.1 GB of weights) rather than `large-v3`, which leaves a 6 GB card little room for the
/// editor's own frames.
const SMALL_CARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// The translating model when none is asked for: `medium` on a small card (`vram` under 8 GB),
/// else `large-v3`; the other one when the first choice isn't installed and the other is. With
/// neither installed, the first choice (whose download the error then names).
pub(crate) fn default_model(vram: Option<u64>, installed: impl Fn(&str) -> bool) -> &'static str {
    let (first, other) = if vram.is_some_and(|v| v > 0 && v < SMALL_CARD_BYTES) { ("medium", "large-v3") } else { ("large-v3", "medium") };
    if !installed(first) && installed(other) { other } else { first }
}

#[cfg(test)]
mod default_model_tests {
    use super::default_model;

    const GB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn a_small_card_translates_with_medium_and_a_large_one_with_large_v3() {
        assert_eq!(default_model(Some(6 * GB), |_| true), "medium");
        assert_eq!(default_model(Some(16 * GB), |_| true), "large-v3");
        assert_eq!(default_model(None, |_| true), "large-v3");
    }

    #[test]
    fn the_installed_model_is_used_when_the_first_choice_is_missing() {
        assert_eq!(default_model(Some(6 * GB), |m| m == "large-v3"), "large-v3");
        assert_eq!(default_model(Some(16 * GB), |m| m == "medium"), "medium");
        assert_eq!(default_model(Some(6 * GB), |_| false), "medium");
    }
}
