//! The comp-time word streams a caption track reads: every clip's transcript words mapped from
//! media time into comp time, per source, in order.
//!
//! Clips are discovered every time (a split or a pasted copy needs no bookkeeping): footage
//! layers whose sound plays (`switches.audio`, which a muted track turns off), playing forwards,
//! not excluded, whose footage has a transcript for the audio track the layer plays. Audio plays
//! a footage layer at its layer time (time remapping changes only the picture), so a word at
//! media time `m` is heard at comp time `layer.comp_time(m)`.

use effectcraft_project::captions::{CaptionTrack, SourceKey, Task, Transcript};
use effectcraft_project::{Comp, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;

/// One word of a stream.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamWord {
    /// The transcript's text (with punctuation).
    pub text: String,
    /// Comp time.
    pub start: Tick,
    pub end: Tick,
    /// Media start (the word's identity in its transcript).
    pub media: Tick,
    pub conf: f32,
    pub filler: bool,
    /// The word's level in the audio (dBFS), when it was recorded.
    pub level: Option<f32>,
    /// Who says it (the transcript's [`effectcraft_project::captions::Word::speaker`]).
    pub speaker: Option<u32>,
    /// The clip it plays in.
    pub clip: LayerId,
    /// End of the run of this source's clips playing it (a page doesn't linger past it).
    pub chain_end: Tick,
}

/// The words of one source.
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub source: SourceKey,
    pub words: Vec<StreamWord>,
}

/// The media span `[a, b)` a clip plays (None for reversed or empty clips).
pub fn media_span(l: &Layer) -> Option<(Tick, Tick)> {
    if l.stretch <= 0.0 || l.out_point <= l.in_point {
        return None;
    }
    Some((l.layer_time(l.in_point), l.layer_time(l.out_point)))
}

/// The transcript a clip plays, and its source key.
pub fn clip_transcript<'a>(p: &'a Project, l: &Layer) -> Option<(SourceKey, &'a Transcript)> {
    let LayerSource::Footage { item } = &l.source else { return None };
    let Some(ItemKind::Footage(f)) = p.item(*item).map(|i| &i.kind) else { return None };
    let track = effectcraft_project::audio_tracks::layer_track(l);
    let t = f.transcripts.get(&track)?;
    Some((SourceKey::Footage { item: *item, track }, t.as_ref()))
}

/// The transcript `track` reads for clip `l` of `comp`: its footage's
/// ([`clip_transcript`]) or, on a translating track, the comp's English translation of that source.
pub fn track_transcript<'a>(p: &'a Project, comp: &'a Comp, track: &'a CaptionTrack, l: &Layer) -> Option<(SourceKey, &'a Transcript)> {
    if track.task == Task::Transcribe {
        // Words the track keeps for itself win over the footage's.
        if !track.own.is_empty()
            && let LayerSource::Footage { item } = &l.source
        {
            let key = SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) };
            if let Some(t) = track.own_words(key) {
                return Some((key, t.as_ref()));
            }
        }
        return clip_transcript(p, l);
    }
    let LayerSource::Footage { item } = &l.source else { return None };
    let key = SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) };
    comp.captions.as_ref()?.translation(key).map(|t| (key, t.as_ref()))
}

/// Whether a clip feeds `track`.
pub fn feeds(track: &CaptionTrack, l: &Layer, key: SourceKey) -> bool {
    feeds_with(track, l, key, l.switches.audio)
}

/// [`feeds`] with the clip's sound switch as the sequence sync is about to
/// set it (`audio_on`).
fn feeds_with(track: &CaptionTrack, l: &Layer, key: SourceKey, audio_on: bool) -> bool {
    l.caption.is_none() && audio_on && !track.exclude.contains(&l.id) && (track.sources.is_empty() || track.sources.contains(&key))
}

/// The footage clips inside the precomp layers of `comp` that its captions name
/// (`Captions::nested`: Pre-compose moved captioned clips into them), each with the precomp
/// layer's id and as a copy timed as it plays in `comp`: its media maps through the clip and
/// then the precomp layer, and its span is cut to both. Its sound plays when both the precomp
/// layer's and the clip's do. One level deep; a reversed or time-remapped precomp layer feeds
/// nothing.
pub fn nested_clips(p: &Project, comp: &Comp) -> Vec<(LayerId, Layer)> {
    use effectcraft_project::edit_sequence::audio_on;
    let Some(ids) = comp.captions.as_ref().map(|c| &c.nested).filter(|n| !n.is_empty()) else { return vec![] };
    let mut out = vec![];
    for pl in comp.layers.iter().filter(|l| ids.contains(&l.id)) {
        let LayerSource::Comp { item } = &pl.source else { continue };
        if pl.stretch <= 0.0 || pl.props.get("timeRemap").is_some() {
            continue;
        }
        let Some(inner) = p.comp(*item) else { continue };
        let outer_on = audio_on(comp, pl);
        for il in inner.layers.iter().filter(|l| l.caption.is_none() && matches!(l.source, LayerSource::Footage { .. })) {
            let mut l = il.clone();
            l.start_time = pl.comp_time(il.start_time);
            l.stretch = il.stretch * pl.stretch / 100.0;
            l.in_point = pl.comp_time(il.in_point).max(pl.in_point);
            l.out_point = pl.comp_time(il.out_point).min(pl.out_point);
            l.switches.audio = outer_on && audio_on(inner, il);
            l.clip = None;
            if l.out_point > l.in_point {
                out.push((pl.id, l));
            }
        }
    }
    out
}

/// Whether the clip playing media `span` takes a word `[start, end)` whose midpoint
/// `mid` it does not play: only when no clip of the source (`spans`) plays the midpoint (it is in
/// a cut) and this clip plays more of the word than any other (the earlier clip on a tie). A word
/// wholly inside a cut overlaps no clip and is dropped.
fn takes_cut_word(spans: &[(Tick, Tick)], span: (Tick, Tick), start: Tick, end: Tick, mid: Tick) -> bool {
    if spans.iter().any(|(a, b)| mid >= *a && mid < *b) {
        return false;
    }
    let overlap = |(a, b): (Tick, Tick)| (end.min(b) - start.max(a)).0;
    let mine = overlap(span);
    mine > 0 && spans.iter().all(|s| *s == span || overlap(*s) < mine || (overlap(*s) == mine && span.0 <= s.0))
}

/// Hollistic: a track that reads every clip's own transcript as it is (every source, no clip left
/// out, no words of its own, no translation): what the Transcript panel and `edit.cutWords`
/// without a caption track read, so editing by the words needs no captions.
pub fn clips_track(comp: &Comp) -> CaptionTrack {
    CaptionTrack::new(0, effectcraft_project::captions::Mode::Long, comp.width, comp.height)
}

/// Hollistic: the streams of every clip's own transcript in `comp` ([`clips_track`]).
pub fn clip_streams(p: &Project, comp: &Comp) -> Vec<Stream> {
    streams(p, comp, &clips_track(comp))
}

/// The streams of `track` in `comp`.
pub fn streams(p: &Project, comp: &Comp, track: &CaptionTrack) -> Vec<Stream> {
    let mut out: Vec<Stream> = vec![];
    // Per source: (clip, transcript) occurrences.
    let mut clips: Vec<(SourceKey, &Layer, &Transcript)> = vec![];
    for l in &comp.layers {
        let Some((key, t)) = track_transcript(p, comp, track, l) else { continue };
        if feeds_with(track, l, key, effectcraft_project::edit_sequence::audio_on(comp, l)) && media_span(l).is_some() {
            clips.push((key, l, t));
        }
    }
    // And the clips Pre-compose moved into a precomp layer, as they play here.
    let nested = nested_clips(p, comp);
    for (parent, l) in &nested {
        let Some((key, t)) = track_transcript(p, comp, track, l) else { continue };
        if !track.exclude.contains(parent) && feeds_with(track, l, key, l.switches.audio) && media_span(l).is_some() {
            clips.push((key, l, t));
        }
    }
    let mut keys: Vec<SourceKey> = clips.iter().map(|c| c.0).collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let mine: Vec<&(SourceKey, &Layer, &Transcript)> = clips.iter().filter(|c| c.0 == key).collect();
        // Runs of clips playing back to back (a silence cut leaves pieces end to end).
        let mut spans: Vec<(Tick, Tick)> = mine.iter().map(|c| (c.1.in_point, c.1.out_point)).collect();
        spans.sort();
        let mut chains: Vec<(Tick, Tick)> = vec![];
        for (a, b) in spans {
            match chains.last_mut() {
                Some(c) if a <= c.1 => c.1 = c.1.max(b),
                _ => chains.push((a, b)),
            }
        }
        let chain_end = |t: Tick| chains.iter().find(|c| t >= c.0 && t < c.1).map(|c| c.1).unwrap_or(t);
        let spans_of_source: Vec<(Tick, Tick)> = mine.iter().filter_map(|c| media_span(c.1)).collect();
        let mut words: Vec<StreamWord> = vec![];
        for (_, l, t) in mine {
            let Some((m0, m1)) = media_span(l) else { continue };
            // Words are capped at a few seconds: start the search a little before the clip.
            let r = t.range(m0 - Tick::from_seconds_f64(5.0), m1);
            for w in t.words.get(r).unwrap_or_default() {
                // A word belongs to the clip that plays most of it.
                let mid = Tick(w.start.0 / 2 + w.end.0 / 2);
                if (mid < m0 || mid >= m1) && !takes_cut_word(&spans_of_source, (m0, m1), w.start, w.end, mid) {
                    continue;
                }
                let start = l.comp_time(w.start).max(l.in_point);
                let end = l.comp_time(w.end).min(l.out_point).max(start);
                words.push(StreamWord {
                    text: w.text.clone(),
                    start,
                    end,
                    media: w.start,
                    conf: w.conf,
                    filler: w.filler,
                    level: w.level,
                    speaker: track.speaker_at(key, w.start, w.end), // the track's ids
                    clip: l.id,
                    chain_end: chain_end(start),
                });
            }
        }
        words.sort_by_key(|w| (w.start, w.media));
        // The same take on two lanes at once: keep one copy of each word.
        let mut kept: Vec<StreamWord> = Vec::with_capacity(words.len());
        for w in words {
            if kept.last().is_some_and(|k| k.media == w.media && k.end > w.start) {
                continue;
            }
            kept.push(w);
        }
        if !kept.is_empty() {
            out.push(Stream { source: key, words: kept });
        }
    }
    // A translating track reads the mix's translation.
    let mix = comp.captions.as_ref().and_then(|c| if track.task == Task::Translate { c.translation(SourceKey::Mix) } else { c.mix.as_ref() });
    if let Some(mix) = mix
        && (track.sources.is_empty() || track.sources.contains(&SourceKey::Mix))
    {
        let words: Vec<StreamWord> = mix
            .words
            .iter()
            .map(|w| StreamWord {
                text: w.text.clone(),
                start: w.start,
                end: w.end,
                media: w.start,
                conf: w.conf,
                filler: w.filler,
                level: w.level,
                speaker: track.speaker_at(SourceKey::Mix, w.start, w.end),
                clip: LayerId(0),
                chain_end: comp.duration,
            })
            .collect();
        if !words.is_empty() {
            out.push(Stream { source: SourceKey::Mix, words });
        }
    }
    out
}
