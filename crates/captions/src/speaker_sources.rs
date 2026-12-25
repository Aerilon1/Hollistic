//! Thin commands — what Find Speakers listens to: the track's footage sources with
//! their speech turns ([`plan_sources`]), and a transcript opened for editing. Moved from the
//! engine's `commands/captions/speakers.rs`; the engine keeps the job that reads the audio.

use std::sync::Arc;

use effectcraft_project::captions::{SourceKey, Transcript};
use effectcraft_project::{Footage, ItemId, ItemKind, Project};
use effectcraft_time::Tick;

use crate::speakers::{self, Turn};
use crate::stream;

/// One source of the track, ready for Find Speakers.
pub struct Src {
    pub key: SourceKey,
    pub item: ItemId,
    pub audio_track: u32,
    pub footage: Footage,
    /// The media start of each word the track plays (the words the turns index).
    pub starts: Vec<Tick>,
    pub turns: Vec<Turn>,
    /// The comp time each turn's first word plays at (speakers are numbered in this order).
    pub played: Vec<Tick>,
}

/// The track's footage sources with their turns. A source without words, or the comp's own mix
/// (it has no file to read), is left out; the second answer says how many were.
pub fn plan_sources(project: &Project, cid: ItemId, tid: u64) -> Option<(Vec<Src>, usize)> {
    let comp = project.comp(cid)?;
    let track = comp.captions.as_ref().and_then(|c| c.track(tid))?;
    let mut out = vec![];
    let mut skipped = 0;
    for st in stream::streams(project, comp, track) {
        let SourceKey::Footage { item, track: audio_track } = st.source else {
            skipped += 1;
            continue;
        };
        let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { continue };
        let Some(t) = f.transcripts.get(&audio_track) else { continue };
        // The transcript's words that play in the comp, in media order, with when they play.
        let mut played: Vec<(Tick, Tick)> = st.words.iter().map(|w| (w.media, w.start)).collect();
        played.sort();
        played.dedup_by_key(|p| p.0);
        let mut starts = vec![];
        let mut words: Vec<(f64, f64, &str)> = vec![];
        let mut comp_at = vec![];
        for (media, at) in played {
            let Some(w) = t.find(media).and_then(|i| t.words.get(i)) else { continue };
            starts.push(w.start);
            words.push((w.start.seconds(), w.end.seconds(), w.text.as_str()));
            comp_at.push(at);
        }
        let turns = speakers::turns(&words);
        let played = turns.iter().map(|t| comp_at.get(t.words.start).copied().unwrap_or_default()).collect();
        out.push(Src { key: st.source, item, audio_track, footage: f.clone(), starts, turns, played });
    }
    Some((out, skipped))
}

/// The transcript of `source` (in comp `cid`, for the mix).
pub fn transcript_of(proj: &Project, cid: ItemId, source: SourceKey) -> Option<&Transcript> {
    match source {
        SourceKey::Footage { item, track } => match proj.item(item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => f.transcripts.get(&track).map(Arc::as_ref),
            _ => None,
        },
        SourceKey::Mix => proj.comp(cid).and_then(|c| c.captions.as_ref()).and_then(|c| c.mix.as_deref()),
    }
}

/// The transcript of `source` for editing.
pub fn transcript_mut(proj: &mut Project, cid: ItemId, source: SourceKey) -> Option<&mut Transcript> {
    match source {
        SourceKey::Footage { item, track } => match proj.item_mut(item).map(|i| &mut i.kind) {
            Some(ItemKind::Footage(f)) => f.transcripts.get_mut(&track).map(Arc::make_mut),
            _ => None,
        },
        SourceKey::Mix => proj.comp_mut(cid).and_then(|c| c.captions.as_mut()).and_then(|c| c.mix.as_mut()).map(Arc::make_mut),
    }
}
