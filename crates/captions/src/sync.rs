//! `captions::sync`: keep every comp's caption layers consistent with its caption tracks, its
//! clips and their transcripts, after any edit (run by `Session::edit` before the sequence sync,
//! so the fades it writes are baked in the same edit).
//!
//! 1. **The user's edits come first** (unless the command that made the edit set `quiet`): a
//!    caption layer deleted since `before` leaves a tombstone (it stays gone); two layers claiming
//!    one block (split, duplicate, paste) leave the oldest as the caption and the others as plain
//!    text; a caption moved in time while its words stayed put gets a timing offset; a font,
//!    size, colour or position change goes to the track (scope All) or stays on that caption
//!    (scope This); a text change is written back into the transcript (or the caption detaches).
//! 2. **Then the layers follow the plan**: the track's streams are segmented into blocks and each
//!    block's layer is updated in place (same LayerId), created, or removed. Nothing is written
//!    for a layer whose content is already right.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_keyframe::text_doc::TextDoc;
use effectcraft_keyframe::{Gradient, Interp, Keyframe, Value};
use effectcraft_project::caption_theme::{ActiveKind, CaptionTheme, Case, Ease, Fill, PageKind, RuleKind, ThemeRef, TransitionKind, WordKind};
use effectcraft_project::captions::{BlockKey, CaptionMeta, CaptionTrack, Field, Mode, Placement, Profanity, Rules, SourceKey, SpeakerLabel};
use effectcraft_project::edit_sequence::{Fade, FadeCurve, Track};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerId, LayerSource, Project, build, styles};
use effectcraft_time::Tick;

use crate::segment::{self, Page, SegWord};
use crate::stream::{self, Stream};
use crate::{anim, emphasis, format, place, quotes};

/// How the sync treats the edit it follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncOpts {
    /// The edit was a captions command: caption layers it changed aren't the user's edits.
    pub quiet: bool,
    /// Edit scope "This caption": a style or position change stays on that caption.
    pub this_scope: bool,
}

/// One display token of a block.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub text: String,
    /// The transcript's text.
    pub raw: String,
    pub start: Tick,
    pub end: Tick,
    pub media: Tick,
    /// The media time of its last transcript word: `media` unless it joins several
    /// (Numbers ▸ Digits: "twenty five percent" → "25%").
    pub media_last: Tick,
    pub conf: f32,
    /// An emphasised word (the automatic picks, then the track's marks).
    pub emphasis: bool,
    /// Who says it.
    pub speaker: Option<u32>,
}

/// A planned caption block.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub track: u64,
    pub source: SourceKey,
    pub key: BlockKey,
    /// Comp time from its words (frames), before any timing offset.
    pub start: Tick,
    pub end: Tick,
    pub lines: Vec<String>,
    pub tokens: Vec<Token>,
    /// Single word: (first token, last token, comp start) of each Source Text key.
    pub keys: Vec<(usize, usize, Tick)>,
    /// Stacking row when another source speaks at the same time.
    pub row: usize,
    /// Quote captions — a quote, shown whole in the quote look, word by word.
    /// Its theme reveals its words one by one (as the quote look does).
    pub quote: bool,
    /// The id of the theme its words have (a key of the track's themes, or the
    /// track's theme id).
    pub theme: String,
    /// Where that theme came from (the most specific level among its words).
    pub theme_from: ThemeFrom,
    /// The transition from the page before (this block comes in with it).
    pub trans_in: Option<Link>,
    /// The transition to the page after (this block goes out with it).
    pub trans_out: Option<Link>,
    /// Bleep: where the swear words masked in this caption start (comp time).
    pub bleeps: Vec<Tick>,
}

/// A page-to-page transition between two blocks of one run: the pages overlap by
/// `overlap` (the earlier one ends that long after the later one starts) and are animated as a pair
/// ([`anim::transition_pair`]); `other` is the block on the other side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub kind: TransitionKind,
    pub ease: Ease,
    pub overlap: Tick,
    pub other: BlockKey,
}

/// The level a word's theme comes from, least to most specific (a more specific
/// one wins): the track's theme, a rule (quoted speech), a caption mark, a word mark.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThemeFrom {
    #[default]
    Track,
    Rule,
    Caption,
    Words,
}

impl ThemeFrom {
    /// Its name in `captions.info` (`themeFrom`).
    pub fn id(self) -> &'static str {
        match self {
            ThemeFrom::Track => "track",
            ThemeFrom::Rule => "rule",
            ThemeFrom::Caption => "caption",
            ThemeFrom::Words => "words",
        }
    }
}

impl Spec {
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// The media times of the first transcript word the caption shows and of the
    /// last one: the marks that decide which words a command touches take every word starting in
    /// `[from, to]`, so a caption ending on a joined item ("five dollars." shown "$5.") needs the
    /// item's last word, not its first.
    pub fn media_span(&self) -> Option<(Tick, Tick)> {
        Some((self.tokens.first()?.media, self.tokens.last()?.media_last))
    }
}

fn hash_of(v: &impl Hash) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// The most runs the page cache holds. A 2-hour Single-word track has thousands of
/// runs, and every style or mode change adds a full set under its new settings hash, so the old
/// cap of 20 000 (which emptied the whole cache) was passed.
/// Measured (`caption_page_cache_cost`, engine): an entry costs about
/// 0.6 KB for a 12-word run paged Single word and 2.4 KB for a 120-word run paged Long, so the
/// A cap of 200 000 could reach ~490 MB; 100 000 stays under 256 MB with every entry a Long
/// one, and still holds five full sets of a 2-hour Single-word track's ~18 000 runs.
pub const PAGE_CACHE_CAP: usize = 100_000;

pub type PageKey = (u64, u64);

/// Segmentation results by (settings, run of words relative to its first word):
/// moving a clip shifts its runs without re-segmenting them. When it passes its cap it drops the
/// oldest half (insertion order) and keeps the newest entries instead of clearing everything.
pub struct PageCache {
    cap: usize,
    map: HashMap<PageKey, Arc<Vec<Page>>>,
    /// Keys in insertion order, oldest first (the same keys as `map`).
    order: VecDeque<PageKey>,
    hits: u64,
    misses: u64,
}

impl PageCache {
    pub fn with_cap(cap: usize) -> PageCache {
        PageCache { cap: cap.max(2), map: HashMap::new(), order: VecDeque::new(), hits: 0, misses: 0 }
    }

    pub fn get(&mut self, key: &PageKey) -> Option<Arc<Vec<Page>>> {
        let found = self.map.get(key).cloned();
        if found.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        found
    }

    pub fn insert(&mut self, key: PageKey, pages: Arc<Vec<Page>>) {
        if self.map.insert(key, pages).is_some() {
            // Another thread segmented the same run meanwhile: the key is already in the order.
            return;
        }
        if self.map.len() > self.cap {
            // Drop the oldest entries down to half the cap, keeping the key just inserted.
            let keep = self.cap / 2;
            while self.map.len() > keep + 1 {
                let Some(old) = self.order.pop_front() else { break };
                self.map.remove(&old);
            }
        }
        self.order.push_back(key);
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Whether `key` is cached (no counters touched).
    pub fn contains(&self, key: &PageKey) -> bool {
        self.map.contains_key(key)
    }

    /// An estimate of the heap the cache holds, in bytes: the keys (map and order), the shared
    /// page lists and their lines.
    /// The tables as allocated (their spare room and the map's control
    /// bytes too), each list's `Arc` counts and `Vec` header; not the allocator's own overhead.
    pub fn bytes(&self) -> usize {
        use std::mem::size_of;
        let slot = size_of::<PageKey>() + size_of::<Arc<Vec<Page>>>() + 1;
        let tables = self.map.capacity() * 8 / 7 * slot + self.order.capacity() * size_of::<PageKey>();
        let list = 2 * size_of::<usize>() + size_of::<Vec<Page>>();
        let lists: usize = self
            .map
            .values()
            .map(|v| list + v.capacity() * size_of::<Page>() + v.iter().map(|p| p.lines.capacity() * size_of::<(usize, usize)>()).sum::<usize>())
            .sum();
        tables + lists
    }
}

/// What the process-wide page cache holds and how it has been used (for the
/// benchmarks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCacheStats {
    pub entries: usize,
    pub bytes: usize,
    pub hits: u64,
    pub misses: u64,
}

pub fn page_cache_stats() -> PageCacheStats {
    let c = lock(page_cache());
    PageCacheStats { entries: c.len(), bytes: c.bytes(), hits: c.hits, misses: c.misses }
}

thread_local! {
    /// Page cache (hits, misses) of the runs paged on this thread (an edit's sync
    /// runs on the thread that made it, so a test counts its own edits only).
    static THREAD_STATS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// (hits, misses) of the page cache on this thread since it started.
pub fn page_cache_thread_stats() -> (u64, u64) {
    THREAD_STATS.with(|c| c.get())
}

fn count(hit: bool) {
    THREAD_STATS.with(|c| {
        let (h, m) = c.get();
        c.set(if hit { (h + 1, m) } else { (h, m + 1) });
    });
}

fn page_cache() -> &'static Mutex<PageCache> {
    static C: OnceLock<Mutex<PageCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(PageCache::with_cap(PAGE_CACHE_CAP)))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

/// Segment a run of words (no hard pause inside), relative times, cached. `fit` says whether a
/// line fits (it is part of `settings`).
/// `overlap`: the seconds a page runs on into the next (a transition; part of
/// `settings` through the theme's layout hash).
fn run_pages(settings: u64, words: &[SegWord], mode: Mode, rules: &Rules, fps: f64, overlap: f64, fit: &mut dyn FnMut(&str) -> bool) -> Arc<Vec<Page>> {
    let t0 = words.first().map(|x| x.start).unwrap_or(0.0);
    let rel: Vec<SegWord> = words.iter().map(|x| SegWord { start: x.start - t0, end: x.end - t0, ..x.clone() }).collect();
    let key = (settings, hash_of(&rel.iter().map(|x| (&x.text, &x.raw, (x.start * 1e6) as i64, (x.end * 1e6) as i64, x.force)).collect::<Vec<_>>()));
    if let Some(p) = lock(page_cache()).get(&key) {
        count(true);
        return p;
    }
    count(false);
    let pages = Arc::new(segment::segment_overlap(&rel, mode, rules, fps, overlap, fit));
    lock(page_cache()).insert(key, pages.clone());
    pages
}

/// How a run of words in `theme` is paged: a theme that reveals its words one by
/// one (the quote look) shows sentence pages on up to its lines, long enough to read and never
/// flagged as fast (the words come as they are spoken); any other the track's mode and rules.
/// Then the theme's layout overrides.
pub fn theme_rules(track: &CaptionTrack, theme: &CaptionTheme) -> (Mode, Rules) {
    let (mode, mut r) = if theme.reveals() {
        let r = Rules {
            lines: 3,
            max_chars: 40,
            words_min: 1,
            words_target: 12,
            words_max: 24,
            page_min: 1.0,
            page_max: 10.0,
            per_char: 0.0,
            break_pause: 0.5,
            hard_pause: 3.0,
            linger: 0.8,
            join_gap: 0.4,
            min_gap_frames: track.rules.min_gap_frames,
            cps_warn: 0.0,
            punctuation: track.rules.punctuation,
            word_floor: 0.0,
            min_frames: 0,
        };
        (Mode::Long, r)
    } else {
        (track.mode, track.rules.clone())
    };
    let lay = &theme.layout;
    if let Some(n) = lay.lines {
        r.lines = n.clamp(1, 6);
    }
    if let Some(n) = lay.words_per_page {
        r.words_max = n.max(1);
        r.words_target = r.words_target.min(r.words_max);
        r.words_min = r.words_min.min(r.words_max);
    }
    if let Some(s) = lay.max_duration.filter(|s| s.is_finite() && *s > 0.0) {
        r.page_max = s.max(r.page_min);
    }
    if let Some(s) = lay.linger.filter(|s| s.is_finite() && *s >= 0.0) {
        r.linger = s;
    }
    (mode, r)
}

/// Whether the speaker changes between item `k - 1` and item `k` (both known and
/// different: words without a speaker never split a run).
fn speaker_changes(words: &[stream::StreamWord], idx: &[usize], idx_last: &[usize], k: usize) -> bool {
    let before = k.checked_sub(1).and_then(|p| idx_last.get(p)).and_then(|&i| words.get(i)).and_then(|w| w.speaker);
    let after = idx.get(k).and_then(|&i| words.get(i)).and_then(|w| w.speaker);
    matches!((before, after), (Some(a), Some(b)) if a != b)
}

/// "Name: " as theme `theme` writes it (its case).
fn speaker_label(track: &CaptionTrack, id: u32, theme: &CaptionTheme) -> String {
    format!("{}: ", place::theme_display_in(&track.speaker_name(id), theme, format::Punct::Full, true))
}

/// The items `seg` (one page's words, `speakers` the speaker of each) hold several
/// speakers' words: one line per speaker with "- " before it, when there are no more speakers than
/// `max_lines`, all of them known, and every line fits. Returns the lines and the item (index into
/// `seg`) each starts at; `None` leaves the page as it is.
fn dash_speakers(seg: &[SegWord], speakers: &[Option<u32>], max_lines: usize, fits: &mut dyn FnMut(&str) -> bool) -> Option<(Vec<String>, Vec<usize>)> {
    if seg.len() != speakers.len() || speakers.iter().any(Option::is_none) {
        return None;
    }
    let mut groups: Vec<(usize, usize)> = vec![];
    for (i, s) in speakers.iter().enumerate() {
        match groups.last_mut() {
            Some(g) if i.checked_sub(1).and_then(|p| speakers.get(p)) == Some(s) => g.1 = i,
            _ => groups.push((i, i)),
        }
    }
    if groups.len() < 2 || groups.len() > max_lines.max(1) {
        return None;
    }
    let dashed: Vec<String> = groups.iter().filter_map(|&(x, y)| Some(format!("- {}", segment::join(seg.get(x..=y)?)))).collect();
    (dashed.len() == groups.len() && dashed.iter().all(|l| fits(l))).then(|| (dashed, groups.iter().map(|g| g.0).collect()))
}

/// The animators number a caption's words by their start times, so two words can't
/// start together. A name or a dash (a token with no `raw`) comes before its word and takes the
/// instants just after the word's start, one tick apiece; the word starts after them. (A tick is
/// 4 picoseconds: no caption moves.)
fn stagger_extras(tokens: &mut [Token]) {
    let mut run = 0i64;
    for i in 0..tokens.len() {
        let extra = tokens.get(i).is_some_and(|t| t.raw.is_empty());
        let Some(next_real) = tokens.get(i..).and_then(|rest| rest.iter().find(|t| !t.raw.is_empty())).map(|t| t.start) else { break };
        if extra {
            if let Some(t) = tokens.get_mut(i) {
                t.start = next_real + Tick(run);
                t.end = t.start + Tick(1);
            }
            run += 1;
        } else {
            if let Some(t) = tokens.get_mut(i) {
                t.start += Tick(run);
            }
            run = 0;
        }
    }
}

/// One theme of a track as `plan` pages it.
struct Look<'a> {
    id: &'a str,
    theme: &'a CaptionTheme,
    mode: Mode,
    rules: Rules,
    placement: Placement,
    /// Everything that changes a run's segmentation (the page cache key's first half).
    /// The theme's layout hash, not the whole theme: a colour or animation edit keeps
    /// every page.
    settings: u64,
}

/// The track's looks: its own theme first (index 0, what every word has unless a rule or mark
/// gives another), then each of its themes.
fn looks<'a>(track: &'a CaptionTrack, w: u32, h: u32, fps: f64) -> Vec<Look<'a>> {
    let ids = std::iter::once(track.theme.as_str()).chain(track.themes.keys().map(String::as_str).filter(|id| *id != track.theme));
    ids.map(|id| {
        let theme = track.theme_of(id);
        let (mode, rules) = theme_rules(track, theme);
        let placement = theme.layout.placement.unwrap_or(track.placement);
        let s = serde_json::to_string(&(&mode, &rules, &placement)).unwrap_or_default();
        Look { id, theme, mode, rules, placement, settings: hash_of(&(s, theme.layout_hash(), w, h, (fps * 1000.0) as i64)) }
    })
    .collect()
}

/// The blocks `track` shows in `comp`.
pub fn plan(p: &Project, comp: &Comp, track: &CaptionTrack) -> Vec<Spec> {
    let (w, h) = (comp.width, comp.height);
    let fr = comp.frame_rate;
    let fps = fr.as_f64().max(1.0);
    let one = fr.frame_duration();
    // The track's themes; each word has one (an index into `looks`).
    let looks = looks(track, w, h, fps);
    let look_of = |id: &str| looks.iter().position(|l| l.id == id).unwrap_or(0);
    let mut specs: Vec<Spec> = vec![];
    for Stream { source, words } in stream::streams(p, comp, track) {
        let first_spec = specs.len();
        // The track's theme, then the rules' (quoted speech found), then the marks.
        // Caption marks, then word marks; `from`: the level each word's came from.
        let raw: Vec<&str> = words.iter().map(|x| x.text.as_str()).collect();
        let mut which: Vec<usize> = vec![0; words.len()];
        let mut from: Vec<ThemeFrom> = vec![ThemeFrom::Track; words.len()];
        let mut quoted: Option<Vec<bool>> = None;
        for r in &track.auto_rules {
            let Some(id) = r.theme.as_deref() else { continue };
            let k = look_of(id);
            let by_speaker: Vec<bool>;
            let found: &[bool] = match r.kind {
                RuleKind::QuotedSpeech => quoted.get_or_insert_with(|| quotes::detect(&raw)),
                // Emphasis finds words, not a look for them (the theme draws them).
                RuleKind::Emphasis => continue,
                // One speaker's words.
                RuleKind::Speaker(id) => {
                    by_speaker = words.iter().map(|x| x.speaker == Some(id)).collect();
                    &by_speaker
                }
            };
            for ((x, l), f) in which.iter_mut().zip(from.iter_mut()).zip(found.iter()) {
                if *f {
                    *x = k;
                    *l = ThemeFrom::Rule;
                }
            }
        }
        if !track.marks.is_empty() {
            let media: Vec<Tick> = words.iter().map(|x| x.media).collect();
            quotes::apply_theme_marks(&mut which, &mut from, &media, source, &track.marks, |r| match r {
                ThemeRef::Track => 0,
                ThemeRef::Id(id) => look_of(id),
            });
        }
        // The words that stand out: the automatic picks when the rule is on, then
        // the track's marks (later ones win).
        let mut emph: Vec<bool> = if track.rule(RuleKind::Emphasis).is_some() {
            let cands: Vec<emphasis::Cand> =
                words.iter().map(|x| emphasis::Cand { text: &x.text, start: x.start.seconds(), end: x.end.seconds(), level: x.level }).collect();
            emphasis::pick(&cands)
        } else {
            vec![false; words.len()]
        };
        for m in track.emphasis.iter().filter(|m| m.source == source) {
            for (e, w) in emph.iter_mut().zip(&words) {
                if w.media >= m.from && w.media <= m.to {
                    *e = m.on;
                }
            }
        }
        let mut q: Vec<usize> = vec![];
        // Display tokens (a token showing nothing, like a dash with punctuation hidden, is skipped).
        // The track's format first (spoken numbers as digits, masked swearing: an
        // item may join several words), then the theme's case and the punctuation shown.
        let mut idx: Vec<usize> = vec![];
        let mut idx_last: Vec<usize> = vec![];
        let mut masked: Vec<bool> = vec![];
        let mut seg: Vec<SegWord> = vec![];
        // The speaker of the last item pushed (a turn starts where it changes), and
        // whether a change of speaker starts a new run.
        let mut prev_speaker: Option<u32> = None;
        let mut labels: Vec<Option<String>> = vec![];
        let breaks_on_speakers = track.speaker_opts.break_on_change;
        let punct = format::punct_of(track);
        let mut sentence_starts = true;
        for it in format::plan(&raw, &which, &track.format) {
            let k = which.get(it.first).copied().unwrap_or(0);
            let Some(look) = looks.get(k) else { continue };
            // A long pause (a new caption) starts a sentence too.
            let after_pause = it
                .first
                .checked_sub(1)
                .and_then(|p| words.get(p))
                .zip(words.get(it.first))
                .is_some_and(|(p, w)| w.start.seconds() - p.end.seconds() >= track.rules.hard_pause);
            let text = place::theme_display_in(&it.text, look.theme, punct, sentence_starts || after_pause);
            if format::ends_sentence(&it.text) {
                sentence_starts = true;
            } else if !text.trim().is_empty() {
                sentence_starts = false;
            }
            if text.trim().is_empty() {
                continue;
            }
            let (Some(x), Some(y)) = (words.get(it.first), words.get(it.last)) else { continue };
            q.push(k);
            idx.push(it.first);
            idx_last.push(it.last);
            masked.push(it.masked);
            let force = track.breaks.iter().find(|b| b.source == source && b.before == x.media).map(|b| b.split);
            // "Name: " before the first word of a turn.
            // (not in Single word mode: a page is one word there). The name is words of its own in the
            // caption's tokens, so the words and the text stay one to one.
            let label = x
                .speaker
                .filter(|s| track.speaker_opts.label == SpeakerLabel::Prefix && look.mode != Mode::SingleWord && prev_speaker != Some(*s))
                .map(|s| speaker_label(track, s, look.theme));
            let text = match &label {
                Some(l) => format!("{l}{text}"),
                None => text,
            };
            labels.push(label);
            prev_speaker = y.speaker;
            seg.push(SegWord { text, raw: it.text.clone(), start: x.start.seconds(), end: y.end.seconds(), force });
        }
        let mut seen: HashMap<Tick, u16> = HashMap::new();
        let mut run0 = 0;
        for k in 0..=seg.len() {
            // A hard pause (the run's theme's) starts a new run unless the user merged across it;
            // a change of theme is a new run.
            let hard = q.get(k).and_then(|&i| looks.get(i)).map_or(track.rules.hard_pause, |l| l.rules.hard_pause);
            // And a change of speaker (a hard rule, whatever was merged by hand).
            let edge = k > run0 && k < seg.len() && (q.get(k) != q.get(k - 1) || (breaks_on_speakers && speaker_changes(&words, &idx, &idx_last, k)));
            let cut = k == seg.len() || edge || (k > run0 && seg[k].force != Some(false) && seg[k].start - seg[k - 1].end >= hard);
            if !cut {
                continue;
            }
            if k > run0
                && let Some(look) = q.get(run0).and_then(|&i| looks.get(i))
            {
                let run = &seg[run0..k];
                let t0 = run[0].start;
                let quote = look.theme.reveals();
                // Pages that follow each other overlap by the theme's transition (a
                // theme that reveals its words has no page animation to pair).
                let tr = look.theme.animation.transition;
                let tr = if tr.is_on() && !quote { Some(tr) } else { None };
                let overlap = tr.map_or(0.0, |t| f64::from(t.frames) / fps);
                let pages =
                    run_pages(look.settings, run, look.mode, &look.rules, fps, overlap, &mut |s| place::theme_fits(look.theme, &look.placement, w, h, s));
                let mut prev: Option<usize> = None;
                for pg in pages.iter() {
                    let (a, b) = (pg.first + run0, pg.last + run0);
                    let (Some(&wa), Some(&wb)) = (idx.get(a), idx_last.get(b)) else { continue };
                    let (Some(first), Some(last)) = (words.get(wa), words.get(wb)) else { continue };
                    let start = fr.snap_nearest(Tick::from_seconds_f64(pg.start + t0)).max(first.start.min(Tick::from_seconds_f64(pg.start + t0)));
                    let start = fr.snap_nearest(start);
                    let end = fr.snap_nearest(Tick::from_seconds_f64(pg.end + t0).min(last.chain_end)).max(start + one);
                    // Where each item's tokens start (a speaker's name before its word is
                    // tokens of its own, with the time and media of the word they come before).
                    let mut tokens: Vec<Token> = vec![];
                    let mut item_at: Vec<usize> = vec![];
                    for i in a..=b {
                        let Some(mut t) = (|| -> Option<Token> {
                            let s = seg.get(i)?;
                            let (w0, w1) = (words.get(*idx.get(i)?)?, words.get(*idx_last.get(i)?)?);
                            // An item of several words: from the first one's start to the last one's end.
                            let joined = idx.get(i) != idx_last.get(i);
                            let raw = if joined {
                                words.get(*idx.get(i)?..=*idx_last.get(i)?)?.iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ")
                            } else {
                                w0.text.clone()
                            };
                            let conf = if joined { words.get(*idx.get(i)?..=*idx_last.get(i)?)?.iter().map(|x| x.conf).fold(1.0, f32::min) } else { w0.conf };
                            let emphasis = emph.get(*idx.get(i)?..=*idx_last.get(i)?).is_some_and(|e| e.contains(&true));
                            Some(Token {
                                text: s.text.clone(),
                                raw,
                                start: w0.start,
                                end: w1.end,
                                media: w0.media,
                                media_last: w1.media,
                                conf,
                                emphasis,
                                speaker: w0.speaker,
                            })
                        })() else {
                            continue;
                        };
                        item_at.push(tokens.len());
                        if let Some(Some(label)) = labels.get(i) {
                            for piece in label.split_whitespace() {
                                tokens.push(Token {
                                    text: piece.to_string(),
                                    raw: String::new(),
                                    start: t.start,
                                    end: t.end,
                                    media: t.media,
                                    media_last: t.media,
                                    conf: 1.0,
                                    emphasis: false,
                                    speaker: t.speaker,
                                });
                            }
                            t.text = t.text.strip_prefix(label.as_str()).unwrap_or(&t.text).to_string();
                        }
                        tokens.push(t);
                    }
                    // Bleep: the start of every masked word (comp time).
                    let bleeps: Vec<Tick> = if track.format.profanity == Profanity::Bleep {
                        (a..=b).filter(|i| masked.get(*i).copied().unwrap_or(false)).filter_map(|i| words.get(*idx.get(i)?).map(|w| w.start)).collect()
                    } else {
                        vec![]
                    };
                    let mut lines: Vec<String> = pg.lines.iter().map(|(la, lb)| segment::join(&seg[la + run0..=lb + run0])).collect();
                    // Two speakers in one caption: a line each, "- " before each.
                    if track.speaker_opts.dashes && look.mode == Mode::Long {
                        let who: Vec<Option<u32>> = (a..=b).map(|i| idx.get(i).and_then(|&wi| words.get(wi)).and_then(|w| w.speaker)).collect();
                        let fits = &mut |s: &str| place::theme_fits(look.theme, &look.placement, w, h, s);
                        if let Some((dashed, firsts)) = dash_speakers(&seg[a..=b], &who, look.rules.lines as usize, fits) {
                            lines = dashed;
                            // A "-" word before each speaker's first word (and their name).
                            for &at in firsts.iter().rev() {
                                let Some(&ti) = item_at.get(at) else { continue };
                                let Some(next) = tokens.get(ti) else { continue };
                                let dash = Token {
                                    text: "-".into(),
                                    raw: String::new(),
                                    start: next.start,
                                    end: next.end,
                                    media: next.media,
                                    media_last: next.media,
                                    conf: 1.0,
                                    emphasis: false,
                                    speaker: next.speaker,
                                };
                                tokens.insert(ti, dash);
                            }
                        }
                    }
                    stagger_extras(&mut tokens);
                    let keys = if look.mode == Mode::SingleWord {
                        let abs = Page { first: a, last: b, lines: vec![], start: pg.start + t0, end: pg.end + t0 };
                        segment::word_keys(&seg, &abs, &look.rules)
                            .into_iter()
                            .map(|(x, y, s)| (x - a, y - a, fr.snap_nearest(Tick::from_seconds_f64(s)).max(start)))
                            .collect()
                    } else {
                        vec![]
                    };
                    let theme_from = (a..=b).filter_map(|i| idx.get(i).and_then(|&wi| from.get(wi))).copied().max().unwrap_or_default();
                    let nth = seen.entry(first.media).or_insert(0);
                    let key = BlockKey { source, first: first.media, nth: *nth };
                    *nth += 1;
                    let mut spec = Spec {
                        track: track.id,
                        source,
                        key,
                        start,
                        end,
                        lines,
                        tokens,
                        keys,
                        row: 0,
                        quote,
                        theme: look.id.to_string(),
                        theme_from,
                        trans_in: None,
                        trans_out: None,
                        bleeps,
                    };
                    // The page before still runs when this one starts: a pair.
                    if let Some(t) = tr
                        && let Some(before) = prev.and_then(|i| specs.get_mut(i))
                        && before.end > start
                    {
                        let overlap = before.end - start;
                        before.trans_out = Some(Link { kind: t.kind, ease: t.ease, overlap, other: key });
                        spec.trans_in = Some(Link { kind: t.kind, ease: t.ease, overlap, other: before.key });
                    }
                    prev = Some(specs.len());
                    specs.push(spec);
                }
            }
            run0 = k;
        }
        // Quote captions — a quote and the caption next to it are paged apart, so one
        // ends where the other starts instead of lingering over it. at every
        // change of theme.
        let gap = Tick(one.0 * track.rules.min_gap_frames as i64);
        for k in first_spec + 1..specs.len() {
            let Some((next_start, next_theme)) = specs.get(k).map(|n| (n.start, n.theme.clone())) else { continue };
            if let Some(prev) = specs.get_mut(k - 1)
                && prev.theme != next_theme
                && prev.end > next_start - gap
            {
                prev.end = (next_start - gap).max(prev.start + one);
            }
        }
    }
    // Stacking: a block over another source's block at the same time goes a row up.
    specs.sort_by_key(|s| (s.start, s.key));
    // Except that a page in a transition keeps the row of the page it takes over
    // from, so the new page appears where the old one was.
    let mut rows: Vec<(Tick, usize)> = vec![];
    let mut row_of: HashMap<BlockKey, usize> = HashMap::new();
    for s in specs.iter_mut() {
        rows.retain(|(end, _)| *end > s.start);
        let used: HashSet<usize> = rows.iter().map(|r| r.1).collect();
        let shared = s.trans_in.and_then(|l| row_of.get(&l.other).copied());
        let row = shared.unwrap_or_else(|| (0..).find(|r| !used.contains(r)).unwrap_or(0));
        s.row = row;
        row_of.insert(s.key, row);
        rows.push((s.end, row));
    }
    specs
}

// ---------------------------------------------------------------- layer contents

// The active-word animators are built in `anim`.
use anim::{ACTIVE, FUTURE};
/// Quote captions — the animator revealing a quote word by word, and its gradient.
/// The reveal is the quote theme's Word In (`anim::word_animator`, Rise).
const QUOTE: &str = "Caption Quote Reveal";
const QUOTE_GRADIENT: &str = "Quote Gradient";

fn source_doc(l: &Layer) -> Option<&TextDoc> {
    match &l.props.prop("text/sourceText")?.value {
        Value::Text(d) => Some(d),
        _ => None,
    }
}

/// Every document of a layer's Source Text (the value and its keys).
fn docs(l: &Layer) -> Vec<&TextDoc> {
    let Some(p) = l.props.prop("text/sourceText") else { return vec![] };
    let mut v: Vec<&TextDoc> = vec![];
    if let Value::Text(d) = &p.value {
        v.push(d);
    }
    for k in &p.keys {
        if let Value::Text(d) = &k.value {
            v.push(d);
        }
    }
    v
}

/// The text a caption layer shows (its keys' words joined, for single-word captions).
pub fn layer_text(l: &Layer) -> String {
    let Some(p) = l.props.prop("text/sourceText") else { return String::new() };
    if p.keys.is_empty() {
        return source_doc(l).map(|d| d.text.clone()).unwrap_or_default();
    }
    p.keys
        .iter()
        .filter_map(|k| match &k.value {
            Value::Text(d) => Some(d.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn vec3(v: &Value) -> [f64; 3] {
    match v {
        Value::Vec3(a) => *a,
        Value::Vec2(a) => [a[0], a[1], 0.0],
        _ => [0.0; 3],
    }
}

fn set_static(l: &mut Layer, path: &str, v: Value) {
    if let Some(p) = l.props.prop_mut(path) {
        p.keys.clear();
        p.value = v;
    }
}

fn set_keys(l: &mut Layer, path: &str, keys: Vec<Keyframe>, rest: Value) {
    if let Some(p) = l.props.prop_mut(path) {
        p.value = rest;
        p.keys = keys;
    }
}

fn hold(t: Tick, v: Value) -> Keyframe {
    let mut k = Keyframe::new(t, v);
    k.in_interp = Interp::Hold;
    k.out_interp = Interp::Hold;
    k
}

/// The style of a caption: its run's theme, with the fields it overrides taken
/// from its own text.
fn caption_doc(theme: &CaptionTheme, h: u32, text: &str, own: Option<&TextDoc>, overrides: &BTreeSet<Field>) -> TextDoc {
    let mut d = place::theme_doc(theme, h, text);
    if let Some(o) = own {
        if overrides.contains(&Field::Font) {
            d.font = o.font.clone();
            d.style = o.style.clone();
            d.variations = o.variations.clone();
        }
        if overrides.contains(&Field::Size) {
            d.size = o.size;
            d.leading = o.leading;
        }
        if overrides.contains(&Field::Fill) {
            d.fill = o.fill;
        }
        if overrides.contains(&Field::Stroke) {
            d.stroke = o.stroke;
            d.stroke_width = o.stroke_width;
            d.apply_stroke = o.apply_stroke;
        }
    }
    d
}

/// The managed animators (active / future words), rebuilt from scratch.
/// From the run's theme (its active word and future words).
/// Built by [`anim::active_animators`] (and the active word's motion, seeded with
/// the caption's key).
fn highlight_animators(
    ids: &mut build::Ids,
    track: &CaptionTrack,
    theme: &CaptionTheme,
    spec: &Spec,
    layer_start: Tick,
    seed: u64,
    comp_h: u32,
) -> Vec<effectcraft_project::PropGroup> {
    // A one-word page highlights its word like any page (Single Word mode doesn't:
    // every page is one word there).
    if track.mode == Mode::SingleWord || spec.quote {
        return vec![];
    }
    let at = |t: Tick| (t - layer_start).max(Tick::ZERO);
    let words: Vec<anim::Word> = spec.tokens.iter().map(|t| anim::Word { start: at(t.start), end: at(t.end), chars: t.text.chars().count() }).collect();
    let font_px = place::theme_size_px(theme, comp_h);
    // A thinner glow round full-width (CJK) words.
    let full = place::full_width(&spec.lines.join(""));
    let mut out = anim::active_animators_in(ids, &theme.active, &theme.future, &words, seed, font_px, full);
    // A supersized word keeps the spaces beside it (its neighbours on
    // its line move aside), measured as the layer sets them (the lines' words in the theme's font).
    if theme.active.look() == ActiveKind::Supersize {
        let (mut widths, mut lines) = (vec![], vec![]);
        for (li, line) in spec.lines.iter().enumerate() {
            for w in line.split_whitespace() {
                widths.push(place::theme_measure(theme, comp_h, w));
                lines.push(li);
            }
        }
        // The order its words are drawn in. word by word
        // (`anim::words_drawn_order`), so each bidi run gets its own room.
        let order: Vec<usize> = spec.lines.iter().flat_map(|l| anim::words_drawn_order(l)).collect();
        out.extend(anim::supersize_room(ids, &words, &widths, &lines, &order, theme.active.scale));
    }
    // And emphasised words drawn larger push their neighbours apart.
    let flags: Vec<bool> = spec.tokens.iter().map(|t| t.emphasis).collect();
    if flags.contains(&true) && (theme.emphasis.scale - 100.0).abs() > 0.01 {
        let (mut widths, mut lines) = (vec![], vec![]);
        for (li, line) in spec.lines.iter().enumerate() {
            for w in line.split_whitespace() {
                widths.push(place::theme_measure(theme, comp_h, w));
                lines.push(li);
            }
        }
        // Each line's base direction as the layout resolves it (each line
        // is its own paragraph). the order its words are drawn in.
        // Word by word, as for the supersize room above.
        let order: Vec<usize> = spec.lines.iter().flat_map(|l| anim::words_drawn_order(l)).collect();
        out.extend(anim::emphasis_room(ids, &flags, &widths, &lines, &order, theme.emphasis.scale));
    }
    out
}

/// A caption's words (layer time) and where their characters are in its text:
/// its tokens in the layer's text or (`single`: Single word mode) one word a Source Text key,
/// each in its own text. Also the character count (the longest key's).
fn word_spans(l: &Layer, spec: &Spec, origin: Tick, single: bool) -> (Vec<anim::Word>, Vec<anim::CharSpan>, usize) {
    let at = |t: Tick| (t - origin).max(Tick::ZERO);
    if single {
        let texts: Vec<&str> = l
            .props
            .prop("text/sourceText")
            .map(|p| {
                p.keys
                    .iter()
                    .filter_map(|k| match &k.value {
                        Value::Text(d) => Some(d.text.as_str()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut words = vec![];
        let mut spans = vec![];
        for (i, &(x, y, t)) in spec.keys.iter().enumerate() {
            let start = at(t);
            let end = spec.tokens.get(y).map_or(start, |k| at(k.end)).max(start);
            let chars = spec.tokens.get(x..=y).map_or(0, |ts| ts.iter().map(|k| k.text.chars().count()).sum());
            words.push(anim::Word { start, end, chars });
            spans.push(anim::text_span(texts.get(i).copied().unwrap_or("")));
        }
        let chars = spans.iter().map(anim::CharSpan::len).max().unwrap_or(0);
        return (words, spans, chars);
    }
    let text = source_doc(l).map(|d| d.text.as_str()).unwrap_or("");
    let words = spec.tokens.iter().map(|t| anim::Word { start: at(t.start), end: at(t.end), chars: t.text.chars().count() }).collect();
    (words, anim::char_spans(text), text.chars().count())
}

/// Quote captions — the quote's gradient (its stops, and its angle) as a
/// layer shows it, when the layer has ours.
fn quote_gradient(l: &Layer) -> Option<(Vec<(f64, [f32; 4])>, f64)> {
    let g = l.layer_styles()?.sub("gradientOverlay").filter(|g| g.name == QUOTE_GRADIENT)?;
    let Value::Gradient(gr) = &g.get("colors")?.value else { return None };
    if gr.colors.is_empty() {
        return None;
    }
    let angle = match g.get("angle").map(|p| &p.value) {
        Some(Value::Scalar(v)) => *v,
        _ => 0.0,
    };
    Some((gr.colors.clone(), angle))
}

/// The name of the Outer Glow layer style the theme's page glow adds (a glow the
/// user added keeps its own).
const GLOW: &str = "Caption Glow";

/// The theme's page glow (`CaptionTheme::glow`) as an Outer Glow layer style round
/// the text, sized from the font size; none (and ours taken off) when the theme has none. Values
/// the user keyed stay.
fn set_glow(ids: &mut build::Ids, l: &mut Layer, theme: &CaptionTheme, font_px: f64) {
    let ours = l.layer_styles().and_then(|g| g.sub("outerGlow")).map(|g| g.name == GLOW);
    let glow = &theme.glow;
    if !glow.on {
        if ours == Some(true)
            && let Some(g) = l.props.sub_mut(styles::GROUP)
        {
            g.children.retain(|c| !(c.match_id() == "outerGlow" && c.name() == GLOW));
        }
        return;
    }
    if ours == Some(false) {
        return;
    }
    if ours.is_none() {
        styles::add_style(l, ids, "outerGlow", &styles::GlobalLight::default(), true);
    }
    let Some(g) = l.props.sub_mut(styles::GROUP).and_then(|g| g.sub_mut("outerGlow")) else { return };
    g.name = GLOW.into();
    let vals = [
        ("color", Value::Color(glow.colour.map(f64::from))),
        ("opacity", Value::Scalar(glow.opacity.clamp(0.0, 100.0))),
        ("size", Value::Scalar((font_px * glow.size).clamp(1.0, 250.0).round())),
    ];
    for (m, v) in vals {
        if let Some(p) = g.get_mut(m)
            && p.keys.is_empty()
            && p.expr.is_none()
        {
            p.value = v;
        }
    }
}

/// Quote captions — one gradient over the whole quote: a Gradient Overlay framed on the
/// quote's whole text box `bounds` (layer space), so it holds still while the words come in.
/// Not "Align with Layer": that frames what is drawn so far. Without it a text layer's styles
/// frame the comp-sized box from its layer-space origin, (0, 0) to (width, height); Offset moves
/// that box's centre onto the text's and Scale fits its extent along the gradient's angle
/// (`tests_quote_captions` checks both ends of the gradient land on the quote's edges). Ours is named [`QUOTE_GRADIENT`] (a gradient the user added
/// stays); `None` takes ours off a caption that is no longer a quote.
/// `fill`: a gradient theme's stops and angle.
fn set_quote_gradient(ids: &mut build::Ids, l: &mut Layer, fill: Option<(&[(f64, [f32; 4])], f64)>, bounds: [f64; 4], comp: (u32, u32)) {
    let current = l.layer_styles().and_then(|g| g.sub("gradientOverlay")).map(|g| g.name == QUOTE_GRADIENT);
    let Some((stops, angle)) = fill else {
        if current == Some(true)
            && let Some(g) = l.props.sub_mut(styles::GROUP)
        {
            g.children.retain(|c| !(c.match_id() == "gradientOverlay" && c.name() == QUOTE_GRADIENT));
        }
        return;
    };
    if current == Some(false) {
        return;
    }
    if current.is_none() {
        styles::add_style(l, ids, "gradientOverlay", &styles::GlobalLight::default(), true);
    }
    let Some(g) = l.props.sub_mut(styles::GROUP).and_then(|g| g.sub_mut("gradientOverlay")) else { return };
    g.name = QUOTE_GRADIENT.into();
    let (ux, uy) = (angle.to_radians().cos().abs(), angle.to_radians().sin().abs());
    let (hw, hh) = (((bounds[2] - bounds[0]) / 2.0).max(1.0), ((bounds[3] - bounds[1]) / 2.0).max(1.0));
    let frame = (comp.0.max(1) as f64 / 2.0 * ux + comp.1.max(1) as f64 / 2.0 * uy).max(1.0);
    let scale = ((hw * ux + hh * uy) / frame * 100.0).clamp(10.0, 150.0);
    let centre = [(bounds[0] + bounds[2] - comp.0 as f64) / 2.0, (bounds[1] + bounds[3] - comp.1 as f64) / 2.0];
    let vals = [
        ("colors", Value::Gradient(Gradient { colors: stops.to_vec(), opacities: vec![(0.0, 1.0), (1.0, 1.0)] })),
        ("angle", Value::Scalar(angle)),
        ("style", Value::Enum(0)),
        ("alignWithLayer", Value::Bool(false)),
        ("opacity", Value::Scalar(100.0)),
        ("scale", Value::Scalar(scale)),
        ("offset", Value::Vec2(centre)),
    ];
    for (m, v) in vals {
        if let Some(p) = g.get_mut(m)
            && p.keys.is_empty()
            && p.expr.is_none()
        {
            p.value = v;
        }
    }
}

/// The spoken word for the caption box: each word in turn (`Words`, layer time),
/// every word at once (`All`: a single-word caption shows only the spoken word), or none (a quote
/// caption has no active word).
#[derive(Clone, Copy)]
enum Spoken<'a> {
    Words(&'a [anim::Word]),
    All,
    Off,
}

/// The layer's caption box (`effectcraft_project::caption_box`) as `theme` wants
/// it: its background box and a Box / Underline active word, with the spoken word's index held at
/// each word's start (the active-word selectors' window: word 0 from the layer's start). A theme
/// with neither takes ours off. Values the user keyed or gave an expression stay.
fn set_caption_box(ids: &mut build::Ids, l: &mut Layer, theme: &CaptionTheme, spoken: Spoken, emphasis_mask: u64) {
    use effectcraft_project::caption_box as cb;
    use effectcraft_project::caption_theme::BoxKind;
    let bg = &theme.background;
    let has_word = !matches!(spoken, Spoken::Off);
    let kind = match bg.kind {
        BoxKind::None => cb::KIND_NONE,
        BoxKind::Lines => cb::KIND_LINES,
        BoxKind::Block => cb::KIND_BLOCK,
        BoxKind::Word if has_word => cb::KIND_WORD,
        BoxKind::Word => cb::KIND_NONE,
    };
    let active = match theme.active.kind {
        ActiveKind::Box if has_word => cb::ACTIVE_BOX,
        ActiveKind::Underline if has_word => cb::ACTIVE_UNDERLINE,
        _ => cb::ACTIVE_NONE,
    };
    // A box behind each emphasised word (`emphasis_mask`: bit `i` is word `i`).
    let emph = theme.emphasis.background.as_ref().filter(|b| emphasis_mask != 0 && b.kind != BoxKind::None);
    if kind == cb::KIND_NONE && active == cb::ACTIVE_NONE && emph.is_none() {
        cb::remove(l);
        return;
    }
    let Some(g) = cb::ensure(l, ids) else { return };
    g.enabled = true;
    let eb = emph.cloned().unwrap_or_default();
    let vals = [
        ("emphasisMask", Value::Scalar(if emph.is_some() { emphasis_mask as f64 } else { 0.0 })),
        ("emphasisColor", Value::Color(eb.colour.map(f64::from))),
        ("emphasisOpacity", Value::Scalar(eb.opacity.clamp(0.0, 100.0))),
        ("emphasisPadding", Value::Scalar(eb.padding.clamp(0.0, 2.0))),
        ("emphasisRadius", Value::Scalar(eb.radius.clamp(0.0, 2.0))),
        ("kind", Value::Enum(kind)),
        ("color", Value::Color(bg.colour.map(f64::from))),
        ("opacity", Value::Scalar(bg.opacity.clamp(0.0, 100.0))),
        ("padding", Value::Scalar(bg.padding.clamp(0.0, 2.0))),
        ("radius", Value::Scalar(bg.radius.clamp(0.0, 2.0))),
        ("offset", Value::Vec2(bg.offset)),
        ("activeKind", Value::Enum(active)),
        ("activeColor", Value::Color(theme.active.colour.map(f64::from))),
    ];
    for (m, v) in vals {
        if let Some(p) = g.get_mut(m)
            && p.keys.is_empty()
            && p.expr.is_none()
        {
            p.value = v;
        }
    }
    let Some(p) = g.get_mut("activeWord") else { return };
    if p.expr.is_some() {
        return;
    }
    match spoken {
        Spoken::Words(words) if !words.is_empty() => {
            let mut keys: Vec<Keyframe> =
                words.iter().enumerate().map(|(i, w)| hold(if i == 0 { Tick::ZERO } else { w.start }, Value::Scalar(i as f64))).collect();
            // Words starting together: the first one holds, as in the active-word selectors.
            keys.dedup_by_key(|k| k.time);
            p.value = Value::Scalar(0.0);
            p.keys = keys;
        }
        Spoken::Words(_) | Spoken::Off => {
            p.value = Value::Scalar(0.0);
            p.keys.clear();
        }
        Spoken::All => {
            p.value = Value::Scalar(cb::ALL_WORDS);
            p.keys.clear();
        }
    }
}

/// Context for rendering one comp's captions.
struct Cx {
    w: u32,
    h: u32,
    one: Tick,
    sequence: bool,
}

/// The comment of the layer markers Bleep adds (ours are found by it; markers of the
/// user's stay).
pub const BLEEP: &str = "bleep";

/// Bleep: one marker named [`BLEEP`] on the layer at each masked word (`times`: comp
/// time; `origin`: the comp time of the layer's time 0 for its words). The layer's other markers
/// stay; nothing is written when the markers are already right.
fn set_bleeps(l: &mut Layer, times: &[Tick], origin: Tick) {
    let want: Vec<Tick> = times.iter().map(|t| (*t - origin).max(Tick::ZERO)).collect();
    let have: Vec<Tick> = l.markers.iter().filter(|m| m.comment == BLEEP).map(|m| m.time).collect();
    if want == have {
        return;
    }
    l.markers.retain(|m| m.comment != BLEEP);
    l.markers.extend(want.into_iter().map(|time| effectcraft_project::Marker { time, comment: BLEEP.into(), ..Default::default() }));
    l.markers.sort_by_key(|m| m.time);
}

/// Write `spec` into `l` (a new caption layer or the block's existing one).
/// How far the rows under `spec` reach: for each row below its own, the
/// tallest caption drawn in it while `spec` shows (`rows`: start, end, row, row height). `None`
/// when a row below has none drawn (a hidden caption): the caption keeps rows of its own height.
fn rows_below(rows: &[(Tick, Tick, usize, f64)], spec: &Spec) -> Option<f64> {
    let mut total = 0.0;
    for r in 0..spec.row {
        let tallest = rows
            .iter()
            .filter(|x| x.2 == r && x.0 < spec.end && spec.start < x.1)
            .map(|x| x.3)
            .fold(None, |m: Option<f64>, h| Some(m.map_or(h, |m| m.max(h))))?;
        total += tallest;
    }
    Some(total)
}

/// A caption layer's measured bounds (layer space; Single word: the widest
/// word) and the height of its row when captions stack (its text, 0.3 em of the track's theme and a
/// box's padding above and below).
fn bounds_and_row_h(cx: &Cx, track: &CaptionTrack, theme: &CaptionTheme, l: &Layer) -> ([f64; 4], f64) {
    let bounds = docs(l)
        .into_iter()
        .map(|d| effectcraft_text::layout_doc(d).bounds)
        .filter(|b| b.iter().all(|v| v.is_finite()))
        .fold(None::<[f64; 4]>, |acc, b| Some(acc.map_or(b, |a| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])))
        .unwrap_or([0.0, 0.0, 0.0, 0.0]);
    // Rows are spaced by the track's own theme; a theme may place its words.
    let row_h = (bounds[3] - bounds[1]) + place::theme_size_px(track.track_theme(), cx.h) * 0.3;
    // A theme with a box (Lines / Block) leaves room for the box's padding
    // above and below, so stacked captions' boxes don't overlap.
    let row_h = row_h + 2.0 * theme.background.line_padding() * place::theme_size_px(theme, cx.h);
    (bounds, row_h)
}

/// `below`: how far the rows under this caption reach (the heights of the
/// captions shown with it in the rows below, measured); `None`: `row` rows of its own height.
fn render(ids: &mut build::Ids, cx: &Cx, track: &CaptionTrack, spec: &Spec, l: &mut Layer, lane: Option<u16>, below: Option<f64>) {
    let mut meta = l.caption.clone().unwrap_or_else(|| CaptionMeta::new(track.id, spec.key));
    meta.track = track.id;
    meta.key = spec.key;
    meta.at = spec.start;
    meta.until = spec.end;
    let timing = meta.overrides.contains(&Field::Timing);
    let (mut a, mut b) = (spec.start, spec.end);
    if timing {
        a += meta.offset;
        b += meta.end_offset;
    }
    if b <= a {
        b = a + cx.one;
    }
    // Word-timed keys (single-word text, word pop, the spoken-word highlight) follow a moved
    // caption but stay on their words when only one end was trimmed.
    let shift = if timing && meta.offset == meta.end_offset { meta.offset } else { Tick::ZERO };
    let origin = a - shift;
    l.start_time = a;
    l.in_point = a;
    l.out_point = b;
    let detached = meta.overrides.contains(&Field::Text);
    let own = source_doc(l).cloned();
    // The look of its words.
    let theme = track.theme_of(&spec.theme);
    // Source Text.
    if !detached {
        if track.mode == Mode::SingleWord && !spec.keys.is_empty() {
            let keys: Vec<Keyframe> = spec
                .keys
                .iter()
                .map(|&(x, y, t)| {
                    let text = spec.tokens.get(x..=y).map(|ts| ts.iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
                    hold((t - origin).max(Tick::ZERO), Value::Text(Box::new(caption_doc(theme, cx.h, &text, own.as_ref(), &meta.overrides))))
                })
                .collect();
            let first = keys.first().map(|k| k.value.clone()).unwrap_or(Value::Text(Box::new(caption_doc(theme, cx.h, "", own.as_ref(), &meta.overrides))));
            set_keys(l, "text/sourceText", keys, first);
        } else {
            set_static(l, "text/sourceText", Value::Text(Box::new(caption_doc(theme, cx.h, &spec.text(), own.as_ref(), &meta.overrides))));
        }
        meta.own_text = None;
    } else {
        // Its own text (an older file's: the text it shows) follows the track too:
        // the theme's case and look, the track's lines, the speaker's name.
        let typed = meta.own_text.clone().unwrap_or_else(|| own_text_of(&layer_text(l), Some(spec)));
        let shown = own_display(cx, track, theme, spec, &typed);
        set_static(l, "text/sourceText", Value::Text(Box::new(caption_doc(theme, cx.h, &shown, own.as_ref(), &meta.overrides))));
        meta.own_text = Some(typed);
    }
    // The block's measured bounds (layer space). Single word: the widest word.
    let (bounds, row_h) = bounds_and_row_h(cx, track, theme, l);
    // Position: the bounds placed by the rule.
    if !meta.overrides.contains(&Field::Position) {
        let placement = theme.layout.placement.as_ref().unwrap_or(&track.placement);
        // Stacked above the rows under it by their own heights.
        let (row, row_h) = match below {
            Some(h) if spec.row > 0 => (1, h),
            _ => (spec.row, row_h),
        };
        let (mut pos, anchor) = place::position(placement, cx.w, cx.h, bounds, row, row_h);
        let anchor = if track.mode == Mode::SingleWord && !spec.quote {
            // A block kept to a side stays there with the anchor at the
            // text's origin (a centred one keeps the position it always had).
            if !placement.h_anchor.is_centre() {
                pos[0] -= anchor[0];
            }
            [0.0, anchor[1]]
        } else {
            anchor
        };
        let keep_z = l.props.prop("transform/position").map(|p| vec3(&p.value)[2]).unwrap_or(0.0);
        set_static(l, "transform/anchor", Value::Vec3([anchor[0], anchor[1], 0.0]));
        set_static(l, "transform/position", Value::Vec3([pos[0], pos[1], keep_z]));
    }
    // Drop shadow: a Layer Style sized to the text (or none).
    // Sized when it is added; the user's own settings stay after that.
    let has_shadow = l.layer_styles().and_then(|g| g.sub("dropShadow")).is_some();
    // The run's theme's shadow (quote captions had one of their own).
    let sh = &theme.shadow;
    let want_shadow = sh.on;
    if want_shadow && !has_shadow {
        styles::add_style(l, ids, "dropShadow", &styles::GlobalLight::default(), true);
        let px = place::theme_size_px(theme, cx.h);
        if let Some(ds) = l.props.sub_mut(styles::GROUP).and_then(|g| g.sub_mut("dropShadow")) {
            let c = sh.colour.map(f64::from);
            let vals = [
                ("color", Value::Color(c)),
                ("opacity", Value::Scalar(sh.opacity)),
                ("useGlobalLight", Value::Bool(false)),
                ("angle", Value::Scalar(sh.angle)),
                ("distance", Value::Scalar((px * sh.distance).max(1.0).round())),
                ("size", Value::Scalar((px * sh.softness).max(1.0).round())),
            ];
            for (m, v) in vals {
                if let Some(p) = ds.get_mut(m)
                    && p.keys.is_empty()
                {
                    p.value = v;
                }
            }
        }
    } else if !want_shadow
        && has_shadow
        && let Some(g) = l.props.sub_mut(styles::GROUP)
    {
        g.children.retain(|c| c.match_id() != "dropShadow");
    }
    // Quote captions — one gradient across the whole quote. a gradient
    // theme's.
    let gradient = match &theme.fill {
        Fill::Gradient { stops, angle, .. } if !stops.is_empty() => Some((stops.as_slice(), *angle)),
        _ => None,
    };
    set_quote_gradient(ids, l, gradient, bounds, (cx.w, cx.h));
    // The theme's page glow.
    set_glow(ids, l, theme, place::theme_size_px(theme, cx.h));
    // Animation: in sequences fades are the clip's (baked by the sequence sync); scale / slide /
    // classic-comp opacity keys are written here.
    // In and Out are the theme's own kinds (`anim::page_animator`).
    let frames = |n: u8| Tick(cx.one.0 * n as i64);
    let dur = b - a;
    let ta = &theme.animation;
    let at = |t: Tick| (t - origin).max(Tick::ZERO);
    let word_starts: Vec<Tick> = spec.tokens.iter().map(|t| at(t.start)).collect();
    let rest_pos = l.props.prop("transform/position").map(|p| vec3(&p.value)).unwrap_or([0.0; 3]);
    let font_px = place::theme_size_px(theme, cx.h);
    let page = anim::Page {
        dur,
        one: cx.one,
        w: cx.w,
        h: cx.h,
        rest: rest_pos,
        font_px,
        chars: spec.text().chars().count(),
        words: &word_starts,
        pop_amount: ta.page.pop_amount,
        single_word: track.mode == Mode::SingleWord,
    };
    // The words and characters as the word animators see them, and the caption's
    // seed (its key: the same on every sync).
    let single_keys = track.mode == Mode::SingleWord && !spec.keys.is_empty() && !spec.quote;
    let (words, spans, n_chars) = word_spans(l, spec, origin, single_keys);
    let word_in = ta.effective_word_in();
    // Which of the caption's words (Single word: its keys) are emphasised.
    let emphasis_flags: Vec<bool> = if spec.quote {
        vec![]
    } else if single_keys {
        spec.keys.iter().map(|&(x, y, _)| spec.tokens.get(x..=y).is_some_and(|ts| ts.iter().any(|t| t.emphasis))).collect()
    } else {
        spec.tokens.iter().map(|t| t.emphasis).collect()
    };
    let seed = anim::seed_of(&serde_json::to_string(&spec.key).unwrap_or_default());
    // Quote captions come in word by word (their reveal), not as a block.
    let in_kind = if spec.quote { PageKind::Cut } else { ta.page_in.kind };
    // An end that is part of a page-to-page transition has the pair's keys instead.
    let p_in = match spec.trans_in {
        Some(l) => anim::transition_pair(ids, l.kind, anim::Dir::In, l.ease, &page, l.overlap),
        None => anim::page_animator(ids, in_kind, anim::Dir::In, ta.page_in.frames, ta.page_in.ease, &page),
    };
    let p_out = match spec.trans_out {
        Some(l) => anim::transition_pair(ids, l.kind, anim::Dir::Out, l.ease, &page, l.overlap),
        None => anim::page_animator(ids, ta.page_out.kind, anim::Dir::Out, ta.page_out.frames, ta.page_out.ease, &page),
    };
    let mut opacity: Vec<Keyframe> = vec![];
    let mut scale: Vec<Keyframe> = vec![];
    let mut slide: Vec<Keyframe> = vec![];
    if !cx.sequence {
        if let Some(d) = p_in.fade {
            opacity.push(Keyframe::new(Tick::ZERO, Value::Scalar(0.0)));
            opacity.push(Keyframe::new(d, Value::Scalar(100.0)));
        }
        if let Some(d) = p_out.fade {
            opacity.push(Keyframe::new(dur - d, Value::Scalar(100.0)));
            opacity.push(Keyframe::new(dur, Value::Scalar(0.0)));
        }
        opacity.dedup_by_key(|k| k.time);
    }
    scale.extend(p_in.scale.iter().cloned());
    scale.extend(p_out.scale.iter().cloned());
    // The theme's Word In Pop, else the old word pop (`ThemeAnimation::word_pop`).
    if let Some((pop_frames, pop_amount)) = ta.word_pop().filter(|_| track.mode == Mode::SingleWord) {
        for (i, &(_, _, t)) in spec.keys.iter().enumerate() {
            let t0 = (t - origin).max(Tick::ZERO);
            let next = spec.keys.get(i + 1).map(|k| (k.2 - origin).max(t0)).unwrap_or(dur);
            let span = frames(pop_frames).min(Tick((next - t0).0 / 3)).max(Tick(1));
            scale.push(Keyframe::new(t0, Value::Vec3([85.0, 85.0, 100.0])));
            let top = 100.0 + f64::from(pop_amount.min(30));
            scale.push(Keyframe::new(t0 + Tick(span.0 * 2 / 3), Value::Vec3([top, top, 100.0])));
            scale.push(Keyframe::new(t0 + span, Value::Vec3([100.0, 100.0, 100.0])));
        }
    }
    scale.sort_by_key(|k| k.time);
    scale.dedup_by_key(|k| k.time);
    // A caption moved by hand keeps its position: no slide keys.
    if !meta.overrides.contains(&Field::Position) {
        slide.extend(p_in.position.iter().cloned());
        slide.extend(p_out.position.iter().cloned());
        slide.sort_by_key(|k| k.time);
        slide.dedup_by_key(|k| k.time);
    }
    if !cx.sequence {
        let rest = Value::Scalar(100.0);
        set_keys(l, "transform/opacity", opacity, rest);
    }
    // A caption whose Scale was edited by hand keeps it.
    if !meta.overrides.contains(&Field::Scale) {
        set_keys(l, "transform/scale", scale, Value::Vec3([100.0, 100.0, 100.0]));
    }
    if !slide.is_empty() {
        let rest = l.props.prop("transform/position").map(|p| p.value.clone()).unwrap_or(Value::Vec3([0.0; 3]));
        set_keys(l, "transform/position", slide, rest);
    } else if let Some(p) = l.props.prop_mut("transform/position")
        && !meta.overrides.contains(&Field::Position)
    {
        p.keys.clear();
    }
    // Active-word animators: ours are rebuilt (keeping their uids when their shape is the
    // same, so an unchanged caption compares equal), the user's stay.
    if let Some(an) = l.props.group_mut("text/animators") {
        // And the page In / Out, past-word and idle animators.
        // The active word's motion, words coming in, characters.
        let managed = |n: &str| {
            n == ACTIVE
                || n == FUTURE
                || n == QUOTE
                || n == anim::PAGE_IN
                || n == anim::PAGE_OUT
                || n == anim::PAST
                || n == anim::IDLE
                || n == anim::ACTIVE_MOTION
                // And their numbered runs ("… Left (2)"). Only those,
                // not every name they start (a duplicated "… Left 2" is the user's).
                || anim::is_room_run(n, anim::ACTIVE_ROOM_LEFT)
                || anim::is_room_run(n, anim::ACTIVE_ROOM_RIGHT)
                || n == anim::WORD_IN
                || n == anim::WORD_POP
                || n == anim::CHARACTERS
                || n == anim::EMPHASIS
        };
        // The emphasis rooms the last sync built (by uid; older files: by the
        // names it builds), not every animator whose name starts like one.
        let room = |n: &str, uid: effectcraft_project::Uid| match &meta.rooms {
            Some(rooms) => rooms.contains(&uid),
            None => anim::is_emphasis_room(n),
        };
        let legacy = meta.rooms.is_none() && an.children.iter().any(|c| anim::is_emphasis_room(c.name()));
        // Every animator the last sync built, by uid (`CaptionMeta::built`): a
        // same-name duplicate of Caption Emphasis, Word In, … (Duplicate keeps the name) is the
        // user's. Older files: by the names, as before.
        // And still under a name the sync builds: one the user renamed
        // (`prop.renameGroup` keeps the uid) is the user's now, as in earlier versions.
        let ours_by = |n: &str, uid: effectcraft_project::Uid| match &meta.built {
            Some(built) => built.contains(&uid) && (managed(n) || anim::is_emphasis_room(n)),
            None => managed(n) || room(n, uid),
        };
        let old: Vec<effectcraft_project::PropGroup> = an.children.iter().filter_map(|c| c.as_group()).filter(|g| ours_by(&g.name, g.uid)).cloned().collect();
        an.children.retain(|c| !ours_by(c.name(), c.uid()));
        let mut ours = highlight_animators(ids, track, theme, spec, origin, seed, cx.h);
        // Words coming in as they are spoken (a quote's reveal is its theme's
        // Rise, built as before under the quote reveal's name), then characters.
        let wx = anim::Words { words: &words, spans: &spans, chars: n_chars, one: cx.one, font_px, single: single_keys };
        ours.extend(anim::word_animator(ids, if spec.quote { QUOTE } else { anim::WORD_IN }, &word_in, &theme.future, &wx));
        ours.extend(anim::char_animator(ids, &ta.character, &wx, seed));
        // The emphasised words.
        let starts: Vec<Tick> = words.iter().map(|w| w.start).collect();
        ours.extend(anim::emphasis_animators(ids, &theme.emphasis, &emphasis_flags, single_keys.then_some(starts.as_slice())));
        if !spec.quote {
            ours.extend(anim::past_animator(ids, &ta.past, &word_starts, cx.one, track.mode == Mode::SingleWord));
        }
        ours.extend(anim::idle_animator(ids, &ta.idle, seed, font_px));
        ours.extend(p_in.animator.clone());
        ours.extend(p_out.animator.clone());
        let mut rooms = vec![];
        let mut built = vec![];
        for mut g in ours {
            if let Some(o) = old.iter().find(|o| o.name == g.name) {
                adopt_uids(&mut g, o);
            }
            if anim::is_emphasis_room(&g.name) {
                rooms.push(g.uid);
            }
            built.push(g.uid);
            an.children.push(g.into());
        }
        // An older file's caption without rooms stays as it was (it renders identically).
        if meta.rooms.is_some() || legacy || !rooms.is_empty() {
            meta.rooms = Some(rooms);
        }
        // likewise: an older caption with none of ours stays as it was.
        if meta.built.is_some() || !old.is_empty() || !built.is_empty() {
            meta.built = Some(built);
        }
    }
    // The box behind the text and the spoken word's pill / underline.
    let spoken = if spec.quote {
        Spoken::Off
    } else if track.mode == Mode::SingleWord {
        Spoken::All
    } else {
        Spoken::Words(&words)
    };
    // Word boxes are for captions that show their words together (not Single word, whose keys come one at a time).
    let emphasis_mask = if single_keys { 0 } else { emphasis_flags.iter().take(52).enumerate().filter(|(_, e)| **e).fold(0u64, |m, (i, _)| m | (1u64 << i)) };
    set_caption_box(ids, l, theme, spoken, emphasis_mask);
    if let Some(m) = l.props.prop_mut("text/moreOptions/anchorGrouping") {
        // Supersize scales each word about its own centre.
        // So do popping words, and the active word's motion turns about it.
        let per_word = theme.active.kind == ActiveKind::Supersize
            || (theme.active.motion().is_some() && track.mode != Mode::SingleWord && !spec.quote)
            || matches!(word_in.kind, WordKind::Pop | WordKind::ScaleBounce)
            || (emphasis_flags.contains(&true) && (theme.emphasis.scale - 100.0).abs() > 0.01);
        m.value = Value::Enum(if per_word { 1 } else { 0 });
    }
    // The clip on the caption lane, with the fades.
    if cx.sequence {
        let mut c = l.clip.clone().unwrap_or_default();
        c.video = lane.or(c.video);
        c.audio = None;
        c.link = None;
        let fade = |len: Tick| Fade { len, curve: FadeCurve::Linear, video: true, audio: false };
        c.fade_in = p_in.fade.filter(|d| *d > Tick::ZERO).map(fade);
        c.fade_out = p_out.fade.filter(|d| *d > Tick::ZERO).map(fade);
        c.transition_in = None;
        l.clip = Some(c);
    } else {
        l.clip = None;
    }
    let first = spec.lines.first().cloned().unwrap_or_default();
    let name: String = first.chars().take(40).collect();
    if !name.is_empty() {
        l.name = name;
    }
    // Bleep markers.
    set_bleeps(l, &spec.bleeps, origin);
    l.caption = Some(meta);
}

// ---------------------------------------------------------------- the user's edits

/// A caption layer's style fields compared with its earlier self: what the user changed.
fn style_changes(old: &TextDoc, new: &TextDoc) -> Vec<Field> {
    let mut v = vec![];
    if old.font != new.font || old.style != new.style || old.variations != new.variations {
        v.push(Field::Font);
    }
    if (old.size - new.size).abs() > 1e-6 {
        v.push(Field::Size);
    }
    if old.fill != new.fill {
        v.push(Field::Fill);
    }
    if old.stroke != new.stroke || (old.stroke_width - new.stroke_width).abs() > 1e-6 || old.apply_stroke != new.apply_stroke {
        v.push(Field::Stroke);
    }
    v
}

/// Copy changed style `fields` of `doc` into the theme the edited caption's words have (scope
/// All). the track's theme or the quote theme as before (a gradient theme has no
/// fill or stroke of its own: the gradient colours it; its font keeps the axes `doc` has).
fn style_to_theme(theme: &mut CaptionTheme, h: u32, doc: &TextDoc, fields: &[Field]) {
    let hh = h.max(1) as f64;
    let before = theme.clone();
    let gradient = matches!(theme.fill, Fill::Gradient { .. });
    for f in fields {
        match f {
            Field::Font => {
                theme.text.font = doc.font.clone();
                theme.text.font_style = doc.style.clone();
                theme.text.variations = doc.variations.clone();
            }
            Field::Size => theme.text.size = (doc.size / hh).clamp(0.002, 1.0),
            Field::Fill if !gradient => theme.fill = Fill::Solid(doc.fill),
            Field::Stroke if !gradient => {
                theme.stroke.colour = doc.stroke;
                theme.stroke.width = if doc.apply_stroke { (doc.stroke_width / 2.0 / hh).clamp(0.0, 0.2) } else { 0.0 };
            }
            _ => {}
        }
    }
    theme.touched(&before);
}

/// The theme `id` of `track` to edit: the track's own when it has no such theme.
fn theme_mut<'a>(track: &'a mut CaptionTrack, id: &str) -> &'a mut CaptionTheme {
    if track.themes.contains_key(id) {
        return track.themes.entry(id.to_string()).or_default();
    }
    track.track_theme_mut()
}

/// Tokens of an edited caption text.
fn tokens_of(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

/// `typed` without the caption's extra words (a speaker's name, a dash: tokens
/// with no transcript word), each taken out where the typed text still has it, in order.
fn strip_extras(mut typed: Vec<String>, spec: &Spec) -> Vec<String> {
    let mut from = 0;
    for x in spec.tokens.iter().filter(|t| t.raw.is_empty()) {
        if let Some(k) = typed.iter().skip(from).position(|w| *w == x.text) {
            typed.remove(from + k);
            from += k;
        }
    }
    typed
}

/// The speaker's name a caption starts with ("Name:" as its theme writes it; the
/// extra tokens before its first word, without a dash), or "".
fn name_of(spec: &Spec) -> String {
    spec.tokens.iter().take_while(|t| t.raw.is_empty()).filter(|t| t.text != "-").map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ")
}

/// A detached caption's own text from what it shows or was typed: one line,
/// without the speaker's name before it.
fn own_text_of(shown: &str, spec: Option<&Spec>) -> String {
    let mut words = tokens_of(shown);
    if let Some(spec) = spec {
        let name = tokens_of(&name_of(spec));
        if words.first().is_some_and(|w| w == "-") && !name.is_empty() {
            words.remove(0);
        }
        if !name.is_empty() && words.starts_with(&name) {
            words.drain(..name.len());
        }
    }
    words.join(" ")
}

/// What a detached caption shows: its own text in the theme's case, after the
/// speaker's name, broken into lines as the track breaks its pages.
fn own_display(cx: &Cx, track: &CaptionTrack, theme: &CaptionTheme, spec: &Spec, own: &str) -> String {
    let mut words: Vec<String> = vec![];
    let mut starts = true;
    for w in own.split_whitespace() {
        words.push(place::theme_display_in(w, theme, format::Punct::Full, starts));
        starts = segment::sentence_end(w);
    }
    let name = name_of(spec);
    if !name.is_empty()
        && let Some(first) = words.first_mut()
    {
        *first = format!("{name} {first}");
    }
    let (mode, rules) = theme_rules(track, theme);
    let placement = theme.layout.placement.unwrap_or(track.placement);
    segment::wrap(&words, &rules, mode, &mut |s| place::theme_fits(theme, &placement, cx.w, cx.h, s)).join("\n")
}

/// `new` in the case of `raw` (a word corrected in an UPPERCASE style keeps its own case).
fn match_case(new: &str, raw: &str) -> String {
    let lower = new.to_lowercase();
    let letters: Vec<char> = raw.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.len() > 1 && letters.iter().all(|c| c.is_uppercase()) {
        return new.to_uppercase();
    }
    if letters.first().is_some_and(|c| c.is_uppercase()) {
        let mut c = lower.chars();
        return c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default();
    }
    lower
}

/// Trailing punctuation of `raw`, for tokens edited where punctuation is hidden.
fn trailing_punct(raw: &str) -> &str {
    let n = raw.trim_end_matches(|c: char| !c.is_alphanumeric()).len();
    raw.get(n..).unwrap_or("")
}

/// Quote captions — `s` (a quote word as edited: a quote shows no quotation marks) with
/// the quotation marks the word `lead` has before its letters and the word `trail` has after
/// them, so the quote is still found. A side where `s` has marks of its own stays as typed.
fn keep_marks(s: &str, lead: Option<&str>, trail: Option<&str>) -> String {
    let is_mark = |c: &char| quotes::MARKS.contains(c);
    let mut out = s.to_string();
    if let Some(raw) = lead {
        let s_lead: String = out.chars().take_while(|c| !c.is_alphanumeric()).collect();
        if !s_lead.chars().any(|c| is_mark(&c)) {
            let raw_lead: String = raw.chars().take_while(|c| !c.is_alphanumeric()).collect();
            let rest: String = out.chars().skip(s_lead.chars().count()).collect();
            // Where the edit kept the word's other leading punctuation, the marks go back among it.
            out = if raw_lead.chars().filter(|c| !is_mark(c)).eq(s_lead.chars()) {
                raw_lead + &rest
            } else {
                raw_lead.chars().filter(is_mark).collect::<String>() + &out
            };
        }
    }
    if let Some(raw) = trail {
        let n = out.trim_end_matches(|c: char| !c.is_alphanumeric()).len();
        let end = out.get(n..).unwrap_or("").to_string();
        if !end.chars().any(|c| is_mark(&c)) {
            let raw_end = trailing_punct(raw);
            if raw_end.chars().filter(|c| !is_mark(c)).eq(end.chars()) {
                out.truncate(n);
                out.push_str(raw_end);
            } else {
                out.extend(raw_end.chars().filter(is_mark));
            }
        }
    }
    out
}

/// Write a caption's edited text back into its transcript: same word count → the words' texts;
/// more or fewer → the block's words replaced, times spread by length (any number:
/// it no longer detaches past half its words). Returns `None` when the caption has no words of a
/// clip's transcript (the mix, a translation: the caption detaches instead) or the words aren't one
/// stretch of one transcript. else, when the edit changed how many words the
/// caption shows, how many transcript words the block has now (for [`keep_edited_together`]),
/// or 0 (an edited joined token becomes the words typed for it).
fn write_back(p: &mut Project, spec: &Spec, text: &str, track: &CaptionTrack) -> Option<usize> {
    // A speaker's name and a dash are words of the caption, not of the transcript:
    // left out on both sides (the typed text loses them where it kept them).
    let new = strip_extras(tokens_of(text), spec);
    let old: Vec<&Token> = spec.tokens.iter().filter(|t| !t.raw.is_empty()).collect();
    if new.is_empty() || old.is_empty() {
        return None;
    }
    // A translation's words aren't the footage's: an edited translated caption
    // keeps its own text (it detaches) instead of rewriting what was said.
    if track.task == effectcraft_project::captions::Task::Translate {
        return None;
    }
    // Nor do words the track keeps for itself (another track reads the footage's).
    if track.own_words(spec.source).is_some() {
        return None;
    }
    let SourceKey::Footage { item, track: audio } = spec.source else { return None };
    let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) else { return None };
    let tr = f.transcripts.get_mut(&audio)?;
    // The block's words must be consecutive in the transcript. each token's words:
    // one, or the several a joined token shows.
    let spans = transcript_spans(tr, &old)?;
    let (&(i0, _), &(_, i1)) = (spans.first()?, spans.last()?);
    let t = Arc::make_mut(tr);
    // Quote captions — a quote is shown in its own case, without its quotation marks.
    // The case and marks of the theme its words have.
    let theme = track.theme_of(&spec.theme);
    let upper = theme.text.case != Case::AsSpoken;
    let marks = theme.text.hide_quote_marks;
    // The case of `case_raw`, the trailing punctuation of `punct_raw`.
    let fix = |n: &str, case_raw: &str, punct_raw: &str| -> String {
        let mut s = if upper { match_case(n, case_raw) } else { n.to_string() };
        if format::punct_of(track) != format::Punct::Full && trailing_punct(&s).is_empty() {
            s.push_str(trailing_punct(punct_raw));
        }
        s
    };
    // The words each token shows (a joined token's can hold a space: "3:30 PM").
    let shown: Vec<Vec<&str>> = old.iter().map(|w| w.text.split_whitespace().collect()).collect();
    let n_shown: usize = shown.iter().map(Vec::len).sum();
    if new.len() == n_shown {
        // Back to front, so a joined token's words replaced keep the earlier tokens' indices.
        let mut at = new.len();
        for (k, pieces) in shown.iter().enumerate().rev() {
            at -= pieces.len();
            let (Some(&(s, e)), Some(typed)) = (spans.get(k), new.get(at..at + pieces.len())) else { continue };
            if typed.iter().map(String::as_str).eq(pieces.iter().copied()) {
                continue;
            }
            if s == e
                && let [n] = typed
            {
                if let Some(w) = t.words.get_mut(s) {
                    let raw = w.text.clone();
                    w.text = fix(n, &raw, &raw);
                    if marks {
                        w.text = keep_marks(&w.text, Some(&raw), Some(&raw));
                    }
                    w.conf = 1.0;
                }
                continue;
            }
            // An edited joined token ("25%" → "30%"): its words become the typed
            // ones, over their time (the first keeps the first word's start and speaker).
            let (Some(w0), Some(w1)) = (t.words.get(s), t.words.get(e)) else { continue };
            let raw: Vec<&str> = t.words.get(s..=e).unwrap_or_default().iter().map(|w| w.text.as_str()).collect();
            let mut repl = spread(typed, w0.start, w1.end, &raw.join(" "), &w0.text, &w1.text, marks, &fix);
            for w in repl.iter_mut() {
                w.speaker = w0.speaker;
            }
            if let [one] = repl.as_mut_slice() {
                one.conf = 1.0;
            }
            t.words.splice(s..=e, repl);
        }
        return Some(0);
    }
    // However many words were typed: they replace the caption's words over its
    // time, so the caption keeps following the track (it used to detach past half its words).
    let a = old[0].media;
    let b = t.words.get(i1).map(|w| w.end).unwrap_or(a);
    let raw0 = t.words.get(i0).map(|w| w.text.clone()).unwrap_or_default();
    let raw_last = t.words.get(i1).map(|w| w.text.clone()).unwrap_or_default();
    let repl = spread(&new, a, b, &raw0, &raw0, &raw_last, marks, &fix);
    let has = repl.len();
    t.words.splice(i0..=i1, repl);
    Some(has)
}

/// Typed words over `[a, b]`, times spread by length (interpolated: Retime makes them exact), in
/// the case of `raw` (`fix`; the first word; the others in their own) with the
/// trailing punctuation of `trail` on the last; with `marks`, the quotation marks of `lead`
/// stay on the first word and those of `trail` on the last.
#[allow(clippy::too_many_arguments)]
fn spread(
    new: &[String],
    a: Tick,
    b: Tick,
    raw: &str,
    lead: &str,
    trail: &str,
    marks: bool,
    fix: &dyn Fn(&str, &str, &str) -> String,
) -> Vec<effectcraft_project::captions::Word> {
    let total: usize = new.iter().map(|w| w.chars().count().max(1)).sum::<usize>().max(1);
    let span = (b - a).0.max(1);
    let mut acc = 0usize;
    let mut repl = vec![];
    for (k, n) in new.iter().enumerate() {
        let s = a + Tick(span * acc as i64 / total as i64);
        acc += n.chars().count().max(1);
        let e = a + Tick(span * acc as i64 / total as i64);
        // The first word in the case of `raw`, the others in their own (a capital
        // after a sentence end), not the first word's; the trailing punctuation of `trail` on the last.
        let case_raw = match k.checked_sub(1).and_then(|p| new.get(p)) {
            None => raw,
            Some(prev) if segment::sentence_end(prev) => "A",
            Some(_) => "a",
        };
        let mut text = fix(n, case_raw, if k + 1 == new.len() { trail } else { "" });
        // Quote captions — the quote's marks stay on its first and last words.
        if marks {
            text = keep_marks(&text, (k == 0).then_some(lead), (k + 1 == new.len()).then_some(trail));
        }
        let mut w = effectcraft_project::captions::Word::new(&text, s, e.max(s + Tick(1)));
        // Interpolated: Retime makes them exact.
        w.conf = 0.5;
        repl.push(w);
    }
    repl
}

/// The transcript words (`first..=last`) each display token shows: one word, or
/// the several a joined token spans (Numbers ▸ Digits: "twenty five percent" → "25%"). `None`
/// unless the tokens show one stretch of consecutive words, each once.
fn transcript_spans(t: &effectcraft_project::captions::Transcript, tokens: &[&Token]) -> Option<Vec<(usize, usize)>> {
    let mut next = t.find(tokens.first()?.media)?;
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if t.words.get(next)?.start != tok.media {
            return None;
        }
        let last = t.find(tok.media_last).filter(|&l| l >= next)?;
        out.push((next, last));
        next = last + 1;
    }
    Some(out)
}

// ---------------------------------------------------------------- the sync

/// Footage items whose transcripts differ between `before` and `p`.
fn changed_transcripts(before: &Project, p: &Project) -> HashSet<ItemId> {
    p.items
        .iter()
        .filter_map(|(id, it)| {
            let ItemKind::Footage(f) = &it.kind else { return None };
            let old = match before.items.get(id).map(|i| &i.kind) {
                Some(ItemKind::Footage(o)) => &o.transcripts,
                _ => return (!f.transcripts.is_empty()).then_some(*id),
            };
            let same = old.len() == f.transcripts.len() && old.iter().zip(&f.transcripts).all(|((ka, a), (kb, b))| ka == kb && Arc::ptr_eq(a, b));
            (!same).then_some(*id)
        })
        .collect()
}

/// Whether everything a comp's caption sync reads is unchanged: its caption tracks, size,
/// rate and length, the sequence layout, its caption layers and what the word streams read from
/// the clips with footage (an edit elsewhere in a comp with many captions, or a clip's opacity
/// or effect, then costs nothing).
fn same_inputs(a: &Comp, b: &Comp) -> bool {
    a.captions == b.captions
        && (a.width, a.height, a.frame_rate, a.duration) == (b.width, b.height, b.frame_rate, b.duration)
        && a.edit == b.edit
        && a.layers.iter().filter(|l| l.caption.is_some()).eq(b.layers.iter().filter(|l| l.caption.is_some()))
        && clip_feeds(a).eq(clip_feeds(b))
}

/// What [`stream::streams`] reads from each clip with footage (not a caption).
fn clip_feeds(c: &Comp) -> impl Iterator<Item = (LayerId, &LayerSource, Tick, Tick, Tick, u64, bool, u32)> + '_ {
    // And the precomp layers whose clips feed the captions (`Captions::nested`).
    let nested = |l: &Layer| c.captions.as_ref().is_some_and(|x| x.nested.contains(&l.id));
    c.layers.iter().filter(move |l| l.caption.is_none() && (matches!(l.source, LayerSource::Footage { .. }) || nested(l))).map(|l| {
        // The sound switch as the sequence sync sets it (a clip moved onto a muted track).
        let on = effectcraft_project::edit_sequence::audio_on(c, l);
        (l.id, &l.source, l.start_time, l.in_point, l.out_point, l.stretch.to_bits(), on, effectcraft_project::audio_tracks::layer_track(l))
    })
}

fn uses(comp: &Comp, items: &HashSet<ItemId>) -> bool {
    !items.is_empty() && comp.layers.iter().any(|l| matches!(&l.source, LayerSource::Footage { item } if items.contains(item)))
}

/// Whether what a comp's captions read through its nested precomp layers
/// (`Captions::nested`) changed: the precomp's own comp, or a transcript of its footage.
fn nested_changed(before: &Project, p: &Project, comp: &Comp, items: &HashSet<ItemId>) -> bool {
    let Some(ids) = comp.captions.as_ref().map(|c| &c.nested).filter(|n| !n.is_empty()) else { return false };
    comp.layers.iter().filter(|l| ids.contains(&l.id)).any(|l| {
        let LayerSource::Comp { item } = &l.source else { return false };
        let Some(ItemKind::Comp(inner)) = p.items.get(item).map(|i| &i.kind) else { return false };
        let same = matches!(before.items.get(item).map(|b| &b.kind), Some(ItemKind::Comp(o)) if Arc::ptr_eq(o, inner));
        !same || uses(inner, items)
    })
}

/// Keep every changed comp's captions consistent (see the module docs). Returns whether it
/// changed anything.
pub fn sync(before: &Project, p: &mut Project, o: SyncOpts) -> bool {
    // A translation of footage replaced by other content goes with the
    // footage's own transcripts (its translating track then shows nothing until it's run again).
    let stale = effectcraft_project::captions::stale_translations(before, p);
    let dropped = effectcraft_project::captions::drop_translations(p, &stale);
    let transcripts = changed_transcripts(before, p);
    let comps: Vec<ItemId> = p
        .items
        .iter()
        .filter_map(|(id, it)| {
            let ItemKind::Comp(c) = &it.kind else { return None };
            let has = c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty()) || c.layers.iter().any(|l| l.caption.is_some());
            if !has {
                return None;
            }
            let same = matches!(before.items.get(id).map(|b| &b.kind), Some(ItemKind::Comp(old)) if Arc::ptr_eq(old, c) || same_inputs(old, c));
            // Or what it reads through a nested precomp layer.
            (!same || uses(c, &transcripts) || nested_changed(before, p, c, &transcripts)).then_some(*id)
        })
        .collect();
    let mut changed = false;
    let mut done: HashSet<ItemId> = HashSet::new();
    for cid in comps {
        changed |= sync_comp(before, p, cid, o);
        done.insert(cid);
    }
    // A caption edit wrote back into a transcript: other comps showing that footage follow.
    loop {
        let transcripts = changed_transcripts(before, p);
        let more: Vec<ItemId> = p
            .items
            .iter()
            .filter(|(id, _)| !done.contains(id))
            .filter_map(|(id, it)| match &it.kind {
                ItemKind::Comp(c) if c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty()) && uses(c, &transcripts) => Some(*id),
                _ => None,
            })
            .collect();
        if more.is_empty() {
            break;
        }
        for cid in more {
            changed |= sync_comp(before, p, cid, o);
            done.insert(cid);
        }
    }
    changed || dropped
}

/// Sync one comp; true when it changed.
pub fn sync_comp(before: &Project, p: &mut Project, cid: ItemId, o: SyncOpts) -> bool {
    // The comp is taken out of `p` while it syncs (nothing below reads it from
    // `p`): an edited comp is the edit's own copy, so a sync that writes nothing clones nothing.
    let Some(ItemKind::Comp(slot)) = p.items.get_mut(&cid).map(|i| &mut i.kind) else { return false };
    let taken = std::mem::replace(slot, Arc::new(Comp::new(1, 1, effectcraft_time::FrameRate::FPS_30, Tick::ZERO)));
    let (mut comp, shared): (Comp, Option<Arc<Comp>>) = match Arc::try_unwrap(taken) {
        Ok(c) => (c, None),
        Err(a) => ((*a).clone(), Some(a)),
    };
    let old: Option<&Comp> = before.comp(cid);
    let mut dirty = false;
    let mut caps = comp.captions.clone().unwrap_or_default();
    let tracks: HashSet<u64> = caps.tracks.iter().map(|t| t.id).collect();
    // Captions of tracks this comp doesn't have (pasted from elsewhere) become plain text.
    for l in comp.layers.iter_mut() {
        if l.caption.as_ref().is_some_and(|m| !tracks.contains(&m.track)) {
            l.caption = None;
            dirty = true;
        }
    }
    // Two layers claiming one block: the oldest keeps it.
    let mut owner: BTreeMap<(u64, BlockKey), LayerId> = BTreeMap::new();
    for l in &comp.layers {
        if let Some(m) = &l.caption {
            let e = owner.entry((m.track, m.key)).or_insert(l.id);
            if l.id < *e {
                *e = l.id;
            }
        }
    }
    for l in comp.layers.iter_mut() {
        if let Some(m) = &l.caption
            && owner.get(&(m.track, m.key)) != Some(&l.id)
        {
            l.caption = None;
            dirty = true;
        }
    }
    let mut plans: BTreeMap<u64, Vec<Spec>> = caps.tracks.iter().map(|t| (t.id, plan(p, &comp, t))).collect();
    // ---- 1. the user's edits
    let mut replan = false;
    if !o.quiet
        && let Some(old) = &old
    {
        let now: HashMap<LayerId, usize> = comp.layers.iter().enumerate().map(|(i, l)| (l.id, i)).collect();
        // A caption pasted back (cut, then paste) claims its own tombstone: it comes back.
        let was: HashSet<LayerId> = old.layers.iter().map(|l| l.id).collect();
        for l in comp.layers.iter().filter(|l| !was.contains(&l.id)) {
            if let Some(m) = &l.caption
                && let Some(t) = caps.track_mut(m.track)
                && t.hidden.remove(&m.key)
            {
                dirty = true;
            }
        }
        for ol in &old.layers {
            let Some(om) = &ol.caption else { continue };
            let Some(&i) = now.get(&ol.id) else {
                // Deleted by the user: a tombstone (unless a new layer took the caption over).
                let taken = comp.layers.iter().any(|l| !was.contains(&l.id) && l.caption.as_ref().is_some_and(|m| m.key == om.key && m.track == om.track));
                if !taken && let Some(t) = caps.track_mut(om.track) {
                    t.hidden.insert(om.key);
                    dirty = true;
                }
                continue;
            };
            let Some(nl) = comp.layers.get(i) else { continue };
            let Some(nm) = nl.caption.clone() else { continue };
            if nm.key != om.key || nm.track != om.track || nl == ol {
                continue;
            }
            let Some(track) = caps.track(nm.track).cloned() else { continue };
            let spec = plans.get(&track.id).and_then(|v| v.iter().find(|s| s.key == nm.key)).cloned();
            let mut meta = nm.clone();
            // Timing: moved while its words stayed put.
            if let Some(spec) = &spec {
                let (din, dout) = (nl.in_point - ol.in_point, nl.out_point - ol.out_point);
                let words_moved = spec.start != om.at || spec.end != om.until;
                if (din != Tick::ZERO || dout != Tick::ZERO) && !words_moved {
                    meta.overrides.insert(Field::Timing);
                    meta.offset += din;
                    meta.end_offset += dout;
                }
            }
            // Text.
            let (ot, nt) = (layer_text(ol), layer_text(nl));
            if ot != nt && !meta.overrides.contains(&Field::Text) {
                let ok = spec.as_ref().and_then(|s| write_back(p, s, &nt, &track));
                if let Some(n) = ok {
                    // Words added or removed on the layer itself stay its caption's.
                    if let (Some(s), Some(t)) = (&spec, caps.track_mut(track.id)) {
                        keep_edited_together(p, t, s, n);
                        keep_speakers(p, t, s, n);
                    }
                    replan = true;
                } else {
                    meta.overrides.insert(Field::Text);
                    meta.own_text = Some(own_text_of(&nt, spec.as_ref()));
                }
            } else if ot != nt {
                // A detached caption's text edited on the layer: its own text now.
                meta.own_text = Some(own_text_of(&nt, spec.as_ref()));
            }
            // Style.
            let changed_doc = docs(ol).into_iter().zip(docs(nl)).find(|(a, b)| !style_changes(a, b).is_empty()).map(|(a, b)| (a.clone(), b.clone()));
            if let Some((od, nd)) = changed_doc {
                let fields = style_changes(&od, &nd);
                if o.this_scope {
                    meta.overrides.extend(fields.iter().copied());
                } else if let Some(t) = caps.track_mut(track.id) {
                    // Quote captions — a quote's look is the track's quote style.
                    // The theme its words have.
                    let id = spec.as_ref().map_or_else(|| t.theme.clone(), |s| s.theme.clone());
                    style_to_theme(theme_mut(t, &id), comp.height, &nd, &fields);
                    replan = true;
                }
            }
            // Quote captions — the quote gradient edited on one quote: every quote follows.
            // Into the gradient of the theme its words have.
            if let (Some(a), Some((stops, angle))) = (quote_gradient(ol), quote_gradient(nl))
                && a != (stops.clone(), angle)
                && let Some(t) = caps.track_mut(track.id)
            {
                let id = spec.as_ref().map_or_else(|| t.quote_theme_id(), |s| s.theme.clone());
                let th = theme_mut(t, &id);
                let before = th.clone();
                let span = match &th.fill {
                    Fill::Gradient { span, .. } => *span,
                    Fill::Solid(_) => Default::default(),
                };
                th.fill = Fill::Gradient { stops, angle, span };
                th.touched(&before);
                replan = true;
            }
            // Position.
            // Where it rests: the last key of a slide-in, else the static value.
            // With a slide out the last key is where it leaves to: the value
            // half-way through the layer (after the slide in, before the slide out).
            let rest = |l: &Layer| {
                l.props.prop("transform/position").map(|p| {
                    if p.keys.is_empty() {
                        return vec3(&p.value);
                    }
                    let mid = Tick((l.out_point - l.in_point).0 / 2) + (l.in_point - l.start_time);
                    vec3(&p.value_at(mid))
                })
            };
            if let (Some(op), Some(np)) = (rest(ol), rest(nl))
                && (op[0] - np[0]).abs() + (op[1] - np[1]).abs() > 0.01
            {
                if o.this_scope {
                    meta.overrides.insert(Field::Position);
                } else if let Some(t) = caps.track_mut(track.id) {
                    // The block's centre is the anchor point: it lands where it was dropped.
                    t.placement.anchor = effectcraft_project::captions::Anchor::Custom((np[1] / comp.height.max(1) as f64).clamp(0.0, 1.0));
                    replan = true;
                }
            }
            // "This caption": any hand edit of its Position is its own, also a key
            // set in a Push Up's leaving part, which leaves the rest (mid-layer) where it was (an Alt-drag
            // there was lost).
            let position = |l: &Layer| l.props.prop("transform/position").map(|p| (p.value.clone(), p.keys.clone()));
            if o.this_scope && position(ol) != position(nl) {
                meta.overrides.insert(Field::Position);
            }
            // Scale (its pop keys) edited by hand: the caption keeps its own.
            let scale = |l: &Layer| l.props.prop("transform/scale").map(|p| (p.value.clone(), p.keys.clone()));
            if scale(ol) != scale(nl) {
                meta.overrides.insert(Field::Scale);
            }
            if meta != nm
                && let Some(l) = comp.layers.get_mut(i)
            {
                l.caption = Some(meta);
                dirty = true;
            }
        }
    }
    if replan || dirty {
        comp.captions = Some(caps.clone());
        plans = caps.tracks.iter().map(|t| (t.id, plan(p, &comp, t))).collect();
    }
    // ---- 2. the layers follow the plan
    let cx = Cx { w: comp.width, h: comp.height, one: comp.frame_rate.frame_duration(), sequence: comp.edit.is_some() };
    let mut next = p.next_id;
    let mut keep: HashSet<LayerId> = HashSet::new();
    let mut created: Vec<Layer> = vec![];
    // A caption whose layer, block and track look are what they were before the
    // edit was rendered then; rendering it again (text layout per caption) would write nothing.
    let old = old.filter(|oc| (oc.width, oc.height, oc.frame_rate) == (comp.width, comp.height, comp.frame_rate));
    let old_layers: HashMap<LayerId, &Layer> = old.iter().flat_map(|oc| oc.layers.iter().filter(|l| l.caption.is_some()).map(|l| (l.id, l))).collect();
    for track in &caps.tracks {
        let lane = if cx.sequence { Some(caption_lane(&mut comp, track, &mut dirty)) } else { None };
        let mut specs = plans.get(&track.id).cloned().unwrap_or_default();
        // New caption rules (Linger...) leave an end set by hand where it is.
        if old.and_then(|oc| oc.captions.as_ref()).and_then(|c| c.track(track.id)).is_some_and(|t| t.rules != track.rules) {
            hold_ends(&specs, &mut comp, track.id);
        }
        // Page transitions from the layers' real times.
        retime_links(&mut specs, &comp, track.id, cx.one);
        let by_key: HashMap<BlockKey, usize> =
            comp.layers.iter().enumerate().filter_map(|(i, l)| l.caption.as_ref().filter(|m| m.track == track.id).map(|m| (m.key, i))).collect();
        let old_specs: HashMap<BlockKey, Spec> = match &old {
            Some(oc) if old_lane(oc, track.id) == lane && oc.captions.as_ref().and_then(|c| c.track(track.id)).is_some_and(|t| same_look(t, track)) => {
                // Retimed as they were rendered then (`retime_links`).
                let mut v = oc.captions.as_ref().and_then(|c| c.track(track.id)).map(|t| plan(before, oc, t)).unwrap_or_default();
                retime_links(&mut v, oc, track.id, cx.one);
                v.into_iter().map(|s| (s.key, s)).collect()
            }
            _ => HashMap::new(),
        };
        // Captions stacked over others (another speaker at the same
        // time) are placed by the heights of the rows under them, as drawn.
        let stacked: Vec<(Tick, Tick, usize)> = specs.iter().filter(|s| s.row > 0).map(|s| (s.start, s.end, s.row)).collect();
        let in_stack = |s: &Spec| s.row > 0 || stacked.iter().any(|&(a, b, row)| s.row < row && s.start < b && a < s.end);
        let mut rows_drawn: Vec<(Tick, Tick, usize, f64)> = vec![];
        // Lower rows first, so a caption knows every caption under it,
        // also one that starts after it (a stable sort: same order within a row; single-row
        // tracks keep theirs).
        let mut order: Vec<&Spec> = specs.iter().filter(|s| !track.hidden.contains(&s.key)).collect();
        if !stacked.is_empty() {
            order.sort_by_key(|s| s.row);
        }
        for spec in order {
            let stack = !stacked.is_empty() && in_stack(spec);
            let below = if spec.row > 0 { rows_below(&rows_drawn, spec) } else { None };
            let row_h = |l: &Layer| bounds_and_row_h(&cx, track, track.theme_of(&spec.theme), l).1;
            let drawn = match by_key.get(&spec.key) {
                Some(&i) => {
                    let Some(l) = comp.layers.get(i) else { continue };
                    keep.insert(l.id);
                    // (a stacked caption is placed by the others: it is drawn again)
                    if spec.row == 0 && old_specs.get(&spec.key) == Some(spec) && old_layers.get(&l.id).is_some_and(|o| *o == l) {
                        if stack {
                            rows_drawn.push((spec.start, spec.end, spec.row, row_h(l)));
                        }
                        continue;
                    }
                    let mut nl = l.clone();
                    let mut ids = build::Ids(&mut next);
                    render(&mut ids, &cx, track, spec, &mut nl, lane, below);
                    let h = stack.then(|| row_h(&nl));
                    if nl != *l {
                        if let Some(slot) = comp.layers.get_mut(i) {
                            *slot = nl;
                        }
                        dirty = true;
                    }
                    h
                }
                None => {
                    p.next_id = next;
                    let mut l = build::layer(p, &comp, "Caption", LayerSource::Text, (comp.width, comp.height), None);
                    l.switches.video &= cx.sequence || !track.video_off; // A hidden track's new captions are hidden
                    next = p.next_id;
                    let mut ids = build::Ids(&mut next);
                    render(&mut ids, &cx, track, spec, &mut l, lane, below);
                    let h = stack.then(|| row_h(&l));
                    keep.insert(l.id);
                    created.push(l);
                    dirty = true;
                    h
                }
            };
            if let Some(h) = drawn {
                rows_drawn.push((spec.start, spec.end, spec.row, h));
            }
        }
    }
    // Blocks gone (their words were cut or moved away): their layers go too.
    let before_n = comp.layers.len();
    comp.layers.retain(|l| l.caption.is_none() || keep.contains(&l.id));
    dirty |= comp.layers.len() != before_n;
    if !created.is_empty() {
        created.sort_by_key(|l| std::cmp::Reverse(l.in_point));
        let mut v: effectcraft_project::Layers = created.into(); // upstream's `Layers`
        v.append(&mut comp.layers);
        comp.layers = v;
    }
    if dirty || comp.captions.as_ref() != Some(&caps) {
        p.next_id = next;
    }
    if comp.captions.as_ref() != Some(&caps) && !(comp.captions.is_none() && caps.tracks.is_empty()) {
        comp.captions = Some(caps);
        dirty = true;
    }
    if let Some(ItemKind::Comp(slot)) = p.items.get_mut(&cid).map(|i| &mut i.kind) {
        *slot = match shared {
            Some(a) if !dirty => a,
            _ => Arc::new(comp),
        };
    }
    dirty
}

/// Keep the ends set by hand (`Field::Timing`) of `track`'s captions where they are when the
/// caption rules move the ends their words give them. The offset alone followed the rules: a
/// caption cut short at a pause shrank to a frame when the pause was no longer held.
fn hold_ends(specs: &[Spec], comp: &mut Comp, track: u64) {
    for m in comp.layers.iter_mut().filter_map(|l| l.caption.as_mut()) {
        if m.track == track
            && m.end_offset != Tick::ZERO
            && m.offset != m.end_offset
            && let Some(s) = specs.iter().find(|s| s.key == m.key && s.start == m.at)
        {
            m.end_offset += m.until - s.end;
            m.until = s.end;
        }
    }
}

/// A page transition's two sides from the layers' real times. The plan pairs two
/// pages by their planned overlap, but a caption with its own timing (`Field::Timing`) renders
/// from its moved in / out points, so its keys would no longer meet its neighbour's. A pair with
/// such a side overlaps by what the two layers really overlap (capped at a third of the shorter
/// page, the most [`anim::transition_pair`] lets either side use, so both use the same length); a
/// pair that no longer overlaps has no transition (both ends take the theme's In / Out). Pairs
/// without a retimed side keep the plan's link.
/// public: `captions.info` reports the links as they render.
pub fn retime_links(specs: &mut [Spec], comp: &Comp, track: u64, one: Tick) {
    let moved: HashMap<BlockKey, (Tick, Tick)> = comp
        .layers
        .iter()
        .filter_map(|l| l.caption.as_ref())
        .filter(|m| m.track == track && m.overrides.contains(&Field::Timing))
        .map(|m| (m.key, (m.offset, m.end_offset)))
        .collect();
    if moved.is_empty() {
        return;
    }
    // In and out as `render` puts them.
    let span = |s: &Spec| {
        let (o, e) = moved.get(&s.key).copied().unwrap_or((Tick::ZERO, Tick::ZERO));
        let a = s.start + o;
        (a, (s.end + e).max(a + one))
    };
    let at: HashMap<BlockKey, (Tick, Tick)> = specs.iter().map(|s| (s.key, span(s))).collect();
    // The link between `earlier` and `later` (their spans), or none.
    let relink = |l: Link, earlier: (Tick, Tick), later: (Tick, Tick)| -> Option<Link> {
        let overlap = earlier.1 - later.0;
        let cap = Tick((earlier.1 - earlier.0).min(later.1 - later.0).0 / 3);
        (overlap > Tick::ZERO).then_some(Link { overlap: overlap.min(cap), ..l })
    };
    for s in specs.iter_mut() {
        let Some(&me) = at.get(&s.key) else { continue };
        if let Some(l) = s.trans_out
            && (moved.contains_key(&s.key) || moved.contains_key(&l.other))
        {
            s.trans_out = at.get(&l.other).and_then(|&next| relink(l, me, next));
        }
        if let Some(l) = s.trans_in
            && (moved.contains_key(&s.key) || moved.contains_key(&l.other))
        {
            s.trans_in = at.get(&l.other).and_then(|&prev| relink(l, prev, me));
        }
    }
}

/// The sequence lane `comp` showed caption track `id` on (as [`caption_lane`]).
fn old_lane(comp: &Comp, id: u64) -> Option<u16> {
    comp.edit.as_ref()?.video_tracks.iter().position(|t| t.captions == Some(id)).map(|i| i as u16)
}

/// Whether two versions of a track render a block the same way (only the
/// deleted-captions list differs; it decides which blocks get a layer, not how they look).
fn same_look(a: &CaptionTrack, b: &CaptionTrack) -> bool {
    // Every field named (P8a review): a field added later fails to compile here until it is
    // compared, instead of leaving captions stale.
    // The themes, the track's theme, marks and rules replaced style, animation,
    // quote and quotes.
    // `video_off` only reaches layers made later: no caption looks different.
    let CaptionTrack {
        id,
        name,
        mode,
        rules,
        placement,
        sources,
        exclude,
        hidden: _,
        breaks,
        themes,
        theme,
        marks,
        auto_rules,
        video_off: _,
        format,
        emphasis,
        speakers,
        speaker_opts,
        task,
        speaker_ids,
        own,
    } = a;
    (id, name, mode, rules, placement, sources, exclude, breaks, themes, theme, marks, auto_rules)
        == (&b.id, &b.name, &b.mode, &b.rules, &b.placement, &b.sources, &b.exclude, &b.breaks, &b.themes, &b.theme, &b.marks, &b.auto_rules)
        && (format, emphasis) == (&b.format, &b.emphasis)
        && (speakers, speaker_opts) == (&b.speakers, &b.speaker_opts)
        && *speaker_ids == b.speaker_ids
        && *own == b.own
        && *task == b.task
}

/// Give `new` the uids of `old` where the two trees have the same shape.
fn adopt_uids(new: &mut effectcraft_project::PropGroup, old: &effectcraft_project::PropGroup) {
    use effectcraft_project::Node;
    if new.match_id != old.match_id || new.children.len() != old.children.len() {
        return;
    }
    new.uid = old.uid;
    for (n, o) in new.children.iter_mut().zip(&old.children) {
        match (n, o) {
            (Node::Prop(a), Node::Prop(b)) if a.match_id == b.match_id => a.uid = b.uid,
            (Node::Group(a), Node::Group(b)) => adopt_uids(a, b),
            _ => {}
        }
    }
}

/// The sequence lane of a caption track: the video track flagged for it, made on top when
/// missing.
fn caption_lane(comp: &mut Comp, track: &CaptionTrack, dirty: &mut bool) -> u16 {
    let Some(edit) = comp.edit.as_mut() else { return 0 };
    if let Some(i) = edit.video_tracks.iter().position(|t| t.captions == Some(track.id)) {
        return i as u16;
    }
    let mut t = Track::new(&track.name);
    t.captions = Some(track.id);
    edit.video_tracks.push(t);
    *dirty = true;
    (edit.video_tracks.len() - 1) as u16
}

/// After an edit that added or removed words, the caption's words (`n`, from its
/// first word's media start) stay one caption: a hand split before the first and after the last,
/// merges between them. Without them a word added at the start ("PROTECTING." edited to "and
/// protecting.") could be paged with the caption before it, next to its own "AND". `t`: the
/// caption's track; `p`: the project with the edit written back into its transcript.
fn keep_edited_together(p: &Project, t: &mut CaptionTrack, spec: &Spec, n: usize) {
    // `n` is 0 when the edit kept the caption's word count (`write_back`).
    if n == 0 {
        return;
    }
    let (Some(first), SourceKey::Footage { item, track: audio }) = (spec.tokens.first().map(|t| t.media), spec.source) else { return };
    let Some(ItemKind::Footage(f)) = p.item(item).map(|i| &i.kind) else { return };
    let Some(tr) = f.transcripts.get(&audio) else { return };
    let Some(i0) = tr.find(first) else { return };
    let words: Vec<Tick> = tr.words.iter().skip(i0).take(n).map(|w| w.start).collect();
    let after = tr.words.get(i0 + n).map(|w| w.start);
    let source = spec.source;
    let touched: Vec<Tick> = words.iter().copied().chain(after).collect();
    t.breaks.retain(|b| !(b.source == source && touched.contains(&b.before)));
    for (k, w) in words.iter().enumerate() {
        t.breaks.push(effectcraft_project::captions::Break { source, before: *w, split: k == 0 });
    }
    if let Some(a) = after {
        t.breaks.push(effectcraft_project::captions::Break { source, before: a, split: true });
    }
}

/// Captions panel ▸ edit a block's text: written back into the transcript (the caption keeps
/// following it), or, when it has no clip transcript words to write into (an
/// imported or translated caption; not a large change any more), the caption detaches and shows `text`.
/// Returns false when `layer` isn't a caption of `cid`.
pub fn edit_text(p: &mut Project, cid: ItemId, layer: LayerId, text: &str) -> bool {
    let Some(comp) = p.comp(cid) else { return false };
    let Some(l) = comp.layer(layer) else { return false };
    let Some(meta) = l.caption.clone() else { return false };
    let Some(track) = comp.captions.as_ref().and_then(|c| c.track(meta.track)).cloned() else { return false };
    let spec = plan(p, comp, &track).into_iter().find(|s| s.key == meta.key);
    if let Some(spec) = &spec
        && !meta.overrides.contains(&Field::Text)
        && let Some(n) = write_back(p, spec, text, &track)
    {
        let mut t = track.clone();
        keep_edited_together(p, &mut t, spec, n);
        keep_speakers(p, &mut t, spec, n);
        if let Some(slot) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()).and_then(|c| c.tracks.iter_mut().find(|x| x.id == t.id)) {
            *slot = t;
        }
        return true;
    }
    // The text as typed, without the speaker's name the caption shows before it.
    detach(p, cid, layer, &own_text_of(text, spec.as_ref()))
}

/// Caption `layer` of `cid` detaches and shows `text` (its own from now on: one
/// line, no speaker name; the sync puts it in the track's case and lines). False when `layer`
/// isn't a caption of `cid`.
pub fn detach(p: &mut Project, cid: ItemId, layer: LayerId, text: &str) -> bool {
    let Some(l) = p.comp_mut(cid).and_then(|c| c.layer_mut(layer)) else { return false };
    if l.caption.is_none() {
        return false;
    }
    if let Some(pr) = l.props.prop_mut("text/sourceText") {
        let mut d = match &pr.value {
            Value::Text(d) => (**d).clone(),
            _ => TextDoc::default(),
        };
        d.text = text.to_string();
        pr.keys.clear();
        pr.value = Value::Text(Box::new(d));
    }
    if let Some(m) = l.caption.as_mut() {
        m.overrides.insert(Field::Text);
        m.own_text = Some(text.to_string());
    }
    true
}

/// The caption shows a text of its own (detached from its words).
pub fn is_detached(l: &Layer) -> bool {
    l.caption.as_ref().is_some_and(|m| m.overrides.contains(&Field::Text))
}

/// A caption's text without its speaker's name, one line: a detached one's own text
/// (an older file's: from what it shows), an attached one's words as it shows them.
pub fn own_text(l: &Layer, spec: &Spec) -> String {
    l.caption.as_ref().and_then(|m| m.own_text.clone()).unwrap_or_else(|| own_text_of(&layer_text(l), Some(spec)))
}

/// Whether `captions.split` can split caption `spec` (shown by `l`): two words or
/// more; a detached one needs two words of its own and two transcript words to split between.
pub fn can_split(spec: &Spec, l: Option<&Layer>) -> bool {
    split_middle(spec, l).is_some()
}

/// The `at` of "Split in the middle" (`captions.split` counts the speaker's
/// name and a dash as words): the middle of the caption's own words, after the name. `None` when
/// it can't be split (one word of its own). The panel used the shown words / 2, which on
/// "Ana: a b" was the name's own word and failed.
pub fn split_middle(spec: &Spec, l: Option<&Layer>) -> Option<usize> {
    match l.filter(|l| is_detached(l)) {
        Some(l) => {
            let at = own_offset(spec, l) + tokens_of(&own_text(l, spec)).len() / 2;
            split_own(spec, l, at).map(|_| at)
        }
        None => {
            let lead = spec.tokens.iter().take_while(|t| t.raw.is_empty()).count();
            let n = spec.tokens.len().saturating_sub(lead);
            (n > 1).then_some(lead + n / 2)
        }
    }
}

/// How many words a detached caption shows before its own text (a dash and
/// the speaker's name).
fn own_offset(spec: &Spec, l: &Layer) -> usize {
    let name = tokens_of(&name_of(spec));
    let shown = tokens_of(&layer_text(l));
    let skip = shown.iter().take_while(|w| *w == "-").count();
    if !name.is_empty() && shown.get(skip..).is_some_and(|s| s.starts_with(&name)) { skip + name.len() } else { 0 }
}

/// Split on a detached caption (`at`: the word of the text it shows, its speaker's
/// name counted, as the panel counts): its own text cut before that word, and the transcript word
/// to start the second caption at, the one nearest the cut's share of the characters of the
/// caption's time. `None` when it can't be split there.
pub fn split_own(spec: &Spec, l: &Layer, at: usize) -> Option<(Tick, String, String)> {
    let own = tokens_of(&own_text(l, spec));
    let k = at.checked_sub(own_offset(spec, l)).filter(|k| *k >= 1 && *k < own.len())?;
    let (a, b) = (own.get(..k)?.join(" "), own.get(k..)?.join(" "));
    let share = (a.chars().count() + 1) as f64 / (a.chars().count() + 1 + b.chars().count()).max(1) as f64;
    let words: Vec<&Token> = spec.tokens.iter().filter(|t| !t.raw.is_empty()).collect();
    let (first, last) = (words.first()?, words.last()?);
    let cut = first.start.0 as f64 + (last.end.0 - first.start.0) as f64 * share;
    let before = words.iter().skip(1).min_by(|x, y| (x.start.0 as f64 - cut).abs().total_cmp(&(y.start.0 as f64 - cut).abs()))?.media;
    Some((before, a, b))
}

/// The words of caption `spec` and of the captions of its source after it, in
/// order (`plan`: its track's plan): where an edit's words went when they no longer fit one page.
pub fn tokens_on(plan: &[Spec], spec: &Spec) -> Vec<Token> {
    let mut after: Vec<&Spec> = plan.iter().filter(|x| x.source == spec.source && x.start > spec.start).collect();
    after.sort_by_key(|x| x.start);
    spec.tokens.iter().chain(after.into_iter().flat_map(|x| x.tokens.iter())).cloned().collect()
}

/// After a split or a merge of captions with texts of their own (the track's
/// breaks already changed in `p`): the comp's captions follow the new pages, each `keep` layer
/// shows its text (detached), and so does the caption that now starts at `new`'s word (track,
/// source, media start).
pub fn place_own_texts(p: &mut Project, cid: ItemId, keep: &[(LayerId, String)], new: Option<(u64, SourceKey, Tick, String)>) {
    let before = p.clone();
    sync_comp(&before, p, cid, SyncOpts { quiet: true, this_scope: false });
    for (l, text) in keep {
        detach(p, cid, *l, text);
    }
    if let Some((track, source, first, text)) = new {
        let found = p.comp(cid).and_then(|c| {
            c.layers.iter().find(|l| l.caption.as_ref().is_some_and(|m| m.track == track && m.key.source == source && m.key.first == first)).map(|l| l.id)
        });
        if let Some(l) = found {
            detach(p, cid, l, &text);
        }
    }
}

/// After an edit that changed how many words a caption has (`n` of them now, from
/// its first word's media start), the track's speaker ids cover them: each typed word takes the
/// speaker said over most of it before, else the speaker under its middle, else the caption's
/// first speaker. Without this a long retype of a short caption lost its speaker (no "Name: ").
fn keep_speakers(p: &Project, t: &mut CaptionTrack, spec: &Spec, n: usize) {
    let Some(first) = spec.tokens.iter().find(|x| !x.raw.is_empty()) else { return };
    let source = spec.source;
    if n == 0 || !t.speaker_ids.iter().any(|x| x.source == source) {
        return;
    }
    let SourceKey::Footage { item, track: audio } = source else { return };
    let Some(ItemKind::Footage(f)) = p.item(item).map(|i| &i.kind) else { return };
    let Some(tr) = f.transcripts.get(&audio) else { return };
    let Some(i0) = tr.find(first.media) else { return };
    let words: Vec<(Tick, Tick)> = tr.words.iter().skip(i0).take(n).map(|w| (w.start, w.end)).collect();
    let (Some(&(a, _)), Some(&(_, b))) = (words.first(), words.last()) else { return };
    let ids: Vec<(Tick, Tick, u32)> = t.speaker_ids.iter().find(|x| x.source == source).map(|x| x.words.to_vec()).unwrap_or_default();
    let mid = |s: Tick, e: Tick| Tick(s.0 + (e.0 - s.0) / 2);
    let who: Vec<Option<u32>> = words
        .iter()
        .map(|&(s, e)| {
            effectcraft_project::captions::speaker_in(&ids, s, e)
                .or_else(|| ids.iter().find(|x| x.0 <= mid(s, e) && mid(s, e) < x.1).map(|x| x.2))
                .or(first.speaker)
        })
        .collect();
    t.edit_speaker_ids(source, |m| {
        m.retain(|s, _| *s < a || *s >= b);
        for (&(s, e), id) in words.iter().zip(&who) {
            if let Some(id) = id {
                m.insert(s, (e, *id));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(n: usize) -> Arc<Vec<Page>> {
        Arc::new(vec![Page { first: n, last: n, lines: vec![(n, n)], start: 0.0, end: 1.0 }])
    }

    /// A track that only switches what it reads (the words spoken or their
    /// translation) doesn't look the same: its captions are rendered again.
    #[test]
    fn same_look_tells_the_task_apart() {
        let a = CaptionTrack::new(1, effectcraft_project::captions::Mode::Long, 1920, 1080);
        let b = CaptionTrack { task: effectcraft_project::captions::Task::Translate, ..a.clone() };
        assert!(same_look(&a, &a.clone()));
        assert!(!same_look(&a, &b));
    }

    /// Past the cap the oldest half goes, the newest runs stay.
    #[test]
    fn page_cache_keeps_recent_runs() {
        let cap = 100;
        let mut c = PageCache::with_cap(cap);
        for i in 0..=cap as u64 {
            c.insert((7, i), pages(i as usize));
        }
        assert_eq!(c.len(), cap / 2 + 1);
        // The newest cap / 2 + 1 are there (the last key included), the oldest are gone.
        for i in (cap as u64 - cap as u64 / 2)..=cap as u64 {
            assert!(c.contains(&(7, i)), "run {i} was dropped");
        }
        for i in 0..(cap as u64 - cap as u64 / 2) {
            assert!(!c.contains(&(7, i)), "run {i} is still there");
        }
        // The order list stays in step with the map, so the next eviction drops the right keys.
        assert_eq!(c.order.len(), c.map.len());
        for i in 0..cap as u64 {
            c.insert((8, i), pages(0));
        }
        assert!(c.len() <= cap, "{}", c.len());
        assert!(c.contains(&(8, cap as u64 - 1)));
        assert!(!c.contains(&(7, cap as u64)), "the older generation went first");
    }

    /// A migrated track pages as before themes: its own theme by the track's mode
    /// and rules, the quote theme by the quote rules (sentence pages on `quote.lines` lines, 10 s,
    /// a 0.8 s linger, never flagged as fast).
    #[test]
    fn a_migrated_track_pages_as_before() {
        use effectcraft_project::caption_theme::{QUOTE_GRADIENT, TRACK};
        let mut track = CaptionTrack::new(1, Mode::Short, 1080, 1920);
        track.rules.min_gap_frames = 3;
        track.rules.punctuation = false;
        track.edit_quote(|q| q.lines = 9);
        let (mode, rules) = theme_rules(&track, track.theme_of(TRACK));
        assert_eq!((mode, &rules), (Mode::Short, &track.rules));
        let (mode, rules) = theme_rules(&track, track.theme_of(QUOTE_GRADIENT));
        let old_quote_rules = Rules {
            lines: 6,
            max_chars: 40,
            words_min: 1,
            words_target: 12,
            words_max: 24,
            page_min: 1.0,
            page_max: 10.0,
            per_char: 0.0,
            break_pause: 0.5,
            hard_pause: 3.0,
            linger: 0.8,
            join_gap: 0.4,
            min_gap_frames: 3,
            cps_warn: 0.0,
            punctuation: false,
            word_floor: 0.0,
            min_frames: 0,
        };
        assert_eq!((mode, rules), (Mode::Long, old_quote_rules));
        // Layout overrides on any theme.
        let mut th = track.theme_of(TRACK).clone();
        th.layout.lines = Some(3);
        th.layout.words_per_page = Some(2);
        th.layout.max_duration = Some(1.5);
        th.layout.linger = Some(0.1);
        let (_, r) = theme_rules(&track, &th);
        assert_eq!((r.lines, r.words_max, r.words_target, r.words_min, r.page_max, r.linger), (3, 2, 2, 2, 1.5, 0.1));
    }

    #[test]
    fn page_cache_counts_hits_and_ignores_a_duplicate_insert() {
        let mut c = PageCache::with_cap(10);
        assert!(c.get(&(1, 1)).is_none());
        c.insert((1, 1), pages(1));
        c.insert((1, 1), pages(2));
        assert_eq!((c.len(), c.order.len()), (1, 1));
        assert_eq!(c.get(&(1, 1)).map(|p| p[0].first), Some(2), "the latest result is kept");
        assert_eq!((c.hits, c.misses), (1, 1));
        assert!(c.bytes() > 0);
    }
}
