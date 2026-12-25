//! auto-captions — transcripts and caption tracks (`effectcraft-captions` does the work).
//!
//! - A [`Transcript`] lives on a footage item, one per audio track, in **media time**, so
//!   captions follow their clips through trims, moves, splits and silence cuts, and every comp
//!   using the footage shares the corrections.
//! - A comp's [`Captions`] holds caption tracks: mode, rules, style, placement and animation as
//!   data. Captions themselves are ordinary text layers marked with [`CaptionMeta`], kept
//!   consistent by `effectcraft_captions::sync` after every edit.
//! - A block is identified by where it starts ([`BlockKey`]: its first word's source and media
//!   start), not by indices, so keys survive "transcribe more", splits and merges.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};

use crate::caption_theme::{AutoRule, CaptionTheme, ThemeMark};
use crate::{ItemId, LayerId};

fn is_false(b: &bool) -> bool {
    !*b
}
fn one() -> f32 {
    1.0
}
fn is_one(v: &f32) -> bool {
    *v == 1.0
}

/// One recognised word, media time. `text` keeps its punctuation (`"Hello,"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start: Tick,
    pub end: Tick,
    /// Recognition confidence 0–1 (low ones are underlined in the Captions panel).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub conf: f32,
    /// Only in files from earlier versions and in `captions.setTranscript`'s
    /// words: the ids live on the caption tracks ([`CaptionTrack::speaker_ids`]); loading moves
    /// them there ([`move_word_speakers`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<u32>,
    /// A filler ("um", "uh") the recogniser kept.
    #[serde(default, skip_serializing_if = "is_false")]
    pub filler: bool,
    /// The word's level in the audio (mean dBFS of the 10 ms RMS envelope under it),
    /// kept when it was recognised so Emphasis can find words said louder than the rest. Words
    /// from before this (or typed in) have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f32>,
}

impl Word {
    pub fn new(text: &str, start: Tick, end: Tick) -> Word {
        Word { text: text.into(), start, end, conf: 1.0, speaker: None, filler: false, level: None }
    }
}

/// What was said in one audio track of a footage item, media time. Words are time-ordered and
/// don't overlap.
///
/// Its `Debug` is a constant summary: render cache keys hash footage and comps through `Debug`,
/// and a transcript changes no pixels (nor should formatting thousands of words run per edit).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    /// ISO 639-1 code (`en`, `ja`…) the recogniser used or detected.
    #[serde(default)]
    pub language: String,
    /// Recogniser and model (`faster-whisper large-v3-turbo + mms-fa`), for the "stale" badge.
    #[serde(default)]
    pub engine: String,
    pub words: Vec<Word>,
    /// Media spans transcribed so far (sorted, disjoint): a clip reaching past them shows
    /// "partial" and offers Transcribe More.
    #[serde(default)]
    pub covered: Vec<(Tick, Tick)>,
    /// Voiced stretches no word covers (filler candidates for Remove Filler Words).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual: Vec<(Tick, Tick)>,
    /// A hash of the vocabulary the recogniser was given (`None`: unknown, a
    /// transcript from earlier versions or not recognised), so Auto Captions sees when it changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary_hash: Option<u64>,
    /// When its spans were recognised with different settings (`engine` is then
    /// [`MIXED`]): each covered span's own [`Recipe`], in order. Empty: all of `covered` has the
    /// transcript's own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recipes: Vec<(Tick, Tick, Recipe)>,
}

/// The `engine` of a transcript whose spans were recognised with different
/// settings (model, language or vocabulary); [`Transcript::recipes`] says which.
pub const MIXED: &str = "mixed";

/// What a stretch of a transcript was recognised with.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Recipe {
    #[serde(default)]
    pub engine: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary_hash: Option<u64>,
}

impl Recipe {
    /// Whether the two are known to differ (an empty engine or language, or no hash, is unknown
    /// and matches anything).
    pub fn differs(&self, o: &Recipe) -> bool {
        let text = |a: &str, b: &str| !a.is_empty() && !b.is_empty() && a != b;
        text(&self.engine, &o.engine) || text(&self.language, &o.language) || matches!((self.vocabulary_hash, o.vocabulary_hash), (Some(a), Some(b)) if a != b)
    }
}

impl std::fmt::Debug for Transcript {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Transcript")
    }
}

impl Transcript {
    /// Index range of the words starting in `[a, b)`.
    pub fn range(&self, a: Tick, b: Tick) -> std::ops::Range<usize> {
        let i = self.words.partition_point(|w| w.start < a);
        let j = self.words.partition_point(|w| w.start < b);
        i..j.max(i)
    }

    /// The index of the word starting exactly at `t`.
    pub fn find(&self, t: Tick) -> Option<usize> {
        let i = self.words.partition_point(|w| w.start < t);
        self.words.get(i).filter(|w| w.start == t).map(|_| i)
    }

    /// Whether `[a, b)` is fully transcribed.
    pub fn covers(&self, a: Tick, b: Tick) -> bool {
        let mut t = a;
        for &(c0, c1) in &self.covered {
            if c0 <= t && c1 > t {
                t = c1;
            }
            if t >= b {
                return true;
            }
        }
        t >= b
    }

    /// The parts of `[a, b)` not transcribed yet.
    pub fn missing(&self, a: Tick, b: Tick) -> Vec<(Tick, Tick)> {
        let mut out = vec![];
        let mut t = a;
        for &(c0, c1) in &self.covered {
            if c1 <= t {
                continue;
            }
            if c0 >= b {
                break;
            }
            if c0 > t {
                out.push((t, c0));
            }
            t = t.max(c1);
        }
        if t < b {
            out.push((t, b));
        }
        out
    }

    /// The transcript's own recipe (its `engine`, `language`, vocabulary hash).
    pub fn recipe(&self) -> Recipe {
        Recipe { engine: self.engine.clone(), language: self.language.clone(), vocabulary_hash: self.vocabulary_hash }
    }

    /// Each covered span with what it was recognised with.
    pub fn recipe_spans(&self) -> Vec<(Tick, Tick, Recipe)> {
        if self.recipes.is_empty() { self.covered.iter().map(|&(a, b)| (a, b, self.recipe())).collect() } else { self.recipes.clone() }
    }

    /// The recipes of the covered spans overlapping `[a, b)`.
    pub fn recipes_in(&self, a: Tick, b: Tick) -> Vec<Recipe> {
        self.recipe_spans().into_iter().filter(|(x, y, _)| *x < b && *y > a).map(|(_, _, r)| r).collect()
    }

    /// Merge `other` (a later recognition of some spans) in: its covered spans replace what this
    /// one had there.
    pub fn merge(&mut self, other: &Transcript) {
        // The spans `other` doesn't replace keep this one's recipe; when they
        // differ from `other`'s the transcript is `mixed` and remembers each span's.
        let mut parts: Vec<(Tick, Tick, Recipe)> = vec![];
        for (a, b, r) in self.recipe_spans() {
            let mut t = a;
            for &(c0, c1) in other.covered.iter().filter(|(c0, c1)| *c1 > a && *c0 < b) {
                if c0 > t {
                    parts.push((t, c0, r.clone()));
                }
                t = t.max(c1);
            }
            if t < b {
                parts.push((t, b, r.clone()));
            }
        }
        parts.extend(other.recipe_spans());
        parts.sort_by_key(|p| (p.0, p.1));
        let mut recipes: Vec<(Tick, Tick, Recipe)> = vec![];
        for p in parts.into_iter().filter(|p| p.1 > p.0) {
            match recipes.last_mut() {
                Some(l) if l.2 == p.2 && p.0 <= l.1 => l.1 = l.1.max(p.1),
                _ => recipes.push(p),
            }
        }
        let uniform = recipes.iter().enumerate().all(|(i, x)| recipes.iter().skip(i + 1).all(|y| !x.2.differs(&y.2)));
        let inside = |t: Tick, spans: &[(Tick, Tick)]| spans.iter().any(|&(a, b)| t >= a && t < b);
        // The speakers of the words about to be replaced: a new word with none of
        // its own takes the one it overlaps most, when that is over half of the new word.
        let old: Vec<(Tick, Tick, u32)> =
            self.words.iter().filter(|w| inside(w.start, &other.covered)).filter_map(|w| Some((w.start, w.end, w.speaker?))).collect();
        self.words.retain(|w| !inside(w.start, &other.covered));
        self.words.extend(other.words.iter().cloned().map(|mut w| {
            if w.speaker.is_none() {
                let own = (w.end.0 - w.start.0).max(1);
                let best = old.iter().map(|o| (w.end.0.min(o.1.0) - w.start.0.max(o.0.0), o.2)).max_by_key(|x| x.0);
                w.speaker = best.filter(|(over, _)| *over * 2 > own).map(|x| x.1);
            }
            w
        }));
        self.words.sort_by_key(|w| (w.start, w.end));
        self.residual.retain(|r| !inside(r.0, &other.covered));
        self.residual.extend(other.residual.iter().copied());
        self.residual.sort();
        let mut spans: Vec<(Tick, Tick)> = self.covered.iter().chain(&other.covered).copied().filter(|(a, b)| b > a).collect();
        spans.sort();
        let mut merged: Vec<(Tick, Tick)> = vec![];
        for (a, b) in spans {
            match merged.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        self.covered = merged;
        if self.language.is_empty() || (uniform && !other.language.is_empty()) {
            self.language = other.language.clone();
        }
        if !uniform {
            self.engine = MIXED.into();
            self.vocabulary_hash = None;
            self.recipes = recipes;
            return;
        }
        // One recipe: the latest of what is known.
        self.recipes.clear();
        if !other.engine.is_empty() && other.engine != MIXED {
            self.engine = other.engine.clone();
        } else if let Some(e) = recipes.iter().rev().map(|r| &r.2.engine).find(|e| !e.is_empty()) {
            self.engine = e.clone();
        }
        self.vocabulary_hash = other.vocabulary_hash.or(self.vocabulary_hash);
    }
}

/// Where a block's words come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SourceKey {
    /// A footage item's audio track.
    Footage { item: ItemId, track: u32 },
    /// The comp's own mix transcript ([`Captions::mix`]).
    Mix,
}

/// A caption block: its first word's source and media start, and which occurrence of that word
/// in the comp (the same take used twice).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockKey {
    pub source: SourceKey,
    pub first: Tick,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub nth: u16,
}

fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}

/// How numbers are written in the shown words (the stored words never change).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Numbers {
    /// As the recogniser wrote them.
    #[default]
    AsSpoken,
    /// Spoken numbers as digits: 10 and up, and any number with a percent, currency or time.
    Digits,
}

/// What the shown words do with swearing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Profanity {
    #[default]
    Show,
    /// `f***`.
    Mask,
    /// Masked, and the caption layer gets a "bleep" marker at the word.
    Bleep,
}

/// Which punctuation the shown words keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PunctuationMode {
    /// The track's rule (`Rules::punctuation`: on, except in Single word).
    #[default]
    On,
    Off,
    /// Only the full stops, question and exclamation marks that end a sentence.
    EndOfSentence,
}

/// How a track's words are shown. Display only: the stored words never change, so
/// switching an option back restores the words. The default is the look before this existed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TextFormat {
    pub numbers: Numbers,
    pub profanity: Profanity,
    pub punctuation: PunctuationMode,
}

impl TextFormat {
    pub fn is_default(&self) -> bool {
        *self == TextFormat::default()
    }
}

/// One word turned emphasis on or off by hand: media times of the first and last
/// word's starts, inclusive (so a mark follows its words through ripples and re-segmenting, as
/// [`ThemeMark`] does). Later marks win.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EmphasisMark {
    pub source: SourceKey,
    pub from: Tick,
    pub to: Tick,
    pub on: bool,
}

/// Caption length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    /// Full subtitles: up to two lines, sentence blocks.
    #[default]
    Long,
    /// A few words at a time (vertical video).
    Short,
    /// One word at a time.
    SingleWord,
}

impl Mode {
    pub fn id(self) -> &'static str {
        match self {
            Mode::Long => "long",
            Mode::Short => "short",
            Mode::SingleWord => "single",
        }
    }
    pub fn from_id(s: &str) -> Option<Mode> {
        match s {
            "long" => Some(Mode::Long),
            "short" => Some(Mode::Short),
            "single" | "singleWord" | "word" => Some(Mode::SingleWord),
            _ => None,
        }
    }
}

/// Segmentation rules (every number of the plan's mode table is a field).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Rules {
    pub lines: u8,
    /// Characters per line at most (a cap; the measured width is the real limit).
    pub max_chars: u16,
    pub words_min: u8,
    pub words_target: u8,
    pub words_max: u8,
    /// Page duration bounds (seconds).
    pub page_min: f64,
    pub page_max: f64,
    /// Extra minimum page length per character (seconds per char; Short: 1/30).
    pub per_char: f64,
    /// A pause at least this long is a good place to break (seconds).
    pub break_pause: f64,
    /// A pause at least this long always breaks.
    pub hard_pause: f64,
    /// After the last word a page stays up this long (unless the next page is closer).
    pub linger: f64,
    /// A page runs on to the next one when the gap is shorter than this.
    pub join_gap: f64,
    /// Minimum gap between pages (frames).
    pub min_gap_frames: u8,
    /// Reading speed (characters per second) above which a page gets a warning.
    pub cps_warn: f64,
    /// Show punctuation.
    pub punctuation: bool,
    /// Single word: a word shorter than this merges with its neighbour.
    pub word_floor: f64,
    /// A page shorter than this (frames) joins its neighbour when the joined line
    /// fits, else runs on into the gap after it (0 = off; old tracks keep 0).
    pub min_frames: u8,
}

impl Default for Rules {
    fn default() -> Self {
        Rules::for_mode(Mode::Long)
    }
}

impl Rules {
    pub fn for_mode(m: Mode) -> Rules {
        match m {
            Mode::Long => Rules {
                lines: 2,
                max_chars: 42,
                words_min: 1,
                words_target: 12,
                words_max: 24,
                page_min: 1.0,
                page_max: 7.0,
                per_char: 0.0,
                break_pause: 0.3,
                hard_pause: 2.0,
                linger: 0.5,
                join_gap: 2.0,
                min_gap_frames: 2,
                cps_warn: 20.0,
                punctuation: true,
                word_floor: 0.0,
                min_frames: 0,
            },
            Mode::Short => Rules {
                lines: 1,
                max_chars: 24,
                words_min: 2,
                words_target: 3,
                words_max: 4,
                page_min: 0.5,
                page_max: 2.0,
                per_char: 1.0 / 30.0,
                break_pause: 0.25,
                hard_pause: 0.8,
                linger: 0.2,
                join_gap: 0.3,
                min_gap_frames: 0,
                cps_warn: 30.0,
                punctuation: true,
                word_floor: 0.0,
                min_frames: 8,
            },
            Mode::SingleWord => Rules {
                lines: 1,
                max_chars: 24,
                words_min: 1,
                words_target: 3,
                words_max: 4,
                page_min: 0.2,
                page_max: 2.0,
                per_char: 1.0 / 30.0,
                break_pause: 0.25,
                hard_pause: 0.8,
                linger: 0.12,
                join_gap: 0.3,
                min_gap_frames: 0,
                cps_warn: 0.0,
                punctuation: false,
                word_floor: 0.2,
                min_frames: 8,
            },
        }
    }
}

/// Active-word highlight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Highlight {
    #[default]
    None,
    /// The spoken word in the active colour, later words dimmed.
    Colour,
    /// The fill sweeps through each word as it is spoken.
    Karaoke,
    /// The spoken word scales up 115 %.
    Supersize,
    /// The theme's newer active-word looks, named in the old Style view
    /// (append-only): `ActiveKind::{Glow, Bounce, Shake, Box, Underline}`.
    Glow,
    Bounce,
    Shake,
    Box,
    Underline,
}

/// A caption track's look.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Style {
    pub font: String,
    pub font_style: String,
    /// Font size as a fraction of the comp height.
    pub size: f64,
    pub fill: [f32; 4],
    pub stroke: [f32; 4],
    /// Stroke width as a fraction of the comp height (0 = none).
    pub stroke_width: f64,
    /// Drop Shadow layer style.
    pub shadow: bool,
    pub uppercase: bool,
    /// Tracking (1/1000 em).
    pub tracking: f64,
    /// Line spacing as a multiple of the size.
    pub leading: f64,
    pub highlight: Highlight,
    pub active: [f32; 4],
    /// Opacity of words not spoken yet (Colour highlight), 0–1.
    pub future_alpha: f32,
}

impl Default for Style {
    fn default() -> Self {
        Style::for_mode(Mode::Long)
    }
}

impl Style {
    /// The default for a mode in a comp of this shape: full subtitles in a vertical comp are
    /// smaller (3 % of the height, ≈ 58 px at 1920) than short captions there (4.5 %).
    pub fn for_comp(m: Mode, w: u32, h: u32) -> Style {
        let mut s = Style::for_mode(m);
        if m == Mode::Long && h > w {
            s.size = 0.03;
            s.stroke_width = 0.0025;
        }
        s
    }

    pub fn for_mode(m: Mode) -> Style {
        let white = [1.0, 1.0, 1.0, 1.0];
        let black = [0.0, 0.0, 0.0, 1.0];
        match m {
            Mode::Long => Style {
                font: "Inter".into(),
                font_style: "SemiBold".into(),
                size: 0.045,
                fill: white,
                stroke: black,
                stroke_width: 0.004,
                shadow: true,
                uppercase: false,
                tracking: 0.0,
                leading: 1.15,
                highlight: Highlight::None,
                active: [1.0, 0.851, 0.239, 1.0],
                future_alpha: 1.0,
            },
            Mode::Short | Mode::SingleWord => Style {
                font: "Inter".into(),
                font_style: "Bold".into(),
                size: 0.045,
                fill: white,
                stroke: black,
                stroke_width: 0.0035,
                shadow: true,
                uppercase: true,
                tracking: 0.0,
                leading: 1.1,
                highlight: if m == Mode::Short { Highlight::Colour } else { Highlight::None },
                // #FFD93D
                active: [1.0, 0.851, 0.239, 1.0],
                future_alpha: 0.7,
            },
        }
    }
}

/// Where a caption's block sits vertically.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Anchor {
    /// Its bottom `margin_y` above the bottom edge (or the safe zone's).
    #[default]
    Bottom,
    /// Its top `margin_y` below the top edge.
    Top,
    /// Centred vertically.
    Centre,
    /// Its centre at this fraction of the height (0 = top).
    Custom(f64),
}

/// Where a caption's block sits horizontally, between the side margins.
/// Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HAnchor {
    /// Its left edge on the left margin (or the safe zone's).
    Left,
    /// Centred between the margins (files from earlier versions).
    #[default]
    Centre,
    /// Its right edge on the right margin.
    Right,
}

impl HAnchor {
    pub fn is_centre(&self) -> bool {
        *self == HAnchor::Centre
    }

    pub fn id(self) -> &'static str {
        match self {
            HAnchor::Left => "left",
            HAnchor::Centre => "centre",
            HAnchor::Right => "right",
        }
    }

    /// `center` too.
    pub fn from_id(s: &str) -> Option<HAnchor> {
        match s {
            "left" => Some(HAnchor::Left),
            "centre" | "center" => Some(HAnchor::Centre),
            "right" => Some(HAnchor::Right),
            _ => None,
        }
    }
}

/// Platform safe zones for vertical video (1080 × 1920 reference pixels, scaled to the comp).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SafeZone {
    #[default]
    None,
    TikTok,
    Reels,
    Shorts,
}

impl SafeZone {
    /// (top, bottom, left, right) margins in 1080 × 1920 pixels. Reverse-engineered 2026 values,
    /// approximate.
    pub fn margins(self) -> [f64; 4] {
        match self {
            SafeZone::None => [0.0; 4],
            SafeZone::TikTok => [200.0, 370.0, 60.0, 164.0],
            SafeZone::Reels => [250.0, 420.0, 60.0, 120.0],
            SafeZone::Shorts => [225.0, 576.0, 60.0, 150.0],
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            SafeZone::None => "none",
            SafeZone::TikTok => "tiktok",
            SafeZone::Reels => "reels",
            SafeZone::Shorts => "shorts",
        }
    }
    pub fn from_id(s: &str) -> Option<SafeZone> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" => Some(SafeZone::None),
            "tiktok" => Some(SafeZone::TikTok),
            "reels" | "instagram" => Some(SafeZone::Reels),
            "shorts" | "youtube" => Some(SafeZone::Shorts),
            _ => None,
        }
    }
}

/// Placement is a rule, so a font change re-hems every caption.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Placement {
    pub anchor: Anchor,
    /// Fractions of the comp width / height kept clear at the sides / the anchored edge.
    pub margin_x: f64,
    pub margin_y: f64,
    /// Widest line as a fraction of the comp width.
    pub max_width: f64,
    pub safe_zone: SafeZone,
    /// The side the block keeps to (`margin_x` is its margin).
    #[serde(skip_serializing_if = "HAnchor::is_centre")]
    pub h_anchor: HAnchor,
}

impl Default for Placement {
    fn default() -> Self {
        Placement::for_comp(1920, 1080)
    }
}

impl Placement {
    /// The default for a comp shape: hemmed to the bottom with a gap (horizontal and square), at
    /// 65 % height inside TikTok's safe zone (vertical).
    pub fn for_comp(w: u32, h: u32) -> Placement {
        let aspect = w.max(1) as f64 / h.max(1) as f64;
        if aspect < 0.9 {
            Placement { anchor: Anchor::Custom(0.65), margin_x: 0.08, margin_y: 0.10, max_width: 0.80, safe_zone: SafeZone::TikTok, h_anchor: HAnchor::Centre }
        } else if aspect < 1.2 {
            Placement { anchor: Anchor::Bottom, margin_x: 0.08, margin_y: 0.08, max_width: 0.84, safe_zone: SafeZone::None, h_anchor: HAnchor::Centre }
        } else {
            Placement { anchor: Anchor::Bottom, margin_x: 0.10, margin_y: 0.10, max_width: 0.80, safe_zone: SafeZone::None, h_anchor: HAnchor::Centre }
        }
    }
}

/// How captions come and go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AnimPreset {
    Cut,
    #[default]
    Fade,
    /// Scale 90 → 103 → 100 % in, a quick fade out.
    Pop,
    /// Rises 4 % of the height into place.
    SlideUp,
}

impl AnimPreset {
    pub fn id(self) -> &'static str {
        match self {
            AnimPreset::Cut => "cut",
            AnimPreset::Fade => "fade",
            AnimPreset::Pop => "pop",
            AnimPreset::SlideUp => "slideUp",
        }
    }
    pub fn from_id(s: &str) -> Option<AnimPreset> {
        match s {
            "cut" | "none" => Some(AnimPreset::Cut),
            "fade" => Some(AnimPreset::Fade),
            "pop" => Some(AnimPreset::Pop),
            "slideUp" | "slide" => Some(AnimPreset::SlideUp),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Animation {
    pub preset: AnimPreset,
    pub in_frames: u8,
    pub out_frames: u8,
    /// Single word: each word pops (85 → 103 → 100 % over 3 frames).
    pub word_pop: bool,
    /// Pop's overshoot (percent over 100: 3 = 103 %), 0–30.
    pub pop_amount: u8,
    /// The word pop's overshoot (percent over 100), 0–30.
    pub word_pop_amount: u8,
}

impl Default for Animation {
    fn default() -> Self {
        Animation::for_mode(Mode::Long)
    }
}

impl Animation {
    pub fn for_mode(m: Mode) -> Animation {
        match m {
            Mode::Long => Animation { preset: AnimPreset::Fade, in_frames: 3, out_frames: 3, word_pop: false, pop_amount: 3, word_pop_amount: 3 },
            Mode::Short => Animation { preset: AnimPreset::Pop, in_frames: 5, out_frames: 2, word_pop: false, pop_amount: 3, word_pop_amount: 3 },
            Mode::SingleWord => Animation { preset: AnimPreset::Cut, in_frames: 0, out_frames: 0, word_pop: true, pop_amount: 3, word_pop_amount: 3 },
        }
    }
}

/// What a caption overrides of its track (edit scope "This caption").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Field {
    Font,
    Size,
    Fill,
    Stroke,
    Position,
    /// The text was rewritten by hand and no longer follows the transcript ("detached").
    Text,
    /// Moved in time by hand (see [`CaptionMeta::offset`]).
    Timing,
    /// Its Scale (the pop keys) was edited by hand: the sync leaves it alone.
    Scale,
}

/// A forced page break before a word (Captions panel ▸ Split), or a forbidden one (Merge).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Break {
    pub source: SourceKey,
    /// Media start of the word the break is before.
    pub before: Tick,
    /// true: a page starts at that word; false: never break there.
    pub split: bool,
}

/// Quote captions. A quoted passage is shown whole in its own look: tall condensed
/// letters, one gradient across the whole quote, and each word fading in and rising into place
/// as it is spoken.
///
/// Read from tracks saved before themes, and a view of the quote theme
/// ([`CaptionTrack::quote_style`]); the track stores theme `quote-gradient`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct QuoteStyle {
    /// Find quotes in the transcript (quotation marks, "quote … unquote", "she said, …").
    /// Off in files made before quote captions existed; on for new tracks.
    pub auto: bool,
    pub font: String,
    pub font_style: String,
    /// Variable font axes (Bahnschrift Light Condensed: weight 300, width 75).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub variations: Vec<(String, f32)>,
    /// Font size as a fraction of the comp height.
    pub size: f64,
    pub uppercase: bool,
    /// Tracking (1/1000 em).
    pub tracking: f64,
    /// Line spacing as a multiple of the size.
    pub leading: f64,
    /// The gradient across the whole quote: its start and end colours.
    pub gradient: [[f32; 4]; 2],
    /// Gradient angle in degrees (0 = left to right).
    pub angle: f64,
    pub shadow: bool,
    /// Lines a quote page may have.
    pub lines: u8,
    /// How far each word rises into place, as a fraction of the font size.
    pub rise: f64,
    /// How long each word takes to fade in and rise (frames).
    pub reveal_frames: u8,
}

impl Default for QuoteStyle {
    fn default() -> Self {
        QuoteStyle {
            auto: false,
            font: "Bahnschrift".into(),
            font_style: "Regular".into(),
            variations: vec![("wght".into(), 300.0), ("wdth".into(), 75.0)],
            size: 0.055,
            uppercase: true,
            tracking: 30.0,
            leading: 1.05,
            // Warm white to gold.
            gradient: [[1.0, 0.965, 0.878, 1.0], [0.961, 0.725, 0.259, 1.0]],
            angle: 0.0,
            shadow: true,
            lines: 3,
            rise: 0.35,
            reveal_frames: 8,
        }
    }
}

impl QuoteStyle {
    /// The default for a new track in a comp of this shape: on, a little smaller in wide comps.
    pub fn for_comp(w: u32, h: u32) -> QuoteStyle {
        let mut q = QuoteStyle { auto: true, ..QuoteStyle::default() };
        if w >= h {
            q.size = 0.065;
        }
        q
    }
}

/// Quote captions — words marked as a quote by hand (`on`), or as not one (`off`, over
/// what the detector found). Media times of the first and last word's starts, inclusive.
/// Read from tracks saved before themes (now [`ThemeMark`]s), and their view
/// ([`CaptionTrack::quote_marks`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QuoteMark {
    pub source: SourceKey,
    pub from: Tick,
    pub to: Tick,
    pub on: bool,
}

/// A speaker of a caption track: the id words carry ([`Word::speaker`]) and the
/// name shown ("Speaker 1" until it is renamed).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Speaker {
    pub id: u32,
    pub name: String,
}

impl Speaker {
    /// The name a speaker has until it is renamed.
    pub fn default_name(id: u32) -> String {
        format!("Speaker {id}")
    }
}

/// Who says each word of one source on one caption track (Find Speakers,
/// Set Speaker): `(media start, media end, id)` per word, sorted by start. The ids live on the
/// track, not on [`Word`], so two comps or tracks over one clip number their speakers apart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeakerIds {
    pub source: SourceKey,
    pub words: Arc<Vec<(Tick, Tick, u32)>>,
}

/// The id of the word `[start, end)` in `words` ([`SpeakerIds::words`]): the one
/// stored at its start, else that of the stored word it overlaps by over half of itself (a word
/// recognised again, retimed or edited keeps its speaker: the rule [`Transcript::merge`] has).
pub fn speaker_in(words: &[(Tick, Tick, u32)], start: Tick, end: Tick) -> Option<u32> {
    let i = words.partition_point(|w| w.0 < start);
    if let Some(w) = words.get(i).filter(|w| w.0 == start) {
        return Some(w.2);
    }
    let own = (end.0 - start.0).max(1);
    // Words last a few seconds at most: the ones starting well before can't reach it.
    let reach = Tick(start.0.saturating_sub(Tick::from_seconds_f64(30.0).0));
    let j = words.partition_point(|w| w.0 < end);
    let mut best: Option<(i64, u32)> = None;
    for w in words.get(..j).unwrap_or_default().iter().rev().take_while(|w| w.0 >= reach) {
        let over = w.1.0.min(end.0) - w.0.0.max(start.0);
        if best.is_none_or(|b| over > b.0) {
            best = Some((over, w.2));
        }
    }
    best.filter(|b| b.0 * 2 > own).map(|b| b.1)
}

/// Whether captions say who speaks. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SpeakerLabel {
    #[default]
    Off,
    /// "Name: " before each speaker's first caption of a turn.
    Prefix,
}

/// How a track shows its speakers. The default is the look before speakers
/// existed, and a track with no speaker on its words is not changed by any of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SpeakerOpts {
    pub label: SpeakerLabel,
    /// A caption never spans a speaker change (a hard rule of the segmenter).
    pub break_on_change: bool,
    /// "- " before each speaker's line when two speakers share a caption (only with
    /// `break_on_change` off).
    pub dashes: bool,
}

impl Default for SpeakerOpts {
    fn default() -> Self {
        SpeakerOpts { label: SpeakerLabel::Off, break_on_change: true, dashes: false }
    }
}

impl SpeakerOpts {
    pub fn is_default(&self) -> bool {
        *self == SpeakerOpts::default()
    }
}

/// What a caption track shows of the speech: the words spoken, or their English
/// translation. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Task {
    /// The transcripts of the clips (`Footage::transcripts`) and of the mix.
    #[default]
    Transcribe,
    /// Their English translations ([`Captions::translations`]).
    Translate,
}

impl Task {
    pub fn is_transcribe(&self) -> bool {
        *self == Task::Transcribe
    }
}

/// One caption track of a comp.
///
/// Its look is a set of themes ([`crate::caption_theme`]); tracks saved before
/// themes are read through [`crate::caption_theme::TrackWire`] and migrated.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", from = "crate::caption_theme::TrackWire")]
pub struct CaptionTrack {
    pub id: u64,
    pub name: String,
    pub mode: Mode,
    pub rules: Rules,
    pub placement: Placement,
    /// Transcripts that feed it (empty: every transcript of the comp's clips).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceKey>,
    /// Clips left out by hand.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<LayerId>,
    /// Captions the user deleted (they stay gone; Restore Hidden Captions clears this).
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub hidden: BTreeSet<BlockKey>,
    /// Splits and merges made by hand.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub breaks: Vec<Break>,
    /// Its looks by id, by value (`track`, `quote-gradient` …).
    pub themes: BTreeMap<String, CaptionTheme>,
    /// The theme its words get where no rule or mark gives another.
    pub theme: String,
    /// Words given a theme by hand, later marks winning.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub marks: Vec<ThemeMark>,
    /// Words found by a rule (quoted speech) get its theme; marks win over them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub auto_rules: Vec<AutoRule>,
    /// The Show captions eye is off: the sync makes new caption layers of
    /// the track with their Video off (a classic composition; a sequence's caption lane is hidden
    /// with the lane). Written only when on (files without it: shown).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub video_off: bool,
    /// How the words are shown (numbers, swearing, punctuation). Written only when
    /// it differs from the default (older files: the default).
    #[serde(skip_serializing_if = "TextFormat::is_default")]
    pub format: TextFormat,
    /// Words emphasised or not by hand (the automatic picks are the
    /// [`crate::caption_theme::RuleKind::Emphasis`] rule's).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub emphasis: Vec<EmphasisMark>,
    /// Who speaks (Find Speakers): the ids [`Word::speaker`] carries and their
    /// names. Empty: no speakers found.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<Speaker>,
    /// How the speakers show in the captions (older files: the default).
    #[serde(skip_serializing_if = "SpeakerOpts::is_default")]
    pub speaker_opts: SpeakerOpts,
    /// Which transcripts it reads: the words spoken, or their English translation
    /// ([`Captions::translations`]). Written only when it translates (older files: Transcribe).
    #[serde(skip_serializing_if = "Task::is_transcribe")]
    pub task: Task,
    /// The ids [`CaptionTrack::speakers`] names, per source (older files:
    /// on the transcripts' words, moved here on load).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub speaker_ids: Vec<SpeakerIds>,
    /// Words this track keeps for itself, per source (media time, like the footage's
    /// transcripts). Auto Captions run into a new track over clips that already have words (a
    /// second model, say) puts its words here, so the tracks already made keep theirs. A source
    /// listed here is read from here instead of from its footage. Older files: none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub own: Vec<(SourceKey, Arc<Transcript>)>,
}

impl CaptionTrack {
    /// The words the track keeps for `key` itself ([`CaptionTrack::own`]).
    pub fn own_words(&self, key: SourceKey) -> Option<&Arc<Transcript>> {
        self.own.iter().find(|(k, _)| *k == key).map(|(_, t)| t)
    }

    /// Merge `t` into the track's own words of `key` (its covered spans replace what was
    /// there), or add them.
    pub fn put_own_words(&mut self, key: SourceKey, t: &Transcript) {
        match self.own.iter_mut().find(|(k, _)| *k == key) {
            Some((_, old)) => Arc::make_mut(old).merge(t),
            None => {
                self.own.push((key, Arc::new(t.clone())));
                self.own.sort_by_key(|(k, _)| *k);
            }
        }
    }

    pub fn new(id: u64, mode: Mode, comp_w: u32, comp_h: u32) -> CaptionTrack {
        let style = Style::for_comp(mode, comp_w, comp_h);
        // The quote theme is there (one rule away), but a new track finds no
        // quotes; files keep the rule they have.
        let (themes, theme, marks, _) = crate::caption_theme::migrate(&style, Animation::for_mode(mode), &QuoteStyle::for_comp(comp_w, comp_h), &[]);
        let auto_rules = vec![];
        CaptionTrack {
            id,
            name: "Captions".into(),
            mode,
            rules: Rules::for_mode(mode),
            placement: Placement::for_comp(comp_w, comp_h),
            sources: vec![],
            exclude: vec![],
            hidden: BTreeSet::new(),
            breaks: vec![],
            themes,
            theme,
            marks,
            auto_rules,
            video_off: false,
            format: TextFormat::default(),
            emphasis: vec![],
            speakers: vec![],
            speaker_opts: SpeakerOpts::default(),
            task: Task::Transcribe,
            speaker_ids: vec![],
            own: vec![],
        }
    }

    /// Speaker `id`'s name ("Speaker N" when the track has no such speaker).
    pub fn speaker_name(&self, id: u32) -> String {
        self.speakers.iter().find(|s| s.id == id).map_or_else(|| Speaker::default_name(id), |s| s.name.clone())
    }

    /// Who says `source`'s word `[start, end)` on this track ([`speaker_in`]).
    pub fn speaker_at(&self, source: SourceKey, start: Tick, end: Tick) -> Option<u32> {
        let ids = self.speaker_ids.iter().find(|x| x.source == source)?;
        speaker_in(&ids.words, start, end)
    }

    /// Edit `source`'s speaker ids as a map (media start → (end, id)); they stay
    /// sorted, and a source left without any is dropped.
    pub fn edit_speaker_ids(&mut self, source: SourceKey, f: impl FnOnce(&mut BTreeMap<Tick, (Tick, u32)>)) {
        let mut m: BTreeMap<Tick, (Tick, u32)> =
            self.speaker_ids.iter().find(|x| x.source == source).map(|x| x.words.iter().map(|&(s, e, id)| (s, (e, id))).collect()).unwrap_or_default();
        f(&mut m);
        self.speaker_ids.retain(|x| x.source != source);
        if !m.is_empty() {
            self.speaker_ids.push(SpeakerIds { source, words: Arc::new(m.into_iter().map(|(s, (e, id))| (s, e, id)).collect()) });
            self.speaker_ids.sort_by_key(|x| x.source);
        }
    }
}

/// A comp's captions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Captions {
    #[serde(default)]
    pub tracks: Vec<CaptionTrack>,
    /// Names and terms the recogniser should prefer (hotwords).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocabulary: Vec<String>,
    /// A transcript of the comp's own mix, comp time (voiceovers, precomps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix: Option<Arc<Transcript>>,
    /// Precomp layers whose clips keep feeding this comp's caption tracks, through
    /// the precomp layer's timing: Pre-compose moved captioned clips into them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nested: Vec<LayerId>,
    /// English translations of the sources' speech (Translate to English), media
    /// time like the transcripts they translate; the tracks with [`Task::Translate`] read them.
    /// Kept here, at the comp, so the footage items' own transcripts stay as recognised.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub translations: Vec<(SourceKey, Arc<Transcript>)>,
    /// The comp-time spans of [`Captions::mix`] that Add Caption Here typed in (sorted):
    /// a caption import replaces the mix's imported words but keeps these past its own span.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<(Tick, Tick)>,
}

impl Captions {
    /// The English translation of `key`'s speech.
    pub fn translation(&self, key: SourceKey) -> Option<&Arc<Transcript>> {
        self.translations.iter().find(|(k, _)| *k == key).map(|(_, t)| t)
    }

    /// Merge `t` into `key`'s translation (its covered spans replace what was
    /// there), or add it.
    pub fn put_translation(&mut self, key: SourceKey, t: &Transcript) {
        match self.translations.iter_mut().find(|(k, _)| *k == key) {
            Some((_, old)) => Arc::make_mut(old).merge(t),
            None => {
                self.translations.push((key, Arc::new(t.clone())));
                self.translations.sort_by_key(|(k, _)| *k);
            }
        }
    }

    pub fn track(&self, id: u64) -> Option<&CaptionTrack> {
        self.tracks.iter().find(|t| t.id == id)
    }
    pub fn track_mut(&mut self, id: u64) -> Option<&mut CaptionTrack> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }
}

/// Marks a text layer as a caption.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptionMeta {
    pub track: u64,
    pub key: BlockKey,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub overrides: BTreeSet<Field>,
    /// Timing override: how far the user moved its start / end from where its words put them
    /// (comp time). Kept relative to the words, so it follows its clip through ripples.
    #[serde(default, skip_serializing_if = "is_zero_tick")]
    pub offset: Tick,
    #[serde(default, skip_serializing_if = "is_zero_tick")]
    pub end_offset: Tick,
    /// Where the sync last put it from its words (before the offsets): moving the layer while
    /// its words stay put is the user's timing edit; moving with them (a ripple) is not.
    #[serde(default)]
    pub at: Tick,
    #[serde(default)]
    pub until: Tick,
    /// A detached caption's own text as typed (one line, no speaker name): the
    /// sync shows it in the theme's case, broken into the track's lines, after the name. `None`
    /// on an attached caption (and in older files: the layer's text is read instead).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_text: Option<String>,
    /// The uids of the emphasis-room animators the last sync built: the next sync
    /// replaces exactly these, so a user's animator named like one (Duplicate keeps the name)
    /// stays. `None` in older files: the rooms are then found by the names the sync builds (a
    /// new caption starts with none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rooms: Option<Vec<crate::Uid>>,
    /// The uids of every animator the last sync built (Caption Active, Word In,
    /// the rooms, …): the next sync replaces exactly these, so a user's same-name duplicate of any
    /// of them stays. `None` in older files: they are then found by the names the sync builds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub built: Option<Vec<crate::Uid>>,
}

impl CaptionMeta {
    pub fn new(track: u64, key: BlockKey) -> CaptionMeta {
        CaptionMeta {
            track,
            key,
            overrides: BTreeSet::new(),
            offset: Tick::ZERO,
            end_offset: Tick::ZERO,
            at: Tick::ZERO,
            until: Tick::ZERO,
            own_text: None,
            rooms: Some(vec![]),
            built: Some(vec![]),
        }
    }

    /// Whether `remap_rooms` has anything to remap.
    pub fn has_built_uids(&self) -> bool {
        self.rooms.iter().chain(self.built.iter()).any(|v| !v.is_empty())
    }

    /// The rooms follow a copy whose properties got new uids (`old` -> new):
    /// Project ▸ Duplicate of a captioned comp kept the original's uids, so the copy's sync took its
    /// own rooms for the user's and built a second set.
    pub fn remap_rooms(&mut self, uids: &std::collections::HashMap<crate::Uid, crate::Uid>) {
        // And every animator it built.
        for u in self.rooms.iter_mut().flatten().chain(self.built.iter_mut().flatten()) {
            *u = uids.get(u).copied().unwrap_or(*u);
        }
    }
}

fn is_zero_tick(t: &Tick) -> bool {
    *t == Tick::ZERO
}

/// `Footage::transcripts` read with its audio-track keys as text, as JSON writes
/// them. Footage sits in an internally tagged enum (`ItemKind`), which buffers the map with
/// string keys that a `u32` key can't be read from.
pub fn de_transcripts<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<u32, Arc<Transcript>>, D::Error> {
    let m = BTreeMap::<String, Arc<Transcript>>::deserialize(d)?;
    m.into_iter()
        .map(|(k, v)| k.trim().parse::<u32>().map(|k| (k, v)).map_err(|_| serde::de::Error::custom(format!("transcript audio track `{k}` isn't a number"))))
        .collect()
}

/// After loading, every caption track has an id of its own in its comp and
/// new ids are allocated past them: a file that leaves ids out (they default to 0) or was made
/// by a script could otherwise give two tracks one id (one plan, one set of layers for both).
/// The first track keeps a shared id (its captions and caption lane stay with it).
pub fn fix_track_ids(p: &mut crate::Project) {
    let max = p.comps().flat_map(|(_, c)| c.captions.iter().flat_map(|x| x.tracks.iter().map(|t| t.id))).max();
    if let Some(m) = max {
        p.next_id = p.next_id.max(m.saturating_add(1));
    }
    let ids: Vec<crate::ItemId> = p
        .comps()
        .filter(|(_, c)| c.captions.as_ref().is_some_and(|x| x.tracks.iter().map(|t| t.id).collect::<BTreeSet<u64>>().len() < x.tracks.len()))
        .map(|(id, _)| *id)
        .collect();
    for cid in ids {
        let mut next = p.next_id;
        if let Some(caps) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()) {
            let mut seen: BTreeSet<u64> = BTreeSet::new();
            for t in caps.tracks.iter_mut() {
                if !seen.insert(t.id) {
                    t.id = next;
                    next += 1;
                    seen.insert(t.id);
                }
            }
        }
        p.next_id = next;
    }
}

/// Whether footage `new` is other content than `old`: another file (Replace
/// Footage) or another length (a reload; both drop its transcripts), so a translation of it is
/// stale. A relinked file (moved, its transcripts kept as they were) isn't.
pub fn other_content(old: &crate::Footage, new: &crate::Footage) -> bool {
    let kept = !old.transcripts.is_empty()
        && old.transcripts.len() == new.transcripts.len()
        && old.transcripts.iter().zip(&new.transcripts).all(|((ka, a), (kb, b))| ka == kb && Arc::ptr_eq(a, b));
    (old.path != new.path || old.duration != new.duration) && !kept
}

/// Consolidate All Footage points layers of duplicate footage
/// items at the one it keeps; the comp's captions name their words' footage too (tracks'
/// sources, hidden captions, breaks, translations, caption layers' keys), so those keys follow,
/// or the captions of the consolidated clips would be lost. Every place a [`SourceKey`] is
/// stored is reached through its serialised form (`{"footage": {"item", "track"}}`).
pub fn remap_footage_sources(c: &mut crate::Comp, remap: &std::collections::BTreeMap<ItemId, ItemId>) {
    fn walk(v: &mut serde_json::Value, remap: &std::collections::BTreeMap<ItemId, ItemId>) -> bool {
        let mut changed = false;
        match v {
            serde_json::Value::Object(m) => {
                if m.len() == 1
                    && let Some(serde_json::Value::Object(f)) = m.get_mut("footage")
                    && f.contains_key("track")
                    && let Some(to) = f.get("item").and_then(serde_json::Value::as_u64).and_then(|i| remap.get(&ItemId(i)))
                {
                    f.insert("item".into(), serde_json::json!(to.0));
                    return true;
                }
                for x in m.values_mut() {
                    changed |= walk(x, remap);
                }
            }
            serde_json::Value::Array(a) => {
                for x in a {
                    changed |= walk(x, remap);
                }
            }
            _ => {}
        }
        changed
    }
    fn remap_one<T: Serialize + serde::de::DeserializeOwned>(x: &mut T, remap: &std::collections::BTreeMap<ItemId, ItemId>) {
        if let Ok(mut v) = serde_json::to_value(&*x)
            && walk(&mut v, remap)
            && let Ok(y) = serde_json::from_value(v)
        {
            *x = y;
        }
    }
    if remap.is_empty() {
        return;
    }
    if let Some(caps) = c.captions.as_mut() {
        remap_one(caps, remap);
    }
    for l in &mut c.layers {
        if let Some(meta) = l.caption.as_mut() {
            remap_one(meta, remap);
        }
    }
}

/// The footage items of `p` that hold other content than in `before`
/// ([`other_content`]) and that a comp has a translation of.
pub fn stale_translations(before: &crate::Project, p: &crate::Project) -> BTreeSet<ItemId> {
    let translated: BTreeSet<ItemId> = p
        .comps()
        .filter_map(|(_, c)| c.captions.as_ref())
        .flat_map(|c| c.translations.iter())
        .filter_map(|(k, _)| match k {
            SourceKey::Footage { item, .. } => Some(*item),
            SourceKey::Mix => None,
        })
        .collect();
    translated
        .into_iter()
        .filter(|id| match (before.items.get(id).map(|i| &i.kind), p.items.get(id).map(|i| &i.kind)) {
            (Some(crate::ItemKind::Footage(old)), Some(crate::ItemKind::Footage(new))) => other_content(old, new),
            _ => false,
        })
        .collect()
}

/// Every comp's translations of footage `items` go. Whether any went.
pub fn drop_translations(p: &mut crate::Project, items: &BTreeSet<ItemId>) -> bool {
    let of = |k: &SourceKey| matches!(k, SourceKey::Footage { item, .. } if items.contains(item));
    let comps: Vec<ItemId> =
        p.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| x.translations.iter().any(|(k, _)| of(k)))).map(|(id, _)| *id).collect();
    for cid in &comps {
        if let Some(caps) = p.comp_mut(*cid).and_then(|c| c.captions.as_mut()) {
            caps.translations.retain(|(k, _)| !of(k));
        }
    }
    !comps.is_empty()
}

/// Speaker ids still on transcript words (files from earlier versions, or the
/// words `captions.setTranscript` was given) move onto the caption tracks that read them, then
/// the words' ids are cleared. `named_only` (loading): only tracks that list speakers take them
/// (a track without names never showed them as its own).
pub fn move_word_speakers(p: &mut crate::Project, named_only: bool) {
    use crate::{ItemKind, LayerSource};
    type Ids = Vec<(Tick, Tick, u32)>;
    let of = |t: &Transcript| -> Ids { t.words.iter().filter_map(|w| Some((w.start, w.end, w.speaker?))).collect() };
    let mut found: Vec<(SourceKey, Ids)> = vec![];
    for (id, it) in &p.items {
        if let ItemKind::Footage(f) = &it.kind {
            for (k, t) in &f.transcripts {
                let v = of(t);
                if !v.is_empty() {
                    found.push((SourceKey::Footage { item: *id, track: *k }, v));
                }
            }
        }
    }
    let mix_ids = |c: &crate::Comp| c.captions.as_ref().and_then(|x| x.mix.as_deref()).is_some_and(|m| m.words.iter().any(|w| w.speaker.is_some()));
    let comps: Vec<crate::ItemId> =
        p.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty()) && (!found.is_empty() || mix_ids(c))).map(|(id, _)| *id).collect();
    for cid in comps {
        // The footage the comp plays: its clips' and those of its nested precomp layers.
        let Some(comp) = p.comp(cid) else { continue };
        let nested = comp.captions.as_ref().map(|c| c.nested.clone()).unwrap_or_default();
        let mut items: BTreeSet<crate::ItemId> = BTreeSet::new();
        for l in &comp.layers {
            match &l.source {
                LayerSource::Footage { item } => {
                    items.insert(*item);
                }
                LayerSource::Comp { item } if nested.contains(&l.id) => {
                    if let Some(inner) = p.comp(*item) {
                        items.extend(inner.layers.iter().filter_map(|x| match &x.source {
                            LayerSource::Footage { item } => Some(*item),
                            _ => None,
                        }));
                    }
                }
                _ => {}
            }
        }
        let mut mine: Vec<(SourceKey, Ids)> =
            found.iter().filter(|(k, _)| matches!(k, SourceKey::Footage { item, .. } if items.contains(item))).cloned().collect();
        if let Some(mix) = comp.captions.as_ref().and_then(|c| c.mix.as_deref()) {
            let v = of(mix);
            if !v.is_empty() {
                mine.push((SourceKey::Mix, v));
            }
        }
        if mine.is_empty() {
            continue;
        }
        let Some(caps) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()) else { continue };
        for t in caps.tracks.iter_mut().filter(|t| t.task == Task::Transcribe && (!named_only || !t.speakers.is_empty())) {
            for (key, v) in &mine {
                if t.sources.is_empty() || t.sources.contains(key) {
                    t.edit_speaker_ids(*key, |m| m.extend(v.iter().map(|&(s, e, id)| (s, (e, id)))));
                }
            }
        }
        if let Some(mix) = caps.mix.as_mut().filter(|m| m.words.iter().any(|w| w.speaker.is_some())) {
            Arc::make_mut(mix).words.iter_mut().for_each(|w| w.speaker = None);
        }
    }
    for (key, _) in &found {
        let SourceKey::Footage { item, track } = key else { continue };
        if let Some(ItemKind::Footage(f)) = p.item_mut(*item).map(|i| &mut i.kind)
            && let Some(t) = f.transcripts.get_mut(track)
        {
            Arc::make_mut(t).words.iter_mut().for_each(|w| w.speaker = None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Consolidate All Footage's item remap reaches the
    /// captions' source keys (here a translation), leaving the comp's own mix alone.
    #[test]
    fn remapped_footage_keeps_its_caption_keys() {
        let mut c = crate::Comp::new(64, 64, effectcraft_time::FrameRate::new(30, 1), Tick::from_seconds_f64(1.0));
        let caps = Captions {
            translations: vec![
                (SourceKey::Footage { item: ItemId(5), track: 1 }, Arc::new(Transcript::default())),
                (SourceKey::Mix, Arc::new(Transcript::default())),
            ],
            ..Default::default()
        };
        c.captions = Some(caps);
        let remap: BTreeMap<ItemId, ItemId> = [(ItemId(5), ItemId(3))].into_iter().collect();
        remap_footage_sources(&mut c, &remap);
        let keys: Vec<SourceKey> = c.captions.as_ref().map(|x| x.translations.iter().map(|(k, _)| *k).collect()).unwrap_or_default();
        assert_eq!(keys, vec![SourceKey::Footage { item: ItemId(3), track: 1 }, SourceKey::Mix]);
    }

    fn t(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    fn tr(words: &[(&str, f64, f64)], covered: (f64, f64)) -> Transcript {
        Transcript {
            words: words.iter().map(|(w, a, b)| Word::new(w, t(*a), t(*b))).collect(),
            covered: vec![(t(covered.0), t(covered.1))],
            ..Default::default()
        }
    }

    /// Another file or another length is other content; a relinked file
    /// that kept its transcripts isn't (its translation stays).
    #[test]
    fn a_relink_is_the_same_content_a_replacement_is_not() {
        let mut old = crate::Footage { path: "/m/a.mp4".into(), duration: t(8.0), ..Default::default() };
        old.transcripts.insert(0, Arc::new(tr(&[("hallo", 0.0, 0.5)], (0.0, 8.0))));
        let moved = crate::Footage { path: "/n/a.mp4".into(), ..old.clone() };
        assert!(!other_content(&old, &moved), "relinked");
        assert!(!other_content(&old, &old.clone()), "unchanged");
        let replaced = crate::Footage { path: "/m/b.mp4".into(), duration: t(8.0), ..Default::default() };
        assert!(other_content(&old, &replaced), "replaced");
        let longer = crate::Footage { duration: t(9.0), transcripts: Default::default(), ..old.clone() };
        assert!(other_content(&old, &longer), "reloaded at another length");
    }

    /// Caption tracks left without ids (or given one id by a script) get ids
    /// of their own on load, and a new track's id doesn't take one of them.
    #[test]
    fn caption_tracks_get_ids_of_their_own_on_load() {
        let mut p = crate::Project::default();
        let comp = crate::Comp::new(1920, 1080, effectcraft_time::FrameRate::FPS_30, t(10.0));
        let id = p.add_item("Seq", Default::default(), None, crate::ItemKind::Comp(Arc::new(comp)));
        let mut v: serde_json::Value = serde_json::from_str(&p.to_json()).unwrap();
        fn comps(v: &mut serde_json::Value, f: &mut dyn FnMut(&mut serde_json::Map<String, serde_json::Value>)) {
            match v {
                serde_json::Value::Object(m) if m.contains_key("layers") => f(m),
                serde_json::Value::Object(m) => m.values_mut().for_each(|x| comps(x, f)),
                serde_json::Value::Array(a) => a.iter_mut().for_each(|x| comps(x, f)),
                _ => {}
            }
        }
        comps(&mut v, &mut |m| {
            m.insert("captions".into(), serde_json::json!({"tracks": [{"mode": "short"}, {"mode": "long"}, {"id": 500, "mode": "long"}]}));
        });
        // A script that set `next_id` low.
        v["next_id"] = serde_json::json!(2);
        let mut q = crate::Project::from_json(&v.to_string()).unwrap();
        let ids: Vec<u64> = q.comp(id).unwrap().captions.as_ref().unwrap().tracks.iter().map(|t| t.id).collect();
        assert_eq!(ids[0], 0, "the first keeps its id");
        assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 3, "{ids:?}");
        let fresh = q.alloc();
        assert!(!ids.contains(&fresh) && fresh > 500, "{fresh} {ids:?}");
    }

    /// A project with a transcript saves and opens again. Footage sits in an
    /// internally tagged enum, whose buffered map keys are strings, so the numeric audio-track
    /// keys failed to read back: saving refused ("can't be saved") and auto-saves (unchecked)
    /// wrote files that couldn't be opened.
    #[test]
    fn a_project_with_transcripts_saves_and_opens() {
        let mut p = crate::Project::default();
        let mut f = crate::Footage { path: "/m/talk.mp4".into(), ..Default::default() };
        f.transcripts.insert(0, Arc::new(tr(&[("hello", 0.0, 0.5)], (0.0, 1.0))));
        f.transcripts.insert(3, Arc::new(tr(&[("hi", 1.0, 1.5)], (0.0, 2.0))));
        let id = p.add_item("Talk", Default::default(), None, crate::ItemKind::Footage(f));
        let text = p.to_file_json().unwrap();
        assert!(text.contains(r#""3": {"#), "keys stay strings in the file");
        let q = crate::Project::from_json(&text).unwrap();
        let Some(crate::ItemKind::Footage(g)) = q.item(id).map(|i| &i.kind) else { panic!("footage") };
        assert_eq!(g.transcripts.keys().copied().collect::<Vec<_>>(), [0, 3]);
        assert_eq!(g.transcripts[&3].words[0].text, "hi");
        assert!(crate::Project::from_json(&p.to_json_compact()).is_ok(), "auto-save text");
        assert!(crate::Project::from_json(&text.replace(r#""3": {"#, r#""x": {"#)).is_err());
    }

    /// A project whose captions and Edit-mode layout leave fields out (written by
    /// hand or by a script) loads with the defaults instead of failing to open.
    #[test]
    fn partial_captions_and_edit_layouts_load() {
        let mut p = crate::Project::default();
        let mut comp = crate::Comp::new(1920, 1080, effectcraft_time::FrameRate::FPS_30, t(10.0));
        let mut l = crate::build::layer(&mut p, &comp, "Clip", crate::LayerSource::Text, (1920, 1080), None);
        l.clip = Some(crate::edit_sequence::ClipMeta {
            fade_in: Some(crate::edit_sequence::Fade { len: t(1.0), curve: Default::default(), video: true, audio: true }),
            ..Default::default()
        });
        comp.layers.push(l);
        let id = p.add_item("Seq", Default::default(), None, crate::ItemKind::Comp(Arc::new(comp)));
        let mut v: serde_json::Value = serde_json::from_str(&p.to_json()).unwrap();
        fn comps(v: &mut serde_json::Value, f: &mut dyn FnMut(&mut serde_json::Map<String, serde_json::Value>)) {
            match v {
                serde_json::Value::Object(m) if m.contains_key("layers") => f(m),
                serde_json::Value::Object(m) => m.values_mut().for_each(|x| comps(x, f)),
                serde_json::Value::Array(a) => a.iter_mut().for_each(|x| comps(x, f)),
                _ => {}
            }
        }
        comps(&mut v, &mut |m| {
            m.insert("edit".into(), serde_json::json!({"video_tracks": [{"off": true}]}));
            m.insert("captions".into(), serde_json::json!({"tracks": [{"mode": "short"}]}));
            if let Some(f) = m["layers"][0]["clip"]["fade_in"].as_object_mut() {
                f.remove("len");
            }
        });
        let q = crate::Project::from_json(&v.to_string()).unwrap();
        let c = q.comp(id).unwrap();
        let e = c.edit.as_ref().unwrap();
        assert!(e.video_tracks[0].off && e.video_tracks[0].name.is_empty());
        assert_eq!(e.audio_tracks.len(), 2, "missing lists are the defaults");
        assert!(e.auto_crossfade);
        let track = &c.captions.as_ref().unwrap().tracks[0];
        assert_eq!((track.id, track.name.as_str(), track.mode), (0, "", Mode::Short));
        assert_eq!(c.layers[0].clip.as_ref().unwrap().fade_in.unwrap().len, Tick::ZERO);
        let empty = crate::Project::from_json(&v.to_string().replace(r#"{"tracks":[{"mode":"short"}]}"#, "{}")).unwrap();
        assert!(empty.comp(id).unwrap().captions.as_ref().unwrap().tracks.is_empty());
    }

    #[test]
    fn ranges_and_coverage() {
        let x = tr(&[("a", 0.0, 0.5), ("b", 1.0, 1.5), ("c", 2.0, 2.5)], (0.0, 3.0));
        assert_eq!(x.range(t(0.5), t(2.0)), 1..2);
        assert_eq!(x.find(t(1.0)), Some(1));
        assert_eq!(x.find(t(1.1)), None);
        assert!(x.covers(t(0.0), t(3.0)));
        assert!(!x.covers(t(0.0), t(3.5)));
        assert_eq!(x.missing(t(2.0), t(5.0)), vec![(t(3.0), t(5.0))]);
    }

    #[test]
    fn merge_replaces_the_covered_spans() {
        let mut x = tr(&[("a", 0.0, 0.5), ("b", 1.0, 1.5)], (0.0, 2.0));
        let y = tr(&[("B", 1.0, 1.4), ("c", 2.5, 3.0)], (0.9, 4.0));
        x.merge(&y);
        let words: Vec<&str> = x.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, vec!["a", "B", "c"]);
        assert_eq!(x.covered, vec![(t(0.0), t(4.0))]);
    }

    /// A recognition of a stretch (Recognise again, Transcribe more) keeps the
    /// speaker of each word that comes back where an old one was (over half of it); a word with no
    /// old word under it, and the words outside the stretch, are as they were.
    #[test]
    fn merge_keeps_the_speakers_of_the_words_that_come_back() {
        let who = |x: &mut Transcript, ids: &[Option<u32>]| x.words.iter_mut().zip(ids).for_each(|(w, s)| w.speaker = *s);
        let mut x = tr(&[("a", 0.0, 0.5), ("b", 1.0, 1.5), ("c", 2.0, 2.5), ("d", 6.0, 6.5)], (0.0, 7.0));
        who(&mut x, &[Some(1), Some(2), Some(2), Some(1)]);
        // Re-recognised over 0.9-3.0: "b" comes back a little later, "c" is gone, "new" is a word
        // nobody said before, and "far" overlaps no old word.
        let y = tr(&[("B", 1.1, 1.6), ("new", 2.2, 2.4), ("far", 2.8, 2.9)], (0.9, 3.0));
        x.merge(&y);
        let got: Vec<(&str, Option<u32>)> = x.words.iter().map(|w| (w.text.as_str(), w.speaker)).collect();
        // ("new" at 2.2-2.4 is 0.2 s from "c" at 2.0-2.5: it overlaps it by all of its own length.)
        assert_eq!(got, vec![("a", Some(1)), ("B", Some(2)), ("new", Some(2)), ("far", None), ("d", Some(1))]);
        // Words with their own speaker already keep it; no old speakers: none.
        let mut z = tr(&[("a", 0.0, 0.5)], (0.0, 1.0));
        let mut w = tr(&[("A", 0.0, 0.5)], (0.0, 1.0));
        w.words[0].speaker = Some(3);
        z.merge(&w);
        assert_eq!(z.words[0].speaker, Some(3));
        let mut p = tr(&[("a", 0.0, 0.5)], (0.0, 1.0));
        p.merge(&tr(&[("A", 0.0, 0.5)], (0.0, 1.0)));
        assert_eq!(p.words[0].speaker, None);
    }

    /// A word takes the id stored at its start, else that of the stored word under
    /// over half of it; edits keep the ids sorted and drop an emptied source.
    #[test]
    fn a_word_finds_its_speaker_at_its_start_or_under_it() {
        let ids = vec![(t(0.0), t(0.5), 1), (t(1.0), t(1.5), 2), (t(2.0), t(2.5), 2)];
        assert_eq!(speaker_in(&ids, t(1.0), t(1.2)), Some(2));
        assert_eq!(speaker_in(&ids, t(0.1), t(0.6)), Some(1), "0.4 of 0.5 s on the first word");
        assert_eq!(speaker_in(&ids, t(0.4), t(1.1)), None, "under half on either");
        assert_eq!(speaker_in(&ids, t(3.0), t(3.5)), None);
        assert_eq!(speaker_in(&[], t(0.0), t(1.0)), None);
        let mut tr = CaptionTrack::new(1, Mode::Long, 1920, 1080);
        let key = SourceKey::Footage { item: ItemId(3), track: 0 };
        tr.edit_speaker_ids(key, |m| {
            m.insert(t(2.0), (t(2.5), 2));
            m.insert(t(0.0), (t(0.5), 1));
        });
        assert_eq!(tr.speaker_ids[0].words.as_slice(), [(t(0.0), t(0.5), 1), (t(2.0), t(2.5), 2)]);
        assert_eq!(tr.speaker_at(key, t(2.0), t(2.4)), Some(2));
        assert_eq!(tr.speaker_at(SourceKey::Mix, t(2.0), t(2.4)), None);
        tr.edit_speaker_ids(key, |m| m.clear());
        assert!(tr.speaker_ids.is_empty());
    }

    /// A recognition with another recipe replacing only part of a transcript
    /// makes it `mixed`, each span keeping its own recipe; one replacing all of it (or the rest of
    /// it) takes its recipe; the same recipe stays.
    #[test]
    fn merging_another_recipe_over_part_is_mixed() {
        let recipe = |mut x: Transcript, engine: &str, lang: &str, h: Option<u64>| {
            (x.engine, x.language, x.vocabulary_hash) = (engine.into(), lang.into(), h);
            x
        };
        let old = recipe(tr(&[("a", 0.0, 0.5), ("b", 5.0, 5.5)], (0.0, 10.0)), "whisper small", "en", Some(1));
        let part = recipe(tr(&[("A", 0.1, 0.5)], (0.0, 2.0)), "whisper large-v3-turbo", "en", Some(1));
        let mut x = old.clone();
        x.merge(&part);
        assert_eq!(x.engine, MIXED);
        assert_eq!(x.recipes_in(t(0.5), t(1.0)), vec![part.recipe()]);
        assert_eq!(x.recipes_in(t(1.0), t(3.0)), vec![part.recipe(), old.recipe()]);
        assert_eq!(x.recipes_in(t(4.0), t(6.0)), vec![old.recipe()]);
        // The same model over part of a mixed one: still mixed, that part's recipe updated.
        let mut y = x.clone();
        y.merge(&recipe(tr(&[], (3.0, 5.0)), "whisper large-v3-turbo", "en", Some(1)));
        assert_eq!(y.engine, MIXED);
        assert_eq!(y.recipes_in(t(4.0), t(4.5)), vec![part.recipe()]);
        // The rest recognised with it too: one recipe again.
        y.merge(&recipe(tr(&[], (2.0, 10.0)), "whisper large-v3-turbo", "en", Some(1)));
        assert_eq!((y.engine.as_str(), y.recipes.len()), ("whisper large-v3-turbo", 0));
        let back: Transcript = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
        assert_eq!(back, x);
        let mut x = old.clone();
        x.merge(&recipe(tr(&[], (0.0, 10.0)), "whisper large-v3-turbo", "de", Some(2)));
        assert_eq!((x.engine.as_str(), x.language.as_str(), x.vocabulary_hash), ("whisper large-v3-turbo", "de", Some(2)));
        // More of the same (Transcribe More), or a transcript from earlier versions (no hash).
        let mut x = old.clone();
        x.merge(&recipe(tr(&[("c", 11.0, 11.5)], (10.0, 12.0)), "whisper small", "en", None));
        assert_eq!((x.engine.as_str(), x.vocabulary_hash), ("whisper small", Some(1)));
        let mut x = recipe(old.clone(), "whisper small", "en", None);
        x.merge(&recipe(tr(&[], (10.0, 12.0)), "whisper small", "en", Some(3)));
        assert_eq!((x.engine.as_str(), x.vocabulary_hash), ("whisper small", Some(3)));
        // Another language over part of it.
        let mut x = old;
        x.merge(&recipe(tr(&[], (0.0, 2.0)), "whisper small", "de", Some(1)));
        assert_eq!(x.engine, MIXED);
    }

    #[test]
    fn serde_defaults_round_trip() {
        let mut c = Captions::default();
        c.tracks.push(CaptionTrack::new(7, Mode::Short, 1080, 1920));
        let s = serde_json::to_string(&c).unwrap_or_default();
        let back: Captions = serde_json::from_str(&s).unwrap_or_default();
        assert_eq!(back, c);
        assert_eq!(back.tracks[0].placement.safe_zone, SafeZone::TikTok);
        // Old files without the optional fields load.
        let minimal: CaptionTrack = serde_json::from_str(r#"{"id": 1, "name": "C"}"#).unwrap_or_else(|_| CaptionTrack::new(0, Mode::Long, 1, 1));
        assert_eq!(minimal.id, 1);
        assert_eq!(minimal.rules, Rules::for_mode(Mode::Long));
        // Tracks saved before the minimum caption length and the pop amounts:
        // no minimum, 103 % pops.
        let old: CaptionTrack = serde_json::from_str(
            r#"{"id": 2, "name": "C", "mode": "short", "rules": {"lines": 1, "wordsMax": 4}, "animation": {"preset": "pop", "inFrames": 5}}"#,
        )
        .unwrap_or_else(|_| CaptionTrack::new(0, Mode::Long, 1, 1));
        assert_eq!(old.id, 2);
        assert_eq!(old.rules.min_frames, 0);
        assert_eq!((old.animation().pop_amount, old.animation().word_pop_amount), (3, 3));
        assert_eq!(Rules::for_mode(Mode::Short).min_frames, 8);
        assert_eq!(Rules::for_mode(Mode::SingleWord).min_frames, 8);
    }
}
