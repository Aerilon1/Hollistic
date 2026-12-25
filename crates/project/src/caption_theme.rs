//! Caption themes: the looks of a caption track.
//!
//! A theme is a complete look (text, fill or gradient, stroke, shadow, glow, the active word,
//! past and future words, emphasis, animation, layout overrides). A track keeps its themes **by
//! value** ([`CaptionTrack::themes`], so a project renders the same on another machine) under
//! stable ids: [`TRACK`] (the track's own look) and [`QUOTE_GRADIENT`] (quoted speech: tall
//! condensed letters, one gradient, each word revealed as it is spoken); later built-ins add
//! `classic`, `subtitle-box` … Which words use which theme: the track's theme
//! ([`CaptionTrack::theme`]), then the track's rules ([`AutoRule`]), then its marks
//! ([`ThemeMark`], later marks winning).
//!
//! Tracks saved before themes (`style`, `animation`, `quote`, `quotes`) are read through
//! [`TrackWire`] and migrated on every deserialisation path (project load, paste, MCP, presets):
//! `style` + `animation` become theme `track`, `quote` becomes theme `quote-gradient`, `quote.auto`
//! the rule "quoted speech → quote-gradient", `QuoteMark {on}` a [`ThemeMark`]. Only the new form
//! is written. The old structs stay as views ([`CaptionTrack::style`], [`CaptionTrack::quote_style`])
//! for the commands and panels that speak them.
//!
//! Every enum here is **append-only** (files name the variants): new kinds go at the end.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};

use crate::LayerId;
use crate::captions::{AnimPreset, Animation, BlockKey, Break, CaptionTrack, Highlight, Mode, Placement, QuoteMark, QuoteStyle, Rules, SourceKey, Style};

/// The id of the track's own look (a migrated track's `style` + `animation`).
pub const TRACK: &str = "track";
/// The id of the quote look (a migrated track's `quote`).
pub const QUOTE_GRADIENT: &str = "quote-gradient";

fn is_false(b: &bool) -> bool {
    !*b
}

/// Letter case of the shown words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Case {
    #[default]
    AsSpoken,
    Upper,
    Lower,
    /// A capital at the start of a caption and after a full stop, `?` or `!`
    /// (display only; for scripts that have case). Append-only.
    Sentence,
}

/// Line alignment inside the caption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Align {
    Left,
    #[default]
    Centre,
    Right,
}

/// The text of a theme.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ThemeText {
    pub font: String,
    pub font_style: String,
    /// Variable font axes (`wght`, `wdth` …).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub variations: Vec<(String, f32)>,
    /// Font size as a fraction of the comp height.
    pub size: f64,
    pub case: Case,
    /// Tracking (1/1000 em).
    pub tracking: f64,
    /// Line spacing as a multiple of the size.
    pub leading: f64,
    pub align: Align,
    /// Quotation marks aren't shown (the look itself says it is a quote).
    #[serde(skip_serializing_if = "is_false")]
    pub hide_quote_marks: bool,
    /// Lower-case letters as small capitals (the font's `smcp` glyphs when
    /// it has them, else capitals scaled down).
    #[serde(skip_serializing_if = "is_false")]
    pub small_caps: bool,
}

impl Default for ThemeText {
    fn default() -> Self {
        let s = Style::default();
        ThemeText {
            font: s.font,
            font_style: s.font_style,
            variations: vec![],
            size: s.size,
            case: Case::AsSpoken,
            tracking: s.tracking,
            leading: s.leading,
            align: Align::Centre,
            hide_quote_marks: false,
            small_caps: false,
        }
    }
}

/// What a gradient is framed on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GradientSpan {
    /// The whole caption's text box (it holds still while words come in).
    #[default]
    Page,
    Line,
    Word,
}

/// The letters' fill.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Fill {
    Solid([f32; 4]),
    /// Stops are (position 0–1, colour); `angle` in degrees (0 = left to right).
    Gradient {
        stops: Vec<(f64, [f32; 4])>,
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        span: GradientSpan,
    },
}

impl Default for Fill {
    fn default() -> Self {
        Fill::Solid([1.0, 1.0, 1.0, 1.0])
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Stroke {
    pub colour: [f32; 4],
    /// Width as a fraction of the comp height (0 = none).
    pub width: f64,
    /// Drawn over the fill instead of under it.
    pub over: bool,
}

impl Default for Stroke {
    fn default() -> Self {
        Stroke { colour: [0.0, 0.0, 0.0, 1.0], width: Style::default().stroke_width, over: false }
    }
}

/// A Drop Shadow layer style, sized to the text when it is added.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Shadow {
    pub on: bool,
    pub colour: [f32; 4],
    /// Percent.
    pub opacity: f64,
    /// Degrees.
    pub angle: f64,
    /// As a fraction of the font size.
    pub distance: f64,
    /// Blur size as a fraction of the font size.
    pub softness: f64,
}

impl Default for Shadow {
    fn default() -> Self {
        Shadow { on: true, colour: [0.0, 0.0, 0.0, 1.0], opacity: 55.0, angle: 120.0, distance: 0.05, softness: 0.12 }
    }
}

/// An outer glow (not drawn yet).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Glow {
    pub on: bool,
    pub colour: [f32; 4],
    /// As a fraction of the font size.
    pub size: f64,
    /// Percent.
    pub opacity: f64,
}

impl Default for Glow {
    fn default() -> Self {
        Glow { on: false, colour: [1.0, 1.0, 1.0, 1.0], size: 0.3, opacity: 75.0 }
    }
}

/// What a background box covers. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BoxKind {
    #[default]
    None,
    /// One box per line (the subtitle look).
    Lines,
    /// One box round the whole caption.
    Block,
    /// A pill behind the spoken word only.
    Word,
}

impl BoxKind {
    pub const ALL: [BoxKind; 4] = [BoxKind::None, BoxKind::Lines, BoxKind::Block, BoxKind::Word];

    /// Its name in commands and files.
    pub fn id(self) -> &'static str {
        match self {
            BoxKind::None => "none",
            BoxKind::Lines => "lines",
            BoxKind::Block => "block",
            BoxKind::Word => "word",
        }
    }

    pub fn from_id(s: &str) -> Option<BoxKind> {
        BoxKind::ALL.into_iter().find(|k| k.id() == s)
    }
}

/// A box behind the text (drawn by the layer's caption box style). Sizes are
/// fractions of the font size; the box follows the letters as they animate. Its shape (padding,
/// radius, offset) also shapes the active word's Box / Underline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Background {
    pub kind: BoxKind,
    pub colour: [f32; 4],
    /// Percent.
    pub opacity: f64,
    /// Space round the letters, as a fraction of the font size.
    pub padding: f64,
    /// Corner radius, as a fraction of the font size.
    pub radius: f64,
    /// Moves the box (x, y), as fractions of the font size.
    pub offset: [f64; 2],
}

impl Default for Background {
    fn default() -> Self {
        Background { kind: BoxKind::None, colour: [0.0, 0.0, 0.0, 1.0], opacity: 60.0, padding: 0.2, radius: 0.15, offset: [0.0, 0.0] }
    }
}

impl Background {
    pub fn is_default(&self) -> bool {
        *self == Background::default()
    }
    /// The padding a line's width grows by on each side (boxes round lines or the block; a word
    /// pill doesn't change what fits).
    pub fn line_padding(&self) -> f64 {
        match self.kind {
            BoxKind::Lines | BoxKind::Block => self.padding.max(0.0),
            BoxKind::None | BoxKind::Word => 0.0,
        }
    }
}

/// How the spoken word stands out. Append-only (a later step adds Glow / Bounce / Shake / Box /
/// Underline).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ActiveKind {
    #[default]
    None,
    /// The spoken word in the active colour, later words dimmed.
    Colour,
    /// The fill sweeps through each word as it is spoken.
    Karaoke,
    /// The spoken word scales up.
    Supersize,
    /// The spoken word glows (a stroke in the active colour around it).
    Glow,
    /// The spoken word bounces (a motion alone: [`Motion::Bounce`]).
    Bounce,
    /// The spoken word shakes (a motion alone: [`Motion::Shake`]).
    Shake,
    /// A pill behind the spoken word, in the active colour (drawn by the layer's
    /// caption box style, shaped by the theme's [`Background`]).
    Box,
    /// A bar under the spoken word, in the active colour (the caption box style).
    Underline,
}

impl ActiveKind {
    pub fn from_highlight(h: Highlight) -> ActiveKind {
        match h {
            Highlight::None => ActiveKind::None,
            Highlight::Colour => ActiveKind::Colour,
            Highlight::Karaoke => ActiveKind::Karaoke,
            Highlight::Supersize => ActiveKind::Supersize,
            Highlight::Glow => ActiveKind::Glow,
            Highlight::Bounce => ActiveKind::Bounce,
            Highlight::Shake => ActiveKind::Shake,
            Highlight::Box => ActiveKind::Box,
            Highlight::Underline => ActiveKind::Underline,
        }
    }
    /// The track-style highlight showing this kind (every kind has its name).
    pub fn highlight(self) -> Highlight {
        match self {
            ActiveKind::None => Highlight::None,
            ActiveKind::Colour => Highlight::Colour,
            ActiveKind::Karaoke => Highlight::Karaoke,
            ActiveKind::Supersize => Highlight::Supersize,
            // Named in the old view too (an earlier version showed them as None).
            ActiveKind::Glow => Highlight::Glow,
            ActiveKind::Bounce => Highlight::Bounce,
            ActiveKind::Shake => Highlight::Shake,
            ActiveKind::Box => Highlight::Box,
            ActiveKind::Underline => Highlight::Underline,
        }
    }

    /// Every kind, in file order. Box and Underline.
    pub const ALL: [ActiveKind; 9] = [
        ActiveKind::None,
        ActiveKind::Colour,
        ActiveKind::Karaoke,
        ActiveKind::Supersize,
        ActiveKind::Glow,
        ActiveKind::Bounce,
        ActiveKind::Shake,
        ActiveKind::Box,
        ActiveKind::Underline,
    ];

    /// Its name in commands.
    pub fn id(self) -> &'static str {
        match self {
            ActiveKind::None => "none",
            ActiveKind::Colour => "colour",
            ActiveKind::Karaoke => "karaoke",
            ActiveKind::Supersize => "supersize",
            ActiveKind::Glow => "glow",
            ActiveKind::Bounce => "bounce",
            ActiveKind::Shake => "shake",
            ActiveKind::Box => "box",
            ActiveKind::Underline => "underline",
        }
    }

    /// A kind by its name (`color` too).
    pub fn from_id(s: &str) -> Option<ActiveKind> {
        if s == "color" {
            return Some(ActiveKind::Colour);
        }
        ActiveKind::ALL.into_iter().find(|k| k.id() == s)
    }
}

/// How the spoken word moves (on top of its look). Append-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Motion {
    /// Hops up and down.
    Bounce,
    /// Jitters in place.
    Shake,
}

impl Motion {
    pub const ALL: [Motion; 2] = [Motion::Bounce, Motion::Shake];

    pub fn id(self) -> &'static str {
        match self {
            Motion::Bounce => "bounce",
            Motion::Shake => "shake",
        }
    }

    pub fn from_id(s: &str) -> Option<Motion> {
        Motion::ALL.into_iter().find(|m| m.id() == s)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ActiveWord {
    pub kind: ActiveKind,
    pub colour: [f32; 4],
    /// Supersize scale, percent.
    pub scale: f64,
    /// A motion on top of the look (one look combines with one motion).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion: Option<Motion>,
    /// Supersize also paints the spoken word in `colour` (the Punch
    /// theme's "yellow active word, supersize"). Off: the word only grows, as before.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub tint: bool,
}

impl Default for ActiveWord {
    fn default() -> Self {
        let s = Style::default();
        ActiveWord { kind: ActiveKind::None, colour: s.active, scale: 115.0, motion: None, tint: false }
    }
}

impl ActiveWord {
    /// The look that renders (Bounce / Shake are motions, no look).
    /// Nor do Box / Underline: the caption box style draws them, no animator.
    pub fn look(&self) -> ActiveKind {
        match self.kind {
            ActiveKind::Bounce | ActiveKind::Shake | ActiveKind::Box | ActiveKind::Underline => ActiveKind::None,
            k => k,
        }
    }

    /// The motion that renders: the `motion` field, else the kind's own.
    pub fn motion(&self) -> Option<Motion> {
        self.motion.or(match self.kind {
            ActiveKind::Bounce => Some(Motion::Bounce),
            ActiveKind::Shake => Some(Motion::Shake),
            _ => None,
        })
    }
}

/// Words already spoken (past) or still to come (future).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WordLook {
    /// 0–1.
    pub opacity: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colour: Option<[f32; 4]>,
}

impl Default for WordLook {
    fn default() -> Self {
        WordLook { opacity: 1.0, colour: None }
    }
}

/// The look of emphasised words (manual emphasis, E6; not drawn yet).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Emphasis {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colour: Option<[f32; 4]>,
    /// Percent.
    pub scale: f64,
    /// A font style (`Bold`, `Black` …).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<String>,
    /// A box behind emphasised words (not drawn yet: emphasis isn't drawn).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<Background>,
}

impl Default for Emphasis {
    fn default() -> Self {
        Emphasis { colour: None, scale: 100.0, weight: None, background: None }
    }
}

/// Each word fading in and rising into place as it is spoken (the quote look). A theme with a
/// reveal shows a passage whole: sentence pages, no block in-animation, no active word.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Reveal {
    /// How far each word rises, as a fraction of the font size.
    pub rise: f64,
    /// How long each word takes (frames).
    pub frames: u8,
}

impl Default for Reveal {
    fn default() -> Self {
        let q = QuoteStyle::default();
        Reveal { rise: q.rise, frames: q.reveal_frames }
    }
}

/// How a theme's captions come and go, and what they do while they're up.
/// `page_in` / `page_out` are what renders; `page.preset` / `in_frames` / `out_frames` are their
/// old view (kept in step by [`ThemeAnimation::set_page`] / [`ThemeAnimation::apply_legacy`] /
/// [`ThemeAnimation::set_in_out`]); `page`'s word pop and Pop amount are still read from it.
/// Themes saved without `pageIn` / `pageOut` get them from `page` ([`PageAnim::pair`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", from = "AnimationWire")]
pub struct ThemeAnimation {
    /// How a caption comes and goes (the old one-preset view; word pop and Pop amount).
    pub page: Animation,
    /// How a page comes in.
    pub page_in: PageAnim,
    /// How a page goes.
    pub page_out: PageAnim,
    /// The look of words already spoken.
    #[serde(skip_serializing_if = "PastWords::is_keep")]
    pub past: PastWords,
    /// A loop while a page is up.
    #[serde(skip_serializing_if = "Idle::is_off")]
    pub idle: Idle,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reveal: Option<Reveal>,
    /// How each word comes in as it is spoken. `None`: the theme's reveal (a
    /// rise, words not drawn before they are spoken) or, on a single-word track, the old word pop
    /// ([`ThemeAnimation::effective_word_in`], [`ThemeAnimation::word_pop`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub word_in: Option<WordIn>,
    /// Characters animated in time with the words.
    #[serde(skip_serializing_if = "CharAnim::is_none")]
    pub character: CharAnim,
    /// How a page gives way to the next one in continuous speech (Cut: it just
    /// goes, as before).
    #[serde(skip_serializing_if = "Transition::is_default")]
    pub transition: Transition,
}

impl Default for ThemeAnimation {
    fn default() -> Self {
        ThemeAnimation::from_page(Animation::default())
    }
}

/// [`ThemeAnimation`] as files hold it (old ones have no `pageIn` / `pageOut`).
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct AnimationWire {
    page: Animation,
    page_in: Option<PageAnim>,
    page_out: Option<PageAnim>,
    past: PastWords,
    idle: Idle,
    reveal: Option<Reveal>,
    word_in: Option<WordIn>,
    character: CharAnim,
    transition: Transition,
}

impl From<AnimationWire> for ThemeAnimation {
    fn from(w: AnimationWire) -> Self {
        let (i, o) = PageAnim::pair(&w.page);
        ThemeAnimation {
            page: w.page,
            page_in: w.page_in.unwrap_or(i),
            page_out: w.page_out.unwrap_or(o),
            past: w.past,
            idle: w.idle,
            reveal: w.reveal,
            word_in: w.word_in,
            character: w.character,
            transition: w.transition,
        }
    }
}

impl ThemeAnimation {
    /// A theme animation from the old one-preset `page` (its In / Out pair, no past look, no idle).
    pub fn from_page(page: Animation) -> ThemeAnimation {
        let (page_in, page_out) = PageAnim::pair(&page);
        ThemeAnimation {
            page,
            page_in,
            page_out,
            past: PastWords::default(),
            idle: Idle::default(),
            reveal: None,
            word_in: None,
            character: CharAnim::default(),
            transition: Transition::default(),
        }
    }

    /// Everything but the reveal (what [`CaptionTrack::edit_theme_animation`] shares between themes).
    /// The Word In and the character animation aren't shared either: they are the
    /// theme's own look of its words (a quote theme's Word In is its reveal).
    pub fn same_motion(&self, o: &ThemeAnimation) -> bool {
        // The transition is shared like the page In / Out it replaces.
        self.page == o.page
            && self.page_in == o.page_in
            && self.page_out == o.page_out
            && self.past == o.past
            && self.idle == o.idle
            && self.transition == o.transition
    }

    /// Copy everything but the reveal (the Word In, the character animation) from `o`.
    pub fn take_motion(&mut self, o: &ThemeAnimation) {
        *self = ThemeAnimation { reveal: self.reveal, word_in: self.word_in, character: self.character, ..o.clone() };
    }

    /// The Word In a multi-word page renders: the theme's own, else its reveal's
    /// (the migrated quote reveal: each word rises `rise` font sizes into place over `frames`,
    /// words not drawn before they are spoken), else none.
    pub fn effective_word_in(&self) -> WordIn {
        if let Some(w) = self.word_in {
            return w;
        }
        match self.reveal {
            Some(r) => WordIn { kind: WordKind::Rise, frames: r.frames, ease: Ease::Out, amount: r.rise, future: FutureWords::Hidden },
            None => WordIn::default(),
        }
    }

    /// The pop a single-word track's words get, `(frames, overshoot %)`: the
    /// theme's Word In Pop, else the old word pop (3 frames).
    pub fn word_pop(&self) -> Option<(u8, u8)> {
        match self.word_in {
            Some(w) => (w.kind == WordKind::Pop).then(|| (w.frames, w.amount.clamp(0.0, 30.0).round() as u8)),
            None => self.page.word_pop.then_some((3, self.page.word_pop_amount)),
        }
    }

    /// Replace the old view wholesale: In and Out become its pair (a mode change, the old presets).
    pub fn set_page(&mut self, page: Animation) {
        (self.page_in, self.page_out) = PageAnim::pair(&page);
        self.page = page;
    }

    /// The old view edited field by field: a new preset sets the pair, new frames only the side
    /// they name (an In of a newer kind keeps its kind and ease).
    pub fn apply_legacy(&mut self, page: Animation) {
        let old = self.page;
        if page.preset != old.preset {
            (self.page_in, self.page_out) = PageAnim::pair(&page);
        } else {
            if page.in_frames != old.in_frames {
                self.page_in.frames = page.in_frames;
            }
            if page.out_frames != old.out_frames {
                self.page_out.frames = page.out_frames;
            }
        }
        self.page = page;
    }

    /// Set In and / or Out; the old view follows (its preset names In's kind when it has one).
    pub fn set_in_out(&mut self, page_in: Option<PageAnim>, page_out: Option<PageAnim>) {
        if let Some(i) = page_in {
            self.page_in = i;
        }
        if let Some(o) = page_out {
            self.page_out = o;
        }
        self.page.in_frames = self.page_in.frames;
        self.page.out_frames = self.page_out.frames;
        self.page.preset = match (self.page_in.kind, self.page_out.kind) {
            (PageKind::Cut, PageKind::Cut) => AnimPreset::Cut,
            (PageKind::Fade, _) => AnimPreset::Fade,
            (PageKind::Pop, _) => AnimPreset::Pop,
            (PageKind::SlideUp, _) => AnimPreset::SlideUp,
            _ => self.page.preset,
        };
    }
}

/// How a page comes in or goes. Append-only (files name the variants).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PageKind {
    Cut,
    #[default]
    Fade,
    /// Scale 90 → overshoot → 100 % (Out: back down, fading).
    Pop,
    ScaleIn,
    SlideUp,
    SlideDown,
    SlideLeft,
    SlideRight,
    /// Characters sharpen and appear left to right.
    BlurIn,
    /// Falls from above into place.
    DropIn,
    /// Drops in and bounces once.
    Bounce,
    /// Characters appear left to right, soft-edged.
    Wipe,
    /// Letters close in from wide spacing.
    TrackingIn,
    /// Characters appear one at a time (Out: they go from the end, as when deleting).
    Typewriter,
    /// Words appear as they are spoken.
    Build,
    /// Out only: each word leaves in order over the out duration.
    WordsOut,
}

impl PageKind {
    /// Every kind, in menu order.
    pub const ALL: [PageKind; 16] = [
        PageKind::Cut,
        PageKind::Fade,
        PageKind::Pop,
        PageKind::ScaleIn,
        PageKind::SlideUp,
        PageKind::SlideDown,
        PageKind::SlideLeft,
        PageKind::SlideRight,
        PageKind::BlurIn,
        PageKind::DropIn,
        PageKind::Bounce,
        PageKind::Wipe,
        PageKind::TrackingIn,
        PageKind::Typewriter,
        PageKind::Build,
        PageKind::WordsOut,
    ];

    /// Its id in commands and files.
    pub fn id(self) -> &'static str {
        match self {
            PageKind::Cut => "cut",
            PageKind::Fade => "fade",
            PageKind::Pop => "pop",
            PageKind::ScaleIn => "scaleIn",
            PageKind::SlideUp => "slideUp",
            PageKind::SlideDown => "slideDown",
            PageKind::SlideLeft => "slideLeft",
            PageKind::SlideRight => "slideRight",
            PageKind::BlurIn => "blurIn",
            PageKind::DropIn => "dropIn",
            PageKind::Bounce => "bounce",
            PageKind::Wipe => "wipe",
            PageKind::TrackingIn => "trackingIn",
            PageKind::Typewriter => "typewriter",
            PageKind::Build => "build",
            PageKind::WordsOut => "wordsOut",
        }
    }

    pub fn from_id(s: &str) -> Option<PageKind> {
        match s {
            "none" => Some(PageKind::Cut),
            "slide" => Some(PageKind::SlideUp),
            _ => PageKind::ALL.into_iter().find(|k| k.id() == s),
        }
    }
}

/// The timing curve of a page's motion (append-only). Opacity ramps stay linear.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Ease {
    Linear,
    /// Fast off the mark, settling into place.
    #[default]
    Out,
    /// Slow at both ends.
    InOut,
    /// Overshoots and settles back.
    Back,
    /// Starts gently (the old Slide Up's curve).
    In,
}

impl Ease {
    pub const ALL: [Ease; 5] = [Ease::Linear, Ease::Out, Ease::InOut, Ease::Back, Ease::In];

    pub fn id(self) -> &'static str {
        match self {
            Ease::Linear => "linear",
            Ease::Out => "out",
            Ease::InOut => "inOut",
            Ease::Back => "back",
            Ease::In => "in",
        }
    }

    pub fn from_id(s: &str) -> Option<Ease> {
        Ease::ALL.into_iter().find(|e| e.id() == s)
    }
}

/// One direction of a page's animation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PageAnim {
    pub kind: PageKind,
    /// Its length (frames; capped at a third of the page when it renders).
    pub frames: u8,
    pub ease: Ease,
}

impl Default for PageAnim {
    fn default() -> Self {
        PageAnim { kind: PageKind::Fade, frames: 3, ease: Ease::Linear }
    }
}

impl PageAnim {
    /// The In / Out pair an old one-preset animation rendered as: Fade → Fade / Fade, Pop → Pop /
    /// Fade, Slide Up → Slide Up (eased in) / Fade, Cut → Cut / Cut; the same frames.
    pub fn pair(a: &Animation) -> (PageAnim, PageAnim) {
        let (i, ie, o) = match a.preset {
            AnimPreset::Cut => (PageKind::Cut, Ease::Linear, PageKind::Cut),
            AnimPreset::Fade => (PageKind::Fade, Ease::Linear, PageKind::Fade),
            AnimPreset::Pop => (PageKind::Pop, Ease::Linear, PageKind::Fade),
            AnimPreset::SlideUp => (PageKind::SlideUp, Ease::In, PageKind::Fade),
        };
        (PageAnim { kind: i, frames: a.in_frames, ease: ie }, PageAnim { kind: o, frames: a.out_frames, ease: Ease::Linear })
    }
}

/// How one page gives way to the next when speech continues (append-only; files
/// name the variants).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TransitionKind {
    /// The page goes and the next comes (today).
    #[default]
    Cut,
    /// The old page fades out as the new one fades in.
    Crossfade,
    /// The old page rises out as the new one rises in.
    PushUp,
    /// Both slide to the left.
    Slide,
    /// The old page grows and fades away; the new one grows into place.
    ScaleThrough,
    /// The old page blurs out; the new one comes into focus.
    BlurThrough,
    /// The old page's words fly out one by one as the new page's fly in.
    Flow,
}

impl TransitionKind {
    pub const ALL: [TransitionKind; 7] = [
        TransitionKind::Cut,
        TransitionKind::Crossfade,
        TransitionKind::PushUp,
        TransitionKind::Slide,
        TransitionKind::ScaleThrough,
        TransitionKind::BlurThrough,
        TransitionKind::Flow,
    ];

    pub fn id(self) -> &'static str {
        match self {
            TransitionKind::Cut => "cut",
            TransitionKind::Crossfade => "crossfade",
            TransitionKind::PushUp => "pushUp",
            TransitionKind::Slide => "slide",
            TransitionKind::ScaleThrough => "scaleThrough",
            TransitionKind::BlurThrough => "blurThrough",
            TransitionKind::Flow => "flow",
        }
    }

    pub fn from_id(s: &str) -> Option<TransitionKind> {
        match s {
            "none" => Some(TransitionKind::Cut),
            _ => TransitionKind::ALL.into_iter().find(|k| k.id() == s),
        }
    }
}

/// A theme's page-to-page transition: pages that follow each other in continuous
/// speech overlap by `frames` (capped at a third of either page), and the old page's Out and the
/// new page's In are replaced by the kind's matched pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Transition {
    pub kind: TransitionKind,
    /// How long the pages overlap (frames).
    pub frames: u8,
    /// The timing curve of its motion (opacity ramps stay linear).
    pub ease: Ease,
}

impl Default for Transition {
    fn default() -> Self {
        Transition { kind: TransitionKind::Cut, frames: 6, ease: Ease::Out }
    }
}

impl Transition {
    pub fn is_default(&self) -> bool {
        *self == Transition::default()
    }

    /// Whether pages overlap and are animated as a pair.
    pub fn is_on(&self) -> bool {
        self.kind != TransitionKind::Cut && self.frames > 0
    }
}

/// What happens to words once they've been spoken (append-only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PastKind {
    #[default]
    Keep,
    /// Opacity `amount` %.
    Dim,
    /// Scale `amount` %.
    Shrink,
    /// Gone (over `frames`).
    Fade,
    /// Filled with `colour`.
    Colour,
}

impl PastKind {
    pub const ALL: [PastKind; 5] = [PastKind::Keep, PastKind::Dim, PastKind::Shrink, PastKind::Fade, PastKind::Colour];

    pub fn id(self) -> &'static str {
        match self {
            PastKind::Keep => "keep",
            PastKind::Dim => "dim",
            PastKind::Shrink => "shrink",
            PastKind::Fade => "fade",
            PastKind::Colour => "colour",
        }
    }

    pub fn from_id(s: &str) -> Option<PastKind> {
        match s {
            "color" => Some(PastKind::Colour),
            _ => PastKind::ALL.into_iter().find(|k| k.id() == s),
        }
    }
}

/// The look of words already spoken.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PastWords {
    pub kind: PastKind,
    /// Dim: opacity %; Shrink: scale %.
    pub amount: f64,
    /// Colour: the fill (grey when unset).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colour: Option<[f32; 4]>,
    /// How long a word takes to get there (0: at once).
    pub frames: u8,
}

impl Default for PastWords {
    fn default() -> Self {
        PastWords { kind: PastKind::Keep, amount: 50.0, colour: None, frames: 0 }
    }
}

impl PastWords {
    pub fn is_keep(&self) -> bool {
        *self == PastWords::default()
    }
}

/// A loop while a page is up (append-only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum IdleKind {
    #[default]
    Off,
    /// Words drift up and down by `amount` % of the font size.
    Float,
    /// Words rock by `amount` degrees.
    Wiggle,
    /// Words breathe by `amount` % of their size.
    Pulse,
}

impl IdleKind {
    pub const ALL: [IdleKind; 4] = [IdleKind::Off, IdleKind::Float, IdleKind::Wiggle, IdleKind::Pulse];

    pub fn id(self) -> &'static str {
        match self {
            IdleKind::Off => "off",
            IdleKind::Float => "float",
            IdleKind::Wiggle => "wiggle",
            IdleKind::Pulse => "pulse",
        }
    }

    pub fn from_id(s: &str) -> Option<IdleKind> {
        IdleKind::ALL.into_iter().find(|k| k.id() == s)
    }
}

/// The idle loop.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Idle {
    pub kind: IdleKind,
    /// Float: % of the font size; Wiggle: degrees; Pulse: % of the size.
    pub amount: f64,
    /// Wiggles per second.
    pub speed: f64,
}

impl Default for Idle {
    fn default() -> Self {
        Idle { kind: IdleKind::Off, amount: 5.0, speed: 1.0 }
    }
}

impl Idle {
    pub fn is_off(&self) -> bool {
        *self == Idle::default()
    }
}

/// How a word comes in as it is spoken. Append-only (files name the variants).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WordKind {
    #[default]
    None,
    Fade,
    /// Pops in through an overshoot (`amount`: the overshoot, percent over 100, 0–30).
    Pop,
    /// Rises into place (`amount`: how far, in font sizes; the quote reveal).
    Rise,
    /// Falls into place (`amount`: font sizes).
    Drop,
    /// Slides in from the right (`amount`: font sizes).
    Slide,
    /// Comes into focus (`amount`: the blur, in font sizes).
    Blur,
    /// Grows from small, past full size and back (`amount`: the overshoot, percent).
    ScaleBounce,
    /// Drawn in the future words' colour, turning to its own as it is spoken.
    ColourFlip,
    /// Its characters are typed out.
    Typewriter,
}

impl WordKind {
    pub const ALL: [WordKind; 10] = [
        WordKind::None,
        WordKind::Fade,
        WordKind::Pop,
        WordKind::Rise,
        WordKind::Drop,
        WordKind::Slide,
        WordKind::Blur,
        WordKind::ScaleBounce,
        WordKind::ColourFlip,
        WordKind::Typewriter,
    ];

    /// Its name in commands and files.
    pub fn id(self) -> &'static str {
        match self {
            WordKind::None => "none",
            WordKind::Fade => "fade",
            WordKind::Pop => "pop",
            WordKind::Rise => "rise",
            WordKind::Drop => "drop",
            WordKind::Slide => "slide",
            WordKind::Blur => "blur",
            WordKind::ScaleBounce => "scaleBounce",
            WordKind::ColourFlip => "colourFlip",
            WordKind::Typewriter => "typewriter",
        }
    }

    /// A kind by its name (`colorFlip` too).
    pub fn from_id(s: &str) -> Option<WordKind> {
        if s == "colorFlip" {
            return Some(WordKind::ColourFlip);
        }
        WordKind::ALL.into_iter().find(|k| k.id() == s)
    }

    /// The amount a kind starts with (each kind names its unit).
    pub fn default_amount(self) -> f64 {
        match self {
            WordKind::Pop => 3.0,
            WordKind::ScaleBounce => 20.0,
            WordKind::Rise | WordKind::Drop | WordKind::Slide => Reveal::default().rise,
            WordKind::Blur => 0.25,
            WordKind::None | WordKind::Fade | WordKind::ColourFlip | WordKind::Typewriter => 0.0,
        }
    }
}

/// Words not spoken yet. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FutureWords {
    /// Not drawn (the quote reveal).
    #[default]
    Hidden,
    /// Drawn at the theme's future-word opacity.
    Dimmed,
}

impl FutureWords {
    pub fn id(self) -> &'static str {
        match self {
            FutureWords::Hidden => "hidden",
            FutureWords::Dimmed => "dimmed",
        }
    }

    pub fn from_id(s: &str) -> Option<FutureWords> {
        [FutureWords::Hidden, FutureWords::Dimmed].into_iter().find(|f| f.id() == s)
    }
}

/// Each word coming in as it is spoken: `kind` over `frames` with `ease`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WordIn {
    pub kind: WordKind,
    pub frames: u8,
    pub ease: Ease,
    /// The kind's strength ([`WordKind`] names each kind's unit).
    pub amount: f64,
    pub future: FutureWords,
}

impl Default for WordIn {
    fn default() -> Self {
        WordIn { kind: WordKind::None, frames: 4, ease: Ease::Out, amount: 0.0, future: FutureWords::Hidden }
    }
}

/// A character animation timed to the words. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CharKind {
    #[default]
    None,
    /// Characters appear one at a time, hard-edged.
    Typewriter,
    /// Characters cycle through other letters until their moment, then settle.
    ScrambleIn,
    /// Each character drops into place.
    Drop,
}

impl CharKind {
    pub const ALL: [CharKind; 4] = [CharKind::None, CharKind::Typewriter, CharKind::ScrambleIn, CharKind::Drop];

    pub fn id(self) -> &'static str {
        match self {
            CharKind::None => "none",
            CharKind::Typewriter => "typewriter",
            CharKind::ScrambleIn => "scrambleIn",
            CharKind::Drop => "drop",
        }
    }

    pub fn from_id(s: &str) -> Option<CharKind> {
        CharKind::ALL.into_iter().find(|k| k.id() == s)
    }
}

/// Characters animated as their words are spoken: each word's characters run
/// inside its spoken span, at most `frames` a character (grapheme cluster).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CharAnim {
    pub kind: CharKind,
    pub frames: u8,
}

impl Default for CharAnim {
    fn default() -> Self {
        CharAnim { kind: CharKind::None, frames: 2 }
    }
}

impl CharAnim {
    pub fn is_none(&self) -> bool {
        self.kind == CharKind::None
    }
}

/// What a theme changes of the track's layout for the words it shows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LayoutOverrides {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lines: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words_per_page: Option<u8>,
    /// Longest a page stays up (seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration: Option<f64>,
    /// How long a page stays up after its last word (seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linger: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placement: Option<Placement>,
}

/// A complete caption look.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CaptionTheme {
    pub name: String,
    pub text: ThemeText,
    pub fill: Fill,
    pub stroke: Stroke,
    pub shadow: Shadow,
    pub glow: Glow,
    /// A box behind the text (none by default; written only when set).
    #[serde(skip_serializing_if = "Background::is_default")]
    pub background: Background,
    pub active: ActiveWord,
    /// The look of spoken words from earlier versions (read only, never written).
    /// [`CaptionTheme::migrate_past`] turns it into `animation.past` on every load path.
    #[serde(skip_serializing)]
    pub past: WordLook,
    pub future: WordLook,
    pub emphasis: Emphasis,
    pub animation: ThemeAnimation,
    pub layout: LayoutOverrides,
    /// The library theme it was made from ("Update from library").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library_id: Option<String>,
    /// Edited since it came from the library.
    #[serde(skip_serializing_if = "is_false")]
    pub modified: bool,
}

impl Default for CaptionTheme {
    fn default() -> Self {
        CaptionTheme::from_style("Track", &Style::default(), Animation::default())
    }
}

impl CaptionTheme {
    /// A track look: its [`Style`] and [`Animation`] (the `track` theme of a migrated track).
    pub fn from_style(name: &str, s: &Style, animation: Animation) -> CaptionTheme {
        CaptionTheme {
            name: name.into(),
            text: ThemeText {
                font: s.font.clone(),
                font_style: s.font_style.clone(),
                variations: vec![],
                size: s.size,
                case: if s.uppercase { Case::Upper } else { Case::AsSpoken },
                tracking: s.tracking,
                leading: s.leading,
                align: Align::Centre,
                hide_quote_marks: false,
                small_caps: false,
            },
            fill: Fill::Solid(s.fill),
            stroke: Stroke { colour: s.stroke, width: s.stroke_width, over: false },
            shadow: Shadow { on: s.shadow, ..Shadow::default() },
            glow: Glow::default(),
            background: Background::default(),
            active: ActiveWord { kind: ActiveKind::from_highlight(s.highlight), colour: s.active, scale: 115.0, motion: None, tint: false },
            past: WordLook::default(),
            future: WordLook { opacity: s.future_alpha, colour: None },
            emphasis: Emphasis::default(),
            animation: ThemeAnimation::from_page(animation),
            layout: LayoutOverrides::default(),
            library_id: None,
            modified: false,
        }
    }

    /// The quote look (`quote-gradient` of a migrated track): `q` over the track's `track` style
    /// and animation, as quote captions rendered before themes (no stroke, the track's active word
    /// for the anchor grouping, its animation for the fade out).
    pub fn from_quote(q: &QuoteStyle, track: &Style, animation: Animation) -> CaptionTheme {
        let [a, b] = q.gradient;
        let mut t = CaptionTheme::from_style("Quote Gradient", track, animation);
        t.text = ThemeText {
            font: q.font.clone(),
            font_style: q.font_style.clone(),
            variations: q.variations.clone(),
            size: q.size,
            case: if q.uppercase { Case::Upper } else { Case::AsSpoken },
            tracking: q.tracking,
            leading: q.leading,
            align: Align::Centre,
            hide_quote_marks: true,
            small_caps: false,
        };
        t.fill = Fill::Gradient { stops: vec![(0.0, a), (1.0, b)], angle: q.angle, span: GradientSpan::Page };
        t.stroke = Stroke { colour: track.stroke, width: 0.0, over: false };
        t.shadow = Shadow { on: q.shadow, ..Shadow::default() };
        t.animation.reveal = Some(Reveal { rise: q.rise, frames: q.reveal_frames });
        // Quotes were paged by `quote_rules`: up to `lines` lines, 10 s, a 0.8 s linger.
        t.layout = LayoutOverrides { lines: Some(q.lines), words_per_page: None, max_duration: Some(10.0), linger: Some(0.8), placement: None };
        t
    }

    /// Words come in one by one as they are spoken (the quote look).
    pub fn reveals(&self) -> bool {
        self.animation.reveal.is_some()
    }

    /// The solid fill colour (a gradient's: white, the gradient overlay colours the letters).
    pub fn solid(&self) -> [f32; 4] {
        match &self.fill {
            Fill::Solid(c) => *c,
            Fill::Gradient { .. } => [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// The theme as a track [`Style`] (what the commands and panels speak).
    pub fn to_style(&self) -> Style {
        Style {
            font: self.text.font.clone(),
            font_style: self.text.font_style.clone(),
            size: self.text.size,
            fill: self.solid(),
            stroke: self.stroke.colour,
            stroke_width: self.stroke.width,
            shadow: self.shadow.on,
            uppercase: self.text.case == Case::Upper,
            tracking: self.text.tracking,
            leading: self.text.leading,
            highlight: self.active.kind.highlight(),
            active: self.active.colour,
            future_alpha: self.future.opacity,
        }
    }

    /// Write the fields of `new` that differ from `old` (both [`CaptionTheme::to_style`] views):
    /// what the view can't show (a gradient, glow, a lower-case look …) stays.
    pub fn apply_style(&mut self, old: &Style, new: &Style) -> bool {
        let before = self.clone();
        if new.font != old.font {
            self.text.font = new.font.clone();
        }
        if new.font_style != old.font_style {
            self.text.font_style = new.font_style.clone();
        }
        if new.size != old.size {
            self.text.size = new.size;
        }
        if new.fill != old.fill {
            self.fill = Fill::Solid(new.fill);
        }
        if new.stroke != old.stroke {
            self.stroke.colour = new.stroke;
        }
        if new.stroke_width != old.stroke_width {
            self.stroke.width = new.stroke_width;
        }
        if new.shadow != old.shadow {
            self.shadow.on = new.shadow;
        }
        if new.uppercase != old.uppercase {
            self.text.case = if new.uppercase { Case::Upper } else { Case::AsSpoken };
        }
        if new.tracking != old.tracking {
            self.text.tracking = new.tracking;
        }
        if new.leading != old.leading {
            self.text.leading = new.leading;
        }
        // `old` names every kind now, so "none" over a Glow / Box … is a
        // change and clears it (it read as None before and was skipped).
        if new.highlight != old.highlight {
            self.active.kind = ActiveKind::from_highlight(new.highlight);
        }
        if new.active != old.active {
            self.active.colour = new.active;
        }
        if new.future_alpha != old.future_alpha {
            self.future.opacity = new.future_alpha;
        }
        self.touched(&before)
    }

    /// The theme as a [`QuoteStyle`] (`auto`: whether the track finds quotes).
    pub fn to_quote(&self, auto: bool) -> QuoteStyle {
        let d = QuoteStyle::default();
        let (gradient, angle) = match &self.fill {
            Fill::Gradient { stops, angle, .. } => {
                let a = stops.first().map(|s| s.1).unwrap_or(d.gradient[0]);
                let b = stops.last().map(|s| s.1).unwrap_or(d.gradient[1]);
                ([a, b], *angle)
            }
            Fill::Solid(c) => ([*c, *c], 0.0),
        };
        let reveal = self.animation.reveal.unwrap_or_default();
        QuoteStyle {
            auto,
            font: self.text.font.clone(),
            font_style: self.text.font_style.clone(),
            variations: self.text.variations.clone(),
            size: self.text.size,
            uppercase: self.text.case == Case::Upper,
            tracking: self.text.tracking,
            leading: self.text.leading,
            gradient,
            angle,
            shadow: self.shadow.on,
            lines: self.layout.lines.unwrap_or(d.lines),
            rise: reveal.rise,
            reveal_frames: reveal.frames,
        }
    }

    /// Write the fields of `new` that differ from `old` (both [`CaptionTheme::to_quote`] views;
    /// `auto` is the track's rule, not the theme's).
    pub fn apply_quote(&mut self, old: &QuoteStyle, new: &QuoteStyle) -> bool {
        let before = self.clone();
        if new.font != old.font {
            self.text.font = new.font.clone();
        }
        if new.font_style != old.font_style {
            self.text.font_style = new.font_style.clone();
        }
        if new.variations != old.variations {
            self.text.variations = new.variations.clone();
        }
        if new.size != old.size {
            self.text.size = new.size;
        }
        if new.uppercase != old.uppercase {
            self.text.case = if new.uppercase { Case::Upper } else { Case::AsSpoken };
        }
        if new.tracking != old.tracking {
            self.text.tracking = new.tracking;
        }
        if new.leading != old.leading {
            self.text.leading = new.leading;
        }
        if new.gradient != old.gradient || new.angle != old.angle {
            let [a, b] = new.gradient;
            let span = match &self.fill {
                Fill::Gradient { span, .. } => *span,
                Fill::Solid(_) => GradientSpan::Page,
            };
            let stops = match &self.fill {
                // The stops between the ends stay.
                Fill::Gradient { stops, .. } if stops.len() > 2 && new.gradient == old.gradient => stops.clone(),
                Fill::Gradient { stops, .. } if stops.len() > 2 => {
                    let mut s = stops.clone();
                    if let Some(x) = s.first_mut() {
                        x.1 = a;
                    }
                    if let Some(x) = s.last_mut() {
                        x.1 = b;
                    }
                    s
                }
                _ => vec![(0.0, a), (1.0, b)],
            };
            self.fill = Fill::Gradient { stops, angle: new.angle, span };
        }
        if new.shadow != old.shadow {
            self.shadow.on = new.shadow;
        }
        if new.lines != old.lines {
            self.layout.lines = Some(new.lines);
        }
        if new.rise != old.rise || new.reveal_frames != old.reveal_frames {
            let r = self.animation.reveal.get_or_insert_with(Reveal::default);
            r.rise = new.rise;
            r.frames = new.reveal_frames;
            // A Word In Rise of the theme's own follows the reveal.
            if let Some(w) = self.animation.word_in.as_mut().filter(|w| w.kind == WordKind::Rise) {
                w.amount = new.rise;
                w.frames = new.reveal_frames;
            }
        }
        self.touched(&before)
    }

    /// A hash of what decides how a run of words in this theme is paged: the text
    /// (font, style, axes, size, case, tracking, leading, hidden quotation marks), the stroke's
    /// width (a line fits with it), whether words are revealed (sentence pages) and the layout
    /// overrides. Fill, stroke colour, shadow, glow, the active word, past and future words,
    /// emphasis and the page animation aren't in it: editing them re-renders the captions but
    /// keeps their pages (the page cache key uses it, with the track's mode, rules and placement).
    /// Except a transition's length: it makes pages overlap.
    pub fn layout_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let t = &self.text;
        (&t.font, &t.font_style, t.size.to_bits(), t.case, t.tracking.to_bits(), t.leading.to_bits(), t.hide_quote_marks).hash(&mut h);
        for (axis, v) in &t.variations {
            (axis, v.to_bits()).hash(&mut h);
        }
        // Small capitals are narrower (hashed only when on).
        if t.small_caps {
            "smcp".hash(&mut h);
        }
        self.stroke.width.to_bits().hash(&mut h);
        // A box round lines widens them (`place::theme_fits`); hashed only when
        // there is one, so themes without keep their hash.
        let pad = self.background.line_padding();
        if pad > 0.0 {
            pad.to_bits().hash(&mut h);
        }
        self.reveals().hash(&mut h);
        // Pages overlap by the transition's frames (hashed only when it is on, so
        // themes without one keep their hash; the kind and ease don't move any page).
        let tr = &self.animation.transition;
        if tr.is_on() {
            tr.frames.hash(&mut h);
        }
        let l = &self.layout;
        (l.lines, l.words_per_page, l.max_duration.map(f64::to_bits), l.linger.map(f64::to_bits)).hash(&mut h);
        serde_json::to_string(&l.placement).unwrap_or_default().hash(&mut h);
        h.finish()
    }

    /// One past-words look: an old `past` [`WordLook`] becomes
    /// `animation.past` (an opacity under 1 → Dim at that amount, else a colour → Colour) unless
    /// the animation already has one; the old field is cleared either way.
    pub fn migrate_past(&mut self) {
        let old = std::mem::take(&mut self.past);
        if !self.animation.past.is_keep() || old == WordLook::default() {
            return;
        }
        let d = PastWords::default();
        if old.opacity < 1.0 {
            self.animation.past = PastWords { kind: PastKind::Dim, amount: (f64::from(old.opacity.clamp(0.0, 1.0)) * 100.0).round(), ..d };
        } else if let Some(c) = old.colour {
            self.animation.past = PastWords { kind: PastKind::Colour, colour: Some(c), ..d };
        }
    }

    /// Whether it changed since `before`; a library theme is then marked as modified.
    pub fn touched(&mut self, before: &CaptionTheme) -> bool {
        let changed = self != before;
        if changed && self.library_id.is_some() {
            self.modified = true;
        }
        changed
    }
}

/// Which theme a mark gives its words.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ThemeRef {
    /// The track's own theme (undoes a rule: "not a quote").
    Track,
    /// A key of the track's [`CaptionTrack::themes`] (never a library id).
    Id(String),
}

/// What a mark was made for. Append-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Scope {
    /// A span of words (the most specific: beats caption marks, rules and the track's theme).
    #[default]
    Words,
    /// A whole caption, from its first to its last word when the mark was made (beats rules and
    /// the track's theme).
    Caption,
}

impl Scope {
    pub fn is_words(&self) -> bool {
        *self == Scope::Words
    }
}

/// Words given a theme by hand. Media times of the first and last word's starts, inclusive (so a
/// mark follows its words through ripples and re-segmenting); later marks win within a scope,
/// word marks over caption marks.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ThemeMark {
    pub source: SourceKey,
    pub from: Tick,
    pub to: Tick,
    pub theme: ThemeRef,
    /// Files in earlier versions (and the migrated quote marks) are word marks.
    #[serde(default, skip_serializing_if = "Scope::is_words")]
    pub scope: Scope,
}

/// What a rule finds. Append-only (E5 adds speakers, E6 emphasis).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RuleKind {
    /// Someone being quoted (`captions::quotes::detect`).
    #[default]
    QuotedSpeech,
    /// Words that stand out (`captions::emphasis::pick`).
    Emphasis,
    /// The words of one speaker (`Word::speaker`, the id of a
    /// [`crate::captions::Speaker`] of the track).
    Speaker(u32),
}

/// Words found by `kind` get `theme` (a key of the track's themes; `None`: the rule is off).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AutoRule {
    pub kind: RuleKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
}

/// A caption track as files have it: the theme fields and, read only, the fields from before
/// themes. [`CaptionTrack`] deserialises through it (`#[serde(from)]`), so every path migrates.
#[doc(hidden)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackWire {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    name: String,
    #[serde(default)]
    mode: Mode,
    #[serde(default)]
    rules: Rules,
    #[serde(default)]
    placement: Placement,
    #[serde(default)]
    sources: Vec<SourceKey>,
    #[serde(default)]
    exclude: Vec<LayerId>,
    #[serde(default)]
    hidden: BTreeSet<BlockKey>,
    #[serde(default)]
    breaks: Vec<Break>,
    #[serde(default)]
    themes: Option<BTreeMap<String, CaptionTheme>>,
    #[serde(default)]
    theme: Option<String>,
    #[serde(default)]
    marks: Vec<ThemeMark>,
    #[serde(default)]
    auto_rules: Vec<AutoRule>,
    #[serde(default)]
    video_off: bool,
    #[serde(default)]
    format: crate::captions::TextFormat,
    #[serde(default)]
    emphasis: Vec<crate::captions::EmphasisMark>,
    #[serde(default)]
    speakers: Vec<crate::captions::Speaker>,
    #[serde(default)]
    speaker_opts: crate::captions::SpeakerOpts,
    #[serde(default)]
    task: crate::captions::Task,
    #[serde(default)]
    speaker_ids: Vec<crate::captions::SpeakerIds>,
    #[serde(default)]
    own: Vec<(crate::captions::SourceKey, std::sync::Arc<crate::captions::Transcript>)>,
    // Before themes (read only).
    #[serde(default)]
    style: Style,
    #[serde(default)]
    animation: Animation,
    #[serde(default)]
    quote: QuoteStyle,
    #[serde(default)]
    quotes: Vec<QuoteMark>,
}

impl From<TrackWire> for CaptionTrack {
    fn from(w: TrackWire) -> CaptionTrack {
        let (mut themes, theme, marks, auto_rules) = match w.themes {
            Some(themes) => (themes, w.theme.unwrap_or_else(|| TRACK.into()), w.marks, w.auto_rules),
            None => migrate(&w.style, w.animation, &w.quote, &w.quotes),
        };
        themes.values_mut().for_each(CaptionTheme::migrate_past);
        CaptionTrack {
            id: w.id,
            name: w.name,
            mode: w.mode,
            rules: w.rules,
            placement: w.placement,
            sources: w.sources,
            exclude: w.exclude,
            hidden: w.hidden,
            breaks: w.breaks,
            themes,
            theme,
            marks,
            auto_rules,
            video_off: w.video_off,
            format: w.format,
            emphasis: w.emphasis,
            speakers: w.speakers,
            speaker_opts: w.speaker_opts,
            task: w.task,
            speaker_ids: w.speaker_ids,
            own: w.own,
        }
    }
}

pub type Themed = (BTreeMap<String, CaptionTheme>, String, Vec<ThemeMark>, Vec<AutoRule>);

/// A track from before themes, as themes: `style` + `animation` → `track`, `quote` →
/// `quote-gradient`, `quote.auto` → the quoted-speech rule, `QuoteMark`s → marks.
pub fn migrate(style: &Style, animation: Animation, quote: &QuoteStyle, quotes: &[QuoteMark]) -> Themed {
    let mut themes = BTreeMap::new();
    themes.insert(TRACK.to_string(), CaptionTheme::from_style("Track", style, animation));
    themes.insert(QUOTE_GRADIENT.to_string(), CaptionTheme::from_quote(quote, style, animation));
    let marks = quotes
        .iter()
        .map(|q| ThemeMark {
            source: q.source,
            from: q.from,
            to: q.to,
            theme: if q.on { ThemeRef::Id(QUOTE_GRADIENT.into()) } else { ThemeRef::Track },
            scope: Scope::Words,
        })
        .collect();
    let rules = if quote.auto { vec![AutoRule { kind: RuleKind::QuotedSpeech, theme: Some(QUOTE_GRADIENT.into()) }] } else { vec![] };
    (themes, TRACK.into(), marks, rules)
}

/// The look used when a track names a theme it doesn't have.
fn fallback() -> &'static CaptionTheme {
    static T: OnceLock<CaptionTheme> = OnceLock::new();
    T.get_or_init(CaptionTheme::default)
}

impl CaptionTrack {
    /// Theme `id` of this track; a missing one falls back to the track's theme, then to the default
    /// look (a file a script wrote can name what isn't there).
    pub fn theme_of(&self, id: &str) -> &CaptionTheme {
        self.themes.get(id).or_else(|| self.themes.get(&self.theme)).unwrap_or_else(|| fallback())
    }

    /// The id a word gets from `r`.
    pub fn resolve<'a>(&'a self, r: &'a ThemeRef) -> &'a str {
        match r {
            ThemeRef::Track => &self.theme,
            ThemeRef::Id(id) if self.themes.contains_key(id) => id,
            ThemeRef::Id(_) => &self.theme,
        }
    }

    /// The track's own theme.
    pub fn track_theme(&self) -> &CaptionTheme {
        self.theme_of(&self.theme)
    }

    /// The track's own theme, made when it is missing.
    pub fn track_theme_mut(&mut self) -> &mut CaptionTheme {
        self.themes.entry(self.theme.clone()).or_default()
    }

    /// The track's look as a [`Style`] (its theme's view).
    pub fn style(&self) -> Style {
        self.track_theme().to_style()
    }

    /// Set the track's look from a [`Style`]: the fields that differ from [`CaptionTrack::style`]
    /// go into its theme.
    pub fn set_style(&mut self, s: &Style) {
        let old = self.style();
        self.track_theme_mut().apply_style(&old, s);
    }

    /// Edit the track's look as a [`Style`].
    pub fn edit_style(&mut self, f: impl FnOnce(&mut Style)) {
        let mut s = self.style();
        f(&mut s);
        self.set_style(&s);
    }

    /// How the track's captions come and go (its theme's page animation).
    pub fn animation(&self) -> Animation {
        self.track_theme().animation.page
    }

    /// Edit how the track's captions come and go. Other themes with the same page animation as
    /// the track's theme keep sharing it (a migrated quote theme: quotes faded out as the track's
    /// captions did before themes).
    /// Through [`ThemeAnimation::apply_legacy`] (a new preset sets In and Out,
    /// new frames only their side).
    pub fn edit_animation(&mut self, f: impl FnOnce(&mut Animation)) {
        self.edit_theme_animation(|a| {
            let mut page = a.page;
            f(&mut page);
            a.apply_legacy(page);
        });
    }

    /// Edit the track theme's whole animation (In, Out, past words, idle); the
    /// themes whose animation was the same (but for a reveal) keep sharing it, as
    /// [`CaptionTrack::edit_animation`] did.
    pub fn edit_theme_animation(&mut self, f: impl FnOnce(&mut ThemeAnimation)) {
        let old = self.track_theme().animation.clone();
        let mut new = old.clone();
        f(&mut new);
        if new.same_motion(&old) {
            return;
        }
        let own = self.theme.clone();
        self.track_theme_mut();
        for (id, t) in self.themes.iter_mut() {
            if *id == own || t.animation.same_motion(&old) {
                let before = t.clone();
                t.animation.take_motion(&new);
                t.touched(&before);
            }
        }
    }

    /// Edit the track's own theme alone (its Word In, character animation and
    /// active word aren't shared with the other themes); whether it changed.
    pub fn edit_track_theme(&mut self, f: impl FnOnce(&mut CaptionTheme)) -> bool {
        let th = self.track_theme_mut();
        let before = th.clone();
        f(th);
        th.touched(&before)
    }

    /// The theme quoted speech gets: the quoted-speech rule's, else `quote-gradient`.
    pub fn quote_theme_id(&self) -> String {
        self.auto_rules.iter().find(|r| r.kind == RuleKind::QuotedSpeech).and_then(|r| r.theme.clone()).unwrap_or_else(|| QUOTE_GRADIENT.into())
    }

    /// The quote theme's id, the theme made from the default quote look when the track has none.
    pub fn ensure_quote_theme(&mut self) -> String {
        let id = self.quote_theme_id();
        if !self.themes.contains_key(&id) {
            let mut t = CaptionTheme::from_quote(&QuoteStyle::default(), &self.style(), self.animation());
            // The track's In / Out, past words and idle too.
            t.animation.take_motion(&self.track_theme().animation);
            self.themes.insert(id.clone(), t);
        }
        id
    }

    /// Whether quoted speech is found (the quoted-speech rule names a theme).
    pub fn quotes_auto(&self) -> bool {
        self.auto_rules.iter().any(|r| r.kind == RuleKind::QuotedSpeech && r.theme.is_some())
    }

    /// `captions.setQuote {auto}` (an alias of [`CaptionTrack::set_rule`]).
    pub fn set_quotes_auto(&mut self, on: bool) {
        if on == self.quotes_auto() {
            return;
        }
        if on {
            let id = self.ensure_quote_theme();
            self.set_rule(RuleKind::QuotedSpeech, Some(id));
        } else {
            self.set_rule(RuleKind::QuotedSpeech, None);
        }
    }

    /// The rule of `kind` gives its words `theme` (a key of the track's themes), or
    /// is removed (`None`). One rule per kind; a new one goes at the end (later rules win).
    pub fn set_rule(&mut self, kind: RuleKind, theme: Option<String>) {
        match theme {
            Some(id) => match self.auto_rules.iter_mut().find(|r| r.kind == kind) {
                Some(r) => r.theme = Some(id),
                None => self.auto_rules.push(AutoRule { kind, theme: Some(id) }),
            },
            None => self.auto_rules.retain(|r| r.kind != kind),
        }
    }

    /// The rule of `kind`'s theme (`None`: no such rule, or it is off).
    pub fn rule(&self, kind: RuleKind) -> Option<&str> {
        self.auto_rules.iter().find(|r| r.kind == kind).and_then(|r| r.theme.as_deref())
    }

    /// The quote look as a [`QuoteStyle`] (the quote theme's view, `auto` from the rule).
    pub fn quote_style(&self) -> QuoteStyle {
        let auto = self.quotes_auto();
        match self.themes.get(&self.quote_theme_id()) {
            Some(t) => t.to_quote(auto),
            None => QuoteStyle { auto, ..QuoteStyle::default() },
        }
    }

    /// Edit the quote look as a [`QuoteStyle`]: the fields that change go into the quote theme,
    /// `auto` into the quoted-speech rule.
    pub fn edit_quote(&mut self, f: impl FnOnce(&mut QuoteStyle)) {
        let old = self.quote_style();
        let mut new = old.clone();
        f(&mut new);
        if new == old {
            return;
        }
        if new.auto != old.auto {
            self.set_quotes_auto(new.auto);
        }
        let id = self.ensure_quote_theme();
        if let Some(t) = self.themes.get_mut(&id) {
            t.apply_quote(&old, &new);
        }
    }

    /// The marks as quote marks (`on`: given the quote theme; `off`: given the track's theme).
    pub fn quote_marks(&self) -> Vec<QuoteMark> {
        let quote = self.quote_theme_id();
        self.marks
            .iter()
            .filter_map(|m| {
                let on = match &m.theme {
                    ThemeRef::Track => false,
                    ThemeRef::Id(id) if *id == quote => true,
                    ThemeRef::Id(_) => return None,
                };
                Some(QuoteMark { source: m.source, from: m.from, to: m.to, on })
            })
            .collect()
    }
}

/// After loading: every track has its own theme, and marks and rules name themes it has (a file a
/// script wrote may not). Runs in `Project::from_json_repaired`.
pub fn fix_themes(p: &mut crate::Project) {
    let broken = |t: &CaptionTrack| {
        !t.themes.contains_key(&t.theme)
            || t.marks.iter().any(|m| matches!(&m.theme, ThemeRef::Id(id) if !t.themes.contains_key(id)))
            || t.auto_rules.iter().any(|r| r.theme.as_ref().is_some_and(|id| !t.themes.contains_key(id)))
    };
    let ids: Vec<crate::ItemId> = p.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| x.tracks.iter().any(broken))).map(|(id, _)| *id).collect();
    for cid in ids {
        let Some(caps) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()) else { continue };
        for t in caps.tracks.iter_mut().filter(|t| broken(t)) {
            t.track_theme_mut();
            let themes: BTreeSet<String> = t.themes.keys().cloned().collect();
            for m in t.marks.iter_mut() {
                if matches!(&m.theme, ThemeRef::Id(id) if !themes.contains(id)) {
                    m.theme = ThemeRef::Track;
                }
            }
            for r in t.auto_rules.iter_mut() {
                if r.theme.as_ref().is_some_and(|id| !themes.contains(id)) {
                    r.theme = None;
                }
            }
        }
    }
}
