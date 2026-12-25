//! Reads Wondershare Filmora project files (`.wfp`) into a small, neutral timeline model.
//!
//! Clean room: written only from the observed structure of project files Filmora saves, never
//! from Filmora's program files. A `.wfp` is a ZIP archive in one of two layouts:
//!
//! - Filmora 13 and newer: `ProjectFolder/project_info.json` (the sequence size and rate and the
//!   id of the media item holding the timeline) and the timeline itself as JSON in
//!   `ProjectFolder/Medias/{id}/timeline.wesproj` (`parse`).
//! - Filmora 9 and 10 (and the versions around them): an XML property tree in
//!   `WSVEFolder/Project/project.xml` (`old`; `docs/filmora-old-format.md` describes it).
//!
//! Both fill the same model, so what the importer does with it does not depend on the layout.
//! [`read`] returns a [`Project`]: the sequence size and rate, its timelines (the main one and the
//! compound clips and nested timelines it uses), each with video and audio tracks of [`Clip`]s,
//! the media files they use, and a [`Report`] of everything that could not be carried over, in
//! plain words and counted (not one line per clip).
//!
//! Times are kept as integers in 100-nanosecond units ([`UNITS_PER_SECOND`]), Filmora 13's own
//! unit; the older layout's frame numbers are converted.
//!
//! Hostile input: every archive entry read is capped ([`MAX_ENTRY_BYTES`]), so are the number of
//! archive entries, XML nodes and string sizes; XML document type declarations (and with them any
//! entity definitions) are refused; counts are bounded, numbers are clamped, nested timelines are
//! followed to a fixed depth with cycles cut, and nothing panics. Errors are plain sentences, not
//! the text of the ZIP, JSON or XML libraries.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::collections::BTreeMap;
use std::fmt;

mod old;
mod parse;
mod title;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_old;

/// Filmora's time unit: 100 ns.
pub const UNITS_PER_SECOND: i64 = 10_000_000;
/// The latest time (and longest length) accepted: one week. Later values are clamped.
pub const MAX_TIME: i64 = 7 * 24 * 3600 * UNITS_PER_SECOND;
/// The largest archive entry read (the timelines of real projects are a few megabytes).
pub const MAX_ENTRY_BYTES: u64 = 64 * 1024 * 1024;
/// How deep compound clips and nested timelines are followed.
pub const MAX_NESTING: usize = 16;
/// The most timelines, tracks per timeline and clips in all read; the rest is reported.
pub const MAX_TIMELINES: usize = 2048;
pub const MAX_TRACKS: usize = 256;
pub const MAX_CLIPS: usize = 200_000;
/// The most entries an archive may list (real projects have a few hundred).
pub const MAX_ARCHIVE_ENTRIES: usize = 100_000;

/// Why a file could not be read at all. The texts are for people: they never carry the wording of
/// the ZIP, JSON or XML readers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not a ZIP archive, or one too damaged to open.
    NotZip,
    /// A ZIP archive without a Filmora project in it.
    NotFilmora,
    /// A part of the project is missing or unreadable: a plain reason ("its timeline is missing").
    Damaged(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotZip => write!(f, "This file is not a Filmora project or is damaged"),
            Error::NotFilmora => write!(f, "This file is not a Filmora project (it holds no Filmora timeline)"),
            Error::Damaged(e) => write!(f, "This Filmora project is damaged: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A frame rate as a fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate {
    pub num: u32,
    pub den: u32,
}

impl Rate {
    pub const FPS_30: Rate = Rate { num: 30, den: 1 };

    /// Frames per second.
    pub fn fps(self) -> f64 {
        if self.den == 0 { 0.0 } else { f64::from(self.num) / f64::from(self.den) }
    }
}

/// What a Filmora project holds, as far as it could be read.
#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    /// The project's name (Filmora's own; may be empty).
    pub name: String,
    /// The main timeline: an index into [`Project::timelines`].
    pub main: usize,
    /// The main timeline first, then the compound clips and nested timelines it uses.
    pub timelines: Vec<Timeline>,
    /// Media files the timelines use.
    pub media: Vec<Media>,
    /// Audio sample rate of the project (Hz).
    pub sample_rate: u32,
    /// What could not be carried over.
    pub report: Report,
}

impl Project {
    /// The main timeline.
    pub fn main_timeline(&self) -> Option<&Timeline> {
        self.timelines.get(self.main)
    }
}

/// A media file used by the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    /// The file's path as Filmora stored it (forward slashes, `file:` prefix removed). May be
    /// relative (Filmora's own stock media): such a file is normally not on this computer.
    pub path: String,
    /// The file name.
    pub name: String,
    pub has_video: bool,
    pub has_audio: bool,
    /// A still image.
    pub still: bool,
    /// Picture size (0 when unknown).
    pub width: u32,
    pub height: u32,
    pub frame_rate: Option<Rate>,
    /// Length in 100 ns units (0 for stills or when unknown).
    pub duration: i64,
}

/// One timeline: the main one, a compound clip or a nested timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub frame_rate: Rate,
    /// Index 0 is the lowest (back-most) video track.
    pub video_tracks: Vec<Track>,
    /// Index 0 is the first audio track.
    pub audio_tracks: Vec<Track>,
    /// Where the last clip ends (100 ns units).
    pub duration: i64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    /// A hidden video track or a muted audio track.
    pub off: bool,
    pub locked: bool,
    /// Clips in time order.
    pub clips: Vec<Clip>,
}

/// What a clip shows or plays.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    /// A media file: an index into [`Project::media`].
    Media(usize),
    /// A text title.
    Title(Title),
    /// A compound clip or nested timeline: an index into [`Project::timelines`].
    Nested(usize),
    /// Hollistic: an adjustment layer (an effect clip): its effects change every video track below
    /// it for its length. The name is its effect's, or "Adjustment layer"; the effects Hollistic
    /// doesn't map are in the [`Report`].
    Adjustment(String),
}

/// The name an adjustment layer gets when its effects name nothing.
pub const ADJUSTMENT_NAME: &str = "Adjustment layer";

/// Whether an effect (its `id` or display name) is Filmora's adjustment layer itself (no picture
/// change of its own): `adjustment_layer`, `AdjustmentLayer`, "Adjustment Layer"…
pub fn is_adjustment_layer_effect(name: &str) -> bool {
    let n: String = name.rsplit('/').next().unwrap_or(name).chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
    n == "adjustmentlayer" || n == "adjustlayer"
}

/// Position, scale and rotation of a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// Centre of the picture in the frame, 0..1 (0.5 = centred; y down).
    pub x: f64,
    pub y: f64,
    /// Percent of the size that fits the picture into the frame (100 = fit).
    pub scale_x: f64,
    pub scale_y: f64,
    /// Degrees, clockwise.
    pub rotation: f64,
}

impl Default for Transform {
    fn default() -> Self {
        Transform { x: 0.5, y: 0.5, scale_x: 100.0, scale_y: 100.0, rotation: 0.0 }
    }
}

/// The part of the source picture kept, as fractions of its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransitionKind {
    /// A cross dissolve (video) or crossfade (audio).
    #[default]
    Dissolve,
    /// Through black.
    DipToBlack,
}

/// A transition from the previous clip on the track into this one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    pub kind: TransitionKind,
    /// 100 ns units.
    pub length: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    Left,
    #[default]
    Center,
    Right,
}

/// A text title.
#[derive(Clone, Debug, PartialEq)]
pub struct Title {
    pub text: String,
    pub font: String,
    pub bold: bool,
    pub italic: bool,
    /// The size the text is drawn at: font size in pixels of a frame [`Title::view_height`]
    /// pixels high (Filmora's own font size is converted by the reader).
    pub size: f64,
    pub view_height: f64,
    /// RGBA, 0..1.
    pub color: [f32; 4],
    /// Outline colour and width (pixels of the view), when on.
    pub stroke: Option<([f32; 4], f64)>,
    pub align: Align,
    /// Centre of the text in the frame, 0..1 (y down), when the title says.
    pub position: Option<(f64, f64)>,
}

/// One clip on a track.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub content: Content,
    /// Start and end on the timeline (100 ns units); `end > start`.
    pub start: i64,
    pub end: i64,
    /// The part of the source used (100 ns of source time, before the speed change).
    pub source_in: i64,
    pub source_out: i64,
    /// Playback speed (1 = normal); the average when the speed changes over the clip.
    pub speed: f64,
    pub reverse: bool,
    /// 0..100.
    pub opacity: f64,
    pub transform: Transform,
    pub flip_h: bool,
    pub flip_v: bool,
    pub crop: Option<Crop>,
    /// Blend mode by Filmora's name ("Screen", "Multiply"…); `None` = Normal.
    pub blend: Option<String>,
    /// Clip volume in dB (0 = unchanged; -100 or lower = silent).
    pub volume_db: f64,
    /// The clip's sound is muted.
    pub mute: bool,
    /// Fade lengths (100 ns units; 0 = none).
    pub fade_in: i64,
    pub fade_out: i64,
    /// A transition from the clip just before it on the same track (they touch).
    pub transition_in: Option<Transition>,
}

/// What could not be carried over, counted by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    entries: BTreeMap<String, usize>,
}

impl Report {
    /// Count one more of `what` (a plain description, e.g. "Effect “Glitch”").
    pub fn add(&mut self, what: impl Into<String>) {
        self.add_n(what, 1);
    }

    pub fn add_n(&mut self, what: impl Into<String>, n: usize) {
        if n == 0 {
            return;
        }
        let e = self.entries.entry(what.into()).or_insert(0);
        *e = e.saturating_add(n);
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// (description, count), most frequent first.
    pub fn entries(&self) -> Vec<(&str, usize)> {
        let mut v: Vec<(&str, usize)> = self.entries.iter().map(|(k, n)| (k.as_str(), *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    /// One line per kind, with its count: "Effect “Glitch” (3)".
    pub fn lines(&self) -> Vec<String> {
        self.entries().into_iter().map(|(k, n)| format!("{k} ({n})")).collect()
    }
}

/// Read a `.wfp` file's bytes (either layout).
pub fn read(bytes: &[u8]) -> Result<Project, Error> {
    parse::read(bytes)
}

/// Whether `path` names a Filmora project by its extension.
pub fn is_wfp_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".wfp")
}
