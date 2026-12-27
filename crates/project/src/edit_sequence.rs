//! Edit mode (a Vegas/Filmora-style track timeline over an ordinary comp).
//!
//! A **sequence** is a comp with [`Comp::edit`] set. Its layers are *clips* on video and audio
//! tracks ([`ClipMeta`]). Nothing here changes how comps render: tracks, fades and transitions
//! are metadata that is turned into ordinary layer order, switches and keyframes.
//!
//! - [`layout`] places every layer on a lane for display (layers without [`ClipMeta`] get a
//!   *virtual* lane; overlapping clips go to overflow rows). It never writes.
//! - [`normalise`] (run by Edit-mode commands) creates missing tracks and derives the layer
//!   stack from the lanes: FX lane on top, then video lanes from the top track down (a later
//!   clip above an earlier one on the same lane), then audio-only clips.
//! - [`sync`] (run after every edit, like the other syncs in `Session::edit`) keeps metadata
//!   and layers consistent whatever command changed them: copied clips get their own link,
//!   track switches (hide, mute, solo, lock) are applied to the clips' switches, and fades and
//!   transitions are re-baked into Opacity and Audio Levels keys. Layer-view
//!   edits follow the tracks too: a new layer becomes a clip on a free track (the sequence
//!   grows to fit it), and a reorder that put a clip above one it overlaps moves it to a track
//!   that keeps that order. Edit-mode commands grow the sequence themselves ([`grow`]) and
//!   clear transitions whose overlap is gone ([`drop_lost_transitions`]).
//!
//! Baked keys are recorded in [`ClipMeta::baked`] so the next bake removes exactly them; keys
//! the user made by hand are never removed.

use std::collections::{BTreeMap, HashMap, HashSet};

use effectcraft_keyframe::{Ease, Interp, Keyframe, Value};
use effectcraft_time::{TICKS_PER_SECOND, Tick};
use serde::{Deserialize, Serialize};

use crate::{Comp, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};

// Wipe, Push and coloured Dip bakes.
mod fx;
// A plain comp becomes a sequence, its lanes from its stack order.
mod adopt;
pub use adopt::{Adopted, adopt_comp, adopt_items, adopt_plain_comps};
pub use fx::{BakedFx, FILL, FxMaker, LINEAR_WIPE, POSITION, bake_fx, fingerprint, push_warning, strip_baked_fx, wipe_angle};
// Hollistic
pub use fx::{ROTATION, SCALE, TRANSITION_EFFECTS};
// Hollistic (In / Out animations): presets on a clip's edges, baked like fades.
pub mod anim;
pub use anim::{Edge, EdgeAnim, InOutPreset};

/// Opacity, the video fade target.
pub const OPACITY: &str = "transform/opacity";
/// Audio Levels (dB per channel), the audio fade target.
pub const LEVELS: &str = "audio/levels";
/// Audio Levels at or below this are silence.
pub const SILENT_DB: f64 = -96.0;
/// Audio fades are baked as this many linear segments of the gain curve.
const AUDIO_SEGMENTS: usize = 8;

fn yes() -> bool {
    true
}
fn is_false(b: &bool) -> bool {
    !*b
}

/// A comp's Edit-mode layout: its tracks and editing options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
// A partial layout (a hand-written or script-made file) loads with the defaults.
#[serde(default)]
pub struct EditLayout {
    /// Index 0 = V1, the back-most video track.
    pub video_tracks: Vec<Track>,
    /// Index 0 = A1.
    pub audio_tracks: Vec<Track>,
    #[serde(default)]
    pub ripple: RippleMode,
    /// Dragging a clip over the start of another on its track makes a crossfade (off: the
    /// earlier clip is trimmed).
    #[serde(default = "yes")]
    pub auto_crossfade: bool,
    /// Length of new transitions.
    pub default_transition: Tick,
    #[serde(default)]
    pub default_fade_curve: FadeCurve,
    /// The sequence takes the frame size and rate of the first
    /// clip put into it (the Project panel's Create a new Sequence); cleared when it does.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub match_first_clip: bool,
    /// The sequence's length was set by hand (Composition Settings' Duration): Edit-view
    /// edits no longer shorten it to its content (Trim Sequence to Content clears it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub length_by_hand: bool,
    /// Clips added to this sequence fill the frame whatever Settings ▸ Editing ▸ Scale
    /// Clips to Sequence says (a vertical version of a landscape edit); off: follow the setting.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fill_clips: bool,
    /// Whether the sequence followed its content when the running drag gesture
    /// began: decided on its first step, forgotten at its drop (`effectcraft-sequence-edit`).
    #[serde(skip)]
    pub gesture_follows: GestureMemo,
}

/// A value an edit gesture keeps between its steps: never saved and never compared,
/// so a step that only sets it changes nothing (no undo step, not modified).
#[derive(Clone, Copy, Debug, Default)]
pub struct GestureMemo(pub Option<bool>);

impl PartialEq for GestureMemo {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Forget what unfinished gestures remembered ([`EditLayout::gesture_follows`]):
/// called before every edit that doesn't continue a gesture, so one that ended without its drop
/// can't steer a later edit.
pub fn forget_gestures(p: &mut Project) {
    let held: Vec<ItemId> = p.comps().filter(|(_, c)| c.edit.as_ref().is_some_and(|e| e.gesture_follows.0.is_some())).map(|(id, _)| *id).collect();
    for id in held {
        if let Some(e) = p.comp_mut(id).and_then(|c| c.edit.as_mut()) {
            e.gesture_follows = GestureMemo::default();
        }
    }
}

impl Default for EditLayout {
    fn default() -> Self {
        EditLayout {
            video_tracks: vec![Track::new("V1"), Track::new("V2")],
            audio_tracks: vec![Track::new("A1"), Track::new("A2")],
            ripple: RippleMode::Off,
            auto_crossfade: true,
            default_transition: Tick(TICKS_PER_SECOND),
            default_fade_curve: FadeCurve::Smooth,
            match_first_clip: false,
            length_by_hand: false,
            fill_clips: false,
            gesture_follows: GestureMemo::default(),
        }
    }
}

impl EditLayout {
    pub fn tracks(&self, audio: bool) -> &Vec<Track> {
        if audio { &self.audio_tracks } else { &self.video_tracks }
    }
    pub fn tracks_mut(&mut self, audio: bool) -> &mut Vec<Track> {
        if audio { &mut self.audio_tracks } else { &mut self.video_tracks }
    }
    /// Make sure lane `lane` exists (named V3, A4…).
    pub fn ensure(&mut self, audio: bool, lane: u16) {
        let t = self.tracks_mut(audio);
        while t.len() <= lane as usize {
            let name = format!("{}{}", if audio { "A" } else { "V" }, t.len() + 1);
            t.push(Track::new(&name));
        }
    }
}

/// What moves when a clip is deleted or its length changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RippleMode {
    #[default]
    Off,
    /// Later clips on the same track.
    Track,
    /// Later clips on every unlocked track, and the comp markers.
    All,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackHeight {
    Small,
    #[default]
    Normal,
    Large,
}

impl TrackHeight {
    pub fn px(self) -> f32 {
        match self {
            TrackHeight::Small => 26.0,
            TrackHeight::Normal => 44.0,
            TrackHeight::Large => 72.0,
        }
    }
}

/// One video or audio track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub locked: bool,
    /// Video track: hidden. Audio track: muted.
    #[serde(default, skip_serializing_if = "is_false")]
    pub off: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub solo: bool,
    #[serde(default)]
    pub height: TrackHeight,
    /// Audio track volume in dB, on top of each clip's Audio Levels (−96 = silent).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub gain_db: f64,
    /// The video track that shows this caption track (`Captions` track id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captions: Option<u64>,
    /// Audio track pan, −100 (left) … 100 (right), a balance (see [`pan_gains`]).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pan: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl Track {
    pub fn new(name: &str) -> Track {
        Track { name: name.into(), locked: false, off: false, solo: false, height: TrackHeight::Normal, gain_db: 0.0, captions: None, pan: 0.0 }
    }
}

/// The volume (dB) of the audio track `l` plays on in sequence `comp` (0 elsewhere).
pub fn track_gain_db(comp: &Comp, l: &Layer) -> f64 {
    let lane = l.clip.as_ref().and_then(|c| c.audio);
    match (comp.edit.as_ref(), lane) {
        (Some(e), Some(a)) => e.audio_tracks.get(a as usize).map(|t| t.gain_db).filter(|g| g.is_finite()).unwrap_or(0.0),
        _ => 0.0,
    }
}

/// The pan (−100 … 100) of the audio track `l` plays on in sequence `comp` (0
/// elsewhere).
pub fn track_pan(comp: &Comp, l: &Layer) -> f64 {
    let lane = l.clip.as_ref().and_then(|c| c.audio);
    match (comp.edit.as_ref(), lane) {
        (Some(e), Some(a)) => e.audio_tracks.get(a as usize).map(|t| t.pan).filter(|p| p.is_finite()).map_or(0.0, |p| p.clamp(-100.0, 100.0)),
        _ => 0.0,
    }
}

/// The (left, right) gains of a pan (decision D-T3, a balance): the side the pan
/// points away from is turned down, the other stays at 1, so the centre (0) is exactly (1, 1).
pub fn pan_gains(pan: f64) -> (f64, f64) {
    let p = if pan.is_finite() { pan.clamp(-100.0, 100.0) / 100.0 } else { 0.0 };
    ((1.0 - p).min(1.0), (1.0 + p).min(1.0))
}

/// The layer is a track or master audio bus (a hidden Null, see
/// [`crate::audio_mix::AudioBus`]): never a clip, never on a lane or the FX bar.
pub fn is_bus(l: &Layer) -> bool {
    l.audio_bus.is_some()
}

/// Fade and transition curve shapes (Vegas' five).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FadeCurve {
    Linear,
    /// Slow at both ends.
    #[default]
    Smooth,
    /// Most of the change early.
    Fast,
    /// Most of the change late.
    Slow,
    /// A steep middle.
    Sharp,
}

impl FadeCurve {
    pub const ALL: [FadeCurve; 5] = [FadeCurve::Linear, FadeCurve::Smooth, FadeCurve::Fast, FadeCurve::Slow, FadeCurve::Sharp];
    pub fn label(self) -> &'static str {
        match self {
            FadeCurve::Linear => "Linear",
            FadeCurve::Smooth => "Smooth",
            FadeCurve::Fast => "Fast",
            FadeCurve::Slow => "Slow",
            FadeCurve::Sharp => "Sharp",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            FadeCurve::Linear => "linear",
            FadeCurve::Smooth => "smooth",
            FadeCurve::Fast => "fast",
            FadeCurve::Slow => "slow",
            FadeCurve::Sharp => "sharp",
        }
    }
    pub fn from_id(s: &str) -> Option<FadeCurve> {
        FadeCurve::ALL.into_iter().find(|c| c.id().eq_ignore_ascii_case(s) || c.label().eq_ignore_ascii_case(s))
    }
    /// The cubic-bezier (x1, y1, x2, y2) of the curve: CSS `linear`, `ease-in-out`, `ease-out`,
    /// `ease-in`, and a steep in-out.
    pub fn bezier(self) -> [f64; 4] {
        match self {
            FadeCurve::Linear => [0.0, 0.0, 1.0, 1.0],
            FadeCurve::Smooth => [0.42, 0.0, 0.58, 1.0],
            FadeCurve::Fast => [0.0, 0.0, 0.58, 1.0],
            FadeCurve::Slow => [0.42, 0.0, 1.0, 1.0],
            FadeCurve::Sharp => [0.7, 0.0, 0.3, 1.0],
        }
    }
    /// Progress (0..1) at time fraction `x` (0..1).
    pub fn at(self, x: f64) -> f64 {
        bezier_y(self.bezier(), x.clamp(0.0, 1.0))
    }
}

/// y of a CSS-style cubic bezier from (0,0) to (1,1) at x.
fn bezier_y(b: [f64; 4], x: f64) -> f64 {
    let [x1, y1, x2, y2] = b;
    let coord = |t: f64, p1: f64, p2: f64| {
        let u = 1.0 - t;
        3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t
    };
    // x(t) is monotonic for x1, x2 in [0, 1]: bisect.
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if coord(mid, x1, x2) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    coord(0.5 * (lo + hi), y1, y2)
}

/// A bezier → the temporal eases of a two-key segment that changes by `dv` over `dt` seconds
/// (out ease of the first key, in ease of the second), as `keys.easePreset` converts them.
fn bezier_eases(b: [f64; 4], dv: f64, dt: f64) -> (Ease, Ease) {
    let x1 = b[0].clamp(0.001, 1.0);
    let x2 = b[2].clamp(0.001, 0.999);
    let avg = if dt > 0.0 { dv / dt } else { 0.0 };
    (Ease { speed: b[1] * avg / x1, influence: x1 }, Ease { speed: (1.0 - b[3]) * avg / (1.0 - x2), influence: 1.0 - x2 })
}

/// A fade at one edge of a clip.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fade {
    /// Length in comp time (a stretched clip keeps its on-screen fade length).
    #[serde(default)]
    pub len: Tick,
    #[serde(default)]
    pub curve: FadeCurve,
    /// Fades Opacity.
    #[serde(default = "yes")]
    pub video: bool,
    /// Fades Audio Levels.
    #[serde(default = "yes")]
    pub audio: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum TransitionKind {
    /// The later clip fades in over the earlier one; the audio crossfades.
    #[default]
    Dissolve,
    /// The earlier clip fades out, then the later one fades in: the comp background shows at
    /// the middle. with [`Transition::colour`] the later clip fades in filled with
    /// that colour (a baked Fill) and the fill fades out after the middle.
    DipToColour,
    /// The later clip is wiped on over the earlier one (a baked Linear Wipe) along
    /// [`Transition::direction`]; the audio crossfades.
    Wipe,
    /// The later clip pushes the earlier one out of frame (baked Position keys on
    /// both) along [`Transition::direction`]; the audio crossfades.
    Push,
    // Hollistic: the CapCut / Filmora set. Each bakes ordinary Transform keys and effects that
    // render the same on the CPU and the GPU (`fx`); the audio crossfades as a dissolve's does.
    /// The earlier clip grows to 200 % and the later one grows from 50 % as it fades in.
    ZoomIn,
    /// The earlier clip shrinks to 50 % and the later one shrinks from 200 % as it fades in.
    ZoomOut,
    /// The later clip spins in from the middle (one turn, from 0 % to its size) over the earlier one.
    Spin,
    /// Both pictures blur (Gaussian Blur) while the later one fades in.
    BlurDissolve,
    /// The later clip slides in over the earlier one along [`Transition::direction`].
    Slide,
    /// A Push with a Directional Blur on both clips, strongest at the middle.
    WhipPan,
    /// Both pictures break into shifted bands (Wave Warp, square) with split colour channels
    /// (3D Glasses) up to a cut at the middle. Nothing random: every render makes the same frames.
    Glitch,
    /// The earlier clip brightens (Exposure) up to a cut at the middle; the later one darkens back.
    Flash,
    /// The later clip shows inside a circle that grows from the middle.
    IrisIn,
    /// The later clip shows outside a circle that shrinks to the middle.
    IrisOut,
    /// The later clip opens from a band down the middle out to the left and right edges.
    SplitHorizontal,
    /// The later clip opens from a band across the middle out to the top and bottom edges.
    SplitVertical,
    /// A flat cube turn along [`Transition::direction`]: the earlier clip squeezes against the
    /// edge it leaves through while the later one unfolds from the other side.
    Cube,
    /// The earlier clip zooms in with a Radial Blur (Zoom) up to a cut at the middle; the later
    /// one zooms back out of the blur.
    CrossZoom,
    /// Both pictures ripple out from the middle (Ripple) while the later one fades in.
    Ripple,
}

/// Hollistic: a kind this build doesn't know (a project from a newer build) opens as a Cross
/// Dissolve instead of failing the whole project; its baked keys and effects still play.
impl<'de> Deserialize<'de> for TransitionKind {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        Ok(TransitionKind::ALL.into_iter().find(|k| k.variant() == name).unwrap_or_default())
    }
}

impl TransitionKind {
    pub const ALL: [TransitionKind; 19] = [
        TransitionKind::Dissolve,
        TransitionKind::DipToColour,
        TransitionKind::Wipe,
        TransitionKind::Push,
        TransitionKind::ZoomIn,
        TransitionKind::ZoomOut,
        TransitionKind::Spin,
        TransitionKind::BlurDissolve,
        TransitionKind::Slide,
        TransitionKind::WhipPan,
        TransitionKind::Glitch,
        TransitionKind::Flash,
        TransitionKind::IrisIn,
        TransitionKind::IrisOut,
        TransitionKind::SplitHorizontal,
        TransitionKind::SplitVertical,
        TransitionKind::Cube,
        TransitionKind::CrossZoom,
        TransitionKind::Ripple,
    ];
    pub fn label(self) -> &'static str {
        match self {
            TransitionKind::Dissolve => "Cross Dissolve",
            TransitionKind::DipToColour => "Dip to Colour",
            TransitionKind::Wipe => "Wipe",
            TransitionKind::Push => "Push",
            TransitionKind::ZoomIn => "Zoom In",
            TransitionKind::ZoomOut => "Zoom Out",
            TransitionKind::Spin => "Spin",
            TransitionKind::BlurDissolve => "Blur Dissolve",
            TransitionKind::Slide => "Slide",
            TransitionKind::WhipPan => "Whip Pan",
            TransitionKind::Glitch => "Glitch",
            TransitionKind::Flash => "Light Flash",
            TransitionKind::IrisIn => "Circle Open",
            TransitionKind::IrisOut => "Circle Close",
            TransitionKind::SplitHorizontal => "Split Sideways",
            TransitionKind::SplitVertical => "Split Up-Down",
            TransitionKind::Cube => "Cube",
            TransitionKind::CrossZoom => "Cross Zoom",
            TransitionKind::Ripple => "Ripple",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            TransitionKind::Dissolve => "dissolve",
            TransitionKind::DipToColour => "dip",
            TransitionKind::Wipe => "wipe",
            TransitionKind::Push => "push",
            TransitionKind::ZoomIn => "zoomIn",
            TransitionKind::ZoomOut => "zoomOut",
            TransitionKind::Spin => "spin",
            TransitionKind::BlurDissolve => "blurDissolve",
            TransitionKind::Slide => "slide",
            TransitionKind::WhipPan => "whipPan",
            TransitionKind::Glitch => "glitch",
            TransitionKind::Flash => "flash",
            TransitionKind::IrisIn => "irisIn",
            TransitionKind::IrisOut => "irisOut",
            TransitionKind::SplitHorizontal => "splitHorizontal",
            TransitionKind::SplitVertical => "splitVertical",
            TransitionKind::Cube => "cube",
            TransitionKind::CrossZoom => "crossZoom",
            TransitionKind::Ripple => "ripple",
        }
    }
    /// The name a project file saves (the variant's name, as the derived `Serialize` writes it).
    fn variant(self) -> &'static str {
        match self {
            TransitionKind::Dissolve => "Dissolve",
            TransitionKind::DipToColour => "DipToColour",
            TransitionKind::Wipe => "Wipe",
            TransitionKind::Push => "Push",
            TransitionKind::ZoomIn => "ZoomIn",
            TransitionKind::ZoomOut => "ZoomOut",
            TransitionKind::Spin => "Spin",
            TransitionKind::BlurDissolve => "BlurDissolve",
            TransitionKind::Slide => "Slide",
            TransitionKind::WhipPan => "WhipPan",
            TransitionKind::Glitch => "Glitch",
            TransitionKind::Flash => "Flash",
            TransitionKind::IrisIn => "IrisIn",
            TransitionKind::IrisOut => "IrisOut",
            TransitionKind::SplitHorizontal => "SplitHorizontal",
            TransitionKind::SplitVertical => "SplitVertical",
            TransitionKind::Cube => "Cube",
            TransitionKind::CrossZoom => "CrossZoom",
            TransitionKind::Ripple => "Ripple",
        }
    }
    /// The kind takes a [`Direction`].
    pub fn directed(self) -> bool {
        matches!(self, TransitionKind::Wipe | TransitionKind::Push | TransitionKind::Slide | TransitionKind::WhipPan | TransitionKind::Cube)
    }
    /// Hollistic: the kind bakes Transform keys (Position, Scale, Rotation) on its clips; a clip
    /// with a key of its own there in the overlap is left alone ([`push_warning`]).
    pub fn moves(self) -> bool {
        matches!(
            self,
            TransitionKind::Push
                | TransitionKind::ZoomIn
                | TransitionKind::ZoomOut
                | TransitionKind::Spin
                | TransitionKind::Slide
                | TransitionKind::WhipPan
                | TransitionKind::Cube
                | TransitionKind::CrossZoom
        )
    }
    /// Hollistic: how the later clip's Opacity goes over the overlap.
    pub fn fade(self) -> KindFade {
        match self {
            TransitionKind::Dissolve | TransitionKind::ZoomIn | TransitionKind::ZoomOut | TransitionKind::Ripple => KindFade::Across,
            TransitionKind::BlurDissolve => KindFade::Focus,
            TransitionKind::DipToColour => KindFade::Dip,
            TransitionKind::Glitch | TransitionKind::Flash | TransitionKind::CrossZoom => KindFade::Cut,
            _ => KindFade::Opaque,
        }
    }
    pub fn from_id(s: &str) -> Option<TransitionKind> {
        TransitionKind::ALL.into_iter().find(|k| k.id().eq_ignore_ascii_case(s) || k.label().eq_ignore_ascii_case(s))
    }
}

/// Hollistic: what a transition does to the later clip's Opacity ([`TransitionKind::fade`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindFade {
    /// It fades in over the whole overlap (a dissolve).
    Across,
    /// A dip (both clips fade in halves; [`Transition::colour`] changes it).
    Dip,
    /// Hidden up to a short fade at the middle (a tenth of the overlap): the cut of a glitch,
    /// a flash or a cross zoom.
    Cut,
    /// It fades in over the middle fifth, where both pictures are most out of focus (a lens blur).
    Focus,
    /// Opaque: the effects and keys `fx` bakes make the change.
    Opaque,
}

/// The way a Wipe or Push moves: the incoming picture travels this way (Left: it
/// enters from the right edge moving left).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    #[default]
    Left,
    Right,
    Up,
    Down,
}

impl Direction {
    pub const ALL: [Direction; 4] = [Direction::Left, Direction::Right, Direction::Up, Direction::Down];
    pub fn id(self) -> &'static str {
        match self {
            Direction::Left => "left",
            Direction::Right => "right",
            Direction::Up => "up",
            Direction::Down => "down",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Direction::Left => "Left",
            Direction::Right => "Right",
            Direction::Up => "Up",
            Direction::Down => "Down",
        }
    }
    pub fn arrow(self) -> &'static str {
        match self {
            Direction::Left => "←",
            Direction::Right => "→",
            Direction::Up => "↑",
            Direction::Down => "↓",
        }
    }
    pub fn from_id(s: &str) -> Option<Direction> {
        Direction::ALL.into_iter().find(|d| d.id().eq_ignore_ascii_case(s) || d.label().eq_ignore_ascii_case(s))
    }
    /// The unit move in comp pixels (y down).
    pub fn unit(self) -> [f64; 2] {
        match self {
            Direction::Left => [-1.0, 0.0],
            Direction::Right => [1.0, 0.0],
            Direction::Up => [0.0, -1.0],
            Direction::Down => [0.0, 1.0],
        }
    }
}

fn is_left(d: &Direction) -> bool {
    *d == Direction::Left
}

/// A transition on a clip's in edge, over its overlap with the previous clip on its track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    #[serde(default)]
    pub kind: TransitionKind,
    #[serde(default)]
    pub curve: FadeCurve,
    /// Wipe / Push only.
    #[serde(default, skip_serializing_if = "is_left")]
    pub direction: Direction,
    /// Dip only: the colour it dips through (`None`: the comp background, as before).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colour: Option<[f32; 3]>,
    /// A transition made from the clips' handles (Ripple off): how far after
    /// the incoming clip's in point the cut it stands on is, so a new length keeps the cut and
    /// Remove Transition puts it back (`None`: at the incoming in point, as one made by moving
    /// the clips or by a drop).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<Tick>,
}

/// A keyframe the bake wrote: (property path, layer time).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Baked {
    pub path: String,
    pub time: Tick,
    /// The value written; a key the user changed since is theirs and stays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// Hollistic (In / Out animations): the user's own key that was here before the bake changed
    /// it (an animation's key at the in point of a clip keyed there); put back before the next
    /// bake while the key is still the one written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand: Option<Keyframe>,
}

impl Baked {
    /// `k` (on `path`) is still the key this bake wrote.
    pub fn is(&self, path: &str, k: &Keyframe) -> bool {
        self.path == path && self.time == k.time && self.value.as_ref().is_none_or(|v| *v == k.value)
    }
}

/// A layer's Edit-mode clip metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClipMeta {
    /// Video lane of the clip's video bar (`None`: no video bar).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<u16>,
    /// Audio lane of the clip's audio bar (`None`: no audio bar).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<u16>,
    /// Clips sharing a link move, trim, split and delete together (detached audio, groups).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in: Option<Fade>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out: Option<Fade>,
    /// Transition over the overlap with the previous clip on the track (replaces `fade_in`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_in: Option<Transition>,
    /// Keys the last bake wrote.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baked: Vec<Baked>,
    /// Effect instances the bake added for a transition (Linear Wipe, Fill).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baked_fx: Vec<BakedFx>,
    /// Hollistic (In / Out animations): the In animation preset at the clip's start
    /// (`anim.applyInOut`; [`anim`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_in: Option<EdgeAnim>,
    /// Hollistic (In / Out animations): the Out animation preset at the clip's end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_out: Option<EdgeAnim>,
    /// A styled title part's own entrance keys end here (layer time): an In
    /// animation replaces them ([`anim::drop_style_edge`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_in: Option<Tick>,
    /// A styled title part's own fade-out starts here (layer time): an Out
    /// animation replaces it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_out: Option<Tick>,
    /// The clip's own Video / Audio / Lock switches while a track overrides them (hidden,
    /// muted, soloed elsewhere or locked); restored when the override ends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_video: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_audio: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_locked: Option<bool>,
}

impl ClipMeta {
    pub fn lane(&self, audio: bool) -> Option<u16> {
        if audio { self.audio } else { self.video }
    }
    pub fn set_lane(&mut self, audio: bool, lane: Option<u16>) {
        if audio {
            self.audio = lane;
        } else {
            self.video = lane;
        }
    }
}

// ---------------------------------------------------------------- classification

/// Order-sensitive layers that aren't clips: cameras, lights, nulls, and adjustment layers that
/// aren't on a video track (older projects kept them all there). They sit on the FX lane, above
/// every track.
pub fn is_fx(l: &Layer) -> bool {
    matches!(l.source, LayerSource::Camera | LayerSource::Light { .. } | LayerSource::Null) || (l.switches.adjustment && !is_adjustment_clip(l))
}

/// Adjustment clips — an adjustment layer on a video track: a clip like any other (moved,
/// trimmed, split, copied), drawn as "Adjustment layer", whose effects change every video track
/// below it for its length (the layer stack follows the tracks, so a higher track is above it).
pub fn is_adjustment_clip(l: &Layer) -> bool {
    is_adjustment_layer(l) && l.clip.as_ref().is_some_and(|c| c.video.is_some())
}

/// Adjustment clips — a layer with the adjustment switch that can sit on a video track (a
/// camera, light or null with the switch stays on the FX lane).
pub fn is_adjustment_layer(l: &Layer) -> bool {
    l.switches.adjustment && !matches!(l.source, LayerSource::Camera | LayerSource::Light { .. } | LayerSource::Null)
}

/// The layer's source has pixels and isn't an FX layer.
pub fn source_has_video(p: &Project, l: &Layer) -> bool {
    if is_fx(l) {
        return false;
    }
    match &l.source {
        LayerSource::Footage { item } => match p.item(*item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => f.has_video || f.kind == crate::FootageKind::Still || f.kind == crate::FootageKind::Sequence,
            _ => true,
        },
        s => s.is_av(),
    }
}

/// The layer's source has sound: footage with audio, or a comp that has some.
pub fn source_has_audio(p: &Project, l: &Layer) -> bool {
    fn comp_audio(p: &Project, id: ItemId, depth: usize) -> bool {
        let Some(c) = p.comp(id) else { return false };
        depth < 16 && c.layers.iter().any(|l| l.switches.audio && layer_audio(p, l, depth + 1))
    }
    fn layer_audio(p: &Project, l: &Layer, depth: usize) -> bool {
        match &l.source {
            LayerSource::Footage { item } => matches!(p.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_audio),
            LayerSource::Comp { item } => comp_audio(p, *item, depth),
            _ => false,
        }
    }
    layer_audio(p, l, 0)
}

/// The lanes a new clip of `l` gets when dropped on video lane `lane`: (video, audio). Audio-only
/// sources go to the audio lane of the same index.
pub fn lanes_for(p: &Project, l: &Layer, lane: u16) -> (Option<u16>, Option<u16>) {
    let v = source_has_video(p, l);
    let a = source_has_audio(p, l);
    (v.then_some(lane), a.then_some(lane))
}

// ---------------------------------------------------------------- display layout

/// Which part of a layer a bar shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarKind {
    Fx,
    Video,
    Audio,
}

/// One bar of the Edit timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar {
    pub layer: LayerId,
    pub kind: BarKind,
    /// Track index (0 = V1 / A1; always 0 on the FX lane).
    pub lane: u16,
    /// 0 = the track's own row; 1.. = overflow rows under it (overlaps that aren't
    /// transitions).
    pub row: u16,
    /// Placed by [`layout`], not stored: the first Edit-mode command that touches the layer
    /// stores it.
    pub virtual_lane: bool,
}

/// Where every layer of a comp shows in the Edit timeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub bars: Vec<Bar>,
    /// Rows per video track (≥ 1), index 0 = V1. At least as many as the comp has tracks.
    pub video_rows: Vec<u16>,
    pub audio_rows: Vec<u16>,
    /// FX lane rows (0 when no FX layers).
    pub fx_rows: u16,
}

impl Layout {
    pub fn bars_of(&self, l: LayerId) -> impl Iterator<Item = &Bar> {
        self.bars.iter().filter(move |b| b.layer == l)
    }
    pub fn bar(&self, l: LayerId, kind: BarKind) -> Option<&Bar> {
        self.bars.iter().find(|b| b.layer == l && b.kind == kind)
    }
}

fn overlaps(a: &Layer, b: &Layer) -> bool {
    a.in_point < b.out_point && b.in_point < a.out_point
}

/// May `later` overlap `earlier` on one lane? Only through `later`'s transition, and only over
/// `later`'s in edge.
fn transition_overlap(earlier: &Layer, later: &Layer) -> bool {
    later.clip.as_ref().is_some_and(|c| c.transition_in.is_some())
        && earlier.in_point < later.in_point
        && earlier.out_point > later.in_point
        && earlier.out_point <= later.out_point
}

fn compatible(a: &Layer, b: &Layer) -> bool {
    !overlaps(a, b) || transition_overlap(a, b) || transition_overlap(b, a)
}

#[cfg(test)]
thread_local! {
    /// The row members [`layout`] looked at (its rows' quadratic check, test).
    static ROW_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Place every layer of `comp` on a lane (display only; nothing is written).
pub fn layout(p: &Project, comp: &Comp) -> Layout {
    let edit = comp.edit.clone().unwrap_or_default();
    let n = comp.layers.len();
    // (kind, lane) → layer indices placed there.
    let mut lanes: HashMap<(BarKind, u16), Vec<usize>> = HashMap::new();
    let mut placed: Vec<(usize, BarKind, u16, bool)> = Vec::new();
    let mut fx = Vec::new();
    // Stored lanes first.
    for (i, l) in comp.layers.iter().enumerate() {
        let Some(c) = &l.clip else { continue };
        if is_bus(l) {
            continue;
        }
        if is_fx(l) {
            fx.push(i);
            continue;
        }
        if let Some(v) = c.video {
            lanes.entry((BarKind::Video, v)).or_default().push(i);
            placed.push((i, BarKind::Video, v, false));
        }
        if let Some(a) = c.audio {
            lanes.entry((BarKind::Audio, a)).or_default().push(i);
            placed.push((i, BarKind::Audio, a, false));
        }
    }
    let fits = |lanes: &HashMap<(BarKind, u16), Vec<usize>>, kind: BarKind, lane: u16, i: usize| {
        lanes.get(&(kind, lane)).is_none_or(|v| v.iter().all(|&j| !overlaps(&comp.layers[i], &comp.layers[j])))
    };
    // Untracked layers, bottom of the stack first: each goes to the lowest free video lane at or
    // above the lane of the layer below it, so lanes read in stack order.
    let mut floor = 0u16;
    for i in (0..n).rev() {
        let l = &comp.layers[i];
        if l.clip.is_some() || is_bus(l) {
            continue;
        }
        if is_fx(l) {
            fx.push(i);
            continue;
        }
        let mut vlane = None;
        // The switches pick the bars (an imported A/V pair, Video off on the audio
        // layer and Audio off on the video one, shows one bar each); a layer always keeps one.
        let (has_v, has_a) = (source_has_video(p, l), source_has_audio(p, l));
        let show_v = has_v && (l.switches.video || !(has_a && l.switches.audio));
        let show_a = has_a && (l.switches.audio || !show_v);
        if show_v {
            let mut lane = floor;
            while !fits(&lanes, BarKind::Video, lane, i) {
                lane += 1;
            }
            floor = lane;
            lanes.entry((BarKind::Video, lane)).or_default().push(i);
            placed.push((i, BarKind::Video, lane, true));
            vlane = Some(lane);
        }
        if show_a {
            let mut lane = vlane.filter(|&v| fits(&lanes, BarKind::Audio, v, i)).unwrap_or(0);
            while !fits(&lanes, BarKind::Audio, lane, i) {
                lane += 1;
            }
            lanes.entry((BarKind::Audio, lane)).or_default().push(i);
            placed.push((i, BarKind::Audio, lane, true));
        }
    }
    // Rows: within a lane, earliest first; each clip takes the first row it's compatible with.
    let mut rows: HashMap<(usize, BarKind), u16> = HashMap::new();
    for ((kind, _), idx) in &lanes {
        let mut v = idx.clone();
        v.sort_by_key(|&i| (comp.layers[i].in_point, i));
        let mut by_row: Vec<Vec<usize>> = Vec::new();
        for i in v {
            // A row keeps only the clips still running at this clip's in point:
            // one that ended there can't overlap it or any later one (they start no earlier), so
            // it is compatible with all of them. Checking every earlier clip of the row made this
            // quadratic (~50-100 ms per revision on a two-hour Single-word caption track).
            for row in &mut by_row {
                row.retain(|&j| comp.layers[j].out_point > comp.layers[i].in_point);
            }
            #[cfg(test)]
            ROW_CHECKS.with(|c| c.set(c.get() + by_row.iter().map(Vec::len).sum::<usize>()));
            let r = by_row.iter().position(|row| row.iter().all(|&j| compatible(&comp.layers[i], &comp.layers[j]))).unwrap_or(by_row.len());
            if r == by_row.len() {
                by_row.push(vec![]);
            }
            by_row[r].push(i);
            rows.insert((i, *kind), r as u16);
        }
    }
    let mut out = Layout::default();
    let mut vrows = vec![1u16; edit.video_tracks.len().max(1)];
    let mut arows = vec![1u16; edit.audio_tracks.len().max(1)];
    for (i, kind, lane, virt) in placed {
        let row = rows.get(&(i, kind)).copied().unwrap_or(0);
        let r = if kind == BarKind::Audio { &mut arows } else { &mut vrows };
        if r.len() <= lane as usize {
            r.resize(lane as usize + 1, 1);
        }
        r[lane as usize] = r[lane as usize].max(row + 1);
        out.bars.push(Bar { layer: comp.layers[i].id, kind, lane, row, virtual_lane: virt });
    }
    // The FX lane: one row per overlapping group, top of the stack first.
    fx.sort_unstable();
    let mut fx_rows: Vec<Vec<usize>> = Vec::new();
    for i in fx {
        let r = fx_rows.iter().position(|row| row.iter().all(|&j| !overlaps(&comp.layers[i], &comp.layers[j]))).unwrap_or(fx_rows.len());
        if r == fx_rows.len() {
            fx_rows.push(vec![]);
        }
        fx_rows[r].push(i);
        let virt = comp.layers[i].clip.is_none();
        out.bars.push(Bar { layer: comp.layers[i].id, kind: BarKind::Fx, lane: 0, row: r as u16, virtual_lane: virt });
    }
    out.fx_rows = fx_rows.len() as u16;
    out.video_rows = vrows;
    out.audio_rows = arows;
    out
}

/// Store the lanes [`layout`] shows for `ids` (the layers an Edit-mode command is about to
/// touch), so they stop being virtual. Overflow placements are kept on their track; FX layers
/// stay untracked.
pub fn persist(p: &Project, comp: &mut Comp, ids: &[LayerId]) {
    let lay = layout(p, comp);
    for id in ids {
        let Some(l) = comp.layer(*id) else { continue };
        // FX layers without a lane keep their place in the stack (an adjustment layer affects
        // what's below it).
        if l.clip.is_some() || is_fx(l) {
            continue;
        }
        let mut meta = ClipMeta::default();
        for b in lay.bars_of(*id) {
            match b.kind {
                BarKind::Video => meta.video = Some(b.lane),
                BarKind::Audio => meta.audio = Some(b.lane),
                BarKind::Fx => {}
            }
        }
        if let Some(l) = comp.layer_mut(*id) {
            l.clip = Some(meta);
        }
    }
}

/// Persist every layer and move clips off overflow rows onto the nearest track above with
/// room (new tracks when needed): Edit ▸ Tidy Tracks.
pub fn tidy(p: &Project, comp: &mut Comp) {
    let ids: Vec<LayerId> = comp.layers.iter().map(|l| l.id).collect();
    persist(p, comp, &ids);
    loop {
        let lay = layout(p, comp);
        // Caption clips stay on their lane (overlapping pages of a transition take its overflow row).
        let Some(b) = lay.bars.iter().find(|b| b.row > 0 && b.kind != BarKind::Fx && !comp.layer(b.layer).is_some_and(|l| l.caption.is_some())).copied() else {
            break;
        };
        let audio = b.kind == BarKind::Audio;
        let Some(i) = comp.layers.iter().position(|l| l.id == b.layer) else { break };
        let mut lane = b.lane + 1;
        loop {
            let clash = comp
                .layers
                .iter()
                .enumerate()
                .any(|(j, o)| j != i && o.clip.as_ref().and_then(|c| c.lane(audio)) == Some(lane) && !is_fx(o) && !compatible(&comp.layers[i], o));
            if !clash {
                break;
            }
            lane += 1;
        }
        if let Some(c) = comp.layers[i].clip.as_mut() {
            c.set_lane(audio, Some(lane));
        }
        if let Some(e) = comp.edit.as_mut() {
            e.ensure(audio, lane);
        }
    }
}

// ---------------------------------------------------------------- normalise

/// Create missing tracks and derive the stacking order of the clips from their lanes. Layers
/// without [`ClipMeta`] keep their places; clips are sorted among the places clips held.
pub fn normalise(comp: &mut Comp) {
    let Some(mut edit) = comp.edit.take() else { return };
    for l in &comp.layers {
        if let Some(c) = &l.clip {
            if let Some(v) = c.video {
                edit.ensure(false, v);
            }
            if let Some(a) = c.audio {
                edit.ensure(true, a);
            }
        }
    }
    comp.edit = Some(edit);
    // Clips never cross an untracked FX layer (an adjustment layer affects what's below it):
    // each run between two of them is sorted on its own.
    let mut runs: Vec<Vec<usize>> = vec![vec![]];
    for (i, l) in comp.layers.iter().enumerate() {
        if l.clip.is_some() {
            if let Some(r) = runs.last_mut() {
                r.push(i);
            }
        } else if is_fx(l) {
            runs.push(vec![]);
        }
    }
    for slots in runs {
        sort_slots(comp, &slots);
    }
}

/// Sort the clips in `slots` (indices into the stack) into lane order, in those same slots.
fn sort_slots(comp: &mut Comp, slots: &[usize]) {
    if slots.len() < 2 {
        return;
    }
    // (group, -lane, -in, original index): FX, then video lanes from the top down (later
    // above earlier), then clips without a video bar.
    let key = |i: usize| {
        let l = &comp.layers[i];
        let c = l.clip.as_ref();
        if is_fx(l) {
            (0, 0i64, 0i64, i)
        } else if let Some(v) = c.and_then(|c| c.video) {
            (1, -(v as i64), -l.in_point.0, i)
        } else {
            (2, 0, 0, i)
        }
    };
    let mut order = slots.to_vec();
    order.sort_by_key(|&i| key(i));
    if order == slots {
        return;
    }
    let mut taken: Vec<Option<Layer>> = comp.layers.drain(..).map(Some).collect();
    let picked: Vec<Layer> = order.iter().filter_map(|&i| taken[i].take()).collect();
    for (slot, l) in slots.iter().zip(picked) {
        taken[*slot] = Some(l);
    }
    comp.layers = taken.into_iter().flatten().collect();
}

// ---------------------------------------------------------------- sync

/// Keep every changed sequence consistent after an edit (see the module docs). Comps that are
/// the same `Arc` as in `before` are skipped.
pub fn sync(before: &Project, p: &mut Project) {
    sync_with(before, p, None);
}

/// [`sync`], with `make` adding the effect instances transitions bake ([`bake_fx`]).
pub fn sync_with(before: &Project, p: &mut Project, make: Option<FxMaker>) {
    let changed: Vec<ItemId> = p
        .items
        .iter()
        .filter_map(|(id, it)| match &it.kind {
            ItemKind::Comp(c) if c.edit.is_some() => {
                let same = matches!(before.items.get(id).map(|b| &b.kind), Some(ItemKind::Comp(o)) if std::sync::Arc::ptr_eq(o, c));
                (!same).then_some(*id)
            }
            _ => None,
        })
        .collect();
    for cid in changed {
        let prior: HashMap<LayerId, Option<u64>> =
            before.comp(cid).map(|c| c.layers.iter().map(|l| (l.id, l.clip.as_ref().and_then(|m| m.link))).collect()).unwrap_or_default();
        // Layer-view edits of a sequence that already was one follow the tracks.
        let layer_view = before.comp(cid).filter(|c| c.edit.is_some()).map(|bc| (bc, new_layer_sources(p, cid, &prior)));
        let mut next = p.next_id;
        let Some(comp) = p.comp_mut(cid) else { continue };
        if let Some((bc, av)) = &layer_view {
            let adopted = adopt_new_layers(comp, av);
            if follow_stack(bc, comp) | adopted {
                normalise(comp);
            }
        }
        fix_links(comp, &prior, &mut next);
        sync_comp(comp);
        bake_fx(comp, &mut next, make);
        p.next_id = next;
    }
}

/// New layers (pasted, duplicated, split) that carry a link group that already existed get a
/// new group of their own.
fn fix_links(comp: &mut Comp, prior: &HashMap<LayerId, Option<u64>>, next: &mut u64) {
    let existing: HashSet<u64> = prior.values().flatten().copied().collect();
    let mut remap: BTreeMap<u64, u64> = BTreeMap::new();
    for l in comp.layers.iter_mut_where(|l| !prior.contains_key(&l.id)) {
        let Some(c) = l.clip.as_mut() else { continue };
        let Some(k) = c.link else { continue };
        if existing.contains(&k) {
            let n = *remap.entry(k).or_insert_with(|| {
                let n = *next;
                *next += 1;
                n
            });
            c.link = Some(n);
        }
    }
}

/// Transitions, track switches, bakes and the duration of one sequence.
pub fn sync_comp(comp: &mut Comp) {
    let Some(mut edit) = comp.edit.take() else { return };
    for l in &comp.layers {
        if let Some(c) = &l.clip {
            if let Some(v) = c.video {
                edit.ensure(false, v);
            }
            if let Some(a) = c.audio {
                edit.ensure(true, a);
            }
        }
    }
    // A transition whose overlap is gone stays as inert metadata here (it bakes nothing): a drag
    // passing through doesn't lose it. Edit-mode commands clear it (`drop_lost_transitions`).
    apply_track_switches(comp, &edit);
    bake_comp(comp);
    comp.edit = Some(edit);
    // A bus spans the sequence (its in / out points are ignored by the mixdown; this
    // keeps its Layer-view bar honest).
    let end = comp.duration;
    for l in comp.layers.iter_mut_where(|l| is_bus(l) && (l.in_point != Tick::ZERO || l.out_point != end)) {
        l.in_point = Tick::ZERO;
        l.out_point = end;
    }
}

// ---------------------------------------------------------------- Layer-view edits

/// `a` and `b` can't share a lane: they overlap, and not through a transition.
pub fn clashes(a: &Layer, b: &Layer) -> bool {
    !compatible(a, b)
}

/// No clip but `skip` is on video (or audio) lane `lane` during `[a, b)`.
fn lane_free(comp: &Comp, audio: bool, lane: u16, a: Tick, b: Tick, skip: LayerId) -> bool {
    comp.layers.iter().all(|o| o.id == skip || is_fx(o) || o.clip.as_ref().and_then(|c| c.lane(audio)) != Some(lane) || !(o.in_point < b && a < o.out_point))
}

fn lane_locked(comp: &Comp, audio: bool, lane: u16) -> bool {
    comp.edit.as_ref().and_then(|e| e.tracks(audio).get(lane as usize)).is_some_and(|t| t.locked)
}

fn track_count(comp: &Comp, audio: bool) -> u16 {
    let stored = comp.layers.iter().filter_map(|l| l.clip.as_ref()?.lane(audio)).map(|v| v.saturating_add(1)).max().unwrap_or(0);
    let listed = comp.edit.as_ref().map_or(0, |e| e.tracks(audio).len()).min(u16::MAX as usize) as u16;
    stored.max(listed)
}

/// The lowest unlocked video (or audio) lane at or above `from` with room for
/// `[a, b)` (a new track on top when every one is busy). `skip`: the clip being placed.
pub fn free_lane_from(comp: &Comp, audio: bool, from: u16, a: Tick, b: Tick, skip: LayerId) -> u16 {
    let top = track_count(comp, audio).max(from);
    (from..=top).find(|&v| lane_free(comp, audio, v, a, b, skip) && !lane_locked(comp, audio, v)).unwrap_or(top)
}

/// Insert a track at `at` (later lanes move up by one), as Add Track does.
pub fn insert_track(comp: &mut Comp, audio: bool, at: u16) {
    let n = track_count(comp, audio);
    let Some(e) = comp.edit.as_mut() else { return };
    if n > 0 {
        e.ensure(audio, n - 1);
    }
    let at = at.min(n);
    let name = format!("{}{}", if audio { "A" } else { "V" }, u32::from(n) + 1);
    e.tracks_mut(audio).insert(at as usize, Track::new(&name));
    for l in &mut comp.layers {
        if let Some(m) = l.clip.as_mut()
            && let Some(v) = m.lane(audio)
            && v >= at
        {
            m.set_lane(audio, Some(v.saturating_add(1)));
        }
    }
}

/// The video lanes `comp.layers[i]` may take for its place in the stack: above
/// every video clip under it that it overlaps (`lo`), below every one over it (`hi`, exclusive;
/// `None` when nothing it overlaps is over it).
fn stack_window(comp: &Comp, i: usize) -> (u16, Option<u16>) {
    let Some(m) = comp.layers.get(i) else { return (0, None) };
    let mut lo = 0u16;
    let mut hi: Option<u16> = None;
    for (j, o) in comp.layers.iter().enumerate() {
        if j == i || is_fx(o) || !overlaps(m, o) {
            continue;
        }
        let Some(v) = o.clip.as_ref().and_then(|c| c.video) else { continue };
        if j > i {
            lo = lo.max(v.saturating_add(1));
        } else {
            hi = Some(hi.map_or(v, |h| h.min(v)));
        }
    }
    (lo, hi)
}

/// `top` stacked over `bottom` is the order [`normalise`] gives their video lanes
/// (a higher lane, or the same lane and a later start).
fn stacked_as_lanes(top: &Layer, bottom: &Layer) -> bool {
    match (top.clip.as_ref().and_then(|c| c.video), bottom.clip.as_ref().and_then(|c| c.video)) {
        (Some(t), Some(b)) => t > b || (t == b && top.in_point >= bottom.in_point),
        _ => true,
    }
}

/// Positions (in `v`) of one longest increasing run of `v`'s values.
fn longest_increasing(v: &[usize]) -> HashSet<usize> {
    let mut tails: Vec<usize> = vec![];
    let mut prev: Vec<Option<usize>> = vec![None; v.len()];
    for (k, &x) in v.iter().enumerate() {
        let pos = tails.partition_point(|&t| v.get(t).is_some_and(|&y| y < x));
        if let Some(p) = prev.get_mut(k) {
            *p = pos.checked_sub(1).and_then(|q| tails.get(q).copied());
        }
        if pos == tails.len() {
            tails.push(k);
        } else if let Some(t) = tails.get_mut(pos) {
            *t = k;
        }
    }
    let mut out = HashSet::new();
    let mut cur = tails.last().copied();
    while let Some(k) = cur {
        if !out.insert(k) {
            break;
        }
        cur = prev.get(k).copied().flatten();
    }
    out
}

/// A Layer-view reorder (Layer ▸ Arrange, a stack drag) that put a clip over
/// or under a clip it overlaps in time, against their lanes, moves it to the nearest video track
/// that keeps the new order and has room at its time (a new track when none has), so the next
/// Edit-mode command's [`normalise`] doesn't undo it. The clips that moved are the ones outside
/// the longest run that kept its order. Edit-mode commands leave the stack in lane order, so this
/// does nothing after them. Audio lanes don't change. True when a lane changed.
fn follow_stack(before: &Comp, comp: &mut Comp) -> bool {
    let old: HashMap<LayerId, usize> = before.layers.iter().enumerate().map(|(i, l)| (l.id, i)).collect();
    let common: Vec<(usize, LayerId)> = comp.layers.iter().filter_map(|l| old.get(&l.id).map(|&o| (o, l.id))).collect();
    if common.windows(2).all(|w| w[0].0 < w[1].0) {
        return false;
    }
    let keep = longest_increasing(&common.iter().map(|c| c.0).collect::<Vec<_>>());
    let moved: HashSet<LayerId> = common.iter().enumerate().filter(|(k, _)| !keep.contains(k)).map(|(_, c)| c.1).collect();
    let mut changed = false;
    // Bottom of the stack first: a clip placed lower is in place for the ones over it.
    for i in (0..comp.layers.len()).rev() {
        let Some(m) = comp.layers.get(i) else { continue };
        if !moved.contains(&m.id) || m.caption.is_some() || m.switches.locked || is_fx(m) {
            continue;
        }
        let (Some(lane), Some(&mo)) = (m.clip.as_ref().and_then(|c| c.video), old.get(&m.id)) else { continue };
        let wrong = comp.layers.iter().enumerate().any(|(j, o)| {
            j != i
                && !is_fx(o)
                && overlaps(m, o)
                && o.clip.as_ref().and_then(|c| c.video).is_some()
                && old.get(&o.id).is_some_and(|&oo| (oo < mo) != (j < i))
                && !(if j > i { stacked_as_lanes(m, o) } else { stacked_as_lanes(o, m) })
        });
        if !wrong {
            continue;
        }
        let (id, a, b) = (m.id, m.in_point, m.out_point);
        let (lo, hi) = stack_window(comp, i);
        let top = hi.unwrap_or_else(|| track_count(comp, false).max(lo).saturating_add(1));
        let pick =
            (lo..top).filter(|&v| lane_free(comp, false, v, a, b, id) && !lane_locked(comp, false, v)).min_by_key(|&v| (i32::from(v) - i32::from(lane)).abs());
        let new = match pick {
            Some(v) => v,
            None => {
                insert_track(comp, false, lo);
                lo
            }
        };
        if let Some(c) = comp.layers.get_mut(i).and_then(|l| l.clip.as_mut()) {
            c.video = Some(new);
        }
        if let Some(e) = comp.edit.as_mut() {
            e.ensure(false, new);
        }
        changed = true;
    }
    changed
}

/// (has a picture, has sound) of each layer of `cid` that is new since `prior`
/// and isn't a clip yet.
fn new_layer_sources(p: &Project, cid: ItemId, prior: &HashMap<LayerId, Option<u64>>) -> HashMap<LayerId, (bool, bool)> {
    let Some(c) = p.comp(cid) else { return HashMap::new() };
    c.layers
        .iter()
        .filter(|l| l.clip.is_none() && !prior.contains_key(&l.id))
        .map(|l| (l.id, if is_adjustment_layer(l) { (!copy_of_fx(c, l, prior), false) } else { (source_has_video(p, l), source_has_audio(p, l)) })) // Adjustment clips
        .collect()
}

/// Adjustment clips — `l` (new) is a piece or copy of an adjustment layer that stays on the
/// FX lane (an older project's): a split, paste or duplicate of it stays there too.
fn copy_of_fx(c: &Comp, l: &Layer, prior: &HashMap<LayerId, Option<u64>>) -> bool {
    c.layers.iter().any(|o| o.id != l.id && prior.contains_key(&o.id) && is_fx(o) && is_adjustment_layer(o) && o.source == l.source)
}

/// Layers made in a sequence outside the Edit-mode commands (Layer ▸ New, a
/// drop on the Layer view, a paste, the AI and audio tools) become clips: the picture on the
/// lowest free video track that keeps the layer's place in the stack (else the lowest free one
/// over the clips under it), the sound on its video lane's audio track when free (else the
/// lowest free one), and the sequence grows to fit them. FX layers (adjustment, camera, light,
/// null) stay untracked above the tracks, as `clip.addLayer` leaves them. No track is inserted
/// between others (a command that made the layer may have chosen its lane already). `av`: the
/// new layers' (picture, sound). True when one became a clip.
fn adopt_new_layers(comp: &mut Comp, av: &HashMap<LayerId, (bool, bool)>) -> bool {
    if av.is_empty() {
        return false;
    }
    let mut changed = false;
    for i in (0..comp.layers.len()).rev() {
        let Some(l) = comp.layers.get(i) else { continue };
        let Some(&(video, audio)) = av.get(&l.id) else { continue };
        // Adjustment clips — a new adjustment layer becomes a clip too, on the video track
        // that keeps its place in the stack (it changes what is below it).
        if l.clip.is_some() || l.caption.is_some() || (is_fx(l) && !is_adjustment_layer(l)) {
            continue;
        }
        let (id, a, b) = (l.id, l.in_point, l.out_point);
        let mut meta = ClipMeta::default();
        if video {
            let (lo, hi) = stack_window(comp, i);
            let fits = |v: u16| lane_free(comp, false, v, a, b, id) && !lane_locked(comp, false, v);
            let n = track_count(comp, false).max(lo);
            meta.video = Some((lo..hi.unwrap_or(n.saturating_add(1))).find(|&v| fits(v)).unwrap_or_else(|| free_lane_from(comp, false, lo, a, b, id)));
        }
        if audio {
            let start = meta.video.filter(|&v| lane_free(comp, true, v, a, b, id) && !lane_locked(comp, true, v)).unwrap_or(0);
            meta.audio = Some(free_lane_from(comp, true, start, a, b, id));
        }
        if meta.video.is_none() && meta.audio.is_none() {
            continue;
        }
        if let Some(e) = comp.edit.as_mut() {
            for (aud, v) in [(false, meta.video), (true, meta.audio)] {
                if let Some(v) = v {
                    e.ensure(aud, v);
                }
            }
        }
        if let Some(l) = comp.layers.get_mut(i) {
            l.clip = Some(meta);
        }
        if b > comp.duration {
            if comp.work_area.1 >= comp.duration {
                comp.work_area.1 = b;
            }
            comp.duration = b;
        }
        changed = true;
    }
    changed
}

/// Drop the tracks past the first `video` / `audio` that no clip uses (from the
/// top down; a caption track stays): a command that made a layer (which then became a clip on a
/// new track) and placed it itself leaves no empty track behind.
pub fn drop_new_empty_tracks(comp: &mut Comp, video: usize, audio: usize) {
    for (aud, keep) in [(false, video), (true, audio)] {
        loop {
            let Some(e) = comp.edit.as_ref() else { return };
            let n = e.tracks(aud).len();
            if n <= keep.max(1) || e.tracks(aud).last().is_some_and(|t| t.captions.is_some()) {
                break;
            }
            let last = (n - 1) as u16;
            if comp.layers.iter().any(|l| l.clip.as_ref().and_then(|c| c.lane(aud)) == Some(last)) {
                break;
            }
            if let Some(e) = comp.edit.as_mut() {
                e.tracks_mut(aud).pop();
            }
        }
    }
}

/// The clip's own Video / Audio / Lock switches back (no track holds them any more),
/// as when it leaves a hidden, muted or locked track.
pub fn restore_own_switches(l: &mut Layer) {
    let Some(c) = l.clip.as_mut() else { return };
    if let Some(v) = c.own_video.take() {
        l.switches.video = v;
    }
    if let Some(v) = c.own_audio.take() {
        l.switches.audio = v;
    }
    if let Some(v) = c.own_locked.take() {
        l.switches.locked = v;
    }
}

/// The track layout of a sequence made of `layers`, clips of a sequence with
/// layout `outer` (Pre-compose): the tracks up to the highest lane they use (at least one of
/// each), named, sized and with the volume they had, every track switch (hide, mute, solo, lock)
/// off; the editing options are `outer`'s.
pub fn nested_layout(outer: &EditLayout, layers: &[Layer]) -> EditLayout {
    let mut e = EditLayout { video_tracks: vec![], audio_tracks: vec![], ..outer.clone() };
    for audio in [false, true] {
        let used = layers.iter().filter_map(|l| l.clip.as_ref()?.lane(audio)).max();
        let n = used.map_or(1, |u| usize::from(u) + 1);
        for k in 0..n {
            let mut t = outer.tracks(audio).get(k).cloned().unwrap_or_else(|| Track::new(&format!("{}{}", if audio { "A" } else { "V" }, k + 1)));
            t.off = false;
            t.solo = false;
            t.locked = false;
            t.captions = None;
            e.tracks_mut(audio).push(t);
        }
    }
    e
}

/// The end of a sequence's last clip (None: not a sequence, or no clips yet).
pub fn content_end(comp: &Comp) -> Option<Tick> {
    comp.edit.as_ref()?;
    comp.layers.iter().filter(|l| l.clip.is_some()).map(|l| l.out_point).max().filter(|e| *e > Tick::ZERO)
}

/// The first clip's start and the last clip's end of a sequence (None: not a
/// sequence, or no clips yet).
pub fn content_span(comp: &Comp) -> Option<(Tick, Tick)> {
    let end = content_end(comp)?;
    let start = comp.layers.iter().filter(|l| l.clip.is_some()).map(|l| l.in_point).min()?;
    Some((start.max(Tick::ZERO).min(end), end))
}

/// Grow the sequence to fit its clips; the work area follows when it ended at the old end
/// (Edit-mode commands; Composition Settings may still shorten it).
pub fn grow(comp: &mut Comp) {
    let end = comp.layers.iter().filter(|l| l.clip.is_some()).map(|l| l.out_point).max().unwrap_or(Tick::ZERO);
    if end > comp.duration {
        if comp.work_area.1 >= comp.duration {
            comp.work_area.1 = end;
        }
        comp.duration = end;
    }
}

/// Index of the clip whose overlap with `comp.layers[b]`'s in edge a transition on `b` covers,
/// on the video (or audio) lane.
pub fn partner(comp: &Comp, b: usize, audio: bool) -> Option<usize> {
    let lb = comp.layers.get(b)?;
    let lane = lb.clip.as_ref()?.lane(audio)?;
    comp.layers
        .iter()
        .enumerate()
        .filter(|(i, a)| {
            *i != b
                && a.clip.as_ref().and_then(|c| c.lane(audio)) == Some(lane)
                && a.in_point < lb.in_point
                && a.out_point > lb.in_point
                && a.out_point <= lb.out_point
        })
        .max_by_key(|(_, a)| (a.in_point, a.out_point))
        .map(|(i, _)| i)
}

/// The overlap of a transition on `b` with its partner `a`, in comp time.
fn overlap_span(a: &Layer, b: &Layer) -> (Tick, Tick) {
    (b.in_point, a.out_point.min(b.out_point))
}

/// Clear transitions whose overlap is gone.
pub fn drop_lost_transitions(comp: &mut Comp) {
    let lost: Vec<usize> = (0..comp.layers.len())
        .filter(|&i| {
            comp.layers[i].clip.as_ref().is_some_and(|c| c.transition_in.is_some()) && partner(comp, i, false).is_none() && partner(comp, i, true).is_none()
        })
        .collect();
    for i in lost {
        if let Some(c) = comp.layers[i].clip.as_mut() {
            c.transition_in = None;
        }
    }
}

/// `switch` forced to `forced` while `on`, the clip's own value kept in `own` and restored after.
fn override_switch(switch: &mut bool, own: &mut Option<bool>, on: bool, forced: bool) {
    if on {
        if own.is_none() {
            *own = Some(*switch);
        }
        *switch = forced;
    } else if let Some(v) = own.take() {
        *switch = v;
    }
}

/// Whether `l`'s sound plays once the sequence sync has applied the audio
/// track switches (as [`apply_track_switches`] sets `switches.audio`): a sync that runs before it
/// in the same edit (captions) sees a track turned off or on, or a clip moved to such a track.
pub fn audio_on(comp: &Comp, l: &Layer) -> bool {
    let (Some(edit), Some(c)) = (&comp.edit, &l.clip) else { return l.switches.audio };
    if c.audio.is_none() && c.own_audio.is_none() {
        return l.switches.audio;
    }
    let solo = edit.audio_tracks.iter().any(|t| t.solo);
    let off = c.audio.and_then(|i| edit.audio_tracks.get(i as usize)).is_some_and(|t| t.off || (solo && !t.solo));
    !off && c.own_audio.unwrap_or(l.switches.audio)
}

/// Why a track holds a clip's Video / Audio switch off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideWhy {
    /// The track is hidden / muted.
    Off,
    /// Another track is soloed.
    Solo,
}

/// Whether a track forces `l`'s Video (`audio` false) or Audio switch off right
/// now (the state [`apply_track_switches`] holds in `own_video` / `own_audio`), and which track
/// does it: `(why, track name)`. The clip's own switch changes come back when the track does.
pub fn override_of(comp: &Comp, l: &Layer, audio: bool) -> Option<(OverrideWhy, String)> {
    let (edit, c) = (comp.edit.as_ref()?, l.clip.as_ref()?);
    let tracks = edit.tracks(audio);
    let t = tracks.get(c.lane(audio)? as usize)?;
    let solo = tracks.iter().any(|t| t.solo);
    if t.off {
        Some((OverrideWhy::Off, t.name.clone()))
    } else if solo && !t.solo {
        Some((OverrideWhy::Solo, t.name.clone()))
    } else {
        None
    }
}

/// The frame rate of the footage under a clip (`None` for stills, audio, solids,
/// comps and anything else without a frame rate of its own). The source frame is the floor of
/// source time at this rate, so a rate that differs from the sequence's judders.
pub fn footage_fps(p: &Project, l: &Layer) -> Option<f64> {
    let LayerSource::Footage { item } = &l.source else { return None };
    match p.item(*item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if f.has_video && matches!(f.kind, crate::FootageKind::Video | crate::FootageKind::Sequence) => {
            Some(f.frame_rate.as_f64()).filter(|v| v.is_finite() && *v > 0.0)
        }
        _ => None,
    }
}

/// Footage at `fps` doesn't play in step with a sequence at `seq_fps` (beyond 0.01).
pub fn rate_mismatch(fps: f64, seq_fps: f64) -> bool {
    (fps - seq_fps).abs() > 0.01
}

/// The clip's static Audio Levels in dB (left channel); `None` without the property.
pub fn level_db(l: &Layer) -> Option<f64> {
    match &l.props.prop(LEVELS)?.value {
        Value::Vec2(v) => Some(v[0]),
        Value::Scalar(v) => Some(*v),
        _ => None,
    }
}

/// A clip's playback speed in percent (100 = normal; `stretch` is the length
/// percent, so 200 % length plays at 50 %). Reverse clips report their magnitude.
pub fn speed_percent(l: &Layer) -> f64 {
    10_000.0 / l.stretch.abs().max(1e-6)
}

/// Snap the sequence to its (new) frame rate after Composition Settings changed
/// it: clip in / out points, fade lengths, the default transition length and the comp's
/// duration and work area move to the nearest frame. Source offsets (`start_time`) stay, so
/// a clip keeps its footage; the snap is a pure function of the tick, so linked clips that had
/// equal edges still have equal edges, and a transition (its overlap is the earlier clip's out
/// minus the later clip's in) stays within one frame of its length. Every clip keeps at least a
/// frame. Not a sequence: nothing.
pub fn resnap(comp: &mut Comp) {
    let Some(mut edit) = comp.edit.take() else { return };
    let fr = comp.frame_rate;
    let frame = fr.frame_duration();
    for l in &mut comp.layers {
        if l.clip.is_none() {
            continue;
        }
        l.in_point = fr.snap_nearest(l.in_point).max(Tick::ZERO);
        l.out_point = fr.snap_nearest(l.out_point).max(l.in_point + frame);
        let len = l.out_point - l.in_point;
        if let Some(c) = l.clip.as_mut() {
            for f in [&mut c.fade_in, &mut c.fade_out].into_iter().flatten() {
                if f.len > Tick::ZERO {
                    f.len = fr.snap_nearest(f.len).max(frame).min(len);
                }
            }
        }
    }
    edit.default_transition = fr.snap_nearest(edit.default_transition).max(frame);
    comp.edit = Some(edit);
    comp.duration = fr.snap_nearest(comp.duration).max(frame);
    let end = comp.work_area.1.min(comp.duration);
    comp.work_area = (fr.snap_nearest(comp.work_area.0).max(Tick::ZERO).min((end - frame).max(Tick::ZERO)), fr.snap_nearest(end).max(frame).min(comp.duration));
    // A short overlap can snap to nothing at a coarser rate; its transition
    // goes, as after any edit (an inert one kept the clip's Fade In greyed out).
    drop_lost_transitions(comp);
}

fn apply_track_switches(comp: &mut Comp, edit: &EditLayout) {
    let v_solo = edit.video_tracks.iter().any(|t| t.solo);
    let a_solo = edit.audio_tracks.iter().any(|t| t.solo);
    let off = |tracks: &[Track], solo: bool, lane: Option<u16>| lane.and_then(|i| tracks.get(i as usize)).is_some_and(|t| t.off || (solo && !t.solo));
    let locked = |tracks: &[Track], lane: Option<u16>| lane.and_then(|i| tracks.get(i as usize)).is_some_and(|t| t.locked);
    // Hollistic: worked out on a copy of the switches; only a layer they change is copied (the
    // rest stay shared with the undo state: every comp is a sequence now).
    for i in 0..comp.layers.len() {
        let Some((sw, c)) = comp.layers.get(i).and_then(|l| Some((l.switches.clone(), l.clip.clone()?))) else { continue };
        let (mut sw2, mut c2) = (sw.clone(), c.clone());
        if c2.video.is_some() || c2.own_video.is_some() {
            override_switch(&mut sw2.video, &mut c2.own_video, off(&edit.video_tracks, v_solo, c2.video), false);
        }
        if c2.audio.is_some() || c2.own_audio.is_some() {
            override_switch(&mut sw2.audio, &mut c2.own_audio, off(&edit.audio_tracks, a_solo, c2.audio), false);
        }
        let lock = locked(&edit.video_tracks, c2.video) || locked(&edit.audio_tracks, c2.audio);
        override_switch(&mut sw2.locked, &mut c2.own_locked, lock, true);
        if (sw2 != sw || c2 != c)
            && let Some(l) = comp.layers.get_mut(i)
        {
            l.switches = sw2;
            l.clip = Some(c2);
        }
    }
}

// ---------------------------------------------------------------- bake

/// A ramp of a clip's Opacity or Audio Levels between comp times `a` < `b`: `up` from silence /
/// transparent to the clip's own value, else down to it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ramp {
    a: Tick,
    b: Tick,
    up: bool,
    curve: FadeCurve,
}

/// Every clip's (video ramps, audio ramps) from its fades and the transitions it takes part in.
fn ramps(comp: &Comp) -> Vec<(Vec<Ramp>, Vec<Ramp>)> {
    let mut out: Vec<(Vec<Ramp>, Vec<Ramp>)> = vec![(vec![], vec![]); comp.layers.len()];
    let covered: HashSet<usize> = (0..comp.layers.len())
        .filter(|&i| comp.layers[i].clip.as_ref().is_some_and(|c| c.transition_in.is_some()))
        .flat_map(|i| [partner(comp, i, false), partner(comp, i, true)])
        .flatten()
        .collect();
    for (i, l) in comp.layers.iter().enumerate() {
        let Some(c) = &l.clip else { continue };
        let dur = l.out_point - l.in_point;
        if dur <= Tick::ZERO {
            continue;
        }
        let trans = c.transition_in.filter(|_| partner(comp, i, false).is_some() || partner(comp, i, true).is_some());
        // Its tail is under the next clip's transition: that ramp replaces the fade out.
        let fout = if covered.contains(&i) { None } else { c.fade_out };
        let fin = if trans.is_some() { None } else { c.fade_in };
        // Fades longer than the clip together share it in proportion.
        let (mut li, mut lo) = (fin.map(|f| f.len).unwrap_or(Tick::ZERO).max(Tick::ZERO), fout.map(|f| f.len).unwrap_or(Tick::ZERO).max(Tick::ZERO));
        if li + lo > dur {
            let total = (li + lo).0 as f64;
            li = Tick((li.0 as f64 * dur.0 as f64 / total) as i64);
            lo = dur - li;
        }
        if let Some(f) = fin.filter(|_| li > Tick::ZERO) {
            let r = Ramp { a: l.in_point, b: l.in_point + li, up: true, curve: f.curve };
            if f.video {
                out[i].0.push(r);
            }
            if f.audio {
                out[i].1.push(r);
            }
        }
        if let Some(f) = fout.filter(|_| lo > Tick::ZERO) {
            let r = Ramp { a: l.out_point - lo, b: l.out_point, up: false, curve: f.curve };
            if f.video {
                out[i].0.push(r);
            }
            if f.audio {
                out[i].1.push(r);
            }
        }
        let Some(t) = trans else { continue };
        for audio in [false, true] {
            let Some(j) = partner(comp, i, audio) else { continue };
            let (a, b) = overlap_span(&comp.layers[j], l);
            if b <= a {
                continue;
            }
            let (up, down) = match t.kind.fade() {
                // A wipe's and a push's pictures stay opaque (baked by `fx`); their
                // sound crossfades like a dissolve's.
                KindFade::Opaque if !audio => continue,
                // A dip through a colour: the later clip fades in over the earlier
                // one up to the middle (filled with the colour, `fx`), which stays opaque below.
                KindFade::Dip if !audio && t.colour.is_some() => {
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    (Ramp { a, b: mid, up: true, curve: t.curve }, None)
                }
                // Hollistic: a cut at the middle, softened over a tenth of the overlap.
                KindFade::Cut if !audio => {
                    let (mid, d) = (Tick(a.0 + (b.0 - a.0) / 2), Tick((b.0 - a.0) / 20));
                    (Ramp { a: mid - d, b: mid + d, up: true, curve: FadeCurve::Linear }, None)
                }
                // Hollistic: the pictures change while both are at their most blurred, so no sharp
                // edge of one is ever seen through the other.
                KindFade::Focus if !audio => {
                    let (mid, d) = (Tick(a.0 + (b.0 - a.0) / 2), Tick((b.0 - a.0) / 10));
                    (Ramp { a: mid - d, b: mid + d, up: true, curve: FadeCurve::Linear }, None)
                }
                KindFade::Across | KindFade::Opaque | KindFade::Cut | KindFade::Focus => {
                    let up = Ramp { a, b, up: true, curve: t.curve };
                    // Video: only the upper (later) clip fades; the earlier one stays opaque below.
                    let down = audio.then_some(Ramp { a, b, up: false, curve: t.curve });
                    (up, down)
                }
                KindFade::Dip => {
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    (Ramp { a: mid, b, up: true, curve: t.curve }, Some(Ramp { a, b: mid, up: false, curve: t.curve }))
                }
            };
            fn side(o: &mut (Vec<Ramp>, Vec<Ramp>), audio: bool) -> &mut Vec<Ramp> {
                if audio { &mut o.1 } else { &mut o.0 }
            }
            side(&mut out[i], audio).push(up);
            if let Some(d) = down {
                side(&mut out[j], audio).push(d);
            }
        }
    }
    out
}

/// Re-bake every clip's fade and transition keys (see the module docs).
pub fn bake_comp(comp: &mut Comp) {
    let all = ramps(comp);
    let moves = fx::moves(comp);
    let size = (comp.width as f64, comp.height as f64);
    for (i, ((video, audio), moves)) in all.into_iter().zip(moves).enumerate() {
        // Hollistic: only a layer with something to bake is copied (see `apply_track_switches`).
        let Some(c) = comp.layers.get(i).and_then(|l| l.clip.as_ref()) else { continue };
        let anims = c.anim_in.is_some() || c.anim_out.is_some(); // Hollistic (In / Out animations)
        if c.baked.is_empty() && video.is_empty() && audio.is_empty() && moves.is_empty() && !anims {
            continue;
        }
        if let Some(l) = comp.layers.get_mut(i) {
            bake_layer(l, &video, &audio, &moves, size);
        }
    }
}

/// Hollistic (In / Out animations): `l`'s clip has an In or Out animation that moves `path`.
pub fn edge_animated(l: &Layer, path: &str) -> bool {
    l.clip.as_ref().is_some_and(|c| (c.anim_in.is_some() || c.anim_out.is_some()) && c.baked.iter().any(|b| b.path == path))
}

/// Hollistic (In / Out animations): take the keys the last bake wrote on `path` out of it, so it
/// is the clip's own value or curve again. The next bake writes the animation from that.
pub fn unbake(l: &mut Layer, path: &str) {
    let Some(c) = l.clip.as_mut() else { return };
    let (ours, rest): (Vec<Baked>, Vec<Baked>) = std::mem::take(&mut c.baked).into_iter().partition(|b| b.path == path);
    c.baked = rest;
    take_out(&mut l.props, &ours);
}

/// Remove the keys `baked` lists (putting back the user's keys it changed).
fn take_out(props: &mut crate::PropGroup, baked: &[Baked]) {
    for b in baked {
        let Some(p) = props.prop_mut(&b.path) else { continue };
        match &b.hand {
            // Hollistic (In / Out animations): a borrowed key goes back to the user's.
            Some(hand) => {
                if let Some(k) = p.keys.iter_mut().find(|k| b.is(&b.path, k)) {
                    *k = hand.clone();
                }
            }
            None => p.keys.retain(|k| !b.is(&b.path, k)),
        }
    }
}

/// Remove the keys `l`'s last bake wrote (putting back the user's keys it changed) and write
/// `video` / `audio` ramps, `moves` and (Hollistic) the clip's In / Out animations.
fn bake_layer(l: &mut Layer, video: &[Ramp], audio: &[Ramp], moves: &[fx::Move], size: (f64, f64)) {
    let old = l.clip.as_ref().map(|c| c.baked.clone()).unwrap_or_default();
    take_out(&mut l.props, &old);
    // Plan from the hand-made curve (bake keys removed), then write.
    let plan: Vec<(&str, Vec<Keyframe>)> = {
        let mut v = Vec::new();
        if let Some(op) = l.props.prop(OPACITY) {
            let mut keys = Vec::new();
            for r in video {
                keys.extend(opacity_keys(l, op, r));
            }
            v.push((OPACITY, keys));
        }
        // A Push's Position keys. Hollistic: and the Scale and Rotation keys of
        // the zooms, the spin and the cube.
        for path in fx::MOVED {
            let mine: Vec<&fx::Move> = moves.iter().filter(|m| m.path == path).collect();
            if let Some(pp) = l.props.prop(path).filter(|_| !mine.is_empty()) {
                v.push((path, mine.into_iter().flat_map(|m| fx::move_keys(l, pp, m)).collect()));
            }
        }
        if let Some(lv) = l.props.prop(LEVELS) {
            let mut keys = Vec::new();
            for r in audio {
                keys.extend(level_keys(l, lv, r));
            }
            v.push((LEVELS, keys));
        }
        v
    };
    // Hollistic (In / Out animations): from the same hand-made curve, before the ramps above are
    // written (a fade's key where an animation has one joins it, below).
    let mut baked = anim::bake_keys(l, size.0, size.1);
    for (path, keys) in plan {
        let Some(p) = l.props.prop_mut(path) else { continue };
        for k in keys {
            let ours = baked.iter().position(|b: &Baked| b.path == path && b.time == k.time);
            match ours {
                // Two ramps meet here (a fade in running into a fade out): one key with both eases.
                Some(bi) => {
                    if let Some(e) = p.keys.iter_mut().find(|e| e.time == k.time) {
                        if k.in_interp == Interp::Bezier {
                            e.in_interp = Interp::Bezier;
                            e.in_ease = k.in_ease.clone();
                        }
                        if k.out_interp == Interp::Bezier {
                            e.out_interp = Interp::Bezier;
                            e.out_ease = k.out_ease.clone();
                        }
                        if let Some(b) = baked.get_mut(bi) {
                            b.value = Some(e.value.clone());
                        }
                    }
                }
                // A hand-made key at the same time wins: overwriting it would lose it at the next bake.
                None if p.keys.iter().any(|h| h.time == k.time) => {}
                None => {
                    baked.push(Baked { path: path.into(), time: k.time, value: Some(k.value.clone()), hand: None });
                    effectcraft_keyframe::set_key(&mut p.keys, k);
                }
            }
        }
    }
    if let Some(c) = l.clip.as_mut() {
        c.baked = baked;
    }
}

/// The two Opacity keys of a ramp (layer time), eased with its curve.
fn opacity_keys(l: &Layer, op: &crate::Property, r: &Ramp) -> Vec<Keyframe> {
    let (ta, tb) = (l.layer_time(r.a), l.layer_time(r.b));
    if ta == tb {
        return vec![];
    }
    let full = |t: Tick| match op.value_at(t) {
        Value::Scalar(v) => v,
        _ => 100.0,
    };
    let (va, vb) = if r.up { (0.0, full(tb)) } else { (full(ta), 0.0) };
    // Keys in layer-time order. A reversed clip (negative stretch) runs the ramp backwards in
    // layer time: the bezier is mirrored so the curve keeps its shape on screen.
    let ([t0, t1], [v0, v1], b) = if ta < tb {
        ([ta, tb], [va, vb], r.curve.bezier())
    } else {
        let [x1, y1, x2, y2] = r.curve.bezier();
        ([tb, ta], [vb, va], [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1])
    };
    let mut k0 = Keyframe::new(t0, Value::Scalar(v0));
    let mut k1 = Keyframe::new(t1, Value::Scalar(v1));
    if r.curve != FadeCurve::Linear {
        let dt = (t1 - t0).seconds();
        let (e_out, e_in) = bezier_eases(b, v1 - v0, dt);
        k0.out_interp = Interp::Bezier;
        k0.out_ease = vec![e_out];
        k1.in_interp = Interp::Bezier;
        k1.in_ease = vec![e_in];
    }
    vec![k0, k1]
}

/// Audio Levels keys sampling a ramp's gain curve (linear in amplitude, not dB).
fn level_keys(l: &Layer, lv: &crate::Property, r: &Ramp) -> Vec<Keyframe> {
    let span = r.b - r.a;
    if span <= Tick::ZERO {
        return vec![];
    }
    (0..=AUDIO_SEGMENTS)
        .map(|s| {
            let f = s as f64 / AUDIO_SEGMENTS as f64;
            let t = r.a + Tick((span.0 as f64 * f) as i64);
            let lt = l.layer_time(t);
            let p = r.curve.at(f);
            let gain = if r.up { p } else { 1.0 - p };
            let base = match lv.value_at(lt) {
                Value::Vec2(v) => v,
                Value::Scalar(v) => [v, v],
                _ => [0.0, 0.0],
            };
            let db = |v: f64| if gain <= 1e-5 { SILENT_DB } else { (v + 20.0 * gain.log10()).max(SILENT_DB) };
            Keyframe::new(lt, Value::Vec2([db(base[0]), db(base[1])]))
        })
        .collect()
}

/// The clip has keys on Opacity or Audio Levels that the bake didn't write (Layer-view
/// animation; the panel shows a "keyed" badge).
pub fn hand_keyed(l: &Layer) -> bool {
    let baked = l.clip.as_ref().map(|c| c.baked.as_slice()).unwrap_or(&[]);
    [OPACITY, LEVELS].iter().any(|path| l.props.prop(path).is_some_and(|p| p.keys.iter().any(|k| !baked.iter().any(|b| b.is(path, k)))))
}

/// The comp-time span of clip `id` where a hand-made Audio Levels key (a
/// volume point) is heard at its own level: after its sound's fade in or incoming transition and
/// before its fade out or outgoing transition (the keys those bake rule there: a point inside one is
/// heard unfaded, a jump in the sound). `None`: no such clip, or its ramps leave no room.
pub fn level_points_span(comp: &Comp, id: LayerId) -> Option<(Tick, Tick)> {
    let i = comp.layers.iter().position(|l| l.id == id)?;
    let l = comp.layers.get(i)?;
    let (_, audio) = ramps(comp).into_iter().nth(i)?;
    let a = audio.iter().filter(|r| r.up).map(|r| r.b).fold(l.in_point, Tick::max);
    let b = audio.iter().filter(|r| !r.up).map(|r| r.a).fold(l.out_point, Tick::min);
    (a <= b).then_some((a, b))
}

/// A fresh link group id.
pub fn new_link(p: &mut Project) -> u64 {
    p.alloc()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build;
    use crate::{Footage, FootageKind, Label};
    use effectcraft_time::FrameRate;

    fn secs(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    struct Fx {
        p: Project,
        cid: ItemId,
        av: ItemId,
        music: ItemId,
    }

    fn footage(p: &mut Project, name: &str, video: bool, audio: bool) -> ItemId {
        let f = Footage {
            has_video: video,
            has_audio: audio,
            kind: if video { FootageKind::Video } else { FootageKind::Audio },
            width: 1920,
            height: 1080,
            duration: secs(20.0),
            frame_rate: FrameRate::FPS_30,
            ..Footage::default()
        };
        p.add_item(name, Label::Aqua, None, ItemKind::Footage(f))
    }

    fn fixture() -> Fx {
        let mut p = Project::default();
        let mut c = Comp::new(1920, 1080, FrameRate::FPS_30, secs(60.0));
        c.edit = Some(EditLayout::default());
        let cid = p.add_item("Sequence", Label::None, None, ItemKind::Comp(std::sync::Arc::new(c)));
        let av = footage(&mut p, "a.mp4", true, true);
        let music = footage(&mut p, "music.wav", false, true);
        Fx { p, cid, av, music }
    }

    const AV: bool = false;
    const MUSIC: bool = true;

    /// Add a clip of the a.mp4 (`AV`) or music.wav (`MUSIC`) footage at [a, b) on `lane`.
    fn clip(fx: &mut Fx, music: bool, a: f64, b: f64, lane: u16) -> LayerId {
        let item = if music { fx.music } else { fx.av };
        let comp = fx.p.comp(fx.cid).unwrap().clone();
        let mut l = build::layer(&mut fx.p, &comp, "clip", LayerSource::Footage { item }, (1920, 1080), Some(secs(20.0)));
        l.start_time = secs(a);
        l.in_point = secs(a);
        l.out_point = secs(b);
        let (v, au) = lanes_for(&fx.p, &l, lane);
        l.clip = Some(ClipMeta { video: v, audio: au, ..ClipMeta::default() });
        let id = l.id;
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            c.layers.insert(0, l);
        }
        id
    }

    fn comp(fx: &Fx) -> &Comp {
        fx.p.comp(fx.cid).unwrap()
    }

    fn layer(fx: &Fx, id: LayerId) -> &Layer {
        comp(fx).layer(id).unwrap()
    }

    fn meta(fx: &mut Fx, id: LayerId) -> &mut ClipMeta {
        fx.p.comp_mut(fx.cid).unwrap().layer_mut(id).unwrap().clip.as_mut().unwrap()
    }

    fn run_sync(fx: &mut Fx) {
        let before = fx.p.clone();
        // Force the comp to look changed.
        if let Some(it) = fx.p.items.get_mut(&fx.cid)
            && let ItemKind::Comp(c) = &mut it.kind
        {
            *c = std::sync::Arc::new((**c).clone());
        }
        sync(&before, &mut fx.p);
    }

    fn keys(fx: &Fx, id: LayerId, path: &str) -> Vec<(Tick, Value)> {
        layer(fx, id).props.prop(path).map(|p| p.keys.iter().map(|k| (k.time, k.value.clone())).collect()).unwrap_or_default()
    }

    #[test]
    fn old_projects_load_without_edit_metadata() {
        let fx = fixture();
        let mut v = serde_json::to_value(comp(&fx)).unwrap();
        if let Some(o) = v.as_object_mut() {
            o.remove("edit");
        }
        let c: Comp = serde_json::from_value(v).unwrap();
        assert_eq!(c.edit, None);
        assert_eq!(c.width, 1920);
        // Plain layers serialise without a `clip` key.
        let mut fx = fixture();
        let id = clip(&mut fx, AV, 0.0, 5.0, 0);
        if let Some(c) = fx.p.comp_mut(fx.cid)
            && let Some(l) = c.layer_mut(id)
        {
            l.clip = None;
        }
        let s = serde_json::to_string(layer(&fx, id)).unwrap();
        assert!(!s.contains("\"clip\":"));
    }

    #[test]
    fn edit_layout_round_trips() {
        let mut fx = fixture();
        let id = clip(&mut fx, AV, 0.0, 5.0, 1);
        meta(&mut fx, id).fade_in = Some(Fade { len: secs(1.0), curve: FadeCurve::Sharp, video: true, audio: false });
        let s = serde_json::to_string(comp(&fx)).unwrap();
        let back: Comp = serde_json::from_str(&s).unwrap();
        assert_eq!(&back, comp(&fx));
    }

    #[test]
    fn normalise_stacks_by_lane_then_start() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 4.0, 9.0, 0);
        let top = clip(&mut fx, AV, 2.0, 3.0, 1);
        let m = clip(&mut fx, MUSIC, 0.0, 9.0, 0);
        // Scramble.
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            c.layers.reverse();
            normalise(c);
        }
        let order: Vec<LayerId> = comp(&fx).layers.iter().map(|l| l.id).collect();
        assert_eq!(order, vec![top, b, a, m]);
    }

    #[test]
    fn normalise_leaves_untracked_layers_in_place() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 0.0, 5.0, 1);
        let free = clip(&mut fx, AV, 0.0, 5.0, 0);
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            if let Some(l) = c.layer_mut(free) {
                l.clip = None;
            }
            // free, b, a → a above b would be wrong; put a on top to see it move.
            c.layers = vec![c.layers[2].clone(), c.layers[0].clone(), c.layers[1].clone()].into();
            normalise(c);
        }
        let order: Vec<LayerId> = comp(&fx).layers.iter().map(|l| l.id).collect();
        assert_eq!(order, vec![b, free, a]);
    }

    #[test]
    fn layout_places_untracked_layers_in_stack_order() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 5.0, 9.0, 0);
        let c3 = clip(&mut fx, AV, 3.0, 6.0, 0);
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            for l in &mut c.layers {
                l.clip = None;
            }
        }
        let lay = layout(&fx.p, comp(&fx));
        let lane = |id| lay.bar(id, BarKind::Video).map(|b| b.lane);
        // Stack: c3 (top), b, a. a and b share V1; c3 overlaps both → V2.
        assert_eq!((lane(a), lane(b), lane(c3)), (Some(0), Some(0), Some(1)));
        assert!(lay.bar(a, BarKind::Video).is_some_and(|b| b.virtual_lane));
        // Audio bars follow their video lane.
        assert_eq!(lay.bar(c3, BarKind::Audio).map(|b| b.lane), Some(1));
    }

    /// Untracked layers with `switches` (video, audio) set as given.
    fn untracked(fx: &mut Fx, music: bool, sw: (bool, bool)) -> LayerId {
        let id = clip(fx, music, 0.0, 5.0, 0);
        if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(id)) {
            l.clip = None;
            (l.switches.video, l.switches.audio) = sw;
        }
        id
    }

    fn kinds(lay: &Layout, id: LayerId) -> Vec<BarKind> {
        lay.bars_of(id).map(|b| b.kind).collect()
    }

    /// An imported A/V pair (a video layer with Audio off, an audio layer of the
    /// same footage with Video off) draws one video and one audio bar, not two of each.
    #[test]
    fn an_imported_av_pair_draws_one_bar_each() {
        let mut fx = fixture();
        let v = untracked(&mut fx, AV, (true, false));
        let a = untracked(&mut fx, AV, (false, true));
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(kinds(&lay, v), vec![BarKind::Video]);
        assert_eq!(kinds(&lay, a), vec![BarKind::Audio]);
        assert_eq!(lay.bars.iter().filter(|b| b.kind == BarKind::Video).count(), 1);
        assert_eq!(lay.bars.iter().filter(|b| b.kind == BarKind::Audio).count(), 1);
    }

    /// A hidden layer with no sound to show keeps its (hidden) video bar; a layer
    /// with both switches off keeps one video bar; a muted audio-only layer keeps its audio bar.
    #[test]
    fn a_hidden_video_layer_keeps_its_bar() {
        let mut fx = fixture();
        let hidden = untracked(&mut fx, AV, (false, false));
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(kinds(&lay, hidden), vec![BarKind::Video]);
        let mut fx = fixture();
        let muted = untracked(&mut fx, MUSIC, (true, false));
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(kinds(&lay, muted), vec![BarKind::Audio]);
        // Both on: both bars, as before.
        let mut fx = fixture();
        let both = untracked(&mut fx, AV, (true, true));
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(kinds(&lay, both), vec![BarKind::Video, BarKind::Audio]);
    }

    #[test]
    fn layout_puts_conflicts_on_overflow_rows() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 2.0, 7.0, 0);
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(lay.bar(a, BarKind::Video).map(|b| b.row), Some(0));
        assert_eq!(lay.bar(b, BarKind::Video).map(|b| b.row), Some(1));
        assert_eq!(lay.video_rows[0], 2);
        // A transition makes the overlap legal.
        meta(&mut fx, b).transition_in = Some(Transition::default());
        let lay = layout(&fx.p, comp(&fx));
        assert_eq!(lay.bar(b, BarKind::Video).map(|b| b.row), Some(0));
    }

    #[test]
    fn fades_bake_and_follow_trims() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 2.0, 10.0, 0);
        meta(&mut fx, a).fade_in = Some(Fade { len: secs(1.0), curve: FadeCurve::Linear, video: true, audio: true });
        run_sync(&mut fx);
        let k = keys(&fx, a, OPACITY);
        // Layer time = comp time − start (2 s).
        assert_eq!(k, vec![(secs(0.0), Value::Scalar(0.0)), (secs(1.0), Value::Scalar(100.0))]);
        assert_eq!(keys(&fx, a, LEVELS).len(), AUDIO_SEGMENTS + 1);
        // Trim the in point by 3 s: the fade moves with the edge, the old keys are gone.
        if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(a)) {
            l.in_point = secs(5.0);
        }
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(3.0), Value::Scalar(0.0)), (secs(4.0), Value::Scalar(100.0))]);
        // Removing the fade removes its keys and nothing else.
        meta(&mut fx, a).fade_in = None;
        run_sync(&mut fx);
        assert!(keys(&fx, a, OPACITY).is_empty());
        assert!(keys(&fx, a, LEVELS).is_empty());
        assert!(layer(&fx, a).clip.as_ref().is_some_and(|c| c.baked.is_empty()));
    }

    #[test]
    fn bake_keeps_hand_keys_and_follows_slip_and_stretch() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 10.0, 0);
        if let Some(op) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(a)).and_then(|l| l.props.prop_mut(OPACITY)) {
            op.keys.push(Keyframe::new(secs(5.0), Value::Scalar(50.0)));
        }
        meta(&mut fx, a).fade_out = Some(Fade { len: secs(2.0), curve: FadeCurve::Linear, video: true, audio: false });
        run_sync(&mut fx);
        // The fade starts at the hand curve's value (50, a single key holds).
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(5.0), Value::Scalar(50.0)), (secs(8.0), Value::Scalar(50.0)), (secs(10.0), Value::Scalar(0.0))]);
        assert!(hand_keyed(layer(&fx, a)));
        // Slip by +1 s (source moves later): the fade stays at the clip's out edge.
        if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(a)) {
            l.start_time = secs(1.0);
        }
        run_sync(&mut fx);
        let k = keys(&fx, a, OPACITY);
        assert_eq!(k.iter().map(|k| k.0).collect::<Vec<_>>(), vec![secs(5.0), secs(7.0), secs(9.0)]);
        // Stretch 200 %: layer time is half the comp offset; the on-screen fade stays 2 s.
        if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(a)) {
            l.start_time = Tick::ZERO;
            l.stretch = 200.0;
        }
        run_sync(&mut fx);
        let k = keys(&fx, a, OPACITY);
        // Fade [8, 10] in comp time = [4, 5] in layer time; the end key would land on the hand
        // key, which wins (and survives the next bake).
        assert_eq!(k, vec![(secs(4.0), Value::Scalar(50.0)), (secs(5.0), Value::Scalar(50.0))]);
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), k);
    }

    #[test]
    fn dissolve_fades_upper_video_and_both_audios() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 5.0, 10.0, 0);
        meta(&mut fx, b).transition_in = Some(Transition { kind: TransitionKind::Dissolve, curve: FadeCurve::Linear, ..Default::default() });
        run_sync(&mut fx);
        // B fades in over [5, 6] (layer time 0..1); A's video is untouched.
        assert_eq!(keys(&fx, b, OPACITY), vec![(secs(0.0), Value::Scalar(0.0)), (secs(1.0), Value::Scalar(100.0))]);
        assert!(keys(&fx, a, OPACITY).is_empty());
        // Audio: B ramps up, A ramps down, over the same span.
        let (ka, kb) = (keys(&fx, a, LEVELS), keys(&fx, b, LEVELS));
        assert_eq!(ka.first().map(|k| k.0), Some(secs(5.0)));
        assert_eq!(ka.last().map(|k| k.1.clone()), Some(Value::Vec2([SILENT_DB, SILENT_DB])));
        assert_eq!(kb.first().map(|k| k.1.clone()), Some(Value::Vec2([SILENT_DB, SILENT_DB])));
        assert_eq!(kb.last().map(|k| k.1.clone()), Some(Value::Vec2([0.0, 0.0])));
        // Equal-gain linear crossfade: at the middle each clip is at half amplitude (−6 dB).
        let mid = |k: &[(Tick, Value)]| match &k[AUDIO_SEGMENTS / 2].1 {
            Value::Vec2(v) => v[0],
            _ => 0.0,
        };
        assert!((mid(&ka) + 6.0206).abs() < 0.01 && (mid(&kb) + 6.0206).abs() < 0.01);
        // Move B past A's end: the transition and every key it made are gone.
        if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(b)) {
            l.start_time = secs(7.0);
            l.in_point = secs(7.0);
            l.out_point = secs(12.0);
        }
        run_sync(&mut fx);
        // Inert until an Edit-mode command clears it.
        drop_lost_transitions(fx.p.comp_mut(fx.cid).unwrap());
        assert!(layer(&fx, b).clip.as_ref().is_some_and(|c| c.transition_in.is_none()));
        assert!(keys(&fx, a, LEVELS).is_empty() && keys(&fx, b, LEVELS).is_empty() && keys(&fx, b, OPACITY).is_empty());
    }

    #[test]
    fn dip_fades_both_clips_in_halves() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 4.0, 10.0, 0);
        meta(&mut fx, b).transition_in = Some(Transition { kind: TransitionKind::DipToColour, curve: FadeCurve::Linear, ..Default::default() });
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(4.0), Value::Scalar(100.0)), (secs(5.0), Value::Scalar(0.0))]);
        assert_eq!(keys(&fx, b, OPACITY), vec![(secs(1.0), Value::Scalar(0.0)), (secs(2.0), Value::Scalar(100.0))]);
    }

    /// A project saved before Wipe / Push loads its dip with no colour and no
    /// direction, and bakes the same keys as before; the new fields aren't written for it.
    #[test]
    fn an_old_dip_loads_without_a_colour_and_bakes_as_before() {
        let old: Transition = serde_json::from_str(r#"{"kind": "DipToColour"}"#).expect("old transition");
        assert_eq!(old, Transition { kind: TransitionKind::DipToColour, curve: FadeCurve::default(), direction: Direction::Left, colour: None, cut: None });
        let json = serde_json::to_string(&old).unwrap_or_default();
        assert!(!json.contains("direction") && !json.contains("colour"), "{json}");
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 4.0, 10.0, 0);
        meta(&mut fx, b).transition_in = Some(Transition { curve: FadeCurve::Linear, ..old });
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(4.0), Value::Scalar(100.0)), (secs(5.0), Value::Scalar(0.0))]);
        assert_eq!(keys(&fx, b, OPACITY), vec![(secs(1.0), Value::Scalar(0.0)), (secs(2.0), Value::Scalar(100.0))]);
        assert!(layer(&fx, b).clip.as_ref().is_some_and(|c| c.baked_fx.is_empty()), "no effect for a dip to the background");
    }

    /// Hollistic: every kind saves and reopens as itself (its variant name in the file), an
    /// old file's kinds read as before, and a kind from a newer build reads as a dissolve.
    #[test]
    fn every_transition_kind_round_trips_and_an_unknown_one_is_a_dissolve() {
        for kind in TransitionKind::ALL {
            for direction in Direction::ALL {
                let t = Transition { kind, direction, curve: FadeCurve::Smooth, ..Transition::default() };
                let json = serde_json::to_string(&t).unwrap();
                assert_eq!(serde_json::from_str::<Transition>(&json).unwrap(), t, "{json}");
            }
            assert_eq!(TransitionKind::from_id(kind.id()), Some(kind));
            assert_eq!(TransitionKind::from_id(kind.label()), Some(kind));
        }
        for (name, kind) in [
            ("Dissolve", TransitionKind::Dissolve),
            ("DipToColour", TransitionKind::DipToColour),
            ("Wipe", TransitionKind::Wipe),
            ("Push", TransitionKind::Push),
        ] {
            let t: Transition = serde_json::from_str(&format!(r#"{{"kind": "{name}"}}"#)).unwrap();
            assert_eq!(t.kind, kind);
        }
        let t: Transition = serde_json::from_str(r#"{"kind": "Teleport", "direction": "Up"}"#).unwrap();
        assert_eq!((t.kind, t.direction), (TransitionKind::Dissolve, Direction::Up));
        assert!(serde_json::from_str::<Transition>(r#"{"kind": 3}"#).is_err(), "not a name");
        let ids: HashSet<&str> = TransitionKind::ALL.iter().map(|k| k.id()).collect();
        let labels: HashSet<&str> = TransitionKind::ALL.iter().map(|k| k.label()).collect();
        assert_eq!((ids.len(), labels.len()), (TransitionKind::ALL.len(), TransitionKind::ALL.len()));
    }

    /// Hollistic: the moving kinds key the Transform properties they move (two keys over the
    /// overlap, back to the clip's own value at the far end), and changing the kind takes them away.
    #[test]
    fn moving_kinds_key_scale_rotation_and_position() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 4.0, 10.0, 0);
        let v3 = |x: f64, y: f64, z: f64| Value::Vec3([x, y, z]);
        let set = |fx: &mut Fx, kind, direction| {
            meta(fx, b).transition_in = Some(Transition { kind, direction, curve: FadeCurve::Linear, ..Default::default() });
            run_sync(fx);
        };
        set(&mut fx, TransitionKind::ZoomIn, Direction::Left);
        assert_eq!(keys(&fx, a, SCALE), vec![(secs(4.0), v3(100.0, 100.0, 100.0)), (secs(6.0), v3(200.0, 200.0, 100.0))]);
        assert_eq!(keys(&fx, b, SCALE), vec![(secs(0.0), v3(50.0, 50.0, 100.0)), (secs(2.0), v3(100.0, 100.0, 100.0))]);
        assert_eq!(keys(&fx, b, OPACITY), vec![(secs(0.0), Value::Scalar(0.0)), (secs(2.0), Value::Scalar(100.0))], "it fades in");
        set(&mut fx, TransitionKind::Spin, Direction::Left);
        assert!(keys(&fx, a, SCALE).is_empty(), "the zoom's keys are gone");
        assert_eq!(keys(&fx, b, ROTATION), vec![(secs(0.0), Value::Scalar(-360.0)), (secs(2.0), Value::Scalar(0.0))]);
        assert!(keys(&fx, b, OPACITY).is_empty(), "a spin stays opaque");
        set(&mut fx, TransitionKind::Cube, Direction::Up);
        let p = [960.0, 540.0, 0.0];
        assert_eq!(keys(&fx, a, POSITION), vec![(secs(4.0), v3(p[0], p[1], 0.0)), (secs(6.0), v3(p[0], p[1] - 540.0, 0.0))]);
        assert_eq!(keys(&fx, a, SCALE), vec![(secs(4.0), v3(100.0, 100.0, 100.0)), (secs(6.0), v3(100.0, 0.0, 100.0))]);
        assert_eq!(keys(&fx, b, POSITION), vec![(secs(0.0), v3(p[0], p[1] + 540.0, 0.0)), (secs(2.0), v3(p[0], p[1], 0.0))]);
        set(&mut fx, TransitionKind::Slide, Direction::Right);
        assert!(keys(&fx, a, POSITION).is_empty() && keys(&fx, a, SCALE).is_empty(), "a slide leaves the earlier clip");
        assert_eq!(keys(&fx, b, POSITION), vec![(secs(0.0), v3(p[0] - 1920.0, p[1], 0.0)), (secs(2.0), v3(p[0], p[1], 0.0))]);
        set(&mut fx, TransitionKind::CrossZoom, Direction::Left);
        assert_eq!(keys(&fx, a, SCALE), vec![(secs(4.0), v3(100.0, 100.0, 100.0)), (secs(5.0), v3(200.0, 200.0, 100.0))]);
        assert_eq!(keys(&fx, b, SCALE), vec![(secs(1.0), v3(200.0, 200.0, 100.0)), (secs(2.0), v3(100.0, 100.0, 100.0))]);
        // A cut at the middle, a tenth of the overlap long.
        assert_eq!(keys(&fx, b, OPACITY), vec![(secs(0.9), Value::Scalar(0.0)), (secs(1.1), Value::Scalar(100.0))]);
        meta(&mut fx, b).transition_in = None;
        run_sync(&mut fx);
        assert!([SCALE, POSITION, ROTATION, OPACITY].iter().all(|p| keys(&fx, a, p).is_empty() && keys(&fx, b, p).is_empty()));
    }

    /// Hollistic: the eased Scale keys ease each dimension by its own change (a cube squeezes
    /// one axis only: the other must not move).
    #[test]
    fn an_eased_cube_keeps_the_other_axis_still() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 4.0, 10.0, 0);
        meta(&mut fx, b).transition_in = Some(Transition { kind: TransitionKind::Cube, curve: FadeCurve::Smooth, ..Default::default() });
        run_sync(&mut fx);
        let l = layer(&fx, a);
        let s = l.props.prop(SCALE).unwrap();
        for f in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let v = s.value_at(l.layer_time(secs(4.0 + 2.0 * f))).components();
            assert!((v[1] - 100.0).abs() < 1e-9 && v[0] < 100.0 && v[0] > 0.0, "{f}: {v:?}");
        }
    }

    #[test]
    fn track_switches_override_and_restore() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let m = clip(&mut fx, MUSIC, 0.0, 5.0, 1);
        if let Some(e) = fx.p.comp_mut(fx.cid).and_then(|c| c.edit.as_mut()) {
            e.video_tracks[0].off = true;
            e.audio_tracks[1].solo = true;
            e.audio_tracks[0].locked = true;
        }
        run_sync(&mut fx);
        let (la, lm) = (layer(&fx, a).switches.clone(), layer(&fx, m).switches.clone());
        // a: hidden by V1, muted because A2 is soloed, locked by A1.
        assert!(!la.video && !la.audio && la.locked);
        assert!(lm.audio && !lm.locked);
        if let Some(e) = fx.p.comp_mut(fx.cid).and_then(|c| c.edit.as_mut()) {
            e.video_tracks[0].off = false;
            e.audio_tracks[1].solo = false;
            e.audio_tracks[0].locked = false;
        }
        run_sync(&mut fx);
        let la = layer(&fx, a);
        assert!(la.switches.video && la.switches.audio && !la.switches.locked);
        assert!(la.clip.as_ref().is_some_and(|c| c.own_video.is_none() && c.own_audio.is_none() && c.own_locked.is_none()));
    }

    #[test]
    fn sequences_grow_with_their_clips() {
        let mut fx = fixture();
        clip(&mut fx, AV, 50.0, 70.0, 0);
        grow(fx.p.comp_mut(fx.cid).unwrap());
        assert_eq!(comp(&fx).duration, secs(70.0));
        assert_eq!(comp(&fx).work_area.1, secs(70.0));
    }

    #[test]
    fn copies_of_linked_clips_get_their_own_link() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let m = clip(&mut fx, MUSIC, 0.0, 5.0, 0);
        meta(&mut fx, a).link = Some(900);
        meta(&mut fx, m).link = Some(900);
        let before = fx.p.clone();
        // Duplicate both.
        let mut next = fx.p.next_id;
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            let copies: Vec<Layer> = c
                .layers
                .iter()
                .map(|l| {
                    let mut l = l.clone();
                    l.id = LayerId(next);
                    next += 1;
                    l
                })
                .collect();
            c.layers.extend(copies);
        }
        fx.p.next_id = next;
        sync(&before, &mut fx.p);
        let links: Vec<Option<u64>> = comp(&fx).layers.iter().map(|l| l.clip.as_ref().and_then(|c| c.link)).collect();
        assert_eq!(links[0], Some(900));
        assert_eq!(links[1], Some(900));
        assert!(links[2].is_some() && links[2] != Some(900) && links[2] == links[3]);
    }

    #[test]
    fn tidy_moves_overflow_to_a_free_track() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 2.0, 7.0, 0);
        let p = fx.p.clone();
        if let Some(c) = fx.p.comp_mut(fx.cid) {
            tidy(&p, c);
        }
        let lay = layout(&fx.p, comp(&fx));
        assert!(lay.bars.iter().all(|b| b.row == 0));
        assert_eq!(layer(&fx, a).clip.as_ref().and_then(|c| c.video), Some(0));
        assert_eq!(layer(&fx, b).clip.as_ref().and_then(|c| c.video), Some(1));
    }

    /// Tidy Tracks leaves caption clips on their lane: two caption pages that
    /// overlap (a page transition) stay on the caption lane, the later one on its overflow row.
    #[test]
    fn tidy_leaves_caption_clips_on_their_lane() {
        use crate::captions::{BlockKey, CaptionMeta, SourceKey};
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 0);
        let b = clip(&mut fx, AV, 4.0, 7.0, 0);
        let c = clip(&mut fx, AV, 3.0, 6.0, 0);
        for (n, id) in [a, b].into_iter().enumerate() {
            if let Some(l) = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(id)) {
                l.caption = Some(CaptionMeta::new(1, BlockKey { source: SourceKey::Mix, first: Tick::from_seconds_f64(n as f64), nth: 0 }));
            }
        }
        let p = fx.p.clone();
        if let Some(cm) = fx.p.comp_mut(fx.cid) {
            tidy(&p, cm);
        }
        let lay = layout(&fx.p, comp(&fx));
        for id in [a, b] {
            assert_eq!(layer(&fx, id).clip.as_ref().and_then(|c| c.video), Some(0), "the caption pages stay on their lane");
        }
        // The page that overlaps another sits on an overflow row of the lane, not on another track.
        assert!(lay.bars.iter().any(|x| x.layer == b && x.row > 0 || x.layer == a && x.row > 0), "{:?}", lay.bars);
        // A clip that is not a caption still moves off a row.
        assert_ne!(layer(&fx, c).clip.as_ref().and_then(|c| c.video), Some(0));
    }

    #[test]
    fn curves_are_monotonic_and_hit_the_ends() {
        for c in FadeCurve::ALL {
            assert!(c.at(0.0).abs() < 1e-6 && (c.at(1.0) - 1.0).abs() < 1e-6, "{c:?}");
            let mut prev = -1.0;
            for i in 0..=20 {
                let y = c.at(i as f64 / 20.0);
                assert!(y >= prev - 1e-9, "{c:?}");
                prev = y;
            }
        }
        assert!(FadeCurve::Fast.at(0.25) > 0.25 && FadeCurve::Slow.at(0.25) < 0.25);
    }

    // ---- regressions from the review of the first implementation

    #[test]
    fn normalise_keeps_clips_on_their_side_of_an_adjustment_layer() {
        let mut fx = fixture();
        let x = clip(&mut fx, AV, 0.0, 5.0, 0);
        let y = clip(&mut fx, AV, 6.0, 10.0, 0);
        let adj = clip(&mut fx, AV, 0.0, 10.0, 0);
        let c = fx.p.comp_mut(fx.cid).unwrap();
        let a = c.layer_mut(adj).unwrap();
        a.clip = None;
        a.switches.adjustment = true;
        // Stack: X, ADJ, Y.
        let order = [x, adj, y];
        c.layers.sort_by_key(|l| order.iter().position(|o| *o == l.id));
        normalise(c);
        let ids: Vec<LayerId> = c.layers.iter().map(|l| l.id).collect();
        assert_eq!(ids, vec![x, adj, y]);
    }

    #[test]
    fn a_transition_replaces_the_earlier_clips_fade_out() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 6.0, 0);
        let b = clip(&mut fx, AV, 5.0, 10.0, 0);
        meta(&mut fx, a).fade_out = Some(Fade { len: secs(0.5), curve: FadeCurve::Linear, video: true, audio: true });
        meta(&mut fx, b).transition_in = Some(Transition::default());
        run_sync(&mut fx);
        // Only the dissolve's down-ramp on A's sound; no fade-out keys on its picture.
        assert!(keys(&fx, a, OPACITY).is_empty());
        let lv = keys(&fx, a, LEVELS);
        assert_eq!(lv.len(), AUDIO_SEGMENTS + 1);
        assert_eq!(lv.first().map(|k| k.0), Some(secs(5.0)));
    }

    #[test]
    fn a_baked_key_the_user_changed_is_theirs() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 10.0, 0);
        meta(&mut fx, a).fade_in = Some(Fade { len: secs(1.0), curve: FadeCurve::Linear, video: true, audio: false });
        run_sync(&mut fx);
        // The user sets the fade's end key to 50 %.
        let op = fx.p.comp_mut(fx.cid).unwrap().layer_mut(a).unwrap().props.prop_mut(OPACITY).unwrap();
        op.keys[1].value = Value::Scalar(50.0);
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(0.0), Value::Scalar(0.0)), (secs(1.0), Value::Scalar(50.0))]);
        assert!(hand_keyed(layer(&fx, a)));
        // Removing the fade leaves the user's key.
        meta(&mut fx, a).fade_in = None;
        run_sync(&mut fx);
        assert_eq!(keys(&fx, a, OPACITY), vec![(secs(1.0), Value::Scalar(50.0))]);
    }

    #[test]
    fn touching_fades_keep_both_eases() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 2.0, 0);
        let f = Fade { len: secs(1.0), curve: FadeCurve::Smooth, video: true, audio: false };
        meta(&mut fx, a).fade_in = Some(f);
        meta(&mut fx, a).fade_out = Some(f);
        run_sync(&mut fx);
        let l = layer(&fx, a);
        let k = &l.props.prop(OPACITY).unwrap().keys;
        assert_eq!(k.len(), 3);
        assert_eq!((k[1].in_interp, k[1].out_interp), (Interp::Bezier, Interp::Bezier));
        // Idempotent.
        let before = l.clone();
        run_sync(&mut fx);
        assert_eq!(layer(&fx, a), &before);
    }

    #[test]
    fn reversed_clips_keep_the_fade_curve() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 10.0, 0);
        {
            let l = fx.p.comp_mut(fx.cid).unwrap().layer_mut(a).unwrap();
            l.stretch = -100.0;
            l.start_time = secs(10.0);
        }
        meta(&mut fx, a).fade_in = Some(Fade { len: secs(2.0), curve: FadeCurve::Fast, video: true, audio: false });
        run_sync(&mut fx);
        let l = layer(&fx, a);
        let op = l.props.prop(OPACITY).unwrap();
        // A quarter into the fade (comp 0.5 s), Fast is already past a quarter of the way.
        let v = match op.value_at(l.layer_time(secs(0.5))) {
            Value::Scalar(v) => v,
            _ => 0.0,
        };
        assert!(v > 30.0, "{v}");
    }

    #[test]
    fn a_partner_must_end_inside_the_later_clip() {
        let mut fx = fixture();
        let _a = clip(&mut fx, AV, 0.0, 20.0, 0);
        let b = clip(&mut fx, AV, 9.0, 15.0, 0);
        meta(&mut fx, b).transition_in = Some(Transition::default());
        let c = comp(&fx);
        let bi = c.layers.iter().position(|l| l.id == b).unwrap();
        assert_eq!(partner(c, bi, false), None);
    }

    /// A sequence renders to its last clip's end, not through the empty tail of the
    /// length Project Setup gave it (the Render Queue showed and rendered black after the footage).
    #[test]
    fn render_span_stops_at_the_last_clip() {
        use crate::render_queue::{RenderSettings, TimeSpan};
        let mut fx = fixture();
        clip(&mut fx, AV, 0.0, 10.0, 0);
        clip(&mut fx, MUSIC, 5.0, 12.0, 0);
        let mut rs = RenderSettings::default();
        assert_eq!(content_end(comp(&fx)), Some(secs(12.0)));
        assert_eq!(rs.span(comp(&fx)), (Tick::ZERO, secs(12.0)));
        rs.time_span = TimeSpan::LengthOfComp;
        assert_eq!(rs.span(comp(&fx)), (Tick::ZERO, secs(12.0)));
        // A Custom span and a shorter work area stay as set.
        rs.time_span = TimeSpan::Custom { start: secs(1.0), end: secs(30.0) };
        assert_eq!(rs.span(comp(&fx)), (secs(1.0), secs(30.0)));
        rs.time_span = TimeSpan::WorkArea;
        fx.p.comp_mut(fx.cid).unwrap().work_area = (secs(2.0), secs(8.0));
        assert_eq!(rs.span(comp(&fx)), (secs(2.0), secs(8.0)));
        // A work area starting after the last clip, an empty sequence and a classic comp render
        // their whole span.
        fx.p.comp_mut(fx.cid).unwrap().work_area = (secs(20.0), secs(30.0));
        assert_eq!(rs.span(comp(&fx)), (secs(20.0), secs(30.0)));
        let mut c = comp(&fx).clone();
        c.layers.clear();
        c.work_area = (Tick::ZERO, c.duration);
        assert_eq!(content_end(&c), None);
        assert_eq!(rs.span(&c), (Tick::ZERO, secs(60.0)));
        c.edit = None;
        clip(&mut fx, AV, 0.0, 3.0, 0);
        c.layers = comp(&fx).layers.clone();
        assert_eq!(content_end(&c), None);
        assert_eq!(rs.span(&c), (Tick::ZERO, secs(60.0)));
    }

    /// Today (before the re-snap) `comp.settings` only writes `frame_rate`, so clip
    /// edges that were frames of the old rate stay off the new grid; `resnap` puts them on it.
    #[test]
    fn resnap_puts_every_edge_on_a_frame_of_the_new_rate() {
        let mut fx = fixture();
        let fr24 = FrameRate::FPS_24;
        let f24 = |n: i64| fr24.tick_of(n);
        let (v, a) = (clip(&mut fx, AV, 0.0, 5.0, 0), clip(&mut fx, AV, 0.0, 5.0, 0));
        let b = clip(&mut fx, AV, 0.0, 9.0, 0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            c.frame_rate = fr24;
            c.duration = f24(24 * 20 + 7);
            c.work_area = (Tick::ZERO, c.duration);
            for (id, i, o) in [(v, 5, 100), (a, 5, 100), (b, 100, 217)] {
                let l = c.layer_mut(id).unwrap();
                l.in_point = f24(i);
                l.out_point = f24(o);
            }
            let link = Some(7);
            for id in [v, a] {
                c.layer_mut(id).unwrap().clip.as_mut().unwrap().link = link;
            }
            let m = c.layer_mut(b).unwrap().clip.as_mut().unwrap();
            m.fade_in = Some(Fade { len: f24(11), curve: FadeCurve::Smooth, video: true, audio: true });
            m.transition_in = Some(Transition::default());
        }
        let overlap = |c: &Comp| c.layer(v).unwrap().out_point - c.layer(b).unwrap().in_point;
        let before = overlap(comp(&fx));
        assert_eq!(before, Tick::ZERO);
        // Make the second clip overlap the first by 11 frames of the old rate.
        fx.p.comp_mut(fx.cid).unwrap().layer_mut(b).unwrap().in_point = f24(89);
        let before = overlap(comp(&fx));
        assert_eq!(before, f24(11));
        let fr30 = FrameRate::FPS_30;
        fx.p.comp_mut(fx.cid).unwrap().frame_rate = fr30;
        // Not on the 30 fps grid yet: this is what Composition Settings left behind.
        assert_ne!(fr30.snap_nearest(layer(&fx, v).in_point), layer(&fx, v).in_point);
        resnap(fx.p.comp_mut(fx.cid).unwrap());
        let c = comp(&fx);
        for l in &c.layers {
            assert_eq!(fr30.snap_nearest(l.in_point), l.in_point, "in");
            assert_eq!(fr30.snap_nearest(l.out_point), l.out_point, "out");
            assert!(l.out_point > l.in_point);
        }
        // The linked pair keeps identical edges.
        assert_eq!((layer(&fx, v).in_point, layer(&fx, v).out_point), (layer(&fx, a).in_point, layer(&fx, a).out_point));
        // The transition overlap and the fade keep their length within one frame.
        let drift = |x: Tick, y: Tick| (x - y).0.abs();
        assert!(drift(overlap(c), before) <= fr30.frame_duration().0);
        let f = layer(&fx, b).clip.as_ref().unwrap().fade_in.unwrap();
        assert!(drift(f.len, f24(11)) <= fr30.frame_duration().0);
        assert_eq!(fr30.snap_nearest(f.len), f.len);
        assert_eq!(fr30.snap_nearest(c.duration), c.duration);
        assert_eq!(c.work_area.1, c.duration);
    }

    #[test]
    fn resnap_clears_a_transition_whose_overlap_snapped_away() {
        let mut fx = fixture();
        let fr30 = FrameRate::FPS_30;
        let a = clip(&mut fx, AV, 0.0, 2.0, 0);
        let b = clip(&mut fx, AV, 1.0, 3.0, 0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            // One frame of overlap at 30 fps: a ends at frame 31, b starts at frame 30.
            c.layer_mut(a).unwrap().out_point = fr30.tick_of(31);
            c.layer_mut(b).unwrap().in_point = fr30.tick_of(30);
            c.layer_mut(b).unwrap().clip.as_mut().unwrap().transition_in = Some(Transition::default());
            c.frame_rate = FrameRate::new(12, 1);
        }
        resnap(fx.p.comp_mut(fx.cid).unwrap());
        assert_eq!(layer(&fx, a).out_point, layer(&fx, b).in_point, "the overlap snapped to nothing");
        assert_eq!(layer(&fx, b).clip.as_ref().unwrap().transition_in, None);
    }

    #[test]
    fn resnap_leaves_a_plain_comp_alone() {
        let mut fx = fixture();
        let id = clip(&mut fx, AV, 0.0, 5.0, 0);
        let mut c = comp(&fx).clone();
        c.edit = None;
        c.frame_rate = FrameRate::FPS_24;
        let before = c.clone();
        resnap(&mut c);
        assert_eq!(c, before);
        let _ = id;
    }

    #[test]
    fn override_of_names_the_track_that_holds_a_switch_and_speed_reads_the_stretch() {
        let mut fx = fixture();
        let id = clip(&mut fx, MUSIC, 0.0, 5.0, 0);
        assert_eq!(override_of(comp(&fx), layer(&fx, id), true), None);
        {
            let e = fx.p.comp_mut(fx.cid).unwrap().edit.as_mut().unwrap();
            e.ensure(true, 1);
            e.audio_tracks[0].off = true;
        }
        let why = override_of(comp(&fx), layer(&fx, id), true);
        assert_eq!(why.map(|w| w.0), Some(OverrideWhy::Off));
        // Another audio track soloed: this one is held off by the solo.
        {
            let e = fx.p.comp_mut(fx.cid).unwrap().edit.as_mut().unwrap();
            e.audio_tracks[0].off = false;
            e.audio_tracks[1].solo = true;
        }
        assert_eq!(override_of(comp(&fx), layer(&fx, id), true).map(|w| w.0), Some(OverrideWhy::Solo));
        // The picture side has no video bar on a music clip.
        assert_eq!(override_of(comp(&fx), layer(&fx, id), false), None);
        fx.p.comp_mut(fx.cid).unwrap().layer_mut(id).unwrap().stretch = 200.0;
        assert!((speed_percent(layer(&fx, id)) - 50.0).abs() < 1e-9);
    }

    #[test]
    fn longest_increasing_keeps_the_layers_that_kept_their_order() {
        assert_eq!(longest_increasing(&[1, 0]).len(), 1);
        let keep = longest_increasing(&[3, 0, 1, 2]);
        assert_eq!(keep, HashSet::from([1, 2, 3]), "the one brought to the front moved");
        assert!(longest_increasing(&[]).is_empty());
    }

    #[test]
    fn a_reorder_against_the_lanes_moves_the_clip_and_a_layer_view_layer_becomes_a_clip() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 10.0, 0);
        let b = clip(&mut fx, AV, 2.0, 12.0, 1);
        normalise(fx.p.comp_mut(fx.cid).unwrap());
        // Bring A (V1) in front of B (V2), as Layer ▸ Arrange does.
        let before = fx.p.clone();
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            let i = c.layers.iter().position(|l| l.id == a).unwrap();
            let l = c.layers.remove(i);
            c.layers.insert(0, l);
        }
        sync(&before, &mut fx.p);
        assert_eq!(layer(&fx, a).clip.as_ref().unwrap().video, Some(2), "a new track over B");
        assert_eq!(layer(&fx, b).clip.as_ref().unwrap().video, Some(1));
        assert_eq!(comp(&fx).layers[0].id, a);
        // A new layer without clip metadata (Layer ▸ New ▸ Solid) gets a free track and grows the
        // sequence.
        let before = fx.p.clone();
        let c = comp(&fx).clone();
        let mut l = build::layer(&mut fx.p, &c, "solid", LayerSource::Null, (10, 10), None);
        l.source = LayerSource::Text;
        l.in_point = secs(5.0);
        l.out_point = secs(70.0);
        let id = l.id;
        fx.p.comp_mut(fx.cid).unwrap().layers.insert(0, l);
        sync(&before, &mut fx.p);
        let m = layer(&fx, id).clip.clone().expect("a clip");
        assert_eq!(m.video, Some(3), "over A and B, which it overlaps under it");
        assert_eq!(comp(&fx).duration, secs(70.0));
    }

    #[test]
    fn nested_layout_keeps_the_used_tracks_without_their_switches() {
        let mut fx = fixture();
        let a = clip(&mut fx, AV, 0.0, 5.0, 1);
        {
            let e = fx.p.comp_mut(fx.cid).unwrap().edit.as_mut().unwrap();
            e.video_tracks[1].off = true;
            e.video_tracks[1].name = "B-roll".into();
            e.audio_tracks[1].gain_db = -3.0;
            e.ripple = RippleMode::All;
        }
        run_sync(&mut fx);
        assert!(!layer(&fx, a).switches.video);
        let mut l = layer(&fx, a).clone();
        restore_own_switches(&mut l);
        assert!(l.switches.video && l.clip.as_ref().unwrap().own_video.is_none());
        let e = nested_layout(comp(&fx).edit.as_ref().unwrap(), &[l]);
        assert_eq!(e.video_tracks.len(), 2);
        assert_eq!(e.video_tracks[1].name, "B-roll");
        assert!(!e.video_tracks[1].off);
        assert_eq!(e.audio_tracks[1].gain_db, -3.0);
        assert_eq!(e.ripple, RippleMode::All);
    }

    #[test]
    fn drop_new_empty_tracks_keeps_used_and_caption_tracks() {
        let mut fx = fixture();
        clip(&mut fx, AV, 0.0, 5.0, 2);
        let c = fx.p.comp_mut(fx.cid).unwrap();
        normalise(c);
        if let Some(e) = c.edit.as_mut() {
            e.ensure(false, 4);
        }
        drop_new_empty_tracks(c, 2, 2);
        assert_eq!(c.edit.as_ref().unwrap().video_tracks.len(), 3, "V3 holds the clip");
    }

    #[test]
    fn a_bus_gets_no_bar_and_spans_the_sequence() {
        let mut fx = fixture();
        let a = clip(&mut fx, MUSIC, 0.0, 5.0, 0);
        let comp_now = comp(&fx).clone();
        let mut bus = build::layer(&mut fx.p, &comp_now, "A1 Bus", LayerSource::Null, (1920, 1080), None);
        bus.audio_bus = Some(crate::audio_mix::AudioBus::Track(0));
        bus.in_point = secs(2.0);
        bus.out_point = secs(3.0);
        let bus_id = bus.id;
        fx.p.comp_mut(fx.cid).unwrap().layers.push(bus);
        let lay = layout(&fx.p, comp(&fx));
        assert!(lay.bars_of(bus_id).next().is_none(), "no lane or FX bar for a bus");
        assert_eq!(lay.fx_rows, 0);
        assert!(lay.bars_of(a).next().is_some());
        run_sync(&mut fx);
        let l = layer(&fx, bus_id);
        assert_eq!((l.in_point, l.out_point), (Tick::ZERO, comp(&fx).duration));
        assert!(l.clip.is_none(), "the sync never adopts a bus as a clip");
    }

    #[test]
    fn pan_is_a_balance_with_an_exact_centre() {
        assert_eq!(pan_gains(0.0), (1.0, 1.0));
        assert_eq!(pan_gains(100.0), (0.0, 1.0));
        assert_eq!(pan_gains(-50.0), (1.0, 0.5));
        assert_eq!(pan_gains(250.0), (0.0, 1.0));
        assert_eq!(pan_gains(f64::NAN), (1.0, 1.0));
    }
    /// The rows the quadratic check gave (every earlier clip of a row looked at).
    fn rows_oracle(comp: &Comp, lane: &[usize]) -> HashMap<usize, u16> {
        let mut v = lane.to_vec();
        v.sort_by_key(|&i| (comp.layers[i].in_point, i));
        let mut by_row: Vec<Vec<usize>> = Vec::new();
        let mut out = HashMap::new();
        for i in v {
            let r = by_row.iter().position(|row| row.iter().all(|&j| compatible(&comp.layers[i], &comp.layers[j]))).unwrap_or(by_row.len());
            if r == by_row.len() {
                by_row.push(vec![]);
            }
            by_row[r].push(i);
            out.insert(i, r as u16);
        }
        out
    }

    /// Overlapping clips, transitions, touching and zero-length clips on one track
    /// get the rows the quadratic check gave them.
    #[test]
    fn layout_rows_match_the_quadratic_check() {
        let mut fx = fixture();
        let mut seed = 7u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for k in 0..300 {
            let a = next(500) as f64 / 10.0;
            let len = [0.0, 0.5, 1.0, 2.0, 7.5][next(5) as usize];
            let id = clip(&mut fx, MUSIC, a, a + len, 0);
            if k % 3 == 0 {
                let l = fx.p.comp_mut(fx.cid).and_then(|c| c.layer_mut(id)).unwrap();
                l.clip.as_mut().unwrap().transition_in = Some(Transition::default());
            }
        }
        let c = comp(&fx);
        let lane: Vec<usize> = (0..c.layers.len()).collect();
        let want = rows_oracle(c, &lane);
        let lay = layout(&fx.p, c);
        let mut seen = 0;
        for b in lay.bars.iter().filter(|b| b.kind == BarKind::Audio) {
            let i = c.layers.iter().position(|l| l.id == b.layer).unwrap();
            assert_eq!(Some(&b.row), want.get(&i), "layer {i}");
            seen += 1;
        }
        assert_eq!(seen, 300);
        assert!(want.values().any(|r| *r > 1), "the fixture has overflow rows");
    }

    /// 10 000 clips one after another (a two-hour Single-word caption track) look
    /// at the clips still running, not at every earlier one (the hitch after each edit).
    #[test]
    fn layout_rows_look_only_at_running_clips() {
        let mut fx = fixture();
        let first = clip(&mut fx, MUSIC, 0.0, 0.3, 0);
        let proto = comp(&fx).layer(first).unwrap().clone();
        let mut layers = Vec::with_capacity(10_000);
        for k in 0..10_000 {
            let mut l = proto.clone();
            l.id = LayerId(fx.p.alloc());
            l.start_time = secs(k as f64 * 0.36);
            l.in_point = l.start_time;
            l.out_point = l.start_time + secs(0.3);
            layers.push(l);
        }
        fx.p.comp_mut(fx.cid).unwrap().layers = layers.into();
        ROW_CHECKS.with(|c| c.set(0));
        let lay = layout(&fx.p, comp(&fx));
        assert!(lay.bars.iter().all(|b| b.row == 0));
        let checks = ROW_CHECKS.with(std::cell::Cell::get);
        assert!(checks <= 10_000, "{checks} row members looked at for 10 000 clips");
    }
}
