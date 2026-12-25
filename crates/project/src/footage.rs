use super::settings::{Marker, yes};
use super::{ColorSpace, Deserialize, FrameRate, Serialize, Tick};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FootageKind {
    #[default]
    Video,
    Still,
    Sequence,
    Audio,
    /// A 3D model (glTF 2.0 / OBJ), placed as a model layer.
    Model,
    /// A data file (JSON, CSV, TSV) for data-driven animation: read by expressions through
    /// `footage(name).sourceData` / `sourceText` / `dataValue`; it has no pixels.
    Data,
}

/// Interpret Footage ▸ Fields and Pulldown ▸ Separate Fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FieldOrder {
    /// Progressive frames.
    #[default]
    Off,
    /// Interlaced, upper (odd) field first: each field becomes a frame at twice the rate.
    UpperFirst,
    LowerFirst,
}

impl FieldOrder {
    pub fn label(self) -> &'static str {
        match self {
            FieldOrder::Off => "Off",
            FieldOrder::UpperFirst => "Upper Field First",
            FieldOrder::LowerFirst => "Lower Field First",
        }
    }
    pub fn parse(s: &str) -> Option<FieldOrder> {
        match s.to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
            "off" | "none" | "progressive" => Some(FieldOrder::Off),
            "upper" | "upperfirst" | "upperfieldfirst" => Some(FieldOrder::UpperFirst),
            "lower" | "lowerfirst" | "lowerfieldfirst" => Some(FieldOrder::LowerFirst),
            _ => None,
        }
    }
}

/// File extensions of the movie containers footage is imported from (FilmCraft reads them). The
/// import and proxy file dialogs, the Media Browser and `effectcraft_media::is_importable` all go
/// by this list.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "m4v", "mov", "mkv", "webm", "mxf", "avi"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlphaMode {
    #[default]
    Straight,
    Premultiplied,
    Ignore,
}

/// Interpret Footage ▸ Cineon Settings ▸ Units: how the Converted Black and White Points are
/// shown and entered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CineonUnits {
    /// 10-bit code values (0–1023).
    #[default]
    TenBit,
    /// 8-bit values (0–255).
    EightBit,
    /// Floating point (0–1).
    Float,
}

impl CineonUnits {
    pub const ALL: [CineonUnits; 3] = [CineonUnits::TenBit, CineonUnits::EightBit, CineonUnits::Float];

    /// The id commands use: `10bit`, `8bit` or `float`.
    pub fn id(self) -> &'static str {
        match self {
            CineonUnits::TenBit => "10bit",
            CineonUnits::EightBit => "8bit",
            CineonUnits::Float => "float",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CineonUnits::TenBit => "10-bit",
            CineonUnits::EightBit => "8-bit",
            CineonUnits::Float => "Float",
        }
    }

    pub fn parse(s: &str) -> Option<CineonUnits> {
        match s.to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
            "10bit" | "10" => Some(CineonUnits::TenBit),
            "8bit" | "8" => Some(CineonUnits::EightBit),
            "float" | "32bit" => Some(CineonUnits::Float),
            _ => None,
        }
    }

    /// A 10-bit value (0–1023) in these units.
    pub fn from_ten_bit(self, v: f64) -> f64 {
        match self {
            CineonUnits::TenBit => v,
            CineonUnits::EightBit => v * 255.0 / 1023.0,
            CineonUnits::Float => v / 1023.0,
        }
    }

    /// A value in these units as a 10-bit value (0–1023).
    pub fn to_ten_bit(self, v: f64) -> f64 {
        match self {
            CineonUnits::TenBit => v,
            CineonUnits::EightBit => v * 1023.0 / 255.0,
            CineonUnits::Float => v * 1023.0,
        }
    }
}

/// Interpret Footage ▸ Cineon Settings of DPX and Cineon footage: how the file's logarithmic
/// (printing density) code values become the footage's pixels. Code values are counted in 10-bit
/// units whatever the file's bit depth.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CineonSettings {
    /// Logarithmic Conversion: convert the code values from log to the Current Gamma. When it
    /// is off, the code values are shown as stored.
    pub log_conversion: bool,
    /// Converted Black Point: the level the 10 Bit Black Point becomes (10-bit units).
    pub converted_black: f32,
    /// Converted White Point: the level the 10 Bit White Point becomes (10-bit units).
    pub converted_white: f32,
    /// 10 Bit Black Point: the code value of minimum density.
    pub black: f32,
    /// 10 Bit White Point: the code value of maximum density.
    pub white: f32,
    /// Current Gamma: the gamma the converted values are encoded with (1: linear light).
    pub gamma: f32,
    /// Highlight Rolloff (0–100): values near and above the white point ramp off gradually
    /// instead of clipping; 0 keeps over-range values.
    pub rolloff: f32,
    /// Units of the Converted Black and White Points.
    pub units: CineonUnits,
}

impl Default for CineonSettings {
    fn default() -> Self {
        CineonSettings {
            log_conversion: false,
            converted_black: 0.0,
            converted_white: 1023.0,
            black: 95.0,
            white: 685.0,
            gamma: 1.7,
            rolloff: 20.0,
            units: CineonUnits::TenBit,
        }
    }
}

impl CineonSettings {
    /// The highest 10-bit value.
    pub const MAX: f32 = 1023.0;

    /// A code value (0–1 of the 10-bit range) converted from log to the Current Gamma and the
    /// converted black and white levels (0–1; above 1 for over-range highlights).
    pub fn convert(&self, v: f32) -> f32 {
        let lin = cineon_log_to_lin(v, self.black, self.white, 1.0, self.gamma, self.rolloff);
        let out = (self.converted_black + (self.converted_white - self.converted_black) * lin) / Self::MAX;
        if out.is_finite() { out } else { 0.0 }
    }
}

/// Cineon log to linear, shared by Interpret Footage ▸ Cineon Settings and the Cineon Converter
/// effect. `v` is a code value as 0–1 of the 10-bit range; `black` and `white` are the 10 Bit
/// Black and White Points. The result is 0 at the black point and 1 at the white point, raised to
/// `scale / gamma`, with values above `1 - rolloff / 100` ramped off toward 1 (Highlight Rolloff
/// 0–100; 0 keeps over-range values). A Gamma below 0.01 is raised to 0.01. Cineon Settings passes
/// a `scale` of 1 (Gamma 1 gives linear light) and the Cineon Converter passes 1.7 (its default
/// Gamma 1.7 gives linear light).
pub fn cineon_log_to_lin(v: f32, black: f32, white: f32, scale: f32, gamma: f32, rolloff: f32) -> f32 {
    // Kodak printing density: 0.002 density per code value, negative gamma 0.6.
    let exposure = |code: f32| 10f32.powf((code - white) * 0.002 / 0.6);
    let offset = exposure(black);
    let mut lin = ((exposure(v * CineonSettings::MAX) - offset) / (1.0 - offset).max(1e-6)).max(0.0);
    lin = lin.powf(scale / gamma.max(0.01));
    let knee = 1.0 - (rolloff / 100.0).clamp(0.0, 0.99);
    if knee < 1.0 && lin > knee {
        let w = 1.0 - knee;
        lin = knee + w * (1.0 - (-(lin - knee) / w).exp());
    }
    lin
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Footage {
    pub path: String,
    pub kind: FootageKind,
    pub width: u32,
    pub height: u32,
    pub pixel_aspect: f64,
    pub frame_rate: FrameRate,
    /// Native rate before "Conform to frame rate".
    #[serde(default)]
    pub native_rate: Option<FrameRate>,
    pub duration: Tick,
    pub has_video: bool,
    pub has_audio: bool,
    pub alpha: AlphaMode,
    #[serde(default)]
    pub premul_color: [f32; 3],
    #[serde(default = "one")]
    pub loop_count: u32,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub missing: bool,
    /// Image sequence files (when kind = Sequence).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sequence: Vec<String>,
    /// Colour profile (from the file's metadata, or Interpret Footage). `None` = sRGB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_profile: Option<ColorSpace>,
    /// One layer of a layered file (Photoshop) instead of its merged image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<SourceLayer>,
    /// Interpret Footage ▸ Fields and Pulldown ▸ Separate Fields.
    #[serde(default, skip_serializing_if = "is_default")]
    pub fields: FieldOrder,
    /// Interpret Footage ▸ Alpha ▸ Invert Alpha.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invert_alpha: bool,
    /// Interpret Footage ▸ Color ▸ Interpret As Linear Light: the file's values are linear.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub linear_light: bool,
    /// Interpret Footage ▸ Color ▸ Preserve RGB: the file's values enter the composition
    /// unconverted. Float footage (OpenEXR, float TIFF) is not sRGB-encoded on decode, and the
    /// colour profile, Interpret As Linear Light and the working space don't apply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_rgb: bool,
    /// Interpret Footage ▸ Cineon Settings (DPX and Cineon files only; [`Footage::cineon_applies`]).
    #[serde(default, skip_serializing_if = "is_default")]
    pub cineon: CineonSettings,
    /// Data footage ([`FootageKind::Data`]): the file's text (JSON, CSV or TSV), kept in the
    /// project so expressions read it everywhere (and on the web).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    /// PDF / Illustrator footage: the page shown (0-based; File ▸ Import ▸ Page).
    #[serde(default, skip_serializing_if = "is_default")]
    pub page: u32,
    /// Labels of a movie's audio tracks in file order (Audio ▸ Audio Track, see
    /// [`crate::audio_tracks`]). Empty when the file wasn't probed for tracks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio_tracks: Vec<String>,
    /// Interpret Footage ▸ Remove Duplicate Frames: the video plays only these frames,
    /// back to back ([`Footage::play_duration`]). `duration` stays the file's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup: Option<DedupMap>,
    /// What was said, per audio track (0 = the file's first), media time ([`crate::captions`]).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty", deserialize_with = "crate::captions::de_transcripts")]
    pub transcripts: std::collections::BTreeMap<u32, std::sync::Arc<crate::captions::Transcript>>,
    /// Image sequences imported with Force Alphabetical Order: the files play one after another
    /// and their numbering doesn't count (otherwise a gap in it shows a placeholder, as in After
    /// Effects; [`sequence`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub alphabetical: bool,
    /// Interpret Footage ▸ Start Timecode ▸ Override Start: the frame (at the footage's frame
    /// rate) its timecode shows at its first frame. `None` = Use Source File Timecode (shown
    /// from 0: [`Footage::file_timecode`] isn't used here yet). It only relabels source time, as
    /// in After Effects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_timecode: Option<i64>,
    /// The start timecode recorded in the file, in frames at its own frame rate (`native_rate`,
    /// else `frame_rate`). Read when probing; importing an EDL uses it to turn the list's source
    /// timecodes into footage time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_timecode: Option<i64>,
    /// Markers the file carries (a WAV's cue points and XMP markers), at footage time. A layer
    /// made from the footage starts with them, and Update Markers From Source copies new ones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub markers: Vec<Marker>,
    /// Interpret Footage ▸ AI Processing: what runs on every decoded frame, in
    /// order (restoration, then upscaling), after frame blending and before the interpretation
    /// (Invert Alpha, Linear Light). The declared `width`/`height` stay the file's: an upscaled
    /// frame covers the same layer area at more pixels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ai: Vec<FrameProcess>,
    /// How this depth map sequence was baked (Layer ▸ Generate Depth Map Layer), so
    /// it can be checked against its source's timing and baked again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_bake: Option<DepthBake>,
    /// Saved In / Out marks (source frames; [`crate::footage_marks`]).
    #[serde(default, skip_serializing_if = "is_default")]
    pub marks: crate::footage_marks::Marks,
    /// Markers the user logged on the footage (Footage panel: M); kept apart from
    /// `markers` so Reload Footage keeps them ([`crate::footage_marks::UserMarkers`]).
    #[serde(default, skip_serializing_if = "is_default")]
    pub user_markers: crate::footage_marks::UserMarkers,
    /// PDF / Illustrator footage (`.pdf`, `.ai`; not EPS) from an After Effects project: the page
    /// is framed as After Effects places it (the ArtBox, `/Rotate` ignored) and drawn to fill
    /// `width` × `height`, the size After Effects stored, which the layers' anchors and masks are
    /// measured against. Other footage (and every project saved before this field) shows
    /// the page as a PDF viewer does, at its own size.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub placed_page: bool,
    /// Hollistic: a movie whose frames don't follow one steady rate (found when it is
    /// probed). It plays and exports by its frames' real times (`effectcraft_media::vfr`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vfr: bool,
}

/// A depth map bake ([`Footage::depth_bake`]): what it was made from and with
/// which settings, and the timing fingerprint of the source's frames at the baked times.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DepthBake {
    /// The source layer and its composition.
    pub comp: crate::ItemId,
    pub layer: crate::LayerId,
    pub model: String,
    /// `percentile` or `minMax`.
    pub normalise: String,
    /// 8 or 16.
    pub bits: u8,
    /// `workArea` or `entire`.
    pub range: String,
    /// Which source frame (and in-between) each baked frame showed, hashed (hex).
    pub fingerprint: String,
    /// Steady depth — whether the maps were stabilised over time, and how strongly
    /// (0…1). `None`: baked before Steady existed (the frames stay as they are; Regenerate
    /// bakes them with Steady, the default now).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_strength: Option<f64>,
    /// Depth model comparison — the model's working size (pixels; `None`: the model's
    /// own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u32>,
}

impl Footage {
    /// The depth model of the AI processing chain's Depth step, if any.
    pub fn ai_depth(&self) -> Option<&str> {
        self.ai.iter().find_map(|s| match s {
            FrameProcess::Depth { model } => Some(model.as_str()),
            _ => None,
        })
    }

    /// Restore or Depth is still on the chain. An Upscale step is ignored.
    pub fn ai_live(&self) -> bool {
        self.ai.iter().any(|s| !matches!(s, FrameProcess::Upscale { .. }))
    }
}

/// One step of a footage item's AI processing chain ([`Footage::ai`]).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum FrameProcess {
    /// A restoration model (denoise, deblock, …) at the frame's size, with its settings.
    Restore {
        method: String,
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        params: std::collections::BTreeMap<String, f64>,
    },
    /// A super-resolution model, 2× or 4×.
    Upscale { model: String, factor: u8 },
    /// A depth model's map of each frame for the 3D Channel effects (Depth Matte,
    /// Depth of Field, Fog 3D, …) when the footage has no depth channel of its own. It doesn't
    /// change the frame's pixels.
    Depth { model: String },
}

impl FrameProcess {
    /// How many times larger the step makes the frame (1 for restoration).
    pub fn factor(&self) -> u32 {
        match self {
            FrameProcess::Restore { .. } => 1,
            FrameProcess::Upscale { factor, .. } => u32::from(*factor).max(1),
            FrameProcess::Depth { .. } => 1,
        }
    }

    /// `Upscale 2× (compact)`, `Restore (denoise)`.
    pub fn label(&self) -> String {
        match self {
            FrameProcess::Restore { method, .. } => format!("Restore ({method})"),
            FrameProcess::Upscale { model, factor } => format!("Upscale {factor}× ({model})"),
            FrameProcess::Depth { model } => format!("Depth ({model})"),
        }
    }

    /// The step changes the frame's pixels (a Depth step doesn't).
    pub fn changes_pixels(&self) -> bool {
        !matches!(self, FrameProcess::Depth { .. })
    }
}

/// Short form: cache keys hash footage through `Debug`, and change only with the chain.
impl std::fmt::Debug for FrameProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameProcess::Restore { method, params } => write!(f, "restore({method} {params:?})"),
            FrameProcess::Upscale { model, factor } => write!(f, "upscale({model} {factor})"),
            FrameProcess::Depth { model } => write!(f, "depth({model})"),
        }
    }
}

/// The frames of a video kept after removing duplicates (held animation drawings).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DedupMap {
    /// Kept frame indices at the footage's frame rate, ascending (the first frame is kept).
    pub kept: Vec<u32>,
    /// Frames in the file when it was analysed.
    pub total: u32,
    /// `ssim` or `mse`.
    pub method: String,
    /// 0–100 (higher removes more).
    pub sensitivity: f32,
    /// Keep the file's timing: each kept frame stays where it was in the file and lasts
    /// until the next one (frame blending makes the frames between), instead of the kept frames
    /// playing back to back. Animation on twos / threes keeps its speed and its time remapping.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub timed: bool,
    /// New Composition from Kept Frames' copy: the rate the footage was interpreted at
    /// before the copy was conformed to the drawing rate (that rate ÷ the drawing's length), so
    /// its kept drawings play back to back at real speed. Restore Dead Frames goes back to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed_from: Option<FrameRate>,
}

impl DedupMap {
    /// The file frame shown at virtual frame `k` (holds the ends; loops like `loop_count`).
    pub fn real_frame(&self, k: i64, loops: u32) -> i64 {
        let n = self.kept.len() as i64;
        if n == 0 {
            return k;
        }
        let v = if loops > 1 && k >= 0 && k < n.saturating_mul(loops as i64) { k % n } else { k.clamp(0, n - 1) };
        self.kept.get(v as usize).map_or(k, |&r| r as i64)
    }

    /// For a [`DedupMap::timed`] map, the virtual frame at file frame position `i + w`
    /// (`0 ≤ w < 1`): the last kept frame at or before it, and how far the position is towards the
    /// next kept frame (frame blending's in-between of the two). The ends hold; loops like
    /// [`DedupMap::real_frame`].
    pub fn timed_position(&self, i: i64, w: f64, loops: u32) -> (i64, f64) {
        let n = self.kept.len() as i64;
        if n == 0 {
            return (i, w);
        }
        let total = i64::from(self.total.max(1));
        let (lap, i) = if loops > 1 && i >= 0 && i < total.saturating_mul(i64::from(loops)) { (i / total, i % total) } else { (0, i) };
        let at = self.kept.partition_point(|&r| i64::from(r) <= i) as i64 - 1;
        if at < 0 {
            // Before the first kept frame: held, or in a later lap on the way from the last lap's
            // last kept frame.
            let (first, last) = (i64::from(self.kept[0]), i64::from(self.kept[n as usize - 1]));
            let span = total - last + first;
            return if lap > 0 && span > 0 { (lap * n - 1, (((i + total - last) as f64 + w) / span as f64).clamp(0.0, 1.0)) } else { (lap * n, 0.0) };
        }
        let a = i64::from(self.kept[at as usize]);
        let span = match self.kept.get(at as usize + 1) {
            Some(&b) => i64::from(b) - a,
            // The last kept frame: towards the next lap's first, else held.
            None if lap + 1 < i64::from(loops) => total - a + i64::from(self.kept[0]),
            None => 0,
        };
        let w = if span > 0 { (((i - a) as f64 + w) / span as f64).clamp(0.0, 1.0) } else { 0.0 };
        (lap * n + at, w)
    }
}

/// Short form: cache keys hash footage through `Debug`, and the frame list is long.
impl std::fmt::Debug for DedupMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.kept.hash(&mut h);
        write!(f, "DedupMap({} of {}, {} {}, {:016x})", self.kept.len(), self.total, self.method, self.sensitivity, h.finish())?;
        if self.timed { write!(f, " timed") } else { Ok(()) }
    }
}

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

impl Default for Footage {
    fn default() -> Self {
        Footage {
            path: String::new(),
            kind: FootageKind::Still,
            width: 0,
            height: 0,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::FPS_30,
            native_rate: None,
            duration: Tick::ZERO,
            has_video: false,
            has_audio: false,
            alpha: AlphaMode::Straight,
            premul_color: [0.0; 3],
            loop_count: 1,
            codec: String::new(),
            missing: false,
            sequence: vec![],
            color_profile: None,
            fields: FieldOrder::Off,
            invert_alpha: false,
            linear_light: false,
            preserve_rgb: false,
            cineon: CineonSettings::default(),
            data: None,
            layer: None,
            page: 0,
            audio_tracks: vec![],
            dedup: None,
            transcripts: std::collections::BTreeMap::new(),
            alphabetical: false,
            start_timecode: None,
            file_timecode: None,
            markers: vec![],
            ai: vec![],
            depth_bake: None,
            marks: crate::footage_marks::Marks(None),
            user_markers: Default::default(),
            placed_page: false,
            vfr: false, // Hollistic
        }
    }
}

impl Footage {
    /// The file is DPX or Cineon (the formats Interpret Footage ▸ Cineon Settings applies to).
    pub fn is_cineon_file(&self) -> bool {
        let ext = std::path::Path::new(&self.path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        matches!(ext.as_str(), "dpx" | "cin")
    }

    /// Cineon Settings ▸ Logarithmic Conversion applies: it is on and the file is DPX or Cineon.
    pub fn cineon_applies(&self) -> bool {
        self.cineon.log_conversion && self.is_cineon_file()
    }

    /// How long the video plays: the file's duration, or with duplicate frames removed
    /// the kept frames back to back.
    pub fn play_duration(&self) -> Tick {
        match &self.dedup {
            // A timed map keeps the file's timing.
            Some(d) if !d.timed && !d.kept.is_empty() && matches!(self.kind, FootageKind::Video | FootageKind::Sequence) => {
                self.frame_rate.tick_of(d.kept.len() as i64)
            }
            _ => self.duration,
        }
    }

    /// Interpret As Linear Light applies (Preserve RGB passes the file's values through).
    pub fn linear_light_applies(&self) -> bool {
        self.linear_light && !self.preserve_rgb
    }

    /// How long the footage plays: its duration times Interpret Footage ▸ Loop.
    /// Of the frames that play ([`Footage::play_duration`]: Remove Duplicate Frames).
    pub fn looped_duration(&self) -> Tick {
        Tick(self.play_duration().0.saturating_mul(self.loop_count.max(1) as i64))
    }

    /// Source time as the footage's timecode: its frame `frame` from Start Timecode
    /// (`0:00:41:20`), as the Footage panel shows it.
    pub fn timecode(&self, frame: i64) -> String {
        effectcraft_time::format_timecode_ae(frame.saturating_add(self.start_timecode.unwrap_or(0)), self.frame_rate, false)
    }

    /// The data format of data footage: `json`, `csv` or `tsv` (from the file extension).
    pub fn data_format(&self) -> Option<&'static str> {
        if self.kind != FootageKind::Data {
            return None;
        }
        let ext = std::path::Path::new(&self.path).extension().and_then(std::ffi::OsStr::to_str).unwrap_or("").to_ascii_lowercase();
        Some(match ext.as_str() {
            "csv" => "csv",
            "tsv" | "tab" => "tsv",
            _ => "json",
        })
    }
}

/// A proxy: a stand-in file used instead of a footage item or composition (File ▸ Set Proxy /
/// Create Proxy), when its Use Proxy switch is on and the render's Proxy Use allows it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proxy {
    /// The proxy's footage (path, size, rate…; File ▸ Interpret Footage ▸ Proxy edits it).
    pub footage: Footage,
    /// Use Proxy (the Project panel's proxy indicator: filled = in use, hollow = set but off).
    #[serde(default = "yes")]
    pub enabled: bool,
}

/// A layer of a layered still (a Photoshop document, or a PDF / Illustrator / EPS file) used as
/// footage (File ▸ Import ▸ Composition / Composition – Retain Layer Sizes, or Choose Layer).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLayer {
    /// Layer record index in the file (bottom of the stack = 0).
    pub index: u32,
    pub name: String,
    /// The footage is the layer's own bounds (Retain Layer Sizes) rather than the document size.
    #[serde(default)]
    pub layer_size: bool,
    /// A Photoshop smart object: the unique id of its embedded file (linked layer data), which
    /// is the footage instead of the layer's pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedded: Option<String>,
    /// A smart object with a perspective quad or a warp: the footage is its embedded file baked
    /// as placed (warped and pinned to its corners) over the placed bounds in document space.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub placed: bool,
}

fn one() -> u32 {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Solid {
    pub color: [f32; 3],
    pub width: u32,
    pub height: u32,
    pub pixel_aspect: f64,
}
