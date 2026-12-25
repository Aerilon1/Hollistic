//! A Render Queue item's settings panel: what its twirl opens. Titled, collapsible
//! sections of labelled rows (dropdowns, sliders with a typed number, checkboxes), in one to three
//! columns by the panel's width, then a line with the written size and the estimated file size.
//!
//! Every control runs the `renderQueue.*` command the old menus ran, one undo step per change: a
//! slider or a scrubbed number shows its value locally and dispatches once on release. Automation
//! ids are `renderQueue.item.<n>.<row key>`, with `.value` / `.auto` for a slider's number and Auto
//! box, `.<param>` for a row of numbers and `.section.<key>` (and its `.twirl`) for a section's header.
//!
//! [`build`] is a pure function from the item to its rows, so the model is cached until the project
//! changes ([`model_for`]: no comp measuring or template listing per frame) and a test can walk
//! the upstream menu functions against it (`every_menu_entry_has_a_control`). Those menus are kept
//! for that walk and for merges.

use super::{mark, pick_output};
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};
use effectcraft_engine::project::Comp;
use effectcraft_engine::project::audio_mix::{BROADCAST, CEILING_RANGE, MAX_GAIN_RANGE, PODCAST, STREAMING, TARGET_RANGE};
use effectcraft_engine::project::render_queue::{
    AlphaMode, AudioFormat, AudioOutput, Channels, ChapterMode, CodecProfile, ColorDepth, CurrentOrOff, EffectsMode, FieldRender, OpusApplication,
    OutputFormat, OutputModule, PostRenderAction, ProResProfile, ProxyUse, Pulldown, RESIZE_PRESETS, RateControlMode, RenderLog, RenderQuality,
    RenderQueueItem, RenderStatus, ResizeQuality, SwitchOverride, TimeSpan, VideoCodecOptions, VideoEncoder, WebmVideoCodec,
};
use effectcraft_engine::project::render_templates::RenderTemplates;
use effectcraft_engine::time::{FrameRate, Tick, format_timecode_frames, parse_timecode};
use egui::{Align2, Id, Rect, Sense, Stroke, Ui, pos2, vec2};
use serde_json::{Value, json};
use std::sync::{Arc, Weak};

const SET: &str = "renderQueue.setRenderSettings";
const OUT: &str = "renderQueue.setOutputModule";
const TO: &str = "renderQueue.setOutput";
const LOG: &str = "renderQueue.setLog";

const ROW_H: f32 = 24.0;
const HEAD_H: f32 = 24.0;
const SECTION_GAP: f32 = 8.0;
const PAD: f32 = 8.0;
const COL_GAP: f32 = 20.0;
const COL_MAX_W: f32 = 620.0;
const NUM_W: f32 = 80.0;
const NUM_CELL_W: f32 = 104.0;
const SUMMARY_H: f32 = 20.0;

// ---------------------------------------------------------------- which items are open

/// The list of items the user twirled closed; `rq-ui` holds the ones they twirled open.
pub(super) fn closed_id() -> Id {
    Id::unique("rq-closed")
}

/// The item open by default: the first checked one not yet rendered (finished items stay checked),
/// or when all of them are done the first checked one.
pub(super) fn default_open(queue: &[RenderQueueItem]) -> Option<u64> {
    queue.iter().find(|i| i.render && i.status != RenderStatus::Done).or_else(|| queue.iter().find(|i| i.render)).map(|i| i.id)
}

/// An item the user twirled keeps their choice; any other follows [`default_open`].
pub(super) fn is_open(id: u64, open: &[u64], closed: &[u64], first: Option<u64>) -> bool {
    open.contains(&id) || (!closed.contains(&id) && first == Some(id))
}

/// The twirl of an item that `was_open`.
pub(super) fn twirled(id: u64, was_open: bool, open: &mut Vec<u64>, closed: &mut Vec<u64>) {
    open.retain(|i| *i != id);
    closed.retain(|i| *i != id);
    if was_open {
        closed.push(id);
    } else {
        open.push(id);
    }
}

// ---------------------------------------------------------------- the model

/// One entry of a dropdown; the label `-` is a separator, `{"form": …}` opens that form.
#[derive(Clone, Debug)]
struct Opt {
    label: String,
    params: Value,
}

fn opt(label: impl Into<String>, params: Value) -> Opt {
    Opt { label: label.into(), params }
}

fn sep() -> Opt {
    opt("-", Value::Null)
}

/// How a slider's track rounds the value a drag picks (typed values aren't rounded).
#[derive(Clone, Copy, Debug)]
enum Snap {
    Whole,
    Tenth,
    /// 0.1 Mbps below 10, whole Mbps below 100, 5 above.
    Mbps,
}

impl Snap {
    fn apply(self, v: f64) -> f64 {
        match self {
            Snap::Whole => v.round(),
            Snap::Tenth => (v * 10.0).round() / 10.0,
            Snap::Mbps if v < 10.0 => (v * 10.0).round() / 10.0,
            Snap::Mbps if v < 100.0 => v.round(),
            Snap::Mbps => (v / 5.0).round() * 5.0,
        }
    }
}

/// A number you scrub or type, in display units (`value × scale` is what the command gets).
#[derive(Clone, Debug)]
struct Num {
    /// The command parameter, also the automation id's last part in a row of numbers.
    param: &'static str,
    /// The letter before it in a row of numbers.
    caption: &'static str,
    value: f64,
    /// What typing accepts (clamped): the engine's whole range.
    range: (f64, f64),
    decimals: usize,
    speed: f64,
    suffix: &'static str,
    scale: f64,
    /// The command wants a whole number.
    int: bool,
    /// Other parameters sent with it.
    base: Value,
    /// Shown greyed (the value of an Auto), still editable.
    dim: bool,
    /// Shown greyed and not editable.
    locked: bool,
    /// Set for Start / End, which show timecode and store a frame.
    timecode: Option<FrameRate>,
}

fn num(param: &'static str, value: f64, range: (f64, f64), decimals: usize, suffix: &'static str) -> Num {
    Num {
        param,
        caption: "",
        value,
        range,
        decimals,
        speed: 1.0,
        suffix,
        scale: 1.0,
        int: decimals == 0,
        base: json!({}),
        dim: false,
        locked: false,
        timecode: None,
    }
}

/// Snap a render-queue custom start or end (seconds) to the nearest frame.
fn snap_seconds_to_frame(seconds: f64, rate: FrameRate) -> f64 {
    if !seconds.is_finite() {
        return 0.0;
    }
    // The engine's tick snap, so 23.976 and 29.97 land on a real frame.
    rate.snap_nearest(Tick::from_seconds_f64(seconds)).seconds()
}

impl Num {
    /// The value at the command's scale.
    fn out(&self, v: f64) -> f64 {
        // A custom start or end is stored on a frame.
        let v = self.timecode.map_or(v, |rate| snap_seconds_to_frame(v, rate));
        if self.int { (v * self.scale).round() } else { v * self.scale }
    }
    /// The command's parameters for `v`.
    fn params(&self, v: f64) -> Value {
        let mut p = self.base.clone();
        let x = self.out(v);
        if let Some(m) = p.as_object_mut() {
            m.insert(self.param.to_string(), if self.int { json!(x as i64) } else { json!(x) });
        }
        p
    }
    fn unchanged(&self, v: f64) -> bool {
        (self.out(v) - self.out(self.value)).abs() < 1e-6
    }
}

/// An Auto box beside a slider.
#[derive(Clone, Debug)]
struct Auto {
    on: bool,
    on_params: Value,
    off_params: Value,
}

#[derive(Clone, Debug)]
struct Slider {
    num: Num,
    /// The track's ends (not a limit on the number).
    track: (f64, f64),
    log: bool,
    snap: Snap,
    auto: Option<Auto>,
}

impl Slider {
    fn fraction(&self, v: f64) -> f32 {
        let (a, b) = self.track;
        let f = if self.log { (v.max(a) / a).ln() / (b / a).ln() } else { (v - a) / (b - a) };
        f.clamp(0.0, 1.0) as f32
    }
    fn at(&self, f: f32) -> f64 {
        let (a, b) = self.track;
        let f = f64::from(f.clamp(0.0, 1.0));
        let v = if self.log { a * (b / a).powf(f) } else { a + (b - a) * f };
        self.snap.apply(v).clamp(a, b)
    }
}

#[derive(Clone, Debug)]
enum Ctl {
    Drop {
        current: String,
        options: Vec<Opt>,
        selected: Option<usize>,
        /// A number beside the dropdown (a custom frame rate, a loudness target).
        extra: Option<Num>,
    },
    Check {
        on: bool,
        params: Value,
    },
    Slider(Box<Slider>),
    Numbers(Vec<Num>),
    /// Output To: its name-template menu and the path.
    OutputPath,
}

#[derive(Clone, Debug)]
struct Row {
    /// The automation id's last part.
    key: &'static str,
    label: String,
    cmd: &'static str,
    ctl: Ctl,
    /// Why it is greyed: another setting turns it off.
    off: Option<String>,
}

#[derive(Clone, Debug)]
struct Section {
    /// Runs across the columns.
    wide: bool,
    key: &'static str,
    title: String,
    rows: Vec<Row>,
}

/// What an open item draws.
#[derive(Debug)]
pub(super) struct Model {
    sections: Vec<Section>,
    /// The written size and rate, duration and so on.
    summary: String,
    /// "Estimated file size: …", only when the rate control makes it knowable.
    estimate: Option<String>,
    resolved: Option<String>,
}

fn row(key: &'static str, label: &str, cmd: &'static str, ctl: Ctl) -> Row {
    Row { key, label: label.to_string(), cmd, ctl, off: None }
}

impl Row {
    fn off_when(mut self, off: bool, why: &str) -> Row {
        if off {
            self.off = Some(why.to_string());
        }
        self
    }
}

fn drop_row(key: &'static str, label: &str, cmd: &'static str, current: String, options: Vec<Opt>, selected: Option<usize>) -> Row {
    row(key, label, cmd, Ctl::Drop { current, options, selected, extra: None })
}

/// An upstream row label, translated with its colon, in the label column (which has none).
fn no_colon(label: &str) -> &str {
    label.trim_end_matches([':', '：'])
}

/// A dropdown over a list of values: `(value, label, params)`.
fn choice<T: PartialEq>(key: &'static str, label: &str, cmd: &'static str, cur: &T, list: Vec<(T, String, Value)>) -> Row {
    let selected = list.iter().position(|(v, ..)| v == cur);
    let current = selected.and_then(|i| list.get(i)).map(|(_, l, _)| l.clone()).unwrap_or_default();
    drop_row(key, label, cmd, current, list.into_iter().map(|(_, l, p)| opt(l, p)).collect(), selected)
}

fn check(key: &'static str, label: &str, cmd: &'static str, on: bool, params: Value) -> Row {
    row(key, label, cmd, Ctl::Check { on, params })
}

fn slider(key: &'static str, label: &str, cmd: &'static str, s: Slider) -> Row {
    row(key, label, cmd, Ctl::Slider(Box::new(s)))
}

/// What [`build`] needs from the session.
pub(super) struct Inputs<'a> {
    pub it: &'a RenderQueueItem,
    pub comp: Option<&'a Comp>,
    pub available: &'a [OutputFormat],
    pub templates: &'a RenderTemplates,
    /// The comp has something to hear (Audio Output: Auto).
    pub comp_audio: bool,
    pub resolved: Option<String>,
    /// Why this GPU's NVENC can't encode the item's format (`None`: it can, or not known).
    pub nvenc: Option<&'a str>,
}

/// The rows of an item, in the panel's order. Only what the format can use is here; what another
/// setting turns off is greyed with the reason.
pub(super) fn build(i: &Inputs) -> Model {
    let o = &i.it.output;
    let size = i.comp.map(|c| o.sizing(c, &i.it.settings));
    let audio_only = o.format.is_audio_only();
    let mut sections = vec![
        Section { wide: true, key: "preset", title: tr("Preset").into(), rows: preset_rows(i, size) },
        Section { wide: false, key: "output", title: tr("Output").into(), rows: output_rows(i) },
        Section { wide: false, key: "video", title: tr("Video").into(), rows: video_rows(i, size) },
        Section { wide: false, key: "sizeTime", title: tr("Size & Time").into(), rows: size_time_rows(i, size) },
        Section { wide: false, key: "render", title: tr("Render").into(), rows: render_rows(i.it, audio_only) },
    ];
    if o.format.supports_audio() {
        sections.push(Section { wide: false, key: "audio", title: tr("Audio").into(), rows: audio_rows(o) });
        sections.push(Section { wide: false, key: "loudness", title: tr("Loudness").into(), rows: loudness_rows(o) });
    }
    sections.push(Section { wide: false, key: "extras", title: tr("Extras").into(), rows: extra_rows(i.it) });
    sections.retain(|s| !s.rows.is_empty());
    let (summary, estimate) = summary_lines(i, size);
    Model { sections, summary, estimate, resolved: i.resolved.clone() }
}

fn preset_rows(i: &Inputs, size: Option<(u32, u32, f64)>) -> Vec<Row> {
    let (it, o) = (i.it, &i.it.output);
    let list = i.templates.render_settings_list();
    let selected = list.iter().position(|t| t.name == it.settings.name);
    let mut options: Vec<Opt> = list.iter().map(|t| opt(&t.name, json!({"template": t.name}))).collect();
    options.extend([sep(), opt(tr("Make Template…"), json!({"form": "makeRenderTemplate"}))]);
    let settings = drop_row("renderSettings", tr("Render Settings"), SET, it.settings.summary(), options, selected);
    let list: Vec<_> = i.templates.output_module_list().into_iter().filter(|t| i.available.contains(&t.format)).collect();
    let selected = list.iter().position(|t| t.name == o.name);
    let mut options: Vec<Opt> = list.iter().map(|t| opt(&t.name, json!({"template": t.name}))).collect();
    options.extend([sep(), opt(tr("Make Template…"), json!({"form": "makeOutputTemplate"}))]);
    let module = drop_row("outputModule", tr("Output Module"), OUT, o.summary_sized(size), options, selected);
    vec![settings, module]
}

fn output_rows(i: &Inputs) -> Vec<Row> {
    let (s, o) = (&i.it.settings, &i.it.output);
    let formats: Vec<_> = OutputFormat::ALL.into_iter().filter(|f| i.available.contains(f)).collect();
    let selected = formats.iter().position(|f| *f == o.format);
    let options = formats.iter().map(|f| opt(f.label(), json!({"format": format!("{f:?}")}))).collect();
    let mut v = vec![
        drop_row("format", tr("Format"), OUT, o.format.label().to_string(), options, selected),
        row("outputPath", no_colon(tr("Output To:")), TO, Ctl::OutputPath),
    ];
    if o.format.is_sequence() {
        v.push(check("skipExisting", tr("Skip Existing Files"), SET, s.skip_existing, json!({"skipExisting": !s.skip_existing})));
    }
    v.push(check("storageOverflow", tr("Use Storage Overflow"), SET, s.storage_overflow, json!({"storageOverflow": !s.storage_overflow})));
    v
}

fn bitrate_row(o: &OutputModule, size: Option<(u32, u32, f64)>) -> Row {
    let shown = size.map_or(o.bitrate_kbps, |(w, h, f)| o.effective_bitrate_kbps(w, h, f));
    // (WebM has no Auto: `bitrate_is_auto` is off for it, whatever the flag says.)
    let auto = VideoEncoder::applies_to(o.format).then(|| Auto {
        on: o.bitrate_is_auto(),
        on_params: json!({"bitrate": "auto"}),
        off_params: json!({"bitrate": shown}),
    });
    let value = Num { speed: 0.05, scale: 1000.0, int: true, dim: o.bitrate_is_auto(), ..num("bitrate", f64::from(shown) / 1000.0, (0.05, 500.0), 1, " Mbps") };
    slider("bitrate", tr("Bitrate"), OUT, Slider { num: value, track: (1.0, 200.0), log: true, snap: Snap::Mbps, auto })
}

fn quality_row(q: u8) -> Row {
    let value = Num { speed: 0.25, ..num("quality", f64::from(q), (1.0, 100.0), 0, "") };
    slider("quality", tr("Quality"), OUT, Slider { num: value, track: (1.0, 100.0), log: false, snap: Snap::Whole, auto: None })
}

fn keyframes_row(o: &OutputModule, size: Option<(u32, u32, f64)>) -> Row {
    let auto_on = o.keyframe_interval == 0;
    let shown = if auto_on { size.map_or(0, |(_, _, f)| o.keyint(f)) } else { o.keyframe_interval };
    let auto = Auto { on: auto_on, on_params: json!({"keyframeInterval": 0}), off_params: json!({"keyframeInterval": shown.max(1)}) };
    let value = Num { dim: auto_on, ..num("keyframeInterval", f64::from(shown), (1.0, 100_000.0), 0, " f") };
    slider("keyframes", tr("Key Frames"), OUT, Slider { num: value, track: (1.0, 600.0), log: true, snap: Snap::Whole, auto: Some(auto) })
}

/// HEVC / AV1 (and AV1 in WebM) options: `codec_menu`'s.
fn codec_rows(o: &OutputModule, size: Option<(u32, u32, f64)>, v: &mut Vec<Row>) {
    let c = &o.codec;
    let profiles = CodecProfile::ALL.into_iter().map(|p| (p, p.label().to_string(), json!({"profile": format!("{p:?}").to_ascii_lowercase()}))).collect();
    v.push(choice("profile", tr("Profile"), OUT, &c.profile, profiles));
    let mut levels = vec![(None, tr("Auto").to_string(), json!({"level": "auto"}))];
    // The common HEVC / AV1 levels (every level is reachable over the control channel).
    for l in [30u8, 31, 40, 41, 50, 51, 52] {
        debug_assert!(VideoCodecOptions::HEVC_LEVELS.contains(&l) && VideoCodecOptions::AV1_LEVELS.contains(&l));
        let name = format!("{}.{}", l / 10, l % 10);
        levels.push((Some(l), name.clone(), json!({"level": name})));
    }
    let mut level = choice("level", tr("Level"), OUT, &c.level, levels);
    if let Ctl::Drop { current, selected: None, .. } = &mut level.ctl {
        *current = c.level_label(); // set over the control channel
    }
    v.push(level);
    let modes = [RateControlMode::Bitrate, RateControlMode::Quality]
        .into_iter()
        .map(|r| (r, r.label().to_string(), json!({"rateControl": format!("{r:?}").to_ascii_lowercase()})))
        .collect();
    v.push(choice("rateControl", tr("Rate Control"), OUT, &c.rate_control, modes));
    v.push(if c.rate_control == RateControlMode::Bitrate { bitrate_row(o, size) } else { quality_row(c.quality) });
    v.push(keyframes_row(o, size));
}

/// The line under a queued item set to NVENC whose codec this GPU's NVENC lacks
/// (`missing`: why, from [`nvenc_missing`]): the render will use the software encoder.
pub(super) fn nvenc_warning(it: &RenderQueueItem, missing: Option<&str>) -> Option<String> {
    let o = &it.output;
    if !it.render || it.status != RenderStatus::Queued || !matches!(o.encoder, VideoEncoder::Nvenc | VideoEncoder::Auto) {
        return None;
    }
    missing.map(|why| format!("{why}: this item will use the software encoder"))
}

/// Why this GPU's NVENC can't encode `it`'s format ("this GPU's NVENC has no AV1
/// encoder"), from the host (the GPU is asked in the background once an item uses NVENC; `None`
/// until it answers, and for items on the software encoder).
pub(super) fn nvenc_missing(app: &EffectcraftApp, it: &RenderQueueItem) -> Option<String> {
    if !matches!(it.output.encoder, VideoEncoder::Nvenc | VideoEncoder::Auto) {
        return None;
    }
    app.hooks.nvenc_missing.as_ref().and_then(|f| f(it.output.format))
}

/// An image sequence's first file number (Auto: the composition's frames).
fn start_number_row(i: &Inputs) -> Row {
    let o = &i.it.output;
    let shown = i.comp.map_or(0, |c| o.first_number(&i.it.settings, c)).max(0);
    let auto = Auto { on: o.start_number.is_none(), on_params: json!({"startNumber": "auto"}), off_params: json!({"startNumber": shown}) };
    let value = Num { dim: auto.on, ..num("startNumber", shown as f64, (0.0, f64::from(OutputModule::MAX_START_NUMBER)), 0, "") };
    slider("startNumber", tr("Start Number"), OUT, Slider { num: value, track: (0.0, 2000.0), log: false, snap: Snap::Whole, auto: Some(auto) })
}

fn video_rows(i: &Inputs, size: Option<(u32, u32, f64)>) -> Vec<Row> {
    let (o, missing) = (&i.it.output, i.nvenc);
    let mut v = Vec::new();
    if o.format.is_audio_only() {
        return v;
    }
    if VideoEncoder::applies_to(o.format) {
        // A GPU without the format's encoder (Turing has no AV1): NVENC stays
        // selectable (the project keeps its setting, D55) and says why it falls back.
        let list = [(VideoEncoder::Auto, "auto"), (VideoEncoder::Software, "software"), (VideoEncoder::Nvenc, "nvenc")] // Auto first
            .into_iter()
            .map(|(e, k)| {
                let label = match (missing, e) {
                    (Some(why), VideoEncoder::Nvenc) => format!("{} (unavailable: {why}; software is used)", e.label()),
                    (Some(why), VideoEncoder::Auto) => format!("{} (software here: {why})", e.label()),
                    _ => e.label().to_string(),
                };
                (e, label, json!({"encoder": k}))
            })
            .collect();
        v.push(choice("encoder", tr("Encoder"), OUT, &o.encoder, list));
    }
    match o.format {
        OutputFormat::ProRes => {
            let list = ProResProfile::ALL.into_iter().map(|p| (p, p.label().to_string(), json!({"proresProfile": format!("{p:?}")}))).collect();
            v.push(choice("proresProfile", tr("Profile"), OUT, &o.prores_profile, list));
        }
        OutputFormat::H264 => v.push(bitrate_row(o, size)),
        // upstream's OpenEXR compression and bit depth, as its Output menu has them.
        OutputFormat::ExrSequence => {
            use effectcraft_engine::project::render_queue::{ExrBitDepth, ExrCompression};
            let list = ExrCompression::ALL.into_iter().map(|c| (c, c.label().to_string(), json!({"exrCompression": c.name()}))).collect();
            v.push(choice("exrCompression", tr("Compression"), OUT, &o.exr_compression, list));
            let list = ExrBitDepth::ALL.into_iter().map(|d| (d, d.label().to_string(), json!({"exrBitDepth": d.name()}))).collect();
            v.push(choice("exrBitDepth", tr("Bit Depth"), OUT, &o.exr_bit_depth, list));
        }
        OutputFormat::Hevc | OutputFormat::Av1 => codec_rows(o, size, &mut v),
        OutputFormat::WebM => {
            let list = [WebmVideoCodec::Vp9, WebmVideoCodec::Av1]
                .into_iter()
                .map(|c| (c, c.label().to_string(), json!({"webmCodec": c.label().to_ascii_lowercase()})))
                .collect();
            v.push(choice("webmCodec", tr("Codec"), OUT, &o.webm_codec, list));
            if o.webm_codec == WebmVideoCodec::Av1 {
                codec_rows(o, size, &mut v);
            } else {
                let list = vec![
                    (false, RateControlMode::Quality.label().to_string(), json!({"webmBitrate": false})),
                    (true, RateControlMode::Bitrate.label().to_string(), json!({"webmBitrate": true})),
                ];
                v.push(choice("rateControl", tr("Rate Control"), OUT, &o.webm_bitrate, list));
                v.push(if o.webm_bitrate { bitrate_row(o, size) } else { quality_row(o.quality) });
                v.push(keyframes_row(o, size));
            }
        }
        OutputFormat::JpegSequence => v.push(quality_row(o.quality)),
        OutputFormat::Gif => v.push(check("loop", tr("Loop Forever"), OUT, o.gif_loop, json!({"loop": !o.gif_loop}))),
        _ => {}
    }
    if o.format.is_sequence() {
        v.push(start_number_row(i));
    }
    let mut channels = vec![(Channels::Rgb, tr("RGB").to_string(), json!({"channels": "rgb"}))];
    if o.supports_alpha() {
        channels.push((Channels::Rgba, tr("RGB + Alpha").to_string(), json!({"channels": "rgba"})));
    }
    channels.push((Channels::Alpha, tr("Alpha").to_string(), json!({"channels": "alpha"})));
    v.push(choice("channels", tr("Channels"), OUT, &o.channels, channels));
    if o.format.supports_alpha() {
        let list = vec![
            (AlphaMode::Straight, tr("Straight (Unmatted)").to_string(), json!({"color": "straight"})),
            (AlphaMode::Premultiplied, tr("Premultiplied (Matted)").to_string(), json!({"color": "premultiplied"})),
        ];
        let why = if o.supports_alpha() { tr("Set Channels to RGB + Alpha") } else { tr("AV1 WebM has no alpha channel") };
        v.push(choice("color", tr("Color"), OUT, &o.alpha_mode, list).off_when(o.channels != Channels::Rgba, why));
    }
    v
}

fn size_time_rows(i: &Inputs, size: Option<(u32, u32, f64)>) -> Vec<Row> {
    let (s, o) = (&i.it.settings, &i.it.output);
    let audio_only = o.format.is_audio_only();
    let mut v = Vec::new();
    if !audio_only {
        let label = s.resolution_label();
        let current = if label == "Custom" { format!("{label} ({:.3})", s.resolution) } else { label.to_string() };
        let list = [("Full", "full"), ("Half", "half"), ("Third", "third"), ("Quarter", "quarter")];
        let selected = list.iter().position(|(l, _)| *l == label);
        v.push(drop_row("resolution", tr("Resolution"), SET, current, list.iter().map(|(l, k)| opt(*l, json!({"resolution": k}))).collect(), selected));
        v.push(frame_rate_row(i));
    }
    let rate = i.comp.map(|c| s.rate(c)).unwrap_or(FrameRate::FPS_25); // timecode counts at the output rate
    let (a, b) = i.comp.map(|c| s.span(c)).map_or((0.0, 1.0), |(a, b)| (a.seconds(), b.seconds()));
    let custom = matches!(s.time_span, TimeSpan::Custom { .. });
    // Choosing Custom stores the span on frame boundaries.
    let (sa, sb) = (snap_seconds_to_frame(a, rate), snap_seconds_to_frame(b, rate));
    let spans = vec![
        (0, tr("Range Only").to_string(), json!({"timeSpan": "workArea"})),
        (1, tr("Length of Comp").to_string(), json!({"timeSpan": "comp"})),
        (2, tr("Custom").to_string(), json!({"timeSpan": "custom", "start": sa, "end": sb})),
    ];
    let which = match s.time_span {
        TimeSpan::WorkArea => 0,
        TimeSpan::LengthOfComp => 1,
        TimeSpan::Custom { .. } => 2,
    };
    v.push(choice("timeSpan", tr("Time Span"), SET, &which, spans));
    let step = 1.0 / rate.as_f64().max(1.0);
    // Same timecode field as Composition Settings, not a seconds box.
    let start = Num {
        speed: 0.01,
        caption: "In",
        timecode: Some(rate),
        base: json!({"timeSpan": "custom", "end": b}),
        ..num("start", a, (0.0, (b - step).max(0.0)), 3, "")
    };
    let end = Num {
        speed: 0.01,
        caption: "Out",
        timecode: Some(rate),
        base: json!({"timeSpan": "custom", "start": a}),
        ..num("end", b, (a + step, 1_000_000.0), 3, "")
    };
    v.push(row("customSpan", tr("Start / End"), SET, Ctl::Numbers(vec![start, end])).off_when(!custom, tr("Set Time Span to Custom")));
    if audio_only {
        return v;
    }
    let list = FieldRender::ALL.iter().zip(["off", "upper", "lower"]).map(|(f, k)| (*f, f.label().to_string(), json!({"fieldRender": k}))).collect();
    v.push(choice("fieldRender", tr("Field Render"), SET, &s.field_render, list));
    let list = Pulldown::ALL.into_iter().map(|p| (p, p.label().to_string(), json!({"pulldown": p.label()}))).collect();
    v.push(choice("pulldown", tr("3:2 Pulldown"), SET, &s.pulldown, list).off_when(s.field_render == FieldRender::Off, tr("Needs Field Render")));
    v.extend(resize_rows(o, size));
    v.extend(crop_rows(o));
    v.push(ai_upscale_row(s));
    v
}

fn frame_rate_row(i: &Inputs) -> Row {
    let s = &i.it.settings;
    let rate = i.comp.map_or(30.0, |c| s.rate(c).as_f64());
    let presets = [12.0, 15.0, 23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 60.0];
    let mut options = vec![opt(tr("Comp's Frame Rate"), json!({"frameRate": null}))];
    options.extend(presets.iter().map(|f| opt(f.to_string(), json!({"frameRate": f}))));
    let at = presets.iter().position(|f| s.frame_rate.is_some_and(|r| (r.as_f64() - f).abs() < 0.01));
    let (selected, current) = match (s.frame_rate, at) {
        (None, _) => (Some(0), tr("Comp's Frame Rate").to_string()),
        (Some(_), Some(k)) => (Some(k + 1), presets.get(k).map_or_else(String::new, f64::to_string)),
        (Some(_), None) => (None, tr("Custom").to_string()),
    };
    let extra = Num { speed: 0.1, dim: s.frame_rate.is_none(), ..num("frameRate", rate, (0.001, 1000.0), 3, " fps") };
    row("frameRate", tr("Frame Rate"), SET, Ctl::Drop { current, options, selected, extra: Some(extra) })
}

fn resize_rows(o: &OutputModule, size: Option<(u32, u32, f64)>) -> Vec<Row> {
    let r = &o.resize;
    let preset = RESIZE_PRESETS.iter().position(|(_, w, h)| r.enabled && r.width == *w && r.height == *h && !r.lock_aspect);
    let mut options = vec![opt(tr("Off"), json!({"resize": false}))];
    options.extend(RESIZE_PRESETS.iter().map(|(n, w, h)| opt(format!("{n} ({w}×{h})"), json!({"resize": {"preset": n}}))));
    // (While a preset is on the numbers below are live: picking Custom would change nothing.)
    if preset.is_none() {
        options.push(opt(tr("Custom"), json!({"resizeWidth": r.width, "resizeHeight": r.height})));
    }
    let (selected, current) = match (r.enabled, preset) {
        (false, _) => (Some(0), tr("Off").to_string()),
        (true, Some(k)) => (Some(k + 1), RESIZE_PRESETS.get(k).map_or_else(String::new, |(n, ..)| (*n).to_string())),
        (true, None) => (Some(RESIZE_PRESETS.len() + 1), tr("Custom").to_string()),
    };
    let height = if r.enabled && r.lock_aspect { size.map_or(r.height, |(_, h, _)| h) } else { r.height };
    let cell = |param, caption, value: u32| Num { caption, ..num(param, f64::from(value), (1.0, 30_000.0), 0, "") };
    // (With the aspect locked the width rules, `frame_size`: a typed height would do nothing.)
    let numbers = vec![cell("resizeWidth", "W", r.width), Num { locked: r.lock_aspect, ..cell("resizeHeight", "H", height) }];
    let off = !r.enabled;
    let why = tr("Resize is Off");
    let list = [(ResizeQuality::Low, "low"), (ResizeQuality::High, "high")]
        .into_iter()
        .map(|(q, k)| (q, format!("{q:?}"), json!({"resize": {"enabled": r.enabled, "quality": k}})))
        .collect();
    vec![
        drop_row("resize", tr("Resize"), OUT, current, options, selected),
        row("resizeSize", tr("Resize To"), OUT, Ctl::Numbers(numbers)).off_when(off, why),
        check("resizeLock", tr("Lock Aspect Ratio"), OUT, r.lock_aspect, json!({"resize": {"enabled": r.enabled, "lockAspect": !r.lock_aspect}}))
            .off_when(off, why),
        choice("resizeQuality", tr("Resize Quality"), OUT, &r.quality, list).off_when(off, why),
    ]
}

fn crop_rows(o: &OutputModule) -> Vec<Row> {
    let c = &o.crop;
    let list = vec![
        (0, tr("Off").to_string(), json!({"crop": false})),
        (1, tr("Use Region of Interest").to_string(), json!({"crop": {"useRoi": true}})),
        (2, tr("Edges").to_string(), json!({"crop": {"useRoi": false}})),
    ];
    let which = match (c.enabled, c.use_roi) {
        (false, _) => 0,
        (true, true) => 1,
        (true, false) => 2,
    };
    let cell = |param, caption, value: i32| Num { caption, ..num(param, f64::from(value), (-20_000.0, 20_000.0), 0, "") };
    let cells = vec![cell("cropTop", "T", c.top), cell("cropLeft", "L", c.left), cell("cropBottom", "B", c.bottom), cell("cropRight", "R", c.right)];
    vec![
        choice("crop", tr("Crop"), OUT, &which, list),
        row("cropEdges", tr("Crop Edges"), OUT, Ctl::Numbers(cells)).off_when(which != 2, tr("Set Crop to Edges")),
    ]
}

fn ai_upscale_row(s: &effectcraft_engine::project::render_queue::RenderSettings) -> Row {
    use effectcraft_engine::effects::ai_auto::AutoKind;
    use effectcraft_engine::effects::{ai_upscale, ai_upscale_seq};
    let ids: Vec<&str> = ai_upscale::POPUP_IDS.iter().copied().filter(|m| !ai_upscale_seq::is_temporal(m)).collect();
    let opts = crate::panels::auto_choice::options(AutoKind::Upscale, &ids);
    let (resolved, _, _) = crate::panels::auto_choice::resolved_among(AutoKind::Upscale, &ids);
    let auto_base = crate::panels::auto_choice::closed_text(&resolved);
    let mut list = vec![
        (None, tr("Off").to_string(), json!({"aiUpscale": "off"})),
        (Some(("auto".to_string(), 2)), format!("{auto_base} 2×"), json!({"aiUpscale": "auto", "aiUpscaleFactor": 2})),
        (Some(("auto".to_string(), 4)), format!("{auto_base} 4×"), json!({"aiUpscale": "auto", "aiUpscaleFactor": 4})),
    ];
    for (m, opt) in ids.iter().zip(&opts) {
        let label = crate::panels::auto_choice::chosen_text(opt);
        for f in [2u8, 4] {
            list.push((Some(((*m).to_string(), f)), format!("{label} {f}×"), json!({"aiUpscale": m, "aiUpscaleFactor": f})));
        }
    }
    if let Some(u) = &s.ai_upscale {
        let key = (u.model.clone(), u.factor);
        if !list.iter().any(|(k, _, _)| k.as_ref() == Some(&key)) {
            let label = crate::panels::auto_choice::label_of(AutoKind::Upscale, &u.model);
            list.push((Some(key.clone()), format!("{label} {}×", u.factor), json!({"aiUpscale": u.model, "aiUpscaleFactor": u.factor})));
        }
    }
    choice("aiUpscale", tr("AI Upscale"), SET, &s.ai_upscale.as_ref().map(|u| (u.model.clone(), u.factor)), list)
}

fn render_rows(it: &RenderQueueItem, audio_only: bool) -> Vec<Row> {
    let s = &it.settings;
    let switch = |key: &'static str| -> Vec<(SwitchOverride, String, Value)> {
        SwitchOverride::ALL.iter().zip(["current", "onForChecked", "offForAll"]).map(|(m, k)| (*m, m.label().to_string(), json!({key: k}))).collect()
    };
    let current_off = |key: &'static str| {
        vec![
            (CurrentOrOff::Current, CurrentOrOff::Current.label().to_string(), json!({key: "current"})),
            (CurrentOrOff::AllOff, CurrentOrOff::AllOff.label().to_string(), json!({key: "allOff"})),
        ]
    };
    let effects = EffectsMode::ALL.iter().zip(["current", "allOn", "allOff"]).map(|(e, k)| (*e, e.label().to_string(), json!({"effects": k}))).collect();
    let effects = choice("effects", tr("Effects"), SET, &s.effects, effects);
    let solo = choice("solo", tr("Solo Switches"), SET, &s.solo, current_off("solo"));
    // (The audio mix follows the Effects and Solo overrides; the rest only changes pictures.)
    if audio_only {
        return vec![effects, solo];
    }
    let quality = vec![
        (RenderQuality::Best, tr("Best").to_string(), json!({"quality": "best"})),
        (RenderQuality::Draft, tr("Draft").to_string(), json!({"quality": "draft"})),
    ];
    let depth = ColorDepth::ALL.iter().zip(["current", "8", "16", "32"]).map(|(d, k)| (*d, d.label().to_string(), json!({"colorDepth": k}))).collect();
    let proxy = ProxyUse::ALL.iter().zip(["current", "all", "comp", "none"]).map(|(u, k)| (*u, u.label().to_string(), json!({"proxyUse": k}))).collect();
    vec![
        choice("renderQuality", tr("Quality"), SET, &s.quality, quality),
        choice("motionBlur", tr("Motion Blur"), SET, &s.motion_blur_override(), switch("motionBlur")),
        choice("frameBlending", tr("Frame Blending"), SET, &s.frame_blending, switch("frameBlending")),
        effects,
        solo,
        choice("guideLayers", tr("Guide Layers"), SET, &s.guide_layers, current_off("guideLayers")),
        choice("colorDepth", tr("Color Depth"), SET, &s.color_depth, depth),
        choice("proxyUse", tr("Proxy Use"), SET, &s.proxy_use, proxy),
    ]
}

fn audio_rows(o: &OutputModule) -> Vec<Row> {
    let mut v = Vec::new();
    // An audio-only format always writes its audio.
    let off = !o.format.is_audio_only() && o.audio == AudioOutput::Off;
    let why = tr("Audio Output is Off");
    if !o.format.is_audio_only() {
        let list = vec![
            (AudioOutput::Auto, tr("Auto").to_string(), json!({"audio": "auto"})),
            (AudioOutput::On, tr("On").to_string(), json!({"audio": "on"})),
            (AudioOutput::Off, tr("Off").to_string(), json!({"audio": "off"})),
        ];
        v.push(choice("audio", tr("Output"), OUT, &o.audio, list));
    }
    // (WebM's audio is Opus, always 48 kHz: `webm::OPUS_RATE`.)
    if o.format != OutputFormat::WebM {
        let rates = [44_100u32, 48_000, 96_000];
        let selected = rates.iter().position(|r| *r == o.audio_sample_rate);
        let options = rates.iter().map(|r| opt(format!("{:.1} kHz", f64::from(*r) / 1000.0), json!({"sampleRate": r}))).collect();
        v.push(
            drop_row("sampleRate", tr("Sample Rate"), OUT, format!("{:.1} kHz", f64::from(o.audio_sample_rate) / 1000.0), options, selected).off_when(off, why),
        );
    }
    let list = vec![(true, tr("Mono").to_string(), json!({"audioChannels": "mono"})), (false, tr("Stereo").to_string(), json!({"audioChannels": "stereo"}))];
    v.push(choice("audioChannels", tr("Channels"), OUT, &(o.audio_channels == 1), list).off_when(off, why));
    if matches!(o.format, OutputFormat::ProRes | OutputFormat::Uncompressed | OutputFormat::Wav | OutputFormat::Aiff) {
        let list =
            [AudioFormat::S16, AudioFormat::S24, AudioFormat::F32].into_iter().map(|f| (f, f.label().to_string(), json!({"audioFormat": f.label()}))).collect();
        v.push(choice("audioFormat", tr("Sample Format"), OUT, &o.audio_format, list).off_when(off, why));
    }
    if o.format == OutputFormat::WebM {
        let value = num("audioBitrate", f64::from(o.opus_bitrate_kbps), (6.0, 510.0), 0, " kbps");
        v.push(
            slider("opusBitrate", tr("Opus Bitrate"), OUT, Slider { num: value, track: (6.0, 510.0), log: true, snap: Snap::Whole, auto: None })
                .off_when(off, why),
        );
        let list = [(OpusApplication::Audio, "audio"), (OpusApplication::Voip, "voice")]
            .into_iter()
            .map(|(a, k)| (a, a.label().to_string(), json!({"opusApplication": k})))
            .collect();
        v.push(choice("opusTuning", tr("Opus Tuning"), OUT, &o.opus_application, list).off_when(off, why));
    }
    v
}

fn loudness_rows(o: &OutputModule) -> Vec<Row> {
    let l = &o.loudness;
    let target = l.target();
    let audio_off = !o.format.is_audio_only() && o.audio == AudioOutput::Off;
    let presets = [
        (STREAMING, tr("−14 LUFS (Streaming)"), "streaming"),
        (PODCAST, tr("−16 LUFS (Podcast)"), "podcast"),
        (BROADCAST, tr("−23 LUFS (Broadcast)"), "broadcast"),
    ];
    let mut options = vec![opt(tr("Off"), json!({"loudness": "off"}))];
    options.extend(presets.iter().map(|(_, n, k)| opt(*n, json!({"loudness": k}))));
    options.push(opt(tr("Custom"), json!({"loudness": -18.0})));
    let at = presets.iter().position(|(v, ..)| target == Some(*v));
    let (selected, current) = match (target, at) {
        (None, _) => (Some(0), tr("Off").to_string()),
        (Some(_), Some(k)) => (Some(k + 1), presets.get(k).map_or_else(String::new, |(_, n, _)| (*n).to_string())),
        (Some(_), None) => (Some(presets.len() + 1), tr("Custom").to_string()),
    };
    let extra = Num { speed: 0.1, locked: target.is_none(), ..num("loudness", target.unwrap_or(-14.0), TARGET_RANGE, 1, " LUFS") };
    let why = if audio_off { tr("Audio Output is Off") } else { tr("Loudness is Off") };
    let peak = Num { speed: 0.05, ..num("truePeak", l.true_peak, CEILING_RANGE, 1, " dBTP") };
    let gain = Num { speed: 0.1, ..num("loudnessMaxGain", l.max_gain_db, MAX_GAIN_RANGE, 1, " dB") };
    vec![
        row("loudness", tr("Normalize To"), OUT, Ctl::Drop { current, options, selected, extra: Some(extra) }).off_when(audio_off, why),
        slider("truePeak", tr("True Peak Ceiling"), OUT, Slider { num: peak, track: CEILING_RANGE, log: false, snap: Snap::Tenth, auto: None })
            .off_when(audio_off || target.is_none(), why),
        slider("maxGain", tr("Maximum Gain"), OUT, Slider { num: gain, track: MAX_GAIN_RANGE, log: false, snap: Snap::Tenth, auto: None })
            .off_when(audio_off || target.is_none(), why),
    ]
}

fn extra_rows(it: &RenderQueueItem) -> Vec<Row> {
    let o = &it.output;
    let mut v = Vec::new();
    if o.writes_chapters() {
        let list = ChapterMode::ALL
            .into_iter()
            .map(|c| {
                let key = match c {
                    ChapterMode::Off => "off",
                    ChapterMode::ChapterMarkers => "chapterMarkers",
                    ChapterMode::AllMarkers => "allMarkers",
                };
                (c, c.label().to_string(), json!({"chapters": key}))
            })
            .collect();
        v.push(choice("chapters", tr("Chapters"), OUT, &o.chapters, list));
    }
    let list = [
        (PostRenderAction::None, "none"),
        (PostRenderAction::Import, "import"),
        (PostRenderAction::ImportAndReplace, "importAndReplace"),
        (PostRenderAction::SetProxy, "setProxy"),
    ]
    .into_iter()
    .map(|(a, k)| (a, a.label().to_string(), json!({"postRenderAction": k})))
    .collect();
    v.push(choice("postRender", tr("Post-Render Action"), OUT, &it.post_render, list));
    let list = RenderLog::ALL.into_iter().map(|l| (l, l.label().to_string(), json!({"log": l.label()}))).collect();
    v.push(choice("log", no_colon(tr("Log:")), LOG, &it.log, list));
    // No "Include Project Link" row until something reads the flag (the command key still stores it).
    v
}

/// The bytes the item writes, when its rate control makes that knowable: a target bitrate × the
/// duration, or a format whose size follows from its settings, plus the audio. `None` otherwise
/// (constant quality, ProRes, GIF, image sequences): never a guess.
pub(crate) fn estimated_bytes(o: &OutputModule, size: (u32, u32, f64), frames: u64, seconds: f64, audio: bool) -> Option<f64> {
    let (w, h, fps) = size;
    let bitrate = |kbps: u32| Some(f64::from(kbps) * 125.0 * seconds);
    let video = match o.format {
        OutputFormat::H264 => bitrate(o.effective_bitrate_kbps(w, h, fps)),
        OutputFormat::Hevc | OutputFormat::Av1 if o.codec.rate_control == RateControlMode::Bitrate => bitrate(o.effective_bitrate_kbps(w, h, fps)),
        OutputFormat::WebM if o.webm_codec == WebmVideoCodec::Av1 && o.codec.rate_control == RateControlMode::Bitrate => bitrate(o.bitrate_kbps),
        OutputFormat::WebM if o.webm_codec == WebmVideoCodec::Vp9 && o.webm_bitrate => bitrate(o.bitrate_kbps),
        OutputFormat::Uncompressed => Some(effectcraft_engine::render_queue::bytes_per_frame(o, w, h, fps) * frames as f64),
        OutputFormat::Wav | OutputFormat::Aiff => Some(0.0),
        _ => None,
    }?;
    let channels = f64::from(o.audio_channels.max(1));
    let sound = match o.format {
        _ if !audio => 0.0,
        // `export::encode`'s AAC: 160 kbit/s per channel.
        OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 => 160_000.0 / 8.0 * channels * seconds,
        OutputFormat::WebM => f64::from(o.opus_bitrate_kbps.clamp(6, 510)) * 125.0 * seconds,
        _ => {
            let bytes = match o.audio_format {
                AudioFormat::S16 => 2.0,
                AudioFormat::S24 => 3.0,
                AudioFormat::F32 => 4.0,
            };
            // (WAV / AIFF write their sample format, as the module's.)
            f64::from(o.audio_sample_rate) * channels * bytes * seconds
        }
    };
    Some(video + sound)
}

pub(crate) fn size_text(bytes: f64) -> String {
    match bytes {
        b if b >= 1e9 => format!("{:.2} GB", b / 1e9),
        b if b >= 1e6 => format!("{:.1} MB", b / 1e6),
        b => format!("{:.0} KB", (b / 1e3).max(1.0)),
    }
}

fn summary_lines(i: &Inputs, size: Option<(u32, u32, f64)>) -> (String, Option<String>) {
    let (Some(comp), Some((w, h, fps))) = (i.comp, size) else { return (String::new(), None) };
    let (s, o) = (&i.it.settings, &i.it.output);
    let (a, b) = s.span(comp);
    let seconds = (b.seconds() - a.seconds()).max(0.0);
    let frames = s.frame_count(comp);
    let summary = if o.format.is_audio_only() {
        format!("{:.1} kHz · {seconds:.2} s", f64::from(o.audio_sample_rate) / 1000.0)
    } else {
        let rate = format!("{fps:.3}");
        let rate = rate.trim_end_matches('0').trim_end_matches('.');
        format!("{w}×{h} · {rate} fps · {} · {seconds:.2} s", tr_args("{} frames", &[&frames]))
    };
    let audio = o.format.is_audio_only()
        || (o.format.supports_audio()
            && match o.audio {
                AudioOutput::On => true,
                AudioOutput::Off => false,
                AudioOutput::Auto => i.comp_audio,
            });
    let estimate = estimated_bytes(o, (w, h, fps), frames, seconds, audio).map(|b| tr_args("Estimated file size: {}", &[&format!("≈ {}", size_text(b))]));
    (summary, estimate)
}

// ---------------------------------------------------------------- the cache

/// What the model was built from. The project is replaced on every edit (`Session::edit`) and the
/// undo history keeps old ones, so the pointer (kept valid by the `Weak`) names one revision.
struct Cached {
    project: Weak<effectcraft_engine::project::Project>,
    item: RenderQueueItem,
    language: &'static str,
    path: Option<String>,
    folder: String,
    available: usize,
    model: Arc<Model>,
    nvenc: Option<String>,
}

/// How many models were built, for the "not per frame" test.
const BUILDS: &str = "rq-settings-builds";

fn model_for(app: &EffectcraftApp, ui: &Ui, it: &RenderQueueItem, available: &[OutputFormat]) -> Arc<Model> {
    let id = Id::unique(("rq-settings-model", it.id));
    let s = &app.session;
    let language = crate::i18n::language(app);
    let folder = &s.prefs.export.default_output_folder;
    let nvenc = nvenc_missing(app, it);
    let cached: Option<Arc<Cached>> = ui.data(|d| d.get_temp(id));
    if let Some(c) = cached.filter(|c| {
        std::ptr::eq(c.project.as_ptr(), Arc::as_ptr(&s.project))
            && c.item == *it
            && c.language == language
            && c.path == s.path
            && c.folder == *folder
            && c.available == available.len()
            && c.nvenc == nvenc
    }) {
        return c.model.clone();
    }
    let project = &s.project;
    let comp_audio =
        it.output.format.supports_audio() && it.output.audio == AudioOutput::Auto && effectcraft_engine::render::audio::comp_has_audio(project, it.comp);
    let model = Arc::new(build(&Inputs {
        it,
        comp: project.comp(it.comp),
        available,
        templates: &project.render_templates,
        comp_audio,
        resolved: s.resolve_output(it),
        nvenc: nvenc.as_deref(),
    }));
    let entry = Cached {
        project: Arc::downgrade(project),
        item: it.clone(),
        language,
        path: s.path.clone(),
        folder: folder.clone(),
        available: available.len(),
        model: model.clone(),
        nvenc,
    };
    ui.data_mut(|d| {
        d.insert_temp(id, Arc::new(entry));
        *d.get_temp_mut_or_default::<u64>(Id::unique(BUILDS)) += 1;
    });
    model
}

// ---------------------------------------------------------------- layout

/// Columns for a panel `width` wide: the sections stack when it is narrow.
fn columns(width: f32) -> usize {
    if width >= 1160.0 {
        3
    } else if width >= 740.0 {
        2
    } else {
        1
    }
}

/// The sections of each column, in the panel's order: every section stays in its column whatever the
/// format or which ones are collapsed, so several open items line up.
fn flow(sections: &[Section], cols: usize) -> Vec<std::ops::Range<usize>> {
    let n = sections.len();
    let at = |key: &str| sections.iter().position(|s| s.key == key).unwrap_or(n);
    match cols {
        0 | 1 => std::iter::once(0..n).collect(),
        2 => vec![0..at("render"), at("render")..n],
        _ => vec![0..at("sizeTime"), at("sizeTime")..at("render"), at("render")..n],
    }
}

fn expanded_h(s: &Section) -> f32 {
    HEAD_H + ROW_H * s.rows.len() as f32 + SECTION_GAP
}

// ---------------------------------------------------------------- drawing

/// What the panel hands the settings area.
pub(super) struct Host<'a> {
    pub list: Rect,
    pub rendering: bool,
    pub available: &'a [OutputFormat],
    pub actions: &'a mut Vec<(&'static str, Value)>,
    pub forms: &'a mut Vec<(RenderQueueItem, String)>,
    pub editing: &'a mut Option<(u64, String)>,
}

/// One row being drawn.
struct Cell<'a> {
    it: &'a RenderQueueItem,
    n: usize,
    model: &'a Model,
    row: &'a Row,
    r: Rect,
    label_w: f32,
}

impl Cell<'_> {
    fn aid(&self) -> String {
        format!("renderQueue.item.{}.{}", self.n, self.row.key)
    }
    fn id(&self) -> Id {
        Id::unique(("rq-settings", self.it.id, self.row.key))
    }
}

fn dispatch(host: &mut Host, cmd: &'static str, it: &RenderQueueItem, mut params: Value) {
    if let Some(m) = params.as_object_mut() {
        m.insert("item".into(), json!(it.id));
    }
    host.actions.push((cmd, params));
}

/// A section's header: its twirl and title. True when it was clicked.
fn draw_head(app: &mut EffectcraftApp, ui: &mut Ui, lp: &egui::Painter, cell: (&RenderQueueItem, usize), s: &Section, head: Rect, shut: bool) -> bool {
    let t = app.tokens;
    let (it, n) = cell;
    lp.rect_filled(head, 3.0, t.fx_header);
    let tw = Rect::from_center_size(pos2(head.min.x + 11.0, head.center().y), vec2(14.0, 14.0));
    // The twirl and the title are named for assistive technology (upstream's
    // accessibility audit covers the Render Queue).
    let tw_r = widgets::twirl(ui, tw, !shut, Id::unique(("rq-settings-twirl", it.id, s.key)), &t);
    crate::a11y::disclosure(&tw_r, &s.title, !shut);
    let toggled = tw_r.clicked();
    app.auto.add(&format!("renderQueue.item.{n}.section.{}.twirl", s.key), tw, "Twirl");
    let title = Rect::from_min_max(pos2(tw.max.x, head.min.y), head.max);
    let head_r = ui.interact(title, Id::unique(("rq-settings-head", it.id, s.key)), Sense::click());
    crate::a11y::disclosure(&head_r, &s.title, !shut);
    let toggled = head_r.clicked() || toggled;
    lp.text(pos2(tw.max.x + 4.0, head.center().y), Align2::LEFT_CENTER, &s.title, Tokens::semibold(11.5), t.text);
    app.auto.add(&format!("renderQueue.item.{n}.section.{}", s.key), title, if shut { "closed" } else { "open" });
    toggled
}

/// Draw item `n`'s settings from `y`; returns the `y` below them.
pub(super) fn draw(app: &mut EffectcraftApp, ui: &mut Ui, lp: &egui::Painter, it: &RenderQueueItem, n: usize, y: f32, host: &mut Host) -> f32 {
    let t = app.tokens;
    let model = model_for(app, ui, it, host.available);
    let list = host.list;
    let (x0, x1) = (list.min.x + 26.0, list.max.x - 14.0);
    let cols = columns(x1 - x0);
    let col_w = ((x1 - x0 - COL_GAP * (cols as f32 - 1.0)) / cols as f32).min(COL_MAX_W);
    let full_w = col_w * cols as f32 + COL_GAP * (cols as f32 - 1.0);
    let label_w = |w: f32| (w * 0.38).clamp(92.0, 150.0);
    let closed_key = Id::unique("rq-settings-closed");
    let mut closed: Vec<(u64, &'static str)> = ui.data(|d| d.get_temp(closed_key).unwrap_or_default());
    let is_closed = |closed: &[(u64, &'static str)], key: &'static str| closed.contains(&(it.id, key));
    // The Preset section runs across the columns, its rows side by side when there is room.
    let (wide, rest) = model.sections.split_at(model.sections.iter().take_while(|s| s.wide).count());
    let per_line = cols.min(2);
    let wide_h = |closed: &[(u64, &'static str)]| -> f32 {
        wide.iter().map(|s| HEAD_H + SECTION_GAP + if is_closed(closed, s.key) { 0.0 } else { ROW_H * s.rows.len().div_ceil(per_line) as f32 }).sum()
    };
    let runs = flow(rest, cols);
    // The height first: the background goes under everything.
    let tallest = runs
        .iter()
        .map(|run| {
            rest.get(run.clone()).map_or(0.0, |ss| ss.iter().map(|s| if is_closed(&closed, s.key) { HEAD_H + SECTION_GAP } else { expanded_h(s) }).sum::<f32>())
        })
        .fold(0.0, f32::max);
    let lines = if model.summary.is_empty() {
        0.0
    } else if model.estimate.is_some() && cols == 1 {
        2.0
    } else {
        1.0
    };
    let foot = if lines > 0.0 { lines * SUMMARY_H + 6.0 } else { 0.0 };
    let top_h = wide_h(&closed);
    let total = PAD + top_h + tallest + foot + PAD;
    let area = Rect::from_min_size(pos2(list.min.x, y), vec2(list.width(), total));
    lp.rect_filled(area, 0.0, t.panel_bg);
    lp.line_segment([pos2(list.min.x + 12.0, y), pos2(list.min.x + 12.0, y + total)], Stroke::new(1.0, t.separator));
    lp.line_segment([area.left_bottom(), area.right_bottom()], Stroke::new(1.0, t.separator));
    app.auto.add(&format!("renderQueue.item.{n}.settings"), area, "");
    let mut toggles: Vec<&'static str> = Vec::new();
    let mut cy = y + PAD;
    for s in wide {
        let shut = is_closed(&closed, s.key);
        if draw_head(app, ui, lp, (it, n), s, Rect::from_min_size(pos2(x0, cy), vec2(full_w, HEAD_H - 2.0)), shut) {
            toggles.push(s.key);
        }
        cy += HEAD_H;
        if !shut {
            let w = (full_w - COL_GAP * (per_line as f32 - 1.0)) / per_line as f32;
            for (k, row) in s.rows.iter().enumerate() {
                let r = Rect::from_min_size(pos2(x0 + (w + COL_GAP) * (k % per_line) as f32, cy + ROW_H * (k / per_line) as f32), vec2(w, ROW_H));
                draw_row(app, ui, lp, &Cell { it, n, model: &model, row, r, label_w: label_w(w) }, host);
            }
            cy += ROW_H * s.rows.len().div_ceil(per_line) as f32;
        }
        cy += SECTION_GAP;
    }
    let columns_y = cy;
    for (c, run) in runs.iter().enumerate() {
        let x = x0 + (col_w + COL_GAP) * c as f32;
        let mut cy = columns_y;
        for s in rest.get(run.clone()).unwrap_or_default() {
            let shut = is_closed(&closed, s.key);
            if draw_head(app, ui, lp, (it, n), s, Rect::from_min_size(pos2(x, cy), vec2(col_w, HEAD_H - 2.0)), shut) {
                toggles.push(s.key);
            }
            cy += HEAD_H;
            if !shut {
                for row in &s.rows {
                    let r = Rect::from_min_size(pos2(x, cy), vec2(col_w, ROW_H));
                    draw_row(app, ui, lp, &Cell { it, n, model: &model, row, r, label_w: label_w(col_w) }, host);
                    cy += ROW_H;
                }
            }
            cy += SECTION_GAP;
        }
    }
    for key in toggles {
        if is_closed(&closed, key) {
            closed.retain(|k| *k != (it.id, key));
        } else {
            closed.push((it.id, key));
        }
    }
    ui.data_mut(|d| d.insert_temp(closed_key, closed));
    if lines > 0.0 {
        let top = columns_y + tallest + 2.0;
        let (lx, rx) = (x0, x0 + full_w);
        lp.line_segment([pos2(lx, top), pos2(rx, top)], Stroke::new(1.0, t.separator));
        let mid = top + 4.0 + SUMMARY_H / 2.0;
        widgets::text_fit(lp, pos2(lx + 4.0, mid), Align2::LEFT_CENTER, &model.summary, Tokens::ui(11.5), rx - lx - 8.0, t.text_dim);
        if let Some(e) = &model.estimate {
            if cols == 1 {
                widgets::text_fit(lp, pos2(lx + 4.0, mid + SUMMARY_H), Align2::LEFT_CENTER, e, Tokens::medium(11.5), rx - lx - 8.0, t.text);
            } else {
                widgets::text_fit(lp, pos2(rx - 4.0, mid), Align2::RIGHT_CENTER, e, Tokens::medium(11.5), (rx - lx) / 2.0, t.text);
            }
        }
        let label = match &model.estimate {
            Some(e) => format!("{} · {e}", model.summary),
            None => model.summary.clone(),
        };
        app.auto.add(&format!("renderQueue.item.{n}.summary"), Rect::from_min_max(pos2(lx, top), pos2(rx, top + foot)), &label);
    }
    y + total
}

fn draw_row(app: &mut EffectcraftApp, ui: &mut Ui, lp: &egui::Painter, cell: &Cell, host: &mut Host) {
    let t = app.tokens;
    let (row, r) = (cell.row, cell.r);
    let off = row.off.is_some() || host.rendering;
    let color = if off { t.text_faint } else { t.text_dim };
    widgets::text_fit(lp, pos2(r.min.x + 8.0, r.center().y), Align2::LEFT_CENTER, &row.label, Tokens::ui(11.5), cell.label_w - 14.0, color);
    if let Some(why) = &row.off {
        ui.interact(r, cell.id().with("why"), Sense::hover()).on_hover_text(why.as_str());
    }
    let ctl = Rect::from_min_max(pos2(r.min.x + cell.label_w, r.min.y + 2.0), pos2(r.max.x - 2.0, r.max.y - 2.0));
    // Greyed, or read-only while the queue renders: the same controls in a disabled `Ui`.
    let mut grey = off.then(|| {
        let mut c = ui.new_child(egui::UiBuilder::new().max_rect(r));
        c.disable();
        c
    });
    let ui: &mut Ui = grey.as_mut().unwrap_or(ui);
    match &row.ctl {
        Ctl::Drop { current, options, selected, extra } => draw_drop(app, ui, cell, ctl, (current, options, *selected, extra.as_ref()), host),
        Ctl::Check { on, params } => {
            let b = Rect::from_center_size(pos2(ctl.min.x + 9.0, ctl.center().y), vec2(18.0, 18.0));
            let r = widgets::checkbox(ui, b, *on, &t, cell.id());
            crate::a11y::check_box(&r, &row.label, *on, ui.is_enabled());
            if r.clicked() {
                dispatch(host, row.cmd, cell.it, params.clone());
            }
            app.auto.add(&cell.aid(), b, if *on { "on" } else { "off" });
        }
        Ctl::Slider(s) => draw_slider(app, ui, lp, cell, ctl, s, host),
        Ctl::Numbers(nums) => {
            // A timecode (`0:00:00:00`) needs a wider cell than `0.000 s`.
            let cell_max = if nums.iter().any(|n| n.timecode.is_some()) { 128.0 } else { NUM_CELL_W };
            let w = (ctl.width() / nums.len().max(1) as f32).min(cell_max);
            for (k, num) in nums.iter().enumerate() {
                let x = ctl.min.x + w * k as f32;
                let cap = if num.caption.is_empty() { 0.0 } else { lp.layout_no_wrap(num.caption.to_string(), Tokens::ui(10.5), t.text_faint).size().x + 5.0 };
                if cap > 0.0 {
                    lp.text(pos2(x, ctl.center().y), Align2::LEFT_CENTER, num.caption, Tokens::ui(10.5), t.text_faint);
                }
                let id = cell.id().with(num.param);
                let at = pos2(x + cap, ctl.center().y - 9.0);
                let (rect, done) = if let Some(rate) = num.timecode {
                    let field_w = (w - cap - 2.0).clamp(48.0, 96.0); // comp settings' timecode field is 96 px
                    timecode_num_field(ui, at, id, num, rate, field_w, format!("{} {}", row.label, num.caption).trim_end())
                } else {
                    let pair = num_field(ui, at, id, num, &t);
                    crate::a11y::spin_button_at(ui.ctx(), id, pair.0, format!("{} {}", row.label, num.caption).trim_end(), num.value);
                    pair
                };
                if let Some(v) = done.filter(|v| !num.unchanged(*v)) {
                    dispatch(host, row.cmd, cell.it, num.params(v));
                }
                let shown = num.timecode.map_or_else(|| num.value.to_string(), |rate| timecode_text(num.value, rate));
                app.auto.add(&format!("{}.{}", cell.aid(), num.param), rect, &shown);
            }
        }
        Ctl::OutputPath => draw_output_path(app, ui, lp, cell, ctl, host),
    }
}

/// A number you scrub or type, showing its local value while it is scrubbed: (its rect, the value
/// to dispatch once the scrub or the typing ended).
fn num_field(ui: &mut Ui, at: egui::Pos2, id: Id, num: &Num, t: &Tokens) -> (Rect, Option<f64>) {
    let live_id = id.with("live");
    if !ui.is_enabled() {
        ui.data_mut(|d| d.remove::<f64>(live_id));
    }
    let live: Option<f64> = ui.data(|d| d.get_temp(live_id));
    let shown = live.unwrap_or(num.value);
    let mut tokens = *t;
    if num.dim && live.is_none() {
        tokens.hot_text = t.text_dim;
    }
    if num.locked {
        tokens.hot_text = t.text_faint;
    }
    let decimals = number_decimals(num, shown);
    let mut locked = num.locked.then(|| {
        let mut c = ui.new_child(egui::UiBuilder::new());
        c.disable();
        c
    });
    let ui: &mut Ui = locked.as_mut().unwrap_or(ui);
    let (rect, out, done) =
        widgets::hot_number_at(ui, at, id, shown, &widgets::HotSpec { speed: num.speed, range: num.range, decimals, suffix: num.suffix }, &tokens);
    if let Some(v) = out {
        ui.data_mut(|d| d.insert_temp(live_id, v));
    }
    // A field left as it was isn't an edit: its text is the value rounded to `decimals`, and sending
    // that back would change the value (or turn Auto off, or pin the comp's rate).
    let d = number_decimals(num, num.value);
    let commit = done.then(|| out.or(live)).flatten().filter(|v| format!("{v:.d$}") != format!("{:.d$}", num.value));
    if done {
        ui.data_mut(|d| d.remove::<f64>(live_id));
    }
    (rect, commit)
}

/// Prints the hour without a leading zero: `0;00;10;00`. Copied from `comp_settings::ae_timecode`.
fn ae_timecode(smpte: &str) -> String {
    let (neg, rest) = smpte.strip_prefix('-').map_or((false, smpte), |r| (true, r));
    let rest = rest.strip_prefix('0').filter(|r| r.as_bytes().first().is_some_and(u8::is_ascii_digit)).unwrap_or(rest);
    format!("{}{rest}", if neg { "-" } else { "" })
}

/// The timecode Composition Settings shows for the same seconds.
fn timecode_text(seconds: f64, rate: FrameRate) -> String {
    let df = rate.supports_drop_frame();
    // Same rounding as `comp_settings::timecode_field` (whole frames).
    let frames = if seconds.is_finite() { (seconds * rate.as_f64()).round() } else { 0.0 };
    let frame = if frames.is_finite() { frames as i64 } else { 0 };
    ae_timecode(&format_timecode_frames(frame, rate, df))
}

/// Composition Settings' timecode field: a mono text edit that
/// parses with `parse_timecode` when focus leaves, then stores seconds snapped to a frame.
fn timecode_num_field(ui: &mut Ui, at: egui::Pos2, id: Id, num: &Num, rate: FrameRate, width: f32, label: &str) -> (Rect, Option<f64>) {
    let shown = timecode_text(num.value, rate);
    let buf_id = id.with("tc");
    // A greyed field drops a half-typed timecode (it can never commit).
    if !ui.is_enabled() {
        ui.data_mut(|d| d.remove::<String>(buf_id));
    }
    let mut text = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| shown.clone());
    let rect = Rect::from_min_size(at, vec2(width, 18.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    let df = rate.supports_drop_frame();
    let r = child
        .add(egui::TextEdit::singleline(&mut text).id(id.with("text")).desired_width(width).font(Tokens::mono(12.0)).margin(egui::Margin::symmetric(2, 1)));
    crate::a11y::name_value(&r, label, &text);
    let mut commit = None;
    if r.changed() && !r.lost_focus() {
        ui.data_mut(|d| d.insert_temp(buf_id, text.clone()));
    }
    if r.lost_focus() {
        // Typed timecode is stored as seconds on a frame, inside the field's range.
        // Escape drops it, as in the panel's number fields.
        if ui.is_enabled()
            && !ui.input(|i| i.key_pressed(egui::Key::Escape))
            && let Ok(f) = parse_timecode(&text, rate, df, 0)
        {
            let secs = snap_seconds_to_frame(rate.tick_of(f).seconds(), rate);
            commit = Some(secs.clamp(num.range.0, num.range.1));
        }
        ui.data_mut(|d| d.remove::<String>(buf_id));
    }
    (rect, commit)
}

/// A bitrate under 1 Mbps needs another decimal (its range starts at 0.05).
fn number_decimals(num: &Num, value: f64) -> usize {
    if num.scale > 1.0 && value < 1.0 { 2 } else { num.decimals }
}

fn draw_drop(app: &mut EffectcraftApp, ui: &mut Ui, cell: &Cell, ctl: Rect, drop: (&String, &Vec<Opt>, Option<usize>, Option<&Num>), host: &mut Host) {
    let t = app.tokens;
    let (current, options, selected, extra) = drop;
    let cmd = cell.row.cmd;
    let dd = if extra.is_some() { Rect::from_min_max(ctl.min, pos2(ctl.max.x - NUM_W - 6.0, ctl.max.y)) } else { ctl };
    let did = cell.id();
    let open = widgets::popup_is_open(ui, did);
    let r = widgets::dropdown(ui, dd, current, &t, did);
    crate::a11y::combo_box(&r, &cell.row.label, current, ui.is_enabled());
    if r.clicked() {
        if open {
            ui.data_mut(|d| d.insert_temp(did.with("open"), false));
        } else {
            widgets::open_popup(ui, did);
        }
    }
    app.auto.add(&cell.aid(), dd, current);
    if widgets::popup_is_open(ui, did) {
        if !ui.is_enabled() {
            ui.data_mut(|d| d.insert_temp(did.with("open"), false));
        }
        let seps = options.iter().filter(|o| o.label == "-").count();
        let chosen = widgets::popup_list(ui, did, dd.left_bottom(), dd, options.len() - seps, seps, |ui| {
            ui.set_min_width(dd.width().max(160.0));
            let mut chosen = None;
            for (k, o) in options.iter().enumerate() {
                if o.label == "-" {
                    ui.separator();
                } else if ui.selectable_label(false, mark(selected == Some(k), &o.label)).clicked() {
                    chosen = Some(k);
                }
            }
            chosen
        });
        // (The entry already chosen changes nothing: no undo step, no "Custom", no re-queue.)
        if let Some(o) = chosen.filter(|k| selected != Some(*k)).and_then(|k| options.get(k)) {
            match o.params.get("form").and_then(Value::as_str) {
                Some(f) => host.forms.push((cell.it.clone(), f.to_string())),
                None => dispatch(host, cmd, cell.it, o.params.clone()),
            }
        }
    }
    if let Some(num) = extra {
        let id = did.with("value");
        let (rect, done) = num_field(ui, pos2(ctl.max.x - NUM_W, ctl.center().y - 9.0), id, num, &t);
        crate::a11y::spin_button_at(ui.ctx(), id, rect, &cell.row.label, num.value);
        if let Some(v) = done.filter(|v| !num.unchanged(*v)) {
            dispatch(host, cmd, cell.it, num.params(v));
        }
        app.auto.add(&format!("{}.value", cell.aid()), rect, &num.value.to_string());
    }
}

fn draw_slider(app: &mut EffectcraftApp, ui: &mut Ui, lp: &egui::Painter, cell: &Cell, ctl: Rect, s: &Slider, host: &mut Host) {
    let t = app.tokens;
    let cmd = cell.row.cmd;
    let num = &s.num;
    let id = cell.id();
    let auto_on = s.auto.as_ref().is_some_and(|a| a.on);
    let mut x = ctl.min.x;
    if let Some(a) = &s.auto {
        let b = Rect::from_center_size(pos2(x + 9.0, ctl.center().y), vec2(18.0, 18.0));
        let r = widgets::checkbox(ui, b, a.on, &t, id.with("auto"));
        crate::a11y::check_box(&r, &format!("{} {}", cell.row.label, tr("Auto")), a.on, ui.is_enabled());
        if r.clicked() {
            dispatch(host, cmd, cell.it, if a.on { a.off_params.clone() } else { a.on_params.clone() });
        }
        lp.text(
            pos2(b.max.x + 2.0, ctl.center().y),
            Align2::LEFT_CENTER,
            tr("Auto"),
            Tokens::ui(11.0),
            if ui.is_enabled() { t.text_dim } else { t.text_faint },
        );
        app.auto.add(&format!("{}.auto", cell.aid()), b, if a.on { "Auto: on" } else { "Auto: off" });
        x = b.max.x + 34.0;
    }
    let num_x = ctl.max.x - NUM_W;
    let num_id = id.with("value");
    let live_id = num_id.with("live");
    let track = Rect::from_min_max(pos2(x + 6.0, ctl.center().y - 2.0), pos2(num_x - 10.0, ctl.center().y + 2.0));
    if track.width() >= 40.0 {
        let live: Option<f64> = ui.data(|d| d.get_temp(live_id));
        let mut look = t;
        if (auto_on && live.is_none()) || !ui.is_enabled() {
            look.accent = t.text_faint;
            look.text = t.text_dim;
        }
        crate::panels::effect_controls::paint_slider(ui.painter(), track, s.fraction(live.unwrap_or(num.value)), &look);
        let resp = ui.interact(track.expand2(vec2(4.0, 6.0)), id.with("track"), Sense::click_and_drag());
        crate::a11y::role_name(&resp, egui::accesskit::Role::Slider, &cell.row.label);
        crate::a11y::numeric(&resp, live.unwrap_or(num.value));
        app.auto.add(&cell.aid(), track, &num.value.to_string());
        let at = |p: egui::Pos2| s.at((p.x - track.min.x) / track.width());
        let mut commit = None;
        if resp.dragged()
            && let Some(p) = resp.interact_pointer_pos()
        {
            ui.data_mut(|d| d.insert_temp(live_id, at(p)));
        }
        if resp.drag_stopped() {
            commit = ui.data(|d| d.get_temp::<f64>(live_id));
            ui.data_mut(|d| d.remove::<f64>(live_id));
        } else if resp.clicked() {
            commit = resp.interact_pointer_pos().map(at);
        }
        if let Some(v) = commit.filter(|v| auto_on || !num.unchanged(*v)) {
            dispatch(host, cmd, cell.it, num.params(v));
        }
    }
    let (rect, done) = num_field(ui, pos2(num_x, ctl.center().y - 9.0), num_id, num, &t);
    crate::a11y::spin_button_at(ui.ctx(), num_id, rect, &cell.row.label, num.value);
    if let Some(v) = done.filter(|v| auto_on || !num.unchanged(*v)) {
        dispatch(host, cmd, cell.it, num.params(v));
    }
    app.auto.add(&format!("{}.value", cell.aid()), rect, &num.value.to_string());
}

/// The tail of `text` that fits `max_w`: a path's file name is the part worth seeing.
fn fit_tail(p: &egui::Painter, text: &str, max_w: f32, t: &Tokens) -> String {
    let width = |s: &str| p.layout_no_wrap(s.to_string(), Tokens::ui(11.5), t.hot_text).size().x;
    if width(text) <= max_w {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let tail = |k: usize| -> String { std::iter::once('…').chain(chars.iter().skip(k).copied()).collect() };
    // The first cut that fits.
    let (mut lo, mut hi) = (0, chars.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if width(&tail(mid)) <= max_w {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    tail(lo)
}

/// `path` with the platform's separators (on Windows every "/" becomes a backslash), for display.
fn native_separators(path: &str) -> String {
    if cfg!(windows) { path.replace('/', "\\") } else { path.to_string() }
}

/// Output To: the name-template menu and the path (click: the save dialog; Alt-click, or a host
/// without one: edit the name template in place).
fn draw_output_path(app: &mut EffectcraftApp, ui: &mut Ui, lp: &egui::Painter, cell: &Cell, ctl: Rect, host: &mut Host) {
    let t = app.tokens;
    let it = cell.it;
    let n = cell.n;
    let odd = Rect::from_min_size(ctl.min, vec2(22.0, ctl.height()));
    let oid = Id::unique(("rq-out", it.id));
    let r = widgets::dropdown(ui, odd, "", &t, oid);
    crate::a11y::combo_box(&r, &cell.row.label, &cell.model.resolved.clone().unwrap_or_default(), ui.is_enabled());
    if r.clicked() {
        widgets::open_popup(ui, oid);
    }
    app.auto.add(&format!("renderQueue.item.{n}.outputTo"), odd, "Output To");
    if widgets::popup_is_open(ui, oid) {
        let omenu = super::output_to_menu(it);
        let olabels: Vec<String> = omenu.iter().map(|(l, _)| l.clone()).collect();
        if let Some(o) = widgets::popup_menu(ui, oid, odd.left_bottom(), &olabels, None).and_then(|k| omenu.get(k)) {
            if o.1.get("choose").is_some() {
                match pick_output(app, it) {
                    Some(Some(path)) => dispatch(host, TO, it, json!({"path": path})),
                    Some(None) => {}
                    None => *host.editing = Some((it.id, it.output.output.clone())),
                }
            } else {
                dispatch(host, TO, it, o.1.clone());
            }
        }
    }
    let path_rect = Rect::from_min_max(pos2(odd.max.x + 6.0, ctl.min.y), ctl.max);
    if host.editing.as_ref().is_some_and(|(id, _)| *id == it.id) {
        let mut buf = host.editing.as_ref().map(|(_, b)| b.clone()).unwrap_or_default();
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(path_rect));
        let resp = child.add(egui::TextEdit::singleline(&mut buf).desired_width(path_rect.width()).font(Tokens::ui(11.5)));
        if resp.lost_focus() {
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) && !buf.trim().is_empty() {
                dispatch(host, TO, it, json!({"path": buf.trim()}));
            }
            *host.editing = None;
        } else {
            widgets::keep_focus(ui.ctx(), &resp, &buf);
            *host.editing = Some((it.id, buf));
        }
        return;
    }
    // One separator style in the shown path (the template adds "/" to a Windows folder).
    let shown = cell.model.resolved.as_deref().map(native_separators).unwrap_or_else(|| tr("Not yet specified").to_string());
    let resp = ui.interact(path_rect, Id::unique(("rq-path", it.id)), Sense::click());
    crate::a11y::button(&resp, &shown, ui.is_enabled());
    let col = if resp.hovered() { t.accent_hover } else { t.hot_text };
    let fitted = fit_tail(lp, &shown, path_rect.width() - 2.0, &t);
    lp.text(pos2(path_rect.min.x, path_rect.center().y), Align2::LEFT_CENTER, fitted, Tokens::ui(11.5), col);
    if resp.clicked() {
        let picked = if ui.input(|i| i.modifiers.alt) { None } else { pick_output(app, it) };
        match picked {
            Some(Some(path)) => dispatch(host, TO, it, json!({"path": path})),
            Some(None) => {}
            None => *host.editing = Some((it.id, it.output.output.clone())),
        }
    }
    let how = if app.hooks.pick_save_file.is_some() { "Click to choose where to save; Alt-click to edit the template" } else { "Click to edit" };
    resp.on_hover_text(format!("{shown}\n{}", tr_args("Template: {}\n{}", &[&it.output.output, &how])));
    app.auto.add(&format!("renderQueue.item.{n}.outputPath"), path_rect, &shown);
}

#[cfg(test)]
mod tests {
    use super::super::{output_menu, output_to_menu, settings_menu};
    use super::*;
    use crate::panels::forms::FieldKind;
    use effectcraft_engine::Session;
    use effectcraft_engine::project::audio_mix::LoudnessNorm;

    /// Output To shows one separator style.
    #[test]
    fn the_shown_output_path_uses_one_separator_style() {
        if cfg!(windows) {
            assert_eq!(native_separators("C:/work/Scene.mp4"), "C:\\work\\Scene.mp4");
            assert_eq!(native_separators("C:\\work/Scene.mp4"), "C:\\work\\Scene.mp4");
        } else {
            assert_eq!(native_separators("/work/Scene.mp4"), "/work/Scene.mp4");
        }
    }

    fn rows(m: &Model) -> Vec<&Row> {
        m.sections.iter().flat_map(|s| s.rows.iter()).collect()
    }

    fn has(r: &Row, key: &str, val: Option<&Value>) -> bool {
        let num_has = |n: &Num| {
            n.param == key
                && val.is_none_or(|v| match v.as_f64() {
                    Some(x) => x / n.scale >= n.range.0 - 1e-9 && x / n.scale <= n.range.1 + 1e-9,
                    None => false,
                })
        };
        let param_has = |p: &Value| p.get(key).is_some_and(|got| val.is_none_or(|v| got == v));
        match &r.ctl {
            Ctl::Drop { options, extra, .. } => options.iter().any(|o| param_has(&o.params)) || extra.as_ref().is_some_and(num_has),
            Ctl::Check { params, .. } => param_has(params),
            Ctl::Slider(s) => num_has(&s.num) || s.auto.as_ref().is_some_and(|a| param_has(&a.on_params) || param_has(&a.off_params)),
            Ctl::Numbers(ns) => ns.iter().any(num_has),
            Ctl::OutputPath => false,
        }
    }

    /// Settings a format can never use have no control (item 2's rule); everything else must.
    fn hidden_on_purpose(f: OutputFormat, key: &str) -> bool {
        (key == "skipExisting" && !f.is_sequence())
            || (key == "sampleRate" && f == OutputFormat::WebM)
            || (f.is_audio_only()
                && matches!(
                    key,
                    "quality"
                        | "resolution"
                        | "proxyUse"
                        | "guideLayers"
                        | "colorDepth"
                        | "frameBlending"
                        | "motionBlur"
                        | "fieldRender"
                        | "pulldown"
                        | "frameRate"
                        | "aiUpscale"
                        | "aiUpscaleFactor"
                        | "channels"
                ))
    }

    /// With AV1 on the deny list (`EFFECTCRAFT_NVCODEC_DENY=av1`: what a Turing card's
    /// NVENC reports) the AV1 module's Encoder row keeps NVENC selectable and says it is unavailable
    /// and why; the queued item warns before it starts; HEVC and an unknown list stay as they were.
    #[cfg(windows)]
    #[test]
    fn the_encoder_row_says_when_the_gpu_has_no_av1_encoder() {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "frameRate": 24, "duration": 1})).unwrap();
        s.execute("renderQueue.add", json!({"comp": "C"})).unwrap();
        let mut it = s.project.render_queue[0].clone();
        it.output.format = OutputFormat::Av1;
        it.output.encoder = VideoEncoder::Nvenc;
        let comp = s.project.comp(it.comp).unwrap().clone();
        let templates = RenderTemplates::default();
        let left: Vec<OutputFormat> = ["h264", "hevc", "av1"]
            .into_iter()
            .filter(|c| !effectcraft_media::nv_caps::deny_names("av1", c))
            .filter_map(effectcraft_media::nv_caps::format_of)
            .collect();
        // (what the desktop host's hook answers: media's reason for the deny-listed codec list)
        let missing = |it: &RenderQueueItem, nvenc: Option<&[OutputFormat]>| effectcraft_media::nv_caps::nvenc_missing(it.output.format, nvenc);
        let encoder = |it: &RenderQueueItem, nvenc: Option<&[OutputFormat]>| {
            let why = missing(it, nvenc);
            let m = build(&Inputs {
                it,
                comp: Some(&comp),
                available: &OutputFormat::ALL,
                templates: &templates,
                comp_audio: false,
                resolved: None,
                nvenc: why.as_deref(),
            });
            let r = rows(&m).into_iter().find(|r| r.key == "encoder").cloned().unwrap();
            match r.ctl {
                Ctl::Drop { current, options, selected, .. } => (current, options.into_iter().map(|o| o.label).collect::<Vec<_>>(), selected),
                _ => panic!("not a dropdown"),
            }
        };
        let (current, labels, selected) = encoder(&it, Some(&left));
        let why = "NVIDIA NVENC (GPU) (unavailable: this GPU's NVENC has no AV1 encoder; software is used)";
        assert_eq!((current.as_str(), selected), (why, Some(2)), "the setting is kept");
        let auto = "Automatic (NVENC when available) (software here: this GPU's NVENC has no AV1 encoder)";
        assert_eq!(labels, [auto, "Software", why]);
        assert_eq!(
            nvenc_warning(&it, missing(&it, Some(&left)).as_deref()).as_deref(),
            Some("this GPU's NVENC has no AV1 encoder: this item will use the software encoder")
        );
        assert_eq!(encoder(&it, None).0, "NVIDIA NVENC (GPU)", "unknown: as before");
        assert_eq!(nvenc_warning(&it, missing(&it, None).as_deref()), None);
        it.output.format = OutputFormat::Hevc;
        assert_eq!(encoder(&it, Some(&left)).0, "NVIDIA NVENC (GPU)");
        assert_eq!(nvenc_warning(&it, missing(&it, Some(&left)).as_deref()), None);
        // Automatic warns only when it will fall back (AV1 here), not for HEVC.
        it.output.encoder = VideoEncoder::Auto;
        assert_eq!(nvenc_warning(&it, missing(&it, Some(&left)).as_deref()), None);
        it.output.format = OutputFormat::Av1;
        assert_eq!(encoder(&it, Some(&left)).0, auto);
        assert!(nvenc_warning(&it, missing(&it, Some(&left)).as_deref()).is_some_and(|w| w.ends_with("this item will use the software encoder")));
        assert_eq!(encoder(&it, None).0, "Automatic (NVENC when available)");
    }

    /// Nothing reads Include Project Link, so no row offers it; the key still stores.
    #[test]
    fn include_project_link_has_no_row_but_the_key_is_still_stored() {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "frameRate": 24, "duration": 1})).unwrap();
        s.execute("renderQueue.add", json!({"comp": "C"})).unwrap();
        let it = s.project.render_queue[0].clone();
        let comp = s.project.comp(it.comp).unwrap().clone();
        let templates = RenderTemplates::default();
        let model =
            build(&Inputs { it: &it, comp: Some(&comp), available: &OutputFormat::ALL, templates: &templates, comp_audio: false, resolved: None, nvenc: None });
        assert!(!rows(&model).iter().any(|r| has(r, "includeProjectLink", None)));
        // Nor the template dialog's lines / the render log (`describe`).
        assert!(!it.output.describe().iter().any(|(k, _)| *k == "Include Project Link"));
        // A project saved with the flag still loads and keeps it.
        let mut saved = serde_json::to_value(&it.output).unwrap();
        saved["include_project_link"] = json!(false);
        let loaded: OutputModule = serde_json::from_value(saved).unwrap();
        assert!(!loaded.include_project_link);
        let size = it.output.sizing(&comp, &it.settings);
        assert!(!output_menu(&it, &OutputFormat::ALL, &templates, Some(size)).iter().any(|(_, p)| p.get("includeProjectLink").is_some()));
        let before = s.project.render_queue[0].output.include_project_link;
        s.execute("renderQueue.setOutputModule", json!({"item": s.project.render_queue[0].id, "includeProjectLink": !before})).unwrap();
        assert_eq!(s.project.render_queue[0].output.include_project_link, !before);
    }

    /// Item 4: every entry of the upstream menus and every field of their forms has a control, in
    /// every format and state that changes what the menus offer. An entry added to a menu later
    /// fails here until the panel has a control for it.
    #[test]
    fn every_menu_entry_has_a_control() {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 640, "height": 360, "frameRate": 24, "duration": 4})).unwrap();
        s.execute("renderQueue.add", json!({"comp": "C"})).unwrap();
        let base = s.project.render_queue[0].clone();
        let comp = s.project.comp(base.comp).unwrap().clone();
        let templates = RenderTemplates::default();
        let mut app = EffectcraftApp::new(s);
        let mut walked = 0;
        for f in OutputFormat::ALL {
            for state in 0..6 {
                let mut it = base.clone();
                it.output = OutputModule::for_format(f);
                let o = &mut it.output;
                match state {
                    1 => {
                        o.channels = if f.supports_alpha() { Channels::Rgba } else { Channels::Rgb };
                        it.settings.field_render = FieldRender::UpperFirst;
                    }
                    2 => {
                        o.webm_codec = WebmVideoCodec::Av1;
                        o.codec.rate_control = RateControlMode::Quality;
                        o.loudness.mode = LoudnessNorm::target_mode(-14.0);
                    }
                    3 => {
                        o.webm_codec = WebmVideoCodec::Av1;
                        o.codec.rate_control = RateControlMode::Bitrate;
                        o.bitrate_auto = true;
                    }
                    4 => {
                        o.webm_bitrate = true;
                        o.bitrate_auto = false;
                        o.loudness.mode = LoudnessNorm::target_mode(-18.0);
                    }
                    5 => {
                        o.codec.rate_control = RateControlMode::Quality;
                        it.settings.ai_upscale = Some(effectcraft_engine::project::render_queue::OutputUpscale { model: "compact".into(), factor: 4 });
                    }
                    _ => {}
                }
                let size = it.output.sizing(&comp, &it.settings);
                let model = build(&Inputs {
                    it: &it,
                    comp: Some(&comp),
                    available: &OutputFormat::ALL,
                    templates: &templates,
                    comp_audio: false,
                    resolved: None,
                    nvenc: None,
                });
                let all = rows(&model);
                let mut entries: Vec<(&str, Value)> = settings_menu(&it, &templates).into_iter().map(|(_, p)| (SET, p)).collect();
                entries.extend(output_menu(&it, &OutputFormat::ALL, &templates, Some(size)).into_iter().map(|(_, p)| (OUT, p)));
                for (cmd, params) in entries {
                    let Value::Object(map) = &params else { continue };
                    if let Some(form) = map.get("form").and_then(Value::as_str) {
                        if all.iter().any(|r| has(r, "form", Some(&json!(form)))) {
                            walked += 1;
                            continue;
                        }
                        super::super::open_menu_form(&mut app, &it, form);
                        let opened = std::mem::take(&mut app.dialog_state.form);
                        assert!(!opened.fields.is_empty(), "{f:?}: form {form}");
                        // (WebM's Target Bitrate form also switches to that rate control, where the slider shows.)
                        let mut switched = it.clone();
                        switched.output.webm_bitrate |= form == "bitrate";
                        let then = build(&Inputs {
                            it: &switched,
                            comp: Some(&comp),
                            available: &OutputFormat::ALL,
                            templates: &templates,
                            comp_audio: false,
                            resolved: None,
                            nvenc: None,
                        });
                        let all_then = rows(&then);
                        for field in &opened.fields {
                            assert!(matches!(field.kind, FieldKind::Number { .. }), "{f:?}: form {form} field {}", field.key);
                            // (The form asks for a duration; the panel's Start / End says the same.)
                            let key = if field.key == "duration" { "end" } else { field.key.as_str() };
                            assert!(
                                hidden_on_purpose(f, key) || all_then.iter().any(|r| has(r, key, None)),
                                "{f:?} state {state}: form {form} field {key} has no control"
                            );
                            walked += 1;
                        }
                        for (key, val) in opened.base.as_object().into_iter().flatten().filter(|(k, _)| k.as_str() != "item") {
                            assert!(
                                hidden_on_purpose(f, key) || all.iter().any(|r| has(r, key, Some(val))),
                                "{f:?} state {state}: form {form} base {key}={val}"
                            );
                        }
                        continue;
                    }
                    // (A WebM quality entry also switches back to that rate control, where its slider shows.)
                    let mut switched = it.clone();
                    if let Some(b) = map.get("webmBitrate").and_then(Value::as_bool) {
                        switched.output.webm_bitrate = b;
                    }
                    let then = build(&Inputs {
                        it: &switched,
                        comp: Some(&comp),
                        available: &OutputFormat::ALL,
                        templates: &templates,
                        comp_audio: false,
                        resolved: None,
                        nvenc: None,
                    });
                    for (key, val) in map {
                        walked += 1;
                        let found = rows(&then).iter().filter(|r| r.cmd == cmd).any(|r| has(r, key, Some(val)));
                        assert!(found || hidden_on_purpose(f, key), "{f:?} state {state}: {cmd} {key}={val} has no control");
                    }
                }
                // Output To's menu is the panel's, by construction.
                assert!(output_to_menu(&it).len() >= 2);
                assert!(all.iter().any(|r| r.key == "outputPath"), "{f:?}");
            }
        }
        assert!(walked > 1000, "the walk covered the menus ({walked})");
    }

    /// WebM's Opus is always 48 kHz, so a Sample Rate there would do nothing.
    #[test]
    fn webm_has_no_sample_rate_control() {
        let sample_rate = |o: OutputFormat| audio_rows(&OutputModule::for_format(o)).iter().any(|r| r.key == "sampleRate");
        assert!(!sample_rate(OutputFormat::WebM));
        assert!(sample_rate(OutputFormat::H264) && sample_rate(OutputFormat::Wav));
    }

    #[test]
    fn the_default_open_item_is_the_first_checked_not_yet_done() {
        let item = |id: u64, render: bool, status: RenderStatus| {
            let mut it = RenderQueueItem::new(id, Default::default());
            it.render = render;
            it.status = status;
            it
        };
        let q = [item(1, false, RenderStatus::Unqueued), item(2, true, RenderStatus::Queued), item(3, true, RenderStatus::Queued)];
        assert_eq!(default_open(&q), Some(2));
        let q = [item(1, true, RenderStatus::Done), item(2, true, RenderStatus::Queued)];
        assert_eq!(default_open(&q), Some(2), "a finished item stays checked");
        let q = [item(1, true, RenderStatus::Done), item(2, true, RenderStatus::Done)];
        assert_eq!(default_open(&q), Some(1), "all done: the first checked");
        assert_eq!(default_open(&[item(1, false, RenderStatus::Unqueued)]), None);
        // Closing the default-open item opens nothing else; twirling keeps the choice.
        let (mut open, mut closed) = (vec![], vec![]);
        twirled(2, true, &mut open, &mut closed);
        assert!(!is_open(2, &open, &closed, Some(2)) && !is_open(3, &open, &closed, Some(2)));
        twirled(3, false, &mut open, &mut closed);
        assert!(is_open(3, &open, &closed, Some(2)));
        twirled(2, false, &mut open, &mut closed);
        assert!(is_open(2, &open, &closed, Some(2)) && closed.is_empty());
    }

    #[test]
    fn a_size_is_estimated_only_when_the_rate_control_makes_it_knowable() {
        let size = (1920, 1080, 24.0);
        let mut o = OutputModule::for_format(OutputFormat::H264);
        o.bitrate_auto = false;
        o.bitrate_kbps = 40_000;
        o.audio_channels = 2;
        // 40 Mbps × 10 s = 50 MB, with 320 kbit/s of AAC 0.4 MB more.
        assert_eq!(estimated_bytes(&o, size, 240, 10.0, false), Some(50_000_000.0));
        assert_eq!(estimated_bytes(&o, size, 240, 10.0, true), Some(50_400_000.0));
        let mut q = OutputModule::for_format(OutputFormat::Hevc);
        q.codec.rate_control = RateControlMode::Quality;
        assert_eq!(estimated_bytes(&q, size, 240, 10.0, true), None, "constant quality: no number");
        assert_eq!(estimated_bytes(&OutputModule::for_format(OutputFormat::ProRes), size, 240, 10.0, false), None);
        assert_eq!(estimated_bytes(&OutputModule::for_format(OutputFormat::PngSequence), size, 240, 10.0, false), None);
        assert_eq!(estimated_bytes(&OutputModule::for_format(OutputFormat::WebM), size, 240, 10.0, false), None, "VP9 by quality");
        let mut w = OutputModule::for_format(OutputFormat::Wav);
        w.audio_sample_rate = 48_000;
        w.audio_channels = 2;
        w.audio_format = AudioFormat::S16;
        assert_eq!(estimated_bytes(&w, size, 240, 1.0, true), Some(192_000.0));
        assert_eq!(size_text(50_400_000.0), "50.4 MB");
    }

    #[test]
    fn sections_keep_their_columns() {
        let section = |key| Section { wide: false, key, title: String::new(), rows: Vec::new() };
        let all: Vec<Section> = ["output", "video", "sizeTime", "render", "audio", "loudness", "extras"].into_iter().map(section).collect();
        assert_eq!((flow(&all, 1).len(), flow(&all, 1).first().cloned()), (1, Some(0..7)));
        assert_eq!(flow(&all, 2), vec![0..3, 3..7]);
        assert_eq!(flow(&all, 3), vec![0..2, 2..3, 3..7]);
        // A format without a section keeps the others where they were.
        let no_video: Vec<Section> = ["output", "sizeTime", "render", "extras"].into_iter().map(section).collect();
        assert_eq!(flow(&no_video, 3), vec![0..1, 1..2, 2..4]);
        assert_eq!(flow(&[], 3).len(), 3, "no sections: empty columns, no panic");
    }

    /// A module saved before Auto existed keeps its fixed rate, in the panel too.
    #[test]
    fn an_old_projects_fixed_bitrate_shows_as_it_was_saved() {
        let old: OutputModule = serde_json::from_str(r#"{"format":"H264","bitrate_kbps":5000}"#).unwrap();
        let r = bitrate_row(&old, Some((1920, 1080, 24.0)));
        let Ctl::Slider(s) = &r.ctl else { panic!("a slider") };
        assert!(!s.auto.as_ref().unwrap().on);
        assert_eq!(s.num.value, 5.0);
        assert_eq!(old.with_effective_bitrate(1920, 1080, 24.0).bitrate_kbps, 5000, "what the encoder reads");
    }

    #[test]
    fn the_bitrate_slider_is_logarithmic_and_its_number_passes_the_track() {
        let m = OutputModule { bitrate_auto: false, bitrate_kbps: 40_000, ..OutputModule::for_format(OutputFormat::H264) };
        let r = bitrate_row(&m, None);
        let Ctl::Slider(s) = &r.ctl else { panic!("a slider") };
        assert!((s.fraction(1.0) - 0.0).abs() < 1e-6 && (s.fraction(200.0) - 1.0).abs() < 1e-6);
        assert!((s.at(s.fraction(40.0)) - 40.0).abs() < 1e-6);
        assert!(s.fraction(14.0) > 0.45, "log: the middle of the track is about 14 Mbps");
        assert_eq!(s.num.range, (0.05, 500.0), "typing takes the engine's whole range");
        assert_eq!(s.num.params(500.0), json!({"bitrate": 500_000}));
        assert_eq!(s.at(0.0), 1.0);
    }

    #[test]
    fn ai_upscale_row_uses_labels_auto_and_excludes_temporal() {
        let s = effectcraft_engine::project::render_queue::RenderSettings::default();
        let r = ai_upscale_row(&s);
        let Ctl::Drop { options, .. } = &r.ctl else { panic!("a drop") };
        assert!(options.iter().any(|o| o.label == "Off"));
        assert!(options.iter().any(|o| o.label.starts_with("Auto") && o.label.ends_with("2×")));
        assert!(options.iter().any(|o| o.label.starts_with("Auto") && o.label.ends_with("4×")));
        assert!(options.iter().any(|o| o.label.contains("Classic (no AI)") && o.label.ends_with("2×")));
        assert!(!options.iter().any(|o| o.label.contains("public_realplksr")), "uses human labels, not raw wire ids");
        assert!(
            !options.iter().any(|o| o.params.get("aiUpscale").and_then(Value::as_str) == Some("realviformer")),
            "temporal models are not offered for whole-frame export"
        );
    }

    /// A value just below a frame boundary rounds onto that frame, and an exact frame stays put.
    #[test]
    fn snap_seconds_to_frame_rounds_just_below_a_boundary_and_keeps_an_exact_frame() {
        use effectcraft_engine::time::{FrameRate, Tick};
        let rate = FrameRate::FPS_24;
        let boundary = rate.tick_of(10);
        // One tick under frame 10 is nearer to that frame than to frame 9.
        let just_below = Tick(boundary.0 - 1).seconds();
        let snapped = snap_seconds_to_frame(just_below, rate);
        assert!((snapped - boundary.seconds()).abs() < 1e-12, "{snapped}");
        let exact = boundary.seconds();
        let kept = snap_seconds_to_frame(exact, rate);
        assert!((kept - exact).abs() < 1e-12, "{kept}");
    }
}
