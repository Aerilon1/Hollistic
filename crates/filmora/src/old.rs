//! Projects saved by Filmora 9 and 10 (and the versions around them): an XML property tree in
//! `WSVEFolder/Project/project.xml`. `docs/filmora-old-format.md` describes the layout; this
//! reader fills the same model as the JSON one (`parse.rs`), so everything after reading is shared.
//!
//! In short: the root `<TimeLine>` is the sequence; each child `<TimeLine>` is one item on it (a
//! media clip, a title, an effect clip), placed by its `Level` (0, 1, 2… video tracks from the
//! bottom; 1000, 1001… audio tracks). Every value is a `<Property key type value>` inside a
//! `<Properties>` list, and some properties hold a nested `<Properties>` list (media information,
//! effect settings). Times are frame numbers at the item's `Render.Framerate`; ranges are inclusive.
//!
//! Hostile input: no document type declarations (so no entities, internal or external), at most
//! [`MAX_NODES`] nodes, a fixed walk depth, bounded property and string sizes, and every number
//! checked and clamped.

use std::collections::{BTreeMap, HashMap, HashSet};

use roxmltree::{Document, Node, ParsingOptions};
use serde_json::Value;

use crate::parse::{Halves, Zip, assemble, effect_name, entry, file_name, json, path_of, size_of};
use crate::title::colour;
use crate::{
    Align, Clip, Content, Crop, Error, MAX_CLIPS, MAX_TIME, MAX_TRACKS, Media, Project, Rate, Report, Timeline, Title, Track, Transform, Transition,
    TransitionKind, UNITS_PER_SECOND,
};

pub(crate) const PROJECT_XML: &str = "WSVEFolder/Project/project.xml";
const PROJECT_INFO: &str = "WSVEFolder/project_info.json";
const TRACKS_INFO: &str = "WSVEFolder/Project/tracks_info.json";
/// The most XML nodes read from the timeline (the largest real one has about 240,000, counting
/// the line breaks between elements).
pub(crate) const MAX_NODES: u32 = 1_000_000;
/// A title's text and style (an XML document inside a property).
const MAX_CAPTION_BYTES: usize = 1 << 20;
const MAX_CAPTION_NODES: u32 = 50_000;
/// Properties read from one item (with its nested lists; real items have about 400).
const MAX_PROPS: usize = 20_000;
/// How deep nested property lists are followed (real ones go 3 deep).
const MAX_PROP_DEPTH: usize = 3;
/// The longest property key and value kept (longer ones are ignored).
const MAX_KEY: usize = 256;
const MAX_VALUE: usize = 4 << 20;
/// A title's text, in characters.
const MAX_TEXT_CHARS: usize = 10_000;
/// The first audio track's level.
const AUDIO_LEVEL: i64 = 1000;

const UNREADABLE: &str = "its timeline cannot be read";

// ---------------------------------------------------------------- text and XML

/// The XML file's text: UTF-8 (with or without a byte order mark) or UTF-16 with one.
fn text_of(bytes: &[u8]) -> Result<String, Error> {
    let bad = || Error::Damaged(UNREADABLE.into());
    let utf16 = |b: &[u8], le: bool| -> String {
        let units = b.as_chunks::<2>().0.iter().map(|p| if le { u16::from_le_bytes(*p) } else { u16::from_be_bytes(*p) });
        char::decode_utf16(units).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
    };
    if let Some(rest) = bytes.strip_prefix(b"\xEF\xBB\xBF") {
        return std::str::from_utf8(rest).map(str::to_string).map_err(|_| bad());
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFF\xFE") {
        return Ok(utf16(rest, true));
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFE\xFF") {
        return Ok(utf16(rest, false));
    }
    std::str::from_utf8(bytes).map(str::to_string).map_err(|_| bad())
}

/// Parse XML with the safe options: no DTD (a document type declaration is an error, so no entity
/// can be defined, let alone expanded or fetched) and a node limit.
pub(crate) fn parse_xml(text: &str, nodes: u32) -> Option<Document<'_>> {
    let opts = ParsingOptions { allow_dtd: false, nodes_limit: nodes, ..ParsingOptions::default() };
    Document::parse_with_options(text, opts).ok()
}

fn element<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.has_tag_name(name))
}

fn elements<'a, 'i: 'a>(n: Node<'a, 'i>, name: &'a str) -> impl Iterator<Item = Node<'a, 'i>> + 'a {
    n.children().filter(move |c| c.is_element() && c.has_tag_name(name))
}

/// One item's properties, flattened: nested lists as `outer/inner` keys.
struct Bag<'a> {
    map: HashMap<String, &'a str>,
}

impl<'a> Bag<'a> {
    fn of<'i: 'a>(item: Node<'a, 'i>) -> Bag<'a> {
        let mut map = HashMap::new();
        if let Some(props) = element(item, "Properties") {
            collect(props, "", 0, &mut map);
        }
        Bag { map }
    }

    fn s(&self, k: &str) -> Option<&'a str> {
        self.map.get(k).copied()
    }

    fn num(&self, k: &str) -> Option<f64> {
        self.s(k)?.trim().parse::<f64>().ok().filter(|v| v.is_finite())
    }

    fn int(&self, k: &str) -> Option<i64> {
        let v = self.num(k)?;
        Some(v.clamp(-1e15, 1e15).trunc() as i64)
    }

    fn flag(&self, k: &str) -> bool {
        self.int(k).is_some_and(|v| v != 0)
    }

    /// `[30000000, 1000000]: 30.0000000` → (30000000, 1000000); the denominator is not 0.
    fn rational(&self, k: &str) -> Option<(i64, i64)> {
        let v = self.s(k)?.trim().strip_prefix('[')?;
        let (inside, _) = v.split_once(']')?;
        let (n, d) = inside.split_once(',')?;
        let (n, d) = (n.trim().parse::<i64>().ok()?, d.trim().parse::<i64>().ok()?);
        (d != 0).then_some((n, d))
    }

    /// A named field of a value such as `Start:0, End:15173` or `x:0.5, y:0.5`.
    fn field(&self, k: &str, name: &str) -> Option<f64> {
        self.s(k)?.split(',').find_map(|part| {
            let (n, v) = part.split_once(':')?;
            (n.trim() == name).then(|| v.trim().parse::<f64>().ok()).flatten().filter(|v| v.is_finite())
        })
    }

    fn point(&self, k: &str) -> Option<(f64, f64)> {
        Some((self.field(k, "x")?, self.field(k, "y")?))
    }
}

fn collect<'a, 'i: 'a>(props: Node<'a, 'i>, prefix: &str, depth: usize, map: &mut HashMap<String, &'a str>) {
    for p in elements(props, "Property") {
        if map.len() >= MAX_PROPS {
            return;
        }
        let Some(key) = p.attribute("key").filter(|k| !k.is_empty() && k.len() <= MAX_KEY) else { continue };
        let full = if prefix.is_empty() { key.to_string() } else { format!("{prefix}/{key}") };
        if let Some(v) = p.attribute("value").filter(|v| v.len() <= MAX_VALUE) {
            map.entry(full.clone()).or_insert(v);
        }
        if depth < MAX_PROP_DEPTH
            && let Some(sub) = element(p, "Properties")
        {
            collect(sub, &full, depth + 1, map);
        }
    }
}

// ---------------------------------------------------------------- numbers

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// A frame rate (frames per second as num / den), when plausible.
fn rate_of(num: i64, den: i64) -> Option<Rate> {
    if num <= 0 || den <= 0 {
        return None;
    }
    let g = gcd(num.unsigned_abs(), den.unsigned_abs());
    let (n, d) = (u32::try_from(num.unsigned_abs() / g).ok()?, u32::try_from(den.unsigned_abs() / g).ok()?);
    let r = Rate { num: n, den: d };
    (0.5..=1000.0).contains(&r.fps()).then_some(r)
}

/// A frame rate given in frames per second (`23.976025`).
fn rate_from_fps(fps: f64) -> Option<Rate> {
    if !fps.is_finite() || !(0.5..=1000.0).contains(&fps) {
        return None;
    }
    for base in [24u32, 30, 48, 60, 120] {
        if (f64::from(base) * 1000.0 / 1001.0 - fps).abs() < 0.002 {
            return Some(Rate { num: base * 1000, den: 1001 });
        }
    }
    rate_of((fps * 1000.0).round() as i64, 1000)
}

/// `frames` at `rate` → 100 ns units, clamped to 0 ..= [`MAX_TIME`].
fn units(frames: f64, rate: Rate) -> i64 {
    let fps = rate.fps();
    if !frames.is_finite() || fps <= 0.0 {
        return 0;
    }
    (frames / fps * UNITS_PER_SECOND as f64).round().clamp(0.0, MAX_TIME as f64) as i64
}

fn seconds(s: f64) -> i64 {
    if s.is_finite() { (s * UNITS_PER_SECOND as f64).round().clamp(0.0, MAX_TIME as f64) as i64 } else { 0 }
}

// ---------------------------------------------------------------- reading

/// Where an item goes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Lane {
    Video(usize),
    Audio(usize),
    /// The sound of the video clips on video track `n` (a video file's own sound plays from its
    /// clip in this layout; it becomes a clip of its own, joined back to the picture on import).
    Sound(usize),
}

type Read = (Clip, Option<Transition>, Option<Transition>);

#[derive(Default)]
struct Reader {
    report: Report,
    media: Vec<Media>,
    media_index: HashMap<String, usize>,
    clips: usize,
    /// (track level, cut time) of the styled transitions already reported (both clips at a cut
    /// store the transition: it is counted once).
    styled: HashSet<(i64, i64)>,
}

pub(crate) fn read(z: &mut Zip) -> Result<Project, Error> {
    let bytes = entry(z, PROJECT_XML, "its timeline")?.ok_or_else(|| Error::Damaged("its timeline is missing".into()))?;
    let text = text_of(&bytes)?;
    drop(bytes);
    let doc = parse_xml(&text, MAX_NODES).ok_or_else(|| Error::Damaged(UNREADABLE.into()))?;
    let root = doc.root_element();
    if !root.has_tag_name("TimeLine") {
        return Err(Error::Damaged(UNREADABLE.into()));
    }
    // Both are optional: the project's name and the tracks' switches.
    let info = entry(z, PROJECT_INFO, "its project information").ok().flatten().and_then(|b| json(&b, "").ok());
    let tracks = entry(z, TRACKS_INFO, "its track list").ok().flatten().and_then(|b| json(&b, "").ok());
    let mut r = Reader::default();
    let mut p = r.project(root, info.as_ref(), tracks.as_ref());
    p.report = std::mem::take(&mut r.report);
    Ok(p)
}

/// (off, locked) of each track by level, from `tracks_info.json`.
fn track_switches(tracks: Option<&Value>, key: &str) -> HashMap<i64, (bool, bool)> {
    let mut out = HashMap::new();
    let list = tracks.and_then(|t| t.get(key)).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    for t in list.iter().take(MAX_TRACKS * 2) {
        let Some(level) = t.get("key_track_level").and_then(Value::as_i64) else { continue };
        let level = if level >= AUDIO_LEVEL { level - AUDIO_LEVEL } else { level };
        let off = t.get("key_track_visibled").and_then(Value::as_bool) == Some(false);
        let locked = t.get("key_track_locked").and_then(Value::as_bool) == Some(true);
        out.insert(level, (off, locked));
    }
    out
}

impl Reader {
    fn project(&mut self, root: Node, info: Option<&Value>, tracks: Option<&Value>) -> Project {
        let rb = Bag::of(root);
        let info_rate = info.and_then(|i| i.get("document_framerate")).and_then(Value::as_i64).and_then(|f| rate_of(f, 1));
        let rate = rb
            .rational("Project.Video.FrameRate")
            .and_then(|(n, d)| rate_of(n, d))
            .or_else(|| rb.rational("Render.Framerate").and_then(|(n, d)| rate_of(n, d)))
            .or(info_rate)
            .unwrap_or(Rate::FPS_30);
        let info_size = |k: &str| info.and_then(|i| i.get("document_size")).and_then(|s| s.get(k)).and_then(Value::as_i64).map(size_of);
        let (w, h) = match rb.point("Project.Video.Resolution") {
            Some((w, h)) => (size_of(w as i64), size_of(h as i64)),
            None => (info_size("width").unwrap_or(0), info_size("height").unwrap_or(0)),
        };
        let (w, h) = (if w >= 16 { w } else { 1920 }, if h >= 16 { h } else { 1080 });
        let sample_rate = rb.int("Project.Audio.Samplerate").and_then(|r| u32::try_from(r.clamp(8_000, 192_000)).ok()).unwrap_or(48_000);
        let name = info.and_then(|i| i.get("document_name")).and_then(Value::as_str).unwrap_or_default().chars().take(200).collect();

        let mut lanes: BTreeMap<Lane, Vec<Read>> = BTreeMap::new();
        for item in elements(root, "TimeLine") {
            if self.clips >= MAX_CLIPS {
                self.report.add("Clips past the first 200,000");
                break;
            }
            self.clips += 1;
            self.item(item, rate, (w, h), &mut lanes);
        }
        let vsw = track_switches(tracks, "video_tracks");
        let asw = track_switches(tracks, "audio_tracks");
        let max_of = |f: fn(&Lane) -> Option<usize>| lanes.keys().filter_map(f).max().map(|m| m + 1).unwrap_or(0);
        let n_video = max_of(|l| if let Lane::Video(n) = l { Some(*n) } else { None });
        let n_audio = max_of(|l| if let Lane::Audio(n) = l { Some(*n) } else { None });
        let mut video = Vec::with_capacity(n_video);
        let mut audio = Vec::with_capacity(n_audio);
        for (lane, read) in std::mem::take(&mut lanes) {
            let (off, locked) = match lane {
                Lane::Video(n) | Lane::Sound(n) => vsw.get(&(n as i64)).copied().unwrap_or_default(),
                Lane::Audio(n) => asw.get(&(n as i64)).copied().unwrap_or_default(),
            };
            let track = Track { off, locked, clips: assemble(trim_overlaps(read), Halves::Whole) };
            match lane {
                Lane::Video(n) => {
                    while video.len() < n {
                        video.push(Track::default());
                    }
                    video.push(track);
                }
                Lane::Audio(n) => {
                    while audio.len() < n {
                        audio.push(Track::default());
                    }
                    audio.push(track);
                }
                // After the audio tracks (BTreeMap order: every `Audio` lane comes first).
                Lane::Sound(_) => {
                    while audio.len() < n_audio {
                        audio.push(Track::default());
                    }
                    audio.push(track);
                }
            }
        }
        let duration = video.iter().chain(&audio).flat_map(|t| &t.clips).map(|c| c.end).max().unwrap_or(0);
        let timeline = Timeline { name: "Sequence 1".into(), width: w, height: h, frame_rate: rate, video_tracks: video, audio_tracks: audio, duration };
        Project { name, main: 0, timelines: vec![timeline], media: std::mem::take(&mut self.media), sample_rate, report: Report::default() }
    }

    /// One child of the sequence.
    fn item(&mut self, item: Node, proj_rate: Rate, size: (u32, u32), lanes: &mut BTreeMap<Lane, Vec<Read>>) {
        let bag = Bag::of(item);
        if bag.int("base.Enable") == Some(0) {
            self.report.add("Clips switched off in Filmora (left out)");
            return;
        }
        let kind = bag.int("TimelineType").unwrap_or(-1);
        let level = bag.int("Level").unwrap_or(0);
        let rate = bag.rational("Render.Framerate").and_then(|(n, d)| rate_of(n, d)).unwrap_or(proj_rate);
        let (Some(pos), Some(a), Some(b)) =
            (bag.int("Render.Position"), bag.field("Render.RangeFrameNumber", "Start"), bag.field("Render.RangeFrameNumber", "End"))
        else {
            self.report.add("Clips whose place on the timeline could not be read (left out)");
            return;
        };
        let (a, b) = (a.trunc(), b.trunc());
        if b < a {
            self.report.add("Clips with no length (left out)");
            return;
        }
        let pos = pos.max(0) as f64;
        let (start, end) = (units(pos, rate), units(pos + (b - a + 1.0), rate));
        if end <= start {
            self.report.add("Clips with no length (left out)");
            return;
        }
        let lane = if level >= AUDIO_LEVEL {
            usize::try_from(level - AUDIO_LEVEL).ok().filter(|n| *n < MAX_TRACKS).map(Lane::Audio)
        } else {
            usize::try_from(level).ok().filter(|n| *n < MAX_TRACKS).map(Lane::Video)
        };
        let Some(lane) = lane else {
            self.report.add("Tracks past the first 256 (left out)");
            return;
        };
        let right = self.xfer(&bag, "right", rate, level, end);
        let left = self.xfer(&bag, "left", rate, level, start);
        match kind {
            4 => self.media_clip(&bag, lane, (start, end), (a, b), rate, (right, left), lanes),
            16 => {
                if let Some(c) = self.title(item, &bag, (start, end), size) {
                    lanes.entry(lane).or_default().push((c, right, left));
                }
            }
            // Hollistic: an effect clip (an adjustment layer over the tracks below it) becomes an
            // adjustment clip named after its effect, which isn't carried over (reported).
            2 => {
                let Lane::Video(_) = lane else {
                    self.report.add("Effect clips on audio tracks (left out)");
                    return;
                };
                let filter = bag.s("z.FilterName").unwrap_or_default();
                let name = effect_name(filter, "");
                // Nothing named, or Filmora's own adjustment layer: no effect of its own.
                let plain = filter.trim().is_empty() || crate::is_adjustment_layer_effect(filter) || crate::is_adjustment_layer_effect(&name);
                if !plain {
                    self.report.add(format!("Effects not carried over: “{name}”"));
                }
                let name = if plain { crate::ADJUSTMENT_NAME.to_string() } else { name };
                let mut c = blank(Content::Adjustment(name), start, end, (0, end - start), 1.0, false);
                self.picture(&bag, &mut c);
                lanes.entry(lane).or_default().push((c, right, left));
            }
            _ => self.report.add("Clips of a kind Hollistic does not know (left out)"),
        }
    }

    /// The transition stored on one side of an item (`left` = at its start).
    fn xfer(&mut self, bag: &Bag, side: &str, rate: Rate, level: i64, cut: i64) -> Option<Transition> {
        let frames = bag.int(&format!("xfer.{side}.range")).filter(|f| *f > 0)?;
        let length = units(frames as f64, rate);
        if length <= 0 {
            return None;
        }
        // `DefaultPackage/2_Dissolve/Data/filter.xml` → "Dissolve".
        let id = bag.s(&format!("xfer.{side}.video.xfer.id")).unwrap_or_default();
        let name = id.split(['/', '\\']).nth(1).unwrap_or(id);
        let name = name.split_once('_').filter(|(n, _)| n.chars().all(|c| c.is_ascii_digit())).map_or(name, |(_, rest)| rest);
        let kind = match name.to_ascii_lowercase().as_str() {
            "dissolve" | "" => TransitionKind::Dissolve,
            "fade" => TransitionKind::DipToBlack,
            _ => {
                if self.styled.insert((level, cut)) {
                    self.report.add("Transition styles (shown as cross dissolves)");
                }
                TransitionKind::Dissolve
            }
        };
        Some(Transition { kind, length })
    }

    fn media_of(&mut self, bag: &Bag, path: &str, file_type: Option<i64>) -> usize {
        let path = path_of(path);
        let stream_types: Vec<i64> = (0..8).filter_map(|k| bag.int(&format!("MediaInfo/kSource.Stream_{k}/kStream_Type"))).collect();
        let has_sound = file_type == Some(2) || (file_type == Some(1) && stream_types.contains(&3));
        if let Some(i) = self.media_index.get(&path).copied() {
            if let Some(m) = self.media.get_mut(i) {
                m.has_audio |= has_sound;
            }
            return i;
        }
        let ext = path.rsplit('.').next().unwrap_or_default().to_ascii_lowercase();
        let image_ext = matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "gif" | "webp" | "tif" | "tiff" | "heic");
        let still = file_type == Some(3) || (file_type.is_none() && image_ext);
        let v = |k: &str| bag.num(&format!("MediaInfo/kSource.Stream_0/{k}")).or_else(|| bag.num(&format!("MediaInfo/{k}")));
        let m = Media {
            name: file_name(&path),
            path: path.clone(),
            has_video: file_type != Some(2),
            has_audio: has_sound,
            still,
            width: v("kVideo_Width").map(|w| size_of(w as i64)).unwrap_or(0),
            height: v("kVideo_Height").map(|h| size_of(h as i64)).unwrap_or(0),
            frame_rate: if still { None } else { v("kVideo_FrameRate").and_then(rate_from_fps) },
            duration: if still { 0 } else { bag.num("MediaInfo/kMedia.Info.MediaLength").map(seconds).unwrap_or(0) },
        };
        let i = self.media.len();
        self.media.push(m);
        self.media_index.insert(path, i);
        i
    }

    #[allow(clippy::too_many_arguments)]
    fn media_clip(
        &mut self,
        bag: &Bag,
        lane: Lane,
        (start, end): (i64, i64),
        (a, b): (f64, f64),
        rate: Rate,
        (right, left): (Option<Transition>, Option<Transition>),
        lanes: &mut BTreeMap<Lane, Vec<Read>>,
    ) {
        let Some(path) = bag.s("MediaInfo/Absolute.FilePath").or_else(|| bag.s("Absolute.FilePath")).map(str::trim).filter(|p| !p.is_empty()) else {
            self.report.add("Clips without a source file (left out)");
            return;
        };
        let file_type = bag.int("MediaInfo/Source_FileType").or_else(|| bag.int("Source_FileType"));
        let m = self.media_of(bag, path, file_type);
        let still = self.media.get(m).is_some_and(|m| m.still);
        let len = end - start;
        let (mut src_in, mut src_out, reverse) = if still { (0, len, false) } else { self.source(bag, a, b, rate) };
        if src_out <= src_in {
            src_out = src_in.saturating_add(units(1.0, rate).max(1)).min(MAX_TIME);
            if src_out <= src_in {
                (src_in, src_out) = (0, len);
            }
        }
        let mut speed = (src_out - src_in) as f64 / len as f64;
        // Both ends are whole frames rounded to 100 ns: a normal-speed clip comes out a hair off 1.
        if (speed - 1.0).abs() < 1e-6 {
            speed = 1.0;
        }
        if !speed.is_finite() || !(0.01..=100.0).contains(&speed) {
            self.report.add("Clips with a speed outside 1 % to 10,000 % (clamped)");
            speed = if speed.is_finite() { speed.clamp(0.01, 100.0) } else { 1.0 };
        }
        let mut clip = blank(Content::Media(m), start, end, (src_in, src_out), speed, reverse);
        match lane {
            Lane::Audio(_) => {
                self.sound(bag, &mut clip, rate);
                lanes.entry(lane).or_default().push((clip, right, left));
            }
            Lane::Video(n) | Lane::Sound(n) => {
                // The clip's own sound: a video file whose sound is on, not moved to an audio track.
                let sounds = file_type == Some(1)
                    && self.media.get(m).is_some_and(|m| m.has_audio)
                    && bag.int("MediaInfo/kAudio_Disable") != Some(1)
                    && !bag.flag("UserData/Mark_TimelineDetach");
                if sounds {
                    let mut s = clip.clone();
                    self.sound(bag, &mut s, rate);
                    lanes.entry(Lane::Sound(n)).or_default().push((s, right, left));
                }
                self.picture(bag, &mut clip);
                lanes.entry(Lane::Video(n)).or_default().push((clip, right, left));
            }
        }
    }

    /// The source range (100 ns, source time) of render frames `a ..= b`, and whether it plays
    /// backwards. A clip's speed is a list of segments (`Timeline.SpeedMarker`, JSON): each maps a
    /// range of render frames (`rr.start ..= rr.end`) onto source frames from `sr.start` at
    /// `speed.num / speed.den`, or holds `sr.start` (a freeze frame); frames are at its `fr`.
    fn source(&mut self, bag: &Bag, a: f64, b: f64, rate: Rate) -> (i64, i64, bool) {
        let (r0, r1) = (a, b + 1.0);
        if let Some(m) = bag.s("Timeline.SpeedMarker").filter(|s| s.len() <= MAX_CAPTION_BYTES).and_then(|s| serde_json::from_str::<Value>(s).ok()) {
            let n = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
            let fr = match (n(&m, "fr.num"), n(&m, "fr.den")) {
                (Some(num), Some(den)) => rate_of(num as i64, den as i64).unwrap_or(rate),
                _ => rate,
            };
            struct Seg {
                rr0: f64,
                rr1: f64,
                sr0: f64,
                speed: f64,
                freeze: bool,
                reverse: bool,
            }
            let segs: Vec<Seg> = m
                .get("nodes")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .take(10_000)
                .filter_map(|s| {
                    let den = n(s, "speed.den").filter(|d| *d != 0.0)?;
                    let speed = n(s, "speed.num")? / den;
                    let on = |k: &str| s.get(k).and_then(Value::as_i64).is_some_and(|v| v != 0);
                    Some(Seg { rr0: n(s, "rr.start")?, rr1: n(s, "rr.end")?, sr0: n(s, "sr.start")?, speed, freeze: on("freeze"), reverse: on("reverse") })
                })
                .filter(|s| s.speed.is_finite() && s.speed > 0.0)
                .collect();
            if !segs.is_empty() {
                let at = |r: f64| -> f64 {
                    let s = segs.iter().find(|s| r >= s.rr0 && r <= s.rr1 + 1.0).or(segs.last());
                    match s {
                        Some(s) if s.freeze => s.sr0,
                        Some(s) => s.sr0 + (r - s.rr0) * s.speed,
                        None => r,
                    }
                };
                let used: Vec<&Seg> = segs.iter().filter(|s| s.rr1 + 1.0 > r0 && s.rr0 < r1).collect();
                let first = used.first();
                let even = used.iter().all(|s| !s.freeze && first.is_some_and(|f| (f.speed - s.speed).abs() < 1e-6 && f.reverse == s.reverse));
                if !even {
                    self.report.add("Freeze frames and speed changes inside a clip (played at one even speed)");
                }
                let reverse = used.iter().any(|s| s.reverse);
                return (units(at(r0), fr), units(at(r1), fr), reverse);
            }
        }
        let sp = bag.rational("UserData/Speed.Scale").map(|(n, d)| n as f64 / d as f64).filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0);
        (units(r0 * sp, rate), units(r1 * sp, rate), false)
    }

    /// Opacity, position, scale, rotation, flips and crop; reports what else the picture has.
    fn picture(&mut self, bag: &Bag, clip: &mut Clip) {
        if let Some(o) = bag.num("Composition.Opacity") {
            clip.opacity = (o / 255.0 * 100.0).clamp(0.0, 100.0);
        }
        if bag.int("Composition.Mode").is_some_and(|m| m != 0) {
            self.report.add("Blend modes (shown as Normal)");
        }
        let t = &mut clip.transform;
        if let Some((x, y)) = bag.point("Transform.CenterPoint") {
            (t.x, t.y) = (x.clamp(-100.0, 100.0), y.clamp(-100.0, 100.0));
        }
        if let Some((x, y)) = bag.point("Transform.ResizeScale") {
            (t.scale_x, t.scale_y) = ((x * 100.0).clamp(0.0, 100_000.0), (y * 100.0).clamp(0.0, 100_000.0));
        }
        if let Some(r) = bag.num("Transform.Angle") {
            t.rotation = r.clamp(-36_000.0, 36_000.0);
        }
        clip.flip_h = bag.flag("EffectBasinProp/Mirror.Enable");
        clip.flip_v = bag.flag("EffectBasinProp/FlipUp.Enable");
        if bag.flag("Crop.Enabled") {
            let f = |n: &str| bag.field("Crop.Region", n);
            if let (Some(x), Some(y), Some(w), Some(h)) = (f("left"), f("top"), f("width"), f("height")) {
                let full = x.abs() < 1e-4 && y.abs() < 1e-4 && (w - 1.0).abs() < 1e-4 && (h - 1.0).abs() < 1e-4;
                let valid = w > 0.001 && h > 0.001 && x >= -1e-6 && y >= -1e-6 && x + w <= 1.0 + 1e-4 && y + h <= 1.0 + 1e-4;
                if valid && !full {
                    clip.crop = Some(Crop { x, y, width: w, height: h });
                } else if !valid {
                    self.report.add("Crops that could not be read");
                }
            }
        }
        let start_rect = bag.s("UserData/key_media_crop_start_render_rectangle");
        if start_rect.is_some() && start_rect != bag.s("UserData/key_media_crop_end_render_rectangle") {
            self.report.add("Pan and zoom animations (left out)");
        }
        self.common(bag);
        let fx = |k: &str| bag.flag(&format!("EffectBasinProp/{k}"));
        for (on, what) in [
            (fx("ChromaKey.Enabled"), "Green screen (chroma key)"),
            (fx("MatchColor.Enabled"), "Color match"),
            (fx("ColorAdjust.AutoEnhance.Enabled"), "Auto enhance"),
            (fx("Render.FishEyeEnable"), "Lens correction"),
            (fx("Shadow.Enabled"), "Drop shadows"),
            (fx("ObjectTracking.Tracking") || bag.flag("EffectOverlayProp/ObjectTracking.Tracking"), "Motion tracking"),
            (bag.flag("Stabilization.Enabled"), "Stabilization"),
        ] {
            if on {
                self.report.add(format!("Effects not carried over: “{what}”"));
            }
        }
        if colour_changed(bag) {
            self.report.add("Color adjustments");
        }
        // Effects dropped on the clip itself.
        let count = bag.int("EffectCoverProp/z.FilterCount").unwrap_or(0).clamp(0, 64);
        for k in 0..count {
            let name = effect_name(bag.s(&format!("EffectCoverProp/FilterIdx{k}/z.FilterName")).unwrap_or_default(), "");
            self.report.add(format!("Effects not carried over: “{name}”"));
        }
    }

    /// Keyframes and in / out animations (pictures and titles).
    fn common(&mut self, bag: &Bag) {
        let keyed = ["Opacity", "PositionX", "PositionY", "ScaleX", "ScaleY", "Angle"].iter().any(|k| {
            bag.s(&format!("KeyFrame{k}Segment_0")).is_some_and(|v| {
                let v: String = v.chars().filter(|c| !c.is_whitespace()).collect();
                v.contains("\"nodes\":[{")
            })
        });
        if keyed {
            self.report.add("Position, scale, rotation or opacity keyframes (the first values were kept, not the animation)");
        }
        if bag.s("Animation.StringParam").is_some_and(|s| !s.trim().is_empty()) {
            self.report.add("Animations (left out)");
        }
    }

    /// Volume, mute and fades of a clip's sound; reports the rest.
    fn sound(&mut self, bag: &Bag, clip: &mut Clip, rate: Rate) {
        // Decibels (0 = unchanged; -100 = silent).
        clip.volume_db = bag.num("Volume.Volume").unwrap_or(0.0).clamp(-100.0, 60.0);
        clip.mute = bag.flag("Volume.Mute");
        let len = clip.end - clip.start;
        let fade_rate = bag.rational("fade.aud.renderframerate").and_then(|(n, d)| rate_of(n, d)).unwrap_or(rate);
        let fade = |side: &str| {
            if !bag.flag(&format!("fade.aud.{side}.enabled")) {
                return 0;
            }
            bag.int(&format!("fade.aud.{side}.range")).filter(|f| *f > 0).map_or(0, |f| units(f as f64, fade_rate).clamp(0, len))
        };
        clip.fade_in = fade("in");
        clip.fade_out = fade("out");
        for (on, what) in [
            (bag.int("Volume.Balance").is_some_and(|b| b != 0), "Audio balance (left / right) on clips"),
            (bag.int("Volume.Pitch").is_some_and(|p| p != 0), "Pitch changes"),
            (bag.flag("Denoise.Enabled"), "Noise reduction"),
            (bag.flag("AudioDucking.Enabled"), "Audio ducking"),
            (bag.flag("Mix2Mono.Enabled"), "Stereo to mono"),
            (
                bag.flag("Equalizer.Enabled")
                    && ["Band1", "Band2", "Band3", "Band4", "Band5", "Band6", "Band7", "Band8", "HS", "kLS"]
                        .iter()
                        .any(|k| bag.num(&format!("Equalizer.{k}")).is_some_and(|v| v.abs() > 1e-6)),
                "Equalizer settings",
            ),
        ] {
            if on {
                self.report.add(what);
            }
        }
    }

    /// A title: an item holding text items (`TimelineType` 8), each with its text and style in
    /// `Text.Section.CaptionData` (an XML document).
    fn title(&mut self, item: Node, outer: &Bag, (start, end): (i64, i64), (w, h): (u32, u32)) -> Option<Clip> {
        let mut found: Vec<(Bag, Caption)> = vec![];
        let mut any_text_item = false;
        for inner in elements(item, "TimeLine").take(64) {
            let ib = Bag::of(inner);
            let Some(xml) = ib.s("Text.Section.CaptionData") else { continue };
            any_text_item = true;
            if xml.len() > MAX_CAPTION_BYTES {
                self.report.add("Titles too large to read (left out)");
                continue;
            }
            match caption(xml) {
                Some(c) if !c.text.trim().is_empty() => found.push((ib, c)),
                Some(_) => {}
                None => self.report.add("Titles whose text could not be read (left out)"),
            }
        }
        if !any_text_item {
            self.report.add("Compound clips (left out)");
            return None;
        }
        if found.len() > 1 {
            self.report.add("Titles with several text boxes (the first was kept)");
        }
        let Some((ib, cap)) = found.into_iter().next() else {
            self.report.add("Title shapes and backgrounds without text (left out)");
            return None;
        };
        for (on, what) in [
            (cap.styles > 1, "Titles with several text styles (the first style was used)"),
            (cap.shadow, "Title shadows"),
            (cap.gradient, "Title color gradients (the first color was used)"),
            (cap.animated || ib.s("Animation.StringParam").is_some_and(|s| !s.trim().is_empty()), "Title animations"),
        ] {
            if on {
                self.report.add(what);
            }
        }
        self.common(outer);
        // The text box is placed like a picture: `Text.Section.CaptionOutputSize` is its size,
        // fitted into the frame, then scaled by the item's `ResizeScale`; the outer item's
        // transform applies on top. The font size scales with it.
        let (ow, oh) = ib.point("Text.Section.CaptionOutputSize").unwrap_or((0.0, 0.0));
        let (fw, fh) = (f64::from(w), f64::from(h));
        let fit = if ow > 0.0 && oh > 0.0 { (fw / ow).min(fh / oh) } else { 1.0 };
        let scale_of = |b: &Bag| b.point("Transform.ResizeScale").map(|p| p.0).filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0);
        let centre_of = |b: &Bag| b.point("Transform.CenterPoint").unwrap_or((0.5, 0.5));
        let (is, os) = (scale_of(&ib), scale_of(outer));
        let k = (is * fit * os).clamp(1e-3, 1e3);
        let (ic, oc) = (centre_of(&ib), centre_of(outer));
        let mut clip = blank(Content::Media(0), start, end, (0, end - start), 1.0, false);
        clip.transform = Transform {
            x: (oc.0 + (ic.0 - 0.5) * os).clamp(-100.0, 100.0),
            y: (oc.1 + (ic.1 - 0.5) * os).clamp(-100.0, 100.0),
            scale_x: 100.0,
            scale_y: 100.0,
            rotation: (outer.num("Transform.Angle").unwrap_or(0.0) + ib.num("Transform.Angle").unwrap_or(0.0)).clamp(-36_000.0, 36_000.0),
        };
        let opacity = |b: &Bag| b.num("Composition.Opacity").map_or(1.0, |o| (o / 255.0).clamp(0.0, 1.0));
        clip.opacity = opacity(outer) * opacity(&ib) * 100.0;
        clip.content = Content::Title(Title {
            text: cap.text,
            font: cap.font,
            bold: cap.bold,
            italic: cap.italic,
            size: (cap.size * k).clamp(0.5, 20_000.0),
            view_height: fh,
            color: cap.colour,
            stroke: cap.stroke.map(|(c, wd)| (c, (wd * k).clamp(0.0, 1000.0))),
            align: cap.align,
            position: None,
        });
        Some(clip)
    }
}

/// A clip with defaults for everything but its place and source.
fn blank(content: Content, start: i64, end: i64, (source_in, source_out): (i64, i64), speed: f64, reverse: bool) -> Clip {
    Clip {
        content,
        start,
        end,
        source_in,
        source_out,
        speed,
        reverse,
        opacity: 100.0,
        transform: Transform::default(),
        flip_h: false,
        flip_v: false,
        crop: None,
        blend: None,
        volume_db: 0.0,
        mute: false,
        fade_in: 0,
        fade_out: 0,
        transition_in: None,
    }
}

/// Neighbouring clips on a track can overlap by a frame (the stored frame ranges round): the
/// earlier one ends where the later one starts. Larger overlaps are left alone.
fn trim_overlaps(mut read: Vec<Read>) -> Vec<Read> {
    read.sort_by_key(|(c, _, _)| c.start);
    let tolerance = UNITS_PER_SECOND / 10;
    for k in 1..read.len() {
        let Some(next_start) = read.get(k).map(|(c, _, _)| c.start) else { continue };
        let Some((prev, _, _)) = read.get_mut(k - 1) else { continue };
        let over = prev.end - next_start;
        if over > 0 && over <= tolerance && next_start > prev.start {
            let cut = ((over as f64) * prev.speed).round() as i64;
            prev.end = next_start;
            if prev.reverse {
                prev.source_in = (prev.source_in + cut).min(prev.source_out - 1);
            } else {
                prev.source_out = (prev.source_out - cut).max(prev.source_in + 1);
            }
        }
    }
    read
}

/// Whether the colour panel changes anything. Its untouched values: 0, except the gains (1),
/// Auto Enhance's amount and the vignette's feather and highlights (50) and its size (100).
fn colour_changed(bag: &Bag) -> bool {
    bag.map.iter().any(|(k, v)| {
        let Some(name) = k.strip_prefix("EffectBasinProp/ColorAdjust.") else { return false };
        if name.ends_with(".Enabled") || name.starts_with("AutoColor.") {
            return false;
        }
        if name.starts_with("LUT.") {
            return matches!(name, "LUT.Name" | "LUT.LUTString") && !v.trim().is_empty();
        }
        let untouched = match name {
            "AutoEnhance.Amount" | "Vignette.Feature" | "Vignette.Highlights" => 50.0,
            "Vignette.Size" => 100.0,
            "WhiteBalance.RGain" | "WhiteBalance.GGain" | "WhiteBalance.BGain" => 1.0,
            _ => 0.0,
        };
        v.trim().parse::<f64>().ok().is_some_and(|x| x.is_finite() && (x - untouched).abs() > 1e-4)
    })
}

/// A title's text and its first style.
struct Caption {
    text: String,
    font: String,
    size: f64,
    bold: bool,
    italic: bool,
    colour: [f32; 4],
    stroke: Option<([f32; 4], f64)>,
    align: Align,
    styles: usize,
    shadow: bool,
    gradient: bool,
    animated: bool,
}

/// UTF-16 code units written as 4 hex digits each (`00480069` = "Hi").
fn utf16_hex(s: &str, room: usize) -> String {
    let units = s.as_bytes().chunks(4).take(room.saturating_mul(2)).filter_map(|c| std::str::from_utf8(c).ok().and_then(|h| u16::from_str_radix(h, 16).ok()));
    char::decode_utf16(units).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)).take(room).collect()
}

fn attr<'a>(n: Node<'a, '_>, k: &str) -> Option<&'a str> {
    n.attribute(k).map(str::trim)
}

fn num(n: Node, k: &str) -> Option<f64> {
    attr(n, k).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite())
}

fn on(n: Option<Node>, k: &str) -> bool {
    n.and_then(|n| num(n, k)).is_some_and(|v| v != 0.0)
}

fn caption(xml: &str) -> Option<Caption> {
    let doc = parse_xml(xml, MAX_CAPTION_NODES)?;
    let mut text = String::new();
    let mut runs: Vec<Node> = vec![];
    for cd in doc.descendants().filter(|n| n.is_element() && n.has_tag_name("CharData")).take(10_000) {
        let room = MAX_TEXT_CHARS.saturating_sub(text.chars().count());
        if let Some(h) = cd.attribute("Title") {
            text.push_str(&utf16_hex(h, room));
        }
        runs.push(cd);
    }
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let style = |cd: Node| -> String {
        ["Font", "Face", "Border"]
            .iter()
            .filter_map(|t| element(cd, t))
            .flat_map(|e| e.attributes().map(|a| format!("{}={}", a.name(), a.value())))
            .collect::<Vec<_>>()
            .join(";")
    };
    let styles = runs.iter().map(|r| style(*r)).collect::<HashSet<_>>().len();
    let first = runs.first().copied();
    let font = first.and_then(|c| element(c, "Font"));
    let face = first.and_then(|c| element(c, "Face"));
    let border = first.and_then(|c| element(c, "Border"));
    let shadow = first.and_then(|c| element(c, "Shadow"));
    let text_data = doc.descendants().find(|n| n.is_element() && n.has_tag_name("TextData"));
    let gradient = doc.descendants().find(|n| n.is_element() && n.has_tag_name("Gradient") && n.parent().is_some_and(|p| p.has_tag_name("TextParam")));
    let animated = doc.descendants().any(|n| n.is_element() && n.has_tag_name("AnimationConfig"));
    let alpha = |n: Option<Node>| n.and_then(|n| num(n, "Alpha")).unwrap_or(255.0);
    let stroke = if on(border, "Enable") {
        let w = border.and_then(|b| num(b, "Size")).unwrap_or(0.0).clamp(0.0, 500.0);
        (w > 0.0).then(|| (colour(border.and_then(|b| num(b, "Color1")).unwrap_or(0.0) as i64, alpha(border)), w))
    } else {
        None
    };
    Some(Caption {
        text,
        font: font.and_then(|f| attr(f, "FontName")).unwrap_or_default().chars().take(200).collect(),
        size: font.and_then(|f| num(f, "Size")).filter(|s| *s > 0.0).unwrap_or(80.0).clamp(1.0, 5000.0),
        bold: on(font, "Bold"),
        italic: on(font, "Italic"),
        colour: colour(face.and_then(|f| num(f, "Color1")).map_or(-1, |c| c as i64), alpha(face)),
        stroke,
        // 0 / 1 / 2 as Windows' text alignment flags (left, centre, right).
        align: match text_data.and_then(|t| num(t, "Align")).map(|a| a as i64) {
            Some(1) => Align::Center,
            Some(2) => Align::Right,
            _ => Align::Left,
        },
        styles,
        shadow: on(shadow, "Enable"),
        gradient: on(gradient, "Enable"),
        animated,
    })
}
