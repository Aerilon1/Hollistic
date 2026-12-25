//! The archive and the timeline JSON → the model (see the crate docs).

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};

use serde_json::Value;

use crate::{
    Clip, Content, Crop, Error, MAX_CLIPS, MAX_ENTRY_BYTES, MAX_NESTING, MAX_TIME, MAX_TIMELINES, MAX_TRACKS, Media, Project, Rate, Report, Timeline, Track,
    Transform, Transition, TransitionKind, UNITS_PER_SECOND,
};

pub(crate) type Zip<'a> = zip::ZipArchive<Cursor<&'a [u8]>>;

const PROJECT_INFO: &str = "ProjectFolder/project_info.json";

/// Read one archive entry (`None` when there is none), at most [`MAX_ENTRY_BYTES`]. `what` names
/// it for people ("the timeline"); the ZIP reader's own wording is not shown.
pub(crate) fn entry(z: &mut Zip, name: &str, what: &str) -> Result<Option<Vec<u8>>, Error> {
    let mut f = match z.by_name(name) {
        Ok(f) => f,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(_) => return Err(Error::Damaged(format!("{what} cannot be read"))),
    };
    if f.size() > MAX_ENTRY_BYTES {
        return Err(Error::Damaged(format!("{what} is too large")));
    }
    let mut out = Vec::new();
    // The size in the header can lie (a "zip bomb"): read no more than the cap either way.
    (&mut f).take(MAX_ENTRY_BYTES + 1).read_to_end(&mut out).map_err(|_| Error::Damaged(format!("{what} cannot be read")))?;
    if out.len() as u64 > MAX_ENTRY_BYTES {
        return Err(Error::Damaged(format!("{what} is too large")));
    }
    Ok(Some(out))
}

pub(crate) fn json(bytes: &[u8], what: &str) -> Result<Value, Error> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    // serde_json limits nesting (128 levels), so a deeply nested file can't overflow the stack.
    serde_json::from_slice(bytes).map_err(|_| Error::Damaged(format!("{what} cannot be read")))
}

// ---------------------------------------------------------------- JSON helpers

pub(crate) fn int(v: &Value, k: &str) -> Option<i64> {
    let x = v.get(k)?;
    x.as_i64().or_else(|| x.as_u64().map(|u| i64::try_from(u).unwrap_or(i64::MAX))).or_else(|| {
        let f = x.as_f64()?;
        f.is_finite().then(|| f.clamp(i64::MIN as f64, i64::MAX as f64) as i64)
    })
}

pub(crate) fn num(v: &Value, k: &str) -> Option<f64> {
    let x = v.get(k)?;
    let f = x.as_f64().or_else(|| x.as_bool().map(|b| if b { 1.0 } else { 0.0 }))?;
    f.is_finite().then_some(f)
}

pub(crate) fn text<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k)?.as_str()
}

pub(crate) fn flag(v: &Value, k: &str) -> Option<bool> {
    let x = v.get(k)?;
    x.as_bool().or_else(|| x.as_i64().map(|i| i != 0))
}

pub(crate) fn list<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
}

/// A JSON document stored as a string field (`pipBuf`, `speedParam`, `scriptBuf`…).
pub(crate) fn inner(v: &Value, k: &str) -> Option<Value> {
    let s = text(v, k)?;
    if s.len() as u64 > MAX_ENTRY_BYTES {
        return None;
    }
    serde_json::from_str(s).ok()
}

fn time(v: &Value, k: &str) -> Option<i64> {
    int(v, k).map(|t| t.clamp(0, MAX_TIME))
}

/// Standard base64 (Filmora's `userData`), padding optional; `None` on a bad character.
fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

/// The text of `userData` entry `key` (a NUL-terminated string).
fn user_text(v: &Value, key: i64) -> Option<String> {
    let e = list(v, "userData").iter().find(|u| int(u, "key") == Some(key))?;
    let raw = base64(text(e, "data")?)?;
    let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
    let s = String::from_utf8_lossy(raw.get(..end).unwrap_or_default()).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn rate_of(v: Option<&Value>) -> Option<Rate> {
    let v = v?;
    let (n, d) = (int(v, "num")?, int(v, "den")?);
    let (n, d) = (u32::try_from(n).ok()?, u32::try_from(d).ok()?);
    let r = Rate { num: n, den: d };
    (n > 0 && d > 0 && (0.5..=1000.0).contains(&r.fps())).then_some(r)
}

pub(crate) fn size_of(v: i64) -> u32 {
    u32::try_from(v.clamp(0, 30_000)).unwrap_or(0)
}

/// A stored file name → a path: `file:/C:/x.mp4` → `C:/x.mp4`, `file:///home/x` → `/home/x`.
pub(crate) fn path_of(filename: &str) -> String {
    let Some(rest) = filename.strip_prefix("file:") else { return filename.to_string() };
    let rest = rest.trim_start_matches('/');
    let drive = rest.as_bytes().get(1) == Some(&b':') && rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic);
    if drive { rest.to_string() } else { format!("/{rest}") }
}

pub(crate) fn file_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().filter(|n| !n.is_empty()).unwrap_or(path).to_string()
}

// ---------------------------------------------------------------- the archive

pub(crate) fn read(bytes: &[u8]) -> Result<Project, Error> {
    let mut z: Zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| Error::NotZip)?;
    if z.len() > crate::MAX_ARCHIVE_ENTRIES {
        return Err(Error::Damaged("it lists too many files".into()));
    }
    let Some(info) = entry(&mut z, PROJECT_INFO, "its project information")? else {
        // Filmora 9 / 10 and the versions around them.
        if z.index_for_name(crate::old::PROJECT_XML).is_some() {
            return crate::old::read(&mut z);
        }
        return Err(Error::NotFilmora);
    };
    let info = json(&info, "its project information")?;
    let id = text(&info, "timeline_mediaId").filter(|s| !s.is_empty()).ok_or_else(|| Error::Damaged("it names no timeline".into()))?;
    if id.contains(['/', '\\']) || id.len() > 256 {
        return Err(Error::Damaged("it names no valid timeline".into()));
    }
    let wes = entry(&mut z, &format!("ProjectFolder/Medias/{id}/timeline.wesproj"), "its timeline")?
        .ok_or_else(|| Error::Damaged("its timeline is missing".into()))?;
    let wes = json(&wes, "its timeline")?;
    let mut r = Reader::default();
    let mut p = r.project(&info, &wes)?;
    p.report = std::mem::take(&mut r.report);
    Ok(p)
}

/// A timeline as stored, before the ones reachable from the main one are picked.
struct RawTimeline<'a> {
    id: i64,
    v: &'a Value,
}

#[derive(Default)]
struct Reader {
    report: Report,
    media: Vec<Media>,
    /// Path → index into `media`.
    media_index: HashMap<String, usize>,
    clips: usize,
    /// The timeline being read (its index in the output).
    current: usize,
    /// (from, to) timeline references that would nest a timeline inside itself.
    back: HashSet<(usize, usize)>,
}

/// The edges of `adj` that close a cycle (depth-first from node 0; iterative).
fn back_edges(adj: &[Vec<usize>]) -> HashSet<(usize, usize)> {
    let mut colour = vec![0u8; adj.len()];
    let mut back = HashSet::new();
    let mut stack: Vec<(usize, usize)> = vec![];
    for root in 0..adj.len() {
        if colour.get(root) != Some(&0) {
            continue;
        }
        stack.push((root, 0));
        if let Some(c) = colour.get_mut(root) {
            *c = 1;
        }
        while let Some(top) = stack.last_mut() {
            let (node, idx) = *top;
            top.1 += 1;
            let child = adj.get(node).and_then(|a| a.get(idx)).copied();
            match child {
                Some(ch) => match colour.get(ch) {
                    Some(0) => {
                        if let Some(c) = colour.get_mut(ch) {
                            *c = 1;
                        }
                        stack.push((ch, 0));
                    }
                    Some(1) => {
                        back.insert((node, ch));
                    }
                    _ => {}
                },
                None => {
                    if let Some(c) = colour.get_mut(node) {
                        *c = 2;
                    }
                    stack.pop();
                }
            }
        }
    }
    back
}

/// Effects that are carried over (or are Filmora's always-present defaults).
const KNOWN_EFFECTS: &[&str] = &[
    "video/effect/transform",
    "video/effect/crop-pan-zoom",
    "video/effect/horizontal_filp",
    "video/effect/vertical_filp",
    "audio/effect/volume",
    "audio/effect/clip_volume",
    "audio/effect/fade",
    "audio/effect/change_channel",
    "audio/effect/equalizer",
];

impl Reader {
    fn project(&mut self, info: &Value, wes: &Value) -> Result<Project, Error> {
        // Source files by id.
        let mut sources: HashMap<String, &Value> = HashMap::new();
        for res in list(wes, "resources") {
            if let Some(u) = text(res, "sourceUuid") {
                sources.insert(u.to_string(), res);
            }
            if let Some(f) = text(res, "filename") {
                sources.entry(format!("file:{f}")).or_insert(res);
            }
        }
        let raws: Vec<RawTimeline> = list(wes, "timelineInfos").iter().filter_map(|t| Some(RawTimeline { id: int(t, "timelineId")?, v: t })).collect();
        if raws.is_empty() {
            return Err(Error::Damaged("it has no timeline".into()));
        }
        let by_id: HashMap<i64, usize> = raws.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
        let main_raw =
            int(wes, "currentTimelineId").and_then(|id| by_id.get(&id).copied()).or_else(|| raws.iter().position(|t| int(t.v, "type") == Some(0))).unwrap_or(0);
        // The timelines the main one uses, breadth first, to MAX_NESTING levels; cycles cut.
        let mut order: Vec<usize> = vec![main_raw];
        let mut depth: HashMap<usize, usize> = HashMap::from([(main_raw, 0)]);
        let mut i = 0;
        while let Some(&t) = order.get(i) {
            i += 1;
            let d = depth.get(&t).copied().unwrap_or(0);
            let Some(raw) = raws.get(t) else { continue };
            for r in nested_refs(raw.v) {
                let Some(&target) = by_id.get(&r) else { continue };
                if depth.contains_key(&target) {
                    continue;
                }
                if d + 1 > MAX_NESTING || order.len() >= MAX_TIMELINES {
                    continue;
                }
                depth.insert(target, d + 1);
                order.push(target);
            }
        }
        let index_of: HashMap<i64, usize> = order.iter().enumerate().filter_map(|(new, raw)| Some((raws.get(*raw)?.id, new))).collect();
        // References that close a loop (a compound clip inside itself) are cut.
        let adj: Vec<Vec<usize>> = order
            .iter()
            .map(|raw| raws.get(*raw).map(|t| nested_refs(t.v).iter().filter_map(|id| index_of.get(id).copied()).collect()).unwrap_or_default())
            .collect();
        self.back = back_edges(&adj);
        // Project-level size and rate, used when a timeline doesn't say.
        let res = list(info, "project_timeline_resolution");
        let fr = list(info, "project_timeline_framerate");
        let proj_size = (res.first().and_then(Value::as_i64).map(size_of), res.get(1).and_then(Value::as_i64).map(size_of));
        let proj_rate = match (fr.first().and_then(Value::as_u64), fr.get(1).and_then(Value::as_u64)) {
            (Some(n), Some(d)) => rate_of(Some(&serde_json::json!({"num": n, "den": d}))),
            _ => None,
        };
        let mut timelines = Vec::with_capacity(order.len());
        for (k, raw) in order.iter().enumerate() {
            let Some(raw) = raws.get(*raw) else { continue };
            self.current = k;
            let t = self.timeline(raw, k == 0, &sources, &index_of, proj_size, proj_rate);
            timelines.push(t);
        }
        let timelines = flatten_titles(timelines);
        let name = text(info, "project_file_name").unwrap_or_default().to_string();
        let sample_rate = int(info, "project_sample_rate")
            .or_else(|| raws.get(main_raw).and_then(|t| int(t.v, "sampleRate")))
            .and_then(|r| u32::try_from(r.clamp(8_000, 192_000)).ok())
            .unwrap_or(48_000);
        Ok(Project { name, main: 0, timelines, media: std::mem::take(&mut self.media), sample_rate, report: Report::default() })
    }

    fn timeline(
        &mut self,
        raw: &RawTimeline,
        main: bool,
        sources: &HashMap<String, &Value>,
        index_of: &HashMap<i64, usize>,
        proj_size: (Option<u32>, Option<u32>),
        proj_rate: Option<Rate>,
    ) -> Timeline {
        let v = raw.v;
        let w = int(v, "resolutionWidth").map(size_of).filter(|w| *w > 0).or(proj_size.0.filter(|w| *w > 0)).unwrap_or(1920);
        let h = int(v, "resolutionHeight").map(size_of).filter(|h| *h > 0).or(proj_size.1.filter(|h| *h > 0)).unwrap_or(1080);
        let frame_rate = rate_of(v.get("frameRate")).or(proj_rate).unwrap_or(Rate::FPS_30);
        let stored_name = user_text(v, 50).filter(|n| !(main && n == "Untitle"));
        // Tracks in stacking order: Filmora numbers them (`trackTag`), lowest first.
        let mut tracks: Vec<(i64, usize, &Value)> = list(v, "trackInfos").iter().enumerate().map(|(i, t)| (int(t, "trackTag").unwrap_or(-1), i, t)).collect();
        tracks.sort_by_key(|(tag, i, _)| (*tag, *i));
        let (mut video, mut audio) = (vec![], vec![]);
        for (_, _, t) in tracks {
            let is_audio = int(t, "trackType") == Some(2);
            if video.len() + audio.len() >= MAX_TRACKS {
                self.report.add("Tracks past the first 256 of a timeline");
                continue;
            }
            let track = self.track(t, is_audio, sources, index_of);
            if is_audio { audio.push(track) } else { video.push(track) }
        }
        let duration = video.iter().chain(&audio).flat_map(|t| &t.clips).map(|c| c.end).max().unwrap_or(0);
        // A title is stored as a nested timeline holding just that title: name it after its text.
        let name = stored_name.unwrap_or_else(|| {
            if main {
                return "Sequence 1".into();
            }
            let mut clips = video.iter().chain(&audio).flat_map(|t| &t.clips);
            match (clips.next().map(|c| &c.content), clips.next()) {
                (Some(Content::Title(t)), None) => crate::title::name_of(t),
                _ => format!("Nested Timeline {}", raw.id),
            }
        });
        Timeline { name, width: w, height: h, frame_rate, video_tracks: video, audio_tracks: audio, duration }
    }

    fn track(&mut self, t: &Value, is_audio: bool, sources: &HashMap<String, &Value>, index_of: &HashMap<i64, usize>) -> Track {
        let off = if is_audio { flag(t, "mute").unwrap_or(false) } else { flag(t, "visible") == Some(false) };
        let locked = flag(t, "locked").unwrap_or(false);
        // (clip, the transition after it, the transition before it) as read.
        let mut read: Vec<(Clip, Option<Transition>, Option<Transition>)> = vec![];
        for c in list(t, "clipList") {
            if self.clips >= MAX_CLIPS {
                self.report.add("Clips past the first 200,000");
                break;
            }
            self.clips += 1;
            if let Some(x) = self.clip(c, is_audio, sources, index_of) {
                let post = c.get("postTransition").and_then(|tr| self.transition(tr, is_audio));
                let pre = c.get("preTransition").and_then(|tr| self.transition(tr, is_audio));
                read.push((x, post, pre));
            }
        }
        let clips = assemble(read, Halves::Add);
        Track { off, locked, clips }
    }

    fn transition(&mut self, tr: &Value, is_audio: bool) -> Option<Transition> {
        let (a, b) = (int(tr, "tlBegin")?, int(tr, "tlEnd")?);
        let length = b.saturating_sub(a).clamp(0, MAX_TIME);
        if length == 0 {
            return None;
        }
        let id = text(tr, "id").unwrap_or_default();
        let display = text(tr, "display").unwrap_or_default();
        // Every transition preset becomes a cross dissolve of its length (by design: Filmora's
        // hundreds of presets are not mapped one by one).
        let plain = is_audio || id.eq_ignore_ascii_case("2981D185-D52E-44f4-ABD5-3CE83890E32E") || display.eq_ignore_ascii_case("dissolve");
        if !plain {
            self.report.add("Transition styles (shown as cross dissolves)");
        }
        Some(Transition { kind: TransitionKind::Dissolve, length })
    }

    fn media_of(&mut self, c: &Value, sources: &HashMap<String, &Value>) -> Option<usize> {
        let filename = text(c, "filename").unwrap_or_default();
        let res = text(c, "sourceUuid").and_then(|u| sources.get(u)).or_else(|| sources.get(&format!("file:{filename}"))).copied();
        let stored = if filename.is_empty() { res.and_then(|r| text(r, "filename")).unwrap_or_default() } else { filename };
        if stored.is_empty() {
            return None;
        }
        let path = path_of(stored);
        if let Some(i) = self.media_index.get(&path) {
            return Some(*i);
        }
        let ext = path.rsplit('.').next().unwrap_or_default().to_ascii_lowercase();
        let image_ext = matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "gif" | "webp" | "tif" | "tiff" | "heic");
        let mut m = Media {
            name: file_name(&path),
            path: path.clone(),
            has_video: true,
            has_audio: false,
            still: image_ext,
            width: 0,
            height: 0,
            frame_rate: None,
            duration: 0,
        };
        if let Some(r) = res {
            let vids = list(r, "vidStreamInfo");
            let v0 = vids.first();
            m.has_video = int(r, "videoStreamCount").map_or(v0.is_some(), |n| n > 0);
            m.has_audio = int(r, "audioStreamCount").map_or(!list(r, "audStreamInfo").is_empty(), |n| n > 0);
            m.duration = time(r, "mediaLength").unwrap_or(0);
            m.still = m.has_video && (int(r, "streamType") == Some(5) || image_ext);
            if let Some(v0) = v0 {
                m.width = int(v0, "width").map(size_of).unwrap_or(0);
                m.height = int(v0, "height").map(size_of).unwrap_or(0);
                m.frame_rate = rate_of(v0.get("frameRate"));
            }
        } else {
            let audio_ext = matches!(ext.as_str(), "mp3" | "wav" | "aac" | "m4a" | "flac" | "ogg" | "opus" | "wma" | "aif" | "aiff");
            m.has_video = !audio_ext;
            m.has_audio = !m.still;
        }
        let i = self.media.len();
        self.media.push(m);
        self.media_index.insert(path, i);
        Some(i)
    }

    fn clip(&mut self, c: &Value, is_audio: bool, sources: &HashMap<String, &Value>, index_of: &HashMap<i64, usize>) -> Option<Clip> {
        let kind = int(c, "type").unwrap_or(-1);
        let content = match kind {
            1 | 2 => match self.media_of(c, sources) {
                Some(m) => Content::Media(m),
                None => {
                    self.report.add("Clips without a source file (left out)");
                    return None;
                }
            },
            4 => Content::Title(crate::title::title(c, &mut self.report)),
            6 | 7 | 16 => match int(c, "timelineId").and_then(|id| index_of.get(&id)) {
                Some(t) if self.back.contains(&(self.current, *t)) => {
                    self.report.add("Compound clips that contain themselves (left out)");
                    return None;
                }
                Some(t) => Content::Nested(*t),
                None => {
                    self.report.add("Compound clips nested too deeply or missing (left out)");
                    return None;
                }
            },
            // Hollistic: an effect clip (Filmora's adjustment layer) becomes an adjustment clip,
            // named after its first effect; `video` below maps its opacity, blend mode, position and
            // crop as on any clip and reports the effects it can't map.
            8 => {
                let names: Vec<String> = effect_names(c, |id| !KNOWN_EFFECTS.contains(&id) && !crate::is_adjustment_layer_effect(id));
                let name = names.into_iter().find(|n| n != "Unnamed effect" && !crate::is_adjustment_layer_effect(n));
                Content::Adjustment(name.unwrap_or_else(|| crate::ADJUSTMENT_NAME.to_string()))
            }
            22 => {
                self.report.add("Subtitle clips (left out)");
                return None;
            }
            _ => {
                self.report.add("Clips of a kind Hollistic does not know (left out)");
                return None;
            }
        };
        let (start, end) = (time(c, "tlBegin")?, time(c, "tlEnd")?);
        if end <= start {
            self.report.add("Clips with no length (left out)");
            return None;
        }
        let len = end - start;
        let (mut src_in, mut src_out) = (time(c, "inPoint").unwrap_or(0), time(c, "outPoint").unwrap_or(0));
        let sp = c.get("speed");
        // A sped-up clip stores `inPoint` / `outPoint` divided by its speed; the source range
        // itself is `speed.offset` … `offsetEnd`, in seconds.
        let secs = |k: &str| sp.and_then(|s| num(s, k)).map(|s| (s.clamp(0.0, (MAX_TIME / UNITS_PER_SECOND) as f64) * UNITS_PER_SECOND as f64).round() as i64);
        if let (Some(a), Some(b)) = (secs("offset"), secs("offsetEnd"))
            && b > a
            && (0.01..=100.0).contains(&((b - a) as f64 / len as f64))
        {
            (src_in, src_out) = (a, b);
        }
        if src_out <= src_in {
            src_out = src_in.saturating_add(len).min(MAX_TIME);
            if src_out <= src_in {
                src_in = 0;
                src_out = len;
            }
            if !matches!(content, Content::Title(_) | Content::Adjustment(_)) {
                self.report.add("Clips with a damaged source range (played from their start)");
            }
        }
        // Speed: the source range over the timeline range (Filmora keeps them in step).
        let mut speed = (src_out - src_in) as f64 / len as f64;
        // An adjustment layer has no footage to play faster or slower.
        if matches!(content, Content::Adjustment(_)) {
            (src_in, src_out, speed) = (0, len, 1.0);
        }
        if !speed.is_finite() || !(0.01..=100.0).contains(&speed) {
            self.report.add("Clips with a speed outside 1 % to 10,000 % (clamped)");
            speed = if speed.is_finite() { speed.clamp(0.01, 100.0) } else { 1.0 };
        }
        let reverse = sp.and_then(|s| flag(s, "reverse")).unwrap_or(false) && !matches!(content, Content::Adjustment(_));
        if let Some(param) = sp.and_then(|s| inner(s, "speedParam")) {
            // A constant speed is stored as two keys too (the speed at 0, then 1 at the media's
            // end); a ramp has more.
            let vals: Vec<f64> = list(&param, "keyframeSets").iter().filter_map(|k| num(k, "_value")).collect();
            let (lo, hi) = vals.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            if vals.len() > 2 && hi - lo > 1e-3 {
                self.report.add("Speed ramps (played at the clip's average speed)");
            }
        }
        let mut clip = Clip {
            content,
            start,
            end,
            source_in: src_in,
            source_out: src_out,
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
        };
        if is_audio || kind == 16 {
            self.audio(c, &mut clip);
        } else {
            self.video(c, &mut clip);
        }
        Some(clip)
    }

    /// In / out animation presets: a plain fade (a `motion` effect animating Opacity only)
    /// becomes the clip's fade; others are reported.
    fn animations(&mut self, c: &Value, clip: &mut Clip) {
        for (key, out) in [("inAnimation", false), ("outAnimation", true)] {
            let Some(a) = c.get(key).filter(|a| a.is_object()) else { continue };
            let len = int(a, "duration").unwrap_or(0).clamp(0, clip.end - clip.start);
            if len == 0 {
                continue;
            }
            let fx: Vec<&Value> = a.get("effectChain").map(|ch| list(ch, "effectList").iter().collect()).unwrap_or_default();
            let only_opacity = !fx.is_empty()
                && fx.iter().all(|e| {
                    text(e, "id") == Some("video/effect/motion")
                        && list(e, "paramMapList").iter().chain(list(e, "paramList")).all(|p| text(p, "name") == Some("Opacity"))
                });
            if only_opacity {
                if out {
                    clip.fade_out = clip.fade_out.max(len);
                } else {
                    clip.fade_in = clip.fade_in.max(len);
                }
            } else {
                let name = effect_name(text(a, "name").unwrap_or_default(), "");
                self.report.add(format!("Animation “{name}” (left out)"));
            }
        }
    }

    fn video(&mut self, c: &Value, clip: &mut Clip) {
        self.animations(c, clip);
        if let Some(pip) = inner(c, "pipBuf") {
            if let Some(o) = num(&pip, "Opacity") {
                clip.opacity = o.clamp(0.0, 100.0);
            }
            // 0 (Normal) as a number; a name such as "Screen" once changed.
            match pip.get("BlendMode") {
                Some(Value::String(s)) if !s.trim().is_empty() && !s.eq_ignore_ascii_case("normal") => clip.blend = Some(s.trim().to_string()),
                Some(b) if b.as_i64().is_some_and(|b| b != 0) => self.report.add("Blend modes stored as numbers (shown as Normal)"),
                _ => {}
            }
            if inner(&pip, "OpacityKeyFrame").is_some_and(|k| !list(&k, "keyframeSets").is_empty()) {
                self.report.add("Opacity keyframes (the clip's opacity was kept, not its animation)");
            }
        }
        for e in effects(c) {
            let id = text(e, "id").unwrap_or_default();
            let display = text(e, "display").unwrap_or(id);
            match id {
                "video/effect/transform" => {
                    let p = |n: &str| param(e, n);
                    if p("EnableTransform").is_some_and(|v| v == 0.0) {
                        continue;
                    }
                    let t = &mut clip.transform;
                    if let Some(x) = p("Position_x") {
                        t.x = x.clamp(-100.0, 100.0);
                    }
                    if let Some(y) = p("Position_y") {
                        t.y = y.clamp(-100.0, 100.0);
                    }
                    if let Some(s) = p("Scale_x") {
                        t.scale_x = s.clamp(0.0, 100_000.0);
                    }
                    if let Some(s) = p("Scale_y") {
                        t.scale_y = s.clamp(0.0, 100_000.0);
                    }
                    if let Some(r) = p("Rotation") {
                        t.rotation = r.clamp(-36_000.0, 36_000.0);
                    }
                    if !list(e, "paramMapList").is_empty() {
                        self.report.add("Position, scale or rotation keyframes (the first values were kept, not the animation)");
                    }
                    if p("EnableShadow").is_some_and(|v| v != 0.0) {
                        self.report.add("Drop shadows");
                    }
                }
                "video/effect/crop-pan-zoom" => clip.crop = self.crop(e),
                "video/effect/horizontal_filp" => clip.flip_h = true,
                "video/effect/vertical_filp" => clip.flip_v = true,
                id if id.ends_with("mask") => self.report.add("Masks"),
                // A compound clip's sound settings ride on its picture part too (all defaults).
                id if id.starts_with("audio/effect/") => {}
                // An adjustment layer's own marker (the clip is the adjustment layer).
                _ if crate::is_adjustment_layer_effect(id) || crate::is_adjustment_layer_effect(display) => {}
                _ if display == "AdjustColor" => {
                    if colour_changed(e) {
                        self.report.add("Color adjustments");
                    }
                }
                _ => self.report.add(format!("Effects not carried over: “{}”", effect_name(display, id))),
            }
        }
    }

    fn crop(&mut self, e: &Value) -> Option<Crop> {
        let full = |c: &Crop| c.x.abs() < 1e-4 && c.y.abs() < 1e-4 && (c.width - 1.0).abs() < 1e-4 && (c.height - 1.0).abs() < 1e-4;
        let valid = |c: Crop| {
            let ok = [c.x, c.y, c.width, c.height].iter().all(|v| v.is_finite())
                && c.width > 0.001
                && c.height > 0.001
                && c.x >= -1e-6
                && c.y >= -1e-6
                && c.x + c.width <= 1.0 + 1e-4
                && c.y + c.height <= 1.0 + 1e-4;
            ok.then_some(c)
        };
        let direct = Crop {
            x: param(e, "crop_x").unwrap_or(0.0),
            y: param(e, "crop_y").unwrap_or(0.0),
            width: param(e, "crop_width").unwrap_or(1.0),
            height: param(e, "crop_height").unwrap_or(1.0),
        };
        let script = list(e, "paramList")
            .iter()
            .find(|p| text(p, "name") == Some("SettingScript"))
            .and_then(|p| p.get("fxParam"))
            .and_then(|f| text(f, "unValue"))
            .and_then(|s| serde_json::from_str::<Value>(s).ok());
        let keys: Vec<Crop> = script
            .as_ref()
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|k| Some(Crop { x: num(k, "X")?, y: num(k, "Y")?, width: num(k, "Width")?, height: num(k, "Height")? })).collect())
            .unwrap_or_default();
        if keys.len() > 1 && keys.iter().any(|k| keys.first().is_some_and(|f| f != k)) {
            self.report.add("Pan and zoom animations (the first framing was kept)");
        }
        let pick = if !full(&direct) { Some(direct) } else { keys.first().copied().filter(|k| !full(k)) }?;
        let c = valid(pick);
        if c.is_none() {
            self.report.add("Crops that could not be read");
        }
        c
    }

    fn audio(&mut self, c: &Value, clip: &mut Clip) {
        let mut vol = num(c, "gain");
        let mut fade_in = time(c, "fadeIn").unwrap_or(0);
        let mut fade_out = time(c, "fadeOut").unwrap_or(0);
        for e in effects(c) {
            let id = text(e, "id").unwrap_or_default();
            let display = text(e, "display").unwrap_or(id);
            match id {
                "audio/effect/volume" => {
                    if vol.is_none() {
                        vol = param(e, "VolumeGain");
                    }
                    // Stored 0..1 (0.5 = centre).
                    if param(e, "Balance").is_some_and(|b| (b - 0.5).abs() > 1e-3) {
                        self.report.add("Audio balance (left / right) on clips");
                    }
                }
                "audio/effect/fade" => {
                    let secs = |n: &str| param(e, n).map(|s| (s.clamp(0.0, 3600.0) * UNITS_PER_SECOND as f64) as i64).unwrap_or(0);
                    fade_in = fade_in.max(secs("FadeInTime"));
                    fade_out = fade_out.max(secs("FadeOutTime"));
                }
                "audio/effect/ducking" => self.report.add("Audio ducking"),
                "audio/effect/equalizer" | "audio/effect/change_channel" | "audio/effect/clip_volume" => {}
                "audio/effect/pitchshifter" => {}
                _ => self.report.add(format!("Audio effect “{}”", effect_name(display, id))),
            }
        }
        if num(c, "semitone").is_some_and(|s| s.abs() > 1e-6) {
            self.report.add("Pitch changes");
        }
        if list(c, "equalizer").iter().any(|b| b.as_f64().is_some_and(|x| x.abs() > 1e-6)) {
            self.report.add("Equalizer settings");
        }
        if c.get("volumeKeyframe").and_then(|k| inner(k, "parameter")).is_some_and(|k| !list(&k, "keyframeSets").is_empty()) {
            self.report.add("Volume keyframes (the clip's volume was kept, not its changes)");
        }
        if flag(c, "enableDenoise") == Some(true) || flag(c, "enableNoiseReduct") == Some(true) {
            self.report.add("Noise reduction");
        }
        clip.volume_db = vol.unwrap_or(0.0).clamp(-100.0, 60.0);
        clip.mute = flag(c, "mute").unwrap_or(false);
        let len = clip.end - clip.start;
        clip.fade_in = fade_in.clamp(0, len);
        clip.fade_out = fade_out.clamp(0, len);
    }
}

/// The title a nested timeline holds, when that is all it holds (Filmora 13+ stores every title
/// as one): starting at its start, at the size of the frame it is placed in.
fn lone_title<'a>(t: &'a Timeline, outer: &Timeline) -> Option<&'a Clip> {
    let mut clips = t.video_tracks.iter().chain(&t.audio_tracks).flat_map(|tr| &tr.clips);
    let c = clips.next()?;
    let alone = clips.next().is_none() && matches!(c.content, Content::Title(_)) && c.start == 0;
    (alone && (t.width, t.height) == (outer.width, outer.height)).then_some(c)
}

/// A clip of a nested timeline that only holds a title becomes that title, placed and sized by
/// both clips' transforms: a nested sequence would cut the text off at its frame, and a title's
/// box is often wider than the frame (Filmora draws it whole). Timelines no clip uses any more
/// are dropped (indices renumbered).
fn flatten_titles(mut timelines: Vec<Timeline>) -> Vec<Timeline> {
    let n = timelines.len();
    for k in 0..n {
        let mut tracks = timelines.get_mut(k).map(|t| std::mem::take(&mut t.video_tracks)).unwrap_or_default();
        for tr in &mut tracks {
            for c in &mut tr.clips {
                let Content::Nested(i) = c.content else { continue };
                let (Some(inner), Some(outer)) = (timelines.get(i), timelines.get(k)) else { continue };
                let Some(ic) = lone_title(inner, outer) else { continue };
                let Content::Title(title) = &ic.content else { continue };
                if c.flip_h || c.flip_v || c.crop.is_some() || c.source_in != 0 {
                    continue;
                }
                let (o, it) = (c.transform, ic.transform);
                // The title's centre in the nested frame (see the engine's title placement).
                let moved = (it.x - 0.5).abs() > 1e-9 || (it.y - 0.5).abs() > 1e-9;
                let (px, py) = if moved { (it.x, it.y) } else { title.position.unwrap_or((it.x, it.y)) };
                let (sx, sy) = (o.scale_x / 100.0, o.scale_y / 100.0);
                let k_size = ((sx.abs() + sy.abs()) / 2.0).clamp(0.0, 1000.0);
                let mut t = title.clone();
                t.size = (t.size * k_size).max(0.1);
                t.stroke = t.stroke.map(|(col, w)| (col, w * k_size));
                t.position = None;
                c.transform =
                    Transform { x: o.x + (px - 0.5) * sx, y: o.y + (py - 0.5) * sy, scale_x: 100.0, scale_y: 100.0, rotation: o.rotation + it.rotation };
                c.opacity = (c.opacity * ic.opacity / 100.0).clamp(0.0, 100.0);
                c.content = Content::Title(t);
            }
        }
        if let Some(t) = timelines.get_mut(k) {
            t.video_tracks = tracks;
        }
    }
    // Keep the main timeline and those still used, renumbered.
    let mut used = vec![false; n];
    if let Some(u) = used.get_mut(0) {
        *u = true;
    }
    for t in &timelines {
        for c in t.video_tracks.iter().chain(&t.audio_tracks).flat_map(|tr| &tr.clips) {
            if let Content::Nested(i) = c.content
                && let Some(u) = used.get_mut(i)
            {
                *u = true;
            }
        }
    }
    let mut new_index = vec![0usize; n];
    let mut next = 0;
    for (i, u) in used.iter().enumerate() {
        if *u {
            if let Some(x) = new_index.get_mut(i) {
                *x = next;
            }
            next += 1;
        }
    }
    let kept: Vec<Timeline> = timelines.into_iter().zip(&used).filter(|(_, u)| **u).map(|(t, _)| t).collect();
    kept.into_iter()
        .map(|mut t| {
            for c in t.video_tracks.iter_mut().chain(t.audio_tracks.iter_mut()).flat_map(|tr| tr.clips.iter_mut()) {
                if let Content::Nested(i) = &mut c.content {
                    *i = new_index.get(*i).copied().unwrap_or(0);
                }
            }
            t
        })
        .collect()
}

/// How the two clips at a cut store a transition between them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Halves {
    /// Each clip stores its own half (Filmora 13+): the lengths add up.
    Add,
    /// Each clip stores the whole transition (the older layout): the longer one is it.
    Whole,
}

/// One track's clips as read, each with the transition after it and the one before it, into the
/// track's clips: sorted by start; a transition joins two clips that touch, and at a free end
/// (nothing next to it on the track) it becomes a fade. Shared by both layouts.
pub(crate) fn assemble(mut read: Vec<(Clip, Option<Transition>, Option<Transition>)>, halves: Halves) -> Vec<Clip> {
    read.sort_by_key(|(c, _, _)| c.start);
    let mut clips: Vec<Clip> = Vec::with_capacity(read.len());
    let touching = |a: &Clip, b: &Clip| (b.start - a.end).abs() <= UNITS_PER_SECOND / 1000;
    let mut pending_out: Option<Transition> = None;
    for (k, (c, post, pre)) in read.into_iter().enumerate() {
        let mut c = c;
        let prev_touches = k > 0 && clips.last().is_some_and(|p| touching(p, &c));
        let joined = match (prev_touches, pending_out.take(), pre) {
            (true, Some(a), Some(b)) => Some(Transition {
                kind: a.kind,
                length: match halves {
                    Halves::Add => a.length.saturating_add(b.length),
                    Halves::Whole => a.length.max(b.length),
                },
            }),
            (true, Some(a), None) | (true, None, Some(a)) => Some(a),
            (false, out, inn) => {
                // No neighbour: the halves become fades.
                if let (Some(o), Some(p)) = (out, clips.last_mut()) {
                    p.fade_out = p.fade_out.max(o.length).min(p.end - p.start);
                }
                if let Some(i) = inn {
                    c.fade_in = c.fade_in.max(i.length).min(c.end - c.start);
                }
                None
            }
            (true, None, None) => None,
        };
        c.transition_in = joined.filter(|t| t.length > 0);
        pending_out = post;
        clips.push(c);
    }
    if let (Some(o), Some(p)) = (pending_out, clips.last_mut()) {
        p.fade_out = p.fade_out.max(o.length).min(p.end - p.start);
    }
    clips
}

/// An effect's name for people. Filmora's own panel features carry internal names
/// ("matchcolor", "ChromeKeyEffect"); preset effects carry their store name ("Glitch Lines").
pub(crate) fn effect_name(display: &str, id: &str) -> String {
    let known = |s: &str| match s.to_ascii_lowercase().as_str() {
        "matchcolor" | "match_color" => Some("Color match"),
        "chromekeyeffect" | "chromakey" | "chroma_key" | "chromakeyeffect" => Some("Green screen (chroma key)"),
        "adjustcolor" => Some("Color adjustments"),
        "mosaic" => Some("Mosaic"),
        "facemosaic" | "face_mosaic" => Some("Face mosaic"),
        "tiltshift" | "tilt_shift" => Some("Tilt shift"),
        "squareblur" => Some("Square blur"),
        "basicblur" => Some("Blur"),
        "oldvideo" => Some("Old video"),
        "autoenhance" | "auto_enhance" => Some("Auto enhance"),
        "stabilization" | "stabilize" => Some("Stabilization"),
        "lenscorrection" | "lens_correction" | "fisheye" => Some("Lens correction"),
        _ => None,
    };
    let d = display.trim();
    if let Some(k) = known(d).or_else(|| known(id.rsplit('/').next().unwrap_or(id))) {
        return k.to_string();
    }
    // A GUID, a path or an empty name says nothing to people.
    let looks_internal = d.is_empty()
        || d.len() > 60
        || d.contains(['/', '\\', '{', '}'])
        || (d.len() >= 32 && d.chars().filter(|c| *c == '-').count() >= 4 && d.chars().all(|c| c.is_ascii_hexdigit() || c == '-'));
    if looks_internal {
        return "Unnamed effect".into();
    }
    // "SquareBlur" → "Square Blur", "vertical_filp" → "Vertical filp".
    let mut out = String::with_capacity(d.len() + 4);
    let mut prev: Option<char> = None;
    for ch in d.chars() {
        let ch = if ch == '_' { ' ' } else { ch };
        if ch.is_uppercase() && prev.is_some_and(|p| p.is_lowercase()) {
            out.push(' ');
        }
        out.push(ch);
        prev = Some(ch);
    }
    let mut cs = out.chars();
    match cs.next() {
        Some(f) => f.to_uppercase().chain(cs).collect(),
        None => "Unnamed effect".into(),
    }
}

/// The timelines a timeline's clips refer to.
fn nested_refs(t: &Value) -> Vec<i64> {
    let mut out = vec![];
    for tr in list(t, "trackInfos") {
        for c in list(tr, "clipList") {
            if matches!(int(c, "type"), Some(6 | 7 | 16))
                && let Some(id) = int(c, "timelineId")
            {
                out.push(id);
            }
        }
    }
    out
}

/// The clip's effects that are switched on.
fn effects(c: &Value) -> Vec<&Value> {
    list(c, "effectChainList").iter().flat_map(|ch| list(ch, "effectList")).filter(|e| flag(e, "enable") != Some(false)).collect()
}

/// Names of the clip's effects that are on and pass `keep`.
fn effect_names(c: &Value, keep: impl Fn(&str) -> bool) -> Vec<String> {
    let mut names: Vec<String> = effects(c)
        .into_iter()
        .filter(|e| keep(text(e, "id").unwrap_or_default()))
        .map(|e| effect_name(text(e, "display").unwrap_or_default(), text(e, "id").unwrap_or_default()))
        .collect();
    if names.is_empty() {
        names.push("Unnamed effect".into());
    }
    let mut seen = HashSet::new();
    names.retain(|n| seen.insert(n.clone()));
    names
}

/// Whether Filmora's colour panel effect changes anything: its sliders (`u_…`, `exposure`,
/// `amount`, `value`, the per-colour hue / saturation / brightness) are 0 and it names no LUT when
/// untouched (every clip carries one).
fn colour_changed(e: &Value) -> bool {
    list(e, "paramList").iter().any(|p| {
        let name = text(p, "name").unwrap_or_default();
        let v = p.get("fxParam").and_then(|f| f.get("unValue"));
        if name == "lut3dPath" {
            return v.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
        }
        let slider = name.starts_with("u_")
            || matches!(name, "exposure" | "amount" | "value")
            || name.ends_with("_hueVal")
            || name.ends_with("_satVal")
            || name.ends_with("_brightnessVal");
        slider && v.and_then(Value::as_f64).is_some_and(|x| x.abs() > 1e-6)
    })
}

/// A number parameter of an effect.
fn param(e: &Value, name: &str) -> Option<f64> {
    let p = list(e, "paramList").iter().find(|p| text(p, "name") == Some(name))?;
    num(p.get("fxParam")?, "unValue")
}
