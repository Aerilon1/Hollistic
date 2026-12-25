//! File ▸ Import ▸ Filmora Project…: a Wondershare Filmora project (`.wfp`, Filmora 9 or newer, read by
//! `effectcraft-filmora`) becomes a new, untitled project whose master sequence is an Edit-view
//! sequence with the project's tracks and clips.
//!
//! - Media found on this computer is probed and imported; media that isn't there becomes missing
//!   (offline) footage with the size and length the project recorded, so its clips keep their
//!   places and can be relinked (File ▸ Find Missing Footage…).
//! - Compound clips and nested timelines become nested sequences (precomps that are sequences).
//! - Effect clips (Filmora's adjustment layers) become adjustment clips on their track
//!   (`clip.addAdjustment`'s kind: an adjustment layer with clip metadata on a video lane), with
//!   their timing, fades, opacity, blend mode, position and crop; their effects are reported.
//! - Clips are built as the Edit view's own commands build them: `build::layer` layers with
//!   [`ClipMeta`] lanes, a video clip and its sound clip of the same file and timing joined into
//!   one clip, transitions and fades as clip metadata baked by the sequence sync.
//! - Speed (constant; ramps play at their average), reverse, opacity, position / scale /
//!   rotation, flips, crop (a rectangle mask, framed like Filmora's crop), clip volume, mute and
//!   fades carry over; titles keep their text, font, size, colours and outline (placement is
//!   approximate). Everything else is listed in the report shown after the import.

use std::collections::HashMap;

use effectcraft_color::Label;
use effectcraft_filmora as fm;
use effectcraft_keyframe::{Justify, ShapePath, TextDoc, Value as KV};
use effectcraft_project::edit_sequence::{self as es, ClipMeta, EditLayout, Fade, FadeCurve, Track, Transition, TransitionKind};
use effectcraft_project::{AlphaMode, Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, MaskMode, Node, Project, Solid, build};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, str_p};
use crate::{EngineError, Result, Session, cmd};

const C: &str = "file.importFilmora";

/// The largest `.wfp` read (real ones are a few megabytes; media is never inside).
const MAX_FILE: u64 = 1024 * 1024 * 1024;

/// Filmora time (100 ns) → ticks.
fn tick(t: i64) -> Tick {
    let t = i128::from(t.clamp(0, fm::MAX_TIME));
    Tick(i64::try_from(t * i128::from(effectcraft_time::TICKS_PER_SECOND) / i128::from(fm::UNITS_PER_SECOND)).unwrap_or(i64::MAX / 4))
}

fn rate(r: fm::Rate) -> FrameRate {
    effectcraft_project::limits::frame_rate(FrameRate::new(i64::from(r.num), i64::from(r.den.max(1))), FrameRate::FPS_30)
}

/// What [`build`] made.
struct Built {
    project: Project,
    master: ItemId,
    /// Paths of the media not found, as Filmora stored them.
    missing: Vec<String>,
    /// More things not carried over (found while building).
    report: fm::Report,
    clips: usize,
}

/// A placeholder for media that isn't on this computer, from what the project recorded.
fn placeholder(m: &fm::Media, longest_use: Tick) -> Footage {
    let kind = if m.still {
        FootageKind::Still
    } else if !m.has_video {
        FootageKind::Audio
    } else {
        FootageKind::Video
    };
    let (w, h) = if m.width > 0 && m.height > 0 { (m.width, m.height) } else { (1920, 1080) };
    // At least as long as its clips need (Filmora's recorded length can fall short of them).
    let duration = if m.duration > 0 { tick(m.duration).max(longest_use) } else { longest_use };
    Footage {
        path: m.path.clone(),
        kind,
        width: if kind == FootageKind::Audio { 0 } else { w },
        height: if kind == FootageKind::Audio { 0 } else { h },
        pixel_aspect: 1.0,
        frame_rate: m.frame_rate.map(rate).unwrap_or(FrameRate::FPS_30),
        duration,
        has_video: kind != FootageKind::Audio,
        has_audio: m.has_audio || kind == FootageKind::Audio,
        alpha: AlphaMode::Ignore,
        missing: true,
        // Marks the details above as hearsay: relinking checks them loosely and takes the real
        // file's own (`file.relinkFootage`).
        codec: super::relink::GUESSED_CODEC.into(),
        ..Default::default()
    }
}

/// The source length each media file's clips reach (for placeholders without a recorded length).
fn longest_uses(p: &fm::Project) -> HashMap<usize, Tick> {
    let mut out: HashMap<usize, Tick> = HashMap::new();
    for c in p.timelines.iter().flat_map(|t| t.video_tracks.iter().chain(&t.audio_tracks)).flat_map(|t| &t.clips) {
        if let fm::Content::Media(m) = c.content {
            let e = out.entry(m).or_insert(Tick::ZERO);
            *e = (*e).max(tick(c.source_out));
        }
    }
    out
}

fn colour(c: [f32; 4]) -> [f32; 4] {
    c.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 })
}

/// Build the project. `found[i]` is media `i` probed (None: missing).
fn build_project(p: &fm::Project, found: Vec<Option<Footage>>, name: &str) -> Built {
    let mut proj = Project::default();
    proj.settings.audio_sample_rate = p.sample_rate.clamp(8_000, 192_000);
    let mut report = fm::Report::default();
    let mut missing = vec![];
    // Media.
    let media_folder = (!p.media.is_empty()).then(|| proj.add_item("Media", Label::None, None, ItemKind::Folder));
    let uses = longest_uses(p);
    let mut media_items: Vec<ItemId> = Vec::with_capacity(p.media.len());
    for (i, (m, f)) in p.media.iter().zip(found.into_iter().chain(std::iter::repeat(None))).enumerate() {
        let f = match f {
            Some(f) => {
                // The file on this computer is shorter than the project's clips of it need
                // (replaced by another file since?): their ends would show nothing.
                let need = uses.get(&i).copied().unwrap_or(Tick::ZERO);
                if f.kind != FootageKind::Still && need > f.duration + Tick::from_seconds_f64(0.5) {
                    report.add(format!("“{}” is shorter than its clips need ({:.1} s short): their ends show nothing", m.name, (need - f.duration).seconds()));
                }
                f
            }
            None => {
                missing.push(m.path.clone());
                placeholder(m, uses.get(&i).copied().unwrap_or(Tick::ZERO))
            }
        };
        let label = match f.kind {
            FootageKind::Still | FootageKind::Sequence => Label::Lavender,
            FootageKind::Audio => Label::SeaFoam,
            _ => Label::Aqua,
        };
        media_items.push(proj.add_item(&m.name, label, media_folder, ItemKind::Footage(f)));
    }
    // Sequences: every timeline's comp first (nested ones are sources of the others' clips).
    let nested_folder = (p.timelines.len() > 1).then(|| proj.add_item("Nested Sequences", Label::None, None, ItemKind::Folder));
    let mut comps: Vec<(ItemId, Comp)> = vec![];
    for (k, t) in p.timelines.iter().enumerate() {
        let fr = rate(t.frame_rate);
        let dur = fr.snap_nearest(tick(t.duration)).max(fr.frame_duration());
        let mut c = Comp::new(t.width.clamp(16, 16_384), t.height.clamp(16, 16_384), fr, dur);
        c.edit = Some(EditLayout::default());
        let (title, folder) = if k == p.main { (name.to_string(), None) } else { (t.name.clone(), nested_folder) };
        let id = proj.add_item(&title, Label::Sandstone, folder, ItemKind::Comp(std::sync::Arc::new(c.clone())));
        comps.push((id, c));
    }
    let master = comps.get(p.main).map(|(id, _)| *id).unwrap_or(ItemId(0));
    proj.settings.master = Some(master);
    let mut clips = 0usize;
    for (k, t) in p.timelines.iter().enumerate() {
        let Some((cid, mut comp)) = comps.get(k).cloned() else { continue };
        let mut b = Builder { proj: &mut proj, media: &media_items, comps: &comps, report: &mut report };
        clips += b.fill(&mut comp, t);
        if let Some(c) = proj.comp_mut(cid) {
            *c = comp;
        }
    }
    proj.fix_next_id();
    Built { project: proj, master, missing, report, clips }
}

struct Builder<'a> {
    proj: &'a mut Project,
    media: &'a [ItemId],
    comps: &'a [(ItemId, Comp)],
    report: &'a mut fm::Report,
}

/// One clip's layer and where it goes.
struct Placed {
    layer: Layer,
    audio: bool,
    lane: u16,
    /// Its place on the sequence before transitions lengthened it (or its neighbour): a picture
    /// and its sound are paired by this, as Filmora stored them.
    span: (Tick, Tick),
}

impl Builder<'_> {
    /// Fill sequence `comp` with timeline `t`'s clips; returns how many clips were placed.
    fn fill(&mut self, comp: &mut Comp, t: &fm::Timeline) -> usize {
        let mut placed: Vec<Placed> = vec![];
        let mut layout = EditLayout {
            video_tracks: t.video_tracks.iter().enumerate().map(|(i, tr)| track(tr, &format!("V{}", i + 1))).collect(),
            audio_tracks: t.audio_tracks.iter().enumerate().map(|(i, tr)| track(tr, &format!("A{}", i + 1))).collect(),
            ..EditLayout::default()
        };
        if layout.video_tracks.is_empty() {
            layout.video_tracks.push(Track::new("V1"));
        }
        if layout.audio_tracks.is_empty() {
            layout.audio_tracks.push(Track::new("A1"));
        }
        for (audio, tracks) in [(false, &t.video_tracks), (true, &t.audio_tracks)] {
            for (lane, tr) in tracks.iter().enumerate() {
                let lane = u16::try_from(lane).unwrap_or(u16::MAX);
                let mut prev: Option<usize> = None;
                for c in &tr.clips {
                    if let Some((l, span)) = self.clip_layer(comp, c, audio, lane, prev.and_then(|i| placed.get_mut(i)).map(|p| &mut p.layer)) {
                        placed.push(Placed { layer: l, audio, lane, span });
                        prev = Some(placed.len() - 1);
                    }
                }
            }
        }
        let n = placed.len();
        merge_pairs(&mut placed, self.proj);
        drop_empty_tracks(&mut layout, &mut placed);
        let end = placed.iter().map(|p| p.layer.out_point).max().unwrap_or(Tick::ZERO);
        comp.duration = comp.frame_rate.snap_nearest(end.max(comp.duration)).max(comp.frame_duration());
        comp.work_area = (Tick::ZERO, comp.duration);
        // Top of the stack first; `normalise` sorts the clips by lane.
        comp.layers = placed.into_iter().rev().map(|p| p.layer).collect();
        comp.edit = Some(layout);
        es::normalise(comp);
        es::sync_comp(comp);
        n
    }

    /// How far past its out point layer `l` has footage to show (unlimited for stills, text and
    /// solids; none when it plays backwards).
    fn tail_room(&self, l: &Layer, fr: FrameRate) -> Tick {
        let len = match &l.source {
            LayerSource::Footage { item } => match self.proj.item(*item).map(|i| &i.kind) {
                Some(ItemKind::Footage(f)) if f.kind != FootageKind::Still => f.duration,
                _ => return Tick::MAX,
            },
            LayerSource::Comp { item } => match self.comps.iter().find(|(id, _)| id == item) {
                Some((_, c)) => c.duration,
                None => return Tick::ZERO,
            },
            _ => return Tick::MAX,
        };
        if l.stretch <= 0.0 || !l.stretch.is_finite() {
            return Tick::ZERO;
        }
        let used = l.layer_time(l.out_point);
        let rest = Tick((((len - used).0.max(0)) as f64 * l.stretch / 100.0).floor() as i64);
        fr.snap(rest)
    }

    /// The layer of clip `c`, and its place on the sequence before transitions change it.
    fn clip_layer(&mut self, comp: &Comp, c: &fm::Clip, audio: bool, lane: u16, prev: Option<&mut Layer>) -> Option<(Layer, (Tick, Tick))> {
        let fr = comp.frame_rate;
        // `src_rate`: the frame rate of a movie's own frames.
        let (source, size, name, has_audio, timed, src_rate) = match &c.content {
            fm::Content::Media(i) => {
                let item = *self.media.get(*i)?;
                let (size, name, has_audio, still, src_rate) = match self.proj.item(item).map(|it| (&it.kind, it.name.clone())) {
                    Some((ItemKind::Footage(f), n)) => {
                        ((f.width, f.height), n, f.has_audio, f.kind == FootageKind::Still, (f.kind == FootageKind::Video).then_some(f.frame_rate))
                    }
                    _ => ((comp.width, comp.height), String::new(), false, false, None),
                };
                if audio && !has_audio {
                    // Picture-only media on an audio track has nothing to play.
                    self.report.add("Clips on audio tracks whose file has no sound (left out)");
                    return None;
                }
                (LayerSource::Footage { item }, size, name, has_audio, !still, src_rate)
            }
            fm::Content::Title(t) => (LayerSource::Text, (comp.width, comp.height), fm_title_name(t), false, false, None),
            fm::Content::Nested(k) => {
                let (item, nc) = self.comps.get(*k)?;
                let name = self.proj.item(*item).map(|i| i.name.clone()).unwrap_or_default();
                (LayerSource::Comp { item: *item }, (nc.width, nc.height), name, true, true, None)
            }
            // Hollistic: an adjustment layer, as `layer.newAdjustment` makes one (a comp-sized
            // white solid with the adjustment switch), on its video track.
            fm::Content::Adjustment(n) => {
                if audio {
                    self.report.add("Effect clips on audio tracks (left out)");
                    return None;
                }
                let folder = self.proj.folder_named("Solids").unwrap_or_else(|| self.proj.add_item("Solids", Label::Yellow, None, ItemKind::Folder));
                let solid = Solid { color: [1.0, 1.0, 1.0], width: comp.width, height: comp.height, pixel_aspect: comp.pixel_aspect };
                let item = self.proj.add_item(n, Label::Red, Some(folder), ItemKind::Solid(solid));
                (LayerSource::Solid { item }, (comp.width, comp.height), n.clone(), false, false, None)
            }
        };
        let adjustment = matches!(c.content, fm::Content::Adjustment(_));
        let mut l = build::layer(self.proj, comp, if name.is_empty() { "Clip" } else { &name }, source, size, None);
        l.name = if name.is_empty() { "Clip".into() } else { name };
        if adjustment {
            l.switches.adjustment = true;
            l.label = Label::Purple;
        }
        // ---- timing (whole frames on the sequence)
        let start = fr.snap_nearest(tick(c.start)).max(Tick::ZERO);
        let end = fr.snap_nearest(tick(c.end)).max(start + fr.frame_duration());
        let dur = end - start;
        let speed = if c.speed.is_finite() && c.speed > 0.0 { c.speed } else { 1.0 };
        let reverse = c.reverse && timed;
        let src_in = tick(c.source_in);
        if timed {
            let span = Tick((dur.0 as f64 * speed).round() as i64);
            l.stretch = if reverse { -100.0 / speed } else { 100.0 / speed };
            // Filmora shows the source frame nearest a time; Hollistic the frame that time falls
            // in. Half a source frame later in the source makes them agree: a 23.976 fps file on a
            // 24 fps sequence otherwise showed the frame before Filmora's from its second frame on.
            let half = if reverse { Tick::ZERO } else { src_rate.map_or(Tick::ZERO, |r| Tick(r.frame_duration().0 / 2)) };
            let src = src_in + half;
            l.start_time =
                if reverse { start + Tick(((src_in + span).0 as f64 / speed).round() as i64) } else { start - Tick((src.0 as f64 / speed).round() as i64) };
        } else {
            l.start_time = start;
        }
        l.in_point = start;
        l.out_point = end;
        // ---- picture
        if audio {
            l.switches.video = false;
        } else {
            if has_audio {
                // The sound is its own clip on an audio track (joined below when it matches).
                l.switches.audio = false;
            }
            self.picture(&mut l, c, comp, size);
        }
        // ---- sound
        if audio {
            if let Some(levels) = l.props.prop_mut(es::LEVELS) {
                let db = c.volume_db.max(es::SILENT_DB);
                levels.value = KV::Vec2([db, db]);
            }
            if c.mute {
                l.switches.audio = false;
            }
        }
        // ---- edit metadata: lanes, fades, the transition from the clip before
        let fade = |len: i64| (len > 0).then(|| Fade { len: tick(len).min(dur), curve: FadeCurve::Linear, video: !audio, audio });
        let mut meta = ClipMeta { fade_in: fade(c.fade_in), fade_out: fade(c.fade_out), ..ClipMeta::default() };
        meta.set_lane(audio, Some(lane));
        if let (Some(t), Some(prev)) = (c.transition_in, prev) {
            // The Edit view's transitions are overlaps: a cross dissolve centred on the cut, the
            // previous clip running on past it and this one starting before it, as far as their
            // spare footage allows (the rest moves to the other side, or the dissolve shortens).
            let want = fr.snap_nearest(tick(t.length));
            let unlimited = Tick::MAX;
            // This clip's footage before its in point; the previous clip's after its out point.
            let mut b_room = if reverse {
                Tick::ZERO
            } else if timed {
                fr.snap(Tick((src_in.0 as f64 / speed).floor() as i64))
            } else {
                unlimited
            };
            b_room = b_room.min(prev.out_point - prev.in_point - fr.frame_duration());
            let a_room = self.tail_room(prev, fr).min(dur - fr.frame_duration());
            let half = fr.snap(Tick(want.0 / 2));
            let mut after = half.min(a_room).max(Tick::ZERO);
            let before = (want - after).min(b_room).max(Tick::ZERO);
            after = (want - before).min(a_room).max(Tick::ZERO);
            let len = before + after;
            if len >= fr.frame_duration() && (prev.out_point - start).0.abs() <= fr.frame_duration().0 {
                l.in_point = start - before;
                prev.out_point = start + after;
                let (kind, colour) = match t.kind {
                    fm::TransitionKind::Dissolve => (TransitionKind::Dissolve, None),
                    fm::TransitionKind::DipToBlack => (TransitionKind::DipToColour, Some([0.0; 3])),
                };
                meta.transition_in = Some(Transition { kind, colour, curve: FadeCurve::Linear, cut: Some(before), ..Transition::default() });
                if len < want {
                    self.report.add("Transitions shortened to the footage available");
                }
            } else {
                self.report.add("Transitions without spare footage (now cuts)");
            }
        }
        l.clip = Some(meta);
        Some((l, (start, end)))
    }

    /// Opacity, position, scale, rotation, flips and crop of a picture; a title's text.
    fn picture(&mut self, l: &mut Layer, c: &fm::Clip, comp: &Comp, size: (u32, u32)) {
        let (cw, ch) = (f64::from(comp.width), f64::from(comp.height));
        let t = c.transform;
        let finite = |v: f64, d: f64| if v.is_finite() { v } else { d };
        if let fm::Content::Title(title) = &c.content {
            let k = ch / title.view_height.max(1.0);
            let size = finite(title.size * k, 72.0).clamp(1.0, 5000.0);
            let lines = title.text.lines().count().max(1);
            let doc = TextDoc {
                text: title.text.clone(),
                font: if title.font.is_empty() { TextDoc::default().font } else { title.font.clone() },
                size,
                fill: colour(title.color),
                stroke: title.stroke.map(|s| colour(s.0)).unwrap_or([0.0, 0.0, 0.0, 1.0]),
                stroke_width: title.stroke.map(|s| finite(s.1 * k, 0.0).clamp(0.0, 500.0)).unwrap_or(0.0),
                apply_stroke: title.stroke.is_some(),
                faux_bold: title.bold,
                faux_italic: title.italic,
                // One line looks the same however it is aligned in its box: centred, it sits
                // where Filmora centres the box.
                justify: match title.align {
                    _ if lines == 1 => Justify::Center,
                    fm::Align::Left => Justify::Left,
                    fm::Align::Center => Justify::Center,
                    fm::Align::Right => Justify::Right,
                },
                ..TextDoc::default()
            };
            if let Some(pr) = l.props.prop_mut("text/sourceText") {
                pr.value = KV::Text(Box::new(doc));
            }
            // Where the text box's centre is. Filmora 13+ stores it twice, as the clip's Position
            // and as the title's own PosX / PosY (the same values): adding the two put the text
            // below the frame. The clip's position wins when it was moved.
            let moved = (t.x - 0.5).abs() > 1e-9 || (t.y - 0.5).abs() > 1e-9;
            let (px, py) = if moved { (t.x, t.y) } else { title.position.unwrap_or((t.x, t.y)) };
            set(l, "transform/position", KV::Vec3([finite(px * cw, cw / 2.0), finite(py * ch, ch / 2.0), 0.0]));
            // Point text hangs from its first baseline: anchor the block's middle (cap height
            // about 0.7 em, lines 1.2 em apart) so the position is the text's centre.
            let middle = ((lines - 1) as f64 * 1.2 * size - 0.7 * size) / 2.0;
            set(l, "transform/anchor", KV::Vec3([0.0, finite(middle, 0.0), 0.0]));
            // A title clip's own Scale is the size of its text box (a Filmora 16 sample stores
            // 126 % × 18 % for an unscaled title), not a zoom: the font size carries the size.
        } else {
            let (sw, sh) = (f64::from(size.0.max(1)), f64::from(size.1.max(1)));
            // Filmora's 100 % fits the (cropped) picture into the frame.
            let (vw, vh) = match c.crop {
                Some(cr) => (sw * cr.width, sh * cr.height),
                None => (sw, sh),
            };
            let fit = (cw / vw.max(1.0)).min(ch / vh.max(1.0));
            let fit = if fit.is_finite() && fit > 0.0 { fit } else { 1.0 };
            let (fx, fy) = (if c.flip_h { -1.0 } else { 1.0 }, if c.flip_v { -1.0 } else { 1.0 });
            let sx = finite(fit * t.scale_x * fx, 100.0).clamp(-1e6, 1e6);
            let sy = finite(fit * t.scale_y * fy, 100.0).clamp(-1e6, 1e6);
            set(l, "transform/scale", KV::Vec3([sx, sy, 100.0]));
            set(l, "transform/position", KV::Vec3([finite(t.x * cw, cw / 2.0), finite(t.y * ch, ch / 2.0), 0.0]));
            if let Some(cr) = c.crop {
                let (x0, y0) = (cr.x * sw, cr.y * sh);
                set(l, "transform/anchor", KV::Vec3([x0 + vw / 2.0, y0 + vh / 2.0, 0.0]));
                let mut ids = build::Ids(&mut self.proj.next_id);
                let mask = build::mask(&mut ids, "Crop", ShapePath::rect([x0 + vw / 2.0, y0 + vh / 2.0], vw, vh), MaskMode::Add, build::MASK_COLORS[0]);
                if let Some(g) = l.props.group_mut("masks") {
                    g.children.push(Node::Group(mask));
                }
            }
        }
        set(l, "transform/rotation", KV::Scalar(finite(t.rotation, 0.0)));
        set(l, "transform/opacity", KV::Scalar(finite(c.opacity, 100.0).clamp(0.0, 100.0)));
        if let Some(b) = &c.blend {
            match effectcraft_color::BlendMode::from_name(b) {
                Some(m) => l.blend_mode = m,
                None => self.report.add(format!("Blend mode “{b}” (shown as Normal)")),
            }
        }
    }
}

fn set(l: &mut Layer, path: &str, v: KV) {
    if let Some(p) = l.props.prop_mut(path) {
        p.value = v;
    }
}

fn track(t: &fm::Track, name: &str) -> Track {
    let mut out = Track::new(name);
    out.off = t.off;
    out.locked = t.locked;
    out
}

/// A title's layer name: its first line.
fn fm_title_name(t: &fm::Title) -> String {
    t.text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("Title").chars().take(40).collect()
}

/// A video-track clip and an audio-track clip of the same source and timing (as Filmora stored
/// them) become one clip with both bars (as a file dropped on the timeline is). When they can't
/// be one clip (a transition lengthened the picture but not the sound, or their fades differ),
/// they stay two clips linked to each other, so they still move, trim and delete together.
fn merge_pairs(placed: &mut Vec<Placed>, proj: &mut Project) {
    let key = |p: &Placed| (format!("{:?}", p.layer.source), p.span, p.layer.start_time, p.layer.stretch.to_bits());
    let mut videos: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, p) in placed.iter().enumerate() {
        if !p.audio {
            videos.entry(key(p)).or_default().push(i);
        }
    }
    let mut drop: std::collections::HashSet<usize> = Default::default();
    let mut used: std::collections::HashSet<usize> = Default::default();
    for ai in 0..placed.len() {
        let Some(a) = placed.get(ai).filter(|p| p.audio) else { continue };
        let Some(vi) = videos.get(&key(a)).and_then(|v| v.iter().copied().find(|v| !used.contains(v))) else { continue };
        let (Some(am), Some(vm)) = (a.layer.clip.clone(), placed.get(vi).and_then(|v| v.layer.clip.clone())) else { continue };
        used.insert(vi);
        // Fades of one length (or on one side only), the same transition and the same span now.
        let joined = |v: Option<Fade>, a: Option<Fade>| match (v, a) {
            (Some(v), Some(a)) if v.len == a.len => Some(Some(Fade { audio: true, video: true, ..v })),
            (Some(_), Some(_)) => None,
            (x, y) => Some(x.or(y)),
        };
        let same_span = placed.get(vi).is_some_and(|v| (v.layer.in_point, v.layer.out_point) == (a.layer.in_point, a.layer.out_point));
        let (fi, fo) = match (joined(vm.fade_in, am.fade_in), joined(vm.fade_out, am.fade_out)) {
            (Some(fi), Some(fo)) if vm.transition_in == am.transition_in && same_span => (fi, fo),
            _ => {
                link(placed, vi, ai, proj);
                continue;
            }
        };
        let Some(a) = placed.get(ai) else { continue };
        let (lane, sound_on, levels) = (a.lane, a.layer.switches.audio, a.layer.props.prop(es::LEVELS).map(|p| p.value.clone()));
        let Some(v) = placed.get_mut(vi) else { continue };
        v.layer.switches.audio = sound_on;
        if let (Some(dst), Some(val)) = (v.layer.props.prop_mut(es::LEVELS), levels) {
            dst.value = val;
        }
        if let Some(m) = v.layer.clip.as_mut() {
            m.audio = Some(lane);
            m.fade_in = fi;
            m.fade_out = fo;
        }
        drop.insert(ai);
    }
    let mut i = 0usize;
    placed.retain(|_| {
        let keep = !drop.contains(&i);
        i += 1;
        keep
    });
}

/// Link two placed clips (a picture and its sound kept apart).
fn link(placed: &mut [Placed], a: usize, b: usize, proj: &mut Project) {
    let id = es::new_link(proj);
    for i in [a, b] {
        if let Some(m) = placed.get_mut(i).and_then(|p| p.layer.clip.as_mut()) {
            m.link = Some(id);
        }
    }
}

/// Remove the tracks no clip ended up on (Filmora pairs an audio track with every video track,
/// mostly empty; a video clip's sound joined to its picture leaves its audio track empty too),
/// keeping one video and one audio track; the rest are renumbered.
fn drop_empty_tracks(layout: &mut EditLayout, placed: &mut [Placed]) {
    let used = |audio: bool| -> std::collections::BTreeSet<u16> {
        placed.iter().filter_map(|p| p.layer.clip.as_ref().and_then(|m| if audio { m.audio } else { m.video })).collect()
    };
    let used = [used(false), used(true)];
    for (audio, keep) in [false, true].into_iter().zip(used) {
        let tracks = if audio { &mut layout.audio_tracks } else { &mut layout.video_tracks };
        let old = std::mem::take(tracks);
        let mut map: HashMap<u16, u16> = HashMap::new();
        for (i, t) in old.into_iter().enumerate() {
            let Ok(i) = u16::try_from(i) else { break };
            if keep.contains(&i) {
                map.insert(i, u16::try_from(tracks.len()).unwrap_or(u16::MAX));
                tracks.push(t);
            }
        }
        if tracks.is_empty() {
            tracks.push(Track::new(if audio { "A1" } else { "V1" }));
        }
        for (k, t) in tracks.iter_mut().enumerate() {
            t.name = format!("{}{}", if audio { "A" } else { "V" }, k + 1);
        }
        for p in placed.iter_mut() {
            if let Some(m) = p.layer.clip.as_mut() {
                let lane = if audio { &mut m.audio } else { &mut m.video };
                if let Some(l) = lane.as_mut() {
                    *l = map.get(l).copied().unwrap_or(0);
                }
            }
            if p.audio == audio {
                p.lane = map.get(&p.lane).copied().unwrap_or(0);
            }
        }
    }
}

/// The report shown after the import (None when everything came across).
fn report_text(file: &str, built: &Built, read: &fm::Report) -> Option<String> {
    let mut all = read.clone();
    for (k, n) in built.report.entries() {
        all.add_n(k, n);
    }
    if all.is_empty() && built.missing.is_empty() {
        return None;
    }
    let mut t = format!("{file} was brought in from Filmora.\n");
    if !built.missing.is_empty() {
        t.push_str(&format!("\nMedia not found on this computer ({}), placed as offline clips you can relink:\n", built.missing.len()));
        for m in built.missing.iter().take(50) {
            t.push_str(&format!("  • {m}\n"));
        }
        if built.missing.len() > 50 {
            t.push_str(&format!("  … and {} more\n", built.missing.len() - 50));
        }
    }
    if !all.is_empty() {
        t.push_str("\nNot carried over, or only approximately (how many times):\n");
        for line in all.lines() {
            t.push_str(&format!("  • {line}\n"));
        }
    }
    Some(t)
}

fn import_filmora(s: &mut Session, p: &Value) -> Result<Value> {
    let path = str_p(p, "path").ok_or_else(|| bad(C, "missing `path` (.wfp)"))?.to_string();
    let bytes = s.services.read_file(&path).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    if bytes.len() as u64 > MAX_FILE {
        return Err(bad(C, format!("{path} is too large for a Filmora project")));
    }
    let fp = fm::read(&bytes).map_err(|e| EngineError::Other(e.to_string()))?;
    drop(bytes);
    // Probe the media that is on this computer (absolute paths only: a relative one is Filmora's
    // own stock media, and would be looked up in the wrong folder).
    let dir = super::relink_moved::project_dir(&path);
    let found: Vec<Option<Footage>> = fp
        .media
        .iter()
        .map(|m| {
            let abs = std::path::Path::new(&m.path).is_absolute() || m.path.as_bytes().get(1) == Some(&b':');
            // Only files on this computer (or on the share the .wfp is on) are looked for: asking
            // for `\\server\share\...` contacts that server and hands it the user's sign-in, and
            // freezes the window while it doesn't answer.
            let local = crate::doc_path::resolve(&m.path, Some(&path)).ok().filter(|_| abs)?;
            // (Probed under the project's own spelling, which its footage keeps.)
            if s.services.exists(local.to_str()?) {
                return s.probe_footage(&m.path).ok();
            }
            // Moved with the .wfp (another drive letter or folder): the same place beside it.
            super::relink_moved::moved_candidates(dir.as_deref()?, &m.path)
                .into_iter()
                .filter(|c| crate::doc_path::resolve(c, Some(&path)).is_ok() && s.services.exists(c))
                .find_map(|c| s.probe_footage(&c).ok())
        })
        .collect();
    let file = std::path::Path::new(&path);
    let stem = file.file_stem().map(|n| n.to_string_lossy().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| "Filmora Project".into());
    let file_name = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| stem.clone());
    let built = build_project(&fp, found, &stem);
    let text = report_text(&file_name, &built, &fp.report);
    let lines: Vec<String> = {
        let mut all = fp.report.clone();
        for (k, n) in built.report.entries() {
            all.add_n(k, n);
        }
        all.lines()
    };
    let (master, clips, missing) = (built.master, built.clips, built.missing.clone());
    let sequences = fp.timelines.len();
    s.replace_project(built.project, None);
    // The later footage checks and relinks follow the same rule for these paths.
    s.stored_paths.add(&s.project, Some(&path));
    s.update_sentinel();
    // Untitled and modified: closing it asks to save, and Save never writes over the .wfp.
    s.mark_unsaved();
    s.open_comp(master);
    s.toast(match missing.len() {
        0 => format!("Opened {file_name} from Filmora"),
        n => format!("Opened {file_name} from Filmora ({n} missing file{})", if n == 1 { "" } else { "s" }),
    });
    if let Some(text) = text {
        s.events.push(crate::Event::Frontend { command: "app.showReport".into(), params: json!({"title": "Filmora Project", "text": text}) });
    }
    Ok(json!({
        "path": path,
        "comp": master.0,
        "sequences": sequences,
        "clips": clips,
        "missingMedia": missing,
        "report": lines,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "file.importFilmora",
        "Import Filmora Project...",
        ["File"],
        None,
        "{path (.wfp, from Filmora 9 or newer)} — opens it as a new, untitled project whose master sequence holds its timeline; returns {comp, sequences, clips, missingMedia, report}",
        always,
        import_filmora
    )]
}

#[cfg(test)]
mod tests;
