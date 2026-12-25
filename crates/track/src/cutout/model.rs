//! [`CutoutData`]: Remove Background's objects, anchors and span.
//!
//! Frames are **source frames** of the layer (the depth library's `SourceFrame::index`) and
//! coordinates are **source pixels**, so moving, trimming or retiming the layer keeps every
//! prompt on the picture it was made on. Each anchor belongs to one object; an object's
//! [`Segment`]s are the anchor frames themselves and the stretches between neighbouring anchors
//! (before the first and after the last too). A mask is keyed by its segment's bounding anchors
//! ([`CutoutData::segment_key`]), so a correction on one anchor invalidates only the segments it
//! bounds.

use serde::{Deserialize, Serialize};

/// The data format's version (written on every save).
pub const VERSION: u32 = 1;

/// One object being cut out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Object {
    pub id: u32,
    pub name: String,
    /// The overlay colour (sRGB).
    pub colour: [u8; 3],
    pub visible: bool,
}

impl Default for Object {
    fn default() -> Object {
        Object { id: 0, name: String::new(), colour: [255, 64, 64], visible: true }
    }
}

/// A point prompt (source pixels): `positive` adds, otherwise removes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Prompt {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// A brush stroke prompt (source pixels): a polyline swept by a disc of `radius`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Stroke {
    pub positive: bool,
    pub radius: f32,
    pub points: Vec<[f32; 2]>,
}

/// The prompts of one object on one source frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Anchor {
    pub frame: i64,
    pub object: u32,
    pub points: Vec<Prompt>,
    /// Boxes `[x0, y0, x1, y1]` (source pixels).
    pub boxes: Vec<[f32; 4]>,
    pub strokes: Vec<Stroke>,
    /// A correction's base ([`encode_base`]): the mask the frame showed when the
    /// correction made it an anchor, what its decodes start from without their own last logits.
    /// With the anchor (the project), so a restart without the disk cache, a purge or a moved
    /// source can't lose it. Not a prompt: no mask key folds it. Hollistic: a refine (a point,
    /// stroke or fixed paint added to an anchor) replaces it with the logits the anchor's earlier
    /// prompts made, SAM's mask prompt for the refine: the anchor's decode depends on it, so it
    /// travels with the anchor too.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

/// The side of a correction base's plane (SAM's mask prompt).
const BASE_SIDE: usize = 256;
/// A base's probability levels: letters, so a run's count can follow in digits.
const BASE_LEVELS: &[u8; 52] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// A `256 × 256` mask prompt (logits) as an anchor's [`Anchor::base`]: each cell's
/// probability at one of 52 levels, run-length coded as text (a few KB for one object).
pub fn encode_base(logits: &[f32]) -> String {
    let top = BASE_LEVELS.len() - 1;
    let level = |l: f32| ((1.0 / (1.0 + (-l).exp()) * top as f32).round().max(0.0) as usize).min(top);
    let mut out = String::new();
    let mut run: Option<(usize, usize)> = None;
    let mut flush = |r: (usize, usize)| {
        out.push(char::from(BASE_LEVELS.get(r.0).copied().unwrap_or(b'A')));
        if r.1 > 1 {
            out.push_str(&r.1.to_string());
        }
    };
    for v in logits.iter().map(|l| level(*l)) {
        match &mut run {
            Some((l, n)) if *l == v => *n += 1,
            r => {
                if let Some(old) = r.replace((v, 1)) {
                    flush(old);
                }
            }
        }
    }
    if let Some(r) = run {
        flush(r);
    }
    out
}

/// [`encode_base`] back to logits (`None`: damaged or not a full plane).
pub fn decode_base(text: &str) -> Option<Vec<f32>> {
    let (cells, top) = (BASE_SIDE * BASE_SIDE, (BASE_LEVELS.len() - 1) as f32);
    let mut out = Vec::with_capacity(cells);
    let mut rest = text;
    while let Some(c) = rest.bytes().next() {
        let level = BASE_LEVELS.iter().position(|l| *l == c)? as f32;
        let digits = rest.get(1..)?;
        let end = digits.find(|d: char| !d.is_ascii_digit()).unwrap_or(digits.len());
        let n = if end == 0 { 1 } else { digits.get(..end)?.parse::<usize>().ok()? };
        if n > cells - out.len() {
            return None;
        }
        let p = (level / top).clamp(1e-4, 1.0 - 1e-4);
        out.extend(std::iter::repeat_n((p / (1.0 - p)).ln(), n));
        rest = digits.get(end..)?;
    }
    (out.len() == cells).then_some(out)
}

impl Anchor {
    /// Whether the anchor prompts nothing.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty() && self.boxes.is_empty() && self.strokes.is_empty()
    }

    /// A hash of the anchor's frame and prompts (what its masks depend on).
    pub fn prompt_hash(&self) -> u64 {
        let mut h = FNV;
        fnv(&mut h, &self.frame.to_le_bytes());
        fnv(&mut h, &self.object.to_le_bytes());
        fnv(&mut h, serde_json::to_string(&(&self.points, &self.boxes, &self.strokes)).unwrap_or_default().as_bytes());
        h
    }
}

/// A painted correction of an object's mask (`super::overrides`).
pub use super::overrides::Override;

/// One Remove Background instance's data (the effect's hidden `data` parameter, JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CutoutData {
    pub version: u32,
    pub objects: Vec<Object>,
    pub anchors: Vec<Anchor>,
    pub overrides: Vec<Override>,
    /// The source frames masks are made for (inclusive); `None`: every frame.
    pub span: Option<[i64; 2]>,
}

impl Default for CutoutData {
    fn default() -> CutoutData {
        CutoutData { version: VERSION, objects: vec![], anchors: vec![], overrides: vec![], span: None }
    }
}

/// A stretch of source frames whose masks of one object come from the same prompts: an anchor
/// frame (`from == to`, both that anchor), or the frames strictly between two neighbouring
/// anchors, or before the first / after the last (`None` on the open side). `from` / `to` are
/// indices into [`CutoutData::anchors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub from: Option<usize>,
    pub to: Option<usize>,
    /// Inclusive source frames (`i64::MIN` / `i64::MAX` on an open side without a span).
    pub frames: [i64; 2],
}

impl Segment {
    pub fn contains(&self, frame: i64) -> bool {
        self.frames[0] <= frame && frame <= self.frames[1]
    }
}

const FNV: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

impl CutoutData {
    /// Parse the effect's parameter (empty or damaged: no data).
    pub fn from_json(s: &str) -> CutoutData {
        if s.trim().is_empty() {
            return CutoutData::default();
        }
        serde_json::from_str(s).unwrap_or_default()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(&CutoutData { version: VERSION, ..self.clone() }).unwrap_or_default()
    }

    pub fn object(&self, id: u32) -> Option<&Object> {
        self.objects.iter().find(|o| o.id == id)
    }

    /// A free object id (one past the largest).
    pub fn next_object_id(&self) -> u32 {
        self.objects.iter().map(|o| o.id).max().map_or(1, |m| m.saturating_add(1))
    }

    /// The anchor of `object` on `frame` (index), if any.
    pub fn anchor_at(&self, object: u32, frame: i64) -> Option<usize> {
        self.anchors.iter().position(|a| a.object == object && a.frame == frame)
    }

    /// Indices of `object`'s anchors, by frame.
    fn anchors_of(&self, object: u32) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.anchors.len()).filter(|i| self.anchors[*i].object == object && !self.anchors[*i].is_empty()).collect();
        v.sort_by_key(|i| self.anchors[*i].frame);
        v.dedup_by_key(|i| self.anchors[*i].frame);
        v
    }

    /// The nearest anchor of `object` to `frame` (ties go to the earlier one).
    pub fn governing_anchor(&self, object: u32, frame: i64) -> Option<&Anchor> {
        let ids = self.anchors_of(object);
        let best = ids.into_iter().min_by_key(|i| {
            let f = self.anchors[*i].frame;
            (f.abs_diff(frame), f > frame)
        })?;
        self.anchors.get(best)
    }

    /// `object`'s segments in frame order (see [`Segment`]); clipped to the span when one is set.
    /// No anchors: none.
    pub fn segments(&self, object: u32) -> Vec<Segment> {
        let ids = self.anchors_of(object);
        let [lo, hi] = self.span.unwrap_or([i64::MIN, i64::MAX]);
        let mut out = vec![];
        let (Some(first), Some(last)) = (ids.first(), ids.last()) else { return out };
        let mut push = |from: Option<usize>, to: Option<usize>, a: i64, b: i64| {
            let (a, b) = (a.max(lo), b.min(hi));
            if a <= b {
                out.push(Segment { from, to, frames: [a, b] });
            }
        };
        push(None, Some(*first), i64::MIN, self.anchors[*first].frame.saturating_sub(1));
        for (k, i) in ids.iter().enumerate() {
            let f = self.anchors[*i].frame;
            push(Some(*i), Some(*i), f, f);
            if let Some(j) = ids.get(k + 1) {
                push(Some(*i), Some(*j), f.saturating_add(1), self.anchors[*j].frame.saturating_sub(1));
            }
        }
        push(Some(*last), None, self.anchors[*last].frame.saturating_add(1), i64::MAX);
        out
    }

    /// The segment of `object` holding `frame` (`None`: no anchors, or outside the span).
    pub fn segment_of(&self, object: u32, frame: i64) -> Option<Segment> {
        self.segments(object).into_iter().find(|s| s.contains(frame))
    }

    /// Add an object (`name`: "Object N" when empty); its id.
    pub fn add_object(&mut self, name: &str) -> u32 {
        let id = self.next_object_id();
        let name = if name.trim().is_empty() { format!("Object {id}") } else { name.to_string() };
        const COLOURS: [[u8; 3]; 6] = [[255, 64, 64], [64, 160, 255], [80, 220, 100], [255, 200, 40], [200, 90, 255], [40, 220, 220]];
        let colour = COLOURS[(id as usize).wrapping_sub(1) % COLOURS.len()];
        self.objects.push(Object { id, name, colour, visible: true });
        id
    }

    /// Remove an object and its anchors and overrides; whether it was there.
    pub fn remove_object(&mut self, id: u32) -> bool {
        let n = self.objects.len();
        self.objects.retain(|o| o.id != id);
        self.anchors.retain(|a| a.object != id);
        self.overrides.retain(|o| o.object != id);
        self.objects.len() != n
    }

    /// The anchor of `object` on `frame`, created empty when missing (index).
    pub fn anchor_mut(&mut self, object: u32, frame: i64) -> &mut Anchor {
        let i = match self.anchor_at(object, frame) {
            Some(i) => i,
            None => {
                self.anchors.push(Anchor { frame, object, ..Default::default() });
                self.anchors.len() - 1
            }
        };
        &mut self.anchors[i]
    }

    /// The key of a segment: its bounding anchors' prompts (so a prompt change on anchor B
    /// changes the keys of the segments B bounds only).
    pub fn segment_key(&self, seg: &Segment) -> u64 {
        let mut h = FNV;
        for side in [seg.from, seg.to] {
            match side.and_then(|i| self.anchors.get(i)) {
                Some(a) => fnv(&mut h, &a.prompt_hash().to_le_bytes()),
                None => fnv(&mut h, &[0xff]),
            }
        }
        h
    }

    // ------------------------------------------------------------ overrides

    /// `object`'s first anchor frame after `frame`.
    pub fn next_anchor_after(&self, object: u32, frame: i64) -> Option<i64> {
        self.anchors_of(object).into_iter().filter_map(|i| self.anchors.get(i)).map(|a| a.frame).filter(|f| *f > frame).min()
    }

    /// Whether override `o` covers source frame `frame` (an `UntilNextAnchor` one stops at its
    /// object's next anchor).
    pub fn override_covers(&self, o: &Override, frame: i64) -> bool {
        o.covers(self.next_anchor_after(o.object, o.frame), frame)
    }

    /// `object`'s overrides covering `frame`, oldest first (the last one wins where they overlap).
    pub fn overrides_at(&self, object: u32, frame: i64) -> Vec<&Override> {
        self.overrides.iter().filter(|o| o.object == object && !o.is_empty() && self.override_covers(o, frame)).collect()
    }

    /// A free override id (one past the largest).
    pub fn next_override_id(&self) -> u32 {
        self.overrides.iter().map(|o| o.id).max().map_or(1, |m| m.saturating_add(1))
    }
}
