//! The pure parts of Edit ▸ Clean Up ▸ Auto Clip… (moved out of
//! `effectcraft-engine`'s `commands/auto_clip.rs`, which keeps the specs, the frame source and
//! the `Session` code and re-exports what callers name): the analysis (a score per frame), the
//! process-wide store of the last analyses, the preview pictures and the picks of the clips a cut
//! splits.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use effectcraft_project::edit_sequence;
use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_raster::Image;
use effectcraft_raster::cuts::{self, CutOpts};
use effectcraft_time::Tick;

/// Long side of the frames analysed (the fast detector reduces them to 96 px, the classifier
/// to 224 × 224).
pub const ANALYSIS_SIDE: f64 = 320.0;
/// Width of the preview pictures.
pub const THUMB_W: u32 = 96;
/// Analyses kept (each comp × target × method).
const KEEP: usize = 6;

/// How cuts are found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Method {
    /// Weight-free ([`effectcraft_raster::cuts`]).
    #[default]
    Fast,
    /// The scene-change classifier in the ML worker.
    Model,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        match s {
            "fast" => Some(Method::Fast),
            "model" | "accurate" | "maxxvit" => Some(Method::Model),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Method::Fast => "fast",
            Method::Model => "model",
        }
    }
    /// The sensitivity the dialog starts at.
    pub fn default_sensitivity(self) -> f64 {
        match self {
            Method::Fast => 75.0,
            // 75 (threshold 0.25), not the frame engine's 50: true cuts scored
            // 0.28–1.0 in the tests, non-cuts ≤ 0.114 (a whip pan 0.59); 50 missed a cut at 0.485.
            Method::Model => 75.0,
        }
    }
}

/// A small RGBA8 picture of a frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Thumb {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// One analysis: every frame's score and the pictures of the frames that could be cuts.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    /// The comp's content key when it was analysed (a change makes it stale).
    pub stamp: u128,
    pub method: Method,
    /// Comp time of every frame analysed.
    pub times: Vec<Tick>,
    /// `scores[i]`: frame `i` against frame `i − 1` (`scores[0]` = 0).
    pub scores: Vec<f32>,
    /// Pictures of the possible cuts (at the highest sensitivity) and of the frames before them.
    pub thumbs: HashMap<usize, Thumb>,
}

impl Analysis {
    /// Frames that start a shot at `sensitivity`.
    pub fn cuts(&self, sensitivity: f64) -> Vec<usize> {
        let threshold = cuts::threshold_for(sensitivity as f32);
        let o = match self.method {
            Method::Fast => CutOpts { threshold, ..CutOpts::default() },
            // A probability: no adaptive peak test, only the shortest shot.
            Method::Model => CutOpts { threshold, peak_ratio: 0.0, window: 1, min_shot: 2 },
        };
        cuts::detect(&self.scores, &o)
    }
}

/// What an analysis was made of (one is kept per key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub comp: ItemId,
    pub layer: Option<LayerId>,
    pub method: Method,
    /// The classifier asked for (`None`: the default).
    pub model: Option<String>,
}

fn store() -> MutexGuard<'static, Vec<(Key, Arc<Analysis>)>> {
    static S: OnceLock<Mutex<Vec<(Key, Arc<Analysis>)>>> = OnceLock::new();
    let m = S.get_or_init(|| Mutex::new(Vec::new()));
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Keep `a` as the analysis of `k` (the oldest beyond a few go).
pub fn put(k: Key, a: Arc<Analysis>) {
    let mut s = store();
    s.retain(|(x, _)| *x != k);
    s.push((k, a));
    while s.len() > KEEP {
        s.remove(0);
    }
}

/// The analysis of `(comp, layer, method)` if it is still current for `stamp`.
pub fn current(k: &Key, stamp: u128) -> Option<Arc<Analysis>> {
    store().iter().find(|(x, a)| x == k && a.stamp == stamp).map(|(_, a)| a.clone())
}

/// The preview picture of frame `frame` of the current analysis (`None`: not kept).
pub fn thumbnail(comp: u64, layer: Option<u64>, method: Method, frame: usize) -> Option<Thumb> {
    let (comp, layer) = (ItemId(comp), layer.map(LayerId));
    store().iter().rev().find(|(x, _)| x.comp == comp && x.layer == layer && x.method == method).and_then(|(_, a)| a.thumbs.get(&frame).cloned())
}

/// The comp times of the frames to analyse: the layer's In to Out, or (`layer` `None`) a
/// sequence's picture up to the end of its last clip. `None`: the layer is gone.
pub fn frame_times(comp: &Comp, layer: Option<LayerId>) -> Option<Vec<Tick>> {
    let fr = comp.frame_rate;
    let (a, b) = match layer {
        Some(lid) => {
            let l = comp.layer(lid)?;
            (fr.frame_at(fr.snap_nearest(l.in_point.max(Tick::ZERO))), fr.frame_at(l.out_point.min(comp.duration) - Tick(1)))
        }
        None => {
            let end = comp.layers.iter().filter(|l| l.caption.is_none()).map(|l| l.out_point).max().unwrap_or(Tick::ZERO).min(comp.duration);
            (0, fr.frame_at(end - Tick(1)))
        }
    };
    Some((a..=b).map(|f| fr.tick_of(f)).collect())
}

/// `img` with its long side at most [`ANALYSIS_SIDE`].
pub fn small(img: &Image) -> Image {
    let long = img.width.max(img.height).max(1) as f64;
    if long <= ANALYSIS_SIDE {
        return img.clone();
    }
    let k = ANALYSIS_SIDE / long;
    effectcraft_raster::resample(img, ((img.width as f64 * k).round() as u32).max(1), ((img.height as f64 * k).round() as u32).max(1))
}

/// A [`THUMB_W`]-wide RGBA8 picture of `img` (composited over black).
pub fn thumb_of(img: &Image) -> Thumb {
    if img.is_empty() {
        return Thumb::default();
    }
    let h = ((img.height as f64 * THUMB_W as f64 / img.width as f64).round() as u32).max(1);
    let t = effectcraft_raster::resample(img, THUMB_W, h);
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    Thumb { width: THUMB_W, height: h, rgba: t.data.iter().flat_map(|p| [q(p[0]), q(p[1]), q(p[2]), 255]).collect() }
}

/// What a cut at `t` splits: the unlocked clips that span it, without captions and
/// transitions (`busy`), limited to `only` when given; else picture clips and the clips linked to
/// them (also sound with no picture when `unlinked_audio`). A link group with a locked clip at the
/// cut is left whole: cutting its picture without its sound would break their sync. Those groups
/// are returned too (their clips' ids), for the reply.
pub fn cut_targets(c: &Comp, t: Tick, busy: &[LayerId], only: Option<&[LayerId]>, unlinked_audio: bool) -> (Vec<LayerId>, Vec<Vec<LayerId>>) {
    let has_picture = |l: &Layer| l.clip.as_ref().map_or(l.switches.video, |m| m.video.is_some());
    let picture_links: std::collections::HashSet<u64> =
        c.layers.iter().filter(|l| has_picture(l)).filter_map(|l| l.clip.as_ref().and_then(|m| m.link)).collect();
    let wanted = |l: &Layer| match only {
        Some(o) => o.contains(&l.id),
        None => unlinked_audio || has_picture(l) || l.clip.as_ref().and_then(|m| m.link).is_some_and(|k| picture_links.contains(&k)),
    };
    let spans: Vec<&Layer> =
        c.layers.iter().filter(|l| l.caption.is_none() && l.in_point < t && l.out_point > t && !busy.contains(&l.id)).filter(|l| wanted(l)).collect();
    let mut ids = vec![];
    let mut locked_groups: Vec<Vec<LayerId>> = vec![];
    for l in &spans {
        let link = l.clip.as_ref().and_then(|m| m.link);
        let group: Vec<&&Layer> = match link {
            Some(k) => spans.iter().filter(|o| o.clip.as_ref().and_then(|m| m.link) == Some(k)).collect(),
            None => vec![],
        };
        let broken = group.iter().any(|o| o.switches.locked);
        if broken {
            if group.first().is_some_and(|f| f.id == l.id) && group.iter().any(|o| !o.switches.locked) {
                locked_groups.push(group.iter().map(|o| o.id).collect());
            }
        } else if !l.switches.locked {
            ids.push(l.id);
        }
    }
    (ids, locked_groups)
}

/// The clips of a transition (dissolve, dip) whose overlap contains `t`, its
/// edges included (not yet with their linked clips: the engine expands the links), because the
/// transition already is the shot change, and splitting it would leave its halves overlapping
/// without one.
pub fn transition_clips(c: &Comp, t: Tick) -> Vec<LayerId> {
    let mut ids = vec![];
    for (bi, b) in c.layers.iter().enumerate() {
        if b.clip.as_ref().is_none_or(|m| m.transition_in.is_none()) {
            continue;
        }
        for audio in [false, true] {
            if let Some(a) = edit_sequence::partner(c, bi, audio).and_then(|ai| c.layers.get(ai))
                && b.in_point <= t
                && t <= a.out_point.min(b.out_point)
            {
                ids.extend([a.id, b.id]);
            }
        }
    }
    ids
}
