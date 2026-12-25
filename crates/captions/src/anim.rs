//! Caption page animation: how a page comes in and goes ([`page_animator`]),
//! what words already spoken look like ([`past_animator`]) and a loop while a page is up
//! ([`idle_animator`]).
//!
//! Block kinds (fade, pop, scale in, the slides, drop in, bounce) are transform keys: a linear
//! opacity ramp (layer opacity keys in a classic comp, the clip's fade in a sequence, where the
//! sequence bake owns the layer's opacity) and scale or position keys in both views. Character and
//! word kinds (blur in, wipe, tracking in, typewriter, build, words out) are a managed text
//! animator ([`PAGE_IN`] / [`PAGE_OUT`]) with a Range selector. Out plays In backwards (its ease
//! too), except "words out", which only goes. Lengths are capped at a third of the page
//! ([`fit`]), as before.
//!
//! Everything here is a pure function of its inputs, so an unchanged caption renders the same keys
//! and animators on every sync (the managed animators keep their uids through `adopt_uids`).
//!
//! Words and characters as they are spoken: the active word's look and motion
//! ([`active_animators`]), each word coming in ([`word_animator`]; the quote reveal is its Rise)
//! and characters timed to the words ([`char_animator`]). Words are addressed in logical order
//! (the text layout's word and character indices), so right-to-left captions animate in reading
//! order; character keys step by grapheme cluster ([`char_spans`]).

use effectcraft_keyframe::{Ease as KeyEase, Interp, Keyframe, Value};
use effectcraft_project::caption_theme::{Ease, Idle, IdleKind, PageKind, PastKind, PastWords};
// Words and characters.
use effectcraft_project::caption_theme::{ActiveKind, ActiveWord, CharAnim, CharKind, FutureWords, Motion, TransitionKind, WordIn, WordKind, WordLook};
use effectcraft_project::{PropGroup, build};
use effectcraft_time::Tick;
use unicode_segmentation::UnicodeSegmentation;

/// The managed animator bringing a page's characters or words in.
pub const PAGE_IN: &str = "Caption Page In";
/// The managed animator taking them out.
pub const PAGE_OUT: &str = "Caption Page Out";
/// The look of words already spoken.
pub const PAST: &str = "Caption Past Words";
/// The idle loop.
pub const IDLE: &str = "Caption Idle";

/// Which end of the page an animation is at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    In,
    Out,
}

/// A caption layer, as its animation needs it.
#[derive(Clone, Copy, Debug)]
pub struct Page<'a> {
    /// The layer's length.
    pub dur: Tick,
    /// One frame.
    pub one: Tick,
    /// The comp's size.
    pub w: u32,
    pub h: u32,
    /// Where the layer sits when nothing moves it.
    pub rest: [f64; 3],
    /// The font size (px).
    pub font_px: f64,
    /// Characters of its text (the selector's Index range).
    pub chars: usize,
    /// When each word is spoken (layer time).
    pub words: &'a [Tick],
    /// Pop's overshoot (percent over 100).
    pub pop_amount: u8,
    /// Single word mode (one word a page: word kinds fall back to a fade).
    pub single_word: bool,
}

/// What [`page_animator`] builds for one end of a page.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageKeys {
    /// A linear opacity ramp this long (0 → 100 % In, 100 → 0 % Out).
    pub fade: Option<Tick>,
    pub scale: Vec<Keyframe>,
    pub position: Vec<Keyframe>,
    /// [`PAGE_IN`] / [`PAGE_OUT`].
    pub animator: Option<PropGroup>,
}

/// `frames` long, capped at a third of the page.
pub fn fit(page: &Page, frames: u8) -> Tick {
    Tick(page.one.0.saturating_mul(i64::from(frames))).min(Tick(page.dur.0 / 3))
}

/// The kind that actually renders: "words out" doesn't come in; Build out is "words out"; a
/// single-word page has no words to build.
fn effective(kind: PageKind, dir: Dir, single_word: bool) -> PageKind {
    match (kind, dir) {
        (PageKind::WordsOut, Dir::In) => PageKind::Cut,
        (PageKind::Build, Dir::Out) if !single_word => PageKind::WordsOut,
        (PageKind::Build | PageKind::WordsOut, _) if single_word => PageKind::Fade,
        _ => kind,
    }
}

/// Whether the kind fades the whole block (Pop only on its way out: it pops in at full opacity).
fn fades(kind: PageKind, dir: Dir) -> bool {
    match kind {
        PageKind::Fade
        | PageKind::ScaleIn
        | PageKind::SlideUp
        | PageKind::SlideDown
        | PageKind::SlideLeft
        | PageKind::SlideRight
        | PageKind::DropIn
        | PageKind::Bounce => true,
        PageKind::Pop => dir == Dir::Out,
        _ => false,
    }
}

/// One key of an In-shaped curve: at `num / den` of the length.
struct Sample {
    num: i64,
    den: i64,
    value: Value,
}

fn s(num: i64, den: i64, value: Value) -> Sample {
    Sample { num, den, value }
}

fn add(a: [f64; 3], d: [f64; 2]) -> [f64; 3] {
    [a[0] + d[0], a[1] + d[1], a[2]]
}

/// `rest + (rest - away) * k` (an overshoot past the rest value).
fn beyond(away: &Value, rest: &Value, k: f64) -> Value {
    match (away, rest) {
        (Value::Scalar(a), Value::Scalar(r)) => Value::Scalar(r + (r - a) * k),
        (Value::Vec3(a), Value::Vec3(r)) => Value::Vec3([r[0] + (r[0] - a[0]) * k, r[1] + (r[1] - a[1]) * k, r[2] + (r[2] - a[2]) * k]),
        (Value::Vec2(a), Value::Vec2(r)) => Value::Vec2([r[0] + (r[0] - a[0]) * k, r[1] + (r[1] - a[1]) * k]),
        _ => rest.clone(),
    }
}

/// Settling into place: the arriving key eased in hard.
fn settle(k: &mut Keyframe) {
    k.in_interp = Interp::Bezier;
    k.in_ease = vec![KeyEase { speed: 0.0, influence: 0.75 }; k.value.dims().max(1)];
}

/// In-shaped keys over `len` (first: away, last: at rest) with `ease`. `own_overshoot`: the shape
/// already overshoots (Back then only settles).
fn curve(samples: Vec<Sample>, len: Tick, ease: Ease, own_overshoot: bool) -> Vec<Keyframe> {
    let mut samples = samples;
    if ease == Ease::Back
        && !own_overshoot
        && samples.len() >= 2
        && let (Some(a), Some(r)) = (samples.first().map(|x| x.value.clone()), samples.last().map(|x| x.value.clone()))
    {
        let over = beyond(&a, &r, 0.12);
        let at = samples.len() - 1;
        samples.insert(at, s(7, 10, over));
    }
    let mut keys: Vec<Keyframe> = samples.into_iter().map(|x| Keyframe::new(Tick(len.0.saturating_mul(x.num) / x.den.max(1)), x.value)).collect();
    let n = keys.len();
    if n >= 2 {
        match ease {
            Ease::Linear => {}
            Ease::In => keys[0].out_interp = Interp::Bezier,
            Ease::Out | Ease::Back => settle(&mut keys[n - 1]),
            Ease::InOut => {
                keys[0].out_interp = Interp::Bezier;
                keys[n - 1].in_interp = Interp::Bezier;
            }
        }
    }
    keys
}

/// In-shaped keys over [0, len] placed at `dir`'s end of a `dur` long page: Out plays them
/// backwards, ending at `dur` (each key's in and out sides swap).
fn place(keys: Vec<Keyframe>, dir: Dir, dur: Tick) -> Vec<Keyframe> {
    if dir == Dir::In {
        return keys;
    }
    let mut out: Vec<Keyframe> = keys
        .into_iter()
        .map(|mut k| {
            k.time = dur - k.time;
            std::mem::swap(&mut k.in_interp, &mut k.out_interp);
            std::mem::swap(&mut k.in_ease, &mut k.out_ease);
            std::mem::swap(&mut k.spatial_in, &mut k.spatial_out);
            k
        })
        .collect();
    out.reverse();
    out
}

/// A Range selector in Index units over characters (`words`: words), its Start and End keyed
/// (or still when a list is empty).
fn index_selector(ids: &mut build::Ids, words: bool, smoothness: f64, start: (f64, Vec<Keyframe>), end: (f64, Vec<Keyframe>)) -> PropGroup {
    let mut sel = build::range_selector(ids, "Range Selector 1");
    for (path, v) in
        [("advanced/units", Value::Enum(1)), ("advanced/basedOn", Value::Enum(if words { 2 } else { 0 })), ("advanced/smoothness", Value::Scalar(smoothness))]
    {
        if let Some(p) = sel.prop_mut(path) {
            p.keys.clear();
            p.value = v;
        }
    }
    for (path, (rest, keys)) in [("start", start), ("end", end)] {
        if let Some(p) = sel.prop_mut(path) {
            p.value = keys.first().map(|k| k.value.clone()).unwrap_or(Value::Scalar(rest));
            p.keys = keys;
        }
    }
    sel
}

/// A managed animator `name` with `props` and `selectors` (replacing the default one when given).
fn animator(ids: &mut build::Ids, name: &str, props: Vec<effectcraft_project::Property>, selectors: Option<Vec<PropGroup>>) -> PropGroup {
    let mut g = build::text_animator(ids, name, props);
    if let Some(list) = selectors
        && let Some(sels) = g.sub_mut("selectors")
    {
        sels.children.clear();
        for x in list {
            sels.children.push(x.into());
        }
    }
    g
}

fn prop(ids: &mut build::Ids, kind: &str, v: Value) -> Option<effectcraft_project::Property> {
    let mut p = build::text_anim_prop(ids, kind)?;
    p.value = v;
    Some(p)
}

/// One end of a page's animation: `kind` over `frames` (capped by [`fit`]) with `ease`.
/// Build comes in word by word as the words are spoken (each word over `frames`, at least a
/// frame); "words out" takes the words away in order over the out length.
pub fn page_animator(ids: &mut build::Ids, kind: PageKind, dir: Dir, frames: u8, ease: Ease, page: &Page) -> PageKeys {
    let kind = effective(kind, dir, page.single_word);
    let mut out = PageKeys::default();
    if kind == PageKind::Cut || (frames == 0 && kind != PageKind::Build) {
        return out;
    }
    let d = fit(page, frames);
    if fades(kind, dir) {
        out.fade = Some(d);
    }
    let (w, h, p) = (f64::from(page.w), f64::from(page.h), page.rest);
    let at_rest = Value::Vec3(p);
    let from = |dx: f64, dy: f64| Value::Vec3(add(p, [dx, dy]));
    let n = page.chars.max(1) as f64;
    let name = if dir == Dir::In { PAGE_IN } else { PAGE_OUT };
    match kind {
        PageKind::Cut | PageKind::Fade => {}
        PageKind::Pop => {
            let top = 100.0 + f64::from(page.pop_amount.min(30));
            let samples = vec![s(0, 1, Value::Vec3([90.0, 90.0, 100.0])), s(3, 5, Value::Vec3([top, top, 100.0])), s(1, 1, Value::Vec3([100.0, 100.0, 100.0]))];
            out.scale = place(curve(samples, d, ease, true), dir, page.dur);
        }
        PageKind::ScaleIn => {
            let samples = vec![s(0, 1, Value::Vec3([60.0, 60.0, 100.0])), s(1, 1, Value::Vec3([100.0, 100.0, 100.0]))];
            out.scale = place(curve(samples, d, ease, false), dir, page.dur);
        }
        PageKind::SlideUp | PageKind::SlideDown | PageKind::SlideLeft | PageKind::SlideRight | PageKind::DropIn => {
            // Where it starts from (In): Slide Up rises 4 % of the height into place, the others
            // likewise from their side; Drop In falls 12 %.
            let away = match kind {
                PageKind::SlideUp => from(0.0, h * 0.04),
                PageKind::SlideDown => from(0.0, -h * 0.04),
                PageKind::SlideLeft => from(w * 0.04, 0.0),
                PageKind::SlideRight => from(-w * 0.04, 0.0),
                _ => from(0.0, -h * 0.12),
            };
            let samples = vec![s(0, 1, away), s(1, 1, at_rest)];
            out.position = place(curve(samples, d, ease, false), dir, page.dur);
        }
        PageKind::Bounce => {
            let samples = vec![s(0, 1, from(0.0, -h * 0.10)), s(1, 2, at_rest.clone()), s(3, 4, from(0.0, -h * 0.025)), s(1, 1, at_rest)];
            out.position = place(curve(samples, d, ease, true), dir, page.dur);
        }
        PageKind::BlurIn | PageKind::Wipe | PageKind::Typewriter => {
            // The characters still to come are the selection [Start, n): Start sweeps 0 → n.
            let mut props = vec![];
            props.extend(prop(ids, "opacity", Value::Scalar(0.0)));
            if kind == PageKind::BlurIn {
                let b = (page.font_px * 0.25).max(1.0);
                props.extend(prop(ids, "blur", Value::Vec2([b, b])));
            }
            // Typewriter: whole characters, at an even pace.
            let (smooth, ease) = if kind == PageKind::Typewriter { (0.0, Ease::Linear) } else { (100.0, ease) };
            let start = place(curve(vec![s(0, 1, Value::Scalar(0.0)), s(1, 1, Value::Scalar(n))], d, ease, false), dir, page.dur);
            let sel = index_selector(ids, false, smooth, (0.0, start), (n, vec![]));
            out.animator = Some(animator(ids, name, props, Some(vec![sel])));
        }
        PageKind::TrackingIn => {
            // Every character: the letters close in from wide spacing as they fade in.
            let curve_of = |a: f64, b: f64| place(curve(vec![s(0, 1, Value::Scalar(a)), s(1, 1, Value::Scalar(b))], d, ease, false), dir, page.dur);
            let mut props = vec![];
            if let Some(mut t) = build::text_anim_prop(ids, "tracking") {
                t.keys = curve_of(300.0, 0.0);
                t.value = Value::Scalar(0.0);
                props.push(t);
            }
            if let Some(mut o) = build::text_anim_prop(ids, "opacity") {
                o.keys = curve_of(0.0, 100.0);
                o.value = Value::Scalar(100.0);
                props.push(o);
            }
            out.animator = Some(animator(ids, name, props, None));
        }
        PageKind::Build => {
            // Words still to be spoken are the selection [Start, words): Start steps one word per
            // spoken word, each over `frames` (as the quote reveal does).
            let words = page.words.len();
            if words == 0 {
                return out;
            }
            let r = Tick(page.one.0.saturating_mul(i64::from(frames.max(1))));
            let mut keys: Vec<Keyframe> = vec![];
            let mut last: Option<Tick> = None;
            for (i, &t) in page.words.iter().enumerate() {
                let t0 = last.map_or(t.max(Tick::ZERO), |l| t.max(l));
                let next = page.words.get(i + 1).copied().unwrap_or(t0 + r).max(t0);
                let t1 = (t0 + r).min(next).max(t0 + Tick(1));
                if last != Some(t0) {
                    keys.push(Keyframe::new(t0, Value::Scalar(i as f64)));
                }
                let mut k1 = Keyframe::new(t1, Value::Scalar(i as f64 + 1.0));
                if ease != Ease::Linear {
                    settle(&mut k1);
                }
                keys.push(k1);
                last = Some(t1);
            }
            let mut props = vec![];
            props.extend(prop(ids, "opacity", Value::Scalar(0.0)));
            let sel = index_selector(ids, true, 100.0, (0.0, keys), (words as f64, vec![]));
            out.animator = Some(animator(ids, name, props, Some(vec![sel])));
        }
        PageKind::WordsOut => {
            // Words gone are the selection [0, End): End sweeps 0 → words over the out length.
            let words = page.words.len().max(1) as f64;
            let mut end = curve(vec![s(0, 1, Value::Scalar(0.0)), s(1, 1, Value::Scalar(words))], d, ease, false);
            for k in end.iter_mut() {
                k.time = page.dur - d + k.time;
            }
            let mut props = vec![];
            props.extend(prop(ids, "opacity", Value::Scalar(0.0)));
            let sel = index_selector(ids, true, 100.0, (0.0, vec![]), (0.0, end));
            out.animator = Some(animator(ids, name, props, Some(vec![sel])));
        }
    }
    out
}

/// One side of a page-to-page transition: the keys of the outgoing page (`Dir::Out`,
/// its last `len`) or the incoming page (`Dir::In`, its first `len`), with the same timing on
/// both pages: the pages overlap by `len` (`segment::time_pages_overlap`), so the keys of the
/// two sides run over the same stretch of the comp. They replace that end's page In / Out (the
/// page keeps its other end's animation). `len` is capped at a third of the page.
///
/// - **Crossfade**: opacity only (100 → 0 out, 0 → 100 in).
/// - **Push Up**: the old page rises out while the new one rises in (6 % of the height), both fading.
/// - **Slide**: both move to the left, fading.
/// - **Scale Through**: the old page grows to 140 % and fades; the new one grows from 70 % into place.
/// - **Blur Through**: both fade; the old blurs out, the new comes into focus (a text animator).
/// - **Flow**: the old page's words fly out to the left one after another (a words Range selector
///   whose End sweeps), the new page's words fly in from the right the same way (Start sweeps).
///
/// A single-word page has no words to flow: it crossfades. The motion uses `ease`; opacity ramps
/// stay linear (the fade is the layer's opacity keys in a classic comp and the clip's fade in a
/// sequence, as for the page animations).
pub fn transition_pair(ids: &mut build::Ids, kind: TransitionKind, dir: Dir, ease: Ease, page: &Page, len: Tick) -> PageKeys {
    let mut out = PageKeys::default();
    let kind = if kind == TransitionKind::Flow && page.single_word { TransitionKind::Crossfade } else { kind };
    let d = len.min(Tick(page.dur.0 / 3));
    if kind == TransitionKind::Cut || d <= Tick::ZERO {
        return out;
    }
    let (w, h, p) = (f64::from(page.w), f64::from(page.h), page.rest);
    let at_rest = Value::Vec3(p);
    let from = |dx: f64, dy: f64| Value::Vec3(add(p, [dx, dy]));
    // Where an In-shaped curve starts away from: Out plays the mirror image (the old page leaves the
    // way the new one arrives from the other side).
    let sign = if dir == Dir::In { 1.0 } else { -1.0 };
    let name = if dir == Dir::In { PAGE_IN } else { PAGE_OUT };
    let curve_of = |a: Value, b: Value| place(curve(vec![s(0, 1, a), s(1, 1, b)], d, ease, false), dir, page.dur);
    match kind {
        TransitionKind::Cut => {}
        TransitionKind::Crossfade => out.fade = Some(d),
        TransitionKind::PushUp => {
            out.fade = Some(d);
            out.position = curve_of(from(0.0, h * 0.06 * sign), at_rest);
        }
        TransitionKind::Slide => {
            out.fade = Some(d);
            out.position = curve_of(from(w * 0.06 * sign, 0.0), at_rest);
        }
        TransitionKind::ScaleThrough => {
            out.fade = Some(d);
            let big = if dir == Dir::In { 70.0 } else { 140.0 };
            out.scale = curve_of(Value::Vec3([big, big, 100.0]), Value::Vec3([100.0, 100.0, 100.0]));
        }
        TransitionKind::BlurThrough => {
            out.fade = Some(d);
            let b = (page.font_px * 0.3).max(1.0);
            if let Some(mut pr) = build::text_anim_prop(ids, "blur") {
                pr.keys = curve_of(Value::Vec2([b, b]), Value::Vec2([0.0, 0.0]));
                pr.value = Value::Vec2([0.0, 0.0]);
                out.animator = Some(animator(ids, name, vec![pr], None));
            }
        }
        TransitionKind::Flow => {
            // The words not yet in (In) or already gone (Out) are the selection, shifted aside
            // and hidden; the selector's Start (In) or End (Out) sweeps over the words.
            let n = page.words.len().max(1) as f64;
            let dx = w * 0.06 * sign;
            let mut props = vec![];
            props.extend(prop(ids, "opacity", Value::Scalar(0.0)));
            props.extend(prop(ids, "position", Value::Vec3([dx, 0.0, 0.0])));
            let sweep = curve(vec![s(0, 1, Value::Scalar(0.0)), s(1, 1, Value::Scalar(n))], d, ease, false);
            let sel = if dir == Dir::In {
                index_selector(ids, true, 100.0, (0.0, sweep), (n, vec![]))
            } else {
                let end: Vec<Keyframe> = sweep
                    .into_iter()
                    .map(|mut k| {
                        k.time = page.dur - d + k.time;
                        k
                    })
                    .collect();
                index_selector(ids, true, 100.0, (0.0, vec![]), (0.0, end))
            };
            out.animator = Some(animator(ids, name, props, Some(vec![sel])));
        }
    }
    out
}

/// Words already spoken (`words`: when each is spoken, layer time) take `past`'s look: a Range
/// selector over words whose End follows the spoken word (word `i` turns when word `i + 1`
/// starts, over `past.frames`). `Keep`, a single word or a one-word page add nothing.
pub fn past_animator(ids: &mut build::Ids, past: &PastWords, words: &[Tick], one: Tick, single_word: bool) -> Option<PropGroup> {
    if past.kind == PastKind::Keep || single_word || words.len() < 2 {
        return None;
    }
    let mut props = vec![];
    let a = past.amount.clamp(0.0, 400.0);
    match past.kind {
        PastKind::Keep => {}
        PastKind::Dim => props.extend(prop(ids, "opacity", Value::Scalar(a.min(100.0)))),
        PastKind::Shrink => props.extend(prop(ids, "scale", Value::Vec3([a, a, 100.0]))),
        PastKind::Fade => props.extend(prop(ids, "opacity", Value::Scalar(0.0))),
        PastKind::Colour => {
            let c = past.colour.unwrap_or([0.6, 0.6, 0.6, 1.0]).map(f64::from);
            props.extend(prop(ids, "fillColor", Value::Color(c)));
        }
    }
    let r = Tick(one.0.saturating_mul(i64::from(past.frames)));
    let mut end: Vec<Keyframe> = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)).hold()];
    for (i, &t) in words.iter().enumerate().skip(1) {
        let t = t.max(Tick::ZERO);
        if past.frames == 0 {
            end.retain(|k| k.time != t);
            end.push(Keyframe::new(t, Value::Scalar(i as f64)).hold());
        } else {
            let next = words.get(i + 1).copied().unwrap_or(t + r).max(t);
            let t1 = (t + r).min(next).max(t + Tick(1));
            end.retain(|k| k.time != t && k.time != t1);
            end.push(Keyframe::new(t, Value::Scalar(i as f64 - 1.0)));
            end.push(Keyframe::new(t1, Value::Scalar(i as f64)));
        }
    }
    end.sort_by_key(|k| k.time);
    let sel = index_selector(ids, true, 0.0, (0.0, vec![]), (0.0, end));
    Some(animator(ids, PAST, props, Some(vec![sel])))
}

/// A stable seed for a caption (FNV-1a of its key's text), the same on every sync and machine.
pub fn seed_of(key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h % 100_000
}

/// A loop while the page is up: every word drifts (Float, `amount` % of the font size), rocks
/// (Wiggle, `amount` degrees) or breathes (Pulse, `amount` %) at `speed` wiggles a second, through
/// a Wiggly selector seeded with `seed`. Off adds nothing.
pub fn idle_animator(ids: &mut build::Ids, idle: &Idle, seed: u64, font_px: f64) -> Option<PropGroup> {
    let a = idle.amount.clamp(0.0, 100.0);
    let prop_v = match idle.kind {
        IdleKind::Off => return None,
        IdleKind::Float => ("position", Value::Vec3([0.0, font_px * a / 100.0, 0.0])),
        IdleKind::Wiggle => ("rotation", Value::Scalar(a)),
        IdleKind::Pulse => ("scale", Value::Vec3([100.0 + a, 100.0 + a, 100.0])),
    };
    let props: Vec<_> = prop(ids, prop_v.0, prop_v.1).into_iter().collect();
    let range = build::range_selector(ids, "Range Selector 1");
    let mut wiggly = build::wiggly_selector(ids, "Wiggly Selector 1");
    for (path, v) in [("basedOn", Value::Enum(2)), ("wigglesPerSecond", Value::Scalar(idle.speed.clamp(0.0, 10.0))), ("randomSeed", Value::Scalar(seed as f64))]
    {
        if let Some(p) = wiggly.prop_mut(path) {
            p.value = v;
        }
    }
    Some(animator(ids, IDLE, props, Some(vec![range, wiggly])))
}

// ---------------------------------------------------------------- words, characters

/// The spoken word's look (colour, karaoke fill, supersize, glow).
pub const ACTIVE: &str = "Caption Active Word";
/// Words still to come, dimmed (the Colour look).
pub const FUTURE: &str = "Caption Future Words";
/// The spoken word's motion (bounce, shake).
pub const ACTIVE_MOTION: &str = "Caption Active Motion";
/// Words coming in as they are spoken.
pub const WORD_IN: &str = "Caption Word In";
/// The overshoot of words popping in (Pop, Scale Bounce).
pub const WORD_POP: &str = "Caption Word Pop";
/// Characters timed to the words.
pub const CHARACTERS: &str = "Caption Characters";

/// The words before a supersized spoken word on its line, moved left.
pub const ACTIVE_ROOM_LEFT: &str = "Caption Active Room Left";
/// The words after it on its line, moved right.
pub const ACTIVE_ROOM_RIGHT: &str = "Caption Active Room Right";

/// The name of run `k` (from 0) of a managed room: `base`, then
/// `base (2)`, `base (3)`, …. Not `base 2`: Edit ▸ Duplicate names a copy of `base` that way, and
/// that copy is the user's ([`is_room_run`] leaves it alone on a sync).
pub fn room_run_name(base: &str, k: usize) -> String {
    if k == 0 { base.to_string() } else { format!("{base} ({})", k + 1) }
}

/// Whether `name` is a run of the managed room `base` ([`room_run_name`]):
/// `base` itself or `base (n)` with n ≥ 2. Any other name starting with `base` is the user's.
pub fn is_room_run(name: &str, base: &str) -> bool {
    let Some(rest) = name.strip_prefix(base) else { return false };
    if rest.is_empty() {
        return true;
    }
    let Some(n) = rest.strip_prefix(" (").and_then(|r| r.strip_suffix(')')) else { return false };
    !n.starts_with('0') && n.bytes().all(|b| b.is_ascii_digit()) && n.parse::<u32>().is_ok_and(|k| k >= 2)
}

/// The active word's glow: a stroke this fraction of the font size wide.
const GLOW_WIDTH: f64 = 0.12;
/// The same round full-width (CJK) glyphs, which fill their em box: the 0.12 one merged
/// neighbouring characters (`place::text_tracking` keeps them apart by this much).
pub const GLOW_WIDTH_FULL: f64 = 0.04;

/// One spoken word of a caption (layer time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub start: Tick,
    pub end: Tick,
    /// Characters of its token (the karaoke sweep).
    pub chars: usize,
}

/// Where a word's characters are in a caption's text: its first character's index and the end of
/// each of its grapheme clusters (characters from its first).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CharSpan {
    pub at: usize,
    pub ends: Vec<usize>,
}

impl CharSpan {
    /// Its characters.
    pub fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
}

/// The words of `text` as the text layout counts them (runs of non-whitespace), each with its
/// grapheme clusters: a base and its combining marks are one cluster.
pub fn char_spans(text: &str) -> Vec<CharSpan> {
    let mut out: Vec<CharSpan> = vec![];
    let mut cur: Option<CharSpan> = None;
    let mut ci = 0usize;
    for g in text.graphemes(true) {
        let n = g.chars().count();
        if g.chars().next().is_some_and(char::is_whitespace) {
            out.extend(cur.take());
        } else {
            let s = cur.get_or_insert_with(|| CharSpan { at: ci, ends: vec![] });
            s.ends.push(ci + n - s.at);
        }
        ci += n;
    }
    out.extend(cur);
    out
}

/// All of `text` as one span (a single-word caption's Source Text key).
pub fn text_span(text: &str) -> CharSpan {
    let mut ends = vec![];
    let mut ci = 0usize;
    for g in text.graphemes(true) {
        ci += g.chars().count();
        ends.push(ci);
    }
    CharSpan { at: 0, ends }
}

/// A caption's words, as the word and character animators need them.
#[derive(Clone, Copy, Debug)]
pub struct Words<'a> {
    /// When each word is spoken (layer time, in order).
    pub words: &'a [Word],
    /// Each word's characters in the caption's text (Single word: each key's own text, at 0).
    pub spans: &'a [CharSpan],
    /// Characters of the text (the longest key's in Single word): the character selectors' range.
    pub chars: usize,
    pub one: Tick,
    pub font_px: f64,
    /// One word a Source Text key (Single word mode): each word is the whole text while it shows.
    pub single: bool,
}

fn frames_len(one: Tick, frames: u8) -> Tick {
    Tick(one.0.saturating_mul(i64::from(frames)))
}

/// When word `i`, starting at `t0`, is in: `len` later, but no later than the next word's start
/// and at least a tick on (as the quote reveal).
fn word_done(words: &[Word], i: usize, t0: Tick, len: Tick) -> Tick {
    let next = words.get(i + 1).map(|x| x.start).unwrap_or(t0 + len).max(t0);
    (t0 + len).min(next).max(t0 + Tick(1))
}

fn hold(t: Tick, v: f64) -> Keyframe {
    Keyframe::new(t, Value::Scalar(v)).hold()
}

/// Add `k`, replacing a key at the same time.
fn put(keys: &mut Vec<Keyframe>, k: Keyframe) {
    keys.retain(|x| x.time != k.time);
    keys.push(k);
}

/// A Range selector over words in Index units, hard-edged, its Start and End keyed.
fn word_range(ids: &mut build::Ids, name: &str, start: Vec<Keyframe>, end: Vec<Keyframe>, based_on_chars: bool) -> PropGroup {
    let mut sel = build::range_selector(ids, name);
    if let Some(p) = sel.prop_mut("advanced/units") {
        p.value = Value::Enum(1);
    }
    if let Some(p) = sel.prop_mut("advanced/basedOn") {
        p.value = Value::Enum(if based_on_chars { 0 } else { 2 });
    }
    if let Some(p) = sel.prop_mut("advanced/smoothness") {
        p.value = Value::Scalar(0.0);
    }
    for (path, keys) in [("start", start), ("end", end)] {
        if let Some(p) = sel.prop_mut(path) {
            if let Some(k) = keys.first() {
                p.value = k.value.clone();
            }
            p.keys = keys;
        }
    }
    sel
}

/// The spoken word alone, `[i, i + 1)` from each word's start (the first from the page's).
fn word_window(words: &[Word]) -> (Vec<Keyframe>, Vec<Keyframe>) {
    let mut s = vec![];
    let mut e = vec![];
    for (i, w) in words.iter().enumerate() {
        let k = if i == 0 { Tick::ZERO } else { w.start };
        s.push(hold(k, i as f64));
        e.push(hold(k, i as f64 + 1.0));
    }
    s.dedup_by_key(|k| k.time);
    e.dedup_by_key(|k| k.time);
    (s, e)
}

/// Room for a supersized spoken word. Supersize scales the word about
/// its own centre (Anchor Point Grouping ▸ Word) and text layout doesn't move its neighbours, so
/// a long word at 120 % covered the spaces beside it ("1900S.HE"). While word `i` is spoken, the
/// words drawn left of it on its line move left and the words drawn right of it move right, each
/// by half of what it grows (`widths[i] × (scale − 100) %`): the line stays centred and both gaps
/// stay whole. `lines[i]` is word `i`'s line; `widths` its unscaled width in pixels. Nothing when
/// the word doesn't grow or the lists don't match `words`.
/// On a right-to-left line the words after the spoken one sit on its left.
/// `order[i]`: where word `i` is drawn on its line ([`words_drawn_order`]). Each run
/// of words drawn on one side of the spoken word gets its own range ([`room_runs`]): on a line
/// holding both directions ("שלום עולם New York") one range a side moved the other run's words
/// into the grown word. The first range of each side is [`ACTIVE_ROOM_LEFT`] (words before the
/// spoken one) / [`ACTIVE_ROOM_RIGHT`] (after it); more are [`room_run_name`]s (" (2)", …).
pub fn supersize_room(ids: &mut build::Ids, words: &[Word], widths: &[f64], lines: &[usize], order: &[usize], scale: f64) -> Vec<PropGroup> {
    let n = words.len();
    let grow = (scale / 100.0 - 1.0).max(0.0);
    if n == 0 || widths.len() != n || lines.len() != n || grow <= 0.0 {
        return vec![];
    }
    let rooms: Vec<Rooms> = (0..n).map(|i| room_runs(lines, order, i)).collect();
    let mut out = vec![];
    for (si, (name, dir)) in [(ACTIVE_ROOM_LEFT, -1.0), (ACTIVE_ROOM_RIGHT, 1.0)].into_iter().enumerate() {
        let slots = rooms.iter().map(|r| r.sides[si].len()).max().unwrap_or(0).max(1);
        for slot in 0..slots {
            let (mut s, mut e, mut pos) = (vec![], vec![], vec![]);
            for (i, (w, r)) in words.iter().zip(&rooms).enumerate() {
                let k = if i == 0 { Tick::ZERO } else { w.start };
                let empty = if si == 0 { i } else { i + 1 };
                let (a, b, side) = match r.sides[si].get(slot) {
                    Some(&(a, b, side)) => (a, b, f64::from(side)),
                    // No word there: an empty range (the first keeps the side it had in earlier versions).
                    None if slot == 0 => (empty, empty, if r.drawn_rtl { -dir } else { dir }),
                    None => (empty, empty, 0.0),
                };
                s.push(hold(k, a as f64));
                e.push(hold(k, b as f64));
                let wi = widths.get(i).copied().unwrap_or(0.0);
                pos.push(Keyframe::new(k, Value::Vec3([side * wi * grow / 2.0, 0.0, 0.0])).hold());
            }
            s.dedup_by_key(|k| k.time);
            e.dedup_by_key(|k| k.time);
            pos.dedup_by_key(|k| k.time);
            let Some(mut p) = build::text_anim_prop(ids, "position") else { continue };
            if let Some(k) = pos.first() {
                p.value = k.value.clone();
            }
            p.keys = pos;
            let name = room_run_name(name, slot);
            let mut g = build::text_animator(ids, &name, vec![p]);
            if let Some(sels) = g.sub_mut("selectors") {
                sels.children.clear();
                sels.children.push(word_range(ids, "Range Selector 1", s, e, false).into());
            }
            out.push(g);
        }
    }
    out
}

/// The words of word `i`'s line that make room for it ([`room_runs`]).
struct Rooms {
    /// The words before `i` (logical order), then the words after it: runs `(start, end, side)`
    /// of words drawn on one side of `i` (−1 left, +1 right), in logical order.
    sides: [Vec<(usize, usize, i8)>; 2],
    /// The line's first word is drawn right of its last one (a right-to-left line).
    drawn_rtl: bool,
}

/// [`Rooms`] of word `i`: each side of it on its line (`lines[j]`: word `j`'s
/// line) cut into runs of words drawn on the same side of it, by `order[j]` (where word `j` is
/// drawn on its line, left to right: [`words_drawn_order`]). Without one `order` per word, logical
/// order (a left-to-right line).
fn room_runs(lines: &[usize], order: &[usize], i: usize) -> Rooms {
    let n = lines.len();
    let at = |j: usize| if order.len() == n { order.get(j).copied().unwrap_or(j) } else { j };
    let line = lines.get(i).copied();
    let first = lines.iter().position(|l| Some(*l) == line).unwrap_or(i);
    let end = lines.iter().rposition(|l| Some(*l) == line).map_or(i + 1, |x| x + 1);
    let side = |j: usize| if at(j) < at(i) { -1i8 } else { 1 };
    let runs = |a: usize, b: usize| {
        let mut v: Vec<(usize, usize, i8)> = vec![];
        for j in a..b {
            match v.last_mut() {
                Some(r) if r.2 == side(j) && r.1 == j => r.1 = j + 1,
                _ => v.push((j, j + 1, side(j))),
            }
        }
        v
    };
    Rooms { sides: [runs(first, i), runs(i + 1, end)], drawn_rtl: at(first) > at(end.saturating_sub(1).max(first)) }
}

/// Where each word of a caption line is drawn: its place among the line's words,
/// left to right (0 = leftmost), as the layout orders them, with the base direction the caption
/// document gives the line ([`crate::place::line_rtl`]) and its bidi runs reordered
/// ("שלום New York חברים": 3 1 2 0). Words are split on whitespace, as the rooms count them.
/// Replaces the `words_run_rtl` (one direction a line).
pub fn words_drawn_order(line: &str) -> Vec<usize> {
    let base = if crate::place::line_rtl(line) { unicode_bidi::Level::rtl() } else { unicode_bidi::Level::ltr() };
    let bidi = unicode_bidi::BidiInfo::new(line, Some(base));
    // Logical character → where it is drawn.
    let mut rank: Vec<usize> = (0..line.chars().count()).collect();
    if let Some(para) = bidi.paragraphs.first() {
        let levels = bidi.reordered_levels_per_char(para, para.range.clone());
        for (v, ci) in unicode_bidi::BidiInfo::reorder_visual(&levels).into_iter().enumerate() {
            if let Some(r) = rank.get_mut(ci) {
                *r = v;
            }
        }
    }
    // Each word by its leftmost character.
    let (mut left, mut space) = (Vec::<usize>::new(), true);
    for (ci, c) in line.chars().enumerate() {
        let r = rank.get(ci).copied().unwrap_or(ci);
        if c.is_whitespace() {
            space = true;
        } else if space {
            left.push(r);
            space = false;
        } else if let Some(x) = left.last_mut() {
            *x = (*x).min(r);
        }
    }
    let mut by: Vec<(usize, usize)> = left.into_iter().enumerate().map(|(j, x)| (x, j)).collect();
    by.sort_unstable();
    let mut order = vec![0; by.len()];
    for (place, (_, j)) in by.into_iter().enumerate() {
        if let Some(o) = order.get_mut(j) {
            *o = place;
        }
    }
    order
}

/// The managed animators giving emphasised words room (name prefix).
pub const EMPHASIS_ROOM: &str = "Caption Emphasis Room";

/// Whether `name` is one [`emphasis_room`] builds: [`EMPHASIS_ROOM`], ` Left ` or
/// ` Right `, a word index, then optionally ` (n)` ([`room_run_name`]). The sync finds a caption's
/// rooms by their uids (`CaptionMeta::rooms`); this is for files from before that.
pub fn is_emphasis_room(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(EMPHASIS_ROOM) else { return false };
    let Some(rest) = rest.strip_prefix(" Left ").or_else(|| rest.strip_prefix(" Right ")) else { return false };
    let (i, run) = rest.split_at(rest.bytes().take_while(u8::is_ascii_digit).count());
    !i.is_empty() && (i == "0" || !i.starts_with('0')) && i.parse::<usize>().is_ok() && is_room_run(run, "")
}

/// Room for emphasised words drawn larger. Emphasis scales a word about its own
/// centre (Anchor Point Grouping > Word) and text layout doesn't widen its advance, so "then
/// battle" ran together as "therbattle". For each emphasised word `i` the words drawn left of it
/// on its line move left and the words drawn right of it move right by half of what it grows
/// (`widths[i] x (scale - 100) %`), as [`supersize_room`] does for the spoken word: both gaps
/// stay whole and the line stays centred. `flags[i]` marks emphasised words, `lines[i]` is word
/// `i`'s line and `widths[i]` its unscaled width in pixels. Static (no keys). Nothing when no word
/// grows or the lists don't match.
/// On a right-to-left line the words after the emphasised one sit on its left.
/// `order[i]`: where word `i` is drawn on its line ([`words_drawn_order`]); each
/// run of words drawn on one side of it gets its own animator ([`room_runs`]): `… Left i` /
/// `… Right i` for the first run before / after it, then `… Left i (2)`, … ([`room_run_name`]).
pub fn emphasis_room(ids: &mut build::Ids, flags: &[bool], widths: &[f64], lines: &[usize], order: &[usize], scale: f64) -> Vec<PropGroup> {
    let n = flags.len();
    let grow = (scale / 100.0 - 1.0).max(0.0);
    if n == 0 || widths.len() != n || lines.len() != n || grow <= 0.0 {
        return vec![];
    }
    let mut out = vec![];
    for i in (0..n).filter(|i| flags[*i]) {
        let rooms = room_runs(lines, order, i);
        let wi = widths.get(i).copied().unwrap_or(0.0);
        for (side_name, runs) in ["Left", "Right"].into_iter().zip(&rooms.sides) {
            for (k, &(a, b, side)) in runs.iter().enumerate() {
                let Some(mut p) = build::text_anim_prop(ids, "position") else { continue };
                p.value = Value::Vec3([f64::from(side) * wi * grow / 2.0, 0.0, 0.0]);
                let name = room_run_name(&format!("{EMPHASIS_ROOM} {side_name} {i}"), k);
                let mut g = build::text_animator(ids, &name, vec![p]);
                if let Some(sels) = g.sub_mut("selectors") {
                    sels.children.clear();
                    let mut r = word_range(ids, "Range Selector 1", vec![hold(Tick::ZERO, a as f64)], vec![hold(Tick::ZERO, b as f64)], false);
                    for path in ["start", "end"] {
                        if let Some(p) = r.prop_mut(path) {
                            p.keys.clear();
                        }
                    }
                    sels.children.push(r.into());
                }
                out.push(g);
            }
        }
    }
    out
}

/// The spoken word's look and motion (moved here from `sync::highlight_animators`, unchanged for
/// the four looks in earlier versions): Colour / Karaoke / Supersize / Glow on [`ACTIVE`], the Colour
/// look's dimmed future words on [`FUTURE`], and a Bounce or Shake on [`ACTIVE_MOTION`]: a Wiggly
/// selector intersected with the spoken word's range, seeded with `seed` (the caption's key).
pub fn active_animators(ids: &mut build::Ids, active: &ActiveWord, future: &WordLook, words: &[Word], seed: u64, font_px: f64) -> Vec<PropGroup> {
    active_animators_in(ids, active, future, words, seed, font_px, false)
}

/// [`active_animators`] for a caption of full-width text (`full_width`: a thinner glow).
pub fn active_animators_in(
    ids: &mut build::Ids,
    active: &ActiveWord,
    future: &WordLook,
    words: &[Word],
    seed: u64,
    font_px: f64,
    full_width: bool,
) -> Vec<PropGroup> {
    let glow_width = if full_width { GLOW_WIDTH_FULL } else { GLOW_WIDTH };
    let n = words.len();
    let kind = active.look();
    let motion = active.motion();
    if (kind == ActiveKind::None && motion.is_none()) || n == 0 {
        return vec![];
    }
    let mut out = vec![];
    if kind != ActiveKind::None {
        // Active word: [i, i + 1) from each word's start.
        let mut props = vec![];
        match kind {
            ActiveKind::Colour | ActiveKind::Karaoke => {
                if let Some(mut c) = build::text_anim_prop(ids, "fillColor") {
                    let a = active.colour;
                    c.value = Value::Color([a[0] as f64, a[1] as f64, a[2] as f64, a[3] as f64]);
                    props.push(c);
                }
            }
            ActiveKind::Supersize => {
                if let Some(mut s) = build::text_anim_prop(ids, "scale") {
                    let k = active.scale;
                    s.value = Value::Vec3([k, k, 100.0]);
                    props.push(s);
                }
                // And in the active colour when the theme says so.
                if active.tint {
                    props.extend(prop(ids, "fillColor", Value::Color(active.colour.map(f64::from))));
                }
            }
            ActiveKind::Glow => {
                // A stroke in the active colour round the spoken word (added to the theme's own).
                props.extend(prop(ids, "strokeColor", Value::Color(active.colour.map(f64::from))));
                props.extend(prop(ids, "strokeWidth", Value::Scalar((font_px * glow_width).max(1.0))));
            }
            // Box / Underline: the caption box style draws them (`look()` is None).
            ActiveKind::None | ActiveKind::Bounce | ActiveKind::Shake | ActiveKind::Box | ActiveKind::Underline => {}
        }
        let mut g = build::text_animator(ids, ACTIVE, props);
        let (start, end): (Vec<Keyframe>, Vec<Keyframe>) = if kind == ActiveKind::Karaoke {
            // The fill sweeps across the page's characters, word by word.
            let total: usize = words.iter().map(|t| t.chars + 1).sum::<usize>().max(1);
            let mut acc = 0usize;
            let mut ends = vec![hold(Tick::ZERO, 0.0)];
            for t in words {
                let a = acc;
                acc += t.chars + 1;
                let mut k0 = Keyframe::new(t.start, Value::Scalar(a as f64));
                k0.in_interp = Interp::Linear;
                let k1 = Keyframe::new(t.end.max(t.start + Tick(1)), Value::Scalar(acc.min(total) as f64));
                ends.push(k0);
                ends.push(k1);
            }
            ends.sort_by_key(|k| k.time);
            ends.dedup_by_key(|k| k.time);
            (vec![hold(Tick::ZERO, 0.0)], ends)
        } else {
            word_window(words)
        };
        if let Some(sels) = g.sub_mut("selectors") {
            sels.children.clear();
            sels.children.push(word_range(ids, "Range Selector 1", start, end, kind == ActiveKind::Karaoke).into());
        }
        out.push(g);
        // Words not spoken yet are dimmed: [i + 1, n).
        if kind == ActiveKind::Colour && future.opacity < 0.999 {
            let mut props = vec![];
            if let Some(mut o) = build::text_anim_prop(ids, "opacity") {
                o.value = Value::Scalar((future.opacity.clamp(0.0, 1.0) * 100.0) as f64);
                props.push(o);
            }
            let mut g = build::text_animator(ids, FUTURE, props);
            let mut s = vec![];
            let mut e = vec![];
            for (i, t) in words.iter().enumerate() {
                let k = if i == 0 { Tick::ZERO } else { t.start };
                s.push(hold(k, i as f64 + 1.0));
                e.push(hold(k, n as f64));
            }
            if let Some(sels) = g.sub_mut("selectors") {
                sels.children.clear();
                sels.children.push(word_range(ids, "Range Selector 1", s, e, false).into());
            }
            out.push(g);
        }
    }
    if let Some(m) = motion {
        let mut props = vec![];
        // Bounce hops up only (Min Amount 0); Shake jitters both ways and rocks.
        let (speed, min) = match m {
            Motion::Bounce => {
                props.extend(prop(ids, "position", Value::Vec3([0.0, -font_px * 0.2, 0.0])));
                (4.0, 0.0)
            }
            Motion::Shake => {
                props.extend(prop(ids, "position", Value::Vec3([font_px * 0.06, font_px * 0.04, 0.0])));
                props.extend(prop(ids, "rotation", Value::Scalar(6.0)));
                (12.0, -100.0)
            }
        };
        let (s, e) = word_window(words);
        let range = word_range(ids, "Range Selector 1", s, e, false);
        let mut wiggly = build::wiggly_selector(ids, "Wiggly Selector 1");
        for (path, v) in [
            ("basedOn", Value::Enum(2)),
            ("wigglesPerSecond", Value::Scalar(speed)),
            ("correlation", Value::Scalar(100.0)),
            ("minAmount", Value::Scalar(min)),
            ("randomSeed", Value::Scalar(seed as f64)),
        ] {
            if let Some(p) = wiggly.prop_mut(path) {
                p.value = v;
            }
        }
        out.push(animator(ids, ACTIVE_MOTION, props, Some(vec![range, wiggly])));
    }
    out
}

/// The managed animator giving emphasised words the theme's emphasis look.
pub const EMPHASIS: &str = "Caption Emphasis";

/// The theme's emphasis look (`look`: its colour and scale; a font weight is not an
/// animator property) on the words `flags` marks (`flags[i]`: word `i`, in the order of the text's
/// words). Several Range Selectors add up, one for each run of emphasised words. In Single word
/// mode each word is a Source Text key: `keys` are their start times (layer time) and the one
/// selector is keyed to the words of the keys that are emphasised. Nothing when no word is.
pub fn emphasis_animators(ids: &mut build::Ids, look: &effectcraft_project::caption_theme::Emphasis, flags: &[bool], keys: Option<&[Tick]>) -> Vec<PropGroup> {
    if !flags.contains(&true) {
        return vec![];
    }
    let mut props = vec![];
    if let Some(c) = look.colour {
        props.extend(prop(ids, "fillColor", Value::Color(c.map(f64::from))));
    }
    if (look.scale - 100.0).abs() > 0.01 {
        props.extend(prop(ids, "scale", Value::Vec3([look.scale, look.scale, 100.0])));
    }
    if props.is_empty() {
        return vec![];
    }
    let mut sels = vec![];
    match keys {
        // Single word: word 0 of each key; the range is [0, 1) while an emphasised key shows.
        Some(starts) => {
            let (mut s, mut e) = (vec![], vec![]);
            for (i, t) in starts.iter().enumerate() {
                let on = flags.get(i).copied().unwrap_or(false);
                let at = if i == 0 { Tick::ZERO } else { *t };
                s.push(hold(at, 0.0));
                e.push(hold(at, if on { 1.0 } else { 0.0 }));
            }
            s.dedup_by_key(|k| k.time);
            e.dedup_by_key(|k| k.time);
            sels.push(word_range(ids, "Range Selector 1", s, e, false));
        }
        None => {
            let mut i = 0;
            while i < flags.len() {
                if !flags[i] {
                    i += 1;
                    continue;
                }
                let j = (i..flags.len()).find(|k| !flags[*k]).unwrap_or(flags.len());
                // Static: one value, no keys.
                let mut r =
                    word_range(ids, &format!("Range Selector {}", sels.len() + 1), vec![hold(Tick::ZERO, i as f64)], vec![hold(Tick::ZERO, j as f64)], false);
                for path in ["start", "end"] {
                    if let Some(p) = r.prop_mut(path) {
                        p.keys.clear();
                    }
                }
                sels.push(r);
                i = j;
            }
        }
    }
    vec![animator(ids, EMPHASIS, props, Some(sels))]
}

/// What words still to come get: not drawn (0 %) or the theme's future-word opacity.
fn future_value(w: &WordIn, future: &WordLook) -> f64 {
    match w.future {
        FutureWords::Hidden => 0.0,
        FutureWords::Dimmed => f64::from(future.opacity.clamp(0.0, 1.0)) * 100.0,
    }
}

/// The opacity and the kind's own property a word comes in from (its look before it is spoken).
fn from_props(ids: &mut build::Ids, w: &WordIn, future: &WordLook, font_px: f64) -> Vec<effectcraft_project::Property> {
    let mut props = vec![];
    // A colour flip shows the words still to come in the flip colour (dimmed, if asked).
    if w.kind != WordKind::ColourFlip || w.future == FutureWords::Dimmed {
        props.extend(prop(ids, "opacity", Value::Scalar(future_value(w, future))));
    }
    let d = font_px * w.amount.clamp(0.0, 3.0);
    let own = match w.kind {
        WordKind::Rise => Some(("position", Value::Vec3([0.0, d, 0.0]))),
        WordKind::Drop => Some(("position", Value::Vec3([0.0, -d, 0.0]))),
        WordKind::Slide => Some(("position", Value::Vec3([d, 0.0, 0.0]))),
        WordKind::Blur => Some(("blur", Value::Vec2([d, d]))),
        WordKind::ColourFlip => Some(("fillColor", Value::Color(future.colour.unwrap_or([0.6, 0.6, 0.6, 1.0]).map(f64::from)))),
        _ => None,
    };
    if let Some((kind, v)) = own {
        props.extend(prop(ids, kind, v));
    }
    props
}

/// Pop's and Scale Bounce's scale over a word's `[0, 1]` (`amount`: the overshoot, percent).
fn pop_shape(kind: WordKind, amount: f64) -> Vec<(i64, i64, f64)> {
    if kind == WordKind::ScaleBounce {
        let a = amount.clamp(0.0, 60.0);
        vec![(0, 1, 30.0), (1, 2, 100.0 + a), (3, 4, 100.0 - a / 2.0), (1, 1, 100.0)]
    } else {
        vec![(0, 1, 85.0), (2, 3, 100.0 + amount.clamp(0.0, 30.0)), (1, 1, 100.0)]
    }
}

/// Scale keys popping each word in from its start over `len` (cut at the next word), holding
/// 100 % until the next word.
fn pop_keys(kind: WordKind, amount: f64, words: &[Word], len: Tick) -> Vec<Keyframe> {
    let mut keys: Vec<Keyframe> = vec![];
    for (i, w) in words.iter().enumerate() {
        let t0 = w.start.max(Tick::ZERO);
        // Settled a tick before the next word takes the window.
        let end = match words.get(i + 1) {
            Some(x) if x.start > t0 + Tick(1) => word_done(words, i, t0, len).min(x.start - Tick(1)),
            _ => word_done(words, i, t0, len),
        };
        let span = end - t0;
        let shape = pop_shape(kind, amount);
        let last = shape.len().saturating_sub(1);
        for (j, (num, den, v)) in shape.into_iter().enumerate() {
            let mut k = Keyframe::new(t0 + Tick(span.0.saturating_mul(num) / den.max(1)), Value::Vec3([v, v, 100.0]));
            if j == last {
                k.out_interp = Interp::Hold;
            }
            put(&mut keys, k);
        }
    }
    keys.sort_by_key(|k| k.time);
    keys
}

/// Start keys taking each word's characters (grapheme clusters) out of a `[Start, n)` selection
/// over `span(i, t0)` from the word's start (cut by the caller). `steps`: hold keys at cluster
/// boundaries (a cluster's characters switch together; its first shows at the word's start);
/// else a linear sweep reaching each cluster's end on time.
fn typing_keys(cx: &Words, span: impl Fn(usize, Tick) -> Tick, steps: bool) -> Vec<Keyframe> {
    let base_of = |sp: &CharSpan| if cx.single { 0.0 } else { sp.at as f64 };
    let mut keys: Vec<Keyframe> = vec![];
    if let Some(sp) = cx.spans.first() {
        keys.push(hold(Tick::ZERO, base_of(sp)));
    }
    let mut last: Option<Tick> = None;
    for (i, w) in cx.words.iter().enumerate() {
        let t0 = last.map_or(w.start, |l| w.start.max(l)).max(Tick::ZERO);
        let Some(sp) = cx.spans.get(i) else {
            // More spoken words than the text shows (a hidden token): show the rest with it.
            put(&mut keys, hold(t0, cx.chars as f64));
            break;
        };
        let base = base_of(sp);
        let total = span(i, t0).max(Tick(1));
        let k = sp.ends.len().max(1) as i64;
        if sp.ends.is_empty() {
            put(&mut keys, hold(t0, base));
        } else if steps {
            for (j, e) in sp.ends.iter().enumerate() {
                let t = t0 + Tick(total.0.saturating_mul(j as i64) / k);
                put(&mut keys, hold(t, base + *e as f64));
            }
        } else {
            put(&mut keys, Keyframe::new(t0, Value::Scalar(base)));
            let n = sp.ends.len();
            for (j, e) in sp.ends.iter().enumerate() {
                let mut kf = Keyframe::new(t0 + Tick(total.0.saturating_mul(j as i64 + 1) / k), Value::Scalar(base + *e as f64));
                if j + 1 == n {
                    // In until the next word starts.
                    kf.out_interp = Interp::Hold;
                }
                put(&mut keys, kf);
            }
        }
        last = Some(t0 + total);
    }
    keys.sort_by_key(|k| k.time);
    keys
}

/// Each word coming in as it is spoken: `name` is [`WORD_IN`], or the quote reveal's name
/// for a reveal theme (whose Rise builds exactly what the quote reveal built). Words still to
/// come are not drawn or dimmed (`w.future`, `future.opacity`).
/// - Fade, Rise, Drop, Slide, Blur, Colour flip: a Range selector over words whose Start steps
///   one word per spoken word, eased over `frames` (smoothness 100 %), applying the kind's look
///   before it is spoken.
/// - Pop, Scale bounce: the word shows at once and pops through its overshoot ([`WORD_POP`]: a
///   scale keyed at each word's start on a window selecting that word alone).
/// - Typewriter: the word's characters are typed out over `frames` (hold keys at grapheme
///   cluster boundaries).
///
/// Single word: each Source Text key is the word ([`single_word_in`]).
pub fn word_animator(ids: &mut build::Ids, name: &str, w: &WordIn, future: &WordLook, cx: &Words) -> Vec<PropGroup> {
    let n = cx.words.len();
    if w.kind == WordKind::None || n == 0 {
        return vec![];
    }
    if cx.single {
        return single_word_in(ids, w, future, cx).into_iter().collect();
    }
    let len = frames_len(cx.one, w.frames.max(1));
    match w.kind {
        WordKind::None => vec![],
        WordKind::Typewriter => {
            let props: Vec<_> = prop(ids, "opacity", Value::Scalar(future_value(w, future))).into_iter().collect();
            let start = typing_keys(cx, |i, t0| word_done(cx.words, i, t0, len) - t0, true);
            let sel = index_selector(ids, false, 0.0, (0.0, start), (cx.chars as f64, vec![]));
            vec![animator(ids, name, props, Some(vec![sel]))]
        }
        WordKind::Pop | WordKind::ScaleBounce => {
            // Words still to come: [i + 1, n) from word i's start.
            let mut start = vec![hold(Tick::ZERO, 0.0)];
            for (i, wd) in cx.words.iter().enumerate() {
                put(&mut start, hold(wd.start.max(Tick::ZERO), i as f64 + 1.0));
            }
            start.sort_by_key(|k| k.time);
            let props: Vec<_> = prop(ids, "opacity", Value::Scalar(future_value(w, future))).into_iter().collect();
            let sel = index_selector(ids, true, 0.0, (0.0, start), (n as f64, vec![]));
            let main = animator(ids, name, props, Some(vec![sel]));
            let mut pop_props = vec![];
            if let Some(mut s) = build::text_anim_prop(ids, "scale") {
                s.value = Value::Vec3([100.0, 100.0, 100.0]);
                s.keys = pop_keys(w.kind, w.amount, cx.words, len);
                pop_props.push(s);
            }
            let (s, e) = word_window(cx.words);
            let win = word_range(ids, "Range Selector 1", s, e, false);
            vec![main, animator(ids, WORD_POP, pop_props, Some(vec![win]))]
        }
        WordKind::Fade | WordKind::Rise | WordKind::Drop | WordKind::Slide | WordKind::Blur | WordKind::ColourFlip => {
            // Built as the quote reveal was (quote captions): its keys, its ids'
            // order, its selector.
            let props = from_props(ids, w, future, cx.font_px);
            let mut g = build::text_animator(ids, name, props);
            let mut keys: Vec<Keyframe> = vec![];
            let mut last: Option<Tick> = None;
            for (i, wd) in cx.words.iter().enumerate() {
                let t0 = last.map_or(wd.start, |l| wd.start.max(l));
                let t1 = word_done(cx.words, i, t0, len);
                if last != Some(t0) {
                    keys.push(Keyframe::new(t0, Value::Scalar(i as f64)));
                }
                if matches!(w.ease, Ease::In | Ease::InOut)
                    && let Some(k) = keys.last_mut()
                {
                    k.out_interp = Interp::Bezier;
                }
                let mut k1 = Keyframe::new(t1, Value::Scalar(i as f64 + 1.0));
                match w.ease {
                    // Fast off the mark, settling into place.
                    Ease::Out | Ease::Back => {
                        k1.in_interp = Interp::Bezier;
                        k1.in_ease = vec![KeyEase { speed: 0.0, influence: 0.75 }];
                    }
                    Ease::InOut => k1.in_interp = Interp::Bezier,
                    Ease::Linear | Ease::In => {}
                }
                keys.push(k1);
                last = Some(t1);
            }
            let mut sel = build::range_selector(ids, "Range Selector 1");
            for (path, v) in [
                ("advanced/units", Value::Enum(1)),
                ("advanced/basedOn", Value::Enum(2)),
                ("advanced/smoothness", Value::Scalar(100.0)),
                ("end", Value::Scalar(n as f64)),
            ] {
                if let Some(p) = sel.prop_mut(path) {
                    p.keys.clear();
                    p.value = v;
                }
            }
            if let Some(p) = sel.prop_mut("start") {
                p.value = Value::Scalar(0.0);
                p.keys = keys;
            }
            if let Some(sels) = g.sub_mut("selectors") {
                sels.children.clear();
                sels.children.push(sel.into());
            }
            vec![g]
        }
    }
}

/// Word In on a single-word caption: each Source Text key is the word, so the whole text comes
/// in at each key. Pop is the layer's scale keys (`sync`, the old word pop): nothing here.
fn single_word_in(ids: &mut build::Ids, w: &WordIn, future: &WordLook, cx: &Words) -> Option<PropGroup> {
    let len = frames_len(cx.one, w.frames.max(1));
    match w.kind {
        WordKind::None | WordKind::Pop => None,
        WordKind::Typewriter => {
            let props: Vec<_> = prop(ids, "opacity", Value::Scalar(future_value(w, future))).into_iter().collect();
            let start = typing_keys(cx, |i, t0| word_done(cx.words, i, t0, len) - t0, true);
            let sel = index_selector(ids, false, 0.0, (0.0, start), (cx.chars as f64, vec![]));
            Some(animator(ids, WORD_IN, props, Some(vec![sel])))
        }
        WordKind::ScaleBounce => {
            let mut s = build::text_anim_prop(ids, "scale")?;
            s.value = Value::Vec3([100.0, 100.0, 100.0]);
            s.keys = pop_keys(w.kind, w.amount, cx.words, len);
            Some(animator(ids, WORD_IN, vec![s], None))
        }
        WordKind::Fade | WordKind::Rise | WordKind::Drop | WordKind::Slide | WordKind::Blur | WordKind::ColourFlip => {
            let props = from_props(ids, w, future, cx.font_px);
            // The selector's Amount: 100 % at each word's start, 0 once it is in (held there
            // until the next word).
            let mut amount: Vec<Keyframe> = vec![];
            for (i, wd) in cx.words.iter().enumerate() {
                let t0 = wd.start.max(Tick::ZERO);
                let t1 = word_done(cx.words, i, t0, len);
                let mut k0 = Keyframe::new(t0, Value::Scalar(100.0));
                if matches!(w.ease, Ease::In | Ease::InOut) {
                    k0.out_interp = Interp::Bezier;
                }
                let mut k1 = Keyframe::new(t1, Value::Scalar(0.0));
                if matches!(w.ease, Ease::Out | Ease::Back | Ease::InOut) {
                    settle(&mut k1);
                }
                k1.out_interp = Interp::Hold;
                put(&mut amount, k0);
                put(&mut amount, k1);
            }
            amount.sort_by_key(|k| k.time);
            let mut sel = build::range_selector(ids, "Range Selector 1");
            if let Some(p) = sel.prop_mut("advanced/amount") {
                p.value = Value::Scalar(100.0);
                p.keys = amount;
            }
            Some(animator(ids, WORD_IN, props, Some(vec![sel])))
        }
    }
}

/// Characters animated as their words are spoken (from the Typewriter, Scramble and Drop In
/// presets' properties): each word's characters run from its start to its end (cut at the next
/// word), at most `frames` a grapheme cluster. Typewriter and Scramble-in switch whole clusters
/// (hold keys at cluster boundaries); Drop sweeps through them. Scramble's Wiggly selector is
/// seeded with `seed` (the caption's key).
pub fn char_animator(ids: &mut build::Ids, ch: &CharAnim, cx: &Words, seed: u64) -> Option<PropGroup> {
    if ch.kind == CharKind::None || cx.words.is_empty() {
        return None;
    }
    let per = frames_len(cx.one, ch.frames.max(1));
    let span = |i: usize, t0: Tick| {
        let Some(w) = cx.words.get(i) else { return Tick(1) };
        let end = cx.words.get(i + 1).map_or(w.end, |x| x.start.min(w.end));
        let k = cx.spans.get(i).map_or(1, |s| s.ends.len().max(1));
        (end - t0).min(Tick(per.0.saturating_mul(k as i64)))
    };
    let n = cx.chars as f64;
    let px = cx.font_px;
    match ch.kind {
        CharKind::None => None,
        CharKind::Typewriter => {
            let props: Vec<_> = prop(ids, "opacity", Value::Scalar(0.0)).into_iter().collect();
            let sel = index_selector(ids, false, 0.0, (0.0, typing_keys(cx, span, true)), (n, vec![]));
            Some(animator(ids, CHARACTERS, props, Some(vec![sel])))
        }
        CharKind::ScrambleIn => {
            // Characters still to come show other letters, cycling (Character Offset through a
            // Wiggly selector) until their moment.
            let mut props = build::text_anim_props(ids, "characterOffset", false);
            if let Some(p) = props.last_mut() {
                p.value = Value::Scalar(12.0);
            }
            let sel = index_selector(ids, false, 0.0, (0.0, typing_keys(cx, span, true)), (n, vec![]));
            let mut wiggly = build::wiggly_selector(ids, "Wiggly Selector 2");
            for (path, v) in [("wigglesPerSecond", Value::Scalar(8.0)), ("correlation", Value::Scalar(0.0)), ("randomSeed", Value::Scalar(seed as f64))] {
                if let Some(p) = wiggly.prop_mut(path) {
                    p.value = v;
                }
            }
            Some(animator(ids, CHARACTERS, props, Some(vec![sel, wiggly])))
        }
        CharKind::Drop => {
            let mut props = vec![];
            props.extend(prop(ids, "position", Value::Vec3([0.0, -px * 0.6, 0.0])));
            props.extend(prop(ids, "rotation", Value::Scalar(-8.0)));
            props.extend(prop(ids, "opacity", Value::Scalar(0.0)));
            let sel = index_selector(ids, false, 100.0, (0.0, typing_keys(cx, span, false)), (n, vec![]));
            Some(animator(ids, CHARACTERS, props, Some(vec![sel])))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(words: &[Tick]) -> Page<'_> {
        Page {
            dur: Tick(30 * 1000),
            one: Tick(1000),
            w: 1920,
            h: 1080,
            rest: [960.0, 900.0, 0.0],
            font_px: 60.0,
            chars: 20,
            words,
            pop_amount: 3,
            single_word: false,
        }
    }

    fn at(keys: &[Keyframe], t: i64, spatial: bool) -> Value {
        effectcraft_keyframe::evaluate(keys, Tick(t), spatial).unwrap_or(Value::Scalar(f64::NAN))
    }

    fn sel_keys(g: &PropGroup, path: &str) -> Vec<Keyframe> {
        let sel = g.sub("selectors").and_then(|s| s.children.iter().find_map(|c| c.as_group()));
        sel.and_then(|s| s.prop(path)).map(|p| p.keys.clone()).unwrap_or_default()
    }

    #[test]
    fn anim_slides_start_away_and_rest_in_place() {
        let p = page(&[]);
        for (kind, d) in
            [(PageKind::SlideUp, [0.0, 43.2]), (PageKind::SlideDown, [0.0, -43.2]), (PageKind::SlideLeft, [76.8, 0.0]), (PageKind::SlideRight, [-76.8, 0.0])]
        {
            let k = page_animator(&mut build::Ids(&mut 1), kind, Dir::In, 6, Ease::Linear, &p);
            assert_eq!(k.fade, Some(Tick(6000)), "{kind:?}");
            let v = at(&k.position, 0, true);
            let Value::Vec3(v) = v else { panic!("{kind:?}") };
            assert!((v[0] - 960.0 - d[0]).abs() < 1e-6 && (v[1] - 900.0 - d[1]).abs() < 1e-6, "{kind:?} {v:?}");
            assert_eq!(at(&k.position, 6000, true), Value::Vec3([960.0, 900.0, 0.0]), "{kind:?}");
            // Out plays it backwards: at rest until the out starts, away at the end.
            let o = page_animator(&mut build::Ids(&mut 1), kind, Dir::Out, 6, Ease::Linear, &p);
            assert_eq!(at(&o.position, 24_000, true), Value::Vec3([960.0, 900.0, 0.0]), "{kind:?}");
            let Value::Vec3(e) = at(&o.position, 30_000, true) else { panic!() };
            assert!((e[0] - 960.0 - d[0]).abs() < 1e-6 && (e[1] - 900.0 - d[1]).abs() < 1e-6, "{kind:?} out {e:?}");
        }
    }

    fn vec3(v: Value) -> [f64; 3] {
        match v {
            Value::Vec3(a) => a,
            other => panic!("{other:?}"),
        }
    }

    fn scalar(v: Value) -> f64 {
        match v {
            Value::Scalar(a) => a,
            other => panic!("{other:?}"),
        }
    }

    /// Keyframe interpolation is floating point (`1.5000000000000009` for the middle of `0..3`):
    /// a key's value is compared to a tolerance, not bit for bit.
    fn assert_near(got: f64, want: f64, what: impl std::fmt::Display) {
        assert!((got - want).abs() < 1e-9, "{what}: {got} != {want}");
    }

    fn pair(kind: TransitionKind, dir: Dir, p: &Page, len: i64) -> PageKeys {
        transition_pair(&mut build::Ids(&mut 1), kind, dir, Ease::Linear, p, Tick(len))
    }

    /// Each kind's two sides at the start, middle and end of the overlap (the in
    /// side over the first 6 frames of the incoming page, the out side over the last 6 of the
    /// outgoing one: the same stretch of the comp).
    #[test]
    fn transition_pair_keys_for_each_kind() {
        let words = [Tick(0), Tick(10_000), Tick(20_000)];
        let p = page(&words);
        let rest = [960.0, 900.0, 0.0];
        assert_eq!(pair(TransitionKind::Cut, Dir::In, &p, 6000), PageKeys::default());
        assert_eq!(pair(TransitionKind::Crossfade, Dir::Out, &p, 0), PageKeys::default(), "no length, no transition");
        // Crossfade: opacity only.
        for dir in [Dir::In, Dir::Out] {
            let k = pair(TransitionKind::Crossfade, dir, &p, 6000);
            assert_eq!(k.fade, Some(Tick(6000)));
            assert!(k.position.is_empty() && k.scale.is_empty() && k.animator.is_none());
        }
        // Push Up: 6 % of the height (64.8 px); in from below, out to above, both at rest outside.
        let (i, o) = (pair(TransitionKind::PushUp, Dir::In, &p, 6000), pair(TransitionKind::PushUp, Dir::Out, &p, 6000));
        assert_eq!((i.fade, o.fade), (Some(Tick(6000)), Some(Tick(6000))));
        for (t, dy) in [(0, 64.8), (3000, 32.4), (6000, 0.0)] {
            let v = vec3(at(&i.position, t, true));
            assert!((v[0] - rest[0]).abs() < 1e-6 && (v[1] - rest[1] - dy).abs() < 1e-6, "push up in at {t}: {v:?}");
        }
        for (t, dy) in [(24_000, 0.0), (27_000, -32.4), (30_000, -64.8)] {
            let v = vec3(at(&o.position, t, true));
            assert!((v[1] - rest[1] - dy).abs() < 1e-6, "push up out at {t}: {v:?}");
        }
        assert_eq!(at(&i.position, 20_000, true), Value::Vec3(rest), "at rest after the in");
        // Slide: both go left (the in comes from the right by 6 % of the width, the out leaves left).
        let (i, o) = (pair(TransitionKind::Slide, Dir::In, &p, 6000), pair(TransitionKind::Slide, Dir::Out, &p, 6000));
        assert!((vec3(at(&i.position, 0, true))[0] - rest[0] - 115.2).abs() < 1e-6);
        assert!((vec3(at(&i.position, 3000, true))[0] - rest[0] - 57.6).abs() < 1e-6);
        assert!((vec3(at(&o.position, 30_000, true))[0] - rest[0] + 115.2).abs() < 1e-6);
        assert!((vec3(at(&o.position, 24_000, true))[0] - rest[0]).abs() < 1e-6);
        // Scale Through: the new page grows 70 -> 100 %, the old one 100 -> 140 %.
        let (i, o) = (pair(TransitionKind::ScaleThrough, Dir::In, &p, 6000), pair(TransitionKind::ScaleThrough, Dir::Out, &p, 6000));
        for (t, s) in [(0, 70.0), (3000, 85.0), (6000, 100.0)] {
            assert!((vec3(at(&i.scale, t, false))[0] - s).abs() < 1e-6, "scale in at {t}");
        }
        for (t, s) in [(24_000, 100.0), (27_000, 120.0), (30_000, 140.0)] {
            assert!((vec3(at(&o.scale, t, false))[0] - s).abs() < 1e-6, "scale out at {t}");
        }
        assert!(i.fade.is_some() && o.fade.is_some());
        // Blur Through: a fade and a blur animator (0.3 of the font size: 18 px).
        let blur = |k: &PageKeys| k.animator.as_ref().and_then(|g| g.sub("properties")).and_then(|p| p.get("blur")).map(|p| p.keys.clone()).unwrap_or_default();
        let (i, o) = (pair(TransitionKind::BlurThrough, Dir::In, &p, 6000), pair(TransitionKind::BlurThrough, Dir::Out, &p, 6000));
        assert!(i.fade.is_some() && o.fade.is_some());
        assert_eq!(i.animator.as_ref().map(|g| g.name.as_str()), Some(PAGE_IN));
        assert_eq!(o.animator.as_ref().map(|g| g.name.as_str()), Some(PAGE_OUT));
        for (t, b) in [(0, 18.0), (3000, 9.0), (6000, 0.0)] {
            assert!(matches!(at(&blur(&i), t, false), Value::Vec2(v) if (v[0] - b).abs() < 1e-6), "blur in at {t}");
        }
        for (t, b) in [(24_000, 0.0), (27_000, 9.0), (30_000, 18.0)] {
            assert!(matches!(at(&blur(&o), t, false), Value::Vec2(v) if (v[0] - b).abs() < 1e-6), "blur out at {t}");
        }
        // Flow: no fade (the words fade themselves); the selector sweeps the three words over the overlap.
        let (i, o) = (pair(TransitionKind::Flow, Dir::In, &p, 6000), pair(TransitionKind::Flow, Dir::Out, &p, 6000));
        assert!(i.fade.is_none() && o.fade.is_none());
        let (gi, go) = (i.animator.expect("in animator"), o.animator.expect("out animator"));
        assert_eq!((gi.name.as_str(), go.name.as_str()), (PAGE_IN, PAGE_OUT));
        let start = sel_keys(&gi, "start");
        for (t, want) in [(0, 0.0), (3000, 1.5), (6000, 3.0)] {
            assert_near(scalar(at(&start, t, false)), want, format!("flow in start at {t}"));
        }
        let end = sel_keys(&go, "end");
        for (t, want) in [(24_000, 0.0), (27_000, 1.5), (30_000, 3.0)] {
            assert_near(scalar(at(&end, t, false)), want, format!("flow out end at {t}"));
        }
        // The words fly in from the right and out to the left, hidden while off.
        let props = |g: &PropGroup, m: &str| g.sub("properties").and_then(|p| p.get(m)).map(|p| p.value.clone());
        for (g, x) in [(&gi, 115.2), (&go, -115.2)] {
            let Some(Value::Vec3(v)) = props(g, "position") else { panic!("no position") };
            assert_near(v[0], x, "fly offset (16 percent of the width)");
            assert_eq!(v[1..], [0.0, 0.0]);
        }
        assert_eq!(props(&gi, "opacity"), Some(Value::Scalar(0.0)));
        // A single-word page has no words to flow: it crossfades.
        let one = Page { single_word: true, ..p };
        let k = pair(TransitionKind::Flow, Dir::In, &one, 6000);
        assert_eq!((k.fade, k.animator), (Some(Tick(6000)), None));
        // The length is capped at a third of the page; the same on both sides.
        let k = pair(TransitionKind::Crossfade, Dir::In, &p, 20_000);
        assert_eq!(k.fade, Some(Tick(10_000)));
        let k = pair(TransitionKind::PushUp, Dir::Out, &p, 20_000);
        assert_eq!(k.position.first().map(|x| x.time), Some(Tick(20_000)));
    }

    #[test]
    fn anim_lengths_are_capped_at_a_third_of_the_page() {
        let p = page(&[]);
        let k = page_animator(&mut build::Ids(&mut 1), PageKind::Fade, Dir::In, 60, Ease::Linear, &p);
        assert_eq!(k.fade, Some(Tick(10_000)));
        assert_eq!(page_animator(&mut build::Ids(&mut 1), PageKind::Fade, Dir::In, 0, Ease::Linear, &p), PageKeys::default());
        assert_eq!(page_animator(&mut build::Ids(&mut 1), PageKind::Cut, Dir::Out, 9, Ease::Linear, &p), PageKeys::default());
    }

    #[test]
    fn anim_old_pop_and_slide_up_keys_are_kept() {
        let p = page(&[]);
        // Pop (linear): 90 → 103 at 3/5 → 100, no fade in.
        let k = page_animator(&mut build::Ids(&mut 1), PageKind::Pop, Dir::In, 5, Ease::Linear, &p);
        assert_eq!(k.fade, None);
        let times: Vec<i64> = k.scale.iter().map(|k| k.time.0).collect();
        assert_eq!(times, vec![0, 3000, 5000]);
        assert_eq!(k.scale[1].value, Value::Vec3([103.0, 103.0, 100.0]));
        assert!(k.scale.iter().all(|k| k.in_interp == Interp::Linear && k.out_interp == Interp::Linear));
        // Slide Up eased in: the first key leaves gently, the second arrives linearly.
        let k = page_animator(&mut build::Ids(&mut 1), PageKind::SlideUp, Dir::In, 4, Ease::In, &p);
        assert_eq!(k.position.len(), 2);
        assert_eq!((k.position[0].out_interp, k.position[1].in_interp), (Interp::Bezier, Interp::Linear));
        assert!(k.position[0].out_ease.is_empty());
    }

    #[test]
    fn anim_back_overshoots_and_settles() {
        let p = page(&[]);
        let k = page_animator(&mut build::Ids(&mut 1), PageKind::ScaleIn, Dir::In, 10, Ease::Back, &p);
        assert_eq!(k.scale.len(), 3);
        let Value::Vec3(o) = &k.scale[1].value else { panic!() };
        assert!(o[0] > 100.0, "{o:?}");
        assert_eq!(k.scale[2].in_interp, Interp::Bezier);
    }

    #[test]
    fn anim_character_kinds_sweep_the_selector() {
        let p = page(&[]);
        for kind in [PageKind::Wipe, PageKind::BlurIn, PageKind::Typewriter] {
            let k = page_animator(&mut build::Ids(&mut 1), kind, Dir::In, 10, Ease::Linear, &p);
            assert_eq!((k.fade, k.scale.len(), k.position.len()), (None, 0, 0), "{kind:?}");
            let g = k.animator.unwrap();
            assert_eq!(g.name, PAGE_IN);
            let start = sel_keys(&g, "start");
            assert_eq!(at(&start, 0, false), Value::Scalar(0.0), "{kind:?}");
            assert_eq!(at(&start, 5000, false), Value::Scalar(10.0), "{kind:?}");
            assert_eq!(at(&start, 10_000, false), Value::Scalar(20.0), "{kind:?}");
            let o = page_animator(&mut build::Ids(&mut 1), kind, Dir::Out, 10, Ease::Linear, &p).animator.unwrap();
            assert_eq!(o.name, PAGE_OUT);
            let start = sel_keys(&o, "start");
            assert_eq!(at(&start, 20_000, false), Value::Scalar(20.0), "{kind:?} out");
            assert_eq!(at(&start, 30_000, false), Value::Scalar(0.0), "{kind:?} out");
        }
    }

    #[test]
    fn anim_build_follows_the_words_and_words_out_takes_them() {
        let words = [Tick(0), Tick(8000), Tick(16_000)];
        let p = page(&words);
        let g = page_animator(&mut build::Ids(&mut 1), PageKind::Build, Dir::In, 2, Ease::Linear, &p).animator.unwrap();
        let start = sel_keys(&g, "start");
        assert_eq!(at(&start, 2000, false), Value::Scalar(1.0));
        assert_eq!(at(&start, 7000, false), Value::Scalar(1.0));
        assert_eq!(at(&start, 12_000, false), Value::Scalar(2.0));
        assert_eq!(at(&start, 29_000, false), Value::Scalar(3.0));
        let g = page_animator(&mut build::Ids(&mut 1), PageKind::WordsOut, Dir::Out, 6, Ease::Linear, &p).animator.unwrap();
        let end = sel_keys(&g, "end");
        assert_eq!(at(&end, 24_000, false), Value::Scalar(0.0));
        assert_near(scalar(at(&end, 27_000, false)), 1.5, "words out, half-way");
        assert_eq!(at(&end, 30_000, false), Value::Scalar(3.0));
        // Words out doesn't come in; single-word pages fade instead.
        assert_eq!(page_animator(&mut build::Ids(&mut 1), PageKind::WordsOut, Dir::In, 6, Ease::Linear, &p), PageKeys::default());
        let single = Page { single_word: true, ..p };
        assert_eq!(page_animator(&mut build::Ids(&mut 1), PageKind::Build, Dir::In, 6, Ease::Linear, &single).fade, Some(Tick(6000)));
    }

    #[test]
    fn anim_past_words_end_follows_the_spoken_word() {
        let words = [Tick(0), Tick(8000), Tick(16_000), Tick(24_000)];
        let past = PastWords { kind: PastKind::Dim, amount: 40.0, colour: None, frames: 0 };
        let g = past_animator(&mut build::Ids(&mut 1), &past, &words, Tick(1000), false).unwrap();
        assert_eq!(g.name, PAST);
        let end = sel_keys(&g, "end");
        // While the third word is spoken, the first two are past.
        assert_eq!(at(&end, 4000, false), Value::Scalar(0.0));
        assert_eq!(at(&end, 12_000, false), Value::Scalar(1.0));
        assert_eq!(at(&end, 17_000, false), Value::Scalar(2.0));
        assert!(past_animator(&mut build::Ids(&mut 1), &PastWords::default(), &words, Tick(1000), false).is_none());
        assert!(past_animator(&mut build::Ids(&mut 1), &past, &words, Tick(1000), true).is_none());
    }

    #[test]
    fn anim_idle_is_seeded_and_off_by_default() {
        assert!(idle_animator(&mut build::Ids(&mut 1), &Idle::default(), 1, 60.0).is_none());
        assert_eq!(seed_of("abc"), seed_of("abc"));
        assert_ne!(seed_of("abc"), seed_of("abd"));
        let g = idle_animator(&mut build::Ids(&mut 1), &Idle { kind: IdleKind::Float, amount: 10.0, speed: 2.0 }, 42, 60.0).unwrap();
        assert_eq!(g.name, IDLE);
        let w = g.sub("selectors").and_then(|s| s.children.iter().filter_map(|c| c.as_group()).nth(1)).unwrap();
        assert_eq!(w.prop("randomSeed").map(|p| p.value.clone()), Some(Value::Scalar(42.0)));
        assert_eq!(w.prop("wigglesPerSecond").map(|p| p.value.clone()), Some(Value::Scalar(2.0)));
    }

    fn words3() -> Vec<Word> {
        // "one two three": spoken at 0, 8 and 16 frames (a frame = 1000 ticks here).
        vec![
            Word { start: Tick(0), end: Tick(6000), chars: 3 },
            Word { start: Tick(8000), end: Tick(14_000), chars: 3 },
            Word { start: Tick(16_000), end: Tick(26_000), chars: 5 },
        ]
    }

    fn cx<'a>(words: &'a [Word], spans: &'a [CharSpan], chars: usize) -> Words<'a> {
        Words { words, spans, chars, one: Tick(1000), font_px: 60.0, single: false }
    }

    fn props_of(g: &PropGroup) -> Vec<String> {
        g.sub("properties").map(|p| p.props().map(|x| x.match_id.clone()).collect()).unwrap_or_default()
    }

    fn sel_n(g: &PropGroup, n: usize) -> PropGroup {
        g.sub("selectors").and_then(|s| s.children.iter().filter_map(|c| c.as_group()).nth(n)).cloned().unwrap()
    }

    fn scalar_at(keys: &[Keyframe], t: i64) -> f64 {
        match at(keys, t, false) {
            Value::Scalar(v) => v,
            _ => f64::NAN,
        }
    }

    /// The quote reveal as `sync::quote_animator` built it in earlier versions (its code, on words).
    fn old_quote_animator(ids: &mut build::Ids, starts: &[Tick], font_px: f64, rv_rise: f64, rv_frames: u8, one: Tick) -> PropGroup {
        let n = starts.len();
        let rise = font_px * rv_rise.clamp(0.0, 3.0);
        let mut props = vec![];
        if let Some(mut o) = build::text_anim_prop(ids, "opacity") {
            o.value = Value::Scalar(0.0);
            props.push(o);
        }
        if let Some(mut p) = build::text_anim_prop(ids, "position") {
            p.value = Value::Vec3([0.0, rise, 0.0]);
            props.push(p);
        }
        let mut g = build::text_animator(ids, "Caption Quote Reveal", props);
        let reveal = Tick(one.0.saturating_mul(rv_frames.max(1) as i64));
        let mut keys: Vec<Keyframe> = vec![];
        let mut last: Option<Tick> = None;
        for (i, &t) in starts.iter().enumerate() {
            let t0 = last.map_or(t, |l| t.max(l));
            let next = starts.get(i + 1).copied().unwrap_or(t0 + reveal).max(t0);
            let t1 = (t0 + reveal).min(next).max(t0 + Tick(1));
            if last != Some(t0) {
                keys.push(Keyframe::new(t0, Value::Scalar(i as f64)));
            }
            let mut k1 = Keyframe::new(t1, Value::Scalar(i as f64 + 1.0));
            k1.in_interp = Interp::Bezier;
            k1.in_ease = vec![KeyEase { speed: 0.0, influence: 0.75 }];
            keys.push(k1);
            last = Some(t1);
        }
        let mut sel = build::range_selector(ids, "Range Selector 1");
        for (path, v) in [
            ("advanced/units", Value::Enum(1)),
            ("advanced/basedOn", Value::Enum(2)),
            ("advanced/smoothness", Value::Scalar(100.0)),
            ("end", Value::Scalar(n as f64)),
        ] {
            if let Some(p) = sel.prop_mut(path) {
                p.keys.clear();
                p.value = v;
            }
        }
        if let Some(p) = sel.prop_mut("start") {
            p.value = Value::Scalar(0.0);
            p.keys = keys;
        }
        if let Some(sels) = g.sub_mut("selectors") {
            sels.children.clear();
            sels.children.push(sel.into());
        }
        g
    }

    /// The migrated quote reveal (a quote theme's Word In: Rise from its reveal) builds the very
    /// animator the quote reveal built, uids included, also when words share a start.
    #[test]
    fn migrated_reveal_builds_the_old_quote_animator() {
        use effectcraft_project::caption_theme::{CaptionTheme, Reveal};
        let mut th = CaptionTheme::default();
        th.animation.reveal = Some(Reveal { rise: 0.45, frames: 5 });
        let w = th.animation.effective_word_in();
        for starts in [vec![Tick(0), Tick(8000), Tick(16_000)], vec![Tick(500), Tick(2000), Tick(2000), Tick(2100)], vec![Tick(0)]] {
            let words: Vec<Word> = starts.iter().map(|&s| Word { start: s, end: s + Tick(3000), chars: 4 }).collect();
            let (mut a, mut b) = (40u64, 40u64);
            let old = old_quote_animator(&mut build::Ids(&mut a), &starts, 72.0, 0.45, 5, Tick(1000));
            let c = Words { font_px: 72.0, ..cx(&words, &[], 0) };
            let new = word_animator(&mut build::Ids(&mut b), "Caption Quote Reveal", &w, &WordLook::default(), &c);
            assert_eq!(new, vec![old], "{starts:?}");
            assert_eq!(a, b, "the same ids allocated");
        }
    }

    /// Each word kind's selector at each word start and `frames` later, and what it applies.
    #[test]
    fn word_in_kinds_key_each_word() {
        let words = words3();
        let spans = char_spans("one two three");
        let c = cx(&words, &spans, 13);
        let dim = WordLook { opacity: 0.4, colour: Some([0.2, 0.2, 0.2, 1.0]) };
        for kind in [WordKind::Fade, WordKind::Rise, WordKind::Drop, WordKind::Slide, WordKind::Blur, WordKind::ColourFlip] {
            let w = WordIn { kind, frames: 4, ease: Ease::Linear, amount: 0.5, future: FutureWords::Hidden };
            let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &dim, &c);
            assert_eq!(g.len(), 1, "{kind:?}");
            let g = &g[0];
            assert_eq!(g.name, WORD_IN);
            let start = sel_keys(g, "start");
            for (i, t0) in [0i64, 8000, 16_000].into_iter().enumerate() {
                assert_eq!(scalar_at(&start, t0), i as f64, "{kind:?} word {i} starts");
                assert_near(scalar_at(&start, t0 + 2000), i as f64 + 0.5, format!("{kind:?} half-way"));
                assert_eq!(scalar_at(&start, t0 + 4000), i as f64 + 1.0, "{kind:?} in");
            }
            let own = match kind {
                WordKind::Rise => Some(("position", Value::Vec3([0.0, 30.0, 0.0]))),
                WordKind::Drop => Some(("position", Value::Vec3([0.0, -30.0, 0.0]))),
                WordKind::Slide => Some(("position", Value::Vec3([30.0, 0.0, 0.0]))),
                WordKind::Blur => Some(("blur", Value::Vec2([30.0, 30.0]))),
                WordKind::ColourFlip => Some(("fillColor", Value::Color([0.2f32, 0.2, 0.2, 1.0].map(f64::from)))),
                _ => None,
            };
            if let Some((m, v)) = own {
                assert_eq!(g.sub("properties").and_then(|x| x.get(m)).map(|x| x.value.clone()), Some(v), "{kind:?}");
            }
            // Words still to come aren't drawn (a colour flip shows them in its colour).
            let p = props_of(g);
            assert_eq!(p.contains(&"opacity".to_string()), kind != WordKind::ColourFlip, "{kind:?} {p:?}");
        }
        // Dimmed: words to come at the future opacity.
        let w = WordIn { kind: WordKind::Fade, future: FutureWords::Dimmed, ..WordIn::default() };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &dim, &c).remove(0);
        let o = g.sub("properties").and_then(|x| x.get("opacity")).map(|x| x.value.clone());
        let Some(Value::Scalar(o)) = o else { panic!("{o:?}") };
        assert!((o - 40.0).abs() < 1e-4, "{o}");
        // None builds nothing.
        assert!(word_animator(&mut build::Ids(&mut 1), WORD_IN, &WordIn::default(), &dim, &c).is_empty());
    }

    /// Pop / Scale bounce: each word shows at once at its start and pops through its overshoot on
    /// a window selecting it alone, settled before the next word.
    #[test]
    fn word_pops_overshoot_on_their_own_word() {
        let words = words3();
        let spans = char_spans("one two three");
        let c = cx(&words, &spans, 13);
        let w = WordIn { kind: WordKind::Pop, frames: 3, ease: Ease::Linear, amount: 10.0, future: FutureWords::Hidden };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &WordLook::default(), &c);
        assert_eq!(g.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), [WORD_IN, WORD_POP]);
        let start = sel_keys(&g[0], "start");
        assert_eq!(scalar_at(&start, 7999), 1.0, "the second word is still to come");
        assert_eq!(scalar_at(&start, 8000), 2.0, "and shows at its start");
        let scale = g[1].sub("properties").and_then(|p| p.get("scale")).map(|p| p.keys.clone()).unwrap();
        assert_eq!(at(&scale, 8000, false), Value::Vec3([85.0, 85.0, 100.0]));
        assert_eq!(at(&scale, 10_000, false), Value::Vec3([110.0, 110.0, 100.0]));
        assert_eq!(at(&scale, 11_000, false), Value::Vec3([100.0, 100.0, 100.0]));
        assert_eq!(at(&scale, 15_000, false), Value::Vec3([100.0, 100.0, 100.0]), "held until the next word");
        let win = sel_n(&g[1], 0);
        let ws = win.prop("start").map(|p| p.keys.clone()).unwrap();
        let we = win.prop("end").map(|p| p.keys.clone()).unwrap();
        assert_eq!((scalar_at(&ws, 9000), scalar_at(&we, 9000)), (1.0, 2.0));
        // Scale bounce: from 30 %, past 100 + amount, under, settled.
        let w = WordIn { kind: WordKind::ScaleBounce, frames: 4, amount: 20.0, ..w };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &WordLook::default(), &c);
        let scale = g[1].sub("properties").and_then(|p| p.get("scale")).map(|p| p.keys.clone()).unwrap();
        assert_eq!(at(&scale, 16_000, false), Value::Vec3([30.0, 30.0, 100.0]));
        assert_eq!(at(&scale, 18_000, false), Value::Vec3([120.0, 120.0, 100.0]));
        assert_eq!(at(&scale, 19_000, false), Value::Vec3([90.0, 90.0, 100.0]));
        assert_eq!(at(&scale, 20_000, false), Value::Vec3([100.0, 100.0, 100.0]));
    }

    /// Word typewriter: each word's characters are typed out over `frames` from its start.
    #[test]
    fn word_typewriter_types_each_word() {
        let words = words3();
        let spans = char_spans("one two three");
        let c = cx(&words, &spans, 13);
        let w = WordIn { kind: WordKind::Typewriter, frames: 3, ..WordIn::default() };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &WordLook::default(), &c).remove(0);
        let start = sel_keys(&g, "start");
        // "two" is characters 4..7: hidden before its start, typed one a frame.
        assert_eq!(scalar_at(&start, 7999), 3.0);
        assert_eq!(scalar_at(&start, 8000), 5.0);
        assert_eq!(scalar_at(&start, 9000), 6.0);
        assert_eq!(scalar_at(&start, 10_000), 7.0);
        assert_eq!(scalar_at(&start, 15_999), 7.0);
        assert!(start.iter().all(|k| k.in_interp == Interp::Hold && k.out_interp == Interp::Hold));
    }

    /// C-32c: characters step by grapheme cluster: a Devanagari word with combining marks never
    /// shows a base without its marks (every Start value is a cluster boundary).
    #[test]
    fn typewriter_steps_by_grapheme() {
        // "namaste duniya" in Devanagari (vowel signs and a virama join their bases).
        let text = "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}";
        let spans = char_spans(text);
        assert_eq!(spans.len(), 2);
        let mut bounds = std::collections::BTreeSet::new();
        let mut ci = 0usize;
        bounds.insert(0usize);
        for g in text.graphemes(true) {
            ci += g.chars().count();
            bounds.insert(ci);
        }
        assert!(spans[0].ends.len() < spans[0].len(), "the marks join their bases: {:?}", spans[0]);
        let words = [Word { start: Tick(0), end: Tick(9000), chars: 6 }, Word { start: Tick(10_000), end: Tick(20_000), chars: 6 }];
        let c = cx(&words, &spans, text.chars().count());
        let check = |keys: &[Keyframe], what: &str| {
            for t in (0..22_000).step_by(250) {
                let v = scalar_at(keys, t);
                assert!(v.fract() == 0.0 && bounds.contains(&(v as usize)), "{what} at {t}: {v} is inside a cluster");
            }
        };
        for ch in [CharKind::Typewriter, CharKind::ScrambleIn] {
            let g = char_animator(&mut build::Ids(&mut 1), &CharAnim { kind: ch, frames: 2 }, &c, 7).unwrap();
            assert_eq!(g.name, CHARACTERS);
            check(&sel_keys(&g, "start"), &format!("{ch:?}"));
        }
        let w = WordIn { kind: WordKind::Typewriter, frames: 6, ..WordIn::default() };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &WordLook::default(), &c).remove(0);
        check(&sel_keys(&g, "start"), "word typewriter");
    }

    /// The characters of the second word appear between its start and the third word's.
    #[test]
    fn char_animation_runs_inside_each_word() {
        let words = words3();
        let spans = char_spans("one two three");
        let c = cx(&words, &spans, 13);
        for ch in [CharKind::Typewriter, CharKind::ScrambleIn, CharKind::Drop] {
            let g = char_animator(&mut build::Ids(&mut 1), &CharAnim { kind: ch, frames: 2 }, &c, 7).unwrap();
            let start = sel_keys(&g, "start");
            assert!(scalar_at(&start, 7999) <= 4.0, "{ch:?}: the second word is untouched before it is spoken ({})", scalar_at(&start, 7999));
            assert!(scalar_at(&start, 15_999) >= 7.0, "{ch:?}: and done before the third ({})", scalar_at(&start, 15_999));
        }
        // Drop sweeps (each character falls in turn).
        let g = char_animator(&mut build::Ids(&mut 1), &CharAnim { kind: CharKind::Drop, frames: 2 }, &c, 7).unwrap();
        let v = scalar_at(&sel_keys(&g, "start"), 9000);
        assert!(v > 4.0 && v < 7.0, "{v}");
        assert_eq!(props_of(&g), ["position", "rotation", "opacity"]);
        let g = char_animator(&mut build::Ids(&mut 1), &CharAnim { kind: CharKind::ScrambleIn, frames: 2 }, &c, 7).unwrap();
        assert_eq!(sel_n(&g, 1).prop("randomSeed").map(|p| p.value.clone()), Some(Value::Scalar(7.0)));
        assert!(char_animator(&mut build::Ids(&mut 1), &CharAnim::default(), &c, 7).is_none());
    }

    /// Glow is a stroke on the spoken word's selector; a motion is a Wiggly selector
    /// intersected with the spoken word's range, seeded; one look combines with one motion.
    #[test]
    fn active_glow_and_motion() {
        let words = words3();
        let glow = ActiveWord { kind: ActiveKind::Glow, motion: Some(Motion::Bounce), ..ActiveWord::default() };
        let g = active_animators(&mut build::Ids(&mut 1), &glow, &WordLook::default(), &words, 99, 60.0);
        assert_eq!(g.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), [ACTIVE, ACTIVE_MOTION]);
        assert_eq!(props_of(&g[0]), ["strokeColor", "strokeWidth"]);
        assert_eq!(scalar_at(&sel_keys(&g[0], "start"), 9000), 1.0);
        let m = &g[1];
        let w = sel_n(m, 1);
        assert_eq!(w.match_id, "wigglySelector");
        assert_eq!(w.prop("mode").map(|p| p.value.clone()), Some(Value::Enum(2)), "Range and Wiggly intersect");
        assert_eq!(w.prop("randomSeed").map(|p| p.value.clone()), Some(Value::Scalar(99.0)));
        let r = sel_n(m, 0);
        assert_eq!(r.prop("start").map(|p| p.value_at(Tick(17_000))), Some(Value::Scalar(2.0)));
        // A motion alone: no look.
        let shake = ActiveWord { kind: ActiveKind::Shake, ..ActiveWord::default() };
        let g = active_animators(&mut build::Ids(&mut 1), &shake, &WordLook::default(), &words, 1, 60.0);
        assert_eq!(g.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), [ACTIVE_MOTION]);
        assert!(active_animators(&mut build::Ids(&mut 1), &ActiveWord::default(), &WordLook::default(), &words, 1, 60.0).is_empty());
    }

    /// Words as the text layout counts them, each with its grapheme clusters.
    #[test]
    fn char_spans_follow_words_and_clusters() {
        let s = char_spans("  e\u{301}t a\nbc ");
        assert_eq!(s, vec![CharSpan { at: 2, ends: vec![2, 3] }, CharSpan { at: 6, ends: vec![1] }, CharSpan { at: 8, ends: vec![1, 2] }]);
        assert_eq!(text_span("ab").ends, vec![1, 2]);
        assert!(char_spans("   ").is_empty());
    }

    /// Single word: each key is the word; the whole text comes in at each key (the selector's
    /// Amount), typewriter restarts at each key, Pop builds nothing here (the layer's scale keys).
    #[test]
    fn single_word_in_keys_each_word() {
        let words = words3();
        let spans: Vec<CharSpan> = ["one", "two", "three"].iter().map(|t| text_span(t)).collect();
        let c = Words { single: true, ..cx(&words, &spans, 5) };
        let w = WordIn { kind: WordKind::Rise, frames: 4, ease: Ease::Linear, amount: 0.5, future: FutureWords::Hidden };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &w, &WordLook::default(), &c).remove(0);
        let amount = sel_n(&g, 0).prop("advanced/amount").map(|p| p.keys.clone()).unwrap();
        assert_eq!(scalar_at(&amount, 8000), 100.0);
        assert_eq!(scalar_at(&amount, 10_000), 50.0);
        assert_eq!(scalar_at(&amount, 15_000), 0.0, "held in until the next word");
        let t = WordIn { kind: WordKind::Typewriter, frames: 3, ..w };
        let g = word_animator(&mut build::Ids(&mut 1), WORD_IN, &t, &WordLook::default(), &c).remove(0);
        assert_eq!(scalar_at(&sel_keys(&g, "start"), 16_000), 1.0, "the third word types from its own first letter");
        assert!(word_animator(&mut build::Ids(&mut 1), WORD_IN, &WordIn { kind: WordKind::Pop, ..w }, &WordLook::default(), &c).is_empty());
    }
}
