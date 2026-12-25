//! The Curve Editor's logic: the built-in presets, the user preset library
//! (lenient parsing, merging, `.flow` JSON), the unit conversions and the curve maths over the
//! keys (`apply_pair`, `stretch_range`, `whole_bezier`, `whole_function`) of the engine's
//! `curves.*` commands. Errors are plain text: the engine's command module wraps them in
//! `EngineError`s.
//!
//! Units: curves are `[x1, y1, x2, y2]` in the progress square (`keyframe::curve`). Eases in
//! replies use the Keyframe Velocity dialog's units (`keys.setEase`: speed per second, influence
//! in percent); `keyframe::Ease` keeps influence as a 0..1 fraction. [`influence_percent`] and
//! [`influence_fraction`] are the only conversions between the two.

use std::sync::OnceLock;

use effectcraft_keyframe::curve::{self, Bezier};
use effectcraft_keyframe::{Ease, Interp, Keyframe, Value as KV};
use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ease::{PRESETS, bezier_eases};

/// Longest preset name (characters), as the Ease Presets ScriptUI panel allows.
pub const MAX_NAME: usize = 64;
/// Handles' y beyond this are refused (a typo, not an overshoot).
const MAX_Y: f64 = 100.0;

// ---------------------------------------------------------------- units

/// `keyframe::Ease` influence (0..1 fraction) → percent (`keys.setEase`, Keyframe Velocity).
pub fn influence_percent(fraction: f64) -> f64 {
    fraction * 100.0
}

/// Influence in percent → the 0..1 fraction `keyframe::Ease` keeps (0.1 %–100 %).
pub fn influence_fraction(percent: f64) -> f64 {
    (percent / 100.0).clamp(curve::MIN_INFLUENCE, 1.0)
}

pub fn ease_json(e: Ease) -> Value {
    json!({"speed": e.speed, "influence": influence_percent(e.influence)})
}

/// A curve of the Ease Presets ScriptUI panel (`{outInfluence, outSpeed, inInfluence, inSpeed}`:
/// influence in percent, speed relative to the segment's average speed) → its bezier. The panel
/// applies `KeyframeEase(outSpeed × average, outInfluence)` / `KeyframeEase(inSpeed × average,
/// inInfluence)`, so this is `keyframe::curve::ease_to_bezier` of those eases:
/// `x1 = outInfluence / 100`, `y1 = outSpeed · x1`, `x2 = 1 − inInfluence / 100`,
/// `y2 = 1 − inSpeed · (1 − x2)`.
pub fn scriptui_bezier(out_influence: f64, out_speed: f64, in_influence: f64, in_speed: f64) -> Bezier {
    let (x1, i) = (influence_fraction(out_influence), influence_fraction(in_influence));
    [x1, out_speed * x1, 1.0 - i, 1.0 - in_speed * i]
}

// ---------------------------------------------------------------- built-in presets

/// What a preset plays.
#[derive(Clone, Copy, Debug)]
pub enum Shape {
    /// One cubic-bezier.
    Bezier(Bezier),
    /// An easing function no single cubic plays (Bounce, Elastic): `scope: "whole"` only, split
    /// into keyframes by `keyframe::curve::piecewise` (approximate).
    Function(fn(f64) -> f64),
}

/// A built-in preset.
#[derive(Clone, Copy, Debug)]
pub struct BuiltIn {
    pub id: &'static str,
    pub name: &'static str,
    pub group: &'static str,
    pub shape: Shape,
}

const THIRD: f64 = 1.0 / 3.0;

/// Built-ins beyond `keys.easePreset`'s list: (id, name, group, bezier).
const EXTRA: &[(&str, &str, &str, Bezier)] = &[
    ("easyEase", "Easy Ease", "After Effects", [THIRD, 0.0, 2.0 * THIRD, 1.0]),
    ("easyEaseIn", "Easy Ease In", "After Effects", [THIRD, THIRD, 2.0 * THIRD, 1.0]),
    ("easyEaseOut", "Easy Ease Out", "After Effects", [THIRD, 0.0, 2.0 * THIRD, 2.0 * THIRD]),
    ("m3Standard", "M3 Standard", "Material 3", [0.2, 0.0, 0.0, 1.0]),
    ("m3StandardDecelerate", "M3 Standard Decelerate", "Material 3", [0.0, 0.0, 0.0, 1.0]),
    ("m3StandardAccelerate", "M3 Standard Accelerate", "Material 3", [0.3, 0.0, 1.0, 1.0]),
    ("m3EmphasizedDecelerate", "M3 Emphasized Decelerate", "Material 3", [0.05, 0.7, 0.1, 1.0]),
    ("m3EmphasizedAccelerate", "M3 Emphasized Accelerate", "Material 3", [0.3, 0.0, 0.8, 0.15]),
    ("m3Legacy", "M3 Legacy", "Material 3", [0.4, 0.0, 0.2, 1.0]),
    ("m3LegacyDecelerate", "M3 Legacy Decelerate", "Material 3", [0.0, 0.0, 0.2, 1.0]),
    ("m3LegacyAccelerate", "M3 Legacy Accelerate", "Material 3", [0.4, 0.0, 1.0, 1.0]),
    ("fluentEasyEase", "Fluent Easy Ease", "Fluent 2", [0.33, 0.0, 0.67, 1.0]),
    ("fluentEasyEaseMax", "Fluent Easy Ease Max", "Fluent 2", [0.8, 0.0, 0.2, 1.0]),
    ("fluentAccelerateMax", "Fluent Accelerate Max", "Fluent 2", [0.9, 0.1, 1.0, 0.2]),
    ("fluentAccelerateMid", "Fluent Accelerate Mid", "Fluent 2", [1.0, 0.0, 1.0, 1.0]),
    ("fluentAccelerateMin", "Fluent Accelerate Min", "Fluent 2", [0.8, 0.0, 0.78, 1.0]),
    ("fluentDecelerateMax", "Fluent Decelerate Max", "Fluent 2", [0.1, 0.9, 0.2, 1.0]),
    ("fluentDecelerateMid", "Fluent Decelerate Mid", "Fluent 2", [0.0, 0.0, 0.0, 1.0]),
    ("fluentDecelerateMin", "Fluent Decelerate Min", "Fluent 2", [0.33, 0.0, 0.1, 1.0]),
    ("androidFastOutSlowIn", "Android Fast Out Slow In", "Android", [0.4, 0.0, 0.2, 1.0]),
    ("androidLinearOutSlowIn", "Android Linear Out Slow In", "Android", [0.0, 0.0, 0.2, 1.0]),
    ("androidFastOutLinearIn", "Android Fast Out Linear In", "Android", [0.4, 0.0, 1.0, 1.0]),
    // AccelerateInterpolator / DecelerateInterpolator (factor 1) are the quadratics x² and
    // 1 − (1 − x)², which these cubics play exactly.
    ("androidAccelerate", "Android Accelerate", "Android", [THIRD, 0.0, 2.0 * THIRD, THIRD]),
    ("androidDecelerate", "Android Decelerate", "Android", [THIRD, 2.0 * THIRD, 2.0 * THIRD, 1.0]),
    ("androidAccelerateDecelerate", "Android Accelerate Decelerate", "Android", [0.37, 0.0, 0.63, 1.0]),
];

/// Bounce and Elastic (easings.net).
const FUNCTIONS: &[(&str, &str, fn(f64) -> f64)] = &[
    ("easeInBounce", "Bounce In", curve::ease_in_bounce),
    ("easeOutBounce", "Bounce Out", curve::ease_out_bounce),
    ("easeInOutBounce", "Bounce In Out", curve::ease_in_out_bounce),
    ("easeInElastic", "Elastic In", curve::ease_in_elastic),
    ("easeOutElastic", "Elastic Out", curve::ease_out_elastic),
    ("easeInOutElastic", "Elastic In Out", curve::ease_in_out_elastic),
];

/// Group of a `keys.easePreset` preset.
pub fn legacy_group(id: &str) -> &'static str {
    match id {
        "linear" | "ease" | "easeIn" | "easeOut" | "easeInOut" => "CSS",
        _ if id.starts_with("material") => "Material",
        _ if id.starts_with("fluent") => "Fluent",
        _ => "easings.net",
    }
}

/// Every built-in preset: `keys.easePreset`'s (`ai_retime::PRESETS`), then [`EXTRA`], then
/// Bounce and Elastic.
pub fn builtin_presets() -> &'static [BuiltIn] {
    static ALL: OnceLock<Vec<BuiltIn>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut v: Vec<BuiltIn> = PRESETS.iter().map(|(id, name, b)| BuiltIn { id, name, group: legacy_group(id), shape: Shape::Bezier(*b) }).collect();
        v.extend(EXTRA.iter().map(|(id, name, group, b)| BuiltIn { id, name, group, shape: Shape::Bezier(*b) }));
        v.extend(FUNCTIONS.iter().map(|(id, name, f)| BuiltIn { id, name, group: "Bounce & Elastic", shape: Shape::Function(*f) }));
        v
    })
}

/// A name compared loosely: letters and digits only, lower case (`ease-in` = `Ease In` = `easeIn`).
pub fn loose(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// The built-in preset called `name` (id or name, compared loosely).
pub fn find_builtin(name: &str) -> Option<&'static BuiltIn> {
    let k = loose(name);
    if k.is_empty() {
        return None;
    }
    builtin_presets().iter().find(|b| loose(b.id) == k || loose(b.name) == k)
}

// ---------------------------------------------------------------- user presets

/// A user curve preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UserPreset {
    pub name: String,
    pub bezier: Bezier,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub favourite: bool,
}

/// A usable preset name: trimmed, at most [`MAX_NAME`] characters.
pub fn clean_name(name: &str) -> Option<String> {
    let n: String = name.trim().chars().filter(|c| !c.is_control()).take(MAX_NAME).collect();
    let n = n.trim().to_string();
    (!n.is_empty()).then_some(n)
}

/// A bezier a preset or command may use: finite, handles' x within 0..1 (clamped), y within ±100.
pub fn clean_bezier(b: Bezier) -> Option<Bezier> {
    if !b.iter().all(|v| v.is_finite()) || b[1].abs() > MAX_Y || b[3].abs() > MAX_Y {
        return None;
    }
    Some([b[0].clamp(0.0, 1.0), b[1], b[2].clamp(0.0, 1.0), b[3]])
}

pub fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.trim().parse().ok()).filter(|x: &f64| x.is_finite())
}

/// A bezier from a JSON value: `[x1, y1, x2, y2]`, `[[x1, y1], [x2, y2]]`, `{x1, y1, x2, y2}`, a
/// ScriptUI curve `{outInfluence, outSpeed, inInfluence, inSpeed}`, or curve text
/// (`keyframe::curve::parse_curve`).
pub fn bezier_of(v: &Value) -> Option<Bezier> {
    let b = match v {
        Value::Array(a) if a.len() == 4 => <[f64; 4]>::try_from(a.iter().map(number).collect::<Option<Vec<f64>>>()?).ok()?,
        Value::Array(a) if a.len() == 2 => {
            let pt = |p: &Value| -> Option<[f64; 2]> {
                match p {
                    Value::Array(q) if q.len() == 2 => Some([number(&q[0])?, number(&q[1])?]),
                    Value::Object(_) => Some([number(p.get("x")?)?, number(p.get("y")?)?]),
                    _ => None,
                }
            };
            let (p1, p2) = (pt(&a[0])?, pt(&a[1])?);
            [p1[0], p1[1], p2[0], p2[1]]
        }
        Value::String(t) => curve::parse_curve(t)?.0,
        Value::Object(_) => {
            let get = |k: &str| v.get(k).and_then(number);
            match (get("x1"), get("y1"), get("x2"), get("y2")) {
                (Some(a), Some(b), Some(c), Some(d)) => [a, b, c, d],
                _ => match (get("outInfluence"), get("outSpeed"), get("inInfluence"), get("inSpeed")) {
                    (Some(a), Some(b), Some(c), Some(d)) => scriptui_bezier(a, b, c, d),
                    _ => return None,
                },
            }
        }
        _ => return None,
    };
    clean_bezier(b)
}

/// The curve of a library entry: under one of the usual keys, or the entry itself.
pub fn entry_bezier(x: &Value) -> Option<Bezier> {
    const KEYS: &[&str] = &["bezier", "curve", "cubicBezier", "cubic", "value", "values", "points", "handles", "ease", "easing"];
    KEYS.iter().find_map(|k| x.get(*k).and_then(bezier_of)).or_else(|| bezier_of(x))
}

pub fn tags_of(v: Option<&Value>) -> Option<Vec<String>> {
    let raw: Vec<String> = match v? {
        Value::Array(a) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        Value::String(t) => t.split(',').map(str::to_string).collect(),
        _ => return None,
    };
    let mut out: Vec<String> = vec![];
    for t in raw {
        let t: String = t.trim().chars().filter(|c| !c.is_control()).take(32).collect();
        if !t.is_empty() && !out.iter().any(|o| o.eq_ignore_ascii_case(&t)) && out.len() < 32 {
            out.push(t);
        }
    }
    Some(out)
}

/// Curve presets from a library file, read leniently: a list of entries or an object holding
/// one (`presets`, `curves`, `items`, `library`, `userPresets`, …) or mapping names to curves;
/// each entry with a `name` (`title`, `label`) and a curve (see [`entry_bezier`]): the Flow
/// plugin's `.flow` JSON (`[{name, x1, y1, x2, y2}]`), this module's own file, the Ease Presets
/// ScriptUI library (`{"version": 1, "presets": [{name, curve: {outInfluence, …}}]}`). Entries
/// without a usable curve are skipped; a repeated name keeps the first.
pub fn parse_library(text: &str) -> Vec<UserPreset> {
    library_depth(text, 0)
}

pub fn library_depth(text: &str, depth: u8) -> Vec<UserPreset> {
    let Ok(v) = serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) else { return vec![] };
    let items: Vec<(Option<String>, Value)> = match &v {
        Value::Array(a) => a.iter().map(|x| (None, x.clone())).collect(),
        Value::Object(o) => {
            const LISTS: &[&str] = &["presets", "curves", "items", "library", "userPresets", "easings", "eases"];
            match LISTS.iter().find_map(|k| o.get(*k)) {
                Some(Value::Array(a)) => a.iter().map(|x| (None, x.clone())).collect(),
                Some(Value::Object(m)) => m.iter().map(|(k, x)| (Some(k.clone()), x.clone())).collect(),
                // A library kept as JSON text (script settings).
                Some(Value::String(t)) if depth < 4 => return library_depth(t, depth + 1),
                Some(_) => vec![],
                None if entry_bezier(&v).is_some() => vec![(None, v.clone())],
                None => o.iter().map(|(k, x)| (Some(k.clone()), x.clone())).collect(),
            }
        }
        _ => vec![],
    };
    let mut out: Vec<UserPreset> = vec![];
    for (n, (hint, x)) in items.iter().enumerate() {
        let Some(bezier) = entry_bezier(x) else { continue };
        let named = ["name", "title", "label"].iter().find_map(|k| x.get(*k).and_then(Value::as_str)).map(str::to_string);
        let Some(name) = named.or_else(|| hint.clone()).and_then(|t| clean_name(&t)).or_else(|| clean_name(&format!("Curve {}", n + 1))) else { continue };
        if out.iter().any(|u| u.name.eq_ignore_ascii_case(&name)) {
            continue;
        }
        let favourite = ["favourite", "favorite", "fav", "starred"].iter().find_map(|k| x.get(*k).and_then(Value::as_bool)).unwrap_or(false);
        out.push(UserPreset { name, bezier, tags: tags_of(x.get("tags")).unwrap_or_default(), favourite });
    }
    out
}

pub fn same_bezier(a: Bezier, b: Bezier) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6)
}

/// `name 2`, `name 3`, … : the first name no user preset or built-in has.
pub fn unique_name(name: &str, lib: &[UserPreset]) -> String {
    let free = |n: &str| find_builtin(n).is_none() && !lib.iter().any(|u| u.name.eq_ignore_ascii_case(n));
    for k in 2..10_000 {
        let suffix = format!(" {k}");
        let stem: String = name.chars().take(MAX_NAME.saturating_sub(suffix.chars().count())).collect();
        let n = format!("{}{suffix}", stem.trim_end());
        if free(&n) {
            return n;
        }
    }
    name.to_string()
}

/// What adding presets to the library did.
#[derive(Default)]
pub struct Merged {
    pub added: usize,
    pub replaced: usize,
    pub skipped: usize,
    pub renamed: Vec<(String, String)>,
}

/// Add `incoming` to `lib`: an entry equal to a built-in or a user preset is skipped, a name
/// taken by a built-in (or by a user preset, unless `replace`) gets a number.
pub fn merge_presets(lib: &mut Vec<UserPreset>, incoming: Vec<UserPreset>, replace: bool) -> Merged {
    let mut m = Merged::default();
    for mut e in incoming {
        if let Some(b) = find_builtin(&e.name) {
            // Equal to the built-in, or already imported under a numbered name.
            let numbered = |u: &UserPreset| u.name.len() > e.name.len() && u.name.get(..e.name.len()).is_some_and(|n| n.eq_ignore_ascii_case(&e.name));
            if matches!(b.shape, Shape::Bezier(bb) if same_bezier(bb, e.bezier)) || lib.iter().any(|u| numbered(u) && same_bezier(u.bezier, e.bezier)) {
                m.skipped += 1;
                continue;
            }
            let n = unique_name(&e.name, lib);
            m.renamed.push((std::mem::replace(&mut e.name, n.clone()), n));
        }
        match lib.iter().position(|u| u.name.eq_ignore_ascii_case(&e.name)) {
            Some(i) if same_bezier(lib[i].bezier, e.bezier) => m.skipped += 1,
            Some(i) if replace => {
                lib[i] = e;
                m.replaced += 1;
            }
            Some(_) => {
                let n = unique_name(&e.name, lib);
                m.renamed.push((std::mem::replace(&mut e.name, n.clone()), n));
                lib.push(e);
                m.added += 1;
            }
            None => {
                lib.push(e);
                m.added += 1;
            }
        }
    }
    m
}

pub fn merged_json(m: &Merged, total: usize) -> Value {
    json!({
        "added": m.added,
        "replaced": m.replaced,
        "skipped": m.skipped,
        "renamed": m.renamed.iter().map(|(a, b)| json!({"from": a, "to": b})).collect::<Vec<_>>(),
        "total": total,
    })
}

// ---------------------------------------------------------------- applying

/// Indices of `times` among `keys`, sorted, without repeats.
pub fn indices(keys: &[Keyframe], times: &[Tick]) -> Vec<usize> {
    let mut idx: Vec<usize> = times.iter().filter_map(|t| effectcraft_keyframe::key_at(keys, *t)).collect();
    idx.sort_unstable();
    idx.dedup();
    idx
}

pub fn is_spatial_value(spatial: bool, v: &KV) -> bool {
    spatial && matches!(v, KV::Vec2(_) | KV::Vec3(_))
}

/// An auto-Bezier key keeps the shape it plays on both sides when one side is edited: its eases
/// become the slopes it had, and it stops being auto.
pub fn freeze_auto(keys: &mut [Keyframe], k: usize, spatial: bool) {
    let Some(key) = keys.get(k) else { return };
    if !key.auto_bezier {
        return;
    }
    let n = if is_spatial_value(spatial, &key.value) { 1 } else { key.value.dims().max(1) };
    let side = |out: bool| -> Option<Vec<Ease>> { (0..n).map(|d| effectcraft_keyframe::side_ease(keys, k, d, spatial, out)).collect() };
    let (ins, outs) = (side(false), side(true));
    let key = &mut keys[k];
    if let Some(v) = ins {
        key.in_ease = v;
    }
    if let Some(v) = outs {
        key.out_ease = v;
    }
    key.auto_bezier = false;
}

/// Ease the segment `keys[i]` → `keys[i + 1]` with `b` on the dimensions `dims` (all when
/// `None`; spatial values and shapes have one ease). Other dimensions keep the curve they play.
/// A straight curve on every dimension makes both sides Linear. False when the segment can't be
/// eased (no such segment, no duration, a value that doesn't interpolate).
pub fn apply_pair(keys: &mut [Keyframe], i: usize, b: Bezier, dims: Option<&[usize]>, spatial: bool) -> bool {
    let Some(j) = i.checked_add(1) else { return false };
    let (Some(a), Some(z)) = (keys.get(i), keys.get(j)) else { return false };
    let dt = (z.time - a.time).seconds();
    if !a.value.interpolates() || dt.is_nan() || dt <= 0.0 {
        return false;
    }
    let is_spatial = is_spatial_value(spatial, &a.value);
    let (ca, cb) = (a.value.components(), z.value.components());
    let whole_value = !is_spatial && (ca.is_empty() || ca.len() != cb.len());
    let n = if is_spatial || whole_value { 1 } else { ca.len() };
    let chosen = |d: usize| n == 1 || dims.is_none_or(|ds| ds.contains(&d));
    let all = (0..n).all(chosen);
    freeze_auto(keys, i, spatial);
    freeze_auto(keys, j, spatial);
    if curve::is_linear(b) && all {
        keys[i].out_interp = Interp::Linear;
        keys[i].continuous = false;
        keys[j].in_interp = Interp::Linear;
        keys[j].continuous = false;
        return true;
    }
    // [0, 0, 1, 1] would clamp to a 0.1 % ease; any straight curve plays like handles at thirds.
    let b = if curve::is_linear(b) { curve::LINEAR } else { b };
    let path = if is_spatial { effectcraft_keyframe::spatial_segment_length(keys, i) } else { 0.0 };
    let eases: Vec<(Ease, Ease)> = (0..n)
        .map(|d| {
            if chosen(d) {
                let dv = if is_spatial {
                    path
                } else if whole_value {
                    1.0
                } else {
                    cb.get(d).copied().unwrap_or(0.0) - ca.get(d).copied().unwrap_or(0.0)
                };
                bezier_eases(b, dv, dt)
            } else {
                curve::segment_ease(keys, i, d, spatial).map(|s| (s.out, s.inn)).unwrap_or_default()
            }
        })
        .collect();
    let k = &mut keys[i];
    k.out_interp = Interp::Bezier;
    k.out_ease = eases.iter().map(|e| e.0).collect();
    k.continuous = false;
    let k = &mut keys[j];
    k.in_interp = Interp::Bezier;
    k.in_ease = eases.iter().map(|e| e.1).collect();
    k.continuous = false;
    true
}

/// Scale the keys `lo..=hi` in time about `keys[lo]` so they span `ticks`; speeds inside the
/// range scale inversely, so the eases keep their shape. Errors when the keys would pass the next
/// keyframe or land on one tick.
pub fn stretch_range(keys: &mut [Keyframe], lo: usize, hi: usize, ticks: i64) -> Result<(), String> {
    let (Some(t0), Some(t1)) = (keys.get(lo).map(|k| k.time.0), keys.get(hi).map(|k| k.time.0)) else { return Ok(()) };
    let old = i128::from(t1) - i128::from(t0);
    if old <= 0 {
        return Ok(());
    }
    if ticks <= 0 {
        return Err("stretch: the duration must be positive".to_string());
    }
    let f = ticks as f64 / old as f64;
    let mut times = vec![];
    let mut prev = i128::from(t0);
    for k in &keys[lo + 1..=hi] {
        let t = i128::from(t0) + ((i128::from(k.time.0) - i128::from(t0)) as f64 * f).round() as i128;
        if t <= prev {
            return Err("stretch: too short for the selected keyframes".to_string());
        }
        prev = t;
        times.push(t);
    }
    if let Some(next) = keys.get(hi + 1)
        && prev >= i128::from(next.time.0)
    {
        return Err(format!("stretch: the keyframes would pass the next one at {:.3} s", next.time.seconds()));
    }
    let clamp = |t: i128| Tick(t.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64);
    for (k, t) in keys[lo + 1..=hi].iter_mut().zip(times) {
        k.time = clamp(t);
    }
    for (n, k) in keys[lo..=hi].iter_mut().enumerate() {
        let (scale_in, scale_out) = (n > 0, lo + n < hi);
        if scale_in {
            k.in_ease.iter_mut().for_each(|e| e.speed /= f);
        }
        if scale_out {
            k.out_ease.iter_mut().for_each(|e| e.speed /= f);
        }
    }
    Ok(())
}

/// One curve over the keys `lo..=hi`: the keys between are retimed so the motion (distance along
/// the values, or the motion path) follows `b`, then each segment gets its exact part of `b`.
/// Returns (segments eased, keys retimed).
pub fn whole_bezier(keys: &mut [Keyframe], lo: usize, hi: usize, b: Bezier, dims: Option<&[usize]>, spatial: bool) -> Result<(usize, usize), String> {
    let (Some(first), Some(last)) = (keys.get(lo), keys.get(hi)) else { return Ok((0, 0)) };
    let (t0, t1) = (i128::from(first.time.0), i128::from(last.time.0));
    let span = t1 - t0;
    if span <= 0 || hi <= lo {
        return Ok((0, 0));
    }
    let is_spatial = is_spatial_value(spatial, &first.value);
    let mut retimed = 0;
    if hi > lo + 1 {
        let mut acc = vec![0.0];
        for j in lo..hi {
            let len = if is_spatial {
                effectcraft_keyframe::spatial_segment_length(keys, j)
            } else {
                let (x, y) = (keys[j].value.components(), keys[j + 1].value.components());
                if x.is_empty() || x.len() != y.len() { 1.0 } else { x.iter().zip(&y).map(|(p, q)| (q - p) * (q - p)).sum::<f64>().sqrt() }
            };
            if len < 1e-9 {
                return Err(format!(
                    "the keyframes at {:.3} s and {:.3} s have the same value: one curve can't run through a pause (apply it to each part)",
                    keys[j].time.seconds(),
                    keys[j + 1].time.seconds()
                ));
            }
            acc.push(acc.last().copied().unwrap_or(0.0) + len);
        }
        let total = acc.last().copied().unwrap_or(1.0);
        let mut prev = t0;
        let mut times = vec![];
        for p in &acc[1..acc.len() - 1] {
            let f = p / total;
            let x = curve::time_of_progress(b, f).unwrap_or(f);
            let t = t0 + (span as f64 * x).round() as i128;
            if t <= prev || t >= t1 {
                return Err("the selected keyframes are too close together to follow this curve".to_string());
            }
            prev = t;
            times.push(t);
        }
        for (k, t) in keys[lo + 1..hi].iter_mut().zip(times) {
            let t = Tick(t.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64);
            if k.time != t {
                k.time = t;
                retimed += 1;
            }
        }
    }
    let mut n = 0;
    for j in lo..hi {
        let xa = (i128::from(keys[j].time.0) - t0) as f64 / span as f64;
        let xb = (i128::from(keys[j + 1].time.0) - t0) as f64 / span as f64;
        let part = if j == lo && j + 1 == hi { b } else { curve::sub_curve(b, xa, xb).map(|c| c.0).unwrap_or(curve::LINEAR) };
        if apply_pair(keys, j, part, dims, spatial) {
            n += 1;
        }
    }
    Ok((n, retimed))
}

/// Bounce / Elastic between two neighbouring keys: keyframes inserted at the function's turning
/// points (values along the straight line between the two keys) and each piece eased with its
/// fitted cubic. Returns (segments eased, keys inserted, largest error as a fraction of the motion).
pub fn whole_function(
    keys: &mut Vec<Keyframe>,
    lo: usize,
    hi: usize,
    f: fn(f64) -> f64,
    dims: Option<&[usize]>,
    spatial: bool,
) -> Result<(usize, usize, f64), String> {
    if hi != lo + 1 {
        return Err("Bounce and Elastic replace the motion between two neighbouring keyframes: select just those two".to_string());
    }
    let (Some(a), Some(z)) = (keys.get(lo).cloned(), keys.get(hi).cloned()) else { return Ok((0, 0, 0.0)) };
    let (t0, t1) = (i128::from(a.time.0), i128::from(z.time.0));
    let span = t1 - t0;
    if span <= 0 || !a.value.interpolates() {
        return Ok((0, 0, 0.0));
    }
    let (pieces, err) = curve::piecewise(f);
    // Dimensions left out of `dims` keep the motion they play (they used to
    // take the bounce's values and stop at every inserted key): their values at the inserted
    // keys and each piece's part of their curve.
    let (ca, cb) = (a.value.components(), z.value.components());
    let others: Vec<(usize, Bezier)> = match dims {
        Some(ds) if !is_spatial_value(spatial, &a.value) && ca.len() > 1 && ca.len() == cb.len() => {
            (0..ca.len()).filter(|d| !ds.contains(d)).map(|d| (d, curve::segment_bezier(keys, lo, d, spatial).unwrap_or(curve::LINEAR))).collect()
        }
        _ => vec![],
    };
    let orig: Vec<Keyframe> = if others.is_empty() { vec![] } else { keys.clone() };
    let mut added = vec![];
    let mut prev = t0;
    for pc in pieces.iter().skip(1) {
        let t = t0 + (span as f64 * pc.x0).round() as i128;
        if t <= prev || t >= t1 {
            return Err(format!("the two keyframes are too close together for the {} keyframes this curve needs", pieces.len() + 1));
        }
        prev = t;
        let time = Tick(t.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64);
        let mut value = a.value.lerp(&z.value, pc.y0);
        if !others.is_empty()
            && let Some(was) = effectcraft_keyframe::evaluate(&orig, time, spatial).map(|v| v.components())
        {
            let mut comps = value.components();
            for (d, _) in &others {
                if let (Some(x), Some(w)) = (comps.get_mut(*d), was.get(*d)) {
                    *x = *w;
                }
            }
            value = value.with_components(&comps);
        }
        let mut k = Keyframe::new(time, value);
        k.in_interp = Interp::Bezier;
        k.out_interp = Interp::Bezier;
        k.spatial_auto = false;
        added.push(k);
    }
    if is_spatial_value(spatial, &a.value) {
        // The bounce runs along the straight line between the keys.
        for i in [lo, hi] {
            let (tin, tout) = effectcraft_keyframe::spatial_tangents(keys, i);
            let k = &mut keys[i];
            if k.spatial_auto {
                k.spatial_in = tin;
                k.spatial_out = tout;
                k.spatial_auto = false;
            }
        }
        keys[lo].spatial_out = [0.0; 3];
        keys[hi].spatial_in = [0.0; 3];
    }
    let inserted = added.len();
    for (k, key) in added.into_iter().enumerate() {
        keys.insert(hi + k, key);
    }
    let mut n = 0;
    for (k, pc) in pieces.iter().enumerate() {
        if apply_pair(keys, lo + k, pc.bezier, dims, spatial) {
            n += 1;
        }
        for (d, b) in &others {
            if let Some((part, _, _)) = curve::sub_curve(*b, pc.x0, pc.x1) {
                apply_pair(keys, lo + k, part, Some(&[*d]), spatial);
            }
        }
    }
    Ok((n, inserted, err))
}

pub fn interp_name(i: Interp) -> &'static str {
    match i {
        Interp::Linear => "linear",
        Interp::Bezier => "bezier",
        Interp::Hold => "hold",
    }
}

pub fn builtin_json(b: &BuiltIn) -> Value {
    match b.shape {
        Shape::Bezier(bz) => json!({
            "id": b.id, "name": b.name, "group": b.group, "builtIn": true, "kind": "bezier", "bezier": bz,
            "cubicBezier": curve::format_cubic_bezier(bz), "approximate": false, "wholeOnly": false, "tags": [], "favourite": false,
        }),
        Shape::Function(f) => {
            let samples: Vec<[f64; 2]> = (0..=32).map(|k| k as f64 / 32.0).map(|x| [x, f(x)]).collect();
            json!({
                "id": b.id, "name": b.name, "group": b.group, "builtIn": true, "kind": "function", "bezier": null, "cubicBezier": null,
                "approximate": true, "wholeOnly": true, "tags": [], "favourite": false, "samples": samples,
            })
        }
    }
}

pub fn user_json(u: &UserPreset) -> Value {
    json!({
        "id": u.name, "name": u.name, "group": "User", "builtIn": false, "kind": "bezier", "bezier": u.bezier,
        "cubicBezier": curve::format_cubic_bezier(u.bezier), "approximate": false, "wholeOnly": false, "tags": u.tags, "favourite": u.favourite,
    })
}

/// The `.flow` JSON of `list`: `[{name, x1, y1, x2, y2, tags, favourite}]`.
pub fn flow_json(list: &[UserPreset]) -> String {
    let v: Vec<Value> = list
        .iter()
        .map(|u| json!({"name": u.name, "x1": u.bezier[0], "y1": u.bezier[1], "x2": u.bezier[2], "y2": u.bezier[3], "tags": u.tags, "favourite": u.favourite}))
        .collect();
    serde_json::to_string_pretty(&v).unwrap_or_else(|_| "[]".into())
}
