//! Effects on the beat: Flicker and Jolt count their rate from the clip's in point
//! (Phase From), and fire on the comp's markers inside their layer's span (Trigger ▸ Sequence
//! Markers: the beat markers, or any markers).
//!
//! **Phase From.** Flicker's signal and Jolt's Generator cells start at layer time 0 (Layer Start)
//! or at the layer's in point (Clip In Point, the default of a new instance): a 2 Hz strobe on a
//! clip cut on a beat then flashes on that beat and every half second after it. Instances saved
//! in earlier versions open on Layer Start (`migrate::legacy_default`), so their renders don't move.
//!
//! **Sequence Markers.** The hits are the comp's markers inside the layer's in / out span
//! ([`crate::EffectHost::span_markers`], layer times). Jolt peaks a hit on each marker. Flicker's
//! signal becomes a pulse at each marker ([`marker_pulse`]): a Strobe flash half a Rate cycle long,
//! or (every other Mode) a Burst hit, one Rate cycle with Smoothness' rise and fall. Every marker
//! fires (the user placed them: Randomness doesn't skip any).
//!
//! The caches key what these read: the layer cache folds the in point and the span's marker times
//! into a layer key (`render` `beat_host::key`), and the frame / disk caches count the comp markers
//! as pixels while some instance reads them ([`reads_markers`]).

use effectcraft_project::{GroupKind, Node, PropGroup};

use crate::EffectCtx;

/// Phase From's options (append-only: saved projects store the index).
pub const PHASE_FROM: [&str; 2] = ["Layer Start", "Clip In Point"];
pub const PHASE_LAYER_START: u32 = 0;
pub const PHASE_IN_POINT: u32 = 1;
/// The Phase From parameter's display name.
pub const PHASE_NAME: &str = "Phase From";

/// Flicker's Trigger options (append-only).
pub const FLICKER_TRIGGERS: [&str; 2] = ["Rate", "Sequence Markers"];
pub const FLICKER_TRIGGER_RATE: u32 = 0;
pub const FLICKER_TRIGGER_MARKERS: u32 = 1;

/// The layer time the rate counts from: the layer's in point when `phase_from` is Clip In Point and
/// the host knows it, else 0 (Layer Start).
pub fn phase_origin(ctx: &EffectCtx, phase_from: u32) -> f64 {
    if phase_from != PHASE_IN_POINT {
        return 0.0;
    }
    ctx.env.host.and_then(|h| h.in_point()).filter(|t| t.is_finite()).unwrap_or(0.0)
}

/// The comp markers inside the layer's span as layer times, sorted (empty without a host).
pub fn markers(ctx: &EffectCtx) -> Vec<f64> {
    let mut m: Vec<f64> = ctx.env.host.and_then(|h| h.span_markers()).unwrap_or_default().into_iter().filter(|t| t.is_finite()).collect();
    m.sort_by(f64::total_cmp);
    m.dedup();
    m
}

/// The markers of sorted `marks` in `lo..=hi`.
pub fn marks_in(marks: &[f64], lo: f64, hi: f64) -> &[f64] {
    let a = marks.partition_point(|m| *m < lo);
    let b = marks.partition_point(|m| *m <= hi);
    &marks[a..b.max(a)]
}

/// Flicker's pulse at `t` from hits at sorted `marks` (0..1): with `strobe`, 1 for the first half
/// of a `cell` after a mark; else Burst's shape: a rise over `attack`, the level held until `cell`
/// after the mark, then a linear fall over `decay`. Overlapping hits take the larger level. A
/// `cell` of 0 (Rate 0) has no hits.
pub fn marker_pulse(marks: &[f64], t: f64, cell: f64, attack: f64, decay: f64, strobe: bool) -> f64 {
    if !t.is_finite() || !cell.is_finite() || cell <= 0.0 {
        return 0.0;
    }
    let (attack, decay) = (attack.max(0.0), decay.max(0.0));
    let reach = if strobe { 0.5 * cell } else { cell + decay };
    let mut v: f64 = 0.0;
    for m in marks_in(marks, t - reach, t) {
        let tau = t - m;
        let e = if strobe {
            if tau < 0.5 * cell { 1.0 } else { 0.0 }
        } else if tau < cell {
            if attack > 0.0 { (tau / attack).clamp(0.0, 1.0) } else { 1.0 }
        } else if decay > 0.0 {
            let top = if attack > 0.0 { (cell / attack).min(1.0) } else { 1.0 };
            top * (1.0 - (tau - cell) / decay).max(0.0)
        } else {
            0.0
        };
        v = v.max(e);
    }
    v
}

/// The Trigger value of effect instance `g` that means Sequence Markers, if `g` is a Flicker or a
/// Jolt: (the trigger parameter's id, its Sequence Markers index).
fn marker_trigger(g: &PropGroup) -> Option<(&'static str, u32)> {
    match &g.kind {
        GroupKind::Effect { effect } if effect == crate::flicker::ID => Some(("trigger", FLICKER_TRIGGER_MARKERS)),
        _ => None,
    }
}

/// Whether effect instance `g` reads the comp's markers: an enabled Flicker or Jolt whose Trigger
/// is Sequence Markers, or may become it (keyframed or driven by an expression).
pub fn reads_markers(g: &PropGroup) -> bool {
    let Some((id, markers)) = marker_trigger(g) else { return false };
    g.enabled && g.prop(id).is_some_and(|p| p.value.as_enum() == markers || !p.keys.is_empty() || p.expr.is_some())
}

/// Whether effect instance `g` reads its layer's in point or the comp's markers (an enabled Flicker
/// or Jolt): the layer cache keys both for it.
pub fn reads_layer_timing(g: &PropGroup) -> bool {
    g.enabled && marker_trigger(g).is_some()
}

/// Whether a layer with properties `props` has an instance that [`reads_markers`].
pub fn layer_reads_markers(props: &PropGroup) -> bool {
    props.sub("effects").is_some_and(|fx| {
        fx.children.iter().any(|c| match c {
            Node::Group(g) => reads_markers(g),
            Node::Prop(_) => false,
        })
    })
}
