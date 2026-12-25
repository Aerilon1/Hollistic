//! `audio.normalize`: everything but the `Session` part. Each clip is measured alone, as it
//! sounds (its own Audio Levels, fades and effects, in the span it plays), in a copy of the
//! project where nothing else sounds and its track is at 0 dB; the gain that brings it to the
//! target is then added to its Audio Levels (the engine does the edit). A
//! clip whose Auto Duck listens to a layer outside the clip is so measured before its ducking (the
//! key is silent in the copy); the result and the toast say so ([`measured_before_ducking`]).

use std::collections::HashMap;

use effectcraft_effects::loudness::Snapshot;
use effectcraft_project::edit_sequence;
use effectcraft_project::{Comp, GroupKind, ItemId, Layer, LayerId, Project, PropGroup, Property};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::{Fault, Result};

/// The rate the clips are measured at.
pub const RATE: u32 = 48_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Loudness,
    Peak,
}

impl Mode {
    /// `loudness` or `peak`.
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "loudness" => Some(Mode::Loudness),
            "peak" => Some(Mode::Peak),
            _ => None,
        }
    }

    /// The name the result reports.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Loudness => "loudness",
            Mode::Peak => "peak",
        }
    }
}

/// `target` and `ceiling` must be numbers from -70 / -30 to 0.
pub fn check_levels(target: f64, ceiling: f64) -> Result<()> {
    for (name, v, lo) in [("target", target, -70.0), ("ceiling", ceiling, -30.0)] {
        if !v.is_finite() || v < lo || v > 0.0 {
            return Err(Fault::bad(format!("{name}: a number from {lo} to 0")));
        }
    }
    Ok(())
}

/// Clips measured as one: a linked picture + sound pair in a sequence is one clip (both layers get
/// the same gain, measured together); every other layer is a group of its own.
pub struct Group {
    pub ids: Vec<LayerId>,
    /// The union of the members' `[in, out)` within the composition.
    pub start: Tick,
    pub end: Tick,
}

/// The clips of a selection with sound, grouped, and the layers that were left out.
pub struct Grouping {
    pub groups: Vec<Group>,
    /// `{layer, reason}` rows of the layers skipped.
    pub skipped: Vec<Value>,
}

/// Group the selection `ids` of comp `cid` into the clips to measure. `link_of` is a layer's
/// picture + sound link key (only used when `sequence`). `together`: every clip
/// with sound is one group, measured as one programme (the pieces of one take) and given one gain.
pub fn group_clips(
    project: &Project,
    cid: ItemId,
    ids: &[LayerId],
    sequence: bool,
    together: bool,
    link_of: &dyn Fn(&Layer) -> Option<u64>,
) -> Result<Grouping> {
    let comp = project.comp(cid).ok_or(Fault::NoComp)?;
    // The clips with sound, grouped; the others are listed.
    let mut groups: Vec<Group> = Vec::new();
    let mut by_link: HashMap<u64, usize> = HashMap::new();
    let mut silent: Vec<LayerId> = Vec::new();
    for id in ids {
        let Some(l) = comp.layer(*id) else { continue };
        if !effectcraft_render::audio::audible(project, l) {
            silent.push(*id);
            continue;
        }
        let link = if sequence { link_of(l) } else { None };
        match link.and_then(|k| by_link.get(&k).copied()) {
            Some(g) => groups[g].ids.push(*id),
            None => {
                if let Some(k) = link {
                    by_link.insert(k, groups.len());
                }
                groups.push(Group { ids: vec![*id], start: Tick::MAX, end: Tick::MIN });
            }
        }
    }
    let mut skipped: Vec<Value> = Vec::new();
    // A silent layer linked to a clip with sound (a picture with detached sound) is not news.
    for id in silent {
        let part = sequence && comp.layer(id).and_then(link_of).is_some_and(|k| by_link.contains_key(&k));
        if !part {
            skipped.push(json!({"layer": id.0, "reason": "no audio"}));
        }
    }
    groups.retain_mut(|g| {
        for l in g.ids.iter().filter_map(|id| comp.layer(*id)) {
            g.start = g.start.min(l.in_point);
            g.end = g.end.max(l.out_point);
        }
        g.start = g.start.max(Tick::ZERO);
        g.end = g.end.min(comp.duration);
        let empty = g.end <= g.start;
        if empty {
            skipped.extend(g.ids.iter().map(|id| json!({"layer": id.0, "reason": "outside the composition"})));
        }
        !empty
    });
    // Merged after the clips outside the composition are left out (merged
    // before, they took the gain without being measured): the span covers the groups' spans.
    if together && groups.len() > 1 {
        let (start, end) = groups.iter().fold((Tick::MAX, Tick::MIN), |(a, b), g| (a.min(g.start), b.max(g.end)));
        let ids: Vec<LayerId> = groups.iter().flat_map(|g| g.ids.iter().copied()).collect();
        groups = vec![Group { ids, start, end }];
    }
    if groups.is_empty() {
        return Err(Fault::bad("none of the selected layers has sound to measure"));
    }
    Ok(Grouping { groups, skipped })
}

/// The sample frames each group is measured over at `rate`.
pub fn frame_counts(groups: &[Group], rate: u32) -> Vec<u64> {
    groups.iter().map(|g| (g.end.to_units_floor(i64::from(rate)) - g.start.to_units_floor(i64::from(rate))).max(0) as u64).collect()
}

/// Everything about a layer that its sound depends on and that an edit could change while the
/// measurement runs: compared when the gain is applied, so such an edit is not overwritten.
#[derive(Clone, PartialEq)]
pub struct Print {
    levels: Option<Property>,
    effects: Option<PropGroup>,
    remap: Option<Property>,
    span: [Tick; 3],
    stretch: f64,
    audio: bool,
}

pub fn print_of(l: &Layer) -> Print {
    Print {
        levels: l.props.prop(edit_sequence::LEVELS).cloned(),
        effects: l.effects().cloned(),
        remap: l.props.get("timeRemap").cloned(),
        span: [l.in_point, l.out_point, l.start_time],
        stretch: l.stretch,
        audio: l.switches.audio,
    }
}

/// The prints of every layer of `groups`.
pub fn prints(comp: &Comp, groups: &[Group]) -> Vec<(LayerId, Print)> {
    groups.iter().flat_map(|g| g.ids.iter()).filter_map(|id| Some((*id, print_of(comp.layer(*id)?)))).collect()
}

/// Refuse when a measured layer's print changed since `before` was taken.
pub fn check_prints(comp: &Comp, before: &[(LayerId, Print)]) -> Result<()> {
    for (id, print) in before {
        if comp.layer(*id).map(print_of).as_ref() != Some(print) {
            return Err(Fault::bad("a clip's levels, effects or timing changed while it was measured: nothing was changed, run Normalize Audio again"));
        }
    }
    Ok(())
}

/// The measuring copy: only the group sounds, no solo, its track at 0 dB, without the buses.
pub struct MeasuringCopy {
    proj: Project,
    cid: ItemId,
    original: HashMap<LayerId, bool>,
}

impl MeasuringCopy {
    pub fn new(project: &Project, cid: ItemId) -> Self {
        let mut proj = project.clone();
        let original: HashMap<LayerId, bool> = proj.comp(cid).map(|c| c.layers.iter().map(|l| (l.id, l.switches.audio)).collect()).unwrap_or_default();
        if let Some(edit) = proj.comp_mut(cid).and_then(|c| c.edit.as_mut()) {
            for t in edit.audio_tracks.iter_mut() {
                t.gain_db = 0.0;
                t.pan = 0.0;
            }
        }
        // A clip is measured without the buses after it.
        if let Some(c) = proj.comp_mut(cid) {
            c.layers.retain(|l| l.audio_bus.is_none());
        }
        MeasuringCopy { proj, cid, original }
    }

    /// Let only `ids` sound (those that did before), nothing solo.
    pub fn only(&mut self, ids: &[LayerId]) {
        if let Some(c) = self.proj.comp_mut(self.cid) {
            for l in c.layers.iter_mut() {
                l.switches.solo = false;
                l.switches.audio = self.original.get(&l.id).copied().unwrap_or(false) && ids.contains(&l.id);
            }
        }
    }

    pub fn project(&self) -> &Project {
        &self.proj
    }
}

/// The gain (dB) that brings a clip measured as `s` to `target`, with what was measured and
/// whether the true-peak `ceiling` held it back (loudness mode). `Err`: why it can't be measured.
pub fn plan_gain(mode: Mode, target: f64, ceiling: f64, true_peak: bool, s: &Snapshot) -> std::result::Result<(f64, f64, bool), &'static str> {
    match mode {
        Mode::Loudness => {
            let measured = s.integrated.filter(|v| v.is_finite()).ok_or("too quiet or too short to measure")?;
            let gain = target - measured;
            match s.true_peak.filter(|v| v.is_finite()) {
                Some(tp) if tp + gain > ceiling => Ok((measured, ceiling - tp, true)),
                _ => Ok((measured, gain, false)),
            }
        }
        Mode::Peak => {
            let measured = (if true_peak { s.true_peak } else { s.sample_peak }).filter(|v| v.is_finite() && *v > -90.0).ok_or("silent")?;
            Ok((measured, target - measured, false))
        }
    }
}

/// One group's outcome: the layers, what was measured, the gain and whether the ceiling limited it.
pub type Planned = (Vec<LayerId>, f64, f64, bool);

/// The groups that could not be measured, with why.
pub type Unmeasurable = Vec<(Vec<LayerId>, &'static str)>;

/// The gain of every layer of `plans`.
pub fn shifts(plans: &[Planned]) -> Vec<(LayerId, f64)> {
    plans.iter().flat_map(|(ids, _, gain, _)| ids.iter().map(|id| (*id, *gain))).collect()
}

/// The command's result (with its toast) once the gains are applied. `skipped` already holds the
/// layers left out when grouping; the unmeasurable groups are added to it.
pub fn summary(
    mode: Mode,
    target: f64,
    true_peak: bool,
    together: bool,
    plans: &[Planned],
    unmeasurable: &[(Vec<LayerId>, &'static str)],
    mut skipped: Vec<Value>,
) -> Value {
    let mut layers = Vec::new();
    for (ids, measured, gain, limited) in plans {
        for id in ids {
            let mut row = json!({"layer": id.0, "measured": measured, "gain": gain});
            if *limited {
                row["limited"] = json!(true);
            }
            layers.push(row);
        }
    }
    for (ids, why) in unmeasurable {
        skipped.extend(ids.iter().map(|id| json!({"layer": id.0, "reason": why})));
    }
    let unit = if mode == Mode::Loudness {
        "LUFS"
    } else if true_peak {
        "dBTP"
    } else {
        "dBFS"
    };
    // (a group measured together counts its layers)
    let clips = if together { plans.iter().map(|p| p.0.len()).sum() } else { plans.len() };
    let mut toast = if clips == 0 {
        "Nothing to normalize".to_string()
    } else {
        format!("Normalized {clips} clip{}{} to {target:.1} {unit}", if clips == 1 { "" } else { "s" }, if together && clips > 1 { " together" } else { "" })
    };
    if plans.iter().any(|p| p.3) {
        toast.push_str(" (limited by the ceiling)");
    }
    if !skipped.is_empty() {
        toast.push_str(&format!(", {} skipped", skipped.len()));
    }
    json!({
        "mode": mode.name(),
        "target": target,
        "together": together,
        "layers": layers,
        "skipped": skipped,
        "toast": toast,
    })
}

/// What a clip measured with its Auto Duck's key silenced says.
pub const BEFORE_DUCKING: &str = "measured before ducking: Auto Duck's key was silent";

/// The layers of `ids` (one group, measured alone) whose enabled audio chain
/// holds a sidechain effect (Auto Duck) keyed to a layer outside `ids` that sounds in `comp`: the
/// measuring copy silences that key, so the clip is measured before its ducking (that keeps that
/// and says so). A key the mixer refuses anyway (missing, a cycle, a bus keying a layer:
/// `sidechain_notes`) doesn't duck in the mix either, and isn't counted.
pub fn measured_before_ducking(project: &Project, comp: &Comp, ids: &[LayerId]) -> Vec<LayerId> {
    let refused = effectcraft_render::audio::sidechain_notes(comp);
    let mut out = Vec::new();
    for l in ids.iter().filter_map(|id| comp.layer(*id)).filter(|l| l.switches.effects) {
        let groups = l.effects().into_iter().flat_map(|fx| fx.groups()).filter(|g| g.enabled);
        let ducked = groups.filter_map(|g| match &g.kind {
            GroupKind::Effect { effect } if effectcraft_effects::audio_fx::is_audio_effect(effect) => {
                Some((g, effectcraft_effects::audio_rack::sidechain_param(effect)?))
            }
            _ => None,
        });
        let silenced = ducked.into_iter().any(|(g, pid)| {
            let Some(p) = g.get(pid) else { return false };
            let keys = std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)).filter_map(|v| v.as_layer()).map(LayerId);
            let refused_here = |k: LayerId| refused.iter().any(|n| n.layer == l.id && n.effect == g.uid && n.key == k);
            keys.into_iter().any(|k| {
                !ids.contains(&k)
                    && !refused_here(k)
                    && comp.layer(k).is_some_and(|kl| kl.audio_bus.is_none() && effectcraft_render::audio::audible(project, kl))
            })
        });
        if silenced {
            out.push(l.id);
        }
    }
    out
}

/// Notes [`BEFORE_DUCKING`] on the rows of `result` ([`summary`]'s) whose
/// layer is one of `ducked` (with its name), and adds the clips' names to the toast (the task's
/// status line). Layers without a row (skipped, unmeasurable) get nothing.
pub fn note_ducking(result: &mut Value, ducked: &[(LayerId, String)]) {
    let mut names: Vec<&str> = Vec::new();
    if let Some(rows) = result.get_mut("layers").and_then(Value::as_array_mut) {
        for row in rows {
            let id = row.get("layer").and_then(Value::as_u64);
            if let Some((_, name)) = ducked.iter().find(|(l, _)| Some(l.0) == id) {
                row["note"] = json!(BEFORE_DUCKING);
                if !names.contains(&name.as_str()) {
                    names.push(name);
                }
            }
        }
    }
    if names.is_empty() {
        return;
    }
    const SHOWN: usize = 3;
    let mut who = names.iter().take(SHOWN).copied().collect::<Vec<_>>().join(", ");
    if names.len() > SHOWN {
        who.push_str(&format!(" and {} more", names.len() - SHOWN));
    }
    let toast = result.get("toast").and_then(Value::as_str).unwrap_or_default().to_string();
    result["toast"] = json!(format!("{toast}; {who} {BEFORE_DUCKING}"));
}
