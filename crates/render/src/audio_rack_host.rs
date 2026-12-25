//! The mixdown side of the audio effect framework
//! ([`effectcraft_effects::audio_rack`]). A child of `audio.rs` (it uses its private mix types),
//! kept in its own file so upstream's changes there merge cleanly; `layer_audio` hands a chain
//! over here only when it contains a rack effect, so chains of upstream effects keep upstream's
//! code path byte for byte.
//!
//! - **Parameters through the block.** A rack effect's animated parameters are evaluated on an
//!   absolute comp-sample grid ([`PARAM_STEP`], [`EXPR_PARAM_STEP`] for expressions, constant ones
//!   once) from the start of the pre-roll to the end of the block, so automation moves smoothly and
//!   the pre-roll runs with the values that applied then. The buffer starts on that grid, so the
//!   effect's sub-blocks fall on the same samples whatever the block split. Upstream effects in a
//!   mixed chain get their block-start parameters, as in `layer_audio`.
//! - **Latency.** The chain's summed [`audio_rack::latency`] is rendered past the block's end and
//!   dropped at the head, so a lookahead effect stays on the picture; each effect's parameters and
//!   `start` are shifted by the latency of the effects before it.
//! - **Up to an effect**. [`layer_audio_until`] runs the same code over only the first
//!   `upto` audio effects of a layer, so the EQ's live analyser can show the audio before and after
//!   an effect exactly as the mixdown hears it.
//! - **Sidechain keys**. An effect with a sidechain (Auto Duck) gets its key layer's
//!   audio over the very comp samples of its buffer ([`MixEnv::sidechain_key`]): a layer after its
//!   effects, before its levels; a track bus's sum after its effects, before its fader. A missing
//!   key, a cycle, the master bus or a bus keying a plain layer gives no key ([`key_check`],
//!   listed by [`sidechain_notes`]).

use effectcraft_effects::audio_rack::{self, Step};
use effectcraft_effects::{Params, audio_fx};
use effectcraft_project::audio_mix::{self, AudioBus};
use effectcraft_project::{Comp, ItemId, Layer, LayerId, Node, PropGroup, Property};
use effectcraft_time::Tick;

use super::{EXPR_LEVEL_STEP, LEVEL_STEP, MixEnv, audio_effect_groups, sample_tick};
use crate::{ExprHost, FootageSource};

/// Grid (comp samples) a rack effect's keyframed parameters are evaluated on: the grid of animated
/// Audio Levels.
const PARAM_STEP: i64 = LEVEL_STEP;

/// Grid of parameters with an expression (each evaluation runs the script).
const EXPR_PARAM_STEP: i64 = EXPR_LEVEL_STEP;

/// Every property of an effect group, in sub-groups too, with the key `MixEnv::params`
/// stores it under: a direct one by its match id, a nested one by its match path
/// (`band1/threshold`, what `effects::instantiate` builds from a `group/param` spec id).
fn props(g: &PropGroup) -> Vec<(String, &Property)> {
    fn walk<'a>(g: &'a PropGroup, pre: &str, out: &mut Vec<(String, &'a Property)>) {
        for c in &g.children {
            match c {
                Node::Prop(p) => out.push((format!("{pre}{}", p.match_id), p)),
                Node::Group(sg) => walk(sg, &format!("{pre}{}/", sg.match_id), out),
            }
        }
    }
    let mut out = Vec::new();
    walk(g, "", &mut out);
    out
}

/// The grid a rack effect's buffer must start on so its steps fall on the same samples in every
/// block: 512 with an expression, 64 with keyframes, 1 when nothing moves.
fn alignment(g: &PropGroup) -> i64 {
    let mut a = 1;
    for (_, p) in props(g) {
        if p.has_expression() {
            a = a.max(EXPR_PARAM_STEP);
        } else if p.is_animated() {
            a = a.max(PARAM_STEP);
        }
    }
    a
}

/// Of `chain` at `rate`: the pre-roll (frames: the effects' settle times and
/// latencies), each effect's latency (frames) and the grid its buffer must start on (the largest
/// [`alignment`] of its rack effects).
pub(super) fn chain_shape(chain: &[(&str, &PropGroup, Params)], rate: u32) -> (i64, Vec<usize>, i64) {
    let pre_s: f64 = chain.iter().map(|(id, _, p)| audio_rack::preroll_at(id, p, rate)).sum();
    let pre = if pre_s.is_finite() && pre_s > 0.0 { (pre_s * f64::from(rate)).ceil() as i64 } else { 0 };
    let lats: Vec<usize> = chain.iter().map(|(id, _, p)| audio_rack::latency(id, p, rate)).collect();
    let align = chain.iter().filter(|(id, _, _)| audio_rack::get(id).is_some()).map(|(_, g, _)| alignment(g)).max().unwrap_or(1);
    // And every effect's own block grid (Click Removal's), on the common multiple.
    let align = chain.iter().map(|(id, _, p)| i64::try_from(audio_rack::grid(id, p, rate)).unwrap_or(1)).fold(align, lcm);
    (pre, lats, align)
}

/// The least common multiple of two grids (at least 1; capped at 2^20 frames).
fn lcm(a: i64, b: i64) -> i64 {
    let (a, b) = (a.max(1), b.max(1));
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x).saturating_mul(b).min(1 << 20)
}

impl MixEnv<'_> {
    /// `layer_audio` for a chain with a rack effect: the layer's processed audio (effects applied,
    /// levels not) for comp sample indices `i0 .. i0 + n`. `fx` is the chain with its block-start
    /// parameters, in `audio_effect_groups` order.
    pub(super) fn rack_layer_audio(&self, l: &Layer, i0: i64, n: usize, fx: Vec<(&str, Params)>) -> Vec<f32> {
        self.rack_layer_audio_upto(l, i0, n, fx, usize::MAX)
    }

    /// [`MixEnv::rack_layer_audio`] over the first `upto` effects of the chain only (`fx` holds those).
    fn rack_layer_audio_upto(&self, l: &Layer, i0: i64, n: usize, fx: Vec<(&str, Params)>, upto: usize) -> Vec<f32> {
        let rate = self.rate;
        let chain: Vec<(&str, &PropGroup, Params)> = audio_effect_groups(l).take(upto).zip(fx).map(|((id, g), (_, p))| (id, g, p)).collect();
        // Backwards anywhere in the layer's chain plays the whole chain's
        // input backwards (the mixer's time mapping), so a prefix before it hears it reversed too.
        let reversed = plays_backwards(l);
        let (pre, lats, align) = chain_shape(&chain, rate);
        let lat = lats.iter().fold(0usize, |a, b| a.saturating_add(*b));
        let buf_start = (i0 - pre).div_euclid(align) * align;
        let head = usize::try_from(i0 - buf_start).unwrap_or(0);
        let m = head.saturating_add(n).saturating_add(lat);
        let mut buf = self.layer_raw(l, buf_start, m, reversed);
        self.run_chain(l, &chain, &lats, &mut buf, buf_start);
        let drop = head.saturating_add(lat).saturating_mul(2).min(buf.len());
        buf.drain(..drop);
        buf.resize(n * 2, 0.0);
        buf
    }

    /// Run `chain` (effect groups of layer `l` with their block-start parameters)
    /// over `buf`, whose frame 0 is comp sample `buf_start` (on the chain's grid, see
    /// [`chain_shape`]): rack effects get their automation steps, upstream effects their block-start
    /// parameters, and each effect's parameters and `start` are shifted by the latency (`lats`) of
    /// the effects before it. The layer chain above and the bus mixdown share it.
    pub(super) fn run_chain(&self, l: &Layer, chain: &[(&str, &PropGroup, Params)], lats: &[usize], buf: &mut [f32], buf_start: i64) {
        let rate = self.rate;
        let m = buf.len() / 2;
        let mut before = 0i64;
        for ((id, g, p), lat_i) in chain.iter().zip(lats) {
            // Frame k of the buffer reaches this effect as comp sample `origin + k`.
            let origin = buf_start - before;
            let start = super::fx_clock(l, sample_tick(origin, rate));
            match audio_rack::get(id) {
                // An effect with a sidechain gets its key over the same comp samples.
                Some(e) if e.sidechain_param().is_some() => {
                    let steps = self.rack_steps(l, g, origin, m);
                    let key = e.sidechain_param().and_then(|pid| p.get(pid)).and_then(effectcraft_project::Value::as_layer);
                    let key = key.and_then(|k| self.sidechain_key(l, LayerId(k), origin, m));
                    e.process_keyed(&steps, buf, key.as_deref(), rate, start);
                }
                Some(e) => {
                    let steps = self.rack_steps(l, g, origin, m);
                    match e.cached() {
                        // A cached effect mixes its processed signal from the cache.
                        Some(c) => self.cached_step(l, g, c, &steps, buf, origin),
                        None => e.process(&steps, buf, rate, start),
                    }
                }
                None => audio_fx::process(id, p, buf, rate, start),
            }
            before = before.saturating_add(i64::try_from(*lat_i).unwrap_or(i64::MAX));
        }
    }

    /// The automation steps of rack effect group `g` over `frames` buffer frames whose frame 0 is
    /// comp sample `origin`: one step at 0, then one on every grid point after it, the last at or
    /// past the end. Keyframed properties are evaluated at each step; properties with an expression
    /// take their value at the last [`EXPR_PARAM_STEP`] point at or before the step; constant ones
    /// are evaluated once.
    pub(super) fn rack_steps(&self, l: &Layer, g: &PropGroup, origin: i64, frames: usize) -> Vec<Step> {
        let rate = self.rate;
        let base = self.params(l, g, sample_tick(origin, rate));
        let all = props(g);
        let keyed: Vec<&(String, &Property)> = all.iter().filter(|(_, p)| p.is_animated() && !p.has_expression()).collect();
        let exprs: Vec<&(String, &Property)> = all.iter().filter(|(_, p)| p.has_expression()).collect();
        let grid = if !keyed.is_empty() {
            PARAM_STEP
        } else if !exprs.is_empty() {
            EXPR_PARAM_STEP
        } else {
            return vec![Step { at: 0, params: base }];
        };
        let end = origin.saturating_add(i64::try_from(frames).unwrap_or(i64::MAX));
        let mut steps = Vec::with_capacity(frames / grid as usize + 2);
        let mut expr_vals: Option<(i64, Vec<(String, effectcraft_project::Value)>)> = None;
        let mut s = origin;
        loop {
            let mut params = base.clone();
            if !keyed.is_empty() {
                let ctx = self.ctx(sample_tick(s, rate));
                for (key, p) in &keyed {
                    params.values.insert(key.clone(), ctx.value(l, p));
                }
            }
            if !exprs.is_empty() {
                let e = s.div_euclid(EXPR_PARAM_STEP) * EXPR_PARAM_STEP;
                if expr_vals.as_ref().is_none_or(|(k, _)| *k != e) {
                    let ctx = self.ctx(sample_tick(e, rate));
                    expr_vals = Some((e, exprs.iter().map(|(key, p)| (key.clone(), ctx.value(l, p))).collect()));
                }
                if let Some((_, vals)) = &expr_vals {
                    for (k, v) in vals {
                        params.values.insert(k.clone(), v.clone());
                    }
                }
            }
            steps.push(Step { at: usize::try_from(s - origin).unwrap_or(0), params });
            if s >= end {
                break;
            }
            s = (s.div_euclid(grid) + 1) * grid;
        }
        steps
    }

    /// The sidechain key `key` of an effect on layer `owner`, `n` frames from comp
    /// sample `i0` (the buffer's own samples): a layer's audio after its effects, before its levels;
    /// a track bus's sum after its effects, before its levels, volume and pan (D-T6). `None` (no
    /// ducking) when [`key_check`] refuses it, when the key layer is silent (its Audio switch off,
    /// a muted track, another layer soloed), or when resolving it would re-enter a key already
    /// being made on this thread (a visited set: it never recurses past it).
    fn sidechain_key(&self, owner: &Layer, key: LayerId, i0: i64, n: usize) -> Option<Vec<f32>> {
        let k = key_check(self.comp, owner, key).ok()?;
        let _guard = KeyGuard::enter(self.comp_id, owner.id)?;
        match k.audio_bus {
            Some(AudioBus::Track(t)) => Some(super::bus::track_key(self, k, t, i0, n)),
            Some(AudioBus::Master) => None,
            None => {
                let any_solo = self.comp.layers.iter().any(|x| x.switches.solo && super::audible(self.project, x));
                let plays = super::audible(self.project, k) && !(any_solo && !k.switches.solo) && k.stretch != 0.0 && !k.stretch.is_nan();
                plays.then(|| self.layer_audio(k, i0, n))
            }
        }
    }
}

// ---------------------------------------------------------------- sidechain keys

thread_local! {
    /// The (comp, layer) pairs whose sidechain keys are being made on this thread.
    static KEYS: std::cell::RefCell<Vec<(ItemId, LayerId)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Deepest chain of keys made inside one another (a key whose own effects listen to a key …).
const MAX_KEY_DEPTH: usize = 16;

/// Marks a layer's key as being made for as long as it lives.
struct KeyGuard;

impl KeyGuard {
    /// `None` when `(comp, layer)` is already being keyed on this thread (a cycle the static
    /// check missed, e.g. through an expression) or the chain is too deep.
    fn enter(comp: ItemId, layer: LayerId) -> Option<KeyGuard> {
        KEYS.with(|k| {
            let mut k = k.borrow_mut();
            if k.len() >= MAX_KEY_DEPTH || k.contains(&(comp, layer)) {
                return None;
            }
            k.push((comp, layer));
            Some(KeyGuard)
        })
    }
}

impl Drop for KeyGuard {
    fn drop(&mut self) {
        KEYS.with(|k| {
            k.borrow_mut().pop();
        });
    }
}

/// Why a sidechain key gives no key (the note `audio.bus.list` and Effect Controls show).
pub const NOTE_MISSING: &str = "Its sidechain layer is gone: no ducking.";
pub const NOTE_CYCLE: &str = "Its sidechain listens back to this layer (a cycle): no ducking.";
pub const NOTE_BUS_FOR_LAYER: &str = "A layer can't listen to a track bus (it is part of the bus's sum): no ducking.";
pub const NOTE_MASTER: &str = "The master bus can't be a sidechain: no ducking.";

/// The key layer ids an effect group's sidechain parameter takes: its value and every keyframe's.
fn group_keys<'a>(id: &str, g: &'a PropGroup) -> impl Iterator<Item = LayerId> + 'a {
    let prop = audio_rack::sidechain_param(id).and_then(|pid| g.get(pid));
    prop.into_iter().flat_map(|p| std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value))).filter_map(|v| v.as_layer()).map(LayerId)
}

/// Every "owner listens to key" edge of `comp`: enabled sidechain effects on any layer or live bus
/// (an inert bus never runs), each key as [`live_key`] resolves it.
fn key_edges(comp: &Comp) -> Vec<(LayerId, LayerId)> {
    comp.layers
        .iter()
        .enumerate()
        .filter(|(i, l)| l.audio_bus.is_none() || audio_mix::is_live(comp, *i))
        .flat_map(|(_, l)| audio_effect_groups(l).flat_map(move |(id, g)| group_keys(id, g).map(move |k| (l.id, live_key(comp, k)))))
        .collect()
}

/// The layer a sidechain set to `key` listens to: a track bus key is its
/// track, so a key bus that went inert (a duplicate of it above it in the stack is the one the
/// mixdown uses) resolves to the live bus of the same track; any other key is itself.
fn live_key(comp: &Comp, key: LayerId) -> LayerId {
    let Some((i, k)) = comp.layers.iter().enumerate().find(|(_, l)| l.id == key) else { return key };
    match k.audio_bus {
        Some(b @ AudioBus::Track(_)) if !audio_mix::is_live(comp, i) => {
            audio_mix::bus_index(comp, b).filter(|j| audio_mix::is_live(comp, *j)).and_then(|j| comp.layers.get(j)).map_or(key, |l| l.id)
        }
        _ => key,
    }
}

/// Does `from` reach `to` along `edges` (a visited set, so a cycle elsewhere ends the walk)?
fn reaches(edges: &[(LayerId, LayerId)], from: LayerId, to: LayerId) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![from];
    while let Some(x) = stack.pop() {
        if x == to {
            return true;
        }
        if seen.insert(x) {
            stack.extend(edges.iter().filter(|(a, _)| *a == x).map(|(_, b)| *b));
        }
    }
    false
}

/// Can layer `owner` of `comp` listen to layer `key`? The key layer, or the note
/// saying why not: it is missing, it is the master bus, it is a bus and `owner` isn't (a layer can't
/// wait for a sum it is part of), or it listens back to `owner` (a cycle: every effect on the cycle
/// passes through; one keyed by a layer on a cycle still ducks).
pub(super) fn key_check<'a>(comp: &'a Comp, owner: &Layer, key: LayerId) -> Result<&'a Layer, &'static str> {
    // An inert duplicate key bus listens through its track's live bus.
    let key = live_key(comp, key);
    let k = comp.layers.iter().find(|l| l.id == key).ok_or(NOTE_MISSING)?;
    match k.audio_bus {
        Some(AudioBus::Master) => return Err(NOTE_MASTER),
        Some(AudioBus::Track(_)) if owner.audio_bus.is_none() => return Err(NOTE_BUS_FOR_LAYER),
        _ => {}
    }
    if key == owner.id || reaches(&key_edges(comp), key, owner.id) {
        return Err(NOTE_CYCLE);
    }
    Ok(k)
}

/// One sidechain effect of a comp whose key gives no key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidechainNote {
    pub layer: LayerId,
    /// The effect group's uid.
    pub effect: u64,
    pub key: LayerId,
    /// One of the `NOTE_*` sentences.
    pub note: &'static str,
}

/// The enabled sidechain effects of `comp` (on layers and buses) whose key is set
/// but refused ([`key_check`]): for `audio.bus.list` and Effect Controls.
pub fn sidechain_notes(comp: &Comp) -> Vec<SidechainNote> {
    let mut out = vec![];
    for l in &comp.layers {
        for (id, g) in audio_effect_groups(l) {
            let Some(key) = group_keys(id, g).next() else { continue };
            if let Err(note) = key_check(comp, l, key) {
                out.push(SidechainNote { layer: l.id, effect: g.uid, key, note });
            }
        }
    }
    out
}

/// Layer `layer` of comp `comp`'s audio for `frames` frames from comp time `start` at
/// `rate` Hz (interleaved stereo) with only the first `upto` of its enabled audio effects applied,
/// through the very code the mixdown uses (per-step parameters, pre-roll, latency): `upto = 0` is
/// the layer's own audio, `upto` past the chain's length the whole chain. Levels, the Audio switch
/// and the de-click at the layer's ends are not applied. A missing comp or layer, or a zero rate,
/// gives silence.
#[allow(clippy::too_many_arguments)]
pub fn layer_audio_until(
    project: &effectcraft_project::Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp_id: ItemId,
    layer: LayerId,
    upto: usize,
    start: Tick,
    frames: usize,
    rate: u32,
) -> Vec<f32> {
    let silence = || vec![0.0f32; frames.saturating_mul(2)];
    let Some(comp) = project.comp(comp_id) else { return silence() };
    let Some(l) = comp.layers.iter().find(|l| l.id == layer) else { return silence() };
    if rate == 0 || l.stretch == 0.0 || l.stretch.is_nan() {
        return silence();
    }
    let env = MixEnv { project, footage, expr, comp_id, comp, rate, depth: 0 };
    let i0 = start.to_units_floor(i64::from(rate));
    let t = sample_tick(i0, rate);
    let fx: Vec<(&str, Params)> = audio_effect_groups(l).take(upto).map(|(id, g)| (id, env.params(l, g, t))).collect();
    if fx.is_empty() {
        return env.layer_raw(l, i0, frames, plays_backwards(l));
    }
    env.rack_layer_audio_upto(l, i0, frames, fx, upto)
}

/// Does layer `l`'s audio chain hold Backwards (its whole chain then hears
/// the layer's sound mirrored over its span)?
pub(super) fn plays_backwards(l: &Layer) -> bool {
    audio_effect_groups(l).any(|(id, _)| audio_fx::reverses(id))
}

/// The position of effect group `effect` (its uid) among `layer`'s enabled audio
/// effects (the chain [`layer_audio_until`] counts in), `None` when it is not one of them (a video
/// effect, disabled, or the layer's Effects switch is off).
pub fn audio_effect_index(layer: &Layer, effect: u64) -> Option<usize> {
    audio_effect_groups(layer).position(|(_, g)| g.uid == effect)
}

#[cfg(test)]
#[path = "tests_audio_rack.rs"]
mod tests;
