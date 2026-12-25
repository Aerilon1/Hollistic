//! Track and master audio buses in the mixdown (decision D-T1), and track pan.
//! A child of `audio.rs` (it uses its private mix types), kept in its own file so upstream's
//! changes there merge cleanly.
//!
//! A bus is a hidden Null layer at the bottom of the stack ([`Layer::audio_bus`]) whose enabled
//! audio effects and Audio Levels process a sum: an audio track's clips (a sequence's track bus)
//! or the whole comp (the master bus). Signal flow per block:
//! 1. each clip: its own effects and Audio Levels (and fades), as before;
//! 2. clips on a track without a processing bus (and layers without an audio lane): the track's
//!    volume, pan and constant bus level per clip (`levels`), straight into the master sum;
//! 3. clips on a track whose bus processes: summed without the track volume or pan, then the
//!    bus's effects, its Audio Levels (track automation, on the 64-sample grid), then the track
//!    volume and pan, into the master sum;
//! 4. the master bus's effects, then its Audio Levels (the master fader).
//!
//! **Bit-identical without buses.** [`plan`] is `None` unless a bus has an enabled audio effect
//! (other than [`audio_rack::layers_only`] ones, which pass through on a bus, D-T5) or animated
//! Audio Levels; then `mix_into` keeps its own loop and a constant bus level only multiplies the
//! gains ([`fold_master`], [`track_gains`]): ×1.0 at 0 dB, so a bus with no effects, or only
//! disabled ones, changes no sample, and pan 0 neither.
//!
//! **Block independence.** As layer effects do, each bus chain runs from a cleared state over a
//! pre-roll (its effects' settle times and latencies) before the samples it delivers, on its rack
//! effects' parameter grid, and its latency is rendered past the end and dropped at the head: the
//! master's input starts its pre-roll before the block, each track bus's input its own pre-roll
//! before that. Preview and export blocks give the same samples. Bus in / out points are ignored
//! (a bus spans the comp), and so are its Audio and Solo switches; its Effects switch (Render
//! Settings ▸ Effects All Off included) bypasses its effects.
//!
//! Duplicates (a pasted or duplicated bus) are inert: the first bus of a key in stack order is the
//! one used ([`audio_mix::is_live`]); so are track buses of a comp that is no longer a sequence
//! (D-T8). A precomp's own master bus applies to that precomp's sum (the nested mix runs its own
//! plan).
//!
//! A bus effect with a sidechain (Auto Duck) can listen to another track bus
//! ([`track_key`]: its sum after its effects, before its levels, volume and pan) or a layer; the
//! key is made on demand over the buffer's own samples, with its own pre-roll before them.

use std::collections::HashMap;

use effectcraft_effects::{Params, audio_rack};
use effectcraft_project::audio_mix::{self, AudioBus};
use effectcraft_project::{Comp, ItemId, Layer, LayerId, Project, PropGroup, edit_sequence};
use effectcraft_time::Tick;

use super::rack_host::chain_shape;
use super::{MixEnv, add_layer, audible, audio_effect_groups, db_to_gain, level_step, levels, sample_tick};
use crate::{ExprHost, FootageSource};

/// The buses a mix block runs through (stack indices into the comp's layers).
pub(super) struct Plan {
    /// The live master bus, processing or not (its constant level is applied here too).
    master: Option<usize>,
    /// Live track buses that process: (audio track, stack index).
    tracks: Vec<(u16, usize)>,
}

/// A bus's effect chain: its enabled audio effects except the layers-only ones.
type Chain<'a> = Vec<(&'a str, &'a PropGroup, Params)>;

/// The effects of bus layer `b` that run on a bus, with their parameters at comp time `t`.
fn chain<'a>(env: &MixEnv, b: &'a Layer, t: Tick) -> Chain<'a> {
    audio_effect_groups(b).filter(|(id, _)| !audio_rack::layers_only(id)).map(|(id, g)| (id, g, env.params(b, g, t))).collect()
}

/// Bus layer `b` changes its sum over time or through effects (else at most a constant gain).
fn processes(b: &Layer) -> bool {
    level_step(b).is_some() || audio_effect_groups(b).any(|(id, _)| !audio_rack::layers_only(id))
}

/// The bus plan of a mix block, `None` when every bus is at most a constant gain (then `mix_into`
/// mixes as it always did).
pub(super) fn plan(env: &MixEnv) -> Option<Plan> {
    let comp = env.comp;
    if !comp.layers.iter().any(edit_sequence::is_bus) {
        return None;
    }
    let mut master = None;
    let mut tracks = Vec::new();
    let mut any = false;
    // A soloed layer (its Solo switch) silences every track it isn't on.
    let layer_solo = comp.layers.iter().any(|l| l.switches.solo && audible(env.project, l));
    for (i, b) in comp.layers.iter().enumerate() {
        let Some(key) = b.audio_bus else { continue };
        if !audio_mix::is_live(comp, i) {
            continue;
        }
        let active = processes(b);
        match key {
            AudioBus::Master => {
                master = Some(i);
                any |= active;
            }
            // Not for a muted track (nor one another track's solo silences):
            // mute / solo silence the clips, and the bus's own sound (a Tone, a tail) goes too.
            AudioBus::Track(n) if active && !track_silenced(comp, n) && !(layer_solo && !has_soloed_clip(env, n)) => {
                tracks.push((n, i));
                any = true;
            }
            AudioBus::Track(_) => {}
        }
    }
    any.then_some(Plan { master, tracks })
}

/// Audio track `n` of the sequence is muted, or another track is soloed.
fn track_silenced(comp: &Comp, n: u16) -> bool {
    let Some(e) = comp.edit.as_ref() else { return false };
    let solo = e.audio_tracks.iter().any(|t| t.solo);
    e.audio_tracks.get(usize::from(n)).is_some_and(|t| t.off || (solo && !t.solo))
}

/// A soloed, audible clip plays on audio track `n`.
fn has_soloed_clip(env: &MixEnv, n: u16) -> bool {
    env.comp.layers.iter().any(|l| l.switches.solo && audible(env.project, l) && l.clip.as_ref().and_then(|c| c.audio) == Some(n))
}

/// `mix_into`'s gains × the master bus's constant level (the master fader without automation).
/// Only called when [`plan`] is `None`, so that level is constant.
pub(super) fn fold_master(env: &MixEnv, gl: f32, gr: f32) -> (f32, f32) {
    let Some(b) = audio_mix::bus_index(env.comp, AudioBus::Master).and_then(|i| env.comp.layers.get(i)) else { return (gl, gr) };
    let (l, r) = levels(env, b, Tick::ZERO, false);
    (gl * l, gr * r)
}

/// The per-clip gains of the sequence track clip `l` plays on: the track volume, its pan and the
/// constant level of its bus when that bus doesn't process (a processing bus's members are mixed
/// without them). Exactly the track volume without pan or bus.
pub(super) fn track_gains(env: &MixEnv, l: &Layer, t: Tick) -> (f32, f32) {
    let track = db_to_gain(edit_sequence::track_gain_db(env.comp, l));
    let (pl, pr) = edit_sequence::pan_gains(edit_sequence::track_pan(env.comp, l));
    let (bl, br) = constant_bus_level(env, l, t);
    (track * pl as f32 * bl, track * pr as f32 * br)
}

/// The constant Audio Levels of the live bus of clip `l`'s audio track, (1, 1) without one.
fn constant_bus_level(env: &MixEnv, l: &Layer, t: Tick) -> (f32, f32) {
    let Some(n) = l.clip.as_ref().and_then(|c| c.audio) else { return (1.0, 1.0) };
    if env.comp.edit.is_none() {
        return (1.0, 1.0);
    }
    let Some(i) = audio_mix::bus_index(env.comp, AudioBus::Track(n)) else { return (1.0, 1.0) };
    match env.comp.layers.get(i) {
        Some(b) if audio_mix::is_live(env.comp, i) && level_step(b).is_none() => levels(env, b, t, false),
        _ => (1.0, 1.0),
    }
}

/// The volume and pan gains of audio track `n` of the sequence (a track bus applies them after
/// its effects).
fn track_mix(comp: &Comp, n: u16) -> (f32, f32) {
    let Some(t) = comp.edit.as_ref().and_then(|e| e.audio_tracks.get(usize::from(n))) else { return (1.0, 1.0) };
    let gain = db_to_gain(if t.gain_db.is_finite() { t.gain_db } else { 0.0 });
    let (pl, pr) = edit_sequence::pan_gains(t.pan);
    (gain * pl as f32, gain * pr as f32)
}

/// Sum of the frames of `lats`.
fn total(lats: &[usize]) -> usize {
    lats.iter().fold(0usize, |a, b| a.saturating_add(*b))
}

/// Bus layer `b`'s Audio Levels over `buf` (frame 0 = comp sample `i0`): constant, or on the
/// absolute grid of animated levels with the same interpolation as a clip's.
fn apply_levels(env: &MixEnv, b: &Layer, i0: i64, buf: &mut [f32]) {
    let rate = env.rate;
    let n = buf.len() / 2;
    if n == 0 {
        return;
    }
    let Some(step) = level_step(b) else {
        let (l, r) = levels(env, b, sample_tick(i0, rate), false);
        if l != 1.0 || r != 1.0 {
            for f in buf.as_chunks_mut::<2>().0 {
                f[0] *= l;
                f[1] *= r;
            }
        }
        return;
    };
    let k0 = i0.div_euclid(step);
    let i_b = i0.saturating_add(i64::try_from(n).unwrap_or(i64::MAX));
    let gains: Vec<(f32, f32)> = (k0..=(i_b - 1).div_euclid(step) + 1).map(|k| levels(env, b, sample_tick(k * step, rate), false)).collect();
    for (i, f) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let s = i0 + i as i64;
        let k = usize::try_from(s.div_euclid(step) - k0).unwrap_or(0);
        let (Some(p), Some(q)) = (gains.get(k), gains.get(k + 1)) else { continue };
        let x = s.rem_euclid(step) as f32 / step as f32;
        f[0] *= p.0 + (q.0 - p.0) * x;
        f[1] *= p.1 + (q.1 - p.1) * x;
    }
}

/// Drop `head` frames from the front of `buf` and keep `frames` (padding with silence).
fn keep(buf: &mut Vec<f32>, head: usize, frames: usize) {
    let drop = head.saturating_mul(2).min(buf.len());
    buf.drain(..drop);
    buf.resize(frames.saturating_mul(2), 0.0);
}

/// `mix_into` through the buses of `plan`: `out` (frame 0 = comp time `start`) += the mix × `gl` /
/// `gr`. with `taps`, also the per-track stats of the delivered block (the tracks'
/// post-bus, post-fader sums); the samples are the same as without.
pub(super) fn mix(env: &MixEnv, plan: &Plan, start: Tick, out: &mut [f32], gl: f32, gr: f32, mut taps: Option<&mut Taps>) {
    // With a chunk cache active, the buses' outputs come in chunks on a fixed grid.
    let buses: Vec<&Layer> = plan.master.iter().chain(plan.tracks.iter().map(|(_, i)| i)).filter_map(|i| env.comp.layers.get(*i)).collect();
    if let Some((chunks, fp)) = super::chunks::bus_chunks(env, &buses) {
        // A peeking mix (an audio scrub) uses the chunks only when every one it
        // needs is there; otherwise it mixes per block below.
        let Some(missed) = super::chunks::peek_misses() else { return mix_chunked(env, plan, &chunks, fp, start, out, gl, gr, taps) };
        let mut tmp = vec![0.0f32; out.len()];
        mix_chunked(env, plan, &chunks, fp, start, &mut tmp, gl, gr, taps.as_deref_mut());
        if super::chunks::peek_misses() == Some(missed) {
            add_into(out, &tmp);
            return;
        }
    }
    let comp = env.comp;
    let rate = env.rate;
    let frames = out.len() / 2;
    let s0 = start.to_units_floor(i64::from(rate));
    // Effects take their block-start parameters (rack effects follow their keys through the
    // buffer), as on layers.
    let t0 = sample_tick(s0, rate);
    let master = plan.master.and_then(|i| comp.layers.get(i));
    let m_chain = master.map(|b| chain(env, b, t0)).unwrap_or_default();
    let (m_pre, m_lats, m_align) = chain_shape(&m_chain, rate);
    let m_lat = total(&m_lats);
    // The master's input: its pre-roll before the block, its latency after it.
    let m_start = (s0 - m_pre).div_euclid(m_align.max(1)) * m_align.max(1);
    let m_head = usize::try_from(s0 - m_start).unwrap_or(0);
    let m_len = m_head.saturating_add(frames).saturating_add(m_lat);
    let mut sum = vec![0.0f32; m_len.saturating_mul(2)];

    let any_solo = comp.layers.iter().any(|l| l.switches.solo && audible(env.project, l));
    let plays = |l: &Layer| audible(env.project, l) && !(any_solo && !l.switches.solo) && l.stretch != 0.0 && !l.stretch.is_nan();
    let bus_track = |l: &Layer| l.clip.as_ref().and_then(|c| c.audio).filter(|n| plan.tracks.iter().any(|(t, _)| t == n));

    // Clips on tracks without a processing bus, and layers without an audio lane: as before. When
    // tapped, each goes through a zeroed scratch (`0 + x = x`, then the same `sum + x`), which a
    // lane's tap buffer also collects.
    let mut lanes: HashMap<u16, Vec<f32>> = HashMap::new();
    for l in comp.layers.iter().filter(|l| plays(l) && bus_track(l).is_none()) {
        if taps.is_none() {
            add_layer(env, l, m_start, &mut sum, 1.0, 1.0, true);
            continue;
        }
        let mut scratch = vec![0.0f32; sum.len()];
        add_layer(env, l, m_start, &mut scratch, 1.0, 1.0, true);
        add_into(&mut sum, &scratch);
        if let Some(n) = l.clip.as_ref().and_then(|c| c.audio) {
            add_into(lanes.entry(n).or_insert_with(|| vec![0.0f32; sum.len()]), &scratch);
        }
    }
    // The delivered block inside a track's m_len-frame buffer.
    let window = |buf: &[f32]| buf.get(m_head.saturating_mul(2)..m_head.saturating_add(frames).saturating_mul(2)).map(<[f32]>::to_vec);
    if let Some(taps) = taps.as_deref_mut() {
        for (n, buf) in &lanes {
            if let (Some(slot), Some(w)) = (taps.tracks.get_mut(usize::from(*n)), window(buf)) {
                *slot = TapStats::of(&w, 1.0, 1.0);
            }
        }
    }
    // Each processing track bus: its clips, its effects, its levels, then the track volume and pan.
    for &(n, bi) in &plan.tracks {
        let Some(b) = comp.layers.get(bi) else { continue };
        let fx = chain(env, b, t0);
        let (pre, lats, align) = chain_shape(&fx, rate);
        let lat = total(&lats);
        let b_start = (m_start - pre).div_euclid(align.max(1)) * align.max(1);
        let head = usize::try_from(m_start - b_start).unwrap_or(0);
        let len = head.saturating_add(m_len).saturating_add(lat);
        let mut buf = vec![0.0f32; len.saturating_mul(2)];
        for l in comp.layers.iter().filter(|l| plays(l) && bus_track(l) == Some(n)) {
            add_layer(env, l, b_start, &mut buf, 1.0, 1.0, false);
        }
        env.run_chain(b, &fx, &lats, &mut buf, b_start);
        keep(&mut buf, head.saturating_add(lat), m_len);
        apply_levels(env, b, m_start, &mut buf);
        let (tl, tr) = track_mix(comp, n);
        if let Some(taps) = taps.as_deref_mut()
            && let (Some(slot), Some(w)) = (taps.tracks.get_mut(usize::from(n)), window(&buf))
        {
            *slot = TapStats::of(&w, tl, tr);
        }
        for (o, f) in sum.as_chunks_mut::<2>().0.iter_mut().zip(buf.as_chunks::<2>().0) {
            o[0] += f[0] * tl;
            o[1] += f[1] * tr;
        }
    }
    // The master: its effects, then its levels (the master fader).
    if let Some(b) = master {
        env.run_chain(b, &m_chain, &m_lats, &mut sum, m_start);
    }
    keep(&mut sum, m_head.saturating_add(m_lat), frames);
    if let Some(b) = master {
        apply_levels(env, b, s0, &mut sum);
    }
    for (o, f) in out.as_chunks_mut::<2>().0.iter_mut().zip(sum.as_chunks::<2>().0) {
        o[0] += f[0] * gl;
        o[1] += f[1] * gr;
    }
}

/// [`mix`] with the outputs of the track buses (after their effects, before their
/// levels) and of the master bus (after its effects, before its fader) made in chunks on a fixed
/// grid ([`super::chunks`]): each chunk is the same code as [`mix`] over the chunk's span (its
/// clips, the bus chain from a cleared state over its pre-roll, its latency dropped), so the
/// samples depend only on the grid, not on the block. Levels, track volume and pan are applied
/// per sample on their absolute grid after the cut; taps measure the delivered block as before.
#[allow(clippy::too_many_arguments)]
fn mix_chunked(
    env: &MixEnv,
    plan: &Plan,
    chunks: &super::chunks::AudioChunks,
    fp: u64,
    start: Tick,
    out: &mut [f32],
    gl: f32,
    gr: f32,
    taps: Option<&mut Taps>,
) {
    use super::chunks::{Job, bus_chunk_frames, bus_cut, bus_missing, read_failures, run_jobs, warm_layers, warming};
    let comp = env.comp;
    let rate = env.rate;
    let frames = out.len() / 2;
    let s0 = start.to_units_floor(i64::from(rate));
    let master = plan.master.and_then(|i| comp.layers.get(i));
    let any_solo = comp.layers.iter().any(|l| l.switches.solo && audible(env.project, l));
    let plays = |l: &Layer| audible(env.project, l) && !(any_solo && !l.switches.solo) && l.stretch != 0.0 && !l.stretch.is_nan();
    let bus_track = |l: &Layer| l.clip.as_ref().and_then(|c| c.audio).filter(|n| plan.tracks.iter().any(|(t, _)| t == n));
    let aligned = |s: i64, a: i64| s.div_euclid(a.max(1)) * a.max(1);
    // Pre-roll + latency of a chain at comp time 0: what its chunk length is chosen from.
    let shape0 = |b: &Layer| {
        let fx = chain(env, b, Tick::ZERO);
        let (pre, lats, _) = chain_shape(&fx, rate);
        pre.saturating_add(i64::try_from(total(&lats)).unwrap_or(0))
    };

    // Track bus `n`'s chunk length and salted fingerprint.
    let track_key = |n: u16, b: &Layer| (bus_chunk_frames(chunks, shape0(b), rate), fp ^ (0x5452_4143_4b00_0000 | u64::from(n)));
    // Track bus `n` (layer `b`) after its effects, `len` frames from comp sample `i0`.
    let track_out = |n: u16, b: &Layer, i0: i64, len: usize| -> Vec<f32> {
        let (k, what) = track_key(n, b);
        bus_cut(chunks, env, what, i0, len, k, |at| {
            let fx = chain(env, b, sample_tick(at, rate));
            let (pre, lats, align) = chain_shape(&fx, rate);
            let lat = total(&lats);
            let b_start = aligned(at - pre, align);
            let head = usize::try_from(at - b_start).unwrap_or(0);
            let kk = usize::try_from(k).unwrap_or(0);
            let mut buf = vec![0.0f32; head.saturating_add(kk).saturating_add(lat).saturating_mul(2)];
            warm_layers(env, comp.layers.iter().filter(|l| plays(l) && bus_track(l) == Some(n)), b_start, buf.len() / 2);
            for l in comp.layers.iter().filter(|l| plays(l) && bus_track(l) == Some(n)) {
                add_layer(env, l, b_start, &mut buf, 1.0, 1.0, false);
            }
            env.run_chain(b, &fx, &lats, &mut buf, b_start);
            keep(&mut buf, head.saturating_add(lat), kk);
            buf
        })
    };
    // Every processing track's output (its levels, volume and pan applied) into `sum` (frame 0 =
    // comp sample `i0`). `made[j]`: track j's output the warm-up made (the
    // cache may have evicted its chunks since, under the warm-up's other builds).
    let tracks_into = |sum: &mut [f32], i0: i64, mut made: Vec<Option<Vec<f32>>>| {
        for (j, &(n, bi)) in plan.tracks.iter().enumerate() {
            let Some(b) = comp.layers.get(bi) else { continue };
            let mut buf = made.get_mut(j).and_then(Option::take).unwrap_or_else(|| track_out(n, b, i0, sum.len() / 2));
            apply_levels(env, b, i0, &mut buf);
            let (tl, tr) = track_mix(comp, n);
            for (o, f) in sum.as_chunks_mut::<2>().0.iter_mut().zip(buf.as_chunks::<2>().0) {
                o[0] += f[0] * tl;
                o[1] += f[1] * tr;
            }
        }
    };
    // Before `layers_into` and `tracks_into` over `len` frames from `i0`: the track
    // chunks the cache lacks, and the layers' outside a track, built on several threads (each
    // track's build warms its own clips: `track_out`). The serial sums then read them. 2030
    // review: with a track missing, every track's output over the span is made here and handed to
    // `tracks_into` (the same samples; reading them back from the cache rebuilt any the other
    // builds had evicted), except one whose build saw a source read fail (made again there, on
    // the mixing thread, as without a warm-up).
    let warm = |i0: i64, len: usize| -> Vec<Option<Vec<f32>>> {
        let mut made: Vec<Option<Vec<f32>>> = vec![None; plan.tracks.len()];
        if !warming() {
            return made;
        }
        let track_out = &track_out;
        let any_missing = plan.tracks.iter().any(|&(n, bi)| {
            comp.layers.get(bi).is_some_and(|b| {
                let (k, what) = track_key(n, b);
                bus_missing(chunks, env, what, i0, len, k)
            })
        });
        let mut jobs: Vec<Job<'_>> = vec![];
        if any_missing {
            for (slot, &(n, bi)) in made.iter_mut().zip(&plan.tracks) {
                let Some(b) = comp.layers.get(bi) else { continue };
                jobs.push(Box::new(move || {
                    let failures = read_failures();
                    let buf = track_out(n, b, i0, len);
                    if read_failures() == failures {
                        *slot = Some(buf);
                    }
                }));
            }
        }
        jobs.push(Box::new(move || warm_layers(env, comp.layers.iter().filter(|l| plays(l) && bus_track(l).is_none()), i0, len)));
        run_jobs(jobs);
        made
    };
    // The layers that aren't on a processing track, into `sum` (frame 0 = comp sample `i0`).
    let layers_into = |sum: &mut [f32], i0: i64| {
        for l in comp.layers.iter().filter(|l| plays(l) && bus_track(l).is_none()) {
            add_layer(env, l, i0, sum, 1.0, 1.0, true);
        }
    };

    let master_fx = master.filter(|b| audio_effect_groups(b).any(|(id, _)| !audio_rack::layers_only(id)));
    let mut sum = match master_fx {
        // The master's chain in chunks: each over its pre-roll and latency.
        Some(b) => {
            let k = bus_chunk_frames(chunks, shape0(b), rate);
            bus_cut(chunks, env, fp ^ 0x4d41_5354_4552_0000, s0, frames, k, |at| {
                let m_chain = chain(env, b, sample_tick(at, rate));
                let (m_pre, m_lats, m_align) = chain_shape(&m_chain, rate);
                let m_lat = total(&m_lats);
                let m_start = aligned(at - m_pre, m_align);
                let m_head = usize::try_from(at - m_start).unwrap_or(0);
                let kk = usize::try_from(k).unwrap_or(0);
                let mut sum = vec![0.0f32; m_head.saturating_add(kk).saturating_add(m_lat).saturating_mul(2)];
                let made = warm(m_start, sum.len() / 2);
                layers_into(&mut sum, m_start);
                tracks_into(&mut sum, m_start, made);
                env.run_chain(b, &m_chain, &m_lats, &mut sum, m_start);
                keep(&mut sum, m_head.saturating_add(m_lat), kk);
                sum
            })
        }
        // No master chain: the block's sum directly (the tracks' outputs come from their chunks).
        None => {
            let mut sum = vec![0.0f32; frames.saturating_mul(2)];
            let made = warm(s0, frames);
            layers_into(&mut sum, s0);
            tracks_into(&mut sum, s0, made);
            sum
        }
    };
    if let Some(taps) = taps {
        let mut lanes: HashMap<u16, Vec<f32>> = HashMap::new();
        for l in comp.layers.iter().filter(|l| plays(l) && bus_track(l).is_none()) {
            if let Some(n) = l.clip.as_ref().and_then(|c| c.audio) {
                add_layer(env, l, s0, lanes.entry(n).or_insert_with(|| vec![0.0f32; frames.saturating_mul(2)]), 1.0, 1.0, true);
            }
        }
        for (n, buf) in &lanes {
            if let Some(slot) = taps.tracks.get_mut(usize::from(*n)) {
                *slot = TapStats::of(buf, 1.0, 1.0);
            }
        }
        for &(n, bi) in &plan.tracks {
            let Some(b) = comp.layers.get(bi) else { continue };
            let mut buf = track_out(n, b, s0, frames);
            apply_levels(env, b, s0, &mut buf);
            let (tl, tr) = track_mix(comp, n);
            if let Some(slot) = taps.tracks.get_mut(usize::from(n)) {
                *slot = TapStats::of(&buf, tl, tr);
            }
        }
    }
    if let Some(b) = master {
        apply_levels(env, b, s0, &mut sum);
    }
    for (o, f) in out.as_chunks_mut::<2>().0.iter_mut().zip(sum.as_chunks::<2>().0) {
        o[0] += f[0] * gl;
        o[1] += f[1] * gr;
    }
}

/// Track bus `b` (audio track `n`) as a sidechain key: its clips summed without the
/// track's volume or pan, through the bus's effects (from a cleared state over their pre-roll, its
/// latency dropped), before its Audio Levels, volume and pan (D-T6), `frames` frames from comp
/// sample `i0`. Silence when the track is muted or another track or clip is soloed, or the bus is
/// an inert duplicate.
pub(super) fn track_key(env: &MixEnv, b: &Layer, n: u16, i0: i64, frames: usize) -> Vec<f32> {
    let comp = env.comp;
    let rate = env.rate;
    let live = audio_mix::bus_index(comp, AudioBus::Track(n)).and_then(|i| comp.layers.get(i)).is_some_and(|x| x.id == b.id);
    let layer_solo = comp.layers.iter().any(|l| l.switches.solo && audible(env.project, l));
    if !live || comp.edit.is_none() || track_silenced(comp, n) || (layer_solo && !has_soloed_clip(env, n)) {
        return vec![0.0; frames.saturating_mul(2)];
    }
    let plays = |l: &Layer| {
        audible(env.project, l)
            && !(layer_solo && !l.switches.solo)
            && l.stretch != 0.0
            && !l.stretch.is_nan()
            && l.clip.as_ref().and_then(|c| c.audio) == Some(n)
    };
    let fx = chain(env, b, sample_tick(i0, rate));
    let (pre, lats, align) = chain_shape(&fx, rate);
    let lat = total(&lats);
    let b_start = (i0 - pre).div_euclid(align.max(1)) * align.max(1);
    let head = usize::try_from(i0 - b_start).unwrap_or(0);
    let mut buf = vec![0.0f32; head.saturating_add(frames).saturating_add(lat).saturating_mul(2)];
    for l in comp.layers.iter().filter(|l| plays(l)) {
        add_layer(env, l, b_start, &mut buf, 1.0, 1.0, false);
    }
    env.run_chain(b, &fx, &lats, &mut buf, b_start);
    keep(&mut buf, head.saturating_add(lat), frames);
    buf
}

/// `dst += src`, element by element.
fn add_into(dst: &mut [f32], src: &[f32]) {
    for (o, f) in dst.iter_mut().zip(src) {
        *o += *f;
    }
}

/// Peak and mean square of one tapped mix (a track or the master), per channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TapStats {
    /// Largest absolute sample, left and right.
    pub peak: [f32; 2],
    /// Mean of the squared samples, left and right (its square root is the RMS).
    pub mean_square: [f64; 2],
    /// Frames measured.
    pub frames: usize,
}

impl TapStats {
    /// The stats of `buf` (interleaved stereo) x `gl` / `gr`. Non-finite samples are skipped.
    pub fn of(buf: &[f32], gl: f32, gr: f32) -> TapStats {
        let gains = [gl, gr];
        let (mut peak, mut sq) = ([0.0f32; 2], [0.0f64; 2]);
        for f in buf.as_chunks::<2>().0 {
            for c in 0..2 {
                let v = f[c] * gains[c];
                if v.is_finite() {
                    peak[c] = peak[c].max(v.abs());
                    sq[c] += f64::from(v) * f64::from(v);
                }
            }
        }
        let frames = buf.len() / 2;
        let n = frames.max(1) as f64;
        TapStats { peak, mean_square: [sq[0] / n, sq[1] / n], frames }
    }

    /// Silence over `frames` frames.
    pub fn silent(frames: usize) -> TapStats {
        TapStats { frames, ..TapStats::default() }
    }

    /// The RMS, left and right.
    pub fn rms(&self) -> [f32; 2] {
        [self.mean_square[0].max(0.0).sqrt() as f32, self.mean_square[1].max(0.0).sqrt() as f32]
    }
}

/// What the Audio Mixer meters: one [`TapStats`] per audio track of a sequence
/// (empty for a plain comp) and the master.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Taps {
    pub tracks: Vec<TapStats>,
    pub master: TapStats,
}

/// [`super::mix_comp`] that also fills `taps` (decision D-T7): the same samples, bit for bit, plus
/// per-track and master peak / RMS of the block. A track's tap is its clips' sum after the track's
/// bus, volume and pan; layers without an audio lane count to the master only; nested precomps are
/// one layer of the outer comp. Without an active bus plan the layers go through a zeroed scratch
/// that is added into the output (and the track's tap buffer): `0 + x = x`, so every sample is
/// the same as `mix_into`'s direct sum.
#[allow(clippy::too_many_arguments)]
pub fn mix_comp_tapped(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp_id: ItemId,
    start: Tick,
    frames: usize,
    rate: u32,
    taps: &mut Taps,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * 2];
    *taps = Taps::default();
    let Some(comp) = project.comp(comp_id) else { return out };
    if rate == 0 {
        return out;
    }
    taps.tracks = vec![TapStats::silent(frames); comp.edit.as_ref().map_or(0, |e| e.audio_tracks.len())];
    let env = MixEnv { project, footage, expr, comp_id, comp, rate, depth: 0 };
    if let Some(plan) = plan(&env) {
        mix(&env, &plan, start, &mut out, 1.0, 1.0, Some(&mut *taps));
    } else {
        let (gl, gr) = fold_master(&env, 1.0, 1.0);
        let any_solo = comp.layers.iter().any(|l| l.switches.solo && audible(project, l));
        let s0 = start.to_units_floor(i64::from(rate));
        let mut lanes: HashMap<u16, Vec<f32>> = HashMap::new();
        for l in &comp.layers {
            if !audible(project, l) || (any_solo && !l.switches.solo) || l.stretch == 0.0 || l.stretch.is_nan() {
                continue;
            }
            let mut scratch = vec![0.0f32; out.len()];
            add_layer(&env, l, s0, &mut scratch, gl, gr, true);
            add_into(&mut out, &scratch);
            if let Some(n) = l.clip.as_ref().and_then(|c| c.audio) {
                add_into(lanes.entry(n).or_insert_with(|| vec![0.0f32; out.len()]), &scratch);
            }
        }
        // A track's tap is before the master fader, as with a bus plan (the
        // scratch carries the folded master level: divided back out; a silent master leaves the
        // scratch empty, so then the layers are measured again without it).
        let inv = |g: f32| if g != 0.0 { 1.0 / g } else { 0.0 };
        let silent_master = gl == 0.0 || gr == 0.0;
        if silent_master {
            lanes.clear();
            for l in &comp.layers {
                if !audible(project, l) || (any_solo && !l.switches.solo) || l.stretch == 0.0 || l.stretch.is_nan() {
                    continue;
                }
                if let Some(n) = l.clip.as_ref().and_then(|c| c.audio) {
                    add_layer(&env, l, s0, lanes.entry(n).or_insert_with(|| vec![0.0f32; out.len()]), 1.0, 1.0, true);
                }
            }
        }
        let (tl, tr) = if silent_master { (1.0, 1.0) } else { (inv(gl), inv(gr)) };
        for (n, buf) in &lanes {
            if let Some(slot) = taps.tracks.get_mut(usize::from(*n)) {
                *slot = TapStats::of(buf, tl, tr);
            }
        }
    }
    taps.master = TapStats::of(&out, 1.0, 1.0);
    out
}

/// The enabled effects on `comp`'s bus layers that only work on layers and pass
/// through on a bus ([`audio_rack::layers_only`], decision D-T5): (bus layer, effect id), for
/// Effect Controls' "Works on layers only" label and `audio.bus.list`.
pub fn layers_only_on_buses(comp: &Comp) -> Vec<(LayerId, String)> {
    comp.layers
        .iter()
        .filter(|l| edit_sequence::is_bus(l))
        .flat_map(|l| audio_effect_groups(l).filter(|(id, _)| audio_rack::layers_only(id)).map(|(id, _)| (l.id, id.to_string())).collect::<Vec<_>>())
        .collect()
}

#[cfg(test)]
#[path = "tests_audio_bus.rs"]
mod tests;
