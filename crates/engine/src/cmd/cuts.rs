//! The cut engine and Edit ▸ Remove Silence.
//!
//! Analysis produces ranges of comp time; [`apply_cuts`] cuts them out of the target clips and
//! closes the gaps in one undo step:
//!
//! - **Sequences**: the clips are split at both ends of every range (linked parts together),
//!   the middles removed and the gaps closed with ripple **All** semantics whatever the ripple
//!   toggle says (every unlocked lane and the comp markers move; lock a music bed to keep it).
//!   Each new edge gets a one-frame audio fade so the joins don't click.
//! - **Classic comps**: the same splits; later layers are shifted by the engine itself and the
//!   fades are Audio Levels keys.
//!
//! `apply` can instead **disable** the middles (a non-destructive dry run that keeps the gaps) or
//! only drop **markers**; `join` makes jump cuts, punch-ins (every second kept piece scaled
//! 108 %) or short dissolves.
//!
//! Remove Silence measures each clip's own audio (not the mix, so a music bed on another track
//! doesn't hide pauses): a 10 ms RMS envelope per footage file and audio track, cached for the
//! session and filled only where clips use the file ([`effectcraft_captions::silence`]).

use std::collections::{HashMap, HashSet};

use effectcraft_captions::fillers::{self, FillerOpts};
use effectcraft_captions::silence::{self, SilenceOpts};
use effectcraft_cuts::cuts::{self, Source, comp_fillers, missing_seconds, sources};
// The cut options and the filler/silence analysis types live in `effectcraft-cuts`.
pub use effectcraft_cuts::cuts::{ApplyAs, CutOpts, CutReport, Join, fillers_for};
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::edit_sequence::{Fade, FadeCurve, LEVELS, RippleMode, SILENT_DB, Transition, TransitionKind};
use effectcraft_project::{Comp, ItemId, Layer, LayerId, Marker};
use effectcraft_render::FootageSource;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::edit_tracks::{expand_links, lanes, merge, ripple_close, split_at, subtract, with_seq};
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, layers_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

/// Punch-in scale factor.
const PUNCH: f64 = 1.08;
/// Longest join dissolve (frames).
const DISSOLVE_FRAMES: i64 = 6;

pub(super) fn apply_p(cmd: &str, p: &Value) -> Result<ApplyAs> {
    Ok(match str_p(p, "apply").unwrap_or("delete") {
        "delete" => ApplyAs::Delete,
        "disable" => ApplyAs::Disable,
        "markers" => ApplyAs::Markers,
        x => return Err(bad(cmd, format!("apply: delete|disable|markers, not `{x}`"))),
    })
}

pub(super) fn join_p(cmd: &str, p: &Value) -> Result<Join> {
    Ok(match str_p(p, "join").unwrap_or("jump") {
        "jump" => Join::Jump,
        "punchIn" | "punch" => Join::PunchIn,
        "dissolve" => Join::Dissolve,
        x => return Err(bad(cmd, format!("join: jump|punchIn|dissolve, not `{x}`"))),
    })
}

/// Ranges shrunk to whole frames (never cutting into what is kept), merged; empty ones dropped.
pub(super) fn frame_ranges(comp: &Comp, ranges: &[(Tick, Tick)]) -> Vec<(Tick, Tick)> {
    let fr = comp.frame_rate;
    let ceil = |t: Tick| {
        let s = fr.snap(t);
        if s == t { s } else { fr.tick_of(fr.frame_at(t).saturating_add(1)) }
    };
    merge(ranges.iter().map(|&(a, b)| (ceil(a.min(b)), fr.snap(a.max(b)))).filter(|(a, b)| b > a).collect())
}

/// Give the pieces `created` by one split their own link groups (one per group they came from),
/// so pieces of one clip don't all end up moving together. (also Auto Clip's.)
pub(super) fn relink(c: &mut Comp, created: &[LayerId], next: &mut u64) {
    let mut remap: HashMap<u64, u64> = HashMap::new();
    for l in c.layers.iter_mut().filter(|l| created.contains(&l.id)) {
        if let Some(m) = l.clip.as_mut()
            && let Some(k) = m.link
        {
            let n = *remap.entry(k).or_insert_with(|| {
                let n = *next;
                *next += 1;
                n
            });
            m.link = Some(n);
        }
    }
}

/// The pieces of a split: removed middles, and the pieces either side of each cut (paired by
/// original clip so dissolves know their partner).
#[derive(Default)]
struct Pieces {
    middles: HashSet<LayerId>,
    /// (head ending at the cut, tail starting after it, cut length).
    joins: Vec<(LayerId, LayerId, Tick)>,
    heads: HashSet<LayerId>,
    tails: HashSet<LayerId>,
    /// piece → the target clip it came from.
    origin: HashMap<LayerId, LayerId>,
}

/// Split the targets at both ends of every range.
fn split_pieces(c: &mut Comp, targets: &[LayerId], ranges: &[(Tick, Tick)], next: &mut u64) -> (Pieces, CutReport) {
    let mut pc = Pieces { origin: targets.iter().map(|id| (*id, *id)).collect(), ..Default::default() };
    let mut report = CutReport::default();
    for &(a, b) in ranges {
        // In stack order, so new layer ids don't depend on hash order (journals replay alike).
        let touched: Vec<LayerId> = c.layers.iter().filter(|l| pc.origin.contains_key(&l.id) && l.in_point < b && l.out_point > a).map(|l| l.id).collect();
        if touched.is_empty() {
            continue;
        }
        let mut cand = touched.clone();
        for t in [a, b] {
            let mut created = vec![];
            for id in cand.clone() {
                if let Some(tail) = split_at(c, &[id], t, next).first().copied() {
                    let o = pc.origin.get(&id).copied().unwrap_or(id);
                    pc.origin.insert(tail, o);
                    created.push(tail);
                }
            }
            relink(c, &created, next);
            cand.extend(created);
        }
        let mut heads: Vec<LayerId> = vec![];
        let mut tails: Vec<LayerId> = vec![];
        let mut any = false;
        for id in &cand {
            let Some(l) = c.layer(*id) else { continue };
            if l.in_point >= a && l.out_point <= b {
                pc.middles.insert(*id);
                any = true;
            } else if l.out_point == a {
                heads.push(*id);
            } else if l.in_point == b {
                tails.push(*id);
            }
        }
        if !any {
            continue;
        }
        report.cuts += 1;
        report.removed += b - a;
        for h in &heads {
            if let Some(t) = tails.iter().find(|t| pc.origin.get(t) == pc.origin.get(h)) {
                pc.joins.push((*h, *t, b - a));
            }
        }
        pc.heads.extend(heads);
        pc.tails.extend(tails);
    }
    (pc, report)
}

fn audio_fade(len: Tick) -> Fade {
    Fade { len, curve: FadeCurve::Linear, video: false, audio: true }
}

/// Switch a piece's picture and sound off (its own value too, while a track overrides it).
fn disable(l: &mut Layer) {
    l.switches.video = false;
    l.switches.audio = false;
    if let Some(m) = l.clip.as_mut() {
        if m.own_video.is_some() {
            m.own_video = Some(false);
        }
        if m.own_audio.is_some() {
            m.own_audio = Some(false);
        }
    }
}

/// Scale up every second kept piece of each clip (pieces without Scale keys or expressions).
fn punch_in(c: &mut Comp, pc: &Pieces) {
    let mut by_origin: HashMap<LayerId, Vec<(Tick, LayerId)>> = HashMap::new();
    for l in c.layers.iter().filter(|l| pc.origin.contains_key(&l.id) && !pc.middles.contains(&l.id)) {
        if let Some(o) = pc.origin.get(&l.id) {
            by_origin.entry(*o).or_default().push((l.in_point, l.id));
        }
    }
    let mut punched: HashSet<LayerId> = HashSet::new();
    for v in by_origin.values_mut() {
        v.sort();
        punched.extend(v.iter().skip(1).step_by(2).map(|(_, id)| *id));
    }
    for l in c.layers.iter_mut().filter(|l| punched.contains(&l.id) && l.has_video()) {
        let Some(s) = l.props.prop_mut("transform/scale") else { continue };
        if !s.keys.is_empty() || s.expr.is_some() {
            continue;
        }
        s.value = match &s.value {
            KV::Vec2(v) => KV::Vec2([v[0] * PUNCH, v[1] * PUNCH]),
            KV::Vec3(v) => KV::Vec3([v[0] * PUNCH, v[1] * PUNCH, v[2]]),
            v => v.clone(),
        };
    }
}

/// Cut `ranges` (comp time) out of `targets` in sequence `c`.
fn cut_sequence(c: &mut Comp, targets: &[LayerId], ranges: &[(Tick, Tick)], o: &CutOpts, next: &mut u64) -> (CutReport, Origins) {
    let one = c.frame_rate.frame_duration();
    let (pc, report) = split_pieces(c, targets, ranges, next);
    if report.cuts == 0 {
        return (report, pc.origin);
    }
    match o.apply {
        ApplyAs::Delete => {
            let mut cuts: HashMap<(bool, u16), Vec<(Tick, Tick)>> = HashMap::new();
            for l in c.layers.iter().filter(|l| pc.middles.contains(&l.id)) {
                for k in lanes(l) {
                    cuts.entry(k).or_default().push((l.in_point, l.out_point));
                }
            }
            c.layers.retain(|l| !pc.middles.contains(&l.id));
            // A gap still covered by another clip on the lane isn't a gap.
            for ((audio, lane), spans) in cuts.iter_mut() {
                let covered: Vec<(Tick, Tick)> =
                    merge(c.layers.iter().filter(|l| lanes(l).contains(&(*audio, *lane))).map(|l| (l.in_point, l.out_point)).collect());
                *spans = subtract(&merge(spans.clone()), &covered);
            }
            ripple_close(c, RippleMode::All, &cuts, &HashSet::new());
        }
        ApplyAs::Disable => {
            for l in c.layers.iter_mut().filter(|l| pc.middles.contains(&l.id)) {
                disable(l);
            }
        }
        ApplyAs::Markers => {}
    }
    if o.join == Join::Dissolve && o.apply == ApplyAs::Delete {
        let curve = c.edit.as_ref().map(|e| e.default_fade_curve).unwrap_or_default();
        for &(h, t, cut) in &pc.joins {
            let (Some(hl), Some(tl)) = (c.layer(h), c.layer(t)) else { continue };
            // The head plays on into what was cut, under the tail's in edge.
            let len = Tick(one.0 * DISSOLVE_FRAMES).min(cut).min(Tick((hl.out_point - hl.in_point).0 / 2)).min(Tick((tl.out_point - tl.in_point).0 / 2));
            if hl.out_point != tl.in_point || len < one {
                continue;
            }
            if let Some(hl) = c.layer_mut(h) {
                hl.out_point += len;
                if let Some(m) = hl.clip.as_mut() {
                    m.fade_out = None;
                }
            }
            if let Some(m) = c.layer_mut(t).and_then(|l| l.clip.as_mut()) {
                m.transition_in = Some(Transition { kind: TransitionKind::Dissolve, curve, ..Default::default() });
                m.fade_in = None;
            }
        }
    } else {
        // One-frame audio fades at every new edge (clicks), on pieces long enough for them.
        for l in c.layers.iter_mut() {
            let long = l.out_point - l.in_point > Tick(one.0 * 3);
            let Some(m) = l.clip.as_mut().filter(|m| m.audio.is_some() && long) else { continue };
            if pc.heads.contains(&l.id) && m.fade_out.is_none() {
                m.fade_out = Some(audio_fade(one));
            }
            if pc.tails.contains(&l.id) && m.fade_in.is_none() && m.transition_in.is_none() {
                m.fade_in = Some(audio_fade(one));
            }
        }
    }
    if o.join == Join::PunchIn && o.apply != ApplyAs::Markers {
        punch_in(c, &pc);
    }
    (report, pc.origin)
}

/// Audio Levels keys fading a classic-comp piece in at its in point and/or out at its out point
/// (one frame each), when its levels aren't animated or driven by an expression already.
fn level_fades(l: &mut Layer, fade_in: bool, fade_out: bool, one: Tick) {
    if !(fade_in || fade_out) || l.out_point - l.in_point <= Tick(one.0 * 3) {
        return;
    }
    let (inp, outp) = (l.in_point, l.out_point);
    let lt = |t: Tick| l.layer_time(t);
    let mut keys: Vec<(Tick, bool)> = vec![];
    if fade_in {
        keys.push((lt(inp), true));
        keys.push((lt(inp + one), false));
    }
    if fade_out {
        keys.push((lt(outp - one), false));
        keys.push((lt(outp), true));
    }
    let Some(p) = l.props.prop_mut(LEVELS) else { return };
    if p.expr.is_some() || !p.keys.is_empty() {
        return;
    }
    let base = match &p.value {
        KV::Vec2(v) => *v,
        KV::Scalar(v) => [*v, *v],
        _ => [0.0, 0.0],
    };
    for (t, silent) in keys {
        let v = if silent { [SILENT_DB, SILENT_DB] } else { base };
        effectcraft_keyframe::set_key(&mut p.keys, Keyframe::new(t, KV::Vec2(v)));
    }
}

/// Cut `ranges` out of `targets` in a classic (Layer view) comp: later layers shift left by
/// themselves (each by as much as it can: one starting inside a cut moves to the cut's start).
fn cut_classic(c: &mut Comp, targets: &[LayerId], ranges: &[(Tick, Tick)], o: &CutOpts, next: &mut u64) -> (CutReport, Origins) {
    let one = c.frame_rate.frame_duration();
    let (pc, report) = split_pieces(c, targets, ranges, next);
    if report.cuts == 0 {
        return (report, pc.origin);
    }
    match o.apply {
        ApplyAs::Delete => {
            let cut_ranges: Vec<(Tick, Tick)> = merge(c.layers.iter().filter(|l| pc.middles.contains(&l.id)).map(|l| (l.in_point, l.out_point)).collect());
            c.layers.retain(|l| !pc.middles.contains(&l.id));
            for &(a, b) in cut_ranges.iter().rev() {
                let len = b - a;
                // Captions follow their words (the sync re-places them).
                for l in c.layers.iter_mut().filter(|l| !l.switches.locked && l.caption.is_none() && l.in_point >= a) {
                    let d = (l.in_point - a).min(len);
                    l.start_time -= d;
                    l.in_point -= d;
                    l.out_point -= d;
                }
                for m in c.markers.iter_mut().filter(|m| m.time >= a) {
                    m.time -= (m.time - a).min(len);
                }
            }
        }
        ApplyAs::Disable => {
            for l in c.layers.iter_mut().filter(|l| pc.middles.contains(&l.id)) {
                disable(l);
            }
        }
        ApplyAs::Markers => {}
    }
    for l in c.layers.iter_mut().filter(|l| l.switches.audio) {
        let (fin, fout) = (pc.tails.contains(&l.id), pc.heads.contains(&l.id));
        level_fades(l, fin, fout, one);
    }
    if o.join == Join::PunchIn && o.apply != ApplyAs::Markers {
        punch_in(c, &pc);
    }
    (report, pc.origin)
}

/// Cut `ranges` (comp time) out of `targets` (link-expanded, locked ones left alone) in one
/// undo step called `label`.
pub(crate) fn apply_cuts(s: &mut Session, cid: ItemId, targets: &[LayerId], ranges: &[(Tick, Tick)], o: &CutOpts, label: &str) -> Result<CutReport> {
    apply_cuts_traced(s, cid, targets, ranges, o, label).map(|(r, _)| r)
}

/// Each clip after a cut → the target clip it came from (a piece is a copy
/// with an id of its own; a clip the cut didn't split may be missing).
pub(crate) type Origins = HashMap<LayerId, LayerId>;

/// [`apply_cuts`], also saying which clip each piece came from.
pub(crate) fn apply_cuts_traced(
    s: &mut Session,
    cid: ItemId,
    targets: &[LayerId],
    ranges: &[(Tick, Tick)],
    o: &CutOpts,
    label: &str,
) -> Result<(CutReport, Origins)> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let targets = cut_targets(comp, targets);
    let ranges = frame_ranges(comp, ranges);
    if targets.is_empty() || ranges.is_empty() {
        return Ok((CutReport::default(), Origins::new()));
    }
    if o.apply == ApplyAs::Markers {
        let n = ranges.len();
        let removed = ranges.iter().fold(Tick::ZERO, |acc, (a, b)| acc + (*b - *a));
        s.edit(label, None, |proj, _| {
            let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
            for &(a, b) in &ranges {
                c.markers.retain(|m| !(m.time == a && m.comment == o.marker));
                c.markers.push(Marker { time: a, duration: b - a, comment: o.marker.clone(), ..Default::default() });
            }
            c.markers.sort_by_key(|m| m.time);
            Ok(())
        })?;
        return Ok((CutReport { cuts: n, removed }, Origins::new()));
    }
    s.edit(label, None, |proj, st| {
        let r = cut_in_project(proj, cid, &targets, &ranges, o)?;
        if let Some(c) = proj.comp(cid) {
            st.selected_layers.retain(|id| c.layer(*id).is_some());
        }
        Ok(r)
    })
}

/// The clips of `targets` the cut engine cuts: link-expanded in a sequence, never locked, never
/// an audio bus.
pub(super) fn cut_targets(comp: &Comp, targets: &[LayerId]) -> Vec<LayerId> {
    if comp.edit.is_some() { expand_links(comp, targets) } else { targets.to_vec() }
        .into_iter()
        // Never an audio bus (a range over the whole sequence made it a middle that
        // Delete removed and Disable switched off); only an agent or a script can name one.
        .filter(|id| comp.layer(*id).is_some_and(|l| !l.switches.locked && !effectcraft_project::edit_sequence::is_bus(l)))
        .collect()
}

/// Hollistic: the cut itself on a project (no undo step: [`apply_cuts_traced`] wraps it in one;
/// Clean Up Voice runs it on its working copy). `targets` from [`cut_targets`], `ranges` from
/// [`frame_ranges`]; `o.apply` must not be `Markers`.
pub(super) fn cut_in_project(
    proj: &mut effectcraft_project::Project,
    cid: ItemId,
    targets: &[LayerId],
    ranges: &[(Tick, Tick)],
    o: &CutOpts,
) -> Result<(CutReport, Origins)> {
    let sequence = proj.comp(cid).ok_or(EngineError::NoComp)?.edit.is_some();
    if sequence {
        with_seq(proj, cid, true, |_, c, next| Ok(cut_sequence(c, targets, ranges, o, next)))
    } else {
        let mut next = proj.next_id;
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let r = cut_classic(c, targets, ranges, o, &mut next);
        proj.next_id = next;
        Ok(r)
    }
}

// ---------------------------------------------------------------- silence analysis

/// Decode and measure the parts of `srcs` not analysed yet. `progress(done, total)` (seconds)
/// returns false to stop.
pub(super) fn analyse(footage: &dyn FootageSource, srcs: &[Source], rate: u32, progress: &dyn Fn(u64, u64) -> bool) -> std::result::Result<(), String> {
    let total = missing_seconds(srcs).ceil() as u64;
    let mut done = 0.0f64;
    for s in srcs {
        let todo = cuts::begin(s);
        for (a, b) in todo {
            // One second at a time: progress and cancel stay responsive on long files.
            let mut t = a;
            while t < b {
                let secs = (b - t).min(1.0);
                let frames = (secs * rate as f64).round() as usize;
                let buf = footage.audio_track(s.item, &s.footage, s.track, Tick::from_seconds_f64(t), frames, rate).unwrap_or_else(|| vec![0.0; frames * 2]);
                let mono: Vec<f32> = buf.chunks(2).map(|c| (c.first().copied().unwrap_or(0.0) + c.get(1).copied().unwrap_or(0.0)) * 0.5).collect();
                cuts::fill(s, t, &mono, rate);
                t += secs;
                done += secs;
                if !progress(done as u64, total.max(1)) {
                    return Err(crate::render_queue::CANCELLED.to_string());
                }
            }
        }
    }
    Ok(())
}

/// Remove Silence settings from params (defaults: [`SilenceOpts::default`]).
fn silence_opts(p: &Value) -> SilenceOpts {
    let d = SilenceOpts::default();
    let num = |k: &str, lo: f64, hi: f64, def: f64| f_p(p, k).filter(|v| v.is_finite()).map(|v| v.clamp(lo, hi)).unwrap_or(def);
    SilenceOpts {
        threshold_db: num("threshold", -80.0, 0.0, d.threshold_db as f64) as f32,
        min_silence: num("minSilence", 0.05, 10.0, d.min_silence),
        pad_before: num("padBefore", 0.0, 1.0, d.pad_before),
        pad_after: num("padAfter", 0.0, 1.0, d.pad_after),
        min_keep: num("minKeep", 0.0, 5.0, d.min_keep),
    }
}

/// The silent ranges (comp time) of `srcs`: where every measured clip playing is quiet. Spans
/// where no measured clip plays are never cut.
/// `gaps`: between transcribed words where a clip has a transcript, else by level.
pub(super) fn comp_silence(comp: &Comp, srcs: &[Source], o: &SilenceOpts, gaps: bool) -> Vec<(Tick, Tick)> {
    let mut spans = vec![];
    let mut speech = vec![];
    for s in srcs {
        let Some(l) = comp.layer(s.layer) else { continue };
        let span = (l.in_point, l.out_point);
        let (ma, mb) = (Tick::from_seconds_f64(s.span.0), Tick::from_seconds_f64(s.span.1));
        let words = s.footage.transcripts.get(&s.track).filter(|t| gaps && t.covers(ma, mb));
        let raw = match words {
            Some(t) => {
                // From the word under the In point, if one straddles it.
                let r = t.range(ma, mb);
                let from = if r.start > 0 && t.words.get(r.start - 1).is_some_and(|w| w.end > ma) { r.start - 1 } else { r.start };
                let w: Vec<(f64, f64)> = t.words.get(from..r.end).unwrap_or(&[]).iter().map(|w| (w.start.seconds(), w.end.seconds())).collect();
                silence::gap_ranges(&w, s.span.0, s.span.1, o)
            }
            None => cuts::with_envelope(s, |e| e.map(|e| silence::silent_ranges(e, s.span.0, s.span.1, o)).unwrap_or_default()),
        };
        let quiet: Vec<(Tick, Tick)> = raw
            .into_iter()
            .map(|(a, b)| (l.comp_time(Tick::from_seconds_f64(a)).max(span.0), l.comp_time(Tick::from_seconds_f64(b)).min(span.1)))
            .filter(|(a, b)| b > a)
            .collect();
        speech.extend(subtract(&[span], &merge(quiet)));
        spans.push(span);
    }
    subtract(&merge(spans), &merge(speech))
}

/// The clips Remove Silence works on: the selection (or `layers`), else every clip with audio.
fn silence_targets(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, Vec<Source>)> {
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let all = str_p(p, "scope").is_some_and(|x| x == "all");
    let srcs = sources(&s.project, comp, if all { &[] } else { &ids });
    if srcs.is_empty() {
        return Err(bad(cmd, if ids.is_empty() || all { "no unlocked clip with sound" } else { "select a clip with sound (footage, unlocked)" }));
    }
    Ok((cid, srcs))
}

fn ranges_json(r: &[(Tick, Tick)]) -> Value {
    json!(r.iter().map(|(a, b)| [a.seconds(), b.seconds()]).collect::<Vec<_>>())
}

/// `edit.analyzeSilence`: measure the clips' audio in the background (Remove Silence's dialog
/// previews from it).
fn analyze_silence(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.analyzeSilence";
    let (_, srcs) = silence_targets(s, p, CMD)?;
    let missing = missing_seconds(&srcs);
    if missing <= 0.0 {
        return Ok(json!({"analysed": true}));
    }
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task("silence", "Analyse Silence", wait, move |ctl| {
        analyse(footage.as_ref(), &srcs, rate, &|d, t| ctl.progress(d, t))?;
        let apply: Apply = Box::new(|_| Ok(json!({"analysed": true})));
        Ok(apply)
    })
}

/// `edit.removeSilence`: cut the quiet stretches of the clips' own audio. `preview` returns the
/// ranges without cutting (the dialog's live preview).
///
/// Clips whose audio isn't measured yet are measured in the background first (the
/// app's UI thread runs commands from scripts and agents: decoding an hour of audio there froze
/// it), then cut; `wait: true` does both before answering.
fn remove_silence(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.removeSilence";
    let (cid, srcs) = silence_targets(s, p, CMD)?;
    let preview = b_p(p, "preview").unwrap_or(false);
    if missing_seconds(&srcs) > 0.0 {
        if preview {
            return Ok(json!({"analysed": false, "missing": missing_seconds(&srcs)}));
        }
        let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
        let footage = s.footage.clone();
        let wait = b_p(p, "wait").unwrap_or(false);
        let p = p.clone();
        // The clips measured are the ones cut, whatever comp is active or
        // what is selected when the measuring ends.
        let target = (cid, srcs.iter().map(|x| x.layer).collect::<Vec<_>>());
        return s.spawn_task("silence", "Remove Silence", wait, move |ctl| {
            analyse(footage.as_ref(), &srcs, rate, &|d, t| ctl.progress(d, t))?;
            let apply: Apply = Box::new(move |s: &mut Session| {
                let mut r = cut_silence(s, &p, Some(target))?;
                r["toast"] = json!(format!("Removed {:.1} s of silence in {} cut(s)", r["removed"].as_f64().unwrap_or(0.0), r["cuts"].as_u64().unwrap_or(0)));
                Ok(r)
            });
            Ok(apply)
        });
    }
    cut_silence(s, p, None)
}

/// [`remove_silence`] once the clips' audio is measured; `target`: the comp and clips (else
/// from `p` / the selection).
fn cut_silence(s: &mut Session, p: &Value, target: Option<(ItemId, Vec<LayerId>)>) -> Result<Value> {
    const CMD: &str = "edit.removeSilence";
    let (cid, srcs) = match target {
        Some((cid, ids)) => {
            let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
            let srcs = sources(&s.project, comp, &ids);
            if srcs.is_empty() || ids.is_empty() {
                return Err(bad(CMD, "the clips it measured are gone or locked"));
            }
            (cid, srcs)
        }
        None => silence_targets(s, p, CMD)?,
    };
    let preview = b_p(p, "preview").unwrap_or(false);
    if missing_seconds(&srcs) > 0.0 {
        return Err(bad(CMD, "the clips' audio isn't measured (run edit.analyzeSilence first)"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let o = silence_opts(p);
    let gaps = str_p(p, "basedOn") == Some("transcript");
    let ranges = frame_ranges(comp, &comp_silence(comp, &srcs, &o, gaps));
    let removed: f64 = ranges.iter().map(|(a, b)| (*b - *a).seconds()).sum();
    let content = comp.layers.iter().filter(|l| l.clip.is_some() || comp.edit.is_none()).map(|l| l.out_point).max().unwrap_or(Tick::ZERO);
    let info = json!({
        "analysed": true,
        "ranges": ranges_json(&ranges),
        "cuts": ranges.len(),
        "removed": removed,
        "length": content.seconds(),
        "layers": srcs.iter().map(|x| x.layer.0).collect::<Vec<_>>(),
    });
    if preview {
        return Ok(info);
    }
    let opts = CutOpts { apply: apply_p(CMD, p)?, join: join_p(CMD, p)?, marker: "silence".into() };
    let ids: Vec<LayerId> = srcs.iter().map(|x| x.layer).collect();
    let r = apply_cuts(s, cid, &ids, &ranges, &opts, "Remove Silence")?;
    Ok(json!({"cuts": r.cuts, "removed": r.removed.seconds(), "ranges": info["ranges"]}))
}

/// `edit.silencePreview`: [`remove_silence`]'s ranges without cutting (not journaled: the
/// dialog asks on every slider move).
fn silence_preview(s: &mut Session, p: &Value) -> Result<Value> {
    let mut p = if p.is_object() { p.clone() } else { json!({}) };
    p["preview"] = json!(true);
    remove_silence(s, &p)
}

/// `edit.silenceLevels`: a histogram of the clips' levels (the dialog's threshold picker).
fn silence_levels(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.silenceLevels";
    let (_, srcs) = silence_targets(s, p, CMD)?;
    let bins = p.get("bins").and_then(Value::as_u64).unwrap_or(60).clamp(4, 400) as usize;
    let mut h = vec![0u32; bins];
    for x in &srcs {
        cuts::with_envelope(x, |e| {
            if let Some(e) = e {
                for (a, b) in h.iter_mut().zip(e.histogram(x.span.0, x.span.1, -90.0, bins)) {
                    *a += b;
                }
            }
        });
    }
    Ok(json!({"from": -90.0, "to": 0.0, "bins": h}))
}

/// `edit.applyCuts`: cut comp-time `ranges` out of the clips (scripts and agents; the analysis
/// commands call the same engine).
fn apply_cuts_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.applyCuts";
    let cid = comp_id(s, p)?;
    let (_, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(CMD, "select the clips to cut (or pass `layers`)"));
    }
    let ranges: Vec<(Tick, Tick)> = p
        .get("ranges")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(CMD, "missing `ranges`: [[start, end], …] in seconds"))?
        .iter()
        .filter_map(|r| {
            let a = r.get(0)?.as_f64()?;
            let b = r.get(1)?.as_f64()?;
            (a.is_finite() && b.is_finite()).then(|| (Tick::from_seconds_f64(a), Tick::from_seconds_f64(b)))
        })
        .collect();
    let opts = CutOpts { apply: apply_p(CMD, p)?, join: join_p(CMD, p)?, marker: str_p(p, "marker").unwrap_or("cut").to_string() };
    let r = apply_cuts(s, cid, &ids, &ranges, &opts, "Apply Cuts")?;
    Ok(json!({"cuts": r.cuts, "removed": r.removed.seconds()}))
}

// ---------------------------------------------------------------- filler words

/// Remove Filler Words settings from params (defaults: [`FillerOpts::default`]).
fn filler_opts(p: &Value) -> FillerOpts {
    let d = FillerOpts::default();
    FillerOpts {
        fillers: b_p(p, "fillers").unwrap_or(d.fillers),
        stutters: b_p(p, "stutters").unwrap_or(d.stutters),
        discourse: b_p(p, "discourse").unwrap_or(d.discourse),
        pad: f_p(p, "pad").filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 0.3)).unwrap_or(d.pad),
        with_pause: b_p(p, "withPause").unwrap_or(d.with_pause),
    }
}

/// `edit.removeFillers`: cut filler words, stutters and (optionally) discourse words out of the
/// clips. Needs their transcripts (`captions.generate` with `caption: false` makes them).
/// `preview` lists the hits without cutting; `skip` keeps hits by id.
fn remove_fillers(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.removeFillers";
    let (cid, srcs) = silence_targets(s, p, CMD)?;
    let preview = b_p(p, "preview").unwrap_or(false);
    let mut analysed = missing_seconds(&srcs) <= 0.0;
    if !analysed && !preview {
        let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
        analyse(s.footage.as_ref(), &srcs, rate, &|_, _| true).map_err(|e| bad(CMD, e))?;
        analysed = true;
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let o = filler_opts(p);
    let (hits, untranscribed) = comp_fillers(comp, &srcs, &o);
    let skip: HashSet<String> =
        p.get("skip").and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let ranges = frame_ranges(comp, &hits.iter().filter(|h| !skip.contains(&h.id)).map(|h| h.range).collect::<Vec<_>>());
    let removed: f64 = ranges.iter().map(|(a, b)| (*b - *a).seconds()).sum();
    let mut counts = serde_json::Map::new();
    for k in [fillers::Kind::Filler, fillers::Kind::Stutter, fillers::Kind::Discourse] {
        counts.insert(k.id().into(), json!(hits.iter().filter(|h| h.hit.kind == k).count()));
    }
    let list: Vec<Value> = hits
        .iter()
        .map(|h| {
            json!({
                "id": h.id,
                "layer": h.layer.0,
                "kind": h.hit.kind.id(),
                "text": h.hit.text,
                "before": h.hit.before,
                "after": h.hit.after,
                "acoustic": h.hit.acoustic,
                "start": h.range.0.seconds(),
                "end": h.range.1.seconds(),
                "skipped": skip.contains(&h.id),
            })
        })
        .collect();
    let info = json!({
        "analysed": analysed,
        "untranscribed": untranscribed.iter().map(|l| l.0).collect::<Vec<_>>(),
        "hits": list,
        "counts": counts,
        "ranges": ranges_json(&ranges),
        "cuts": ranges.len(),
        "removed": removed,
    });
    if preview {
        return Ok(info);
    }
    if hits.is_empty() && !untranscribed.is_empty() {
        return Err(bad(
            CMD,
            "the clips have no transcript yet: transcribe them first (Transcribe in Remove Filler Words, or Edit ▸ Captions ▸ Auto Captions)",
        ));
    }
    let opts = CutOpts { apply: apply_p(CMD, p)?, join: join_p(CMD, p)?, marker: "um".into() };
    let ids: Vec<LayerId> = srcs.iter().map(|x| x.layer).collect();
    let r = apply_cuts(s, cid, &ids, &ranges, &opts, "Remove Filler Words")?;
    Ok(json!({"cuts": r.cuts, "removed": r.removed.seconds(), "ranges": info["ranges"], "counts": info["counts"]}))
}

/// `edit.fillerPreview`: [`remove_fillers`]' hits without cutting (not journaled: the dialog
/// asks on every change).
fn filler_preview(s: &mut Session, p: &Value) -> Result<Value> {
    let mut p = if p.is_object() { p.clone() } else { json!({}) };
    p["preview"] = json!(true);
    remove_fillers(s, &p)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "edit.applyCuts",
            "Apply Cuts",
            [],
            None,
            "{comp?, layers?, ranges: [[start, end] (s, comp time)], apply?: delete|disable|markers, join?: jump|punchIn|dissolve, marker?}",
            has_comp,
            apply_cuts_cmd
        ),
        cmd!("edit.analyzeSilence", "Analyse Silence", [], None, "{comp?, layers?, scope?: selected|all, wait?}", has_comp, analyze_silence),
        cmd!(
            "edit.removeSilence",
            "Remove Silence",
            [],
            None,
            "{comp?, layers?, scope?: selected|all, threshold? (dBFS, -40), minSilence? (s, 0.5), padBefore? (s, 0.1), padAfter? (s, 0.15), minKeep? (s, 0.3), basedOn?: level|transcript (word gaps where clips have transcripts), apply?: delete|disable|markers, join?: jump|punchIn|dissolve, preview?, wait? (unmeasured audio is measured in a background job first: returns {job}; wait: true answers with the cuts)}",
            has_comp,
            remove_silence
        ),
        crate::query!("edit.silenceLevels", "Silence Levels", "{comp?, layers?, scope?, bins?}", silence_levels),
        crate::query!(
            "edit.silencePreview",
            "Silence Preview",
            "{comp?, layers?, scope?, threshold?, minSilence?, padBefore?, padAfter?, minKeep?, basedOn?}",
            silence_preview
        ),
        cmd!(
            "edit.removeFillers",
            "Remove Filler Words",
            [],
            None,
            "{comp?, layers?, scope?: selected|all, fillers? (true), stutters? (true), discourse? (false), pad? (s, 0.03), withPause? (true), skip?: [hit ids], apply?: delete|disable|markers, join?: jump|punchIn|dissolve, preview?}",
            has_comp,
            remove_fillers
        ),
        crate::query!(
            "edit.fillerPreview",
            "Filler Preview",
            "{comp?, layers?, scope?, fillers?, stutters?, discourse?, pad?, withPause?, skip?}",
            filler_preview
        ),
        cmd!("edit.removeFillersDialog", "Remove Filler Words...", [], None, "{}", has_comp, |s, p| super::frontend(s, "edit.removeFillersDialog", p)),
        cmd!("edit.removeSilenceDialog", "Remove Silence...", [], None, "{}", has_comp, |s, p| super::frontend(s, "edit.removeSilenceDialog", p)),
    ]
}
