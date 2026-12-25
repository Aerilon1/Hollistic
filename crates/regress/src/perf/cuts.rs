//! `perf`'s playback-start and cut workloads and metrics (preview playback speed).
//!
//! **Workloads** (run only when named, as the import workloads): `cuts-10` and `cuts-40` are a
//! 20 s Edit-view sequence cut every second / every quarter second (10 and 40 cuts in the 10 s a
//! run plays) from different files and different source times: 1080p H.264 takes (each a copy
//! under its own name, so each is its own file), the 4K H.264 take, two 4K HEVC movies, a 1080p
//! ProRes movie and, when [`USER_CLIP_VAR`] names it, the user's own clip (read in place).
//! `play-user` plays that clip alone in a sequence.
//!
//! **Metrics.** For every cut (a video clip's first frame inside the comp) the clock reaches while
//! the run plays: the time from the vsync the clock first asks for the new clip's first frame to
//! the vsync a frame at or past it is presented ([`cut_waits`]). After the paused events, the
//! viewer is moved to [`SEEKS`] places outside the played part (as clicks in the ruler do) and
//! timed until the right frame shows at any scale ([`seeks`]). The playback counters (frames the
//! hardware decoder decoded, files opened, frames rendered and rendered again) are read in
//! `sim::play_from`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use effectcraft_engine::Session;
use effectcraft_engine::project::{ItemId, LayerSource};
use effectcraft_ui_egui::EffectcraftApp;
use egui_kittest::Harness;
use serde_json::json;

use super::import::{copies, export, hevc_4k};
use super::metrics::Trace;
use super::sim::{self, Clock};
use super::workloads::{Built, Ctx, ex, id, open, path_str, session, take, texture};

/// The environment variable naming the user's clip (read in place, never copied).
pub const USER_CLIP_VAR: &str = "EFFECTCRAFT_PERF_USER_CLIP";
/// Bumped when the generated cut media change.
pub const CUTS_MEDIA_VERSION: u32 = 1;
/// The cut sequences' length (a run plays the first `--seconds`; the seeks go to the rest).
const SEQ_SECONDS: f64 = 20.0;
/// Where the seeks go: fractions of the part after the played one, in a scattered order.
pub const SEEKS: &[f64] = &[0.15, 0.72, 0.38, 0.91, 0.23, 0.56];
/// How long one seek may wait for its frame.
const SEEK_TIMEOUT: f64 = 15.0;
/// The ProRes movie's length.
const PRORES_SECONDS: f64 = 6.0;

/// One source of a cut sequence: a movie and its length (seconds).
struct Source {
    path: PathBuf,
    seconds: f64,
}

/// A 1080p ProRes LT movie of the perf texture, slowly zoomed (no sound).
fn prores_1080(ctx: &Ctx) -> Result<PathBuf, String> {
    let dir = ctx.media.join(format!("perf_cuts-prores1080-v{CUTS_MEDIA_VERSION}"));
    let dir = super::import::cached(&dir, "take.mov", |tmp| {
        eprintln!("perf: generating the 1080p ProRes movie (once) in {}", tmp.display());
        let (w, h) = (1920u32, 1080u32);
        let tex = tmp.join("texture.png");
        texture(w, h).save(&tex).map_err(|e| format!("{}: {e}", tex.display()))?;
        let mut s = crate::session::cpu_session(tmp)?;
        let c = id(&ex(&mut s, "comp.new", json!({"name": "ProRes", "width": w, "height": h, "frameRate": 30, "duration": PRORES_SECONDS}))?, "/comp")?;
        let ti = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&tex)]}))?, "/items/0")?;
        let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": ti}))?, "/layer")?;
        for (t, sc) in [(0.0, 105.0), (PRORES_SECONDS, 125.0)] {
            ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/scale", "time": t, "value": [sc, sc]}))?;
        }
        export(&mut s, c, "prores", &tmp.join("take.mov"))?;
        let _ = std::fs::remove_file(&tex);
        Ok(())
    })?;
    Ok(dir.join("take.mov"))
}

/// The user's clip ([`USER_CLIP_VAR`]), when set.
pub(crate) fn user_clip() -> Result<Option<PathBuf>, String> {
    let Ok(v) = std::env::var(USER_CLIP_VAR) else { return Ok(None) };
    let p = PathBuf::from(v.trim());
    if !p.is_file() {
        return Err(format!("{USER_CLIP_VAR}: {} isn't a file", p.display()));
    }
    Ok(Some(p))
}

/// The cut sequences' sources, in the order the clips take them.
fn sources(ctx: &Ctx) -> Result<Vec<Source>, String> {
    let take1080 = take(&ctx.media, 1920, 1080)?;
    let take4k = take(&ctx.media, 3840, 2160)?;
    let mut v: Vec<Source> = vec![];
    let long = super::workloads::TAKE_SECONDS;
    let h264 = copies(&ctx.media, &take1080, "take1080", 6)?;
    let hevc = copies(&ctx.media, &hevc_4k(&ctx.media)?, "hevc4k", 2)?;
    let prores = prores_1080(ctx)?;
    // Interleaved, so neighbouring clips are different files and formats.
    v.push(Source { path: h264[0].clone(), seconds: long });
    v.push(Source { path: hevc[0].clone(), seconds: 2.0 });
    v.push(Source { path: h264[1].clone(), seconds: long });
    v.push(Source { path: take4k, seconds: long });
    v.push(Source { path: h264[2].clone(), seconds: long });
    v.push(Source { path: prores, seconds: PRORES_SECONDS });
    v.push(Source { path: h264[3].clone(), seconds: long });
    v.push(Source { path: hevc[1].clone(), seconds: 2.0 });
    v.push(Source { path: h264[4].clone(), seconds: long });
    v.push(Source { path: h264[5].clone(), seconds: long });
    if let Some(u) = user_clip()? {
        // Its length is read when it is imported.
        v.insert(3, Source { path: u, seconds: 0.0 });
    }
    Ok(v)
}

/// A clip's source in point: scattered over the source (each cut seeks), leaving room for the
/// clip.
pub fn source_in(k: usize, clip: f64, source: f64) -> f64 {
    let room = (source - clip - 0.1).max(0.0);
    if room <= 0.0 {
        return 0.0;
    }
    // A golden-ratio walk: neighbouring clips of one file land far apart.
    let f = (k as f64 * 0.618_034).fract();
    (f * room * 30.0).round() / 30.0
}

/// A [`SEQ_SECONDS`] sequence cut every `clip` seconds, the clips taking [`sources`] in turn.
fn cut_sequence(ctx: &Ctx, clip: f64) -> Result<Built, String> {
    let srcs = sources(ctx)?;
    let mut s = session(ctx)?;
    let mut items = vec![];
    for src in &srcs {
        let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&src.path)]}))?, "/items/0")?;
        let seconds = if src.seconds > 0.0 { src.seconds } else { item_seconds(&s, item).ok_or("the user's clip has no length")? };
        items.push((item, seconds));
    }
    let first = items.first().ok_or("no sources")?.0;
    let seq = id(&ex(&mut s, "sequence.fromFootage", json!({"item": first}))?, "/comp")?;
    let n = (SEQ_SECONDS / clip).round() as usize;
    for k in 0..n {
        let (item, seconds) = items[k % items.len()];
        let at = k as f64 * clip;
        let inp = source_in(k, clip, seconds);
        ex(&mut s, "clip.add", json!({"comp": seq, "item": item, "lane": 0, "time": at, "in": inp, "out": inp + clip, "mode": "overwrite"}))?;
    }
    open(&mut s, seq)?;
    Ok(Built { session: s, comp: ItemId(seq), seconds: SEQ_SECONDS, edit: None, cold: None })
}

fn item_seconds(s: &Session, item: u64) -> Option<f64> {
    match &s.project.item(ItemId(item))?.kind {
        effectcraft_engine::project::ItemKind::Footage(f) => Some(f.duration.seconds()),
        _ => None,
    }
}

/// `cuts-10`: a cut every second.
pub fn cuts_10(ctx: &Ctx) -> Result<Built, String> {
    cut_sequence(ctx, 1.0)
}

/// `cuts-40`: a cut every quarter second.
pub fn cuts_40(ctx: &Ctx) -> Result<Built, String> {
    cut_sequence(ctx, 0.25)
}

/// `play-user`: the user's clip alone in a sequence.
pub fn play_user(ctx: &Ctx) -> Result<Built, String> {
    let clip = user_clip()?.ok_or_else(|| format!("play-user: set {USER_CLIP_VAR} to a movie"))?;
    let mut s = session(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&clip)]}))?, "/items/0")?;
    let seconds = item_seconds(&s, item).ok_or("play-user: the clip has no length")?;
    let seq = id(&ex(&mut s, "sequence.fromFootage", json!({"item": item}))?, "/comp")?;
    open(&mut s, seq)?;
    Ok(Built { session: s, comp: ItemId(seq), seconds, edit: None, cold: None })
}

/// The comp frames where a video clip of `comp` starts (after its first frame), in order.
pub fn cut_frames(s: &Session, comp: ItemId) -> Vec<i64> {
    let Some(c) = s.project.comp(comp) else { return vec![] };
    let mut v: Vec<i64> = c
        .layers
        .iter()
        .filter(|l| l.switches.video && matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. }))
        .map(|l| c.frame_rate.frame_at(l.in_point))
        .filter(|f| *f > 0)
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// For each cut in `cuts` the clock asked for while the run played: seconds from the present
/// of the first vsync whose clock reached the cut's frame to the present of the first vsync
/// showing a frame at or past it (0 when it was on time). Cuts the clock never reached (or
/// passed while the picture was still behind an earlier one) count from when the clock reached
/// them. over the whole run (Play to its planned end): it stopped at the first
/// event (`steady_until`, the Resolution change halfway), so half of every run's cuts went uncounted.
pub fn cut_waits(trace: &Trace, cuts: &[i64]) -> Vec<f64> {
    let steady: Vec<_> = trace.vsyncs.iter().filter(|v| v.start >= trace.play_at && v.start < trace.run_until).collect();
    let mut out = vec![];
    for &c in cuts {
        if c <= trace.start_frame {
            continue;
        }
        let Some(due) = steady.iter().position(|v| v.want.is_some_and(|(a, b)| a.max(b) >= c)) else { continue };
        // A looping preview that wrapped before the cut's frame showed: not a cut wait.
        // The search stops where the clock went back before the cut (a
        // wrap); it went on into the next pass and counted most of a loop as one wait.
        let mut shown = None;
        for (k, v) in steady[due..].iter().enumerate() {
            if v.shown.is_some_and(|s| s.frame >= c) {
                shown = Some(k);
                break;
            }
            if v.want.is_some_and(|(a, b)| a.max(b) < c) {
                break;
            }
        }
        let Some(k) = shown else { continue };
        let wait = steady[due + k].present - steady[due].present;
        out.push(wait.max(0.0));
    }
    out
}

/// The cut metrics of a run: `cut_wait_max_ms`, `cut_wait_mean_ms`, `cuts_late` (cuts whose
/// first frame came at least one display interval late); `None` without cuts.
pub fn cut_metrics(trace: &Trace, cuts: &[i64]) -> BTreeMap<&'static str, Option<f64>> {
    let w = cut_waits(trace, cuts);
    let mut m = BTreeMap::new();
    let any = !w.is_empty();
    m.insert("cut_wait_max_ms", any.then(|| w.iter().copied().fold(0.0, f64::max) * 1000.0));
    m.insert("cut_wait_mean_ms", any.then(|| w.iter().sum::<f64>() / w.len() as f64 * 1000.0));
    m.insert("cuts_late", any.then(|| w.iter().filter(|s| **s >= trace.vsync * 0.99).count() as f64));
    m
}

/// The seek targets (seconds) for a comp of `length` s of which the run played `played`: in the
/// part after it (none when it is shorter than a second).
pub fn seek_targets(played: f64, length: f64) -> Vec<f64> {
    let room = length - played - 0.5;
    if room < 1.0 {
        return vec![];
    }
    SEEKS.iter().map(|f| ((played + f * room) * 30.0).round() / 30.0).collect()
}

/// The playhead moved to each of `targets` with the preview stopped: ms until the viewer shows
/// that frame of the current content (any scale). `seek_ms` (the median), `seek_max_ms`.
pub fn seeks(h: &mut Harness<'static, EffectcraftApp>, clock: Clock, comp: ItemId, targets: &[f64]) -> (BTreeMap<&'static str, Option<f64>>, Vec<String>) {
    let mut m = BTreeMap::new();
    let mut notes = vec![];
    let mut times = vec![];
    for &t in targets {
        sim::drain(h, clock, SEEK_TIMEOUT);
        let at = clock.now();
        if let Err(e) = h.state_mut().session.execute("time.set", json!({"time": t})) {
            notes.push(format!("seek to {t:.2} s: {e}"));
            continue;
        }
        let frame = h.state().session.project.comp(comp).map(|c| c.frame_rate.frame_at(h.state().session.time()));
        let mut k: u64 = 0;
        loop {
            clock.wait_until(at + k as f64 * sim::vsync());
            sim::step(h, clock);
            h.state_mut().dialog = None;
            let end = clock.now();
            let right = sim::shown(h.state(), comp).is_some_and(|(key, stale)| Some(key.frame) == frame && !stale);
            if right {
                let present = at + ((end - at) / sim::vsync()).ceil().max(k as f64 + 1.0) * sim::vsync();
                times.push((present - at) * 1000.0);
                break;
            }
            if end - at > SEEK_TIMEOUT {
                notes.push(format!("seek to {t:.2} s: no frame within {SEEK_TIMEOUT:.0} s"));
                break;
            }
            k += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    m.insert("seek_ms", super::metrics::quantile(&sorted, 0.5));
    m.insert("seek_max_ms", sorted.last().copied());
    (m, notes)
}

/// Whether workload `name` runs only when named (`--only`), as the import workloads.
pub fn named_only(name: &str) -> bool {
    matches!(name, "cuts-10" | "cuts-40" | "play-user") || super::play_start::named_only(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::metrics::{Shown, Vsync};
    use effectcraft_engine::time::FrameRate;

    fn trace(vsyncs: Vec<Vsync>) -> Trace {
        Trace {
            play_at: 0.0,
            vsync: 1.0 / 60.0,
            fps: FrameRate::FPS_30,
            rate: 48_000,
            device_delay: 0.01,
            steady_until: 100.0,
            run_until: 100.0,
            start_frame: 0,
            first: 0,
            pulls: vec![],
            feeds: vec![],
            vsyncs,
            events: vec![],
        }
    }

    fn vs(k: usize, want: i64, shown: i64) -> Vsync {
        let t = k as f64 / 60.0;
        Vsync {
            start: t,
            end: t + 0.001,
            present: t + 1.0 / 60.0,
            ui_ms: 1.0,
            shown: Some(Shown { frame: shown, scale: 1000, stale: false }),
            want: Some((want, want)),
        }
    }

    #[test]
    fn a_cut_shown_on_time_waits_nothing_and_a_late_one_counts_its_vsyncs() {
        // The clock asks for frame 10 at vsync 20; the picture shows it at vsync 20 (on time).
        let on_time: Vec<Vsync> = (0..40).map(|k| vs(k, k as i64 / 2, k as i64 / 2)).collect();
        assert_eq!(cut_waits(&trace(on_time), &[10]), vec![0.0]);
        // The picture holds frame 9 for 6 vsyncs past the cut.
        let late: Vec<Vsync> = (0..40).map(|k| vs(k, k as i64 / 2, if (20..26).contains(&k) { 9 } else { k as i64 / 2 })).collect();
        let w = cut_waits(&trace(late.clone()), &[10]);
        assert_eq!(w.len(), 1);
        assert!((w[0] - 6.0 / 60.0).abs() < 1e-9, "{w:?}");
        let m = cut_metrics(&trace(late), &[10, 1000]);
        assert_eq!(m["cuts_late"], Some(1.0), "the cut never reached isn't counted");
        assert!((m["cut_wait_max_ms"].unwrap_or(0.0) - 100.0).abs() < 1e-6);
    }

    /// A cut after the first event (the Resolution change halfway) is counted;
    /// one past the run's planned end (an edit's grace) is not.
    #[test]
    fn a_cut_after_the_first_event_is_counted() {
        let v: Vec<Vsync> = (0..80).map(|k| vs(k, k as i64 / 2, if (60..63).contains(&k) { 29 } else { k as i64 / 2 })).collect();
        let mut t = trace(v);
        t.steady_until = 20.0 / 60.0;
        t.run_until = 70.0 / 60.0;
        let w = cut_waits(&t, &[30, 36]);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!((w[0] - 3.0 / 60.0).abs() < 1e-9, "{w:?}");
        assert_eq!(cut_metrics(&t, &[30, 36])["cuts_late"], Some(1.0));
    }

    #[test]
    fn a_loop_that_wraps_before_the_cut_shows_is_no_cut_wait() {
        // A 20-frame loop: the clock asks for frame 18 at vsync 36 and wraps
        // at vsync 40; the picture holds frame 17 until the wrap and shows 18 in the next pass.
        let v: Vec<Vsync> = (0..80)
            .map(|k| {
                let want = (k as i64 / 2) % 20;
                vs(k, want, if (36..40).contains(&k) { 17 } else { want })
            })
            .collect();
        assert!(cut_waits(&trace(v), &[18]).is_empty());
    }

    #[test]
    fn no_cut_no_metric_and_the_first_frame_is_no_cut() {
        let v: Vec<Vsync> = (0..10).map(|k| vs(k, k as i64, k as i64)).collect();
        assert!(cut_waits(&trace(v.clone()), &[0]).is_empty());
        assert_eq!(cut_metrics(&trace(v), &[]).get("cut_wait_max_ms"), Some(&None));
    }

    #[test]
    fn source_in_points_leave_room_for_the_clip_and_scatter() {
        for k in 0..80 {
            let i = source_in(k, 0.25, 2.0);
            assert!((0.0..=2.0 - 0.25).contains(&i), "{k}: {i}");
        }
        assert_eq!(source_in(3, 1.0, 1.0), 0.0, "a source no longer than the clip starts at 0");
        assert_ne!(source_in(1, 1.0, 20.0), source_in(2, 1.0, 20.0));
    }

    #[test]
    fn seeks_go_past_the_played_part() {
        let t = seek_targets(10.0, 20.0);
        assert_eq!(t.len(), SEEKS.len());
        assert!(t.iter().all(|s| *s > 10.0 && *s < 19.6), "{t:?}");
        assert!(seek_targets(10.0, 11.0).is_empty());
        assert!(named_only("cuts-40") && !named_only("seq-4k"));
    }
}
