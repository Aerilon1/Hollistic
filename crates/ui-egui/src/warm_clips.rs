//! While a preview plays, the files of the clips it is about to cut to are opened
//! and their first frame decoded ahead ([`effectcraft_engine::render::FootageSource::warm`]), so a cut to a clip that hasn't
//! played yet (or whose file closed while idle) doesn't stall on the open, the index and the seek.
//!
//! Each repaint while playing looks at the footage clips of the viewed comp and of the comps one
//! level down whose first shown frame lies within the next [`HORIZON`] (or the look-ahead, when
//! longer), and asks for each once per play ([`Warmed`]). The source skips what it has open.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, Project};
use effectcraft_engine::render::color::Pipe;
use effectcraft_engine::time::{TICKS_PER_SECOND, Tick};

use crate::EffectcraftApp;

/// Clips are warmed at least this long before playback reaches them.
pub const HORIZON: Tick = Tick(2 * TICKS_PER_SECOND);

/// The warm-ups are on (the default) for the whole process.
static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turn the warm-ups on or off for the whole process (default on), so they can be
/// measured: `effectcraft-regress perf --no-warm`, as `bench --no-cull` / `--no-plain-footage`.
#[doc(hidden)]
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the warm-ups are on (see [`set_enabled`]).
#[doc(hidden)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The clips this play has warmed (by layer id, and the nested layer's for a clip inside a
/// precomp), so each is asked for once.
#[derive(Clone, Debug, Default)]
pub struct Warmed(HashSet<(u64, u64)>);

/// A footage clip playback reaches soon.
#[derive(Debug)]
struct Upcoming {
    key: (u64, u64),
    item: ItemId,
    footage: Footage,
    /// The source time of its first frame shown.
    t: Tick,
}

/// A movie a clip of `item` shows (not through a proxy in use).
fn movie(project: &Project, item: ItemId) -> Option<Footage> {
    let it = project.item(item)?;
    let ItemKind::Footage(f) = &it.kind else { return None };
    let proxied = it.proxy.as_ref().is_some_and(|p| p.enabled);
    (f.kind == FootageKind::Video && f.has_video && !proxied).then(|| f.clone())
}

/// Whether the renderer reads `f`'s frames reduced at Half / Quarter (as `reduced_level` in the
/// renderer: no fields, AI processing, removed duplicates, inverted alpha or linear light; frame
/// blending isn't known here, a warm-up at the wrong level still opens and seeks the file).
fn reads_reduced(f: &Footage) -> bool {
    f.fields == effectcraft_engine::project::FieldOrder::Off
        && f.ai.is_empty()
        && f.dedup.as_ref().is_none_or(|d| d.kept.is_empty())
        && !f.invert_alpha
        && !f.linear_light_applies()
}

/// The footage clips of `comp` (and of its precomps, one level down) whose first shown frame
/// lies in `(now, now + horizon]`, or, when the preview loops past `range`'s end, in the part of
/// the horizon that wraps to its start.
fn upcoming(project: &Project, comp: &Comp, now: Tick, horizon: Tick, range: (Tick, Tick), looping: bool) -> Vec<Upcoming> {
    let end = Tick(now.0.saturating_add(horizon.0));
    let wrapped = if looping && end > range.1 { Tick(range.0.0.saturating_add(end.0 - range.1.0)) } else { range.0 };
    let soon = |at: Tick| (at > now && at <= end) || (at >= range.0 && at < wrapped);
    let mut out = Vec::new();
    for l in comp.layers.iter().filter(|l| l.switches.video) {
        match l.source {
            LayerSource::Footage { item } if soon(l.in_point) => {
                if let Some(footage) = movie(project, item) {
                    out.push(Upcoming { key: (l.id.0, 0), item, footage, t: l.layer_time(l.in_point) });
                }
            }
            LayerSource::Comp { item } => {
                let Some(nc) = project.comp(item) else { continue };
                for m in nc.layers.iter().filter(|m| m.switches.video) {
                    if let Some(u) = nested(project, l, m)
                        && soon(u.0)
                    {
                        out.push(u.1);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Footage clip `m` of the comp precomp layer `l` shows: when (comp time) and what it shows
/// first.
fn nested(project: &Project, l: &Layer, m: &Layer) -> Option<(Tick, Upcoming)> {
    let LayerSource::Footage { item } = m.source else { return None };
    // Its in point in the outer comp, or the precomp's own when the clip started before it.
    let at = l.comp_time(m.in_point).max(l.in_point);
    let inner = l.layer_time(at);
    if at >= l.out_point || inner >= m.out_point {
        return None;
    }
    let footage = movie(project, item)?;
    Some((at, Upcoming { key: (l.id.0, m.id.0), item, footage, t: m.layer_time(inner) }))
}

impl EffectcraftApp {
    /// Warm the files of the clips the playing preview of `c` reaches next (see the module
    /// docs); `scale` is the preview's resolution, `ahead` its look-ahead in frames. Not while
    /// paused, scrubbing or caching before playback.
    pub(crate) fn warm_next_clips(&mut self, c: &Comp, scale: f64, ahead: i64) {
        // Or switched off (`set_enabled`).
        if !self.playback.playing || self.playback.caching || !enabled() {
            return;
        }
        let fr = c.frame_rate;
        let plan = self.playback.plan;
        let range = plan.map_or(c.work_area, |p| (fr.tick_of(p.start), fr.tick_of(p.end) + fr.frame_duration()));
        let looping = plan.is_none_or(|p| p.looping);
        let horizon = HORIZON.max(Tick(fr.frame_duration().0.saturating_mul(ahead.max(0))));
        let level = if (scale - 0.5).abs() < 1e-9 {
            1
        } else if (scale - 0.25).abs() < 1e-9 {
            2
        } else {
            0
        };
        let pipe = Pipe::of(&self.session.project.settings);
        for u in upcoming(&self.session.project, c, self.session.time(), horizon, range, looping) {
            // A clip the source was too busy for is asked for again next repaint.
            if !self.playback.warmed.0.contains(&u.key) {
                let level = if reads_reduced(&u.footage) { level } else { 0 };
                if self.session.footage.warm(u.item, &u.footage, u.t, level, pipe.float_curve(&u.footage)) {
                    self.playback.warmed.0.insert(u.key);
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::{Arc, Mutex};

    use effectcraft_engine::project::Footage;
    use effectcraft_engine::render::{FloatCurve, FootageSource, Image};
    use effectcraft_engine::time::FrameRate;
    use serde_json::json;

    use super::*;

    /// The tests that warm take turns with the one that switches warming off.
    static TURN: Mutex<()> = Mutex::new(());

    /// Records the warm-ups asked for: (item, source time, level); answers "busy" to the first
    /// `.1` of them.
    #[derive(Default)]
    struct Warms(Mutex<Vec<(u64, Tick, u8)>>, std::sync::atomic::AtomicUsize);

    impl FootageSource for Warms {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            Some(Arc::new(Image::new(64, 36)))
        }
        fn warm(&self, item: ItemId, _: &Footage, t: Tick, level: u8, _: FloatCurve) -> bool {
            self.0.lock().unwrap().push((item.0, t, level));
            self.1.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_err()
        }
    }

    struct Movies;
    impl effectcraft_engine::Importer for Movies {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(10.0),
                has_video: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }

    fn s(x: f64) -> Tick {
        Tick::from_seconds_f64(x)
    }

    /// A sequence with a clip of A from 0 s and a cut to B (from its 3 s) at 1.5 s.
    fn app(src: Arc<Warms>) -> (EffectcraftApp, u64) {
        let mut sess = effectcraft_engine::Session { footage: src, importer: Some(Arc::new(Movies)), ..Default::default() };
        sess.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30.0, "duration": 30})).unwrap();
        let items = sess.execute("file.import", json!({"paths": ["/warm/a.mp4", "/warm/b.mp4"]})).unwrap()["items"].clone();
        let (a, b) = (items[0].as_u64().unwrap(), items[1].as_u64().unwrap());
        sess.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap();
        let lb = sess.execute("clip.add", json!({"item": b, "lane": 1, "time": 1.5})).unwrap()["layer"].as_u64().unwrap();
        // B's clip starts 3 s into its file.
        let cid = sess.active_comp_id().unwrap();
        let l = layer_mut(&mut sess, cid.0, lb);
        l.start_time = l.in_point - s(3.0);
        let mut app = EffectcraftApp::new(sess);
        app.session.set_time(Tick::ZERO);
        (app, b)
    }

    /// One playback step as the frame loop runs it (upstream's signature).
    fn advance(app: &mut EffectcraftApp, ctx: &egui::Context, scale: f64) {
        let now = ctx.input(|i| i.time);
        if let Some(cid) = app.session.active_comp_id() {
            app.advance_playback(ctx, scale, now, false, cid);
        }
    }

    fn layer_mut(sess: &mut effectcraft_engine::Session, comp: u64, layer: u64) -> &mut Layer {
        let c = Arc::make_mut(&mut sess.project).comp_mut(ItemId(comp)).unwrap();
        c.layers.iter_mut().find(|l| l.id.0 == layer).unwrap()
    }

    #[test]
    fn playing_warms_the_next_clip_once_before_its_cut() {
        let _turn = TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let src = Arc::new(Warms::default());
        let (mut app, b) = app(src.clone());
        let ctx = egui::Context::default();
        // Paused: nothing.
        advance(&mut app, &ctx, 0.5);
        assert!(src.0.lock().unwrap().is_empty(), "not while paused");
        app.playback.playing = true;
        advance(&mut app, &ctx, 0.5);
        advance(&mut app, &ctx, 0.5);
        app.session.set_time(s(1.0));
        advance(&mut app, &ctx, 0.5);
        let warms = src.0.lock().unwrap().clone();
        assert_eq!(warms.len(), 1, "once per clip per play: {warms:?}");
        let (item, t, level) = warms[0];
        assert_eq!(item, b, "the clip after the cut, not the one on screen");
        assert!((t.seconds() - 3.0).abs() < 1e-6, "its first frame shown: {t:?}");
        assert_eq!(level, 1, "at the Half preview's level");
        // A new play warms again.
        app.playback = crate::Playback { playing: true, ..Default::default() };
        app.session.set_time(Tick::ZERO);
        advance(&mut app, &ctx, 1.0);
        assert_eq!(src.0.lock().unwrap().len(), 2);
        assert_eq!(src.0.lock().unwrap()[1].2, 0, "at Full");
    }

    /// The media pool skips a warm-up at its limits (two at once, eight open
    /// movies) instead of queueing it, "the next repaint asks again": a clip it was too busy for
    /// is asked for again, until it takes it.
    #[test]
    fn a_clip_the_source_was_too_busy_for_is_asked_again() {
        let _turn = TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let src = Arc::new(Warms::default());
        src.1.store(2, std::sync::atomic::Ordering::Relaxed);
        let (mut app, b) = app(src.clone());
        let ctx = egui::Context::default();
        app.playback.playing = true;
        app.session.set_time(s(1.0));
        for _ in 0..4 {
            advance(&mut app, &ctx, 0.5);
        }
        let warms = src.0.lock().unwrap().clone();
        assert_eq!(warms.len(), 3, "two busy answers, then the warm-up it took, then no more: {warms:?}");
        assert!(warms.iter().all(|w| w.0 == b));
    }

    /// Switched off, playing warms nothing; back on, it warms again.
    #[test]
    fn switched_off_the_warm_ups_ask_for_nothing() {
        let _turn = TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let src = Arc::new(Warms::default());
        let (mut app, _) = app(src.clone());
        let ctx = egui::Context::default();
        app.playback.playing = true;
        app.session.set_time(s(1.0));
        set_enabled(false);
        advance(&mut app, &ctx, 0.5);
        let off = src.0.lock().unwrap().len();
        set_enabled(true);
        assert_eq!(off, 0, "nothing while switched off");
        assert!(enabled());
        advance(&mut app, &ctx, 0.5);
        assert_eq!(src.0.lock().unwrap().len(), 1, "back on");
    }

    #[test]
    fn clips_ahead_wrap_with_a_looping_preview_and_reach_into_precomps() {
        let mut sess = effectcraft_engine::Session { importer: Some(Arc::new(Movies)), ..Default::default() };
        let comp = |sess: &mut effectcraft_engine::Session, name: &str| {
            sess.execute("comp.new", json!({"name": name, "width": 64, "height": 36, "frameRate": 30.0, "duration": 20})).unwrap()["comp"].as_u64().unwrap()
        };
        let (inner, outer) = (comp(&mut sess, "Inner"), comp(&mut sess, "Outer"));
        let fid = sess.execute("file.import", json!({"paths": ["/warm/c.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
        let mut add = |c: u64, item: u64| sess.execute("layer.addItem", json!({"comp": c, "item": item, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
        let (m, l7, l8) = (add(inner, fid), add(outer, inner), add(outer, fid));
        let mut times = |c: u64, l: u64, start: f64, inp: f64, out: f64| {
            let l = layer_mut(&mut sess, c, l);
            (l.start_time, l.in_point, l.out_point) = (s(start), s(inp), s(out));
        };
        // The precomp starts at 10 s and its clip 1 s into it: the clip shows from 11 s, 0 s
        // into the file.
        times(inner, m, 1.0, 1.0, 5.0);
        times(outer, l7, 10.0, 10.0, 20.0);
        // A clip at 0.5 s, reached again when a preview of 0-12 s loops.
        times(outer, l8, 0.0, 0.5, 3.0);
        let (p, c) = (sess.project.clone(), sess.project.comp(ItemId(outer)).unwrap().clone());
        let range = (Tick::ZERO, s(12.0));
        let keys = |now: f64, looping| upcoming(&p, &c, s(now), HORIZON, range, looping).into_iter().map(|u| (u.key, u.t)).collect::<Vec<_>>();
        assert_eq!(keys(9.5, false), [((l7, m), Tick::ZERO)]);
        assert!(keys(11.0, false).is_empty(), "already showing");
        assert_eq!(keys(11.0, true), [((l8, 0), s(0.5))], "past the end the horizon wraps to the start");
        assert!(keys(0.6, true).is_empty());
    }
}
