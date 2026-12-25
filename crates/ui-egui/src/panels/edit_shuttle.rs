//! J / K / L shuttle in a sequence's Edit view (`playback.shuttle`).
//!
//! L plays forward, pressed again 2× then 4×; J plays backwards the same way; K stops (the
//! playhead stays where it is). Holding K, J or L steps one frame back or forward. Forward
//! shuttling is an ordinary preview played at the rate (every 2nd / 4th frame at the frame
//! rate's pace, so it renders no more frames a second than 1×), with sound at 1× only. Reverse
//! moves the playhead backwards each repaint from the wall clock, silently, showing frames as they
//! render (there is no look-ahead backwards). Layer view keeps J / K (keyframes and markers) and
//! L (Reveal Audio Levels): `edit_timeline::reroute` sends them here only in Edit view.

use effectcraft_engine::preview::PreviewPlan;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::time::Tick;
use serde_json::{Value, json};

use crate::{EffectcraftApp, Playback};

/// Saved between frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct State {
    /// The rate asked for last: forward > 0 (while that preview plays), reverse < 0.
    rate: i64,
    comp: Option<ItemId>,
    /// Reverse: when it started, from which frame, and the time it set last (anything else
    /// moving the playhead stops it).
    start_wall: f64,
    start_frame: i64,
    last: Option<Tick>,
}

fn id() -> egui::Id {
    egui::Id::unique("edit-shuttle")
}

fn get(ctx: &egui::Context) -> State {
    ctx.data(|d| d.get_temp(id())).unwrap_or_default()
}

fn put(ctx: &egui::Context, st: State) {
    ctx.data_mut(|d| d.insert_temp(id(), st));
}

/// The shuttle rate now: negative backwards, 0 stopped; a preview started otherwise counts as 1×.
pub fn rate(app: &EffectcraftApp, ctx: &egui::Context) -> i64 {
    let st = get(ctx);
    if st.rate < 0 {
        st.rate
    } else if app.playback.playing {
        st.rate.max(1)
    } else {
        0
    }
}

/// Stop shuttling (and any preview), leaving the playhead where it is.
fn halt(app: &mut EffectcraftApp, ctx: &egui::Context) {
    put(ctx, State::default());
    if app.playback.playing {
        let now = app.session.time();
        if let Some(p) = app.playback.plan.as_mut() {
            p.origin = now;
        }
        app.stop();
    }
}

/// The frame a forward shuttle starts from with the playhead on `cur`:
/// `None` on the last frame, where there is nothing left to play (it jumped back to the start).
fn forward_from(cur: i64, last: i64) -> Option<i64> {
    let cur = cur.max(0);
    (cur < last).then_some(cur)
}

/// Forward at `r`× from the playhead. `false` at the end of the sequence: nothing plays.
fn forward(app: &mut EffectcraftApp, ctx: &egui::Context, r: i64, now: f64) -> bool {
    let Some(c) = app.session.active_comp_arc() else { return false };
    let fr = c.frame_rate;
    let last = fr.frame_at(c.duration - c.frame_duration()).max(0);
    let Some(cur) = forward_from(fr.frame_at(app.session.time()), last) else { return false };
    app.session.set_time(fr.tick_of(cur));
    let sc = app.session.prefs.preview.current;
    let preset = app.session.prefs.preview.get(sc).clone();
    let fps = fr.as_f64() * r as f64;
    // A preview at another rate than the comp's plays silent (`audio_plays`).
    let plan = PreviewPlan {
        start: cur,
        end: last,
        first: cur,
        step: r,
        fps,
        looping: false,
        cache_first: false,
        video: true,
        audio: r == 1 && preset.include_audio,
        origin: fr.tick_of(cur),
    };
    // 1× plays at Preview Resolution ▸ Adaptive as a preview does (where the last
    // preview of the comp left off). 2× / 4× keep the viewer's scale: not measured yet.
    let adaptive = (r == 1 && preset.resolution == effectcraft_engine::preview::PreviewResolution::Adaptive)
        .then(|| crate::playback_adaptive::Adaptive::for_preview(app.playback.adaptive.as_ref(), app.session.active_comp_id().map_or(0, |i| i.0), false));
    app.playback = Playback {
        playing: true,
        start_wall: now,
        start_time: fr.tick_of(cur),
        start_frame: cur,
        fps,
        shortcut: sc,
        plan: Some(plan),
        res: preset.resolution.factor(preset.custom_resolution),
        overlays: preset.include_overlays,
        layer_controls: preset.include_layer_controls,
        // The sound (1×) starts once the frame on screen is ready, as a preview's does.
        audio_held: r == 1,
        adaptive,
        ..Default::default()
    };
    put(ctx, State { rate: r, comp: app.session.active_comp_id(), ..State::default() });
    true
}

/// `playback.shuttle`: `{direction?: forward|reverse|stop, rate?}`.
pub fn shuttle(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Result<Value, String> {
    let fr = app.session.active_comp().map(|c| c.frame_rate).ok_or("no composition")?;
    let now = ctx.input(|i| i.time);
    let cur = rate(app, ctx);
    let dir = p.get("direction").and_then(Value::as_str).unwrap_or("forward");
    // K held: J / L step a frame.
    let k_held = ctx.input(|i| i.key_down(egui::Key::K)) && p.get("rate").is_none();
    if k_held && dir != "stop" {
        halt(app, ctx);
        let f = fr.frame_at(app.session.time()) + if dir == "reverse" { -1 } else { 1 };
        app.session.execute("time.step", json!({"frames": if dir == "reverse" { -1 } else { 1 }})).map_err(|e| e.to_string())?;
        return Ok(json!({"rate": 0, "frame": f.max(0)}));
    }
    let want = match (p.get("rate").and_then(Value::as_i64), dir) {
        (Some(r), _) => r.clamp(-4, 4),
        (None, "stop") => 0,
        (None, "reverse") if cur < 0 => (cur * 2).max(-4),
        (None, "reverse") => -1,
        (None, _) if cur > 0 => (cur * 2).min(4),
        (None, _) => 1,
    };
    halt(app, ctx);
    if want > 0 {
        if !forward(app, ctx, want, now) {
            return Ok(json!({"rate": 0}));
        }
    } else if want < 0 {
        let t = app.session.time();
        put(ctx, State { rate: want, comp: app.session.active_comp_id(), start_wall: now, start_frame: fr.frame_at(t), last: Some(t) });
        ctx.request_repaint();
    }
    Ok(json!({"rate": want}))
}

/// Every frame (before playback advances): reverse shuttling moves the playhead; a forward
/// shuttle's preview stops with the playhead where it is.
pub fn tick(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let mut st = get(ctx);
    if st.rate == 0 {
        return;
    }
    let Some(c) = app.session.active_comp_arc() else {
        put(ctx, State::default());
        return;
    };
    let fr = c.frame_rate;
    let time = app.session.time();
    if st.comp != app.session.active_comp_id() {
        put(ctx, State::default());
        return;
    }
    if st.rate > 0 {
        if !app.playback.playing {
            put(ctx, State::default());
            return;
        }
        // Stopped by anything (Space, K, the end): the playhead stays (or ends on the last frame).
        let last = fr.frame_at(c.duration - c.frame_duration()).max(0);
        let at = if fr.frame_at(time) + st.rate >= last { fr.tick_of(last) } else { time };
        if let Some(p) = app.playback.plan.as_mut() {
            p.origin = at;
        }
        return;
    }
    // Reverse: a preview started or the playhead moved by something else stops it.
    if app.playback.playing || st.last != Some(time) {
        put(ctx, State::default());
        return;
    }
    let now = ctx.input(|i| i.time);
    let n = ((now - st.start_wall).max(0.0) * fr.as_f64() * st.rate.unsigned_abs() as f64).floor() as i64;
    let f = (st.start_frame - n).max(0);
    let t = fr.tick_of(f);
    if t != time {
        app.session.set_time(t);
    }
    st.last = Some(t);
    if f == 0 {
        put(ctx, State::default());
    } else {
        put(ctx, st);
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    /// L on the last frame of a sequence played it from the start.
    #[test]
    fn a_forward_shuttle_stops_at_the_end() {
        assert_eq!(super::forward_from(0, 100), Some(0));
        assert_eq!(super::forward_from(99, 100), Some(99));
        assert_eq!((super::forward_from(100, 100), super::forward_from(140, 100)), (None, None));
        assert_eq!(super::forward_from(0, 0), None, "a one-frame sequence");
    }
}
