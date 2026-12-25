//! The live spectrum behind the EQ and Graphic EQ graphs: the audio of the effect's
//! layer around the playhead, before the effect (dim) and after it (accent), so a cut or a boost is
//! seen in the audio itself.
//!
//! Nothing here runs on the UI thread except the cheap drawing: [`EqAnalyser`] owns a worker thread
//! fed through a latest-request slot ([`Slot`]: a request posted while another for the same graph waits replaces it, so
//! the worker only ever answers the newest), the worker mixes [`FRAMES`] frames centred on the
//! playhead with `render::audio::layer_audio_until` (the mixdown's own code, before and after the
//! effect) and turns them into display spectra ([`effectcraft_engine::effects::audio_spectrum`]).
//! While playing at most [`MAX_PER_SECOND`] requests go out; paused, one per change of the project or
//! the playhead. One analyser serves every EQ graph; it lives in the egui context ([`shared`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use effectcraft_engine::effects::audio_spectrum::{FLOOR_DB, Spectrum};
use effectcraft_engine::project::{ItemId, Layer, LayerId, Project};
use effectcraft_engine::render::audio::{audio_effect_index, layer_audio_until};
use effectcraft_engine::render::{EvalCtx, ExprHost, FootageSource};
use effectcraft_engine::time::Tick;
use egui::Stroke;

use super::fx_graph::{self, View};
use crate::EffectcraftApp;
use crate::theme::Tokens;

/// Frames analysed per request (at the mix rate), centred on the playhead.
pub const FRAMES: usize = 4096;

/// Requests per second while playing.
pub const MAX_PER_SECOND: f64 = 15.0;

/// The level drawn at the bottom and the top of the graph (dBFS).
pub const DISPLAY_FLOOR_DB: f32 = -90.0;

/// A slot holding the newest request: posting replaces whatever waits (
/// [`Slot::post_where`] replaces only the waiting requests it matches, so two graphs each keep one).
pub struct Slot<T> {
    request: Mutex<Vec<T>>,
    wake: Condvar,
    stop: AtomicBool,
}

impl<T> Default for Slot<T> {
    fn default() -> Self {
        Slot { request: Mutex::new(Vec::new()), wake: Condvar::new(), stop: AtomicBool::new(false) }
    }
}

impl<T> Slot<T> {
    /// Put `r` in the slot, replacing a request still waiting there.
    pub fn post(&self, r: T) {
        self.post_where(r, |_| true);
    }

    /// Put `r` in the slot, replacing the waiting requests `same` matches (the others stay, in order).
    pub fn post_where(&self, r: T, same: impl Fn(&T) -> bool) {
        let mut g = self.request.lock().unwrap_or_else(PoisonError::into_inner);
        g.retain(|w| !same(w));
        g.push(r);
        drop(g);
        self.wake.notify_one();
    }

    /// The next request, waiting for one; `None` once the slot is closed.
    pub fn next(&self) -> Option<T> {
        let mut g = self.request.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if !g.is_empty() {
                return Some(g.remove(0));
            }
            g = self.wake.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Close the slot: the worker returns after the request it is on.
    pub fn close(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.wake.notify_all();
    }

    fn closed(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

/// Run `compute` on every request that reaches the slot on a new thread and hand each result to
/// `deliver`; stops when the slot is closed. `None` when the thread could not start.
pub fn spawn_worker<T, R>(
    slot: Arc<Slot<T>>,
    compute: impl Fn(T) -> R + Send + 'static,
    deliver: impl Fn(R) + Send + 'static,
) -> Option<std::thread::JoinHandle<()>>
where
    T: Send + 'static,
    R: Send + 'static,
{
    std::thread::Builder::new()
        .name("ec-eq-analyser".into())
        .spawn(move || {
            while let Some(r) = slot.next() {
                let out = compute(r);
                if slot.closed() {
                    return;
                }
                deliver(out);
            }
        })
        .map_err(|e| log::warn!("EQ analyser: no worker thread ({e})"))
        .ok()
}

/// What a result is about; also what makes a new request worth posting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub comp: ItemId,
    pub layer: LayerId,
    /// Position of the effect among the layer's enabled audio effects.
    pub index: usize,
    pub time: Tick,
    /// The session's revision (an edit changes what the effect does).
    pub revision: u64,
}

impl Key {
    /// The graph it is for (requests and results are kept per graph, so two
    /// EQ graphs on screen don't take turns (each request replaced the other's, and each graph went
    /// blank while the other's result was the newest).
    pub fn target(&self) -> Target {
        (self.comp, self.layer, self.index)
    }
}

/// A graph: comp, layer, position of the effect among the layer's audio effects.
pub type Target = (ItemId, LayerId, usize);

/// Graphs remembered at most (the books are cleared past this; a request then simply goes out again).
const MAX_TARGETS: usize = 64;

/// One analysis to run.
pub struct Request {
    pub key: Key,
    pub project: Arc<Project>,
    pub footage: Arc<dyn FootageSource>,
    pub expr: Option<Arc<dyn ExprHost>>,
    pub rate: u32,
}

/// The spectra of one request: a level in dB per bin, display-smoothed.
pub struct Spectra {
    pub key: Key,
    pub rate: u32,
    /// Before the effect.
    pub pre: Vec<f32>,
    /// After the effect.
    pub post: Vec<f32>,
}

/// Run a request (what the worker does): the layer's audio before and after the effect, as spectra.
pub fn analyse(r: &Request, spectrum: &Spectrum) -> Spectra {
    let k = &r.key;
    let half = Tick::from_units((FRAMES / 2) as i64, i64::from(r.rate.max(1)));
    let start = Tick(k.time.0.saturating_sub(half.0));
    let audio = |upto: usize| layer_audio_until(&r.project, r.footage.as_ref(), r.expr.as_deref(), k.comp, k.layer, upto, start, FRAMES, r.rate);
    Spectra { key: *k, rate: r.rate, pre: spectrum.display_db(&audio(k.index)), post: spectrum.display_db(&audio(k.index + 1)) }
}

/// What to do with a new request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    Post,
    /// Not yet: try again after this many seconds.
    Wait(f64),
    Skip,
}

/// Whether a request for `key` at `now` (seconds) goes out, given the last one posted.
pub fn decide(last: Option<(Key, f64)>, key: Key, now: f64, playing: bool) -> Decision {
    let Some((last_key, at)) = last else { return Decision::Post };
    if last_key == key {
        return Decision::Skip;
    }
    let gap = 1.0 / MAX_PER_SECOND;
    let elapsed = now - at;
    if elapsed >= gap || elapsed < 0.0 {
        return Decision::Post;
    }
    // Paused, a change is worth a retry after the gap; playing, the next frame brings a new playhead.
    if playing { Decision::Skip } else { Decision::Wait(gap - elapsed) }
}

/// The analyser: the worker, the slot that feeds it and the newest result.
pub struct EqAnalyser {
    slot: Arc<Slot<Request>>,
    latest: Arc<Mutex<HashMap<Target, Arc<Spectra>>>>,
    posted: Mutex<Posted>,
    worker: bool,
}

/// The last request posted for each graph.
#[derive(Default)]
pub struct Posted(HashMap<Target, (Key, f64)>);

impl Posted {
    /// [`decide`] for `key` against the last request of its own graph; a `Post` is recorded.
    pub fn decide(&mut self, key: Key, now: f64, playing: bool) -> Decision {
        let d = decide(self.0.get(&key.target()).copied(), key, now, playing);
        if d == Decision::Post {
            if self.0.len() >= MAX_TARGETS && !self.0.contains_key(&key.target()) {
                self.0.clear();
            }
            self.0.insert(key.target(), (key, now));
        }
        d
    }
}

impl EqAnalyser {
    /// Start the worker; `repaint` runs when a result arrives.
    pub fn new(repaint: impl Fn() + Send + 'static) -> EqAnalyser {
        let slot = Arc::new(Slot::default());
        let latest: Arc<Mutex<HashMap<Target, Arc<Spectra>>>> = Arc::default();
        let spectrum = Spectrum::new(FRAMES);
        let out = latest.clone();
        let worker = spawn_worker(
            slot.clone(),
            move |r: Request| analyse(&r, &spectrum),
            move |s| {
                let mut m = out.lock().unwrap_or_else(PoisonError::into_inner);
                if m.len() >= MAX_TARGETS && !m.contains_key(&s.key.target()) {
                    m.clear();
                }
                m.insert(s.key.target(), Arc::new(s));
                drop(m);
                repaint();
            },
        )
        .is_some();
        EqAnalyser { slot, latest, posted: Mutex::new(Posted::default()), worker }
    }

    /// Ask for the spectra of `key` unless one was asked for lately: `make` builds the request only
    /// when it goes out. Returns the retry delay when the request must wait.
    pub fn request(&self, key: Key, now: f64, playing: bool, make: impl FnOnce() -> Request) -> Option<f64> {
        if !self.worker {
            return None;
        }
        let mut posted = self.posted.lock().unwrap_or_else(PoisonError::into_inner);
        match posted.decide(key, now, playing) {
            Decision::Post => {
                self.slot.post_where(make(), |w| w.key.target() == key.target());
                None
            }
            Decision::Wait(s) => Some(s),
            Decision::Skip => None,
        }
    }

    /// The newest result, if it is about the effect at `layer` / `index` of `comp`.
    pub fn latest_for(&self, comp: ItemId, layer: LayerId, index: usize) -> Option<Arc<Spectra>> {
        self.latest.lock().unwrap_or_else(PoisonError::into_inner).get(&(comp, layer, index)).cloned()
    }
}

impl Drop for EqAnalyser {
    fn drop(&mut self) {
        self.slot.close();
    }
}

/// The analyser every EQ graph shares (started on first use, kept in the egui context).
pub fn shared(ctx: &egui::Context) -> Arc<EqAnalyser> {
    let id = egui::Id::unique("ec-eq-analyser");
    if let Some(a) = ctx.data(|d| d.get_temp::<Arc<EqAnalyser>>(id)) {
        return a;
    }
    let c = ctx.clone();
    let a = Arc::new(EqAnalyser::new(move || c.request_repaint()));
    ctx.data_mut(|d| d.insert_temp(id, a.clone()));
    a
}

/// The graph layers (pre, then post) for effect `effect` (its uid) of `layer`: asks the analyser for
/// fresh spectra and draws the newest it has. Empty when `effect` is not one of the layer's audio
/// effects.
pub fn layers(app: &EffectcraftApp, ui: &egui::Ui, ectx: &EvalCtx, layer: &Layer, effect: u64, t: &Tokens) -> Vec<fx_graph::Layer<'static>> {
    let Some(index) = audio_effect_index(layer, effect) else { return vec![] };
    let analyser = shared(ui.ctx());
    let s = &app.session;
    let key = Key { comp: ectx.comp_id, layer: layer.id, index, time: ectx.time, revision: s.revision };
    let rate = s.prefs.audio.preview_sample_rate.max(8000);
    let now = ui.input(|i| i.time);
    let wait = analyser.request(key, now, app.playback.playing, || Request {
        key,
        project: s.project.clone(),
        footage: s.footage.clone(),
        expr: s.expr.clone(),
        rate,
    });
    if let Some(w) = wait {
        ui.ctx().request_repaint_after(Duration::from_secs_f64(w.max(0.001)));
    }
    let Some(spectra) = analyser.latest_for(ectx.comp_id, layer.id, index) else { return vec![] };
    let (pre, post) = (spectra.clone(), spectra);
    let (dim, accent) = (t.text_faint.gamma_multiply(0.8), t.accent.gamma_multiply(0.75));
    vec![
        Box::new(move |p: &egui::Painter, v: &View| draw(p, v, &pre.pre, pre.rate, Stroke::new(1.0, dim))),
        Box::new(move |p: &egui::Painter, v: &View| draw(p, v, &post.post, post.rate, Stroke::new(1.5, accent))),
    ]
}

/// A spectrum as a line over the graph: the level (−90 dBFS at the bottom, 0 at the top) of each
/// bin at its frequency.
fn draw(p: &egui::Painter, v: &View, db: &[f32], rate: u32, stroke: Stroke) {
    let pts = points(v, db, rate);
    if pts.len() > 1 {
        p.add(egui::Shape::line(pts, stroke));
    }
}

/// The screen points of spectrum `db` (one level per bin of a [`FRAMES`]-point transform at `rate`).
pub fn points(v: &View, db: &[f32], rate: u32) -> Vec<egui::Pos2> {
    let n = db.len().saturating_sub(1).max(1);
    let (lo, hi) = (v.x.value(0.0), v.x.value(1.0));
    let r = v.rect;
    db.iter()
        .enumerate()
        .skip(1)
        .filter_map(|(k, level)| {
            let hz = k as f64 * f64::from(rate) / (2 * n) as f64;
            if hz < lo || hz > hi {
                return None;
            }
            let u = ((level.max(FLOOR_DB) - DISPLAY_FLOOR_DB) / -DISPLAY_FLOOR_DB).clamp(0.0, 1.0);
            Some(egui::pos2(v.to_screen(hz, 0.0).x, r.max.y - u * r.height()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::panels::fx_graph::Axis;

    fn key(time: i64, revision: u64) -> Key {
        Key { comp: ItemId(1), layer: LayerId(2), index: 0, time: Tick(time), revision }
    }

    #[test]
    fn the_worker_answers_the_newest_request_only() {
        let slot: Arc<Slot<u32>> = Arc::default();
        // Three quick requests before the worker looks: only the third is still in the slot.
        for i in 1..=3 {
            slot.post(i);
        }
        let got: Arc<Mutex<Vec<u32>>> = Arc::default();
        let sink = got.clone();
        let handle = spawn_worker(slot.clone(), |r| r * 10, move |r| sink.lock().unwrap_or_else(PoisonError::into_inner).push(r));
        assert!(handle.is_some());
        let t = Instant::now();
        while got.lock().unwrap_or_else(PoisonError::into_inner).is_empty() && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(*got.lock().unwrap_or_else(PoisonError::into_inner), vec![30], "one result, for the third request");
        // A later request is answered too, then closing ends the thread.
        slot.post(4);
        let t = Instant::now();
        while got.lock().unwrap_or_else(PoisonError::into_inner).len() < 2 && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*got.lock().unwrap_or_else(PoisonError::into_inner), vec![30, 40]);
        slot.close();
        if let Some(h) = handle {
            assert!(h.join().is_ok());
        }
    }

    #[test]
    fn requests_are_throttled_while_playing_and_once_per_change_when_paused() {
        let k0 = key(0, 1);
        assert_eq!(decide(None, k0, 0.0, true), Decision::Post);
        // Playing: the same key never repeats; a new playhead waits for the 1/15 s gap.
        assert_eq!(decide(Some((k0, 10.0)), k0, 10.5, true), Decision::Skip);
        assert_eq!(decide(Some((k0, 10.0)), key(10, 1), 10.02, true), Decision::Skip);
        assert_eq!(decide(Some((k0, 10.0)), key(10, 1), 10.07, true), Decision::Post);
        // Paused: an unchanged key is never asked for again; a change waits out the gap, then goes.
        assert_eq!(decide(Some((k0, 10.0)), k0, 99.0, false), Decision::Skip);
        match decide(Some((k0, 10.0)), key(0, 2), 10.03, false) {
            Decision::Wait(s) => assert!(s > 0.0 && s < 1.0 / MAX_PER_SECOND),
            other => panic!("{other:?}"),
        }
        assert_eq!(decide(Some((k0, 10.0)), key(0, 2), 10.1, false), Decision::Post);
        // Fifteen a second at most: a second of 1 ms ticks posts about 15.
        let mut last = None;
        let mut posted = 0;
        for f in 0..1000 {
            let now = f as f64 / 1000.0;
            if decide(last, key(f, 1), now, true) == Decision::Post {
                last = Some((key(f, 1), now));
                posted += 1;
            }
        }
        assert!((14..=16).contains(&posted), "{posted}");
    }

    /// Two graphs on screen (an EQ and a Graphic EQ on one layer) each keep
    /// their own request and result: paused, each is asked for once, not in turns forever.
    #[test]
    fn two_graphs_dont_take_turns() {
        let a = key(0, 1);
        let b = Key { index: 1, ..a };
        let mut posted = Posted::default();
        assert_eq!(posted.decide(a, 0.0, false), Decision::Post);
        assert_eq!(posted.decide(b, 0.0, false), Decision::Post, "the other graph's first request goes out at once");
        for f in 1..100 {
            let now = f as f64 * 0.05;
            assert_eq!(posted.decide(a, now, false), Decision::Skip, "frame {f}");
            assert_eq!(posted.decide(b, now, false), Decision::Skip, "frame {f}");
        }
        // Both requests wait in the slot: one graph's newer request replaces only its own.
        let slot: Slot<Key> = Slot::default();
        slot.post_where(a, |w| w.target() == a.target());
        slot.post_where(b, |w| w.target() == b.target());
        let a2 = key(5, 1);
        slot.post_where(a2, |w| w.target() == a2.target());
        assert_eq!(slot.next(), Some(b));
        assert_eq!(slot.next(), Some(a2));
    }

    #[test]
    fn points_follow_frequency_and_level() {
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1000.0, 100.0));
        let v = View { rect, x: Axis::Log { min: 20.0, max: 20_000.0 }, y: Axis::Linear { min: -24.0, max: 24.0 } };
        // 2049 bins of a 4096-point transform at 48 kHz: bin k is at k x 11.72 Hz.
        let mut db = vec![-120.0f32; 2049];
        db[85] = 0.0; // about 1 kHz: the top of the graph
        db[170] = -45.0; // about 2 kHz: halfway
        let pts = points(&v, &db, 48_000);
        // Bins below 20 Hz and above 20 kHz are left out: bins 2 ..= 1706 stay.
        assert_eq!(pts.len(), 1705);
        let p1k = pts.iter().find(|p| (p.y - 0.0).abs() < 1e-3).copied().unwrap_or_default();
        assert!((p1k.x - 566.0).abs() < 10.0, "1 kHz is 1.7 of the 3 decades from 20 Hz to 20 kHz: {}", p1k.x);
        let p2k = pts.iter().find(|p| (p.y - 50.0).abs() < 1e-3).copied().unwrap_or_default();
        assert!(p2k.x > p1k.x);
        assert!(pts.iter().all(|p| p.y <= 100.0 + 1e-3 && p.y >= -1e-3));
    }
}
