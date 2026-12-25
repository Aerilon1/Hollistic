//! Export loudness normalisation (Output Module ▸ Loudness).
//!
//! An export with loudness on measures the exact audio it will write, applies one gain and, only
//! when that gain would push the true peak over the ceiling, a true-peak limiter; then it reports
//! what it wrote as a note under the Render Queue item.
//!
//! - [`prepare`] runs once in `export_with`, right after the first progress call, so the analysis
//!   can be cancelled and shows its own progress stage ([`STAGE`]). It returns at once when the
//!   module's loudness is Off, the job writes no audio, or the format is an image sequence or a
//!   GIF. Otherwise it mixes the export span (exactly the samples the writers write, at the written
//!   rate and channel layout; WebM at 48 kHz) in one-second blocks and measures it (pass 1). The
//!   gain is `target − I`, capped at the module's maximum. When the true peak plus the gain stays
//!   0.1 dB under the ceiling, the output is the plain gain (`x * 10^(g/20) as f32`, exact and
//!   linear). Otherwise up to two simulation passes run the gain and the limiter (1.5 ms lookahead,
//!   100 ms release) over the span, correct the gain by the measured error and lower the
//!   limiter's own ceiling by any true-peak overshoot. The result is a [`Normaliser`] in
//!   `Cx.loudness`.
//! - [`pull`] is `encode::mix`'s hook: it returns the normalised block for the writer. The
//!   limiter's lookahead is filled by mixing that many extra samples ahead, so output sample `i`
//!   lines up with input sample `i`; past the span end the limiter is fed silence, which flushes
//!   its tail into the last block. A second meter measures the written samples, and when the span
//!   end is written the result becomes an informational note (decision D-N4; D-N3: measured before
//!   encoding, no extra margin for AAC / Opus).
//! - Mono is measured as dual-mono, so a mono and a stereo export of one mix get
//!   the same gain.
//! - Every block is mixed from the tick [`crate::webm::block_start`] gives (upstream G3: the
//!   block's first sample is exactly the one asked for), the rule every writer uses, so the
//!   measured audio is the written audio sample for sample.
//! - The normaliser is keyed by (Output Module index, rate, channels): a call with another key gets
//!   `None`. each module of a shared render (`fanout`) has its own `Cx` and so its
//!   own normaliser, keyed by its index in the item.

use std::collections::VecDeque;

use effectcraft_effects::loudness::{LoudnessMeter, Snapshot, TruePeakLimiter};
use effectcraft_project::render_queue::OutputFormat;
use effectcraft_time::Tick;

use crate::pipeline::Cx;
use crate::{ExportError, Progress, Result, State};

/// The progress stage shown while the export measures its audio.
pub(crate) const STAGE: &str = "analyzing loudness";
/// The limiter's lookahead (its attack) and release.
const LOOKAHEAD_MS: f64 = 1.5;
const RELEASE_MS: f64 = 100.0;
/// The plain gain is used when the true peak stays this far under the ceiling (dB).
const HEADROOM_DB: f64 = 0.1;
/// The simulation passes stop once the loudness is this close to the target (LU).
const TOLERANCE_LU: f64 = 0.2;
const MAX_PASSES: usize = 2;
/// The Output Module of the job: its index in a shared render, else 0.
fn module(cx: &Cx) -> usize {
    cx.fan.module()
}

/// (Output Module index, sample rate, channels).
pub(crate) type Key = (usize, u32, u16);

/// The rate and channel count a job's audio is written at: WebM's Opus is always 48 kHz.
pub(crate) fn written_format(cx: &Cx) -> (u32, u16) {
    // The rule the Render Queue's processed-audio prepare uses too.
    let sr = effectcraft_render::audio::processed_audio::written_audio_rate(cx.output);
    (sr, if cx.output.audio_channels == 1 { 1 } else { 2 })
}

#[cfg(test)]
thread_local! {
    /// Blocks mixed by this module (tests: a job without normalisation never mixes here).
    static RAW_MIXES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The raw mix (no normalisation) of `k` frames from sample `at`, in the written layout.
fn raw(cx: &Cx, at: i64, k: usize, sr: u32) -> Vec<f32> {
    #[cfg(test)]
    RAW_MIXES.with(|c| c.set(c.get() + 1));
    crate::encode::raw_mix(cx, crate::webm::block_start(at, sr), k, sr)
}

/// One progress call with the analysis stage; `Err(Cancelled)` when the callback says stop.
fn analysing(st: &mut State) -> Result<()> {
    let p = Progress { stage: Some(STAGE), ..st.snapshot() };
    if (st.progress)(&p) { Ok(()) } else { Err(ExportError::Cancelled) }
}

/// Gain (and limiter) applied to a contiguous run of blocks: what [`pull`] writes and what the
/// simulation passes measure, so both see the same samples.
struct Stream {
    channels: usize,
    /// The export span, in samples: `[start, end)`.
    start: i64,
    end: i64,
    gain: f32,
    limiter: Option<TruePeakLimiter>,
    /// Gained input frames fed to the limiter whose output hasn't come out yet (interleaved).
    delayed: VecDeque<f32>,
    /// The next output sample, once primed.
    cursor: i64,
    primed: bool,
    /// Output frames the limiter changed, and all limited output frames.
    active: u64,
    frames: u64,
}

impl Stream {
    /// Gained input over `[at, at + k)`: the raw mix inside the span, silence outside it.
    fn input(&self, at: i64, k: usize, raw: &mut dyn FnMut(i64, usize) -> Vec<f32>) -> Vec<f32> {
        let ch = self.channels;
        let mut out = vec![0.0f32; k * ch];
        let lo = at.max(self.start);
        let hi = at.saturating_add(k as i64).min(self.end);
        if hi > lo {
            let buf = raw(lo, (hi - lo) as usize);
            let off = usize::try_from(lo - at).unwrap_or(0) * ch;
            if let Some(dst) = out.get_mut(off..) {
                for (o, x) in dst.iter_mut().zip(buf) {
                    *o = x * self.gain;
                }
            }
        }
        out
    }

    /// `n` written frames from sample `at`. Returns whether the call was contiguous with the last.
    fn next(&mut self, at: i64, n: usize, raw: &mut dyn FnMut(i64, usize) -> Vec<f32>) -> (Vec<f32>, bool) {
        let ch = self.channels;
        let contiguous = !self.primed || at == self.cursor;
        let Some(lim) = self.limiter.as_ref().map(TruePeakLimiter::latency_samples) else {
            // Plain gain: exact and linear.
            let mut buf = raw(at, n);
            buf.iter_mut().for_each(|x| *x *= self.gain);
            self.cursor = at.saturating_add(n as i64);
            self.primed = true;
            return (buf, contiguous);
        };
        if !self.primed || at != self.cursor {
            // (Re)start at `at`: the lookahead is filled with the `lim` frames from `at` on.
            let mut pre = self.input(at, lim, raw);
            self.delayed.clear();
            self.delayed.extend(pre.iter().copied());
            if let Some(l) = self.limiter.as_mut() {
                l.reset();
                l.process(&mut pre);
            }
            self.primed = true;
        }
        let mut buf = self.input(at.saturating_add(lim as i64), n, raw);
        self.delayed.extend(buf.iter().copied());
        if let Some(l) = self.limiter.as_mut() {
            l.process(&mut buf);
        }
        // `buf` now holds the output for `[at, at + n)`; `delayed`'s front is its unlimited input.
        for frame in buf.chunks_exact(ch) {
            let changed = frame.iter().fold(false, |any, &o| any | (self.delayed.pop_front().unwrap_or(0.0) != o));
            self.active += u64::from(changed);
        }
        self.frames += n as u64;
        self.cursor = at.saturating_add(n as i64);
        (buf, contiguous)
    }

    fn limiter_share(&self) -> f64 {
        if self.frames == 0 { 0.0 } else { self.active as f64 / self.frames as f64 * 100.0 }
    }
}

/// The normalisation of one export's audio ([`prepare`] makes it, [`pull`] uses it).
pub(crate) struct Normaliser {
    key: Key,
    target: f64,
    ceiling: f64,
    gain_db: f64,
    capped: bool,
    stream: Stream,
    /// The written samples.
    meter_out: LoudnessMeter,
    reported: bool,
    noted_gap: bool,
    noted_key: bool,
}

/// Pass 1 and the simulation passes, then the [`Normaliser`] in `cx.loudness` (see the module docs).
pub(crate) fn prepare(cx: &Cx, st: &mut State) -> Result<()> {
    let norm = cx.output.loudness;
    let Some(target) = norm.target() else { return Ok(()) };
    let fmt = cx.output.format;
    if fmt.is_sequence() || fmt == OutputFormat::Gif || !crate::wants_audio(cx.job) {
        return Ok(());
    }
    let Some(comp) = cx.comp() else { return Ok(()) };
    let (sr, ch) = written_format(cx);
    let (a, b) = cx.settings.span(comp);
    let (start, end) = (a.to_units_floor(i64::from(sr)), b.to_units_floor(i64::from(sr)));
    if end <= start {
        return Ok(());
    }
    let dual_mono = ch == 1;
    let meter = || LoudnessMeter::new(sr, ch, dual_mono);
    let (Ok(mut m1), Ok(meter_out)) = (meter(), meter()) else {
        cx.note(format!("Loudness: {sr} Hz audio can't be measured; not normalised"));
        return Ok(());
    };
    // Pass 1: the raw mix, in one-second blocks.
    let mut at = start;
    while at < end {
        let k = (end - at).min(i64::from(sr)) as usize;
        m1.push(&raw(cx, at, k, sr));
        at += k as i64;
        analysing(st)?;
    }
    let first = m1.snapshot();
    let Some(i1) = first.integrated else {
        // Integrated loudness needs one 400 ms block over the gates.
        let why = if first.seconds < 0.4 { "too short to measure" } else { "silent" };
        cx.info(format!("Loudness: {why}, not normalised (target {target:.1} LUFS)"));
        return Ok(());
    };
    let max_gain = norm.max_gain_db;
    let mut gain_db = target - i1;
    let mut capped = false;
    if gain_db > max_gain {
        gain_db = max_gain;
        capped = true;
    }
    let tp1 = first.true_peak.unwrap_or(f64::NEG_INFINITY);
    let mut limiter_ceiling = None;
    if tp1 + gain_db > norm.true_peak - HEADROOM_DB {
        let mut c = norm.true_peak;
        for _ in 0..MAX_PASSES {
            let Some(sim) = simulate(cx, st, (sr, ch), (start, end), gain_db, c)? else { break };
            let mut again = false;
            if let Some(over) = sim.true_peak.map(|tp| tp - norm.true_peak).filter(|o| *o > 0.0) {
                c -= over;
                again = true;
            }
            if let Some(i2) = sim.integrated {
                let error = target - i2;
                if error.abs() > TOLERANCE_LU {
                    let want = (gain_db + error).min(max_gain);
                    capped |= gain_db + error > max_gain;
                    if (want - gain_db).abs() > 1e-9 {
                        gain_db = want;
                        again = true;
                    }
                }
            }
            if !again {
                break;
            }
        }
        limiter_ceiling = Some(c);
    }
    let limiter = match limiter_ceiling.map(|c| TruePeakLimiter::new(sr, ch, c, LOOKAHEAD_MS, RELEASE_MS)) {
        None => None,
        Some(Ok(l)) => Some(l),
        Some(Err(e)) => {
            cx.note(format!("Loudness: the limiter can't run ({e}); not normalised"));
            return Ok(());
        }
    };
    let stream = Stream {
        channels: usize::from(ch),
        start,
        end,
        gain: db_to_gain(gain_db),
        limiter,
        delayed: VecDeque::new(),
        cursor: start,
        primed: false,
        active: 0,
        frames: 0,
    };
    let n = Normaliser {
        key: (module(cx), sr, ch),
        target,
        ceiling: norm.true_peak,
        gain_db,
        capped,
        stream,
        meter_out,
        reported: false,
        noted_gap: false,
        noted_key: false,
    };
    *cx.loudness.lock().unwrap_or_else(|e| e.into_inner()) = Some(n);
    Ok(())
}

/// The linear factor of a gain in dB, as the plain-gain path multiplies by it.
pub(crate) fn db_to_gain(db: f64) -> f32 {
    10f64.powf(db / 20.0) as f32
}

/// A simulation pass: the span through the gain and a limiter at `ceiling`, measured. `None`
/// when the limiter can't be built for this rate / layout.
fn simulate(cx: &Cx, st: &mut State, (sr, ch): (u32, u16), (start, end): (i64, i64), gain_db: f64, ceiling: f64) -> Result<Option<Snapshot>> {
    let (Ok(limiter), Ok(mut meter)) = (TruePeakLimiter::new(sr, ch, ceiling, LOOKAHEAD_MS, RELEASE_MS), LoudnessMeter::new(sr, ch, ch == 1)) else {
        return Ok(None);
    };
    let mut s = Stream {
        channels: usize::from(ch),
        start,
        end,
        gain: db_to_gain(gain_db),
        limiter: Some(limiter),
        delayed: VecDeque::new(),
        cursor: start,
        primed: false,
        active: 0,
        frames: 0,
    };
    let mut at = start;
    while at < end {
        let k = (end - at).min(i64::from(sr)) as usize;
        let (out, _) = s.next(at, k, &mut |a, k| raw(cx, a, k, sr));
        meter.push(&out);
        at += k as i64;
        analysing(st)?;
    }
    Ok(Some(meter.snapshot()))
}

/// `encode::mix`'s hook: the normalised `n` frames from `start` when this export normalises
/// audio at `sr` in its written layout, else `None` (the caller mixes as usual).
pub(crate) fn pull(cx: &Cx, start: Tick, n: usize, sr: u32) -> Option<Vec<f32>> {
    let mut guard = cx.loudness.lock().unwrap_or_else(|e| e.into_inner());
    let norm = guard.as_mut()?;
    let (_, ch) = written_format(cx);
    if norm.key != (module(cx), sr, ch) {
        if !norm.noted_key {
            norm.noted_key = true;
            log::warn!(target: "effectcraft_export", "Loudness: audio asked for at {sr} Hz / {ch} channels, normalised at {} Hz / {} channels; written without normalisation", norm.key.1, norm.key.2);
        }
        return None;
    }
    let at = start.to_units_floor(i64::from(sr));
    let (out, contiguous) = norm.stream.next(at, n, &mut |a, k| raw(cx, a, k, sr));
    if !contiguous && norm.stream.limiter.is_some() && !norm.noted_gap {
        norm.noted_gap = true;
        let msg = format!("Loudness: the audio was written out of order at sample {at}; the limiter restarted there");
        log::warn!(target: "effectcraft_export", "{msg}");
        cx.info(msg);
    }
    // The second meter measures the written samples inside the span.
    let ch = usize::from(ch);
    let lo = usize::try_from(norm.stream.start.saturating_sub(at)).unwrap_or(0).min(n);
    let hi = usize::try_from(norm.stream.end.saturating_sub(at)).unwrap_or(0).min(n);
    if let Some(part) = out.get(lo * ch..hi * ch) {
        norm.meter_out.push(part);
    }
    if !norm.reported && at.saturating_add(n as i64) >= norm.stream.end {
        norm.reported = true;
        cx.info(report(norm));
    }
    Some(out)
}

/// The movie is written again from the span's start (Automatic's restart on
/// the software encoder after NVENC failed mid-export): the limiter starts over as on the first
/// attempt (no "out of order" note) and the written samples are measured once, not the failed
/// attempt's too.
pub(crate) fn rewind(cx: &Cx) {
    let mut guard = cx.loudness.lock().unwrap_or_else(|e| e.into_inner());
    let Some(norm) = guard.as_mut() else { return };
    let (_, sr, ch) = norm.key;
    if let Ok(m) = LoudnessMeter::new(sr, ch, ch == 1) {
        norm.meter_out = m;
    }
    let s = &mut norm.stream;
    s.delayed.clear();
    (s.cursor, s.primed, s.active, s.frames) = (s.start, false, 0, 0);
    norm.reported = false;
}

/// The note on what was written.
fn report(n: &Normaliser) -> String {
    let s = n.meter_out.snapshot();
    let v = |x: Option<f64>| x.map_or_else(|| "n/a".to_string(), |x| format!("{x:.1}"));
    let cap = if n.capped { format!(" (capped at {:+.1} dB)", n.gain_db) } else { String::new() };
    let limiter = if n.stream.limiter.is_some() { format!("limiter active {:.1} % of the time", n.stream.limiter_share()) } else { "limiter idle".to_string() };
    format!(
        "Loudness: {} LUFS integrated (target {:.1}), true peak {} dBTP (ceiling {:.1}), LRA {} LU, gain {:+.1} dB{cap}, {limiter}, measured before encoding",
        v(s.integrated),
        n.target,
        v(s.true_peak),
        n.ceiling,
        v(s.lra),
        n.gain_db
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use effectcraft_project::audio_mix::{LoudnessMode, LoudnessNorm};
    use effectcraft_project::render_queue::{AudioOutput, OutputModule, RenderSettings};
    use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
    use effectcraft_time::{FrameRate, TICKS_PER_SECOND};

    /// Footage whose audio is a 1 kHz tone at -20 dBFS, a function of the sample index.
    struct Tone;
    impl effectcraft_render::FootageSource for Tone {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<std::sync::Arc<effectcraft_raster::Image>> {
            None
        }
        fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let i0 = start.to_units_floor(i64::from(rate));
            Some((0..frames).flat_map(|i| [((i0 + i as i64) as f64 / f64::from(rate) * std::f64::consts::TAU * 1000.0).sin() as f32 * 0.1; 2]).collect())
        }
    }

    fn project() -> (Project, ItemId) {
        let mut p = Project::default();
        let comp = Comp::new(16, 16, FrameRate::new(24, 1), Tick::from_seconds_f64(2.0));
        let footage =
            Footage { path: "tone.wav".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(2.0), has_audio: true, ..Default::default() };
        let fid = p.add_item("tone.wav", Default::default(), None, ItemKind::Footage(footage));
        let mut comp = comp;
        let l = build::layer(&mut p, &comp, "tone", LayerSource::Footage { item: fid }, (0, 0), None);
        comp.layers.push(l);
        let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
        (p, cid)
    }

    fn prepared(om: &OutputModule) -> (usize, bool) {
        let (p, cid) = project();
        let settings = RenderSettings { time_span: effectcraft_project::render_queue::TimeSpan::LengthOfComp, ..Default::default() };
        let job = crate::Job {
            project: &p,
            footage: &Tone,
            expr: None,
            accel: None,
            comp: cid,
            settings: &settings,
            output: om,
            path: "out",
            sink: None,
            nested_switches: true,
            options: Default::default(),
        };
        let cx = Cx::new(&job);
        let mut progress = |_: &Progress| true;
        let mut st =
            State { t0: web_time::Instant::now(), total: 48, done: 0, progress: &mut progress, clock: None, footage: None, last_call: f64::NEG_INFINITY };
        RAW_MIXES.with(|c| c.set(0));
        prepare(&cx, &mut st).unwrap();
        let mixes = RAW_MIXES.with(|c| c.get());
        let installed = cx.loudness.lock().unwrap().is_some();
        (mixes, installed)
    }

    fn on(format: OutputFormat) -> OutputModule {
        let mut om = OutputModule::for_format(format);
        om.loudness = LoudnessNorm { mode: LoudnessMode::Target(-14.0), ..LoudnessNorm::default() };
        om
    }

    #[test]
    fn jobs_without_normalised_audio_never_mix() {
        // Off, audio off, an image sequence, a GIF: no analysis at all.
        let mut audio_off = on(OutputFormat::H264);
        audio_off.audio = AudioOutput::Off;
        for om in [OutputModule::for_format(OutputFormat::Wav), audio_off, on(OutputFormat::PngSequence), on(OutputFormat::Gif)] {
            assert_eq!(prepared(&om), (0, false), "{:?} / {:?}", om.format, om.audio);
        }
        // On: two seconds in one-second blocks, and a normaliser.
        assert_eq!(prepared(&on(OutputFormat::Wav)), (2, true));
    }

    /// The Render Queue prepares processed audio by the render crate's rule
    /// (`written_audio_rate`, `writes_audio`): for every format and setting it is what this crate
    /// writes (the WebM writers mix at `OPUS_RATE`, the movie writer at `audio_layout`'s rate,
    /// and `wants_audio` of a comp with sound).
    #[test]
    fn the_prepare_rule_is_what_the_export_writes() {
        use effectcraft_render::audio::processed_audio::{writes_audio, written_audio_rate};
        let (p, cid) = project();
        let settings = RenderSettings::default();
        for f in OutputFormat::ALL {
            for (rate, a) in [(44_100, AudioOutput::Auto), (4_000, AudioOutput::On), (400_000, AudioOutput::Off), (96_000, AudioOutput::Auto)] {
                let om = OutputModule { format: f, audio_sample_rate: rate, audio: a, ..OutputModule::for_format(f) };
                let job = crate::Job {
                    project: &p,
                    footage: &Tone,
                    expr: None,
                    accel: None,
                    comp: cid,
                    settings: &settings,
                    output: &om,
                    path: "out",
                    sink: None,
                    nested_switches: true,
                    options: Default::default(),
                };
                assert_eq!(writes_audio(&om), crate::wants_audio(&job), "{f:?} {a:?}");
                let want = if f == OutputFormat::WebM { crate::webm::OPUS_RATE } else { rate.clamp(8_000, 192_000) };
                assert_eq!(written_format(&Cx::new(&job)).0, want, "{f:?} at {rate}");
                assert_eq!(written_audio_rate(&om), want, "{f:?} at {rate}");
                if f.is_movie() && f != OutputFormat::WebM {
                    assert_eq!(crate::encode::audio_layout(&om).0, want, "{f:?}'s movie track at {rate}");
                }
            }
        }
    }

    /// Upstream G3 (34b894a2): the blocks `prepare` measures start on the same tick (and so on the
    /// same first sample) as the blocks the writers write.
    #[test]
    fn normaliser_blocks_match_writer_blocks() {
        let fps = FrameRate::new(30_000, 1001);
        for sr in [44_100u32, 48_000] {
            let r = i64::from(sr);
            for first_frame in [0i64, 1, 7, 1001, 29_970] {
                let span_start = fps.tick_of(first_frame);
                let start = span_start.to_units_floor(r);
                for k in 0..40i64 {
                    // prepare's k-th one-second block.
                    let sample = start + k * r;
                    let ours = crate::webm::block_start(sample, sr);
                    // encode.rs' movie writer (G3 as upstream inlines it).
                    let t = Tick::from_units(sample, r);
                    let writer = if t.to_units_floor(r) < sample { Tick(t.0.saturating_add(1)) } else { t };
                    assert_eq!(ours, writer, "{sr} Hz, block {k} from frame {first_frame}");
                    assert_eq!(ours.to_units_floor(r), sample, "{sr} Hz, block {k}: first sample");
                    // A writer block that starts at a 29.97 fps frame boundary.
                    let cursor = fps.tick_of(first_frame + k).to_units_floor(r);
                    assert_eq!(crate::webm::block_start(cursor, sr).to_units_floor(r), cursor);
                    if sr == crate::webm::OPUS_RATE {
                        // The Opus writers' start tick is the same at 48 kHz.
                        let opus = Tick(((cursor as i128 * TICKS_PER_SECOND as i128) / i128::from(sr)) as i64);
                        assert_eq!(crate::webm::block_start(cursor, sr), opus);
                    }
                }
            }
        }
    }

    /// The stream is block-split invariant: one call or many give the same samples, and a gap
    /// restarts the limiter instead of failing.
    #[test]
    fn the_stream_gives_the_same_samples_for_any_split() {
        let sr = 48_000u32;
        let signal = |a: i64, k: usize| -> Vec<f32> {
            (0..k)
                .flat_map(|i| {
                    let n = a + i as i64;
                    let v = if n % 4800 < 48 { 0.9 } else { ((n as f64) * 0.05).sin() as f32 * 0.2 };
                    [v, -v]
                })
                .collect()
        };
        let make = || Stream {
            channels: 2,
            start: 100,
            end: 100 + 30_000,
            gain: db_to_gain(6.0),
            limiter: Some(TruePeakLimiter::new(sr, 2, -1.0, LOOKAHEAD_MS, RELEASE_MS).unwrap()),
            delayed: VecDeque::new(),
            cursor: 100,
            primed: false,
            active: 0,
            frames: 0,
        };
        let mut one = make();
        let (whole, _) = one.next(100, 30_000, &mut |a, k| signal(a, k));
        let mut many = make();
        let mut parts = vec![];
        let mut at = 100;
        for k in [1usize, 71, 1601, 2000, 26_327] {
            let (b, contiguous) = many.next(at, k, &mut |a, k| signal(a, k));
            assert!(contiguous);
            parts.extend(b);
            at += k as i64;
        }
        assert_eq!(parts, whole);
        assert!(one.active > 0, "the clicks hit the ceiling");
        assert_eq!((one.active, one.frames), (many.active, many.frames));
        // A non-contiguous call is reported, not a panic.
        let (_, contiguous) = many.next(10, 5, &mut |a, k| signal(a, k));
        assert!(!contiguous);
    }
}
