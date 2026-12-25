//! Measuring a composition's mix: `audio.analyzeLoudness` and `audio.normalize`.
//!
//! The measuring itself is [`effectcraft_effects::loudness::LoudnessMeter`] (BS.1770-4 / EBU R128,
//! a mono signal counts as dual-mono). The analysis mixes the span in one-second
//! blocks addressed by sample index (as the export does, so the block starts never drift from
//! rounding times). through a fresh export chunk cache
//! ([`effectcraft_render::audio::mix_comp_cached`] over [`AudioChunks::for_export`]), as the export
//! and its loudness normaliser mix: the same mixdown the export writes, and each audio effect's
//! pre-roll runs once per chunk instead of before every block (a default Compressor's 8.2 s Auto
//! Release made the per-block measurement about 9× the mix work).

use effectcraft_effects::loudness::{LoudnessMeter, Snapshot};
use effectcraft_project::{Comp, ItemId, Project};
use effectcraft_render::audio::AudioChunks;
use effectcraft_render::{ExprHost, FootageSource};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::{Fault, Result};

/// The error text of a cancelled measurement: the same text as the engine's
/// `render_queue::CANCELLED`, which is how a job reports "cancelled" (the engine has a test that
/// the two are equal).
pub const CANCELLED: &str = "cancelled";

/// What an analysis measured.
pub struct Measured {
    pub snapshot: Snapshot,
    /// Short-term loudness at the end of every second (`curve: true`).
    pub curve: Vec<Option<f64>>,
}

/// The time of sample index `i` at `rate` Hz, rounded up when the tick grid cannot hold it, so
/// that the sample at the returned time is index `i` and not `i - 1` (as `export` does).
pub fn sample_start(i: i64, rate: u32) -> Tick {
    let t = Tick::from_units(i, i64::from(rate));
    if t.to_units_floor(i64::from(rate)) < i { Tick(t.0.saturating_add(1)) } else { t }
}

/// Measure `comp`'s mix over `[start, end)` at `rate` Hz. `progress(done, total)` (sample frames)
/// returns `false` to cancel, which ends with `Err(CANCELLED)`.
#[allow(clippy::too_many_arguments)]
pub fn measure(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp: ItemId,
    start: Tick,
    end: Tick,
    rate: u32,
    curve: bool,
    progress: &dyn Fn(u64, u64) -> bool,
) -> std::result::Result<Measured, String> {
    measure_in(project, footage, expr, comp, start, end, rate, curve, progress, &AudioChunks::for_export())
}

/// [`measure`] through the chunk cache `chunks` (tests read its `ChunkStats`).
#[allow(clippy::too_many_arguments)]
pub fn measure_in(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp: ItemId,
    start: Tick,
    end: Tick,
    rate: u32,
    curve: bool,
    progress: &dyn Fn(u64, u64) -> bool,
    chunks: &AudioChunks,
) -> std::result::Result<Measured, String> {
    // The mix is stereo: measured as two channels, no dual-mono weight.
    let mut meter = LoudnessMeter::new(rate, 2, false).map_err(|e| e.to_string())?;
    let first = start.to_units_floor(i64::from(rate));
    let last = end.to_units_floor(i64::from(rate));
    let total = (last - first).max(0) as u64;
    let mut curve_out = Vec::new();
    if !progress(0, total) {
        return Err(CANCELLED.to_string());
    }
    // Measurements hear the processed sound (cached audio effects built first).
    effectcraft_render::audio::processed_audio::prepare(project, footage, expr, &[(comp, start, end)], rate, &mut |_| {}, &|| !progress(0, total))?;
    let (mut cursor, mut done) = (first, 0u64);
    while cursor < last {
        let n = (last - cursor).min(i64::from(rate));
        let buf = effectcraft_render::audio::mix_comp_cached(project, footage, expr, comp, sample_start(cursor, rate), n as usize, rate, chunks);
        meter.push(&buf);
        cursor += n;
        done += n as u64;
        if curve {
            curve_out.push(meter.snapshot().short_term);
        }
        if !progress(done, total) {
            return Err(CANCELLED.to_string());
        }
    }
    Ok(Measured { snapshot: meter.snapshot(), curve: curve_out })
}

/// The analysis result as the command returns it.
pub fn result_json(m: &Measured, with_curve: bool) -> Value {
    let s = &m.snapshot;
    let mut v = json!({
        "integrated": s.integrated,
        "lra": s.lra,
        "truePeak": s.true_peak,
        "samplePeak": s.sample_peak,
        "maxMomentary": s.max_momentary,
        "maxShortTerm": s.max_short_term,
        "seconds": s.seconds,
    });
    if with_curve {
        v["curve"] = json!(m.curve);
    }
    v
}

fn fmt_lufs(v: Option<f64>) -> String {
    v.map_or_else(|| "silent".to_string(), |x| format!("{x:.1} LUFS"))
}

/// The toast of a finished analysis.
pub fn toast(s: &Snapshot) -> String {
    format!(
        "Loudness: {}, range {}, true peak {}",
        fmt_lufs(s.integrated),
        s.lra.map_or_else(|| "-".to_string(), |x| format!("{x:.1} LU")),
        s.true_peak.map_or_else(|| "-".to_string(), |x| format!("{x:.1} dBTP")),
    )
}

/// Which part of the comp `audio.analyzeLoudness` measures, as the command's parameters give it.
pub struct SpanRequest<'a> {
    /// `span`: `workArea`, `comp` or `custom`; `None`: `custom` when [`Self::bounds_given`], else `workArea`.
    pub span: Option<&'a str>,
    /// `start` or `end` is present in the parameters (even as `null`).
    pub bounds_given: bool,
    /// `start` / `end` in seconds.
    pub start: Option<f64>,
    pub end: Option<f64>,
}

/// The `[start, end)` an analysis measures: the request clamped to the comp; refused when empty.
pub fn analysis_span(comp: &Comp, req: &SpanRequest) -> Result<(Tick, Tick)> {
    let span = req.span.unwrap_or(if req.bounds_given { "custom" } else { "workArea" });
    let (start, end) = match span {
        "workArea" => comp.work_area,
        "comp" => (Tick::ZERO, comp.duration),
        "custom" => {
            let at = |v: Option<f64>, default: Tick| v.map_or(default, |x| Tick::from_seconds_f64(x.max(0.0)));
            (at(req.start, Tick::ZERO), at(req.end, comp.duration))
        }
        x => return Err(Fault::bad(format!("span: workArea|comp|custom, not `{x}`"))),
    };
    let (start, end) = (start.max(Tick::ZERO).min(comp.duration), end.max(Tick::ZERO).min(comp.duration));
    if end <= start {
        return Err(Fault::bad("the span to measure is empty"));
    }
    Ok((start, end))
}

/// The analysis rate: `rate` rounded and clamped to 8 kHz … 192 kHz, 48 kHz by default.
pub fn analysis_rate(rate: Option<f64>) -> u32 {
    rate.map_or(48_000, |r| r.round().clamp(8_000.0, 192_000.0) as u32)
}

/// What a finished analysis stores and returns (without the toast): the measured values plus the
/// comp, rate and span.
pub fn stored_result(m: &Measured, with_curve: bool, comp: ItemId, rate: u32, start: Tick, end: Tick) -> Value {
    let mut result = result_json(m, with_curve);
    result["comp"] = json!(comp.0);
    result["rate"] = json!(rate);
    result["start"] = json!(start.seconds());
    result["end"] = json!(end.seconds());
    result
}
