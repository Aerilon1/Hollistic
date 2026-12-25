//! Where an export's time went. Each job has a [`Clock`] ([`crate::Cx`] owns
//! it): the frame workers add their render time and the time they waited for room in the
//! window, the writers time their own steps with a guard (`let _t = cx.time(Stage::Encode);`),
//! and the export thread adds the time it waited for the next frame. At the end the clock
//! becomes [`StageTimes`], with the footage source's decode counters from start to end: one
//! `Timings:` line in the render log and the app log, `Report::timings`, the Render Queue's
//! running bottleneck word and `effectcraft-cli render --timings`.
//!
//! Render times are summed across the worker threads; the export thread's steps (encode, audio,
//! mux, waiting) are wall time on that one thread.

use std::sync::Mutex;

use effectcraft_render::DecodeCounters;
use web_time::Instant;

/// One timed step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Rendering a frame (worker threads, summed).
    RenderBusy,
    /// A worker waiting for room in the window or for a render slot (summed).
    RenderIdle,
    /// Turning a rendered frame into the encoder's pixels (worker threads, summed).
    Pixels,
    /// Video encoding (export thread).
    Encode,
    /// The export thread waiting for the next frame in order.
    EncoderIdle,
    /// Mixing the comp's audio (export thread).
    AudioMix,
    /// Encoding audio (export thread).
    AudioEncode,
    /// Writing the container (export thread).
    Mux,
}

/// Seconds per stage of one export (see [`Stage`]), plus what the footage source decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageTimes {
    pub render_busy: f64,
    pub render_idle: f64,
    pub pixels: f64,
    pub encode: f64,
    pub encoder_idle: f64,
    pub audio_mix: f64,
    pub audio_encode: f64,
    pub mux: f64,
    /// The export's wall time.
    pub wall: f64,
    /// Threads the frames rendered on (the render times are summed over them).
    pub threads: usize,
    /// What the footage source decoded during the export (`None`: the source doesn't count).
    pub decode: Option<DecodeCounters>,
    /// The stream's window when the frames were 16-bit (`None`: 8-bit frames).
    pub deep_window: Option<usize>,
    /// Image sequences encode each frame on the frame workers: `encode` is then
    /// summed across them and already inside `pixels`, not the export thread's time.
    pub encode_on_workers: bool,
    /// Seconds the renders spent inside the footage source's frame reads, summed
    /// over threads (`decode` also counts read-ahead threads; this is what the frames waited).
    pub decode_wait: f64,
}

impl StageTimes {
    fn add(&mut self, stage: Stage, secs: f64) {
        let secs = if secs.is_finite() { secs.max(0.0) } else { 0.0 };
        let slot = match stage {
            Stage::RenderBusy => &mut self.render_busy,
            Stage::RenderIdle => &mut self.render_idle,
            Stage::Pixels => &mut self.pixels,
            Stage::Encode => &mut self.encode,
            Stage::EncoderIdle => &mut self.encoder_idle,
            Stage::AudioMix => &mut self.audio_mix,
            Stage::AudioEncode => &mut self.audio_encode,
            Stage::Mux => &mut self.mux,
        };
        *slot += secs;
    }

    /// The stages as (name, seconds) rows, in pipeline order (tables, JSON).
    pub fn rows(&self) -> [(&'static str, f64); 8] {
        [
            ("render", self.render_busy),
            ("renderIdle", self.render_idle),
            ("pixels", self.pixels),
            ("encode", self.encode),
            ("encoderIdle", self.encoder_idle),
            ("audioMix", self.audio_mix),
            ("audioEncode", self.audio_encode),
            ("mux", self.mux),
        ]
    }

    /// The share that limited the export, as one word: `decode-bound`, `render-bound`,
    /// `encode-bound` or `audio-bound`. When the export thread waited for frames more than it
    /// worked, the frames are the limit (decoding or rendering them, whichever took longer per
    /// thread); otherwise the export thread is (encoding and writing, or the audio).
    pub fn bottleneck(&self) -> &'static str {
        let threads = self.threads.max(1) as f64;
        // What the renders waited (decode-ahead threads decode off them); the
        // decode counter's seconds when that wasn't measured.
        let decode = if self.decode_wait > 0.0 { self.decode_wait } else { self.decode.map_or(0.0, |d| d.seconds) } / threads;
        let render = (self.render_busy / threads - decode).max(0.0);
        let audio = self.audio_mix + self.audio_encode;
        // A sequence's encode is per worker thread, inside `pixels`.
        let encode = if self.encode_on_workers { self.mux + self.pixels / threads } else { self.encode + self.mux + self.pixels / threads };
        let export_thread = audio + encode;
        if self.encoder_idle >= export_thread {
            if self.encode_on_workers && self.pixels / threads > render.max(decode) {
                "encode-bound"
            } else if decode > render {
                "decode-bound"
            } else {
                "render-bound"
            }
        } else if audio > encode {
            "audio-bound"
        } else {
            "encode-bound"
        }
    }

    /// The render log's and app log's line (after `Timings: `).
    pub fn line(&self) -> String {
        let mut s = format!(
            "render {:.2} s busy / {:.2} s idle on {} thread(s), pixels {:.2} s, encode {:.2} s, encoder idle {:.2} s, audio mix {:.2} s, audio encode {:.2} s, mux {:.2} s, wall {:.2} s",
            self.render_busy,
            self.render_idle,
            self.threads,
            self.pixels,
            self.encode,
            self.encoder_idle,
            self.audio_mix,
            self.audio_encode,
            self.mux,
            self.wall
        );
        if let Some(d) = self.decode {
            s.push_str(&format!(", decode {:.2} s ({} frame(s), {} file(s) opened, {} hardware-decoded)", d.seconds, d.decoded, d.opened, d.hardware));
            if d.ahead > 0 {
                s.push_str(&format!(", decode-ahead {} frame(s), {} read(s) found one", d.ahead, d.ahead_hits));
            }
        }
        if self.decode_wait > 0.0 {
            s.push_str(&format!(", decode wait {:.2} s", self.decode_wait));
        }
        if let Some(n) = self.deep_window {
            s.push_str(&format!(", 16-bit frames (window {n})"));
        }
        s.push_str(&format!(" — {}", self.bottleneck()));
        s
    }
}

/// The stage clocks of one export.
pub(crate) struct Clock {
    times: Mutex<StageTimes>,
    start: Option<DecodeCounters>,
}

impl Clock {
    /// A clock starting now; `start`: the footage source's counters now.
    pub(crate) fn new(start: Option<DecodeCounters>) -> Clock {
        Clock { times: Mutex::new(StageTimes::default()), start }
    }

    pub(crate) fn add(&self, stage: Stage, secs: f64) {
        self.times.lock().unwrap_or_else(|e| e.into_inner()).add(stage, secs);
    }

    /// The threads the frames render on (the largest count seen).
    pub(crate) fn set_threads(&self, n: usize) {
        let mut t = self.times.lock().unwrap_or_else(|e| e.into_inner());
        t.threads = t.threads.max(n);
    }

    /// The frames are 16-bit and the stream holds at most `window` of them.
    pub(crate) fn set_deep_window(&self, window: usize) {
        let mut t = self.times.lock().unwrap_or_else(|e| e.into_inner());
        t.deep_window = Some(t.deep_window.map_or(window, |w| w.max(window)));
    }

    /// The writer encodes on the frame workers ([`StageTimes::encode_on_workers`]).
    pub(crate) fn set_encode_on_workers(&self) {
        self.times.lock().unwrap_or_else(|e| e.into_inner()).encode_on_workers = true;
    }

    /// Times `stage` until the guard drops.
    pub(crate) fn time(&self, stage: Stage) -> StageGuard<'_> {
        StageGuard { clock: self, stage, t0: Instant::now() }
    }

    /// The times so far (`wall` and `decode` not filled in).
    pub(crate) fn snapshot(&self) -> StageTimes {
        *self.times.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The finished times: `wall` seconds, and what the source decoded since the start.
    pub(crate) fn finish(&self, wall: f64, now: Option<DecodeCounters>) -> StageTimes {
        let mut t = self.snapshot();
        t.wall = wall.max(0.0);
        t.threads = t.threads.max(1);
        t.decode = match (now, self.start) {
            (Some(n), Some(s)) => Some(n.since(&s)),
            _ => None,
        };
        t
    }
}

/// Adds the time from its creation to its drop to a stage ([`Clock::time`]).
pub(crate) struct StageGuard<'a> {
    clock: &'a Clock,
    stage: Stage,
    t0: Instant,
}

impl Drop for StageGuard<'_> {
    fn drop(&mut self) {
        self.clock.add(self.stage, self.t0.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_add_up_and_never_go_negative() {
        let c = Clock::new(None);
        c.add(Stage::Encode, 1.5);
        c.add(Stage::Encode, 0.5);
        c.add(Stage::Mux, -3.0);
        c.add(Stage::AudioMix, f64::NAN);
        {
            let _t = c.time(Stage::RenderBusy);
        }
        let t = c.finish(4.0, None);
        assert_eq!(t.encode, 2.0);
        assert_eq!(t.mux, 0.0);
        assert_eq!(t.audio_mix, 0.0);
        assert!(t.render_busy >= 0.0);
        assert_eq!(t.threads, 1);
        assert_eq!(t.wall, 4.0);
        assert!(t.rows().iter().all(|(_, v)| *v >= 0.0));
    }

    #[test]
    fn the_bottleneck_is_the_largest_share() {
        let base = StageTimes { threads: 4, wall: 10.0, ..Default::default() };
        // The export thread mostly waited for frames: rendering them is the limit.
        let render = StageTimes { render_busy: 36.0, encoder_idle: 8.0, encode: 2.0, ..base };
        assert_eq!(render.bottleneck(), "render-bound");
        // ... and most of the render time was decoding footage.
        let decode = StageTimes { decode: Some(DecodeCounters { seconds: 30.0, decoded: 240, ..Default::default() }), ..render };
        assert_eq!(decode.bottleneck(), "decode-bound");
        // The export thread was busy: encoding, or mixing and encoding audio.
        let encode = StageTimes { render_busy: 8.0, encoder_idle: 1.0, encode: 8.0, mux: 0.5, ..base };
        assert_eq!(encode.bottleneck(), "encode-bound");
        let audio = StageTimes { audio_mix: 6.0, audio_encode: 2.0, encode: 1.0, encoder_idle: 0.5, ..base };
        assert_eq!(audio.bottleneck(), "audio-bound");
    }

    /// An image sequence's encode runs on the 16 frame workers (summed, inside
    /// `pixels`): it was read as the export thread's time, so a render-bound PNG sequence said
    /// "encode-bound".
    #[test]
    fn a_sequence_encoded_on_the_workers_is_judged_per_thread() {
        let base = StageTimes { threads: 16, wall: 10.0, encoder_idle: 9.9, encode_on_workers: true, ..Default::default() };
        let render = StageTimes { render_busy: 128.0, pixels: 32.0, encode: 30.0, ..base };
        assert_eq!(render.bottleneck(), "render-bound");
        let encode = StageTimes { render_busy: 20.0, pixels: 140.0, encode: 135.0, ..base };
        assert_eq!(encode.bottleneck(), "encode-bound");
        let c = Clock::new(None);
        c.set_encode_on_workers();
        assert!(c.finish(1.0, None).encode_on_workers);
    }

    #[test]
    fn decode_counters_are_a_difference() {
        let start = DecodeCounters { decoded: 10, opened: 2, hardware: 0, seconds: 1.0, ahead: 4, ahead_hits: 3 };
        let c = Clock::new(Some(start));
        let t = c.finish(1.0, Some(DecodeCounters { decoded: 25, opened: 3, hardware: 5, seconds: 4.0, ahead: 10, ahead_hits: 7 }));
        assert_eq!(t.decode, Some(DecodeCounters { decoded: 15, opened: 1, hardware: 5, seconds: 3.0, ahead: 6, ahead_hits: 4 }));
        assert!(t.line().starts_with("render "), "{}", t.line());
        assert!(t.line().contains("15 frame(s)"));
        assert_eq!(c.finish(1.0, None).decode, None);
    }

    /// The timings line says when the frames were 16-bit, and in what window.
    #[test]
    fn deep_frames_are_noted_in_the_line() {
        let c = Clock::new(None);
        assert!(!c.finish(1.0, None).line().contains("16-bit"));
        c.set_deep_window(6);
        c.set_deep_window(4);
        let t = c.finish(1.0, None);
        assert_eq!(t.deep_window, Some(6));
        assert!(t.line().contains("16-bit frames (window 6)"), "{}", t.line());
    }
}
