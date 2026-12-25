//! Recovering from a CUDA fault in the codecs without restarting EffectCraft.
//!
//! A fault in NVDEC's or NVENC's GPU work (`CUDA_ERROR_ILLEGAL_ADDRESS` and the other codes
//! [`sticky`] lists) is sticky: every later call in the process's one primary context reports it,
//! so before this every later decoder fell back to software and every NVENC session failed until
//! the app restarted. Now the first sticky result marks the context's generation faulted
//! ([`State::fault`]): sessions of that generation refuse further work at once (their owners
//! drop them: the media layer decodes the GOP in software, the export fails or Automatic restarts
//! in software), and the next session that opens resets the context (`cuDevicePrimaryCtxReset`
//! and a fresh retain, in `Cuda::open`) once no driver call is in flight and no encoder session
//! is open ([`State::next`]). A decoder left idle doesn't hold the reset up: it touches the
//! context's memory only inside its own calls, so after the reset it is just stale (refused,
//! its handles left alone). Encoders do hold it up: their page-locked picture is written outside
//! any call. A second fault within [`WINDOW`] of a reset turns the hardware codecs off for the
//! process (software from then on) and the log says why. This file is the bookkeeping, kept free
//! of driver calls so it is tested without a GPU.
//!
//! Hollistic: a session leaked after a stall ([`State::hold`]: the GPU may still run it) used to
//! keep the faulted context, and with it the hardware codecs, off until the app restarted: a
//! Windows GPU timeout (nvlddmkm event 153) 11 minutes into a 3½-hour export stalled a decoder,
//! faulted the context and left the rest of the export decoding and encoding in software. Such a
//! context is now left alone (never reset or destroyed, its handles never touched again) and the
//! codecs open a context of their own beside it ([`Next::Replace`], `cuCtxCreate`), at most
//! [`MAX_ABANDONED`] times per process.

use std::time::{Duration, Instant};

/// A second fault this soon after a reset keeps the hardware codecs off for the process.
pub const WINDOW: Duration = Duration::from_secs(60);

/// Hollistic: how many faulted contexts held by a stalled session may be left behind (each keeps
/// its memory until the app ends) before a further one keeps the codecs in software.
pub const MAX_ABANDONED: u32 = 2;

/// `CUDA_ERROR_ILLEGAL_ADDRESS`, what the test hook (`crate::inject_fault`) reports.
pub(crate) const ILLEGAL_ADDRESS: i32 = 700;

/// The CUDA driver results that leave the context unusable ("the process must be terminated
/// and relaunched", or for a primary context: reset): ECC uncorrectable (214), illegal address
/// (700), launch timeout (702), context destroyed (709), device assert (710), hardware stack
/// error, illegal instruction, misaligned address, invalid address space, invalid PC (714-718)
/// and launch failed (719).
pub(crate) fn sticky(code: i32) -> bool {
    matches!(code, 214 | 700 | 702 | 709 | 710 | 714..=719)
}

/// Which context a session or buffer was made in: each reset starts a new generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gen(pub u64);

/// What a session enters the context for: `Work` is refused once the generation faulted;
/// `Cleanup` (destroying what the session made) is allowed until the reset, after which there
/// is nothing left to destroy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Work,
    Cleanup,
}

/// A hardware session, counted per generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Decoder,
    Encoder,
}

/// What [`State::next`] says the next session open should do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Next {
    /// The context works.
    Healthy,
    /// Faulted and nothing uses it any more: reset it now.
    Reset,
    /// Hollistic: faulted and held by a stalled session (the GPU may still run it), nothing else
    /// in it: leave it as it is and open a new context beside it.
    Replace,
    /// Faulted, still in use (calls in flight, encoder sessions open): software for now.
    Wait(String),
    /// The hardware codecs are off for the process.
    Off(String),
}

/// The context's state, behind `Cuda`'s lock.
#[derive(Debug)]
pub(crate) struct State {
    /// The primary context's handle (`CUcontext`).
    pub ctx: usize,
    pub epoch: Gen,
    /// Threads inside a driver call section of `epoch` (a `CtxGuard` each; nested ones count too).
    pub in_flight: usize,
    decoders: usize,
    encoders: usize,
    /// Sessions of `epoch` leaked after a stall (the GPU may still run them): `epoch` is never reset.
    held: usize,
    /// What faulted in `epoch` (the first sticky result).
    fault: Option<String>,
    /// Sessions of `epoch` closed since the fault.
    ended: usize,
    last_reset: Option<Instant>,
    off: Option<String>,
    /// Successful resets in this process.
    pub resets: u64,
    /// Hollistic: the context was made by `cuCtxCreate` ([`Next::Replace`]), not the device's
    /// primary one: a reset destroys it and makes another.
    pub created: bool,
    /// Hollistic: faulted contexts left behind by [`Next::Replace`].
    abandoned: u32,
}

/// Hollistic: how [`State::reset_done`]'s new context came: the old one reset (or, for a created
/// one, destroyed and made again), or left behind beside a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fresh {
    Reset,
    Replace,
}

impl State {
    pub fn new(ctx: usize) -> State {
        State {
            ctx,
            epoch: Gen(0),
            in_flight: 0,
            decoders: 0,
            encoders: 0,
            held: 0,
            fault: None,
            ended: 0,
            last_reset: None,
            off: None,
            resets: 0,
            created: false,
            abandoned: 0,
        }
    }

    /// Whether a session of `epoch` may enter the context for `use_`.
    pub fn may_enter(&self, epoch: Gen, use_: Use) -> std::result::Result<(), String> {
        if epoch != self.epoch {
            return Err("CUDA: the GPU context was reset after a fault since this session opened".into());
        }
        match (&self.fault, use_) {
            (Some(what), Use::Work) => Err(format!("CUDA: the GPU context faulted earlier ({what})")),
            _ => Ok(()),
        }
    }

    /// A sticky result `what` at `now`. The first one of a generation marks it faulted; returns
    /// the log line when it turns the hardware codecs off (a fault within [`WINDOW`] of the last
    /// reset).
    pub fn fault(&mut self, what: &str, now: Instant) -> Option<String> {
        if self.fault.is_some() || self.off.is_some() {
            return None;
        }
        self.fault = Some(what.to_string());
        let since = self.last_reset.map(|t| now.saturating_duration_since(t))?;
        if since >= WINDOW {
            return None;
        }
        let why = format!("it faulted again ({what}) {} s after the last reset", since.as_secs());
        let line = format!("CUDA codecs: {why}; hardware decoding and encoding stay off until EffectCraft restarts (software from now on)");
        self.off = Some(why);
        Some(line)
    }

    /// What the next session open does.
    pub fn next(&self) -> Next {
        if let Some(why) = &self.off {
            return Next::Off(why.clone());
        }
        let Some(what) = &self.fault else { return Next::Healthy };
        if self.held > 0 && self.abandoned >= MAX_ABANDONED {
            return Next::Wait(format!(
                "CUDA: the GPU context faulted ({what}) and a stalled session may still run in it: no reset, hardware codecs stay in software"
            ));
        }
        if self.in_flight > 0 || self.encoders > 0 {
            return Next::Wait(format!(
                "CUDA: the GPU context faulted ({what}); it resets when {} encoder session(s) and {} call(s) in flight have ended",
                self.encoders, self.in_flight
            ));
        }
        if self.held > 0 { Next::Replace } else { Next::Reset }
    }

    /// The reset [`Next::Reset`] (or the new context [`Next::Replace`]) asked for came to `result`
    /// (the new context's handle, or why it failed): the log line.
    pub fn reset_done(&mut self, result: std::result::Result<usize, String>, how: Fresh, now: Instant) -> String {
        let what = self.fault.take().unwrap_or_else(|| "unknown".into());
        let sessions = format!("{} session(s) ended, {} idle decoder(s) left behind", self.ended, self.decoders);
        self.ended = 0;
        match result {
            Ok(ctx) => {
                self.ctx = ctx;
                self.epoch = Gen(self.epoch.0 + 1);
                (self.decoders, self.encoders, self.held) = (0, 0, 0);
                self.last_reset = Some(now);
                self.resets += 1;
                if how == Fresh::Replace {
                    self.created = true;
                    self.abandoned += 1;
                    return format!(
                        "CUDA codecs: the GPU context faulted ({what}); {sessions}; a stalled session holds it, so it is left as it is and a new context was made: hardware decoding and encoding resume"
                    );
                }
                format!("CUDA codecs: the GPU context faulted ({what}); {sessions}; context reset ok, hardware decoding and encoding resume")
            }
            Err(e) => {
                let line = format!(
                    "CUDA codecs: the GPU context faulted ({what}); {sessions}; context reset failed ({e}): hardware decoding and encoding stay off until EffectCraft restarts"
                );
                self.fault = Some(what);
                self.off = Some(format!("the context reset failed ({e})"));
                line
            }
        }
    }

    /// A session of the current generation opened.
    pub fn open(&mut self, kind: Kind) {
        match kind {
            Kind::Decoder => self.decoders += 1,
            Kind::Encoder => self.encoders += 1,
        }
    }

    /// A session of `epoch` closed (a stale one: nothing to count).
    pub fn close(&mut self, epoch: Gen, kind: Kind) {
        if epoch != self.epoch {
            return;
        }
        match kind {
            Kind::Decoder => self.decoders = self.decoders.saturating_sub(1),
            Kind::Encoder => self.encoders = self.encoders.saturating_sub(1),
        }
        if self.fault.is_some() {
            self.ended += 1;
        }
    }

    /// A session of `epoch` was leaked after a stall: that context is never reset (resetting it
    /// under a session the driver may still run is not safe).
    pub fn hold(&mut self, epoch: Gen) {
        if epoch == self.epoch {
            self.held += 1;
        }
    }

    /// Stalled sessions holding the current generation's reset off (tests).
    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.held
    }

    /// A session of `epoch` can't work any more (its context faulted or was reset since).
    pub fn lost(&self, epoch: Gen) -> bool {
        epoch != self.epoch || self.fault.is_some()
    }

    /// The current context faulted and hasn't been reset (or the codecs are off).
    pub fn faulted(&self) -> bool {
        self.fault.is_some() || self.off.is_some()
    }

    /// Why the hardware codecs are off for the process (`None`: they aren't).
    pub fn off(&self) -> Option<&str> {
        self.off.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, secs: u64) -> Instant {
        t0 + Duration::from_secs(secs)
    }

    /// The fault codes: the context-killing ones, not the recoverable ones (out of memory, launch
    /// out of resources, not ready, invalid value).
    #[test]
    fn only_context_killing_results_are_sticky() {
        for c in [214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719] {
            assert!(sticky(c), "{c}");
        }
        for c in [0, 1, 2, 100, 600, 701, 703, 720, 999] {
            assert!(!sticky(c), "{c}");
        }
    }

    /// A fault refuses the generation's work at once but lets its sessions clean up; the reset
    /// waits for calls in flight and open encoders, not idle decoders; afterwards the old
    /// generation is refused even for cleanup (its memory went with the reset) and the new one works.
    #[test]
    fn a_fault_ends_the_generation_and_the_reset_waits_for_encoders() {
        let t0 = Instant::now();
        let mut s = State::new(1);
        let g0 = s.epoch;
        s.open(Kind::Decoder);
        s.open(Kind::Decoder);
        s.open(Kind::Encoder);
        assert_eq!(s.next(), Next::Healthy);
        assert!(s.may_enter(g0, Use::Work).is_ok());
        s.in_flight = 1;
        assert_eq!(s.fault("cuvidMapVideoFrame: CUDA_ERROR_ILLEGAL_ADDRESS", at(t0, 10)), None, "the first fault doesn't turn the codecs off");
        assert!(s.faulted() && s.lost(g0));
        let e = s.may_enter(g0, Use::Work).unwrap_err();
        assert!(e.contains("ILLEGAL_ADDRESS"), "{e}");
        assert!(s.may_enter(g0, Use::Cleanup).is_ok(), "sessions still destroy their handles");
        assert!(matches!(s.next(), Next::Wait(w) if w.contains("1 encoder") && w.contains("1 call")));
        s.in_flight = 0;
        s.close(g0, Kind::Decoder);
        assert!(matches!(s.next(), Next::Wait(_)), "the encoder is still open");
        s.close(g0, Kind::Encoder);
        assert_eq!(s.next(), Next::Reset, "an idle decoder doesn't hold the reset up");
        let line = s.reset_done(Ok(2), Fresh::Reset, at(t0, 11));
        assert!(line.contains("ILLEGAL_ADDRESS") && line.contains("2 session(s) ended, 1 idle decoder(s) left behind") && line.contains("reset ok"), "{line}");
        assert_eq!((s.ctx, s.resets, s.next()), (2, 1, Next::Healthy));
        assert!(s.may_enter(g0, Use::Cleanup).is_err() && s.lost(g0), "the old generation is stale");
        assert!(s.may_enter(s.epoch, Use::Work).is_ok() && !s.lost(s.epoch));
        s.close(g0, Kind::Decoder);
        s.open(Kind::Encoder);
        s.fault("cuMemcpy2D (upload): CUDA_ERROR_LAUNCH_FAILED", at(t0, 200));
        assert!(matches!(s.next(), Next::Wait(w) if w.contains("1 encoder")), "a stale decoder's close counts nothing in the new generation");
    }

    /// A second fault within the window after a reset turns the codecs off for good, says why,
    /// and refuses every later open; one after the window resets again.
    #[test]
    fn a_second_fault_within_the_window_keeps_the_codecs_off() {
        let t0 = Instant::now();
        let mut s = State::new(1);
        s.fault("a", t0);
        s.reset_done(Ok(2), Fresh::Reset, t0);
        let line = s.fault("cuvidDecodePicture: CUDA_ERROR_ILLEGAL_ADDRESS", at(t0, 59)).unwrap();
        assert!(line.contains("59 s after the last reset") && line.contains("stay off"), "{line}");
        assert!(matches!(s.next(), Next::Off(w) if w.contains("cuvidDecodePicture")));
        assert!(s.off().is_some() && s.faulted());
        assert_eq!(s.fault("b", at(t0, 500)), None, "logged once");

        let mut s = State::new(1);
        s.fault("a", t0);
        s.reset_done(Ok(2), Fresh::Reset, t0);
        assert_eq!(s.fault("b", at(t0, 61)), None);
        assert_eq!(s.next(), Next::Reset, "outside the window: reset again");
        s.reset_done(Ok(3), Fresh::Reset, at(t0, 61));
        assert_eq!((s.resets, s.epoch, s.off()), (2, Gen(2), None));
    }

    /// A session leaked after a stall keeps its faulted context from being reset: the codecs
    /// open a new context beside it instead (once nothing else is in it), at most
    /// [`MAX_ABANDONED`] times; after that they stay in software. A stale hold counts nothing.
    #[test]
    fn a_stalled_session_gets_a_new_context_beside_it() {
        let t0 = Instant::now();
        let mut s = State::new(1);
        s.hold(Gen(7));
        s.fault("a", t0);
        assert_eq!(s.next(), Next::Reset, "a stale hold counts nothing");
        s.hold(s.epoch);
        s.open(Kind::Encoder);
        assert!(matches!(s.next(), Next::Wait(w) if w.contains("1 encoder")), "an open encoder still waits");
        s.close(s.epoch, Kind::Encoder);
        assert_eq!(s.next(), Next::Replace);
        let line = s.reset_done(Ok(2), Fresh::Replace, at(t0, 1));
        assert!(line.contains("left as it is") && line.contains("resume"), "{line}");
        assert!(s.created && s.ctx == 2 && s.next() == Next::Healthy && s.may_enter(s.epoch, Use::Work).is_ok());
        // Another stall and fault after the window: a second new context.
        s.hold(s.epoch);
        s.fault("b", at(t0, 100));
        assert_eq!(s.next(), Next::Replace);
        s.reset_done(Ok(3), Fresh::Replace, at(t0, 100));
        // A third: the budget is spent, software from now on.
        s.hold(s.epoch);
        s.fault("c", at(t0, 200));
        assert!(matches!(s.next(), Next::Wait(w) if w.contains("stalled session")));
        // A created context without a stalled session resets as usual (destroyed and made again).
        let mut s = State::new(1);
        s.hold(s.epoch);
        s.fault("a", t0);
        s.reset_done(Ok(2), Fresh::Replace, t0);
        s.fault("b", at(t0, 100));
        assert_eq!(s.next(), Next::Reset);
        s.reset_done(Ok(3), Fresh::Reset, at(t0, 100));
        assert!(s.created, "still not the primary context");
    }

    /// A reset that fails keeps the codecs off and says why; the first fault of a process has no
    /// window to be in.
    #[test]
    fn a_failed_reset_keeps_the_codecs_off() {
        let mut s = State::new(1);
        assert_eq!(s.fault("x", Instant::now()), None);
        let line = s.reset_done(Err("cuDevicePrimaryCtxReset: CUDA_ERROR_UNKNOWN".into()), Fresh::Reset, Instant::now());
        assert!(line.contains("reset failed (cuDevicePrimaryCtxReset: CUDA_ERROR_UNKNOWN)") && line.contains("stay off"), "{line}");
        assert!(matches!(s.next(), Next::Off(_)));
        assert_eq!((s.epoch, s.resets), (Gen(0), 0));
    }
}
