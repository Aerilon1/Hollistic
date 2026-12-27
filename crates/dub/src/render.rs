//! The dub's audio: each line spoken by a [`Synth`], sped up when it is too long for its room
//! (spoken again at a faster pace, which keeps the voice's pitch), placed at its time
//! ([`crate::plan::place`]) and mixed into one mono track at [`RATE`].

use crate::plan::{Line, place, room, speedup};
use crate::{MAX_SECONDS, RATE, Voice};

/// One line of a [`Synth::speak_lines`] request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineReq<'a> {
    pub text: &'a str,
    /// Its pace.
    pub speed: f64,
    /// The seconds it has before the next line: longer, it is spoken faster (up to
    /// [`crate::MAX_SPEEDUP`] times, at most [`FASTEST`]).
    pub room: f64,
}

/// A voice that speaks one line.
pub trait Synth: Send + Sync {
    /// `text` spoken by `voice` at `speed` (1 = normal pace, faster above), mono samples at
    /// [`RATE`]. Empty when there's nothing it can say.
    fn speak(&self, text: &str, voice: &Voice, speed: f64) -> Result<Vec<f32>, String>;

    /// Several lines at once, each `(samples, the pace it was spoken at)`: a line too long
    /// for its room spoken faster. A voice on the graphics card speaks them in one request and
    /// learns a line's length before speaking it (once); this default speaks them one by one
    /// and a long line twice, as before.
    fn speak_lines(&self, lines: &[LineReq], voice: &Voice) -> Result<Vec<(Vec<f32>, f64)>, String> {
        lines.iter().map(|l| speak_fitted(self, l, voice)).collect()
    }

    /// Where it spoke the last lines ("the graphics card", "the processor"), for the
    /// message; `None` when it doesn't say.
    fn spoken_on(&self) -> Option<String> {
        None
    }

    /// How many lines it takes per [`Synth::speak_lines`] call (progress and a cancel
    /// come between calls): one unless it speaks them together.
    fn batch(&self) -> usize {
        1
    }

    /// Hollistic: how many of them it speaks side by side, so a call with fewer leaves it
    /// waiting (the first call, and every call while lines come slowly, takes this many).
    fn side_by_side(&self) -> usize {
        1
    }
}

/// A line spoken at its pace, then again faster when it is too long for its room.
pub fn speak_fitted<S: Synth + ?Sized>(synth: &S, l: &LineReq, voice: &Voice) -> Result<(Vec<f32>, f64), String> {
    let mut a = synth.speak(l.text, voice, l.speed)?;
    let mut used = l.speed;
    let f = speedup(a.len() as f64 / f64::from(RATE), l.room);
    if f > 1.0 + 1e-6 {
        let faster = (l.speed * f).min(FASTEST);
        let b = synth.speak(l.text, voice, faster)?;
        if !b.is_empty() && b.len() < a.len() {
            a = b;
            used = faster;
        }
    }
    Ok((a, used))
}

/// The silence Kokoro leaves around a line, seconds (about 0.4 before and 0.6 after), less what
/// [`without_silence`] keeps: a line has that much more room than its words need.
pub const SPARE_ROOM: f64 = 0.7;

/// `samples` without the silence around the words, a breath kept (60 ms before, 150 ms after).
/// With it every line came half a second late, two sentences stood a second apart, and short
/// lines were hurried to fit.
pub fn without_silence(mut samples: Vec<f32>) -> Vec<f32> {
    let loud = |x: &f32| x.abs() > 0.01;
    let (Some(a), Some(b)) = (samples.iter().position(loud), samples.iter().rposition(loud)) else { return samples };
    let rate = RATE as usize;
    samples.truncate(b.saturating_add(rate * 15 / 100).saturating_add(1));
    samples.drain(..a.saturating_sub(rate * 6 / 100));
    samples
}

/// Seconds a line may take for the batches to grow (the graphics card is well under it).
const SLOW_LINE: f64 = 1.0;

/// The most lines one [`Synth::speak_lines`] call takes.
pub const BATCH: usize = 32;

/// The stand-in voice for tests: a quiet sine beep per line, 0.06 s per character divided by the
/// speed (at least 0.15 s).
pub struct Beep;

impl Beep {
    /// How long [`Beep`] speaks `text` at `speed` (seconds).
    pub fn seconds(text: &str, speed: f64) -> f64 {
        let speed = if speed.is_finite() && speed > 0.0 { speed } else { 1.0 };
        (0.06 * text.chars().count() as f64 / speed).max(0.15)
    }
}

impl Synth for Beep {
    fn speak(&self, text: &str, _voice: &Voice, speed: f64) -> Result<Vec<f32>, String> {
        let n = (Beep::seconds(text, speed) * f64::from(RATE)).round() as usize;
        let fade = (RATE as usize / 100).max(1);
        Ok((0..n)
            .map(|i| {
                let edge = (i.min(n - 1 - i) as f32 / fade as f32).min(1.0);
                0.3 * edge * (std::f32::consts::TAU * 440.0 * i as f32 / RATE as f32).sin()
            })
            .collect())
    }
}

/// Where one line went.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// Its index in the lines.
    pub line: usize,
    /// Its start (seconds on the timeline).
    pub at: f64,
    /// How long it is spoken (seconds).
    pub seconds: f64,
    /// The pace it was spoken at.
    pub speed: f64,
}

/// The dub: `samples` (mono, [`RATE`]) start at `start` seconds on the timeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rendered {
    pub start: f64,
    pub samples: Vec<f32>,
    pub placed: Vec<Placed>,
}

impl Rendered {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(RATE)
    }
}

/// What [`render`] says when `progress` asked it to stop.
pub const CANCELLED: &str = "cancelled";

/// Kokoro's fastest pace.
const FASTEST: f64 = 2.0;

/// Speak `lines` (cleaned, in time order) with `voice` at `speed` and mix them into one track.
/// A line too long for its room ([`room`]) is spoken again up to [`crate::MAX_SPEEDUP`] faster;
/// lines are placed with [`place`]. `progress(done, total)` is asked before each line and returns
/// false to stop (`Err(CANCELLED)`).
pub fn render(lines: &[Line], voice: &Voice, speed: f64, synth: &dyn Synth, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<Rendered, String> {
    if lines.is_empty() {
        return Err("there are no English lines to speak".into());
    }
    let speed = if speed.is_finite() { speed.clamp(0.5, FASTEST) } else { 1.0 };
    let n = lines.len();
    let mut clips: Vec<(Vec<f32>, f64)> = Vec::with_capacity(n);
    let mut total = 0.0;
    // In batches (one request each on the graphics card), progress between them. They start at one
    // line and grow while lines come quickly: on the processor a full batch takes minutes, and
    // the progress stood at 0 % all that time (and Cancel waited for it).
    let mut size = synth.side_by_side().clamp(1, BATCH);
    let mut i = 0;
    while i < n {
        if !progress(i, n) {
            return Err(CANCELLED.into());
        }
        let end = (i + size.min(synth.batch().clamp(1, BATCH))).min(n);
        let began = std::time::Instant::now();
        let reqs: Vec<LineReq> = (i..end).filter_map(|k| lines.get(k).map(|l| LineReq { text: &l.text, speed, room: room(lines, k) })).collect();
        let got = synth.speak_lines(&reqs, voice)?;
        if got.len() != reqs.len() {
            return Err(format!("the voice spoke {} lines of {}", got.len(), reqs.len()));
        }
        if began.elapsed().as_secs_f64() < SLOW_LINE * reqs.len() as f64 {
            size = (size * 4).min(BATCH);
        }
        for (a, used) in got {
            total += a.len() as f64 / f64::from(RATE);
            if total > MAX_SECONDS {
                return Err(format!("the dub would be longer than {} minutes: dub a shorter part", MAX_SECONDS / 60.0));
            }
            clips.push((a, used));
        }
        i = end;
    }
    let lens: Vec<f64> = clips.iter().map(|(a, _)| a.len() as f64 / f64::from(RATE)).collect();
    let at = place(lines, &lens);
    let spoken: Vec<usize> = (0..n).filter(|i| lens.get(*i).is_some_and(|x| *x > 0.0)).collect();
    if spoken.is_empty() {
        return Err("the voice had nothing to say for these lines".into());
    }
    let start = spoken.iter().filter_map(|i| at.get(*i)).copied().fold(f64::INFINITY, f64::min);
    let end = spoken.iter().filter_map(|i| Some(at.get(*i)? + lens.get(*i)?)).fold(f64::NEG_INFINITY, f64::max);
    let span = end - start;
    if !(span.is_finite() && span > 0.0) {
        return Err("the dub has no length".into());
    }
    if span > MAX_SECONDS {
        return Err(format!("the dub would be longer than {} minutes: dub a shorter part", MAX_SECONDS / 60.0));
    }
    let mut out = vec![0f32; (span * f64::from(RATE)).ceil() as usize + 1];
    let mut placed = vec![];
    // Hollistic: each line's samples are freed once mixed (the lines and the track were all
    // held at once: twice the dub's size at the end of a 90-minute one).
    for (i, (a, used)) in clips.into_iter().enumerate() {
        let Some(t) = at.get(i).filter(|_| spoken.binary_search(&i).is_ok()) else { continue };
        let off = ((t - start) * f64::from(RATE)).round().max(0.0) as usize;
        for (o, x) in out.iter_mut().skip(off).zip(&a) {
            *o += if x.is_finite() { *x } else { 0.0 };
        }
        placed.push(Placed { line: i, at: *t, seconds: lens.get(i).copied().unwrap_or(0.0), speed: used });
    }
    // Overlapping lines add up: keep clear of clipping.
    let peak = out.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak > 0.98 {
        let g = 0.98 / peak;
        out.iter_mut().for_each(|x| *x *= g);
    }
    progress(n, n);
    Ok(Rendered { start, samples: out, placed })
}

/// `samples` (mono) as a 16-bit PCM WAV file at `rate`.
pub fn wav_bytes(samples: &[f32], rate: u32) -> Result<Vec<u8>, String> {
    let mut b = Vec::with_capacity(44usize.saturating_add(samples.len().saturating_mul(2)));
    write_wav(&mut b, 0, samples, rate)?;
    Ok(b)
}

/// Hollistic: `silence` zero samples then `samples` (mono) as a 16-bit PCM WAV file at `rate`,
/// written to `w` a block at a time ([`wav_bytes`]'s bytes, without a copy of the dub or a buffer
/// of the whole file). Returns the bytes written.
pub fn write_wav(w: &mut dyn std::io::Write, silence: usize, samples: &[f32], rate: u32) -> Result<u64, String> {
    const TOO_LONG: &str = "the audio is too long for a WAV file";
    let data = u32::try_from(silence.saturating_add(samples.len()).saturating_mul(2)).map_err(|_| TOO_LONG.to_string())?;
    let riff = data.checked_add(36).ok_or(TOO_LONG)?;
    let io = |e: std::io::Error| format!("can't write the WAV file: {e}");
    let mut head = Vec::with_capacity(44);
    head.extend_from_slice(b"RIFF");
    head.extend_from_slice(&riff.to_le_bytes());
    head.extend_from_slice(b"WAVEfmt ");
    head.extend_from_slice(&16u32.to_le_bytes());
    head.extend_from_slice(&1u16.to_le_bytes()); // PCM
    head.extend_from_slice(&1u16.to_le_bytes()); // mono
    head.extend_from_slice(&rate.to_le_bytes());
    head.extend_from_slice(&rate.saturating_mul(2).to_le_bytes());
    head.extend_from_slice(&2u16.to_le_bytes());
    head.extend_from_slice(&16u16.to_le_bytes());
    head.extend_from_slice(b"data");
    head.extend_from_slice(&data.to_le_bytes());
    w.write_all(&head).map_err(io)?;
    const BLOCK: usize = 32 * 1024;
    let mut block = Vec::with_capacity(BLOCK * 2);
    let zeros = std::iter::repeat_n(0i16, silence);
    let pcm = samples.iter().map(|x| if x.is_finite() { (x.clamp(-1.0, 1.0) * 32767.0).round() as i16 } else { 0 });
    for v in zeros.chain(pcm) {
        block.extend_from_slice(&v.to_le_bytes());
        if block.len() >= BLOCK * 2 {
            w.write_all(&block).map_err(io)?;
            block.clear();
        }
    }
    w.write_all(&block).map_err(io)?;
    Ok(44 + u64::from(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::clean;
    use crate::{MAX_DELAY, MAX_SPEEDUP, VOICES};

    fn v() -> &'static Voice {
        &VOICES[0]
    }

    #[test]
    fn lines_land_at_their_times() {
        let lines = clean(vec![Line::new(1.0, 2.0, "hello"), Line::new(4.0, 5.0, "there"), Line::new(9.0, 10.0, "end")]);
        let r = render(&lines, v(), 1.0, &Beep, &mut |_, _| true).unwrap();
        assert_eq!(r.start, 1.0);
        assert_eq!(r.placed.iter().map(|p| p.at).collect::<Vec<_>>(), [1.0, 4.0, 9.0]);
        assert!(r.placed.iter().all(|p| p.speed == 1.0), "short lines fit");
        // Sound where each line is, silence between.
        let at = |t: f64| r.samples.get(((t - r.start + 0.1) * RATE as f64) as usize).copied().unwrap_or(0.0).abs();
        let loud = |t: f64| (0..200).any(|k| r.samples.get(((t - r.start + 0.05) * RATE as f64) as usize + k).is_some_and(|x| x.abs() > 0.05));
        assert!(loud(1.0) && loud(4.0) && loud(9.0));
        assert_eq!(at(6.0), 0.0);
        assert!((r.seconds() - (9.0 + Beep::seconds("end", 1.0) - 1.0)).abs() < 0.01);
    }

    #[test]
    fn a_long_line_is_spoken_faster_but_no_faster_than_the_limit() {
        // 30 characters: 1.8 s at normal speed, 1.5 s of room: needs 1.2x.
        let text = "a".repeat(30);
        let lines = clean(vec![Line::new(0.0, 1.4, &text), Line::new(1.5, 2.0, "b")]);
        let r = render(&lines, v(), 1.0, &Beep, &mut |_, _| true).unwrap();
        assert!((r.placed[0].speed - 1.2).abs() < 1e-6, "{:?}", r.placed);
        assert!(r.placed[0].seconds <= 1.5 + 1e-3);
        // Far too long: capped, and it overlaps the next line slightly (that one waits at most MAX_DELAY).
        let text = "a".repeat(100);
        let lines = clean(vec![Line::new(0.0, 1.4, &text), Line::new(1.5, 2.0, "b")]);
        let r = render(&lines, v(), 1.0, &Beep, &mut |_, _| true).unwrap();
        assert!((r.placed[0].speed - MAX_SPEEDUP).abs() < 1e-6);
        assert!(r.placed[1].at <= 1.5 + MAX_DELAY + 1e-9);
        assert!(r.samples.iter().all(|x| x.abs() <= 0.98 + 1e-6));
    }

    #[test]
    fn the_users_speed_is_kept_and_sanitised() {
        let lines = clean(vec![Line::new(0.0, 5.0, "hello there")]);
        let r = render(&lines, v(), 1.2, &Beep, &mut |_, _| true).unwrap();
        assert_eq!(r.placed[0].speed, 1.2);
        let r = render(&lines, v(), f64::NAN, &Beep, &mut |_, _| true).unwrap();
        assert_eq!(r.placed[0].speed, 1.0);
    }

    #[test]
    fn stopping_and_nothing_to_say() {
        let lines = clean(vec![Line::new(0.0, 1.0, "a"), Line::new(2.0, 3.0, "b")]);
        let mut asked = 0;
        let e = render(&lines, v(), 1.0, &Beep, &mut |i, _| {
            asked += 1;
            i < 1
        });
        assert_eq!(e.unwrap_err(), CANCELLED);
        assert_eq!(asked, 2);
        assert!(render(&[], v(), 1.0, &Beep, &mut |_, _| true).is_err());
        struct Mute;
        impl Synth for Mute {
            fn speak(&self, _: &str, _: &Voice, _: f64) -> Result<Vec<f32>, String> {
                Ok(vec![])
            }
        }
        assert!(render(&lines, v(), 1.0, &Mute, &mut |_, _| true).is_err());
    }

    /// A voice that speaks lines together gets them in batches, each with its room, and
    /// speaks a long one once at the faster pace; the dub is the one the line-by-line voice makes.
    #[test]
    fn a_batching_voice_speaks_each_line_once() {
        use std::sync::Mutex;
        struct Card {
            calls: Mutex<Vec<usize>>,
            spoken: Mutex<usize>,
        }
        impl Synth for Card {
            fn speak(&self, text: &str, voice: &Voice, speed: f64) -> Result<Vec<f32>, String> {
                *self.spoken.lock().unwrap() += 1;
                Beep.speak(text, voice, speed)
            }
            fn speak_lines(&self, lines: &[LineReq], voice: &Voice) -> Result<Vec<(Vec<f32>, f64)>, String> {
                self.calls.lock().unwrap().push(lines.len());
                lines
                    .iter()
                    .map(|l| {
                        // Its length first (cheap), then one pass at the pace that fits.
                        let f = speedup(Beep::seconds(l.text, l.speed), l.room);
                        let pace = if f > 1.0 + 1e-6 { (l.speed * f).min(FASTEST) } else { l.speed };
                        Ok((self.speak(l.text, voice, pace)?, pace))
                    })
                    .collect()
            }
            fn batch(&self) -> usize {
                4
            }
        }
        let text = "a".repeat(30);
        let mut raw: Vec<Line> = (0..10).map(|i| Line::new(i as f64 * 3.0, i as f64 * 3.0 + 2.0, "hello there")).collect();
        raw.push(Line::new(30.0, 31.4, &text));
        raw.push(Line::new(31.5, 32.0, "b"));
        let lines = clean(raw);
        let card = Card { calls: Mutex::new(vec![]), spoken: Mutex::new(0) };
        let a = render(&lines, v(), 1.0, &card, &mut |_, _| true).unwrap();
        assert_eq!(*card.calls.lock().unwrap(), vec![1, 4, 4, 3], "one line first, for the progress");
        assert_eq!(*card.spoken.lock().unwrap(), lines.len(), "each line once");
        let b = render(&lines, v(), 1.0, &Beep, &mut |_, _| true).unwrap();
        assert_eq!(a.placed, b.placed);
        assert_eq!(a.samples.len(), b.samples.len());
    }

    #[test]
    fn the_silence_around_a_line_goes_and_the_words_stay() {
        let rate = RATE as usize;
        let mut x = vec![0.001f32; rate / 2];
        x.extend(vec![0.5; rate]);
        x.extend(vec![0.0; rate / 5]); // a pause inside
        x.extend(vec![-0.5; rate]);
        x.extend(vec![0.0; rate]);
        let y = without_silence(x);
        assert_eq!(y.iter().filter(|v| v.abs() > 0.4).count(), 2 * rate);
        assert!((y.len() as f64 / rate as f64 - (2.2 + 0.21)).abs() < 0.01, "{}", y.len());
        assert_eq!(without_silence(vec![0.0; 10]).len(), 10);
        assert!(without_silence(vec![]).is_empty());
    }

    #[test]
    fn the_wav_is_16_bit_mono() {
        let b = wav_bytes(&[0.0, 1.0, -2.0, f32::NAN], 24_000).unwrap();
        assert_eq!(b.len(), 44 + 8);
        assert_eq!(&b[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([b[24], b[25], b[26], b[27]]), 24_000);
        assert_eq!(i16::from_le_bytes([b[46], b[47]]), 32767);
        assert_eq!(i16::from_le_bytes([b[48], b[49]]), -32767);
        assert_eq!(i16::from_le_bytes([b[50], b[51]]), 0);
    }

    /// Hollistic: the streamed WAV is the padded track's bytes, across block boundaries too.
    #[test]
    fn the_streamed_wav_is_the_padded_tracks_bytes() {
        let samples: Vec<f32> = (0..70_001).map(|i| ((i % 97) as f32 / 48.0) - 1.0).collect();
        for silence in [0usize, 3, 40_000] {
            let mut padded = vec![0f32; silence];
            padded.extend_from_slice(&samples);
            let want = wav_bytes(&padded, RATE).unwrap();
            let mut got = vec![];
            assert_eq!(write_wav(&mut got, silence, &samples, RATE).unwrap(), want.len() as u64);
            assert_eq!(got, want, "silence {silence}");
        }
    }
}
