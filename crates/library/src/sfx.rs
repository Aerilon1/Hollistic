//! The Library's sound effects, made by deterministic synthesis (nothing
//! downloaded, nothing third-party). Each sound is a pure function of its id: the same samples,
//! so the same WAV bytes, on every run. Mono, 16-bit, [`RATE`] Hz, peaking at -1 dBFS with a
//! 1 ms fade in and a 6 ms fade out so none of them clicks at either end.
//!
//! The building blocks are a seeded noise source, a state-variable filter whose cutoff can move
//! every sample (the whooshes and the riser), phase-accumulating oscillators (so a moving pitch
//! doesn't smear) and exponential decays.

use std::f64::consts::{PI, TAU};

/// The sample rate of every sound (the project's audio rate).
pub const RATE: u32 = 48_000;

/// The peak of every sound, as a fraction of full scale (-1 dBFS).
pub const PEAK: f64 = 0.891;

/// The peak of a background sound (-14 dBFS): it lies under the words.
pub const AMBIENT_PEAK: f64 = 0.2;

/// One sound of the Library.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sound {
    /// The id the commands and the file name use (`whoosh` → `whoosh.wav`).
    pub id: &'static str,
    pub name: &'static str,
    /// What it is for, one line.
    pub note: &'static str,
    pub seconds: f64,
    /// A background sound: its end runs into its start, so it repeats without a seam.
    pub ambient: bool,
}

/// Every sound, in the panel's order.
pub const SOUNDS: [Sound; 12] = [
    Sound { id: "whoosh", name: "Whoosh", note: "A wide air sweep for a cut or a move", seconds: 0.9, ambient: false },
    Sound { id: "swoosh", name: "Swoosh", note: "A quick bright swipe for a text or sticker entry", seconds: 0.5, ambient: false },
    Sound { id: "pop", name: "Pop", note: "A short bubble pop for a title or an emoji", seconds: 0.22, ambient: false },
    Sound { id: "ding", name: "Ding", note: "A bell for a notification or a right answer", seconds: 1.8, ambient: false },
    Sound { id: "riser", name: "Riser", note: "A rising tension build that stops on the beat", seconds: 2.4, ambient: false },
    Sound { id: "record-scratch", name: "Record Scratch", note: "A record stopping short, for the freeze-frame gag", seconds: 0.8, ambient: false },
    Sound { id: "click", name: "Click", note: "A small interface click", seconds: 0.07, ambient: false },
    Sound { id: "boom", name: "Boom", note: "A deep impact with a rumble tail", seconds: 2.0, ambient: false },
    Sound { id: "rain", name: "Rain", note: "Steady rain, to repeat under a scene", seconds: 20.0, ambient: true },
    Sound { id: "wind", name: "Wind", note: "Wind that rises and falls, to repeat under a scene", seconds: 24.0, ambient: true },
    Sound { id: "room", name: "Room", note: "The quiet of an empty room, so silence isn't dead", seconds: 16.0, ambient: true },
    Sound { id: "street", name: "Street", note: "A distant street with passing cars, to repeat under a scene", seconds: 24.0, ambient: true },
];

/// The sound called `id`.
pub fn find(id: &str) -> Option<&'static Sound> {
    SOUNDS.iter().find(|s| s.id == id)
}

/// The file name of a sound (`whoosh.wav`).
pub fn file_name(sound: &Sound) -> String {
    format!("{}.wav", sound.id)
}

/// A sound's samples (mono, [`RATE`] Hz, -1 .. 1).
pub fn render(sound: &Sound) -> Vec<f32> {
    let n = (sound.seconds * f64::from(RATE)).round() as usize;
    let mut v = match sound.id {
        "whoosh" => whoosh(n),
        "swoosh" => swoosh(n),
        "pop" => pop(n),
        "ding" => ding(n),
        "riser" => riser(n),
        "record-scratch" => record_scratch(n),
        "click" => click(n),
        "boom" => boom(n),
        "rain" => return seamless(rain(n + SEAM), n),
        "wind" => return seamless(wind(n + SEAM), n),
        "room" => return seamless(room(n + SEAM), n),
        "street" => return seamless(street(n + SEAM), n),
        _ => vec![0.0; n],
    };
    finish(&mut v)
}

/// A sound as a WAV file: PCM, mono, 16 bits, [`RATE`] Hz.
pub fn wav(sound: &Sound) -> Vec<u8> {
    wav_bytes(&render(sound), RATE)
}

/// The longest a background sound is made (10 minutes).
pub const LONGEST: f64 = 600.0;

/// A background sound at least `seconds` long, as a WAV file: the sound over and over, without a
/// seam ([`Sound::ambient`]; any other sound once). At most [`LONGEST`].
pub fn wav_for(sound: &Sound, seconds: f64) -> Vec<u8> {
    let one = render(sound);
    let n = if sound.ambient && seconds.is_finite() { (seconds.min(LONGEST) / sound.seconds).ceil().max(1.0) as usize } else { 1 };
    wav_bytes(&one.repeat(n), RATE)
}

/// Mono 16-bit PCM WAV bytes of `samples`.
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        let q = (f64::from(*s) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// FNV-1a 64 of `bytes` (the tests pin each WAV by it).
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

// ---------------------------------------------------------------- building blocks

/// A seeded xorshift64* noise source: white noise in -1 .. 1.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let r = x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        r as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// A topology-preserving state-variable filter (stable while its cutoff moves).
#[derive(Default)]
struct Svf {
    ic1: f64,
    ic2: f64,
}

/// One filter output: low-pass, band-pass and high-pass.
struct Bands {
    low: f64,
    band: f64,
    high: f64,
}

impl Svf {
    fn tick(&mut self, x: f64, cutoff: f64, q: f64) -> Bands {
        let g = (PI * cutoff.clamp(20.0, f64::from(RATE) * 0.45) / f64::from(RATE)).tan();
        let k = 1.0 / q.max(0.05);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        Bands { low: v2, band: v1, high: x - k * v1 - v2 }
    }
}

/// A sine oscillator whose frequency may change every sample.
#[derive(Default)]
struct Osc(f64);

impl Osc {
    fn tick(&mut self, hz: f64) -> f64 {
        self.0 = (self.0 + hz / f64::from(RATE)).fract();
        (TAU * self.0).sin()
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// `a` to `b` along a log scale (a pitch or a cutoff).
fn log_lerp(a: f64, b: f64, t: f64) -> f64 {
    (lerp(a.ln(), b.ln(), t)).exp()
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A fade over the last `secs` of `n` samples at sample `i` (1 before it, a
/// raised cosine to 0 at the end): the ding and the boom still rang at -20 dB at their ends, so
/// the 6 ms end fade cut them off (on the boom, inside one cycle of its 40 Hz tone: a thump).
fn tail(i: usize, n: usize, secs: f64) -> f64 {
    let len = (secs * f64::from(RATE)).max(1.0);
    let left = n.saturating_sub(i) as f64;
    if left >= len { 1.0 } else { 0.5 - 0.5 * (PI * left / len).cos() }
}

/// A soft clipper (rational, so it stays the same on every machine).
fn soft(x: f64) -> f64 {
    x / (1.0 + x.abs())
}

/// Fades the ends, scales to [`PEAK`] and converts to `f32`.
fn finish(v: &mut [f64]) -> Vec<f32> {
    let n = v.len();
    let fade_in = (f64::from(RATE) * 0.001) as usize;
    let fade_out = (f64::from(RATE) * 0.006) as usize;
    for (i, s) in v.iter_mut().enumerate() {
        if i < fade_in {
            *s *= i as f64 / fade_in as f64;
        }
        let left = n - 1 - i;
        if left < fade_out {
            *s *= 0.5 - 0.5 * (PI * left as f64 / fade_out as f64).cos();
        }
    }
    let peak = v.iter().fold(0.0f64, |m, s| m.max(s.abs()));
    let k = if peak > 1e-12 { PEAK / peak } else { 0.0 };
    v.iter().map(|s| (s * k) as f32).collect()
}

/// How much longer a background sound is made than it lasts: what runs over is blended into its
/// start (1.5 s).
const SEAM: usize = RATE as usize * 3 / 2;

/// The first `n` samples of `v`, with what follows them blended into the start (equal power), so
/// the last sample runs on into the first; scaled to [`AMBIENT_PEAK`].
fn seamless(v: Vec<f64>, n: usize) -> Vec<f32> {
    let (head, over) = v.split_at(n.min(v.len()));
    let mut out = head.to_vec();
    let len = over.len().max(1) as f64;
    for (i, (o, x)) in out.iter_mut().zip(over).enumerate() {
        let a = i as f64 / len * PI / 2.0;
        *o = *o * a.sin() + x * a.cos();
    }
    let peak = out.iter().fold(0.0f64, |m, s| m.max(s.abs()));
    let k = if peak > 1e-12 { AMBIENT_PEAK / peak } else { 0.0 };
    out.iter().map(|s| (s * k) as f32).collect()
}

/// Seconds at sample `i`.
fn secs(i: usize) -> f64 {
    i as f64 / f64::from(RATE)
}

// ---------------------------------------------------------------- the sounds

/// Filtered noise: a band sweeping up and back down 300 Hz .. 3.8 kHz under a swell that peaks
/// at 40 % of the length, with a darker low-passed layer for body.
fn whoosh(n: usize) -> Vec<f64> {
    let (mut noise, mut band, mut body) = (Noise(0x5eed_0001), Svf::default(), Svf::default());
    (0..n)
        .map(|i| {
            let u = i as f64 / n as f64;
            let sweep = (PI * u).sin().powf(1.3);
            let fc = log_lerp(300.0, 3800.0, sweep);
            let env = if u < 0.4 { smooth(u / 0.4) } else { 0.5 + 0.5 * (PI * (u - 0.4) / 0.6).cos() }.powf(1.5);
            let x = noise.next();
            let b = band.tick(x, fc, 1.4).band;
            let l = body.tick(x, fc * 0.45, 0.8).low;
            (b * 0.55 + l * 0.5) * env
        })
        .collect()
}

/// A quick bright swipe: a narrow band racing up 900 Hz .. 7 kHz with a fast attack and decay.
fn swoosh(n: usize) -> Vec<f64> {
    let (mut noise, mut band, mut air) = (Noise(0x5eed_0002), Svf::default(), Svf::default());
    (0..n)
        .map(|i| {
            let u = i as f64 / n as f64;
            let fc = log_lerp(900.0, 7000.0, smooth(u * 1.1));
            let env = smooth(u / 0.12) * (1.0 - u).powi(2);
            let x = noise.next();
            let b = band.tick(x, fc, 2.0).band;
            let h = air.tick(x, fc * 1.6, 0.7).high;
            (b * 0.5 + h * 0.25) * env
        })
        .collect()
}

/// A bubble pop: a sine falling 740 .. 220 Hz in about 20 ms, a little second harmonic, and a
/// 3 ms click of high-passed noise on the front.
fn pop(n: usize) -> Vec<f64> {
    let (mut noise, mut hp, mut o1, mut o2) = (Noise(0x5eed_0003), Svf::default(), Osc::default(), Osc::default());
    (0..n)
        .map(|i| {
            let t = secs(i);
            let hz = 220.0 + 520.0 * (-t / 0.018).exp();
            let amp = (-t / 0.045).exp();
            let body = (o1.tick(hz) + 0.2 * o2.tick(hz * 2.0)) * amp;
            let click = hp.tick(noise.next(), 2500.0, 0.7).high * (-t / 0.0015).exp() * 0.35;
            body + click
        })
        .collect()
}

/// A bell: inharmonic partials (1, 2, 2.76, 5.4, 8.93 times 1318.5 Hz) that decay faster the
/// higher they are, after a 1 ms strike, dying away over its last 0.6 s.
fn ding(n: usize) -> Vec<f64> {
    const PARTIALS: [(f64, f64, f64); 5] = [(1.0, 1.0, 0.9), (2.0, 0.5, 0.5), (2.76, 0.3, 0.3), (5.4, 0.15, 0.15), (8.93, 0.06, 0.08)];
    let mut oscs: Vec<Osc> = PARTIALS.iter().map(|_| Osc::default()).collect();
    (0..n)
        .map(|i| {
            let t = secs(i);
            let strike = smooth(t / 0.001);
            PARTIALS.iter().zip(oscs.iter_mut()).map(|((ratio, amp, decay), o)| o.tick(1318.5 * ratio) * amp * (-t / decay).exp()).sum::<f64>()
                * strike
                * tail(i, n, 0.6)
        })
        .collect()
}

/// A rising build: noise swept up 250 Hz .. 9 kHz and a three-sine tone climbing 110 .. 1100 Hz
/// with a tremolo that speeds up from 4 to 18 Hz, both swelling to the end, which stops short.
fn riser(n: usize) -> Vec<f64> {
    let (mut noise, mut band) = (Noise(0x5eed_0005), Svf::default());
    let (mut o1, mut o2, mut o3, mut trem) = (Osc::default(), Osc::default(), Osc::default(), Osc::default());
    (0..n)
        .map(|i| {
            let u = i as f64 / n as f64;
            let fc = log_lerp(250.0, 9000.0, u);
            let hiss = band.tick(noise.next(), fc, 3.0).band * u.powf(2.2);
            let hz = log_lerp(110.0, 1100.0, u);
            let tone = (o1.tick(hz) + 0.5 * o2.tick(hz * 2.0) + 0.33 * o3.tick(hz * 3.0)) * u.powf(2.5);
            let shiver = 1.0 - 0.35 * (0.5 + 0.5 * trem.tick(lerp(4.0, 18.0, u)));
            (hiss * 0.8 + tone * 0.35) * shiver
        })
        .collect()
}

/// A record scratched back and forth and then stopped: a buzzy saw read at the platter's speed
/// (forward, back, forward and slowing to a stop) with grit, band-limited to 200 Hz .. 6 kHz.
fn record_scratch(n: usize) -> Vec<f64> {
    let (mut noise, mut grit, mut hi, mut lo) = (Noise(0x5eed_0006), Svf::default(), Svf::default(), Svf::default());
    let mut phase = 0.0f64;
    (0..n)
        .map(|i| {
            let t = secs(i);
            let w = if t < 0.16 {
                2.6 * (PI * t / 0.16).sin()
            } else if t < 0.34 {
                2.0 * (PI * (t - 0.16) / 0.18).sin()
            } else {
                let s = t - 0.34;
                1.5 * smooth(s / 0.06) * (1.0 - ((s - 0.06) / 0.4).clamp(0.0, 1.0)).powf(1.4)
            };
            phase = (phase + w * 140.0 / f64::from(RATE)).rem_euclid(1.0);
            let saw: f64 = (1..=24).map(|k| (TAU * k as f64 * phase).sin() / k as f64).sum();
            let rough = 0.7 + 0.3 * grit.tick(noise.next(), 900.0, 0.7).low * 3.0;
            let gate = (w.abs() * 2.5).min(1.0);
            let x = (saw * 0.6 + noise.next() * 0.25) * rough * gate;
            hi.tick(lo.tick(x, 6000.0, 0.7).low, 200.0, 0.7).high
        })
        .collect()
}

/// A small interface click: a 1.6 kHz thump that dies in 4 ms and a burst of high noise.
fn click(n: usize) -> Vec<f64> {
    let (mut noise, mut hp, mut o) = (Noise(0x5eed_0007), Svf::default(), Osc::default());
    (0..n)
        .map(|i| {
            let t = secs(i);
            let thump = o.tick(lerp(900.0, 1600.0, (-t / 0.003).exp())) * (-t / 0.004).exp();
            let burst = hp.tick(noise.next(), 3000.0, 0.7).high * (-t / 0.0015).exp() * 0.6;
            thump + burst
        })
        .collect()
}

/// A deep impact: a sine falling 123 .. 38 Hz, a low rumble of filtered noise, and a thump of
/// noise on the front, pushed through a soft clipper for weight, dying away over its last 0.8 s.
fn boom(n: usize) -> Vec<f64> {
    let (mut noise, mut rumble, mut hp, mut o1, mut o2) = (Noise(0x5eed_0008), Svf::default(), Svf::default(), Osc::default(), Osc::default());
    (0..n)
        .map(|i| {
            let t = secs(i);
            let hz = 38.0 + 85.0 * (-t / 0.09).exp();
            let body = (o1.tick(hz) + 0.25 * o2.tick(hz * 2.0)) * (-t / 0.55).exp();
            let x = noise.next();
            let low = rumble.tick(x, 220.0, 0.7).low * (-t / 0.35).exp() * 0.8;
            let hit = hp.tick(x, 1200.0, 0.7).high * (-t / 0.006).exp() * 0.5;
            soft((body + low + hit) * 1.8) * tail(i, n, 0.8)
        })
        .collect()
}

/// Steady rain: a soft hiss over a darker wash, and drops close by (short bright taps at random
/// moments, some 60 a second).
fn rain(n: usize) -> Vec<f64> {
    let (mut noise, mut dice) = (Noise(0x5eed_0009), Noise(0x5eed_000a));
    let (mut hiss, mut air, mut wash, mut tap) = (Svf::default(), Svf::default(), Svf::default(), Svf::default());
    let (mut drop, mut pitch) = (0.0f64, 3000.0f64);
    (0..n)
        .map(|i| {
            let t = secs(i);
            let x = noise.next();
            let far = air.tick(hiss.tick(x, 1200.0, 0.6).high, 7000.0, 0.6).low;
            let low = wash.tick(x, 500.0, 0.6).band;
            let d = dice.next();
            if d > 1.0 - 2.0 * 60.0 / f64::from(RATE) {
                drop = drop.max(0.25 + 0.75 * dice.next().abs().powi(3));
                pitch = log_lerp(1800.0, 6500.0, dice.next().abs());
            }
            drop *= 0.996;
            let near = tap.tick(noise.next(), pitch, 3.0).band * drop;
            let swell = 1.0 + 0.12 * (TAU * t / 9.0).sin();
            (far * 0.45 + low * 0.35) * swell + near * 0.5
        })
        .collect()
}

/// Wind: low noise whose tone and loudness wander together, with a faint whistle at the gusts.
fn wind(n: usize) -> Vec<f64> {
    let (mut noise, mut body, mut whistle) = (Noise(0x5eed_000b), Svf::default(), Svf::default());
    (0..n)
        .map(|i| {
            let t = secs(i);
            let gust = 0.5 + 0.28 * (TAU * t / 11.0).sin() + 0.14 * (TAU * t / 4.7 + 1.0).sin() + 0.08 * (TAU * t / 1.9 + 2.0).sin();
            let x = noise.next();
            let low = body.tick(x, log_lerp(160.0, 750.0, gust), 0.9).low;
            let high = whistle.tick(x, log_lerp(500.0, 1100.0, gust), 6.0).band;
            low * (0.25 + 0.75 * gust) + high * 0.12 * gust * gust
        })
        .collect()
}

/// An empty room: very soft low noise with a little air on top.
fn room(n: usize) -> Vec<f64> {
    let (mut noise, mut low, mut air) = (Noise(0x5eed_000c), Svf::default(), Svf::default());
    (0..n)
        .map(|_| {
            let x = noise.next();
            low.tick(x, 180.0, 0.6).low + 0.05 * air.tick(x, 2500.0, 0.6).low
        })
        .collect()
}

/// A distant street: a steady low rumble, and cars that pass (a wider band of noise that swells,
/// brightens and dies away), one every few seconds.
fn street(n: usize) -> Vec<f64> {
    /// When each car is closest (s), how long it takes to pass (s) and how near it is.
    const CARS: [(f64, f64, f64); 6] = [(2.8, 1.3, 0.7), (7.1, 1.8, 0.45), (10.4, 1.1, 1.0), (14.9, 1.6, 0.55), (18.3, 1.2, 0.8), (22.4, 1.5, 0.5)];
    let (mut noise, mut rumble, mut tyres, mut engine) = (Noise(0x5eed_000d), Svf::default(), Svf::default(), Svf::default());
    (0..n)
        .map(|i| {
            let t = secs(i);
            let near: f64 = CARS.iter().map(|(at, wide, loud)| loud * (-((t - at) / wide).powi(2)).exp()).sum();
            let x = noise.next();
            let base = rumble.tick(x, 140.0, 0.7).low;
            let hum = engine.tick(x, 95.0, 4.0).band;
            let road = tyres.tick(x, log_lerp(350.0, 1100.0, near.min(1.0)), 0.7).band;
            base * 0.8 + near * (road * 0.3 + hum * 0.25)
        })
        .collect()
}
