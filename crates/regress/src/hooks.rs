//! The Rust checks of the golden workflows (`{"hook": name, "args": …}` in a
//! checkpoint's `checks`), and [`runner`], the runner every entry point uses (`cpu`, `bless`, the
//! gate's CPU tier and `tests/cpu_tier.rs`): these hooks plus the workflow rows of
//! `known-failures.json`.
//!
//! | hook | checks |
//! |---|---|
//! | `edit_list` | the barcode of every frame, the tone and level of every 10 ms window and the samples at hard cuts against an edit list written out by hand from the workflow's steps (not read back from the engine) |
//! | `blend` | frames of a dissolve or a fade are monotone blends of two colours |
//! | `audio_blocks` | the comp mixed in short blocks (preview) equals one block (export), bit for bit |
//! | `same_as` | this checkpoint rendered exactly what an earlier one did (undo / redo) |
//! | `cadence` | a retimed drawing sequence: every drawing appears, in order, in-betweens between their neighbours (`blend: false` for real interpolation) |
//! | `upscale` | the comp is `factor`× larger, the upscale stand-in ran, every frame shows the same source frame |
//! | `upscale_fx` | a layer with AI Upscale against the same layer without it: within n levels (stand-in), or sharper (model) |
//! | `captions` | the caption words, their text and start times |
//! | `caption_blocks` | a word's caption lasts at least n frames; words share a caption |
//! | `caption_overlap` | a page overlaps the next (a transition): two captions on screen mid-overlap |
//! | `movie` | an exported movie: frame count, decoded PSNR against the comp |
//! | `export_video` | an export read back through the footage path: length, size, the barcode of every frame, PSNR / SSIM of sampled frames against the plate, optional bitrate range |
//! | `export_alpha` | the import's alpha equals the plate's half-transparent band and is opaque elsewhere |
//! | `export_codes` | the gradient strip carries little of the 8-bit staircase against the plate's (HEVC Main10 keeps more than 8 bits); `eightBit`: a control fed 8 bits carries most of it |
//! | `export_audio` | the import's stereo mix against the plate's: 1 LSB (PCM) or STFT spectral distance (AAC, Opus), the tone of each channel, the click's alignment |
//! | `streaming_serial` | the comp exported (in memory) by the streaming pipeline, with fewer workers, and by the serial batches (`set_render_overlap(false)`) is the same bytes, per format |
//! | `drawings` | Flow Retime's kept drawings are the fixture's: every drawing's first frame, and other frames only inside a hold |
//!
//! The dialogue and round-trip checks (`dialogue_*`, `roundtrip`) and the
//! `autosave_folder` hook step live in [`crate::checks`].
//!
//! Each hook's arguments are documented on its function.

use image::RgbaImage;
use serde_json::Value;

use crate::compare;
use crate::known;
use crate::media::FrameId;
use crate::workflow::{Check, HookCtx, RenderOut, Runner};

/// The runner with every hook registered and the workflow rows of `known-failures.json`.
pub fn runner() -> Result<Runner, String> {
    let path = crate::proc::root().join("crates").join("regress").join("known-failures.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = Runner::new();
    r.set_known(known::load(&text)?);
    r.register("edit_list", edit_list)
        .register("blend", blend)
        .register("audio_blocks", audio_blocks)
        .register("same_as", same_as)
        .register("cadence", cadence)
        .register("upscale", upscale)
        .register("upscale_fx", upscale_fx)
        .register("captions", captions)
        .register("caption_blocks", caption_blocks)
        .register("caption_overlap", caption_overlap)
        .register("movie", movie)
        .register("export_video", export_video)
        .register("export_alpha", export_alpha)
        .register("export_codes", export_codes)
        .register("export_audio", export_audio)
        .register("export_loudness", export_loudness)
        .register("streaming_serial", streaming_serial)
        .register("drawings", drawings)
        // W3 dialogue-scene and W5 roundtrip-undo (crate::checks).
        .register("dialogue_captions", crate::checks::dialogue::captions)
        .register("dialogue_speakers", crate::checks::dialogue::speakers)
        .register("dialogue_cut", crate::checks::dialogue::cut)
        .register("dialogue_mix", crate::checks::dialogue::mix)
        .register("dialogue_export", crate::checks::dialogue::export)
        .register("no_words_over_music", crate::checks::dialogue::no_words_over_music)
        .register("voice_isolation", crate::checks::dialogue::voice_isolation)
        .register("voice_isolation_real", crate::checks::dialogue::voice_isolation_real)
        .register("roundtrip", crate::checks::roundtrip::roundtrip)
        .register("determinism", crate::checks::signature::determinism)
        .register("sequence_match", crate::checks::sequence::sequence_match)
        .register("cutout_iou", crate::checks::cutout::cutout_iou)
        .register("cutout_jf", crate::checks::cutout::cutout_jf)
        .register("beat_markers", crate::checks::beats::beat_markers)
        .register_step("autosave_folder", crate::checks::roundtrip::autosave_folder)
        .register_step("audio_layers", crate::checks::dialogue::audio_layers)
        .register_step("reader_takes", crate::checks::dialogue::reader_takes)
        .register_step("music_bed", crate::checks::dialogue::music_bed)
        .register_step("mix_wavs", crate::checks::dialogue::mix_wavs);
    Ok(r)
}

// ---------------------------------------------------------------- small helpers

fn fail(name: &str, detail: impl Into<String>) -> Vec<Check> {
    vec![Check::structure(name, false, detail)]
}

/// `[n, d]` (or a plain number `n`) as a fraction.
fn ratio(v: Option<&Value>, default: (i128, i128)) -> Option<(i128, i128)> {
    match v {
        None | Some(Value::Null) => Some(default),
        Some(Value::Array(a)) => {
            let (n, d) = (a.first()?.as_i64()?, a.get(1)?.as_i64()?);
            (d != 0).then_some((i128::from(n), i128::from(d)))
        }
        Some(x) => x.as_i64().map(|n| (i128::from(n), 1)),
    }
}

fn ranges(v: Option<&Value>) -> Vec<(i64, i64)> {
    v.and_then(Value::as_array).into_iter().flatten().filter_map(|r| Some((r.get(0)?.as_i64()?, r.get(1)?.as_i64()?))).collect()
}

fn rgb(v: Option<&Value>) -> Option<[f64; 3]> {
    let a = v?.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
}

fn db(x: f64) -> f64 {
    if x <= 1e-12 { -120.0 } else { 20.0 * x.log10() }
}

// ---------------------------------------------------------------- edit_list

/// One clip of an edit list: comp frames `[from, to)` show clip `clip`'s source at
/// `(k − start) / fps × speed` seconds.
struct Segment {
    from: i64,
    to: i64,
    clip: u32,
    /// Source frame rate.
    src_fps: (i128, i128),
    /// The comp frame where source time 0 would be.
    start: i64,
    /// Source seconds per comp second (a 150 % stretch is 2/3). negative when the
    /// clip is reversed (Time-Reverse is -1): the numerator carries the sign, the denominator is
    /// positive.
    speed: (i128, i128),
    /// A reversed segment (negative `speed`): the source frame comp frame `start`
    /// shows, i.e. the frame at the out point minus one comp frame.
    last: i64,
    tone: f64,
    gain_db: f64,
    /// A held frame: every comp frame of the segment shows this source frame.
    hold: Option<i64>,
    /// No sound while the segment lasts (a held frame's sound ends with its clip).
    silent: bool,
    why: String,
}

impl Segment {
    fn parse(v: &Value) -> Option<Segment> {
        Some(Segment {
            from: v.get("from")?.as_i64()?,
            to: v.get("to")?.as_i64()?,
            clip: v.get("clip")?.as_u64()? as u32,
            src_fps: ratio(v.get("srcFps"), (0, 1)).filter(|r| r.0 > 0)?,
            start: v.get("start").and_then(Value::as_i64).unwrap_or(0),
            // A negative speed is a reversed clip (it names the frame its in point shows).
            speed: ratio(v.get("speed"), (1, 1)).filter(|r| r.0 != 0).map(|(n, d)| if d < 0 { (-n, -d) } else { (n, d) })?,
            last: match v.get("last").and_then(Value::as_i64) {
                Some(l) => l,
                None if ratio(v.get("speed"), (1, 1)).is_some_and(|(n, d)| (n < 0) != (d < 0)) => return None,
                None => 0,
            },
            tone: v.get("tone").and_then(Value::as_f64).unwrap_or(0.0),
            gain_db: v.get("gainDb").and_then(Value::as_f64).unwrap_or(0.0),
            hold: v.get("hold").and_then(Value::as_i64),
            silent: v.get("silent").and_then(Value::as_bool).unwrap_or(false),
            why: v.get("why").and_then(Value::as_str).unwrap_or_default().to_string(),
        })
    }

    /// The source frame comp frame `k` shows (exact: floor of a fraction).
    fn source_frame(&self, k: i64, fps: (i128, i128)) -> i64 {
        if let Some(h) = self.hold {
            return h;
        }
        // (k − start) × (fps.d / fps.n) × (speed.n / speed.d) × (src.n / src.d)
        let num = i128::from(k - self.start) * fps.1 * self.speed.0.abs() * self.src_fps.0;
        let den = fps.0 * self.speed.1 * self.src_fps.1;
        let ahead = num.div_euclid(den.max(1)) as i64;
        // reversed: the frames run down from `last` (Time-Reverse shows source frame `last − (k − in)`).
        // Exact at |speed| 1 (sequence-edit's reversed clip). At another speed
        // the frame shown depends on where inside frame `last` the in point's source time falls:
        // stretched, then reversed, it falls half a comp frame in and this count matches the
        // engine; reversed, then stretched, it falls on the frame's start and the engine shows
        // one frame less on every other comp frame. Check such a clip against a render first.
        if self.speed.0 < 0 { self.last - ahead } else { ahead }
    }

    /// The tone's frequency in the output (a reversed clip's pitch is its tone times |speed|).
    fn pitch(&self) -> f64 {
        self.tone * self.speed.0.abs() as f64 / self.speed.1 as f64
    }
}

/// `{"hook": "edit_list", "args": {fps: [n, d], segments: [{from, to, clip, srcFps: [n, d], start,
/// speed?: [n, d] (negative: reversed, with `last`: the source frame comp frame `start` shows),
/// tone (Hz), gainDb?, hold? (a source frame shown throughout), silent? (no
/// sound: a held frame), why}], anyVideo?: [[from, to]…], anyAudio?: [[from, to]…],
/// amplitude (the sources' peak), hardCuts?: [frame…], edge? (s, default 0.01)}}`.
///
/// - **frames**: every rendered frame's barcode is (source frame, clip) of the segment that owns
///   it, or nothing outside every segment; `anyVideo` frames (dissolves, fades) are left to the
///   `blend` hook.
/// - **tones**: each 10 ms window wholly inside a segment (more than `edge` from its ends, outside
///   `anyAudio`) carries the segment's pitch (`tone × speed`, which `render.audio.tones` must
///   list); windows outside every segment are silent.
/// - **levels**: each segment's RMS is within ±0.5 dB of `amplitude × gain / √2`, and no sample
///   is above `amplitude × gain`.
/// - **cuts**: around each hard cut (± 5 ms), no sample is louder than the louder clip and no
///   step is larger than what the clips' own tones and the de-click ramps
///   (5 ms ramps, tested in `render/src/audio_resample.rs`) allow ([`cut_step_limit`]):
///   no doubled audio, no click.
fn edit_list(cx: &mut HookCtx<'_>) -> Vec<Check> {
    edit_list_checks(cx.args, cx.render)
}

/// The largest sample-to-sample step a hard cut between two clips may have. Each
/// side ramps over 5 ms (`1/240` of its level per sample at 48 kHz) and otherwise follows its
/// own tone, whose steepest step is `level × 2π × pitch / rate`; the sides don't overlap (the
/// outgoing sound is silent at the cut when the incoming starts). A silent or absent side
/// (`level` 0) allows nothing. `slack` covers the f32 rounding and the ramp's exact shape.
fn cut_step_limit(rate: f64, before: (f64, f64), after: (f64, f64)) -> f64 {
    let side = |(level, pitch): (f64, f64)| level * (std::f64::consts::TAU * pitch / rate + 1.0 / (0.005 * rate));
    side(before).max(side(after)) * 1.1 + 1e-3
}

fn edit_list_checks(a: &Value, render: &RenderOut) -> Vec<Check> {
    let Some(fps) = ratio(a.get("fps"), (0, 1)).filter(|r| r.0 > 0 && r.1 > 0) else { return fail("edit list", "args.fps: [n, d]") };
    let raw: Vec<&Value> = a.get("segments").and_then(Value::as_array).into_iter().flatten().collect();
    let segs: Vec<Segment> = raw.iter().copied().filter_map(Segment::parse).collect();
    if segs.is_empty() {
        return fail("edit list", "args.segments: no segment could be read");
    }
    // A segment that can't be read (a reversed one without `last`, say)
    // fails by name instead of leaving its frames to an "expected no barcode" elsewhere.
    if let Some(i) = raw.iter().position(|v| Segment::parse(v).is_none()) {
        return fail("edit list", format!("args.segments[{i}] could not be read (from, to, clip, srcFps; a negative speed needs last)"));
    }
    let any_v = ranges(a.get("anyVideo"));
    let any_a = ranges(a.get("anyAudio"));
    let owner = |k: i64| segs.iter().rev().find(|s| s.from <= k && k < s.to);
    let mut out = vec![];

    // Frames.
    let show = |id: Option<FrameId>| id.map_or("no barcode".to_string(), |f| format!("clip {} source frame {}", f.tag, f.frame));
    let mut bad = None;
    let mut judged = 0;
    for (k, got) in render.frames.iter().zip(&render.barcodes) {
        if any_v.iter().any(|(x, y)| x <= k && k < y) {
            continue;
        }
        judged += 1;
        let seg = owner(*k);
        let want = seg.map(|s| FrameId::new(s.source_frame(*k, fps).max(0) as u32, s.clip));
        if want != *got && bad.is_none() {
            let why = seg.map_or(String::new(), |s| format!(" [{}]", s.why));
            bad = Some(format!("comp frame {k}: expected {}, got {}{why}", show(want), show(*got)));
        }
    }
    out.push(match bad {
        Some(b) => Check::structure("edit list frames", false, b),
        None => Check::structure("edit list frames", true, format!("{judged} frames as the edit list says")),
    });

    // Audio.
    let Some(au) = &render.audio else {
        out.push(Check::structure("edit list audio", false, "the checkpoint renders no audio (render.audio)"));
        return out;
    };
    let rate = f64::from(au.rate);
    let secs = |k: i64| k as f64 * fps.1 as f64 / fps.0 as f64;
    let edge = a.get("edge").and_then(Value::as_f64).unwrap_or(0.01);
    let any_a_s: Vec<(f64, f64)> = any_a.iter().map(|(x, y)| (secs(*x), secs(*y))).collect();
    let free = |t0: f64, t1: f64| !any_a_s.iter().any(|(x, y)| t0 < *y && t1 > *x);
    let mut bad = None;
    let mut judged = 0;
    for (i, got) in au.tones.iter().enumerate() {
        let (t0, t1) = (i as f64 * 0.01, (i + 1) as f64 * 0.01);
        if !free(t0, t1) {
            continue;
        }
        let inside = segs.iter().rev().find(|s| secs(s.from) - edge <= t0 && t1 <= secs(s.to) + edge);
        let want = match inside {
            Some(s) if s.silent && secs(s.from) + edge <= t0 && t1 <= secs(s.to) - edge => None,
            Some(s) if secs(s.from) + edge <= t0 && t1 <= secs(s.to) - edge => {
                let p = s.pitch();
                match au.freqs.iter().position(|f| (f - p).abs() < 1.0) {
                    Some(ix) => Some(ix),
                    None => {
                        out.push(Check::structure("edit list tones", false, format!("render.audio.tones lacks {p:.2} Hz ([{}])", s.why)));
                        return out;
                    }
                }
            }
            // Near a segment's end: not judged.
            Some(_) => continue,
            // Outside every segment: silence (and nothing near an edge of one).
            None if segs.iter().any(|s| (t0 - secs(s.to)).abs() < edge || (t1 - secs(s.from)).abs() < edge) => continue,
            None => None,
        };
        judged += 1;
        if *got != want && bad.is_none() {
            let name = |v: Option<usize>| v.and_then(|x| au.freqs.get(x)).map_or("none".to_string(), |f| format!("{f:.1} Hz"));
            let why = inside.map_or(String::new(), |s| format!(" [{}]", s.why));
            bad = Some(format!("{t0:.2} s: {} (expected {}){why}", name(*got), name(want)));
        }
    }
    out.push(match bad {
        Some(b) => Check::structure("edit list tones", false, b),
        None => Check::structure("edit list tones", true, format!("{judged} windows carry their clip's pitch")),
    });

    let amp = a.get("amplitude").and_then(Value::as_f64).unwrap_or(0.3);
    let mut bad = None;
    for s in segs.iter().filter(|s| !s.silent) {
        let (t0, t1) = (secs(s.from) + edge, secs(s.to) - edge);
        // The span outside `anyAudio`: its longest free run.
        let mut runs: Vec<(f64, f64)> = vec![(t0, t1)];
        for (x, y) in &any_a_s {
            runs = runs.into_iter().flat_map(|(p, q)| [(p, q.min(*x)), (p.max(*y), q)]).filter(|(p, q)| q - p > 0.02).collect();
        }
        let Some((p, q)) = runs.into_iter().max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0))) else { continue };
        let (i0, i1) = (((p * rate).ceil() as usize).min(au.mono.len()), ((q * rate).floor() as usize).min(au.mono.len()));
        let Some(x) = au.mono.get(i0..i1).filter(|x| !x.is_empty()) else { continue };
        let g = amp * 10f64.powf(s.gain_db / 20.0);
        let rms = (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64).sqrt();
        let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let want = db(g / std::f64::consts::SQRT_2);
        if bad.is_none() && ((db(rms) - want).abs() > 0.5 || f64::from(peak) > g * 1.01 + 1e-3) {
            bad = Some(format!("{p:.2}–{q:.2} s: RMS {:.2} dB, peak {peak:.3} (expected {want:.2} dB, peak ≤ {g:.3}) [{}]", db(rms), s.why));
        }
    }
    out.push(match bad {
        Some(b) => Check::structure("edit list levels", false, b),
        None => Check::structure("edit list levels", true, format!("{} clips at their levels", segs.len())),
    });

    let cuts: Vec<i64> = a.get("hardCuts").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_i64).collect();
    if !cuts.is_empty() {
        let mut bad = None;
        for k in &cuts {
            let level = |s: Option<&Segment>| s.filter(|s| !s.silent).map_or(0.0, |s| amp * 10f64.powf(s.gain_db / 20.0));
            let (before, after) = (level(owner(k - 1)), level(owner(*k)));
            // Each side's pitch (`tone × |speed|`) sets how steep its own tone is.
            let pitch = |s: Option<&Segment>| s.map_or(0.0, Segment::pitch);
            let limit = cut_step_limit(rate, (before, pitch(owner(k - 1))), (after, pitch(owner(*k))));
            let c = (secs(*k) * rate).round() as usize;
            let w = (0.005 * rate) as usize;
            let (i0, i1) = (c.saturating_sub(w), (c + w).min(au.mono.len()));
            let peak = au.mono.get(i0..i1).map_or(0.0, |x| x.iter().fold(0.0f32, |m, v| m.max(v.abs())));
            let step = compare::max_step(&au.mono, i0, i1);
            if bad.is_none() && (f64::from(peak) > before.max(after) * 1.01 + 1e-3 || f64::from(step) > limit) {
                bad = Some(format!("cut at comp frame {k} ({:.3} s): peak {peak:.3} (≤ {:.3}), step {step:.4} (≤ {limit:.4})", secs(*k), before.max(after)));
            }
        }
        out.push(match bad {
            Some(b) => Check::structure("edit list cuts", false, b),
            None => Check::structure("edit list cuts", true, format!("{} hard cuts without a spike", cuts.len())),
        });
    }
    out
}

// ---------------------------------------------------------------- blend

/// The background cells of a frame signature (16×9): rows 1–3 of the two right-hand columns,
/// clear of the barcode (row 0, left), the frame number (centre) and the colour bars (bottom).
const BG_CELLS: [usize; 6] = [16 + 14, 16 + 15, 32 + 14, 32 + 15, 48 + 14, 48 + 15];

fn bg_colour(sig: &compare::Signature) -> [f64; 3] {
    let mut c = [0.0; 3];
    for i in BG_CELLS {
        if let Some(p) = sig.get(i) {
            for k in 0..3 {
                c[k] += f64::from(p[k]) / BG_CELLS.len() as f64;
            }
        }
    }
    c
}

/// `{"hook": "blend", "args": {name?, ranges: [{from, to, a: [r, g, b], b: [r, g, b], why}]}}`:
/// over comp frames `[from, to)` the background goes from colour `a` to colour `b` as a blend
/// whose fraction rises on every frame (a dissolve; a fade has `b` black). Each frame's fraction
/// is the projection of its background on `b − a`; it must stay within 0–1, rise strictly, and
/// the background must stay within 12 levels of the blend line (the blend may run in linear
/// light).
fn blend(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let name = cx.args.get("name").and_then(Value::as_str).unwrap_or("blend").to_string();
    let rs: Vec<&Value> = cx.args.get("ranges").and_then(Value::as_array).into_iter().flatten().collect();
    if rs.is_empty() {
        return fail(&name, "args.ranges: none");
    }
    let mut notes = vec![];
    for r in rs {
        let (Some(from), Some(to), Some(ca), Some(cb)) =
            (r.get("from").and_then(Value::as_i64), r.get("to").and_then(Value::as_i64), rgb(r.get("a")), rgb(r.get("b")))
        else {
            return fail(&name, format!("bad range {r}"));
        };
        let why = r.get("why").and_then(Value::as_str).unwrap_or_default();
        let d = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
        let dd: f64 = d.iter().map(|x| x * x).sum();
        if dd < 1.0 {
            return fail(&name, format!("{why}: a and b are the same colour"));
        }
        let mut ts = vec![];
        for (k, sig) in cx.render.frames.iter().zip(&cx.render.signatures).filter(|(k, _)| from <= **k && **k < to) {
            let c = bg_colour(sig);
            let t = (0..3).map(|i| (c[i] - ca[i]) * d[i]).sum::<f64>() / dd;
            let off = (0..3).map(|i| (c[i] - (ca[i] + t * d[i])).abs()).fold(0.0, f64::max);
            if off > 12.0 {
                return fail(&name, format!("{why}: comp frame {k}: background {c:.0?} is {off:.1} levels off the blend of {ca:?} and {cb:?}"));
            }
            ts.push((*k, t));
        }
        if ts.len() as i64 != to - from {
            return fail(&name, format!("{why}: {} of the {} frames were rendered (render.every 1)", ts.len(), to - from));
        }
        for w in ts.windows(2) {
            if w[1].1 <= w[0].1 {
                return fail(&name, format!("{why}: the blend doesn't rise from comp frame {} ({:.3}) to {} ({:.3})", w[0].0, w[0].1, w[1].0, w[1].1));
            }
        }
        if let Some((k, t)) = ts.iter().find(|(_, t)| !(-0.02..=1.02).contains(t)) {
            return fail(&name, format!("{why}: comp frame {k}: blend fraction {t:.3} outside 0–1"));
        }
        let list: Vec<String> = ts.iter().map(|(_, t)| format!("{t:.2}")).collect();
        notes.push(format!("{why}: {}", list.join(" ")));
    }
    vec![Check::structure(name, true, notes.join("; "))]
}

// ---------------------------------------------------------------- audio_blocks

/// `{"hook": "audio_blocks", "args": {comp, block?: 1024, rate?: 48000, from?, to?, name?}}`: the
/// comp's whole mix in `block`-sample blocks (preview playback, `ui-egui/src/audio.rs`) equals the
/// mix in one block (the export, `export/src/encode.rs`), bit for bit. `from` / `to` limit
/// the comparison to comp frames `[from, to)` (default the whole comp), and `name` is the check's
/// name (default `audio.blocks`), so a workflow can list a known failure for one range only.
fn audio_blocks(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let name = cx.args.get("name").and_then(Value::as_str).unwrap_or("audio.blocks").to_string();
    let name = name.as_str();
    let block = cx.args.get("block").and_then(Value::as_u64).unwrap_or(1024).max(1) as usize;
    let rate = cx.args.get("rate").and_then(Value::as_u64).unwrap_or(48_000) as u32;
    let Some(s) = cx.backend.session() else { return fail(name, "not a headless session") };
    let Ok(cid) = s.resolve_comp(cx.args.get("comp")) else { return fail(name, "args.comp: no such comp") };
    let Some(c) = s.project.comp(cid) else { return fail(name, "no such comp") };
    let n = (c.duration.seconds() * f64::from(rate)).round().max(0.0) as usize;
    // Comp frame -> sample index (floor), clamped to the mix.
    let sample_of = |frame: i64| ((c.frame_rate.tick_of(frame).0.max(0) as i128 * i128::from(rate)) / effectcraft_time::TICKS_PER_SECOND as i128) as usize;
    let (from, to) = (cx.args.get("from").and_then(Value::as_i64), cx.args.get("to").and_then(Value::as_i64));
    let (lo, hi) = (from.map_or(0, sample_of).min(n), to.map_or(n, sample_of).min(n));
    if lo >= hi {
        return fail(name, format!("args.from / args.to: frames {from:?}..{to:?} are an empty range of the {n}-sample mix"));
    }
    let tick = |i: usize| effectcraft_time::Tick(((i as i128 * effectcraft_time::TICKS_PER_SECOND as i128) / i128::from(rate)) as i64);
    let mix = |start: usize, len: usize| effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, tick(start), len, rate);
    let whole = mix(0, n);
    let mut blocks = Vec::with_capacity(whole.len());
    let mut i = 0;
    while i < n {
        let len = block.min(n - i);
        blocks.extend(mix(i, len));
        i += len;
    }
    let range = if from.is_some() || to.is_some() {
        format!(" in frames {}..{}", from.unwrap_or(0), to.map_or_else(|| "end".to_string(), |t| t.to_string()))
    } else {
        String::new()
    };
    if whole.len() != blocks.len() {
        return fail(name, format!("{} samples in blocks vs {} in one", blocks.len() / 2, whole.len() / 2));
    }
    // Interleaved stereo: sample `i` is the values at `2 i` and `2 i + 1`.
    let range_idx = 2 * lo.min(whole.len() / 2)..2 * hi.min(whole.len() / 2);
    let diff: Vec<usize> = range_idx.clone().filter(|&k| whole[k].to_bits() != blocks[k].to_bits()).map(|k| k / 2).collect();
    match diff.first() {
        None => vec![Check::structure(name, true, format!("{} samples{range} in {block}-sample blocks equal one block", hi - lo))],
        Some(first) => {
            let worst = range_idx.map(|k| (whole[k] - blocks[k]).abs()).fold(0.0f32, f32::max);
            fail(
                name,
                format!(
                    "{} of {} samples{range} differ between {block}-sample blocks and one block, the first at {:.4} s (largest difference {worst:.4})",
                    diff.len(),
                    hi - lo,
                    *first as f64 / f64::from(rate)
                ),
            )
        }
    }
}

// ---------------------------------------------------------------- same_as

/// `{"hook": "same_as", "args": {checkpoint}}`: this checkpoint's frames (every signature and
/// barcode, each sampled frame pixel for pixel) and audio (16-bit) equal those of the earlier
/// checkpoint `checkpoint` of the same run.
fn same_as(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let Some(other) = cx.args.get("checkpoint").and_then(Value::as_str) else { return fail("same as", "args.checkpoint: a checkpoint name") };
    let name = format!("same as {other}");
    let Some(dir) = cx.dir.parent().map(|p| p.join(other)) else { return fail(&name, "no run folder") };
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
    let (Some(sigs), Some(st)) = (read("signatures.json"), read("structure.json")) else {
        return fail(&name, format!("{}: not rendered (is `{other}` an earlier checkpoint?)", dir.display()));
    };
    let frames: Vec<i64> = sigs["frames"].as_array().into_iter().flatten().filter_map(Value::as_i64).collect();
    if frames != cx.render.frames {
        return fail(&name, format!("{} frames vs {} in {other}", cx.render.frames.len(), frames.len()));
    }
    let rounded: Vec<Vec<f64>> =
        cx.render.signatures.iter().map(|s| s.iter().flat_map(|c| c.iter().map(|v| ((f64::from(*v)) * 100.0).round() / 100.0)).collect()).collect();
    let theirs: Vec<Vec<f64>> =
        sigs["signatures"].as_array().into_iter().flatten().map(|s| s.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()).collect();
    if let Some(i) = rounded.iter().zip(&theirs).position(|(a, b)| a != b) {
        return fail(&name, format!("comp frame {} differs from {other}", frames.get(i).copied().unwrap_or(-1)));
    }
    let codes: Vec<Option<FrameId>> = st["barcodes"].as_array().into_iter().flatten().map(FrameId::from_json).collect();
    if codes != cx.render.barcodes {
        return fail(&name, format!("the barcodes differ from {other}"));
    }
    for (f, img) in &cx.render.sampled {
        match crate::stored::read_full(&dir, *f) {
            Ok(i) if i.as_raw() == img.as_raw() => {}
            Ok(_) => return fail(&name, format!("sampled frame {f} differs from {other}")),
            Err(e) => return fail(&name, e),
        }
    }
    let mut audio = "no audio";
    if let Some(a) = &cx.render.audio {
        let theirs = match compare::read_wav(&dir.join("audio.wav")) {
            Ok(w) => w.samples,
            Err(e) => return fail(&name, e),
        };
        let mine: Vec<i16> = a.mono.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16).collect();
        let theirs: Vec<i16> = theirs.iter().map(|s| (s * 32768.0).round() as i16).collect();
        if let Some(i) = mine.iter().zip(&theirs).position(|(a, b)| a != b) {
            return fail(&name, format!("the audio differs from {other} at {:.4} s", i as f64 / f64::from(a.rate)));
        }
        if mine.len() != theirs.len() {
            return fail(&name, format!("{} audio samples vs {} in {other}", mine.len(), theirs.len()));
        }
        audio = "and audio";
    }
    vec![Check::structure(name, true, format!("{} frames {audio} identical to {other}", frames.len()))]
}

// ---------------------------------------------------------------- the animation pipeline

/// `{"hook": "cadence", "args": {fps: [n, d] (the comp), srcFps: [n, d], dir: "$media.dir",
/// prefix?: "animation_", truth: "$media.truth"}}`: a drawing sequence retimed to a faster comp with
/// in-betweens. Comp frame `k` sits at source position `p = k / fps × srcFps`:
///
/// - a whole `p` shows source frame `p` itself (a clean barcode of that frame and its drawing);
/// - a fractional `p` shows an in-between of source frames `⌊p⌋` and `⌊p⌋ + 1`: its signature is a
///   blend `(1 − t) a + t b` of theirs (within 3 levels per cell) with `t` strictly inside 0–1,
///   rising from one comp frame to the next between the same two source frames;
/// - every drawing appears (at whole positions, in order);
/// - no two consecutive comp frames are identical (the background pans on 1's).
///
/// `blend: false` (the GPU tier: real motion interpolation, not a cross-fade)
/// leaves out the blend fit of the in-betweens; the whole frames, the drawings and the
/// no-identical-neighbours rule still hold.
///
/// `kept?: [frame…]` (Flow Retime's Drawings, `layer.flowRetimeAnalyse`'s
/// `keptFrames`): the in-betweens go between kept drawings, so a `p` with kept `d_k ≤ p < d_{k+1}`
/// is a whole frame only on `d_k` itself and otherwise a blend of `d_k` and `d_{k+1}`; past the last
/// kept drawing it holds that one.
fn cadence(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "cadence";
    let a = cx.args;
    let (Some(fps), Some(src)) = (ratio(a.get("fps"), (0, 1)).filter(|r| r.0 > 0), ratio(a.get("srcFps"), (0, 1)).filter(|r| r.0 > 0)) else {
        return fail(NAME, "args.fps and args.srcFps: [n, d]");
    };
    let Some(dir) = a.get("dir").and_then(Value::as_str).map(std::path::PathBuf::from) else { return fail(NAME, "args.dir: the media folder") };
    let prefix = a.get("prefix").and_then(Value::as_str).unwrap_or("animation_");
    let blend = a.get("blend").and_then(Value::as_bool).unwrap_or(true);
    let truth: Vec<(u32, u32)> = a
        .get("truth")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| Some((t.get("frame")?.as_u64()? as u32, t.get("drawing")?.as_u64()? as u32)))
        .collect();
    if truth.is_empty() {
        return fail(NAME, "args.truth: the media's truth list");
    }
    let mut sigs: std::collections::BTreeMap<i64, compare::Signature> = std::collections::BTreeMap::new();
    let mut source_sig = |f: i64| -> Result<compare::Signature, String> {
        if let Some(s) = sigs.get(&f) {
            return Ok(s.clone());
        }
        let p = dir.join(format!("{prefix}{f:04}.png"));
        let img = image::open(&p).map_err(|e| format!("{}: {e}", p.display()))?.to_rgba8();
        let s = compare::signature(&img);
        sigs.insert(f, s.clone());
        Ok(s)
    };
    let mut kept: Vec<i64> = a.get("kept").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_i64).collect();
    kept.sort_unstable();
    kept.dedup();
    let r = cx.render;
    let last_src = truth.iter().map(|t| i64::from(t.0)).max().unwrap_or(0);
    // Where the picture stops moving: the last source frame, or the last kept drawing.
    let last_hold = kept.last().map_or(last_src, |l| (*l).min(last_src));
    let mut seen = std::collections::BTreeSet::new();
    let mut last_t: Option<(i64, f64)> = None;
    let (mut whole, mut between) = (0usize, 0usize);
    for (i, (k, code)) in r.frames.iter().zip(&r.barcodes).enumerate() {
        let num = i128::from(*k) * fps.1 * src.0;
        let den = (fps.0 * src.1).max(1);
        let fa = num.div_euclid(den) as i64;
        // Past the last source frame the layer holds it (nothing to blend towards).
        let held = fa >= last_hold && i > 0 && (i128::from(r.frames[i - 1]) * fps.1 * src.0).div_euclid(den) as i64 >= last_hold;
        if i > 0 && !held && compare::signature_diff(&r.signatures[i], &r.signatures[i - 1]) == 0.0 {
            return fail(NAME, format!("comp frames {} and {k} are identical while the background pans", r.frames[i - 1]));
        }
        let exact = num.rem_euclid(den) == 0;
        // (the whole frame shown, or the two frames the in-between blends)
        let (whole_at, (pa, pb)) = match (kept.iter().rev().find(|d| **d <= fa).copied(), kept.iter().find(|d| **d > fa).copied()) {
            (Some(d), _) if exact && d == fa => (Some(fa.min(last_src)), (fa, fa + 1)),
            (Some(d), None) => (Some(d.min(last_src)), (d, d)),
            (Some(d), Some(e)) if fa < last_src => (None, (d, e)),
            _ if exact || fa >= last_src => (Some(fa.min(last_src)), (fa, fa + 1)),
            _ => (None, (fa, fa + 1)),
        };
        if let Some(at) = whole_at {
            let want = truth.iter().find(|t| i64::from(t.0) == at).map(|t| FrameId::new(t.0, t.1));
            if *code != want {
                return fail(NAME, format!("comp frame {k} (source frame {fa}): barcode {code:?}, expected {want:?}"));
            }
            if let Some(id) = code {
                seen.insert(id.tag);
            }
            whole += 1;
            continue;
        }
        if !blend {
            between += 1;
            continue;
        }
        let (sa, sb) = match (source_sig(pa), source_sig(pb)) {
            (Ok(x), Ok(y)) => (x, y),
            (Err(e), _) | (_, Err(e)) => return fail(NAME, e),
        };
        let x = &r.signatures[i];
        let (mut dot, mut dd) = (0.0f64, 0.0f64);
        for ((p, q), v) in sa.iter().zip(&sb).zip(x) {
            for c in 0..3 {
                let d = f64::from(q[c] - p[c]);
                dot += (f64::from(v[c]) - f64::from(p[c])) * d;
                dd += d * d;
            }
        }
        let t = if dd > 0.0 { dot / dd } else { 0.5 };
        let off = sa
            .iter()
            .zip(&sb)
            .zip(x)
            .flat_map(|((p, q), v)| (0..3).map(move |c| (f64::from(v[c]) - (f64::from(p[c]) + t * f64::from(q[c] - p[c]))).abs()))
            .fold(0.0, f64::max);
        if off > 3.0 || t <= 0.0 || t >= 1.0 {
            return fail(NAME, format!("comp frame {k} is not an in-between of source frames {pa} and {pb} (blend {t:.3}, {off:.1} levels off)"));
        }
        if let Some((qa, pt)) = last_t
            && qa == pa
            && t <= pt
        {
            return fail(NAME, format!("comp frame {k}: the in-between of source frames {pa} and {pb} goes back ({pt:.3} then {t:.3})"));
        }
        last_t = Some((pa, t));
        between += 1;
    }
    let drawings: std::collections::BTreeSet<u32> = truth.iter().map(|t| t.1).collect();
    let missing: Vec<u32> = drawings.difference(&seen).copied().collect();
    if !missing.is_empty() {
        return fail(NAME, format!("drawings {missing:?} never appear on a whole frame"));
    }
    let kind = if blend { "in-betweens of their neighbours" } else { "in-betweens (not fitted: motion interpolation)" };
    vec![Check::structure(NAME, true, format!("{whole} source frames, {between} {kind}, all {} drawings in order", drawings.len()))]
}

/// `{"hook": "drawings", "args": {"kept": [frame…], "truth": [{frame, drawing,
/// repeat}…]}}`: Flow Retime's kept drawings (`layer.flowRetimeAnalyse`'s `keptFrames`) are the
/// fixture's drawings. Every drawing's first frame is kept; a frame kept besides those must lie in
/// a hold (a drawing lasting more than two frames: the cadence keeps its phase through it, and
/// the frame shows the same drawing, so nothing in-between changes).
fn drawings(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "drawings";
    let kept: std::collections::BTreeSet<u64> = cx.args.get("kept").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).collect();
    if kept.is_empty() {
        return fail(NAME, "args.kept: the kept frames (`keptFrames` of layer.flowRetimeAnalyse)");
    }
    let truth: Vec<(u64, u64, bool)> = cx
        .args
        .get("truth")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| Some((t.get("frame")?.as_u64()?, t.get("drawing")?.as_u64()?, t.get("repeat")?.as_bool()?)))
        .collect();
    if truth.is_empty() {
        return fail(NAME, "args.truth: the media's truth list");
    }
    let mut length: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for (_, d, _) in &truth {
        *length.entry(*d).or_default() += 1;
    }
    let starts: std::collections::BTreeSet<u64> = truth.iter().filter(|t| !t.2).map(|t| t.0).collect();
    let missing: Vec<u64> = starts.difference(&kept).copied().collect();
    let held = |f: u64| truth.iter().find(|t| t.0 == f).is_some_and(|t| length.get(&t.1).copied().unwrap_or(0) > 2);
    let extra: Vec<u64> = kept.difference(&starts).copied().filter(|f| !held(*f)).collect();
    let pass = missing.is_empty() && extra.is_empty();
    let detail = if pass {
        format!("{} drawings kept ({} frames kept)", starts.len(), kept.len())
    } else {
        format!("drawings not kept: {missing:?}; frames kept that start no drawing: {extra:?}")
    };
    vec![Check::structure(NAME, pass, detail)]
}

/// Mean squared Laplacian (luma, 4-neighbour) over the pixels of `mask`, and how many there were.
fn laplacian_energy(img: &RgbaImage, mask: &dyn Fn(u32, u32) -> bool) -> (f64, usize) {
    let (w, h) = img.dimensions();
    let luma = |x: u32, y: u32| {
        let p = img.get_pixel(x, y);
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };
    let (mut sum, mut n) = (0.0, 0usize);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            if !mask(x, y) {
                continue;
            }
            let l = 4.0 * luma(x, y) - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1);
            sum += l * l;
            n += 1;
        }
    }
    (if n > 0 { sum / n as f64 } else { 0.0 }, n)
}

/// `{"hook": "captions", "args": {info: "$x" (a `captions.info` result), words: [{text, start}…],
/// tolerance? (s, default 0.01)}}`: the caption words of every track and block, in order, have
/// exactly these texts and start times (comp seconds).
fn captions(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "captions";
    let tol = cx.args.get("tolerance").and_then(Value::as_f64).unwrap_or(0.01);
    let words = |v: Option<&Value>| -> Vec<(String, f64)> {
        v.and_then(Value::as_array).into_iter().flatten().filter_map(|w| Some((w.get("text")?.as_str()?.to_string(), w.get("start")?.as_f64()?))).collect()
    };
    let want = words(cx.args.get("words"));
    let got: Vec<(String, f64)> = cx
        .args
        .get("info")
        .and_then(|i| i.get("tracks"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|t| t.get("blocks").and_then(Value::as_array).into_iter().flatten().flat_map(|b| words(b.get("words"))))
        .collect();
    if want.is_empty() {
        return fail(NAME, "args.words: none");
    }
    if got.len() != want.len() {
        return fail(NAME, format!("{} words {:?}, expected {}", got.len(), got.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g.0 != w.0 || (g.1 - w.1).abs() > tol {
            return fail(NAME, format!("word {i}: `{}` at {:.3} s, expected `{}` at {:.3} s", g.0, g.1, w.0, w.1));
        }
    }
    vec![Check::structure(NAME, true, format!("{} words, exact text and start times", got.len()))]
}

/// `{"hook": "caption_blocks", "args": {info: "$x" (a `captions.info` result), fps,
/// minFrames?: [{word, frames}…], together?: [[word…]…]}}`: the caption holding each `word` is
/// shown for at least `frames` frames; each group of words is on one caption.
fn caption_blocks(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "caption blocks";
    let fps = cx.args.get("fps").and_then(Value::as_f64).unwrap_or(0.0);
    if fps <= 0.0 {
        return fail(NAME, "args.fps: the comp's frame rate");
    }
    // (word texts, start, end) of every block.
    let blocks: Vec<(Vec<String>, f64, f64)> = cx
        .args
        .get("info")
        .and_then(|i| i.get("tracks"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|t| t.get("blocks").and_then(Value::as_array).into_iter().flatten())
        .filter_map(|b| {
            let words = b.get("words")?.as_array()?.iter().filter_map(|w| Some(w.get("text")?.as_str()?.to_string())).collect();
            Some((words, b.get("start")?.as_f64()?, b.get("end")?.as_f64()?))
        })
        .collect();
    let mut out = vec![];
    for m in cx.args.get("minFrames").and_then(Value::as_array).into_iter().flatten() {
        let (Some(word), Some(frames)) = (m.get("word").and_then(Value::as_str), m.get("frames").and_then(Value::as_f64)) else {
            out.push(Check::structure(NAME, false, format!("bad minFrames entry {m}")));
            continue;
        };
        let check = match blocks.iter().find(|b| b.0.iter().any(|w| w == word)) {
            None => Check::structure(NAME, false, format!("no caption holds `{word}`")),
            Some((ws, a, b)) => {
                let n = (b - a) * fps;
                Check::structure(NAME, n >= frames - 1e-6, format!("`{}` shown {n:.1} frames (at least {frames})", ws.join(" ")))
            }
        };
        out.push(check);
    }
    for g in cx.args.get("together").and_then(Value::as_array).into_iter().flatten() {
        let want: Vec<&str> = g.as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let ok = !want.is_empty() && blocks.iter().any(|b| want.iter().all(|w| b.0.iter().any(|x| x == w)));
        let got: Vec<String> = blocks.iter().map(|b| b.0.join(" ")).collect();
        out.push(Check::structure(NAME, ok, format!("{want:?} on one caption: {got:?}")));
    }
    if out.is_empty() {
        return fail(NAME, "args: minFrames or together");
    }
    out
}

/// `{"hook": "caption_overlap", "args": {info: "$x" (a `captions.info` result), fps,
/// frames? (the transition's length)}}`: at least one caption page overlaps the next one of its
/// track (a page transition), by at least a frame and at most `frames`, and at the middle of the
/// overlap exactly two captions of the track are on screen (one at its end).
fn caption_overlap(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "caption overlap";
    let fps = cx.args.get("fps").and_then(Value::as_f64).unwrap_or(0.0);
    if fps <= 0.0 {
        return fail(NAME, "args.fps: the comp's frame rate");
    }
    let max = cx.args.get("frames").and_then(Value::as_f64).unwrap_or(f64::INFINITY) / fps + 1e-6;
    let mut found = vec![];
    for t in cx.args.get("info").and_then(|i| i.get("tracks")).and_then(Value::as_array).into_iter().flatten() {
        let mut spans: Vec<(f64, f64)> = t
            .get("blocks")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|b| Some((b.get("start")?.as_f64()?, b.get("end")?.as_f64()?)))
            .collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in spans.windows(2) {
            let [a, b] = w else { continue };
            let over = a.1 - b.0;
            if over > 0.5 / fps {
                let mid = b.0 + over / 2.0;
                let live = spans.iter().filter(|s| s.0 <= mid && mid < s.1).count();
                found.push((over, live));
            }
        }
    }
    let Some(bad) = found.iter().find(|(over, live)| *over > max || *live != 2) else {
        return if found.is_empty() {
            fail(NAME, "no page overlaps the next one: the transition didn't apply")
        } else {
            vec![Check::structure(NAME, true, format!("{} overlaps, two captions on screen in the middle of each", found.len()))]
        };
    };
    fail(NAME, format!("an overlap of {:.3} s has {} captions on screen in its middle (at most {max:.3} s, two)", bad.0, bad.1))
}

/// `{"hook": "movie", "args": {comp (the comp that was exported), movie (a comp showing the
/// imported export, frame for frame), item (the imported export's item id), frames (expected
/// count), minPsnr, sample: [frame…]}}`: the export has `frames` frames, and its decoded frames
/// (the CPU decoder: hardware decode is off in the CPU session) are within `minPsnr` of the
/// comp's.
fn movie(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "export";
    let want = cx.args.get("frames").and_then(Value::as_i64).unwrap_or(0);
    let min_psnr = cx.args.get("minPsnr").and_then(Value::as_f64).unwrap_or(38.0);
    let samples: Vec<i64> = cx.args.get("sample").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_i64).collect();
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let (Ok(src), Ok(mov)) = (s.resolve_comp(cx.args.get("comp")), s.resolve_comp(cx.args.get("movie"))) else {
        return fail(NAME, "args.comp / args.movie: comps");
    };
    let item = cx.args.get("item").and_then(Value::as_u64).map(effectcraft_project::ItemId);
    let Some(effectcraft_project::ItemKind::Footage(f)) = item.and_then(|i| s.project.item(i)).map(|i| &i.kind) else {
        return fail(NAME, "args.item: the imported export");
    };
    let frames = f.frame_rate.frame_at(f.duration);
    let fr = f.frame_rate;
    if frames != want {
        return fail(NAME, format!("{frames} frames in the export ({:.3} s at {:.3} fps), expected {want}", f.duration.seconds(), fr.as_f64()));
    }
    let Some(sfr) = s.project.comp(src).map(|c| c.frame_rate) else { return fail(NAME, "no such comp") };
    let mut worst = f64::INFINITY;
    for k in &samples {
        let img = |c, t| -> Result<RgbaImage, String> {
            let (w, h, px) = s.render_rgba8(c, t, 0).map_err(|e| format!("render frame {k}: {e}"))?;
            RgbaImage::from_raw(w, h, px).ok_or_else(|| "bad render buffer".to_string())
        };
        let (a, b) = match (img(src, sfr.tick_of(*k)), img(mov, fr.tick_of(*k))) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return fail(NAME, e),
        };
        match compare::psnr(&a, &b) {
            Ok(v) => worst = worst.min(v),
            Err(e) => return fail(NAME, format!("frame {k}: {e}")),
        }
    }
    if samples.is_empty() {
        return fail(NAME, "args.sample: no frames to decode");
    }
    if worst < min_psnr {
        return fail(NAME, format!("decoded PSNR {worst:.1} dB (≥ {min_psnr})"));
    }
    vec![Check::structure(NAME, true, format!("{frames} frames; decoded PSNR ≥ {worst:.1} dB over {} sampled frames", samples.len()))]
}

/// `{"hook": "upscale", "args": {before: checkpoint, factor}}`: the frames are `factor` times the
/// `before` checkpoint's size, and every frame shows the same source frame as before.
/// Footage AI Processing no longer upscales, so the stand-in count is not required.
fn upscale(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "upscale";
    let Some(before) = cx.args.get("before").and_then(Value::as_str) else { return fail(NAME, "args.before: the checkpoint before the upscale") };
    let factor = cx.args.get("factor").and_then(Value::as_u64).unwrap_or(2) as u32;
    let Some(dir) = cx.dir.parent().map(|p| p.join(before)) else { return fail(NAME, "no run folder") };
    let Some(st) = std::fs::read_to_string(dir.join("structure.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
        return fail(NAME, format!("{}: not rendered", dir.display()));
    };
    let size = |i: usize| st["size"].get(i).and_then(Value::as_u64).unwrap_or(0) as u32;
    let want = (size(0) * factor, size(1) * factor);
    if cx.render.size != want {
        return fail(NAME, format!("{}×{}, expected {}×{} ({factor}× {before})", cx.render.size.0, cx.render.size.1, want.0, want.1));
    }
    // A frame signature is a grid of cell means, so it hardly moves with the size: every frame
    // still shows what it did (the depth blur hides the barcodes).
    let tol = cx.args.get("signature").and_then(Value::as_f64).unwrap_or(3.0);
    let Some(sigs) = std::fs::read_to_string(dir.join("signatures.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
        return fail(NAME, format!("{}: no signatures", dir.display()));
    };
    let theirs: Vec<compare::Signature> = sigs["signatures"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|s| {
            s.as_array().map(|a| a.chunks(3).map(|c| [0, 1, 2].map(|k| c.get(k).and_then(Value::as_f64).unwrap_or(0.0) as f32)).collect()).unwrap_or_default()
        })
        .collect();
    if theirs.len() != cx.render.signatures.len() {
        return fail(NAME, format!("{} frames vs {} before", cx.render.signatures.len(), theirs.len()));
    }
    // Each frame stays within `tol` of its own frame before the upscale (the depth blur, drawn
    // at the new size, moves the background a little; adjacent blurred frames can be closer
    // still, so this catches a wrong, black or misplaced frame, not an off-by-one).
    let frame = |i: usize| cx.render.frames.get(i).copied().unwrap_or(-1);
    let mut worst = 0.0f64;
    for (i, mine) in cx.render.signatures.iter().enumerate() {
        let own = theirs.get(i).map_or(f64::INFINITY, |t| compare::signature_diff(t, mine));
        if own > tol {
            return fail(NAME, format!("comp frame {} moved {own:.1} levels (signature) from {before} (<= {tol})", frame(i)));
        }
        worst = worst.max(own);
    }
    let note = if cx.args.get("standin").and_then(Value::as_bool) == Some(false) { "the model's frames" } else { "every frame" };
    vec![Check::structure(NAME, true, format!("{}×{}, {note}, within {worst:.2} levels of {before}", want.0, want.1))]
}

// ---------------------------------------------------------------- the export matrix ()

/// `[x, y, w, h]` (the plate's `strip` / `band` in its `media.json`).
fn rect_arg(v: Option<&Value>) -> Option<(u32, u32, u32, u32)> {
    let a = v?.as_array()?;
    let n = |i: usize| a.get(i)?.as_u64().map(|x| x as u32);
    Some((n(0)?, n(1)?, n(2)?, n(3)?))
}

/// The first frame of `got` (comp frame `k` shows what barcode) that isn't the plate's frame `k`:
/// `slack` allows a frame to be an earlier one (an animated GIF's centisecond delays put a frame
/// boundary a hair late now and then), never a later one, and a drawing id that doesn't belong to
/// its frame is wrong whatever the slack. `None` when the sequence is right.
fn barcode_problem(got: &[Option<FrameId>], slack: u32) -> Option<String> {
    let drawing = |f: u32| crate::media::animation_frame(f).drawing;
    for (k, g) in got.iter().enumerate() {
        let k = k as u32;
        let Some(id) = g else { return Some(format!("comp frame {k}: no readable barcode")) };
        let in_order = id.frame <= k && k - id.frame <= slack;
        if !in_order || id.tag != FrameId::new(id.frame, drawing(id.frame)).tag {
            let later = if slack > 0 { format!(" (or up to {slack} before it)") } else { String::new() };
            return Some(format!("comp frame {k} shows frame {} (drawing {}), expected frame {k} (drawing {}){later}", id.frame, id.tag, drawing(k)));
        }
    }
    None
}

/// The first 10 ms window of `x` (a channel) that doesn't carry `tones[want]`, as `time: what was
/// there`, ignoring 50 ms at each end (an encoder's priming and fade) and the windows around the
/// click (`click_s`). `None` when the channel carries its tone throughout.
fn tone_problem(x: &[f32], rate: u32, tones: &[f64], want: usize, click_s: f64) -> Option<String> {
    let ids = compare::tone_ids(x, rate, tones, 0.01);
    let edge = 5usize;
    let click = (click_s / 0.01).round() as usize;
    for (i, id) in ids.iter().enumerate() {
        if i < edge || i + edge >= ids.len() || (click.saturating_sub(4)..=click + 5).contains(&i) {
            continue;
        }
        if *id != Some(want) {
            let name = |k: Option<usize>| k.and_then(|k| tones.get(k)).map_or("no tone".to_string(), |f| format!("{f} Hz"));
            return Some(format!("{:.2} s: {} (expected {})", i as f64 * 0.01, name(*id), name(Some(want))));
        }
    }
    None
}

/// An exported-and-imported frame's straight alpha at comp time `t`.
/// Puts the export pipeline switches back however the check ends.
struct PipelineReset;

impl Drop for PipelineReset {
    fn drop(&mut self) {
        effectcraft_export::set_render_overlap(true);
        effectcraft_export::set_stream_workers(0);
    }
}

/// `{"hook": "streaming_serial", "args": {comp, formats: ["h264" | {format, channels?: "rgb" |
/// "rgba" | "alpha", webmCodec?: "vp9" | "av1"} …]}}`: the comp, exported to
/// memory over its whole length in each format three times: the streaming pipeline (the
/// default), the streaming pipeline with 2 workers (another window), and the serial batches
/// (`set_render_overlap(false)`). Every file must be the same bytes each time: frames reach the
/// encoders in order and each frame's audio follows it whatever the pipeline's shape. One check
/// per format. The CPU tier only (a session with a GPU compositor passes with a note): the
/// pipeline's order doesn't depend on the renderer, and three more exports per row at the GPU
/// tier's size would be slow.
fn streaming_serial(cx: &mut HookCtx<'_>) -> Vec<Check> {
    use effectcraft_project::render_queue::{Channels, OutputFormat, OutputModule, RenderSettings, TimeSpan, WebmVideoCodec};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    const NAME: &str = "streaming = serial";
    let a = cx.args;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let Ok(cid) = s.resolve_comp(a.get("comp")) else { return fail(NAME, "args.comp: the comp to export") };
    if s.accel.is_some() {
        return vec![Check::structure(NAME, true, "checked on the CPU tier")];
    }
    let Some(formats) = a.get("formats").and_then(Value::as_array).filter(|f| !f.is_empty()) else {
        return fail(NAME, "args.formats: output formats");
    };
    let mut out = vec![];
    for spec in formats {
        let name = spec.as_str().or_else(|| spec.get("format").and_then(Value::as_str)).unwrap_or("");
        let Some(format) = OutputFormat::from_name(name) else {
            out.extend(fail(NAME, format!("args.formats: unknown format `{name}`")));
            continue;
        };
        let mut om = OutputModule::for_format(format);
        om.encoder = effectcraft_project::render_queue::VideoEncoder::Software; // the CPU tier's byte check
        let mut label = name.to_string();
        match spec.get("channels").and_then(Value::as_str) {
            Some("rgba") => om.channels = Channels::Rgba,
            Some("alpha") => om.channels = Channels::Alpha,
            Some("rgb") | None => {}
            Some(other) => {
                out.extend(fail(NAME, format!("args.formats: channels `{other}`")));
                continue;
            }
        }
        if let Some(c) = spec.get("channels").and_then(Value::as_str) {
            label.push_str(&format!(" {c}"));
        }
        if spec.get("webmCodec").and_then(Value::as_str) == Some("av1") {
            om.webm_codec = WebmVideoCodec::Av1;
            label.push_str(" av1");
        }
        let path =
            if format.is_sequence() { format!("/regress/stream_[#####].{}", format.extension()) } else { format!("/regress/stream.{}", format.extension()) };
        let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
        let run = |overlap: bool, workers: usize| -> Result<BTreeMap<String, Vec<u8>>, String> {
            let _reset = PipelineReset;
            effectcraft_export::set_render_overlap(overlap);
            effectcraft_export::set_stream_workers(workers);
            let files: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Default::default();
            let into = files.clone();
            let sink: Box<effectcraft_export::Sink> = Box::new(move |p: &str, bytes: Vec<u8>| {
                into.lock().unwrap_or_else(|e| e.into_inner()).insert(p.to_string(), bytes);
            });
            let job = effectcraft_export::Job {
                project: &s.project,
                footage: s.footage.as_ref(),
                expr: s.expr.as_deref(),
                accel: None,
                comp: cid,
                settings: &settings,
                output: &om,
                path: &path,
                sink: Some(&*sink),
                nested_switches: true,
                options: Default::default(),
            };
            effectcraft_export::export(&job, &mut |_| true).map_err(|e| e.to_string())?;
            let files = std::mem::take(&mut *files.lock().unwrap_or_else(|e| e.into_inner()));
            Ok(files)
        };
        let check = format!("{NAME} ({label})");
        let reference = match run(true, 0) {
            Ok(f) if !f.is_empty() => f,
            Ok(_) => {
                out.push(Check::structure(check, false, "the export wrote nothing"));
                continue;
            }
            Err(e) => {
                out.push(Check::structure(check, false, format!("streaming export: {e}")));
                continue;
            }
        };
        let mut problem = None;
        for (shape, overlap, workers) in [("2 workers", true, 2), ("serial batches", false, 0)] {
            match run(overlap, workers) {
                Ok(files) if files == reference => {}
                Ok(files) => {
                    let differing = reference.iter().find(|(p, b)| files.get(*p) != Some(*b)).map_or("a file list".to_string(), |(p, _)| p.clone());
                    problem = Some(format!("{shape}: {differing} differs from the streaming export"));
                    break;
                }
                Err(e) => {
                    problem = Some(format!("{shape}: {e}"));
                    break;
                }
            }
        }
        let bytes: usize = reference.values().map(Vec::len).sum();
        out.push(match problem {
            None => Check::structure(check, true, format!("{} file(s), {bytes} bytes, identical with 2 workers and in serial batches", reference.len())),
            Some(p) => Check::structure(check, false, p),
        });
    }
    out
}

fn alpha_frame(s: &effectcraft_engine::Session, comp: effectcraft_project::ItemId, t: effectcraft_time::Tick) -> Result<RgbaImage, String> {
    let (w, h, px) = s.render_rgba8_alpha(comp, t, 0, true).map_err(|e| e.to_string())?;
    RgbaImage::from_raw(w, h, px).ok_or_else(|| "bad render buffer".to_string())
}

/// `{"hook": "export_video", "args": {plate (the comp that was exported), movie (the comp showing
/// its import, frame for frame: also the checkpoint's comp), item (the imported export), psnr?
/// 36, ssim? 0, barcode? "exact" | "lenient", slack? 0, area? "all" | "drawing", strip? (the
/// plate's gradient strip: `area: drawing` leaves it out), file? + kbps? [lo, hi]}}`: the decoded
/// export, read back through the footage path, is the plate:
/// - **export frames**: as long as the plate (± `slack` frames);
/// - **export size**: the plate's size;
/// - **export barcodes**: every comp frame shows the plate's frame of the same number (a dropped or
///   doubled frame fails here; `lenient` reads a lossy codec's softened barcode, `slack` allows a
///   frame to lag by that many);
/// - **export pixels**: the sampled frames are within `psnr` dB (and `ssim`) of the plate's; the
///   `drawing` area leaves out the gradient strip (an animated GIF's palette dithers it);
/// - **export bitrate** (with `file` and `kbps`): the file's average rate is in the range.
fn export_video(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "export";
    let a = cx.args;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let (Ok(plate), Ok(movie)) = (s.resolve_comp(a.get("plate")), s.resolve_comp(a.get("movie"))) else {
        return fail(NAME, "args.plate / args.movie: the exported comp and the comp showing its import");
    };
    let (Some(pc), Some(mc)) = (s.project.comp(plate), s.project.comp(movie)) else { return fail(NAME, "no such comp") };
    let item = a.get("item").and_then(Value::as_u64).map(effectcraft_project::ItemId);
    let Some(effectcraft_project::ItemKind::Footage(f)) = item.and_then(|i| s.project.item(i)).map(|i| &i.kind) else {
        return fail(NAME, "args.item: the imported export");
    };
    let mut out = vec![];
    let slack = a.get("slack").and_then(Value::as_i64).unwrap_or(0).max(0);
    let want = pc.frame_rate.frame_at(pc.duration);
    let got = (f.duration.seconds() * pc.frame_rate.as_f64()).round() as i64;
    let slack_note = if slack > 0 { format!(" ±{slack}") } else { String::new() };
    out.push(Check::structure(
        "export frames",
        (got - want).abs() <= slack,
        format!("{got} frames ({:.3} s) in the export, expected {want}{slack_note}", f.duration.seconds()),
    ));
    let (pw, ph) = (pc.width, pc.height);
    out.push(Check::structure(
        "export size",
        cx.render.size == (pw, ph),
        format!("{}×{} (the exported comp is {pw}×{ph})", cx.render.size.0, cx.render.size.1),
    ));

    // The barcode of every comp frame of the import.
    let margin = if a.get("barcode").and_then(Value::as_str) == Some("lenient") { 0.3 } else { 0.1 };
    let n = mc.frame_rate.frame_at(mc.duration).max(0);
    let mut codes = Vec::with_capacity(n as usize);
    for k in 0..n {
        match s.render_rgba8(movie, mc.frame_rate.tick_of(k), 0) {
            Ok((w, h, px)) => codes.push(RgbaImage::from_raw(w, h, px).and_then(|img| crate::media::decode_barcode_with(&img, margin))),
            Err(e) => return fail(NAME, format!("render frame {k}: {e}")),
        }
    }
    let lag = a.get("barcodeSlack").and_then(Value::as_u64).unwrap_or(slack as u64) as u32;
    out.push(match barcode_problem(&codes, lag) {
        None => Check::structure("export barcodes", true, format!("{n} frames, each the plate's frame of its number")),
        Some(m) => Check::structure("export barcodes", false, m),
    });

    // The sampled frames against the plate's.
    let (min_psnr, min_ssim) = (a.get("psnr").and_then(Value::as_f64).unwrap_or(36.0), a.get("ssim").and_then(Value::as_f64).unwrap_or(0.0));
    let drawing_rows = if a.get("area").and_then(Value::as_str) == Some("drawing") { rect_arg(a.get("strip")).map(|r| r.1) } else { None };
    let (mut worst_psnr, mut worst_ssim, mut at) = (f64::INFINITY, f64::INFINITY, -1i64);
    for (k, decoded) in &cx.render.sampled {
        let original = match s.render_rgba8(plate, pc.frame_rate.tick_of(*k), 0) {
            Ok((w, h, px)) => match RgbaImage::from_raw(w, h, px) {
                Some(i) => i,
                None => return fail(NAME, "bad render buffer"),
            },
            Err(e) => return fail(NAME, format!("render plate frame {k}: {e}")),
        };
        let (x, y) = match drawing_rows {
            Some(rows) => {
                let crop = |i: &RgbaImage| image::imageops::crop_imm(i, 0, 0, i.width(), rows.min(i.height())).to_image();
                (crop(&original), crop(decoded))
            }
            None => (original, decoded.clone()),
        };
        let psnr = match compare::psnr(&x, &y) {
            Ok(v) => v,
            Err(e) => return fail("export pixels", format!("frame {k}: {e}")),
        };
        if is_worst(at, psnr, worst_psnr) {
            (worst_psnr, at) = (psnr, *k);
        }
        if min_ssim > 0.0 {
            match compare::ssim(&x, &y) {
                Ok(v) => worst_ssim = worst_ssim.min(v),
                Err(e) => return fail("export pixels", format!("frame {k}: {e}")),
            }
        }
    }
    if at < 0 {
        out.push(Check::structure("export pixels", false, "the checkpoint samples no frames (render.frames)"));
    } else {
        let ssim = if min_ssim > 0.0 { format!(", SSIM {worst_ssim:.4} (>= {min_ssim})") } else { String::new() };
        let area = if drawing_rows.is_some() { " on the drawing area" } else { "" };
        out.push(Check::structure(
            "export pixels",
            worst_psnr >= min_psnr && (min_ssim <= 0.0 || worst_ssim >= min_ssim),
            format!("worst PSNR {worst_psnr:.1} dB at frame {at} (>= {min_psnr}){ssim}{area} over {} sampled frames", cx.render.sampled.len()),
        ));
    }

    // The average bitrate of the file (WebM's `webmBitrate`, Auto bitrate).
    if let (Some(path), Some((lo, hi))) =
        (a.get("file").and_then(Value::as_str), a.get("kbps").and_then(Value::as_array).and_then(|r| Some((r.first()?.as_f64()?, r.get(1)?.as_f64()?))))
    {
        out.push(match std::fs::metadata(path) {
            Ok(m) => {
                let kbps = m.len() as f64 * 8.0 / f.duration.seconds().max(0.001) / 1000.0;
                Check::structure(
                    "export bitrate",
                    (lo..=hi).contains(&kbps),
                    format!("{kbps:.0} kbps over {:.1} s ({} bytes; expected {lo}–{hi})", f.duration.seconds(), m.len()),
                )
            }
            Err(e) => Check::structure("export bitrate", false, format!("{path}: {e}")),
        });
    }
    out
}

/// `{"hook": "export_alpha", "args": {plate, movie, band: [x, y, w, h], tolerance? 2}}`: the alpha
/// of the sampled frames of the import equals the plate's within `tolerance` / 255 on the half-
/// transparent `band`, and is opaque everywhere else ([`compare::alpha_mismatch`]).
fn export_alpha(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "export alpha";
    let a = cx.args;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let (Ok(plate), Ok(movie)) = (s.resolve_comp(a.get("plate")), s.resolve_comp(a.get("movie"))) else {
        return fail(NAME, "args.plate / args.movie: the exported comp and the comp showing its import");
    };
    let (Some(pc), Some(mc)) = (s.project.comp(plate), s.project.comp(movie)) else { return fail(NAME, "no such comp") };
    let Some(band) = rect_arg(a.get("band")) else { return fail(NAME, "args.band: [x, y, w, h]") };
    let tol = a.get("tolerance").and_then(Value::as_u64).unwrap_or(2).min(255) as u8;
    for k in cx.render.sampled.keys() {
        let (want, got) = match (alpha_frame(s, plate, pc.frame_rate.tick_of(*k)), alpha_frame(s, movie, mc.frame_rate.tick_of(*k))) {
            (Ok(w), Ok(g)) => (w, g),
            (Err(e), _) | (_, Err(e)) => return fail(NAME, format!("frame {k}: {e}")),
        };
        if let Some(m) = compare::alpha_mismatch(&want, &got, band, tol) {
            return fail(NAME, format!("frame {k}: {m}"));
        }
    }
    if cx.render.sampled.is_empty() {
        return fail(NAME, "the checkpoint samples no frames (render.frames)");
    }
    vec![Check::structure(NAME, true, format!("{} sampled frames: the band's alpha is the plate's (±{tol}/255), the rest opaque", cx.render.sampled.len()))]
}

/// The first sampled frame is the worst so far even when it equals the
/// plate (PSNR infinite): a lossless export that matched exactly read as "samples no frames".
fn is_worst(at: i64, psnr: f64, worst: f64) -> bool {
    at < 0 || psnr < worst
}

/// `{"hook": "export_codes", "args": {plate, movie, strip: [x, y, w, h], name? "luma.codes", max?
/// 0.3}}`: the gradient strip of the import, rendered at the project's bit depth, kept more than
/// 8 bits: it carries less than `max` of the 8-bit staircase ([`compare::eight_bit_share`] against
/// the plate's strip, the middle half of the strip's rows of the first sampled frame). An export
/// that went through 8 bits carries most of it (a lossy codec smooths some away); one that kept
/// 10 bits carries none. (it counted distinct luma codes, which a lossy
/// codec's noise raises past 256 for an 8-bit ramp too.) The check is called `name`, so a
/// workflow can list its failure as known (HEVC Main10). With `eightBit: true` the check
/// is the other way round, for a control export fed 8-bit samples: it passes when the strip
/// carries at least `min` (default 0.4) of the staircase (so the workflow
/// shows the check can fail).
fn export_codes(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let a = cx.args;
    let name = a.get("name").and_then(Value::as_str).unwrap_or("luma.codes").to_string();
    let Some(s) = cx.backend.session() else { return fail(&name, "not a headless session") };
    let (Ok(plate), Ok(movie)) = (s.resolve_comp(a.get("plate")), s.resolve_comp(a.get("movie"))) else {
        return fail(&name, "args.plate / args.movie: the exported comp and the comp showing its import");
    };
    let (Some(pc), Some(mc)) = (s.project.comp(plate), s.project.comp(movie)) else { return fail(&name, "no such comp") };
    let Some((x, y, w, h)) = rect_arg(a.get("strip")) else { return fail(&name, "args.strip: [x, y, w, h]") };
    let Some(k) = cx.render.sampled.keys().next().copied() else { return fail(&name, "the checkpoint samples no frames (render.frames)") };
    let max = a.get("max").and_then(Value::as_f64).unwrap_or(0.3);
    let eight = a.get("eightBit").and_then(Value::as_bool).unwrap_or(false);
    let min = a.get("min").and_then(Value::as_f64).unwrap_or(0.4);
    let opts = effectcraft_render::RenderOpts { scale: 1.0, backend: effectcraft_render::Backend::Auto, ..Default::default() };
    let (want, got) = (s.render(plate, pc.frame_rate.tick_of(k), opts), s.render(movie, mc.frame_rate.tick_of(k), opts));
    match compare::eight_bit_share(&want, &got, (x, y + h / 4, w, (h / 2).max(1))) {
        Some(share) if eight => vec![Check::structure(
            &name,
            share >= min,
            format!(
                "the gradient strip of frame {k} carries {:.0} % of the 8-bit staircase (>= {:.0} %: the control went through 8 bits)",
                share * 100.0,
                min * 100.0
            ),
        )],
        Some(share) => vec![Check::structure(
            &name,
            share < max,
            format!("the gradient strip of frame {k} carries {:.0} % of the 8-bit staircase (< {:.0} %: more than 8 bits survive)", share * 100.0, max * 100.0),
        )],
        None => fail(&name, format!("frame {k}: the strip has no gradient to measure (an 8 bpc project, or no strip)")),
    }
}

/// `{"hook": "export_audio", "args": {plate, movie, kind: "pcm" | "lossy", tones? [440, 660], click?
/// 1.0, clickMs? 1.0, maxSpectralDb? 12}}`: the import's mix (48 kHz stereo) against the plate's:
/// - **export audio samples** (`pcm`: WAV, ProRes, Uncompressed): every sample within 1 LSB of 16 bits;
/// - **export audio spectrum** (`lossy`: AAC, Opus): the STFT spectral distance
///   ([`compare::spectral_distance`]) of each channel within `maxSpectralDb`;
/// - **export audio tones**: the left channel carries `tones[0]` and the right `tones[1]` in every
///   10 ms window ([`tone_problem`]);
/// - **export audio click**: the click lies within `clickMs` of the plate's ([`compare::click_shift_ms`];
///   a codec's priming is the decoder's job to remove).
fn export_audio(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "export audio";
    const RATE: u32 = 48_000;
    let a = cx.args;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let (Ok(plate), Ok(movie)) = (s.resolve_comp(a.get("plate")), s.resolve_comp(a.get("movie"))) else {
        return fail(NAME, "args.plate / args.movie: the exported comp and the comp showing its import");
    };
    let Some(pc) = s.project.comp(plate) else { return fail(NAME, "no such comp") };
    let n = (pc.duration.seconds() * f64::from(RATE)).round().max(0.0) as usize;
    let mix = |c| effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), c, effectcraft_time::Tick(0), n, RATE);
    let (want, got) = (mix(plate), mix(movie));
    let channel = |x: &[f32], c: usize| -> Vec<f32> { x.iter().skip(c).step_by(2).copied().collect() };
    let (wl, wr, gl, gr) = (channel(&want, 0), channel(&want, 1), channel(&got, 0), channel(&got, 1));
    let tones: Vec<f64> = a
        .get("tones")
        .and_then(Value::as_array)
        .map(|t| t.iter().filter_map(Value::as_f64).collect())
        .filter(|t: &Vec<f64>| t.len() == 2)
        .unwrap_or_else(|| vec![440.0, 660.0]);
    let click = a.get("click").and_then(Value::as_f64).unwrap_or(1.0);
    let mut out = vec![];
    if a.get("kind").and_then(Value::as_str) == Some("pcm") {
        let worst = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        out.push(Check::structure(
            "export audio samples",
            worst <= 1.0 / 32768.0 + 1e-7,
            format!("largest difference {:.2} LSB of 16 bits over {} samples per channel (<= 1)", worst * 32768.0, wl.len()),
        ));
    } else {
        let limit = a.get("maxSpectralDb").and_then(Value::as_f64).unwrap_or(12.0);
        out.push(match (compare::spectral_distance(&wl, &gl, RATE), compare::spectral_distance(&wr, &gr, RATE)) {
            (Ok(l), Ok(r)) => {
                Check::structure("export audio spectrum", l.max(r) <= limit, format!("STFT spectral distance left {l:.2} dB, right {r:.2} dB (<= {limit})"))
            }
            (Err(e), _) | (_, Err(e)) => Check::structure("export audio spectrum", false, e),
        });
    }
    let problem = tone_problem(&gl, RATE, &tones, 0, click)
        .map(|p| format!("left, {p}"))
        .or_else(|| tone_problem(&gr, RATE, &tones, 1, click).map(|p| format!("right, {p}")));
    out.push(match problem {
        None => Check::structure(
            "export audio tones",
            true,
            format!("left {} Hz, right {} Hz throughout", tones.first().copied().unwrap_or(0.0), tones.get(1).copied().unwrap_or(0.0)),
        ),
        Some(p) => Check::structure("export audio tones", false, p),
    });
    let limit = a.get("clickMs").and_then(Value::as_f64).unwrap_or(1.0);
    out.push(match compare::click_shift_ms(&wl, &gl, RATE, click, 0.05) {
        Some(ms) => {
            Check::structure("export audio click", ms.abs() <= limit, format!("the click is {ms:+.3} ms from the plate's at {click:.3} s (<= {limit})"))
        }
        None => Check::structure("export audio click", false, format!("no click near {click:.3} s in the import (or in the plate)")),
    });
    out
}

/// `{"hook": "export_loudness", "args": {movie: the comp showing the export's
/// import, target?: LUFS (-14), tolerance?: LU (0.5), ceiling?: dBTP (-1.0)}}`: the decoded export
/// (mixed at 48 kHz stereo over the comp's length) measures within `tolerance` of the target, and
/// its true peak is at most 0.1 dB over the ceiling.
fn export_loudness(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "export loudness";
    const RATE: u32 = 48_000;
    let a = cx.args;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let Ok(movie) = s.resolve_comp(a.get("movie")) else { return fail(NAME, "args.movie: the comp showing the export's import") };
    let Some(c) = s.project.comp(movie) else { return fail(NAME, "no such comp") };
    let n = (c.duration.seconds() * f64::from(RATE)).round().max(0.0) as usize;
    let mix = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), movie, effectcraft_time::Tick(0), n, RATE);
    let Ok(mut meter) = effectcraft_effects::loudness::LoudnessMeter::new(RATE, 2, false) else { return fail(NAME, "no meter at 48 kHz") };
    meter.push(&mix);
    let m = meter.snapshot();
    let target = a.get("target").and_then(Value::as_f64).unwrap_or(-14.0);
    let tolerance = a.get("tolerance").and_then(Value::as_f64).unwrap_or(0.5);
    let ceiling = a.get("ceiling").and_then(Value::as_f64).unwrap_or(-1.0);
    vec![
        match m.integrated {
            Some(i) => Check::structure("export loudness integrated", (i - target).abs() <= tolerance, format!("{i:.2} LUFS (target {target} ± {tolerance})")),
            None => Check::structure("export loudness integrated", false, "the import is silent"),
        },
        match m.true_peak {
            Some(tp) => Check::structure("export loudness true peak", tp <= ceiling + 0.1, format!("{tp:.2} dBTP (ceiling {ceiling}, + 0.1)")),
            None => Check::structure("export loudness true peak", false, "the import is silent"),
        },
    ]
}

/// `{"hook": "upscale_fx", "args": {plain: checkpoint, maxLevels?, sharper?: true,
/// crop?: [x0, y0, x1, y1] (fractions of the frame)}}`: a layer with the AI Upscale effect against
/// the same layer without it (the earlier checkpoint `plain`, the same sampled frames).
/// `maxLevels` (the CPU tier's bilinear stand-in): every sampled pixel inside `crop` (default the
/// whole frame) within that many 8-bit levels of the plain layer's (the effect put the pixels
/// where the layer's own scaling did). `sharper` (the GPU tier's model): the Laplacian energy
/// inside `crop` (line art) at least the plain layer's.
fn upscale_fx(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "upscale fx";
    let Some(plain) = cx.args.get("plain").and_then(Value::as_str) else { return fail(NAME, "args.plain: the checkpoint without the effect") };
    let Some(dir) = cx.dir.parent().map(|p| p.join(plain)) else { return fail(NAME, "no run folder") };
    let max = cx.args.get("maxLevels").and_then(Value::as_f64);
    let sharper = cx.args.get("sharper").and_then(Value::as_bool).unwrap_or(false);
    if max.is_none() && !sharper {
        return fail(NAME, "args: maxLevels and/or sharper");
    }
    let crop: [f64; 4] = match cx.args.get("crop") {
        None => [0.0, 0.0, 1.0, 1.0],
        Some(v) => {
            let c: Vec<f64> = v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
            match <[f64; 4]>::try_from(c) {
                Ok(c) => c,
                Err(_) => return fail(NAME, "args.crop: [x0, y0, x1, y1]"),
            }
        }
    };
    if cx.render.sampled.is_empty() {
        return fail(NAME, "no sampled frames");
    }
    let (mut worst, mut mine_e, mut plain_e) = (0u8, 0.0f64, 0.0f64);
    for (f, img) in &cx.render.sampled {
        let theirs = match crate::stored::read_full(&dir, *f) {
            Ok(i) => i,
            Err(e) => return fail(NAME, format!("{e} (is `{plain}` an earlier checkpoint with the same frames?)")),
        };
        if theirs.dimensions() != img.dimensions() {
            return fail(NAME, format!("frame {f}: {:?} vs {:?} in {plain}", img.dimensions(), theirs.dimensions()));
        }
        let (w, h) = img.dimensions();
        let inside = |x: u32, y: u32| {
            let (fx, fy) = (f64::from(x) / f64::from(w.max(1)), f64::from(y) / f64::from(h.max(1)));
            fx >= crop[0] && fx < crop[2] && fy >= crop[1] && fy < crop[3]
        };
        if let Some(max) = max {
            let d = img
                .enumerate_pixels()
                .filter(|(x, y, _)| inside(*x, *y))
                .map(|(x, y, p)| p.0.iter().zip(theirs.get_pixel(x, y).0).map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0))
                .max()
                .unwrap_or(0);
            if f64::from(d) > max {
                return fail(NAME, format!("frame {f}: {d} levels from {plain} inside the crop (<= {max})"));
            }
            worst = worst.max(d);
        }
        if sharper {
            mine_e += laplacian_energy(img, &inside).0;
            plain_e += laplacian_energy(&theirs, &inside).0;
        }
    }
    if sharper && mine_e < plain_e {
        return fail(NAME, format!("Laplacian energy {mine_e:.1} below {plain}'s {plain_e:.1}: not sharper than the layer's own scaling"));
    }
    let mut detail = vec![format!("{} frames against {plain}", cx.render.sampled.len())];
    if max.is_some() {
        detail.push(format!("within {worst} levels"));
    }
    if sharper {
        detail.push(format!("Laplacian energy {mine_e:.1} vs {plain_e:.1}"));
    }
    vec![Check::structure(NAME, true, detail.join(", "))]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exact_lossless_frame_counts_as_sampled() {
        assert!(is_worst(-1, f64::INFINITY, f64::INFINITY), "the first frame, identical to the plate");
        assert!(!is_worst(0, f64::INFINITY, f64::INFINITY));
        assert!(is_worst(0, 40.0, f64::INFINITY));
    }
    use serde_json::json;

    fn seg(src: (i128, i128), start: i64, speed: (i128, i128)) -> Segment {
        Segment { from: 0, to: 1000, clip: 0, src_fps: src, start, speed, last: 0, tone: 440.0, gain_db: 0.0, hold: None, silent: false, why: String::new() }
    }

    /// A held segment shows its one source frame whatever the comp frame.
    #[test]
    fn a_held_segment_shows_one_source_frame() {
        let mut s = seg((30, 1), 0, (1, 1));
        s.hold = Some(59);
        assert!((60..90).all(|k| s.source_frame(k, (30, 1)) == 59));
    }

    #[test]
    fn source_frames_are_exact_fractions() {
        let ntsc = (24_000, 1001);
        // 23.976 on 23.976: every source frame once.
        let s = seg(ntsc, 10, (1, 1));
        assert_eq!((10..20).map(|k| s.source_frame(k, ntsc)).collect::<Vec<_>>(), (0..10).collect::<Vec<_>>());
        // 30 fps on 23.976: floor(k × 1001 × 30 / 24000), a frame dropped every 4 or 5.
        let s = seg((30, 1), 0, (1, 1));
        assert_eq!((0..9).map(|k| s.source_frame(k, ntsc)).collect::<Vec<_>>(), [0, 1, 2, 3, 5, 6, 7, 8, 10]);
        // A 150 % stretch plays at 2/3: floor(2k / 3); 50 % at 2.
        assert_eq!((0..7).map(|k| seg(ntsc, 0, (2, 3)).source_frame(k, ntsc)).collect::<Vec<_>>(), [0, 0, 1, 2, 2, 3, 4]);
        assert_eq!((0..4).map(|k| seg(ntsc, 0, (2, 1)).source_frame(k, ntsc)).collect::<Vec<_>>(), [0, 2, 4, 6]);
        assert!((seg(ntsc, 0, (2, 3)).pitch() - 293.333).abs() < 0.01);
    }

    /// A reversed segment (Time-Reverse, speed -1) shows source frame `last − (k − in)`.
    #[test]
    fn a_reversed_segment_counts_its_source_frames_down_from_last() {
        let mut s = seg((30, 1), 0, (-1, 1));
        s.last = 59;
        assert_eq!((0..4).map(|k| s.source_frame(k, (30, 1))).collect::<Vec<_>>(), [59, 58, 57, 56]);
        assert_eq!(s.source_frame(59, (30, 1)), 0, "the last comp frame shows the first source frame");
        // Half speed backwards: each source frame twice (a clip stretched to 200 %, then reversed).
        let mut half = seg((30, 1), 0, (-1, 2));
        half.last = 59;
        assert_eq!((0..5).map(|k| half.source_frame(k, (30, 1))).collect::<Vec<_>>(), [59, 59, 58, 58, 57]);
        assert!((half.pitch() - 220.0).abs() < 1e-9, "the pitch is tone × |speed|");
        let parsed = |v: Value| Segment::parse(&v).map(|s| (s.speed, s.last));
        let base = json!({"from": 0, "to": 60, "clip": 1, "srcFps": [30, 1], "tone": 660});
        let with = |extra: Value| {
            let mut v = base.clone();
            v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            v
        };
        assert_eq!(parsed(with(json!({"speed": [-1, 1], "last": 59}))), Some(((-1, 1), 59)));
        assert_eq!(parsed(with(json!({"speed": [1, -1], "last": 59}))), Some(((-1, 1), 59)), "the sign moves to the numerator");
        assert_eq!(parsed(with(json!({"speed": [-1, 1]}))), None, "a reversed segment names the frame its in point shows");
        assert_eq!(parsed(with(json!({"speed": [0, 1]}))), None);
        assert_eq!(parsed(base.clone()), Some(((1, 1), 0)));
    }

    /// The reversed count against the engine's own layer time (the frame a
    /// 30 fps source shows is the floor of it, `FrameRate::frame_at`): exact at speed −1 and for a
    /// clip stretched to 200 %, then reversed; reversed, then stretched, it isn't (the limit the
    /// `source_frame` comment names), so a workflow doing that must check against a render.
    #[test]
    fn a_reversed_segment_matches_the_engines_time_reverse() {
        use effectcraft_engine::Session;
        let fr = effectcraft_time::FrameRate::new(30, 1);
        // The source frames the layer shows over its span (`last` = the in point's), and the
        // hook's count for them.
        let compare = |ops: &[(&str, Value)]| {
            let mut s = Session::default();
            s.execute("comp.new", json!({"name": "R", "width": 8, "height": 8, "duration": 2, "fps": 30})).unwrap();
            let lid = s.execute("layer.newSolid", json!({"name": "S", "color": "#808080"})).unwrap()["layer"].clone();
            for (cmd, p) in ops {
                let mut p = p.clone();
                p["layers"] = json!([lid.clone()]);
                s.execute(cmd, p).unwrap();
            }
            let comp = s.project.comps().next().map(|(_, c)| c.clone()).unwrap();
            let l = comp.layers.first().unwrap().clone();
            let (from, to) = (fr.frame_at(l.in_point), fr.frame_at(l.out_point));
            let engine: Vec<i64> = (from..to).map(|k| fr.frame_at(l.layer_time(fr.tick_of(k)))).collect();
            let mut seg = seg((30, 1), from, if l.stretch.abs() > 150.0 { (-1, 2) } else { (-1, 1) });
            seg.last = engine[0];
            let hook: Vec<i64> = (from..to).map(|k| seg.source_frame(k, (30, 1))).collect();
            (engine, hook)
        };
        let (engine, hook) = compare(&[("layer.timeReverse", json!({}))]);
        assert_eq!(engine.len(), 60);
        assert_eq!(hook, engine, "speed -1");
        let (engine, hook) = compare(&[("layer.timeStretch", json!({"percent": 200.0})), ("layer.timeReverse", json!({}))]);
        assert_eq!(engine.len(), 120);
        assert_eq!(hook, engine, "stretched to 200 %, then reversed");
        let (engine, hook) = compare(&[("layer.timeReverse", json!({})), ("layer.timeStretch", json!({"percent": -200.0}))]);
        assert_ne!(hook, engine, "reversed, then stretched: the in point sits on a frame's start (see `source_frame`)");
    }

    fn render_out(frames: Vec<i64>, barcodes: Vec<Option<FrameId>>, mono: Option<Vec<f32>>) -> RenderOut {
        RenderOut {
            frames,
            signatures: vec![],
            barcodes,
            sampled: Default::default(),
            hdr: Default::default(),
            size: (0, 0),
            audio: mono.map(|mono| crate::workflow::AudioOut { rate: 48_000, mono, rms_db: vec![], freqs: vec![], tones: vec![], max_step: 0.0 }),
            time: Default::default(),
        }
    }

    fn check<'a>(checks: &'a [Check], name: &str) -> &'a Check {
        checks.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no check {name}: {:?}", checks.iter().map(|c| &c.name).collect::<Vec<_>>()))
    }

    /// The `reversed` checkpoint's frames are judged: source frame 59 − k passes,
    /// the same frames in forward order (the clip not reversed) fail.
    #[test]
    fn edit_list_judges_a_reversed_segments_frames() {
        let args = json!({"fps": [30, 1], "amplitude": 0.3, "segments": [
            {"from": 0, "to": 60, "clip": 1, "srcFps": [30, 1], "start": 0, "speed": [-1, 1], "last": 59, "tone": 660, "why": "reversed"}
        ]});
        let id = |f: u32| Some(FrameId::new(f, 1));
        let frames = vec![0, 30, 59];
        let right = render_out(frames.clone(), vec![id(59), id(29), id(0)], None);
        let c = check(&edit_list_checks(&args, &right), "edit list frames").clone();
        assert!(c.pass, "{}", c.detail);
        assert!(c.detail.starts_with("3 frames"), "the frames are judged, not left to anyVideo: {}", c.detail);
        let forward = render_out(frames.clone(), vec![id(0), id(30), id(59)], None);
        let c = check(&edit_list_checks(&args, &forward), "edit list frames").clone();
        assert!(!c.pass && c.detail.contains("comp frame 0: expected clip 1 source frame 59, got clip 1 source frame 0"), "{}", c.detail);
        let off_by_one = render_out(frames.clone(), vec![id(58), id(29), id(0)], None);
        assert!(!check(&edit_list_checks(&args, &off_by_one), "edit list frames").pass, "the in point shows the frame at out minus one comp frame");
        // A second, reversed segment without `last` fails by name (it used
        // to be dropped, its frames then "expected no barcode").
        let mut two = args.clone();
        two["segments"][0]["to"] = json!(30);
        two["segments"].as_array_mut().unwrap().push(json!({"from": 30, "to": 60, "clip": 1, "srcFps": [30, 1], "start": 30, "speed": [-1, 1], "tone": 660}));
        let c = edit_list_checks(&two, &right);
        assert!(c.len() == 1 && !c[0].pass && c[0].detail.contains("segments[1]"), "{:?}", c.iter().map(|c| &c.detail).collect::<Vec<_>>());
    }

    /// Two clips cut at comp frame 30 (1 s at 30 fps) with 5 ms de-click ramps, as the engine renders them.
    fn ramped_cut(click: f32) -> Vec<f32> {
        let tone = |hz: f32, i: usize| 0.3 * (std::f32::consts::TAU * hz * i as f32 / 48_000.0).sin();
        let mut mono = vec![0.0f32; 96_000];
        for (i, v) in mono.iter_mut().enumerate() {
            *v = if i < 48_000 {
                tone(440.0, i) * ((48_000 - i) as f32 / 240.0).min(1.0)
            } else {
                tone(1760.0, i - 48_000) * ((i - 48_000) as f32 / 240.0).min(1.0)
            };
        }
        mono[48_000 + 3] += click;
        mono
    }

    /// The `cuts` check follows the clips' own tones and the de-click ramps: a
    /// ramped cut between 440 Hz and 1760 Hz (the steepest pitch the workflows cut to) passes, a
    /// click of 0.1 (a third of the amplitude, well under the old two-amplitudes bound) fails, and
    /// so does a cut with no ramps (a step as big as the tone's own swing).
    #[test]
    fn the_cut_check_catches_a_click_at_a_ramped_cut() {
        let args = json!({"fps": [30, 1], "amplitude": 0.3, "hardCuts": [30], "segments": [
            {"from": 0, "to": 30, "clip": 0, "srcFps": [30, 1], "start": 0, "tone": 440, "why": "a"},
            {"from": 30, "to": 60, "clip": 1, "srcFps": [30, 1], "start": 30, "speed": [2, 1], "tone": 880, "why": "b (1760 Hz)"}
        ]});
        let cuts = |mono: Vec<f32>| check(&edit_list_checks(&args, &render_out(vec![], vec![], Some(mono))), "edit list cuts").clone();
        let clean = cuts(ramped_cut(0.0));
        assert!(clean.pass, "{}", clean.detail);
        let click = cuts(ramped_cut(0.1));
        assert!(!click.pass && click.detail.contains("cut at comp frame 30"), "{}", click.detail);
        let mut hard = ramped_cut(0.0);
        for (i, v) in hard.iter_mut().enumerate().skip(47_000).take(2_000) {
            let (hz, phase) = if i < 48_000 { (440.0, 1.0) } else { (1760.0, 3.5) };
            *v = 0.3 * (std::f32::consts::TAU * hz * (i % 48_000) as f32 / 48_000.0 + phase).sin();
        }
        assert!(!cuts(hard).pass, "an unramped cut jumps");
        assert!(cut_step_limit(48_000.0, (0.3, 440.0), (0.3, 1760.0)) < 0.1, "tighter than the old bound (both amplitudes)");
    }

    #[test]
    fn arguments_parse() {
        assert_eq!(ratio(Some(&json!([24000, 1001])), (0, 1)), Some((24_000, 1001)));
        assert_eq!(ratio(Some(&json!(60)), (0, 1)), Some((60, 1)));
        assert_eq!(ratio(None, (1, 1)), Some((1, 1)));
        assert_eq!(ratio(Some(&json!([1, 0])), (1, 1)), None);
        assert_eq!(ranges(Some(&json!([[1, 2], [5, 9], "x"]))), [(1, 2), (5, 9)]);
        let s = Segment::parse(&json!({"from": 3, "to": 9, "clip": 2, "srcFps": [60, 1], "start": 3, "speed": [2, 1], "tone": 880, "gainDb": -6, "why": "w"}))
            .unwrap();
        assert_eq!((s.from, s.to, s.clip, s.src_fps, s.start, s.speed, s.gain_db), (3, 9, 2, (60, 1), 3, (2, 1), -6.0));
        assert!(Segment::parse(&json!({"from": 3, "to": 9, "clip": 2})).is_none(), "srcFps is required");
    }

    #[test]
    fn the_background_cells_avoid_the_barcode_digits_and_bars() {
        // Draw a bars clip frame and check the cells read its plain background colour.
        let b = crate::media::BarsClip { n: 1, fps: 30.0, ..Default::default() };
        let dir = crate::refs::test_root().join(format!("hooks-bg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let m = crate::media::generate("bars_clip", &b.to_params(), &dir).unwrap();
        let img = image::open(m.dir.join("bars1_0059.png")).unwrap().to_rgba8();
        let c = bg_colour(&compare::signature(&img));
        let want = crate::media::BARS_COLOURS[1];
        assert!((0..3).all(|k| (c[k] - f64::from(want[k])).abs() < 0.5), "{c:?} vs {want:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A dropped or doubled frame fails the barcode sequence; a lag passes only
    /// inside its slack; a later frame, an unreadable barcode and a wrong drawing id never do.
    #[test]
    fn the_barcode_sequence_flags_a_dropped_and_a_doubled_frame() {
        let id = |f: u32| Some(FrameId::new(f, crate::media::animation_frame(f).drawing));
        let right: Vec<_> = (0..48).map(id).collect();
        assert_eq!(barcode_problem(&right, 0), None);
        let mut dropped = right.clone();
        dropped.remove(20);
        dropped.push(id(47));
        assert!(barcode_problem(&dropped, 0).is_some_and(|m| m.contains("comp frame 20 shows frame 21")));
        let mut doubled = right.clone();
        doubled.insert(20, id(20));
        doubled.truncate(48);
        assert!(barcode_problem(&doubled, 0).is_some_and(|m| m.contains("comp frame 21 shows frame 20")));
        let mut lag = right.clone();
        lag[10] = id(9);
        assert!(barcode_problem(&lag, 0).is_some());
        assert_eq!(barcode_problem(&lag, 1), None, "a GIF frame that lags by one is inside its slack");
        let mut ahead = right.clone();
        ahead[10] = id(11);
        assert!(barcode_problem(&ahead, 3).is_some(), "a later frame never passes");
        let mut blank = right.clone();
        blank[3] = None;
        assert!(barcode_problem(&blank, 1).is_some_and(|m| m.contains("no readable barcode")));
        let mut wrong = right.clone();
        wrong[4] = Some(FrameId::new(4, 40));
        assert!(barcode_problem(&wrong, 0).is_some());
    }

    /// Each channel must carry its own tone outside the click's windows and the
    /// first and last 50 ms.
    #[test]
    fn a_channel_must_carry_its_own_tone_outside_the_click() {
        let tone = |hz: f32, n: usize| (0..n).map(|i| 0.3 * (std::f32::consts::TAU * hz * i as f32 / 48_000.0).sin()).collect::<Vec<f32>>();
        let left = tone(440.0, 48_000);
        let tones = [440.0, 660.0];
        assert_eq!(tone_problem(&left, 48_000, &tones, 0, 0.5), None);
        assert!(tone_problem(&left, 48_000, &tones, 1, 0.5).is_some_and(|m| m.contains("440 Hz") && m.contains("expected 660 Hz")));
        // A dropout from 0.50 s to 0.60 s is found at the first window after the click's own (0.56 s).
        let mut gap = left.clone();
        gap[24_000..28_800].fill(0.0);
        assert!(tone_problem(&gap, 48_000, &tones, 0, 0.5).is_some_and(|m| m.starts_with("0.56 s: no tone")));
        // Silence only in the click's windows (0.46 s to 0.56 s), or in the first and last 50 ms, is not judged.
        let mut quiet = left.clone();
        quiet[22_080..26_880].fill(0.0);
        quiet[..2400].fill(0.0);
        quiet[45_600..].fill(0.0);
        assert_eq!(tone_problem(&quiet, 48_000, &tones, 0, 0.5), None);
    }
}
