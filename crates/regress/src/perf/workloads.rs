//! The projects `perf` plays and exports, and their media.
//!
//! The media is generated once into `regression\media\perf_*` (folder names carry a version, so a
//! change here regenerates instead of reusing old files) with the app's own pipeline: a detailed
//! texture (value noise, deterministic) panned, zoomed and turned in a comp with a speech-like
//! sound, exported by the app's software H.264 encoder (AAC sound) into `take.mp4`, written into a
//! temporary folder and moved into place when complete. Every session after that is built from
//! commands, as a user would.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::compare::{Audio, write_wav};

/// Bumped when the generated media change.
pub const MEDIA_VERSION: u32 = 1;
/// Seconds of every generated take and sound (longer than any `--seconds` needs).
pub const TAKE_SECONDS: f64 = 20.0;
const TAKE_FPS: u32 = 30;
const RATE: u32 = 48_000;

/// Where media go and where a session keeps its scratch files.
pub struct Ctx {
    pub media: PathBuf,
    pub run_dir: PathBuf,
    /// The GPU path (`--gpu`): footage decodes on NVDEC as in the app.
    pub gpu: bool,
}

/// An edit made during playback (the UI-hitch check).
pub type Edit = fn(&mut Session) -> Result<(), String>;

/// A workload's project, ready to play.
pub struct Built {
    pub session: Session,
    pub comp: ItemId,
    /// How much of it plays without looping (seconds).
    pub seconds: f64,
    pub edit: Option<Edit>,
    /// Play is pressed right after a seek to this comp time (s) once the viewer
    /// has settled at the start, as a user clicks the ruler and presses Space: the first frame
    /// and the sound there are cold. `None`: Play from the settled first frame.
    pub cold: Option<f64>,
}

pub struct Workload {
    pub name: &'static str,
    pub about: &'static str,
    pub build: fn(&Ctx) -> Result<Built, String>,
    /// It gets the Cache Frames When Idle runs (`prefill_*`); off for the variants
    /// whose runs would repeat another workload's.
    pub prefill: bool,
    /// An import workload: the files it imports ([`super::import`]); `build` isn't
    /// used. Import workloads run only when named (`--only`).
    pub import: Option<super::import::Measure>,
}

pub const WORKLOADS: &[Workload] = &[
    Workload {
        name: "seq-4k",
        about: "an Edit-view sequence of one 4K H.264 take (30 fps, AAC): three cuts, two of them dissolves; the 8 s clip's out point trimmed by 1 s during playback (2020)",
        build: seq_4k,
        prefill: true,
        import: None,
    },
    Workload {
        name: "fx-1080",
        about: "a 1080p comp of a 1080p H.264 take under a heavy stack (Radiant Glow, Bokeh Blur, Jolt looks)",
        build: fx_1080,
        prefill: true,
        import: None,
    },
    Workload {
        name: "audio-dyn",
        about: "a 1080p comp whose three sound layers run Compressor / Parametric EQ / Gate (upstream) and Multiband / Expander / Limiter (rack dynamics)",
        build: audio_dyn,
        prefill: true,
        import: None,
    },
    Workload {
        name: "captions-2h",
        about: "a two-hour sequence with a Single-word caption track (about 20 000 captions, the 1005 fixture) and one caption edit during playback",
        build: captions_2h,
        prefill: true,
        import: None,
    },
    Workload {
        name: "seq-4k-full",
        about: "seq-4k played at Resolution Full (Adaptive steps down on 4K; no prefill runs: seq-4k's)",
        build: seq_4k_full,
        prefill: false,
        import: None,
    },
    Workload {
        name: "loop-fx",
        about: "fx-1080's stack plus audio-dyn's three dynamics chains, the work area a 2 s loop played from 1 s in (wraps under frame load; no prefill runs)",
        build: loop_fx,
        prefill: false,
        import: None,
    },
    // The import workloads (only with --only; no playback, export or prefill).
    Workload {
        name: "import-1080",
        about: "import: one 1080p H.264 take (20 s, AAC) dropped on the app, to its Project panel thumbnail (2004)",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_1080)),
    },
    Workload {
        name: "import-hevc",
        about: "import: one 4K HEVC movie (2 s, no sound)",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_hevc)),
    },
    Workload {
        name: "import-long",
        about: "import: one two-hour H.264 movie (128x72, 5 fps) with AAC sound",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_long)),
    },
    Workload {
        name: "import-stills",
        about: "import: 50 1080p PNG stills picked one by one",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_stills)),
    },
    Workload {
        name: "import-folder",
        about: "import: the folder of import-stills' 50 stills dropped (one bin)",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_folder)),
    },
    Workload {
        name: "import-20",
        about: "import: 20 files at once (12 1080p H.264 takes, 2 4K HEVC movies, the long movie, 4 stills, a WAV)",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_20)),
    },
    Workload {
        name: "import-user",
        about: "import: the files EFFECTCRAFT_PERF_IMPORT names (`;`-separated, read in place)",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Drop(super::import::files_user)),
    },
    Workload {
        name: "browse-1080",
        about: "Media Browser: a folder of 12 1080p H.264 takes opened, until their thumbnails settle",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Browse(super::import::files_browse_1080)),
    },
    Workload {
        name: "browse-hevc",
        about: "Media Browser: a folder of 2 4K HEVC movies opened, until their thumbnails settle",
        build: not_played,
        prefill: false,
        import: Some(super::import::Measure::Browse(super::import::files_browse_hevc)),
    },
    // Preview playback speed: cuts and the user's clip (only with --only; `cuts`).
    Workload {
        name: "cuts-10",
        about: "a 20 s Edit-view sequence cut every second from 10 files (1080p and 4K H.264, 4K HEVC, 1080p ProRes; the user's clip when EFFECTCRAFT_PERF_USER_CLIP names it), each at another source time; seeks after the played part (2005)",
        build: super::cuts::cuts_10,
        prefill: false,
        import: None,
    },
    Workload { name: "cuts-40", about: "cuts-10 cut every quarter second (40 cuts in 10 s)", build: super::cuts::cuts_40, prefill: false, import: None },
    Workload {
        name: "play-user",
        about: "the movie EFFECTCRAFT_PERF_USER_CLIP names (read in place) alone in a sequence",
        build: super::cuts::play_user,
        prefill: false,
        import: None,
    },
    // The opening of the sound (only with --only; `play_start`).
    Workload {
        name: "play-start-mkv",
        about: "Play right after a seek to 3 s in an Edit-view sequence of a two-track MKV (1080p H.264, two AAC tracks, the second picked; made once with ffmpeg) (2352)",
        build: super::play_start::mkv_seq,
        prefill: false,
        import: None,
    },
    Workload {
        name: "play-start-mkv-fx",
        about: "play-start-mkv's MKV in a 1080p comp under fx-1080's heavy stack, Play right after a seek to 3 s",
        build: super::play_start::mkv_fx,
        prefill: false,
        import: None,
    },
    Workload {
        name: "play-start-mp4",
        about: "Play right after a seek to 3 s in an Edit-view sequence of the 1080p H.264 take (AAC)",
        build: super::play_start::mp4_seq,
        prefill: false,
        import: None,
    },
    Workload {
        name: "play-start-mp4-fx",
        about: "fx-1080 (the 1080p take under the heavy stack), Play right after a seek to 3 s",
        build: super::play_start::mp4_fx,
        prefill: false,
        import: None,
    },
    Workload {
        name: "play-start-user",
        about: "Play right after a seek to 3 s in a sequence of the movie EFFECTCRAFT_PERF_USER_CLIP names (read in place)",
        build: super::play_start::user_seq,
        prefill: false,
        import: None,
    },
];

/// An import workload's `build`: it is never played.
fn not_played(_: &Ctx) -> Result<Built, String> {
    Err("an import workload isn't played".into())
}

/// The workload called `name`.
pub fn find(name: &str) -> Option<&'static Workload> {
    WORKLOADS.iter().find(|w| w.name == name)
}

// ---------------------------------------------------------------- helpers

pub(crate) fn ex(s: &mut Session, cmd: &str, params: Value) -> Result<Value, String> {
    s.execute(cmd, params).map_err(|e| format!("{cmd}: {e}"))
}

/// The id at JSON pointer `ptr` of a command's result.
pub(crate) fn id(v: &Value, ptr: &str) -> Result<u64, String> {
    v.pointer(ptr).and_then(Value::as_u64).ok_or_else(|| format!("no id at {ptr} in {v}"))
}

pub(crate) fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

pub(crate) fn session(ctx: &Ctx) -> Result<Session, String> {
    let s = crate::session::cpu_session(&ctx.run_dir)?;
    // The app decodes on NVDEC when it can; the CPU path keeps everything on the CPU.
    effectcraft_media::set_hardware_decode(ctx.gpu);
    Ok(s)
}

/// Open `comp` in the viewer at time 0.
pub(crate) fn open(s: &mut Session, comp: u64) -> Result<(), String> {
    ex(s, "comp.open", json!({"comp": comp}))?;
    ex(s, "time.set", json!({"time": 0.0}))?;
    Ok(())
}

fn hash(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ u64::from(seed).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth value noise in 0..1 at pixel (x, y) for cells of `cell` pixels.
fn value_noise(x: u32, y: u32, cell: u32, seed: u32) -> f32 {
    let (cx, cy) = (x / cell, y / cell);
    let (fx, fy) = ((x % cell) as f32 / cell as f32, (y % cell) as f32 / cell as f32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx), s(fy));
    let a = hash(cx, cy, seed) + (hash(cx + 1, cy, seed) - hash(cx, cy, seed)) * sx;
    let b = hash(cx, cy + 1, seed) + (hash(cx + 1, cy + 1, seed) - hash(cx, cy + 1, seed)) * sx;
    a + (b - a) * sy
}

/// A detailed, deterministic colour texture (three octaves of value noise per channel).
pub fn texture(w: u32, h: u32) -> image::RgbImage {
    image::RgbImage::from_fn(w, h, |x, y| {
        let px = [0u32, 1, 2].map(|c| {
            let v = 0.6 * value_noise(x, y, 160, 11 + c) + 0.3 * value_noise(x, y, 28, 23 + c) + 0.1 * value_noise(x, y, 5, 37 + c);
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        });
        image::Rgb(px)
    })
}

/// A speech-like stereo sound of `seconds`: syllables (a voiced tone with harmonics) of 120–320
/// ms in phrases, over a quiet noise floor, so dynamics effects open, close and compress.
pub fn speechlike(seconds: f64, voice: u32) -> Audio {
    let n = (seconds * f64::from(RATE)).round() as usize;
    let f0 = 110.0 + 45.0 * f64::from(voice);
    let mut samples = Vec::with_capacity(n * 2);
    let (mut syl_end, mut syl_start, mut amp, mut k) = (0usize, 0usize, 0.0f64, 0u32);
    for i in 0..n {
        if i >= syl_end {
            k += 1;
            let r = |m: u32| f64::from(hash(k, m, voice));
            // A pause after every few syllables.
            let gap = if k % 5 == 0 { 0.25 + 0.4 * r(1) } else { 0.03 * r(2) };
            syl_start = i + (gap * f64::from(RATE)) as usize;
            syl_end = syl_start + ((0.12 + 0.2 * r(3)) * f64::from(RATE)) as usize;
            amp = 0.15 + 0.6 * r(4);
        }
        let t = i as f64 / f64::from(RATE);
        let env = if i >= syl_start && i < syl_end {
            let p = (i - syl_start) as f64 / (syl_end - syl_start).max(1) as f64;
            amp * (std::f64::consts::PI * p).sin()
        } else {
            0.0
        };
        let tone: f64 = (1..=5).map(|h| (std::f64::consts::TAU * f0 * f64::from(h) * t).sin() / f64::from(h)).sum();
        let noise = (f64::from(hash(i as u32, 7, voice)) - 0.5) * 0.004;
        let v = (0.35 * env * tone + noise) as f32;
        samples.extend([v, v]);
    }
    Audio { rate: RATE, channels: 2, samples }
}

/// Run `make` into a temporary folder beside `dir` and move it into place when it succeeds (an
/// interrupted run never leaves a half-written folder); reuse `dir` when `done` exists in it.
fn cached(dir: &Path, done: &str, make: impl FnOnce(&Path) -> Result<(), String>) -> Result<PathBuf, String> {
    if dir.join(done).is_file() {
        return Ok(dir.to_path_buf());
    }
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    make(&tmp)?;
    let _ = std::fs::remove_dir_all(dir);
    if let Err(e) = std::fs::rename(&tmp, dir) {
        let _ = std::fs::remove_dir_all(&tmp);
        if !dir.join(done).is_file() {
            return Err(format!("{}: {e}", dir.display()));
        }
    }
    Ok(dir.to_path_buf())
}

/// The take at `w` × `h`: [`TAKE_SECONDS`] at 30 fps, H.264 (software) with AAC sound. Returns
/// the movie's path.
pub fn take(media: &Path, w: u32, h: u32) -> Result<PathBuf, String> {
    let dir = media.join(format!("perf_take-{w}x{h}-v{MEDIA_VERSION}"));
    let dir = cached(&dir, "take.mp4", |tmp| {
        eprintln!("perf: generating the {w}x{h} take (once) in {}", tmp.display());
        let tex = tmp.join("texture.png");
        texture(w, h).save(&tex).map_err(|e| format!("{}: {e}", tex.display()))?;
        let wav = tmp.join("voice.wav");
        write_wav(&wav, &speechlike(TAKE_SECONDS, 0))?;
        let mut s = crate::session::cpu_session(tmp)?;
        let c = id(&ex(&mut s, "comp.new", json!({"name": "Take", "width": w, "height": h, "frameRate": TAKE_FPS, "duration": TAKE_SECONDS}))?, "/comp")?;
        let ti = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&tex)]}))?, "/items/0")?;
        let wi = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&wav)]}))?, "/items/0")?;
        let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": ti}))?, "/layer")?;
        ex(&mut s, "layer.addItem", json!({"comp": c, "item": wi}))?;
        let (cx, cy) = (f64::from(w) / 2.0, f64::from(h) / 2.0);
        for (t, dx, dy, sc, rot) in [(0.0, 0.0, 0.0, 115.0, 0.0), (TAKE_SECONDS / 2.0, 0.08, -0.05, 140.0, 6.0), (TAKE_SECONDS, -0.06, 0.04, 120.0, -4.0)] {
            let pos = [cx + dx * f64::from(w), cy + dy * f64::from(h)];
            ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/position", "time": t, "value": pos}))?;
            ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/scale", "time": t, "value": [sc, sc]}))?;
            ex(&mut s, "prop.addKey", json!({"layer": l, "path": "transform/rotation", "time": t, "value": rot}))?;
        }
        let out = tmp.join("take.mp4");
        ex(&mut s, "renderQueue.add", json!({"comp": c, "format": "h264", "encoder": "software", "output": path_str(&out)}))?;
        let r = ex(&mut s, "renderQueue.render", json!({"wait": true}))?;
        let status = r.pointer("/items/0/status").and_then(Value::as_str).unwrap_or("");
        if status != "Done" || !out.is_file() {
            return Err(format!("the take's export didn't finish: {r}"));
        }
        let _ = std::fs::remove_file(&tex);
        Ok(())
    })?;
    Ok(dir.join("take.mp4"))
}

/// Three speech-like sounds for `audio-dyn`.
pub fn voices(media: &Path) -> Result<[PathBuf; 3], String> {
    let dir = media.join(format!("perf_voices-v{MEDIA_VERSION}"));
    let dir = cached(&dir, "voice2.wav", |tmp| {
        for v in 0..3 {
            write_wav(&tmp.join(format!("voice{v}.wav")), &speechlike(TAKE_SECONDS, v + 1))?;
        }
        Ok(())
    })?;
    Ok([0, 1, 2].map(|v| dir.join(format!("voice{v}.wav"))))
}

// ---------------------------------------------------------------- the workloads

fn seq_4k(ctx: &Ctx) -> Result<Built, String> {
    let movie = take(&ctx.media, 3840, 2160)?;
    let mut s = session(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&movie)]}))?, "/items/0")?;
    let seq = id(&ex(&mut s, "sequence.fromFootage", json!({"item": item}))?, "/comp")?;
    // The same take again at 4, 8 and 12 s: hard cuts (its picture jumps back to its start).
    let mut clips = vec![];
    for t in [4.0, 8.0, 12.0] {
        clips.push(id(&ex(&mut s, "clip.add", json!({"comp": seq, "item": item, "lane": 0, "time": t, "mode": "overwrite"}))?, "/layer")?);
    }
    // Dissolves on the last two cuts. moving the clips, as before (Ripple off now
    // takes the overlap from the handles), so the workload stays the same.
    for k in &clips[1..] {
        ex(&mut s, "clip.transition", json!({"comp": seq, "layer": k, "kind": "dissolve", "curve": "linear", "length": 0.5, "ripple": true}))?;
    }
    open(&mut s, seq)?;
    // The edit after the cache bar has filled (frames outside the trim kept).
    Ok(Built { session: s, comp: ItemId(seq), seconds: 30.0, edit: Some(trim_8s_clip), cold: None })
}

/// `seq-4k`'s edit during playback: the clip cut in at 8 s (the one playing at 9 s;
/// its dissolve moves its in point) loses its last second, without ripple.
fn trim_8s_clip(s: &mut Session) -> Result<(), String> {
    let at = Tick::from_seconds_f64(9.0);
    let (comp, layer) = s
        .active_comp_id()
        .and_then(|c| s.project.comp(c).and_then(|comp| comp.layers.iter().find(|l| l.in_point <= at && l.out_point > at).map(|l| (c.0, l.id.0))))
        .ok_or("seq-4k: no clip at 9 s")?;
    ex(s, "clip.trim", json!({"comp": comp, "layers": [layer], "edge": "out", "delta": -1.0, "ripple": false}))?;
    Ok(())
}

/// `seq-4k` at Resolution Full: on 4K, Adaptive has steps below the viewer's scale.
fn seq_4k_full(ctx: &Ctx) -> Result<Built, String> {
    let mut b = seq_4k(ctx)?;
    ex(&mut b.session, "view.res.full", json!({}))?;
    Ok(b)
}

/// The heavy stack of `fx-1080` (and of `play-start-mkv-fx`).
pub(crate) const FX_LOOKS: [&str; 3] = ["ec.stylize.radiantglow/hype", "ec.blur.bokeh/hex-bokeh-city", "ec.stylize.flicker/hologram"];

pub(crate) fn fx_1080(ctx: &Ctx) -> Result<Built, String> {
    let movie = take(&ctx.media, 1920, 1080)?;
    let mut s = session(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&movie)]}))?, "/items/0")?;
    let c = id(&ex(&mut s, "comp.new", json!({"name": "FX", "width": 1920, "height": 1080, "frameRate": TAKE_FPS, "duration": TAKE_SECONDS}))?, "/comp")?;
    let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": item}))?, "/layer")?;
    for look in FX_LOOKS {
        ex(&mut s, "effect.applyWithLook", json!({"comp": c, "layers": [l], "look": crate::sig_looks::look(look)}))?;
    }
    open(&mut s, c)?;
    Ok(Built { session: s, comp: ItemId(c), seconds: TAKE_SECONDS - 1.0, edit: None, cold: None })
}

fn audio_dyn(ctx: &Ctx) -> Result<Built, String> {
    let mut s = session(ctx)?;
    let c = id(&ex(&mut s, "comp.new", json!({"name": "Dynamics", "width": 1920, "height": 1080, "frameRate": TAKE_FPS, "duration": TAKE_SECONDS}))?, "/comp")?;
    ex(&mut s, "layer.newSolid", json!({"comp": c, "color": "#405060"}))?;
    voice_layers(ctx, &mut s, c)?;
    open(&mut s, c)?;
    Ok(Built { session: s, comp: ItemId(c), seconds: TAKE_SECONDS - 1.0, edit: None, cold: None })
}

/// `fx-1080`'s comp with `audio-dyn`'s sound layers, its work area `[0, 2)` played
/// as a loop (Preview ▸ range Work Area, Loop) from 1 s in, so the first wrap comes a second
/// after Play and every pass after it renders and mixes again.
fn loop_fx(ctx: &Ctx) -> Result<Built, String> {
    let mut b = fx_1080(ctx)?;
    let c = b.comp.0;
    voice_layers(ctx, &mut b.session, c)?;
    ex(&mut b.session, "comp.workArea", json!({"start": 0.0, "end": 2.0}))?;
    ex(&mut b.session, "playback.settings.set", json!({"range": "workArea", "loop": true}))?;
    ex(&mut b.session, "time.set", json!({"time": 1.0}))?;
    Ok(Built { seconds: 600.0, ..b })
}

/// `audio-dyn`'s three speech-like sound layers with their dynamics chains, added to comp `c`.
fn voice_layers(ctx: &Ctx, s: &mut Session, c: u64) -> Result<(), String> {
    let wavs = voices(&ctx.media)?;
    let chains: [&[&str]; 3] = [
        // Upstream's dynamics (`audio_fx`): their own pre-roll path.
        &["ec.audio.compressor", "ec.audio.parametriceq", "ec.audio.gate"],
        // The fork's rack dynamics: the rack host's path.
        &["ec.audio.multiband", "ec.audio.parametriceq", "ec.audio.expander"],
        &["ec.audio.compressor", "ec.audio.parametriceq", "ec.audio.limiter"],
    ];
    for (wav, chain) in wavs.iter().zip(chains) {
        let item = id(&ex(s, "file.import", json!({"paths": [path_str(wav)]}))?, "/items/0")?;
        let l = id(&ex(s, "layer.addItem", json!({"comp": c, "item": item}))?, "/layer")?;
        for fx in chain {
            ex(s, "effect.apply", json!({"layers": [l], "effect": fx}))?;
        }
    }
    Ok(())
}

/// Two hours of 1080p footage with sound, all in memory (the earlier fixture's importer): a flat
/// grey picture and a quiet tone, so the caption track is what costs.
struct TwoHours {
    frame: Arc<Image>,
}

impl effectcraft_engine::Importer for TwoHours {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 1920,
            height: 1080,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(7300.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

impl FootageSource for TwoHours {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        Some(self.frame.clone())
    }

    fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = t.to_units_floor(i64::from(rate.max(1)));
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames as i64 {
            let v = (0.1 * (std::f64::consts::TAU * 220.0 * (first + i) as f64 / f64::from(rate.max(1))).sin()) as f32;
            out.extend([v, v]);
        }
        Some(out)
    }
}

fn captions_2h(_ctx: &Ctx) -> Result<Built, String> {
    let mut img = Image::new(1920, 1080);
    img.data.iter_mut().for_each(|p| *p = [0.25, 0.25, 0.25, 1.0]);
    let src = Arc::new(TwoHours { frame: Arc::new(img) });
    let mut s = Session { footage: src.clone(), importer: Some(src), ..Default::default() };
    ex(&mut s, "project.setup", json!({"name": "Long", "width": 1920, "height": 1080, "frameRate": 30, "duration": 7300}))?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": ["/perf/captions-two-hours.mp4"]}))?, "/items/0")?;
    let words: Vec<Value> = (0..20_000).map(|i| json!({"text": format!("word{i}"), "start": f64::from(i) * 0.36, "end": f64::from(i) * 0.36 + 0.3})).collect();
    ex(&mut s, "captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 7200]]}))?;
    ex(&mut s, "clip.add", json!({"item": item, "lane": 0, "time": 0}))?;
    ex(&mut s, "captions.addTrack", json!({"mode": "single"}))?;
    let comp = s.active_comp_id().ok_or("captions-2h: no active sequence")?;
    ex(&mut s, "time.set", json!({"time": 0.0}))?;
    Ok(Built { session: s, comp, seconds: 7000.0, edit: Some(edit_caption), cold: None })
}

/// The edit during `captions-2h`'s playback: one caption's text (the 4 000th).
fn edit_caption(s: &mut Session) -> Result<(), String> {
    let layer =
        s.active_comp().and_then(|c| c.layers.iter().filter(|l| l.caption.is_some()).nth(4_000).map(|l| l.id.0)).ok_or("captions-2h: no 4 000th caption")?;
    ex(s, "captions.editText", json!({"layer": layer, "text": "edited"}))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_texture_and_the_sound_are_deterministic_and_not_flat() {
        let a = texture(64, 36);
        assert_eq!(a, texture(64, 36));
        let lum: Vec<u8> = a.pixels().map(|p| p.0[0]).collect();
        assert!(lum.iter().max() > lum.iter().min(), "detail");
        let s = speechlike(2.0, 1);
        assert_eq!(s, speechlike(2.0, 1));
        assert_eq!(s.samples.len(), 2 * 96_000);
        let loud = s.samples.iter().filter(|v| v.abs() > 0.05).count();
        let quiet = s.samples.iter().filter(|v| v.abs() < 0.003).count();
        assert!(loud > 1000 && quiet > 1000, "syllables and pauses: {loud} loud, {quiet} quiet");
    }

    #[test]
    fn every_workload_has_a_unique_name() {
        let mut names: Vec<&str> = WORKLOADS.iter().map(|w| w.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), WORKLOADS.len());
        assert!(find("seq-4k").is_some() && find("nope").is_none());
    }
}
