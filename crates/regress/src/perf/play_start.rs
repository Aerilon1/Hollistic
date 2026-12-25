//! The `play-start` workloads: the opening of a preview's sound (E2: up to a second
//! of it went missing at Play, especially on MKV and under load). Each presses Play right after a
//! seek ([`Built::cold`]), so the first frame and the audio read there are cold, and the trace's
//! `start_gap_ms` / `start_quiet_ms` say how much of the opening wasn't heard. A two-track MKV
//! (the take's H.264 copied, two AAC tracks, the second one played) and the MP4 take, each in a
//! sequence and in a comp under `fx-1080`'s heavy stack. The sessions write conformed audio, as
//! the app does by default (the first read of a file starts its conform).
//!
//! ffmpeg makes the MKV once (it is a fixture generator only: AGENTS.md § 2); without it the MKV
//! workloads fail with a note and the MP4 ones still run.

use std::path::{Path, PathBuf};
use std::process::Command;

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::project::audio_tracks::PATH as AUDIO_TRACK;
use serde_json::json;

use super::workloads::{Built, Ctx, FX_LOOKS, MEDIA_VERSION, TAKE_SECONDS, ex, id, open, path_str, session, take, voices};

/// Where Play is pressed (comp seconds): past the first GOP, not on a cut.
const SEEK_TO: f64 = 3.0;

/// The play-start workloads run only when named (`--only`).
pub fn named_only(name: &str) -> bool {
    name.starts_with("play-start")
}

/// The two-track MKV: the 1080p take's picture (copied) and two AAC tracks, the take's own
/// speech-like sound and a second voice. Returns its path.
pub fn two_track_mkv(media: &Path) -> Result<PathBuf, String> {
    let movie = take(media, 1920, 1080)?;
    let [_, voice, _] = voices(media)?;
    let dir = media.join(format!("perf_play-start-v{MEDIA_VERSION}"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let out = dir.join("two-tracks.mkv");
    if out.is_file() {
        return Ok(out);
    }
    let tmp = dir.join(format!(".two-tracks-{}.mkv", std::process::id()));
    eprintln!("perf: making the two-track MKV (once) with ffmpeg in {}", dir.display());
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&movie)
        .arg("-i")
        .arg(&voice)
        .args(["-map", "0:v", "-c:v", "copy", "-map", "0:a", "-map", "1:a", "-c:a", "aac", "-b:a", "160k", "-t"])
        .arg(format!("{TAKE_SECONDS}"))
        .arg(&tmp)
        .status();
    match status {
        Ok(s) if s.success() => std::fs::rename(&tmp, &out).map_err(|e| format!("{}: {e}", out.display()))?,
        Ok(s) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("ffmpeg failed making the two-track MKV ({s})"));
        }
        Err(e) => return Err(format!("the MKV workloads need ffmpeg (a fixture generator) on PATH: {e}")),
    }
    Ok(out)
}

/// A session that writes conformed audio into the run folder, as the app does into its own.
fn conforming(ctx: &Ctx) -> Result<Session, String> {
    let s = session(ctx)?;
    let dir = ctx.run_dir.join("conformed-audio");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    s.footage.set_conform_folder(Some(dir));
    Ok(s)
}

/// Every layer of `comp` with an Audio Track popup plays track `track` (0 = the first).
fn pick_track(s: &mut Session, comp: u64, track: u32) -> Result<(), String> {
    let layers: Vec<u64> =
        s.project.comp(ItemId(comp)).map(|c| c.layers.iter().filter(|l| l.props.prop(AUDIO_TRACK).is_some()).map(|l| l.id.0).collect()).unwrap_or_default();
    if layers.is_empty() {
        return Err("play-start: no layer has an Audio Track popup (the MKV has one audio track?)".into());
    }
    for l in layers {
        ex(s, "prop.set", json!({"layer": l, "path": AUDIO_TRACK, "value": track}))?;
    }
    Ok(())
}

/// `movie` alone in a sequence (its audio track `track`), Play after a seek.
fn seq(ctx: &Ctx, movie: &Path, track: Option<u32>) -> Result<Built, String> {
    let mut s = conforming(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(movie)]}))?, "/items/0")?;
    let seq = id(&ex(&mut s, "sequence.fromFootage", json!({"item": item}))?, "/comp")?;
    open(&mut s, seq)?;
    if let Some(t) = track {
        pick_track(&mut s, seq, t)?;
    }
    Ok(Built { session: s, comp: ItemId(seq), seconds: TAKE_SECONDS - SEEK_TO - 1.0, edit: None, cold: Some(SEEK_TO) })
}

/// `movie` in a 1080p comp under `fx-1080`'s stack, Play after a seek.
fn fx(ctx: &Ctx, movie: &Path, track: Option<u32>) -> Result<Built, String> {
    let mut s = conforming(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(movie)]}))?, "/items/0")?;
    let c = id(&ex(&mut s, "comp.new", json!({"name": "FX", "width": 1920, "height": 1080, "frameRate": 30, "duration": TAKE_SECONDS}))?, "/comp")?;
    let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": item}))?, "/layer")?;
    for look in FX_LOOKS {
        ex(&mut s, "effect.applyWithLook", json!({"comp": c, "layers": [l], "look": crate::sig_looks::look(look)}))?;
    }
    open(&mut s, c)?;
    if let Some(t) = track {
        pick_track(&mut s, c, t)?;
    }
    Ok(Built { session: s, comp: ItemId(c), seconds: TAKE_SECONDS - SEEK_TO - 1.0, edit: None, cold: Some(SEEK_TO) })
}

pub fn mkv_seq(ctx: &Ctx) -> Result<Built, String> {
    seq(ctx, &two_track_mkv(&ctx.media)?, Some(1))
}

pub fn mkv_fx(ctx: &Ctx) -> Result<Built, String> {
    fx(ctx, &two_track_mkv(&ctx.media)?, Some(1))
}

pub fn mp4_seq(ctx: &Ctx) -> Result<Built, String> {
    seq(ctx, &take(&ctx.media, 1920, 1080)?, None)
}

pub fn mp4_fx(ctx: &Ctx) -> Result<Built, String> {
    fx(ctx, &take(&ctx.media, 1920, 1080)?, None)
}

/// The movie `EFFECTCRAFT_PERF_USER_CLIP` names (read in place) in a sequence, Play after a seek.
pub fn user_seq(ctx: &Ctx) -> Result<Built, String> {
    let clip = super::cuts::user_clip()?.ok_or_else(|| format!("play-start-user: set {} to a movie", super::cuts::USER_CLIP_VAR))?;
    seq(ctx, &clip, None)
}
