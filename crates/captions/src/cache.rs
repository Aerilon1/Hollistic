//! Thin commands — the names of the files a recognition run writes: the transcript
//! cache (`<config>/transcripts`) and the speech pieces' temp WAVs. Moved from the engine's
//! `commands/captions.rs`.

use effectcraft_project::Footage;
use effectcraft_project::captions::Transcript;

use crate::plan::Need;
use crate::speech::Request;

/// The cache file of one footage track recognised with `req`'s settings.
pub fn cache_name(f: &Footage, track: u32, req: &Request) -> String {
    let (model, lang) = (req.model.as_str(), req.language.as_deref().unwrap_or(""));
    let (len, mtime) = std::fs::metadata(&f.path)
        .map(|m| (m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0)))
        .unwrap_or((0, 0));
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in f.path.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    let lang = if lang.is_empty() { "auto" } else { lang };
    // Alignment, verbatim and the vocabulary change the words too; `REV` changes when the
    // recogniser's recipe does (r2: a style hint on every window keeps punctuation;
    // r3: the native recogniser and aligner in the ML worker).
    const REV: &str = "r3";
    let mut o: u64 = 0xcbf2_9ce4_8422_2325;
    // And the quality asked for (none: the hash of before, so the transcripts
    // cached until now stay the default's).
    // And a translation (none: the hash of before).
    let task = if req.translate { "translate" } else { "" };
    // And the precision when it isn't bf16 (none: the hash of before).
    let precision = if req.precision.is_empty() { String::new() } else { format!("\u{1f}{}", req.precision) };
    for b in format!("{REV}{}{}{}{}{task}{precision}", req.align, req.verbatim, req.hotwords.join("\u{1f}"), req.quality).bytes() {
        o = (o ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}-{len}-{mtime}-t{track}-{}-{lang}-{:08x}.json", model.replace(['/', '\\', ' '], "_"), o as u32)
}

/// Delete the cache files of earlier versions of `name`'s file (same path, another
/// size or modification time): they can never match again, and nothing else removed them.
pub fn prune_cache(dir: &std::path::Path, name: &str) {
    let mut parts = name.splitn(4, '-');
    let (Some(path), Some(len), Some(mtime)) = (parts.next(), parts.next(), parts.next()) else { return };
    // An unreadable file (offline drive, being rewritten) names no version:
    // the current version's entry stays.
    if (len, mtime) == ("0", "0") {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let n = e.file_name().to_string_lossy().to_string();
        let mut q = n.splitn(4, '-');
        // And the temp file a cut write of an earlier version left behind.
        if q.next() == Some(path) && (n.ends_with(".json") || n.contains(".json.tmp-")) && (q.next(), q.next()) != (Some(len), Some(mtime)) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// A speech piece's temp file: the process id and a counter make it unique, so
/// two instances (or the CLI and the app, whose item ids both start at 1) captioning at once
/// don't overwrite each other's pieces.
pub fn piece_path(dir: &std::path::Path, item: u64, second: u64) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dir.join(format!("piece-{}-{n}-{item}-{second}.wav", std::process::id()))
}

/// The precision word of a recognition's `engine` (`whisper large-v3-turbo
/// accurate f16 + mms-fa` → `f16`; the worker names what isn't bf16 on CUDA:
/// `effectcraft_ml_protocol::precision::engine_tag`), `""` when it names none.
pub fn engine_precision(engine: &str) -> &str {
    engine.split_whitespace().find(|w| matches!(*w, "f16" | "f32")).unwrap_or("")
}

/// Merge `t` (a need's words, or a finished piece's) into the transcript cache of
/// `need`'s footage track.
pub fn write_cache(dir: Option<&std::path::Path>, need: &Need, req: &Request, t: &Transcript) {
    write_cache_with(dir, need, req, t, |f, data| {
        use std::io::Write;
        f.write_all(data)?;
        f.sync_all()
    });
}

/// [`write_cache`] with an injectable temp-file writer (tests cut a write short).
/// The merged file goes through [`write_atomic_with`], so a crash, a kill or a failed write
/// leaves the old cache file whole: a torn file would fail to parse and its words would be lost.
pub fn write_cache_with(
    dir: Option<&std::path::Path>,
    need: &Need,
    req: &Request,
    t: &Transcript,
    write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>,
) {
    let Some(dir) = dir else { return };
    // Named by the precision the words were recognised at (their `engine`), not
    // by the request's guess.
    let req = Request { precision: engine_precision(&t.engine).to_string(), ..req.clone() };
    let name = cache_name(&need.footage, need.track, &req);
    prune_cache(dir, &name);
    let path = dir.join(name);
    // Merge with what the cache already had for this file.
    let mut all = std::fs::read_to_string(&path).ok().and_then(|x| serde_json::from_str::<Transcript>(&x).ok()).unwrap_or_default();
    all.merge(t);
    let _ = std::fs::create_dir_all(dir);
    // A transcript that doesn't serialise writes nothing (it wrote an empty file).
    let Ok(json) = serde_json::to_string(&all) else { return };
    if let Err(e) = write_atomic_with(&path, json.as_bytes(), write) {
        log::warn!("transcript cache {}: {e}", path.display());
    }
}

/// Write `data` to `path` through a temp file in the same folder
/// (`<name>.tmp-<pid>-<n>`, never an existing file), then rename it over `path`: readers see the
/// old file or the new one, never a torn one. A failed write or rename removes the temp file and
/// leaves `path` as it was. (Two writers still race: the last rename wins, which a cache accepts.)
/// `effectcraft-captions` sits below the engine, so the engine's `config::atomic_write` isn't
/// reachable here.
pub fn write_atomic_with(path: &std::path::Path, data: &[u8], write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut made = None;
    for _ in 0..16 {
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_file_name(format!("{name}.tmp-{}-{n}", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => {
                made = Some((f, tmp));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let Some((mut f, tmp)) = made else { return Err(std::io::Error::other("no free temporary file name")) };
    let written = write(&mut f, data);
    // Closed before the rename (Windows can't rename an open file).
    drop(f);
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}
