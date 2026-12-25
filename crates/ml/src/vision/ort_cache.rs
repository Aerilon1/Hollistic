//! Where the optimised copies of ONNX exports live ([`super::onnx::open_with_copy`]).
//!
//! A copy is ONNX Runtime's own format (`ORTM` flatbuffer) of the graph after optimising, so a
//! later session skips the optimiser (ClearVoice: 2.9 / 5.1 s instead of 7.1 / 7.6 s). The copies
//! are the worker's cache, never written next to the weights (the models folder holds the user's
//! hand-installed files, and may be read-only or on another drive): they go in the folder the
//! engine is given ([`crate::engine::Engine::set_onnx_cache`]; the worker's is
//! `%LOCALAPPDATA%\Hollistic\ml-cache\onnx`, a portable copy's `HollisticData\ml-cache\onnx`,
//! [`crate::config::default_onnx_cache_dir`]); without
//! one no copy is written.
//!
//! - **Name**: `<stem>-<place>-<device>.opt-<key>.ort`. `place` hashes the export's path (two
//!   exports with one file name keep their own copies); `device` hashes the device
//!   label (two workers on two cards keep their own copies; a copy named in earlier versions, without it,
//!   is adopted by [`resolve`]); `key` hashes everything that makes a copy wrong: the
//!   export (registry hash, size, modified time), ONNX Runtime (version and build), the device and
//!   provider, the NHWC choice, the optimisation level and the format.
//! - **Written whole**: to `<name>.part`, renamed once ONNX Runtime has written it; a copy whose
//!   header isn't ONNX Runtime's ([`looks_whole`]) or that fails to open is removed and rebuilt.
//! - **Bounded**: one copy per export and device (the others' keys are removed with it; copies
//!   named in earlier versions only by the cap), and the folder's
//!   copies stay under [`CAP`], the least recently used removed first ([`prune`]; using a copy
//!   [`touch`]es it).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::onnx::Tuning;

/// The most the copies in a cache folder may take (ClearVoice's two: 674 MB).
pub const CAP: u64 = 2 << 30;

/// ONNX Runtime's file identifier, bytes 4..8 of an ORT-format model.
const IDENT: &[u8; 4] = b"ORTM";

/// What a copy was made from and for.
#[derive(Clone, Copy, Debug)]
pub struct Key<'a> {
    /// The export's registry hash.
    pub sha256: &'a str,
    /// ONNX Runtime's version and build (`OrtInfo::version`, `ort::info()`).
    pub ort: &'a str,
    /// `cuda:<GPU name>` / `cpu`.
    pub device: &'a str,
    pub cuda: bool,
    pub tuning: Tuning,
}

fn short_hash(s: &str, n: usize) -> String {
    use sha2::Digest;
    let hex = crate::download::hex(&sha2::Sha256::digest(s.as_bytes()));
    hex.get(..n).unwrap_or(&hex).to_string()
}

/// The copy of the export at `export` in the cache folder `dir` (`None`: the export's size or
/// time can't be read, so no copy is used).
pub fn copy_path(dir: &Path, export: &Path, key: &Key) -> Option<PathBuf> {
    let (stem, place, k) = name_parts(export, key)?;
    // And the device, so [`prune`] keeps one copy per export per card.
    Some(dir.join(format!("{stem}-{place}-{}.opt-{k}.ort", short_hash(key.device, 8))))
}

/// The export's stem, its place hash and the key hash of a copy (`None`: the export's size or
/// time can't be read).
fn name_parts(export: &Path, key: &Key) -> Option<(String, String, String)> {
    let meta = std::fs::metadata(export).ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let k = format!("{}|{}|{modified}|{}|{}|{}|nhwc={}|level=all|format=ort", key.sha256, meta.len(), key.ort, key.device, key.cuda, key.tuning.prefer_nhwc);
    let stem = export.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let place = short_hash(&export.to_string_lossy().to_lowercase(), 8);
    Some((stem, place, short_hash(&k, 12)))
}

/// The name a copy had in earlier versions (`<stem>-<place>.opt-<key>.ort`, no device
/// part: its key already held the device, so a copy of that name is valid for `key`).
pub fn legacy_path(dir: &Path, export: &Path, key: &Key) -> Option<PathBuf> {
    let (stem, place, k) = name_parts(export, key)?;
    Some(dir.join(format!("{stem}-{place}.opt-{k}.ort")))
}

/// The copy to open (or build) for `export`: [`copy_path`], adopting a copy of the
/// same key under the name of before by a rename (never optimised again). A rename that finds
/// the old file gone (another worker renamed it) looks for the new name again; one refused (an
/// open file) uses the old file in place.
pub fn resolve(dir: &Path, export: &Path, key: &Key) -> Option<PathBuf> {
    let copy = copy_path(dir, export, key)?;
    if copy.is_file() {
        return Some(copy);
    }
    let Some(legacy) = legacy_path(dir, export, key).filter(|l| l.is_file()) else { return Some(copy) };
    match std::fs::rename(&legacy, &copy) {
        Ok(()) => Some(copy),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(copy),
        Err(e) => {
            log::debug!("ONNX copy {}: kept in place ({e})", legacy.display());
            Some(legacy)
        }
    }
}

/// Where a copy is written before it is renamed into place.
pub fn part_path(copy: &Path) -> PathBuf {
    copy.with_extension("ort.part")
}

/// Whether the file at `path` starts as an ORT-format model does (an empty, cut-short or foreign
/// file doesn't, and isn't handed to ONNX Runtime).
pub fn looks_whole(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 8];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && head.get(4..8) == Some(IDENT.as_slice())
}

/// The copy at `path` was used now (the least recently used go first in [`prune`]).
pub fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::options().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// The copies of the same export as `name` start with this (`<stem>-<place>.opt-`).
fn export_prefix(name: &str) -> Option<String> {
    name.split_once(".opt-").map(|(stem, _)| format!("{stem}.opt-"))
}

/// After `keep` was written into `dir`: the same export's copies under other keys (and their
/// leftover parts) are removed, then the least recently used copies until the folder's copies
/// take at most `cap` bytes (`keep` stays). Only `*.opt-*.ort` / `*.opt-*.ort.part` files are
/// touched.
pub fn prune(dir: &Path, keep: &Path, cap: u64) {
    let Some(keep_name) = keep.file_name().and_then(|n| n.to_str()) else { return };
    let Some(prefix) = export_prefix(keep_name) else { return };
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut copies: Vec<(SystemTime, u64, PathBuf)> = vec![];
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let ours = name.contains(".opt-") && (name.ends_with(".ort") || name.ends_with(".ort.part"));
        if !ours || name == keep_name {
            continue;
        }
        if name.starts_with(&prefix) {
            let _ = std::fs::remove_file(e.path());
            continue;
        }
        if let Ok(m) = e.metadata()
            && m.is_file()
        {
            copies.push((m.modified().unwrap_or(UNIX_EPOCH), m.len(), e.path()));
        }
    }
    let mut total = std::fs::metadata(keep).map_or(0, |m| m.len()) + copies.iter().map(|c| c.1).sum::<u64>();
    copies.sort_by_key(|c| c.0);
    for (_, len, path) in copies {
        if total <= cap {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

#[cfg(test)]
#[path = "ort_cache_tests.rs"]
mod tests;
