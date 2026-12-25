//! Verified downloads, the same way Settings ▸ Roto Brush fetches its models
//! (`engine/src/models.rs`): the system's `curl` (shipped with Windows 10+, macOS and most Linux
//! systems; no networking code is linked into Hollistic) writes `<file>.part`, which becomes
//! `<file>` only when its size and SHA-256 match the registry. Progress is the `.part` file's
//! size; cancelling kills curl and removes the part file.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

/// How a download ended other than with the file in place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fail {
    Cancelled,
    Error(String),
}

impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Fail {
        Fail::Error(e.to_string())
    }
}

/// What [`fetch`] is doing when it reports progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Downloading,
    Verifying,
}

/// One file to fetch.
pub struct Fetch<'a> {
    pub url: &'a str,
    pub dest: &'a Path,
    /// Expected size in bytes.
    pub size: u64,
    /// Expected lowercase hex SHA-256.
    pub sha256: &'a str,
}

/// `dest` + `.part`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

/// The SHA-256 of `path`, reading in 1 MiB blocks; `progress(bytes read)` after each block;
/// `cancel()` is checked between blocks.
pub fn sha256_file(path: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(u64)) -> Result<String, Fail> {
    let mut f = std::fs::File::open(path).map_err(|e| Fail::Error(format!("{}: {e}", path.display())))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        if cancel() {
            return Err(Fail::Cancelled);
        }
        let n = f.read(&mut buf).map_err(|e| Fail::Error(format!("{}: {e}", path.display())))?;
        let Some(chunk) = buf.get(..n) else { break };
        if chunk.is_empty() {
            break;
        }
        h.update(chunk);
        done = done.saturating_add(n as u64);
        progress(done);
    }
    Ok(hex(&h.finalize()))
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Download `f.url` to `f.dest` through `<dest>.part`, verified. `progress(stage, done, total)`
/// is called a few times a second; `cancel()` is polled every 100 ms.
pub fn fetch(f: &Fetch, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), Fail> {
    let part = part_path(f.dest);
    if let Some(dir) = f.dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| Fail::Error(format!("cannot create {}: {e}", dir.display())))?;
    }
    let _ = std::fs::remove_file(&part);
    let result = download(f, &part, cancel, progress).and_then(|()| verify(f, &part, cancel, progress));
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
        return result;
    }
    std::fs::rename(&part, f.dest).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        Fail::Error(format!("cannot move the download to {}: {e}", f.dest.display()))
    })
}

/// curl's options before the size, file and URL: `-q` first (no `.curlrc` from
/// the user's profile changes what is fetched), `-g` (a URL's `[]{}` are not ranges), and a
/// stall limit: under 1 KB/s for a minute ends the transfer (a dead connection would otherwise
/// hold the download, and the model, until cancelled; also bounds a curl left behind by a worker
/// that was killed mid-download — the host's kill takes the worker's children too).
pub const CURL_ARGS: &[&str] = &[
    "-q",
    "-g",
    "-fsSL",
    "--retry",
    "2",
    "--connect-timeout",
    "20",
    "--speed-limit",
    "1024",
    "--speed-time",
    "60",
    "--proto",
    "=http,https",
    "--proto-redir",
    "=http,https",
];

fn download(f: &Fetch, part: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), Fail> {
    let mut cmd = Command::new("curl");
    cmd.args(CURL_ARGS)
        .arg("--max-filesize")
        .arg(f.size.to_string())
        .arg("-o")
        .arg(part)
        .arg(f.url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: no console window flashing up.
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|e| Fail::Error(format!("downloading needs curl ({e}); or download {} in a browser", f.url)))?;
    let mut last = Instant::now();
    progress(Stage::Downloading, 0, f.size);
    let status = loop {
        if cancel() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Fail::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Fail::Error(format!("curl: {e}")));
            }
        }
        let got = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if got > f.size {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Fail::Error(format!("the server sent more than the expected {} bytes", f.size)));
        }
        if last.elapsed() >= Duration::from_millis(200) {
            progress(Stage::Downloading, got, f.size);
            last = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    if !status.success() {
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut err);
        }
        let code = status.code().map(|c| c.to_string()).unwrap_or_else(|| "?".into());
        return Err(Fail::Error(format!("download failed (curl exit {code}): {}", err.trim())));
    }
    let got = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    progress(Stage::Downloading, got, f.size);
    if got != f.size {
        return Err(Fail::Error(format!("the download has {got} bytes, expected {}", f.size)));
    }
    Ok(())
}

fn verify(f: &Fetch, part: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), Fail> {
    let mut last = Instant::now();
    let got = sha256_file(part, cancel, &mut |done| {
        if last.elapsed() >= Duration::from_millis(200) || done == f.size {
            progress(Stage::Verifying, done, f.size);
            last = Instant::now();
        }
    })?;
    if !got.eq_ignore_ascii_case(f.sha256) {
        return Err(Fail::Error(format!("checksum mismatch: SHA-256 {got}, expected {}", f.sha256)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_known_files() {
        let dir = std::env::temp_dir().join(format!("ec-ml-sha-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("abc");
        std::fs::write(&p, b"abc").unwrap();
        let mut seen = 0;
        assert_eq!(sha256_file(&p, &|| false, &mut |n| seen = n).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(seen, 3);
        // Two and a bit blocks.
        std::fs::write(&p, vec![b'a'; (2 << 20) + 5]).unwrap();
        let mut calls = 0;
        sha256_file(&p, &|| false, &mut |_| calls += 1).unwrap();
        assert_eq!(calls, 3);
        assert_eq!(sha256_file(&p, &|| true, &mut |_| {}), Err(Fail::Cancelled));
        assert!(matches!(sha256_file(&dir.join("none"), &|| false, &mut |_| {}), Err(Fail::Error(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `-q` only works as the very first argument.
    #[test]
    fn curl_ignores_the_users_curlrc_and_stalls_end() {
        assert_eq!(CURL_ARGS.first(), Some(&"-q"));
        for a in ["-g", "--speed-limit", "--speed-time"] {
            assert!(CURL_ARGS.contains(&a), "{a}");
        }
    }

    #[test]
    fn part_files_sit_next_to_the_destination() {
        assert_eq!(part_path(Path::new("C:/m/a.onnx")), PathBuf::from("C:/m/a.onnx.part"));
    }
}
