//! One verified download with the system's `curl` (Windows 10+, macOS, most Linux systems; no
//! networking code is linked into Hollistic), the same way `effectcraft-ml`'s `download` works:
//! `<dest>.part` becomes `<dest>` only when its size and SHA-256 match. Progress is the part
//! file's size; cancelling kills curl and removes the part file. A full disk mid-download is
//! reported as such (curl's write error), never as a vague failure.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::archive::{hex, io_text, part_path};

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
    pub size: u64,
    pub sha256: &'a str,
}

/// curl's options before the size, file and URL (as `effectcraft-ml`'s `CURL_ARGS`): `-q` first
/// (no `.curlrc`), `-g` (no URL globbing), a stall limit, http(s) only.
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

/// The SHA-256 of `path`; `progress(bytes read)`; `cancel()` between 1 MiB blocks.
pub fn sha256_file(path: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(u64)) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| io_text(&e, path))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        if cancel() {
            return Err(crate::CANCELLED.into());
        }
        let n = f.read(&mut buf).map_err(|e| io_text(&e, path))?;
        let Some(chunk) = buf.get(..n).filter(|c| !c.is_empty()) else { break };
        h.update(chunk);
        done = done.saturating_add(n as u64);
        progress(done);
    }
    Ok(hex(&h.finalize()))
}

/// Download `f.url` to `f.dest`, verified. `progress(stage, done, total)` a few times a second.
pub fn fetch(f: &Fetch, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), String> {
    let part = part_path(f.dest);
    if let Some(dir) = f.dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| io_text(&e, dir))?;
    }
    let _ = std::fs::remove_file(&part);
    let result = download(f, &part, cancel, progress).and_then(|()| verify(f, &part, cancel, progress));
    if let Err(e) = result {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    std::fs::rename(&part, f.dest).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        io_text(&e, f.dest)
    })
}

/// curl's exit code in words.
fn curl_failure(code: Option<i32>, stderr: &str, dest: &Path) -> String {
    match code {
        Some(23) => format!("{}{}", crate::DISK_FULL, dest.display()),
        Some(6) | Some(7) => "couldn't reach the download server: check the internet connection".into(),
        Some(28) => "the download timed out: check the internet connection and try again".into(),
        Some(18) => "the connection dropped before the file was complete: try again".into(),
        Some(22) => format!("the server refused the download ({})", stderr.trim()),
        Some(63) => "the server sent a bigger file than expected".into(),
        c => format!("the download failed (curl exit {}): {}", c.map_or_else(|| "?".to_string(), |c| c.to_string()), stderr.trim()),
    }
}

fn download(f: &Fetch, part: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), String> {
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
    let mut child = cmd.spawn().map_err(|e| format!("downloading needs the curl program, which wasn't found ({e})"))?;
    let mut last = Instant::now();
    progress(Stage::Downloading, 0, f.size);
    let status = loop {
        if cancel() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(crate::CANCELLED.into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("curl: {e}"));
            }
        }
        let got = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if got > f.size {
            let _ = child.kill();
            let _ = child.wait();
            return Err("the server sent a bigger file than expected".into());
        }
        if last.elapsed() >= Duration::from_millis(200) {
            progress(Stage::Downloading, got, f.size);
            last = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if !status.success() {
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut err);
        }
        return Err(curl_failure(status.code(), &err, f.dest));
    }
    let got = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    progress(Stage::Downloading, got, f.size);
    if got != f.size {
        return Err(format!("the download has {got} bytes, expected {}: try again", f.size));
    }
    Ok(())
}

fn verify(f: &Fetch, part: &Path, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(Stage, u64, u64)) -> Result<(), String> {
    let mut last = Instant::now();
    let got = sha256_file(part, cancel, &mut |done| {
        if last.elapsed() >= Duration::from_millis(200) || done == f.size {
            progress(Stage::Verifying, done, f.size);
            last = Instant::now();
        }
    })?;
    if !got.eq_ignore_ascii_case(f.sha256) {
        return Err("the downloaded file is damaged or not the expected one (checksum mismatch): try again".into());
    }
    Ok(())
}

/// Copy `src` to `dest` through `<dest>.part`, checked against `size` and `sha256` (a file
/// shipped beside the app).
pub fn copy_verified(src: &Path, dest: &Path, size: u64, sha256: Option<&str>, cancel: &dyn Fn() -> bool) -> Result<(), String> {
    let len = std::fs::metadata(src).map_err(|e| io_text(&e, src))?.len();
    if len != size {
        return Err(format!("{} has {len} bytes, expected {size}", src.display()));
    }
    if let Some(want) = sha256 {
        let got = sha256_file(src, cancel, &mut |_| {})?;
        if !got.eq_ignore_ascii_case(want) {
            return Err(format!("{} is damaged (checksum mismatch)", src.display()));
        }
    }
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| io_text(&e, dir))?;
    }
    let part = part_path(dest);
    let _ = std::fs::remove_file(&part);
    // A second name for the shipped file takes no room; another drive (or no right to) copies it.
    let r = std::fs::hard_link(src, &part)
        .map(|()| size)
        .or_else(|_| std::fs::copy(src, &part))
        .map_err(|e| io_text(&e, dest))
        .and_then(|_| std::fs::rename(&part, dest).map_err(|e| io_text(&e, dest)));
    if r.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curl_reads_no_curlrc_and_a_full_disk_says_so() {
        assert_eq!(CURL_ARGS.first(), Some(&"-q"));
        let m = curl_failure(Some(23), "", Path::new("D:/m/x.onnx"));
        assert!(m.starts_with(crate::DISK_FULL), "{m}");
        assert!(curl_failure(Some(6), "", Path::new("x")).contains("internet"));
        assert!(curl_failure(None, "boom", Path::new("x")).contains("boom"));
    }

    #[test]
    fn sha256_of_a_known_file() {
        let d = std::env::temp_dir().join(format!("ec-components-sha-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("abc");
        std::fs::write(&p, b"abc").unwrap();
        assert_eq!(sha256_file(&p, &|| false, &mut |_| {}).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_file(&p, &|| true, &mut |_| {}).unwrap_err(), crate::CANCELLED);
        let dest = d.join("sub/copy");
        copy_verified(&p, &dest, 3, Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), &|| false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"abc");
        assert!(copy_verified(&p, &d.join("bad"), 3, Some(&"0".repeat(64)), &|| false).is_err());
        assert!(!d.join("bad").exists() && !d.join("bad.part").exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
