//! The frame files the app and the worker exchange (`interp`, `upscale`), written
//! and read the fast way, by both sides.
//!
//! - A file is overwritten in place (no truncation to zero first, which makes the file system
//!   free and allocate it again on every frame) and, on Windows, created temporary, so its pages
//!   stay in memory instead of being flushed to the disk (a render rewrites tens of megabytes
//!   per frame).
//! - Large files (a 4K frame is 50 MB) are written and read in parts on several threads, each
//!   with its own handle at its own offset: one thread copies about 2 GB/s into the file cache
//!   (25 ms for a 4K frame), four to eight about 6.5 GB/s (7.5 ms). Memory-mapping the files
//!   would save little more and needs `unsafe`.

use std::io;
use std::path::Path;

/// Below this many bytes a file is written and read on one thread.
pub const PARALLEL_MIN: usize = 4 << 20;
/// Parts a large file is split into (each on its own thread).
pub const PARTS: usize = 8;

fn options() -> std::fs::OpenOptions {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        /// `FILE_ATTRIBUTE_TEMPORARY` (applies when the file is created).
        const TEMPORARY: u32 = 0x100;
        opts.attributes(TEMPORARY);
    }
    opts
}

/// Write `bytes` at `offset` of `f`, all of them.
#[cfg(windows)]
fn write_at(f: &std::fs::File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let n = f.seek_write(bytes, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "wrote nothing"));
        }
        bytes = bytes.get(n..).unwrap_or_default();
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn write_at(f: &std::fs::File, bytes: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, bytes, offset)
}

/// Fill `buf` from `offset` of `f`.
#[cfg(windows)]
fn read_at(f: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ended early"));
        }
        buf = std::mem::take(&mut buf).get_mut(n..).unwrap_or_default();
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, offset)
}

/// Write `bytes` as the whole file at `path` (see the module docs).
pub fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let f = options().open(path)?;
    // A longer file from an earlier, larger frame is cut to this one (and a shorter one grows
    // before the parts land in it).
    f.set_len(bytes.len() as u64)?;
    #[cfg(any(windows, unix))]
    if bytes.len() >= PARALLEL_MIN {
        let part = bytes.len().div_ceil(PARTS);
        return std::thread::scope(|s| {
            let jobs: Vec<_> = bytes
                .chunks(part)
                .enumerate()
                .map(|(i, c)| {
                    s.spawn(move || {
                        let h = std::fs::OpenOptions::new().write(true).open(path)?;
                        write_at(&h, c, (i * part) as u64)
                    })
                })
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap_or_else(|_| Err(io::Error::other("a writer thread failed"))))
        });
    }
    use std::io::Write;
    let mut f = f;
    f.write_all(bytes)
}

/// Fill `buf` with the file at `path`, which must be exactly `buf.len()` bytes long (else
/// `InvalidData` naming both lengths).
pub fn read_into(path: &Path, buf: &mut [u8]) -> io::Result<()> {
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    if len != buf.len() as u64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{len} bytes, expected {}", buf.len())));
    }
    #[cfg(any(windows, unix))]
    if buf.len() >= PARALLEL_MIN {
        let part = buf.len().div_ceil(PARTS);
        return std::thread::scope(|s| {
            let jobs: Vec<_> = buf
                .chunks_mut(part)
                .enumerate()
                .map(|(i, c)| {
                    s.spawn(move || {
                        let h = std::fs::File::open(path)?;
                        read_at(&h, c, (i * part) as u64)
                    })
                })
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap_or_else(|_| Err(io::Error::other("a reader thread failed"))))
        });
    }
    use std::io::Read;
    let mut f = f;
    f.read_exact(buf)
}

/// The whole file at `path`.
pub fn read(path: &Path) -> io::Result<Vec<u8>> {
    let len = std::fs::metadata(path)?.len();
    let len = usize::try_from(len).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file too large"))?;
    let mut buf = vec![0u8; len];
    read_into(path, &mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_round_trip_small_and_large_and_shrink_in_place() {
        let dir = std::env::temp_dir().join(format!("ec-exchange-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.bin");
        // Not a multiple of the parts: the last part is shorter.
        let big: Vec<u8> = (0..PARALLEL_MIN * 2 + 12_345).map(|i| (i * 7 % 251) as u8).collect();
        write(&p, &big).unwrap();
        assert_eq!(read(&p).unwrap(), big);
        let mut buf = vec![0u8; big.len()];
        read_into(&p, &mut buf).unwrap();
        assert_eq!(buf, big);
        // A smaller file over it leaves no tail; a wrong length is refused.
        write(&p, b"hello").unwrap();
        assert_eq!(read(&p).unwrap(), b"hello");
        let mut short = [0u8; 4];
        assert_eq!(read_into(&p, &mut short).unwrap_err().kind(), io::ErrorKind::InvalidData);
        // And a large one again over the small one.
        write(&p, &big).unwrap();
        assert_eq!(read(&p).unwrap(), big);
        assert!(read(&dir.join("none.bin")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
