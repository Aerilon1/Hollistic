//! Take files out of a downloaded archive: zip (the runtime's Python wheels) and tar.gz (the
//! DeepFilterNet pack), with `miniz_oxide` and no archive crate. The zip reader is
//! `effectcraft-regress`'s `runtime_wheel` (reviewed) adapted to a member list.
//!
//! Every entry is streamed through `<dest>.part`, stops at the size the entry (and the catalog)
//! says, and is checked (zip: CRC-32; the catalog's SHA-256 when it has one) before it is renamed
//! into place. Only entries the caller names are written, to paths the caller chose: an entry's
//! own path never becomes a path on disk.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use miniz_oxide::inflate::stream::{InflateState, inflate};
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};
use sha2::{Digest, Sha256};

/// One wanted entry: matched by the end of its path, written to `dest` with `size` bytes.
#[derive(Clone, Debug)]
pub struct Want {
    pub suffix: String,
    pub dest: PathBuf,
    pub size: u64,
    pub sha256: Option<String>,
}

/// An entry path (`/` or `\` separated) is `suffix` or ends with `/` + `suffix`.
pub fn member_matches(entry: &str, suffix: &str) -> bool {
    let e = entry.replace('\\', "/");
    !suffix.is_empty() && (e == suffix || e.ends_with(&format!("/{suffix}")))
}

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static CRC: [u32; 256] = crc_table();

/// CRC-32 (zip's and gzip's), continued over `data`.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = CRC[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn u16_le(b: &[u8], at: usize) -> Result<u16, String> {
    b.get(at..at + 2).and_then(|s| <[u8; 2]>::try_from(s).ok()).map(u16::from_le_bytes).ok_or_else(|| "truncated archive".to_string())
}

fn u32_le(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).map(u32::from_le_bytes).ok_or_else(|| "truncated archive".to_string())
}

/// Writes an entry's bytes to `<dest>.part`: counts, hashes and stops past `limit`.
struct Sink {
    out: Option<File>,
    part: PathBuf,
    total: u64,
    limit: u64,
    crc: u32,
    sha: Sha256,
}

impl Sink {
    fn new(dest: &Path, limit: u64) -> Result<Sink, String> {
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| io_text(&e, dir))?;
        }
        let part = part_path(dest);
        let out = File::create(&part).map_err(|e| io_text(&e, &part))?;
        Ok(Sink { out: Some(out), part, total: 0, limit, crc: 0, sha: Sha256::new() })
    }

    fn put(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.total = self.total.saturating_add(bytes.len() as u64);
        if self.total > self.limit {
            return Err(format!("more bytes than the {} expected", self.limit));
        }
        let out = self.out.as_mut().ok_or("closed")?;
        out.write_all(bytes).map_err(|e| io_text(&e, &self.part))?;
        self.crc = crc32(self.crc, bytes);
        self.sha.update(bytes);
        Ok(())
    }

    /// Check and move into place.
    fn finish(mut self, want: &Want, crc: Option<u32>) -> Result<(), String> {
        let part = self.part.clone();
        let out = self.out.take();
        let sha = std::mem::take(&mut self.sha);
        let r = (|| {
            if let Some(mut out) = out {
                out.flush().map_err(|e| io_text(&e, &part))?;
            }
            if self.total != want.size {
                return Err(format!("{} bytes, expected {}", self.total, want.size));
            }
            if crc.is_some_and(|c| c != self.crc) {
                return Err("damaged (CRC-32 mismatch)".into());
            }
            let got = hex(&sha.finalize());
            if want.sha256.as_deref().is_some_and(|s| !s.eq_ignore_ascii_case(&got)) {
                return Err(format!("checksum mismatch (SHA-256 {got})"));
            }
            std::fs::rename(&part, &want.dest).map_err(|e| io_text(&e, &want.dest))
        })();
        if r.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        r
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        // A sink dropped unfinished (an error or a cancel) leaves no part file.
        let _ = std::fs::remove_file(&self.part);
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `dest` + `.part`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

/// An I/O error in words; a full disk says so plainly.
pub fn io_text(e: &std::io::Error, path: &Path) -> String {
    if is_disk_full(e) { format!("{}{}", crate::DISK_FULL, path.display()) } else { format!("{}: {e}", path.display()) }
}

/// The disk is full (Windows error 112 / 39, ENOSPC).
pub fn is_disk_full(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::StorageFull
        || matches!(e.raw_os_error(), Some(112) | Some(39)) && cfg!(windows)
        || (cfg!(unix) && e.raw_os_error() == Some(28))
}

// ---------------------------------------------------------------------------------------------
// zip
// ---------------------------------------------------------------------------------------------

struct Entry {
    name: String,
    method: u16,
    crc: u32,
    csize: u64,
    usize: u64,
    local: u64,
}

fn entries(f: &mut File) -> Result<Vec<Entry>, String> {
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let tail_len = len.min(65_557);
    let mut tail = vec![0u8; usize::try_from(tail_len).map_err(|e| e.to_string())?];
    f.seek(SeekFrom::Start(len - tail_len)).map_err(|e| e.to_string())?;
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;
    let eocd = (0..tail.len().saturating_sub(21)).rev().find(|&i| tail.get(i..i + 4) == Some(&[0x50, 0x4B, 0x05, 0x06][..])).ok_or("not a zip file")?;
    let count = u16_le(&tail, eocd + 10)?;
    let cd_size = u32_le(&tail, eocd + 12)?;
    let cd_off = u32_le(&tail, eocd + 16)?;
    if count == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF {
        return Err("zip64 archives are not supported".into());
    }
    if u64::from(cd_off) + u64::from(cd_size) > len {
        return Err("bad zip central directory (past the end of the file)".into());
    }
    let mut cd = vec![0u8; cd_size as usize];
    f.seek(SeekFrom::Start(u64::from(cd_off))).map_err(|e| e.to_string())?;
    f.read_exact(&mut cd).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let mut at = 0usize;
    for _ in 0..count {
        if u32_le(&cd, at)? != 0x0201_4B50 {
            return Err("bad zip central directory".into());
        }
        let csize = u32_le(&cd, at + 20)?;
        let usize_ = u32_le(&cd, at + 24)?;
        let local = u32_le(&cd, at + 42)?;
        if csize == 0xFFFF_FFFF || usize_ == 0xFFFF_FFFF || local == 0xFFFF_FFFF {
            return Err("zip64 entries are not supported".into());
        }
        let n = usize::from(u16_le(&cd, at + 28)?);
        let extra = usize::from(u16_le(&cd, at + 30)?);
        let comment = usize::from(u16_le(&cd, at + 32)?);
        let name = cd.get(at + 46..at + 46 + n).ok_or("truncated zip")?;
        out.push(Entry {
            name: String::from_utf8_lossy(name).into_owned(),
            method: u16_le(&cd, at + 10)?,
            crc: u32_le(&cd, at + 16)?,
            csize: u64::from(csize),
            usize: u64::from(usize_),
            local: u64::from(local),
        });
        at += 46 + n + extra + comment;
    }
    Ok(out)
}

fn zip_entry(f: &mut File, e: &Entry, want: &Want, cancel: &dyn Fn() -> bool) -> Result<(), String> {
    if e.usize != want.size {
        return Err(format!("{}: the archive has {} bytes, expected {}", e.name, e.usize, want.size));
    }
    let mut head = [0u8; 30];
    f.seek(SeekFrom::Start(e.local)).map_err(|x| x.to_string())?;
    f.read_exact(&mut head).map_err(|x| x.to_string())?;
    if u32_le(&head, 0)? != 0x0403_4B50 {
        return Err(format!("{}: bad zip local header", e.name));
    }
    let data = e.local + 30 + u64::from(u16_le(&head, 26)?) + u64::from(u16_le(&head, 28)?);
    f.seek(SeekFrom::Start(data)).map_err(|x| x.to_string())?;
    let mut sink = Sink::new(&want.dest, want.size)?;
    let mut inbuf = vec![0u8; 1 << 16];
    let mut outbuf = vec![0u8; 1 << 17];
    let mut remaining = e.csize;
    match e.method {
        0 => {
            while remaining > 0 {
                if cancel() {
                    return Err(crate::CANCELLED.into());
                }
                let n = remaining.min(inbuf.len() as u64) as usize;
                let chunk = inbuf.get_mut(..n).ok_or("buffer")?;
                f.read_exact(chunk).map_err(|x| x.to_string())?;
                sink.put(chunk)?;
                remaining -= n as u64;
            }
        }
        8 => {
            let mut state = InflateState::new_boxed(DataFormat::Raw);
            let (mut start, mut end) = (0usize, 0usize);
            loop {
                if cancel() {
                    return Err(crate::CANCELLED.into());
                }
                if start == end && remaining > 0 {
                    let n = remaining.min(inbuf.len() as u64) as usize;
                    f.read_exact(inbuf.get_mut(..n).ok_or("buffer")?).map_err(|x| x.to_string())?;
                    (start, end) = (0, n);
                    remaining -= n as u64;
                }
                let r = inflate(&mut state, inbuf.get(start..end).unwrap_or(&[]), &mut outbuf, MZFlush::None);
                start += r.bytes_consumed;
                sink.put(outbuf.get(..r.bytes_written).unwrap_or(&[]))?;
                match r.status {
                    Ok(MZStatus::StreamEnd) => break,
                    Ok(_) | Err(MZError::Buf) if r.bytes_consumed == 0 && r.bytes_written == 0 => return Err("the compressed data ends early".into()),
                    Ok(_) | Err(MZError::Buf) => {}
                    Err(err) => return Err(format!("cannot inflate: {err:?}")),
                }
            }
        }
        m => return Err(format!("{}: compression method {m} is not supported", e.name)),
    }
    sink.finish(want, Some(e.crc)).map_err(|x| format!("{}: {x}", e.name))
}

/// Extract `wants` from the zip at `path`. Every wanted entry must be there.
pub fn extract_zip(path: &Path, wants: &[Want], cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| io_text(&e, path))?;
    let list = entries(&mut f).map_err(|x| format!("{}: {x}", leaf(path)))?;
    for w in wants {
        let e = list.iter().find(|e| member_matches(&e.name, &w.suffix)).ok_or_else(|| format!("{}: {} is not in it", leaf(path), w.suffix))?;
        progress(&w.suffix);
        zip_entry(&mut f, e, w, cancel)?;
    }
    Ok(())
}

fn leaf(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// tar.gz
// ---------------------------------------------------------------------------------------------

/// A gzip stream as a `Read`: header skipped, the deflate data inflated, the trailer checked.
struct GzReader<R: Read> {
    inner: R,
    state: Box<InflateState>,
    inbuf: Vec<u8>,
    start: usize,
    end: usize,
    out: Vec<u8>,
    out_at: usize,
    out_len: usize,
    done: bool,
    crc: u32,
    total: u64,
    /// The most bytes it gives (a bound on a bad stream).
    limit: u64,
}

impl<R: Read> GzReader<R> {
    fn new(mut inner: R, limit: u64) -> Result<GzReader<R>, String> {
        let mut h = [0u8; 10];
        inner.read_exact(&mut h).map_err(|_| "not a gzip file".to_string())?;
        if h[0] != 0x1F || h[1] != 0x8B || h[2] != 8 {
            return Err("not a gzip file".into());
        }
        let flags = h[3];
        let skip = |n: usize, inner: &mut R| -> Result<(), String> {
            let mut b = vec![0u8; n];
            inner.read_exact(&mut b).map_err(|_| "truncated gzip header".to_string())
        };
        if flags & 4 != 0 {
            let mut x = [0u8; 2];
            inner.read_exact(&mut x).map_err(|_| "truncated gzip header".to_string())?;
            skip(usize::from(u16::from_le_bytes(x)), &mut inner)?;
        }
        for bit in [8u8, 16] {
            if flags & bit != 0 {
                let mut c = [0u8; 1];
                let mut n = 0;
                loop {
                    inner.read_exact(&mut c).map_err(|_| "truncated gzip header".to_string())?;
                    n += 1;
                    if c[0] == 0 || n > 65_536 {
                        break;
                    }
                }
            }
        }
        if flags & 2 != 0 {
            skip(2, &mut inner)?;
        }
        Ok(GzReader {
            inner,
            state: InflateState::new_boxed(DataFormat::Raw),
            inbuf: vec![0u8; 1 << 16],
            start: 0,
            end: 0,
            out: vec![0u8; 1 << 17],
            out_at: 0,
            out_len: 0,
            done: false,
            crc: 0,
            total: 0,
            limit,
        })
    }

    fn fill(&mut self) -> std::io::Result<()> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        while self.out_at == self.out_len && !self.done {
            if self.start == self.end {
                let n = self.inner.read(&mut self.inbuf)?;
                (self.start, self.end) = (0, n);
                if n == 0 {
                    return Err(bad("the gzip data ends early"));
                }
            }
            let r = inflate(&mut self.state, self.inbuf.get(self.start..self.end).unwrap_or(&[]), &mut self.out, MZFlush::None);
            self.start += r.bytes_consumed;
            self.out_at = 0;
            self.out_len = r.bytes_written;
            let produced = self.out.get(..r.bytes_written).unwrap_or(&[]);
            self.crc = crc32(self.crc, produced);
            self.total = self.total.saturating_add(r.bytes_written as u64);
            if self.total > self.limit {
                return Err(bad("the archive unpacks to more than expected"));
            }
            match r.status {
                Ok(MZStatus::StreamEnd) => {
                    self.done = true;
                    // The trailer: CRC-32 and size of the data.
                    let mut tail = self.inbuf.get(self.start..self.end).unwrap_or(&[]).to_vec();
                    while tail.len() < 8 {
                        let mut b = [0u8; 8];
                        let n = self.inner.read(&mut b)?;
                        if n == 0 {
                            return Err(bad("the gzip trailer is missing"));
                        }
                        tail.extend_from_slice(b.get(..n).unwrap_or(&[]));
                    }
                    let crc = tail.get(0..4).and_then(|s| <[u8; 4]>::try_from(s).ok()).map(u32::from_le_bytes);
                    let size = tail.get(4..8).and_then(|s| <[u8; 4]>::try_from(s).ok()).map(u32::from_le_bytes);
                    if crc != Some(self.crc) || size != Some(self.total as u32) {
                        return Err(bad("the gzip data is damaged (CRC-32 mismatch)"));
                    }
                }
                Ok(_) | Err(MZError::Buf) if r.bytes_consumed == 0 && r.bytes_written == 0 && self.start != self.end => {
                    return Err(bad("the gzip data is damaged"));
                }
                Ok(_) | Err(MZError::Buf) => {}
                Err(e) => return Err(bad(&format!("cannot inflate: {e:?}"))),
            }
        }
        Ok(())
    }
}

impl<R: Read> Read for GzReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.fill()?;
        let avail = self.out.get(self.out_at..self.out_len).unwrap_or(&[]);
        let n = avail.len().min(buf.len());
        if let (Some(dst), Some(src)) = (buf.get_mut(..n), avail.get(..n)) {
            dst.copy_from_slice(src);
        }
        self.out_at += n;
        Ok(n)
    }
}

/// An octal tar number field.
fn octal(field: &[u8]) -> Result<u64, String> {
    let s: String = field.iter().take_while(|&&b| b != 0).map(|&b| b as char).collect();
    let s = s.trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| "bad tar header".to_string())
}

fn read_full(r: &mut impl Read, buf: &mut [u8]) -> Result<bool, String> {
    let mut got = 0;
    while got < buf.len() {
        let n = r.read(buf.get_mut(got..).unwrap_or(&mut [])).map_err(|e| e.to_string())?;
        if n == 0 {
            return if got == 0 { Ok(false) } else { Err("the tar data ends early".into()) };
        }
        got += n;
    }
    Ok(true)
}

/// Extract `wants` from the tar.gz at `path` (regular files only). Every wanted entry must be
/// there. `limit`: the most bytes the archive may unpack to.
pub fn extract_tar_gz(path: &Path, wants: &[Want], limit: u64, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    let r = tar_gz(path, wants, limit, cancel, progress);
    if r.is_err() {
        // The whole stream is checked to its gzip trailer: on any failure nothing it wrote stays.
        for w in wants {
            let _ = std::fs::remove_file(&w.dest);
        }
    }
    r
}

fn tar_gz(path: &Path, wants: &[Want], limit: u64, cancel: &dyn Fn() -> bool, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    let f = File::open(path).map_err(|e| io_text(&e, path))?;
    let mut gz = GzReader::new(std::io::BufReader::new(f), limit).map_err(|e| format!("{}: {e}", leaf(path)))?;
    let mut done = vec![false; wants.len()];
    let mut header = [0u8; 512];
    let mut buf = vec![0u8; 1 << 16];
    loop {
        if cancel() {
            return Err(crate::CANCELLED.into());
        }
        if !read_full(&mut gz, &mut header)? || header.iter().all(|&b| b == 0) {
            break;
        }
        let name_of = |a: usize, b: usize| -> String {
            let raw = header.get(a..b).unwrap_or(&[]);
            String::from_utf8_lossy(raw.split(|&c| c == 0).next().unwrap_or(&[])).into_owned()
        };
        let mut name = name_of(0, 100);
        if header.get(257..262) == Some(&b"ustar"[..]) {
            let prefix = name_of(345, 500);
            if !prefix.is_empty() {
                name = format!("{prefix}/{name}");
            }
        }
        let size = octal(header.get(124..136).unwrap_or(&[]))?;
        let kind = header.get(156).copied().unwrap_or(0);
        let padded = size.div_ceil(512).saturating_mul(512);
        let target = if kind == b'0' || kind == 0 { wants.iter().position(|w| member_matches(&name, &w.suffix)) } else { None };
        match target.and_then(|i| wants.get(i).map(|w| (i, w))) {
            Some((i, w)) => {
                if size != w.size {
                    return Err(format!("{name}: the archive has {size} bytes, expected {}", w.size));
                }
                progress(&w.suffix);
                let mut sink = Sink::new(&w.dest, w.size)?;
                let mut left = size;
                while left > 0 {
                    if cancel() {
                        return Err(crate::CANCELLED.into());
                    }
                    let n = left.min(buf.len() as u64) as usize;
                    let chunk = buf.get_mut(..n).ok_or("buffer")?;
                    if !read_full(&mut gz, chunk)? {
                        return Err("the tar data ends early".into());
                    }
                    sink.put(chunk)?;
                    left -= n as u64;
                }
                sink.finish(w, None).map_err(|x| format!("{name}: {x}"))?;
                if let Some(d) = done.get_mut(i) {
                    *d = true;
                }
                let mut pad = vec![0u8; (padded - size) as usize];
                if !read_full(&mut gz, &mut pad)? && !pad.is_empty() {
                    return Err("the tar data ends early".into());
                }
            }
            None => {
                let mut left = padded;
                while left > 0 {
                    let n = left.min(buf.len() as u64) as usize;
                    if !read_full(&mut gz, buf.get_mut(..n).ok_or("buffer")?)? {
                        return Err("the tar data ends early".into());
                    }
                    left -= n as u64;
                }
            }
        }
    }
    // Read to the end: the gzip trailer's CRC-32 checks everything above.
    std::io::copy(&mut gz, &mut std::io::sink()).map_err(|e| format!("{}: {e}", leaf(path)))?;
    match wants.iter().zip(&done).find(|(_, d)| !**d) {
        Some((w, _)) => Err(format!("{}: {} is not in it", leaf(path), w.suffix)),
        None => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A zip file's bytes with the given entries (name, content, deflated?).
    pub fn make_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data, deflate) in entries {
            let body = if *deflate { miniz_oxide::deflate::compress_to_vec(data, 6) } else { data.to_vec() };
            let method: u16 = if *deflate { 8 } else { 0 };
            let crc = crc32(0, data);
            let local = out.len() as u32;
            out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            out.extend_from_slice(&[20, 0, 0, 0]);
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&[0, 0, 0, 0]);
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&[0, 0]);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&body);
            cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            cd.extend_from_slice(&[20, 0, 20, 0, 0, 0]);
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&[0, 0, 0, 0]);
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(body.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&[0u8; 12]);
            cd.extend_from_slice(&local.to_le_bytes());
            cd.extend_from_slice(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        let n = entries.len() as u16;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out
    }

    /// A tar.gz's bytes with the given regular files (ustar headers).
    pub fn make_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar = Vec::new();
        for (name, data) in entries {
            let mut h = [0u8; 512];
            h[..name.len()].copy_from_slice(name.as_bytes());
            h[100..107].copy_from_slice(b"0000644");
            h[108..115].copy_from_slice(b"0000000");
            h[116..123].copy_from_slice(b"0000000");
            let size = format!("{:011o}", data.len());
            h[124..135].copy_from_slice(size.as_bytes());
            h[136..147].copy_from_slice(b"00000000000");
            h[156] = b'0';
            h[257..263].copy_from_slice(b"ustar\0");
            h[263..265].copy_from_slice(b"00");
            h[148..156].copy_from_slice(b"        ");
            let sum: u32 = h.iter().map(|&b| u32::from(b)).sum();
            let s = format!("{sum:06o}\0 ");
            h[148..156].copy_from_slice(s.as_bytes());
            tar.extend_from_slice(&h);
            tar.extend_from_slice(data);
            tar.resize(tar.len().div_ceil(512) * 512, 0);
        }
        tar.extend_from_slice(&[0u8; 1024]);
        let mut gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
        gz.extend_from_slice(&miniz_oxide::deflate::compress_to_vec(&tar, 6));
        gz.extend_from_slice(&crc32(0, &tar).to_le_bytes());
        gz.extend_from_slice(&(tar.len() as u32).to_le_bytes());
        gz
    }

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ec-components-archive-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn want(suffix: &str, dest: PathBuf, data: &[u8], sha: bool) -> Want {
        let s = sha.then(|| hex(&Sha256::digest(data)));
        Want { suffix: suffix.into(), dest, size: data.len() as u64, sha256: s }
    }

    #[test]
    fn zip_members_are_taken_out_by_suffix_and_others_skipped() {
        let d = temp("zip");
        let big: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let zip = make_zip(&[("p/bin/a.dll", &big, true), ("p/bin/b.dll", b"stored", false), ("p/readme.txt", b"x", true)]);
        let path = d.join("w.whl");
        std::fs::write(&path, zip).unwrap();
        let wants = [want("bin/a.dll", d.join("out/a.dll"), &big, true), want("bin/b.dll", d.join("out/b.dll"), b"stored", false)];
        let mut seen = vec![];
        extract_zip(&path, &wants, &|| false, &mut |s| seen.push(s.to_string())).unwrap();
        assert_eq!(seen, ["bin/a.dll", "bin/b.dll"]);
        assert_eq!(std::fs::read(d.join("out/a.dll")).unwrap(), big);
        assert_eq!(std::fs::read(d.join("out/b.dll")).unwrap(), b"stored");
        assert!(!d.join("out/a.dll.part").exists());
        // A wrong SHA-256 or a missing member is an error and leaves nothing behind.
        let bad = [Want { sha256: Some("00".repeat(32)), dest: d.join("out2/a.dll"), ..wants[0].clone() }];
        assert!(extract_zip(&path, &bad, &|| false, &mut |_| {}).unwrap_err().contains("checksum"));
        assert!(!d.join("out2/a.dll").exists() && !d.join("out2/a.dll.part").exists());
        let missing = [want("bin/c.dll", d.join("out/c.dll"), b"x", false)];
        assert!(extract_zip(&path, &missing, &|| false, &mut |_| {}).unwrap_err().contains("not in it"));
        // Cancel stops it.
        let again = [want("bin/a.dll", d.join("out3/a.dll"), &big, false)];
        assert_eq!(extract_zip(&path, &again, &|| true, &mut |_| {}).unwrap_err(), crate::CANCELLED);
        assert!(!d.join("out3/a.dll").exists() && !d.join("out3/a.dll.part").exists());
        // Every cut of the file is an error, never a panic.
        let good = std::fs::read(&path).unwrap();
        for n in (0..good.len()).step_by(997) {
            std::fs::write(&path, &good[..n]).unwrap();
            assert!(extract_zip(&path, &wants, &|| false, &mut |_| {}).is_err(), "{n}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tar_gz_members_are_taken_out_and_checked() {
        let d = temp("tgz");
        let enc: Vec<u8> = (0..70_000u32).map(|i| (i % 13) as u8).collect();
        let tgz = make_tar_gz(&[("tmp/export/enc.onnx", &enc), ("tmp/export/config.ini", b"[x]\n"), ("tmp/export/other", b"skip")]);
        let path = d.join("p.tar.gz");
        std::fs::write(&path, &tgz).unwrap();
        let wants = [want("enc.onnx", d.join("m/enc.onnx"), &enc, true), want("config.ini", d.join("m/config.ini"), b"[x]\n", true)];
        extract_tar_gz(&path, &wants, 1 << 20, &|| false, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(d.join("m/enc.onnx")).unwrap(), enc);
        assert_eq!(std::fs::read(d.join("m/config.ini")).unwrap(), b"[x]\n");
        // "enc.onnx" doesn't match "erb_enc.onnx".
        assert!(member_matches("tmp/export/enc.onnx", "enc.onnx") && !member_matches("tmp/export/erb_enc.onnx", "enc.onnx"));
        assert!(member_matches(r"a\bin\x.dll", "bin/x.dll") && !member_matches("x.dll", ""));
        // Too small a limit, a damaged stream, a cut file: errors, no part files.
        assert!(extract_tar_gz(&path, &wants, 1000, &|| false, &mut |_| {}).is_err());
        let mut bad = tgz.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        std::fs::write(&path, &bad).unwrap();
        let wants2 = [want("enc.onnx", d.join("n/enc.onnx"), &enc, false)];
        assert!(extract_tar_gz(&path, &wants2, 1 << 20, &|| false, &mut |_| {}).is_err());
        for n in (0..tgz.len()).step_by(211) {
            std::fs::write(&path, &tgz[..n]).unwrap();
            assert!(extract_tar_gz(&path, &wants2, 1 << 20, &|| false, &mut |_| {}).is_err(), "{n}");
        }
        assert!(!d.join("n/enc.onnx.part").exists());
        std::fs::write(&path, b"plain text, not gzip").unwrap();
        assert!(extract_tar_gz(&path, &wants2, 1 << 20, &|| false, &mut |_| {}).unwrap_err().contains("gzip"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn crc32_of_the_check_string() {
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
    }
}
