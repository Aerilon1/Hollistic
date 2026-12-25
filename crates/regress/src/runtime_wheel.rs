//! Extract DLLs from a Python wheel (a zip file) with `miniz_oxide`, which the
//! workspace already has: no zip crate. Streams each entry (some DLLs are over 500 MB), checks its
//! size and CRC-32, and writes through a `.part` name so a hard link to an older copy is replaced,
//! never overwritten. Zip64 archives are refused (no wheel of the pins is that big).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use miniz_oxide::inflate::stream::{InflateState, inflate};
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};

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

/// CRC-32 (zip's), continued over `data`.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = CRC[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn u16_le(b: &[u8], at: usize) -> Result<u16, String> {
    b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| "truncated zip".to_string())
}

fn u32_le(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| "truncated zip".to_string())
}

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
    let mut tail = vec![0u8; tail_len as usize];
    f.seek(SeekFrom::Start(len - tail_len)).map_err(|e| e.to_string())?;
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;
    let eocd = (0..tail.len().saturating_sub(21)).rev().find(|&i| tail[i..i + 4] == [0x50, 0x4B, 0x05, 0x06]).ok_or("not a zip file")?;
    let count = u16_le(&tail, eocd + 10)?;
    let cd_size = u32_le(&tail, eocd + 12)?;
    let cd_off = u32_le(&tail, eocd + 16)?;
    if count == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF {
        return Err("zip64 archives are not supported".into());
    }
    // The sizes are the file's word: nothing is allocated beyond the file itself.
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

/// Write one entry to `dest` (through `dest.part`), checking its size and CRC.
fn extract_entry(f: &mut File, e: &Entry, dest: &Path) -> Result<(), String> {
    let mut head = [0u8; 30];
    f.seek(SeekFrom::Start(e.local)).map_err(|x| x.to_string())?;
    f.read_exact(&mut head).map_err(|x| x.to_string())?;
    if u32_le(&head, 0)? != 0x0403_4B50 {
        return Err(format!("{}: bad zip local header", e.name));
    }
    let data = e.local + 30 + u64::from(u16_le(&head, 26)?) + u64::from(u16_le(&head, 28)?);
    f.seek(SeekFrom::Start(data)).map_err(|x| x.to_string())?;
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    if let Err(err) = write_entry(f, e, &part) {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{}: {err}", e.name));
    }
    std::fs::rename(&part, dest).map_err(|x| {
        let _ = std::fs::remove_file(&part);
        format!("{}: cannot move {} to {}: {x}", e.name, part.display(), dest.display())
    })
}

fn write_entry(f: &mut File, e: &Entry, part: &Path) -> Result<(), String> {
    let mut out = File::create(part).map_err(|x| format!("{}: {x}", part.display()))?;
    let mut inbuf = vec![0u8; 1 << 16];
    let mut outbuf = vec![0u8; 1 << 17];
    let (mut start, mut end) = (0usize, 0usize);
    let mut remaining = e.csize;
    let mut crc = 0u32;
    let mut total = 0u64;
    let mut state = InflateState::new_boxed(DataFormat::Raw);
    let mut emit = |bytes: &[u8], crc: &mut u32, total: &mut u64| -> Result<(), String> {
        *total += bytes.len() as u64;
        // Stop at the entry's size (a bad stream can't fill the disk).
        if *total > e.usize {
            return Err(format!("more bytes than the {} the archive says", e.usize));
        }
        out.write_all(bytes).map_err(|x| x.to_string())?;
        *crc = crc32(*crc, bytes);
        Ok(())
    };
    match e.method {
        0 => {
            while remaining > 0 {
                let n = remaining.min(inbuf.len() as u64) as usize;
                f.read_exact(&mut inbuf[..n]).map_err(|x| x.to_string())?;
                emit(&inbuf[..n], &mut crc, &mut total)?;
                remaining -= n as u64;
            }
        }
        8 => loop {
            if start == end && remaining > 0 {
                let n = remaining.min(inbuf.len() as u64) as usize;
                f.read_exact(&mut inbuf[..n]).map_err(|x| x.to_string())?;
                (start, end) = (0, n);
                remaining -= n as u64;
            }
            let r = inflate(&mut state, &inbuf[start..end], &mut outbuf, MZFlush::None);
            start += r.bytes_consumed;
            emit(&outbuf[..r.bytes_written], &mut crc, &mut total)?;
            match r.status {
                Ok(MZStatus::StreamEnd) => break,
                // A call that moved nothing never will (the input was refilled above): no endless loop.
                Ok(_) | Err(MZError::Buf) if r.bytes_consumed == 0 && r.bytes_written == 0 => return Err("the compressed data ends early".into()),
                Ok(_) | Err(MZError::Buf) => {}
                Err(err) => return Err(format!("cannot inflate: {err:?}")),
            }
        },
        m => return Err(format!("compression method {m} is not supported")),
    }
    out.flush().map_err(|x| x.to_string())?;
    if total != e.usize {
        return Err(format!("{total} bytes, the archive says {}", e.usize));
    }
    if crc != e.crc {
        return Err("CRC-32 mismatch".into());
    }
    Ok(())
}

/// An entry's file name, the way the script's `[IO.Path]::GetFileName` read it:
/// after the last `/`, `\` or `:`, so `..\..\x.dll` or `C:\x.dll` can't leave the folder it is joined to.
pub fn leaf_of(entry: &str) -> &str {
    entry.rsplit(['/', '\\', ':']).next().unwrap_or(entry)
}

/// Extract every `.dll` entry for which `dest_for(entry path)` names a file. Returns the DLL file
/// names written.
pub fn extract_dlls(wheel: &Path, dest_for: &dyn Fn(&str) -> Option<PathBuf>) -> Result<Vec<String>, String> {
    let mut f = File::open(wheel).map_err(|e| format!("{}: {e}", wheel.display()))?;
    let mut written = Vec::new();
    for e in entries(&mut f).map_err(|x| format!("{}: {x}", wheel.display()))? {
        let leaf = leaf_of(&e.name).to_string();
        if !leaf.to_ascii_lowercase().ends_with(".dll") {
            continue;
        }
        let Some(dest) = dest_for(&e.name) else { continue };
        extract_entry(&mut f, &e, &dest)?;
        written.push(leaf);
    }
    Ok(written)
}

/// A zip file's bytes with the given entries (name, content, deflated?): for tests.
#[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("wheel-{name}"))
    }

    #[test]
    fn crc32_of_the_check_string() {
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xCBF4_3926);
    }

    #[test]
    fn deflated_and_stored_dlls_are_extracted_and_others_skipped() {
        let d = tmp("ok");
        let big: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let zip = make_zip(&[
            ("p/bin/a.dll", &big, true),
            ("p/bin/b.dll", b"stored bytes", false),
            ("p/readme.txt", b"x", true),
            ("p/lib/c.dll", b"not wanted", true),
        ]);
        let wheel = d.join("w.whl");
        std::fs::write(&wheel, zip).unwrap();
        let out = d.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let o = out.clone();
        let names = extract_dlls(&wheel, &|n| n.contains("/bin/").then(|| o.join(n.rsplit('/').next().unwrap_or("")))).unwrap();
        assert_eq!(names, vec!["a.dll", "b.dll"]);
        assert_eq!(std::fs::read(out.join("a.dll")).unwrap(), big);
        assert_eq!(std::fs::read(out.join("b.dll")).unwrap(), b"stored bytes");
        assert!(!out.join("c.dll").exists() && !out.join("a.dll.part").exists());
    }

    #[test]
    fn a_corrupt_entry_fails_and_leaves_no_part_file() {
        let d = tmp("bad");
        let mut zip = make_zip(&[("p/bin/a.dll", b"hello hello hello", false)]);
        let at = zip.windows(5).position(|w| w == b"hello").unwrap();
        zip[at] = b'J';
        let wheel = d.join("w.whl");
        std::fs::write(&wheel, zip).unwrap();
        let o = d.to_path_buf();
        let err = extract_dlls(&wheel, &|_| Some(o.join("a.dll"))).unwrap_err();
        assert!(err.contains("CRC-32"), "{err}");
        assert!(!d.join("a.dll").exists() && !d.join("a.dll.part").exists());
        std::fs::write(&wheel, b"not a zip at all, just text").unwrap();
        assert!(extract_dlls(&wheel, &|_| None).unwrap_err().contains("not a zip"));
    }

    /// The offset of the only central directory header of a one-entry `make_zip`.
    fn central(zip: &[u8]) -> usize {
        zip.windows(4).position(|w| w == [0x50, 0x4B, 0x01, 0x02]).unwrap()
    }

    #[test]
    fn a_cut_deflate_stream_is_an_error_not_an_endless_loop() {
        let d = tmp("cut");
        let data: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let mut zip = make_zip(&[("p/bin/a.dll", &data, true)]);
        let at = central(&zip) + 20;
        zip[at..at + 4].copy_from_slice(&1000u32.to_le_bytes());
        let wheel = d.join("w.whl");
        std::fs::write(&wheel, zip).unwrap();
        let o = d.to_path_buf();
        let err = extract_dlls(&wheel, &|_| Some(o.join("a.dll"))).unwrap_err();
        assert!(err.contains("ends early"), "{err}");
        assert!(!d.join("a.dll").exists() && !d.join("a.dll.part").exists());
    }

    #[test]
    fn a_stream_bigger_than_its_entry_stops_at_the_entrys_size() {
        let d = tmp("bomb");
        let data = vec![0u8; 3_000_000];
        let mut zip = make_zip(&[("p/bin/a.dll", &data, true)]);
        let at = central(&zip) + 24;
        zip[at..at + 4].copy_from_slice(&10u32.to_le_bytes());
        let wheel = d.join("w.whl");
        std::fs::write(&wheel, zip).unwrap();
        let o = d.to_path_buf();
        let err = extract_dlls(&wheel, &|_| Some(o.join("a.dll"))).unwrap_err();
        assert!(err.contains("more bytes"), "{err}");
        assert!(!d.join("a.dll").exists() && !d.join("a.dll.part").exists());
    }

    #[test]
    fn broken_zip_tables_are_errors_without_a_panic_or_a_huge_allocation() {
        let d = tmp("tables");
        let good = make_zip(&[("p/bin/a.dll", b"hello", true)]);
        let wheel = d.join("w.whl");
        let eocd = good.len() - 22;
        let o = d.to_path_buf();
        let run = |bytes: &[u8]| {
            std::fs::write(&wheel, bytes).unwrap();
            extract_dlls(&wheel, &|_| Some(o.join("a.dll")))
        };
        // A central directory of almost 4 GB in a small file; one past the file's end.
        let mut z = good.clone();
        z[eocd + 12..eocd + 16].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(run(&z).unwrap_err().contains("central directory"));
        let mut z = good.clone();
        z[eocd + 16..eocd + 20].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(run(&z).unwrap_err().contains("central directory"));
        // Zip64 markers, more entries than there are, a name past the end, a local header past the end.
        let mut z = good.clone();
        z[eocd + 10..eocd + 12].copy_from_slice(&0xFFFFu16.to_le_bytes());
        assert!(run(&z).unwrap_err().contains("zip64"));
        let mut z = good.clone();
        z[eocd + 10..eocd + 12].copy_from_slice(&500u16.to_le_bytes());
        assert!(run(&z).is_err());
        let c = central(&good);
        let mut z = good.clone();
        z[c + 28..c + 30].copy_from_slice(&0xFFF0u16.to_le_bytes());
        assert!(run(&z).is_err());
        let mut z = good.clone();
        z[c + 42..c + 46].copy_from_slice(&0x7FFF_FFF0u32.to_le_bytes());
        assert!(run(&z).is_err());
        // Every cut of a good file.
        for n in 0..good.len() {
            assert!(run(&good[..n]).is_err(), "{n}");
        }
        assert!(run(&good).is_ok());
    }

    #[test]
    fn an_entry_name_cannot_leave_its_folder() {
        assert_eq!(leaf_of("p/bin/a.dll"), "a.dll");
        assert_eq!(leaf_of(r"p/bin/..\..\evil.dll"), "evil.dll");
        assert_eq!(leaf_of(r"p/bin/C:\Windows\evil.dll"), "evil.dll");
        assert_eq!(leaf_of("p/bin/../../evil.dll"), "evil.dll");
        assert_eq!(leaf_of("p/bin/a.txt:evil.dll"), "evil.dll");
    }

    /// A zip made by another program (.NET's, the library the old script read wheels with), big enough
    /// to cross the reader's buffers: the bytes come back the same.
    #[test]
    fn a_real_zip_from_dotnet_is_read_byte_for_byte() {
        let d = tmp("dotnet");
        let src = d.join("src");
        std::fs::create_dir_all(src.join("bin")).unwrap();
        let exe = std::env::current_exe().unwrap();
        std::fs::copy(&exe, src.join("bin").join("big.dll")).unwrap();
        let zip = d.join("w.zip");
        let script = format!(
            "Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::CreateFromDirectory('{}', '{}')",
            src.display(),
            zip.display()
        );
        let st = std::process::Command::new("powershell.exe").args(["-NoProfile", "-Command", &script]).status().unwrap();
        assert!(st.success());
        let out = d.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let o = out.clone();
        assert_eq!(extract_dlls(&zip, &|_| Some(o.join("big.dll"))).unwrap(), ["big.dll"]);
        assert!(std::fs::read(out.join("big.dll")).unwrap() == std::fs::read(&exe).unwrap());
    }
}
