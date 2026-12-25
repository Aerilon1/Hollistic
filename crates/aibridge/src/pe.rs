//! The DLLs a Windows executable imports, read from its PE import table (no process is
//! started). The ML worker's CUDA build can't start without its CUDA DLLs, and Windows answers
//! that with a modal "DLL not found" box rather than an error, so the host checks first
//! (`worker::missing_dlls`). Only headers and the import names are read: CUDA's DLLs are hundreds
//! of megabytes.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Import descriptors read at most (a real exe has a few dozen).
const MAX_IMPORTS: usize = 1024;
/// Longest DLL name read.
const MAX_NAME: usize = 260;

/// One imported DLL: its name and where the name sits in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    pub name: String,
    /// File offset of the name's first byte.
    pub offset: u64,
    /// From the delay-load table ([`all_imports`] only).
    pub delay: bool,
}

struct Section {
    va: u32,
    size: u32,
    raw: u32,
}

fn read_at(f: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(len);
    f.take(len as u64).read_to_end(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*b.get(at)?, *b.get(at + 1)?, *b.get(at + 2)?, *b.get(at + 3)?]))
}

fn rva_to_offset(sections: &[Section], rva: u32) -> Option<u64> {
    sections.iter().find(|s| rva >= s.va && rva - s.va < s.size).map(|s| u64::from(rva - s.va) + u64::from(s.raw))
}

/// `IMAGE_FILE_MACHINE_*` of a PE file: `0x8664` x64, `0x14c` x86, `0xaa64` ARM64.
/// The loader passes over a DLL built for another machine than the process.
pub fn machine(path: &Path) -> Result<u16, String> {
    let bad = |why: &str| format!("{}: not a Windows executable ({why})", path.display());
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dos = read_at(&mut f, 0, 64)?;
    if dos.get(0..2) != Some(b"MZ") {
        return Err(bad("no MZ header"));
    }
    let pe = u64::from(u32_at(&dos, 0x3c).ok_or_else(|| bad("short header"))?);
    let head = read_at(&mut f, pe, 6)?;
    if head.get(0..4) != Some(b"PE\0\0") {
        return Err(bad("no PE signature"));
    }
    u16_at(&head, 4).ok_or_else(|| bad("short COFF header"))
}

/// The DLLs `path` imports at load time (delay-loaded ones are left out: they don't stop the
/// exe from starting).
pub fn imports(path: &Path) -> Result<Vec<Import>, String> {
    read_imports(path, false)
}

/// Every DLL `path` imports, in table order: the import table, then the delay-load
/// table (the runtime check's walk: one PE reader for the app and `effectcraft-regress runtime`).
pub fn all_imports(path: &Path) -> Result<Vec<Import>, String> {
    read_imports(path, true)
}

/// The names of the descriptors in a table at `at` (`size`-byte entries, the name's RVA at
/// `name_at`); an all-zero entry ends it.
fn table_names(f: &mut File, sections: &[Section], at: u64, size: u64, name_at: usize, delay: bool, out: &mut Vec<Import>) -> Result<(), String> {
    for i in 0..MAX_IMPORTS as u64 {
        let d = read_at(f, at + i * size, size as usize)?;
        if d.len() < size as usize || d.iter().all(|&b| b == 0) {
            break;
        }
        let Some(name_rva) = u32_at(&d, name_at) else { break };
        let Some(off) = rva_to_offset(sections, name_rva) else { continue };
        let raw = read_at(f, off, MAX_NAME)?;
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let name = String::from_utf8_lossy(raw.get(..end).unwrap_or_default()).into_owned();
        if !name.is_empty() {
            out.push(Import { name, offset: off, delay });
        }
    }
    Ok(())
}

fn read_imports(path: &Path, with_delay: bool) -> Result<Vec<Import>, String> {
    let bad = |why: &str| format!("{}: not a Windows executable ({why})", path.display());
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dos = read_at(&mut f, 0, 64)?;
    if dos.get(0..2) != Some(b"MZ") {
        return Err(bad("no MZ header"));
    }
    let pe = u64::from(u32_at(&dos, 0x3c).ok_or_else(|| bad("short header"))?);
    let head = read_at(&mut f, pe, 24)?;
    if head.get(0..4) != Some(b"PE\0\0") {
        return Err(bad("no PE signature"));
    }
    let sections_n = usize::from(u16_at(&head, 6).ok_or_else(|| bad("short COFF header"))?);
    let opt_size = usize::from(u16_at(&head, 20).ok_or_else(|| bad("short COFF header"))?);
    let opt = read_at(&mut f, pe + 24, opt_size)?;
    // Data directories: PE32 at 96, PE32+ at 112; the import table is entry 1.
    let dirs = match u16_at(&opt, 0) {
        Some(0x10b) => 96,
        Some(0x20b) => 112,
        _ => return Err(bad("unknown optional header")),
    };
    let count = u32_at(&opt, dirs - 4).unwrap_or(0);
    if count < 2 {
        return Ok(vec![]);
    }
    let import_rva = u32_at(&opt, dirs + 8).ok_or_else(|| bad("short optional header"))?;
    // The delay-load table is entry 13.
    let delay_rva = if with_delay && count > 13 { u32_at(&opt, dirs + 13 * 8).unwrap_or(0) } else { 0 };
    if import_rva == 0 && delay_rva == 0 {
        return Ok(vec![]);
    }
    let table = read_at(&mut f, pe + 24 + opt_size as u64, sections_n.saturating_mul(40))?;
    let mut sections: Vec<Section> = table
        .as_chunks::<40>()
        .0
        .iter()
        .filter_map(|s| {
            let vsize = u32_at(s, 8)?;
            let raw_size = u32_at(s, 16)?;
            Some(Section { va: u32_at(s, 12)?, size: vsize.max(raw_size), raw: u32_at(s, 20)? })
        })
        .collect();
    // The loader maps the headers at RVA 0 (`SizeOfHeaders`, after the
    // sections so they win): a table there is valid, not "outside the sections".
    if let Some(headers) = u32_at(&opt, 60).filter(|h| *h > 0) {
        sections.push(Section { va: 0, size: headers, raw: 0 });
    }
    let mut out = vec![];
    if import_rva != 0 {
        let at = rva_to_offset(&sections, import_rva).ok_or_else(|| bad("import table outside the sections"))?;
        table_names(&mut f, &sections, at, 20, 12, false, &mut out)?;
    }
    // Delay-load descriptors: 32 bytes, the name's RVA at +4.
    if delay_rva != 0
        && let Some(at) = rva_to_offset(&sections, delay_rva)
    {
        table_names(&mut f, &sections, at, 32, 4, true, &mut out)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_file_that_is_not_an_executable() {
        let dir = std::env::temp_dir().join(format!("effectcraft-pe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.exe");
        std::fs::write(&p, b"MZ but nothing else").unwrap();
        assert!(imports(&p).is_err());
        std::fs::write(&p, b"").unwrap();
        assert!(imports(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The test binary itself is a PE file on Windows and imports the kernel.
    #[cfg(windows)]
    #[test]
    fn reads_the_imports_of_this_test_binary() {
        let me = std::env::current_exe().unwrap();
        let names: Vec<String> = imports(&me).unwrap().into_iter().map(|i| i.name.to_ascii_lowercase()).collect();
        assert!(names.iter().any(|n| n == "kernel32.dll"), "{names:?}");
        // P8b
        #[cfg(target_arch = "x86_64")]
        assert_eq!(machine(&me), Ok(0x8664));
        assert!(machine(Path::new("C:/no/such/file.dll")).is_err());
    }

    /// From `effectcraft-regress`'s former reader (one PE reader now): cut and
    /// corrupted copies of a real file are errors or short lists, never a panic.
    #[test]
    fn broken_pe_files_are_errors_without_a_panic() {
        let p = std::env::temp_dir().join(format!("pe-broken-{}.bin", std::process::id()));
        let good = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        for n in (0..2048).step_by(7) {
            std::fs::write(&p, &good[..n.min(good.len())]).unwrap();
            let _ = all_imports(&p);
            let _ = imports(&p);
        }
        // The PE offset far past the end; every section count.
        let pe = u32::from_le_bytes([good[0x3C], good[0x3D], good[0x3E], good[0x3F]]) as usize;
        let mut z = good[..4096].to_vec();
        z[0x3C..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&p, &z).unwrap();
        assert!(all_imports(&p).is_err());
        let mut z = good[..4096].to_vec();
        z[pe + 6..pe + 8].copy_from_slice(&u16::MAX.to_le_bytes());
        std::fs::write(&p, &z).unwrap();
        let _ = all_imports(&p);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_text_file_is_not_a_pe_file() {
        let p = std::env::temp_dir().join(format!("pe-not-{}.txt", std::process::id()));
        std::fs::write(&p, vec![b'x'; 200]).unwrap();
        assert!(all_imports(&p).unwrap_err().contains("no MZ header"));
        let _ = std::fs::remove_file(&p);
    }

    /// The delay-load table is read only by [`all_imports`] (shell32 delay-loads DLLs).
    #[cfg(windows)]
    #[test]
    fn all_imports_adds_the_delay_load_table() {
        let root = std::env::var_os("SystemRoot").map_or_else(|| std::path::PathBuf::from(r"C:\Windows"), std::path::PathBuf::from);
        let dll = root.join("System32").join("shell32.dll");
        let load = imports(&dll).unwrap();
        let all = all_imports(&dll).unwrap();
        assert!(load.iter().all(|i| !i.delay) && !load.is_empty());
        assert!(all.iter().any(|i| i.delay), "{all:?}");
        assert_eq!(all.iter().filter(|i| !i.delay).cloned().collect::<Vec<_>>(), load, "the import table first, the same entries");
    }

    /// A minimal PE32+ file whose import table (and the name it points at)
    /// sit at `table_rva` / `table_rva + 0x80`: in the headers (below `SizeOfHeaders`, 0x400) or in
    /// its one section (VA 0x1000, file offset 0x400).
    fn tiny_pe(table_rva: u32) -> Vec<u8> {
        let mut f = vec![0u8; 0x600];
        let put16 = |f: &mut Vec<u8>, at: usize, v: u16| f[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |f: &mut Vec<u8>, at: usize, v: u32| f[at..at + 4].copy_from_slice(&v.to_le_bytes());
        f[0..2].copy_from_slice(b"MZ");
        put32(&mut f, 0x3C, 0x40);
        f[0x40..0x44].copy_from_slice(b"PE\0\0");
        put16(&mut f, 0x44, 0x8664);
        put16(&mut f, 0x46, 1);
        put16(&mut f, 0x54, 240);
        let opt = 0x58;
        put16(&mut f, opt, 0x20B);
        put32(&mut f, opt + 60, 0x400); // SizeOfHeaders
        put32(&mut f, opt + 108, 16); // NumberOfRvaAndSizes
        put32(&mut f, opt + 112 + 8, table_rva);
        put32(&mut f, opt + 112 + 12, 40);
        let sec = opt + 240;
        f[sec..sec + 5].copy_from_slice(b".text");
        put32(&mut f, sec + 8, 0x200);
        put32(&mut f, sec + 12, 0x1000);
        put32(&mut f, sec + 16, 0x200);
        put32(&mut f, sec + 20, 0x400);
        let file_at = |rva: u32| if rva >= 0x1000 { (rva - 0x1000 + 0x400) as usize } else { rva as usize };
        put32(&mut f, file_at(table_rva) + 12, table_rva + 0x80);
        let name = file_at(table_rva + 0x80);
        f[name..name + 13].copy_from_slice(b"kernel32.dll\0");
        f
    }

    /// The loader maps RVAs below `SizeOfHeaders` to the headers, so an
    /// import table there is valid: it is read, not an error (which the runtime check's import walk
    /// turned into an UNREADABLE FAIL row).
    #[test]
    fn an_import_table_in_the_headers_is_read() {
        let p = std::env::temp_dir().join(format!("pe-head-{}.dll", std::process::id()));
        for rva in [0x300, 0x1000] {
            std::fs::write(&p, tiny_pe(rva)).unwrap();
            let names: Vec<String> = all_imports(&p).unwrap_or_else(|e| panic!("rva {rva:#x}: {e}")).into_iter().map(|i| i.name).collect();
            assert_eq!(names, ["kernel32.dll"], "rva {rva:#x}");
            assert_eq!(imports(&p).map(|v| v.len()), Ok(1));
        }
        // Past the headers and every section: still an error.
        std::fs::write(&p, tiny_pe(0x300)).unwrap();
        let mut z = std::fs::read(&p).unwrap();
        z[0x58 + 120..0x58 + 124].copy_from_slice(&0x9000u32.to_le_bytes());
        std::fs::write(&p, &z).unwrap();
        assert!(all_imports(&p).unwrap_err().contains("outside the sections"));
        let _ = std::fs::remove_file(&p);
    }
}

/// Test fixtures built from a real PE file.
#[cfg(all(test, windows))]
pub(crate) mod tests_support {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    /// A copy of shell32.dll at `dest` whose first delay-load entry long enough is renamed `name`
    /// (shell32 delay-loads system DLLs; its load-time imports stay as they are).
    pub(crate) fn delay_import_renamed(dest: &Path, name: &[u8]) {
        let root = std::env::var_os("SystemRoot").map_or_else(|| std::path::PathBuf::from(r"C:\Windows"), std::path::PathBuf::from);
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::copy(root.join("System32").join("shell32.dll"), dest).unwrap();
        let target = all_imports(dest).unwrap().into_iter().find(|i| i.delay && i.name.len() >= name.len()).expect("a delay-load entry");
        let mut bytes = std::fs::read(dest).unwrap();
        let at = usize::try_from(target.offset).unwrap();
        for (i, b) in bytes[at..at + target.name.len()].iter_mut().enumerate() {
            *b = name.get(i).copied().unwrap_or(0);
        }
        std::fs::write(dest, bytes).unwrap();
    }
}
