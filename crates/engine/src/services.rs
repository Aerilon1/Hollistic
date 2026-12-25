use super::config;

/// Host services (file access) injected by the frontend.
pub trait Services: Send + Sync {
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>>;
    /// [`Services::read_file`] for a copy that must not load an unbounded file: more than `max`
    /// bytes is an error. The native one opens the file once, reads its size from that handle and
    /// reads through a [`std::io::Read::take`] limit, so a file grown or swapped after the check
    /// still cannot read past `max`.
    fn read_file_bounded(&self, path: &str, max: u64) -> std::io::Result<Vec<u8>> {
        let bytes = self.read_file(path)?;
        if bytes.len() as u64 > max {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path} is larger than the {max}-byte limit")));
        }
        Ok(bytes)
    }
    fn write_file(&self, path: &str, data: &[u8]) -> std::io::Result<()>;
    /// Copy one file to `dst` (File ▸ Dependencies ▸ Collect Files). The native one
    /// streams through a temporary file next to `dst` and renames it, so a multi-gigabyte clip is
    /// never held in memory and a failed copy leaves no half-written file; this default reads the
    /// whole file (virtual file systems in tests and scripts).
    fn copy_file(&self, src: &str, dst: &str) -> std::io::Result<()> {
        let bytes = self.read_file(src)?;
        self.write_file(dst, &bytes)
    }
    /// Whether a file exists (the background footage check after open).
    fn exists(&self, path: &str) -> bool {
        std::path::Path::new(path).exists()
    }
    /// A file's size and modification time (nanoseconds since 1970), to notice that it changed
    /// on disk (Settings ▸ Import ▸ Reload Footage Changed on Disk); `None` when it can't be read.
    fn stamp(&self, path: &str) -> Option<(u64, u128)> {
        let meta = std::fs::metadata(path).ok()?;
        let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
        Some((meta.len(), modified.as_nanos()))
    }
    /// Keep a file the app made for itself (footage extracted from a template): like
    /// [`Services::write_file`], creating its folder, but never offered as a download (web: it
    /// goes to browser storage only).
    fn store_file(&self, path: &str, data: &[u8]) -> std::io::Result<()> {
        if let Some(d) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(d);
        }
        self.write_file(path, data)
    }
    /// The files in folder `dir` (full paths; no folders, no hidden files), for image-sequence
    /// detection on import. A link to a file counts, by the link's own path (a folder of
    /// links imported its sequence as one still). Empty when it can't be read.
    fn list_dir(&self, dir: &str) -> Vec<String> {
        let Ok(rd) = std::fs::read_dir(if dir.is_empty() { "." } else { dir }) else { return vec![] };
        let file = |e: &std::fs::DirEntry| match e.file_type() {
            Ok(t) if t.is_symlink() => std::fs::metadata(e.path()).is_ok_and(|m| m.is_file()),
            Ok(t) => t.is_file(),
            Err(_) => false,
        };
        rd.filter_map(|e| e.ok())
            .filter(|e| file(e) && !e.file_name().to_string_lossy().starts_with('.'))
            .map(|e| e.path().to_string_lossy().to_string())
            .collect()
    }
    /// The folders in folder `dir` (full paths; no files, no hidden folders, no
    /// links), for the folder walk of an import. Empty when it can't be read.
    /// A folder Windows hides (`AppData`, `$RECYCLE.BIN`) is hidden too.
    fn list_subdirs(&self, dir: &str) -> Vec<String> {
        let Ok(rd) = std::fs::read_dir(if dir.is_empty() { "." } else { dir }) else { return vec![] };
        rd.filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()) && !e.file_name().to_string_lossy().starts_with('.') && !hidden_by_windows(e))
            .map(|e| e.path().to_string_lossy().to_string())
            .collect()
    }
    /// Whether `path` is a folder (dropped or picked folders import their files).
    fn is_dir(&self, path: &str) -> bool {
        std::path::Path::new(path).is_dir()
    }
    /// `path` as a list of recent files keeps it (File ▸ Scripts ▸ Recent Script Files): a
    /// relative path is made absolute against the working directory, so it opens the same file
    /// after the working directory changes. `None` when the path can't be made absolute (the
    /// working directory can't be read); the script is then not added to the list.
    fn full_path(&self, path: &str) -> Option<String> {
        std::path::absolute(path).ok().map(|p| p.to_string_lossy().into_owned())
    }
}

/// An entry with Windows' Hidden attribute (Explorer doesn't show it).
#[cfg(windows)]
fn hidden_by_windows(e: &std::fs::DirEntry) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    e.metadata().is_ok_and(|m| m.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0)
}

#[cfg(not(windows))]
fn hidden_by_windows(_: &std::fs::DirEntry) -> bool {
    false
}

/// Native filesystem.
pub struct FsServices;

impl Services for FsServices {
    /// Refuses what isn't a regular file: a project can name `/dev/zero` or a FIFO, and reading
    /// those never ends.
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{path} is not a file")));
        }
        let mut bytes = Vec::new();
        // A sparse file can claim far more than memory: an error, not an abort.
        bytes.try_reserve_exact(usize::try_from(meta.len()).unwrap_or(usize::MAX)).map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
    fn read_file_bounded(&self, path: &str, max: u64) -> std::io::Result<Vec<u8>> {
        use std::io::Read;
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{path} is not a file")));
        }
        if meta.len() > max {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path} is larger than the {max}-byte limit")));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(usize::try_from(meta.len()).unwrap_or(usize::MAX)).map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
        // The size above came from this handle, and the read is capped too: a file that grows
        // after the check still cannot read past `max`. Saturating, so `u64::MAX` cannot overflow.
        file.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > max {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path} is larger than the {max}-byte limit")));
        }
        Ok(bytes)
    }
    fn write_file(&self, path: &str, data: &[u8]) -> std::io::Result<()> {
        config::atomic_write(std::path::Path::new(path), data)
    }
    fn copy_file(&self, src: &str, dst: &str) -> std::io::Result<()> {
        let meta = std::fs::metadata(src)?;
        if !meta.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{src} is not a file")));
        }
        let tmp = format!("{dst}.partial");
        if let Err(e) = std::fs::copy(src, &tmp).and_then(|_| std::fs::rename(&tmp, dst)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
}

/// Imports media files into the project (implemented by the media layer).
pub trait Importer: Send + Sync {
    /// Probe one file and return footage metadata. Image sequences are the engine's
    /// ([`sequence`]): it groups numbered stills and probes their first file here.
    fn probe(&self, path: &str) -> std::result::Result<effectcraft_project::Footage, String>;
    /// [`probe`](Self::probe), and what the import left out of the file (a 3D model's textures
    /// over the limits), which the import shows the user.
    fn probe_noting(&self, path: &str) -> std::result::Result<(effectcraft_project::Footage, Option<String>), String> {
        self.probe(path).map(|f| (f, None))
    }
    /// A footage file's bytes are now at `path` (extracted from a template): hosts whose media
    /// layer reads from memory (the browser) register them; file-based ones need nothing.
    fn register(&self, _path: &str, _data: &[u8]) {}
    /// An image sequence's other frames (its first was probed) are footage now: hosts whose
    /// media layer reads from memory (the browser) register them; file-based ones need nothing.
    fn add_frames(&self, _paths: &[String]) {}
}

#[cfg(test)]
mod tests {
    use super::{FsServices, Services};

    /// A project can name a folder, `/dev/zero` or a FIFO; reading those is an error.
    #[test]
    fn fs_services_read_only_regular_files() {
        let dir = std::env::temp_dir();
        assert!(FsServices.read_file(&dir.to_string_lossy()).is_err());
        #[cfg(unix)]
        assert!(FsServices.read_file("/dev/zero").is_err());
        let f = dir.join(format!("ec-services-read-{}.txt", std::process::id()));
        std::fs::write(&f, b"data").unwrap();
        assert_eq!(FsServices.read_file(&f.to_string_lossy()).unwrap(), b"data");
        let _ = std::fs::remove_file(f);
    }

    /// The limit is inclusive and cannot overflow: `u64::MAX` reads the file, one byte too many
    /// is an error, and nothing past it is read.
    #[test]
    fn fs_services_bounded_read_stops_at_the_limit() {
        let f = std::env::temp_dir().join(format!("ec-services-bounded-{}.txt", std::process::id()));
        std::fs::write(&f, b"data").unwrap();
        let p = f.to_string_lossy().to_string();
        assert_eq!(FsServices.read_file_bounded(&p, u64::MAX).unwrap(), b"data");
        assert_eq!(FsServices.read_file_bounded(&p, 4).unwrap(), b"data");
        assert!(FsServices.read_file_bounded(&p, 3).is_err());
        let _ = std::fs::remove_file(f);
    }

    /// Links to files are listed by their own path (an image sequence of links imported
    /// as one still); a link to a folder is not.
    #[test]
    fn list_dir_keeps_links_to_files() {
        let root = std::env::temp_dir().join(format!("ec-services-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (real, links) = (root.join("real"), root.join("links"));
        std::fs::create_dir_all(&real).unwrap();
        std::fs::create_dir_all(&links).unwrap();
        std::fs::write(real.join("0001.png"), b"x").unwrap();
        #[cfg(unix)]
        let made =
            std::os::unix::fs::symlink(real.join("0001.png"), links.join("0001.png")).and_then(|()| std::os::unix::fs::symlink(&real, links.join("dir")));
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_file(real.join("0001.png"), links.join("0001.png"))
            .and_then(|()| std::os::windows::fs::symlink_dir(&real, links.join("dir")));
        if let Err(e) = made {
            // Windows makes links only with Developer Mode or as administrator.
            eprintln!("skipped: cannot make links here: {e}");
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        let listed = FsServices.list_dir(&links.to_string_lossy());
        assert_eq!(listed, vec![links.join("0001.png").to_string_lossy().to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }
}
