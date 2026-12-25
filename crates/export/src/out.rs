//! Output files: the file system, or an in-memory [`Sink`] chosen per job (the web app, which
//! offers every written file as a download; tests).
//!
//! A file is written next to its place under a `.partial` name and takes its place
//! only once it is complete ([`Out::finish`]): a render that fails or is cancelled leaves an
//! earlier file at that path as it was (it left a 52-byte stub in its place), and a file that
//! can't be replaced (open in a player) fails the render instead of reporting success.
//!
//! A file a job puts in place over an earlier one moves the earlier one
//! aside first (`<name>.previous`, [`Placed`]): a cancelled job puts every earlier file back and
//! removes the files that weren't there ([`Placed::undo`]; an image sequence's frames were
//! deleted), a finished or failed one removes the asides ([`Placed::keep`]; a failed sequence keeps
//! its finished frames for Skip Existing). A file already at the aside name (the user's own, or a
//! crash's leftover) is never written over, read or removed: the aside takes the next free
//! `<name>.<n>.previous` ([`free_aside`]).

use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Mutex;

use crate::{ExportError, Result, io};

/// Receives each finished output file (path as resolved, complete contents) instead of the file
/// system. Called once per file; image sequences call it from the render threads.
pub type Sink = dyn Fn(&str, Vec<u8>) + Send + Sync;

/// One output file being written.
pub(crate) enum Out<'a> {
    File(Staged<'a>),
    Mem { path: String, cur: Cursor<Vec<u8>>, sink: &'a Sink },
}

/// A file being written under its `.partial` name; removed when dropped unfinished.
pub(crate) struct Staged<'a> {
    w: Option<BufWriter<std::fs::File>>,
    tmp: PathBuf,
    path: String,
    /// The files put in place, for the job's clean-up (`Cx::remove_cancelled_outputs`).
    published: Option<&'a Mutex<Vec<Placed>>>,
}

/// A file a job put in place, and where the earlier file at its path went.
#[derive(Debug)]
pub(crate) struct Placed {
    pub(crate) path: String,
    aside: PathBuf,
    /// An earlier file was at `path` and is now at `aside`.
    moved: bool,
}

impl Placed {
    /// Put the earlier file back over the file put in place (one rename: the path is never
    /// empty, and when it fails the earlier file stays at its aside name), or remove the file put
    /// in place when there was none.
    pub(crate) fn undo(&self) -> std::io::Result<()> {
        if self.moved {
            return std::fs::rename(&self.aside, &self.path)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{e}; the earlier file is at {}", self.aside.display())));
        }
        match std::fs::remove_file(&self.path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }

    /// The job is over and the file put in place stays: the earlier file this job moved aside goes
    /// (nothing else at an aside name is ever removed).
    pub(crate) fn keep(&self) -> std::io::Result<()> {
        if !self.moved {
            return Ok(());
        }
        match std::fs::remove_file(&self.aside) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        if let Some(w) = self.w.take() {
            drop(w);
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// The name `path` is written under until it is complete.
pub(crate) fn partial_path(path: &str) -> PathBuf {
    let p = std::path::Path::new(path);
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    p.with_file_name(format!("{name}.partial"))
}

/// The name the earlier file at `path` waits under until the job ends.
pub(crate) fn aside_path(path: &str) -> PathBuf {
    let p = std::path::Path::new(path);
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    p.with_file_name(format!("{name}.previous"))
}

/// The first aside name for `path` with nothing at it:
/// [`aside_path`], else `<name>.2.previous`, `<name>.3.previous`, … (a file already there, the
/// user's own or a crash's leftover, is never written over). `None` when all are taken.
pub(crate) fn free_aside(path: &str) -> Option<PathBuf> {
    let free = |p: &PathBuf| std::fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    let first = aside_path(path);
    if free(&first) {
        return Some(first);
    }
    let p = std::path::Path::new(path);
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    (2..1000u32).map(|n| p.with_file_name(format!("{name}.{n}.previous"))).find(free)
}

/// Create `path` (parent directories included) or an in-memory file for `sink`. A file is put in
/// place by [`Out::finish`], which then adds it to `published`.
pub(crate) fn create<'a>(sink: Option<&'a Sink>, path: &str, published: Option<&'a Mutex<Vec<Placed>>>) -> Result<Out<'a>> {
    match sink {
        Some(sink) => Ok(Out::Mem { path: path.to_string(), cur: Cursor::new(Vec::new()), sink }),
        None => {
            if let Some(dir) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir).map_err(io)?;
            }
            let tmp = partial_path(path);
            // Opened for reading too (the chapter patch reads the boxes back).
            let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tmp).map_err(io)?;
            Ok(Out::File(Staged { w: Some(BufWriter::new(f)), tmp, path: path.to_string(), published }))
        }
    }
}

/// Whether `path` already exists (never for a sink: it has no memory of earlier jobs).
pub(crate) fn exists(sink: Option<&Sink>, path: &str) -> bool {
    sink.is_none() && std::path::Path::new(path).exists()
}

impl Staged<'_> {
    fn writer(&mut self) -> std::io::Result<&mut BufWriter<std::fs::File>> {
        self.w.as_mut().ok_or_else(|| std::io::Error::other("the output file is already finished"))
    }
}

impl Out<'_> {
    /// Flush and close, and put the file in its place (a sink receives the contents now).
    /// Returns the file size.
    pub(crate) fn finish(self) -> Result<u64> {
        match self {
            Out::File(mut s) => {
                let w = s.writer().map_err(io)?;
                w.flush().map_err(io)?;
                let Some(w) = s.w.take() else { return Err(ExportError::Io("the output file is already finished".into())) };
                let f = match w.into_inner() {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = std::fs::remove_file(&s.tmp);
                        return Err(ExportError::Io(e.to_string()));
                    }
                };
                let n = f.metadata().map(|m| m.len()).unwrap_or(0);
                drop(f);
                let cannot = |e: std::io::Error| ExportError::Io(format!("cannot replace {} (is it open in another program?): {e}", s.path));
                // The earlier file moves aside so a cancel or failure can
                // put it back; once per job (a path this job already placed keeps its first aside).
                let placed = |list: &Mutex<Vec<Placed>>| list.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|p| p.path == s.path);
                let fresh = s.published.is_some_and(|list| !placed(list));
                let moved = fresh && std::path::Path::new(&s.path).exists();
                // Never over a file already at the aside name.
                let aside = if moved { free_aside(&s.path) } else { Some(aside_path(&s.path)) };
                let Some(aside) = aside else {
                    let _ = std::fs::remove_file(&s.tmp);
                    return Err(ExportError::Io(format!("cannot replace {}: no free name to keep the earlier file under (.previous)", s.path)));
                };
                if moved && let Err(e) = std::fs::rename(&s.path, &aside) {
                    let _ = std::fs::remove_file(&s.tmp);
                    return Err(cannot(e));
                }
                if let Err(e) = std::fs::rename(&s.tmp, &s.path) {
                    let _ = std::fs::remove_file(&s.tmp);
                    if moved {
                        let _ = std::fs::rename(&aside, &s.path);
                    }
                    return Err(cannot(e));
                }
                if let Some(list) = s.published.filter(|_| fresh) {
                    list.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(Placed { path: s.path.clone(), aside, moved });
                }
                Ok(n)
            }
            Out::Mem { path, cur, sink } => {
                let data = cur.into_inner();
                let n = data.len() as u64;
                sink(&path, data);
                Ok(n)
            }
        }
    }
}

impl Write for Out<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Out::File(s) => s.writer()?.write(buf),
            Out::Mem { cur, .. } => cur.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Out::File(s) => s.writer()?.flush(),
            Out::Mem { .. } => Ok(()),
        }
    }
}

impl Seek for Out<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        match self {
            Out::File(s) => s.writer()?.seek(pos),
            Out::Mem { cur, .. } => cur.seek(pos),
        }
    }
}

/// Reads back what was written (the chapter patch walks the finished file's boxes).
/// A file reads at the position the last seek left it, after the write buffer is flushed.
impl Read for Out<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Out::File(s) => {
                let w = s.writer()?;
                w.flush()?;
                w.get_mut().read(buf)
            }
            Out::Mem { cur, .. } => cur.read(buf),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ec-out-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A file that is not finished (a failed or cancelled render) leaves the earlier file
    /// at its path as it was, and no `.partial` file behind.
    #[test]
    fn an_unfinished_file_keeps_the_earlier_one() {
        let d = dir("unfinished");
        let path = d.join("out.mp4");
        std::fs::write(&path, b"the good render").unwrap();
        let p = path.to_string_lossy().to_string();
        let list = Mutex::new(vec![]);
        {
            let mut f = create(None, &p, Some(&list)).unwrap();
            f.write_all(b"stub").unwrap();
            // dropped without finish: the encode failed
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"the good render");
        assert!(!partial_path(&p).exists());
        assert!(list.lock().unwrap().is_empty(), "nothing put in place");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A finished file replaces the earlier one, with the same contents a direct write gives.
    #[test]
    fn a_finished_file_replaces_the_earlier_one() {
        let d = dir("finished");
        let path = d.join("sub").join("out.mp4");
        let p = path.to_string_lossy().to_string();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"old").unwrap();
        let list = Mutex::new(vec![]);
        let mut f = create(None, &p, Some(&list)).unwrap();
        f.write_all(b"new header ").unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut head = [0u8; 3];
        f.read_exact(&mut head).unwrap();
        assert_eq!(&head, b"new");
        f.seek(SeekFrom::End(0)).unwrap();
        f.write_all(b"and body").unwrap();
        assert!(!std::fs::read(&path).unwrap().starts_with(b"new"), "not in place before it is finished");
        assert_eq!(f.finish().unwrap(), 19);
        assert_eq!(std::fs::read(&path).unwrap(), b"new header and body");
        assert!(!partial_path(&p).exists());
        let placed = list.lock().unwrap();
        assert_eq!(placed.iter().map(|x| x.path.clone()).collect::<Vec<_>>(), vec![p.clone()]);
        assert_eq!(std::fs::read(aside_path(&p)).unwrap(), b"old", "the earlier file waits aside");
        placed[0].keep().unwrap();
        assert!(!aside_path(&p).exists());
        assert_eq!(std::fs::read(&path).unwrap(), b"new header and body");
        drop(placed);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Undoing a placement puts the earlier file back (a path placed
    /// twice keeps the first earlier file) and removes a file that had no earlier one.
    /// A file already at the aside name (`a.png.previous`, the user's own
    /// or a crash's leftover; also `a.png.2.previous`) is never written over, put back or removed.
    #[test]
    fn undo_puts_the_earlier_file_back() {
        let d = dir("undo");
        let (a, b) = (d.join("a.png"), d.join("b.png"));
        let (pa, pb) = (a.to_string_lossy().to_string(), b.to_string_lossy().to_string());
        let theirs = [aside_path(&pa), d.join("a.png.2.previous")];
        std::fs::write(&a, b"earlier a").unwrap();
        for t in &theirs {
            std::fs::write(t, b"the user's own file").unwrap();
        }
        let list = Mutex::new(vec![]);
        for (p, data) in [(&pa, &b"new a"[..]), (&pa, b"newer a"), (&pb, b"new b")] {
            let mut f = create(None, p, Some(&list)).unwrap();
            f.write_all(data).unwrap();
            f.finish().unwrap();
        }
        assert_eq!(std::fs::read(&a).unwrap(), b"newer a");
        assert_eq!(std::fs::read(d.join("a.png.3.previous")).unwrap(), b"earlier a", "aside at the first free name");
        let placed = list.into_inner().unwrap();
        assert_eq!(placed.len(), 2, "a placed once");
        for x in placed.iter().rev() {
            x.undo().unwrap();
        }
        assert_eq!(std::fs::read(&a).unwrap(), b"earlier a");
        assert!(!b.exists(), "b wasn't there");
        assert!(!d.join("a.png.3.previous").exists() && !aside_path(&pb).exists());
        for t in &theirs {
            assert_eq!(std::fs::read(t).unwrap(), b"the user's own file", "{}", t.display());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Keeping a placement removes only the aside this job made:
    /// a file at the aside name of a path that had no earlier file (the user's `b.png.previous`)
    /// stays, as does the user's `a.png.previous` the aside stepped around.
    #[test]
    fn keep_removes_only_this_jobs_aside() {
        let d = dir("keep");
        let (a, b) = (d.join("a.png"), d.join("b.png"));
        let (pa, pb) = (a.to_string_lossy().to_string(), b.to_string_lossy().to_string());
        std::fs::write(&a, b"earlier a").unwrap();
        std::fs::write(aside_path(&pa), b"the user's a").unwrap();
        std::fs::write(aside_path(&pb), b"the user's b").unwrap();
        let list = Mutex::new(vec![]);
        for p in [&pa, &pb] {
            let mut f = create(None, p, Some(&list)).unwrap();
            f.write_all(b"new").unwrap();
            f.finish().unwrap();
        }
        for x in list.into_inner().unwrap() {
            x.keep().unwrap();
        }
        assert_eq!(std::fs::read(&a).unwrap(), b"new");
        assert_eq!(std::fs::read(&b).unwrap(), b"new");
        assert!(!d.join("a.png.2.previous").exists(), "this job's aside went");
        assert_eq!(std::fs::read(aside_path(&pa)).unwrap(), b"the user's a");
        assert_eq!(std::fs::read(aside_path(&pb)).unwrap(), b"the user's b");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The earlier file can't be put back (its aside is open in a
    /// program that doesn't share deleting it): undo fails, says where the earlier file is, and
    /// the earlier file is still there (never removed with nothing put back).
    #[cfg(windows)]
    #[test]
    fn an_undo_that_cannot_put_back_keeps_the_earlier_file() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = dir("undo_locked");
        let a = d.join("a.png");
        let pa = a.to_string_lossy().to_string();
        std::fs::write(&a, b"earlier a").unwrap();
        let list = Mutex::new(vec![]);
        let mut f = create(None, &pa, Some(&list)).unwrap();
        f.write_all(b"new a").unwrap();
        f.finish().unwrap();
        let placed = list.into_inner().unwrap();
        let held = std::fs::OpenOptions::new().read(true).share_mode(1).open(aside_path(&pa)).unwrap();
        let e = placed[0].undo().expect_err("the aside is held").to_string();
        drop(held);
        assert!(e.contains("a.png.previous"), "{e}");
        assert_eq!(std::fs::read(aside_path(&pa)).unwrap(), b"earlier a");
        assert_eq!(std::fs::read(&a).unwrap(), b"new a", "the path is never left empty");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A writer that panics part-way (unwinding) leaves the earlier file as it
    /// was and no `.partial` file.
    #[test]
    fn a_panicking_writer_keeps_the_earlier_one() {
        let d = dir("panic");
        let path = d.join("out.mp4");
        std::fs::write(&path, b"the good render").unwrap();
        let p = path.to_string_lossy().to_string();
        let r = std::panic::catch_unwind(|| {
            let mut f = create(None, &p, None).unwrap();
            f.write_all(b"stub").unwrap();
            assert!(partial_path(&p).exists());
            panic!("the encoder panicked");
        });
        assert!(r.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"the good render");
        assert!(!partial_path(&p).exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
