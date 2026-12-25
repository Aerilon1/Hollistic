//! The composition's markers as MP4 / MOV chapters.
//!
//! FilmCraft's muxer writes no chapter list and is an external crate, so the finished file is
//! patched: a `udta` box holding a Nero `chpl` box (version 1, 100 ns units, UTF-8 titles) goes
//! at the end of `moov`, and `moov`'s size grows to match. That only works while `moov` is the
//! last top-level box (the muxer writes no fast start): then no `mdat` offset moves. Otherwise
//! the file is left alone.

use std::io::{Read, Seek, SeekFrom, Write};

use effectcraft_project::Comp;
use effectcraft_project::render_queue::ChapterMode;
use effectcraft_time::Tick;

/// `chpl` stores the chapter count in one byte.
const MAX_CHAPTERS: usize = 255;
/// `chpl` stores a title's byte length in one byte.
const MAX_TITLE_BYTES: usize = 255;
/// The title of the chapter added at 0 when the first marker starts later.
const START_TITLE: &str = "Start";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Chapter {
    /// Start in 100 ns units from the first exported frame.
    pub start: u64,
    pub title: String,
}

/// The chapters for the exported span `[span_start, span_end)`: the markers `mode` selects,
/// relative to `span_start`, those outside the span dropped, a chapter at 0 added when the first
/// one starts later. Empty when `mode` is Off or no marker qualifies (an export without chapter
/// markers gets no chapters).
pub(crate) fn list(comp: &Comp, mode: ChapterMode, span_start: Tick, span_end: Tick) -> Vec<Chapter> {
    let mut picked: Vec<(Tick, &str, &str)> = comp
        .markers
        .iter()
        .filter(|m| match mode {
            ChapterMode::Off => false,
            ChapterMode::ChapterMarkers => !m.chapter.trim().is_empty(),
            ChapterMode::AllMarkers => true,
        })
        .filter(|m| m.time >= span_start && m.time < span_end)
        .map(|m| (m.time, m.chapter.as_str(), m.comment.as_str()))
        .collect();
    if picked.is_empty() {
        return Vec::new();
    }
    picked.sort_by_key(|m| m.0);
    let mut out: Vec<Chapter> = picked
        .iter()
        .enumerate()
        .map(|(i, (t, chapter, comment))| {
            let title = match mode {
                ChapterMode::AllMarkers if !comment.trim().is_empty() => comment.trim().to_owned(),
                _ if !chapter.trim().is_empty() => chapter.trim().to_owned(),
                _ => format!("Chapter {}", i + 1),
            };
            Chapter { start: (*t - span_start).to_units_floor(10_000_000).max(0) as u64, title: cut(&title, MAX_TITLE_BYTES) }
        })
        .collect();
    if out[0].start > 0 {
        out.insert(0, Chapter { start: 0, title: START_TITLE.into() });
    }
    out.truncate(MAX_CHAPTERS);
    out
}

/// `s` cut to at most `max` bytes at a character boundary.
fn cut(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_owned();
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// The `udta` box holding the `chpl` box for `chapters`.
fn udta(chapters: &[Chapter]) -> Vec<u8> {
    let mut chpl = Vec::new();
    chpl.extend_from_slice(&[1, 0, 0, 0]); // version 1, flags 0
    chpl.extend_from_slice(&0u32.to_be_bytes()); // reserved
    chpl.push(chapters.len().min(MAX_CHAPTERS) as u8);
    for c in chapters.iter().take(MAX_CHAPTERS) {
        let title = cut(&c.title, MAX_TITLE_BYTES);
        chpl.extend_from_slice(&c.start.to_be_bytes());
        chpl.push(title.len() as u8);
        chpl.extend_from_slice(title.as_bytes());
    }
    let mut chpl_box = Vec::with_capacity(chpl.len() + 8);
    chpl_box.extend_from_slice(&(chpl.len() as u32 + 8).to_be_bytes());
    chpl_box.extend_from_slice(b"chpl");
    chpl_box.extend_from_slice(&chpl);
    let mut out = Vec::with_capacity(chpl_box.len() + 8);
    out.extend_from_slice(&(chpl_box.len() as u32 + 8).to_be_bytes());
    out.extend_from_slice(b"udta");
    out.extend_from_slice(&chpl_box);
    out
}

fn err(e: std::io::Error) -> String {
    e.to_string()
}

/// Append `chapters` to the MP4 / MOV in `f` (see the module docs). On an error the string says
/// why and the boxes as written stay valid: a refused file is untouched, and a failed append
/// leaves `moov`'s size as it was (at most a cut-off box after it, which readers skip).
pub(crate) fn attach<F: Read + Write + Seek>(f: &mut F, chapters: &[Chapter]) -> Result<(), String> {
    if chapters.is_empty() {
        return Ok(());
    }
    let end = f.seek(SeekFrom::End(0)).map_err(err)?;
    // The last top-level `moov`: (offset, header length, size).
    let mut moov: Option<(u64, u64, u64)> = None;
    let mut pos = 0u64;
    while pos < end {
        if end - pos < 8 {
            return Err("trailing bytes after the last box".into());
        }
        f.seek(SeekFrom::Start(pos)).map_err(err)?;
        let mut head = [0u8; 8];
        f.read_exact(&mut head).map_err(err)?;
        let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let (hdr, size) = match size32 {
            0 => (8, end - pos),
            1 => {
                let mut big = [0u8; 8];
                f.read_exact(&mut big).map_err(err)?;
                (16, u64::from_be_bytes(big))
            }
            n => (8, u64::from(n)),
        };
        if size < hdr || size > end - pos {
            return Err("a box runs past the end of the file".into());
        }
        if &head[4..8] == b"moov" {
            moov = Some((pos, hdr, size));
        }
        pos += size;
    }
    let Some((at, hdr, size)) = moov else { return Err("no moov box".into()) };
    if at + size != end {
        return Err("moov is not the last box (sample offsets would move)".into());
    }
    let add = udta(chapters);
    let new_size = size + add.len() as u64;
    let (size_at, size_bytes) = if hdr == 16 {
        (at + 8, new_size.to_be_bytes().to_vec())
    } else {
        let n = u32::try_from(new_size).map_err(|_| "moov would outgrow a 32-bit box size".to_owned())?;
        (at, n.to_be_bytes().to_vec())
    };
    // The `udta` first, `moov`'s size only once it is on disk: a failed
    // append (a full disk) used to leave a `moov` that claimed bytes the file doesn't have.
    f.seek(SeekFrom::End(0)).map_err(err)?;
    f.write_all(&add).map_err(err)?;
    f.flush().map_err(err)?;
    f.seek(SeekFrom::Start(size_at)).map_err(err)?;
    f.write_all(&size_bytes).map_err(err)?;
    f.flush().map_err(err)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn mbox(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = (body.len() as u32 + 8).to_be_bytes().to_vec();
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    }

    fn ch(start: u64, title: &str) -> Chapter {
        Chapter { start, title: title.into() }
    }

    #[test]
    fn cut_keeps_whole_characters() {
        assert_eq!(cut("abc", 255), "abc");
        let s = "é".repeat(200); // 400 bytes
        let c = cut(&s, 255);
        assert_eq!(c.len(), 254);
        assert!(c.chars().all(|x| x == 'é'));
        assert_eq!(cut("日本", 4), "日");
    }

    #[test]
    fn attaches_after_the_last_moov_and_grows_it() {
        let mut file = mbox(b"ftyp", b"isom");
        file.extend(mbox(b"mdat", &[7; 20]));
        file.extend(mbox(b"moov", &mbox(b"mvhd", &[0; 4])));
        let before = file.clone();
        let mut c = Cursor::new(file);
        attach(&mut c, &[ch(0, "A"), ch(5_000_000, "B")]).expect("attach");
        let out = c.into_inner();
        // Everything before `moov` is untouched, `moov`'s size covers the new `udta`.
        let moov_at = before.len() - 20;
        assert_eq!(out[..moov_at], before[..moov_at]);
        let size = u32::from_be_bytes([out[moov_at], out[moov_at + 1], out[moov_at + 2], out[moov_at + 3]]) as usize;
        assert_eq!(moov_at + size, out.len());
        assert_eq!(&out[moov_at + 4..moov_at + 8], b"moov");
        assert_eq!(&out[before.len() + 4..before.len() + 8], b"udta");
    }

    #[test]
    fn refuses_when_moov_is_not_last() {
        let mut file = mbox(b"ftyp", b"isom");
        file.extend(mbox(b"moov", &[]));
        file.extend(mbox(b"mdat", &[1; 8]));
        let before = file.clone();
        let mut c = Cursor::new(file);
        assert!(attach(&mut c, &[ch(0, "A")]).is_err());
        assert_eq!(c.into_inner(), before);
    }

    #[test]
    fn refuses_a_file_without_moov() {
        let mut c = Cursor::new(mbox(b"ftyp", b"isom"));
        assert!(attach(&mut c, &[ch(0, "A")]).is_err());
    }

    /// A file that takes no byte past `cap` (a full disk).
    struct Full {
        c: Cursor<Vec<u8>>,
        cap: u64,
    }
    impl Read for Full {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.c.read(buf)
        }
    }
    impl Seek for Full {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.c.seek(pos)
        }
    }
    impl Write for Full {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let room = self.cap.saturating_sub(self.c.position()) as usize;
            if room == 0 && !buf.is_empty() {
                return Err(std::io::Error::other("disk full"));
            }
            self.c.write(&buf[..room.min(buf.len())])
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A failed append leaves `moov`'s size alone: the file's boxes still
    /// add up to its length (it used to grow the size first and then fail to write the box).
    #[test]
    fn a_failed_append_keeps_the_moov_size() {
        let mut file = mbox(b"ftyp", b"isom");
        file.extend(mbox(b"mdat", &[7; 20]));
        file.extend(mbox(b"moov", &mbox(b"mvhd", &[0; 4])));
        let before = file.clone();
        let cap = before.len() as u64 + 5;
        let mut f = Full { c: Cursor::new(file), cap };
        assert!(attach(&mut f, &[ch(0, "A"), ch(5_000_000, "B")]).is_err());
        let out = f.c.into_inner();
        assert_eq!(out[..before.len()], before[..], "every box as written");
    }

    #[test]
    fn grows_a_64_bit_moov() {
        let mut file = mbox(b"ftyp", b"isom");
        let body = mbox(b"mvhd", &[0; 4]);
        file.extend((1u32).to_be_bytes());
        file.extend_from_slice(b"moov");
        file.extend((body.len() as u64 + 16).to_be_bytes());
        file.extend(&body);
        let moov_at = 12;
        let mut c = Cursor::new(file);
        attach(&mut c, &[ch(0, "A")]).expect("attach");
        let out = c.into_inner();
        let size = u64::from_be_bytes(out[moov_at + 8..moov_at + 16].try_into().expect("8 bytes")) as usize;
        assert_eq!(moov_at + size, out.len());
    }

    #[test]
    fn list_follows_the_mode() {
        use effectcraft_project::Marker;
        use effectcraft_time::FrameRate;
        let sec = Tick::from_seconds_f64;
        let mut c = Comp::new(16, 16, FrameRate::new(10, 1), sec(10.0));
        let mk = |t: f64, chapter: &str, comment: &str| Marker {
            time: sec(t),
            duration: Tick::ZERO,
            comment: comment.into(),
            label: Default::default(),
            chapter: chapter.into(),
            url: String::new(),
            protected: false,
            frame_target: String::new(),
            cue_point: None,
        };
        c.markers = vec![mk(2.0, "Two", ""), mk(1.0, "", "plain note"), mk(0.5, "Before", ""), mk(9.0, "Late", "")];
        // Chapter markers only, span 1..5: the one before is dropped, the one after is outside,
        // and a chapter is added at 0.
        let l = list(&c, ChapterMode::ChapterMarkers, sec(1.0), sec(5.0));
        assert_eq!(l, vec![ch(0, "Start"), ch(10_000_000, "Two")]);
        // All markers: the plain note sits at the start, so no extra chapter.
        let l = list(&c, ChapterMode::AllMarkers, sec(1.0), sec(5.0));
        assert_eq!(l, vec![ch(0, "plain note"), ch(10_000_000, "Two")]);
        assert!(list(&c, ChapterMode::Off, sec(0.0), sec(10.0)).is_empty());
        c.markers = vec![mk(1.0, "", "note")];
        assert!(list(&c, ChapterMode::ChapterMarkers, sec(0.0), sec(10.0)).is_empty());
        assert_eq!(list(&c, ChapterMode::AllMarkers, sec(0.0), sec(10.0)), vec![ch(0, "Start"), ch(10_000_000, "note")]);
        c.markers = vec![mk(1.0, "", "")];
        assert_eq!(list(&c, ChapterMode::AllMarkers, sec(0.0), sec(10.0))[1].title, "Chapter 1");
    }
}
