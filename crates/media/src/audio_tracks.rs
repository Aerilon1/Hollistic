//! Audio tracks after a movie's first (personal fork: Audio ▸ Audio Track).
//!
//! FilmCraft's MP4/MOV and Matroska/WebM sources play a file's first audio track. To play
//! another, the file is opened again through [`Masked`], a reader that relabels the audio tracks
//! before the chosen one as non-audio (MP4/MOV `hdlr` handler `soun` → `ecmk`; Matroska
//! `TrackType` 2 → 0x21, metadata). FilmCraft then picks the chosen track, and its own demuxing,
//! decoding, priming and seeking apply unchanged. Nothing is written to disk.

use std::io;
use std::sync::{Arc, Mutex};

use filmcraft_media::{AudioStreamInfo, ByteReader, SharedReader, SharedSource};

use crate::{MediaError, Result};

/// Largest `moov` box / Matroska `Tracks` element read while scanning.
const MAX_HEADER: u64 = 256 << 20;

/// One audio track found by [`scan`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrack {
    /// Where the bytes that relabel it as non-audio go, and the bytes.
    at: u64,
    mask: Vec<u8>,
    /// Language code (ISO 639-2 or BCP 47), when the file names one.
    pub language: Option<String>,
    /// Track name (Matroska `Name`, such as "Commentary").
    pub name: Option<String>,
    /// Matroska `TrackNumber` (blocks name their track by it); 0 for MP4/MOV.
    number: u64,
    /// The track has no samples: FilmCraft skips it, and [`scan`] leaves it out.
    empty: bool,
}

/// The audio tracks of an MP4/MOV or Matroska/WebM file in file order (empty for other formats).
pub fn scan(r: &dyn ByteReader) -> Vec<AudioTrack> {
    scan_all(r).into_iter().filter(|t| !t.empty).collect()
}

/// Every audio track, those without samples included (`empty`).
fn scan_all(r: &dyn ByteReader) -> Vec<AudioTrack> {
    crate::io_count::note(crate::io_count::Io::TrackScan);
    let mut magic = [0u8; 4];
    if r.read_at(0, &mut magic).is_err() {
        return Vec::new();
    }
    if magic == [0x1A, 0x45, 0xDF, 0xA3] { scan_mkv(r).unwrap_or_default() } else { scan_mp4(r).unwrap_or_default() }
}

/// Which of the file's audio tracks have no samples, one per track.
pub fn empties(r: &dyn ByteReader) -> Vec<bool> {
    scan_all(r).iter().map(|t| t.empty).collect()
}

/// Audio track `track` of a footage item whose saved track list has
/// `stored` entries, as an index among all of the file's audio tracks (`empty`: [`empties`]),
/// which [`open_track`] takes. A list saved before tracks without samples were left out has an
/// entry per audio track, and its index `k` played the first track with samples from the `k`-th
/// on: it is kept as saved, so an older project plays what it did. Today's lists count only the
/// tracks with samples.
pub fn raw_index(empty: &[bool], stored: usize, track: u32) -> u32 {
    if stored == empty.len() || empty.is_empty() {
        return track;
    }
    empty.iter().enumerate().filter(|(_, e)| !**e).nth(track as usize).map_or(track, |(i, _)| i as u32)
}

/// Open audio track `track` of `name` from `base`, counting all of the file's audio tracks (0 =
/// the first; one without samples plays the next with samples, as FilmCraft skips it).
pub fn open_track(name: &str, base: SharedReader, track: u32) -> Result<SharedSource> {
    let tracks = scan_all(&*base);
    let k = track as usize;
    if k >= tracks.len() {
        return Err(MediaError::Unsupported(format!("{name}: no audio track {}", k.saturating_add(1))));
    }
    let patches = tracks.iter().take(k).map(|t| (t.at, t.mask.clone())).collect();
    let r: SharedReader = Arc::new(Masked { base, patches });
    crate::io_count::note(crate::io_count::Io::Index);
    Ok(filmcraft_media::reader::open_reader(name, r, &filmcraft_codecs::reader_openers(), &filmcraft_codecs::openers())?)
}

/// A label per audio track of `name` ("2: AC-3 5.1 [jpn] Commentary"). `first` describes the
/// first track (already known from the file's normal open); the others are opened to read theirs.
pub fn labels(name: &str, base: SharedReader, first: Option<&AudioStreamInfo>) -> Vec<String> {
    let tracks = scan_all(&*base);
    tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.empty)
        .enumerate()
        .map(|(k, (j, t))| {
            let info = if k == 0 { first.cloned() } else { open_track(name, base.clone(), j as u32).ok().and_then(|s| s.info().audio().cloned()) };
            label(k, t, info.as_ref())
        })
        .collect()
}

fn label(k: usize, t: &AudioTrack, info: Option<&AudioStreamInfo>) -> String {
    let mut s = format!("{}:", k + 1);
    match info {
        Some(a) => {
            let ch = match a.channels {
                1 => "Mono".to_string(),
                2 => "Stereo".to_string(),
                6 => "5.1".to_string(),
                8 => "7.1".to_string(),
                n => format!("{n} ch"),
            };
            // Matroska reports some codecs by their bare names ("ac3").
            let codec = match a.codec.as_str() {
                "ac3" => "AC-3".to_string(),
                "eac3" => "E-AC-3".to_string(),
                "truehd" => "TrueHD".to_string(),
                c if c.chars().all(|x| !x.is_ascii_uppercase()) => c.to_ascii_uppercase(),
                c => c.to_string(),
            };
            s.push_str(&format!(" {codec} {ch}"));
        }
        None => s.push_str(" (unreadable)"),
    }
    if let Some(l) = &t.language {
        s.push_str(&format!(" [{l}]"));
    }
    if let Some(n) = &t.name {
        s.push(' ');
        s.push_str(n);
    }
    s
}

/// A reader with some byte ranges replaced.
struct Masked {
    base: SharedReader,
    patches: Vec<(u64, Vec<u8>)>,
}

impl ByteReader for Masked {
    fn len(&self) -> u64 {
        self.base.len()
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.base.read_at(offset, buf)?;
        let end = offset.saturating_add(buf.len() as u64);
        for (at, bytes) in &self.patches {
            let pend = at.saturating_add(bytes.len() as u64);
            if *at >= end || pend <= offset {
                continue;
            }
            let (s, e) = ((*at).max(offset), pend.min(end));
            let dst = buf.get_mut((s - offset) as usize..(e - offset) as usize);
            let src = bytes.get((s - at) as usize..(e - at) as usize);
            if let (Some(dst), Some(src)) = (dst, src) {
                dst.copy_from_slice(src);
            }
        }
        Ok(())
    }
}

/// Reads a file on demand (track sources read the index and the packets they play, not the
/// whole file).
pub(crate) struct FileReader {
    file: Mutex<std::fs::File>,
    len: u64,
}

impl FileReader {
    pub(crate) fn open(path: &str) -> io::Result<FileReader> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(FileReader { file: Mutex::new(file), len })
    }
}

impl ByteReader for FileReader {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

/// An in-memory slice as a reader (parsing a `moov` box or `Tracks` element read whole).
struct Slice<'a>(&'a [u8]);

impl ByteReader for Slice<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let a = usize::try_from(offset).map_err(|_| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        let src = self.0.get(a..a.saturating_add(buf.len())).ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        buf.copy_from_slice(src);
        Ok(())
    }
}

fn read_vec(r: &dyn ByteReader, at: u64, end: u64) -> Option<Vec<u8>> {
    let n = end.checked_sub(at)?;
    if n > MAX_HEADER {
        return None;
    }
    let mut v = vec![0u8; usize::try_from(n).ok()?];
    r.read_at(at, &mut v).ok()?;
    Some(v)
}

// ---------------------------------------------------------------- MP4 / MOV

/// The ISO BMFF box at `pos` (ending by `end`): (payload start, box end, type).
fn mp4_box(r: &dyn ByteReader, pos: u64, end: u64) -> Option<(u64, u64, [u8; 4])> {
    let mut h = [0u8; 8];
    r.read_at(pos, &mut h).ok()?;
    let ty = [h[4], h[5], h[6], h[7]];
    let (hdr, size) = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
        1 => {
            let mut l = [0u8; 8];
            r.read_at(pos.checked_add(8)?, &mut l).ok()?;
            (16, u64::from_be_bytes(l))
        }
        0 => (8, end.checked_sub(pos)?),
        s => (8, u64::from(s)),
    };
    let box_end = pos.checked_add(size)?;
    (size >= hdr && box_end <= end).then_some((pos + hdr, box_end, ty))
}

/// Child boxes of the range `from..to`.
fn mp4_children(r: &dyn ByteReader, from: u64, to: u64) -> Vec<(u64, u64, [u8; 4])> {
    let mut out = Vec::new();
    let mut pos = from;
    while pos < to
        && let Some(b) = mp4_box(r, pos, to)
    {
        out.push(b);
        pos = b.1;
    }
    out
}

fn scan_mp4(r: &dyn ByteReader) -> Option<Vec<AudioTrack>> {
    let (body, end, _) = mp4_children(r, 0, r.len()).into_iter().find(|b| &b.2 == b"moov")?;
    let moov = read_vec(r, body, end)?;
    let m = Slice(&moov);
    let mut out = Vec::new();
    // A fragmented file keeps its samples in `moof` boxes: its `moov` tracks are all empty.
    let fragmented = mp4_children(&m, 0, moov.len() as u64).iter().any(|b| &b.2 == b"mvex");
    for (tb, te, _) in mp4_children(&m, 0, moov.len() as u64).into_iter().filter(|b| &b.2 == b"trak") {
        let Some((mb, me, _)) = mp4_children(&m, tb, te).into_iter().find(|b| &b.2 == b"mdia") else { continue };
        let kids = mp4_children(&m, mb, me);
        // `hdlr`: version/flags, pre-defined (QuickTime: component type), then the handler.
        let Some(&(hb, _, _)) = kids.iter().find(|b| &b.2 == b"hdlr") else { continue };
        let at = hb.checked_add(8)?;
        if moov.get(at as usize..at as usize + 4) != Some(b"soun".as_slice()) {
            continue;
        }
        // FilmCraft plays the first audio track with samples: a track with none isn't one.
        let empty = !fragmented && mp4_sample_count(&m, &kids) == Some(0);
        let language = kids.iter().find(|b| &b.2 == b"mdhd").and_then(|&(b, e, _)| mdhd_language(moov.get(b as usize..e as usize)?));
        out.push(AudioTrack { at: body.checked_add(at)?, mask: b"ecmk".to_vec(), language, name: None, number: 0, empty });
    }
    Some(out)
}

/// The sample count of a `trak`'s `mdia` children from `minf/stbl/stsz` (or `stz2`); `None` when
/// the track has no such table.
fn mp4_sample_count(m: &Slice, mdia_kids: &[(u64, u64, [u8; 4])]) -> Option<u32> {
    let &(nb, ne, _) = mdia_kids.iter().find(|b| &b.2 == b"minf")?;
    let &(sb, se, _) = mp4_children(m, nb, ne).iter().find(|b| &b.2 == b"stbl")?;
    let kids = mp4_children(m, sb, se);
    let &(zb, ze, _) = kids.iter().find(|b| &b.2 == b"stsz" || &b.2 == b"stz2")?;
    // stsz: version/flags, sample size, count. stz2: version/flags, reserved + field size, count.
    let at = usize::try_from(zb).ok()?.checked_add(8)?;
    let end = usize::try_from(ze).ok()?;
    let c = m.0.get(at..at.checked_add(4)?).filter(|_| at + 4 <= end)?;
    Some(u32::from_be_bytes([*c.first()?, *c.get(1)?, *c.get(2)?, *c.get(3)?]))
}

/// QuickTime's Macintosh language codes (values below 0x400 in `mdhd`) as ISO 639-2/T.
const MAC_LANGUAGES: [&str; 34] = [
    "eng", "fra", "deu", "ita", "nld", "swe", "spa", "dan", "por", "nor", "heb", "jpn", "ara", "fin", "ell", "isl", "mlt", "tur", "hrv", "zho", "urd", "hin",
    "tha", "kor", "lit", "pol", "hun", "est", "lav", "sme", "fao", "fas", "rus", "zho",
];

/// The language of an `mdhd` payload: packed ISO 639-2, or a QuickTime Macintosh code (`None`
/// for "und").
fn mdhd_language(b: &[u8]) -> Option<String> {
    let off = if *b.first()? == 1 { 32 } else { 20 };
    let v = u16::from_be_bytes([*b.get(off)?, *b.get(off + 1)?]);
    if v < 0x400 {
        return MAC_LANGUAGES.get(v as usize).map(|s| s.to_string());
    }
    let s: String = [(v >> 10) & 31, (v >> 5) & 31, v & 31].iter().map(|c| char::from(*c as u8 + 0x60)).collect();
    (s.chars().all(|c| c.is_ascii_lowercase()) && s != "und").then_some(s)
}

// ---------------------------------------------------------------- Matroska / WebM

const EBML: u64 = 0x1A45_DFA3;
const SEGMENT: u64 = 0x1853_8067;
const TRACKS: u64 = 0x1654_AE6B;
const TRACK_ENTRY: u64 = 0xAE;
const TRACK_TYPE: u64 = 0x83;
const LANGUAGE: u64 = 0x22_B59C;
const LANGUAGE_BCP47: u64 = 0x22_B59D;
const NAME: u64 = 0x536E;
const TRACK_NUMBER: u64 = 0xD7;
const CLUSTER: u64 = 0x1F43_B675;
const BLOCK_GROUP: u64 = 0xA0;
const BLOCK: u64 = 0xA1;
const SIMPLE_BLOCK: u64 = 0xA3;
/// Most elements read looking for blocks; past it the tracks not yet seen are kept.
const MAX_BLOCK_WALK: usize = 400_000;

/// An EBML variable-length integer at `pos`: (value, length). IDs keep their marker bit; sizes
/// with every value bit set (unknown) are `u64::MAX`.
fn vint(r: &dyn ByteReader, pos: u64, id: bool) -> Option<(u64, u64)> {
    let mut first = [0u8; 1];
    r.read_at(pos, &mut first).ok()?;
    let len = first[0].leading_zeros() as usize + 1;
    if len > if id { 4 } else { 8 } {
        return None;
    }
    let mut b = [0u8; 8];
    let bytes = b.get_mut(..len)?;
    r.read_at(pos, bytes).ok()?;
    let mut v = 0u64;
    for (i, x) in bytes.iter().enumerate() {
        // The size's length marker is cleared (an 8-byte size has no value bits in its first byte).
        let x = if i == 0 && !id { x & u8::MAX.checked_shr(len as u32).unwrap_or(0) } else { *x };
        v = (v << 8) | u64::from(x);
    }
    let unknown = !id && v == (1u64 << (7 * len)) - 1;
    Some((if unknown { u64::MAX } else { v }, len as u64))
}

/// The element at `pos`: (id, data start, data end; `None` for an unknown size).
fn ebml_el(r: &dyn ByteReader, pos: u64) -> Option<(u64, u64, Option<u64>)> {
    let (id, il) = vint(r, pos, true)?;
    let (size, sl) = vint(r, pos.checked_add(il)?, false)?;
    let data = pos.checked_add(il + sl)?;
    let end = if size == u64::MAX { None } else { Some(data.checked_add(size)?) };
    Some((id, data, end))
}

fn scan_mkv(r: &dyn ByteReader) -> Option<Vec<AudioTrack>> {
    let len = r.len();
    let (id, _, end) = ebml_el(r, 0)?;
    if id != EBML {
        return None;
    }
    // The Segment (skipping anything before it, such as Void).
    let mut pos = end?;
    let (seg_data, seg_end) = loop {
        let (id, data, end) = ebml_el(r, pos)?;
        if id == SEGMENT {
            break (data, end.unwrap_or(len).min(len));
        }
        pos = end?;
    };
    // Its children up to Tracks (usually before the first Cluster).
    let mut pos = seg_data;
    while pos < seg_end {
        let (id, data, end) = ebml_el(r, pos)?;
        if id == TRACKS {
            let buf = read_vec(r, data, end?.min(seg_end))?;
            let mut tracks = mkv_tracks(&buf, data);
            mkv_mark_empty(r, seg_data, seg_end, &mut tracks);
            return Some(tracks);
        }
        pos = end?;
    }
    None
}

fn mkv_children(r: &dyn ByteReader, from: u64, to: u64) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::new();
    let mut pos = from;
    while pos < to
        && let Some((id, data, Some(end))) = ebml_el(r, pos)
        && end <= to
    {
        out.push((id, data, end));
        pos = end;
    }
    out
}

/// Marks the tracks the file has no block for `empty` (FilmCraft plays the first audio track
/// with samples). Walks the Segment's clusters until every track has been seen.
fn mkv_mark_empty(r: &dyn ByteReader, from: u64, to: u64, tracks: &mut [AudioTrack]) {
    // A few bytes are read per element: from a window, not the file each time.
    let window = Window { r, buf: Mutex::new((0, Vec::new())) };
    let r: &dyn ByteReader = &window;
    // A track without a `TrackNumber` can't be matched: it stays.
    let mut unseen: Vec<u64> = tracks.iter().map(|t| t.number).filter(|n| *n != 0).collect();
    let (mut pos, mut steps, mut blocks) = (from, 0usize, 0usize);
    while pos < to && !unseen.is_empty() {
        steps += 1;
        if steps > MAX_BLOCK_WALK {
            return;
        }
        let Some((id, data, end)) = ebml_el(r, pos) else { return };
        match id {
            // Containers entered (an unknown-size cluster has no end to skip to).
            CLUSTER | BLOCK_GROUP => pos = data,
            SIMPLE_BLOCK | BLOCK => {
                blocks += 1;
                if let Some((n, _)) = vint(r, data, false) {
                    unseen.retain(|u| *u != n);
                }
                match end {
                    Some(e) => pos = e,
                    None => return,
                }
            }
            _ => match end {
                Some(e) => pos = e,
                None => return,
            },
        }
    }
    // Reached only after the whole Segment was walked (or every track was seen). A file with no
    // block at all (a header only) says nothing about its tracks.
    if blocks == 0 {
        return;
    }
    for t in tracks {
        t.empty = unseen.contains(&t.number);
    }
}

/// Bytes [`Window`] reads at once.
const WINDOW: usize = 4096;

/// `r` read through one cached [`WINDOW`]: the cluster walk reads an
/// element's few header bytes at a time, and a file read for each (a seek and a read) made a
/// walk of [`MAX_BLOCK_WALK`] elements take seconds.
struct Window<'a> {
    r: &'a dyn ByteReader,
    /// (offset, bytes) of the window.
    buf: Mutex<(u64, Vec<u8>)>,
}

impl ByteReader for Window<'_> {
    fn len(&self) -> u64 {
        self.r.len()
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let mut w = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        let at = |w: &(u64, Vec<u8>)| {
            let s = usize::try_from(offset.checked_sub(w.0)?).ok()?;
            w.1.get(s..s.checked_add(out.len())?).map(<[u8]>::to_vec)
        };
        if let Some(src) = at(&w) {
            out.copy_from_slice(&src);
            return Ok(());
        }
        if out.len() > WINDOW {
            return self.r.read_at(offset, out);
        }
        let n = usize::try_from(self.r.len().saturating_sub(offset).min(WINDOW as u64)).unwrap_or(0);
        let mut v = vec![0u8; n];
        self.r.read_at(offset, &mut v)?;
        *w = (offset, v);
        let src = at(&w).ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        out.copy_from_slice(&src);
        Ok(())
    }
}

fn mkv_tracks(buf: &[u8], base: u64) -> Vec<AudioTrack> {
    let r = Slice(buf);
    let text = |d: u64, e: u64| {
        buf.get(d as usize..e as usize).map(|b| String::from_utf8_lossy(b).trim_end_matches('\0').trim().to_string()).filter(|s| !s.is_empty())
    };
    let mut out = Vec::new();
    for (_, eb, ee) in mkv_children(&r, 0, buf.len() as u64).into_iter().filter(|c| c.0 == TRACK_ENTRY) {
        let (mut ty, mut lang, mut bcp47, mut name, mut number) = (None, None, None, None, 0u64);
        for (id, d, e) in mkv_children(&r, eb, ee) {
            match id {
                TRACK_TYPE => ty = Some((d, e)),
                LANGUAGE => lang = text(d, e),
                LANGUAGE_BCP47 => bcp47 = text(d, e),
                NAME => name = text(d, e),
                TRACK_NUMBER => {
                    number = buf.get(d as usize..e as usize).filter(|v| v.len() <= 8).map_or(0, |v| v.iter().fold(0u64, |a, x| (a << 8) | u64::from(*x)))
                }
                _ => {}
            }
        }
        let Some((d, e)) = ty else { continue };
        let Some(v) = buf.get(d as usize..e as usize).filter(|v| (1..=8).contains(&v.len())) else { continue };
        if v.iter().fold(0u64, |a, x| (a << 8) | u64::from(*x)) != 2 {
            continue;
        }
        let mut mask = vec![0u8; v.len()];
        if let Some(last) = mask.last_mut() {
            *last = 0x21;
        }
        let language = bcp47.or(lang).filter(|l| l != "und");
        out.push(AudioTrack { at: base + d, mask, language, name, number, empty: false });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ISO BMFF box.
    fn bx(ty: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        v.extend_from_slice(ty);
        v.extend_from_slice(body);
        v
    }

    fn trak(handler: &[u8; 4], lang: &str) -> Vec<u8> {
        let mut hdlr = vec![0u8; 8];
        hdlr.extend_from_slice(handler);
        hdlr.extend_from_slice(&[0u8; 13]);
        let mut mdhd = vec![0u8; 20];
        let l = lang.as_bytes();
        let packed = (u16::from(l[0] - 0x60) << 10) | (u16::from(l[1] - 0x60) << 5) | u16::from(l[2] - 0x60);
        mdhd.extend_from_slice(&packed.to_be_bytes());
        mdhd.extend_from_slice(&[0, 0]);
        bx(b"trak", &bx(b"mdia", &[bx(b"mdhd", &mdhd), bx(b"hdlr", &hdlr)].concat()))
    }

    /// A `trak` whose `stbl/stsz` says it holds `samples` samples (`stz2` when `compact`).
    fn trak_with(handler: &[u8; 4], lang: &str, samples: u32, compact: bool) -> Vec<u8> {
        let mut stsz = vec![0u8; 4];
        if compact {
            stsz.extend_from_slice(&[0, 0, 0, 16]);
        } else {
            stsz.extend_from_slice(&0u32.to_be_bytes());
        }
        stsz.extend_from_slice(&samples.to_be_bytes());
        let stbl = bx(b"stbl", &bx(if compact { b"stz2" } else { b"stsz" }, &stsz));
        // trak { mdia { mdhd, hdlr, minf { stbl } } }: `trak()`'s boxes without its two headers.
        let mut inner = trak(handler, lang)[16..].to_vec();
        inner.extend(bx(b"minf", &stbl));
        bx(b"trak", &bx(b"mdia", &inner))
    }

    fn read_all(r: &dyn ByteReader) -> Vec<u8> {
        let mut v = vec![0u8; r.len() as usize];
        r.read_at(0, &mut v).unwrap();
        v
    }

    #[test]
    fn mp4_audio_tracks_are_found_and_masked() {
        let moov = bx(b"moov", &[trak(b"vide", "und"), trak(b"soun", "eng"), trak(b"soun", "jpn")].concat());
        let file: Arc<[u8]> = [bx(b"ftyp", b"isom\0\0\0\0"), bx(b"mdat", &[7u8; 32]), moov].concat().into();
        let base: SharedReader = Arc::new(filmcraft_media::reader::MemReader(file.clone()));
        let t = scan(&*base);
        assert_eq!(t.iter().map(|t| t.language.as_deref()).collect::<Vec<_>>(), [Some("eng"), Some("jpn")]);
        let masked = Masked { base, patches: vec![(t[0].at, t[0].mask.clone())] };
        // Reads overlapping the patch only partly are patched too.
        let mut part = [0u8; 2];
        masked.read_at(t[0].at + 2, &mut part).unwrap();
        assert_eq!(&part, b"mk");
        let after = scan(&Slice(&read_all(&masked)));
        assert_eq!(after.len(), 1, "the first audio track no longer reads as audio");
        assert_eq!(after[0].language.as_deref(), Some("jpn"));
        assert_eq!(read_all(&masked).len(), file.len());
    }

    #[test]
    fn mp4_tracks_without_samples_are_not_listed() {
        let ftyp = bx(b"ftyp", b"isom\0\0\0\0");
        let moov = bx(
            b"moov",
            &[trak(b"vide", "und"), trak_with(b"soun", "und", 0, false), trak_with(b"soun", "eng", 5, false), trak_with(b"soun", "jpn", 5, true)].concat(),
        );
        let base: SharedReader = Arc::new(filmcraft_media::reader::MemReader([ftyp.clone(), bx(b"mdat", &[7u8; 32]), moov].concat().into()));
        let t = scan(&*base);
        assert_eq!(t.iter().map(|t| t.language.as_deref()).collect::<Vec<_>>(), [Some("eng"), Some("jpn")], "the empty track is not a track");
        assert_eq!(labels("x.mp4", base.clone(), None).len(), 2);
        // Track 2 masks only the first listed track; FilmCraft skips the empty one by itself.
        let masked = Masked { base: base.clone(), patches: vec![(t[0].at, t[0].mask.clone())] };
        let samples = |r: &dyn ByteReader| scan(&Slice(&read_all(r))).iter().map(|t| t.language.clone()).collect::<Vec<_>>();
        assert_eq!(samples(&masked), [Some("jpn".to_string())]);
        // A track between two real ones, and an empty `stz2` track.
        let moov = bx(b"moov", &[trak_with(b"soun", "eng", 5, false), trak_with(b"soun", "fra", 0, true), trak_with(b"soun", "jpn", 5, false)].concat());
        let b2 = [ftyp.clone(), moov].concat();
        assert_eq!(scan(&Slice(&b2)).iter().map(|t| t.language.as_deref()).collect::<Vec<_>>(), [Some("eng"), Some("jpn")]);
        // A fragmented file keeps its sample-less `moov` tracks: the samples are in the fragments.
        let moov = bx(b"moov", &[trak_with(b"soun", "eng", 0, false), trak_with(b"soun", "jpn", 0, false), bx(b"mvex", &[])].concat());
        assert_eq!(scan(&Slice(&[ftyp, moov].concat())).len(), 2);
    }

    /// A Cluster holding a SimpleBlock for each of `tracks`.
    fn cluster(tracks: &[u8]) -> Vec<u8> {
        let blocks: Vec<u8> = tracks.iter().flat_map(|n| el(&[0xA3], &[0x80 | n, 0, 0, 0x80, 1, 2])).collect();
        el(&[0x1F, 0x43, 0xB6, 0x75], &blocks)
    }

    #[test]
    fn matroska_tracks_without_blocks_are_not_listed() {
        let tracks = el(
            &[0x16, 0x54, 0xAE, 0x6B],
            &[entry_n(1, 1, None, None), entry_n(2, 2, Some("eng"), None), entry_n(3, 2, Some("fra"), None), entry_n(4, 2, Some("jpn"), Some("Commentary"))]
                .concat(),
        );
        // Only tracks 1, 2 and 4 have blocks; track 3 (audio) has none.
        let seg = [&[0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF][..], &tracks, &cluster(&[1, 2, 4])].concat();
        let file: Arc<[u8]> = [el(&[0x1A, 0x45, 0xDF, 0xA3], &el(&[0x42, 0x82], b"matroska")), seg].concat().into();
        let t = scan(&filmcraft_media::reader::MemReader(file));
        assert_eq!(t.iter().map(|t| t.language.as_deref()).collect::<Vec<_>>(), [Some("eng"), Some("jpn")]);
    }

    /// An EBML element with a 1-byte size.
    fn el(id: &[u8], body: &[u8]) -> Vec<u8> {
        assert!(body.len() < 127);
        [id, &[0x80 | body.len() as u8], body].concat()
    }

    fn entry(ty: u8, lang: Option<&str>, name: Option<&str>) -> Vec<u8> {
        entry_n(1, ty, lang, name)
    }

    fn entry_n(number: u8, ty: u8, lang: Option<&str>, name: Option<&str>) -> Vec<u8> {
        let mut b = el(&[0xD7], &[number]);
        b.extend(el(&[0x83], &[ty]));
        if let Some(l) = lang {
            b.extend(el(&[0x22, 0xB5, 0x9C], l.as_bytes()));
        }
        if let Some(n) = name {
            b.extend(el(&[0x53, 0x6E], n.as_bytes()));
        }
        el(&[0xAE], &b)
    }

    #[test]
    fn matroska_audio_tracks_are_found_and_masked() {
        let tracks = el(&[0x16, 0x54, 0xAE, 0x6B], &[entry(1, None, None), entry(2, Some("eng"), None), entry(2, Some("jpn"), Some("Commentary"))].concat());
        // A Segment of unknown size, as live muxers write it.
        let seg = [&[0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF][..], &el(&[0xEC], &[0; 4]), &tracks].concat();
        let file: Arc<[u8]> = [el(&[0x1A, 0x45, 0xDF, 0xA3], &el(&[0x42, 0x82], b"matroska")), seg].concat().into();
        let base: SharedReader = Arc::new(filmcraft_media::reader::MemReader(file));
        let t = scan(&*base);
        assert_eq!(t.len(), 2);
        assert_eq!((t[1].language.as_deref(), t[1].name.as_deref()), (Some("jpn"), Some("Commentary")));
        let masked = Masked { base, patches: vec![(t[0].at, t[0].mask.clone())] };
        let after = scan(&Slice(&read_all(&masked)));
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].name.as_deref(), Some("Commentary"));
        assert_eq!(label(1, &t[1], None), "2: (unreadable) [jpn] Commentary");
    }

    #[test]
    fn other_files_have_no_tracks_and_garbage_does_not_panic() {
        assert!(scan(&Slice(b"RIFF....WAVE")).is_empty());
        assert!(scan(&Slice(&[0x1A, 0x45, 0xDF, 0xA3, 0xFF])).is_empty());
        // 8-byte sizes (no value bits in the first byte) don't overflow.
        assert!(scan(&Slice(&[0x1A, 0x45, 0xDF, 0xA3, 0x01, 0, 0, 0, 0, 0, 0, 0])).is_empty());
        assert_eq!(vint(&Slice(&[0x01, 0, 0, 0, 0, 0, 0, 5]), 0, false), Some((5, 8)));
        assert_eq!(vint(&Slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]), 0, false), Some((u64::MAX, 8)));
        assert!(scan(&Slice(&[0, 0, 0, 1, b'm', b'o', b'o', b'v', 0xFF])).is_empty());
        assert!(scan(&Slice(&[])).is_empty());
    }

    /// A list saved with an entry per audio track keeps its indices; today's list
    /// (tracks with samples only) maps to the track it names.
    #[test]
    fn saved_track_indices_count_the_tracks_their_list_counted() {
        let empty = [true, false, false];
        // Saved before empty tracks were left out: three entries, index 1 played the 2nd track.
        assert_eq!((0..3).map(|k| raw_index(&empty, 3, k)).collect::<Vec<_>>(), [0, 1, 2]);
        // Today's list: two entries, index 1 is the 3rd track.
        assert_eq!((0..2).map(|k| raw_index(&empty, 2, k)).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(raw_index(&[false, true, false], 2, 1), 2);
        // Nothing left out, or the file can't be read: as saved.
        assert_eq!(raw_index(&[false, false], 2, 1), 1);
        assert_eq!(raw_index(&[], 3, 2), 2);
    }

    /// A reader counting its reads.
    struct Counting<'a>(Slice<'a>, std::sync::atomic::AtomicUsize);

    impl ByteReader for Counting<'_> {
        fn len(&self) -> u64 {
            self.0.len()
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0.read_at(offset, buf)
        }
    }

    /// The cluster walk of a file with an audio track without blocks reads the file
    /// in windows (a read per header byte made a long file's walk take seconds), and a file cut
    /// anywhere doesn't panic.
    #[test]
    fn the_block_walk_reads_windows_and_survives_a_cut_file() {
        let tracks = el(&[0x16, 0x54, 0xAE, 0x6B], &[entry_n(1, 2, Some("eng"), None), entry_n(2, 2, Some("fra"), None)].concat());
        let clusters: Vec<u8> = (0..2000).flat_map(|_| cluster(&[1, 1, 1])).collect();
        let seg = [&[0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF][..], &tracks, &clusters].concat();
        let file = [el(&[0x1A, 0x45, 0xDF, 0xA3], &el(&[0x42, 0x82], b"matroska")), seg].concat();
        let r = Counting(Slice(&file), Default::default());
        assert_eq!(scan(&r).len(), 1, "track 2 has no block");
        let reads = r.1.load(std::sync::atomic::Ordering::Relaxed);
        assert!(reads < 100, "{reads} reads for {} bytes", file.len());
        for cut in (file.len() - 120..file.len()).chain([file.len() / 2, 40, 60]) {
            assert!(scan(&Slice(&file[..cut])).len() <= 2, "cut at {cut}");
        }
    }

    /// A raw NUL byte (once in a byte-string literal here) makes git treat the file
    /// as binary: no line diffs or merges, and `git grep -I` skips it.
    #[test]
    fn the_source_has_no_raw_nul_bytes() {
        assert!(!include_str!("audio_tracks.rs").contains('\u{0}'));
    }
}
