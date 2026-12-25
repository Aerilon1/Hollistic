//! Counters of what probing and decoding read: files opened (in place or whole),
//! container indexes built (a movie's demuxer opened over its file), ISO-BMFF headers parsed and
//! audio-track scans. `effectcraft-regress perf`'s import workloads read the process-wide totals
//! ([`io_counts`]); tests read the calling thread's own ([`thread_io_counts`]), which other tests
//! running in parallel don't move.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// What was read so far (since the process started, or on one thread).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoCounts {
    /// Files opened: in place ([`crate::stream`]'s reader, a movie's header) or read whole.
    pub opens: u64,
    /// Container indexes built: a demuxer opened over a file (its sample tables read).
    pub indexes: u64,
    /// ISO-BMFF `moov` boxes parsed beside the demuxer's own (turn, rate, edits, alpha).
    pub header_parses: u64,
    /// Scans of a file's audio tracks (Audio ▸ Audio Track labels, a track's open).
    pub track_scans: u64,
}

impl IoCounts {
    /// `self - before`, field by field.
    pub fn since(self, before: IoCounts) -> IoCounts {
        IoCounts {
            opens: self.opens.saturating_sub(before.opens),
            indexes: self.indexes.saturating_sub(before.indexes),
            header_parses: self.header_parses.saturating_sub(before.header_parses),
            track_scans: self.track_scans.saturating_sub(before.track_scans),
        }
    }
}

static TOTAL: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

thread_local! {
    static THREAD: [Cell<u64>; 4] = const { [Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)] };
}

#[derive(Clone, Copy)]
pub(crate) enum Io {
    Open = 0,
    Index = 1,
    HeaderParse = 2,
    TrackScan = 3,
}

/// Count one `what`.
pub(crate) fn note(what: Io) {
    let i = what as usize;
    if let Some(t) = TOTAL.get(i) {
        t.fetch_add(1, Ordering::Relaxed);
    }
    THREAD.with(|t| {
        if let Some(c) = t.get(i) {
            c.set(c.get().saturating_add(1));
        }
    });
}

fn counts(get: impl Fn(usize) -> u64) -> IoCounts {
    IoCounts { opens: get(0), indexes: get(1), header_parses: get(2), track_scans: get(3) }
}

/// The process-wide totals.
pub fn io_counts() -> IoCounts {
    counts(|i| TOTAL.get(i).map_or(0, |t| t.load(Ordering::Relaxed)))
}

/// The calling thread's own totals.
pub fn thread_io_counts() -> IoCounts {
    THREAD.with(|t| counts(|i| t.get(i).map_or(0, Cell::get)))
}

/// [`craft_media::isobmff::open`] over a movie's header, counted.
pub(crate) fn parse_header<S: craft_media::isobmff::ByteSource>(src: S) -> craft_media::isobmff::Result<craft_media::isobmff::Mp4File> {
    note(Io::HeaderParse);
    craft_media::isobmff::open(src)
}
