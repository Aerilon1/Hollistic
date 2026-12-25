//! Hollistic: a movie whose NVENC session breaks mid-export carries on from its last whole group of
//! pictures instead of starting over.
//!
//! Found on a 3½-hour export of a 73-minute film: a Windows GPU timeout (nvlddmkm event 153) 11
//! minutes in faulted the CUDA context, NVENC failed, and Automatic restarted the whole movie from
//! frame 0 on the software encoder, re-rendering what was done. Now the video
//! packets of the group of pictures being encoded stay in memory ([`GopHold`]) until the next key
//! frame completes it, so the file only ever holds whole groups. When NVENC fails, the open group
//! is dropped, a new NVENC session opens once the codecs have recovered (they reset or replace
//! their CUDA context when the last session closes, `effectcraft_nvcodec::recover`), and the
//! export renders on from that group's key frame: the new session starts with an IDR picture and
//! the same sequence header, so the stream continues as one. Only where that can't hold does the
//! old restart run: a group that isn't closed (its key frame's sample isn't its frame), a group
//! larger than [`HOLD_MAX`], a new session with another sequence header, codecs that don't
//! recover within [`RECOVER_WAIT`], a shared render's module (its feed can't rewind), a second failure
//! before a whole group was written since the last resume.

use std::time::Duration;

use craft_media::isobmff::SampleEntry;

use crate::encode::{Packet, VideoEncoder};

/// The most video a group may hold in memory; a larger one is written as it comes and can't be
/// resumed (the restart covers it). Two seconds of 4K at 100 Mbps is 25 MB.
pub(crate) const HOLD_MAX: usize = 64 << 20;

/// How long a resume waits for the codecs to recover (the failed session closing, the context
/// reset or replaced).
pub(crate) const RECOVER_WAIT: Duration = Duration::from_secs(10);

/// The video packets of the group of pictures being encoded, held until the next key frame
/// completes it.
pub(crate) struct GopHold {
    on: bool,
    held: Vec<Packet>,
    held_bytes: usize,
    /// Samples written to the file.
    written: u64,
    /// The encoder's reorder delay (frames) and a frame's duration (track units).
    delay: i64,
    dur: i64,
    /// The held group's first frame, when the samples written before it are exactly the frames
    /// before it (a closed group: the stream can start again there).
    resume: Option<u64>,
    /// The frame the last resume carried on from: a failure again before a
    /// whole group was written since (one that comes back every time) doesn't resume there again.
    resumed: Option<u64>,
}

impl GopHold {
    /// `on`: the encoder can take over a stream ([`VideoEncoder::resumable`]); off, packets pass
    /// straight through. `media_start`: its edit-list delay; `dur`: a frame in track units.
    pub(crate) fn new(on: bool, media_start: Option<i64>, dur: i64) -> GopHold {
        let dur = dur.max(1);
        let delay = media_start.map_or(0, |m| m / dur);
        GopHold { on, held: Vec::new(), held_bytes: 0, written: 0, delay, dur, resume: None, resumed: None }
    }

    /// The encoder's packets `ps` (decode order): what can be written now.
    pub(crate) fn push(&mut self, ps: Vec<Packet>) -> Vec<Packet> {
        if !self.on {
            return ps;
        }
        let mut out = Vec::new();
        for p in ps {
            if p.key {
                // The held group is whole: written. The new one starts at this key frame.
                self.release(&mut out);
                let cto = i64::from(p.cto);
                let s = self.written as i64;
                let pts = s + cto / self.dur - self.delay;
                self.resume = (cto % self.dur == 0 && pts == s).then_some(self.written);
            }
            self.held_bytes += p.data.len();
            self.held.push(p);
            if self.held_bytes > HOLD_MAX {
                self.release(&mut out);
                self.resume = None;
            }
        }
        out
    }

    fn release(&mut self, out: &mut Vec<Packet>) {
        self.written += self.held.len() as u64;
        out.append(&mut self.held);
        self.held_bytes = 0;
    }

    /// The end of the movie: everything held.
    pub(crate) fn finish(&mut self) -> Vec<Packet> {
        let mut out = Vec::new();
        self.release(&mut out);
        out
    }

    /// The encoder failed: drop the open group and return the frame to render on from (the
    /// samples written so far), or `None` when the stream can't start again there, or when it
    /// carried on from there before (no whole group since: the same failure would come back
    /// forever).
    pub(crate) fn rewind(&mut self) -> Option<u64> {
        let at = self.resume.take()?;
        if at != self.written || self.resumed == Some(at) {
            return None;
        }
        self.resumed = Some(at);
        self.held.clear();
        self.held_bytes = 0;
        Some(at)
    }
}

/// An encoder that is gone: what stands in the movie's place while the next one opens.
pub(crate) struct Closed(pub(crate) SampleEntry);

impl VideoEncoder for Closed {
    fn sample_entry(&self) -> SampleEntry {
        self.0.clone()
    }
    fn encode(&mut self, _: &crate::pixels::Pixels, _: u64) -> crate::Result<Vec<Packet>> {
        Err(crate::ExportError::Encode("the encoder is closed".into()))
    }
    fn flush(&mut self) -> crate::Result<Vec<Packet>> {
        Ok(Vec::new())
    }
}

/// The encoder `venc` failed with `why` after the movie's held group of pictures: open a new
/// NVENC session for `entry`'s stream and set it to carry on at the group's first frame. `Some`
/// (that frame) when it did; `None` leaves `venc` closed (the caller restarts the movie).
pub(crate) fn reopen(
    hold: &mut GopHold,
    venc: &mut Box<dyn VideoEncoder>,
    entry: &SampleEntry,
    open: impl FnOnce() -> Option<Box<dyn VideoEncoder>>,
) -> Option<u64> {
    if !venc.resumable() {
        return None;
    }
    let at = hold.rewind()?;
    // The failed session closes first: the codecs recover once no encoder is open.
    drop(std::mem::replace(venc, Box::new(Closed(entry.clone()))));
    let mut next = open()?;
    if !next.resumable() || next.sample_entry() != *entry {
        log::warn!(target: "effectcraft_export", "NVENC: the new session's stream header differs: the movie starts over");
        return None;
    }
    next.resume_at(at);
    *venc = next;
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(key: bool, cto_frames: i32) -> Packet {
        Packet { data: vec![0; 10], key, cto: cto_frames * 1001 }
    }

    /// With B-frames (a delay of one frame): a group whose key frame is sample k and shows at
    /// frame k is held whole and can be resumed there; packets pass at the next key frame.
    #[test]
    fn whole_groups_are_written_and_the_open_one_is_held() {
        let mut h = GopHold::new(true, Some(1001), 1001);
        // IDR 0, P 3, B 1, B 2 (cto: pts + 1 − decode index)
        let out = h.push(vec![pkt(true, 1), pkt(false, 3), pkt(false, 0), pkt(false, 0)]);
        assert!(out.is_empty(), "the first group is held");
        // the next IDR at sample 4 shows at frame 4: cto = 4 + 1 − 4 = 1
        let out = h.push(vec![pkt(true, 1), pkt(false, 3)]);
        assert_eq!(out.len(), 4, "the first group is written whole");
        assert_eq!(h.rewind(), Some(4), "the open group starts at frame 4");
        assert!(h.finish().is_empty(), "the open group was dropped");
    }

    /// An open group (its key frame decodes before frames that show earlier) can't be resumed;
    /// nor can one past the memory cap; without `on` nothing is held.
    #[test]
    fn open_groups_and_huge_ones_arent_resumed() {
        let mut h = GopHold::new(true, Some(1001), 1001);
        h.push(vec![pkt(true, 1), pkt(false, 0)]);
        // an I frame at sample 2 that shows at frame 4: frames 2 and 3 come after it
        h.push(vec![pkt(true, 3)]);
        assert_eq!(h.rewind(), None);

        let mut h = GopHold::new(true, None, 1);
        let out = h.push(vec![Packet { data: vec![0; HOLD_MAX + 1], key: true, cto: 0 }]);
        assert_eq!(out.len(), 1, "written at once");
        assert_eq!(h.rewind(), None);

        let mut h = GopHold::new(false, None, 1);
        assert_eq!(h.push(vec![pkt(true, 0), pkt(false, 0)]).len(), 2);
        assert_eq!(h.rewind(), None);
    }

    /// A resumable stand-in for NVENC whose every session fails at the same frame (a failure that
    /// comes back each time, as an `NVENC: …` error for a frame it refuses).
    struct Fake;

    impl VideoEncoder for Fake {
        fn sample_entry(&self) -> SampleEntry {
            SampleEntry::pcm(craft_media::isobmff::PcmConfig { bits: 16, float: false, big_endian: false, signed: true, channels: 1, sample_rate: 48000.0 })
        }
        fn encode(&mut self, _: &crate::pixels::Pixels, _: u64) -> crate::Result<Vec<Packet>> {
            Err(crate::ExportError::Encode("NVENC: refused".into()))
        }
        fn flush(&mut self) -> crate::Result<Vec<Packet>> {
            Ok(Vec::new())
        }
        fn resumable(&self) -> bool {
            true
        }
    }

    /// A session that fails again before a whole group of pictures was
    /// written since the last resume falls back (Automatic restarts in software, NVENC names the
    /// error) instead of carrying on from the same frame forever; after a whole group it may
    /// carry on again, from a later frame.
    #[test]
    fn the_same_failure_again_doesnt_resume_forever() {
        let mut h = GopHold::new(true, Some(1001), 1001);
        let entry = Fake.sample_entry();
        let mut venc: Box<dyn VideoEncoder> = Box::new(Fake);
        h.push(vec![pkt(true, 1), pkt(false, 3), pkt(false, 0), pkt(false, 0)]);
        h.push(vec![pkt(true, 1), pkt(false, 3)]);
        assert_eq!(reopen(&mut h, &mut venc, &entry, || Some(Box::new(Fake))), Some(4), "the first failure carries on");
        // The new session's IDR at sample 4 again, then the same failure.
        h.push(vec![pkt(true, 1), pkt(false, 3)]);
        assert_eq!(reopen(&mut h, &mut venc, &entry, || Some(Box::new(Fake))), None, "no second resume from frame 4");

        // Progress in between: the next group's failure carries on from its own key frame.
        let mut h = GopHold::new(true, Some(1001), 1001);
        h.push(vec![pkt(true, 1), pkt(false, 3), pkt(false, 0), pkt(false, 0)]);
        h.push(vec![pkt(true, 1), pkt(false, 3)]);
        assert_eq!(h.rewind(), Some(4));
        h.push(vec![pkt(true, 1), pkt(false, 3), pkt(false, 0), pkt(false, 0)]);
        h.push(vec![pkt(true, 1)]);
        assert_eq!(h.rewind(), Some(8), "a whole group later: carries on again");
    }
}
