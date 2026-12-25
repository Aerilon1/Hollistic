//! The sample queue between the audio feeder and the device callback: a
//! fixed-capacity single-producer single-consumer ring of `f32`, in safe Rust on std atomics.
//!
//! The device callback (the consumer) never takes a lock and never allocates: it reads the
//! producer's write index, copies what is there and publishes its read index. The producer (the
//! feeder thread, the scrub worker or the Speech Studio player) never waits for the callback
//! either: a full ring takes what fits and says how much ([`AudioRing::push`]).
//!
//! **Memory order.** Every slot is an `AtomicU32` holding the sample's bits, written and read
//! relaxed (a plain move on x86 and ARM). The producer publishes its slots with a release store of
//! `head` after writing them, and the consumer reads them only after an acquire load of `head`, so
//! it sees them; the consumer publishes the slots it is done with by a release store of `tail`,
//! which the producer loads with acquire before reusing them.
//!
//! **Clear** (a scrub replaces the snippet still playing) is a skip on the consumer's side: the
//! producer records its own write index in `skip` and the consumer moves its read index up to it
//! at its next read, so the producer never touches the consumer's index.
//!
//! One producer thread and one consumer thread at a time: a second one of either kind only
//! garbles the samples and counts (no memory unsafety, no panic).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub struct AudioRing {
    slots: Box<[AtomicU32]>,
    /// Samples written so far (the producer's index; only the producer stores it).
    head: AtomicU64,
    /// Samples read or skipped so far (the consumer's index; only the consumer stores it).
    tail: AtomicU64,
    /// [`AudioRing::clear`]: the consumer skips everything written before this index.
    skip: AtomicU64,
}

impl AudioRing {
    /// A ring holding up to `capacity` samples (at least 2).
    pub fn new(capacity: usize) -> AudioRing {
        let slots = (0..capacity.max(2)).map(|_| AtomicU32::new(0)).collect();
        AudioRing { slots, head: AtomicU64::new(0), tail: AtomicU64::new(0), skip: AtomicU64::new(0) }
    }

    /// Samples it holds at most.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Samples waiting to be read (any thread; a snapshot).
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let from = self.tail.load(Ordering::Acquire).max(self.skip.load(Ordering::Acquire));
        head.saturating_sub(from) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The slot of absolute index `i`.
    fn slot(&self, i: u64) -> usize {
        (i % self.slots.len() as u64) as usize
    }

    /// Producer: append `samples` (as many as fit). Returns how many were written; never waits.
    pub fn push(&self, samples: &[f32]) -> usize {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let free = (self.slots.len() as u64).saturating_sub(head.saturating_sub(tail)) as usize;
        let n = samples.len().min(free);
        let start = self.slot(head);
        let first = n.min(self.slots.len() - start);
        let (a, b) = samples.get(..n).unwrap_or_default().split_at(first);
        for (slot, s) in self.slots.get(start..start + first).unwrap_or_default().iter().zip(a) {
            slot.store(s.to_bits(), Ordering::Relaxed);
        }
        for (slot, s) in self.slots.get(..b.len()).unwrap_or_default().iter().zip(b) {
            slot.store(s.to_bits(), Ordering::Relaxed);
        }
        self.head.store(head + n as u64, Ordering::Release);
        n
    }

    /// Producer: drop everything written so far (the consumer skips it at its next read).
    pub fn clear(&self) {
        self.skip.store(self.head.load(Ordering::Relaxed), Ordering::Release);
    }

    /// Consumer: move up to `out.len()` samples into `out` (rounded down to a multiple of
    /// `align`, at least 1). Returns how many; the rest of `out` is left as it was.
    pub fn pop_into(&self, out: &mut [f32], align: usize) -> usize {
        // `head` first: a `skip` stored before the head we see is seen too.
        let head = self.head.load(Ordering::Acquire);
        let skip = self.skip.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed).max(skip);
        let avail = head.saturating_sub(tail) as usize;
        let align = align.max(1);
        let n = avail.min(out.len()) / align * align;
        let start = self.slot(tail);
        let first = n.min(self.slots.len() - start);
        let (a, b) = out.split_at_mut(first.min(out.len()));
        for (o, slot) in a.iter_mut().zip(self.slots.get(start..start + first).unwrap_or_default()) {
            *o = f32::from_bits(slot.load(Ordering::Relaxed));
        }
        for (o, slot) in b.iter_mut().take(n - first).zip(self.slots.get(..n - first).unwrap_or_default()) {
            *o = f32::from_bits(slot.load(Ordering::Relaxed));
        }
        self.tail.store(tail + n as u64, Ordering::Release);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn push_and_pop_wrap_around_the_end() {
        let r = AudioRing::new(8);
        let mut out = [0.0f32; 8];
        for round in 0..5 {
            let s: Vec<f32> = (0..6).map(|i| (round * 10 + i) as f32).collect();
            assert_eq!(r.push(&s), 6);
            assert_eq!(r.len(), 6);
            assert_eq!(r.pop_into(&mut out[..6], 2), 6);
            assert_eq!(&out[..6], &s[..]);
            assert!(r.is_empty());
        }
    }

    #[test]
    fn a_full_ring_takes_what_fits() {
        let r = AudioRing::new(4);
        assert_eq!(r.push(&[1.0, 2.0, 3.0]), 3);
        assert_eq!(r.push(&[4.0, 5.0, 6.0]), 1);
        let mut out = [0.0f32; 6];
        assert_eq!(r.pop_into(&mut out, 1), 4);
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    }

    #[test]
    fn pop_keeps_pairs_together() {
        let r = AudioRing::new(16);
        r.push(&[1.0, 2.0, 3.0]);
        let mut out = [9.0f32; 4];
        assert_eq!(r.pop_into(&mut out, 2), 2);
        assert_eq!(out, [1.0, 2.0, 9.0, 9.0]);
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn clear_skips_what_was_written_before_it() {
        let r = AudioRing::new(16);
        r.push(&[1.0, 2.0, 3.0, 4.0]);
        r.clear();
        assert!(r.is_empty());
        r.push(&[5.0, 6.0]);
        let mut out = [0.0f32; 4];
        assert_eq!(r.pop_into(&mut out, 2), 2);
        assert_eq!(&out[..2], &[5.0, 6.0]);
    }

    /// A producer and a consumer thread move 10 M samples: every one arrives once, in order.
    #[test]
    fn threads_keep_order_and_count() {
        const N: u64 = 10_000_000;
        let r = Arc::new(AudioRing::new(4096));
        let p = {
            let r = r.clone();
            std::thread::spawn(move || {
                let mut next = 0u64;
                let mut buf = Vec::with_capacity(700);
                while next < N {
                    buf.clear();
                    buf.extend((next..(next + 700).min(N)).map(|i| (i % 16_777_216) as f32));
                    let n = r.push(&buf);
                    next += n as u64;
                    if n == 0 {
                        std::thread::yield_now();
                    }
                }
            })
        };
        let mut got = 0u64;
        let mut out = vec![0.0f32; 480];
        while got < N {
            let n = r.pop_into(&mut out, 1);
            for v in &out[..n] {
                assert_eq!(*v, (got % 16_777_216) as f32, "sample {got}");
                got += 1;
            }
            if n == 0 {
                std::thread::yield_now();
            }
        }
        p.join().unwrap();
        assert_eq!(got, N);
        assert!(r.is_empty());
    }

    /// Two threads, stereo pairs, a small ring that is often full and a clear
    /// every few pushes. Each sample is `epoch * 65536 + i` (epoch = clears so far, i = its index
    /// in that epoch). The consumer must see: whole pairs; epochs never going back (no stale
    /// sample after it saw a newer clear); each epoch starting at its first sample (the skip lands
    /// exactly on the clear) and running on without a gap or a repeat; one read never mixing two
    /// epochs; nothing that wasn't written.
    #[test]
    fn threads_with_clears_see_no_stale_lost_or_doubled_sample() {
        const EPOCHS: u32 = 250;
        for round in 0..4u32 {
            let r = Arc::new(AudioRing::new(256 + 2 * round as usize * 64));
            let written = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let p = {
                let (r, written, done) = (r.clone(), written.clone(), done.clone());
                std::thread::spawn(move || {
                    let mut buf = Vec::with_capacity(128);
                    for epoch in 0..EPOCHS {
                        if epoch > 0 {
                            r.clear();
                        }
                        let mut i = 0u32;
                        // A few pushes per epoch, some larger than the free space.
                        for k in 0..(3 + (epoch + round) % 9) {
                            let len = 2 * (1 + ((epoch * 7 + k * 13) % 60)) as usize;
                            buf.clear();
                            buf.extend((0..len as u32).map(|j| (epoch * 65_536 + i + j) as f32));
                            // Every other push waits for room (the consumer must keep up);
                            // the rest take what fits.
                            let mut from = 0;
                            loop {
                                let n = r.push(buf.get(from..).unwrap_or_default());
                                assert_eq!(n % 2, 0, "whole pairs written");
                                from += n;
                                if from == len || k % 2 == 1 {
                                    break;
                                }
                                std::thread::yield_now();
                            }
                            i += from as u32;
                            written.fetch_add(from as u64, Ordering::Relaxed);
                        }
                    }
                    done.store(true, Ordering::Release);
                })
            };
            let mut out = vec![0.0f32; 96];
            let (mut epoch, mut next, mut got, mut seen) = (0u32, 0u32, 0u64, 0u32);
            loop {
                let finished = done.load(Ordering::Acquire);
                let n = r.pop_into(&mut out, 2);
                assert_eq!(n % 2, 0, "whole pairs read");
                // A read that sees a clear's new samples saw its skip too: one read, one epoch
                // (an older epoch's samples in it are stale ones the skip should have dropped).
                let epochs = |v: &f32| *v as u32 / 65_536;
                assert!(out[..n].first().map(epochs) == out[..n].last().map(epochs), "one read mixed two epochs: stale samples after a clear");
                for v in &out[..n] {
                    let v = *v as u32;
                    let (e, i) = (v / 65_536, v % 65_536);
                    assert!(e >= epoch, "a stale sample: epoch {e} after {epoch}");
                    if e > epoch {
                        seen += 1;
                        assert_eq!(i, 0, "epoch {e} starts at its first sample, not {i}");
                        epoch = e;
                        next = 0;
                    }
                    assert_eq!(i, next, "epoch {e}: sample {i} where {next} was due (lost or doubled)");
                    next += 1;
                    got += 1;
                }
                if finished && r.is_empty() {
                    break;
                }
                if n == 0 {
                    std::thread::yield_now();
                }
            }
            p.join().unwrap();
            assert!(got <= written.load(Ordering::Relaxed), "nothing read that wasn't written");
            assert_eq!(epoch, EPOCHS - 1, "the last epoch is read");
            assert!(seen > EPOCHS / 2, "the threads interleaved: {seen} epochs seen");
        }
    }

    /// Clear while the producer writes: the consumer only ever sees whole, ordered runs that the
    /// producer wrote (never a slot overwritten under it) and nothing is read twice.
    #[test]
    fn clear_while_the_producer_writes() {
        let r = Arc::new(AudioRing::new(1024));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let p = {
            let (r, done) = (r.clone(), done.clone());
            std::thread::spawn(move || {
                let mut next = 0u32;
                for k in 0..20_000 {
                    if k % 7 == 0 {
                        r.clear();
                    }
                    let buf: Vec<f32> = (0..64).map(|i| (next + i) as f32).collect();
                    next += r.push(&buf) as u32;
                }
                done.store(true, Ordering::Relaxed);
            })
        };
        let mut last = -1.0f32;
        let mut out = vec![0.0f32; 96];
        loop {
            let finished = done.load(Ordering::Relaxed);
            let n = r.pop_into(&mut out, 1);
            for v in &out[..n] {
                assert!(*v > last, "{v} after {last}: read twice or out of order");
                last = *v;
            }
            if finished && r.is_empty() {
                break;
            }
        }
        p.join().unwrap();
    }
}
