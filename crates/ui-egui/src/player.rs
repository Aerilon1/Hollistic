//! Plays a short mono clip (the Library's sound previews) on the app's audio output: the
//! same [`AudioDevice`] the preview uses, opened for as long as the clip plays.

use std::sync::Arc;

use crate::audio::{AudioDevice, AudioFeed};

pub struct Player {
    feed: Arc<AudioFeed>,
    device: Box<dyn AudioDevice>,
    frames: u64,
}

/// Mono `src` at `from` Hz as interleaved stereo at `to` Hz (linear interpolation).
pub fn to_stereo(src: &[f32], from: u32, to: u32) -> Vec<f32> {
    if src.is_empty() || from == 0 || to == 0 {
        return vec![];
    }
    let n = ((src.len() as f64) * to as f64 / from as f64).round() as usize;
    let step = from as f64 / to as f64;
    let last = src.len() - 1;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let x = i as f64 * step;
        let a = (x.floor() as usize).min(last);
        let b = (a + 1).min(last);
        let f = (x - a as f64) as f32;
        let v = src.get(a).copied().unwrap_or(0.0) * (1.0 - f) + src.get(b).copied().unwrap_or(0.0) * f;
        out.push(v);
        out.push(v);
    }
    out
}

impl Player {
    /// Start playing `samples` (mono, `rate` Hz) on `device`.
    pub fn start(mut device: Box<dyn AudioDevice>, samples: &[f32], rate: u32) -> Result<Player, String> {
        let out_rate = device.sample_rate().max(8000);
        let mut buf = to_stereo(samples, rate, out_rate);
        // 3 ms fades: no click at either end.
        let frames = buf.len() / 2;
        let fade = (out_rate as usize * 3 / 1000).clamp(1, frames / 2 + 1);
        for i in 0..frames {
            let g = (i.min(frames - 1 - i) as f32 / fade as f32).min(1.0);
            for v in buf.get_mut(2 * i..2 * i + 2).into_iter().flatten() {
                *v *= g;
            }
        }
        let feed = Arc::new(AudioFeed::with_capacity(frames)); // The whole clip
        feed.push(&buf);
        device.start(feed.clone())?;
        Ok(Player { feed, device, frames: frames as u64 })
    }

    /// A lost output (unplugged, or no pull for
    /// [`crate::audio::DEVICE_LOST_MS`]) counts as finished: the clip stayed "playing" for good,
    /// its position frozen.
    pub fn finished(&self) -> bool {
        self.feed.consumed() >= self.frames || self.feed.queued_frames() == 0 || self.failed().is_some()
    }

    /// Why the output stopped before the clip's end, naming the device
    /// ([`AudioDevice::failed`], or it stopped pulling); `None` while it plays.
    pub fn failed(&self) -> Option<String> {
        self.failed_at(web_time::Instant::now())
    }

    /// [`Player::failed`] at `at` (tests pass their own times).
    pub fn failed_at(&self, at: web_time::Instant) -> Option<String> {
        if self.feed.consumed() >= self.frames {
            return None;
        }
        self.device.failed().or_else(|| crate::audio::no_pull_for(&self.feed, at))
    }

    /// Every UI frame (Web Audio moves queued samples to the output here).
    pub fn pump(&mut self) {
        self.device.pump();
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.device.stop();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn resamples_mono_to_stereo() {
        assert!(to_stereo(&[], 24_000, 48_000).is_empty());
        let s = to_stereo(&[0.0, 1.0], 1, 2);
        assert_eq!(s, vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(to_stereo(&[0.5; 100], 48_000, 24_000).len(), 100);
    }

    /// An output that takes one period, then is gone (or reports it).
    #[derive(Clone, Default)]
    pub(crate) struct Lost(pub(crate) Arc<std::sync::Mutex<Option<String>>>);

    impl AudioDevice for Lost {
        fn sample_rate(&self) -> u32 {
            48_000
        }
        fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
            feed.pull(&mut [0.0f32; 960]);
            Ok(())
        }
        fn stop(&mut self) {}
        fn failed(&self) -> Option<String> {
            self.0.lock().unwrap().clone()
        }
    }

    /// Headphones unplugged mid-clip: the clip ends (it stayed "playing",
    /// its position frozen, until Stop) and says why; an output that just stops pulling ends it
    /// after `DEVICE_LOST_MS`, not before.
    #[test]
    fn a_clip_on_a_lost_output_ends_and_says_why() {
        let dev = Lost::default();
        let p = Player::start(Box::new(dev.clone()), &[0.2; 48_000], 48_000).unwrap();
        assert!(!p.finished() && p.failed().is_none(), "playing");
        let now = web_time::Instant::now();
        assert!(p.failed_at(now + std::time::Duration::from_millis(crate::audio::DEVICE_LOST_MS / 2)).is_none(), "a late pull isn't a lost device");
        let why = p.failed_at(now + std::time::Duration::from_millis(crate::audio::DEVICE_LOST_MS + 100)).unwrap();
        assert!(why.contains("stopped responding"), "{why}");
        *dev.0.lock().unwrap() = Some("the audio output \"Headphones\" is no longer available".into());
        assert!(p.finished(), "a reported loss ends the clip");
        assert_eq!(p.failed().as_deref(), Some("the audio output \"Headphones\" is no longer available"));
    }
}
