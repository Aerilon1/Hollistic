//! Hollistic: spoken lines kept on disk. On the processor a line takes longer to speak than to
//! hear, and a script is read many times while it is being written: a line spoken before, in this
//! project or another, by the same voice at the same pace, is read back instead.
//!
//! One file per line in one folder, named by a hash of the voice, the pace and the words; the words
//! are in the file too, so two lines with one hash can't be mixed up. The oldest files go when the
//! folder grows past [`MOST_BYTES`]. A file that can't be read or written only means the line is
//! spoken again.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::plan::speedup;
use crate::render::{LineReq, Synth};
use crate::{RATE, Voice};

/// The most the folder holds (about 50 minutes of speech).
pub const MOST_BYTES: u64 = 300 * 1024 * 1024;
/// The first bytes of a file; the number changes when the voice or its trimming does.
const MAGIC: &[u8; 8] = b"HVOICE01";

/// `inner`, with every line it speaks kept in `dir`.
pub struct KeptVoice {
    inner: Arc<dyn Synth>,
    dir: PathBuf,
}

/// What a line's sound depends on. `room` (hundredths of a second) only for one spoken faster to
/// fit: its pace came from it.
fn key(voice: &Voice, text: &str, speed: f64, room: Option<f64>) -> String {
    let room = room.map_or(String::from("-"), |r| format!("{:.0}", r * 100.0));
    format!("{}\n{:.4}\n{room}\n{text}", voice.file, speed)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3))
}

fn read(path: &Path, key: &str) -> Option<(Vec<f32>, f64)> {
    let bytes = std::fs::read(path).ok()?;
    let rest = bytes.strip_prefix(MAGIC.as_slice())?;
    let (pace, rest) = rest.split_first_chunk::<8>()?;
    let (len, rest) = rest.split_first_chunk::<4>()?;
    let (words, sound) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
    let pace = f64::from_le_bytes(*pace);
    if words != key.as_bytes() || sound.is_empty() || sound.len() % 4 != 0 || !(0.1..=10.0).contains(&pace) {
        return None;
    }
    let samples: Vec<f32> = sound.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    samples.iter().all(|x| x.is_finite()).then_some((samples, pace))
}

impl KeptVoice {
    pub fn new(inner: Arc<dyn Synth>, dir: PathBuf) -> KeptVoice {
        prune(&dir, MOST_BYTES);
        KeptVoice { inner, dir }
    }

    fn path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{:016x}.voice", fnv(key.as_bytes())))
    }

    fn get(&self, voice: &Voice, l: &LineReq) -> Option<(Vec<f32>, f64)> {
        let look = |room: Option<f64>| {
            let k = key(voice, l.text, l.speed, room);
            read(&self.path(&k), &k)
        };
        // As it is spoken at its own pace, when that fits its room; else as it was spoken for it.
        look(None).filter(|(a, _)| speedup(a.len() as f64 / f64::from(RATE), l.room) <= 1.0 + 1e-6).or_else(|| look(Some(l.room)))
    }

    fn put(&self, voice: &Voice, l: &LineReq, samples: &[f32], pace: f64) {
        static N: AtomicU64 = AtomicU64::new(0);
        if samples.is_empty() {
            return;
        }
        let k = key(voice, l.text, l.speed, ((pace - l.speed).abs() > 1e-9).then_some(l.room));
        let mut b = Vec::with_capacity(20 + k.len() + samples.len() * 4);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&pace.to_le_bytes());
        b.extend_from_slice(&(k.len() as u32).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        samples.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        let tmp = self.dir.join(format!("{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let kept = std::fs::create_dir_all(&self.dir).and_then(|()| std::fs::write(&tmp, &b)).and_then(|()| std::fs::rename(&tmp, self.path(&k)));
        if kept.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// Delete the oldest kept lines until `dir` holds at most `most` bytes. Only the files made here.
fn prune(dir: &Path, most: u64) {
    let Ok(list) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = list
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "voice"))
        .filter_map(|e| e.metadata().ok().map(|m| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), e.path())))
        .collect();
    files.sort();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (_, len, path) in files {
        if total <= most {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

impl Synth for KeptVoice {
    fn speak(&self, text: &str, voice: &Voice, speed: f64) -> Result<Vec<f32>, String> {
        let l = LineReq { text, speed, room: f64::INFINITY };
        if let Some((a, _)) = self.get(voice, &l) {
            return Ok(a);
        }
        let a = self.inner.speak(text, voice, speed)?;
        self.put(voice, &l, &a, speed);
        Ok(a)
    }

    fn speak_lines(&self, lines: &[LineReq], voice: &Voice) -> Result<Vec<(Vec<f32>, f64)>, String> {
        let mut out: Vec<Option<(Vec<f32>, f64)>> = lines.iter().map(|l| self.get(voice, l)).collect();
        let new: Vec<LineReq> = lines.iter().zip(&out).filter(|(_, o)| o.is_none()).map(|(l, _)| *l).collect();
        if !new.is_empty() {
            let spoken = self.inner.speak_lines(&new, voice)?;
            if spoken.len() != new.len() {
                return Err(format!("the voice spoke {} lines of {}", spoken.len(), new.len()));
            }
            for (l, (a, pace)) in new.iter().zip(&spoken) {
                self.put(voice, l, a, *pace);
            }
            let mut spoken = spoken.into_iter();
            out.iter_mut().filter(|o| o.is_none()).for_each(|o| *o = spoken.next());
        }
        Ok(out.into_iter().flatten().collect())
    }

    fn spoken_on(&self) -> Option<String> {
        self.inner.spoken_on()
    }

    fn batch(&self) -> usize {
        self.inner.batch()
    }

    fn side_by_side(&self) -> usize {
        self.inner.side_by_side()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{Beep, render};
    use crate::{Line, voice};
    use std::sync::atomic::AtomicUsize;

    /// [`Beep`], counting what it speaks.
    #[derive(Default)]
    struct Counted(AtomicUsize);
    impl Synth for Counted {
        fn speak(&self, text: &str, voice: &Voice, speed: f64) -> Result<Vec<f32>, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Beep.speak(text, voice, speed)
        }
    }

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("hollistic-kept-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_script_read_again_speaks_only_its_new_lines() {
        let dir = folder("again");
        let v = voice(crate::DEFAULT_VOICE).unwrap();
        // The second line is too long for its room, so it is spoken twice.
        let mut lines = vec![
            Line::new(0.0, 5.0, "The first line.".to_string()),
            Line::new(5.0, 6.0, "A line far too long for one second.".to_string()),
            Line::new(6.0, 12.0, "And the last.".to_string()),
        ];
        let count = Arc::new(Counted::default());
        let read = |lines: &[Line]| render(lines, v, 1.0, &KeptVoice::new(count.clone(), dir.clone()), &mut |_, _| true).unwrap();
        let first = read(&lines);
        assert_eq!(count.0.load(Ordering::Relaxed), 4);
        assert_eq!(read(&lines), first, "the same sound");
        assert_eq!(count.0.load(Ordering::Relaxed), 4, "nothing spoken again");
        lines[0].text = "Another first line.".into();
        read(&lines);
        assert_eq!(count.0.load(Ordering::Relaxed), 5);
        // A damaged file is spoken again.
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            std::fs::write(f.path(), b"HVOICE01 nonsense").unwrap();
        }
        read(&lines);
        assert_eq!(count.0.load(Ordering::Relaxed), 9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_folder_stays_small_and_other_files_stay() {
        let dir = folder("small");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), [0u8; 500]).unwrap();
        for i in 0..5 {
            std::fs::write(dir.join(format!("{i}.voice")), [0u8; 100]).unwrap();
        }
        prune(&dir, 250);
        let left = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "voice")).count();
        assert_eq!(left, 2);
        assert!(dir.join("notes.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
