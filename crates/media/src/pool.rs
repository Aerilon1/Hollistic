//! [`MediaPool`]: decoded footage frames for the compositor, with a memory-budgeted LRU cache.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use effectcraft_project::{AlphaMode, Footage, FootageKind, ItemId};
use effectcraft_raster::{Image, Px};
use effectcraft_render::disk_cache::Frame8;
use effectcraft_render::reads::{FileStamp, ReadFile, ReadFiles, ReadLog};
use effectcraft_render::{FloatCurve, FootageSource};
use effectcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
use filmcraft_media::{FrameRequest, SharedSource};
use image::metadata::Orientation;

use crate::convert::{AlphaOp, dynamic_to_image, frame_to_image_in, frame_to_image_scaled, frame_to_rgba8, turned};
use crate::downmix::Order;
use crate::gif_anim::{self, Anim};
use crate::reads;
use crate::{MediaError, Result};

// Filmstrip thumbnails and warm-ups (`MediaPool::thumbnail_at`, `MediaPool::warm`).
#[path = "thumbs_warm.rs"]
mod thumbs_warm;
// Frames decoded ahead of an export's renders (`FootageSource::decode_ahead`).
#[path = "decode_ahead.rs"]
mod decode_ahead;
// Compact cache entries (the decoder's frame, converted on a hit) and the hot set.
use crate::compact::{self, Cached};

/// Default frame-cache budget: 1 GiB of decoded frames.
pub const DEFAULT_BUDGET: usize = 1 << 30;

/// The cache path of a missing image-sequence frame (no file can have this name).
const PLACEHOLDER: &str = "\0missing frame";

/// What a missing image-sequence frame shows: 75 % colour bars (white, yellow, cyan, green,
/// magenta, red, blue), the usual "no picture here" frame.
fn colour_bars(w: u32, h: u32) -> Image {
    const BARS: [[f32; 3]; 7] = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let (w, h) = (w.clamp(1, 16_384), h.clamp(1, 16_384));
    let row: Vec<Px> = (0..w)
        .map(|x| {
            let c = BARS.get((x as usize * BARS.len()) / w as usize).copied().unwrap_or([0.0; 3]);
            [c[0] * 0.75, c[1] * 0.75, c[2] * 0.75, 1.0]
        })
        .collect();
    Image { width: w, height: h, data: row.repeat(h as usize) }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    path: Arc<str>,
    frame: i64,
    /// The alpha interpretation (bits 0–1), how float values are encoded (bits 2–3: sRGB, as
    /// stored, a 2.4 power curve) and a placed PDF / Illustrator page's framing (bit 4,
    /// [`Footage::placed_page`]): they change the decoded pixels. bit 5, a movie
    /// item saved sideways.
    interp: u8,
    matte: [u32; 3],
    /// Movie frames decoded reduced: 1/2^level per side (see [`MediaPool::frame_reduced`]).
    level: u8,
    /// A movie frame made at this size for a reduced-resolution render ((0, 0): as decoded).
    size: (u32, u32),
    /// A still at a reduced `size`: the footage's nominal size, which decides whether it is
    /// resampled (see `Inner::still_at_size`); also at its own size for a placed PDF /
    /// Illustrator page, which is drawn to fill it ([`Footage::placed_page`]); (0, 0) otherwise.
    nominal: (u32, u32),
    /// Kept as 8-bit levels ([`FootageSource::frame8`]), not float.
    q8: bool,
}

/// A cached frame's pixels: float, or the 8-bit levels an 8 bpc render quantises it to.
#[derive(Clone)]
enum Pixels {
    F32(Arc<Image>),
    Q8(Arc<Frame8>),
}

impl Pixels {
    #[allow(dead_code)] // Entries are sized as `Cached`, which holds these
    fn bytes(&self) -> usize {
        match self {
            Pixels::F32(img) => img.data.len() * std::mem::size_of::<Px>(),
            Pixels::Q8(f) => f.rgba.len(),
        }
    }
}

struct Entry {
    img: Cached, // was the picture; upstream's 8-bit levels are `Cached::Q8`
    /// The files the frame was decoded from (see [`crate::reads`]).
    files: Arc<ReadFiles>,
    stamp: u64,
    bytes: usize,
}

/// Conformed audio files written by builds before this version are ignored (and written again):
/// version 1 files of sources longer than about 12:36 at 48 kHz were silent from there on;
/// version 2 files were written silent where the source failed to decode, and kept the footage
/// silent from then on.
/// Version 3 also re-conformed audio at another rate than the mix (version 2 files
/// stuttered: upstream fixed the resampler in #274 but kept the version); version 4 because both
/// sides moved to 3 and upstream's multichannel downmix changed what conformed files hold.
const CONFORM_VERSION: u32 = 4;

/// Footage longer than this (24 hours) is read from its decoder rather than conformed: its
/// duration comes from the file's header, and a damaged one claiming days of audio had the
/// conform thread allocate all of it at once.
const MAX_CONFORM_SECONDS: i64 = 24 * 3600;

/// The sample rates audio is read at; a header outside them is damaged or hostile.
const MIN_SAMPLE_RATE: u32 = 1_000;
const MAX_SAMPLE_RATE: u32 = 768_000;

/// The sample frames of `footage`'s audio at `rate` Hz that a conformed file holds, `None` past
/// [`MAX_CONFORM_SECONDS`].
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn conform_frames(footage: &Footage, rate: u32) -> Option<usize> {
    let frames = footage.duration.to_units_floor(i64::from(rate)).max(0);
    if frames > MAX_CONFORM_SECONDS.saturating_mul(i64::from(rate)) {
        return None;
    }
    usize::try_from(frames).ok()
}

/// The source time of sample frame `at` at `rate` Hz. (`at` × ticks per second overflows `i64`
/// past about 12:36 at 48 kHz.)
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn sample_time(at: usize, rate: u32) -> Tick {
    Tick::from_units(i64::try_from(at).unwrap_or(i64::MAX), i64::from(rate))
}

/// At most this many recycled pixel buffers are kept (outside the budget).
const MAX_SPARE: usize = 4;

/// Least-recently-used frames, bounded by bytes.
#[derive(Default)]
struct Lru {
    map: HashMap<Key, Entry>,
    order: BTreeMap<u64, Key>,
    clock: u64,
    bytes: usize,
    /// Pixel buffers of evicted frames nobody else holds, reused for new frames: playback then
    /// writes into memory that is already mapped instead of faulting in fresh pages every frame.
    spare: Vec<Vec<Px>>,
    /// The last pictures made from compact entries (outside the budget).
    hot: compact::Hot<Key>,
}

impl Lru {
    /// The cached frame and its read files for `k`, marking the entry as most recently used.
    fn get(&mut self, k: &Key) -> Option<(Cached, Arc<ReadFiles>)> {
        let e = self.map.get_mut(k)?;
        self.order.remove(&e.stamp);
        self.clock += 1;
        e.stamp = self.clock;
        self.order.insert(e.stamp, k.clone());
        Some((e.img.clone(), e.files.clone()))
    }
    #[cfg_attr(not(test), allow(dead_code))] // the frame cache uses `insert_cached`
    /// Stores a frame with its read files under `k` and evicts the least recently used entries until the cache fits `budget` bytes.
    fn insert(&mut self, k: Key, img: Pixels, files: Arc<ReadFiles>, budget: usize) {
        let img = match img {
            Pixels::F32(img) => Cached::Image(img),
            Pixels::Q8(f) => Cached::Q8(f),
        };
        self.insert_cached(k, img, files, budget);
    }
    /// [`Lru::insert`] of any entry, counting its compact size.
    fn insert_cached(&mut self, k: Key, img: Cached, files: Arc<ReadFiles>, budget: usize) {
        let bytes = img.bytes();
        self.clock += 1;
        if let Some(old) = self.map.insert(k.clone(), Entry { img, files, stamp: self.clock, bytes }) {
            self.order.remove(&old.stamp);
            self.bytes -= old.bytes;
        }
        self.order.insert(self.clock, k);
        self.bytes += bytes;
        self.evict(budget);
    }
    fn remove(&mut self, k: &Key) {
        if let Some(e) = self.map.remove(k) {
            self.order.remove(&e.stamp);
            self.bytes -= e.bytes;
        }
        self.hot.remove(k);
    }
    /// Evict least-recently-used frames until within `budget` (the newest frame always stays).
    fn evict(&mut self, budget: usize) {
        while self.bytes > budget && self.map.len() > 1 {
            let Some((_, k)) = self.order.pop_first() else { break };
            if let Some(e) = self.map.remove(&k) {
                self.bytes -= e.bytes;
                // A compact entry's picture goes with it.
                let pic = match e.img {
                    Cached::Image(img) => Some(img),
                    _ => self.hot.remove(&k),
                };
                if let Some(img) = pic {
                    self.recycle(img);
                }
            }
        }
    }
    /// Keep `img`'s buffer for a new frame when nobody else holds it.
    fn recycle(&mut self, img: Arc<Image>) {
        if self.spare.len() < MAX_SPARE
            && let Ok(img) = Arc::try_unwrap(img)
        {
            self.spare.push(img.data);
        }
    }
    /// Keep `img` in the hot set as `k`'s picture.
    fn hot_put(&mut self, k: Key, img: Arc<Image>) {
        for gone in self.hot.put(k, img) {
            self.recycle(gone);
        }
    }
    /// [`Lru::hot_put`] of the picture made from entry `from` while
    /// `k` still holds that very entry. `Key` has no file stamp: after `forget` and a fresh decode
    /// of the same key, the old entry's picture would win the hot set over the new one.
    fn hot_put_current(&mut self, k: Key, from: &Cached, img: Arc<Image>) {
        if self.map.get(&k).is_some_and(|e| e.img.same(from)) {
            self.hot_put(k, img);
        }
    }
    /// A recycled buffer of exactly `len` pixels, or an empty Vec.
    fn take_spare(&mut self, len: usize) -> Vec<Px> {
        match self.spare.iter().position(|b| b.len() == len) {
            Some(i) => self.spare.swap_remove(i),
            None => Vec::new(),
        }
    }
}

/// Cache counters (see [`MediaPool::stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Requests answered from the frame cache.
    pub hits: u64,
    /// Requests that had to decode (or wait for a read-ahead decode).
    pub misses: u64,
    /// Frames decoded ahead of sequential playback.
    pub prefetched: u64,
    /// Frames currently cached and their total size in bytes.
    pub frames: usize,
    pub bytes: usize,
    /// Movie and audio files opened (each path once, however many callers ask for it at once).
    pub opened: u64,
    /// Movie sources open now (see [`MediaPool::close_idle_movies`]).
    pub open_movies: usize,
    /// `bytes` counts compact entries (a movie frame as decoded, a still's 8- or
    /// 16-bit pixels); the hot set's pictures (at most `compact::HOT`) are outside the budget,
    /// like the recycled buffers.
    pub hot_frames: usize,
    pub hot_bytes: usize,
    /// Cache hits that made their picture again from a compact entry, and the
    /// microseconds that took (summed across threads).
    pub converted: u64,
    pub convert_us: u64,
    /// The decoded animations' bytes (GIF / WebP, in the budget now: the
    /// frames get what they leave).
    pub anim_bytes: usize,
}

#[derive(Default)]
struct CacheState {
    lru: Lru,
    /// Frames being decoded right now (requests for them wait instead of decoding again), with
    /// the [`CacheState::generation`] each decode started in: a request doesn't join one whose
    /// file was forgotten since (see [`CacheState::flying`]).
    inflight: HashMap<Key, u64>,
    /// Counts `forget` calls (an epoch requests and decodes start in; see [`CacheState::stale`]).
    generation: u64,
    /// The generation each path was last forgotten at (at most [`MAX_FORGOTTEN`] paths): a
    /// request or decode of that path that started before it is stale (the file may have changed
    /// meanwhile), one of another path is not.
    forgotten: HashMap<Arc<str>, u64>,
    /// Requests and decodes that started before this generation are stale whatever their path
    /// (set when `forgotten` is cleared to keep it bounded, and by Purge).
    stale_before: u64,
    /// Last frame index requested per movie (sequential-playback detection).
    last: HashMap<Arc<str>, i64>,
    /// Of `inflight`, the frames a decode-ahead thread is decoding (a render
    /// waits for those, see `Inner::frame_at`), and the cached ones it decoded not yet read.
    ahead: HashSet<Key>,
    ahead_done: HashSet<Key>,
    /// Movies whose frames can't be kept as 8-bit levels (more bits, or shown turned).
    wide: HashSet<Arc<str>>,
}

/// Tests: what [`Inner::gate`] calls before each decode.
#[cfg(test)]
type Gate = Arc<dyn Fn() -> Option<Result<Image>> + Send + Sync>;

/// At most this many forgotten paths are remembered ([`CacheState::forgotten`]); beyond that
/// everything that started before is treated as stale instead.
const MAX_FORGOTTEN: usize = 4096;

impl CacheState {
    /// Whether what was made of `path` by a request or decode that started at `generation` is
    /// stale: the path was forgotten since (forgetting one file left every other
    /// file's decodes uncached and unshared).
    fn stale(&self, path: &str, generation: u64) -> bool {
        generation < self.stale_before || self.forgotten.get(path).is_some_and(|&at| at > generation)
    }

    /// Note that `path` was forgotten.
    fn forgot(&mut self, path: &str) {
        self.generation = self.generation.saturating_add(1);
        if self.forgotten.len() >= MAX_FORGOTTEN {
            self.forgotten.clear();
            self.stale_before = self.generation;
        }
        self.forgotten.insert(path.into(), self.generation);
    }

    /// Note that every file was let go (Purge): whatever a request or decode
    /// that started before makes is stale, and none of them is joined.
    fn forgot_all(&mut self) {
        self.generation = self.generation.saturating_add(1);
        self.forgotten.clear();
        self.stale_before = self.generation;
    }

    /// Whether `key` is being decoded by a decode a request now may join: one that started
    /// after its file was last forgotten.
    fn flying(&self, key: &Key) -> bool {
        self.inflight.get(key).is_some_and(|&at| !self.stale(&key.path, at))
    }

    /// Mark `key` in flight from now; the generation its decode started in.
    fn take_off(&mut self, key: Key) -> u64 {
        let generation = self.generation;
        self.inflight.insert(key, generation);
        generation
    }

    /// The decode of `key` that started at `generation` ended: unmark it, unless a later decode
    /// (started after its file was forgotten) took its place.
    fn land(&mut self, key: &Key, generation: u64) -> bool {
        if self.inflight.get(key) == Some(&generation) {
            self.inflight.remove(key);
            return true;
        }
        false
    }
}

/// A movie/audio source by path ([`Opened`]), opened by the first caller while the others wait
/// for it (`None`: failed to open; not retried until `forget`), with the file's identity as
/// opened.
type SourceSlot = Arc<OnceLock<(Option<Opened>, ReadFile)>>;

/// An opened movie/audio source, the turn its picture is shown with and the order its decoded
/// audio channels arrive in.
#[derive(Clone)]
struct Opened {
    src: SharedSource,
    turn: Orientation,
    order: Order,
    /// The clockwise quarter turns FilmCraft's decoder already gives the frames
    /// ([`crate::probe::decoder_turns`]).
    decoded_turns: u8,
}

impl Opened {
    /// `src` with what its container says: `header` is an MP4/MOV's ftyp and moov (or the whole
    /// file), `file` the file for other containers' AAC configuration.
    fn new(src: SharedSource, header: Option<&[u8]>, file: Option<&dyn filmcraft_media::ByteReader>) -> Opened {
        let turn = header.map_or(Orientation::NoTransforms, crate::probe::video_turn);
        let decoded_turns = header.map_or(0, crate::probe::decoder_turns);
        Opened { order: channel_order(&src, header, file), src, turn, decoded_turns }
    }
}

/// The order `src`'s audio channels decode in; multichannel AAC's by its configuration, where
/// the container's header shows it ([`crate::aac::config`]).
fn channel_order(src: &SharedSource, header: Option<&[u8]>, file: Option<&dyn filmcraft_media::ByteReader>) -> Order {
    match src.info().audio() {
        Some(a) if a.codec.contains("AAC") && a.channels > 2 => crate::aac::config(header, file).map_or(Order::Aac, |asc| crate::downmix::aac_order(&asc)),
        _ => Order::Wav,
    }
}

/// An animated GIF by path, as [`SourceSlot`] (the error message when it failed to load).
type GifSlot = Arc<OnceLock<(std::result::Result<Arc<Anim>, String>, ReadFile)>>;

struct Inner {
    /// Opened movie/audio sources by path.
    sources: Mutex<HashMap<Arc<str>, SourceSlot>>,
    /// Files opened into `sources` (see [`PoolStats::opened`]).
    opened: AtomicU64,
    /// In-memory files registered with `add_bytes` (web builds, tests).
    files: Mutex<HashMap<String, Arc<[u8]>>>,
    /// Parsed 3D models by path (`None`: failed to load; not retried until `forget`), with the
    /// files read for them (the model's and the resources it names).
    models: Mutex<HashMap<String, (Option<Arc<effectcraft_model::Model>>, Arc<ReadFiles>)>>,
    /// Decoded animated GIFs and WebPs by path, loaded by the first caller while the others wait (an
    /// `Err` is not retried until `forget`).
    gifs: Mutex<HashMap<Arc<str>, GifSlot>>,
    cache: Mutex<CacheState>,
    done: Condvar,
    budget: AtomicU64,
    read_ahead: AtomicBool,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetched: AtomicU64,
    /// Microseconds spent in `decode`, summed across threads.
    decode_us: AtomicU64,
    /// Settings ▸ Disk ▸ Conformed Audio Folder: decoded audio tracks written once per file and
    /// rate, read back instead of decoding again (`None` = off).
    conform: Mutex<Option<std::path::PathBuf>>,
    /// Conformed files being written right now.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    conforming: Mutex<HashSet<std::path::PathBuf>>,
    /// Conformed files open for reading, with their length in sample frames (at most
    /// [`CONFORMED_OPEN`]). A conformed file's name changes with its source's size and
    /// modification time, so an open one never goes stale.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    conformed_files: Mutex<HashMap<std::path::PathBuf, ConformedFile>>,
    /// The open movie sources' last use (see [`MAX_OPEN_MOVIES`]).
    movies: Mutex<MovieUse>,
    /// Where each movie's decoder cursors are (see [`MAX_CURSORS`]).
    cursors: Mutex<HashMap<Arc<str>, Cursors>>,
    /// The turn each movie's picture is shown with, read once per file (its header is
    /// read again otherwise every time a movie or one of its decoder cursors opens).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    turns: Mutex<HashMap<Arc<str>, (Orientation, u8)>>, // And the decoder's turns
    /// Which of each movie's audio tracks have no samples (see
    /// [`Inner::raw_track`]), scanned once per file.
    track_empties: Mutex<HashMap<Arc<str>, Arc<[bool]>>>,
    /// Conformed files that failed to write (the source didn't decode) this session: their
    /// audio is read from the decoder instead of trying again on every read.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    conform_failed: Mutex<HashSet<std::path::PathBuf>>,
    /// Movies that failed to open or decode (path to a readable reason; see
    /// [`FootageSource::problem`]). The first failure of a file is logged, later ones are not.
    problems: Mutex<HashMap<Arc<str>, String>>,
    /// Movies whose frames come back full size when asked for a reduced size (the
    /// conversion takes only opaque 4:2:0): they are cached at full size only.
    unscaled: Mutex<HashSet<Arc<str>>>,
    /// When each decoded animation (`gifs`) was last used and its size; together
    /// they stay within the budget, and the frames get what they leave (`gif_bytes`).
    gif_use: Mutex<GifUse>,
    gif_bytes: AtomicU64,
    /// Movies being warmed up now ([`MediaPool::warm`]).
    warming: Mutex<HashSet<Arc<str>>>,
    /// The decode-ahead queues (one thread per movie) and their counters.
    ahead: decode_ahead::Ahead,
    /// Compact entries on (see [`MediaPool::set_compact_frames`]), and the hits
    /// converted from them.
    compact: AtomicBool,
    converted: AtomicU64,
    convert_us: AtomicU64,
    /// Tests: called before each decode; an answer stands in for the decode.
    #[cfg(test)]
    gate: Mutex<Option<Gate>>,
}

/// See [`Inner::gif_use`].
#[derive(Default)]
struct GifUse {
    clock: u64,
    held: HashMap<Arc<str>, (u64, usize)>,
}

/// A conformed-audio file open for reading and its length in sample frames.
type ConformedFile = (Arc<Mutex<std::fs::File>>, usize);

/// The most conformed files kept open (all are closed when more are needed).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const CONFORMED_OPEN: usize = 64;

/// Movie sources (each holds a decoder, its decoded GOP and, with hardware decoding, one
/// of the few NVDEC sessions) open at once before the least recently used start to close.
/// Sources never closed before: past eight movies everything decoded in software, and every
/// movie a session touched kept its decoder's frames.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const MAX_OPEN_MOVIES: usize = 8;
/// A movie source unused this long closes (it reopens on demand). Measured on the
/// pool's activity clock ([`MovieUse::clock`]): a pause doesn't age the movies a comp shows.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const MOVIE_IDLE: Duration = Duration::from_secs(10);
/// Past [`MAX_OPEN_MOVIES`], the least recently used close once unused this long (of
/// activity), not at once: a comp showing more movies than that at a time (or rendering a frame
/// every second or two) would reopen them, and decode from their last sync point, every frame.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const OVER_CAP_IDLE: Duration = Duration::from_secs(3);
/// The most one gap between two movie uses adds to the activity clock. Idleness was
/// wall time: after a pause of a few seconds, the next frame's first decode closed the other
/// movies on screen right before that frame asked for them, and with more than
/// [`MAX_OPEN_MOVIES`] on screen every scrub reopened them and decoded from their sync points.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const ACTIVE_GAP: Duration = Duration::from_millis(250);

/// When each open movie source was last used, on an activity clock that only runs while
/// movies are being used, and when idle ones were last looked for.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct MovieUse {
    last: HashMap<Arc<str>, Duration>,
    /// Time that passed while movies were used: each gap between two uses counts for at most
    /// [`ACTIVE_GAP`].
    clock: Duration,
    /// When the clock last moved.
    at: Option<Instant>,
    /// The clock at the last sweep.
    swept: Option<Duration>,
}

impl MovieUse {
    /// Move the activity clock to `now` and return it.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn tick(&mut self, now: Instant) -> Duration {
        let gap = self.at.map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
        self.clock += gap.min(ACTIVE_GAP);
        self.at = Some(now);
        self.clock
    }
}

/// Decoders open at once per movie file. Two clips of one take (a cut back to it, a
/// crossfade, a picture-in-picture) shared one decoder, so frames from the two places took turns
/// and each one decoded from its sync point. A second (and third) decoder opens when a place a
/// cursor left is asked for again soon after; each counts as an open movie
/// ([`MAX_OPEN_MOVIES`]).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const MAX_CURSORS: usize = 3;
/// A cursor serves requests from this far before its last frame…
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const CURSOR_BEHIND: Tick = Tick(TICKS_PER_SECOND / 2);
/// …to this far after it (decoding on is cheaper than seeking).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const CURSOR_AHEAD: Tick = Tick(2 * TICKS_PER_SECOND);
/// A place a cursor left that is asked for again within this long gets a cursor of its
/// own.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const CURSOR_RETURN: Duration = Duration::from_secs(1);

/// A movie's decoder cursors (the media time each last decoded, and when), and the
/// places they recently left.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct Cursors {
    at: Vec<(Tick, Instant)>,
    left: Vec<(Tick, Instant)>,
}

impl Cursors {
    /// The cursor to decode media time `t` with at `now`: the nearest one positioned for it; a
    /// new one when `t` is where a cursor just left (two clips taking turns); otherwise the
    /// least recently used moves there.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn pick(&mut self, t: Tick, now: Instant) -> usize {
        self.left.retain(|(_, w)| now.saturating_duration_since(*w) < CURSOR_RETURN);
        let near = |p: Tick| t.0 >= p.0.saturating_sub(CURSOR_BEHIND.0) && t.0 <= p.0.saturating_add(CURSOR_AHEAD.0);
        let nearest = self.at.iter().enumerate().filter(|(_, (p, _))| near(*p)).min_by_key(|(_, (p, _))| t.0.abs_diff(p.0)).map(|(i, _)| i);
        let i = match nearest {
            Some(i) => i,
            None if self.at.len() < MAX_CURSORS && (self.at.is_empty() || self.left.iter().any(|(p, _)| near(*p))) => {
                self.at.push((t, now));
                self.at.len() - 1
            }
            None => {
                let (i, from) = self.at.iter().enumerate().min_by_key(|(_, (_, used))| *used).map_or((0, t), |(i, (p, _))| (i, *p));
                if self.left.len() >= 8 {
                    self.left.remove(0);
                }
                self.left.push((from, now));
                i
            }
        };
        if let Some(c) = self.at.get_mut(i) {
            *c = (t, now);
        }
        i
    }
}

/// Whether `codec` decodes from sync points (decoder cursors help); intra-only codecs
/// (ProRes, DNx, Motion JPEG…) decode each frame on its own.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn seeks_from_sync_points(codec: &str) -> bool {
    ["H.264", "HEVC", "VP8", "VP9", "AV1", "MPEG"].iter().any(|c| codec.contains(c))
}

/// The source-cache key of decoder cursor `k` of movie `path` (cursor 0 is `path`
/// itself; `""`: the prefix of the others).
fn cursor_key(path: &str, k: &str) -> String {
    format!("{path}\u{1}video-cursor:{k}")
}

/// The movies of `last` (activity-clock times) to close at clock time `now`: those
/// unused for `idle`, and past the `max` most recently used, those unused for `over_cap`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn idle_movies(last: &HashMap<Arc<str>, Duration>, now: Duration, max: usize, idle: Duration, over_cap: Duration) -> Vec<Arc<str>> {
    let mut by_use: Vec<(&Arc<str>, Duration)> = last.iter().map(|(k, t)| (k, now.saturating_sub(*t))).collect();
    // Most recently used first.
    by_use.sort_by_key(|(_, age)| *age);
    by_use.into_iter().enumerate().filter(|(i, (_, age))| *age >= idle || (*i >= max && *age >= over_cap)).map(|(_, (k, _))| k.clone()).collect()
}

/// Decodes footage for the renderer: stills, image sequences and movies (FilmCraft codecs), plus
/// audio. Thread-safe and cheap to clone (clones share decoders and cache).
///
/// - One decoder per movie: FilmCraft's GOP cache keeps it positioned, so sequential frames
///   decode without re-seeking, and a seek decodes forward from the preceding sync sample.
/// - Converted frames live in an LRU cache bounded by a byte budget ([`DEFAULT_BUDGET`]).
/// - Sequential playback reads one frame ahead on a worker thread (native builds), so decoding
///   and conversion of the next frame overlap with the caller's use of the current one.
/// - Concurrent requests for the same frame decode it once.
#[derive(Clone)]
pub struct MediaPool {
    inner: Arc<Inner>,
}

impl Default for MediaPool {
    fn default() -> Self {
        Self::new()
    }
}

/// Where a frame comes from.
struct Loc {
    key: Key,
    /// Media time for movies (`None`: an image file, `key.path`).
    media_t: Option<Tick>,
    /// How float values are encoded (also in `key.interp`).
    float: FloatCurve,
}

/// Removes an in-flight key and wakes waiters, also when decoding panics.
struct Inflight<'a> {
    inner: &'a Inner,
    key: Key,
    /// The generation it started in ([`CacheState::take_off`]).
    generation: u64,
}

impl Drop for Inflight<'_> {
    fn drop(&mut self) {
        let mut c = lock(&self.inner.cache);
        // (a later decode of the key, started after its file was forgotten, stays marked)
        if c.land(&self.key, self.generation) {
            c.ahead.remove(&self.key);
        }
        drop(c);
        self.inner.done.notify_all();
    }
}

/// Hollistic: the pool's decoded-frame budget when the decoders' own caches hold `decoders`
/// bytes of the `budget`: what they leave, at least a quarter of it. Pure.
fn decoded_frames_budget(budget: usize, decoders: usize) -> usize {
    budget.saturating_sub(decoders).max(budget / 4)
}

#[cfg(test)]
mod decoded_budget_tests {
    /// Hollistic: the decoders' caches (1 GB at 1080p after random seeks) come out of the
    /// footage budget, never below a quarter of it.
    #[test]
    fn the_decoders_caches_count_against_the_footage_budget() {
        let mb = |n: usize| n << 20;
        assert_eq!(super::decoded_frames_budget(mb(585), mb(200)), mb(385));
        assert_eq!(super::decoded_frames_budget(mb(585), mb(1023)), mb(585) / 4);
        assert_eq!(super::decoded_frames_budget(mb(585), 0), mb(585));
    }
}

/// Hollistic: the most recently made pool (the editor's), for the memory report.
static LATEST: Mutex<std::sync::Weak<Inner>> = Mutex::new(std::sync::Weak::new());

/// Hollistic: the memory the editor's footage pool and the decoders hold: its stats (cached and
/// hot frames), the decoders' own frame caches (bytes) and the live decoders. `None` before a pool
/// exists.
pub fn memory_report() -> Option<(PoolStats, usize, usize)> {
    let inner = lock(&LATEST).upgrade()?;
    Some((MediaPool { inner }.stats(), filmcraft_codecs::cached_bytes(), filmcraft_codecs::live_decoders()))
}

impl MediaPool {
    /// A pool with the [`DEFAULT_BUDGET`] frame cache.
    pub fn new() -> Self {
        Self::with_budget(DEFAULT_BUDGET)
    }

    /// A pool whose frame cache holds at most `bytes` of decoded frames.
    pub fn with_budget(bytes: usize) -> Self {
        let pool = Self::make(bytes);
        *lock(&LATEST) = Arc::downgrade(&pool.inner);
        effectcraft_render::set_memory_reporter(|| {
            memory_report().map(|(s, decoder_cache, live_decoders)| effectcraft_render::FootageMemory {
                cached: s.bytes,
                hot: s.hot_bytes,
                open_movies: s.open_movies,
                decoder_cache,
                live_decoders,
            })
        });
        pool
    }

    fn make(bytes: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                sources: Mutex::default(),
                files: Mutex::default(),
                models: Mutex::default(),
                gifs: Mutex::default(),
                cache: Mutex::default(),
                done: Condvar::new(),
                budget: AtomicU64::new(bytes as u64),
                read_ahead: AtomicBool::new(cfg!(not(target_arch = "wasm32"))),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                prefetched: AtomicU64::new(0),
                decode_us: AtomicU64::new(0),
                opened: AtomicU64::new(0),
                conform: Mutex::default(),
                conforming: Mutex::default(),
                conformed_files: Mutex::default(),
                movies: Mutex::default(),
                cursors: Mutex::default(),
                turns: Mutex::default(),
                track_empties: Mutex::default(),
                conform_failed: Mutex::default(),
                problems: Mutex::default(),
                unscaled: Mutex::default(),
                gif_use: Mutex::default(),
                gif_bytes: AtomicU64::new(0),
                warming: Mutex::default(),
                ahead: decode_ahead::Ahead::default(),
                compact: AtomicBool::new(std::env::var("EFFECTCRAFT_COMPACT_FRAMES").map_or(true, |v| v != "0")),
                converted: AtomicU64::new(0),
                convert_us: AtomicU64::new(0),
                #[cfg(test)]
                gate: Mutex::default(),
            }),
        }
    }

    pub fn budget(&self) -> usize {
        self.inner.budget()
    }

    /// Change the frame-cache budget (evicts immediately when shrinking).
    pub fn set_budget(&self, bytes: usize) {
        self.inner.budget.store(bytes as u64, Ordering::Relaxed);
        lock(&self.inner.cache).lru.evict(self.inner.frame_budget()); // What animations leave
    }

    /// Enable or disable reading one frame ahead during sequential playback (on by default on
    /// native builds; ignored on wasm32).
    pub fn set_read_ahead(&self, on: bool) {
        self.inner.read_ahead.store(on && cfg!(not(target_arch = "wasm32")), Ordering::Relaxed);
    }

    pub fn stats(&self) -> PoolStats {
        let i = &self.inner;
        let c = lock(&i.cache);
        PoolStats {
            hits: i.hits.load(Ordering::Relaxed),
            misses: i.misses.load(Ordering::Relaxed),
            prefetched: i.prefetched.load(Ordering::Relaxed),
            frames: c.lru.map.len(),
            bytes: c.lru.bytes,
            opened: i.opened.load(Ordering::Relaxed),
            open_movies: lock(&i.movies).last.len(),
            hot_frames: c.lru.hot.len(),
            hot_bytes: c.lru.hot.bytes(),
            converted: i.converted.load(Ordering::Relaxed),
            convert_us: i.convert_us.load(Ordering::Relaxed),
            anim_bytes: i.gif_bytes.load(Ordering::Relaxed) as usize,
        }
    }

    /// Keep movie frames as decoded and stills' 8- / 16-bit pixels in the frame
    /// cache, converting them again on a hit (on by default; `EFFECTCRAFT_COMPACT_FRAMES=0` turns
    /// it off): the same pixels, several times more frames in the budget. Off, frames are cached
    /// as pictures (frames already cached stay as they are).
    pub fn set_compact_frames(&self, on: bool) {
        self.inner.compact.store(on, Ordering::Relaxed);
    }

    /// Close the movie sources unused for `idle` (of decoding activity, see
    /// [`MOVIE_IDLE`]; `ZERO`: all of them): their decoders, decoded frames and hardware decode
    /// sessions (they reopen on demand). Returns how many closed. Movies also close on their
    /// own: after a few seconds unused while others decode, and the least recently used past
    /// [`MAX_OPEN_MOVIES`].
    pub fn close_idle_movies(&self, idle: Duration) -> usize {
        self.inner.close_movies(idle, idle)
    }

    /// Drop every cached frame (decoders stay open).
    pub fn clear_frames(&self) {
        let mut c = lock(&self.inner.cache);
        c.lru = Lru::default();
        c.last.clear();
        // (a decode in flight keeps nothing, and later requests don't join it)
        c.forgot_all();
        drop(c);
        // Decoded GIFs sit outside the frame budget; Purge frees them too.
        lock(&self.inner.gifs).clear();
        // And their share of the budget.
        *lock(&self.inner.gif_use) = GifUse::default();
        self.inner.gif_bytes.store(0, Ordering::Relaxed);
        crate::stream::drop_handed(None, false); // Expired probe hand-overs
    }

    /// Drop every cached frame and decoder.
    pub fn clear(&self) {
        self.clear_frames();
        lock(&self.inner.sources).clear();
        lock(&self.inner.movies).last.clear();
        lock(&self.inner.cursors).clear();
        lock(&self.inner.turns).clear();
        lock(&self.inner.track_empties).clear();
        lock(&self.inner.problems).clear();
        lock(&self.inner.unscaled).clear();
        crate::vfr::clear();
        crate::stream::drop_handed(None, true); // And every probe hand-over
    }

    /// Forget a file (after it changed on disk or its project closed, or to retry a file that
    /// failed to open). A decode of it in flight meanwhile keeps nothing, and later requests
    /// don't join it (see [`CacheState::stale`]).
    pub fn forget(&self, path: &str) {
        // With its other decoder cursors.
        let (tracks, cursors) = (track_key(path, ""), cursor_key(path, ""));
        let other = |k: &str| k != path && !k.starts_with(&tracks) && !k.starts_with(&cursors);
        lock(&self.inner.sources).retain(|k, _| other(k));
        lock(&self.inner.movies).last.retain(|k, _| other(k));
        lock(&self.inner.cursors).remove(path);
        lock(&self.inner.models).remove(path);
        // And close conformed files (reopened on demand).
        lock(&self.inner.conformed_files).clear();
        lock(&self.inner.turns).remove(path);
        lock(&self.inner.track_empties).remove(path);
        lock(&self.inner.gifs).remove(path);
        lock(&self.inner.problems).remove(path);
        // Its share of the budget (taken again on its next use), and whether it scales.
        {
            let mut u = lock(&self.inner.gif_use);
            if let Some((_, bytes)) = u.held.remove(path) {
                // (written under the `gif_use` lock, as `used_gif` does)
                let left = self.inner.gif_bytes.load(Ordering::Relaxed).saturating_sub(bytes as u64);
                self.inner.gif_bytes.store(left, Ordering::Relaxed);
            }
        }
        crate::vfr::forget(path);
        lock(&self.inner.unscaled).remove(path);
        let mut c = lock(&self.inner.cache);
        let keys: Vec<Key> = c.lru.map.keys().filter(|k| &*k.path == path).cloned().collect();
        for k in keys {
            c.lru.remove(&k);
        }
        c.last.remove(path);
        c.wide.remove(path);
        // (its decodes in flight keep nothing and aren't joined; other files' are)
        c.forgot(path);
        drop(c);
        crate::stream::drop_handed(Some(std::path::Path::new(path)), false); // Its probe hand-over, and expired ones
    }

    /// Provide the contents of `path` from memory (used instead of the file system; web builds).
    pub fn add_bytes(&self, path: &str, bytes: Arc<[u8]>) {
        lock(&self.inner.files).insert(path.to_string(), bytes);
        self.forget(path);
    }

    /// Decode (or fetch from cache) the frame of `footage` at source time `t`.
    pub fn frame_at(&self, footage: &Footage, t: Tick) -> Result<Arc<Image>> {
        Inner::frame_at(&self.inner, footage, t, true, 0, None, FloatCurve::Srgb)
    }

    /// [`MediaPool::frame_at`] at 1/2 (`level` 1) or 1/4 (`level` 2) of the footage's
    /// size per side, pixel for pixel `effectcraft_raster::resample` of the full frame to that
    /// size (Half / Quarter resolution decode and cache a quarter or a sixteenth of the pixels).
    /// Only movies whose decoded frames have the footage's size, divisible by 2^`level`, are
    /// reduced: other footage comes back at full size.
    pub fn frame_reduced(&self, footage: &Footage, t: Tick, level: u8) -> Result<Arc<Image>> {
        Inner::frame_at(&self.inner, footage, t, true, level, None, FloatCurve::Srgb)
    }

    /// [`FootageSource::frame8`]: `None` (the renderer then asks for the float frame) for
    /// anything but an 8-bit movie frame shown as decoded, and on errors.
    fn frame8_of(&self, footage: &Footage, t: Tick, float: FloatCurve) -> Option<Arc<Frame8>> {
        if footage.missing || footage.kind != FootageKind::Video || gif_anim::is_animated(footage) {
            return None;
        }
        if lock(&self.inner.cache).wide.contains(footage.path.as_str()) {
            return None;
        }
        match Inner::frame_px(&self.inner, footage, t, true, 0, None, float, true) {
            Ok(Pixels::Q8(f)) => Some(f),
            _ => None,
        }
    }

    /// [`FootageSource::frame`] / [`FootageSource::frame_at_size`]: `None` (logged) on errors.
    fn frame_sized(&self, _item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: FloatCurve) -> Option<Arc<Image>> {
        if footage.missing {
            return None;
        }
        match Inner::frame_at(&self.inner, footage, t, true, 0, size, float) {
            Ok(img) => Some(img),
            // nobody wants the frame any more (`cancellable`): not an error
            Err(MediaError::Cancelled) => None,
            // (a movie's failure is logged once per file, when it is recorded)
            Err(e) => {
                if lock(&self.inner.problems).get(footage.path.as_str()).is_none() {
                    log::warn!("media: frame of {} at {:?}: {e}", footage.path, t);
                }
                None
            }
        }
    }

    /// Settings ▸ Disk ▸ Conformed Audio Folder: write each footage file's decoded audio there
    /// once per sample rate (raw interleaved stereo `f32`) and read it back instead of decoding
    /// again. `None` turns it off.
    pub fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        *lock(&self.inner.conform) = folder;
        // Files of the previous folder close.
        lock(&self.inner.conformed_files).clear();
    }

    /// The conformed-audio file of `path` at `rate` (named by a hash of the path, size and
    /// modification time, so an edited file conforms again, and of `CONFORM_VERSION`). Notes
    /// `path` as read with that identity (see [`crate::reads`]): its samples come from it.
    pub fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        use std::hash::{Hash, Hasher};
        let folder = lock(&self.inner.conform).clone()?;
        let meta = std::fs::metadata(path).ok()?;
        reads::note(ReadFile::new(path, FileStamp::of_metadata(&meta)));
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (CONFORM_VERSION, path, meta.len(), meta.modified().ok()).hash(&mut h);
        Some(folder.join(format!("{:016x}_{rate}.ecaf", h.finish())))
    }

    /// Open a conformed file for reading and keep it open (each audio block of each clip
    /// opened, measured and closed it).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn open_conformed(&self, file: &std::path::Path) -> Option<ConformedFile> {
        let f = std::fs::File::open(file).ok()?;
        let len = usize::try_from(f.metadata().ok()?.len() / 8).ok()?;
        let open: ConformedFile = (Arc::new(Mutex::new(f)), len);
        let mut m = lock(&self.inner.conformed_files);
        if m.len() >= CONFORMED_OPEN {
            m.clear();
        }
        m.insert(file.to_path_buf(), open.clone());
        Some(open)
    }

    /// Samples from a conformed file (open, `len` sample frames long): `Some` when it
    /// covers the request.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn read_conformed((file, len): &ConformedFile, s0: usize, frames: usize) -> Option<Vec<f32>> {
        use std::io::{Read, Seek, SeekFrom};
        let len = *len;
        let mut out = vec![0.0f32; frames * 2];
        if s0 >= len {
            return Some(out);
        }
        let n = frames.min(len - s0);
        let mut bytes = vec![0u8; n * 8];
        {
            let mut f = lock(file);
            f.seek(SeekFrom::Start(s0 as u64 * 8)).ok()?;
            f.read_exact(&mut bytes).ok()?;
        }
        for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Some(out)
    }

    /// Conform `frames` sample frames of `footage`'s audio (track `track`) at `rate` into `file` on a worker
    /// thread (once).
    #[cfg(not(target_arch = "wasm32"))]
    fn conform(&self, footage: &Footage, track: u32, file: std::path::PathBuf, frames: usize, rate: u32) {
        if lock(&self.inner.conform_failed).contains(&file) || !lock(&self.inner.conforming).insert(file.clone()) {
            return;
        }
        let (pool, f) = (self.clone(), footage.clone());
        let spawned = std::thread::Builder::new().name("ec-conform-audio".into()).spawn(move || {
            let tmp = file.with_extension("tmp");
            let written = match file.parent().map(std::fs::create_dir_all) {
                Some(Ok(())) => pool.write_conformed(&f, track, &tmp, frames, rate).and_then(|()| std::fs::rename(&tmp, &file)),
                Some(Err(e)) => Err(e),
                None => Err(std::io::Error::other("no folder")),
            };
            // A failed decode leaves no file: one written silent would keep the footage silent
            // in every later session.
            if let Err(e) = written {
                let _ = std::fs::remove_file(&tmp);
                log::warn!("media: could not write conformed audio {} of {}: {e}", file.display(), f.path);
                lock(&pool.inner.conform_failed).insert(file.clone());
            }
            lock(&pool.inner.conforming).remove(&file);
        });
        if spawned.is_err() {
            lock(&self.inner.conforming).clear();
        }
    }

    /// Write `frames` sample frames of `footage`'s audio at `rate` to `path` (raw interleaved
    /// stereo `f32`) a chunk at a time: the whole track was held in memory before it was written.
    /// Fails when any chunk doesn't decode.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_conformed(&self, footage: &Footage, track: u32, path: &std::path::Path, frames: usize, rate: u32) -> std::io::Result<()> {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut at = 0usize;
        while at < frames {
            let n = (frames - at).min(1 << 16);
            for v in self.try_decode_audio(footage, track, sample_time(at, rate), n, rate).map_err(std::io::Error::other)? {
                out.write_all(&v.to_le_bytes())?;
            }
            at += n;
        }
        out.flush()
    }

    /// `frames` stereo sample frames of `footage`'s audio starting at source time `start`, at
    /// `rate` Hz, interleaved (L R L R …). Mono is duplicated to both channels; multichannel
    /// sources are downmixed to stereo ([`crate::downmix`]). Silence where there is no audio (or before the media starts).
    /// With a conformed audio folder, reads come from the conformed file once it is written.
    pub fn audio_samples(&self, footage: &Footage, start: Tick, frames: usize, rate: u32) -> Vec<f32> {
        self.audio_samples_track(footage, 0, start, frames, rate)
    }

    /// [`MediaPool::audio_samples`] of audio track `track` (0 = the file's first; Audio ▸ Audio
    /// Track). Other tracks decode through their own source and conform to their own file.
    pub fn audio_samples_track(&self, footage: &Footage, track: u32, start: Tick, frames: usize, rate: u32) -> Vec<f32> {
        // The fallible read below; here a failed decode is silence.
        self.audio_track_checked(footage, track, start, frames, rate).unwrap_or_else(|e| {
            log::warn!("media: audio of {}: {e}", footage.path);
            vec![0.0; frames * 2]
        })
    }

    /// [`MediaPool::audio_samples_track`], failing when the file's audio can't be
    /// opened or decoded (the [`FootageSource`] reads say `None` then, so an export can note it).
    fn audio_track_checked(&self, footage: &Footage, track: u32, start: Tick, frames: usize, rate: u32) -> std::result::Result<Vec<f32>, String> {
        if !footage.has_audio || footage.missing || rate == 0 || frames == 0 {
            return Ok(vec![0.0; frames * 2]);
        }
        let track = self.inner.raw_track(footage, track);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(conform) = conform_frames(footage, rate)
            && let Some(file) = self.conformed_path(&footage.path, rate).map(|f| if track == 0 { f } else { f.with_extension(format!("t{track}.ecaf")) })
        {
            let s0 = start.to_units_floor(rate as i64);
            // A file already open is read without checking it again.
            let open = lock(&self.inner.conformed_files).get(&file).cloned();
            if open.is_some() || (file.exists() && !lock(&self.inner.conforming).contains(&file)) {
                let skip = (-s0).max(0) as usize;
                if skip >= frames {
                    return Ok(vec![0.0; frames * 2]);
                }
                if let Some(open) = open.or_else(|| self.open_conformed(&file))
                    && let Some(v) = Self::read_conformed(&open, s0.max(0) as usize, frames - skip)
                {
                    let mut out = vec![0.0; skip * 2];
                    out.extend(v);
                    return Ok(out);
                }
            } else {
                self.conform(footage, track, file, conform, rate);
            }
        }
        self.try_decode_audio(footage, track, start, frames, rate)
    }

    /// [`MediaPool::audio_samples_track`] straight from the decoder, failing when the source can't
    /// be opened or read (`decode_audio`, which made a failure silence, is folded
    /// into [`MediaPool::audio_samples_track`]). The source is read at its own
    /// rate and resampled here (linear, by absolute sample position, so a range comes out the
    /// same however it is split into reads). FilmCraft's MP4 reader, asked for another rate,
    /// applied the edit list's priming offset twice and ramped the start of every read: AAC
    /// footage not at the mix rate stuttered in previews and exports.
    fn try_decode_audio(&self, footage: &Footage, track: u32, start: Tick, frames: usize, rate: u32) -> std::result::Result<Vec<f32>, String> {
        let path: Arc<str> = footage.path.as_str().into();
        let Opened { src, order, .. } = self.inner.track_opened(&path, track).ok_or("the file can't be opened")?;
        let s0 = start.to_units_floor(rate as i64);
        let native = src.info().audio().map_or(rate, |a| a.sample_rate);
        // The header's rate scales the samples read: 0xFFFFFFFF Hz made one conform chunk about
        // 47 GB. Real audio is 1–768 kHz.
        if native != 0 && !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&native) {
            return Err(format!("a sample rate of {native} Hz is outside {MIN_SAMPLE_RATE}–{MAX_SAMPLE_RATE} Hz"));
        }
        if native == 0 || rate == 0 || native == rate {
            return read_stereo(&src, &order, s0, frames, rate);
        }
        // Output sample `n` sits at source position n × native / rate.
        let (native_i, rate_i) = (i128::from(native), i128::from(rate));
        let first = (i128::from(s0) * native_i).div_euclid(rate_i);
        let last = ((i128::from(s0) + frames as i128) * native_i).div_euclid(rate_i) + 1;
        let (Ok(first64), Ok(count)) = (i64::try_from(first), usize::try_from(last - first + 1)) else { return Ok(vec![0.0; frames * 2]) };
        let buf = read_stereo(&src, &order, first64, count, native)?;
        let mut out = Vec::with_capacity(frames * 2);
        for k in 0..frames as i128 {
            let pos = (i128::from(s0) + k) * native_i;
            let i = usize::try_from(pos.div_euclid(rate_i) - first).unwrap_or(0) * 2;
            let f = (pos.rem_euclid(rate_i) as f64 / rate as f64) as f32;
            for c in 0..2 {
                let a = buf.get(i + c).copied().unwrap_or(0.0);
                let b = buf.get(i + 2 + c).copied().unwrap_or(a);
                out.push(a + (b - a) * f);
            }
        }
        Ok(out)
    }

    /// `seconds` of audio track `track` from source time `t` at the file's own
    /// rate, interleaved stereo, straight from the decoder: no conformed file is read or written
    /// (a read at the native rate through [`MediaPool::audio_samples_track`] would conform a
    /// second copy). `Ok(None)`: no audio (or no rate to read it at).
    pub fn audio_native(&self, footage: &Footage, track: u32, t: Tick, seconds: f64) -> std::result::Result<Option<(u32, Vec<f32>)>, String> {
        if !footage.has_audio || footage.missing || !seconds.is_finite() || seconds < 0.0 {
            return Ok(None);
        }
        let path: Arc<str> = footage.path.as_str().into();
        let track = self.inner.raw_track(footage, track);
        let Opened { src, order, .. } = self.inner.track_opened(&path, track).ok_or("the file can't be opened")?;
        let Some(native) = src.info().audio().map(|a| a.sample_rate).filter(|r| *r > 0) else { return Ok(None) };
        // upstream's guard here too: the frames read scale with the header's rate,
        // and 0xFFFFFFFF Hz asked for a 34 GB buffer for one second.
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&native) {
            return Err(format!("a sample rate of {native} Hz is outside {MIN_SAMPLE_RATE}–{MAX_SAMPLE_RATE} Hz"));
        }
        let frames = (seconds * f64::from(native)).round() as usize;
        read_stereo(&src, &order, t.to_units_floor(i64::from(native)), frames, native).map(|v| Some((native, v)))
    }

    /// A thumbnail of `footage` (its first frame) fitting in `max_side` × `max_side`, aspect kept.
    pub fn thumbnail(&self, footage: &Footage, max_side: u32) -> Result<Image> {
        let img = Inner::frame_at(&self.inner, footage, Tick::ZERO, false, 0, None, FloatCurve::Srgb)?;
        let (w, h) = (img.width.max(1), img.height.max(1));
        let s = (max_side.max(1) as f64 / w.max(h) as f64).min(1.0);
        if s >= 1.0 {
            return Ok((*img).clone());
        }
        let (tw, th) = (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1));
        Ok(effectcraft_raster::resample(&img, tw, th))
    }
}

impl Inner {
    fn budget(&self) -> usize {
        self.budget.load(Ordering::Relaxed) as usize
    }

    /// A 3D model file and its sibling resources (buffers, textures, MTL files), parsed once.
    fn model(&self, path: &str) -> Option<Arc<effectcraft_model::Model>> {
        let found = lock(&self.models).get(path).cloned();
        if let Some((m, files)) = found {
            reads::note_all(&files);
            return m;
        }
        let (loaded, files) = reads::captured(|| {
            self.read(path).map_err(|e| e.to_string()).and_then(|bytes| {
                // Files the model names are read only when local or on the model's own network share.
                let resolve = |uri: &str| -> Option<Vec<u8>> {
                    let p = craft_docpath::resolve_absolute(uri, Some(std::path::Path::new(path))).ok()?;
                    self.read(&p.to_string_lossy()).ok().map(|b| b.to_vec())
                };
                effectcraft_model::load(path, &bytes, &resolve).map_err(|e| e.to_string())
            })
        });
        let m = match loaded {
            Ok(m) => Some(Arc::new(m)),
            Err(e) => {
                log::warn!("media: cannot load model {path}: {e}");
                None
            }
        };
        let (m, files) = lock(&self.models).entry(path.to_string()).or_insert((m, Arc::new(files))).clone();
        reads::note_all(&files);
        m
    }

    /// The bytes of the file at `path`, noted as read (see [`crate::reads`]).
    fn read(&self, path: &str) -> Result<Arc<[u8]>> {
        let (bytes, file) = self.read_file(path);
        reads::note(file);
        bytes
    }

    /// The bytes of the file at `path` and its identity as read ([`FileStamp::Missing`] when it
    /// can't be read), not noted.
    fn read_file(&self, path: &str) -> (Result<Arc<[u8]>>, ReadFile) {
        let in_memory = lock(&self.files).get(path).cloned();
        if let Some(b) = in_memory {
            return (Ok(b), ReadFile::new(path, FileStamp::Virtual));
        }
        match crate::read_regular_file_stamped(std::path::Path::new(path)) {
            Ok((bytes, stamp)) => (Ok(bytes.into()), ReadFile::new(path, stamp)),
            Err(e) => (Err(MediaError::Io(format!("{path}: {e}"))), ReadFile::new(path, FileStamp::Missing)),
        }
    }

    /// [`Inner::opened`]'s source alone.
    #[allow(dead_code)] // The fork's audio reads go through `opened` (per track)
    fn source(&self, path: &Arc<str>) -> Option<SharedSource> {
        self.opened(path).map(|o| o.src)
    }

    /// The opened source of `path` ([`Inner::open_source`], [`Opened`]), noting the use of a
    /// movie (idle movies close, see [`MAX_OPEN_MOVIES`]).
    fn opened(&self, path: &Arc<str>) -> Option<Opened> {
        self.opened_as(path, path)
    }

    /// [`Inner::opened`] of `path` cached under `key` (a decoder cursor).
    fn opened_as(&self, key: &Arc<str>, path: &Arc<str>) -> Option<Opened> {
        let src = self.open_source(key, path);
        #[cfg(not(target_arch = "wasm32"))]
        if src.as_ref().is_some_and(|o| o.src.info().has_video()) {
            self.used_movie(key);
        }
        src
    }

    /// The source of movie `path` to decode media time `t` from: one of its decoder
    /// cursors ([`MAX_CURSORS`]) for codecs that decode from sync points.
    fn video_source(&self, path: &Arc<str>, t: Tick, codec: &str) -> Option<Opened> {
        if cfg!(target_arch = "wasm32") || !seeks_from_sync_points(codec) {
            return self.opened(path);
        }
        // A filmstrip thumbnail decodes on a decoder of its own.
        if let Some(key) = thumbs_warm::thumb_cursor(path) {
            return self.opened_as(&key, path);
        }
        let k = lock(&self.cursors).entry(path.clone()).or_default().pick(t, Instant::now());
        if k == 0 {
            return self.opened(path);
        }
        let key: Arc<str> = cursor_key(path, &k.to_string()).into();
        self.opened_as(&key, path)
    }

    /// The opened movie/audio source for `path` ([`Opened`]). The first caller opens it, outside
    /// the map's lock (reading and parsing a large file takes a moment; FLAC, MP3, Ogg and AIFF
    /// files are decoded whole); callers asking for the same file meanwhile wait for that instead
    /// of opening it again: a preview's frame workers, audio feeder, conform and waveform threads
    /// each decoded a long FLAC in full at once.
    /// Each call notes the file as read (see [`crate::reads`]), with its identity as opened.
    fn open_source(&self, key: &Arc<str>, path: &Arc<str>) -> Option<Opened> {
        let slot = lock(&self.sources).entry(key.clone()).or_default().clone();
        let (opened, file) = slot.get_or_init(|| self.open(path));
        reads::note(file.clone());
        opened.clone()
    }

    /// Open the movie/audio file at `path` (see [`Inner::open_source`]), with its identity as opened.
    fn open(&self, path: &Arc<str>) -> (Option<Opened>, ReadFile) {
        self.opened.fetch_add(1, Ordering::Relaxed);
        crate::raw_video::register(); // Uncompressed movies decode back
        // Files on disk are read in place (the index, then samples on demand) rather than
        // whole; in-memory files (`add_bytes`) and wasm32 builds open from bytes.
        let in_memory = lock(&self.files).contains_key(&**path);
        let file = std::path::Path::new(&**path);
        // The source the import's probe opened, when it is still fresh.
        let in_place =
            if in_memory { None } else { crate::stream::take_handed(file).map(|(src, stamp)| (Ok(src), stamp)).or_else(|| crate::stream::open_source(file)) };
        // The turn is read once per file (`turns`), not per cursor or reopen.
        let known = lock(&self.turns).get(path).copied();
        let in_place = in_place.map(|(src, stamp)| {
            let opened = src.map(|src| match known {
                // The turn is known: the header is read again only for a multichannel
                // AAC's channel order.
                Some((turn, decoded_turns)) if !src.info().audio().is_some_and(|a| a.codec.contains("AAC") && a.channels > 2) => {
                    Opened { order: channel_order(&src, None, None), src, turn, decoded_turns }
                }
                _ => {
                    let (header, reader) = (crate::stream::movie_header(file), crate::stream::file_reader(file));
                    let mut o = Opened::new(src, header.as_deref(), reader.as_deref());
                    (o.turn, o.decoded_turns) = known.unwrap_or((o.turn, o.decoded_turns));
                    o
                }
            });
            (opened, ReadFile::new(path.clone(), stamp))
        });
        let (opened, read) = in_place.unwrap_or_else(|| {
            let (bytes, read) = self.read_file(path);
            let opened = bytes.and_then(|bytes| {
                let name = std::path::Path::new(&**path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                crate::io_count::note(crate::io_count::Io::Index);
                let src = filmcraft_codecs::open_bytes(&name, bytes.clone()).map_err(MediaError::from)?;
                Ok(Opened::new(src, Some(&bytes), Some(&filmcraft_media::reader::MemReader(bytes.clone()))))
            });
            (opened, read)
        });
        if let Ok(o) = &opened {
            lock(&self.turns).insert(path.clone(), (o.turn, o.decoded_turns));
        }
        match opened {
            Ok(s) => (Some(s), read),
            Err(e) => {
                self.note_problem(path, "", &e);
                (None, read)
            }
        }
    }

    /// Note a use of movie source `path`; at most once a second, or when too many are
    /// open, close the idle ones.
    #[cfg(not(target_arch = "wasm32"))]
    fn used_movie(&self, path: &Arc<str>) {
        {
            let mut m = lock(&self.movies);
            let now = m.tick(Instant::now());
            m.last.insert(path.clone(), now);
            let due = m.swept.is_none_or(|t| now.saturating_sub(t) >= Duration::from_secs(1));
            if !due && m.last.len() <= MAX_OPEN_MOVIES {
                return;
            }
            m.swept = Some(now);
        }
        self.close_movies(MOVIE_IDLE, OVER_CAP_IDLE);
    }

    /// Close the movie sources unused for `idle`, or for `over_cap` past the
    /// [`MAX_OPEN_MOVIES`] most recently used. A caller decoding from one keeps it until it is
    /// done (the decoder closes when the last one lets go).
    #[cfg(not(target_arch = "wasm32"))]
    fn close_movies(&self, idle: Duration, over_cap: Duration) -> usize {
        let gone = {
            let mut m = lock(&self.movies);
            let now = m.clock;
            let gone = idle_movies(&m.last, now, MAX_OPEN_MOVIES, idle, over_cap);
            for k in &gone {
                m.last.remove(k);
            }
            gone
        };
        if gone.is_empty() {
            return 0;
        }
        let closed: Vec<SourceSlot> = {
            let mut s = lock(&self.sources);
            gone.iter().filter_map(|k| s.remove(k)).collect()
        };
        log::debug!("media: closed {} idle movie source(s)", gone.len());
        // The decoders (and their hardware sessions) are released here, outside the locks.
        drop(closed);
        gone.len()
    }

    #[cfg(target_arch = "wasm32")]
    fn close_movies(&self, _idle: Duration, _over_cap: Duration) -> usize {
        0
    }

    /// The file at `path` read on demand (or its in-memory copy), for a track source.
    fn track_reader(&self, path: &str) -> std::io::Result<filmcraft_media::SharedReader> {
        match lock(&self.files).get(path).cloned() {
            Some(b) => Ok(Arc::new(filmcraft_media::reader::MemReader(b))),
            None => crate::audio_tracks::FileReader::open(path).map(|r| Arc::new(r) as filmcraft_media::SharedReader),
        }
    }

    /// Audio track `track` of `footage` as its saved track list counts it,
    /// as an index among all of the file's audio tracks ([`crate::audio_tracks::raw_index`]): what
    /// track sources and conformed files are keyed by, so a project saved before tracks without
    /// samples were left out plays (and reads the conformed files of) what it did.
    fn raw_track(&self, footage: &Footage, track: u32) -> u32 {
        if track == 0 {
            return 0;
        }
        let path: Arc<str> = footage.path.as_str().into();
        let cached = lock(&self.track_empties).get(&path).cloned();
        let empty = cached.unwrap_or_else(|| {
            let e: Arc<[bool]> = self.track_reader(&path).map(|r| crate::audio_tracks::empties(&*r)).unwrap_or_default().into();
            lock(&self.track_empties).insert(path, e.clone());
            e
        });
        crate::audio_tracks::raw_index(&empty, footage.audio_tracks.len(), track)
    }

    /// The source playing audio track `track` of `path` (track 0: [`Inner::source`]). Read on
    /// demand from the file (or the in-memory copy), cached like the main source ([`Opened`]: with
    /// the order its channels decode in).
    fn track_opened(&self, path: &Arc<str>, track: u32) -> Option<Opened> {
        if track == 0 {
            return self.opened(path);
        }
        let key: Arc<str> = track_key(path, &track.to_string()).into();
        // Opened once, outside the map's lock, as [`Inner::source`].
        let slot = lock(&self.sources).entry(key).or_default().clone();
        let (opened, file) = slot.get_or_init(|| {
            // Noted as read like the main source ([`Inner::open_source`]).
            let in_memory = lock(&self.files).contains_key(&**path);
            let stamp = if in_memory { FileStamp::Virtual } else { FileStamp::native(path).unwrap_or(FileStamp::Missing) };
            let file = ReadFile::new(path.clone(), stamp);
            let name = std::path::Path::new(&**path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let opened =
                self.track_reader(path).map_err(|e| MediaError::Io(format!("{path}: {e}"))).and_then(|r| crate::audio_tracks::open_track(&name, r, track));
            match opened {
                // (a track's picture isn't shown: no turn; a multichannel AAC track without its
                // configuration decodes in AAC's default order)
                Ok(src) => (Some(Opened { order: channel_order(&src, None, None), src, turn: Orientation::NoTransforms, decoded_turns: 0 }), file),
                Err(e) => {
                    log::warn!("media: cannot open audio track {} of {path}: {e}", track.saturating_add(1));
                    (None, file)
                }
            }
        });
        reads::note(file.clone());
        opened.clone()
    }
    /// Remember why the movie at `path` cannot be shown (`codec` is the footage's, when known)
    /// and log it the first time. I/O errors (missing or unreadable file) are not decoder
    /// problems and are left to the missing-footage handling.
    fn note_problem(&self, path: &Arc<str>, codec: &str, e: &MediaError) {
        // A decode called off for a newer frame says nothing about the file either.
        if matches!(e, MediaError::Io(_) | MediaError::Cancelled) {
            return;
        }
        let reason = describe_problem(codec, e);
        if lock(&self.problems).insert(path.clone(), reason.clone()).is_none() {
            log::warn!("media: {path}: {reason}");
        }
    }

    /// The decoded frames of the animated GIF or WebP at `path`. The first caller decodes it, outside the
    /// map's lock; callers asking for the same file meanwhile wait for that.
    fn gif(&self, path: &Arc<str>) -> Result<Arc<Anim>> {
        let slot = lock(&self.gifs).entry(path.clone()).or_default().clone();
        let (loaded, file) = slot.get_or_init(|| {
            let (bytes, file) = self.read_file(path);
            let loaded = bytes.and_then(|bytes| Anim::load(&bytes)).map(Arc::new).map_err(|e| {
                log::warn!("media: cannot decode {path}: {e}");
                e.to_string()
            });
            (loaded, file)
        });
        reads::note(file.clone());
        let anim = loaded.clone().map_err(|e| MediaError::Decode(format!("{path}: {e}")))?;
        // Animations count in the budget.
        self.used_gif(path, anim.bytes());
        Ok(anim)
    }

    /// The frame index (in the footage's interpreted rate) shown at source time `t`, after
    /// looping (`loop_count`) and clamping to the footage's frames; `n` = frames per loop.
    fn frame_index(rate: FrameRate, t: Tick, n: i64, loops: u32) -> i64 {
        let n = n.max(1);
        let total = n.saturating_mul(loops.max(1) as i64);
        rate.frame_at(t).clamp(0, total - 1) % n
    }

    /// Number of frames in `d` at `rate` (rounded); 0 when `rate.den` is 0, a guard for footage that
    /// did not go through project limits.
    fn frame_count(rate: FrameRate, d: Tick) -> i64 {
        let den = TICKS_PER_SECOND as i128 * rate.den as i128;
        if den == 0 {
            return 0;
        }
        ((d.0 as i128 * rate.num as i128 + den / 2) / den) as i64
    }

    /// Where the frame of `footage` at `t` comes from (file, frame or media time) and its cache
    /// key, at the footage's own size.
    fn locate(footage: &Footage, t: Tick, float: FloatCurve) -> Loc {
        let alpha = match footage.alpha {
            AlphaMode::Straight => 0,
            AlphaMode::Premultiplied => 1,
            AlphaMode::Ignore => 2,
        };
        let float = AlphaOp::of(footage, float).float_curve();
        let interp = alpha
            | (match float {
                FloatCurve::Srgb => 0,
                FloatCurve::Linear => 1,
                FloatCurve::Gamma24 => 2,
            } << 2)
            | (u8::from(footage.placed_page) << 4);
        // A movie item saved sideways and one imported upright show the same file
        // differently (see `Inner::decode`): bit 5 (upstream's placed page is bit 4).
        let interp = interp | (u8::from(footage.kind == FootageKind::Video && footage.width > footage.height) << 5);
        let matte = if footage.alpha == AlphaMode::Premultiplied { footage.premul_color.map(f32::to_bits) } else { [0; 3] };
        let key = |path: &str, frame| Key { path: path.into(), frame, interp, matte, level: 0, size: (0, 0), nominal: (0, 0), q8: false };
        match footage.kind {
            FootageKind::Sequence if !footage.sequence.is_empty() => {
                let i = Self::frame_index(footage.frame_rate, t, footage.sequence_frames(), footage.loop_count);
                match footage.sequence_file_held(i) {
                    Some(path) => Loc { key: key(path, 0), media_t: None, float },
                    // No file at or before the frame: colour bars.
                    None => Loc { key: key(PLACEHOLDER, ((footage.width as i64) << 32) | footage.height as i64), media_t: None, float },
                }
            }
            // A layer of a layered still is keyed by its layer index and size mode (smart objects
            // by their embedded file; PDF pages by their number). The layer's name counts too: a
            // Photoshop layer is found by name once the file's layers moved, so two items
            // with one stored index can show different layers.
            FootageKind::Still if footage.layer.is_some() || footage.page != 0 => {
                let l = footage.layer.as_ref().map_or(0, |l| {
                    let name = l.name.bytes().fold(0x811c_9dc5u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
                    (1 + l.index as i64 * 2 + l.layer_size as i64 + if l.embedded.is_some() { 1 << 40 } else { 0 }).wrapping_add(i64::from(name & 0xffff) << 24)
                }) + ((footage.page as i64) << 42);
                Loc { key: key(&footage.path, l), media_t: None, float }
            }
            FootageKind::Still | FootageKind::Sequence | FootageKind::Model | FootageKind::Data => Loc { key: key(&footage.path, 0), media_t: None, float },
            FootageKind::Video | FootageKind::Audio => {
                if let Some((i, mt)) = crate::vfr::locate(footage, t) {
                    return Loc { key: Key { interp: interp | 1 << 6, ..key(&footage.path, i) }, media_t: Some(mt), float }; // Hollistic: variable frame rate (bit 6: frame `i` by real time, cached apart from a conformed rate's frame `i`)
                }
                let rate = footage.frame_rate;
                let n = Self::frame_count(rate, footage.duration);
                let i = Self::frame_index(rate, t, n, footage.loop_count);
                // A quarter into the frame in the file's own timing: FilmCraft rounds a request to
                // the track's nearest timestamp unit (halves up), so the middle of a frame would
                // land on the next one when the timescale is the frame rate; a quarter still
                // tolerates timestamps rounded either way.
                let native = footage.native_rate.unwrap_or(rate);
                let mt = native.tick_of(i) + Tick(native.frame_duration().0 / 4);
                Loc { key: key(&footage.path, i), media_t: Some(mt), float }
            }
        }
    }

    /// The frame of `footage` at `t`, resampled to `size` (see [`FootageSource::frame_at_size`]):
    /// a movie's made at that size directly, a still's resampled once and kept at that size.
    /// Or a movie decoded reduced by 2^`level` per side ([`MediaPool::frame_reduced`];
    /// `level` wins over `size`).
    fn frame_at(self: &Arc<Self>, footage: &Footage, t: Tick, playback: bool, level: u8, size: Option<(u32, u32)>, float: FloatCurve) -> Result<Arc<Image>> {
        match Self::frame_px(self, footage, t, playback, level, size, float, false)? {
            Pixels::F32(img) => Ok(img),
            // (a float request's key never holds 8-bit levels)
            Pixels::Q8(_) => Err(MediaError::Decode(format!("{}: 8-bit frame for a float request", footage.path))),
        }
    }

    /// [`Self::frame_at`], kept as 8-bit levels when `q8` is set and the frame has 8 bits (a
    /// float frame under the float key otherwise, and the movie is remembered as `wide`).
    #[allow(clippy::too_many_arguments)]
    fn frame_px(
        self: &Arc<Self>,
        footage: &Footage,
        t: Tick,
        playback: bool,
        level: u8,
        size: Option<(u32, u32)>,
        float: FloatCurve,
        q8: bool,
    ) -> Result<Pixels> {
        if !footage.has_video {
            return Err(MediaError::Unsupported(format!("{}: no video", footage.path)));
        }
        let mut loc = Self::locate(footage, t, float);
        loc.key.q8 = q8;
        let movie = loc.media_t.is_some();
        // Reduced decoding (movies only; sides divisible by 2^level).
        let n = 1u32.checked_shl(u32::from(level)).unwrap_or(0);
        let level = if movie && matches!(level, 1 | 2) && n > 0 && footage.width.is_multiple_of(n) && footage.height.is_multiple_of(n) { level } else { 0 };
        loc.key.level = level;
        // A still asked for at its own size is the unsized frame (one decode, one entry).
        if level == 0
            && let Some(size) = size.filter(|s| movie || *s != (footage.width, footage.height))
            // A movie only at a size its frame can be made at (else it is cached twice).
            && (!movie || self.may_scale(footage, &loc.key.path, size))
        {
            loc.key.size = size;
            if !movie {
                loc.key.nominal = (footage.width, footage.height);
            }
        }
        // A placed PDF / Illustrator page is drawn to fill the footage's size (`layered::decode`,
        // #3099): two items of one file stored at different sizes have different pixels.
        if footage.placed_page && !movie {
            loc.key.nominal = (footage.width, footage.height);
        }
        let mut c = lock(&self.cache);
        // A movie without 8-bit frames (10-bit HEVC) is kept under the float key
        // (below), which the render reads next (`frame8_of` declines a `wide` movie): ask for
        // that key. A decode-ahead thread asked for the 8-bit key found nothing under it, so it
        // decoded a frame again for every output frame that showed it (twice to four times).
        if loc.key.q8 && c.wide.contains(&loc.key.path) {
            loc.key.q8 = false;
        }
        // A decode-ahead thread leaves frames cached or being decoded alone.
        if decode_ahead::on_side_thread() && (c.lru.map.contains_key(&loc.key) || c.flying(&loc.key)) {
            return Err(MediaError::Cancelled);
        }
        // How long a render waits for a frame a decode-ahead thread is decoding.
        let mut ahead_wait: Option<Instant> = None;
        // sequential playback of a movie: read the next frame ahead. not for callers on a
        // rayon pool (the viewer's frame workers, export batches): they render the next frames
        // in parallel themselves, and the one asking for the frame being read ahead can't wait
        // for it (see below), so that frame was decoded and converted twice.
        if playback && movie && rayon::current_thread_index().is_none() {
            let prev = c.last.insert(loc.key.path.clone(), loc.key.frame);
            if prev == Some(loc.key.frame - 1) && self.read_ahead.load(Ordering::Relaxed) {
                let mut next = Self::locate(footage, t + footage.frame_rate.frame_duration(), float);
                next.key.level = level;
                next.key.q8 = loc.key.q8;
                next.key.size = loc.key.size;
                if next.key != loc.key && !c.lru.map.contains_key(&next.key) && !c.flying(&next.key) {
                    // In flight before the thread starts, so a request meanwhile waits
                    // for it instead of decoding the frame too.
                    let key = next.key.clone();
                    let generation = c.take_off(key.clone());
                    if !self.prefetch(footage, next, generation) {
                        c.land(&key, generation);
                    }
                }
            }
        }
        // (Each exit notes the files the frame came from, see `crate::reads`; a cached frame
        // notes those it was decoded from, without touching them.)
        loop {
            if let Some((found, files)) = c.lru.get(&loc.key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                if c.ahead_done.remove(&loc.key) {
                    self.ahead.hit();
                }
                // A compact entry's picture: from the hot set, else made again
                // (outside the lock). 8-bit levels are kept as they are.
                let ready = match &found {
                    Cached::Q8(f) => Some(Pixels::Q8(f.clone())),
                    _ => found.image().cloned().or_else(|| c.lru.hot.get(&loc.key)).map(Pixels::F32),
                };
                drop(c);
                reads::note_all(&files);
                if let Some(px) = ready {
                    return Ok(px);
                }
                return Ok(Pixels::F32(self.picture(loc.key, &found)));
            }
            // (one started before the file was forgotten is left to its own requests)
            if !c.flying(&loc.key) {
                break;
            }
            // A decode-ahead thread (a plain thread, never waiting on this one) is
            // decoding it: wait for it, a rayon worker too, but only so long (its decode may
            // need the pool this worker belongs to); then decode a copy as below.
            if c.ahead.contains(&loc.key) {
                let until = *ahead_wait.get_or_insert_with(|| Instant::now() + decode_ahead::RENDER_WAIT);
                if let Some(left) = until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) {
                    c = self.done.wait_timeout(c, left).unwrap_or_else(|e| e.into_inner()).0;
                    continue;
                }
            }
            // Another thread (or the read-ahead) is decoding this frame. Never block a rayon
            // worker on that: while the decoder waits on its own parallel join, the worker can
            // steal this very job, and waiting here would then wait on a decode further down
            // its own stack (deadlock). Decode a private copy instead.
            if rayon::current_thread_index().is_some() {
                self.misses.fetch_add(1, Ordering::Relaxed);
                drop(c);
                // Not into a recycled buffer (this copy isn't cached, so the buffer
                // would not come back).
                let (img, files) = reads::captured(|| self.decode(&loc, footage, false));
                reads::note_all(&files);
                return img;
            }
            c = self.done.wait(c).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let generation = c.take_off(loc.key.clone());
        let side = decode_ahead::on_side_thread();
        if side {
            c.ahead.insert(loc.key.clone());
        }
        drop(c);
        let _guard = Inflight { inner: self, key: loc.key.clone(), generation };
        let mut kept = None;
        let (img, files) = reads::captured(|| self.decode_into(&loc, footage, true, &mut kept));
        reads::note_all(&files);
        let img = img?;
        // Under the key of the size it came back at; frames get the budget the
        // decoded animations leave.
        let mut key = match &img {
            Pixels::F32(pic) => self.cached_as(loc.key, pic),
            Pixels::Q8(_) => loc.key,
        };
        let mut c = lock(&self.cache);
        if key.q8 && matches!(img, Pixels::F32(_)) {
            // not 8-bit: kept as the float frame it is, which the renderer asks for next
            c.wide.insert(key.path.clone());
            key.q8 = false;
        }
        // A decode that started before its file was forgotten (it changed on disk, its project
        // closed, or Purge) keeps nothing: the request still gets its picture.
        if !c.stale(&key.path, generation) {
            if side {
                decode_ahead::note_done(&mut c.ahead_done, key.clone());
            }
            // Compact, its picture in the hot set; a decode-ahead thread's frame
            // stays a picture (the render it was decoded for reads it next).
            self.keep(&mut c.lru, key, kept.filter(|_| !side), &img, Arc::new(files));
        }
        drop(c);
        Ok(img)
    }

    /// Whether a frame of movie `path` can be made at `size` (see
    /// [`frame_to_image_scaled`]): at most half the footage's size, not an animation, and not a
    /// movie whose frames came back full size before.
    fn may_scale(&self, footage: &Footage, path: &Arc<str>, (w, h): (u32, u32)) -> bool {
        !gif_anim::is_animated(footage) && w.saturating_mul(2) <= footage.width && h.saturating_mul(2) <= footage.height && !lock(&self.unscaled).contains(path)
    }

    /// The cache key of `img` decoded for `key`: a frame asked for at a reduced
    /// size that came back full size is cached as the full frame, and its movie remembered.
    fn cached_as(&self, mut key: Key, img: &Image) -> Key {
        // (a still's reduced frame, `nominal` set, is kept as asked for: see `still_at_size`)
        if key.size != (0, 0) && key.nominal == (0, 0) && (img.width, img.height) != key.size {
            lock(&self.unscaled).insert(key.path.clone());
            key.size = (0, 0);
        }
        key
    }

    /// Cache a decode's frame as `key`: its compact entry `kept` (when on and
    /// smaller) with the picture in the hot set, else the picture.
    /// 8-bit levels are kept as they are (upstream's `Pixels::Q8`).
    fn keep(&self, lru: &mut Lru, key: Key, kept: Option<Cached>, img: &Pixels, files: Arc<ReadFiles>) {
        let img = match img {
            Pixels::Q8(f) => return lru.insert_cached(key, Cached::Q8(f.clone()), files, self.frame_budget()),
            Pixels::F32(img) => img,
        };
        let entry = Cached::entry(kept, img, self.compact.load(Ordering::Relaxed));
        let compact = entry.image().is_none();
        lru.insert_cached(key.clone(), entry, files, self.frame_budget());
        if compact && lru.map.contains_key(&key) {
            lru.hot_put(key, img.clone());
        }
    }

    /// The picture of compact entry `found` (cached as `key`), made again with the
    /// call its decode made, into a recycled buffer; kept in the hot set. Runs outside the cache
    /// lock and waits for nobody (a rayon worker may call it).
    fn picture(&self, key: Key, found: &Cached) -> Arc<Image> {
        let started = Instant::now();
        let buf = match found.buffer_len() {
            0 => Vec::new(),
            n => lock(&self.cache).lru.take_spare(n),
        };
        let img = found.picture(buf);
        self.converted.fetch_add(1, Ordering::Relaxed);
        self.convert_us.fetch_add(u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
        lock(&self.cache).lru.hot_put_current(key, found, img.clone());
        img
    }

    /// The frame cache's budget: what the decoded animations leave of the pool's.
    fn frame_budget(&self) -> usize {
        let left = self.budget().saturating_sub(self.gif_bytes.load(Ordering::Relaxed) as usize);
        // Hollistic: the decoders' own frame caches (filmcraft's, up to 384 MiB per cursor, outside
        // this pool) count against the same budget, down to a quarter of it for the frames.
        // (not in this crate's tests: other tests' decoders would move every test's budget)
        if cfg!(test) { left } else { decoded_frames_budget(left, filmcraft_codecs::cached_bytes()) }
    }

    /// Note a use of the decoded animation at `path` (`bytes` large). Past the
    /// budget the least recently used others are let go (they decode again when asked for), and
    /// the frame cache makes room for the rest.
    fn used_gif(&self, path: &Arc<str>, bytes: usize) {
        let mut u = lock(&self.gif_use);
        u.clock = u.clock.saturating_add(1);
        let now = u.clock;
        u.held.insert(path.clone(), (now, bytes));
        let budget = self.budget();
        let mut total = u.held.values().fold(0usize, |a, (_, b)| a.saturating_add(*b));
        let mut gone = Vec::new();
        while total > budget && u.held.len() > 1 {
            let Some(oldest) = u.held.iter().min_by_key(|(_, (t, _))| *t).map(|(p, _)| p.clone()) else { break };
            if let Some((_, b)) = u.held.remove(&oldest) {
                total = total.saturating_sub(b);
            }
            gone.push(oldest);
        }
        self.gif_bytes.store(total as u64, Ordering::Relaxed);
        drop(u);
        if !gone.is_empty() {
            let mut gifs = lock(&self.gifs);
            for p in &gone {
                gifs.remove(p);
            }
        }
        lock(&self.cache).lru.evict(self.frame_budget());
    }

    /// Decode `next` (already marked in flight, since `generation`) on a worker thread into the
    /// cache. `false`: no thread started.
    #[cfg(not(target_arch = "wasm32"))]
    fn prefetch(self: &Arc<Self>, footage: &Footage, next: Loc, generation: u64) -> bool {
        let (me, f) = (self.clone(), footage.clone());
        // A plain thread, not a rayon job: the decode below parallelises with rayon itself.
        let spawned = std::thread::Builder::new().name("ec-media-read-ahead".into()).spawn(move || {
            let _guard = Inflight { inner: &me, key: next.key.clone(), generation };
            let mut kept = None;
            let (img, files) = reads::captured(|| me.decode_into(&next, &f, true, &mut kept));
            if let Ok(img) = img {
                // See `Inner::cached_as`.
                let mut key = match &img {
                    Pixels::F32(pic) => me.cached_as(next.key.clone(), pic),
                    Pixels::Q8(_) => next.key.clone(),
                };
                let mut c = lock(&me.cache);
                if key.q8 && matches!(img, Pixels::F32(_)) {
                    c.wide.insert(key.path.clone());
                    key.q8 = false;
                }
                // Compact, its picture in the hot set (it is the next one shown);
                // nothing when its file was forgotten since it started.
                if !c.stale(&key.path, generation) {
                    me.keep(&mut c.lru, key, kept, &img, Arc::new(files));
                }
            }
        });
        if spawned.is_ok() {
            self.prefetched.fetch_add(1, Ordering::Relaxed);
        }
        spawned.is_ok()
    }

    #[cfg(target_arch = "wasm32")]
    fn prefetch(self: &Arc<Self>, _footage: &Footage, _next: Loc, _generation: u64) -> bool {
        false
    }

    /// A still (image file or sequence frame) at `loc.key.size` when one is set: resampled as the
    /// renderer would ([`FootageSource::frame_at_size`]), so the pool keeps the reduced frame and a
    /// reduced-resolution render neither decodes nor resamples a large still again for every frame
    /// (21120-px plates at Quarter). Like the renderer's `footage_buf`, an image decoded
    /// larger than the footage's nominal size (a smart object's pixels) is resampled too, and one
    /// decoded smaller is not (the renderer scales the layer instead).
    fn still_at_size(img: Image, loc: &Loc, footage: &Footage) -> Image {
        let (w, h) = loc.key.size;
        let smaller = img.width == 0 || footage.width as f64 / img.width as f64 > 1.0 + 1e-9;
        if w == 0 || h == 0 || smaller || (w, h) == (img.width, img.height) {
            return img;
        }
        effectcraft_raster::resample(&img, w, h)
    }

    /// The pixels at `loc`; `recycle`: into a buffer of an evicted frame.
    fn decode(&self, loc: &Loc, footage: &Footage, recycle: bool) -> Result<Pixels> {
        self.decode_into(loc, footage, recycle, &mut None)
    }

    /// [`Inner::decode`], setting `kept` to the compact entry the picture can be
    /// made again from (a movie frame as decoded, a still's 8- / 16-bit pixels), if any.
    fn decode_into(&self, loc: &Loc, footage: &Footage, recycle: bool, kept: &mut Option<Cached>) -> Result<Pixels> {
        // Decode time for the export timings (`decode_counters`).
        let _clock = DecodeClock(&self.decode_us, std::time::Instant::now());
        #[cfg(test)]
        if let Some(answer) = lock(&self.gate).clone().and_then(|g| g()) {
            return answer.map(|img| Pixels::F32(Arc::new(img)));
        }
        match loc.media_t {
            None => self.decode_still(loc, footage, kept).map(|img| Pixels::F32(Arc::new(Self::still_at_size(img, loc, footage)))),
            Some(_) => self.decode_media(loc, footage, recycle, kept),
        }
    }

    /// Decodes the still image at `loc` and applies the footage alpha and float handling.
    /// A placeholder path decodes to colour bars.
    fn decode_still(&self, loc: &Loc, footage: &Footage, kept: &mut Option<Cached>) -> Result<Image> {
        let op = AlphaOp::of(footage, loc.float);
        let path = &loc.key.path;
        if &**path == PLACEHOLDER {
            return Ok(colour_bars(footage.width, footage.height));
        }
        let (bytes, file) = self.read_file(path);
        reads::note(file);
        let bytes = bytes?;
        if let Some(img) = crate::dpx::decode(path, &bytes)? {
            return Ok(dynamic_to_image(&img, op));
        }
        if let Some(img) = crate::layered::decode(path, &bytes, footage, op)? {
            return Ok(img);
        }
        // (an OpenEXR compression the decoder lacks came out transparent or as a missing
        // channel error)
        if path.to_ascii_lowercase().ends_with(".exr")
            && let Some(why) = crate::exr_channels::unsupported_compression(&bytes)
        {
            return Err(MediaError::Decode(format!("{path}: {why}")));
        }
        match crate::probe::load_oriented(&bytes, crate::still_format(path, &bytes)) {
            Ok(img) => {
                let pic = dynamic_to_image(&img, op);
                // An image sequence's decoded pixels, converted again on a hit by
                // this same call (a still stays its picture, read by every frame of
                // its layers: as pixels it was converted again on most reads and uploaded again).
                // Not a frame resampled to a reduced size (`still_at_size`): its pixels are the
                // full frame's.
                if footage.kind == FootageKind::Sequence && loc.key.size == (0, 0) {
                    *kept = Cached::still(img, op, path);
                }
                Ok(pic)
            }
            // Over the size limit: the layered fallback would allocate its planes anyway.
            Err(e @ image::ImageError::Limits(_)) => Err(MediaError::Decode(format!("{path}: {e}"))),
            // A multi-layer OpenEXR file without an unnamed RGB layer: its colour layer.
            Err(e) => {
                crate::exr_channels::layered_picture(&bytes, op).map_err(|why| MediaError::Decode(format!("{path}: {}", why.unwrap_or_else(|| e.to_string()))))
            }
        }
    }

    fn decode_media(&self, loc: &Loc, footage: &Footage, recycle: bool, kept: &mut Option<Cached>) -> Result<Pixels> {
        let op = AlphaOp::of(footage, loc.float);
        let path = &loc.key.path;
        let f32 = |img| Pixels::F32(Arc::new(img));
        match loc.media_t {
            None => self.decode_still(loc, footage, kept).map(f32),
            Some(mt) if gif_anim::is_animated(footage) => {
                let anim = self.gif(path)?;
                let frame = anim.frame_at(Tick(mt.0)).ok_or_else(|| MediaError::Decode(format!("{path}: no frames")))?;
                Ok(f32(dynamic_to_image(frame, op)))
            }
            Some(mt) => {
                // One of the movie's decoder cursors (`video_source`).
                let Opened { src, turn, decoded_turns, .. } =
                    self.video_source(path, mt, &footage.codec).ok_or_else(|| MediaError::Io(format!("{path}: cannot open")))?;
                let vf = src
                    .video_frame(FrameRequest::full(filmcraft_time::Tick(mt.0)))
                    .map_err(MediaError::from)
                    .inspect_err(|e| self.note_problem(path, &footage.codec, e))?;
                // FilmCraft now turns a quarter-turn header's frames itself; footage
                // saved sideways (below) gets them back as stored.
                let vf = if decoded_turns % 2 == 1 && footage.width != footage.height && (vf.width, vf.height) == (footage.height, footage.width) {
                    Arc::new(vf.rotated(4 - decoded_turns))
                } else {
                    vf
                };
                // Footage saved with the file's own size, sideways (imported before
                // rotations were read), keeps showing it as imported, filling that size; Reload
                // Footage takes the turned size.
                let turn = if crate::probe::swaps_sides(turn) && footage.width != footage.height && (vf.width, vf.height) == (footage.width, footage.height) {
                    Orientation::NoTransforms
                } else {
                    turn
                };
                // A movie shown turned a quarter (a phone held upright): the footage's size and
                // the render's are the turned picture's, the decoded frame's are the file's.
                let side = |(w, h): (u32, u32)| if crate::probe::swaps_sides(turn) { (h, w) } else { (w, h) };
                let full = (vf.width, vf.height) == side((footage.width, footage.height));
                // Reduced (Half / Quarter) when the frame has the footage's size, pixel for
                // pixel the resampled full frame; the renderer tells the two apart by size.
                let level = loc.key.level;
                if level > 0 && full {
                    let (w, h) = (vf.width >> level, vf.height >> level);
                    let buf = if recycle { lock(&self.cache).lru.take_spare(w as usize * h as usize) } else { Vec::new() };
                    let reduced = crate::convert::frame_to_image_reduced(&vf, op, level, buf);
                    let img = reduced.unwrap_or_else(|| effectcraft_raster::resample(&frame_to_image_in(&vf, op, Vec::new()), w, h));
                    return Ok(f32(turned(img, turn)));
                }
                // A reduced-resolution render's frame, made at its size (a frame of the footage's
                // own size only, as the renderer resamples only those).
                let (w, h) = side(loc.key.size);
                if w > 0
                    && full
                    && let Some(img) = frame_to_image_scaled(&vf, w, h)
                {
                    return Ok(f32(turned(img, turn)));
                }
                // Hollistic: a decoded frame's picture needs memory: when it can't be had the frame
                // fails to decode instead of aborting the app (`vec!` aborts on failure).
                if !effectcraft_raster::can_reserve((vf.width as u64).saturating_mul(u64::from(vf.height)).saturating_mul(16)) {
                    return Err(MediaError::Decode(format!("{path}: not enough memory to decode this frame now")));
                }
                if loc.key.q8
                    && turn == Orientation::NoTransforms
                    && let Some(f) = frame_to_rgba8(&vf, op)
                {
                    return Ok(Pixels::Q8(Arc::new(f)));
                }
                let n = vf.width as usize * vf.height as usize;
                let buf = if recycle { lock(&self.cache).lru.take_spare(n) } else { Vec::new() };
                // Hollistic: the frame's buffer is allocated fallibly: out of memory, this frame
                // fails to decode (the render goes on without it) instead of aborting the app.
                let buf = if buf.len() == n { buf } else { fallible_frame(n, path)? };
                let pic = turned(frame_to_image_in(&vf, op, buf), turn);
                *kept = Some(Cached::planes(vf, op, turn)); // Converted again on a hit as here
                Ok(f32(pic))
            }
        }
    }
}

/// Hollistic: a frame buffer of `n` pixels, or a decode error naming `path` when the memory
/// can't be had ([`effectcraft_raster::try_filled`]).
fn fallible_frame(n: usize, path: &str) -> Result<Vec<effectcraft_raster::Px>> {
    effectcraft_raster::try_filled(n, [0.0; 4]).ok_or_else(|| MediaError::Decode(format!("{path}: not enough memory to decode this frame now")))
}

/// Adds the time from its start to its drop to a microsecond counter.
struct DecodeClock<'a>(&'a AtomicU64, std::time::Instant);

impl Drop for DecodeClock<'_> {
    fn drop(&mut self) {
        let us = u64::try_from(self.1.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.0.fetch_add(us, Ordering::Relaxed);
    }
}

impl FootageSource for MediaPool {
    // The export timings' decode counters.
    fn decode_counters(&self) -> Option<effectcraft_render::DecodeCounters> {
        let i = &self.inner;
        let (ahead, ahead_hits) = i.ahead.counters();
        Some(effectcraft_render::DecodeCounters {
            decoded: i.misses.load(Ordering::Relaxed).saturating_add(i.prefetched.load(Ordering::Relaxed)),
            opened: i.opened.load(Ordering::Relaxed),
            hardware: crate::hardware_frames(),
            seconds: i.decode_us.load(Ordering::Relaxed) as f64 / 1e6,
            ahead,
            ahead_hits,
        })
    }
    fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        MediaPool::set_conform_folder(self, folder);
    }
    // The disk budget pins the open project's conformed audio
    fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        MediaPool::conformed_path(self, path, rate)
    }
    // NVIDIA NVDEC; Hollistic: and Media Foundation (process-wide).
    fn set_hardware_decode(&self, mode: effectcraft_render::HardwareDecode) {
        crate::set_hardware_decoder(mode);
    }
    fn model(&self, _item: ItemId, footage: &Footage) -> Option<Arc<effectcraft_model::Model>> {
        if footage.missing || footage.kind != FootageKind::Model {
            return None;
        }
        self.inner.model(&footage.path)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.set_budget(bytes);
    }
    fn purge(&self) {
        self.clear_frames();
    }
    fn forget(&self, path: &str) {
        MediaPool::forget(self, path);
    }
    fn cache_budget(&self) -> Option<usize> {
        Some(self.budget())
    }
    /// A movie's decoder gives up on a seek (before it, and between samples while it decodes
    /// forward from the keyframe) once `cancel` is set: a scrub's superseded frames no longer
    /// hold the decoder the frame under the pointer waits for.
    fn cancellable(&self, cancel: &Arc<AtomicBool>, f: &mut dyn FnMut()) {
        filmcraft_media::cancel::with_cancel(cancel, f)
    }
    /// Every read of a file notes it (see [`crate::reads`]): a frame's image file or sequence
    /// frame, a movie, a model and the files it names, an EXR's channels, a movie's audio. A
    /// frame (or other entry) served from memory notes the files it was made of, as they were
    /// when read, without reading them again. A missing sequence frame (colour bars) reads none.
    fn recording(&self, reads: &ReadLog, f: &mut dyn FnMut()) {
        reads::recording(reads, f)
    }
    fn frame(&self, item: ItemId, footage: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.frame_sized(item, footage, t, None, FloatCurve::Srgb)
    }
    fn frame_at_size(&self, item: ItemId, footage: &Footage, t: Tick, width: u32, height: u32) -> Option<Arc<Image>> {
        self.frame_sized(item, footage, t, Some((width, height)), FloatCurve::Srgb)
    }
    fn frame_with(&self, item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: FloatCurve) -> Option<Arc<Image>> {
        self.frame_sized(item, footage, t, size, float)
    }
    fn frame8(&self, _item: ItemId, footage: &Footage, t: Tick, float: FloatCurve) -> Option<Arc<Frame8>> {
        self.frame8_of(footage, t, float)
    }

    fn problem(&self, footage: &Footage) -> Option<String> {
        if footage.missing || (footage.kind != FootageKind::Video && !effectcraft_render::is_vector_footage(footage)) {
            return None;
        }
        lock(&self.inner.problems).get(footage.path.as_str()).cloned()
    }

    // Half / Quarter decode reduced.
    fn frame_reduced(&self, _item: ItemId, footage: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        if footage.missing {
            return None;
        }
        match MediaPool::frame_reduced(self, footage, t, level) {
            Ok(img) => Some(img),
            Err(e) => {
                log::warn!("media: frame of {} at {:?}: {e}", footage.path, t);
                None
            }
        }
    }

    fn vector_frame(&self, _item: ItemId, footage: &Footage, scale: f64) -> Option<Arc<Image>> {
        if footage.missing || !effectcraft_render::is_vector_footage(footage) {
            return None;
        }
        let bytes = self.inner.read(&footage.path).ok()?;
        let path: Arc<str> = footage.path.as_str().into();
        match crate::layered::rasterize_vector(&footage.path, &bytes, footage, scale)? {
            Ok(img) => {
                lock(&self.inner.problems).remove(&path);
                Some(Arc::new(img))
            }
            // Refused by a render budget (a layer scaled too far): no frame, with the reason
            // reported through `problem` rather than showing a partial image as complete.
            Err(e) => {
                self.inner.note_problem(&path, "", &e);
                None
            }
        }
    }

    fn audio(&self, _item: ItemId, footage: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if !footage.has_audio || footage.missing {
            return None;
        }
        // `None` when the decode failed (the renderer plays silence; an export
        // notes it).
        self.audio_track_checked(footage, 0, t, frames, rate).map_err(|e| log::warn!("media: audio of {}: {e}", footage.path)).ok()
    }

    fn audio_track(&self, _item: ItemId, footage: &Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if !footage.has_audio || footage.missing {
            return None;
        }
        // as `audio`
        self.audio_track_checked(footage, track, t, frames, rate).map_err(|e| log::warn!("media: audio of {}: {e}", footage.path)).ok()
    }

    // Speech at the file's own rate, straight from the decoder: no conformed file.
    fn audio_native(&self, _item: ItemId, footage: &Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        MediaPool::audio_native(self, footage, track, t, seconds).map_err(|e| log::warn!("media: audio of {}: {e}", footage.path)).ok().flatten()
    }

    // Filmstrip thumbnails off the playback path, and warm-ups before a cut.
    fn thumbnail_at(&self, _item: ItemId, footage: &Footage, t: Tick, max_side: u32) -> Option<Arc<Image>> {
        if footage.missing {
            return None;
        }
        MediaPool::thumbnail_at(self, footage, t, max_side).map_err(|e| log::debug!("media: thumbnail of {} at {t:?}: {e}", footage.path)).ok()
    }

    fn warm(&self, _item: ItemId, footage: &Footage, t: Tick, level: u8, float: FloatCurve) -> bool {
        // (the warm-up's thread runs on, detached) busy: the caller asks again.
        !matches!(self.start_warm(footage, t, level, float), thumbs_warm::Warm::Busy)
    }

    fn decode_ahead(&self, _item: ItemId, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: FloatCurve) {
        MediaPool::decode_ahead(self, footage, times, level, size, float);
    }
}

/// The source-cache key of audio track `track` of `path` (`""`: the prefix of all of them).
fn track_key(path: &str, track: &str) -> String {
    format!("{path}\u{1}audio-track:{track}")
}

/// `frames` stereo sample frames (interleaved) of `src` from sample `s0` at `rate` Hz, which
/// FilmCraft serves as decoded when it is the source's own rate. Mono is duplicated to both
/// channels, multichannel sources (channels in `order`) are downmixed ([`crate::downmix`]); silence before the start. An error where decoding fails.
fn read_stereo(src: &SharedSource, order: &Order, s0: i64, frames: usize, rate: u32) -> std::result::Result<Vec<f32>, String> {
    let mut out = vec![0.0; frames * 2];
    let skip = usize::try_from(s0.saturating_neg()).unwrap_or(0);
    if skip >= frames {
        return Ok(out);
    }
    let buf = src.audio(s0.max(0), frames - skip, rate).map_err(|e| e.to_string())?;
    let Some(dst) = skip.checked_mul(2).and_then(|i| out.get_mut(i..)) else { return Ok(out) };
    crate::downmix::downmix_into(&buf.channels, order, dst);
    Ok(out)
}

/// The one-line reason a movie shows no picture: its `codec` (the probe's, e.g. "H.264 (High
/// 4:2:2)") and what the decoder said, without the error wrappers it passed through.
fn describe_problem(codec: &str, e: &MediaError) -> String {
    let (detail, unsupported) = e.detail();
    let what = if codec.is_empty() { "This video" } else { codec };
    if unsupported { format!("{what} isn't supported by the built-in decoder: {detail}") } else { format!("{what} can't be decoded: {detail}") }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Seams for the crate's `tests/it/compact.rs` (not for the app).
#[doc(hidden)]
impl MediaPool {
    /// Open `path` as `src`, shown with `turn`, instead of reading a file.
    pub fn test_install_source(&self, path: &str, src: SharedSource, turn: Orientation) {
        let path: Arc<str> = path.into();
        lock(&self.inner.turns).insert(path.clone(), (turn, 0));
        let file = ReadFile::new(path.clone(), FileStamp::Virtual);
        lock(&self.inner.sources)
            .insert(path, Arc::new(OnceLock::from((Some(Opened { order: channel_order(&src, None, None), src, turn, decoded_turns: 0 }), file))));
    }
    /// Let the hot set's pictures go (the next hit converts its compact entry again).
    pub fn test_drop_hot(&self) {
        let mut c = lock(&self.inner.cache);
        c.lru.hot = compact::Hot::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Conforming a long file's audio reads every chunk at its own time: the sample index times
    /// ticks per second overflowed `i64` past 12:36 at 48 kHz, and later chunks came out silent.
    #[test]
    fn conform_chunks_keep_their_times_on_long_files() {
        for rate in [24_000u32, 44_100, 48_000, 96_000] {
            let mut last = Tick(-1);
            // Every chunk start of a 2-hour file.
            for at in (0..rate as usize * 7200).step_by(1 << 16) {
                let t = sample_time(at, rate);
                assert!(t > last, "{rate} Hz, frame {at}: {t:?} after {last:?}");
                assert!((t.seconds() - at as f64 / rate as f64).abs() < 1e-6, "{rate} Hz, frame {at}");
                last = t;
            }
        }
        assert!((sample_time(36_372_480, 48_000).seconds() - 757.76).abs() < 1e-9);
    }

    /// Footage whose header claims a month of audio isn't conformed: the conform thread
    /// allocated the whole conformed track up front (a terabyte here), and the failed allocation
    /// aborted the app. Its audio is read from the decoder instead (silence: this file doesn't
    /// decode).
    #[test]
    fn a_header_claiming_a_month_of_audio_is_not_conformed() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-conform-month");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("month.flac");
        std::fs::write(&path, b"fLaC, not really").unwrap();
        let footage = Footage {
            path: path.to_string_lossy().into(),
            kind: FootageKind::Audio,
            duration: Tick::from_seconds_f64(30.0 * 86_400.0),
            has_audio: true,
            ..Default::default()
        };
        assert_eq!(conform_frames(&footage, 48_000), None);
        assert_eq!(conform_frames(&Footage { duration: Tick::from_seconds_f64(60.0), ..footage.clone() }, 48_000), Some(2_880_000));
        let pool = MediaPool::new();
        let conformed = dir.join("conformed");
        pool.set_conform_folder(Some(conformed.clone()));
        let s = pool.audio_samples(&footage, Tick::from_seconds_f64(3600.0), 1024, 48_000);
        assert_eq!(s.len(), 2048);
        assert!(s.iter().all(|v| *v == 0.0));
        assert!(lock(&pool.inner.conforming).is_empty(), "no conform thread started");
        assert!(!conformed.exists(), "nothing was written");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A conformed file is opened once and kept open, not opened, measured and closed
    /// for every audio block; its samples read back as written.
    #[test]
    fn a_conformed_file_stays_open_across_blocks() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-conform-open");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");
        std::fs::write(&path, b"not decoded: the conformed file is read").unwrap();
        let footage = Footage {
            path: path.to_string_lossy().into(),
            kind: FootageKind::Audio,
            duration: Tick::from_seconds_f64(1.0),
            has_audio: true,
            ..Default::default()
        };
        let pool = MediaPool::new();
        pool.set_conform_folder(Some(dir.join("conformed")));
        let file = pool.conformed_path(&footage.path, 48_000).unwrap();
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let samples: Vec<f32> = (0..48_000 * 2).map(|i| i as f32 / 96_000.0).collect();
        std::fs::write(&file, samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for block in 0..4usize {
            let at = block * 1024;
            let s = pool.audio_samples(&footage, sample_time(at, 48_000), 1024, 48_000);
            assert_eq!(s, samples[at * 2..(at + 1024) * 2], "block {block}");
        }
        assert_eq!(lock(&pool.inner.conformed_files).len(), 1, "opened once");
        // Past the end: silence.
        assert!(pool.audio_samples(&footage, Tick::from_seconds_f64(2.0), 16, 48_000).iter().all(|v| *v == 0.0));
        pool.set_conform_folder(None);
        assert!(lock(&pool.inner.conformed_files).is_empty(), "closed with its folder");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Movies close after `idle`; past the `max` most recently used, after `over_cap`
    /// (a comp showing more movies at once keeps them while it plays).
    #[test]
    fn idle_movies_close_least_recently_used_first() {
        let now = Duration::from_secs(100);
        let ago = |s: f64| now - Duration::from_secs_f64(s);
        let last: HashMap<Arc<str>, Duration> =
            [("a", 0.0), ("b", 0.5), ("c", 2.0), ("d", 3.0), ("e", 12.0)].into_iter().map(|(k, s)| (Arc::from(k), ago(s))).collect();
        let close = |max| {
            let mut v: Vec<String> = idle_movies(&last, now, max, Duration::from_secs(10), Duration::from_secs(1)).iter().map(|k| k.to_string()).collect();
            v.sort();
            v
        };
        assert_eq!(close(8), ["e"], "only the one idle for 10 s");
        assert_eq!(close(2), ["c", "d", "e"], "past the 2 newest, those idle a second");
        assert_eq!(close(0), ["c", "d", "e"], "used within the last second: kept");
    }

    /// Idleness is measured while movies are used: a pause adds at most
    /// [`ACTIVE_GAP`] to the clock, so after it the movies on screen are as fresh as before
    /// (the first decode after a pause closed the others right before the frame needed them).
    #[test]
    fn a_pause_does_not_age_open_movies() {
        let t0 = Instant::now();
        let mut m = MovieUse::default();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        // Ten movies played for 2 s at 25 fps, a 40 ms frame each.
        for f in 0..50u64 {
            for k in 0..10u64 {
                let now = m.tick(at(f * 40 + k));
                m.last.insert(Arc::from(format!("m{k}")), now);
            }
        }
        let played = m.clock;
        assert!(played >= Duration::from_millis(1900) && played <= Duration::from_secs(2), "{played:?}");
        // A 30 s pause, then the first movie of the next frame.
        let now = m.tick(at(32_000));
        assert_eq!(now, played + ACTIVE_GAP, "the pause counts for one gap");
        m.last.insert(Arc::from("m0"), now);
        assert!(idle_movies(&m.last, now, 8, MOVIE_IDLE, OVER_CAP_IDLE).is_empty(), "nothing on screen closes");
        // Playing on with two of them only: the other eight age, the least recently used close
        // past the cap once unused for OVER_CAP_IDLE of activity, then all once idle.
        let mut ms = 32_000;
        let mut closed = Vec::new();
        while closed.is_empty() {
            ms += 40;
            for k in 0..2 {
                let now = m.tick(at(ms + k));
                m.last.insert(Arc::from(format!("m{k}")), now);
            }
            closed = idle_movies(&m.last, m.clock, 8, MOVIE_IDLE, OVER_CAP_IDLE);
        }
        closed.sort();
        assert_eq!(closed, [Arc::from("m2"), Arc::from("m3")], "the two least recently used, past the cap");
        let waited = m.clock - played;
        assert!(waited > OVER_CAP_IDLE - Duration::from_millis(50) && waited < OVER_CAP_IDLE + Duration::from_millis(100), "{waited:?}");
    }

    /// Two clips of one take taking turns get a decoder cursor each; one clip played or
    /// scrubbed keeps to one; at most [`MAX_CURSORS`].
    #[test]
    fn clips_of_one_take_get_a_cursor_each() {
        let t0 = Instant::now();
        let s = |x: f64| Tick::from_seconds_f64(x);
        let ms = |m: u64| t0 + Duration::from_millis(m);
        // One clip playing (frame workers ask a little out of order) and a jump: one cursor.
        let mut c = Cursors::default();
        for (i, x) in [0.0, 0.08, 0.04, 0.12, 0.16, 5.0, 5.04, 30.0].into_iter().enumerate() {
            assert_eq!(c.pick(s(x), ms(i as u64 * 40)), 0, "{x}");
        }
        assert_eq!(c.at.len(), 1);
        // A crossfade between 10 s and 50 s of the same file: the second frame of the first clip
        // opens a cursor, then each clip keeps its own.
        let mut c = Cursors::default();
        let mut got = Vec::new();
        for f in 0..6u64 {
            let x = f as f64 / 25.0;
            got.push(c.pick(s(10.0 + x), ms(f * 40)));
            got.push(c.pick(s(50.0 + x), ms(f * 40 + 1)));
        }
        assert_eq!(got, [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]);
        // A third place taking turns too: a third cursor, and no more.
        for f in 6..12u64 {
            let x = f as f64 / 25.0;
            for (k, base) in [10.0, 50.0, 90.0, 130.0].into_iter().enumerate() {
                c.pick(s(base + x), ms(f * 40 + k as u64));
            }
        }
        assert_eq!(c.at.len(), MAX_CURSORS);
        // A place left long ago isn't a return: the least recently used cursor moves.
        let mut c = Cursors::default();
        c.pick(s(10.0), ms(0));
        c.pick(s(50.0), ms(10));
        assert_eq!(c.pick(s(10.04), ms(5_000)), 0);
        assert_eq!(c.at.len(), 1);
    }

    /// Frame workers racing across a cut (the leader already in the second clip, a
    /// straggler still asking for the first clip's last frames, as an export under load does) get
    /// a third cursor: the cap, [`MAX_CURSORS`], bounds the decoders opened for one file, not two.
    /// Taken from a logged flake of `decode_ahead_decodes_each_frame_once_and_changes_no_byte`.
    #[test]
    fn workers_racing_across_a_cut_open_at_most_the_cap() {
        let t0 = Instant::now();
        let s = |x: f64| Tick::from_seconds_f64(x);
        let mut c = Cursors::default();
        let mut n = 0u64;
        let mut pick = |c: &mut Cursors, x: f64| {
            n += 1;
            c.pick(s(x), t0 + Duration::from_millis(n))
        };
        // The pack plays the first clip (media 0 to 2.05 s) on one cursor…
        for f in 0..21 {
            assert_eq!(pick(&mut c, 0.05 + f as f64 * 0.1), 0);
        }
        assert_eq!(c.at.len(), 1);
        // …a leader jumps into the second clip (4.25 s, 2.2 s on: too far to decode on)…
        assert_eq!(pick(&mut c, 4.25), 0);
        // …a worker behind it still wants the first clip's end: a cursor of its own…
        assert_eq!(pick(&mut c, 2.25), 1);
        // …the pack follows into the second clip, on that cursor…
        for f in 0..11 {
            assert_eq!(pick(&mut c, 2.35 + f as f64 * 0.1), 1);
        }
        // …and one more straggler from the first clip: the third, and the last, cursor.
        assert_eq!(pick(&mut c, 2.15), 2);
        for f in 0..8 {
            pick(&mut c, 4.35 + f as f64 * 0.1);
            pick(&mut c, 2.25 + f as f64 * 0.1);
        }
        assert_eq!(c.at.len(), MAX_CURSORS, "never more than the cap");
    }

    /// Speech read at the file's own rate (Auto Captions) comes straight from the
    /// decoder: the file's samples at 44.1 kHz from the time asked, and no conformed copy is
    /// written for that rate.
    #[test]
    fn native_rate_audio_reads_without_conforming() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-native-rate");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("speech.wav");
        let rate = 44_100u32;
        let x: Vec<i16> = (0..rate).map(|i| ((i as f32 * 0.05).sin() * 16_000.0) as i16).collect();
        let mut wav = Vec::new();
        let data = (x.len() * 2) as u32;
        wav.extend(b"RIFF");
        wav.extend((36 + data).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(rate.to_le_bytes());
        wav.extend((rate * 2).to_le_bytes());
        wav.extend(2u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend(data.to_le_bytes());
        for v in &x {
            wav.extend(v.to_le_bytes());
        }
        std::fs::write(&path, wav).unwrap();
        let footage = Footage {
            path: path.to_string_lossy().into(),
            kind: FootageKind::Audio,
            duration: Tick::from_seconds_f64(1.0),
            has_audio: true,
            ..Default::default()
        };
        let pool = MediaPool::new();
        let conformed = dir.join("conformed");
        pool.set_conform_folder(Some(conformed.clone()));
        let src: &dyn FootageSource = &pool;
        let (got_rate, v) = src.audio_native(ItemId(1), &footage, 0, Tick::from_seconds_f64(0.5), 0.25).expect("native audio");
        assert_eq!(got_rate, rate);
        assert_eq!(v.len(), 2 * rate as usize / 4);
        for (k, pair) in v.chunks(2).enumerate() {
            let want = f32::from(x[rate as usize / 2 + k]) / 32_768.0;
            assert!((pair[0] - want).abs() < 1e-4 && (pair[1] - want).abs() < 1e-4, "sample {k}: {pair:?} vs {want}");
        }
        assert!(lock(&pool.inner.conforming).is_empty(), "no conform thread started");
        assert!(!pool.conformed_path(&footage.path, rate).is_some_and(|f| f.exists()), "no conformed copy at the file's rate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Audio that fails to decode isn't conformed. A conformed file of silence was written
    /// instead, and as it is found by the file's path, size and date the footage stayed silent
    /// in every later session (a renamed copy played).
    #[test]
    fn audio_that_fails_to_decode_is_not_conformed() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-conform-fail");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("song.mp3");
        std::fs::write(&path, b"ID3, not really").unwrap();
        let footage = Footage {
            path: path.to_string_lossy().into(),
            kind: FootageKind::Audio,
            duration: Tick::from_seconds_f64(2.0),
            has_audio: true,
            ..Default::default()
        };
        let pool = MediaPool::new();
        let conformed = dir.join("conformed");
        pool.set_conform_folder(Some(conformed.clone()));
        let file = pool.conformed_path(&footage.path, 48_000).unwrap();
        assert!(pool.audio_samples(&footage, Tick::ZERO, 1024, 48_000).iter().all(|v| *v == 0.0));
        for _ in 0..500 {
            if lock(&pool.inner.conforming).is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(lock(&pool.inner.conforming).is_empty(), "the conform thread finished");
        assert!(!file.exists() && !file.with_extension("tmp").exists(), "no conformed file was left");
        assert!(lock(&pool.inner.conform_failed).contains(&file));
        // Later reads go to the decoder without trying again.
        pool.audio_samples(&footage, Tick::ZERO, 1024, 48_000);
        assert!(lock(&pool.inner.conforming).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Resampling footage audio divided by the requested mix
    // rate, so a rate of 0 panicked (division by zero); the read must come back instead.
    #[test]
    fn decoding_audio_at_a_zero_mix_rate_does_not_divide_by_zero() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-zero-rate");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // One second of a 440 Hz tone, 44.1 kHz mono 16-bit PCM: not the 48 kHz mix rate.
        let native = 44_100u32;
        let pcm: Vec<u8> =
            (0..native).flat_map(|n| (((n as f32 * 440.0 * std::f32::consts::TAU / native as f32).sin() * 8000.0) as i16).to_le_bytes()).collect();
        let mut wav = b"RIFF".to_vec();
        wav.extend((36 + pcm.len() as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend([1u16, 1].iter().flat_map(|v| v.to_le_bytes()));
        wav.extend(native.to_le_bytes());
        wav.extend((native * 2).to_le_bytes());
        wav.extend([2u16, 16].iter().flat_map(|v| v.to_le_bytes()));
        wav.extend(b"data");
        wav.extend((pcm.len() as u32).to_le_bytes());
        wav.extend(&pcm);
        let path = dir.join("tone.wav");
        std::fs::write(&path, &wav).unwrap();
        let footage = Footage {
            path: path.to_string_lossy().into(),
            kind: FootageKind::Audio,
            duration: Tick::from_seconds_f64(1.0),
            has_audio: true,
            ..Default::default()
        };
        let pool = MediaPool::new();
        // The file really is read, and resampled, at a normal rate...
        let tone = pool.try_decode_audio(&footage, 0, Tick::from_seconds_f64(0.1), 1024, 48_000).unwrap(); // Per track
        assert!(tone.iter().any(|v| v.abs() > 0.05), "the tone is audible at 48 kHz");
        // ...and a mix rate of 0 (which `audio_samples` itself turns away) returns a read of the
        // requested length instead of dividing by it.
        let degenerate = pool.try_decode_audio(&footage, 0, Tick::from_seconds_f64(0.1), 64, 0).unwrap();
        assert_eq!(degenerate.len(), 128);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_index_loops_and_clamps() {
        let r = FrameRate::FPS_30;
        assert_eq!(Inner::frame_index(r, r.tick_of(-3), 10, 1), 0);
        assert_eq!(Inner::frame_index(r, r.tick_of(4), 10, 1), 4);
        assert_eq!(Inner::frame_index(r, r.tick_of(25), 10, 1), 9);
        assert_eq!(Inner::frame_index(r, r.tick_of(25), 10, 3), 5);
        assert_eq!(Inner::frame_index(r, r.tick_of(45), 10, 3), 9);
        assert_eq!(Inner::frame_count(r, Tick(2 * TICKS_PER_SECOND)), 60);
    }

    /// Footage conformed to a lower rate (New Composition from Kept Frames' copy: 24 fps
    /// on twos interpreted at 12 fps) reads file frame `i` at the file's own time, `i` / 24 s:
    /// the renderer asks for frame `i` at the interpreted rate and the conform isn't applied twice.
    #[test]
    fn conformed_footage_reads_each_frame_at_its_file_time() {
        let native = FrameRate::FPS_24;
        let rate = FrameRate::new(12, 1);
        let f = Footage {
            path: "a.mov".into(),
            kind: FootageKind::Video,
            frame_rate: rate,
            native_rate: Some(native),
            duration: rate.tick_of(24),
            has_video: true,
            ..Default::default()
        };
        for i in [0, 1, 6, 23] {
            let loc = Inner::locate(&f, rate.tick_of(i), FloatCurve::Srgb);
            assert_eq!(loc.key.frame, i);
            assert_eq!(loc.media_t, Some(native.tick_of(i) + Tick(native.frame_duration().0 / 4)), "frame {i}"); // a quarter into the frame (upstream)
        }
        // The last frame holds.
        assert_eq!(Inner::locate(&f, rate.tick_of(30), FloatCurve::Srgb).key.frame, 23);
    }

    /// A picture made from a compact entry the key no longer holds (the
    /// file was forgotten and decoded again meanwhile) doesn't replace the new entry's picture in
    /// the hot set.
    #[test]
    fn a_stale_compact_picture_does_not_win_the_hot_set() {
        let pool = MediaPool::new();
        let k = Key { path: "hot.png".into(), frame: 0, interp: 0, matte: [0; 3], level: 0, q8: false, size: (0, 0), nominal: (0, 0) };
        let op = crate::convert::AlphaOp::of(&Footage::default(), FloatCurve::Srgb);
        let still = || crate::compact::Cached::still(image::DynamicImage::ImageRgba8(image::RgbaImage::new(2, 2)), op, "hot.png").unwrap();
        let old = {
            let mut c = lock(&pool.inner.cache);
            c.lru.insert_cached(k.clone(), still(), Arc::default(), usize::MAX);
            c.lru.get(&k).unwrap().0
        };
        // Forgotten and decoded again: a new entry and its picture.
        let new_pic = Arc::new(Image::new(2, 2));
        {
            let mut c = lock(&pool.inner.cache);
            c.lru.remove(&k);
            c.lru.insert_cached(k.clone(), still(), Arc::default(), usize::MAX);
            c.lru.hot_put(k.clone(), new_pic.clone());
        }
        let stale = pool.inner.picture(k.clone(), &old);
        let hot = lock(&pool.inner.cache).lru.hot.get(&k).unwrap();
        assert!(Arc::ptr_eq(&hot, &new_pic) && !Arc::ptr_eq(&hot, &stale), "the new entry's picture stays hot");
        // The entry it was made from still there: its picture goes in.
        let current = lock(&pool.inner.cache).lru.get(&k).unwrap().0;
        let pic = pool.inner.picture(k.clone(), &current);
        assert!(Arc::ptr_eq(&lock(&pool.inner.cache).lru.hot.get(&k).unwrap(), &pic));
    }

    #[test]
    fn frame_count_tolerates_zero_denominator() {
        let r = FrameRate { num: 30, den: 0 };
        assert_eq!(Inner::frame_count(r, Tick(2 * TICKS_PER_SECOND)), 0);
        assert_eq!(Inner::frame_index(r, Tick(0), 0, 1), 0);
    }

    #[test]
    fn lru_respects_budget_and_recycles() {
        let mut c = Lru::default();
        let img = || Pixels::F32(Arc::new(Image::new(16, 16))); // 4 KiB + overhead
        let k = |i| Key { path: "a".into(), frame: i, interp: 0, matte: [0; 3], level: 0, size: (0, 0), nominal: (0, 0), q8: false };
        let budget = 3 * (4096 + 64);
        for i in 0..10 {
            c.insert(k(i), img(), Arc::default(), budget);
        }
        assert_eq!(c.map.len(), 3);
        assert!(c.get(&k(9)).is_some() && c.get(&k(6)).is_none());
        // touching 7 makes 8 the oldest
        c.get(&k(7));
        c.insert(k(10), img(), Arc::default(), budget);
        assert!(c.get(&k(7)).is_some() && c.get(&k(8)).is_none());
        assert_eq!(c.spare.len(), MAX_SPARE);
        assert_eq!(c.take_spare(256).len(), 256);
        assert!(c.take_spare(17).is_empty());
    }

    /// A frame kept as 8-bit levels is its own entry beside the float one, counted at 4 bytes
    /// a pixel.
    #[test]
    fn lru_keeps_8_bit_frames_apart_at_a_quarter_of_the_bytes() {
        let mut c = Lru::default();
        let k = |q8| Key { path: "a".into(), frame: 0, interp: 0, matte: [0; 3], level: 0, size: (0, 0), nominal: (0, 0), q8 };
        c.insert(k(false), Pixels::F32(Arc::new(Image::new(16, 16))), Arc::default(), usize::MAX);
        c.insert(k(true), Pixels::Q8(Arc::new(Frame8 { width: 16, height: 16, rgba: vec![0; 16 * 16 * 4] })), Arc::default(), usize::MAX);
        assert!(matches!(c.get(&k(false)), Some((Cached::Image(_), _))) && matches!(c.get(&k(true)), Some((Cached::Q8(_), _))));
        assert_eq!(c.bytes, (16 * 16 * 16 + 64) + (16 * 16 * 4 + 64));
    }

    /// An OpenEXR file with HTJ2K compression (which the decoder lacks) says so on import
    /// and when its frame is read, instead of "no non-deep rgb channels" or a transparent frame.
    #[test]
    fn htj2k_exr_is_reported_as_unsupported() {
        use exr::prelude::*;
        let channels =
            AnyChannels::sort(vec![AnyChannel::new("R", FlatSamples::F32(vec![0.5; 4])), AnyChannel::new("G", FlatSamples::F32(vec![0.5; 4]))].into());
        let image = exr::image::Image::from_layer(Layer::new((2, 2), LayerAttributes::default(), Encoding::UNCOMPRESSED, channels));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let mut bytes = bytes.into_inner();
        assert_eq!(crate::exr_channels::unsupported_compression(&bytes), None);
        // The header's compression attribute (name, type, size 1, value) says HTJ2K32 (11).
        let tag = b"compression\0compression\0\x01\0\0\0";
        let at = bytes.windows(tag.len()).position(|w| w == tag).unwrap() + tag.len();
        bytes[at] = 11;
        let b: Arc<[u8]> = bytes.into();
        let e = crate::probe_bytes("/shot.exr", b.clone()).unwrap_err().to_string();
        assert!(e.contains("/shot.exr: OpenEXR HTJ2K compression isn't supported yet"), "{e}");
        let pool = MediaPool::new();
        pool.add_bytes("/shot.exr", b);
        let f = Footage { path: "/shot.exr".into(), kind: FootageKind::Still, width: 2, height: 2, has_video: true, ..Default::default() };
        let e = pool.frame_at(&f, Tick::ZERO).unwrap_err().to_string();
        assert!(e.contains("HTJ2K compression isn't supported yet"), "{e}");
    }

    /// Interpret Footage ▸ Preserve RGB reads a float OpenEXR's values as the file stores
    /// them (no automatic linear → sRGB encode), so an OCIO effect is the only conversion; the
    /// default interpretation still encodes. Both interpretations of one file decode separately.
    #[test]
    fn preserve_rgb_reads_float_exr_values_unconverted() {
        use exr::prelude::*;
        let (w, h) = (2usize, 2usize);
        let ch = |n: &str, v: f32| AnyChannel::new(n, FlatSamples::F32(vec![v; w * h]));
        let channels = AnyChannels::sort(vec![ch("R", 0.18), ch("G", 0.5), ch("B", 2.0), ch("A", 1.0)].into());
        let image = exr::image::Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let b: Arc<[u8]> = bytes.into_inner().into();
        let pool = MediaPool::new();
        pool.add_bytes("/render.exr", b.clone());
        let f = crate::probe_bytes("/render.exr", b).unwrap();
        let encoded = pool.frame_at(&f, Tick::ZERO).unwrap().get(0, 0);
        assert!((encoded[0] - 0.4613).abs() < 1e-3 && (encoded[1] - 0.7354).abs() < 1e-3 && encoded[2] > 1.3, "sRGB-encoded: {encoded:?}");
        let raw = pool.frame_at(&Footage { preserve_rgb: true, ..f.clone() }, Tick::ZERO).unwrap().get(0, 0);
        assert_eq!(raw, [0.18, 0.5, 2.0, 1.0]);
        assert_eq!(pool.frame_at(&f, Tick::ZERO).unwrap().get(0, 0), encoded, "the default interpretation is cached apart");
    }

    /// Float footage is handed over as the renderer asks: sRGB-encoded, with Working
    /// Gamma 2.4's pure power curve, or as stored (Interpret As Linear Light encodes it then);
    /// Preserve RGB reads it as stored whatever is asked. Each decodes and caches apart.
    #[test]
    fn float_exr_is_encoded_with_the_requested_curve() {
        use exr::prelude::*;
        let (w, h) = (2usize, 2usize);
        let ch = |n: &str, v: f32| AnyChannel::new(n, FlatSamples::F32(vec![v; w * h]));
        let channels = AnyChannels::sort(vec![ch("R", 0.051), ch("G", 0.18), ch("B", 2.0), ch("A", 1.0)].into());
        let image = exr::image::Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let b: Arc<[u8]> = bytes.into_inner().into();
        let pool = MediaPool::new();
        pool.add_bytes("/linear.exr", b.clone());
        let f = crate::probe_bytes("/linear.exr", b).unwrap();
        let px = |f: &Footage, float| pool.frame_with(ItemId(1), f, Tick::ZERO, None, float).unwrap().get(0, 0);
        let near = |o: [f32; 4], want: [f32; 3]| (0..3).all(|i| (o[i] - want[i]).abs() < 1e-3);
        let srgb = px(&f, FloatCurve::Srgb);
        assert!(near(srgb, [0.2503, 0.4614, 1.3532]), "sRGB: {srgb:?}");
        assert_eq!(pool.frame(ItemId(1), &f, Tick::ZERO).unwrap().get(0, 0), srgb, "frame() is sRGB");
        let g24 = px(&f, FloatCurve::Gamma24);
        assert!(near(g24, [0.2898, 0.4898, 2.0f32.powf(1.0 / 2.4)]), "2.4: {g24:?}");
        assert_eq!(px(&f, FloatCurve::Linear), [0.051, 0.18, 2.0, 1.0]);
        let preserve = Footage { preserve_rgb: true, ..f.clone() };
        assert_eq!(px(&preserve, FloatCurve::Gamma24), [0.051, 0.18, 2.0, 1.0]);
        // Each curve is cached apart: asking again returns the same pixels.
        assert_eq!(px(&f, FloatCurve::Srgb), srgb);
        assert_eq!(px(&f, FloatCurve::Gamma24), g24);
    }

    /// A `w`×`h` animated GIF of `n` solid frames, as footage registered in `pool`.
    fn animated_gif(pool: &MediaPool, path: &str, w: u16, h: u16, n: usize) -> Footage {
        let mut out = Vec::new();
        {
            let Ok(mut enc) = gif::Encoder::new(&mut out, w, h, &[]) else { panic!("encoder") };
            for rgb in [[255u8, 0, 0], [0, 0, 255]].into_iter().cycle().take(n) {
                let mut f = gif::Frame::from_rgb(w, h, &rgb.repeat(usize::from(w) * usize::from(h)));
                f.delay = 10;
                assert!(enc.write_frame(&f).is_ok());
            }
        }
        let bytes: Arc<[u8]> = out.into();
        pool.add_bytes(path, bytes.clone());
        let Some(f) = crate::probe_bytes(path, bytes).ok().filter(gif_anim::is_animated) else { panic!("not an animated GIF") };
        f
    }

    /// Footage that can't be made at a reduced size (an animated GIF here; ProRes,
    /// 4:2:2 and alpha movies in `tests/footage.rs`) comes back full size and is cached once, not
    /// again under the reduced size's key.
    #[test]
    fn a_frame_that_cannot_be_scaled_is_cached_once() {
        let pool = MediaPool::new();
        let f = animated_gif(&pool, "a.gif", 8, 8, 2);
        let sized = pool.frame_at_size(ItemId(1), &f, Tick::ZERO, 4, 4).expect("frame");
        assert_eq!((sized.width, sized.height), (8, 8), "the full frame (the renderer resamples it)");
        let full = pool.frame(ItemId(1), &f, Tick::ZERO).expect("frame");
        assert!(Arc::ptr_eq(&sized, &full), "one decode");
        assert!(Arc::ptr_eq(&sized, &pool.frame_at_size(ItemId(1), &f, Tick::ZERO, 4, 4).expect("frame")));
        assert_eq!(pool.stats().frames, 1);
    }

    /// Decoded animations count in the frame budget; past it the least recently
    /// used one is let go (the newest always stays).
    #[test]
    fn animations_stay_within_the_budget() {
        // Each GIF: 20 frames of 64×64 RGBA, 320 KiB decoded; a converted frame takes 64 KiB.
        let (one, frame) = (20 * 64 * 64 * 4, 64 * 64 * std::mem::size_of::<Px>() + 64);
        let pool = MediaPool::with_budget(2 * one + 2 * frame);
        let gifs: Vec<Footage> = (0..3).map(|i| animated_gif(&pool, &format!("{i}.gif"), 64, 64, 20)).collect();
        for f in &gifs {
            pool.frame(ItemId(1), f, Tick::ZERO).expect("frame");
            let held = pool.inner.gif_bytes.load(Ordering::Relaxed) as usize;
            assert!(held + pool.stats().bytes <= pool.budget(), "{held} + {} over {}", pool.stats().bytes, pool.budget());
        }
        assert_eq!(pool.inner.gif_bytes.load(Ordering::Relaxed) as usize, 2 * one, "two animations fit");
        assert!(!lock(&pool.inner.gifs).contains_key("0.gif"), "the least recently used one went");
        assert_eq!(pool.stats().frames, 2, "frames get what the animations leave");
        // It decodes again when asked for.
        assert!(pool.frame(ItemId(1), &gifs[0], Tick::from_seconds_f64(0.15)).is_some());
        assert!(!lock(&pool.inner.gifs).contains_key("1.gif"));
        // A forgotten file gives its share of the budget back.
        pool.forget(&gifs[0].path);
        assert_eq!(pool.inner.gif_bytes.load(Ordering::Relaxed) as usize, one);
        pool.forget(&gifs[0].path);
        assert_eq!(pool.inner.gif_bytes.load(Ordering::Relaxed) as usize, one, "only once");
        pool.clear_frames();
        assert_eq!(pool.inner.gif_bytes.load(Ordering::Relaxed), 0);
    }

    /// A model's material library is read beside it; one named by a path to another computer is
    /// looked up under its own file name beside the model, never fetched from that machine.
    #[test]
    fn model_files_on_other_computers_are_not_read() {
        let dir = std::env::temp_dir().join(format!("ec-model-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("red.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
        let pool = MediaPool::new();
        let red = |name: &str, mtl: &str| {
            let path = dir.join(name);
            std::fs::write(&path, format!("mtllib {mtl}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n")).unwrap();
            let model = pool.inner.model(&path.to_string_lossy()).unwrap();
            model.materials.iter().any(|m| m.base_color[..3] == [1.0, 0.0, 0.0])
        };
        assert!(red("beside.obj", "red.mtl"));
        // 192.0.2.1 is a test-net address nothing here can reach, so these passes prove the
        // material library came from beside the model, not from another computer.
        assert!(red("unc.obj", r"\\192.0.2.1\share\red.mtl"));
        assert!(red("url.obj", "file://192.0.2.1/s/red.mtl"));
        // Linux reads `//dir/red.mtl` as the local file.
        #[cfg(unix)]
        assert!(red("slashes.obj", &format!("/{}", dir.join("red.mtl").display())));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 16×8 white PNG registered in `pool` as `path`, and its footage.
    fn white_still(pool: &MediaPool, path: &str) -> Footage {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(16, 8, image::Rgba([255, 255, 255, 255])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        pool.add_bytes(path, png.into_inner().into());
        Footage { path: path.into(), kind: FootageKind::Still, width: 16, height: 8, has_video: true, ..Default::default() }
    }

    /// Gate `pool`'s decodes: each counts in `calls`; the first waits (2 s at most) for `go`
    /// and answers with a black picture when `black`; later ones decode the file.
    fn gate_first(pool: &MediaPool, calls: &Arc<std::sync::atomic::AtomicUsize>, go: &Arc<AtomicBool>, black: bool) {
        let (calls, go) = (calls.clone(), go.clone());
        *lock(&pool.inner.gate) = Some(Arc::new(move || {
            if calls.fetch_add(1, Ordering::SeqCst) > 0 {
                return None;
            }
            let until = Instant::now() + Duration::from_secs(2);
            while !go.load(Ordering::SeqCst) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            black.then(|| Ok(Image::new(16, 8)))
        }));
    }

    /// Wait until the gated decode started.
    fn wait_for_call(calls: &std::sync::atomic::AtomicUsize) {
        while calls.load(Ordering::SeqCst) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// a request made after a file was forgotten (it changed on
    /// disk) while its decode was in flight doesn't join that decode: it got the old pixels, and
    /// kept them as the new file's. Nor does the old decode keep its pixels.
    #[test]
    fn a_request_after_forget_does_not_join_the_old_decode() {
        let pool = MediaPool::new();
        let f = white_still(&pool, "/plate.png");
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let go = Arc::new(AtomicBool::new(false));
        gate_first(&pool, &calls, &go, true);
        std::thread::scope(|s| {
            let old = s.spawn(|| pool.frame_at(&f, Tick::ZERO));
            wait_for_call(&calls);
            pool.forget("/plate.png");
            // (joining the old decode would wait for `go`: 2 s, then the black picture)
            let new = pool.frame_at(&f, Tick::ZERO).unwrap();
            assert!(new.data.iter().any(|p| p[0] > 0.0), "the file's pixels, not the old decode's");
            go.store(true, Ordering::SeqCst);
            assert!(old.join().unwrap().is_ok(), "the old request still gets its picture");
        });
        *lock(&pool.inner.gate) = None;
        assert!(lock(&pool.inner.cache).inflight.is_empty(), "both decodes landed");
        let again = pool.frame_at(&f, Tick::ZERO).unwrap();
        assert!(again.data.iter().any(|p| p[0] > 0.0), "the old decode's pixels were not kept");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "the new decode's frame was kept");
    }

    /// forgetting one file (a file watcher's change, `add_bytes`,
    /// a closed project) leaves another file's decode in flight joinable and cached: a global
    /// count made every other decode stale, so requests decoded those files again.
    #[test]
    fn forgetting_one_file_keeps_another_files_decode() {
        let pool = MediaPool::new();
        let f = white_still(&pool, "/a.png");
        let other = white_still(&pool, "/b.png");
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let go = Arc::new(AtomicBool::new(false));
        gate_first(&pool, &calls, &go, false);
        std::thread::scope(|s| {
            let first = s.spawn(|| pool.frame_at(&f, Tick::ZERO));
            wait_for_call(&calls);
            pool.forget(&other.path);
            let joined = s.spawn(|| pool.frame_at(&f, Tick::ZERO));
            std::thread::sleep(Duration::from_millis(50));
            go.store(true, Ordering::SeqCst);
            let (first, joined) = (first.join().unwrap().unwrap(), joined.join().unwrap().unwrap());
            assert!(first.data.iter().any(|p| p[0] > 0.0) && joined.data.iter().any(|p| p[0] > 0.0));
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one decode, joined or kept");
        pool.frame_at(&f, Tick::ZERO).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "and its picture was kept");
        *lock(&pool.inner.gate) = None;
    }

    /// a decode running when the frames are cleared (Purge) keeps
    /// nothing: its frame doesn't come back into the cache after Purge emptied it.
    #[test]
    fn a_decode_running_across_purge_keeps_nothing() {
        let pool = MediaPool::new();
        let f = white_still(&pool, "/purge.png");
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let go = Arc::new(AtomicBool::new(false));
        gate_first(&pool, &calls, &go, false);
        std::thread::scope(|s| {
            let decoding = s.spawn(|| pool.frame_at(&f, Tick::ZERO));
            wait_for_call(&calls);
            pool.clear_frames();
            go.store(true, Ordering::SeqCst);
            assert!(decoding.join().unwrap().is_ok(), "the request still gets its picture");
        });
        *lock(&pool.inner.gate) = None;
        assert_eq!(pool.stats().frames, 0, "nothing kept after Purge");
    }

    /// Forgotten paths are remembered per path and boundedly: past [`MAX_FORGOTTEN`], everything
    /// that started before counts as stale.
    #[test]
    fn forgotten_paths_stay_bounded() {
        let mut c = CacheState::default();
        let at = c.generation;
        c.forgot("/a.exr");
        assert!(c.stale("/a.exr", at) && !c.stale("/b.exr", at) && !c.stale("/a.exr", c.generation));
        for i in 0..MAX_FORGOTTEN + 10 {
            c.forgot(&format!("/{i}.exr"));
        }
        assert!(c.forgotten.len() <= MAX_FORGOTTEN);
        assert!(c.stale("/b.exr", at), "older than the remembered paths: stale");
        assert!(!c.stale("/b.exr", c.generation));
        c.forgot_all();
        assert!(c.forgotten.is_empty() && c.stale("/b.exr", c.generation - 1));
    }
}
