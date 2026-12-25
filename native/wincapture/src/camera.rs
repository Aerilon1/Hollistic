//! Webcams through Media Foundation: list them, and read one with a source reader (RGB32 from
//! the reader's own video processor) on a thread of its own.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Media::MediaFoundation::{
    IMF2DBuffer, IMFActivate, IMFAttributes, IMFMediaSource, IMFMediaType, IMFSourceReader, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME,
    MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
    MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,
    MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READERF_ERROR, MF_VERSION, MFCreateAttributes, MFCreateMediaType,
    MFCreateSourceReaderFromMediaSource, MFEnumDeviceSources, MFMediaType_Video, MFSTARTUP_FULL, MFStartup, MFVideoFormat_RGB32,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::core::{GUID, Interface, PWSTR};

use crate::com::{Com, err};
use crate::{Camera, Error, Frame, Result};

const STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
/// The largest camera picture accepted (a side).
const MAX_SIDE: u32 = 8192;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Media Foundation, started once for the process (it is reference counted and never needs
/// stopping before exit).
fn startup() -> Result<()> {
    static ONCE: Once = Once::new();
    static FAILED: Mutex<Option<String>> = Mutex::new(None);
    ONCE.call_once(|| {
        // SAFETY: plain call; MFStartup may run on any thread with COM initialised.
        if let Err(e) = unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) } {
            *lock(&FAILED) = Some(format!("Media Foundation isn't available ({e}). On Windows N editions, install the Media Feature Pack."));
        }
    });
    match lock(&FAILED).clone() {
        Some(e) => Err(Error(e)),
        None => Ok(()),
    }
}

fn string_of(a: &IMFActivate, key: &GUID) -> Option<String> {
    let mut p = PWSTR::null();
    let mut len = 0u32;
    // SAFETY: the out pointers are locals; the string is freed with CoTaskMemFree as the
    // attribute store requires.
    unsafe {
        a.GetAllocatedString(key, &mut p, &mut len).ok()?;
        let s = p.to_string().ok();
        CoTaskMemFree(Some(p.0 as *const core::ffi::c_void));
        s
    }
}

/// The video capture devices' activation objects.
fn activates() -> Result<Vec<IMFActivate>> {
    startup()?;
    let mut attrs: Option<IMFAttributes> = None;
    // SAFETY: the out pointer is a local.
    unsafe { MFCreateAttributes(&mut attrs, 1) }.map_err(|e| err("Couldn't look for cameras", e))?;
    let attrs = attrs.ok_or_else(|| Error("Couldn't look for cameras.".into()))?;
    // SAFETY: both GUIDs are constants that outlive the call.
    unsafe { attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID) }
        .map_err(|e| err("Couldn't look for cameras", e))?;
    let mut array: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: the out pointers are locals.
    unsafe { MFEnumDeviceSources(&attrs, &mut array, &mut count) }.map_err(|e| err("Couldn't look for cameras", e))?;
    let mut out = Vec::new();
    if !array.is_null() {
        for i in 0..count.min(256) as usize {
            // SAFETY: MFEnumDeviceSources returned an array of `count` activation pointers; each
            // is moved out once (the read takes over its reference) before the array is freed.
            if let Some(a) = unsafe { std::ptr::read(array.add(i)) } {
                out.push(a);
            }
        }
        // SAFETY: the array was allocated by MFEnumDeviceSources with CoTaskMemAlloc.
        unsafe { CoTaskMemFree(Some(array as *const core::ffi::c_void)) };
    }
    Ok(out)
}

pub(crate) fn cameras() -> Result<Vec<Camera>> {
    let _com = Com::init();
    Ok(activates()?
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let id = string_of(a, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK)?;
            let name = string_of(a, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).filter(|n| !n.trim().is_empty()).unwrap_or_else(|| format!("Camera {}", i + 1));
            Some(Camera { id, name })
        })
        .collect())
}

/// (width, height) from a packed `MF_MT_FRAME_SIZE`.
fn split(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, (v & 0xFFFF_FFFF) as u32)
}

/// A native mode: its type, size and frames per second.
struct Mode {
    ty: IMFMediaType,
    w: u32,
    h: u32,
    fps: f64,
}

/// The best mode no taller than `max_h` (0: any): 24 fps or more first, then the largest, then
/// the fastest (up to 60). Nothing short enough: the smallest.
fn pick(modes: Vec<Mode>, max_h: u32) -> Option<Mode> {
    let fits = |m: &Mode| max_h == 0 || m.h <= max_h;
    let key = |m: &Mode| (m.fps >= 23.9, u64::from(m.w) * u64::from(m.h), (m.fps.min(60.0) * 100.0) as u64);
    if modes.iter().any(fits) { modes.into_iter().filter(fits).max_by_key(key) } else { modes.into_iter().min_by_key(|m| u64::from(m.w) * u64::from(m.h)) }
}

fn modes(reader: &IMFSourceReader) -> Vec<Mode> {
    let mut out = Vec::new();
    for i in 0..512u32 {
        // SAFETY: plain query; an index past the end is an error, which ends the list.
        let Ok(ty) = (unsafe { reader.GetNativeMediaType(STREAM, i) }) else { break };
        // SAFETY: attribute reads on a live media type.
        let (major, size, rate) = unsafe { (ty.GetGUID(&MF_MT_MAJOR_TYPE), ty.GetUINT64(&MF_MT_FRAME_SIZE), ty.GetUINT64(&MF_MT_FRAME_RATE)) };
        if major.ok() != Some(MFMediaType_Video) {
            continue;
        }
        let Ok(size) = size else { continue };
        let (w, h) = split(size);
        if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
            continue;
        }
        let fps = rate.ok().map(split).filter(|(_, d)| *d > 0).map_or(30.0, |(n, d)| f64::from(n) / f64::from(d));
        out.push(Mode { ty, w, h, fps });
    }
    out
}

struct Shared {
    latest: Mutex<Option<Frame>>,
    error: Mutex<Option<String>>,
    stop: AtomicBool,
}

/// A webcam being read (see [`crate::CameraCapture`]).
pub(crate) struct Reader {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    size: (u32, u32),
    name: String,
}

struct Opened {
    reader: IMFSourceReader,
    source: IMFMediaSource,
    w: u32,
    h: u32,
    stride: i32,
}

/// Shuts a camera's source down when dropped, unless it was taken out first.
struct ShutdownOnDrop(Option<IMFMediaSource>);

impl Drop for ShutdownOnDrop {
    fn drop(&mut self) {
        if let Some(source) = &self.0 {
            // SAFETY: shutting down a live source we own.
            let _ = unsafe { source.Shutdown() };
        }
    }
}

fn open_reader(id: &str, max_h: u32) -> Result<(Opened, String)> {
    let list = activates()?;
    if list.is_empty() {
        return Err(Error("No camera was found. Plug one in (or switch it on), then press Refresh.".into()));
    }
    let found =
        list.iter().enumerate().find(|(_, a)| id.is_empty() || string_of(a, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK).as_deref() == Some(id));
    let Some((i, act)) = found else { return Err(Error("That camera isn't connected any more. Plug it back in, or pick another one.".into())) };
    let name = string_of(act, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).unwrap_or_else(|| format!("Camera {}", i + 1));
    let busy = |e: windows::core::Error| {
        let code = e.code().0 as u32;
        // E_ACCESSDENIED: the privacy setting; 0xC00D3704 (MF_E_HW_MFT_FAILED_START_STREAMING) /
        // 0xC00DABE4 (MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED / in use) and friends: another app.
        if code == 0x8007_0005 {
            Error("Windows is blocking the camera. Open Settings > Privacy & security > Camera, turn on \"Camera access\" and \"Let desktop apps access your camera\", then try again.".into())
        } else {
            err("Couldn't open the camera (is another app using it?)", e)
        }
    };
    // SAFETY: activating a device the enumeration returned.
    let source: IMFMediaSource = unsafe { act.ActivateObject() }.map_err(busy)?;
    // Whatever fails below lets go of the camera (its light stayed on, and other apps found it busy).
    let mut guard = ShutdownOnDrop(Some(source.clone()));
    let mut attrs: Option<IMFAttributes> = None;
    // SAFETY: the out pointer is a local; the GUID is a constant.
    unsafe {
        MFCreateAttributes(&mut attrs, 1).map_err(|e| err("Couldn't open the camera", e))?;
    }
    let attrs = attrs.ok_or_else(|| Error("Couldn't open the camera.".into()))?;
    // SAFETY: the GUID is a constant; the reader is made from the live source.
    let reader = unsafe {
        attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1).map_err(|e| err("Couldn't open the camera", e))?;
        MFCreateSourceReaderFromMediaSource(&source, &attrs).map_err(busy)?
    };
    if let Some(m) = pick(modes(&reader), max_h) {
        // SAFETY: the type is one of the reader's own native types.
        let _ = unsafe { reader.SetCurrentMediaType(STREAM, None, &m.ty) };
    }
    // SAFETY: a new media type set up with constant GUIDs, then handed to the reader.
    let set = unsafe {
        MFCreateMediaType().and_then(|out| {
            out.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            out.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
            reader.SetCurrentMediaType(STREAM, None, &out)
        })
    };
    if let Err(e) = set {
        return Err(err("The camera's picture format can't be converted for recording", e));
    }
    // SAFETY: reads of the type the reader now delivers.
    let cur = match unsafe { reader.GetCurrentMediaType(STREAM) } {
        Ok(c) => c,
        Err(e) => return Err(err("Couldn't read the camera's picture size", e)),
    };
    // SAFETY: attribute reads on a live media type.
    let (size, stride) = unsafe { (cur.GetUINT64(&MF_MT_FRAME_SIZE), cur.GetUINT32(&MF_MT_DEFAULT_STRIDE)) };
    let (w, h) = size.map(split).unwrap_or((0, 0));
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(Error("The camera reported an unusable picture size.".into()));
    }
    let stride = stride.map(|s| s as i32).unwrap_or((w * 4) as i32);
    guard.0 = None;
    Ok((Opened { reader, source, w, h, stride }, name))
}

/// The pixels of one sample: BGRA rows, alpha 255.
fn pixels(sample: &windows::Win32::Media::MediaFoundation::IMFSample, w: u32, h: u32, stride: i32) -> Option<Vec<u8>> {
    let row = w as usize * 4;
    let mut out = Vec::new();
    out.try_reserve_exact(row * h as usize).ok()?;
    // SAFETY: a sample from the reader; its contiguous buffer is locked while read and unlocked
    // after. Rows are read only inside what the lock reports (the 2D lock: `h` rows `pitch` apart
    // from scan line 0; the plain lock: `len` bytes, checked against `h` rows of `stride`).
    unsafe {
        let buf = sample.ConvertToContiguousBuffer().ok()?;
        if let Ok(b2) = buf.cast::<IMF2DBuffer>() {
            let mut scan0 = std::ptr::null_mut();
            let mut pitch = 0i32;
            b2.Lock2D(&mut scan0, &mut pitch).ok()?;
            if !scan0.is_null() && pitch.unsigned_abs() as usize >= row {
                for y in 0..h as isize {
                    let p = scan0.offset(y * pitch as isize);
                    out.extend_from_slice(std::slice::from_raw_parts(p, row));
                }
            }
            let _ = b2.Unlock2D();
        } else {
            let mut p = std::ptr::null_mut();
            let mut len = 0u32;
            buf.Lock(&mut p, None, Some(&mut len)).ok()?;
            let step = stride.unsigned_abs() as usize;
            if !p.is_null() && step >= row && (len as usize) >= step * h as usize {
                // A negative stride: the bottom row comes first in memory.
                let top = if stride < 0 { p.add(step * (h as usize - 1)) } else { p };
                for y in 0..h as isize {
                    let q = top.offset(y * stride as isize);
                    out.extend_from_slice(std::slice::from_raw_parts(q, row));
                }
            }
            let _ = buf.Unlock();
        }
    }
    if out.len() != row * h as usize {
        return None;
    }
    for px in out.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    Some(out)
}

impl Reader {
    pub(crate) fn open(id: &str, max_height: u32) -> Result<Reader> {
        let shared = Arc::new(Shared { latest: Mutex::new(None), error: Mutex::new(None), stop: AtomicBool::new(false) });
        let (ready_tx, ready_rx) = mpsc::channel::<Result<((u32, u32), String)>>();
        let id = id.to_string();
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("hollistic-webcam".into())
            .spawn(move || {
                let _com = Com::init();
                let (o, name) = match open_reader(&id, max_height) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(((o.w, o.h), name)));
                let mut first: Option<i64> = None;
                while !sh.stop.load(Ordering::Relaxed) {
                    let mut flags = 0u32;
                    let mut ts = 0i64;
                    let mut sample = None;
                    // SAFETY: synchronous read into locals.
                    let r = unsafe { o.reader.ReadSample(STREAM, 0, None, Some(&mut flags), Some(&mut ts), Some(&mut sample)) };
                    if let Err(e) = r {
                        *lock(&sh.error) = Some(format!("The camera stopped sending pictures ({e})."));
                        break;
                    }
                    if flags & (MF_SOURCE_READERF_ERROR.0 as u32 | MF_SOURCE_READERF_ENDOFSTREAM.0 as u32) != 0 {
                        *lock(&sh.error) = Some("The camera stopped (was it unplugged?).".into());
                        break;
                    }
                    let Some(sample) = sample else { continue };
                    let Some(data) = pixels(&sample, o.w, o.h, o.stride) else { continue };
                    let t0 = *first.get_or_insert(ts);
                    let time = Duration::from_nanos(u64::try_from(ts.saturating_sub(t0)).unwrap_or(0).saturating_mul(100));
                    *lock(&sh.latest) = Some(Frame { width: o.w, height: o.h, data, time });
                }
                drop(o.reader);
                // SAFETY: shutting down the source this thread opened.
                let _ = unsafe { o.source.Shutdown() };
            })
            .map_err(|e| Error(format!("Couldn't start the camera: {e}")))?;
        let mut me = Reader { shared, thread: Some(thread), size: (0, 0), name: String::new() };
        match ready_rx.recv_timeout(Duration::from_secs(15)) {
            Ok(Ok((size, name))) => {
                me.size = size;
                me.name = name;
                Ok(me)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => {
                // Stuck in the driver: let the thread finish on its own rather than wait for it.
                me.shared.stop.store(true, Ordering::Relaxed);
                drop(me.thread.take());
                Err(Error("The camera didn't start in time (is another app using it?).".into()))
            }
        }
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    pub(crate) fn name(&self) -> String {
        self.name.clone()
    }

    pub(crate) fn grab(&mut self) -> Result<Option<Frame>> {
        if let Some(f) = lock(&self.shared.latest).take() {
            return Ok(Some(f));
        }
        match lock(&self.shared.error).clone() {
            Some(e) => Err(Error(e)),
            None => Ok(None),
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_sizes_unpack() {
        assert_eq!(split((1280u64 << 32) | 720), (1280, 720));
    }
}
