//! The system sound: WASAPI loopback of the default output device, polled every 10 ms on a
//! thread of its own. Loopback sends nothing while no app plays sound, so silence is filled in
//! by the clock: the sink always gets a continuous signal, one second per second.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator,
    MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, eConsole, eRender,
};
use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};

use crate::com::{Com, err};
use crate::{Error, Result, SoundSink};

const WAVE_FORMAT_PCM: u16 = 1;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How the device's samples are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    I16,
    I32,
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::I16 => 2,
            Kind::F32 | Kind::I32 => 4,
        }
    }
}

/// The mix format: (kind, rate, channels).
fn kind_of(f: &WAVEFORMATEX, sub: Option<windows::core::GUID>) -> Option<Kind> {
    let tag = f.wFormatTag;
    let bits = f.wBitsPerSample;
    let float = u32::from(tag) == WAVE_FORMAT_IEEE_FLOAT || sub == Some(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
    let pcm = tag == WAVE_FORMAT_PCM || sub == Some(KSDATAFORMAT_SUBTYPE_PCM);
    match (float, pcm, bits) {
        (true, _, 32) => Some(Kind::F32),
        (_, true, 16) => Some(Kind::I16),
        (_, true, 32) => Some(Kind::I32),
        _ => None,
    }
}

/// Interleaved samples of `kind` as floats, appended to `out`.
fn convert(bytes: &[u8], kind: Kind, out: &mut Vec<f32>) {
    match kind {
        Kind::F32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|b| {
            let v = f32::from_le_bytes(*b);
            if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
        })),
        Kind::I16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32_768.0)),
        Kind::I32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|b| (f64::from(i32::from_le_bytes(*b)) / 2_147_483_648.0) as f32)),
    }
}

struct Client {
    client: IAudioClient,
    capture: IAudioCaptureClient,
    kind: Kind,
    rate: u32,
    channels: u16,
}

fn open() -> Result<Client> {
    // SAFETY: COM is initialised on this thread (the caller's guard); every out value is owned
    // by a local, and the mix format is read unaligned (the structure is packed) and freed with
    // CoTaskMemFree as GetMixFormat requires, after Initialize has copied it.
    unsafe {
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|e| err("Couldn't find the sound output", e))?;
        let device = devices.GetDefaultAudioEndpoint(eRender, eConsole).map_err(|e| err("There's no sound output to record", e))?;
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None).map_err(|e| err("Couldn't open the sound output", e))?;
        let fmt = client.GetMixFormat().map_err(|e| err("Couldn't read the sound output's format", e))?;
        if fmt.is_null() {
            return Err(Error("Couldn't read the sound output's format.".into()));
        }
        let f: WAVEFORMATEX = std::ptr::read_unaligned(fmt);
        let sub = if u32::from(f.wFormatTag) == WAVE_FORMAT_EXTENSIBLE && f.cbSize >= 22 {
            let x: WAVEFORMATEXTENSIBLE = std::ptr::read_unaligned(fmt as *const WAVEFORMATEXTENSIBLE);
            Some(x.SubFormat)
        } else {
            None
        };
        let kind = kind_of(&f, sub);
        let (rate, channels) = (f.nSamplesPerSec, f.nChannels);
        // 200 ms of buffer, in 100 ns units.
        let init = client.Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 2_000_000, 0, fmt, None);
        CoTaskMemFree(Some(fmt as *const core::ffi::c_void));
        let Some(kind) = kind else { return Err(Error("The sound output uses a format Hollistic can't record.".into())) };
        if !(8_000..=384_000).contains(&rate) || channels == 0 || channels > 16 {
            return Err(Error("The sound output reports an unusable format.".into()));
        }
        init.map_err(|e| err("Couldn't record the computer's sound", e))?;
        let capture: IAudioCaptureClient = client.GetService().map_err(|e| err("Couldn't record the computer's sound", e))?;
        client.Start().map_err(|e| err("Couldn't record the computer's sound", e))?;
        Ok(Client { client, capture, kind, rate, channels })
    }
}

/// See [`crate::Loopback`].
pub(crate) struct Capture {
    pub(crate) rate: u32,
    pub(crate) channels: u16,
    stop: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
}

impl Capture {
    pub(crate) fn start(mut sink: SoundSink) -> Result<Capture> {
        let stop = Arc::new(AtomicBool::new(false));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, u16)>>();
        let (st, er) = (stop.clone(), error.clone());
        let thread = std::thread::Builder::new()
            .name("hollistic-system-sound".into())
            .spawn(move || {
                let _com = Com::init();
                let c = match open() {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok((c.rate, c.channels)));
                let ch = usize::from(c.channels);
                let rate = u64::from(c.rate);
                let start = Instant::now();
                let mut delivered: u64 = 0;
                let mut buf: Vec<f32> = Vec::new();
                while !st.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(10));
                    let mut got = false;
                    loop {
                        // SAFETY: the capture client is live; GetBuffer's out values are locals,
                        // the packet is `frames * channels * bytes` long, and it is released
                        // before the next one is asked for.
                        let r = unsafe {
                            match c.capture.GetNextPacketSize() {
                                Ok(0) => Ok(false),
                                Ok(_) => {
                                    let mut data = std::ptr::null_mut();
                                    let mut frames = 0u32;
                                    let mut flags = 0u32;
                                    c.capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None).map(|_| {
                                        buf.clear();
                                        let n = frames as usize * ch;
                                        if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                                            buf.resize(n, 0.0);
                                        } else {
                                            convert(std::slice::from_raw_parts(data, n * c.kind.bytes()), c.kind, &mut buf);
                                        }
                                        let _ = c.capture.ReleaseBuffer(frames);
                                        delivered += u64::from(frames);
                                        true
                                    })
                                }
                                Err(e) => Err(e),
                            }
                        };
                        match r {
                            Ok(true) => {
                                got = true;
                                sink(&buf);
                            }
                            Ok(false) => break,
                            Err(e) => {
                                *lock(&er) = Some(format!("The computer's sound stopped recording ({e})."));
                                st.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    // Nothing playing: silence up to 50 ms behind the clock.
                    let expected = (start.elapsed().as_secs_f64() * rate as f64) as u64;
                    if !got && expected > delivered + rate / 10 {
                        let n = (expected - delivered - rate / 20) as usize;
                        buf.clear();
                        buf.resize(n * ch, 0.0);
                        delivered += n as u64;
                        sink(&buf);
                    }
                }
                // SAFETY: stops the client this thread started.
                let _ = unsafe { c.client.Stop() };
            })
            .map_err(|e| Error(format!("Couldn't record the computer's sound: {e}")))?;
        let mut me = Capture { rate: 0, channels: 0, stop, error, thread: Some(thread) };
        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok((rate, channels))) => {
                me.rate = rate;
                me.channels = channels;
                Ok(me)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => {
                me.stop.store(true, Ordering::Relaxed);
                drop(me.thread.take());
                Err(Error("The computer's sound didn't start in time.".into()))
            }
        }
    }

    pub(crate) fn error(&self) -> Option<String> {
        lock(&self.error).clone()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn samples_convert_to_floats() {
        let mut out = vec![];
        convert(&[0x00, 0x80, 0xFF, 0x7F], Kind::I16, &mut out);
        assert_eq!(out[0], -1.0);
        assert!((out[1] - 32767.0 / 32768.0).abs() < 1e-6);
        out.clear();
        convert(&0.5f32.to_le_bytes(), Kind::F32, &mut out);
        convert(&f32::NAN.to_le_bytes(), Kind::F32, &mut out);
        assert_eq!(out, vec![0.5, 0.0]);
    }
}
