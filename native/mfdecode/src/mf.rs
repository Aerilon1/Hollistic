//! Media Foundation decoding: a decoder transform per stream, access units in, pictures out. Each
//! open decoder has a Direct3D 11 device (with its DXGI device manager) to itself, kept for the
//! next one when it closes.
//!
//! One device for all of them froze exports for minutes: closing a decoder waits for its video
//! work inside the graphics driver with the device locked, while that work, on another thread,
//! needs the lock. AMD's driver only gives up after minutes, and every other decoder waited too.
//! So a closing decoder drops its queued work first, shares its device with nobody, and closes on
//! a thread of its own that its owner stops waiting for after [`CLOSE_WAIT`].

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_DECODER_PROFILE_H264_VLD_NOFGT, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10,
    D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_VIDEO_DECODER_DESC, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread,
    ID3D11Texture2D, ID3D11VideoDevice,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_P010};
use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
use windows::Win32::Media::MediaFoundation::{
    IMF2DBuffer2, IMFActivate, IMFDXGIBuffer, IMFDXGIDeviceManager, IMFMediaBuffer, IMFSample, IMFTransform, MF_E_NO_MORE_TYPES, MF_E_NOTACCEPTING,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_SA_D3D11_AWARE,
    MF_TRANSFORM_ASYNC, MF_VERSION, MF2DBuffer_LockFlags_Read, MFCreateDXGIDeviceManager, MFCreateMediaType, MFCreateMemoryBuffer, MFCreateSample,
    MFMediaType_Video, MFSTARTUP_NOSOCKET, MFStartup, MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG, MFT_ENUM_FLAG_LOCALMFT, MFT_ENUM_FLAG_SORTANDFILTER,
    MFT_ENUM_FLAG_SYNCMFT, MFT_FRIENDLY_NAME_Attribute, MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_MESSAGE_NOTIFY_END_OF_STREAM, MFT_MESSAGE_NOTIFY_END_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_MESSAGE_SET_D3D_MANAGER,
    MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES, MFT_OUTPUT_STREAM_PROVIDES_SAMPLES, MFT_REGISTER_TYPE_INFO, MFTEnumEx, MFVideoFormat_H264,
    MFVideoFormat_HEVC, MFVideoFormat_NV12, MFVideoFormat_P010,
};
use windows::Win32::System::Com::{CoIncrementMTAUsage, CoTaskMemFree};
use windows::core::{GUID, Interface};

use crate::{Adapter, Codec, Config, Error, Picture, Result, planes};

fn failed(what: &str, e: windows::core::Error) -> Error {
    Error(format!("Media Foundation: {what} failed ({e})"))
}

/// COM's multithreaded apartment and Media Foundation, started once for the process (never shut
/// down: decoders live as long as the process).
fn startup() -> Result<()> {
    static UP: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    UP.get_or_init(|| {
        // SAFETY: keeps the process's multithreaded apartment alive for good (the cookie is never
        // released), so threads that never initialised COM call the free-threaded Media Foundation
        // objects as members of it.
        unsafe { CoIncrementMTAUsage() }.map_err(|e| format!("Media Foundation: COM failed to start ({e})"))?;
        // SAFETY: a plain call with constant arguments.
        unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) }.map_err(|e| format!("Media Foundation failed to start ({e})"))
    })
    .clone()
    .map_err(Error)
}

/// A Direct3D 11 device for one decoder at a time, with its DXGI device manager.
struct Shared {
    device: ID3D11Device,
    video: ID3D11VideoDevice,
    manager: IMFDXGIDeviceManager,
    adapter: Adapter,
}

// SAFETY: Direct3D 11 devices are free-threaded, the immediate context is multithread-protected
// (`SetMultithreadProtected`, as Media Foundation requires for a shared device) and the DXGI
// device manager is thread-safe; nothing here is tied to the thread that created it.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// The device that answers questions about the GPU; no decoder runs on it.
static SHARED: Mutex<Option<Arc<Shared>>> = Mutex::new(None);
/// Devices whose decoder closed, for the next ones to open.
static IDLE: Mutex<Vec<Arc<Shared>>> = Mutex::new(Vec::new());
/// Idle devices kept at most.
const IDLE_MAX: usize = 4;
/// How long dropping a [`Decoder`] waits for the driver to close it.
const CLOSE_WAIT: Duration = Duration::from_millis(500);

impl Shared {
    fn create() -> Result<Shared> {
        let levels: [D3D_FEATURE_LEVEL; 4] = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0];
        let (mut device, mut context): (Option<ID3D11Device>, Option<ID3D11DeviceContext>) = (None, None);
        // SAFETY: the out-pointers are locals that outlive the call; the default adapter (null).
        unsafe {
            D3D11CreateDevice(
                None::<&IDXGIAdapter>,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                Some(&levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        }
        .map_err(|e| failed("creating a Direct3D 11 video device", e))?;
        let (Some(device), Some(context)) = (device, context) else { return Err(Error("Media Foundation: no Direct3D 11 device".into())) };
        let mt: ID3D11Multithread = context.cast().map_err(|e| failed("protecting the device for threads", e))?;
        // SAFETY: a valid interface; the return value is the previous setting.
        let _ = unsafe { mt.SetMultithreadProtected(true) };
        let video: ID3D11VideoDevice = device.cast().map_err(|e| failed("opening the GPU's video decoder", e))?;
        let (mut token, mut manager) = (0u32, None);
        // SAFETY: out-pointers to locals.
        unsafe { MFCreateDXGIDeviceManager(&mut token, &mut manager) }.map_err(|e| failed("creating the DXGI device manager", e))?;
        let manager: IMFDXGIDeviceManager = manager.ok_or_else(|| Error("Media Foundation: no DXGI device manager".into()))?;
        // SAFETY: the device and the token the manager was created with.
        unsafe { manager.ResetDevice(&device, token) }.map_err(|e| failed("handing the device to Media Foundation", e))?;
        let adapter = describe(&device).unwrap_or_default();
        Ok(Shared { device, video, manager, adapter })
    }

    /// The GPU was reset or removed (driver update, timeout recovery): the device is unusable.
    fn removed(&self) -> bool {
        // SAFETY: a plain query on a valid device.
        unsafe { self.device.GetDeviceRemovedReason() }.is_err()
    }

    /// Whether the GPU has a DXVA decoder for `codec` / `bits` at this size.
    fn gpu_decodes(&self, codec: Codec, bits: u32, width: u32, height: u32) -> bool {
        let Some((profile, format)) = profile(codec, bits) else { return false };
        // SAFETY: plain queries on a valid video device; the GUID and descriptor are locals.
        unsafe {
            let n = self.video.GetVideoDecoderProfileCount();
            if !(0..n).any(|i| self.video.GetVideoDecoderProfile(i).is_ok_and(|g| g == profile)) {
                return false;
            }
            if !self.video.CheckVideoDecoderFormat(&profile, format).is_ok_and(|b| b.as_bool()) {
                return false;
            }
            let desc = D3D11_VIDEO_DECODER_DESC { Guid: profile, SampleWidth: width, SampleHeight: height, OutputFormat: format };
            self.video.GetVideoDecoderConfigCount(&desc).is_ok_and(|n| n > 0)
        }
    }
}

fn describe(device: &ID3D11Device) -> Option<Adapter> {
    let dxgi: IDXGIDevice = device.cast().ok()?;
    // SAFETY: plain queries on valid interfaces.
    let desc = unsafe { dxgi.GetAdapter().and_then(|a| a.GetDesc()) }.ok()?;
    let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
    Some(Adapter {
        name: String::from_utf16_lossy(desc.Description.get(..end).unwrap_or_default()).trim().to_string(),
        vendor_id: desc.VendorId,
        dedicated_memory: desc.DedicatedVideoMemory as u64,
    })
}

/// The device for questions, created on first use and again after the GPU was reset.
fn shared() -> Result<Arc<Shared>> {
    startup()?;
    let mut g = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(s) = g.as_ref() {
        if !s.removed() {
            return Ok(s.clone());
        }
        *g = None;
    }
    let s = Arc::new(Shared::create()?);
    *g = Some(s.clone());
    Ok(s)
}

fn profile(codec: Codec, bits: u32) -> Option<(GUID, DXGI_FORMAT)> {
    match (codec, bits) {
        (Codec::H264, 8) => Some((D3D11_DECODER_PROFILE_H264_VLD_NOFGT, DXGI_FORMAT_NV12)),
        (Codec::Hevc, 8) => Some((D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, DXGI_FORMAT_NV12)),
        (Codec::Hevc, 10) => Some((D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, DXGI_FORMAT_P010)),
        _ => None,
    }
}

fn input_subtype(codec: Codec) -> GUID {
    match codec {
        Codec::H264 => MFVideoFormat_H264,
        Codec::Hevc => MFVideoFormat_HEVC,
    }
}

fn output_subtype(bits: u32) -> GUID {
    if bits > 8 { MFVideoFormat_P010 } else { MFVideoFormat_NV12 }
}

/// The synchronous decoder transforms registered for `codec` with NV12 / P010 output, best first.
fn transforms(codec: Codec, bits: u32) -> Result<Vec<IMFActivate>> {
    let input = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: input_subtype(codec) };
    let output = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: output_subtype(bits) };
    let flags = MFT_ENUM_FLAG(MFT_ENUM_FLAG_SYNCMFT.0 | MFT_ENUM_FLAG_LOCALMFT.0 | MFT_ENUM_FLAG_SORTANDFILTER.0);
    let (mut list, mut n): (*mut Option<IMFActivate>, u32) = (std::ptr::null_mut(), 0);
    // SAFETY: the type infos are locals; the out-pointers receive a CoTaskMemAlloc'd array.
    unsafe { MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, flags, Some(&input), Some(&output), &mut list, &mut n) }
        .map_err(|e| failed("listing the video decoders", e))?;
    let mut out = Vec::new();
    if !list.is_null() {
        for i in 0..n as usize {
            // SAFETY: the array holds `n` activation objects; each is moved out exactly once (the
            // array itself is freed below without dropping its elements again).
            if let Some(a) = unsafe { list.add(i).read() } {
                out.push(a);
            }
        }
        // SAFETY: the array MFTEnumEx allocated, freed once.
        unsafe { CoTaskMemFree(Some(list as *const c_void)) };
    }
    Ok(out)
}

fn friendly_name(a: &IMFActivate) -> String {
    let fallback = || "Media Foundation decoder".to_string();
    // SAFETY: plain attribute reads into a local buffer of the length asked for.
    unsafe {
        let Ok(n) = a.GetStringLength(&MFT_FRIENDLY_NAME_Attribute) else { return fallback() };
        if n == 0 || n > 1024 {
            return fallback();
        }
        let mut buf = vec![0u16; n as usize + 1];
        let mut got = 0u32;
        if a.GetString(&MFT_FRIENDLY_NAME_Attribute, &mut buf, Some(&mut got)).is_err() {
            return fallback();
        }
        String::from_utf16_lossy(buf.get(..got as usize).unwrap_or_default())
    }
}

/// A transform this crate can drive: synchronous and Direct3D 11 aware.
fn check_transform(t: &IMFTransform) -> std::result::Result<(), String> {
    // SAFETY: plain queries on a valid transform.
    let attrs = unsafe { t.GetAttributes() }.map_err(|e| format!("no attributes ({e})"))?;
    // SAFETY: as above.
    if unsafe { attrs.GetUINT32(&MF_TRANSFORM_ASYNC) }.unwrap_or(0) != 0 {
        return Err("asynchronous".into());
    }
    // SAFETY: as above.
    if unsafe { attrs.GetUINT32(&MF_SA_D3D11_AWARE) }.unwrap_or(0) == 0 {
        return Err("not Direct3D 11 aware".into());
    }
    Ok(())
}

/// The first usable transform's name, activating and shutting down each candidate.
fn first_usable(codec: Codec, bits: u32) -> Result<String> {
    let mut why = Vec::new();
    for a in transforms(codec, bits)? {
        let name = friendly_name(&a);
        // SAFETY: activates the registered transform (a COM object of the interface asked for).
        let checked = unsafe { a.ActivateObject::<IMFTransform>() }.map_err(|e| e.to_string()).and_then(|t| check_transform(&t));
        // SAFETY: releases what activation made.
        let _ = unsafe { a.ShutdownObject() };
        match checked {
            Ok(()) => return Ok(name),
            Err(e) => why.push(format!("{name}: {e}")),
        }
    }
    Err(Error(if why.is_empty() {
        format!("Media Foundation: no {} decoder is installed", codec.label())
    } else {
        format!("Media Foundation: no usable {} decoder ({})", codec.label(), why.join("; "))
    }))
}

pub(crate) fn adapter() -> Result<Adapter> {
    Ok(shared()?.adapter.clone())
}

pub(crate) fn supports(codec: Codec, bits: u32, width: u32, height: u32) -> Result<bool> {
    let s = shared()?;
    if !s.gpu_decodes(codec, bits, width, height) {
        return Ok(false);
    }
    Ok(first_usable(codec, bits).is_ok())
}

pub(crate) fn decoder_name(codec: Codec, bits: u32) -> Result<String> {
    startup()?;
    first_usable(codec, bits)
}

/// A device no open decoder uses: an idle one, or a new one.
fn own_device() -> Result<Arc<Shared>> {
    startup()?;
    loop {
        let idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner).pop();
        match idle {
            Some(s) if s.removed() => {}
            Some(s) => return Ok(s),
            None => return Ok(Arc::new(Shared::create()?)),
        }
    }
}

/// What closing a decoder needs.
struct Closing {
    t: IMFTransform,
    activate: IMFActivate,
    shared: Arc<Shared>,
}

// SAFETY: free-threaded Media Foundation objects (see `Decoder`), handed over whole.
unsafe impl Send for Closing {}

impl Closing {
    fn close(self) {
        // SAFETY: plain messages: the queued work goes first (it needs the device the next ones
        // lock), then the transform lets go of the device manager and the activation object
        // releases the transform.
        unsafe {
            let _ = self.t.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = self.t.ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
            let _ = self.t.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, 0);
            let _ = self.activate.ShutdownObject();
        }
        let Closing { t, activate, shared } = self;
        drop((t, activate));
        let mut idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
        if idle.len() < IDLE_MAX {
            idle.push(shared);
        }
    }
}

/// A Media Foundation decoder for one stream.
pub struct Decoder {
    /// Both taken once, by `drop`.
    t: ManuallyDrop<IMFTransform>,
    activate: ManuallyDrop<IMFActivate>,
    shared: Arc<Shared>,
    cfg: Config,
    name: String,
    /// The transform allocates its output samples (it does with a Direct3D manager).
    provides: bool,
    /// Output sample size when we allocate them.
    out_size: u32,
    /// The output type's frame size (the surface's, often aligned beyond the picture).
    frame: (u32, u32),
    /// The output type's stride (bytes), when it says.
    stride: Option<u32>,
    /// The output type is the NV12 / P010 the stream needs, not a stand-in until the first
    /// format change.
    output_ok: bool,
}

// SAFETY: the transform, its activation object and its samples are free-threaded Media Foundation
// objects created in the multithreaded apartment (see `startup`); a `Decoder` is used by one
// thread at a time (`&mut self`), and the shared device is `Sync`.
unsafe impl Send for Decoder {}

impl Decoder {
    /// A hardware decoder for `cfg`: the GPU must have a DXVA decoder for it and a Direct3D 11
    /// aware transform must take it.
    pub fn new(cfg: &Config) -> Result<Decoder> {
        let shared = shared()?;
        let (w, h) = cfg.coded;
        if !shared.gpu_decodes(cfg.codec, cfg.bits, w, h) {
            return Err(Error(format!("Media Foundation: this GPU has no {} {}-bit decoder for {w}x{h}", cfg.codec.label(), cfg.bits)));
        }
        let mut why = Vec::new();
        for a in transforms(cfg.codec, cfg.bits)? {
            match Decoder::open(own_device()?, a, cfg) {
                Ok(d) => return Ok(d),
                Err(e) => why.push(e.0),
            }
        }
        Err(Error(if why.is_empty() { format!("Media Foundation: no {} decoder is installed", cfg.codec.label()) } else { why.join("; ") }))
    }

    fn open(shared: Arc<Shared>, activate: IMFActivate, cfg: &Config) -> Result<Decoder> {
        let name = friendly_name(&activate);
        let setup = || -> Result<IMFTransform> {
            // SAFETY: activates the registered transform.
            let t: IMFTransform = unsafe { activate.ActivateObject() }.map_err(|e| failed("starting the decoder", e))?;
            check_transform(&t).map_err(|e| Error(format!("{name}: {e}")))?;
            // SAFETY: the manager outlives the transform (the decoder holds `shared`); the message
            // takes its IUnknown pointer, which the transform AddRefs.
            unsafe { t.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, shared.manager.as_raw() as usize) }.map_err(|e| failed("giving the decoder the GPU", e))?;
            // SAFETY: a new media type, set up and handed over; plain calls.
            unsafe {
                let ty = MFCreateMediaType().map_err(|e| failed("creating a media type", e))?;
                ty.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(|e| failed("describing the input", e))?;
                ty.SetGUID(&MF_MT_SUBTYPE, &input_subtype(cfg.codec)).map_err(|e| failed("describing the input", e))?;
                ty.SetUINT64(&MF_MT_FRAME_SIZE, (u64::from(cfg.coded.0) << 32) | u64::from(cfg.coded.1)).map_err(|e| failed("describing the input", e))?;
                t.SetInputType(0, &ty, 0).map_err(|e| failed("setting the input type", e))?;
            }
            Ok(t)
        };
        let t = match setup() {
            Ok(t) => t,
            Err(e) => {
                // SAFETY: releases what activation made.
                let _ = unsafe { activate.ShutdownObject() };
                return Err(Error(format!("{name}: {}", e.0)));
            }
        };
        let mut d = Decoder {
            t: ManuallyDrop::new(t),
            activate: ManuallyDrop::new(activate),
            shared,
            cfg: *cfg,
            name,
            provides: true,
            out_size: 0,
            frame: cfg.coded,
            stride: None,
            output_ok: false,
        };
        d.set_output(true)?;
        // SAFETY: plain messages to a configured transform.
        unsafe {
            d.t.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0).map_err(|e| failed("starting to stream", e))?;
            d.t.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0).map_err(|e| failed("starting the stream", e))?;
        }
        Ok(d)
    }

    /// Pick the NV12 / P010 output type (again after a format change). Some decoders (the HEVC
    /// Video Extensions) offer P010 only once they have seen a 10-bit sequence: until then
    /// (`first`) any type they offer stands in, and the format change that follows picks P010.
    fn set_output(&mut self, first: bool) -> Result<()> {
        let want = output_subtype(self.cfg.bits);
        let (mut chosen, mut stand_in) = (None, None);
        for i in 0..256 {
            // SAFETY: plain queries on a transform whose input type is set.
            let ty = match unsafe { self.t.GetOutputAvailableType(0, i) } {
                Ok(t) => t,
                Err(e) if e.code() == MF_E_NO_MORE_TYPES => break,
                Err(e) => return Err(failed("listing the output types", e)),
            };
            // SAFETY: as above.
            if unsafe { ty.GetGUID(&MF_MT_SUBTYPE) }.is_ok_and(|g| g == want) {
                chosen = Some(ty);
                break;
            }
            if stand_in.is_none() {
                stand_in = Some(ty);
            }
        }
        self.output_ok = chosen.is_some();
        let Some(ty) = chosen.or(if first { stand_in } else { None }) else {
            return Err(Error(format!("{}: no {} output", self.name, self.format_name())));
        };
        // SAFETY: the type came from the transform; plain calls.
        unsafe { self.t.SetOutputType(0, &ty, 0) }.map_err(|e| failed("setting the output type", e))?;
        // SAFETY: plain attribute reads.
        let size = unsafe { ty.GetUINT64(&MF_MT_FRAME_SIZE) }.unwrap_or(0);
        let (w, h) = ((size >> 32) as u32, size as u32);
        if w > 0 && h > 0 {
            self.frame = (w, h);
        }
        // SAFETY: as above (a negative stride, bottom-up, is not used).
        self.stride = unsafe { ty.GetUINT32(&MF_MT_DEFAULT_STRIDE) }.ok().filter(|&s| (s as i32) > 0);
        // SAFETY: as above.
        let info = unsafe { self.t.GetOutputStreamInfo(0) }.map_err(|e| failed("reading the output stream", e))?;
        self.provides = info.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32) != 0;
        self.out_size = info.cbSize;
        Ok(())
    }

    fn format_name(&self) -> &'static str {
        if self.cfg.bits > 8 { "P010" } else { "NV12" }
    }

    /// The transform's name ("Microsoft H264 Video Decoder MFT").
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The GPU device was reset or removed: this decoder is unusable, a new one may work.
    pub fn device_lost(&self) -> bool {
        self.shared.removed()
    }

    /// Decode one access unit (Annex B). Pictures that are ready come back in display order.
    pub fn decode(&mut self, data: &[u8], pts: i64) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        if data.is_empty() {
            return Ok(out);
        }
        let sample = input_sample(data, pts)?;
        for attempt in 0..2 {
            // SAFETY: a valid sample on a streaming transform.
            match unsafe { self.t.ProcessInput(0, &sample, 0) } {
                Ok(()) => break,
                Err(e) if e.code() == MF_E_NOTACCEPTING && attempt == 0 => self.pull(&mut out)?,
                Err(e) => return Err(failed("decoding", e)),
            }
        }
        self.pull(&mut out)?;
        Ok(out)
    }

    /// The pictures still held (end of the stream); the decoder takes more input afterwards.
    pub fn flush(&mut self) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        // SAFETY: plain messages to a streaming transform.
        unsafe {
            self.t.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0).map_err(|e| failed("ending the stream", e))?;
            self.t.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0).map_err(|e| failed("draining", e))?;
        }
        self.pull(&mut out)?;
        // SAFETY: as above.
        unsafe { self.t.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0) }.map_err(|e| failed("restarting the stream", e))?;
        Ok(out)
    }

    /// Drop everything held (a seek); decoding restarts at the next sync point.
    pub fn reset(&mut self) {
        // SAFETY: plain messages to a streaming transform.
        unsafe {
            let _ = self.t.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = self.t.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }
    }

    /// Every picture the transform has ready.
    fn pull(&mut self, out: &mut Vec<Picture>) -> Result<()> {
        // A drain gives back at most the decoded picture buffer; the bound stops a transform that
        // never says "need more input".
        for _ in 0..256 {
            let ours = if self.provides { None } else { Some(output_sample(self.out_size)?) };
            let mut bufs = [MFT_OUTPUT_DATA_BUFFER { dwStreamID: 0, pSample: ManuallyDrop::new(ours), dwStatus: 0, pEvents: ManuallyDrop::new(None) }];
            let mut status = 0u32;
            // SAFETY: one output buffer for the one output stream; the sample (ours or the
            // transform's, AddRef'd for us) and the events are taken back below and released once.
            let r = unsafe { self.t.ProcessOutput(0, &mut bufs, &mut status) };
            let [b] = bufs;
            let sample = ManuallyDrop::into_inner(b.pSample);
            drop(ManuallyDrop::into_inner(b.pEvents));
            match r {
                Ok(()) => {
                    if let Some(s) = sample {
                        out.push(self.picture(&s)?);
                    }
                }
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => self.set_output(false)?,
                Err(e) => return Err(failed("reading a decoded picture", e)),
            }
        }
        Err(Error(format!("{}: the decoder kept returning pictures", self.name)))
    }

    /// Copy a decoded sample to host memory as planar planes.
    fn picture(&self, s: &IMFSample) -> Result<Picture> {
        if !self.output_ok {
            return Err(Error(format!("{}: pictures came in another format than {}", self.name, self.format_name())));
        }
        // SAFETY: plain queries on a valid sample.
        let pts = unsafe { s.GetSampleTime() }.unwrap_or(0);
        // SAFETY: as above.
        let buf: IMFMediaBuffer = unsafe { s.GetBufferByIndex(0) }.map_err(|e| failed("reading the picture", e))?;
        let bits = self.cfg.bits;
        let mut rows = self.frame.1 as usize;
        let mut hardware = false;
        if let Ok(dx) = buf.cast::<IMFDXGIBuffer>() {
            hardware = true;
            let mut tex: *mut c_void = std::ptr::null_mut();
            // SAFETY: asks the buffer for its texture; on success `tex` holds a reference we own.
            if unsafe { dx.GetResource(&ID3D11Texture2D::IID, &mut tex) }.is_ok() && !tex.is_null() {
                // SAFETY: `tex` is an AddRef'd ID3D11Texture2D (the IID asked for); `from_raw`
                // takes over that reference and releases it on drop.
                let tex = unsafe { ID3D11Texture2D::from_raw(tex) };
                let mut d = D3D11_TEXTURE2D_DESC::default();
                // SAFETY: a plain query into a local.
                unsafe { tex.GetDesc(&mut d) };
                if d.Height > 0 {
                    rows = d.Height as usize;
                }
            }
        }
        let planes = if let Ok(b2) = buf.cast::<IMF2DBuffer2>() {
            let (mut scan0, mut pitch, mut start, mut len) = (std::ptr::null_mut(), 0i32, std::ptr::null_mut(), 0u32);
            // SAFETY: locks the buffer for reading; out-pointers to locals. Unlocked below.
            unsafe { b2.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut scan0, &mut pitch, &mut start, &mut len) }.map_err(|e| failed("reading the picture", e))?;
            let copied = (|| {
                let (s0, st) = (scan0 as usize, start as usize);
                if scan0.is_null() || start.is_null() || pitch <= 0 || s0 < st {
                    return Err("Media Foundation: unusable picture layout".to_string());
                }
                let avail = (st + len as usize).checked_sub(s0).ok_or("Media Foundation: unusable picture layout")?;
                // SAFETY: Lock2DSize locked `len` bytes from `start`, and `scan0` lies inside
                // them: `avail` bytes from it stay readable until the unlock below.
                let data = unsafe { std::slice::from_raw_parts(scan0 as *const u8, avail) };
                planes::from_semi_planar(data, pitch as usize, rows, self.cfg.crop, bits)
            })();
            // SAFETY: unlocks the lock taken above.
            let _ = unsafe { b2.Unlock2D() };
            copied.map_err(Error)?
        } else {
            let (mut p, mut cur) = (std::ptr::null_mut(), 0u32);
            // SAFETY: locks the buffer for reading; out-pointers to locals. Unlocked below.
            unsafe { buf.Lock(&mut p, None, Some(&mut cur)) }.map_err(|e| failed("reading the picture", e))?;
            let bytes = if bits > 8 { 2 } else { 1 };
            let pitch = self.stride.map_or(self.frame.0 as usize * bytes, |s| s as usize);
            let copied = if p.is_null() {
                Err("Media Foundation: empty picture".to_string())
            } else {
                // SAFETY: Lock returned `cur` valid bytes from `p`, readable until the unlock below.
                let data = unsafe { std::slice::from_raw_parts(p as *const u8, cur as usize) };
                planes::from_semi_planar(data, pitch, self.frame.1 as usize, self.cfg.crop, bits)
            };
            // SAFETY: unlocks the lock taken above.
            let _ = unsafe { buf.Unlock() };
            copied.map_err(Error)?
        };
        Ok(Picture { width: self.cfg.crop.width, height: self.cfg.crop.height, bit_depth: bits, planes, pts, hardware })
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: taken once, here; the fields are not used again.
        let (t, activate) = unsafe { (ManuallyDrop::take(&mut self.t), ManuallyDrop::take(&mut self.activate)) };
        let c = Closing { t, activate, shared: self.shared.clone() };
        let (done, wait) = std::sync::mpsc::channel::<()>();
        // Without a thread to spare the closure, and with it the last references, just goes.
        let started = std::thread::Builder::new().name("mf-close".into()).spawn(move || {
            c.close();
            drop(done);
        });
        if started.is_ok() {
            // It answers by hanging up.
            let _ = wait.recv_timeout(CLOSE_WAIT);
        }
    }
}

/// An input sample holding a copy of `data`.
fn input_sample(data: &[u8], pts: i64) -> Result<IMFSample> {
    let len = u32::try_from(data.len()).map_err(|_| Error("Media Foundation: access unit too large".into()))?;
    // SAFETY: creates a memory buffer and a sample; the copy writes `data.len()` bytes into a
    // buffer whose locked length is checked to hold them.
    unsafe {
        let buf = MFCreateMemoryBuffer(len).map_err(|e| failed("allocating a sample", e))?;
        let (mut p, mut max) = (std::ptr::null_mut(), 0u32);
        buf.Lock(&mut p, Some(&mut max), None).map_err(|e| failed("allocating a sample", e))?;
        if p.is_null() || max < len {
            let _ = buf.Unlock();
            return Err(Error("Media Foundation: sample buffer too small".into()));
        }
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        buf.Unlock().map_err(|e| failed("allocating a sample", e))?;
        buf.SetCurrentLength(len).map_err(|e| failed("allocating a sample", e))?;
        let s = MFCreateSample().map_err(|e| failed("allocating a sample", e))?;
        s.AddBuffer(&buf).map_err(|e| failed("allocating a sample", e))?;
        s.SetSampleTime(pts).map_err(|e| failed("allocating a sample", e))?;
        Ok(s)
    }
}

/// An empty output sample of `size` bytes (for transforms that don't allocate their own).
fn output_sample(size: u32) -> Result<IMFSample> {
    // SAFETY: creates a memory buffer and a sample; plain calls.
    unsafe {
        let buf = MFCreateMemoryBuffer(size.max(1)).map_err(|e| failed("allocating a picture", e))?;
        let s = MFCreateSample().map_err(|e| failed("allocating a picture", e))?;
        s.AddBuffer(&buf).map_err(|e| failed("allocating a picture", e))?;
        Ok(s)
    }
}
