//! NVENC (`nvEncodeAPI64.dll`, part of every NVIDIA driver): H.264, HEVC and AV1 encoding from
//! planar 4:2:0 frames in host memory. Synchronous mode on the shared CUDA context; frames are
//! uploaded into pitched device buffers registered with the encoder.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;
use std::time::Duration;

use libloading::Library;

use crate::blob::{Blob, Fields, Guid};
use crate::cuda::{Cuda, DeviceBuf, HostBuf, Lease, Site};
use crate::layout::enc as L;
use crate::recover::{Kind, Use};
use crate::wait::{Event, Waited};
use crate::{Error, Result};

/// A codec NVENC can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncCodec {
    H264,
    Hevc,
    Av1,
}

impl EncCodec {
    /// Every codec, and the names `EFFECTCRAFT_NVCODEC_DENY` uses for them.
    pub const ALL: [EncCodec; 3] = [EncCodec::H264, EncCodec::Hevc, EncCodec::Av1];

    pub fn name(self) -> &'static str {
        match self {
            EncCodec::H264 => "h264",
            EncCodec::Hevc => "hevc",
            EncCodec::Av1 => "av1",
        }
    }

    /// Why NVENC isn't used for this codec on a GPU without its encoder (the
    /// export's note, the Output Module's Encoder row and the Render Queue say the same).
    pub fn missing_reason(self) -> String {
        let label = match self {
            EncCodec::H264 => "H.264",
            EncCodec::Hevc => "HEVC",
            EncCodec::Av1 => "AV1",
        };
        format!("this GPU's NVENC has no {label} encoder")
    }

    fn guid(self) -> Guid {
        Guid::from_bytes(match self {
            EncCodec::H264 => L::CODEC_H264,
            EncCodec::Hevc => L::CODEC_HEVC,
            EncCodec::Av1 => L::CODEC_AV1,
        })
    }
}

/// Rate control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    /// Variable bitrate: target and peak in kbit/s.
    Vbr { kbps: u32, max_kbps: u32 },
    /// Constant quality: NVENC's target quality level (1–51, AV1 1–63; lower is better).
    Quality(u8),
}

/// What to encode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncConfig {
    pub codec: EncCodec,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    /// 10-bit output (HEVC Main 10, AV1 10-bit); input samples are 10-bit too.
    pub ten_bit: bool,
    pub rate: Rate,
    /// Frames between key frames (≥ 1).
    pub keyint: u32,
    /// B-frames between reference frames (clamped to what the GPU supports for the codec).
    pub bframes: u32,
    /// two-pass rate control (the first pass at quarter resolution) for
    /// [`Rate::Vbr`]; `false` keeps the preset's setting. Constant quality ignores it.
    pub multi_pass: bool,
}

/// One planar 4:2:0 picture: `y` is `width × height`, `u` / `v` are
/// `ceil(width / 2) × ceil(height / 2)`, tightly packed.
pub enum Picture<'a> {
    Yuv8 {
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
    },
    /// 10-bit samples in the low bits of each `u16`.
    Yuv10 {
        y: &'a [u16],
        u: &'a [u16],
        v: &'a [u16],
    },
}

/// An encoded picture in decode order: Annex-B (H.264 / HEVC) or low-overhead OBUs (AV1).
#[derive(Clone, Debug)]
pub struct EncPacket {
    pub data: Vec<u8>,
    /// The `pts` the picture was submitted with.
    pub pts: u64,
    pub key: bool,
}

// ------------------------------------------------------------------ the library

type GetMaxVersion = unsafe extern "system" fn(*mut u32) -> i32;
type CreateInstance = unsafe extern "system" fn(*mut c_void) -> i32;
type OpenSessionEx = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
type GetCaps = unsafe extern "system" fn(*mut c_void, Guid, *mut c_void, *mut i32) -> i32;
type GetPresetConfigEx = unsafe extern "system" fn(*mut c_void, Guid, Guid, u32, *mut c_void) -> i32;
type WithParams = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type Destroy = unsafe extern "system" fn(*mut c_void) -> i32;
type GetLastError = unsafe extern "system" fn(*mut c_void) -> *const c_char;
/// `NvEncGetEncodeGUIDCount(void *encoder, uint32_t *encodeGUIDCount)`.
type GetEncodeGuidCount = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
/// `NvEncGetEncodeGUIDs(void *encoder, GUID *GUIDs, uint32_t guidArraySize, uint32_t *GUIDCount)`.
type GetEncodeGuids = unsafe extern "system" fn(*mut c_void, *mut Guid, u32, *mut u32) -> i32;

struct Api {
    _lib: Library,
    open: OpenSessionEx,
    caps: GetCaps,
    preset: GetPresetConfigEx,
    initialize: WithParams,
    create_bitstream: WithParams,
    destroy_bitstream: WithParams,
    register: WithParams,
    unregister: WithParams,
    map: WithParams,
    unmap: WithParams,
    encode: WithParams,
    lock: WithParams,
    unlock: WithParams,
    sequence: WithParams,
    destroy: Destroy,
    last_error: GetLastError,
    guid_count: GetEncodeGuidCount,
    guids: GetEncodeGuids,
    /// `nvEncRegisterAsyncEvent` / `nvEncUnregisterAsyncEvent` (asynchronous mode).
    register_event: Option<WithParams>,
    unregister_event: Option<WithParams>,
}

// SAFETY: the function table is immutable driver entry points.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| load().map_err(|e| e.0)).as_ref().map_err(|e| Error(e.clone()))
}

fn load() -> Result<Api> {
    // SAFETY: loading the driver's NVENC library, as every NVENC application does.
    let lib = unsafe { Library::new("nvEncodeAPI64.dll") }.map_err(|e| Error(format!("no NVENC (nvEncodeAPI64.dll): {e}")))?;
    // SAFETY: both signatures are from nvEncodeAPI.h.
    let (max_version, create) = unsafe {
        let a = lib.get::<GetMaxVersion>(b"NvEncodeAPIGetMaxSupportedVersion\0").map_err(|e| Error(e.to_string()))?;
        let b = lib.get::<CreateInstance>(b"NvEncodeAPICreateInstance\0").map_err(|e| Error(e.to_string()))?;
        (*a, *b)
    };
    let mut v = 0u32;
    // SAFETY: valid out-pointer.
    let r = unsafe { max_version(&mut v) };
    let need = (L::API_MAJOR << 4) | L::API_MINOR;
    if r != 0 || v < need {
        return Err(Error(format!(
            "the NVIDIA driver supports NVENC API {}.{}; {}.{} is needed (update the driver)",
            v >> 4,
            v & 0xf,
            L::API_MAJOR,
            L::API_MINOR
        )));
    }
    let mut list = Blob::<{ L::FN_LIST_SIZE }>::zeroed();
    list.set_u32(0, L::FN_LIST_VER);
    // SAFETY: the function list is the size and version the header defines.
    let r = unsafe { create(list.as_ptr()) };
    if r != 0 {
        return Err(Error(format!("NvEncodeAPICreateInstance failed ({r})")));
    }
    /// Read the function pointer at `off`.
    ///
    /// # Safety
    /// `T` must be the signature of the entry at `off`.
    unsafe fn f<T: Copy>(list: &Blob<{ L::FN_LIST_SIZE }>, off: usize) -> Result<T> {
        let p = list.ptr_at(off);
        if p.is_null() {
            return Err(Error(format!("NVENC function at {off} missing")));
        }
        // SAFETY: a non-null entry of the function list has the signature the caller names;
        // `T` is a function pointer type of the same size as a pointer.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
    // SAFETY: each type matches the corresponding nvEncodeAPI.h prototype.
    unsafe {
        Ok(Api {
            open: f(&list, L::FN_OPEN_SESSION_EX)?,
            caps: f(&list, L::FN_GET_CAPS)?,
            preset: f(&list, L::FN_GET_PRESET_CONFIG_EX)?,
            initialize: f(&list, L::FN_INITIALIZE)?,
            create_bitstream: f(&list, L::FN_CREATE_BITSTREAM)?,
            destroy_bitstream: f(&list, L::FN_DESTROY_BITSTREAM)?,
            register: f(&list, L::FN_REGISTER_RESOURCE)?,
            unregister: f(&list, L::FN_UNREGISTER_RESOURCE)?,
            map: f(&list, L::FN_MAP_INPUT)?,
            unmap: f(&list, L::FN_UNMAP_INPUT)?,
            encode: f(&list, L::FN_ENCODE_PICTURE)?,
            lock: f(&list, L::FN_LOCK_BITSTREAM)?,
            unlock: f(&list, L::FN_UNLOCK_BITSTREAM)?,
            sequence: f(&list, L::FN_GET_SEQUENCE_PARAMS)?,
            destroy: f(&list, L::FN_DESTROY_ENCODER)?,
            last_error: f(&list, L::FN_GET_LAST_ERROR)?,
            guid_count: f(&list, L::FN_GET_ENCODE_GUID_COUNT)?,
            guids: f(&list, L::FN_GET_ENCODE_GUIDS)?,
            register_event: f(&list, L::FN_REGISTER_ASYNC_EVENT).ok(),
            unregister_event: f(&list, L::FN_UNREGISTER_ASYNC_EVENT).ok(),
            _lib: lib,
        })
    }
}

/// Whether NVENC can be used at all (driver, GPU and API version). not after CUDA
/// faults turned the hardware codecs off for the process.
pub fn encoder_available() -> Result<()> {
    if let Some(why) = Cuda::get()?.off() {
        return Err(Error(format!("CUDA: hardware codecs are off for this session: {why}")));
    }
    api().map(|_| ())
}

/// An NVENC session on the shared CUDA context (the caller has entered it).
fn open_session(api: &Api, cuda: &Cuda) -> Result<*mut c_void> {
    let mut open = Blob::<{ L::OPEN_SIZE }>::zeroed();
    open.set_u32(0, L::OPEN_VER);
    open.set_u32(L::OPEN_DEVICE_TYPE, L::DEVICE_TYPE_CUDA);
    open.set_ptr(L::OPEN_DEVICE, cuda.context());
    open.set_u32(L::OPEN_API_VERSION, L::API_VERSION);
    let mut enc: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid parameter block and out-pointer.
    let r = unsafe { (api.open)(open.as_ptr(), &mut enc) };
    if r != 0 || enc.is_null() {
        return Err(Error(format!("NVENC session failed to open ({r}); the GPU may be out of encoder sessions")));
    }
    Ok(enc)
}

/// The codecs this GPU's NVENC encodes (`NvEncGetEncodeGUIDs` on a short
/// session, asked once per process: Turing has no AV1), less those `EFFECTCRAFT_NVCODEC_DENY`
/// names ([`crate::denied`]).
pub fn encode_codecs() -> Result<Vec<EncCodec>> {
    // Only an answer is kept: a query that failed (a CUDA fault not yet recovered
    // from) is asked again next time instead of for the rest of the session.
    static CODECS: OnceLock<Vec<EncCodec>> = OnceLock::new();
    let all = match CODECS.get() {
        Some(all) => all.clone(),
        None => {
            let all = query_codecs()?;
            CODECS.get_or_init(|| all).clone()
        }
    };
    Ok(all.into_iter().filter(|c| !crate::denied(c.name())).collect())
}

fn query_codecs() -> Result<Vec<EncCodec>> {
    let cuda = Cuda::get()?;
    let api = api()?;
    let _g = cuda.enter()?;
    let enc = open_session(api, cuda)?;
    let mut n = 0u32;
    // SAFETY: valid session and out-pointer.
    let r = unsafe { (api.guid_count)(enc, &mut n) };
    let mut guids = vec![Guid::from_bytes([0; 16]); n.min(64) as usize];
    let mut got = 0u32;
    // SAFETY: `guids` holds as many GUIDs as the size passed; valid session and out-pointer.
    let r2 = if r == 0 { unsafe { (api.guids)(enc, guids.as_mut_ptr(), guids.len() as u32, &mut got) } } else { r };
    // SAFETY: the session opened above is destroyed once.
    unsafe { (api.destroy)(enc) };
    if r2 != 0 {
        return Err(Error(format!("NVENC codec query failed ({r2})")));
    }
    guids.truncate(got as usize);
    Ok(EncCodec::ALL.into_iter().filter(|c| guids.contains(&c.guid())).collect())
}

// ------------------------------------------------------------------ the encoder

struct Slot {
    buf: DeviceBuf,
    registered: *mut c_void,
    bitstream: *mut c_void,
    /// Mapped input while the picture is in flight.
    mapped: *mut c_void,
    pts: u64,
    /// Signaled when this slot's picture is encoded (asynchronous mode).
    event: Option<Event>,
}

/// An NVENC session.
pub struct Encoder {
    api: &'static Api,
    cuda: &'static Cuda,
    enc: *mut c_void,
    cfg: EncConfig,
    slots: Vec<Slot>,
    /// Slots submitted but not yet read back, in submission order.
    pending: VecDeque<usize>,
    next_slot: usize,
    frame_idx: u32,
    staging: Vec<u8>,
    /// The staging picture in page-locked memory (uploads at full DMA speed), when the
    /// driver gives it; `staging` otherwise.
    pinned: Option<HostBuf>,
    header: Vec<u8>,
    /// Temporal AQ is on (the GPU reports it for the codec).
    temporal_aq: bool,
    /// The look-ahead depth this session runs ([`Tune`]).
    lookahead: usize,
    flushed: bool,
    /// A driver call failed mid-picture: the slots' state is unknown, so the session refuses
    /// further pictures (a reused slot could still be mapped or read by the encoder).
    failed: bool,
    /// A picture never finished ([`crate::wait`]): the session and its buffers are
    /// left alone when dropped (ending or destroying it would wait on the stalled GPU too).
    stalled: bool,
    /// The end-of-stream picture's event in NVENC's asynchronous mode (each slot's
    /// picture has its own, waited on with a deadline before its bitstream is locked). Without
    /// the mode (a GPU that doesn't offer it) the lock blocks as before.
    flush_event: Option<Event>,
    /// Counts the session in its context generation: no reset while it is open
    /// (its page-locked picture is written outside any driver call). Declared last, so it is
    /// released after `Drop` ran and the buffers were freed.
    lease: Lease,
}

// SAFETY: the session is only used through `&mut self`, with the CUDA context pushed around
// every call, so it never runs on two threads at once.
unsafe impl Send for Encoder {}

impl Encoder {
    /// Open a session for `cfg`. `Err` when the GPU can't encode it (codec, size, bit depth).
    pub fn new(cfg: EncConfig) -> Result<Encoder> {
        let cuda = Cuda::get()?;
        let api = api()?;
        if cfg.width < 2 || cfg.height < 2 || !cfg.width.is_multiple_of(2) || !cfg.height.is_multiple_of(2) {
            return Err(Error(format!("NVENC needs even frame sizes ({}×{})", cfg.width, cfg.height)));
        }
        if cfg.ten_bit && cfg.codec == EncCodec::H264 {
            return Err(Error("10-bit H.264 is not supported by NVENC".into()));
        }
        // After a CUDA fault it opens once the context is reset ([`Cuda::open`]).
        let epoch = cuda.open()?;
        let lease = cuda.lease(epoch, Kind::Encoder)?;
        let _g = cuda.enter_at(epoch, Use::Work)?;
        let enc = open_session(api, cuda)?; // shared with `encode_codecs`
        let mut e = Encoder {
            api,
            cuda,
            enc,
            cfg,
            slots: Vec::new(),
            pending: VecDeque::new(),
            next_slot: 0,
            frame_idx: 0,
            staging: Vec::new(),
            pinned: None,
            header: Vec::new(),
            temporal_aq: false,
            lookahead: LOOKAHEAD,
            stalled: false,
            flush_event: None,
            flushed: false,
            failed: false,
            lease,
        };
        e.init()?;
        Ok(e)
    }

    fn err(&self, what: &str, r: i32) -> Error {
        // SAFETY: returns a static or session-owned C string (or null).
        let msg = unsafe {
            let p = (self.api.last_error)(self.enc);
            if p.is_null() { String::new() } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        Error(format!("NVENC {what} failed ({r}){}", if msg.is_empty() { String::new() } else { format!(": {msg}") }))
    }

    fn cap(&self, cap: u32) -> i32 {
        let mut p = Blob::<{ L::CAPS_SIZE }>::zeroed();
        p.set_u32(0, L::CAPS_VER);
        p.set_u32(L::CAPS_QUERY, cap);
        let mut v = 0i32;
        // SAFETY: valid session, parameter block and out-pointer.
        let r = unsafe { (self.api.caps)(self.enc, self.cfg.codec.guid(), p.as_ptr(), &mut v) };
        if r == 0 { v } else { 0 }
    }

    fn init(&mut self) -> Result<()> {
        let tune = Tune::from_env().for_codec(self.cfg.codec);
        let c = tune.config(self.cfg);
        let (wmin, hmin, wmax, hmax) = (self.cap(L::CAPS_WIDTH_MIN), self.cap(L::CAPS_HEIGHT_MIN), self.cap(L::CAPS_WIDTH_MAX), self.cap(L::CAPS_HEIGHT_MAX));
        if wmax > 0 && (c.width as i32 > wmax || c.height as i32 > hmax || (c.width as i32) < wmin || (c.height as i32) < hmin) {
            return Err(Error(format!("{}×{} is outside what this GPU's NVENC encodes ({wmin}×{hmin} to {wmax}×{hmax})", c.width, c.height)));
        }
        if c.ten_bit && self.cap(L::CAPS_SUPPORT_10BIT) == 0 {
            return Err(Error("this GPU's NVENC can't encode 10-bit".into()));
        }
        let bframes = bframes_for(&c, self.cap(L::CAPS_NUM_MAX_BFRAMES));
        let temporal_aq = tune.temporal_aq && self.cap(L::CAPS_SUPPORT_TEMPORAL_AQ) > 0;

        let preset = Guid::from_bytes(tune.preset_guid());
        let mut pc = Blob::<{ L::PRESET_SIZE }>::zeroed();
        pc.set_u32(0, L::PRESET_VER);
        pc.set_u32(L::PRESET_CFG, L::CONFIG_VER);
        // SAFETY: valid session and parameter block.
        let r = unsafe { (self.api.preset)(self.enc, c.codec.guid(), preset, tune.tuning(c.codec), pc.as_ptr()) };
        if r != 0 {
            return Err(self.err("preset query", r));
        }
        let mut cfg = Blob::<{ L::CONFIG_SIZE }>::zeroed();
        cfg.put(0, pc.0.get(L::PRESET_CFG..L::PRESET_CFG + L::CONFIG_SIZE).unwrap_or(&[]));
        cfg.set_u32(0, L::CONFIG_VER);
        cfg.set_u32(L::RC_VERSION, L::RC_PARAMS_VER);
        let profile = match (c.codec, c.ten_bit) {
            (EncCodec::H264, _) => L::PROFILE_H264_HIGH,
            (EncCodec::Hevc, false) => L::PROFILE_HEVC_MAIN,
            (EncCodec::Hevc, true) => L::PROFILE_HEVC_MAIN10,
            (EncCodec::Av1, _) => L::PROFILE_AV1_MAIN,
        };
        cfg.put(L::CFG_PROFILE_GUID, &profile);
        let keyint = c.keyint.max(1);
        cfg.set_u32(L::CFG_GOP_LENGTH, keyint);
        cfg.set_i32(L::CFG_FRAME_INTERVAL_P, bframes as i32 + 1);
        cfg.set_u32(L::RC_MODE, L::RC_VBR);
        match c.rate {
            Rate::Vbr { kbps, max_kbps } => {
                cfg.set_u32(L::RC_AVERAGE_BITRATE, kbps.saturating_mul(1000));
                cfg.set_u32(L::RC_MAX_BITRATE, max_kbps.max(kbps).saturating_mul(1000));
                cfg.set_u32(L::RC_VBV_BUFFER_SIZE, max_kbps.max(kbps).saturating_mul(1000));
                cfg.set_u32(L::RC_VBV_INITIAL_DELAY, max_kbps.max(kbps).saturating_mul(1000));
                cfg.set_u8(L::RC_TARGET_QUALITY, 0);
            }
            Rate::Quality(q) => {
                cfg.set_u32(L::RC_AVERAGE_BITRATE, 0);
                cfg.set_u32(L::RC_MAX_BITRATE, 0);
                cfg.set_u32(L::RC_VBV_BUFFER_SIZE, 0);
                cfg.set_u32(L::RC_VBV_INITIAL_DELAY, 0);
                cfg.set_u8(L::RC_TARGET_QUALITY, q.clamp(1, if c.codec == EncCodec::Av1 { 63 } else { 51 }));
                cfg.set_u8(L::RC_TARGET_QUALITY_LSB, 0);
            }
        }
        cfg.set_bits(L::RC_ENABLE_AQ, u32::from(tune.spatial_aq));
        cfg.set_bits(L::RC_ENABLE_LOOKAHEAD, u32::from(tune.lookahead > 0));
        cfg.set_u16(L::RC_LOOKAHEAD_DEPTH, tune.lookahead as u16);
        rc_extras(&mut cfg, &c, temporal_aq);
        let depth = if c.ten_bit { L::BIT_DEPTH_10 } else { L::BIT_DEPTH_8 };
        let vui = |cfg: &mut Blob<{ L::CONFIG_SIZE }>, base: usize| {
            cfg.set_u32(base + L::VUI_VIDEO_SIGNAL_TYPE_PRESENT, 1);
            cfg.set_u32(base + L::VUI_VIDEO_FORMAT, L::VUI_FORMAT_UNSPECIFIED);
            cfg.set_u32(base + L::VUI_FULL_RANGE, 0);
            cfg.set_u32(base + L::VUI_COLOUR_DESCRIPTION_PRESENT, 1);
            cfg.set_u32(base + L::VUI_COLOUR_PRIMARIES, L::VUI_PRIMARIES_BT709);
            cfg.set_u32(base + L::VUI_TRANSFER, L::VUI_TRANSFER_BT709);
            cfg.set_u32(base + L::VUI_MATRIX, L::VUI_MATRIX_BT709);
        };
        match c.codec {
            EncCodec::H264 => {
                cfg.set_u32(L::H264_IDR_PERIOD, keyint);
                cfg.set_u32(L::H264_CHROMA_FORMAT_IDC, 1);
                cfg.set_u32(L::H264_BFRAME_REF, L::BFRAME_REF_DISABLED);
                cfg.set_u32(L::H264_OUTPUT_BIT_DEPTH, L::BIT_DEPTH_8);
                cfg.set_u32(L::H264_INPUT_BIT_DEPTH, L::BIT_DEPTH_8);
                cfg.set_bits(L::H264_REPEAT_SPSPPS, 0);
                cfg.set_bits(L::H264_OUTPUT_AUD, 0);
                vui(&mut cfg, L::H264_VUI);
            }
            EncCodec::Hevc => {
                cfg.set_u32(L::HEVC_IDR_PERIOD, keyint);
                cfg.set_bits(L::HEVC_CHROMA_FORMAT_IDC, 1);
                cfg.set_u32(L::HEVC_BFRAME_REF, L::BFRAME_REF_DISABLED);
                cfg.set_u32(L::HEVC_OUTPUT_BIT_DEPTH, depth);
                cfg.set_u32(L::HEVC_INPUT_BIT_DEPTH, depth);
                cfg.set_bits(L::HEVC_REPEAT_SPSPPS, 0);
                cfg.set_bits(L::HEVC_OUTPUT_AUD, 0);
                vui(&mut cfg, L::HEVC_VUI);
            }
            EncCodec::Av1 => {
                cfg.set_u32(L::AV1_IDR_PERIOD, keyint);
                cfg.set_bits(L::AV1_CHROMA_FORMAT_IDC, 1);
                cfg.set_u32(L::AV1_BFRAME_REF, L::BFRAME_REF_DISABLED);
                cfg.set_u32(L::AV1_OUTPUT_BIT_DEPTH, depth);
                cfg.set_u32(L::AV1_INPUT_BIT_DEPTH, depth);
                cfg.set_u32(L::AV1_COLOR_PRIMARIES, L::VUI_PRIMARIES_BT709);
                cfg.set_u32(L::AV1_TRANSFER, L::VUI_TRANSFER_BT709);
                cfg.set_u32(L::AV1_MATRIX, L::VUI_MATRIX_BT709);
                cfg.set_u32(L::AV1_COLOR_RANGE, 0);
                cfg.set_bits(L::AV1_ANNEXB, 0);
                cfg.set_bits(L::AV1_DISABLE_SEQ_HDR, 0);
                cfg.set_bits(L::AV1_REPEAT_SEQ_HDR, 1);
            }
        }

        let mut init = Blob::<{ L::INIT_SIZE }>::zeroed();
        init.set_u32(0, L::INIT_VER);
        init.put(L::INIT_ENCODE_GUID, &codec_bytes(c.codec));
        init.put(L::INIT_PRESET_GUID, &tune.preset_guid());
        init.set_u32(L::INIT_WIDTH, c.width);
        init.set_u32(L::INIT_HEIGHT, c.height);
        init.set_u32(L::INIT_DAR_WIDTH, c.width);
        init.set_u32(L::INIT_DAR_HEIGHT, c.height);
        init.set_u32(L::INIT_FRAME_RATE_NUM, c.fps_num.max(1));
        init.set_u32(L::INIT_FRAME_RATE_DEN, c.fps_den.max(1));
        // Asynchronous mode where the GPU offers it (picture waits with a deadline).
        let async_mode = self.cap(L::CAPS_ASYNC_ENCODE) != 0 && self.api.register_event.is_some() && self.api.unregister_event.is_some() && !sync_only();
        init.set_u32(L::INIT_ENABLE_ASYNC, u32::from(async_mode));
        init.set_u32(L::INIT_ENABLE_PTD, 1);
        init.set_ptr(L::INIT_ENCODE_CONFIG, cfg.as_ptr());
        init.set_u32(L::INIT_MAX_WIDTH, c.width);
        init.set_u32(L::INIT_MAX_HEIGHT, c.height);
        init.set_u32(L::INIT_TUNING, tune.tuning(c.codec));
        // SAFETY: valid session; `init` points at `cfg`, which outlives the call.
        let r = unsafe { (self.api.initialize)(self.enc, init.as_ptr()) };
        if r != 0 {
            return Err(self.err("initialize", r));
        }
        if async_mode {
            self.flush_event = Some(self.new_event()?);
        }

        // Input surfaces: every picture NVENC may hold back (B-frames, look-ahead) plus spares.
        let bytes = if c.ten_bit { 2 } else { 1 };
        let fmt = if c.ten_bit { L::BUFFER_FORMAT_YUV420_10BIT } else { L::BUFFER_FORMAT_NV12 };
        for _ in 0..(bframes as usize + tune.lookahead + 4) {
            let buf = self.cuda.alloc_pitch(c.width as usize * bytes, c.height as usize * 3 / 2)?;
            let mut reg = Blob::<{ L::REGISTER_SIZE }>::zeroed();
            reg.set_u32(0, L::REGISTER_VER);
            reg.set_u32(L::REG_RESOURCE_TYPE, L::RESOURCE_TYPE_CUDADEVICEPTR);
            reg.set_u32(L::REG_WIDTH, c.width);
            reg.set_u32(L::REG_HEIGHT, c.height);
            reg.set_u32(L::REG_PITCH, buf.pitch as u32);
            reg.set_u64(L::REG_RESOURCE, buf.ptr);
            reg.set_u32(L::REG_BUFFER_FORMAT, fmt);
            reg.set_u32(L::REG_BUFFER_USAGE, L::BUFFER_USAGE_INPUT_IMAGE);
            // SAFETY: valid session and parameter block; `buf` stays allocated while registered.
            let r = unsafe { (self.api.register)(self.enc, reg.as_ptr()) };
            if r != 0 {
                return Err(self.err("register input", r));
            }
            let registered = reg.ptr_at(L::REG_REGISTERED);
            let mut bs = Blob::<{ L::BITSTREAM_SIZE }>::zeroed();
            bs.set_u32(0, L::BITSTREAM_VER);
            // SAFETY: valid session and parameter block.
            let r = unsafe { (self.api.create_bitstream)(self.enc, bs.as_ptr()) };
            let bitstream = bs.ptr_at(L::BITSTREAM_BUFFER);
            // Pushed before the error check so Drop unregisters `registered`.
            self.slots.push(Slot {
                buf,
                registered,
                bitstream: if r == 0 { bitstream } else { std::ptr::null_mut() },
                mapped: std::ptr::null_mut(),
                pts: 0,
                event: None,
            });
            if r != 0 {
                return Err(self.err("create bitstream buffer", r));
            }
            if async_mode {
                let ev = self.new_event()?;
                if let Some(s) = self.slots.last_mut() {
                    s.event = Some(ev);
                }
            }
        }

        let mut out = vec![0u8; L::MAX_SEQ_HDR_LEN as usize];
        let mut size = 0u32;
        let mut sp = Blob::<{ L::SEQ_SIZE }>::zeroed();
        sp.set_u32(0, L::SEQ_VER);
        sp.set_u32(L::SEQ_IN_BUFFER_SIZE, out.len() as u32);
        sp.set_ptr(L::SEQ_BUFFER, out.as_mut_ptr().cast());
        sp.set_ptr(L::SEQ_OUT_SIZE, (&mut size as *mut u32).cast());
        // SAFETY: the buffer and size pointer outlive the call.
        let r = unsafe { (self.api.sequence)(self.enc, sp.as_ptr()) };
        if r != 0 {
            return Err(self.err("sequence parameters", r));
        }
        out.truncate(size as usize);
        self.header = out;
        self.cfg.keyint = c.keyint;
        self.cfg.bframes = bframes;
        self.temporal_aq = temporal_aq;
        self.lookahead = tune.lookahead;
        // page-locked staging (a pageable source is copied once more by the driver).
        self.pinned = self.cuda.alloc_host(self.staging_len()).ok();
        Ok(())
    }

    /// A completion event registered with the session (asynchronous mode).
    fn new_event(&self) -> Result<Event> {
        let ev = Event::new().ok_or_else(|| Error("NVENC: no completion event (CreateEvent failed)".into()))?;
        let Some(register) = self.api.register_event else { return Err(Error("NVENC: no async event registration".into())) };
        let mut p = Blob::<{ L::EVENT_SIZE }>::zeroed();
        p.set_u32(0, L::EVENT_VER);
        p.set_ptr(L::EVENT_COMPLETION, ev.handle());
        // SAFETY: valid session and parameter block; the event stays open until unregistered (Drop).
        let r = unsafe { register(self.enc, p.as_ptr()) };
        if r != 0 {
            return Err(self.err("register completion event", r));
        }
        Ok(ev)
    }

    /// Bytes of one NV12 / P010 picture in host memory.
    fn staging_len(&self) -> usize {
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        w * if self.cfg.ten_bit { 2 } else { 1 } * (h + h.div_ceil(2))
    }

    /// The next picture, in host memory, for [`Encoder::encode_staged`]: NV12 (8-bit) or
    /// P010 (10-bit, each sample `<< 6`, little-endian): `height` rows of `width` luma samples,
    /// then `ceil(height / 2)` rows of `width / 2` interleaved Cb Cr pairs. The caller fills
    /// every byte (it holds the previous picture).
    pub fn staging(&mut self) -> &mut [u8] {
        let len = self.staging_len();
        match &mut self.pinned {
            Some(p) if p.len() == len => p.as_mut_slice(),
            _ => {
                self.staging.resize(len, 0);
                &mut self.staging
            }
        }
    }

    /// Encode the picture the caller wrote into [`Encoder::staging`]. Returns the
    /// packets NVENC finished, as [`Encoder::encode`].
    pub fn encode_staged(&mut self, pts: u64) -> Result<Vec<EncPacket>> {
        if self.flushed {
            return Err(Error("NVENC: encode after flush".into()));
        }
        if self.failed {
            return Err(Error("NVENC: the session failed earlier".into()));
        }
        let _g = self.cuda.enter_at(self.lease.epoch, Use::Work)?; // refused once the context faulted
        let r = self.submit(pts);
        if r.is_err() {
            self.failed = true;
        }
        r
    }

    /// The configuration in effect (B-frames clamped to what the GPU supports).
    pub fn config(&self) -> EncConfig {
        self.cfg
    }

    /// Whether temporal adaptive quantisation is on (the GPU supports it for the
    /// codec).
    pub fn temporal_aq(&self) -> bool {
        self.temporal_aq
    }

    /// The parameter sets: Annex-B VPS/SPS/PPS (H.264 / HEVC) or the sequence header OBU (AV1).
    pub fn sequence_header(&self) -> &[u8] {
        &self.header
    }

    /// Encode one picture. Returns the packets NVENC finished, in decode order (none while it
    /// holds pictures back for B-frames or look-ahead).
    pub fn encode(&mut self, pic: &Picture<'_>, pts: u64) -> Result<Vec<EncPacket>> {
        if self.flushed {
            return Err(Error("NVENC: encode after flush".into()));
        }
        if self.failed {
            return Err(Error("NVENC: the session failed earlier".into()));
        }
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let ten = self.cfg.ten_bit;
        // NV12 / P010 in host memory: Y rows, then interleaved UV rows, `w` samples each.
        let bytes = if ten { 2 } else { 1 };
        let row = w * bytes;
        let staging = self.staging();
        staging.fill(0);
        match (pic, ten) {
            (Picture::Yuv8 { y, u, v }, false) => {
                if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
                    return Err(Error("NVENC: picture planes too small".into()));
                }
                let (ys, uvs) = staging.split_at_mut(row * h);
                ys.copy_from_slice(y.get(..w * h).unwrap_or(&[]));
                for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                    let (ur, vr) = (u.get(r * cw..r * cw + cw).unwrap_or(&[]), v.get(r * cw..r * cw + cw).unwrap_or(&[]));
                    for (k, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        if let (Some(&a), Some(&b)) = (ur.get(k), vr.get(k)) {
                            *pair = [a, b];
                        }
                    }
                }
            }
            (Picture::Yuv10 { y, u, v }, true) => {
                if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
                    return Err(Error("NVENC: picture planes too small".into()));
                }
                let (ys, uvs) = staging.split_at_mut(row * h);
                for (o, &s) in ys.as_chunks_mut::<2>().0.iter_mut().zip(y.iter()) {
                    *o = (s << 6).to_le_bytes();
                }
                for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                    let (ur, vr) = (u.get(r * cw..r * cw + cw).unwrap_or(&[]), v.get(r * cw..r * cw + cw).unwrap_or(&[]));
                    for (k, quad) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        if let (Some(&a), Some(&b)) = (ur.get(k), vr.get(k)) {
                            let ([a0, a1], [b0, b1]) = ((a << 6).to_le_bytes(), (b << 6).to_le_bytes());
                            *quad = [a0, a1, b0, b1];
                        }
                    }
                }
            }
            _ => return Err(Error("NVENC: picture bit depth doesn't match the session".into())),
        }
        self.encode_staged(pts)
    }

    /// Upload `staging` into the next free slot and encode it (needs the context pushed).
    fn submit(&mut self, pts: u64) -> Result<Vec<EncPacket>> {
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let ten = self.cfg.ten_bit;
        let row = w * if ten { 2 } else { 1 };
        // Pictures `drain` left for later (still encoding) fill the slots: the
        // oldest is read now (waited for) to free one.
        let mut out = if self.pending.len() >= self.slots.len() { self.drain(self.slots.len().saturating_sub(1))? } else { Vec::new() };
        if self.pending.len() >= self.slots.len() {
            return Err(Error("NVENC: no free input surface".into()));
        }
        let i = self.next_slot % self.slots.len().max(1);
        self.next_slot = self.next_slot.wrapping_add(1);
        let (dst, pitch, registered, bitstream, event) = match self.slots.get(i) {
            Some(s) => (s.buf.ptr, s.buf.pitch, s.registered, s.bitstream, s.event.as_ref().map(Event::handle)),
            None => return Err(Error("NVENC: no input surfaces".into())),
        };
        let staging = match &self.pinned {
            Some(p) if p.len() == self.staging_len() => p.as_slice(),
            _ => &self.staging,
        };
        self.cuda.settle(Site::Encode, "the NVENC session's last call (before the upload)")?;
        // SAFETY: `dst` is this slot's buffer, allocated for `h * 3 / 2` rows of `pitch` bytes;
        // the slot isn't pending (round robin over more slots than are in flight), so the
        // encoder isn't reading it.
        unsafe { self.cuda.upload(staging, row, dst, pitch, row, h + h.div_ceil(2)) }?;
        let mut map = Blob::<{ L::MAP_SIZE }>::zeroed();
        map.set_u32(0, L::MAP_VER);
        map.set_ptr(L::MAP_REGISTERED, registered);
        // SAFETY: valid session and a registered resource.
        let r = unsafe { (self.api.map)(self.enc, map.as_ptr()) };
        if r != 0 {
            return Err(self.err("map input", r));
        }
        let mapped = map.ptr_at(L::MAP_MAPPED);
        if let Some(s) = self.slots.get_mut(i) {
            s.mapped = mapped;
            s.pts = pts;
        }
        let mut p = Blob::<{ L::PIC_SIZE }>::zeroed();
        p.set_u32(0, L::PIC_VER);
        p.set_u32(L::PIC_INPUT_WIDTH, self.cfg.width);
        p.set_u32(L::PIC_INPUT_HEIGHT, self.cfg.height);
        p.set_u32(L::PIC_INPUT_PITCH, pitch as u32);
        p.set_u32(L::PIC_FRAME_IDX, self.frame_idx);
        p.set_u64(L::PIC_TIMESTAMP, pts);
        p.set_ptr(L::PIC_INPUT_BUFFER, mapped);
        p.set_ptr(L::PIC_OUTPUT_BITSTREAM, bitstream);
        p.set_u32(L::PIC_BUFFER_FORMAT, if ten { L::BUFFER_FORMAT_YUV420_10BIT } else { L::BUFFER_FORMAT_NV12 });
        p.set_u32(L::PIC_STRUCT, L::PIC_STRUCT_FRAME);
        if let Some(ev) = event {
            p.set_ptr(L::PIC_COMPLETION_EVENT, ev);
        }
        self.frame_idx = self.frame_idx.wrapping_add(1);
        // SAFETY: valid session; the input is mapped and the bitstream buffer is ours.
        let r = unsafe { (self.api.encode)(self.enc, p.as_ptr()) };
        // Only a picture the encoder took is in flight: a refused one never
        // signals its completion event (dropping the session waited the whole deadline for it).
        // Its input stays mapped until Drop unmaps it.
        if r == 0 || r == L::ERR_NEED_MORE_INPUT as i32 {
            self.pending.push_back(i);
        }
        self.cuda.settle(Site::Encode, "nvEncEncodePicture")?;
        if r == L::ERR_NEED_MORE_INPUT as i32 {
            return Ok(out);
        }
        if r != 0 {
            return Err(self.err("encode", r));
        }
        // Success finishes the pictures older than the look-ahead window.
        out.extend(self.drain(self.lookahead)?);
        Ok(out)
    }

    /// Finish the stream: the pictures NVENC still holds.
    pub fn flush(&mut self) -> Result<Vec<EncPacket>> {
        if self.flushed {
            return Ok(Vec::new());
        }
        if self.failed {
            return Err(Error("NVENC: the session failed earlier".into()));
        }
        self.flushed = true;
        let _g = self.cuda.enter_at(self.lease.epoch, Use::Work)?;
        let mut p = Blob::<{ L::PIC_SIZE }>::zeroed();
        p.set_u32(0, L::PIC_VER);
        p.set_u32(L::PIC_FLAGS, L::PIC_FLAG_EOS);
        if let Some(ev) = &self.flush_event {
            p.set_ptr(L::PIC_COMPLETION_EVENT, ev.handle());
        }
        // SAFETY: valid session; an end-of-stream picture has no buffers.
        let r = unsafe { (self.api.encode)(self.enc, p.as_ptr()) };
        if r != 0 && r != L::ERR_NEED_MORE_INPUT as i32 {
            self.failed = true;
            return Err(self.err("flush", r));
        }
        let r = self.drain(0);
        self.failed |= r.is_err();
        r
    }

    /// Read back the pending pictures, oldest first, until `keep` are left (needs the context
    /// pushed). A picture the encoder hasn't finished yet (it's still in the look-ahead window)
    /// stays pending.
    fn drain(&mut self, keep: usize) -> Result<Vec<EncPacket>> {
        let mut out = Vec::with_capacity(self.pending.len());
        while self.pending.len() > keep {
            let Some(i) = self.pending.pop_front() else { break };
            let can_defer = keep > 0 && self.pending.len() + 1 < self.slots.len();
            let Some(s) = self.slots.get_mut(i) else { continue };
            // Asynchronous mode: wait for the picture's event first, with a
            // deadline (the blocking lock hung a stalled GPU's export with no error). A picture
            // still encoding is read on a later call while a slot is free for the next picture.
            if let Some(ev) = &s.event {
                let limit = crate::wait::limit();
                match next_step(ev.wait(if can_defer { Duration::ZERO } else { limit }), can_defer) {
                    Step::Lock => {}
                    Step::Defer => {
                        self.pending.push_front(i);
                        break;
                    }
                    Step::Stalled => {
                        self.pending.push_front(i);
                        (self.stalled, self.failed) = (true, true);
                        return Err(Error(format!("NVENC: the GPU didn't finish a picture within {} s (lock bitstream)", limit.as_secs())));
                    }
                    Step::Failed => {
                        self.pending.push_front(i);
                        return Err(Error("NVENC: waiting for a picture's completion event failed".into()));
                    }
                }
            }
            let mut l = Blob::<{ L::LOCK_SIZE }>::zeroed();
            l.set_u32(0, L::LOCK_VER);
            l.set_ptr(L::LOCK_OUTPUT_BITSTREAM, s.bitstream);
            // SAFETY: valid session and one of our bitstream buffers (blocks until done; in
            // asynchronous mode its event said it is).
            let r = unsafe { (self.api.lock)(self.enc, l.as_ptr()) };
            if r == L::ERR_INVALID_PARAM as i32 && keep > 0 {
                // Not encoded yet: the driver's look-ahead is deeper than ours.
                self.pending.push_front(i);
                break;
            }
            if r != 0 {
                return Err(self.err("lock bitstream", r));
            }
            let (ptr, size) = (l.ptr_at(L::LOCK_DATA), l.u32_at(L::LOCK_SIZE_BYTES) as usize);
            let data = if ptr.is_null() || size == 0 {
                Vec::new()
            } else {
                // SAFETY: while locked, `ptr` points at `size` bytes of encoded output.
                unsafe { std::slice::from_raw_parts(ptr as *const u8, size) }.to_vec()
            };
            let ty = l.u32_at(L::LOCK_PICTURE_TYPE);
            let pts = l.u64_at(L::LOCK_TIMESTAMP);
            // SAFETY: unlocks the buffer locked above.
            let _ = unsafe { (self.api.unlock)(self.enc, s.bitstream) };
            if !s.mapped.is_null() {
                // SAFETY: unmaps the input mapped for this picture.
                let _ = unsafe { (self.api.unmap)(self.enc, s.mapped) };
                s.mapped = std::ptr::null_mut();
            }
            if !data.is_empty() {
                out.push(EncPacket { data, pts, key: ty == L::PIC_TYPE_IDR || ty == L::PIC_TYPE_I });
            }
        }
        Ok(out)
    }
}

/// What to do with a pending picture after a wait on its completion event.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    /// Encoded: lock its bitstream (doesn't block).
    Lock,
    /// Still encoding, and the caller can read it later (a slot is free for the next picture).
    Defer,
    /// Still encoding at the deadline: the GPU stalled.
    Stalled,
    Failed,
}

fn next_step(w: Waited, can_defer: bool) -> Step {
    match w {
        Waited::Signaled => Step::Lock,
        Waited::TimedOut if can_defer => Step::Defer,
        Waited::TimedOut => Step::Stalled,
        Waited::Failed => Step::Failed,
    }
}

#[cfg(test)]
thread_local! {
    /// This thread's sessions run in synchronous mode (tests compare the modes).
    static SYNC_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn sync_only() -> bool {
    SYNC_ONLY.with(std::cell::Cell::get)
}

#[cfg(not(test))]
fn sync_only() -> bool {
    false
}

/// Look-ahead depth (frames): better rate control and scene-cut key frames.
const LOOKAHEAD: usize = 8;

/// Measurement overrides of the session's fixed tuning, read when a session
/// opens: `EFFECTCRAFT_NVENC_TUNE=preset=4,lookahead=16,bframes=3,taq=0,saq=1,keyint=120,uhq=1`
/// (every part optional; a part it doesn't know or a value out of range is ignored; `uhq=1` runs
/// at least 4 B-frames and an 8-frame look-ahead, [`Tune::for_codec`]). Unset, a session runs the
/// defaults ([`Tune::default`]). Export benches compare candidates with it.
pub const TUNE_ENV: &str = "EFFECTCRAFT_NVENC_TUNE";

/// The NVENC presets P1 (fastest) … P7 (slowest), `NV_ENC_PRESET_P1_GUID` … `P7` of
/// `include/nvEncodeAPI.h` in the byte order of `layout::enc::PRESET_P5`.
const PRESETS: [[u8; 16]; 7] = [
    [0x3e, 0x8d, 0x0a, 0xfc, 0xf8, 0x45, 0xf8, 0x4c, 0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf],
    [0xb8, 0xcf, 0x81, 0xf5, 0xd6, 0x88, 0x81, 0x43, 0x93, 0xf0, 0xdf, 0x13, 0xf9, 0xc2, 0x7d, 0xab],
    [0x10, 0x01, 0x85, 0x36, 0x07, 0x3a, 0x1f, 0x44, 0x94, 0xd5, 0x36, 0x70, 0x63, 0x1f, 0x91, 0xf6],
    [0x26, 0xb8, 0xa7, 0x90, 0x06, 0xdf, 0x62, 0x48, 0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
    L::PRESET_P5,
    [0x79, 0xc2, 0x75, 0x8e, 0x99, 0x62, 0xb6, 0x4a, 0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5],
    [0x12, 0x8c, 0x84, 0x84, 0x71, 0x6f, 0x13, 0x4c, 0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74],
];

/// `NV_ENC_TUNING_INFO_ULTRA_HIGH_QUALITY` (HEVC and AV1 only).
const TUNING_ULTRA_HIGH_QUALITY: u32 = 5;

/// A session's tuning: preset P5, high-quality tuning, an 8-frame look-ahead,
/// spatial and temporal AQ, the config's B-frames and key-frame interval ([`TUNE_ENV`] changes it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tune {
    /// 1 … 7.
    preset: u8,
    lookahead: usize,
    bframes: Option<u32>,
    temporal_aq: bool,
    spatial_aq: bool,
    keyint: Option<u32>,
    uhq: bool,
}

impl Default for Tune {
    fn default() -> Tune {
        Tune { preset: 5, lookahead: LOOKAHEAD, bframes: None, temporal_aq: true, spatial_aq: true, keyint: None, uhq: false }
    }
}

impl Tune {
    fn from_env() -> Tune {
        std::env::var(TUNE_ENV).map(|v| Tune::parse(&v)).unwrap_or_default()
    }

    fn parse(text: &str) -> Tune {
        let mut t = Tune::default();
        for part in text.split(',') {
            let Some((k, v)) = part.split_once('=') else { continue };
            let Ok(n) = v.trim().parse::<u32>() else { continue };
            match k.trim() {
                "preset" if (1..=7).contains(&n) => t.preset = n as u8,
                "lookahead" if n <= 32 => t.lookahead = n as usize,
                "bframes" if n <= 4 => t.bframes = Some(n),
                "taq" if n <= 1 => t.temporal_aq = n == 1,
                "saq" if n <= 1 => t.spatial_aq = n == 1,
                "keyint" if (1..=10_000).contains(&n) => t.keyint = Some(n),
                "uhq" if n <= 1 => t.uhq = n == 1,
                _ => {}
            }
        }
        t
    }

    fn preset_guid(&self) -> [u8; 16] {
        PRESETS.get(usize::from(self.preset).saturating_sub(1)).copied().unwrap_or(L::PRESET_P5)
    }

    fn tuning(&self, codec: EncCodec) -> u32 {
        if self.uhq && codec != EncCodec::H264 { TUNING_ULTRA_HIGH_QUALITY } else { L::TUNING_HIGH_QUALITY }
    }

    /// The tuning a `codec` session runs. UHQ (HEVC / AV1) needs 4 B-frames
    /// and a look-ahead: with fewer B-frames or a short look-ahead `initialize` fails
    /// (NV_ENC_ERR_INVALID_PARAM), and with none the driver crashed the process (RTX 5060 Ti), so
    /// UHQ runs at least 4 B-frames and the default look-ahead.
    fn for_codec(mut self, codec: EncCodec) -> Tune {
        if self.tuning(codec) == TUNING_ULTRA_HIGH_QUALITY {
            self.bframes = Some(self.bframes.unwrap_or(0).max(4));
            self.lookahead = self.lookahead.max(LOOKAHEAD);
        }
        self
    }

    /// `c` with the overridden B-frames and key-frame interval.
    fn config(&self, mut c: EncConfig) -> EncConfig {
        c.bframes = self.bframes.unwrap_or(c.bframes);
        c.keyint = self.keyint.unwrap_or(c.keyint);
        c
    }
}

/// The B-frames `c` gets on a GPU that allows `max` for its codec. AV1 too: its
/// hidden frames go into the next shown frame's temporal unit in the MP4 writer.
fn bframes_for(c: &EncConfig, max: i32) -> u32 {
    c.bframes.min(max.max(0) as u32)
}

/// The rate-control settings on top of the preset: temporal AQ (beside the
/// spatial AQ) where the GPU supports it, and two-pass (quarter-resolution first pass) for VBR
/// when asked. Constant quality keeps the preset's multi-pass setting.
fn rc_extras(cfg: &mut Blob<{ L::CONFIG_SIZE }>, c: &EncConfig, temporal_aq: bool) {
    if temporal_aq {
        cfg.set_bits(L::RC_ENABLE_TEMPORAL_AQ, 1);
    }
    if c.multi_pass && matches!(c.rate, Rate::Vbr { .. }) {
        cfg.set_u32(L::RC_MULTI_PASS, L::TWO_PASS_QUARTER_RESOLUTION);
    }
}

fn codec_bytes(c: EncCodec) -> [u8; 16] {
    match c {
        EncCodec::H264 => L::CODEC_H264,
        EncCodec::Hevc => L::CODEC_HEVC,
        EncCodec::Av1 => L::CODEC_AV1,
    }
}

impl Encoder {
    /// After a stall nothing waits on the GPU again: the session, its buffers and
    /// its (still registered) completion events are left as they are.
    fn leak(&mut self) {
        std::mem::forget(std::mem::take(&mut self.slots));
        std::mem::forget(self.pinned.take());
        std::mem::forget(self.flush_event.take());
        // The driver may still run the session: its context is never reset.
        self.lease.hold();
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // After a stall nothing waits on the GPU again: the session is leaked.
        if self.stalled {
            self.leak();
            return;
        }
        // Also after a CUDA fault the stream is ended and drained before the session
        // goes (destroying it with a picture in flight crashed the driver, the live test); a GPU
        // that never finishes it stalls the drain and the session is leaked as above.
        let Ok(_g) = self.cuda.enter_at(self.lease.epoch, Use::Cleanup) else { return };
        if !self.flushed {
            // End the stream so the encoder releases every in-flight picture.
            let mut p = Blob::<{ L::PIC_SIZE }>::zeroed();
            p.set_u32(0, L::PIC_VER);
            p.set_u32(L::PIC_FLAGS, L::PIC_FLAG_EOS);
            if let Some(ev) = &self.flush_event {
                p.set_ptr(L::PIC_COMPLETION_EVENT, ev.handle());
            }
            // SAFETY: valid session; an end-of-stream picture has no buffers.
            let _ = unsafe { (self.api.encode)(self.enc, p.as_ptr()) };
            let _ = self.drain(0);
            // The GPU stalled on this last drain: leaked as above (destroying
            // the session would wait on it).
            if self.stalled {
                self.leak();
                return;
            }
        }
        for s in &mut self.slots {
            // SAFETY: each resource is released once, inside the session that created it.
            unsafe {
                if !s.mapped.is_null() {
                    let _ = (self.api.unmap)(self.enc, s.mapped);
                }
                if !s.bitstream.is_null() {
                    let _ = (self.api.destroy_bitstream)(self.enc, s.bitstream);
                }
                if !s.registered.is_null() {
                    let _ = (self.api.unregister)(self.enc, s.registered);
                }
            }
        }
        // The completion events are unregistered before the session goes (and
        // closed after it, with the slots).
        if let Some(unregister) = self.api.unregister_event {
            for ev in self.slots.iter().filter_map(|s| s.event.as_ref()).chain(self.flush_event.as_ref()) {
                let mut p = Blob::<{ L::EVENT_SIZE }>::zeroed();
                p.set_u32(0, L::EVENT_VER);
                p.set_ptr(L::EVENT_COMPLETION, ev.handle());
                // SAFETY: valid session and an event registered with it.
                let _ = unsafe { unregister(self.enc, p.as_ptr()) };
            }
        }
        // SAFETY: destroys the session once; the slots' device buffers are freed afterwards.
        let _ = unsafe { (self.api.destroy)(self.enc) };
        self.slots.clear();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;

    fn cfg(codec: EncCodec, rate: Rate, multi_pass: bool) -> EncConfig {
        EncConfig { codec, width: 64, height: 36, fps_num: 30, fps_den: 1, ten_bit: false, rate, keyint: 60, bframes: 2, multi_pass }
    }

    /// `n` moving pictures through a `c` session (synchronous mode when
    /// `sync`): every packet, in order. `None` without NVENC or the codec.
    fn encode_all(c: EncConfig, n: u64, sync: bool) -> Option<Vec<EncPacket>> {
        SYNC_ONLY.with(|s| s.set(sync));
        let opened = Encoder::new(c);
        SYNC_ONLY.with(|s| s.set(false));
        let mut e = match opened {
            Ok(e) => e,
            Err(err) => {
                eprintln!("no NVENC session for {:?}: {err}", c.codec);
                return None;
            }
        };
        assert_eq!(e.flush_event.is_some(), !sync && e.cap(L::CAPS_ASYNC_ENCODE) != 0, "{:?}: the mode asked for", c.codec);
        let (w, h) = (c.width as usize, c.height as usize);
        let (cw, ch) = (w / 2, h / 2);
        let mut out = Vec::new();
        for k in 0..n {
            let px = |i: usize, s: usize| ((i % w) * 3 + (i / w) * 2 + k as usize * s) % 200 + 20;
            if c.ten_bit {
                let y: Vec<u16> = (0..w * h).map(|i| (px(i, 9) * 4) as u16).collect();
                let u: Vec<u16> = (0..cw * ch).map(|i| (((i % cw) + k as usize * 5) % 400 + 300) as u16).collect();
                let v: Vec<u16> = (0..cw * ch).map(|i| (((i / cw) + k as usize * 3) % 400 + 300) as u16).collect();
                out.extend(e.encode(&Picture::Yuv10 { y: &y, u: &u, v: &v }, k).unwrap());
            } else {
                let y: Vec<u8> = (0..w * h).map(|i| px(i, 7) as u8).collect();
                let u: Vec<u8> = (0..cw * ch).map(|i| (((i % cw) + k as usize * 5) % 100 + 78) as u8).collect();
                let v: Vec<u8> = (0..cw * ch).map(|i| (((i / cw) + k as usize * 3) % 100 + 78) as u8).collect();
                out.extend(e.encode(&Picture::Yuv8 { y: &y, u: &u, v: &v }, k).unwrap());
            }
        }
        out.extend(e.flush().unwrap());
        Some(out)
    }

    /// Asynchronous mode (completion events with a deadline) writes the bytes
    /// synchronous mode writes, for H.264, HEVC Main / Main 10 and AV1 8- / 10-bit; the 4K AV1
    /// 10-bit session (the slowest pictures) finishes with no false timeout. Skips without NVENC.
    #[test]
    fn asynchronous_mode_writes_the_bytes_synchronous_mode_writes() {
        let both = [
            (EncCodec::H264, false, 1920, 1080),
            (EncCodec::Hevc, false, 1920, 1080),
            (EncCodec::Hevc, true, 1920, 1080),
            (EncCodec::Av1, false, 1920, 1080),
            (EncCodec::Av1, true, 3840, 2160),
        ];
        for (codec, ten_bit, width, height) in both {
            let c = EncConfig { width, height, ten_bit, keyint: 30, ..cfg(codec, Rate::Quality(23), false) };
            let Some(sync) = encode_all(c, 40, true) else { continue };
            let t = std::time::Instant::now();
            let Some(asy) = encode_all(c, 40, false) else { continue };
            eprintln!(
                "{codec:?} {}-bit {width}x{height}: {} packets, {} bytes, async {:?}",
                if ten_bit { 10 } else { 8 },
                asy.len(),
                asy.iter().map(|p| p.data.len()).sum::<usize>(),
                t.elapsed()
            );
            assert_eq!(sync.len(), 40, "{codec:?}: one packet per picture");
            assert_eq!(asy.len(), sync.len(), "{codec:?} {ten_bit}: packet count");
            for (k, (a, s)) in asy.iter().zip(&sync).enumerate() {
                assert!(a.data == s.data && a.pts == s.pts && a.key == s.key, "{codec:?} {ten_bit}: packet {k} differs");
            }
        }
    }

    /// A picture the encoder refused (its call failed) is not in flight: no
    /// completion event ever comes for it, so dropping the session doesn't wait the deadline for
    /// one (it waited 30 s, then left the session as stalled). Skips without NVENC.
    #[test]
    fn a_refused_picture_is_not_waited_for() {
        let mut e = match Encoder::new(EncConfig { width: 640, height: 360, ..cfg(EncCodec::H264, Rate::Quality(23), false) }) {
            Ok(e) => e,
            Err(err) => return eprintln!("no NVENC session: {err}"),
        };
        let (y, uv) = (vec![90u8; 640 * 360], vec![128u8; 320 * 180]);
        for k in 0..3u64 {
            e.encode(&Picture::Yuv8 { y: &y, u: &uv, v: &uv }, k).unwrap();
        }
        // The next picture's bitstream buffer is missing: the driver refuses it.
        let i = e.next_slot % e.slots.len();
        let kept = std::mem::replace(&mut e.slots[i].bitstream, std::ptr::null_mut());
        let r = e.encode(&Picture::Yuv8 { y: &y, u: &uv, v: &uv }, 3);
        e.slots[i].bitstream = kept;
        let Err(err) = r else { return eprintln!("the driver took a picture with no bitstream buffer: nothing to check") };
        eprintln!("refused: {err}");
        assert!(!e.pending.contains(&i), "the refused picture isn't pending");
        let t = std::time::Instant::now();
        let stalled = e.stalled;
        drop(e);
        assert!(!stalled);
        assert!(t.elapsed() < Duration::from_secs(5), "dropped in {:?}", t.elapsed());
    }

    /// A picture whose completion event never comes: mid-stream with a free slot it
    /// is left for later, otherwise the wait ends at the deadline as `Stalled` (not a hang).
    #[test]
    fn a_picture_that_never_finishes_ends_at_the_deadline() {
        use std::time::Instant;
        let never = Event::new().unwrap();
        assert_eq!(next_step(never.wait(Duration::ZERO), true), Step::Defer);
        let t = Instant::now();
        assert_eq!(next_step(never.wait(Duration::from_millis(80)), false), Step::Stalled);
        let took = t.elapsed();
        assert!(took >= Duration::from_millis(70) && took < Duration::from_secs(2), "{took:?}");
        assert_eq!(next_step(Waited::Signaled, false), Step::Lock);
        assert_eq!(next_step(Waited::Failed, true), Step::Failed);
    }

    /// A session runs in asynchronous mode (every slot and the end of stream with a
    /// completion event) when the GPU offers it, and still encodes every picture. Skips without
    /// NVENC.
    #[test]
    fn sessions_wait_on_completion_events_where_offered() {
        let mut e = match Encoder::new(EncConfig { width: 1920, height: 1080, ..cfg(EncCodec::H264, Rate::Quality(23), false) }) {
            Ok(e) => e,
            Err(err) => return eprintln!("no NVENC session: {err}"),
        };
        let offered = e.cap(L::CAPS_ASYNC_ENCODE) != 0;
        eprintln!("NVENC asynchronous mode offered: {offered}");
        assert_eq!(e.flush_event.is_some(), offered);
        assert!(e.slots.iter().all(|s| s.event.is_some() == offered));
        let (mut y, uv) = (vec![80u8; 1920 * 1080], vec![128u8; 960 * 540]);
        let mut n = 0;
        // 1080p pictures, each different (the export test `nvenc_output_bytes` is the one that
        // filled every slot with pictures left for later).
        for k in 0..48u64 {
            for (i, p) in y.iter_mut().enumerate() {
                *p = ((i as u64 * 7 + k * 13) % 220 + 16) as u8;
            }
            n += e.encode(&Picture::Yuv8 { y: &y, u: &uv, v: &uv }, k).unwrap().len();
        }
        n += e.flush().unwrap().len();
        assert_eq!(n, 48, "one packet per picture");
    }

    /// The tuning knob: unset is today's session, P5 is the generated GUID, and a
    /// bad part changes nothing.
    #[test]
    fn tune_parses_and_defaults_to_the_fixed_session() {
        assert_eq!(Tune::parse(""), Tune::default());
        assert_eq!(Tune::default().preset_guid(), L::PRESET_P5);
        assert_eq!(PRESETS[4], L::PRESET_P5);
        let t = Tune::parse("preset=3, lookahead=16,bframes=3,taq=0,saq=0,keyint=120,uhq=1");
        assert_eq!(t, Tune { preset: 3, lookahead: 16, bframes: Some(3), temporal_aq: false, spatial_aq: false, keyint: Some(120), uhq: true });
        assert_eq!(t.preset_guid(), PRESETS[2]);
        assert_eq!(t.tuning(EncCodec::H264), L::TUNING_HIGH_QUALITY);
        assert_eq!(t.tuning(EncCodec::Hevc), TUNING_ULTRA_HIGH_QUALITY);
        let c = t.config(cfg(EncCodec::Hevc, Rate::Quality(20), false));
        assert_eq!((c.bframes, c.keyint), (3, 120));
        assert_eq!(Tune::parse("preset=9,lookahead=x,taq=2,bframes,keyint=0"), Tune::default());
    }

    /// `uhq=1` alone failed every HEVC / AV1 session's `initialize` (2 B-frames),
    /// and `uhq=1,lookahead=0` crashed the process in the driver: UHQ runs 4 B-frames and at least
    /// the default look-ahead; H.264 (no UHQ) and an unset knob keep the config's.
    #[test]
    fn uhq_tuning_runs_four_b_frames_and_a_look_ahead() {
        for codec in [EncCodec::Hevc, EncCodec::Av1] {
            for knob in ["uhq=1", "uhq=1,bframes=0,lookahead=0", "uhq=1,lookahead=2"] {
                let t = Tune::parse(knob).for_codec(codec);
                assert_eq!((t.config(cfg(codec, Rate::Quality(20), false)).bframes, t.lookahead), (4, LOOKAHEAD), "{knob}");
            }
            assert_eq!(Tune::parse("uhq=1,lookahead=16").for_codec(codec).lookahead, 16);
        }
        let h264 = Tune::parse("uhq=1,lookahead=0").for_codec(EncCodec::H264);
        assert_eq!((h264.config(cfg(EncCodec::H264, Rate::Quality(20), false)).bframes, h264.lookahead), (2, 0));
        for codec in [EncCodec::H264, EncCodec::Hevc, EncCodec::Av1] {
            assert_eq!(Tune::default().for_codec(codec), Tune::default());
            assert_eq!(Tune::default().config(cfg(codec, Rate::Quality(20), false)), cfg(codec, Rate::Quality(20), false));
        }
    }

    /// AV1 gets B-frames like H.264 / HEVC, clamped to the GPU's caps.
    #[test]
    fn av1_b_frames_follow_the_caps() {
        let vbr = Rate::Vbr { kbps: 4000, max_kbps: 6000 };
        for codec in [EncCodec::H264, EncCodec::Hevc, EncCodec::Av1] {
            assert_eq!(bframes_for(&cfg(codec, vbr, false), 4), 2, "{codec:?}");
            assert_eq!(bframes_for(&cfg(codec, vbr, false), 1), 1, "{codec:?}");
            assert_eq!(bframes_for(&cfg(codec, vbr, false), 0), 0, "{codec:?}");
            assert_eq!(bframes_for(&cfg(codec, vbr, false), -1), 0, "{codec:?}: a failed caps query");
        }
    }

    /// The config blob gets temporal AQ only where the GPU has it, and two-pass
    /// only for VBR when asked; spatial AQ and the other RC bits stay as they were.
    #[test]
    fn temporal_aq_and_multi_pass_reach_the_config() {
        let vbr = Rate::Vbr { kbps: 4000, max_kbps: 6000 };
        let fresh = || {
            let mut b = Blob::<{ L::CONFIG_SIZE }>::zeroed();
            b.set_bits(L::RC_ENABLE_AQ, 1);
            b.set_u32(L::RC_MULTI_PASS, 0x7);
            b
        };
        let mut b = fresh();
        rc_extras(&mut b, &cfg(EncCodec::Av1, vbr, true), true);
        assert_eq!(b.bits_at(L::RC_ENABLE_TEMPORAL_AQ), 1);
        assert_eq!(b.bits_at(L::RC_ENABLE_AQ), 1, "spatial AQ stays on");
        assert_eq!(b.u32_at(L::RC_MULTI_PASS), L::TWO_PASS_QUARTER_RESOLUTION);

        let mut b = fresh();
        rc_extras(&mut b, &cfg(EncCodec::Hevc, vbr, false), false);
        assert_eq!(b.bits_at(L::RC_ENABLE_TEMPORAL_AQ), 0, "no temporal AQ without the cap");
        assert_eq!(b.u32_at(L::RC_MULTI_PASS), 0x7, "multi-pass off keeps the preset's value");

        let mut b = fresh();
        rc_extras(&mut b, &cfg(EncCodec::H264, Rate::Quality(20), true), true);
        assert_eq!(b.u32_at(L::RC_MULTI_PASS), 0x7, "constant quality keeps the preset's value");
        assert_eq!(b.bits_at(L::RC_ENABLE_TEMPORAL_AQ), 1);
    }
}
