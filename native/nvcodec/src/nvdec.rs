//! NVDEC (`nvcuvid.dll`, part of every NVIDIA driver): H.264, HEVC, VP9 and AV1 decoding with
//! the driver's own bitstream parser. Pictures come back in display order as planar planes in
//! host memory, each with the timestamp of the packet that carried it.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;

use libloading::Library;

use crate::blob::{Blob, Fields, View};
use crate::cuda::{Cuda, Lease, Site};
use crate::layout::dec as L;
use crate::recover::{Kind, Use};
use crate::{Error, Result};

/// A codec NVDEC can decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecCodec {
    H264,
    Hevc,
    Vp9,
    Av1,
}

impl DecCodec {
    fn id(self) -> u32 {
        match self {
            DecCodec::H264 => L::CODEC_H264,
            DecCodec::Hevc => L::CODEC_HEVC,
            DecCodec::Vp9 => L::CODEC_VP9,
            DecCodec::Av1 => L::CODEC_AV1,
        }
    }
}

/// Chroma subsampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chroma {
    C420,
    C422,
    C444,
}

impl Chroma {
    fn id(self) -> u32 {
        match self {
            Chroma::C420 => L::CHROMA_420,
            Chroma::C422 => L::CHROMA_422,
            Chroma::C444 => L::CHROMA_444,
        }
    }
    fn from_id(v: u32) -> Option<Chroma> {
        [Chroma::C420, Chroma::C422, Chroma::C444].into_iter().find(|c| c.id() == v)
    }
}

/// What the GPU's decoder supports for one codec / chroma / bit depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecCaps {
    pub supported: bool,
    pub min_width: u32,
    pub min_height: u32,
    pub max_width: u32,
    pub max_height: u32,
    /// Coded width × height / 256 may not exceed this.
    pub max_mb_count: u32,
}

/// The colour description signalled in the bitstream (ISO/IEC 23091-2 code points).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Signal {
    pub full_range: bool,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

/// Planar samples: 8-bit, or 10 / 12-bit in the low bits of `u16`.
#[derive(Clone, Debug)]
pub enum Planes {
    U8([Vec<u8>; 3]),
    U16([Vec<u16>; 3]),
}

/// A decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub chroma: Chroma,
    pub bit_depth: u32,
    pub planes: Planes,
    pub signal: Signal,
    /// The timestamp of the packet that carried it.
    pub pts: i64,
}

// ------------------------------------------------------------------ the library

type GetCaps = unsafe extern "system" fn(*mut c_void) -> i32;
type CreateDecoder = unsafe extern "system" fn(*mut *mut c_void, *mut c_void) -> i32;
type DestroyDecoder = unsafe extern "system" fn(*mut c_void) -> i32;
type DecodePicture = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type MapFrame = unsafe extern "system" fn(*mut c_void, i32, *mut u64, *mut u32, *mut c_void) -> i32;
type UnmapFrame = unsafe extern "system" fn(*mut c_void, u64) -> i32;
type CreateParser = unsafe extern "system" fn(*mut *mut c_void, *mut c_void) -> i32;
type ParseData = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type DestroyParser = unsafe extern "system" fn(*mut c_void) -> i32;
type GetStatus = unsafe extern "system" fn(*mut c_void, i32, *mut c_void) -> i32;

struct Api {
    _lib: Library,
    caps: GetCaps,
    create: CreateDecoder,
    destroy: DestroyDecoder,
    decode: DecodePicture,
    map: MapFrame,
    unmap: UnmapFrame,
    create_parser: CreateParser,
    parse: ParseData,
    destroy_parser: DestroyParser,
    /// `cuvidGetDecodeStatus` (H.264 / HEVC on the GPUs that have it), to wait
    /// for a picture with a deadline before mapping it.
    status: Option<GetStatus>,
}

// SAFETY: immutable driver entry points.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| load().map_err(|e| e.0)).as_ref().map_err(|e| Error(e.clone()))
}

fn load() -> Result<Api> {
    // SAFETY: loading the driver's video decoder library, as every NVDEC application does.
    let lib = unsafe { Library::new("nvcuvid.dll") }.map_err(|e| Error(format!("no NVDEC (nvcuvid.dll): {e}")))?;
    /// # Safety
    /// `T` must be the export's real signature.
    unsafe fn f<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
        // SAFETY: the caller names the right signature.
        let s = unsafe { lib.get::<T>(name) }.map_err(|e| Error(format!("{}: {e}", String::from_utf8_lossy(name))))?;
        Ok(*s)
    }
    // SAFETY: the signatures follow dynlink_cuviddec.h / dynlink_nvcuvid.h.
    unsafe {
        Ok(Api {
            caps: f(&lib, b"cuvidGetDecoderCaps\0")?,
            create: f(&lib, b"cuvidCreateDecoder\0")?,
            destroy: f(&lib, b"cuvidDestroyDecoder\0")?,
            decode: f(&lib, b"cuvidDecodePicture\0")?,
            map: f(&lib, b"cuvidMapVideoFrame64\0")?,
            unmap: f(&lib, b"cuvidUnmapVideoFrame64\0")?,
            create_parser: f(&lib, b"cuvidCreateVideoParser\0")?,
            parse: f(&lib, b"cuvidParseVideoData\0")?,
            destroy_parser: f(&lib, b"cuvidDestroyVideoParser\0")?,
            status: f(&lib, b"cuvidGetDecodeStatus\0").ok(),
            _lib: lib,
        })
    }
}

/// Whether NVDEC can be used at all (driver and GPU). not after CUDA faults
/// turned the hardware codecs off for the process (a fault not yet recovered from still counts
/// as available: the next session resets the context).
pub fn decoder_available() -> Result<()> {
    if let Some(why) = Cuda::get()?.off() {
        return Err(Error(format!("CUDA: hardware codecs are off for this session: {why}")));
    }
    api().map(|_| ())
}

/// What this GPU decodes for `codec` at `chroma` / `bit_depth`.
pub fn decode_caps(codec: DecCodec, chroma: Chroma, bit_depth: u32) -> Result<DecCaps> {
    let cuda = Cuda::get()?;
    let api = api()?;
    let _g = cuda.enter()?;
    let mut c = Blob::<{ L::CAPS_SIZE }>::zeroed();
    c.set_u32(L::CAPS_CODEC, codec.id());
    c.set_u32(L::CAPS_CHROMA, chroma.id());
    c.set_u32(L::CAPS_BIT_DEPTH_MINUS8, bit_depth.saturating_sub(8));
    // SAFETY: valid parameter block; the context is current.
    cuda.check(unsafe { (api.caps)(c.as_ptr()) }, "cuvidGetDecoderCaps")?;
    Ok(DecCaps {
        supported: c.u8_at(L::CAPS_SUPPORTED) != 0,
        min_width: c.u16_at(L::CAPS_MIN_WIDTH) as u32,
        min_height: c.u16_at(L::CAPS_MIN_HEIGHT) as u32,
        max_width: c.u32_at(L::CAPS_MAX_WIDTH),
        max_height: c.u32_at(L::CAPS_MAX_HEIGHT),
        max_mb_count: c.u32_at(L::CAPS_MAX_MB_COUNT),
    })
}

// ------------------------------------------------------------------ the decoder

/// The current sequence and its hardware decoder.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Format {
    coded_width: u32,
    coded_height: u32,
    /// Display window.
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    chroma: u32,
    bit_depth: u32,
    surfaces: u32,
}

/// State the parser's callbacks reach through `pUserData` (heap-allocated: its address is
/// stable).
struct Inner {
    api: &'static Api,
    cuda: &'static Cuda,
    codec: DecCodec,
    decoder: *mut c_void,
    format: Option<Format>,
    signal: Signal,
    out: Vec<Picture>,
    error: Option<String>,
    staging: Option<crate::cuda::HostBuf>,
    /// A picture never finished ([`crate::wait`]): the hardware decoder is left
    /// alone (destroying it would wait on the stalled GPU too).
    stalled: bool,
    /// The decoder's context generation: a stall holds its reset off as soon
    /// as it is seen ([`Inner::stall`]).
    epoch: crate::recover::Gen,
}

/// An NVDEC decoder with its parser.
pub struct Decoder {
    /// Owned (`Box::leak`, freed in `Drop`). A raw pointer rather than a `Box`: the parser
    /// keeps a copy and calls back through it, and every use of a `Box` asserts unique access,
    /// which would invalidate that copy. `Decoder` only borrows it (through [`Decoder::inner`])
    /// between driver calls, never across `cuvidParseVideoData`.
    inner: NonNull<Inner>,
    parser: *mut c_void,
    /// Counts the session in its generation (released after `Drop` ran).
    lease: Lease,
}

// SAFETY: used through `&mut self` only, with the CUDA context pushed around every driver call;
// the parser runs its callbacks synchronously inside `cuvidParseVideoData` on the calling thread.
unsafe impl Send for Decoder {}

impl Decoder {
    /// A decoder for `codec`. The hardware decoder itself is created when the first sequence
    /// header arrives.
    /// After a CUDA fault, it opens once the context is reset ([`Cuda::open`]);
    /// until then `Err`.
    pub fn new(codec: DecCodec) -> Result<Decoder> {
        let cuda = Cuda::get()?;
        let api = api()?;
        let epoch = cuda.open()?;
        let lease = cuda.lease(epoch, Kind::Decoder)?;
        let inner = Box::new(Inner {
            api,
            cuda,
            codec,
            decoder: std::ptr::null_mut(),
            format: None,
            signal: Signal::default(),
            out: Vec::new(),
            error: None,
            staging: None,
            stalled: false,
            epoch,
        });
        Ok(Decoder { inner: NonNull::from(Box::leak(inner)), parser: std::ptr::null_mut(), lease })
    }

    /// This decoder can't decode any more because its CUDA context faulted or was
    /// reset since it opened (a new decoder works once [`crate::recover`] says so), as opposed to
    /// a failure of this stream.
    pub fn context_lost(&self) -> bool {
        self.lease.lost()
    }

    /// The callbacks' state. The borrow must end before the next parser call.
    fn inner(&mut self) -> &mut Inner {
        // SAFETY: `inner` is a live allocation owned by this decoder (freed only in `Drop`);
        // the parser dereferences its copy only inside `cuvidParseVideoData`, while no borrow
        // from here is alive (`feed` copies what it needs out first), and `&mut self` makes
        // this the only borrow on the Rust side.
        unsafe { self.inner.as_mut() }
    }

    fn ensure_parser(&mut self) -> Result<()> {
        if !self.parser.is_null() {
            return Ok(());
        }
        let (api, cuda, codec) = {
            let i = self.inner();
            (i.api, i.cuda, i.codec)
        };
        let mut p = Blob::<{ L::PARSER_SIZE }>::zeroed();
        p.set_u32(L::PP_CODEC, codec.id());
        p.set_u32(L::PP_MAX_DECODE_SURFACES, 1);
        p.set_u32(L::PP_CLOCK_RATE, 0);
        p.set_u32(L::PP_ERROR_THRESHOLD, 100);
        p.set_u32(L::PP_MAX_DISPLAY_DELAY, 0);
        p.set_ptr(L::PP_USER_DATA, self.inner.as_ptr().cast());
        p.set_ptr(L::PP_SEQUENCE_CB, on_sequence as *const c_void);
        p.set_ptr(L::PP_DECODE_CB, on_decode as *const c_void);
        p.set_ptr(L::PP_DISPLAY_CB, on_display as *const c_void);
        let mut parser: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid parameter block; `inner` outlives the parser (`Drop` destroys the parser
        // first).
        cuda.check(unsafe { (api.create_parser)(&mut parser, p.as_ptr()) }, "cuvidCreateVideoParser")?;
        self.parser = parser;
        Ok(())
    }

    fn feed(&mut self, data: &[u8], pts: i64, flags: u32) -> Result<Vec<Picture>> {
        let Ok(size) = u32::try_from(data.len()) else { return Err(Error("NVDEC: sample larger than 4 GB".into())) };
        // A stalled GPU isn't fed again (it would wait the deadline again,
        // or block in `cuvidDecodePicture`).
        if self.inner().stalled {
            return Err(Error("NVDEC: the GPU stalled on an earlier picture".into()));
        }
        let (api, cuda) = {
            let i = self.inner();
            (i.api, i.cuda)
        };
        // Refused at once when the context faulted or was reset since this opened.
        let _g = cuda.enter_at(self.lease.epoch, Use::Work)?;
        self.ensure_parser()?;
        let mut pkt = Blob::<{ L::PACKET_SIZE }>::zeroed();
        pkt.set_u32(L::PKT_FLAGS, flags);
        pkt.set_u32(L::PKT_PAYLOAD_SIZE, size);
        pkt.set_ptr(L::PKT_PAYLOAD, if data.is_empty() { std::ptr::null() } else { data.as_ptr().cast() });
        pkt.set_i64(L::PKT_TIMESTAMP_FIELD, pts);
        self.inner().error = None;
        // SAFETY: valid parser and packet; `data` outlives the call; callbacks run inside it,
        // and no borrow of `inner` is alive across it.
        let r = unsafe { (api.parse)(self.parser, pkt.as_ptr()) };
        let inner = self.inner();
        let out = std::mem::take(&mut inner.out);
        if let Some(e) = inner.error.take() {
            return Err(Error(e));
        }
        cuda.check(r, "cuvidParseVideoData")?;
        Ok(out)
    }

    /// Decode one sample (Annex-B for H.264 / HEVC, OBUs for AV1, a frame / superframe for
    /// VP9) carrying `pts`. Returns the pictures that are ready, in display order.
    pub fn decode(&mut self, data: &[u8], pts: i64) -> Result<Vec<Picture>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        self.feed(data, pts, L::PKT_TIMESTAMP | L::PKT_ENDOFPICTURE)
    }

    /// End of stream: every picture still held for reordering. The next `decode` starts a new
    /// parser (send parameter sets / a key frame first).
    pub fn flush(&mut self) -> Result<Vec<Picture>> {
        if self.parser.is_null() {
            return Ok(Vec::new());
        }
        let out = self.feed(&[], 0, L::PKT_ENDOFSTREAM);
        self.drop_parser();
        out
    }

    /// Forget the stream position (after a seek); keeps the hardware decoder.
    pub fn reset(&mut self) {
        self.drop_parser();
        let inner = self.inner();
        inner.out.clear();
        inner.error = None;
    }

    fn drop_parser(&mut self) {
        if self.parser.is_null() {
            return;
        }
        let (api, cuda) = {
            let i = self.inner();
            (i.api, i.cuda)
        };
        // After a reset the parser is left alone (its decoder went with the context).
        if let Ok(_g) = cuda.enter_at(self.lease.epoch, Use::Cleanup) {
            // SAFETY: destroys our parser once.
            let _ = unsafe { (api.destroy_parser)(self.parser) };
        }
        self.parser = std::ptr::null_mut();
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.drop_parser();
        let epoch = self.lease.epoch;
        let inner = self.inner();
        // After a reset of its generation the hardware decoder is gone with the
        // context: not destroyed again.
        if !inner.decoder.is_null()
            && !inner.stalled
            && let Ok(_g) = inner.cuda.enter_at(epoch, Use::Cleanup)
        {
            let _ = inner.cuda.settle(Site::Destroy, "the decoder's last call");
            // SAFETY: destroys our hardware decoder once.
            let _ = unsafe { (inner.api.destroy)(inner.decoder) };
            inner.decoder = std::ptr::null_mut();
        }
        // After a stall, freeing the page-locked staging could wait on the GPU too.
        if inner.stalled {
            std::mem::forget(inner.staging.take());
            // The GPU may still run the leaked decoder: its context is never reset.
            self.lease.hold();
        }
        // SAFETY: `inner` came from `Box::leak` in `new` and is freed once, after the parser
        // that pointed at it is gone. Its staging buffer is freed with it.
        drop(unsafe { Box::from_raw(self.inner.as_ptr()) });
    }
}

/// The output surface format for a sequence.
fn surface(chroma: u32, bit_depth: u32) -> u32 {
    let deep = bit_depth > 8;
    if chroma == L::CHROMA_422 {
        if deep { L::SURFACE_P216 } else { L::SURFACE_NV16 }
    } else if chroma == L::CHROMA_444 {
        if deep { L::SURFACE_YUV444_16BIT } else { L::SURFACE_YUV444 }
    } else if deep {
        L::SURFACE_P016
    } else {
        L::SURFACE_NV12
    }
}

impl Inner {
    fn sequence(&mut self, fmt: &View<'_>) -> std::result::Result<u32, String> {
        let bit_depth = fmt.u8_at(L::FMT_BIT_DEPTH_LUMA_MINUS8) as u32 + 8;
        let chroma = fmt.u32_at(L::FMT_CHROMA);
        let min = fmt.u8_at(L::FMT_MIN_DECODE_SURFACES) as u32;
        let f = Format {
            coded_width: fmt.u32_at(L::FMT_CODED_WIDTH),
            coded_height: fmt.u32_at(L::FMT_CODED_HEIGHT),
            left: fmt.i32_at(L::FMT_DISPLAY_LEFT),
            top: fmt.i32_at(L::FMT_DISPLAY_TOP),
            right: fmt.i32_at(L::FMT_DISPLAY_RIGHT),
            bottom: fmt.i32_at(L::FMT_DISPLAY_BOTTOM),
            chroma,
            bit_depth,
            surfaces: (min + 2).max(4),
        };
        self.signal = Signal {
            full_range: fmt.bits_at(L::FMT_FULL_RANGE) != 0,
            primaries: fmt.u8_at(L::FMT_COLOR_PRIMARIES),
            transfer: fmt.u8_at(L::FMT_TRANSFER),
            matrix: fmt.u8_at(L::FMT_MATRIX),
        };
        if self.format == Some(f) && !self.decoder.is_null() {
            return Ok(f.surfaces);
        }
        let Some(ch) = Chroma::from_id(chroma) else { return Err("NVDEC: monochrome is not supported here".into()) };
        let caps = decode_caps(self.codec, ch, bit_depth).map_err(|e| e.0)?;
        if !caps.supported
            || f.coded_width > caps.max_width
            || f.coded_height > caps.max_height
            || f.coded_width < caps.min_width
            || f.coded_height < caps.min_height
            || (caps.max_mb_count > 0 && (f.coded_width / 16) * (f.coded_height / 16) > caps.max_mb_count)
        {
            return Err(format!("NVDEC can't decode this {:?} stream ({}×{}, {bit_depth}-bit, {ch:?})", self.codec, f.coded_width, f.coded_height));
        }
        if !self.decoder.is_null() {
            self.cuda.settle(Site::Destroy, "the decoder's last call").map_err(|e| e.0)?;
            // SAFETY: replaces our decoder for a new sequence format.
            let _ = unsafe { (self.api.destroy)(self.decoder) };
            self.decoder = std::ptr::null_mut();
        }
        let (dw, dh) = ((f.right - f.left).max(2) as u32, (f.bottom - f.top).max(2) as u32);
        let mut ci = Blob::<{ L::CREATE_SIZE }>::zeroed();
        ci.set_u32(L::CI_WIDTH, f.coded_width);
        ci.set_u32(L::CI_HEIGHT, f.coded_height);
        ci.set_u32(L::CI_NUM_DECODE_SURFACES, f.surfaces);
        ci.set_u32(L::CI_CODEC, self.codec.id());
        ci.set_u32(L::CI_CHROMA, chroma);
        ci.set_u32(L::CI_CREATION_FLAGS, L::CREATE_PREFER_CUVID);
        ci.set_u32(L::CI_BIT_DEPTH_MINUS8, bit_depth - 8);
        ci.set_u32(L::CI_MAX_WIDTH, f.coded_width);
        ci.set_u32(L::CI_MAX_HEIGHT, f.coded_height);
        ci.set_i16(L::CI_DISPLAY_LEFT, f.left as i16);
        ci.set_i16(L::CI_DISPLAY_TOP, f.top as i16);
        ci.set_i16(L::CI_DISPLAY_RIGHT, f.right as i16);
        ci.set_i16(L::CI_DISPLAY_BOTTOM, f.bottom as i16);
        ci.set_u32(L::CI_OUTPUT_FORMAT, surface(chroma, bit_depth));
        ci.set_u32(L::CI_DEINTERLACE, L::DEINTERLACE_WEAVE);
        ci.set_u32(L::CI_TARGET_WIDTH, dw);
        ci.set_u32(L::CI_TARGET_HEIGHT, dh);
        ci.set_u32(L::CI_NUM_OUTPUT_SURFACES, 2);
        let mut dec: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid parameter block; the context is current (pushed by `feed`).
        let r = unsafe { (self.api.create)(&mut dec, ci.as_ptr()) };
        self.cuda.check(r, "cuvidCreateDecoder").map_err(|e| e.0)?;
        self.decoder = dec;
        self.format = Some(f);
        Ok(f.surfaces)
    }

    fn display(&mut self, info: &View<'_>) -> std::result::Result<(), String> {
        let Some(f) = self.format else { return Err("NVDEC: picture before sequence header".into()) };
        let mut proc = Blob::<{ L::PROC_SIZE }>::zeroed();
        proc.set_i32(L::PROC_PROGRESSIVE, info.i32_at(L::DISP_PROGRESSIVE));
        proc.set_i32(L::PROC_SECOND_FIELD, 0);
        proc.set_i32(L::PROC_TOP_FIELD_FIRST, info.i32_at(L::DISP_TOP_FIELD_FIRST));
        let (mut dptr, mut pitch) = (0u64, 0u32);
        self.wait_decoded(info.i32_at(L::DISP_PICTURE_INDEX))?;
        // SAFETY: valid decoder, picture index from the parser, out-pointers and proc params.
        let r = unsafe { (self.api.map)(self.decoder, info.i32_at(L::DISP_PICTURE_INDEX), &mut dptr, &mut pitch, proc.as_ptr()) };
        self.cuda.check(r, "cuvidMapVideoFrame").map_err(|e| e.0)?;
        let settled = self.cuda.settle(Site::Map, "cuvidMapVideoFrame").map_err(|e| e.0);
        let copied = settled.and_then(|()| self.copy_out(f, dptr, pitch as usize, info.i64_at(L::DISP_TIMESTAMP)));
        // SAFETY: unmaps the frame mapped above.
        let _ = unsafe { (self.api.unmap)(self.decoder, dptr) };
        let pic = copied?;
        self.cuda.settle(Site::Map, "cuvidUnmapVideoFrame").map_err(|e| e.0)?;
        self.out.push(pic);
        Ok(())
    }

    /// Wait until picture `idx` is decoded, at most [`crate::wait::limit`]: mapping
    /// it blocks until then with no timeout. Where the driver can't tell (`cuvidGetDecodeStatus`
    /// missing, or not supported for the codec: AV1, VP9, …) the map waits as before.
    fn wait_decoded(&mut self, idx: i32) -> std::result::Result<(), String> {
        let Some(status) = self.api.status else { return Ok(()) };
        let decoder = self.decoder;
        let limit = crate::wait::limit();
        let polled = crate::wait::until(limit, || {
            let mut st = Blob::<{ L::STATUS_SIZE }>::zeroed();
            // SAFETY: valid decoder, a picture index from the parser and a status block of the
            // header's size; the context is current (pushed by `feed`).
            let r = unsafe { status(decoder, idx, st.as_ptr()) };
            if r != 0 {
                return Err(()); // the driver can't say (not CUDA_SUCCESS): map (and wait) as before
            }
            Ok(if st.u32_at(L::STATUS_DECODE) == L::STATUS_IN_PROGRESS { crate::wait::Poll::Busy } else { crate::wait::Poll::Ready(()) })
        });
        if polled.is_err() {
            return Err(self.stall(idx, limit));
        }
        Ok(())
    }

    /// Picture `idx` didn't decode within `limit`: the decoder is stalled (its
    /// error). the context's reset is held off now, inside the call, not
    /// when the decoder drops: the media layer keeps a decoder whose flush stalled, and a fault
    /// elsewhere meanwhile reset the context under the GPU work the decoder left running.
    fn stall(&mut self, idx: i32, limit: std::time::Duration) -> String {
        self.stalled = true;
        self.cuda.hold(self.epoch);
        format!("NVDEC: picture {idx} wasn't decoded within {} s (the GPU stalled)", limit.as_secs())
    }

    /// Copy a mapped surface to host memory (page-locked staging) as planar planes.
    fn copy_out(&mut self, f: Format, dptr: u64, pitch: usize, pts: i64) -> std::result::Result<Picture, String> {
        let (w, h) = ((f.right - f.left).max(2) as usize, (f.bottom - f.top).max(2) as usize);
        let deep = f.bit_depth > 8;
        let bytes = if deep { 2 } else { 1 };
        let (chroma, ch_rows, planar) = if f.chroma == L::CHROMA_422 {
            (Chroma::C422, h, false)
        } else if f.chroma == L::CHROMA_444 {
            (Chroma::C444, h, true)
        } else {
            (Chroma::C420, h.div_ceil(2), false)
        };
        // Chroma follows the (even-rounded) luma rows of the surface.
        let luma_rows = (h + 1) & !1;
        let row = w * bytes;
        let cw = if planar { w } else { w.div_ceil(2) };
        // Interleaved U/V rows hold `cw` pairs: one sample more than a luma row at odd widths.
        let crow = if planar { row } else { 2 * cw * bytes };
        if crow > pitch {
            return Err(format!("NVDEC: unexpected surface pitch {pitch} for a {w}-wide picture"));
        }
        let chroma_planes = if planar { 2 } else { 1 };
        let total = row * h + crow * ch_rows * chroma_planes;
        if self.staging.as_ref().is_none_or(|b| b.len() < total) {
            self.staging = None;
            self.staging = Some(self.cuda.alloc_host(total).map_err(|e| e.0)?);
        }
        let Some(stage) = self.staging.as_mut() else { return Err("NVDEC: no staging buffer".into()) };
        let buf = stage.as_mut_slice().get_mut(..total).ok_or("NVDEC: staging too small")?;
        let (ys, cs) = buf.split_at_mut(row * h);
        // SAFETY: `dptr` is the surface `cuvidMapVideoFrame` mapped at the decoder's target
        // size (the display window, `w` x `h`): `luma_rows` luma rows, then the chroma rows (one
        // interleaved plane, or two planes `luma_rows` apart for 4:4:4), each `pitch` apart.
        unsafe { self.cuda.download(dptr, pitch, ys, row, h) }.map_err(|e| e.0)?;
        let mut off = dptr + (pitch * luma_rows) as u64;
        for plane in cs.chunks_exact_mut(crow * ch_rows) {
            // SAFETY: as above, one chroma plane of the mapped surface (`crow` ≤ `pitch`).
            unsafe { self.cuda.download(off, pitch, plane, crow, ch_rows) }.map_err(|e| e.0)?;
            off += (pitch * luma_rows) as u64;
        }
        let (n, cn) = (w * h, cw * ch_rows);
        let buf = stage.as_slice().get(..total).ok_or("NVDEC: staging too small")?;
        let (ys, cs) = buf.split_at(row * h);
        let planes = if deep {
            let shift = 16 - f.bit_depth.min(16);
            let mut y = vec![0u16; n];
            rows2(ys, row, &mut y, w, |s, o| {
                for (o, &p) in o.iter_mut().zip(s.as_chunks::<2>().0) {
                    *o = u16::from_le_bytes(p) >> shift;
                }
            });
            let (mut u, mut v) = (vec![0u16; cn], vec![0u16; cn]);
            if planar {
                let (a, b) = cs.split_at(cs.len() / 2);
                for (src, out) in [(a, &mut u), (b, &mut v)] {
                    rows2(src, crow, out, cw, |s, o| {
                        for (o, &p) in o.iter_mut().zip(s.as_chunks::<2>().0) {
                            *o = u16::from_le_bytes(p) >> shift;
                        }
                    });
                }
            } else {
                rows3(cs, crow, &mut u, &mut v, cw, |s, uo, vo| {
                    for ((uo, vo), &[a, b, c, d]) in uo.iter_mut().zip(vo.iter_mut()).zip(s.as_chunks::<4>().0) {
                        *uo = u16::from_le_bytes([a, b]) >> shift;
                        *vo = u16::from_le_bytes([c, d]) >> shift;
                    }
                });
            }
            Planes::U16([y, u, v])
        } else {
            let y = ys.to_vec();
            let (mut u, mut v) = (vec![0u8; cn], vec![0u8; cn]);
            if planar {
                let (a, b) = cs.split_at(cs.len() / 2);
                u.copy_from_slice(a.get(..cn).ok_or("NVDEC: unexpected surface size")?);
                v.copy_from_slice(b.get(..cn).ok_or("NVDEC: unexpected surface size")?);
            } else {
                rows3(cs, crow, &mut u, &mut v, cw, |s, uo, vo| {
                    for ((uo, vo), &[a, b]) in uo.iter_mut().zip(vo.iter_mut()).zip(s.as_chunks::<2>().0) {
                        *uo = a;
                        *vo = b;
                    }
                });
            }
            Planes::U8([y, u, v])
        };
        Ok(Picture { width: w as u32, height: h as u32, chroma, bit_depth: f.bit_depth, planes, signal: self.signal, pts })
    }
}

/// Threads for converting one picture (large pictures only).
fn threads(bytes: usize) -> usize {
    if bytes < (1 << 20) { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()).min(8) }
}

/// Convert source rows (`src_row` bytes each) into output rows (`out_row` samples each), the
/// rows split across threads.
fn rows2<T: Send>(src: &[u8], src_row: usize, out: &mut [T], out_row: usize, f: impl Fn(&[u8], &mut [T]) + Sync) {
    let rows = out.len() / out_row.max(1);
    let per = rows.div_ceil(threads(src.len())).max(1);
    std::thread::scope(|sc| {
        for (s, o) in src.chunks(per * src_row).zip(out.chunks_mut(per * out_row)) {
            let f = &f;
            sc.spawn(move || {
                for (s, o) in s.chunks_exact(src_row).zip(o.chunks_exact_mut(out_row)) {
                    f(s, o);
                }
            });
        }
    });
}

/// [`rows2`] with two outputs (de-interleaving U and V).
fn rows3<T: Send>(src: &[u8], src_row: usize, u: &mut [T], v: &mut [T], out_row: usize, f: impl Fn(&[u8], &mut [T], &mut [T]) + Sync) {
    let rows = u.len() / out_row.max(1);
    let per = rows.div_ceil(threads(src.len())).max(1);
    std::thread::scope(|sc| {
        for ((s, uo), vo) in src.chunks(per * src_row).zip(u.chunks_mut(per * out_row)).zip(v.chunks_mut(per * out_row)) {
            let f = &f;
            sc.spawn(move || {
                for ((s, uo), vo) in s.chunks_exact(src_row).zip(uo.chunks_exact_mut(out_row)).zip(vo.chunks_exact_mut(out_row)) {
                    f(s, uo, vo);
                }
            });
        }
    });
}

/// Run a callback body, turning a panic (there should be none) into a decode error.
fn guarded(user: *mut c_void, f: impl FnOnce(&mut Inner) -> std::result::Result<i32, String>) -> i32 {
    if user.is_null() {
        return 0;
    }
    // SAFETY: `user` is the `Inner` the parser was created with (see `Decoder::inner`); the
    // parser only calls back from inside `cuvidParseVideoData`, on the calling thread, while
    // `Decoder::feed` holds `&mut self` and no borrow of `Inner`.
    let inner = unsafe { &mut *(user as *mut Inner) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(inner))) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            inner.error.get_or_insert(e);
            0
        }
        Err(_) => {
            inner.error.get_or_insert_with(|| "NVDEC: internal error".into());
            0
        }
    }
}

extern "system" fn on_sequence(user: *mut c_void, fmt: *mut c_void) -> i32 {
    guarded(user, |inner| {
        if fmt.is_null() {
            return Err("NVDEC: no sequence format".into());
        }
        // SAFETY: the parser passes a valid CUVIDEOFORMAT for the duration of the callback.
        let view = View(unsafe { std::slice::from_raw_parts(fmt as *const u8, L::FORMAT_SIZE) });
        inner.sequence(&view).map(|n| n as i32)
    })
}

extern "system" fn on_decode(user: *mut c_void, pic: *mut c_void) -> i32 {
    guarded(user, |inner| {
        if inner.decoder.is_null() {
            return Err("NVDEC: picture before sequence header".into());
        }
        // SAFETY: the parser's picture parameters go straight back to the driver.
        let r = unsafe { (inner.api.decode)(inner.decoder, pic) };
        inner.cuda.check(r, "cuvidDecodePicture").map_err(|e| e.0)?;
        inner.cuda.settle(Site::Decode, "cuvidDecodePicture").map_err(|e| e.0)?;
        Ok(1)
    })
}

extern "system" fn on_display(user: *mut c_void, info: *mut c_void) -> i32 {
    guarded(user, |inner| {
        if info.is_null() {
            // End of stream.
            return Ok(1);
        }
        // SAFETY: the parser passes a valid CUVIDPARSERDISPINFO for the duration of the callback.
        let view = View(unsafe { std::slice::from_raw_parts(info as *const u8, L::DISP_SIZE) });
        inner.display(&view)?;
        Ok(1)
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// A decoder whose GPU stalled refuses the next sample at once: it used to
    /// feed the stalled hardware again (`cuvidDecodePicture`, then another deadline-long wait),
    /// e.g. after a stall in `flush`, which the media layer logs and keeps the session through.
    /// Skips without NVDEC.
    #[test]
    fn a_stalled_decoder_refuses_the_next_sample() {
        let mut d = match Decoder::new(DecCodec::H264) {
            Ok(d) => d,
            Err(e) => return eprintln!("no NVDEC: {e}"),
        };
        let aud = [0u8, 0, 0, 1, 0x09, 0xf0];
        assert!(d.decode(&aud, 0).is_ok(), "an access unit delimiter decodes to nothing");
        d.inner().stalled = true;
        let t = std::time::Instant::now();
        let e = d.decode(&aud, 1).err().unwrap();
        assert!(e.0.contains("stalled"), "{}", e.0);
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    /// A stall holds the context's reset off the moment it is seen, while
    /// the decoder is still open: it used to hold it only when the decoder dropped, and the media
    /// layer keeps a decoder whose flush stalled, so a fault elsewhere could reset the context
    /// under the GPU work the stalled decoder left running. Skips without NVDEC.
    #[test]
    fn a_stall_holds_the_context_reset_off_while_the_decoder_is_open() {
        let mut d = match Decoder::new(DecCodec::H264) {
            Ok(d) => d,
            Err(e) => return eprintln!("no NVDEC: {e}"),
        };
        let cuda = d.inner().cuda;
        let before = cuda.held();
        let e = d.inner().stall(3, std::time::Duration::from_secs(30));
        assert!(e.contains("picture 3") && e.contains("stalled"), "{e}");
        assert!(d.inner().stalled);
        assert!(cuda.held() > before, "held while the decoder is still open");
    }
}
