//! Screens and windows: listing them, and Windows.Graphics.Capture into BGRA frames.

use std::time::Duration;

use windows::Graphics::Capture::{Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{HMODULE, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::Graphics::Gdi::{
    DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplayMonitors, EnumDisplaySettingsW, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
};
use windows::Win32::System::WinRT::Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GA_ROOT, GWL_EXSTYLE, GetAncestor, GetWindowLongPtrW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
    IsWindow, IsWindowVisible, MONITORINFOF_PRIMARY, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE, WDA_NONE, WS_EX_TOOLWINDOW,
};
use windows::core::{BOOL, Interface};

use crate::com::{Com, err};
use crate::{Display, Error, Frame, Result, Target, Window};

/// The largest picture accepted (a side), against a corrupt size from the system.
const MAX_SIDE: u32 = 16_384;

pub(crate) fn supported() -> bool {
    let _com = Com::init();
    GraphicsCaptureSession::IsSupported().unwrap_or(false)
}

// ---------------------------------------------------------------- screens

struct Monitor {
    handle: HMONITOR,
    device: String,
    rect: RECT,
    primary: bool,
}

unsafe extern "system" fn monitor_cb(handle: HMONITOR, _: HDC, _: *mut RECT, data: LPARAM) -> BOOL {
    // SAFETY: `data` is the `&mut Vec<HMONITOR>` `monitors` passes, alive for the whole
    // `EnumDisplayMonitors` call that runs this callback.
    let list = unsafe { &mut *(data.0 as *mut Vec<HMONITOR>) };
    list.push(handle);
    BOOL(1)
}

fn monitors() -> Vec<Monitor> {
    let mut handles: Vec<HMONITOR> = Vec::new();
    // SAFETY: the callback only pushes into `handles`, which outlives the call.
    let _ = unsafe { EnumDisplayMonitors(None, None, Some(monitor_cb), LPARAM(&mut handles as *mut Vec<HMONITOR> as isize)) };
    let mut out = Vec::new();
    for handle in handles {
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: `info` is a MONITORINFOEXW with `cbSize` set, as GetMonitorInfoW requires for
        // the extended structure.
        let ok = unsafe { GetMonitorInfoW(handle, &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) };
        if !ok.as_bool() {
            continue;
        }
        let len = info.szDevice.iter().position(|c| *c == 0).unwrap_or(info.szDevice.len());
        let device = String::from_utf16_lossy(info.szDevice.get(..len).unwrap_or(&[]));
        out.push(Monitor { handle, device, rect: info.monitorInfo.rcMonitor, primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0 });
    }
    // The main screen first, then left to right.
    out.sort_by_key(|m| (!m.primary, m.rect.left, m.rect.top));
    out
}

fn side(a: i32, b: i32) -> u32 {
    u32::try_from(b.saturating_sub(a)).unwrap_or(0).min(MAX_SIDE)
}

/// The screen's current mode in pixels.
fn pixels(device: &str) -> Option<(u32, u32)> {
    let name = windows::core::HSTRING::from(device);
    let mut mode = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
    // SAFETY: `mode` has `dmSize` set and outlives the call; `name` is a live wide string.
    let ok = unsafe { EnumDisplaySettingsW(&name, ENUM_CURRENT_SETTINGS, &mut mode) };
    (ok.as_bool() && mode.dmPelsWidth > 0 && mode.dmPelsHeight > 0).then_some((mode.dmPelsWidth.min(MAX_SIDE), mode.dmPelsHeight.min(MAX_SIDE)))
}

pub(crate) fn displays() -> Result<Vec<Display>> {
    let list = monitors();
    if list.is_empty() {
        return Err(Error("No screen was found to record.".into()));
    }
    Ok(list
        .iter()
        .enumerate()
        .map(|(i, m)| {
            // The real pixel size (the monitor rectangle is scaled for apps that aren't DPI aware).
            let (width, height) = pixels(&m.device).unwrap_or((side(m.rect.left, m.rect.right), side(m.rect.top, m.rect.bottom)));
            Display {
                id: m.device.clone(),
                name: if m.primary { format!("Screen {} (main)", i + 1) } else { format!("Screen {}", i + 1) },
                width,
                height,
                primary: m.primary,
            }
        })
        .collect())
}

// ---------------------------------------------------------------- windows

unsafe extern "system" fn window_cb(hwnd: HWND, data: LPARAM) -> BOOL {
    // SAFETY: `data` is the `&mut Vec<HWND>` `top_windows` passes, alive for the whole
    // `EnumWindows` call that runs this callback.
    let list = unsafe { &mut *(data.0 as *mut Vec<HWND>) };
    list.push(hwnd);
    BOOL(1)
}

fn top_windows() -> Vec<HWND> {
    let mut list: Vec<HWND> = Vec::new();
    // SAFETY: the callback only pushes into `list`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(window_cb), LPARAM(&mut list as *mut Vec<HWND> as isize)) };
    list
}

fn title_of(hwnd: HWND) -> String {
    // SAFETY: plain queries on a window handle; a stale handle makes them return 0.
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    let Ok(len) = usize::try_from(len) else { return String::new() };
    if len == 0 {
        return String::new();
    }
    let mut buf = vec![0u16; len.min(4096) + 1];
    // SAFETY: the buffer's length is passed with it (the slice).
    let n = unsafe { GetWindowTextW(hwnd, &mut buf) };
    let n = usize::try_from(n).unwrap_or(0).min(buf.len());
    String::from_utf16_lossy(buf.get(..n).unwrap_or(&[]))
}

fn process_of(hwnd: HWND) -> u32 {
    let mut pid = 0u32;
    // SAFETY: `pid` outlives the call.
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    pid
}

fn cloaked(hwnd: HWND) -> bool {
    let mut v = 0u32;
    // SAFETY: `v` is the u32 DWMWA_CLOAKED fills, with its size.
    let r = unsafe { DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &mut v as *mut u32 as *mut core::ffi::c_void, 4) };
    r.is_ok() && v != 0
}

pub(crate) fn windows() -> Result<Vec<Window>> {
    let me = std::process::id();
    let mut out = Vec::new();
    for hwnd in top_windows() {
        // SAFETY: plain queries on a window handle EnumWindows just gave.
        let (visible, root, ex, minimized) = unsafe {
            (IsWindowVisible(hwnd).as_bool(), GetAncestor(hwnd, GA_ROOT) == hwnd, GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32, IsIconic(hwnd).as_bool())
        };
        if !visible || !root || ex & WS_EX_TOOLWINDOW.0 != 0 || cloaked(hwnd) {
            continue;
        }
        let title = title_of(hwnd);
        if title.trim().is_empty() || title == "Program Manager" {
            continue;
        }
        let mut r = RECT::default();
        // SAFETY: `r` outlives the call.
        if unsafe { GetWindowRect(hwnd, &mut r) }.is_err() {
            continue;
        }
        let (width, height) = (side(r.left, r.right), side(r.top, r.bottom));
        if (width == 0 || height == 0) && !minimized {
            continue;
        }
        out.push(Window { id: (hwnd.0 as usize).to_string(), title, width, height, minimized, own: process_of(hwnd) == me });
    }
    Ok(out)
}

pub(crate) fn hide_own_windows(hide: bool) -> usize {
    let me = std::process::id();
    let affinity = if hide { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE };
    top_windows()
        .into_iter()
        .filter(|h| process_of(*h) == me)
        // SAFETY: the window belongs to this process, as SetWindowDisplayAffinity requires.
        .filter(|h| unsafe { SetWindowDisplayAffinity(*h, affinity) }.is_ok())
        .count()
}

fn hwnd_of(id: &str) -> Result<HWND> {
    let n: usize = id.trim().parse().map_err(|_| Error(format!("\"{id}\" isn't a window.")))?;
    let hwnd = HWND(n as *mut core::ffi::c_void);
    // SAFETY: IsWindow accepts any value and says whether it names a window.
    if !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
        return Err(Error("That window was closed. Pick another one.".into()));
    }
    Ok(hwnd)
}

// ---------------------------------------------------------------- capture

fn device(kind: D3D_DRIVER_TYPE) -> windows::core::Result<(ID3D11Device, ID3D11DeviceContext)> {
    let mut device = None;
    let mut context = None;
    // SAFETY: the out pointers are to locals that outlive the call.
    unsafe {
        D3D11CreateDevice(
            None,
            kind,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )?;
    }
    match (device, context) {
        (Some(d), Some(c)) => Ok((d, c)),
        _ => Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)),
    }
}

/// A capture in progress (see [`crate::ScreenCapture`]).
pub(crate) struct Screen {
    session: GraphicsCaptureSession,
    pool: Direct3D11CaptureFramePool,
    _item: GraphicsCaptureItem,
    winrt_device: IDirect3DDevice,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    pool_size: SizeInt32,
    staging: Option<(ID3D11Texture2D, u32, u32)>,
    window: Option<HWND>,
    size: (u32, u32),
    // Last: COM is undone after everything above is released.
    _com: Com,
}

impl Screen {
    pub(crate) fn open(target: &Target, cursor: bool) -> Result<Screen> {
        let com = Com::init();
        if !GraphicsCaptureSession::IsSupported().unwrap_or(false) {
            return Err(Error(crate::NOT_SUPPORTED.into()));
        }
        let (device, context) =
            device(D3D_DRIVER_TYPE_HARDWARE).or_else(|_| device(D3D_DRIVER_TYPE_WARP)).map_err(|e| err("Couldn't start Direct3D to record", e))?;
        let dxgi: IDXGIDevice = device.cast().map_err(|e| err("Couldn't start Direct3D to record", e))?;
        // SAFETY: `dxgi` is a live DXGI device.
        let inspectable = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi) }.map_err(|e| err("Couldn't start Direct3D to record", e))?;
        let winrt_device: IDirect3DDevice = inspectable.cast().map_err(|e| err("Couldn't start Direct3D to record", e))?;
        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>().map_err(|e| err("Screen recording isn't available", e))?;
        let (item, window) = match target {
            Target::Display(id) => {
                let list = monitors();
                let m = list
                    .iter()
                    .find(|m| m.device == *id)
                    .or_else(|| if id.is_empty() { list.first() } else { None })
                    .ok_or_else(|| Error("That screen isn't connected any more. Pick another one.".into()))?;
                // SAFETY: `m.handle` is a monitor EnumDisplayMonitors just gave.
                let item: GraphicsCaptureItem = unsafe { interop.CreateForMonitor(m.handle) }.map_err(|e| err("Couldn't record that screen", e))?;
                (item, None)
            }
            Target::Window(id) => {
                let hwnd = hwnd_of(id)?;
                // SAFETY: `hwnd` was checked to be a window.
                let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(hwnd) }.map_err(|e| err("Couldn't record that window", e))?;
                (item, Some(hwnd))
            }
        };
        let pool_size = item.Size().map_err(|e| err("Couldn't read the picture size", e))?;
        let size = (pool_size.Width.clamp(0, MAX_SIDE as i32) as u32, pool_size.Height.clamp(0, MAX_SIDE as i32) as u32);
        if size.0 == 0 || size.1 == 0 {
            return Err(Error("That window has no picture to record (is it minimized?). Restore it, then try again.".into()));
        }
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&winrt_device, DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, pool_size)
            .map_err(|e| err("Couldn't start recording", e))?;
        let session = pool.CreateCaptureSession(&item).map_err(|e| err("Couldn't start recording", e))?;
        let _ = session.SetIsCursorCaptureEnabled(cursor);
        // Windows 11: no yellow frame around what is recorded (older systems ignore it).
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture().map_err(|e| err("Couldn't start recording", e))?;
        Ok(Screen { session, pool, _item: item, winrt_device, device, context, pool_size, staging: None, window, size, _com: com })
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    pub(crate) fn grab(&mut self) -> Result<Option<Frame>> {
        if let Some(hwnd) = self.window {
            // SAFETY: IsWindow accepts any value.
            if !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
                return Err(Error("The window being recorded was closed, so the recording stopped.".into()));
            }
        }
        // Only the newest frame counts; the older ones go back to the pool at once.
        let mut latest: Option<Direct3D11CaptureFrame> = None;
        for _ in 0..8 {
            match self.pool.TryGetNextFrame() {
                Ok(f) => {
                    if let Some(old) = latest.replace(f) {
                        let _ = old.Close();
                    }
                }
                Err(_) => break,
            }
        }
        let Some(frame) = latest else { return Ok(None) };
        let out = self.copy(&frame);
        let _ = frame.Close();
        out.map(Some)
    }

    fn copy(&mut self, frame: &Direct3D11CaptureFrame) -> Result<Frame> {
        let content = frame.ContentSize().map_err(|e| err("Couldn't read the picture", e))?;
        if (content.Width != self.pool_size.Width || content.Height != self.pool_size.Height) && content.Width > 0 && content.Height > 0 {
            // A window was resized: later frames come at its new size.
            self.pool
                .Recreate(&self.winrt_device, DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, content)
                .map_err(|e| err("Couldn't follow the window's new size", e))?;
            self.pool_size = content;
        }
        let surface = frame.Surface().map_err(|e| err("Couldn't read the picture", e))?;
        let access: IDirect3DDxgiInterfaceAccess = surface.cast().map_err(|e| err("Couldn't read the picture", e))?;
        // SAFETY: the surface is a live D3D11 texture behind the WinRT wrapper.
        let tex: ID3D11Texture2D = unsafe { access.GetInterface() }.map_err(|e| err("Couldn't read the picture", e))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: `desc` outlives the call.
        unsafe { tex.GetDesc(&mut desc) };
        let w = desc.Width.min(u32::try_from(content.Width).unwrap_or(0)).min(MAX_SIDE);
        let h = desc.Height.min(u32::try_from(content.Height).unwrap_or(0)).min(MAX_SIDE);
        if w == 0 || h == 0 {
            return Err(Error("The picture to record is empty (is the window minimized?).".into()));
        }
        if !matches!(&self.staging, Some((_, sw, sh)) if *sw == w && *sh == h) {
            let sdesc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: desc.Format,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            // SAFETY: `sdesc` and the out pointer outlive the call.
            unsafe { self.device.CreateTexture2D(&sdesc, None, Some(&mut staging)) }.map_err(|e| err("Couldn't read the picture", e))?;
            let staging = staging.ok_or_else(|| Error("Couldn't read the picture (no staging texture).".into()))?;
            self.staging = Some((staging, w, h));
        }
        let Some((staging, _, _)) = &self.staging else { return Err(Error("Couldn't read the picture.".into())) };
        let region = D3D11_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: both textures are live and the same format; the box lies inside the source
        // (clamped to its description) and the staging texture is exactly its size.
        unsafe {
            self.context.CopySubresourceRegion(staging, 0, 0, 0, 0, &tex, 0, Some(&region));
            self.context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).map_err(|e| err("Couldn't read the picture", e))?;
        }
        let row = w as usize * 4;
        let pitch = mapped.RowPitch as usize;
        let mut data = Vec::new();
        let ok = pitch >= row && !mapped.pData.is_null() && data.try_reserve_exact(row * h as usize).is_ok();
        if ok {
            for y in 0..h as usize {
                // SAFETY: a mapped staging texture holds `h` rows of `RowPitch` bytes from `pData`;
                // each row read is `row <= pitch` bytes long.
                let src = unsafe { std::slice::from_raw_parts((mapped.pData as *const u8).add(y * pitch), row) };
                data.extend_from_slice(src);
            }
        }
        // SAFETY: unmaps what was mapped above.
        unsafe { self.context.Unmap(staging, 0) };
        if !ok {
            return Err(Error("Couldn't read the picture (out of memory?).".into()));
        }
        let time = frame.SystemRelativeTime().map(|t| Duration::from_nanos(u64::try_from(t.Duration).unwrap_or(0).saturating_mul(100))).unwrap_or_default();
        Ok(Frame { width: w, height: h, data, time })
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}
