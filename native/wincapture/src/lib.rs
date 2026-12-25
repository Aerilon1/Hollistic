//! Hollistic: capture for the recorder (File ▸ Record ▸ Screen… / Webcam…), on Windows.
//!
//! - **Screens and windows** through Windows.Graphics.Capture: a D3D11 device, a free-threaded
//!   frame pool, and a CPU-readable staging texture each new frame is copied into
//!   ([`ScreenCapture`]). The caller paces it: [`ScreenCapture::grab`] returns the newest frame
//!   since the last call, or `None` when the picture hasn't changed (the system only sends frames
//!   when something on screen changes).
//! - **Webcams** through Media Foundation: the cameras are listed with `MFEnumDeviceSources`, and
//!   one is read by a source reader on a thread of its own, converted to RGB32 by the reader's video
//!   processor ([`CameraCapture`]); `grab` returns the newest frame the same way.
//! - **The system sound** (what the speakers play) through WASAPI loopback on the default output
//!   ([`Loopback`]): float samples pushed to a callback, with silence filled in by the clock while
//!   nothing plays (loopback sends no packets then).
//! - [`hide_own_windows`]: this process's windows are left out of every capture (so the
//!   recorder's own controls aren't recorded).
//!
//! Frames are BGRA, 8 bits per channel, rows tightly packed (`width * 4` bytes), top row first,
//! alpha 255. Every capture object frees what it holds when dropped.
//!
//! With `native/nvcodec`, this is the only crate with `unsafe` (the editor's workspace forbids it
//! and excludes `native/`); its public API is safe. On other systems it compiles to stubs whose
//! calls return [`Error`] "not supported", so the editor builds everywhere.

use std::fmt;
use std::time::Duration;

/// Something went wrong (or capture isn't available here). The text is for people.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The message every stub returns.
pub const NOT_SUPPORTED: &str = "Recording the screen needs Windows 10 (version 1903 or later) or Windows 11.";

/// A screen (monitor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Display {
    /// Stable for the session: the monitor's device name (`\\.\DISPLAY1`).
    pub id: String,
    /// "Screen 1 (main)".
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub primary: bool,
}

/// A top-level window that can be recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    /// The window handle, in decimal.
    pub id: String,
    pub title: String,
    pub width: u32,
    pub height: u32,
    /// Minimized windows send no pictures until they are restored.
    pub minimized: bool,
    /// One of this process's own windows.
    pub own: bool,
}

/// A webcam.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Camera {
    /// Media Foundation's symbolic link for the device.
    pub id: String,
    pub name: String,
}

/// What a [`ScreenCapture`] records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// A [`Display::id`].
    Display(String),
    /// A [`Window::id`].
    Window(String),
}

/// One picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// BGRA, `width * 4` bytes per row, top row first.
    pub data: Vec<u8>,
    /// When the source made it, on the source's own clock (for ordering, not for pacing).
    pub time: Duration,
}

#[cfg(windows)]
mod camera;
#[cfg(windows)]
mod com;
#[cfg(windows)]
mod loopback;
#[cfg(windows)]
mod screen;

/// Whether screen and window capture work on this system (Windows 10 1903 or later).
pub fn supported() -> bool {
    #[cfg(windows)]
    {
        screen::supported()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The screens, the main one first.
pub fn displays() -> Result<Vec<Display>> {
    #[cfg(windows)]
    {
        screen::displays()
    }
    #[cfg(not(windows))]
    {
        Err(Error(NOT_SUPPORTED.into()))
    }
}

/// The windows that can be recorded, in the order they're stacked (top first).
pub fn windows() -> Result<Vec<Window>> {
    #[cfg(windows)]
    {
        screen::windows()
    }
    #[cfg(not(windows))]
    {
        Err(Error(NOT_SUPPORTED.into()))
    }
}

/// The webcams (empty when there are none).
pub fn cameras() -> Result<Vec<Camera>> {
    #[cfg(windows)]
    {
        camera::cameras()
    }
    #[cfg(not(windows))]
    {
        Err(Error(NOT_SUPPORTED.into()))
    }
}

/// Leave this process's windows out of captures (`true`), or show them again (`false`); the
/// number of windows changed. Windows opened later aren't covered: call it again.
pub fn hide_own_windows(hide: bool) -> usize {
    #[cfg(windows)]
    {
        screen::hide_own_windows(hide)
    }
    #[cfg(not(windows))]
    {
        let _ = hide;
        0
    }
}

/// A screen or window being captured. Use it on the thread that opened it.
pub struct ScreenCapture {
    #[cfg(windows)]
    inner: screen::Screen,
}

impl ScreenCapture {
    /// Start capturing `target`, with the mouse pointer when `cursor`.
    pub fn open(target: &Target, cursor: bool) -> Result<ScreenCapture> {
        #[cfg(windows)]
        {
            screen::Screen::open(target, cursor).map(|inner| ScreenCapture { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = (target, cursor);
            Err(Error(NOT_SUPPORTED.into()))
        }
    }

    /// The size of the captured picture when it started (a window can change it later).
    pub fn size(&self) -> (u32, u32) {
        #[cfg(windows)]
        {
            self.inner.size()
        }
        #[cfg(not(windows))]
        {
            (0, 0)
        }
    }

    /// The newest picture since the last call (`None`: nothing changed). An error when the
    /// window was closed or the capture stopped.
    pub fn grab(&mut self) -> Result<Option<Frame>> {
        #[cfg(windows)]
        {
            self.inner.grab()
        }
        #[cfg(not(windows))]
        {
            Err(Error(NOT_SUPPORTED.into()))
        }
    }
}

/// A webcam being read (on a thread of its own).
pub struct CameraCapture {
    #[cfg(windows)]
    inner: camera::Reader,
}

impl CameraCapture {
    /// Open camera `id` ([`Camera::id`]; "" the first one) at its best mode no taller than
    /// `max_height` (0: any) that runs at 24 frames a second or more when it has one.
    pub fn open(id: &str, max_height: u32) -> Result<CameraCapture> {
        #[cfg(windows)]
        {
            camera::Reader::open(id, max_height).map(|inner| CameraCapture { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = (id, max_height);
            Err(Error(NOT_SUPPORTED.into()))
        }
    }

    /// The camera's picture size.
    pub fn size(&self) -> (u32, u32) {
        #[cfg(windows)]
        {
            self.inner.size()
        }
        #[cfg(not(windows))]
        {
            (0, 0)
        }
    }

    /// The camera's name.
    pub fn name(&self) -> String {
        #[cfg(windows)]
        {
            self.inner.name()
        }
        #[cfg(not(windows))]
        {
            String::new()
        }
    }

    /// The newest picture since the last call (`None`: none yet). An error when the camera
    /// stopped (unplugged, taken by another app).
    pub fn grab(&mut self) -> Result<Option<Frame>> {
        #[cfg(windows)]
        {
            self.inner.grab()
        }
        #[cfg(not(windows))]
        {
            Err(Error(NOT_SUPPORTED.into()))
        }
    }
}

/// Where [`Loopback`] delivers the sound: interleaved float samples in −1 … 1.
pub type SoundSink = Box<dyn FnMut(&[f32]) + Send>;

/// The system sound being recorded (WASAPI loopback of the default output), on a thread of its
/// own until dropped.
pub struct Loopback {
    #[cfg(windows)]
    inner: loopback::Capture,
}

impl Loopback {
    /// Start; `sink` gets the samples at [`rate`](Self::rate) with [`channels`](Self::channels).
    pub fn start(sink: SoundSink) -> Result<Loopback> {
        #[cfg(windows)]
        {
            loopback::Capture::start(sink).map(|inner| Loopback { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = sink;
            Err(Error("Recording the computer's sound needs Windows.".into()))
        }
    }

    pub fn rate(&self) -> u32 {
        #[cfg(windows)]
        {
            self.inner.rate
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    pub fn channels(&self) -> u16 {
        #[cfg(windows)]
        {
            self.inner.channels
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Why it stopped delivering (the output device went away), if it did.
    pub fn error(&self) -> Option<String> {
        #[cfg(windows)]
        {
            self.inner.error()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}
