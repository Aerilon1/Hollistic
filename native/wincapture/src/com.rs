//! COM for the capture calls, and Windows errors as [`Error`]s.
//!
//! The process keeps one multithreaded apartment alive for good (`CoIncrementMTAUsage`, once):
//! threads that never joined an apartment run in it implicitly, and a thread already in one
//! (the UI thread is single-threaded for drag and drop and file dialogs) keeps its own. Nothing
//! is ever uninitialised: the `windows` crate caches WinRT activation factories for the whole
//! process, and a factory cached before the last `CoUninitialize` crashes when used after it
//! (that was the first version of this module).

use std::sync::Once;

use windows::Win32::System::Com::CoIncrementMTAUsage;

use crate::Error;

/// COM is usable on the calling thread (see the module doc). A guard, so the places that need
/// COM say so; dropping it undoes nothing.
pub(crate) struct Com;

impl Com {
    pub(crate) fn init() -> Com {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: plain call; the cookie is deliberately never released (the apartment lives
            // as long as the process).
            let _ = unsafe { CoIncrementMTAUsage() };
        });
        Com
    }
}

/// `what` failed with `e`.
pub(crate) fn err(what: &str, e: windows::core::Error) -> Error {
    Error(format!("{what} ({e})"))
}
