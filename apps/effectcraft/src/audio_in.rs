//! Hollistic: the microphone for Record Voice-Over, through cpal's input (beside the output in
//! `audio_out.rs`). Restored from the removed Speech Studio recorder and reduced to what a plain
//! recorder needs: list the inputs, open one at its own rate, format and channel count, and push
//! its samples to the take ([`effectcraft_engine::commands::voice_record`] does the rest).
//!
//! The stream is not `Send` on every platform, so it lives on a small thread that owns it until
//! stopped. Windows: when the microphone privacy setting denies access, opening says how to turn
//! it on instead of recording silence; the setting is only read.
//!
//! `EFFECTCRAFT_FAKE_MIC=sine` replaces the microphones with a synthetic one (a tone, then
//! silence, in real time): demos through the control channel never open a real microphone.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use effectcraft_engine::commands::voice_record::rec::{MicDevice, MicFeed, MicFormat, MicHost, MicStream, Opened, Samples, SyntheticMic};

/// What to do when Windows' privacy setting blocks the microphone.
pub const PRIVACY: &str = "Windows is blocking the microphone. Open Settings > Privacy & security > Microphone, turn on \"Microphone access\" and \"Let desktop apps access your microphone\", then try again.";

/// The microphones to register (`EFFECTCRAFT_FAKE_MIC=sine`: a synthetic one).
pub fn host() -> Arc<dyn MicHost> {
    if std::env::var("EFFECTCRAFT_FAKE_MIC").is_ok_and(|v| v.eq_ignore_ascii_case("sine")) {
        let mut tone = SyntheticMic::sine_then_silence(1.5, 0.3, 48_000);
        tone.extend(SyntheticMic::sine_then_silence(0.5, 0.95, 48_000));
        let mut m = SyntheticMic::new(tone, 48_000);
        m.name = "Test tone (no microphone)".into();
        m.realtime = true;
        m.then_silence = true;
        return Arc::new(m);
    }
    Arc::new(CpalMics)
}

/// A cpal error, with the privacy setting named when Windows refused access.
pub(crate) fn explain(e: &str) -> String {
    let l = e.to_lowercase();
    if ["0x80070005", "access is denied", "e_accessdenied", "access denied"].iter().any(|k| l.contains(k)) {
        PRIVACY.to_string()
    } else if ["exclusive", "0x8889000a", "device in use", "audclnt_e_device_in_use"].iter().any(|k| l.contains(k)) {
        "Another app is using the microphone on its own (exclusive mode). Close that app, or turn off \"Allow applications to take exclusive control\" in the microphone's Windows sound properties.".to_string()
    } else if ["no longer available", "not available", "device not found", "0x88890004"].iter().any(|k| l.contains(k)) {
        "The microphone was unplugged or switched off.".to_string()
    } else {
        format!("Microphone problem: {e}")
    }
}

/// Whether `reg query … /v Value` output says `Deny`.
pub(crate) fn denied_in(out: &str) -> bool {
    out.lines().any(|l| {
        let w: Vec<&str> = l.split_whitespace().collect();
        w.first() == Some(&"Value") && w.get(1) == Some(&"REG_SZ") && w.get(2).is_some_and(|v| v.eq_ignore_ascii_case("Deny"))
    })
}

/// Windows' microphone consent (the whole device, this user, desktop apps) says Deny. Read with
/// `reg query` (no window); unreadable counts as allowed.
#[cfg(windows)]
fn consent_denied() -> bool {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";
    let reg = std::env::var_os("SystemRoot").map(|r| PathBuf::from(r).join("System32").join("reg.exe")).unwrap_or_else(|| PathBuf::from("reg.exe"));
    [format!(r"HKLM\{KEY}"), format!(r"HKCU\{KEY}"), format!(r"HKCU\{KEY}\NonPackaged")].iter().any(|k| {
        std::process::Command::new(&reg)
            .args(["query", k.as_str(), "/v", "Value"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .is_ok_and(|o| denied_in(&String::from_utf8_lossy(&o.stdout)))
    })
}

#[cfg(not(windows))]
fn consent_denied() -> bool {
    let _ = PathBuf::new();
    false
}

#[allow(deprecated)]
fn name_of(d: &cpal::Device) -> Option<String> {
    d.name().ok()
}

/// The named input device, or the default one when `name` is empty.
fn device(name: &str) -> Result<cpal::Device, String> {
    let host = cpal::default_host();
    if name.is_empty() {
        return host.default_input_device().ok_or_else(|| "No microphone found. Plug one in (or switch it on), then try again.".to_string());
    }
    host.input_devices()
        .map_err(|e| explain(&e.to_string()))?
        .find(|d| name_of(d).as_deref() == Some(name))
        .ok_or_else(|| format!("The microphone \"{name}\" isn't connected any more. Plug it back in, or pick another one."))
}

/// cpal's microphones.
pub struct CpalMics;

impl MicHost for CpalMics {
    fn devices(&self) -> Result<Vec<MicDevice>, String> {
        if consent_denied() {
            return Err(PRIVACY.into());
        }
        let host = cpal::default_host();
        let def = host.default_input_device().as_ref().and_then(name_of);
        let list = host.input_devices().map_err(|e| explain(&e.to_string()))?;
        let mut out: Vec<MicDevice> = vec![];
        for n in list.filter_map(|d| name_of(&d)) {
            if !out.iter().any(|d| d.name == n) {
                out.push(MicDevice { default: def.as_deref() == Some(n.as_str()), name: n });
            }
        }
        Ok(out)
    }

    fn open(&self, name: &str, feed: Arc<MicFeed>) -> Result<Opened, String> {
        if consent_denied() {
            return Err(PRIVACY.into());
        }
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(String, MicFormat), String>>();
        let want = name.to_string();
        let thread = std::thread::Builder::new()
            .name("hollistic-audio-in".into())
            .spawn(move || {
                let fail = |e: String| {
                    let _ = ready_tx.send(Err(e));
                };
                let dev = match device(&want) {
                    Ok(d) => d,
                    Err(e) => return fail(e),
                };
                let sup = match dev.default_input_config() {
                    Ok(c) => c,
                    Err(e) => return fail(explain(&e.to_string())),
                };
                let cfg: cpal::StreamConfig = sup.config();
                let format = MicFormat { rate: cfg.sample_rate.0, channels: cfg.channels };
                let errs = feed.clone();
                let on_err = move |e: cpal::StreamError| errs.fail(explain(&e.to_string()));
                macro_rules! build {
                    ($t:ty, $v:ident) => {{
                        let f = feed.clone();
                        dev.build_input_stream(&cfg, move |d: &[$t], _: &cpal::InputCallbackInfo| f.push(Samples::$v(d)), on_err, None)
                    }};
                }
                let stream = match sup.sample_format() {
                    cpal::SampleFormat::F32 => build!(f32, F32),
                    cpal::SampleFormat::F64 => build!(f64, F64),
                    cpal::SampleFormat::I8 => build!(i8, I8),
                    cpal::SampleFormat::I16 => build!(i16, I16),
                    cpal::SampleFormat::I32 => build!(i32, I32),
                    cpal::SampleFormat::U8 => build!(u8, U8),
                    cpal::SampleFormat::U16 => build!(u16, U16),
                    f => {
                        return fail(format!(
                            "The microphone sends sound in a format Hollistic can't record ({f:?}). Pick another format for it in Windows' sound settings."
                        ));
                    }
                };
                let stream = match stream.map_err(|e| explain(&e.to_string())).and_then(|s| s.play().map(|_| s).map_err(|e| explain(&e.to_string()))) {
                    Ok(s) => s,
                    Err(e) => return fail(e),
                };
                let shown = name_of(&dev).unwrap_or_else(|| "Microphone".into());
                let _ = ready_tx.send(Ok((shown, format)));
                let _ = stop_rx.recv();
                drop(stream);
            })
            .map_err(|e| e.to_string())?;
        let mut stream = CpalIn { stop: Some(stop_tx), thread: Some(thread) };
        match ready_rx.recv() {
            Ok(Ok((name, format))) => Ok(Opened { name, format, stream: Box::new(stream) }),
            Ok(Err(e)) => {
                stream.stop();
                Err(e)
            }
            Err(e) => {
                stream.stop();
                Err(format!("Microphone problem: {e}"))
            }
        }
    }
}

struct CpalIn {
    stop: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl MicStream for CpalIn {
    fn stop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for CpalIn {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusals_say_what_to_do() {
        assert_eq!(explain("A backend-specific error has occurred: Access is denied. (0x80070005)"), PRIVACY);
        assert_eq!(explain("E_ACCESSDENIED"), PRIVACY);
        assert!(explain("AUDCLNT_E_DEVICE_IN_USE").contains("exclusive"));
        assert!(explain("The requested device is no longer available.").contains("unplugged"));
        assert!(explain("something odd").starts_with("Microphone problem"));
    }

    #[test]
    fn the_consent_value_is_read_from_reg_query() {
        let deny = "\r\nHKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\microphone\r\n    Value    REG_SZ    Deny\r\n\r\n";
        assert!(denied_in(deny));
        assert!(!denied_in(&deny.replace("Deny", "Allow")));
        assert!(!denied_in("ERROR: The system was unable to find the specified registry key or value."));
    }

    /// The real default microphone, 3 s, written as a take. Opens the user's microphone, so it
    /// only runs by hand: `cargo test -p effectcraft --profile gate --bin effectcraft
    /// record_from_the_real_microphone -- --ignored --nocapture`.
    #[test]
    #[ignore = "opens the real microphone: run only by hand"]
    fn record_from_the_real_microphone() {
        use effectcraft_engine::commands::voice_record::rec::{Take, TakeOptions};
        let mics = CpalMics;
        eprintln!("devices: {:?}", mics.devices());
        let dir = std::env::var_os("HOLLISTIC_MIC_TEST_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("hollistic-mic-test-{}.wav", std::process::id()));
        let t = Take::start(&mics, "", TakeOptions::new(path.clone())).expect("a microphone");
        let st = t.status();
        eprintln!("recording from {} at {} Hz, {} channel(s)", st.device, st.rate, st.channels);
        let t0 = std::time::Instant::now();
        let mut peak = 0.0f32;
        while t0.elapsed() < std::time::Duration::from_secs(3) {
            peak = peak.max(t.status().level);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let f = t.stop().expect("it stops");
        eprintln!("wrote {} ({:.2} s, peak {peak:.3}, stopped because: {:?})", f.path.display(), f.seconds(), f.error);
        assert!(f.seconds() > 2.5);
    }
}
