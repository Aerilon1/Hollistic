//! The primary GPU of a machine with two discrete ones.
//!
//! Vulkan lists physical devices in the driver's order, which flipped between this machine's
//! RTX 5060 Ti (primary slot) and RTX 2080 Ti (a slower PCIe slot) across boots, and
//! `request_adapter(HighPerformance)` takes the first discrete one it is given. With two or more
//! discrete Vulkan adapters that all report their PCI bus id, [`GpuContext::request`] takes the
//! one in the lowest bus slot instead (what `nvidia-smi` lists first). One discrete adapter, a
//! missing bus id, `WGPU_POWER_PREF` or another backend: wgpu's own choice, as before (an instance
//! without Vulkan decides among its Direct3D 12 adapters, see [`primary_adapter`]).

/// The index in `adapters` (`(is a discrete GPU, PCI bus id)`, Vulkan adapters only) of the
/// discrete adapter in the lowest bus slot; `None` unless two or more discrete adapters all have a
/// bus id.
pub(crate) fn primary_index(adapters: &[(bool, &str)]) -> Option<usize> {
    let discrete: Vec<(usize, String)> = adapters.iter().enumerate().filter(|(_, (d, _))| *d).map(|(i, (_, bus))| (i, bus.trim().to_lowercase())).collect();
    if discrete.len() < 2 || discrete.iter().any(|(_, bus)| bus.is_empty()) {
        return None;
    }
    discrete.into_iter().min_by(|a, b| a.1.cmp(&b.1)).map(|(i, _)| i)
}

/// The primary discrete Vulkan adapter of `instance`, when [`primary_index`] can name one. 3092
/// review: an instance without Vulkan (`WGPU_BACKEND=dx12`, the tests' Direct3D 12 device) decides
/// among its Direct3D 12 adapters the same way (wgpu reports their bus id in the same format).
/// Logs (once per process) when the instance listed no Vulkan adapter.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn primary_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    primary_among(instance, true).await
}

/// [`primary_adapter`]; `note`: log a Vulkan fallback (the tests' own
/// single-backend devices don't, their instance has no Vulkan on purpose).
#[cfg(not(target_arch = "wasm32"))]
async fn primary_among(instance: &wgpu::Instance, note: bool) -> Option<wgpu::Adapter> {
    if std::env::var_os("WGPU_POWER_PREF").is_some() {
        return None;
    }
    let mut all = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    if all.is_empty() {
        all = instance.enumerate_adapters(wgpu::Backends::DX12).await;
        if note {
            note_vulkan_fallback(wgpu::Backend::Dx12, all.len());
        }
    }
    let infos: Vec<wgpu::AdapterInfo> = all.iter().map(wgpu::Adapter::get_info).collect();
    let rows: Vec<(bool, &str)> = infos.iter().map(|i| (i.device_type == wgpu::DeviceType::DiscreteGpu, i.device_pci_bus_id.as_str())).collect();
    let i = primary_index(&rows)?;
    (i < all.len()).then(|| all.swap_remove(i))
}

/// The first Vulkan fallback's note (the gpu tests' shared device prints it).
static VULKAN_FALLBACK: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The note of this process's Vulkan fallback, if [`primary_adapter`] made one.
#[cfg(test)]
pub(crate) fn vulkan_fallback() -> Option<&'static str> {
    VULKAN_FALLBACK.get().map(String::as_str)
}

/// Log the fallback once, at [`vulkan_fallback_note`]'s level.
#[cfg(not(target_arch = "wasm32"))]
fn note_vulkan_fallback(fallback: wgpu::Backend, adapters: usize) {
    let (level, text) = vulkan_fallback_note(fallback, adapters, std::env::var("WGPU_BACKEND").ok().as_deref());
    if VULKAN_FALLBACK.set(text.clone()).is_ok() {
        log::log!(target: "effectcraft_gpu", level, "{text}");
    }
}

/// What [`primary_adapter`] logs when the instance listed no Vulkan adapter and it
/// chose among `fallback`'s `adapters` instead (integration 76's tests came up on Direct3D 12
/// under load and nothing said why). `wgpu_backend`: `WGPU_BACKEND` when set; one that leaves
/// Vulkan out asked for this (info), anything else is the driver listing none (a warning).
pub(crate) fn vulkan_fallback_note(fallback: wgpu::Backend, adapters: usize, wgpu_backend: Option<&str>) -> (log::Level, String) {
    let asked = wgpu_backend.filter(|b| !wgpu::Backends::from_comma_list(b).contains(wgpu::Backends::VULKAN));
    let (level, why) = match asked {
        Some(b) => (log::Level::Info, format!("WGPU_BACKEND={b} leaves Vulkan out")),
        None => (log::Level::Warn, "the Vulkan driver listed none".to_string()),
    };
    (level, format!("GPU: no Vulkan adapter ({why}); falling back to {fallback:?} ({adapters} adapter{})", if adapters == 1 { "" } else { "s" }))
}

/// One adapter in the editor window's list, as [`window_index`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct WindowRow<'a> {
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    /// The PCI bus id wgpu reports (`""`: none).
    pub bus: &'a str,
    /// The window's surface can be presented by this adapter (`true` when there is no surface yet).
    pub compatible: bool,
}

/// Which of the window's adapters to open: the primary GPU ([`primary_index`]
/// among the Vulkan rows, or the Direct3D 12 rows when there is no Vulkan one) when the window's
/// surface can use it; otherwise the best compatible one: the primary card on another backend
/// First, then `request_adapter(HighPerformance)`'s order (discrete, integrated,
/// other, virtual, CPU; the first on a tie). `None`: none is compatible.
pub fn window_index(rows: &[WindowRow]) -> Option<usize> {
    window_choice(rows).map(|(i, _)| i)
}

/// Which rule [`window_choice`] chose the window's adapter by (the log says it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowRule {
    /// The primary GPU (lowest PCI slot of the discrete ones), on the list's main backend.
    Primary,
    /// The primary's surface check failed there: the same card on another backend.
    PrimaryOtherBackend,
    /// The primary can't present on any backend: wgpu's HighPerformance order took another card.
    FallbackPrimaryCannotPresent,
    /// No primary to name (one discrete adapter, a missing bus id, OpenGL only): wgpu's order.
    FallbackNoPrimary,
}

impl WindowRule {
    /// The words of the `window adapter:` line, for the chosen row's `backend`.
    pub fn describe(self, backend: wgpu::Backend) -> String {
        match self {
            WindowRule::Primary => "the primary".to_string(),
            WindowRule::PrimaryOtherBackend => format!("the primary card on {backend:?}"),
            WindowRule::FallbackPrimaryCannotPresent => "fallback: the primary can't present to the window".to_string(),
            WindowRule::FallbackNoPrimary => "fallback: no primary (needs two discrete adapters with PCI bus ids), wgpu's order".to_string(),
        }
    }
}

/// The `window adapter:` log line: the card, its backend and PCI bus id, the rule that
/// chose it and how many adapters were listed.
pub fn window_line(name: &str, backend: wgpu::Backend, bus: &str, rule: WindowRule, adapters: usize) -> String {
    format!("window adapter: {name} ({backend:?}, PCI {bus}), {} of {adapters} adapters", rule.describe(backend))
}

/// [`window_index`] with the rule that chose the row.
pub fn window_choice(rows: &[WindowRow]) -> Option<(usize, WindowRule)> {
    use wgpu::{Backend, DeviceType};
    let backend = if rows.iter().any(|r| r.backend == Backend::Vulkan) { Backend::Vulkan } else { Backend::Dx12 };
    let same: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].backend == backend).collect();
    let keyed: Vec<(bool, &str)> = same.iter().map(|&i| (rows[i].device_type == DeviceType::DiscreteGpu, rows[i].bus)).collect();
    let primary = primary_index(&keyed).and_then(|k| same.get(k).copied());
    if let Some(i) = primary.filter(|&i| rows[i].compatible) {
        return Some((i, WindowRule::Primary));
    }
    // Wgpu-core's `get_order` for HighPerformance (`Other` before virtual and CPU).
    let rank = |t: DeviceType| match t {
        DeviceType::DiscreteGpu => 0,
        DeviceType::IntegratedGpu => 1,
        DeviceType::Other => 2,
        DeviceType::VirtualGpu => 3,
        DeviceType::Cpu => 4,
    };
    let primary_bus = primary.and_then(|i| rows.get(i)).map(|r| r.bus.trim().to_lowercase());
    let elsewhere = |i: usize| primary_bus.as_deref() != Some(rows[i].bus.trim().to_lowercase().as_str());
    let i = (0..rows.len()).filter(|&i| rows[i].compatible).min_by_key(|&i| (elsewhere(i), rank(rows[i].device_type)))?;
    let rule = match primary {
        None => WindowRule::FallbackNoPrimary,
        Some(_) if !elsewhere(i) => WindowRule::PrimaryOtherBackend,
        Some(_) => WindowRule::FallbackPrimaryCannotPresent,
    };
    Some((i, rule))
}

/// eframe's `native_adapter_selector` for the editor window: [`window_index`] over
/// `adapters`, each checked against `surface`. Not used with `WGPU_POWER_PREF` (the app leaves
/// eframe's own choice then, as [`primary_adapter`] does).
#[cfg(not(target_arch = "wasm32"))]
pub fn window_adapter(adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>) -> Result<wgpu::Adapter, String> {
    window_adapter_with_rule(adapters, surface).map(|(a, _)| a)
}

/// [`window_adapter`] with the rule that chose the adapter.
#[cfg(not(target_arch = "wasm32"))]
pub fn window_adapter_with_rule(adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>) -> Result<(wgpu::Adapter, WindowRule), String> {
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(wgpu::Adapter::get_info).collect();
    let rows: Vec<WindowRow> = adapters
        .iter()
        .zip(&infos)
        .map(|(a, i)| WindowRow {
            backend: i.backend,
            device_type: i.device_type,
            bus: i.device_pci_bus_id.as_str(),
            compatible: surface.is_none_or(|s| a.is_surface_supported(s)),
        })
        .collect();
    let (i, rule) = window_choice(&rows).ok_or_else(|| format!("none of the {} adapters can present to the window", adapters.len()))?;
    adapters.get(i).cloned().map(|a| (a, rule)).ok_or_else(|| "adapter index out of range".to_string())
}

#[cfg(target_arch = "wasm32")]
pub(crate) async fn primary_adapter(_: &wgpu::Instance) -> Option<wgpu::Adapter> {
    None
}

/// The tests' own devices (`tests_fx_sig`'s Vulkan / Direct3D 12 pair, …): the
/// primary adapter of `instance`, else wgpu's choice for `power`. Without it the Vulkan / Direct3D
/// 12 parity checks could compare two different cards.
#[cfg(test)]
pub(crate) fn primary_or(instance: &wgpu::Instance, power: wgpu::PowerPreference) -> Option<wgpu::Adapter> {
    pollster::block_on(primary_among(instance, false))
        .or_else(|| pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: power, ..Default::default() })).ok())
}

#[cfg(test)]
mod tests {
    use super::{WindowRow, WindowRule, primary_index, vulkan_fallback_note, window_choice, window_index, window_line};
    use wgpu::{Backend, DeviceType};

    fn row(backend: Backend, device_type: DeviceType, bus: &str, compatible: bool) -> WindowRow<'_> {
        WindowRow { backend, device_type, bus, compatible }
    }

    /// The machine's adapters in both orders Vulkan listed them in (the AMD
    /// integrated GPU between them, the Direct3D 12 twins after): the window gets the 5060 Ti.
    #[test]
    fn the_window_opens_the_primary_gpu_in_either_order() {
        use Backend::{Dx12, Vulkan};
        use DeviceType::{DiscreteGpu as D, IntegratedGpu as I};
        let ti = |b, c| row(b, D, "0000:01:00.0", c);
        let ti2080 = |b, c| row(b, D, "0000:05:00.0", c);
        let igpu = |b| row(b, I, "0000:0c:00.0", true);
        let a = [ti(Vulkan, true), igpu(Vulkan), ti2080(Vulkan, true), ti(Dx12, true), ti2080(Dx12, true)];
        let b = [ti2080(Vulkan, true), igpu(Vulkan), ti(Vulkan, true), ti2080(Dx12, true), ti(Dx12, true)];
        assert_eq!(window_index(&a), Some(0));
        assert_eq!(window_index(&b), Some(2));
        // Window Graphics = Direct3D 12 only: the primary among those.
        assert_eq!(window_index(&[ti2080(Dx12, true), ti(Dx12, true)]), Some(1));
    }

    /// The window's surface decides first: an incompatible primary falls back to the best compatible
    /// adapter (a discrete one before the integrated one), and none compatible is an error.
    #[test]
    fn the_surface_check_stays() {
        use Backend::Vulkan;
        use DeviceType::{DiscreteGpu as D, IntegratedGpu as I};
        let rows = [row(Vulkan, I, "0000:0c:00.0", true), row(Vulkan, D, "0000:05:00.0", true), row(Vulkan, D, "0000:01:00.0", false)];
        assert_eq!(window_index(&rows), Some(1));
        assert_eq!(window_index(&[row(Vulkan, D, "0000:01:00.0", false), row(Vulkan, D, "0000:05:00.0", false)]), None);
        assert_eq!(window_index(&[]), None);
    }

    /// When the primary's Vulkan adapter can't present, its Direct3D 12 twin is taken
    /// before the other discrete card (still the same GPU as the headless renderer and NVENC), and
    /// the last resort follows wgpu's own type order (an `Other` adapter before a CPU one: WARP).
    #[test]
    fn the_fallback_keeps_the_primary_card_and_wgpus_order() {
        use Backend::{Dx12, Gl, Vulkan};
        use DeviceType::{Cpu, DiscreteGpu as D, Other};
        let rows = [
            row(Vulkan, D, "0000:05:00.0", true),
            row(Vulkan, D, "0000:01:00.0", false),
            row(Dx12, D, "0000:05:00.0", true),
            row(Dx12, D, "0000:01:00.0", true),
        ];
        assert_eq!(window_index(&rows), Some(3));
        assert_eq!(window_index(&[row(Dx12, Cpu, "", true), row(Gl, Other, "", true)]), Some(1));
    }

    /// One discrete GPU (most machines), a missing bus id or an OpenGL-only list: eframe's own kind of
    /// choice (discrete before integrated, the first on a tie).
    #[test]
    fn nothing_else_changes_the_windows_choice() {
        use Backend::{Gl, Vulkan};
        use DeviceType::{DiscreteGpu as D, IntegratedGpu as I};
        assert_eq!(window_index(&[row(Vulkan, I, "0000:00:02.0", true), row(Vulkan, D, "0000:01:00.0", true)]), Some(1));
        assert_eq!(window_index(&[row(Vulkan, D, "", true), row(Vulkan, D, "0000:01:00.0", true)]), Some(0));
        assert_eq!(window_index(&[row(Gl, I, "", true), row(Gl, D, "", true)]), Some(1));
    }

    /// The rule that chose, for each case above: the primary, the primary's card on
    /// another backend, a fallback because it can't present anywhere, and no primary to name.
    #[test]
    fn the_log_names_the_rule_that_chose() {
        use Backend::{Dx12, Gl, Vulkan};
        use DeviceType::{DiscreteGpu as D, IntegratedGpu as I};
        use WindowRule::{FallbackNoPrimary, FallbackPrimaryCannotPresent, Primary, PrimaryOtherBackend};
        // Both orders of the machine's two cards: the primary.
        assert_eq!(window_choice(&[row(Dx12, D, "0000:05:00.0", true), row(Dx12, D, "0000:01:00.0", true)]), Some((1, Primary)));
        let vk = [row(Vulkan, D, "0000:01:00.0", true), row(Vulkan, I, "0000:0c:00.0", true), row(Vulkan, D, "0000:05:00.0", true)];
        assert_eq!(window_choice(&vk), Some((0, Primary)));
        // The primary's Vulkan adapter can't present: its Direct3D 12 twin.
        let twin = [
            row(Vulkan, D, "0000:05:00.0", true),
            row(Vulkan, D, "0000:01:00.0", false),
            row(Dx12, D, "0000:05:00.0", true),
            row(Dx12, D, "0000:01:00.0", true),
        ];
        assert_eq!(window_choice(&twin), Some((3, PrimaryOtherBackend)));
        // The primary can't present anywhere: the other discrete card.
        let none = [row(Vulkan, I, "0000:0c:00.0", true), row(Vulkan, D, "0000:05:00.0", true), row(Vulkan, D, "0000:01:00.0", false)];
        assert_eq!(window_choice(&none), Some((1, FallbackPrimaryCannotPresent)));
        // No primary to name: one discrete GPU, a missing bus id, OpenGL only.
        assert_eq!(window_choice(&[row(Vulkan, I, "0000:00:02.0", true), row(Vulkan, D, "0000:01:00.0", true)]), Some((1, FallbackNoPrimary)));
        assert_eq!(window_choice(&[row(Vulkan, D, "", true), row(Vulkan, D, "0000:01:00.0", true)]), Some((0, FallbackNoPrimary)));
        assert_eq!(window_choice(&[row(Gl, I, "", true), row(Gl, D, "", true)]), Some((1, FallbackNoPrimary)));
        // None compatible: no rule.
        assert_eq!(window_choice(&[row(Vulkan, D, "0000:01:00.0", false), row(Vulkan, D, "0000:05:00.0", false)]), None);
    }

    /// The `window adapter:` line: the plain primary reads as it did before, the other
    /// rules name themselves.
    #[test]
    fn the_window_line_words_each_rule() {
        let line = |rule, backend| window_line("NVIDIA GeForce RTX 5060 Ti", backend, "0000:01:00.0", rule, 8);
        assert_eq!(
            line(WindowRule::Primary, Backend::Vulkan),
            "window adapter: NVIDIA GeForce RTX 5060 Ti (Vulkan, PCI 0000:01:00.0), the primary of 8 adapters"
        );
        assert_eq!(
            line(WindowRule::PrimaryOtherBackend, Backend::Dx12),
            "window adapter: NVIDIA GeForce RTX 5060 Ti (Dx12, PCI 0000:01:00.0), the primary card on Dx12 of 8 adapters"
        );
        assert!(line(WindowRule::FallbackPrimaryCannotPresent, Backend::Vulkan).contains("fallback: the primary can't present"));
        assert!(line(WindowRule::FallbackNoPrimary, Backend::Gl).contains("fallback: no primary"));
    }

    /// The same two cards in both enumeration orders: the 5060 Ti (bus 01) is picked either way.
    #[test]
    fn the_primary_gpu_is_the_discrete_one_in_the_lowest_bus_slot() {
        let a = [(true, "0000:01:00.0"), (false, "0000:0c:00.0"), (true, "0000:05:00.0")];
        let b = [(true, "0000:05:00.0"), (false, "0000:0c:00.0"), (true, "0000:01:00.0")];
        assert_eq!(primary_index(&a), Some(0));
        assert_eq!(primary_index(&b), Some(2));
        // Hex digits compare case-insensitively: bus 0a is above bus 02.
        assert_eq!(primary_index(&[(true, "0000:0A:00.0"), (true, "0000:02:00.0")]), Some(1));
    }

    /// Fewer than two discrete adapters, or one without a bus id: wgpu's choice stands.
    #[test]
    fn nothing_else_is_decided_here() {
        assert_eq!(primary_index(&[]), None);
        assert_eq!(primary_index(&[(true, "0000:01:00.0"), (false, "0000:0c:00.0")]), None);
        assert_eq!(primary_index(&[(true, "0000:01:00.0"), (true, "")]), None);
    }

    /// The Vulkan fallback's note: the backend it fell back to, how many adapters
    /// it found there, and why (asked for by `WGPU_BACKEND`, else a warning).
    #[test]
    fn the_vulkan_fallback_says_why() {
        let (level, text) = vulkan_fallback_note(wgpu::Backend::Dx12, 2, None);
        assert_eq!(level, log::Level::Warn);
        assert_eq!(text, "GPU: no Vulkan adapter (the Vulkan driver listed none); falling back to Dx12 (2 adapters)");
        let (level, text) = vulkan_fallback_note(wgpu::Backend::Dx12, 1, Some("dx12"));
        assert_eq!(level, log::Level::Info);
        assert_eq!(text, "GPU: no Vulkan adapter (WGPU_BACKEND=dx12 leaves Vulkan out); falling back to Dx12 (1 adapter)");
        // A WGPU_BACKEND that includes Vulkan didn't ask for the fallback.
        assert_eq!(vulkan_fallback_note(wgpu::Backend::Dx12, 0, Some("vulkan,dx12")).0, log::Level::Warn);
    }

    /// On this machine's real adapters the window's choice is the one the headless
    /// renderer opens (no device is created; no adapter at all: nothing to compare).
    #[test]
    fn the_window_and_the_headless_renderer_open_the_same_gpu() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        let Ok((window, rule)) = super::window_adapter_with_rule(&adapters, None) else {
            eprintln!("skipping: no adapter");
            return;
        };
        let (w, headless) = (window.get_info(), pollster::block_on(super::primary_adapter(&instance)).map(|a| a.get_info()));
        eprintln!(
            "{}; headless: {:?}",
            super::window_line(&w.name, w.backend, &w.device_pci_bus_id, rule, adapters.len()),
            headless.as_ref().map(|h| (&h.name, &h.device_pci_bus_id))
        );
        if let Some(h) = headless {
            assert_eq!((&w.name, &w.device_pci_bus_id), (&h.name, &h.device_pci_bus_id));
        }
    }
}
