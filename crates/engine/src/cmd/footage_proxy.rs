//! Hollistic: proxies for footage. A proxy is a smaller copy of a video clip (half or a
//! quarter of its size, H.264 8-bit 4:2:0, which the NVIDIA decoder and the built-in decoder both
//! play quickly) that the viewer plays instead of the original. Export always reads the original:
//! a render queue item's Proxy Use is Use No Proxies unless an agent asks otherwise.
//!
//! - `media.makeProxy {items?|item?, size?, folder?, wait?}` (**File ▸ Proxies ▸ Make Proxy
//!   (Half Size)** / **(Quarter Size)**, the Media panel's right-click menu): a background job
//!   (Window ▸ Progress, `jobs.cancel`) that renders each selected clip at the proxy size through
//!   the export layer (NVENC when the card has it, the software encoder otherwise) into the proxy
//!   folder, then attaches it as the item's proxy (`item.proxy`, Use Proxy on; one undo step per
//!   clip, so a cancelled job keeps the proxies already made). The proxy folder is
//!   `<disk cache>\Proxies\<project>` (Settings ▸ Disk ▸ Disk Cache), else beside the saved
//!   project, else the system's temporary folder.
//! - `media.useProxies {on?}` (**File ▸ Proxies ▸ Use Proxies**): every proxy on or off at once
//!   (the Media panel's proxy box switches one).
//! - Settings ▸ Import ▸ Make proxies for heavy clips on import: after an import, clips that are
//!   4K or larger, 10-bit HEVC or variable frame rate ([`heavy_reasons`]) get one ([`after_import`]).
//!
//! Proxies are saved with the project (`Item::proxy`). A proxy whose file is gone (the cache was
//! cleared) is marked missing by the footage check and the viewer shows the original instead.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_project::render_queue::{
    AudioOutput, Channels, OutputFormat, OutputModule, ProxyUse, RenderQuality, RenderQueueItem, RenderSettings, TimeSpan, VideoEncoder,
};
use effectcraft_project::{AlphaMode, Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, has_project_selection, str_p};
use crate::{Result, Session, cmd};

const MAKE: &str = "media.makeProxy";

/// Why `f` is slow to play on a low-end PC: 4K or larger, HEVC of more than 8 bits, a variable
/// frame rate. Empty: it plays well as it is.
pub(crate) fn heavy_reasons(f: &Footage) -> Vec<&'static str> {
    let mut why = vec![];
    if !(f.has_video && matches!(f.kind, FootageKind::Video)) {
        return why;
    }
    if f.width.max(f.height) >= 3840 || u64::from(f.width) * u64::from(f.height) >= 3840 * 2160 * 9 / 10 {
        why.push("4K");
    }
    if f.codec.contains("HEVC") && (f.codec.contains("10-bit") || f.codec.contains("12-bit")) {
        why.push("10-bit HEVC");
    }
    if f.vfr {
        why.push("variable frame rate");
    }
    why
}

/// The proxy's scale for `size` (`auto`: half, a quarter above 4K).
fn scale_of(size: &str, f: &Footage) -> Option<f64> {
    match size {
        "half" => Some(0.5),
        "quarter" => Some(0.25),
        "auto" | "" => Some(if f.width.max(f.height) > 4096 { 0.25 } else { 0.5 }),
        _ => None,
    }
}

/// Video footage a proxy can be made of: `items`/`item`, else the Media panel's selection.
fn targets(s: &Session, p: &Value) -> Vec<ItemId> {
    let ids: Vec<ItemId> = match p.get("items").or(p.get("item")) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(ItemId).collect(),
        Some(Value::Number(n)) => n.as_u64().map(ItemId).into_iter().collect(),
        _ => s.state.project_selection.clone(),
    };
    ids.into_iter().filter(|i| s.project.item(*i).is_some_and(|it| matches!(&it.kind, ItemKind::Footage(f) if proxyable(f)))).collect()
}

fn proxyable(f: &Footage) -> bool {
    f.has_video && matches!(f.kind, FootageKind::Video | FootageKind::Sequence) && f.duration > effectcraft_time::Tick::ZERO
}

fn has_video_selected(s: &Session) -> std::result::Result<(), String> {
    has_project_selection(s)?;
    if targets(s, &Value::Null).is_empty() { Err("select one or more video clips in the Media panel".into()) } else { Ok(()) }
}

fn has_any_proxy(s: &Session) -> std::result::Result<(), String> {
    if s.project.items.values().any(|i| i.proxy.is_some()) { Ok(()) } else { Err("no clip has a proxy yet: make one first (File ▸ Proxies)".into()) }
}

/// File ▸ Proxies ▸ Use Proxies' check mark: every proxy is in use (and there is one).
pub(crate) fn proxies_in_use(s: &Session) -> bool {
    let mut any = false;
    for px in s.project.items.values().filter_map(|i| i.proxy.as_ref()) {
        if !px.enabled {
            return false;
        }
        any = true;
    }
    any
}

/// Where proxies of this project go (see the module docs).
fn default_folder(s: &Session) -> PathBuf {
    let project = s.path.as_deref().unwrap_or("unsaved").bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    if let Some(root) = crate::cache_budget::cache_root(s) {
        return root.join("Proxies").join(format!("{project:016x}"));
    }
    if let Some(dir) = s.path.as_deref().and_then(|p| Path::new(p).parent()).filter(|d| !d.as_os_str().is_empty()) {
        return dir.join("Proxies");
    }
    std::env::temp_dir().join("hollistic-proxies").join(format!("{project:016x}"))
}

/// A file name in `folder` not taken yet: `<clip>_half.mp4`, `<clip>_half_2.mp4`…
fn free_path(folder: &Path, f: &Footage, scale: f64, taken: &[PathBuf]) -> PathBuf {
    let stem: String = Path::new(&f.path)
        .file_stem()
        .map(|s| s.to_string_lossy().chars().map(|c| if c.is_alphanumeric() || "-_ ".contains(c) { c } else { '_' }).take(80).collect())
        .unwrap_or_else(|| "clip".into());
    let size = if scale <= 0.25 { "quarter" } else { "half" };
    (1..10_000)
        .map(|n| folder.join(if n == 1 { format!("{stem}_{size}.mp4") } else { format!("{stem}_{size}_{n}.mp4") }))
        .find(|p| !p.exists() && !taken.contains(p))
        .unwrap_or_else(|| folder.join(format!("{stem}_{size}_{}.mp4", std::process::id())))
}

/// One clip to make a proxy of.
struct Job {
    item: ItemId,
    name: String,
    footage: Footage,
    scale: f64,
    path: PathBuf,
}

/// The render queue item and project that render `job`'s proxy: a composition the size, rate and
/// length of the clip holding only it, rendered at the proxy scale to H.264 without sound.
fn proxy_render(project: &effectcraft_project::Project, job: &Job) -> (effectcraft_project::Project, RenderQueueItem) {
    let f = &job.footage;
    let mut p = project.clone();
    // The clip as it plays (its interpretation), without AI Processing: the proxy stands in for
    // the file, as a proxy set by hand does.
    if let Some(ItemKind::Footage(pf)) = p.item_mut(job.item).map(|i| &mut i.kind) {
        pf.ai.clear();
    }
    let (w, h) = (f.width.max(1), f.height.max(1));
    let mut comp = Comp::new(w, h, f.frame_rate, f.duration);
    let layer = effectcraft_project::build::layer(&mut p, &comp, &job.name, LayerSource::Footage { item: job.item }, (w, h), Some(f.duration));
    comp.layers.push(layer);
    let cid = p.add_item("Proxy", effectcraft_color::Label::None, None, ItemKind::Comp(Arc::new(comp)));
    let mut it = RenderQueueItem::new(1, cid);
    it.settings = RenderSettings {
        quality: RenderQuality::Best,
        resolution: job.scale,
        time_span: TimeSpan::LengthOfComp,
        // Never a proxy of a proxy.
        proxy_use: ProxyUse::UseNone,
        ..RenderSettings::default()
    };
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.encoder = VideoEncoder::Auto;
    om.audio = AudioOutput::Off;
    om.channels = Channels::Rgb;
    // A key frame every half second: scrubbing seeks to one quickly.
    om.keyframe_interval = (f.frame_rate.as_f64() / 2.0).round().clamp(1.0, 60.0) as u32;
    om.output = job.path.to_string_lossy().to_string();
    it.output = om;
    (p, it)
}

fn make_proxy(s: &mut Session, p: &Value) -> Result<Value> {
    let items = targets(s, p);
    if items.is_empty() {
        return Err(bad(MAKE, "select one or more video clips in the Media panel"));
    }
    let exporter = s.exporter.clone().ok_or_else(|| bad(MAKE, "export is not available in this build"))?;
    if !exporter.formats().contains(&OutputFormat::H264) {
        return Err(bad(MAKE, "H.264 export is not available in this build"));
    }
    let importer = s.importer.clone().ok_or_else(|| bad(MAKE, "media import is not available in this build"))?;
    let size = str_p(p, "size").map(str::to_string).unwrap_or_else(|| s.prefs.import.proxy_size.clone());
    let folder = match str_p(p, "folder") {
        Some(f) if !f.trim().is_empty() => PathBuf::from(f),
        _ => default_folder(s),
    };
    let mut jobs: Vec<Job> = vec![];
    let mut skipped: Vec<String> = vec![];
    for id in items {
        let Some(it) = s.project.item(id) else { continue };
        let ItemKind::Footage(f) = &it.kind else { continue };
        if f.alpha != AlphaMode::Ignore {
            skipped.push(format!("{} has transparency, which an H.264 proxy can't keep", it.name));
            continue;
        }
        let scale = scale_of(&size, f).ok_or_else(|| bad(MAKE, format!("size: auto|half|quarter, not `{size}`")))?;
        let taken: Vec<PathBuf> = jobs.iter().map(|j| j.path.clone()).collect();
        let path = free_path(&folder, f, scale, &taken);
        jobs.push(Job { item: id, name: it.name.clone(), footage: f.clone(), scale, path });
    }
    if jobs.is_empty() {
        return Err(bad(MAKE, skipped.first().cloned().unwrap_or_else(|| "nothing to make a proxy of".into())));
    }
    std::fs::create_dir_all(&folder).map_err(|e| bad(MAKE, format!("couldn't make the proxy folder {}: {e}", folder.display())))?;
    let project = s.project.clone();
    let footage = s.footage.clone();
    let accel = s.accel.clone();
    let nested = s.prefs.general.switches_affect_nested_comps;
    let wait = b_p(p, "wait").unwrap_or(false);
    let label = match jobs.as_slice() {
        [one] => format!("Making a proxy of {}", one.name),
        many => format!("Making proxies of {} clips", many.len()),
    };
    s.spawn_task("proxy", label, wait, move |ctl| {
        let n = jobs.len() as u64;
        let mut made = vec![];
        let mut failed = skipped;
        for (k, job) in jobs.iter().enumerate() {
            if ctl.cancelled() {
                break;
            }
            ctl.message(if n > 1 { format!("{} ({} of {n})", job.name, k + 1) } else { job.name.clone() });
            let (proj, item) = proxy_render(&project, job);
            let path = job.path.to_string_lossy().to_string();
            let ej = crate::render_queue::ExportJob {
                project: &proj,
                footage: footage.as_ref(),
                expr: None,
                item: &item,
                accel: accel.as_deref(),
                path: &path,
                storage: None,
                label: format!("Proxy of {}", job.name),
                nested_switches: nested,
                disk: None,
                caches: None,
                renderer: None,
                gpu_frames: None,
            };
            let base = k as u64 * 1000;
            let r =
                crate::render_queue::export_watched_with(exporter.as_ref(), &ej, &mut |d, t| ctl.progress(base + d.saturating_mul(1000) / t.max(1), n * 1000));
            match r {
                Ok(_) => {}
                Err(e) if e == crate::render_queue::CANCELLED || ctl.cancelled() => return Err(crate::render_queue::CANCELLED.into()),
                Err(e) => {
                    failed.push(format!("{}: {e}", job.name));
                    continue;
                }
            }
            let mut px = match importer.probe(&path) {
                Ok(f) if f.has_video => f,
                Ok(_) => {
                    failed.push(format!("{}: the proxy has no picture", job.name));
                    continue;
                }
                Err(e) => {
                    failed.push(format!("{}: {e}", job.name));
                    continue;
                }
            };
            // The proxy was rendered at the clip's own rate and length: it plays frame for frame.
            px.frame_rate = job.footage.frame_rate;
            px.loop_count = job.footage.loop_count;
            px.duration = job.footage.duration;
            let (id, original) = (job.item, job.footage.path.clone());
            made.push(job.name.clone());
            ctl.post(Box::new(move |s: &mut Session| {
                // The clip may have been deleted or replaced while its proxy was made.
                let same = s.project.item(id).is_some_and(|it| matches!(&it.kind, ItemKind::Footage(f) if f.path == original));
                if same {
                    super::proxy::set_proxy_footage(s, &[id], px)?;
                }
                Ok(Value::Null)
            }));
            ctl.progress((k as u64 + 1) * 1000, n * 1000);
        }
        let toast = match (made.len(), failed.as_slice()) {
            (0, [first, ..]) => return Err(format!("no proxy was made: {first}")),
            (m, []) => format!("Made {m} prox{}", if m == 1 { "y" } else { "ies" }),
            (m, [first, rest @ ..]) => {
                let more = if rest.is_empty() { String::new() } else { format!(" (and {} more)", rest.len()) };
                format!("Made {m} prox{}. {first}{more}", if m == 1 { "y" } else { "ies" })
            }
        };
        let result = json!({"made": made, "failed": failed, "toast": toast});
        Ok(Box::new(move |_s: &mut Session| Ok(result)))
    })
}

/// File ▸ Proxies ▸ Use Proxies: every proxy on (the viewer plays them) or off (the originals).
fn use_proxies(s: &mut Session, p: &Value) -> Result<Value> {
    let on = b_p(p, "on").unwrap_or(!proxies_in_use(s));
    let items: Vec<ItemId> = s.project.items.values().filter(|i| i.proxy.as_ref().is_some_and(|px| px.enabled != on)).map(|i| i.id).collect();
    if !items.is_empty() {
        s.edit(if on { "Use Proxies" } else { "Use Originals" }, None, |proj, _| {
            for i in &items {
                if let Some(px) = proj.item_mut(*i).and_then(|x| x.proxy.as_mut()) {
                    px.enabled = on;
                }
            }
            Ok(())
        })?;
    }
    Ok(json!({"on": on, "items": items.iter().map(|i| i.0).collect::<Vec<_>>()}))
}

/// After an import (`file.import`): with Settings ▸ Import ▸ Make proxies for heavy clips on
/// import, start making proxies of the imported clips that need one ([`heavy_reasons`]).
pub(crate) fn after_import(s: &mut Session, items: &[u64]) {
    if !s.prefs.import.proxies_on_import || s.exporter.is_none() {
        return;
    }
    let heavy: Vec<u64> = items
        .iter()
        .copied()
        .filter(|i| s.project.item(ItemId(*i)).is_some_and(|it| it.proxy.is_none() && matches!(&it.kind, ItemKind::Footage(f) if !heavy_reasons(f).is_empty())))
        .collect();
    if heavy.is_empty() {
        return;
    }
    if let Err(e) = make_proxy(s, &json!({"items": heavy})) {
        log::warn!("{MAKE} after import: {e}");
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "media.makeProxy",
            "Make Proxy",
            [],
            None,
            "{items?|item? (video footage; default the Media panel selection), size?: auto|half|quarter (default Settings ▸ Import ▸ Proxy Size; auto: half, a quarter above 4K), folder? (where the proxy files go; default the disk cache's Proxies folder), wait?: bool} → {job} (background job `proxy`; with wait: {made, failed})",
            has_video_selected,
            make_proxy
        ),
        cmd!("media.useProxies", "Use Proxies", [], None, "{on?: bool (default: switch)} → {on, items}", has_any_proxy, use_proxies),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(w: u32, h: u32, codec: &str, vfr: bool) -> Footage {
        Footage {
            kind: FootageKind::Video,
            has_video: true,
            width: w,
            height: h,
            codec: codec.into(),
            vfr,
            duration: effectcraft_time::Tick::from_seconds_f64(1.0),
            ..Footage::default()
        }
    }

    #[test]
    fn heavy_clips_are_4k_deep_hevc_or_variable_rate() {
        assert!(heavy_reasons(&clip(1920, 1080, "H.264 (High)", false)).is_empty());
        assert_eq!(heavy_reasons(&clip(3840, 2160, "H.264 (High)", false)), ["4K"]);
        assert_eq!(heavy_reasons(&clip(2160, 3840, "HEVC (10-bit)", false)), ["4K", "10-bit HEVC"], "a phone held upright");
        assert!(heavy_reasons(&clip(1920, 1080, "HEVC", false)).is_empty(), "8-bit HEVC plays well");
        assert_eq!(heavy_reasons(&clip(1280, 720, "H.264 (Main)", true)), ["variable frame rate"]);
        assert!(heavy_reasons(&Footage { kind: FootageKind::Still, ..clip(8000, 6000, "JPEG", false) }).is_empty(), "a photo plays as it is");
    }

    #[test]
    fn proxy_sizes() {
        assert_eq!(scale_of("auto", &clip(3840, 2160, "", false)), Some(0.5), "half for 4K");
        assert_eq!(scale_of("auto", &clip(7680, 4320, "", false)), Some(0.25), "a quarter above");
        assert_eq!(scale_of("quarter", &clip(1920, 1080, "", false)), Some(0.25));
        assert_eq!(scale_of("half", &clip(1920, 1080, "", false)), Some(0.5));
        assert_eq!(scale_of("tiny", &clip(1920, 1080, "", false)), None);
    }

    #[test]
    fn proxy_names_do_not_collide() {
        let dir = std::env::temp_dir().join(format!("hollistic-proxy-names-{}", std::process::id()));
        let f = Footage { path: "/clips/My clip?.mp4".into(), ..clip(1920, 1080, "", false) };
        let a = free_path(&dir, &f, 0.5, &[]);
        assert_eq!(a, dir.join("My clip__half.mp4"));
        assert_eq!(free_path(&dir, &f, 0.5, std::slice::from_ref(&a)), dir.join("My clip__half_2.mp4"));
        assert_eq!(free_path(&dir, &f, 0.25, &[]), dir.join("My clip__quarter.mp4"));
    }

    #[test]
    fn use_proxies_switches_every_proxy() {
        let mut s = Session::default();
        assert!(has_any_proxy(&s).is_err());
        let mut ids = vec![];
        s.edit("t", None, |p, _| {
            for n in 0..2 {
                let id = p.add_item(&format!("c{n}"), effectcraft_color::Label::None, None, ItemKind::Footage(clip(64, 32, "H.264", false)));
                if let Some(it) = p.item_mut(id) {
                    it.proxy = Some(Box::new(effectcraft_project::Proxy { footage: clip(32, 16, "H.264", false), enabled: n == 0 }));
                }
                ids.push(id);
            }
            Ok(())
        })
        .unwrap();
        assert!(!proxies_in_use(&s), "one is off");
        let r = s.execute("media.useProxies", json!({})).unwrap();
        assert_eq!(r["on"], true);
        assert!(proxies_in_use(&s));
        s.execute("media.useProxies", json!({"on": false})).unwrap();
        assert!(ids.iter().all(|i| !s.project.item(*i).unwrap().proxy.as_ref().unwrap().enabled));
        s.execute("edit.undo", json!({})).unwrap();
        assert!(proxies_in_use(&s), "one undo step");
        // Without export in this session, Make Proxy says so.
        s.state.project_selection = ids.clone();
        let e = s.execute("media.makeProxy", json!({})).unwrap_err().to_string();
        assert!(e.contains("export is not available"), "{e}");
    }
}
