//! An export reads the layer entries an earlier export or idle pre-rendering
//! (`effectcraft_export::prerender`) left in the disk cache, and writes the same bytes as an
//! export with an empty cache.
//!
//! The comp: 96×64 @ 10 fps, 2 s. On top a solid whose Gaussian Blur animates (every frame its
//! own layer entry); under it a precomp holding another blurred solid and a guide layer (a
//! solid with a blur, switched to Guide).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_export::render_queue::{CurrentOrOff, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, JobOptions, export, prerender};
use effectcraft_project::{Comp, ItemId, ItemKind, Keyframe, LayerSource, Project, Solid, Value, build};
use effectcraft_render::NoFootage;
use effectcraft_render::disk_cache::DiskCache;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 96;
const H: u32 = 64;
const FRAMES: i64 = 20;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/warm_cache").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// A solid with a Gaussian Blur (`blur`: its blurriness, or keyframes from 0 to 12 over the comp).
fn blurred(p: &mut Project, comp: &Comp, name: &str, color: [f32; 3], (w, h): (u32, u32), blur: Option<f64>) -> effectcraft_project::Layer {
    let sid = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, comp, name, LayerSource::Solid { item: sid }, (w, h), None);
    let gauss = effectcraft_effects::find("ec.blur.gaussian").expect("gaussian blur");
    let mut next = p.next_id;
    let mut fx = effectcraft_effects::instantiate(gauss, &mut build::Ids(&mut next), gauss.name, [w as f64, h as f64]);
    p.next_id = next;
    let b = fx.prop_mut("blurriness").expect("blurriness");
    match blur {
        Some(v) => b.value = Value::Scalar(v),
        None => b.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(comp.frame_rate.tick_of(FRAMES), Value::Scalar(12.0))],
    }
    l.props.sub_mut("effects").expect("effects").children.push(fx.into());
    l
}

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let rate = FrameRate::new(10, 1);
    let mut pre = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    let inner = blurred(&mut p, &pre, "Inner", [0.2, 0.8, 0.3], (48, 32), Some(6.0));
    pre.layers.push(inner);
    let mut guide = blurred(&mut p, &pre, "Guide", [1.0, 1.0, 1.0], (24, 64), Some(3.0));
    guide.switches.guide = true;
    pre.layers.insert(0, guide);
    let pre_id = p.add_item("Pre", Label::Sandstone, None, ItemKind::Comp(pre.into()));
    let mut comp = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    comp.background = [0.1, 0.1, 0.4];
    let top = blurred(&mut p, &comp, "Top", [1.0, 0.3, 0.1], (40, 40), None);
    comp.layers.push(top);
    let mut g = blurred(&mut p, &comp, "Top guide", [0.9, 0.9, 0.2], (16, 64), Some(2.0));
    g.switches.guide = true;
    comp.layers.push(g);
    let l = build::layer(&mut p, &comp, "Pre", LayerSource::Comp { item: pre_id }, (W, H), None);
    comp.layers.push(l);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn settings(guides: bool) -> RenderSettings {
    RenderSettings { time_span: TimeSpan::LengthOfComp, guide_layers: if guides { CurrentOrOff::Current } else { CurrentOrOff::AllOff }, ..Default::default() }
}

fn job<'a>(p: &'a Project, cid: ItemId, s: &'a RenderSettings, om: &'a OutputModule, path: &'a str, disk: Option<Arc<DiskCache>>) -> Job<'a> {
    Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: s,
        output: om,
        path,
        sink: None,
        options: JobOptions { disk, ..Default::default() },
        nested_switches: true,
    }
}

/// Export to `out`; the movie's bytes.
fn run(p: &Project, cid: ItemId, guides: bool, out: &Path, disk: Option<Arc<DiskCache>>) -> Vec<u8> {
    let (s, om) = (settings(guides), OutputModule::for_format(OutputFormat::H264));
    let path = out.to_string_lossy().into_owned();
    let r = export(&job(p, cid, &s, &om, &path, disk.clone()), &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES as u64);
    if let Some(dc) = &disk {
        dc.flush();
    }
    std::fs::read(&r.path).expect("read the movie")
}

fn disk(d: &Path) -> Arc<DiskCache> {
    let dc = DiskCache::open(d.join("Disk Cache"), 1 << 30).expect("disk cache");
    dc.set_min_layer_ms(0); // every layer is "slow": all are written
    dc
}

#[test]
fn a_warm_export_writes_the_bytes_of_a_cold_one_and_reads_the_disk() {
    let d = dir("warm");
    let (p, cid) = project();
    let cold = run(&p, cid, false, &d.join("cold.mp4"), None);
    let dc = disk(&d);
    let first = run(&p, cid, false, &d.join("first.mp4"), Some(dc.clone()));
    let after_first = dc.stats();
    assert!(after_first.writes >= FRAMES as u64, "the first export wrote its layers: {after_first:?}");
    let warm = run(&p, cid, false, &d.join("warm.mp4"), Some(dc.clone()));
    let after_warm = dc.stats();
    assert!(first == cold, "an export writing the disk cache changed the movie");
    assert!(warm == cold, "the warm export differs from the cold one ({} vs {} bytes)", warm.len(), cold.len());
    let hits = after_warm.hits - after_first.hits;
    assert!(hits >= FRAMES as u64, "the warm export read {hits} layers from the disk (wanted every frame's): {after_warm:?}");
    assert_eq!(after_warm.writes, after_first.writes, "the warm export rendered nothing new");
}

/// Layer keys have no Guide Layers input (precomps render with guides off): entries made by an
/// export with guide layers on serve one with them off, and the movie is the cold one's.
#[test]
fn entries_made_with_guide_layers_on_serve_an_export_with_them_off() {
    let d = dir("guides");
    let (p, cid) = project();
    let cold_off = run(&p, cid, false, &d.join("cold-off.mp4"), None);
    let cold_on = run(&p, cid, true, &d.join("cold-on.mp4"), None);
    assert!(cold_on != cold_off, "the top-level guide layer shows with Guide Layers on");
    let dc = disk(&d);
    let on = run(&p, cid, true, &d.join("on.mp4"), Some(dc.clone()));
    assert!(on == cold_on);
    let hits = dc.stats().hits;
    let off = run(&p, cid, false, &d.join("off.mp4"), Some(dc.clone()));
    assert!(dc.stats().hits > hits, "the second export read entries the first one wrote");
    assert!(off == cold_off, "Guide Layers off after a guides-on export differs from a cold export");
}

/// Idle pre-rendering (pass 3) leaves the layers an export then reads, writing no file itself.
#[test]
fn prerendered_frames_serve_the_export() {
    let d = dir("prerender");
    let (p, cid) = project();
    let cold = run(&p, cid, false, &d.join("cold.mp4"), None);
    let dc = disk(&d);
    let (s, om) = (settings(false), OutputModule::for_format(OutputFormat::H264));
    let path = d.join("never.mp4").to_string_lossy().into_owned();
    let frames: Vec<u64> = (0..FRAMES as u64).collect();
    let mut asked = 0;
    let n = prerender(&job(&p, cid, &s, &om, &path, Some(dc.clone())), &frames, &mut || {
        asked += 1;
        true
    });
    dc.flush();
    assert_eq!((n, asked), (FRAMES as usize, FRAMES as usize));
    assert!(!Path::new(&path).exists(), "pre-rendering wrote a file");
    let before = dc.stats();
    assert!(before.writes >= FRAMES as u64, "{before:?}");
    let warm = run(&p, cid, false, &d.join("warm.mp4"), Some(dc.clone()));
    assert!(warm == cold, "the export after pre-rendering differs from a cold one");
    assert!(dc.stats().hits - before.hits >= FRAMES as u64, "{:?}", dc.stats());
    // `go` stops it.
    let mut left = 3;
    let n = prerender(&job(&p, cid, &s, &om, &path, Some(dc.clone())), &frames, &mut || {
        left -= 1;
        left >= 0
    });
    assert_eq!(n, 3);
}

/// A movie that is red, its proxy blue (by path).
struct Tinted;

impl effectcraft_render::FootageSource for Tinted {
    fn frame(&self, _: ItemId, f: &effectcraft_project::Footage, t: Tick) -> Option<Arc<effectcraft_render::Image>> {
        let v = (f.frame_rate.frame_at(t) as f32 / FRAMES as f32).clamp(0.0, 1.0);
        let c = if f.path == "proxy.mp4" { [0.0, v, 1.0, 1.0] } else { [1.0, v, 0.0, 1.0] };
        Some(Arc::new(effectcraft_render::Image::filled(f.width, f.height, c)))
    }
    // It reads no file (a source that can't tell marks its renders
    // incomplete, and they are never written to disk)
    fn recording(&self, _: &effectcraft_render::reads::ReadLog, f: &mut dyn FnMut()) {
        f()
    }
}

/// Render Settings ▸ Proxy Use isn't in the layer keys (they hash each
/// item's proxy and Use Proxy switch, not which proxies the render uses): a footage layer with
/// Echo caches its input (`cache::input_key`), so an export with Use All Proxies left proxy
/// frames that a later Use No Proxies export read from the disk. The export salt now folds in
/// the proxies the job uses: the Use No Proxies export is the cold one's.
#[test]
fn entries_made_with_proxies_never_serve_an_export_without_them() {
    use effectcraft_project::render_queue::ProxyUse;
    use effectcraft_project::{Footage, FootageKind, Proxy};
    let d = dir("proxies");
    let rate = FrameRate::new(10, 1);
    let movie = |path: &str| Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: W,
        height: H,
        frame_rate: rate,
        duration: rate.tick_of(FRAMES),
        has_video: true,
        ..Default::default()
    };
    let mut p = Project::default();
    let item = p.add_item("main.mp4", Label::Red, None, ItemKind::Footage(movie("main.mp4")));
    if let Some(it) = p.items.get_mut(&item) {
        it.proxy = Some(Box::new(Proxy { footage: movie("proxy.mp4"), enabled: true }));
    }
    let mut comp = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item }, (W, H), None);
    let echo = effectcraft_effects::find("ec.time.echo").expect("echo");
    let mut next = p.next_id;
    let fx = effectcraft_effects::instantiate(echo, &mut build::Ids(&mut next), echo.name, [W as f64, H as f64]);
    p.next_id = next;
    l.props.sub_mut("effects").expect("effects").children.push(fx.into());
    comp.layers.push(l);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let om = OutputModule::for_format(OutputFormat::H264);
    let go = |proxy: ProxyUse, name: &str, disk: Option<Arc<DiskCache>>| {
        let s = RenderSettings { proxy_use: proxy, ..settings(false) };
        let path = d.join(name).to_string_lossy().into_owned();
        let job = Job { footage: &Tinted, ..job(&p, cid, &s, &om, &path, disk.clone()) };
        let r = export(&job, &mut |_| true).expect("export");
        if let Some(dc) = &disk {
            dc.flush();
        }
        std::fs::read(&r.path).expect("read the movie")
    };
    let cold_none = go(ProxyUse::UseNone, "cold-none.mp4", None);
    let cold_all = go(ProxyUse::UseAll, "cold-all.mp4", None);
    assert!(cold_none != cold_all, "the proxy shows with Use All Proxies");
    let dc = disk(&d);
    assert!(go(ProxyUse::UseAll, "all.mp4", Some(dc.clone())) == cold_all);
    assert!(dc.stats().writes > 0, "the Echo inputs were written: {:?}", dc.stats());
    assert!(go(ProxyUse::UseNone, "none.mp4", Some(dc.clone())) == cold_none, "Use No Proxies read the proxies' entries");
    // upstream's keys each Proxy Use apart (`Renderer::mask_gate_key`), so
    // Current Settings no longer shares Use All's entries; it shows the proxies and a second
    // Current Settings export reads its own.
    assert!(go(ProxyUse::CurrentSettings, "current.mp4", Some(dc.clone())) == cold_all);
    let hits = dc.stats().hits;
    assert!(go(ProxyUse::CurrentSettings, "current-again.mp4", Some(dc.clone())) == cold_all);
    assert!(dc.stats().hits > hits, "the same proxies share entries: {:?}", dc.stats());
}

/// Export speed of an effect-heavy 1080p comp (three solids, each with an
/// animated Gaussian Blur and a Bokeh Blur, one inside a precomp; 48 frames at 24 fps, H.264): cold (no disk
/// cache), after an earlier export (the disk cache's default minimum-cost rule), and after
/// idle pass 3 (`prerender`) into a fresh disk cache. Two rounds. Pass 3 and the export honour the
/// disk cache's minimum-cost rule: Gaussian Blur alone renders under 30 ms a layer and is never
/// written; the Bokeh Blur makes every layer worth keeping.
/// `cargo test -p effectcraft-export --profile gate --test it warm_cache::bench_ -- --ignored --nocapture`
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn bench_warm_export_1080p() {
    let n = 48;
    let (p, cid) = heavy(1920, 1080, n);
    bench_body(&p, cid, n);
}

/// The bench's comp: `w`×`h`, `n` frames at 24 fps.
fn heavy(w: u32, h: u32, n: i64) -> (Project, ItemId) {
    let rate = FrameRate::new(24, 1);
    let mut p = Project::default();
    let mut pre = Comp::new(w, h, rate, rate.tick_of(n));
    let anim = |p: &mut Project, comp: &Comp, name: &str, color: [f32; 3], size: (u32, u32)| {
        let mut l = blurred(p, comp, name, color, size, Some(0.0));
        let fx = l.props.sub_mut("effects").and_then(|e| e.children.last_mut());
        if let Some(effectcraft_project::Node::Group(g)) = fx
            && let Some(b) = g.prop_mut("blurriness")
        {
            b.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(10.0)), Keyframe::new(rate.tick_of(n), Value::Scalar(60.0))];
        }
        // A costly effect on top (Bokeh Blur at its defaults): what the disk tier is for.
        let bokeh = effectcraft_effects::find("ec.blur.bokeh").expect("bokeh blur");
        let mut next = p.next_id;
        let fx = effectcraft_effects::instantiate(bokeh, &mut build::Ids(&mut next), bokeh.name, [size.0 as f64, size.1 as f64]);
        p.next_id = next;
        l.props.sub_mut("effects").expect("effects").children.push(fx.into());
        l
    };
    let inner = anim(&mut p, &pre, "Inner", [0.2, 0.8, 0.3], (1200, 700));
    pre.layers.push(inner);
    let pre_id = p.add_item("Pre", Label::Sandstone, None, ItemKind::Comp(pre.into()));
    let mut comp = Comp::new(w, h, rate, rate.tick_of(n));
    for (k, color) in [[1.0, 0.3, 0.1], [0.3, 0.4, 1.0]].into_iter().enumerate() {
        let l = anim(&mut p, &comp, &format!("Solid {k}"), color, (900 + 300 * k as u32, 600));
        comp.layers.push(l);
    }
    let l = build::layer(&mut p, &comp, "Pre", LayerSource::Comp { item: pre_id }, (w, h), None);
    comp.layers.push(l);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn bench_body(p: &Project, cid: ItemId, n: i64) {
    let d = dir("bench");
    let (s, om) = (settings(false), OutputModule::for_format(OutputFormat::H264));
    let time = |disk: Option<Arc<DiskCache>>, name: &str| {
        let path = d.join(name).to_string_lossy().into_owned();
        let t = std::time::Instant::now();
        let r = export(&job(p, cid, &s, &om, &path, disk.clone()), &mut |_| true).expect("export");
        let secs = t.elapsed().as_secs_f64();
        if let Some(dc) = &disk {
            dc.flush();
        }
        (r.frames as f64 / secs, std::fs::read(&r.path).expect("read"))
    };
    for round in 0..2 {
        let (cold, reference) = time(None, "cold.mp4");
        let dc = DiskCache::open(d.join(format!("disk-a{round}")), 8 << 30).expect("disk");
        let (first, _) = time(Some(dc.clone()), "first.mp4");
        let (again, bytes) = time(Some(dc.clone()), "again.mp4");
        assert!(bytes == reference);
        let db = DiskCache::open(d.join(format!("disk-b{round}")), 8 << 30).expect("disk");
        let path = d.join("never.mp4").to_string_lossy().into_owned();
        let frames: Vec<u64> = (0..n as u64).collect();
        let t = std::time::Instant::now();
        prerender(&job(p, cid, &s, &om, &path, Some(db.clone())), &frames, &mut || true);
        db.flush();
        let pass3 = t.elapsed().as_secs_f64();
        let (after, bytes) = time(Some(db.clone()), "after.mp4");
        assert!(bytes == reference);
        eprintln!(
            "round {round}: cold {cold:.1} fps; with disk: first {first:.1} fps, after an export {again:.1} fps; pass 3 took {pass3:.2} s, then {after:.1} fps (disk after an export {:?}; after pass 3 {:?})",
            dc.stats(),
            db.stats()
        );
    }
}
