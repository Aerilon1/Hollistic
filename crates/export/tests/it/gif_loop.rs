//! "Loop Forever" off gives a GIF that plays once. A
//! NETSCAPE2.0 application block means "loop" to players, so the play-once file must carry none
//! (gif 0.14 skips the block for `Repeat::Finite(0)`; this keeps that true across upgrades).

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, export};
use effectcraft_project::{Comp, ItemId, ItemKind, Project};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(4, 4, FrameRate::new(10, 1), Tick::from_seconds_f64(0.3));
    comp.background = [0.1, 0.3, 0.6];
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn render_gif(looped: bool, dir: &Path) -> Vec<u8> {
    let (p, cid) = project();
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = OutputModule { format: OutputFormat::Gif, gif_loop: looped, ..Default::default() };
    let path = dir.join("out.gif").to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path,
        sink: None,
        options: Default::default(),
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    std::fs::read(&r.path).expect("read gif")
}

fn has_netscape(b: &[u8]) -> bool {
    b.windows(11).any(|w| w == b"NETSCAPE2.0")
}

#[test]
fn a_gif_without_loop_forever_has_no_loop_block() {
    let once = render_gif(false, &out_dir("gif_loop_once"));
    assert!(!has_netscape(&once), "a play-once GIF must not carry a NETSCAPE loop block");
    let looped = render_gif(true, &out_dir("gif_loop_forever"));
    assert!(has_netscape(&looped), "Loop Forever writes the NETSCAPE loop block");
}
