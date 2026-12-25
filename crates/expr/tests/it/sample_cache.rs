//! `sampleImage`'s per-thread pixel cache is keyed by the project's address: a
//! project freed and another allocated at that address (every session revision is a new
//! `Arc<Project>`) read the first one's pixels when the sampled layer itself was unchanged.
//! A new revision (`key_memo::advance`, from
//! `Session::bump`) now empties it.

use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_expr::Expressions;
use effectcraft_keyframe::Value;
use effectcraft_project::build;
use effectcraft_project::{Comp, Expression, ItemId, ItemKind, LayerId, LayerSource, Project, Solid};
use effectcraft_render::{EvalCtx, ExprHost, key_memo};
use effectcraft_time::{FrameRate, Tick};

/// A comp with a precomp layer "Pre" (a 32×32 solid of `color` inside) and a solid "S" whose
/// Opacity reads the red of "Pre"'s centre × 100. Built the same way for every colour, so "Pre"
/// (the sampled layer) is the same layer in every project: only its precomp's solid differs.
fn project(color: [f32; 3]) -> (Project, ItemId, LayerId) {
    let mut p = Project::default();
    let rate = FrameRate::new(10, 1);
    let len = Tick::from_seconds_f64(1.0);
    let mut inner = Comp::new(32, 32, rate, len);
    let sid = p.add_item("fill", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color, width: 32, height: 32, pixel_aspect: 1.0 }));
    let fill = build::layer(&mut p, &inner, "Fill", LayerSource::Solid { item: sid }, (32, 32), None);
    inner.layers.push(fill);
    let inner_id = p.add_item("inner", effectcraft_color::Label::Red, None, ItemKind::Comp(inner.into()));
    let mut comp = Comp::new(32, 32, rate, len);
    let pre = build::layer(&mut p, &comp, "Pre", LayerSource::Comp { item: inner_id }, (32, 32), None);
    let grey = p.add_item("grey", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [0.5; 3], width: 8, height: 8, pixel_aspect: 1.0 }));
    let mut s = build::layer(&mut p, &comp, "S", LayerSource::Solid { item: grey }, (8, 8), None);
    let op = s.props.prop_mut("transform/opacity").expect("opacity");
    op.value = Value::Scalar(0.0);
    op.expr = Some(Expression { text: "thisComp.layer(\"Pre\").sampleImage([16, 16])[0] * 100".into(), enabled: true });
    let sid = s.id;
    comp.layers.push(s);
    comp.layers.push(pre);
    let cid = p.add_item("Comp", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid, sid)
}

/// One test at a time: the other's `key_memo` calls empty every thread's
/// cache, which would hide a missing clear.
static SERIAL: Mutex<()> = Mutex::new(());

/// "S"'s Opacity at 0.5 s: the sampled red × 100.
fn sampled_red(p: &Project, cid: ItemId, sid: LayerId) -> f64 {
    let comp = p.comp(cid).expect("comp");
    let l = comp.layer(sid).expect("S");
    let pr = l.props.prop("transform/opacity").expect("opacity");
    let ctx = EvalCtx { expr: Some(&Expressions), ..EvalCtx::new(p, cid, comp, Tick::from_seconds_f64(0.5)) };
    let value = pr.value_at(l.layer_time(ctx.time));
    Expressions.eval(&ctx, l, pr, &value).expect("opacity").as_f64()
}

/// The session's next revision lands at the address of the one before (the old project freed, the
/// new one allocated there; forced here by replacing the value inside the `Arc`), with the sampled
/// layer unchanged and its precomp's solid now blue. Without the fix the red was read back.
#[test]
fn a_new_project_at_a_freed_projects_address_samples_its_own_pixels() {
    // A thread of its own: a fresh sampleImage cache.
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    std::thread::spawn(|| {
        let (p, cid, sid) = project([1.0, 0.0, 0.0]);
        let mut live = Arc::new(p);
        key_memo::advance(&live);
        assert!((sampled_red(&live, cid, sid) - 100.0).abs() < 1e-3, "red precomp");
        let address = Arc::as_ptr(&live) as usize;
        // The memo's `Weak` would keep the allocation from being reused (the session's history
        // does the same until the revision is dropped).
        key_memo::clear();
        let (p, cid2, sid2) = project([0.0, 0.0, 1.0]);
        assert_eq!((cid2, sid2), (cid, sid));
        *Arc::get_mut(&mut live).expect("the only handle") = p;
        assert_eq!(Arc::as_ptr(&live) as usize, address);
        key_memo::advance(&live);
        let red = sampled_red(&live, cid, sid);
        assert!(red.abs() < 1e-3, "the blue precomp sampled the freed project's red ({red})");
    })
    .join()
    .expect("the test thread");
}

/// A LUT file seen edited empties the cache too: its key holds no file's
/// stamp. Without the fix a frame keyed after the edit (the comp's content key folds the new
/// stamp) read the sampled layer's pixels made with the old LUT, and its disk entry kept them.
#[test]
fn a_sampled_layer_whose_lut_file_changed_samples_the_new_table() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    std::thread::spawn(|| {
        let d = std::env::temp_dir().join(format!("ec-3344-sample-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("mkdir");
        let lut = d.join("s.cube");
        let cube = |rgb: [f32; 3]| format!("LUT_3D_SIZE 2\n{}", format!("{} {} {}\n", rgb[0], rgb[1], rgb[2]).repeat(8));
        std::fs::write(&lut, cube([1.0, 0.0, 0.0])).expect("write");
        let (mut p, cid, sid) = project([0.5, 0.5, 0.5]);
        // "Pre" (the sampled layer) runs an Apply Color LUT reading the file.
        let spec = effectcraft_effects::find("ec.utility.applylut").expect("Apply Color LUT");
        let mut next = p.next_id;
        let mut fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [32.0, 32.0]);
        p.next_id = next;
        fx.prop_mut("lut").expect("lut").value = Value::Str(lut.to_string_lossy().into_owned());
        if let ItemKind::Comp(c) = &mut p.items.get_mut(&cid).expect("comp").kind {
            let pre = Arc::make_mut(c).layers.iter_mut().find(|l| l.name == "Pre").expect("Pre");
            pre.props.sub_mut("effects").expect("effects").children.push(fx.into());
        }
        assert!((sampled_red(&p, cid, sid) - 100.0).abs() < 1e-3, "the red LUT");
        std::fs::write(&lut, cube([0.0, 0.0, 1.0])).expect("rewrite");
        let f = std::fs::OpenOptions::new().write(true).open(&lut).expect("open");
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(10)).expect("set mtime");
        drop(f);
        std::thread::sleep(effectcraft_effects::file_stamp::FRESH + std::time::Duration::from_millis(100));
        // The key a frame is cached under (it sees the edit), then the frame's expression.
        let _ = effectcraft_render::disk_cache::comp_content_key(&p, cid);
        let red = sampled_red(&p, cid, sid);
        assert!(red.abs() < 1e-3, "sampleImage kept the old LUT's pixels ({red})");
    })
    .join()
    .expect("the test thread");
}
