//! The flow estimator's kept GPU buffers count as the editor's video memory
//! in what the Hardware Allowance hands the ML worker, while they are held.

use effectcraft_engine::hardware::{FLOW_KEPT_STEP, HardwareFacts, resolve};
use effectcraft_engine::prefs::Hardware;

const GIB: u64 = 1 << 30;

/// A 6 GB Custom VRAM limit on a 16 GB card: the worker's editor figure grows by what the
/// estimator holds, and the worker plans with that much less.
#[test]
fn the_flow_estimators_kept_buffers_count_as_the_editors_vram() {
    let facts = HardwareFacts {
        vram_total: Some(16 * GIB),
        ram_total: Some(32 * GIB),
        cores: 8,
        gpu_name: Some("GPU".into()),
        cuda: true,
        integrated: false,
        editor_elsewhere: false,
    };
    let h = Hardware { preset: "custom".into(), vram_gb: 6.0, ..Hardware::default() };
    let a = resolve(&h, 6, &facts);
    let defaults = 2 * GIB;
    let none = a.worker_holding(8, defaults, 0, 0);
    assert_eq!(none, a.worker(8, defaults, 0), "nothing held: as before");
    let held = 3 * FLOW_KEPT_STEP;
    let with = a.worker_holding(8, defaults, 0, held);
    let (Some(before), Some(after)) = (none.editor_vram, with.editor_vram) else { panic!("a limited VRAM names the editor's share: {none:?}") };
    assert_eq!(after, before + held, "the kept buffers are the editor's");
    assert_eq!(with.vram, none.vram, "the limit itself stays");
    let auto = resolve(&Hardware::default(), 6, &facts);
    assert_eq!(auto.worker_holding(8, defaults, 0, held), auto.worker(8, defaults, 0), "Automatic hands the worker nothing");
}
