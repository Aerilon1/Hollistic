//! The in-flight frame budget from the machine's free commit and RAM
//! (`hardware::frame_budget_for`).

use effectcraft_engine::hardware::{CommitReading, FRAME_HEADROOM, frame_budget_for, parse_free_commit, ram_allowance, set_frame_budget_from};
use effectcraft_engine::prefs::Hardware;
use effectcraft_engine::render::frame_budget::{DEFAULT_LIMIT, FrameBudget, eight_k_frame, frame_bytes};

const GIB: u64 = 1 << 30;

/// A sample machine: 31.1 GiB of RAM, RAM Reserved for Other Applications 6 GB, the default RAM
/// caches (layers 1 GB, media 1 GB, preview frames 3 GB: the user's prefs too).
const RAM: u64 = 33_409_265_664;
const CACHES: u64 = 5 * GIB;

fn automatic() -> Option<u64> {
    ram_allowance(&Hardware::default(), 6, Some(RAM))
}

#[test]
fn the_budget_is_the_smaller_of_the_ram_and_the_commit_left() {
    let ram = automatic().expect("RAM known");
    // Plenty of commit: the RAM allowance less the caches.
    assert_eq!(frame_budget_for(Some(40 * GIB), Some(ram), CACHES, 0), ram - CACHES);
    // Little commit: the free commit less the headroom.
    assert_eq!(frame_budget_for(Some(12 * GIB), Some(ram), CACHES, 0), 12 * GIB - FRAME_HEADROOM);
    // The frames already admitted are in the commit used: they count as room of the budget.
    assert_eq!(frame_budget_for(Some(2 * GIB), Some(ram), CACHES, 6 * GIB), 8 * GIB - FRAME_HEADROOM);
}

#[test]
fn low_commit_leaves_one_8k_frame() {
    let ram = automatic();
    for free in [GIB, FRAME_HEADROOM, FRAME_HEADROOM + 1] {
        assert_eq!(frame_budget_for(Some(free), ram, CACHES, 0), eight_k_frame(), "free commit {free}");
    }
    assert_eq!(frame_budget_for(Some(GIB), Some(GIB), 4 * GIB, 0), eight_k_frame(), "never below one 8K frame");
}

#[test]
fn unknown_memory_gives_the_default() {
    assert_eq!(frame_budget_for(None, None, CACHES, 0), DEFAULT_LIMIT);
    assert_eq!(frame_budget_for(Some(0), Some(0), CACHES, 0), DEFAULT_LIMIT, "zero is unknown");
    // Only one of them known: that one.
    assert_eq!(frame_budget_for(None, Some(20 * GIB), CACHES, 0), 15 * GIB);
    assert_eq!(frame_budget_for(Some(20 * GIB), None, CACHES, 0), 16 * GIB);
}

#[test]
fn a_custom_allowance_bounds_the_budget() {
    let h = Hardware { preset: "custom".into(), ram_gb: 8.0, ..Hardware::default() };
    let ram = ram_allowance(&h, 6, Some(RAM));
    assert_eq!(ram, Some(8 * GIB));
    assert_eq!(frame_budget_for(Some(30 * GIB), ram, 3 * GIB, 0), 5 * GIB);
}

/// Normal comps keep every frame thread: on the sample machine with typical free commit (62.9 GB limit,
/// 25-36 GB committed while games and builds run), sixteen 1080p or 4K frames fit; the budget
/// bites only at 8K (Full) or when commit runs low.
#[test]
fn sixteen_4k_frames_fit_on_this_machine() {
    let ram = automatic();
    for free in [20 * GIB, 26 * GIB, 37 * GIB] {
        let limit = frame_budget_for(Some(free), ram, CACHES, 0);
        assert!(16 * frame_bytes(1920, 1080, 1.0) <= limit, "1080p at {free}");
        assert!(16 * frame_bytes(3840, 2160, 1.0) <= limit, "4K at {free}");
        assert!(16 * eight_k_frame() > limit, "8K Full is held back");
    }
}

#[test]
fn the_free_commit_is_the_readings_third_number() {
    assert_eq!(parse_free_commit("32626236 18000000 26000000\r\n"), Some(26_000_000 * 1024));
    assert_eq!(parse_free_commit("32626236 18000000"), None, "an older reading");
    assert_eq!(parse_free_commit("32626236 18000000 0"), None, "zero is unknown");
    assert_eq!(parse_free_commit("a b c"), None);
    assert_eq!(parse_free_commit(""), None);
}

/// The budget is set every 30 s from the reading taken after the tick
/// before. Adding the frames admitted *now* to that reading's free commit counted the frames
/// admitted since the reading as room they already took: each tick raised the limit by what the
/// frames held, past the commit there is (12 GiB free: 8, 16, 24 GiB …). The bytes admitted at
/// the reading go back instead, so a stale reading keeps its limit however full the ledger is.
#[test]
fn a_stale_reading_never_raises_the_budget_by_the_frames_admitted_since() {
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(DEFAULT_LIMIT)));
    let cim = format!("32626236 18000000 {}", 12 * GIB / 1024);
    let idle = CommitReading::take(&cim, ledger).expect("a reading");
    assert_eq!(idle, CommitReading { free: 12 * GIB, admitted: 0 });
    let first = set_frame_budget_from(ledger, Some(idle), None, CACHES);
    assert_eq!(first, 12 * GIB - FRAME_HEADROOM);
    let mut held = Vec::new();
    for _tick in 0..3 {
        // The preview fills the budget before the next reading arrives.
        while let Some(p) = ledger.try_admit(GIB, held.len()) {
            held.push(p);
        }
        assert_eq!(set_frame_budget_from(ledger, Some(idle), None, CACHES), first, "the same reading, the same limit");
    }
    // The next reading sees those frames' commit gone from the free commit, and gives them back.
    let busy = CommitReading::take(&format!("1 1 {}", 4 * GIB / 1024), ledger).expect("a reading");
    assert_eq!(busy.admitted, 8 * GIB);
    assert_eq!(set_frame_budget_from(ledger, Some(busy), None, CACHES), 8 * GIB);
    // Unknown commit: the RAM allowance (or the default) alone.
    assert_eq!(set_frame_budget_from(ledger, None, None, CACHES), DEFAULT_LIMIT);
    drop(held);
}

/// The low-RAM frame budget. An 8 / 16 GB machine (RAM Reserved 6 GB, the caches
/// scaled to what's left): the floor is the largest frame admitted (a 4K frame at Full), not an
/// 8K frame, and the free physical RAM bounds the limit; 31 GB gets exactly today's numbers.
mod low_ram {
    use effectcraft_engine::hardware::{PHYSICAL_HEADROOM, RamReading, SMALL_RAM, frame_budget_for, frame_budget_on, ram_allowance};
    use effectcraft_engine::prefs::{Hardware, Prefs};
    use effectcraft_engine::render::frame_budget::{eight_k_frame, frame_bytes};
    use effectcraft_engine::sysinfo::SysMemory;

    const GIB: u64 = 1 << 30;

    fn on(total: u64, free_physical: u64, free_commit: u64, admitted: u64, largest: u64) -> (u64, u64) {
        let mem = SysMemory { total, available: free_physical };
        let b = Prefs::default().cache_budgets(Some(mem));
        let caches = (b.layer + b.media + b.preview) as u64;
        let ram = ram_allowance(&Hardware::default(), 6, Some(total));
        let reading = RamReading { total, free_physical: Some(free_physical), largest_frame: largest };
        (frame_budget_on(Some(free_commit), ram, caches, admitted, Some(reading)), frame_budget_for(Some(free_commit), ram, caches, admitted))
    }

    #[test]
    fn eight_gb_floors_at_the_projects_frame() {
        let four_k = frame_bytes(3840, 2160, 1.0);
        assert_eq!(four_k, 398_131_200, "4K Full");
        // 8 GB with the free commit nearly gone (Hollistic: the caches' defaults now scale to the
        // RAM, so the allowance leaves room; the commit is what binds here): the floor alone.
        let (new, old) = on(8 * GIB, 3 * GIB, 4 * GIB + 1, 0, four_k);
        assert_eq!(old, eight_k_frame(), "today: one 8K frame, 1.6 GB");
        assert_eq!(new, four_k, "now: the largest frame admitted");
        // Nothing admitted yet: a 1080p frame.
        assert_eq!(on(8 * GIB, 3 * GIB, 4 * GIB + 1, 0, 0).0, frame_bytes(1920, 1080, 1.0));
    }

    #[test]
    fn sixteen_gb_is_bounded_by_free_physical_ram() {
        let four_k = frame_bytes(3840, 2160, 1.0);
        // 16 GB, 10 GB allowance less the caches (Hollistic: 2.9 GB, scaled to the RAM); 12 GB free
        // commit leaves 8 GB; 4 GB free physical RAM leaves 2.5 GB.
        let b = Prefs::default().cache_budgets(Some(SysMemory { total: 16 * GIB, available: 4 * GIB }));
        let room = 10 * GIB - (b.layer + b.media + b.preview) as u64;
        let (new, old) = on(16 * GIB, 4 * GIB, 12 * GIB, 0, four_k);
        assert_eq!(old, room);
        assert_eq!(new, 4 * GIB - PHYSICAL_HEADROOM);
        // The frames admitted at the reading are in the RAM used: they count as room.
        assert_eq!(on(16 * GIB, 4 * GIB, 12 * GIB, GIB, four_k).0, 5 * GIB - PHYSICAL_HEADROOM);
        // Plenty of free RAM: the allowance and commit decide, as before.
        assert_eq!(on(16 * GIB, 12 * GIB, 12 * GIB, 0, four_k), (room, room));
        // Very little: the floor.
        assert_eq!(on(16 * GIB, GIB, 12 * GIB, 0, four_k).0, four_k);
    }

    #[test]
    fn the_main_pc_keeps_todays_numbers() {
        // 31.1 GiB; and exactly 24 GiB, the boundary (23.9 GiB is small).
        for total in [33_409_265_664, SMALL_RAM] {
            for (free_physical, free_commit, admitted, largest) in
                [(2 * GIB, 26 * GIB, 0, 0), (12 * GIB, 3 * GIB, 0, eight_k_frame()), (GIB, 40 * GIB, 6 * GIB, 1)]
            {
                let (new, old) = on(total, free_physical, free_commit, admitted, largest);
                assert_eq!(new, old, "{total} {free_physical} {free_commit} {admitted}");
            }
        }
        assert_ne!(on(SMALL_RAM - GIB / 10, 2 * GIB, 26 * GIB, 0, 0).0, on(SMALL_RAM, 2 * GIB, 26 * GIB, 0, 0).0, "23.9 GiB: the low-RAM rules");
        // Unknown RAM: as before.
        assert_eq!(frame_budget_on(Some(GIB), None, 0, 0, None), frame_budget_for(Some(GIB), None, 0, 0));
    }

    /// The PSD decode budget and the flow fields' RAM tier scale with RAM under 16 GB; 16 GB and
    /// up (and unknown) keep their defaults.
    #[test]
    fn the_fixed_ram_budgets_scale_under_16_gb() {
        use effectcraft_engine::hardware::{ram_budgets, ram_scaled};
        assert_eq!(ram_scaled(4 * GIB, Some(8 * GIB)), 2 * GIB);
        assert_eq!(ram_scaled(GIB, Some(12 * GIB)), 3 * GIB / 4);
        for t in [Some(16 * GIB), Some(33_409_265_664), None, Some(0)] {
            assert_eq!(ram_scaled(4 * GIB, t), 4 * GIB, "{t:?}");
        }
        // (pure: the setters are process-wide, and a session's memory tick in another test sets them)
        let flow = effectcraft_engine::effects::flow_lib::RAM_BYTES;
        assert_eq!(ram_budgets(Some(8 * GIB)), (effectcraft_psd::default_decode_budget() / 2, flow / 2));
        assert_eq!(ram_budgets(Some(33_409_265_664)), (effectcraft_psd::default_decode_budget(), flow));
        assert_eq!(ram_budgets(None), (effectcraft_psd::default_decode_budget(), flow));
    }
}
