//! The editor's GPU budgets and the flow estimator's kept buffers count on the
//! ML worker's card only when the editor's compositor runs on that same card.

use effectcraft_engine::hardware::{FLOW_KEPT_STEP, HardwareFacts, card_facts, is_elsewhere, resolve};
use effectcraft_engine::prefs::Hardware;

const GIB: u64 = 1 << 30;

fn facts(editor_elsewhere: bool) -> HardwareFacts {
    HardwareFacts {
        vram_total: Some(16 * GIB),
        ram_total: Some(32 * GIB),
        cores: 8,
        gpu_name: Some("NVIDIA GeForce RTX 5060 Ti".into()),
        cuda: true,
        integrated: false,
        editor_elsewhere,
    }
}

#[test]
fn two_cards_are_told_apart_by_name() {
    let (a, b) = (Some("NVIDIA GeForce RTX 5060 Ti"), Some("NVIDIA GeForce RTX 2080 Ti"));
    assert!(is_elsewhere(b, a), "the editor on the 2080 Ti, the worker on the 5060 Ti");
    assert!(is_elsewhere(Some("AMD Radeon(TM) Graphics"), a));
    assert!(!is_elsewhere(a, a));
    assert!(!is_elsewhere(Some(" nvidia geforce rtx 5060 ti "), a), "case and spaces don't matter");
    assert!(!is_elsewhere(Some("RTX 5060 Ti"), a), "a shorter spelling of the same name");
    assert!(!is_elsewhere(None, a) && !is_elsewhere(a, None) && !is_elsewhere(Some(" "), a), "unknown is today's behaviour");
}

/// A Custom 6 GB limit on a 16 GB card: with the editor on another card the worker is handed the
/// whole limit (nothing for the editor, nothing for the estimator's kept buffers); on the same card
/// the numbers are today's.
#[test]
fn the_editors_share_is_taken_from_the_workers_card_only_when_it_is_the_same_card() {
    let h = Hardware { preset: "custom".into(), vram_gb: 6.0, ..Hardware::default() };
    let defaults = 2 * GIB;
    let held = 3 * FLOW_KEPT_STEP;
    let same = resolve(&h, 6, &facts(false));
    let other = resolve(&h, 6, &facts(true));
    let w_same = same.worker_holding(8, defaults, 0, held);
    let w_other = other.worker_holding(8, defaults, 0, held);
    assert_eq!(w_same.editor_vram, Some(same.editor_vram(defaults) + held), "the same card keeps today's numbers");
    assert_eq!(w_other.editor_vram, Some(0), "the other card: the worker's card has no editor on it");
    assert_eq!(w_other.vram, w_same.vram, "the limit itself is the same");
    assert_eq!(other.ai_vram(defaults), other.vram, "the AI gets the card's full limit");
    assert_eq!(same.ai_vram(defaults), same.vram.map(|v| v - same.editor_vram(defaults)));
    // The editor's own budgets still follow the user's limit.
    assert_eq!(other.editor_vram(defaults), same.editor_vram(defaults));
    // Automatic hands the worker nothing either way.
    assert_eq!(
        resolve(&Hardware::default(), 6, &facts(true)).worker_holding(8, defaults, 0, held),
        resolve(&Hardware::default(), 6, &facts(false)).worker(8, defaults, 0)
    );
}

/// Under Automatic the editor's GPU budgets follow a card under 12 GB that the ML
/// worker measured (vram / 16 GB); 12 GB and up (the 5060 Ti's 16 GB, a 22 GB card) keep today's,
/// and so does an unknown card or the editor on another card.
#[test]
fn automatic_scales_the_editors_budgets_on_a_small_card() {
    let defaults = (1536 + 256 + 1024) << 20;
    let on = |gib: f64, elsewhere: bool| {
        let f = HardwareFacts { vram_total: Some((gib * GIB as f64) as u64), ..facts(elsewhere) };
        resolve(&Hardware::default(), 6, &f)
    };
    assert_eq!(on(6.0, false).editor_vram_permille(defaults), 375);
    assert_eq!(on(8.0, false).editor_vram_permille(defaults), 500);
    // An 11 GB card reads 10.9 GiB; a 12 GB one (an RTX 3060) 11.9 GiB, and isn't small.
    assert_eq!(on(10.9, false).editor_vram_permille(defaults), 681);
    assert_eq!(on(11.4, false).editor_vram_permille(defaults), 712);
    for gib in [11.5, 11.9, 12.0, 16.0, 15.9, 22.0, 24.0] {
        assert_eq!(on(gib, false).editor_vram_permille(defaults), 1000, "{gib} GB");
    }
    // The 5060 Ti as the worker measures it.
    let main = HardwareFacts { vram_total: Some(17_074_421_760), ..facts(false) };
    assert_eq!(resolve(&Hardware::default(), 6, &main).editor_vram_permille(defaults), 1000);
    assert_eq!(on(6.0, true).editor_vram_permille(defaults), 1000, "the editor draws on another card");
    let unknown = HardwareFacts { vram_total: None, ..facts(false) };
    assert_eq!(resolve(&Hardware::default(), 6, &unknown).editor_vram_permille(defaults), 1000, "before the worker measured the card");
    // Automatic still caps nothing for the AI and sends the worker nothing.
    let a = on(6.0, false);
    assert_eq!((a.ai_vram(defaults), a.worker(8, defaults, 0)), (None, Default::default()));
}

/// Hollistic: before any AI worker reported the card, the size the editor's compositor read at
/// startup (the NVIDIA driver or the registry) sizes the budgets: a 6 GB card gets 375 per mille
/// from the first frame. The worker's report and its cost table still win; a worker on the CPU
/// leaves the size unknown, as before.
#[test]
fn the_editors_own_reading_sizes_the_budgets_before_the_worker() {
    let defaults = (1536 + 256 + 1024) << 20;
    let window = || Some("NVIDIA GeForce GTX 1660".to_string());
    let six = Some(6 * GIB);
    assert_eq!(card_facts(None, None, window(), six), (window(), false, six), "first launch: the editor's reading");
    let first = HardwareFacts { vram_total: card_facts(None, None, window(), six).2, cuda: false, ..facts(false) };
    let a = resolve(&Hardware::default(), 6, &first);
    assert_eq!(a.editor_vram_permille(defaults), 375);
    assert!(a.editor_yields(), "a 6 GB card shared with the AI: the editor yields to its jobs");
    assert_eq!(card_facts(None, None, window(), None).2, None, "nothing read: unknown, as before");
    let cuda = effectcraft_engine::render::ai::AiDevice { gpu: Some("NVIDIA GeForce GTX 1660".into()), cuda: true, vram_total: Some(6_442_450_944) };
    assert_eq!(card_facts(Some(&cuda), None, window(), Some(GIB)), (cuda.gpu.clone(), true, cuda.vram_total), "the worker wins");
    let remembered = ("cuda:NVIDIA GeForce GTX 1660".to_string(), 5 * GIB);
    assert_eq!(card_facts(None, Some(&remembered), window(), six).2, Some(5 * GIB), "its cost table wins");
    let cpu = effectcraft_engine::render::ai::AiDevice { gpu: None, cuda: false, vram_total: None };
    assert_eq!(card_facts(Some(&cpu), None, window(), six).2, None, "a CPU worker: as before");
    let not_cuda = ("cpu".to_string(), 0);
    assert_eq!(card_facts(None, Some(&not_cuda), window(), six).2, six);
}

/// Hollistic: the editor yields video memory to AI jobs only on a card under 12 GB that it shares
/// with them, or under a preset's VRAM limit; never on a 16 GB card or another card.
#[test]
fn the_editor_yields_only_on_a_small_shared_card() {
    let on = |gib: f64, elsewhere: bool| {
        let f = HardwareFacts { vram_total: Some((gib * GIB as f64) as u64), ..facts(elsewhere) };
        resolve(&Hardware::default(), 6, &f)
    };
    for gib in [4.0, 6.0, 8.0, 11.4] {
        assert!(on(gib, false).editor_yields(), "{gib} GB");
        assert!(!on(gib, true).editor_yields(), "{gib} GB, the editor on another card");
    }
    for gib in [11.9, 16.0, 22.0] {
        assert!(!on(gib, false).editor_yields(), "{gib} GB");
    }
    let unknown = HardwareFacts { vram_total: None, ..facts(false) };
    assert!(!resolve(&Hardware::default(), 6, &unknown).editor_yields(), "unknown size: as before");
    let medium = Hardware { preset: "medium".into(), ..Hardware::default() };
    assert!(resolve(&medium, 6, &facts(false)).editor_yields(), "a 75 % VRAM limit on the 16 GB card");
    let large = Hardware { preset: "large".into(), ..Hardware::default() };
    assert!(!resolve(&large, 6, &facts(false)).editor_yields(), "Large sets no VRAM limit");
}
