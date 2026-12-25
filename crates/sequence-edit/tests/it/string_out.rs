//! The plans of the string-out tools: cuts on markers, orders, source windows,
//! beat lengths, bin expansion.

use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_sequence_edit::string_out::*;
use effectcraft_time::{FrameRate, Tick};

use super::secs;

const FR: FrameRate = FrameRate::FPS_30;

fn beats(n: u32) -> Vec<Tick> {
    (1..=n).map(|k| secs(f64::from(k) * 0.5)).collect()
}

#[test]
fn boundaries_fall_on_every_nth_marker_and_end_at_the_music() {
    let b = boundaries(&beats(24), secs(0.0), secs(12.0), Every::Beats(2), FR);
    assert_eq!(b, (0..=12).map(|k| secs(f64::from(k))).collect::<Vec<_>>());
    // Every beat, from the second beat: the playhead counts as beat 0.
    let b = boundaries(&beats(8), secs(0.5), secs(3.0), Every::Beats(1), FR);
    assert_eq!(b, vec![secs(0.5), secs(1.0), secs(1.5), secs(2.0), secs(2.5), secs(3.0)]);
    // A remainder shorter than a cut still gets its clip.
    let b = boundaries(&beats(6), secs(0.0), secs(3.0), Every::Beats(4), FR);
    assert_eq!(b, vec![secs(0.0), secs(2.0), secs(3.0)]);
    assert!(boundaries(&beats(6), secs(3.0), secs(3.0), Every::Markers, FR).is_empty());
}

#[test]
fn orders_are_stable_and_seeded() {
    let mut p = effectcraft_project::Project::default();
    let ids: Vec<ItemId> = ["clip10", "Clip2", "clip1"].iter().map(|n| p.add_item(n, effectcraft_color::Label::None, None, ItemKind::Folder)).collect();
    let by_name: Vec<&str> = ordered(&p, &ids, Order::Name, 1).iter().map(|i| p.item(*i).unwrap().name.as_str()).collect();
    assert_eq!(by_name, ["clip1", "Clip2", "clip10"]);
    assert_eq!(ordered(&p, &ids, Order::Selection, 1), ids);
    let r = ordered(&p, &ids, Order::Random, 9);
    assert_eq!(r, ordered(&p, &ids, Order::Random, 9));
    let mut s = r.clone();
    s.sort();
    let mut w = ids.clone();
    w.sort();
    assert_eq!(s, w);
}

#[test]
fn source_windows_start_middle_random_or_the_whole_short_source() {
    let usable = (secs(0.0), secs(10.0));
    let mut rng = Rng::new(3);
    assert_eq!(source_window(usable, secs(2.0), Part::Start, &mut rng), (secs(0.0), secs(2.0)));
    assert_eq!(source_window(usable, secs(2.0), Part::Middle, &mut rng), (secs(4.0), secs(6.0)));
    let (a, b) = source_window(usable, secs(2.0), Part::Random, &mut rng);
    assert!(a >= secs(0.0) && b <= secs(10.0) && b - a == secs(2.0));
    assert_eq!(source_window((secs(1.0), secs(2.0)), secs(5.0), Part::Middle, &mut rng), (secs(1.0), secs(2.0)), "short source: all of it");
}

/// One 240 s source over 20 cuts of 2 s, random: no two windows overlap
/// (each cut drew its own: 65.9-67.9 s, then 67.8-69.8 s), every one inside the source, and a seed
/// repeats the edit.
#[test]
fn random_windows_of_one_source_spread_without_overlap() {
    let usable = (secs(0.0), secs(240.0));
    let lens = vec![secs(2.0); 20];
    for seed in 0..50 {
        let mut w = spread_windows(usable, &lens, &mut Rng::new(seed));
        assert_eq!(w, spread_windows(usable, &lens, &mut Rng::new(seed)), "seeded");
        assert!(w.iter().all(|(a, b)| *a >= usable.0 && *b <= usable.1 && *b - *a == secs(2.0)), "{w:?}");
        w.sort();
        assert!(w.windows(2).all(|p| p[0].1 <= p[1].0), "seed {seed}: overlap in {w:?}");
    }
    // Not just the start of each slot, and the slots in a random order.
    let w = spread_windows(usable, &lens, &mut Rng::new(4));
    assert!(w.windows(2).any(|p| p[1].0 < p[0].0), "slots in random order: {w:?}");
    // A cut longer than its slot stays inside the source; a source shorter than a cut is all of it.
    let long = spread_windows((secs(0.0), secs(10.0)), &[secs(4.0); 4], &mut Rng::new(1));
    assert!(long.iter().all(|(a, b)| *a >= secs(0.0) && *b <= secs(10.0) && *b - *a == secs(4.0)), "{long:?}");
    assert_eq!(spread_windows((secs(1.0), secs(2.0)), &[secs(5.0)], &mut Rng::new(1)), vec![(secs(1.0), secs(2.0))]);
    assert!(spread_windows(usable, &[], &mut Rng::new(1)).is_empty());
}

/// Each source's cuts spread over that source; a source without a range (a
/// still) gets none.
#[test]
fn random_windows_spread_each_source_on_its_own() {
    let (a, b, still) = (ItemId(1), ItemId(2), ItemId(3));
    let cuts: Vec<(ItemId, Tick)> = (0..12).map(|k| ([a, b, still][k % 3], secs(1.0))).collect();
    let usable = |i: ItemId| match i.0 {
        1 => Some((secs(0.0), secs(8.0))),
        2 => Some((secs(5.0), secs(9.0))),
        _ => None,
    };
    let w = random_windows(&cuts, usable, &mut Rng::new(7));
    assert_eq!(w.len(), 12);
    for (item, range) in [(a, (secs(0.0), secs(8.0))), (b, (secs(5.0), secs(9.0)))] {
        let mut mine: Vec<(Tick, Tick)> = cuts.iter().zip(&w).filter(|(c, _)| c.0 == item).map(|(_, w)| w.unwrap()).collect();
        mine.sort();
        assert!(mine.iter().all(|(x, y)| *x >= range.0 && *y <= range.1), "{mine:?}");
        assert!(mine.windows(2).all(|p| p[0].1 <= p[1].0), "{mine:?}");
    }
    assert!(cuts.iter().zip(&w).filter(|(c, _)| c.0 == still).all(|(_, w)| w.is_none()));
}

#[test]
fn beat_lengths_parse_and_use_the_spacing_around_the_cut() {
    assert_eq!(parse_beats("2 beats"), Some(2.0));
    assert_eq!(parse_beats("1 beat"), Some(1.0));
    assert_eq!(parse_beats(" 1.5Beats "), Some(1.5));
    assert_eq!(parse_beats("beat"), Some(1.0));
    assert_eq!(parse_beats("2 s"), None);
    assert_eq!(parse_beats("0 beats"), None);
    // 120 bpm, then 60 bpm after 5 s.
    let m: Vec<Tick> = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0].iter().map(|s| secs(*s)).collect();
    assert_eq!(beat_spacing(&m, secs(2.2)), Some(secs(0.5)));
    assert_eq!(beat_spacing(&m, secs(6.5)), Some(secs(1.0)));
    assert_eq!(beat_spacing(&m, secs(0.0)), Some(secs(0.5)), "before the first marker");
    assert_eq!(beat_spacing(&m, secs(9.0)), Some(secs(1.0)), "after the last");
    assert_eq!(beat_spacing(&m[..1], secs(0.0)), None);
}

#[test]
fn bins_expand_depth_first_in_the_given_order_and_skip_what_is_not_a_clip() {
    use effectcraft_color::Label;
    let mut p = effectcraft_project::Project::default();
    let bin = p.add_item("bin", Label::None, None, ItemKind::Folder);
    let sub = p.add_item("b", Label::None, Some(bin), ItemKind::Folder);
    let mk = |p: &mut effectcraft_project::Project, n: &str, parent: ItemId, kind: FootageKind| {
        p.add_item(n, Label::None, Some(parent), ItemKind::Footage(Footage { kind, ..Default::default() }))
    };
    let (a, c, d) = (mk(&mut p, "a", bin, FootageKind::Video), mk(&mut p, "c", sub, FootageKind::Video), mk(&mut p, "d", bin, FootageKind::Video));
    let _data = mk(&mut p, "e", bin, FootageKind::Data);
    assert_eq!(folder_clips(&p, &[bin], None, &by_name), Some(vec![a, c, d]));
    assert_eq!(folder_clips(&p, &[a], None, &by_name), None, "no folder: the caller keeps its list");
    assert_eq!(expand(&p, &[d, bin, a], None, &by_name), vec![d, a, c]);
    assert_eq!(expand(&p, &[bin], Some(c), &by_name), vec![a, d], "the target is left out");
}
