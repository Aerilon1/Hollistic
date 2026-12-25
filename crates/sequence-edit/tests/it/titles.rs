//! Title preset geometry and credits parsing.

use effectcraft_sequence_edit::titles::*;

#[test]
fn every_preset_box_lies_inside_the_title_safe_area() {
    for (w, h) in [(1920.0, 1080.0), (1080.0, 1920.0), (640.0, 360.0)] {
        for p in TitlePreset::ALL {
            let l = title_layout(p, w, h);
            let [x, y, bw, bh] = l.bx;
            assert!(x >= w * TITLE_SAFE - 1e-9 && y >= h * TITLE_SAFE - 1e-9, "{p:?} {w}x{h}: {:?}", l.bx);
            assert!(x + bw <= w * (1.0 - TITLE_SAFE) + 1e-9 && y + bh <= h * (1.0 - TITLE_SAFE) + 1e-9, "{p:?} {w}x{h}: {:?}", l.bx);
            assert_eq!(TitlePreset::parse(p.id()), Some(p));
        }
    }
}

#[test]
fn credits_split_into_pairs_headings_and_gaps() {
    let v = parse_credits("\nCast\nLead: Ann\n\nMusic by: Bo: the Band\nThanks:\n\n");
    assert_eq!(
        v,
        vec![
            CreditLine::Heading("Cast".into()),
            CreditLine::Pair { role: "Lead".into(), name: "Ann".into() },
            CreditLine::Blank,
            CreditLine::Pair { role: "Music by".into(), name: "Bo: the Band".into() },
            CreditLine::Heading("Thanks:".into()),
        ]
    );
    let c = columns(&v);
    let n = |s: &str| s.matches(char::from(10)).count() + 1;
    assert_eq!((c.lines, n(&c.roles), n(&c.names), n(&c.headings)), (5, 5, 5, 5));
    assert_eq!(c.roles.lines().nth(1), Some("Lead"));
    assert_eq!(c.names.lines().nth(1), Some("Ann"));
    assert_eq!(crawl_line(&v), "Cast      Lead: Ann          Music by: Bo: the Band      Thanks:");
}

#[test]
fn travel_runs_from_just_outside_to_just_outside_and_speed_sets_the_length() {
    let (start, end, d) = travel(1080.0, 600.0, 20.0);
    assert_eq!(start, 1080.0 + 300.0 + 20.0);
    assert_eq!(end, -320.0);
    assert_eq!(d, start - end);
    assert_eq!(credits_seconds(d, 1080.0, Some(12.0), Some(50.0)), 12.0);
    assert_eq!(credits_seconds(1000.0, 1080.0, None, Some(100.0)), 10.0);
    assert!(credits_seconds(10.0, 1080.0, None, None) >= 1.0);
}

#[test]
fn a_credits_tag_round_trips_and_other_comments_are_not_tags() {
    let t = credits_tag(CreditsMode::Crawl, 77, "crawl", "A: B\nC");
    let p = parse_credits_tag(&t).expect("tag");
    assert_eq!((p.mode, p.link, p.part.as_str(), p.text.as_str()), (CreditsMode::Crawl, 77, "crawl", "A: B\nC"));
    assert!(parse_credits_tag("a note").is_none());
    assert!(parse_credits_tag("credits:v1:x:roll:a").is_none());
}
