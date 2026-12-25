use effectcraft_library::stickers::{self, Shape};

#[test]
fn the_five_vector_stickers_are_all_there_with_geometry() {
    let all = stickers::stickers();
    let ids: Vec<&str> = all.iter().map(|s| s.id).collect();
    assert_eq!(ids, ["arrow", "circle", "star-burst", "speech-bubble", "underline"]);
    for s in &all {
        assert!(!s.parts.is_empty(), "{}", s.id);
        assert!(s.parts.iter().all(|p| p.fill.is_some() || p.stroke.is_some()), "{} paints nothing", s.id);
        for p in &s.parts {
            if let Shape::Path(path) = &p.shape {
                assert!(path.vertices.len() >= 4);
                assert_eq!(path.vertices.len(), path.in_tangents.len());
                assert_eq!(path.vertices.len(), path.out_tangents.len());
                assert!(path.vertices.iter().flatten().all(|v| v.is_finite() && v.abs() < 400.0));
            }
        }
    }
    assert!(stickers::find("circle").is_some_and(|s| s.draw_on.is_some()));
    assert!(stickers::find("arrow").is_some_and(|s| s.draw_on.is_none() && s.nudge > 0.0));
}

#[test]
fn a_rounded_corner_stays_inside_its_edges() {
    let p = stickers::rounded_polygon(&[([0.0, 0.0], 100.0), ([10.0, 0.0], 100.0), ([10.0, 10.0], 0.0)]);
    // Radius 100 on 10-pixel edges is limited to half an edge.
    assert!(p.vertices.iter().flatten().all(|v| (-0.01..=10.01).contains(v)));
}

#[test]
fn the_emoji_stickers_are_single_characters() {
    for (id, _, e) in stickers::EMOJI {
        assert_eq!(e.chars().count(), 1, "{id}");
        assert_eq!(stickers::emoji(id), Some(e));
    }
    assert_eq!(stickers::emoji("nope"), None);
}

#[test]
fn the_pop_overshoots_and_the_fade_ends_at_the_end() {
    let k = stickers::pop_keys(2.0);
    assert_eq!(k[0].1, 0.0);
    assert!(k[1].1 > 100.0);
    assert_eq!(k[2].1, 100.0);
    assert_eq!(stickers::fade_keys(2.0), [(1.8, 100.0), (2.0, 0.0)]);
    assert_eq!(stickers::fade_keys(0.1)[0].0, 0.0);
}
