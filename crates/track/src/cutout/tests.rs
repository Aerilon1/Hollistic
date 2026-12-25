use super::*;

fn anchor(frame: i64, object: u32, x: f32) -> Anchor {
    Anchor { frame, object, points: vec![Prompt { x, y: 5.0, positive: true }], ..Default::default() }
}

fn data(frames: &[i64]) -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), ..Default::default() }],
        anchors: frames.iter().map(|f| anchor(*f, 1, 10.0)).collect(),
        ..Default::default()
    }
}

#[test]
fn cutout_data_round_trips_and_reads_partial_json() {
    let mut d = data(&[3, 9]);
    d.anchors[0].boxes.push([1.0, 2.0, 30.0, 40.0]);
    d.anchors[1].strokes.push(Stroke { positive: false, radius: 4.0, points: vec![[1.0, 1.0], [2.0, 3.0]] });
    d.span = Some([0, 20]);
    assert_eq!(CutoutData::from_json(&d.to_json()), d);
    // Every field defaults: an older or partial file still reads.
    let p = CutoutData::from_json(r#"{"objects": [{"id": 4}]}"#);
    assert_eq!(p.objects[0].id, 4);
    assert!(p.objects[0].visible);
    assert!(p.anchors.is_empty());
    // Empty or damaged: no data, not a crash.
    assert_eq!(CutoutData::from_json(""), CutoutData::default());
    assert_eq!(CutoutData::from_json("{\"objects\": ["), CutoutData::default());
    assert_eq!(d.next_object_id(), 2);
}

#[test]
fn cutout_governing_anchor_is_the_nearest_ties_to_the_earlier() {
    let d = data(&[40, 10]);
    assert_eq!(d.governing_anchor(1, 25).map(|a| a.frame), Some(10));
    assert_eq!(d.governing_anchor(1, 26).map(|a| a.frame), Some(40));
    assert_eq!(d.governing_anchor(1, -100).map(|a| a.frame), Some(10));
    assert_eq!(d.governing_anchor(1, 1000).map(|a| a.frame), Some(40));
    assert!(d.governing_anchor(2, 25).is_none());
}

#[test]
fn cutout_segments_lie_between_neighbouring_anchors() {
    let d = data(&[10, 40]);
    let s = d.segments(1);
    let frames: Vec<[i64; 2]> = s.iter().map(|s| s.frames).collect();
    assert_eq!(frames, [[i64::MIN, 9], [10, 10], [11, 39], [40, 40], [41, i64::MAX]]);
    assert_eq!(d.segment_of(1, 25).map(|s| (s.from, s.to)), Some((Some(0), Some(1))));
    // A span clips them.
    let mut c = d.clone();
    c.span = Some([0, 50]);
    assert_eq!(c.segments(1).first().map(|s| s.frames), Some([0, 9]));
    assert!(c.segment_of(1, 60).is_none());
    // No anchors: no segments.
    assert!(data(&[]).segments(1).is_empty());
}

#[test]
fn cutout_a_prompt_change_rekeys_only_the_segments_its_anchor_bounds() {
    // Anchors A = 10, B = 40, C = 70.
    let d = data(&[10, 40, 70]);
    let keys = |d: &CutoutData| d.segments(1).iter().map(|s| d.segment_key(s)).collect::<Vec<_>>();
    let before = keys(&d);
    let mut e = d.clone();
    e.anchors[1].points[0].x = 11.0;
    let after = keys(&e);
    // Segments: ..A, A, A-B, B, B-C, C, C..: B's change moves A-B, B and B-C only.
    let changed: Vec<bool> = before.iter().zip(&after).map(|(a, b)| a != b).collect();
    assert_eq!(changed, [false, false, true, true, true, false, false]);
    // Another object's anchor changes nothing of object 1.
    let mut f = d.clone();
    f.anchors.push(anchor(25, 2, 1.0));
    assert_eq!(keys(&f), before);
}

#[test]
fn cutout_a_removed_anchor_merges_its_two_segments() {
    let d = data(&[10, 40, 70]);
    let mut e = d.clone();
    e.anchors.remove(1);
    assert_eq!(d.segments(1).len(), 7);
    let s = e.segments(1);
    assert_eq!(s.len(), 5);
    assert_eq!(s[2].frames, [11, 69]);
    assert_eq!(e.segment_of(1, 40), Some(s[2]));
}
