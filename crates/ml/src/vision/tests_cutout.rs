//! `cutoutEmbed` / `cutoutDecode`'s glue: the prompt scaling, the mask bytes, the
//! kept embeddings and the encoder input. The live parity run through the same glue is
//! `vision::sam2::tests::the_cutout_commands_glue_matches_the_reference` (`--ignored`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_ml_protocol::CutoutPoint;

use super::*;

fn params(points: Vec<CutoutPoint>, boxes: Vec<[f32; 4]>) -> CutoutDecodeParams {
    CutoutDecodeParams { width: 2048, height: 512, points, boxes, mask: "m".into(), logits: "l".into(), ..Default::default() }
}

#[test]
fn prompts_are_scaled_to_the_1024_input_and_a_box_becomes_two_corner_points() {
    let p = params(
        vec![
            CutoutPoint { x: 1024.0, y: 256.0, positive: true },
            CutoutPoint { x: 0.0, y: 512.0, positive: false },
            CutoutPoint { x: f32::NAN, y: 0.0, positive: true },
        ],
        vec![[200.0, 100.0, 100.0, 50.0], [0.0, 0.0, 1.0, 1.0]],
    );
    let pr = prompt_of(&p, None);
    assert_eq!(pr.points, vec![([512.0, 512.0], 1.0), ([0.0, 1024.0], 0.0), ([50.0, 100.0], 2.0), ([100.0, 200.0], 3.0)]);
    assert!(pr.mask.is_none());
    let pr = prompt_of(&params(vec![], vec![]), Some(vec![0.0; LOW * LOW]));
    assert!(pr.points.is_empty() && pr.mask.as_ref().map(Vec::len) == Some(LOW * LOW));
}

#[test]
fn mask_bytes_are_the_probability_at_the_frames_aspect() {
    let mut low = vec![-20.0f32; LOW * LOW];
    for v in low.iter_mut().take(LOW * LOW / 2) {
        *v = 20.0;
    }
    let (w, h) = mask_size(2048, 512);
    let m = mask_bytes(&low, (w as usize, h as usize));
    assert_eq!(m.len(), (w * h) as usize);
    assert_eq!((m[0], m[m.len() - 1]), (255, 0));
    assert_eq!(mask_bytes(&[0.0; LOW * LOW], (4, 4)), vec![128; 16]);
}

#[test]
fn the_last_four_embeddings_are_kept_by_key_and_model() {
    let k = Kept::default();
    let f = |v: f32| Arc::new(Features { top: vec![v], high_res_0: vec![], high_res_1: vec![] });
    for i in 0..6u64 {
        k.put(i, "sam2.1-tiny", f(i as f32));
    }
    assert!(k.get(0, "sam2.1-tiny").is_none() && k.get(1, "sam2.1-tiny").is_none());
    assert_eq!(k.get(5, "sam2.1-tiny").map(|f| f.top[0]), Some(5.0));
    assert!(k.get(5, "sam2.1-base-plus").is_none());
    k.put(5, "sam2.1-tiny", f(9.0));
    assert_eq!(k.get(5, "sam2.1-tiny").map(|f| f.top[0]), Some(9.0));
}

#[test]
fn the_encoder_input_is_planar_rgb_at_1024() {
    let frame: Vec<half::f16> = (0..8 * 4).flat_map(|_| [0.25, 0.5, 1.5].map(half::f16::from_f32)).collect();
    let v = encoder_input(&frame, (8, 4));
    assert_eq!(v.len(), 3 * IMAGE * IMAGE);
    assert!((v[0] - 0.25).abs() < 1e-3 && (v[IMAGE * IMAGE] - 0.5).abs() < 1e-3);
    // Out of range is clamped to 0..1 (the encoder's input range).
    assert!((v[2 * IMAGE * IMAGE] - 1.0).abs() < 1e-3);
}

#[test]
fn the_models_and_their_graphs() {
    assert_eq!(known(None), Some(DEFAULT_CUTOUT_MODEL));
    assert_eq!(known(Some(" sam2.1-tiny ")), Some("sam2.1-tiny"));
    assert_eq!(known(Some("sam3")), None);
    assert_eq!(graph_ids("sam2.1-tiny"), ("sam2.1-tiny-encoder".to_string(), "sam2.1-tiny-decoder".to_string()));
    for m in CUTOUT_MODELS {
        let (e, d) = graph_ids(m);
        let reg = crate::models::BUILTIN;
        assert!(reg.iter().any(|b| b.id == e) && reg.iter().any(|b| b.id == d), "{m}: registry rows");
    }
}

/// A box is two of SAM 2's prompt points (its corners), so a box alone
/// decodes a single mask, as SAM 2's video predictor does; one click decodes three; a point
/// dropped as non-finite doesn't count.
#[test]
fn a_box_alone_decodes_a_single_mask_and_one_click_three() {
    let decide = |p: &CutoutDecodeParams| multimask_of(p, &prompt_of(p, None));
    assert!(!decide(&params(vec![], vec![[10.0, 10.0, 200.0, 100.0]])), "a box alone: single mask");
    assert!(decide(&params(vec![CutoutPoint { x: 5.0, y: 5.0, positive: true }], vec![])), "one click: three masks");
    assert!(!decide(&params(vec![CutoutPoint { x: 5.0, y: 5.0, positive: true }], vec![[10.0, 10.0, 200.0, 100.0]])), "a click and a box");
    let dropped = vec![CutoutPoint { x: 5.0, y: 5.0, positive: true }, CutoutPoint { x: f32::NAN, y: 5.0, positive: true }];
    assert!(decide(&params(dropped, vec![])), "a non-finite point isn't a click");
    // The caller's choice wins.
    let mut p = params(vec![], vec![[10.0, 10.0, 200.0, 100.0]]);
    p.multimask = Some(true);
    assert!(decide(&p));
}
