//! Outline (`ec.stylize.outline`), a coloured line around the layer's shape (its
//! alpha), outside, centred on or inside the edge. It replaces the Stroke layer style now that the
//! Layer Style dialog is gone: an ordinary effect, so it shows in Effect
//! Controls and on the NLE timeline like any other.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::util::distance_transform;
use crate::{Buf, EffectCtx, EffectSpec, col, num, p, popup, slider};

pub const ID: &str = "ec.stylize.outline";

/// The largest Size, in layer pixels.
const MAX_SIZE: f64 = 250.0;

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Outline",
        category: "Stylize",
        params: vec![
            p("color", "Color", col(1.0, 1.0, 1.0), ParamUi::Color),
            p("size", "Size", num(4.0), slider(0.0, MAX_SIZE, 0.0, 40.0, 1)),
            p("opacity", "Opacity", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("position", "Position", Value::Enum(0), popup(&["Outside", "Center", "Inside"])),
        ],
        render: outline,
        gpu: false,
        float: true,
    }]
}

fn outline(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let size = ctx.params.f("size").clamp(0.0, MAX_SIZE) * b.scale.max(0.0);
    let opacity = (ctx.params.f("opacity") / 100.0).clamp(0.0, 1.0) as f32;
    if size.is_nan() || size <= 0.0 || opacity <= 0.0 || b.img.width == 0 || b.img.height == 0 {
        return b;
    }
    let (outside, inside) = match ctx.params.e("position") {
        1 => (size / 2.0, size / 2.0),
        2 => (0.0, size),
        _ => (size, 0.0),
    };
    if outside > 0.0 {
        b.pad(outside.ceil() as u32 + 1);
    }
    let (w, h) = (b.img.width as usize, b.img.height as usize);
    let solid: Vec<bool> = b.img.data.iter().map(|px| px[3] >= 0.5).collect();
    let to_solid = if outside > 0.0 { distance_transform(&solid, w, h) } else { Vec::new() };
    let to_clear = if inside > 0.0 {
        let clear: Vec<bool> = solid.iter().map(|s| !s).collect();
        distance_transform(&clear, w, h)
    } else {
        Vec::new()
    };
    let c = ctx.params.color("color");
    let cover = |reach: f64, d: f32| ((reach + 0.5 - f64::from(d)).clamp(0.0, 1.0) as f32) * opacity;
    for (i, px) in b.img.data.iter_mut().enumerate() {
        let a = px[3].clamp(0.0, 1.0);
        // Inside: the line over the layer, only where the layer is.
        if let Some(&d) = to_clear.get(i) {
            let k = cover(inside, d);
            if k > 0.0 {
                for ch in 0..3 {
                    px[ch] = px[ch] * (1.0 - k) + c[ch] * a * k;
                }
            }
        }
        // Outside: the line under the layer.
        if let Some(&d) = to_solid.get(i) {
            let k = cover(outside, d);
            if k > 0.0 {
                let under = (1.0 - px[3].clamp(0.0, 1.0)) * k;
                for ch in 0..3 {
                    px[ch] += c[ch] * under;
                }
                px[3] += under;
            }
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EffectEnv, Image, run_fx};

    /// A 20 × 20 transparent image with a red 8 × 8 square in the middle.
    fn square() -> Image {
        let mut img = Image::new(20, 20);
        for y in 6..14 {
            for x in 6..14 {
                img.set(x, y, [1.0, 0.0, 0.0, 1.0]);
            }
        }
        img
    }

    fn run(position: u32) -> crate::Buf {
        let vals = [("size", num(3.0)), ("color", col(0.0, 0.0, 1.0)), ("position", Value::Enum(position))];
        run_fx(ID, &vals, square(), 0.0, EffectEnv::default())
    }

    fn at(b: &crate::Buf, x: f64, y: f64) -> [f32; 4] {
        b.img.get((x + b.offset[0]) as i64, (y + b.offset[1]) as i64)
    }

    #[test]
    fn outside_draws_a_ring_around_the_shape_and_keeps_the_shape() {
        let b = run(0);
        assert!(b.img.width > 20, "the buffer grows for the outside line");
        assert_eq!(at(&b, 10.0, 10.0), [1.0, 0.0, 0.0, 1.0], "the layer stays on top");
        assert_eq!(at(&b, 4.0, 10.0), [0.0, 0.0, 1.0, 1.0], "2 px out: the line");
        assert_eq!(at(&b, 1.0, 10.0)[3], 0.0, "5 px out: clear");
    }

    #[test]
    fn inside_draws_over_the_edge_only() {
        let b = run(2);
        assert_eq!(b.img.width, 20, "an inside line needs no room");
        assert_eq!(at(&b, 6.0, 10.0), [0.0, 0.0, 1.0, 1.0], "the edge pixel");
        assert_eq!(at(&b, 10.0, 10.0), [1.0, 0.0, 0.0, 1.0], "the middle");
        assert_eq!(at(&b, 3.0, 10.0)[3], 0.0, "nothing outside");
    }

    #[test]
    fn zero_size_or_opacity_and_an_empty_layer_pass_through() {
        for vals in [vec![("size", num(0.0))], vec![("opacity", num(0.0))]] {
            assert_eq!(run_fx(ID, &vals, square(), 0.0, EffectEnv::default()).img.data, square().data);
        }
        let empty = run_fx(ID, &[], Image::new(0, 0), 0.0, EffectEnv::default());
        assert_eq!((empty.img.width, empty.img.height), (0, 0));
        // A layer with nothing opaque gets no line.
        let clear = run_fx(ID, &[], Image::new(6, 6), 0.0, EffectEnv::default());
        assert!(clear.img.data.iter().all(|p| p[3] == 0.0));
    }
}
