//! GPU dense optical flow against the CPU reference (`crates/flow`): the
//! pyramid, DIS alone, the refined field, the consistency, determinism and the fallback. Every
//! test skips without an adapter (as the other GPU tests). Run them on Vulkan (the default here)
//! and with `WGPU_BACKEND=dx12`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_flow::{FlowOpts, Pyramid, global_motion, structure};
use effectcraft_raster::Image;

use crate::fx_sig::flow::{self, Backend, graph, pipes};
use crate::tests::gpu;

fn hash(i: i64, j: i64, o: u64) -> f64 {
    let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
    v ^= v >> 29;
    v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= v >> 32;
    (v % 10_000) as f64 / 10_000.0
}

fn value_noise(x: f64, y: f64, period: f64, o: u64) -> f64 {
    let (fx, fy) = (x / period, y / period);
    let (i, j) = (fx.floor(), fy.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx - i), s(fy - j));
    let (i, j) = (i as i64, j as i64);
    let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
    let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
    a + (b - a) * sy
}

/// The earlier fixtures' texture: smooth value noise in 0.1..0.9, features 8-256 px.
fn texture(x: f64, y: f64) -> f32 {
    let (mut v, mut amp, mut norm) = (0.0, 0.5, 0.0);
    for (k, period) in [256.0, 128.0, 64.0, 32.0, 16.0, 8.0].into_iter().enumerate() {
        v += amp * value_noise(x, y, period, k as u64);
        norm += amp;
        amp *= 0.7;
    }
    (0.1 + 0.8 * v / norm) as f32
}

fn grey(w: u32, h: u32, f: impl Fn(f64, f64) -> f32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = f(x as f64 + 0.5, y as f64 + 0.5);
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// (name, A, B): a sub-pixel translation, a rotation with zoom, a large pan, an occluding square.
fn fixtures() -> Vec<(&'static str, Image, Image)> {
    let (c, s) = (3.0f64.to_radians().cos() / 1.04, 3.0f64.to_radians().sin() / 1.04);
    let rot = move |x: f64, y: f64| {
        let (dx, dy) = (x - 160.0, y - 120.0);
        texture(160.0 + c * dx + s * dy - 1.5, 120.0 - s * dx + c * dy + 0.75)
    };
    let square = |sx: f64| {
        move |x: f64, y: f64| {
            if (sx..sx + 64.0).contains(&x) && (80.0..144.0).contains(&y) { texture(x * 1.7 - sx + 500.0, y * 1.3 + 300.0) } else { texture(x, y) }
        }
    };
    vec![
        ("translation", grey(256, 192, texture), grey(256, 192, |x, y| texture(x - 4.5, y + 2.0))),
        ("rotation-zoom", grey(320, 240, texture), grey(320, 240, rot)),
        ("large-pan", grey(640, 360, texture), grey(640, 360, |x, y| texture(x - 40.0, y - 6.0))),
        ("occlusion", grey(320, 240, square(100.0)), grey(320, 240, square(112.0))),
    ]
}

/// Mean end-point difference of `a` against the reference `b` over every pixel `border` px in
/// from the edges, and the max over the well-posed ones: consistent in the reference
/// (`occluded` false) and matched more than a patch (8 px) inside the other frame. An occluded
/// pixel's vector is unconstrained (content leaving the frame, a disocclusion, a round trip that
/// fails), and a patch matched against the frame's edge samples repeated edge pixels: both fields
/// extrapolate there, and a hair's difference in a coarse level's or a patch's decision (f32 here,
/// f64 accumulators on the CPU) moves them apart, so those differences count in the mean only.
fn diff(a: &[[f32; 2]], b: &[[f32; 2]], occluded: &[bool], w: usize, h: usize, border: usize) -> (f64, f64) {
    let (mut s, mut m, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in border..h - border {
        for x in border..w - border {
            let i = y * w + x;
            let (p, q) = (a[i], b[i]);
            let d = f64::from(p[0] - q[0]).hypot(f64::from(p[1] - q[1]));
            s += d;
            n += 1;
            // Where the reference match lands: within a patch of the frame's edge the patches
            // sample repeated edge pixels and the patch fit is ill-conditioned too.
            let (tx, ty) = (x as f32 + 0.5 + q[0], y as f32 + 0.5 + q[1]);
            let edge = 8.0;
            let inside = (edge..w as f32 - edge).contains(&tx) && (edge..h as f32 - edge).contains(&ty);
            if !occluded[i] && inside {
                m = m.max(d);
            }
        }
    }
    (s / n.max(1) as f64, m)
}

/// `o` with Sundaram's plain occlusion rule, the one a parity test without Tracking
/// Prep ▸ Lines was written with. The rule only marks pixels after the vectors are made, but
/// [`diff`] / [`far`] skip the CPU's occluded pixels, and the strict round trip (the default
/// now) marks fewer of them, so ill-posed vectors in true occlusions would count; the
/// strict rule's own GPU parity is `refined_flow_matches_the_cpu` and the Lines cases.
fn plain_rule(o: FlowOpts) -> FlowOpts {
    FlowOpts { occ: effectcraft_flow::OccOpts::default(), ..o }
}

fn ready() -> Option<(&'static crate::Gpu, std::sync::Arc<pipes::FlowPipes>)> {
    let g = gpu()?;
    let p = pipes::pipes(&g.ctx).expect("the flow module builds");
    assert!(p.complete(), "flow kernels missing on {}: {:?}", g.ctx.name, p.missing);
    Some((g, p))
}

/// Every pyramid level (image, gradients, second derivatives) matches the CPU's within 1e-5.
#[test]
fn pyramid_levels_match_the_cpu() {
    let Some((g, p)) = ready() else { return };
    let (_, a, _) = &fixtures()[1];
    let opts = FlowOpts::good();
    let s = structure(a, &opts.structure);
    let cpu = Pyramid::build(&s, opts.dis.min_side, effectcraft_flow::pyramid::MAX_LEVELS);
    let mut gr = graph::Graph::default();
    let up = gr.upload(&s.data);
    let sizes = flow::pyramid::sizes(s.w, s.h, opts.dis.min_side);
    assert_eq!(sizes, cpu.sizes(), "same level sizes");
    let levels = flow::pyramid::build(&mut gr, up, &sizes, 1);
    let reads: Vec<graph::B> = levels.iter().flat_map(|l| [l.pack, l.pack2]).collect();
    let got = gr.execute(&g.ctx, &p, &reads).unwrap();
    for (l, lv) in cpu.levels.iter().enumerate() {
        let (pack, pack2) = (&got[2 * l], &got[2 * l + 1]);
        let (gxx, gxy) = lv.gx.gradients();
        let (_, gyy) = lv.gy.gradients();
        let mut worst = 0.0f32;
        for i in 0..lv.w() * lv.h() {
            for (k, want) in [lv.img.data[i], lv.gx.data[i], lv.gy.data[i]].into_iter().enumerate() {
                worst = worst.max((pack[3 * i + k] - want).abs());
            }
            for (k, want) in [gxx.data[i], gxy.data[i], gyy.data[i]].into_iter().enumerate() {
                worst = worst.max((pack2[3 * i + k] - want).abs());
            }
        }
        assert!(worst <= 1e-5, "level {l}: {worst}");
    }
}

/// DIS alone (no refinement) on the fixtures: within 0.05 px mean / 0.5 px max of the CPU's DIS
/// outside a 16 px border (the max over the pixels the CPU estimate finds consistent, see
/// [`diff`]).
#[test]
fn dis_matches_the_cpu() {
    let Some((g, p)) = ready() else { return };
    let opts = FlowOpts::good();
    for (name, a, b) in fixtures() {
        let (sa, sb) = (structure(&a, &opts.structure), structure(&b, &opts.structure));
        let weights = opts.structure.weights();
        let (pa, pb) = (Pyramid::build(&sa, opts.dis.min_side, 10), Pyramid::build(&sb, opts.dis.min_side, 10));
        let seed = global_motion(&sa, &sb);
        // The CPU's DIS both ways and its own consistency (which pixels are well posed).
        let mut cpu_pair = effectcraft_flow::dis_pair(&pa, &pb, &opts.dis, &weights, seed.as_ref());
        effectcraft_flow::consistency(&sa, &sb, &weights, &mut cpu_pair);
        let cpu = cpu_pair.fw;
        let (gr, reads, (w, h), _) = flow::graph_with(&a, &b, &opts, false);
        let got = gr.execute(&g.ctx, &p, &reads[..1]).unwrap();
        let fw: Vec<[f32; 2]> = got[0].as_chunks::<2>().0.to_vec();
        let (mean, max) = diff(&fw, &cpu, &cpu_pair.occ_fw, w, h, 16);
        eprintln!("dis {name}: mean {mean:.4} max {max:.4}");
        assert!(mean <= 0.05 && max <= 0.5, "{name}: mean {mean} max {max}");
    }
}

/// The finished field (DIS + refinement + consistency) against `flow::estimate`: vectors within
/// 0.05 px mean / 0.5 px max outside a 16 px border (max: consistent pixels, see [`diff`]), confidence within 0.01 (mean), occlusion
/// agreeing on ≥ 99.5 % of the pixels.
#[test]
fn refined_flow_matches_the_cpu() {
    let Some((g, _)) = ready() else { return };
    let opts = FlowOpts::good();
    for (name, a, b) in fixtures() {
        let cpu = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
        let r = flow::estimate(g, &a, &b, &opts).unwrap();
        assert_eq!(r.backend, Backend::Gpu, "{name}");
        let f = &r.field;
        assert_eq!((f.w, f.h), (cpu.w, cpu.h));
        let (w, h) = (f.w, f.h);
        // Check well-posedness under Sundaram's plain occlusion rule (`plain_rule`, lines 104–109):
        // `cpu` and `r` still run strict occlusion (`FlowOpts::good()`), and `conf`/`agree` still
        // verify strict occlusion parity, while `plain` filters the unconstrained occlusion-boundary
        // pixels where CPU f64 vs GPU f32 refinement can diverge slightly.
        let (sa, sb) = effectcraft_flow::structure_pair(&a, &b, &opts.structure);
        let mut plain = cpu.clone();
        effectcraft_flow::consistency(&sa, &sb, &opts.structure.weights(), &mut plain);
        let (mf, xf) = diff(&f.fw, &cpu.fw, &plain.occ_fw, w, h, 16);
        let (mb, xb) = diff(&f.bw, &cpu.bw, &plain.occ_bw, w, h, 16);
        let n = (w * h) as f64;
        let conf: f64 = f.conf.iter().zip(&cpu.conf).chain(f.conf_bw.iter().zip(&cpu.conf_bw)).map(|(p, q)| f64::from((p - q).abs())).sum::<f64>() / (2.0 * n);
        let agree = f.occ_fw.iter().zip(&cpu.occ_fw).chain(f.occ_bw.iter().zip(&cpu.occ_bw)).filter(|(p, q)| p == q).count() as f64 / (2.0 * n);
        eprintln!(
            "refined {name}: fw mean {mf:.4} max {xf:.4}, bw mean {mb:.4} max {xb:.4}, conf {conf:.5}, occ agree {:.3} %, {:.1} ms, {} dispatches, {:.1} MB",
            agree * 100.0,
            r.stats.ms,
            r.stats.dispatches,
            r.stats.buffer_bytes_peak as f64 / 1e6
        );
        assert!(mf <= 0.05 && xf <= 0.5 && mb <= 0.05 && xb <= 0.5, "{name}: fw {mf} / {xf}, bw {mb} / {xb}");
        assert!(conf <= 0.01, "{name}: confidence differs by {conf}");
        assert!(agree >= 0.995, "{name}: occlusion agrees on {agree}");
    }
}

/// Three guides on the GPU (`ofl_guide_start` before each level's DIS,
/// `ofl_guide_coef` after each `ofl_refine_coef`) against `flow::estimate_guided`: within the
/// tolerance on every fixture (run on Vulkan and with `WGPU_BACKEND=dx12`), and each guide
/// honoured on both.
#[test]
fn guided_flow_matches_the_cpu() {
    use effectcraft_flow::{Guide, Guides};
    let Some((g, _)) = ready() else { return };
    let opts = plain_rule(FlowOpts::good());
    let est = flow::GpuEstimator::new(g);
    for (name, a, b) in fixtures() {
        let plain = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
        let (w, h) = (a.width as f32, a.height as f32);
        // Each guide a little off the unguided motion (the guides move the field there).
        let guide = |fx: f32, fy: f32, d: [f32; 2]| {
            let p = [w * fx, h * fy];
            let v = plain.fw[(p[1] as usize) * plain.w + p[0] as usize];
            Guide { a: p, b: [p[0] + v[0] + d[0], p[1] + v[1] + d[1]] }
        };
        let guides = Guides::new(vec![guide(0.3, 0.4, [0.75, -0.5]), guide(0.6, 0.55, [-0.5, 0.75]), guide(0.45, 0.7, [0.5, 0.5])], 1.0);
        let cpu = effectcraft_flow::estimate_guided(&a, &b, &opts, None, None, &guides).unwrap();
        let r = est.estimate_guided(&a, &b, None, false, Some(&guides)).unwrap();
        assert_eq!(r.backend, Backend::Gpu, "{name}");
        let f = &r.field;
        let (fw_, fh) = (f.w, f.h);
        let (mf, xf) = diff(&f.fw, &cpu.fw, &cpu.occ_fw, fw_, fh, 16);
        let (mb, xb) = diff(&f.bw, &cpu.bw, &cpu.occ_bw, fw_, fh, 16);
        eprintln!("guided {name}: fw mean {mf:.4} max {xf:.4}, bw mean {mb:.4} max {xb:.4}");
        assert!(mf <= 0.05 && xf <= 0.5 && mb <= 0.05 && xb <= 0.5, "{name}: fw {mf} / {xf}, bw {mb} / {xb}");
        for gd in &guides.list {
            let want = [gd.b[0] - gd.a[0], gd.b[1] - gd.a[1]];
            for (who, fld) in [("gpu", f), ("cpu", &cpu)] {
                let v = effectcraft_flow::pins::sample(&fld.fw, fld.w, fld.h, [f64::from(gd.a[0]), f64::from(gd.a[1])]).unwrap();
                let e = (v[0] - f64::from(want[0])).hypot(v[1] - f64::from(want[1]));
                assert!(e < 0.1, "{name} {who}: {v:?} vs {want:?}");
            }
        }
    }
    // No guides: the unguided GPU field, to the bit.
    let (_, a, b) = fixtures().remove(0);
    let x = est.estimate_guided(&a, &b, None, false, Some(&Guides::default())).unwrap();
    let y = est.estimate(&a, &b, None, false).unwrap();
    assert_eq!(x.field, y.field);
}

/// The occlusion term on the GPU (`ofl_consist`'s flags) against
/// `flow::consistency_with` on the CPU estimate's own field and structure images (only the
/// consistency is compared): identical masks for each rule alone and both, both directions, on
/// every fixture (measured on Vulkan and dx12). Then the
/// full GPU estimate with the term on (a luma-only `FlowOpts`; `prepped_flow_matches_the_cpu` runs Lines' own)
/// runs on the GPU and agrees with the CPU estimate as `refined_flow_matches_the_cpu` does.
#[test]
fn gpu_occlusion_term_matches_the_cpu() {
    use effectcraft_flow::OccOpts;
    let Some((g, p)) = ready() else { return };
    let base = FlowOpts::good();
    let settings = [
        OccOpts { boundary: true, boundary_scale: 0.25, ..OccOpts::default() },
        OccOpts { photometric: true, rho: 0.02, ..OccOpts::default() },
        OccOpts { boundary: true, photometric: true, boundary_scale: 0.5, round_trip_scale: 1.0, rho: 0.05 },
        OccOpts { boundary: true, round_trip_scale: 10.0, ..OccOpts::default() },
        OccOpts::on(),
    ];
    let flat = |v: &[[f32; 2]]| -> Vec<f32> { v.iter().flat_map(|p| [p[0], p[1]]).collect() };
    for (name, a, b) in fixtures() {
        let cpu = effectcraft_flow::estimate(&a, &b, &base).unwrap();
        let (sa, sb) = (structure(&a, &base.structure), structure(&b, &base.structure));
        let weights = base.structure.weights();
        let n = cpu.w * cpu.h;
        for occ in settings {
            let mut want = cpu.clone();
            effectcraft_flow::consistency_with(&sa, &sb, &weights, &mut want, &occ);
            let mut plain = cpu.clone();
            effectcraft_flow::consistency(&sa, &sb, &weights, &mut plain);
            let mut gr = graph::Graph::default();
            let sizes = flow::pyramid::sizes(sa.w, sa.h, base.dis.min_side);
            let (ua, ub) = (gr.upload(&sa.data), gr.upload(&sb.data));
            let (la, lb) = (flow::pyramid::build(&mut gr, ua, &sizes, 1), flow::pyramid::build(&mut gr, ub, &sizes, 1));
            let (ff, fb) = (gr.upload(&flat(&cpu.fw)), gr.upload(&flat(&cpu.bw)));
            let cf = flow::consistency::one_way(&mut gr, ff, fb, &la[0], &lb[0], &weights, &occ);
            let cb = flow::consistency::one_way(&mut gr, fb, ff, &lb[0], &la[0], &weights, &occ);
            let got = gr.execute(&g.ctx, &p, &[cf.occ, cb.occ]).unwrap();
            let differ = |m: &[f32], c: &[bool]| m.iter().zip(c).filter(|(g, c)| (**g > 0.5) != **c).count();
            let (df, db) = (differ(&got[0][..n], &want.occ_fw), differ(&got[1][..n], &want.occ_bw));
            let moved = want.occ_fw.iter().zip(&plain.occ_fw).filter(|(a, b)| a != b).count();
            eprintln!("occlusion term {name} {occ:?}: {df} + {db} of {n} differ ({moved} moved by the term)");
            assert_eq!((df, db), (0, 0), "{name}: the masks are identical");
        }
        let on = FlowOpts { occ: settings[3], ..base };
        let r = flow::estimate(g, &a, &b, &on).unwrap();
        assert_eq!(r.backend, Backend::Gpu, "{name}: the term runs on the GPU");
        let want = effectcraft_flow::estimate(&a, &b, &on).unwrap();
        let agree =
            r.field.occ_fw.iter().zip(&want.occ_fw).chain(r.field.occ_bw.iter().zip(&want.occ_bw)).filter(|(p, q)| p == q).count() as f64 / (2 * n) as f64;
        assert!(agree >= 0.995, "{name}: occlusion agrees on {agree}");
    }
}

/// The edge-aware smoothness (`flow::smooth`'s weight per level bound to
/// `ofl_refine_coef`) on a luma-only structure image: the GPU runs it, within the CPU tolerance,
/// and its field differs from the plain one (the weights are used).
#[test]
fn edge_aware_refinement_matches_the_cpu() {
    let Some((g, _)) = ready() else { return };
    let mut opts = FlowOpts::good();
    opts.smooth = effectcraft_flow::SmoothOpts::on();
    let a = line_cel(256, 160, 2.0, 0.0);
    let b = {
        // B: A moved 3 px right, 1 down.
        let mut m = Image::new(a.width, a.height);
        for y in 0..a.height {
            for x in 0..a.width {
                m.set(x, y, a.get(x as i64 - 3, y as i64 - 1));
            }
        }
        m
    };
    let r = flow::estimate(g, &a, &b, &opts).unwrap();
    assert_eq!(r.backend, Backend::Gpu);
    let cpu = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
    let (w, h) = (cpu.w, cpu.h);
    let (mf, xf) = diff(&r.field.fw, &cpu.fw, &cpu.occ_fw, w, h, 16);
    let (mb, xb) = diff(&r.field.bw, &cpu.bw, &cpu.occ_bw, w, h, 16);
    eprintln!("edge-aware: fw mean {mf:.4} max {xf:.4}, bw mean {mb:.4} max {xb:.4}");
    assert!(mf <= 0.05 && xf <= 0.5 && mb <= 0.05 && xb <= 0.5, "fw {mf} / {xf}, bw {mb} / {xb}");
    let plain = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    assert_ne!(plain.field.fw, r.field.fw, "the weights change the field");
    assert_eq!(flow::estimate(g, &a, &b, &opts).unwrap().field, r.field, "bit stable");
}

/// Two runs give the same bits.
#[test]
fn gpu_flow_is_bit_stable() {
    let Some((g, _)) = ready() else { return };
    let (_, a, b) = &fixtures()[3];
    let one = flow::estimate(g, a, b, &FlowOpts::good()).unwrap();
    let two = flow::estimate(g, a, b, &FlowOpts::good()).unwrap();
    assert_eq!(one.backend, Backend::Gpu);
    assert_eq!(one.field, two.field);
}

/// A kernel that isn't there: the CPU reference, exactly, and the result says so.
#[test]
fn a_missing_kernel_falls_back_to_the_cpu() {
    let Some((g, _)) = ready() else { return };
    let (_, a, b) = &fixtures()[0];
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_sor_red")));
    let r = flow::estimate(g, a, b, &FlowOpts::good());
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(None));
    let r = r.unwrap();
    assert_eq!(r.backend, Backend::Cpu);
    assert_eq!(r.field, effectcraft_flow::estimate(a, b, &FlowOpts::good()).unwrap());
    // Options the kernels don't cover, and degenerate input, run on the CPU too.
    // A gradient channel runs on the GPU now (segment matching too).
    let mut o = FlowOpts::good();
    o.dis.patch = 6;
    assert_eq!(flow::estimate(g, a, b, &o).unwrap().backend, Backend::Cpu);
    assert_eq!(flow::estimate(g, a, a, &FlowOpts::good()).unwrap().backend, Backend::Cpu);
    assert!(flow::estimate(g, a, &Image::new(4, 4), &FlowOpts::good()).is_err());
}

/// Two contexts (each headless context has an instance of its own, where device ids repeat) get
/// pipelines of their own: one's pipelines on the other's device would panic in wgpu (caught, a
/// silent CPU fallback). Regression test for keying the cache by `wgpu::Device`.
#[test]
fn each_context_gets_its_own_pipelines() {
    let Some((g, _)) = ready() else { return };
    let Some(other) = crate::Gpu::headless() else { return };
    let (_, a, b) = &fixtures()[0];
    for gpu in [g, &other, g] {
        let r = flow::estimate(gpu, a, b, &FlowOpts::good()).unwrap();
        assert_eq!(r.backend, Backend::Gpu, "{}", gpu.ctx.name);
    }
}

/// A 4K input is resampled to the working size first: the field and the buffers are 1080p's.
#[test]
fn a_4k_pair_costs_what_1080p_does() {
    let Some((g, _)) = ready() else { return };
    let a = grey(3840, 2160, |x, y| texture(x / 2.0, y / 2.0));
    let b = grey(3840, 2160, |x, y| texture(x / 2.0 - 3.0, y / 2.0 + 1.0));
    let big = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    let (a2, b2) = (effectcraft_flow::to_working(&a, 3840, 2160), effectcraft_flow::to_working(&b, 3840, 2160));
    let small = flow::estimate(g, &a2, &b2, &FlowOpts::good()).unwrap();
    assert_eq!((big.field.w, big.field.h), (1920, 1080));
    assert_eq!(big.stats.buffer_bytes_peak, small.stats.buffer_bytes_peak);
    assert_eq!(big.field, small.field);
    eprintln!(
        "1080p pair: {:.1} MB of GPU buffers, {:.1} ms ({:.1} ms CPU: structure + global motion), {} dispatches; 4K input {:.1} ms",
        small.stats.buffer_bytes_peak as f64 / 1e6,
        small.stats.ms,
        small.stats.cpu_ms,
        small.stats.dispatches,
        big.stats.ms
    );
}

/// Direct3D 12 and Vulkan agree within the CPU tolerance (two extra devices: slow, `--ignored`).
#[test]
#[ignore = "needs two extra GPU devices: slow"]
fn dx12_and_vulkan_agree() {
    let device = |backends: wgpu::Backends| -> Option<crate::Gpu> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let adapter = crate::primary::primary_or(&instance, wgpu::PowerPreference::HighPerformance)?; // The primary GPU
        let limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_texture_dimension_2d: limits.max_texture_dimension_2d.min(16384),
            max_buffer_size: limits.max_buffer_size,
            ..wgpu::Limits::default()
        };
        let (d, q) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("flow test"), required_limits, ..Default::default() })).ok()?;
        crate::Gpu::new(&adapter, d, q).ok()
    };
    crate::tests::hold_gpu_lock();
    let (Some(dx), Some(vk)) = (device(wgpu::Backends::DX12), device(wgpu::Backends::VULKAN)) else {
        eprintln!("dx12_and_vulkan_agree: SKIPPED (needs both backends)");
        return;
    };
    for (name, a, b) in fixtures() {
        let x = flow::estimate(&dx, &a, &b, &FlowOpts::good()).unwrap();
        let y = flow::estimate(&vk, &a, &b, &FlowOpts::good()).unwrap();
        assert_eq!((x.backend, y.backend), (Backend::Gpu, Backend::Gpu), "{name}");
        let (w, h) = (x.field.w, x.field.h);
        let (m, mx) = diff(&x.field.fw, &y.field.fw, &y.field.occ_fw, w, h, 16);
        eprintln!("dx12 vs vulkan {name}: mean {m:.5} max {mx:.5}");
        assert!(m <= 0.05 && mx <= 0.5, "{name}: {m} / {mx}");
    }
}

// ---------------------------------------------------------------- the synthesis

use effectcraft_effects::flow_retime::Interp;
use effectcraft_effects::flow_retime::classic::synthesize as cpu_synthesize;
use effectcraft_flow::FlowField;

use crate::fx_sig::flow::synth::{self, Mode};

/// A fully confident uniform translation `d`.
fn uniform(w: usize, h: usize, d: [f32; 2]) -> FlowField {
    let mut f = FlowField::zero(w, h);
    f.fw.fill(d);
    f.bw.fill([-d[0], -d[1]]);
    f
}

/// A flat grey square sliding right over a textured background, with its analytic field (the
/// background it uncovers is occluded one way) — the disocclusion fixture.
fn disocclusion() -> (Image, Image, FlowField) {
    let (w, h) = (128usize, 64usize);
    let (x0, size, d) = (30.0, 24.0, 16.0);
    let scene = |sx: f64| move |x: f64, y: f64| if x >= sx && x < sx + size && (20.0..44.0).contains(&y) { 0.95 } else { texture(x, y) };
    let inside = |x: usize, y: usize, sx: f64| (x as f64 + 0.5) >= sx && (x as f64 + 0.5) < sx + size && (20.0..44.0).contains(&(y as f64 + 0.5));
    let mut f = FlowField::zero(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if inside(x, y, x0) {
                f.fw[i] = [d as f32, 0.0];
            } else if inside(x, y, x0 + d) {
                f.occ_fw[i] = true;
                f.conf[i] = 0.0;
            }
            if inside(x, y, x0 + d) {
                f.bw[i] = [-d as f32, 0.0];
            } else if inside(x, y, x0) {
                f.occ_bw[i] = true;
                f.conf_bw[i] = 0.0;
            }
        }
    }
    (grey(w as u32, h as u32, scene(x0)), grey(w as u32, h as u32, scene(x0 + d)), f)
}

/// A pan with an unmatchable sparkle region (low confidence): the fail-safe holds it.
fn sparkle() -> (Image, Image, FlowField) {
    let (w, h) = (128usize, 96usize);
    let noise = |x: f64, y: f64, seed: u64| (hash(x as i64, y as i64, seed)) as f32;
    let in_sparkle = |x: f64, y: f64| (48.0..80.0).contains(&x) && (32.0..64.0).contains(&y);
    let a = grey(w as u32, h as u32, |x, y| if in_sparkle(x, y) { noise(x, y, 1) } else { texture(x, y) });
    let b = grey(w as u32, h as u32, |x, y| if in_sparkle(x, y) { noise(x, y, 2) } else { texture(x - 4.0, y) });
    let mut f = uniform(w, h, [4.0, 0.0]);
    for y in 0..h {
        for x in 0..w {
            if in_sparkle(x as f64 + 0.5, y as f64 + 0.5) {
                f.conf[y * w + x] = 0.05;
                f.conf_bw[y * w + x] = 0.05;
            }
        }
    }
    (a, b, f)
}

/// Coloured, partly transparent frames (premultiplied): every channel is checked.
fn tint(img: &Image, k: u64) -> Image {
    let mut out = img.clone();
    for (i, p) in out.data.iter_mut().enumerate() {
        let a = 0.6 + 0.4 * hash(i as i64, 7, k) as f32;
        *p = [p[0] * a, p[1] * 0.7 * a, (1.0 - p[2]) * a, a];
    }
    out
}

/// Worst channel difference of two images.
fn worst(a: &Image, b: &Image) -> f32 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..4).map(move |k| (p[k] - q[k]).abs())).fold(0.0, f32::max)
}

/// (name, A, B, field, t values, Hold Below values): the earlier fixtures, a real estimate and a
/// field at half the frames' size (scaled on the GPU like `FlowField::scaled_to`).
type Case = (&'static str, Image, Image, FlowField, Vec<f32>, Vec<f32>);

fn synth_cases() -> Vec<Case> {
    let (w, h) = (96u32, 64u32);
    let d = [5.0f32, -3.0];
    let ta = grey(w, h, texture);
    let tb = grey(w, h, |x, y| texture(x - f64::from(d[0]), y - f64::from(d[1])));
    let (da, db, df) = disocclusion();
    let (sa, sb, sf) = sparkle();
    let (_, oa, ob) = fixtures().swap_remove(3);
    let of = effectcraft_flow::estimate(&oa, &ob, &FlowOpts::good()).unwrap();
    let half = |img: &Image| effectcraft_raster::resample(img, img.width / 2, img.height / 2);
    let hf = effectcraft_flow::estimate(&half(&oa), &half(&ob), &FlowOpts::good()).unwrap();
    vec![
        ("translation", tint(&ta, 1), tint(&tb, 2), uniform(w as usize, h as usize, d), vec![0.25, 0.5, 0.7], vec![0.35]),
        ("disocclusion", da, db, df, vec![0.5, 0.3], vec![0.0, 0.35]),
        ("sparkle", sa, sb, sf, vec![0.3, 0.8], vec![0.35]),
        ("estimated", tint(&oa, 3), tint(&ob, 4), of, vec![0.4, 0.6], vec![0.0, 0.35]),
        ("half-size field", oa.clone(), ob.clone(), hf, vec![0.45], vec![0.35]),
    ]
}

/// GPU Cel Synth and Motion Weighted equal the CPU's within 1/255 on every channel (the 1200
/// fixtures, a real estimate, a field at half size); `t` 0 / 1 are the drawings exactly.
#[test]
fn gpu_synthesis_matches_the_cpu() {
    let Some((g, _)) = ready() else { return };
    for (name, a, b, f, ts, holds) in synth_cases() {
        for &hold in &holds {
            for &t in &ts {
                for (mode, interp) in [(Mode::CelSynth, Interp::CelSynth), (Mode::MotionWeighted, Interp::MotionWeighted)] {
                    let gpu = synth::synthesize(&g.ctx, &a, &b, &f, t, mode, hold).unwrap();
                    let cpu = cpu_synthesize(&a, &b, &f, t, interp, hold);
                    let w = worst(&gpu, &cpu);
                    eprintln!("synth {name} {mode:?} t {t} hold {hold}: worst {w:.6}");
                    assert!(w <= 1.0 / 255.0, "{name} {mode:?} t {t} hold {hold}: {w}");
                }
            }
        }
        for mode in [Mode::CelSynth, Mode::MotionWeighted] {
            assert_eq!(synth::synthesize(&g.ctx, &a, &b, &f, 0.0, mode, 0.35).unwrap(), a, "{name}: t = 0 is A");
            assert_eq!(synth::synthesize(&g.ctx, &a, &b, &f, 1.0, mode, 0.35).unwrap(), b, "{name}: t = 1 is B");
        }
    }
}

/// Two GPU runs give the same bits (the splat's sums are integers).
#[test]
fn gpu_synthesis_is_bit_identical() {
    let Some((g, _)) = ready() else { return };
    for (name, a, b, f, ts, _) in synth_cases().into_iter().skip(1) {
        let t = ts[0];
        let x = synth::synthesize(&g.ctx, &a, &b, &f, t, Mode::CelSynth, 0.35).unwrap();
        let y = synth::synthesize(&g.ctx, &a, &b, &f, t, Mode::CelSynth, 0.35).unwrap();
        let bits = |img: &Image| img.data.iter().flatten().map(|v| v.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&x), bits(&y), "{name}");
    }
}

/// A resident pair: each frame of it runs only the synthesis (no upload), and gives what the
/// one-shot path gives.
#[test]
fn a_resident_pair_synthesises_its_frames() {
    let Some((g, _)) = ready() else { return };
    let (_, a, b, f, _, _) = synth_cases().swap_remove(3);
    let pair = synth::upload_pair(&g.ctx, &a, &b, &f).unwrap();
    for t in [0.2f32, 0.5, 0.9] {
        let x = synth::synthesize_resident(&g.ctx, &pair, t, Mode::CelSynth, 0.35).unwrap();
        assert_eq!(x, synth::synthesize(&g.ctx, &a, &b, &f, t, Mode::CelSynth, 0.35).unwrap(), "t {t}");
    }
}

/// Consecutive resident pairs share their common frame on the device (uploaded
/// once), and synthesise what freshly uploaded pairs do.
#[test]
fn consecutive_pairs_upload_their_common_frame_once() {
    let Some((g, _)) = ready() else { return };
    let p = synth::synth_pipes(&g.ctx).unwrap();
    let f: Vec<Image> = (0..3).map(|k| tint(&pan(160, 96, k as f64), 1)).collect();
    let field = |a: &Image, b: &Image| std::sync::Arc::new(flow::estimate(g, a, b, &FlowOpts::good()).unwrap().field);
    let (f01, f12) = (field(&f[0], &f[1]), field(&f[1], &f[2]));
    let ups = || synth::FRAME_UPLOADS.with(std::cell::Cell::get);
    let before = ups();
    let o01: std::sync::Arc<dyn std::any::Any + Send + Sync> = f01.clone();
    let r01 = synth::resident(&g.ctx, &p, &f[0], &f[1], &f01, &o01).unwrap();
    assert_eq!(ups() - before, 2);
    let o12: std::sync::Arc<dyn std::any::Any + Send + Sync> = f12.clone();
    let r12 = synth::resident(&g.ctx, &p, &f[1], &f[2], &f12, &o12).unwrap();
    assert_eq!(ups() - before, 3, "frame 1 went up once");
    for (r, (a, b, fl)) in [(r01, (&f[0], &f[1], &f01)), (r12, (&f[1], &f[2], &f12))] {
        let same = synth::Resident { a: r.a.clone(), b: r.b.clone(), vec: r.vec.clone(), aux: r.aux.clone(), w: r.w, h: r.h, k: r.k, cel: Default::default() };
        let kept = synth::synthesize_resident(&g.ctx, &synth::ResidentPair(same, a.clone(), b.clone(), (**fl).clone()), 0.4, Mode::CelSynth, 0.35).unwrap();
        assert_eq!(kept, synth::synthesize(&g.ctx, a, b, fl, 0.4, Mode::CelSynth, 0.35).unwrap());
    }
}

/// A resident pair goes up from borrowed slices bit for bit (frames and field planes
/// read back equal the bytes the earlier upload copied), and the cache keys a frame by its
/// pixels (`synth::FrameKey`, no copy): equal pixels hit, a one-bit change anywhere misses.
#[test]
fn a_resident_pair_goes_up_bit_for_bit_and_keys_by_its_pixels() {
    let Some((g, _)) = ready() else { return };
    let p = synth::synth_pipes(&g.ctx).unwrap();
    let f: Vec<Image> = (0..2).map(|k| tint(&pan(160, 96, k as f64 + 7.0), 31)).collect();
    let field = std::sync::Arc::new(flow::estimate(g, &f[0], &f[1], &FlowOpts::good()).unwrap().field);
    let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = field.clone();
    let r = synth::resident(&g.ctx, &p, &f[0], &f[1], &field, &owner).unwrap();
    let (w, h) = (r.w, r.h);
    let back = |b: &wgpu::Buffer| {
        let (d, size) = (&g.ctx.device, b.size());
        let st = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(b, 0, &st, 0, size);
        g.ctx.queue.submit([enc.finish()]);
        g.ctx.read_buffer(&st, w * 16, w * 16, h).unwrap()
    };
    assert_eq!(back(&r.a), bytemuck::cast_slice::<[f32; 4], u8>(&f[0].data), "frame A");
    assert_eq!(back(&r.b), bytemuck::cast_slice::<[f32; 4], u8>(&f[1].data), "frame B");
    assert_eq!((field.w, field.h), (w, h), "the fixture's field is at the frames' size (no ofl_fscale)");
    let (vec, aux) = synth::field_planes(&field).unwrap();
    assert_eq!(back(&r.vec), bytemuck::cast_slice::<[f32; 4], u8>(&vec), "vectors");
    assert_eq!(back(&r.aux), bytemuck::cast_slice::<[f32; 4], u8>(&aux), "confidence and occlusion");
    // Copies of the same pixels: the same resident pair.
    let (ca, cb) = (f[0].clone(), f[1].clone());
    assert!(std::sync::Arc::ptr_eq(&r, &synth::resident(&g.ctx, &p, &ca, &cb, &field, &owner).unwrap()));
    // One bit of one pixel between the samples (index 1), and of the last pixel: new pairs.
    for i in [1, f[1].data.len() - 1] {
        let mut d = f[1].clone();
        d.data[i][2] = f32::from_bits(d.data[i][2].to_bits() ^ 1);
        assert_ne!(synth::FrameKey::of(&d), synth::FrameKey::of(&f[1]), "pixel {i}");
        assert!(!std::sync::Arc::ptr_eq(&r, &synth::resident(&g.ctx, &p, &f[0], &d, &field, &owner).unwrap()), "pixel {i}");
    }
    assert_eq!(synth::FrameKey::of(&ca), synth::FrameKey::of(&f[0]));
}

/// With a synthesis kernel missing the GPU path reports why (the effect then synthesises on the
/// CPU); with an estimate kernel missing the GPU estimator says Cpu before computing anything
/// (the cache keys by it) and its result is the CPU reference's.
#[test]
fn a_missing_kernel_is_reported_and_keys_the_cpu() {
    use effectcraft_effects::flow_lib::{Backend as LibBackend, Estimator};
    let Some((g, _)) = ready() else { return };
    let (_, a, b, f, _, _) = synth_cases().swap_remove(1);
    let est = flow::GpuEstimator::new(g);
    assert_eq!(est.backend(), LibBackend::Gpu);
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_splat")));
    let r = synth::synthesize(&g.ctx, &a, &b, &f, 0.5, Mode::CelSynth, 0.0);
    assert!(r.as_ref().is_err_and(|e| e.contains("synthesis")), "{:?}", r.err());
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_sor_red")));
    assert_eq!(est.backend(), LibBackend::Cpu, "a missing estimate kernel keys the CPU");
    let (_, fa, fb) = fixtures().swap_remove(0);
    let (field, got) = est.good(&fa, &fb).unwrap();
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(None));
    assert_eq!(got, LibBackend::Cpu);
    assert_eq!(field, effectcraft_flow::estimate(&fa, &fb, &FlowOpts::good()).unwrap());
    assert_eq!(est.backend(), LibBackend::Gpu);
}

/// A retired context (device lost, a readback deadline) keys and computes the CPU: the app's
/// estimator outlives the compositor it was made from. Regression test: the
/// estimator kept trying the retired device and keyed its fallbacks as GPU entries.
#[test]
fn a_retired_context_keys_and_computes_the_cpu() {
    use effectcraft_effects::flow_lib::{Backend as LibBackend, Estimator};
    let Some(_) = ready() else { return };
    let Some(own) = crate::Gpu::headless() else { return };
    let est = flow::GpuEstimator::new(&own);
    assert_eq!(est.backend(), LibBackend::Gpu);
    (own.ctx.device_failure_notifier())("test: device lost".into());
    assert_eq!(est.backend(), LibBackend::Cpu, "a retired context keys the CPU");
    let (_, fa, fb) = fixtures().swap_remove(0);
    let (field, got) = est.good(&fa, &fb).unwrap();
    assert_eq!(got, LibBackend::Cpu);
    assert_eq!(field, effectcraft_flow::estimate(&fa, &fb, &FlowOpts::good()).unwrap());
}

/// The bench's GPU timing at 1080p (an idle GPU; `--ignored`), after a warm-up pass (pipelines
/// built): a new pair (flow, upload, synthesis) and a frame of a resident pair, the latter with
/// the readback (what the bench and the CPU compositor's accelerator see) and without it (the GPU
/// compositor: the result stays on the device). Medians of five.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn synthesis_timing_at_1080p() {
    let Some((g, _)) = ready() else { return };
    let (w, h) = (1920u32, 1080u32);
    let a = tint(&grey(w, h, texture), 1);
    let b = tint(&grey(w, h, |x, y| texture(x - 6.0, y + 2.0)), 2);
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Warm-up: every pipeline built, buffers allocated once.
    let r = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    assert_eq!(r.backend, Backend::Gpu);
    let pair = synth::upload_pair(&g.ctx, &a, &b, &r.field).unwrap();
    let _ = synth::synthesize_resident(&g.ctx, &pair, 0.5, Mode::CelSynth, 0.35).unwrap();
    let p = synth::synth_pipes(&g.ctx).unwrap();
    let (mut flow_ms, mut cpu_ms, mut upload_ms, mut read, mut gpu_only, mut mw) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for k in 0..5 {
        let t = std::time::Instant::now();
        let r = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
        flow_ms.push(ms(t));
        cpu_ms.push(r.stats.cpu_ms);
        let t = std::time::Instant::now();
        let pair = synth::upload_pair(&g.ctx, &a, &b, &r.field).unwrap();
        upload_ms.push(ms(t));
        let tt = 0.1 + 0.17 * k as f32;
        let t = std::time::Instant::now();
        let _ = synth::synthesize_resident(&g.ctx, &pair, tt, Mode::CelSynth, 0.35).unwrap();
        read.push(ms(t));
        let t = std::time::Instant::now();
        let out = synth::run_look(&g.ctx, &p, &pair.0, tt, Mode::CelSynth, 0.35, synth::Look::off(), None).unwrap();
        let _ = g.ctx.poll_readbacks(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
        gpu_only.push(ms(t));
        drop(out);
        let t = std::time::Instant::now();
        let out = synth::run_look(&g.ctx, &p, &pair.0, tt, Mode::MotionWeighted, 0.35, synth::Look::off(), None).unwrap();
        let _ = g.ctx.poll_readbacks(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
        mw.push(ms(t));
        drop(out);
    }
    let (f, c, u, rd, go, m) = (median(flow_ms), median(cpu_ms), median(upload_ms), median(read), median(gpu_only), median(mw));
    eprintln!(
        "1080p ({}): flow {f:.1} ms (CPU part {c:.1}), pair upload {u:.1} ms, Cel Synth frame {go:.1} ms on the device / {rd:.1} ms with the readback, Motion Weighted {m:.1} ms; new pair ≈ {:.1} ms",
        g.ctx.name,
        f + u + go
    );
    // Where a new pair's time goes (each stage submitted and waited for), and an
    // in-order run with the app's estimator: kept buffers and pyramids, then the seed of pair k+1
    // made on another thread while pair k runs (Analyze Motion's loop).
    let prof = flow::profile(g, &a, &b, &FlowOpts::good()).unwrap();
    let mut by: Vec<(String, f64)> = vec![];
    for (n, v) in &prof.stats.stages {
        match by.iter_mut().find(|(m, _)| m == n) {
            Some(e) => e.1 += v,
            None => by.push((n.clone(), *v)),
        }
    }
    let sum: f64 = by.iter().map(|(_, v)| v).sum();
    let group = |k: &str| by.iter().filter(|(n, _)| n.ends_with(k)).map(|(_, v)| v).sum::<f64>();
    eprintln!(
        "stages ({:.1} ms profiled, sum {sum:.1}; dis {:.1}, refine {:.1}): {}",
        prof.stats.ms,
        group(" dis"),
        group(" refine"),
        by.iter().map(|(n, v)| format!("{n} {v:.1}")).collect::<Vec<_>>().join(", ")
    );
    let frames: Vec<Image> = (0..7).map(|k| tint(&grey(w, h, |x, y| texture(x - 6.0 * k as f64, y + 2.0 * k as f64)), 1)).collect();
    let est = flow::GpuEstimator::new(g);
    let _ = est.estimate(&frames[0], &frames[1], None, false).unwrap();
    let (mut fresh, mut kept) = (vec![], vec![]);
    for k in 1..6 {
        let t = std::time::Instant::now();
        let _ = flow::estimate(g, &frames[k], &frames[k + 1], &FlowOpts::good()).unwrap();
        fresh.push(ms(t));
    }
    est.forget();
    let _ = est.estimate(&frames[0], &frames[1], None, false).unwrap();
    for k in 1..6 {
        let t = std::time::Instant::now();
        let r = est.estimate(&frames[k], &frames[k + 1], None, false).unwrap();
        assert_eq!(r.stats.uploads, 1);
        kept.push(ms(t));
    }
    est.forget();
    let _ = est.estimate(&frames[0], &frames[1], None, false).unwrap();
    let t = std::time::Instant::now();
    let opts = FlowOpts::good();
    std::thread::scope(|sc| {
        let mut next = Some(sc.spawn(|| effectcraft_flow::seed(&frames[1], &frames[2], &opts)));
        for k in 1..6 {
            let seed = next.take().map(|h| h.join().unwrap());
            if k + 2 < frames.len() {
                let (fa, fb, o) = (&frames[k + 1], &frames[k + 2], &opts);
                next = Some(sc.spawn(move || effectcraft_flow::seed(fa, fb, o)));
            }
            let _ = est.estimate(&frames[k], &frames[k + 1], seed, false).unwrap();
        }
    });
    let overlapped = ms(t) / 5.0;
    let p = synth::synth_pipes(&g.ctx).unwrap();
    let (mut up_fresh, mut up_kept, mut up_hit) = (vec![], vec![], vec![]);
    let field = std::sync::Arc::new(r.field.clone());
    let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = field.clone();
    for k in 1..6 {
        // Two frames no resident pair holds (the cache's compares and copies included).
        let (x, y) = (tint(&frames[k], 10 + k as u64), tint(&frames[k + 1], 20 + k as u64));
        let t = std::time::Instant::now();
        let _ = synth::resident(&g.ctx, &p, &x, &y, &field, &owner).unwrap();
        up_fresh.push(ms(t));
        let _ = synth::resident(&g.ctx, &p, &frames[k - 1], &frames[k], &field, &owner).unwrap();
        let t = std::time::Instant::now();
        let _ = synth::resident(&g.ctx, &p, &frames[k], &frames[k + 1], &field, &owner).unwrap();
        up_kept.push(ms(t));
        // The same pair again: the lookup every later frame of the pair pays.
        let t = std::time::Instant::now();
        let _ = synth::resident(&g.ctx, &p, &frames[k], &frames[k + 1], &field, &owner).unwrap();
        up_hit.push(ms(t));
    }
    eprintln!(
        "in order ({}): a new pair's flow {:.1} ms fresh, {:.1} ms with kept buffers, {:.1} ms with the seed made ahead too; a resident pair's upload {:.1} ms for two new frames, {:.1} ms sharing its first frame, {:.2} ms kept",
        g.ctx.name,
        median(fresh),
        median(kept),
        overlapped,
        median(up_fresh),
        median(up_kept),
        median(up_hit)
    );
}

// ---------------------------------------------------------------- kept buffers, seeds made ahead, stages

/// Frame `k` of a pan (3 px right, 1 px up a frame) over the texture.
fn pan(w: u32, h: u32, k: f64) -> Image {
    grey(w, h, |x, y| texture(x - 3.0 * k, y + k))
}

/// The app's estimator keeps its buffers and the last two frames' pyramids: an in-order run
/// uploads each frame once, creates no buffer after the second pair (the first pair's two
/// pyramids are both kept; from then on the oldest one's buffers go to the next), and every field equals a
/// fresh estimate's bit for bit; a size change reallocates; release drops everything.
#[test]
fn kept_buffers_give_the_fresh_fields() {
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let f: Vec<Image> = (0..4).map(|k| pan(320, 180, k as f64)).collect();
    let fresh = |a: &Image, b: &Image| flow::estimate(g, a, b, &FlowOpts::good()).unwrap().field;
    let r = est.estimate(&f[0], &f[1], None, false).unwrap();
    assert_eq!((r.backend, r.stats.uploads), (Backend::Gpu, 2));
    assert_eq!(r.field, fresh(&f[0], &f[1]));
    let (created, frames) = est.kept();
    assert!(created > 0 && frames == 2, "{created} buffers, {frames} frames");
    let big = est.resident_bytes();
    assert_eq!(r.stats.resident_bytes, big);
    let r = est.estimate(&f[1], &f[2], None, false).unwrap();
    assert_eq!(r.stats.uploads, 1, "frame 1's pyramid is kept");
    assert_eq!(r.field, fresh(&f[1], &f[2]));
    let created = est.kept().0;
    // The other way round (a pair in key order can run backwards in time).
    let r = est.estimate(&f[3], &f[2], None, false).unwrap();
    assert_eq!(r.stats.uploads, 1, "frame 2's pyramid is kept");
    assert_eq!(r.field, fresh(&f[3], &f[2]));
    assert_eq!(est.kept(), (created, 2), "no buffer created after the second pair");
    // Another size: new buffers, the old ones dropped.
    let (a, b) = (pan(160, 96, 0.0), pan(160, 96, 1.0));
    let r = est.estimate(&a, &b, None, false).unwrap();
    assert_eq!(r.stats.uploads, 2);
    assert_eq!(r.field, fresh(&a, &b));
    assert!(est.kept().0 > created, "a size change reallocates");
    assert!(est.resident_bytes() < big, "the larger buffers are gone: {} vs {big}", est.resident_bytes());
    // Purge / Free GPU Memory.
    effectcraft_effects::flow_lib::Estimator::release(&est);
    assert_eq!((est.resident_bytes(), est.kept().1), (0, 0));
}

/// The kept buffers go after `IDLE_RELEASE` without a request (the clock is
/// injected: no sleeping), not before, and a request in between restarts the wait.
#[test]
fn kept_buffers_are_released_when_idle() {
    use std::time::{Duration, Instant};
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let (a, b) = (pan(160, 96, 0.0), pan(160, 96, 1.0));
    est.estimate(&a, &b, None, false).unwrap();
    assert!(est.resident_bytes() > 0);
    let t0 = Instant::now();
    est.touched(t0);
    assert!(!est.release_if_idle(t0 + flow::IDLE_RELEASE - Duration::from_secs(1)));
    assert!(est.resident_bytes() > 0, "not idle long enough");
    est.touched(t0 + Duration::from_secs(30));
    assert!(!est.release_if_idle(t0 + flow::IDLE_RELEASE + Duration::from_secs(1)), "a request in between restarts the wait");
    assert!(est.resident_bytes() > 0);
    assert!(est.release_if_idle(t0 + Duration::from_secs(30) + flow::IDLE_RELEASE));
    assert_eq!((est.resident_bytes(), est.kept().1), (0, 0));
    // A new request refills the buffers.
    est.estimate(&a, &b, None, false).unwrap();
    assert!(est.resident_bytes() > 0);
}

/// Purge / Free GPU Memory (the UI thread) while a pair holds the kept buffers
/// (Analyze Motion on its job thread) returns at once instead of waiting for the pair; the kept
/// buffers are dropped before the next pair.
#[test]
fn release_while_a_pair_runs_does_not_wait() {
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let f: Vec<Image> = (0..3).map(|k| pan(320, 180, k as f64)).collect();
    est.estimate(&f[0], &f[1], None, false).unwrap();
    let returned = std::thread::scope(|s| {
        let busy = est.hold();
        let (tx, rx) = std::sync::mpsc::channel();
        let est = &est;
        let t = s.spawn(move || {
            effectcraft_effects::flow_lib::Estimator::release(est);
            let _ = tx.send(());
        });
        let r = rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok();
        drop(busy);
        let _ = t.join();
        r
    });
    assert!(returned, "release waited for the running pair");
    let r = est.estimate(&f[1], &f[2], None, false).unwrap();
    assert_eq!(r.stats.uploads, 2, "frame 1's pyramid was released");
    assert_eq!(r.field, flow::estimate(g, &f[1], &f[2], &FlowOpts::good()).unwrap().field);
}

/// A seed made ahead (`flow::seed` of the same frames) gives the same field; one of another size
/// is remade.
#[test]
fn a_seed_made_ahead_gives_the_same_field() {
    let Some((g, _)) = ready() else { return };
    let (a, b) = (pan(320, 180, 0.0), pan(320, 180, 2.0));
    let est = flow::GpuEstimator::new(g);
    let plain = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    let seeded = est.estimate(&a, &b, Some(effectcraft_flow::seed(&a, &b, &FlowOpts::good())), false).unwrap();
    assert_eq!(seeded.backend, Backend::Gpu);
    assert_eq!(seeded.field, plain.field);
    assert!(seeded.stats.cpu_ms < plain.stats.cpu_ms, "the seed wasn't made again");
    est.forget();
    let other = effectcraft_flow::seed(&pan(160, 96, 0.0), &pan(160, 96, 2.0), &FlowOpts::good());
    assert_eq!(est.estimate(&a, &b, Some(other), false).unwrap().field, plain.field);
}

/// A profiled estimate names its stages, the same field as an unprofiled one, and its stages
/// account for its time.
#[test]
fn a_profiled_estimate_times_its_stages() {
    let Some((g, _)) = ready() else { return };
    let (a, b) = (pan(320, 180, 0.0), pan(320, 180, 2.0));
    let p = flow::profile(g, &a, &b, &FlowOpts::good()).unwrap();
    assert_eq!(p.field, flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap().field);
    let names: Vec<&str> = p.stats.stages.iter().map(|(n, _)| n.as_str()).collect();
    for want in ["structure", "seed", "setup", "pyramid", "L0 dis", "L0 refine", "consistency", "readback"] {
        assert!(names.contains(&want), "{want} missing from {names:?}");
    }
    let sum: f64 = p.stats.stages.iter().map(|(_, ms)| ms).sum();
    assert!(sum <= p.stats.ms + 0.5 && sum >= 0.5 * p.stats.ms, "stages {sum} ms of {} ms", p.stats.ms);
    assert!(flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap().stats.stages.is_empty());
}

// ---------------------------------------------------------------- Flow Retime on the GPU compositor

mod compositor {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use effectcraft_color::Label;
    use effectcraft_effects::flow_retime;
    use effectcraft_keyframe::Value;
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerSource, Project};
    use effectcraft_raster::Image;
    use effectcraft_render::ai::{FrameInterpolator, set_interpolator};
    use effectcraft_render::{Backend as RenderBackend, FootageSource, RenderOpts, Renderer};
    use effectcraft_time::{FrameRate, Tick};

    use super::texture;
    use crate::tests::gpu;

    /// A 24 fps clip panning 3 px a frame over a smooth texture (premultiplied, opaque).
    struct Pan;

    impl FootageSource for Pan {
        fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            let k = f.frame_rate.frame_at(t) as f64;
            let mut img = Image::new(f.width, f.height);
            for y in 0..f.height {
                for x in 0..f.width {
                    let v = texture(x as f64 + 0.5 - 3.0 * k, y as f64 + 0.5);
                    img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
                }
            }
            Some(Arc::new(img))
        }
    }

    /// A 30 fps comp with the 24 fps clip (its Frame Blending switch `blend`), and Flow Retime with
    /// `vals` first in its stack when `vals` is `Some`.
    fn project(blend: FrameBlend, vals: Option<&[(&str, Value)]>) -> (Project, ItemId) {
        let mut p = Project::default();
        p.settings.bit_depth = BitDepth::Bpc32;
        let mut comp = Comp::new(80, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        comp.enable_frame_blending = true;
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let clip = Footage {
            path: "flow-retime-gpu-pan.mov".into(),
            kind: FootageKind::Video,
            width: 80,
            height: 48,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::FPS_24,
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            alpha: AlphaMode::Ignore,
            loop_count: 1,
            ..Default::default()
        };
        let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip));
        let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (80, 48), None);
        l.switches.frame_blend = blend;
        if let Some(vals) = vals {
            let spec = flow_retime::spec().unwrap();
            let mut next = p.next_id;
            let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [80.0, 48.0]);
            p.next_id = next;
            for (k, v) in vals {
                g.get_mut(k).unwrap_or_else(|| panic!("no {k}")).value = v.clone();
            }
            l.props.sub_mut("effects").unwrap().children.insert(0, g.into());
        }
        p.comp_mut(cid).unwrap().layers.push(l);
        (p, cid)
    }

    fn cpu(p: &Project, cid: ItemId, t: Tick) -> Image {
        Renderer::new(p, &Pan, RenderOpts { backend: RenderBackend::Cpu, ..RenderOpts::default() }).comp_frame_cpu(cid, t)
    }

    fn on_gpu(g: &crate::Gpu, p: &Project, cid: ItemId, t: Tick) -> Image {
        let mut r = Renderer::new(p, &Pan, RenderOpts { backend: RenderBackend::Gpu, ..RenderOpts::default() });
        r.accel = Some(g);
        g.render(&r, cid, t).expect("the GPU renders the frame")
    }

    fn worst(a: &Image, b: &Image) -> f32 {
        a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..4).map(move |k| (p[k] - q[k]).abs())).fold(0.0, f32::max)
    }

    /// A Cel Synth (and a Motion Weighted) layer renders the same on both compositors within the
    /// GPU tolerance (1/255), the GPU's synthesis really ran, and a frame on a source frame is
    /// that frame on both.
    #[test]
    fn gpu_and_cpu_effect_agree() {
        let Some(g) = gpu() else { return };
        for interp in [4u32, 3] {
            let (p, cid) = project(FrameBlend::Off, Some(&[("interp", Value::Enum(interp)), ("drawings", Value::Enum(0))]));
            for k in [1i64, 2, 4, 5] {
                let t = FrameRate::FPS_30.tick_of(k);
                let before = super::flow::retime::GPU_SYNTHS.load(Ordering::SeqCst);
                let (c, gi) = (cpu(&p, cid, t), on_gpu(g, &p, cid, t));
                let w = worst(&c, &gi);
                eprintln!("flow retime interp {interp} frame {k}: worst {w:.6}");
                assert!(w <= 1.0 / 255.0, "interp {interp} frame {k}: {w}");
                // Comp frames 1, 2, 4 show source 0.8, 1.6, 3.2: in-betweens; 5 shows source frame 4.
                let synth = super::flow::retime::GPU_SYNTHS.load(Ordering::SeqCst) > before;
                assert_eq!(synth, k != 5, "interp {interp} frame {k}: the GPU synthesised");
            }
        }
    }

    /// Show ▸ Confidence on the GPU compositor is the CPU's
    /// confidence / occlusion view (the CPU path), not the plain in-between.
    #[test]
    fn show_confidence_on_the_gpu_is_the_cpus_view() {
        let Some(g) = gpu() else { return };
        for interp in [4u32, 3] {
            let show = [("interp", Value::Enum(interp)), ("drawings", Value::Enum(0)), ("show", Value::Enum(flow_retime::SHOW_CONFIDENCE))];
            let (p, cid) = project(FrameBlend::Off, Some(&show));
            let (plain, pid) = project(FrameBlend::Off, Some(&[("interp", Value::Enum(interp)), ("drawings", Value::Enum(0))]));
            let t = FrameRate::FPS_30.tick_of(2);
            let before = super::flow::retime::GPU_SYNTHS.load(Ordering::SeqCst);
            let (c, gi) = (cpu(&p, cid, t), on_gpu(g, &p, cid, t));
            assert_eq!(super::flow::retime::GPU_SYNTHS.load(Ordering::SeqCst), before, "interp {interp}: no GPU synthesis");
            assert!(worst(&c, &gi) <= 1.0 / 255.0, "interp {interp}: {}", worst(&c, &gi));
            // The view differs from the plain in-between (the test sees the view, not a no-op).
            assert!(worst(&c, &cpu(&plain, pid, t)) > 1.0 / 64.0, "interp {interp}: the confidence tint shows");
        }
    }

    /// Answers a flat frame whose red channel is the requested weight.
    struct Mock;

    impl FrameInterpolator for Mock {
        fn fingerprint(&self) -> u64 {
            0x1210
        }
        fn interpolate(&self, _pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
            Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
        }
    }

    /// Neural on the GPU compositor runs on the CPU path, unchanged: Frame Blending ▸ AI's frames.
    #[test]
    fn a_neural_layer_on_the_gpu_equals_frame_blending_ai() {
        let Some(g) = gpu() else { return };
        set_interpolator(Some(Arc::new(Mock) as Arc<dyn FrameInterpolator>));
        let (neural, cid) = project(FrameBlend::Off, Some(&[("interp", Value::Enum(flow_retime::NEURAL)), ("drawings", Value::Enum(0))]));
        let (ai, aid) = project(FrameBlend::Ai, None);
        let t = FrameRate::FPS_30.tick_of(1);
        let (x, y) = (on_gpu(g, &neural, cid, t), cpu(&ai, aid, t));
        set_interpolator(None);
        assert!(worst(&x, &y) <= 1e-6, "{}", worst(&x, &y));
        assert!((x.data[0][0] - 0.8).abs() < 1.0 / 64.0, "the Mock's in-between: {:?}", x.data[0]);
    }
}

// ---------------------------------------------------------------- fusion

/// A two-region pair (left moves by `l`, right by `r`) and three candidates: the refined flow, the
/// camera's translation `l`, and a constant `r` with a wobble.
fn fusion_case(w: u32, h: u32) -> (Image, Image, Vec<effectcraft_flow::Candidate>) {
    use effectcraft_flow::{Candidate, CandidateKind};
    let (l, r) = ([3.0, 1.0], [-4.0, 2.0]);
    let half = w as f64 / 2.0;
    let t2 = |x: f64, y: f64| texture(x * 1.3 + 700.0, y * 0.9 + 300.0);
    let a = grey(w, h, |x, y| if x < half { texture(x, y) } else { t2(x, y) });
    let b = grey(w, h, |x, y| if x < half { texture(x - l[0], y - l[1]) } else { t2(x - r[0], y - r[1]) });
    let (wu, hu) = (w as usize, h as usize);
    let good = effectcraft_flow::estimate(&a, &b, &FlowOpts::good()).unwrap();
    let mut cam = FlowField::zero(wu, hu);
    cam.fw = vec![[l[0] as f32, l[1] as f32]; wu * hu];
    cam.bw = vec![[-(l[0] as f32), -(l[1] as f32)]; wu * hu];
    let mut wob = FlowField::zero(wu, hu);
    for i in 0..wu * hu {
        let s = ((i * 7919) % 17) as f32 * 0.05;
        wob.fw[i] = [r[0] as f32 + s, r[1] as f32];
        wob.bw[i] = [-(r[0] as f32), -(r[1] as f32) - s];
    }
    let c = vec![
        Candidate { kind: CandidateKind::Dis, field: good },
        Candidate { kind: CandidateKind::Neural, field: wob },
        Candidate { kind: CandidateKind::Homography, field: cam },
    ];
    (a, b, c)
}

/// The GPU's labels equal the CPU's on ≥ 99.5 % of pixels and the fused field is
/// within the tolerance (mean ≤ 0.05 px, max ≤ 0.5 px where well-posed); two runs, same bits.
#[test]
fn gpu_fusion_matches_the_cpu() {
    use effectcraft_flow::fuse::{FuseOpts, fuse_line_maps, labels_lines, usable};
    let Some((g, _)) = ready() else { return };
    // And with the line term (Tracking Prep ▸ Lines).
    for (opts, (w, h)) in
        [(FuseOpts::best(), (256u32, 160u32)), (FuseOpts::best(), (321, 203)), (FuseOpts::lines(), (256, 160)), (FuseOpts::lines(), (321, 203))]
    {
        let (a, b, c) = fusion_case(w, h);
        let r = flow::fuse::fuse(&g.ctx, &a, &b, &c, &opts).unwrap();
        assert_eq!(r.backend, Backend::Gpu);
        let cpu = effectcraft_flow::fuse(&a, &b, &c, &opts).unwrap();
        let so = opts.structure;
        let (sa, sb) = (structure(&a, &so), structure(&b, &so));
        let (la, lbm) = fuse_line_maps(&a, &b);
        let (lf, lb) = labels_lines(&sa, &sb, Some((&la, &lbm)), &usable(&c, w as usize, h as usize), &opts);
        let (gf, gb) = r.labels.clone().unwrap();
        let n = (w * h) as f64;
        let agree = lf.iter().zip(&gf).chain(lb.iter().zip(&gb)).filter(|(p, q)| p == q).count() as f64 / (2.0 * n);
        let f = &r.field;
        let (wu, hu) = (w as usize, h as usize);
        let (mf, xf) = diff(&f.fw, &cpu.fw, &cpu.occ_fw, wu, hu, 16);
        let (mb, xb) = diff(&f.bw, &cpu.bw, &cpu.occ_bw, wu, hu, 16);
        eprintln!(
            "fusion {w}x{h} (line term {}): labels agree {:.3} %, fw mean {mf:.4} max {xf:.4}, bw mean {mb:.4} max {xb:.4}, {:.1} ms",
            opts.lambda_line,
            agree * 100.0,
            r.ms
        );
        assert!(agree >= 0.995, "{w}x{h}: labels agree on {agree}");
        assert!(mf <= 0.05 && xf <= 0.5 && mb <= 0.05 && xb <= 0.5, "{w}x{h}: fw {mf} / {xf}, bw {mb} / {xb}");
        let again = flow::fuse::fuse(&g.ctx, &a, &b, &c, &opts).unwrap();
        assert_eq!(again.field, r.field, "bit stable");
    }
}

/// A missing kernel fuses on the CPU (the same field as `flow::fuse`).
#[test]
fn a_missing_fusion_kernel_falls_back_to_the_cpu() {
    use effectcraft_flow::fuse::FuseOpts;
    let Some((g, _)) = ready() else { return };
    let (a, b, c) = fusion_case(96, 64);
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_fuse_mode")));
    let r = flow::fuse::fuse(&g.ctx, &a, &b, &c, &FuseOpts::best());
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(None));
    let r = r.unwrap();
    assert_eq!(r.backend, Backend::Cpu);
    assert_eq!(r.field, effectcraft_flow::fuse(&a, &b, &c, &FuseOpts::best()).unwrap());
}

// ---------------------------------------------------------------- the line map

/// A cel of `w × h`: a gradient background, two outlined circles and an outlined box (strokes
/// `width` px, 4 × 4 supersampled), plus `noise` (amplitude in luma).
fn line_cel(w: u32, h: u32, width: f64, noise: f32) -> Image {
    let mut img = Image::new(w, h);
    let (fw, fh) = (f64::from(w), f64::from(h));
    let shapes = [(0.3 * fw, 0.45 * fh, 0.22 * fh), (0.72 * fw, 0.4 * fh, 0.3 * fh)];
    let bx = (0.08 * fw, 0.72 * fh, 0.5 * fw, 0.95 * fh);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for s in 0..16 {
                let px = f64::from(x) + (f64::from(s % 4) + 0.5) / 4.0;
                let py = f64::from(y) + (f64::from(s / 4) + 0.5) / 4.0;
                let mut c = [0.6 + 0.3 * (px / fw) as f32, 0.7, 0.8 - 0.2 * (py / fh) as f32];
                let dbox = {
                    let (dx, dy) = ((bx.0 - px).max(px - bx.2), (bx.1 - py).max(py - bx.3));
                    if dx <= 0.0 && dy <= 0.0 { dx.max(dy) } else { dx.max(0.0).hypot(dy.max(0.0)) }
                };
                let mut ds = vec![dbox];
                ds.extend(shapes.iter().map(|(cx, cy, r)| (px - cx).hypot(py - cy) - r));
                for (k, d) in ds.iter().enumerate() {
                    if *d < 0.0 {
                        c = [[0.9, 0.4, 0.3], [0.3, 0.5, 0.9], [0.95, 0.85, 0.5]][k];
                    }
                }
                if ds.iter().any(|d| d.abs() <= width / 2.0) {
                    c = [0.08, 0.06, 0.1];
                }
                for k in 0..3 {
                    acc[k] += c[k] / 16.0;
                }
            }
            let n = if noise > 0.0 { (effectcraft_raster::hash_noise(x, y, 1250) - 0.5) * 2.0 * noise } else { 0.0 };
            img.set(x, y, [acc[0] + n, acc[1] + n, acc[2] + n, 1.0]);
        }
    }
    img
}

/// The GPU line map equals the CPU's on ≥ 99.5 % of pixels (clean, noisy, odd
/// sizes; Vulkan and `WGPU_BACKEND=dx12`), its soft map matches where both say line, and it is
/// bit-stable.
#[test]
fn gpu_line_map_matches_the_cpu() {
    use effectcraft_flow::LineOpts;
    let Some((g, _)) = ready() else { return };
    let o = LineOpts::default();
    for (w, h, width, noise) in [(320, 180, 2.5, 0.0), (241, 157, 3.0, 0.0), (320, 180, 2.0, 0.02), (17, 9, 2.0, 0.0)] {
        let img = line_cel(w, h, width, noise);
        let cpu = effectcraft_flow::line_map(&img, &o);
        let (gpu, backend) = flow::line_map(g, &img, &o);
        assert_eq!(backend, Backend::Gpu);
        let n = (w * h) as usize;
        let agree = cpu.binary.iter().zip(&gpu.binary).filter(|(a, b)| a == b).count() as f64 / n as f64;
        let soft = cpu
            .soft
            .iter()
            .zip(&gpu.soft)
            .zip(cpu.binary.iter().zip(&gpu.binary))
            .filter(|(_, (a, b))| **a && **b)
            .map(|((a, b), _)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "line map {w}x{h} width {width} noise {noise}: binary agrees {:.3} % ({} CPU line pixels), soft max diff {soft:.5}",
            agree * 100.0,
            cpu.count()
        );
        assert!(agree >= 0.995, "{w}x{h}: binary agrees on {agree}");
        assert!(soft <= 1e-3, "{w}x{h}: soft differs by {soft}");
        assert_eq!(flow::line_map(g, &img, &o).0, gpu, "bit stable");
    }
}

/// A missing line kernel makes the CPU's map (exactly). a flow with
/// Tracking Prep's channels still runs on the GPU (its structure image is made on the CPU).
#[test]
fn a_missing_line_kernel_falls_back_to_the_cpu() {
    use effectcraft_flow::{LineOpts, Prep};
    let Some((g, _)) = ready() else { return };
    let img = line_cel(96, 64, 2.5, 0.0);
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_hyst")));
    let r = flow::line_map(g, &img, &LineOpts::default());
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(None));
    assert_eq!(r.1, Backend::Cpu);
    assert_eq!(r.0, effectcraft_flow::line_map(&img, &LineOpts::default()));
    let b = line_cel(96, 64, 2.5, 0.01);
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(Some("ofl_hyst")));
    for prep in [Prep::Edge, Prep::Lines] {
        assert_eq!(flow::estimate(g, &img, &b, &FlowOpts::prepped(prep)).unwrap().backend, Backend::Gpu, "{prep:?}");
    }
    pipes::test_hook::FORCE_MISSING.with(|m| m.set(None));
}

// ---------------------------------------------------------------- Tracking Prep's channels

/// `img` moved by whole pixels (edges repeated).
fn moved(img: &Image, dx: i64, dy: i64) -> Image {
    let mut m = Image::new(img.width, img.height);
    for y in 0..img.height {
        for x in 0..img.width {
            m.set(x, y, img.get(x as i64 - dx, y as i64 - dy));
        }
    }
    m
}

/// A two-channel structure image's pyramid (Tracking Prep ▸ Edge and Lines:
/// uploaded channel-planar, each kernel once per channel) matches the CPU's `Pyramid` per channel
/// within 1e-5, as the luma pyramid does.
#[test]
fn multi_channel_pyramid_matches_the_cpu() {
    use effectcraft_flow::Prep;
    let Some((g, p)) = ready() else { return };
    let img = line_cel(203, 117, 2.5, 0.0);
    for prep in [Prep::Edge, Prep::Lines] {
        let opts = FlowOpts::prepped(prep);
        let s = structure(&img, &opts.structure);
        assert_eq!(s.ch, 2, "{prep:?}");
        let cpu = Pyramid::build(&s, opts.dis.min_side, effectcraft_flow::pyramid::MAX_LEVELS);
        let mut gr = graph::Graph::default();
        let up = gr.upload(&flow::pyramid::planar(&s.data, s.ch));
        let sizes = flow::pyramid::sizes(s.w, s.h, opts.dis.min_side);
        let levels = flow::pyramid::build(&mut gr, up, &sizes, s.ch);
        let reads: Vec<graph::B> = levels.iter().flat_map(|l| [l.pack, l.pack2]).collect();
        let got = gr.execute(&g.ctx, &p, &reads).unwrap();
        assert!(cpu.levels.len() >= 2);
        for (l, lv) in cpu.levels.iter().enumerate() {
            let (pack, pack2) = (&got[2 * l], &got[2 * l + 1]);
            let (gxx, gxy) = lv.gx.gradients();
            let (_, gyy) = lv.gy.gradients();
            let mut worst = 0.0f32;
            for k in 0..lv.w() * lv.h() * s.ch {
                for (j, want) in [lv.img.data[k], lv.gx.data[k], lv.gy.data[k]].into_iter().enumerate() {
                    worst = worst.max((pack[3 * k + j] - want).abs());
                }
                for (j, want) in [gxx.data[k], gxy.data[k], gyy.data[k]].into_iter().enumerate() {
                    worst = worst.max((pack2[3 * k + j] - want).abs());
                }
            }
            assert!(worst <= 1e-5, "{prep:?} level {l}: {worst}");
        }
    }
}

/// Tracking Prep ▸ Edge and Lines (`FlowOpts::prepped`: two structure channels;
/// Lines with the edge-aware smoothness and the occlusion term) run on the GPU and agree with
/// `flow::estimate` within the tolerance (as `refined_flow_matches_the_cpu`): the texture
/// fixtures and a line cel moving 3 px right, 1 down (Vulkan and `WGPU_BACKEND=dx12`). The extra
/// channel is used (the field differs from the luma-only one), and two runs give the same bits.
#[test]
fn prepped_flow_matches_the_cpu() {
    use effectcraft_flow::Prep;
    let Some((g, _)) = ready() else { return };
    let cel = line_cel(256, 160, 2.0, 0.0);
    let mut cases = fixtures();
    cases.push(("line-cel", cel.clone(), moved(&cel, 3, 1)));
    for prep in [Prep::Edge, Prep::Lines] {
        // Edge with the plain rule it was written with (`plain_rule`).
        let opts = if prep == Prep::Edge { plain_rule(FlowOpts::prepped(prep)) } else { FlowOpts::prepped(prep) };
        for (name, a, b) in &cases {
            let cpu = effectcraft_flow::estimate(a, b, &opts).unwrap();
            let r = flow::estimate(g, a, b, &opts).unwrap();
            assert_eq!(r.backend, Backend::Gpu, "{prep:?} {name}");
            let f = &r.field;
            let (w, h) = (f.w, f.h);
            let (mf, xf) = diff(&f.fw, &cpu.fw, &cpu.occ_fw, w, h, 16);
            let (mb, xb) = diff(&f.bw, &cpu.bw, &cpu.occ_bw, w, h, 16);
            let n = (w * h) as f64;
            let conf: f64 =
                f.conf.iter().zip(&cpu.conf).chain(f.conf_bw.iter().zip(&cpu.conf_bw)).map(|(p, q)| f64::from((p - q).abs())).sum::<f64>() / (2.0 * n);
            let agree = f.occ_fw.iter().zip(&cpu.occ_fw).chain(f.occ_bw.iter().zip(&cpu.occ_bw)).filter(|(p, q)| p == q).count() as f64 / (2.0 * n);
            eprintln!(
                "prepped {prep:?} {name}: fw mean {mf:.4} max {xf:.4}, bw mean {mb:.4} max {xb:.4}, conf {conf:.5}, occ agree {:.3} %, {:.1} ms",
                agree * 100.0,
                r.stats.ms
            );
            assert!(mf <= 0.05 && xf <= 0.5 && mb <= 0.05 && xb <= 0.5, "{prep:?} {name}: fw {mf} / {xf}, bw {mb} / {xb}");
            assert!(conf <= 0.01, "{prep:?} {name}: confidence differs by {conf}");
            assert!(agree >= 0.995, "{prep:?} {name}: occlusion agrees on {agree}");
        }
        let (a, b) = (&cases[4].1, &cases[4].2);
        let one = flow::estimate(g, a, b, &opts).unwrap();
        assert_eq!(flow::estimate(g, a, b, &opts).unwrap().field, one.field, "{prep:?}: bit stable");
        let luma = FlowOpts { structure: effectcraft_flow::StructureOpts::default(), ..opts };
        assert_ne!(flow::estimate(g, a, b, &luma).unwrap().field.fw, one.field.fw, "{prep:?}: the extra channel is used");
    }
}

/// The app's estimator keys and computes Tracking Prep's Good fields on the GPU
/// (`backend_with` / `good_with` / `good_guided`), the same field as `flow::estimate`'s GPU run;
/// options the kernels don't take (a patch other than 8) stay on the CPU, exactly.
#[test]
fn the_estimator_runs_prepped_options_on_the_gpu() {
    use effectcraft_effects::flow_lib::{Backend as LibBackend, Estimator};
    use effectcraft_flow::{Guides, Prep, StructureOpts};
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let a = line_cel(160, 96, 2.0, 0.0);
    let b = moved(&a, 2, 1);
    for prep in [Prep::Edge, Prep::Lines] {
        let opts = FlowOpts::prepped(prep);
        assert_eq!(est.backend_with(&opts), LibBackend::Gpu, "{prep:?}");
        assert_eq!(est.backend_guided(&opts), LibBackend::Gpu, "{prep:?}");
        let (f, bk) = est.good_with(&a, &b, &opts, None).unwrap();
        assert_eq!(bk, LibBackend::Gpu, "{prep:?}");
        assert_eq!(f, flow::estimate(g, &a, &b, &opts).unwrap().field, "{prep:?}: the estimator's field");
        let seed = est.seed_with(&a, &b, &opts).unwrap();
        assert_eq!(seed.structure, opts.structure);
        assert_eq!(est.good_with(&a, &b, &opts, Some(seed)).unwrap().0, f, "{prep:?}: a seed made ahead");
        assert_eq!(est.good_guided(&a, &b, &opts, None, &Guides::default()).unwrap(), (f, LibBackend::Gpu), "{prep:?}: no guides");
    }
    let four = FlowOpts { structure: StructureOpts { gradient: 1.0, lines: 0.3, segments: 0.2, ..StructureOpts::default() }, ..FlowOpts::good() };
    assert_eq!(four.structure.channels(), 4, "four channels are taken");
    assert_eq!(est.backend_with(&four), LibBackend::Gpu);
    // Segment anchors run on the GPU too (`anchored_flow_matches_the_cpu`).
    let anchored = FlowOpts::anchored();
    assert_eq!(est.backend_with(&anchored), LibBackend::Gpu);
    assert_eq!(flow::backend_for(&g.ctx, &anchored), Backend::Gpu);
    let mut odd = FlowOpts::good();
    odd.dis.patch = 6;
    assert_eq!(est.backend_with(&odd), LibBackend::Cpu, "a patch other than 8 stays on the CPU");
    assert_eq!(est.good_with(&a, &b, &odd, None).unwrap(), (effectcraft_flow::estimate(&a, &b, &odd).unwrap(), LibBackend::Cpu));
}

/// The GPU line map's cost at 1080p (timing only:
/// `cargo test -p effectcraft-gpu --profile gate -- --ignored gpu_line_map_1080p --nocapture`).
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn gpu_line_map_1080p_timing() {
    let Some((g, _)) = ready() else { return };
    let img = line_cel(1920, 1080, 3.0, 0.0);
    let o = effectcraft_flow::LineOpts::default();
    let _ = flow::line_map(g, &img, &o);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        let (_, b) = flow::line_map(g, &img, &o);
        assert_eq!(b, Backend::Gpu);
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    eprintln!("gpu line map 1080p: {best:.1} ms (upload, kernels, readback)");
}

// ---------------------------------------------------------------- line layer, palette snap

/// Rings (dark 3 px outlines, a lighter inside) at `c`.
fn rings(w: u32, h: u32, c: [f64; 2]) -> Image {
    grey(w, h, |x, y| {
        let d1 = ((x - c[0]).hypot(y - c[1]) - 24.0).abs();
        let d2 = ((x - c[0] - 50.0).hypot(y - c[1] + 4.0) - 14.0).abs();
        if d1 < 1.5 || d2 < 1.5 {
            0.05
        } else if (x - c[0]).hypot(y - c[1]) < 24.0 {
            0.8
        } else {
            0.95
        }
    })
}

/// Two flat colours split at `x0`, a dark outline on the split.
fn split(w: u32, h: u32, x0: f64) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let px = f64::from(x) + 0.5;
            let c = if (px - x0).abs() < 1.0 {
                [0.05, 0.05, 0.05]
            } else if px < x0 {
                [200.0 / 255.0, 40.0 / 255.0, 30.0 / 255.0]
            } else {
                [90.0 / 255.0, 150.0 / 255.0, 230.0 / 255.0]
            };
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// Cel Synth with Line Layer and Palette Snap on the GPU against the CPU (`cel_synth` with the
/// same options): every channel within 1/255 at several t (the line side near the middle picked
/// by confidence; and a stretched case at a looser count, see there), and two runs
/// give the same bits.
#[test]
fn gpu_line_layer_and_palette_match_the_cpu() {
    use effectcraft_flow::SynthOpts;
    use flow::synth::Look;
    let Some((g, _)) = ready() else { return };
    let (w, h) = (180u32, 100u32);
    // Rings moved 12 px with a field that says 6; flat colours split 4 px apart with a field
    // that says 2 (mush between), confidences lower on B's side.
    let mut f1 = uniform(w as usize, h as usize, [6.0, 0.0]);
    f1.conf_bw.fill(0.6);
    let mut f2 = uniform(w as usize, h as usize, [2.0, 0.0]);
    f2.conf.fill(0.7);
    // The rings stretched 2× about the big ring's centre (both ways): links far
    // longer than a pixel.
    let mut f3 = FlowField::zero(w as usize, h as usize);
    for i in 0..(w * h) as usize {
        let (x, y) = ((i % w as usize) as f32 + 0.5 - 50.0, (i / w as usize) as f32 + 0.5 - 50.0);
        f3.fw[i] = [x, y];
        f3.bw[i] = [-0.5 * x, -0.5 * y];
    }
    let cases = [
        ("rings", rings(w, h, [50.0, 50.0]), rings(w, h, [62.0, 50.0]), f1),
        ("split", split(w, h, 80.0), split(w, h, 84.0), f2),
        ("stretch", rings(w, h, [50.0, 50.0]), rings(w, h, [50.0, 50.0]), f3),
    ];
    for (name, a, b, f) in &cases {
        for look in [Look { line_layer: true, palette_snap: 6.0 }, Look { line_layer: true, palette_snap: 0.0 }, Look { line_layer: false, palette_snap: 20.0 }]
        {
            for t in [0.3f32, 0.45, 0.55, 0.8] {
                let gpu = flow::synth::synthesize_look(&g.ctx, a, b, f, t, Mode::CelSynth, 0.0, look, None).unwrap();
                let opts = SynthOpts::scaled(0.0, 1.0).with_cel(look.line_layer, look.palette_snap);
                let cpu = effectcraft_flow::cel_synth(a, b, f, t, &opts);
                let e = worst(&gpu, &cpu);
                if *name == "stretch" {
                    // Links far longer than a pixel: where f32 rounding hands a pixel to another
                    // covering point (equal coverage at the clamp's edge), it takes that point's
                    // vector, far off its neighbour's under a stretch. Measured: up to 29 of
                    // 18 000 pixels, worst 0.37.
                    let off = gpu.data.iter().zip(&cpu.data).filter(|(p, q)| (0..4).any(|k| (p[k] - q[k]).abs() > 1.0 / 255.0)).count();
                    assert!(off * 400 <= (w * h) as usize, "{name} {look:?} t {t}: {off} pixels off, worst {e}");
                } else {
                    assert!(e <= 1.0 / 255.0, "{name} {look:?} t {t}: {e}");
                }
                assert_eq!(gpu, flow::synth::synthesize_look(&g.ctx, a, b, f, t, Mode::CelSynth, 0.0, look, None).unwrap(), "{name}: bit stable");
            }
        }
        // Off: the plain synthesis.
        assert_eq!(
            flow::synth::synthesize_look(&g.ctx, a, b, f, 0.5, Mode::CelSynth, 0.35, Look::off(), None).unwrap(),
            flow::synth::synthesize(&g.ctx, a, b, f, 0.5, Mode::CelSynth, 0.35).unwrap()
        );
    }
}

/// Line Layer + Palette Snap on the device against the CPU where the snap's
/// thresholds decide: flat colour fields split without an outline (moved 4 px, the field says 2,
/// so the boundary mushes), a soft gradient, a 2 px outline, and per-pixel grain sized so the
/// 5 × 5 variance sits on the flatness gate; odd sizes (1 × 1, one row, sizes off the 16 px
/// groups and 32 px tiles). No error, the output's size, and at most 1 pixel in 2000 more than
/// 1/255 apart (a threshold decided the other way by f32 rounding). with the gate
/// by the drawings' palette the snap reaches the mush next to the boundary: ΔE 6 and 12 differ
/// (the gate snapped 526 pixels over the fixture, the same at both).
#[test]
fn gpu_cel_look_matches_the_cpu_at_its_thresholds() {
    use effectcraft_flow::SynthOpts;
    use flow::synth::Look;
    let Some((g, _)) = ready() else { return };
    let grain = |x: i64, y: i64| {
        let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        v ^= v >> 29;
        v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v ^= v >> 32;
        (v % 1024) as f32 / 1023.0 - 0.5
    };
    let scene = move |w: u32, h: u32, dx: f64, amp: f32| {
        let mut img = Image::new(w, h);
        let (fw, fh) = (f64::from(w), f64::from(h));
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (f64::from(x) + 0.5 - dx, f64::from(y) + 0.5);
                let c: [f32; 3] = if py > 0.75 * fh {
                    let v = (0.3 + 0.4 * px / fw) as f32;
                    [v, v * 0.9, v * 0.8]
                } else if (px - 0.7 * fw).abs() < 1.0 {
                    [0.06, 0.05, 0.08]
                } else if px < 0.4 * fw {
                    [200.0 / 255.0, 40.0 / 255.0, 30.0 / 255.0]
                } else {
                    [90.0 / 255.0, 150.0 / 255.0, 230.0 / 255.0]
                };
                let n = amp * grain(x as i64 - dx as i64, i64::from(y));
                img.set(x, y, [c[0] + n, c[1] + n, c[2] + n, 1.0]);
            }
        }
        img
    };
    let mut snapped = [0usize; 2];
    let mut tol_differs = 0usize;
    // Grain amplitudes (8-bit levels, peak to peak): none, under the gate, on it (uniform ±4.2
    // levels: variance ≈ 6), over it.
    for (w, h) in [(1u32, 1u32), (7, 1), (33, 17), (161, 97), (320, 180)] {
        for amp in [0.0f32, 4.0, 8.5, 12.0] {
            let (a, b) = (scene(w, h, 0.0, amp / 255.0), scene(w, h, 4.0, amp / 255.0));
            let f = uniform(w as usize, h as usize, [2.0, 0.0]);
            let mut outs = vec![];
            for (k, tol) in [6.0f32, 12.0].into_iter().enumerate() {
                let look = Look { line_layer: true, palette_snap: tol };
                let opts = SynthOpts::scaled(0.0, 1.0).with_cel(true, tol);
                for t in [0.3f32, 0.5, 0.7] {
                    let gpu = flow::synth::synthesize_look(&g.ctx, &a, &b, &f, t, Mode::CelSynth, 0.0, look, None).unwrap();
                    let cpu = effectcraft_flow::cel_synth(&a, &b, &f, t, &opts);
                    assert_eq!((gpu.width, gpu.height), (w, h));
                    let plain = effectcraft_flow::cel_synth(&a, &b, &f, t, &SynthOpts::scaled(0.0, 1.0).with_cel(true, 0.0));
                    snapped[k] += cpu.data.iter().zip(&plain.data).filter(|(p, q)| p != q).count();
                    outs.push(cpu.clone());
                    let off = gpu.data.iter().zip(&cpu.data).filter(|(p, q)| (0..4).any(|k| (p[k] - q[k]).abs() > 1.0 / 255.0)).count();
                    eprintln!("{w}x{h} grain {amp} tol {tol} t {t}: {off} of {} off, worst {}", w * h, worst(&gpu, &cpu));
                    assert!(off * 2000 <= (w * h) as usize, "{w}x{h} grain {amp} tol {tol} t {t}: {off} pixels off");
                }
            }
            // The same t's at ΔE 6 and 12.
            let half = outs.len() / 2;
            tol_differs += (0..half).map(|j| outs[j].data.iter().zip(&outs[half + j].data).filter(|(p, q)| p != q).count()).sum::<usize>();
        }
    }
    eprintln!("snapped on the CPU: ΔE 6 {} px, ΔE 12 {} px; outputs differ between them in {tol_differs} px", snapped[0], snapped[1]);
    assert!(snapped[0] > 200, "the fixture exercises the snap ({snapped:?} pixels)");
    assert!(tol_differs > 0, "ΔE 6 and 12 give different output");
}

/// What Line Layer + Palette Snap cost per frame of a 1080p pair on the device
/// (the package's budget: ≤ 6 ms), and the CPU preparation per pair. `--ignored`, timing only.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn cel_look_timing_at_1080p() {
    use flow::synth::Look;
    let Some((g, _)) = ready() else { return };
    let a = line_cel(1920, 1080, 2.5, 0.0);
    let b = {
        let mut m = Image::new(a.width, a.height);
        for y in 0..a.height {
            for x in 0..a.width {
                m.set(x, y, a.get(x as i64 - 7, y as i64 - 2));
            }
        }
        m
    };
    let r = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    let pair = synth::upload_pair(&g.ctx, &a, &b, &r.field).unwrap();
    let p = synth::synth_pipes(&g.ctx).unwrap();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let (pa, pb) = (effectcraft_flow::drawing_prep(&a), effectcraft_flow::drawing_prep(&b));
    let prep = ms(t);
    let look = Look { line_layer: true, palette_snap: 6.0 };
    let src = synth::CelSrc { preps: Some((&pa, &pb)), imgs: None, field: &r.field };
    let t = std::time::Instant::now();
    drop(synth::run_look(&g.ctx, &p, &pair.0, 0.5, Mode::CelSynth, 0.35, look, Some(&src)).unwrap());
    let _ = g.ctx.poll_readbacks(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
    let first = ms(t);
    let time = |l: Look| {
        let mut v = vec![];
        for k in 0..7 {
            let t = std::time::Instant::now();
            let out = synth::run_look(&g.ctx, &p, &pair.0, 0.1 + 0.12 * k as f32, Mode::CelSynth, 0.35, l, Some(&src)).unwrap();
            let _ = g.ctx.poll_readbacks(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
            v.push(ms(t));
            drop(out);
        }
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (off, on) = (time(Look::off()), time(look));
    let (lines, pal) = (time(Look { line_layer: true, palette_snap: 0.0 }), time(Look { line_layer: false, palette_snap: 6.0 }));
    eprintln!(
        "1080p ({}): Cel Synth frame {off:.2} ms; with Line Layer + Palette Snap {on:.2} ms (+{:.2}; line layer alone +{:.2}, palette alone +{:.2}); CPU preparation of both drawings {prep:.1} ms, first frame (upload) {first:.1} ms",
        g.ctx.name,
        on - off,
        lines - off,
        pal - off
    );
}

/// The warp detector's fold / shear test (`ofl_jac`) and Auto Rigidity's
/// feathered replacement (`ofl_rigid`) against the CPU (`flow::warp_detect`, `flow::rigidity`):
/// the flags agree but for at most 1 in 1000 pixels (f32 near-ties), the field within 1e-3 px.
#[test]
fn gpu_warp_kernels_match_the_cpu() {
    use effectcraft_flow::rigidity::{Homography, feathered, replace};
    use effectcraft_flow::warp_detect::{fold_shear, interior_mask, jacobian};
    let Some(g) = gpu() else { return };
    let (w, h) = (197usize, 131usize);
    let n = w * h;
    // A smooth field with a fold (columns 60-80 run backwards) and a strong shear band.
    let fw: Vec<[f32; 2]> = (0..n)
        .map(|i| {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let fold = if (60.0..80.0).contains(&x) {
                -2.0 * (x - 60.0)
            } else if x >= 80.0 {
                -40.0
            } else {
                0.0
            };
            let shear = if (100.0..120.0).contains(&y) { 4.0 * (y - 100.0) } else { 0.0 };
            [(fold + shear + 3.0 * (texture(x, y) as f64 - 0.5)) as f32, (2.0 * (texture(y, x) as f64 - 0.5)) as f32]
        })
        .collect();
    // Segments: 16 × 16 blocks with one-pixel line rows and columns between them.
    let labels: Vec<u32> =
        (0..n).map(|i| if i % w % 16 == 0 || i / w % 16 == 0 { effectcraft_flow::LINE } else { ((i % w / 16) + 20 * (i / w / 16)) as u32 }).collect();
    let interior = interior_mask(&labels, w, h);
    let (gf, gs) = flow::warp::fold_shear(&g.ctx, &fw, &interior, w, h, 3.0).unwrap();
    let cpu: Vec<(bool, bool)> = (0..n).map(|i| if interior[i] { fold_shear(jacobian(&fw, w, h, i % w, i / w), 3.0) } else { (false, false) }).collect();
    let off = (0..n).filter(|i| (gf[*i], gs[*i]) != cpu[*i]).count();
    let folds = cpu.iter().filter(|c| c.0).count();
    let shears = cpu.iter().filter(|c| c.1).count();
    eprintln!("ofl_jac: {off} of {n} pixels differ ({folds} folds, {shears} shears on the CPU)");
    assert!(folds > 500 && shears > 500, "the fixture folds and shears");
    assert!(off * 1000 <= n, "{off} of {n}");
    // The replacement: two segments' blocks replaced (a similarity, an affine), feathered over the
    // lines around them.
    let owner: Vec<u32> = labels
        .iter()
        .map(|l| {
            if *l == 21 {
                0
            } else if *l == 42 {
                1
            } else {
                u32::MAX
            }
        })
        .collect();
    let wts = feathered(&owner, &labels, &[0, 1], w, h, 3.0);
    let (c, s) = (12f64.to_radians().cos() * 1.05, 12f64.to_radians().sin() * 1.05);
    let models = [Some(Homography([[c, -s, 30.0], [s, c, -12.0], [0.0, 0.0, 1.0]])), Some(Homography([[1.1, 0.2, -5.0], [-0.1, 0.9, 7.0], [0.0, 0.0, 1.0]]))];
    let gpu_v = flow::warp::replace(&g.ctx, &fw, w, h, &wts, &models).unwrap();
    let cpu_v = replace(&fw, w, &wts, &models);
    let changed = (0..n).filter(|i| cpu_v[*i] != fw[*i]).count();
    let worst = (0..n).map(|i| (gpu_v[i][0] - cpu_v[i][0]).abs().max((gpu_v[i][1] - cpu_v[i][1]).abs())).fold(0.0f32, f32::max);
    eprintln!("ofl_rigid: {changed} pixels replaced, worst |GPU − CPU| {worst:e} px");
    assert!(changed > 400 && worst <= 1e-3, "{changed} replaced, worst {worst}");
}

/// A dropped context's pipelines and resident pairs leave the static caches with it
/// (`1850-followups` 10 / 12): they pruned dead entries only on their next lookup and meanwhile
/// held the dropped device and a pair's video memory.
#[test]
fn a_dropped_context_leaves_the_static_caches() {
    let Some(_) = ready() else { return };
    let Some(own) = crate::Gpu::headless() else { return };
    let id = std::sync::Arc::downgrade(&own.ctx.display_free);
    let p = synth::synth_pipes(&own.ctx).unwrap();
    let f: Vec<Image> = (0..2).map(|k| tint(&pan(64, 48, k as f64), 1)).collect();
    let field = std::sync::Arc::new(flow::estimate(&own, &f[0], &f[1], &FlowOpts::good()).unwrap().field);
    let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = field.clone();
    let pair = synth::resident(&own.ctx, &p, &f[0], &f[1], &field, &owner).unwrap();
    assert!(crate::fx_sig::atomics::cached_for(&id) >= 2, "the estimate's and the synthesis's pipelines");
    assert_eq!(synth::resident_for(&id), 1);
    drop((pair, p));
    drop(own);
    assert_eq!(id.strong_count(), 0, "the context is gone");
    assert_eq!(crate::fx_sig::atomics::cached_for(&id), 0, "no pipelines of it kept");
    assert_eq!(synth::resident_for(&id), 0, "no resident pair of it kept (its field still lives)");
    drop(owner);
}

/// The estimator reports what it keeps on the device (the Hardware Allowance
/// counts it as the editor's video memory while held), and nothing of its own after a release.
#[test]
fn the_estimator_reports_its_kept_buffers() {
    use effectcraft_effects::flow_lib::Estimator;
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let (_, fa, fb) = fixtures().swap_remove(0);
    let _ = est.good(&fa, &fb).unwrap();
    assert!(est.resident_bytes() > 0, "a pair keeps its buffers");
    assert_eq!(est.held_bytes(), est.resident_bytes() + synth::resident_bytes(&g.ctx));
    est.release();
    assert_eq!(est.held_bytes(), synth::resident_bytes(&g.ctx), "released: only the compositor's resident pairs");
}

/// The Hardware Allowance reads the kept buffers on the UI thread
/// (`hardware::apply`: every memory tick and settings change): while a pair holds them (Analyze
/// Motion, a Fill frames render) the reading returns at once with the last pair's figure instead
/// of waiting for the pair.
#[test]
fn the_kept_buffers_figure_does_not_wait_for_a_running_pair() {
    use effectcraft_effects::flow_lib::Estimator;
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let f: Vec<Image> = (0..2).map(|k| pan(320, 180, k as f64)).collect();
    est.estimate(&f[0], &f[1], None, false).unwrap();
    let kept = est.resident_bytes();
    assert!(kept > 0);
    let read = std::thread::scope(|s| {
        let busy = est.hold();
        let (tx, rx) = std::sync::mpsc::channel();
        let est = &est;
        let t = s.spawn(move || {
            let _ = tx.send(est.held_bytes());
        });
        let r = rx.recv_timeout(std::time::Duration::from_secs(2)).ok();
        drop(busy);
        let _ = t.join();
        r
    });
    assert_eq!(read, Some(kept + synth::resident_bytes(&g.ctx)), "the reading waited for the running pair (None) or lost the figure");
}

/// `ofl_vblur` against the CPU's vector blur (`flow::vblur`): a moving cel
/// over a panning, partly occluded background, a reversed and a capped shutter, within 1/255 on
/// every channel; a motion of another size is scaled to the frame as the CPU scales it. The app's
/// estimator answers the same pixels.
#[test]
fn gpu_vblur_matches_the_cpu() {
    use effectcraft_flow::vblur::{Motion, VblurOpts};
    let Some(g) = gpu() else { return };
    let (w, h) = (211usize, 133usize);
    let n = w * h;
    let mut img = Image::new(w as u32, h as u32);
    let mut m = Motion::zero(w, h);
    for i in 0..n {
        let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
        let cel = (70.0..130.0).contains(&x) && (40.0..90.0).contains(&y);
        let t = texture(x, y);
        // Premultiplied, a translucent stripe.
        let a = if (100.0..104.0).contains(&y) { 0.5 } else { 1.0 };
        img.data[i] = if cel { [0.9, 0.3, 0.2, 1.0] } else { [t * a, t * 0.6 * a, (1.0 - t) * a, a] };
        m.v[i] = if cel { [17.5, -6.25] } else { [(-4.0 + 3.0 * (y / h as f64)) as f32, 1.5] };
        m.occ[i] = (i / 11) % 9 == 0;
    }
    let cases = [VblurOpts::default(), VblurOpts { shutter: 300.0, phase: 0.0, max_samples: 64 }, VblurOpts { shutter: 180.0, phase: -270.0, max_samples: 3 }];
    for o in cases {
        let cpu = effectcraft_flow::vblur(&img, &m, &o);
        let got = flow::vblur::vblur(&g.ctx, &img, &m, &o).unwrap();
        let worst = cpu.data.iter().zip(&got.data).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, f32::max);
        eprintln!("ofl_vblur {o:?}: worst |GPU − CPU| {worst:e}");
        assert!(worst <= 1.0 / 255.0, "{o:?}: {worst}");
        assert_ne!(cpu, img, "{o:?} blurs");
    }
    let half = m.scaled_to(w / 2, h / 2);
    let cpu = effectcraft_flow::vblur(&img, &half, &VblurOpts::default());
    let got = flow::vblur::vblur(&g.ctx, &img, &half, &VblurOpts::default()).unwrap();
    assert!(cpu.data.iter().zip(&got.data).all(|(a, b)| (0..4).all(|c| (a[c] - b[c]).abs() <= 1.0 / 255.0)));
    // Still motion and a closed shutter dispatch nothing.
    assert_eq!(flow::vblur::vblur(&g.ctx, &img, &Motion::zero(w, h), &VblurOpts::default()).unwrap(), img);
    assert_eq!(flow::vblur::vblur(&g.ctx, &img, &m, &VblurOpts { shutter: 0.0, ..VblurOpts::default() }).unwrap(), img);
    let est = flow::GpuEstimator::new(g);
    let via = effectcraft_effects::flow_lib::Estimator::vblur(&est, &img, &m, &VblurOpts::default());
    let cpu = effectcraft_flow::vblur(&img, &m, &VblurOpts::default());
    assert!(cpu.data.iter().zip(&via.data).all(|(a, b)| (0..4).all(|c| (a[c] - b[c]).abs() <= 1.0 / 255.0)));
}

// ---------------------------------------------------------------- segment anchors

/// A cel of two outlined ellipses on a flat ground, the first at `d0` from its place, the second
/// at `d1` (large jumps between two drawings).
fn jump_cel(w: u32, h: u32, d0: [f64; 2], d1: [f64; 2]) -> Image {
    let mut img = Image::new(w, h);
    let (fw, fh) = (f64::from(w), f64::from(h));
    let shapes = [
        ((0.3 * fw + d0[0], 0.45 * fh + d0[1]), (0.14 * fw, 0.2 * fh), [0.85, 0.3, 0.25]),
        ((0.7 * fw + d1[0], 0.55 * fh + d1[1]), (0.1 * fw, 0.16 * fh), [0.25, 0.4, 0.9]),
    ];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for s in 0..16 {
                let px = f64::from(x) + (f64::from(s % 4) + 0.5) / 4.0;
                let py = f64::from(y) + (f64::from(s / 4) + 0.5) / 4.0;
                let mut c = [0.92f32, 0.86, 0.62];
                for ((cx, cy), (rx, ry), col) in shapes {
                    let r = ((px - cx) / rx).hypot((py - cy) / ry);
                    if r < 1.0 {
                        c = col;
                    }
                    if (r - 1.0).abs() * rx.min(ry) <= 1.2 {
                        c = [0.07, 0.06, 0.09];
                    }
                }
                for k in 0..3 {
                    acc[k] += c[k] / 16.0;
                }
            }
            img.set(x, y, [acc[0], acc[1], acc[2], 1.0]);
        }
    }
    img
}

/// The share of the well-posed pixels ([`diff`]'s max set) where `a` is more than
/// 0.5 px from `b`: with the hint, a segment's outline where its patches see both motions is a
/// near-tie between starts (f32 here, f64 on the CPU), so a few patches there decide otherwise.
fn far(a: &[[f32; 2]], b: &[[f32; 2]], occluded: &[bool], w: usize, h: usize, border: usize) -> f64 {
    let (mut over, mut n) = (0usize, 0usize);
    for y in border..h - border {
        for x in border..w - border {
            let i = y * w + x;
            let (p, q) = (a[i], b[i]);
            let (tx, ty) = (x as f32 + 0.5 + q[0], y as f32 + 0.5 + q[1]);
            if occluded[i] || !(8.0..w as f32 - 8.0).contains(&tx) || !(8.0..h as f32 - 8.0).contains(&ty) {
                continue;
            }
            n += 1;
            over += usize::from(f64::from(p[0] - q[0]).hypot(f64::from(p[1] - q[1])) > 0.5);
        }
    }
    over as f64 / n.max(1) as f64
}

/// [`far`]'s bound: 0.1 % for luma, 2 % with Lines' second channel. The starts'
/// choice is a near-tie wherever two candidates both land on flat or softly blurred paint (errors
/// ≈ 0): a ±1e-6 change to B moves 5.7 % of the CPU's own hinted Lines field by over 0.5 px
/// (2.6 % for luma), so f32 against f64 flips a few patches: Lines 0.27 % on Vulkan, 1.3 % on
/// Direct3D 12 (FXC's arithmetic); luma 0.008 % on both (measured 2026-10-30).
fn far_tol(opts: &FlowOpts) -> f64 {
    if opts.structure.channels() > 1 { 0.02 } else { 0.001 }
}

/// DIS with the segment anchors' hint on the GPU (`ofl_hint_start` on the
/// coarsest level, the third start and the textureless answer in `ofl_dis_patch`) against
/// `flow::dis::coarse_to_fine_hinted` on a pair with large jumps: mean within the DIS tolerance
/// and few well-posed pixels over 0.5 px ([`far`], [`far_tol`]; luma and Lines; Vulkan and `WGPU_BACKEND=dx12`),
/// and the hint is used (the field differs from unhinted DIS).
#[test]
fn hinted_dis_matches_the_cpu() {
    // And Edge's gradient channel (every Tracking Prep with the hint),
    // using `plain_rule` for anchored luma/Edge as `anchored_flow_matches_the_cpu` does.
    for opts in [
        plain_rule(FlowOpts::anchored()),
        plain_rule(FlowOpts::prepped(effectcraft_flow::Prep::EdgeAnchored)),
        FlowOpts::prepped(effectcraft_flow::Prep::LinesAnchored),
    ] {
        hinted_dis_case(opts);
    }
}
fn hinted_dis_case(opts: FlowOpts) {
    use effectcraft_flow::dis::{Hint, coarse_to_fine_hinted};
    let Some((g, p)) = ready() else { return };
    let a = jump_cel(320, 200, [0.0, 0.0], [0.0, 0.0]);
    let b = jump_cel(320, 200, [44.0, 9.0], [-30.0, 6.0]);
    let (sa, sb) = (structure(&a, &opts.structure), structure(&b, &opts.structure));
    let weights = opts.structure.weights();
    let (pa, pb) = (Pyramid::build(&sa, opts.dis.min_side, 10), Pyramid::build(&sb, opts.dis.min_side, 10));
    let seed = global_motion(&sa, &sb);
    let an = effectcraft_flow::segment_anchors(&a, &b, seed.as_ref(), &opts.matching).field;
    assert!(an.conf.iter().any(|c| *c >= effectcraft_flow::estimate::ANCHOR_MIN_CONF), "the pair has confident anchors");
    let hint = Hint { v: &an.fw, conf: &an.conf, w: an.w, h: an.h, min_conf: effectcraft_flow::estimate::ANCHOR_MIN_CONF };
    let cpu = coarse_to_fine_hinted(
        &pa,
        &pb,
        &opts.dis,
        &weights,
        seed.as_ref(),
        Some(&hint),
        &|_: usize, _: &effectcraft_flow::Level, _: &effectcraft_flow::Level, _: &mut Vec<[f32; 2]>| {},
    );
    let plain = coarse_to_fine_hinted(
        &pa,
        &pb,
        &opts.dis,
        &weights,
        seed.as_ref(),
        None,
        &|_: usize, _: &effectcraft_flow::Level, _: &effectcraft_flow::Level, _: &mut Vec<[f32; 2]>| {},
    );
    let well = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
    let (gr, reads, (w, h), _) = flow::graph_with(&a, &b, &opts, false);
    let got = gr.execute(&g.ctx, &p, &reads[..1]).unwrap();
    let fw: Vec<[f32; 2]> = got[0].as_chunks::<2>().0.to_vec();
    let (mean, max) = diff(&fw, &cpu, &well.occ_fw, w, h, 16);
    let (moved, _) = diff(&cpu, &plain, &well.occ_fw, w, h, 16);
    let off = far(&fw, &cpu, &well.occ_fw, w, h, 16);
    eprintln!("hinted dis: mean {mean:.4} max {max:.4}, {:.3} % over 0.5 px (the hint moves the CPU's field by {moved:.3} px on average)", off * 100.0);
    assert!(mean <= 0.05 && off <= far_tol(&opts), "mean {mean}, {off} over 0.5 px");
    assert!(moved > 0.01, "the hint is used: {moved}");
}

/// The anchored Good field (`FlowOpts::anchored`, Segment Anchors) on the GPU against
/// `flow::estimate`'s (means within the tolerance, [`far_tol`] over 0.5 px; luma and Lines); the app's estimator runs it on the GPU with the
/// anchor field made ahead (`good_anchored`, the same field as made inside) and keys it so.
#[test]
fn anchored_flow_matches_the_cpu() {
    use effectcraft_effects::flow_lib::{Backend as LibBackend, Estimator};
    let Some((g, _)) = ready() else { return };
    let a = jump_cel(320, 200, [0.0, 0.0], [0.0, 0.0]);
    let b = jump_cel(320, 200, [44.0, 9.0], [-30.0, 6.0]);
    // Luma with the plain rule it was written with (`plain_rule`).
    // Edge too (with the plain rule, as `prepped_flow_matches_the_cpu`).
    for opts in [
        plain_rule(FlowOpts::anchored()),
        plain_rule(FlowOpts::prepped(effectcraft_flow::Prep::EdgeAnchored)),
        FlowOpts::prepped(effectcraft_flow::Prep::LinesAnchored),
    ] {
        let cpu = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
        let r = flow::estimate(g, &a, &b, &opts).unwrap();
        assert_eq!(r.backend, Backend::Gpu);
        let f = &r.field;
        let (mf, xf) = diff(&f.fw, &cpu.fw, &cpu.occ_fw, f.w, f.h, 16);
        let (mb, xb) = diff(&f.bw, &cpu.bw, &cpu.occ_bw, f.w, f.h, 16);
        let (of, ob) = (far(&f.fw, &cpu.fw, &cpu.occ_fw, f.w, f.h, 16), far(&f.bw, &cpu.bw, &cpu.occ_bw, f.w, f.h, 16));
        eprintln!(
            "anchored ({} ch): fw mean {mf:.4} max {xf:.4} ({:.3} % over 0.5 px), bw mean {mb:.4} max {xb:.4} ({:.3} %)",
            opts.structure.channels(),
            of * 100.0,
            ob * 100.0
        );
        let tol = far_tol(&opts);
        assert!(mf <= 0.05 && mb <= 0.05 && of <= tol && ob <= tol, "fw {mf} / {of}, bw {mb} / {ob}");
        let est = flow::GpuEstimator::new(g);
        assert_eq!(est.backend_with(&opts), LibBackend::Gpu);
        let seed = effectcraft_flow::seed(&a, &b, &opts);
        let an = effectcraft_flow::segment_anchors(&a, &b, seed.motion.as_ref(), &opts.matching).field;
        let (x, bk) = est.good_anchored(&a, &b, &opts, Some(seed), Some(&an), &effectcraft_flow::Guides::default()).unwrap();
        assert_eq!(bk, LibBackend::Gpu);
        assert_eq!(x, r.field, "the anchors made ahead are the ones made inside");
    }
    let plain = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap();
    assert_ne!(plain.field.fw, flow::estimate(g, &a, &b, &FlowOpts::anchored()).unwrap().field.fw, "the anchors change the field");
}

// ---------------------------------------------------------------- live action

/// Flow Retime's live-action options on the GPU agree with `flow::estimate` within
/// the tolerance on every fixture (Vulkan and `WGPU_BACKEND=dx12`): Quality ▸ Draft's coarse
/// DIS (`FlowOpts::draft`: patches every 6 px, half resolution, a short refinement), Tracking Prep
/// ▸ Contrast (the structure image made on the CPU) and Motion Sensitivity both ways (the
/// refinement's α and DIS's background lead in `ofl_dis_patch`'s f[2].w).
#[test]
fn live_action_options_match_the_cpu() {
    use effectcraft_flow::Prep;
    let Some((g, _)) = ready() else { return };
    let cases = [
        ("draft", FlowOpts::draft(Prep::None)),
        ("contrast", FlowOpts::prepped(Prep::Contrast)),
        ("sensitive", FlowOpts::prepped(Prep::None.with_sensitivity(40))),
        ("steady", FlowOpts::prepped(Prep::None.with_sensitivity(-40))),
    ];
    for (what, opts) in cases {
        assert_eq!(flow::backend_for(&g.ctx, &opts), Backend::Gpu, "{what}");
        for (name, a, b) in fixtures() {
            let cpu = effectcraft_flow::estimate(&a, &b, &opts).unwrap();
            let r = flow::estimate(g, &a, &b, &opts).unwrap();
            assert_eq!(r.backend, Backend::Gpu, "{what} {name}");
            let f = &r.field;
            let (w, h) = (f.w, f.h);
            // Filter with Sundaram's plain occlusion mask (same rationale as `refined_flow_matches_the_cpu`).
            let (sa, sb) = effectcraft_flow::structure_pair(&a, &b, &opts.structure);
            let mut plain = cpu.clone();
            effectcraft_flow::consistency(&sa, &sb, &opts.structure.weights(), &mut plain);
            let (mf, xf) = diff(&f.fw, &cpu.fw, &plain.occ_fw, w, h, 16);
            let (mb, xb) = diff(&f.bw, &cpu.bw, &plain.occ_bw, w, h, 16);
            let of = far(&f.fw, &cpu.fw, &plain.occ_fw, w, h, 16);
            let ob = far(&f.bw, &cpu.bw, &plain.occ_bw, w, h, 16);
            eprintln!(
                "{what} {name}: fw mean {mf:.4} max {xf:.4} ({:.3} % > 0.5 px), bw mean {mb:.4} max {xb:.4} ({:.3} %), {:.1} ms",
                of * 100.0,
                ob * 100.0,
                r.stats.ms
            );
            // DX12 FXC arithmetic lands ~0.515 px on an isolated `sensitive occlusion` boundary pixel
            // while mean is 0.0007 px and < 0.1 % of well-posed pixels exceed 0.5 px.
            assert!(
                mf <= 0.05 && mb <= 0.05 && of <= 0.001 && ob <= 0.001 && xf <= 1.0 && xb <= 1.0,
                "{what} {name}: fw {mf} / {xf} ({of}), bw {mb} / {xb} ({ob})"
            );
        }
    }
    // The lead reaches the kernel: a sensitivity's field differs from the default's.
    let (_, a, b) = fixtures().swap_remove(3);
    let base = flow::estimate(g, &a, &b, &FlowOpts::good()).unwrap().field;
    assert_ne!(flow::estimate(g, &a, &b, &FlowOpts::good().sensitive(50)).unwrap().field.fw, base.fw);
}

/// Item 2: Draft on the GPU through the app's estimator: keyed and computed on the
/// device (`flow_lib::draft_backend`), and a translating texture's motion recovered within half a
/// pixel both ways.
#[test]
fn the_gpu_draft_recovers_a_translation() {
    use effectcraft_effects::flow_lib::{self as lib, Estimator};
    use effectcraft_flow::Prep;
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let opts = FlowOpts::draft(Prep::None);
    assert_eq!(lib::draft_backend(&est, Prep::None), lib::Backend::Gpu);
    assert_eq!(lib::draft_backend(&lib::CpuEstimator, Prep::None), lib::Backend::Cpu, "no GPU: the block Draft");
    let (a, b) = (grey(256, 192, texture), grey(256, 192, |x, y| texture(x - 4.5, y + 2.0)));
    let (f, bk) = est.good_with(&a, &b, &opts, None).unwrap();
    assert_eq!(bk, lib::Backend::Gpu);
    let mean = |v: &[[f32; 2]], d: [f32; 2]| {
        let (mut s, mut n) = (0.0f64, 0usize);
        for y in 16..f.h - 16 {
            for x in 16..f.w - 16 {
                let e = v[y * f.w + x];
                s += f64::from(e[0] - d[0]).hypot(f64::from(e[1] - d[1]));
                n += 1;
            }
        }
        s / n as f64
    };
    let (fw, bw) = (mean(&f.fw, [4.5, -2.0]), mean(&f.bw, [-4.5, 2.0]));
    eprintln!("GPU Draft EPE fw {fw:.3}, bw {bw:.3}");
    assert!(fw < 0.5 && bw < 0.5, "fw {fw}, bw {bw}");
}

/// Concurrent GPU flow estimations reuse one kept buffer set per active job and never alias.
#[test]
fn concurrent_gpu_estimator_calls_reuse_kept_buffers() {
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let (a0, b0) = (pan(320, 180, 0.0), pan(320, 180, 2.0));
    let (a1, b1) = (pan(320, 180, 1.0), pan(320, 180, 3.0));
    let expected0 = flow::estimate(g, &a0, &b0, &FlowOpts::good()).unwrap().field;
    let expected1 = flow::estimate(g, &a1, &b1, &FlowOpts::good()).unwrap().field;
    let (r0, r1) = std::thread::scope(|s| {
        let t0 = s.spawn(|| est.estimate(&a0, &b0, None, false));
        let t1 = s.spawn(|| est.estimate(&a1, &b1, None, false));
        (t0.join().unwrap().unwrap(), t1.join().unwrap().unwrap())
    });
    assert_eq!(r0.field, expected0);
    assert_eq!(r1.field, expected1);
    est.forget();
}

/// A 2-hit pair on kept pyramids must not drop unused same-shape pooled pyramid buffers before a
/// subsequent 2-miss pair of the same shape.
#[test]
fn two_hit_pair_does_not_drop_pooled_pyramid_buffers() {
    let Some((g, _)) = ready() else { return };
    let est = flow::GpuEstimator::new(g);
    let (a0, b0) = (pan(320, 180, 0.0), pan(320, 180, 2.0));
    let (a1, b1) = (pan(320, 180, 1.0), pan(320, 180, 3.0));
    let expected0 = flow::estimate(g, &a0, &b0, &FlowOpts::good()).unwrap().field;
    let expected1 = flow::estimate(g, &a1, &b1, &FlowOpts::good()).unwrap().field;
    est.estimate(&a0, &b0, None, false).unwrap();
    est.estimate(&a1, &b1, None, false).unwrap();
    let (created_before, _) = est.kept();
    let r1 = est.estimate(&a1, &b1, None, false).unwrap();
    let r0 = est.estimate(&a0, &b0, None, false).unwrap();
    let (created_after, _) = est.kept();
    assert_eq!(created_after, created_before, "2-hit pair preserved pooled buffers for the 2-miss pair");
    assert_eq!(r1.field, expected1);
    assert_eq!(r0.field, expected0);
    est.forget();
}
