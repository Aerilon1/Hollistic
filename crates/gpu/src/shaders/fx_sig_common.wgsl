// ---------------------------------------------------------------- fx_sig shared helpers (fx_sig.rs, pyramid.rs)
//
// The signature effects' family. Every function and entry point here starts with `sig_`; each
// effect's own file uses its prefix (`rg_` Radiant Glow, `fl_` Flicker, `bk_` Bokeh
// Blur, `ft_` Facet Trace, `pf_` Pin Field).
//
// Direct3D 12 compiles WGSL with FXC, which rejects a write to a dynamically indexed vector
// component (`v[i] = …`): spell channels out (`vec4(r.x, g.y, b.z, a.w)`). The shared bind group
// has no sampler: bilinear sampling is four `textureLoad`s (`sig_bilerp`).
//
// The pyramid kernels mirror `effectcraft_effects::pyramid` step for step (same taps, same
// order, same uniforms), so the CPU twin is the oracle.

// effectcraft_effects::pyramid::bilerp: pixel centres at +0.5, edges repeat.
fn sig_bilerp(t: texture_2d<f32>, x: f32, y: f32) -> vec4<f32> {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let tx = fx - x0;
    let ty = fy - y0;
    let xi = i32(x0);
    let yi = i32(y0);
    let a = tex_get_clamped(t, xi, yi);
    let b = tex_get_clamped(t, xi + 1, yi);
    let c = tex_get_clamped(t, xi, yi + 1);
    let d = tex_get_clamped(t, xi + 1, yi + 1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

// effectcraft_effects::pyramid::luma (premultiplied; negatives count as 0).
fn sig_luma(p: vec4<f32>) -> f32 {
    return max(0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z, 0.0);
}

// The pixel of this invocation, or (-1, -1) outside the output.
fn sig_pixel(gid: vec3<u32>) -> vec2<i32> {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return vec2<i32>(-1);
    }
    return p;
}

// A down tap's weight: `w`, divided by 1 + luma when Karis-weighted.
fn sig_kw(t: vec4<f32>, w: f32, karis: bool) -> f32 {
    if (karis) {
        return w / (1.0 + sig_luma(t));
    }
    return w;
}

// pyramid::down_px: 13 bilinear taps around ((x + ½)·sx, (y + ½)·sy) of `src` (DOWN_TAPS order).
fn sig_down(p: vec2<i32>, sx: f32, sy: f32, karis: bool) -> vec4<f32> {
    let cx = (f32(p.x) + 0.5) * sx;
    let cy = (f32(p.y) + 0.5) * sy;
    let t0 = sig_bilerp(src, cx - 2.0, cy - 2.0);
    let t1 = sig_bilerp(src, cx, cy - 2.0);
    let t2 = sig_bilerp(src, cx + 2.0, cy - 2.0);
    let t3 = sig_bilerp(src, cx - 2.0, cy);
    let t4 = sig_bilerp(src, cx, cy);
    let t5 = sig_bilerp(src, cx + 2.0, cy);
    let t6 = sig_bilerp(src, cx - 2.0, cy + 2.0);
    let t7 = sig_bilerp(src, cx, cy + 2.0);
    let t8 = sig_bilerp(src, cx + 2.0, cy + 2.0);
    let t9 = sig_bilerp(src, cx - 1.0, cy - 1.0);
    let t10 = sig_bilerp(src, cx + 1.0, cy - 1.0);
    let t11 = sig_bilerp(src, cx - 1.0, cy + 1.0);
    let t12 = sig_bilerp(src, cx + 1.0, cy + 1.0);
    let w0 = sig_kw(t0, 0.03125, karis);
    let w1 = sig_kw(t1, 0.0625, karis);
    let w2 = sig_kw(t2, 0.03125, karis);
    let w3 = sig_kw(t3, 0.0625, karis);
    let w4 = sig_kw(t4, 0.125, karis);
    let w5 = sig_kw(t5, 0.0625, karis);
    let w6 = sig_kw(t6, 0.03125, karis);
    let w7 = sig_kw(t7, 0.0625, karis);
    let w8 = sig_kw(t8, 0.03125, karis);
    let w9 = sig_kw(t9, 0.125, karis);
    let w10 = sig_kw(t10, 0.125, karis);
    let w11 = sig_kw(t11, 0.125, karis);
    let w12 = sig_kw(t12, 0.125, karis);
    let acc = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3 + t4 * w4 + t5 * w5 + t6 * w6 + t7 * w7 + t8 * w8 + t9 * w9 + t10 * w10 + t11 * w11 + t12 * w12;
    let wsum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12;
    return acc / wsum;
}

// One pyramid level from the one above (src). f[0].xy = pyramid::ratio(above, this level).
@compute @workgroup_size(16, 16)
fn sig_pyr_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    textureStore(out, p, sig_down(p, P.f[0].x, P.f[0].y, false));
}

// The first level, Karis-weighted (fireflies don't flood their neighbourhood).
@compute @workgroup_size(16, 16)
fn sig_pyr_down_karis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    textureStore(out, p, sig_down(p, P.f[0].x, P.f[0].y, true));
}

// pyramid::up_px: f[0].x · src (when u[0].y ≠ 0) + the 3 × 3 tent upsample of aux (when
// u[0].x ≠ 0), f[0].yz = pyramid::ratio(aux, this level). src is this level's size.
@compute @workgroup_size(16, 16)
fn sig_pyr_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var acc = vec4<f32>(0.0);
    if (P.u[0].y != 0u) {
        acc = textureLoad(src, p, 0) * P.f[0].x;
    }
    if (P.u[0].x != 0u) {
        let u = (f32(p.x) + 0.5) * P.f[0].y;
        let v = (f32(p.y) + 0.5) * P.f[0].z;
        acc = acc + sig_bilerp(aux, u - 1.0, v - 1.0) * 0.0625;
        acc = acc + sig_bilerp(aux, u, v - 1.0) * 0.125;
        acc = acc + sig_bilerp(aux, u + 1.0, v - 1.0) * 0.0625;
        acc = acc + sig_bilerp(aux, u - 1.0, v) * 0.125;
        acc = acc + sig_bilerp(aux, u, v) * 0.25;
        acc = acc + sig_bilerp(aux, u + 1.0, v) * 0.125;
        acc = acc + sig_bilerp(aux, u - 1.0, v + 1.0) * 0.0625;
        acc = acc + sig_bilerp(aux, u, v + 1.0) * 0.125;
        acc = acc + sig_bilerp(aux, u + 1.0, v + 1.0) * 0.0625;
    }
    textureStore(out, p, acc);
}
