// ---------------------------------------------------------------- Bokeh Blur (fx_sig/bokeh.rs)
//
// Step for step the CPU render in `effectcraft_effects::bokeh` and `bokeh_core` (its oracle):
// same arithmetic, same order. The colour helpers are Radiant Glow's (`rg_lin`, `rg_encode1`),
// which read the curve from u[0].x; the grain hash is Flicker's (`fl_hash`).
// Uniforms:
//   bk_pre:    u[0] = (curve, 0, 0, 0); f[0] = (gain, threshold, saturation, 0)
//   bk_prefix: none (src = the working image, out = the packed prefix: (2w + blocks) × h)
//   bk_gather: src = the packed prefix, aux = the working image, data = spans (dy, x0, x1, weight)
//              u[0] = (green first span, green count, flags: 1 repeat edges / 2 split channels, 0)
//              u[1] = (red first span, red count, blue first span, blue count)
//              f[0] = (1 / norm of green, red, blue, 0)
//   bk_post:   src = the blurred working image
//              u[0] = (curve, flags: 1 bilinear resample / 2 grain, grain seed, 0)
//              u[1] = (grain origin x, y as i32 bits, 0, 0)
//              f[0] = (gain, threshold, saturation, noise); f[1] = (ratio x, ratio y, 0, 0)
// Direct3D 12 / FXC: no dynamically indexed vector writes; channels are spelled out.

const BK_BLOCK: i32 = 256;
const BK_NEWTON: u32 = 8u;
const BK_NOISE: f32 = 0.25;

// bokeh_core::knee: (smoothstep(t, 1, l), its derivative).
fn bk_knee(l: f32, t: f32) -> vec2<f32> {
    let d = 1.0 - t;
    let x = clamp((l - t) / d, 0.0, 1.0);
    return vec2<f32>(x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x) / d);
}

// bokeh_core::lum (negatives kept).
fn bk_lum(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

// bokeh_core::boost_rgb
fn bk_boost(c: vec3<f32>, gain: f32, t: f32, sat: f32) -> vec3<f32> {
    let l = bk_lum(c);
    let s = bk_knee(l, t).x;
    let k = 1.0 + 4.0 * gain * s;
    let m = 1.0 + sat * s;
    return (vec3<f32>(l) + (c - vec3<f32>(l)) * m) * k;
}

// bokeh_core::unboost_l: a bracketed Newton.
fn bk_unboost_l(lb: f32, gain: f32, t: f32) -> f32 {
    let g4 = 4.0 * gain;
    let top = 1.0 + g4;
    if (gain <= 0.0 || lb <= t) {
        return lb;
    }
    if (lb >= top) {
        return lb / top;
    }
    var lo = t;
    var hi = 1.0;
    var l = t + (lb - t) * (1.0 - t) / (top - t);
    for (var i = 0u; i < BK_NEWTON; i = i + 1u) {
        let k = bk_knee(l, t);
        let f = l * (1.0 + g4 * k.x) - lb;
        let df = 1.0 + g4 * k.x + l * g4 * k.y;
        if (f > 0.0) {
            hi = l;
        } else {
            lo = l;
        }
        let n = l - f / df;
        if (n >= lo && n <= hi) {
            l = n;
        } else {
            l = (lo + hi) * 0.5;
        }
    }
    return l;
}

// bokeh_core::unboost_rgb
fn bk_unboost(c: vec3<f32>, gain: f32, t: f32, sat: f32) -> vec3<f32> {
    let l = bk_unboost_l(bk_lum(c), gain, t);
    let s = bk_knee(l, t).x;
    let k = 1.0 + 4.0 * gain * s;
    let m = 1.0 + sat * s;
    return vec3<f32>(l) + (c / k - vec3<f32>(l)) / m;
}

// bokeh::pre_px: linear light, boosted.
@compute @workgroup_size(16, 16)
fn bk_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let s = textureLoad(src, p, 0);
    let l = rg_lin(s);
    let a = s.w;
    let gain = P.f[0].x;
    if (gain <= 0.0 || a <= RG_EPS) {
        textureStore(out, p, vec4<f32>(l, a));
        return;
    }
    let c = bk_boost(l / a, gain, P.f[0].y, P.f[0].z);
    textureStore(out, p, vec4<f32>(c * a, a));
}

// bokeh_core::block_prefix: one invocation per (block, row).
@compute @workgroup_size(16, 16)
fn bk_prefix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = vec2<i32>(textureDimensions(src));
    let k = i32(gid.x);
    let y = i32(gid.y);
    let nb = (d.x + BK_BLOCK - 1) / BK_BLOCK;
    if (k >= nb || y >= d.y) {
        return;
    }
    let s = k * BK_BLOCK;
    let e = min(s + BK_BLOCK, d.x);
    var acc = vec4<f32>(0.0);
    for (var i = s; i < e; i = i + 1) {
        textureStore(out, vec2<i32>(i, y), acc);
        acc = acc + textureLoad(src, vec2<i32>(i, y), 0);
    }
    textureStore(out, vec2<i32>(2 * d.x + k, y), acc);
    acc = vec4<f32>(0.0);
    for (var i = e - 1; i >= s; i = i - 1) {
        acc = acc + textureLoad(src, vec2<i32>(i, y), 0);
        textureStore(out, vec2<i32>(d.x + i, y), acc);
    }
}

// bokeh_core::sum_clamped: the sum over [tl, th) of row y (0 ≤ tl ≤ th ≤ w), src = the packed
// prefix, aux = the working image.
fn bk_sum(y: i32, tl: f32, th: f32) -> vec4<f32> {
    let w = i32(textureDimensions(aux).x);
    let il = min(i32(floor(tl)), w - 1);
    let ih = min(i32(floor(th)), w - 1);
    let fl = tl - f32(il);
    let fh = th - f32(ih);
    let kl = il / BK_BLOCK;
    let kh = ih / BK_BLOCK;
    let pl = textureLoad(aux, vec2<i32>(il, y), 0);
    let ph = textureLoad(aux, vec2<i32>(ih, y), 0);
    let fwd_h = textureLoad(src, vec2<i32>(ih, y), 0) + ph * fh;
    let bwd_l = textureLoad(src, vec2<i32>(w + il, y), 0) - pl * fl;
    if (kl == kh) {
        let fwd_l = textureLoad(src, vec2<i32>(il, y), 0) + pl * fl;
        let bwd_h = textureLoad(src, vec2<i32>(w + ih, y), 0) - ph * fh;
        return select(bwd_l - bwd_h, fwd_h - fwd_l, abs(fwd_h) <= abs(bwd_l));
    }
    var s = bwd_l;
    for (var k = kl + 1; k < kh; k = k + 1) {
        s = s + textureLoad(src, vec2<i32>(2 * w + k, y), 0);
    }
    return s + fwd_h;
}

// bokeh_core::span_sum: transparent outside the row, or the edge pixels repeated.
fn bk_span(y: i32, tl: f32, th: f32, repeat: bool) -> vec4<f32> {
    let w = i32(textureDimensions(aux).x);
    let wf = f32(w);
    let a = clamp(tl, 0.0, wf);
    let b = max(clamp(th, 0.0, wf), a);
    var s = bk_sum(y, a, b);
    if (repeat) {
        let left = min(th, 0.0) - min(tl, 0.0);
        let right = max(th, wf) - max(tl, wf);
        s = s + textureLoad(aux, vec2<i32>(0, y), 0) * left + textureLoad(aux, vec2<i32>(w - 1, y), 0) * right;
    }
    return s;
}

// bokeh_core::gather_px over spans [off, off + count) of data.
fn bk_list(p: vec2<i32>, off: u32, count: u32, repeat: bool) -> vec4<f32> {
    let h = i32(textureDimensions(aux).y);
    var acc = vec4<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let o = (off + i) * 4u;
        var sy = p.y + i32(data[o]);
        if (sy < 0 || sy >= h) {
            if (!repeat) {
                continue;
            }
            sy = clamp(sy, 0, h - 1);
        }
        let tl = f32(p.x) + data[o + 1u] + 0.5;
        let th = f32(p.x) + data[o + 2u] + 0.5;
        acc = acc + bk_span(sy, tl, th, repeat) * data[o + 3u];
    }
    return acc;
}

// bokeh::gather_image: green's aperture (and with a chromatic fringe red's and blue's).
@compute @workgroup_size(16, 16)
fn bk_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let repeat = (P.u[0].z & 1u) != 0u;
    let g = bk_list(p, P.u[0].x, P.u[0].y, repeat) * P.f[0].x;
    var o = g;
    if ((P.u[0].z & 2u) != 0u) {
        let r = bk_list(p, P.u[1].x, P.u[1].y, repeat) * P.f[0].y;
        let b = bk_list(p, P.u[1].z, P.u[1].w, repeat) * P.f[0].z;
        o = vec4<f32>(r.x, g.y, b.z, g.w);
    }
    textureStore(out, p, o);
}

fn bk_unit(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// bokeh::grain at layer pixel (ix, iy), seed u[0].z.
fn bk_grain(ix: i32, iy: i32) -> f32 {
    let h1 = fl_hash(bitcast<u32>(ix) ^ fl_hash(bitcast<u32>(iy) ^ P.u[0].z));
    let h2 = fl_hash(h1 ^ 0x9e3779b9u);
    return bk_unit(h1) + bk_unit(h2) - 1.0;
}

// bokeh::post_px: the blurred pixel (bilinear from a ladder level), unboosted, grain, encoded.
@compute @workgroup_size(16, 16)
fn bk_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var q: vec4<f32>;
    if ((P.u[0].y & 1u) != 0u) {
        q = sig_bilerp(src, (f32(p.x) + 0.5) * P.f[1].x, (f32(p.y) + 0.5) * P.f[1].y);
    } else {
        q = textureLoad(src, p, 0);
    }
    let a = q.w;
    var c = q.xyz;
    if (a > RG_EPS) {
        if (P.f[0].x > 0.0) {
            c = bk_unboost(c / a, P.f[0].x, P.f[0].y, P.f[0].z) * a;
        }
        if ((P.u[0].y & 2u) != 0u) {
            let n = bk_grain(p.x - bitcast<i32>(P.u[1].x), p.y - bitcast<i32>(P.u[1].y));
            let l = sqrt(max(bk_lum(c / a), 0.0));
            let amp = n * P.f[0].w * BK_NOISE * l * a;
            c = c + vec3<f32>(amp);
        }
    }
    if (P.u[0].x == 0u) {
        textureStore(out, p, vec4<f32>(c, a));
        return;
    }
    if (!(a > RG_EPS)) {
        textureStore(out, p, vec4<f32>(0.0, 0.0, 0.0, max(a, 0.0)));
        return;
    }
    textureStore(out, p, vec4<f32>(rg_encode1(c.x / a) * a, rg_encode1(c.y / a) * a, rg_encode1(c.z / a) * a, a));
}

// ---------------------------------------------------------------- Blur Map (fx_sig/bokeh.rs `run_map`)
//
// Step for step `effectcraft_effects::bokeh_map` (its oracle).
//   bk_signed: src = the fitted map; u[0] = (alpha channel, invert, 0, 0); f[0] = (focus, range, 0, 0)
//              out = (signed nearness, 0, 0, 0)
//   bk_bin:    src = a level of the boosted image (mode 2: a gathered level), aux = the signed plane
//              u[0] = (mode: 0 colour / 1 alpha pack / 2 weight, side: 0 bin 0 / 1 near / 2 far,
//                      resample, 0)
//              f[0] = (hat lo, mid, hi, 0); f[1] = (ratio x, ratio y, 0, 0) (modes 0-1: the level's
//              pixel centres into the plane; mode 2: the plane's into the level)
//   bk_layer:  src = an accumulator, aux = a gathered layer (bilinear with resample)
//              u[0] = (mode: 0 colour over / 1 colour under / 2 alpha over / 3 alpha under / 4 final
//                      / 5 add, pair: 0 xy / 1 zw, resample, 0); f[1] = (ratio x, ratio y, 0, 0)
// Direct3D 12 / FXC: no dynamically indexed vector writes.

const BK_EPS_T: f32 = 1e-4;

// bokeh_map::map_value (NaN → 0).
fn bk_map_value(p: vec4<f32>, alpha: bool) -> f32 {
    let v = select(0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z, p.w, alpha);
    if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    return clamp(v, 0.0, 1.0);
}

// bokeh_map::signed
@compute @workgroup_size(16, 16)
fn bk_signed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let v = bk_map_value(textureLoad(src, p, 0), P.u[0].x != 0u);
    let f = P.f[0].x;
    let half = P.f[0].y * 0.5;
    let den = max(max(f, 1.0 - f) - half, 1e-3);
    let a = clamp((abs(v - f) - half) / den, 0.0, 1.0);
    var s = 0.0;
    if (v > f) {
        s = a;
    } else if (v < f) {
        s = -a;
    }
    if (P.u[0].y != 0u) {
        s = -s;
    }
    textureStore(out, p, vec4<f32>(s, 0.0, 0.0, 0.0));
}

// bokeh_map::hat
fn bk_hat(t: f32, h: vec3<f32>) -> f32 {
    if (t <= h.y) {
        if (h.y > h.x) {
            return clamp((t - h.x) / (h.y - h.x), 0.0, 1.0);
        }
        return 1.0;
    }
    if (h.z > h.y) {
        return clamp((h.z - t) / (h.z - h.y), 0.0, 1.0);
    }
    return 1.0;
}

// bokeh_map::sides
fn bk_sides(s: f32, h: vec3<f32>, bin0: bool) -> vec2<f32> {
    let m = bk_hat(abs(s), h);
    if (bin0) {
        return vec2<f32>(m, m);
    }
    if (s > 0.0) {
        return vec2<f32>(m, 0.0);
    }
    if (s < 0.0) {
        return vec2<f32>(0.0, m);
    }
    return vec2<f32>(0.0, 0.0);
}

// One bin's layer: near / far colour (rgb·m, m), the alpha pack (a·mN, mN, a·mF, mF) or, at full
// size, a gathered level weighted by the bin's membership.
@compute @workgroup_size(16, 16)
fn bk_bin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let mode = P.u[0].x;
    let side = P.u[0].y;
    let resample = P.u[0].z != 0u;
    let h = P.f[0].xyz;
    let c = (vec2<f32>(p) + vec2<f32>(0.5)) * P.f[1].xy;
    if (mode == 2u) {
        let s = textureLoad(aux, p, 0).x;
        var g = textureLoad(src, vec2<i32>(0), 0);
        if (resample) {
            g = sig_bilerp(src, c.x, c.y);
        } else {
            g = textureLoad(src, p, 0);
        }
        textureStore(out, p, g * bk_hat(abs(s), h));
        return;
    }
    var s = 0.0;
    if (resample) {
        s = sig_bilerp(aux, c.x, c.y).x;
    } else {
        s = textureLoad(aux, p, 0).x;
    }
    let q = textureLoad(src, p, 0);
    let m = bk_sides(s, h, side == 0u);
    if (mode == 1u) {
        textureStore(out, p, vec4<f32>(q.w * m.x, m.x, q.w * m.y, m.y));
        return;
    }
    let k = select(m.x, m.y, side == 2u);
    textureStore(out, p, vec4<f32>(q.xyz * k, k));
}

// The layers' compositing (bokeh_map::over / under / over_a / under_a, the final division, and
// the plain gather's sum).
@compute @workgroup_size(16, 16)
fn bk_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let mode = P.u[0].x;
    let a = textureLoad(src, p, 0);
    var c = textureLoad(aux, vec2<i32>(0), 0);
    if (P.u[0].z != 0u) {
        let q = (vec2<f32>(p) + vec2<f32>(0.5)) * P.f[1].xy;
        c = sig_bilerp(aux, q.x, q.y);
    } else {
        c = textureLoad(aux, p, 0);
    }
    var pr = c.xy;
    if (P.u[0].y == 1u) {
        pr = c.zw;
    }
    var o = a + c;
    if (mode == 0u) {
        let m = clamp(c.w, 0.0, 1.0);
        let k = 1.0 - m;
        o = vec4<f32>(c.xyz + k * a.xyz, m + k * a.w);
    } else if (mode == 1u) {
        let m = clamp(c.w, 0.0, 1.0);
        let k = 1.0 - a.w;
        o = vec4<f32>(a.xyz + k * c.xyz, a.w + k * m);
    } else if (mode == 2u) {
        let m = clamp(pr.y, 0.0, 1.0);
        let k = 1.0 - m;
        o = vec4<f32>(pr.x + k * a.x, m + k * a.y, 0.0, 0.0);
    } else if (mode == 3u) {
        let m = clamp(pr.y, 0.0, 1.0);
        let k = 1.0 - a.y;
        o = vec4<f32>(a.x + k * pr.x, a.y + k * m, 0.0, 0.0);
    } else if (mode == 4u) {
        let t = a.w;
        if (t > BK_EPS_T) {
            o = vec4<f32>(a.xyz / t, c.x / t);
        } else {
            o = vec4<f32>(a.xyz, c.x);
        }
    }
    textureStore(out, p, o);
}
