// ---------------------------------------------------------------- Radiant Glow (fx_sig/radiant_glow.rs)
//
// Step for step the CPU render in `effectcraft_effects::radiant_glow` (its oracle): same
// arithmetic, same order. Uniforms shared by every rg_ kernel:
//   u[0] = (curve 0 linear / 1 sRGB / 2 gamma 2.4, source mode 0 highlights / 1 whole, tint on, 0)
//   f[0] = (threshold, knee width, 0, 0), f[1] = (linear tint rgb, 0)
//   f[4] = (long axis × step, short axis) of the up taps, f[5].x = 1 / (n + 1)², u[2].x = n
// Direct3D 12 / FXC: no dynamically indexed vector writes; channels are spelled out.

const RG_EPS: f32 = 1e-6;
const RG_INV_GAMMA: f32 = 0.41666666;

// radiant_glow::decode
fn rg_decode1(v: f32) -> f32 {
    let a = abs(v);
    var l = a;
    if (P.u[0].x == 1u) {
        if (a <= 0.04045) {
            l = a / 12.92;
        } else {
            l = pow((a + 0.055) / 1.055, 2.4);
        }
    } else if (P.u[0].x >= 2u) {
        l = pow(a, 2.4);
    }
    return select(l, -l, v < 0.0);
}

// radiant_glow::encode
fn rg_encode1(v: f32) -> f32 {
    let a = abs(v);
    var e = a;
    if (P.u[0].x == 1u) {
        if (a <= 0.0031308) {
            e = a * 12.92;
        } else {
            e = 1.055 * pow(a, RG_INV_GAMMA) - 0.055;
        }
    } else if (P.u[0].x >= 2u) {
        e = pow(a, RG_INV_GAMMA);
    }
    return select(e, -e, v < 0.0);
}

// radiant_glow::lin: premultiplied linear colour.
fn rg_lin(p: vec4<f32>) -> vec3<f32> {
    if (P.u[0].x == 0u) {
        return p.xyz;
    }
    if (p.w > RG_EPS) {
        return vec3<f32>(rg_decode1(p.x / p.w) * p.w, rg_decode1(p.y / p.w) * p.w, rg_decode1(p.z / p.w) * p.w);
    }
    return vec3<f32>(0.0);
}

fn rg_luma3(g: vec3<f32>) -> f32 {
    return max(0.2126 * g.x + 0.7152 * g.y + 0.0722 * g.z, 0.0);
}

// radiant_glow::prepass (mode u[0].y).
fn rg_pre(p: vec4<f32>) -> vec4<f32> {
    let l = rg_lin(p);
    let a = p.w;
    var w = 1.0;
    if (P.u[0].y == 0u) {
        var c = vec3<f32>(0.0);
        if (a > RG_EPS) {
            c = vec3<f32>(l.x / a, l.y / a, l.z / a);
        }
        let br = max(c.x, max(c.y, c.z));
        let t = P.f[0].x;
        let k = P.f[0].y;
        var soft = min(max(br - t + k, 0.0), 2.0 * k);
        soft = soft * soft / (4.0 * k);
        w = max(soft, br - t) / max(br, 1e-5);
    }
    var g = vec3<f32>(l.x * w, l.y * w, l.z * w);
    if (P.u[0].z != 0u) {
        let y = rg_luma3(g);
        g = vec3<f32>(P.f[1].x * y, P.f[1].y * y, P.f[1].z * y);
    }
    return vec4<f32>(g.x, g.y, g.z, a * w);
}

// pyramid::bilerp of the prepassed source (src).
fn rg_bilerp_pre(x: f32, y: f32) -> vec4<f32> {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let tx = fx - x0;
    let ty = fy - y0;
    let xi = i32(x0);
    let yi = i32(y0);
    let a = rg_pre(tex_get_clamped(src, xi, yi));
    let b = rg_pre(tex_get_clamped(src, xi + 1, yi));
    let c = rg_pre(tex_get_clamped(src, xi, yi + 1));
    let d = rg_pre(tex_get_clamped(src, xi + 1, yi + 1));
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

// Level 1: pyramid::down_px (Karis-weighted) of the prepassed source; f[3].xy = ratio.
@compute @workgroup_size(16, 16)
fn rg_down1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let cx = (f32(p.x) + 0.5) * P.f[3].x;
    let cy = (f32(p.y) + 0.5) * P.f[3].y;
    let t0 = rg_bilerp_pre(cx - 2.0, cy - 2.0);
    let t1 = rg_bilerp_pre(cx, cy - 2.0);
    let t2 = rg_bilerp_pre(cx + 2.0, cy - 2.0);
    let t3 = rg_bilerp_pre(cx - 2.0, cy);
    let t4 = rg_bilerp_pre(cx, cy);
    let t5 = rg_bilerp_pre(cx + 2.0, cy);
    let t6 = rg_bilerp_pre(cx - 2.0, cy + 2.0);
    let t7 = rg_bilerp_pre(cx, cy + 2.0);
    let t8 = rg_bilerp_pre(cx + 2.0, cy + 2.0);
    let t9 = rg_bilerp_pre(cx - 1.0, cy - 1.0);
    let t10 = rg_bilerp_pre(cx + 1.0, cy - 1.0);
    let t11 = rg_bilerp_pre(cx - 1.0, cy + 1.0);
    let t12 = rg_bilerp_pre(cx + 1.0, cy + 1.0);
    let w0 = sig_kw(t0, 0.03125, true);
    let w1 = sig_kw(t1, 0.0625, true);
    let w2 = sig_kw(t2, 0.03125, true);
    let w3 = sig_kw(t3, 0.0625, true);
    let w4 = sig_kw(t4, 0.125, true);
    let w5 = sig_kw(t5, 0.0625, true);
    let w6 = sig_kw(t6, 0.03125, true);
    let w7 = sig_kw(t7, 0.0625, true);
    let w8 = sig_kw(t8, 0.03125, true);
    let w9 = sig_kw(t9, 0.125, true);
    let w10 = sig_kw(t10, 0.125, true);
    let w11 = sig_kw(t11, 0.125, true);
    let w12 = sig_kw(t12, 0.125, true);
    let acc = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3 + t4 * w4 + t5 * w5 + t6 * w6 + t7 * w7 + t8 * w8 + t9 * w9 + t10 * w10 + t11 * w11 + t12 * w12;
    let wsum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12;
    textureStore(out, p, acc / wsum);
}

// radiant_glow::tent of aux around (u, v): j (long axis) outer, i (short axis) inner.
fn rg_tent(u: f32, v: f32) -> vec4<f32> {
    let n = i32(P.u[2].x);
    let along = P.f[4].xy;
    let across = P.f[4].zw;
    let inv = P.f[5].x;
    var acc = vec4<f32>(0.0);
    for (var j = -n; j <= n; j = j + 1) {
        let fj = f32(j);
        let wj = f32(n + 1 - abs(j)) * inv;
        let s0 = sig_bilerp(aux, u + across.x * -1.0 + along.x * fj, v + across.y * -1.0 + along.y * fj);
        acc = acc + s0 * (wj * 0.25);
        let s1 = sig_bilerp(aux, u + across.x * 0.0 + along.x * fj, v + across.y * 0.0 + along.y * fj);
        acc = acc + s1 * (wj * 0.5);
        let s2 = sig_bilerp(aux, u + across.x * 1.0 + along.x * fj, v + across.y * 1.0 + along.y * fj);
        acc = acc + s2 * (wj * 0.25);
    }
    return acc;
}

// One up level (radiant_glow::up_px): f[2] ⊙ src (prepassed when u[1].z ≠ 0; when u[1].x ≠ 0)
// + the tent of aux (when u[1].y ≠ 0); f[3].xy = ratio(aux, this level).
@compute @workgroup_size(16, 16)
fn rg_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var acc = vec4<f32>(0.0);
    if (P.u[1].x != 0u) {
        var s = textureLoad(src, p, 0);
        if (P.u[1].z != 0u) {
            s = rg_pre(s);
        }
        acc = s * P.f[2];
    }
    if (P.u[1].y != 0u) {
        acc = acc + rg_tent((f32(p.x) + 0.5) * P.f[3].x, (f32(p.y) + 0.5) * P.f[3].y);
    }
    textureStore(out, p, acc);
}

// radiant_glow::shoulder
fn rg_shoulder(x: f32, r: f32) -> f32 {
    let s = 1.0 - r;
    if (r <= 0.0 || x <= s) {
        return x;
    }
    return s + r * (1.0 - exp(-(x - s) / r));
}

// radiant_glow::composite; u[1].z = composite mode, u[1].w = keep alpha, f[3].z = roll-off.
fn rg_comp(s: vec4<f32>, glow: vec3<f32>) -> vec4<f32> {
    let l = rg_lin(s);
    let a = s.w;
    var rgb = l + glow;
    var base = a;
    if (P.u[1].z == 1u) {
        rgb = vec3<f32>(
            l.x + glow.x * clamp(1.0 - l.x, 0.0, 1.0),
            l.y + glow.y * clamp(1.0 - l.y, 0.0, 1.0),
            l.z + glow.z * clamp(1.0 - l.z, 0.0, 1.0),
        );
    } else if (P.u[1].z >= 2u) {
        rgb = glow;
        base = 0.0;
    }
    var ao = a;
    if (P.u[1].w == 0u) {
        ao = clamp(base + rg_luma3(glow) * (1.0 - base), 0.0, 1.0);
    }
    if (!(ao > RG_EPS)) {
        return vec4<f32>(0.0, 0.0, 0.0, max(ao, 0.0));
    }
    let roll = P.f[3].z;
    if (P.u[0].x == 0u && roll <= 0.0) {
        return vec4<f32>(rgb.x, rgb.y, rgb.z, ao);
    }
    let r = rg_encode1(rg_shoulder(rgb.x / ao, roll)) * ao;
    let g = rg_encode1(rg_shoulder(rgb.y / ao, roll)) * ao;
    let b = rg_encode1(rg_shoulder(rgb.z / ao, roll)) * ao;
    return vec4<f32>(r, g, b, ao);
}

// The last level and the composite: src = the buffer, aux = U_1 (u[1].x ≠ 0: tent it at
// f[3].xy and add f[2] ⊙ the prepassed src) or, with u[1].y ≠ 0, the full-size glow U_0.
@compute @workgroup_size(16, 16)
fn rg_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let s = textureLoad(src, p, 0);
    var gl = vec4<f32>(0.0);
    if (P.u[1].y != 0u) {
        gl = textureLoad(aux, p, 0);
    } else {
        if (P.u[1].x != 0u) {
            gl = rg_tent((f32(p.x) + 0.5) * P.f[3].x, (f32(p.y) + 0.5) * P.f[3].y);
        }
        gl = gl + rg_pre(s) * P.f[2];
    }
    textureStore(out, p, rg_comp(s, gl.xyz));
}

// Layer Matte: the buffer × the fitted matte's alpha (aux).
@compute @workgroup_size(16, 16)
fn rg_matte(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let m = textureLoad(aux, p, 0).w;
    let s = textureLoad(src, p, 0);
    textureStore(out, p, vec4<f32>(s.x * m, s.y * m, s.z * m, s.w * m));
}
