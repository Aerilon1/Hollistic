// ---------------------------------------------------------------- CAS Sharpen, Line Darken, Line Thin (fx_ai_filters.rs)
//
// Each kernel mirrors effectcraft_effects::ai_filters operation for operation. No kernel writes
// a vector component by a dynamic index (Direct3D 12's FXC compiler rejects that): channels are
// spelled out.

fn fai_pixel(gid: vec3<u32>) -> vec2<i32> {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return vec2<i32>(-1);
    }
    return p;
}

// util::unpremul: straight colour, alpha.
fn fai_straight(p: vec4<f32>) -> vec4<f32> {
    if (p.w > 1e-6) {
        return vec4<f32>(p.x / p.w, p.y / p.w, p.z / p.w, p.w);
    }
    return vec4<f32>(0.0, 0.0, 0.0, max(p.w, 0.0));
}

// ai_filters::luma_on_white.
fn fai_luma(p: vec4<f32>) -> f32 {
    let y = 0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z;
    return y + (1.0 - clamp(p.w, 0.0, 1.0));
}

// ---------------------------------------------------------------- CAS

// ai_filters::cas_channel (row-major neighbourhood, e = the centre).
fn fai_cas_ch(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, g: f32, h: f32, i: f32, peak: f32) -> f32 {
    let mn0 = min(min(min(min(b, d), e), f), h);
    let mn2 = min(min(min(min(mn0, a), c), g), i);
    let mx0 = max(max(max(max(b, d), e), f), h);
    let mx2 = max(max(max(max(mx0, a), c), g), i);
    let mn = mn0 + mn2;
    let mx = mx0 + mx2;
    var amp = 0.0;
    if (mx > 0.0) {
        amp = sqrt(clamp(min(mn, 2.0 - mx) / mx, 0.0, 1.0));
    }
    let w = amp * peak;
    let o = (b * w + d * w + f * w + h * w + e) / (1.0 + 4.0 * w);
    return max(o, 0.0);
}

// f[0].x = the peak weight (ai_filters::cas_peak).
@compute @workgroup_size(16, 16)
fn fai_cas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let s00 = fai_straight(tex_get_clamped(src, p.x - 1, p.y - 1));
    let s10 = fai_straight(tex_get_clamped(src, p.x, p.y - 1));
    let s20 = fai_straight(tex_get_clamped(src, p.x + 1, p.y - 1));
    let s01 = fai_straight(tex_get_clamped(src, p.x - 1, p.y));
    let s11 = fai_straight(tex_get_clamped(src, p.x, p.y));
    let s21 = fai_straight(tex_get_clamped(src, p.x + 1, p.y));
    let s02 = fai_straight(tex_get_clamped(src, p.x - 1, p.y + 1));
    let s12 = fai_straight(tex_get_clamped(src, p.x, p.y + 1));
    let s22 = fai_straight(tex_get_clamped(src, p.x + 1, p.y + 1));
    let peak = P.f[0].x;
    let r = fai_cas_ch(s00.x, s10.x, s20.x, s01.x, s11.x, s21.x, s02.x, s12.x, s22.x, peak);
    let g = fai_cas_ch(s00.y, s10.y, s20.y, s01.y, s11.y, s21.y, s02.y, s12.y, s22.y, peak);
    let b = fai_cas_ch(s00.z, s10.z, s20.z, s01.z, s11.z, s21.z, s02.z, s12.z, s22.z, peak);
    let a = textureLoad(src, p, 0).w;
    textureStore(out, p, vec4<f32>(r * a, g * a, b * a, a));
}

// ---------------------------------------------------------------- Line Darken

// Pass 1: (3×3 max of the luma, the luma, 0, 0).
@compute @workgroup_size(16, 16)
fn fai_ld_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var m = fai_luma(tex_get_clamped(src, p.x - 1, p.y - 1));
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            m = max(m, fai_luma(tex_get_clamped(src, p.x + dx, p.y + dy)));
        }
    }
    textureStore(out, p, vec4<f32>(m, fai_luma(textureLoad(src, p, 0)), 0.0, 0.0));
}

// ai_filters::line_darken_diff (k = f[0]: strength / 128, cap / 255, threshold / 255, thinning / 16).
fn fai_ld_diff(k: vec4<f32>, y: f32, exin: f32) -> f32 {
    let capped = min(exin, k.y);
    if (capped > y + k.z) {
        return y - capped;
    }
    return 0.0;
}

// Pass 2 (src = pass 1): (closing = 3×3 min of the max, the max, the luma, thinning mask).
@compute @workgroup_size(16, 16)
fn fai_ld_min(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var m = tex_get_clamped(src, p.x - 1, p.y - 1).x;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            m = min(m, tex_get_clamped(src, p.x + dx, p.y + dy).x);
        }
    }
    let c = textureLoad(src, p, 0);
    let k = P.f[0];
    let mask = clamp(1.0 + fai_ld_diff(k, c.y, m) * k.w, 0.0, 1.0);
    textureStore(out, p, vec4<f32>(m, c.x, c.y, mask));
}

// Pass 3 (src = pass 2): the mask's 3×3 mean.
@compute @workgroup_size(16, 16)
fn fai_ld_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    var s = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            s += tex_get_clamped(src, p.x + dx, p.y + dy).w;
        }
    }
    let c = textureLoad(src, p, 0);
    textureStore(out, p, vec4<f32>(c.x, c.y, c.z, s * 0.11111111));
}

// Pass 4 (src = the layer, aux = pass 3): ai_filters::line_darken_luma, the difference added to
// the straight colour.
@compute @workgroup_size(16, 16)
fn fai_ld_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let o = textureLoad(src, p, 0);
    let q = textureLoad(aux, p, 0);
    let k = P.f[0];
    let y = q.z;
    let diff = fai_ld_diff(k, y, q.x);
    var luma = y + diff * k.x;
    if (k.w > 0.0) {
        let thin = q.y + diff * (k.x + 1.0);
        luma = thin + (luma - thin) * q.w;
    }
    let d = luma - y;
    if (d == 0.0) {
        textureStore(out, p, o);
        return;
    }
    let s = fai_straight(o);
    textureStore(out, p, vec4<f32>(max(s.x + d, 0.0) * s.w, max(s.y + d, 0.0) * s.w, max(s.z + d, 0.0) * s.w, s.w));
}

// ---------------------------------------------------------------- Line Thin

// Pass 1: (darkness 1 − luma over white, 0, 0, 0).
@compute @workgroup_size(16, 16)
fn fai_lt_dark(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    textureStore(out, p, vec4<f32>(1.0 - fai_luma(textureLoad(src, p, 0)), 0.0, 0.0, 0.0));
}

// Passes 2–3: the box mean along x of channel x (u[0].x = 0) into y, or along y of channel y
// (u[0].x = 1) into y; x is kept. u[0].y = the radius, f[0].x = 1 / (2r + 1).
@compute @workgroup_size(16, 16)
fn fai_lt_box(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let r = i32(P.u[0].y);
    var s = 0.0;
    if (P.u[0].x == 0u) {
        for (var k = -r; k <= r; k++) {
            s += tex_get_clamped(src, p.x + k, p.y).x;
        }
    } else {
        for (var k = -r; k <= r; k++) {
            s += tex_get_clamped(src, p.x, p.y + k).y;
        }
    }
    let c = textureLoad(src, p, 0);
    textureStore(out, p, vec4<f32>(c.x, s * P.f[0].x, 0.0, 0.0));
}

fn fai_lt_excess(x: i32, y: i32) -> f32 {
    let c = tex_get_clamped(src, x, y);
    return max(c.x - c.y, 0.0);
}

// Pass 4 (src = (darkness, its mean)): ai_filters::thin_field's 3×3 binomial of the excess.
@compute @workgroup_size(16, 16)
fn fai_lt_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let kw = array<f32, 3>(1.0, 2.0, 1.0);
    var s = 0.0;
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            s += fai_lt_excess(p.x + i - 1, p.y + j - 1) * kw[i] * kw[j];
        }
    }
    textureStore(out, p, vec4<f32>(s / 16.0, 0.0, 0.0, 0.0));
}

// Pass 5 (src = the layer, aux = the field): ai_filters::thin_offset and sample_clamped.
// f[0] = (gain, radius).
@compute @workgroup_size(16, 16)
fn fai_lt_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = fai_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let k = P.f[0].x;
    let r = P.f[0].y;
    let gx = (tex_get_clamped(aux, p.x + 1, p.y).x - tex_get_clamped(aux, p.x - 1, p.y).x) * 0.5;
    let gy = (tex_get_clamped(aux, p.x, p.y + 1).x - tex_get_clamped(aux, p.x, p.y - 1).x) * 0.5;
    let dx = clamp(-k * gx, -r, r);
    let dy = clamp(-k * gy, -r, r);
    let fx = f32(p.x) + 0.5 + dx - 0.5;
    let fy = f32(p.y) + 0.5 + dy - 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let tx = fx - x0;
    let ty = fy - y0;
    let xi = i32(x0);
    let yi = i32(y0);
    let a = tex_get_clamped(src, xi, yi);
    let b = tex_get_clamped(src, xi + 1, yi);
    let c = tex_get_clamped(src, xi, yi + 1);
    let d = tex_get_clamped(src, xi + 1, yi + 1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    textureStore(out, p, top + (bottom - top) * ty);
}
