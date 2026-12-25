// ---------------------------------------------------------------- Flicker (fx_sig/flicker.rs)
//
// Step for step the CPU render in `effectcraft_effects::flicker` (its oracle): same arithmetic,
// same order. The per-frame values come from `flicker::frame` (a uniform block per frame); the
// colour helpers are Radiant Glow's (`rg_lin`, `rg_encode1`), which read the curve from u[0].x.
// Uniforms of fl_main:
//   u[0] = (curve 0 linear / 1 sRGB / 2 gamma 2.4, flags: 1 jitter, 2 blur in aux, 4 contrast,
//           variation 0 uniform / 1 noise regions / 2 luminance-weighted, dropout 0 / 1 black / 2 white)
//   u[1] = (noise seed, time lattice cell (i32 bits), 0, 0)
//   f[0..3] = colour matrix rows (xyz), f[3] = (contrast exponent, opacity, jitter x, jitter y)
//   f[4] = (layer origin x, y in buffer pixels, 1 / (scale · region scale), time inside the cell)
// Direct3D 12 / FXC: no dynamically indexed vector writes; channels are spelled out.

// flicker::hash32 (lowbias32).
fn fl_hash(x: u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return h;
}

// flicker::corner: the lattice value at (ix, iy, iz), 0..1.
fn fl_corner(ix: i32, iy: i32, iz: i32) -> f32 {
    let h = fl_hash(bitcast<u32>(ix) ^ fl_hash(bitcast<u32>(iy) ^ fl_hash(bitcast<u32>(iz) ^ P.u[1].x)));
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// flicker::fade
fn fl_fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// flicker::region_noise: 3-D value noise, the third axis the frame's time cell.
fn fl_noise(nx: f32, ny: f32) -> f32 {
    let x0 = floor(nx);
    let y0 = floor(ny);
    let ix = i32(x0);
    let iy = i32(y0);
    let iz = bitcast<i32>(P.u[1].y);
    let ux = fl_fade(nx - x0);
    let uy = fl_fade(ny - y0);
    let uz = fl_fade(P.f[4].w);
    let ix1 = ix + 1;
    let iy1 = iy + 1;
    let iz1 = iz + 1;
    let c000 = fl_corner(ix, iy, iz);
    let c100 = fl_corner(ix1, iy, iz);
    let c010 = fl_corner(ix, iy1, iz);
    let c110 = fl_corner(ix1, iy1, iz);
    let c001 = fl_corner(ix, iy, iz1);
    let c101 = fl_corner(ix1, iy, iz1);
    let c011 = fl_corner(ix, iy1, iz1);
    let c111 = fl_corner(ix1, iy1, iz1);
    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0v = x00 + (x10 - x00) * uy;
    let y1v = x01 + (x11 - x01) * uy;
    return y0v + (y1v - y0v) * uz;
}

// flicker::luma (unclamped).
fn fl_luma(s: vec3<f32>) -> f32 {
    return 0.2126 * s.x + 0.7152 * s.y + 0.0722 * s.z;
}

// flicker::straight: straight linear colour, 0 where transparent.
fn fl_straight(c: vec4<f32>) -> vec3<f32> {
    let l = rg_lin(c);
    let a = c.w;
    if (a > RG_EPS) {
        return vec3<f32>(l.x / a, l.y / a, l.z / a);
    }
    return vec3<f32>(0.0);
}

// flicker::load: `t` at output pixel p, moved by the jitter (bilinear, transparent outside).
fn fl_load(t: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
    if ((P.u[0].y & 1u) != 0u) {
        return sample_bilinear(t, f32(p.x) + 0.5 - P.f[3].z, f32(p.y) + 0.5 - P.f[3].w);
    }
    return textureLoad(t, p, 0);
}

// flicker::weight: the spatial weight of pixel p with the unflickered sample `sharp`.
fn fl_weight(sharp: vec4<f32>, p: vec2<i32>) -> f32 {
    if (P.u[0].z == 1u) {
        return fl_noise((f32(p.x) + 0.5 - P.f[4].x) * P.f[4].z, (f32(p.y) + 0.5 - P.f[4].y) * P.f[4].z);
    }
    if (P.u[0].z == 2u) {
        return clamp(fl_luma(fl_straight(sharp)), 0.0, 1.0);
    }
    return 1.0;
}

// flicker::pixel: src = the buffer, aux = the blur image (flag 2).
@compute @workgroup_size(16, 16)
fn fl_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let sharp = fl_load(src, p);
    let w = fl_weight(sharp, p);
    var c = sharp;
    if ((P.u[0].y & 2u) != 0u) {
        let bl = fl_load(aux, p);
        c = sharp + (bl - sharp) * w;
    }
    let a = c.w;
    let s = fl_straight(c);
    let ao = a * (1.0 - P.f[3].y * w);
    if (P.u[0].w != 0u) {
        var v = 0.0;
        if (P.u[0].w == 2u) {
            v = ao;
        }
        textureStore(out, p, vec4<f32>(v, v, v, ao));
        return;
    }
    var f = s;
    if ((P.u[0].y & 4u) != 0u) {
        let y = fl_luma(s);
        if (y > 1e-6) {
            let k = exp2(P.f[3].x * log2(y / 0.18));
            f = vec3<f32>(f.x * k, f.y * k, f.z * k);
        }
    }
    let m = vec3<f32>(
        P.f[0].x * f.x + P.f[0].y * f.y + P.f[0].z * f.z,
        P.f[1].x * f.x + P.f[1].y * f.y + P.f[1].z * f.z,
        P.f[2].x * f.x + P.f[2].y * f.y + P.f[2].z * f.z,
    );
    let o = vec3<f32>(s.x + (m.x - s.x) * w, s.y + (m.y - s.y) * w, s.z + (m.z - s.z) * w);
    if (!(ao > RG_EPS)) {
        textureStore(out, p, vec4<f32>(0.0, 0.0, 0.0, max(ao, 0.0)));
        return;
    }
    if (P.u[0].x == 0u) {
        textureStore(out, p, vec4<f32>(o.x * ao, o.y * ao, o.z * ao, ao));
        return;
    }
    textureStore(out, p, vec4<f32>(rg_encode1(o.x) * ao, rg_encode1(o.y) * ao, rg_encode1(o.z) * ao, ao));
}

// flicker::blur_image: src = level l0 (or the buffer), aux = level l0 + 1, each sampled at the
// pixel centre (f[0] = ratios (src x, y, aux x, y)) and mixed by f[1].x.
@compute @workgroup_size(16, 16)
fn fl_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let cx = f32(p.x) + 0.5;
    let cy = f32(p.y) + 0.5;
    let a = sig_bilerp(src, cx * P.f[0].x, cy * P.f[0].y);
    let b = sig_bilerp(aux, cx * P.f[0].z, cy * P.f[0].w);
    textureStore(out, p, a + (b - a) * P.f[1].x);
}
