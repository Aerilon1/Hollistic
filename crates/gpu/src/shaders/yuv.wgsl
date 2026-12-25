// Finished frame → 8-bit BT.709 limited-range 4:2:0 (Y, U, V planes packed 4 bytes per word),
// composited over the comp background: the GPU twin of `Image::to_rgba8_over` followed by
// export's `rgba_to_yuv420`, operation for operation (same order of float operations, the same
// rounding: `as u8` truncation of `x * 255 + 0.5`, `f32::round` half away from zero).
//
// Every product that feeds an add goes through `sep`, and the divisions are
// exact (`unit8`, `div_rn`): Direct3D 12's FXC otherwise fuses the multiplies into the adds (one
// rounding where the CPU rounds twice) and divides less exactly, which put 16-26 % of the bytes
// one level off the CPU's; now every backend should match it byte for byte.

struct YP {
    // width, height, chroma width, Y words
    size: vec4<u32>,
    bg: vec4<f32>,
    // The chroma divisors 1.8556, 1.5748 and their rounded reciprocals, at
    // runtime so the compiler can't fold them.
    div: vec4<f32>,
    // X is 0, which the compiler can't know (see `sep`).
    zero: vec4<u32>,
}

@group(0) @binding(0) var<uniform> Y: YP;
@group(0) @binding(1) var frame: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outw: array<u32>;

// `x`, rounded to f32 and opaque: its bits XOR a uniform zero, so no compiler can
// fuse the operation that made `x` into the one that uses it.
fn sep(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ Y.zero.x);
}

// NaN by its bits: drivers may assume arithmetic never sees NaN.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

// `(c.clamp(0, 1) * 255 + 0.5) as u8`; the CPU's `as u8` turns NaN into 0.
fn q8(c: f32, nan: bool) -> f32 {
    if (nan) {
        return 0.0;
    }
    return floor(sep(clamp(c, 0.0, 1.0) * 255.0) + 0.5);
}

// f32::round for x >= 0 (half away from zero).
fn round_pos(x: f32) -> f32 {
    let f = floor(x);
    return select(f, f + 1.0, x - f >= 0.5);
}

// `p + bg * k`, with the product rounded first.
fn over(p: f32, bg: f32, k: f32) -> f32 {
    return p + sep(bg * k);
}

fn px(x: u32, y: u32) -> vec3<f32> {
    let p = textureLoad(frame, vec2<i32>(i32(x), i32(y)), 0);
    // A NaN alpha makes every channel NaN on the CPU (k is NaN).
    let na = is_nan(p.w);
    let k = select(1.0 - clamp(p.w, 0.0, 1.0), 0.0, na);
    let c = vec3<f32>(q8(over(p.x, Y.bg.x, k), na || is_nan(p.x)), q8(over(p.y, Y.bg.y, k), na || is_nan(p.y)), q8(over(p.z, Y.bg.z, k), na || is_nan(p.z)));
    return vec3<f32>(unit8(c.x), unit8(c.y), unit8(c.z));
}

// `q / 255` correctly rounded for a level `q` in 0..=255, as the CPU's `UNIT8`
// table: in integers, since a GPU's float division may be an ulp or two off (enough to move the
// exact .5 ties of `y8`). For 1 <= q <= 254, `q << s` lies in [256, 508], so the quotient's
// mantissa `m` lies in [2^23, 2^24) and the result is `m * 2^-(23 + s)`.
fn unit8(qf: f32) -> f32 {
    let q = u32(qf);
    if (q == 0u) {
        return 0.0;
    }
    if (q >= 255u) {
        return 1.0;
    }
    let s = 9u - (32u - countLeadingZeros(q));
    let n = (q << s) << 23u;
    let m = n / 255u + select(0u, 1u, n % 255u >= 128u);
    return bitcast<f32>(((127u - s) << 23u) | (m & 0x7fffffu));
}

fn luma(c: vec3<f32>) -> f32 {
    return sep(sep(0.2126 * c.x) + sep(0.7152 * c.y)) + sep(0.0722 * c.z);
}

fn y8(l: f32) -> u32 {
    return u32(clamp(round_pos(16.0 + sep(219.0 * l)), 1.0, 254.0));
}

// Veltkamp's split: `hi` keeps the top 12 bits of `a`, `hi + lo == a` exactly.
fn split(a: f32) -> vec2<f32> {
    let t = sep(4097.0 * a);
    let hi = sep(t - sep(t - a));
    return vec2<f32>(hi, sep(a - hi));
}

// `a * b - p` exactly, for `p` the rounded `a * b` (Dekker's product).
fn prod_err(a: f32, b: f32, p: f32) -> f32 {
    let x = split(a);
    let y = split(b);
    return sep(sep(sep(sep(sep(x.x * y.x) - p) + sep(x.x * y.y)) + sep(x.y * y.x)) + sep(x.y * y.y));
}

// `x / d` correctly rounded, as the CPU divides (`inv` is `1 / d` rounded): a
// GPU's float division may be an ulp off, which moves the chroma's exact .5 ties. `x * inv`,
// then Markstein's correction twice, with the residual `x - q * d` exact by Dekker. Mirrored in
// `yuv.rs` `tests::div_rn`, whose test holds it to Rust's division.
fn div_rn(x: f32, d: f32, inv: f32) -> f32 {
    var q = sep(x * inv);
    for (var i = 0u; i < 2u; i++) {
        let p = sep(q * d);
        let r = sep(sep(x - p) - prod_err(q, d, p));
        q = sep(q + sep(r * inv));
    }
    return q;
}

// `128 + 224 * a / 4`, each step rounded.
fn c8(a: f32) -> u32 {
    return u32(clamp(round_pos(128.0 + sep(sep(224.0 * a) / 4.0)), 1.0, 254.0));
}

// One invocation: 4 chroma samples = 8 × 2 pixels.
@compute @workgroup_size(8, 8)
fn yuv420(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = Y.size.x;
    let h = Y.size.y;
    let cw = Y.size.z;
    if (gid.x * 4u >= cw || gid.y * 2u >= h) {
        return;
    }
    let x0 = gid.x * 8u;
    let cy = gid.y;
    var uw = 0u;
    var vw = 0u;
    var yw = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var q = 0u; q < 4u; q++) {
        // Accumulate in the CPU's order: row 0 left, right; row 1 left, right.
        var a0 = 0.0;
        var a1 = 0.0;
        for (var dy = 0u; dy < 2u; dy++) {
            for (var dx = 0u; dx < 2u; dx++) {
                let x = x0 + q * 2u + dx;
                let c = px(x, cy * 2u + dy);
                let l = luma(c);
                let byte = q * 2u + dx;
                yw[dy * 2u + byte / 4u] |= y8(l) << (8u * (byte % 4u));
                a0 = sep(a0 + div_rn(c.z - l, Y.div.x, Y.div.z));
                a1 = sep(a1 + div_rn(c.x - l, Y.div.y, Y.div.w));
            }
        }
        uw |= c8(a0) << (8u * q);
        vw |= c8(a1) << (8u * q);
    }
    let r0 = (cy * 2u * w + x0) / 4u;
    let r1 = ((cy * 2u + 1u) * w + x0) / 4u;
    outw[r0] = yw[0];
    outw[r0 + 1u] = yw[1];
    outw[r1] = yw[2];
    outw[r1 + 1u] = yw[3];
    let cwords = cw / 4u * (h / 2u);
    let ci = (cy * cw) / 4u + gid.x;
    outw[Y.size.w + ci] = uw;
    outw[Y.size.w + cwords + ci] = vw;
}

// One invocation: 4 chroma samples = 8 × 2 pixels → NV12 (Y plane, then interleaved Cb/Cr plane).
@compute @workgroup_size(8, 8)
fn nv12(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = Y.size.x;
    let h = Y.size.y;
    let cw = Y.size.z;
    if (gid.x * 4u >= cw || gid.y * 2u >= h) {
        return;
    }
    let x0 = gid.x * 8u;
    let cy = gid.y;
    var uv0 = 0u;
    var uv1 = 0u;
    var yw = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var q = 0u; q < 4u; q++) {
        var a0 = 0.0;
        var a1 = 0.0;
        for (var dy = 0u; dy < 2u; dy++) {
            for (var dx = 0u; dx < 2u; dx++) {
                let x = x0 + q * 2u + dx;
                let c = px(x, cy * 2u + dy);
                let l = luma(c);
                let byte = q * 2u + dx;
                yw[dy * 2u + byte / 4u] |= y8(l) << (8u * (byte % 4u));
                a0 = sep(a0 + div_rn(c.z - l, Y.div.x, Y.div.z));
                a1 = sep(a1 + div_rn(c.x - l, Y.div.y, Y.div.w));
            }
        }
        let cb = c8(a0);
        let cr = c8(a1);
        let shift = (q & 1u) * 16u;
        let pair = cb | (cr << 8u);
        if (q < 2u) {
            uv0 |= pair << shift;
        } else {
            uv1 |= pair << shift;
        }
    }
    let r0 = (cy * 2u * w + x0) / 4u;
    let r1 = ((cy * 2u + 1u) * w + x0) / 4u;
    outw[r0] = yw[0];
    outw[r0 + 1u] = yw[1];
    outw[r1] = yw[2];
    outw[r1 + 1u] = yw[3];
    let uvi = Y.size.w + (cy * w + x0) / 4u;
    outw[uvi] = uv0;
    outw[uvi + 1u] = uv1;
}

fn q16(c: f32, nan: bool) -> f32 {
    if (nan) {
        return 0.0;
    }
    return floor(sep(clamp(c, 0.0, 1.0) * 65535.0) + 0.5) / 65535.0;
}

fn px16(x: u32, y: u32) -> vec3<f32> {
    let p = textureLoad(frame, vec2<i32>(i32(x), i32(y)), 0);
    let na = is_nan(p.w);
    let k = select(1.0 - clamp(p.w, 0.0, 1.0), 0.0, na);
    return vec3<f32>(
        q16(over(p.x, Y.bg.x, k), na || is_nan(p.x)),
        q16(over(p.y, Y.bg.y, k), na || is_nan(p.y)),
        q16(over(p.z, Y.bg.z, k), na || is_nan(p.z)),
    );
}

fn y10(l: f32) -> u32 {
    let q = u32(clamp(round_pos(sep(sep(16.0 + sep(219.0 * l)) * 4.0)), 4.0, 1019.0));
    return q << 6u;
}

fn c10(a: f32) -> u32 {
    let q = u32(clamp(round_pos(sep(sep(128.0 + sep(sep(224.0 * a) / 4.0)) * 4.0)), 4.0, 1019.0));
    return q << 6u;
}

// One invocation: 4 chroma samples = 8 × 2 pixels → P010 (10-bit MSB-aligned u16 Y plane,
// then interleaved Cb/Cr u16 plane; Y.size.w holds Y word count = w * h / 2).
@compute @workgroup_size(8, 8)
fn p010(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = Y.size.x;
    let h = Y.size.y;
    let cw = Y.size.z;
    if (gid.x * 4u >= cw || gid.y * 2u >= h) {
        return;
    }
    let x0 = gid.x * 8u;
    let cy = gid.y;
    var uv = array<u32, 4>(0u, 0u, 0u, 0u);
    var yw = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    for (var q = 0u; q < 4u; q++) {
        var a0 = 0.0;
        var a1 = 0.0;
        for (var dy = 0u; dy < 2u; dy++) {
            for (var dx = 0u; dx < 2u; dx++) {
                let x = x0 + q * 2u + dx;
                let c = px16(x, cy * 2u + dy);
                let l = luma(c);
                let col = q * 2u + dx;
                yw[dy * 4u + col / 2u] |= y10(l) << (16u * (col & 1u));
                a0 = sep(a0 + div_rn(c.z - l, Y.div.x, Y.div.z));
                a1 = sep(a1 + div_rn(c.x - l, Y.div.y, Y.div.w));
            }
        }
        uv[q] = c10(a0) | (c10(a1) << 16u);
    }
    let r0 = (cy * 2u * w + x0) / 2u;
    let r1 = ((cy * 2u + 1u) * w + x0) / 2u;
    for (var i = 0u; i < 4u; i++) {
        outw[r0 + i] = yw[i];
        outw[r1 + i] = yw[4u + i];
    }
    let uvi = Y.size.w + (cy * w + x0) / 2u;
    for (var i = 0u; i < 4u; i++) {
        outw[uvi + i] = uv[i];
    }
}
