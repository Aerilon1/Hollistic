// Facet Trace on the GPU (`fx_sig/facet.rs`): a module of its own after the atomics
// prelude (`fx_sig_atomics.wgsl`, integer sums), with the source texture (binding 10) and the
// output storage texture (binding 11). Step for step the CPU stages in
// `effectcraft_effects::facet::cells` (its oracle): same integer predicates, same fixed point,
// same order of float operations.
//
// Buffers are `array<u32>` (floats bit-cast): ro 1-5, rw 6-7, the accumulator at 9.
//   points: (x, y) i32 per point; tris: (v0, v1, v2, border bits) per triangle; bins: tile
//   offsets (tiles + 1) then the list; adjacency: offsets (points + 1) then the list; cell
//   info: (ax, ay, bx, by, fa, fb, shade, centroid pixel index) per cell; cells: rgba per cell.
// Direct3D 12 / FXC: no dynamically indexed vector component is written.

struct FtParams {
    u: array<vec4<u32>, 4>,
    f: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> FP: FtParams;
@group(0) @binding(1) var<storage, read> ft_r1: array<u32>;
@group(0) @binding(2) var<storage, read> ft_r2: array<u32>;
@group(0) @binding(3) var<storage, read> ft_r3: array<u32>;
@group(0) @binding(4) var<storage, read> ft_r4: array<u32>;
@group(0) @binding(5) var<storage, read> ft_r5: array<u32>;
@group(0) @binding(6) var<storage, read_write> ft_w6: array<u32>;
@group(0) @binding(7) var<storage, read_write> ft_w7: array<u32>;
@group(0) @binding(10) var ft_src: texture_2d<f32>;
@group(0) @binding(11) var ft_out: texture_storage_2d<rgba32float, write>;

const FT_NONE: u32 = 0xffffffffu;
const FT_LIMIT: f32 = 65504.0;
const FT_ONE: f32 = 4096.0;

// Point `i` of ro1 (doubled when `dbl`).
fn ft_pt(i: u32) -> vec2<i32> {
    return vec2<i32>(bitcast<i32>(ft_r1[2u * i]), bitcast<i32>(ft_r1[2u * i + 1u]));
}

// cells::covers: one edge, doubled coordinates.
fn ft_edge(u: vec2<i32>, v: vec2<i32>, p: vec2<i32>) -> bool {
    let e = (v.x - u.x) * (p.y - u.y) - (v.y - u.y) * (p.x - u.x);
    return e > 0 || (e == 0 && (v.y > u.y || (v.y == u.y && v.x < u.x)));
}

fn ft_covers(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>, p: vec2<i32>) -> bool {
    return ft_edge(a, b, p) && ft_edge(b, c, p) && ft_edge(c, a, p);
}

// cells::tri_ids. u[0] = (w, h, tile columns, tiles); ro1 points, ro2 tris, ro3 bins; rw6 ids.
@compute @workgroup_size(16, 16, 1)
fn ft_tri_ids(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let tile = (g.y / 16u) * FP.u[0].z + g.x / 16u;
    let list = FP.u[0].w + 1u;
    let p = vec2<i32>(2 * i32(g.x) + 1, 2 * i32(g.y) + 1);
    var id = FT_NONE;
    for (var k = ft_r3[tile]; k < ft_r3[tile + 1u]; k = k + 1u) {
        let t = ft_r3[list + k];
        let a = 2 * ft_pt(ft_r2[4u * t]);
        let b = 2 * ft_pt(ft_r2[4u * t + 1u]);
        let c = 2 * ft_pt(ft_r2[4u * t + 2u]);
        if (ft_covers(a, b, c, p)) {
            id = t;
            break;
        }
    }
    ft_w6[g.y * w + g.x] = id;
}

// cells::jfa_ids' start: seed i (+1) at its pixel. u[0] = (w, h, seeds); ro1 points; rw6 ids.
@compute @workgroup_size(64, 1, 1)
fn ft_jfa_seed(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= FP.u[0].z) {
        return;
    }
    let s = ft_pt(g.x);
    let x = u32(clamp(s.x, 0, i32(w) - 1));
    let y = u32(clamp(s.y, 0, i32(h) - 1));
    ft_w6[y * w + x] = g.x + 1u;
}

fn ft_dist2(x: u32, y: u32, s: vec2<i32>) -> i32 {
    let dx = 2 * i32(x) + 1 - 2 * s.x;
    let dy = 2 * i32(y) + 1 - 2 * s.y;
    return dx * dx + dy * dy;
}

// One Jump Flood pass of step k. u[0] = (w, h, k); ro1 points, ro2 ids in; rw6 ids out.
@compute @workgroup_size(16, 16, 1)
fn ft_jfa(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let k = i32(FP.u[0].z);
    var best_d = 0x7fffffff;
    var best = 0u;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let qx = i32(g.x) + dx * k;
            let qy = i32(g.y) + dy * k;
            if (qx < 0 || qy < 0 || qx >= i32(w) || qy >= i32(h)) {
                continue;
            }
            let id = ft_r2[u32(qy) * w + u32(qx)];
            if (id == 0u) {
                continue;
            }
            let d = ft_dist2(g.x, g.y, ft_pt(id - 1u));
            if (d < best_d || (d == best_d && id < best)) {
                best_d = d;
                best = id;
            }
        }
    }
    ft_w6[g.y * w + g.x] = best;
}

// The cell of pixel i (ids from Jump Flood are +1 when `jfa`).
fn ft_cell(raw: u32, jfa: bool) -> u32 {
    if (jfa) {
        if (raw == 0u) {
            return FT_NONE;
        }
        return raw - 1u;
    }
    return raw;
}

// cells::sums. u[0] = (w, h, jfa ids, cells); ro2 ids; the source; the accumulator (5 sums per
// cell: r, g, b, a in 2^12 fixed point, the count).
@compute @workgroup_size(16, 16, 1)
fn ft_sum(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let c = ft_cell(ft_r2[g.y * w + g.x], FP.u[0].z == 1u);
    if (c >= FP.u[0].w) {
        return;
    }
    let v = textureLoad(ft_src, vec2<i32>(i32(g.x), i32(g.y)), 0);
    at_add(5u * c, at_q(clamp(v.x, -FT_LIMIT, FT_LIMIT), FT_ONE));
    at_add(5u * c + 1u, at_q(clamp(v.y, -FT_LIMIT, FT_LIMIT), FT_ONE));
    at_add(5u * c + 2u, at_q(clamp(v.z, -FT_LIMIT, FT_LIMIT), FT_ONE));
    at_add(5u * c + 3u, at_q(clamp(v.w, -FT_LIMIT, FT_LIMIT), FT_ONE));
    at_add(5u * c + 4u, vec2<u32>(1u, 0u));
}

// cells::mean: round(|sum| / count) by long division (64 bits by 32), × 2^-12, signed.
fn ft_mean(q: vec2<u32>, c: u32) -> f32 {
    if (c == 0u) {
        return 0.0;
    }
    let neg = (q.y & 0x80000000u) != 0u;
    var m = q;
    if (neg) {
        m = at_neg(q);
    }
    let half = c / 2u;
    let lo = m.x + half;
    let hi = m.y + select(0u, 1u, lo < m.x);
    var rem = 0u;
    var quo = 0u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        var bit = 0u;
        if (i < 32u) {
            bit = (hi >> (31u - i)) & 1u;
        } else {
            bit = (lo >> (63u - i)) & 1u;
        }
        rem = (rem << 1u) | bit;
        quo = quo << 1u;
        if (rem >= c) {
            rem = rem - c;
            quo = quo | 1u;
        }
    }
    let v = f32(quo) * (1.0 / FT_ONE);
    return select(v, -v, neg);
}

fn ft_f(buf_word: u32) -> f32 {
    return bitcast<f32>(buf_word);
}

// cells::resolve. u[0] = (cells, fill, palette colours, w); f[0..5] the palette (straight rgb);
// ro3 cell info; rw7 cell colours; the source (Centroid); the accumulator.
@compute @workgroup_size(64, 1, 1)
fn ft_resolve(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= FP.u[0].x) {
        return;
    }
    let n = at_get(5u * i + 4u).x;
    var c = vec4<f32>(ft_mean(at_get(5u * i), n), ft_mean(at_get(5u * i + 1u), n), ft_mean(at_get(5u * i + 2u), n), ft_mean(at_get(5u * i + 3u), n));
    let fill = FP.u[0].y;
    if (fill == 1u) {
        let px = ft_r3[8u * i + 7u];
        let w = FP.u[0].w;
        c = textureLoad(ft_src, vec2<i32>(i32(px % w), i32(px / w)), 0);
    } else if (fill == 3u && c.w > 1e-6) {
        let u = vec3<f32>(c.x / c.w, c.y / c.w, c.z / c.w);
        var best_d = 3.0e38;
        var best = FP.f[0].xyz;
        for (var k = 0u; k < FP.u[0].z; k = k + 1u) {
            let p = FP.f[k].xyz;
            let dr = u.x - p.x;
            let dg = u.y - p.y;
            let db = u.z - p.z;
            let d = dr * dr + dg * dg + db * db;
            if (d < best_d) {
                best_d = d;
                best = p;
            }
        }
        c = vec4<f32>(best.x * c.w, best.y * c.w, best.z * c.w, c.w);
    }
    let shade = ft_f(ft_r3[8u * i + 6u]);
    ft_w7[4u * i] = bitcast<u32>(c.x * shade);
    ft_w7[4u * i + 1u] = bitcast<u32>(c.y * shade);
    ft_w7[4u * i + 2u] = bitcast<u32>(c.z * shade);
    ft_w7[4u * i + 3u] = bitcast<u32>(c.w);
}

fn ft_ptf(i: u32) -> vec2<f32> {
    let p = ft_pt(i);
    return vec2<f32>(f32(p.x), f32(p.y));
}

// cells::seg_dist.
fn ft_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let abx = b.x - a.x;
    let aby = b.y - a.y;
    let apx = p.x - a.x;
    let apy = p.y - a.y;
    let l2 = abx * abx + aby * aby;
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp((apx * abx + apy * aby) / l2, 0.0, 1.0);
    }
    let dx = apx - abx * t;
    let dy = apy - aby * t;
    return sqrt(dx * dx + dy * dy);
}

fn ft_len(d: vec2<f32>) -> f32 {
    return sqrt(d.x * d.x + d.y * d.y);
}

// cells::distances: (to the cell's edges, to its nearest point). `crystals`: ro2 is the
// adjacency, else the triangles.
fn ft_distances(id: u32, p: vec2<f32>, crystals: bool) -> vec2<f32> {
    var de = 3.0e38;
    var dp = 3.0e38;
    if (crystals) {
        let s = ft_ptf(id);
        let ds = (p.x - s.x) * (p.x - s.x) + (p.y - s.y) * (p.y - s.y);
        dp = sqrt(ds);
        let list = FP.u[1].x + 1u;
        for (var k = ft_r2[id]; k < ft_r2[id + 1u]; k = k + 1u) {
            let q = ft_ptf(ft_r2[list + k]);
            let dq = (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y);
            let sx = q.x - s.x;
            let sy = q.y - s.y;
            let len = sqrt(sx * sx + sy * sy);
            if (len > 0.0) {
                de = min(de, max((dq - ds) / (2.0 * len), 0.0));
            }
        }
        return vec2<f32>(de, dp);
    }
    let border = ft_r2[4u * id + 3u];
    for (var k = 0u; k < 3u; k = k + 1u) {
        let a = ft_ptf(ft_r2[4u * id + k]);
        let b = ft_ptf(ft_r2[4u * id + (k + 1u) % 3u]);
        dp = min(dp, ft_len(p - a));
        if ((border & (1u << k)) == 0u) {
            de = min(de, ft_seg(p, a, b));
        }
    }
    return vec2<f32>(de, dp);
}

// cells::coverage.
fn ft_cov(size: f32, d: f32) -> f32 {
    if (size <= 0.0) {
        return 0.0;
    }
    return clamp(size * 0.5 + 0.5 - d, 0.0, 1.0);
}

// cells::styled: cell `id`'s colour at point `p` of its own frame, before Mix. u[0].z crystals,
// u[0].w flags (1 gradient, 2 solid stroke colour); f[0] = (fill opacity, stroke px, dot px,
// mix); f[1] = the solid colour (premultiplied). ro1 points, ro2 tris / adjacency, ro3 cell
// info, ro5 cell colours.
fn ft_styled(id: u32, p: vec2<f32>, src: vec4<f32>) -> vec4<f32> {
    let crystals = FP.u[0].z == 1u;
    var c = vec4<f32>(ft_f(ft_r5[4u * id]), ft_f(ft_r5[4u * id + 1u]), ft_f(ft_r5[4u * id + 2u]), ft_f(ft_r5[4u * id + 3u]));
    let flags = FP.u[0].w;
    if ((flags & 1u) != 0u) {
        let o = 8u * id;
        let a = vec2<f32>(ft_f(ft_r3[o]), ft_f(ft_r3[o + 1u]));
        let b = vec2<f32>(ft_f(ft_r3[o + 2u]), ft_f(ft_r3[o + 3u]));
        let fa = ft_f(ft_r3[o + 4u]);
        let fb = ft_f(ft_r3[o + 5u]);
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let l2 = dx * dx + dy * dy;
        var t = 0.5;
        if (l2 > 0.0) {
            t = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / l2, 0.0, 1.0);
        }
        let f = fa + (fb - fa) * t;
        c = vec4<f32>(c.x * f, c.y * f, c.z * f, c.w);
    }
    let op = FP.f[0].x;
    c = vec4<f32>(c.x * op, c.y * op, c.z * op, c.w * op);
    let stroke = FP.f[0].y;
    let dot = FP.f[0].z;
    if (stroke > 0.0 || dot > 0.0) {
        let d = ft_distances(id, p, crystals);
        var sc = src;
        if ((flags & 2u) != 0u) {
            sc = FP.f[1];
        }
        let k1 = ft_cov(stroke, d.x);
        c = vec4<f32>(c.x + (sc.x - c.x) * k1, c.y + (sc.y - c.y) * k1, c.z + (sc.z - c.z) * k1, c.w + (sc.w - c.w) * k1);
        let k2 = ft_cov(dot, d.y);
        c = vec4<f32>(c.x + (sc.x - c.x) * k2, c.y + (sc.y - c.y) * k2, c.z + (sc.z - c.z) * k2, c.w + (sc.w - c.w) * k2);
    }
    return c;
}

// cells::mix.
fn ft_mix(c: vec4<f32>, src: vec4<f32>) -> vec4<f32> {
    let m = FP.f[0].w;
    return vec4<f32>(src.x + (c.x - src.x) * m, src.y + (c.y - src.y) * m, src.z + (c.z - src.z) * m, src.w + (c.w - src.w) * m);
}

// cells::shade per pixel (the uniforms of ft_styled; u[1].x = points); ro4 ids.
@compute @workgroup_size(16, 16, 1)
fn ft_draw(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let xy = vec2<i32>(i32(g.x), i32(g.y));
    let src = textureLoad(ft_src, xy, 0);
    let id = ft_cell(ft_r4[g.y * w + g.x], FP.u[0].z == 1u);
    if (id == FT_NONE) {
        textureStore(ft_out, xy, src);
        return;
    }
    let p = vec2<f32>(f32(g.x) + 0.5, f32(g.y) + 0.5);
    textureStore(ft_out, xy, ft_mix(ft_styled(id, p, src), src));
}

// contours::id_at. u[0] = (w, h, field w, field h), u[1] = (cell px g, levels,
// colour, 0); ro1 the field's four planes (luma, r, g, b, ×16); rw6 ids.
fn ft_ct_sample(plane: u32, x: u32, y: u32) -> u32 {
    let g = i32(FP.u[1].x);
    let d = 2 * g;
    let fw = FP.u[0].z;
    let fh = FP.u[0].w;
    let nx = 2 * i32(x) + 1 - g;
    let ny = 2 * i32(y) + 1 - g;
    // Floor division (div_euclid for a positive divisor).
    var ix = nx / d;
    if (nx < 0 && ix * d != nx) {
        ix = ix - 1;
    }
    var iy = ny / d;
    if (ny < 0 && iy * d != ny) {
        iy = iy - 1;
    }
    let fx = u32(nx - ix * d);
    let fy = u32(ny - iy * d);
    let x0 = u32(clamp(ix, 0, i32(fw) - 1));
    let x1 = u32(clamp(ix + 1, 0, i32(fw) - 1));
    let y0 = u32(clamp(iy, 0, i32(fh) - 1));
    let y1 = u32(clamp(iy + 1, 0, i32(fh) - 1));
    let base = plane * fw * fh;
    let du = u32(d);
    return ft_r1[base + y0 * fw + x0] * (du - fx) * (du - fy) + ft_r1[base + y0 * fw + x1] * fx * (du - fy)
        + ft_r1[base + y1 * fw + x0] * (du - fx) * fy + ft_r1[base + y1 * fw + x1] * fx * fy;
}

// contours::band.
fn ft_ct_band(v: u32) -> u32 {
    let g = FP.u[1].x;
    let levels = FP.u[1].y;
    let d2 = 4u * g * g;
    var b = 0u;
    for (var k = 1u; k < levels; k = k + 1u) {
        let t = (k * 4080u + levels / 2u) / levels;
        if (v >= t * d2) {
            b = b + 1u;
        }
    }
    return b;
}

@compute @workgroup_size(16, 16, 1)
fn ft_contour_ids(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let levels = FP.u[1].y;
    var id = 0u;
    if (FP.u[1].z == 1u) {
        let r = ft_ct_band(ft_ct_sample(1u, g.x, g.y));
        let gg = ft_ct_band(ft_ct_sample(2u, g.x, g.y));
        let b = ft_ct_band(ft_ct_sample(3u, g.x, g.y));
        id = (r * levels + gg) * levels + b;
    } else {
        id = ft_ct_band(ft_ct_sample(0u, g.x, g.y));
    }
    ft_w6[g.y * w + g.x] = id;
}

// animate::piece_at + piece_colour: the moved cells. The uniforms of ft_styled;
// u[1] = (points, tile columns, the list's start, the pieces' start); ro4 = tile offsets
// (tiles + 1), the list, then 16 words per piece: v0..v2 (x, y quarter pixels, i32), cell, side,
// alpha, shade, the inverse map (6 floats).
@compute @workgroup_size(16, 16, 1)
fn ft_draw_anim(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = FP.u[0].x;
    let h = FP.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let xy = vec2<i32>(i32(g.x), i32(g.y));
    let src = textureLoad(ft_src, xy, 0);
    let tile = (g.y / 16u) * FP.u[1].y + g.x / 16u;
    let list = FP.u[1].z;
    let base = FP.u[1].w;
    var found = false;
    var o = 0u;
    var k = ft_r4[tile + 1u];
    loop {
        if (k <= ft_r4[tile]) {
            break;
        }
        k = k - 1u;
        let q = base + 16u * ft_r4[list + k];
        let a = vec2<i32>(bitcast<i32>(ft_r4[q]), bitcast<i32>(ft_r4[q + 1u]));
        let b = vec2<i32>(bitcast<i32>(ft_r4[q + 2u]), bitcast<i32>(ft_r4[q + 3u])) - a;
        let c = vec2<i32>(bitcast<i32>(ft_r4[q + 4u]), bitcast<i32>(ft_r4[q + 5u])) - a;
        let p = vec2<i32>(4 * i32(g.x) + 2, 4 * i32(g.y) + 2) - a;
        if (ft_covers(vec2<i32>(0, 0), b, c, p)) {
            found = true;
            o = q;
            break;
        }
    }
    if (!found) {
        textureStore(ft_out, xy, ft_mix(vec4<f32>(0.0, 0.0, 0.0, 0.0), src));
        return;
    }
    let cell = ft_r4[o + 6u];
    let alpha = ft_f(ft_r4[o + 8u]);
    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (ft_r4[o + 7u] != 0u) {
        let k2 = ft_f(ft_r4[o + 9u]);
        let op = FP.f[0].x;
        let c = vec4<f32>(ft_f(ft_r5[4u * cell]), ft_f(ft_r5[4u * cell + 1u]), ft_f(ft_r5[4u * cell + 2u]), ft_f(ft_r5[4u * cell + 3u]));
        v = vec4<f32>(c.x * k2 * op, c.y * k2 * op, c.z * k2 * op, c.w * op);
    } else {
        let px = f32(g.x) + 0.5;
        let py = f32(g.y) + 0.5;
        let m = o + 10u;
        let p = vec2<f32>(ft_f(ft_r4[m]) * px + ft_f(ft_r4[m + 1u]) * py + ft_f(ft_r4[m + 2u]), ft_f(ft_r4[m + 3u]) * px + ft_f(ft_r4[m + 4u]) * py + ft_f(ft_r4[m + 5u]));
        v = ft_styled(cell, p, src);
    }
    textureStore(ft_out, xy, ft_mix(vec4<f32>(v.x * alpha, v.y * alpha, v.z * alpha, v.w * alpha), src));
}
