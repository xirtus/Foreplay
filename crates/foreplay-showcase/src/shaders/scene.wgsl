// False in the pipeline for meshes that throw no fragment away (render.rs, CUTOUT_MATS):
// a shader without `discard` lets the GPU test depth first and skip what is hidden.
override CUTOUT: bool = true;
// Sky, terrain and object passes. Prepended with common.wgsl.

// ================================================================== sky
struct SkyOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var o: SkyOut;
    o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.ndc = vec2f(x * 2.0 - 1.0, 1.0 - y * 2.0);
    return o;
}

@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4f {
    let w = g.inv_view_proj * vec4f(i.ndc, 0.5, 1.0);
    let dir = normalize(w.xyz / w.w - g.cam_pos.xyz);
    var c = sky(dir, true);
    if (dir.y < 0.0) {
        c = sky_base(vec3f(dir.x, 0.0, dir.z));
    }
    return vec4f(c, 1.0);
}


// ================================================================== photoscan rock
// CC0 Poly Haven layers (see rocktex.rs): 0 rock_07 (re-tiled scan),
// 1 sandstone_blocks_04, 2 forrest_ground_01. Data = GL normal xy, rough, AO.
@group(0) @binding(10) var t_rock_alb: texture_2d_array<f32>;
@group(0) @binding(11) var t_rock_dat: texture_2d_array<f32>;
@group(0) @binding(12) var s_repeat: sampler;

const ROCK_L0: f32 = 0.0742;   // mean luminance of each albedo layer (linear)
const ROCK_L1: f32 = 0.413;
const ROCK_L2: f32 = 0.252;

struct Tri {
    alb: vec3f,
    dn: vec3f,     // world-space normal offset (add to the geometric normal)
    rough: f32,
    ao: f32,
}

fn tri_plane(layer: i32, uv: vec2f, du: vec2f, dv: vec2f, U: vec3f, V: vec3f, wgt: f32, o: ptr<function, Tri>) {
    let a = textureSampleGrad(t_rock_alb, s_repeat, uv, layer, du, dv).rgb;
    let d = textureSampleGrad(t_rock_dat, s_repeat, uv, layer, du, dv);
    let t = d.xy * 2.0 - 1.0;
    (*o).alb += a * wgt;
    (*o).dn += (U * t.x + V * t.y) * wgt;
    (*o).rough += d.z * wgt;
    (*o).ao += d.w * wgt;
}

// Triplanar sample of one layer at `k` tiles per metre. w = plane weights,
// sg = sign of the normal, gx/gy = screen derivatives of p (gradients are
// explicit so planes with no weight can be skipped).
fn tri_layer(layer: i32, p: vec3f, w: vec3f, sg: vec3f, k: f32, gx: vec3f, gy: vec3f) -> Tri {
    var o: Tri;
    o.alb = vec3f(0.0);
    o.dn = vec3f(0.0);
    o.rough = 0.0;
    o.ao = 0.0;
    if (w.x > 0.02) {
        let U = vec3f(0.0, 0.0, -sg.x);
        tri_plane(layer, vec2f(dot(p, U), -p.y) * k, vec2f(dot(gx, U), -gx.y) * k, vec2f(dot(gy, U), -gy.y) * k, U, vec3f(0.0, 1.0, 0.0), w.x, &o);
    }
    if (w.z > 0.02) {
        let U = vec3f(sg.z, 0.0, 0.0);
        tri_plane(layer, vec2f(dot(p, U), -p.y) * k + 0.37, vec2f(dot(gx, U), -gx.y) * k, vec2f(dot(gy, U), -gy.y) * k, U, vec3f(0.0, 1.0, 0.0), w.z, &o);
    }
    if (w.y > 0.02) {
        let V = vec3f(0.0, 0.0, -sg.y);
        tri_plane(layer, vec2f(p.x, -dot(p, V)) * k + 0.71, vec2f(gx.x, -dot(gx, V)) * k, vec2f(gy.x, -dot(gy, V)) * k, vec3f(1.0, 0.0, 0.0), V, w.y, &o);
    }
    let ws = max(w.x * step(0.02, w.x) + w.y * step(0.02, w.y) + w.z * step(0.02, w.z), 1e-4);
    o.alb /= ws;
    o.dn /= ws;
    o.rough /= ws;
    o.ao /= ws;
    return o;
}

// Photoscan rock surface (FluidFlux "photoscan rock" path): dual-scale
// triplanar albedo/normal, macro variation, sandstone strata, detail normal,
// moss on up-facing ledges, wet darkening and cavity AO.
// kind: 0 boulder / column, 1 escarpment, 2 sea stack, 3 terrain slope.
fn rock_surface(p: vec3f, n: vec3f, base: vec3f, ao_in: f32, wet_in: f32, kind: f32, dist: f32, gx: vec3f, gy: vec3f) -> Surface {
    var bw = pow(abs(n), vec3f(6.0));
    bw /= (bw.x + bw.y + bw.z);
    let sg = select(vec3f(-1.0), vec3f(1.0), n >= vec3f(0.0));
    // macro: whole-tile scale (3.2 m) + broad scale (11 m) of the scan
    let near = tri_layer(0, p, bw, sg, 1.0 / 3.2, gx, gy);
    let broad = tri_layer(0, p + vec3f(31.0, 7.0, 13.0), bw, sg, 1.0 / 11.0, gx, gy);
    let l_near = luminance(near.alb) / ROCK_L0;
    let l_broad = luminance(broad.alb) / ROCK_L0;
    // macro variation layer: cool grey granite <-> warm weathered stone
    let mv = fbm3(p * 0.045, 3);
    let mv2 = vnoise3(p * 0.21);
    let warm = vec3f(0.27, 0.235, 0.19);
    let cool = vec3f(0.18, 0.19, 0.19);
    var c = mix(cool, warm, smoothstep(0.35, 0.7, mv)) * (base / vec3f(0.30, 0.295, 0.28));
    // keep a little of the scan's own hue
    let hue = normalize(near.alb + 1e-4) / normalize(vec3f(0.124, 0.063, 0.034));
    c *= mix(vec3f(1.0), clamp(hue, vec3f(0.6), vec3f(1.6)), 0.12);
    c *= clamp(pow(l_near, 1.6), 0.15, 3.0) * clamp(mix(1.0, l_broad, 0.55), 0.45, 1.7) * (0.75 + 0.5 * mv2);
    var dn = near.dn * 0.9 + broad.dn * 0.5;
    var rough = mix(0.78, near.rough, 0.6);
    var ao = ao_in * mix(1.0, near.ao, 0.8);
    // sandstone strata on steep faces (escarpment / stacks / terrain)
    let vert = 1.0 - abs(n.y);
    if (kind > 0.5) {
        let band = smoothstep(0.45, 0.7, fbm3(vec3f(p.x * 0.02, p.y * 0.12, p.z * 0.02), 3)) * vert;
        if (band > 0.02) {
            let ss = tri_layer(1, p, bw, sg, 1.0 / 6.5, gx, gy);
            let ls = luminance(ss.alb) / ROCK_L1;
            let sc = mix(vec3f(ls), ss.alb / ROCK_L1, 0.15) * mix(cool, warm, 0.45);
            c = mix(c, sc * clamp(l_broad, 0.7, 1.3), band * 0.65);
            dn = mix(dn, ss.dn * 1.2, band * 0.6);
        }
    }
    // detail normal (0.9 m tile), fades out with distance
    let dfade = 1.0 - smoothstep(25.0, 90.0, dist);
    if (dfade > 0.01) {
        let det = tri_layer(0, p + vec3f(5.0, 3.0, 11.0), bw, sg, 1.0 / 0.9, gx, gy);
        dn += det.dn * 0.6 * dfade;
        c *= mix(1.0, clamp(luminance(det.alb) / ROCK_L0, 0.6, 1.5), 0.3 * dfade);
    }
    var nn = normalize(n + dn * 1.35);
    // wetness: falls spray / seeps (baked), the sea line, streaks down the face
    let sea = (1.0 - smoothstep(0.2, 1.6, p.y + (mv2 - 0.5) * 0.6)) * step(-0.5, p.y);
    let streak = smoothstep(0.55, 0.9, vnoise(vec2f(p.x * 0.55 + p.z * 0.45, p.y * 0.035)) * (0.7 + 0.6 * vnoise(vec2f(p.x * 0.08 + p.z * 0.06, 3.0)))) * vert * step(0.5, kind);
    let wet = clamp(max(max(wet_in, sea), streak * 0.55), 0.0, 1.0);
    // moss and soil on up-facing ledges (forest-ground scan, tinted)
    let mn = fbm3(p * 0.18, 3);
    var moss_amt = 0.85;
    if (kind > 2.5) { moss_amt = 0.5; }
    var moss = smoothstep(0.35, 0.75, nn.y + (mn - 0.5) * 0.55) * smoothstep(0.15, 0.8, n.y + 0.35) * moss_amt;
    // humid escarpment: moss and fern mats also creep over the steep faces
    if (kind > 0.5 && kind < 2.5) {
        let patchm = smoothstep(0.5, 0.72, fbm3(p * vec3f(0.07, 0.035, 0.07) + 9.0, 4) + (mn - 0.5) * 0.3);
        moss = max(moss, patchm * smoothstep(-0.5, 0.2, n.y) * 0.8);
    }
    moss *= (1.0 - 0.6 * smoothstep(0.5, 1.0, wet_in)) * step(0.4, p.y);
    if (moss > 0.01) {
        let fg = tri_layer(2, p, bw, sg, 1.0 / 2.2, gx, gy);
        let fl = luminance(fg.alb) / ROCK_L2;
        var mc = mix(vec3f(0.055, 0.085, 0.025), vec3f(0.16, 0.18, 0.06), smoothstep(0.3, 0.75, mn)) * clamp(fl, 0.5, 1.6);
        mc = mix(mc, fg.alb * 0.55, 0.25);
        c = mix(c, mc, moss);
        nn = normalize(mix(nn, normalize(n + fg.dn * 0.6), moss * 0.7));
        rough = mix(rough, 0.95, moss);
    }
    // pale lichen crust on dry rock
    let lich = smoothstep(0.68, 0.8, vnoise3(p * 0.9 + 3.0)) * smoothstep(0.55, 0.75, mv2) * (1.0 - wet) * (1.0 - moss);
    c = mix(c, vec3f(0.42, 0.42, 0.34), lich * 0.35);
    // wet rock: darker, glossier
    c *= mix(1.0, 0.42, wet);
    rough = mix(rough, 0.22, wet);
    // overhang undersides and deep cavities
    ao *= mix(1.0, 0.7, smoothstep(0.0, -0.7, n.y));
    var s: Surface;
    s.albedo = c;
    s.n = nn;
    s.rough = rough;
    s.metal = 0.0;
    s.ao = ao;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.5;
    return s;
}


// How wet a rock is by its colour's alpha: < 2 = its dryness; > 50 = the level of the water it
// stands in, + 100, with a wet band at and below it.
fn rock_wet(p: vec3f, a: f32) -> f32 {
    if (a > 50.0) {
        let lvl = a - 100.0;
        return 1.0 - smoothstep(lvl + 0.15, lvl + 1.3 + vnoise(p.xz * 2.0) * 0.4, p.y);
    }
    return 1.0 - clamp(a, 0.0, 1.0);
}

// RockForge's granite over the scan's broad tones, moss where it stays damp but not washed, and
// Rainline's wet look where the falls run: soaked rock darkens and deepens, and a film of water
// runs down it.
fn stone_surface(p: vec3f, n: vec3f, uv: vec2f, open: f32, wet: f32, px: f32, dist: f32, gx: vec3f, gy: vec3f) -> Surface {
    // the edge of the spray is ragged, and runs down
    let run = fbm3(vec3f(p.x * 0.9, p.y * 0.22, p.z * 0.9), 3);
    let sat = clamp(wet * 1.25 - 0.55 * (1.0 - wet) * (1.0 - run), 0.0, 1.0);
    // the scan carries the broad tones; near by, RockForge's grain, crust and crumbling skin
    var s = rock_surface(p, n, vec3f(0.30, 0.295, 0.28), 1.0, 0.0, 0.0, dist, gx, gy);
    var c = s.albedo;
    var nn = s.n;
    var rough = s.rough;
    let near = 1.0 - smoothstep(12.0, 38.0, dist);
    if (near > 0.0) {
        let k = rock_look(RockAt(p, n, vec3f(0.0, 1.0, 0.0), 1.0, uv.x, uv.y, open, 0u, 5u, max(px, 1e-4),
            0.55 * (1.0 - smoothstep(0.1, 0.5, wet)), 0.0, vec3f(0.1)));
        let grain = mix(vec3f(luminance(k.albedo)), k.albedo, 0.55) * 1.6;
        c = mix(c, grain, 0.65 * near);
        nn = normalize(mix(nn, nn * 0.6 + k.normal * 1.1, near));
        rough = mix(rough, k.rough, 0.6 * near);
    }
    c *= 0.92 + 0.45 * uv.x;
    let crack = smoothstep(0.85, 0.35, open);
    c *= mix(vec3f(1.0), vec3f(0.40, 0.36, 0.31), crack);
    // green on damp ledges the water does not scour
    let damp = smoothstep(0.02, 0.25, wet) * (1.0 - smoothstep(0.55, 0.9, sat));
    let slime = damp * smoothstep(0.35, 0.65, fbm3(p * 0.55 + 4.0, 4) + 0.25 * n.y);
    c = mix(c, vec3f(0.050, 0.062, 0.020) * (0.7 + 0.6 * run), slime * 0.75);
    c = wet_albedo(c, sat, 4.0, 0.78);
    // water film: smooth over the grain, rippled as it runs
    let film = smoothstep(0.45, 0.95, sat) * (0.55 + 0.45 * smoothstep(0.35, 0.6, run));
    let t = g.cam_pos.w;
    let flow = vec3f(vnoise(vec2f(p.x * 5.0 + p.z * 4.0, p.y * 1.4 + t * 3.0)) - 0.5, 0.0, vnoise(vec2f(p.x * 5.0 - p.z * 4.0 + 17.0, p.y * 1.4 + t * 3.0)) - 0.5);
    nn = normalize(mix(nn, normalize(mix(n, nn, 0.45) + flow * 0.30), film));
    rough = mix(mix(rough, 0.45, sat), 0.13, film);
    s.albedo = c;
    s.n = nn;
    s.rough = rough;
    s.ao = mix(open, 1.0, 0.15);
    s.spec = 0.5;
    return s;
}

// Basalt columns. Every fracture that ran down them stopped and started again, and left a band:
// 0.14 of a column's width high (Goehring and Morris 2008). uv.x is another number for each column.
fn basalt_surface(p: vec3f, n: vec3f, uv: vec2f, open: f32, px: f32, dist: f32) -> Surface {
    let k = rock_look(RockAt(p, n, vec3f(0.0, 1.0, 0.0), max(p.y, 0.0), uv.x, uv.y, open, 3u, 1u + u32(uv.x * 40.0), max(px, 1e-4),
        0.55 * smoothstep(1.5, 5.0, p.y), 0.0, vec3f(0.1)));
    // out in the weather for long: paler and greyer than a fresh stone, with rust in places
    let rust = smoothstep(0.50, 0.68, fbm3(p * vec3f(0.5, 0.16, 0.5) + 21.0, 4));
    var c = mix(vec3f(luminance(k.albedo)) * vec3f(1.0, 0.985, 0.95), k.albedo, 0.25 + 0.75 * rust) * (1.75 + 0.9 * uv.x);
    var nn = k.normal;
    var rough = k.rough;
    let side = 1.0 - smoothstep(0.35, 0.7, abs(n.y));
    let high = 0.12 * (0.8 + 0.4 * fract(uv.x * 13.0));
    // the bands wander, and are not the same on two sides of a column
    let q = p.y / high + 1.3 * vnoise3(vec3f(p.x, p.y * 1.7, p.z) * 1.1) + 7.0 * uv.x + 1.7 * n.x + 2.9 * n.z;
    let at = fract(q);
    let clear = side * (1.0 - smoothstep(0.15, 0.5, px / high)) * (0.4 + 0.6 * hash12(vec2f(floor(q), uv.x * 91.0)));
    let step_ = smoothstep(0.0, 0.14, at) * (1.0 - smoothstep(0.80, 1.0, at));
    c *= 1.0 - 0.34 * clear * (1.0 - step_);
    nn = normalize(nn + vec3f(0.0, 0.30, 0.0) * clear * (smoothstep(0.78, 1.0, at) - (1.0 - smoothstep(0.0, 0.16, at))));
    // birds sit on the highest tops, and rain draws it down the sides a little
    let bird = smoothstep(9.0, 15.0, p.y) * smoothstep(0.60, 0.72, fbm3(p * vec3f(0.9, 0.25, 0.9) + 33.0, 4)) * mix(0.35, 1.0, smoothstep(0.5, 0.8, n.y));
    c = mix(c, vec3f(0.42, 0.41, 0.37), 0.55 * bird);
    // turf on tops that lie high, green in the damp joints, black weed and lichen by the sea
    let mn = fbm3(p * 0.6 + 4.0, 4);
    let turf = smoothstep(0.55, 0.8, n.y) * smoothstep(0.40, 0.56, mn + 0.12 * smoothstep(6.0, 16.0, p.y)) * smoothstep(3.0, 7.0, p.y);
    let damp = side * smoothstep(0.62, 0.35, open) * smoothstep(0.45, 0.65, mn) * smoothstep(2.0, 5.0, p.y);
    c = mix(c, mix(vec3f(0.050, 0.068, 0.020), vec3f(0.125, 0.130, 0.048), smoothstep(0.3, 0.7, fbm3(p * 5.0, 3))), max(0.92 * turf, 0.55 * damp));
    rough = mix(rough, 0.95, max(turf, damp));
    let wave = p.y + 0.9 * (fbm3(p * 0.7, 3) - 0.5);
    let gold = smoothstep(1.7, 2.3, wave) * (1.0 - smoothstep(3.0, 4.6, wave)) * smoothstep(0.52, 0.64, fbm3(p * 4.3 + 8.0, 4));
    c = mix(c, vec3f(0.33, 0.20, 0.035), 0.55 * gold);
    c = mix(c, vec3f(0.018, 0.019, 0.017), 0.75 * smoothstep(1.9, 1.1, wave) * smoothstep(-0.6, 0.2, wave));
    c = mix(c, vec3f(0.050, 0.058, 0.022), 0.7 * smoothstep(0.3, -0.5, wave));
    let wet = smoothstep(1.2, 0.3, wave);
    rough = mix(rough, 0.28, wet);
    var s: Surface;
    s.albedo = c * mix(1.0, 0.72, wet);
    s.n = nn;
    s.rough = rough;
    s.ao = mix(open, 1.0, 0.1);
    s.spec = 0.5;
    return s;
}

// ================================================================== land textures
// groundtex.rs: 0 painted lawn (1.6 m tile), 1 sand (1.2 m), 2 bark_willow,
// 3 limestone paving (4.8 m, axis-aligned rows).
// Data = GL normal xy, rough, AO / relative height (same packing as rock).
@group(0) @binding(13) var t_ground_alb: texture_2d_array<f32>;
@group(0) @binding(14) var t_ground_dat: texture_2d_array<f32>;

struct GS {
    alb: vec3f,
    dn: vec3f,    // world-space normal offset (horizontal)
    rough: f32,
    h: f32,       // AO / relative height
}

fn rot2(a: f32) -> mat2x2f {
    let c = cos(a);
    let s = sin(a);
    return mat2x2f(vec2f(c, s), vec2f(-s, c));
}

fn land_fetch(src: i32, layer: i32, uv: vec2f, du: vec2f, dv: vec2f) -> array<vec4f, 2> {
    if (src == 0) {
        return array<vec4f, 2>(textureSampleGrad(t_ground_alb, s_repeat, uv, layer, du, dv), textureSampleGrad(t_ground_dat, s_repeat, uv, layer, du, dv));
    }
    return array<vec4f, 2>(textureSampleGrad(t_rock_alb, s_repeat, uv, layer, du, dv), textureSampleGrad(t_rock_dat, s_repeat, uv, layer, du, dv));
}

// Sample of a land layer (src 0 = ground array, 1 = rock array) at `tile`
// metres per repeat: top-down, rotated by `a` (breaks the grid of repeats),
// plus side projections on slopes so hillsides do not smear.
fn land_tex(src: i32, layer: i32, p: vec3f, n: vec3f, tile: f32, a: f32, off: vec2f, gx: vec3f, gy: vec3f) -> GS {
    var bw = pow(abs(n), vec3f(4.0));
    bw /= (bw.x + bw.y + bw.z);
    var o: GS;
    o.alb = vec3f(0.0);
    o.dn = vec3f(0.0);
    o.rough = 0.0;
    o.h = 0.0;
    var ws = 0.0;
    if (bw.y > 0.03) {
        let r = rot2(a);
        let f = land_fetch(src, layer, r * p.xz / tile + off, r * gx.xz / tile, r * gy.xz / tile);
        let t = f[1].xy * 2.0 - 1.0;
        let w = transpose(r) * vec2f(t.x, -t.y);
        o.alb += f[0].rgb * bw.y;
        o.dn += vec3f(w.x, 0.0, w.y) * bw.y;
        o.rough += f[1].z * bw.y;
        o.h += f[1].w * bw.y;
        ws += bw.y;
    }
    let sg = select(vec3f(-1.0), vec3f(1.0), n >= vec3f(0.0));
    if (bw.x > 0.03) {
        let U = vec3f(0.0, 0.0, -sg.x);
        let f = land_fetch(src, layer, vec2f(dot(p, U), -p.y) / tile + off.yx, vec2f(dot(gx, U), -gx.y) / tile, vec2f(dot(gy, U), -gy.y) / tile);
        let t = f[1].xy * 2.0 - 1.0;
        o.alb += f[0].rgb * bw.x;
        o.dn += (U * t.x + vec3f(0.0, 1.0, 0.0) * t.y) * bw.x;
        o.rough += f[1].z * bw.x;
        o.h += f[1].w * bw.x;
        ws += bw.x;
    }
    if (bw.z > 0.03) {
        let U = vec3f(sg.z, 0.0, 0.0);
        let f = land_fetch(src, layer, vec2f(dot(p, U), -p.y) / tile + off + 0.37, vec2f(dot(gx, U), -gx.y) / tile, vec2f(dot(gy, U), -gy.y) / tile);
        let t = f[1].xy * 2.0 - 1.0;
        o.alb += f[0].rgb * bw.z;
        o.dn += (U * t.x + vec3f(0.0, 1.0, 0.0) * t.y) * bw.z;
        o.rough += f[1].z * bw.z;
        o.h += f[1].w * bw.z;
        ws += bw.z;
    }
    ws = max(ws, 1e-4);
    o.alb /= ws;
    o.dn /= ws;
    o.rough /= ws;
    o.h /= ws;
    return o;
}

fn gs_mix(a: GS, b: GS, t: f32) -> GS {
    var o: GS;
    o.alb = mix(a.alb, b.alb, t);
    o.dn = mix(a.dn, b.dn, t);
    o.rough = mix(a.rough, b.rough, t);
    o.h = mix(a.h, b.h, t);
    return o;
}

// Two rotated, offset scales blended by a noise field with a height-aware
// edge: no visible repeat at any distance.
fn land_layer(src: i32, layer: i32, p: vec3f, n: vec3f, tile: f32, gx: vec3f, gy: vec3f, seed: f32) -> GS {
    let xz = p.xz;
    let b = land_tex(src, layer, p, n, tile * 2.63, 2.3 + seed, vec2f(0.57, 0.29) + seed, gx, gy);
    // far away both scales are mip-averaged: one sample does
    if (length(g.cam_pos.xyz - p) > 140.0) {
        return b;
    }
    let a = land_tex(src, layer, p, n, tile, 0.6 + seed, vec2f(0.13, 0.71) * seed, gx, gy);
    let nf = vnoise(xz * 0.23 + seed * 7.0) * 0.65 + vnoise(xz * 0.061 + seed * 3.0) * 0.35;
    let w = smoothstep(-0.12, 0.12, nf - 0.5 + (b.h - a.h) * 0.35);
    return gs_mix(a, b, w);
}

// Limestone paving (groundtex layer 3) in world xz, rows along +x. Albedo is
// broken up at street scale (sun-bleached / damp / grimy patches) so the 4.8 m
// repeat never reads; normals fade with distance like the other land layers.
fn paving(p: vec3f, gx: vec3f, gy: vec3f, dist: f32) -> GS {
    let uv = p.xz / 4.8;
    let a = textureSampleGrad(t_ground_alb, s_repeat, uv, 3, gx.xz / 4.8, gy.xz / 4.8);
    let d = textureSampleGrad(t_ground_dat, s_repeat, uv, 3, gx.xz / 4.8, gy.xz / 4.8);
    let t = d.xy * 2.0 - 1.0;
    var o: GS;
    let big = fbm2(p.xz * 0.045 + 21.0, 3);
    let mid = vnoise(p.xz * 0.31 + 4.0);
    let bleach = mix(vec3f(0.86, 0.85, 0.83), vec3f(1.1, 1.08, 1.04), smoothstep(0.3, 0.75, big));
    let damp = 1.0 - 0.18 * smoothstep(0.62, 0.85, mid);
    o.alb = a.rgb * bleach * damp;
    o.dn = vec3f(t.x, 0.0, -t.y) * (1.0 - smoothstep(25.0, 90.0, dist));
    o.rough = clamp(d.z + 0.1 * (1.0 - damp) - 0.05 * smoothstep(0.4, 0.8, big), 0.2, 1.0);
    o.h = d.w;
    return o;
}

// Macro grass tone (linear albedo) shared by the terrain and the blades so
// the near groundcover melts into the far texture.
fn grass_tone(xz: vec2f) -> vec3f {
    let m1 = fbm2(xz * 0.011, 4);
    let m2 = fbm2(xz * 0.047 + 3.0, 3);
    let m3 = vnoise(xz * 0.19);
    let m4 = fbm2(xz * 0.13 + 11.0, 2);
    let lush = vec3f(0.084, 0.128, 0.046);
    let mid = vec3f(0.122, 0.148, 0.062);
    let dry = vec3f(0.185, 0.168, 0.094);
    var c = mix(lush, mid, smoothstep(0.25, 0.75, m1));
    c = mix(c, dry, smoothstep(0.55, 0.85, m2) * 0.8);
    // clump-scale mottling: darker thick patches, paler thin ones
    c *= (0.72 + 0.5 * smoothstep(0.2, 0.8, m4)) * (0.88 + 0.24 * m3);
    return c;
}

fn lawn_mean() -> vec3f {
    return textureSampleLevel(t_ground_alb, s_repeat, vec2f(0.5), 0, 12.0).rgb;
}

// Height the rendered terrain mesh actually has (every 2nd texel, split
// along the b-c diagonal like render.rs), so blades sit on the surface.
fn terrain_mesh_h(xz: vec2f) -> f32 {
    let f = (xz + g.extent.xy) / (g.extent.z * 2.0);
    let i = vec2i(floor(f));
    let t = fract(f);
    let a = height_texel(i * 2);
    let b = height_texel((i + vec2i(1, 0)) * 2);
    let c = height_texel((i + vec2i(0, 1)) * 2);
    let d = height_texel((i + vec2i(1, 1)) * 2);
    if (t.x + t.y < 1.0) {
        return a + (b - a) * t.x + (c - a) * t.y;
    }
    return d + (c - d) * (1.0 - t.x) + (b - d) * (1.0 - t.y);
}

// ================================================================== terrain
struct TOut {
    @builtin(position) @invariant pos: vec4f, // drawn twice: depth, then colour
    @location(0) world: vec3f,
}

@vertex
fn vs_terrain(@location(0) p: vec3f) -> TOut {
    var o: TOut;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    return o;
}

@vertex
fn vs_terrain_shadow(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return g.shadow_mat * vec4f(p, 1.0);
}

fn cobble(p: vec2f) -> vec3f {
    // returns x = mortar mask (1 = stone), y = stone tint var, z = bump
    let v = voronoi(p * 3.2);
    let stone = smoothstep(0.02, 0.07, v.y);
    let tint = hash12(v.zw);
    return vec3f(stone, tint, (1.0 - v.x) * stone);
}

// Beach swash at sand elevation y (m above still water): x = water sheet
// cover, y = recent wetting, z = foam (uprush front + lace at the run-up
// mark). Each swash cycle (~9.5 s, phase drifting along the shore) rushes up
// fast to its own maximum and drains back slowly.
fn beach_swash(xz: vec2f, y: f32, t: f32) -> vec3f {
    let n1 = vnoise(xz * 0.03 + vec2f(3.1, 1.7));
    let n2 = vnoise(xz * 0.09 + vec2f(-t * 0.015, 2.0));
    let ph = t * 0.105 + n1 * 1.1 + n2 * 0.3;
    let c = fract(ph);
    let k = floor(ph);
    let rmax = 0.16 + 0.26 * vnoise(vec2f(k * 1.37, 0.5) + xz * 0.015);
    var eta: f32;
    if (c < 0.28) {
        eta = rmax * sin(c / 0.28 * 1.5708);
    } else {
        eta = rmax * (1.0 - smoothstep(0.28, 0.9, c)) - 0.05 * smoothstep(0.6, 0.9, c);
    }
    let depth = eta - y;
    let sheet = smoothstep(0.0, 0.02, depth);
    let lace = smoothstep(0.42, 0.78, vnoise(xz * 3.3 + vec2f(k * 7.1, 0.0)) * 0.55 + vnoise(xz * 10.0 - vec2f(0.0, k * 3.3)) * 0.45);
    let fe = (y - eta) / 0.012;
    let front = exp(-fe * fe) * (1.0 - smoothstep(0.22, 0.36, c)) * (0.5 + 0.5 * lace);
    let film = sheet * lace * 0.35 * (1.0 - smoothstep(0.25, 0.7, c));
    let me = (y - rmax) / 0.008;
    let mark = exp(-me * me) * smoothstep(0.25, 0.35, c) * (1.0 - smoothstep(0.5, 1.0, c)) * lace;
    let wet = smoothstep(rmax + 0.015, rmax - 0.02, y) * mix(1.0, 0.55, smoothstep(0.35, 1.0, c));
    return vec3f(sheet, max(wet, sheet), clamp(front + film + mark * 0.8, 0.0, 1.0));
}

// Trodden earth with loose stones, the same as on the dirt roads (foreplay-causeway).
fn bare_earth(p: vec3f, n: vec3f, px: f32, stony: f32) -> GS {
    let q = p.xz;
    let lay = vnoise(q * 0.9 + 3.0);
    let earth = mix(vec3f(0.200, 0.126, 0.072), vec3f(0.305, 0.212, 0.132), 0.25 + 0.5 * lay);
    let e = max(px, 0.0015);
    let b = gravel_bed(q, px, 0.030, stony, 0.25, earth, 3u);
    let bx = gravel_bed(q + vec2f(e, 0.0), px, 0.030, stony, 0.25, earth, 3u);
    let bz = gravel_bed(q + vec2f(0.0, e), px, 0.030, stony, 0.25, earth, 3u);
    var o: GS;
    o.alb = b.c;
    o.dn = vec3f(b.h - bx.h, 0.0, b.h - bz.h) / e;
    o.rough = b.rough;
    o.h = clamp(0.7 + b.h * 40.0, 0.3, 1.0);
    return o;
}

// What a river leaves on its bank: hand-sized stones in the earth, thick where the water is quick.
fn shingle(p: vec3f, px: f32, under: GS, share: f32) -> GS {
    let q = p.xz;
    let e = max(px, 0.003);
    let b = gravel_bed(q, px, 0.085, share, 0.45, under.alb, 11u);
    let bx = gravel_bed(q + vec2f(e, 0.0), px, 0.085, share, 0.45, under.alb, 11u);
    let bz = gravel_bed(q + vec2f(0.0, e), px, 0.085, share, 0.45, under.alb, 11u);
    var o = under;
    o.alb = b.c;
    o.dn = under.dn * 0.5 + vec3f(b.h - bx.h, 0.0, b.h - bz.h) / e;
    o.rough = b.rough;
    o.h = clamp(0.6 + b.h * 14.0, 0.25, 1.0);
    return o;
}

// foreplay-soil's surface as a layer of this terrain (its normal as a tilt from `n`).
fn own_soil(s: SoilSurface, n: vec3f) -> GS {
    var o: GS;
    o.alb = s.albedo;
    o.dn = s.normal - n;
    o.rough = s.rough;
    o.h = s.cavity;
    return o;
}

@fragment
fn fs_terrain(i: TOut) -> @location(0) vec4f {
    let p = i.world;
    let gx = dpdx(p);
    let gy = dpdy(p);
    let xz = p.xz;
    var n = terrain_n(xz);
    let v = normalize(g.cam_pos.xyz - p);
    let dist = length(g.cam_pos.xyz - p);
    let m = masks_at(xz);
    let slope = 1.0 - n.y;

    // macro variation
    let macro2 = fbm2(xz * 0.07 + 3.0, 3);
    let micro = vnoise(xz * 1.7) * 0.5 + vnoise(xz * 5.3) * 0.5;

    // detail normal (fades with distance); land uses its texture normals instead
    let dfade = 1.0 - smoothstep(60.0, 400.0, dist);
    var dn = vec3f(0.0);
    if (p.y < 0.35) {
        let e = 0.15;
        let hb = fbm2(xz * 0.9, 3);
        let hx = fbm2((xz + vec2f(e, 0.0)) * 0.9, 3);
        let hz = fbm2((xz + vec2f(0.0, e)) * 0.9, 3);
        dn = vec3f(-(hx - hb) / e, 0.0, -(hz - hb) / e) * 0.35 * dfade;
    }

    // --- materials
    // sea-floor rock tint
    let strata = sin(p.y * 2.2 + fbm2(xz * 0.05, 2) * 6.0) * 0.5 + 0.5;
    let rock = mix(vec3f(0.11, 0.10, 0.09), vec3f(0.24, 0.21, 0.18), strata * 0.5 + micro * 0.4);

    var albedo: vec3f;
    var rough = 0.92;
    var spec = 0.5;
    var nn = normalize(n + dn);
    var ao = 1.0;
    var sand_w = 0.0;

    if (p.y < 0.35) {
        // sea floor: sand with ripples, scattered weed/rock
        let rip = sin(dot(xz, vec2f(0.55, 0.85)) * 3.0 + vnoise(xz * 0.3) * 6.0);
        nn = normalize(n + vec3f(0.08 * rip, 0.0, 0.06 * rip) * dfade + dn * 0.6);
        let weed = smoothstep(0.6, 0.8, fbm2(xz * 0.03 + 11.0, 4)) * smoothstep(-1.0, -3.0, p.y);
        albedo = mix(vec3f(0.86, 0.78, 0.60), vec3f(0.70, 0.63, 0.48), macro2);
        albedo = mix(albedo, vec3f(0.12, 0.16, 0.06), weed * 0.7);
        albedo = mix(albedo, rock * 1.6, smoothstep(0.35, 0.7, slope));
        rough = 0.85;
        sand_w = (1.0 - smoothstep(0.35, 0.7, slope)) * (1.0 - weed);
        // the sand of the beach goes on into the sea and only grows pale out there
        let dry = smoothstep(-0.8, 0.15, p.y + (macro2 - 0.5) * 0.8 * smoothstep(0.35, -0.2, p.y)) * sand_w;
        if (dry > 0.01) {
            let sd = land_layer(0, 1, p, n, 1.2, gx, gy, 0.4);
            albedo = mix(albedo, sd.alb * (0.92 + 0.16 * macro2) * vec3f(0.67, 0.652, 0.628), dry);
            nn = normalize(mix(nn, normalize(n + sd.dn * 0.9 * (1.0 - smoothstep(30.0, 160.0, dist))), dry));
            rough = mix(rough, 0.35, dry * smoothstep(-0.1, 0.2, p.y));
        }
    } else {
        // land: textured lawn / forest litter / dirt / sand with macro tone,
        // height-blended transitions and detail normals that fade with distance
        let limestone_coast = g.dome0.w;
        var beach = (1.0 - limestone_coast) * (1.0 - smoothstep(1.4, 3.2, p.y + (macro2 - 0.5) * 0.8)) * (1.0 - smoothstep(0.25, 0.45, slope));
        let over = over_water(xz);
        // the bed of a river that is still well over the sea is no beach, however deep it is
        if (over < 20.0) { beach *= 1.0 - smoothstep(0.7, 2.2, p.y - over); }
        // damp sand: how far up the water has crept is never one level
        let creep = (vnoise(xz * 0.22 + 5.0) - 0.5) * 0.34 + (vnoise(xz * 1.3) - 0.5) * 0.10;
        let wet = 1.0 - smoothstep(0.30, 0.95, p.y + creep);
        var rocky = smoothstep(mix(0.44, 0.28, limestone_coast), 0.66, slope + (macro2 - 0.5) * mix(0.15, 0.24, limestone_coast));
        rocky = max(rocky, limestone_coast * (1.0 - smoothstep(0.5, 3.6, p.y)) * (0.62 + 0.31 * macro2));
        // the tiered boulder cascade under the falls: its ledges are bare rock
        let cb = min(min(xz.x - CASCADE_BOX.x, CASCADE_BOX.z - xz.x), min(xz.y - CASCADE_BOX.y, CASCADE_BOX.w - xz.y));
        rocky = max(rocky, smoothstep(0.0, 3.0, cb) * smoothstep(CASCADE_Y.x, CASCADE_Y.x + 1.0, p.y) * (1.0 - smoothstep(CASCADE_Y.y, CASCADE_Y.y + 1.5, p.y)));
        let nscale = 1.0 - smoothstep(30.0, 160.0, dist);
        let soil_px = max(length(gx), length(gy));
        let soil_near = 1.0 - smoothstep(18.0, 34.0, dist);
        // lawn
        // layer weights first, so layers with no weight are never sampled
        let wf0 = clamp(m.a * 0.95, 0.0, 1.0);
        let wd0 = clamp(smoothstep(0.3, 0.46, slope) * 0.5 + smoothstep(0.62, 0.8, fbm2(xz * 0.09 + 5.0, 3)) * 0.35 * (1.0 - wf0), 0.0, 1.0);
        var gm: GS;
        // lawn
        let open = rocky < 0.98;
        if (wf0 < 0.99 && open) {
            let lw = land_layer(0, 0, p, n, 1.6, gx, gy, 0.0);
            let lmean = lawn_mean();
            let tone = grass_tone(xz);
            var grass_c = lw.alb / max(lmean, vec3f(0.01)) * tone;
            // broad luminance breakup (thin / thick sward, soil showing) so the
            // middle distance is not a flat colour once the blades mip out
            let br = land_tex(1, 2, p, n, 9.5, 1.1, vec2f(0.3, 0.8), gx, gy);
            let br2 = land_tex(0, 0, p, n, 6.1, 2.7, vec2f(0.6, 0.1), gx, gy);
            let brk = clamp(luminance(br.alb) / ROCK_L2, 0.55, 1.5) * clamp(luminance(br2.alb) / max(luminance(lmean), 0.01), 0.6, 1.4);
            grass_c *= mix(1.0, brk, 0.55 + 0.3 * (1.0 - nscale));
            // keep some of the painted hue (yellow tips, straw) in the near field
            grass_c = mix(grass_c, lw.alb * luminance(tone) / max(luminance(lmean), 0.01), 0.25);
            gm = lw;
            albedo = grass_c;
        }
        // forest floor: the photoscan litter, darker and browner in the tropics
        if (wf0 > 0.01 && open) {
            var fl = land_layer(1, 2, p, n, 2.4, gx, gy, 1.7);
            var forest_c = fl.alb * vec3f(0.62, 0.52, 0.40) * (0.8 + 0.3 * macro2);
            // near the eye it is real layers: moss, single leaves, humus and clods
            if (soil_near > 0.0) {
                let so = soil_forest_floor(p, n, soil_px, 0.35 + 0.4 * macro2);
                let own = own_soil(so, n);
                fl = gs_mix(fl, own, soil_near);
                forest_c = mix(forest_c, own.alb, soil_near);
            }
            var wf = wf0;
            if (wf0 < 0.99) {
                wf = smoothstep(0.0, 1.0, clamp(wf + (fl.h - gm.h) * 0.6 * wf * (1.0 - wf) * 4.0, 0.0, 1.0));
                gm = gs_mix(gm, fl, wf);
                albedo = mix(albedo, forest_c, wf);
            } else {
                gm = fl;
                albedo = forest_c;
            }
        }
        // bare earth: litter scan desaturated toward red-brown laterite (also paths)
        // the painted masks are smooth; trodden ground and thrown gravel end in tongues and specks
        var path = clamp(m.b, 0.0, 1.0);
        var verge = clamp(m.r, 0.0, 1.0);
        if ((path > 0.01 && path < 0.99) || (verge > 0.01 && verge < 0.99)) {
            let torn = (vnoise(xz * 0.7) - 0.5) * 0.7 + (vnoise(xz * 2.9 + 7.0) - 0.5) * 0.5 + (gm.h - 0.5) * 0.5;
            path = smoothstep(0.42, 0.78, path + torn * 4.0 * path * (1.0 - path));
            verge = smoothstep(0.42, 0.78, verge + torn * 4.0 * verge * (1.0 - verge));
        }
        var dirt_c = vec3f(0.3, 0.22, 0.15);
        if ((wd0 > 0.01 && open) || path > 0.01 || verge > 0.01) {
            var fd = land_layer(1, 2, p * 1.3 + 17.0, n, 2.0, gx * 1.3, gy * 1.3, 3.1);
            dirt_c = mix(vec3f(luminance(fd.alb)), fd.alb, 0.3) * vec3f(1.14, 0.90, 0.68) * (0.85 + 0.3 * micro);
            if (soil_near > 0.0) {
                let own = bare_earth(p, n, soil_px, 0.10 + 0.30 * verge + 0.25 * macro2);
                fd = gs_mix(fd, own, soil_near);
                dirt_c = mix(dirt_c, own.alb, soil_near);
            }
            let wd2 = smoothstep(0.0, 1.0, clamp(wd0 + (fd.h - gm.h) * 0.5 * wd0 * (1.0 - wd0) * 4.0, 0.0, 1.0));
            // a trodden path or a road's shoulder is earth all through, without the lie of the grass
            let bare_w = max(wd2, max(path, verge));
            albedo = mix(albedo, dirt_c, bare_w);
            gm = gs_mix(gm, fd, bare_w);
        }
        // the banks of lake, pool and river: bare earth and washed stones up to where the grass can
        // hold, soaked and dark at the water, silt under it
        var bank = 0.0;
        var soak = 0.0;
        if (over < 3.0) {
            let ragged = over + (fbm2(xz * 0.35 + 9.0, 2) - 0.5) * 0.7 + (vnoise(xz * 2.3) - 0.5) * 0.22;
            bank = 1.0 - smoothstep(0.55, 0.85, ragged);
            soak = 1.0 - smoothstep(0.03, 0.34, over + (vnoise(xz * 1.1 + 4.0) - 0.5) * 0.22);
            var own = gm;
            own.alb = dirt_c;
            // stones lie where the current is quick enough to take the earth away
            let washed = smoothstep(0.30, 0.55, fbm2(xz * 0.11 + 31.0, 2));
            let share = mix(0.30, 0.95, washed) * (1.0 - 0.5 * smoothstep(0.35, 0.95, over));
            own.alb = mix(own.alb * vec3f(0.80, 0.84, 0.86), vec3f(0.25, 0.235, 0.21), share * 0.75) * (0.85 + 0.3 * micro);
            if (soil_near > 0.0) {
                let near = shingle(p, soil_px, bare_earth(p, n, soil_px, 0.5 + 0.4 * washed), share);
                own = gs_mix(own, near, soil_near);
            }
            let silt = smoothstep(0.0, -0.8, over);
            own.alb = mix(own.alb, own.alb * vec3f(0.78, 0.86, 0.62), silt);
            gm = gs_mix(gm, own, bank);
            albedo = mix(albedo, own.alb, bank);
        }
        // sand
        var bb = 0.0;
        if (beach > 0.01 && open) {
            let sd = land_layer(0, 1, p, n, 1.2, gx, gy, 0.4);
            let sand_tex = sd.alb * (0.92 + 0.16 * macro2);
            let wet_sand_c = sand_tex * vec3f(0.45, 0.42, 0.38);
            bb = smoothstep(0.0, 1.0, clamp(beach + (sd.h - gm.h) * 0.6 * beach * (1.0 - beach) * 4.0, 0.0, 1.0));
            albedo = mix(albedo, mix(sand_tex, wet_sand_c, wet * 0.6), bb);
            sand_w = bb;
            gm = gs_mix(gm, sd, bb);
        }
        nn = normalize(n + gm.dn * 0.9 * nscale);
        ao = mix(1.0, mix(0.55, 1.0, gm.h), nscale * 0.8 + 0.2);
        rough = mix(0.97, gm.rough, 0.3);
        spec = mix(0.25, 0.5, bb);
        // damp sand is dark and dull; only where water stands between the grains does it shine
        let soaked = smoothstep(0.72, 1.0, wet) * bb;
        rough = mix(rough, 0.35, soaked);
        spec = mix(spec, 0.6, soaked);
        albedo *= mix(vec3f(1.0), vec3f(0.50, 0.47, 0.44), soak * (1.0 - bb));
        let film = smoothstep(0.55, 1.0, soak) * (1.0 - bb);
        rough = mix(rough, 0.28, film);
        spec = mix(spec, 0.6, film);
        // a sward is a volume of blades, not a sheet: bend the shading normal
        // toward the viewer and the sky (kills the grazing Fresnel sheen of a
        // smooth surface; blades on a shaded bank still see the sky dome)
        let veg = (1.0 - bb * wet) * (1.0 - rocky) * (1.0 - bank);
        nn = normalize(nn + normalize(v + vec3f(0.0, 1.0, 0.0)) * 0.3 * veg);
        // cliff rock: the photoscan rock surface on rocky slopes
        if (rocky > 0.02) {
            let rs = rock_surface(p, n, mix(vec3f(0.30, 0.295, 0.28), vec3f(0.47, 0.45, 0.40), limestone_coast), 1.0, 0.0, 3.0, dist, gx, gy);
            albedo = mix(albedo, rs.albedo, rocky);
            nn = normalize(mix(nn, rs.n, rocky));
            rough = mix(rough, rs.rough, rocky);
            ao = mix(ao, rs.ao, rocky);
            spec = mix(spec, 0.5, rocky);
        }
        // painted paths: packed earth
        albedo = mix(albedo, dirt_c, path);
        // road shoulders (gravel)
        albedo = mix(albedo, mix(vec3f(0.172, 0.146, 0.112) * (0.8 + 0.4 * micro) * (0.7 + 0.6 * gm.h), dirt_c * 0.85, 0.65 * soil_near), verge);
        // paving: worn limestone flags (groundtex layer 3); steep ground
        // stays earth and grass, the edge frays into packed dirt
        let pav = clamp(m.g, 0.0, 1.0) * (1.0 - smoothstep(0.07, 0.15, slope));
        if (pav > 0.01) {
            let pv = paving(p, gx, gy, dist);
            // frayed edge: slabs give out into dirt where the mask thins
            let fray = smoothstep(0.0, 1.0, clamp((pav - 0.5) * 3.0 + (pv.h - 0.6) * 2.0 + (vnoise(xz * 0.9) - 0.5) * 0.8 + 0.5, 0.0, 1.0));
            let w = select(fray, pav, pav > 0.97);
            albedo = mix(mix(albedo, dirt_c * 0.9, clamp(pav * 1.5, 0.0, 1.0)), pv.alb, w);
            nn = normalize(mix(nn, normalize(n + pv.dn * nscale), w));
            ao = mix(ao, mix(1.0, pv.h, 0.85 * nscale + 0.15), w);
            rough = mix(rough, pv.rough, w);
            spec = mix(spec, 0.5, w);
        }
        // darken under forest canopy
        ao *= 1.0 - 0.62 * m.a;
    }

    // ---- swash on the sea beaches: thin uprush sheets with a foam front,
    // backwash draining down, darker wet sand and a lace line left at the
    // run-up mark (the sea mesh covers everything below the still waterline)
    var sheet = 0.0;
    if (sand_w > 0.05 && p.y > -0.1 && p.y < 0.8 && dist < 600.0) {
        let sw = beach_swash(xz, p.y, g.cam_pos.w);
        sheet = sw.x * sand_w;
        let wet_d = max(sw.y, 1.0 - smoothstep(0.05, 0.42, p.y)) * sand_w;
        albedo = mix(albedo, albedo * vec3f(0.50, 0.47, 0.43), wet_d);
        rough = mix(rough, 0.35, wet_d);
        spec = mix(spec, 0.6, wet_d);
        // the sheet: a few cm of clear water over wet sand
        albedo = mix(albedo, albedo * vec3f(0.80, 0.90, 0.90), sheet);
        rough = mix(rough, 0.06, sheet);
        nn = normalize(mix(nn, n, sheet * 0.8));
        albedo = mix(albedo, vec3f(0.86, 0.88, 0.87), sw.z * sand_w);
        rough = mix(rough, 0.9, sw.z * sand_w);
    }
    var s: Surface;
    s.albedo = albedo;
    s.n = nn;
    s.rough = rough;
    s.metal = 0.0;
    s.ao = ao;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = spec;
    var sh = shadow_at(p, n) * cloud_shadow(p);
    var col = shade(s, p, v, sh);
    if (sheet > 0.01) {
        // sky in the swash sheet (Fresnel off a flat film)
        let r = reflect(-v, vec3f(0.0, 1.0, 0.0));
        let f = fresnel(max(v.y, 0.0), vec3f(0.02)).x;
        col += sky_reflect(r) * f * sheet * 0.9;
    }

    if (p.y < 0.35) {
        // caustics on the sea floor (light already attenuated by the water shader)
        let depth = max(-p.y, 0.0);
        // sharp sun-dappled network (~1 m cells) over a broad shimmer
        let fade = smoothstep(0.05, 1.0, depth);
        let c = caustic(xz * 2.3, g.cam_pos.w) * fade;
        let c2 = caustic(xz * 2.3 * 1.07 + 0.7, g.cam_pos.w * 1.1) * fade;
        let c3 = caustic(xz * 0.7 + 4.0, g.cam_pos.w * 0.8);
        let net = c * 0.65 + c2 * 0.35;
        // energy-conserving: the surface focuses the sun into bright lines and
        // starves the cells between them (mean of `net` ~0.13), it adds no light
        let m = (net / 0.13) * 0.85 + c3 * 0.15 / 0.13;
        let direct = albedo * sun_radiance() * sh * max(dot(nn, sun_dir()), 0.0) / PI;
        col += direct * (m - 1.0) * 0.65 * fade * exp(-0.04 * depth);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, 1.0);
}

// ================================================================== objects
struct VIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) mat: u32,
    @location(5) aux: f32,
    @location(6) wind: f32,
    @location(7) ao: f32,
    @location(8) m0: vec4f,
    @location(9) m1: vec4f,
    @location(10) m2: vec4f,
    @location(11) m3: vec4f,
    @location(12) n0: vec4f,
    @location(13) n1: vec4f,
    @location(14) n2: vec4f,
    @location(15) tint: vec4f,
}

struct VOut {
    @builtin(position) @invariant pos: vec4f, // cutouts may be drawn twice: depth, then colour
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) @interpolate(flat) mat: u32,
    @location(5) aux: f32,
    @location(6) ao: f32,
    @location(7) local: vec3f,
    // people only (skin.wgsl)
    @location(8) rest: vec3f,
    @location(9) fold: vec4f, // phases of the triangle's corners, height
    @location(10) bary: vec3f, // two weights, fold width
    @location(11) life: vec4f, // flush, water, goosebumps, veins
    @location(12) cloth: vec2f,
    @location(13) upper: vec3f,
    @location(14) lower: vec3f,
}

fn animate(i: VIn) -> vec3f {
    var lp = i.pos;
    let t = g.cam_pos.w;
    let phase = i.tint.w;
    if (i.mat == 14u) {
        // swim: lateral wave from head (wind 0) to tail (wind 1), local +X is lateral
        lp.x += i.wind * i.wind * 0.18 * sin(t * 7.0 + phase * 6.28 - i.pos.z * 2.5);
    }
    if (i.mat == 40u) {
        // one beat of its swimming, as Instinct had it (sea_life.rs); no two in time
        let beat = 6.2831853 * (t * abs(i.aux) * (0.92 + 0.16 * fract(phase * 5.17)) + fract(phase * 3.71));
        let off = i.uv.x * cos(beat) + i.uv.y * sin(beat);
        if (i.aux < 0.0) { lp.y += off; } else { lp.x += off; }
    }
    return lp;
}


// ------------------------------------------------------------ groundcover
// Camera-local GPU groundcover (vegetation::GROUNDCOVER, mat 24): each clump
// root wraps toroidally around the camera, snaps to a world spot (stable
// hash), sits on the terrain mesh, is filtered by the land masks and fades
// by distance. Radii match vegetation::groundcover_patches.
const GC_NEAR_R: f32 = 11.0;
const GC_MID_R: f32 = 46.0;
// with the per-blade ground foliage on (g.extent.w = 1, grass.wgsl) the far
// ring starts where the blades fade out (grassfield::GRASS_FAR)
const GC_BLADES_R: f32 = 66.0;

fn gc_hide(root: vec2f) -> vec3f {
    return vec3f(root.x, -500.0, root.y);
}

// World XZ m/s. Mirror play::weather::wind_at and its travelling phases.
// Both geometry and shadow passes read the same weather and time.
fn local_wind(xz: vec2f, shelter: f32) -> vec2f {
    let base = g.alive3.xy;
    let dir = base / max(length(base), 1e-6);
    let along = dot(xz, dir);
    let across = dot(xz, vec2f(-dir.y, dir.x));
    let swell = sin(0.12 * along + 0.05 * across - 0.91 * g.cam_pos.w);
    let eddy = sin(0.27 * along - 0.19 * across - 1.73 * g.cam_pos.w);
    let air = base * (1.0 + 0.16 * swell + 0.06 * eddy) + vec2f(-base.y, base.x) * (0.09 * eddy);
    return air * (1.0 - clamp(shelter, 0.0, 1.0));
}

// Keep the fitted silhouette. Move only fine surface folds, along the component
// of the air tangent to the cloth. Fade subpixel wrinkles at a distance.
fn cloth_breeze(p: vec3f, n: vec3f, uv: vec2f, px: f32) -> vec3f {
    let air = local_wind(p.xz, 0.55 * masks_at(p.xz).a);
    let w = vec3f(air.x, 0.0, air.y);
    let tangent = w - n * dot(n, w);
    let ripple = sin(dot(uv, vec2f(52.0, 21.0)) - 7.0 * g.cam_pos.w + 0.22 * length(air));
    let strength = min(length(tangent) * 0.006, 0.06) * (1.0 - smoothstep(0.006, 0.03, px));
    return normalize(n + tangent / max(length(tangent), 0.01) * (strength * ripple));
}

fn groundcover(i: VIn) -> VOut {
    var o: VOut;
    let P = i.color.a;
    let R = P * 0.5;
    let code = i.normal.y;
    let ring = floor(code / 8.0 + 0.01);
    let kind = code - ring * 8.0;
    let cam = g.cam_pos.xz;
    let t = g.cam_pos.w;
    let tile = round((cam - i.normal.xz) / P);
    var root = i.normal.xz + tile * P;
    let hs = hash22(root * 0.731 + vec2f(17.3, 5.1));
    let h3 = hash12(root * 1.37 + vec2f(3.7, 9.1));
    root += (hs - 0.5) * 0.15;
    let d = distance(root, cam);
    var fade = 1.0 - smoothstep(R * 0.7, R * 0.97, d);
    if (ring > 0.5 && ring < 1.5) {
        fade *= smoothstep(GC_NEAR_R * 0.7, GC_NEAR_R * 0.97, d);
    } else if (ring > 2.5) {
        let r_in = select(GC_MID_R, GC_BLADES_R, g.extent.w > 0.5);
        fade *= smoothstep(r_in * 0.7, r_in * 0.97, d);
    }
    let h = terrain_mesh_h(root);
    let m = masks_at(root);
    let tn = terrain_n(root);
    let slope = 1.0 - tn.y;
    // open land only: no roads, paving, paths, cliffs, beach sand or water channels
    var dens = (1.0 - smoothstep(0.05, 0.25, m.r)) * (1.0 - smoothstep(0.03, 0.15, m.g)) * step(0.6, h);
    let hn = (terrain_mesh_h(root + vec2f(4.0, 0.0)) + terrain_mesh_h(root - vec2f(4.0, 0.0)) + terrain_mesh_h(root + vec2f(0.0, 4.0)) + terrain_mesh_h(root - vec2f(0.0, 4.0))) * 0.25;
    dens *= 1.0 - smoothstep(0.2, 0.6, hn - h);
    // the terrain's own sand mask (fs_terrain `beach`), plus a margin
    let mac2 = fbm2(root * 0.07 + 3.0, 3);
    let beach = smoothstep(0.02, 0.3, (1.0 - smoothstep(1.4, 3.2, h + (mac2 - 0.5) * 0.8)) * (1.0 - smoothstep(0.25, 0.45, slope)) + (1.0 - smoothstep(1.0, 2.0, h)));
    let rocky = smoothstep(0.38, 0.58, slope);
    var tall = smoothstep(0.5, 0.78, fbm2(root * 0.035 + 7.0, 3)) * (1.0 - smoothstep(0.1, 0.4, m.b));
    var cell = i.aux;
    var hscale = 1.0;
    var wscale = 1.0;
    if (kind < 0.5 && g.extent.w > 0.5) {
        // far cards follow the blades' cover field (same lawn / meadow / dune placement)
        let cov = grass_cover(root);
        dens = cov.x;
        tall = cov.y;
        hscale = mix(0.18, 0.7, tall) * (0.7 + 0.6 * hs.x) * 1.35;
        if (h3 < tall * 0.8) { cell = 17.0; }
        wscale = 0.8 + 0.4 * hs.y;
    } else if (kind < 0.5) {
        dens *= (1.0 - smoothstep(0.1, 0.45, m.b)) * (1.0 - rocky) * (1.0 - beach) * mix(1.0, 0.35, smoothstep(0.3, 0.8, m.a));
        dens *= smoothstep(0.08, 0.3, vnoise(root * 0.21 + 3.0) + 0.2);
        hscale = mix(0.22, 0.62, tall) * (0.7 + 0.6 * hs.x) * select(1.0, 1.35, ring > 2.5);
        if (h3 < tall * 0.8) { cell = 17.0; }
        wscale = 0.8 + 0.4 * hs.y;
    } else if (kind < 1.5) {
        let forest = smoothstep(0.35, 0.7, m.a);
        dens *= (1.0 - smoothstep(0.1, 0.45, m.b)) * (1.0 - rocky) * (1.0 - beach) * (0.55 + 0.45 * forest);
        if (forest > 0.5) {
            cell = 5.0; // ferns under the canopy
            hscale = 0.6 + 0.5 * hs.x;
            wscale = hscale * 1.4;
        } else {
            // flower drifts in the meadows
            if (cell > 17.5 && cell < 18.5) { dens *= smoothstep(0.45, 0.7, vnoise(root * 0.08 + 11.0)); }
            hscale = mix(0.3, 0.55, tall) * (0.8 + 0.4 * hs.x);
            wscale = 0.8 + 0.4 * hs.y;
        }
    } else if (kind < 2.5) {
        // fallen leaves under the canopy and along forest edges
        // (with the blades on: only under the canopy, not scattered over the lawns)
        dens *= (smoothstep(0.1, 0.6, m.a) * 1.2 + 0.12 * (1.0 - beach) * (1.0 - g.extent.w)) * (1.0 - smoothstep(0.3, 0.5, slope));
        wscale = 0.8 + 0.5 * hs.x;
    } else {
        // pebbles on paths, shoulders, slopes and the upper beach
        dens *= clamp(m.b * 1.5 + m.r + smoothstep(0.2, 0.35, slope) + beach * 0.25 * step(1.0, h) + 0.08, 0.0, 1.0) * (1.0 - smoothstep(0.42, 0.6, slope));
        wscale = 0.7 + 0.6 * hs.x;
    }
    fade *= step(h3, dens);
    var wp: vec3f;
    var nrm = tn;
    if (fade < 0.02) {
        wp = gc_hide(root);
    } else {
        let a = hs.x * 37.0 + hs.y * 11.0;
        let rr = rot2(a);
        var off = i.pos;
        let oxz = rr * off.xz * wscale * select(sqrt(fade), 1.0, kind > 1.5);
        if (kind < 1.5) {
            let hh = off.y * hscale * fade;
            // wind: gusting lean, stronger at the tips (Hyper flora)
            let gust = sin(dot(root, vec2f(0.67, -0.29)) * 0.35 + t * 1.53);
            let bend = sin(dot(root, vec2f(-1.57, 0.44)) + t * 2.65 + gust * 0.8);
            let air = local_wind(root, 0.55 * m.a);
            let sway = air * (0.034 * (0.55 + 0.24 * gust + 0.21 * bend) * i.wind * hscale * 1.6);
            wp = vec3f(root.x + oxz.x + sway.x, h - 0.04 + hh, root.y + oxz.y + sway.y);
            // dome normal: blades fan out of the clump, mostly facing up
            nrm = normalize(vec3f(oxz.x, 0.0, oxz.y) * 2.2 + tn * 1.0);
        } else {
            let q = root + oxz;
            wp = vec3f(q.x, terrain_mesh_h(q) + 0.025 + (kind - 2.0) * 0.01, q.y);
        }
    }
    o.world = wp;
    o.pos = g.view_proj * vec4f(wp, 1.0);
    o.normal = nrm;
    o.uv = i.uv;
    var tone = i.color.rgb;
    if (kind < 0.5) { tone = grass_tone(root) * i.color.rgb; }
    o.color = vec4f(tone, 1.0);
    o.mat = 24u;
    o.aux = cell;
    o.ao = i.ao;
    o.local = vec3f(kind, ring, h3);
    return o;
}

// How far wind or water moves a thing that gives way to it.
fn sway(wp: vec3f, wind: f32, own: f32) -> vec3f {
    let t = g.cam_pos.w;
    let phase = own * 6.28 + wp.x * 0.05 + wp.z * 0.04;
    if (wp.y < -0.5) {
        // underwater current sway for kelp and sea grass
        return vec3f(sin(t * 0.8 + phase), 0.0, cos(t * 0.6 + phase * 1.3)) * wind * 0.6;
    }
    let air = local_wind(wp.xz, 0.0);
    let lean = air * (0.012 + 0.008 * sin(t * 1.9 + phase));
    let flutter = vec2f(-air.y, air.x) * (0.004 * cos(t * 1.6 + phase));
    return vec3f(lean.x + flutter.x, 0.0, lean.y + flutter.y) * wind;
}

fn transform(i: VIn) -> VOut {
    if (i.mat == 24u) {
        return groundcover(i);
    }
    let model = mat4x4f(i.m0, i.m1, i.m2, i.m3);
    let nmat = mat3x3f(i.n0.xyz, i.n1.xyz, i.n2.xyz);
    var wp = (model * vec4f(animate(i), 1.0)).xyz;
    if (i.wind > 0.0 && i.mat != 14u && i.mat != 30u && i.mat != 31u) {
        wp += sway(wp, i.wind, i.tint.w);
    }
    var o: VOut;
    o.world = wp;
    o.pos = g.view_proj * vec4f(wp, 1.0);
    o.normal = normalize(nmat * i.normal);
    o.uv = i.uv;
    o.color = vec4f(i.color.rgb * i.tint.rgb, i.color.a);
    if ((i.mat == 13u || i.mat == 32u) && i.tint.w > 50.0) {
        o.color.a = i.tint.w;
    }
    o.mat = i.mat;
    o.aux = i.aux;
    o.ao = i.ao;
    o.local = i.pos;
    if (i.mat == 30u) { o.local.x = i.wind; } // the cave's lamp light
    if (i.mat == 39u) { // which way it stands, for a look that knows only the piece's own space
        o.upper = normalize(i.m0.xyz);
        o.lower = normalize(i.m2.xyz);
        o.color.a = i.color.a + 0.02 + floor(fract(i.tint.w * 1.37) * 200.0) / 250.0;
    }
    if (i.mat == 37u) { o.local = nmat * vec3f(i.uv, i.aux); } // which way the hair runs
    if (i.mat == 31u) {
        let c = skin_carried(i);
        o.uv = vec2f(0.0);
        o.color = vec4f(c.skin * i.tint.rgb, 1.0);
        o.aux = 0.0;
        o.ao = 1.0;
        o.rest = c.rest;
        o.fold = vec4f(c.phase, c.height);
        o.bary = vec3f(c.bary, c.wide);
        o.cloth = c.cloth;
        o.upper = c.upper;
        o.lower = c.lower;
        o.life = c.life;
        o.local.x = c.who;
    }
    return o;
}

@vertex
fn vs_object(i: VIn) -> VOut {
    return transform(i);
}

struct SOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) mat: u32,
    @location(2) aux: f32,
}

@vertex
fn vs_object_shadow(i: VIn) -> SOut {
    let o = transform(i);
    var s: SOut;
    s.pos = g.shadow_mat * vec4f(o.world, 1.0);
    if (i.mat == 37u && dot(o.local, o.local) < 0.5) { s.pos = vec4f(2.0, 2.0, 2.0, 1.0); } // cropped hair casts none
    s.uv = i.uv;
    s.mat = i.mat;
    s.aux = i.aux;
    return s;
}

// What stands still, by its corners alone (render.rs, shade_of): the same place `transform` gives
// an object that is where it was made.
@vertex
fn vs_shade(@location(0) p: vec4f) -> @builtin(position) vec4f {
    var wp = p.xyz;
    if (p.w > 0.0) {
        wp += sway(wp, p.w, 0.0);
    }
    return g.shadow_mat * vec4f(wp, 1.0);
}

// interleaved gradient noise (screen-space dither)
fn ign(px: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
}

const ATLAS_ROWS: f32 = 6.0; // vegetation::ATLAS_ROWS

fn atlas_uv(uv: vec2f, cell: f32) -> vec2f {
    let c = u32(cell + 0.5);
    let cx = f32(c % 4u);
    let cy = f32(c / 4u);
    let inner = clamp(uv, vec2f(0.03), vec2f(0.97));
    return (vec2f(cx, cy) + inner) / vec2f(4.0, ATLAS_ROWS);
}

@fragment
fn fs_object_shadow(i: SOut) {
    if (i.mat == 9u) {
        let a = textureSampleLevel(t_atlas, s_linear, atlas_uv(i.uv, i.aux), 1.0).a;
        if (a < 0.5) { discard; }
    }
}

// Tile/brick helper: returns (cell id, local uv in cell)
fn bricks(uv: vec2f, size: vec2f, offset: f32) -> vec4f {
    var q = uv / size;
    let row = floor(q.y);
    q.x += offset * (row % 2.0);
    let id = floor(q);
    return vec4f(id, fract(q));
}

// ---------------------------------------------------------------- town walls
// walltex.rs: 0 lime plaster, 1 rubble masonry, 2 brick (2 m tiles, row 0 at
// the top of the wall). Same packing as the land layers.
@group(0) @binding(15) var t_wall_alb: texture_2d_array<f32>;
@group(0) @binding(16) var t_wall_dat: texture_2d_array<f32>;
const WALL_TILE: f32 = 2.0;

// Cotangent frame from screen derivatives (columns: dp/du, dp/dv, n).
fn uv_frame(n: vec3f, gx: vec3f, gy: vec3f, duvx: vec2f, duvy: vec2f) -> mat3x3f {
    let p2 = cross(gy, n);
    let p1 = cross(n, gx);
    let t = p2 * duvx.x + p1 * duvy.x;
    let b = p2 * duvx.y + p1 * duvy.y;
    let im = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-12));
    return mat3x3f(t * im, b * im, n);
}

fn frame_n(f: mat3x3f, d: vec4f, k: f32) -> vec3f {
    let t = d.xy * 2.0 - 1.0;
    return normalize(f[2] + (f[0] * t.x + f[1] * t.y) * k);
}

// uv in metres, v up the wall.
fn wall_fetch(layer: i32, uv: vec2f, tile: f32, duvx: vec2f, duvy: vec2f) -> array<vec4f, 2> {
    let q = vec2f(uv.x, -uv.y) / tile;
    let dx = vec2f(duvx.x, -duvx.y) / tile;
    let dy = vec2f(duvy.x, -duvy.y) / tile;
    return array<vec4f, 2>(textureSampleGrad(t_wall_alb, s_repeat, q, layer, dx, dy), textureSampleGrad(t_wall_dat, s_repeat, q, layer, dx, dy));
}

// Height above the street (aux = ground y + 1000 when the generator knows it)
// and depth below the eave (colour alpha = eave y).
fn wall_heights(p: vec3f, aux: f32, ca: f32) -> vec3f {
    if (aux > 500.0) {
        let yg = aux - 1000.0;
        let ye = select(p.y + 4.0, ca, ca > yg + 0.5);
        // the seed depends on the ground level only, so overlay strips (sill
        // drip streaks, which carry their own "eave") match the wall behind. `Packed::new` puts
        // the level in the middle of its step, so interpolation never tips it into the next
        return vec3f(p.y - yg, ye - p.y, hash12(vec2f(floor(yg * 64.0), 17.0)));
    }
    return vec3f(3.0, 3.0, hash12(floor(p.xz * 0.11)));
}

// Weathering shared by every masonry surface: rising damp with a salt tide
// line, rain splash and moss at the foot, grime streaks dripping from the
// eaves and sills, sun bleaching. Returns albedo and wetness.
fn wall_weather(c_in: vec3f, p: vec3f, u: f32, hgt: f32, below: f32, seed: f32, porous: f32) -> vec4f {
    var c = c_in;
    // sun bleaching / patchy lime-wash renewals
    let bl = fbm2(vec2f(u * 0.22, p.y * 0.18) + seed * 17.0, 3);
    c = mix(c, vec3f(luminance(c)) * vec3f(1.04, 1.03, 1.0), smoothstep(0.45, 0.75, bl) * 0.3 * porous);
    // rising damp: irregular band, darker and cooler, with a pale salt line on top
    let dh = 0.45 + 0.75 * fbm2(vec2f(u * 0.7, seed * 9.0), 3) + 0.35 * seed;
    let damp = (1.0 - smoothstep(dh - 0.3, dh + 0.04, hgt)) * porous;
    c *= mix(vec3f(1.0), vec3f(0.60, 0.61, 0.58), damp);
    let salt = exp(-pow((hgt - dh - 0.04) / 0.045, 2.0)) * porous * (0.5 + 0.5 * vnoise(vec2f(u * 6.0, seed)));
    c = mix(c, vec3f(0.86, 0.85, 0.80), salt * 0.35);
    // splash-back grime and algae right at the foot
    let foot = 1.0 - smoothstep(0.02, 0.38 + 0.15 * vnoise(vec2f(u * 3.0, 1.0)), hgt);
    c = mix(c, c * vec3f(0.46, 0.44, 0.38), foot * 0.75);
    let moss = foot * smoothstep(0.45, 0.75, fbm2(vec2f(u * 2.5, p.y * 3.0) + seed * 5.0, 3));
    c = mix(c, vec3f(0.10, 0.13, 0.05), moss * 0.55);
    // streaks: from the eave down, and faint rain runs everywhere
    let st = fbm2(vec2f(u * 5.0 + seed * 31.0, p.y * 0.28), 3);
    let st2 = vnoise(vec2f(u * 17.0 + seed * 13.0, p.y * 0.6));
    let eave = (1.0 - smoothstep(0.0, 1.2 + 2.2 * st, below)) * smoothstep(0.42, 0.7, st);
    let runs = smoothstep(0.62, 0.85, st) * smoothstep(0.4, 0.8, st2) * 0.45;
    c *= mix(vec3f(1.0), vec3f(0.56, 0.54, 0.50), clamp(eave * 0.85 + runs * porous, 0.0, 0.9));
    return vec4f(c, damp + foot * 0.5);
}

// Plaster loss field (threshold ~0.86 after the height bias): a domain-warped
// large-patch layer whose stretch varies along the wall, plus small chips that
// only appear near big patches (lost plaster spalls around its edges), and a
// rare mid-size layer, so patches range from a palm to a whole wall corner.
fn plaster_loss(uv: vec2f, seed: f32) -> f32 {
    // mild domain warp: ragged, blobby patch outlines (a strong warp drew long fangs)
    let w = vec2f(fbm2(uv * 0.7 + seed * 3.0, 2), fbm2(uv * 0.7 + seed * 5.0 + 7.1, 2)) - 0.5;
    let st = mix(vec2f(0.55, 0.7), vec2f(0.75, 0.55), vnoise(uv * 0.09 + seed * 9.0));
    let big = fbm2((uv + w * 0.65) * st + seed * 23.0, 4);
    let mid = fbm2(uv * vec2f(1.4, 1.9) + seed * 31.0, 3);
    let chips = fbm2(uv * vec2f(3.6, 4.4) + seed * 47.0, 2);
    let near_big = smoothstep(0.62, 0.84, big);
    var lm = big;
    lm = max(lm, mid * 0.92 + (vnoise(uv * 0.21 + seed * 2.0) - 0.62) * 0.4);
    lm = max(lm, chips * 0.97 * near_big + 0.07 * near_big - 0.05);
    return lm + (vnoise(uv * 7.0) - 0.5) * 0.06 + (vnoise(uv * 23.0) - 0.5) * 0.025;
}

// Weathered lime plaster with patches fallen off (rubble or brick behind).
fn plaster_wall(p: vec3f, n: vec3f, uv: vec2f, base: vec3f, aux_in: f32, ca: f32, ao: f32, dist: f32, gx: vec3f, gy: vec3f, duvx: vec2f, duvy: vec2f) -> Surface {
    var s: Surface;
    // aux > 2500: a drip strip under a window sill (town.rs `sill_streak`):
    // same wall, its interpolated "eave" (colour alpha) is the sill
    let sill = aux_in > 2500.0;
    let aux = select(aux_in, aux_in - 2000.0, sill);
    let hw = wall_heights(p, aux, ca);
    let hgt = hw.x;
    let below = hw.y;
    let seed = hw.z;
    let fr = uv_frame(n, gx, gy, duvx, duvy);
    let near = 1.0 - smoothstep(30.0, 90.0, dist);
    let pl = wall_fetch(0, uv + seed * 7.3, WALL_TILE, duvx, duvy);
    // paint: tint x plaster texture, with repaint blotches
    let blot = fbm2(uv * vec2f(0.35, 0.5) + seed * 11.0, 3);
    var c = base * (pl[0].rgb / 0.80) * (0.92 + 0.16 * blot);
    // loss of plaster: more at the foot, under the eaves and on old houses,
    // clustered (a few badly decayed walls / corners, most walls nearly
    // intact), patches of very different size with chips around them
    let decay = 0.03 + 0.16 * seed;
    let cl = fbm2(uv * 0.11 + vec2f(seed * 41.0, seed * 17.0), 3);
    let bias = (1.0 - smoothstep(0.15, 1.7, hgt)) * 0.20 + (1.0 - smoothstep(0.0, 0.9, below)) * 0.07 + decay + (cl - 0.5) * 0.42;
    let lm = plaster_loss(uv, seed);
    // limewashed (near-white) walls are renewed every year: only rare, small losses
    let lime = smoothstep(0.86, 0.93, min(base.r, min(base.g, base.b)));
    let m = lm + bias - 0.86 - lime * 0.24;
    var nn = frame_n(fr, pl[1], 0.9 * near);
    var a = ao * mix(1.0, pl[1].w, 0.7);
    var rough = pl[1].z;
    if (m > -0.03) {
        let brick = fract(seed * 7.7) < 0.3;
        let ml = select(1, 2, brick);
        let ms = wall_fetch(ml, uv + vec2f(seed * 3.1, 0.0), WALL_TILE, duvx, duvy);
        let loss = smoothstep(0.0, 0.012, m);
        // finite-difference slope of the loss field for the broken plaster edge
        let e = 0.03;
        let mx = plaster_loss(uv + vec2f(e, 0.0), seed) - lm;
        let my = plaster_loss(uv + vec2f(0.0, e), seed) - lm;
        let rim = (1.0 - smoothstep(0.0, 0.03, abs(m - 0.006)));
        let grad = (fr[0] * mx + fr[1] * my) / e;
        let mc = ms[0].rgb * mix(vec3f(1.0), base / max(luminance(base), 0.05) * 0.85, 0.25);
        c = mix(c, mc, loss);
        // the plaster edge stands proud: its lip catches light, the recess is shaded
        c = mix(c, c * 1.12 + 0.03, rim * (1.0 - loss) * 0.6);
        let inner = smoothstep(0.0, 0.05, m);
        a *= mix(1.0, mix(0.45, 1.0, inner) * mix(1.0, ms[1].w, 0.8), loss);
        nn = normalize(mix(nn, frame_n(fr, ms[1], 1.2 * near), loss) - grad * rim * 0.06 * near);
        rough = mix(rough, ms[1].z, loss);
    }
    let w = wall_weather(c, p, uv.x, hgt, below, seed, 1.0);
    var alb = w.rgb;
    if (sill) {
        // rain off the sill: a damp tongue right under it and grimy runs below,
        // fading with the distance from the sill (the strip's edges carry the
        // real eave, so the streak narrows and ends seamlessly)
        let runs = smoothstep(0.3, 0.7, vnoise(vec2f(uv.x * 7.0 + seed * 19.0, p.y * 0.35))) * 0.7 + 0.3 * vnoise(vec2f(uv.x * 23.0, p.y * 1.3));
        let reach = 0.5 + 1.6 * vnoise(vec2f(uv.x * 3.0 + seed * 7.0, 2.0));
        let k = (1.0 - smoothstep(0.0, reach, below)) * runs;
        let tongue = 1.0 - smoothstep(0.0, 0.28 + 0.15 * runs, below);
        alb *= mix(vec3f(1.0), vec3f(0.60, 0.59, 0.55), clamp(k * 0.75 + tongue * 0.35, 0.0, 0.8));
        alb = mix(alb, alb * vec3f(0.92, 0.97, 0.88), smoothstep(0.6, 0.9, runs) * k * 0.4);
    }
    s.albedo = alb;
    s.n = nn;
    s.rough = clamp(rough - w.a * 0.15, 0.3, 1.0);
    s.metal = 0.0;
    s.ao = a;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.7;
    return s;
}

// Dressed limestone: ashlar walls (CC0 sandstone_blocks_04 scan, rock layer 1)
// or plain dressed trims (aux2 < 0.5: no joints, chisel texture).
// Carved limestone out of doors for centuries: every block a little different, small pits and
// fossils, grey crust on top, dark in the hollows, and green damp at the foot.
fn worn_stone(p: vec3f, n: vec3f, base: vec3f, own: f32, ground: f32, ao: f32, dist: f32, px: f32) -> Surface {
    var s: Surface;
    let q = p + own * 17.0;
    let cloud = fbm3(q * 1.7, 3);
    // detail goes before it would shimmer
    let fine = 1.0 - smoothstep(0.004, 0.016, px);
    let grain = mix(0.5, vnoise3(q * 95.0), fine);
    let bed = vnoise3(vec3f(q.x * 2.0, q.y * 21.0, q.z * 2.0));
    var c = base * (0.84 + 0.28 * own) * (0.80 + 0.28 * cloud + 0.10 * bed + 0.08 * grain);
    c = mix(c, c * vec3f(1.10, 0.96, 0.78), smoothstep(0.45, 0.75, vnoise3(q * 3.1)) * 0.45);
    let pits = smoothstep(0.70, 0.80, vnoise3(q * vec3f(46.0, 70.0, 46.0))) * smoothstep(0.45, 0.65, cloud) * fine;
    c *= 1.0 - 0.45 * pits;
    // what rain leaves behind where it cannot wash
    let hollow = smoothstep(0.80, 0.35, ao);
    c = mix(c, c * vec3f(0.46, 0.42, 0.35), hollow * 0.75);
    let up = smoothstep(0.55, 0.95, n.y);
    let crust = smoothstep(0.55, 0.72, fbm3(q * 5.3, 3)) * mix(0.18, 0.65, up);
    c = mix(c, vec3f(0.30, 0.30, 0.27) * (0.8 + 0.4 * grain), crust * 0.55);
    let gold = smoothstep(0.62, 0.70, vnoise3(q * 9.0 + 4.0)) * smoothstep(0.45, 0.6, vnoise3(q * 41.0)) * smoothstep(0.5, 0.65, cloud) * up;
    c = mix(c, vec3f(0.55, 0.40, 0.13), gold * 0.35);
    let damp = 1.0 - smoothstep(0.02, 0.24, p.y - ground + (cloud - 0.5) * 0.25);
    c = mix(c, c * vec3f(0.52, 0.56, 0.42), damp * 0.7);
    s.albedo = c;
    let e = 0.006;
    let h0 = vnoise3(q * 62.0);
    let bump = vec3f(vnoise3((q + vec3f(e, 0.0, 0.0)) * 62.0) - h0, vnoise3((q + vec3f(0.0, e, 0.0)) * 62.0) - h0, vnoise3((q + vec3f(0.0, 0.0, e)) * 62.0) - h0);
    s.n = normalize(n - (bump - n * dot(bump, n)) * 0.15 * fine);
    s.rough = clamp(0.80 + 0.10 * grain - damp * 0.18, 0.4, 1.0);
    s.metal = 0.0;
    s.ao = ao * (1.0 - 0.35 * pits);
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.6;
    return s;
}

// Split schist underfoot: it breaks along its layers, so its face is a stack of thin sheets with
// ragged rims. x = height in metres, y = which sheet, z = how close to a rim.
fn split_face(q: vec2f, fine: f32) -> vec3f {
    let bent = q + 0.09 * (vec2f(vnoise(q * 5.0), vnoise(q * 5.0 + 9.0)) - 0.5);
    let f = (fbm2(bent * vec2f(2.3, 3.4), 4) + 0.07 * (vnoise(q * 31.0) - 0.5)) * 8.5;
    let sheet = floor(f);
    let part = f - sheet;
    // here a sharp step, there worn to nothing
    let worn = smoothstep(0.38, 0.62, vnoise(q * 3.3 + 40.0));
    let rise = smoothstep(mix(0.25, 0.80, worn), 1.0, part);
    let waves = 0.0016 * fbm2(q * vec2f(9.0, 21.0), 3);
    let grain = 0.0005 * vnoise(q * 210.0) * fine;
    return vec3f((sheet + rise) * 0.0017 + waves + grain, sheet + rise, 4.0 * rise * (1.0 - rise) * worn);
}

// Sawn limestone that a harbour has walked on: honed by soles, open pits where shells were, thin
// dark seams along its bed, water stains.
fn paved_limestone(uv: vec2f, n: vec3f, base: vec3f, own: f32, ao: f32, px: f32) -> Surface {
    var s: Surface;
    s.metal = 0.0;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.6;
    let a = floor(own * 4.0) * 1.5708 + (fract(own * 53.0) - 0.5) * 0.5;
    let r = vec2f(cos(a), sin(a));
    let q = vec2f(dot(uv, r), dot(uv, vec2f(-r.y, r.x))) + own * 83.0;
    let fine = 1.0 - smoothstep(0.0015, 0.006, px);
    let near = 1.0 - smoothstep(0.010, 0.045, px);
    let bent = q + 0.05 * (vec2f(vnoise(q * 3.0), vnoise(q * 3.0 + 7.0)) - 0.5);
    let bed = fbm2(bent * vec2f(1.6, 15.0), 4);
    let cloud = fbm2(q * 2.6 + 31.0, 4);
    let e = max(0.0025, px);
    var pits: array<f32, 3>;
    for (var k = 0; k < 3; k++) {
        let w = q + select(vec2f(0.0), vec2f(e, 0.0), k == 1) + select(vec2f(0.0), vec2f(0.0, e), k == 2);
        let hole = smoothstep(0.70, 0.86, vnoise(w * vec2f(95.0, 150.0) + 6.0 * vnoise(w * 22.0))) * smoothstep(0.50, 0.80, vnoise(w * 5.0 + 3.0) + 0.22 * fract(own * 17.3));
        pits[k] = -0.0012 * hole + 0.0030 * fbm2(w * 7.0, 3) + 0.0004 * vnoise(w * 190.0) * fine;
    }
    let hole = smoothstep(0.70, 0.86, vnoise(q * vec2f(95.0, 150.0) + 6.0 * vnoise(q * 22.0))) * smoothstep(0.50, 0.80, vnoise(q * 5.0 + 3.0) + 0.22 * fract(own * 17.3)) * near;
    let seam = (1.0 - smoothstep(0.0, 0.020 + px, abs(vnoise(vec2f(bent.x * 2.1, bent.y * 9.0)) - 0.5))) * smoothstep(0.45, 0.7, vnoise(q * 1.9 + 11.0)) * near;
    let pick = fract(own * 97.31);
    var tone = vec3f(1.0, 0.985, 0.95);
    if (pick > 0.38) { tone = vec3f(0.90, 0.92, 0.93); }
    if (pick > 0.62) { tone = vec3f(1.07, 1.00, 0.88); }
    if (pick > 0.88) { tone = vec3f(1.05, 0.93, 0.82); }
    var c = base * tone * (0.80 + 0.24 * fract(own * 31.7)) * (0.78 + 0.26 * bed + 0.20 * cloud);
    c *= mix(1.0, 0.86 + 0.28 * vnoise(q * 240.0), fine);
    c = mix(c, c * vec3f(0.46, 0.40, 0.33), max(hole * 0.5, seam * 0.18));
    let stain = smoothstep(0.55, 0.74, fbm2(uv * 0.9 + 17.0, 4));
    c = mix(c, c * vec3f(0.70, 0.69, 0.66), stain * 0.6);
    let trodden = smoothstep(0.38, 0.68, fbm2(uv * 0.45, 3));
    c = mix(c * vec3f(0.90, 0.89, 0.86), c, trodden);
    s.albedo = c;
    let t = (r * (pits[1] - pits[0]) + vec2f(-r.y, r.x) * (pits[2] - pits[0])) / e;
    s.n = normalize(n - vec3f(t.x, 0.0, t.y) * near);
    s.rough = clamp(0.74 - 0.24 * trodden + 0.16 * hole + 0.08 * bed, 0.3, 1.0);
    s.ao = ao * (1.0 - 0.45 * hole);
    return s;
}

fn flag_stone(uv: vec2f, n: vec3f, base: vec3f, own: f32, ao: f32, px: f32) -> Surface {
    var s: Surface;
    s.metal = 0.0;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    if (own < 0.0) {
        // the lime between them: brushed on thick, trodden grey, cracked fine
        let e = max(0.003, px);
        let l = vec3f(fbm2(uv * 31.0, 3), fbm2((uv + vec2f(e, 0.0)) * 31.0, 3), fbm2((uv + vec2f(0.0, e)) * 31.0, 3));
        let feet = smoothstep(0.34, 0.72, fbm2(uv * 1.3, 4));
        let dirt = smoothstep(0.35, 0.75, fbm2(uv * 11.0 + 5.0, 3));
        var c = vec3f(0.70, 0.69, 0.655) * (0.86 + 0.22 * l.x);
        c = mix(c, vec3f(0.36, 0.335, 0.29), 0.20 * feet + 0.42 * dirt * mix(0.35, 1.0, feet));
        let crack = 1.0 - smoothstep(0.0, 0.012, abs(fbm2(uv * 9.0 + 21.0, 4) - 0.5));
        c *= 1.0 - 0.20 * crack * (1.0 - smoothstep(0.002, 0.008, px));
        s.albedo = c;
        s.n = normalize(n - vec3f(l.y - l.x, 0.0, l.z - l.x) / e * 0.004);
        s.rough = 0.88;
        s.ao = ao;
        s.spec = 0.4;
        return s;
    }
    let a = own * 6.2832 * 7.0;
    let r = vec2f(cos(a), sin(a));
    let q = vec2f(dot(uv, r), dot(uv, vec2f(-r.y, r.x))) + own * 61.0;
    let fine = 1.0 - smoothstep(0.0015, 0.006, px);
    let near = 1.0 - smoothstep(0.012, 0.05, px);
    let h = split_face(q, fine);
    let e = max(0.0025, px);
    let hx = (split_face(q + vec2f(e, 0.0), fine).x - h.x) / e;
    let hy = (split_face(q + vec2f(0.0, e), fine).x - h.x) / e;
    // from one quarry, but from many beds of it: grey green, blue grey, silver, brown, rust
    let pick = fract(own * 97.31);
    var tone = vec3f(0.96, 1.0, 0.93);
    if (pick > 0.30) { tone = vec3f(0.95, 0.98, 1.02); }
    if (pick > 0.55) { tone = vec3f(1.24, 1.22, 1.17); }
    if (pick > 0.82) { tone = vec3f(1.16, 1.06, 0.92); }
    if (pick > 0.95) { tone = vec3f(1.12, 0.94, 0.78); }
    let low = floor(h.y);
    let number = floor(own * 4096.0);
    let sheet = mix(hash12(vec2f(low, number)), hash12(vec2f(low + 1.0, number)), h.y - low);
    var c = base * tone * (0.84 + 0.32 * fract(own * 31.7)) * (0.88 + 0.24 * sheet);
    // veins and clouds of the stone itself, drawn out along its grain
    c *= 0.74 + 0.52 * fbm2(q * vec2f(3.0, 13.0), 4);
    c *= mix(1.0, 0.72 + 0.56 * vnoise(q * vec2f(120.0, 260.0)), fine);
    // the soles of a hundred years
    let trodden = smoothstep(0.35, 0.70, fbm2(uv * 0.9 + 3.0, 3));
    c = mix(c, vec3f(luminance(c)) * vec3f(1.16, 1.13, 1.06), 0.35 * trodden);
    let mica = smoothstep(0.80, 0.94, vnoise(q * 330.0)) * fine;
    c = mix(c, vec3f(0.62, 0.62, 0.58), mica * 0.35);
    // iron has bled from the rims, and dirt sits under them
    let iron = smoothstep(0.52, 0.74, fbm2(q * 2.7 + 13.0, 3));
    c = mix(c, c * vec3f(1.40, 1.02, 0.68), iron * 0.40);
    c *= 1.0 - 0.06 * h.z * near;
    // splashes of last spring's lime, trodden thin
    let lime = smoothstep(0.60, 0.80, fbm2(uv * 4.3, 4)) * (0.35 + 0.65 * vnoise(uv * 70.0));
    c = mix(c, vec3f(0.70, 0.69, 0.65), lime * 0.42);
    s.albedo = c;
    let t = r * hx + vec2f(-r.y, r.x) * hy;
    s.n = normalize(n - vec3f(t.x, 0.0, t.y) * 1.25 * near);
    s.rough = clamp(0.62 + 0.22 * vnoise(q * 17.0) + 0.12 * lime - 0.22 * mica - 0.10 * trodden, 0.3, 1.0);
    s.ao = ao * (1.0 - 0.10 * h.z * near);
    s.spec = 0.6;
    return s;
}

fn dressed_stone(p: vec3f, n: vec3f, uv: vec2f, base: vec3f, aux: f32, ca: f32, ao: f32, dist: f32, gx: vec3f, gy: vec3f, duvx: vec2f, duvy: vec2f, ashlar: bool) -> Surface {
    var s: Surface;
    let hw = wall_heights(p, aux, ca);
    let fr = uv_frame(n, gx, gy, duvx, duvy);
    let near = 1.0 - smoothstep(30.0, 90.0, dist);
    var c: vec3f;
    var d: vec4f;
    if (ashlar) {
        let q = vec2f(uv.x, -uv.y) / 1.8 + hw.z * 3.7;
        let dx = vec2f(duvx.x, -duvx.y) / 1.8;
        let dy = vec2f(duvy.x, -duvy.y) / 1.8;
        let al = textureSampleGrad(t_rock_alb, s_repeat, q, 1, dx, dy).rgb;
        d = textureSampleGrad(t_rock_dat, s_repeat, q, 1, dx, dy);
        let mean = vec3f(0.56, 0.43, 0.28);
        let lr = luminance(al) / luminance(mean);
        c = base * mix(vec3f(lr), al / mean, 0.3) * 0.95;
    } else {
        let t = wall_fetch(0, uv * 1.7 + hw.z * 5.0, WALL_TILE, duvx * 1.7, duvy * 1.7);
        d = t[1];
        let piece = hash12(floor(p.xz * 1.3) + floor(p.y * 2.1));
        c = base * (t[0].rgb / 0.8) * (0.9 + 0.14 * piece) * (0.94 + 0.12 * fbm2(uv * 3.0, 3));
    }
    let w = wall_weather(c, p, uv.x, hw.x, hw.y, hw.z, 0.45);
    s.albedo = w.rgb;
    s.n = frame_n(fr, d, 1.0 * near);
    s.rough = clamp(d.z - w.a * 0.15, 0.35, 1.0);
    s.metal = 0.0;
    s.ao = ao * mix(1.0, d.w, 0.8);
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 0.7;
    return s;
}

// Only the holes that `object_shade` cuts (its `CUTOUT` tests), for a depth pass before it: then
// every pixel of the leaves is shaded once, not once for each leaf behind another.
@fragment
fn fs_cutout_depth(i: VOut) {
    let auv = atlas_uv(i.uv, i.aux);
    let a = textureSample(t_atlas, s_linear, auv).a;
    let fw = max(length(dpdx(auv)), length(dpdy(auv))) * 2048.0;
    let wide = smoothstep(1.0, 8.0, fw);
    let grain = ign(i.pos.xy);
    if (i.mat == 9u && a < mix(0.5, 0.36, wide) + (grain - 0.5) * 0.16) { discard; }
    if (i.mat == 24u && a < mix(0.5, 0.33, wide) + (grain - 0.5) * 0.14) { discard; }
    if (i.mat == 28u && grain < smoothstep(32.0, 42.0, length(g.cam_pos.xyz - i.world))) { discard; }
}

@fragment
fn fs_object(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let gx = dpdx(i.world);
    let gy = dpdy(i.world);
    let duvx = dpdx(i.uv);
    let duvy = dpdy(i.uv);
    var a: SkinAt;
    a.rx = dpdx(i.rest);
    a.ry = dpdy(i.rest);
    a.ax = dpdx(i.fold.xyz);
    a.ay = dpdy(i.fold.xyz);
    let bx = dpdx(i.bary.xy);
    let by = dpdy(i.bary.xy);
    let hx = dpdx(i.cloth);
    let hy = dpdy(i.cloth);
    if (i.mat == 31u) {
        // from a half, in metres
        let slope = max(sqrt(hx * hx + hy * hy) / max(length(gx), length(gy)), vec2f(0.5));
        a.hem = (i.cloth - 0.5) / slope;
        a.life = i.life;
        a.rest = i.rest;
        a.phase = i.fold.xyz;
        a.bary = vec3f(i.bary.xy, 1.0 - i.bary.x - i.bary.y);
        a.bx = vec3f(bx, -bx.x - bx.y);
        a.by = vec3f(by, -by.x - by.y);
        return skin_shade(i, ff, gx, gy, a);
    }
    return object_shade(i, ff, gx, gy, duvx, duvy);
}

// The objects' material switch with explicit screen-space derivatives of the
// world position and uv: the forward pass hands in dpdx/dpdy, the
// visibility-buffer resolve (visbuf.wgsl) analytic ones from the triangle's
// barycentrics, so both shade every static material identically.
// ------------------------------------------------------------ the cave
// Rock, dripstone, water, timber and iron of the island's caves (cave.rs). The lamps' light is baked per
// vertex with its shadows and bounces; the bumps of the surface turn it per pixel.
fn cave_shade(i: VOut, n: vec3f, v: vec3f, dist: f32, px: f32, gx: vec3f, gy: vec3f) -> vec4f {
    let p = i.world;
    // which cave, and what in it: 0 rock, 1 dripstone, 2 water, 3 timber, 4 iron
    let cave = u32(i.aux + 0.5) / 8u;
    let what = u32(i.aux + 0.5) % 8u;
    let water = what == 2u;
    let warm = vec3f(1.60, 1.21, 0.82);
    var s: Surface;
    s.metal = 0.0; s.transl = 0.0; s.emissive = vec3f(0.0); s.spec = 1.0;
    s.ao = i.ao;
    var through = 0.0;
    if (water) {
        // still water over pale calcite: clear at the rim, blue-green where it is deep
        let t = g.cam_pos.w;
        let r = vec2f(vnoise(p.xz * 2.3 + t * 0.25), vnoise(p.zx * 2.3 - t * 0.21)) - 0.5;
        s.n = normalize(vec3f(r.x * 0.02, 1.0, r.y * 0.02));
        let deep = 1.0 - exp(-i.color.x * vec3f(3.2, 1.25, 1.35));
        s.albedo = mix(vec3f(0.34, 0.31, 0.24), vec3f(0.012, 0.075, 0.070), deep);
        // a mine's drain is clear over brown muck
        if (CAVE_KIND[cave] == 3u) { s.albedo = mix(vec3f(0.060, 0.045, 0.028), vec3f(0.020, 0.024, 0.018), deep); }
        s.rough = 0.04;
    } else {
        let a = CaveAt(p, n, vec3f(0.0995, 0.995, -0.0597), i.uv.x, i.uv.y, i.color.x, i.color.y, i.color.z, min(i.color.w, 1.0),
            CAVE_KIND[cave], CAVE_ROCK[cave], select(what, what - 1u, what > 2u), CAVE_SEED[cave], max(px, 1e-5));
        let k = cave_look(a);
        s.albedo = k.albedo; s.n = k.normal; s.rough = k.rough;
        through = k.through;
        // out in the day the floor is the same trodden earth as the path before the mouth
        let earth = vec3f(0.30, 0.22, 0.135) * (0.75 + 0.5 * vnoise(p.xz * 3.0));
        if (what < 2u) { s.albedo = mix(s.albedo, earth, smoothstep(0.40, 0.75, i.ao) * smoothstep(0.75, 0.95, n.y) * smoothstep(0.1, 0.4, i.color.w));
        }
        // the slope around the mouth is the hill's own bare ground, shaded as fs_terrain does it
        let ground = clamp(i.color.w - 1.0, 0.0, 1.0);
        if (what == 0u && ground > 0.01) {
            let tn = terrain_n(p.xz);
            var fd = land_layer(1, 2, p * 1.3 + 17.0, tn, 2.0, gx * 1.3, gy * 1.3, 3.1);
            let micro = vnoise(p.xz * 1.7) * 0.5 + vnoise(p.xz * 5.3) * 0.5;
            let bare = mix(vec3f(luminance(fd.alb)), fd.alb, 0.3) * vec3f(1.44, 0.97, 0.63) * (0.85 + 0.3 * micro);
            s.albedo = mix(s.albedo, bare, ground);
            s.n = normalize(mix(s.n, normalize(normalize(tn + fd.dn * 0.9) + normalize(v + vec3f(0.0, 1.0, 0.0)) * 0.3), ground));
            s.ao = mix(s.ao, mix(0.55, 1.0, fd.h), ground);
            s.rough = mix(s.rough, 0.95, ground);
            s.spec = mix(s.spec, 0.25, ground);
        }
    }
    // wood and iron out in the weather are bleached and pale with rust
    if (what > 2u) { s.albedo *= mix(1.0, 2.3, smoothstep(0.2, 0.6, i.ao)); }
    // where no sky is seen there is no sun and no glint of either
    s.spec *= smoothstep(0.0, 0.25, i.ao);
    let sh = shadow_at(p, n) * cloud_shadow(p) * smoothstep(0.01, 0.12, i.ao);
    var col = shade(s, p, v, sh);
    // lamps
    var plain = 1e-4;
    var bumped = 0.0;
    var spec = vec3f(0.0);
    let rough = max(s.rough * s.rough, select(0.14, 0.012, water));
    let nv = max(dot(s.n, v), 1e-3);
    for (var j = CAVE_LAMPS[cave].x; j < CAVE_LAMPS[cave].y; j++) {
        let e = CAVE_LAMP[j].xyz - p;
        let d2 = max(dot(e, e), 0.04);
        if (d2 > 400.0) { continue; }
        let l = e / sqrt(d2);
        let f = CAVE_LAMP[j].w / (d2 + 0.25);
        plain += f * max(dot(n, l), 0.0);
        bumped += f * max((dot(s.n, l) + through) / (1.0 + through), 0.0);
        let nl = max(dot(s.n, l), 0.0);
        let h = normalize(l + v);
        // a bump does not glint at a lamp that its wall turns away from
        spec += f * nl * smoothstep(0.0, 0.2, dot(n, l)) * d_ggx(max(dot(s.n, h), 0.0), rough) * v_smith(nv, max(nl, 1e-3), rough) * fresnel(dot(h, v), vec3f(0.04)) * PI;
    }
    let seen = clamp(i.local.x / plain, 0.0, 1.0);
    let lit = i.local.x * mix(1.0, clamp(bumped / plain, 0.25, 2.2), seen);
    col += warm * (s.albedo * lit * select(mix(0.55, 1.0, i.color.x), 1.0, water) + min(spec * 0.7, vec3f(select(0.5, 1.6, water))) * seen);
    if (water) {
        // lamp light off the walls, mirrored
        let f = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
        col += warm * i.local.x * f * 0.35;
    }
    return vec4f(apply_fog(col, p), 1.0);
}

// A road's surface at a place on its chart; `look` is what road.rs gave its corners.
fn road_at(p: vec2f, px: f32, look: vec4f, aux: f32) -> Bed {
    if (aux < 0.0) { return live_dirt(p, px, look.x, look.y, look.z, u32(0.5 - aux)); }
    return live_road(p, px, LiveRoad(look.x, look.y, look.z, look.w, u32(aux + 0.5)));
}

fn object_shade(i: VOut, ff: bool, gx: vec3f, gy: vec3f, duvx: vec2f, duvy: vec2f) -> vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff && i.mat != 9u && i.mat != 24u && i.mat != 38u && i.mat != 46u && i.mat != 47u) { n = -n; }
    // a feather is lit on the side that is looked at
    if (i.mat == 46u && i.aux > 0.5 && i.aux < 1.5 && dot(n, v) < 0.0) { n = -n; }
    let dist = length(g.cam_pos.xyz - p);
    let base = i.color.rgb;
    let uv = i.uv;
    var s: Surface;
    s.albedo = base;
    s.n = n;
    s.rough = 0.8;
    s.metal = 0.0;
    s.ao = i.ao;
    s.transl = 0.0;
    s.emissive = vec3f(0.0);
    s.spec = 1.0;
    let micro = vnoise(uv * 6.0);
    var out_a = 1.0;
    switch i.mat {
        case 1u: { // weathered lime plaster (walltex layers 0-2)
            s = plaster_wall(p, n, uv, base, i.aux, i.color.a, i.ao, dist, gx, gy, duvx, duvy);
        }
        case 2u: { // roof tiles / shingles
            if (i.aux > 0.5) {
                let b = bricks(uv, vec2f(0.32, 0.22), 0.5);
                let h = hash12(b.xy);
                let edge = smoothstep(0.0, 0.08, b.w) * smoothstep(0.0, 0.03, b.z) * smoothstep(1.0, 0.97, b.z);
                s.albedo = base * (0.7 + 0.5 * h) * (0.6 + 0.4 * edge);
                s.rough = 0.9;
                s.ao *= 0.75 + 0.25 * b.w;
            } else {
                let w = 0.21;
                let row_h = 0.34;
                let row = floor(uv.y / row_h);
                let u = uv.x / w + 0.5 * (row % 2.0) * 0.0;
                let id = vec2f(floor(u), row);
                let fu = fract(u);
                let fv = fract(uv.y / row_h);
                let h = hash12(id);
                // barrel profile: alternating up (cap) and down (pan) tiles
                let cap = floor(u) % 2.0;
                let prof = sin(fu * PI);
                let shade_t = mix(0.55 + 0.45 * prof, 0.75 + 0.25 * prof, 1.0 - cap);
                // fired clay varies tile to tile (pale, orange, deep red-brown); weathered
                // roofs are desaturated, sooty along the rows, with lichen and old greyed tiles
                let h2 = hash12(id + 31.0);
                var c = mix(vec3f(0.50, 0.19, 0.085), vec3f(0.56, 0.30, 0.17), h2) * (0.7 + 0.5 * h);
                c = mix(c, vec3f(0.33, 0.25, 0.18), smoothstep(0.6, 0.95, hash12(id + 7.0)) * 0.65); // old greyed tiles
                let age = fbm2(p.xz * 0.15 + 3.0, 3);
                c = mix(c, vec3f(luminance(c)) * vec3f(1.1, 0.95, 0.85), 0.25 + 0.3 * age);
                let lich = smoothstep(0.55, 0.85, fbm2(p.xz * 1.3 + id * 0.37, 4));
                c = mix(c, vec3f(0.62, 0.6, 0.48), lich * 0.35 * age); // pale crust lichen
                c = mix(c, vec3f(0.16, 0.17, 0.09), smoothstep(0.7, 0.9, fbm2(p.xz * 0.5, 3)) * 0.35); // moss
                c *= 1.0 - 0.3 * (1.0 - smoothstep(0.0, 0.35, fv)) * age; // soot / dirt at the laps
                s.albedo = c * base * 1.45 * shade_t;
                // overlap shadow at the bottom of each row
                s.ao *= 0.6 + 0.4 * smoothstep(0.0, 0.25, fv);
                let tng = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
                s.n = normalize(n + tng * cos(fu * PI) * 0.6 * (1.0 - smoothstep(20.0, 120.0, dist)));
                s.rough = 0.86;
                s.spec = 0.6;
            }
        }
        case 3u: { // dressed stone blocks
            let b = bricks(uv, vec2f(0.62, 0.31), 0.5);
            let h = hash12(b.xy);
            let mortar = smoothstep(0.0, 0.04, b.z) * smoothstep(1.0, 0.96, b.z) * smoothstep(0.0, 0.07, b.w) * smoothstep(1.0, 0.93, b.w);
            let face = (0.82 + 0.3 * h) * (0.9 + 0.2 * fbm2(uv * 4.0, 3));
            s.albedo = mix(base * 0.55, base * face, mortar);
            s.ao *= 0.7 + 0.3 * mortar;
            let stain = smoothstep(0.6, 0.9, fbm2(vec2f(uv.x * 0.3, uv.y * 0.15), 4));
            s.albedo *= 1.0 - 0.3 * stain;
            s.rough = 0.88;
        }
        case 4u: { // planks
            let pw = 0.19;
            let id = floor(uv.x / pw);
            let fu = fract(uv.x / pw);
            let h = hash12(vec2f(id, floor(uv.y / 3.1 + hash12(vec2f(id, 1.0)))));
            let grain = vnoise(vec2f(uv.x * 40.0, uv.y * 1.5)) * 0.5 + vnoise(vec2f(uv.x * 90.0, uv.y * 4.0)) * 0.5;
            let gap = smoothstep(0.0, 0.06, fu) * smoothstep(1.0, 0.94, fu);
            s.albedo = base * (0.7 + 0.45 * h) * (0.85 + 0.3 * grain) * (0.35 + 0.65 * gap);
            s.rough = 0.85;
            s.transl = 0.0;
            // waterline darkening / algae
            s.albedo = mix(s.albedo, vec3f(0.06, 0.08, 0.04), smoothstep(0.6, -0.2, p.y));
        }
        case 5u: { // painted wood
            let grain = vnoise(vec2f(uv.x * 30.0, uv.y * 1.2));
            let chip = smoothstep(0.78, 0.82, fbm2(uv * 5.0, 3));
            s.albedo = mix(base * (0.92 + 0.12 * grain), vec3f(0.35, 0.28, 0.2), chip * 0.7);
            s.rough = 0.6;
        }
        case 6u: { // metal
            if (i.aux > 1.5) {
                // polished dark stone walkway tiles (aux 2: tube deck, uv = lateral m / arc m;
                // aux 3: dome and hub floors, world-space grid). Gloss goes to the alpha
                // channel so the medium pass can add screen-space reflections.
                var tq: vec2f;
                var tid: vec2f;
                if (i.aux < 2.5) {
                    let lat = array<f32, 4>(0.0, 0.52, 2.02, 3.52);
                    var col_i = 0;
                    for (var c = 1; c < 4; c++) { if (uv.x > lat[c]) { col_i = c; } }
                    let x0 = lat[col_i];
                    var x1 = 4.04;
                    if (col_i < 3) { x1 = lat[col_i + 1]; }
                    let along = 1.25;
                    tq = vec2f(min(uv.x - x0, x1 - uv.x), min(fract(uv.y / along), 1.0 - fract(uv.y / along)) * along);
                    tid = vec2f(f32(col_i), floor(uv.y / along));
                } else {
                    let w = p.xz / 1.25;
                    tq = min(fract(w), 1.0 - fract(w)) * 1.25;
                    tid = floor(w);
                }
                let fw = max(length(gx) + length(gy), 1e-4);
                let seam = 1.0 - smoothstep(0.006, 0.006 + fw * 1.2, min(tq.x, tq.y));
                let h = hash12(tid + 17.0);
                let veins = fbm2(p.xz * vec2f(1.7, 0.6) + h * 40.0, 4);
                s.albedo = base * (0.8 + 0.45 * h) * (0.85 + 0.3 * veins);
                s.albedo = mix(s.albedo, vec3f(0.01), seam);
                s.metal = 0.0;
                s.spec = 1.0;
                s.rough = 0.9;
                out_a = 2.0 + (1.0 - seam) * (0.55 + 0.35 * h - 0.25 * smoothstep(0.55, 0.8, veins));
                if (i.aux < 2.5) {
                    // cyan under-glow spilling from the bench plinths onto the walkway
                    let e = min(uv.x, 4.04 - uv.x);
                    s.emissive = vec3f(0.12, 0.85, 1.05) * (exp(-e / 0.07) * 0.9 + exp(-e / 0.35) * 0.18);
                }
            } else if (i.aux > 0.5) {
                let cor = sin(uv.x * 2.0 * PI / 0.076);
                let tng = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
                s.n = normalize(n + tng * cor * 0.35);
                let rust = smoothstep(0.5, 0.8, fbm2(uv * 1.5, 4));
                s.albedo = mix(base, vec3f(0.25, 0.1, 0.04), rust * 0.6);
                s.metal = 0.6 * (1.0 - rust);
                s.rough = 0.45 + 0.4 * rust;
            } else {
                let brushed = vnoise(vec2f(uv.x * 200.0, uv.y * 3.0));
                s.albedo = base * (0.9 + 0.1 * brushed);
                s.metal = 0.75;
                s.rough = 0.32 + 0.12 * brushed;
            }
        }
        case 7u: { // dark window glass
            s.albedo = base * 0.08;
            s.rough = 0.04;
            s.spec = 1.2;
            // faint interior
            s.emissive = vec3f(0.03, 0.025, 0.02) * hash12(floor(p.xz * 0.5));
            s.emissive += alive_window_glow(p); // [alive] lit windows at night
        }
        case 8u, 44u: { // roads: Causeway's asphalt, or its dirt where aux is below 0 (road.rs); a court of it (rink.rs)
            let kind = select(i.aux, 5.0, i.mat == 44u);
            let da = length(duvx);
            let db = length(duvy);
            let rpx = max(max(min(da, db), 0.35 * max(da, db)), 0.0002);
            let b = road_at(uv, rpx, i.color, kind);
            // past this width a pixel holds many stones, and one sample does
            let far_px = select(0.006, 0.016, kind < 0.0);
            if (rpx < far_px) {
                let e = max(rpx, 0.0004);
                let slope = vec2f(road_at(uv + vec2f(e, 0.0), rpx, i.color, kind).h, road_at(uv + vec2f(0.0, e), rpx, i.color, kind).h) - b.h;
                // the chart's own directions in the world
                let det = duvx.x * duvy.y - duvx.y * duvy.x;
                let hand = select(-1.0, 1.0, det >= 0.0);
                let across = normalize((gx * duvy.y - gy * duvx.y) * hand + vec3f(1e-7, 0.0, 0.0));
                let onward = normalize((gy * duvx.x - gx * duvy.x) * hand + vec3f(0.0, 0.0, 1e-7));
                s.n = normalize(n - (across * slope.x + onward * slope.y) / e * smoothstep(far_px, 0.7 * far_px, rpx));
            }
            s.albedo = b.c;
            s.rough = b.rough;
            if (i.mat == 44u) {
                // rolled on by hand: lines waver a little, and wear off the stones that wheels touch
                let q = uv + 0.008 * (vec2f(vnoise(uv * 3.1), vnoise(uv * 3.1 + 9.0)) - 0.5);
                let soft = max(max(length(gx), length(gy)), 0.004);
                let middle = 1.0 - smoothstep(0.075 - soft, 0.075 + soft, abs(q.y));
                let ends = 1.0 - smoothstep(0.03 - soft, 0.03 + soft, abs(abs(q.y) - i.aux));
                let ring = 1.0 - smoothstep(0.03 - soft, 0.03 + soft, abs(length(q) - 2.3));
                let crease = max(1.0 - smoothstep(0.03 - soft, 0.03 + soft, abs(length(vec2f(q.x, abs(q.y) - i.aux)) - 1.4)), 0.0) * step(abs(q.y), i.aux);
                let worn = smoothstep(0.30, 0.75, fbm2(uv * 1.7, 4) + 0.22 * vnoise(uv * 160.0) + 0.05);
                let paint = 0.92 - 0.55 * worn;
                s.albedo = mix(s.albedo, vec3f(0.70, 0.70, 0.67), max(ends, crease) * paint);
                s.albedo = mix(s.albedo, vec3f(0.78, 0.20, 0.012), max(middle, ring) * paint);
                s.rough = mix(s.rough, 0.62, max(max(middle, ends), max(ring, crease)) * paint);
            }
            // light does not reach the bottom of gaps
            s.ao *= clamp(1.0 + b.h * 45.0, 0.45, 1.0);
        }
        case 9u: { // foliage
            let auv = atlas_uv(uv, i.aux);
            let t = textureSample(t_atlas, s_linear, auv);
            // relax the cut as the footprint grows (coverage-preserving mips keep
            // the silhouette) and dither the edge band: alpha-to-coverage-like
            let fw = max(length(dpdx(auv)), length(dpdy(auv))) * 2048.0;
            let thr = mix(0.5, 0.36, smoothstep(1.0, 8.0, fw)) + (ign(i.pos.xy) - 0.5) * 0.16;
            if (CUTOUT && t.a < thr) { discard; }
            var c = t.rgb * base;
            // natural hue variety across a crown and between trees, less saturated
            let hv = vnoise3(p * 0.35) - 0.5;
            c *= vec3f(1.0 + hv * 0.25, 1.0, 1.0 - hv * 0.35);
            c = mix(vec3f(luminance(c)), c, 0.74);
            s.albedo = c * vec3f(1.15, 1.12, 0.92);
            // leaf-scale normal flicker from the painted texture
            let fl = vec3f(t.g - t.r, t.r + t.g - 0.3, t.b - t.g) * 2.0 + (hash22(floor(p.xz * 4.0) + floor(p.y * 4.0)).xyx - 0.5) * 0.6;
            s.n = normalize(n + fl * 0.2);
            // waxy but matte at canopy scale: a dark crown must not mirror the sky
            s.rough = 0.8;
            s.spec = 0.1;
            s.transl = 0.9;
            // crown self-occlusion: deep interior leaves get little skylight
            s.ao = mix(0.3, 1.0, pow(clamp(i.ao, 0.0, 1.0), 1.2));
            if (p.y < -0.3) { s.transl = 0.4; }
        }
        case 38u: { // a real leaf of a grown tree (trees.rs)
            let silver = i.aux > 1.5;
            let glow = select(i.aux, i.aux - 2.0, silver);
            // colour drifts a little over a crown and from tree to tree
            let hv = vnoise3(p * 0.35) - 0.5;
            var c = 1.3 * base * vec3f(1.0 + hv * 0.22, 1.0, 1.0 - hv * 0.3);
            let close = 1.0 - smoothstep(6.0, 16.0, dist);
            if (glow > 0.01) {
                let rib = 1.0 - smoothstep(0.03, 0.10, abs(uv.x));
                let side = 0.5 + 0.5 * sin((uv.y * 11.0 - abs(uv.x) * 2.2) * 6.283);
                c *= 1.0 + close * (rib * 0.45 + side * side * 0.10 - 0.05);
            }
            // the side turned to the ground is paler and dull
            let under = dot(n, v) < 0.0;
            if (under && glow > 0.01) {
                c = mix(c, vec3f(luminance(c)) * vec3f(1.55, 1.6, 1.45), select(0.12, 0.8, silver));
            }
            c = mix(vec3f(luminance(c)), c, 0.80);
            s.albedo = c;
            // matt: in the shade a glossy leaf would only mirror the sky
            s.rough = 0.97;
            s.spec = 0.12;
            // about as much light goes through a leaf as comes back from it, and greener:
            // the sky behind it lights this side too
            let behind = mix(vec3f(0.12, 0.11, 0.08), vec3f(0.36, 0.47, 0.65), 0.5 - 0.5 * s.n.y);
            s.emissive = c * vec3f(1.35, 1.25, 0.55) * behind * alive_ambient() * i.ao * min(2.0 * glow, 1.0);
            s.transl = 1.6 * glow;
        }
        case 24u: { // camera-local groundcover (grass, plants, litter, pebbles)
            let kind = i.local.x;
            let auv = atlas_uv(uv, i.aux);
            let t = textureSample(t_atlas, s_linear, auv);
            let fw = max(length(dpdx(auv)), length(dpdy(auv))) * 2048.0;
            let thr = mix(0.5, 0.33, smoothstep(1.0, 8.0, fw)) + (ign(i.pos.xy) - 0.5) * 0.14;
            if (CUTOUT && t.a < thr) { discard; }
            let hf = clamp(i.ao, 0.0, 1.0);
            if (kind < 0.5) {
                // blades take the terrain's macro grass tone so the lawn melts into the ground
                let mean = textureSampleLevel(t_atlas, s_linear, atlas_uv(vec2f(0.5), i.aux), 5.0).rgb;
                let tl = luminance(t.rgb) / max(luminance(mean), 0.01);
                let hue = t.rgb / max(mean, vec3f(0.01));
                s.albedo = base * mix(vec3f(tl), hue, 0.45) * 1.05;
                s.n = normalize(n * 0.5 + vec3f(0.0, 0.8, 0.0));
                // distant rings: the card stands for many blades, less self-shadowing
                s.ao = mix(0.32, 1.0, pow(hf, 0.7));
                // far away a card stands for many blades: only the dense dark base
                // survives the mips, so shade it as the sward's mean instead
                let farb = smoothstep(14.0, 40.0, dist);
                s.albedo = mix(s.albedo, base * mix(vec3f(1.0), hue, 0.3), farb);
                s.ao = mix(s.ao, 0.8 + 0.2 * hf, farb);
                s.transl = 0.8;
                s.rough = 0.85;
                s.spec = 0.08;
            } else if (kind < 1.5) {
                s.albedo = t.rgb * base * 0.95;
                s.n = normalize(n * 0.6 + vec3f(0.0, 0.6, 0.0));
                s.ao = mix(0.4, 1.0, hf);
                s.transl = 0.8;
                s.rough = 0.6;
                s.spec = 0.35;
            } else {
                s.albedo = t.rgb * base * 0.9;
                s.n = n;
                s.ao = 0.8;
                s.rough = 0.85;
                s.spec = 0.3;
            }
        }
        case 10u: { // bark: CC0 bark_willow scan (groundtex layer 2) over the procedural styles
            var c = base;
            let buv = vec2f(uv.x * 2.0, uv.y / 1.3);
            let bdu = duvx * vec2f(2.0, 1.0 / 1.3);
            let bdv = duvy * vec2f(2.0, 1.0 / 1.3);
            let ba = textureSampleGrad(t_ground_alb, s_repeat, buv, 2, bdu, bdv).rgb;
            let bd = textureSampleGrad(t_ground_dat, s_repeat, buv, 2, bdu, bdv);
            let bmean = textureSampleLevel(t_ground_alb, s_repeat, vec2f(0.5), 2, 12.0).rgb;
            let bl = luminance(ba) / max(luminance(bmean), 0.01);
            let tng = normalize(cross(vec3f(0.0, 1.0, 0.0), n) + vec3f(1e-4, 0.0, 0.0));
            let btg = normalize(cross(n, tng));
            let bt = bd.xy * 2.0 - 1.0;
            let close = 1.0 - smoothstep(15.0, 60.0, dist);
            if (i.aux > 4.5) {
                // a grown tree (trees.rs): its colour has the ridges already, the scan adds the
                // grain. No uv: laid on from two sides, upright.
                let w = n.x * n.x / max(n.x * n.x + n.z * n.z, 1e-4);
                let k = vec2f(1.4, 0.77);
                let ax = textureSampleGrad(t_ground_alb, s_repeat, p.zy * k, 2, gx.zy * k, gy.zy * k).rgb;
                let az = textureSampleGrad(t_ground_alb, s_repeat, p.xy * k, 2, gx.xy * k, gy.xy * k).rgb;
                let dx = textureSampleGrad(t_ground_dat, s_repeat, p.zy * k, 2, gx.zy * k, gy.zy * k);
                let dz = textureSampleGrad(t_ground_dat, s_repeat, p.xy * k, 2, gx.xy * k, gy.xy * k);
                let grain = luminance(mix(az, ax, w)) / max(luminance(bmean), 0.01);
                let d = mix(dz, dx, w);
                // smooth stems (palm, twigs) take less of it
                let rough = select(1.0, 0.45, i.aux > 6.5);
                c *= mix(1.0, clamp(grain, 0.35, 1.7), rough);
                s.n = normalize(n + (tng * (d.x * 2.0 - 1.0) + btg * (d.y * 2.0 - 1.0)) * 0.9 * close * rough);
                s.ao *= mix(1.0, d.w, 0.8 * rough);
            } else if (i.aux > 0.5 && i.aux < 1.5) {
                // palm: leaf-scar rings on a fibrous grey trunk
                let ring = smoothstep(0.0, 0.15, fract(uv.y / 0.12)) * 0.4 + 0.6;
                c *= ring * mix(1.0, clamp(bl, 0.6, 1.4), 0.6);
                s.n = normalize(n + (tng * bt.x + btg * bt.y) * 0.4 * close);
            } else if (i.aux > 3.5) {
                c *= 0.9 + 0.2 * vnoise(uv * vec2f(8.0, 2.0));
            } else {
                // furrowed / plated / olive: the scan's own relief and tone
                c *= clamp(mix(vec3f(bl), ba / max(bmean, vec3f(0.01)), 0.35), vec3f(0.35), vec3f(1.7));
                s.n = normalize(n + (tng * bt.x + btg * bt.y) * 0.9 * close);
                s.ao *= mix(1.0, bd.w, 0.8);
                // moss on the shaded lower trunk
                let moss = (1.0 - smoothstep(0.3, 2.5, uv.y)) * smoothstep(0.4, 0.7, vnoise(uv * vec2f(6.0, 1.5)));
                c = mix(c, vec3f(0.07, 0.10, 0.035), moss * 0.6);
            }
            s.albedo = c;
            s.rough = 0.9;
            s.spec = 0.4;
            s.albedo = mix(s.albedo, vec3f(0.05, 0.07, 0.03), smoothstep(0.5, -0.3, p.y) * 0.7);
        }
        case 11u: { // emissive
            s.albedo = vec3f(0.1);
            s.emissive = i.color.rgb * g.alive5.z; // [alive] lamps brighter at night
            s.rough = 0.3;
        }
        case 13u: { // rock (photoscan triplanar)
            s = rock_surface(p, n, base, i.ao, rock_wet(p, i.color.a), i.aux, dist, gx, gy);
        }
        case 32u: { // RockForge granite (the cliff under the falls), Rainline's wet look
            s = stone_surface(p, n, i.uv, i.aux, rock_wet(p, i.color.a), max(length(gx), length(gy)), dist, gx, gy);
            s.albedo *= i.color.rgb;
        }
        case 45u: { // basalt columns
            s = basalt_surface(p, n, i.uv, i.aux, max(length(gx), length(gy)), dist);
            s.albedo *= i.color.rgb;
        }
        case 36u: { // carved limestone (riviera.rs)
            s = worn_stone(p, n, base, i.aux, i.color.a, i.ao, dist, max(length(gx), length(gy)));
        }
        case 14u: { // skin (fish, sharks, rays)
            let top = smoothstep(-0.3, 0.6, n.y);
            s.albedo = mix(vec3f(0.85, 0.86, 0.85), base, mix(1.0, top, i.aux));
            s.albedo *= 0.9 + 0.2 * vnoise(i.local.xz * 8.0);
            s.rough = 0.35;
            s.spec = 1.0;
        }
        case 15u: { // gloss paint / gelcoat
            s.albedo = base;
            s.rough = 0.12;
            s.spec = 1.0;
            s.albedo = mix(s.albedo, vec3f(0.05, 0.08, 0.04), smoothstep(0.15, -0.4, p.y) * 0.8);
        }
        case 16u: { // paving: the terrain's limestone flags, world-aligned
            let pv = paving(p, gx, gy, length(g.cam_pos.xyz - p));
            s.albedo = pv.alb * base / vec3f(0.72, 0.70, 0.66);
            s.n = normalize(n + pv.dn * max(n.y, 0.0));
            s.rough = pv.rough;
            s.ao = pv.h;
        }
        case 17u: { // fabric
            let weave = (sin(uv.x * 600.0) * sin(uv.y * 600.0)) * 0.05;
            s.albedo = base * (0.95 + weave);
            s.rough = 0.95;
            s.spec = 0.3;
            s.transl = 0.6;
        }
        case 50u: { // the clothes people wear (play/cloth.rs)
            let px = max(max(length(gx), length(gy)), 1e-5);
            let k = worn_cloth(u32(i.aux + 0.5), uv, px, worn_print(i.color.a, uv, base, px));
            s.albedo = k.albedo;
            s.n = cloth_breeze(p, worn_normal(n, k.slope, gx, gy, duvx, duvy), uv, px);
            s.rough = k.rough;
            s.ao *= clamp(k.open, 0.3, 1.1);
            s.spec = 0.15 + k.gloss;
            s.transl = 0.10;
            // loose fibres catch the light of the sky along the edge of a shape
            let rim = pow(1.0 - clamp(dot(s.n, v), 0.0, 1.0), 3.0);
            s.emissive = mix(k.albedo, vec3f(luminance(k.albedo)) + 0.03, 0.35) * (k.sheen * rim * 0.9 * i.ao) * alive_ambient();
        }
        case 39u: { // coral, sponge and reef rock (sea_life.rs)
            let ax = normalize(i.upper);
            let az = normalize(i.lower);
            let turn = mat3x3f(ax, cross(az, ax), az);
            let seed = u32((fract(i.color.a) - 0.02) * 250.0 + 0.5);
            let k = reef_look(ReefAt(i.local, normalize(n * turn), vec3f(0.0, 1.0, 0.0) * turn, uv.x, uv.y, i.aux,
                u32(i.color.a), seed, max(max(length(gx), length(gy)), 1e-4), 1.0, vec3f(0.42, 0.36, 0.26)));
            s.albedo = k.albedo * base;
            s.n = normalize(turn * k.normal);
            s.rough = k.rough;
            s.spec = 0.4;
            s.transl = 0.15;
        }
        case 40u: { // fish, sharks and rays in their own colours (sea_life.rs)
            let close = 1.0 - smoothstep(1.5, 5.0, dist);
            let grain = vnoise3(i.local * 420.0) - 0.5;
            s.albedo = base * (1.0 + 0.12 * close * grain);
            s.rough = clamp(i.color.a, 0.18, 0.95);
            s.spec = 1.0;
        }
        case 46u: { // birds: feathers, horn, skin and eyes (play/birds.rs)
            s.albedo = base;
            s.rough = clamp(i.color.a, 0.05, 0.95);
            s.spec = 1.0;
            if (s.rough > 0.45) {
                // vanes scatter: hardly any mirror, a soft sheen at the rim
                s.spec = 0.35;
                s.rough = 0.85;
            }
            if (i.aux > 0.5 && i.aux < 1.5) {
                // the sun and the sky come through a wing that is held against them
                s.transl = 0.55;
            }
        }
        case 47u: { // hair and eyes of animals (play/beasts.rs)
            s.albedo = base;
            s.spec = 0.35;
            if (i.aux > 9.0) {
                // the ball of an eye: pupil, iris, its dark edge, the white
                let two = u32(i.color.a + 0.5);
                let hole = vec2f(f32(two / 64u), f32(two % 64u)) / 63.0;
                let c = u32(i.aux - 9.5);
                let five = vec3f(f32(c / 1024u), f32((c / 32u) % 32u), f32(c % 32u)) / 31.0;
                let r = length(uv);
                let px = max(length(duvx), length(duvy));
                let fibre = vnoise(vec2f(atan2(uv.y, uv.x) * 18.0, r * 3.0));
                var e = mix(base, five * five, smoothstep(0.35, 0.95, r)) * (0.80 + 0.40 * fibre);
                e *= 1.0 - 0.85 * smoothstep(0.86, 1.0, r);
                e = mix(e, vec3f(0.05, 0.035, 0.03), smoothstep(1.0 - px, 1.04 + px, r));
                let open = length(uv / max(hole, vec2f(0.02)));
                e = mix(vec3f(0.003), e, smoothstep(1.0 - px / max(hole.x, 0.05), 1.0 + px / max(hole.x, 0.05), open));
                s.albedo = e;
                s.rough = 0.06;
                s.spec = 1.0;
            } else {
                let ow = over_water(p.xz);
                let inland_h = p.y - (terrain_h(p.xz) - ow);
                let river_wet = select(0.0, 1.0 - smoothstep(0.04, 0.55, inland_h), ow < 20.0);
                let sea_wet = 1.0 - smoothstep(0.04, 0.55, p.y);
                let water_wet = max(river_wet, sea_wet);
                let rain_wet = g.alive1.w * smoothstep(-0.25, 0.55, n.y) * step(0.0, p.y + 0.2);
                let fur_wet = clamp(max(water_wet, rain_wet), 0.0, 1.0);
                let soak_opt = clamp(water_wet * (1.0 - g.alive1.w * 0.65), 0.0, 1.0);
                if (i.aux > 0.5) {
                    let wide = abs(duvx.y) + abs(duvy.y);
                    let k = floor(uv.x * 0.5 + 0.001);
                    let lock = fur_lock(uv.y, clamp(uv.x - 2.0 * k, 0.0, 1.0), fract(k * 0.618 + 0.05), fur_wet, wide);
                    if (CUTOUT && lock.open < 0.0) { discard; }
                    let mid = 1.0 - smoothstep(0.30, 0.75, wide);
                    let strand = vnoise(vec2f(uv.y * 2.6 + k * 7.3, (uv.x - 2.0 * k) * 1.3 + k * 3.1));
                    if (dot(n, v) < 0.0) { n = normalize(n - 1.2 * v * dot(n, v)); }
                    // the lock's own side, along which its hairs lie side by side
                    let side = normalize(gx * duvx.y + gy * duvy.y + vec3f(1e-6));
                    s.albedo = base * lock.shade * (1.0 + (strand - 0.5) * 0.62 * mid) * 1.04 * mix(1.0, 0.58, soak_opt);
                    s.n = normalize(n + side * (lock.side * 0.5 + (strand - 0.5) * 0.4 * mid));
                    s.rough = mix(0.62, 0.24, water_wet);
                    s.spec = mix(0.35, 0.85, water_wet);
                    s.transl = mix(0.25, 0.08, fur_wet);
                } else {
                    let hair = smoothstep(0.0, 0.006, uv.y);
                    let px = max(length(gx), length(gy));
                    let q = i.local;
                    let near = (1.0 - smoothstep(0.0008, 0.0035, px)) * hair;
                    let fine = vnoise(q.xy * 900.0 + q.z * 260.0) - 0.5;
                    let tuft = vnoise(q.zy * 170.0 + q.x * 90.0) - 0.5;
                    s.albedo = base * (1.0 + fine * 0.40 * near + tuft * 0.22 * hair * (1.0 - smoothstep(0.004, 0.015, px)));
                    s.albedo *= mix(1.0, 0.58, soak_opt * hair);
                    s.n = normalize(n + vec3f(tuft, fine, -tuft) * 0.22 * near);
                    let dry_rough = clamp(mix(i.color.a, max(i.color.a, 0.62), hair), 0.08, 0.95);
                    s.rough = mix(dry_rough, min(dry_rough, 0.24), water_wet * hair);
                    s.spec = mix(mix(0.9, 0.35, hair), 0.85, water_wet * hair);
                }
                // light catches in the tips along the outline
                let rim = pow(1.0 - clamp(dot(s.n, v), 0.0, 1.0), 3.0);
                s.albedo *= 1.0 + mix(0.5, 0.15, fur_wet) * rim;
            }
        }
        case 18u: { // coral
            let bumps = vnoise3(p * 6.0 + i.aux);
            s.albedo = base * (0.7 + 0.5 * bumps);
            s.n = normalize(n + (vec3f(vnoise3(p * 9.0), vnoise3(p * 9.0 + 3.0), vnoise3(p * 9.0 + 6.0)) - 0.5) * 0.8);
            s.rough = 0.8;
            s.transl = 0.2;
        }
        case 20u: { // copper / bronze
            let pat = clamp(i.aux + (fbm2(uv * 2.0 + p.xz * 0.2, 4) - 0.5) * 0.5, 0.0, 1.0);
            let streak = vnoise(vec2f(uv.x * 8.0, uv.y * 0.6));
            let copper = vec3f(0.80, 0.45, 0.30) * (0.7 + 0.3 * streak);
            let verd = vec3f(0.22, 0.50, 0.40) * (0.8 + 0.3 * streak);
            s.albedo = mix(copper, verd, smoothstep(0.3, 0.7, pat));
            s.metal = mix(1.0, 0.0, smoothstep(0.2, 0.6, pat));
            s.rough = mix(0.35, 0.75, pat);
        }
        case 22u: { // limestone ashlar wall
            s = dressed_stone(p, n, uv, base, i.aux, i.color.a, i.ao, dist, gx, gy, duvx, duvy, true);
        }
        case 23u: { // dressed stone trims (surrounds, sills, quoins, corbels, steps)
            s = dressed_stone(p, n, uv, base, i.aux, i.color.a, i.ao, dist, gx, gy, duvx, duvy, false);
        }
        case 25u: { // louvred shutter: angled slats in faded, chipped paint
            let pitch = 0.062;
            let f = fract(uv.y / pitch);
            let fr = uv_frame(n, gx, gy, duvx, duvy);
            let near = 1.0 - smoothstep(10.0, 40.0, dist);
            // slat profile: lit top lip, face tilting down-out, dark gap beneath
            let face = smoothstep(0.0, 0.18, f);
            s.n = normalize(n - fr[1] * mix(0.9, 0.35, face) * near * 0.8);
            let fade = smoothstep(0.35, 0.8, fbm2(uv * vec2f(1.5, 0.6) + base.rg * 9.0, 3));
            var c = mix(base, vec3f(luminance(base)) * 1.25 + 0.05, fade * 0.45);
            let chip = smoothstep(0.74, 0.8, fbm2(uv * vec2f(9.0, 4.0) + base.gb * 5.0, 3));
            c = mix(c, vec3f(0.36, 0.29, 0.21), chip * 0.8);
            s.albedo = c * mix(0.35, 1.0, face) * (0.92 + 0.12 * vnoise(vec2f(uv.x * 40.0, uv.y * 2.0)));
            s.ao = i.ao * mix(0.45, 1.0, face);
            s.rough = 0.62 + chip * 0.3;
        }
        case 26u: { // terracotta (pots, planters): fired clay, lime bloom, moss at the foot
            let c0 = base * (0.85 + 0.25 * fbm2(uv * 4.0 + p.xz, 3)) * (0.9 + 0.1 * vnoise(uv * 40.0));
            let bloom = smoothstep(0.55, 0.8, fbm2(uv * vec2f(2.0, 5.0) + p.xz * 3.0, 3));
            var c = mix(c0, vec3f(0.78, 0.74, 0.66), bloom * 0.45);
            c = mix(c, vec3f(0.12, 0.14, 0.06), smoothstep(0.6, 0.85, fbm2(uv * 6.0 + 3.0, 3)) * 0.35);
            s.albedo = c;
            s.rough = 0.92;
        }
        case 27u: { // wrought iron: matt black paint over rust
            let r = smoothstep(0.5, 0.8, fbm2(uv * 6.0 + p.xz * 2.0 + p.y, 3));
            s.albedo = mix(base, vec3f(0.22, 0.09, 0.04), r * 0.8);
            s.metal = 0.35 * (1.0 - r);
            s.rough = 0.55 + 0.35 * r;
        }
        case 28u: { // modelled clay barrel tile (rooftile.rs), fades into the roof plane
            let fade = smoothstep(32.0, 42.0, dist);
            if (CUTOUT && ign(i.pos.xy) < fade) { discard; }
            var c = base * (0.86 + 0.28 * fbm2(uv * vec2f(5.0, 2.0) + p.xz * 1.7, 3)) * (0.94 + 0.1 * vnoise(uv * 30.0 + p.xz * 9.0));
            let age = fbm2(p.xz * 0.15 + 3.0, 3);
            c = mix(c, vec3f(luminance(c)) * vec3f(1.12, 0.96, 0.84), 0.18 + 0.3 * age);
            let up = clamp(n.y, 0.0, 1.0);
            // pale crust lichen on the sunny crowns, grey-green rosettes
            let lich = smoothstep(0.58, 0.82, fbm2(p.xz * 3.1 + vec2f(p.y * 1.7, 0.0), 4)) * smoothstep(0.4, 0.9, up);
            c = mix(c, vec3f(0.66, 0.64, 0.52), lich * (0.25 + 0.4 * age));
            // moss cushions in the channels and laps; per-tile weight in aux, clustered
            let clump = smoothstep(0.42, 0.72, fbm2(p.xz * 0.9 + 11.0, 3));
            let lap = 1.0 - smoothstep(0.0, 0.22, uv.y);
            let moss = clamp(i.aux * clump * (0.5 + 0.7 * lap) * smoothstep(0.55, 0.8, fbm2(p.xz * 6.0 + p.y, 3) + 0.25), 0.0, 1.0);
            c = mix(c, vec3f(0.11, 0.14, 0.05) * (0.8 + 0.4 * vnoise(p.xz * 30.0)), moss * 0.85);
            // soot / dust in the laps
            c *= 1.0 - 0.25 * lap * (1.0 - up * 0.5);
            s.albedo = c;
            let fr = uv_frame(n, gx, gy, duvx, duvy);
            let bump = vec2f(fbm2(uv * 18.0 + p.xz * 3.0, 2), fbm2(uv * 18.0 + p.xz * 3.0 + 5.0, 2)) - 0.5;
            s.n = normalize(n + (fr[0] * bump.x + fr[1] * bump.y) * (0.25 + moss * 0.6));
            s.rough = mix(0.82, 0.97, moss);
            s.spec = 0.6;
        }
        case 29u: { // flagstones with whitewashed joints (island lanes, steps)
            // irregular rectangular flags in staggered courses, joints painted with lime
            let row_w = 0.55 + 0.25 * hash12(vec2f(floor(uv.y / 0.6), 3.0));
            let cell = bricks(uv + vec2f(0.0, 0.0), vec2f(row_w, 0.6), 0.37 + 0.2 * hash12(vec2f(floor(uv.y / 0.6), 7.0)));
            let id = cell.xy;
            let h = hash12(id);
            let wob = (vnoise(uv * 9.0) - 0.5) * 0.05;
            let ex = min(cell.z, 1.0 - cell.z) * row_w + wob;
            let ey = min(cell.w, 1.0 - cell.w) * 0.6 + wob;
            let e = min(ex, ey);
            let joint = 1.0 - smoothstep(0.012, 0.03, e);
            var stone = base * mix(vec3f(0.62, 0.6, 0.56), vec3f(0.78, 0.74, 0.66), h) * (0.85 + 0.3 * fbm2(uv * 3.0 + id, 3));
            stone *= 1.0 - 0.25 * smoothstep(0.55, 0.8, fbm2(uv * 0.7 + id * 0.3, 3)); // footworn grime
            let wash = clamp(i.aux, 0.0, 1.0) * (0.75 + 0.25 * smoothstep(0.3, 0.6, fbm2(uv * 4.0, 3)));
            let lime = vec3f(0.92, 0.91, 0.87) * (0.9 + 0.1 * vnoise(uv * 40.0));
            s.albedo = mix(stone, mix(stone * 0.5, lime, wash), joint);
            let fr = uv_frame(n, gx, gy, duvx, duvy);
            let bevel = smoothstep(0.0, 0.05, e);
            s.n = normalize(n + (fr[0] * (vnoise(uv * 5.0 + id) - 0.5) + fr[1] * (vnoise(uv * 5.0 + id + 3.0) - 0.5)) * 0.12 * bevel);
            s.ao = i.ao * mix(0.7, 1.0, bevel);
            s.rough = mix(0.72, 0.9, joint);
        }
        case 41u: { // split stone underfoot
            let px = max(length(duvx), length(duvy));
            if (i.aux >= 1.0) {
                s = paved_limestone(uv, n, base, i.aux - 1.0, i.ao, px);
            } else {
                s = flag_stone(uv, n, base, i.aux, i.ao, px);
            }
        }
        case 43u: { // guns (combat/guns.rs)
            let q = i.local;
            let near = 1.0 - smoothstep(4.0, 14.0, dist);
            let hands = fbm2(q.zy * 38.0 + q.x * 21.0, 3);
            if (i.aux < 0.5) {
                // anodised or blued: rubbed to bare metal on the edges, darker with oil in patches
                let rub = smoothstep(0.35, 0.75, i.color.a * (0.45 + 0.9 * hands));
                let fine = vnoise(vec2f(q.z * 60.0, (q.x + q.y) * 1900.0));
                s.albedo = mix(base * (0.80 + 0.40 * hands), vec3f(0.36, 0.355, 0.35), rub * 0.75);
                s.albedo *= 1.0 + (fine - 0.5) * 0.14 * near;
                s.metal = 0.45 + 0.3 * rub;
                s.rough = 0.46 - 0.12 * rub + 0.16 * (hands - 0.5) + 0.08 * (fine - 0.5) * near;
            } else if (i.aux < 1.5) {
                // moulded, with a fine grain and a shine where hands have been
                let grain = vnoise(q.zy * 1500.0 + q.x * 900.0);
                s.albedo = base * (0.90 + 0.16 * hands) * (1.0 + (grain - 0.5) * 0.35 * near);
                s.albedo = mix(s.albedo, base * 1.7 + 0.01, i.color.a * smoothstep(0.45, 0.7, hands) * 0.5);
                s.rough = 0.70 - 0.20 * hands;
                s.spec = 0.6;
            } else if (i.aux < 2.5) {
                s.albedo = base * (0.92 + 0.12 * hands);
                s.rough = 0.34;
            } else if (i.aux > 9.5) {
                // boards (play/smash.rs), their grain along x, y or z; from 13 on painted
                let k = i32(i.aux + 0.5) - 10;
                let painted = k > 2;
                let a = k % 3;
                let along = q[a];
                let c = vec2f(q[(a + 1) % 3], q[(a + 2) % 3]);
                let across = c.x + c.y * 0.83;
                let bow = fbm2(vec2f(along * 2.1, across * 9.0), 3);
                // rings cut lengthwise: wide pale spring wood, thin dark lines
                let line = fract(across * 38.0 + bow * 6.0 + along * 0.5);
                let ring = smoothstep(0.35, 0.95, line) * (1.0 - smoothstep(0.95, 1.0, line));
                let fibre = vnoise(vec2f(along * 26.0, across * 900.0));
                let crack = smoothstep(0.79, 0.88, vnoise(vec2f(along * 5.0, across * 210.0)));
                let grey = smoothstep(0.35, 0.75, fbm2(vec2f(along * 1.7 + 5.0, across * 14.0), 3));
                var wood = base;
                if (painted) { wood = vec3f(0.33, 0.29, 0.24); }
                wood = mix(wood, vec3f(dot(wood, vec3f(0.33))) * vec3f(1.04, 1.0, 0.94), 0.60 * grey);
                wood *= (0.82 + 0.36 * bow) * (1.0 - 0.17 * ring) * (1.0 + (fibre - 0.5) * 0.30 * near);
                wood *= 1.0 - 0.45 * crack * near;
                s.rough = 0.84;
                s.spec = 0.5;
                if (painted) {
                    // it flakes along the grain, first where edges are knocked and by the ground
                    let flake = 0.55 * fbm2(vec2f(along * 9.0, across * 60.0), 4) + 0.45 * hands;
                    let gone = smoothstep(0.67, 0.72, flake + 0.20 * i.color.a);
                    let coat = base * (0.88 + 0.16 * bow) * (1.0 - 0.05 * ring) * (1.0 - 0.18 * crack * near);
                    s.albedo = mix(coat, wood, gone);
                    s.rough = mix(0.50, 0.84, gone);
                } else {
                    s.albedo = mix(wood, wood * 1.25, i.color.a * hands);
                }
            } else if (i.aux > 4.5) {
                // enamel on steel: dull with dust, chipped and rusty on its hoops and rims
                let blot = 0.5 * fbm2(q.xz * 21.0 + q.y * 17.0, 4) + 0.5 * fbm2(q.zy * 74.0 + q.x * 57.0, 3);
                let chip = smoothstep(0.56, 0.62, blot + 0.30 * i.color.a);
                let runs = fbm2(vec2f(atan2(q.z, q.x) * 14.0, q.y * 2.2), 3);
                s.albedo = base * (0.78 + 0.40 * hands);
                s.albedo = mix(s.albedo, s.albedo * vec3f(0.55, 0.50, 0.45), smoothstep(0.52, 0.80, runs) * 0.7);
                s.albedo = mix(s.albedo, vec3f(0.115, 0.048, 0.022) * (0.6 + 0.9 * vnoise(q.zy * 210.0 + q.x * 170.0)), chip);
                s.rough = mix(0.42 + 0.22 * hands, 0.88, chip);
                s.spec = 0.8;
            } else if (i.aux > 3.5) {
                // rust: dark scale, orange where it is fresh, pits, bare iron on rubbed edges
                let blot = 0.45 * fbm2(q.xz * 34.0 + q.y * 27.0, 4) + 0.55 * fbm2(q.zy * 95.0 + q.x * 71.0, 3);
                let pit = vnoise(q.zy * 420.0 + q.x * 310.0);
                s.albedo = mix(vec3f(0.042, 0.026, 0.020), base * vec3f(1.15, 1.25, 1.3), smoothstep(0.36, 0.66, blot + 0.18 * (hands - 0.5)));
                s.albedo *= 1.0 - 0.45 * smoothstep(0.55, 0.85, pit) * near;
                let bare = i.color.a * smoothstep(0.50, 0.75, hands);
                s.albedo = mix(s.albedo, vec3f(0.27, 0.26, 0.25), bare * 0.7);
                s.metal = 0.6 * bare;
                s.rough = 0.86 - 0.35 * bare;
                s.spec = 0.5;
            } else {
                // walnut: dark rings that run the length of the stock, open pores, rubbed oil
                let wave = fbm2(vec2f(q.z * 7.0, q.y * 24.0 + q.x * 9.0), 3);
                let ring = 0.5 + 0.5 * sin((q.y * 0.9 + q.x * 0.5) * 620.0 + wave * 22.0 + q.z * 9.0);
                let pore = smoothstep(0.62, 0.85, vnoise(vec2f(q.z * 70.0, (q.y + q.x * 0.7) * 1500.0)));
                s.albedo = base * mix(0.68, 1.22, ring * 0.45 + wave * 0.55) * (1.0 - 0.45 * pore * near);
                s.rough = 0.36 + 0.14 * pore;
                s.spec = 0.8;
            }
        }
        case 42u: { // the rink's ice (rink.rs)
            let px = max(length(gx), length(gy));
            // painted white under two fingers of ice, with its lines
            var c = vec3f(0.62, 0.68, 0.72) * (0.93 + 0.10 * fbm2(uv * 0.7, 3));
            let soft = max(px, 0.012);
            let middle = 1.0 - smoothstep(0.15 - soft, 0.15 + soft, abs(uv.y));
            let ends = 1.0 - smoothstep(0.03 - soft, 0.03 + soft, abs(abs(uv.y) - i.aux));
            let blue = 1.0 - smoothstep(0.13 - soft, 0.13 + soft, abs(abs(uv.y) - 0.42 * i.aux));
            let ring = 1.0 - smoothstep(0.03 - soft, 0.03 + soft, abs(length(uv) - 2.3));
            c = mix(c, vec3f(0.42, 0.030, 0.035), max(max(middle, ends), ring) * 0.85);
            c = mix(c, vec3f(0.030, 0.085, 0.36), blue * 0.85);
            // every cut is a wide round, as an edge leaves it; far off they are a haze
            var cuts = 0.0;
            for (var k = 0u; k < 5u; k++) {
                let kk = f32(k);
                let turn = 0.7 + kk * 1.9;
                let q = vec2f(uv.x * cos(turn) - uv.y * sin(turn), uv.x * sin(turn) + uv.y * cos(turn)) / (1.7 + 0.45 * kk) + kk * 7.3;
                let cell = floor(q);
                let f = q - cell - 0.5;
                let h = fract(sin(vec2f(dot(cell, vec2f(127.1, 311.7)), dot(cell, vec2f(269.5, 183.3))) + kk) * 43758.5453);
                let r = 1.2 + 4.0 * h.x;
                let off = abs(length(f - vec2f(cos(h.y * 6.28), sin(h.y * 6.28)) * r) - r + 0.3 * (h.x - 0.5)) * (1.7 + 0.45 * kk);
                let wide = 0.0022;
                let line = saturate(1.0 - off / max(wide, px)) * min(wide / max(px, 1e-5), 1.0);
                let ends_soft = smoothstep(0.5, 0.36, abs(f.x)) * smoothstep(0.5, 0.36, abs(f.y));
                cuts = max(cuts, line * ends_soft);
            }
            // what blades scrape off lies about, most of it along the boards
            let shut = 1.0 - i.color.a;
            let snow = smoothstep(0.62, 1.05, fbm2(uv * vec2f(1.1, 0.6) + 4.0, 4) + 0.55 * shut * shut + 0.12 * vnoise(uv * 23.0));
            s.albedo = mix(c, vec3f(0.80, 0.84, 0.87), max(0.75 * cuts, 0.85 * snow));
            s.rough = mix(0.16, 0.85, max(0.5 * cuts, snow));
            s.spec = 1.0;
            let sway = vec2f(vnoise(uv * 0.9 + 3.0), vnoise(uv * 0.9 + 17.0)) - 0.5;
            s.n = normalize(n + vec3f(sway.x, 0.0, sway.y) * 0.012);
        }
        case 48u: { // Kotor's 2.1 m base aggregate and 2.2 m repair scans
            let a = land_fetch(0, 4, p.xz / 2.1, gx.xz / 2.1, gy.xz / 2.1);
            let rot = rot2(0.46);
            let repair_uv = rot * p.xz / 2.2 + vec2f(0.42, 0.63);
            let b = land_fetch(0, 5, repair_uv, rot * gx.xz / 2.2, rot * gy.xz / 2.2);
            let patch_noise = fbm2(p.xz * 0.41, 4) + (vnoise(p.xz * 8.2) - 0.5) * 0.08;
            let repair_mix = smoothstep(0.51, 0.60, patch_noise);
            let shoulder = i.color.r * (0.50 + 0.50 * vnoise(p.xz * 8.5));
            let grit = smoothstep(0.61, 0.90, vnoise(p.xz * 62.0)) * shoulder;
            let tracks = exp(-pow((abs(uv.x) - 0.71) * 4.2, 2.0));
            let flow_break = 0.24 + 0.76 * smoothstep(0.15, 0.78, fbm2(vec2f(uv.y * 1.65, uv.x * 8.0), 3));
            let regional_film = pow(clamp(i.aux, 0.0, 1.0), 1.35) * (0.36 + 0.64 * flow_break);
            let film = clamp(mix(i.aux * flow_break * 0.89, regional_film, g.dome0.w), 0.0, 1.0);
            let aggregate = mix(a[0].rgb, b[0].rgb * 0.69, repair_mix);
            let drained = mix(aggregate, vec3f(0.19, 0.161, 0.127), shoulder * (0.34 + 0.39 * grit));
            s.albedo = drained * (1.0 - 0.16 * tracks) * mix(1.0, 0.57, film);
            let na = a[1].xy * 2.0 - 1.0;
            let nb = transpose(rot) * (b[1].xy * 2.0 - 1.0);
            let relief = mix(na, nb, repair_mix) * (0.98 - 0.70 * film);
            s.n = normalize(n + vec3f(relief.x, 0.0, -relief.y));
            let dry_rough = clamp(mix(a[1].z, b[1].z, repair_mix), 0.66 + g.dome0.w * 0.15, 0.97);
            s.rough = mix(dry_rough, mix(0.13, 0.24, g.dome0.w), film);
            s.spec = mix(0.50 - g.dome0.w * 0.15, 1.05, film);
        }
        case 51u: { // open flesh (play/gash.rs)
            // what the sun and the sky send into the flesh beside it comes out here too: a narrow
            // cut glows red where a crack in stone is black
            let lit = shadow_at(p + n * 0.015, n) * cloud_shadow(p) * (0.35 + 0.65 * max(dot(n, sun_dir()), 0.0));
            let near = 1.0 - smoothstep(0.0004, 0.0016, max(length(gx), length(gy)));
            // lobes of fat, strands of meat along the limb
            let lobe = vnoise(uv * 800.0) * 0.6 + vnoise(uv * 1900.0) * 0.4;
            let strand = vnoise(uv * vec2f(120.0, 2400.0)) * 0.6 + vnoise(uv * vec2f(300.0, 5200.0)) * 0.4;
            let lip = smoothstep(3.0, 3.6, i.aux);
            let dried = smoothstep(1.2, 1.8, i.aux) * (1.0 - lip);
            let bump = mix(lobe, strand, saturate(i.aux - 2.0 * dried) * (1.0 - lip));
            let c = base * (1.0 + (bump - 0.5) * 0.9 * near);
            s.albedo = c * 0.55;
            s.emissive = c * (0.75 * sun_radiance() * lit / PI + 0.40 * sky_reflect(n));
            s.n = normalize(n + (bump - 0.5) * 0.7 * near * normalize(gy + vec3f(1e-7)));
            s.emissive *= 1.0 - 0.45 * dried;
            s.rough = mix(0.22, 0.55, max(dried, lip));
            s.spec = mix(1.0, 0.45, dried) * (1.0 - 0.9 * lip);
        }
        case 49u: { // Kotor retaining limestone and irregular moss colonies
            s = dressed_stone(p, n, uv, base, i.aux, i.color.a, i.ao, dist, gx, gy, duvx, duvy, true);
            let q = vec2f(uv.x, -uv.y) / 2.0;
            let moss = land_fetch(0, 6, q, vec2f(duvx.x, -duvx.y) * 0.5, vec2f(duvy.x, -duvy.y) * 0.5);
            let foot = 1.0 - smoothstep(0.09, 0.66, max(0.0, p.y - (i.aux - 1000.0)));
            let noise = fbm2(uv * vec2f(2.3, 4.6) + p.xz * 0.75, 4);
            let cover = smoothstep(0.42, 0.66, noise + foot * 0.28) * (0.36 + 0.55 * foot);
            let moss_green = vec3f(0.105, 0.151, 0.043) * (0.54 + 1.50 * luminance(moss[0].rgb));
            let grain = 0.80 + 0.28 * luminance(moss[0].rgb);
            let base_stone = s.albedo * grain * mix(1.0, 0.78, foot);
            s.albedo = mix(base_stone, moss_green, cover);
            let fr = uv_frame(n, gx, gy, duvx, duvy);
            s.n = normalize(mix(s.n, frame_n(fr, moss[1], 0.97), 0.28 + 0.60 * cover));
            s.rough = mix(s.rough, max(0.66, moss[1].z), 0.50 + 0.28 * cover);
        }
        case 21u: { // concrete
            // seen flat from the side it faces most
            let an = abs(n);
            var q = p.xz;
            if (an.x > an.y && an.x > an.z) { q = p.zy; } else if (an.z > an.y) { q = p.xy; }
            let px = max(length(gx), length(gy));
            let cloud = fbm2(q * 0.9 + 3.0, 4);
            let damp = fbm2(q * vec2f(3.1, 2.3) + 11.0, 4);
            // sand and cement between the grains, gone where a pixel is wider than they are
            let sand = (vnoise(q * 620.0) - 0.5) * (1.0 - smoothstep(0.0006, 0.0022, px));
            let grit = (vnoise(q * 190.0) - 0.5) * (1.0 - smoothstep(0.002, 0.007, px));
            // bubbles that stood against the form: few, round, of all sizes, with a lit lower lip
            var hole = 0.0;
            var lip = 0.0;
            for (var k = 0; k < 2; k++) {
                let many = select(17.0, 46.0, k == 1);
                let cell = floor(q * many);
                let h = hash12(cell + 7.0 * f32(k));
                let r = (0.05 + 0.20 * fract(h * 57.0)) * step(0.80, h);
                let o = fract(q * many) - vec2f(0.3 + 0.4 * fract(h * 131.0), 0.3 + 0.4 * fract(h * 211.0));
                let soft = max(px * many, 0.02);
                let show = 1.0 - smoothstep(0.25, 0.8, px * many);
                hole = max(hole, (1.0 - smoothstep(r - soft, r + 0.2 * soft, length(o))) * step(0.01, r) * show);
                lip = max(lip, (1.0 - smoothstep(0.0, 0.05, abs(length(o) - r - 0.03))) * step(0.01, r) * smoothstep(0.0, r, -o.y) * show * 0.5);
            }
            // a hair crack here and there
            let vein = abs(fbm2(q * 1.3 + 0.12 * fbm2(q * 9.0, 2) + 31.0, 3) - 0.5);
            let crack = (1.0 - smoothstep(0.0008, 0.0030 + px * 1.5, vein)) * smoothstep(0.52, 0.66, fbm2(q * 0.55 + 71.0, 2)) * (1.0 - smoothstep(0.004, 0.02, px));
            s.albedo = base * (0.80 + 0.36 * cloud) * (1.0 + 0.30 * sand + 0.22 * grit);
            s.albedo = mix(s.albedo, s.albedo * vec3f(0.70, 0.68, 0.64), smoothstep(0.50, 0.78, damp) * 0.75);
            s.albedo *= (1.0 - 0.62 * hole) * (1.0 + 0.16 * lip) * (1.0 - 0.45 * crack);
            s.ao *= 1.0 - 0.5 * hole;
            s.rough = 0.86 - 0.14 * smoothstep(0.45, 0.7, cloud) + 0.10 * hole;
        }
        default: {}
    }
    if (i.mat == 30u) {
        return cave_shade(i, n, v, dist, max(length(gx), length(gy)), gx, gy);
    }
    s.ao *= cave_sky(p);
    var sh = 1.0;
    if (i.mat != 11u) {
        sh = shadow_at(p, n) * cloud_shadow(p);
    }
    if (i.mat == 37u) {
        s.albedo = i.color.rgb;
        s.n = normalize(i.normal);
        s.rough = 0.9;
        s.spec = 0.1;
        let l = sun_dir();
        sh = shadow_at(p, s.n);
        let sun = hair_sun(s.albedo, s.n, v, l, sh) + hair_shine(s.albedo, normalize(i.local), s.n, v, l) * sh;
        s.emissive = sun * sun_radiance() * cloud_shadow(p) / PI;
        sh = 0.0;
    }
    var col = shade(s, p, v, sh);
    if (((i.mat == 9u || i.mat == 24u) && p.y > -0.3) || (i.mat == 38u && i.aux > 0.0)) {
        // thin-leaf subsurface: warm-green light through leaves facing away
        // from the sun, strongest looking toward it (forward scattering)
        let l = sun_dir();
        let fwd = pow(clamp(dot(-v, l), 0.0, 1.0), 4.0);
        let thru = clamp(-dot(s.n, l), 0.0, 1.0) * 0.35 + fwd * 0.9;
        col += s.albedo * vec3f(1.05, 1.15, 0.45) * sun_radiance() * sh * thru * s.ao * 0.5;
    }
    if (p.y < 0.0 && i.mat != 11u && !way_in(p)) {
        // underwater objects get caustics too
        let c = caustic(p.xz, g.cam_pos.w);
        col += s.albedo * sun_radiance() * sh * c * 0.3 * max(s.n.y, 0.0) * smoothstep(0.1, 1.0, -p.y);
    }
    if (g.cam_pos.y > 0.0 || p.y > 0.0) {
        col = apply_fog(col, p);
    }
    return vec4f(col, out_a);
}
