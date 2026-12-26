// False in the sea's pipeline: only inland water can `discard`, and a shader without it
// lets the GPU skip the sea behind the land before shading it.
override INLAND: bool = true;
// Sea, inland water and clear glass. Prepended with common.wgsl.
//
// The sea (kind 100) is the engine's 3-cascade JONSWAP IFFT ocean
// (foreplay_render::neptune::ocean, cascades tiled at 250 / 67 / 17 m like
// FluxFluid v2 `sample_ifft_disp`) with Hyper's coastal sea shading ported
// from hyper_land.wgsl: shoaling rollers, swash lips, capillary ripples,
// screen-space refraction / reflection, crest SSS and the underwater view.
// Inland water (101 lake, 102 river, 103 pool) keeps its own path below.

struct WIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) mat: u32,
    @location(5) aux: f32,
    @location(6) wind: f32,
    @location(7) ao: f32,
}

struct WOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) kind: u32,
    @location(2) flow: vec2f,
    @location(3) foam: f32,
    @location(4) depth: f32,
    @location(5) swell_n: vec3f,
    // sea: undisplaced xz (IFFT lookups) and the displacement amplitude used
    @location(6) raw_xz: vec2f,
    @location(7) amp: f32,
}

// ================================================================== engine IFFT ocean (group 1)
@group(1) @binding(0) var t_ocean_disp: texture_2d_array<f32>;
@group(1) @binding(1) var t_ocean_nf: texture_2d_array<f32>;
@group(1) @binding(2) var s_ocean: sampler;
const SET_VEC4: u32 = 112u;
struct OceanParams {
    surf: vec4f,    // surf beach x, z; seaward dir x, z
    harbor: vec4f,  // harbour bay x, z; calm radius
    cfg: vec4f,     // x amplitude, y wind 0..1, z lagoon calm
    // the surf beach's breaking set (foreplay_gameplay::SurfSet, ocean.rs)
    set0: vec4f,    // beach x, z; seaward dir x, z
    set1: vec4f,    // omega, h0, gamma, peak
    set2: vec4f,    // break_s, tan(peel), half extent, fade_s
    set3: vec4f,    // table step ds, table length
    set_phase: array<vec4f, SET_VEC4>,
    set_hshoal: array<vec4f, SET_VEC4>,
    // the sheet that curls over on it (breaker.rs, breaker.wgsl)
    brk0: vec4f,    // first age, last age, pace, width for height
    brk1: vec4f,    // speed of a crest, on, height for the set's, taller than the tank's
    brk_size: array<vec4f, 24>,
}
@group(1) @binding(3) var<uniform> ocean: OceanParams;

const OCEAN_TILE = vec3f(250.0, 67.0, 17.0);
const OCEAN_TEXELS: f32 = 128.0;

fn sq(x: f32) -> f32 { return x * x; }

// Clear tropical (Jerlov I) sea optics, per metre: diffuse attenuation Kd
// (downwelling to the bed), beam attenuation c (up the view path) and the
// deep-water remote-sensing reflectance (sr^-1, folded with 1/pi).
// Red follows pure water (a(610 nm) ~ 0.27/m, Pope & Fry), so the sand in
// half a metre of water already turns aqua rather than staying white.
const SEA_KD = vec3f(0.36, 0.072, 0.032);
const SEA_C = vec3f(0.34, 0.090, 0.052);
const SEA_RRS = vec3f(0.0007, 0.0065, 0.0185);
// Fresh water (per metre): the river carries fine silt and a little humic
// stain (blue absorbed, green-brown cast); the lake is clearer and bluer.
const RIVER_KD = vec3f(0.52, 0.17, 0.21);
const RIVER_C = vec3f(0.62, 0.30, 0.34);
const RIVER_RRS = vec3f(0.0030, 0.0060, 0.0038);
const LAKE_KD = vec3f(0.42, 0.095, 0.075);
const LAKE_C = vec3f(0.48, 0.17, 0.16);
const LAKE_RRS = vec3f(0.0011, 0.0058, 0.0080);
const WATER_IOR: f32 = 1.333;
// upwelling radiance crossing the surface: (1 - F) / n^2 at near-normal exit
const BED_EXIT: f32 = 0.98 / (1.333 * 1.333);

// Where the view ray, bent by Snell's law at the surface, meets the bed
// (the terrain heightfield): its screen position, the path length in the
// water and the water depth over that point of the bed.
struct BedHit {
    uv: vec2f,
    path: f32,
    bed_depth: f32,
    ok: bool,
}

fn refract_bed(p: vec3f, d: vec3f, n: vec3f, vdepth: f32, surf_z: f32, screen_uv: vec2f) -> BedHit {
    var o = BedHit(vec2f(0.0), 0.0, vdepth, false);
    var rd = refract(d, n, 1.0 / WATER_IOR);
    if (dot(rd, rd) < 1e-4) { return o; }
    rd = normalize(rd);
    let down = max(-rd.y, 0.06);
    var len = vdepth / down;
    for (var k = 0; k < 3; k++) {
        let q = p + rd * len;
        len = clamp((p.y - terrain_h(q.xz)) / down, 0.0, 80.0);
    }
    let q = p + rd * len;
    let c = g.view_proj * vec4f(q, 1.0);
    if (c.w <= 0.05) { return o; }
    var uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    // the bent bed lies off screen (looking down at the frame's edge): the nearer the edge, the
    // shorter the shift, so that neighbours never read the same row and draw it out into streaks
    let du = uv - screen_uv;
    let room = max(select(screen_uv, 1.0 - screen_uv, du > vec2f(0.0)) * 0.6, vec2f(1e-4));
    let want = max(abs(du) / room, vec2f(1e-4));
    let k = min((1.0 - exp(-want.x)) / want.x, (1.0 - exp(-want.y)) / want.y);
    uv = screen_uv + du * k;
    // something in front of the water at that pixel (a hull, a rock above
    // the surface) hides the bent bed: no refraction there
    let sd = textureSampleLevel(t_scene_depth, s_clamp, uv, 0);
    if (sd > 0.0 && linear_depth(sd) < surf_z) { return o; }
    o.uv = uv;
    o.path = len;
    o.bed_depth = max(p.y - terrain_h(q.xz), 0.0);
    o.ok = true;
    return o;
}

// Flow-map ripples (two phases half a cycle apart, triangle-blended) so the
// pattern travels with the current without ever shearing or popping.
fn flow_ripple_grad(xz: vec2f, t: f32, flow: vec2f, scale: f32, footprint: f32) -> vec2f {
    let cyc = 1.6;
    let f0 = fract(t / cyc);
    let f1 = fract(t / cyc + 0.5);
    let w = abs(2.0 * f0 - 1.0);
    let g0 = ripple_grad(xz - flow * (f0 * cyc), t, vec2f(0.0), scale, footprint);
    let g1 = ripple_grad(xz - flow * (f1 * cyc) + vec2f(17.3, 5.1), t, vec2f(0.0), scale, footprint);
    return mix(g0, g1, w);
}
fn floor_depth_px(vd: f32) -> f32 { return min(vd, 12.0); }

fn sea_still_depth(xz: vec2f) -> f32 {
    return max(-terrain_h(xz), 0.0);
}

// Open-ocean energy reaching a point: the reef calms the lagoon shelf and
// the harbour breakwater calms the bay.
fn sea_energy(xz: vec2f, depth: f32) -> f32 {
    let reef = mix(ocean.cfg.z, 1.0, smoothstep(9.0, 30.0, depth));
    let hb = mix(0.3, 1.0, smoothstep(ocean.harbor.z * 0.55, ocean.harbor.z, distance(xz, ocean.harbor.xy)));
    return ocean.cfg.x * reef * hb;
}

// Breaking-surf weight: strongest on the surf beach, gentle elsewhere, none in the harbour.
fn surf_weight(xz: vec2f) -> f32 {
    let sb = 1.0 - smoothstep(90.0, 340.0, distance(xz, ocean.surf.xy));
    let hb = smoothstep(ocean.harbor.z * 0.7, ocean.harbor.z * 1.2, distance(xz, ocean.harbor.xy));
    return mix(0.28, 1.0, sb) * hb;
}

// Bigger breakers on the surf beach (open to the swell), Hyper-sized elsewhere.
fn surf_gain(xz: vec2f) -> f32 {
    return 1.0 + 1.6 * (1.0 - smoothstep(90.0, 340.0, distance(xz, ocean.surf.xy)));
}

// FluxFluid v2 sample_ifft_disp, with a Nyquist-safe mip for the local grid cell.
fn ocean_disp(xz: vec2f, cell: f32) -> vec4f {
    let tx = OCEAN_TILE / OCEAN_TEXELS;
    let l = max(log2(vec3f(cell * 2.0) / tx), vec3f(0.0));
    let d0 = textureSampleLevel(t_ocean_disp, s_ocean, xz / OCEAN_TILE.x, 0, l.x);
    let d1 = textureSampleLevel(t_ocean_disp, s_ocean, xz / OCEAN_TILE.y, 1, l.y);
    let d2 = textureSampleLevel(t_ocean_disp, s_ocean, xz / OCEAN_TILE.z, 2, l.z);
    return d0 + d1 * 0.85 * (1.0 - smoothstep(4.0, 6.0, l.y)) + d2 * 0.55 * (1.0 - smoothstep(3.0, 5.0, l.z));
}

// ---- the surf beach's breaking set: foreplay_gameplay::SurfSet::sample, line
// for line, from the tables ocean.rs uploads. Gameplay (boards, swimmers)
// rides exactly these crests (ocean::SeaSurface on the CPU).
fn set_tab(use_phase: bool, s: f32) -> f32 {
    let n = ocean.set3.y;
    let f = clamp(s / ocean.set3.x, 0.0, n - 1.0);
    let fi = min(floor(f), n - 2.0);
    let i = u32(fi);
    let j = i + 1u;
    let a = select(ocean.set_hshoal[i / 4u][i % 4u], ocean.set_phase[i / 4u][i % 4u], use_phase);
    let b = select(ocean.set_hshoal[j / 4u][j % 4u], ocean.set_phase[j / 4u][j % 4u], use_phase);
    return mix(a, b, f - fi);
}
fn set_wavenumber(omega: f32, depth: f32) -> f32 {
    let d = max(depth, 0.05);
    var k = max(omega * omega / 9.81, omega / sqrt(9.81 * d));
    for (var it = 0; it < 8; it++) {
        let th = tanh(k * d);
        let f = 9.81 * k * th - omega * omega;
        let df = 9.81 * th + 9.81 * k * d * (1.0 - th * th);
        k = max(k - f / df, 1e-4);
    }
    return k;
}
fn set_local(xz: vec2f) -> vec2f {
    let p = xz - ocean.set0.xy;
    let d = ocean.set0.zw;
    return vec2f(dot(p, d), dot(p, vec2f(-d.y, d.x)));
}
// lateral x offshore fade of the set (the procedural rollers give way to it)
fn set_weight(xz: vec2f) -> f32 {
    let sl = set_local(xz);
    let he = ocean.set2.z;
    let fs = ocean.set2.w;
    if (sl.x < -5.0 || sl.x > fs || abs(sl.y) > he) { return 0.0; }
    let lat = 1.0 - smoothstep(he * 0.6, he, abs(sl.y));
    return (1.0 - smoothstep(fs * 0.7, fs, sl.x)) * lat;
}
struct SetSample {
    height: f32,
    grad: vec2f,
    breaking: f32,
    // phase in (-pi, pi]: 0 crest, < 0 front face; inside: 0 unbroken .. 1 broken bore
    phi: f32,
    inside: f32,
    h: f32,
    // which wave of the train (integer), and set coordinates (offshore, along)
    id: f32,
    sl: vec2f,
}
fn surf_set(xz: vec2f, t: f32, depth: f32) -> SetSample {
    var o = SetSample(0.0, vec2f(0.0), 0.0, 0.0, 0.0, 0.0, 0.0, vec2f(0.0));
    let sl = set_local(xz);
    let s = sl.x;
    let l = sl.y;
    let he = ocean.set2.z;
    let fs = ocean.set2.w;
    if (depth <= 0.02 || s < -5.0 || s > fs || abs(l) > he) { return o; }
    let omega = ocean.set1.x;
    let lat = 1.0 - smoothstep(he * 0.6, he, abs(l));
    let fade = (1.0 - smoothstep(fs * 0.7, fs, s)) * lat;
    let d = max(depth, 0.05);
    let sc = max(s, 0.0);
    let k = set_wavenumber(omega, d);
    let theta = set_tab(true, sc) + omega * t;
    let x = theta + PI;
    let phi = x - 6.2831853 * floor(x / 6.2831853) - PI;
    let h_shoal = set_tab(false, sc);
    let bl = max(ocean.set2.x - abs(l - ocean.set1.w) * ocean.set2.y, 8.0);
    let inside = smoothstep(bl + 6.0, bl - 6.0, s);
    let h_lim = ocean.set1.z * d;
    let h_unbroken = min(h_shoal, h_lim * 1.05);
    let h_bore = min(0.55 * d, h_shoal);
    let h = mix(h_unbroken, h_bore, inside) * fade;
    let ratio = min(h_shoal / d, 1.2);
    let st = clamp(smoothstep(0.25, 0.75, ratio) * 0.7 + (1.0 - smoothstep(0.0, 25.0, abs(s - bl))) * 0.3, 0.0, 1.0);
    let skew = 0.62 * st;
    let pk = 1.0 + 1.2 * st;
    let wf = PI * (1.0 - skew);
    let wb = PI * (1.0 + skew);
    var u: f32;
    var du: f32;
    if (phi < 0.0) { u = -phi / wf; du = -1.0 / wf; } else { u = phi / wb; du = 1.0 / wb; }
    u = min(u, 1.0);
    let base = 0.5 * (1.0 + cos(PI * u));
    let dbase = -0.5 * PI * sin(PI * u) * du;
    let f = pow(max(base, 0.0), pk);
    let df = pk * pow(max(base, 1e-5), pk - 1.0) * dbase;
    let mean = mix(0.5, 0.33, (pk - 1.0) / 1.2);
    o.height = h * (f - mean);
    o.grad = ocean.set0.zw * (h * df * k);
    let near_break = smoothstep(bl + 10.0, bl - 2.0, s);
    let crest = exp(-sq(phi + 0.35) / 0.5);
    o.breaking = clamp(near_break * crest * smoothstep(0.4, 0.9, max(ratio, inside)), 0.0, 1.0) * fade;
    o.phi = phi;
    o.inside = inside * fade;
    o.h = h;
    o.id = floor(x / 6.2831853);
    o.sl = sl;
    return o;
}

// Hyper shoaling_roller_eval (hyper_land.wgsl): asymmetric cnoidal rollers
// whose phase follows the depth contours so crests march up the beach.
struct Roller {
    disp: vec3f,
    slope: vec2f,
    crest: f32,
    curl: f32,
}
// Seabed depth low-passed over ~6 m: rollers follow the beach profile, not
// every sand ripple and bommie (which would warp the crests into fingerprints).
fn smooth_depth(xz: vec2f) -> f32 {
    let r = 4.0;
    return (sea_still_depth(xz) * 2.0 + sea_still_depth(xz + vec2f(r, 0.0)) + sea_still_depth(xz - vec2f(r, 0.0))
        + sea_still_depth(xz + vec2f(0.0, r)) + sea_still_depth(xz - vec2f(0.0, r))) / 6.0;
}
fn smooth_depth_grad(xz: vec2f) -> vec2f {
    let e = 5.0;
    return vec2f(smooth_depth(xz + vec2f(e, 0.0)) - smooth_depth(xz - vec2f(e, 0.0)),
                 smooth_depth(xz + vec2f(0.0, e)) - smooth_depth(xz - vec2f(0.0, e))) / (2.0 * e);
}
fn depth_grad(xz: vec2f, eps: f32) -> vec2f {
    return vec2f(
        sea_still_depth(xz + vec2f(eps, 0.0)) - sea_still_depth(xz - vec2f(eps, 0.0)),
        sea_still_depth(xz + vec2f(0.0, eps)) - sea_still_depth(xz - vec2f(0.0, eps))
    ) / (2.0 * eps);
}
fn shoaling_roller(xz: vec2f, depth: f32, t: f32, wind: f32, gain: f32) -> Roller {
    var r = Roller(vec3f(0.0), vec2f(0.0), 0.0, 0.0);
    if (depth <= 0.12 || depth >= 6.5) { return r; }
    let dg = smooth_depth_grad(xz);
    let gl2 = dot(dg, dg);
    if (gl2 < 1e-5) { return r; }
    let shore_dir = dg * inverseSqrt(gl2); // seaward
    let along = vec2f(-shore_dir.y, shore_dir.x);
    let cove_a = vnoise(xz * 0.042 + vec2f(t * 0.018, -t * 0.013));
    let cove_b = vnoise(xz * 0.115 - vec2f(t * 0.029, t * 0.022));
    let warp = (cove_a - 0.5) * 3.1 + (cove_b - 0.5) * 1.25 + 0.45 * sin(dot(xz, along) * 0.11);
    let shoal_env = smoothstep(0.14, 0.85, depth) * (1.0 - smoothstep(3.1, 6.2, depth));
    let curl_env = smoothstep(0.28, 1.05, depth) * (1.0 - smoothstep(2.1, 4.6, depth));
    let d_comp = sqrt(max(depth, 0.12)) * 3.25 + depth * 0.32;
    let phi1 = d_comp - t * 1.48 + warp;
    let phi2 = d_comp * 1.42 - t * 1.92 - warp * 0.65 + 1.9;
    let s1 = sin(phi1);
    let s2 = sin(phi2);
    let asym1 = s1 + 0.36 * sin(2.0 * phi1 - 0.42);
    let asym2 = (s2 + 0.28 * sin(2.0 * phi2 - 0.35)) * 0.34;
    let crest1 = pow(clamp(0.5 + 0.5 * s1, 1e-4, 1.0), 2.25);
    let crest2 = pow(clamp(0.5 + 0.5 * s2, 1e-4, 1.0), 2.4) * 0.32;
    let amp = (0.24 + 0.14 * wind) * shoal_env * gain;
    let lift = amp * (asym1 * 0.78 + asym2);
    let curl_mag = amp * 0.74 * (crest1 + crest2) * curl_env;
    let horiz = -shore_dir * curl_mag;
    let dphi = 1.625 * inverseSqrt(max(depth, 0.12)) + 0.32;
    let da1 = cos(phi1) + 0.72 * cos(2.0 * phi1 - 0.42);
    let da2 = (cos(phi2) + 0.56 * cos(2.0 * phi2 - 0.35)) * 0.34;
    let slope_mag = clamp(amp * (da1 * 0.78 + da2) * dphi * 0.42, -0.85, 0.85);
    let break_boost = 1.0 - smoothstep(0.45, 3.2, depth);
    r.disp = vec3f(horiz.x, lift, horiz.y);
    r.slope = shore_dir * slope_mag;
    r.crest = clamp((crest1 + crest2) * shoal_env, 0.0, 1.0);
    r.curl = clamp((crest1 * 0.88 + crest2 * 0.45) * curl_env * (0.45 + 0.85 * break_boost) * (0.82 + 0.35 * wind) * (0.7 + 0.3 * gain), 0.0, 1.0);
    return r;
}

// Where the point `xz` of the calm sea is now, drawn in cells of `cell` metres `range` metres away.
fn sea_point(xz: vec2f, cell: f32, range: f32) -> vec3f {
    let t = g.cam_pos.w;
    let depth = max(-terrain_h(xz), 0.0);
    // waves fade out over the last metres of depth so they never clip
    // through beaches, the tunnel or piers
    let shallow = smoothstep(1.4, 3.2, depth);
    let amp = sea_energy(xz, depth) * shallow;
    let d = ocean_disp(xz, cell) * amp;
    var h = d.xz * smoothstep(2.0, 6.0, depth);
    h *= min(1.0, 2.2 / max(length(h), 1e-4));
    var p = vec3f(xz.x + h.x, d.y, xz.y + h.y);
    // shoaling rollers lift the water only where it is deep enough
    // (ocean::SeaSurface mirrors all of this on the CPU for gameplay)
    let setw = set_weight(xz);
    let sw = surf_weight(xz) * (1.0 - setw) * (1.0 - smoothstep(160.0, 320.0, range));
    if (sw > 0.01 && depth > 0.12 && depth < 6.5) {
        let r = shoaling_roller(xz, smooth_depth(xz), t, ocean.cfg.y, surf_gain(xz));
        let lift_env = smoothstep(0.7, 1.6, depth) * sw;
        p += vec3f(r.disp.x * 0.5, r.disp.y, r.disp.z * 0.5) * lift_env;
    }
    // the surf beach's breaking set (the waves the board rides)
    if (setw > 0.0) {
        p.y += surf_set(xz, t, depth).height;
    }
    // a camera hovering just above the sea is never swallowed by a crest
    if (g.cam_pos.y > 0.0) {
        // (stays clear of the 0.25 m near plane even looking straight down)
        let ceil_y = min(g.cam_pos.y * 0.5, g.cam_pos.y - 0.4);
        let near = 1.0 - smoothstep(8.0, 40.0, range);
        let over = max(p.y - ceil_y, 0.0);
        p.y -= over * near;
    }
    return p;
}

@vertex
fn vs_water(i: WIn) -> WOut {
    var o: WOut;
    var p = i.pos;
    let t = g.cam_pos.w;
    let ground = terrain_h(p.xz);
    o.raw_xz = p.xz;
    o.amp = 0.0;
    if (i.mat == 100u) {
        p = sea_point(p.xz, i.aux, distance(p.xz, g.cam_pos.xz));
        p.y -= curl_sink(i.pos.xz, i.aux);
        o.depth = max(-ground, 0.0);
    } else {
        o.depth = max(p.y - ground, 0.0);
    }
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.kind = i.mat;
    o.flow = i.uv;
    o.foam = i.aux;
    o.swell_n = vec3f(0.0, 1.0, 0.0);
    return o;
}

// Fine ripples: sum of sines with hashed directions (analytic gradient).
fn ripple_grad(xz: vec2f, t: f32, flow: vec2f, scale: f32, footprint: f32) -> vec2f {
    var gsum = vec2f(0.0);
    var amp = 0.035 * scale;
    var wl = 5.5;
    for (var k = 0; k < 12; k++) {
        let a = hash12(vec2f(f32(k), 3.7)) * 6.28318;
        let d = vec2f(cos(a), sin(a));
        let kk = 6.28318 / wl;
        // flow-map advection with two blended phases, so a spatially varying
        // flow never shears the pattern into bands
        let c = sqrt(9.81 / kk);
        let ph0 = kk * dot(d, xz) - c * kk * t * 0.8 + hash12(vec2f(f32(k), 1.1)) * 6.28;
        let ph = ph0 - kk * dot(d, flow) * fract(t * 0.25) * 4.0;
        // band-limit: drop octaves shorter than a few pixels (kills moire rings)
        let keep = smoothstep(footprint * 2.0, footprint * 6.0, wl);
        gsum += d * kk * amp * cos(ph) * keep;
        amp *= 0.78;
        wl *= 0.74;
    }
    return gsum;
}

fn water_normal(xz: vec2f, base_n: vec3f, t: f32, flow: vec2f, scale: f32, dist: f32, vy: f32) -> vec3f {
    let fade = 1.0 - smoothstep(15.0, 400.0, dist);
    let footprint = dist * 1.6 * g.screen.w / max(abs(vy), 0.12);
    let gr = ripple_grad(xz, t, flow, scale, footprint) * (0.12 + 0.88 * fade);
    // large-scale noise to break repetition
    let m = (fbm2(xz * 0.02 + t * 0.01, 3) - 0.5) * 0.6;
    return normalize(base_n + vec3f(-gr.x, 0.0, -gr.y) * (1.0 + m));
}

// Hyper eval_underwater_surface: Snell's window with the refracted world
// above, total internal reflection of the lit water column outside it.
fn underwater_surface(i: WOut, v: vec3f, n_up: vec3f, screen_uv: vec2f, dist: f32) -> vec3f {
    let d = -v; // camera -> surface
    let n = -n_up;
    let cos_up = clamp(dot(v, n), 0.0, 1.0);
    let snell = smoothstep(0.61, 0.71, cos_up);
    let eta = 1.0 / 1.333;
    var rdir = refract(d, n, 1.0 / eta);
    if (dot(rdir, rdir) < 1e-4) { rdir = vec3f(d.x, abs(d.y), d.z); }
    rdir = normalize(vec3f(rdir.x, max(rdir.y, 0.02), rdir.z));
    // the world above the surface: the scene copy where it lies beyond the
    // surface (island, boats, sky), else the sky
    var above = sky(rdir, false);
    let off = (n_up.xz) * 0.06 * (1.0 - smoothstep(10.0, 80.0, dist));
    let suv = clamp(screen_uv + off, vec2f(0.002), vec2f(0.998));
    let sd = textureSampleLevel(t_scene_depth, s_clamp, suv, 0);
    if (sd > 0.0 && linear_depth(sd) > linear_depth(i.pos.z) + 0.5) {
        above = textureSampleLevel(t_scene, s_clamp, suv, 0.0).rgb;
    }
    let sun_dot = max(dot(rdir, sun_dir()), 0.0);
    let key = sun_radiance() * 0.19;
    let glint = key * (pow(sun_dot, 42.0) * 0.55 + pow(sun_dot, 320.0) * 2.4);
    let rim = exp(-sq((cos_up - 0.6612) * 16.0)) * 0.42 * vec3f(0.35, 0.88, 0.96) * key;
    let F = fresnel(cos_up * 1.5, vec3f(0.02)).x;
    // TIR: the bright lit water column mirrored from below
    let tir = SEA_SCATTER * (sun_radiance() * 0.30 + vec3f(1.5)) * (0.85 + 0.3 * vnoise(i.raw_xz * 0.3));
    return mix(tir, (above + glint) * (1.0 - F) + tir * F, snell) + rim;
}

// Screen-space reflection (Hyper SSR-lite): march the reflected ray once into
// the scene copy so the island and boats reflect, else fall back to the sky.
// @@FP_WATER_RT_BEGIN
// Ray-traced reflection hook (water_rt.rs swaps this region for a `wgpu_ray_query`
// version when the GPU has ray queries). rgb = reflected radiance, a = 1 on a hit.
fn rt_reflect(p: vec3f, r: vec3f, ssr: vec4f, ssr_d: f32) -> vec4f { return vec4f(0.0); }
// @@FP_WATER_RT_END

// how far along the reflected ray the one-tap SSR looks
fn ssr_dist(range: f32) -> f32 { return clamp(range * 0.85, 8.0, 160.0); }

fn ssr_lite(p: vec3f, r: vec3f, n: vec3f, screen_uv: vec2f, range: f32) -> vec4f {
    let refl_dist = ssr_dist(range);
    let c = g.view_proj * vec4f(p + r * refl_dist, 1.0);
    if (c.w <= 0.1) { return vec4f(0.0); }
    let ndc = c.xy / c.w;
    let shimmer = n.xz * vec2f(0.025, 0.045) * (1.0 - smoothstep(40.0, 180.0, range));
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) + shimmer;
    let ex = smoothstep(0.0, 0.08, uv.x) * (1.0 - smoothstep(0.92, 1.0, uv.x));
    let ey = smoothstep(0.0, 0.10, uv.y) * (1.0 - smoothstep(0.92, 1.0, uv.y));
    let above = smoothstep(screen_uv.y, screen_uv.y - 0.03, uv.y);
    let fade = 1.0 - smoothstep(120.0, 420.0, range);
    let suv = clamp(uv, vec2f(0.002), vec2f(0.998));
    let sd = textureSampleLevel(t_scene_depth, s_clamp, suv, 0);
    // only geometry reflects through SSR (sky pixels use the analytic sky)
    // the scene copy holds no water: only accept hits on things above the sea
    let hp = world_from_screen(suv, max(sd, 1e-7));
    let hit = select(0.0, 1.0, sd > 0.0) * smoothstep(-0.3, 0.4, hp.y) * smoothstep(0.0, 2.0, linear_depth(sd) - 0.5);
    // the scene there must actually lie near the reflected ray's end (one-tap
    // SSR otherwise picks up whatever is on screen there, e.g. beach sand)
    let ray_d = c.w;
    let hit_ok = 1.0 - smoothstep(0.3, 0.6, abs(linear_depth(max(sd, 1e-7)) - ray_d) / max(ray_d, 1.0));
    let w = ex * ey * above * fade * hit * hit_ok * 0.8;
    return vec4f(textureSampleLevel(t_scene, s_clamp, suv, 0.0).rgb, w);
}

fn shade_sea(i: WOut, gx: vec2f, gy: vec2f, from_below: bool) -> vec4f {
    let p = i.world;
    let xz = i.raw_xz;
    let t = g.cam_pos.w;
    let vvec = g.cam_pos.xyz - p;
    let dist = length(vvec);
    let v = vvec / dist;
    let d = -v;
    let screen_uv = i.pos.xy * g.screen.zw;
    let ground = terrain_h(p.xz);
    let still_depth = max(-ground, 0.0);
    let vdepth = max(p.y - ground, 0.0);
    let wind = ocean.cfg.y;
    let energy = sea_energy(xz, still_depth);
    // world size of one pixel on the water (grazing-capped)
    let footprint = dist * 1.4 * g.screen.w / max(abs(v.y), 0.03);
    let visible = 1.0 - smoothstep(0.035, 0.24, footprint);
    let mid = 1.0 - smoothstep(0.09, 0.76, footprint);

    // ---- 3-cascade IFFT normals + Jacobian foam, filtered by the pixel footprint
    let nf0 = textureSampleGrad(t_ocean_nf, s_ocean, xz / OCEAN_TILE.x, 0, gx / OCEAN_TILE.x, gy / OCEAN_TILE.x);
    let nf1 = textureSampleGrad(t_ocean_nf, s_ocean, xz / OCEAN_TILE.y, 1, gx / OCEAN_TILE.y, gy / OCEAN_TILE.y);
    let nf2 = textureSampleGrad(t_ocean_nf, s_ocean, xz / OCEAN_TILE.z, 2, gx / OCEAN_TILE.z, gy / OCEAN_TILE.z);
    // anti-tiling: far away, blend in the swell cascade at a rotated, stretched scale
    let rot = mat2x2f(0.809, 0.588, -0.588, 0.809);
    let xz_b = rot * xz / (OCEAN_TILE.x * 2.618);
    let nf0b = textureSampleGrad(t_ocean_nf, s_ocean, xz_b, 0, rot * gx / (OCEAN_TILE.x * 2.618), rot * gy / (OCEAN_TILE.x * 2.618));
    let tx = OCEAN_TILE / OCEAN_TEXELS;
    let lod0 = 1.0 - smoothstep(tx.x * 3.0, tx.x * 12.0, footprint);
    let lod1 = 1.0 - smoothstep(tx.y * 3.0, tx.y * 12.0, footprint);
    let lod2 = 1.0 - smoothstep(tx.z * 3.0, tx.z * 12.0, footprint);
    let s0a = clamp(-nf0.xz / max(nf0.y, 0.35), vec2f(-1.2), vec2f(1.2));
    let s0b = clamp(-nf0b.xz / max(nf0b.y, 0.35), vec2f(-1.2), vec2f(1.2));
    let s0 = mix(s0a, s0b * 0.85, smoothstep(250.0, 1400.0, dist) * 0.5);
    let s1 = clamp(-nf1.xz / max(nf1.y, 0.35), vec2f(-1.1), vec2f(1.1));
    let s2 = clamp(-nf2.xz / max(nf2.y, 0.35), vec2f(-0.9), vec2f(0.9));
    // macro variation of wind energy (cat's paws) breaks the remaining repetition
    let macro_v = 0.75 + 0.5 * fbm2(xz * 0.004 + vec2f(3.0, 7.0), 3);
    let shoal_px = smoothstep(0.0, 2.5, still_depth);
    // the reef stops the swell but not the local wind chop: short cascades keep more energy
    let e1 = mix(energy, 1.0, 0.45);
    let e2 = mix(energy, 1.0, 0.65);
    let ifft_slope = (s0 * lod0 * energy + s1 * lod1 * 0.9 * e1 + s2 * lod2 * 0.7 * e2) * mix(0.18, 1.0, shoal_px) * macro_v;
    let ifft_foam_raw = clamp(nf0.w * lod0 * 0.95 + nf1.w * lod1 * 0.72 + nf2.w * lod2 * 0.48, 0.0, 1.5) * energy;

    // ---- coastal surf: rollers, swash lips, capillaries (Hyper sea_fs)
    let sw = surf_weight(xz);
    let lobe_a = vnoise(xz * 0.055 + vec2f(t * 0.022, -t * 0.017));
    let lobe_b = vnoise(xz * 0.155 - vec2f(t * 0.038, t * 0.029));
    let lobe_c = vnoise(xz * 0.42 + vec2f(t * 0.075, -t * 0.055));
    let lobe_d = vnoise(xz * 1.15 - t * 0.05);
    let swash_fbm = lobe_a * 0.46 + lobe_b * 0.30 + lobe_c * 0.16 + lobe_d * 0.08;
    let warp_phase = (swash_fbm - 0.5) * 2.55 + 0.65 * sin(xz.x * 0.085 - xz.y * 0.072 + lobe_a * 2.4);
    let surf_zone = smoothstep(0.015, 0.05, vdepth) * (1.0 - smoothstep(0.68, 1.05, vdepth));
    let swash_cyc = fract(t * 0.16 + warp_phase * 0.15915494);
    let lip_env = smoothstep(0.0, 0.20, swash_cyc) * (1.0 - smoothstep(0.80, 1.0, swash_cyc));
    let lip_depth = mix(0.48, 0.025, swash_cyc) + (lobe_b - 0.5) * 0.15 + (lobe_c - 0.5) * 0.07;
    let lip_delta = vdepth - lip_depth;
    let primary_lip_edge = exp(-sq(lip_delta / 0.06)) * lip_env * surf_zone;
    let primary_crest = exp(-sq(lip_delta / 0.14)) * lip_env * surf_zone;
    let swash_cyc2 = fract(swash_cyc + 0.52);
    let lip_env2 = smoothstep(0.0, 0.24, swash_cyc2) * (1.0 - smoothstep(0.76, 1.0, swash_cyc2));
    let lip_depth2 = mix(0.86, 0.32, swash_cyc2) + (lobe_b - 0.5) * 0.18 - (lobe_c - 0.5) * 0.06;
    let lip_delta2 = vdepth - lip_depth2;
    let secondary_crest = exp(-sq(lip_delta2 / 0.19)) * lip_env2 * surf_zone * 0.55;
    let ridge_crest = clamp(primary_crest + secondary_crest * 0.55, 0.0, 1.0);
    let shore = 1.0 - smoothstep(0.0, 1.15, vdepth);
    var shore_dir = vec2f(0.0, 1.0);
    var swash_slope = vec2f(0.0);
    var roller = Roller(vec3f(0.0), vec2f(0.0), 0.0, 0.0);
    // the surf beach's breaking set (shared with gameplay); rollers give way to it
    let setw = set_weight(xz);
    var sset = SetSample(0.0, vec2f(0.0), 0.0, 0.0, 0.0, 0.0, 0.0, vec2f(0.0));
    if (setw > 0.0 && dist < 1500.0) {
        sset = surf_set(xz, t, still_depth);
    }
    let roller_band = still_depth > 0.12 && still_depth < 6.5 && dist < 320.0 && setw < 0.99;
    if (shore > 0.001 || roller_band) {
        let dg = depth_grad(xz, 0.7);
        shore_dir = dg * inverseSqrt(max(dot(dg, dg), 1e-4));
        if (shore > 0.001) {
            let skew = select(0.14, 0.095, lip_delta < 0.0);
            let sp = (-lip_delta / skew) * primary_crest * 1.45;
            let ss = (-lip_delta2 / 0.19) * secondary_crest * 0.72;
            swash_slope = shore_dir * (sp + ss) * 0.24;
        }
        if (roller_band) {
            roller = shoaling_roller(xz, smooth_depth(xz), t, wind, surf_gain(xz));
            let fade = (1.0 - smoothstep(160.0, 320.0, dist)) * sw * (1.0 - setw);
            roller.slope *= fade;
            roller.crest *= fade;
            roller.curl *= fade;
        }
    }
    // shallow capillary micro-ripples (0.12..0.45 m) for crisp glints
    let cap_vis = 1.0 - smoothstep(0.018, 0.16, footprint);
    let shallow_mask = 1.0 - smoothstep(0.15, 2.8, vdepth);
    var shallow_cap = vec2f(0.0);
    if (cap_vis > 0.001 && shallow_mask > 0.001) {
        let w_n = (vnoise(xz * 5.5 + vec2f(t * 0.6, -t * 0.45)) - 0.5) * 1.4;
        let d1 = vec2f(0.84, 0.54);
        let d2 = vec2f(-0.46, 0.89);
        let d3 = vec2f(0.95, -0.31);
        let d4 = vec2f(-0.78, -0.62);
        let cg = d1 * cos(dot(xz, d1) * 15.5 - t * 5.2 + w_n) * 0.34 + d2 * cos(dot(xz, d2) * 24.0 - t * 6.8 - w_n * 0.8) * 0.28
            + d3 * cos(dot(xz, d3) * 37.0 + t * 8.4 + w_n * 1.1) * 0.22 + d4 * cos(dot(xz, d4) * 50.0 - t * 10.2 - w_n) * 0.16;
        shallow_cap = cg * cap_vis * shallow_mask * (0.11 + 0.07 * ridge_crest + 0.05 * wind);
    }
    // band-limited wind ripples on top (keeps the calm lagoon alive)
    // (the IFFT already carries the chop: ripples only fill in where the reef calms it)
    let rip = ripple_grad(xz, t, vec2f(0.0), mix(0.45, 0.12, energy), footprint) * (1.0 - smoothstep(10.0, 140.0, dist) * 0.9);

    // ---- refraction setup: scene depth behind the surface
    let surf_z = linear_depth(i.pos.z);
    let scene_d0 = textureSampleLevel(t_scene_depth, s_clamp, screen_uv, 0);
    var floor_lin0 = linear_depth(scene_d0);
    if (scene_d0 <= 0.0) { floor_lin0 = surf_z + 400.0; }
    // what lies behind the surface: terrain, or an object (piling, rock, hull)
    let hp = world_from_screen(screen_uv, max(scene_d0, 1e-7));
    let obj = scene_d0 > 0.0 && hp.y > terrain_h(hp.xz) + 0.7;
    // water depth over it: seabed below the pixel, or how far under the surface the object is
    let contact_depth = select(vdepth, clamp(p.y - hp.y, 0.0, vdepth), obj);
    // ripple rings and lacy foam where objects pierce the surface (Hyper wash / wading rings)
    var contact_grad = vec2f(0.0);
    var contact_foam = 0.0;
    if (obj && contact_depth < 0.8 && dist < 160.0) {
        let ring_env = (1.0 - smoothstep(0.05, 0.8, contact_depth)) * (1.0 - smoothstep(60.0, 160.0, dist));
        let wn = vnoise(xz * 2.8 + vec2f(t * 0.52, -t * 0.41)) - 0.5;
        let ph = contact_depth * 38.0 - t * 6.8 + wn * 1.35;
        contact_grad = vec2f(cos(ph), sin(ph * 0.7)) * ring_env * 0.18;
        let lace = smoothstep(0.36, 0.82, vnoise(xz * 6.0 + t * 0.3) * 0.6 + vnoise(xz * 17.0 - t * 0.5) * 0.45);
        contact_foam = (1.0 - smoothstep(0.015, 0.24 + lobe_d * 0.08, contact_depth)) * smoothstep(0.0, 0.018, contact_depth) * lace * 0.72 * ring_env;
    }

    // roller slopes are analytic and unfiltered: keep them to where they resolve
    let roller_n = roller.slope * 0.45 * (1.0 - smoothstep(0.25, 1.6, footprint));
    let gradient = ifft_slope + roller_n + sset.grad + swash_slope + shallow_cap + rip + contact_grad;
    let n_raw = normalize(vec3f(-gradient.x, 1.0, -gradient.y));
    var n = normalize(vec3f(n_raw.x, max(n_raw.y, 0.35), n_raw.z));

    // ---- seen from below the surface (diving, from the tunnel and domes)
    if (from_below) {
        let uw = underwater_surface(i, v, n, screen_uv, dist);
        return vec4f(uw, 1.0);
    }

    // ---- refraction: Snell-bent ray to the bed, Beer-Lambert along it
    var bed = BedHit(vec2f(0.0), 0.0, vdepth, false);
    if (!obj && dist < 220.0 && vdepth > 0.01) {
        bed = refract_bed(p, d, n, vdepth, surf_z, screen_uv);
    }
    let depth_scale = smoothstep(0.02, 1.35, contact_depth);
    let dist_fade = 1.0 - smoothstep(26.0, 140.0, dist);
    let roff = (n.xz - vec2f(0.0)) * 0.026 * depth_scale * dist_fade * (0.35 + 0.65 * (1.0 - energy * 0.5));
    let disp_off = n.xz * 0.0022 * depth_scale * dist_fade;
    var ruv = clamp(screen_uv + roff, vec2f(0.002), vec2f(0.998));
    var rd = textureSampleLevel(t_scene_depth, s_clamp, ruv, 0);
    var floor_lin = linear_depth(rd);
    var dsp = disp_off;
    if (floor_lin < surf_z) {
        // the offset landed on something in front of the water: no refraction
        ruv = screen_uv;
        rd = scene_d0;
        floor_lin = linear_depth(rd);
        dsp = vec2f(0.0);
    }
    if (rd <= 0.0) { floor_lin = surf_z + 400.0; }
    var thick = clamp((floor_lin - surf_z) * dist / max(surf_z, 1e-3), 0.0, 400.0);
    if (bed.ok) {
        // the real bent path: the bed appears raised and shifted toward the
        // viewer, and the light travels the refracted length through it
        let fade_b = 1.0 - smoothstep(150.0, 220.0, dist);
        ruv = mix(ruv, bed.uv, fade_b);
        thick = mix(thick, bed.path, fade_b);
        dsp = n.xz * 0.0012 * depth_scale * dist_fade;
    }
    // refraction blurs with the water path (forward scattering): a 5-tap
    // disc whose radius grows with the optical path behind the surface
    let blur = min(thick * 0.0016 + floor_depth_px(vdepth) * 0.0008, 0.012) * dist_fade;
    let c0 = clamp(ruv, vec2f(0.002), vec2f(0.998));
    var refr = vec3f(
        textureSampleLevel(t_scene, s_clamp, clamp(ruv - dsp, vec2f(0.002), vec2f(0.998)), 0.0).r,
        textureSampleLevel(t_scene, s_clamp, c0, 0.0).g,
        textureSampleLevel(t_scene, s_clamp, clamp(ruv + dsp, vec2f(0.002), vec2f(0.998)), 0.0).b
    );
    if (blur > 0.0008) {
        let asp = vec2f(g.screen.y * g.screen.z, 1.0);
        var acc = refr * 2.0;
        for (var k = 0; k < 4; k++) {
            let a = f32(k) * 1.5708 + 0.785 + hash12(i.pos.xy) * 1.2;
            let o = vec2f(cos(a), sin(a)) * asp * blur;
            acc += textureSampleLevel(t_scene, s_clamp, clamp(c0 + o, vec2f(0.002), vec2f(0.998)), 0.0).rgb;
        }
        refr = acc / 6.0;
    }
    // Jerlov type-I tropical water, Lee/Maritorena shallow-water model:
    // bottom radiance attenuated by Kd down and c up the view path, plus the
    // deep-water reflectance filling in what the column hides.
    let floor_depth = select(min(vdepth, thick * max(v.y, 0.05) + 0.5), bed.bed_depth, bed.ok);
    let T = exp(-SEA_C * thick - SEA_KD * floor_depth);
    let sun_e = sun_radiance() * max(sun_dir().y, 0.0) * 0.98 + vec3f(0.55, 0.70, 0.95);
    let deep_rad = SEA_RRS * sun_e * (0.8 + 0.2 * (1.0 - v.y));
    let inscatter = deep_rad * (1.0 - T);
    // radiance leaving the water drops by t/n^2 (~0.54): the n^2 law and
    // the Fresnel loss on the way up. Without it the bed under the surface
    // reads as bright as dry sand and the shallows look pale and milky.
    let under = refr * T * BED_EXIT + inscatter;

    // ---- backlit emerald SSS through crests and curling roller lips
    let key = sun_radiance() * 0.19;
    let cosv = max(dot(n, v), 0.0);
    let F = fresnel(cosv, vec3f(0.02)).x;
    let back_sun = pow(clamp(dot(d, sun_dir()), 0.0, 1.0), 3.2);
    let crest_jac = ifft_foam_raw * 0.75 + roller.curl * 0.92;
    // light only gets through thin crests seen side-on (not from the air)
    let side_on = sq(1.0 - abs(v.y));
    let crest_h = clamp((p.y - 0.25) * 1.2 + crest_jac * 0.58, 0.0, 1.2) * shoal_px * side_on;
    let sun_up = max(sun_dir().y + 0.18, 0.05);
    // light through a thin crest: the sun filtered by ~1-2 m of water (teal-green)
    let sss_col = mix(vec3f(0.03, 0.40, 0.36), vec3f(0.06, 0.52, 0.50), smoothstep(0.0, 3.0, contact_depth)) * key;
    let sss_mask = crest_h * (0.28 + 0.72 * back_sun) * (1.0 - F * 0.62) * sun_up;
    // the set's steepening face before and while it breaks
    let set_face = (1.0 - sset.inside) * smoothstep(-1.7, -0.5, sset.phi) * (1.0 - smoothstep(-0.25, 0.25, sset.phi)) * smoothstep(0.5, 1.4, sset.h);
    let lip_glow = clamp(roller.crest * 0.96 + roller.curl * 0.80 + set_face * 0.9 + sset.breaking * 0.6, 0.0, 1.42) * (0.34 + 0.66 * back_sun) * (1.0 - F * 0.44) * sun_up;
    let emerald = mix(vec3f(0.03, 0.50, 0.42), vec3f(0.14, 0.66, 0.52), clamp(roller.curl * 1.2 + sset.breaking, 0.0, 1.0)) * key;
    let ridge_sss = ridge_crest * (0.45 + 0.55 * back_sun) * (1.0 - F * 0.52) * sun_up;
    let ridge_col = mix(vec3f(0.08, 0.62, 0.48), vec3f(0.24, 0.74, 0.48), 1.0 - smoothstep(0.06, 0.55, vdepth)) * key;
    let sss = (sss_col * sss_mask * 0.30 + emerald * lip_glow * 0.55 + ridge_col * ridge_sss * 0.35) * 0.7;

    // ---- reflection: sky + SSR-lite, dual-lobe GGX sun glitter
    let r = reflect(d, n);
    var refl = sky_reflect(r);
    let ssr = ssr_lite(p, r, n, screen_uv, dist);
    refl = mix(refl, ssr.rgb, ssr.a);
    // ray-traced island reflection wins where it hits (off-screen cliffs, town, hidden geometry)
    let rtr = rt_reflect(p, r, ssr, ssr_dist(dist));
    refl = mix(refl, rtr.rgb, rtr.a);
    let hv = normalize(sun_dir() + v);
    let ndoth = max(dot(n, hv), 0.0);
    let ndotl = max(dot(n, sun_dir()), 0.0);
    // slope variance lost to filtering widens the lobe (Toksvig-style)
    // (far away the unresolved slopes widen it into a glitter path, never
    // smooth crescent highlights on the long swell)
    let lost = (1.0 - lod2) * 0.05 + (1.0 - lod1) * 0.07 + (1.0 - lod0) * 0.09 + smoothstep(0.05, 0.6, footprint) * 0.06;
    let rough_sparkle = 0.016 + lost + 0.02 * (1.0 - cap_vis);
    let rough_sheen = 0.14 + 0.07 * wind;
    let f_spec = 0.02 + 0.98 * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let sun_sh = shadow_at(p, vec3f(0.0, 1.0, 0.0));
    let boost = 1.0 + shallow_mask * (0.6 + 1.0 * ridge_crest);
    let sparkle = min(d_ggx(ndoth, rough_sparkle) * 0.05 * boost, 30.0);
    let glitter = sun_radiance() * (d_ggx(ndoth, rough_sheen) * 0.02 + sparkle) * f_spec * ndotl * sun_sh;

    // The sheltered Adriatic film look keeps the IFFT motion and depth cues,
    // with reduced open-coast glitter and less tropical scatter.
    let sheltered = ocean.cfg.w;
    let reflection = mix(refl, vec3f(luminance(refl)) * vec3f(0.83, 0.93, 1.03) * 0.55, sheltered * 0.86);
    let subsurface = mix(under + sss, vec3f(luminance(under)) * vec3f(0.64, 0.83, 0.94) * 0.59, sheltered * 0.82);
    var col = mix(subsurface, reflection, F) + glitter * mix(1.0, 0.16, sheltered);

    // ---- foam: IFFT whitecaps, breaking roller lips, swash lace, contact foam
    let drift = vec2f(-0.186, 0.265) + vec2f(cos(2.35), sin(2.35)) * 0.41;
    let water = xz - drift * t;
    let spin = mat2x2f(0.846, 0.533, -0.533, 0.846);
    let adv = -shore_dir * (roller.curl * 1.35);
    let curl_n1 = vnoise(xz * 0.85 + vec2f(t * 0.14, -t * 0.11)) - 0.5;
    let curl_n2 = vnoise(spin * xz * 1.95 - vec2f(t * 0.21, t * 0.17)) - 0.5;
    let swirl = vec2f(-curl_n2, curl_n1) * (0.42 + 0.95 * roller.curl + 0.62 * shore);
    let ap0 = fract(t * 0.24);
    let ap1 = fract(t * 0.24 + 0.5);
    let ab = abs(2.0 * ap0 - 1.0);
    let w0 = water - adv * ap0 + swirl * 0.55;
    let w1 = water - adv * ap1 + swirl * 0.55;
    let ff0 = vnoise(w0 * 3.8) * 0.55 + vnoise(spin * w0 * 9.4 + t * 0.42) * 0.30 + vnoise(w0 * 21.0 - t * 0.68) * 0.15;
    let ff1 = vnoise(w1 * 3.8) * 0.55 + vnoise(spin * w1 * 9.4 + t * 0.42) * 0.30 + vnoise(w1 * 21.0 - t * 0.68) * 0.15;
    let fbm_foam = mix(ff0, ff1, ab);
    let web = mix(1.0 - abs(vnoise(w0 * 6.2 + vec2f(3.1, 7.4)) * 2.0 - 1.0), 1.0 - abs(vnoise(w1 * 6.2 + vec2f(3.1, 7.4)) * 2.0 - 1.0), ab);
    let adv_lace = smoothstep(0.38, 0.85, fbm_foam * 0.54 + pow(web, 2.4) * 0.56);
    let bubble = smoothstep(0.42, 0.88, vnoise(w0 * 19.5 + swirl * 4.2) * 0.58 + vnoise(spin * w1 * 36.0 - t * 0.75) * 0.42) * (1.0 - smoothstep(0.14, 0.75, footprint));
    let lace = smoothstep(0.35, 0.83, adv_lace * 0.72 + bubble * 0.38);
    let patchy = smoothstep(0.28, 0.78, vnoise(xz * 0.54 + vec2f(t * 0.07, -t * 0.05)) * 0.62 + lobe_c * 0.38);
    // far away the lace is sub-pixel: use its mean so whitecaps stay soft patches
    let lace_f = mix(0.45, lace, mid);
    let crest_foam = smoothstep(0.10, 0.78, ifft_foam_raw * (0.78 + 0.55 * fbm_foam)) * smoothstep(0.55, 2.2, vdepth) * (0.42 + 0.58 * mid);
    // (far away a foam field keeps its mean coverage, ~40 %, not a solid sheet)
    let roller_foam = smoothstep(0.25, 0.70, roller.curl * 1.08 + roller.crest * 0.30) * mix(0.45, lace, mid) * mix(1.0, patchy, 0.45);
    var shore_foam = 0.0;
    if (shore > 0.0) {
        let fp = xz - adv * 0.48 + swirl * 0.38;
        let along_s = dot(fp, shore_dir);
        let across_s = dot(fp, vec2f(-shore_dir.y, shore_dir.x));
        let luv = vec2f(across_s * 3.8, along_s * 8.2 - t * 1.15);
        let ca = vnoise(luv);
        let cb = vnoise(luv * 2.6 + vec2f(t * 0.28, -t * 0.42));
        let ridge = 1.0 - abs(vnoise(luv * 1.95 + vec2f(4.2, 9.7)) * 2.0 - 1.0);
        let lacy = ca * 0.30 + cb * 0.24 + pow(ridge, 2.8) * 0.52 + bubble * 0.16;
        let lacy_m = smoothstep(0.42, 0.82, lacy);
        let lip_foam = primary_lip_edge * lacy_m * patchy * (0.80 + 0.20 * wind);
        let trail_env = smoothstep(0.0, 0.06, lip_delta) * (1.0 - smoothstep(0.08, 0.48, lip_delta)) * lip_env * surf_zone;
        let gossamer = smoothstep(0.54, 0.88, pow(ridge, 3.0) * 0.68 + cb * 0.28 + bubble * 0.24);
        let trail = trail_env * gossamer * patchy * 0.6;
        let thin_contact = (1.0 - smoothstep(0.008, 0.056 + lobe_d * 0.034, vdepth)) * smoothstep(0.0, 0.012, vdepth) * smoothstep(0.48, 0.86, lacy + fbm_foam * 0.14) * patchy;
        shore_foam = clamp(lip_foam * 0.88 + trail * 0.64 + thin_contact * 0.48, 0.0, 0.95) * (0.48 + 0.52 * mid) * (0.55 + 0.45 * sw);
    }
    // surf-zone foam bands of spent breakers drifting up the beach (strongest on the surf beach)
    let sdep = select(still_depth, smooth_depth(xz), still_depth < 5.0 && dist < 400.0);
    let zone = smoothstep(4.5, 1.2, sdep) * smoothstep(0.2, 0.8, vdepth);
    let bands = smoothstep(0.80, 0.98, sin(sqrt(max(sdep, 0.12)) * 3.25 + sdep * 0.32 - t * 1.48 + warp_phase * 1.4 + 2.2));
    let spent = zone * bands * sw * (1.0 - setw) * mix(0.36, lace, mid) * mix(1.0, patchy, 0.6) * 0.7;
    // the set: whitewater on the breaking crest, a churning bore front after
    // the break and lace streaks decaying behind it
    let bore_front = sset.inside * exp(-sq((sset.phi + 0.15) / 0.32)) * smoothstep(0.15, 0.5, sset.h);
    let bore_trail = sset.inside * select(0.0, exp(-sset.phi * 1.7), sset.phi > -0.15) * smoothstep(0.15, 0.5, sset.h);
    // each wave breaks in sections (peaks and shoulders) and its bore leaves
    // cross-shore streaks: breakups that stay resolved far away
    let section = smoothstep(0.18, 0.82, vnoise(vec2f(sset.sl.y * 0.045, sset.id * 1.73)) * 0.7 + vnoise(vec2f(sset.sl.y * 0.16, sset.id * 2.9 + 4.0)) * 0.3);
    let streaks = smoothstep(0.3, 0.85, vnoise(vec2f(sset.sl.y * 0.55, sset.sl.x * 0.07 - t * 0.05)) * 0.65 + vnoise(vec2f(sset.sl.y * 1.6, sset.sl.x * 0.2)) * 0.35);
    // (unresolved far away: mean coverage from the streak field, so the
    // breaking line stays torn into sections and streaks, not a solid strip)
    let set_foam = mix(0.3, 1.0, section) * clamp(smoothstep(0.12, 0.55, sset.breaking) * mix(0.35 + 0.45 * streaks, lace, mid * 0.7) + bore_front * mix(0.3 + 0.5 * streaks, lace * 1.2, mid * 0.6) + bore_trail * mix(0.3 * streaks, lace * 0.9, mid) * patchy, 0.0, 0.92);
    let frothy = clamp(shore_foam + contact_foam + roller_foam * 0.92 + crest_foam * 0.78 + spent + set_foam, 0.0, 1.0);
    // aerated water: the bubble plume under breaking and spent foam scatters
    // light back up (bubble backscatter ~ sigma_b ~ several /m), so the water
    // there turns milky turquoise and hides the bed, softer and wider than
    // the surface foam itself; it fades as the bubbles rise out
    let aer = clamp(roller.curl * 0.9 + roller.crest * 0.25 + sset.breaking * 0.8 + bore_front * 0.9 + bore_trail * 0.55
        + zone * bands * sw * (1.0 - setw) * 0.5 + crest_foam * 0.5 + shore_foam * 0.35, 0.0, 1.0) * (0.75 + 0.25 * patchy);
    let e_down = sun_radiance() * max(sun_dir().y, 0.0) * sun_sh + vec3f(0.55, 0.70, 0.95);
    // single-scattering albedo of bubbly sea water ~0.9+: green-blue tint from
    // the water between the bubbles
    let aer_rad = e_down * vec3f(0.030, 0.066, 0.070);
    col += (aer_rad - under) * (1.0 - F) * aer * smoothstep(0.03, 0.25, vdepth) * 0.85;
    let foam_d = smoothstep(0.26, 0.80, frothy);
    let foam_tint = mix(vec3f(0.70, 0.92, 0.91), vec3f(0.96, 0.99, 0.995), foam_d) * (0.90 + 0.12 * bubble);
    // foam is a lit volume: thick churned whitewater self-shadows to grey in
    // its folds and under the bore, thin lace is bright; vary the irradiance
    // with a thickness field so a far breaking line keeps its relief
    let thick_f = clamp(vnoise(vec2f(sset.sl.y * 0.22, sset.sl.x * 0.35 + sset.id * 3.1)) * 0.6 + vnoise(xz * 0.35) * 0.4, 0.0, 1.0);
    let relief = mix(1.0, 0.62 + 0.48 * thick_f, clamp(set_foam + roller_foam * 0.6, 0.0, 1.0));
    let foam_col = foam_tint * relief * (sun_radiance() * 0.11 * sun_sh * max(n.y, 0.5) + vec3f(0.55, 0.62, 0.72));
    col = mix(col, foam_col, frothy * mix(1.0, 0.54, sheltered));
    // plunge mist off the active breakers
    let mist = clamp(roller.curl * 0.65 + sset.breaking * 0.5, 0.0, 1.0) * patchy * (1.0 - smoothstep(35.0, 130.0, dist));
    col = mix(col, vec3f(0.88, 0.96, 0.97) * (key * 0.6 + vec3f(0.5)), mist * 0.15);
    // feathered waterline: melt onto wet sand and pilings (no hard seam)
    let edge = clamp(max(smoothstep(0.0, 0.12, contact_depth), max(shore_foam, contact_foam) * 0.85 * smoothstep(0.0, 0.025, contact_depth)), 0.0, 1.0);
    col = mix(textureSampleLevel(t_scene, s_clamp, screen_uv, 0.0).rgb, col, edge);
    col = apply_fog(col, p);
    return vec4f(col, 1.0);
}

// Gemini's FluidFlux waterfall-preset water (fluid_flux_v2.rs SCENE_V2_WGSL
// `fs_water`, preset 0 "Poseidon pool" + its river): MI_WaterfallOver /
// CP_OceanBlue_02 SingleLayerWater optics (absorption distances 4.9 / 12.6 /
// 24.5 m, tiny scattering, ColorScaleBehindWater, 4 % overlay), HG in-scatter,
// churning turquoise bubble mixing and swirling boil foam along the whole
// impact line (`wf_impact_zone` / `wf_boil_core`), crystal clear downstream.
// The SWE foam / AC3 Worley textures are replaced by procedural fbm here.
const WF_ABSORB_M = vec3f(4.9, 12.6, 24.5);
const WF_SIGMA_S = vec3f(0.00075, 0.00375, 0.0045);
const WF_BEHIND = vec3f(0.65, 0.78, 0.7475);
const WF_OVERLAY = vec3f(0.15, 0.30, 0.45);
const WF_OVERLAY_ALPHA: f32 = 0.04;
const WF_FOAM_SCATTERING_SCALE: f32 = 10.0;
const WF_FOAM_COLOR_BASE: f32 = 0.5;
const WF_FOAM_COLOR_DETAIL: f32 = 0.5;
const PHASE_G_DEEP_SUN_LOW: f32 = -0.7;
const PHASE_G_DEEP_SUN_HIGH: f32 = 0.5;
const CHEAP_SCATTERING_POWER: f32 = 2.0;
const CHEAP_SCATTERING_SCALE: f32 = 10.0;

// AC3-style two-density foam field (x: wisps, y: dense cells), advected
fn ac3_foam(xz: vec2f, vel: vec2f, t: f32) -> vec2f {
    let q = xz - vel * t;
    let a = fbm2(q * 0.55 + vec2f(t * 0.07, 0.0), 4);
    let b = fbm2(q * 1.4 + a * 1.6 + vec2f(0.0, -t * 0.11), 3);
    return vec2f(smoothstep(0.35, 0.75, b), smoothstep(0.4, 0.7, a * 0.6 + b * 0.4));
}

fn shade_inland(i: WOut) -> vec4f {
    // this shader throws fragments away, so the GPU tests depth after it: leave at once
    // where something solid is in front (reverse Z)
    if (i.pos.z < textureLoad(t_scene_depth, vec2i(i.pos.xy), 0)) { discard; }
    let p = i.world;
    let t = g.cam_pos.w;
    let vvec = g.cam_pos.xyz - p;
    let dist = length(vvec);
    let v = vvec / dist;
    let screen_uv = i.pos.xy * g.screen.zw;
    let ground = terrain_h(p.xz);
    let vdepth = max(p.y - ground, 0.0);
    // inland water is only ever seen from above; its underside (e.g. the
    // outlet channel seen from the plunge pool) must not draw
    if (g.cam_pos.y < p.y - 0.05) { discard; }

    let pool = i.kind == 103u;
    // impact line distance (pool vertices carry it in the foam slot)
    let d_imp = select(60.0, i.foam, pool);
    let wf_impact_zone = 1.0 - smoothstep(2.2, 10.5, d_imp);
    let wf_boil_core = 1.0 - smoothstep(0.8, 5.8, d_imp);

    let river = i.kind == 102u;
    let lake = i.kind == 101u;
    let d = -v;
    let surf_z = linear_depth(i.pos.z);
    // ---- what lies behind the surface: a rock, slab or piling close under
    // (or through) it is where the current breaks into foam
    let scene_d0 = textureSampleLevel(t_scene_depth, s_clamp, screen_uv, 0);
    let hp = world_from_screen(screen_uv, max(scene_d0, 1e-7));
    let obj = scene_d0 > 0.0 && hp.y > ground + 0.3 && linear_depth(scene_d0) > surf_z;
    let contact_depth = select(vdepth, clamp(p.y - hp.y, 0.0, vdepth), obj);
    // continuity: the same discharge runs faster over the shallows (the ford
    // riffle) than through the ~2 m pools; flow comes from the river layout
    let speed_k = select(1.0, clamp(1.9 / max(contact_depth, 0.3), 1.0, 3.2), river);
    let flow = i.flow * speed_k;
    let fspeed = length(flow);

    var rough_scale = mix(0.55, 2.4, wf_impact_zone);
    if (lake) { rough_scale = 0.45; }
    if (river) {
        // faster water is rougher: standing waves and boils over the riffle
        rough_scale = 0.5 + 0.55 * smoothstep(0.6, 3.5, fspeed);
    }
    let fade_n = 1.0 - smoothstep(15.0, 400.0, dist);
    let footprint_n = dist * 1.6 * g.screen.w / max(abs(v.y), 0.12);
    var gr = flow_ripple_grad(p.xz, t, flow, rough_scale, footprint_n) * (0.12 + 0.88 * fade_n);
    if (river && fspeed > 0.4) {
        // current-aligned boils and V-ripples: streaks stretched along the flow
        let fd = flow / fspeed;
        let fs = vec2f(fd.y, -fd.x);
        let q = vec2f(dot(p.xz, fs) * 1.6, dot(p.xz, fd) * 0.45);
        let cyc = 1.6;
        let f0 = fract(t / cyc);
        let f1 = fract(t / cyc + 0.5);
        let w = abs(2.0 * f0 - 1.0);
        let adv = fspeed * 0.45;
        let s0 = fbm2(q - vec2f(0.0, adv * f0 * cyc), 3);
        let s1 = fbm2(q - vec2f(0.0, adv * f1 * cyc) + vec2f(7.7, 3.1), 3);
        let e = 0.2;
        let s0x = fbm2(q + vec2f(e, 0.0) - vec2f(0.0, adv * f0 * cyc), 3);
        let s1x = fbm2(q + vec2f(e, 0.0) - vec2f(0.0, adv * f1 * cyc) + vec2f(7.7, 3.1), 3);
        let dx = mix(s0x - s0, s1x - s1, w) / e;
        gr += fs * dx * 0.22 * smoothstep(0.4, 2.5, fspeed) * fade_n;
    }
    var n = normalize(i.swell_n + vec3f(-gr.x, 0.0, -gr.y) * (1.0 + (fbm2(p.xz * 0.02 + t * 0.01, 3) - 0.5) * 0.6));
    if (wf_boil_core > 0.01) {
        // boil domes heaving outward from the impacts
        let bq = p.xz * 0.9 + vec2f(sin(t * 0.7), t * 0.9);
        let e = 0.15;
        let b0 = fbm2(bq, 3);
        let bx = fbm2(bq + vec2f(e, 0.0), 3);
        let bz = fbm2(bq + vec2f(0.0, e), 3);
        n = normalize(n + vec3f(-(bx - b0), 0.0, -(bz - b0)) / e * 0.35 * wf_boil_core);
    }
    n = normalize(mix(n, vec3f(0.0, 1.0, 0.0), smoothstep(250.0, 2500.0, dist) * 0.65));

    // ---- refraction: Snell-bent ray to the bed (same model as the sea)
    var bed = BedHit(vec2f(0.0), 0.0, vdepth, false);
    if (!obj && dist < 160.0 && vdepth > 0.01) {
        bed = refract_bed(p, d, n, vdepth, surf_z, screen_uv);
    }
    var ruv = screen_uv;
    var rd = scene_d0;
    if (bed.ok) {
        ruv = bed.uv;
        rd = textureSampleLevel(t_scene_depth, s_clamp, ruv, 0);
    } else {
        // objects and far water: a small normal-driven offset, depth-tested
        let off = n.xz * 0.012 * clamp(contact_depth * 0.64, 0.0, 1.0) / max(dist * 0.05, 1.0);
        let uv2 = clamp(screen_uv + off, vec2f(0.002), vec2f(0.998));
        let rd2 = textureSampleLevel(t_scene_depth, s_clamp, uv2, 0);
        if (linear_depth(rd2) >= surf_z) {
            ruv = uv2;
            rd = rd2;
        }
    }
    var floor_lin = linear_depth(rd);
    if (rd <= 0.0) { floor_lin = dist + 400.0; }
    let path_m = select(clamp((floor_lin - surf_z) * dist / max(surf_z, 1e-3), 0.0, 400.0), bed.path, bed.ok);
    let bed_depth = select(min(contact_depth, path_m * max(v.y, 0.05) + 0.3), bed.bed_depth, bed.ok);
    let refr_bg = textureSampleLevel(t_scene, s_clamp, ruv, 0.0).rgb;

    // ---- the water column: Lee / Maritorena shallow-water optics with the
    // fresh-water coefficients (the sea's model): bed radiance attenuated
    // by Kd down and c up the bent path, deep reflectance filling in
    let sun_dir_v = sun_dir();
    let shadow = shadow_at(p, vec3f(0.0, 1.0, 0.0));
    let sun_col = sun_radiance() * 0.76;
    let sky_amb = vec3f(0.16, 0.24, 0.35);
    let fa = fbm2(p.xz * 0.8 + flow * t * 0.6, 3);
    let ac3 = ac3_foam(p.xz, flow * 0.8, t);
    let kd = select(select(RIVER_KD, LAKE_KD, lake), mix(LAKE_KD, RIVER_KD, 0.4), pool);
    let kc = select(select(RIVER_C, LAKE_C, lake), mix(LAKE_C, RIVER_C, 0.4), pool);
    let rrs = select(select(RIVER_RRS, LAKE_RRS, lake), mix(LAKE_RRS, RIVER_RRS, 0.4), pool);
    let T = exp(-kc * path_m - kd * bed_depth);
    let e_sun = sun_radiance() * max(sun_dir_v.y, 0.0) * shadow + vec3f(0.55, 0.70, 0.95);
    let deep_rad = rrs * e_sun * (0.8 + 0.2 * (1.0 - v.y));
    var water_vol = refr_bg * T * BED_EXIT + deep_rad * (vec3f(1.0) - T);

    // ---- whitewater where the current breaks: over and around rocks that
    // reach (or nearly reach) the surface, across the fast shallow riffle,
    // and the impact line at the foot of the falls
    let wade = obj && contact_depth < 0.6;
    let rock_env = select(0.0, (1.0 - smoothstep(0.02, 0.55, contact_depth)) * smoothstep(0.0, 0.02, contact_depth + 0.01), wade);
    let riffle = select(0.0, smoothstep(1.4, 2.6, speed_k) * smoothstep(0.03, 0.25, vdepth), river);
    let wake_lace = smoothstep(0.35, 0.8, ac3.x * 0.6 + fa * 0.5);
    let rock_foam = clamp(rock_env * (0.55 + 0.45 * smoothstep(0.3, 1.5, fspeed)) * (0.45 + 0.55 * wake_lace), 0.0, 1.0);
    let riffle_foam = riffle * smoothstep(0.45, 0.85, ac3.x * 0.55 + ac3.y * 0.25 + fa * 0.35) * 0.8;
    let river_foam = max(select(i.foam, 0.0, pool), max(rock_foam, riffle_foam));
    let foam_in = clamp(river_foam + wf_impact_zone * 0.62, 0.0, 1.0);

    // ---- churning turquoise subsurface bubble mixing along the impact line
    let wf_pool_aer = wf_impact_zone;
    let sub_in = wf_boil_core * 0.85 + river_foam * 0.3;
    let sub_turb = clamp(pow(clamp(sub_in * 0.58 + foam_in * 0.42 + wf_impact_zone * 0.48, 0.0, 1.0), 1.25) * (0.35 + 0.65 * ac3.y), 0.0, 0.86)
        * select(1.0, mix(0.55, 1.0, wf_boil_core), wf_pool_aer > 0.05);
    let pool_jade = mix(WF_SIGMA_S * 12.0, vec3f(0.36, 0.58, 0.65), 0.52);
    let sub_bubble = mix(pool_jade, vec3f(0.22, 0.66, 0.76), clamp(wf_pool_aer * 0.75 + wf_boil_core * 0.45, 0.0, 1.0))
        * (sky_amb * 0.55 + sun_col * (0.95 / PI) * max(dot(n, sun_dir_v), 0.16) * (0.35 + 0.65 * shadow));
    water_vol = mix(water_vol, sub_bubble, sub_turb * mix(0.38, 0.74, wf_impact_zone));

    // ---- foam: swirling boil on the impact line, wisps in the wake, clear beyond
    let swirl_boil = wf_boil_core * (0.45 + 0.55 * ac3.y) * (0.42 + 0.58 * fa) * 1.15;
    let wake_wisps = clamp(river_foam * (0.34 + 0.60 * ac3.x) * (0.40 + 0.60 * fa)
                         + wf_impact_zone * (0.48 + 0.52 * fa) * (0.45 + 0.55 * ac3.x) + swirl_boil, 0.0, 1.0);
    let clear_pool_foam = pow(clamp((wake_wisps - 0.32) / 0.68, 0.0, 1.0), 1.85) * 0.65;
    let boil_pool_foam = smoothstep(0.18, 0.84, wake_wisps) * 0.88;
    var foam_opacity = mix(clear_pool_foam, boil_pool_foam, clamp(wf_boil_core * 1.15, 0.0, 1.0));
    // shoreline lace where the water runs thin
    foam_opacity = max(foam_opacity, smoothstep(0.3, 0.0, vdepth) * smoothstep(0.45, 0.75, fa) * 0.5);

    // ---- lit coverage layer (overlay tint + foam) on top of the volume
    let wl_fade = clamp(vdepth, 0.0, 1.0);
    let wf_clear_damp = mix(0.28, 1.0, wf_impact_zone);
    let wl_opacity = WF_OVERLAY_ALPHA * wl_fade * wf_clear_damp;
    let fn_z = 0.8 + 0.2 * ac3.x;
    let foam_col = vec3f(WF_FOAM_COLOR_BASE) * ((fn_z + fa) * WF_FOAM_COLOR_DETAIL) * 2.0;
    let top_pm = mix(wl_opacity * WF_OVERLAY * 0.1, foam_col, foam_opacity);
    let top_opacity = wl_opacity + foam_opacity - wl_opacity * foam_opacity;
    let top_base = top_pm / max(top_opacity, 0.0001);
    let top_wrap = clamp(dot(n, sun_dir_v) * 0.5 + 0.5, 0.0, 1.0);
    let top_lit = top_base * (sky_amb + sun_col * (1.0 / PI) * top_wrap * shadow);
    let water_body = mix(water_vol, top_lit, top_opacity);

    // ---- specular & reflection (WaterSpecular 0.07, F0 = 0.08 * specular)
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let specular = mix(0.07 + pow(1.0 - ndotv, 5.0), 0.1, foam_opacity);
    let f0 = 0.08 * clamp(specular, 0.0, 1.0);
    let fres = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);
    let r = reflect(-v, n);
    let ssr = ssr_lite(p, r, n, screen_uv, dist);
    let rtr = rt_reflect(p, r, ssr, ssr_dist(dist));
    let refl = mix(mix(sky_reflect(r), ssr.rgb, ssr.a), rtr.rgb, rtr.a);
    let rough = mix(0.028, 0.3, foam_opacity);
    let h = normalize(sun_dir_v + v);
    let spec = d_ggx(max(dot(n, h), 0.0), max(rough * rough, 0.0022) + dist * 0.00008) * 0.25 * fres;
    var col = mix(water_body, refl, fres * (1.0 - foam_opacity)) + sun_radiance() * spec * shadow * (1.0 - foam_opacity);
    col = apply_fog(col, p);
    return vec4f(col, 1.0);
}

@fragment
fn fs_water(i: WOut) -> @location(0) vec4f {
    // derivatives first, in uniform control flow (IFFT lookups use textureSampleGrad)
    let gx = dpdx(i.raw_xz);
    let gy = dpdy(i.raw_xz);
    // which side of the (displaced) surface the camera sees: geometric normal
    let ng = cross(dpdy(i.world), dpdx(i.world));
    let ngu = select(ng, -ng, ng.y < 0.0);
    let from_below = dot(g.cam_pos.xyz - i.world, ngu) < 0.0 || g.cam_pos.y < i.world.y - 1.5;
    if (i.kind == 100u) {
        // No sea in the passage under the beach, nor in the domes, which stand out of it. No
        // `discard`: see INLAND.
        let dome = min(distance(i.world, g.dome0.xyz), distance(i.world, g.dome1.xyz));
        if (dome < g.tunnel2.z + 0.25 || way_in(i.world)) { return vec4f(textureLoad(t_scene, vec2i(i.pos.xy), 0).rgb, 1.0); }
        return shade_sea(i, gx, gy, from_below);
    }
    if (!INLAND) { return vec4f(0.0); }
    return shade_inland(i);
}

// ================================================================== clear glass (tunnel, domes)
// Which of the clear glass to draw: 0 all of it, 1 what is under the sea's level, 2 what is over it.
override GLASS_PART: f32 = 0.0;

struct GOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) uv: vec2f,
    @location(4) aux: f32,
}

@vertex
fn vs_glass(i: WIn) -> GOut {
    var o: GOut;
    o.world = i.pos;
    o.pos = g.view_proj * vec4f(i.pos, 1.0);
    o.normal = i.normal;
    o.color = i.color;
    o.uv = i.uv;
    o.aux = i.aux;
    return o;
}

fn glass_screen(q: vec3f) -> vec2f {
    let c = g.view_proj * vec4f(q, 1.0);
    return vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
}

// Thick acrylic: Fresnel reflection, a slight refraction offset of the scene
// behind (the opaque HDR copy), bright edges where panels meet the arch frames
// and the plinth, and faint smudges / water spots. Output is alpha-blended, so
// the colour is solved so that the blend yields the refracted result while
// keeping any glass layer already drawn behind.
// Water of a fountain (riviera.rs). `kind`: 2 still water, 3 a falling strand, 4 the rings and
// the foam where a strand falls in.
fn fountain_water(i: GOut, v: vec3f, ff: bool) -> vec4f {
    let p = i.world;
    let t = g.cam_pos.w;
    let own = i.color.r;
    let dist = distance(p, g.cam_pos.xyz);
    let suv = i.pos.xy * g.screen.zw;
    let l = sun_dir();
    let sun = sun_radiance();
    let light = sun * 0.22 * max(l.y, 0.0) + sky_reflect(vec3f(0.0, 1.0, 0.0)) * 0.75;
    if (i.aux > 3.5) {
        let r = length(i.uv);
        if (r > 1.0) { discard; }
        let foam = smoothstep(0.42, 0.05, r + (vnoise(i.uv * 7.0 + vec2f(own * 40.0, t * 6.0)) - 0.5) * 0.5);
        let ring = sin(r * 21.0 - t * 11.0 + own * 6.28) * smoothstep(1.0, 0.55, r) * smoothstep(0.1, 0.3, r);
        let bright = max(ring, 0.0) * 0.16;
        let a = clamp(foam * 0.62 + bright, 0.0, 0.8);
        return vec4f(light * 0.92 * a, a);
    }
    if (i.aux > 2.5) {
        // breaks up into beads and threads as it falls
        let down = i.uv.y - t * 2.6;
        let thread = vnoise(vec2f(i.uv.x * 5.0 + own * 30.0, down * 9.0));
        let beads = vnoise(vec2f(own * 50.0, down * 26.0));
        let broken = smoothstep(0.25, 1.4, i.uv.y);
        let n = normalize(i.normal);
        let edge = 1.0 - abs(dot(n, v));
        var a = 0.16 + 0.42 * smoothstep(0.45, 0.85, thread) + 0.30 * edge * edge;
        a *= mix(1.0, smoothstep(0.28, 0.62, beads), broken * 0.75);
        let r = reflect(-v, n);
        let glint = pow(max(dot(r, l), 0.0), 60.0);
        let c = light * 0.95 + sky_reflect(r) * 0.20;
        a = clamp(a, 0.0, 0.85);
        return vec4f(c * a + sun * glint * 0.35, a);
    }
    // two trains of ripples and the shiver from the strands
    let near = 1.0 - smoothstep(12.0, 45.0, dist);
    let e = 0.02;
    let q = p.xz;
    let h = vec3f(ripples(q, t), ripples(q + vec2f(e, 0.0), t), ripples(q + vec2f(0.0, e), t));
    let n = normalize(vec3f((h.x - h.y) / e * 0.020 * near, 1.0, (h.x - h.z) / e * 0.020 * near));
    let F = fresnel(clamp(dot(n, v), 0.0, 1.0), vec3f(0.02)).x;
    let r = reflect(-v, n);
    var off = -n.xz * 0.045 * near / max(dist * 0.35, 1.0);
    if (textureSampleLevel(t_scene_depth, s_clamp, suv + off, 0) > i.pos.z) { off = vec2f(0.0); }
    let behind = textureSampleLevel(t_scene, s_clamp, suv, 0.0).rgb;
    let under = textureSampleLevel(t_scene, s_clamp, suv + off, 0.0).rgb;
    let net = pow(clamp(1.0 - abs(h.x - 0.5) * 3.2, 0.0, 1.0), 5.0) * near;
    let glint = pow(max(dot(r, l), 0.0), 700.0) * 14.0;
    let want = under * vec3f(0.72, 0.90, 0.93) * (0.92 + 0.45 * net) * (1.0 - F) + sky_reflect(vec3f(r.x, max(r.y, 0.03), r.z)) * F + sun * glint * 0.4;
    let a = clamp(F + 0.35, 0.0, 0.95);
    return vec4f(want - behind * (1.0 - a), a);
}

fn ripples(q: vec2f, t: f32) -> f32 {
    let a = vnoise(q * 7.0 + vec2f(t * 0.9, t * 0.5));
    let b = vnoise(q * 12.0 - vec2f(t * 0.7, t * 1.3));
    let c = vnoise(q * 25.0 + vec2f(-t * 2.1, t * 1.7));
    return a * 0.48 + b * 0.34 + c * 0.18;
}

// What a pane of the tunnel mirrors for someone inside it: the rings of light and the lit edges of
// the floor, found by following the ray across the round tube, and the sea beyond them. `along`
// runs down the tunnel, `s` is the pane's place on it in metres. `blur` widens the lines.
fn tunnel_mirror(p: vec3f, n: vec3f, r: vec3f, along: vec3f, s: f32, blur: f32) -> vec3f {
    let ra = dot(r, along);
    let across = r - along * ra;
    let round = max(dot(across, across), 1e-3);
    var t = 2.0 * 3.4 * max(dot(r, n), 0.0) / round;
    let deck = g.tunnel2.x - 2.2;
    var on_floor = 0.0;
    if (r.y < -1e-3 && p.y > deck) {
        let tf = (deck - p.y) / r.y;
        if (tf < t) { t = tf; on_floor = 1.0; }
    }
    let q = p + r * t;
    // the sea or the sand behind the far side, from the picture itself where it shows them
    let c = g.view_proj * vec4f(p + r * (t + 6.0), 1.0);
    let at = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    let on = smoothstep(vec2f(0.0), vec2f(0.15), at) * smoothstep(vec2f(1.0), vec2f(0.85), at);
    let sea = mix(vec3f(0.03, 0.20, 0.25), vec3f(0.10, 0.42, 0.50), smoothstep(-0.5, 0.8, r.y)) * sun_radiance().g / 5.0;
    var col = sea;
    if (c.w > 0.0) {
        col = mix(sea, min(textureSampleLevel(t_scene, s_clamp, at, 0.0).rgb, vec3f(3.0)), on.x * on.y);
    }
    // rings every 5 m, two lines each
    let st = s + t * ra;
    let ds = abs(fract(st / 5.0 + 0.5) - 0.5) * 5.0;
    let w = 0.022 + blur;
    let away = exp(-t / 30.0);
    let line = exp(-pow((ds - 0.05) / w, 2.0)) * (0.022 / w) * (1.0 - on_floor * 0.6);
    // the light along both edges of the floor
    let side = normalize(cross(along, vec3f(0.0, 1.0, 0.0)));
    let axis = p + n * 3.4;
    let de = abs(abs(dot(q - axis, side)) - 2.5);
    let strip = exp(-pow(de / w, 2.0)) * (0.022 / w) * on_floor;
    return col + vec3f(0.25, 2.6, 3.4) * (line + strip) * away;
}

@fragment
fn fs_glass(i: GOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
    if ((GLASS_PART == 1.0 && p.y > 0.0 && i.aux < 1.5) || (GLASS_PART == 2.0 && (p.y <= 0.0 || i.aux > 1.5))) { discard; }
    if (i.aux > 1.5) {
        return fountain_water(i, v, ff);
    }
    let cosv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let F = fresnel(cosv, vec3f(0.045)).x;
    let r = reflect(-v, n);
    let tube = i.aux > 0.5;
    var refl: vec3f;
    if (p.y < 0.0) {
        if (ff) {
            // outside looking at the glass: the sunlit water column
            refl = vec3f(0.03, 0.22, 0.30) * (0.6 + 1.2 * max(r.y, 0.0)) * sun_radiance().g / 5.0;
        } else {
            // inside looking out: the dim lit interior (benches, LEDs, floor)
            let down = smoothstep(0.1, -0.6, r.y);
            refl = mix(vec3f(0.035, 0.06, 0.07), vec3f(0.08, 0.22, 0.26), down);
        }
    } else {
        refl = sky_reflect(r);
    }
    // `aux`: 1 the tunnel's wall and 1.25 its floor, with places on them in metres; 1.05 a hall's
    // wall and 1.2 its floor, with places counted in panes; 1.4 rings and blades of glass.
    let floor_ = i.aux > 1.1 && i.aux < 1.3;
    let hall = (i.aux > 1.02 && i.aux < 1.1) || (i.aux > 1.17 && i.aux < 1.22);
    let fin = i.aux > 1.3;
    // The pane's own axes in the world, from how its place on the tunnel changes over the screen.
    let px = dpdx(p);
    let py = dpdy(p);
    let ux = dpdx(i.uv);
    let uy = dpdy(i.uv);
    let suv = i.pos.xy * g.screen.zw;
    let tang = n - v * dot(n, v);
    var pane = select(vec2f(2.136, 2.5), vec2f(1.7233, 2.5), floor_);
    var q = select(i.uv + vec2f(1.068, 0.0), i.uv, floor_) / pane;
    if (hall) {
        let flat = max(abs(ux.x * uy.y - uy.x * ux.y), 1e-12);
        pane = clamp(vec2f(length(px * uy.y - py * ux.y), length(py * ux.x - px * uy.x)) / flat, vec2f(0.3), vec2f(8.0));
        q = i.uv;
    }
    let to = (0.5 - abs(fract(q) - 0.5)) * pane;
    // The bend is worked out for things this far behind the glass, the same for all of a pane:
    // taken from the picture it would jump at the outline of every leaf.
    let deep = select(14.0, 2.5, floor_);
    var off = vec2f(0.0);
    var split = 0.0;
    // Is the eye in the tunnel? The ring and the domes, or the straight way ashore.
    let run = ux.x * uy.y - uy.x * ux.y;
    let along = normalize((py * ux.x - px * uy.x) / select(run, 1e-12, abs(run) < 1e-12) + vec3f(1e-9));
    let eye = g.cam_pos.xyz;
    let within = max(interior_at(eye), select(0.0, 1.0, way_exit(eye, vec3f(0.0, 1.0, 0.0), 0.0) > 0.0));
    // from the sea outside, its surface hides what stands over it
    if (GLASS_PART == 0.0 && p.y > 0.0 && within < 0.5) { discard; }
    // what the water between the eye and the glass leaves of the glass's own shine
    let veil = select(vec3f(1.0), mix(exp(-vec3f(0.16, 0.052, 0.036) * distance(eye, p)), vec3f(1.0), within), eye.y <= 0.2);
    if (!tube) {
        // refraction: shift the scene behind along the tangential normal
        off = clamp(glass_screen(p + tang * 0.22 - n * 0.02) - suv, vec2f(-0.03), vec2f(0.03));
    } else {
        // Thick cast panes, each a little bowed and with rounded edges, work as weak lenses: they
        // make what is behind them slightly smaller, more so towards their edges, and the view
        // jumps from one pane to the next. Red and blue part a little where the glass is steep.
        let det = ux.x * uy.y - uy.x * ux.y;
        var bend = vec3f(0.0);
        if (abs(det) > 1e-12 && !fin) {
            let ax = normalize((px * uy.y - py * ux.y) / det + vec3f(1e-9));
            let ay = normalize((py * ux.x - px * uy.x) / det + vec3f(1e-9));
            let c = (fract(q) - 0.5) * 2.0;
            let own_tilt = (vec2f(hash12(floor(q) + 7.0), hash12(floor(q) + 19.0)) - 0.5) * 0.010;
            let rim_lens = sign(c) * exp(-to / 0.045) * 0.10;
            let k = c * 0.036 + c * abs(c) * abs(c) * 0.040 + rim_lens + own_tilt;
            bend = (ax * k.x + ay * k.y) * select(1.0, 0.35, floor_);
            split = 0.02;
        }
        // a slab moves the view sideways as well
        let slab = tang * select(0.05, 0.16, fin);
        let beyond = p - v * deep;
        off = glass_screen(beyond + bend * deep + slab) - glass_screen(beyond);
        off = clamp(off, vec2f(-0.06), vec2f(0.06));
        // Only one pane in a line of sight bends it: not the lower wall under the floor, and from
        // outside not the far wall.
        if (!floor_ && !fin && p.y < g.tunnel2.x - 2.2 && g.cam_pos.y > g.tunnel2.x - 2.2) { off = vec2f(0.0); }
        if (!ff && !floor_ && !fin) { off *= within; }
    }
    // nothing is known past the picture's edge
    let rest = min(suv, 1.0 - suv);
    off *= smoothstep(0.0, 0.05, rest.x) * smoothstep(0.0, 0.07, rest.y);
    // never pull something in front of the glass into it
    if (textureSampleLevel(t_scene_depth, s_clamp, suv + off, 0) > i.pos.z) { off *= 0.35; }
    if (textureSampleLevel(t_scene_depth, s_clamp, suv + off, 0) > i.pos.z) { off = vec2f(0.0); }
    let behind = textureSampleLevel(t_scene, s_clamp, suv, 0.0).rgb;
    var behind_r = textureSampleLevel(t_scene, s_clamp, suv + off, 0.0).rgb;
    if (fin) {
        // a ring's edge gathers a wide piece of the view: soft, and green from the depth of glass
        for (var k = 1; k < 5; k++) {
            behind_r += textureSampleLevel(t_scene, s_clamp, suv + off * (1.0 + 0.45 * f32(k)), 0.0).rgb;
        }
        behind_r = mix(behind_r * 0.2, vec3f(0.08, 0.50, 0.52), 0.28);
    }
    if (split > 0.0) {
        behind_r.r = textureSampleLevel(t_scene, s_clamp, suv + off * (1.0 - split), 0.0).r;
        behind_r.b = textureSampleLevel(t_scene, s_clamp, suv + off * (1.0 + split), 0.0).b;
    }
    if (tube && !ff && !floor_ && eye.y > 0.2 && p.y < 0.0) {
        // From a boat one looks down into a dome through the air, and out of its side into the sea.
        let down = eye + (p - eye) * (eye.y / (eye.y - p.y));
        if (min(distance(down, g.dome0.xyz), distance(down, g.dome1.xyz)) < g.tunnel2.z + 0.25) {
            let far = world_from_screen(suv, max(textureSampleLevel(t_scene_depth, s_clamp, suv, 0), 1e-6));
            let left = exp(-vec3f(0.16, 0.052, 0.036) * distance(far, p));
            behind_r = behind_r * left + sea_inscatter(-v, -p.y) * (1.0 - left);
        }
    }
    if (hall && !floor_) {
        // across a hall: what the picture shows there, else the sea
        let at = glass_screen(p + r * 24.0);
        let on = smoothstep(vec2f(0.0), vec2f(0.12), at) * smoothstep(vec2f(1.0), vec2f(0.88), at);
        refl = mix(vec3f(0.03, 0.20, 0.25), vec3f(0.10, 0.42, 0.50), smoothstep(-0.5, 0.8, r.y)) * sun_radiance().g / 5.0;
        if (p.y + r.y * 24.0 > 0.0 && r.y > 0.0) { refl = sky_reflect(r) * 0.6; }
        if ((g.view_proj * vec4f(p + r * 24.0, 1.0)).w > 0.0) {
            refl = mix(refl, min(textureSampleLevel(t_scene, s_clamp, at, 0.0).rgb, vec3f(3.0)), on.x * on.y);
        }
    } else if (tube && !ff && !floor_ && !fin) {
        let ay = along;
        // both faces of the thick glass mirror, the outer one a little beside the inner
        let blur = clamp(fwidth(i.uv.y) * 1.5, 0.0, 0.25);
        let one = tunnel_mirror(p, n, r, ay, i.uv.y, blur);
        let two = tunnel_mirror(p, n, r, ay, i.uv.y + 0.16 * dot(r, ay) + 0.02, blur + 0.012);
        refl = mix(one, two, 0.4);
    }

    // smudges, water spots and fine scratches
    let sm = smoothstep(0.55, 0.85, fbm2(i.uv * vec2f(0.9, 0.7) + vec2f(3.0, 1.0), 4));
    let spots = smoothstep(0.82, 0.95, vnoise(i.uv * 9.0)) * 0.6;
    let dirt = clamp(sm * 0.7 + spots, 0.0, 1.0);

    // Panes of the tunnel fitted edge to edge: a thin clear seam, and the ground edges of the glass
    // on both sides of it, which are green and catch the light. `aux`: 1 wall, 1.25 floor,
    // 1.4 the glass rings that stiffen it.
    var glint = 0.0;
    var seam = 0.0;
    var own = vec3f(0.0);
    if (tube && !fin) {
        let fw = max(select(fwidth(i.uv), fwidth(q) * pane, hall), vec2f(1e-4));
        let line = 1.0 - smoothstep(vec2f(0.004), vec2f(0.004) + fw * 1.3, to);
        let rim = (1.0 - smoothstep(vec2f(0.012), vec2f(0.012) + fw * 1.3, to)) * clamp(0.016 / fw, vec2f(0.25), vec2f(1.0));
        seam = max(line.x, line.y) * clamp(0.010 / max(min(fw.x, fw.y), 1e-4), 0.2, 1.0);
        glint = max(rim.x, rim.y) * 0.8;
        // each pane has its own slight tone
        own += (hash12(floor(q) + 3.0) - 0.5) * vec3f(0.006, 0.012, 0.012);
    }
    if (floor_) {
        // light along the edges runs into the glass, and a fine print of dots keeps it from
        // being slippery
        let e = select(min(i.uv.x, 5.17 - i.uv.x) - 0.08, 9.0, hall);
        own += vec3f(0.05, 0.55, 0.75) * (exp(-max(e, 0.0) / 0.10) * 0.55 + exp(-max(e, 0.0) / 0.5) * 0.10);
        let g2 = select(i.uv, p.xz, hall) / 0.045;
        let odd = vec2f(0.5 * f32(i32(floor(g2.y)) & 1), 0.0);
        let r2 = length(fract(g2 + odd) - 0.5);
        let fine = max(max(fwidth(g2.x), fwidth(g2.y)), 1e-3);
        let dots = mix(1.0 - smoothstep(0.17 - fine, 0.17 + fine, r2), 0.09, smoothstep(0.25, 0.8, fine));
        own += vec3f(0.55, 0.68, 0.70) * dots * 0.16;
        // the bright rings and the sea over one's head, as the floor mirrors them
        let far = p + r * (3.2 / max(abs(r.y), 0.30));
        let c = g.view_proj * vec4f(far, 1.0);
        let at = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
        let on = smoothstep(vec2f(0.0), vec2f(0.12), at) * smoothstep(vec2f(1.0), vec2f(0.88), at);
        if (c.w > 0.0 && ff) {
            refl = mix(vec3f(0.05, 0.24, 0.30), textureSampleLevel(t_scene, s_clamp, at, 0.0).rgb, on.x * on.y);
        }
    }
    if (fin) {
        // light from its root shines on inside it, brightest at the ground edges
        let grazing = pow(1.0 - cosv, 2.0);
        own += vec3f(0.05, 0.42, 0.58) * (0.07 + 0.40 * grazing);
    }
    let edge = pow(1.0 - cosv, 3.0);
    let lightdir = 0.5 + 0.5 * clamp(-n.y * select(1.0, -1.0, ff), -1.0, 1.0);
    let hi = vec3f(0.38, 0.95, 0.86) * (glint * (0.35 + 0.65 * lightdir) * (0.25 + 0.75 * edge)) * 0.75;

    var trans = (1.0 - F) * (1.0 - dirt * 0.12) * vec3f(0.95, 0.985, 1.0);
    // thick laminated glass is a little green
    if (floor_) { trans *= vec3f(0.70, 0.86, 0.86); }
    let haze = vec3f(0.12, 0.30, 0.34) * dirt * 0.10;
    let want = behind_r * trans * (1.0 - 0.45 * seam) + (refl * F + hi + haze + own) * veil;
    var a = clamp(F + 0.08 + dirt * 0.06 + glint * 0.2, 0.08, 0.95);
    // Where the view is bent, the pane covers the straight picture, or both would show.
    if (tube) { a = max(a, 0.93 * smoothstep(0.0, 0.0015, length(off))); }
    // premultiplied blend: out + dst * (1 - a) == want + (dst - behind) * (1 - a)
    let rgb = want - behind * (1.0 - a);
    return vec4f(rgb, a);
}
