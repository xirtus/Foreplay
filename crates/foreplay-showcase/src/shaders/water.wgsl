// Sea, inland water, clear glass and waterfall curtains. Prepended with common.wgsl.
//
// The sea (kind 100) is the engine's 3-cascade JONSWAP IFFT ocean
// (foreplay_render::ifft_ocean, cascades tiled at 250 / 67 / 17 m like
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
struct OceanParams {
    surf: vec4f,    // surf beach x, z; seaward dir x, z
    harbor: vec4f,  // harbour bay x, z; calm radius
    cfg: vec4f,     // x amplitude, y wind 0..1, z lagoon calm
}
@group(1) @binding(3) var<uniform> ocean: OceanParams;

const OCEAN_TILE = vec3f(250.0, 67.0, 17.0);
const OCEAN_TEXELS: f32 = 128.0;

fn sq(x: f32) -> f32 { return x * x; }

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

@vertex
fn vs_water(i: WIn) -> WOut {
    var o: WOut;
    var p = i.pos;
    let t = g.cam_pos.w;
    let ground = terrain_h(p.xz);
    o.raw_xz = p.xz;
    o.amp = 0.0;
    if (i.mat == 100u) {
        let depth = max(-ground, 0.0);
        let range = distance(p.xz, g.cam_pos.xz);
        // waves fade out over the last metres of depth so they never clip
        // through beaches, the tunnel or piers
        let shallow = smoothstep(1.4, 3.2, depth);
        let amp = sea_energy(p.xz, depth) * shallow;
        let d = ocean_disp(p.xz, i.aux) * amp;
        var h = d.xz * smoothstep(2.0, 6.0, depth);
        h *= min(1.0, 2.2 / max(length(h), 1e-4));
        p = vec3f(p.x + h.x, d.y, p.z + h.y);
        // shoaling rollers lift the water only where it is deep enough
        let sw = surf_weight(i.pos.xz) * (1.0 - smoothstep(160.0, 320.0, range));
        if (sw > 0.01 && depth > 0.12 && depth < 6.5) {
            let r = shoaling_roller(i.pos.xz, smooth_depth(i.pos.xz), t, ocean.cfg.y, surf_gain(i.pos.xz));
            let lift_env = smoothstep(0.7, 1.6, depth) * sw;
            p += vec3f(r.disp.x * 0.5, r.disp.y, r.disp.z * 0.5) * lift_env;
        }
        // a camera hovering just above the sea is never swallowed by a crest
        if (g.cam_pos.y > 0.0) {
            // (stays clear of the 0.25 m near plane even looking straight down)
            let ceil_y = min(g.cam_pos.y * 0.5, g.cam_pos.y - 0.4);
            let near = 1.0 - smoothstep(8.0, 40.0, range);
            let over = max(p.y - ceil_y, 0.0);
            p.y -= over * near;
        }
        o.depth = depth;
        o.amp = amp;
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
fn ssr_lite(p: vec3f, r: vec3f, n: vec3f, screen_uv: vec2f, range: f32) -> vec4f {
    let refl_dist = clamp(range * 0.85, 8.0, 160.0);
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
    let w = ex * ey * above * fade * hit * 0.8;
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
    let roller_band = still_depth > 0.12 && still_depth < 6.5 && dist < 320.0;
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
            let fade = (1.0 - smoothstep(160.0, 320.0, dist)) * sw;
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
    let gradient = ifft_slope + roller_n + swash_slope + shallow_cap + rip + contact_grad;
    let n_raw = normalize(vec3f(-gradient.x, 1.0, -gradient.y));
    var n = normalize(vec3f(n_raw.x, max(n_raw.y, 0.35), n_raw.z));

    // ---- seen from below the surface (diving, from the tunnel and domes)
    if (from_below) {
        let uw = underwater_surface(i, v, n, screen_uv, dist);
        return vec4f(uw, 1.0);
    }

    // ---- refraction: Beer-Lambert through the water column, chromatic SS offset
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
    let thick = clamp((floor_lin - surf_z) * dist / max(surf_z, 1e-3), 0.0, 400.0);
    let refr = vec3f(
        textureSampleLevel(t_scene, s_clamp, clamp(ruv - dsp, vec2f(0.002), vec2f(0.998)), 0.0).r,
        textureSampleLevel(t_scene, s_clamp, ruv, 0.0).g,
        textureSampleLevel(t_scene, s_clamp, clamp(ruv + dsp, vec2f(0.002), vec2f(0.998)), 0.0).b
    );
    let floor_depth = min(vdepth, thick * max(v.y, 0.05) + 0.5);
    let T = exp(-SEA_SIGMA * (thick + floor_depth * 0.85));
    let sun_in = sun_radiance() * max(sun_dir().y, 0.1);
    let inscatter = SEA_SCATTER * (sun_in * 0.09 + vec3f(0.30, 0.42, 0.55) * 0.55) * (1.0 - exp(-SEA_SIGMA * thick * 0.9 - 0.02));
    let under = refr * T + inscatter;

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
    let sss_col = mix(vec3f(0.015, 0.48, 0.44), vec3f(0.08, 0.78, 0.68), smoothstep(0.0, 3.0, contact_depth)) * key;
    let sss_mask = crest_h * (0.28 + 0.72 * back_sun) * (1.0 - F * 0.62) * sun_up;
    let lip_glow = clamp(roller.crest * 0.96 + roller.curl * 0.80, 0.0, 1.42) * (0.34 + 0.66 * back_sun) * (1.0 - F * 0.44) * sun_up;
    let emerald = mix(vec3f(0.012, 0.72, 0.62), vec3f(0.16, 0.95, 0.76), clamp(roller.curl * 1.2, 0.0, 1.0)) * key;
    let ridge_sss = ridge_crest * (0.45 + 0.55 * back_sun) * (1.0 - F * 0.52) * sun_up;
    let ridge_col = mix(vec3f(0.08, 0.62, 0.48), vec3f(0.24, 0.74, 0.48), 1.0 - smoothstep(0.06, 0.55, vdepth)) * key;
    let sss = sss_col * sss_mask * 0.30 + emerald * lip_glow * 0.55 + ridge_col * ridge_sss * 0.45;

    // ---- reflection: sky + SSR-lite, dual-lobe GGX sun glitter
    let r = reflect(d, n);
    var refl = sky_reflect(r);
    let ssr = ssr_lite(p, r, n, screen_uv, dist);
    refl = mix(refl, ssr.rgb, ssr.a);
    let hv = normalize(sun_dir() + v);
    let ndoth = max(dot(n, hv), 0.0);
    let ndotl = max(dot(n, sun_dir()), 0.0);
    // slope variance lost to filtering widens the lobe (Toksvig-style)
    let lost = (1.0 - lod2) * 0.025 + (1.0 - lod1) * 0.035 + (1.0 - lod0) * 0.05;
    let rough_sparkle = 0.016 + lost + 0.02 * (1.0 - cap_vis);
    let rough_sheen = 0.14 + 0.07 * wind;
    let f_spec = 0.02 + 0.98 * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let sun_sh = shadow_at(p, vec3f(0.0, 1.0, 0.0));
    let boost = 1.0 + shallow_mask * (0.6 + 1.0 * ridge_crest);
    let sparkle = min(d_ggx(ndoth, rough_sparkle) * 0.05 * boost, 30.0);
    let glitter = sun_radiance() * (d_ggx(ndoth, rough_sheen) * 0.02 + sparkle) * f_spec * ndotl * sun_sh;

    var col = mix(under + sss, refl, F) + glitter;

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
    let roller_foam = smoothstep(0.25, 0.70, roller.curl * 1.08 + roller.crest * 0.30) * mix(0.8, lace, mid) * mix(1.0, patchy, 0.45);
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
    let spent = zone * bands * sw * mix(0.7, lace, mid) * mix(1.0, patchy, 0.5) * 0.7;
    let frothy = clamp(shore_foam + contact_foam + roller_foam * 0.92 + crest_foam * 0.78 + spent, 0.0, 1.0);
    let foam_d = smoothstep(0.26, 0.80, frothy);
    let foam_tint = mix(vec3f(0.70, 0.92, 0.91), vec3f(0.96, 0.99, 0.995), foam_d) * (0.90 + 0.12 * bubble);
    let foam_col = foam_tint * (sun_radiance() * 0.11 * sun_sh * max(n.y, 0.5) + vec3f(0.55, 0.62, 0.72));
    col = mix(col, foam_col, frothy);
    // plunge mist off the active breakers
    let mist = clamp(roller.curl * 0.65, 0.0, 1.0) * patchy * (1.0 - smoothstep(35.0, 130.0, dist));
    col = mix(col, vec3f(0.88, 0.96, 0.97) * (key * 0.6 + vec3f(0.5)), mist * 0.15);
    // feathered waterline: melt onto wet sand and pilings (no hard seam)
    let edge = clamp(max(smoothstep(0.0, 0.12, contact_depth), max(shore_foam, contact_foam) * 0.85 * smoothstep(0.0, 0.025, contact_depth)), 0.0, 1.0);
    col = mix(textureSampleLevel(t_scene, s_clamp, screen_uv, 0.0).rgb, col, edge);
    col = apply_fog(col, p);
    return vec4f(col, 1.0);
}

fn shade_inland(i: WOut) -> vec4f {
    let p = i.world;
    let t = g.cam_pos.w;
    let vvec = g.cam_pos.xyz - p;
    let dist = length(vvec);
    let v = vvec / dist;
    let screen_uv = i.pos.xy * g.screen.zw;
    let ground = terrain_h(p.xz);
    let vdepth = max(p.y - ground, 0.0);

    var sigma = vec3f(0.6, 0.2, 0.17);
    var scatter = vec3f(0.015, 0.075, 0.065);
    var rough_scale = 0.8;
    if (i.kind == 101u) { // lake: deep green-blue, calm
        sigma = vec3f(0.55, 0.16, 0.13);
        scatter = vec3f(0.01, 0.07, 0.06);
        rough_scale = 0.45;
    }
    // plunge pool: churn under the falls (i.foam = 0..1 boil mask from scene.rs)
    let churn = select(0.0, i.foam, i.kind == 103u);
    if (i.kind == 103u) { rough_scale = mix(0.8, 2.6, churn); }
    var n = water_normal(p.xz, i.swell_n, t, i.flow, rough_scale, dist, v.y);
    if (i.kind == 103u && churn > 0.01) {
        // boil domes: chaotic, fast-moving surface heaving outward from the impact
        let bq = p.xz * 0.9 + vec2f(sin(t * 0.7), t * 0.9) ;
        let e = 0.15;
        let b0 = fbm2(bq, 3);
        let bx = fbm2(bq + vec2f(e, 0.0), 3);
        let bz = fbm2(bq + vec2f(0.0, e), 3);
        n = normalize(n + vec3f(-(bx - b0), 0.0, -(bz - b0)) / e * 0.35 * churn);
    }
    n = normalize(mix(n, vec3f(0.0, 1.0, 0.0), smoothstep(250.0, 2500.0, dist) * 0.65));
    // inland water is only ever seen from above; its underside (e.g. the
    // outlet channel seen from the plunge pool) must not draw
    if (g.cam_pos.y < p.y - 0.05) { discard; }

    // ---- refraction (through the surface onto the floor)
    let scene_d = textureSampleLevel(t_scene_depth, s_clamp, screen_uv, 0);
    let surf_lin = dist;
    let off = (n.xz - i.swell_n.xz * 0.7) * 0.0045 * clamp(vdepth, 0.0, 2.5) / max(dist * 0.05, 1.0);
    var ruv = screen_uv + off;
    var rd = textureSampleLevel(t_scene_depth, s_clamp, ruv, 0);
    var floor_lin = linear_depth(rd);
    if (floor_lin < linear_depth(i.pos.z)) {
        ruv = screen_uv;
        rd = scene_d;
        floor_lin = linear_depth(rd);
    }
    if (rd <= 0.0) { floor_lin = surf_lin + 400.0; }
    let surf_z = linear_depth(i.pos.z);
    let thick = clamp((floor_lin - surf_z) * surf_lin / max(surf_z, 1e-3), 0.0, 400.0);
    let refr = textureSampleLevel(t_scene, s_clamp, ruv, 0.0).rgb;
    let floor_depth = min(vdepth, thick * max(v.y, 0.05) + 0.5);
    let T = exp(-sigma * (thick + floor_depth * 0.85));
    let sun_in = sun_radiance() * max(sun_dir().y, 0.1);
    let inscatter = scatter * (sun_in * 0.09 + vec3f(0.30, 0.42, 0.55) * 0.55) * (1.0 - exp(-sigma * thick * 0.9 - 0.02));
    var under = refr * T + inscatter;
    if (i.kind == 103u) {
        // entrained bubbles: the churned water glows milky turquoise instead of
        // showing the dark bed
        let bub = churn * smoothstep(0.25, 0.65, fbm2(p.xz * 0.6 - vec2f(0.0, t * 0.8), 3) + 0.3 * churn);
        let aer_col = vec3f(0.30, 0.62, 0.60) * (sun_radiance() * 0.08 + vec3f(0.45, 0.55, 0.6));
        under = mix(under, aer_col, clamp(bub * 0.85 + churn * 0.45, 0.0, 0.92));
    }

    // ---- reflection
    let r = reflect(-v, n);
    let refl = sky_reflect(r);
    let F = fresnel(max(dot(n, v), 0.0), vec3f(0.02)).x;
    let h = normalize(sun_dir() + v);
    let spec = d_ggx(max(dot(n, h), 0.0), 0.012 + dist * 0.00008) * 0.25 * F;
    var col = mix(under, refl, F) + sun_radiance() * spec * shadow_at(p, vec3f(0.0, 1.0, 0.0));

    // ---- foam
    let fnoise = fbm2(p.xz * 0.35 + vec2f(t * 0.05, -t * 0.03), 4);
    var foam = 0.0;
    if (i.kind == 103u) {
        // churning white boil: dense foam cells advecting radially out of the
        // impact zones, breaking into lacy streaks and bubble rafts further out
        let q = p.xz * 0.45;
        let cells = fbm2(q * 0.8 + vec2f(t * 0.12, -t * 0.25), 4);
        let lace = fbm2(q * 2.6 + vec2f(-t * 0.4, t * 0.25) + cells * 2.5, 3);
        let core = smoothstep(0.42, 0.8, churn);
        let mid = smoothstep(0.64 - 0.55 * churn, 0.76 - 0.45 * churn, cells * 0.6 + lace * 0.4 + 0.2 * churn);
        foam += max(core * (0.75 + 0.25 * lace), mid * smoothstep(0.08, 0.35, churn));
        // drifting foam streaks downstream
        foam += smoothstep(0.62, 0.8, lace) * smoothstep(0.03, 0.2, churn) * 0.5;
    } else {
        foam += i.foam * smoothstep(0.3, 0.7, fnoise + 0.2 * sin(t * 3.0 + p.z * 0.8));
    }
    foam += smoothstep(0.35, 0.0, vdepth) * smoothstep(0.4, 0.7, fnoise) * 0.6;
    foam = clamp(foam, 0.0, 1.0);
    let foam_col = vec3f(0.92, 0.95, 0.97) * (sun_radiance() * 0.11 * shadow_at(p, vec3f(0.0, 1.0, 0.0)) + vec3f(0.55, 0.62, 0.72));
    col = mix(col, foam_col, foam * 0.9);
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
        return shade_sea(i, gx, gy, from_below);
    }
    return shade_inland(i);
}

// ================================================================== clear glass (tunnel, domes)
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
@fragment
fn fs_glass(i: GOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let p = i.world;
    let v = normalize(g.cam_pos.xyz - p);
    var n = normalize(i.normal);
    if (!ff) { n = -n; }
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
    // refraction: shift the scene behind along the tangential normal
    let suv = i.pos.xy * g.screen.zw;
    let tang = n - v * dot(n, v);
    let ruv = glass_screen(p + tang * 0.22 - n * 0.02);
    var off = clamp(ruv - suv, vec2f(-0.03), vec2f(0.03));
    let d_off = textureSampleLevel(t_scene_depth, s_clamp, suv + off, 0);
    let d_px = textureSampleLevel(t_scene_depth, s_clamp, suv, 0);
    // keep the shift within one surface: no foreground bleeding, no far-water leaks
    if (d_off > i.pos.z || abs(linear_depth(max(d_off, 1e-7)) - linear_depth(max(d_px, 1e-7))) > 0.15 * linear_depth(max(d_px, 1e-7)) + 0.3) {
        off = vec2f(0.0);
    }
    let behind = textureSampleLevel(t_scene, s_clamp, suv, 0.0).rgb;
    let behind_r = textureSampleLevel(t_scene, s_clamp, suv + off, 0.0).rgb;

    // smudges, water spots and fine scratches
    let sm = smoothstep(0.55, 0.85, fbm2(i.uv * vec2f(0.9, 0.7) + vec2f(3.0, 1.0), 4));
    let spots = smoothstep(0.82, 0.95, vnoise(i.uv * 9.0)) * 0.6;
    let dirt = clamp(sm * 0.7 + spots, 0.0, 1.0);

    // bright joint lines beside each arch frame and above the plinth
    var glint = 0.0;
    if (tube) {
        let dr = abs(fract(i.uv.y / 5.0 + 0.5) - 0.5) * 5.0;
        let fw = max(fwidth(i.uv.y), 1e-4);
        glint = (1.0 - smoothstep(0.0, fw * 1.5 + 0.004, abs(dr - 0.15))) * 0.5;
        let ue = min(i.uv.x, 15.08 - i.uv.x);
        let fu = max(fwidth(i.uv.x), 1e-4);
        glint = max(glint, (1.0 - smoothstep(0.0, fu * 1.5 + 0.004, abs(ue - 1.02))) * 0.6);
    } else {
        glint = 0.0;
    }
    let edge = pow(1.0 - cosv, 3.0);
    let lightdir = 0.5 + 0.5 * clamp(-n.y * select(1.0, -1.0, ff), -1.0, 1.0);
    let hi = vec3f(0.7, 0.95, 1.0) * (glint * (0.35 + 0.65 * lightdir) * (0.25 + 0.75 * edge)) * 1.6;

    let trans = (1.0 - F) * (1.0 - dirt * 0.12) * vec3f(0.95, 0.985, 1.0);
    let haze = vec3f(0.12, 0.30, 0.34) * dirt * 0.10;
    let want = behind_r * trans + refl * F + hi + haze;
    let a = clamp(F + 0.08 + dirt * 0.06 + glint * 0.2, 0.08, 0.95);
    // premultiplied blend: out + dst * (1 - a) == want + (dst - behind) * (1 - a)
    let rgb = want - behind * (1.0 - a);
    return vec4f(rgb, a);
}

// ================================================================== waterfall curtains
// Aerated white-water body of the falls. With the FluidFlux systems active this
// layer is drawn over the library's glassy nappe: it is fully clear at the lip
// (so the green poured-glass crest shows), then the sheet breaks into white
// aerated ropes with open gaps a few metres down, and boils into a solid white
// skirt at the foot. Without them (fallback) the same layer is the whole fall.
@fragment
fn fs_falls(i: WOut2) -> @location(0) vec4f {
    let p = i.world;
    let t = g.cam_pos.w;
    let u = i.uv.x;
    let fall = i.uv.y;
    let width = i.extra.x;
    let side = i.extra.y;
    let v = normalize(g.cam_pos.xyz - p);
    let speed = 2.6 + sqrt(2.0 * 9.81 * max(fall, 0.0));
    // advect with the water: features keep their metre length as the sheet accelerates
    let xm = u * width + i.aux * 13.0;
    let birth = t - sqrt(2.0 * max(fall, 0.0) / 9.81);
    // ropes: 0.6-1.6 m wide columns that wander slowly and split lower down
    let wob = (fbm2(vec2f(fall * 0.05 - t * 0.2, i.aux * 7.0 + xm * 0.05), 3) - 0.5) * 1.6;
    let rope = fbm2(vec2f((xm + wob) * 0.85, birth * 0.35), 4);
    let strand = fbm2(vec2f((xm + wob) * 4.2 + 5.0, birth * 1.6 + fall * 0.07), 3);
    let clump = fbm2(vec2f(xm * 1.7 + 11.0, birth * 2.4 + fall * 0.16), 3);
    // ragged edges that fray outward
    let uu = u + (fbm2(vec2f(fall * 0.09 - t * 0.35, i.aux * 3.0), 3) - 0.5) * 0.25 * smoothstep(0.0, 8.0, fall);
    let edges = smoothstep(0.0, 0.10, uu) * smoothstep(1.0, 0.90, uu);
    // aeration: clear glass at the lip, white within a few metres, fully white at the foot
    let aer = smoothstep(mix(1.2, 0.3, side), mix(9.0, 3.5, side), fall);
    let foot = smoothstep(0.72, 1.0, i.tt);
    var dens = smoothstep(0.40, 0.54, rope * 0.6 + strand * 0.4 + 0.06 * aer);
    dens = max(dens, smoothstep(0.55, 0.72, clump) * 0.8);
    // gaps open up mid-fall, close again in the boiling skirt
    let gaps = mix(1.0, smoothstep(0.33, 0.43, rope), smoothstep(4.0, 14.0, fall) * (1.0 - foot));
    // a thin translucent veil of spray always fills between the ropes
    dens = clamp(mix(0.42 * smoothstep(0.25, 0.4, rope), 1.0, dens * gaps) + foot * 0.55 * smoothstep(0.3, 0.6, clump + 0.15), 0.0, 1.0);
    // lighting: multiple-scattering white water, shadowed and self-shadowed in the gaps
    let nrm = normalize(i.normal);
    let sh = shadow_at(p, nrm);
    let ndl = clamp(dot(nrm, sun_dir()) * 0.6 + 0.4, 0.0, 1.0);
    let fwd = pow(clamp(dot(-v, sun_dir()), 0.0, 1.0), 6.0);
    let thick = 0.55 + 0.45 * strand;
    let lit = sun_radiance() * 0.15 * ndl * (0.3 + 0.7 * sh) * (0.8 + 0.6 * fwd) * thick
        + vec3f(0.50, 0.60, 0.72) * (0.75 + 0.25 * strand);
    // cool blue-grey cores where the water is thickest and least lit
    let core = vec3f(0.30, 0.40, 0.46) * (0.6 + 0.4 * sh);
    let col = mix(core, lit, smoothstep(0.15, 0.75, dens * thick + 0.2));
    let a = clamp(pow(dens, 0.8) * aer * edges * 1.1 + 0.25 * foot * edges, 0.0, 0.97);
    if (a < 0.004) { discard; }
    return vec4f(apply_fog(col, p) * a, a);
}

struct WOut2 {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aux: f32,
    @location(4) extra: vec2f,
    @location(5) tt: f32,
}

@vertex
fn vs_falls(i: WIn) -> WOut2 {
    var o: WOut2;
    // slight wobble of the sheet
    let t = g.cam_pos.w;
    var p = i.pos;
    p.z += sin(t * 3.0 + i.uv.x * 9.0 + i.uv.y * 0.4) * 0.12 * i.wind;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.normal = i.normal;
    o.uv = i.uv;
    o.aux = i.aux;
    o.extra = i.color.xy;
    o.tt = i.wind;
    return o;
}

// ================================================================== mist billboards
struct MOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) uv: vec2f,
    @location(2) seed: f32,
}

@vertex
fn vs_mist(i: WIn) -> MOut {
    // i.pos = centre, i.uv = corner (-1..1), i.aux = size, i.wind = seed
    let t = g.cam_pos.w;
    let fwd = normalize(i.pos - g.cam_pos.xyz);
    let right = normalize(cross(fwd, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    var c = i.pos;
    c.y += fract(t * 0.05 + i.wind) * 6.0;
    let size = i.aux * (0.8 + 0.4 * fract(t * 0.05 + i.wind));
    let p = c + (right * i.uv.x + up * i.uv.y) * size;
    var o: MOut;
    o.world = p;
    o.pos = g.view_proj * vec4f(p, 1.0);
    o.uv = i.uv;
    o.seed = i.wind;
    return o;
}

@fragment
fn fs_mist(i: MOut) -> @location(0) vec4f {
    let r = length(i.uv);
    if (r > 1.0) { discard; }
    let n = fbm2(i.uv * 2.0 + i.seed * 17.0 + g.cam_pos.w * 0.1, 4);
    var a = (1.0 - smoothstep(0.2, 1.0, r)) * smoothstep(0.25, 0.7, n) * 0.10;
    // soft particles against the scene depth
    let suv = i.pos.xy * g.screen.zw;
    let sd = linear_depth(textureSampleLevel(t_scene_depth, s_clamp, suv, 0));
    // both along the camera axis (view-z), not ray distance vs view-z
    let md = linear_depth(i.pos.z);
    a *= smoothstep(0.0, 3.0, sd - md);
    let v = normalize(g.cam_pos.xyz - i.world);
    let lit = sun_radiance() * 0.10 * (0.6 + 1.2 * hg(dot(-v, sun_dir()), 0.6)) + vec3f(0.55, 0.62, 0.72);
    return vec4f(lit * a, a);
}
