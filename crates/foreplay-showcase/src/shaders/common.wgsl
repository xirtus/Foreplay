// Fernbank Island showcase — shared shader code (globals, noise, sky, lighting, fog).

struct Globals {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    shadow_mat: mat4x4f,
    cam_pos: vec4f,     // xyz camera, w = time (s)
    sun_dir: vec4f,     // xyz toward the sun, w = sun intensity
    sun_color: vec4f,   // rgb, w = exposure
    screen: vec4f,      // w, h, 1/w, 1/h
    params: vec4f,      // x near plane, y fog density, z cloud coverage, w wind
    tunnel: vec4f,      // center x, center z, rx, rz
    tunnel2: vec4f,     // axis y, radius, dome radius, shadow texel (m)
    dome0: vec4f,       // and w: 1 on a limestone coast (levels made from map data)
    dome1: vec4f,       // and w: metres of a breaking wave over an eye that is above the still sea
    extent: vec4f,      // EXT_X, EXT_Z, CELL, nx
    grade: vec4f,       // x saturation, y contrast, z warmth, w how far a wide view is bent
    shadow_near: mat4x4f, // near shadow cascade (layer 1)
    cascade: vec4f,     // x near texel (m), y near depth bias, z wide depth bias, w near enabled
    post: vec4f,        // x GTAO strength, y contact shadow strength, z SSGI strength, w CAS sharpen
    lens: vec4f,        // x chromatic aberration, y vignette, z grain, w god-ray strength
    atmo: vec4f,        // x marine-layer density, y aerial density, z cloud coverage boost, w aerial grade
    // ---- [alive] time of day / weather (render.rs `Env`; see the alive_* functions)
    alive0: vec4f,      // x night 0..1, y sky scale, z ambient scale, w lightning flash
    alive1: vec4f,      // xyz moon direction, w surface wetness
    alive2: vec4f,      // rgb sky tint, w puddles
    alive3: vec4f,      // xy wind (m/s, xz), z rain rate, w lamp count
    alive4: vec4f,      // ground-mark field bounds: origin xz, 1/size xz
    alive5: vec4f,      // x cloud light, y window glow, z emissive boost, w star brightness
    lamps: array<vec4f, 24>, // xyz position, w strength (night street lamps / lanterns)
}

@group(0) @binding(0) var<uniform> g: Globals;
// r = terrain height (f32 bits), g = packed ground cover (grassfield::Cover::pack),
// b = metres over the lake, pool or river beside it (f32 bits; 50 = none near)
@group(0) @binding(1) var t_height: texture_2d<u32>;
@group(0) @binding(2) var t_masks: texture_2d<f32>;
@group(0) @binding(3) var t_atlas: texture_2d<f32>;
@group(0) @binding(4) var s_linear: sampler;
@group(0) @binding(5) var t_shadow: texture_depth_2d_array;
@group(0) @binding(6) var s_shadow: sampler_comparison;
@group(0) @binding(7) var t_scene: texture_2d<f32>;
@group(0) @binding(8) var t_scene_depth: texture_depth_2d;
@group(0) @binding(9) var s_clamp: sampler;
// [alive] GroundDeformField: r height delta (m), g compaction, b wetness, a age (s)
@group(0) @binding(17) var<storage, read> b_deform: array<vec4f>; // [alive] 256x256 ground marks, then the player's veins (skin.wgsl)

const PI: f32 = 3.14159265;

// ---------------------------------------------------------------- noise
fn hash12(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
fn hash22(p: vec2f) -> vec2f {
    var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}
fn hash13(p: vec3f) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2f(1.0, 0.0));
    let c = hash12(i + vec2f(0.0, 1.0));
    let d = hash12(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn vnoise3(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash13(i);
    let n100 = hash13(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3f(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y), mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
fn fbm2(p: vec2f, oct: i32) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < oct; i++) {
        s += a * vnoise(q);
        q = mat2x2f(1.6, 1.2, -1.2, 1.6) * q;
        a *= 0.5;
    }
    return s;
}
fn fbm3(p: vec3f, oct: i32) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < oct; i++) {
        s += a * vnoise3(q);
        q = q * 2.03 + vec3f(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}
// Voronoi: x = distance to nearest feature, y = distance to edge, zw = cell id
fn voronoi(p: vec2f) -> vec4f {
    let n = floor(p);
    let f = fract(p);
    var md = 8.0;
    var mr = vec2f(0.0);
    var mg = vec2f(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let gg = vec2f(f32(i), f32(j));
            let o = hash22(n + gg) * 0.85 + 0.075;
            let r = gg + o - f;
            let d = dot(r, r);
            if (d < md) { md = d; mr = r; mg = gg; }
        }
    }
    var me = 8.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let gg = mg + vec2f(f32(i), f32(j));
            let o = hash22(n + gg) * 0.85 + 0.075;
            let r = gg + o - f;
            if (dot(mr - r, mr - r) > 0.00001) {
                me = min(me, dot(0.5 * (mr + r), normalize(r - mr)));
            }
        }
    }
    return vec4f(sqrt(md), me, n + mg);
}

// ---------------------------------------------------------------- terrain data
fn height_texel(i: vec2i) -> f32 {
    let dims = vec2i(textureDimensions(t_height));
    return bitcast<f32>(textureLoad(t_height, clamp(i, vec2i(0), dims - 1), 0).r);
}
fn cover_texel(i: vec2i) -> vec4f {
    let dims = vec2i(textureDimensions(t_height));
    let c = textureLoad(t_height, clamp(i, vec2i(0), dims - 1), 0).g;
    return vec4f(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u), f32((c >> 24u) & 15u) * 17.0) / 255.0;
}
// Ground cover (grassfield.rs): x grass density, y lawn..meadow, z dryness, w ferns. Bilinear.
fn grass_cover(xz: vec2f) -> vec4f {
    let f = (xz + g.extent.xy) / g.extent.z;
    let i = vec2i(floor(f));
    let t = fract(f);
    return mix(mix(cover_texel(i), cover_texel(i + vec2i(1, 0)), t.x), mix(cover_texel(i + vec2i(0, 1)), cover_texel(i + vec2i(1, 1)), t.x), t.y);
}
fn over_texel(i: vec2i) -> f32 {
    let dims = vec2i(textureDimensions(t_height));
    return bitcast<f32>(textureLoad(t_height, clamp(i, vec2i(0), dims - 1), 0).b);
}
// Metres over the inland water beside it.
fn over_water(xz: vec2f) -> f32 {
    let f = (xz + g.extent.xy) / g.extent.z;
    let i = vec2i(floor(f));
    let t = fract(f);
    return mix(mix(over_texel(i), over_texel(i + vec2i(1, 0)), t.x), mix(over_texel(i + vec2i(0, 1)), over_texel(i + vec2i(1, 1)), t.x), t.y);
}
fn terrain_h(xz: vec2f) -> f32 {
    let f = (xz + g.extent.xy) / g.extent.z;
    let dims = vec2f(textureDimensions(t_height));
    if (f.x < 0.0 || f.y < 0.0 || f.x > dims.x - 1.0 || f.y > dims.y - 1.0) {
        return -60.0;
    }
    let i = vec2i(floor(f));
    let t = fract(f);
    let a = height_texel(i);
    let b = height_texel(i + vec2i(1, 0));
    let c = height_texel(i + vec2i(0, 1));
    let d = height_texel(i + vec2i(1, 1));
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
fn terrain_n(xz: vec2f) -> vec3f {
    let e = 1.0;
    let dx = terrain_h(xz + vec2f(e, 0.0)) - terrain_h(xz - vec2f(e, 0.0));
    let dz = terrain_h(xz + vec2f(0.0, e)) - terrain_h(xz - vec2f(0.0, e));
    return normalize(vec3f(-dx, 2.0 * e, -dz));
}
fn masks_at(xz: vec2f) -> vec4f {
    let uv = (xz + g.extent.xy) / (2.0 * g.extent.xy);
    return textureSampleLevel(t_masks, s_clamp, uv, 0.0);
}

// ---------------------------------------------------------------- sky
// Physical sky, Perlin-Worley cumulus and height fog ported from the Hyper
// optics stack (foreplay-player hyper_shade.wgsl: atmosphere_sky,
// cloud_density, volumetric_height_fog), re-anchored to world space: the
// cloud layer is a spherical shell 1700 m above sea level so the visible
// clouds and their ground shadows come from the same density field.
fn sun_dir() -> vec3f { return normalize(g.sun_dir.xyz); }
fn sun_radiance() -> vec3f { return g.sun_color.rgb * g.sun_dir.w; }

fn hg(mu: f32, gg: f32) -> f32 {
    let g2 = gg * gg;
    let denom = max(1.0 + g2 - 2.0 * gg * mu, 0.0008);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

const CLOUD_BASE: f32 = 1700.0;
const EARTH_R: f32 = 6360000.0;
const SKY_HAZE: vec3f = vec3f(0.56, 0.70, 0.88);

// Warmth of the sun near the horizon (golden-hour tint); midday is near-white.
fn sun_warmth() -> vec3f {
    let el = clamp(sun_dir().y, -0.25, 1.0);
    let horizon_sun = smoothstep(-0.12, 0.38, el) * (1.0 - smoothstep(0.18, 0.72, el));
    return mix(vec3f(1.12, 0.94, 0.74), vec3f(1.48, 0.64, 0.26), horizon_sun);
}

// Clear-sky radiance (no clouds, no sun disk): Rayleigh zenith-to-horizon
// optical-depth ramp, warm horizon band toward the sun, Mie aureole.
fn sky_base(dir: vec3f) -> vec3f {
    let s = sun_dir();
    let key = g.sun_color.rgb;
    let y = max(dir.y, 0.0);
    let cos_t = dot(dir, s);
    let mu = max(cos_t, 0.0);
    let rayleigh_t = pow(1.0 - y, 5.0);
    let zenith = vec3f(0.075, 0.215, 0.60);
    let mid = vec3f(0.22, 0.45, 0.82);
    let horizon = SKY_HAZE;
    var c = mix(zenith, mid, smoothstep(0.72, 0.12, y));
    c = mix(c, horizon, rayleigh_t);
    // Rayleigh phase brightening toward / away from the sun
    c *= 0.92 + 0.16 * (0.75 + 0.75 * cos_t * cos_t);
    let warm = sun_warmth();
    c += warm * key * pow(mu, 3.2) * exp(-y * 7.5) * 0.30;
    // Mie forward scattering: broad lobe + tight corona
    c += (hg(cos_t, 0.74) * 0.11 + hg(cos_t, 0.94) * 0.018) * warm * key;
    if (dir.y < 0.0) {
        // below the horizon: hazy marine colour so grazing reflections stay grounded
        let ground = mix(horizon * 0.80, vec3f(0.20, 0.34, 0.50), smoothstep(0.0, -0.25, dir.y));
        c = mix(c, ground, smoothstep(0.0, -0.06, dir.y));
    }
    return alive_sky(c * 1.08, dir);
}

fn cloud_mottle(p: vec2f) -> f32 {
    return vnoise(p);
}
fn cloud_worley(p: vec2f) -> f32 {
    let n = floor(p);
    let f = fract(p);
    var d = 1.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let gg = vec2f(f32(i), f32(j));
            let r = gg + hash22(n + gg) - f;
            d = min(d, dot(r, r));
        }
    }
    return 1.0 - clamp(sqrt(d), 0.0, 1.0);
}
fn cloud_fbm(p0: vec2f, oct: i32) -> f32 {
    let rot = mat2x2f(0.8, -0.6, 0.6, 0.8);
    var p = p0;
    var sum = 0.0;
    var amp = 0.52;
    for (var i = 0; i < oct; i++) {
        sum += amp * cloud_mottle(p);
        p = rot * p * 2.07 + vec2f(11.3, 5.7);
        amp *= 0.5;
    }
    return sum;
}
// Perlin-Worley shape field: x = base shape, y = wispy erosion term.
fn cloud_shape(q: vec2f, oct: i32) -> vec2f {
    let base_fbm = cloud_fbm(q, oct);
    let cell = cloud_worley(q * 1.75 + vec2f(2.4, -1.8));
    var wisp = cloud_worley(q * 4.1 - vec2f(7.1, 3.3));
    if (oct >= 4) {
        // cauliflower billows on the edges of near clouds
        wisp = wisp * 0.65 + cloud_worley(q * 9.7 + vec2f(1.3, 5.9)) * 0.35;
    }
    return vec2f(clamp(mix(base_fbm, base_fbm * 0.68 + cell * 0.42, 0.58), 0.0, 1.0), wisp);
}
fn cloud_remap(sh: vec2f, threshold: f32) -> f32 {
    let raw = clamp((sh.x - threshold) / max(0.08, 1.0 - threshold), 0.0, 1.0);
    let eroded = clamp(raw - (1.0 - sh.y) * 0.3 * (1.0 - raw), 0.0, 1.0);
    return smoothstep(0.0, 0.55, eroded);
}
fn cloud_threshold(coverage: f32) -> f32 {
    return mix(0.64, 0.22, coverage);
}
// Perlin-Worley cumulus density at cloud-layer coordinate q (1 unit ~ 1.2 km).
fn cloud_density_q(q: vec2f, coverage: f32, oct: i32) -> f32 {
    return cloud_remap(cloud_shape(q, oct), cloud_threshold(coverage));
}
fn cloud_q(xz: vec2f) -> vec2f {
    let wind = vec2f(8.0, 3.0) * g.cam_pos.w;
    return (xz + wind) * 0.00085 + vec2f(3.7, 1.3);
}
fn cloud_cover() -> f32 {
    return clamp(g.params.z + g.atmo.z, 0.05, 0.96);
}
// Synoptic weather map (~9 km features, drifting with the wind): x = how
// cloudy this part of the sky is (cumulus fields vs clear gaps), y = how tall
// and large the cells grow there.
fn cloud_weather(xz: vec2f) -> vec2f {
    let w = (xz + vec2f(8.0, 3.0) * g.cam_pos.w) * 0.000105 + vec2f(1.7, 4.2);
    let a = fbm2(w, 3) / 0.875;
    let b = vnoise(w * 1.7 + vec2f(5.1, 2.3));
    return vec2f(a, b);
}
// Local coverage: the global cover modulated by the weather map.
fn cloud_cover_at(wm: vec2f) -> f32 {
    return clamp(cloud_cover() + (wm.x - 0.45) * 1.25, 0.0, 0.95);
}
// Broad cumulus cells (~2 km). Sizes still vary: where the weather map
// thins the cover only the peaks of the field poke through as small puffs,
// where it thickens they merge into big clouds. (A position-dependent scale
// here would shear the field into streaks.)
fn cloud_q_scaled(xz: vec2f, wm: vec2f) -> vec2f {
    return cloud_q(xz) * 0.64;
}
// Cirrus: thin wind-combed ice veils ~8 km up (2D, cheap).
const CIRRUS_ALT: f32 = 8200.0;
fn cirrus(ro: vec3f, dir: vec3f) -> vec4f {
    if (dir.y <= 0.0) { return vec4f(0.0); }
    let t = shell_t(ro, dir.y, CIRRUS_ALT);
    let p = (ro + dir * t).xz + vec2f(14.0, 4.0) * g.cam_pos.w;
    // combed along the upper wind: stretch the noise across it
    let a = 0.5;
    let rot = mat2x2f(cos(a), sin(a), -sin(a), cos(a));
    let q = rot * p * 0.00011;
    let streak = fbm2(vec2f(q.x * 0.6, q.y * 2.2) + vec2f(2.0, 9.0), 4) / 0.94;
    let veil = fbm2(q * 0.45 + vec2f(7.3, 1.1), 3) / 0.875;
    let fibre = vnoise(vec2f(q.x * 1.5, q.y * 7.0) + streak * 2.0);
    var d = smoothstep(0.58, 0.86, streak * 0.7 + veil * 0.45) * (0.7 + 0.3 * fibre);
    d *= smoothstep(0.45, 0.75, veil);
    // edge-on veils near the horizon thin out (and would alias into rays)
    let fade = exp(-t * 0.00002) * smoothstep(0.04, 0.3, dir.y);
    let alpha = clamp(d * 0.2 * fade, 0.0, 0.25);
    if (alpha < 0.002) { return vec4f(0.0); }
    let cos_t = dot(dir, sun_dir());
    let lit = g.sun_color.rgb * sun_warmth() * (1.1 + hg(cos_t, 0.8) * 0.8) + vec3f(0.35, 0.45, 0.6);
    let haze = smoothstep(0.25, 0.02, dir.y) * 0.6;
    let c = mix(lit, sky_base(dir), haze);
    return vec4f(c * alpha, alpha);
}

// Cumulus layer: returns rgb premultiplied + alpha.
fn clouds(ro: vec3f, dir: vec3f) -> vec4f {
    if (dir.y < 0.0) { return vec4f(0.0); }
    let h = CLOUD_BASE - ro.y;
    if (h <= 0.0) { return vec4f(0.0); }
    let y = dir.y;
    // distance to a spherical shell CLOUD_BASE above sea level (curves to the horizon)
    let t = sqrt(EARTH_R * EARTH_R * y * y + 2.0 * EARTH_R * h + h * h) - EARTH_R * y;
    let p = ro + dir * t;
    let wm = cloud_weather(p.xz);
    let q = cloud_q_scaled(p.xz, wm);
    let cov = cloud_cover_at(wm);
    // fewer octaves far away (they would only alias)
    let oct = select(4, 3, t > 25000.0);
    let dens = cloud_density_q(q, cov, oct);
    let fade = exp(-t * 0.000016);
    let alpha = clamp(dens * fade * 1.12, 0.0, 0.97);
    if (alpha < 0.002) { return vec4f(0.0); }
    let s = sun_dir();
    let cos_t = dot(dir, s);
    let mu = max(cos_t, 0.0);
    // directional self-shadowing: two optical-depth taps toward the sun
    let sun_step = s.xz / max(s.y, 0.28);
    let d1 = cloud_density_q(q + sun_step * 0.32, cov, 3);
    let d2 = cloud_density_q(q + sun_step * 0.82, cov, 3);
    let sun_od = d1 * 0.62 + d2 * 0.88;
    let beer = exp(-sun_od * 2.35);
    let powder = 1.0 - exp(-dens * 2.8) * 0.68;
    let phase = mix(hg(cos_t, 0.72) * 0.48, hg(cos_t, -0.22) * 0.32, 0.32);
    let silver = exp(-sun_od * 1.15) * pow(mu, 6.0) * 0.95;
    let key = g.sun_color.rgb * 1.85;
    let sun_lit = key * sun_warmth() * (beer * powder * (0.85 + phase * 1.65) + silver);
    let zenith = vec3f(0.075, 0.215, 0.60);
    let base_ambient = mix(SKY_HAZE * 0.58, zenith * 0.92 + vec3f(0.34, 0.45, 0.62) * vec3f(0.45, 0.54, 0.72), 0.55);
    let base_shade = base_ambient * mix(1.25, 0.62, clamp(dens * 0.85 + cov * 0.35, 0.0, 1.0));
    var col = base_shade + sun_lit;
    // distant clouds take on the horizon scatter (aerial depth)
    let dist_haze = clamp(smoothstep(0.28, 0.02, y) * 0.52 + (1.0 - exp(-t * 0.00003)) * 0.3, 0.0, 0.8);
    col = mix(col, sky_base(vec3f(dir.x, max(dir.y, 0.02), dir.z)), dist_haze);
    return vec4f(col * alpha, alpha);
}

fn shell_t(ro: vec3f, y: f32, alt: f32) -> f32 {
    let h = alt - ro.y;
    return sqrt(EARTH_R * EARTH_R * y * y + 2.0 * EARTH_R * h + h * h) - EARTH_R * y;
}

// Directly visible sky: the same cumulus field marched through a 750 m slab
// so the clouds get rounded, self-shadowed tops and darker flat bases (the
// 2D layer above stays for reflections and fog, where it is cheaper).
const CLOUD_TOP: f32 = 720.0;
fn clouds_volume(ro: vec3f, dir: vec3f, jitter: f32) -> vec4f {
    if (dir.y < 0.0 || ro.y > CLOUD_BASE) { return vec4f(0.0); }
    // looking steeply up, the slab march would extrude the 2D field into
    // streaks: blend to the flat-based layer there (bases seen from below)
    let steep = smoothstep(0.22, 0.42, dir.y);
    if (steep >= 1.0) { return clouds(ro, dir); }
    let vol = clouds_volume_march(ro, dir, jitter);
    if (steep <= 0.0) { return vol; }
    return mix(vol, clouds(ro, dir), steep);
}
fn clouds_volume_march(ro: vec3f, dir: vec3f, jitter: f32) -> vec4f {
    let y = dir.y;
    let t0 = shell_t(ro, y, CLOUD_BASE);
    if (t0 > 70000.0) { return clouds(ro, dir); }
    let pm = ro + dir * t0;
    let wm = cloud_weather(pm.xz);
    // towering cells reach higher: the slab top follows the weather map
    let top = CLOUD_TOP * mix(0.55, 1.45, wm.y * smoothstep(0.25, 0.75, wm.x));
    let t1 = shell_t(ro, y, CLOUD_BASE + top);
    let s = sun_dir();
    let cos_t = dot(dir, s);
    let mu = max(cos_t, 0.0);
    let cov = cloud_cover_at(wm);
    if (cov < 0.03) { return vec4f(0.0); }
    let thr0 = cloud_threshold(cov);
    let key = g.sun_color.rgb * 1.85 * sun_warmth();
    let phase = mix(hg(cos_t, 0.72) * 0.48, hg(cos_t, -0.22) * 0.32, 0.32);
    let zenith = vec3f(0.075, 0.215, 0.60);
    let amb_top = mix(SKY_HAZE * 0.7, zenith + vec3f(0.30, 0.36, 0.42), 0.55) * 1.2;
    let amb_base = SKY_HAZE * vec3f(0.42, 0.45, 0.52);
    let sun_step = s.xz / max(s.y, 0.28);
    let steps = 14;
    let dt = (t1 - t0) / f32(steps);
    var T = 1.0;
    var col = vec3f(0.0);
    let oct = select(4, 3, t0 > 25000.0);
    for (var k = 0; k < steps; k++) {
        let hf = (f32(k) + jitter) / f32(steps);
        let p = ro + dir * (t0 + dt * (f32(k) + jitter));
        // wind shear and a height-varying billow term, so the 2D shape field is
        // not extruded into vertical walls (which streak when seen side-on)
        let q = cloud_q_scaled(p.xz, wm) + sun_step * hf * 0.05 + vec2f(0.16, -0.09) * hf;
        var sh = cloud_shape(q, oct);
        sh.y = sh.y * (0.75 + 0.5 * vnoise3(vec3f(q * 6.5, hf * 3.2)));
        // the threshold rises with height: domed tops, slightly rounded base
        let thr = thr0 + 0.52 * pow(hf, 1.5) + 0.10 * pow(1.0 - hf, 6.0) + (vnoise3(vec3f(q * 2.3, hf * 1.7 + 4.0)) - 0.5) * 0.08;
        let dens = cloud_remap(sh, thr);
        if (dens <= 0.001) { continue; }
        // optical depth toward the sun through the rest of the cloud
        let sh2 = cloud_shape(q + sun_step * 0.22, 3);
        let od = cloud_remap(sh2, thr0 + 0.52 * pow(min(hf + 0.25, 1.0), 1.5)) * 1.4 + (1.0 - hf) * dens * 0.9;
        let beer = exp(-od * 2.2);
        let powder = 1.0 - exp(-dens * 3.0) * 0.6;
        let silver = exp(-od * 1.1) * pow(mu, 6.0) * 0.9;
        let lit = key * (beer * powder * (0.8 + phase * 1.6) + silver) + mix(amb_base, amb_top, hf);
        let sigma = dens * 0.0105;
        let a = 1.0 - exp(-sigma * min(dt, 1200.0));
        col += T * a * lit;
        T *= 1.0 - a;
        if (T < 0.02) { break; }
    }
    let fade = exp(-t0 * 0.000016);
    let alpha = (1.0 - T) * fade;
    if (alpha < 0.002) { return vec4f(0.0); }
    // distant clouds take on the horizon scatter
    let dist_haze = clamp(smoothstep(0.28, 0.02, y) * 0.45 + (1.0 - exp(-t0 * 0.00003)) * 0.3, 0.0, 0.8);
    let c = mix(col / max(1.0 - T, 1e-3), sky_base(vec3f(dir.x, max(dir.y, 0.02), dir.z)), dist_haze);
    return vec4f(c * alpha, alpha);
}

fn sky(dir: vec3f, with_sun: bool) -> vec3f {
    var c = sky_base(dir);
    if (with_sun) {
        let mu = dot(dir, sun_dir());
        // limb-darkened solar disk
        let disk = smoothstep(0.99995, 0.99999, mu);
        c += sun_radiance() * 900.0 * disk * (0.6 + 0.4 * smoothstep(0.99995, 1.0, mu));
    }
    var cl: vec4f;
    if (with_sun) {
        // interleaved-gradient jitter on the pixel this direction lands on, so
        // the slab march resolves to fine, even grain instead of slices
        let clip = g.view_proj * vec4f(g.cam_pos.xyz + dir * 1000.0, 1.0);
        let px = (clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5) * g.screen.xy;
        // (white-noise jitter: the march resolves to fine grain, never hatching)
        let jit = hash12(floor(px) + vec2f(fract(g.cam_pos.w * 7.13) * 97.0, 0.0));
        cl = clouds_volume(g.cam_pos.xyz, dir, jit);
    } else {
        cl = clouds(g.cam_pos.xyz, dir);
    }
    let ci = cirrus(g.cam_pos.xyz, dir);
    c = c * (1.0 - ci.a) + ci.rgb * alive_cloud_light();
    c = c * (1.0 - cl.a) + cl.rgb * alive_cloud_light();
    return c;
}

// Reflection sky (clouds included, no sun disk: the BRDF adds the sun).
fn sky_reflect(dir: vec3f) -> vec3f {
    return sky(vec3f(dir.x, max(dir.y, 0.02), dir.z), false);
}

// ---------------------------------------------------------------- fog
// Exact average density of an exponential height layer over the sight segment
// [y_a, y_b]; capped at 1 below base_y.
fn height_density_avg(y_a: f32, y_b: f32, base_y: f32, scale_h: f32) -> f32 {
    let low = min(y_a, y_b);
    let high = max(y_a, y_b);
    let span = high - low;
    if (span <= 0.01) {
        return exp(-max(low - base_y, 0.0) / scale_h);
    }
    let below = clamp(base_y - low, 0.0, span);
    let a = max(low - base_y, 0.0);
    let b = max(high - base_y, 0.0);
    let above_int = scale_h * (exp(-a / scale_h) - exp(-b / scale_h));
    return clamp((below + above_int) / span, 0.0, 1.0);
}

struct FogTerm {
    trans: f32,
    inscatter: vec3f,
}

// Two-band height fog: a low coastal/valley marine layer plus upper-air aerial
// perspective, Rayleigh sky inscatter and Mie forward-scattered sun haze.
fn fog_term(p: vec3f) -> FogTerm {
    let ro = g.cam_pos.xyz;
    let v = p - ro;
    let dist = length(v);
    let ray = v / max(dist, 1e-3);
    let s = sun_dir();
    let cos_t = dot(ray, s);
    let y0 = max(ro.y, 0.0);
    let y1 = max(p.y, 0.0);
    let valley_avg = height_density_avg(y0, y1, 3.0, 38.0);
    let aerial_avg = height_density_avg(y0, y1, 0.0, 1200.0);
    let tau_valley = dist * valley_avg * g.atmo.x;
    let tau_aerial = dist * aerial_avg * g.atmo.y;
    let tau = tau_valley + tau_aerial;
    var f: FogTerm;
    f.trans = exp(-tau);
    let rayleigh_phase = 0.75 + 0.25 * cos_t * cos_t;
    let horizon = sky_base(vec3f(ray.x, max(ray.y, 0.0) * 0.35 + 0.03, ray.z));
    let rayleigh_col = mix(SKY_HAZE * vec3f(0.92, 0.97, 1.05), horizon, 0.6) * mix(0.9, 1.08, rayleigh_phase);
    let mie_lobe = clamp(hg(cos_t, 0.66) * 0.42 + pow(max(cos_t, 0.0), 5.0) * 0.38, 0.0, 1.15);
    let valley_frac = clamp(tau_valley / max(tau, 1e-5), 0.0, 1.0);
    let mie_col = sun_radiance() * 0.17 * sun_warmth() * mie_lobe * (0.55 + 0.45 * valley_frac);
    f.inscatter = (rayleigh_col + mie_col) * (1.0 - f.trans);
    return f;
}

fn apply_fog(col: vec3f, p: vec3f) -> vec3f {
    let f = fog_term(p);
    return col * f.trans + f.inscatter * alive_fog_light();
}

// ---------------------------------------------------------------- shadows
// Two cascades in one depth array: layer 0 is the wide map fitted to the
// view's shadow area, layer 1 a tight map in front of the camera.
// Returns (lit fraction, coverage weight).
fn shadow_cascade(m: mat4x4f, layer: i32, p: vec3f, n: vec3f, texel: f32, bias: f32) -> vec2f {
    let pp = p + n * texel * 1.5 + sun_dir() * texel * 0.5;
    let s = m * vec4f(pp, 1.0);
    let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
    let e = max(abs(s.x), abs(s.y));
    if (e > 1.0 || s.z > 1.0 || s.z < 0.0) {
        return vec2f(1.0, 0.0);
    }
    let dims = vec2f(textureDimensions(t_shadow));
    let ts = 1.0 / dims;
    var sum = 0.0;
    let z = s.z - bias;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let o = vec2f(f32(i), f32(j)) * ts * 1.1;
            sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + o, layer, z);
        }
    }
    return vec2f(sum / 25.0, 1.0 - smoothstep(0.86, 0.98, e));
}

fn shadow_at(p: vec3f, n: vec3f) -> f32 {
    var near = vec2f(1.0, 0.0);
    if (g.cascade.w > 0.5) {
        near = shadow_cascade(g.shadow_near, 1, p, n, g.cascade.x, g.cascade.y);
        if (near.y >= 0.999) {
            return near.x;
        }
    }
    let wide = shadow_cascade(g.shadow_mat, 0, p, n, g.tunnel2.w, g.cascade.z);
    let w = select(1.0, wide.x, wide.y > 0.0);
    return mix(w, near.x, near.y);
}

fn cloud_shadow(p: vec3f) -> f32 {
    let s = sun_dir();
    let t = (CLOUD_BASE - p.y) / max(s.y, 0.05);
    let xz = (p + s * t).xz;
    let wm = cloud_weather(xz);
    let d = cloud_density_q(cloud_q_scaled(xz, wm), cloud_cover_at(wm), 3);
    return 1.0 - 0.6 * d;
}

// ---------------------------------------------------------------- BRDF
fn fresnel(cosv: f32, f0: vec3f) -> vec3f {
    return f0 + (1.0 - f0) * pow(1.0 - clamp(cosv, 0.0, 1.0), 5.0);
}
fn d_ggx(nh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
fn v_smith(nv: f32, nl: f32, a: f32) -> f32 {
    let k = a * 0.5;
    return 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
}

struct Surface {
    albedo: vec3f,
    n: vec3f,
    rough: f32,
    metal: f32,
    ao: f32,
    transl: f32,
    emissive: vec3f,
    spec: f32,
}

// In-scatter colour of the open water along `rd` at `depth`: deep blue below
// and sideways, bright cyan toward the sunlit surface.
fn sea_inscatter(rd: vec3f, depth: f32) -> vec3f {
    let up = smoothstep(-0.35, 0.7, rd.y);
    let deep = vec3f(0.008, 0.085, 0.20);
    let bright = vec3f(0.09, 0.48, 0.76);
    let mu = dot(rd, sun_dir());
    return mix(deep, bright, up) * (0.85 + 0.6 * hg(mu, 0.55)) * exp(-0.03 * depth) * sun_radiance().g / 5.0;
}

// 0..1: how far inside the glass tunnel tube or a dome a point is.
fn interior_at(p: vec3f) -> f32 {
    let q = p.xz - g.tunnel.xy;
    let t = atan2(q.y / g.tunnel.w, q.x / g.tunnel.z);
    let e = vec2f(g.tunnel.z * cos(t), g.tunnel.w * sin(t));
    let d = length(vec2f(length(q - e), p.y - g.tunnel2.x));
    var k = 1.0 - smoothstep(g.tunnel2.y - 0.2, g.tunnel2.y + 0.6, d);
    k = max(k, 1.0 - smoothstep(g.tunnel2.z - 0.3, g.tunnel2.z + 0.8, length(p - g.dome0.xyz)));
    k = max(k, 1.0 - smoothstep(g.tunnel2.z - 0.3, g.tunnel2.z + 0.8, length(p - g.dome1.xyz)));
    return k * step(p.y, 0.0);
}

fn shade(s_in: Surface, p: vec3f, v: vec3f, shadow: f32) -> vec3f {
    let s = alive_surface(s_in, p);
    let l = sun_dir();
    let n = s.n;
    let nl = dot(n, l);
    let nv = max(dot(n, v), 1e-3);
    let h = normalize(l + v);
    let nh = max(dot(n, h), 0.0);
    let a = max(s.rough * s.rough, 0.002);
    let f0 = mix(vec3f(0.04 * s.spec), s.albedo, s.metal);
    let F = fresnel(dot(h, v), f0);
    let sunc = sun_radiance() * shadow;
    var col = vec3f(0.0);
    if (nl > 0.0) {
        let spec = d_ggx(nh, a) * v_smith(nv, nl, a) * F;
        col += (s.albedo * (1.0 - s.metal) * (1.0 - F) / PI + spec) * sunc * nl;
    }
    // translucency (leaves, fabric, thin wood)
    if (s.transl > 0.0) {
        let back = pow(clamp(dot(-v, l), 0.0, 1.0), 3.0) * 0.6 + 0.25 * clamp(-nl, 0.0, 1.0);
        col += s.albedo * s.transl * sunc * back * vec3f(1.0, 1.05, 0.7) / PI;
    }
    // ambient: sky dome + ground bounce, AO
    let sky_up = vec3f(0.34, 0.45, 0.62) * 1.05;
    let ground = vec3f(0.22, 0.20, 0.15) * 0.55;
    let amb = mix(ground, sky_up, n.y * 0.5 + 0.5) * alive_ambient();
    // sun-side bounce light
    let bounce = sun_radiance() * 0.018 * clamp(dot(n, normalize(vec3f(-l.x, 0.2, -l.z))) * 0.5 + 0.5, 0.0, 1.0);
    col += s.albedo * (1.0 - s.metal) * (amb + bounce) * s.ao;
    let r = reflect(-v, n);
    let Fv = fresnel(nv, f0);
    var env = sky_reflect(r) * mix(1.0, 0.35, s.rough);
    let way = p.y < 1.0 && way_in(p);
    if (p.y < -0.3 && !way) {
        env = SEA_SCATTER * (sun_radiance() * 0.2 + vec3f(1.2)) * (0.7 + 0.6 * max(r.y, 0.0));
    }
    col += env * Fv * s.ao * (1.0 - s.rough * 0.85) * mix(1.0, smoothstep(-0.2, 0.3, r.y), 0.6);
    // interior of the glass tunnel / domes: LED strip fill plus the bright
    // blue-green water world seen through the glass, reflected in polished metal
    let inside = interior_at(p);
    if (way) {
        // the lamps along the passage's vault
        let lamp = vec3f(1.0, 0.86, 0.66) * (0.55 + 0.45 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
        col += s.albedo * (1.0 - s.metal * 0.6) * lamp * s.ao * smoothstep(1.0, -1.5, p.y);
    } else if (inside > 0.0) {
        let led = vec3f(0.55, 0.72, 0.80) * (0.55 + 0.45 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
        col += s.albedo * (1.0 - s.metal * 0.6) * led * s.ao * inside * 1.4;
        let wenv = vec3f(0.10, 0.42, 0.50) * (0.8 + 1.4 * smoothstep(-0.2, 0.8, r.y)) + vec3f(1.2, 1.4, 1.4) * pow(max(r.y, 0.0), 24.0);
        col += wenv * mix(Fv, f0 + 0.15, s.metal) * (1.0 - s.rough * 0.7) * s.ao * inside * 1.8;
    }
    col += alive_lamps(s, p, v);
    col += s.emissive;
    return col;
}

fn luminance(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// Underwater caustics (Dave Hoskins style), returns 0..~2
fn caustic(p: vec2f, t: f32) -> f32 {
    let TAU = 6.28318;
    let pp = (p * 0.45) % vec2f(TAU) - 250.0;
    var i = pp;
    var c = 1.0;
    let inten = 0.005;
    for (var n = 0; n < 4; n++) {
        let tt = t * 0.6 * (1.0 - (3.5 / f32(n + 1)));
        i = pp + vec2f(cos(tt - i.x) + sin(tt + i.y), sin(tt - i.y) + cos(tt + i.x));
        c += 1.0 / length(vec2f(pp.x / (sin(i.x + tt) / inten), pp.y / (cos(i.y + tt) / inten)));
    }
    c /= 4.0;
    c = 1.17 - pow(c, 1.4);
    return pow(abs(c), 8.0);
}

// Water absorption (per metre) for the sea.
const SEA_SIGMA: vec3f = vec3f(0.42, 0.075, 0.048);
const SEA_SCATTER: vec3f = vec3f(0.0, 0.11, 0.13);

fn linear_depth(d: f32) -> f32 {
    // reverse-Z infinite projection: d = near / z
    return g.params.x / max(d, 1e-7);
}

fn world_from_screen(uv: vec2f, d: f32) -> vec3f {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = g.inv_view_proj * ndc;
    return w.xyz / w.w;
}

// ============================================================================
// [alive] time of day, weather, wet surfaces, night lights, ground marks.
// Parameters only (Globals.alive*): the sky, cloud and sea code above calls
// these through one-line hooks and stays as it is.
// ============================================================================

fn alive_night() -> f32 { return g.alive0.x; }
fn alive_ambient() -> f32 { return g.alive0.z + g.alive0.w * 1.6; }
fn alive_cloud_light() -> vec3f { return g.alive2.rgb * (g.alive5.x + g.alive0.w * 2.5); }
fn alive_fog_light() -> vec3f { return g.alive2.rgb * (g.alive0.y + g.alive0.w * 1.2); }

// Star field on the direction sphere: sparse hashed points, twinkling.
fn alive_stars(dir: vec3f) -> vec3f {
    if (dir.y <= 0.0 || g.alive5.w <= 0.001) {
        return vec3f(0.0);
    }
    let k = 220.0;
    let q = dir * k;
    let cell = floor(q);
    let h = hash13(cell);
    if (h < 0.985) {
        return vec3f(0.0);
    }
    let jit = vec3f(hash13(cell + 7.1), hash13(cell + 13.7), hash13(cell + 29.3));
    let d = length(q - (cell + 0.2 + jit * 0.6));
    let core = exp(-d * d * 28.0);
    let mag = pow((h - 0.985) / 0.015, 3.0);
    let tw = 0.75 + 0.25 * sin(g.cam_pos.w * (3.0 + 9.0 * jit.x) + jit.y * 40.0);
    let tint = mix(vec3f(0.75, 0.82, 1.0), vec3f(1.0, 0.88, 0.72), jit.z);
    // milky band
    let band = exp(-pow(dot(dir, normalize(vec3f(0.35, 0.25, -0.9))) / 0.22, 2.0));
    return tint * core * mag * tw * 0.9 * smoothstep(0.0, 0.25, dir.y) * g.alive5.w + vec3f(0.006, 0.007, 0.010) * band * g.alive5.w;
}

// Night / overcast / storm sky from the clear-sky radiance: scale, tint,
// stars and the moon.
fn alive_sky(c: vec3f, dir: vec3f) -> vec3f {
    var o = c * g.alive2.rgb * (g.alive0.y + g.alive0.w * 1.5);
    let n = g.alive0.x;
    if (n > 0.0) {
        // deep blue night air glow
        o += vec3f(0.0016, 0.0026, 0.0060) * n * (0.4 + 0.6 * smoothstep(0.5, 0.0, max(dir.y, 0.0)));
        o += alive_stars(dir);
        let m = g.alive1.xyz;
        let mu = dot(dir, m);
        if (m.y > -0.05) {
            let disk = smoothstep(0.99985, 0.99992, mu);
            let halo = pow(max(mu, 0.0), 180.0) * 0.012 + pow(max(mu, 0.0), 12.0) * 0.002;
            o += (vec3f(0.95, 0.97, 1.0) * disk * 1.8 + vec3f(0.6, 0.7, 0.9) * halo) * n;
        }
    }
    return o;
}

// Rain ripples: expanding rings in a jittered grid, returns a normal tilt (xz).
fn alive_ripples(xz: vec2f, t: f32) -> vec2f {
    var tilt = vec2f(0.0);
    let q = xz * 2.2;
    let base = floor(q);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let cell = base + vec2f(f32(i), f32(j));
            let h = hash22(cell);
            let ph = fract(t * (0.9 + h.x * 0.6) + h.y);
            let c = cell + 0.15 + h * 0.7;
            let d = q - c;
            let r = length(d);
            let ring = ph * 0.9;
            let w = (r - ring) * 26.0;
            let amp = (1.0 - ph) * (1.0 - ph) * exp(-w * w * 0.25) * step(r, 1.2);
            tilt += d / max(r, 1e-3) * sin(w) * amp;
        }
    }
    return tilt;
}

// [alive] bilinear fetch from the ground-mark cells (uv 0..1 over the field)
fn alive_deform_cell(i: i32, j: i32) -> vec4f {
    let c = vec2i(clamp(i, 0, 255), clamp(j, 0, 255));
    return b_deform[u32(c.y * 256 + c.x)];
}
fn alive_deform(uv: vec2f) -> vec4f {
    let q = uv * 256.0 - 0.5;
    let f = fract(q);
    let i = vec2i(floor(q));
    let a = mix(alive_deform_cell(i.x, i.y), alive_deform_cell(i.x + 1, i.y), f.x);
    let b = mix(alive_deform_cell(i.x, i.y + 1), alive_deform_cell(i.x + 1, i.y + 1), f.x);
    return mix(a, b, f.y);
}

// Wet surfaces (porous darkening, gloss, puddles with ripples on roads and
// paving) and ground marks (footprints, tyre ruts, skid marks).
fn alive_surface(s_in: Surface, p: vec3f) -> Surface {
    var s = s_in;
    let up = s.n.y;
    // ---- ground marks near the ground
    let duv = (p.xz - g.alive4.xy) * g.alive4.zw;
    if (g.alive4.z > 0.0 && all(duv > vec2f(0.0)) && all(duv < vec2f(1.0)) && up > 0.5) {
        let ground = max(terrain_h(p.xz), -50.0);
        if (abs(p.y - ground) < 0.6 && length(p - g.cam_pos.xyz) < 30.0) {
            let d = alive_deform(duv);
            let tx = 1.0 / 256.0;
            let hx = alive_deform(duv + vec2f(tx, 0.0)).r - alive_deform(duv - vec2f(tx, 0.0)).r;
            let hz = alive_deform(duv + vec2f(0.0, tx)).r - alive_deform(duv - vec2f(0.0, tx)).r;
            let cell = 1.0 / (256.0 * g.alive4.z);
            let slope = vec2f(hx, hz) / (2.0 * cell);
            s.n = normalize(s.n + vec3f(-slope.x, 0.0, -slope.y) * 1.6);
            let dent = smoothstep(0.0, 0.018, -d.r);
            let berm = smoothstep(0.0, 0.012, d.r);
            let fresh = exp(-d.a / 120.0);
            // pressed sand / mud is darker and smoother; rubber on asphalt is near-black
            let comp = clamp(d.g, 0.0, 1.0) * fresh;
            s.albedo *= mix(1.0, 0.62, dent * 0.85) * mix(1.0, 0.55, comp * (1.0 - dent) * 0.7) * (1.0 + berm * 0.12);
            s.rough = mix(s.rough, s.rough * 0.8, dent);
            s.ao *= 1.0 - dent * 0.25;
        }
    }
    // ---- rain
    let wet = g.alive1.w;
    if (wet <= 0.001 || p.y < -0.2 || interior_at(p) > 0.5) {
        return s;
    }
    let sky_facing = smoothstep(-0.1, 0.8, up);
    let w = wet * mix(0.35, 1.0, sky_facing) * (1.0 - s.metal * 0.5);
    // porous darkening (water fills the pores), more gloss
    s.albedo *= mix(1.0, 0.55, w * (1.0 - s.metal));
    s.rough = mix(s.rough, max(s.rough * 0.32, 0.06), w);
    s.spec = max(s.spec, mix(s.spec, 1.0, w));
    // standing water on flat roads, paving and sand flats: mirror-smooth puddles with ripples
    let pud = g.alive2.w;
    if (pud > 0.01 && up > 0.92) {
        let m = masks_at(p.xz);
        let hard = clamp(max(m.x, m.y) + 0.35, 0.0, 1.0);
        let n0 = fbm2(p.xz * 0.35, 3) * 0.7 + vnoise(p.xz * 2.1) * 0.3;
        let cover = smoothstep(1.0 - pud * 0.75 * hard, 1.0 - pud * 0.75 * hard + 0.08, n0);
        if (cover > 0.0) {
            s.albedo *= mix(1.0, 0.45, cover);
            s.rough = mix(s.rough, 0.02, cover);
            s.spec = mix(s.spec, 1.25, cover);
            var nn = mix(s.n, vec3f(0.0, 1.0, 0.0), cover);
            if (g.alive3.z > 0.01) {
                let rt = alive_ripples(p.xz, g.cam_pos.w) * 0.35 * g.alive3.z;
                nn = nn + vec3f(rt.x, 0.0, rt.y) * cover;
            }
            s.n = normalize(nn);
        }
    }
    return s;
}

// Street lamps and lanterns at night: warm inverse-square pools with a
// smooth range cut, GGX highlights (wet roads streak them).
fn alive_lamps(s: Surface, p: vec3f, v: vec3f) -> vec3f {
    let count = i32(g.alive3.w);
    if (count <= 0) {
        return vec3f(0.0);
    }
    var acc = vec3f(0.0);
    let warm = vec3f(1.0, 0.62, 0.30);
    let a = max(s.rough * s.rough, 0.01);
    let f0 = mix(vec3f(0.04 * s.spec), s.albedo, s.metal);
    let nv = max(dot(s.n, v), 1e-3);
    for (var i = 0; i < count; i++) {
        let lp = g.lamps[i];
        let d = lp.xyz - p;
        let d2 = dot(d, d);
        if (d2 > 400.0) {
            continue;
        }
        let l = d / sqrt(max(d2, 1e-4));
        let nl = dot(s.n, l);
        let range = 1.0 - smoothstep(0.0, 400.0, d2);
        let e = lp.w * 9.0 / (d2 + 0.6) * range * range;
        if (nl > 0.0) {
            let h = normalize(l + v);
            let nh = max(dot(s.n, h), 0.0);
            let F = fresnel(dot(h, v), f0);
            let spec = d_ggx(nh, a) * v_smith(nv, nl, a) * F;
            acc += (s.albedo * (1.0 - s.metal) / PI + spec) * warm * e * nl;
        }
        // a touch of wrap so lanterns light the ground under them softly
        acc += s.albedo * warm * e * 0.03 * s.ao;
    }
    return acc;
}

// Lit windows at night: a warm, uneven fraction of panes.
fn alive_window_glow(p: vec3f) -> vec3f {
    let n = g.alive5.y;
    if (n <= 0.0) {
        return vec3f(0.0);
    }
    let cell = floor(p / vec3f(1.6, 1.4, 1.6));
    let h = hash13(cell);
    let lit = step(0.42, h);
    let tone = mix(vec3f(1.0, 0.66, 0.34), vec3f(1.0, 0.85, 0.62), hash13(cell + 3.3));
    // warm interior light behind curtains: varied, never brighter than a
    // lamp-lit room seen from the street (night exposure is raised)
    let curtain = 0.55 + 0.45 * vnoise(p.xy * 3.1 + p.zy * 2.3);
    return tone * lit * (0.12 + 0.28 * hash13(cell + 9.1)) * curtain * n;
}
