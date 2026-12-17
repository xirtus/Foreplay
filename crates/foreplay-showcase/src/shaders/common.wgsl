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
    dome0: vec4f,
    dome1: vec4f,
    extent: vec4f,      // EXT_X, EXT_Z, CELL, nx
    grade: vec4f,       // x saturation, y contrast, z warmth, w vignette
}

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var t_height: texture_2d<f32>;
@group(0) @binding(2) var t_masks: texture_2d<f32>;
@group(0) @binding(3) var t_atlas: texture_2d<f32>;
@group(0) @binding(4) var s_linear: sampler;
@group(0) @binding(5) var t_shadow: texture_depth_2d;
@group(0) @binding(6) var s_shadow: sampler_comparison;
@group(0) @binding(7) var t_scene: texture_2d<f32>;
@group(0) @binding(8) var t_scene_depth: texture_depth_2d;
@group(0) @binding(9) var s_clamp: sampler;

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
    return textureLoad(t_height, clamp(i, vec2i(0), dims - 1), 0).r;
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
fn sun_dir() -> vec3f { return normalize(g.sun_dir.xyz); }
fn sun_radiance() -> vec3f { return g.sun_color.rgb * g.sun_dir.w; }

fn hg(mu: f32, gg: f32) -> f32 {
    let g2 = gg * gg;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * gg * mu, 1.5));
}

// Clear-sky radiance (no clouds, no sun disk).
fn sky_base(dir: vec3f) -> vec3f {
    let s = sun_dir();
    let y = max(dir.y, 0.0);
    let mu = dot(dir, s);
    let zenith = vec3f(0.04, 0.15, 0.60);
    let horizon = vec3f(0.36, 0.56, 0.86);
    var c = mix(horizon, zenith, pow(y, 0.42));
    // Rayleigh brightening around the sun + Mie halo
    c *= 1.0 + 0.35 * mu * mu;
    c += vec3f(1.0, 0.86, 0.66) * (0.65 * hg(mu, 0.76) + 0.08) * (1.0 - 0.6 * y);
    // warm low horizon band
    c += vec3f(0.30, 0.22, 0.12) * pow(1.0 - y, 8.0) * 0.6;
    if (dir.y < 0.0) {
        // below horizon: hazy sea-level colour
        c = mix(c, vec3f(0.20, 0.36, 0.55), smoothstep(0.0, -0.15, dir.y));
    }
    return c * 1.15;
}

// Cumulus layer: returns rgb premultiplied + alpha.
fn clouds(ro: vec3f, dir: vec3f) -> vec4f {
    if (dir.y < 0.01) { return vec4f(0.0); }
    let h = 1700.0;
    let t = (h - ro.y) / dir.y;
    if (t < 0.0) { return vec4f(0.0); }
    let p = ro + dir * t;
    let wind = vec2f(8.0, 3.0) * g.cam_pos.w;
    let uv = (p.xz + wind) * 0.00045;
    var d = fbm2(uv, 6);
    d += 0.25 * fbm2(uv * 3.1 + 7.0, 4) - 0.12;
    let cov = g.params.z;
    let dens = smoothstep(1.0 - cov, 1.0 - cov + 0.28, d);
    // lighting: sample toward the sun for self shadowing
    let uv2 = uv + sun_dir().xz * 0.03;
    let d2 = fbm2(uv2, 5) + 0.25 * fbm2(uv2 * 3.1 + 7.0, 3) - 0.12;
    let shade = clamp(1.0 - (d2 - d) * 3.5 - dens * 0.45, 0.25, 1.15);
    let s = sun_dir();
    let mu = dot(dir, s);
    let lit = sun_radiance() * 0.12 * shade * (0.8 + 1.2 * hg(mu, 0.6)) + vec3f(0.42, 0.50, 0.62) * 0.9;
    let fade = smoothstep(0.01, 0.12, dir.y) * exp(-t * 0.000012);
    let a = dens * fade;
    return vec4f(lit * a, a);
}

fn sky(dir: vec3f, with_sun: bool) -> vec3f {
    var c = sky_base(dir);
    if (with_sun) {
        let mu = dot(dir, sun_dir());
        c += sun_radiance() * 900.0 * smoothstep(0.99995, 0.99999, mu);
    }
    let cl = clouds(g.cam_pos.xyz, dir);
    c = c * (1.0 - cl.a) + cl.rgb;
    return c;
}

// Cheap reflection sky (no clouds raymarch detail, but clouds included).
fn sky_reflect(dir: vec3f) -> vec3f {
    return sky(vec3f(dir.x, max(dir.y, 0.02), dir.z), false);
}

// ---------------------------------------------------------------- fog
fn apply_fog(col: vec3f, p: vec3f) -> vec3f {
    let v = p - g.cam_pos.xyz;
    let d = length(v);
    let dir = v / max(d, 1e-3);
    // exponential height fog integrated along the ray
    let dens = g.params.y;
    let falloff = 1.0 / 450.0;
    let h0 = max(g.cam_pos.y, 0.0);
    let dy = dir.y * d;
    var od: f32;
    if (abs(dy) > 0.01) {
        od = dens * exp(-h0 * falloff) * (1.0 - exp(-dy * falloff)) / (dy * falloff) * d;
    } else {
        od = dens * exp(-h0 * falloff) * d;
    }
    let fog = 1.0 - exp(-od);
    let mu = dot(dir, sun_dir());
    let inscat = sky_base(vec3f(dir.x, max(dir.y, 0.0) * 0.4 + 0.02, dir.z)) * 0.95 + sun_radiance() * 0.06 * hg(mu, 0.7);
    return mix(col, inscat, fog);
}

// ---------------------------------------------------------------- shadows
fn shadow_at(p: vec3f, n: vec3f) -> f32 {
    let texel = g.tunnel2.w;
    let pp = p + n * texel * 1.5 + sun_dir() * texel * 0.5;
    let s = g.shadow_mat * vec4f(pp, 1.0);
    let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || s.z > 1.0) {
        return 1.0;
    }
    let dims = vec2f(textureDimensions(t_shadow));
    let ts = 1.0 / dims;
    var sum = 0.0;
    let z = s.z - 0.0004;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let o = vec2f(f32(i), f32(j)) * ts * 1.1;
            sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + o, z);
        }
    }
    return sum / 25.0;
}

fn cloud_shadow(p: vec3f) -> f32 {
    let s = sun_dir();
    let t = (1700.0 - p.y) / max(s.y, 0.05);
    let q = p + s * t;
    let wind = vec2f(8.0, 3.0) * g.cam_pos.w;
    let uv = (q.xz + wind) * 0.00045;
    let d = fbm2(uv, 4) + 0.25 * fbm2(uv * 3.1 + 7.0, 2) - 0.12;
    let cov = g.params.z;
    return 1.0 - 0.55 * smoothstep(1.0 - cov, 1.0 - cov + 0.3, d);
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

fn shade(s: Surface, p: vec3f, v: vec3f, shadow: f32) -> vec3f {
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
    let amb = mix(ground, sky_up, n.y * 0.5 + 0.5);
    // sun-side bounce light
    let bounce = sun_radiance() * 0.018 * clamp(dot(n, normalize(vec3f(-l.x, 0.2, -l.z))) * 0.5 + 0.5, 0.0, 1.0);
    col += s.albedo * (1.0 - s.metal) * (amb + bounce) * s.ao;
    let r = reflect(-v, n);
    let Fv = fresnel(nv, f0);
    var env = sky_reflect(r) * mix(1.0, 0.35, s.rough);
    if (p.y < -0.3) {
        env = SEA_SCATTER * (sun_radiance() * 0.2 + vec3f(1.2)) * (0.7 + 0.6 * max(r.y, 0.0));
    }
    col += env * Fv * s.ao * (1.0 - s.rough * 0.85) * mix(1.0, smoothstep(-0.2, 0.3, r.y), 0.6);
    // interior of the glass tunnel / domes: LED strip fill plus the bright
    // blue-green water world seen through the glass, reflected in polished metal
    let inside = interior_at(p);
    if (inside > 0.0) {
        let led = vec3f(0.55, 0.72, 0.80) * (0.55 + 0.45 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
        col += s.albedo * (1.0 - s.metal * 0.6) * led * s.ao * inside * 1.4;
        let wenv = vec3f(0.10, 0.42, 0.50) * (0.8 + 1.4 * smoothstep(-0.2, 0.8, r.y)) + vec3f(1.2, 1.4, 1.4) * pow(max(r.y, 0.0), 24.0);
        col += wenv * mix(Fv, f0 + 0.15, s.metal) * (1.0 - s.rough * 0.7) * s.ao * inside * 1.8;
    }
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
