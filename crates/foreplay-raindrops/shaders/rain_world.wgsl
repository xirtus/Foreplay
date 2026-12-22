// SPDX-License-Identifier: MPL-2.0
//
// World rain: raindrops for any level, drawn over its finished frame.
//
// One full-screen pass reads the level's opaque colour and depth and adds
//   * falling drops near the camera (analytic spheres, shutter streaks,
//     an inverted refracted image of the scene),
//   * splashes on whatever the drops hit (crater, crown sheet, beaded
//     fingers, Worthington jet on deep water, spray droplets), and
//   * capillary ripple rings on water (from a top-down water height map).
// Every impact is a pure function of (cell, time slot, seed): nothing is
// simulated, so slow motion and scrubbing are exact. The splash phases follow
// crates/foreplay-raindrops/src/physics.rs.

struct RainFrame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,      // xyz, time (s)
    params: vec4<f32>,   // rain mm/h, slow-motion factor, shutter (s), debug bits
    wind: vec4<f32>,     // m/s xyz, splash distance (m)
    res: vec4<f32>,      // w, h, 1/w, 1/h
    sun: vec4<f32>,      // direction to sun xyz, strength
    sky_h: vec4<f32>,    // horizon colour (display space), exposure
    sky_z: vec4<f32>,    // zenith colour, ripple distance (m)
    water: vec4<f32>,    // map origin x, z, size (m), enabled (1/0)
    wet_a: vec4<f32>,    // wetness map origin x, z, cell (m), enabled
    wet_b: vec4<f32>,    // leaf film (m), bark saturation, nx, nz
    mats: array<vec4<f32>, 8>, // per material: dark_k, dark_full, sheen, pools
};

@group(0) @binding(0) var<uniform> rf: RainFrame;
@group(0) @binding(1) var scene_col: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var water_map: texture_2d<f32>;
@group(0) @binding(4) var lin: sampler;
// foreplay-wetness map: saturation, film (m), ground height (m), material index.
@group(0) @binding(5) var wet_map: texture_2d<f32>;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const G: f32 = 9.81;
const IOR: f32 = 1.333;
const BIG: f32 = 1.0e9;
const CELL: f32 = 0.08;        // impact grid (m)
const SLOT: f32 = 0.05;        // impact time slot (s)
const COL: f32 = 0.13;         // falling-drop column spacing (m)

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> VsOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: VsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

// ------------------------------------------------------------------ hashing
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn h1(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }
fn hcell(ix: i32, iz: i32, k: i32) -> u32 {
    return pcg(u32(ix) * 73856093u ^ pcg(u32(iz) * 19349663u ^ pcg(u32(k) * 83492791u)));
}

// ------------------------------------------------------------------ camera
fn world_at(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = rf.inv_view_proj * ndc;
    return w.xyz / w.w;
}
fn to_uv(p: vec3<f32>) -> vec3<f32> {
    let c = rf.view_proj * vec4<f32>(p, 1.0);
    let n = c.xyz / c.w;
    return vec3<f32>(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, c.w);
}
fn scene_at(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(scene_col, lin, clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;
}
fn sky(d: vec3<f32>) -> vec3<f32> {
    let up = clamp(d.y, 0.0, 1.0);
    var c = mix(rf.sky_h.rgb, rf.sky_z.rgb, sqrt(up));
    // Below the horizon the overcast reflects off dark wet ground.
    c = mix(rf.sky_h.rgb * 0.35, c, smoothstep(-0.15, 0.05, d.y));
    let s = max(dot(d, rf.sun.xyz), 0.0);
    return c + vec3<f32>(1.0, 0.96, 0.9) * rf.sun.w * (pow(s, 900.0) * 6.0 + pow(s, 40.0) * 0.08);
}
fn fresnel(c: f32) -> f32 {
    let r0 = 0.02;
    return r0 + (1.0 - r0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0);
}

// ------------------------------------------------------------------ physics
fn terminal_speed(d: f32) -> f32 {
    let mm = d * 1000.0;
    return max(9.65 - 10.3 * exp(-0.6 * mm), 0.3);
}
// Marshall-Palmer drop diameter (m) for rain rate R (mm/h).
fn mp_diameter(u: f32, r: f32) -> f32 {
    let lam = 4.1 * pow(max(r, 0.5), -0.21);          // 1/mm
    let mm = clamp(-log(max(1.0 - u * 0.985, 1e-4)) / lam + 0.35, 0.5, 5.0);
    return mm * 0.001;
}

struct Imp {
    p: vec3<f32>,     // impact point
    tau: f32,         // seconds since contact
    d: f32,           // drop diameter
    u: f32,           // impact speed
    cd: f32,          // crater depth
    ct: f32,          // crater time
    chh: f32,         // crown height
    cht: f32,         // crown time
    nf: f32,          // finger count
    jh: f32,          // jet height
    jt: f32,          // jet time
    ra: f32,          // ripple amplitude
    seed: u32,
    deep: bool,
};

fn make_imp(p: vec3<f32>, tau: f32, d: f32, seed: u32, deep: bool) -> Imp {
    var m: Imp;
    m.p = p;
    m.tau = tau;
    m.d = d;
    m.seed = seed;
    m.deep = deep;
    let u = terminal_speed(d);
    m.u = u;
    let we = 1000.0 * u * u * d / 0.072;
    let oh = 0.001 / sqrt(1000.0 * 0.072 * d);
    let k = we * pow(oh, -0.4);
    let fr = u * u / (G * d);
    m.cd = min(0.42 * d * pow(fr, 0.25), 3.2 * d);
    m.ct = 0.75 * sqrt(m.cd / G);
    let splashing = k > 2100.0;
    let cs = select(0.35 * clamp(k / 2100.0, 0.0, 1.0), 1.0, splashing);
    m.chh = min(0.58 * d * pow(we, 0.25) * cs, 3.0 * d);
    m.cht = 0.36 * m.ct;
    m.nf = select(0.0, clamp(round(0.5 * sqrt(we)), 10.0, 24.0), splashing);
    m.jh = select(0.6 * m.cd, 2.1 * m.cd, we > 60.0);
    m.jt = 2.9 * m.ct;
    m.ra = 0.12 * m.cd;
    if (!deep) {
        // A thin film over a solid: the floor stops the cavity, more spray.
        m.cd = min(m.cd, 0.4 * d);
        m.jh = 0.0;
        m.chh = min(m.chh, 1.6 * d);
    }
    return m;
}

// Crater radius (m) and depth at tau.
fn crater(m: Imp) -> vec2<f32> {
    let tau = m.tau;
    let open = clamp(tau / m.ct, 0.0, 1.0);
    let r = (0.5 * m.d + 1.1 * m.cd * pow(sin(0.5 * PI * open), 0.7)) ;
    let close = clamp((tau - m.ct) / (1.1 * m.ct), 0.0, 1.0);
    let dep = m.cd * sin(0.5 * PI * open) * (1.0 - close * close * (3.0 - 2.0 * close));
    return vec2<f32>(r, dep);
}

struct Crown {
    rb: f32,
    h: f32,
    flare: f32,
    th: f32,
    rim: f32,
    phase: f32,
};
fn crown(m: Imp) -> Crown {
    var c: Crown;
    let tp = m.cht;
    let cr = crater(m);
    c.phase = m.tau / tp;
    c.rb = max(cr.x, 0.5 * m.d) + 0.1 * m.d;
    let rise = clamp(m.tau / tp, 0.0, 1.0);
    let fall = clamp((m.tau - tp) / (1.7 * tp), 0.0, 1.0);
    c.h = m.chh * pow(sin(0.5 * PI * rise), 0.8) * (1.0 - fall * fall * (3.0 - 2.0 * fall));
    c.flare = 0.62 - 0.12 * rise + 0.30 * fall + select(0.25, 0.0, m.deep);
    c.th = m.d * (0.035 + 0.05 * fall + 0.03 * (1.0 - rise));
    c.rim = m.d * (0.07 + 0.06 * rise + 0.04 * fall);
    return c;
}

fn jet_h(m: Imp) -> f32 {
    if (m.jh <= 0.0) { return 0.0; }
    let t0 = 2.0 * m.ct;
    if (m.tau < t0) { return 0.0; }
    let up = clamp((m.tau - t0) / (m.jt - t0), 0.0, 1.0);
    let down = clamp((m.tau - m.jt) / (1.2 * (m.jt - t0)), 0.0, 1.0);
    return m.jh * sin(0.5 * PI * up) * (1.0 - down * down * (3.0 - 2.0 * down));
}

// Surface height offset at horizontal distance rho (crater, lip, jet foot,
// dispersive capillary ripples) and its radial slope.
fn surf_one(m: Imp, rho: f32, ripples_only: bool, foot: f32) -> vec2<f32> {
    var h = 0.0;
    var dh = 0.0;
    let d = m.d;
    if (!ripples_only) {
        let cr = crater(m);
        if (cr.y > 0.0 && rho < cr.x * 1.6) {
            let q = rho / max(cr.x, 1e-5);
            let bowl = max(1.0 - q * q, 0.0);
            h = h - cr.y * pow(bowl, 0.75);
            dh = dh + cr.y * 0.75 * pow(max(bowl, 1e-3), -0.25) * 2.0 * q / max(cr.x, 1e-5) * step(q, 1.0);
            let cw = crown(m);
            let w = 0.30 * cr.x + 0.15 * d;
            let x = (rho - cr.x) / w;
            let lip = exp(-x * x);
            let la = 0.22 * cr.y + 0.1 * cw.h;
            h = h + lip * la;
            dh = dh - 2.0 * x / w * lip * la;
        }
        let jh = jet_h(m);
        if (jh > 0.0) {
            let foot = 0.9 * d + 0.25 * jh;
            let e = exp(-(rho * rho) / (foot * foot));
            h = h + 0.18 * jh * e;
            dh = dh - 0.18 * jh * e * 2.0 * rho / (foot * foot);
        }
    }
    // Capillary-gravity ripples: a damped dispersive wavetrain.
    let ts = m.tau - 0.5 * m.ct;
    if (ts > 0.0 && m.deep) {
        let a0 = 0.6 * m.ra * exp(-ts / 0.13) + 0.25 * m.ra * exp(-ts / 0.45);
        let c0 = 0.24;
        let lam = 0.0045 + 0.6 * m.cd;
        let front = 1.1 * crater(m).x + 0.9 * d + c0 * ts;
        let x = rho - front;
        // Waves shorter than ~4 pixels alias into speckle: fade them out.
        let lod = clamp(lam / (6.0 * foot) - 0.3, 0.0, 1.0);
        if (lod > 0.0 && x < 2.0 * lam && x > -10.0 * lam) {
            let env = exp(-pow((x + 2.2 * lam) / (2.4 * lam), 2.0)) * lod;
            let spread = sqrt((1.6 * d) / (rho + 1.6 * d));
            let k1 = TAU / lam;
            let k2 = TAU / (0.55 * lam);
            let p1 = k1 * (rho - 0.9 * c0 * ts);
            let p2 = k2 * (rho - 1.35 * c0 * ts) + 1.3;
            h = h + a0 * env * spread * (cos(p1) + 0.45 * cos(p2));
            dh = dh - a0 * env * spread * (k1 * sin(p1) + 0.45 * k2 * sin(p2));
        }
    }
    return vec2<f32>(h, dh);
}

// ------------------------------------------------------------------ SDFs
fn sd_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return vec2<f32>(length(pa - ba * h), h);
}
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Finger k: (length, radius, tip radius, pinch time).
fn finger(m: Imp, k: u32) -> vec4<f32> {
    let s = m.seed ^ (k * 2654435761u);
    let tp = m.cht;
    let grow = smoothstep(0.15, 0.9, m.tau / tp);
    let pinch = tp * (0.75 + 0.9 * h1(s ^ 11u));
    let lr = h1(s ^ 7u);
    var len = m.d * (0.2 + 1.1 * lr * lr) * grow;
    let after = clamp((m.tau - pinch) / (0.8 * tp), 0.0, 1.0);
    len = len * (1.0 - 0.75 * after);
    let r = m.d * (0.055 + 0.025 * h1(s ^ 5u));
    let tip = select(m.d * (0.12 + 0.07 * h1(s ^ 3u)), r * 1.1, m.tau > pinch);
    return vec4<f32>(len, r, tip, pinch);
}

fn sd_splash(m: Imp, pw: vec3<f32>) -> f32 {
    let q = pw - m.p;
    let rho = length(q.xz);
    let phi = atan2(q.z, q.x);
    let d = m.d;
    var dist = BIG;
    let cw = crown(m);
    if (cw.h > 0.02 * d) {
        let root = vec2<f32>(cw.rb, -0.15 * d);
        let midp = vec2<f32>(cw.rb + 0.22 * cw.flare * cw.h, 0.55 * cw.h);
        let rimc = vec2<f32>(cw.rb + cw.flare * cw.h, cw.h);
        let pr = vec2<f32>(rho, q.y);
        let sa = sd_seg(pr, root, midp);
        let sb = sd_seg(pr, midp, rimc);
        var sg = vec2<f32>(sa.x, 0.55 * sa.y);
        if (sb.x < sa.x) { sg = vec2<f32>(sb.x, 0.55 + 0.45 * sb.y); }
        let th = cw.th * (1.6 - 0.9 * sg.y);
        var ds = sg.x - 0.5 * th;
        let nf = max(m.nf, 1.0);
        let corr = 1.0 + 0.30 * smoothstep(0.2, 0.8, cw.phase) * cos(nf * phi + f32(m.seed & 1023u));
        let drim = length(pr - rimc) - cw.rim * corr;
        ds = smin(ds, drim, 0.35 * cw.rim);
        dist = ds;
        if (m.nf > 0.5) {
            let cell = TAU / nf;
            let k = u32(floor((phi + PI) / cell + 0.5)) % u32(nf);
            let ang = f32(k) * cell - PI + (h1(m.seed ^ (k * 97u)) - 0.5) * 0.35 * cell;
            let fp = finger(m, k);
            if (fp.x > 0.0) {
                let dr = vec2<f32>(cos(ang), sin(ang));
                let base = vec3<f32>(dr.x * rimc.x, rimc.y, dr.y * rimc.x);
                let up = normalize(vec2<f32>(0.55 + 0.6 * cw.flare, 1.0));
                let fd = normalize(vec3<f32>(dr.x * up.x, up.y, dr.y * up.x));
                let pa = q - base;
                let hh = clamp(dot(pa, fd) / max(fp.x, 1e-6), 0.0, 1.0);
                let df = length(pa - fd * fp.x * hh) - fp.y * (1.0 - 0.35 * hh);
                let dt = length(q - (base + fd * fp.x)) - fp.z;
                dist = smin(dist, smin(df, dt, 0.6 * fp.y), 0.5 * cw.rim);
            }
        }
    }
    let jh = jet_h(m);
    if (jh > 0.05 * d) {
        let y = q.y;
        let yy = clamp(y / jh, 0.0, 1.0);
        let r0 = 0.26 * d + 0.06 * jh;
        let neck = 1.0 - 0.45 * smoothstep(0.55, 0.85, yy) * smoothstep(0.5 * m.jt, m.jt, m.tau);
        let rj = r0 * (1.0 - 0.55 * yy) * neck + 0.04 * d;
        var dj = max(rho - rj, max(y - jh, -y - 0.3 * d)) * 0.8;
        let dhd = length(q - vec3<f32>(0.0, jh - 0.22 * d, 0.0)) - (0.30 * d + 0.05 * jh);
        dj = smin(dj, dhd, 0.25 * d);
        dist = min(dist, dj);
    }
    return dist;
}

fn splash_bound(m: Imp) -> vec2<f32> {
    // (radius, centre height) of a sphere holding crown, fingers and jet.
    let cw = crown(m);
    let r = cw.rb + cw.flare * cw.h + 1.4 * m.d + cw.rim;
    let jh = jet_h(m);
    let h = max(cw.h + 1.3 * m.d, jh + 0.6 * m.d);
    return vec2<f32>(max(r, 0.5 * h) + 0.3 * h, 0.4 * h);
}

// ------------------------------------------------------------------ droplets
// Sphere hit with the shutter: returns (t, coverage) or (BIG, 0).
fn sphere_streak(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, v: vec3<f32>, r: f32, shutter: f32, pix: f32) -> vec2<f32> {
    let oc = c - ro;
    let along = dot(oc, rd);
    if (along <= 0.0) { return vec2<f32>(BIG, 0.0); }
    let c2 = oc - rd * along;
    let v2 = v - rd * dot(v, rd);
    let rad = r + pix * along;
    let half = 0.5 * shutter;
    let a = dot(v2, v2);
    let b = dot(c2, v2);
    let cc = dot(c2, c2) - rad * rad;
    var cover = 0.0;
    var sm = 0.0;
    if (a < 1e-12) {
        if (cc > 0.0) { return vec2<f32>(BIG, 0.0); }
        cover = 1.0;
    } else {
        let disc = b * b - a * cc;
        if (disc <= 0.0) { return vec2<f32>(BIG, 0.0); }
        let sq = sqrt(disc);
        let s0 = max((-b - sq) / a, -half);
        let s1 = min((-b + sq) / a, half);
        if (s1 <= s0) { return vec2<f32>(BIG, 0.0); }
        cover = (s1 - s0) / max(shutter, 1e-9);
        sm = 0.5 * (s0 + s1);
    }
    let dmin = length(c2 + v2 * sm);
    let edge = clamp((rad - dmin) / max(2.0 * pix * along, 1e-7), 0.0, 1.0);
    return vec2<f32>(along, min(cover, 1.0) * edge);
}

// A drop seen through: an inverted, shrunken image of what lies behind it,
// a sky reflection on the rim and a sun glint.
fn shade_drop(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32, uv: vec2<f32>) -> vec3<f32> {
    let oc = c - ro;
    let along = dot(oc, rd);
    let off = (ro + rd * along - c) / max(r, 1e-6);       // -1..1 across the drop
    let o2 = clamp(length(off), 0.0, 1.0);
    let n = normalize(off * 0.95 - rd * sqrt(max(1.0 - o2 * o2, 0.0)));
    let cuv = to_uv(c).xy;
    // The drop is a ball lens: the far scene comes through upside down.
    let span = 0.12;
    let inv = cuv - (uv - cuv) * 0.6 + vec2<f32>(0.0, -span * 0.25) * vec2<f32>(off.x, off.y) ;
    var t = scene_at(inv) * 0.9;
    t = mix(t, sky(vec3<f32>(-n.x, abs(n.y), -n.z)), 0.25 * o2);
    let f = fresnel(dot(-rd, n));
    let refl = sky(reflect(rd, n));
    var col = mix(t, refl, f);
    // Dark Fresnel rim where total internal reflection sends light away.
    col = col * (1.0 - 0.45 * smoothstep(0.75, 1.0, o2));
    return col;
}

// ------------------------------------------------------------------ impacts
// Impacts landing in cell (ix, iz) during slot k: up to 3, by rain rate.
fn cell_count(ix: i32, iz: i32, k: i32) -> u32 {
    let lam = 160.0 * rf.params.x * CELL * CELL * SLOT;
    let u = h1(hcell(ix, iz, k) ^ 0x51u);
    return u32(clamp(floor(lam + u), 0.0, 3.0));
}

fn imp_at(ix: i32, iz: i32, k: i32, j: u32, plane_p: vec3<f32>, plane_n: vec3<f32>, deep: bool, wy: f32) -> Imp {
    let s = hcell(ix, iz, k) ^ (j * 0x9E3779B9u);
    let x = (f32(ix) + h1(s ^ 1u)) * CELL;
    let z = (f32(iz) + h1(s ^ 2u)) * CELL;
    let t0 = (f32(k) + h1(s ^ 3u)) * SLOT;
    var y = wy;
    if (!deep) {
        y = plane_p.y - (plane_n.x * (x - plane_p.x) + plane_n.z * (z - plane_p.z)) / max(plane_n.y, 0.3);
    }
    let d = mp_diameter(h1(s ^ 4u), rf.params.x);
    return make_imp(vec3<f32>(x, y, z), rf.eye.w - t0, d, s, deep);
}

fn water_y(xz: vec2<f32>) -> f32 {
    if (rf.water.w < 0.5) { return -BIG; }
    let dims = vec2<f32>(textureDimensions(water_map));
    let uv = (xz - rf.water.xy) / rf.water.z;
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return -BIG; }
    return textureLoad(water_map, vec2<i32>(uv * dims), 0).r;
}

// ------------------------------------------------------------------ main
struct Acc {
    c: vec3<f32>,
    a: f32,
    t: f32,
};

fn over(acc: ptr<function, Acc>, c: vec3<f32>, a: f32) {
    (*acc).c = (*acc).c + (1.0 - (*acc).a) * c * a;
    (*acc).a = (*acc).a + (1.0 - (*acc).a) * a;
}

// Normal from depth over a wide (±3 px) baseline, taking the nearer side each way so
// silhouettes don't bend it: per-triangle derivatives make low-poly rocks look faceted.
fn smooth_normal(px: vec2<i32>, P: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, on_water: bool) -> vec3<f32> {
    if (on_water) { return vec3<f32>(0.0, 1.0, 0.0); }
    let dims = vec2<i32>(textureDimensions(scene_depth));
    var e: array<vec3<f32>, 4>;
    let offs = array<vec2<i32>, 4>(vec2<i32>(3, 0), vec2<i32>(-3, 0), vec2<i32>(0, 3), vec2<i32>(0, -3));
    for (var i = 0; i < 4; i = i + 1) {
        let q = clamp(px + offs[i], vec2<i32>(0), dims - 1);
        let d = textureLoad(scene_depth, q, 0);
        e[i] = world_at((vec2<f32>(q) + 0.5) * rf.res.zw, min(d, 0.99999));
    }
    // pick, per axis, the side whose depth is closer to P's (stays on the same surface)
    var dx = e[0] - P;
    if (length(e[1] - P) < length(dx)) { dx = P - e[1]; }
    var dy = e[2] - P;
    if (length(e[3] - P) < length(dy)) { dy = P - e[3]; }
    var n = normalize(cross(dy, dx));
    if (any(n != n)) { n = vec3<f32>(0.0, 1.0, 0.0); }
    if (dot(n, rd) > 0.0) { n = -n; }
    return n;
}

@fragment
fn fs_rain(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let uv = in.pos.xy * rf.res.zw;
    let dz = textureLoad(scene_depth, px, 0);
    let ro = rf.eye.xyz;
    let far = world_at(uv, 1.0);
    let rd = normalize(far - ro);
    var t_scene = BIG;
    var P = ro + rd * 1000.0;
    if (dz < 1.0) {
        P = world_at(uv, dz);
        t_scene = length(P - ro);
    }
    // The level's depth holds the creek bed, not the transparent water above
    // it: if the ray crosses the water surface first, that is our surface.
    var on_water = false;
    let wy0 = water_y(P.xz);
    if (dz < 1.0 && P.y < wy0 + 0.06 && abs(rd.y) > 1e-4) {
        let tw = (wy0 - ro.y) / rd.y;
        if (tw > 0.0 && tw <= t_scene + 0.06) {
            P = ro + rd * tw;
            t_scene = tw;
            on_water = true;
        }
    }
    let n_s = smooth_normal(px, P, ro, rd, on_water);
    let time = rf.eye.w;
    let shutter = rf.params.z;
    var dbg = u32(rf.params.w);
    // 32: wet surfaces only (the opaque-layer instance): no drops, splashes or water.
    if ((dbg & 32u) != 0u) { dbg = dbg | 15u; }
    // Angular size of a pixel, for anti-aliasing tiny drops.
    let pix = 1.4 * length(world_at(uv + vec2<f32>(rf.res.z, 0.0), 1.0) - far) / length(far - ro);
    var acc: Acc;
    acc.c = vec3<f32>(0.0);
    acc.a = 0.0;

    // ---- falling drops: columns along the ray, nearest first
    if ((dbg & 8u) == 0u && rf.params.x > 0.0) {
        let tmax = min(t_scene, 14.0);
        let vfall = 7.5;
        // Columns: a 2-D grid in xz; walk the cells the ray crosses.
        var cell = vec2<i32>(floor(ro.xz / COL));
        let dxz = rd.xz;
        let stepv = vec2<i32>(select(-1, 1, dxz.x >= 0.0), select(-1, 1, dxz.y >= 0.0));
        let inv = vec2<f32>(1.0 / max(abs(dxz.x), 1e-6), 1.0 / max(abs(dxz.y), 1e-6));
        let fr = ro.xz / COL - floor(ro.xz / COL);
        var tnext = vec2<f32>(
            select(fr.x, 1.0 - fr.x, dxz.x >= 0.0) * COL * inv.x,
            select(fr.y, 1.0 - fr.y, dxz.y >= 0.0) * COL * inv.y);
        let tdelta = COL * inv;
        var found = false;
        for (var i = 0; i < 64; i = i + 1) {
            let s = pcg(u32(cell.x) * 92837111u ^ u32(cell.y) * 689287499u);
            if (h1(s ^ 9u) < 0.3) {
                let d = mp_diameter(h1(s ^ 4u), rf.params.x) * 0.9;
                let v = terminal_speed(d) * vfall / 7.5;
                let spacing = 0.35 + 0.6 * h1(s ^ 6u);
                let cx = (f32(cell.x) + 0.15 + 0.7 * h1(s ^ 1u)) * COL;
                let cz = (f32(cell.y) + 0.15 + 0.7 * h1(s ^ 2u)) * COL;
                // Closest approach of the ray to this column's axis.
                let rel = vec2<f32>(cx, cz) - ro.xz;
                let hl = dot(rd.xz, rd.xz);
                let sx = select(0.0, dot(rel, rd.xz) / hl, hl > 1e-8);
                let yr = ro.y + rd.y * sx;
                let y0 = h1(s ^ 8u) * spacing - v * time;
                let kk = round((yr - y0) / spacing);
                let wind = rf.wind.xyz;
                for (var dk = -1.0; dk <= 1.0; dk = dk + 1.0) {
                    let y = y0 + (kk + dk) * spacing;
                    // Wind drifts the column (the drop falls at an angle).
                    let c = vec3<f32>(cx, y, cz) + wind * (y / max(v, 0.5));
                    let vel = vec3<f32>(wind.x, -v, wind.z);
                    let r = 0.5 * d;
                    let hit = sphere_streak(ro, rd, c, vel, r, shutter, pix);
                    if (hit.y > 0.005 && hit.x < tmax && hit.x > 0.05) {
                        // Stop at the ground of this column: above the scene.
                        let behind_scene = hit.x > t_scene;
                        if (!behind_scene) {
                            let col = shade_drop(ro, rd, c, r, uv);
                            // Distant streaks fade into the level's own rain.
                            // Drops right at the lens are out of focus: let them go before
                            // they fill the frame as solid shards.
                            let fade = smoothstep(14.0, 6.0, hit.x) * smoothstep(0.25, 0.7, hit.x);
                            over(&acc, col, hit.y * fade);
                            found = true;
                        }
                    }
                }
            }
            if (found && acc.a > 0.95) { break; }
            if (tnext.x < tnext.y) {
                if (tnext.x > tmax) { break; }
                tnext.x = tnext.x + tdelta.x;
                cell.x = cell.x + stepv.x;
            } else {
                if (tnext.y > tmax) { break; }
                tnext.y = tnext.y + tdelta.y;
                cell.y = cell.y + stepv.y;
            }
        }
    }
    // ---- the surface under this pixel
    var n_up = n_s;
    if (n_up.y < 0.0) { n_up = -n_up; }
    if (on_water) { n_up = vec3<f32>(0.0, 1.0, 0.0); }
    let wy = wy0;
    let splash_d = rf.wind.w;
    let ripple_d = rf.sky_z.w;

    // ---- splashes: crowns, jets and spray around where the ray lands
    if (dz < 1.0 && t_scene < splash_d && n_up.y > 0.45 && (dbg & 2u) == 0u) {
        let deep = on_water;
        let plane_y = select(P.y, wy, deep);
        let ic = vec2<i32>(floor(P.xz / CELL));
        let k1 = i32(floor(time / SLOT));
        var best_t = t_scene;
        var best_c = vec3<f32>(0.0);
        var best_a = 0.0;
        for (var dzc = -2; dzc <= 2; dzc = dzc + 1) {
            for (var dxc = -2; dxc <= 2; dxc = dxc + 1) {
                let cx = ic.x + dxc;
                let cz = ic.y + dzc;
                for (var k = k1 - 3; k <= k1; k = k + 1) {
                    let n = cell_count(cx, cz, k);
                    for (var j = 0u; j < n; j = j + 1u) {
                        let m = imp_at(cx, cz, k, j, P, n_up, deep, plane_y);
                        if (m.tau <= 0.0 || m.tau > 6.0 * m.ct + 0.03) { continue; }
                        // Crown / jet: bounded sphere trace.
                        let bnd = splash_bound(m);
                        let bc = m.p + vec3<f32>(0.0, bnd.y, 0.0);
                        let oc = ro - bc;
                        let b = dot(oc, rd);
                        let cc = dot(oc, oc) - bnd.x * bnd.x;
                        let disc = b * b - cc;
                        if (disc > 0.0) {
                            let sq = sqrt(disc);
                            var t = max(-b - sq, 0.0);
                            let t1 = min(-b + sq, best_t);
                            for (var i = 0; i < 40; i = i + 1) {
                                if (t > t1) { break; }
                                let dd = sd_splash(m, ro + rd * t);
                                if (dd < max(0.25 * pix * t, 2e-6)) {
                                    let ph = ro + rd * t;
                                    let e = 2e-5 + 0.5 * pix * t;
                                    let nn = normalize(vec3<f32>(
                                        sd_splash(m, ph + vec3<f32>(e, 0.0, 0.0)) - sd_splash(m, ph - vec3<f32>(e, 0.0, 0.0)),
                                        sd_splash(m, ph + vec3<f32>(0.0, e, 0.0)) - sd_splash(m, ph - vec3<f32>(0.0, e, 0.0)),
                                        sd_splash(m, ph + vec3<f32>(0.0, 0.0, e)) - sd_splash(m, ph - vec3<f32>(0.0, 0.0, e))));
                                    let f = fresnel(abs(dot(-rd, nn)));
                                    // Thin clear sheet: the scene behind shows
                                    // through, bent a little by the curvature.
                                    let spec = pow(max(dot(reflect(rd, nn), rf.sun.xyz), 0.0), 120.0) * rf.sun.w * 3.0;
                                    let edge = pow(1.0 - abs(dot(-rd, nn)), 3.0);
                                    // Mostly clear: the frame behind stays (it is already the
                                    // right, wet colour); the sheet adds a Fresnel reflection,
                                    // a faint rim and the sun glint.
                                    let a = clamp(f + edge * 0.08, 0.0, 0.2);
                                    let c = (sky(reflect(rd, nn)) * f + rf.sky_h.rgb * edge * 0.03 + vec3<f32>(spec) * 0.5) / max(a, 1e-3);
                                    best_t = t;
                                    best_c = min(c, vec3<f32>(1.5));
                                    best_a = a;
                                    break;
                                }
                                t = t + max(dd * 0.9, 1e-5);
                            }
                        }
                        // Spray: finger-tip beads after pinch-off, and the
                        // prompt corona of tiny droplets.
                        if (m.nf > 0.5 && (dbg & 4u) == 0u) {
                            let nf = u32(m.nf);
                            for (var f_i = 0u; f_i < nf; f_i = f_i + 1u) {
                                let fp = finger(m, f_i);
                                let age = m.tau - fp.w;
                                if (age <= 0.0 || age > 0.35) { continue; }
                                let cwp_tau = fp.w;
                                var mp = m;
                                mp.tau = cwp_tau;
                                let cwp = crown(mp);
                                let cell = TAU / f32(nf);
                                let ang = f32(f_i) * cell - PI + (h1(m.seed ^ (f_i * 97u)) - 0.5) * 0.35 * cell;
                                let dr = vec2<f32>(cos(ang), sin(ang));
                                let rimx = cwp.rb + cwp.flare * cwp.h;
                                let up = normalize(vec2<f32>(0.55 + 0.6 * cwp.flare, 1.0));
                                let fd = normalize(vec3<f32>(dr.x * up.x, up.y, dr.y * up.x));
                                let s = m.seed ^ (f_i * 2654435761u);
                                let sp = m.u * (0.10 + 0.14 * h1(s ^ 21u)) + 0.15;
                                let v0 = fd * sp + vec3<f32>(dr.x, 0.0, dr.y) * 0.08;
                                let p0 = m.p + vec3<f32>(dr.x * rimx, cwp.h, dr.y * rimx) + fd * m.d * 0.6;
                                let c = p0 + v0 * age + vec3<f32>(0.0, -0.5 * G * age * age, 0.0);
                                if (c.y < m.p.y - 0.001) { continue; }
                                let v = v0 + vec3<f32>(0.0, -G * age, 0.0);
                                let r = m.d * (0.11 + 0.06 * h1(s ^ 23u));
                                let hit = sphere_streak(ro, rd, c, v, r, shutter, pix);
                                if (hit.y > 0.01 && hit.x < best_t) {
                                    best_t = hit.x;
                                    best_c = shade_drop(ro, rd, c, r, uv);
                                    best_a = hit.y * 0.25;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (best_a > 0.0) {
            over(&acc, best_c, best_a);
        }
    }

    // ---- water: ripples and, close up, the displaced surface itself
    var water_done = false;
    if (on_water && t_scene < ripple_d && (dbg & 1u) == 0u) {
        let ic = vec2<i32>(floor(P.xz / CELL));
        let k1 = i32(floor(time / SLOT));
        let close = t_scene < 3.0;
        // Close up: march the displaced water surface near the plane.
        var hp = vec3<f32>(P.x, wy, P.z);
        var grad = vec2<f32>(0.0);
        var h_at = 0.0;
        let tw = (wy - ro.y) / rd.y;
        if (tw > 0.0) { hp = ro + rd * tw; }
        // Sum of all impacts' height fields around hp.
        for (var it = 0; it < select(1, 3, close); it = it + 1) {
            var h = 0.0;
            var g = vec2<f32>(0.0);
            let icc = vec2<i32>(floor(hp.xz / CELL));
            for (var dzc = -2; dzc <= 2; dzc = dzc + 1) {
                for (var dxc = -2; dxc <= 2; dxc = dxc + 1) {
                    let cx = icc.x + dxc;
                    let cz = icc.y + dzc;
                    for (var k = k1 - 10; k <= k1; k = k + 1) {
                        let n = cell_count(cx, cz, k);
                        for (var j = 0u; j < n; j = j + 1u) {
                            let m = imp_at(cx, cz, k, j, P, n_up, true, wy);
                            if (m.tau <= 0.0) { continue; }
                            let dxz = hp.xz - m.p.xz;
                            let rho = length(dxz);
                            if (rho > 0.25) { continue; }
                            let s = surf_one(m, rho, !close, pix * t_scene);
                            h = h + s.x;
                            g = g + s.y * dxz / max(rho, 1e-5);
                        }
                    }
                }
            }
            h_at = h;
            grad = g;
            if (!close) { break; }
            // Move along the ray to where it meets the displaced surface.
            if (abs(rd.y) > 1e-3) {
                let tt = (wy + h - ro.y) / rd.y;
                if (tt > 0.0) { hp = ro + rd * tt; }
            }
        }
        let n_w = normalize(vec3<f32>(-grad.x, 1.0, -grad.y));
        let f = fresnel(dot(-rd, n_w));
        let refl = sky(reflect(rd, n_w));
        if (close) {
            // Replace the level's water here: refracted bed + reflection.
            let bend = (n_w.xz) * 0.06;
            let bed = scene_at(uv + bend * vec2<f32>(1.0, -1.0)) * vec3<f32>(0.62, 0.82, 0.80) + vec3<f32>(0.035, 0.08, 0.08);
            let fade = smoothstep(3.0, 2.0, t_scene);
            let c = mix(bed, refl, f);
            over(&acc, c, fade);
        } else {
            // Further away: add only what the ripples change.
            let f0 = fresnel(dot(-rd, vec3<f32>(0.0, 1.0, 0.0)));
            let r0 = sky(reflect(rd, vec3<f32>(0.0, 1.0, 0.0)));
            let delta = f * refl - f0 * r0;
            let fade = smoothstep(ripple_d, ripple_d * 0.6, t_scene);
            let lum = dot(delta, vec3<f32>(0.3, 0.6, 0.1));
            if (lum >= 0.0) {
                acc.c = acc.c + delta * fade;
            } else {
                over(&acc, vec3<f32>(0.0), clamp(-lum * 1.5, 0.0, 0.35) * fade);
            }
        }
        water_done = true;
    }

    // ---- wet surfaces: the level's own colour, darkened, sheened and mirrored by the
    // shared wetness model (foreplay-wetness), behind everything drawn above.
    if (rf.wet_a.w > 0.5 && dz < 1.0 && !on_water && !water_done && (dbg & 16u) == 0u) {
        let wet = wet_surface(P, n_s, rd, uv, t_scene, pix);
        // Already premultiplied: rgb is added light, a takes away (1 - darkening).
        acc.c = acc.c + (1.0 - acc.a) * wet.rgb;
        acc.a = acc.a + (1.0 - acc.a) * wet.a;
    }
    return vec4<f32>(acc.c, acc.a);
}

fn to_linear(c: vec3<f32>) -> vec3<f32> { return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2)); }
fn to_display(c: vec3<f32>) -> vec3<f32> { return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }

fn wet_texel(xz: vec2<f32>) -> vec4<f32> {
    let f = (xz - rf.wet_a.xy) / rf.wet_a.z;
    let n = vec2<i32>(i32(rf.wet_b.z), i32(rf.wet_b.w));
    let i = vec2<i32>(floor(f));
    if (any(i < vec2<i32>(0)) || any(i >= n)) { return vec4<f32>(0.0, 0.0, -1.0e9, 0.0); }
    return textureLoad(wet_map, i, 0);
}

// Wetness at a point, bilinear in saturation and film (material from the nearest cell).
// Bilinear ground height of the wet map at xz (smooth across cells), or -1e9 off the map.
fn ground_at(xz: vec2<f32>) -> f32 {
    let f = (xz - rf.wet_a.xy) / rf.wet_a.z - 0.5;
    let b = floor(f);
    let t = f - b;
    let o = rf.wet_a.xy + (b + 0.5) * rf.wet_a.z;
    let c = rf.wet_a.z;
    let z00 = wet_texel(o).z;
    let z10 = wet_texel(o + vec2<f32>(c, 0.0)).z;
    let z01 = wet_texel(o + vec2<f32>(0.0, c)).z;
    let z11 = wet_texel(o + vec2<f32>(c, c)).z;
    if (min(min(z00, z10), min(z01, z11)) < -1.0e8) { return -1.0e9; }
    return mix(mix(z00, z10, t.x), mix(z01, z11, t.x), t.y);
}
// Smooth normal of the wet map's ground (cell-scale), for surfaces lying on it.
fn ground_normal(xz: vec2<f32>) -> vec3<f32> {
    let c = rf.wet_a.z;
    let gx = ground_at(xz + vec2<f32>(c, 0.0)) - ground_at(xz - vec2<f32>(c, 0.0));
    let gz = ground_at(xz + vec2<f32>(0.0, c)) - ground_at(xz - vec2<f32>(0.0, c));
    if (abs(gx) > 1.0e6 || abs(gz) > 1.0e6) { return vec3<f32>(0.0, 1.0, 0.0); }
    return normalize(vec3<f32>(-gx, 2.0 * c, -gz));
}
fn wet_at(xz: vec2<f32>) -> vec4<f32> {
    let f = (xz - rf.wet_a.xy) / rf.wet_a.z - 0.5;
    let b = floor(f);
    let t = f - b;
    let o = rf.wet_a.xy + (b + 0.5) * rf.wet_a.z;
    let c = rf.wet_a.z;
    let a00 = wet_texel(o);
    let a10 = wet_texel(o + vec2<f32>(c, 0.0));
    let a01 = wet_texel(o + vec2<f32>(0.0, c));
    let a11 = wet_texel(o + vec2<f32>(c, c));
    let m = mix(mix(a00, a10, t.x), mix(a01, a11, t.x), t.y);
    let near = wet_texel(xz);
    return vec4<f32>(m.x, m.y, near.z, near.w);
}

// Screen-space reflection for puddles: march the reflected ray against the level's depth.
fn ssr(p: vec3<f32>, r: vec3<f32>) -> vec4<f32> {
    var step_len = 0.08;
    var q = p + r * 0.03;
    for (var i = 0; i < 28; i = i + 1) {
        q = q + r * step_len;
        step_len = step_len * 1.18;
        let s = to_uv(q);
        if (s.z <= 0.0 || any(s.xy < vec2<f32>(0.0)) || any(s.xy > vec2<f32>(1.0))) { break; }
        let d = textureLoad(scene_depth, vec2<i32>(s.xy * rf.res.xy), 0);
        if (d >= 1.0) { continue; }
        let hit = world_at(s.xy, d);
        let behind = length(q - rf.eye.xyz) - length(hit - rf.eye.xyz);
        if (behind > 0.0 && behind < step_len * 2.0 + 0.1) {
            let edge = min(min(s.x, 1.0 - s.x), min(s.y, 1.0 - s.y));
            return vec4<f32>(scene_at(s.xy), smoothstep(0.0, 0.08, edge));
        }
    }
    return vec4<f32>(0.0);
}

// Returns the wet version of the level's pixel (display colour) and how much to cover it.
// Ripples on a puddle from the same impacts the splash pass draws (gradient of height).
fn puddle_ripples(p: vec3<f32>, foot: f32) -> vec2<f32> {
    if (rf.params.x <= 0.0) { return vec2<f32>(0.0); }
    let ic = vec2<i32>(floor(p.xz / CELL));
    let k1 = i32(floor(rf.eye.w / SLOT));
    var g = vec2<f32>(0.0);
    for (var dzc = -1; dzc <= 1; dzc = dzc + 1) {
        for (var dxc = -1; dxc <= 1; dxc = dxc + 1) {
            for (var k = k1 - 8; k <= k1; k = k + 1) {
                let n = cell_count(ic.x + dxc, ic.y + dzc, k);
                for (var j = 0u; j < n; j = j + 1u) {
                    let m = imp_at(ic.x + dxc, ic.y + dzc, k, j, p, vec3<f32>(0.0, 1.0, 0.0), true, p.y);
                    if (m.tau <= 0.0) { continue; }
                    let dxz = p.xz - m.p.xz;
                    let rho = length(dxz);
                    if (rho > 0.2) { continue; }
                    let sv = surf_one(m, rho, true, foot);
                    g = g + sv.y * dxz / max(rho, 1e-5);
                }
            }
        }
    }
    return g;
}

fn wet_surface(p: vec3<f32>, n_geo: vec3<f32>, rd: vec3<f32>, uv: vec2<f32>, dist: f32, pix: f32) -> vec4<f32> {
    let w = wet_at(p.xz);
    if (w.z < -1.0e8) { return vec4<f32>(0.0); }
    var n = n_geo;
    if (dot(n, rd) > 0.0) { n = -n; }
    let v = -rd;
    let base_d = scene_at(uv);
    let base = to_linear(base_d);
    let gz = ground_at(p.xz);
    let above = p.y - select(w.z, gz, gz > -1.0e8);
    // Lying on the mapped ground: use its smooth normal (low-poly rocks and terrain look
    // faceted with per-pixel depth normals); standing above it: walls, trunks, leaves.
    let on_ground = 1.0 - smoothstep(0.25, 0.6, above);
    if (on_ground > 0.0) {
        n = normalize(mix(n, ground_normal(p.xz), 0.85 * on_ground));
    }
    let mat_id = u32(floor(w.w));
    let open = clamp(fract(w.w) / 0.99, 0.0, 1.0);
    let l = normalize(rf.sun.xyz);
    let sun_c = vec3<f32>(1.0, 0.97, 0.92) * rf.sun.w;
    let gh = pcg(u32(floor(p.x * 300.0)) * 73856093u ^ u32(floor(p.z * 300.0)) * 19349663u ^ u32(floor(p.y * 300.0)) * 83492791u);
    // The pass MODIFIES the finished frame, it never redraws it: each surface keeps its own
    // colour, texture, fog and mist. Wetness is a darkening factor `k` on what is there
    // plus light the water adds (sheen, film and puddle reflections).
    var k = 1.0;
    var add = vec3<f32>(0.0);
    let lum_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let base_l = max(dot(base, lum_w), 1e-4);
    // Rock walls and boulders stand above the ground cells they cover: still stone.
    var wall = vec4<f32>(0.0);
    var wall_done = false;
    if (on_ground < 1.0) {
        let leafy = base.g > base.r * 1.05 && base.g > base.b * 1.1;
        if (leafy) {
            // Waxy leaves: no pores, so they barely darken; beads throw tiny separate
            // highlights. Never a sheet mirror.
            let cover = wet_film_cover(rf.wet_b.x * 2.0);
            if (cover < 0.01 && on_ground <= 0.0) { return vec4<f32>(0.0); }
            // Wet leaves: a touch darker and deeper in colour, plus a broad, soft sky
            // sheen from the water film over the wax (strongest at grazing angles).
            k = 1.0 - 0.15 * cover;
            let fr_l = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
            add = to_linear(sky(reflect(rd, n))) * fr_l * 0.12 * cover * mix(0.3, 1.0, open);
            let bead = h1(pcg(u32(floor(p.x * 140.0)) * 2654435761u ^ u32(floor(p.y * 140.0)) * 40503u ^ u32(floor(p.z * 140.0)) * 9176u));
            if (bead < 0.05 * cover && dist < 12.0) {
                let bn = normalize(n + vec3<f32>(h1(gh) - 0.5, h1(gh ^ 3u) - 0.5, h1(gh ^ 7u) - 0.5) * 1.6);
                add = add + sun_c * pow(max(dot(reflect(rd, bn), l), 0.0), 80.0) * 1.2;
            }
            if (on_ground <= 0.0) { return wet_out(base_d, base, k, add); }
            wall = vec4<f32>(add, k);
            wall_done = true;
        }
        if (!wall_done) {
            // Bark and rock walls soak and darken, with a faint sheen.
            let sat_w = rf.wet_b.y;
            var kw = 1.0;
            var aw = vec3<f32>(0.0);
            if (sat_w >= 0.01) {
                kw = dot(wet_albedo(base, sat_w, 14.0, 0.85), lum_w) / base_l;
                // No normal-dependent highlight here: walls and boulders are low-poly, and
                // per-pixel depth normals would light their facets one by one. A soft,
                // even sheen of the sky instead.
                aw = to_linear(rf.sky_h.rgb) * 0.025 * wet_damp(sat_w, 14.0) * mix(0.4, 1.0, open);
            }
            if (on_ground <= 0.0) { return wet_out(base_d, base, kw, aw); }
            wall = vec4<f32>(aw, kw);
        }
    }
    let m = rf.mats[min(mat_id, 7u)];
    let sat = w.x;
    let film = w.y;
    if (sat < 0.01 && film < 0.00002) {
        if (on_ground < 1.0) { return wet_out(base_d, base, mix(wall.w, 1.0, on_ground), wall.rgb * (1.0 - on_ground)); }
        return vec4<f32>(0.0);
    }
    k = dot(wet_albedo(base, sat, m.x, m.y), lum_w) / base_l;
    // What a wet surface reflects: the sky where it is open, the dark wood under a canopy.
    let wood = vec3<f32>(0.018, 0.022, 0.016);
    let sky_r = mix(wood, to_linear(sky(reflect(rd, n))), open);
    // Film runs off steep faces at once: only faces that look up hold a sheet.
    let holds = smoothstep(0.35, 0.8, n.y);
    let cover = wet_film_cover(film) * holds;
    add = wet_sheen(n, n, v, l, sat, cover, m.x, m.z * 0.5, sun_c, sky_r * 0.5) * mix(0.3, 1.0, holds);
    if (film > 0.00002 && holds > 0.0) {
        let pools = m.w > 0.5;
        let puddle = select(0.0, smoothstep(0.0008, 0.004, film), pools);
        var fn_ = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), max(puddle, 0.5)));
        if (puddle > 0.05 && dist < rf.sky_z.w && (rf.params.w < 0.5 || (u32(rf.params.w) & 1u) == 0u)) {
            let g = puddle_ripples(p, pix * dist);
            fn_ = normalize(fn_ + vec3<f32>(-g.x, 0.0, -g.y) * puddle);
        }
        let nv = max(dot(fn_, v), 0.2);
        let fres = 0.025 + 0.975 * pow(1.0 - nv, 5.0);
        // A thin sheet is broken up by litter, grains and texture (only smooth surfaces
        // make a mirror of it); a puddle is a whole mirror.
        let fw = fres * mix(0.3 * m.z * cover, 1.0, puddle);
        let r = reflect(rd, fn_);
        var refl = mix(wood, to_linear(sky(r)), open);
        if (fw > 0.02 && dist < 30.0) {
            let s = ssr(p, r);
            refl = mix(refl, to_linear(s.rgb), s.a);
        }
        k = k * mix(1.0, 0.6, puddle) * (1.0 - fw);
        add = add * (1.0 - fw) + refl * fw + sun_c * open * wet_ggx(max(dot(fn_, normalize(v + l)), 0.0), 0.15) * 0.05 * cover;
    }
    if (on_ground < 1.0) {
        k = mix(wall.w, k, on_ground);
        add = mix(wall.rgb, add, on_ground);
    }
    return wet_out(base_d, base, k, add);
}

// Premultiplied output that turns the frame's pixel `dst` into dst * k' + add', where k'
// and add' are the display-space versions of the linear darkening `k` and added light.
fn wet_out(base_d: vec3<f32>, base: vec3<f32>, k: f32, add: vec3<f32>) -> vec4<f32> {
    // The copy of the frame this pass can read is an earlier stage (no moss, mist or
    // fog), so it only decides *how much*: never what colour comes out. The added light
    // is mapped to display space around a mid-dark surface.
    let kc = clamp(k, 0.0, 1.0);
    let kd = pow(kc, 1.0 / 2.2);
    let g = vec3<f32>(0.06) * kc;
    let add_d = max(to_display(g + add) - to_display(g), vec3<f32>(0.0));
    return vec4<f32>(add_d, 1.0 - kd);
}
