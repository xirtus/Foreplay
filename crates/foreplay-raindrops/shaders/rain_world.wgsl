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
    sky_h: vec4<f32>,    // horizon colour (as the frame stores it), 1 = sRGB target
    sky_z: vec4<f32>,    // zenith colour, ripple distance (m)
    water: vec4<f32>,    // map origin x, z, size (m), enabled (1/0)
    wet_a: vec4<f32>,    // wetness map origin x, z, cell (m), enabled
    wet_b: vec4<f32>,    // leaf film (m), bark saturation, nx, nz
    mats: array<vec4<f32>, 8>, // per material: dark_k, dark_full, sheen, pools
    air: array<vec4<f32>, 8>,    // drop diameters in the air, 32 even quantiles (m)
    ground: array<vec4<f32>, 8>, // the same for drops arriving on the ground
    flux: vec4<f32>,     // drops per m^2 and s, drops per m^3, canopy drips per m^2 and s, rock saturation
    bead: vec4<f32>,     // origin of the bead table, enabled
};

@group(0) @binding(0) var<uniform> rf: RainFrame;
@group(0) @binding(1) var scene_col: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var water_map: texture_2d<f32>;
@group(0) @binding(4) var lin: sampler;
// foreplay-wetness map: saturation, film (m), ground height (m), material index.
@group(0) @binding(5) var wet_map: texture_2d<f32>;
// What the level drew at each pixel: shaded normal (octahedral xy), the smooth geometric
// normal packed into z, and the kind of surface in w (see RECEIVER_* in world.rs).
@group(0) @binding(6) var receiver: texture_2d<f32>;
// foreplay-wetness beads: two vec4 per record, and where each hash bucket starts.
@group(0) @binding(7) var<storage, read> beads: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> bead_start: array<u32>;

const SOIL: u32 = 1u;
const ROCK: u32 = 2u;
const WOOD: u32 = 3u;
const LEAF: u32 = 4u;
const PAVED: u32 = 5u;
const DRIP_D: f32 = 0.0045;    // drops that fall from leaf tips (m)

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const G: f32 = 9.81;
const IOR: f32 = 1.333;
const BIG: f32 = 1.0e9;
const CELL: f32 = 0.08;        // impact grid (m)
const SLOT: f32 = 0.05;        // impact time slot (s)
const COL: f32 = 0.08;         // falling-drop column spacing (m)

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
// Drop diameters (m) by even quantile, from RainSpectrum: in the air, and arriving.
fn air_drop(u: f32) -> f32 {
    let i = min(u32(u * 32.0), 31u);
    return rf.air[i / 4u][i % 4u];
}
fn ground_drop(u: f32) -> f32 {
    let i = min(u32(u * 32.0), 31u);
    return rf.ground[i / 4u][i % 4u];
}
// Share of the sky a spot sees through the canopy (1 off the map).
fn open_at(xz: vec2<f32>) -> f32 {
    if (rf.wet_a.w < 0.5) { return 1.0; }
    let w = wet_texel(xz);
    if (w.z < -1.0e8) { return 1.0; }
    return clamp(fract(w.w) / 0.99, 0.0, 1.0);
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

fn make_imp(p: vec3<f32>, tau: f32, d: f32, seed: u32, deep: bool, film: f32) -> Imp {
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
        // A thin film over a solid: the floor stops the cavity, more spray. A drop only
        // raises a crown out of water that is there: none on soaking soil or a dry face.
        m.chh = m.chh * smoothstep(0.01, 0.08, film / d);
        if (k < 2100.0 + 5880.0 * pow(clamp(film / d, 0.0, 1.0), 1.44) || film < 0.01 * d) { m.nf = 0.0; }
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

// Capillary-gravity ring from a released cavity: physics.rs `ripple_height` (tested there
// against the full wave integral). Returns height and slope; waves shorter than a few
// pixels (`foot`, m) fade out instead of aliasing.
fn wave_omega(k: f32) -> f32 { return sqrt(G * k + 7.2e-5 * k * k * k); }
fn ripple(rho: f32, t: f32, depth: f32, radius: f32, foot: f32) -> vec2<f32> {
    if (t <= 0.0 || rho <= 0.0) { return vec2<f32>(0.0); }
    let v = rho / t;
    if (v <= 0.177) { return vec2<f32>(0.0); }
    let s = 7.2e-5;
    var k = max(4.0 * v * v / (9.0 * s), 370.0);
    // Finest ripples hold no energy: leave before the costly part.
    if (0.25 * k * k * radius * radius > 30.0) { return vec2<f32>(0.0); }
    for (var i = 0; i < 4; i = i + 1) {
        let cg = (G + 3.0 * s * k * k) / (2.0 * wave_omega(k));
        k = max(k * (v / cg) * (v / cg), 370.0);
    }
    let w = wave_omega(k);
    let cg = (G + 3.0 * s * k * k) / (2.0 * w);
    let bend = max((3.0 * s * k - cg * cg) / w, 2.0e-5);
    let q = 0.25 * k * k * radius * radius;
    let source = 0.5 * depth * radius * radius * q * exp(-q);
    let calm = clamp((v / 0.177 - 1.0) / 0.15, 0.0, 1.0);
    let lod = clamp(TAU / k / (6.0 * foot) - 0.3, 0.0, 1.0);
    let a = -source * k / sqrt(k * rho * t * bend) * exp(-2.0e-6 * k * k * t) * calm * lod;
    let ph = k * rho - w * t;
    return vec2<f32>(a * sin(ph), a * k * cos(ph));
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
    // The ring that runs out from the closing cavity.
    if (m.deep) {
        let r = ripple(rho, m.tau - m.ct, 0.35 * m.cd, 0.5 * m.d + 0.55 * m.cd, foot);
        let edge = 1.0 - smoothstep(0.11, 0.155, rho);
        h = h + r.x * edge;
        dh = dh + r.y * edge;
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
    // A drop thinner than a pixel is drawn a pixel wide, so it hides only its own share of it.
    let share = r / rad;
    return vec2<f32>(along, min(cover, 1.0) * edge * share * share);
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
// Minimum squared horizontal distance from point `p` to grid cell `(cx, cz)`.
fn cell_min_dist_sq(p: vec2<f32>, cx: i32, cz: i32) -> f32 {
    let lo = vec2<f32>(f32(cx), f32(cz)) * CELL;
    let hi = lo + vec2<f32>(CELL);
    let q = clamp(p, lo, hi) - p;
    return dot(q, q);
}

fn ray_hits_sphere_before(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32, tmax: f32) -> bool {
    let oc = ro - c;
    let b = dot(oc, rd);
    let cc = dot(oc, oc) - r * r;
    let disc = b * b - cc;
    if (disc < 0.0) { return false; }
    let sq = sqrt(disc);
    return (-b + sq) > 0.0 && (-b - sq) <= tmax;
}

// Impacts landing in cell (ix, iz) during slot k: up to 3, by rain rate.
fn cell_count_open(ix: i32, iz: i32, k: i32, open: f32) -> u32 {
    let lam = (rf.flux.x * open + rf.flux.z * (1.0 - open)) * CELL * CELL * SLOT;
    let u = h1(hcell(ix, iz, k) ^ 0x51u);
    return u32(clamp(floor(lam + u), 0.0, 3.0));
}

fn cell_count(ix: i32, iz: i32, k: i32) -> u32 {
    let open = open_at((vec2<f32>(f32(ix), f32(iz)) + 0.5) * CELL);
    return cell_count_open(ix, iz, k, open);
}

// Cheap impact seed/position/age before invoking `open_at` + `make_imp`.
struct ImpPos {
    xz: vec2<f32>,
    tau: f32,
    seed: u32,
};

fn imp_pos_tau(ix: i32, iz: i32, k: i32, j: u32) -> ImpPos {
    let s = hcell(ix, iz, k) ^ (j * 0x9E3779B9u);
    let x = (f32(ix) + h1(s ^ 1u)) * CELL;
    let z = (f32(iz) + h1(s ^ 2u)) * CELL;
    let t0 = (f32(k) + h1(s ^ 3u)) * SLOT;
    return ImpPos(vec2<f32>(x, z), rf.eye.w - t0, s);
}

fn imp_finish(pos_tau: ImpPos, plane_p: vec3<f32>, plane_n: vec3<f32>, deep: bool, wy: f32, film: f32) -> Imp {
    let x = pos_tau.xz.x;
    let z = pos_tau.xz.y;
    let tau = pos_tau.tau;
    let s = pos_tau.seed;
    var y = wy;
    if (!deep) {
        y = plane_p.y - (plane_n.x * (x - plane_p.x) + plane_n.z * (z - plane_p.z)) / max(plane_n.y, 0.3);
    }
    // Direct rain where the sky shows, big drips from the leaves where it does not.
    let open = open_at(vec2<f32>(x, z));
    let drips = rf.flux.z * (1.0 - open);
    let drip = h1(s ^ 5u) * (rf.flux.x * open + drips) < drips;
    let d = select(ground_drop(h1(s ^ 4u)), DRIP_D * (0.8 + 0.4 * h1(s ^ 4u)), drip);
    return make_imp(vec3<f32>(x, y, z), tau, d, s, deep, film);
}

fn imp_at(ix: i32, iz: i32, k: i32, j: u32, plane_p: vec3<f32>, plane_n: vec3<f32>, deep: bool, wy: f32, film: f32) -> Imp {
    return imp_finish(imp_pos_tau(ix, iz, k, j), plane_p, plane_n, deep, wy, film);
}

fn water_y(xz: vec2<f32>) -> f32 {
    if (rf.water.w < 0.5) { return -BIG; }
    let dims = vec2<f32>(textureDimensions(water_map));
    let uv = (xz - rf.water.xy) / rf.water.z;
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return -BIG; }
    // Smooth between samples, so nothing drawn from it shows the map's squares.
    let f = uv * dims - 0.5;
    let b = floor(f);
    let t = f - b;
    let top = vec2<i32>(dims) - 1;
    let i = vec2<i32>(b);
    let h00 = textureLoad(water_map, clamp(i, vec2<i32>(0), top), 0).r;
    let h10 = textureLoad(water_map, clamp(i + vec2<i32>(1, 0), vec2<i32>(0), top), 0).r;
    let h01 = textureLoad(water_map, clamp(i + vec2<i32>(0, 1), vec2<i32>(0), top), 0).r;
    let h11 = textureLoad(water_map, clamp(i + vec2<i32>(1, 1), vec2<i32>(0), top), 0).r;
    if (min(min(h00, h10), min(h01, h11)) < -1.0e8) { return textureLoad(water_map, clamp(vec2<i32>(uv * dims), vec2<i32>(0), top), 0).r; }
    return mix(mix(h00, h10, t.x), mix(h01, h11, t.x), t.y);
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

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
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
    let c = cross(dy, dx);
    let cl2 = dot(c, c);
    var n = select(vec3<f32>(0.0, 1.0, 0.0), c * inverseSqrt(cl2), cl2 > 1e-12 && is_finite_f32(cl2));
    if (!is_finite_vec3(n)) { n = vec3<f32>(0.0, 1.0, 0.0); }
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
    let t_bed = t_scene;
    var on_water = false;
    var calm = 0.0;     // 1 = level water, 0 = too steep or broken for rings
    let seen = receive(px);
    // Below the level's water or in its falls: no ground splashes there.
    var drowned = dz < 1.0 && P.y < water_y(P.xz) + 0.06;
    var wy0 = water_y(P.xz);
    if (dz < 1.0 && P.y < wy0 + 0.06 && abs(rd.y) > 1e-4) {
        var tw = (wy0 - ro.y) / rd.y;
        var off = 1.0;
        for (var i = 0; i < 4; i = i + 1) {
            let y = water_y((ro + rd * tw).xz);
            off = abs(y - wy0);
            wy0 = y;
            tw = (wy0 - ro.y) / rd.y;
        }
        // Rings need level water: on steep or broken water by the falls there are none.
        let q = (ro + rd * tw).xz;
        let e = 1.5 * rf.water.z / f32(textureDimensions(water_map).x);
        let steep = max(abs(water_y(q + vec2<f32>(e, 0.0)) - water_y(q - vec2<f32>(e, 0.0))),
                        abs(water_y(q + vec2<f32>(0.0, e)) - water_y(q - vec2<f32>(0.0, e))));
        calm = 1.0 - smoothstep(0.12, 0.45, steep / e);
        if (tw > 0.0 && tw <= t_scene + 0.06 && off < 0.01 && calm > 0.0) {
            P = ro + rd * tw;
            t_scene = tw;
            on_water = true;
        }
    }
    var n_s = seen.geo;
    if (on_water || seen.kind == 0u) { n_s = smooth_normal(px, P, ro, rd, on_water); }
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
    if ((dbg & 8u) == 0u && rf.flux.x + rf.flux.z > 0.0) {
        let tmax = min(t_scene, 5.0);
        // Rain falls along a slant set by the wind. In coordinates sheared by it every
        // drop comes straight down, so a grid of columns holds them.
        let slant = rf.wind.xz / 6.5;
        let ro2 = ro.xz + slant * ro.y;
        let dxz = rd.xz + slant * rd.y;
        var cell = vec2<i32>(floor(ro2 / COL));
        let stepv = vec2<i32>(select(-1, 1, dxz.x >= 0.0), select(-1, 1, dxz.y >= 0.0));
        let inv = vec2<f32>(1.0 / max(abs(dxz.x), 1e-6), 1.0 / max(abs(dxz.y), 1e-6));
        let fr = ro2 / COL - floor(ro2 / COL);
        var tnext = vec2<f32>(
            select(fr.x, 1.0 - fr.x, dxz.x >= 0.0) * COL * inv.x,
            select(fr.y, 1.0 - fr.y, dxz.y >= 0.0) * COL * inv.y);
        let tdelta = COL * inv;
        let hl = max(dot(dxz, dxz), 1e-8);
        var tin = 0.0;
        for (var i = 0; i < 96; i = i + 1) {
            let s = pcg(u32(cell.x) * 92837111u ^ u32(cell.y) * 689287499u);
            let mid = ro + rd * (tin + 0.5 * COL);
            let open = open_at(mid.xz);
            let drips = rf.flux.z * (1.0 - open) / 7.0;
            let rain = rf.flux.y * open;
            let dense = (rain + drips) * COL * COL;       // drops per metre of column
            if (dense > 1e-3) {
                let drip = h1(s ^ 5u) * (rain + drips) < drips;
                let d = select(air_drop(h1(s ^ 4u)), DRIP_D, drip);
                let v = terminal_speed(d);
                let spacing = (0.6 + 0.8 * h1(s ^ 6u)) / max(dense, 0.05);
                let there = min(dense / 0.05, 1.0);
                let axis = (vec2<f32>(cell) + 0.1 + 0.8 * vec2<f32>(h1(s ^ 1u), h1(s ^ 2u))) * COL;
                let sx = dot(axis - ro2, dxz) / hl;
                let yr = ro.y + rd.y * sx;
                let y0 = h1(s ^ 8u) * spacing - v * time;
                let kk = round((yr - y0) / spacing);
                let vel = vec3<f32>(slant.x * v, -v, slant.y * v);
                for (var dk = -1.0; dk <= 1.0; dk = dk + 1.0) {
                    let jit = h1(pcg(s ^ u32(i32(kk + dk)))) - 0.5;
                    if (jit + 0.5 > there) { continue; }
                    let y = y0 + (kk + dk + 0.7 * jit) * spacing;
                    let xz = axis - slant * y;
                    let c = vec3<f32>(xz.x, y, xz.y);
                    let hit = sphere_streak(ro, rd, c, vel, 0.5 * d, shutter, pix);
                    if (hit.y > 0.002 && hit.x < tmax && hit.x > 0.05) {
                        // Beyond a few metres the level's own rain takes over; right at the
                        // lens a drop is far out of focus and melts away.
                        let fade = smoothstep(5.0, 3.0, hit.x) * smoothstep(0.4, 1.3, hit.x);
                        over(&acc, shade_drop(ro, rd, c, 0.5 * d, uv), hit.y * fade);
                    }
                }
            }
            if (acc.a > 0.95) { break; }
            tin = min(tnext.x, tnext.y);
            if (tin > tmax) { break; }
            if (tnext.x < tnext.y) {
                tnext.x = tnext.x + tdelta.x;
                cell.x = cell.x + stepv.x;
            } else {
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
    var film_here = 1.0;
    if (!on_water && dz < 1.0) { film_here = film_on(P, n_up, seen.kind); }
    if (dz < 1.0 && t_scene < splash_d && n_up.y > 0.45 && (dbg & 2u) == 0u && (on_water || !drowned)
        && film_here > 0.00002) {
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
                let cell_open = open_at((vec2<f32>(f32(cx), f32(cz)) + 0.5) * CELL);
                for (var k = k1 - 3; k <= k1; k = k + 1) {
                    let n = cell_count_open(cx, cz, k, cell_open);
                    for (var j = 0u; j < n; j = j + 1u) {
                        let pt = imp_pos_tau(cx, cz, k, j);
                        if (pt.tau <= 0.0 || pt.tau > 0.25) { continue; }
                        let m = imp_finish(pt, P, n_up, deep, plane_y, film_here);
                        if (m.tau > 6.0 * m.ct + 0.03) { continue; }
                        // Crown / jet: bounded sphere trace.
                        let cw_now = crown(m);
                        let jh_now = jet_h(m);
                        if (cw_now.h > 0.02 * m.d || jh_now > 0.05 * m.d) {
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
                                    if (t >= t1) { break; }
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
                                        let a = clamp(f + edge * 0.10, 0.0, 0.6);
                                        let c = (sky(reflect(rd, nn)) * f + rf.sky_h.rgb * edge * 0.03 + vec3<f32>(spec) * 0.5) / max(a, 1e-3);
                                        best_t = t;
                                        best_c = min(c, vec3<f32>(1.5));
                                        // The sheet is thinner than a pixel from a step away.
                                        best_a = a * clamp(cw_now.th / (pix * t), 0.0, 1.0);
                                        break;
                                    }
                                    t = t + max(dd * 0.9, 1e-5);
                                }
                            }
                        }
                        // Spray: finger-tip beads after pinch-off, and the
                        // prompt corona of tiny droplets.
                        if (m.nf > 0.5 && (dbg & 4u) == 0u && m.tau > 0.75 * m.cht) {
                            let max_age = min(m.tau - 0.75 * m.cht, select(0.07, 0.35, m.deep));
                            let sp_max = 0.24 * m.u + 0.25;
                            let spray_c = m.p + vec3<f32>(0.0, 0.5 * m.chh, 0.0);
                            let spray_r = 2.0 * m.chh + 3.5 * m.d + sp_max * max_age + 0.5 * (sp_max + G * max_age) * shutter;
                            if (ray_hits_sphere_before(ro, rd, spray_c, spray_r, best_t)) {
                                let nf = u32(m.nf);
                                for (var f_i = 0u; f_i < nf; f_i = f_i + 1u) {
                                    let fp = finger(m, f_i);
                                    let age = m.tau - fp.w;
                                    if (age <= 0.0 || age > select(0.07, 0.35, m.deep)) { continue; }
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
                                        best_a = hit.y;
                                    }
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
                    if (cell_min_dist_sq(hp.xz, cx, cz) >= 0.155 * 0.155) { continue; }
                    let cell_open = open_at((vec2<f32>(f32(cx), f32(cz)) + 0.5) * CELL);
                    for (var k = k1 - 10; k <= k1; k = k + 1) {
                        let n = cell_count_open(cx, cz, k, cell_open);
                        for (var j = 0u; j < n; j = j + 1u) {
                            let pt = imp_pos_tau(cx, cz, k, j);
                            if (pt.tau <= 0.0) { continue; }
                            let dxz = hp.xz - pt.xz;
                            let r2 = dot(dxz, dxz);
                            if (r2 >= 0.155 * 0.155) { continue; }
                            let m = imp_finish(pt, P, n_up, true, wy, 1.0);
                            let rho = sqrt(r2);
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
        // The level has already drawn this water, so add only what the ripples change: the
        // sky they turn towards us, and close up the bed they bend. Nothing is painted over,
        // so there is no edge where the rings fade out.
        let f0 = fresnel(dot(-rd, vec3<f32>(0.0, 1.0, 0.0)));
        let r0 = sky(reflect(rd, vec3<f32>(0.0, 1.0, 0.0)));
        var delta = f * refl - f0 * r0;
        var still = f0 * r0 + vec3<f32>(0.03, 0.06, 0.06);
        if (close) {
            let clear = exp(-max(t_bed - t_scene, 0.0) * vec3<f32>(1.6, 0.7, 0.6)) * smoothstep(3.0, 2.0, t_scene);
            let bed0 = scene_at(uv) * clear;
            let bed1 = scene_at(uv + n_w.xz * vec2<f32>(0.06, -0.06)) * clear;
            delta = delta + (1.0 - f) * bed1 - (1.0 - f0) * bed0;
            still = still + (1.0 - f0) * bed0;
        }
        let fade = smoothstep(ripple_d, ripple_d * 0.6, t_scene) * calm;
        let grey = vec3<f32>(0.3, 0.6, 0.1);
        let lum = dot(delta, grey);
        if (lum >= 0.0) {
            acc.c = acc.c + (1.0 - acc.a) * max(delta, vec3<f32>(0.0)) * fade;
        } else {
            over(&acc, vec3<f32>(0.0), clamp(-lum / dot(still, grey), 0.0, 0.6) * fade);
        }
        water_done = true;
    }

    // ---- wet surfaces: the level's own colour, darkened, sheened and mirrored by the
    // shared wetness model (foreplay-wetness), behind everything drawn above.
    if (rf.wet_a.w > 0.5 && dz < 1.0 && !on_water && !water_done && (dbg & 16u) == 0u) {
        let wet = wet_surface(P, n_s, seen, rd, uv, t_scene, pix);
        acc.c = acc.c + (1.0 - acc.a) * wet.rgb;
        acc.a = acc.a + (1.0 - acc.a) * wet.a;
    }
    return vec4<f32>(acc.c, acc.a);
}

// An sRGB target already reads and writes linear light; a plain one stores display values.
fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return select(pow(x, vec3<f32>(2.2)), x, rf.sky_h.w > 0.5);
}
fn to_display(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return select(pow(x, vec3<f32>(1.0 / 2.2)), x, rf.sky_h.w > 0.5);
}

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
    let open = mix(mix(fract(a00.w), fract(a10.w), t.x), mix(fract(a01.w), fract(a11.w), t.x), t.y);
    return vec4<f32>(m.x, m.y, near.z, floor(near.w) + min(open, 0.99));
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

// Ripples on a puddle from the same impacts the splash pass draws (gradient of height).
fn puddle_ripples(p: vec3<f32>, foot: f32) -> vec2<f32> {
    if (rf.flux.x + rf.flux.z <= 0.0) { return vec2<f32>(0.0); }
    let ic = vec2<i32>(floor(p.xz / CELL));
    let k1 = i32(floor(rf.eye.w / SLOT));
    var g = vec2<f32>(0.0);
    for (var dzc = -1; dzc <= 1; dzc = dzc + 1) {
        for (var dxc = -1; dxc <= 1; dxc = dxc + 1) {
            let cx = ic.x + dxc;
            let cz = ic.y + dzc;
            if (cell_min_dist_sq(p.xz, cx, cz) >= 0.155 * 0.155) { continue; }
            let cell_open = open_at((vec2<f32>(f32(cx), f32(cz)) + 0.5) * CELL);
            for (var k = k1 - 8; k <= k1; k = k + 1) {
                let n = cell_count_open(cx, cz, k, cell_open);
                for (var j = 0u; j < n; j = j + 1u) {
                    let pt = imp_pos_tau(cx, cz, k, j);
                    if (pt.tau <= 0.0) { continue; }
                    let dxz = p.xz - pt.xz;
                    let r2 = dot(dxz, dxz);
                    if (r2 >= 0.155 * 0.155) { continue; }
                    let m = imp_finish(pt, p, vec3<f32>(0.0, 1.0, 0.0), true, p.y, 1.0);
                    let rho = sqrt(r2);
                    let sv = surf_one(m, rho, true, foot);
                    g = g + sv.y * dxz / max(rho, 1e-5);
                }
            }
        }
    }
    return g;
}

// Weathered rock half repels water: its pores darken it only partly.
fn wet_stone(c: vec3<f32>, sat: f32) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(mix(vec3<f32>(l), c, 1.0 + 0.2 * sat), vec3<f32>(0.0)) * mix(1.0, 0.52, wet_damp(sat, 4.0));
}

struct Seen {
    n: vec3<f32>,     // shaded normal, with the surface's own relief
    geo: vec3<f32>,   // smooth normal of the shape
    kind: u32,        // SOIL.., 0 = the level does not say
};
fn oct_out(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}
fn receive(px: vec2<i32>) -> Seen {
    var o: Seen;
    o.n = vec3<f32>(0.0, 1.0, 0.0);
    o.geo = o.n;
    o.kind = 0u;
    let dims = vec2<i32>(textureDimensions(receiver));
    if (any(px >= dims)) { return o; }
    let r = textureLoad(receiver, px, 0);
    if (r.w < 0.5) { return o; }
    let q = u32(r.z);
    o.n = oct_out(r.xy);
    o.geo = oct_out(vec2<f32>(f32(q & 4095u), f32(q >> 12u)) / 4095.0 * 2.0 - 1.0);
    o.kind = u32(r.w + 0.5);
    return o;
}

fn vnoise(p: vec2<f32>) -> f32 {
    let b = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(h1(hcell(b.x, b.y, 7)), h1(hcell(b.x + 1, b.y, 7)), u.x),
               mix(h1(hcell(b.x, b.y + 1, 7)), h1(hcell(b.x + 1, b.y + 1, 7)), u.x), u.y);
}

// Depth (m) of standing water at a point of ground that carries `film` metres of water it
// cannot hold. The ground has hollows RELIEF deep; the water lies in the lowest of them, up
// to the level at which its volume is exactly `film` per square metre.
const RELIEF: f32 = 0.014;
fn puddle_depth(xz: vec2<f32>, film: f32) -> f32 {
    if (film <= 0.0) { return 0.0; }
    let level = select(sqrt(2.0 * RELIEF * film), film + 0.5 * RELIEF, film > 0.5 * RELIEF);
    let bump = clamp(0.62 * vnoise(xz * 2.7) + 0.28 * vnoise(xz * 9.1) + 0.10 * vnoise(xz * 31.0), 0.0, 1.0);
    // Stretch the sum of noises to an even spread of heights.
    return level - RELIEF * smoothstep(0.2, 0.8, bump);
}

// Water (m) a falling drop meets at this spot.
fn film_on(p: vec3<f32>, n: vec3<f32>, kind: u32) -> f32 {
    if (rf.wet_a.w < 0.5) { return 0.0; }
    if (kind == LEAF) { return rf.wet_b.x; }
    if (kind == WOOD) { return 0.0; }
    if (kind == ROCK) { return 0.00012 * smoothstep(0.3, 0.8, rf.flux.w); }
    let w = wet_at(p.xz);
    if (w.z < -1.0e8 || abs(p.y - w.z) > 0.5) { return 0.0; }
    let hold = select(0.0008, 0.0002, kind == PAVED);
    return max(puddle_depth(p.xz, w.y - hold), select(0.0, min(w.y, hold), kind == PAVED));
}

// ------------------------------------------------------------------ beads
struct Drop {
    cover: f32,        // 0..1 of the pixel under a bead
    h: f32,            // water depth here (m)
    tilt: vec3<f32>,   // slope of the bead's surface, along the rock (dh/dx)
    top: vec3<f32>,    // where a pool's level top faces, times how much of a pool it is
    side: vec3<f32>,   // from the bead's middle to here, in radii
    streak: f32,       // 0..1 fresh wet streak
    big: f32,          // 0..1 how well the pixel grid resolves it
    a: f32,        // footprint radius (m)
    shade: f32,        // 0..1 shadow a bead throws next to itself
};
fn bead_bucket(c: vec3<i32>) -> u32 {
    let h = pcg(u32(c.x) * 73856093u ^ pcg(u32(c.z) * 19349663u ^ pcg(u32(c.y) * 83492791u)));
    return h & 65535u;
}
fn bead_at(pw: vec3<f32>, n: vec3<f32>, light: vec3<f32>, foot: f32) -> Drop {
    var o: Drop;
    o.cover = 0.0; o.h = 0.0; o.streak = 0.0; o.shade = 0.0;
    o.big = 0.0; o.a = 0.0;
    o.tilt = vec3<f32>(0.0); o.top = vec3<f32>(0.0); o.side = vec3<f32>(0.0);
    if (rf.bead.w < 0.5) { return o; }
    let p = pw - rf.bead.xyz;
    let b = bead_bucket(vec3<i32>(floor(p / 0.016)));
    let lo = bead_start[b];
    let hi = min(bead_start[b + 1u], lo + 96u);
    let lt = light - n * dot(light, n);
    for (var i = lo; i < hi; i = i + 1u) {
        let r0 = beads[3u * i];
        let r1 = beads[3u * i + 1u];
        if (r0.w < 0.0) {
            // A streak: a wet band from a to b.
            let ab = r1.xyz - r0.xyz;
            let q = clamp(dot(p - r0.xyz, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
            let off = p - r0.xyz - ab * q;
            let edge = 1.0 - smoothstep(0.75, 1.1, length(off) / -r0.w);
            o.streak = max(o.streak, edge * smoothstep(0.0, 0.5, r1.w));
            continue;
        }
        let a = r0.w;
        let d = p - r0.xyz;
        let up = dot(d, n);
        let r2 = beads[3u * i + 2u];
        if (abs(up) > a + 0.002) { continue; }
        let t = d - n * up;
        let v = bead_shape(t, r0, r1.xyz, n);
        let rho = length(v);
        // Specks sink into the grain of the stone; beads near a pixel in size melt away.
        let fine = clamp(a / foot - 0.6, 0.0, 1.0) * smoothstep(0.0007, 0.0016, a);
        if (rho < 1.0 + 0.5 * foot / a) {
            // Cap for a small bead, a flat pool with a round shoulder for a large one.
            let m = max(2.0, 1.1 * a / r1.w);
            let q = min(rho, 0.999);
            // A pool's top is level: it is shallower where the rock rises into it.
            let h = r1.w * (1.0 - pow(q, m)) - r2.w * dot(d, r2.xyz);
            if (h > o.h) {
                o.h = h;
                o.big = clamp(a / (4.0 * foot), 0.0, 1.0);
                o.cover = clamp((1.0 - rho) * a / foot + 0.5, 0.0, 1.0) * fine * mix(1.0, clamp(h / 0.00012, 0.0, 1.0), r2.w);
                o.top = r2.xyz * r2.w;
                o.tilt = -(v / max(rho, 1e-4)) * r1.w * m * pow(q, m - 1.0) / a;
                o.side = v;
                o.a = a;
            }
        }
        // The shadow lies on the side away from the light.
        let away = length(t + lt * 0.35 * a) / a;
        let dark = (1.0 - smoothstep(0.8, 1.45, away)) * fine;
        o.shade = max(o.shade, dark);
    }
    return o;
}

// What wet things mirror, linear. `blur` 0 = a true mirror (beads, puddles), which sees the
// single gaps in the canopy; 1 = a rough skin of water, which sees their average.
// Height of the water standing over the point `p` of a surface facing `n`; 0 where none is.
fn bead_height(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let b = bead_bucket(vec3<i32>(floor(p / 0.016)));
    let lo = bead_start[b];
    let hi = min(bead_start[b + 1u], lo + 96u);
    var h = 0.0;
    for (var i = lo; i < hi; i = i + 1u) {
        let r0 = beads[3u * i];
        if (r0.w < 0.0) { continue; }
        let d = p - r0.xyz;
        let up = dot(d, n);
        if (abs(up) > r0.w + 0.002 || dot(d, d) > 9.0 * r0.w * r0.w) { continue; }
        let r1 = beads[3u * i + 1u];
        let rho = length(bead_shape(d - n * up, r0, r1.xyz, n));
        let r2 = beads[3u * i + 2u];
        if (rho < 1.0) { h = max(h, r1.w * (1.0 - pow(rho, max(2.0, 1.1 * r0.w / r1.w))) - r2.w * dot(d, r2.xyz)); }
    }
    return h;
}

// Place `t` along the bead's surface in its own round shape: length 1 at the rim.
fn bead_shape(t: vec3<f32>, r0: vec4<f32>, slide: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let s = length(slide);
    let e = slide / max(s, 1e-6);
    // Drawn out along its path: a round front, a longer tail.
    let u = dot(t, e);
    let side = t - e * u;
    let grow = select(1.0 + 0.3 * s, 1.0 + 2.2 * s, u < 0.0);
    let seed = u32(abs(r0.x) * 7919.0 + abs(r0.z) * 104729.0);
    let ang = atan2(dot(cross(n, e), t), u);
    // Edges pinned on rough rock are never quite round.
    let wob = 1.0 + 0.07 * sin(2.0 * ang + f32(seed & 63u)) + 0.05 * sin(3.0 * ang + f32((seed >> 6u) & 63u));
    return (e * (u / grow) + side) / (r0.w * wob);
}

// Beads stand up from the rock: where a ray that ends at `p` on the surface first enters
// one. xyz: that point's foot on the surface, w: its height above it (0 if it meets none).
fn bead_hit(p: vec3<f32>, n: vec3<f32>, rd: vec3<f32>) -> vec4<f32> {
    if (rf.bead.w < 0.5) { return vec4<f32>(p, 0.0); }
    const TOP = 0.0048;
    let rise = max(-dot(rd, n), 0.10);
    let along = -rd / rise - n;   // the foot moves this far per metre of height
    let q = p - rf.bead.xyz;
    const STEPS = 18;
    var last = TOP;
    for (var i = 1; i < STEPS; i++) {
        let z = TOP * (1.0 - f32(i) / f32(STEPS));
        if (bead_height(q + along * z, n) > z) {
            var a = z;
            var b = last;
            for (var k = 0; k < 4; k++) {
                let m = 0.5 * (a + b);
                if (bead_height(q + along * m, n) > m) { a = m; } else { b = m; }
            }
            return vec4<f32>(p + along * a, a);
        }
        last = z;
    }
    return vec4<f32>(p, 0.0);
}
fn around(r: vec3<f32>, open: f32, blur: f32) -> vec3<f32> {
    let wood = vec3<f32>(0.050, 0.066, 0.042) * (0.7 + 0.8 * max(r.y, 0.0));
    let up = max(r.y, 0.05);
    let gaps = 0.65 * vnoise(r.xz / up * 2.3 + 17.0) + 0.35 * vnoise(r.xz / up * 7.1);
    let clear = mix(smoothstep(0.62 - 0.5 * open, 0.78 - 0.5 * open, gaps), open, blur);
    return mix(wood, to_linear(sky(r)), clear * smoothstep(-0.05, 0.35, r.y));
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let z = floor(p.z);
    let f = p.z - z;
    let o = vec2<f32>(37.0, 17.0);
    return mix(vnoise(p.xy + o * z), vnoise(p.xy + o * (z + 1.0)), f * f * (3.0 - 2.0 * f));
}
// Tilt of a stone's fine grain, which the level's normals do not carry (about 2 and 6 mm).
fn grain(p: vec3<f32>, foot: f32) -> vec3<f32> {
    var g = vec3<f32>(0.0);
    var f = 170.0;
    var a = 0.30;
    for (var i = 0; i < 2; i = i + 1) {
        let w = a * clamp(0.5 / (f * foot) - 0.3, 0.0, 1.0);
        if (w > 0.0) {
            let q = p * f;
            g = g + w * (vec3<f32>(vnoise3(q), vnoise3(q.yzx + 71.0), vnoise3(q.zxy + 131.0)) - 0.5);
        }
        f = f * 2.9;
        a = a * 0.7;
    }
    return g;
}

// Returns the wet version of the level's pixel (display colour) and how much of it to use.
fn wet_surface(p: vec3<f32>, n_geo: vec3<f32>, seen: Seen, rd: vec3<f32>, uv: vec2<f32>, dist: f32, pix: f32) -> vec4<f32> {
    let w = wet_at(p.xz);
    if (w.z < -1.0e8) { return vec4<f32>(0.0); }
    let v = -rd;
    let base = to_linear(scene_at(uv));
    let gz = ground_at(p.xz);
    let above = p.y - select(w.z, gz, gz > -1.0e8);
    var kind = seen.kind;
    if (kind == 0u) {
        kind = select(select(ROCK, LEAF, base.g > base.r * 1.05 && base.g > base.b * 1.1), SOIL, above < 0.4);
    }
    if (kind > PAVED) { return vec4<f32>(0.0); }
    var geo = n_geo;
    if (dot(geo, rd) > 0.0) { geo = -geo; }
    var n = select(geo, seen.n, seen.kind != 0u);
    // Leaves have two sides; on the rest, relief that turns away is bent back to the rim.
    if (kind == LEAF) { n = n * sign(dot(n, v)); }
    if (dot(n, rd) > 0.0) { n = normalize(n - 1.05 * rd * dot(n, rd)); }
    let open = clamp(fract(w.w) / 0.99, 0.0, 1.0);
    let l = normalize(rf.sun.xyz);
    let sun_c = vec3<f32>(1.0, 0.97, 0.92) * rf.sun.w * open;
    let foot = pix * dist;
    var c = base;
    if (kind == LEAF) {
        // Waxy: no pores, so leaves barely darken. Water stands on them in beads that each
        // throw a small highlight, and the sky slides over the film at grazing angles.
        let cover = wet_film_cover(rf.wet_b.x * 2.0);
        if (cover < 0.01) { return vec4<f32>(0.0); }
        c = wet_albedo(base, 0.12 * cover, 6.0, 1.0);
        let f = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
        c = c * (1.0 - 0.5 * f * cover) + around(reflect(rd, n), open, 1.0) * f * 0.5 * cover;
        // One bead at most in each 9 mm cell, a round cap lying on the leaf.
        let g = floor(p / 0.009);
        let s = pcg(u32(i32(g.x)) * 2654435761u ^ pcg(u32(i32(g.y)) * 40503u ^ pcg(u32(i32(g.z)) * 9176u)));
        let a = 0.0010 + 0.0014 * h1(s ^ 9u) * h1(s ^ 11u) * cover;
        if (h1(s) < 0.75 * cover && dist < 6.0) {
            let at = (g + 0.5) * 0.009 + (vec3<f32>(h1(s ^ 1u), h1(s ^ 3u), h1(s ^ 7u)) - 0.5) * 0.004;
            var t = p - at;
            t = t - geo * dot(t, geo);
            let q = length(t) / a;
            let size = clamp((1.0 - q) * a / foot + 0.5, 0.0, 1.0) * clamp(a / foot - 0.6, 0.0, 1.0);
            if (size > 0.0) {
                let bn = normalize(geo + t / a * 1.1);
                let fb = 0.02 + 0.98 * pow(1.0 - max(dot(bn, v), 0.0), 5.0);
                let far = clamp(1.0 - 1.1 * dot(t / a, normalize(l + vec3<f32>(0.0, 1.5, 0.0))), 0.6, 2.2);
                let r = reflect(rd, bn);
                let drop = c * far * (1.0 - fb) + around(r, open, 0.0) * fb
                    + sun_c * pow(max(dot(r, l), 0.0), 260.0) * 6.0 * clamp(a / (4.0 * foot), 0.0, 1.0);
                c = mix(c, drop, size);
            }
        }
    } else if (kind == WOOD) {
        // Bark drinks rain and turns dark; its ridges carry a thin, broken shine.
        let sat = rf.wet_b.y;
        if (sat < 0.01) { return vec4<f32>(0.0); }
        c = wet_albedo(base, sat, 14.0, 0.66);
        let f = 0.02 + 0.6 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
        c = c + (around(reflect(rd, n), open, 1.0) * f * 0.45 + sun_c * wet_ggx(max(dot(n, normalize(v + l)), 0.0), 0.38) * 0.012) * wet_damp(sat, 6.0);
    } else if (kind == ROCK) {
        // Rock: pores darken it, and a skin of water fills its finest relief, so the shine
        // is that of a slightly smoothed surface. Over that lie beads, runners and streaks.
        let sat = rf.flux.w;
        // Close up a bead is a dome in front of the rock, not a stain on it.
        var hit = vec4<f32>(p, 0.0);
        if (foot < 0.0008) { hit = bead_hit(p, geo, rd); }
        let bead = bead_at(hit.xyz, geo, normalize(l + vec3<f32>(0.0, 1.5, 0.0)), foot);
        if (sat < 0.01 && bead.cover <= 0.0 && bead.streak <= 0.0) { return vec4<f32>(0.0); }
        // Dust, lichen and wear make some patches repel water and others drink it: there a
        // film shines.
        let repel = smoothstep(0.40, 0.58, 0.7 * vnoise3(p * 9.0) + 0.3 * vnoise3(p * 31.0));
        // Where it beads the stone itself stays half dry; the path of a runner is soaked.
        let soaked = mix(sat * mix(1.0, 0.12, repel), 1.0, bead.streak);
        c = wet_stone(base, soaked) * (1.0 - 0.52 * bead.streak);
        let film = bead.streak;
        let skin = max(mix(0.60, 0.35, repel) * smoothstep(0.35, 0.95, sat), 0.9 * film);
        let nf = normalize(mix(n, geo, 0.25 + 0.5 * bead.streak) + grain(p, foot) * 0.4 * (1.0 - bead.streak));
        let f = (0.02 + 0.60 * pow(1.0 - max(dot(nf, v), 0.0), 5.0)) * skin;
        c = c * (1.0 - f) + around(reflect(rd, nf), open, 1.0) * f
            + sun_c * wet_ggx(max(dot(nf, normalize(v + l)), 0.0), 0.22) * 0.02 * skin;
        c = c * (1.0 - 0.38 * bead.shade * (1.0 - bead.cover));
        if (bead.cover > 0.0) {
            let nb = normalize(geo * (1.0 - length(bead.top)) + bead.top - bead.tilt);
            // Through the bead: the rock beneath, shifted and enlarged by the lens.
            let into = refract(rd, nb, 1.0 / IOR);
            let z = select(bead.h, hit.w, hit.w > 0.0);
            let top = select(p - rd * (z / max(-dot(rd, geo), 0.25)), hit.xyz + geo * z, hit.w > 0.0);
            let q = top + into * (z / max(-dot(into, geo), 0.25));
            let quv = to_uv(q).xy;
            // The dome is a lens for the sun too: it gathers the light into a patch on the far
            // side of its floor and leaves the rest of the floor in shade.
            let floor_at = bead.side + (q - geo * dot(q - hit.xyz, geo) - hit.xyz) / max(bead.a, 1e-5);
            var under = wet_stone(to_linear(scene_at(quv)), 0.8);
            let lt = l - geo * dot(l, geo);
            let spot = floor_at + lt * 0.75;
            under = under * (0.42 + 2.9 * exp(-dot(spot, spot) * 5.5));
            let fb = 0.02 + 0.98 * pow(1.0 - max(dot(nb, v), 0.0), 5.0);
            let r = reflect(rd, nb);
            var drop = under * (1.0 - fb) + around(r, open, 0.0) * fb;
            drop = drop + sun_c * (pow(max(dot(r, l), 0.0), mix(300.0, 6000.0, bead.big * bead.big)) * mix(12.0, 60.0, bead.big) + pow(max(dot(r, l), 0.0), 60.0) * 0.25) * bead.big;
            c = mix(c, drop, bead.cover);
        }
    } else {
        let paved = kind == PAVED;
        var m = rf.mats[min(u32(floor(w.w)), 7u)];
        // The cell may belong to a rock that stands on this soil.
        if (kind == SOIL && m.w < 0.5) { m = rf.mats[0]; }
        let hold = select(0.0008, 0.0002, paved);
        let deep = select(0.0, puddle_depth(p.xz, w.y - hold), geo.y > 0.85);
        let pool = smoothstep(0.0, max(0.0012, 0.004 * foot / 0.004), deep);
        // Right beside a puddle the ground is full.
        let sat = max(w.x, smoothstep(-0.004, 0.0, deep) * step(0.00001, w.y - hold));
        if (sat < 0.01 && w.y < 0.00002) { return vec4<f32>(0.0); }
        c = wet_albedo(base, sat, m.x, m.y);
        // Each clod and grain wears a skin of water once the pores are nearly full.
        let skin = smoothstep(0.45, 1.0, sat) * m.z;
        let f = (0.02 + 0.60 * pow(1.0 - max(dot(n, v), 0.0), 5.0)) * skin;
        c = c * (1.0 - f) + around(reflect(rd, n), open, 1.0) * f
            + sun_c * wet_ggx(max(dot(n, normalize(v + l)), 0.0), 0.30) * 0.016 * skin;
        if (pool > 0.0) {
            var nw = vec3<f32>(0.0, 1.0, 0.0);
            if (dist < rf.sky_z.w && (u32(rf.params.w) & 1u) == 0u) {
                let g = puddle_ripples(p, foot);
                nw = normalize(vec3<f32>(-g.x, 1.0, -g.y));
            }
            // Clear brown water: the bed shows through, less with depth.
            let into = refract(rd, nw, 1.0 / IOR);
            let q = p + (into / max(-into.y, 0.3) - rd / max(-rd.y, 0.3)) * max(deep, 0.0);
            let bed = wet_albedo(to_linear(scene_at(to_uv(q).xy)), 1.0, m.x, m.y);
            let path = max(deep, 0.0) * (1.0 + 1.0 / max(-into.y, 0.3));
            let murk = exp(-path * vec3<f32>(38.0, 55.0, 85.0));
            let body = bed * murk + vec3<f32>(0.030, 0.022, 0.013) * (0.3 + 0.7 * open) * (1.0 - murk);
            let fw = 0.02 + 0.98 * pow(1.0 - max(dot(nw, v), 0.0), 5.0);
            let r = reflect(rd, nw);
            var mirror = around(r, open, 0.4);
            if (fw > 0.025 && dist < 30.0) {
                let hit = ssr(p, r);
                mirror = mix(mirror, to_linear(hit.rgb), hit.a);
            }
            let water = body * (1.0 - fw) + mirror * fw + sun_c * pow(max(dot(r, l), 0.0), 900.0) * 6.0;
            c = mix(c, water, pool);
        }
    }
    // Mist between the lens and the surface stays as it is: only what lies behind it is wet.
    let clear = exp(-0.006 * dist);
    return vec4<f32>(to_display(max(base + (c - base) * clear, vec3<f32>(0.0))), 1.0);
}
