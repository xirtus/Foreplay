// Foreplay raindrops: procedural drops, crowns, jets and ripples, ray traced.
//
// Three entry points share this file:
//   cs_height  - evaluates the liquid surface (crater + rim + ripples) of every
//                impact into a height texture, millimetres, with gradients.
//   cs_trace   - ray traces the surface, the crown/finger/jet SDFs and the
//                analytic drops (falling drops are oblate spheroids, secondary
//                droplets are spheres), with exact Snell refraction, Fresnel,
//                Beer-Lambert absorption and analytic motion blur over the
//                shutter. Writes HDR colour + view depth.
//   vs_full / fs_post - thin-lens depth of field (scatter-as-gather bokeh),
//                filmic tone map, vignette and grain.
//
// Units: metres and seconds of simulation time. y = 0 is the still surface.

struct Frame {
    cam_pos: vec4<f32>,   // xyz eye, w focus distance
    cam_fwd: vec4<f32>,   // xyz, w tan(fov_y / 2)
    cam_right: vec4<f32>, // xyz, w aspect
    cam_up: vec4<f32>,    // xyz, w coc constant in px
    time: vec4<f32>,      // sim t, shutter (sim s), frame index, event count
    scene: vec4<f32>,     // set id, film depth, exposure, max coc px
    hf: vec4<f32>,        // height field centre x, z, half extent, texel size
    res: vec4<f32>,       // width, height, 1/width, 1/height
    opts: vec4<f32>,      // grain, slow-mo factor, debug, unused
};

struct Event {
    a: vec4<f32>, // x, z, t_impact, D
    b: vec4<f32>, // vx, vy, vz, axis ratio
    c: vec4<f32>, // seed, dye, fingers, detail (LOD 0..1)
    d: vec4<f32>, // crater depth, crater time, crown height, crown time
    e: vec4<f32>, // jet height, jet time, ripple amp, rayleigh hz
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> events: array<Event>;

// Droplets precomputed once per frame (in the height pass), DPE slots per
// event: the trace then only intersects, it never re-derives them per pixel.
const DPE: u32 = 80u;
struct DropRec {
    a: vec4<f32>,   // centre, radius (0 = none)
    b: vec4<f32>,   // velocity, squash
};
@group(0) @binding(2) var<storage, read_write> drops_rw: array<DropRec>;
@group(0) @binding(3) var<storage, read> drops_ro: array<DropRec>;

fn drop_counts(e: Event) -> vec2<u32> {
    let lod = clamp(e.c.w, 0.05, 1.0);
    return vec2<u32>(u32(26.0 * lod * lod + 3.5), u32(e.c.z));
}

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const IOR: f32 = 1.333;
const G: f32 = 9.81;
const BIG: f32 = 1.0e9;
const MAX_EV: u32 = 160u;

// ---------------------------------------------------------------- hashing
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn hf1(v: u32) -> f32 { return f32(pcg(v)) * (1.0 / 4294967296.0); }
fn hash2(p: vec2<f32>) -> f32 {
    let q = vec2<u32>(bitcast<u32>(i32(floor(p.x))), bitcast<u32>(i32(floor(p.y))));
    return hf1(q.x * 1973u + pcg(q.y * 9277u + 26699u));
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn fbm(p0: vec2<f32>) -> f32 {
    var p = p0;
    var a = 0.5;
    var s = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        s = s + a * vnoise(p);
        p = p * 2.03 + vec2<f32>(17.1, 9.7);
        a = a * 0.5;
    }
    return s;
}

fn ev_seed(e: Event) -> u32 { return bitcast<u32>(e.c.x); }

// ---------------------------------------------------------------- phases
// All phase functions take tau = t - t_impact (seconds).

// Crater radius and depth.
fn crater(e: Event, tau: f32) -> vec2<f32> {
    let dmax = e.d.x;
    let tm = e.d.y;
    if (tau <= 0.0) { return vec2<f32>(0.0, 0.0); }
    let open = clamp(tau / tm, 0.0, 1.0);
    // Opening: radius ~ sqrt-law early, depth eases in.
    var depth = dmax * pow(sin(0.5 * PI * open), 0.7);
    // Collapse: from tm to 2 tm the cavity fills from the bottom up.
    let col = clamp((tau - tm) / (1.05 * tm), 0.0, 1.0);
    depth = depth * (1.0 - col * col * (3.0 - 2.0 * col));
    let r = (0.55 * e.a.w + 1.15 * dmax * sqrt(open)) * (1.0 - 0.25 * col);
    return vec2<f32>(r, depth);
}

// Crown: base radius, height, flare (outward lean), thickness, rim radius.
struct Crown {
    rb: f32,
    h: f32,
    flare: f32,
    th: f32,
    rim: f32,
    phase: f32,
};

fn crown(e: Event, tau: f32) -> Crown {
    var c: Crown;
    let d = e.a.w;
    let tp = e.d.w;
    let hmax = e.d.z;
    let cr = crater(e, tau);
    c.phase = tau / tp;
    c.rb = max(cr.x, 0.5 * d) + 0.1 * d;
    let rise = clamp(tau / tp, 0.0, 1.0);
    let fall = clamp((tau - tp) / (1.7 * tp), 0.0, 1.0);
    c.h = hmax * pow(sin(0.5 * PI * rise), 0.8) * (1.0 - fall * fall * (3.0 - 2.0 * fall));
    // The sheet leans out early and straightens / tulips as it rises.
    c.flare = 0.62 - 0.12 * rise + 0.30 * fall + select(0.0, 0.10, frame.scene.x > 0.5);
    c.th = d * (0.035 + 0.05 * fall + 0.03 * (1.0 - rise));
    c.rim = d * (0.07 + 0.06 * rise + 0.04 * fall);
    return c;
}

// Jet: height and radius of the Worthington column, and whether its top drop
// has pinched off (returns the pinch moment).
fn jet_h(e: Event, tau: f32) -> f32 {
    let jh = e.e.x;
    let jt = e.e.y;
    let tm = e.d.y;
    let t0 = 2.0 * tm;
    if (tau < t0 || jh <= 0.0) { return 0.0; }
    let up = clamp((tau - t0) / (jt - t0), 0.0, 1.0);
    let down = clamp((tau - jt) / (1.2 * (jt - t0)), 0.0, 1.0);
    return jh * sin(0.5 * PI * up) * (1.0 - down * down * (3.0 - 2.0 * down));
}

// ---------------------------------------------------------------- surface
// Height of the liquid surface (metres) from one impact at plane point p.
fn surface_one(e: Event, p: vec2<f32>, t: f32) -> f32 {
    let tau = t - e.a.z;
    if (tau <= 0.0) { return 0.0; }
    let d = e.a.w;
    let rho = length(p - e.a.xy);
    let cr = crater(e, tau);
    var h = 0.0;
    // Crater bowl (slightly parabolic, softened at the lip).
    if (cr.y > 0.0 && rho < cr.x * 1.6) {
        let q = rho / max(cr.x, 1e-5);
        let bowl = max(1.0 - q * q, 0.0);
        h = h - cr.y * pow(bowl, 0.75);
        // Raised lip where the crown sheet is rooted.
        let cw = crown(e, tau);
        let lip = exp(-pow((rho - cr.x) / (0.30 * cr.x + 0.15 * d), 2.0));
        h = h + lip * (0.22 * cr.y + 0.25 * cw.h * 0.4);
    }
    // Jet foot: a smooth mound under the Worthington column.
    let jh = jet_h(e, tau);
    if (jh > 0.0) {
        let foot = 0.9 * d + 0.25 * jh;
        h = h + 0.18 * jh * exp(-pow(rho / foot, 2.0));
    }
    // Capillary-gravity ripples leaving the collapsing cavity: a damped,
    // dispersive wavetrain. Short waves run ahead (capillary branch).
    let tm = e.d.y;
    let ts = tau - 0.5 * tm;
    if (ts > 0.0) {
        let a0 = 0.6 * e.e.z * exp(-ts / 0.13);
        let c0 = 0.24;                       // m/s, near the minimum phase speed
        let lam = 0.0045 + 0.6 * e.d.x;      // m, scales with the cavity
        let front = 1.1 * cr.x + 0.9 * d + c0 * ts;
        let x = rho - front;
        if (x < 2.0 * lam && x > -10.0 * lam) {
            let env = exp(-pow((x + 2.2 * lam) / (2.4 * lam), 2.0));
            let spread = sqrt((1.6 * d) / (rho + 1.6 * d));
            // Two components with different speeds give the dispersive look.
            let w1 = cos(TAU * (rho - 0.9 * c0 * ts) / lam);
            let w2 = 0.45 * cos(TAU * (rho - 1.35 * c0 * ts) / (0.55 * lam) + 1.3);
            h = h + a0 * env * spread * (w1 + w2);
        }
    }
    return h;
}

// Dye concentration left by the drop liquid (studio).
fn dye_one(e: Event, p: vec2<f32>, t: f32) -> f32 {
    let tau = t - e.a.z;
    if (tau <= 0.0 || e.c.y <= 0.0) { return 0.0; }
    let rho = length(p - e.a.xy);
    let cr = crater(e, tau);
    let r = max(cr.x * 0.95, 0.6 * e.a.w) + 0.02 * tau;
    return e.c.y * exp(-pow(rho / r, 2.0)) * clamp(tau / (0.3 * e.d.y), 0.0, 1.0);
}

fn ev_count() -> u32 { return min(u32(frame.time.w), MAX_EV); }

// ---------------------------------------------------------------- cs_height
@group(1) @binding(0) var hf_out: texture_storage_2d<rgba16float, write>;

// Events whose surface reach touches this 8x8 tile, built cooperatively
// once per workgroup so each texel loops only over its neighbours.
var<workgroup> tile_ev: array<u32, 160>;
var<workgroup> tile_n: atomic<u32>;

fn ev_reach(e: Event, tau: f32) -> f32 {
    return 2.6 * e.d.x + 2.0 * e.a.w + 0.27 * tau + 0.006;
}

@compute @workgroup_size(8, 8, 1)
fn cs_height(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wid: vec3<u32>) {
    let dims = textureDimensions(hf_out);
    let t = frame.time.x;
    let n = ev_count();
    if (li == 0u) { atomicStore(&tile_n, 0u); }
    workgroupBarrier();
    // Tile bounds in plane coordinates.
    let lo_uv = vec2<f32>(wid.xy * 8u) / vec2<f32>(dims);
    let hi_uv = vec2<f32>(wid.xy * 8u + 8u) / vec2<f32>(dims);
    let lo = frame.hf.xy + (lo_uv * 2.0 - 1.0) * frame.hf.z;
    let hi = frame.hf.xy + (hi_uv * 2.0 - 1.0) * frame.hf.z;
    let studio = set_id() == 0;
    for (var i = li; i < n; i = i + 64u) {
        let e = events[i];
        let tau = t - e.a.z;
        // Ripples are down to 1% by 0.6 s; the dye stays (studio).
        if (tau <= 0.0 || (tau > 0.6 && !(studio && e.c.y > 0.0))) { continue; }
        var reach = ev_reach(e, tau);
        if (studio && e.c.y > 0.0) {
            let cr = crater(e, tau);
            reach = max(reach, 3.0 * (max(cr.x * 0.95, 0.6 * e.a.w) + 0.02 * tau));
        }
        let q = clamp(e.a.xy, lo, hi);
        let dq = e.a.xy - q;
        if (dot(dq, dq) > reach * reach) { continue; }
        let k = atomicAdd(&tile_n, 1u);
        if (k < 160u) { tile_ev[k] = i; }
    }
    workgroupBarrier();
    let m = min(atomicLoad(&tile_n), 160u);
    // Droplet table: the first n*DPE invocations fill one slot each.
    let di = gid.y * dims.x + gid.x;
    if (gid.x < dims.x && di < n * DPE) {
        let ei = di / DPE;
        let idx = di % DPE;
        let e = events[ei];
        let cnt = drop_counts(e);
        var dr: Drop;
        dr.r = 0.0;
        if (idx < 2u + cnt.x + 2u * cnt.y) { dr = make_drop(e, idx, cnt.x, t); }
        drops_rw[di] = DropRec(vec4<f32>(dr.c, dr.r), vec4<f32>(dr.v, dr.squash));
    }
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let p = frame.hf.xy + (uv * 2.0 - 1.0) * frame.hf.z;
    var h = 0.0;
    var dye = 0.0;
    for (var k = 0u; k < m; k = k + 1u) {
        let e = events[tile_ev[k]];
        let tau = t - e.a.z;
        if (tau <= 0.6) {
            let r = ev_reach(e, tau);
            let dp = p - e.a.xy;
            if (dot(dp, dp) <= r * r) { h = h + surface_one(e, p, t); }
        }
        if (studio) { dye = dye + dye_one(e, p, t); }
    }
    // Stored in millimetres for f16 precision.
    textureStore(hf_out, vec2<i32>(gid.xy), vec4<f32>(h * 1000.0, 0.0, 0.0, min(dye, 1.0)));
}

// ---------------------------------------------------------------- tracing
@group(1) @binding(1) var hf_tex: texture_2d<f32>;
@group(1) @binding(2) var lin: sampler;
@group(1) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;

fn hf_sample(p: vec2<f32>) -> vec4<f32> {
    let uv = ((p - frame.hf.xy) / frame.hf.z) * 0.5 + 0.5;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let s = textureSampleLevel(hf_tex, lin, uv, 0.0);
    // Central differences over one texel give the slope.
    let du = vec2<f32>(1.0 / f32(textureDimensions(hf_tex).x), 0.0);
    let sx0 = textureSampleLevel(hf_tex, lin, uv - du.xy, 0.0).x;
    let sx1 = textureSampleLevel(hf_tex, lin, uv + du.xy, 0.0).x;
    let sz0 = textureSampleLevel(hf_tex, lin, uv - du.yx, 0.0).x;
    let sz1 = textureSampleLevel(hf_tex, lin, uv + du.yx, 0.0).x;
    let inv = 0.001 / (2.0 * frame.hf.w);
    return vec4<f32>(s.x * 0.001, (sx1 - sx0) * inv, (sz1 - sz0) * inv, s.w);
}

fn surf_h(p: vec2<f32>) -> f32 {
    let uv = ((p - frame.hf.xy) / frame.hf.z) * 0.5 + 0.5;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) { return 0.0; }
    return textureSampleLevel(hf_tex, lin, uv, 0.0).x * 0.001;
}

fn surf_normal(p: vec2<f32>) -> vec3<f32> {
    let s = hf_sample(p);
    return normalize(vec3<f32>(-s.y, 1.0, -s.z));
}

// Ray vs liquid surface (height field). Returns distance or BIG.
fn trace_surface(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> f32 {
    let top = 0.016;
    let bot = -0.016;
    // Clip to the slab the surface can occupy.
    var t0 = 0.0;
    var t1 = tmax;
    if (abs(rd.y) > 1e-6) {
        let ta = (top - ro.y) / rd.y;
        let tb = (bot - ro.y) / rd.y;
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    } else if (ro.y > top || ro.y < bot) {
        return BIG;
    }
    if (set_id() == 0) {
        // Finite studio dish: clip the ray analytically to the dish cylinder
        // so the far edge is a clean curve, not a stepping artefact.
        let R = 0.075;
        let a2 = dot(rd.xz, rd.xz);
        if (a2 > 1e-10) {
            let b2 = dot(ro.xz, rd.xz);
            let c2 = dot(ro.xz, ro.xz) - R * R;
            let disc = b2 * b2 - a2 * c2;
            if (disc <= 0.0) { return BIG; }
            let sq = sqrt(disc);
            t0 = max(t0, (-b2 - sq) / a2);
            t1 = min(t1, (-b2 + sq) / a2);
        }
    }
    if (t1 <= t0) { return BIG; }
    // Outside the height field the surface is flat.
    let lip = 2.5;  // Lipschitz bound on slope for safe stepping
    let horiz = length(rd.xz);
    var t = t0;
    var prev_t = t0;
    var prev_g = 1.0;
    for (var i = 0; i < 112; i = i + 1) {
        let p = ro + rd * t;
        let g = p.y - surf_h(p.xz);
        if (g < 0.0) {
            // Refine between prev_t and t.
            var a = prev_t;
            var b = t;
            for (var k = 0; k < 7; k = k + 1) {
                let m = 0.5 * (a + b);
                let pm = ro + rd * m;
                if (pm.y - surf_h(pm.xz) < 0.0) { b = m; } else { a = m; }
            }
            return 0.5 * (a + b);
        }
        prev_t = t;
        prev_g = g;
        let step = max(g / (abs(rd.y) + lip * horiz), 0.6 * frame.hf.w);
        t = t + step;
        if (t > t1) { break; }
    }
    return BIG;
}

// ---- SDF of the splash bodies (crown sheet, rim, fingers, jet)

fn sd_segment2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return vec2<f32>(length(pa - ba * h), h);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Finger parameters for finger index k of event e at tau: (length, radius,
// tip radius, pinch time). Deterministic per seed.
fn finger_params(e: Event, k: u32, tau: f32) -> vec4<f32> {
    let s = ev_seed(e) ^ (k * 2654435761u);
    let d = e.a.w;
    let tp = e.d.w;
    let grow = smoothstep(0.15, 0.9, tau / tp);
    let pinch = tp * (0.75 + 0.9 * hf1(s ^ 11u));
    let lr = hf1(s ^ 7u);
    var len = d * (0.2 + 1.1 * lr * lr) * grow;
    // After pinch-off the finger retracts into the rim.
    let after = clamp((tau - pinch) / (0.8 * tp), 0.0, 1.0);
    len = len * (1.0 - 0.75 * after);
    let r = d * (0.055 + 0.025 * hf1(s ^ 5u));
    let tip = select(d * (0.12 + 0.07 * hf1(s ^ 3u)), r * 1.1, tau > pinch);
    return vec4<f32>(len, r, tip, pinch);
}

// Returns distance; material id in .y (0 crown/drop liquid, 1 jet/pool liquid).
fn sd_event(e: Event, p: vec3<f32>, t: f32) -> vec2<f32> {
    let tau = t - e.a.z;
    let d = e.a.w;
    var dist = BIG;
    var mat = 0.0;
    let q = p - vec3<f32>(e.a.x, 0.0, e.a.y);
    let rho = length(q.xz);
    let phi = atan2(q.z, q.x);
    let cw = crown(e, tau);
    if (cw.h > 0.02 * d) {
        // Sheet: a leaning segment from the root on the lip to the rim.
        // Tulip profile: near vertical at the root, opening outwards at the
        // top (two segments approximate the curved generatrix).
        let root = vec2<f32>(cw.rb, -0.15 * d);
        let midp = vec2<f32>(cw.rb + 0.22 * cw.flare * cw.h, 0.55 * cw.h);
        let rimc = vec2<f32>(cw.rb + cw.flare * cw.h, cw.h);
        let pr = vec2<f32>(rho, q.y);
        let sa = sd_segment2(pr, root, midp);
        let sb = sd_segment2(pr, midp, rimc);
        var sg = vec2<f32>(sa.x, 0.55 * sa.y);
        if (sb.x < sa.x) { sg = vec2<f32>(sb.x, 0.55 + 0.45 * sb.y); }
        // Thicker at the root, thin near the rim.
        let th = cw.th * (1.6 - 0.9 * sg.y);
        var dsheet = sg.x - 0.5 * th;
        // Rim: corrugated torus (Rayleigh-Plateau on the rim).
        let nf = max(e.c.z, 1.0);
        let corr = 1.0 + 0.30 * smoothstep(0.2, 0.8, cw.phase) * cos(nf * phi + f32(ev_seed(e) & 1023u));
        let drim = length(vec2<f32>(rho, q.y) - rimc) - cw.rim * corr;
        dsheet = smin(dsheet, drim, 0.35 * cw.rim);
        dist = dsheet;
        // Fingers: angular domain repetition, one finger per cell.
        if (e.c.z > 0.5) {
            let cell = TAU / nf;
            let k = u32(floor((phi + PI) / cell + 0.5)) % u32(nf);
            let ang = f32(k) * cell - PI + (hf1(ev_seed(e) ^ (k * 97u)) - 0.5) * 0.35 * cell;
            let fp = finger_params(e, k, tau);
            if (fp.x > 0.0) {
                let dir_r = vec2<f32>(cos(ang), sin(ang));
                let base = vec3<f32>(dir_r.x * rimc.x, rimc.y, dir_r.y * rimc.x);
                // Fingers continue the sheet, bending outwards.
                let up = normalize(vec2<f32>(0.55 + 0.6 * cw.flare, 1.0));
                let fdir = normalize(vec3<f32>(dir_r.x * up.x, up.y, dir_r.y * up.x));
                let tipc = base + fdir * fp.x;
                let pa = q - base;
                let hh = clamp(dot(pa, fdir) / max(fp.x, 1e-6), 0.0, 1.0);
                let df = length(pa - fdir * fp.x * hh) - fp.y * (1.0 - 0.35 * hh);
                let dtip = length(q - tipc) - fp.z;
                dist = smin(dist, smin(df, dtip, 0.6 * fp.y), 0.5 * cw.rim);
            }
        }
    }
    // Worthington jet: surface of revolution, necking below a bulbous head.
    let jh = jet_h(e, tau);
    if (jh > 0.05 * d) {
        let jt = e.e.y;
        let y = q.y;
        let yy = clamp(y / jh, 0.0, 1.0);
        let r0 = 0.26 * d + 0.06 * jh;
        let neck = 1.0 - 0.45 * smoothstep(0.55, 0.85, yy) * smoothstep(0.5 * jt, jt, tau);
        let rj = r0 * (1.0 - 0.55 * yy) * neck + 0.04 * d;
        var dj = max(rho - rj, max(y - jh, -y - 0.3 * d));
        dj = dj * 0.8;
        let head = vec3<f32>(0.0, jh - 0.22 * d, 0.0);
        let dhead = length(q - head) - (0.30 * d + 0.05 * jh);
        dj = smin(dj, dhead, 0.25 * d);
        if (dj < dist) { mat = 1.0; }
        dist = min(dist, dj);
    }
    return vec2<f32>(dist, mat);
}

// Active SDF events for this ray (by index), filled by gather.
var<private> act: array<u32, 6>;
var<private> act_n: u32;
var<private> act_t0: f32;
var<private> act_t1: f32;

fn gather_sdf(ro: vec3<f32>, rd: vec3<f32>, t: f32, tmax: f32) {
    act_n = 0u;
    act_t0 = BIG;
    act_t1 = 0.0;
    let n = ev_count();
    for (var i = 0u; i < n; i = i + 1u) {
        let e = events[i];
        let tau = t - e.a.z;
        if (tau <= 0.0 || tau > 3.0 * e.e.y + 0.05) { continue; }
        let d = e.a.w;
        let cw = crown(e, tau);
        let jh = jet_h(e, tau);
        if (cw.h <= 0.02 * d && jh <= 0.05 * d) { continue; }
        let h_max = max(cw.h + 1.3 * d, jh + 0.6 * d);
        let r_lat = cw.rb + 0.8 * cw.h + 1.3 * d + cw.rim;
        let cy = 0.45 * h_max;
        let r = max(max(r_lat, 0.55 * h_max + 0.3 * d), jh - cy + 0.6 * d);
        let c = vec3<f32>(e.a.x, cy, e.a.y);
        let oc = ro - c;
        let b = dot(oc, rd);
        let cc = dot(oc, oc) - r * r;
        let disc = b * b - cc;
        if (disc < 0.0) { continue; }
        let sq = sqrt(disc);
        let t_enter = max(-b - sq, 0.0);
        let t_exit = -b + sq;
        if (t_exit <= 0.0 || t_enter > tmax) { continue; }
        if (act_n < 6u) {
            act[act_n] = i;
            act_n = act_n + 1u;
            act_t0 = min(act_t0, t_enter);
            act_t1 = max(act_t1, t_exit);
        }
    }
}

fn sd_scene(p: vec3<f32>, t: f32) -> vec2<f32> {
    var best = vec2<f32>(BIG, 0.0);
    for (var k = 0u; k < act_n; k = k + 1u) {
        let r = sd_event(events[act[k]], p, t);
        if (r.x < best.x) { best = r; }
    }
    return best;
}

fn sd_normal(p: vec3<f32>, t: f32, eps: f32) -> vec3<f32> {
    let e = vec2<f32>(1.0, -1.0) * eps;
    return normalize(
        e.xyy * sd_scene(p + e.xyy, t).x +
        e.yyx * sd_scene(p + e.yyx, t).x +
        e.yxy * sd_scene(p + e.yxy, t).x +
        e.xxx * sd_scene(p + e.xxx, t).x);
}

// Sphere-trace the splash bodies. Returns (t, material) or t = BIG.
fn trace_sdf(ro: vec3<f32>, rd: vec3<f32>, t: f32, tmax: f32, pix: f32) -> vec2<f32> {
    let tend = min(tmax, act_t1);
    if (act_n == 0u || act_t0 > tend) { return vec2<f32>(BIG, 0.0); }
    var s = act_t0;
    for (var i = 0; i < 96; i = i + 1) {
        let p = ro + rd * s;
        let r = sd_scene(p, t);
        let tol = max(pix * s, 2.0e-6);
        if (r.x < tol) { return vec2<f32>(s, r.y); }
        s = s + max(r.x * 0.9, 1.0e-6);
        if (s > tend) { break; }
    }
    return vec2<f32>(BIG, 0.0);
}

// March inside a liquid body to its exit point.
fn exit_sdf(ro: vec3<f32>, rd: vec3<f32>, t: f32) -> f32 {
    var s = 2.0e-5;
    for (var i = 0; i < 40; i = i + 1) {
        let p = ro + rd * s;
        let r = -sd_scene(p, t).x;
        if (r < 1.0e-6) { return s; }
        s = s + max(r * 0.9, 2.0e-6);
    }
    return s;
}

// ---- droplets (analytic, with motion blur)

struct Drop {
    c: vec3<f32>,     // centre at mid-shutter
    v: vec3<f32>,     // velocity (m/s)
    r: f32,           // horizontal radius
    squash: f32,      // vertical / horizontal axis ratio
    dye: f32,
};

struct DropHit {
    t: f32,
    cover: f32,
    n: vec3<f32>,
    c: vec3<f32>,
    r: f32,
    squash: f32,
    dye: f32,
};

// Coverage of a sphere moving linearly over the shutter, seen by the ray.
fn drop_test(ro: vec3<f32>, rd: vec3<f32>, dr: Drop, shutter: f32, pix: f32, best: ptr<function, DropHit>) {
    // Project into the plane perpendicular to the ray.
    let oc = dr.c - ro;
    let along = dot(oc, rd);
    if (along <= 0.0) { return; }
    if (along > (*best).t + dr.r) { return; }
    let c2 = oc - rd * along;
    let v2 = dr.v - rd * dot(dr.v, rd);
    let rad = dr.r + pix * along;          // pixel footprint softens the edge
    let half = 0.5 * shutter;
    // |c2 + v2 s|^2 = rad^2
    let a = dot(v2, v2);
    let b = dot(c2, v2);
    let cc = dot(c2, c2) - rad * rad;
    var s0 = -half;
    var s1 = half;
    var cover = 0.0;
    if (a < 1.0e-12) {
        if (cc > 0.0) { return; }
        cover = 1.0;
    } else {
        let disc = b * b - a * cc;
        if (disc <= 0.0) { return; }
        let sq = sqrt(disc);
        s0 = max((-b - sq) / a, -half);
        s1 = min((-b + sq) / a, half);
        if (s1 <= s0) { return; }
        cover = (s1 - s0) / max(shutter, 1.0e-9);
    }
    let sm = 0.5 * (s0 + s1);
    let cm = dr.c + dr.v * sm;
    // Soft edge from the pixel footprint (anti-aliasing).
    let dmin = length(c2 + v2 * sm);
    let edge = clamp((rad - dmin) / max(2.0 * pix * along, 1.0e-7), 0.0, 1.0);
    cover = min(cover, 1.0) * edge;
    if (cover < 0.004) { return; }
    // Exact hit on the (oblate) drop at the mid-overlap time.
    let sc = vec3<f32>(1.0, dr.squash, 1.0) * dr.r;
    let o = (ro - cm) / sc;
    let dd = rd / sc;
    let qa = dot(dd, dd);
    let qb = dot(o, dd);
    let qc = dot(o, o) - 1.0;
    let qd = qb * qb - qa * qc;
    var th: f32;
    var nn: vec3<f32>;
    if (qd > 0.0) {
        th = (-qb - sqrt(qd)) / qa;
        let ph = o + dd * th;
        nn = normalize(ph / sc);
    } else {
        // Grazing / blurred edge: use the closest-approach normal.
        th = along;
        let ph = ro + rd * along - cm;
        nn = normalize(ph - rd * dot(ph, rd) * 0.7);
    }
    if (th < (*best).t) {
        (*best).t = th;
        (*best).cover = cover;
        (*best).n = nn;
        (*best).c = cm;
        (*best).r = dr.r;
        (*best).squash = dr.squash;
        (*best).dye = dr.dye;
    }
}

// The falling primary drop of an event (before and just after contact).
fn falling_drop(e: Event, t: f32) -> Drop {
    var dr: Drop;
    let tau = t - e.a.z;
    let d = e.a.w;
    let v = e.b.xyz;
    let hit = vec3<f32>(e.a.x, 0.0, e.a.y);
    // Rayleigh n=2 oscillation of the axis ratio.
    let osc = 0.06 * sin(TAU * e.e.w * t + f32(ev_seed(e) & 255u));
    dr.squash = clamp(e.b.w + osc, 0.55, 1.05);
    var r = 0.5 * d;
    var c = hit + vec3<f32>(0.0, 0.5 * d * dr.squash, 0.0) + v * tau;
    if (tau > 0.0) {
        // Merging: the drop sinks into the surface and is gone after ~1.2 D/U.
        let m = clamp(tau * (-v.y) / (1.2 * d), 0.0, 1.0);
        r = r * (1.0 - m);
        c = hit + vec3<f32>(0.0, 0.5 * d * (1.0 - 2.0 * m), 0.0);
    }
    dr.c = c;
    dr.v = select(v, vec3<f32>(0.0, v.y * 0.3, 0.0), tau > 0.0);
    dr.r = r;
    dr.dye = e.c.y;
    return dr;
}

fn ballistic(p0: vec3<f32>, v0: vec3<f32>, s: f32) -> vec3<f32> {
    return p0 + v0 * s + vec3<f32>(0.0, -0.5 * G * s * s, 0.0);
}

// Test every droplet of event e (primary, prompt-splash mist, finger drops,
// jet head drop).
// Droplet number `idx` of event e at time t. Index ranges:
//   0                      the falling primary drop
//   1 .. 1+nm              prompt-splash mist
//   1+nm .. 1+nm+2nf       finger-tip drops (two per finger)
//   1+nm+2nf               the Worthington jet's head drop
// Returns r = 0 when that droplet does not exist at t.
fn make_drop(e: Event, idx: u32, nm: u32, t: f32) -> Drop {
    var dr: Drop;
    dr.r = 0.0;
    dr.squash = 1.0;
    dr.dye = e.c.y;
    let tau = t - e.a.z;
    let d = e.a.w;
    let u = -e.b.y;
    let seed = ev_seed(e);
    let hit = vec3<f32>(e.a.x, 0.0, e.a.y);
    let nf = u32(e.c.z);
    if (idx == 0u) {
        return falling_drop(e, t);
    }
    if (tau <= 0.0) { return dr; }
    if (idx < 1u + nm) {
        // Prompt splash: a corona of tiny, fast droplets at low elevation,
        // ejected from the contact line in the first fraction of a ms.
        let i = idx - 1u;
        let s = seed ^ (i * 0x9E3779B9u) ^ 0xA5A5u;
        let t0 = 0.00008 + 0.0004 * hf1(s ^ 1u);
        let age = tau - t0;
        let mist_life = 0.04 / (0.73 * u + 0.1);
        if (age <= 0.0 || age > mist_life) { return dr; }
        let ang = TAU * (f32(i) + hf1(s ^ 2u)) / f32(max(nm, 1u));
        let elev = 0.08 + 0.42 * hf1(s ^ 3u);
        let sp = u * (0.18 + 0.55 * hf1(s ^ 4u));
        let dirv = vec3<f32>(cos(ang) * cos(elev), sin(elev), sin(ang) * cos(elev));
        let v0 = dirv * sp + vec3<f32>(e.b.x, 0.0, e.b.z) * 0.3;
        let p0 = hit + vec3<f32>(cos(ang), 0.0, sin(ang)) * 0.55 * d + vec3<f32>(0.0, 0.05 * d, 0.0);
        dr.c = ballistic(p0, v0, age);
        if (dr.c.y < -0.0005) { return dr; }
        dr.v = v0 + vec3<f32>(0.0, -G * age, 0.0);
        dr.r = d * (0.022 + 0.035 * hf1(s ^ 5u));
        return dr;
    }
    if (idx < 1u + nm + 2u * nf) {
        let fi = idx - 1u - nm;
        let k = fi / 2u;
        let j = fi % 2u;
        let lod = clamp(e.c.w, 0.05, 1.0);
        if (hf1(seed ^ (k * 31u) ^ 0x5151u) > lod + 0.15) { return dr; }
        if (j == 1u && lod <= 0.5) { return dr; }
        let tp = e.d.w;
        let fp = finger_params(e, k, tau);
        let s = seed ^ (k * 2654435761u) ^ (j * 0x68E31DA4u);
        let tpin = fp.w + f32(j) * tp * (0.35 + 0.4 * hf1(s ^ 9u));
        let age = tau - tpin;
        if (age <= 0.0 || age > 0.35) { return dr; }
        if (j == 1u && hf1(s ^ 13u) < 0.45) { return dr; }
        // Crown state at pinch-off gives the launch point.
        let cwp = crown(e, tpin);
        let cell = TAU / f32(nf);
        let ang = f32(k) * cell - PI + (hf1(seed ^ (k * 97u)) - 0.5) * 0.35 * cell;
        let dir_r = vec2<f32>(cos(ang), sin(ang));
        let rimx = cwp.rb + cwp.flare * cwp.h;
        let up = normalize(vec2<f32>(0.55 + 0.6 * cwp.flare, 1.0));
        let fdir = normalize(vec3<f32>(dir_r.x * up.x, up.y, dir_r.y * up.x));
        let lr = hf1((seed ^ (k * 2654435761u)) ^ 7u);
        let flen = d * (0.2 + 1.1 * lr * lr);
        let p0 = hit + vec3<f32>(dir_r.x * rimx, cwp.h, dir_r.y * rimx) + fdir * flen;
        let sp = u * (0.10 + 0.14 * hf1(s ^ 21u)) + 0.15;
        let v0 = fdir * sp + vec3<f32>(dir_r.x, 0.0, dir_r.y) * 0.08;
        dr.c = ballistic(p0, v0, age);
        if (dr.c.y < -0.0003) { return dr; }
        dr.v = v0 + vec3<f32>(0.0, -G * age, 0.0);
        dr.r = d * select(0.11 + 0.06 * hf1(s ^ 23u), 0.05 + 0.03 * hf1(s ^ 23u), j == 1u);
        dr.squash = 1.0 + 0.08 * sin(TAU * 90.0 * age + f32(k));
        return dr;
    }
    // Jet head drop: pinches off near the top of the column and flies up.
    let jh_max = e.e.x;
    if (jh_max > 1.5 * d) {
        let jt = e.e.y;
        let t0 = 2.0 * e.d.y;
        let tpin = jt - 0.12 * (jt - t0);
        let age = tau - tpin;
        if (age > 0.0 && age < 0.4) {
            let jhp = jet_h(e, tpin);
            let p0 = hit + vec3<f32>(0.0, jhp + 0.15 * d, 0.0);
            let v0 = vec3<f32>(0.0, 0.32, 0.0) + vec3<f32>(e.b.x, 0.0, e.b.z) * 0.05;
            dr.c = ballistic(p0, v0, age);
            if (dr.c.y > -0.0005) {
                dr.v = v0 + vec3<f32>(0.0, -G * age, 0.0);
                dr.r = 0.36 * d;
                dr.squash = 1.0 + 0.12 * sin(TAU * 60.0 * age);
                dr.dye = 0.0;
            }
        }
    }
    return dr;
}

fn ray_hits_sphere(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32) -> bool {
    let oc = ro - c;
    let b = dot(oc, rd);
    let cc = dot(oc, oc) - r * r;
    return !(b * b - cc < 0.0 || (b > 0.0 && cc > 0.0));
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

fn drops_of_event(ro: vec3<f32>, rd: vec3<f32>, e: Event, ei: u32, t: f32, shutter: f32, pix: f32, best: ptr<function, DropHit>) {
    let tau = t - e.a.z;
    let d = e.a.w;
    let u = -e.b.y;
    let hit = vec3<f32>(e.a.x, 0.0, e.a.y);
    let lod = clamp(e.c.w, 0.05, 1.0);
    let ush = length(e.b.xyz) * shutter;
    let dbg = u32(frame.opts.z);
    let nm = u32(26.0 * lod * lod + 3.5);
    let nf = u32(e.c.z);
    // Group bounds decide which index ranges this ray needs at all.
    let mist_life = 0.04 / (0.73 * u + 0.1);
    let mist_r = 0.6 * d + (0.73 * u + 0.2) * min(max(tau, 0.0), mist_life) + ush;
    let mist_on = (dbg & 8u) == 0u && tau > 0.0 && tau < mist_life + 0.0005 && ray_hits_sphere_before(ro, rd, hit, mist_r, (*best).t);
    // Gravity moves every ballistic droplet by the same amount, so the cloud
    // is bounded by a sphere that falls with it.
    let fl_v = u * 0.24 + 0.25;
    let fl_age = max(tau - 0.75 * e.d.w, 0.0);
    let fl_c = hit + vec3<f32>(0.0, e.d.z - 0.5 * G * fl_age * fl_age, 0.0);
    let fl_r = e.a.w * 3.0 + 1.5 * e.d.z + fl_v * fl_age + ush;
    let fl_on = (dbg & 16u) == 0u && nf > 0u && lod > 0.3 && tau > 0.7 * e.d.w && ray_hits_sphere_before(ro, rd, fl_c, fl_r, (*best).t);
    let jet_on = e.e.x > 1.5 * d && tau > e.e.y * 0.8;
    // Ground projection of the ray relative to the impact (finger culling).
    let o2 = ro.xz - hit.xz;
    let pl2 = dot(rd.xz, rd.xz);
    let pn = rd.xz / sqrt(max(pl2, 1e-12));
    let fl_reach = length(fl_c.xz - hit.xz) + fl_r;
    let fl_margin = 0.12 * d + ush + 0.5 * d;
    // Walk the index ranges with one test site (keeps the shader small).
    let total = 2u + nm + 2u * nf;
    var idx = 0u;
    loop {
        if (idx >= total) { break; }
        if (idx >= 1u && idx < 1u + nm && !mist_on) { idx = 1u + nm; continue; }
        if (idx >= 1u + nm && idx < 1u + nm + 2u * nf && !fl_on) { idx = 1u + nm + 2u * nf; continue; }
        if (idx == 1u + nm + 2u * nf && !jet_on) { break; }
        if (idx == 0u && (dbg & 32u) != 0u) { idx = 1u; continue; }
        if (idx >= 1u + nm && idx < 1u + nm + 2u * nf && pl2 > 1e-8) {
            // Finger droplets fly radially along their finger's azimuth: skip
            // the finger when the ray's ground projection misses its radial
            // segment (both droplets of the finger at once).
            let k = (idx - 1u - nm) / 2u;
            let cell = TAU / f32(nf);
            let ang = f32(k) * cell - PI + (hf1(ev_seed(e) ^ (k * 97u)) - 0.5) * 0.35 * cell;
            let sd = vec2<f32>(cos(ang), sin(ang)) * fl_reach;
            let d1 = pn.x * (-o2.y) - pn.y * (-o2.x);
            let d2 = pn.x * (sd.y - o2.y) - pn.y * (sd.x - o2.x);
            if (d1 * d2 > 0.0 && min(abs(d1), abs(d2)) > fl_margin) {
                idx = 1u + nm + 2u * (k + 1u);
                continue;
            }
        }
        let rec = drops_ro[ei * DPE + idx];
        var dr: Drop;
        dr.c = rec.a.xyz;
        dr.r = rec.a.w;
        dr.v = rec.b.xyz;
        dr.squash = rec.b.w;
        dr.dye = select(e.c.y, 0.0, idx == 1u + nm + 2u * nf);
        if (dr.r > 1.0e-6) { drop_test(ro, rd, dr, shutter, pix, best); }
        // Level of detail for finger droplets: out-of-focus impacts keep one
        // droplet per finger, far ones every other finger.
        var stride = 1u;
        if (idx >= 1u + nm && idx < 1u + nm + 2u * nf) {
            stride = select(select(4u, 2u, lod >= 0.5), 1u, lod >= 0.75);
        }
        idx = idx + stride;
    }
}

fn drops_bound_hit(ro: vec3<f32>, rd: vec3<f32>, e: Event, t: f32, shutter: f32, tmax: f32) -> bool {
    let tau = t - e.a.z;
    let d = e.a.w;
    let u = -e.b.y;
    var c = vec3<f32>(e.a.x, 0.0, e.a.y);
    var r: f32;
    if (tau < 0.0) {
        // Falling drop + motion streak.
        c = c + e.b.xyz * tau;
        r = d + length(e.b.xyz) * shutter;
    } else {
        // After impact: the union of the same group spheres drops_of_event
        // uses (mist, finger cloud, jet head), so far-away rays skip it all.
        let ush = length(e.b.xyz) * shutter;
        let hit = c;
        let mist_life = 0.04 / (0.73 * u + 0.1);
        if (tau < mist_life + 0.0005) {
            let mist_r = 0.6 * d + (0.73 * u + 0.2) * tau + ush;
            if (ray_hits_sphere_before(ro, rd, hit, mist_r, tmax)) { return true; }
        }
        if (e.c.z > 0.5 && clamp(e.c.w, 0.05, 1.0) > 0.3 && tau > 0.7 * e.d.w) {
            let fl_v = u * 0.24 + 0.25;
            let fl_age = max(tau - 0.75 * e.d.w, 0.0);
            let fl_c = hit + vec3<f32>(0.0, e.d.z - 0.5 * G * fl_age * fl_age, 0.0);
            let fl_r = e.a.w * 3.0 + 1.5 * e.d.z + fl_v * fl_age + ush;
            if (fl_c.y + fl_r > -0.002 && ray_hits_sphere_before(ro, rd, fl_c, fl_r, tmax)) { return true; }
        }
        if (e.e.x > 1.5 * d && tau > e.e.y * 0.8 && tau < e.e.y + 0.4) {
            // The jet head flies at most 0.32 m/s up: it stays inside a column
            // from the pool to jet top + 6 mm.
            let top = e.e.x + 0.15 * d + 0.006;
            c = hit + vec3<f32>(0.0, 0.5 * top, 0.0);
            r = 0.5 * top + 0.5 * d + 0.02 * length(e.b.xz) + ush;
        } else {
            return false;
        }
    }
    return ray_hits_sphere_before(ro, rd, c, r, tmax);
}

// ---------------------------------------------------------------- lighting
fn set_id() -> i32 { return i32(frame.scene.x + 0.5); }

// Studio backdrop: black with a warm spotlight column, a big soft key above
// the camera and a cool rim strip behind (seen only in reflections).
fn env_studio(d: vec3<f32>) -> vec3<f32> {
    var c = vec3<f32>(0.004, 0.004, 0.006);
    // Warm spotlight column on the backdrop card behind the dish (-z from
    // the camera), brightest at the top of the frame, black at the sides.
    let back = smoothstep(0.0, 0.6, -d.z);
    let col = exp(-pow(d.x / 0.042, 2.0)) * pow(smoothstep(-0.24, 0.02, d.y), 1.6);
    c = c + vec3<f32>(1.0, 0.46, 0.10) * 0.55 * col * back;
    let halo = exp(-pow(d.x / 0.12, 2.0)) * smoothstep(-0.25, 0.10, d.y) * back;
    c = c + vec3<f32>(0.40, 0.17, 0.04) * 0.06 * halo;
    // Soft key light above and in front (large softbox).
    let key = smoothstep(0.80, 0.92, d.y) * smoothstep(-0.1, 0.4, d.z);
    c = c + vec3<f32>(1.0, 0.97, 0.92) * 3.0 * key;
    // Small hard light for crisp glints.
    let sun = normalize(vec3<f32>(0.35, 0.8, 0.45));
    c = c + vec3<f32>(1.0, 0.95, 0.85) * 40.0 * pow(max(dot(d, sun), 0.0), 500.0);
    let sun2 = normalize(vec3<f32>(-0.5, 0.7, 0.5));
    c = c + vec3<f32>(1.0, 0.97, 0.9) * 25.0 * pow(max(dot(d, sun2), 0.0), 700.0);
    // Cool rim strip behind, high.
    let rim = smoothstep(0.35, 0.6, d.y) * smoothstep(0.5, 0.85, -d.z) * exp(-pow(d.x / 0.5, 2.0));
    c = c + vec3<f32>(0.55, 0.75, 1.0) * 2.2 * rim;
    return c;
}

// Garden: overcast sky through foliage, as seen by a macro lens focused at
// 30 cm: everything far is a soft bokeh field.
fn env_garden(d: vec3<f32>) -> vec3<f32> {
    let az = atan2(d.x, -d.z);
    let el = asin(clamp(d.y, -1.0, 1.0));
    let sky = vec3<f32>(0.90, 0.93, 0.95) * 1.5;
    let leaf = vec3<f32>(0.02, 0.05, 0.02);
    let leaf2 = vec3<f32>(0.10, 0.20, 0.06);
    // Canopy density: dense near the horizon, gaps higher up.
    let uv = vec2<f32>(az * 3.0, el * 3.0);
    let n = fbm(uv * 1.3 + vec2<f32>(3.0, 1.0));
    let canopy = smoothstep(0.80, 0.50, n + 1.4 * el - 0.35);
    var c = mix(sky, mix(leaf, leaf2, fbm(uv * 2.0)), canopy);
    // Tree trunks.
    let trunk = smoothstep(0.08, 0.0, abs(fract(az * 1.1 + 0.3) - 0.5) - 0.03) * smoothstep(0.5, 0.0, el);
    c = mix(c, vec3<f32>(0.05, 0.05, 0.04), 0.8 * trunk);
    // Bokeh discs: sky gaps in the leaves, round, with a slightly bright rim.
    let g = vec2<f32>(az * 9.0, el * 9.0);
    let cell = floor(g);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let cc = cell + vec2<f32>(f32(i), f32(j));
            let h = hash2(cc + 0.5);
            if (h < 0.72) { continue; }
            let ctr = cc + vec2<f32>(hash2(cc + 7.1), hash2(cc + 3.3));
            let rr = 0.22 + 0.25 * hash2(cc + 1.7);
            let dd = length(g - ctr) / rr;
            let disc = smoothstep(1.0, 0.93, dd) * (0.85 + 0.25 * smoothstep(0.6, 0.97, dd));
            let bright = (0.4 + 1.8 * hash2(cc + 9.9)) * (0.35 + 0.65 * canopy);
            c = c + vec3<f32>(0.95, 1.0, 0.80) * disc * bright * 0.9 * smoothstep(-0.02, 0.06, el);
        }
    }
    // Below the horizon: wet ground and far bushes, dark.
    let ground = vec3<f32>(0.035, 0.04, 0.035) + vec3<f32>(0.05, 0.08, 0.04) * fbm(uv * 3.0);
    c = mix(ground, c, smoothstep(-0.06, 0.02, el));
    return c;
}

fn env(d: vec3<f32>) -> vec3<f32> {
    if (set_id() == 0) { return env_studio(d); }
    return env_garden(d);
}

fn fresnel(cosi: f32, eta: f32) -> f32 {
    // Exact dielectric Fresnel (unpolarised).
    let c = clamp(cosi, 0.0, 1.0);
    let s2 = eta * eta * (1.0 - c * c);
    if (s2 >= 1.0) { return 1.0; }
    let ct = sqrt(1.0 - s2);
    let rs = (eta * c - ct) / (eta * c + ct);
    let rp = (c - eta * ct) / (c + eta * ct);
    return 0.5 * (rs * rs + rp * rp);
}

// Studio pool: milky pink liquid. Garden: puddle over wet asphalt.
const MILK: vec3<f32> = vec3<f32>(0.92, 0.50, 0.58);
const DYE_ABS: vec3<f32> = vec3<f32>(12000.0, 5200.0, 260.0);  // 1/m: deep blue dye
const WATER_ABS: vec3<f32> = vec3<f32>(2.2, 0.9, 0.6);       // 1/m

fn asphalt(p: vec2<f32>) -> vec3<f32> {
    let n = fbm(p * 900.0);
    let grit = smoothstep(0.62, 0.75, vnoise(p * 4200.0));
    let stone = smoothstep(0.55, 0.8, vnoise(p * 1400.0 + 3.0));
    var c = vec3<f32>(0.05, 0.05, 0.048) * (0.6 + 0.8 * n);
    c = mix(c, vec3<f32>(0.20, 0.19, 0.17), 0.6 * stone);
    c = c + vec3<f32>(0.25) * grit * 0.5;
    // A fallen leaf or two near the hero.
    return c;
}

fn lambert_light(n: vec3<f32>) -> vec3<f32> {
    if (set_id() == 0) {
        // Key softbox + warm backdrop bounce.
        let key = normalize(vec3<f32>(0.1, 0.85, 0.5));
        return vec3<f32>(1.0, 0.97, 0.92) * (0.55 * max(dot(n, key), 0.0) + 0.06)
            + vec3<f32>(1.0, 0.55, 0.2) * 0.05 * max(-n.z, 0.0);
    }
    return vec3<f32>(0.9, 1.0, 0.95) * (0.5 + 0.5 * n.y) * 0.9;
}

// Shade what a secondary ray sees: the liquid surface (cheap, flat-ish) or
// the environment. Used inside drops and for refraction exits.
fn shade_far(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    if (rd.y < -1e-4) {
        let ts = (surf_h(ro.xz) * 0.0 - ro.y) / rd.y;
        if (ts > 0.0) {
            let p = ro + rd * ts;
            let hs = hf_sample(p.xz);
            let n = normalize(vec3<f32>(-hs.y, 1.0, -hs.z));
            let f = fresnel(dot(-rd, n), 1.0 / IOR);
            let refl = env(reflect(rd, n));
            var body: vec3<f32>;
            if (set_id() == 0) {
                let dyec = mix(MILK, vec3<f32>(0.02, 0.07, 0.55), hs.w * 0.9);
                body = dyec * lambert_light(n);
            } else {
                let rt = refract(rd, n, 1.0 / IOR);
                let depth = frame.scene.y;
                let tb = (depth + p.y) / max(-rt.y, 0.05);
                let pb = p + rt * tb;
                body = asphalt(pb.xz) * lambert_light(vec3<f32>(0.0, 1.0, 0.0)) * exp(-WATER_ABS * tb);
            }
            return mix(body, refl, f);
        }
    }
    return env(rd);
}

// Exact refraction through an (oblate) drop: in, out, then see the world.
fn drop_sparkle(rd: vec3<f32>, h: DropHit, pix: f32) -> vec3<f32> {
    // A sphere smaller than a few pixels still shows the lights as point
    // glints; integrated over the pixel they are what makes spray sparkle.
    let rpx = h.r / max(pix * h.t, 1e-9);
    let small = clamp((3.0 - rpx) / 2.5, 0.0, 1.0);
    if (small <= 0.0) { return vec3<f32>(0.0); }
    var lights = vec3<f32>(0.0);
    if (set_id() == 0) {
        lights = vec3<f32>(1.0, 0.95, 0.85) * 2.2;
    } else {
        lights = vec3<f32>(0.9, 1.0, 0.92) * 1.1;
    }
    return lights * small * (0.6 + 0.4 * h.cover);
}

fn shade_drop(ro: vec3<f32>, rd: vec3<f32>, h: DropHit) -> vec3<f32> {
    let p = ro + rd * h.t;
    let n = h.n;
    let cosi = dot(-rd, n);
    let f = fresnel(cosi, 1.0 / IOR);
    let refl = env(reflect(rd, n));
    if (set_id() == 0 && h.dye <= 0.0) {
        // A drop of milk (the jet's head): opaque, lit like the jet.
        let key = normalize(vec3<f32>(0.1, 0.85, 0.5));
        let sp = pow(max(dot(reflect(rd, n), key), 0.0), 80.0) * 1.5;
        return mix(MILK * lambert_light(n), refl, f) + vec3<f32>(sp);
    }
    var tr = refract(rd, n, 1.0 / IOR);
    if (dot(tr, tr) < 1e-6) { return refl; }
    // Second interface: intersect the ellipsoid from inside.
    let sc = vec3<f32>(1.0, h.squash, 1.0) * max(h.r, 1e-6);
    let o = (p - h.c) / sc;
    let dd = tr / sc;
    let qa = dot(dd, dd);
    let qb = dot(o, dd);
    let qc = dot(o, o) - 1.0;
    let qd = max(qb * qb - qa * qc, 0.0);
    let s = (-qb + sqrt(qd)) / qa;
    let p2 = p + tr * max(s, 0.0);
    let n2 = normalize((o + dd * s) / sc);
    var out = refract(tr, -n2, IOR);
    var inner = vec3<f32>(0.0);
    if (dot(out, out) < 1e-6) {
        // Total internal reflection: bounce once more and leave.
        let tr2 = reflect(tr, -n2);
        out = tr2;
        inner = env(tr2) * 0.3;
    }
    // Absorption along the path inside (dyed drops go deep blue).
    let path = length(p2 - p);
    let absorb = exp(-(WATER_ABS + DYE_ABS * h.dye) * path);
    var seen = shade_far(p2 + out * 1e-5, out) * absorb + inner;
    if (set_id() == 0 && h.dye > 0.0) {
        // Dyed liquid glows with the key light it scatters (as the sheet),
        // plus the softbox highlight that makes a bead read wet.
        let sc = 1.0 - exp(-3000.0 * path * h.dye);
        seen = seen + vec3<f32>(0.02, 0.10, 0.75) * (lambert_light(n) + vec3<f32>(0.08)) * sc * 0.9;
        let key = normalize(vec3<f32>(0.1, 0.85, 0.5));
        seen = seen + vec3<f32>(1.0, 0.97, 0.92) * pow(max(dot(reflect(rd, n), key), 0.0), 80.0) * 2.0;
    }
    return mix(seen, refl, f);
}

struct Hit {
    t: f32,
    kind: i32,   // 0 none, 1 surface, 2 sdf
    mat: f32,
};

fn shade_surface(ro: vec3<f32>, rd: vec3<f32>, p: vec3<f32>, t: f32) -> vec3<f32> {
    let hs = hf_sample(p.xz);
    let n = normalize(vec3<f32>(-hs.y, 1.0, -hs.z));
    let cosi = dot(-rd, n);
    let f = fresnel(cosi, 1.0 / IOR);
    // Reflection: the splash bodies and droplets mirror in the pool.
    let rr = reflect(rd, n);
    var refl = env(rr);
    let ro2 = p + n * 1e-5;
    var rh = vec2<f32>(BIG, 0.0);
    if ((u32(frame.opts.z) & 1u) == 0u) {
        gather_sdf(ro2, rr, t, 0.05);
        rh = trace_sdf(ro2, rr, t, 0.05, 0.002);
    }
    if (rh.x < BIG * 0.5) {
        let ph = ro2 + rr * rh.x;
        let nh = sd_normal(ph, t, 2.0e-5);
        let fr = fresnel(dot(-rr, nh), 1.0 / IOR);
        var body: vec3<f32>;
        if (set_id() == 0) {
            body = select(vec3<f32>(0.06, 0.16, 0.75), MILK, rh.y > 0.5) * lambert_light(nh);
        } else {
            body = shade_far(ph, refract(rr, nh, 1.0 / IOR));
        }
        refl = mix(body, env(reflect(rr, nh)), fr);
    }
    var body: vec3<f32>;
    if (set_id() == 0) {
        // Milk: strongly scattering, so treat as a diffuse body with a hint of
        // wrap; dye tints it blue where the drop liquid lies.
        let dyec = mix(MILK, vec3<f32>(0.02, 0.07, 0.55), hs.w * 0.9);
        let wrap = lambert_light(normalize(n + vec3<f32>(0.0, 0.3, 0.0)));
        body = dyec * wrap;
        // Ambient occlusion inside the crater.
        let occl = clamp(1.0 + p.y * 120.0, 0.35, 1.0);
        body = body * occl;
        // Milk has a slightly hazy surface: keep its body visible at grazing.
        return mix(body, refl, f * 0.5);
    } else {
        let rt = refract(rd, n, 1.0 / IOR);
        let depth = frame.scene.y;
        let tb = (depth + p.y) / max(-rt.y, 0.05);
        let pb = p + rt * tb;
        // Caustic-ish modulation from the surface curvature above.
        let curv = hs.y * hs.y + hs.z * hs.z;
        body = asphalt(pb.xz) * lambert_light(vec3<f32>(0.0, 1.0, 0.0)) * (1.0 + 2.0 * curv) * exp(-WATER_ABS * tb);
    }
    return mix(body, refl, f);
}

fn cw_th_guess() -> f32 { return 0.00015; }

fn shade_sdf(ro: vec3<f32>, rd: vec3<f32>, p: vec3<f32>, mat: f32, t: f32) -> vec3<f32> {
    let n = sd_normal(p, t, 1.5e-5);
    let cosi = dot(-rd, n);
    let f = fresnel(cosi, 1.0 / IOR);
    let refl = env(reflect(rd, n));
    let tr = refract(rd, n, 1.0 / IOR);
    if (set_id() == 0 && mat > 0.5) {
        // Jet of milk: opaque, lit, dyed at its head by the drop liquid.
        let headdye = smoothstep(0.6, 1.0, clamp(p.y / 0.012, 0.0, 1.0));
        let c = mix(MILK, vec3<f32>(0.08, 0.35, 0.45), headdye * 0.6) * lambert_light(n);
        return mix(c, refl, f);
    }
    // Thin dyed sheet. A sheet a fraction of a millimetre thick shifts the
    // view ray but barely bends it, so transmission goes straight through:
    // that keeps the crown clear (no refracted stripes of the far wall).
    let dye = select(0.0, 1.0, set_id() == 0);
    let kab = WATER_ABS + DYE_ABS * dye;
    let s1 = min(exit_sdf(p, rd, t), 6.0 * cw_th_guess());
    var tsum = s1;
    var behind: vec3<f32>;
    let ro3 = p + rd * (s1 + 3e-5);
    gather_sdf(ro3, rd, t, 0.03);
    let far = trace_sdf(ro3, rd, t, 0.03, 0.001);
    var refl2 = vec3<f32>(0.0);
    if (far.x < BIG * 0.5) {
        // The far wall of the crown: its own Fresnel reflection, then through.
        let p3 = ro3 + rd * far.x;
        let n3 = sd_normal(p3, t, 1.5e-5);
        let f3 = fresnel(abs(dot(rd, n3)), 1.0 / IOR);
        let s2 = min(exit_sdf(p3, rd, t), 6.0 * cw_th_guess());
        tsum = tsum + s2;
        refl2 = env(reflect(rd, n3)) * f3 * exp(-kab * s1);
        behind = shade_far(p3 + rd * (s2 + 3e-5), rd) * (1.0 - f3);
    } else {
        behind = shade_far(p + rd * (s1 + 1e-5), rd);
    }
    var c = behind * exp(-kab * tsum) + refl2;
    if (set_id() == 0) {
        // The dyed liquid scatters a little of the key light forward and
        // back: enough to read deep blue against the black card.
        let sc = 1.0 - exp(-3000.0 * tsum);
        c = c + vec3<f32>(0.02, 0.10, 0.75) * (lambert_light(n) + vec3<f32>(0.08)) * sc * 0.9;
    }
    // Light piping along the thick rim and finger tips.
    let edge = pow(1.0 - abs(cosi), 4.0);
    c = c + vec3<f32>(0.5, 0.65, 1.0) * edge * 0.08;
    if (set_id() == 0) {
        // Softbox highlight: the glossy streaks that model the sheet's curve.
        let key = normalize(vec3<f32>(0.1, 0.85, 0.5));
        let sp = pow(max(dot(reflect(rd, n), key), 0.0), 60.0);
        c = c + vec3<f32>(1.0, 0.97, 0.92) * sp * 1.6;
    }
    return mix(c, refl, f);
}

@compute @workgroup_size(8, 8, 1)
fn cs_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_out);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let px = vec2<f32>(gid.xy) + 0.5;
    let ndc = vec2<f32>(px.x / f32(dims.x) * 2.0 - 1.0, 1.0 - px.y / f32(dims.y) * 2.0);
    let th = frame.cam_fwd.w;
    let aspect = frame.cam_right.w;
    let ro = frame.cam_pos.xyz;
    let rd = normalize(frame.cam_fwd.xyz + frame.cam_right.xyz * ndc.x * th * aspect + frame.cam_up.xyz * ndc.y * th);
    let pix = 2.0 * th / f32(dims.y);  // radians per pixel
    let t = frame.time.x;
    let shutter = frame.time.y;

    // Primary: liquid surface and splash bodies.
    var hit: Hit;
    hit.t = BIG;
    hit.kind = 0;
    let ts = trace_surface(ro, rd, 2.0);
    if (ts < hit.t) { hit.t = ts; hit.kind = 1; }
    let sdf_tmax = min(hit.t, 2.0);
    gather_sdf(ro, rd, t, sdf_tmax);
    if ((u32(frame.opts.z) & 4u) != 0u) { act_n = 0u; }
    let sd = trace_sdf(ro, rd, t, sdf_tmax, pix * 0.5);
    if (sd.x < hit.t) { hit.t = sd.x; hit.kind = 2; hit.mat = sd.y; }

    var col: vec3<f32>;
    var depth = 10.0;
    if (hit.kind == 1) {
        let p = ro + rd * hit.t;
        col = shade_surface(ro, rd, p, t);
        depth = hit.t * dot(rd, frame.cam_fwd.xyz);
    } else if (hit.kind == 2) {
        let p = ro + rd * hit.t;
        col = shade_sdf(ro, rd, p, hit.mat, t);
        depth = hit.t * dot(rd, frame.cam_fwd.xyz);
    } else {
        col = env(rd);
    }

    // Droplets in front, blended by their shutter coverage.
    var best: DropHit;
    best.t = hit.t;
    best.cover = 0.0;
    let n = ev_count();
    for (var i = 0u; i < select(n, 0u, (u32(frame.opts.z) & 2u) != 0u); i = i + 1u) {
        let e = events[i];
        if (!drops_bound_hit(ro, rd, e, t, shutter, best.t)) { continue; }
        drops_of_event(ro, rd, e, i, t, shutter, pix * 0.5, &best);
    }
    if (best.cover > 0.0) {
        var dc = vec3<f32>(1.0, 0.0, 0.0);
        if ((u32(frame.opts.z) & 64u) == 0u) { dc = shade_drop(ro, rd, best) + drop_sparkle(rd, best, pix); }
        col = mix(col, dc, best.cover);
        if (best.cover > 0.5) { depth = best.t * dot(rd, frame.cam_fwd.xyz); }
    }
    col = col * frame.scene.z;
    textureStore(hdr_out, vec2<i32>(gid.xy), vec4<f32>(min(col, vec3<f32>(6.0e4)), depth));
}

// ---------------------------------------------------------------- post
@group(1) @binding(4) var hdr_in: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> VsOut {
    var o: VsOut;
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

fn coc_px(z: f32) -> f32 {
    let zf = frame.cam_pos.w;
    return min(frame.cam_up.w * abs(z - zf) / max(z, 1e-4), frame.scene.w);
}

// AgX-like filmic curve (Troy Sobotka's AgX, fitted polynomial).
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(c: vec3<f32>) -> vec3<f32> {
    let m = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let mi = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    let minev = -12.47393;
    let maxev = 4.026069;
    var v = m * max(c, vec3<f32>(1e-10));
    v = clamp(log2(v), vec3<f32>(minev), vec3<f32>(maxev));
    v = (v - minev) / (maxev - minev);
    v = agx_contrast(v);
    v = mi * v;
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_post(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hdr_in));
    let pc = in.uv * dims;
    let ip = vec2<i32>(clamp(pc, vec2<f32>(0.0), dims - 1.0));
    let centre = textureLoad(hdr_in, ip, 0);
    let cr = coc_px(centre.w);
    // Scatter-as-gather bokeh: every sample whose own circle of confusion
    // reaches this pixel contributes; foreground blur spills over background.
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    var glow = vec3<f32>(0.0);
    var gsum = 0.0;
    let maxr = frame.scene.w;
    let taps = 96;
    let ga = 2.39996323;
    // Interleaved gradient noise: a tiny rotation that the eye reads as film,
    // not as speckle.
    let ign = fract(52.9829189 * fract(0.06711056 * pc.x + 0.00583715 * pc.y));
    let rot = (ign - 0.5) * 0.35;
    for (var i = 0; i < taps; i = i + 1) {
        let fi = f32(i) + 0.5;
        let r = sqrt(fi / f32(taps)) * maxr;
        let a = fi * ga + rot;
        let off = vec2<f32>(cos(a), sin(a)) * r;
        let sp = vec2<i32>(clamp(pc + off, vec2<f32>(0.0), dims - 1.0));
        let s = textureLoad(hdr_in, sp, 0);
        let cs = coc_px(s.w);
        // The sample covers us if its CoC radius >= distance. Background
        // samples cannot spill over a sharper foreground pixel.
        let reach = min(cs, select(cs, cr, s.w > centre.w + 0.002));
        var w = smoothstep(r - 1.0, r + 0.5, reach + 0.5);
        // Energy conservation: a large circle spreads its light thinner.
        w = w / max(reach * reach, 1.0);
        acc = acc + s.rgb * w;
        wsum = wsum + w;
        // Bloom: bright highlights glow (lens veiling glare), Gaussian.
        let gw = exp(-r * r / (2.0 * 0.16 * maxr * maxr));
        glow = glow + max(s.rgb - vec3<f32>(1.2), vec3<f32>(0.0)) * gw;
        gsum = gsum + gw;
    }
    // Always include the centre.
    let wc = 1.0 / max(cr * cr, 1.0);
    acc = acc + centre.rgb * wc;
    wsum = wsum + wc;
    var c = acc / max(wsum, 1e-6) + 0.35 * glow / max(gsum, 1e-6);
    // Vignette (macro lenses vignette a little at close focus).
    let q = in.uv - 0.5;
    c = c * (1.0 - 0.35 * dot(q, q) * 2.0);
    var o = agx(c);
    // Film grain.
    let g = hf1(u32(pc.x) * 7919u + u32(pc.y) * 104729u + u32(frame.time.z) * 15485863u) - 0.5;
    o = clamp(o + g * frame.opts.x, vec3<f32>(0.0), vec3<f32>(1.0));
    if (frame.opts.w > 0.5) {
        // sRGB render target: the GPU re-encodes, so hand it linear values.
        o = pow(o, vec3<f32>(2.2));
    }
    return vec4<f32>(o, 1.0);
}
