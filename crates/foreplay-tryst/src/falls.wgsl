// SPDX-License-Identifier: MPL-2.0
// Tryst falls: white, aerated sheets of falling water (appended to frame.wgsl).
//
// Everything on a sheet is a function of where along the lip the water left (metres) and when
// it left (`time - tau`). That pattern then falls with the water, so strands stretch as they
// speed up, exactly as much as free fall stretches them, and no texture has to scroll.

struct FallsParams {
    shadow_mat: mat4x4f,
    // x layers, y columns, z rows, w 1 if the shadow map is on
    grid: vec4u,
    // linear depth = y / (d + x); z soft contact (m), w shadow bias
    depth: vec4f,
    // x opacity, y gravity, z breakup, w brightness
    look: vec4f,
    // x 1 if `behind_color` holds the scene without the water; y 0 clumps .. 1 long strands;
    // z 1 smooth clear water, poured
    more: vec4f,
};
struct Lip {
    pos_flux: vec4f,
    vel_tau: vec4f,
    // outward x, outward z, width, how white the water already is at the lip (0..1)
    shape: vec4f,
};

@group(0) @binding(0) var<uniform> f: TrystFrame;
@group(0) @binding(1) var<uniform> p: FallsParams;
@group(0) @binding(2) var<storage, read> lips: array<Lip>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var sun_map: texture_depth_2d;
@group(0) @binding(5) var sun_cmp: sampler_comparison;
@group(0) @binding(6) var behind_color: texture_2d<f32>;

fn h2(q: vec2f) -> f32 {
    var a = fract(vec3f(q.xyx) * 0.1031);
    a += dot(a, a.yzx + 33.33);
    return fract((a.x + a.y) * a.z);
}
fn noise(q: vec2f) -> f32 {
    let i = floor(q);
    let t = fract(q);
    let u = t * t * (3.0 - 2.0 * t);
    return mix(mix(h2(i), h2(i + vec2f(1.0, 0.0)), u.x), mix(h2(i + vec2f(0.0, 1.0)), h2(i + vec2f(1.0, 1.0)), u.x), u.y);
}
// One octave that settles to its mean once it is finer than a pixel (`w` = pixel size in the
// same units as `q` before scaling).
fn octave(q: vec2f, scale: vec2f, w: vec2f) -> f32 {
    let fine = max(w.x * scale.x, w.y * scale.y);
    return mix(noise(q * scale), 0.5, smoothstep(0.35, 0.9, fine));
}

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    // lateral metres, time the water left the lip, signed position across the lip, tau
    @location(2) flow: vec4f,
    // layer 0..1, flux, tau of the impact, whiteness at the lip
    @location(3) @interpolate(flat) lip: vec4f,
};

@vertex
fn vs_falls(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let layers = p.grid.x;
    let lip = lips[ii / layers];
    let layer = f32(ii % layers) / max(f32(layers) - 1.0, 1.0);
    let cell = vi / 6u;
    var corner = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 1u))[vi % 6u];
    corner += vec2u(cell % p.grid.y, cell / p.grid.y);
    let across = f32(corner.x) / f32(p.grid.y) * 2.0 - 1.0;
    let down = f32(corner.y) / f32(p.grid.z);

    let out2 = normalize(lip.shape.xy + vec2f(0.0, 1e-5));
    let out3 = vec3f(out2.x, 0.0, out2.y);
    let side = vec3f(out2.y, 0.0, -out2.x);
    let end = max(lip.vel_tau.w, 0.05) * 1.04;
    // the sheet starts on the ledge behind the lip, so it pours over the edge
    let before = -0.7;
    let tau = mix(before, end, pow(down, 0.85));
    let air = max(tau, 0.0);
    // poured water draws itself in as it falls, thrown water spreads
    let half_width = max(lip.shape.z * 0.5 * (1.35 + 0.35 * air * (1.0 - p.more.z)) + 0.25 - p.more.z * 0.45 * min(air, 1.0), 0.15);
    let g = vec3f(0.0, -p.look.y, 0.0);
    // outer layers leave a little faster: water thrown clear of the sheet
    let v0 = vec3f(lip.vel_tau.x, lip.vel_tau.y * step(0.0, tau), lip.vel_tau.z) * (1.0 + 0.16 * layer);
    let start = lip.pos_flux.xyz + side * (across * lip.shape.z * 0.5 * 1.35 + across * 0.25);
    let lateral = dot(start, side);
    let spread = side * across * (half_width - (lip.shape.z * 0.5 * 1.35 + 0.25));
    let vel = v0 + g * air;
    let n = normalize(cross(side, normalize(vel + vec3f(0.0, -1e-3, 0.0))));
    let nn = select(n, -n, dot(n, out3 + vec3f(0.0, 0.3, 0.0)) < 0.0);
    let born = f.time.x - tau;
    let bulge = noise(vec2f(lateral * 0.55, born * 1.7)) + 0.5 * noise(vec2f(lateral * 1.7, born * 4.1)) - 0.75;
    let q = start + spread + v0 * tau + 0.5 * g * air * air + nn * bulge * (0.05 + mix(0.55, 0.16, p.more.z) * smoothstep(0.0, 1.0, air)) + vec3f(0.0, 0.05, 0.0)
        // water heaps and dips over the uneven rock of the edge
        + vec3f(0.0, (noise(vec2f(lateral * 1.3, born * 0.8)) + 0.6 * noise(vec2f(lateral * 3.1, born * 2.6)) - 0.45) * 0.42 * exp(-tau * tau * 9.0), 0.0);

    var o: VOut;
    o.world = q;
    o.clip = f.view_proj * vec4f(q, 1.0);
    o.normal = nn;
    o.flow = vec4f(lateral, born, across, tau);
    o.lip = vec4f(layer, lip.pos_flux.w, end, select(lip.shape.w, lip.shape.w - 2.0, lip.shape.w > 1.5));
    return o;
}

// One size of falling clump, `wide` by `long` metres. Free fall would stretch a pattern fixed at
// the lip into ever longer strings; real water keeps breaking up instead, so clumps keep their
// length and a finer set takes over as the water speeds up (as in Neptune's falls). Each clump is
// a comet: a round, dense head that hits the air, and a thin veil trailing above it.
fn comets(q: vec2f) -> f32 {
    let i = floor(q);
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = i + vec2f(f32(x), f32(y));
            let r = vec2f(h2(c), h2(c + vec2f(37.0, 91.0)));
            let e = q - c - r;
            // later-born water is above: the tail
            let along = select(e.y * 2.1, e.y * 0.95, e.y > 0.0);
            let across = e.x * mix(1.25, 0.95, clamp(e.y, 0.0, 1.0));
            let m = max(1.0 - along * along - across * across, 0.0);
            sum += m * m * (0.55 + 0.45 * r.x);
        }
    }
    // overlapping clumps run into one another softly
    return 1.0 - exp(-1.5 * sum);
}
fn clumps(at: vec2f, speed: f32, wide: f32, long: f32, w: vec2f) -> f32 {
    let lod = max(log2(speed / long), 0.0);
    let k = floor(lod);
    let t = smoothstep(0.2, 0.8, lod - k);
    let per = exp2(k);
    let x = at.x / wide;
    let one = comets(vec2f(x + k * 17.31, at.y * per));
    let two = comets(vec2f(x + (k + 1.0) * 17.31, at.y * per * 2.0));
    let fine = max(w.x / wide, w.y * per);
    return mix(mix(one, two, t), 0.5, smoothstep(0.3, 0.9, fine));
}

// How much water passes here, about 0..1.
fn water(l0: f32, born: f32, tau: f32, seed: f32, w: vec2f) -> f32 {
    if (p.more.z > 0.5) {
        // silk: long, soft folds that keep their place on the lip, with finer ones between
        let sway = (noise(vec2f(l0 * 0.5, born * 0.9)) - 0.5) * 0.35 * smoothstep(0.1, 1.2, tau);
        let s = vec2f(l0 + sway, born);
        // the slow ones across the lip are what travels down as ripples
        return octave(s, vec2f(0.55, 1.3), w) * 0.44 + octave(s, vec2f(1.7, 2.3), w) * 0.36
            + octave(s, vec2f(4.6, 3.1), w) * 0.15 + octave(s, vec2f(12.0, 5.0), w) * 0.05;
    }
    if (p.more.y > 0.5) {
        // sheets drawn out by free fall into threads, as a slow shutter sees them
        let wander = (noise(vec2f(l0 * 0.9 + seed, born * 1.9)) - 0.5) * 0.7 * smoothstep(0.0, 1.2, tau);
        let s = vec2f(l0 + wander + seed * 17.0, born);
        return octave(s, vec2f(0.38, 0.8), w) * 0.27 + octave(s, vec2f(1.5, 2.4), w) * 0.27
            + octave(s, vec2f(4.7, 7.0), w) * 0.23 + octave(s, vec2f(13.0, 19.0), w) * 0.15 + octave(s, vec2f(34.0, 60.0), w) * 0.08;
    }
    let speed = p.look.y * tau + 2.0;
    // the sheet wanders sideways as it falls, more the longer it has been in the air
    let air = smoothstep(0.0, 1.0, tau);
    let bend = noise(vec2f(l0 * 0.6 + seed, born * 1.3 + tau * 0.7)) - 0.5;
    let curl = noise(vec2f(l0 * 2.3 + seed, born * 4.0 + tau * 2.0)) - 0.5;
    let q = vec2f(l0 + (bend * 1.1 + curl * 0.35) * air + seed * 17.0, born + curl * 0.05 * air);
    let surge = octave(q, vec2f(0.33, 0.7), w);
    let billows = clumps(q, speed, 1.5, 5.5, w);
    let lumps = clumps(q + 5.3, speed, 0.5, 2.2, w);
    let crumbs = clumps(q + 9.1, speed, 0.16, 0.8, w);
    let grain = octave(q, vec2f(30.0, speed * 5.0), w);
    return surge * 0.28 + billows * 0.32 + lumps * 0.22 + crumbs * 0.12 + grain * 0.06;
}

fn sun_reach(q: vec3f) -> f32 {
    if (p.grid.w == 0u) {
        return 1.0;
    }
    let s = p.shadow_mat * vec4f(q, 1.0);
    let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
    if (max(abs(s.x), abs(s.y)) > 1.0 || s.z > 1.0 || s.z < 0.0) {
        return 1.0;
    }
    let t = 1.5 / vec2f(textureDimensions(sun_map));
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2f(f32(i & 1) * 2.0 - 1.0, f32(i >> 1) * 2.0 - 1.0) * t;
        sum += textureSampleCompareLevel(sun_map, sun_cmp, uv + o, s.z - p.depth.w);
    }
    return sum * 0.25;
}

@fragment
fn fs_falls(i: VOut) -> @location(0) vec4f {
    let tau = i.flow.w;
    let air = max(tau, 0.0);
    let layer = i.lip.x;
    let w = max(fwidth(i.flow.xy), vec2f(1e-5));
    let seed = layer * 3.7;
    let d = water(i.flow.x, i.flow.y, air, seed, w);
    // the same water a step toward the sun: how much of it stands in the light
    let side = normalize(cross(vec3f(0.0, 1.0, 0.0), i.normal) + vec3f(1e-5, 0.0, 0.0));
    let s = f.sun_dir.xyz;
    let slope_x = dpdx(d);
    let slope_y = dpdy(d);
    let toward = water(i.flow.x + sign(dot(s, side)) * 0.10, i.flow.y + 0.035, air, seed, w);

    // thin water breaks into strands; the more flows, the later. Outer layers are only strands.
    let flow = clamp(i.lip.y * 0.6, 0.0, 1.0);
    let broken = p.look.z * smoothstep(0.05, 1.1, air) * (1.0 - 0.45 * flow);
    let gate = mix(0.31, 0.49, broken) + layer * 0.11;
    var a = smoothstep(gate, gate + mix(0.27, 0.20, p.more.y), d);
    // a pour stays whole until it has thinned out, then opens between its folds
    let torn = p.look.z * smoothstep(0.5, 1.35, air) * (1.0 - 0.5 * flow) * 0.58;
    a = mix(a, smoothstep(torn - 0.10, torn + 0.10, d), p.more.z);
    // ragged sides, so neighbouring lips run into one another
    let ragged = abs(i.flow.z) + (d - 0.5) * mix(1.3, 0.5, p.more.z);
    a *= 1.0 - smoothstep(mix(0.62, 0.86, p.more.z), 1.0, ragged);
    a *= 1.0 - smoothstep(0.90, 1.0, abs(i.flow.z));
    // clear on the way over the lip, white once air is in it; whole, thick water holds out longest
    let churned = i.lip.w * smoothstep(-0.25, 0.25, tau);
    var white = clamp(max(smoothstep(0.08, 0.62, air + (0.5 - d) * 0.6), churned), 0.0, 1.0);
    if (p.more.z > 0.5) {
        // clear nearly all the way: a little air along the folds, more where it thins out
        let silk = smoothstep(0.42, 0.85, d) * smoothstep(-0.1, 0.6, tau) * 0.45;
        white = clamp(max(silk, smoothstep(0.7, 1.7, air + (d - 0.5) * 1.6) * 0.8), 0.0, 1.0);
    }
    let glassy = p.more.x * (1.0 - white) * step(layer, 0.01);
    a *= mix(0.35, 1.0, max(white, glassy));
    a *= smoothstep(0.0, 0.3, tau + 0.72 - d * 0.75) * (1.0 - smoothstep(0.93, 1.0, tau / i.lip.z));
    a *= p.look.x * mix(0.95, 0.6, layer);

    // fade where the sheet meets rock, and in front of the eye
    let dims = vec2i(textureDimensions(scene_depth));
    let behind = p.depth.y / (textureLoad(scene_depth, min(vec2i(i.clip.xy), dims - 1), 0) + p.depth.x);
    let here = p.depth.y / (i.clip.z + p.depth.x);
    a *= smoothstep(0.0, p.depth.z, behind - here) * smoothstep(0.4, 1.6, here);
    if (a < 0.004) {
        discard;
    }

    // aerated water: sunlight wanders inside it, so it is lit nearly all round, with the
    // strands shading one another
    let wrap = clamp(dot(i.normal, s) * 0.55 + 0.45, 0.0, 1.0);
    let relief = mix(clamp(0.62 + (d - toward) * mix(2.2, 4.0, p.more.y), 0.2, 1.15), 0.62, p.more.z * 0.7);
    let hollow = mix(mix(0.34, 1.0, smoothstep(gate, gate + 0.36, d)), 0.85, p.more.z * 0.7);
    let view = normalize(f.eye.xyz - i.world);
    let glow = pow(clamp(dot(-view, s), 0.0, 1.0), 6.0) * (1.0 - a) * 0.8;
    let lit = f.sun_color.rgb * (wrap * relief + glow) * sun_reach(i.world + i.normal * 0.3);
    let sky = tryst_ambient(f, normalize(i.normal + vec3f(0.0, 0.5, 0.0))) * hollow;
    let tint = mix(vec3f(0.30, 0.46, 0.47), vec3f(0.90, 0.94, 0.95), white * mix(0.55, 1.0, hollow));
    var col = tint * (lit * mix(0.7, 1.0, hollow) + sky) * p.look.w;
    if (glassy > 0.01) {
        // whole water is a lens: the rock behind it bends with the clumps, the sky lies on it
        // a pour is so smooth that per-pixel differences show as a weave: take the slope on the water
        let bend = select(vec2f(slope_x, slope_y) * 14.0, vec2f(toward - d, (d - toward) * 0.4) * 2.5, p.more.z > 0.5);
        let slope = clamp(bend, vec2f(-1.0), vec2f(1.0));
        let shift = vec2i(slope * f32(dims.y) * 0.45 / max(here, 4.0));
        var at = clamp(vec2i(i.clip.xy) + shift, vec2i(0), dims - 1);
        if (p.depth.y / (textureLoad(scene_depth, at, 0) + p.depth.x) < here) {
            at = min(vec2i(i.clip.xy), dims - 1);
        }
        let through = textureLoad(behind_color, at, 0).rgb * exp(-vec3f(0.55, 0.16, 0.12) * (0.4 + 1.6 * d));
        let right = normalize(cross(view, vec3f(0.0, 1.0, 0.0)));
        let bent = normalize(i.normal + right * slope.x * 0.5 + vec3f(0.0, slope.y * 0.5, 0.0));
        let facing = clamp(dot(bent, view), 0.0, 1.0);
        let mirror = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
        let glint = pow(clamp(dot(bent, normalize(view + s)), 0.0, 1.0), 50.0) * 0.9;
        let clear = through * (1.0 - mirror) + tryst_ambient(f, reflect(-view, bent)) * mirror
            + f.sun_color.rgb * glint * sun_reach(i.world + i.normal * 0.3);
        col = mix(col, clear, glassy);
    }
    return vec4f(col * a, a);
}

// ---- foam on the pool where the falls land

struct FoamOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    // across the lip in metres, metres downstream of the impact, signed position across
    @location(1) at: vec3f,
};

const FOAM_REACH: f32 = 13.0;

@vertex
fn vs_foam(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FoamOut {
    let lip = lips[ii];
    var o: FoamOut;
    o.clip = vec4f(0.0, 0.0, 0.0, 1.0);
    if (lip.shape.w < 1.5) {
        // lands on rock (the flag rides on the whiteness, see falls.rs)
        return o;
    }
    let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[vi];
    let out2 = normalize(lip.shape.xy + vec2f(0.0, 1e-5));
    let side = vec2f(out2.y, -out2.x);
    let t = lip.vel_tau.w;
    let land = lip.pos_flux.xyz + lip.vel_tau.xyz * t + vec3f(0.0, -0.5 * p.look.y * t * t, 0.0);
    let half_width = lip.shape.z * 0.5 * 1.35 + 1.2;
    let along = mix(-1.5, FOAM_REACH, c.y);
    let xz = land.xz + side * (c.x * half_width) + out2 * along;
    o.world = vec3f(xz.x, land.y + 0.05, xz.y);
    o.clip = f.view_proj * vec4f(o.world, 1.0);
    o.at = vec3f(dot(xz, side), along, c.x);
    return o;
}

// Distance to the nearest wall between cells: foam gathers there and leaves round holes.
fn walls(q: vec2f) -> f32 {
    let i = floor(q);
    let t = fract(q);
    var first = 8.0;
    var second = 8.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = vec2f(f32(x), f32(y));
            let o = vec2f(h2(i + c), h2(i + c + vec2f(41.0, 17.0)));
            let r = length(c + o - t);
            second = min(second, max(first, r));
            first = min(first, r);
        }
    }
    return second - first;
}

@fragment
fn fs_foam(i: FoamOut) -> @location(0) vec4f {
    // foam drifts off slowly, and thins as it ages
    let speed = 0.9;
    let age = i.at.y / FOAM_REACH;
    var q = vec2f(i.at.x, i.at.y - f.time.x * speed);
    let w = max(fwidth(q.x) + fwidth(q.y), 1e-5);
    q += (vec2f(noise(q * 0.8), noise(q * 0.8 + 31.0)) - 0.5) * 1.3;
    let far = smoothstep(0.25, 0.9, w);
    let big = walls(q * 1.1);
    let small = walls(q * 3.1 + 9.0);
    let bubbles = noise(q * 19.0);
    let patches = noise(q * 0.33) * 0.65 + noise(q * 0.9 + 5.0) * 0.35;
    let fresh = 1.0 - smoothstep(-0.05, 0.22, age + (patches - 0.5) * 0.2);
    let lace = (1.0 - smoothstep(0.05, 0.42, big)) * 0.75 + (1.0 - smoothstep(0.05, 0.4, small)) * 0.45;
    var a = mix(lace * (0.75 + 0.5 * bubbles), 0.45, far);
    a *= smoothstep(age * 0.85, age * 0.85 + 0.25, patches + 0.12);
    a = max(a, fresh * (0.8 + 0.2 * bubbles));
    a *= smoothstep(-1.5, -0.6, i.at.y) * (1.0 - smoothstep(0.7, 1.0, age));
    a *= 1.0 - smoothstep(0.55, 1.0, abs(i.at.z));
    a = clamp(a, 0.0, 0.92);
    if (a < 0.004) {
        discard;
    }
    let n = vec3f(0.0, 1.0, 0.0);
    let sun = f.sun_color.rgb * max(f.sun_dir.y, 0.0) * sun_reach(i.world + vec3f(0.0, 0.3, 0.0));
    let col = vec3f(0.84, 0.89, 0.90) * (sun + tryst_ambient(f, n) * mix(0.75, 1.0, bubbles)) * p.look.w;
    return vec4f(col * a, a);
}
