// SPDX-License-Identifier: MPL-2.0
// How the water moves at any place, for what is carried by it. First:
// What is mixed into the water: parcels, each a small cloud of Gauss's shape with its own size along
// every direction. The flow stretches and turns it exactly, diffusion widens it exactly, so a drop
// drawn out into a skin thousands of times thinner than a grid cell stays that thin.
struct Numbers {
    n: vec4u,        // cells; room for parcels
    origin: vec4f,   // lowest corner, cell
    step: vec4f,     // dt, time, longest a parcel may get (m), faintest one kept
    births: vec4u,   // how many, seed, jets, most a cell needs
    drift: vec4f,    // of all the water, m/s; stirring that is always there, m/s
    nature: vec4f,   // viscosity, heaviest, floor height, smallest thickness squared
    stuff: array<vec4f, 4>, // heaviness as a share of the heaviest, ln viscosity ratio, diffusivity, rises m/s
    show: vec4f,     // how strongly each colours the water, 1/m
    turn: array<vec4f, 3>,  // how the drift changes from place to place
    waves: array<vec4f, 36>, // 12 small eddies: number and pace, and two sides
    more: vec4u,     // movers
    jets: array<vec4f, 16>, // where and root of its push; which way and how far it is still a jet
}
@group(0) @binding(0) var<uniform> g: Numbers;
@group(0) @binding(1) var<storage, read> vel: array<vec4f>;
@group(0) @binding(2) var<storage, read> load: array<vec2f>;
fn at(c: vec3i) -> u32 { return u32(c.x) + g.n.x * (u32(c.y) + g.n.y * u32(c.z)); }
fn u(c: vec3i, a: u32) -> f32 {
    if (c[a] <= 0 || c[a] >= i32(g.n[a])) { return 0.0; }
    return vel[at(clamp(c, vec3i(0), vec3i(g.n.xyz) - 1))][a];
}
fn dice(seed: u32) -> u32 { var v = seed * 747796405u + 2891336453u; v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (v >> 22u) ^ v; }
fn chance(seed: u32) -> f32 { return f32(dice(seed) >> 8u) / 16777216.0; }

struct Flow { v: vec3f, m: mat3x3f } // m[j][i] = d v_i / d x_j
// Splines, cubic along each speed's own way and quadratic across: between the grid's points the
// flow then neither gains nor loses water anywhere, and its slope has no jumps.
fn flow(x: vec3f) -> Flow {
    var out: Flow; let q = (x - g.origin.xyz) / g.origin.w;
    if (any(q < vec3f(0.0)) || any(q > vec3f(g.n.xyz))) { return out; }
    let cb = floor(q); let t = q - cb; let s = 1.0 - t;
    let c0 = s * s * s / 6.0; let c1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0; let c3 = t * t * t / 6.0; let c2 = 1.0 - c0 - c1 - c3;
    let e0 = -0.5 * s * s; let e1 = 1.5 * t * t - 2.0 * t; let e3 = 0.5 * t * t; let e2 = -e0 - e1 - e3;
    let qb = floor(q); let r = q - qb - 0.5;    // cell that holds it, -1/2..1/2 from its middle
    let a0 = 0.5 * (0.5 - r) * (0.5 - r); let a1 = 0.75 - r * r; let a2 = 0.5 * (0.5 + r) * (0.5 + r);
    let d0 = r - 0.5; let d1 = -2.0 * r; let d2 = r + 0.5;
    var cw = array<vec3f, 4>(c0, c1, c2, c3); var ce = array<vec3f, 4>(e0, e1, e2, e3);
    var qw = array<vec3f, 3>(a0, a1, a2); var qe = array<vec3f, 3>(d0, d1, d2);
    for (var a = 0u; a < 3u; a++) {
        let b = (a + 1u) % 3u; let c = (a + 2u) % 3u;
        var v = 0.0; var da = 0.0; var db = 0.0; var dc = 0.0;
        for (var k = 0; k < 3; k++) { for (var j = 0; j < 3; j++) {
            var along = 0.0; var slope = 0.0;
            for (var i = 0; i < 4; i++) {
                var f = vec3i(qb); f[a] = i32(cb[a]) + i - 1; f[b] += j - 1; f[c] += k - 1;
                let one = u(f, a);
                along += cw[i][a] * one; slope += ce[i][a] * one;
            }
            v += along * qw[j][b] * qw[k][c]; da += slope * qw[j][b] * qw[k][c];
            db += along * qe[j][b] * qw[k][c]; dc += along * qw[j][b] * qe[k][c];
        } }
        out.v[a] = v; out.m[a][a] = da / g.origin.w; out.m[b][a] = db / g.origin.w; out.m[c][a] = dc / g.origin.w;
    }
    return out;
}
// Eddies too small for the grid, as a sum of waves that keep water's volume.
fn small(x: vec3f, much: f32) -> Flow {
    var out: Flow;
    for (var i = 0u; i < 12u; i++) {
        let k = g.waves[3u * i]; let a = g.waves[3u * i + 1u].xyz; let b = g.waves[3u * i + 2u].xyz;
        let f = dot(k.xyz, x) + k.w * g.step.y; let c = cos(f) * much; let s = sin(f) * much;
        out.v += a * c + b * s;
        let e = b * c - a * s;
        out.m[0] += e * k.x; out.m[1] += e * k.y; out.m[2] += e * k.z;
    }
    return out;
}
// Water that squirts from a hole too narrow for the grid: Schlichting's round turbulent jet. It hands
// over to the grid some cells on.
fn squirt(x: vec3f, i: u32) -> vec3f {
    let a = g.jets[2u * i]; let b = g.jets[2u * i + 1u]; let way = normalize(b.xyz); let hole = length(b.xyz);
    let d = x - a.xyz; let along = dot(d, way);
    if (along < -hole || along > b.w) { return vec3f(0.0); }
    let out = d - way * along; let r = length(out); let far = max(along, 0.0) + 13.0 * hole;
    let e = 15.2 * r / far; let k = 1.0 + 0.25 * e * e; let much = a.w / far * (1.0 - smoothstep(0.35 * b.w, b.w, along)) * smoothstep(-hole, 0.0, along);
    return much / (k * k) * (way * 7.41 + out / max(r, 1e-6) * (0.2443 * e * (1.0 - 0.25 * e * e)));
}
fn jets(x: vec3f) -> Flow {
    var f: Flow;
    for (var i = 0u; i < g.births.z; i++) {
        let v = squirt(x, i);
        if (dot(v, v) < 1e-8) { continue; }
        let e = max(0.5 * length(g.jets[2u * i + 1u].xyz) + 0.03 * distance(x, g.jets[2u * i].xyz), 1e-6);
        f.v += v;
        for (var a = 0u; a < 3u; a++) { var s = vec3f(0.0); s[a] = e; f.m[a] += (squirt(x + s, i) - squirt(x - s, i)) / (2.0 * e); }
    }
    return f;
}
fn all_flow(x: vec3f, stir: f32) -> Flow {
    var f = flow(x);
    if (g.births.z > 0u) { let j = jets(x); f.v += j.v; f.m = f.m + j.m; }
    if (stir > 1e-6) { let s = small(x, stir); f.v += s.v; f.m = f.m + s.m; }
    let turn = mat3x3f(g.turn[0].xyz, g.turn[1].xyz, g.turn[2].xyz);
    f.v += turn * (x - g.origin.xyz - 0.5 * g.origin.w * vec3f(g.n.xyz)); f.m = f.m + turn;
    return f;
}

