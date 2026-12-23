// SPDX-License-Identifier: MPL-2.0
// A dust storm as what it is: air made heavy by the dust in it, running along the ground under
// lighter air. The dust makes the wind and the wind lifts the dust. One box of cells; sideways it
// closes on itself, so the wall reaches from horizon to horizon.
struct Box {
    size: vec4f,  // metres; w = cell
    step: vec4f,  // seconds of this step, time, wind of the storm m/s, weight of full dust (m/s2)
    front: vec4f, // height of the inflow, lift from the ground, sinking m/s, swirl kept
    land: vec4f,  // where the box starts (x, y, z), length of the repeating dunes
    toward: vec4f,// wind direction in the world (x, z), on, 0
    sun: vec4f,   // towards the sun, in the box's own axes; w = thickness of full dust, 1/m
    corner: vec4f,// of the dunes in the world (x, z)
}
@group(0) @binding(0) var<uniform> b: Box;
@group(0) @binding(1) var smooth_s: sampler;
@group(0) @binding(2) var air_t: texture_3d<f32>;      // velocity, dust
@group(0) @binding(3) var press_t: texture_3d<f32>;
@group(0) @binding(4) var land_t: texture_2d<f32>;     // height of the dunes
@group(0) @binding(5) var air_o: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var press_o: texture_storage_3d<r32float, write>;
@group(0) @binding(7) var light_o: texture_storage_3d<rgba16float, write>;

fn n3() -> vec3i { return vec3i(textureDimensions(air_t)); }
fn wrap(c: vec3i) -> vec3i { let n = n3(); return vec3i(clamp(c.x, 0, n.x - 1), clamp(c.y, 0, n.y - 1), (c.z + n.z) % n.z); }
fn air(c: vec3i) -> vec4f { return textureLoad(air_t, wrap(c), 0); }
fn press(c: vec3i) -> f32 { return textureLoad(press_t, wrap(c), 0).x; }
fn air_at(p: vec3f) -> vec4f { let n = vec3f(n3()); return textureSampleLevel(air_t, smooth_s, vec3f(clamp(p.x, .5, n.x - .5), clamp(p.y, .5, n.y - .5), p.z) / n, 0.); }
fn hash(p: vec3f) -> f32 { var q = fract(p * .1031); q += dot(q, q.zyx + 31.32); return fract((q.x + q.y) * q.z); }
fn lump(p: vec3f, m: f32) -> f32 { // smooth noise that repeats after m in z
    let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f); var r = 0.;
    for (var k = 0; k < 8; k++) {
        let o = vec3f(f32(k & 1), f32((k >> 1) & 1), f32((k >> 2) & 1)); var c = i + o; c.z = c.z - m * floor(c.z / m);
        let w = mix(1. - f, f, o); r += hash(c) * w.x * w.y * w.z;
    }
    return r;
}
fn world(p: vec3f) -> vec2f { // box metres to the world's x and z
    let q = p + b.land.xyz; return vec2f(b.toward.x * q.x - b.toward.y * q.z, b.toward.y * q.x + b.toward.x * q.z);
}
fn land(p: vec3f) -> f32 {
    let n = vec2i(textureDimensions(land_t)); let q = (world(p) - b.corner.xy) / b.land.w * vec2f(n); let c = vec2i(floor(q));
    return textureLoad(land_t, ((c % n) + n) % n, 0).x - b.land.y;
}
fn solid(c: vec3i) -> bool { return c.y < 0 || (f32(c.y) + .5) * b.size.w < land((vec3f(c) + .5) * b.size.w); }

@compute @workgroup_size(4, 4, 4) fn begin(@builtin(global_invocation_id) id: vec3u) {
    textureStore(air_o, id, vec4f(0.)); textureStore(press_o, id, vec4f(0.));
}

@compute @workgroup_size(4, 4, 4) fn move_(@builtin(global_invocation_id) id: vec3u) {
    let c = vec3i(id); let n = n3(); if (any(c >= n)) { return; }
    let p = vec3f(c) + .5; let dt = b.step.x; let k = dt / b.size.w;
    let v0 = air(c).xyz; let mid = air_at(p - v0 * k * .5).xyz; let back = p - mid * k;
    var a = air_at(back);
    // sharpen what the averaging washed out, never past what is there (MacCormack)
    let there = air_at(back + air_at(back).xyz * k); var s = a + .5 * (air(c) - there);
    var lo = vec4f(1e9); var hi = vec4f(-1e9); let q = vec3i(floor(back - .5));
    for (var i = 0; i < 8; i++) { let e = air(q + vec3i(i & 1, (i >> 1) & 1, (i >> 2) & 1)); lo = min(lo, e); hi = max(hi, e); }
    a = clamp(s, lo, hi);
    let m = p * b.size.w; let t = b.step.y; let ground = land(m);
    if (b.toward.z > .5) {
        // heavy air falls, light air is pushed aside
        a.y -= b.step.w * a.w * dt;
        // swirls smaller than the cells feed on the larger ones
        let d = 1.; let l = air(c - vec3i(1, 0, 0)); let r = air(c + vec3i(1, 0, 0)); let u = air(c + vec3i(0, 1, 0)); let w = air(c - vec3i(0, 1, 0)); let f = air(c + vec3i(0, 0, 1)); let g = air(c - vec3i(0, 0, 1));
        let curl = vec3f((u.z - w.z) - (f.y - g.y), (f.x - g.x) - (r.z - l.z), (r.y - l.y) - (u.x - w.x)) * .5;
        let jit = vec3f(lump(p * .5 + vec3f(t * .7, 0., 0.), f32(n.z) * .5), lump(p * .5 + vec3f(0., t * .7, 7.), f32(n.z) * .5), lump(p * .5 + vec3f(31., 0., t * .7 * 0.), f32(n.z) * .5)) - .5;
        a = vec4f(a.xyz + (cross(curl, jit) * b.front.w + jit * 1.6 * smoothstep(.02, .3, a.w)) * dt, a.w);
        // the storm wind drives it along
        let wind = b.step.z * smoothstep(-.1, .6, (m.y - ground) / 60. + .3); let hold = a.w / (a.w + .15);
        a.x += (wind - a.x) * hold * dt * .10;
        // the ground gives dust where the wind is strong and takes it where it is weak
        let above = (m.y - ground) / b.size.w;
        if (above > 0. && above < 2.) {
            let v = length(a.xz); a.w += b.front.y * max(v / b.step.z - .25, 0.) * dt * (1. - above * .5) * (.4 + 1.2 * lump(p * .22 + vec3f(-t * .4, 0., 0.), max(floor(f32(n.z) * .22), 1.)));
            a = vec4f(a.xyz * (1. - .08 * dt), a.w);
        }
        a.w = max(a.w - (.0035 + b.front.z / b.size.w * max(a.w - air(c + vec3i(0, 1, 0)).w, 0.)) * dt, 0.);
        // what comes in behind the front, uneven so that the front grows lobes
        if (c.x < 3) {
            let rough = lump(vec3f(t * .13, m.y * .012, m.z * .010), max(floor(b.size.z * .010), 1.)) * .7 + lump(vec3f(t * .3 + 9., m.y * .03, m.z * .031), max(floor(b.size.z * .031), 1.)) * .5;
            let top = ground + b.front.x * (.45 + .95 * rough); let full = smoothstep(top + 14., top - 22., m.y) * smoothstep(0., 3., t);
            a = mix(a, vec4f(b.step.z * (.75 + .5 * rough), 0., (rough - .6) * 8., 1.), full);
        }
    }
    if (solid(c)) { a = vec4f(0., 0., 0., air(c + vec3i(0, 1, 0)).w); } // so that the dust reaches down to the ground between the cells
    textureStore(air_o, c, clamp(a, vec4f(-60., -60., -60., 0.), vec4f(60., 60., 60., 1.6)));
}

@compute @workgroup_size(4, 4, 4) fn even(@builtin(global_invocation_id) id: vec3u) { // one round of the pressure
    let c = vec3i(id); let n = n3(); if (any(c >= n)) { return; }
    let here = press(c); var sum = 0.;
    let l = air(c - vec3i(1, 0, 0)).x; let r = air(c + vec3i(1, 0, 0)).x; let u = air(c + vec3i(0, 1, 0)).y; var w = air(c - vec3i(0, 1, 0)).y; if (c.y == 0) { w = -air(c).y; }
    let f = air(c + vec3i(0, 0, 1)).z; let g = air(c - vec3i(0, 0, 1)).z; let away = .5 * (r - l + u - w + f - g);
    var around = array<vec3i, 6>(vec3i(1, 0, 0), vec3i(-1, 0, 0), vec3i(0, 1, 0), vec3i(0, -1, 0), vec3i(0, 0, 1), vec3i(0, 0, -1));
    for (var i = 0; i < 6; i++) {
        let q = c + around[i];
        if (q.y >= n.y || q.x >= n.x) { continue; } // open above and ahead
        if (q.x < 0 || solid(q)) { sum += here; } else { sum += press(q); }
    }
    textureStore(press_o, c, vec4f((sum - away) / 6.));
}

@compute @workgroup_size(4, 4, 4) fn settle(@builtin(global_invocation_id) id: vec3u) { // no air is made or lost
    let c = vec3i(id); let n = n3(); if (any(c >= n)) { return; }
    var a = air(c); let h = press(c);
    var l = press(c - vec3i(1, 0, 0)); var r = press(c + vec3i(1, 0, 0)); var u = press(c + vec3i(0, 1, 0)); var w = press(c - vec3i(0, 1, 0)); var f = press(c + vec3i(0, 0, 1)); var g = press(c - vec3i(0, 0, 1));
    if (c.y + 1 >= n.y) { u = -h; } if (c.x + 1 >= n.x) { r = -h; }
    if (solid(c - vec3i(0, 1, 0))) { w = h; } if (solid(c - vec3i(1, 0, 0))) { l = h; } if (solid(c + vec3i(1, 0, 0))) { r = h; }
    a = vec4f(a.xyz - .5 * vec3f(r - l, u - w, f - g), a.w);
    if (solid(c)) { a = vec4f(0., 0., 0., a.w); } else if (solid(c - vec3i(0, 1, 0))) { a.y = max(a.y, 0.); }
    textureStore(air_o, c, a);
}

// how much sun and how much sky gets through to each cell
@compute @workgroup_size(4, 4, 4) fn shine(@builtin(global_invocation_id) id: vec3u) {
    let c = vec3i(id); let n = n3(); if (any(c >= n)) { return; }
    let p = vec3f(c) + .5; var s = 0.; var t = .6; let jit = hash(p) * .5;
    for (var i = 0; i < 22; i++) {
        let d = .7 + t * .16; let q = p + b.sun.xyz * (t + d * jit);
        if (q.y > f32(n.y) || (q.x < 0. && b.sun.y > .9)) { break; }
        s += air_at(q).w * d; t += d;
    }
    var k = 0.; t = .5;
    for (var i = 0; i < 9; i++) { let d = .8 + t * .35; k += (air_at(p + vec3f(0., t, 0.)).w * .5 + air_at(p + vec3f(t, t * .5, 0.)).w * .25 + air_at(p + vec3f(-t, t * .5, 0.)).w * .25) * d; t += d; }
    let deep = vec2f(s, k) * b.size.w * b.sun.w;
    textureStore(light_o, c, vec4f(deep, 0., 1.));
}
