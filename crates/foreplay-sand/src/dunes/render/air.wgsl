// SPDX-License-Identifier: MPL-2.0
// Everything that hangs in the air: the storm, sand torn off the crests, haze. Marched at half size.
@group(1) @binding(0) var scene_t: texture_2d<f32>; // colour, distance (0: sky)
struct Full { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> Full { let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return Full(vec4f(q * 2. - 1., 0., 1.), vec2f(q.x, 1. - q.y)); }
fn way(uv: vec2f) -> vec3f { let q = g.back * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., .5, 1.); return normalize(q.xyz / q.w - g.eye.xyz); }
@fragment fn fs_sky(v: Full) -> @location(0) vec4f { let d = way(v.uv); return vec4f(sky_full(d) + sun_disc(d), 0.); }

fn far_of(uv: vec2f) -> f32 { let n = vec2f(textureDimensions(scene_t)); let d = textureLoad(scene_t, clamp(vec2i(uv * n), vec2i(0), vec2i(n) - 1), 0).a; return select(d, 1e5, d <= 0.); }

fn storm_dust(p: vec3f, foot: f32) -> f32 {
    let u = storm_uvw(p); if (u.y > 1.) { return 0.; } let a = textureSampleLevel(storm_t, lin_s, u, 0.); if (a.w < .004) { return 0.; }
    // finer billows than the cells can hold ride along with the dust: two sets that take turns
    let t = g.storm_w.z * .5; let vel = vec3f(a.x * g.storm_w.x - a.z * g.storm_w.y, a.y, a.x * g.storm_w.y + a.z * g.storm_w.x); var k = 0.; let drive = vec3f(g.storm_w.x, 0., g.storm_w.y) * g.storm_w.z * 9.;
    for (var i = 0; i < 2; i++) {
        let f = fract(t + .5 * f32(i)); let w = 1. - abs(2. * f - 1.); let q = p - drive - (vel - vec3f(g.storm_w.x, 0., g.storm_w.y) * 9.) * (f - .5) / .5 + f32(i) * 37.;
        k += w * (textureSampleLevel(puff_t, lin_s, q / 210., 0.).x * .34 + textureSampleLevel(puff_t, lin_s, q / 83. + .1, 0.).x * .30 + textureSampleLevel(puff_t, lin_s, q / 29. + .3, max(0., log2(foot))).x * .22 + textureSampleLevel(puff_t, lin_s, q / 10.7 + .6, max(0., log2(foot * 3.))).x * .14);
    }
    k = smoothstep(.27, .72, k); let edge = 1. - smoothstep(.30, .98, a.w); return smoothstep(.0, .22, a.w * 1.35 - (1. - k) * (.12 + 1.15 * edge) * sat(a.w * 6.)) * (.25 + .75 * a.w) * (.7 + .8 * k);
}
fn plume(p: vec3f, dist: f32) -> f32 {
    let f = textureSampleLevel(flow_t, lin_s, field_uv(p.xz), 0.); if (f.z < .01) { return 0.; } let h = quick_height(p.xz, .5) ; let up = p.y - h - f.w; let deep_ = .35 + 1.5 * sat(1. - f.z); let k = exp(-up * up / (deep_ * deep_)); if (k < .02) { return 0.; }
    let w = g.wind.xy; let q = vec3f(dot(p.xz, w) - g.ripple.z * 1.3, p.y * 1.6, dot(p.xz, vec2f(-w.y, w.x)));
    let n = textureSampleLevel(puff_t, lin_s, q * vec3f(.045, .16, .20), max(0., log2(dist * g.res.w * 26.))).x * .6 + textureSampleLevel(puff_t, lin_s, q * vec3f(.13, .52, .66), max(0., log2(dist * g.res.w * 84.))).x * .4; return f.z * k * smoothstep(.34, .85, n) * 1.5 * mix(.02, 1., dune_shade(p, 2.));
}

// small clouds of dust, each a soft ball that swells and thins, and a whirlwind
struct Clouds { much: vec4f, foot: vec4f, twist: vec4f, puff: array<vec4f, 192> } // much: balls, seconds; foot: x, y, z, radius of the core; twist: height, lean x, lean z, thickness
@group(0) @binding(16) var<uniform> clouds: Clouds;
fn twister(p: vec3f) -> f32 {
    let r0 = clouds.foot.w; let y = p.y - clouds.foot.y; let h = y / clouds.twist.x; if (h > 1. || h < -.2) { return 0.; } let t = clouds.much.y; let up = max(h, 0.);
    let mid = clouds.foot.xz + clouds.twist.yz * up * up + vec2f(sin(up * 5.1 - t * .55), cos(up * 4.3 - t * .47)) * r0 * 1.5 * up * (1.2 - up); let q = p.xz - mid; let r = length(q); let a = atan2(q.y, q.x);
    let wide = r0 * (.42 + .4 * exp(-y / (r0 * .9)) + 1.5 * up + 5.5 * pow(up, 4.)); if (r > wide * 2.2 + r0 * 6. * exp(-y / (r0 * 1.2))) { return 0.; }
    // billows wind round it and climb
    let turn = a / 6.2832 - t * .42; let n = textureSampleLevel(puff_t, lin_s, vec3f(turn * 2. + up * 3., y / 46. - t * .13, r / 40.), 0.).x * .55 + textureSampleLevel(puff_t, lin_s, vec3f(turn * 5. + up * 9., y / 23. - t * .31, r / 15.), 0.).x * .45;
    let wall = exp(-pow((r - wide * .80) / (wide * .34), 2.)) + .30 * exp(-r * r / (wide * wide)); let skirt = exp(-pow(max(y, 0.) / (r0 * (.75 + .8 * n)), 2.)) * exp(-pow((r - r0 * 1.2) / (r0 * 1.0), 2.)) * .9;
    return (wall * (.12 + 1.5 * smoothstep(.36, .62, n + .05 * (1. - up))) * (1. - smoothstep(.72, 1., h)) + skirt * smoothstep(.2, .75, n)) * clouds.twist.w;
}
// light and what is left of it, both to be laid over the rest
fn small_clouds(d: vec3f, far: f32, jit: f32, m: f32) -> vec4f {
    let eye = g.eye.xyz; var thick = 0.; let glow = hg(m, .72) * .55 + hg(m, .25) * .45; let dim = deep(eye); let up = g.above.rgb * sky_through(dim.y); let sun = g.sun_c.rgb * sun_through(dim.x); var c = vec3f(0.); var left = 1.;
    for (var i = 0; i < i32(clouds.much.x); i++) {
        let b = clouds.puff[i * 2]; let k = clouds.puff[i * 2 + 1]; let to = b.xyz - eye; let t = dot(to, d); let off = eye + d * t - b.xyz; let o2 = dot(off, off) / (b.w * b.w); if (o2 > 5. || t < -b.w * 2.) { continue; }
        let q = eye + d * clamp(t, 0., far) - b.xyz; let n = textureSampleLevel(puff_t, lin_s, q / (b.w * 5.) + vec3f(k.y, k.y * 3.7, k.y * 7.1), 0.).x * .6 + textureSampleLevel(puff_t, lin_s, q / (b.w * 1.9) + k.y, 0.).x * .4;
        thick += k.x * b.w * .886 * (tanh(1.2 * (far - t) / b.w) - tanh(1.2 * -t / b.w)) * exp(-o2 * 1.3) * smoothstep(.15, .8, n) * 1.6;
    }
    if (thick > 0.) { let a = exp(-thick); c = (sun * (glow + .10) * 2.4 * (.45 + .55 * a) + up * .30) * g.sand.rgb * 1.5 * (1. - a); left = a; }
    if (clouds.twist.w > 0.) {
        let axis = clouds.foot.xyz + vec3f(clouds.twist.y, 0., clouds.twist.z) * .3; let flat_ = d.xz; let l2 = max(dot(flat_, flat_), 1e-6); let tc = dot(axis.xz - eye.xz, flat_) / l2; let reach = clouds.foot.w * 9.; let near = eye.xz + flat_ * tc - axis.xz; let o2 = dot(near, near);
        if (o2 < reach * reach) {
            let half = sqrt((reach * reach - o2) / l2); let t0 = max(tc - half, 0.); let t1 = min(tc + half, far); let dt = (t1 - t0) / 56.;
            if (dt > 0.) { var s = vec3f(0.); var a = 1.; for (var i = 0; i < 56; i++) { let p = eye + d * (t0 + dt * (f32(i) + jit)); let k = twister(p); if (k < 1e-4) { continue; }
                let w = clouds.foot.w; let shade = twister(p + g.sun.xyz * w * .5) * w * .8 + twister(p + g.sun.xyz * w * 1.4) * w * 1.1; let e = exp(-k * dt); s += a * (1. - e) * (sun * (exp(-shade * .8) * (glow + .13) + exp(-shade * .2) * .035) * 2.4 + up * (.10 + .20 * exp(-shade * .3))) * mix(g.sand.rgb * 1.4, vec3f(.62, .43, .27), .35); a *= e; if (a < .01) { break; } }
              c += s * left; left *= a; }
        }
    }
    return vec4f(c, left);
}
@fragment fn fs_air(v: Full) -> @location(0) vec4f {
    let d = way(v.uv); let far = far_of(v.uv); let jit = ign(floor(v.pos.xy)); var left = vec3f(1.); var sum = vec3f(0.); let m = dot(d, g.sun.xyz);
    let glow = hg(m, .72) * .55 + hg(m, .25) * .45; let storm = g.storm_lo.w > .5;
    // with a storm look as far as its box; without, only as far as plumes can be seen
    let last = min(far, select(700., 2600., storm)); let first = .4; const N = 150; let ratio = select(pow(max(last / first, 1.01), 1. / 70.), 1.10, storm); var t = first; var empty = 0.; let top = select(60., g.storm_n.y + g.storm_lo.y, storm);
    let strength = g.wind.z;
    for (var i = 0; i < N; i++) {
        if (t >= last) { break; } let dt = min(min(t * (ratio - 1.), select(1e5, 7. + 9. * min(empty, 2.), storm)), last - t); let nt = t + dt; let s = t + dt * fract(jit + f32(i) * .618); t = nt; let p = g.eye.xyz + d * s; if (p.y > top) { if (d.y > 0.) { break; } empty += 1.; continue; }
        var k = 0.; if (storm) {
            k = storm_dust(p, dt * .08) * g.storm_n.w;
            // under the storm the sand itself is in the air, thickest at the feet
            let up = max(p.y - quick_height(p.xz, 4.), 0.); let over = textureSampleLevel(storm_t, lin_s, storm_uvw(p + vec3f(0., 30., 0.)), 0.).w;
            let q = p - vec3f(g.wind.x, 0., g.wind.y) * g.storm_w.z * 14.; k += smoothstep(.05, .6, over) * (exp(-up / 3.) * .55 + exp(-up / 22.) * .5) * (.35 + 1.1 * textureSampleLevel(puff_t, lin_s, q / vec3f(70., 19., 26.), 0.).x) * g.storm_n.w * .8;
        }
        var low = 0.; if (strength > .01 && s < 700. && p.y < 60.) { low = plume(p, s) * strength * .30; }
        let thick = k + low; if (thick < 1e-5) { empty += 1.; continue; } empty = 0.;
        var q = deep(p); if (k > low && q.x < 12.) { q.x += (storm_dust(p + g.sun.xyz * 5., 3.) * 11. + storm_dust(p + g.sun.xyz * 17., 6.) * 24.) * g.storm_n.w * 1.3; } let sun = g.sun_c.rgb * sun_through(q.x) * select(1., mix(dune_shade(p, 2.), 1., .15), low > k); let up = g.above.rgb * sky_through(q.y);
        // dust: most light goes on forwards; what bounced often comes evenly
        let c = (sun * (glow * exp(-q.x * .3) + .085) * 2.6 + up * .28) * mix(vec3f(.78, .49, .265), g.sand.rgb * 1.6, sat(low / thick));
        let a = exp(-thick * dt * vec3f(.93, 1., 1.12)); sum += left * c * (1. - a); left *= a; if (max(left.x, left.z) < .004) { break; }
    }
    let all = dot(left, vec3f(.35, .4, .25)); if (clouds.much.x + clouds.twist.w <= 0.) { return vec4f(sum, all); }
    let e = small_clouds(d, far, jit, m); return vec4f(sum * mix(1., .5 + .5 * e.w, all) + e.rgb * all, all * e.w);
}
