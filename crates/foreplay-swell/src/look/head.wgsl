// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Eyes and hair over the water.
// An eye: `c` is the place in the eye's own frame, `n` its up, a radius long, `rest` its gaze (sight.rs).
@group(1) @binding(4) var eyes_t: texture_2d_array<f32>; // iris and white of every eye
@group(1) @binding(5) var<uniform> EYES: array<EyeShape, 8>; // as many as SIGHTS in mod.rs
fn eye_light(i: Out, way: vec3<f32>, px: f32, sun: vec3<f32>, open_sky: f32) -> vec3<f32> {
    let some = fract(i.kind + 0.05); // a quarter: the nose is on its other side; a half: `c` is only near the surface, in the world's frame
    let k = i32(i.kind - 25.95); let s = EYES[k];
    let ahead = normalize(i.rest.xyz); let side = normalize(cross(i.n, ahead)); let high = cross(ahead, side);
    let own = mat3x3(side * select(1.0, -1.0, some > 0.7 || some > 0.2 && some < 0.45), high, ahead); // from its frame to the world
    var p = i.c; if (some > 0.45) { p = eye_met(s, i.c * own, way * own); }
    let w = px / max(length(i.n), 1e-5); // a pixel in radii of the ball, which `n` is as long as
    let f0 = 0.0248;
    let o = eye_look(s, eyes_t, linear, k, p, way * own, 1.0, w);
    let n = own * o.n; let v = -way;
    // the lids and the brow keep some of the sky away
    let open = 1.0 - 0.55 * eye_ease(0.10, 0.75, p.y) - 0.45 * eye_ease(0.35, 0.95, length(p.xy));
    let below = f.sun_c.rgb * vec3(0.020, 0.042, 0.044);
    let dome = (mix(sky(vec3(0.0, 1.0, 0.0)), sky(normalize(vec3(n.x, abs(n.y) + 0.25, n.z))), 0.5) * (0.35 + 0.45 * max(n.y, -0.5)) + below) * open * open_sky * 1.4;
    let a = eye_sun(s, o, f.sun.xyz * own, 1.0);
    var c = eye_body(s, o, sun * a.x * 0.55 + dome * 0.9, sun * a.yzw * 0.55 + dome);
    // what the wet front throws back: the sun, the sky over it and the water below
    c += min(sun * eye_glint(s, o.n, f.sun.xyz * own, v * own, f0, w), vec3(18.0));
    let r = reflect(way, n); let fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, n), 0.0), 5.0) * 0.8;
    return c + mix(below * 1.5, sky(r), eye_ease(-0.08, 0.20, r.y)) * fr * open * open_sky;
}
// Hair, wet from the ride: `n` stands off the head, `rest` lies along the hair, and across the lock -1 .. 1.
fn lock_here(i: Out, wide: f32) -> FurLock {
    let k = floor(i.kind - 70.0 + 0.02);
    return fur_lock(i.rest.w, clamp((i.kind - 70.0 - k) / 0.9, 0.0, 1.0), k * 0.137 + 0.05, 0.7, wide);
}
fn lock_of(i: Out, wide: f32) -> f32 { return lock_here(i, wide).open; }
fn hair_light(i: Out, way: vec3<f32>, wide: f32, sun: vec3<f32>, open_sky: f32) -> vec3<f32> {
    let h = lock_here(i, wide); let along = clamp(fract(i.kind + 0.02) / 0.9, 0.0, 1.0); let v = -way;
    var n = normalize(i.n); if (dot(n, way) > 0.0) { n = -n; }
    let lie = normalize(i.rest.xyz - n * dot(i.rest.xyz, n) + vec3(1e-5)); n = normalize(n + cross(n, lie) * h.side * 0.75);
    if (dot(n, way) > -0.05) { n = normalize(n - way * (dot(n, way) + 0.05)); }
    // light finds its way down to the roots only here and there
    let open = mix(0.45, 1.0, ease(0.0, 0.5, along)) * open_sky;
    let dye = clamp(i.c * h.shade * mix(0.50, 0.95, ease(0.0, 0.7, along)), vec3(0.0), vec3(0.95));
    let c = Pile(0.02, 0.001, 0.0, 0.0, 0.20, 5.0, 0.065); let hair = normalize(lie + n * 0.22);
    let above = sky(normalize(vec3(n.x, abs(n.y) + 0.25, n.z)));
    let lit = sun * (pile_glance(c, dye, hair, n, v, f.sun.xyz) * 2.1 + dye * 0.10 * clamp(0.5 + dot(n, f.sun.xyz), 0.0, 1.0));
    // the sky shines along the hairs, most where one looks past them
    let past = sqrt(max(1.0 - dot(hair, v) * dot(hair, v), 0.0)) * pow(1.0 - max(dot(n, v), 0.0), 2.0);
    return min(lit, vec3(20.0)) + above * dye * 0.62 * open * mix(0.45, 1.0, 0.5 + 0.5 * n.y) + above * open * past * 0.12;
}
