// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Spray and mist. No drop is remembered: each is where its throw puts it at this moment.
@group(1) @binding(0) var scene_t: texture_2d<f32>;
@group(1) @binding(1) var depth_t: texture_depth_2d;
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) c: vec4<f32>,
    @location(2) kind: vec2<f32>, // 0 drop to 1 mist, seed
};
const WIND = vec3<f32>(1.0, 0.6, -7.5); // off the land, against the wave
@vertex fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) id: u32) -> Out {
    let r = array(hash1(id * 7u + 1u), hash1(id * 7u + 2u), hash1(id * 7u + 3u), hash1(id * 7u + 4u), hash1(id * 7u + 5u), hash1(id * 7u + 6u));
    let kind = id % 8u; // 0 to 3 torn off the crest, 4 5 6 thrown up where the lip lands, 7 the rails
    let t = f.eye.w;
    let beat = f.sheet.z;
    // a rail throws drops and sheets, with little mist: its puffs all start in one place and would close to a white wall
    let mist = step(select(0.55, 0.95, kind == 7u), r[4]);
    var life = mix(0.9, 1.5, r[1]) * mix(1.0, 1.25, mist);
    let clock = t / life + r[0];
    let turn = u32(floor(clock)) * 97u + id;
    let old = fract(clock) * life;
    let born = t - old;
    var age = 0.0; var v = 0.0; var out = vec3(0.0);
    let q = vec3(hash1(turn + 11u), hash1(turn + 12u), hash1(turn + 13u));
    var strength = 1.0;
    var p = vec3(0.0); var vel = vec3(0.0);
    let ky = f.wave.x * f.wave.y; let kz = f.wave.x * f.wave.z;
    let speed = f.wave.x / beat;
    if (kind < 7u) {
        if (kind < 4u) {
            age = mix(-0.9, 1.3, pow(q.x, 0.8));
            v = mix(58.0, 97.0, sqrt(q.y)) / 223.0;
            strength = ease(-0.9, 0.2, age);
        } else {
            age = mix(1.05, 3.2, q.x * q.x);
            v = mix(84.0, 98.0, q.y) / 223.0;
            strength = 1.0 - ease(2.0, 3.2, age);
        }
        // the section that had this age when the drop left it (its lumps left out, they are small)
        let x = f.wave.w * born - age * f.wave.w * beat;
        let uv = table_uv(age, v);
        let s = textureSampleLevel(place_t, edge, uv, 0.0);
        let w = textureSampleLevel(flow_t, edge, uv, 0.0).xy;
        p = vec3(x, s.y * ky, s.x * kz + bend_at(x));
        // gusts: the crest smokes here and not there
        let gust = textureSampleLevel(pattern_t, linear, vec2(x * 0.037, born * 0.05), 1.0).b * 0.6 + textureSampleLevel(pattern_t, linear, vec2(x * 0.12, 0.4 + born * 0.09), 0.0).b * 0.4;
        strength *= mix(1.0, ease(0.42, 0.72, gust), mist);
        vel = vec3(0.0, w.y * speed * f.wave.y, (w.x - f.sheet.w) * speed * f.wave.z);
        let wild = vec3(q.z - 0.5, hash1(turn + 14u), hash1(turn + 15u) - 0.5);
        if (kind < 4u) { vel += wild * vec3(1.6, 2.6, 1.6) * mix(1.0, 0.5, mist); }
        else { vel = vec3(wild.x * 4.0, 1.5 + 6.0 * wild.y * wild.y, vel.z * 0.3 + 1.0 + 3.5 * wild.z); }
    } else {
        // off the rider's rails
        let j = u32(q.x * 96.0) % 96u;
        let a = f.trail[j]; let b = f.fling[j];
        let since = t - b.w;
        strength = a.w * step(since, 1.1);
        p = a.xyz; vel = b.xyz * mix(0.45, 1.0, q.y) + vec3(q.z - 0.5, q.y - 0.4, hash1(turn + 14u) - 0.5) * 1.7;
        return drop(k, p, vel, since, 1.1, mist, strength, r[2], r[5], 2.4);
    }
    // the world walks with the crest; drops that left it do not
    return drop(k, p, vel, old, life, mist, strength, r[2], r[5], 1.0);
}
fn drop(k: u32, p0: vec3<f32>, v0: vec3<f32>, old: f32, life: f32, mist: f32, strength: f32, r: f32, seed: f32, body: f32) -> Out {
    var o: Out;
    let pace = f.sheet.w * f.wave.x / f.sheet.z * f.wave.z;
    let wind = WIND + vec3(0.0, 0.0, -pace);
    // air takes hold of mist at once and of drops slowly
    let drag = mix(0.7, 3.2, mist);
    let k1 = (1.0 - exp(-drag * old)) / drag;
    let fall = mix(9.81, 1.2, mist);
    let p = p0 + wind * old + (v0 - wind) * k1 - vec3(0.0, fall * 0.5 * old * old, 0.0) * mix(0.8, 0.6, mist);
    let vel = wind + (v0 - wind) * exp(-drag * old) - vec3(0.0, fall * old, 0.0);
    let u = old / life;
    let size = mix(0.0035 + 0.013 * r * r * r, (0.16 + 0.75 * u + 0.25 * r) * mix(1.0, 0.55, step(2.0, body)), mist);
    let way = normalize(p - f.eye.xyz); let far = distance(p, f.eye.xyz);
    let c = array(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
    // fast drops are drawn out along their way
    var up = normalize(cross(cross(way, vel + vec3(0.0, 1e-3, 0.0)), way));
    let side = normalize(cross(way, up));
    let long = mix(1.0 + min(length(vel) * 0.004 / size, 1.6), 1.0, mist);
    let real = max(size, far * f.size.z * 0.65);
    let q = p + (side * c[k].x + up * c[k].y * long) * real;
    o.clip = f.vp * vec4(q, 1.0);
    o.uv = c[k];
    let l = light_at(p);
    if (l.x < -0.25 && old > 0.12 || strength < 0.02 || far < 0.35) { o.clip = vec4(0.0, 0.0, -1.0, 1.0); }
    let s = max(dot(way, f.sun.xyz), 0.0);
    // lit from behind it burns
    let sun = f.sun_c.rgb * through(max(l.y, 0.0)) * (0.16 + 0.55 * pow(s, 6.0) + 0.7 * pow(s, 40.0));
    let dome = sky(vec3(0.0, 1.0, 0.0)) * 0.75;
    let fade = ease(0.0, 0.06, u) * (1.0 - ease(0.35, 1.0, u));
    let small = (size * size) / (real * real);
    let a = mix(0.85, 0.021 * body, mist) * fade * strength * mix(small, 1.0, mist) * ease(0.5, mix(3.5, 7.0, mist), far);
    o.c = vec4(min(max(haze(sun + dome, way, far), vec3(0.0)), vec3(30.0)), a);
    o.kind = vec2(mist, seed);
    return o;
}
@fragment fn fs(i: Out) -> @location(0) vec4<f32> {
    let d = length(i.uv);
    if (d > 1.0) { discard; }
    let puff = textureSampleLevel(pattern_t, linear, i.uv * 0.09 + i.kind.y * 7.0, 1.0);
    let soft = pow(1.0 - d * d, 1.6) * ease(0.15, 0.75, puff.b * 0.9 + 0.35 * (1.0 - d));
    var a = i.c.a * mix(1.0 - ease(0.5, 1.0, d), soft, i.kind.x);
    // melts into what it touches
    let z = textureLoad(depth_t, vec2<i32>(i.clip.xy), 0);
    let near = 0.05 / max(i.clip.z, 1e-6); let there = 0.05 / max(z, 1e-6);
    a = clamp(a, 0.0, 1.0);
    a *= clamp((there - near) / mix(0.05, 0.6, i.kind.x), 0.0, 1.0);
    return vec4(i.c.rgb * a, a);
}
