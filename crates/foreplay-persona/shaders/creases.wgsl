// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// A person's own wrinkles in a game's skin shader, as deep as the years left them and as the muscles fold them now.
// The rows are src/aging/table.rs (`CreaseTable`), in a buffer of the host's choice. The host defines:
//     fn crease_row(i: u32) -> vec4<f32>
// with row 0 the first of the table, or all zero for somebody without wrinkles.

fn crease_ease(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }

// How deep a place on a line is now (millimetres) and how wide (centimetres). `r` is its first row.
fn crease_node(a: vec4<f32>, r: u32, slack: f32) -> vec2<f32> {
    let b = crease_row(r + 1u);
    let habit = u32(a.w); let two = crease_row(3u + habit / 2u);
    let now = select(two.xy, two.zw, (habit & 1u) == 1u);
    let doing = 1.15 * mix(now.y, now.x, clamp(a.x / 1.2 + 0.5, 0.0, 1.0));
    let fold = crease_ease((doing - b.z) / 0.5) * pow(clamp(doing, 0.0, 1.0), 0.6) * b.w * slack;
    return vec2(b.x * min(sqrt(b.y * b.y + fold * fold), 1.6), fract(a.w));
}

// The slope of the skin (millimetres to a centimetre) in xyz and its height (millimetres, negative in a wrinkle) in w.
// `p` is the place on the person at rest in centimetres, `n` the way the skin faces there, `px` how much of it a pixel covers.
fn crease_relief(p: vec3<f32>, n: vec3<f32>, px: f32) -> vec4<f32> {
    let head = crease_row(0u);
    if (head.x < 1.0) { return vec4(0.0); }
    let frame = crease_row(1u); let more = crease_row(2u);
    let at = vec2(atan2(p.x, p.z - more.x) * frame.y + 0.5 * head.x, (p.y - frame.x) * frame.z);
    if (any(at < vec2(0.0)) || at.x >= head.x || at.y >= head.y) { return vec4(0.0); }
    let cell = u32(at.y) * u32(head.x) + u32(at.x);
    let packed = u32(crease_row(7u + cell / 4u)[cell & 3u]);
    let first = packed >> 7u; let count = packed & 127u;
    var low = vec4(0.0); var rim = vec4(0.0);
    for (var k = first; k < first + count; k++) {
        let i = u32(head.z) + 2u * u32(crease_row(u32(head.w) + k / 4u)[k & 3u]);
        let a = crease_row(i); let b = crease_row(i + 2u);
        let ab = b.xyz - a.xyz; let t = clamp(dot(p - a.xyz, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
        var off = p - (a.xyz + ab * t); let above = dot(off, n);
        off -= n * above; let d = length(off);
        if (abs(above) > 0.45 || d > frame.w) { continue; }
        let now = mix(crease_node(a, i, more.y), crease_node(b, i + 2u, more.y), t);
        let most = max(crease_row(i + 1u).x, crease_row(i + 3u).x);
        let width = now.y * (0.7 + 0.5 * now.x / max(most, 0.05)); let u = d / width;
        let deep = now.x * (1.0 - crease_ease((px / width - 0.5) / 1.5));
        if (u > 3.7 || deep < 0.004) { continue; }
        let soft = sqrt(u * u + 0.05); let v = 0.6 * exp(-1.35 * (soft - 0.2236)); let roll = 0.4 * exp(-u * u / 3.4);
        let way = off / max(d, 1e-5);
        let h = -deep * (v + roll);
        if (h < low.w) { low = vec4(way * (deep * (v * 1.35 * u / soft + roll * 2.0 * u / 3.4) / width), h); }
        let m = (u - 2.9) / 0.8; let r = 0.06 * deep * exp(-m * m);
        if (r > rim.w) { rim = vec4(way * (-2.0 * m / 0.8 * r / width), r); }
    }
    return low + rim;
}
// What a wrinkle does to the colour: blood shows in its floor, and less light gets out.
fn crease_colour(height: f32) -> vec3<f32> { return mix(vec3(1.0), vec3(0.66, 0.52, 0.47), 0.55 * clamp(-height, 0.0, 1.0)); }
