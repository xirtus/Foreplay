// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: the crushed stone a road is made of, one colour and grain to a stone. Used by
// the surface and by the stones that came loose from it, so they match. Needs piece_look.wgsl.

fn rh(i: vec2<i32>, s: u32) -> u32 {
    var h = u32(i.x) * 374761393u + u32(i.y) * 668265263u + s * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = (h ^ (h >> 15u)) * 2654435761u;
    return h ^ (h >> 16u);
}
fn rf(h: u32, k: u32) -> f32 {
    var x = (h + k * 2654435769u) * 747796405u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((x >> 22u) ^ x) / 4294967296.0;
}

fn stone_colour(id: u32, q: vec2<f32>, px: f32) -> vec3<f32> {
    let k = rf(id, 20u);
    var c = vec3<f32>(0.150, 0.144, 0.134);
    if (k < 0.22) { c = vec3<f32>(0.232, 0.218, 0.192); }
    else if (k < 0.42) { c = vec3<f32>(0.088, 0.088, 0.090); }
    else if (k < 0.54) { c = vec3<f32>(0.190, 0.148, 0.112); }
    else if (k < 0.63) { c = vec3<f32>(0.330, 0.300, 0.248); }
    else if (k < 0.70) { c = vec3<f32>(0.150, 0.098, 0.074); }
    c *= 0.78 + 0.44 * rf(id, 21u);
    // crystals and a vein now and then
    let g = vn(vec3<f32>(q * 1500.0, rf(id, 22u) * 60.0)) * keep(0.0007, px);
    let m = vn(vec3<f32>(q * 420.0, rf(id, 23u) * 60.0)) * keep(0.0024, px);
    c *= 1.0 + 0.34 * g + 0.22 * m;
    return c;
}
const STONE_MEAN = vec3<f32>(0.160, 0.146, 0.127);
const DUST = vec3<f32>(0.255, 0.212, 0.158);
