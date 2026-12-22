// SPDX-License-Identifier: MPL-2.0

@group(0) @binding(7) var<storage, read> gaussian_tile: ReliefTile;
@group(0) @binding(8) var<storage, read_write> gaussian_depths: array<vec4<f32>>;

fn clear_gaussian_debug(index: u32) {
    gaussian_depths[index] = vec4<f32>(0.0);
}

fn write_gaussian_debug(index: u32, hit: vec4<f32>) {
    gaussian_depths[index] = hit;
}

fn gaussian_jet(uv: vec2<f32>) -> HoloJet2 {
    var value = vec3<f32>(gaussian_tile.size_height_pad.y, 0.0, 0.0);
    for (var i = 0u; i < min(gaussian_tile.lobe_count_pad.x, 64u); i += 1u) {
        value += eval_gaussian_relief_lobe(gaussian_tile.lobes[i], uv, vec3<f32>(0.0));
    }
    return HoloJet2(value.x, value.y, value.z, 0.0, 0.0, 0.0);
}

fn gaussian_slope_bound() -> f32 {
    return bitcast<f32>(gaussian_tile.lobe_count_pad.z);
}

// uv and ray parameter at the hit. w is one only for a certified crossing inside the tile.
fn gaussian_intersect(tile_index: u32, o_uvw: vec3<f32>, d_uvw: vec3<f32>) -> vec4<f32> {
    if tile_index != gaussian_tile.lobe_count_pad.y
        || abs(d_uvw.z) <= 1.01 * gaussian_slope_bound() * length(d_uvw.xy) + 1e-7 {
        return vec4<f32>(0.0);
    }

    let z_low = (gaussian_tile.size_height_pad.z - o_uvw.z) / d_uvw.z;
    let z_high = (gaussian_tile.size_height_pad.w - o_uvw.z) / d_uvw.z;
    var enter = max(0.0, min(z_low, z_high));
    var exit = max(z_low, z_high);
    for (var axis = 0u; axis < 2u; axis += 1u) {
        if abs(d_uvw[axis]) < 1e-7 {
            if o_uvw[axis] < 0.0 || o_uvw[axis] > 1.0 { return vec4<f32>(0.0); }
        } else {
            let a = -o_uvw[axis] / d_uvw[axis];
            let b = (1.0 - o_uvw[axis]) / d_uvw[axis];
            enter = max(enter, min(a, b));
            exit = min(exit, max(a, b));
        }
    }
    if enter > exit { return vec4<f32>(0.0); }

    let ascending = d_uvw.z > 0.0;
    let a = o_uvw + enter * d_uvw;
    let b = o_uvw + exit * d_uvw;
    let ga = a.z - gaussian_jet(a.xy).h;
    let gb = b.z - gaussian_jet(b.xy).h;
    let slack = 2e-6;
    if (ascending && (ga > slack || gb < -slack))
        || (!ascending && (ga < -slack || gb > slack)) { return vec4<f32>(0.0); }

    for (var i = 0u; i < 18u; i += 1u) {
        let m = 0.5 * (enter + exit);
        let p = o_uvw + m * d_uvw;
        let gap = p.z - gaussian_jet(p.xy).h;
        if (gap < 0.0) == ascending { enter = m; } else { exit = m; }
    }
    let t = 0.5 * (enter + exit);
    let p = o_uvw + t * d_uvw;
    return vec4<f32>(clamp(p.xy, vec2<f32>(0.0), vec2<f32>(1.0)), t, 1.0);
}
