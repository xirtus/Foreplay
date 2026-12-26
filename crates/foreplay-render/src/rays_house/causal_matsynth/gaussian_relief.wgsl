// SPDX-License-Identifier: MPL-2.0

struct ReliefQuery {
    uv_pad: vec4<f32>,
    footprint_pad: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> tile: ReliefTile;
@group(0) @binding(1) var<storage, read> queries: array<ReliefQuery>;
@group(0) @binding(2) var<storage, read_write> results: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(arrayLength(&queries), arrayLength(&results)) {
        return;
    }
    let query = queries[id.x];
    let f = query.footprint_pad.xyz;
    var height_m = tile.size_height_pad.y;
    var slope_uv = vec2<f32>(0.0);
    let count = min(tile.lobe_count_pad.x, 64u);
    for (var i = 0u; i < count; i += 1u) {
        let contribution = eval_gaussian_relief_lobe(tile.lobes[i], query.uv_pad.xy, f);
        height_m += contribution.x;
        slope_uv += contribution.yz;
    }
    let inv_size = 1.0 / max(tile.size_height_pad.x, 1e-6);
    results[id.x] = vec4<f32>(height_m, slope_uv * inv_size, 0.0);
}
