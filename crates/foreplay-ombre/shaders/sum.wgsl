// SPDX-License-Identifier: MPL-2.0
// How much of each stuff the sunlight has met on its way to each depth.
@group(0) @binding(0) var from_t: texture_3d<f32>;
@group(0) @binding(1) var to_t: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn pile(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(from_t);
    if (any(id.xy >= n.xy)) { return; }
    var sum = vec4f(0.0);
    for (var z = 0u; z < n.z; z++) { sum += textureLoad(from_t, vec3u(id.xy, z), 0); textureStore(to_t, vec3u(id.xy, z), sum); }
}
