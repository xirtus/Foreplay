// SPDX-License-Identifier: MPL-2.0
// GPU bake of exact pixel-tight 8-strip impostor silhouette bounds directly from
// the freshly rendered 8x8 hemi-octahedral impostor atlas (zero CPU readback,
// zero parameterization mismatch, zero clipping).

@group(0) @binding(0) var imp_leaf_a: texture_2d_array<f32>;
@group(0) @binding(1) var imp_bark_a: texture_2d_array<f32>;
@group(0) @binding(2) var<storage, read_write> imp_cell_strips: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> strip_stats: array<atomic<u32>>;

const IMP_GRID: u32 = 8u;
const IMP_CELL: u32 = 64u;
const STRIPS: u32 = 8u;
const BAND_ROWS: u32 = 8u;

fn cell_occupied(px: i32, py: i32, layer: i32) -> bool {
    let la = textureLoad(imp_leaf_a, vec2<i32>(px, py), layer, 0).a;
    if (la > 0.5) {
        return true;
    }
    let ba = textureLoad(imp_bark_a, vec2<i32>(px, py), layer, 0).a;
    return ba > 0.5;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_impostor_strips(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x;
    let gy = gid.y;
    let layer = gid.z;
    if (gx >= IMP_GRID || gy >= IMP_GRID) {
        return;
    }
    let ox = i32(gx * IMP_CELL);
    let oy = i32(gy * IMP_CELL);
    let cell_base = (layer * IMP_GRID * IMP_GRID + gy * IMP_GRID + gx) * STRIPS;
    // 1.5-texel horizontal margin for linear filtering & slight edge safety.
    let margin_x = (1.5 / f32(IMP_CELL)) * 2.0;

    var kept_units = 0u;
    let total_units = 8000u; // 8 strips * 1000 quantized units per cell

    for (var s = 0u; s < STRIPS; s = s + 1u) {
        let r0 = i32(s * BAND_ROWS);
        let r1 = r0 + i32(BAND_ROWS);
        // Check 1 adjacent row above/below so thin branch tips near a band border stay safe.
        let sr0 = max(r0 - 1, 0);
        let sr1 = min(r1 + 1, i32(IMP_CELL));

        var min_x = i32(IMP_CELL);
        var max_x = -1;
        for (var ry = sr0; ry < sr1; ry = ry + 1) {
            for (var rx = 0; rx < i32(IMP_CELL); rx = rx + 1) {
                if (cell_occupied(ox + rx, oy + ry, i32(layer))) {
                    min_x = min(min_x, rx);
                    max_x = max(max_x, rx);
                }
            }
        }

        if (max_x < min_x) {
            // Empty strip sentinel (left > right) -> collapsed in vs_imp.
            imp_cell_strips[cell_base + s] = vec4<f32>(9.0, -9.0, 9.0, -9.0);
        } else {
            let left = clamp((f32(min_x) + 0.5) / f32(IMP_CELL) * 2.0 - 1.0 - margin_x, -1.0, 1.0);
            let right = clamp((f32(max_x) + 0.5) / f32(IMP_CELL) * 2.0 - 1.0 + margin_x, -1.0, 1.0);
            // Exact non-overlapping vertical band coordinates matching draw.wgsl vs_imp.
            let high = 1.0 - (f32(r0) / f32(IMP_CELL)) * 2.0;
            let low = 1.0 - (f32(r1) / f32(IMP_CELL)) * 2.0;
            imp_cell_strips[cell_base + s] = vec4<f32>(left, right, low, high);
            let w_frac = clamp((right - left) * 0.5, 0.0, 1.0);
            kept_units = kept_units + u32(round(w_frac * 1000.0));
        }
    }

    atomicAdd(&strip_stats[0], kept_units);
    atomicAdd(&strip_stats[1], total_units);
}
