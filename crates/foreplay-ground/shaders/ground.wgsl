// SPDX-License-Identifier: MPL-2.0
// Reads a foreplay-ground map. Declare the cells yourself, in the bind group you like:
//
//   @group(G) @binding(B) var<storage, read> ground_cells: array<GroundCell>;
//
// and pass the map's frame: xy = world x, z of the corner of cell (0, 0), z = cell size, and
// the number of cells along x and z.

struct GroundCell {
    height: f32,   // change from the untouched surface, metres
    loose: f32,    // loose soil lying on top, kg/m2
    sat: f32,      // water in the pores, 0..1
    film: f32,     // water on the surface, metres
    wear: f32,     // 0 untouched .. 1 dug or trodden bare
    growth: f32,   // change of the living cover, -1 all gone .. +1
};

fn ground_mix(a: GroundCell, b: GroundCell, t: f32) -> GroundCell {
    return GroundCell(mix(a.height, b.height, t), mix(a.loose, b.loose, t), mix(a.sat, b.sat, t),
        mix(a.film, b.film, t), mix(a.wear, b.wear, t), mix(a.growth, b.growth, t));
}

// The map at world (x, z), smooth between cell centres; the border goes on outside.
fn ground_at(xz: vec2f, frame: vec3f, n: vec2u) -> GroundCell {
    let q = clamp((xz - frame.xy) / frame.z - 0.5, vec2f(0.0), vec2f(n - 1u));
    let i = vec2u(q);
    let j = min(i + 1u, n - 1u);
    let t = q - vec2f(i);
    return ground_mix(ground_mix(ground_cells[i.y * n.x + i.x], ground_cells[i.y * n.x + j.x], t.x),
        ground_mix(ground_cells[j.y * n.x + i.x], ground_cells[j.y * n.x + j.x], t.x), t.y);
}
