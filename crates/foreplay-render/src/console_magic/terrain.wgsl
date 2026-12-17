// MPL-2.0. See TerrainBasis::mask for the scalar reference.
@group(0) @binding(0) var<storage, read> packed: array<u32, 512>;
@group(0) @binding(1) var<storage, read> points: array<vec2f>;
var<workgroup> basis: array<u32, 512>;

fn texel(field: u32, cell: vec2i) -> f32 {
    let pos = vec2u(cell & vec2i(31));
    let i = field * 1024u + pos.y * 32u + pos.x;
    return f32((basis[i / 4u] >> (8u * (i % 4u))) & 255u) / 255.0;
}

fn triangle(field: u32, p: vec2f) -> f32 {
    let cell = vec2i(floor(p));
    let f = fract(p);
    let upper = f.x + f.y > 1.0;
    let w = select(f, vec2f(1.0) - f.yx, upper);
    let base = texel(field, cell + vec2i(select(0, 1, upper)));
    return base + w.x * (texel(field, cell + vec2i(1, 0)) - base)
                + w.y * (texel(field, cell + vec2i(0, 1)) - base);
}

fn stage_terrain(lane: u32) {
    for (var i = lane; i < 512u; i += 64u) {
        basis[i] = packed[i];
    }
    workgroupBarrier();
}

fn terrain_mask(p: vec2f, params: vec4f) -> f32 {
    let u = params.x * p;
    let v = 1.618034 * vec2f(0.6 * p.x - 0.8 * p.y, 0.8 * p.x + 0.6 * p.y);
    if (!all(abs(vec4f(u, v)) <= vec4f(1e9))) {
        return 0.0;
    }
    let x = (triangle(0u, u) - triangle(1u, v)) * params.y + triangle(0u, u * 1.41421356);
    let y = (x - params.z) * triangle(1u, v * 1.57079633) + params.w;
    let finite = (bitcast<u32>(y) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, clamp(y, 0.0, 1.0), finite);
}
