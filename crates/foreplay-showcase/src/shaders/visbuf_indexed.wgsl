// ===================================================== visibility buffer, indexed
// Fixed-function variant of `vs_visbuf` / `fs_visbuf` (render/visbuf.rs) for
// devices with PRIMITIVE_INDEX + MULTI_DRAW_INDIRECT_COUNT + INDIRECT_FIRST_INSTANCE:
// the culled clusters are drawn with `multi_draw_indexed_indirect_count` from
// the DAG's own index buffer (post-transform vertex cache reuse instead of 3
// pulls per triangle); `first_instance` carries the compacted cluster slot and
// the triangle id is `first_index / 3 + primitive_index`. Built as its own
// module (`enable primitive_index;`) on top of the scene shader.

struct VbIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) mat: u32,
    @location(5) aux: f32,
    @location(6) wind: f32,
    @location(7) ao: f32,
}

struct VbxOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) slot: u32,
}

@vertex
fn vs_visbuf_indexed(v: VbIn, @builtin(instance_index) slot: u32) -> VbxOut {
    var i: VIn;
    i.pos = v.pos;
    i.normal = v.normal;
    i.uv = v.uv;
    i.color = v.color;
    i.mat = v.mat;
    i.aux = v.aux;
    i.wind = v.wind;
    i.ao = v.ao;
    i.m0 = vec4f(1.0, 0.0, 0.0, 0.0);
    i.m1 = vec4f(0.0, 1.0, 0.0, 0.0);
    i.m2 = vec4f(0.0, 0.0, 1.0, 0.0);
    i.m3 = vec4f(0.0, 0.0, 0.0, 1.0);
    i.n0 = vec4f(1.0, 0.0, 0.0, 0.0);
    i.n1 = vec4f(0.0, 1.0, 0.0, 0.0);
    i.n2 = vec4f(0.0, 0.0, 1.0, 0.0);
    i.tint = vec4f(1.0, 1.0, 1.0, 0.0);
    var o: VbxOut;
    o.pos = transform(i).pos;
    o.slot = slot;
    return o;
}

@fragment
fn fs_visbuf_indexed(i: VbxOut, @builtin(primitive_index) prim: u32, @builtin(front_facing) ff: bool) -> @location(0) u32 {
    let tri = vb_draws[i.slot].first_index / 3u + prim;
    return (tri + 1u) | select(VB_BACK, 0u, ff);
}
