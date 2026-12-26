//! Hardware ray-traced water reflections for the island (`wgpu_ray_query`).
//!
//! The same idea as Neptune's `ocean_rt` (xirtus/neptune PR 1, after gelatin-native's portable
//! ray-query passes): the sea and inland water trace a real reflection ray against the island's
//! static geometry (terrain, town / harbour / cliffs / cascade, roads) instead of the one-tap
//! screen-space guess. An on-screen hit takes the lit scene colour; an off-screen hit is shaded
//! from a per-vertex albedo baked here, the triangle normal, sky ambient and a sun shadow ray.
//! Boats, trees and other instanced things stay with the screen-space path.
//!
//! Turns on by itself when the adapter has `EXPERIMENTAL_RAY_QUERY` (Metal, Vulkan with
//! VK_KHR_ray_query, DX12 DXR 1.1, Mesa lavapipe). `FP_RT=0` forces the old path.

use crate::mesh::{mat, Mesh};

/// Marker that opens the replaceable ray-query hook region in `water.wgsl`.
const REGION_BEGIN: &str = "// @@FP_WATER_RT_BEGIN";
/// Marker that closes the replaceable ray-query hook region in `water.wgsl`.
const REGION_END: &str = "// @@FP_WATER_RT_END";

/// Ray-query implementation of the `rt_reflect` hook in `water.wgsl`.
const RT_WGSL: &str = r#"
@group(2) @binding(0) var rt_tlas: acceleration_structure;
@group(2) @binding(1) var<storage, read> rt_pos: array<f32>;
@group(2) @binding(2) var<storage, read> rt_idx: array<u32>;
@group(2) @binding(3) var<storage, read> rt_albedo: array<vec4f>;
// per BLAS geometry: x = first index, y = first vertex
@group(2) @binding(4) var<uniform> rt_geom: array<vec4u, 4>;

fn rt_vertex(i: u32) -> vec3f {
    return vec3f(rt_pos[i * 3u], rt_pos[i * 3u + 1u], rt_pos[i * 3u + 2u]);
}

fn rt_blocked(o: vec3f, dir: vec3f, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, t_max, o, dir));
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE;
}

// rgb = reflected radiance, a = weight (0 = sky / not traced). `ssr` is the one-tap screen-space
// hit taken `ssr_d` metres along the ray: boats, trees and people are not in the TLAS, so when SSR
// found something nearer than the traced static hit, the traced hit yields to it.
fn rt_reflect(p: vec3f, r: vec3f, ssr: vec4f, ssr_d: f32) -> vec4f {
    let w = rt_trace(p, r);
    let nearer_ssr = select(0.0, ssr.a, w.a > 0.0 && rt_last_t > ssr_d * 1.25);
    return vec4f(w.rgb, w.a * (1.0 - nearer_ssr));
}

var<private> rt_last_t: f32 = 0.0;

fn rt_trace(p: vec3f, r: vec3f) -> vec4f {
    if (r.y <= 0.0) { return vec4f(0.0); }
    let dir = normalize(r);
    let o = p + vec3f(0.0, 0.04, 0.0);
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.08, 6000.0, o, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) { return vec4f(0.0); }
    let hp = o + dir * hit.t;
    rt_last_t = hit.t;
    // grazing rays skim the waves and hit the sand / sea floor right at the waterline, which the
    // water itself hides (and which is unlit underwater): leave those to SSR and the sky
    if (hp.y < o.y + 0.35) { return vec4f(0.0); }

    // 1. on screen and not hidden: the real lit colour from the opaque scene copy
    let c = g.view_proj * vec4f(hp, 1.0);
    if (c.w > 0.1) {
        let ndc = c.xy / c.w;
        let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (all(uv > vec2f(0.002)) && all(uv < vec2f(0.998))) {
            let sd = textureSampleLevel(t_scene_depth, s_clamp, uv, 0);
            if (sd > 0.0 && abs(linear_depth(sd) - c.w) < 0.25 + c.w * 0.02) {
                return vec4f(textureSampleLevel(t_scene, s_clamp, uv, 0.0).rgb, 1.0);
            }
        }
    }

    // 2. off screen or behind something: baked albedo, triangle normal, sky + traced sun
    let gm = rt_geom[min(hit.geometry_index, 3u)];
    let base = gm.x + hit.primitive_index * 3u;
    let i0 = rt_idx[base] + gm.y;
    let i1 = rt_idx[base + 1u] + gm.y;
    let i2 = rt_idx[base + 2u] + gm.y;
    let a = rt_vertex(i0);
    let cr = cross(rt_vertex(i1) - a, rt_vertex(i2) - a);
    // zero-area triangles (welded strips, collapsed LODs) have no normal: face the ray
    var n = -dir;
    let cl = length(cr);
    if (cl > 1e-12) { n = cr / cl; }
    if (dot(n, dir) > 0.0) { n = -n; }
    let bc = hit.barycentrics;
    let alb = rt_albedo[i0].rgb * (1.0 - bc.x - bc.y) + rt_albedo[i1].rgb * bc.x + rt_albedo[i2].rgb * bc.y;
    let l = sun_dir();
    var lit = 0.0;
    let ndl = max(dot(n, l), 0.0);
    if (ndl > 0.0 && !rt_blocked(hp + n * 0.05, l, 4000.0)) { lit = ndl; }
    // ambient from the upper sky hemisphere; downward faces (pier decks, boat hulls, overhangs)
    // still see the bright water and sky bounce under them, so keep a floor instead of black.
    // (normalize(n + up) is NaN for n = -up, which painted pier undersides black.)
    let up_n = normalize(vec3f(n.x, max(n.y, 0.0) + 0.6, n.z));
    let amb = sky_reflect(up_n) * (0.6 + 0.4 * max(n.y, 0.0));
    var col = alb * (amb + sun_radiance() * lit * (1.0 / 3.14159265));
    col = apply_fog(col, hp);
    // NaN / Inf guard: never write garbage into the reflection
    if (!(all(col == col)) || any(abs(col) > vec3f(1e4))) { return vec4f(0.0); }
    return vec4f(max(col, vec3f(0.0)), 1.0);
}
"#;

/// Whether the device can run the ray-traced water.
pub fn supported(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
}

/// `FP_RT=0` turns the ray-traced water off even where the GPU has ray queries.
pub fn wanted() -> bool {
    std::env::var("FP_RT").map_or(true, |v| v != "0")
}

/// Ray-query variant of the water shader source: `enable wgpu_ray_query;` and the hook region
/// swapped for [`RT_WGSL`]. `None` when the source has no hook region.
pub fn patch_water_src(src: &str) -> Option<String> {
    let b = src.find(REGION_BEGIN)?;
    let e = src.find(REGION_END)? + REGION_END.len();
    (e > b).then(|| format!("enable wgpu_ray_query;\n{}{}{}", &src[..b], RT_WGSL, &src[e..]))
}

/// Linear albedo the ray-traced reflection uses for a vertex of the island's opaque content.
fn vertex_albedo(m: u32, c: [f32; 4]) -> [f32; 3] {
    let tint = [c[0], c[1], c[2]];
    let mul = |b: [f32; 3]| [b[0] * tint[0], b[1] * tint[1], b[2] * tint[2]];
    let paint = |k: f32| [tint[0] * k, tint[1] * k, tint[2] * k];
    let a = match m {
        mat::WORN_STONE => paint(0.95),
        mat::PLASTER | mat::ASHLAR | mat::DRESSED_STONE => mul([0.78, 0.74, 0.66]),
        mat::ROOF_TILE => mul([0.55, 0.27, 0.16]),
        mat::STONE_BLOCK | mat::COBBLE => mul([0.58, 0.54, 0.46]),
        mat::WOOD_PLANK | mat::BARK => mul([0.32, 0.24, 0.17]),
        mat::METAL | mat::IRON => mul([0.45, 0.45, 0.46]),
        mat::GLASS_DARK => [0.03, 0.035, 0.04],
        mat::ASPHALT | mat::COURT => mul([0.09, 0.09, 0.09]),
        mat::FOLIAGE => mul([0.10, 0.17, 0.06]),
        mat::LEAF => mul([1.0; 3]),
        mat::ROCK => mul([0.25, 0.24, 0.22]),
        mat::CONCRETE => mul([0.50, 0.49, 0.46]),
        mat::COPPER => mul([0.30, 0.48, 0.40]),
        mat::EMISSIVE => paint(0.2),
        _ => paint(0.8),
    };
    a.map(|x| x.clamp(0.0, 0.95))
}

/// Terrain albedo from height above the sea and slope: wet sand, dry sand, scrub, rock.
fn terrain_albedo(y: f32, ny: f32) -> [f32; 3] {
    if ny < 0.72 {
        [0.27, 0.25, 0.22]
    } else if y < 0.6 {
        [0.36, 0.31, 0.23]
    } else if y < 2.2 {
        [0.62, 0.55, 0.42]
    } else {
        [0.20, 0.25, 0.12]
    }
}

/// Ray-tracing scene for the water: one BLAS (terrain, opaque content, roads) in one TLAS.
pub struct WaterRt {
    pub bgl: wgpu::BindGroupLayout,
    pub bg: wgpu::BindGroup,
    _tlas: wgpu::Tlas,
    _blas: wgpu::Blas,
    pub triangles: u64,
}

impl WaterRt {
    pub fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain_pos: &[[f32; 3]],
        terrain_idx: &[u32],
        meshes: &[(&Mesh, &[u32])],
    ) -> Self {
        use wgpu::util::DeviceExt;
        // concatenated positions / indices / albedo; indices stay local to their geometry
        let mut pos: Vec<[f32; 3]> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        let mut alb: Vec<[f32; 4]> = Vec::new();
        let mut parts: Vec<(u32, u32, u32, u32)> = Vec::new(); // first_vertex, vertex_count, first_index, index_count

        // terrain: per-vertex normal from its triangles for the slope test
        {
            let fv = pos.len() as u32;
            let fi = idx.len() as u32;
            let mut ny = vec![[0.0f32; 3]; terrain_pos.len()];
            for t in terrain_idx.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| bevy_math::Vec3::from_array(terrain_pos[i as usize]));
                let n = (b - a).cross(c - a);
                for &i in t {
                    let s = &mut ny[i as usize];
                    s[0] += n.x;
                    s[1] += n.y;
                    s[2] += n.z;
                }
            }
            for (p, n) in terrain_pos.iter().zip(&ny) {
                let n = bevy_math::Vec3::from_array(*n).normalize_or(bevy_math::Vec3::Y);
                let a = terrain_albedo(p[1], n.y.abs());
                pos.push(*p);
                alb.push([a[0], a[1], a[2], 1.0]);
            }
            idx.extend_from_slice(terrain_idx);
            parts.push((fv, terrain_pos.len() as u32, fi, terrain_idx.len() as u32));
        }
        for (m, picked) in meshes.iter().filter(|(_, picked)| !picked.is_empty()) {
            let fv = pos.len() as u32;
            let fi = idx.len() as u32;
            // only the vertices the picked triangles use
            let mut at = vec![u32::MAX; m.vertices.len()];
            for &i in *picked {
                let slot = &mut at[i as usize];
                if *slot == u32::MAX {
                    *slot = pos.len() as u32 - fv;
                    let v = &m.vertices[i as usize];
                    pos.push(v.pos);
                    let a = vertex_albedo(v.mat, v.color);
                    alb.push([a[0], a[1], a[2], 1.0]);
                }
                idx.push(*slot);
            }
            parts.push((fv, pos.len() as u32 - fv, fi, picked.len() as u32));
        }
        parts.truncate(4);

        let usage = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE;
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("water rt positions"), contents: bytemuck::cast_slice(&pos), usage });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("water rt indices"), contents: bytemuck::cast_slice(&idx), usage });
        let ab = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("water rt albedo"), contents: bytemuck::cast_slice(&alb), usage: wgpu::BufferUsages::STORAGE });
        let mut geom = [[0u32; 4]; 4];
        for (k, p) in parts.iter().enumerate() {
            geom[k] = [p.2, p.0, 0, 0];
        }
        let gb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("water rt geometry"), contents: bytemuck::cast_slice(&geom), usage: wgpu::BufferUsages::UNIFORM });

        let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = parts
            .iter()
            .map(|p| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: p.1,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(p.3),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            })
            .collect();
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor { label: Some("water rt blas"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
        );
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("water rt tlas"),
            max_instances: 1,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        tlas[0] = Some(wgpu::TlasInstance::new(&blas, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0, 0xFF));
        let geoms: Vec<wgpu::BlasTriangleGeometry> = parts
            .iter()
            .zip(&sizes)
            .map(|(p, size)| wgpu::BlasTriangleGeometry {
                size,
                vertex_buffer: &vb,
                first_vertex: p.0,
                vertex_stride: 12,
                index_buffer: Some(&ib),
                first_index: Some(p.2),
                transform_buffer: None,
                transform_buffer_offset: None,
            })
            .collect();
        let mut enc = device.create_command_encoder(&Default::default());
        enc.build_acceleration_structures([&wgpu::BlasBuildEntry { blas: &blas, geometry: wgpu::BlasGeometries::TriangleGeometries(geoms) }], [&tlas]);
        queue.submit(Some(enc.finish()));

        let frag = wgpu::ShaderStages::FRAGMENT;
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: frag,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water rt"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: frag, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None },
                storage(1),
                storage(2),
                storage(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: frag,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water rt"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::AccelerationStructure(&tlas) },
                wgpu::BindGroupEntry { binding: 1, resource: vb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ib.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: gb.as_entire_binding() },
            ],
        });
        Self { bgl, bg, _tlas: tlas, _blas: blas, triangles: idx.len() as u64 / 3 }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn water_shader_has_the_rt_hook_region() {
        let src = include_str!("shaders/water.wgsl");
        let patched = super::patch_water_src(src).expect("hook region");
        assert!(patched.starts_with("enable wgpu_ray_query;"));
        assert_eq!(patched.matches("fn rt_reflect(").count(), 1);
    }
}
