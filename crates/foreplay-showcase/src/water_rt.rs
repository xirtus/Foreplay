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

use crate::mesh::{mat, Mesh, Vertex};
use std::borrow::Cow;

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

/// Compact indices are numbered by first appearance, exactly as in the
/// original concatenated arrays. Geometry order matters to the reflection
/// shader, which resolves a ray hit by geometry and primitive index.
struct ReflectedMesh<'a> {
    vertices: Cow<'a, [Vertex]>,
    forward: Option<crate::render::ForwardUpload<'a>>,
    order: Vec<u32>,
    indices: Vec<u32>,
}

impl<'a> ReflectedMesh<'a> {
    fn above_ground(mesh: Cow<'a, Mesh>, key: Option<u64>, low: impl Fn(f32, f32) -> f32 + Sync) -> Self {
        // Cache one bit per vertex. A crossing triangle keeps even its
        // buried vertices, so the map is independent of the remapped IDs.
        const PREFIX: &str = "island-reflection-mask-";
        let size = mesh.vertices.len().div_ceil(8);
        let cache = key.and_then(|k| {
            let key = crate::cave::file::hash(k, include_bytes!("water_rt.rs"));
            Some((crate::cave::file::folder()?, key))
        });
        let kept = cache.as_ref().and_then(|(dir, key)| {
            crate::cooked::load(dir, PREFIX, *key, size).filter(|bits| bits.len() == size)
        });
        let buried = kept.unwrap_or_else(|| {
            let mut bits = vec![0u8; size];
            crate::workers::fill(&mut bits, |k, byte| {
                for (bit, v) in mesh.vertices[k * 8..].iter().take(8).enumerate() {
                    let [x, y, z] = v.pos;
                    if y < low(x, z) - 0.5 {
                        *byte |= 1 << bit;
                    }
                }
            });
            if let Some((dir, key)) = cache
                && let Err(e) = crate::cooked::store(&dir, PREFIX, key, &bits)
            {
                crate::load_log::note(&format!("[render] reflection mask not cached: {e}"));
            }
            bits
        });
        Self::whole(mesh, |tri| !tri.iter().all(|&i| buried[i as usize / 8] & (1 << (i % 8)) != 0))
    }

    fn whole(mesh: Cow<'a, Mesh>, keep: impl Fn(&[u32; 3]) -> bool) -> Self {
        match mesh {
            Cow::Borrowed(m) => Self::new(Cow::Borrowed(&m.vertices), Cow::Borrowed(&m.indices), keep),
            Cow::Owned(m) => Self::new(Cow::Owned(m.vertices), Cow::Owned(m.indices), keep),
        }
    }

    fn new(vertices: Cow<'a, [Vertex]>, picked: Cow<'_, [u32]>, keep: impl Fn(&[u32; 3]) -> bool) -> Self {
        let mut at = vec![u32::MAX; vertices.len()];
        let mut order = Vec::with_capacity(vertices.len().min(picked.len()));
        let mut remap = |i: u32| {
            let slot = &mut at[i as usize];
            if *slot == u32::MAX {
                *slot = order.len() as u32;
                order.push(i);
            }
            *slot
        };
        let indices = match picked {
            Cow::Borrowed(src) => {
                let mut indices = Vec::with_capacity(src.len());
                for tri in src.as_chunks::<3>().0 {
                    if keep(tri) {
                        indices.extend(tri.map(&mut remap));
                    }
                }
                indices
            }
            Cow::Owned(mut indices) => {
                // The output cursor never overtakes the input. Reuse the original
                // allocation even when a buried triangle leaves a gap.
                let triangles = indices.as_chunks_mut::<3>().0;
                let mut kept = 0;
                for read in 0..triangles.len() {
                    let tri = triangles[read];
                    if keep(&tri) {
                        triangles[kept] = tri.map(&mut remap);
                        kept += 1;
                    }
                }
                indices.truncate(kept * 3);
                indices
            }
        };
        Self { vertices, forward: None, order, indices }
    }
}

const CHUNK: usize = 4096;

/// Advance the full mesh copy just far enough for the current reflection
/// batch. First-use IDs are usually local, but may skip, reverse or omit
/// arbitrary vertices. Always copy the full mesh exactly once, in order.
fn interleave(
    vertices: &[Vertex],
    order: &[u32],
    mut copy: impl FnMut(usize, &[Vertex]),
    mut reflect: impl FnMut(&[u32]),
) {
    let mut copied = 0;
    for part in order.chunks(CHUNK) {
        let end = *part.iter().max().unwrap() as usize + 1;
        if end > copied {
            copy(copied, &vertices[copied..end]);
            copied = end;
        }
        reflect(part);
    }
    if copied < vertices.len() {
        copy(copied, &vertices[copied..]);
    }
}

fn gather(vertices: &[Vertex], part: &[u32], positions: &mut [[f32; 3]], colors: &mut [[f32; 4]]) {
    for ((p, a), &i) in positions.iter_mut().zip(colors).zip(part) {
        let v = &vertices[i as usize];
        *p = v.pos;
        let [r, g, b] = vertex_albedo(v.mat, v.color);
        *a = [r, g, b, 1.0];
    }
}

/// Emit bounded batches of exactly the vertices in the BLAS, with the same
/// slope-derived terrain and material-derived island albedos.
fn stream_vertices<'a>(
    terrain: &[[f32; 3]],
    triangles: &[u32],
    sections: impl IntoIterator<Item = ReflectedMesh<'a>>,
    mut send: impl FnMut(&[[f32; 3]], &[[f32; 4]]),
) {
    use bevy_math::Vec3;
    let mut colors = Vec::with_capacity(CHUNK);
    {
        let mut normals = vec![Vec3::ZERO; terrain.len()];
        for tri in triangles.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| Vec3::from_array(terrain[i as usize]));
            let n = (b - a).cross(c - a);
            for &i in tri {
                normals[i as usize] += n;
            }
        }
        for (p, n) in terrain.chunks(CHUNK).zip(normals.chunks(CHUNK)) {
            colors.clear();
            colors.extend(p.iter().zip(n).map(|(p, n)| {
                let [r, g, b] = terrain_albedo(p[1], n.normalize_or(Vec3::Y).y.abs());
                [r, g, b, 1.0]
            }));
            send(p, &colors);
        }
    }
    let mut positions = vec![[0.0; 3]; CHUNK];
    colors.resize(CHUNK, [0.0; 4]);
    // Consume each source as it streams so the BLAS scratch allocation
    // never overlaps the one-shot vertex arrays.
    for section in sections {
        let mut reflect = |part: &[u32]| {
            gather(&section.vertices, part, &mut positions, &mut colors);
            send(&positions[..part.len()], &colors[..part.len()]);
        };
        if let Some(mut upload) = section.forward {
            interleave(&section.vertices, &section.order, |first, v| upload.write(first, v), reflect);
            upload.finish();
        } else {
            for part in section.order.chunks(CHUNK) {
                reflect(part);
            }
        }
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
    /// Pack a list of triangle selections, keeping each geometry's local indices.
    pub fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain_pos: &[[f32; 3]],
        terrain_idx: &[u32],
        meshes: &[(&Mesh, &[u32])],
    ) -> Self {
        let sections = meshes.iter().filter(|(_, picked)| !picked.is_empty()).take(3)
            .map(|(m, picked)| ReflectedMesh::new(Cow::Borrowed(&m.vertices), Cow::Borrowed(picked), |_| true)).collect();
        Self::from_sections(device, queue, terrain_pos, terrain_idx, sections, Self::binding_layout(device))
    }

    /// Keep every triangle formerly selected by the above-ground filter.
    /// Compact in the same pass instead of retaining a second island-sized
    /// list of original corner IDs until after the BLAS build.
    pub(crate) fn build_island<'a>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl: wgpu::BindGroupLayout,
        terrain_pos: &[[f32; 3]],
        terrain_idx: &[u32],
        (opaque, key, forward): (Cow<'a, Mesh>, Option<u64>, Option<crate::render::ForwardUpload<'a>>),
        roads: Cow<'_, Mesh>,
        low: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Self {
        let triangles = opaque.triangle_count();
        let mut visible = ReflectedMesh::above_ground(opaque, key, low);
        visible.forward = forward;
        eprintln!("[render] {} of {} reflected triangles lie in the ground", triangles - visible.indices.len() / 3, triangles);
        let roads = ReflectedMesh::whole(roads, |_| true);
        Self::from_sections(device, queue, terrain_pos, terrain_idx, vec![visible, roads], bgl)
    }

    pub(crate) fn binding_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: frag,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        })
    }

    fn from_sections(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain_pos: &[[f32; 3]],
        terrain_idx: &[u32],
        mut sections: Vec<ReflectedMesh<'_>>,
        bgl: wgpu::BindGroupLayout,
    ) -> Self {
        use wgpu::util::DeviceExt;
        // A fully buried mesh contributes no BLAS geometry, but is still
        // drawn by the forward pass. Finish its upload before dropping it.
        sections.retain_mut(|s| {
            if !s.indices.is_empty() {
                return true;
            }
            if let Some(mut upload) = s.forward.take() {
                upload.write(0, &s.vertices);
                upload.finish();
            }
            false
        });
        let (mut vertices, mut indices) = (terrain_pos.len() as u32, terrain_idx.len() as u32);
        let mut parts = vec![(0u32, vertices, 0u32, indices)];
        for s in &sections {
            let (v, i) = (s.order.len() as u32, s.indices.len() as u32);
            parts.push((vertices, v, indices, i));
            vertices += v;
            indices += i;
        }

        // The three formats have strides of 12, 4 and 16 bytes respectively.
        // Map the destination once per buffer, as create_buffer_init does,
        // and feed it directly instead of creating three full CPU copies.
        let extra = crate::render::static_upload_usage(device);
        let buffer = |label, size, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), usage: usage | extra, size, mapped_at_creation: true,
        });
        let usage = wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE;
        let ib = buffer("water rt indices", indices as u64 * 4, usage);
        {
            let mut dst = ib.get_mapped_range_mut(..).expect("mapped water indices");
            let mut offset = 0;
            let mut append = |slice: &[u32]| {
                let bytes = bytemuck::cast_slice(slice);
                dst.slice(offset..offset + bytes.len()).copy_from_slice(bytes);
                offset += bytes.len();
            };
            append(terrain_idx);
            for s in &mut sections {
                append(&std::mem::take(&mut s.indices));
            }
            debug_assert_eq!(offset, indices as usize * 4);
        }
        ib.unmap();

        let vb = buffer("water rt positions", vertices as u64 * 12, usage);
        let ab = buffer("water rt albedo", vertices as u64 * 16, wgpu::BufferUsages::STORAGE);
        {
            let mut pos = vb.get_mapped_range_mut(..).expect("mapped water positions");
            let mut alb = ab.get_mapped_range_mut(..).expect("mapped water albedo");
            let mut offset = 0;
            stream_vertices(terrain_pos, terrain_idx, sections, |p, a| {
                let end = offset + p.len();
                pos.slice(offset * 12..end * 12).copy_from_slice(bytemuck::cast_slice(p));
                alb.slice(offset * 16..end * 16).copy_from_slice(bytemuck::cast_slice(a));
                offset = end;
            });
            debug_assert_eq!(offset, vertices as usize);
        }
        vb.unmap();
        ab.unmap();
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
        Self { bgl, bg, _tlas: tlas, _blas: blas, triangles: indices as u64 / 3 }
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

    #[test]
    fn reflection_stream_keeps_triangle_order_and_materials() {
        use super::*;
        use crate::mesh::Vertex;
        let mesh = Mesh {
            vertices: [0., -1., -2., -3., -0.5].into_iter().enumerate().map(|(i, y)| Vertex {
                pos: [i as f32, y, 0.],
                color: [i as f32 * 0.1, 0.5, 0.75, 1.0],
                mat: mat::PLASTER,
                ..Vertex::default()
            }).collect(),
            indices: vec![2, 1, 3, 4, 1, 3, 0, 3, 4],
        };
        let selected = ReflectedMesh::above_ground(Cow::Borrowed(&mesh), None, |_, _| 0.);
        assert_eq!(selected.order, [4, 1, 3, 0]);
        assert_eq!(selected.indices, [0, 1, 2, 3, 2, 0]);
        let underground = ReflectedMesh::above_ground(Cow::Borrowed(&mesh), None, |_, _| 5.);
        assert!(underground.indices.is_empty());
        assert!(underground.order.is_empty());
        let all = ReflectedMesh::above_ground(Cow::Borrowed(&mesh), None, |_, _| f32::NEG_INFINITY);
        assert_eq!(all.order, [2, 1, 3, 4, 0]);
        assert_eq!(all.indices, [0, 1, 2, 3, 1, 2, 4, 2, 3]);

        let terrain = [[0., 0., 0.], [0., 0., 1.], [1., 0., 0.]];
        let mut positions = Vec::new();
        let mut colors = Vec::new();
        stream_vertices(&terrain, &[0, 1, 2], [selected, all], |p, a| {
            positions.extend_from_slice(p);
            colors.extend_from_slice(a);
        });
        assert_eq!(positions[..3], terrain);
        assert_eq!(colors[..3], [[0.36, 0.31, 0.23, 1.0]; 3]);
        let order = [4, 1, 3, 0, 2, 1, 3, 4, 0];
        for (k, i) in order.into_iter().enumerate() {
            let v = mesh.vertices[i];
            let [r, g, b] = vertex_albedo(v.mat, v.color);
            assert_eq!(positions[3 + k], v.pos);
            assert_eq!(colors[3 + k], [r, g, b, 1.0]);
        }
    }

    #[test]
    fn interleaved_upload_keeps_every_static_vertex_and_the_exact_reflection_sequence() {
        use super::*;
        let n = CHUNK as u32;
        let source: Vec<_> = (0..3 * n + 21).map(|i| Vertex {
            pos: [i as f32, -0.0, 1.0],
            color: [1.0, 0.7, 0.2, 1.0],
            mat: if i % 2 == 0 { mat::ROOF_TILE } else { mat::PLASTER },
            aux: f32::from_bits(i),
            ..Vertex::default()
        }).collect();
        // A hole at the start, decreasing IDs, a batch entirely inside an
        // already copied region, a partial end, and a fully buried mesh.
        let scrambled: Vec<_> = (n..2 * n).rev().chain(1..=n).chain([3 * n + 1, 3 * n]).collect();
        for order in [scrambled, vec![], (0..3 * n + 21).collect()] {
            let mut full = Vec::new();
            let mut positions = vec![[0.; 3]; CHUNK];
            let mut colors = vec![[0.; 4]; CHUNK];
            let mut emitted = 0;
            interleave(
                &source,
                &order,
                |first, v| {
                    assert_eq!(first, full.len());
                    full.extend_from_slice(v);
                },
                |part| {
                    gather(&source, part, &mut positions, &mut colors);
                    for (k, &id) in part.iter().enumerate() {
                        assert_eq!(id, order[emitted]);
                        let v = source[id as usize];
                        let [r, g, b] = vertex_albedo(v.mat, v.color);
                        assert_eq!(positions[k].map(f32::to_bits), v.pos.map(f32::to_bits));
                        assert_eq!(colors[k].map(f32::to_bits), [r, g, b, 1.0].map(f32::to_bits));
                        emitted += 1;
                    }
                },
            );
            assert_eq!(emitted, order.len());
            assert_eq!(bytemuck::cast_slice::<_, u8>(&full), bytemuck::cast_slice::<_, u8>(&source));
        }
    }

    #[test]
    fn one_shot_reflections_reuse_allocations_and_match_borrowed_data() {
        use super::*;
        let source = Mesh {
            vertices: (0..10).map(|i| Vertex {
                pos: [i as f32, if i % 3 == 0 { 1.0 } else { -2.0 }, -0.0],
                color: [1.0, 0.4, 0.2, 1.0],
                mat: if i % 2 == 0 { mat::PLASTER } else { mat::BARK },
                ..Vertex::default()
            }).collect(),
            // Buried, crossing, buried, crossing, repeated, and an incomplete tail.
            indices: vec![1, 2, 4, 1, 3, 2, 2, 7, 8, 3, 6, 9, 1, 3, 2, 5],
        };
        for height in [0., 5., f32::NEG_INFINITY] {
            let mesh = source.clone();
            let (vertices, indices) = (mesh.vertices.as_ptr(), mesh.indices.as_ptr());
            let owned = ReflectedMesh::above_ground(Cow::Owned(mesh), None, |_, _| height);
            let view = ReflectedMesh::above_ground(Cow::Borrowed(&source), None, |_, _| height);
            assert_eq!(owned.vertices.as_ptr(), vertices);
            assert_eq!(owned.indices.as_ptr(), indices);
            assert_eq!(view.vertices.as_ptr(), source.vertices.as_ptr());
            assert_eq!(owned.order, view.order);
            assert_eq!(owned.indices, view.indices);
            let packed = |section| {
                let mut bytes = Vec::<u8>::new();
                stream_vertices(&[], &[], [section], |p, a| {
                    bytes.extend_from_slice(bytemuck::cast_slice(p));
                    bytes.extend_from_slice(bytemuck::cast_slice(a));
                });
                bytes
            };
            assert_eq!(packed(owned), packed(view));
        }
        assert_eq!(source.indices, [1, 2, 4, 1, 3, 2, 2, 7, 8, 3, 6, 9, 1, 3, 2, 5]);
    }

    #[test]
    fn reflection_stream_crosses_batch_boundaries_without_reordering() {
        use super::*;
        use crate::mesh::Vertex;
        let count = 3 * 4097;
        let mesh = Mesh {
            vertices: (0..count).map(|i| Vertex { pos: [i as f32, 1., 0.], ..Vertex::default() }).collect(),
            indices: (0..count).rev().collect(),
        };
        let section = ReflectedMesh::above_ground(Cow::Borrowed(&mesh), None, |_, _| 0.);
        let mut offset = 0;
        stream_vertices(&[], &[], [section], |p, colors| {
            assert_eq!(p.len(), colors.len());
            assert!(p.len() <= 4096);
            for point in p {
                assert_eq!(point[0], (count - 1 - offset) as f32);
                offset += 1;
            }
        });
        assert_eq!(offset, count);
    }
}
