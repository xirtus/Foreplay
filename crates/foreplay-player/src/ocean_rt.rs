//! Hardware ray-traced Neptune ocean for `mst_pro` and other players (wgpu ray query).
//!
//! Builds one BLAS per static mesh and one TLAS instance per placed scene instance (terrain,
//! rocks, trees, camp, buildings), then hands it to Neptune's
//! `InfiniteOceanRenderer::bind_ray_traced_scene`: the sea gets real sun shadows from the island
//! and hybrid SSR + ray-traced reflections of off-screen geometry (xirtus/neptune PR 1, after
//! gelatin-native's portable ray-query passes). Moving things (bots, players, ores) stay with
//! screen-space reflections.
//!
//! Turns on by itself when the adapter has `EXPERIMENTAL_RAY_QUERY` (Metal, Vulkan with
//! VK_KHR_ray_query, DX12 DXR 1.1, Mesa lavapipe). `FP_RT=0` turns it off.

use std::collections::HashMap;

/// `FP_RT=0` turns the ray-traced ocean off even where the GPU has ray queries.
pub fn wanted() -> bool {
    std::env::var("FP_RT").map_or(true, |v| v != "0")
}

/// Device features, limits and the experimental-feature token for a device that should trace
/// the ocean when the adapter can. Starts from `base_limits`.
#[allow(unsafe_code)]
pub fn device_request(
    adapter: &wgpu::Adapter,
    base_limits: wgpu::Limits,
) -> (wgpu::Features, wgpu::Limits, wgpu::ExperimentalFeatures) {
    if adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && wanted() {
        (
            wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            base_limits.using_acceleration_structure_values(adapter.limits()),
            // SAFETY: wgpu gates its ray-query API behind this token; only requested when the
            // adapter reports EXPERIMENTAL_RAY_QUERY, and FP_RT=0 opts out.
            unsafe { wgpu::ExperimentalFeatures::enabled() },
        )
    } else {
        (wgpu::Features::empty(), base_limits, wgpu::ExperimentalFeatures::disabled())
    }
}

/// One placed instance for the ray-traced scene.
pub struct RtItem<'a> {
    /// Key of the mesh, shared by instances of the same mesh (one BLAS each).
    pub mesh_id: u32,
    pub positions: &'a [[f32; 3]],
    pub indices: &'a [u32],
    /// Column-major model matrix, as the raster path uses it.
    pub model: [[f32; 4]; 4],
    /// Linear albedo used to shade the instance when it is reflected off screen.
    pub albedo: [f32; 4],
}

/// Built ray-tracing scene for the ocean.
pub struct MstOceanRt {
    _blas: Vec<wgpu::Blas>,
    pub tlas: wgpu::Tlas,
    pub palette: Vec<[f32; 4]>,
    pub instances: usize,
    pub triangles: u64,
}

/// TLAS instance budget: the procedural island has a few hundred; the extracted maps far more.
const MAX_INSTANCES: usize = 16_384;

/// Build BLASes (one per mesh) and the TLAS (one instance per item). `None` when nothing is
/// traceable.
pub fn build(device: &wgpu::Device, queue: &wgpu::Queue, items: &[RtItem<'_>]) -> Option<MstOceanRt> {
    use wgpu::util::DeviceExt;
    struct Geo {
        vb: wgpu::Buffer,
        ib: wgpu::Buffer,
        size: wgpu::BlasTriangleGeometrySizeDescriptor,
        blas: usize,
    }
    let mut geo: HashMap<u32, Geo> = HashMap::new();
    let mut blas: Vec<wgpu::Blas> = Vec::new();
    let mut palette: Vec<[f32; 4]> = Vec::new();
    let mut palette_ix: HashMap<[u32; 3], u32> = HashMap::new();
    let mut placed: Vec<(usize, [f32; 12], u32)> = Vec::new();
    let mut triangles = 0u64;

    for it in items.iter().take(MAX_INSTANCES) {
        if it.indices.len() < 3 || it.positions.len() < 3 {
            continue;
        }
        if !geo.contains_key(&it.mesh_id) {
            let usage = wgpu::BufferUsages::BLAS_INPUT;
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mst rt positions"),
                contents: bytemuck::cast_slice(it.positions),
                usage,
            });
            let n_idx = it.indices.len() / 3 * 3;
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mst rt indices"),
                contents: bytemuck::cast_slice(&it.indices[..n_idx]),
                usage,
            });
            let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: it.positions.len() as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(n_idx as u32),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            };
            blas.push(device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("mst rt blas"),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
            ));
            geo.insert(it.mesh_id, Geo { vb, ib, size, blas: blas.len() - 1 });
        }
        let g = &geo[&it.mesh_id];
        triangles += u64::from(g.size.index_count.unwrap_or(0) / 3);
        // column-major 4x4 -> row-major 3x4
        let m = it.model;
        let xf = [
            m[0][0], m[1][0], m[2][0], m[3][0], //
            m[0][1], m[1][1], m[2][1], m[3][1], //
            m[0][2], m[1][2], m[2][2], m[3][2],
        ];
        if xf.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let a = it.albedo.map(|v| v.clamp(0.0, 1.0));
        let key = [a[0], a[1], a[2]].map(|v| (v * 255.0).round() as u32);
        let ix = *palette_ix.entry(key).or_insert_with(|| {
            palette.push([a[0], a[1], a[2], 1.0]);
            palette.len() as u32 - 1
        });
        placed.push((g.blas, xf, ix));
    }
    if placed.is_empty() {
        return None;
    }

    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("mst rt tlas"),
        max_instances: placed.len() as u32,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    for (k, (b, xf, ix)) in placed.iter().enumerate() {
        tlas[k] = Some(wgpu::TlasInstance::new(&blas[*b], *xf, *ix, 0xFF));
    }
    let entries: Vec<wgpu::BlasBuildEntry<'_>> = {
        let mut by_blas: Vec<(&wgpu::Blas, &Geo)> = geo.values().map(|g| (&blas[g.blas], g)).collect();
        by_blas.sort_by_key(|(_, g)| g.blas);
        by_blas
            .into_iter()
            .map(|(b, g)| wgpu::BlasBuildEntry {
                blas: b,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &g.size,
                    vertex_buffer: &g.vb,
                    first_vertex: 0,
                    vertex_stride: 12,
                    index_buffer: Some(&g.ib),
                    first_index: Some(0),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            })
            .collect()
    };
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mst rt build") });
    enc.build_acceleration_structures(entries.iter(), [&tlas]);
    queue.submit(Some(enc.finish()));
    let instances = placed.len();
    Some(MstOceanRt { _blas: blas, tlas, palette, instances, triangles })
}
