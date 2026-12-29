//! "Micro-Nanite" GPU-Style Meshlet DAG Clusterer.
//!
//! Partitions arbitrary triangle meshes into clusters of at most 64 unique vertices
//! and 124 triangles, computing bounding spheres and normal cones for hierarchical
//! frustum and backface cluster culling.

use std::collections::BTreeMap;

use crate::pipeline::Frustum;
use bevy_math::{Mat4, Vec3, Vec4};

/// Maximum unique vertices per meshlet (DirectX 12 / Vulkan Mesh Shader hardware constraint).
pub const MAX_MESHLET_VERTICES: usize = 64;

/// Maximum triangles per meshlet.
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// Micro-Nanite GPU cluster representing a localized patch of triangles.
#[derive(Clone, PartialEq, Debug)]
pub struct Meshlet {
    /// Indices into the original vertex buffer (length <= 64).
    pub vertices: Vec<u32>,
    /// Local triangle index triplets indexing into `vertices` (length <= 124).
    pub triangles: Vec<[u8; 3]>,
    /// Bounding sphere center in local object space.
    pub center: Vec3,
    /// Bounding sphere radius.
    pub radius: f32,
    /// Normal cone axis (average surface normal of the cluster).
    pub axis: Vec3,
    /// Normal cone cutoff: cosine of the half-angle containing all cluster face normals.
    pub cutoff: f32,
}

impl Meshlet {
    /// Create an empty meshlet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertices: Vec::with_capacity(MAX_MESHLET_VERTICES),
            triangles: Vec::with_capacity(MAX_MESHLET_TRIANGLES),
            center: Vec3::ZERO,
            radius: 0.0,
            axis: Vec3::Y,
            cutoff: 1.0,
        }
    }
}

impl Default for Meshlet {
    fn default() -> Self {
        Self::new()
    }
}

mod cluster;
mod lod;
#[cfg(test)]
mod topology_tests;

/// Cluster triangles by shared edges and spatial locality. The order of whole
/// triangles may change. Use [`pack_meshlet_indices`] with indirect draws, or
/// [`build_meshlets_ordered`] to keep an existing index buffer.
///
/// Empty position buffers produce no meshlets. Trailing incomplete triangles
/// are ignored. Every complete triangle must reference valid vertices.
#[must_use]
pub fn build_meshlets(positions: &[[f32; 3]], indices: &[u32]) -> Vec<Meshlet> {
    cluster::cluster(positions, indices, None)
}

/// Reconstruct the global index buffer addressed by [`pack_gpu_meshlets`].
#[must_use]
pub fn pack_meshlet_indices(meshlets: &[Meshlet]) -> Vec<u32> {
    let count: usize = meshlets.iter().map(|m| m.triangles.len()).sum();
    let mut indices = Vec::with_capacity(count * 3);
    for meshlet in meshlets {
        for triangle in &meshlet.triangles {
            indices.extend(triangle.map(|v| meshlet.vertices[v as usize]));
        }
    }
    indices
}

/// Partition indexed geometry while retaining the original draw order.
/// Uses the same input conventions as [`build_meshlets`].
///
/// Guaranteed invariants:
/// - `meshlet.vertices.len() <= 64`
/// - `meshlet.triangles.len() <= 124`
/// - Every input triangle is preserved.
#[must_use]
pub fn build_meshlets_ordered(positions: &[[f32; 3]], indices: &[u32]) -> Vec<Meshlet> {
    if positions.is_empty() || indices.len() < 3 {
        return Vec::new();
    }

    let mut meshlets = Vec::new();
    let mut current = Meshlet::new();

    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let triangle = [a, b, c];
        if !try_add_triangle(&mut current, triangle) {
            finalize_meshlet_bounds(&mut current, positions);
            meshlets.push(std::mem::take(&mut current));
            let added = try_add_triangle(&mut current, triangle);
            debug_assert!(added, "a single triangle fits in an empty meshlet");
        }
    }

    if !current.triangles.is_empty() {
        finalize_meshlet_bounds(&mut current, positions);
        meshlets.push(current);
    }

    meshlets
}

/// Fingerprint the ordered partition and bounds code for cached draw ranges.
#[must_use]
pub fn ordered_cook_id() -> u64 {
    include_bytes!("meshlet.rs")
        .iter()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Stream the ordered meshlets of an interleaved vertex buffer using one
/// reusable meshlet. The callback receives the same ordered geometry, sphere
/// and cone as [`build_meshlets_ordered`] without retaining each allocation or
/// collecting a second position buffer. Only complete triangles are visited.
/// Every referenced position must exist.
pub fn visit_meshlets_ordered(
    indices: &[u32],
    position: impl Fn(u32) -> [f32; 3],
    mut visit: impl FnMut(&Meshlet),
) {
    visit_meshlets_ordered_with_flags(indices, |i| (position(i), 0), |m, _| visit(m));
}

/// As [`visit_meshlets_ordered`], with the bitwise OR of the vertex flags.
/// Read each distinct vertex once per meshlet, in first-use order.
/// A material classification can share this read with the position gather.
pub fn visit_meshlets_ordered_with_flags(
    indices: &[u32],
    mut vertex: impl FnMut(u32) -> ([f32; 3], u32),
    mut visit: impl FnMut(&Meshlet, u32),
) {
    partition_ordered(indices, |m| {
        let mut flags = 0;
        finalize_with(m, |i| {
            let (pos, bits) = vertex(i);
            flags |= bits;
            pos
        });
        visit(m, flags);
    });
}

/// A rejected triangle only rolls back the newly added vertices. The hint
/// table belongs to one meshlet and is cleared immediately on every split.
fn partition_ordered(indices: &[u32], mut emit: impl FnMut(&mut Meshlet)) {
    let mut hints = [u8::MAX; 256];
    let mut current = Meshlet::new();
    for &triangle in indices.as_chunks::<3>().0 {
        if !append_ordered(&mut current, &mut hints, triangle) {
            emit(&mut current);
            current.vertices.clear();
            current.triangles.clear();
            hints.fill(u8::MAX);
            let added = append_ordered(&mut current, &mut hints, triangle);
            debug_assert!(added);
        }
    }
    if !current.triangles.is_empty() {
        emit(&mut current);
    }
}

#[inline]
fn append_ordered(m: &mut Meshlet, hints: &mut [u8; 256], triangle: [u32; 3]) -> bool {
    if m.triangles.len() == MAX_MESHLET_TRIANGLES {
        return false;
    }
    let before = m.vertices.len();
    let mut local = [0u8; 3];
    for (id, index) in triangle.into_iter().zip(&mut local) {
        // Writing the hint immediately also handles a repeated new corner.
        // A collision falls back to the same first-occurrence lookup.
        let slot = &mut hints[id as u8 as usize];
        if *slot != u8::MAX {
            if m.vertices[*slot as usize] == id {
                *index = *slot;
                continue;
            }
            if let Some(k) = m.vertices.iter().position(|&v| v == id) {
                *index = k as u8;
                continue;
            }
        }
        if m.vertices.len() == MAX_MESHLET_VERTICES {
            m.vertices.truncate(before);
            return false;
        }
        *slot = m.vertices.len() as u8;
        *index = *slot;
        m.vertices.push(id);
    }
    m.triangles.push(local);
    true
}

/// Resolve local indices once and commit the triangle only if it fits.
fn try_add_triangle(meshlet: &mut Meshlet, triangle: [u32; 3]) -> bool {
    if meshlet.triangles.len() == MAX_MESHLET_TRIANGLES {
        return false;
    }

    let vertex_count = meshlet.vertices.len();
    let mut new_vertices = [0; 3];
    let mut new_count = 0;
    let local = triangle.map(|vertex| {
        if let Some(index) = meshlet.vertices.iter().position(|&id| id == vertex) {
            return index as u8;
        }
        if let Some(index) = new_vertices[..new_count]
            .iter()
            .position(|&entry| entry == vertex)
        {
            return (vertex_count + index) as u8;
        }
        let index = vertex_count + new_count;
        new_vertices[new_count] = vertex;
        new_count += 1;
        index as u8
    });
    if vertex_count + new_count > MAX_MESHLET_VERTICES {
        return false;
    }

    meshlet
        .vertices
        .extend_from_slice(&new_vertices[..new_count]);
    meshlet.triangles.push(local);
    true
}

/// Compute bounding sphere and normal cone for a meshlet cluster.
fn finalize_meshlet_bounds(meshlet: &mut Meshlet, positions: &[[f32; 3]]) {
    finalize_with(meshlet, |i| positions[i as usize]);
}

fn finalize_with(meshlet: &mut Meshlet, mut position: impl FnMut(u32) -> [f32; 3]) {
    if meshlet.vertices.is_empty() {
        return;
    }

    // Gather each interleaved source vertex once. The sphere and face
    // normals reuse the same small local position table in original order.
    let mut positions = [Vec3::ZERO; MAX_MESHLET_VERTICES];
    let mut center = Vec3::ZERO;
    for (p, &vi) in positions.iter_mut().zip(&meshlet.vertices) {
        *p = Vec3::from_array(position(vi));
        center += *p;
    }
    center /= meshlet.vertices.len() as f32;

    let mut radius_sq = 0.0_f32;
    for &v in &positions[..meshlet.vertices.len()] {
        radius_sq = radius_sq.max(center.distance_squared(v));
    }

    meshlet.center = center;
    meshlet.radius = radius_sq.sqrt();

    // 2. Normal cone: average triangle normals
    let mut avg_normal = Vec3::ZERO;
    let mut face_normals = [Vec3::ZERO; MAX_MESHLET_TRIANGLES];
    let mut face_count = 0;

    for tri in &meshlet.triangles {
        let [p0, p1, p2] = tri.map(|i| positions[i as usize]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let fnorm = e1.cross(e2).normalize_or_zero();
        if fnorm.length_squared() > 1e-6 {
            avg_normal += fnorm;
            face_normals[face_count] = fnorm;
            face_count += 1;
        }
    }

    let avg_len = avg_normal.length();
    if avg_len > 1e-6 {
        meshlet.axis = avg_normal / avg_len;
        let mut min_dot = 1.0_f32;
        for fnorm in &face_normals[..face_count] {
            min_dot = min_dot.min(meshlet.axis.dot(*fnorm));
        }
        meshlet.cutoff = min_dot.clamp(-1.0, 1.0);
    } else {
        meshlet.axis = Vec3::Y;
        meshlet.cutoff = -1.0; // omnidirectional
    }
}

/// Mirrors meshopt_Bounds sphere-based cone test (src/meshoptimizer.h).
/// Our cutoff is cos(half-angle). Account for both the cone spread and the
/// possible position of a face within the sphere. Leave a small allowance for
/// round-off when the cosine of a narrow cone rounds to one.
pub(crate) fn cone_backfacing(to_camera: Vec3, radius: f32, axis: Vec3, cutoff: f32) -> bool {
    if cutoff <= 0.0 {
        return false;
    }
    let sin_cutoff = (1.0 - cutoff * cutoff).max(0.0).sqrt();
    to_camera.dot(axis) < -(sin_cutoff + 0.001) * to_camera.length() - radius
}

/// Cull meshlets using frustum sphere tests and backface normal cone rejection.
///
/// Returns indices of visible meshlets.
#[must_use]
pub fn cull_meshlets(meshlets: &[Meshlet], frustum: &Frustum, camera_pos: Vec3) -> Vec<usize> {
    let mut visible = Vec::with_capacity(meshlets.len());

    for (i, m) in meshlets.iter().enumerate() {
        // 1. Frustum sphere test: d(plane, center) >= -radius
        let mut inside_frustum = true;
        for plane in &frustum.planes {
            if plane.distance_to(m.center) < -m.radius {
                inside_frustum = false;
                break;
            }
        }
        if !inside_frustum {
            continue;
        }

        if cone_backfacing(camera_pos - m.center, m.radius, m.axis, m.cutoff) {
            continue;
        }

        visible.push(i);
    }

    visible
}

// ============================================================================
// GPU-Driven Indirect Meshlet Culling (`wgpu` Compute + CPU Parity)
// ============================================================================

/// GPU-packed meshlet culling descriptor (48 bytes, 16-byte aligned for WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMeshletBounds {
    /// xyz = bounding sphere center, w = radius
    pub sphere: [f32; 4],
    /// xyz = normal cone axis, w = normal cone cutoff
    pub cone: [f32; 4],
    /// x = index_count, y = first_index, z = vertex_offset, w = meshlet_id
    pub draw_info: [u32; 4],
}

/// Hardware `DrawIndexedIndirectArgs` layout (20 bytes, matches Vulkan/Metal/DX12/WebGPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDrawIndexedIndirect {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

/// Uniform parameters for GPU meshlet frustum + normal-cone culling (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMeshletCullUniforms {
    /// 6 frustum planes `[nx, ny, nz, d]`
    pub planes: [[f32; 4]; 6],
    /// xyz = camera_pos, w = meshlet_count as f32
    pub camera_and_count: [f32; 4],
    /// x = meshlet_count, y..w = padding
    pub counts: [u32; 4],
}

/// WGSL `@compute @workgroup_size(64, 1, 1)` GPU-driven frustum + normal-cone meshlet culler.
///
/// Compacts visible meshlets into an indirect draw buffer (`GpuDrawIndexedIndirect`)
/// using an atomic draw counter so the CPU issues a single `multi_draw_indexed_indirect_count`
/// (or Satin GPFIFO indirect dispatch) regardless of scene triangle count.
pub const WGSL_MESHLET_CULL_COMPUTE: &str = r#"
struct GpuMeshletBounds {
    sphere: vec4<f32>,
    cone: vec4<f32>,
    draw_info: vec4<u32>,
};

struct GpuDrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct CullUniforms {
    planes: array<vec4<f32>, 6>,
    camera_and_count: vec4<f32>,
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_cull: CullUniforms;
@group(0) @binding(1) var<storage, read> meshlets: array<GpuMeshletBounds>;
@group(0) @binding(2) var<storage, read_write> out_draws: array<GpuDrawIndexedIndirect>;
@group(0) @binding(3) var<storage, read_write> visible_count: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_cull.counts.x) {
        return;
    }

    let m = meshlets[idx];
    let center = m.sphere.xyz;
    let radius = m.sphere.w;

    // 1. Frustum sphere rejection against 6 clip planes
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        let plane = u_cull.planes[p];
        let dist = dot(plane.xyz, center) + plane.w;
        if (dist < -radius) {
            return;
        }
    }

    // 2. Normal-cone backface cluster culling
    let cutoff = m.cone.w;
    if (cutoff > 0.0) {
        let to_cam = u_cull.camera_and_count.xyz - center;
        let sin_cutoff = sqrt(max(1.0 - cutoff * cutoff, 0.0));
        let threshold = -(sin_cutoff + 0.001) * length(to_cam) - radius;
        if (dot(to_cam, m.cone.xyz) < threshold) {
            return;
        }
    }

    // 3. Compact visible meshlet into indirect draw argument buffer
    let slot = atomicAdd(&visible_count, 1u);
    out_draws[slot] = GpuDrawIndexedIndirect(
        m.draw_info.x,
        1u,
        m.draw_info.y,
        i32(m.draw_info.z),
        m.draw_info.w,
    );
}
"#;

/// Convert CPU `Meshlet` clusters into GPU-aligned `GpuMeshletBounds`.
/// Offsets address the index buffer returned by [`pack_meshlet_indices`].
#[must_use]
pub fn pack_gpu_meshlets(meshlets: &[Meshlet]) -> Vec<GpuMeshletBounds> {
    let mut packed = Vec::with_capacity(meshlets.len());
    let mut running_index = 0u32;
    for (i, m) in meshlets.iter().enumerate() {
        let index_count = (m.triangles.len() * 3) as u32;
        packed.push(GpuMeshletBounds {
            sphere: [m.center.x, m.center.y, m.center.z, m.radius],
            cone: [m.axis.x, m.axis.y, m.axis.z, m.cutoff],
            draw_info: [index_count, running_index, 0, i as u32],
        });
        running_index = running_index.saturating_add(index_count);
    }
    packed
}

/// Hardware GPU-driven meshlet culler with transparent CPU fallback parity.
#[derive(Debug, Default)]
pub struct GpuMeshletCuller;

impl GpuMeshletCuller {
    /// Cull packed meshlets on the GPU using `WGSL_MESHLET_CULL_COMPUTE` (Metal/Vulkan/DX12),
    /// or fall back deterministically to CPU if `device` has no hardware adapter.
    #[must_use]
    pub fn cull_to_indirect_draws(
        device_wrap: &crate::WgpuRenderDevice,
        meshlets: &[Meshlet],
        frustum: &Frustum,
        camera_pos: Vec3,
    ) -> (Vec<GpuDrawIndexedIndirect>, bool) {
        if meshlets.is_empty() {
            return (Vec::new(), device_wrap.is_hardware_accelerated());
        }

        let packed = pack_gpu_meshlets(meshlets);
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && let Some(draws) =
                Self::dispatch_wgpu_cull(device, queue, &packed, frustum, camera_pos)
        {
            return (draws, true);
        }

        // Deterministic CPU fallback matching GPU shader math
        let visible_ids = cull_meshlets(meshlets, frustum, camera_pos);
        let draws = visible_ids
            .into_iter()
            .map(|id| {
                let b = packed[id];
                GpuDrawIndexedIndirect {
                    index_count: b.draw_info[0],
                    instance_count: 1,
                    first_index: b.draw_info[1],
                    base_vertex: b.draw_info[2] as i32,
                    first_instance: b.draw_info[3],
                }
            })
            .collect();
        (draws, false)
    }

    fn dispatch_wgpu_cull(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        packed: &[GpuMeshletBounds],
        frustum: &Frustum,
        camera_pos: Vec3,
    ) -> Option<Vec<GpuDrawIndexedIndirect>> {
        use wgpu::util::DeviceExt;

        let mut planes = [[0.0f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }
        let uniforms = GpuMeshletCullUniforms {
            planes,
            camera_and_count: [
                camera_pos.x,
                camera_pos.y,
                camera_pos.z,
                packed.len() as f32,
            ],
            counts: [packed.len() as u32, 0, 0, 0],
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("meshlet_cull_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let meshlet_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("meshlet_bounds_in"),
            contents: bytemuck::cast_slice(packed),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let draw_bytes = (packed.len() * std::mem::size_of::<GpuDrawIndexedIndirect>()) as u64;
        let out_draws_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("meshlet_draws_out"),
            size: draw_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("meshlet_visible_count"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_meshlet_cull"),
            source: wgpu::ShaderSource::Wgsl(WGSL_MESHLET_CULL_COMPUTE.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("meshlet_cull_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("meshlet_cull_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meshlet_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_draws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: count_buf.as_entire_binding(),
                },
            ],
        });

        let staging_count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("meshlet_count_readback"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_draws = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("meshlet_draws_readback"),
            size: draw_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("meshlet_cull_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("meshlet_cull_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (packed.len() as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&count_buf, 0, &staging_count, 0, 4);
        encoder.copy_buffer_to_buffer(&out_draws_buf, 0, &staging_draws, 0, draw_bytes);
        queue.submit(Some(encoder.finish()));

        let count_slice = staging_count.slice(..);
        let draws_slice = staging_draws.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        count_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        draws_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv().ok()?.ok()?;
        rx2.recv().ok()?.ok()?;

        let visible_len = {
            let view = count_slice.get_mapped_range().ok()?;
            u32::from_ne_bytes([view[0], view[1], view[2], view[3]]) as usize
        };
        let draws = {
            let view = draws_slice.get_mapped_range().ok()?;
            let all: &[GpuDrawIndexedIndirect] = bytemuck::cast_slice(&view);
            all[..visible_len.min(all.len())].to_vec()
        };
        staging_count.unmap();
        staging_draws.unmap();
        Some(draws)
    }
}

// ============================================================================
// Rust-Native Nanite: Hierarchical Meshlet LOD DAG (`MPL-2.0`)
// ============================================================================

/// Default number of meshlet clusters packed into a single demand-paged `.fpck` page.
pub const CLUSTERS_PER_PAGE: usize = 16;

/// A single node in the hierarchical Nanite [`MeshletDag`].
///
/// Enforces the strict crack-free Nanite LOD cut invariant:
/// `parent_error >= lod_error` and for every parent node `P`,
/// `P.lod_error >= max(child.lod_error for child in P.children)`.
#[derive(Clone, PartialEq, Debug)]
pub struct MeshletClusterNode {
    /// Unique cluster node identifier (index in `MeshletDag::nodes`).
    pub id: u32,
    /// Hierarchy level (`0` = finest leaf meshlet, increasing toward coarse root).
    pub lod_level: u8,
    /// Cluster geometry, bounding sphere, and normal cone.
    pub meshlet: Meshlet,
    /// Axis-aligned bounding box minimum corner in object space.
    pub bounds_min: Vec3,
    /// Axis-aligned bounding box maximum corner in object space.
    pub bounds_max: Vec3,
    /// Geometric simplification error of this cluster in object-space units (`0.0` for leaves).
    pub lod_error: f32,
    /// Shared error of this node's parent group (`f32::INFINITY` for root nodes).
    pub parent_error: f32,
    /// Shared bounding sphere center of the parent group (for crack-free sibling cut evaluation).
    pub parent_bounds_center: Vec3,
    /// Shared bounding sphere radius of the parent group.
    pub parent_bounds_radius: f32,
    /// Child cluster IDs (empty for LOD 0 leaves).
    pub children: Vec<u32>,
    /// Parent cluster ID (`None` for root nodes).
    pub parent: Option<u32>,
    /// Streaming `.fpck` page index owning this cluster.
    pub page_id: u32,
}

/// Multi-level hierarchical Nanite meshlet LOD DAG.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct MeshletDag {
    /// All cluster nodes across all LOD levels, indexed by `MeshletClusterNode::id`.
    pub nodes: Vec<MeshletClusterNode>,
    /// Root cluster IDs at the coarsest LOD level.
    pub roots: Vec<u32>,
    /// Highest LOD level present in the DAG.
    pub max_lod_level: u8,
    /// Number of `.fpck` streaming pages spanned by this DAG.
    pub total_pages: u32,
}

impl MeshletDag {
    fn projection_scale(fov_y: f32, viewport_height: f32) -> f32 {
        let half_fov = (fov_y * 0.5).clamp(1e-3, std::f32::consts::FRAC_PI_2 - 1e-3);
        viewport_height.max(1.0) / (2.0 * half_fov.tan())
    }

    /// Project an object-space geometric error onto screen pixels for a perspective viewport.
    #[must_use]
    pub fn projected_error_px(
        error: f32,
        bounds_center: Vec3,
        bounds_radius: f32,
        camera_pos: Vec3,
        fov_y: f32,
        viewport_height: f32,
    ) -> f32 {
        Self::project_error(
            error,
            bounds_center,
            bounds_radius,
            camera_pos,
            Self::projection_scale(fov_y, viewport_height),
        )
    }

    fn project_error(
        error: f32,
        bounds_center: Vec3,
        bounds_radius: f32,
        camera_pos: Vec3,
        proj_scale: f32,
    ) -> f32 {
        if !error.is_finite() {
            return f32::INFINITY;
        }
        if error <= 0.0 {
            return 0.0;
        }
        let dist = (camera_pos.distance(bounds_center) - bounds_radius).max(1e-4);
        (error / dist) * proj_scale
    }

    /// Select a crack-free LOD cluster cut whose projected screen-space error is
    /// within `error_threshold_px` (in pixels).
    ///
    /// Performs top-down DAG traversal from `self.roots`: a node is selected if it is
    /// a leaf or its projected geometric error is `<= error_threshold_px`; otherwise
    /// traversal refines into its children. Crack-free transitions rely on the
    /// builder preserving every patch boundary, even across different LODs.
    #[must_use]
    pub fn select_lod_cut(
        &self,
        camera_pos: Vec3,
        fov_y: f32,
        viewport_height: f32,
        error_threshold_px: f32,
    ) -> Vec<u32> {
        if self.nodes.is_empty() || self.roots.is_empty() {
            return Vec::new();
        }

        let threshold = error_threshold_px.max(0.0);
        let scale = Self::projection_scale(fov_y, viewport_height);
        let mut selected = Vec::with_capacity(self.roots.len());
        let mut stack: Vec<u32> = self.roots.iter().copied().rev().collect();

        while let Some(node_id) = stack.pop() {
            let Some(node) = self.nodes.get(node_id as usize) else {
                continue;
            };
            if node.children.is_empty() {
                selected.push(node.id);
                continue;
            }
            let err_px = Self::project_error(
                node.lod_error,
                node.meshlet.center,
                node.meshlet.radius,
                camera_pos,
                scale,
            );
            if err_px <= threshold {
                selected.push(node.id);
            } else {
                for &child_id in node.children.iter().rev() {
                    stack.push(child_id);
                }
            }
        }

        selected
    }

    /// Verify the strict Nanite monotonic error invariant across every parent-child edge:
    /// `parent.lod_error >= child.lod_error` and `child.parent_error == parent.lod_error`.
    #[must_use]
    pub fn verify_monotonic_error_invariant(&self) -> bool {
        for node in &self.nodes {
            if let Some(parent_id) = node.parent {
                let Some(parent) = self.nodes.get(parent_id as usize) else {
                    return false;
                };
                if parent.lod_error < node.lod_error {
                    return false;
                }
                if (node.parent_error - parent.lod_error).abs() > 1e-6 {
                    return false;
                }
                if parent.lod_level <= node.lod_level {
                    return false;
                }
            } else if !node.parent_error.is_infinite() {
                return false;
            }

            let max_child_err = node
                .children
                .iter()
                .filter_map(|&cid| self.nodes.get(cid as usize))
                .map(|c| c.lod_error)
                .fold(0.0_f32, f32::max);
            if node.lod_error < max_child_err {
                return false;
            }
        }
        true
    }
}

/// Build a hierarchy over [`build_meshlets`]. Parent patches preserve all
/// boundary edges by index. Split-index seams are never welded. The hierarchy
/// may have multiple roots if further merging would exceed the hardware limits.
#[must_use]
pub fn build_meshlet_dag(positions: &[[f32; 3]], indices: &[u32]) -> MeshletDag {
    build_meshlet_dag_with_locks(positions, indices, &[])
}

/// Additional immutable vertices for shared-index features such as material
/// boundaries. Mark both endpoints of every edge that must survive all cuts.
///
/// # Panics
/// The mask must be empty or have one entry per position. Triangle input
/// follows the same conventions as [`build_meshlets`].
#[must_use]
pub fn build_meshlet_dag_with_locks(
    positions: &[[f32; 3]],
    indices: &[u32],
    locked_vertices: &[bool],
) -> MeshletDag {
    assert!(locked_vertices.is_empty() || locked_vertices.len() == positions.len());
    let mut topology = cluster::Topology {
        locked: if locked_vertices.is_empty() {
            vec![false; positions.len()]
        } else {
            locked_vertices.to_vec()
        },
        shared: Vec::new(),
    };
    let leaves = cluster::cluster(positions, indices, Some(&mut topology));
    if leaves.is_empty() {
        return MeshletDag::default();
    }

    let mut nodes: Vec<MeshletClusterNode> = Vec::with_capacity(leaves.len() * 2);

    // LOD 0: leaf clusters from `build_meshlets`
    for meshlet in leaves {
        let (bounds_min, bounds_max) = compute_meshlet_aabb(&meshlet, positions);
        let id = nodes.len() as u32;
        let center = meshlet.center;
        let radius = meshlet.radius;
        nodes.push(MeshletClusterNode {
            id,
            lod_level: 0,
            meshlet,
            bounds_min,
            bounds_max,
            lod_error: 0.0,
            parent_error: f32::INFINITY,
            parent_bounds_center: center,
            parent_bounds_radius: radius,
            children: Vec::new(),
            parent: None,
            page_id: (id as usize / CLUSTERS_PER_PAGE) as u32,
        });
    }

    lod::hierarchy(nodes, positions, topology)
}

fn compute_meshlet_aabb(meshlet: &Meshlet, positions: &[[f32; 3]]) -> (Vec3, Vec3) {
    if meshlet.vertices.is_empty() {
        return (meshlet.center, meshlet.center);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &vi in &meshlet.vertices {
        let p = Vec3::from_array(positions[vi as usize]);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    (bmin, bmax)
}

fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

fn morton3d_u30(norm: Vec3) -> u32 {
    let x = (norm.x.clamp(0.0, 1.0) * 1023.0) as u32;
    let y = (norm.y.clamp(0.0, 1.0) * 1023.0) as u32;
    let z = (norm.z.clamp(0.0, 1.0) * 1023.0) as u32;
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

// ============================================================================
// Two-Pass Hi-Z Occlusion Culler (`HiZPyramid`, `cull_hiz_two_pass`)
// ============================================================================

/// Hierarchical Z-buffer mip pyramid for conservative screen-space occlusion culling.
///
/// Uses standard Vulkan/wgpu `[0.0, 1.0]` depth (`0.0` = near, `1.0` = far), so each
/// coarse mip stores the conservative **maximum** depth over its child texels.
#[derive(Clone, Debug, PartialEq)]
pub struct HiZPyramid {
    base_width: u32,
    base_height: u32,
    mip_dims: Vec<(u32, u32)>,
    mips: Vec<Vec<f32>>,
}

impl HiZPyramid {
    /// Build a full conservative MAX-depth Hi-Z mip pyramid from a linear `[0.0, 1.0]`
    /// depth buffer of size `width * height`.
    #[must_use]
    pub fn build_from_depth(depth_buffer: &[f32], width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let total = (w as usize) * (h as usize);
        let mut mip0 = vec![1.0_f32; total];
        let copy_len = depth_buffer.len().min(total);
        for (dst, &src) in mip0[..copy_len].iter_mut().zip(&depth_buffer[..copy_len]) {
            *dst = src.clamp(0.0, 1.0);
        }

        let mut mip_dims = vec![(w, h)];
        let mut mips = vec![mip0];

        let mut cur_w = w;
        let mut cur_h = h;
        while cur_w > 1 || cur_h > 1 {
            let next_w = cur_w.div_ceil(2);
            let next_h = cur_h.div_ceil(2);
            let prev = mips.last().expect("at least mip 0 exists");
            let mut next = vec![0.0_f32; (next_w as usize) * (next_h as usize)];

            for y in 0..next_h {
                let sy0 = y * 2;
                let sy1 = (sy0 + 1).min(cur_h - 1);
                // Conservative extra texel coverage for odd parent dimensions
                let sy2 = if cur_h > 2 && cur_h % 2 == 1 && y + 1 == next_h {
                    cur_h - 1
                } else {
                    sy1
                };
                for x in 0..next_w {
                    let sx0 = x * 2;
                    let sx1 = (sx0 + 1).min(cur_w - 1);
                    let sx2 = if cur_w > 2 && cur_w % 2 == 1 && x + 1 == next_w {
                        cur_w - 1
                    } else {
                        sx1
                    };
                    let mut max_d = 0.0_f32;
                    for sy in [sy0, sy1, sy2] {
                        let row = (sy as usize) * (cur_w as usize);
                        for sx in [sx0, sx1, sx2] {
                            max_d = max_d.max(prev[row + (sx as usize)]);
                        }
                    }
                    next[(y as usize) * (next_w as usize) + (x as usize)] = max_d;
                }
            }

            mip_dims.push((next_w, next_h));
            mips.push(next);
            cur_w = next_w;
            cur_h = next_h;
        }

        Self {
            base_width: w,
            base_height: h,
            mip_dims,
            mips,
        }
    }

    /// Number of mip levels in the pyramid.
    #[must_use]
    pub fn mip_count(&self) -> usize {
        self.mips.len()
    }

    /// Dimensions `(width, height)` of mip `level`.
    #[must_use]
    pub fn mip_dimensions(&self, level: usize) -> Option<(u32, u32)> {
        self.mip_dims.get(level).copied()
    }

    /// Read a texel from a specific mip level.
    #[must_use]
    pub fn sample_mip(&self, level: usize, x: u32, y: u32) -> f32 {
        let Some(&(w, h)) = self.mip_dims.get(level) else {
            return 1.0;
        };
        let cx = x.min(w - 1) as usize;
        let cy = y.min(h - 1) as usize;
        self.mips[level][cy * (w as usize) + cx]
    }

    /// Conservatively sample the maximum depth across an inclusive pixel rectangle
    /// `[min_x..=max_x] x [min_y..=max_y]` using the appropriate Hi-Z mip level.
    #[must_use]
    pub fn sample_rect_max_depth(&self, min_x: u32, min_y: u32, max_x: u32, max_y: u32) -> f32 {
        let x0 = min_x.min(self.base_width - 1);
        let y0 = min_y.min(self.base_height - 1);
        let x1 = max_x.clamp(x0, self.base_width - 1);
        let y1 = max_y.clamp(y0, self.base_height - 1);

        let rect_span = (x1 - x0 + 1).max(y1 - y0 + 1);
        let mut mip = (32 - rect_span.saturating_sub(1).leading_zeros()) as usize;
        mip = mip.min(self.mips.len().saturating_sub(1));

        let (mw, mh) = self.mip_dims[mip];
        let mx0 = (x0 >> mip).min(mw - 1);
        let my0 = (y0 >> mip).min(mh - 1);
        let mx1 = (x1 >> mip).min(mw - 1);
        let my1 = (y1 >> mip).min(mh - 1);

        let mut max_depth = 0.0_f32;
        for my in my0..=my1 {
            for mx in mx0..=mx1 {
                max_depth = max_depth.max(self.sample_mip(mip, mx, my));
            }
        }
        max_depth
    }

    /// Conservatively test whether an axis-aligned bounding box is fully occluded
    /// behind the Hi-Z depth pyramid when projected by `view_proj`.
    #[must_use]
    pub fn is_aabb_occluded(&self, bounds_min: Vec3, bounds_max: Vec3, view_proj: Mat4) -> bool {
        let corners = [
            Vec3::new(bounds_min.x, bounds_min.y, bounds_min.z),
            Vec3::new(bounds_max.x, bounds_min.y, bounds_min.z),
            Vec3::new(bounds_min.x, bounds_max.y, bounds_min.z),
            Vec3::new(bounds_max.x, bounds_max.y, bounds_min.z),
            Vec3::new(bounds_min.x, bounds_min.y, bounds_max.z),
            Vec3::new(bounds_max.x, bounds_min.y, bounds_max.z),
            Vec3::new(bounds_min.x, bounds_max.y, bounds_max.z),
            Vec3::new(bounds_max.x, bounds_max.y, bounds_max.z),
        ];

        let mut ndc_min_x = f32::INFINITY;
        let mut ndc_max_x = f32::NEG_INFINITY;
        let mut ndc_min_y = f32::INFINITY;
        let mut ndc_max_y = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;

        for c in corners {
            let clip = view_proj * Vec4::new(c.x, c.y, c.z, 1.0);
            // If any corner is behind or on the near plane, conservatively treat as visible
            if clip.w <= 1e-6 {
                return false;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.z <= 0.0 {
                return false;
            }
            ndc_min_x = ndc_min_x.min(ndc.x);
            ndc_max_x = ndc_max_x.max(ndc.x);
            ndc_min_y = ndc_min_y.min(ndc.y);
            ndc_max_y = ndc_max_y.max(ndc.y);
            min_z = min_z.min(ndc.z);
        }

        // Completely outside viewport bounds
        if ndc_max_x < -1.0 || ndc_min_x > 1.0 || ndc_max_y < -1.0 || ndc_min_y > 1.0 || min_z > 1.0
        {
            return true;
        }

        let w_f = self.base_width as f32;
        let h_f = self.base_height as f32;

        let sx0 = ((ndc_min_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * w_f).floor() as u32;
        let sx1 = ((ndc_max_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * w_f).ceil() as u32;
        // Screen Y is inverted relative to NDC Y (+1 = top = y 0, -1 = bottom = y h-1)
        let sy0 = ((1.0 - (ndc_max_y.clamp(-1.0, 1.0) * 0.5 + 0.5)) * h_f).floor() as u32;
        let sy1 = ((1.0 - (ndc_min_y.clamp(-1.0, 1.0) * 0.5 + 0.5)) * h_f).ceil() as u32;

        let min_px = sx0.min(self.base_width - 1);
        let max_px = sx1.min(self.base_width - 1);
        let min_py = sy0.min(self.base_height - 1);
        let max_py = sy1.min(self.base_height - 1);

        let hiz_max_depth = self.sample_rect_max_depth(min_px, min_py, max_px, max_py);
        min_z > hiz_max_depth + 1e-5
    }
}

/// Output of [`cull_hiz_two_pass`] separating Pass 1, Pass 2 disoccluded, and fully occluded clusters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HiZTwoPassResult {
    /// Clusters visible in Pass 1 (against previous-frame Hi-Z).
    pub pass1_visible: Vec<u32>,
    /// Clusters rejected in Pass 1 that became visible in Pass 2 (against current-frame Hi-Z).
    pub pass2_newly_visible: Vec<u32>,
    /// Clusters occluded in both Pass 1 and Pass 2.
    pub occluded: Vec<u32>,
}

impl HiZTwoPassResult {
    /// Combined list of all visible clusters across Pass 1 and Pass 2.
    #[must_use]
    pub fn all_visible(&self) -> Vec<u32> {
        let mut all = Vec::with_capacity(self.pass1_visible.len() + self.pass2_newly_visible.len());
        all.extend_from_slice(&self.pass1_visible);
        all.extend_from_slice(&self.pass2_newly_visible);
        all
    }
}

/// Execute Nanite-style Two-Pass Hi-Z Occlusion Culling over candidate DAG cluster IDs.
///
/// - **Pass 1:** Tests every candidate cluster's AABB against `prev_hiz` (previous frame's
///   depth pyramid). Passing clusters go to `pass1_visible`.
/// - **Pass 2:** Re-tests Pass 1 rejects against `curr_hiz` (current frame's depth pyramid
///   built after rasterizing Pass 1 occluders) to catch disoccluded clusters with zero
///   one-frame pop-in.
#[must_use]
pub fn cull_hiz_two_pass(
    dag: &MeshletDag,
    candidate_clusters: &[u32],
    prev_hiz: &HiZPyramid,
    curr_hiz: &HiZPyramid,
    view_proj: Mat4,
) -> HiZTwoPassResult {
    let mut result = HiZTwoPassResult::default();
    let mut pass1_rejected = Vec::new();

    for &cid in candidate_clusters {
        let Some(node) = dag.nodes.get(cid as usize) else {
            continue;
        };
        if prev_hiz.is_aabb_occluded(node.bounds_min, node.bounds_max, view_proj) {
            pass1_rejected.push(cid);
        } else {
            result.pass1_visible.push(cid);
        }
    }

    for cid in pass1_rejected {
        let node = &dag.nodes[cid as usize];
        if curr_hiz.is_aabb_occluded(node.bounds_min, node.bounds_max, view_proj) {
            result.occluded.push(cid);
        } else {
            result.pass2_newly_visible.push(cid);
        }
    }

    result
}

// ============================================================================
// 64-Bit Visibility Buffer (`VisBuffer`) & Demand-Paged `ClusterPageTable`
// ============================================================================

/// Bitmask for 24-bit cluster IDs stored in visibility buffer pixels (`0..=16,777,215`).
pub const VIS_CLUSTER_ID_MASK: u32 = 0x00FF_FFFF;

/// Sentinel visibility pixel representing an empty/cleared pixel at maximum depth.
pub const VIS_CLEAR_PIXEL: u64 = pack_vis_pixel(u32::MAX, VIS_CLUSTER_ID_MASK, u8::MAX);

/// Pack `(depth_u32, cluster_id_u24, tri_id_u8)` into a single 64-bit Visibility Buffer word.
///
/// Putting `depth_u32` in the high 32 bits lets a single GPU `atomicMin` perform
/// combined depth testing and visibility-ID recording in one atomic instruction.
#[must_use]
pub const fn pack_vis_pixel(depth_u32: u32, cluster_id_u24: u32, tri_id_u8: u8) -> u64 {
    ((depth_u32 as u64) << 32)
        | (((cluster_id_u24 & VIS_CLUSTER_ID_MASK) as u64) << 8)
        | (tri_id_u8 as u64)
}

/// Unpack a 64-bit Visibility Buffer word into `(depth_u32, cluster_id_u24, tri_id_u8)`.
#[must_use]
pub const fn unpack_vis_pixel(packed: u64) -> (u32, u32, u8) {
    let depth_u32 = (packed >> 32) as u32;
    let cluster_id_u24 = ((packed >> 8) & (VIS_CLUSTER_ID_MASK as u64)) as u32;
    let tri_id_u8 = (packed & 0xFF) as u8;
    (depth_u32, cluster_id_u24, tri_id_u8)
}

/// Quantize a normalized `[0.0, 1.0]` depth float into a monotonic `u32`.
#[must_use]
pub fn depth_f32_to_u32(depth: f32) -> u32 {
    (f64::from(depth.clamp(0.0, 1.0)) * f64::from(u32::MAX)).round() as u32
}

/// Convert a quantized `u32` depth back into `[0.0, 1.0]`.
#[must_use]
pub fn depth_u32_to_f32(depth_u32: u32) -> f32 {
    (f64::from(depth_u32) / f64::from(u32::MAX)) as f32
}

/// 64-bit Nanite Visibility Buffer storing `(depth_u32, cluster_id_u24, tri_id_u8)` per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisBuffer {
    width: u32,
    height: u32,
    pixels: Vec<u64>,
}

impl VisBuffer {
    /// Allocate a cleared Visibility Buffer of size `width x height`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            pixels: vec![VIS_CLEAR_PIXEL; (w as usize) * (h as usize)],
        }
    }

    /// Buffer width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Buffer height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Reset all pixels to [`VIS_CLEAR_PIXEL`].
    pub fn clear(&mut self) {
        self.pixels.fill(VIS_CLEAR_PIXEL);
    }

    /// Atomically (min-depth) write `(depth_u32, cluster_id, tri_id)` at `(x, y)`.
    ///
    /// Returns `true` if the new fragment won the depth test and updated the pixel.
    pub fn write_pixel_raw(
        &mut self,
        x: u32,
        y: u32,
        depth_u32: u32,
        cluster_id: u32,
        tri_id: u8,
    ) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        let candidate = pack_vis_pixel(depth_u32, cluster_id, tri_id);
        if candidate < self.pixels[idx] {
            self.pixels[idx] = candidate;
            true
        } else {
            false
        }
    }

    /// Depth-tested write using a normalized `[0.0, 1.0]` depth value.
    pub fn write_pixel_depth_test(
        &mut self,
        x: u32,
        y: u32,
        depth: f32,
        cluster_id: u32,
        tri_id: u8,
    ) -> bool {
        self.write_pixel_raw(x, y, depth_f32_to_u32(depth), cluster_id, tri_id)
    }

    /// Read and unpack `(depth_u32, cluster_id_u24, tri_id_u8)` at `(x, y)`.
    ///
    /// Returns `None` if out of bounds or untouched (`VIS_CLEAR_PIXEL`).
    #[must_use]
    pub fn read_pixel(&self, x: u32, y: u32) -> Option<(u32, u32, u8)> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let raw = self.pixels[(y as usize) * (self.width as usize) + (x as usize)];
        if raw == VIS_CLEAR_PIXEL {
            None
        } else {
            Some(unpack_vis_pixel(raw))
        }
    }

    /// Extract a linear `[0.0, 1.0]` depth buffer suitable for [`HiZPyramid::build_from_depth`].
    #[must_use]
    pub fn extract_depth_buffer(&self) -> Vec<f32> {
        self.pixels
            .iter()
            .map(|&raw| depth_u32_to_f32(unpack_vis_pixel(raw).0))
            .collect()
    }
}

/// Resident page metadata tracked by [`ClusterPageTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterPageEntry {
    pub page_id: u32,
    pub last_used_frame: u64,
    pub byte_size: u32,
}

/// Demand-paged LRU residency tracker for streaming `.fpck` Nanite meshlet pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterPageTable {
    capacity_pages: usize,
    current_frame: u64,
    resident: BTreeMap<u32, ClusterPageEntry>,
    pending_requests: Vec<u32>,
    hit_count: u64,
    miss_count: u64,
    evicted_count: u64,
}

impl ClusterPageTable {
    /// Create a demand-paged table that can hold up to `capacity_pages` resident `.fpck` pages.
    #[must_use]
    pub fn new(capacity_pages: usize) -> Self {
        Self {
            capacity_pages: capacity_pages.max(1),
            current_frame: 0,
            resident: BTreeMap::new(),
            pending_requests: Vec::new(),
            hit_count: 0,
            miss_count: 0,
            evicted_count: 0,
        }
    }

    /// Advance the residency clock by one frame and clear previous frame's pending misses.
    pub fn begin_frame(&mut self) {
        self.current_frame = self.current_frame.saturating_add(1);
        self.pending_requests.clear();
    }

    /// Request a `.fpck` meshlet page.
    ///
    /// Returns `true` on a resident hit (updating LRU recency), or `false` on a miss
    /// (enqueueing `page_id` into `pending_requests` for async streaming).
    pub fn request_page(&mut self, page_id: u32) -> bool {
        if let Some(entry) = self.resident.get_mut(&page_id) {
            entry.last_used_frame = self.current_frame;
            self.hit_count = self.hit_count.saturating_add(1);
            true
        } else {
            self.miss_count = self.miss_count.saturating_add(1);
            if !self.pending_requests.contains(&page_id) {
                self.pending_requests.push(page_id);
            }
            false
        }
    }

    /// Install a streamed `.fpck` page into the resident pool, evicting the
    /// least-recently-used page if at capacity.
    ///
    /// Returns `Some(evicted_page_id)` if an older page was evicted.
    pub fn install_page(&mut self, page_id: u32, byte_size: u32) -> Option<u32> {
        self.pending_requests.retain(|&p| p != page_id);

        if let Some(entry) = self.resident.get_mut(&page_id) {
            entry.last_used_frame = self.current_frame;
            entry.byte_size = byte_size;
            return None;
        }

        let mut evicted = None;
        if self.resident.len() >= self.capacity_pages {
            // Deterministic LRU eviction: smallest last_used_frame, tie-break by smallest page_id
            if let Some((&victim_id, _)) = self
                .resident
                .iter()
                .min_by_key(|(pid, e)| (e.last_used_frame, **pid))
            {
                self.resident.remove(&victim_id);
                self.evicted_count = self.evicted_count.saturating_add(1);
                evicted = Some(victim_id);
            }
        }

        self.resident.insert(
            page_id,
            ClusterPageEntry {
                page_id,
                last_used_frame: self.current_frame,
                byte_size,
            },
        );
        evicted
    }

    /// Whether `page_id` is currently resident.
    #[must_use]
    pub fn is_resident(&self, page_id: u32) -> bool {
        self.resident.contains_key(&page_id)
    }

    /// Number of currently resident pages.
    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Total bytes across all resident pages.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident.values().map(|e| u64::from(e.byte_size)).sum()
    }

    /// Page IDs missed this frame awaiting async `.fpck` streaming.
    #[must_use]
    pub fn pending_requests(&self) -> &[u32] {
        &self.pending_requests
    }

    #[must_use]
    pub fn hit_count(&self) -> u64 {
        self.hit_count
    }

    #[must_use]
    pub fn miss_count(&self) -> u64 {
        self.miss_count
    }

    #[must_use]
    pub fn evicted_count(&self) -> u64 {
        self.evicted_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_ordered_meshlets_match_buffered_bounds_and_order() {
        let positions: Vec<[f32; 3]> = (0..2048)
            .map(|i| [(i % 29) as f32, ((i * 43) % 13) as f32, (i / 29) as f32])
            .collect();
        let mut indices = Vec::new();
        // Equal low bytes, repeated new corners, both limits, a final fragment.
        for i in 0..500 {
            indices.extend([i, i + 256, i + 512, i + 512, i, i]);
        }
        indices.extend([0, 0, 0].repeat(MAX_MESHLET_TRIANGLES + 2));
        indices.extend([42, 42]);
        let mut streamed = Vec::new();
        visit_meshlets_ordered(
            &indices,
            |id| positions[id as usize],
            |m| streamed.push(m.clone()),
        );
        assert_eq!(streamed, build_meshlets_ordered(&positions, &indices));
        assert_eq!(
            pack_meshlet_indices(&streamed),
            indices[..indices.len() - 2]
        );
        visit_meshlets_ordered(&[], |_| unreachable!(), |_| unreachable!());
    }

    #[test]
    fn ordered_flags_and_gather_stop_at_the_exact_meshlet_boundary() {
        // The first new vertex fits, the second overflows. All three new
        // IDs alias the same hint, and some triangles repeat a corner.
        let mut indices: Vec<u32> = (0..63).collect();
        indices.extend([63, 319, 63, 319, 63, 575]);
        indices.extend([575, 63, 319].repeat(MAX_MESHLET_TRIANGLES));
        indices.extend([0, 1]); // incomplete tail
        let positions: Vec<_> = (0..576)
            .map(|i| [(i % 17) as f32, (i % 5) as f32, (i / 7) as f32])
            .collect();
        let expected = build_meshlets_ordered(&positions, &indices);
        let mut reads = Vec::new();
        let mut bits = Vec::new();
        visit_meshlets_ordered_with_flags(
            &indices,
            |i| {
                reads.push(i);
                let flag = match i {
                    63 => 2,
                    319 => 4,
                    575 => 8,
                    _ => 1,
                };
                (positions[i as usize], flag)
            },
            |m, flags| {
                assert_eq!(m, &expected[bits.len()]);
                bits.push(flags);
            },
        );
        assert_eq!(bits, [1, 14, 14]);
        let order = expected.iter().flat_map(|m| m.vertices.iter().copied());
        assert!(reads.into_iter().eq(order));
    }

    #[test]
    fn meshlet_invariants_hold() {
        // Build a grid of 200 triangles (exceeding single meshlet limits)
        let mut positions = Vec::new();
        let mut indices = Vec::new();

        let grid_size = 12;
        for y in 0..grid_size {
            for x in 0..grid_size {
                positions.push([x as f32, 0.0, y as f32]);
            }
        }

        for y in 0..(grid_size - 1) {
            for x in 0..(grid_size - 1) {
                let top_left = (y * grid_size + x) as u32;
                let top_right = top_left + 1;
                let bot_left = ((y + 1) * grid_size + x) as u32;
                let bot_right = bot_left + 1;

                indices.push(top_left);
                indices.push(bot_left);
                indices.push(top_right);

                indices.push(top_right);
                indices.push(bot_left);
                indices.push(bot_right);
            }
        }

        let meshlets = build_meshlets(&positions, &indices);
        assert!(!meshlets.is_empty());

        let mut total_triangles = 0;
        for m in &meshlets {
            assert!(m.vertices.len() <= MAX_MESHLET_VERTICES);
            assert!(m.triangles.len() <= MAX_MESHLET_TRIANGLES);
            assert!(m.radius >= 0.0);
            total_triangles += m.triangles.len();
        }

        assert_eq!(total_triangles, indices.len() / 3);
    }

    #[test]
    fn meshlet_packing_counts_repeated_new_corners_once() {
        let positions = [[0.0; 3]; 67];
        let indices: Vec<_> = (0..63).chain([63, 63, 0, 64, 65, 66]).collect();
        let meshlets = build_meshlets(&positions, &indices);

        assert_eq!(meshlets.len(), 2);
        assert_eq!(meshlets[0].vertices.len(), MAX_MESHLET_VERTICES);
        assert_eq!(meshlets[0].triangles.len(), 22);
        let unpacked: Vec<_> = meshlets
            .iter()
            .flat_map(|meshlet| {
                meshlet
                    .triangles
                    .iter()
                    .flat_map(|triangle| triangle.map(|local| meshlet.vertices[local as usize]))
            })
            .collect();
        assert_eq!(unpacked, indices);
    }

    #[test]
    fn meshlet_culling_frustum_and_cone() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let indices = vec![0, 1, 2];
        let meshlets = build_meshlets(&positions, &indices);
        assert_eq!(meshlets.len(), 1);

        // Frustum centered at (0, 0, 5) looking towards -Z
        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        // Camera in front of triangle (facing +Z)
        let visible = cull_meshlets(&meshlets, &frustum, cam.position);
        assert_eq!(visible.len(), 1);

        // Camera behind triangle (facing away)
        let behind_cam_pos = Vec3::new(0.0, 0.0, -5.0);
        let behind_visible = cull_meshlets(&meshlets, &frustum, behind_cam_pos);
        assert_eq!(
            behind_visible.len(),
            0,
            "Backfacing meshlet should be culled by normal cone"
        );
    }

    #[test]
    fn gpu_meshlet_culler_matches_cpu_parity() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let indices = vec![0, 1, 2];
        let meshlets = build_meshlets(&positions, &indices);

        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        let device = crate::WgpuRenderDevice::new_or_fallback();
        let (front_draws, _hw) =
            GpuMeshletCuller::cull_to_indirect_draws(&device, &meshlets, &frustum, cam.position);
        assert_eq!(front_draws.len(), 1);
        assert_eq!(front_draws[0].index_count, 3);

        let (back_draws, _) = GpuMeshletCuller::cull_to_indirect_draws(
            &device,
            &meshlets,
            &frustum,
            Vec3::new(0.0, 0.0, -5.0),
        );
        assert_eq!(back_draws.len(), 0);
    }

    pub(super) fn make_dense_grid(grid_size: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut positions = Vec::with_capacity(grid_size * grid_size);
        let mut indices = Vec::with_capacity((grid_size - 1) * (grid_size - 1) * 6);

        for y in 0..grid_size {
            for x in 0..grid_size {
                positions.push([x as f32, 0.0, y as f32]);
            }
        }
        for y in 0..(grid_size - 1) {
            for x in 0..(grid_size - 1) {
                let tl = (y * grid_size + x) as u32;
                let tr = tl + 1;
                let bl = ((y + 1) * grid_size + x) as u32;
                let br = bl + 1;
                indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
            }
        }
        (positions, indices)
    }

    #[test]
    fn nanite_dag_monotonic_error_and_distance_lod_reduction() {
        // 32x32 grid => 1,922 triangles => ~30+ leaf meshlets => multi-level DAG
        let (positions, indices) = make_dense_grid(32);
        let dag = build_meshlet_dag(&positions, &indices);

        assert!(dag.max_lod_level >= 2, "expected multi-level LOD DAG");
        // 124 border vertices cannot fit a single 64-vertex root.
        assert!(dag.roots.len() >= 2);
        assert!(
            dag.verify_monotonic_error_invariant(),
            "Nanite parent_error >= max(child_errors) invariant violated"
        );

        let fov_y = 60.0_f32.to_radians();
        let viewport_h = 1080.0;
        let threshold_px = 2.0;

        // Close camera should refine down to fine LOD clusters
        let near_cut =
            dag.select_lod_cut(Vec3::new(16.0, 2.0, 16.0), fov_y, viewport_h, threshold_px);
        // Medium distance should select intermediate clusters
        let mid_cut = dag.select_lod_cut(
            Vec3::new(16.0, 180.0, 16.0),
            fov_y,
            viewport_h,
            threshold_px,
        );
        // Very far camera should select the coarsest complete cut
        let far_cut = dag.select_lod_cut(
            Vec3::new(16.0, 50_000.0, 16.0),
            fov_y,
            viewport_h,
            threshold_px,
        );

        assert!(
            near_cut.len() > mid_cut.len() || mid_cut.len() > far_cut.len(),
            "LOD cut must reduce cluster count with distance: near={}, mid={}, far={}",
            near_cut.len(),
            mid_cut.len(),
            far_cut.len()
        );
        assert!(
            near_cut.len() > far_cut.len(),
            "near cut ({}) must have more clusters than far cut ({})",
            near_cut.len(),
            far_cut.len()
        );
        assert_eq!(
            far_cut, dag.roots,
            "very distant camera should select root cluster"
        );
    }

    #[test]
    fn hiz_occlusion_culling_wall_and_two_pass_disocclusion() {
        let mut cam = crate::PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 10.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let vp = cam.view_projection_matrix();

        // Build two tiny meshes: one near cube at z = +2 (in front), one far cube at z = -10 (behind wall)
        let positions = [
            // Cluster 0: near object around (0, 0, 2)
            [-0.5, -0.5, 2.0],
            [0.5, -0.5, 2.0],
            [0.0, 0.5, 2.0],
            // Cluster 1: far object around (0, 0, -10)
            [-0.5, -0.5, -10.0],
            [0.5, -0.5, -10.0],
            [0.0, 0.5, -10.0],
        ];
        // Build a synthetic DAG with two separate leaf nodes so we can test each AABB cleanly
        let m0 = build_meshlets(&positions[0..3], &[0, 1, 2]).pop().unwrap();
        let m1 = build_meshlets(&positions[3..6], &[0, 1, 2]).pop().unwrap();
        let dag = MeshletDag {
            nodes: vec![
                MeshletClusterNode {
                    id: 0,
                    lod_level: 0,
                    bounds_min: Vec3::new(-0.5, -0.5, 1.5),
                    bounds_max: Vec3::new(0.5, 0.5, 2.5),
                    parent_bounds_center: m0.center,
                    parent_bounds_radius: m0.radius,
                    meshlet: m0,
                    lod_error: 0.0,
                    parent_error: f32::INFINITY,
                    children: Vec::new(),
                    parent: None,
                    page_id: 0,
                },
                MeshletClusterNode {
                    id: 1,
                    lod_level: 0,
                    bounds_min: Vec3::new(-0.5, -0.5, -10.5),
                    bounds_max: Vec3::new(0.5, 0.5, -9.5),
                    parent_bounds_center: m1.center,
                    parent_bounds_radius: m1.radius,
                    meshlet: m1,
                    lod_error: 0.0,
                    parent_error: f32::INFINITY,
                    children: Vec::new(),
                    parent: None,
                    page_id: 0,
                },
            ],
            roots: vec![0, 1],
            max_lod_level: 0,
            total_pages: 1,
        };

        // Compute clip depth of a solid wall at z = -2 (between camera at z=10 and far object at z=-10)
        let wall_clip = vp * Vec4::new(0.0, 0.0, -2.0, 1.0);
        let wall_ndc_z = wall_clip.z / wall_clip.w;

        let width = 64u32;
        let height = 64u32;
        let wall_depth = vec![wall_ndc_z; (width * height) as usize];
        let clear_depth = vec![1.0_f32; (width * height) as usize];

        let wall_hiz = HiZPyramid::build_from_depth(&wall_depth, width, height);
        let clear_hiz = HiZPyramid::build_from_depth(&clear_depth, width, height);

        assert!(wall_hiz.mip_count() >= 7);
        assert!(!wall_hiz.is_aabb_occluded(dag.nodes[0].bounds_min, dag.nodes[0].bounds_max, vp));
        assert!(wall_hiz.is_aabb_occluded(dag.nodes[1].bounds_min, dag.nodes[1].bounds_max, vp));

        // Same wall in both passes => cluster 0 visible in Pass 1, cluster 1 occluded
        let res_occluded = cull_hiz_two_pass(&dag, &[0, 1], &wall_hiz, &wall_hiz, vp);
        assert_eq!(res_occluded.pass1_visible, vec![0]);
        assert!(res_occluded.pass2_newly_visible.is_empty());
        assert_eq!(res_occluded.occluded, vec![1]);

        // Wall removed in current frame => cluster 1 rejected in Pass 1, recovered in Pass 2!
        let res_disoccluded = cull_hiz_two_pass(&dag, &[0, 1], &wall_hiz, &clear_hiz, vp);
        assert_eq!(res_disoccluded.pass1_visible, vec![0]);
        assert_eq!(res_disoccluded.pass2_newly_visible, vec![1]);
        assert!(res_disoccluded.occluded.is_empty());
        assert_eq!(res_disoccluded.all_visible(), vec![0, 1]);
    }

    #[test]
    fn vis_buffer_64bit_pack_unpack_and_depth_test() {
        let cases = [
            (0u32, 0u32, 0u8),
            (123_456_789u32, 0x00AB_CDEFu32, 123u8),
            (u32::MAX - 1, VIS_CLUSTER_ID_MASK, 255u8),
            (0x8000_0000u32, 42u32, 7u8),
        ];
        for (depth, cluster_id, tri_id) in cases {
            let packed = pack_vis_pixel(depth, cluster_id, tri_id);
            let unpacked = unpack_vis_pixel(packed);
            assert_eq!(unpacked, (depth, cluster_id, tri_id));
        }

        // Verify VisBuffer min-depth overwrite semantics and Hi-Z depth extraction
        let mut vb = VisBuffer::new(8, 8);
        assert!(vb.read_pixel(3, 4).is_none());

        assert!(vb.write_pixel_depth_test(3, 4, 0.75, 100, 5));
        // Farther fragment should be rejected
        assert!(!vb.write_pixel_depth_test(3, 4, 0.90, 200, 9));
        // Closer fragment should win
        assert!(vb.write_pixel_depth_test(3, 4, 0.25, 300, 12));

        let (d_u32, cid, tid) = vb.read_pixel(3, 4).expect("pixel written");
        assert_eq!(cid, 300);
        assert_eq!(tid, 12);
        assert!((depth_u32_to_f32(d_u32) - 0.25).abs() < 1e-6);

        let depth_buf = vb.extract_depth_buffer();
        assert_eq!(depth_buf.len(), 64);
        assert!((depth_buf[4 * 8 + 3] - 0.25).abs() < 1e-6);
        assert!((depth_buf[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cluster_page_table_lru_residency() {
        let mut table = ClusterPageTable::new(3);

        // Frame 1: miss pages 10, 20, 30 and install them
        table.begin_frame();
        assert!(!table.request_page(10));
        assert!(!table.request_page(20));
        assert!(!table.request_page(30));
        assert_eq!(table.pending_requests(), &[10, 20, 30]);
        assert_eq!(table.miss_count(), 3);

        assert_eq!(table.install_page(10, 4096), None);
        assert_eq!(table.install_page(20, 4096), None);
        assert_eq!(table.install_page(30, 4096), None);
        assert!(table.pending_requests().is_empty());
        assert_eq!(table.resident_count(), 3);
        assert_eq!(table.resident_bytes(), 4096 * 3);

        // Frame 2: touch pages 10 and 30 so page 20 becomes LRU
        table.begin_frame();
        assert!(table.request_page(10));
        assert!(table.request_page(30));
        assert_eq!(table.hit_count(), 2);

        // Frame 3: request & install page 40 -> must evict LRU page 20
        table.begin_frame();
        assert!(!table.request_page(40));
        let evicted = table.install_page(40, 8192);
        assert_eq!(evicted, Some(20));
        assert_eq!(table.evicted_count(), 1);
        assert!(!table.is_resident(20));
        assert!(table.is_resident(10));
        assert!(table.is_resident(30));
        assert!(table.is_resident(40));
    }
}
