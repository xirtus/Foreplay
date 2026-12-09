//! "Micro-Nanite" GPU-Style Meshlet DAG Clusterer.
//!
//! Partitions arbitrary triangle meshes into clusters of at most 64 unique vertices
//! and 124 triangles, computing bounding spheres and normal cones for hierarchical
//! frustum and backface cluster culling.

use bevy_math::Vec3;
use crate::pipeline::Frustum;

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

/// Partition indexed triangle geometry into hardware-ready meshlet clusters.
///
/// Guaranteed invariants:
/// - `meshlet.vertices.len() <= 64`
/// - `meshlet.triangles.len() <= 124`
/// - Every input triangle is preserved.
#[must_use]
pub fn build_meshlets(positions: &[[f32; 3]], indices: &[u32]) -> Vec<Meshlet> {
    if positions.is_empty() || indices.len() < 3 {
        return Vec::new();
    }

    let mut meshlets = Vec::new();
    let mut current = Meshlet::new();

    let tri_count = indices.len() / 3;
    for t in 0..tri_count {
        let i0 = indices[t * 3];
        let i1 = indices[t * 3 + 1];
        let i2 = indices[t * 3 + 2];

        // Check how many new vertices this triangle would introduce
        let has0 = current.vertices.contains(&i0);
        let has1 = current.vertices.contains(&i1);
        let has2 = current.vertices.contains(&i2);

        let new_verts = (!has0 as usize) + (!has1 as usize) + (!has2 as usize);

        // If adding this triangle exceeds max vertices or max triangles, finalize current meshlet
        if (current.vertices.len() + new_verts > MAX_MESHLET_VERTICES
            || current.triangles.len() >= MAX_MESHLET_TRIANGLES)
            && !current.triangles.is_empty()
        {
            finalize_meshlet_bounds(&mut current, positions);
            meshlets.push(current);
            current = Meshlet::new();
        }

        // Add vertices and get local indices
        let l0 = add_or_get_vertex(&mut current.vertices, i0);
        let l1 = add_or_get_vertex(&mut current.vertices, i1);
        let l2 = add_or_get_vertex(&mut current.vertices, i2);

        current.triangles.push([l0, l1, l2]);
    }

    if !current.triangles.is_empty() {
        finalize_meshlet_bounds(&mut current, positions);
        meshlets.push(current);
    }

    meshlets
}

fn add_or_get_vertex(verts: &mut Vec<u32>, v: u32) -> u8 {
    if let Some(pos) = verts.iter().position(|&x| x == v) {
        pos as u8
    } else {
        let idx = verts.len() as u8;
        verts.push(v);
        idx
    }
}

/// Compute bounding sphere and normal cone for a meshlet cluster.
fn finalize_meshlet_bounds(meshlet: &mut Meshlet, positions: &[[f32; 3]]) {
    if meshlet.vertices.is_empty() {
        return;
    }

    // 1. Bounding sphere: center = centroid of vertices
    let mut center = Vec3::ZERO;
    for &vi in &meshlet.vertices {
        let p = positions[vi as usize];
        center += Vec3::new(p[0], p[1], p[2]);
    }
    center /= meshlet.vertices.len() as f32;

    let mut radius_sq = 0.0_f32;
    for &vi in &meshlet.vertices {
        let p = positions[vi as usize];
        let v = Vec3::new(p[0], p[1], p[2]);
        radius_sq = radius_sq.max(center.distance_squared(v));
    }

    meshlet.center = center;
    meshlet.radius = radius_sq.sqrt();

    // 2. Normal cone: average triangle normals
    let mut avg_normal = Vec3::ZERO;
    let mut face_normals = Vec::with_capacity(meshlet.triangles.len());

    for tri in &meshlet.triangles {
        let vi0 = meshlet.vertices[tri[0] as usize] as usize;
        let vi1 = meshlet.vertices[tri[1] as usize] as usize;
        let vi2 = meshlet.vertices[tri[2] as usize] as usize;

        let p0 = Vec3::from_array(positions[vi0]);
        let p1 = Vec3::from_array(positions[vi1]);
        let p2 = Vec3::from_array(positions[vi2]);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let fnorm = e1.cross(e2).normalize_or_zero();
        if fnorm.length_squared() > 1e-6 {
            avg_normal += fnorm;
            face_normals.push(fnorm);
        }
    }

    let avg_len = avg_normal.length();
    if avg_len > 1e-6 {
        meshlet.axis = avg_normal / avg_len;
        let mut min_dot = 1.0_f32;
        for fnorm in &face_normals {
            min_dot = min_dot.min(meshlet.axis.dot(*fnorm));
        }
        meshlet.cutoff = min_dot.clamp(-1.0, 1.0);
    } else {
        meshlet.axis = Vec3::Y;
        meshlet.cutoff = -1.0; // omnidirectional
    }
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

        // 2. Backface cluster culling using normal cone
        // If all face normals in the cluster point away from the camera, cull the entire cluster!
        if m.cutoff > 0.0 {
            let to_cam = camera_pos - m.center;
            let dist = to_cam.length();
            if dist > m.radius {
                let to_cam_dir = to_cam / dist;
                // If dot product with cone axis is less than -sin(angle) * (r/d) - cutoff:
                // Conservatively: if to_cam_dir.dot(axis) + (m.radius / dist) < -sqrt(1 - cutoff^2):
                let sin_cutoff = (1.0 - m.cutoff * m.cutoff).max(0.0).sqrt();
                let backface_threshold = -sin_cutoff * (m.radius / dist) - 0.01;
                if to_cam_dir.dot(m.axis) < backface_threshold && to_cam_dir.dot(m.axis) < 0.0 {
                    // Cluster is backfacing camera
                    continue;
                }
            }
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
        let dist = length(to_cam);
        if (dist > radius) {
            let to_cam_dir = to_cam / dist;
            let sin_cutoff = sqrt(max(1.0 - cutoff * cutoff, 0.0));
            let threshold = -sin_cutoff * (radius / dist) - 0.01;
            let ndot = dot(to_cam_dir, m.cone.xyz);
            if (ndot < threshold && ndot < 0.0) {
                return;
            }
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
        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) {
            if let Some(draws) =
                Self::dispatch_wgpu_cull(device, queue, &packed, frustum, camera_pos)
            {
                return (draws, true);
            }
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
            camera_and_count: [camera_pos.x, camera_pos.y, camera_pos.z, packed.len() as f32],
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn meshlet_culling_frustum_and_cone() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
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
        assert_eq!(behind_visible.len(), 0, "Backfacing meshlet should be culled by normal cone");
    }

    #[test]
    fn gpu_meshlet_culler_matches_cpu_parity() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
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
}
