// SPDX-License-Identifier: MPL-2.0
//! Route geometry stays resident. Each view compacts its own 128-triangle
//! cluster list so a tree behind the camera can still cast a visible shadow.
use super::{Mesh, bind};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_render::{
    gaussian_causal_splats::{CausalGaussianSplat, CausalMaterialKind},
    nanite_cluster_gpu::{
        GpuClusterBounds, GpuClusterDrawDesc, GpuClusterInstance, MAX_MESHLET_TRIS,
        NaniteClusterCullerGpu, ROOT_PARENT_ERROR, morton3d_10bit,
    },
};
use wgpu::{BindGroup, BufferUsages, Device, RenderPipeline, util::DeviceExt};

pub struct View {
    pub culler: NaniteClusterCullerGpu,
    pub geometry: BindGroup,
}

pub struct Page {
    pub shadow: View,
    pub camera: View,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Packed {
    position: [f32; 3],
    normal: [i8; 4],
    albedo_kind: [u8; 4],
}

pub fn upload(
    gpu: &Device,
    mesh: &Mesh,
    shadow: &RenderPipeline,
    camera: &RenderPipeline,
) -> Result<(Vec<Page>, Vec<CausalGaussianSplat>), String> {
    if mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err("expected an indexed triangle course".into());
    }
    let mut ordered = Vec::with_capacity(mesh.indices.len() / 3);
    let mut mist = Vec::new();
    // Fixed 0.5 m cells preserve local detail. Wrap at 512 m. The few
    // clusters crossing a wrap are conservative thanks to exact AABBs.
    for (i, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let mut p = Vec3::ZERO;
        for &index in tri {
            let vertex = mesh
                .vertices
                .get(index as usize)
                .ok_or("invalid course index")?;
            p += Vec3::from_array(vertex.position);
        }
        p /= 3.0;
        let cell = (p * 2.).floor().as_ivec3().as_uvec3() & 1023;
        ordered.push((morton3d_10bit(cell.x, cell.y, cell.z), i as u32));
        let kind = mesh.vertices[tri[0] as usize].material as u32;
        let spray = kind == 8 || kind == 7;
        // Sample emitters from the authored creek, falls and forest floor.
        let seed = (i as u32).wrapping_mul(0x9e3779b9);
        let rate = match kind {
            8 => 4,
            7 => 55,
            2 => 640,
            _ => continue,
        };
        if seed % rate == 0 {
            let phase = seed as f32 / u32::MAX as f32;
            let travel = mesh.vertices[tri[0] as usize].material.fract() / 0.9;
            let radius = if spray {
                0.10 + travel * travel * 0.22
            } else {
                1.44
            };
            mist.push(CausalGaussianSplat::new(
                p + Vec3::Y * if spray { 0.08 } else { 0.45 + phase * 1.25 },
                Vec3::new(0.33, 0.13, -0.15),
                Vec3::new(radius, radius * 0.52, radius),
                Quat::IDENTITY,
                [0.65, 0.78, 0.83],
                if kind == 8 {
                    0.013 + travel.powi(3) * 0.147
                } else if kind == 7 {
                    0.043
                } else {
                    0.014
                },
                CausalMaterialKind::WaterMist,
                0.8,
                0.1,
                phase * std::f32::consts::TAU,
            ));
        }
    }
    ordered.sort_unstable();
    let mut pages = Vec::new();
    let limit = gpu.limits().max_storage_buffer_binding_size as usize;
    let batch = limit / (3 * size_of::<Packed>() * MAX_MESHLET_TRIS) * MAX_MESHLET_TRIS;
    for page in ordered.chunks(batch) {
        let mut data = Vec::with_capacity(page.len() * 3);
        let mut clusters = Vec::new();
        let mut draws = Vec::new();
        for group in page.chunks(MAX_MESHLET_TRIS) {
            let start = data.len() as u32;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = -min;
            for &(_, t) in group {
                let i = t as usize * 3;
                for &index in &mesh.indices[i..i + 3] {
                    let v = &mesh.vertices[index as usize];
                    let xyz = Vec3::from_array(v.position);
                    min = min.min(xyz);
                    max = max.max(xyz);
                    let [r, g, b] = v.color.map(|c| (c * 255. + 0.5) as u8);
                    let [x, y, z] = v.normal.map(|n| (n * 127.).round() as i8);
                    // Falls are strips of consecutive vertex pairs. Store
                    // the ribbon side above the seven bits of travel.
                    let tag = match v.material as u8 {
                        8 => (v.material.fract() * 100.).round() as u8 | (((index & 1) as u8) << 7),
                        7 => (v.material.fract() * 100.).round() as u8,
                        _ => (v.material.fract() * 10.).round() as u8,
                    };
                    data.push(Packed {
                        position: v.position,
                        normal: [x, y, z, tag as i8],
                        albedo_kind: [r, g, b, v.material as u8],
                    });
                }
            }
            let center = ((min + max) * 0.5).to_array();
            let radius = (max - min).length() * 0.5 + 0.14; // wind envelope
            draws.push(GpuClusterDrawDesc {
                cluster_index: clusters.len() as u32,
                ..Default::default()
            });
            clusters.push(GpuClusterBounds::new(
                center,
                radius,
                [0., 1., 0.],
                1.,
                center,
                radius,
                0.,
                ROOT_PARENT_ERROR,
                start,
                data.len() as u32 - start,
                0,
                0,
            ));
        }
        let geometry = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Threadline resident triangles"),
            contents: bytemuck::cast_slice(&data),
            usage: BufferUsages::STORAGE,
        });
        let instance =
            GpuClusterInstance::new(Mat4::IDENTITY, [1.; 4], 0, clusters.len() as u32, 0, 0);
        let view = |pipeline: &RenderPipeline| -> Result<View, String> {
            let culler = NaniteClusterCullerGpu::new(gpu, &clusters, &[instance], &draws)
                .map_err(|e| e.to_string())?;
            let geometry = bind(
                gpu,
                pipeline,
                1,
                &[
                    (0, geometry.as_entire_binding()),
                    (1, culler.visible_draws_buffer().as_entire_binding()),
                ],
            );
            Ok(View { culler, geometry })
        };
        pages.push(Page {
            shadow: view(shadow)?,
            camera: view(camera)?,
        });
    }
    Ok((pages, mist))
}
