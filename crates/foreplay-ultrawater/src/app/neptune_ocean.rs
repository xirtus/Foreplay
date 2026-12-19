//! Optional Neptune ocean and ray queries in the existing Triton frame.

use std::borrow::Cow;

use neptune::{
    IfftOceanConfig, IfftOceanGpu, InfiniteOceanCamera, InfiniteOceanConfig, InfiniteOceanRenderer,
    OceanRayTracedScene, OceanRayTracingConfig,
};
use wgpu::util::DeviceExt;

use crate::engine::mat4::CameraState;
use crate::scene::sky::SkySystem;
use crate::water::ocean_sim::OceanParams;

use super::frame::{DEPTH_FORMAT, HDR_FORMAT, OpaqueScene, RenderTargets};
use super::neptune_depth::{ForwardDepth, forward_view_proj};

/// Active Neptune surface path for this scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeptuneOceanStatus {
    /// Raster ocean with screen-space optical inputs.
    Raster,
    /// Neptune's ray-query ocean with a static scene acceleration structure.
    RayTraced { triangles: u64 },
}

/// Sized Neptune-only resources for comparison captures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NeptuneOceanAllocations {
    /// IFFT textures and buffers reported by Neptune.
    pub solver_bytes: usize,
    /// CDLOD renderer buffers and textures reported by Neptune.
    pub renderer_bytes: usize,
    /// Logical bytes of the two forward Depth32Float targets.
    pub depth_bytes: usize,
}

/// Opaque geometry already present in the benchmark scene, expressed in world metres.
pub struct RayMesh<'a> {
    /// Packed xyz positions.
    pub positions: Cow<'a, [f32]>,
    /// Triangle-list indices.
    pub indices: Cow<'a, [u32]>,
    /// Linear RGB(A) for hits outside the opaque snapshot.
    pub albedo: [f32; 4],
}

struct RayInputs {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    descriptor: wgpu::BlasTriangleGeometrySizeDescriptor,
    blas: wgpu::Blas,
}

pub(crate) struct RayScene {
    pub(crate) tlas: wgpu::Tlas,
    pub(crate) palette: Vec<[f32; 4]>,
    pub(crate) triangles: u64,
}

impl RayScene {
    pub(crate) fn build<'a>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        meshes: impl Iterator<Item = RayMesh<'a>>,
    ) -> Result<Self, String> {
        let mut inputs = Vec::new();
        let mut palette = Vec::new();
        let mut triangles = 0;
        let limits = device.limits();
        for mesh in meshes.filter(|mesh| !mesh.positions.is_empty() && !mesh.indices.is_empty()) {
            let vertex_count = mesh.positions.len() / 3;
            if !mesh.positions.len().is_multiple_of(3)
                || !mesh.indices.len().is_multiple_of(3)
                || mesh
                    .indices
                    .iter()
                    .any(|&index| index as usize >= vertex_count)
            {
                return Err("invalid Triton ocean ray triangle geometry".into());
            }
            let primitive_count = mesh.indices.len() / 3;
            if primitive_count > limits.max_blas_primitive_count as usize {
                return Err(format!(
                    "ocean ray mesh has {primitive_count} triangles, device BLAS limit is {}",
                    limits.max_blas_primitive_count
                ));
            }
            let create = |label, contents| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::BLAS_INPUT,
                })
            };
            let descriptor = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: vertex_count as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(mesh.indices.len() as u32),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            };
            let blas = device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("Triton static ocean mesh"),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![descriptor.clone()],
                },
            );
            inputs.push(RayInputs {
                vertices: create(
                    "Triton ocean ray vertices",
                    bytemuck::cast_slice(&mesh.positions),
                ),
                indices: create(
                    "Triton ocean ray indices",
                    bytemuck::cast_slice(&mesh.indices),
                ),
                descriptor,
                blas,
            });
            palette.push(mesh.albedo);
            triangles += primitive_count as u64;
        }
        if inputs.is_empty() {
            return Err("Neptune ray tracing needs opaque geometry; use the island scene".into());
        }
        if inputs.len() > limits.max_tlas_instance_count as usize {
            return Err(format!(
                "ocean ray scene has {} instances, device TLAS limit is {}",
                inputs.len(),
                limits.max_tlas_instance_count
            ));
        }
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("Triton static ocean scene"),
            max_instances: inputs.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (i, geom) in inputs.iter().enumerate() {
            tlas[i] = Some(wgpu::TlasInstance::new(
                &geom.blas, identity, i as u32, 0xff,
            ));
        }
        let entries: Vec<_> = inputs
            .iter()
            .map(|geom| wgpu::BlasBuildEntry {
                blas: &geom.blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &geom.descriptor,
                        vertex_buffer: &geom.vertices,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: Some(&geom.indices),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            })
            .collect();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("build Triton acceleration structures"),
        });
        enc.build_acceleration_structures(entries.iter(), [&tlas]);
        queue.submit([enc.finish()]);
        Ok(Self {
            tlas,
            palette,
            triangles,
        })
    }
}

pub(super) struct NeptuneOcean {
    renderer: InfiniteOceanRenderer,
    render_config: InfiniteOceanConfig,
    sim: Option<IfftOceanGpu>,
    depth: ForwardDepth,
    ray_scene: Option<RayScene>,
}

impl NeptuneOcean {
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scenes: &[Box<dyn OpaqueScene>],
        ray_traced: bool,
    ) -> Result<Self, String> {
        if ray_traced && !InfiniteOceanRenderer::supports_ray_tracing(device) {
            return Err(
                "Neptune ray tracing was requested, but EXPERIMENTAL_RAY_QUERY is unavailable"
                    .into(),
            );
        }
        let render_config = InfiniteOceanConfig {
            color_format: HDR_FORMAT,
            depth_format: Some(DEPTH_FORMAT),
            clear_color_on_render: false,
            clear_depth_on_render: false,
            render_sky_backdrop: false,
            ..InfiniteOceanConfig::default()
        };
        let mut renderer =
            InfiniteOceanRenderer::new(device, render_config).map_err(|e| e.to_string())?;
        let ray_scene = if ray_traced {
            let scene = RayScene::build(
                device,
                queue,
                scenes.iter().flat_map(|scene| scene.neptune_ray_meshes()),
            )?;
            renderer
                .bind_ray_traced_scene(
                    device,
                    queue,
                    Some(OceanRayTracedScene {
                        tlas: &scene.tlas,
                        instance_albedo: &scene.palette,
                    }),
                    OceanRayTracingConfig::default(),
                )
                .map_err(|e| e.to_string())?;
            if !renderer.ray_traced_scene_bound() {
                return Err("Neptune did not bind the requested ocean ray-query scene".into());
            }
            Some(scene)
        } else {
            None
        };
        Ok(Self {
            renderer,
            render_config,
            sim: None,
            depth: ForwardDepth::new(device),
            ray_scene,
        })
    }

    pub(super) fn status(&self) -> NeptuneOceanStatus {
        match &self.ray_scene {
            Some(scene) => NeptuneOceanStatus::RayTraced {
                triangles: scene.triangles,
            },
            None => NeptuneOceanStatus::Raster,
        }
    }

    pub(super) fn allocations(&self) -> NeptuneOceanAllocations {
        NeptuneOceanAllocations {
            solver_bytes: self
                .sim
                .as_ref()
                .map_or(0, IfftOceanGpu::allocated_vram_bytes),
            renderer_bytes: self.renderer.allocated_vram_bytes(),
            depth_bytes: self.depth.allocated_bytes(),
        }
    }

    pub(super) fn reset(&mut self) {
        // Clear prior-view foam history along with the native world reset.
        self.sim = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
        cam: &CameraState,
        sky: &SkySystem,
        weather: OceanParams,
        elapsed: f64,
        dt: f64,
    ) {
        let sim_config = IfftOceanConfig {
            wind_speed_mps: weather.wind_speed,
            wind_dir_rad: weather.wind_direction.to_radians(),
            fetch_km: weather.fetch_km,
            swell_factor: weather.wind_swell,
            choppiness: weather.choppiness,
            jonswap_gamma: weather.gamma,
            foam_decay_rate: weather.foam_recovery,
            ..Default::default()
        };
        let sim = self
            .sim
            .get_or_insert_with(|| IfftOceanGpu::new(device, queue, sim_config));
        if *sim.config() != sim_config {
            sim.rebuild_h0_spectrum(device, queue, sim_config);
        }
        let sim_time = elapsed as f32 * weather.time_scale;
        sim.encode_step(enc, queue, sim_time, dt as f32 * weather.time_scale);
        let (opaque_depth, ocean_depth) = self.depth.prepare(
            device,
            enc,
            &targets.resolved_depth_view,
            targets.width,
            targets.height,
        );
        self.render_config.sun_dir = sky.sun_dir;
        self.render_config.sun_color = sky.sun_color;
        self.renderer.set_config(self.render_config);
        self.renderer
            .bind_scene_optics(Some(&targets.opaque_color_view), Some(opaque_depth));
        let neptune_cam = InfiniteOceanCamera::new(
            cam.eye.map(|v| v as f32),
            forward_view_proj(&cam.view_proj_reversed_z),
            sim_time,
        );
        self.renderer.encode_render(
            device,
            queue,
            enc,
            sim,
            &neptune_cam,
            &targets.hdr_view,
            Some(ocean_depth),
        );
    }
}
