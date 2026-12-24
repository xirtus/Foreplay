// SPDX-License-Identifier: MPL-2.0

use crate::gpu_scratch::{
    ComputeBinding, GpuBufferPool, bgl_buffer, create_buffer_bind_group, create_compute_bgl,
    create_compute_pipelines, encode_compute_pass,
};
use std::hash::{DefaultHasher, Hash, Hasher};

const RESOLVE_WGSL: &str = r#"
struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(1) var<storage, read_write> surface: array<RaysHouseSurface>;
@group(0) @binding(2) var<storage, read_write> scene_depth: array<f32>;
@group(0) @binding(3) var<storage, read> relief_hit: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> optics: vec4<f32>;

@compute @workgroup_size(8, 8, 1)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<u32>(camera.viewport_depth.xy);
    if (any(gid.xy >= dims)) { return; }
    let index = gid.y * dims.x + gid.x;
    let hit = relief_hit[index];
    let coarse_surface = surface[index].pos_depth;
    if (hit.w != 1.0 || !(coarse_surface.w > 0.0 && hit.x > 0.0 && hit.y > 0.0)) { return; }

    // Reconstruct the camera-local pixel direction with the same jittered
    // projection as the raster pass. World translation does not enter depth.
    let near = camera.viewport_depth.z;
    let far = camera.viewport_depth.w;
    let screen = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let ndc = vec2<f32>(2.0 * screen.x - 1.0, 1.0 - 2.0 * screen.y);
    let view_ray = normalize(vec3<f32>((ndc - optics.zw) / optics.xy, -1.0));
    let view_depth = -view_ray.z * hit.y;
    if (!(view_depth >= near && view_depth < far)) { return; }
    let resolved_z = (far / (far - near)) * (1.0 - near / view_depth);
    scene_depth[index] = resolved_z;
    let eye = camera.cam_pos.xyz;
    let camera_ray = (transpose(camera.view) * vec4<f32>(view_ray, 0.0)).xyz;
    surface[index].pos_depth = vec4<f32>(eye + camera_ray * hit.y, view_depth);
}
"#;

const WRITE_TEXTURE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> dims: vec4<u32>;
@group(0) @binding(1) var<storage, read> scene_depth: array<f32>;

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(2.0 * x - 1.0, 2.0 * y - 1.0, 0.0, 1.0);
}

@fragment
fn copy_depth(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    let pixel = vec2<u32>(position.xy);
    return scene_depth[pixel.y * dims.x + pixel.x];
}
"#;

#[derive(Debug)]
pub(super) struct GaussianDepthResolve {
    resolve_layout: wgpu::BindGroupLayout,
    resolve: wgpu::ComputePipeline,
    texture_layout: wgpu::BindGroupLayout,
    write_texture: wgpu::RenderPipeline,
}

impl GaussianDepthResolve {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        use ComputeBinding::{StorageRo, StorageRw, Uniform};
        let resolve_layout = create_compute_bgl(
            device,
            "unified_gaussian_depth_resolve_layout",
            &[Uniform, StorageRw, StorageRw, StorageRo, Uniform],
        );
        let resolve = create_compute_pipelines(
            device,
            "unified_gaussian_depth_resolve",
            RESOLVE_WGSL,
            &resolve_layout,
            &["resolve"],
            None,
        )
        .pop()
        .expect("one Gaussian depth resolve pipeline");
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unified_gaussian_depth_texture_bindings"),
            entries: &[
                bgl_buffer(0, fragment, wgpu::BufferBindingType::Uniform),
                bgl_buffer(
                    1,
                    fragment,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let texture_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("unified_gaussian_depth_texture_layout"),
                bind_group_layouts: &[Some(&texture_layout)],
                immediate_size: 0,
            });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unified_gaussian_depth_texture"),
            source: wgpu::ShaderSource::Wgsl(WRITE_TEXTURE_WGSL.into()),
        });
        let write_texture = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("unified_gaussian_depth_texture"),
            layout: Some(&texture_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("copy_depth"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            resolve_layout,
            resolve,
            texture_layout,
            write_texture,
        }
    }

    pub(super) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut GpuBufferPool,
        queue: &wgpu::Queue,
        samples: &wgpu::Buffer,
        projection: bevy_math::Mat4,
        dispatch: [u32; 3],
    ) {
        let optics = [
            projection.x_axis.x,
            projection.y_axis.y,
            -projection.z_axis.x,
            -projection.z_axis.y,
        ];
        pool.write_pod(
            device,
            queue,
            "u_gaussian_depth_optics",
            &optics,
            wgpu::BufferUsages::UNIFORM,
        );
        let resolve_keys = [
            "u_cam",
            "u_ray_surface_stor",
            "u_depth_stor",
            "u_gaussian_depth_optics",
        ];
        // The Rays House sample buffer is in another pool, whose local generation
        // counter can restart if its pipeline is replaced.
        let mut sample_identity = DefaultHasher::new();
        samples.hash(&mut sample_identity);
        let resolve_generation =
            pool.generation_hash(&resolve_keys, &[], &[sample_identity.finish()]);
        let resolve_bindings =
            pool.ensure_bind_group_with("bg_gaussian_depth_resolve", resolve_generation, |view| {
                create_buffer_bind_group(
                    device,
                    "unified_gaussian_depth_resolve_bindings",
                    &self.resolve_layout,
                    &[
                        view.buf(resolve_keys[0]),
                        view.buf(resolve_keys[1]),
                        view.buf(resolve_keys[2]),
                        samples,
                        view.buf(resolve_keys[3]),
                    ],
                )
            });
        encode_compute_pass(
            encoder,
            "unified_gaussian_depth_resolve",
            &self.resolve,
            &[resolve_bindings],
            dispatch,
        );
        let _ = pool.ensure_buffer_bind_group(
            device,
            "bg_gaussian_depth_texture",
            &self.texture_layout,
            &["u_unpack_u", "u_depth_stor"],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("unified_gaussian_depth_texture"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &pool.texture("u_depth").view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.write_texture);
        pass.set_bind_group(0, pool.bind_group("bg_gaussian_depth_texture"), &[]);
        pass.draw(0..3, 0..1);
    }
}
