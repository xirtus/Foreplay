// SPDX-License-Identifier: MPL-2.0
//! Live 4K-capable `wgpu 30.0.2` HDR Renderer for the Athenaion Greek Open World.
//!
//! Pipeline stages:
//! 1. 2-Cascade Directional Shadow Maps (`Depth32Float`, `2048×2048×2` `D2Array`)
//!    snapped to texel grid (`±55 m` contact cascade + `±320 m` landscape cascade).
//! 2. Physical Rayleigh/Mie Aegean sky dome rendered into `Rgba16Float` HDR target.
//! 3. Analytical world-space PBR pass (frustum-culled spatial chunks, Gerstner sea,
//!    animated fountains, parallax 3D interiors, mini-NRC bounce GI, and dynamic vehicles/avatars).
//! 4. ForeplaySR-style AgX filmic post-process (`grade.wgsl`) with edge-preserving CAS,
//!    highlight bloom, screen-space sun god-rays, split-toning, vignette, and 1P lens curvature.

#![forbid(unsafe_code)]

use std::path::Path;

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::arch_mesh::WorldGeometry;
use crate::types::{CameraFrame, DynamicMeshDraw, MeshChunk, WorldVertex};
use crate::vehicles::DynamicMeshData;

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const CAPTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_HALF_EXTENT_0: f32 = 55.0;
const SHADOW_HALF_EXTENT_1: f32 = 320.0;
const INITIAL_DYNAMIC_CAPACITY: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj_0: [[f32; 4]; 4],
    light_view_proj_1: [[f32; 4]; 4],
    camera_pos_time: [f32; 4],
    sun_dir_intensity: [f32; 4],
    fog_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObjectUniforms {
    model: [[f32; 4]; 4],
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GradeUniforms {
    params0: [f32; 4],
    params1: [f32; 4],
    sun_screen: [f32; 4],
}

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
}

struct GpuChunk {
    mesh: GpuMesh,
    center: Vec3,
    radius: f32,
}

struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts the 6 normalized frustum planes for `wgpu` clip space (`z in [0, 1]`).
    fn from_view_proj(m: Mat4) -> Self {
        let r0 = Vec4::new(m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x);
        let r1 = Vec4::new(m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y);
        let r2 = Vec4::new(m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z);
        let r3 = Vec4::new(m.x_axis.w, m.y_axis.w, m.z_axis.w, m.w_axis.w);

        let raw = [
            r3 + r0, // left
            r3 - r0, // right
            r3 + r1, // bottom
            r3 - r1, // top
            r2,      // near (z >= 0)
            r3 - r2, // far (z <= w)
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.iter().enumerate() {
            let len = p.truncate().length().max(1e-6);
            planes[i] = *p / len;
        }
        Self { planes }
    }

    #[inline]
    fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        for p in &self.planes {
            if p.truncate().dot(center) + p.w < -radius {
                return false;
            }
        }
        true
    }
}

/// Complete live HDR renderer for the Athenaion Aegean Open World.
pub struct WorldRenderer {
    surface_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    // Pipelines
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    grade_pipeline: wgpu::RenderPipeline,
    grade_pipeline_rgba: wgpu::RenderPipeline,

    // Uniforms & Bind Groups
    frame_buf: wgpu::Buffer,
    shadow_frame_bufs: [wgpu::Buffer; 2],
    shadow_frame_bind_groups: [wgpu::BindGroup; 2],
    frame_bind_group: wgpu::BindGroup,

    obj_bgl: wgpu::BindGroupLayout,
    obj_buf: wgpu::Buffer,
    obj_bind_group: wgpu::BindGroup,
    obj_stride: u32,
    obj_capacity: usize,
    obj_staging: Vec<u8>,

    grade_bgl: wgpu::BindGroupLayout,
    grade_buf: wgpu::Buffer,
    grade_sampler: wgpu::Sampler,
    grade_bind_group: wgpu::BindGroup,

    // Render targets
    _shadow_tex: wgpu::Texture,
    shadow_layer_views: [wgpu::TextureView; 2],
    _shadow_array_view: wgpu::TextureView,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    // Uploaded GPU geometry
    chunks: Vec<GpuChunk>,
    sea_mesh: Option<GpuMesh>,
    fountain_mesh: Option<GpuMesh>,
    dynamic_meshes: Vec<Option<GpuMesh>>,

    // Per-frame telemetry
    pub last_drawn_chunks: usize,
    pub last_drawn_triangles: usize,
}

impl WorldRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        world: &WorldGeometry,
        dynamic_meshes: &[DynamicMeshData],
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);

        let world_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("athenaion_world_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("world.wgsl").into()),
        });
        let grade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("athenaion_grade_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("grade.wgsl").into()),
        });

        // 2-Cascade Shadow Map (2048x2048x2 Depth32Float D2Array)
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("athenaion_shadow_csm"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("athenaion_shadow_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let shadow_layer_views = [
            shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("athenaion_shadow_layer_0"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            }),
            shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("athenaion_shadow_layer_1"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: 1,
                array_layer_count: Some(1),
                ..Default::default()
            }),
        ];
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("athenaion_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Frame uniforms & bind group 0
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("athenaion_frame_uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("athenaion_shadow_frame_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<FrameUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });
        let shadow_frame_bufs = [
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("athenaion_shadow_frame_buf_0"),
                size: std::mem::size_of::<FrameUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("athenaion_shadow_frame_buf_1"),
                size: std::mem::size_of::<FrameUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ];
        let shadow_frame_bind_groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("athenaion_shadow_frame_bg_0"),
                layout: &shadow_frame_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_frame_bufs[0].as_entire_binding(),
                }],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("athenaion_shadow_frame_bg_1"),
                layout: &shadow_frame_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_frame_bufs[1].as_entire_binding(),
                }],
            }),
        ];
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("athenaion_frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FrameUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("athenaion_frame_bg"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        // Object uniforms (bind group 1 with dynamic offset)
        let min_align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let obj_size = std::mem::size_of::<ObjectUniforms>() as u32;
        let obj_stride = obj_size.div_ceil(min_align) * min_align;
        let obj_capacity = INITIAL_DYNAMIC_CAPACITY;

        let obj_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("athenaion_obj_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<ObjectUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });
        let (obj_buf, obj_bind_group) =
            create_object_buffer(device, &obj_bgl, obj_stride, obj_capacity);

        // Initialize slot 0 with identity transform
        let identity = ObjectUniforms {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            tint: [1.0, 1.0, 1.0, 1.0],
        };
        queue.write_buffer(&obj_buf, 0, bytemuck::bytes_of(&identity));

        // Pipeline layouts
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("athenaion_shadow_pl"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&obj_bgl)],
            immediate_size: 0,
        });
        let world_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("athenaion_world_pl"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&obj_bgl)],
            immediate_size: 0,
        });
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("athenaion_sky_pl"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });

        let vertex_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32x3,
            3 => Float32,
            4 => Float32x4,
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WorldVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attrs,
        };

        // 1. Shadow pipeline
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("athenaion_shadow_pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 2. Sky dome pipeline (drawn first into HDR target, no depth write)
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("athenaion_sky_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3. Main HDR PBR pipeline
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("athenaion_main_pipeline"),
            layout: Some(&world_pl),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 4. Filmic post-process pipelines (surface_format + Rgba8UnormSrgb for PNG capture)
        let grade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("athenaion_grade_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<GradeUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let grade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("athenaion_grade_pl"),
            bind_group_layouts: &[Some(&grade_bgl)],
            immediate_size: 0,
        });
        let grade_pipeline = build_grade_pipeline(device, &grade_shader, &grade_pl, surface_format);
        let grade_pipeline_rgba =
            build_grade_pipeline(device, &grade_shader, &grade_pl, CAPTURE_FORMAT);

        let grade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("athenaion_grade_uniforms"),
            size: std::mem::size_of::<GradeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grade_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("athenaion_grade_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let (hdr_tex, hdr_view, depth_tex, depth_view) =
            create_frame_targets(device, width, height);
        let grade_bind_group =
            create_grade_bind_group(device, &grade_bgl, &grade_buf, &hdr_view, &grade_sampler);

        // Upload world chunks & water meshes
        let mut chunks = Vec::with_capacity(world.chunks.len());
        for c in &world.chunks {
            if let Some(mesh) = upload_chunk(device, "athenaion_chunk", c) {
                chunks.push(GpuChunk {
                    mesh,
                    center: Vec3::from_array(c.center),
                    radius: c.radius.max(1.0),
                });
            }
        }
        let sea_mesh = upload_chunk(device, "athenaion_sea", &world.sea_chunk);
        let fountain_mesh =
            upload_chunk(device, "athenaion_fountains", &world.fountain_water_chunk);

        // Upload dynamic meshes (cars, wheels, avatars, boats)
        let mut uploaded_dynamics = Vec::with_capacity(dynamic_meshes.len());
        for dm in dynamic_meshes {
            uploaded_dynamics.push(upload_raw_mesh(
                device,
                "athenaion_dynamic_mesh",
                &dm.vertices,
                &dm.indices,
            ));
        }

        Self {
            surface_format,
            width,
            height,
            shadow_pipeline,
            sky_pipeline,
            main_pipeline,
            grade_pipeline,
            grade_pipeline_rgba,
            frame_buf,
            shadow_frame_bufs,
            shadow_frame_bind_groups,
            frame_bind_group,
            obj_bgl,
            obj_buf,
            obj_bind_group,
            obj_stride,
            obj_capacity,
            obj_staging: vec![0u8; obj_capacity * obj_stride as usize],
            grade_bgl,
            grade_buf,
            grade_sampler,
            grade_bind_group,
            _shadow_tex: shadow_tex,
            shadow_layer_views,
            _shadow_array_view: shadow_array_view,
            _hdr_tex: hdr_tex,
            hdr_view,
            _depth_tex: depth_tex,
            depth_view,
            chunks,
            sea_mesh,
            fountain_mesh,
            dynamic_meshes: uploaded_dynamics,
            last_drawn_chunks: 0,
            last_drawn_triangles: 0,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let (hdr_tex, hdr_view, depth_tex, depth_view) =
            create_frame_targets(device, width, height);
        self.grade_bind_group = create_grade_bind_group(
            device,
            &self.grade_bgl,
            &self.grade_buf,
            &hdr_view,
            &self.grade_sampler,
        );
        self._hdr_tex = hdr_tex;
        self.hdr_view = hdr_view;
        self._depth_tex = depth_tex;
        self.depth_view = depth_view;
    }

    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        cam: &CameraFrame,
        dynamics: &[DynamicMeshDraw],
    ) {
        self.render_internal(
            device,
            queue,
            target_view,
            cam,
            dynamics,
            self.surface_format,
            false,
        );
    }

    /// Renders a frame into an offscreen `Rgba8UnormSrgb` texture at `(width, height)`,
    /// reads it back with 256-byte row alignment, and saves it as a PNG file.
    pub fn capture_png(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        cam: &CameraFrame,
        dynamics: &[DynamicMeshDraw],
        out_path: &Path,
    ) -> Result<(), String> {
        let width = width.max(1);
        let height = height.max(1);
        let prev_size = (self.width, self.height);
        if prev_size != (width, height) {
            self.resize(device, width, height);
        }

        let offscreen = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("athenaion_capture_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CAPTURE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let offscreen_view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

        self.render_internal(
            device,
            queue,
            &offscreen_view,
            cam,
            dynamics,
            CAPTURE_FORMAT,
            true,
        );

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("athenaion_capture_readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("athenaion_capture_copy"),
        });
        encoder.copy_texture_to_buffer(
            offscreen.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed during capture: {e}"))?;
        rx.recv()
            .map_err(|e| format!("GPU map channel error: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e:?}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Failed to read mapped capture buffer: {e:?}"))?;
        let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            pixels.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback.unmap();

        if prev_size != (width, height) {
            self.resize(device, prev_size.0, prev_size.1);
        }

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
            }
        }

        let img = image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "Failed to build RgbaImage from captured pixels".to_string())?;
        img.save(out_path)
            .map_err(|e| format!("Failed to save PNG to {}: {e}", out_path.display()))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_internal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        cam: &CameraFrame,
        dynamics: &[DynamicMeshDraw],
        dst_format: wgpu::TextureFormat,
        use_rgba_grade: bool,
    ) {
        let eye = Vec3::from_array(cam.eye);
        let target = Vec3::from_array(cam.target);
        let forward = (target - eye).normalize_or(Vec3::NEG_Z);
        let sun_dir =
            Vec3::from_array(cam.sun_dir).normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = mat4_look_at_rh(eye, target, Vec3::Y);
        let proj = mat4_perspective_rh(
            cam.fov_y_rad.clamp(0.2, 2.2),
            aspect,
            cam.near.max(0.05),
            cam.far.max(100.0),
        );
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        // 2-Cascade texel-snapped directional shadow frusta:
        // Cascade 0 (±55 m): razor-sharp contact shadows in alleys, fountains, cars, pedestrians
        // Cascade 1 (±320 m): full Acropolis, harbor & hillside shadows
        let shadow_center_0 = eye + forward * 26.0;
        let shadow_center_1 = eye + forward * 120.0;
        let light_vp_0 = build_cascade_vp(shadow_center_0, sun_dir, SHADOW_HALF_EXTENT_0);
        let light_vp_1 = build_cascade_vp(shadow_center_1, sun_dir, SHADOW_HALF_EXTENT_1);

        let frame_uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj_0: light_vp_0.to_cols_array_2d(),
            light_view_proj_1: light_vp_1.to_cols_array_2d(),
            camera_pos_time: [eye.x, eye.y, eye.z, cam.time_sec],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, 3.6],
            fog_params: [
                0.00014,
                0.0,
                1.0 / SHADOW_MAP_SIZE as f32,
                sun_dir.y.clamp(0.0, 1.0),
            ],
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_uniforms));

        // Cascade 0 shadow pass reads light_view_proj_0; Cascade 1 shadow pass also reads light_view_proj_0
        // from its dedicated uniform buffer so both passes share the exact same vs_shadow entrypoint.
        queue.write_buffer(
            &self.shadow_frame_bufs[0],
            0,
            bytemuck::bytes_of(&frame_uniforms),
        );
        let mut frame_uniforms_c1 = frame_uniforms;
        frame_uniforms_c1.light_view_proj_0 = light_vp_1.to_cols_array_2d();
        queue.write_buffer(
            &self.shadow_frame_bufs[1],
            0,
            bytemuck::bytes_of(&frame_uniforms_c1),
        );

        // Ensure dynamic object uniform capacity (slot 0 = identity, 1..=N = dynamics)
        let needed_slots = 1 + dynamics.len();
        if needed_slots > self.obj_capacity {
            self.obj_capacity = needed_slots.next_power_of_two();
            let (buf, bg) =
                create_object_buffer(device, &self.obj_bgl, self.obj_stride, self.obj_capacity);
            self.obj_buf = buf;
            self.obj_bind_group = bg;
            self.obj_staging
                .resize(self.obj_capacity * self.obj_stride as usize, 0);
        }

        // Write slot 0 (identity) + dynamic slots into staging and upload once
        let stride = self.obj_stride as usize;
        let obj_bytes = std::mem::size_of::<ObjectUniforms>();
        let identity = ObjectUniforms {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            tint: [1.0, 1.0, 1.0, 1.0],
        };
        self.obj_staging[0..obj_bytes].copy_from_slice(bytemuck::bytes_of(&identity));
        for (i, d) in dynamics.iter().enumerate() {
            let off = (i + 1) * stride;
            let u = ObjectUniforms {
                model: d.model_mat,
                tint: d.tint,
            };
            self.obj_staging[off..off + obj_bytes].copy_from_slice(bytemuck::bytes_of(&u));
        }
        queue.write_buffer(&self.obj_buf, 0, &self.obj_staging[..needed_slots * stride]);

        // Grade uniforms (including projected sun UV for subtle radial light shafts)
        let sun_clip = view_proj * (eye + sun_dir * 1000.0).extend(1.0);
        let sun_ndc = sun_clip.truncate() / sun_clip.w.abs().max(1e-4);
        let sun_uv_x = sun_ndc.x * 0.5 + 0.5;
        let sun_uv_y = 0.5 - sun_ndc.y * 0.5;
        let sun_forward = forward.dot(sun_dir).clamp(0.0, 1.0);
        let grade_uniforms = GradeUniforms {
            params0: [
                if cam.first_person { 0.032 } else { 0.0 },
                0.86,
                0.16,
                f32::from(dst_format.is_srgb()),
            ],
            params1: [0.15, 0.65, f32::from(cam.first_person), cam.time_sec],
            sun_screen: [sun_uv_x, sun_uv_y, sun_forward, aspect],
        };
        queue.write_buffer(&self.grade_buf, 0, bytemuck::bytes_of(&grade_uniforms));

        // CPU frustum + distance culling
        let frustum = Frustum::from_view_proj(view_proj);
        let max_draw_dist = cam.far.max(4200.0);
        let shadow_cull_r_0 = SHADOW_HALF_EXTENT_0 * 1.55;
        let shadow_cull_r_1 = SHADOW_HALF_EXTENT_1 * 1.55;

        let mut visible_chunks: Vec<usize> = Vec::with_capacity(self.chunks.len());
        let mut shadow_chunks_0: Vec<usize> = Vec::with_capacity(self.chunks.len() / 4 + 1);
        let mut shadow_chunks_1: Vec<usize> = Vec::with_capacity(self.chunks.len() / 2 + 1);
        for (idx, chunk) in self.chunks.iter().enumerate() {
            let dist_cam = chunk.center.distance(eye);
            if dist_cam <= max_draw_dist + chunk.radius
                && frustum.intersects_sphere(chunk.center, chunk.radius)
            {
                visible_chunks.push(idx);
            }
            if chunk.center.distance(shadow_center_0) <= shadow_cull_r_0 + chunk.radius {
                shadow_chunks_0.push(idx);
            }
            if chunk.center.distance(shadow_center_1) <= shadow_cull_r_1 + chunk.radius {
                shadow_chunks_1.push(idx);
            }
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("athenaion_frame_encoder"),
        });

        // Pass 1: 2-Cascade Directional Shadow Maps
        let cascade_specs = [
            (shadow_center_0, shadow_cull_r_0, &shadow_chunks_0),
            (shadow_center_1, shadow_cull_r_1, &shadow_chunks_1),
        ];
        for (c_idx, (c_center, c_cull_r, c_chunks)) in cascade_specs.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if c_idx == 0 {
                    "athenaion_shadow_pass_c0"
                } else {
                    "athenaion_shadow_pass_c1"
                }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layer_views[c_idx],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_frame_bind_groups[c_idx], &[]);
            pass.set_bind_group(1, &self.obj_bind_group, &[0]);

            for &idx in *c_chunks {
                let mesh = &self.chunks[idx].mesh;
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }

            for (i, d) in dynamics.iter().enumerate() {
                let Some(Some(mesh)) = self.dynamic_meshes.get(d.mesh_id as usize) else {
                    continue;
                };
                let pos = Vec3::new(d.model_mat[3][0], d.model_mat[3][1], d.model_mat[3][2]);
                if pos.distance(*c_center) <= *c_cull_r + 12.0 {
                    let dyn_off = ((i + 1) as u32) * self.obj_stride;
                    pass.set_bind_group(1, &self.obj_bind_group, &[dyn_off]);
                    pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        // Pass 2: Sky Dome + Main HDR PBR World
        let mut drawn_chunks = 0usize;
        let mut drawn_indices = 0usize;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("athenaion_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.25,
                            g: 0.50,
                            b: 0.85,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            // 2a. Physical Aegean Sky Dome
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.draw(0..3, 0..1);

            // 2b. World geometry (static chunks + sea + fountains)
            pass.set_pipeline(&self.main_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, &self.obj_bind_group, &[0]);

            for &idx in &visible_chunks {
                let mesh = &self.chunks[idx].mesh;
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                drawn_chunks += 1;
                drawn_indices += mesh.index_count as usize;
            }

            if let Some(sea) = &self.sea_mesh {
                pass.set_vertex_buffer(0, sea.vertex_buf.slice(..));
                pass.set_index_buffer(sea.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..sea.index_count, 0, 0..1);
                drawn_chunks += 1;
                drawn_indices += sea.index_count as usize;
            }

            if let Some(fountains) = &self.fountain_mesh {
                pass.set_vertex_buffer(0, fountains.vertex_buf.slice(..));
                pass.set_index_buffer(fountains.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..fountains.index_count, 0, 0..1);
                drawn_chunks += 1;
                drawn_indices += fountains.index_count as usize;
            }

            // 2c. Dynamic vehicles, wheels, avatars, boats
            for (i, d) in dynamics.iter().enumerate() {
                let Some(Some(mesh)) = self.dynamic_meshes.get(d.mesh_id as usize) else {
                    continue;
                };
                let pos = Vec3::new(d.model_mat[3][0], d.model_mat[3][1], d.model_mat[3][2]);
                if pos.distance(eye) > max_draw_dist + 25.0 || !frustum.intersects_sphere(pos, 14.0)
                {
                    continue;
                }
                let dyn_off = ((i + 1) as u32) * self.obj_stride;
                pass.set_bind_group(1, &self.obj_bind_group, &[dyn_off]);
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                drawn_indices += mesh.index_count as usize;
            }
        }

        // Pass 3: Fernbank-Style AgX Filmic Post-Process Grade
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("athenaion_grade_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let pipe = if use_rgba_grade {
                &self.grade_pipeline_rgba
            } else {
                &self.grade_pipeline
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.grade_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        queue.submit([encoder.finish()]);
        self.last_drawn_chunks = drawn_chunks;
        self.last_drawn_triangles = drawn_indices / 3;
    }
}

fn upload_chunk(device: &wgpu::Device, label: &str, chunk: &MeshChunk) -> Option<GpuMesh> {
    upload_raw_mesh(device, label, &chunk.vertices, &chunk.indices)
}

fn upload_raw_mesh(
    device: &wgpu::Device,
    label: &str,
    vertices: &[WorldVertex],
    indices: &[u32],
) -> Option<GpuMesh> {
    if vertices.is_empty() || indices.is_empty() {
        return None;
    }
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(GpuMesh {
        vertex_buf,
        index_buf,
        index_count: indices.len() as u32,
    })
}

fn create_object_buffer(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    stride: u32,
    capacity: usize,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("athenaion_obj_uniforms"),
        size: (capacity * stride as usize) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("athenaion_obj_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<ObjectUniforms>() as u64),
            }),
        }],
    });
    (buffer, bind_group)
}

fn create_frame_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("athenaion_hdr_color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("athenaion_hdr_depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    (hdr_tex, hdr_view, depth_tex, depth_view)
}

fn create_grade_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    grade_buf: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("athenaion_grade_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: grade_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn build_grade_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("athenaion_grade_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_grade"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_grade"),
            targets: &[Some(target_format.into())],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Builds a right-handed view matrix without triggering `bevy_math` deprecation warnings.
#[inline]
fn mat4_look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Builds a right-handed perspective projection matrix for `wgpu` `[0, 1]` clip-space Z.
#[inline]
fn mat4_perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let r = z_far / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(f / aspect.max(1e-4), 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * z_near, 0.0),
    )
}

/// Builds a right-handed orthographic projection matrix for `wgpu` `[0, 1]` clip-space Z.
#[inline]
fn mat4_orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rcp_w = 1.0 / (right - left);
    let rcp_h = 1.0 / (top - bottom);
    let r = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(
            -(right + left) * rcp_w,
            -(top + bottom) * rcp_h,
            r * near,
            1.0,
        ),
    )
}

/// Builds a texel-snapped directional shadow cascade view-projection matrix.
fn build_cascade_vp(center_world: Vec3, sun_dir: Vec3, half_extent: f32) -> Mat4 {
    let light_up = if sun_dir.y.abs() > 0.96 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_view_raw = mat4_look_at_rh(center_world + sun_dir * 450.0, center_world, light_up);
    let texel_world = (2.0 * half_extent) / SHADOW_MAP_SIZE as f32;
    let center_ls = light_view_raw.transform_point3(center_world);
    let snapped_x = (center_ls.x / texel_world).round() * texel_world;
    let snapped_y = (center_ls.y / texel_world).round() * texel_world;
    let delta_ls = Vec3::new(snapped_x - center_ls.x, snapped_y - center_ls.y, 0.0);
    let light_view = Mat4::from_translation(delta_ls) * light_view_raw;
    let light_proj = mat4_orthographic_rh(
        -half_extent,
        half_extent,
        -half_extent,
        half_extent,
        10.0,
        1100.0,
    );
    light_proj * light_view
}
