// SPDX-License-Identifier: MPL-2.0
//! wgpu side of Tessera scatter: buffers, the cull compute pass and the indirect draws.

use bytemuck::{Pod, Zeroable};
use foreplay_ground::{Cell, GroundMap, Wind, GROUND_WGSL, WIND_WGSL};
use wgpu::util::DeviceExt;

use crate::{
    SEE_THROUGH,
    camera, frustum_planes, ground, prototype_bounds, validate_prototypes, GroundResponse, Sway, ScatterCamera, ScatterError,
    ScatterInstance, ScatterLight, ScatterPrototype, ScatterVertex, SunShadow,
};

const SCATTER_WGSL: &str = include_str!("../shaders/scatter.wgsl");
const LIT_WGSL: &str = include_str!("../shaders/lit.wgsl");
const SUN_WGSL: &str = include_str!("../shaders/sun.wgsl");
/// Stands in for sun.wgsl when there is no shadow map.
const NO_SUN_WGSL: &str = "fn scatter_sunlight(p: vec3f, n: vec3f, pixel: vec2f) -> f32 { return 1.0; }";
const GBUFFER_WGSL: &str = include_str!("../shaders/gbuffer.wgsl");
const WORKGROUP: u32 = 256;
const INDIRECT_WORDS: u64 = 5;
/// The depth-only view the sun uses.
const SUN_VIEW: u32 = 1;
/// Depth format of the built-in sun shadow map.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

fn whole_wgsl(material: &str, entry: &str) -> String {
    format!("{GROUND_WGSL}\n{WIND_WGSL}\n{SCATTER_WGSL}\n// ---- caller material ----\n{material}\n// ----\n{entry}")
}

/// The whole shader that a caller's material for [`ScatterOutput::GBuffer`] or
/// [`ScatterOutput::SharedPass`] becomes part of, to check it without a graphics card.
#[must_use]
pub fn gbuffer_shader(material_wgsl: &str) -> String {
    whole_wgsl(material_wgsl, GBUFFER_WGSL)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuProto {
    center_radius: [f32; 4],
    first_bucket: u32,
    lod_count: u32,
    material: u32,
    flags: u32,
    sway: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuBucket {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    segment: u32,
    min_px: f32,
    proto: u32,
    lod: u32,
    capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuFrame {
    planes: [[f32; 4]; 6],
    cam_pos_proj_scale: [f32; 4],
    view_proj: [[f32; 4]; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    counts: [u32; 4],
    ground: [f32; 4],
    wind: [f32; 4],
    drift: [f32; 4],
    shadow_vp: [[f32; 4]; 4],
    shadow: [f32; 4],
}

/// Sizes of the current scatter set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScatterStats {
    pub prototypes: usize,
    pub buckets: usize,
    pub instances: usize,
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    pub instance_bytes: u64,
    /// Visible-list capacity (u32 entries): each prototype's instance count per LOD.
    pub visible_capacity: u64,
}

/// What the main view writes.
#[derive(Clone, Copy, Debug)]
pub enum ScatterOutput<'a> {
    /// One colour target, lit by [`ScatterLight`]; the WGSL defines `scatter_material`.
    Lit(wgpu::TextureFormat),
    /// The caller's own targets, for deferred lighting; the WGSL defines `struct GBufferOut` and
    /// `fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut` (`n` faces the viewer).
    GBuffer(&'a [wgpu::TextureFormat]),
    /// As [`ScatterOutput::GBuffer`], into a render pass that other things draw into too.
    SharedPass {
        targets: &'a [wgpu::TextureFormat],
        /// Samples per pixel of the pass.
        samples: u32,
        /// The nearest depth is 1 and the farthest 0.
        reversed_depth: bool,
    },
}

/// Everything beyond the prototypes that [`ScatterRenderer::with_options`] needs.
#[derive(Clone, Copy, Debug)]
pub struct ScatterOptions<'a> {
    pub output: ScatterOutput<'a>,
    /// Depth format of the main view.
    pub depth_format: wgpu::TextureFormat,
    /// Depth format of the depth-only views.
    pub depth_view_format: wgpu::TextureFormat,
    /// Depth-only views (sun shadow map, sky directions) next to the main view. They are
    /// numbered from 1; view 0 is the main one. Each costs its own visible list.
    pub depth_views: u32,
    /// Layout of a bind group the caller's WGSL declares at `@group(3)`, visible to the
    /// fragment stage. Set it on the pass before [`ScatterRenderer::draw`].
    pub extra_layout: Option<&'a wgpu::BindGroupLayout>,
}

/// The built-in sun shadow map.
struct SunMap {
    size: u32,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

/// One camera's culling results.
struct View {
    indirect: wgpu::Buffer,
    cull_bind: wgpu::BindGroup,
    draw_bind: wgpu::BindGroup,
    frame_bind: wgpu::BindGroup,
}

struct InstanceSet {
    count: u32,
    instances: wgpu::Buffer,
    buckets: wgpu::Buffer,
    indirect_template: wgpu::Buffer,
    views: Vec<View>,
    bucket_capacity: Vec<u32>,
    visible_capacity: u64,
}

/// The ground map on the GPU: a single untouched cell until the caller brings one.
struct Ground {
    cells: wgpu::Buffer,
    n: [u32; 2],
    /// Corner x, z, cell size, and the largest rise or fall so far.
    frame: [f32; 4],
    /// Version of the map that has been sent.
    seen: u64,
}

/// The meshes of every prototype, and what the shaders need to know about them.
/// How a vertex looks. 20 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VertexLook {
    normal: [i16; 4],
    uv: [f32; 2],
    aux: f32,
}

impl From<&ScatterVertex> for VertexLook {
    fn from(v: &ScatterVertex) -> Self {
        let [x, y, z] = v.normal;
        let k = f32::from(i16::MAX) / (x * x + y * y + z * z).sqrt().max(1.0);
        Self { normal: [x, y, z, 0.0].map(|a| (a * k).round() as i16), uv: v.uv, aux: v.aux }
    }
}

struct Geometry {
    protos_cpu: Vec<GpuProto>,
    buckets_cpu: Vec<GpuBucket>,
    two_sided: Vec<bool>,
    see_through: Vec<bool>,
    /// Places apart from how they look, as a card takes 2 GiB in one piece: 107 million vertices.
    places: wgpu::Buffer,
    looks: wgpu::Buffer,
    /// Which part each vertex belongs to, see [`ground::parts`].
    parts: wgpu::Buffer,
    indices: wgpu::Buffer,
    vertices: usize,
    vertex_bytes: u64,
    index_bytes: u64,
    protos: wgpu::Buffer,
    draw_params: wgpu::Buffer,
    draw_params_stride: u32,
}

impl Geometry {
    /// `protos` must have passed [`validate_prototypes`].
    fn new(device: &wgpu::Device, protos: &[ScatterPrototype]) -> Self {
        // As long as they will be: lists that double as they grow take twice the memory, and a
        // city is gigabytes.
        let lods = || protos.iter().flat_map(|p| &p.lods);
        let (all, corners) = (lods().map(|l| l.vertices.len()).sum(), lods().map(|l| l.indices.len()).sum());
        let mut places: Vec<[f32; 3]> = Vec::with_capacity(all);
        let mut looks: Vec<VertexLook> = Vec::with_capacity(all);
        let mut parts: Vec<[i16; 4]> = Vec::with_capacity(all);
        let mut idx: Vec<u32> = Vec::with_capacity(corners);
        let mut protos_cpu = Vec::new();
        let mut buckets_cpu = Vec::new();
        let mut two_sided = Vec::new();
        let mut see_through = Vec::new();
        for (pi, p) in protos.iter().enumerate() {
            let (c, r) = prototype_bounds(p);
            protos_cpu.push(GpuProto {
                center_radius: [c[0], c[1], c[2], r],
                first_bucket: buckets_cpu.len() as u32,
                lod_count: p.lods.len() as u32,
                material: p.material & !SEE_THROUGH,
                flags: u32::from(p.two_sided),
                sway: [0.0; 4],
            });
            for (li, l) in p.lods.iter().enumerate() {
                buckets_cpu.push(GpuBucket {
                    index_count: l.indices.len() as u32,
                    first_index: idx.len() as u32,
                    base_vertex: places.len() as i32,
                    segment: 0,
                    min_px: l.min_px,
                    proto: pi as u32,
                    lod: li as u32,
                    capacity: 0,
                });
                two_sided.push(p.two_sided);
                see_through.push(p.material & SEE_THROUGH != 0);
                places.extend(l.vertices.iter().map(|v| v.pos));
                looks.extend(l.vertices.iter().map(VertexLook::from));
                parts.extend(ground::parts(l, c, r));
                idx.extend_from_slice(&l.indices);
            }
        }
        let vertex_bytes = (std::mem::size_of_val(&*places) + std::mem::size_of_val(&*looks) + std::mem::size_of_val(&*parts)) as u64;
        let vertices = places.len();
        let buffer = |label, contents: &[u8]| {
            let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let places_buf = buffer("tessera_scatter_places", bytemuck::cast_slice(&places));
        drop(places);
        let looks_buf = buffer("tessera_scatter_looks", bytemuck::cast_slice(&looks));
        drop(looks);
        let parts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_parts"),
            contents: bytemuck::cast_slice(&parts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        drop(parts);
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_indices"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let protos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_protos"),
            contents: bytemuck::cast_slice(&protos_cpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut params = vec![0u8; stride as usize * buckets_cpu.len()];
        for b in 0..buckets_cpu.len() {
            params[b * stride as usize..b * stride as usize + 4].copy_from_slice(&(b as u32).to_le_bytes());
        }
        let draw_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_draw_params"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Self {
            protos_cpu,
            buckets_cpu,
            two_sided,
            see_through,
            places: places_buf,
            looks: looks_buf,
            parts: parts_buf,
            indices,
            vertices,
            vertex_bytes,
            index_bytes: (idx.len() * 4) as u64,
            protos: protos_buf,
            draw_params,
            draw_params_stride: stride,
        }
    }

    fn params(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.draw_params,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        })
    }
}

/// GPU-culled, LOD-picked, indirect-drawn scatter of many prototype meshes.
pub struct ScatterRenderer {
    geometry: Geometry,
    /// One per view, the main one first.
    frames: Vec<wgpu::Buffer>,
    params_layout: wgpu::BindGroupLayout,
    frame_layout: wgpu::BindGroupLayout,
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    draw_params_bind: wgpu::BindGroup,
    cull_pipeline: wgpu::ComputePipeline,
    draw_one_sided: wgpu::RenderPipeline,
    draw_two_sided: wgpu::RenderPipeline,
    /// Only where some prototype is see-through.
    draw_see_through: Option<wgpu::RenderPipeline>,
    depth_one_sided: wgpu::RenderPipeline,
    depth_two_sided: wgpu::RenderPipeline,
    /// Buckets [`Self::skip_unused`] found empty, per view: no draw call is made for them.
    unused: Vec<Vec<bool>>,
    sun_map: Option<SunMap>,
    ground: Ground,
    wind: Wind,
    set: Option<InstanceSet>,
}

impl std::fmt::Debug for ScatterRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScatterRenderer").field("stats", &self.stats()).finish()
    }
}

fn storage_entry(binding: u32, read_only: bool, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sun_map_with_layout(device: &wgpu::Device, size: u32) -> (SunMap, wgpu::BindGroupLayout) {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tessera_scatter_sun_layout"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
        ],
    });
    let view = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("tessera_scatter_sun_map"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("tessera_scatter_sun_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tessera_scatter_sun_bind"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    (SunMap { size, view, bind }, layout)
}

impl ScatterRenderer {
    /// Uploads the prototypes and builds the pipelines. `material_wgsl` must define
    /// `fn scatter_material(s: ScatterSurface) -> vec4f` (see [`crate::DEFAULT_MATERIAL_WGSL`]).
    /// Draws write `color_format` and test/write `depth_format` with `Less`.
    pub fn new(
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        material_wgsl: &str,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, ScatterError> {
        let options = ScatterOptions {
            output: ScatterOutput::Lit(color_format),
            depth_format,
            depth_view_format: depth_format,
            depth_views: 0,
            extra_layout: None,
        };
        Self::with_options(device, protos, material_wgsl, &options)
    }

    /// Like [`Self::new`], with soft sun shadows from a map `map_size` pixels square. Each frame
    /// call [`Self::encode_cull_with_sun`] in place of [`Self::encode_cull`].
    pub fn with_sun_shadows(
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        material_wgsl: &str,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        map_size: u32,
    ) -> Result<Self, ScatterError> {
        let options = ScatterOptions {
            output: ScatterOutput::Lit(color_format),
            depth_format,
            depth_view_format: SHADOW_FORMAT,
            depth_views: SUN_VIEW,
            extra_layout: None,
        };
        Self::build(device, protos, material_wgsl, &options, Some(map_size))
    }

    /// Like [`Self::new`], with a choice of output, extra depth-only views and a caller's bind
    /// group.
    pub fn with_options(
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        material_wgsl: &str,
        options: &ScatterOptions<'_>,
    ) -> Result<Self, ScatterError> {
        Self::build(device, protos, material_wgsl, options, None)
    }

    fn build(
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        material_wgsl: &str,
        options: &ScatterOptions<'_>,
        sun_map: Option<u32>,
    ) -> Result<Self, ScatterError> {
        validate_prototypes(protos)?;
        let geometry = Geometry::new(device, protos);
        let frames = (0..=options.depth_views)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tessera_scatter_frame"),
                    size: std::mem::size_of::<GpuFrame>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let all = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_frame_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: all,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true, all),
                storage_entry(3, true, all),
                storage_entry(4, true, all),
            ],
        });
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_cull_layout"),
            entries: &[
                storage_entry(0, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_draw_layout"),
            entries: &[storage_entry(2, true, wgpu::ShaderStages::VERTEX)],
        });
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_params_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            }],
        });
        let draw_params_bind = geometry.params(device, &params_layout);

        let (entry_wgsl, formats) = match options.output {
            ScatterOutput::Lit(format) => {
                let sun = if sun_map.is_some() { SUN_WGSL } else { NO_SUN_WGSL };
                (format!("{sun}\n{LIT_WGSL}"), vec![format])
            }
            ScatterOutput::GBuffer(formats) | ScatterOutput::SharedPass { targets: formats, .. } => {
                (GBUFFER_WGSL.to_owned(), formats.to_vec())
            }
        };
        let targets: Vec<Option<wgpu::ColorTargetState>> = formats
            .iter()
            .map(|&format| {
                Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })
            })
            .collect();
        let over: Vec<_> = targets
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, t)| {
                t.map(|t| match i {
                    0 => wgpu::ColorTargetState { blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), ..t },
                    _ => wgpu::ColorTargetState { write_mask: wgpu::ColorWrites::empty(), ..t },
                })
            })
            .collect();
        let source = whole_wgsl(material_wgsl, &entry_wgsl);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tessera_scatter"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tessera_scatter_cull_pl"),
            bind_group_layouts: &[Some(&frame_layout), Some(&cull_layout)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tessera_scatter_cull"),
            layout: Some(&cull_pl),
            module: &module,
            entry_point: Some("cs_cull"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let mut draw_groups = vec![Some(&frame_layout), Some(&draw_layout), Some(&params_layout)];
        let depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tessera_scatter_depth_pl"),
            bind_group_layouts: &draw_groups,
            immediate_size: 0,
        });
        let sun = sun_map.map(|size| sun_map_with_layout(device, size));
        if let Some(extra) = options.extra_layout.or(sun.as_ref().map(|(_, layout)| layout)) {
            draw_groups.push(Some(extra));
        }
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tessera_scatter_draw_pl"),
            bind_group_layouts: &draw_groups,
            immediate_size: 0,
        });
        let places_layout = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
        };
        let looks_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VertexLook>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![1 => Snorm16x4, 2 => Float32x2, 3 => Float32],
        };
        let parts_layout = wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![4 => Snorm16x4],
        };
        let (samples, reversed) = match options.output {
            ScatterOutput::SharedPass { samples, reversed_depth, .. } => (samples.max(1), reversed_depth),
            _ => (1, false),
        };
        let make = |cull: Option<wgpu::Face>, shaded: bool, solid: bool, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(if shaded { &draw_pl } else { &depth_pl }),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(if shaded { "vs_main" } else { "vs_depth" }),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(places_layout.clone()), Some(looks_layout.clone()), Some(parts_layout.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: if shaded { options.depth_format } else { options.depth_view_format },
                    depth_write_enabled: Some(solid),
                    depth_compare: Some(if shaded && reversed {
                        wgpu::CompareFunction::Greater
                    } else {
                        wgpu::CompareFunction::Less
                    }),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        slope_scale: if sun_map.is_some() && !shaded { 1.5 } else { 0.0 },
                        ..Default::default()
                    },
                }),
                multisample: wgpu::MultisampleState { count: if shaded { samples } else { 1 }, ..Default::default() },
                fragment: shaded.then(|| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: if solid { &targets } else { &over },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let back = Some(wgpu::Face::Back);
        let draw_one_sided = make(back, true, true, "tessera_scatter_draw_one_sided");
        let draw_two_sided = make(None, true, true, "tessera_scatter_draw_two_sided");
        let depth_one_sided = make(back, false, true, "tessera_scatter_depth_one_sided");
        let depth_two_sided = make(None, false, true, "tessera_scatter_depth_two_sided");
        let draw_see_through = geometry.see_through.contains(&true).then(|| make(None, true, false, "tessera_scatter_draw_see_through"));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(ScatterError(format!("scatter shader/pipeline: {err}")));
        }
        Ok(Self {
            geometry,
            frames,
            params_layout,
            frame_layout,
            cull_layout,
            draw_layout,
            draw_params_bind,
            cull_pipeline,
            draw_one_sided,
            draw_two_sided,
            draw_see_through,
            depth_one_sided,
            depth_two_sided,
            unused: Vec::new(),
            sun_map: sun.map(|(map, _)| map),
            ground: Ground {
                cells: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tessera_scatter_no_ground"),
                    contents: bytemuck::bytes_of(&Cell::default()),
                    usage: wgpu::BufferUsages::STORAGE,
                }),
                n: [1, 1],
                frame: [0.0, 0.0, 1.0, 0.0],
                seen: 0,
            },
            wind: Wind::default(),
            set: None,
        })
    }

    /// Replaces every prototype (shapes that deform, ground that was dug) without rebuilding the
    /// pipelines; see-through ones are drawn only if there were some from the start. The instance list, the ground responses and the sway are dropped: call
    /// [`Self::set_instances`], and [`Self::set_ground`] if there is a ground map, before drawing.
    pub fn set_prototypes(&mut self, device: &wgpu::Device, protos: &[ScatterPrototype]) -> Result<(), ScatterError> {
        validate_prototypes(protos)?;
        self.geometry = Geometry::new(device, protos);
        self.draw_params_bind = self.geometry.params(device, &self.params_layout);
        self.set = None;
        Ok(())
    }

    /// Replaces the instance list (any order). Instances naming a missing prototype are an error.
    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        instances: &[ScatterInstance],
    ) -> Result<(), ScatterError> {
        self.set_instances_with_room(device, instances, &[])
    }

    /// [`Self::set_instances`] with visible lists long enough for `room[p]` instances of
    /// prototype `p`, so that [`Self::move_instances`] may later turn instances into others
    /// (a whole board into a broken one). Missing entries count as 0.
    pub fn set_instances_with_room(
        &mut self,
        device: &wgpu::Device,
        instances: &[ScatterInstance],
        room: &[u32],
    ) -> Result<(), ScatterError> {
        let np = self.geometry.protos_cpu.len();
        let mut per_proto = vec![0u32; np];
        for (i, inst) in instances.iter().enumerate() {
            let Some(c) = per_proto.get_mut(inst.proto as usize) else {
                return Err(ScatterError(format!(
                    "instance {i} names prototype {} (only {np})",
                    inst.proto
                )));
            };
            *c += 1;
        }
        for (c, &r) in per_proto.iter_mut().zip(room) {
            *c = r.max(*c);
        }
        let mut buckets = self.geometry.buckets_cpu.clone();
        let mut seg = 0u64;
        for b in &mut buckets {
            b.capacity = per_proto[b.proto as usize];
            b.segment = seg as u32;
            seg += u64::from(b.capacity);
        }
        if seg > u64::from(u32::MAX) {
            return Err(ScatterError("visible list over 4G entries".into()));
        }
        let template: Vec<u32> = buckets
            .iter()
            .flat_map(|b| [b.index_count, 0, b.first_index, b.base_vertex as u32, 0])
            .collect();
        let dummy = [ScatterInstance::default()];
        let inst_data: &[ScatterInstance] = if instances.is_empty() { &dummy } else { instances };
        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_instances"),
            contents: bytemuck::cast_slice(inst_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bucket_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_buckets"),
            contents: bytemuck::cast_slice(&buckets),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let indirect_template = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_indirect_template"),
            contents: bytemuck::cast_slice(&template),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let view = |frame: &wgpu::Buffer| {
            let indirect = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tessera_scatter_indirect"),
                size: (template.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let visible = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tessera_scatter_visible"),
                size: seg.max(1) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let frame_bind = self.bind_frame(device, frame, &inst_buf, &bucket_buf);
            let cull_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tessera_scatter_cull_bind"),
                layout: &self.cull_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: indirect.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: visible.as_entire_binding() },
                ],
            });
            let draw_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tessera_scatter_draw_bind"),
                layout: &self.draw_layout,
                entries: &[wgpu::BindGroupEntry { binding: 2, resource: visible.as_entire_binding() }],
            });
            View { indirect, cull_bind, draw_bind, frame_bind }
        };
        let views = self.frames.iter().map(view).collect();
        self.set = Some(InstanceSet {
            count: instances.len() as u32,
            instances: inst_buf,
            buckets: bucket_buf,
            indirect_template,
            views,
            bucket_capacity: buckets.iter().map(|b| b.capacity).collect(),
            visible_capacity: seg,
        });
        Ok(())
    }

    /// Overwrites instances from number `first` on, for things that move: no buffer is made.
    /// No prototype may end up with more instances than it was set with or given room for by
    /// [`Self::set_instances_with_room`]: the visible lists have no space for them. A matrix of
    /// zeros hides an instance.
    pub fn move_instances(&self, queue: &wgpu::Queue, first: u32, instances: &[ScatterInstance]) -> Result<(), ScatterError> {
        let count = self.set.as_ref().map_or(0, |s| s.count);
        if u64::from(first).saturating_add(instances.len() as u64) > u64::from(count) {
            return Err(ScatterError(format!("{} instances from {first} on, but only {count} are set", instances.len())));
        }
        let np = self.geometry.protos_cpu.len();
        for (i, inst) in instances.iter().enumerate() {
            if inst.proto as usize >= np {
                return Err(ScatterError(format!(
                    "instance {} names prototype {} (only {np})",
                    u64::from(first) + i as u64,
                    inst.proto
                )));
            }
        }
        if let (Some(set), false) = (&self.set, instances.is_empty()) {
            queue.write_buffer(&set.instances, u64::from(first) * 64, bytemuck::cast_slice(instances));
        }
        Ok(())
    }

    /// Bends a prototype that is already set: new vertices for its level of detail `lod`, as many
    /// as it has, joined by the same triangles. It must stay within the sphere it had, or it may
    /// vanish too early at the edge of a picture.
    pub fn reshape(&self, queue: &wgpu::Queue, proto: u32, lod: u32, vertices: &[ScatterVertex]) -> Result<(), ScatterError> {
        let g = &self.geometry;
        let p = g.protos_cpu.get(proto as usize).filter(|p| lod < p.lod_count).ok_or_else(|| ScatterError(format!("there is no level {lod} of prototype {proto}")))?;
        let k = (p.first_bucket + lod) as usize;
        let from = g.buckets_cpu[k].base_vertex as usize;
        let have = g.buckets_cpu.get(k + 1).map_or(g.vertices, |b| b.base_vertex as usize) - from;
        if vertices.len() != have {
            return Err(ScatterError(format!("prototype {proto} has {have} vertices, not {}", vertices.len())));
        }
        let places: Vec<[f32; 3]> = vertices.iter().map(|v| v.pos).collect();
        let looks: Vec<VertexLook> = vertices.iter().map(VertexLook::from).collect();
        queue.write_buffer(&g.places, (from * std::mem::size_of::<[f32; 3]>()) as u64, bytemuck::cast_slice(&places));
        queue.write_buffer(&g.looks, (from * std::mem::size_of::<VertexLook>()) as u64, bytemuck::cast_slice(&looks));
        Ok(())
    }

    fn bind_frame(
        &self,
        device: &wgpu::Device,
        frame: &wgpu::Buffer,
        instances: &wgpu::Buffer,
        buckets: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let buffers = [frame, instances, &self.geometry.protos, buckets, &self.ground.cells];
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_frame_bind"),
            layout: &self.frame_layout,
            entries: &entries,
        })
    }

    /// Lets the scatter answer what happens to the ground: `responses` says how each prototype
    /// does, in prototype order. Sends the whole map; afterwards [`Self::update_ground`] sends
    /// what is new. The instances stay as they are.
    ///
    /// # Errors
    /// If `responses` is not as long as the prototype list.
    pub fn set_ground(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &GroundMap,
        responses: &[GroundResponse],
    ) -> Result<(), ScatterError> {
        if responses.len() != self.geometry.protos_cpu.len() {
            return Err(ScatterError(format!(
                "{} ground responses for {} prototypes",
                responses.len(),
                self.geometry.protos_cpu.len()
            )));
        }
        for (p, r) in self.geometry.protos_cpu.iter_mut().zip(responses) {
            p.flags = p.flags & 1 | (*r as u32) << 1;
        }
        queue.write_buffer(&self.geometry.protos, 0, bytemuck::cast_slice(&self.geometry.protos_cpu));
        let ([nx, nz], [x, z, cell]) = (map.size(), map.frame());
        self.ground = Ground {
            cells: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tessera_scatter_ground"),
                size: std::mem::size_of_val(map.cells()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            n: [nx as u32, nz as u32],
            frame: [x, z, cell, 0.0],
            seen: 0,
        };
        if let Some(mut set) = self.set.take() {
            for (view, frame) in set.views.iter_mut().zip(&self.frames) {
                view.frame_bind = self.bind_frame(device, frame, &set.instances, &set.buckets);
            }
            self.set = Some(set);
        }
        self.update_ground(queue, map);
        Ok(())
    }

    /// Says how each prototype moves in the wind, in prototype order. Until then nothing moves.
    ///
    /// # Errors
    /// If `sway` is not as long as the prototype list.
    pub fn set_sway(&mut self, queue: &wgpu::Queue, sway: &[Sway]) -> Result<(), ScatterError> {
        if sway.len() != self.geometry.protos_cpu.len() {
            return Err(ScatterError(format!("{} sways for {} prototypes", sway.len(), self.geometry.protos_cpu.len())));
        }
        for (p, s) in self.geometry.protos_cpu.iter_mut().zip(sway) {
            p.sway = [s.bend.max(0.0), s.shake.max(0.0), 0.0, 0.0];
        }
        queue.write_buffer(&self.geometry.protos, 0, bytemuck::cast_slice(&self.geometry.protos_cpu));
        Ok(())
    }

    /// The wind from the next [`Self::encode_cull`] on. Let it [`Wind::advance`] each frame.
    pub fn set_wind(&mut self, wind: Wind) {
        self.wind = wind;
    }

    /// Sends the tiles of the map that changed since the last call, and returns their bytes. The
    /// map must be the one given to [`Self::set_ground`]; one of another size is ignored.
    pub fn update_ground(&mut self, queue: &wgpu::Queue, map: &GroundMap) -> u64 {
        if map.size() != self.ground.n.map(|n| n as usize) {
            return 0;
        }
        let mut sent = 0;
        for tile in map.changed_since(&mut self.ground.seen) {
            for (first, cells) in map.rows(tile) {
                queue.write_buffer(&self.ground.cells, (first * std::mem::size_of::<Cell>()) as u64, bytemuck::cast_slice(cells));
                sent += std::mem::size_of_val(cells) as u64;
                self.ground.frame[3] = self.ground.frame[3].max(ground::moved(cells));
            }
        }
        sent
    }

    /// Writes this frame's camera and light, resets the draw arguments and records the cull
    /// pass. Call before the render pass that uses [`Self::draw`].
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &ScatterCamera,
        light: &ScatterLight,
    ) {
        self.cull(queue, encoder, 0, camera, light, 0.0, None);
    }

    /// [`Self::encode_cull`] for a renderer made by [`Self::with_sun_shadows`]: also picks what
    /// casts shadows, at the detail the camera sees it, and draws the shadow map.
    pub fn encode_cull_with_sun(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &ScatterCamera,
        light: &ScatterLight,
        shadow: &SunShadow,
    ) {
        let Some(map) = &self.sun_map else {
            return self.encode_cull(queue, encoder, camera, light);
        };
        let vp = camera::sun_ortho(shadow, light.sun_dir, map.size);
        let texel = 2.0 * shadow.radius / map.size as f32;
        let look_up = [1.0, 0.0, shadow.softness / (2.0 * shadow.radius), texel * 1.5];
        self.cull(queue, encoder, 0, camera, light, 0.0, Some((vp, look_up)));
        self.encode_cull_view(queue, encoder, SUN_VIEW, &ScatterCamera { view_proj: vp, ..*camera }, 0.0);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tessera_scatter_sun"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &map.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        self.draw_depth(&mut pass, SUN_VIEW);
    }

    /// The sun's shadow map, so that other renderers can add their own casters (with
    /// `LoadOp::Load`, between [`Self::encode_cull_with_sun`] and [`Self::draw`]) or read it,
    /// for example for light shafts.
    #[must_use]
    pub fn sun_map(&self) -> Option<&wgpu::TextureView> {
        self.sun_map.as_ref().map(|m| &m.view)
    }

    /// World to shadow-map clip space, as [`Self::encode_cull_with_sun`] uses it.
    #[must_use]
    pub fn sun_matrix(&self, shadow: &SunShadow, sun_dir: [f32; 3]) -> Option<[[f32; 4]; 4]> {
        self.sun_map.as_ref().map(|m| camera::sun_ortho(shadow, sun_dir, m.size))
    }

    /// Culls for one depth-only view (1..=`depth_views`) and records its cull pass. The frustum
    /// comes from `camera.view_proj`; the level of detail comes from `camera.position` and
    /// `camera.proj_scale`, so give a shadow map the main camera's values there and shadows get
    /// the same detail as what casts them. Each unit of `lod_bias` halves the size a piece is
    /// judged at (coarser meshes, small pieces dropped sooner). A view that does not exist
    /// records nothing.
    pub fn encode_cull_view(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: u32,
        camera: &ScatterCamera,
        lod_bias: f32,
    ) {
        self.cull(queue, encoder, view, camera, &ScatterLight::default(), lod_bias, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: u32,
        camera: &ScatterCamera,
        light: &ScatterLight,
        lod_bias: f32,
        sun: Option<([[f32; 4]; 4], [f32; 4])>,
    ) {
        let Some(set) = &self.set else { return };
        let (Some(frame), Some(view)) = (self.frames.get(view as usize), set.views.get(view as usize)) else {
            return;
        };
        let proj_scale = camera.proj_scale * (-lod_bias).exp2();
        let f = GpuFrame {
            planes: frustum_planes(&camera.view_proj),
            cam_pos_proj_scale: [camera.position[0], camera.position[1], camera.position[2], proj_scale],
            view_proj: camera.view_proj,
            sun_dir: [light.sun_dir[0], light.sun_dir[1], light.sun_dir[2], 0.0],
            sun_color: [light.sun_color[0], light.sun_color[1], light.sun_color[2], light.translucency],
            sky_color: [light.sky_color[0], light.sky_color[1], light.sky_color[2], 0.0],
            ground_color: [light.ground_color[0], light.ground_color[1], light.ground_color[2], 0.0],
            counts: [set.count, self.geometry.buckets_cpu.len() as u32, self.ground.n[0], self.ground.n[1]],
            ground: self.ground.frame,
            wind: [self.wind.velocity[0], self.wind.velocity[1], self.wind.time, self.wind.gusts],
            drift: [self.wind.drift[0], self.wind.drift[1], 0.0, 0.0],
            shadow_vp: sun.map_or([[0.0; 4]; 4], |s| s.0),
            shadow: sun.map_or([0.0; 4], |s| s.1),
        };
        queue.write_buffer(frame, 0, bytemuck::bytes_of(&f));
        encoder.copy_buffer_to_buffer(&set.indirect_template, 0, &view.indirect, 0, view.indirect.size());
        if set.count == 0 {
            return;
        }
        let groups = set.count.div_ceil(WORKGROUP);
        let (gx, gy) = if groups <= 65_535 { (groups, 1) } else { (65_535, groups.div_ceil(65_535)) };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tessera_scatter_cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, &view.frame_bind, &[]);
        pass.set_bind_group(1, &view.cull_bind, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    /// Records the indirect draws into a render pass whose targets match the formats given to
    /// [`Self::new`]. The pass must come after [`Self::encode_cull`] in submission order.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(map) = &self.sun_map {
            pass.set_bind_group(3, &map.bind, &[]);
        }
        self.draw_with(pass, 0, [Some(&self.draw_one_sided), Some(&self.draw_two_sided), self.draw_see_through.as_ref()]);
    }

    /// Records a depth-only view into a pass with one depth attachment and no colour. Call after
    /// [`Self::encode_cull_view`] for the same view.
    pub fn draw_depth(&self, pass: &mut wgpu::RenderPass<'_>, view: u32) {
        self.draw_with(pass, view, [Some(&self.depth_one_sided), Some(&self.depth_two_sided), None]);
    }

    /// Works out on the CPU which (prototype, LOD) buckets `camera` leaves empty and makes no draw
    /// calls for them in `view` until the next call. Drawing thousands of prototypes for many
    /// shadow views is mostly empty draws, which cost a software GPU a lot. Pass the instances as
    /// they are on the GPU, and the camera and LOD bias of this view's cull; pieces that sway or
    /// answer to the ground are always drawn.
    pub fn skip_unused(&mut self, view: u32, instances: &[ScatterInstance], camera: &ScatterCamera, lod_bias: f32) {
        let planes = frustum_planes(&camera.view_proj);
        let scale = camera.proj_scale * (-lod_bias).exp2();
        let mut empty = vec![true; self.geometry.buckets_cpu.len()];
        for i in instances {
            let Some(p) = self.geometry.protos_cpu.get(i.proto as usize) else { continue };
            if !i.m.iter().flatten().all(|x| x.is_finite()) {
                continue;
            }
            let (first, n) = (p.first_bucket as usize, p.lod_count as usize);
            let col = |j: usize| i.m[0][j] * i.m[0][j] + i.m[1][j] * i.m[1][j] + i.m[2][j] * i.m[2][j];
            let s = col(0).max(col(1)).max(col(2)).sqrt();
            if !(s > 0.0 && s.is_finite()) {
                continue;
            }
            if p.sway[0] > 0.0 || p.sway[1] > 0.0 || p.flags >> 1 != 0 {
                empty[first..first + n].fill(false);
                continue;
            }
            let c0 = p.center_radius;
            let c = [0, 1, 2].map(|r| i.m[r][0] * c0[0] + i.m[r][1] * c0[1] + i.m[r][2] * c0[2] + i.m[r][3]);
            let r = c0[3] * s * 1.001 + 1e-3;
            if !c.iter().all(|x| x.is_finite()) || !r.is_finite() {
                continue;
            }
            if planes.iter().any(|p| p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < -r) {
                continue;
            }
            let d = [0, 1, 2].map(|k| c[k] - camera.position[k]);
            let px = 2.0 * r * scale / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
            // a little room on both sides for rounding on the GPU
            for want in [px * 0.99, px * 1.01] {
                if let Some(l) = (0..n).find(|&l| want >= self.geometry.buckets_cpu[first + l].min_px) {
                    empty[first + l] = false;
                }
            }
        }
        let view = view as usize;
        if self.unused.len() <= view {
            self.unused.resize(view + 1, Vec::new());
        }
        self.unused[view] = empty;
    }

    fn draw_with(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: u32,
        // for one-sided, two-sided and see-through shapes, in this order
        pipelines: [Option<&wgpu::RenderPipeline>; 3],
    ) {
        let Some(set) = &self.set else { return };
        let skip = self.unused.get(view as usize);
        let Some(view) = set.views.get(view as usize) else { return };
        pass.set_bind_group(0, &view.frame_bind, &[]);
        pass.set_bind_group(1, &view.draw_bind, &[]);
        pass.set_vertex_buffer(0, self.geometry.places.slice(..));
        pass.set_vertex_buffer(1, self.geometry.looks.slice(..));
        pass.set_vertex_buffer(2, self.geometry.parts.slice(..));
        pass.set_index_buffer(self.geometry.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (kind, pipeline) in pipelines.into_iter().enumerate() {
            let Some(pipeline) = pipeline else { continue };
            pass.set_pipeline(pipeline);
            for (b, &cap) in set.bucket_capacity.iter().enumerate() {
                let of = if self.geometry.see_through[b] { 2 } else { usize::from(self.geometry.two_sided[b]) };
                if cap == 0 || of != kind || skip.is_some_and(|s| s.get(b) == Some(&true)) {
                    continue;
                }
                pass.set_bind_group(2, &self.draw_params_bind, &[b as u32 * self.geometry.draw_params_stride]);
                pass.draw_indexed_indirect(&view.indirect, b as u64 * INDIRECT_WORDS * 4);
            }
        }
    }

    /// Reads back how many instances each (prototype, LOD) bucket drew in the last submitted
    /// frame, as `[prototype][lod]`. Blocks; for tests and tools.
    pub fn read_lod_counts(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Vec<u32>> {
        self.read_view_lod_counts(device, queue, 0)
    }

    /// [`Self::read_lod_counts`] of any view; empty if there is no such view.
    pub fn read_view_lod_counts(&self, device: &wgpu::Device, queue: &wgpu::Queue, view: u32) -> Vec<Vec<u32>> {
        let Some(view) = self.set.as_ref().and_then(|s| s.views.get(view as usize)) else {
            return Vec::new();
        };
        let size = view.indirect.size();
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_scatter_readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&view.indirect, 0, &rb, 0, size);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(view) = slice.get_mapped_range() else { return Vec::new() };
        let words: Vec<u32> = bytemuck::cast_slice(&view).to_vec();
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); self.geometry.protos_cpu.len()];
        for (b, bk) in self.geometry.buckets_cpu.iter().enumerate() {
            out[bk.proto as usize].push(words[b * INDIRECT_WORDS as usize + 1]);
        }
        out
    }

    /// Sizes of the uploaded prototypes and instance set.
    #[must_use]
    pub fn stats(&self) -> ScatterStats {
        ScatterStats {
            prototypes: self.geometry.protos_cpu.len(),
            buckets: self.geometry.buckets_cpu.len(),
            instances: self.set.as_ref().map_or(0, |s| s.count as usize),
            vertex_bytes: self.geometry.vertex_bytes,
            index_bytes: self.geometry.index_bytes,
            instance_bytes: self.set.as_ref().map_or(0, |s| s.instances.size()),
            visible_capacity: self.set.as_ref().map_or(0, |s| s.visible_capacity),
        }
    }
}
