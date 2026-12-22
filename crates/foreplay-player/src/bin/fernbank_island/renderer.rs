// SPDX-License-Identifier: MPL-2.0
//! Photorealistic math-first `wgpu 30.0.2` renderer & Fernbank HUD overlay.
//!
//! Render passes per frame:
//! 0. Directional Shadow Map (`vs_shadow_solid` / `vs_shadow_dynamic`) — 2048×2048 `Depth32Float`.
//! 1. Sky Dome (`vs_sky` / `fs_sky`) — Rayleigh/Mie sky, animated FBM clouds, underwater gradient.
//! 2. Static Solid World (`vs_solid` / `fs_solid`) — multi-scale PBR, 3×3 PCF shadows, caustics.
//! 3. Instanced Dynamic Props (`vs_dynamic` / `fs_dynamic`) — batched per-slot instanced solid draws.
//! 4. Instanced Wind-Sway & Hero-Parting Grass (`vs_grass` / `fs_grass`) — 1 single instanced draw.
//! 5. Translucent Water, Waterfall, Barrel Wave & Glass Tunnel (`vs_translucent` / `fs_translucent`).
//! 6. Optional Fernbank `egui` HUD overlay (windowed mode only).
//! 7. Optional Surf Cove wet-lens post pass (`shore_lens.wgsl`, `vs_lens` / `fs_lens`):
//!    only encoded when `lens_wetness` > 0. The world is rendered into an
//!    intermediate color texture and post-processed into the original target
//!    (offscreen capture texture, or the window surface before the HUD).
//!    At the default wetness of 0.0 the intermediate texture and the pass are
//!    skipped, so existing captures are byte-identical.

#![forbid(unsafe_code)]

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::types::{
    CameraFrame, DynamicInstance, HudSnapshot, ISLAND_RADIUS_M, IslandVertex, PlayMode,
    TUNNEL_RING_RADIUS_M, TranslucentVertex, WeatherPreset,
};

// The lens film state lives in its own file next to this one. A `#[path]`
// declaration keeps the module owned by the renderer without touching the
// shared crate-root module list; Study can use
// `renderer::shore_lens::{LensFilm, LensState}` if it wants the drain model.
#[path = "shore_lens.rs"]
#[allow(dead_code)] // Study-facing drain API, also covered by unit tests.
pub(crate) mod shore_lens;

#[path = "shore_foam_lace.rs"]
mod shore_foam_lace;

use self::shore_lens::LensState;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_MAP_SIZE: u32 = 2048;
/// Half width of the Surf Cove shadow window, metres.
const SHORE_SHADOW_HALF_M: f32 = 30.0;
const HEADLESS_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const INITIAL_INSTANCE_CAPACITY: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],  // xyz = eye, w = time_s
    sun_dir: [f32; 4],     // xyz = sun dir, w = weather_storm_factor
    sun_color: [f32; 4],   // rgb = sun color, w = intensity
    sky_zenith: [f32; 4],  // rgb = zenith
    sky_horizon: [f32; 4], // rgb = horizon, w = depth-aware shore optics
    flags: [f32; 4],       // x = underwater, y = inside_tunnel, z = inside_bunker, w = aspect
    hero_pos: [f32; 4],    // xyz = hero/camera focus, w = shadow_texel_size
    hearth_light: [f32; 4],
}

/// Uniforms for the Surf Cove wet-lens post pass: `[time_s, wetness, aspect, seed]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LensUniforms {
    time_s: f32,
    wetness: f32,
    aspect: f32,
    seed: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GrassTuftVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    height_t: f32,
    blade_id: f32,
}

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
}

struct DynamicGpuMesh {
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_capacity: usize,
    index_count: u32,
}

struct HudOverlay {
    ctx: egui::Context,
    renderer: egui_wgpu::Renderer,
}

struct ShoreOptics {
    _color: wgpu::Texture,
    color: wgpu::TextureView,
    inputs: wgpu::BindGroup,
}

/// Baked Swash-style foam lace (see `shore_foam_lace`), made once.
struct ShoreLace {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Foam pattern coordinates of the fine swash band (see `shore_drift`).
struct ShoreDriftGpu {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    params: wgpu::Buffer,
}

/// Intermediate world-color target sampled by the lens post pass. Only created
/// while `LensState::is_active()`; released on resize and recreated lazily.
struct LensSource {
    width: u32,
    height: u32,
    _color: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// Complete `wgpu` renderer for Fernbank Island (headless PNG capture + windowed interactive play).
pub struct IslandRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    pixels_per_point: f32,
    shore_light: bool,
    shore_hearth: [f32; 4],
    shore_weather: [f32; 2],

    // Render pipelines
    shadow_solid_pipeline: wgpu::RenderPipeline,
    shadow_dynamic_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    solid_pipeline: wgpu::RenderPipeline,
    dynamic_pipeline: wgpu::RenderPipeline,
    grass_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    shore_translucent_pipeline: wgpu::RenderPipeline,
    shore_copy_pipeline: wgpu::RenderPipeline,
    shore_input_layout: wgpu::BindGroupLayout,
    shore_optics: Option<ShoreOptics>,
    shore_lace: Option<ShoreLace>,
    shore_drift: Option<ShoreDriftGpu>,

    // Surf Cove wet-lens post pass (dry by default: pass and intermediate skipped)
    lens_pipeline: wgpu::RenderPipeline,
    lens_layout: wgpu::BindGroupLayout,
    lens_uniform_buf: wgpu::Buffer,
    lens_state: LensState,
    lens_source: Option<LensSource>,

    // Frame uniforms & 2048×2048 directional shadow map
    frame_buf: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_bind_group: wgpu::BindGroup,

    // Depth attachment
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    // Static world geometry
    static_solid: Option<GpuMesh>,
    static_trans: Option<GpuMesh>,

    // Instanced wind-sway & hero-parting grass
    grass_tuft: GpuMesh,
    grass_instance_buf: Option<wgpu::Buffer>,
    grass_instance_count: u32,
    grass_instance_capacity: usize,

    // Prop meshes indexed by slot
    prop_meshes: Vec<Option<GpuMesh>>,

    // Live animated curling barrel surf wave
    dynamic_barrel: Option<DynamicGpuMesh>,

    // Batched per-frame dynamic instances
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    instance_staging: Vec<DynamicInstance>,
    instance_batches: Vec<(usize, u32, u32)>,

    // Windowed-only Fernbank HUD
    hud: Option<HudOverlay>,

    // Headless benchmark only: GPU timestamps around each pass
    pass_timer: Option<PassTimer>,
}

/// The passes the benchmark times, in encoding order. The lens is last because
/// it only runs while the camera is wet.
pub(super) const TIMED_PASSES: [&str; 4] = ["shadow", "opaque", "water", "lens"];

struct PassTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period_ns: f32,
}

impl PassTimer {
    fn writes(&self, pass: u32) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: Some(pass * 2 + 1),
        }
    }
}

/// GPU cost of one benchmark frame in milliseconds.
pub(super) struct FrameCost {
    /// CPU time to fill the uniforms, encode and submit.
    pub encode: f64,
    /// Submit to GPU idle, measured on the CPU clock.
    pub wait: f64,
    /// First pass start to last pass end; `None` without timestamp support.
    pub gpu: Option<f64>,
    /// Per [`TIMED_PASSES`]; `None` for a pass that did not run.
    pub passes: [Option<f64>; 4],
}

impl fmt::Debug for IslandRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IslandRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("color_format", &self.color_format)
            .field("windowed", &self.surface.is_some())
            .field("prop_slots", &self.prop_meshes.len())
            .finish()
    }
}

impl IslandRenderer {
    pub(super) fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Sets the Surf Cove camera-lens wetness, clamped to `0.0..=1.0`
    /// (non-finite values mean dry). The default is `0.0`: the lens
    /// intermediate and post pass are then skipped and the frame is
    /// bit-identical to the dry render. Call this from Study after a surf
    /// splash / backwash; see [`shore_lens::LensFilm`] for an optional drain.
    pub fn set_lens_wetness(&mut self, wetness: f32) {
        self.lens_state.set_wetness(wetness);
    }

    /// Current Surf Cove lens wetness as last set through
    /// [`Self::set_lens_wetness`] (always in `0.0..=1.0`).
    pub fn lens_wetness(&self) -> f32 {
        self.lens_state.wetness()
    }

    /// Deterministic phase offset for the procedural film / droplet fields;
    /// useful when a Study capture wants a different (reproducible) pattern.
    /// Default `0.0`. Does not activate the pass by itself.
    pub fn set_lens_seed(&mut self, seed: f32) {
        self.lens_state.set_seed(seed);
    }

    /// Creates an offscreen headless GPU renderer for `--capture <DIR>` PNG rendering.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to acquire headless GPU adapter: {e:?}"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Fernbank Island Headless Device"),
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to create headless GPU device: {e}"))?;

        Ok(Self::from_device(
            device,
            queue,
            adapter.get_info(),
            None,
            None,
            HEADLESS_COLOR_FORMAT,
            width,
            height,
            1.0,
            false,
        ))
    }

    /// Creates an interactive windowed GPU renderer with the Fernbank `egui` HUD overlay.
    pub fn new_windowed(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        let pixels_per_point = (window.scale_factor() as f32).clamp(0.5, 4.0);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| format!("Failed to create wgpu surface: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to acquire windowed GPU adapter: {e:?}"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Fernbank Island Windowed Device"),
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to create windowed GPU device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "Surface reported no supported texture formats".to_string())?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);

        Ok(Self::from_device(
            device,
            queue,
            adapter.get_info(),
            Some(surface),
            Some(config),
            format,
            width,
            height,
            pixels_per_point,
            true,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_info: wgpu::AdapterInfo,
        surface: Option<wgpu::Surface<'static>>,
        surface_config: Option<wgpu::SurfaceConfiguration>,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        pixels_per_point: f32,
        enable_hud: bool,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fernbank_island_shaders_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders.wgsl"),
                    "\n",
                    include_str!("shore_optics.wgsl"),
                    "\n",
                    include_str!("shore_hearth.wgsl"),
                )
                .into(),
            ),
        });

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fernbank_frame_uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fernbank_frame_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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

        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fernbank_frame_bg"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        // 2048×2048 Depth32Float Directional Shadow Map + Linear Comparison Sampler
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fernbank_shadow_map_tex"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fernbank_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fernbank_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fernbank_shadow_bg"),
            layout: &shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fernbank_shadow_pipeline_layout"),
                bind_group_layouts: &[Some(&frame_bgl)],
                immediate_size: 0,
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fernbank_pipeline_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&shadow_bgl)],
            immediate_size: 0,
        });

        // Vertex layouts matching types.rs exactly
        let solid_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Uint32,
            2 => Float32x3,
            3 => Float32,
            4 => Float32x2,
            5 => Float32,
            6 => Uint32,
            7 => Float32,
        ];
        let solid_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<IslandVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &solid_attrs,
        };

        let instance_attrs = wgpu::vertex_attr_array![
            8 => Float32x4,
            9 => Float32x4,
            10 => Float32x4,
            11 => Float32x4,
            12 => Float32x4,
            13 => Uint32,
        ];
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<DynamicInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &instance_attrs,
        };

        let trans_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Uint32,
            2 => Float32x3,
            3 => Float32,
            4 => Float32x2,
        ];
        let trans_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TranslucentVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &trans_attrs,
        };

        let grass_vert_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32,
            3 => Float32,
        ];
        let grass_vert_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GrassTuftVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &grass_vert_attrs,
        };

        // Matches pcg_flora::GrassInstance (#[repr(C)]: root_pos [f32;3], scale, yaw_rad, tint_seed, slope_x, slope_z)
        let grass_inst_attrs = wgpu::vertex_attr_array![
            4 => Float32x4,
            5 => Float32x4,
        ];
        let grass_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<super::pcg_flora::GrassInstance>()
                as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &grass_inst_attrs,
        };

        // 0a. Depth-only shadow pass pipeline for static world geometry
        let shadow_bias = wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 1.5,
            clamp: 0.0,
        };
        let shadow_solid_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("fernbank_shadow_solid_pipeline"),
                layout: Some(&shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_solid"),
                    buffers: &[Some(solid_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: shadow_bias,
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // 0b. Depth-only shadow pass pipeline for instanced dynamic props
        let shadow_dynamic_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("fernbank_shadow_dynamic_pipeline"),
                layout: Some(&shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_dynamic"),
                    buffers: &[Some(solid_layout.clone()), Some(instance_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: shadow_bias,
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // 1. Sky dome pipeline (no depth write)
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_sky_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(color_format.into())],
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

        // 2. Static solid PBR pipeline
        let solid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_solid_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_solid"),
                buffers: &[Some(solid_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_solid"),
                targets: &[Some(color_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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

        // 3. Instanced dynamic solid PBR pipeline
        let dynamic_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_dynamic_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_dynamic"),
                buffers: &[Some(solid_layout), Some(instance_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_dynamic"),
                targets: &[Some(color_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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

        // 3.5. Instanced wind-sway & hero-parting grass pipeline
        let grass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_grass_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_grass"),
                buffers: &[Some(grass_vert_layout), Some(grass_inst_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_grass"),
                targets: &[Some(color_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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

        // 4. Translucent water / waterfall / barrel / glass tunnel pipeline
        let translucent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_translucent_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_translucent"),
                buffers: &[Some(trans_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_translucent"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let texture_binding = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let shore_input_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shore opaque color and depth"),
                entries: &[
                    texture_binding(0, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_binding(1, wgpu::TextureSampleType::Depth),
                    texture_binding(2, wgpu::TextureSampleType::Float { filterable: true }),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let shore_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shore optics layout"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&shadow_bgl),
                Some(&shore_input_layout),
            ],
            immediate_size: 0,
        });
        let shore_translucent_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shore depth-aware translucency"),
                layout: Some(&shore_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_translucent"),
                    buffers: &[Some(trans_layout)],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_shore_translucent"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let shore_copy_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shore opaque color composite"),
            layout: Some(&shore_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_shore_opaque"),
                targets: &[Some(color_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // Surf Cove wet-lens post pass: full-screen triangle, one sampled
        // scene texture (texel loads, so no sampler/filterable requirement) and
        // a 16-byte uniform [time_s, wetness, aspect, seed]. The pipeline is
        // cheap to build, but is only *encoded* when lens wetness > 0.
        let lens_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fernbank_shore_lens_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<LensUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let lens_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fernbank_shore_lens_uniforms"),
            size: std::mem::size_of::<LensUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lens_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fernbank_shore_lens_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shore_lens.wgsl").into()),
        });
        let lens_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fernbank_shore_lens_pipeline_layout"),
            bind_group_layouts: &[Some(&lens_layout)],
            immediate_size: 0,
        });
        let lens_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fernbank_shore_lens_post_pipeline"),
            layout: Some(&lens_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &lens_shader,
                entry_point: Some("vs_lens"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &lens_shader,
                entry_point: Some("fs_lens"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let (depth_tex, depth_view) = create_depth_target(&device, width, height);
        let grass_tuft = build_grass_tuft_mesh(&device);

        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fernbank_dynamic_instances"),
            size: (INITIAL_INSTANCE_CAPACITY * std::mem::size_of::<DynamicInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hud = if enable_hud {
            Some(HudOverlay {
                ctx: egui::Context::default(),
                renderer: egui_wgpu::Renderer::new(&device, color_format, Default::default()),
            })
        } else {
            None
        };

        Self {
            device,
            queue,
            adapter_info,
            surface,
            surface_config,
            color_format,
            width,
            height,
            pixels_per_point,
            shadow_solid_pipeline,
            shadow_dynamic_pipeline,
            sky_pipeline,
            solid_pipeline,
            dynamic_pipeline,
            grass_pipeline,
            translucent_pipeline,
            shore_translucent_pipeline,
            shore_copy_pipeline,
            shore_input_layout,
            shore_optics: None,
            shore_lace: None,
            shore_drift: None,
            lens_pipeline,
            lens_layout,
            lens_uniform_buf,
            lens_state: LensState::dry(),
            lens_source: None,
            frame_buf,
            frame_bind_group,
            _shadow_tex: shadow_tex,
            shadow_view,
            shadow_bind_group,
            _depth_tex: depth_tex,
            depth_view,
            static_solid: None,
            static_trans: None,
            grass_tuft,
            grass_instance_buf: None,
            grass_instance_count: 0,
            grass_instance_capacity: 0,
            prop_meshes: Vec::new(),
            dynamic_barrel: None,
            instance_buf,
            instance_capacity: INITIAL_INSTANCE_CAPACITY,
            instance_staging: Vec::with_capacity(INITIAL_INSTANCE_CAPACITY),
            instance_batches: Vec::with_capacity(32),
            hud,
            pass_timer: None,
            shore_light: false,
            shore_hearth: [0.0; 4],
            shore_weather: [0.0; 2],
        }
    }

    /// Uploads the static island solid mesh and static translucent mesh (ocean, river, waterfall, glass tunnel).
    pub fn upload_static_world(
        &mut self,
        solid_verts: &[IslandVertex],
        solid_idx: &[u32],
        trans_verts: &[TranslucentVertex],
        trans_idx: &[u32],
    ) {
        self.static_solid = upload_mesh(
            &self.device,
            "fernbank_static_solid",
            solid_verts,
            solid_idx,
        );
        self.static_trans = upload_mesh(
            &self.device,
            "fernbank_static_trans",
            trans_verts,
            trans_idx,
        );
    }

    /// Updates the attributes of an existing solid mesh without replacing its topology.
    pub(super) fn update_solid_vertices(&self, first: usize, vertices: &[IslandVertex]) {
        if let Some(mesh) = &self.static_solid {
            let offset = (first * size_of::<IslandVertex>()) as u64;
            let bytes = bytemuck::cast_slice(vertices);
            if !bytes.is_empty() && offset + bytes.len() as u64 <= mesh.vertex_buf.size() {
                self.queue.write_buffer(&mesh.vertex_buf, offset, bytes);
            }
        }
    }

    pub(super) fn use_shore_light(&mut self) {
        if !self.shore_light {
            self.grass_tuft = build_shore_tuft_mesh(&self.device);
        }
        self.shore_light = true;
        if self.shore_optics.is_none() {
            self.create_shore_inputs();
        }
    }

    pub(super) fn set_shore_hearth(&mut self, position: Vec3, intensity: f32) {
        self.shore_hearth = [position.x, position.y, position.z, intensity];
    }

    pub(super) fn set_shore_weather(&mut self, rain: f32, flash: f32) {
        self.shore_weather = [rain.clamp(0.0, 1.0), flash.clamp(0.0, 1.0)];
    }

    fn shore_lace(&mut self) -> &ShoreLace {
        if self.shore_lace.is_none() {
            let size = shore_foam_lace::LACE_SIZE;
            let mips = shore_foam_lace::encode_mips(&shore_foam_lace::bake_lace(size), size);
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shore foam lace"),
                size: wgpu::Extent3d {
                    width: size as u32,
                    height: size as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (level, data) in mips.iter().enumerate() {
                let edge = (size >> level).max(1) as u32;
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(edge),
                        rows_per_image: Some(edge),
                    },
                    wgpu::Extent3d {
                        width: edge,
                        height: edge,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let view = texture.create_view(&Default::default());
            let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("shore foam lace"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 8,
                ..Default::default()
            });
            self.shore_lace = Some(ShoreLace {
                _texture: texture,
                view,
                sampler,
            });
        }
        self.shore_lace.as_ref().expect("shore lace baked")
    }

    fn ensure_shore_drift(&mut self, width: u32, height: u32) {
        if self
            .shore_drift
            .as_ref()
            .is_some_and(|drift| drift.width == width && drift.height == height)
        {
            return;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shore foam drift"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shore foam drift params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.shore_drift = Some(ShoreDriftGpu {
            width,
            height,
            texture,
            view,
            params,
        });
    }

    /// Upload the foam drift of the fine band. `None` leaves the foam pattern
    /// at rest (coarse-only comparison sheet).
    pub(super) fn set_shore_drift(
        &mut self,
        drift: Option<&super::shore_drift::ShoreDrift>,
        world_offset: [f32; 2],
        dt: f32,
    ) {
        let (width, height) =
            drift.map_or((1, 1), |drift| (drift.width as u32, drift.height as u32));
        let resized = self
            .shore_drift
            .as_ref()
            .is_none_or(|gpu| gpu.width != width || gpu.height != height);
        self.ensure_shore_drift(width, height);
        if resized && self.shore_optics.is_some() {
            // The bind group holds the old texture.
            self.create_shore_inputs();
        }
        let gpu = self.shore_drift.as_ref().expect("shore drift texture");
        let rest = [[0.0_f32; 4]];
        let (cells, params) = match drift {
            Some(drift) => {
                let origin = drift.origin();
                (
                    drift.cells(),
                    [
                        origin[0] + world_offset[0],
                        origin[1] + world_offset[1],
                        1.0 / drift.cell_size(),
                        drift.weight_b(dt),
                    ],
                )
            }
            None => (&rest[..], [0.0, 0.0, 1.0, 0.0]),
        };
        self.queue
            .write_buffer(&gpu.params, 0, bytemuck::cast_slice(&params));
        self.queue.write_texture(
            gpu.texture.as_image_copy(),
            bytemuck::cast_slice(cells),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 16),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    fn create_shore_inputs(&mut self) {
        self.shore_lace();
        if self.shore_drift.is_none() {
            self.ensure_shore_drift(1, 1);
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shore opaque color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color = texture.create_view(&Default::default());
        let lace = self.shore_lace.as_ref().expect("shore lace baked");
        let drift = self.shore_drift.as_ref().expect("shore drift texture");
        let inputs = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shore opaque inputs"),
            layout: &self.shore_input_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&lace.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&lace.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&drift.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: drift.params.as_entire_binding(),
                },
            ],
        });
        self.shore_optics = Some(ShoreOptics {
            _color: texture,
            color,
            inputs,
        });
    }

    /// Uploads a reusable instanced prop mesh into `slot` (cars, boats, NPCs, spiders, sharks, surfboards).
    pub fn upload_prop_mesh(&mut self, slot: usize, verts: &[IslandVertex], idx: &[u32]) {
        if slot >= self.prop_meshes.len() {
            self.prop_meshes.resize_with(slot + 1, || None);
        }
        let label = format!("fernbank_prop_slot_{slot}");
        self.prop_meshes[slot] = upload_mesh(&self.device, &label, verts, idx);
    }

    /// Uploads all instanced wind-sway grass tufts for single-draw-call meadow rendering.
    pub fn upload_grass_instances(&mut self, instances: &[super::pcg_flora::GrassInstance]) {
        if instances.is_empty() {
            self.grass_instance_count = 0;
            return;
        }
        if instances.len() > self.grass_instance_capacity || self.grass_instance_buf.is_none() {
            let cap = instances.len().next_power_of_two().max(1024);
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fernbank_grass_instances"),
                size: (cap * std::mem::size_of::<super::pcg_flora::GrassInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.grass_instance_buf = Some(buf);
            self.grass_instance_capacity = cap;
        }
        if let Some(buf) = &self.grass_instance_buf {
            self.queue
                .write_buffer(buf, 0, bytemuck::cast_slice(instances));
            self.grass_instance_count = instances.len() as u32;
        }
    }

    pub(super) fn patch_grass_instances(
        &mut self,
        instances: &[super::pcg_flora::GrassInstance],
        dirty: &[std::ops::Range<usize>],
    ) -> usize {
        if instances.len() > self.grass_instance_capacity || self.grass_instance_buf.is_none() {
            self.upload_grass_instances(instances);
            return std::mem::size_of_val(instances);
        }
        let mut bytes_written = 0;
        if let Some(buffer) = &self.grass_instance_buf {
            for range in dirty {
                let bytes = bytemuck::cast_slice(&instances[range.clone()]);
                let offset = range.start * size_of::<super::pcg_flora::GrassInstance>();
                self.queue.write_buffer(buffer, offset as u64, bytes);
                bytes_written += bytes.len();
            }
        }
        self.grass_instance_count = instances.len() as u32;
        bytes_written
    }

    /// Updates the live curling SupraSurfer barrel wave geometry in-place every frame.
    pub fn update_dynamic_barrel(&mut self, verts: &[TranslucentVertex], idx: &[u32]) {
        if verts.is_empty() || idx.is_empty() {
            if let Some(b) = &mut self.dynamic_barrel {
                b.index_count = 0;
            }
            return;
        }

        let needs_realloc = match &self.dynamic_barrel {
            Some(b) => verts.len() > b.vertex_capacity || idx.len() > b.index_capacity,
            None => true,
        };

        if needs_realloc {
            let v_cap = verts.len().next_power_of_two().max(256);
            let i_cap = idx.len().next_power_of_two().max(512);
            let vertex_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fernbank_dynamic_barrel_vb"),
                size: (v_cap * std::mem::size_of::<TranslucentVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fernbank_dynamic_barrel_ib"),
                size: (i_cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.dynamic_barrel = Some(DynamicGpuMesh {
                vertex_buf,
                vertex_capacity: v_cap,
                index_buf,
                index_capacity: i_cap,
                index_count: idx.len() as u32,
            });
        }

        if let Some(b) = &mut self.dynamic_barrel {
            self.queue
                .write_buffer(&b.vertex_buf, 0, bytemuck::cast_slice(verts));
            self.queue
                .write_buffer(&b.index_buf, 0, bytemuck::cast_slice(idx));
            b.index_count = idx.len() as u32;
        }
    }

    /// Resizes the swapchain (if windowed) and depth buffer.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;

        if let (Some(surface), Some(cfg)) = (&self.surface, &mut self.surface_config) {
            cfg.width = width;
            cfg.height = height;
            surface.configure(&self.device, cfg);
        }

        let (depth_tex, depth_view) = create_depth_target(&self.device, width, height);
        self._depth_tex = depth_tex;
        self.depth_view = depth_view;
        // The lens intermediate is sized to the old extent; recreate it lazily.
        self.lens_source = None;
        if self.shore_optics.is_some() {
            self.create_shore_inputs();
        }
    }

    /// Renders a live frame to the window surface (with optional Fernbank `egui` HUD).
    pub fn render_frame(
        &mut self,
        camera: &CameraFrame,
        weather: WeatherPreset,
        time_s: f32,
        instances: &[(usize, DynamicInstance)],
        hud: Option<&HudSnapshot>,
    ) -> Result<(), String> {
        let surface = match &self.surface {
            Some(s) => s,
            None => return Err("render_frame called on a headless IslandRenderer".to_string()),
        };

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                if let Some(cfg) = &self.surface_config {
                    surface.configure(&self.device, cfg);
                }
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            other => {
                return Err(format!("Surface acquisition failed: {other:?}"));
            }
        };

        let target_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.prepare_frame_buffers(camera, weather, time_s, instances);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fernbank_window_encoder"),
            });

        if self.lens_state.is_active() {
            self.ensure_lens_source();
            // World → intermediate, wet-lens post pass → surface, HUD after.
            let source = self
                .lens_source
                .as_ref()
                .expect("lens source is created before use");
            self.encode_world_pass(&mut encoder, &source.view);
            self.encode_lens_pass(&mut encoder, &source.bind_group, &target_view);
        } else {
            self.encode_world_pass(&mut encoder, &target_view);
        }

        let mut extra_cmds = Vec::new();
        let mut textures_to_free = Vec::new();
        if let (Some(snapshot), Some(hud_overlay)) = (hud, &mut self.hud) {
            let scale = self.pixels_per_point;
            let logical_size = egui::vec2(self.width as f32 / scale, self.height as f32 / scale);
            let mut raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, logical_size)),
                ..Default::default()
            };
            if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
                vp.native_pixels_per_point = Some(scale);
            }

            let mut full_out = hud_overlay.ctx.run_ui(raw, |ui| {
                paint_fernbank_hud(ui, snapshot);
            });

            for (id, changes) in &full_out.textures_delta.set {
                for change in changes {
                    hud_overlay
                        .renderer
                        .update_texture(&self.device, &self.queue, *id, change);
                }
            }

            let desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.width, self.height],
                pixels_per_point: full_out.pixels_per_point,
            };
            let jobs = hud_overlay
                .ctx
                .tessellate(full_out.shapes, full_out.pixels_per_point);
            extra_cmds = hud_overlay.renderer.update_buffers(
                &self.device,
                &self.queue,
                &mut encoder,
                &jobs,
                &desc,
            );

            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fernbank_hud_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                hud_overlay
                    .renderer
                    .render(&mut pass.forget_lifetime(), &jobs, &desc);
            }

            textures_to_free.extend(full_out.textures_delta.free.iter().copied());
            full_out.textures_delta.clear();
        }

        self.queue
            .submit(extra_cmds.into_iter().chain([encoder.finish()]));
        self.queue.present(frame);

        if let Some(hud_overlay) = &mut self.hud {
            for id in &textures_to_free {
                hud_overlay.renderer.free_texture(id);
            }
        }

        Ok(())
    }

    /// Renders a clean full-resolution frame offscreen and saves it as a PNG at `path`.
    pub fn render_to_png(
        &mut self,
        path: &Path,
        camera: &CameraFrame,
        weather: WeatherPreset,
        time_s: f32,
        instances: &[(usize, DynamicInstance)],
    ) -> Result<(), String> {
        let width = self.width;
        let height = self.height;

        let offscreen = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fernbank_capture_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let offscreen_view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

        self.prepare_frame_buffers(camera, weather, time_s, instances);
        let lens_active = self.lens_state.is_active();
        if lens_active {
            self.ensure_lens_source();
        }

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fernbank_capture_readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fernbank_capture_encoder"),
            });
        if lens_active {
            // World → intermediate color, then the wet-lens post pass → the
            // original offscreen texture that is copied to the PNG readback.
            // At wetness 0 both the intermediate and the pass are skipped, so
            // the capture path stays identical to the dry renderer.
            let source = self
                .lens_source
                .as_ref()
                .expect("lens source is created before use");
            self.encode_world_pass(&mut encoder, &source.view);
            self.encode_lens_pass(&mut encoder, &source.bind_group, &offscreen_view);
        } else {
            self.encode_world_pass(&mut encoder, &offscreen_view);
        }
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
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed during PNG capture: {e}"))?;
        rx.recv()
            .map_err(|e| format!("GPU readback channel error: {e}"))?
            .map_err(|e| format!("GPU readback map failed: {e:?}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Failed to read mapped PNG buffer: {e:?}"))?;
        let is_bgra = matches!(
            self.color_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            let row_slice = &mapped[start..end];
            if is_bgra {
                for px in row_slice.chunks_exact(4) {
                    pixels.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            } else {
                pixels.extend_from_slice(row_slice);
            }
        }
        drop(mapped);
        readback.unmap();

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
            }
        }

        let img = image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "Failed to construct RgbaImage from GPU readback".to_string())?;
        img.save(path)
            .map_err(|e| format!("Failed to save PNG to {}: {e}", path.display()))?;
        Ok(())
    }

    /// Starts GPU pass timing. Returns `false` when the adapter has no
    /// timestamp queries; frames are then timed on the CPU clock alone.
    pub(super) fn enable_pass_timing(&mut self) -> bool {
        if !self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return false;
        }
        let count = TIMED_PASSES.len() as u32 * 2;
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(count) * 8,
                usage,
                mapped_at_creation: false,
            })
        };
        self.pass_timer = Some(PassTimer {
            queries: self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("fernbank_pass_timer"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolve: buffer(
                "fernbank_pass_timer_resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback: buffer(
                "fernbank_pass_timer_readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            period_ns: self.queue.get_timestamp_period(),
        });
        true
    }

    /// Color target for [`Self::render_timed`], made once per benchmark.
    pub(super) fn benchmark_target(&self) -> wgpu::TextureView {
        self.device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("fernbank_benchmark_target"),
                size: wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Draws one frame into `target`, waits for the GPU and returns its cost.
    pub(super) fn render_timed(
        &mut self,
        target: &wgpu::TextureView,
        camera: &CameraFrame,
        weather: WeatherPreset,
        time_s: f32,
        instances: &[(usize, DynamicInstance)],
    ) -> Result<FrameCost, String> {
        let start = std::time::Instant::now();
        self.prepare_frame_buffers(camera, weather, time_s, instances);
        let lens_active = self.lens_state.is_active();
        if lens_active {
            self.ensure_lens_source();
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fernbank_benchmark_encoder"),
            });
        if lens_active {
            let source = self
                .lens_source
                .as_ref()
                .expect("lens source is created before use");
            self.encode_world_pass(&mut encoder, &source.view);
            self.encode_lens_pass(&mut encoder, &source.bind_group, target);
        } else {
            self.encode_world_pass(&mut encoder, target);
        }
        // Resolve only the passes this frame encoded.
        let ran = [true, true, self.shore_optics.is_some(), lens_active];
        if let Some(timer) = &self.pass_timer {
            for (pass, _) in ran.iter().enumerate().filter(|(_, ran)| **ran) {
                let first = pass as u32 * 2;
                // Resolve offsets need 256-byte alignment, so go through the
                // start of the buffer one pass at a time.
                encoder.resolve_query_set(&timer.queries, first..first + 2, &timer.resolve, 0);
                encoder.copy_buffer_to_buffer(
                    &timer.resolve,
                    0,
                    &timer.readback,
                    u64::from(first) * 8,
                    16,
                );
            }
        }
        self.queue.submit([encoder.finish()]);
        let submitted = std::time::Instant::now();
        let wait_idle = |device: &wgpu::Device| {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| format!("GPU poll failed during benchmark: {e}"))
        };
        wait_idle(&self.device)?;
        let wait = submitted.elapsed().as_secs_f64() * 1000.0;

        let mut cost = FrameCost {
            encode: (submitted - start).as_secs_f64() * 1000.0,
            wait,
            gpu: None,
            passes: [None; 4],
        };
        if let Some(timer) = &self.pass_timer {
            let slice = timer.readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            wait_idle(&self.device)?;
            rx.recv()
                .map_err(|e| format!("GPU timestamp channel error: {e}"))?
                .map_err(|e| format!("GPU timestamp map failed: {e:?}"))?;
            let ticks: Vec<u64> = {
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|e| format!("Failed to read GPU timestamps: {e:?}"))?;
                mapped
                    .chunks_exact(8)
                    .map(|b| u64::from_le_bytes(b.try_into().expect("eight bytes")))
                    .collect()
            };
            timer.readback.unmap();
            let ms = |from: u64, to: u64| {
                to.saturating_sub(from) as f64 * f64::from(timer.period_ns) / 1.0e6
            };
            let mut span: Option<(u64, u64)> = None;
            for (pass, _) in ran.iter().enumerate().filter(|(_, ran)| **ran) {
                let (from, to) = (ticks[pass * 2], ticks[pass * 2 + 1]);
                cost.passes[pass] = Some(ms(from, to));
                span = Some(span.map_or((from, to), |(a, b)| (a.min(from), b.max(to))));
            }
            cost.gpu = span.map(|(from, to)| ms(from, to));
        }
        Ok(cost)
    }

    fn prepare_frame_buffers(
        &mut self,
        camera: &CameraFrame,
        weather: WeatherPreset,
        time_s: f32,
        instances: &[(usize, DynamicInstance)],
    ) {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = mat4_look_at_rh(camera.eye, camera.target, camera.up);
        let proj = mat4_perspective_rh(
            camera.fov_deg.clamp(15.0, 120.0).to_radians(),
            aspect,
            camera.near.max(0.05),
            camera.far.max(100.0),
        );
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let (sun_dir, mut storm, mut sun_color, mut sky_zenith, mut sky_horizon) =
            if self.shore_light && weather == WeatherPreset::CoastalSun {
                (
                    // Low clear sun over the sea, left of the seaward normal, so
                    // every wave front is backlit (Swash look-targets, section 2).
                    Vec3::new(-0.61, 0.21, -0.77).normalize(),
                    0.0,
                    [1.0, 0.80, 0.53, 7.4],
                    // Look-targets, section 3.3: deep blue overhead falling
                    // to a pale green-yellow horizon.
                    [0.085, 0.205, 0.400, 1.0],
                    [0.60, 0.70, 0.61, 1.0],
                )
            } else if self.shore_light && weather == WeatherPreset::GoldenHour {
                (
                    Vec3::new(-0.67, 0.055, -0.74).normalize(),
                    0.04,
                    [1.0, 0.58, 0.31, 0.86],
                    [0.055, 0.12, 0.29, 1.0],
                    [0.42, 0.43, 0.50, 1.0],
                )
            } else {
                weather_lighting(weather)
            };
        if self.shore_light {
            let [rain, flash] = self.shore_weather;
            storm = storm.max(rain * 0.92);
            sun_color[3] = sun_color[3] * (1.0 - rain * 0.78) + flash * 5.5;
            for channel in 0..3 {
                sky_zenith[channel] = sky_zenith[channel] * (1.0 - rain * 0.64) + flash * 0.30;
                sky_horizon[channel] = sky_horizon[channel] * (1.0 - rain * 0.58) + flash * 0.42;
            }
        }
        let light_view_proj = compute_shadow_view_proj(camera, sun_dir, self.shore_light);
        let uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, time_s],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, storm],
            sun_color,
            sky_zenith,
            sky_horizon: [
                sky_horizon[0],
                sky_horizon[1],
                sky_horizon[2],
                if self.shore_optics.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            flags: [
                if camera.underwater { 1.0 } else { 0.0 },
                if camera.inside_tunnel { 1.0 } else { 0.0 },
                if camera.inside_bunker { 1.0 } else { 0.0 },
                aspect,
            ],
            hero_pos: [
                camera.target.x,
                camera.target.y,
                camera.target.z,
                1.0 / SHADOW_MAP_SIZE as f32,
            ],
            hearth_light: self.shore_hearth,
        };
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&uniforms));

        // [time_s, wetness, aspect, seed] for the optional wet-lens post pass.
        let lens_uniforms = LensUniforms {
            time_s,
            wetness: self.lens_state.wetness(),
            aspect,
            seed: self.lens_state.seed(),
        };
        self.queue.write_buffer(
            &self.lens_uniform_buf,
            0,
            bytemuck::bytes_of(&lens_uniforms),
        );

        // Group dynamic instances by prop slot so each slot renders in a single instanced draw
        self.instance_staging.clear();
        self.instance_batches.clear();
        if !instances.is_empty() {
            let mut sorted: Vec<(usize, usize)> = instances
                .iter()
                .enumerate()
                .filter(|(_, (slot, _))| {
                    self.prop_meshes
                        .get(*slot)
                        .and_then(|m| m.as_ref())
                        .is_some()
                })
                .map(|(idx, (slot, _))| (*slot, idx))
                .collect();
            sorted.sort_unstable_by_key(|&(slot, _)| slot);

            let mut i = 0;
            while i < sorted.len() {
                let slot = sorted[i].0;
                let start = self.instance_staging.len() as u32;
                while i < sorted.len() && sorted[i].0 == slot {
                    self.instance_staging.push(instances[sorted[i].1].1);
                    i += 1;
                }
                let end = self.instance_staging.len() as u32;
                self.instance_batches.push((slot, start, end));
            }

            if self.instance_staging.len() > self.instance_capacity {
                self.instance_capacity = self.instance_staging.len().next_power_of_two();
                self.instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("fernbank_dynamic_instances"),
                    size: (self.instance_capacity * std::mem::size_of::<DynamicInstance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if !self.instance_staging.is_empty() {
                self.queue.write_buffer(
                    &self.instance_buf,
                    0,
                    bytemuck::cast_slice(&self.instance_staging),
                );
            }
        }
    }

    /// Creates (or re-creates after a resize) the intermediate world-color
    /// target sampled by the wet-lens post pass. Only called while the lens is
    /// active, so the dry path never allocates it.
    fn ensure_lens_source(&mut self) {
        if let Some(source) = &self.lens_source {
            if source.width == self.width && source.height == self.height {
                return;
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fernbank_lens_scene_color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fernbank_lens_bind_group"),
            layout: &self.lens_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.lens_uniform_buf.as_entire_binding(),
                },
            ],
        });
        self.lens_source = Some(LensSource {
            width: self.width,
            height: self.height,
            _color: texture,
            view,
            bind_group,
        });
    }

    /// Full-screen wet-lens post pass: samples the intermediate world color
    /// and writes the finished wet-glass frame into `color_view`.
    fn encode_lens_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source_bind_group: &wgpu::BindGroup,
        color_view: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fernbank_shore_lens_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: self.pass_timer.as_ref().map(|timer| timer.writes(3)),
            ..Default::default()
        });
        pass.set_pipeline(&self.lens_pipeline);
        pass.set_bind_group(0, source_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_shadow_pass(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fernbank_shadow_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.pass_timer.as_ref().map(|timer| timer.writes(0)),
            ..Default::default()
        });

        // Static world geometry shadow casters
        if let Some(mesh) = &self.static_solid {
            pass.set_pipeline(&self.shadow_solid_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }

        // Instanced dynamic props shadow casters (cars, boats, NPCs, structures)
        if !self.instance_batches.is_empty() {
            pass.set_pipeline(&self.shadow_dynamic_pipeline);
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            for &(slot, start, end) in &self.instance_batches {
                if let Some(Some(mesh)) = self.prop_meshes.get(slot) {
                    pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, start..end);
                }
            }
        }
    }

    fn encode_world_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
    ) {
        // 0. 2048×2048 Directional Shadow Map Pass
        self.encode_shadow_pass(encoder);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fernbank_world_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self
                    .shore_optics
                    .as_ref()
                    .map_or(color_view, |shore| &shore.color),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.05,
                        g: 0.14,
                        b: 0.28,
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
            timestamp_writes: self.pass_timer.as_ref().map(|timer| timer.writes(1)),
            ..Default::default()
        });

        // Bind shared frame uniforms (group 0) & shadow map (group 1)
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_bind_group(1, &self.shadow_bind_group, &[]);

        // 1. Sky Dome
        pass.set_pipeline(&self.sky_pipeline);
        pass.draw(0..3, 0..1);

        // 2. Static Solid World
        if let Some(mesh) = &self.static_solid {
            pass.set_pipeline(&self.solid_pipeline);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }

        // 3. Instanced Dynamic Props
        if !self.instance_batches.is_empty() {
            pass.set_pipeline(&self.dynamic_pipeline);
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            for &(slot, start, end) in &self.instance_batches {
                if let Some(Some(mesh)) = self.prop_meshes.get(slot) {
                    pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, start..end);
                }
            }
        }

        // 4. Instanced Wind-Sway & Hero-Parting Grass (1 single instanced draw call)
        if self.grass_instance_count > 0 {
            if let Some(inst_buf) = &self.grass_instance_buf {
                pass.set_pipeline(&self.grass_pipeline);
                pass.set_vertex_buffer(0, self.grass_tuft.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, inst_buf.slice(..));
                pass.set_index_buffer(
                    self.grass_tuft.index_buf.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(
                    0..self.grass_tuft.index_count,
                    0,
                    0..self.grass_instance_count,
                );
            }
        }

        if let Some(shore) = &self.shore_optics {
            drop(pass);
            // The depth aspect is read-only. Both testing and texture reads use
            // the finished opaque frame while the new output stays writable.
            let mut composite = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shore surface and media composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: self.pass_timer.as_ref().map(|timer| timer.writes(2)),
            ..Default::default()
            });
            composite.set_bind_group(0, &self.frame_bind_group, &[]);
            composite.set_bind_group(1, &self.shadow_bind_group, &[]);
            composite.set_bind_group(2, &shore.inputs, &[]);
            composite.set_pipeline(&self.shore_copy_pipeline);
            composite.draw(0..3, 0..1);
            self.draw_translucent(&mut composite, &self.shore_translucent_pipeline);
        } else {
            self.draw_translucent(&mut pass, &self.translucent_pipeline);
        }
    }

    fn draw_translucent(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline) {
        pass.set_pipeline(pipeline);
        if let Some(mesh) = &self.static_trans {
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        if let Some(barrel) = &self.dynamic_barrel {
            if barrel.index_count > 0 {
                pass.set_vertex_buffer(0, barrel.vertex_buf.slice(..));
                pass.set_index_buffer(barrel.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..barrel.index_count, 0, 0..1);
            }
        }
    }
}

// ============================================================================
// Weather & Lighting Presets
// ============================================================================

fn weather_lighting(weather: WeatherPreset) -> (Vec3, f32, [f32; 4], [f32; 4], [f32; 4]) {
    match weather {
        WeatherPreset::CoastalSun => (
            Vec3::new(0.42, 0.78, -0.46).normalize(),
            0.0,
            [1.0, 0.96, 0.88, 3.45],
            [0.08, 0.30, 0.72, 1.0],
            [0.54, 0.78, 0.94, 1.0],
        ),
        WeatherPreset::GoldenHour => (
            Vec3::new(-0.68, 0.24, -0.69).normalize(),
            0.16,
            [1.0, 0.62, 0.30, 3.85],
            [0.10, 0.16, 0.38, 1.0],
            [0.95, 0.56, 0.32, 1.0],
        ),
        WeatherPreset::TropicalStorm => (
            Vec3::new(0.30, 0.55, 0.78).normalize(),
            0.90,
            [0.62, 0.72, 0.82, 1.35],
            [0.04, 0.08, 0.13, 1.0],
            [0.22, 0.30, 0.36, 1.0],
        ),
    }
}

// ============================================================================
// Fernbank Native HUD Overlay (egui — pure Foreplay / Fernbank identity)
// ============================================================================

fn paint_fernbank_hud(ui: &egui::Ui, hud: &HudSnapshot) {
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() < 120.0 || rect.height() < 120.0 {
        return;
    }
    let p = ui.painter();

    let glass = Color32::from_rgba_unmultiplied(11, 16, 22, 198);
    let border_fern = Color32::from_rgba_unmultiplied(54, 214, 152, 128);
    let accent_fern = Color32::from_rgb(58, 224, 158);
    let accent_cyan = Color32::from_rgb(72, 212, 244);
    let accent_amber = Color32::from_rgb(246, 182, 66);
    let text_hi = Color32::from_rgb(238, 244, 248);
    let text_dim = Color32::from_rgb(154, 174, 188);

    // Top-Left: Fernbank Brand + Mode + Zone + Vitals
    let tl = Rect::from_min_size(
        pos2(rect.left() + 16.0, rect.top() + 14.0),
        vec2(276.0, 124.0),
    );
    p.rect_filled(tl, 8.0, glass);
    p.rect_stroke(tl, 8.0, Stroke::new(1.2, border_fern), StrokeKind::Inside);

    p.text(
        pos2(tl.left() + 12.0, tl.top() + 9.0),
        Align2::LEFT_TOP,
        format!("FERNBANK · {}", hud.mode.label()),
        FontId::monospace(12.0),
        accent_fern,
    );
    p.text(
        pos2(tl.right() - 12.0, tl.top() + 9.0),
        Align2::RIGHT_TOP,
        hud.weather.label(),
        FontId::monospace(11.0),
        accent_amber,
    );
    p.text(
        pos2(tl.left() + 12.0, tl.top() + 27.0),
        Align2::LEFT_TOP,
        &hud.zone_name,
        FontId::proportional(14.0),
        text_hi,
    );

    paint_bar(
        p,
        Rect::from_min_size(pos2(tl.left() + 12.0, tl.top() + 50.0), vec2(252.0, 14.0)),
        hud.health / 100.0,
        format!("VITALS  {:.0}%", hud.health.clamp(0.0, 100.0)),
        accent_fern,
    );
    paint_bar(
        p,
        Rect::from_min_size(pos2(tl.left() + 12.0, tl.top() + 70.0), vec2(252.0, 14.0)),
        hud.stamina / 100.0,
        format!("STAMINA {:.0}%", hud.stamina.clamp(0.0, 100.0)),
        accent_cyan,
    );

    p.text(
        pos2(tl.left() + 12.0, tl.top() + 94.0),
        Align2::LEFT_TOP,
        format!(
            "{:.1} m/s ({:.0} km/h) · ALT {:.1} m · {}",
            hud.speed_mps,
            hud.speed_mps * 3.6,
            hud.altitude_m,
            hud.surface_kind
        ),
        FontId::monospace(10.5),
        text_dim,
    );

    // Top-Right: Island Mini-Radar + Mission Status
    let radar_size = 112.0;
    let tr = Rect::from_min_size(
        pos2(rect.right() - radar_size - 16.0, rect.top() + 14.0),
        vec2(radar_size, radar_size + 36.0),
    );
    p.rect_filled(tr, 8.0, glass);
    p.rect_stroke(tr, 8.0, Stroke::new(1.2, border_fern), StrokeKind::Inside);

    let center = pos2(tr.center().x, tr.top() + radar_size * 0.52);
    let r_tunnel = radar_size * 0.40;
    let r_island = r_tunnel * (ISLAND_RADIUS_M / TUNNEL_RING_RADIUS_M);
    p.circle_stroke(center, r_tunnel, Stroke::new(1.2, accent_cyan));
    p.circle_filled(
        center,
        r_island,
        Color32::from_rgba_unmultiplied(44, 118, 86, 95),
    );
    p.circle_stroke(center, r_island, Stroke::new(1.0, border_fern));

    let map_scale = r_tunnel / TUNNEL_RING_RADIUS_M;
    let px = (center.x + hud.player_xz.x * map_scale).clamp(tr.left() + 8.0, tr.right() - 8.0);
    let py =
        (center.y - hud.player_xz.y * map_scale).clamp(tr.top() + 8.0, tr.top() + radar_size - 8.0);
    let p_pos = pos2(px, py);
    let dir_x = hud.player_yaw.sin() * 9.0;
    let dir_y = -hud.player_yaw.cos() * 9.0;
    p.line_segment(
        [p_pos, pos2(p_pos.x + dir_x, p_pos.y + dir_y)],
        Stroke::new(2.0, accent_amber),
    );
    p.circle_filled(p_pos, 3.2, text_hi);

    let power_tag = if hud.power_restored {
        "POWER ON"
    } else {
        "DARK OPS"
    };
    p.text(
        pos2(tr.center().x, tr.bottom() - 24.0),
        Align2::CENTER_TOP,
        format!("{power_tag} · {} CLR", hud.spiders_cleared),
        FontId::monospace(10.0),
        if hud.power_restored {
            accent_fern
        } else {
            accent_amber
        },
    );

    // Center Crosshair in 1P Tactical Mode
    if hud.mode == PlayMode::VoyagerFPS1P {
        let c = rect.center();
        let col = Color32::from_rgba_unmultiplied(235, 248, 242, 210);
        for (dx0, dy0, dx1, dy1) in [
            (-10.0, 0.0, -3.5, 0.0),
            (3.5, 0.0, 10.0, 0.0),
            (0.0, -10.0, 0.0, -3.5),
            (0.0, 3.5, 0.0, 10.0),
        ] {
            p.line_segment(
                [pos2(c.x + dx0, c.y + dy0), pos2(c.x + dx1, c.y + dy1)],
                Stroke::new(1.6, col),
            );
        }
        p.circle_filled(c, 1.5, accent_fern);

        // Bottom-Right Weapon / Ammo Pill
        let br = Rect::from_min_size(
            pos2(rect.right() - 220.0, rect.bottom() - 68.0),
            vec2(204.0, 52.0),
        );
        p.rect_filled(br, 8.0, glass);
        p.rect_stroke(br, 8.0, Stroke::new(1.2, border_fern), StrokeKind::Inside);
        p.text(
            pos2(br.left() + 12.0, br.top() + 8.0),
            Align2::LEFT_TOP,
            &hud.weapon_name,
            FontId::monospace(11.0),
            accent_fern,
        );
        p.text(
            pos2(br.right() - 12.0, br.bottom() - 8.0),
            Align2::RIGHT_BOTTOM,
            format!("{} / {}", hud.ammo_mag, hud.ammo_reserve),
            FontId::monospace(18.0),
            text_hi,
        );
    }

    // Bottom-Center Surf Telemetry (when surfing)
    if hud.mode == PlayMode::Surfing {
        let sb = Rect::from_center_size(
            pos2(rect.center().x, rect.bottom() - 56.0),
            vec2(300.0, 62.0),
        );
        p.rect_filled(sb, 8.0, glass);
        p.rect_stroke(sb, 8.0, Stroke::new(1.3, accent_cyan), StrokeKind::Inside);
        let tube_str = if hud.surf_in_tube {
            " · IN THE TUBE!"
        } else {
            ""
        };
        p.text(
            pos2(sb.center().x, sb.top() + 8.0),
            Align2::CENTER_TOP,
            format!(
                "SCORE {}  (x{}){}",
                hud.surf_score,
                hud.surf_combo.max(1),
                tube_str
            ),
            FontId::monospace(12.5),
            if hud.surf_in_tube {
                accent_amber
            } else {
                accent_cyan
            },
        );
        // Balance gauge (-1..+1)
        let bar_r = Rect::from_min_size(pos2(sb.left() + 20.0, sb.top() + 34.0), vec2(260.0, 12.0));
        p.rect_filled(bar_r, 4.0, Color32::from_rgba_unmultiplied(24, 38, 48, 210));
        let norm_bal = (hud.surf_balance * 0.5 + 0.5).clamp(0.0, 1.0);
        let marker_x = bar_r.left() + bar_r.width() * norm_bal;
        p.circle_filled(pos2(marker_x, bar_r.center().y), 6.0, accent_fern);
    }

    // NPC Dialogue Card
    if let (Some(name), Some(line)) = (&hud.active_npc_name, &hud.active_npc_line) {
        let dlg = Rect::from_center_size(
            pos2(rect.center().x, rect.bottom() - 122.0),
            vec2(520.0_f32.min(rect.width() - 40.0), 64.0),
        );
        p.rect_filled(dlg, 8.0, glass);
        p.rect_stroke(dlg, 8.0, Stroke::new(1.2, accent_amber), StrokeKind::Inside);
        p.text(
            pos2(dlg.left() + 14.0, dlg.top() + 10.0),
            Align2::LEFT_TOP,
            name,
            FontId::monospace(12.0),
            accent_amber,
        );
        p.text(
            pos2(dlg.left() + 14.0, dlg.top() + 30.0),
            Align2::LEFT_TOP,
            line,
            FontId::proportional(13.5),
            text_hi,
        );
    }

    // Interaction Prompt Pill
    if let Some(prompt) = &hud.interaction_prompt {
        let pill = Rect::from_center_size(
            pos2(rect.center().x, rect.bottom() - 178.0),
            vec2(280.0, 28.0),
        );
        p.rect_filled(pill, 14.0, glass);
        p.rect_stroke(
            pill,
            14.0,
            Stroke::new(1.1, border_fern),
            StrokeKind::Inside,
        );
        p.text(
            pill.center(),
            Align2::CENTER_CENTER,
            prompt,
            FontId::monospace(11.5),
            text_hi,
        );
    }
}

fn paint_bar(p: &egui::Painter, r: Rect, frac: f32, label: String, fill: Color32) {
    p.rect_filled(r, 4.0, Color32::from_rgba_unmultiplied(24, 34, 42, 210));
    let f = frac.clamp(0.0, 1.0);
    if f > 0.005 {
        let fill_r = Rect::from_min_size(r.min, vec2(r.width() * f, r.height()));
        p.rect_filled(fill_r, 4.0, fill);
    }
    p.text(
        pos2(r.left() + 6.0, r.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(10.0),
        Color32::from_rgb(245, 250, 252),
    );
}

// ============================================================================
// GPU Resource & Camera Matrix Helpers
// ============================================================================

fn upload_mesh<V: Pod>(
    device: &wgpu::Device,
    label: &str,
    verts: &[V],
    idx: &[u32],
) -> Option<GpuMesh> {
    if verts.is_empty() || idx.is_empty() {
        return None;
    }
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(idx),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(GpuMesh {
        vertex_buf,
        index_buf,
        index_count: idx.len() as u32,
    })
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fernbank_depth_tex"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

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

#[inline]
fn mat4_ortho_rh(left: f32, right: f32, bottom: f32, top: f32, z_near: f32, z_far: f32) -> Mat4 {
    let inv_rl = 1.0 / (right - left);
    let inv_tb = 1.0 / (top - bottom);
    let inv_fn = 1.0 / (z_far - z_near);
    Mat4::from_cols(
        Vec4::new(2.0 * inv_rl, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * inv_tb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -inv_fn, 0.0),
        Vec4::new(
            -(right + left) * inv_rl,
            -(top + bottom) * inv_tb,
            -z_near * inv_fn,
            1.0,
        ),
    )
}

fn compute_shadow_view_proj(camera: &CameraFrame, sun_dir: Vec3, shore: bool) -> Mat4 {
    let cam_dist = camera.eye.distance(camera.target);
    let is_aerial = camera.eye.y > 75.0 || cam_dist > 160.0;
    // Surf Cove is one small beach: 3 cm shadow texels and a short depth range
    // give crisp shadows instead of blotches on the boulders.
    let half_extent = if is_aerial {
        310.0
    } else if shore {
        SHORE_SHADOW_HALF_M
    } else {
        140.0
    };
    let focus = if is_aerial {
        Vec3::new(0.0, 12.0, 0.0)
    } else {
        Vec3::new(
            camera.target.x.clamp(-240.0, 240.0),
            camera.target.y.clamp(-10.0, 90.0),
            camera.target.z.clamp(-240.0, 240.0),
        )
    };

    let light_up = if sun_dir.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_view = mat4_look_at_rh(sun_dir * 420.0, Vec3::ZERO, light_up);
    let focus_ls = (light_view * Vec4::from((focus, 1.0))).truncate();
    let texel_world = (2.0 * half_extent) / SHADOW_MAP_SIZE as f32;
    let snapped_x = (focus_ls.x / texel_world).floor() * texel_world;
    let snapped_y = (focus_ls.y / texel_world).floor() * texel_world;

    let (near, far) = if shore && !is_aerial {
        let distance = -focus_ls.z;
        (distance - 45.0, distance + 45.0)
    } else {
        (10.0, 860.0)
    };
    let light_proj = mat4_ortho_rh(
        snapped_x - half_extent,
        snapped_x + half_extent,
        snapped_y - half_extent,
        snapped_y + half_extent,
        near,
        far,
    );
    light_proj * light_view
}

/// Builds a compact 3-blade crossed tapered grass tuft (15 vertices, 9 triangles) once at init.
fn build_grass_tuft_mesh(device: &wgpu::Device) -> GpuMesh {
    let mut verts = Vec::with_capacity(30);
    let mut indices = Vec::with_capacity(54);

    let blade_specs: [(f32, f32, f32, f32); 6] = [
        (0.08, 0.68, 0.038, 0.0),
        (1.19, 0.57, 0.048, 0.2),
        (2.02, 0.46, 0.044, 0.4),
        (3.31, 0.72, 0.037, 0.6),
        (4.13, 0.39, 0.052, 0.8),
        (5.51, 0.58, 0.043, 1.0),
    ];

    for (angle, height, half_w, blade_id) in blade_specs {
        let base = verts.len() as u32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        // Tangent along blade width and outward lean direction
        let right = Vec3::new(cos_a, 0.0, sin_a);
        let lean = Vec3::new(-sin_a, 0.0, cos_a);
        let n_mid = (lean * 0.45 + Vec3::Y * 0.89).normalize();
        let n_tip = (lean * 0.62 + Vec3::Y * 0.78).normalize();

        let root_offset = lean * (0.080 + blade_id * 0.085);
        let mid_offset = lean * (0.152 + blade_id * 0.078);
        let tip_offset = lean * (0.260 + blade_id * 0.105);

        let p0 = root_offset - right * half_w;
        let p1 = root_offset + right * half_w;
        let p2 = mid_offset - right * (half_w * 0.62) + Vec3::Y * (height * 0.52);
        let p3 = mid_offset + right * (half_w * 0.62) + Vec3::Y * (height * 0.52);
        let p4 = tip_offset + Vec3::Y * height;

        verts.push(GrassTuftVertex {
            pos: p0.to_array(),
            normal: n_mid.to_array(),
            height_t: 0.0,
            blade_id,
        });
        verts.push(GrassTuftVertex {
            pos: p1.to_array(),
            normal: n_mid.to_array(),
            height_t: 0.0,
            blade_id,
        });
        verts.push(GrassTuftVertex {
            pos: p2.to_array(),
            normal: n_mid.to_array(),
            height_t: 0.52,
            blade_id,
        });
        verts.push(GrassTuftVertex {
            pos: p3.to_array(),
            normal: n_mid.to_array(),
            height_t: 0.52,
            blade_id,
        });
        verts.push(GrassTuftVertex {
            pos: p4.to_array(),
            normal: n_tip.to_array(),
            height_t: 1.0,
            blade_id,
        });

        // 2 triangles for lower quad + 1 tapered tip triangle
        indices.extend_from_slice(&[
            base,
            base + 1,
            base + 3,
            base,
            base + 3,
            base + 2,
            base + 2,
            base + 3,
            base + 4,
        ]);
    }

    upload_tuft(device, &verts, &indices)
}

/// Surf Cove's tuft: sixteen thin ribbons with six joints each, so eelgrass
/// and dune grass bend in a curve instead of reading as flat cards. Same
/// height range (0.72) and vertex layout as the shared tuft.
fn build_shore_tuft_mesh(device: &wgpu::Device) -> GpuMesh {
    const BLADES: usize = 16;
    const JOINTS: usize = 6;
    let mut verts = Vec::with_capacity(BLADES * (2 * JOINTS + 1));
    let mut indices = Vec::with_capacity(BLADES * (6 * JOINTS - 3));
    for blade in 0..BLADES {
        let part = |k: f32| (blade as f32 * k + 0.37).fract();
        let (angle, height) = (blade as f32 * 2.399_963, 0.40 + 0.32 * part(0.618_034));
        let half_w = 0.0075 + 0.0060 * part(0.414_214);
        let right = Vec3::new(angle.cos(), 0.0, angle.sin());
        let lean = Vec3::new(-angle.sin(), 0.0, angle.cos());
        let spread = 0.03 + 0.15 * part(0.732_051);
        let arc = 0.05 + 0.20 * part(0.236_068);
        let blade_id = blade as f32 / (BLADES - 1) as f32;
        let base = verts.len() as u32;
        for joint in 0..=JOINTS {
            let t = joint as f32 / JOINTS as f32;
            let centre = lean * (spread + arc * t * t)
                + right * (0.018 * (t * 4.0 + angle).sin() * t)
                + Vec3::Y * (height * t);
            let normal = (lean * (0.45 + 0.25 * t) + Vec3::Y * (0.89 - 0.2 * t)).normalize();
            let width = half_w * (1.0 - 0.55 * t * t);
            let mut push = |pos: Vec3| {
                verts.push(GrassTuftVertex {
                    pos: pos.to_array(),
                    normal: normal.to_array(),
                    height_t: t,
                    blade_id,
                });
            };
            if joint == JOINTS {
                push(centre);
            } else {
                push(centre - right * width);
                push(centre + right * width);
            }
        }
        for joint in 0..JOINTS as u32 {
            let a = base + 2 * joint;
            if joint + 1 == JOINTS as u32 {
                indices.extend_from_slice(&[a, a + 1, a + 2]);
            } else {
                indices.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
            }
        }
    }
    upload_tuft(device, &verts, &indices)
}

fn upload_tuft(device: &wgpu::Device, verts: &[GrassTuftVertex], indices: &[u32]) -> GpuMesh {
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fernbank_grass_tuft_vb"),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fernbank_grass_tuft_ib"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buf,
        index_buf,
        index_count: indices.len() as u32,
    }
}

#[cfg(test)]
mod lens_post_tests {
    use super::*;
    use crate::types::{CameraFrame, WeatherPreset};
    use bevy_math::Vec3;

    fn smoke_camera() -> CameraFrame {
        CameraFrame {
            eye: Vec3::new(0.0, 30.0, 80.0),
            target: Vec3::new(0.0, 5.0, 0.0),
            up: Vec3::Y,
            fov_deg: 55.0,
            near: 0.3,
            far: 1500.0,
            underwater: false,
            inside_tunnel: false,
            inside_bunker: false,
        }
    }

    fn temp_capture(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("fernbank_lens_{}_{}.png", std::process::id(), tag))
    }

    /// Pure state check: the renderer's lens state is dry by default, the
    /// setter clamps, and `is_active` is the branch that gates the whole pass.
    /// (The matching clamp/round-trip tests live in `shore_lens.rs`.)
    #[test]
    fn lens_state_defaults_to_dry_and_gates_the_pass() {
        let mut state = LensState::dry();
        assert_eq!(state.wetness(), 0.0);
        assert!(!state.is_active());
        state.set_wetness(0.35);
        assert_eq!(state.wetness(), 0.35);
        assert!(state.is_active());
        state.set_wetness(2.0);
        assert_eq!(state.wetness(), 1.0);
        state.set_wetness(-0.5);
        assert_eq!(state.wetness(), 0.0);
        assert!(!state.is_active());
    }

    /// End-to-end GPU smoke test (ignored by default so GPU-less CI can still
    /// run the pure tests). It proves: default lens is off and the default /
    /// explicit-zero captures are byte-identical; the setter clamps; wetness
    /// > 0 actually runs the intermediate + post pass and changes the frame
    /// only subtly; and a resize while wet rebuilds the intermediate target.
    ///
    /// Run with:
    ///   cargo test --offline --locked -p foreplay-player --bin fernbank_island \
    ///     lens_post_tests -- --ignored --nocapture
    #[test]
    #[ignore = "needs a wgpu adapter (GPU)"]
    fn lens_capture_gpu_smoke() {
        let (w, h) = (640u32, 360u32);
        let mut renderer = match IslandRenderer::new_headless(w, h) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("skipping lens GPU smoke: no headless adapter ({err})");
                return;
            }
        };
        let camera = smoke_camera();
        let time_s = 1.25;

        // Default: dry, and no intermediate target has been allocated.
        assert_eq!(renderer.lens_wetness(), 0.0);
        assert!(!renderer.lens_state.is_active());
        assert!(renderer.lens_source.is_none());

        let dry = temp_capture("dry");
        renderer
            .render_to_png(&dry, &camera, WeatherPreset::CoastalSun, time_s, &[])
            .expect("dry capture");
        // The dry path must not have created the wet-only intermediate.
        assert!(
            renderer.lens_source.is_none(),
            "wetness 0 must skip the lens intermediate"
        );

        // Setter round-trip through the wet range, then back to 0: the capture
        // must be byte-identical to the untouched default capture.
        renderer.set_lens_wetness(0.63);
        assert!((renderer.lens_wetness() - 0.63).abs() < 1e-6);
        renderer.set_lens_wetness(0.0);
        assert_eq!(renderer.lens_wetness(), 0.0);
        let dry_again = temp_capture("dry_again");
        renderer
            .render_to_png(&dry_again, &camera, WeatherPreset::CoastalSun, time_s, &[])
            .expect("dry capture after reset");
        assert_eq!(
            std::fs::read(&dry).expect("read dry png"),
            std::fs::read(&dry_again).expect("read dry png"),
            "wetness = 0 must leave the capture byte-identical to the default path"
        );

        // Clamp on the real renderer API.
        renderer.set_lens_wetness(9.0);
        assert_eq!(renderer.lens_wetness(), 1.0);
        renderer.set_lens_wetness(-1.0);
        assert_eq!(renderer.lens_wetness(), 0.0);

        // First wet capture: allocates the intermediate, runs the post pass.
        renderer.set_lens_wetness(0.85);
        let wet = temp_capture("wet");
        renderer
            .render_to_png(&wet, &camera, WeatherPreset::CoastalSun, time_s, &[])
            .expect("wet capture");
        assert_eq!(
            renderer.lens_source.as_ref().map(|s| (s.width, s.height)),
            Some((w, h)),
            "wet capture should allocate a lens intermediate at the renderer extent"
        );

        let dry_img = image::open(&dry).expect("open dry png").to_rgba8();
        let wet_img = image::open(&wet).expect("open wet png").to_rgba8();
        assert_eq!(dry_img.dimensions(), wet_img.dimensions());
        assert_eq!(dry_img.dimensions(), (w, h));

        let total = (w as f64) * (h as f64) * 4.0;
        let pixels = (w as f64) * (h as f64);
        let mut channel_sum = 0.0f64;
        let mut pixel_sum = 0.0f64;
        let mut pixel_sq_sum = 0.0f64;
        let mut max_delta = 0u8;
        let mut changed_pixels = 0usize;
        for (p, q) in dry_img
            .as_raw()
            .chunks_exact(4)
            .zip(wet_img.as_raw().chunks_exact(4))
        {
            let mut pixel_delta = 0u8;
            for c in 0..4 {
                let d = p[c].abs_diff(q[c]);
                channel_sum += f64::from(d);
                max_delta = max_delta.max(d);
                pixel_delta = pixel_delta.max(d);
            }
            pixel_sum += f64::from(pixel_delta);
            pixel_sq_sum += f64::from(pixel_delta) * f64::from(pixel_delta);
            if pixel_delta != 0 {
                changed_pixels += 1;
            }
        }
        let mean = channel_sum / total;
        let pixel_mean = pixel_sum / pixels;
        let pixel_std = (pixel_sq_sum / pixels - pixel_mean * pixel_mean)
            .max(0.0)
            .sqrt();
        eprintln!(
            "lens GPU smoke: mean|delta|={mean:.3}/255 pixel_mean={pixel_mean:.3} pixel_std={pixel_std:.3} max_delta={max_delta} changed_pixels={changed_pixels}/{}",
            w * h
        );
        eprintln!("  dry: {}", dry.display());
        eprintln!("  wet: {}", wet.display());

        assert!(changed_pixels > 0, "wetness 0.85 must alter the frame");
        assert!(
            mean < 12.0,
            "lens wetness 0.85 must stay subtle; mean |delta| = {mean:.3}/255"
        );
        assert!(
            max_delta > 4,
            "lens effect must be visibly present somewhere (max delta {max_delta})"
        );
        // Not a uniform screen overlay: the per-pixel delta must vary across
        // the frame (local lens highlights / streaks on top of the soft haze).
        assert!(
            pixel_std > 0.25 * pixel_mean.max(0.01),
            "lens effect must be spatially varied, not a flat overlay (std {pixel_std:.3} vs mean {pixel_mean:.3})"
        );

        // Resize while wet: the old intermediate is released and rebuilt at
        // the new extent, and the post pass still renders.
        renderer.resize(320, 180);
        assert!(
            renderer.lens_source.is_none(),
            "resize must release the old lens intermediate"
        );
        let wet_resized = temp_capture("wet_resized");
        renderer
            .render_to_png(
                &wet_resized,
                &camera,
                WeatherPreset::CoastalSun,
                time_s,
                &[],
            )
            .expect("wet capture after resize");
        assert_eq!(
            renderer.lens_source.as_ref().map(|s| (s.width, s.height)),
            Some((320, 180)),
            "the lens intermediate must be rebuilt at the resized extent"
        );
        let resized_img = image::open(&wet_resized)
            .expect("open resized png")
            .to_rgba8();
        assert_eq!(resized_img.dimensions(), (320, 180));

        // Back to dry after being wet: the pass is skipped again, and the
        // renderer still works without touching the retained intermediate.
        renderer.set_lens_wetness(0.0);
        let dry_after_wet = temp_capture("dry_after_wet");
        renderer
            .render_to_png(
                &dry_after_wet,
                &camera,
                WeatherPreset::CoastalSun,
                time_s,
                &[],
            )
            .expect("dry capture after wet");
        let dims = image::open(&dry_after_wet)
            .expect("open dry-after-wet png")
            .to_rgba8()
            .dimensions();
        assert_eq!(dims, (320, 180));
    }
}
