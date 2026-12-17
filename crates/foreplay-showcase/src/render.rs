//! wgpu renderer for the showcase: shadow map, HDR opaque pass (sky, terrain,
//! roads, buildings, instanced vegetation/sea life), clear glass, waterfall
//! curtains and mist, refractive water with Beer-Lambert absorption,
//! underwater medium with god rays, bloom, ACES grade, supersampling.
#![allow(deprecated)]

#[path = "ocean.rs"]
mod ocean;

use crate::layout::{CELL, EXT_X, EXT_Z};
use crate::mesh::{Instance, Mesh, Vertex};
use crate::scene::Scene;
use bevy_math::{Mat3, Mat4, Vec2, Vec3, Vec4};
use wgpu::util::DeviceExt;

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SHADOW_SIZE: u32 = 4096;
/// The views' exposures were set for the old ACES grade; the AgX curve has a
/// brighter mid-tone, so scale them once here.
const EXPOSURE_AGX: f32 = 0.80;

/// One camera view.
#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub time: f32,
    /// Centre and radius of the area the shadow map covers.
    pub shadow_center: Vec3,
    pub shadow_radius: f32,
    pub exposure: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    shadow_mat: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    screen: [f32; 4],
    params: [f32; 4],
    tunnel: [f32; 4],
    tunnel2: [f32; 4],
    dome0: [f32; 4],
    dome1: [f32; 4],
    extent: [f32; 4],
    grade: [f32; 4],
    shadow_near: [[f32; 4]; 4],
    cascade: [f32; 4],
    post: [f32; 4],
    lens: [f32; 4],
    atmo: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    m: [[f32; 4]; 4],
    n: [[f32; 4]; 3],
    tint: [f32; 4],
}

impl InstanceRaw {
    fn from(inst: &Instance) -> Self {
        let m = inst.matrix();
        Self::from_mat(m, inst.tint, inst.phase)
    }
    fn from_mat(m: Mat4, tint: [f32; 3], phase: f32) -> Self {
        let nm = Mat3::from_mat4(m).inverse().transpose();
        Self {
            m: m.to_cols_array_2d(),
            n: [nm.x_axis.extend(0.0).to_array(), nm.y_axis.extend(0.0).to_array(), nm.z_axis.extend(0.0).to_array()],
            tint: [tint[0], tint[1], tint[2], phase],
        }
    }
    fn identity() -> Self {
        Self::from_mat(Mat4::IDENTITY, [1.0; 3], 0.0)
    }
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
}

struct GpuSet {
    mesh: GpuMesh,
    instances: Vec<Instance>,
    radius: f32,
    max_dist: f32,
    casts_shadow: bool,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    globals: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    height_view: wgpu::TextureView,
    masks_view: wgpu::TextureView,
    atlas_view: wgpu::TextureView,
    rock_alb_view: wgpu::TextureView,
    rock_dat_view: wgpu::TextureView,
    ground_alb_view: wgpu::TextureView,
    ground_dat_view: wgpu::TextureView,
    sampler_repeat: wgpu::Sampler,
    /// Both cascades as a depth array (layer 0 wide, layer 1 near).
    shadow_view: wgpu::TextureView,
    /// Per-layer views: render targets, and layer 0 for the FluidFlux spray.
    shadow_layers: [wgpu::TextureView; 2],
    dummy_depth_view: wgpu::TextureView,
    dummy_depth_array: wgpu::TextureView,
    /// Globals copy whose shadow_mat is the near cascade (near shadow pass only).
    globals_near: wgpu::Buffer,
    sampler_linear: wgpu::Sampler,
    sampler_clamp: wgpu::Sampler,
    sampler_shadow: wgpu::Sampler,
    p_sky: wgpu::RenderPipeline,
    p_terrain: wgpu::RenderPipeline,
    p_terrain_shadow: wgpu::RenderPipeline,
    p_object: wgpu::RenderPipeline,
    p_object_shadow: wgpu::RenderPipeline,
    p_water: wgpu::RenderPipeline,
    ocean: ocean::SeaOcean,
    p_glass: wgpu::RenderPipeline,
    p_falls: wgpu::RenderPipeline,
    p_mist: wgpu::RenderPipeline,
    p_medium: wgpu::RenderPipeline,
    p_ao: wgpu::RenderPipeline,
    p_bright: wgpu::RenderPipeline,
    p_blur_h: wgpu::RenderPipeline,
    p_blur_v: wgpu::RenderPipeline,
    p_final: wgpu::RenderPipeline,
    terrain: GpuMesh,
    statics: Vec<GpuMesh>,
    glass: GpuMesh,
    inland_water: GpuMesh,
    falls: GpuMesh,
    mist: GpuMesh,
    sets: Vec<GpuSet>,
    identity_inst: wgpu::Buffer,
    tunnel: [f32; 4],
    tunnel2: [f32; 4],
    domes: [[f32; 4]; 2],
    falls_fx: Option<crate::falls_fx::FallsFx>,
}

fn shader_src(part: &str) -> String {
    let common = include_str!("shaders/common.wgsl");
    let body = match part {
        "scene" => include_str!("shaders/scene.wgsl"),
        "water" => include_str!("shaders/water.wgsl"),
        _ => concat!(include_str!("shaders/post.wgsl"), "\n", include_str!("shaders/grade.wgsl")),
    };
    format!("{common}\n{body}")
}

fn upload_mesh(device: &wgpu::Device, m: &Mesh, label: &str) -> GpuMesh {
    let verts: &[Vertex] = if m.vertices.is_empty() { &[Vertex { pos: [0.0; 3], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [0.0; 4], mat: 0, aux: 0.0, wind: 0.0, ao: 0.0 }] } else { &m.vertices };
    let idx: Vec<u32> = if m.indices.is_empty() { vec![0, 0, 0] } else { m.indices.clone() };
    GpuMesh {
        vb: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(verts), usage: wgpu::BufferUsages::VERTEX }),
        ib: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX }),
        count: if m.indices.is_empty() { 0 } else { m.indices.len() as u32 },
    }
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint32, 5 => Float32, 6 => Float32, 7 => Float32
];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32x4, 12 => Float32x4, 13 => Float32x4, 14 => Float32x4, 15 => Float32x4
];

fn vlayout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &VERTEX_ATTRS }
}
fn ilayout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<InstanceRaw>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &INSTANCE_ATTRS }
}
const TERRAIN_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

/// Generate mips for the RGBA8 foliage atlas (box filter, alpha-preserving coverage boost).
fn atlas_mips(img: &image::RgbaImage) -> Vec<image::RgbaImage> {
    // vegetation atlas: 4 columns of square cells
    let cell0 = img.width() / 4;
    let (cols, rows) = (4u32, img.height() / cell0);
    let cell_cov = |im: &image::RgbaImage, cx: u32, cy: u32, scale: f32| {
        let c = im.width() / cols;
        let mut n = 0u32;
        for y in cy * c..(cy + 1) * c {
            for x in cx * c..(cx + 1) * c {
                if im.get_pixel(x, y)[3] as f32 * scale >= 128.0 {
                    n += 1;
                }
            }
        }
        n as f32 / (c * c) as f32
    };
    let coverage0: Vec<f32> = (0..cols * rows).map(|k| cell_cov(img, k % cols, k / cols, 1.0)).collect();
    let mut out = vec![img.clone()];
    let mut cur = img.clone();
    // stop while a cell is still 16 px, so cells never bleed into each other
    while cur.width() > 64 {
        let w = cur.width() / 2;
        let h = cur.height() / 2;
        let mut next = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0f32; 4];
                let mut wsum = 0.0;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = cur.get_pixel(x * 2 + dx, y * 2 + dy);
                    let a = p[3] as f32 / 255.0;
                    let wgt = a.max(0.02);
                    for k in 0..3 {
                        acc[k] += (p[k] as f32 / 255.0).powf(2.2) * wgt;
                    }
                    acc[3] += a;
                    wsum += wgt;
                }
                let a = acc[3] / 4.0;
                next.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        ((acc[0] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        ((acc[1] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        ((acc[2] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        (a * 255.0) as u8,
                    ]),
                );
            }
        }
        // per cell: rescale alpha so the coverage at the 0.5 test matches the
        // top level (thin blades and needles keep their density at distance)
        let c = w / cols;
        for k in 0..cols * rows {
            let (cx, cy) = (k % cols, k / cols);
            let target = coverage0[k as usize];
            if target <= 0.0 {
                continue;
            }
            let mut scale = 1.0f32;
            for _ in 0..14 {
                let cov = cell_cov(&next, cx, cy, scale);
                if cov < target * 0.97 {
                    scale *= 1.08;
                } else if cov > target * 1.04 {
                    scale /= 1.04;
                } else {
                    break;
                }
            }
            for y in cy * c..(cy + 1) * c {
                for x in cx * c..(cx + 1) * c {
                    let p = next.get_pixel_mut(x, y);
                    p[3] = ((p[3] as f32) * scale).min(255.0) as u8;
                }
            }
        }
        out.push(next.clone());
        cur = next;
    }
    out
}

impl Renderer {
    pub fn new(scene: &Scene) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("adapter: {e:?}"))?;
        eprintln!("[render] adapter: {:?}", adapter.get_info().name);
        let mut limits = wgpu::Limits::default();
        let al = adapter.limits();
        limits.max_buffer_size = al.max_buffer_size;
        limits.max_texture_dimension_2d = al.max_texture_dimension_2d.min(16384);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("showcase"),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| format!("device: {e:?}"))?;
        Ok(Self::with_device(device, queue, scene))
    }

    pub fn with_device(device: wgpu::Device, queue: wgpu::Queue, scene: &Scene) -> Self {
        let lay = &scene.layout;
        // ---- textures
        let hdims = (lay.height.nx as u32, lay.height.nz as u32);
        let height_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("height"),
                size: wgpu::Extent3d { width: hdims.0, height: hdims.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&lay.height.data),
        );
        let mask_bytes: Vec<u8> = lay.masks.data.iter().flat_map(|m| m.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)).collect();
        let masks_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("masks"),
                size: wgpu::Extent3d { width: hdims.0, height: hdims.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &mask_bytes,
        );
        let mips = atlas_mips(&scene.atlas);
        let mut atlas_bytes = Vec::new();
        for m in &mips {
            atlas_bytes.extend_from_slice(m.as_raw());
        }
        let atlas_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("atlas"),
                size: wgpu::Extent3d { width: scene.atlas.width(), height: scene.atlas.height(), depth_or_array_layers: 1 },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::MipMajor,
            &atlas_bytes,
        );
        // photoscan rock texture arrays (albedo sRGB + normal/rough/AO), full mips
        let rock = crate::rocktex::build();
        let rock_array = |layers: &[image::RgbaImage], srgb: bool, label: &str| {
            let size = layers[0].width();
            let mut bytes = Vec::new();
            let mut levels = 0;
            for l in layers {
                let m = crate::rocktex::mips(l, srgb);
                levels = m.len() as u32;
                for lv in &m {
                    bytes.extend_from_slice(lv.as_raw());
                }
            }
            device.create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.len() as u32 },
                    mip_level_count: levels,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &bytes,
            )
        };
        let rock_alb_tex = rock_array(&rock.albedo, true, "rock albedo");
        let rock_dat_tex = rock_array(&rock.data, false, "rock data");
        // land textures: painted lawn, sand, bark scan (groundtex.rs)
        let ground = crate::groundtex::build();
        let ground_alb_tex = rock_array(&ground.albedo, true, "ground albedo");
        let ground_dat_tex = rock_array(&ground.data, false, "ground data");
        let array_view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy depth"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_shadow = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // ---- bind group layouts
        use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};
        let tex = |binding: u32, filterable: bool| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let dtex_array = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let dtex = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let tex_array = |binding: u32| E {
            binding,
            visibility: S::FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let samp = |binding: u32, t: wgpu::SamplerBindingType| E { binding, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(t), count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("main bgl"),
            entries: &[
                E { binding: 0, visibility: S::VERTEX_FRAGMENT, ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                tex(1, false),
                tex(2, true),
                tex(3, true),
                samp(4, wgpu::SamplerBindingType::Filtering),
                dtex_array(5),
                samp(6, wgpu::SamplerBindingType::Comparison),
                tex(7, true),
                dtex(8),
                samp(9, wgpu::SamplerBindingType::Filtering),
                tex_array(10),
                tex_array(11),
                samp(12, wgpu::SamplerBindingType::Filtering),
                tex_array(13),
                tex_array(14),
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post bgl"),
            entries: &[tex(0, true), dtex(1), tex(2, true), dtex(3)],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_near = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals near cascade"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- pipelines
        let scene_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("scene"), source: wgpu::ShaderSource::Wgsl(shader_src("scene").into()) });
        let water_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water"), source: wgpu::ShaderSource::Wgsl(shader_src("water").into()) });
        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(shader_src("post").into()) });
        let pl_main = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let sea_ocean = ocean::SeaOcean::new(&device, &queue, lay);
        let pl_water = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water"), bind_group_layouts: &[Some(&bgl), Some(&sea_ocean.bgl)], immediate_size: 0 });
        let pl_post = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl), Some(&post_bgl)], immediate_size: 0 });

        let depth_rev = |write: bool| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let depth_shadow = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
        };
        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let blend_premul = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::OVER,
        };
        let blend_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::OVER,
        };
        #[allow(clippy::too_many_arguments)]
        let mk = |label: &str,
                  layout: &wgpu::PipelineLayout,
                  module: &wgpu::ShaderModule,
                  vs: &str,
                  fs: Option<&str>,
                  buffers: &[Option<wgpu::VertexBufferLayout>],
                  format: Option<wgpu::TextureFormat>,
                  blend: Option<wgpu::BlendState>,
                  depth: Option<wgpu::DepthStencilState>| {
            let targets = [format.map(|f| wgpu::ColorTargetState { format: f, blend, write_mask: wgpu::ColorWrites::ALL })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), buffers, compilation_options: Default::default() },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets: if format.is_some() { &targets } else { &[] },
                    compilation_options: Default::default(),
                }),
                primitive: prim,
                depth_stencil: depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let tlay = wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TERRAIN_ATTRS };
        let sky_depth = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let p_sky = mk("sky", &pl_main, &scene_mod, "vs_fullscreen", Some("fs_sky"), &[], Some(HDR), None, Some(sky_depth));
        let p_terrain = mk("terrain", &pl_main, &scene_mod, "vs_terrain", Some("fs_terrain"), &[Some(tlay.clone())], Some(HDR), None, Some(depth_rev(true)));
        let p_terrain_shadow = mk("terrain shadow", &pl_main, &scene_mod, "vs_terrain_shadow", None, &[Some(tlay)], None, None, Some(depth_shadow.clone()));
        let p_object = mk("object", &pl_main, &scene_mod, "vs_object", Some("fs_object"), &[Some(vlayout()), Some(ilayout())], Some(HDR), None, Some(depth_rev(true)));
        let p_object_shadow = mk("object shadow", &pl_main, &scene_mod, "vs_object_shadow", Some("fs_object_shadow"), &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_shadow));
        let p_water = mk("water", &pl_water, &water_mod, "vs_water", Some("fs_water"), &[Some(vlayout())], Some(HDR), None, Some(depth_rev(true)));
        let p_glass = mk("glass", &pl_main, &water_mod, "vs_glass", Some("fs_glass"), &[Some(vlayout())], Some(HDR), Some(blend_alpha), Some(depth_rev(false)));
        let p_falls = mk("falls", &pl_main, &water_mod, "vs_falls", Some("fs_falls"), &[Some(vlayout())], Some(HDR), Some(blend_premul), Some(depth_rev(false)));
        let p_mist = mk("mist", &pl_main, &water_mod, "vs_mist", Some("fs_mist"), &[Some(vlayout())], Some(HDR), Some(blend_premul), Some(depth_rev(false)));
        let p_medium = mk("medium", &pl_post, &post_mod, "vs_post", Some("fs_medium"), &[], Some(HDR), None, None);
        let p_ao = mk("gtao contact", &pl_post, &post_mod, "vs_post", Some("fs_ao"), &[], Some(HDR), None, None);
        let p_bright = mk("bright", &pl_post, &post_mod, "vs_post", Some("fs_bright"), &[], Some(HDR), None, None);
        let p_blur_h = mk("blur h", &pl_post, &post_mod, "vs_post", Some("fs_blur_h"), &[], Some(HDR), None, None);
        let p_blur_v = mk("blur v", &pl_post, &post_mod, "vs_post", Some("fs_blur_v"), &[], Some(HDR), None, None);
        let p_final = mk("final", &pl_post, &post_mod, "vs_post", Some("fs_final"), &[], Some(OUT), None, None);

        // ---- geometry
        let step = 2usize;
        let nx = (lay.height.nx - 1) / step + 1;
        let nz = (lay.height.nz - 1) / step + 1;
        let mut tv: Vec<[f32; 3]> = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                let (gi, gj) = (i * step, j * step);
                let w = lay.height.world(gi, gj);
                tv.push([w.x, lay.height.data[lay.height.idx(gi, gj)], w.y]);
            }
        }
        let mut ti: Vec<u32> = Vec::with_capacity((nx - 1) * (nz - 1) * 6);
        for j in 0..nz - 1 {
            for i in 0..nx - 1 {
                let a = (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                ti.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let terrain = GpuMesh {
            vb: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain vb"), contents: bytemuck::cast_slice(&tv), usage: wgpu::BufferUsages::VERTEX }),
            ib: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain ib"), contents: bytemuck::cast_slice(&ti), usage: wgpu::BufferUsages::INDEX }),
            count: ti.len() as u32,
        };
        let statics = vec![upload_mesh(&device, &scene.content.opaque, "opaque"), upload_mesh(&device, &scene.roads, "roads")];
        let glass = upload_mesh(&device, &scene.content.glass, "glass");
        let inland_water = upload_mesh(&device, &scene.inland_water, "inland water");
        let falls = upload_mesh(&device, &scene.falls, "falls");
        let mist = upload_mesh(&device, &build_mist(scene), "mist");
        let mut sets = Vec::new();
        for s in &scene.content.instanced {
            if s.instances.is_empty() || s.mesh.indices.is_empty() {
                continue;
            }
            let (lo, hi) = s.mesh.bounds();
            let radius = lo.abs().max(hi.abs()).length();
            let tris = s.mesh.triangle_count();
            let max_dist = if s.name.contains("grass") || s.name.contains("seagrass") {
                160.0
            } else if tris < 40 {
                250.0
            } else if s.name.contains("fish") || s.name.contains("reef") {
                600.0
            } else {
                f32::MAX
            };
            sets.push(GpuSet { mesh: upload_mesh(&device, &s.mesh, &s.name), instances: s.instances.clone(), radius, max_dist, casts_shadow: s.casts_shadow || !s.name.contains("grass") });
        }
        let identity_inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("identity instance"),
            contents: bytemuck::bytes_of(&InstanceRaw::identity()),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let t = &lay.tunnel;
        let d0 = t.domes.first().copied().unwrap_or(Vec3::splat(1e6));
        let d1 = t.domes.get(1).copied().unwrap_or(Vec3::splat(1e6));
        let falls_fx = if std::env::var("FALLS_LEGACY").is_ok() {
            None
        } else {
            match crate::falls_fx::FallsFx::new(&device, &queue, lay, HDR) {
                Ok(f) => Some(f),
                Err(e) => {
                    eprintln!("[render] FluidFlux falls unavailable ({e}); using curtain fallback");
                    None
                }
            }
        };
        Self {
            falls_fx,
            height_view: height_tex.create_view(&Default::default()),
            masks_view: masks_tex.create_view(&Default::default()),
            atlas_view: atlas_tex.create_view(&Default::default()),
            rock_alb_view: array_view(&rock_alb_tex),
            rock_dat_view: array_view(&rock_dat_tex),
            ground_alb_view: array_view(&ground_alb_tex),
            ground_dat_view: array_view(&ground_dat_tex),
            sampler_repeat,
            shadow_view: shadow_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            shadow_layers: [0, 1].map(|l| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..Default::default() })
            }),
            dummy_depth_view: dummy_depth.create_view(&Default::default()),
            dummy_depth_array: dummy_depth.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            globals_near,
            sampler_linear,
            sampler_clamp,
            sampler_shadow,
            globals,
            bgl,
            post_bgl,
            p_sky,
            p_terrain,
            p_terrain_shadow,
            p_object,
            p_object_shadow,
            p_water,
            ocean: sea_ocean,
            p_glass,
            p_falls,
            p_mist,
            p_medium,
            p_ao,
            p_bright,
            p_blur_h,
            p_blur_v,
            p_final,
            terrain,
            statics,
            glass,
            inland_water,
            falls,
            mist,
            sets,
            identity_inst,
            tunnel: [t.center.x, t.center.y, t.rx, t.rz],
            tunnel2: [t.y, t.radius - 0.15, t.dome_radius - 0.3, 0.0],
            domes: [d0.extend(0.0).to_array(), d1.extend(0.0).to_array()],
            device,
            queue,
        }
    }

    fn tex2d(&self, label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn main_bg(&self, shadow: &wgpu::TextureView, scene: &wgpu::TextureView, scene_depth: &wgpu::TextureView) -> wgpu::BindGroup {
        self.main_bg_with(&self.globals, shadow, scene, scene_depth)
    }

    fn main_bg_with(&self, globals: &wgpu::Buffer, shadow: &wgpu::TextureView, scene: &wgpu::TextureView, scene_depth: &wgpu::TextureView) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(&self.height_view) },
                wgpu::BindGroupEntry { binding: 2, resource: R::TextureView(&self.masks_view) },
                wgpu::BindGroupEntry { binding: 3, resource: R::TextureView(&self.atlas_view) },
                wgpu::BindGroupEntry { binding: 4, resource: R::Sampler(&self.sampler_linear) },
                wgpu::BindGroupEntry { binding: 5, resource: R::TextureView(shadow) },
                wgpu::BindGroupEntry { binding: 6, resource: R::Sampler(&self.sampler_shadow) },
                wgpu::BindGroupEntry { binding: 7, resource: R::TextureView(scene) },
                wgpu::BindGroupEntry { binding: 8, resource: R::TextureView(scene_depth) },
                wgpu::BindGroupEntry { binding: 9, resource: R::Sampler(&self.sampler_clamp) },
                wgpu::BindGroupEntry { binding: 10, resource: R::TextureView(&self.rock_alb_view) },
                wgpu::BindGroupEntry { binding: 11, resource: R::TextureView(&self.rock_dat_view) },
                wgpu::BindGroupEntry { binding: 12, resource: R::Sampler(&self.sampler_repeat) },
                wgpu::BindGroupEntry { binding: 13, resource: R::TextureView(&self.ground_alb_view) },
                wgpu::BindGroupEntry { binding: 14, resource: R::TextureView(&self.ground_dat_view) },
            ],
        })
    }

    fn post_bg(&self, a: &wgpu::TextureView, d: &wgpu::TextureView, b: &wgpu::TextureView, d2: &wgpu::TextureView) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: R::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(d) },
                wgpu::BindGroupEntry { binding: 2, resource: R::TextureView(b) },
                wgpu::BindGroupEntry { binding: 3, resource: R::TextureView(d2) },
            ],
        })
    }

    /// Render a view to an RGBA8 image of `width` x `height` with `ss`x supersampling.
    pub fn render(&self, view: &View, width: u32, height: u32, ss: f32) -> image::RgbaImage {
        let iw = ((width as f32) * ss).round() as u32;
        let ih = ((height as f32) * ss).round() as u32;
        let out = self.tex2d("out", width, height, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        self.render_to(view, &out.create_view(&Default::default()), iw, ih, width, height);
        self.readback(&out, width, height)
    }

    /// Render into an output view (OUT format, `ow` x `oh`), internal resolution `iw` x `ih`.
    pub fn render_to(&self, view: &View, out_view: &wgpu::TextureView, iw: u32, ih: u32, ow: u32, oh: u32) {
        let usage_rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let hdr = self.tex2d("hdr", iw, ih, HDR, usage_rt);
        let hdr2 = self.tex2d("hdr2", iw, ih, HDR, usage_rt);
        let depth = self.tex2d("depth", iw, ih, DEPTH, usage_rt);
        let scene_c = self.tex2d("scene copy", iw, ih, HDR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let scene_d = self.tex2d("scene depth copy", iw, ih, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT);
        let opaque_d = self.tex2d("opaque depth", iw, ih, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let v_opaque_d = opaque_d.create_view(&Default::default());
        let (bw, bh) = ((iw / 4).max(1), (ih / 4).max(1));
        let bloom1 = self.tex2d("bloom1", bw, bh, HDR, usage_rt);
        let bloom2 = self.tex2d("bloom2", bw, bh, HDR, usage_rt);
        let v_hdr = hdr.create_view(&Default::default());
        let v_hdr2 = hdr2.create_view(&Default::default());
        let v_depth = depth.create_view(&Default::default());
        let v_scene_c = scene_c.create_view(&Default::default());
        let v_scene_d = scene_d.create_view(&Default::default());
        let v_b1 = bloom1.create_view(&Default::default());
        let v_b2 = bloom2.create_view(&Default::default());

        // ---- camera
        let aspect = iw as f32 / ih as f32;
        let near = 0.25;
        let proj = Mat4::perspective_infinite_reverse_rh(view.fov_deg.to_radians(), aspect, near);
        let viewm = Mat4::look_at_rh(view.eye, view.target, Vec3::Y);
        let vp = proj * viewm;
        let sun = sun_dir();
        let r = view.shadow_radius;
        let light_view = Mat4::look_at_rh(view.shadow_center + sun * r * 3.0, view.shadow_center, Vec3::Y);
        let light_proj = Mat4::orthographic_rh(-r, r, -r, r, 0.0, r * 6.0);
        let shadow_mat = light_proj * light_view;
        // near cascade: a tight map in front of the camera (close-ups get
        // crisp contact-scale shadows; the wide map still covers the island)
        let fwd = (view.target - view.eye).normalize();
        let near_r = (r * 0.42).clamp(28.0, 150.0);
        let t_ground = if fwd.y < -0.01 { (view.eye.y - view.shadow_center.y.max(0.0)) / -fwd.y } else { f32::MAX };
        let near_center = view.eye + fwd * (near_r * 0.85).min(t_ground.max(near_r * 0.3));
        // snap to whole texels so the cascade does not swim
        let near_texel = 2.0 * near_r / SHADOW_SIZE as f32;
        let near_back = (near_r * 3.0).max(450.0);
        let near_view = Mat4::look_at_rh(near_center + sun * near_back, near_center, Vec3::Y);
        let nc = near_view.transform_point3(near_center);
        let snap = Vec3::new((nc.x / near_texel).round() * near_texel - nc.x, (nc.y / near_texel).round() * near_texel - nc.y, 0.0);
        let near_view = Mat4::from_translation(snap) * near_view;
        let near_proj = Mat4::orthographic_rh(-near_r, near_r, -near_r, near_r, 0.0, near_back + near_r * 3.0);
        let shadow_near = near_proj * near_view;
        // the near map only pays off when it is much finer than the wide one
        // and only when it lands near the ground (aerials keep the wide map)
        let near_on = near_r < r * 0.75 && near_center.y - view.shadow_center.y.max(0.0) < near_r * 0.8 && std::env::var("POST_NO_NEAR").is_err();
        let g = Globals {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            shadow_mat: shadow_mat.to_cols_array_2d(),
            cam_pos: view.eye.extend(view.time).to_array(),
            sun_dir: sun.extend(5.2).to_array(),
            sun_color: [1.0, 0.93, 0.83, view.exposure * EXPOSURE_AGX],
            screen: [iw as f32, ih as f32, 1.0 / iw as f32, 1.0 / ih as f32],
            params: [near, 0.00006, 0.42, 1.0],
            tunnel: self.tunnel,
            tunnel2: [self.tunnel2[0], self.tunnel2[1], self.tunnel2[2], 2.0 * r / SHADOW_SIZE as f32],
            dome0: self.domes[0],
            dome1: self.domes[1],
            extent: [EXT_X, EXT_Z, CELL, 0.0],
            grade: [1.2, 1.1, 0.5, 0.0],
            shadow_near: shadow_near.to_cols_array_2d(),
            // depth bias in NDC: ~2.5 texels of the near map, wide map as before
            cascade: [near_texel, near_texel * 2.5 / (near_back + near_r * 3.0), 0.0004, if near_on { 1.0 } else { 0.0 }],
            post: if std::env::var("POST_NO_AO").is_ok() { [0.0, 0.0, 0.0, 0.55] } else { [1.0, 1.0, 0.35, 0.55] },
            lens: [0.0012, 0.14, 0.006, 0.13],
            atmo: [0.00008, 0.000055, -0.03, 0.05],
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));
        let g_near = Globals { shadow_mat: shadow_near.to_cols_array_2d(), ..g };
        self.queue.write_buffer(&self.globals_near, 0, bytemuck::bytes_of(&g_near));

        // ---- per-view instance culling
        let cos_half = ((view.fov_deg.to_radians() * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan().cos();
        let mut inst_bufs: Vec<(usize, wgpu::Buffer, u32, wgpu::Buffer, u32)> = Vec::new();
        let mut near_bufs: Vec<(usize, wgpu::Buffer, u32)> = Vec::new();
        for (k, s) in self.sets.iter().enumerate() {
            let mut vis: Vec<InstanceRaw> = Vec::new();
            let mut shadow: Vec<InstanceRaw> = Vec::new();
            let mut near: Vec<InstanceRaw> = Vec::new();
            for inst in &s.instances {
                let rad = s.radius * inst.scale.max_element();
                let d = inst.pos - view.eye;
                let dist = d.length();
                let raw = InstanceRaw::from(inst);
                let in_view = dist < s.max_dist + rad && (dist < rad * 2.0 + 2.0 || d.dot(fwd) / dist > (cos_half.acos() + (rad / dist).min(1.0).asin()).min(3.1).cos());
                if in_view {
                    vis.push(raw);
                }
                if s.casts_shadow && Vec2::new(inst.pos.x - view.shadow_center.x, inst.pos.z - view.shadow_center.z).length() < r + rad && dist < s.max_dist.min(r * 2.5) {
                    shadow.push(raw);
                }
                if near_on && s.casts_shadow && dist < s.max_dist + rad {
                    let q = shadow_near.project_point3(inst.pos);
                    let m = 1.0 + rad / near_r;
                    if q.x.abs() < m && q.y.abs() < m && q.z < 1.0 + rad / near_back {
                        near.push(raw);
                    }
                }
            }
            let mk = |v: &Vec<InstanceRaw>| {
                let data: &[InstanceRaw] = if v.is_empty() { std::slice::from_ref(&IDENT) } else { v };
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(data), usage: wgpu::BufferUsages::VERTEX })
            };
            inst_bufs.push((k, mk(&vis), vis.len() as u32, mk(&shadow), shadow.len() as u32));
            if !near.is_empty() {
                near_bufs.push((k, mk(&near), near.len() as u32));
            }
        }

        let falls_frame = self.falls_fx.as_ref().map(|fx| {
            let t = std::time::Instant::now();
            let ff = fx.prepare(&self.device, &self.queue, viewm, view.fov_deg, view.eye, view.time, iw, ih, near, &v_depth, (&self.shadow_layers[0], &self.sampler_shadow, shadow_mat));
            eprintln!("[render] falls fx prepare {:?}", t.elapsed());
            (fx, ff)
        });
        let bg_shadowpass = self.main_bg(&self.dummy_depth_array, &v_scene_c, &v_scene_d);
        let bg_shadow_near = self.main_bg_with(&self.globals_near, &self.dummy_depth_array, &v_scene_c, &v_scene_d);
        let bg_main = self.main_bg(&self.shadow_view, &v_scene_c, &v_scene_d);
        let mut enc = self.device.create_command_encoder(&Default::default());
        // ---- shadow
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layers[0],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &bg_shadowpass, &[]);
            rp.set_pipeline(&self.p_terrain_shadow);
            rp.set_vertex_buffer(0, self.terrain.vb.slice(..));
            rp.set_index_buffer(self.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.terrain.count, 0, 0..1);
            rp.set_pipeline(&self.p_object_shadow);
            for m in &self.statics {
                draw(&mut rp, m, &self.identity_inst, 1);
            }
            for (k, _, _, buf, n) in &inst_bufs {
                if *n > 0 {
                    draw(&mut rp, &self.sets[*k].mesh, buf, *n);
                }
            }
        }
        // ---- near shadow cascade
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow near"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layers[1],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if near_on {
                rp.set_bind_group(0, &bg_shadow_near, &[]);
                rp.set_pipeline(&self.p_terrain_shadow);
                rp.set_vertex_buffer(0, self.terrain.vb.slice(..));
                rp.set_index_buffer(self.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.terrain.count, 0, 0..1);
                rp.set_pipeline(&self.p_object_shadow);
                for m in &self.statics {
                    draw(&mut rp, m, &self.identity_inst, 1);
                }
                for (k, buf, n) in &near_bufs {
                    draw(&mut rp, &self.sets[*k].mesh, buf, *n);
                }
            }
        }
        // ---- opaque
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &v_hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &bg_main, &[]);
            rp.set_pipeline(&self.p_sky);
            rp.draw(0..3, 0..1);
            rp.set_pipeline(&self.p_terrain);
            rp.set_vertex_buffer(0, self.terrain.vb.slice(..));
            rp.set_index_buffer(self.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.terrain.count, 0, 0..1);
            rp.set_pipeline(&self.p_object);
            for m in &self.statics {
                draw(&mut rp, m, &self.identity_inst, 1);
            }
            for (k, buf, n, _, _) in &inst_bufs {
                if *n > 0 {
                    draw(&mut rp, &self.sets[*k].mesh, buf, *n);
                }
            }
        }
        copy_tex(&mut enc, &hdr, &scene_c, iw, ih);
        copy_tex(&mut enc, &depth, &scene_d, iw, ih);
        copy_tex(&mut enc, &depth, &opaque_d, iw, ih);
        // ---- glass, falls, mist
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &v_hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &bg_main, &[]);
            rp.set_pipeline(&self.p_glass);
            draw1(&mut rp, &self.glass);
            if self.falls_fx.is_none() {
                rp.set_pipeline(&self.p_falls);
                draw1(&mut rp, &self.falls);
                rp.set_pipeline(&self.p_mist);
                draw1(&mut rp, &self.mist);
            }
        }
        copy_tex(&mut enc, &hdr, &scene_c, iw, ih);
        // ---- water (IFFT ocean stepped deterministically to the view time)
        self.ocean.step_to(&self.device, &self.queue, view.time);
        let bg_ocean = self.ocean.bind_group(&self.device);
        let sea = build_sea(view.eye);
        let sea_gpu = upload_mesh(&self.device, &sea, "sea");
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &v_hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &bg_main, &[]);
            rp.set_bind_group(1, &bg_ocean, &[]);
            rp.set_pipeline(&self.p_water);
            draw1(&mut rp, &sea_gpu);
            draw1(&mut rp, &self.inland_water);
        }
        // ---- FluidFlux falls: glassy nappe, droplet streaks, spray volume (after the
        // water so the pool surface occludes what is under it and splashes sit on top)
        if let Some((fx, ff)) = &falls_frame {
            copy_tex(&mut enc, &hdr, &scene_c, iw, ih);
            copy_tex(&mut enc, &depth, &scene_d, iw, ih);
            fx.encode_nappe(ff, &self.device, &self.queue, &mut enc, &v_scene_c, &v_hdr);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("falls body + mist"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &v_hdr,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &v_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(0, &bg_main, &[]);
                // Gemini's FluidFlux look: clear poured-glass nappe only. The old
                // white curtain + billboard mist are kept only on request.
                if std::env::var("FALLS_CURTAIN").is_ok() {
                    rp.set_pipeline(&self.p_falls);
                    draw1(&mut rp, &self.falls);
                    rp.set_pipeline(&self.p_mist);
                    draw1(&mut rp, &self.mist);
                }
            }
            fx.encode_spray(ff, &self.device, &self.queue, &mut enc, &v_hdr);
        }
        // ---- Hyper GTAO/SSGI + contact shadows: hdr -> hdr2
        let dummy_b = &v_b2;
        let bg_ao = self.post_bg(&v_hdr, &v_depth, dummy_b, &v_opaque_d);
        fullscreen(&mut enc, &v_hdr2, &self.p_ao, &bg_main, &bg_ao);
        // ---- underwater medium: hdr2 -> hdr
        let bg_med = self.post_bg(&v_hdr2, &v_depth, dummy_b, &self.dummy_depth_view);
        fullscreen(&mut enc, &v_hdr, &self.p_medium, &bg_main, &bg_med);
        // ---- bloom
        let bg_br = self.post_bg(&v_hdr, &self.dummy_depth_view, dummy_b, &self.dummy_depth_view);
        fullscreen(&mut enc, &v_b1, &self.p_bright, &bg_main, &bg_br);
        let bg_h = self.post_bg(&v_b1, &self.dummy_depth_view, &v_hdr2, &self.dummy_depth_view);
        fullscreen(&mut enc, &v_b2, &self.p_blur_h, &bg_main, &bg_h);
        let bg_v = self.post_bg(&v_b2, &self.dummy_depth_view, &v_hdr2, &self.dummy_depth_view);
        fullscreen(&mut enc, &v_b1, &self.p_blur_v, &bg_main, &bg_v);
        // ---- Fernbank grade (AgX, CAS, aerial perspective, god rays, lens)
        let bg_f = self.post_bg(&v_hdr, &v_depth, &v_b1, &self.dummy_depth_view);
        let _ = (ow, oh);
        fullscreen(&mut enc, out_view, &self.p_final, &bg_main, &bg_f);
        self.queue.submit([enc.finish()]);
    }

    fn readback(&self, tex: &wgpu::Texture, w: u32, h: u32) -> image::RgbaImage {
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let _ = rx.recv();
        let data = slice.get_mapped_range().expect("map");
        let mut img = image::RgbaImage::new(w, h);
        for y in 0..h {
            let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize];
            img.as_mut()[(y * w * 4) as usize..((y + 1) * w * 4) as usize].copy_from_slice(row);
        }
        drop(data);
        buf.unmap();
        img
    }
}

const IDENT: InstanceRaw = InstanceRaw {
    m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    n: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    tint: [1.0, 1.0, 1.0, 0.0],
};

pub fn sun_dir() -> Vec3 {
    // late-morning sun from the south-east-ish, ~42 deg up
    let az = 48f32.to_radians();
    let el = 38f32.to_radians();
    Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos()).normalize()
}

fn draw(rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, n: u32) {
    if m.count == 0 {
        return;
    }
    rp.set_vertex_buffer(0, m.vb.slice(..));
    rp.set_vertex_buffer(1, inst.slice(..));
    rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
    rp.draw_indexed(0..m.count, 0, 0..n);
}

fn draw1(rp: &mut wgpu::RenderPass, m: &GpuMesh) {
    if m.count == 0 {
        return;
    }
    rp.set_vertex_buffer(0, m.vb.slice(..));
    rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
    rp.draw_indexed(0..m.count, 0, 0..1);
}

fn copy_tex(enc: &mut wgpu::CommandEncoder, a: &wgpu::Texture, b: &wgpu::Texture, w: u32, h: u32) {
    enc.copy_texture_to_texture(a.as_image_copy(), b.as_image_copy(), wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
}

fn fullscreen(enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, p: &wgpu::RenderPipeline, bg0: &wgpu::BindGroup, bg1: &wgpu::BindGroup) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    rp.set_pipeline(p);
    rp.set_bind_group(0, bg0, &[]);
    rp.set_bind_group(1, bg1, &[]);
    rp.draw(0..3, 0..1);
}

/// Radial sea grid centred under the camera, out to the horizon. Rings are
/// spaced so cells stay roughly square (dense near the eye for the IFFT
/// displacement); `aux` carries the local cell size so the vertex shader can
/// pick a Nyquist-safe mip of the displacement cascades.
fn build_sea(eye: Vec3) -> Mesh {
    let mut m = Mesh::new();
    let seg = 640usize;
    let ang = std::f32::consts::TAU / seg as f32;
    let mut r = 0.0f32;
    let r0 = 0.25f32.max(eye.y.abs() * 0.0025);
    let c = Vec2::new(eye.x, eye.z);
    let center = m.vertices.len() as u32;
    let mk = |pos: Vec3, cell: f32| Vertex { pos: pos.to_array(), normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [1.0; 4], mat: 100, aux: cell, wind: 0.0, ao: 1.0 };
    m.vertices.push(mk(Vec3::new(c.x, 0.0, c.y), r0));
    let mut prev: Option<u32> = None;
    while r < 40000.0 {
        // near-square cells: radial step ~2.2x the arc step, never below r0
        let dr = r0.max(r * ang * 2.2);
        r += dr;
        let base = m.vertices.len() as u32;
        let cell = dr.max(r * ang);
        for k in 0..seg {
            let a = k as f32 * ang;
            m.vertices.push(mk(Vec3::new(c.x + a.cos() * r, 0.0, c.y + a.sin() * r), cell));
        }
        for k in 0..seg as u32 {
            let k1 = (k + 1) % seg as u32;
            match prev {
                None => m.tri(center, base + k1, base + k),
                Some(p) => m.quad_idx(p + k, p + k1, base + k1, base + k),
            }
        }
        prev = Some(base);
    }
    m
}

/// Mist billboards at the foot of the falls (pos = centre, uv = corner, aux = size, wind = seed).
fn build_mist(scene: &Scene) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = crate::mesh::Rng::new(77);
    let side = crate::scene::side_falls(&scene.layout);
    for (k, f) in scene.layout.falls.iter().chain(side.iter()).enumerate() {
        let main = k < scene.layout.falls.len();
        let count = if main { 44 } else { 8 };
        for j in 0..count {
            // low, dense spray at the foot plus a few tall plumes drifting up the face
            let tall = main && j % 5 == 0;
            let c = f.foot + Vec3::new(rng.range(-f.width, f.width), if tall { rng.range(6.0, 22.0) } else { rng.range(0.0, 6.0) }, rng.range(-1.0, if main { 16.0 } else { 4.0 }));
            let size = if main { rng.range(5.0, 13.0) } else { rng.range(2.0, 4.5) };
            let seed = rng.f();
            let base = m.vertices.len() as u32;
            for (u, v) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                m.vertices.push(Vertex { pos: c.to_array(), normal: [0.0, 1.0, 0.0], uv: [u, v], color: [1.0; 4], mat: 0, aux: size, wind: seed, ao: 1.0 });
            }
            m.quad_idx(base, base + 1, base + 2, base + 3);
        }
    }
    let _ = Vec4::ZERO;
    m
}
