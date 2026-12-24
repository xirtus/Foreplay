// SPDX-License-Identifier: MPL-2.0
//! Draws a [`Scene`] of placed pieces to pictures: sun, sky light with real shadows, and a
//! finishing pass. Shared by the building examples; each brings its own scene and materials.

use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_flame::gas::{Gas, Nature, Puff, Room, Solid};
use foreplay_tessera_scatter::{
    SHADOW_FORMAT, ScatterCamera, ScatterInstance, ScatterLight, ScatterOptions, ScatterOutput, ScatterPrototype, ScatterRenderer, SunShadow, Sway, Wind, camera, select_cpu,
};
use foreplay_veil::{Drawn, Look, Shot, Veil};

use crate::house::Scene;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SKY: &str = include_str!("sky.wgsl");
const POST: &str = include_str!("post.wgsl");
const AIR: &str = include_str!("air.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const SUN_DIR: [f32; 3] = [-0.690, 0.485, 0.537];
pub const SUN_COLOR: [f32; 3] = [6.0, 4.5, 3.05];

fn invert(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    bevy_math::DMat4::from_cols_array_2d(&m.map(|c| c.map(f64::from))).inverse().as_mat4().to_cols_array_2d()
}

pub struct View {
    pub name: &'static str,
    pub cam: ScatterCamera,
    /// Centre and half width of the sun map.
    pub sun: ([f32; 3], f32),
    /// How far above and below the sun map things still cast shadows.
    pub reach: f32,
    pub exposure: f32,
}

/// `rise` slides the picture up like a view camera, so walls stay upright.
pub fn look(size: (u32, u32), eye: [f32; 3], target: [f32; 3], fov: f32, rise: f32, near: f32, far: f32) -> ScatterCamera {
    let mut c = camera::look_at(eye, target, fov.to_radians(), size.0, size.1, near, far);
    for col in &mut c.view_proj {
        col[1] -= rise * col[3];
    }
    c
}

/// `--view NAME --size WxH --samples S --out DIR`, the same for every building example.
pub struct Options {
    pub size: (u32, u32),
    pub samples: u32,
    pub out: PathBuf,
    pub view: String,
}

impl Options {
    pub fn from_args(out: &str) -> Res<Self> {
        let mut o = Self { size: (1920, 1200), samples: 2, out: PathBuf::from(out), view: "all".to_owned() };
        let mut it = std::env::args().skip(1);
        while let Some(k) = it.next() {
            let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
            match k.as_str() {
                "--size" => {
                    let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                    o.size = (w.parse()?, h.parse()?);
                }
                "--samples" => o.samples = v.parse::<u32>()?.clamp(1, 4),
                "--out" => o.out = v.into(),
                "--view" => o.view = v,
                _ => return Err(format!("unknown option {k}").into()),
            }
        }
        std::fs::create_dir_all(&o.out)?;
        Ok(o)
    }
}

/// How finely light and picture are worked out.
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub size: (u32, u32),
    /// Samples along each side of a pixel.
    pub samples: u32,
    pub sun_size: u32,
    pub sky_views: u32,
    pub sky_size: u32,
    /// Halvings of detail for the sky maps.
    pub sky_bias: f32,
}

impl Quality {
    pub fn still(size: (u32, u32), samples: u32) -> Self {
        Self { size, samples, sun_size: 8192, sky_views: 24, sky_size: 2048, sky_bias: 2.0 }
    }
}

/// The sun of one picture. `drift` moves the clouds.
#[derive(Clone, Copy, Debug)]
pub struct Sun {
    pub dir: [f32; 3],
    pub color: [f32; 3],
    pub drift: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self { dir: SUN_DIR, color: SUN_COLOR, drift: 0.0 }
    }
}

/// Dust in a box of air for one picture: three volumes of 4 bytes a cell, one after the other.
#[allow(dead_code)]
pub struct Haze<'a> {
    pub cells: [u32; 3],
    pub lo: [f32; 3],
    pub cell: f32,
    pub bytes: &'a [u8],
    /// Extinction for each metre of a full texel, and weight of the second set of noise coordinates.
    pub full: f32,
    pub second: f32,
}

struct AirPass {
    pipeline: wgpu::RenderPipeline,
    volumes: [wgpu::Texture; 3],
    bind: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    view: wgpu::TextureView,
    size: (u32, u32),
    /// Corner and size of the box, with the two numbers of the haze.
    place: [f32; 8],
}

/// Moving gas, and how it is drawn.
struct Smoke {
    gas: Gas,
    veil: Veil,
    drawn: Drawn,
    view: wgpu::TextureView,
    /// Seconds since something last came into it.
    still: f32,
}

/// A window that pictures go straight to.
struct Screen {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    post: wgpu::RenderPipeline,
}

/// Everything that stays from picture to picture.
pub struct Renderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    screen: Option<Screen>,
    q: Quality,
    thick: f32,
    /// 0 draws the low evening sun's sky and air, 1 a clear day over a city.
    pub day: f32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scatter: ScatterRenderer,
    sun_view: wgpu::TextureView,
    sky_layers: Vec<wgpu::TextureView>,
    env_buf: wgpu::Buffer,
    env_bind: wgpu::BindGroup,
    scene: wgpu::TextureView,
    normals: wgpu::TextureView,
    depth: wgpu::TextureView,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    post_buf: wgpu::Buffer,
    post: wgpu::RenderPipeline,
    post_bind: wgpu::BindGroup,
    air: Option<AirPass>,
    smoke: Option<Smoke>,
    readback: wgpu::Buffer,
    dirs: Vec<[f32; 3]>,
    /// How much dust lies on the ground, 0 to 1, for materials that ask.
    pub dusty: f32,
}

/// Pictures for a material: layers of one size, 8 bits a channel, colour in sRGB. The material
/// finds the first at `@group(3)`, a `texture_2d_array<f32>` at binding 4 and its sampler at 5, the
/// next at 6 and 7 and so on.
#[allow(dead_code)]
pub struct Pages {
    pub size: [u32; 2],
    /// Repeats up and down instead of ending at its edges.
    pub endless: bool,
    /// For each layer its halvings, the full size first.
    pub layers: Vec<Vec<Vec<u8>>>,
}

impl Renderer {
    /// As [`Self::with_pages`], for materials that need no pictures.
    #[allow(dead_code)]
    pub fn new(protos: &[ScatterPrototype], instances: &[ScatterInstance], room: &[u32], material: &str, q: Quality) -> Res<Self> {
        Self::with_pages(protos, instances, room, material, q, &[])
    }

    /// `material` is WGSL like `material.wgsl`. `room[p]` is the most copies of shape `p` that
    /// [`Self::instances`] will ever ask for, if that is more than `instances` holds.
    pub fn with_pages(protos: &[ScatterPrototype], instances: &[ScatterInstance], room: &[u32], material: &str, q: Quality, pages: &[&Pages]) -> Res<Self> {
        let (w, h) = q.size;
        let samples = q.samples;
        let (sw, sh) = (w * samples, h * samples);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let info = adapter.get_info();
        println!("drawing on {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() }))?;
        let depth_tex = |size: u32, layers: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHADOW_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let (sun_tex, sky_tex) = (depth_tex(q.sun_size, 1), depth_tex(q.sky_size, q.sky_views));
        let sun_view = sun_tex.create_view(&Default::default());
        let sky_array = sky_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sky_layers: Vec<_> = (0..q.sky_views)
            .map(|i| {
                sky_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let map = |view_dimension| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension, multisampled: false };
        let mut slots = vec![
            entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            entry(1, map(wgpu::TextureViewDimension::D2)),
            entry(2, map(wgpu::TextureViewDimension::D2Array)),
            entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
        ];
        let paper: Vec<_> = pages.iter().zip((4..).step_by(2)).map(|(p, slot)| {
            let size = wgpu::Extent3d { width: p.size[0], height: p.size[1], depth_or_array_layers: p.layers.len() as u32 };
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pages"),
                size,
                mip_level_count: p.layers[0].len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (z, layer) in p.layers.iter().enumerate() {
                for (level, bytes) in layer.iter().enumerate() {
                    let [w, h] = p.size.map(|n| (n >> level).max(1));
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: level as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: z as u32 }, aspect: wgpu::TextureAspect::All },
                        bytes,
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
                        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    );
                }
            }
            slots.push(entry(slot, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }));
            slots.push(entry(slot + 1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)));
            let smooth = device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 8,
                address_mode_v: if p.endless { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge },
                ..Default::default()
            });
            (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }), smooth)
        }).collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("env"), entries: &slots });
        let uniform = |size: u64| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let env_buf = uniform(64 + u64::from(q.sky_views) * 80 + 64 * 16 + 64);
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let mut bound_env = vec![
            wgpu::BindGroupEntry { binding: 0, resource: env_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sun_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sky_array) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&cmp) },
        ];
        for ((view, smooth), slot) in paper.iter().zip((4..).step_by(2)) {
            bound_env.push(wgpu::BindGroupEntry { binding: slot, resource: wgpu::BindingResource::TextureView(view) });
            bound_env.push(wgpu::BindGroupEntry { binding: slot + 1, resource: wgpu::BindingResource::Sampler(smooth) });
        }
        let env_bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("env"), layout: &layout, entries: &bound_env });
        let (n, sky_size) = (q.sky_views, q.sky_size);
        let shader = format!("const SKY_VIEWS = {n}; const SKY_VIEWS_U = {n}u; const SKY_SIZE = {sky_size}.0;\n{SKY}\n{material}");
        let mut sc = ScatterRenderer::with_options(&device, protos, &shader, &ScatterOptions {
            output: ScatterOutput::GBuffer(&[HDR, HDR]),
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth_view_format: SHADOW_FORMAT,
            depth_views: 1 + q.sky_views,
            extra_layout: Some(&layout),
        })?;
        sc.set_instances_with_room(&device, instances, room)?;

        let tex = |w: u32, h: u32, format, extra: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
                view_formats: &[],
            })
        };
        let bound = wgpu::TextureUsages::TEXTURE_BINDING;
        let scene = tex(sw, sh, HDR, bound).create_view(&Default::default());
        let normals = tex(sw, sh, HDR, bound).create_view(&Default::default());
        let depth = tex(sw, sh, wgpu::TextureFormat::Depth32Float, bound).create_view(&Default::default());
        let out_tex = tex(w, h, OUT, wgpu::TextureUsages::COPY_SRC);
        let out_view = out_tex.create_view(&Default::default());
        let post_buf = uniform(208);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(format!("{SKY}\n{POST}").into()) });
        let post = post_pipeline(&device, &module, OUT);
        let clear = tex(1, 1, HDR, bound).create_view(&Default::default());
        let post_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &post.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: post_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&scene) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&normals) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&clear) },
            ],
        });
        let bpr = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        // sky directions, evenly over the half dome
        let dirs: Vec<[f32; 3]> = (0..q.sky_views)
            .map(|i| {
                let y = 0.04 + 0.94 * (i as f32 + 0.5) / q.sky_views as f32;
                let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963_2 + 0.4);
                [r * a.cos(), y, r * a.sin()]
            })
            .collect();
        Ok(Self { instance, adapter, screen: None, q, thick: 0.0018, day: 0.0, device, queue, scatter: sc, sun_view, sky_layers, env_buf, env_bind, scene, normals, depth, out_tex, out_view, post_buf, post, post_bind, air: None, smoke: None, readback, dirs, dusty: 0.0 })
    }

    /// Replaces the instances from number `first` on.
    #[allow(dead_code)]
    pub fn instances(&self, first: usize, instances: &[ScatterInstance]) -> Res<()> {
        Ok(self.scatter.move_instances(&self.queue, first as u32, instances)?)
    }

    /// Bends a shape: new vertices for its finest form.
    #[allow(dead_code)]
    pub fn reshape(&self, proto: u32, vertices: &[foreplay_tessera_scatter::ScatterVertex]) -> Res<()> {
        Ok(self.scatter.reshape(&self.queue, proto, 0, vertices)?)
    }

    /// How fast far things fade into the light of the sky, per metre. 0.0018 suits a street; far
    /// views over a city want about 0.0004.
    #[allow(dead_code)]
    pub fn distance_haze(&mut self, per_metre: f32) {
        self.thick = per_metre;
    }

    #[allow(dead_code)]
    pub fn wind(&mut self, wind: Wind, sway: &[Sway]) -> Res<()> {
        self.scatter.set_wind(wind);
        Ok(self.scatter.set_sway(&self.queue, sway)?)
    }

    fn air_pass(&self, cells: [u32; 3]) -> AirPass {
        let d = &self.device;
        let volume = |n: [u32; 3], format, bytes: &[u8]| {
            let size = wgpu::Extent3d { width: n[0], height: n[1], depth_or_array_layers: n[2] };
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("dust"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            if !bytes.is_empty() {
                self.queue.write_texture(t.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n[0]), rows_per_image: Some(n[1]) }, size);
            }
            t
        };
        let volumes = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba8Snorm, wgpu::TextureFormat::Rgba8Snorm].map(|f| volume(cells, f, &[]));
        let noise = volume([64; 3], wgpu::TextureFormat::R8Unorm, &billows(64));
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("air"), source: wgpu::ShaderSource::Wgsl(format!("{SKY}\n{AIR}").into()) });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("air"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_air"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_dust"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 208, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sampler = |address, compare| {
            d.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare,
                ..Default::default()
            })
        };
        let edge = wgpu::AddressMode::ClampToEdge;
        let (clamped, tiled, cmp) = (sampler(edge, None), sampler(wgpu::AddressMode::Repeat, None), sampler(edge, Some(wgpu::CompareFunction::LessEqual)));
        let views: Vec<_> = volumes.iter().chain([&noise]).map(|t| t.create_view(&Default::default())).collect();
        let size = (self.q.size.0.div_ceil(2), self.q.size.1.div_ceil(2));
        let view = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("air"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.depth) },
        ];
        entries.extend((2..).zip(&views).map(|(binding, v)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }));
        entries.extend([
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&clamped) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&tiled) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.sun_view) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&cmp) },
        ]);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("air"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        AirPass { pipeline, volumes, bind, uniform, view, size, place: [0.0; 8] }
    }

    /// Lays a picture of dust or smoke over the pictures from now on.
    fn see_through(&mut self, view: &wgpu::TextureView) {
        self.post_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &self.post.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.post_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.scene) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.normals) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) },
            ],
        });
    }

    /// Air that carries flames, smoke and dust in a part of the scene. Takes the place of
    /// [`Self::haze`].
    #[allow(dead_code)]
    pub fn breathe(&mut self, room: Room, nature: Nature) {
        let (w, h) = self.q.size;
        let veil = Veil::new(&self.device, &self.queue, HDR);
        let mut gas = Gas::new(&self.device, room);
        gas.nature = nature;
        let view = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("smoke"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        self.see_through(&view);
        self.air = None;
        self.smoke = Some(Smoke { drawn: veil.drawn(&self.device, gas.room().cells), gas, veil, view, still: 0.0 });
    }

    /// What stands in the way of the gas.
    #[allow(dead_code)]
    pub fn walls(&mut self, solids: &[Solid]) {
        if let Some(s) = &mut self.smoke {
            s.gas.set_solids(&self.queue, solids);
        }
    }

    /// Lets all flames, smoke and dust vanish.
    #[allow(dead_code)]
    pub fn clear_air(&mut self) {
        if let Some(s) = &mut self.smoke {
            s.gas.move_to(s.gas.room().origin);
            s.still = 0.0;
        }
    }

    /// Moves the gas on. When nothing has come into it for a while it rests.
    #[allow(dead_code)]
    pub fn blow(&mut self, dt: f32, puffs: &[Puff]) {
        let Some(s) = &mut self.smoke else { return };
        s.still = if puffs.is_empty() { s.still + dt } else { 0.0 };
        if s.still < 25.0 && (s.gas.time() > 0.0 || !puffs.is_empty()) {
            s.gas.step(&self.device, &self.queue, dt, &[], puffs);
        }
    }

    /// The dust of the pictures from now on.
    #[allow(dead_code)]
    pub fn haze(&mut self, h: &Haze) {
        if self.air.is_none() {
            let pass = self.air_pass(h.cells);
            self.see_through(&pass.view);
            self.air = Some(pass);
        }
        let [x, y, z] = h.cells;
        let one = (x * y * z * 4) as usize;
        if let Some(a) = &mut self.air {
            for (t, bytes) in a.volumes.iter().zip(h.bytes.chunks_exact(one)) {
                let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(x * 4), rows_per_image: Some(y) };
                self.queue.write_texture(t.as_image_copy(), bytes, layout, wgpu::Extent3d { width: x, height: y, depth_or_array_layers: z });
            }
            let s = h.cells.map(|n| n as f32 * h.cell);
            a.place = [h.lo[0], h.lo[1], h.lo[2], h.full, s[0], s[1], s[2], h.second];
        }
    }

    /// Draws one picture. `sky` says which sky directions get a new shadow map; the others keep
    /// theirs. `instances` is what is on the GPU, to leave out empty draws. Returns it with the milliseconds for the shadow maps and for the picture.
    pub fn frame(&mut self, v: &View, sun_now: &Sun, streaks: &[[f32; 4]], instances: &[ScatterInstance], sky: impl Fn(usize) -> bool) -> Res<(image::RgbImage, [f64; 2])> {
        let (w, h) = self.q.size;
        let bpr = (w * 4).div_ceil(256) * 256;
        let (post, bind, out) = (self.post.clone(), self.post_bind.clone(), self.out_view.clone());
        let (mut enc, shadow_ms) = self.passes(v, sun_now, streaks, instances, sky, (&post, &bind, &out))?;
        let start = Instant::now();
        let (device, queue) = (&self.device, &self.queue);
        enc.copy_texture_to_buffer(
            self.out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &self.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        self.readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let img = {
            let data = self.readback.slice(..).get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
            let rows: Vec<u8> = data.chunks_exact(bpr as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect();
            let img = image::RgbaImage::from_raw(w, h, rows).ok_or("picture size")?;
            image::DynamicImage::ImageRgba8(img).to_rgb8()
        };
        self.readback.unmap();
        Ok((img, [shadow_ms, ms]))
    }

    /// Opens a window for [`Self::show`]. It must be as large as the pictures.
    #[allow(dead_code)]
    pub fn open(&mut self, window: impl Into<wgpu::SurfaceTarget<'static>>) -> Res<()> {
        let surface = self.instance.create_surface(window)?;
        let mut config = surface.get_default_config(&self.adapter, self.q.size.0, self.q.size.1).ok_or("this window and this graphics card do not fit together")?;
        // the picture is made for a target of the kind of OUT
        let formats = surface.get_capabilities(&self.adapter).formats;
        config.format = formats.iter().copied().find(|f| f.is_srgb() == OUT.is_srgb()).unwrap_or(config.format);
        surface.configure(&self.device, &config);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(format!("{SKY}\n{POST}").into()) });
        let post = post_pipeline(&self.device, &module, config.format);
        self.screen = Some(Screen { surface, config, post });
        Ok(())
    }

    /// Draws one picture into the open window. Returns the milliseconds for the shadow maps.
    #[allow(dead_code)]
    pub fn show(&mut self, v: &View, sun_now: &Sun, instances: &[ScatterInstance], sky: impl Fn(usize) -> bool) -> Res<f64> {
        let s = self.screen.as_ref().ok_or("no window is open")?;
        let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = s.surface.get_current_texture() else {
            s.surface.configure(&self.device, &s.config);
            return Ok(0.0);
        };
        let (post, bind, out) = (s.post.clone(), self.post_bind.clone(), t.texture.create_view(&Default::default()));
        let (enc, ms) = self.passes(v, sun_now, &[], instances, sky, (&post, &bind, &out))?;
        self.queue.submit([enc.finish()]);
        self.queue.present(t);
        Ok(ms)
    }

    /// Shadow maps, then everything seen from the camera up to the last pass into `out`; the
    /// caller submits that.
    fn passes(&mut self, v: &View, sun_now: &Sun, streaks: &[[f32; 4]], instances: &[ScatterInstance], sky: impl Fn(usize) -> bool, out: (&wgpu::RenderPipeline, &wgpu::BindGroup, &wgpu::TextureView)) -> Res<(wgpu::CommandEncoder, f64)> {
        let q = self.q;
        let (w, h) = q.size;
        let (device, queue) = (&self.device, &self.queue);
        let light = ScatterLight { sun_dir: sun_now.dir, ..Default::default() };
        let (centre, radius) = v.sun;
        let sun = SunShadow { center: centre, radius, reach: v.reach, softness: 0.02 };
        let sun_vp = camera::sun_ortho(&sun, sun_now.dir, q.sun_size);
        let sky_sun = SunShadow { center: centre, radius: radius * 1.12, reach: v.reach, softness: 0.0 };
        let sky_vp: Vec<_> = self.dirs.iter().map(|d| camera::sun_ortho(&sky_sun, *d, q.sky_size)).collect();
        let mut u: Vec<f32> = sun_vp.concat();
        sky_vp.iter().for_each(|m| u.extend(m.concat()));
        self.dirs.iter().for_each(|d| u.extend([d[0], d[1], d[2], 0.0]));
        let mut streaks = streaks.to_vec();
        streaks.truncate(64);
        let count = streaks.len();
        streaks.resize(64, [0.0; 4]);
        u.extend(streaks.concat());
        u.extend([count as f32, 0.013 / (2.0 * radius), 0.0025 + radius / q.sun_size as f32 * 1.5, (w * q.samples * 4096 + h * q.samples) as f32]);
        let glow = [sun_now.dir[0], sun_now.dir[1], sun_now.dir[2], sun_now.drift, sun_now.color[0], sun_now.color[1], sun_now.color[2], radius * 2.24 / q.sky_size as f32];
        u.extend(glow);
        u.extend([self.dusty, 0.0, 0.0, 0.0]);
        queue.write_buffer(&self.env_buf, 0, bytemuck::cast_slice(&u));
        let mut u: Vec<f32> = invert(&v.cam.view_proj).concat();
        u.extend(v.cam.view_proj.concat());
        u.extend([v.cam.position[0], v.cam.position[1], v.cam.position[2], v.cam.proj_scale]);
        u.extend([w as f32, h as f32, q.samples as f32, v.exposure]);
        u.extend(glow);
        let smoky = self.smoke.as_ref().is_some_and(|s| s.gas.time() > 0.0);
        u.extend([self.thick, self.day, f32::from(u8::from(self.smoke.is_some())), 0.0]);
        queue.write_buffer(&self.post_buf, 0, bytemuck::cast_slice(&u));

        if let Some(a) = &self.air {
            let mut u: Vec<f32> = invert(&v.cam.view_proj).concat();
            u.extend(sun_vp.concat());
            u.extend([v.cam.position[0], v.cam.position[1], v.cam.position[2], a.size.0 as f32]);
            u.extend(a.place);
            u.extend(glow);
            queue.write_buffer(&a.uniform, 0, bytemuck::cast_slice(&u));
        }

        self.scatter.skip_unused(0, instances, &v.cam, 0.0);
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            if k == 0 || sky(k - 1) {
                self.scatter.skip_unused(k as u32 + 1, instances, &ScatterCamera { view_proj: *vp, ..v.cam }, if k == 0 { 0.0 } else { q.sky_bias });
            }
        }
        let sc = &self.scatter;
        let depth_pass = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, k: u32| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            sc.draw_depth(&mut p, k);
        };
        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            if k > 0 && !sky(k - 1) {
                continue;
            }
            let c = ScatterCamera { view_proj: *vp, ..v.cam };
            sc.encode_cull_view(&queue, &mut enc, k as u32 + 1, &c, if k == 0 { 0.0 } else { q.sky_bias });
            depth_pass(&mut enc, if k == 0 { &self.sun_view } else { &self.sky_layers[k - 1] }, k as u32 + 1);
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let shadow_ms = start.elapsed().as_secs_f64() * 1e3;
        let mut enc = device.create_command_encoder(&Default::default());
        sc.encode_cull(&queue, &mut enc, &v.cam, &light);
        let target = |view| Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        });
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("street"),
                color_attachments: &[target(&self.scene), target(&self.normals)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_bind_group(3, &self.env_bind, &[]);
            sc.draw(&mut p);
        }
        if let Some(a) = &self.air {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("air"), color_attachments: &[target(&a.view)], ..Default::default() });
            p.set_pipeline(&a.pipeline);
            p.set_bind_group(0, &a.bind, &[]);
            p.draw(0..3, 0..1);
        }
        if let Some(s) = &mut self.smoke {
            drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("clear air"), color_attachments: &[target(&s.view)], ..Default::default() }));
            if smoky {
                let day = Vec3::from(sun_now.color);
                let shot = Shot {
                    view_proj: Mat4::from_cols_array_2d(&v.cam.view_proj),
                    eye: v.cam.position.into(),
                    reversed_depth: false,
                    sun: Vec3::from(sun_now.dir).normalize(),
                    sun_colour: day,
                    sky: Vec3::new(0.62, 0.74, 0.92) * day.y * 0.22,
                    ground: Vec3::new(0.26, 0.25, 0.23) * day.y * 0.16,
                    picture: 0,
                };
                let look = Look { fire: 9.0, ..Look::default() };
                s.veil.prepare(device, queue, &mut enc, &s.gas.volume(), &look, &shot, &mut s.drawn);
                s.veil.draw(device, &mut enc, &[&s.drawn], &self.depth, &s.view);
            }
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("post"), color_attachments: &[target(out.2)], ..Default::default() });
            p.set_pipeline(out.0);
            p.set_bind_group(0, out.1, &[]);
            p.draw(0..3, 0..1);
        }
        Ok((enc, shadow_ms))
    }
}

/// The last pass: averages the samples, adds air and tone.
/// The last pass. Its bindings are written out, so that one bind group fits the picture and the window.
fn post_pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let texture = |sample_type| wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
    let colour = wgpu::TextureSampleType::Float { filterable: false };
    let kinds = [
        wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        texture(colour),
        texture(colour),
        texture(wgpu::TextureSampleType::Depth),
        texture(colour),
    ];
    let entries: Vec<_> = (0..).zip(kinds).map(|(binding, ty)| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty, count: None }).collect();
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("post"), entries: &entries });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("post"), bind_group_layouts: &[Some(&group)], immediate_size: 0 });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("post"),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_final"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Noise in round heaps that repeats after `n` cells: 1 in the middle of a heap.
fn billows(n: usize) -> Vec<u8> {
    let own = |x: i32, y: i32, z: i32, s: u32| {
        let h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f) ^ s.wrapping_mul(0x9e37_79b9);
        let h = (h ^ (h >> 13)).wrapping_mul(0x5bd1_e995);
        ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
    };
    let heaps = |p: [f32; 3], m: i32, s: u32| {
        let q = p.map(|x| x * m as f32);
        let c = q.map(|x| x.floor() as i32);
        let mut best = 9.0f32;
        for k in 0..27 {
            let o = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
            let g = [0, 1, 2].map(|a| (c[a] + o[a]).rem_euclid(m));
            let d = [0, 1, 2].map(|a| (c[a] + o[a]) as f32 + own(g[0], g[1], g[2], s + a as u32) - q[a]);
            best = best.min(d.iter().map(|x| x * x).sum());
        }
        (1.0 - best.sqrt()).max(0.0)
    };
    let raw: Vec<f32> = (0..n * n * n)
        .map(|i| {
            let p = [i % n, i / n % n, i / n / n].map(|x| (x as f32 + 0.5) / n as f32);
            0.55 * heaps(p, 4, 1) + 0.28 * heaps(p, 9, 11) + 0.17 * heaps(p, 19, 23)
        })
        .collect();
    let (lo, hi) = raw.iter().fold((9.0f32, 0.0f32), |(a, b), x| (a.min(*x), b.max(*x)));
    raw.iter().map(|x| ((x - lo) / (hi - lo) * 255.0) as u8).collect()
}

/// Draws the views that `opt` asks for. `material` is WGSL like `material.wgsl`.
#[allow(dead_code)]
pub fn draw(s: &Scene, material: &str, views: &[View], opt: &Options) -> Res<()> {
    let ((w, h), samples) = (opt.size, opt.samples);
    let mut r = Renderer::new(&s.protos, &s.instances, &[], material, Quality::still(opt.size, samples))?;
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        let (img, [shadow_ms, ms]) = r.frame(v, &Sun::default(), &s.streaks, &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        let (mut seen, mut tris) = (0usize, 0usize);
        for (i, l) in s.instances.iter().zip(select_cpu(&s.protos, &s.instances, &v.cam)) {
            if let Some(l) = l {
                seen += 1;
                tris += s.protos[i.proto as usize].lods[l as usize].indices.len() / 3;
            }
        }
        println!("{}: {seen} pieces, {tris} triangles in view; shadow maps {shadow_ms:.0} ms, picture {ms:.0} ms at {w}x{h} with {}x samples", v.name, samples * samples);
    }
    Ok(())
}
