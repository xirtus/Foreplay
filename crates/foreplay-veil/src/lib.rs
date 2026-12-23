// SPDX-License-Identifier: MPL-2.0
//! Veil draws fire, smoke and dust that stand in boxes of 3D texture.
//!
//! It takes any [`Volume`] (from `foreplay-flame`'s gas, or one you fill yourself), works out how
//! much sun, sky and fire light gets where, and adds it to an HDR picture in front of what the
//! depth buffer shows. The same light can be put on walls and ground with [`SURFACE_WGSL`]: smoke
//! casts shadows, fire lights what stands near it.
//!
//! ```text
//! veil.prepare(&dev, &queue, &mut enc, &volume, &look, &shot, &mut drawn);  // after each gas step
//! /* draw the scene, with drawn.surface() bound */
//! veil.draw(&dev, &mut enc, &[&drawn], &depth_view, &hdr_view);
//! ```
//!
//! Y up, metres. A texel of `gas` holds heat above the outside air in 1000 K, soot in g per kg of
//! gas, fuel vapour (1 = burns all the oxygen of the same mass of air) and dust in kg per kg.

#![forbid(unsafe_code)]

use bevy_math::{Mat4, UVec3, Vec3};

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const COMMON: &str = include_str!("../shaders/common.wgsl");
const MOST_LAMPS: u64 = 256;
const ROUGH: u32 = 64;

/// WGSL for the shaders that draw the scene. Replace `VEIL_GROUP` by the number of a free bind
/// group and bind [`Drawn::surface`] there. Gives `veil_sun(q)`, `veil_sky(q)` and `veil_fire(q, n)`.
pub const SURFACE_WGSL: &str = include_str!("../shaders/surface.wgsl");

/// A box of gas. Both textures are 3D, `rgba16float`, with `cells` texels.
#[derive(Clone, Copy, Debug)]
pub struct Volume<'a> {
    /// Lowest corner.
    pub origin: Vec3,
    pub cell: f32,
    /// A multiple of 8 each way.
    pub cells: UVec3,
    pub gas: &'a wgpu::Texture,
    /// Speed of the gas without the wind, m/s: carries the fine detail.
    pub velocity: &'a wgpu::Texture,
    pub wind: Vec3,
    pub wind_height: f32,
    pub time: f32,
}

/// What the gas looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Light that soot scatters instead of swallowing.
    pub soot: Vec3,
    /// How much light a gram of soot stops, m²/g.
    pub soot_stops: f32,
    /// Colour of the dust: what it scatters.
    pub dust: Vec3,
    /// How much light a kilogram of dust stops, m²/kg: 60 for concrete dust, 10 for sand.
    pub dust_stops: f32,
    /// Brightness of soot glowing at 1500 K, in the units of the picture.
    pub fire: f32,
    /// 1 is nature: brightness grows about 10 times from 1300 to 1700 K. Less shows more in one
    /// exposure, as film does.
    pub fire_contrast: f32,
    /// How strongly light goes on forwards, 0 to 0.9.
    pub forward: f32,
    /// Detail finer than the grid, 0 to 1, and its size in cells.
    pub detail: f32,
    pub detail_cells: f32,
    /// Steps across a cell. 1 is good, 0.5 is fast.
    pub steps: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self { soot: Vec3::new(0.34, 0.32, 0.30), soot_stops: 2.2, dust: Vec3::new(0.93, 0.90, 0.85), dust_stops: 60.0, fire: 1.7, fire_contrast: 0.72, forward: 0.55, detail: 0.7, detail_cells: 3.5, steps: 1.3 }
    }
}

/// Camera and daylight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub view_proj: Mat4,
    pub eye: Vec3,
    /// The nearest depth is 1 and the farthest 0, as in Tryst's shared frame.
    pub reversed_depth: bool,
    /// Towards the sun.
    pub sun: Vec3,
    /// Radiance of a white wall that faces the sun.
    pub sun_colour: Vec3,
    /// Radiance of a white floor under the open sky, and of the ground seen from above.
    pub sky: Vec3,
    pub ground: Vec3,
    /// Changes the grain from picture to picture, for engines that average pictures. 0 keeps it.
    pub picture: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RawShot {
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    origin: [f32; 4],
    n: [u32; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    soot: [f32; 4],
    dust: [f32; 4],
    fire: [f32; 4],
    wind: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RawBox {
    origin: [f32; 4],
    size: [f32; 4],
    sun: [f32; 4],
}

/// The light in one box of gas, kept from picture to picture.
#[derive(Debug)]
pub struct Drawn {
    shot: wgpu::Buffer,
    edges: wgpu::Buffer,
    lamps: wgpu::Buffer,
    lamp_count: wgpu::Buffer,
    cells: UVec3,
    full: wgpu::TextureView,
    sun: wgpu::TextureView,
    fire: wgpu::TextureView,
    nothing: [wgpu::TextureView; 3],
    look: Option<wgpu::BindGroup>,
    surface: wgpu::BindGroup,
    middle: Vec3,
    eye: Vec3,
}

impl Drawn {
    /// For the shaders that draw the scene, see [`SURFACE_WGSL`].
    #[must_use]
    pub fn surface(&self) -> &wgpu::BindGroup {
        &self.surface
    }

    /// The lamps that stand for the fire (position and size, then radiant intensity), and how many.
    #[must_use]
    pub fn lamps(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.lamps, &self.lamp_count)
    }
}

/// The renderer. One is enough for all boxes.
#[derive(Debug)]
pub struct Veil {
    light_layout: wgpu::BindGroupLayout,
    look_layout: wgpu::BindGroupLayout,
    depth_layout: wgpu::BindGroupLayout,
    small_layout: wgpu::BindGroupLayout,
    surface_layout: wgpu::BindGroupLayout,
    fullness: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    lights: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    draw_small: wgpu::RenderPipeline,
    enlarge: wgpu::RenderPipeline,
    lin: wgpu::Sampler,
    tile: wgpu::Sampler,
    rough: wgpu::TextureView,
    /// 1 walks a ray for every pixel, 2 for every fourth, 3 for every ninth.
    pub shrink: u32,
}

impl Veil {
    /// `target` is the format of the HDR picture.
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let f = wgpu::ShaderStages::FRAGMENT;
        let cf = c | f;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let uniform = buf(wgpu::BufferBindingType::Uniform);
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true });
        let write = buf(wgpu::BufferBindingType::Storage { read_only: false });
        let seen = |view_dimension, filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false };
        let d3 = seen(wgpu::TextureViewDimension::D3, true);
        let made = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR, view_dimension: wgpu::TextureViewDimension::D3 };
        let filter = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let light_layout = layout(
            "veil light",
            &[entry(0, c, uniform), entry(1, c, filter), entry(2, c, d3), entry(3, c, write), entry(4, c, write), entry(5, c, made), entry(6, c, made), entry(7, c, made), entry(8, c, d3)],
        );
        let look_layout = layout(
            "veil look",
            &[entry(0, f, uniform), entry(1, f, filter), entry(2, f, d3), entry(3, f, d3), entry(4, f, d3), entry(5, f, d3), entry(6, f, d3), entry(7, f, d3), entry(8, f, filter)],
        );
        let depth = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_layout = layout("veil depth", &[entry(0, f, depth)]);
        let small_layout = layout("veil small", &[entry(0, f, uniform), entry(9, f, seen(wgpu::TextureViewDimension::D2, false))]);
        let surface_layout = layout("veil surface", &[entry(0, cf, uniform), entry(1, cf, filter), entry(2, cf, d3), entry(3, cf, read), entry(4, cf, read)]);

        let module = |label, code: &str| dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{code}").into()) });
        let light = module("veil light", include_str!("../shaders/light.wgsl"));
        let paint = module("veil", include_str!("../shaders/draw.wgsl"));
        let lay = |label, groups: &[Option<&wgpu::BindGroupLayout>]| dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 });
        let light_lay = lay("veil light", &[Some(&light_layout)]);
        let line = |entry| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&light_lay), module: &light, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
        };
        let over = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let picture = |label, layout: &wgpu::PipelineLayout, entry, format, blend| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &paint, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &paint, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let walk = lay("veil", &[Some(&look_layout), Some(&depth_layout)]);
        let widen = lay("veil enlarge", &[Some(&small_layout), Some(&depth_layout)]);
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let again = wgpu::AddressMode::Repeat;
        let tile = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: again, address_mode_v: again, address_mode_w: again, ..Default::default() });
        Self {
            fullness: line("fullness"),
            gather: line("gather"),
            lights: line("lights"),
            draw: picture("veil", &walk, "fs", target, Some(over)),
            draw_small: picture("veil small", &walk, "fs", HDR, None),
            enlarge: picture("veil enlarge", &widen, "enlarge", target, Some(over)),
            light_layout,
            look_layout,
            depth_layout,
            small_layout,
            surface_layout,
            lin,
            tile,
            rough: rough(dev, queue),
            shrink: 1,
        }
    }

    /// Layout of [`Drawn::surface`].
    #[must_use]
    pub fn surface_layout(&self) -> &wgpu::BindGroupLayout {
        &self.surface_layout
    }

    /// Room for the light in a box of `cells` cells.
    #[must_use]
    pub fn drawn(&self, dev: &wgpu::Device, cells: UVec3) -> Drawn {
        let texture = |label, n: UVec3| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: n.x, height: n.y, depth_or_array_layers: n.z },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: HDR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let buffer = |label, size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let edges = buffer("veil box", size_of::<RawBox>() as u64, wgpu::BufferUsages::UNIFORM);
        let lamps = buffer("veil lamps", MOST_LAMPS * 32, wgpu::BufferUsages::STORAGE);
        let lamp_count = buffer("veil lamp count", 4, wgpu::BufferUsages::STORAGE);
        let (sun, fire) = (texture("veil sun", cells / 4), texture("veil fire", cells / 4));
        let surface = bind(
            dev,
            &self.surface_layout,
            &[edges.as_entire_binding(), wgpu::BindingResource::Sampler(&self.lin), wgpu::BindingResource::TextureView(&sun), lamps.as_entire_binding(), lamp_count.as_entire_binding()],
        );
        Drawn {
            shot: buffer("veil shot", size_of::<RawShot>() as u64, wgpu::BufferUsages::UNIFORM),
            edges,
            lamps,
            lamp_count,
            cells,
            full: texture("veil fullness", cells / 8),
            sun,
            fire,
            nothing: [0; 3].map(|_| texture("veil nothing", UVec3::ONE)),
            look: None,
            surface,
            middle: Vec3::ZERO,
            eye: Vec3::ZERO,
        }
    }

    /// Works out the light in the box. Do it before drawing the scene and [`Veil::draw`].
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, v: &Volume<'_>, look: &Look, shot: &Shot, to: &mut Drawn) {
        assert_eq!(v.cells, to.cells, "this Drawn was made for another box");
        // hot gas in a box this high moves at about this speed
        let pace = (3.0 * v.cells.y as f32 * v.cell).sqrt();
        let layer = (2.0 * look.detail_cells * v.cell / pace).clamp(0.05, 3.0);
        let raw = RawShot {
            inv_view_proj: shot.view_proj.inverse().to_cols_array_2d(),
            eye: shot.eye.extend(v.time).to_array(),
            origin: v.origin.extend(v.cell).to_array(),
            n: v.cells.extend(shot.picture).to_array(),
            sun: shot.sun.normalize().extend(if shot.reversed_depth { 1.0 } else { 0.0 }).to_array(),
            sun_colour: shot.sun_colour.extend(look.steps).to_array(),
            sky: shot.sky.extend(look.detail).to_array(),
            ground: shot.ground.extend(look.detail_cells * v.cell).to_array(),
            soot: look.soot.extend(look.soot_stops).to_array(),
            dust: look.dust.extend(look.dust_stops).to_array(),
            fire: [look.fire, look.fire_contrast, layer, look.forward],
            wind: [v.wind.x, v.wind_height, v.wind.z, self.shrink.max(1) as f32],
        };
        let size = v.cells.as_vec3() * v.cell;
        let edges = RawBox { origin: v.origin.extend(0.0).to_array(), size: size.extend(0.0).to_array(), sun: shot.sun.normalize().extend(0.0).to_array() };
        queue.write_buffer(&to.shot, 0, bytemuck::bytes_of(&raw));
        queue.write_buffer(&to.edges, 0, bytemuck::bytes_of(&edges));
        to.middle = v.origin + size * 0.5;
        to.eye = shot.eye;

        let gas = v.gas.create_view(&Default::default());
        let vel = v.velocity.create_view(&Default::default());
        let view = wgpu::BindingResource::TextureView;
        let [a, b, c] = to.nothing.each_ref();
        let group = |full_out, sun_out, fire_out, full| {
            bind(
                dev,
                &self.light_layout,
                &[to.shot.as_entire_binding(), wgpu::BindingResource::Sampler(&self.lin), view(&gas), to.lamps.as_entire_binding(), to.lamp_count.as_entire_binding(), view(full_out), view(sun_out), view(fire_out), view(full)],
            )
        };
        let first = group(&to.full, a, b, c);
        let rest = group(a, &to.sun, &to.fire, &to.full);
        enc.clear_buffer(&to.lamp_count, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("veil light"), timestamp_writes: None });
            let by = |n: UVec3| (n.x.div_ceil(4), n.y.div_ceil(4), n.z.div_ceil(4));
            let (x, y, z) = by(v.cells / 8);
            pass.set_pipeline(&self.fullness);
            pass.set_bind_group(0, &first, &[]);
            pass.dispatch_workgroups(x, y, z);
            pass.set_pipeline(&self.gather);
            pass.set_bind_group(0, &rest, &[]);
            pass.dispatch_workgroups(x, y, z);
            let (x, y, z) = by(v.cells / 4);
            pass.set_pipeline(&self.lights);
            pass.dispatch_workgroups(x, y, z);
        }
        to.look = Some(bind(
            dev,
            &self.look_layout,
            &[
                to.shot.as_entire_binding(),
                wgpu::BindingResource::Sampler(&self.lin),
                view(&gas),
                view(&vel),
                view(&to.full),
                view(&to.sun),
                view(&to.fire),
                view(&self.rough),
                wgpu::BindingResource::Sampler(&self.tile),
            ],
        ));
    }

    /// Adds the boxes to `hdr`, the farthest first. `depth` holds what has been drawn so far. Boxes
    /// that overlap are drawn one over the other, which only shows where both are thick.
    pub fn draw(&self, dev: &wgpu::Device, enc: &mut wgpu::CommandEncoder, boxes: &[&Drawn], depth: &wgpu::TextureView, hdr: &wgpu::TextureView) {
        let mut order: Vec<&Drawn> = boxes.iter().copied().filter(|b| b.look.is_some()).collect();
        order.sort_by(|a, b| b.middle.distance(b.eye).total_cmp(&a.middle.distance(a.eye)));
        let depth_group = bind(dev, &self.depth_layout, &[wgpu::BindingResource::TextureView(depth)]);
        let size = hdr.texture().size();
        for b in order {
            let mut small = None;
            if self.shrink > 1 {
                let t = dev
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("veil small"),
                        size: wgpu::Extent3d { width: size.width.div_ceil(self.shrink), height: size.height.div_ceil(self.shrink), depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: HDR,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                    .create_view(&Default::default());
                paint(enc, &t, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), &self.draw_small, b.look.as_ref(), &depth_group);
                small = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("veil small"),
                    layout: &self.small_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: b.shot.as_entire_binding() }, wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&t) }],
                }));
            }
            let (line, group) = if small.is_some() { (&self.enlarge, small.as_ref()) } else { (&self.draw, b.look.as_ref()) };
            paint(enc, hdr, wgpu::LoadOp::Load, line, group, &depth_group);
        }
    }
}

fn paint(enc: &mut wgpu::CommandEncoder, to: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>, line: &wgpu::RenderPipeline, group: Option<&wgpu::BindGroup>, depth: &wgpu::BindGroup) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("veil"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: to, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(line);
    pass.set_bind_group(0, group, &[]);
    pass.set_bind_group(1, depth, &[]);
    pass.draw(0..3, 0..1);
}

fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<_> = all.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("veil"), layout, entries: &entries })
}

/// Repeating roughness: three shifts and one billow, each spread over 0..1 around 0.5.
fn rough(dev: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let size = wgpu::Extent3d { width: ROUGH, height: ROUGH, depth_or_array_layers: ROUGH };
    let texture = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("veil roughness"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ROUGH * 4), rows_per_image: Some(ROUGH) };
    queue.write_texture(texture.as_image_copy(), &roughness(), layout, size);
    texture.create_view(&Default::default())
}

fn hash(x: u32, y: u32, z: u32, salt: u32) -> f32 {
    let mut h = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ z.wrapping_mul(0xcb1a_b31f) ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 13;
    (h & 0xff_ffff) as f32 / 16_777_215.0
}

/// Smooth noise that repeats after `n` points; `q` in points.
fn smooth(q: Vec3, n: u32, salt: u32) -> f32 {
    let b = q.floor();
    let t = q - b;
    let w = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let c = b.as_uvec3();
    let mut sum = 0.0;
    for i in 0..8 {
        let o = UVec3::new(i & 1, (i >> 1) & 1, i >> 2);
        let k = |o: u32, w: f32| if o == 1 { w } else { 1.0 - w };
        sum += hash((c.x + o.x) % n, (c.y + o.y) % n, (c.z + o.z) % n, salt) * k(o.x, w.x) * k(o.y, w.y) * k(o.z, w.z);
    }
    sum
}

/// Distance to the nearest of a set of scattered points, `n` across the repeat.
fn bubbles(q: Vec3, n: u32, salt: u32) -> f32 {
    let c = q.floor().as_ivec3();
    let mut best = 9.0f32;
    for i in 0..27 {
        let o = c + bevy_math::IVec3::new(i % 3, (i / 3) % 3, i / 9) - 1;
        let w = o.rem_euclid(bevy_math::IVec3::splat(n as i32)).as_uvec3();
        let p = o.as_vec3() + Vec3::new(hash(w.x, w.y, w.z, salt), hash(w.x, w.y, w.z, salt + 1), hash(w.x, w.y, w.z, salt + 2));
        best = best.min(p.distance_squared(q));
    }
    best.sqrt()
}

fn roughness() -> Vec<u8> {
    let many = (ROUGH * ROUGH * ROUGH) as usize;
    let mut raw = vec![[0.0f32; 4]; many];
    for (i, r) in raw.iter_mut().enumerate() {
        let i = i as u32;
        let q = Vec3::new((i % ROUGH) as f32, ((i / ROUGH) % ROUGH) as f32, (i / ROUGH / ROUGH) as f32) / ROUGH as f32;
        for (k, v) in r.iter_mut().take(3).enumerate() {
            let s = k as u32 * 10;
            *v = smooth(q * 4.0, 4, s) * 0.6 + smooth(q * 8.0, 8, s + 1) * 0.27 + smooth(q * 16.0, 16, s + 2) * 0.13;
        }
        // billows: round heads with creases between them, on three scales
        r[3] = 1.0 - (bubbles(q * 4.0, 4, 50) * 0.6 + bubbles(q * 8.0, 8, 60) * 0.27 + bubbles(q * 16.0, 16, 70) * 0.13);
    }
    // the same spread for all four, whatever the noise gave
    let mut out = vec![0u8; many * 4];
    for k in 0..4 {
        let mean = raw.iter().map(|r| r[k]).sum::<f32>() / many as f32;
        let spread = (raw.iter().map(|r| (r[k] - mean).powi(2)).sum::<f32>() / many as f32).sqrt();
        for (i, r) in raw.iter().enumerate() {
            out[i * 4 + k] = (((r[k] - mean) / spread * 0.2 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    out
}
