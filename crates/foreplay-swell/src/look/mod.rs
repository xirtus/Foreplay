// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws the wave.

pub mod bake;
#[cfg(feature = "surfer")]
mod blood;
#[cfg(feature = "surfer")]
pub use blood::{Leak, Stain};
pub use clock::Clock;
#[cfg(feature = "surfer")]
mod deep;
mod clock;
#[cfg(feature = "surfer")]
pub use deep::{Beast, EYES, Grove, Mote, Piece, Push, Under};

use crate::sheet::RUNGS;
use crate::wave::Wave;
use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADE: u32 = 1024;
const DROPS: u32 = 110_000;
const GRID: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x4];
const CORNER: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32];
const PLACE: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4];
const HUNG: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32, 4 => Uint8x4, 5 => Float32x4, 8 => Snorm8x4];
/// Bones of all the animals together, and of one.
pub const BONES: usize = 640;
pub const EACH: usize = 16;
pub const TRAIL: usize = 96;
/// Points of the board's wake that are drawn.
pub const WAKE: usize = 64;

/// How many kinds of eyes there is room for over the water: `SIGHTS` in eye.wgsl.
const SIGHTS: usize = 8;

/// Whose eyes the picture knows over the water, in the order of their kinds ([`crate::sight::EYE`] and on).
/// The surfer's come after them.
#[cfg(feature = "surfer")]
pub const AIR_EYES: [foreplay_eyes::AnimalEye; 6] = {
    use foreplay_eyes::AnimalEye::{Cormorant, Dolphin, Frigatebird, Gull, Pelican, Tern};
    [Pelican, Gull, Tern, Frigatebird, Cormorant, Dolphin]
};

/// Pictures of the eyes of some animals and then of a person, iris and white of each, one after the other;
/// and their shapes, `EyeShape` in Eyes' shader.
#[cfg(feature = "surfer")]
fn sights(device: &wgpu::Device, queue: &wgpu::Queue, animals: &[foreplay_eyes::AnimalEye], person: &foreplay_eyes::Eye) -> (wgpu::TextureView, Vec<[[f32; 4]; 4]>) {
    let size = 256u32;
    let eyes: Vec<foreplay_eyes::EyePicture> = std::thread::scope(|s| {
        let mut all: Vec<_> = animals.iter().map(|who| s.spawn(|| foreplay_eyes::Eye::animal(*who, 3).picture(size))).collect();
        all.push(s.spawn(|| person.picture(size)));
        all.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("eyes"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 2 * eyes.len() as u32 },
        mip_level_count: full_mips(size),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, mips) in eyes.iter().flat_map(|e| &e.layers).enumerate() {
        for (k, m) in mips.iter().enumerate() {
            let n = size >> k;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: k as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                m,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
                wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
            );
        }
    }
    (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }), eyes.iter().map(|e| e.shape).collect())
}

/// A corner of a solid thing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Corner {
    pub at: [f32; 3],
    pub normal: [f32; 3],
    pub colour: [f32; 3],
    /// 0 skin, 1 glassy, 2 hair, 3 wet cloth, 4 plain, 10 land.
    pub kind: f32,
}

/// Where a corner of a person lies on their body at rest, so that pores stay on the skin.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Place {
    /// Centimetres.
    pub at: [f32; 3],
    pub lids: f32,
    pub lips: f32,
    pub nose: f32,
    pub cheeks: f32,
    /// 1 on the body to 2 on the front of the face; 0 where nothing is known.
    pub face: f32,
}

/// A corner of an animal's skin at rest, and the bones it hangs on.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Hung {
    pub skin: Corner,
    pub bones: [u8; 4],
    pub weights: [f32; 4],
    /// Which way its hair, scales or feathers lie, as [`packed`] gives it.
    pub grain: [i8; 4],
}

/// A way of length 1 in four small bytes.
#[must_use]
pub fn packed(v: Vec3) -> [i8; 4] {
    let b = (v.clamp(Vec3::NEG_ONE, Vec3::ONE) * 127.0).round();
    [b.x as i8, b.y as i8, b.z as i8, 0]
}

/// So many animals that wear the same skin, one of those given to [`Look::add_animal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Herd {
    pub skin: usize,
    pub many: usize,
}

/// Where a bone has gone: a turn (x, y, z, w), and what to add after it.
pub type Bone = [[f32; 4]; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: Vec3,
    pub to: Vec3,
    /// Which way is up in the picture.
    pub up: Vec3,
    /// Height of the picture in degrees.
    pub fov: f32,
    /// Water on the lens, 0 to 1.
    pub wet: f32,
    /// The eye is under water.
    pub under: bool,
}

/// One burst off the board's rail.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Burst {
    pub at: Vec3,
    pub throw: Vec3,
    pub strength: f32,
    pub when: f32,
}

/// Everything about one moment that is not the wave itself.
#[derive(Clone, Debug)]
pub struct Moment<'a> {
    pub time: f32,
    pub eye: Eye,
    /// Brighter or darker picture.
    pub exposure: f32,
    /// Where the surfer is, for their shadow.
    pub rider: Vec3,
    pub trail: &'a [Burst],
    /// Foam the board left, newest first: along the crest, metres on the calm sea, strength, seconds since.
    pub wake: &'a [[f32; 4]],
    /// Bones of the animals, [`EACH`] for every one of them.
    pub bones: &'a [Bone],
    /// Who wears what, in the order of the bones.
    pub herds: &'a [Herd],
    /// How far the coast has slid along with the ride.
    pub coast: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    vp: [[f32; 4]; 4],
    back: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    size: [f32; 4],
    wave: [f32; 4],
    sheet: [f32; 4],
    more: [f32; 4],
    shade: [[f32; 4]; 4],
    trail: [[f32; 4]; TRAIL],
    fling: [[f32; 4]; TRAIL],
    wake: [[f32; 4]; WAKE],
    span: [f32; 4],
    bones: [Bone; BONES],
}

struct Targets {
    size: (u32, u32),
    scene: wgpu::TextureView,
    scene_tex: wgpu::Texture,
    copy_tex: wgpu::Texture,
    depth: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_copy_tex: wgpu::Texture,
    #[cfg(feature = "surfer")]
    depth_copy: wgpu::TextureView,
    solids: wgpu::BindGroup,
    behind: wgpu::BindGroup,
    drops: wgpu::BindGroup,
    downs: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    ups: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    finish: wgpu::BindGroup,
}

struct Solid {
    furry: bool,
    corners: wgpu::Buffer,
    index: wgpu::Buffer,
    count: u32,
}

/// The picture maker.
#[allow(missing_debug_implementations)]
pub struct Look {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub wave: Wave,
    pub sun: Vec3,
    pub sun_colour: Vec3,
    /// Set it to time what is drawn under water.
    pub clock: Option<Clock>,
    frame: wgpu::Buffer,
    shared: wgpu::BindGroup,
    pass_layout: wgpu::BindGroupLayout,
    /// Pictures and shapes of the eyes over the water.
    sights: (wgpu::TextureView, wgpu::Buffer),
    shade: wgpu::TextureView,
    linear: wgpu::Sampler,
    grid: (wgpu::Buffer, wgpu::Buffer, u32),
    water: wgpu::RenderPipeline,
    dome: wgpu::RenderPipeline,
    solid: wgpu::RenderPipeline,
    animal: wgpu::RenderPipeline,
    land: wgpu::RenderPipeline,
    dark: wgpu::RenderPipeline,
    /// Animals with locks of hair, and the shadows of all animals.
    locks: wgpu::RenderPipeline,
    hung_dark: wgpu::RenderPipeline,
    spray: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    last: wgpu::RenderPipeline,
    targets: Option<Targets>,
    coast: Option<Solid>,
    rider: Option<Solid>,
    /// Of the rider's first corners, and a buffer as long as all of them.
    places: Arc<[Place]>,
    places_b: Option<wgpu::Buffer>,
    animals: Vec<Solid>,
    #[cfg(feature = "surfer")]
    reef: Option<deep::Reef>,
}

fn full_mips(n: u32) -> u32 {
    32 - n.leading_zeros()
}

/// Lines along the crest (metres from the curl): close together where things happen.
fn stations() -> Vec<f32> {
    let mut right = vec![0.0f32];
    let (mut x, mut step) = (0.0f32, 0.13f32);
    while x < 2600.0 {
        if x > 26.0 {
            step *= 1.055;
        }
        x += step;
        right.push(x);
    }
    let mut all: Vec<f32> = right.iter().skip(1).rev().map(|v| -v).collect();
    all.extend(right);
    all
}

impl Look {
    /// `sun` is the way to the sun.
    #[must_use]
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, out: wgpu::TextureFormat, wave: Wave, sun: Vec3) -> Self {
        let sun = sun.normalize();
        let texture = |label, size: [u32; 3], dim, mips, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
                mip_level_count: mips,
                sample_count: 1,
                dimension: dim,
                format,
                usage,
                view_formats: &[],
            })
        };
        let fill = |t: &wgpu::Texture, mip: u32, data: &[u8], size: [u32; 3], texel: u32| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * texel), rows_per_image: Some(size[1]) },
                wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
            );
        };
        let put = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let ((aw, ah, place, flow), volume, patterns, slopes) = std::thread::scope(|s| {
            let v = s.spawn(|| bake::volume(&wave, sun));
            let p = s.spawn(bake::patterns);
            let q = s.spawn(bake::slopes);
            (bake::table(&wave), v.join().expect("the light volume"), p.join().expect("the patterns"), q.join().expect("the ripples"))
        });
        let (d2, d3) = (wgpu::TextureDimension::D2, wgpu::TextureDimension::D3);
        let tsize = [aw as u32, ah as u32, 1];
        let place_t = texture("wave", tsize, d2, 1, HDR, put);
        fill(&place_t, 0, bytemuck::cast_slice(&place), tsize, 8);
        let flow_t = texture("flow", tsize, d2, 1, HDR, put);
        fill(&flow_t, 0, bytemuck::cast_slice(&flow), tsize, 8);
        let vsize = [bake::VOLUME[2] as u32, bake::VOLUME[1] as u32, bake::VOLUME[0] as u32];
        let light_t = texture("light", vsize, d3, 1, HDR, put);
        fill(&light_t, 0, bytemuck::cast_slice(&volume), vsize, 8);
        let n = bake::PATTERN as u32;
        let pattern_t = texture("patterns", [n, n, 1], d2, full_mips(n), wgpu::TextureFormat::Rgba8Unorm, put);
        for (k, m) in patterns.iter().enumerate() {
            fill(&pattern_t, k as u32, bytemuck::cast_slice(m), [n >> k, n >> k, 1], 4);
        }
        let slope_t = texture("ripples", [n, n, 1], d2, full_mips(n), wgpu::TextureFormat::Rg16Float, put);
        for (k, m) in slopes.iter().enumerate() {
            fill(&slope_t, k as u32, bytemuck::cast_slice(m), [n >> k, n >> k, 1], 4);
        }
        let draw = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let sky_t = texture("sky", [4096, 2048, 1], d2, 1, HDR, draw);
        let blank = texture("no sky yet", [1, 1, 1], d2, 1, HDR, put);
        let shade_t = texture("shade", [SHADE, SHADE, 1], d2, 1, DEPTH, draw);
        let frame = device.create_buffer(&wgpu::BufferDescriptor { label: Some("frame"), size: size_of::<Frame>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sampler = |mode, compare| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: if mode == wgpu::AddressMode::Repeat { 8 } else { 1 },
                compare,
                ..Default::default()
            })
        };
        let linear = sampler(wgpu::AddressMode::Repeat, None);
        let edge = sampler(wgpu::AddressMode::ClampToEdge, None);
        let less = sampler(wgpu::AddressMode::ClampToEdge, Some(wgpu::CompareFunction::GreaterEqual));
        let seen = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: seen, ty, count: None };
        let tex = |dim, sample| wgpu::BindingType::Texture { sample_type: sample, view_dimension: dim, multisampled: false };
        let soft = wgpu::TextureSampleType::Float { filterable: true };
        let (v2, v3) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D3);
        let filtering = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let shared_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shared"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, filtering),
                entry(2, filtering),
                entry(3, tex(v2, soft)),
                entry(4, tex(v2, soft)),
                entry(5, tex(v3, soft)),
                entry(6, tex(v2, soft)),
                entry(7, tex(v2, soft)),
                entry(8, tex(v2, soft)),
            ],
        });
        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pass"),
            entries: &[
                entry(0, tex(v2, soft)),
                entry(1, tex(v2, wgpu::TextureSampleType::Depth)),
                entry(2, tex(v2, wgpu::TextureSampleType::Depth)),
                entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                entry(4, tex(wgpu::TextureViewDimension::D2Array, soft)),
                entry(5, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            ],
        });
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("post"), entries: &[entry(0, tex(v2, soft)), entry(1, tex(v2, soft))] });
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let shared = |sky: &wgpu::Texture| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shared"),
                layout: &shared_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&linear) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&edge) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view(&place_t)) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view(&flow_t)) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&view(&light_t)) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&view(&pattern_t)) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&view(sky)) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&view(&slope_t)) },
                ],
            })
        };
        // `SWELL_SHADERS=DIR` reads them from disk instead, to try a change without building
        let text = |name: &str, own: &str| std::env::var("SWELL_SHADERS").ok().and_then(|d| std::fs::read_to_string(format!("{d}/{name}.wgsl")).ok()).unwrap_or_else(|| own.to_owned());
        let common = text("common", include_str!("common.wgsl"));
        let after = |label: &str, own: &str, before: &str| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(format!("{common}\n{before}\n{}", text(label, own)).into()) });
        let module = |label: &str, own: &str| after(label, own, "");
        let water_m = module("water", include_str!("water.wgsl"));
        let sky_m = module("sky", include_str!("sky.wgsl"));
        #[cfg(feature = "surfer")]
        let near = foreplay_persona::skin_near::SKIN_NEAR_WGSL;
        // without people nobody asks for their skin
        #[cfg(not(feature = "surfer"))]
        let near = "struct HumanTouch { fall: vec3<f32>, shade: f32, rough: f32, gloss: f32, fold: f32 };
            fn human_touch(p: vec3<f32>, zones: vec4<f32>, face: f32, px: f32) -> HumanTouch { return HumanTouch(vec3(0.0), 1.0, 0.44, 0.028, 0.0); }
            fn human_bent(n: vec3<f32>, ax: vec3<f32>, ay: vec3<f32>, gx: f32, gy: f32) -> vec3<f32> { return n; }";
        #[cfg(feature = "surfer")]
        let near = &format!("{near}\n{}\n{}", [foreplay_eyes::EYE_WGSL, foreplay_fauna::fur::FUR_WGSL, foreplay_matsynth::solid::TOOLS_WGSL, &foreplay_matsynth::pile::pile_wgsl()].join("\n"), text("head", include_str!("head.wgsl")));
        #[cfg(not(feature = "surfer"))]
        let near = &format!("{near}\nfn eye_light(i: Out, way: vec3<f32>, px: f32, sun: vec3<f32>, open: f32) -> vec3<f32> {{ return vec3(0.0); }}
            fn lock_of(i: Out, wide: f32) -> f32 {{ return 1.0; }}
            fn hair_light(i: Out, way: vec3<f32>, wide: f32, sun: vec3<f32>, open: f32) -> vec3<f32> {{ return vec3(0.0); }}");
        let solid_m = after("solid", include_str!("solid.wgsl"), near);
        let spray_m = module("spray", include_str!("spray.wgsl"));
        let post_m = module("finish", include_str!("finish.wgsl"));
        let premultiplied = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let grid_layout = wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &GRID };
        let corner_layout = wgpu::VertexBufferLayout { array_stride: 40, step_mode: wgpu::VertexStepMode::Vertex, attributes: &CORNER };
        let place_layout = wgpu::VertexBufferLayout { array_stride: size_of::<Place>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &PLACE };
        let pipeline = |m: &wgpu::ShaderModule, vs: &str, fs: Option<&str>, second: Option<&wgpu::BindGroupLayout>, buffers: &[&wgpu::VertexBufferLayout<'static>], format, depth: Option<bool>, blend| {
            let mut ls = vec![Some(&shared_layout)];
            ls.extend(second.map(Some));
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(vs), bind_group_layouts: &ls, immediate_size: 0 });
            let targets = [Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })];
            let buffers: Vec<_> = buffers.iter().map(|b| Some((*b).clone())).collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: m, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
                primitive: Default::default(),
                depth_stencil: depth.map(|write| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
                multisample: Default::default(),
                fragment: fs.map(|f| wgpu::FragmentState { module: m, entry_point: Some(f), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let water = pipeline(&water_m, "vs", Some("fs"), Some(&pass_layout), &[&grid_layout], HDR, Some(true), None);
        let paint = pipeline(&sky_m, "full", Some("paint"), None, &[], HDR, None, None);
        let dome = pipeline(&sky_m, "full", Some("show"), None, &[], HDR, Some(false), None);
        let solid = pipeline(&solid_m, "vs", Some("fs"), Some(&pass_layout), &[&corner_layout, &place_layout], HDR, Some(true), None);
        let hung_layout = wgpu::VertexBufferLayout { array_stride: size_of::<Hung>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &HUNG };
        let animal = pipeline(&solid_m, "hung", Some("fs"), Some(&pass_layout), &[&hung_layout], HDR, Some(true), None);
        let locks = pipeline(&solid_m, "hung", Some("locks"), Some(&pass_layout), &[&hung_layout], HDR, Some(true), None);
        let hung_dark = pipeline(&solid_m, "hung_dark", None, None, &[&hung_layout], HDR, Some(true), None);
        let land = pipeline(&solid_m, "coast", Some("fs"), Some(&pass_layout), &[&corner_layout], HDR, Some(true), None);
        let dark = pipeline(&solid_m, "dark", None, None, &[&corner_layout], HDR, Some(true), None);
        let spray = pipeline(&spray_m, "vs", Some("fs"), Some(&pass_layout), &[], HDR, Some(false), Some(premultiplied));
        let down = pipeline(&post_m, "full", Some("down"), Some(&post_layout), &[], HDR, None, None);
        let up = pipeline(&post_m, "full", Some("up"), Some(&post_layout), &[], HDR, None, None);
        let last = pipeline(&post_m, "full", Some("finish"), Some(&post_layout), &[], out, None, None);

        // the sheet of water: every station along the crest by every rung, and on past the table to the horizon
        let xs = stations();
        let mut lines: Vec<(f32, f32)> = Vec::new();
        let past = |k: i32| 1.2 * (1.21f32.powi(k) - 1.0) / 0.21;
        lines.extend((1..34).rev().map(|k| (0.0, -past(k))));
        let fine = (RUNGS - 1) * 2;
        lines.extend((0..=fine).map(|j| (j as f32 / fine as f32, 0.0)));
        lines.extend((1..34).map(|k| (1.0, past(k))));
        let corners: Vec<[f32; 4]> = xs.iter().flat_map(|x| lines.iter().map(move |l| [*x, l.0, l.1, 0.0])).collect();
        let m = lines.len() as u32;
        let mut index: Vec<u32> = Vec::with_capacity(xs.len() * lines.len() * 6);
        for i in 0..xs.len() as u32 - 1 {
            for j in 0..m - 1 {
                let a = i * m + j;
                index.extend([a, a + m, a + 1, a + 1, a + m, a + m + 1]);
            }
        }
        let buffer = |label, data: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage });
        let grid = (buffer("grid", bytemuck::cast_slice(&corners), wgpu::BufferUsages::VERTEX), buffer("grid index", bytemuck::cast_slice(&index), wgpu::BufferUsages::INDEX), index.len() as u32);
        let shade = view(&shade_t);
        let first = shared(&blank);
        let all = shared(&sky_t);
        // no eyes yet
        let sights = (
            device.create_texture(&wgpu::TextureDescriptor { label: Some("no eyes"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8UnormSrgb, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] }).create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            buffer("no eyes", &[0; 64 * SIGHTS], wgpu::BufferUsages::UNIFORM),
        );
        let mut me = Self {
            wave,
            sun,
            // a warm sun not long after sunrise
            sun_colour: Vec3::new(1.0, 0.86, 0.66) * 5.2,
            clock: None,
            frame,
            shared: first,
            pass_layout,
            sights,
            shade,
            linear: less,
            grid,
            water,
            dome,
            solid,
            animal,
            land,
            dark,
            locks,
            hung_dark,
            spray,
            down,
            up,
            last,
            targets: None,
            coast: None,
            rider: None,
            places: Arc::default(),
            places_b: None,
            animals: Vec::new(),
            #[cfg(feature = "surfer")]
            reef: None,
            device: device.clone(),
            queue: queue.clone(),
        };
        // paint the sky once
        let still = Moment { time: 0.0, eye: Eye { at: Vec3::Y, to: Vec3::X, up: Vec3::Y, fov: 60.0, wet: 0.0, under: false }, exposure: 1.0, rider: Vec3::ZERO, trail: &[], wake: &[], bones: &[], herds: &[], coast: 0.0 };
        me.write(&still, (4096, 2048));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let v = view(&sky_t);
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("sky"), color_attachments: &[colour(&v, true)], ..Default::default() });
            p.set_pipeline(&paint);
            p.set_bind_group(0, &me.shared, &[]);
            p.draw(0..3, 0..1);
        }
        queue.submit([enc.finish()]);
        me.shared = all;
        me
    }

    fn write(&self, m: &Moment<'_>, size: (u32, u32)) {
        self.write_with(m, size, None);
    }

    /// Writes the frame, with another shadow map's view if one is given; the view of the picture comes back.
    fn write_with(&self, m: &Moment<'_>, size: (u32, u32), shade: Option<Mat4>) -> Mat4 {
        let e = &m.eye;
        let half = (e.fov.to_radians() * 0.5).tan();
        let aspect = size.0 as f32 / size.1 as f32;
        let near = 0.05;
        // depth is 1 up close and 0 at the end of the world
        let proj = Mat4::from_cols(Vec4::new(1.0 / (half * aspect), 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / half, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, -1.0), Vec4::new(0.0, 0.0, near, 0.0));
        let vp = proj * look(e.at, e.to - e.at, e.up);
        let reach = 2.6;
        let shade = shade.unwrap_or_else(|| Mat4::from_cols(Vec4::new(1.0 / reach, 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / reach, 0.0, 0.0), Vec4::new(0.0, 0.0, 1.0 / (4.0 * reach), 0.0), Vec4::new(0.0, 0.0, 1.0, 1.0)) * look(m.rider + self.sun * 2.0 * reach, -self.sun, Vec3::Y));
        let w = &self.wave;
        let mut trail = [[0.0; 4]; TRAIL];
        let mut fling = [[0.0, 0.0, 0.0, -100.0]; TRAIL];
        let mut wake = [[0.0; 4]; WAKE];
        let mut bones = [Bone::default(); BONES];
        for (to, from) in bones.iter_mut().zip(m.bones) {
            *to = *from;
        }
        let mut span = [f32::MAX, f32::MIN, 0.0, 0.0];
        for (to, from) in wake.iter_mut().zip(m.wake) {
            *to = *from;
            span = [span[0].min(from[0] - 1.5), span[1].max(from[0] + 1.5), 0.0, 0.0];
        }
        for (k, b) in m.trail.iter().take(TRAIL).enumerate() {
            trail[k] = b.at.extend(b.strength).to_array();
            fling[k] = b.throw.extend(b.when).to_array();
        }
        let f = Frame {
            vp: vp.to_cols_array_2d(),
            back: vp.inverse().to_cols_array_2d(),
            eye: e.at.extend(m.time).to_array(),
            sun: self.sun.extend(f32::from(u8::from(e.under))).to_array(),
            sun_c: self.sun_colour.extend(m.exposure).to_array(),
            size: [size.0 as f32, size.1 as f32, 2.0 * half / size.1 as f32, e.wet],
            wave: [w.depth, w.tall, w.narrow, w.peel],
            sheet: [w.sheet.from, w.sheet.to, w.beat(), w.sheet.pace],
            more: [w.wild, m.coast, m.rider.x, m.rider.z],
            shade: shade.to_cols_array_2d(),
            trail,
            fling,
            wake,
            span,
            bones,
        };
        self.queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
        vp
    }

    fn upload(&self, corners: &[Corner], index: &[u32]) -> Solid {
        let b = |data: &[u8], usage| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("solid"), contents: data, usage: usage | wgpu::BufferUsages::COPY_DST });
        Solid { furry: false, corners: b(bytemuck::cast_slice(corners), wgpu::BufferUsages::VERTEX), index: b(bytemuck::cast_slice(index), wgpu::BufferUsages::INDEX), count: index.len() as u32 }
    }

    /// The eyes over the water: [`AIR_EYES`], and after them those of this person.
    #[cfg(feature = "surfer")]
    pub fn set_sight(&mut self, person: &foreplay_eyes::Eye) {
        let (view, mut shapes) = sights(&self.device, &self.queue, &AIR_EYES, person);
        shapes.resize(SIGHTS, Default::default());
        self.sights = (view, self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("eyes"), contents: bytemuck::cast_slice(&shapes), usage: wgpu::BufferUsages::UNIFORM }));
        self.targets = None;
    }

    /// The land behind it all.
    pub fn set_coast(&mut self, corners: &[Corner], index: &[u32]) {
        self.coast = Some(self.upload(corners, index));
    }

    /// An animal that lives here, at rest; its number comes back. Each picture's [`Moment::herds`] and
    /// [`Moment::bones`] say how many there are and how they move.
    pub fn add_animal(&mut self, corners: &[Hung], index: &[u32]) -> usize {
        let b = |data: &[u8], usage| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("animal"), contents: data, usage });
        self.animals.push(Solid { furry: corners.iter().any(|c| (69.0..99.0).contains(&c.skin.kind)), corners: b(bytemuck::cast_slice(corners), wgpu::BufferUsages::VERTEX), index: b(bytemuck::cast_slice(index), wgpu::BufferUsages::INDEX), count: index.len() as u32 });
        self.animals.len() - 1
    }

    /// The surfer and the board as they are now.
    pub fn set_rider(&mut self, corners: &[Corner], index: &[u32], places: &Arc<[Place]>) {
        let long = (corners.len() * size_of::<Place>()) as u64;
        if !Arc::ptr_eq(places, &self.places) || self.places_b.as_ref().is_none_or(|b| b.size() < long) {
            self.places = Arc::clone(places);
            let mut all = places.to_vec();
            all.resize(corners.len().max(all.len()) * 5 / 4 + 1, Place::default());
            self.places_b = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("places"), contents: bytemuck::cast_slice(&all), usage: wgpu::BufferUsages::VERTEX }));
        }
        let bytes: &[u8] = bytemuck::cast_slice(corners);
        match &self.rider {
            Some(r) if r.count == index.len() as u32 && r.corners.size() == bytes.len() as u64 => self.queue.write_buffer(&r.corners, 0, bytes),
            _ => self.rider = Some(self.upload(corners, index)),
        }
    }

    fn resize(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let make = |w: u32, h: u32, format, extra| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("target"),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
        };
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (draw, from, to) = (wgpu::TextureUsages::RENDER_ATTACHMENT, wgpu::TextureUsages::COPY_SRC, wgpu::TextureUsages::COPY_DST);
        let (w, h) = size;
        let scene_tex = make(w, h, HDR, draw | from);
        let copy_tex = make(w, h, HDR, to);
        let depth_tex = make(w, h, DEPTH, draw | from);
        let depth_copy_tex = make(w, h, DEPTH, to | draw);
        let (scene, copy, depth, depth_copy) = (view(&scene_tex), view(&copy_tex), view(&depth_tex), view(&depth_copy_tex));
        let post = |p: &wgpu::RenderPipeline, a: &wgpu::TextureView, b: &wgpu::TextureView| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post"),
                layout: &p.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(b) }],
            })
        };
        let small: Vec<wgpu::TextureView> = (1..7).map(|k| view(&make(w >> k, h >> k, HDR, draw))).collect();
        let wide: Vec<wgpu::TextureView> = (1..6).map(|k| view(&make(w >> k, h >> k, HDR, draw))).collect();
        let mut downs = Vec::new();
        for k in 0..small.len() {
            let from = if k == 0 { &scene } else { &small[k - 1] };
            downs.push((small[k].clone(), post(&self.down, from, from)));
        }
        let mut ups = Vec::new();
        for k in (0..wide.len()).rev() {
            let under = if k + 1 == wide.len() { &small[k + 1] } else { &wide[k + 1] };
            ups.push((wide[k].clone(), post(&self.up, &small[k], under)));
        }
        let finish = post(&self.last, &scene, &wide[0]);
        let blank = view(&make(1, 1, HDR, to));
        let none = view(&make(1, 1, DEPTH, to));
        self.targets = Some(Targets {
            size,
            solids: pass_group(&self.device, &self.pass_layout, [&blank, &none, &self.shade], &self.linear, &self.sights),
            behind: pass_group(&self.device, &self.pass_layout, [&copy, &depth_copy, &self.shade], &self.linear, &self.sights),
            drops: pass_group(&self.device, &self.pass_layout, [&copy, &depth_copy, &self.shade], &self.linear, &self.sights),
            scene,
            scene_tex,
            copy_tex,
            depth,
            depth_tex,
            depth_copy_tex,
            #[cfg(feature = "surfer")]
            depth_copy,
            downs,
            ups,
            finish,
        });
    }

    /// Draws one moment into `out`, `size` pixels large.
    pub fn draw(&mut self, out: &wgpu::TextureView, size: (u32, u32), m: &Moment<'_>) {
        self.resize(size);
        self.write(m, size);
        let Some(t) = &self.targets else { return };
        let mut enc = self.device.create_command_encoder(&Default::default());
        let depth = |view, clear: bool| {
            Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            })
        };
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("shade"), depth_stencil_attachment: depth(&self.shade, true), ..Default::default() });
            if let Some(r) = &self.rider {
                p.set_pipeline(&self.dark);
                p.set_bind_group(0, &self.shared, &[]);
                p.set_vertex_buffer(0, r.corners.slice(..));
                p.set_index_buffer(r.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..r.count, 0, 0..1);
            }
            p.set_pipeline(&self.hung_dark);
            p.set_bind_group(0, &self.shared, &[]);
            let mut first = 0;
            for h in m.herds {
                let last = (first + h.many as u32).min((m.bones.len().min(BONES) / EACH) as u32);
                let Some(s) = self.animals.get(h.skin) else { break };
                p.set_vertex_buffer(0, s.corners.slice(..));
                p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..s.count, 0, first..last);
                first = last;
            }
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("solids"), color_attachments: &[colour(&t.scene, true)], depth_stencil_attachment: depth(&t.depth, true), ..Default::default() });
            p.set_bind_group(0, &self.shared, &[]);
            p.set_pipeline(&self.dome);
            p.draw(0..3, 0..1);
            p.set_bind_group(1, &t.solids, &[]);
            for (pipe, s) in [(&self.land, &self.coast), (&self.solid, &self.rider)] {
                let Some(s) = s else { continue };
                p.set_pipeline(pipe);
                p.set_vertex_buffer(0, s.corners.slice(..));
                if let Some(b) = &self.places_b { p.set_vertex_buffer(1, b.slice(..)); }
                p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..s.count, 0, 0..1);
            }
            let mut first = 0;
            for h in m.herds {
                let last = (first + h.many as u32).min((m.bones.len().min(BONES) / EACH) as u32);
                let Some(s) = self.animals.get(h.skin) else { break };
                p.set_pipeline(if s.furry { &self.locks } else { &self.animal });
                p.set_vertex_buffer(0, s.corners.slice(..));
                p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..s.count, 0, first..last);
                first = last;
            }
        }
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(t.scene_tex.as_image_copy(), t.copy_tex.as_image_copy(), whole);
        enc.copy_texture_to_texture(t.depth_tex.as_image_copy(), t.depth_copy_tex.as_image_copy(), whole);
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("water"), color_attachments: &[colour(&t.scene, false)], depth_stencil_attachment: depth(&t.depth, false), ..Default::default() });
            p.set_pipeline(&self.water);
            p.set_bind_group(0, &self.shared, &[]);
            p.set_bind_group(1, &t.behind, &[]);
            p.set_vertex_buffer(0, self.grid.0.slice(..));
            p.set_index_buffer(self.grid.1.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..self.grid.2, 0, 0..1);
        }
        enc.copy_texture_to_texture(t.depth_tex.as_image_copy(), t.depth_copy_tex.as_image_copy(), whole);
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("spray"), color_attachments: &[colour(&t.scene, false)], depth_stencil_attachment: depth(&t.depth, false), ..Default::default() });
            p.set_pipeline(&self.spray);
            p.set_bind_group(0, &self.shared, &[]);
            p.set_bind_group(1, &t.drops, &[]);
            p.draw(0..6, 0..DROPS);
        }
        self.last_look(&mut enc, t, out);
        self.queue.submit([enc.finish()]);
    }

    /// Glow round bright things and the tones of film, into `out`.
    fn last_look(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, out: &wgpu::TextureView) {
        let mut post = |view: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, group: &wgpu::BindGroup| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("post"), timestamp_writes: self.clock.as_ref().and_then(|c| c.over("post")), color_attachments: &[colour(view, true)], ..Default::default() });
            p.set_pipeline(pipe);
            p.set_bind_group(0, &self.shared, &[]);
            p.set_bind_group(1, group, &[]);
            p.draw(0..3, 0..1);
        };
        for (v, g) in &t.downs {
            post(v, &self.down, g);
        }
        for (v, g) in &t.ups {
            post(v, &self.up, g);
        }
        post(out, &self.last, &t.finish);
    }
}

fn pass_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, [a, b, c]: [&wgpu::TextureView; 3], s: &wgpu::Sampler, eyes: &(wgpu::TextureView, wgpu::Buffer)) -> wgpu::BindGroup {
    let v = |binding, t| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(t) };
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pass"), layout, entries: &[v(0, a), v(1, b), v(2, c), wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(s) }, v(4, &eyes.0), wgpu::BindGroupEntry { binding: 5, resource: eyes.1.as_entire_binding() }] })
}

fn colour(view: &wgpu::TextureView, clear: bool) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load };
    Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })
}

fn look(at: Vec3, way: Vec3, up: Vec3) -> Mat4 {
    let f = way.normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(Vec4::new(s.x, u.x, -f.x, 0.0), Vec4::new(s.y, u.y, -f.y, 0.0), Vec4::new(s.z, u.z, -f.z, 0.0), Vec4::new(-s.dot(at), -u.dot(at), f.dot(at), 1.0))
}
