// SPDX-License-Identifier: MPL-2.0
//! Draws a giant in its yard live. Asks only for what every WebGPU browser gives, so the same
//! code runs in a page and on a desktop card.

use crate::mesh::Skinned;
use crate::undertow::{PARTS, Undertow};
use crate::walk::{Mood, Walk};
use crate::yard::{SIZES, Yard};
use crate::skeleton::Pose;
use bevy_math::{Affine3A, Mat4, Vec2, Vec3};
use foreplay_flame::breath::Breath;
use foreplay_flame::gas::{Gas, Nature, Puff, Room, Source};
use foreplay_veil::{Drawn, Look, SURFACE_WGSL, Shot, Veil};
use wgpu::util::DeviceExt;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SUN_MAP: u32 = 4096;
const SAMPLES: u32 = 4;
/// The way to the sun.
const SUN: Vec3 = Vec3::new(0.52, 0.40, -0.755);
/// Where the walk starts, and how far it goes before the yard is stacked anew.
const START: f32 = -70.0;
const LAPS: f32 = 430.0;

/// Where a picture is taken from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: Vec3,
    pub to: Vec3,
    /// Across the short side, degrees.
    pub fov: f32,
}

#[derive(Debug)]
struct Shape {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

#[derive(Debug)]
struct Targets {
    size: [u32; 2],
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    flat: wgpu::TextureView,
    deep: wgpu::BindGroup,
    scene: wgpu::TextureView,
    mirror_color: wgpu::TextureView,
    mirror_depth: wgpu::TextureView,
    mirror: wgpu::TextureView,
    small: [wgpu::TextureView; 2],
    binds: Vec<wgpu::BindGroup>,
    world: [wgpu::BindGroup; 2],
}

/// The air of the scene in two boxes: dust over the whole yard, and a finer box for the breath
/// that is set down in front of the head each time.
struct Air {
    veil: Veil,
    dust: Gas,
    dust_drawn: Drawn,
    dust_look: Look,
    fire: Gas,
    fire_drawn: Drawn,
    fire_look: Look,
    /// For how many more seconds there is something in the breath's box.
    fire_left: f32,
    puffs: Vec<Puff>,
    /// Time that the air is behind.
    left: f32,
    dice: u32,
}

impl Air {
    fn new(dev: &wgpu::Device, mut veil: Veil) -> Self {
        veil.shrink = 2;
        let mut dust = Gas::new(dev, Room { origin: Vec3::new(-40.0, 0.0, -88.0), cell: 2.0, cells: bevy_math::UVec3::new(192, 32, 96), floor: true });
        dust.nature = Nature { stir: 9.0, swirl: 0.7, ..Nature::sized(20.0) };
        dust.wind = Vec3::new(-1.2, 0.0, 1.6);
        let mut fire = Gas::new(dev, Room { origin: Vec3::ZERO, cell: 0.75, cells: bevy_math::UVec3::new(144, 64, 80), floor: true });
        fire.nature = Nature { soot: 0.9, ..Nature::sized(9.0) };
        fire.wind = dust.wind;
        fire.cycles = 2;
        let look = Look { fire: 1.5, fire_contrast: 0.85, ..Look::default() };
        Self {
            dust_drawn: veil.drawn(dev, dust.room().cells),
            fire_drawn: veil.drawn(dev, fire.room().cells),
            dust_look: Look { dust: Vec3::new(0.86, 0.83, 0.78), detail_cells: 2.6, detail: 0.9, ..look },
            fire_look: look,
            veil,
            dust,
            fire,
            fire_left: 0.02,
            puffs: Vec::new(),
            left: 0.0,
            dice: 7,
        }
    }

    fn dice(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }
}

/// The giant, its yard, and what draws them.
#[allow(missing_debug_implementations)]
pub struct Live {
    pub giant: Undertow,
    pub yard: Yard,
    pub walk: Walk,
    pub time: f32,
    pub mood: Mood,
    /// Light of the gills, 0 to 1.
    pub gills: f32,
    /// How wide open the fire is, 0 to 1.
    pub breath: f32,
    jet: Option<Breath>,
    air: Air,
    globals: [wgpu::Buffer; 3],
    moves: wgpu::Buffer,
    sun_view: wgpu::TextureView,
    shadow_bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    page: wgpu::BindGroupLayout,
    cmp: wgpu::Sampler,
    soft: wgpu::Sampler,
    gamma: wgpu::Buffer,
    skin: Vec<Shape>,
    boxes: [Shape; 2],
    placed: [wgpu::Buffer; 2],
    counts: [u32; 2],
    lines: Lines,
    veil_deep: wgpu::RenderPipeline,
    deep_page: wgpu::BindGroupLayout,
    targets: Option<Targets>,
}

#[derive(Debug)]
struct Lines {
    skin: wgpu::RenderPipeline,
    boxes: wgpu::RenderPipeline,
    land: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    skin_sun: wgpu::RenderPipeline,
    boxes_sun: wgpu::RenderPipeline,
    bright: wgpu::RenderPipeline,
    blur: [wgpu::RenderPipeline; 2],
    film: wgpu::RenderPipeline,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinPoint {
    p: [f32; 4],
    n: [i8; 4],
    j: [u8; 4],
    w: [u8; 4],
}

const SKIN: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![0 => Float32x4, 1 => Snorm8x4, 2 => Uint8x4, 3 => Unorm8x4];
const BOX: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
const PLACE: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4];

fn shape(dev: &wgpu::Device, v: &[u8], i: &[u32]) -> Shape {
    let make = |contents, usage| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("colossus shape"), contents, usage });
    Shape { vertices: make(v, wgpu::BufferUsages::VERTEX), indices: make(bytemuck::cast_slice(i), wgpu::BufferUsages::INDEX), count: i.len() as u32 }
}

fn skin_shape(dev: &wgpu::Device, m: &Skinned) -> Shape {
    let points: Vec<SkinPoint> = (0..m.rest.len())
        .map(|k| {
            let (p, n) = (m.rest[k], m.normal[k] * 127.0);
            // the four weights still add up to 255
            let mut w = m.weights[k].map(|w| (w * 255.0).round() as i32);
            w[0] += 255 - w.iter().sum::<i32>();
            SkinPoint { p: [p.x, p.y, p.z, m.open[k]], n: [n.x as i8, n.y as i8, n.z as i8, m.hide as i8], j: m.joints[k].map(|j| j as u8), w: w.map(|w| w.clamp(0, 255) as u8) }
        })
        .collect();
    shape(dev, bytemuck::cast_slice(&points), &m.indices)
}

/// A container: corner posts and rails, walls and doors of folded sheet, a roof with shallow ribs.
fn container(size: Vec3) -> (Vec<[f32; 8]>, Vec<u32>) {
    let (mut v, mut i) = (Vec::new(), Vec::new());
    let mut quad = |p: [Vec3; 4]| {
        let n = (p[1] - p[0]).cross(p[3] - p[0]).normalize_or(Vec3::Y);
        let b = v.len() as u32;
        v.extend(p.map(|q| [q.x, q.y, q.z, 0.0, n.x, n.y, n.z, 0.0]));
        i.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    };
    let h = size * 0.5;
    let mut block = |lo: Vec3, hi: Vec3| {
        let c = |k: usize| Vec3::new(if k & 1 > 0 { hi.x } else { lo.x }, if k & 2 > 0 { hi.y } else { lo.y }, if k & 4 > 0 { hi.z } else { lo.z });
        for f in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
            quad(f.map(c));
        }
    };
    let post = 0.16;
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            let c = Vec3::new(sx * (h.x - post * 0.5), 0.0, sz * (h.z - post * 0.5));
            block(c - Vec3::new(post, h.y * 2.0, post) * 0.5, c + Vec3::new(post, h.y * 2.0, post) * 0.5);
            // castings stand a little proud
            for sy in [-1.0f32, 1.0] {
                let q = Vec3::new(sx * (h.x - 0.085), sy * (h.y - 0.055), sz * (h.z - 0.078));
                block(q - Vec3::new(0.092, 0.062, 0.084), q + Vec3::new(0.092, 0.062, 0.084));
            }
        }
        for sy in [-1.0f32, 1.0] {
            let c = Vec3::new(0.0, sy * (h.y - 0.07), sx * (h.z - 0.05));
            block(c - Vec3::new(h.x, 0.07, 0.05), c + Vec3::new(h.x, 0.07, 0.05));
            let c = Vec3::new(sx * (h.x - 0.05), sy * (h.y - 0.07), 0.0);
            block(c - Vec3::new(0.05, 0.07, h.z), c + Vec3::new(0.05, 0.07, h.z));
        }
    }
    block(Vec3::new(-h.x, -h.y + 0.10, -h.z + 0.05), Vec3::new(h.x, -h.y + 0.16, h.z - 0.05));
    // four lock rods on the doors, with their handles
    for z in [-0.82f32, -0.32, 0.32, 0.82] {
        block(Vec3::new(h.x - 0.05, -h.y + 0.1, z - 0.018), Vec3::new(h.x - 0.012, h.y - 0.1, z + 0.018));
        block(Vec3::new(h.x - 0.03, -0.25, z - 0.02), Vec3::new(h.x - 0.005, -0.21, z + 0.34));
    }
    for y in [-0.9f32, -0.3, 0.3, 0.9] {
        for z in [-1.0f32, 1.0] {
            block(Vec3::new(h.x - 0.06, y - 0.05, z * (h.z - 0.24) - 0.09), Vec3::new(h.x - 0.015, y + 0.05, z * (h.z - 0.24) + 0.09));
        }
    }
    // folded sheet: flat out, slope, flat in, slope
    let mut fold = |from: Vec3, along: Vec3, up: Vec3, out: Vec3, long: f32, pitch: f32, deep: f32| {
        let n = (long / pitch).round() as usize;
        let p = long / n as f32;
        for k in 0..n {
            let s = k as f32 * p;
            let at = |f: f32, d: f32| from + along * (s + f * p) - out * d;
            for (a, b) in [((0.0, 0.0), (0.26, 0.0)), ((0.26, 0.0), (0.5, deep)), ((0.5, deep), (0.76, deep)), ((0.76, deep), (1.0, 0.0))] {
                let (a, b) = (at(a.0, a.1), at(b.0, b.1));
                quad([a, b, b + up, a + up]);
            }
        }
    };
    let (tall, low) = (Vec3::Y * (size.y - 0.24), -h.y + 0.12);
    fold(Vec3::new(-h.x + post, low, h.z - 0.015), Vec3::X, tall, Vec3::Z, size.x - 2.0 * post, 0.278, 0.036);
    fold(Vec3::new(h.x - post, low, -h.z + 0.015), Vec3::NEG_X, tall, Vec3::NEG_Z, size.x - 2.0 * post, 0.278, 0.036);
    fold(Vec3::new(-h.x + 0.02, low, -h.z + post), Vec3::Z, tall, Vec3::NEG_X, size.z - 2.0 * post, 0.25, 0.045);
    fold(Vec3::new(h.x - 0.045, low, h.z - post), Vec3::NEG_Z, tall, Vec3::X, size.z - 2.0 * post, 0.72, 0.030);
    fold(Vec3::new(-h.x + 0.05, h.y - 0.012, h.z - 0.05), Vec3::X, Vec3::NEG_Z * (size.z - 0.1), Vec3::Y, size.x - 0.1, 0.209, 0.020);
    (v, i)
}

impl Live {
    /// Sculpts everything at once. In a page, grow the parts one by one and call [`Self::with`].
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, out: wgpu::TextureFormat, cell: f32) -> Self {
        let (skeleton, joints) = Undertow::bones();
        let parts = (0..PARTS).map(|k| Undertow::grow_part(&joints, k, cell)).collect();
        Self::with(dev, queue, out, Undertow { skeleton, joints, parts })
    }

    /// For a giant that is ready.
    #[must_use]
    pub fn with(dev: &wgpu::Device, queue: &wgpu::Queue, out: wgpu::TextureFormat, giant: Undertow) -> Self {
        // what gas does to the light, once for the breath's box (veil_) and once for the dust (dust_)
        let code = include_str!("../shaders/live.wgsl").replace("struct Globals", &format!("{}\n{}\nstruct Globals", SURFACE_WGSL.replace("VEIL_GROUP", "1"), SURFACE_WGSL.replace("VEIL_GROUP", "2").replace("veil_", "dust_").replace("Veil", "Dust")));
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("colossus live"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let frag = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let texture = |sample_type| wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let film = wgpu::TextureSampleType::Float { filterable: true };
        let uniform = buffer(wgpu::BufferBindingType::Uniform);
        let layout_of = |entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("colossus"), entries });
        let head = [entry(0, both, uniform), entry(1, wgpu::ShaderStages::VERTEX, buffer(wgpu::BufferBindingType::Storage { read_only: true }))];
        let bare = layout_of(&head);
        let layout = layout_of(&[
            head[0],
            head[1],
            entry(2, frag, texture(wgpu::TextureSampleType::Depth)),
            entry(3, frag, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            entry(4, frag, texture(film)),
            entry(5, frag, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ]);
        let page = layout_of(&[
            entry(0, frag, texture(film)),
            entry(1, frag, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            entry(2, frag, texture(film)),
            entry(3, frag, uniform),
        ]);
        let whole = |l: &[Option<&wgpu::BindGroupLayout>]| dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("colossus"), bind_group_layouts: l, immediate_size: 0 });
        let deep_page = layout_of(&[entry(0, frag, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: true })]);
        let air = Veil::new(dev, queue, HDR);
        let (world, sun, screen) = (whole(&[Some(&layout), Some(air.surface_layout()), Some(air.surface_layout())]), whole(&[Some(&bare)]), whole(&[Some(&layout), Some(&page)]));
        let skin_in = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<SkinPoint>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &SKIN };
        let box_in = [
            Some(wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Vertex, attributes: &BOX }),
            Some(wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Instance, attributes: &PLACE }),
        ];
        let line = |l: &wgpu::PipelineLayout, vs: &str, fs: Option<&str>, buffers: &[Option<wgpu::VertexBufferLayout>], format: wgpu::TextureFormat, deep: Option<(bool, wgpu::CompareFunction)>, count: u32| {
            let target = [Some(format.into())];
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(l),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: Default::default(),
                depth_stencil: deep.map(|(write, compare)| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(compare), stencil: Default::default(), bias: Default::default() }),
                multisample: wgpu::MultisampleState { count, ..Default::default() },
                fragment: fs.map(|fs| wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: Default::default(), targets: &target }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Greater, GreaterEqual, Less};
        let lines = Lines {
            skin: line(&world, "vs_skin", Some("fs_skin"), &[Some(skin_in.clone())], HDR, Some((true, Greater)), SAMPLES),
            boxes: line(&world, "vs_box", Some("fs_box"), &box_in, HDR, Some((true, Greater)), SAMPLES),
            land: line(&world, "vs_land", Some("fs_land"), &[], HDR, Some((true, Greater)), SAMPLES),
            sky: line(&world, "vs_full", Some("fs_sky"), &[], HDR, Some((false, GreaterEqual)), SAMPLES),
            skin_sun: line(&sun, "vs_skin", None, &[Some(skin_in)], HDR, Some((true, Less)), 1),
            boxes_sun: line(&sun, "vs_box", None, &box_in, HDR, Some((true, Less)), 1),
            bright: line(&screen, "vs_full", Some("fs_bright"), &[], HDR, None, 1),
            blur: ["fs_blur_x", "fs_blur_y"].map(|f| line(&screen, "vs_full", Some(f), &[], HDR, None, 1)),
            film: line(&screen, "vs_full", Some("fs_film"), &[], out, None, 1),
        };
        let veil_deep = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fs_deep"),
            layout: Some(&whole(&[Some(&layout), Some(&deep_page)])),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_deep"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        let room = |label, size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let globals = [0; 3].map(|_| room("colossus globals", 240, wgpu::BufferUsages::UNIFORM));
        let moves = room("colossus moves", giant.skeleton.joints.len() as u64 * 48, wgpu::BufferUsages::STORAGE);
        let gamma = room("colossus gamma", 16, wgpu::BufferUsages::UNIFORM);
        let sun_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("colossus sun"),
            size: wgpu::Extent3d { width: SUN_MAP, height: SUN_MAP, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let linear = wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() };
        let shadow_bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("colossus sun"),
            layout: &bare,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals[2].as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: moves.as_entire_binding() }],
        });
        let walk = Walk::default();
        let yard = Yard::new(&giant.skeleton, &giant.joints, &pose_at(&giant, &walk, 0.0, Mood::default()));
        let counts = [0, 1].map(|s| yard.boxes.iter().filter(|b| b.size == s).count() as u32);
        Self {
            skin: giant.parts.iter().map(|p| skin_shape(dev, p)).collect(),
            boxes: SIZES.map(|s| {
                let (v, i) = container(s);
                shape(dev, bytemuck::cast_slice(&v), &i)
            }),
            placed: counts.map(|n| room("colossus boxes", u64::from(n.max(1)) * 32, wgpu::BufferUsages::VERTEX)),
            counts,
            giant,
            yard,
            walk,
            time: 0.0,
            mood: Mood::default(),
            gills: 0.0,
            breath: 0.0,
            jet: None,
            air: Air::new(dev, air),
            veil_deep,
            deep_page,
            globals,
            moves,
            sun_view: sun_tex.create_view(&Default::default()),
            shadow_bind,
            layout,
            page,
            cmp: dev.create_sampler(&wgpu::SamplerDescriptor { compare: Some(wgpu::CompareFunction::LessEqual), ..linear.clone() }),
            soft: dev.create_sampler(&linear),
            gamma,
            lines,
            targets: None,
        }
    }

    /// Lets time pass: it walks, and the containers answer. Starts anew at the end of the yard.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt < 0.0 {
            return;
        }
        self.time += dt;
        if self.time * self.walk.speed > LAPS {
            self.restart();
        }
        let (giant, walk, time, mood) = (&self.giant, self.walk, self.time, self.mood);
        self.yard.step(dt, &giant.skeleton, |left| pose_at(giant, &walk, time - left, mood));
        let moves = pose_at(giant, &walk, time, mood).moves(&giant.skeleton);
        self.jet = (self.breath > 0.0).then(|| {
            let (mouth, ahead) = giant.mouth(&moves);
            Breath { mouth, towards: ahead - Vec3::Y * 0.22, reach: 88.0, mouth_radius: 2.3, open: self.breath }
        });
        let jet = self.jet;
        self.yard.scorch(dt, |p| jet.map_or(293.0, |j| j.gust(p).temperature));
        self.dust(dt);
    }

    /// What feet and falling steel throw up.
    fn dust(&mut self, dt: f32) {
        let air = &mut self.air;
        // nobody draws: the air does not try to catch up
        if air.left > 0.1 {
            air.left = 0.0;
            air.puffs.clear();
        }
        air.left += dt;
        const BLOW: f32 = 0.35;
        for f in self.walk.footfalls(&self.giant, self.time - BLOW, self.time, |_, _| 0.0) {
            let at = f.at + Vec3::X * START;
            // the last air under the foot is squeezed out fastest, just before and as it lands
            let k = 1.0 - (self.time - f.time) / BLOW;
            for _ in 0..26 {
                let a = air.dice() * std::f32::consts::TAU;
                let out = Vec3::new(a.cos() * 1.25, 0.0, a.sin());
                let (far, ray) = (5.0 + 3.0 * air.dice(), 0.4 + 1.2 * air.dice());
                let up = air.dice();
                air.puffs.push(Puff { at: at + out * far + Vec3::Y * (0.8 + 1.6 * up), radius: 4.2, velocity: (out * 15.0 + Vec3::Y * 5.0 * up) * k * ray, drags: 60.0, dust: 5.5 * dt * k * ray, ..Puff::default() });
            }
        }
        for n in self.yard.knocks() {
            let k = (n.hard / 6.0).min(1.6);
            let aside = Vec3::new(air.dice() - 0.5, 0.25, air.dice() - 0.5) * 6.0 * k;
            air.puffs.push(Puff { at: Vec3::new(n.at.x, (n.at.y - 1.2).max(0.6), n.at.z), radius: 4.0, velocity: aside, drags: 45.0, dust: 0.22 * k, ..Puff::default() });
        }
        if self.jet.is_some() {
            if air.fire_left <= 0.0 {
                // set the box down where the flames will go
                let (m, size) = (self.jet.map_or(Vec3::ZERO, |j| j.mouth), air.fire.room().cells.as_vec3() * air.fire.room().cell);
                air.fire.move_to(Vec3::new(m.x - 8.0, 0.0, m.z - size.z * 0.5));
            }
            air.fire_left = 16.0;
        }
    }

    /// Moves the air on to where the giant is.
    fn blow(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue) {
        let air = &mut self.air;
        if air.left <= 0.0 {
            return;
        }
        let dt = air.left.min(1.0 / 25.0);
        air.left = 0.0;
        let puffs = std::mem::take(&mut air.puffs);
        air.dust.step(dev, queue, dt, &[], &puffs);
        if air.fire_left > 0.0 {
            air.fire_left -= dt;
            let mut sources: Vec<Source> = self.jet.iter().filter_map(Breath::source).collect();
            // what burns on, the hottest first
            let mut alight: Vec<usize> = (0..self.yard.boxes.len()).filter(|k| self.yard.boxes[*k].burning > 0.3).collect();
            alight.sort_by(|a, b| self.yard.boxes[*b].burning.total_cmp(&self.yard.boxes[*a].burning));
            for k in alight.into_iter().take(24) {
                let (at, turn) = self.yard.place(k);
                let along = turn * Vec3::X * (SIZES[self.yard.boxes[k].size].x * 0.4);
                let top = Vec3::Y * 1.5;
                sources.push(Source { from: at - along + top, to: at + along + top, ..Source::fire(at, 1.7, (self.yard.boxes[k].burning / 6.0).min(0.8)) });
            }
            air.fire.step(dev, queue, dt, &sources, &[]);
            if air.fire_left <= 0.0 {
                air.fire.move_to(air.fire.room().origin);
                air.fire.step(dev, queue, dt, &[], &[]);
            }
        }
    }

    /// Stacks the yard anew and sends the giant back to where it came from.
    pub fn restart(&mut self) {
        self.time = 0.0;
        self.air.dust.move_to(self.air.dust.room().origin);
        self.yard = Yard::new(&self.giant.skeleton, &self.giant.joints, &pose_at(&self.giant, &self.walk, 0.0, self.mood));
    }

    /// Under the middle of the giant, on the ground.
    #[must_use]
    pub fn at(&self) -> Vec3 {
        Vec3::X * (START + self.time * self.walk.speed + 25.0)
    }

    /// How hard the ground shakes at `p` from the last feet that came down, 0 to about 1.
    #[must_use]
    pub fn shake(&self, p: Vec3) -> f32 {
        self.walk
            .footfalls(&self.giant, self.time - 1.6, self.time, |_, _| 0.0)
            .iter()
            .map(|f| {
                let far = (f.at + Vec3::X * START - p).length();
                // the blow runs through the ground at some 300 m/s
                let t = self.time - f.time - far / 300.0;
                if t < 0.0 { 0.0 } else { (-3.6 * t).exp() * (31.0 * t).sin() / (1.0 + far / 45.0) }
            })
            .sum()
    }

    fn targets(&mut self, dev: &wgpu::Device, size: [u32; 2]) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let tex = |size: [u32; 2], format, count: u32, read: bool| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("colossus target"),
                size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | if read { wgpu::TextureUsages::TEXTURE_BINDING } else { wgpu::TextureUsages::empty() },
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let (half, quarter) = (size.map(|s| s / 2), size.map(|s| s / 4));
        let scene = tex(size, HDR, 1, true);
        let mirror = tex(half, HDR, 1, true);
        let small = [tex(quarter, HDR, 1, true), tex(quarter, HDR, 1, true)];
        let blank = tex([1, 1], HDR, 1, true);
        let page = |a: &wgpu::TextureView, b: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("colossus page"),
                layout: &self.page,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.soft) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(b) },
                    wgpu::BindGroupEntry { binding: 3, resource: self.gamma.as_entire_binding() },
                ],
            })
        };
        let world = |k: usize, m: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("colossus world"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.globals[k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.moves.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.sun_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.cmp) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(m) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.soft) },
                ],
            })
        };
        let depth = tex(size, DEPTH, SAMPLES, true);
        let deep = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("colossus deep"), layout: &self.deep_page, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth) }] });
        self.targets = Some(Targets {
            size,
            color: tex(size, HDR, SAMPLES, false),
            depth,
            deep,
            flat: tex(size, DEPTH, 1, true),
            mirror_color: tex(half, HDR, SAMPLES, false),
            mirror_depth: tex(half, DEPTH, SAMPLES, false),
            binds: vec![page(&scene, &blank), page(&small[0], &blank), page(&small[1], &blank), page(&scene, &small[0])],
            world: [world(0, &mirror), world(1, &blank)],
            scene,
            mirror,
            small,
        });
    }

    /// Draws one picture of `size` into `out`. `srgb` says whether `out` turns light into
    /// screen values by itself.
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, out: &wgpu::TextureView, size: [u32; 2], srgb: bool, eye: Eye) {
        self.targets(dev, size);
        self.blow(dev, queue);
        let Some(t) = &self.targets else { return };
        let moves = pose_at(&self.giant, &self.walk, self.time, self.mood).moves(&self.giant.skeleton);
        let rows: Vec<[f32; 12]> = moves.iter().map(rows).collect();
        queue.write_buffer(&self.moves, 0, bytemuck::cast_slice(&rows));
        let mut lists: [Vec<[f32; 8]>; 2] = Default::default();
        for (k, b) in self.yard.boxes.iter().enumerate() {
            let (p, q) = self.yard.place(k);
            lists[b.size].push([p.x, p.y, p.z, b.paint as f32 + b.burnt.min(0.99), q.x, q.y, q.z, q.w]);
        }
        for (l, b) in lists.iter().zip(&self.placed) {
            queue.write_buffer(b, 0, bytemuck::cast_slice(l));
        }
        queue.write_buffer(&self.gamma, 0, bytemuck::cast_slice(&[f32::from(!srgb), 0.0, 0.0, 0.0]));
        // depth runs from 1 near to 0 far away
        let aspect = size[0] as f32 / size[1].max(1) as f32;
        let tall = (eye.fov.to_radians() * 0.5).tan() * if aspect < 1.0 { 1.0 / aspect } else { 1.0 };
        let near = 0.3;
        let lens = Mat4::from_cols_array(&[1.0 / (tall * aspect), 0.0, 0.0, 0.0, 0.0, 1.0 / tall, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, near, 0.0]);
        let vp = lens * look_at_mat4(eye.at, eye.to, Vec3::Y);
        let sun = SUN.normalize();
        let mid = self.at() + Vec3::new(10.0, 15.0, 0.0);
        // whole steps of the map, so that shadows do not crawl
        let turn = look_at_mat4(sun * 300.0, Vec3::ZERO, Vec3::Y);
        let reach = 150.0;
        let step = 2.0 * reach / SUN_MAP as f32;
        let c = turn.transform_point3(mid);
        let c = (Vec2::new(c.x, c.y) / step).round() * step;
        let flat = orthographic(c.x - reach, c.x + reach, c.y - reach, c.y + reach, -300.0, 900.0);
        let sun_vp = flat * turn;
        let flip = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));
        let globals = |vp: Mat4, at: Vec3, mirrored: f32, size: [u32; 2]| {
            // the far plane is at infinity: any point on the ray will do
            let inv = vp.inverse() * Mat4::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 1.0]);
            let mut u = Vec::with_capacity(60);
            for m in [vp, inv, sun_vp] {
                u.extend(m.to_cols_array());
            }
            u.extend([at.x, at.y, at.z, self.time, sun.x, sun.y, sun.z, mirrored, self.gills, size[0] as f32, size[1] as f32, SUN_MAP as f32]);
            u
        };
        queue.write_buffer(&self.globals[0], 0, bytemuck::cast_slice(&globals(vp, eye.at, 0.0, size)));
        // the mirrored picture is turned over again when it is read, so it lines up with the screen
        queue.write_buffer(&self.globals[1], 0, bytemuck::cast_slice(&globals(vp * flip, eye.at * Vec3::new(1.0, -1.0, 1.0), 1.0, size)));
        queue.write_buffer(&self.globals[2], 0, bytemuck::cast_slice(&globals(sun_vp, eye.at, 0.0, size)));

        let mut enc = dev.create_command_encoder(&Default::default());
        let shot = Shot { view_proj: vp, eye: eye.at, reversed_depth: true, sun, sun_colour: Vec3::new(6.4, 4.7, 3.1), sky: Vec3::new(0.60, 0.61, 0.70), ground: Vec3::new(0.34, 0.30, 0.25), picture: 0 };
        let air = &mut self.air;
        air.veil.prepare(dev, queue, &mut enc, &air.dust.volume(), &air.dust_look, &shot, &mut air.dust_drawn);
        air.veil.prepare(dev, queue, &mut enc, &air.fire.volume(), &air.fire_look, &shot, &mut air.fire_drawn);
        let air = &self.air;
        let solids = |p: &mut wgpu::RenderPass, skin: &wgpu::RenderPipeline, boxes: &wgpu::RenderPipeline| {
            p.set_pipeline(skin);
            for s in self.skin.iter().filter(|s| s.count > 0) {
                p.set_vertex_buffer(0, s.vertices.slice(..));
                p.set_index_buffer(s.indices.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..s.count, 0, 0..1);
            }
            p.set_pipeline(boxes);
            for k in 0..2 {
                p.set_vertex_buffer(0, self.boxes[k].vertices.slice(..));
                p.set_vertex_buffer(1, self.placed[k].slice(..));
                p.set_index_buffer(self.boxes[k].indices.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..self.boxes[k].count, 0, 0..self.counts[k]);
            }
        };
        let deep = |view, far: f32, keep: bool| {
            Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(far), store: if keep { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard } }), stencil_ops: None })
        };
        fn onto<'a>(view: &'a wgpu::TextureView, to: Option<&'a wgpu::TextureView>) -> Option<wgpu::RenderPassColorAttachment<'a>> {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: to,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: if to.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store } },
            })
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("sun"), depth_stencil_attachment: deep(&self.sun_view, 1.0, true), ..Default::default() });
            p.set_bind_group(0, &self.shadow_bind, &[]);
            solids(&mut p, &self.lines.skin_sun, &self.lines.boxes_sun);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("mirror"), color_attachments: &[onto(&t.mirror_color, Some(&t.mirror))], depth_stencil_attachment: deep(&t.mirror_depth, 0.0, false), ..Default::default() });
            p.set_bind_group(0, &t.world[1], &[]);
            p.set_bind_group(1, air.fire_drawn.surface(), &[]);
            p.set_bind_group(2, air.dust_drawn.surface(), &[]);
            solids(&mut p, &self.lines.skin, &self.lines.boxes);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("scene"), color_attachments: &[onto(&t.color, Some(&t.scene))], depth_stencil_attachment: deep(&t.depth, 0.0, true), ..Default::default() });
            p.set_bind_group(0, &t.world[0], &[]);
            p.set_bind_group(1, air.fire_drawn.surface(), &[]);
            p.set_bind_group(2, air.dust_drawn.surface(), &[]);
            solids(&mut p, &self.lines.skin, &self.lines.boxes);
            p.set_pipeline(&self.lines.land);
            p.draw(0..18, 0..1);
            p.set_pipeline(&self.lines.sky);
            p.draw(0..3, 0..1);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("flat depth"), depth_stencil_attachment: deep(&t.flat, 0.0, true), ..Default::default() });
            p.set_pipeline(&self.veil_deep);
            p.set_bind_group(0, &t.world[0], &[]);
            p.set_bind_group(1, &t.deep, &[]);
            p.draw(0..3, 0..1);
        }
        let boxes = [&air.dust_drawn, &air.fire_drawn];
        air.veil.draw(dev, &mut enc, if air.fire_left > 0.0 { &boxes[..] } else { &boxes[..1] }, &t.flat, &t.scene);
        for (view, line, bind) in [(&t.small[0], &self.lines.bright, 0), (&t.small[1], &self.lines.blur[0], 1), (&t.small[0], &self.lines.blur[1], 2), (out, &self.lines.film, 3)] {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("finish"), color_attachments: &[onto(view, None)], ..Default::default() });
            p.set_pipeline(line);
            p.set_bind_group(0, &t.world[0], &[]);
            p.set_bind_group(1, &t.binds[bind], &[]);
            p.draw(0..3, 0..1);
        }
        queue.submit([enc.finish()]);
    }
}

fn pose_at(u: &Undertow, w: &Walk, t: f32, mood: Mood) -> Pose {
    let mut p = w.pose(u, t, mood, |_, _| 0.0);
    p.at.x += START;
    p
}

fn look_at_mat4(eye: Vec3, to: Vec3, up: Vec3) -> Mat4 {
    let back = (eye - to).normalize_or(Vec3::Z);
    let right = up.cross(back).normalize_or(Vec3::X);
    Mat4::from_cols(right.extend(0.0), back.cross(right).extend(0.0), back.extend(0.0), eye.extend(1.0)).inverse()
}

fn orthographic(l: f32, r: f32, b: f32, t: f32, near: f32, far: f32) -> Mat4 {
    let (w, h, d) = (r - l, t - b, near - far);
    Mat4::from_cols_array(&[2.0 / w, 0.0, 0.0, 0.0, 0.0, 2.0 / h, 0.0, 0.0, 0.0, 0.0, 1.0 / d, 0.0, -(r + l) / w, -(t + b) / h, near / d, 1.0])
}

fn rows(m: &Affine3A) -> [f32; 12] {
    let (a, b, c, t) = (m.matrix3.x_axis, m.matrix3.y_axis, m.matrix3.z_axis, m.translation);
    [a.x, b.x, c.x, t.x, a.y, b.y, c.y, t.y, a.z, b.z, c.z, t.z]
}
