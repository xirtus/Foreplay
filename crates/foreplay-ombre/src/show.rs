// SPDX-License-Identifier: MPL-2.0
//! Small scenes in a glass tank, as a photographer sets them up: ink's falling rings, blood, paint.

use crate::beads::Beads;
use crate::cloud::{Cloud, Drop, Mover, Spring, Tank};
use crate::picture::{Care, Drawn, Picture, Shot};
use crate::fat::Oil;
use crate::stuff::{Stuff, Water};
use bevy_math::{Mat3, Mat4, Vec3, Vec4};

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// A scene and what still has to happen in it.
#[derive(Debug)]
pub struct Scene {
    pub cloud: Cloud,
    pub fat: Option<Beads>,
    leaks: Vec<(f32, f32, Vec3, f32, f32)>,
    /// When each drop falls in.
    drops: Vec<(f32, Drop)>,
    springs: Vec<(f32, f32, Spring)>,
    movers: Vec<(f32, f32, Mover)>,
    /// What swims through, and bleeds, at any time.
    alive: Option<fn(f32) -> (Vec<Spring>, Vec<Mover>)>,
    pub eye: Vec3,
    pub target: Vec3,
    /// Up and down, degrees.
    pub angle: f32,
    pub sun: Vec3,
    pub sun_colour: Vec3,
    pub sky: Vec3,
    /// The paper behind, in the middle and at the edges.
    pub paper: [Vec3; 2],
}

pub const SCENES: [&str; 5] = ["blood", "paint", "ink", "fat", "sea"];

/// A wounded shark goes through from left to right, bleeding with each beat of its heart, and four
/// seconds later another comes back through what it left.
fn hunt(t: f32) -> (Vec<Spring>, Vec<Mover>) {
    let body = |t: f32, way: f32, y: f32, z: f32| {
        let along = |t: f32| Vec3::new(way * (-2.7 + 1.1 * t), y + 0.12 * (t * 0.9).sin(), z + 0.25 * (t * 0.7).sin());
        let (nose, v) = (along(t), (along(t + 0.01) - along(t)) * 100.0);
        let ahead = v.normalize();
        let side = ahead.cross(Vec3::Y).normalize();
        // its back half swings twice in three seconds
        let sway = |k: f32| (side * (4.2 * t - 3.0 * k).sin() * 0.17 * k * k, side * (4.2 * t - 3.0 * k).cos() * 0.71 * k * k);
        let at = |k: f32| nose - ahead * 2.2 * k + sway(k).0;
        let round = [0.05, 0.19, 0.17, 0.08, 0.05];
        let ks = [0.0, 0.28, 0.55, 0.8, 1.0];
        let all: Vec<_> = (0..4).map(|i| Mover { from: at(ks[i]), to: at(ks[i + 1]), radius: [round[i], round[i + 1]], velocity: v + sway(0.5 * (ks[i] + ks[i + 1])).1, grip: 60.0 }).collect();
        (all, at(0.35) + (Vec3::Y * 0.5 + Vec3::Z).normalize() * 0.21, v)
    };
    let (mut springs, mut movers) = (Vec::new(), Vec::new());
    if t < 5.6 {
        let (all, hole, v) = body(t, 1.0, 0.1, 0.0);
        movers.extend(all);
        let beat = 0.35 + 1.3 * (0.5 + 0.5 * (t * 4.4).sin()).powi(3);
        springs.push(Spring { at: hole, velocity: Vec3::new(-0.1, 0.25, 0.8) * beat, radius: 0.007, flow: 5.5e-5 * beat, stuff: 0, going: v });
    }
    if t > 5.0 {
        movers.extend(body(t - 5.0, -1.0, -0.12, 0.1).0);
    }
    (springs, movers)
}

fn look_at(eye: Vec3, to: Vec3) -> Mat4 {
    let back = (eye - to).normalize();
    let right = Vec3::Y.cross(back).normalize();
    Mat4::from_cols(right.extend(0.0), back.cross(right).extend(0.0), back.extend(0.0), eye.extend(1.0)).inverse()
}

/// Endless view with the nearest depth at 1.
fn lens(up: f32, wide: f32, near: f32) -> Mat4 {
    let f = 1.0 / (up * 0.5).tan();
    Mat4::from_cols(Vec4::new(f / wide, 0.0, 0.0, 0.0), Vec4::new(0.0, f, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, -1.0), Vec4::new(0.0, 0.0, near, 0.0))
}

impl Scene {
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, name: &str, cells: u32, room: Option<u32>) -> Self {
        let mm = 1e-3;
        let fall = |t: f32, x: f32, y: f32, z: f32, r: f32, v: f32, stuff| (t, Drop { at: Vec3::new(x, y, z) * mm, radius: r * mm, velocity: Vec3::NEG_Y * v, stuff, ragged: 0.035 });
        let (tank, water, stuffs, drops) = match name {
            "blood" => (
                Tank::around(Vec3::ZERO, Vec3::new(48.0, 72.0, 48.0) * mm, cells, true),
                Water::SEA,
                vec![Stuff::blood(150.0)],
                vec![fall(0.0, -1.0, 32.0, 0.0, 2.1, 0.16, 0), fall(0.55, 2.0, 32.0, 1.5, 1.9, 0.20, 0), fall(1.5, -4.0, 32.0, -2.0, 2.0, 0.14, 0)],
            ),
            "paint" => (
                Tank::around(Vec3::ZERO, Vec3::new(72.0, 72.0, 48.0) * mm, cells, true),
                Water::FRESH,
                vec![Stuff::yellow(), Stuff::blue(), Stuff::magenta(), Stuff::white()],
                vec![
                    fall(0.0, -7.0, 32.0, 0.0, 2.6, 0.18, 0),
                    fall(0.15, 5.0, 32.0, 2.0, 2.6, 0.18, 1),
                    fall(0.5, 0.0, 32.0, -4.0, 2.6, 0.20, 2),
                    fall(0.9, -1.0, 32.0, 4.0, 2.4, 0.22, 3),
                    fall(1.3, 4.0, 32.0, -1.0, 2.4, 0.20, 0),
                    fall(1.6, -5.0, 32.0, 2.0, 2.4, 0.20, 1),
                ],
            ),
            "sea" => (Tank::around(Vec3::ZERO, Vec3::new(4.8, 2.7, 2.7), cells, false), Water::SEA, vec![Stuff::blood(55.0)], vec![]),
            "fat" => (
                Tank::around(Vec3::ZERO, Vec3::new(64.0, 80.0, 48.0) * mm, cells, true),
                Water::SEA,
                vec![Stuff::blood(150.0)],
                vec![],
            ),
            _ => (
                Tank::around(Vec3::ZERO, Vec3::new(48.0, 72.0, 48.0) * mm, cells, true),
                Water::FRESH,
                vec![Stuff { density: 1012.0, thickness: 1.2, scatter: [0.0; 8], ..Stuff::blue() }],
                vec![fall(0.0, 0.0, 32.0, 0.0, 1.7, 0.1, 0)],
            ),
        };
        let mut cloud = Cloud::new(dev, queue, tank, water, &stuffs, room.unwrap_or(if name == "sea" { 1_000_000 } else { 2_600_000 }));
        cloud.longest = 0.55;
        cloud.fineness = cells as f32 * 0.24;
        cloud.crowd = 150;
        let mut fat = None;
        let (mut springs, mut leaks) = (Vec::new(), Vec::new());
        if name == "fat" {
            fat = Some(Beads::new(dev, &cloud, Oil::LIVER, 768));
            let at = Vec3::new(2.0, -14.0, 0.0) * mm;
            leaks.push((0.0, 5.0, at, 0.9e-3, 1.6e-7));
            springs.push((0.0, 2.2, Spring { at, velocity: Vec3::new(-0.02, 0.16, 0.01), radius: 1.3e-3, flow: 3.2e-7, stuff: 0, going: Vec3::ZERO }));
        }
        let mut scene = Self {
            cloud,
            fat,
            leaks,
            drops,
            springs,
            movers: Vec::new(),
            alive: None,
            eye: Vec3::new(0.02, 0.006, 0.20),
            target: Vec3::new(0.0, -0.003, 0.0),
            angle: 21.0,
            sun: Vec3::new(0.35, 0.9, 0.45),
            sun_colour: Vec3::splat(1.15),
            sky: Vec3::splat(0.75),
            paper: [Vec3::new(0.98, 0.97, 0.95), Vec3::new(0.62, 0.64, 0.66)],
        };
        if name == "fat" {
            scene.eye.y = 0.003;
            scene.target.y = -0.001;
            scene.angle = 23.0;
        }
        if name == "sea" {
            let c = &mut scene.cloud;
            c.fineness = 24.0;
            c.restless = 0.015;
            c.longest = 0.22;
            // the sea's own slow turning
            c.turn = Mat3::from_cols(Vec3::new(0.0, 0.015, -0.03), Vec3::new(0.05, 0.0, 0.02), Vec3::new(0.03, -0.02, 0.0));
            scene.alive = Some(hunt);
            scene.eye = Vec3::new(0.5, -0.15, 4.4);
            scene.target = Vec3::new(0.0, 0.0, 0.0);
            scene.angle = 29.0;
            scene.sun = Vec3::new(0.25, 0.95, 0.25);
            // four metres down, where some red is left
            scene.sun_colour = Vec3::new(0.75, 1.02, 1.0);
            scene.sky = Vec3::new(0.21, 0.42, 0.50);
            scene.paper = [Vec3::new(0.12, 0.40, 0.50), Vec3::new(0.015, 0.10, 0.16)];
        }
        scene
    }

    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        let t = self.cloud.time();
        let due: Vec<_> = self.drops.iter().filter(|d| d.0 <= t + 0.5 * dt).map(|d| d.1).collect();
        self.drops.retain(|d| d.0 > t + 0.5 * dt);
        for d in due {
            self.cloud.drop(&d);
        }
        let on = |a: f32, b: f32| (a..b).contains(&t);
        let mut springs: Vec<_> = self.springs.iter().filter(|s| on(s.0, s.1)).map(|s| s.2).collect();
        let mut movers: Vec<_> = self.movers.iter().filter(|s| on(s.0, s.1)).map(|s| s.2).collect();
        if let Some(alive) = self.alive {
            let more = alive(t);
            springs.extend(more.0);
            movers.extend(more.1);
        }
        self.cloud.step(dev, queue, dt, &springs, &movers);
        if let Some(b) = &mut self.fat {
            for &(from, to, at, radius, flow) in &self.leaks {
                if (from..to).contains(&t) {
                    b.leak(at, Vec3::Y * flow / (std::f32::consts::PI * radius * radius), radius, flow, dt);
                }
            }
            let tank = self.cloud.tank();
            for _ in 0..4 {
                b.step(dev, queue, &self.cloud, dt / 4.0, tank.origin.y + tank.size().y - 4e-3);
            }
        }
    }

    #[must_use]
    pub fn shot(&self, size: (u32, u32)) -> Shot {
        let view = look_at(self.eye, self.target);
        let clip = lens(self.angle.to_radians(), size.0 as f32 / size.1 as f32, 0.01);
        Shot { view_proj: clip * view, eye: self.eye, reversed_depth: true, sun: self.sun, sun_colour: self.sun_colour, sky: self.sky }
    }
}

/// Paper, camera and film.
#[derive(Debug)]
pub struct Stage {
    size: (u32, u32),
    picture: Picture,
    hdr: wgpu::TextureView,
    numbers: wgpu::Buffer,
    group: wgpu::BindGroup,
    empty: wgpu::BindGroup,
    paper: wgpu::RenderPipeline,
    film: wgpu::RenderPipeline,
    drawn: Drawn,
}

impl Stage {
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, care: Care, size: (u32, u32), out: wgpu::TextureFormat) -> Self {
        let picture = Picture::new(dev, queue, HDR);
        let drawn = picture.drawn(dev, queue, &scene.cloud, care);
        let texture = |w, h| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("ombre stage"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let (hdr, nothing) = (texture(size.0, size.1), texture(1, 1));
        let numbers = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("ombre stage"), size: 48, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let f = wgpu::ShaderStages::FRAGMENT;
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ombre stage"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: f, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: f, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let bind = |t| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ombre stage"), layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: numbers.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(t) }] });
        let (group, empty) = (bind(&hdr), bind(&nothing));
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ombre stage"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/stage.wgsl").into()) });
        let lay = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ombre stage"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let line = |entry, format| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&lay),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("full_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self { size, paper: line("paper_fs", HDR), film: line("film_fs", out), picture, hdr, numbers, group, empty, drawn }
    }

    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, to: &wgpu::TextureView) {
        let [mid, rim] = scene.paper;
        let n = [mid.extend(0.42), rim.extend(1.6), Vec3::new(self.size.0 as f32, self.size.1 as f32, 1.0).extend(0.0)];
        queue.write_buffer(&self.numbers, 0, bytemuck::cast_slice(&n.map(|v| v.to_array())));
        let mut enc = dev.create_command_encoder(&Default::default());
        self.picture.prepare(dev, queue, &mut enc, &scene.cloud, &mut self.drawn, &scene.shot(self.size), self.size, false);
        full(&mut enc, &self.hdr, &self.paper, &self.empty);
        self.picture.draw(dev, queue, &mut enc, &scene.cloud, &mut self.drawn, scene.fat.as_ref(), None, &self.hdr);
        full(&mut enc, to, &self.film, &self.group);
        queue.submit([enc.finish()]);
    }
}

fn full(enc: &mut wgpu::CommandEncoder, to: &wgpu::TextureView, line: &wgpu::RenderPipeline, group: &wgpu::BindGroup) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ombre stage"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: to, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(line);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}
