// SPDX-License-Identifier: MPL-2.0
//! Films of fire, smoke and dust, and how long they take to work out.
//!
//! `flame --scene petrol|fire|breath|collapse [--seconds S] [--fps N] [--from S] [--cells N]
//! [--size WxH] [--shrink N] [--out DIR]` writes numbered pictures.
//! `flame --scene petrol --bench 120` draws without writing and prints the time of each part.

use bevy_math::{Mat4, Vec3};
use foreplay_flame::blast::Blast;
use foreplay_flame::breath::Breath;
use foreplay_flame::gas::{Gas, Nature, Puff, Room, Solid, Source};
use foreplay_flame::steel::Bar;
use foreplay_veil::{Drawn, Look, SURFACE_WGSL, Shot, Veil};
use std::path::PathBuf;
use std::time::Instant;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Numbers {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    sky: [f32; 4],
    size: [f32; 4],
}

struct Options {
    scene: String,
    seconds: f32,
    from: f32,
    fps: u32,
    cells: u32,
    size: (u32, u32),
    shrink: u32,
    out: PathBuf,
    bench: Option<u32>,
}

fn options() -> Options {
    let mut o = Options { scene: "petrol".into(), seconds: 4.0, from: 0.0, fps: 24, cells: 128, size: (1280, 720), shrink: 1, out: PathBuf::from("flame"), bench: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        let whole = || v.parse::<u32>().expect("whole number");
        match a.as_str() {
            "--scene" => o.scene = v,
            "--seconds" => o.seconds = v.parse().expect("seconds"),
            "--from" => o.from = v.parse().expect("seconds"),
            "--fps" => o.fps = whole(),
            "--cells" => o.cells = whole(),
            "--shrink" => o.shrink = whole(),
            "--out" => o.out = PathBuf::from(v),
            "--bench" => o.bench = Some(whole()),
            "--size" => {
                let (w, h) = v.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            _ => panic!("unknown option {a}"),
        }
    }
    o
}

/// What happens in a film.
struct Scene {
    gas: Gas,
    look: Look,
    eye: Vec3,
    target: Vec3,
    /// Degrees, up and down.
    angle: f32,
    sun: Vec3,
    /// Ground: 0 dry earth, 1 asphalt.
    ground: f32,
    blocks: Vec<([f32; 3], [f32; 3], [f32; 3])>,
    bars: Vec<Bar>,
    blast: Option<(f32, Blast)>,
    breath: Option<Breath>,
    fire: Vec<Source>,
    tower: Option<Tower>,
}

/// A stand-in for a tower that is brought down: a block that goes into its own dust. The real thing
/// is `foreplay-hometown`'s business; this only shows what the dust does.
struct Tower {
    half: Vec3,
    fallen: f32,
    speed: f32,
    dice: u32,
}

impl Tower {
    fn dice(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }

    /// A place on the outline, `k` = 0..1 around, and the way out of it.
    fn edge(&self, k: f32) -> (Vec3, Vec3) {
        let (x, z) = (self.half.x, self.half.z);
        let long = k * 4.0 * (x + z);
        match long {
            l if l < 2.0 * x => (Vec3::new(l - x, 0.0, z), Vec3::Z),
            l if l < 2.0 * (x + z) => (Vec3::new(x, 0.0, z - (l - 2.0 * x)), Vec3::X),
            l if l < 2.0 * (2.0 * x + z) => (Vec3::new(x - (l - 2.0 * (x + z)), 0.0, -z), Vec3::NEG_Z),
            l => (Vec3::new(-x, 0.0, l - 2.0 * (2.0 * x + z) - z), Vec3::NEG_X),
        }
    }

    fn step(&mut self, t: f32, dt: f32, puffs: &mut Vec<Puff>) {
        let tall = self.half.y * 2.0;
        // charges on three floors, from the middle outwards
        for (floor, at) in [(4.0, 0.25), (30.0, 0.5), (62.0, 0.7)] {
            for i in 0..36 {
                let k = i as f32 / 36.0;
                let late = at + (k * std::f32::consts::TAU).sin().abs() * 0.18;
                if t >= late && t < late + 0.12 {
                    let (p, out) = self.edge(k);
                    puffs.push(Puff { at: p + Vec3::Y * floor + out * 2.0, radius: 3.0, velocity: out * 26.0, drags: 60.0, dust: 14.0 * dt / 0.12, ..Puff::default() });
                }
            }
        }
        if t < 1.0 || self.fallen >= tall {
            return;
        }
        self.speed += 6.4 * dt;
        self.fallen += self.speed * dt;
        let top = (tall - self.fallen).max(0.0);
        // each floor that comes down squeezes the air below it out at the foot, dust and all
        let around = 4.0 * (self.half.x + self.half.z);
        let out_speed = self.speed * 4.0 * self.half.x * self.half.z / (around * 9.0);
        for _ in 0..160 {
            let k = self.dice();
            let (p, out) = self.edge(k);
            // gusts come out here and there, not all along the wall
            let ray = 0.35 + 1.5 * (0.5 + 0.5 * (k * 57.0 + (t * 1.7).sin() * 2.0).sin()) * (0.5 + 0.5 * (k * 23.0 + 1.3 + t * 0.9).sin());
            let up = self.dice();
            let aside = Vec3::new(self.dice() - 0.5, 0.0, self.dice() - 0.5);
            let v = (out + aside * 0.8) * out_speed * ray * 1.5 + Vec3::Y * out_speed * 0.9 * up * ray;
            puffs.push(Puff { at: p + out * 3.0 + Vec3::Y * (1.0 + 11.0 * up), radius: 5.5, velocity: v, drags: 130.0, dust: 1.15 * self.speed * ray * dt, ..Puff::default() });
        }
        // broken walls trail dust on the way down
        for _ in 0..60 {
            let k = self.dice();
            let (p, out) = self.edge(k);
            let y = self.dice().powi(2) * top;
            puffs.push(Puff { at: p + out * 1.5 + Vec3::Y * y, radius: 4.0, velocity: out * 5.0 - Vec3::Y * self.speed * 0.6, drags: 25.0, dust: 0.18 * self.speed * dt, ..Puff::default() });
        }
    }
}

impl Scene {
    fn new(dev: &wgpu::Device, queue: &wgpu::Queue, name: &str, cells: u32) -> Self {
        let sun = Vec3::new(-0.55, 0.62, 0.45);
        let gas = |size: Vec3, cells| Gas::new(dev, Room::on_ground(Vec3::ZERO, size, cells));
        let mut s = match name {
            "petrol" => Self::plain(gas(Vec3::new(44.0, 52.0, 44.0), cells), Vec3::new(6.0, 2.2, 62.0), Vec3::new(0.0, 14.0, 0.0), 38.0, sun),
            "fire" => Self::plain(gas(Vec3::new(7.0, 11.0, 7.0), cells), Vec3::new(2.0, 1.7, 12.5), Vec3::new(0.0, 3.0, 0.0), 40.0, sun),
            "breath" => Self::plain(gas(Vec3::new(64.0, 32.0, 28.0), cells), Vec3::new(2.0, 5.0, 46.0), Vec3::new(0.0, 9.0, 0.0), 38.0, sun),
            "collapse" => Self::plain(gas(Vec3::new(300.0, 130.0, 300.0), cells), Vec3::new(60.0, 22.0, 260.0), Vec3::new(0.0, 42.0, 0.0), 40.0, sun),
            _ => panic!("no scene {name}"),
        };
        match name {
            "petrol" => {
                s.blast = Some((0.1, Blast::new(Vec3::Y * 1.5, 11.0, Some(0.0), 5)));
                s.gas.nature = Nature::sized(18.0);
                s.gas.wind = Vec3::new(1.5, 0.0, 0.0);
                s.gas.cycles = 2;
                s.blocks = vec![([-15.0, 1.3, 9.0], [3.0, 1.3, 1.2], [0.42, 0.11, 0.07]), ([15.0, 1.6, -6.0], [1.2, 1.6, 4.0], [0.20, 0.24, 0.26])];
            }
            "fire" => {
                s.gas.nature = Nature::sized(1.5);
                s.gas.wind = Vec3::new(0.6, 0.0, 0.0);
                s.ground = 1.0;
                s.fire = vec![Source { from: Vec3::new(-0.7, 0.15, 0.0), to: Vec3::new(0.7, 0.15, 0.0), ..Source::fire(Vec3::ZERO, 0.75, 1.0) }];
                s.sun = Vec3::new(-0.75, 0.25, 0.45);
            }
            "breath" => {
                s.gas.nature = Nature::sized(5.0);
                s.gas.wind = Vec3::new(0.0, 0.0, 0.8);
                s.gas.cycles = 2;
                s.breath = Some(Breath { mouth: Vec3::new(-29.0, 14.0, 0.0), towards: Vec3::new(1.0, -0.10, 0.0), reach: 48.0, mouth_radius: 0.9, open: 0.0 });
                // a lattice pylon in the way
                let mut add = |a: Vec3, b: Vec3, r: f32| s.bars.push(Bar::new(a, b, r, 7, true));
                for level in 0..5 {
                    let (y0, y1) = (level as f32 * 4.0, level as f32 * 4.0 + 4.0);
                    let wide = |y: f32| 3.6 - y * 0.11;
                    let corner = |k: usize, y: f32| Vec3::new(6.0 + if k == 0 || k == 3 { -1.0 } else { 1.0 } * wide(y), y, if k < 2 { -1.0 } else { 1.0 } * wide(y));
                    for k in 0..4 {
                        let l = (k + 1) % 4;
                        add(corner(k, y0), corner(k, y1), 0.20);
                        add(corner(k, y1), corner(l, y1), 0.11);
                        add(corner(k, y0), corner(l, y1), 0.09);
                        add(corner(l, y0), corner(k, y1), 0.09);
                    }
                }
            }
            _ => {
                // storeys coming down inside their own plan, floor after floor
                s.gas.wind = Vec3::new(2.0, 0.0, 0.5);
                s.look.dust = Vec3::new(0.90, 0.86, 0.80);
                s.gas.nature = Nature { stir: 26.0, stir_cells: 3.0, swirl: 0.8, ..Nature::sized(30.0) };
                s.gas.cycles = 2;
                s.tower = Some(Tower { half: Vec3::new(21.0, 50.0, 13.0), fallen: 0.0, speed: 0.0, dice: 1 });
                s.blocks.push(([0.0, 50.0, 0.0], [21.0, 50.0, 13.0], [0.52, 0.45, 0.37]));
                for (x, z, h, w) in [(-85.0, -30.0, 34.0, 18.0), (88.0, -20.0, 46.0, 20.0), (-20.0, -95.0, 60.0, 24.0), (62.0, -100.0, 38.0, 22.0), (-95.0, 45.0, 20.0, 16.0)] {
                    s.blocks.push(([x, h * 0.5, z], [w, h * 0.5, w * 0.8], [0.40, 0.35, 0.30]));
                }
            }
        }
        let solids: Vec<Solid> = s.blocks.iter().map(|b| Solid { centre: b.0.into(), half: b.1.into(), turn: Default::default() }).collect();
        s.gas.set_solids(queue, &solids);
        s
    }

    fn plain(gas: Gas, eye: Vec3, target: Vec3, angle: f32, sun: Vec3) -> Self {
        Self { gas, look: Look::default(), eye, target, angle, sun: sun.normalize(), ground: 0.0, blocks: Vec::new(), bars: Vec::new(), blast: None, breath: None, fire: Vec::new(), tower: None }
    }

    fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        let t = self.gas.time();
        let mut sources = self.fire.clone();
        let mut puffs = Vec::new();
        if let Some((_, b)) = self.blast.as_mut().filter(|(at, _)| t >= *at) {
            let (mut bursts, mut trails) = (Vec::new(), Vec::new());
            b.feed(dt, &mut bursts, &mut trails);
            sources.extend(bursts.into_iter().map(Source::from));
            puffs.extend(trails.into_iter().map(Puff::from));
        }
        if let Some(b) = &mut self.breath {
            b.open = ((t - 0.2) * 4.0).clamp(0.0, 1.0) * ((6.5 - t) * 2.0).clamp(0.0, 1.0);
            // the head sways
            b.towards = Vec3::new(1.0, -0.12 + 0.07 * (t * 0.9).sin(), 0.05 * (t * 1.3).sin());
            sources.extend(b.source());
            let b = *b;
            for bar in &mut self.bars {
                bar.step(dt, 25.0, 0.0, |p| {
                    let g = b.gust(p);
                    (g.temperature, g.speed)
                });
            }
        }
        if let Some(t_) = &mut self.tower {
            t_.step(t, dt, &mut puffs);
            self.blocks[0].0[1] = t_.half.y - t_.fallen;
        }
        self.gas.step(dev, queue, dt, &sources, &puffs);
    }
}

fn main() {
    let o = options();
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("a graphics card");
    let info = adapter.get_info();
    println!("{} ({:?}, {:?})", info.name, info.device_type, info.backend);
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let mut s = Scene::new(&dev, &queue, &o.scene, o.cells);
    let room = s.gas.room();
    println!("{} cells of {:.2} m", room.cells, room.cell);

    let mut veil = Veil::new(&dev, &queue, HDR);
    veil.shrink = o.shrink;
    let mut drawn = veil.drawn(&dev, room.cells);
    let stage = Stage::new(&dev, &veil, o.size);
    std::fs::create_dir_all(&o.out).expect("folder");

    let steps = 60 / o.fps.min(60);
    let dt = 1.0 / (o.fps * steps) as f32;
    let wait = |dev: &wgpu::Device| {
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    };
    if let Some(many) = o.bench {
        let mut spent = [0.0f64; 3];
        for i in 0..many + 60 {
            let t = Instant::now();
            s.step(&dev, &queue, dt);
            wait(&dev);
            let a = t.elapsed();
            let t = Instant::now();
            let b = stage.draw(&dev, &queue, &veil, &mut drawn, &s, i, &wait);
            if i >= 60 {
                for (sum, v) in spent.iter_mut().zip([a.as_secs_f64(), b, t.elapsed().as_secs_f64() - b]) {
                    *sum += v * 1000.0 / f64::from(many);
                }
            }
        }
        println!("ms a frame: gas {:.2}, light in the gas {:.2}, picture with the stage {:.2}", spent[0], spent[1], spent[2]);
        return;
    }
    let mut picture = 0;
    for frame in 0..(o.seconds * o.fps as f32) as u32 {
        let t = Instant::now();
        for _ in 0..steps {
            s.step(&dev, &queue, dt);
        }
        wait(&dev);
        let gas = t.elapsed();
        if (frame + 1) as f32 / (o.fps as f32) < o.from {
            continue;
        }
        let t = Instant::now();
        stage.draw(&dev, &queue, &veil, &mut drawn, &s, frame, &wait);
        let path = o.out.join(format!("{picture:04}.png"));
        stage.save(&dev, &queue, &path);
        println!("{} at {:.2} s: gas {gas:.1?}, picture {:.1?}", path.display(), s.gas.time(), t.elapsed());
        picture += 1;
    }
}

struct Stage {
    size: (u32, u32),
    numbers: wgpu::Buffer,
    blocks: wgpu::Buffer,
    rods: wgpu::Buffer,
    scene: wgpu::RenderPipeline,
    develop: wgpu::RenderPipeline,
    scene_group: wgpu::BindGroup,
    develop_group: wgpu::BindGroup,
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    out: wgpu::Texture,
}

impl Stage {
    fn new(dev: &wgpu::Device, veil: &Veil, size: (u32, u32)) -> Self {
        let buffer = |size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("stage"), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let numbers = buffer(size_of::<Numbers>() as u64, wgpu::BufferUsages::UNIFORM);
        let blocks = buffer(48 * 64, wgpu::BufferUsages::STORAGE);
        let rods = buffer(48 * 4096, wgpu::BufferUsages::STORAGE);
        let texture = |format, usage| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("stage"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let hdr = texture(HDR, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let depth = texture(wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let out = texture(wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_SRC);
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let f = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: f, ty, count: None };
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true });
        let scene_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("stage"), entries: &[entry(0, buf(wgpu::BufferBindingType::Uniform)), entry(1, read), entry(2, read)] });
        let develop_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("develop"),
            entries: &[
                entry(3, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(4, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let code = format!("{}\n{}", SURFACE_WGSL.replace("VEIL_GROUP", "1"), include_str!("../../shaders/stage.wgsl"));
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("stage"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let line = |entry, groups: &[Option<&wgpu::BindGroupLayout>], format, deep| {
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: groups, immediate_size: 0 });
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: deep,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let deep = wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() };
        let scene = line("fs", &[Some(&scene_layout), Some(veil.surface_layout())], HDR, Some(deep));
        let develop = line("develop", &[Some(&develop_layout)], wgpu::TextureFormat::Rgba8Unorm, None);
        let bind = |layout, all: &[(u32, wgpu::BindingResource<'_>)]| {
            let entries: Vec<_> = all.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        let scene_group = bind(&scene_layout, &[(0, numbers.as_entire_binding()), (1, blocks.as_entire_binding()), (2, rods.as_entire_binding())]);
        let develop_group = bind(&develop_layout, &[(3, wgpu::BindingResource::TextureView(&hdr)), (4, wgpu::BindingResource::Sampler(&lin))]);
        Self { size, numbers, blocks, rods, scene, develop, scene_group, develop_group, hdr, depth, out }
    }

    /// Draws one picture; gives back the seconds the light in the gas took.
    #[allow(deprecated, clippy::too_many_arguments)]
    fn draw(&self, dev: &wgpu::Device, queue: &wgpu::Queue, veil: &Veil, drawn: &mut Drawn, s: &Scene, picture: u32, wait: &dyn Fn(&wgpu::Device)) -> f64 {
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let angle = s.angle.to_radians();
        let view_proj = Mat4::perspective_infinite_reverse_rh(angle, w / h, 0.1) * Mat4::look_at_rh(s.eye, s.target, Vec3::Y);
        let sun_colour = Vec3::new(3.6, 3.1, 2.5) * (0.35 + s.sun.y);
        let sky = Vec3::new(0.55, 0.72, 1.0) * 0.55;
        let mut rods: Vec<[f32; 12]> = Vec::new();
        for b in &s.bars {
            for k in b.knots.windows(2).filter(|k| !k[0].parted) {
                let g = k[0].heat.glow();
                rods.push([k[0].at.x, k[0].at.y, k[0].at.z, k[0].radius, k[1].at.x, k[1].at.y, k[1].at.z, 0.16, g.x, g.y, g.z, 0.0]);
            }
            for d in &b.drops {
                let g = foreplay_flame::steel::glow(d.temperature);
                let e = d.at - d.velocity * 0.012;
                rods.push([d.at.x, d.at.y, d.at.z, d.radius, e.x, e.y, e.z, 0.16, g.x, g.y, g.z, 0.0]);
            }
        }
        rods.truncate(4096);
        let blocks: Vec<[f32; 12]> = s.blocks.iter().map(|(m, h, c)| [m[0], m[1], m[2], 0.0, h[0], h[1], h[2], 0.0, c[0], c[1], c[2], 0.0]).collect();
        let numbers = Numbers {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            eye: s.eye.extend(blocks.len() as f32).to_array(),
            sun: s.sun.extend(rods.len() as f32).to_array(),
            sun_colour: sun_colour.extend(s.ground).to_array(),
            sky: sky.extend(s.look.fire * 0.35).to_array(),
            size: [w, h, 2.0 * (angle * 0.5).tan() / h, 0.0],
        };
        queue.write_buffer(&self.numbers, 0, bytemuck::bytes_of(&numbers));
        if !blocks.is_empty() {
            queue.write_buffer(&self.blocks, 0, bytemuck::cast_slice(&blocks));
        }
        if !rods.is_empty() {
            queue.write_buffer(&self.rods, 0, bytemuck::cast_slice(&rods));
        }
        let shot = Shot { view_proj, eye: s.eye, reversed_depth: true, sun: s.sun, sun_colour, sky, ground: Vec3::new(0.28, 0.23, 0.18), picture };
        let t = Instant::now();
        let mut enc = dev.create_command_encoder(&Default::default());
        veil.prepare(dev, queue, &mut enc, &s.gas.volume(), &s.look, &shot, drawn);
        queue.submit([enc.finish()]);
        wait(dev);
        let spent = t.elapsed().as_secs_f64();

        let mut enc = dev.create_command_encoder(&Default::default());
        let attachment = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage"),
                color_attachments: &[attachment(&self.hdr)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &self.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            pass.set_pipeline(&self.scene);
            pass.set_bind_group(0, &self.scene_group, &[]);
            pass.set_bind_group(1, drawn.surface(), &[]);
            pass.draw(0..3, 0..1);
        }
        veil.draw(dev, &mut enc, &[drawn], &self.depth, &self.hdr);
        {
            let out = self.out.create_view(&Default::default());
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("develop"), color_attachments: &[attachment(&out)], ..Default::default() });
            pass.set_pipeline(&self.develop);
            pass.set_bind_group(0, &self.develop_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([enc.finish()]);
        wait(dev);
        spent
    }

    fn save(&self, dev: &wgpu::Device, queue: &wgpu::Queue, path: &std::path::Path) {
        let (w, h) = self.size;
        let row = (w * 4).next_multiple_of(256);
        let to = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = dev.create_command_encoder(&Default::default());
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) };
        enc.copy_texture_to_buffer(self.out.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &to, layout }, self.out.size());
        queue.submit([enc.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let data = to.slice(..).get_mapped_range().expect("mapped");
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            let line = &data[(y * row) as usize..][..(w * 4) as usize];
            rgb.extend(line.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
        }
        image::RgbImage::from_raw(w, h, rgb).expect("size").save(path).expect("save");
    }
}
