//! Port of `src/water/Spray.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! breaker spray (150 000 emitters sampled on the surf band, bucketed in a
//! 32² grid of culled sectors), impact splash crowns, the jet ski's chine and
//! rooster-tail spray (3072 particles reading the `JetWake` nozzle history in
//! `WaterShared`) and rock splashes. One analytic drag-limited flight per
//! particle; premultiplied blending that keeps the water-facing alpha tag.
//! WGSL: `shaders/spray.wgsl` (exact upstream text, embeds `coastalSampleWGSL(11)`).

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::manual_range_contains, clippy::collapsible_if, clippy::too_many_arguments)]
use crate::engine::bind;
use crate::engine::frustum::{aabb_in_frustum, dist_sq_point_to_aabb_xz, extract_frustum_planes_rz};
use crate::scene::js_math::lcg;
use crate::water::ocean_sim::OceanSim;

/// `SPRAY_WGSL`.
pub const SPRAY_WGSL: &str = include_str!("../../shaders/spray.wgsl");

const SPLASH_PER_IMPACT: u32 = 160;
const ROCK_SPLASH_PER_ROCK: usize = 128;
const HERO_SPLASH_PARTICLES: usize = 2048;
const ROCK_SECTOR_RADIUS: f64 = 32.0;
const BREAKER_GRID: usize = 32;
/// `JET_PARTICLES`.
pub const JET_PARTICLES: u32 = 3072;

/// A rock (or pile) that throws splashes: terrain's `shoreRocks` plus the hero rock.
#[derive(Clone, Copy, Debug)]
pub struct SprayRock {
    pub x: f64,
    pub z: f64,
    pub r: f64,
    pub hero: bool,
}

/// A culled instance range with its world AABB `[minX, minY, minZ, maxX, maxY, maxZ]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpraySector {
    pub first_instance: u32,
    pub count: u32,
    pub aabb: [f64; 6],
}

/// Packed emitter vec4s + sectors.
#[derive(Clone, Debug)]
pub struct Emitters {
    pub data: Vec<f32>,
    pub count: usize,
    pub sectors: Vec<SpraySector>,
}

/// `sampleEmitters(shore, count)`: rejection-sample the surf band (0.3..3.2 m
/// deep, within 150 m of the coast) and bucket emitters by 56 m cells.
pub fn sample_emitters(shore_data: &[f32], size: usize, extent: f64, count: usize) -> Emitters {
    let mut buckets: Vec<Option<Vec<f64>>> = vec![None; BREAKER_GRID * BREAKER_GRID];
    let mut seed = 11u32;
    let mut rand = || {
        seed = lcg(seed, 1664525, 1013904223);
        seed as f64 / 4294967296.0
    };
    let mut n = 0;
    let mut tries = 0;
    while n < count && tries < count * 400 {
        tries += 1;
        let i = (rand() * size as f64).floor() as usize;
        let j = (rand() * size as f64).floor() as usize;
        let k = (j * size + i) * 4;
        let depth = -(shore_data[k] as f64);
        let sdf = shore_data[k + 1] as f64;
        if depth < 0.3 || depth > 3.2 || sdf > 150.0 {
            continue;
        }
        let u = (i as f64 + rand()) / size as f64;
        let v = (j as f64 + rand()) / size as f64;
        let cell = (v * BREAKER_GRID as f64).floor() as usize * BREAKER_GRID + (u * BREAKER_GRID as f64).floor() as usize;
        let (a, b) = ((u - 0.5) * extent, (v - 0.5) * extent);
        let (c, d) = (rand(), rand());
        buckets[cell].get_or_insert_with(Vec::new).extend([a, b, c, d]);
        n += 1;
    }
    let mut out = vec![0f32; 4.max(n * 4)];
    let mut sectors = vec![];
    let mut first = 0;
    for b in buckets.iter().flatten() {
        let cnt = b.len() >> 2;
        for (o, v) in out[first * 4..].iter_mut().zip(b) {
            *o = *v as f32;
        }
        let (mut min_x, mut min_z, mut max_x, mut max_z) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for e in b.chunks_exact(4) {
            let (x, z) = (e[0], e[1]);
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if z < min_z {
                min_z = z;
            }
            if z > max_z {
                max_z = z;
            }
        }
        sectors.push(SpraySector { first_instance: first as u32, count: cnt as u32, aabb: [min_x - 6.5, -2.0, min_z - 6.5, max_x + 6.5, 7.0, max_z + 6.5] });
        first += cnt;
    }
    Emitters { data: out, count: n, sectors }
}

/// `rockParticleCount(rock)`.
fn rock_particle_count(r: &SprayRock) -> usize {
    if r.hero { HERO_SPLASH_PARTICLES } else { ROCK_SPLASH_PER_ROCK.min(48.max((r.r * ROCK_SPLASH_PER_ROCK as f64).ceil() as usize)) }
}

/// `packRockEmitters(rocks)`: one sector per run of rocks within 32 m (the hero
/// rock alone, its waterline arc stratified), seeds preserved across rocks.
pub fn pack_rock_emitters(rocks: &[SprayRock]) -> Emitters {
    let count: usize = rocks.iter().map(rock_particle_count).sum();
    let mut data = vec![0f32; 1.max(count) * 4];
    let mut sectors: Vec<SpraySector> = vec![];
    let mut open = false;
    let (mut seed, mut cursor, mut origin_x, mut origin_z) = (5u32, 0usize, 0.0, 0.0);
    for rock in rocks {
        let &SprayRock { x, z, r, hero } = rock;
        let (dx, dz) = (x - origin_x, z - origin_z);
        if !open || hero || dx * dx + dz * dz > ROCK_SECTOR_RADIUS * ROCK_SECTOR_RADIUS {
            origin_x = x;
            origin_z = z;
            sectors.push(SpraySector {
                first_instance: (cursor >> 2) as u32,
                count: 0,
                aabb: [f64::INFINITY, if hero { -5.0 } else { -2.0 }, f64::INFINITY, f64::NEG_INFINITY, if hero { 10.0 } else { 7.0 }, f64::NEG_INFINITY],
            });
            open = true;
        }
        let pad = 1.08 * r + if hero { 6.0 } else { 4.5 };
        let sector = sectors.last_mut().unwrap();
        let a = &mut sector.aabb;
        a[0] = a[0].min(x - pad);
        a[3] = a[3].max(x + pad);
        a[2] = a[2].min(z - pad);
        a[5] = a[5].max(z + pad);
        let particles = rock_particle_count(rock);
        sector.count += particles as u32;
        if hero {
            for k in 0..particles {
                data[cursor..cursor + 4].copy_from_slice(&[x as f32, z as f32, -r as f32, ((k as f64 + 0.5) / particles as f64) as f32]);
                cursor += 4;
            }
            open = false;
            continue;
        }
        for k in 0..ROCK_SPLASH_PER_ROCK {
            seed = lcg(seed, 1664525, 1013904223);
            if k >= particles {
                continue;
            }
            data[cursor..cursor + 4].copy_from_slice(&[x as f32, z as f32, r as f32, (seed as f64 / 4294967296.0) as f32]);
            cursor += 4;
        }
    }
    Emitters { data, count, sectors }
}

/// `spray.params` (one definition, in [`crate::water::water_shared`]).
pub use crate::water::water_shared::SprayParams;

/// Views and samplers Spray binds (`shore.*`, `sky.cube`, `samplers.*`).
#[derive(Clone, Copy)]
pub struct SprayInputs<'a> {
    pub shore: &'a wgpu::TextureView,
    pub travel: &'a wgpu::TextureView,
    pub surf: &'a wgpu::TextureView,
    pub history: &'a wgpu::TextureView,
    pub rock_field: &'a wgpu::TextureView,
    pub sky_cube: &'a wgpu::TextureView,
    pub lin_rep: &'a wgpu::Sampler,
    pub lin_clamp: &'a wgpu::Sampler,
}

/// `Spray`.
pub struct Spray {
    device: wgpu::Device,
    pub params: SprayParams,
    pub breaker_count: usize,
    pub breaker_sectors: Vec<SpraySector>,
    pub splash_count: u32,
    pub rock_count: usize,
    pub rock_sectors: Vec<SpraySector>,
    _emit_buf: wgpu::Buffer,
    _rock_buf: wgpu::Buffer,
    bgl1: wgpu::BindGroupLayout,
    breaker_pipe: wgpu::RenderPipeline,
    splash_pipe: wgpu::RenderPipeline,
    rock_pipe: wgpu::RenderPipeline,
    jet_pipe: wgpu::RenderPipeline,
    bg0: [wgpu::BindGroup; 2],
    bg1: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl Spray {
    /// `new Spray(device, sharedBuf, ocean, shore, sky, foamView, samplers, rocks, count = 150000)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        shared: &wgpu::Buffer,
        ocean: &OceanSim,
        shore_data: &[f32],
        shore_size: usize,
        shore_extent: f64,
        inputs: SprayInputs<'_>,
        rocks: &[SprayRock],
        count: usize,
    ) -> Self {
        use wgpu::util::DeviceExt;
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let em = sample_emitters(shore_data, shore_size, shore_extent, count);
        let rock = pack_rock_emitters(rocks);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let emit_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("uw-spray-emit"), contents: bytemuck::cast_slice(&em.data), usage: storage });
        let rock_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("uw-spray-rock"), contents: bytemuck::cast_slice(&rock.data), usage: storage });
        let (vf, v) = (S::VERTEX | S::FRAGMENT, S::VERTEX);
        let filtering = wgpu::SamplerBindingType::Filtering;
        let bgl0 = bind::layout(device, "uw-spray-g0", &[
            bind::uniform(0, vf),
            bind::sampler(1, vf, filtering),
            bind::sampler(2, vf, filtering),
            bind::tex(3, v, D::D2Array),
            bind::tex(4, v, D::D2),
            bind::tex(5, v, D::D2),
            bind::tex(6, v, D::D2),
            bind::tex(7, v, D::Cube),
            bind::tex(8, v, D::D2Array),
            bind::storage(9, v, true),
            bind::storage(10, v, true),
            bind::tex(11, v, D::D2Array),
        ]);
        let bgl1 = bind::layout(device, "uw-spray-g1", &[bind::depth(0, S::FRAGMENT)]);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-spray"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0 });
        let module = bind::module(device, "uw-spray", SPRAY_WGSL);
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            // Preserve the water-facing alpha tag.
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let mk_pipe = |vs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_spray"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let bg0 = [0usize, 1].map(|p| {
            bind::group(device, "uw-spray-g0", &bgl0, &[
                shared.as_entire_binding(),
                bind::samp(inputs.lin_rep),
                bind::samp(inputs.lin_clamp),
                bind::view(ocean.disp_view(p)),
                bind::view(inputs.shore),
                bind::view(inputs.travel),
                bind::view(inputs.surf),
                bind::view(inputs.sky_cube),
                bind::view(inputs.rock_field),
                emit_buf.as_entire_binding(),
                rock_buf.as_entire_binding(),
                bind::view(inputs.history),
            ])
        });
        Self {
            device: device.clone(),
            params: SprayParams { amount: 1.0, size: 1.0, distance: 350.0 },
            breaker_count: em.count,
            breaker_sectors: em.sectors,
            splash_count: 8 * SPLASH_PER_IMPACT,
            rock_count: rock.count,
            rock_sectors: rock.sectors,
            _emit_buf: emit_buf,
            _rock_buf: rock_buf,
            bgl1,
            breaker_pipe: mk_pipe("vs_spray_breaker"),
            splash_pipe: mk_pipe("vs_spray_splash"),
            rock_pipe: mk_pipe("vs_spray_rock"),
            jet_pipe: mk_pipe("vs_spray_jet"),
            bg0,
            bg1: None,
        }
    }

    /// `drawSectors(pass, pipe, bg0, bg1, sectors, camPos, planes, maxDistSq)`:
    /// one draw per contiguous run of visible sectors.
    fn draw_sectors(&self, pass: &mut wgpu::RenderPass<'_>, pipe: &wgpu::RenderPipeline, bg0: &wgpu::BindGroup, bg1: &wgpu::BindGroup, sectors: &[SpraySector], cam_pos: Option<[f32; 3]>, planes: Option<&[f32; 24]>, max_dist_sq: f32) {
        let (mut first, mut count) = (0u32, 0u32);
        for s in sectors {
            let a = s.aabb.map(|v| v as f32);
            if let Some(c) = cam_pos {
                if dist_sq_point_to_aabb_xz(c[0], c[2], a[0], a[2], a[3], a[5]) > max_dist_sq {
                    continue;
                }
            }
            if let Some(p) = planes {
                if !aabb_in_frustum(p, a[0], a[1], a[2], a[3], a[4], a[5]) {
                    continue;
                }
            }
            if count == 0 {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg0, &[]);
                pass.set_bind_group(1, bg1, &[]);
                first = s.first_instance;
            } else if first + count != s.first_instance {
                pass.draw(0..3, first..first + count);
                first = s.first_instance;
                count = 0;
            }
            count += s.count;
        }
        if count > 0 {
            pass.draw(0..3, first..first + count);
        }
    }

    /// `draw(pass, resolvedDepthView, eye, viewProjReversedZ, hasImpacts, wakeSpraying)`:
    /// inside the 1x transparent pass after the ocean surface. `ocean_parity` is
    /// `ocean.parity` this frame; `has_jet` is `JetWake::spraying`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, pass: &mut wgpu::RenderPass<'_>, resolved_depth: &wgpu::TextureView, ocean_parity: usize, cam_pos: Option<[f32; 3]>, view_proj: Option<&[f32; 16]>, has_impacts: bool, has_jet: bool) {
        if self.params.amount <= 0.0 {
            return;
        }
        if self.bg1.as_ref().is_none_or(|(v, _)| v != resolved_depth) {
            let bg = bind::group(&self.device, "uw-spray-g1", &self.bgl1, &[bind::view(resolved_depth)]);
            self.bg1 = Some((resolved_depth.clone(), bg));
        }
        let bg1 = &self.bg1.as_ref().unwrap().1;
        let bg0 = &self.bg0[ocean_parity];
        let planes = view_proj.map(extract_frustum_planes_rz);
        let max_dist_sq = self.params.distance * self.params.distance;
        if self.breaker_count > 0 {
            self.draw_sectors(pass, &self.breaker_pipe, bg0, bg1, &self.breaker_sectors, cam_pos, planes.as_ref(), max_dist_sq);
        }
        if self.splash_count > 0 && has_impacts {
            pass.set_pipeline(&self.splash_pipe);
            pass.set_bind_group(0, bg0, &[]);
            pass.set_bind_group(1, bg1, &[]);
            pass.draw(0..3, 0..self.splash_count);
        }
        if has_jet {
            pass.set_pipeline(&self.jet_pipe);
            pass.set_bind_group(0, bg0, &[]);
            pass.set_bind_group(1, bg1, &[]);
            pass.draw(0..3, 0..JET_PARTICLES);
        }
        if self.rock_count > 0 {
            self.draw_sectors(pass, &self.rock_pipe, bg0, bg1, &self.rock_sectors, cam_pos, planes.as_ref(), max_dist_sq);
        }
    }
}
