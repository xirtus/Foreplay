// SPDX-License-Identifier: MPL-2.0
//! World rain: physically based raindrops for any level.
//!
//! [`RainWorldPass`] draws over a level's finished frame. It reads the level's
//! opaque colour and depth and adds falling drops near the camera, splashes on
//! whatever the drops hit (crown sheets, beaded fingers, spray, the
//! Worthington jet on deep water) and ripple rings on water. Water is found
//! from a top-down [`WaterMap`] the level provides once.
//!
//! Every impact is a pure function of a world cell, a time slot and a seed,
//! so slow motion (pass a slowed clock) and scrubbing are exact and nothing
//! needs to be simulated or stored per frame.

use crate::physics::RainSpectrum;
use bytemuck::{Pod, Zeroable};

pub const SHADER: &str = include_str!("../shaders/rain_world.wgsl");

/// The full WGSL of the pass: the shared wet look followed by [`SHADER`].
#[must_use]
pub fn shader_source() -> String {
    format!("{}\n{}", foreplay_wetness::WET_LOOK_WGSL, SHADER)
}

/// Rain settings a level or a cinematic changes over time.
#[derive(Clone, Copy, Debug)]
pub struct RainWorldSettings {
    pub enabled: bool,
    /// Rain rate (mm/h). 2 = drizzle, 10 = rain, 25 = heavy, 50 = downpour.
    pub rain_mm_h: f32,
    /// Wind at drop height (m/s).
    pub wind: [f32; 3],
    /// Splashes are drawn up to this distance (m).
    pub splash_distance_m: f32,
    /// Water ripples are drawn up to this distance (m).
    pub ripple_distance_m: f32,
    /// Bits that switch parts off for profiling: 1 ripples, 2 crowns, 4 spray,
    /// 8 falling drops.
    pub debug: u32,
    /// Water lying on leaves (m) and pore saturation of bark (0..1), from the level's
    /// canopy wetness (see `foreplay_wetness`).
    pub leaf_film_m: f32,
    pub bark_sat: f32,
    /// Pore saturation of standing rock (0..1).
    pub rock_sat: f32,
    /// Water dripping off a closed canopy (mm/h over the ground below); goes on after the rain.
    pub drip_mm_h: f32,
}

impl Default for RainWorldSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            rain_mm_h: 20.0,
            wind: [0.4, 0.0, -0.2],
            splash_distance_m: 4.5,
            ripple_distance_m: 30.0,
            debug: 0,
            leaf_film_m: 0.0,
            bark_sat: 0.0,
            rock_sat: 0.0,
            drip_mm_h: 0.0,
        }
    }
}

/// Camera and lighting of the frame the rain is drawn into.
#[derive(Clone, Copy, Debug)]
pub struct RainWorldCamera {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub eye: [f32; 3],
    /// Level time (s). Slow motion = a slowed clock.
    pub time_s: f32,
    /// Slow-motion factor (1 = realtime); informational, also scales shutter.
    pub slowmo: f32,
    /// Exposure time in level seconds (e.g. 1/50 s / slowmo).
    pub shutter_s: f32,
    pub resolution: [u32; 2],
    /// Direction towards the sun and its strength (0..1).
    pub sun_dir: [f32; 3],
    pub sun_strength: f32,
    /// Overcast sky at the horizon and the zenith, in the level's display
    /// colour space (what its frame stores).
    pub sky_horizon: [f32; 3],
    pub sky_zenith: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    params: [f32; 4],
    wind: [f32; 4],
    res: [f32; 4],
    sun: [f32; 4],
    sky_h: [f32; 4],
    sky_z: [f32; 4],
    water: [f32; 4],
    wet_a: [f32; 4],
    wet_b: [f32; 4],
    mats: [[f32; 4]; 8],
    air: [[f32; 4]; 8],
    ground: [[f32; 4]; 8],
    flux: [f32; 4],
    bead: [f32; 4],
}

/// Texture format of the optional receiver target a level draws with its opaque surfaces, so
/// water knows what it lies on. Per pixel: `xy` the shaded normal, octahedral; `z` the smooth
/// normal of the shape, octahedral with 12 bits each way as `x + 4096 y`; `w` the kind of
/// surface: 1 soil, 2 rock, 3 wood, 4 leaf, 5 paving, 6 anything else, 0 nothing drawn.
pub const RECEIVER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Largest number of bead records the pass takes.
pub const MAX_BEAD_RECORDS: usize = 1 << 19;

/// Top-down water surface heights over a square region (`f32::NEG_INFINITY`
/// or any value below -1e8 = no water).
#[derive(Clone, Debug)]
pub struct WaterMap {
    pub origin: [f32; 2],
    pub size_m: f32,
    pub res: u32,
    pub heights: Vec<f32>,
}

impl WaterMap {
    /// Rasterise water triangles (world positions, y up) from above; the
    /// highest water surface wins where triangles overlap.
    #[must_use]
    pub fn from_triangles(positions: &[[f32; 3]], indices: &[u32], origin: [f32; 2], size_m: f32, res: u32) -> Self {
        if res == 0 || !size_m.is_finite() || size_m <= 0.0 {
            return Self { origin, size_m, res: 0, heights: Vec::new() };
        }
        let n = res as usize;
        let mut heights = vec![-1.0e9f32; n * n];
        let cell = size_m / res as f32;
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [positions[tri[0] as usize], positions[tri[1] as usize], positions[tri[2] as usize]];
            let to = |p: [f32; 3]| [(p[0] - origin[0]) / cell, (p[2] - origin[1]) / cell];
            let (pa, pb, pc) = (to(a), to(b), to(c));
            let minx = pa[0].min(pb[0]).min(pc[0]).floor().max(0.0) as i64;
            let maxx = pa[0].max(pb[0]).max(pc[0]).ceil().min(res as f32 - 1.0) as i64;
            let minz = pa[1].min(pb[1]).min(pc[1]).floor().max(0.0) as i64;
            let maxz = pa[1].max(pb[1]).max(pc[1]).ceil().min(res as f32 - 1.0) as i64;
            if maxx < minx || maxz < minz {
                continue;
            }
            let det = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1]);
            if det.abs() < 1e-12 {
                continue;
            }
            for iz in minz..=maxz {
                for ix in minx..=maxx {
                    let p = [ix as f32 + 0.5, iz as f32 + 0.5];
                    let w0 = ((pb[1] - pc[1]) * (p[0] - pc[0]) + (pc[0] - pb[0]) * (p[1] - pc[1])) / det;
                    let w1 = ((pc[1] - pa[1]) * (p[0] - pc[0]) + (pa[0] - pc[0]) * (p[1] - pc[1])) / det;
                    let w2 = 1.0 - w0 - w1;
                    let eps = -0.02;
                    if w0 >= eps && w1 >= eps && w2 >= eps {
                        let y = w0 * a[1] + w1 * b[1] + w2 * c[1];
                        let slot = &mut heights[iz as usize * n + ix as usize];
                        *slot = slot.max(y);
                    }
                }
            }
        }
        Self { origin, size_m, res, heights }
    }

    /// Water height at a world point, if any.
    #[must_use]
    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        if self.res == 0 || !self.size_m.is_finite() || self.size_m <= 0.0 || !x.is_finite() || !z.is_finite() {
            return None;
        }
        let cell = self.size_m / self.res as f32;
        let ix = ((x - self.origin[0]) / cell).floor();
        let iz = ((z - self.origin[1]) / cell).floor();
        if ix < 0.0 || iz < 0.0 || ix >= self.res as f32 || iz >= self.res as f32 {
            return None;
        }
        let idx = iz as usize * self.res as usize + ix as usize;
        let h = *self.heights.get(idx)?;
        (h > -1.0e8).then_some(h)
    }
}

struct CachedRainBind {
    scene_color: wgpu::TextureView,
    scene_depth: wgpu::TextureView,
    receiver: wgpu::TextureView,
    group: wgpu::BindGroup,
}

/// The world rain pass. Create once, give it the level's water, draw it every
/// frame into a render pass whose colour target already holds the frame.
pub struct RainWorldPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    water_tex: wgpu::Texture,
    water_view: wgpu::TextureView,
    water: [f32; 4],
    wet_tex: Option<wgpu::Texture>,
    wet_view: wgpu::TextureView,
    wet_a: [f32; 4],
    wet_b: [f32; 2],
    mats: [[f32; 4]; 8],
    no_receiver: wgpu::TextureView,
    beads: wgpu::Buffer,
    bead_start: wgpu::Buffer,
    bead: [f32; 4],
    spectrum: std::cell::Cell<(f32, RainSpectrum)>,
    bind_cache: std::cell::RefCell<Option<CachedRainBind>>,
    srgb: bool,
}

impl RainWorldPass {
    #[must_use]
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rain world"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain world"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(1, wgpu::TextureSampleType::Float { filterable: true }),
                tex(2, wgpu::TextureSampleType::Depth),
                tex(3, wgpu::TextureSampleType::Float { filterable: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex(5, wgpu::TextureSampleType::Float { filterable: false }),
                tex(6, wgpu::TextureSampleType::Float { filterable: false }),
                storage(7),
                storage(8),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rain world"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rain world"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_rain"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    // Premultiplied: drops cover what is behind them.
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain world uniform"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rain world"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (water_tex, water_view) = Self::water_texture(device, None, &WaterMap { origin: [0.0; 2], size_m: 1.0, res: 1, heights: vec![-1.0e9] });
        let (wet_tex, wet_view) = Self::wet_texture(device, 1, 1);
        Self {
            pipeline,
            layout,
            uniform,
            sampler,
            water_tex,
            water_view,
            water: [0.0; 4],
            wet_tex: Some(wet_tex),
            wet_view,
            wet_a: [0.0; 4],
            wet_b: [0.0; 2],
            mats: [[0.0; 4]; 8],
            no_receiver: Self::wet_texture(device, 1, 1).1,
            beads: Self::storage(device, 64),
            bead_start: Self::storage(device, 4 * (foreplay_wetness::beads::PACK_BUCKETS as u64 + 1)),
            bead: [0.0; 4],
            spectrum: std::cell::Cell::new((0.0, RainSpectrum::new(0.0))),
            bind_cache: std::cell::RefCell::new(None),
            srgb: color_format.is_srgb(),
        }
    }

    fn storage(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rain world beads"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Give the pass the beads on the rocks near `eye` (after each [`BeadSheet::step`]).
    /// `None` clears them.
    ///
    /// [`BeadSheet::step`]: foreplay_wetness::beads::BeadSheet::step
    pub fn set_beads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sheet: Option<(&foreplay_wetness::beads::BeadSheet, [f32; 3], f32)>) {
        self.bead = [0.0; 4];
        let Some((sheet, eye, far)) = sheet else { return };
        // The table counts cells from a corner near the camera, on a whole metre.
        let origin = eye.map(f32::floor);
        let (records, starts) = sheet.pack(eye, far, origin, MAX_BEAD_RECORDS);
        if records.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&records);
        if self.beads.size() < bytes.len() as u64 {
            self.beads = Self::storage(device, (bytes.len() as u64).next_power_of_two());
            *self.bind_cache.get_mut() = None;
        }
        queue.write_buffer(&self.beads, 0, bytes);
        queue.write_buffer(&self.bead_start, 0, bytemuck::cast_slice(&starts));
        self.bead = [origin[0], origin[1], origin[2], 1.0];
    }

    fn wet_texture(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain world wetness"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    /// Give the pass the level's ground wetness (call after each `WetMap::step`). Ground,
    /// rock and paths darken, shine and hold puddles by it; up to 8 materials.
    pub fn set_wet_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, map: &foreplay_wetness::WetMap) {
        let (w, h) = (map.nx as u32, map.nz as u32);
        if w == 0 || h == 0 {
            return;
        }
        let same = self.wet_tex.as_ref().is_some_and(|t| t.width() == w && t.height() == h);
        if !same {
            let (t, v) = Self::wet_texture(device, w, h);
            self.wet_tex = Some(t);
            self.wet_view = v;
            *self.bind_cache.get_mut() = None;
        }
        let texels = map.texels();
        if let Some(t) = &self.wet_tex {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * w), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        self.wet_a = [map.origin[0], map.origin[1], map.cell, 1.0];
        self.wet_b = [w as f32, h as f32];
        for (slot, m) in self.mats.iter_mut().zip(&map.materials) {
            *slot = [m.dark_k, m.dark_full, m.sheen, if m.pools { 1.0 } else { 0.0 }];
        }
    }

    fn water_texture(device: &wgpu::Device, queue: Option<&wgpu::Queue>, map: &WaterMap) -> (wgpu::Texture, wgpu::TextureView) {
        let size = wgpu::Extent3d { width: map.res, height: map.res, depth_or_array_layers: 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rain world water map"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if let Some(queue) = queue {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&map.heights),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * map.res), rows_per_image: Some(map.res) },
                size,
            );
        }
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    /// Give the pass the level's water (once, or when it changes).
    pub fn set_water_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, map: &WaterMap) {
        if map.res == 0 || map.heights.len() < (map.res as usize).saturating_mul(map.res as usize) {
            self.water = [0.0; 4];
            return;
        }
        if self.water_tex.width() == map.res && self.water_tex.height() == map.res {
            let size = wgpu::Extent3d { width: map.res, height: map.res, depth_or_array_layers: 1 };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &self.water_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&map.heights[..map.res as usize * map.res as usize]),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * map.res), rows_per_image: Some(map.res) },
                size,
            );
        } else {
            let (tex, view) = Self::water_texture(device, Some(queue), map);
            self.water_tex = tex;
            self.water_view = view;
            *self.bind_cache.get_mut() = None;
        }
        self.water = [map.origin[0], map.origin[1], map.size_m, 1.0];
    }

    fn spectrum_for(&self, rain_mm_h: f32) -> (f32, RainSpectrum) {
        let rate = sanitize_rate(rain_mm_h);
        let (cached_rate, cached_spec) = self.spectrum.get();
        if cached_rate.to_bits() != rate.to_bits() {
            let next = RainSpectrum::new(rate);
            self.spectrum.set((rate, next));
            (rate, next)
        } else {
            (rate, cached_spec)
        }
    }

    /// Draw the rain into `pass` (its colour target holds the level's frame).
    /// `scene_color` and `scene_depth` must not be attachments of `pass`. `receiver` is the
    /// level's [`RECEIVER_FORMAT`] target; without it the pass guesses from depth and colour.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &RainWorldCamera,
        settings: &RainWorldSettings,
        scene_color: &wgpu::TextureView,
        scene_depth: &wgpu::TextureView,
        receiver: Option<&wgpu::TextureView>,
    ) {
        if !settings.enabled {
            return;
        }
        let (w, h) = (camera.resolution[0].max(1) as f32, camera.resolution[1].max(1) as f32);
        let (rain_mm_h, rain) = self.spectrum_for(settings.rain_mm_h);
        let table = |d: &[f32; 32]| std::array::from_fn(|i| std::array::from_fn(|j| d[4 * i + j]));
        // Leaf drips average 4.5 mm across.
        let drip_mm_h = sanitize_rate(settings.drip_mm_h);
        let drips = drip_mm_h / 3.6e6 / (std::f32::consts::PI / 6.0 * 0.0045f32.powi(3) * 1.04);
        let u = Uniform {
            view_proj: camera.view_proj,
            inv_view_proj: camera.inv_view_proj,
            eye: [camera.eye[0], camera.eye[1], camera.eye[2], camera.time_s],
            params: [rain_mm_h, camera.slowmo.max(1.0), camera.shutter_s.max(1e-6), settings.debug as f32],
            wind: [settings.wind[0], settings.wind[1], settings.wind[2], settings.splash_distance_m],
            res: [w, h, 1.0 / w, 1.0 / h],
            sun: [camera.sun_dir[0], camera.sun_dir[1], camera.sun_dir[2], camera.sun_strength],
            sky_h: [camera.sky_horizon[0], camera.sky_horizon[1], camera.sky_horizon[2], if self.srgb { 1.0 } else { 0.0 }],
            sky_z: [camera.sky_zenith[0], camera.sky_zenith[1], camera.sky_zenith[2], settings.ripple_distance_m],
            water: self.water,
            wet_a: self.wet_a,
            wet_b: [settings.leaf_film_m, settings.bark_sat, self.wet_b[0], self.wet_b[1]],
            mats: self.mats,
            air: table(&rain.air),
            ground: table(&rain.ground),
            flux: [rain.per_m2_s, rain.per_m3, drips, settings.rock_sat],
            bead: self.bead,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let receiver_view = receiver.unwrap_or(&self.no_receiver);
        let mut cache = self.bind_cache.borrow_mut();
        let hit = cache.as_ref().is_some_and(|c| {
            c.scene_color == *scene_color
                && c.scene_depth == *scene_depth
                && c.receiver == *receiver_view
        });
        if !hit {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rain world"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_color) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(scene_depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.water_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.wet_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(receiver_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: self.beads.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.bead_start.as_entire_binding() },
                ],
            });
            *cache = Some(CachedRainBind {
                scene_color: scene_color.clone(),
                scene_depth: scene_depth.clone(),
                receiver: receiver_view.clone(),
                group,
            });
        }
        let bind = &cache.as_ref().expect("rain world bind group cached").group;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[inline]
fn sanitize_rate(mm_h: f32) -> f32 {
    if mm_h.is_finite() { mm_h.max(0.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_map_rasterises_a_quad() {
        let p = [[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 2.0], [0.0, 1.0, 2.0]];
        let map = WaterMap::from_triangles(&p, &[0, 1, 2, 0, 2, 3], [-1.0, -1.0], 4.0, 16);
        assert_eq!(map.height_at(1.0, 1.0), Some(1.0));
        assert_eq!(map.height_at(-0.5, -0.5), None);
    }

    #[test]
    fn water_map_guards_empty_and_non_finite() {
        let empty = WaterMap::from_triangles(&[], &[], [0.0, 0.0], 4.0, 0);
        assert_eq!(empty.height_at(0.0, 0.0), None);
        let bad = WaterMap::from_triangles(&[], &[], [0.0, 0.0], f32::NAN, 8);
        assert_eq!(bad.height_at(0.0, 0.0), None);
        let valid = WaterMap { origin: [0.0, 0.0], size_m: 4.0, res: 2, heights: vec![1.0; 4] };
        assert_eq!(valid.height_at(f32::NAN, 0.0), None);
        assert_eq!(valid.height_at(0.0, f32::INFINITY), None);
    }

    #[test]
    fn nan_rain_rate_is_sanitized_to_zero_without_thrashing() {
        assert_eq!(sanitize_rate(f32::NAN), 0.0);
        assert_eq!(sanitize_rate(f32::INFINITY), 0.0);
        assert_eq!(sanitize_rate(-5.0), 0.0);
        assert_eq!(sanitize_rate(-0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(sanitize_rate(12.5), 12.5);
    }
}
