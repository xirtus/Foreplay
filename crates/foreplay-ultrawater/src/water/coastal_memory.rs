//! Port of `src/water/CoastalMemory.js`: a fixed 64 m, 25 cm-per-cell tile
//! around the jetty that remembers whitewater, foam remnants, wet sand and
//! obstacle splash between frames. A 60 Hz compute tick (`cs_coastal_memory`,
//! upstream WGSL in `shaders/coastal_memory.wgsl`) ping-pongs the two layers of
//! `shore.history`; surfaces read it through [`coastal_sample_wgsl`].
//!
//! Also holds the cove footprints of `src/scene/cove.js` (`coveRocks`,
//! `covePiles`, `pierFrame`) that the shore worker passes to `bakeContactTile`.

use crate::water::shore_map::{upload_half_texture, ShoreMap, ShoreMapCpu};

/// Tile resolution (cells).
pub const SIZE: u32 = 256;
/// Tile extent (m).
pub const EXTENT: f64 = 64.0;
/// Simulation rate (Hz).
pub const HZ: f64 = 60.0;
/// Tile centre (world x, z).
pub const CX: f64 = 0.0;
pub const CZ: f64 = 144.0;
const HALF: f64 = EXTENT / 2.0;
const METRES_PER_CELL: f64 = EXTENT / SIZE as f64;
const PILE_RADIUS: f64 = 0.2;
/// Most catch-up ticks per frame.
pub const MAX_TICKS: usize = 6;
/// Beyond this camera distance (m) the tile is skipped and faded out.
pub const FAR: f64 = 250.0;
const LIFETIMES: [f64; 4] = [0.44, 3.25, 8.0, 0.19];

/// The upstream WGSL of the tick (`COASTAL_MEMORY_WGSL`).
pub const COASTAL_MEMORY_WGSL: &str = include_str!("../../shaders/coastal_memory.wgsl");
const COASTAL_SAMPLE_TEMPLATE: &str = include_str!("../../shaders/coastal_sample.wgsl");

/// `coastalDecay(dt)`: per-channel e-folding factors for whitewater, remnants,
/// wet sand and spray.
pub fn coastal_decay(dt: f64) -> [f64; 4] {
    LIFETIMES.map(|s| (-dt / s).exp())
}

/// A circular footprint `{ x, z, r }` (rock proxy or pile).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footprint {
    pub x: f64,
    pub z: f64,
    pub r: f64,
}

/// `pierFrame(t)` (`src/scene/cove.js`): jetty centreline point and normal.
pub fn pier_frame(t: f64) -> (f64, f64, f64, f64) {
    let slope = (2.0 + 12.0 * t) / 39.0;
    let nx = 1.0 / 1.0f64.hypot(slope);
    (12.0 + 2.0 * t + 6.0 * t * t, 124.0 + 39.0 * t, nx, -slope * nx)
}

/// `covePiles` (`src/scene/cove.js`): 22 jetty piles, r = 0.2 m.
pub fn cove_piles() -> Vec<Footprint> {
    let mut out = Vec::with_capacity(22);
    for i in 0..=10 {
        let (x, z, nx, nz) = pier_frame(i as f64 / 10.0);
        for side in [-1.0, 1.0] {
            out.push(Footprint { x: x + side * 1.29 * nx, z: z + side * 1.29 * nz, r: 0.2 });
        }
    }
    out
}

/// `coveRocks` (`src/scene/cove.js`).
pub fn cove_rocks() -> Vec<Footprint> {
    [
        [-13.2, 137.4, 2.13], [-15.58, 136.3, 0.76], [-11.3, 136.4, 0.84],
        [-12.9, 139.45, 0.81], [-16.1, 137.8, 0.45], [-9.2, 136.95, 0.36],
        [-5.1, 145.25, 2.76], [-3.1, 143.4, 1.6], [-1.6, 144.6, 0.98],
        [-7.8, 146.3, 1.44], [-9.2, 147.9, 0.79], [-6.8, 142.15, 0.59],
        [23.7, 140.8, 1.52], [24.95, 142.3, 0.88], [22.2, 141.6, 0.7],
    ]
    .iter()
    .map(|&[x, z, r]| Footprint { x, z, r })
    .collect()
}

/// `directionAt(shore, x, z, dir)`: bilinear eikonal direction from the travel map.
fn direction_at(shore: &ShoreMapCpu, x: f64, z: f64) -> [f64; 2] {
    let size = shore.size as f64;
    let td = &shore.travel_data;
    let gx = (x / shore.extent + 0.5) * size - 0.5;
    let gz = (z / shore.extent + 0.5) * size - 0.5;
    let i = gx.floor();
    let j = gz.floor();
    let t = gx - i;
    let s = gz - j;
    let mut dir = [0.0f64; 2];
    for (c, d) in dir.iter_mut().enumerate() {
        let a = (4.0 * (i + size * j)) as isize + 1 + c as isize;
        let b = a + 4 * shore.size as isize;
        let r = |q: isize| td.get(q as usize).copied().map(f64::from).unwrap_or(f64::NAN);
        *d = (1.0 - s) * ((1.0 - t) * r(a) + t * r(a + 4)) + s * ((1.0 - t) * r(b) + t * r(b + 4));
    }
    let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
    if len > 0.5 {
        [dir[0] / len, dir[1] / len]
    } else {
        [0.0, -1.0]
    }
}

/// `packCircles(footprints)`: footprints near the tile, and their `vec4f` buffer.
fn pack_circles(footprints: &[Footprint]) -> (Vec<Footprint>, Vec<f32>) {
    let near: Vec<Footprint> = footprints.iter().copied().filter(|f| (f.x - CX).abs().max((f.z - CZ).abs()) < HALF + f.r + 18.0).collect();
    let mut obstacles = vec![0.0f32; near.len().max(1) * 4];
    for (i, f) in near.iter().enumerate() {
        obstacles[i * 4..i * 4 + 4].copy_from_slice(&[f.x as f32, f.z as f32, f.r as f32, 0.0]);
    }
    (near, obstacles)
}

/// `bakeContactTile` result: RGBA per cell = bed height, circle SDF, pile lee,
/// nearest pile index; plus the packed circles.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactTile {
    pub data: Vec<f32>,
    pub obstacles: Vec<f32>,
}

/// `bakeContactTile(heightFn, footprints, shore)`. Reuses `shore.contact`
/// (baked by the worker) when it was made from the same obstacles.
pub fn bake_contact_tile(height_fn: &dyn Fn(f64, f64) -> f64, footprints: &[Footprint], shore: &ShoreMapCpu) -> ContactTile {
    let (near, obstacles) = pack_circles(footprints);
    if let Some(baked) = shore.contact.as_ref().filter(|b| b.obstacles == obstacles) {
        return baked.clone();
    }
    let n = SIZE as usize;
    let mut data = vec![0.0f32; n * n * 4];
    let has_piles = near.iter().any(|a| (a.r - PILE_RADIUS).abs() < 0.0001);
    for j in 0..n {
        for i in 0..n {
            let x = CX - HALF + (i as f64 + 0.5) * METRES_PER_CELL;
            let z = CZ - HALF + (j as f64 + 0.5) * METRES_PER_CELL;
            let dir = direction_at(shore, x, z);
            let (mut nearest, mut sdf, mut pile_distance, mut lee) = (0usize, EXTENT, EXTENT, 0.0f64);
            for (idx, a) in near.iter().enumerate() {
                let dx = x - a.x;
                let dz = z - a.z;
                let d = (dx * dx + dz * dz).sqrt() - a.r;
                sdf = sdf.min(d);
                if has_piles && (a.r - PILE_RADIUS).abs() >= 0.0001 {
                    continue;
                }
                if d < pile_distance {
                    pile_distance = d;
                    nearest = idx;
                }
                let along = dx * dir[0] + dz * dir[1];
                if along <= 0.0 || along >= 18.0 {
                    continue;
                }
                let across = (dx * dir[1] - dz * dir[0]).abs();
                let width = a.r + 0.17 * along;
                if across >= width {
                    continue;
                }
                // The shadow closes quickly behind narrow posts.
                let reach = 18f64.min(6.0 * a.r + 1.5);
                let q = across / width;
                let strength = (1.0 - q * q) * (along / a.r).min(1.0) * (1.0 - along / reach).max(0.0) * 1f64.min(a.r + 0.34);
                lee = lee.max(strength);
            }
            let k = (j * n + i) * 4;
            data[k] = height_fn(x, z) as f32;
            data[k + 1] = sdf as f32;
            data[k + 2] = lee as f32;
            data[k + 3] = nearest as f32;
        }
    }
    ContactTile { data, obstacles }
}

/// `coastalSampleWGSL(binding)`: the WGSL that surfaces include to read the
/// history (`coveHistory` at `@binding(binding)`, `fn coastalSample(xz)`).
/// Needs `u_w` and `linClampSmp` in scope, as upstream.
pub fn coastal_sample_wgsl(binding: u32) -> String {
    // The extracted file carries a 2-line provenance header and lost the
    // template's leading newline (extract-shaders trims the start).
    let body = COASTAL_SAMPLE_TEMPLATE.splitn(3, '\n').nth(2).unwrap_or("");
    format!("\n{}", body.replace("__BINDING__", &binding.to_string()))
}

/// `createCoastalHistory(device)`: `uw-cove-history`, 256² x 2 rgba16float.
pub fn create_coastal_history(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-cove-history"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 2 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        // COPY_SRC is a port addition for readback/tests.
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// `extractFrustumPlanesRZ(vp, out)` (`src/engine/frustum.js`), reversed-Z, f32 like the JS.
pub fn extract_frustum_planes_rz(vp: &[f32; 16]) -> [f32; 24] {
    let mut o = [0.0f32; 24];
    for c in 0..4 {
        let (r0, r1, r2, r3) = (vp[c * 4], vp[c * 4 + 1], vp[c * 4 + 2], vp[c * 4 + 3]);
        o[c] = r3 + r0;
        o[4 + c] = r3 - r0;
        o[8 + c] = r3 + r1;
        o[12 + c] = r3 - r1;
        o[16 + c] = r2;
        o[20 + c] = r3 - r2;
    }
    o
}

/// `aabbInFrustum(planes, ...)` (`src/engine/frustum.js`).
pub fn aabb_in_frustum(p: &[f32; 24], min: [f64; 3], max: [f64; 3]) -> bool {
    for i in (0..24).step_by(4) {
        let (a, b, c, d) = (p[i] as f64, p[i + 1] as f64, p[i + 2] as f64, p[i + 3] as f64);
        let px = if a >= 0.0 { max[0] } else { min[0] };
        let py = if b >= 0.0 { max[1] } else { min[1] };
        let pz = if c >= 0.0 { max[2] } else { min[2] };
        if a * px + b * py + c * pz + d < 0.0 {
            return false;
        }
    }
    true
}

/// The camera fields `CoastalMemory.visible` reads (`cam.eye`, `cam.viewProjReversedZ`).
#[derive(Clone, Copy, Debug)]
pub struct CoastalCamera {
    pub eye: [f64; 3],
    /// Column-major reversed-Z view-projection.
    pub view_proj_reversed_z: [f32; 16],
}

/// `class CoastalMemory`.
pub struct CoastalMemory {
    pub enabled: bool,
    pub has_data: bool,
    last_tick: Option<i64>,
    queue: wgpu::Queue,
    pub detail_tex: wgpu::Texture,
    pub circles: wgpu::Buffer,
    pub clock: wgpu::Buffer,
    stride: u32,
    times: Vec<f32>,
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
}

fn tex_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false },
        count: None,
    }
}

impl CoastalMemory {
    /// `new CoastalMemory(device, sharedBuf, shore, samplers, heightFn, footprints)`.
    /// `shared_buf` is the `WaterShared` uniform (2128 bytes upstream);
    /// `lin_clamp` is `samplers.linClamp` (linear, clamp-to-edge);
    /// `shore.rock_field` must already be set (terrain's `uw-rock-boundaries`).
    /// `footprints` is `terrain.shoreRocks` upstream (surf rocks + cove piles).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shared_buf: &wgpu::Buffer,
        shore: &ShoreMap,
        lin_clamp: &wgpu::Sampler,
        height_fn: &dyn Fn(f64, f64) -> f64,
        footprints: &[Footprint],
    ) -> Self {
        let ContactTile { data, obstacles } = bake_contact_tile(height_fn, footprints, &shore.cpu);
        let detail_tex = upload_half_texture(device, queue, "uw-cove-contact", wgpu::TextureFormat::Rgba16Float, SIZE, SIZE, &data);
        let circles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw-cove-circles"),
            size: (obstacles.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&circles, 0, bytemuck::cast_slice(&obstacles));

        // Catch-up dispatches share a single upload, one dynamic offset each.
        let stride = 16u32.max(device.limits().min_uniform_buffer_offset_alignment);
        let times = vec![0.0f32; MAX_TICKS * stride as usize / 4];
        let clock = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw-cove-clock"),
            size: (times.len() * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cs = wgpu::ShaderStages::COMPUTE;
        let d2 = wgpu::TextureViewDimension::D2;
        let buf = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-cove-memory"),
            entries: &[
                buf(0, wgpu::BufferBindingType::Uniform, false),
                buf(1, wgpu::BufferBindingType::Uniform, true),
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                tex_entry(3, d2),
                tex_entry(4, d2),
                tex_entry(5, d2),
                tex_entry(6, d2),
                buf(7, wgpu::BufferBindingType::Storage { read_only: true }, false),
                tex_entry(8, d2),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: d2 },
                    count: None,
                },
                tex_entry(10, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-cove-memory"), source: wgpu::ShaderSource::Wgsl(COASTAL_MEMORY_WGSL.into()) });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("uw-cove-memory"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 })),
            module: &module,
            entry_point: Some("cs_coastal_memory"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layers: Vec<wgpu::TextureView> = (0..2)
            .map(|base| {
                shore.history_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(d2),
                    base_array_layer: base,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let detail_view = detail_tex.create_view(&Default::default());
        let rock_field = shore.rock_field.as_ref().expect("CoastalMemory needs shore.rock_field (terrain uw-rock-boundaries)");
        let group = |i: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("uw-cove-memory"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: shared_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &clock, offset: 0, size: wgpu::BufferSize::new(16) }) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(lin_clamp) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shore.texture) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shore.travel) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&shore.surf) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&detail_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: circles.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&layers[1 - i]) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&layers[i]) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(rock_field) },
                ],
            })
        };
        let groups = [group(0), group(1)];
        Self { enabled: true, has_data: false, last_tick: None, queue: queue.clone(), detail_tex, circles, clock, stride, times, pipeline, groups }
    }

    /// `reset()`.
    pub fn reset(&mut self) {
        self.last_tick = None;
    }

    /// `visible(cam)`: within `FAR` of the tile and its box in the frustum.
    pub fn visible(&self, cam: &CoastalCamera) -> bool {
        let [x, y, z] = cam.eye;
        if (x - CX) * (x - CX) + y * y + (z - CZ) * (z - CZ) >= FAR * FAR {
            return false;
        }
        let planes = extract_frustum_planes_rz(&cam.view_proj_reversed_z);
        aabb_in_frustum(&planes, [CX - HALF, -3.0, CZ - HALF], [CX + HALF, 4.0, CZ + HALF])
    }

    /// `encode(pass, time, cam)`: catch up the 60 Hz ticks since the last frame
    /// (writes the clock buffer through the queue, then records dispatches).
    /// Returns the number of ticks. `cam = None` skips the visibility test.
    pub fn encode(&mut self, pass: &mut wgpu::ComputePass<'_>, time: f64, cam: Option<&CoastalCamera>) -> usize {
        if !self.enabled && !self.has_data {
            return 0;
        }
        if self.enabled && !cam.is_none_or(|c| self.visible(c)) {
            self.reset();
            return 0;
        }
        let tick = (time * HZ + 1e-7).floor() as i64;
        let gap = self.last_tick.map(|l| tick - l);
        // On a cut, a long stall or re-entry, seed both layers from the current wave train.
        let init = !self.enabled || gap.is_none_or(|g| g < 0 || g > MAX_TICKS as i64);
        let steps = if init { 2 } else { gap.unwrap() as usize };
        if steps == 0 {
            return 0;
        }
        let start = tick - steps as i64 + 1;
        let fstride = self.stride as usize / 4;
        for i in 0..steps {
            let k = i * fstride;
            self.times[k] = (((start + i as i64).max(0) as f64 / HZ) % 3600.0) as f32;
            self.times[k + 1] = if init && i == 0 { 0.0 } else { 1.0 };
            self.times[k + 2] = if self.enabled { 1.0 } else { 0.0 };
        }
        let bytes = (steps - 1) * self.stride as usize + 16;
        self.queue.write_buffer(&self.clock, 0, &bytemuck::cast_slice(&self.times)[..bytes]);
        pass.set_pipeline(&self.pipeline);
        for i in 0..steps {
            let g = ((start + i as i64) & 1) as usize;
            pass.set_bind_group(0, &self.groups[g], &[(self.stride as usize * i) as u32]);
            pass.dispatch_workgroups(SIZE / 8, SIZE / 8, 1);
        }
        self.has_data = self.enabled;
        self.last_tick = if self.enabled { Some(tick) } else { None };
        steps
    }
}
