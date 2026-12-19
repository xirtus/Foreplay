//! Port of `src/scene/shoal.js` (Ultra Water, MIT, (c) 2026 Humpalumps): two
//! schools of fifteen reef fish, one indexed body mesh instanced per fish,
//! drawn in the opaque pass with their own pipeline (`uw-shoal`).

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::approx_constant)]
use super::js_math::{cos, hypot3, sin};
use crate::engine::frustum::{aabb_in_frustum, extract_frustum_planes_rz};
use crate::engine::samplers::Samplers;
use std::collections::HashMap;
use std::f64::consts::PI;

/// `SHOAL_WGSL`: exact upstream text (`shaders/shoal.wgsl`, which embeds
/// `WATER_UNIFORMS_WGSL` and `CAUSTICS_SAMPLE_WGSL`).
pub const SHOAL_WGSL: &str = include_str!("../../shaders/shoal.wgsl");

/// `buildFish()` result: 7 floats per vertex (`x, y, z, fin, nx, ny, nz`)
/// and 16-bit indices.
#[derive(Clone, Debug, PartialEq)]
pub struct FishMesh {
    pub vertices: Vec<f32>,
    pub indices: Vec<u16>,
}

/// `buildFish()`: one indexed fish, body length along X, mouth forward.
pub fn build_fish() -> FishMesh {
    let mut verts: Vec<f64> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let vertex = |verts: &mut Vec<f64>, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, fin: f64| -> u16 {
        let k = 1.0 / hypot3(nx, ny, nz);
        verts.extend([x, y, z, fin, nx * k, ny * k, nz * k]);
        (verts.len() / 7 - 1) as u16
    };
    let profile: [[f64; 4]; 9] = [
        [0.46, -0.014, 0.014, 0.014], [0.417, -0.002, 0.059, 0.04], [0.302, 0.006, 0.103, 0.061],
        [0.19, 0.009, 0.128, 0.07], [0.05, 0.006, 0.127, 0.065], [-0.086, 0.007, 0.103, 0.048],
        [-0.21, 0.003, 0.058, 0.027], [-0.312, 0.0, 0.022, 0.014], [-0.36, 0.0, 0.023, 0.009],
    ];
    let n: u16 = 12;
    for (j, &[x, y, h, w]) in profile.iter().enumerate() {
        let a = profile[j.saturating_sub(1)];
        let b = profile[(j + 1).min(profile.len() - 1)];
        for i in 0..n {
            let t = 2.0 * PI * i as f64 / n as f64;
            let c = cos(t);
            let s = sin(t);
            let ny = c / h;
            let nz = s / w;
            let nx = (ny * (b[1] - a[1] + c * (b[2] - a[2])) + nz * s * (b[3] - a[3])) / (a[0] - b[0]);
            let p = vertex(&mut verts, x, y + h * c, w * s, nx, ny, nz, 0.0);
            if j != 0 {
                let q = j as u16 * n + (i + 1) % n;
                indices.extend([p - n, p, q, p - n, q, q - n]);
            }
        }
    }
    let end = (profile.len() as u16 - 1) * n;
    for i in 1..n - 1 {
        indices.extend([0, i, i + 1, end, end + i + 1, end + i]);
    }
    // `fan(points, shade, side = 1)`: thin fin membranes (fourth component = fin shade).
    let fan = |verts: &mut Vec<f64>, indices: &mut Vec<u16>, points: &[[f64; 3]], shade: f64, side: f64| {
        let start = (verts.len() / 7) as u16;
        for &[x, y, z] in points {
            let splay = if z != 0.0 { 0.33 } else { 0.0 };
            vertex(verts, x, y, z * side, splay, splay * if shade == 0.4 { -0.45 } else { 1.0 }, side, shade);
        }
        for i in 2..points.len() as u16 {
            indices.extend([start, start + i - 1, start + i]);
        }
    };
    for s in [1.0f64, -1.0] {
        fan(&mut verts, &mut indices, &[[-0.339, 0.0, 0.0], [-0.362, s * 0.028, 0.0], [-0.403, s * 0.071, 0.0], [-0.459, s * 0.119, 0.0],
            [-0.54, s * 0.158, 0.0], [-0.476, s * 0.063, 0.0], [-0.436, s * 0.016, 0.0], [-0.428, 0.0, 0.0]], 1.0, 1.0);
        fan(&mut verts, &mut indices, &[[0.222, 0.002, 0.058], [0.187, -0.026, 0.076], [0.133, -0.044, 0.108],
            [0.035, -0.039, 0.139], [0.085, -0.018, 0.119], [0.17, 0.016, 0.065]], 0.4, s);
        fan(&mut verts, &mut indices, &[[0.13, -0.09, 0.027], [0.081, -0.116, 0.047], [0.018, -0.131, 0.057], [0.046, -0.096, 0.036]], 0.72, s);
    }
    fan(&mut verts, &mut indices, &[[0.119, 0.105, 0.0], [0.066, 0.195, 0.0], [0.019, 0.168, 0.0], [-0.023, 0.133, 0.0], [-0.032, 0.103, 0.0]], 0.54, 1.0);
    fan(&mut verts, &mut indices, &[[-0.015, 0.102, 0.0], [-0.064, 0.158, 0.0], [-0.128, 0.128, 0.0], [-0.21, 0.078, 0.0], [-0.247, 0.043, 0.0], [-0.192, 0.022, 0.0]], 0.54, 1.0);
    fan(&mut verts, &mut indices, &[[-0.072, -0.067, 0.0], [-0.138, -0.121, 0.0], [-0.21, -0.089, 0.0], [-0.283, -0.049, 0.0], [-0.211, -0.025, 0.0]], 0.65, 1.0);
    FishMesh { vertices: verts.iter().map(|&v| v as f32).collect(), indices }
}

/// One school's orbit (`schools[i]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct School {
    pub x: f64,
    pub z: f64,
    pub y: f64,
    pub phase: f64,
    pub rate: f64,
    pub radius: f64,
    pub dive: f64,
    pub reef: bool,
    /// `[minX, minY, minZ, maxX, maxY, maxZ]`.
    pub bounds: [f64; 6],
}

/// `schools`: jacks outside the last pile, fusiliers above the coral.
pub const SCHOOLS: [School; 2] = [
    School { x: 17.67, z: 166.61, y: -1.72, phase: 5.17, rate: PI / 9.0, radius: 2.6, dive: 0.0, reef: false, bounds: [13.0, -2.45, 164.25, 22.0, -0.98, 169.0] },
    School { x: 0.0, z: 245.76, y: -3.24, phase: 1.0, rate: 0.25, radius: 3.14, dive: 0.44, reef: true, bounds: [-5.0, -4.96, 243.4, 5.0, -2.47, 248.15] },
];
/// Fish per school (`count`).
pub const COUNT: usize = 15;
/// `viewRange`: schools further than this from the eye are skipped.
pub const VIEW_RANGE: f64 = 96.0;

#[derive(Clone, Copy)]
struct Member {
    spread: f64,
    lift: f64,
    length: f64,
    cadence: f64,
}

fn members() -> [Member; COUNT] {
    std::array::from_fn(|i| {
        let i = i as f64;
        Member {
            spread: 0.024 * sin(i * 5.26),
            lift: 0.214 * sin(i * 2.39996 * 1.12),
            length: 0.329 + 0.089 * cos(i * 5.06),
            cadence: 14.1 + 2.96 * sin(i * 3.28),
        }
    })
}

/// `sampleShoal(school, time, data, encodeLivery = false)`: writes 8 floats
/// per fish (`x, y, z, ±length, vx, vy, vz, beat phase`) and returns `COUNT`.
pub fn sample_shoal(school: &School, time: f64, data: &mut [f32], encode_livery: bool) -> usize {
    let members = members();
    let angle = (time - school.phase) * school.rate;
    let sign = if encode_livery && school.reef { -1.0 } else { 1.0 };
    for (i, fish) in members.iter().enumerate() {
        let fi = i as f64;
        let u = fi * 2.39996;
        let lane = (i % 3) as f64 - 1.0;
        let drift = time * 1.22 + u;
        let theta = angle + (fi - 7.0) * 0.126 + 0.047 * sin(u + time * 0.71) + fish.spread;
        let a = theta - 0.142 * sin(2.0 * theta);
        let rate = (school.rate + 0.03337 * cos(u + time * 0.71)) * (1.0 - 0.284 * cos(2.0 * theta));
        let sr = sin(drift);
        let cr = cos(drift);
        let sa = sin(a);
        let ca = cos(a);
        let r = school.radius + 0.5 * lane + 0.082 * sr;
        let d = 1.27 + 0.5 * lane + 0.08 * sr;
        let x = school.x + r * sa;
        let z = school.z + d * ca;
        let depth = 0f64.max(z - 245.62);
        let dive = school.dive * depth * depth * 0.52;
        let bob = 1.53 * time + fi * 4.97;
        let y = school.y + fish.lift + 0.12 * cos(bob) - dive;
        let vx = rate * r * ca + 0.082 * 1.22 * cr * sa;
        let vz = -rate * d * sa + 0.0976 * cr * ca;
        let off = i * 8;
        data[off] = x as f32;
        data[off + 1] = y as f32;
        data[off + 2] = z as f32;
        data[off + 3] = (sign * fish.length) as f32;
        data[off + 4] = vx as f32;
        data[off + 5] = (-0.1836 * sin(bob) - 1.04 * school.dive * depth * vz) as f32;
        data[off + 6] = vz as f32;
        data[off + 7] = (u + time * fish.cadence + 1.15 * sr + 2.2 * sin(2.0 * a)) as f32;
    }
    COUNT
}

/// `anyFishInView(planes, data)`: a body length around every fish.
fn any_fish_in_view(planes: &[f32; 24], data: &[f32]) -> bool {
    data.chunks_exact(8).any(|f| {
        let (x, y, z, r) = (f[0], f[1], f[2], f[3].abs());
        aabb_in_frustum(planes, x - r, y - r, z - r, x + r, y + r, z + r)
    })
}

/// `createShoal(device, sharedBuf, msaa, caustics, samplers)`.
pub struct Shoal {
    body: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    instances: wgpu::Buffer,
    data: Vec<f32>,
    group: wgpu::BindGroup,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pipelines: HashMap<u32, wgpu::RenderPipeline>,
    /// uw4-live: which upstream build (`Live` adds the reef species and the squid).
    build: crate::build::Build,
    squid: Option<Squid>,
}

/// uw4-live: the live build's `createSquid(device, layout, group, upload, msaa)`.
struct Squid {
    body: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    axis: wgpu::Buffer,
    module: wgpu::ShaderModule,
    pipelines: HashMap<u32, wgpu::RenderPipeline>,
}

impl Shoal {
    /// `createShoal(device, sharedBuf, msaa, caustics, samplers)`: needs the
    /// shared water uniform buffer (`WaterShared`), the caustics near/deep
    /// views and the shared samplers. Builds the pipeline for `msaa` samples.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shared: &wgpu::Buffer,
        msaa: u32,
        caustics_near: &wgpu::TextureView,
        caustics_deep: &wgpu::TextureView,
        samplers: &Samplers,
    ) -> Self {
        Self::with_build(device, queue, shared, msaa, caustics_near, caustics_deep, samplers, crate::build::Build::Src, None)
    }

    /// uw4-live: `createShoal(device, sharedBuf, msaa, caustics, samplers[, shadows])`
    /// for either build. `Live` needs `shadows` (`sunDepthView`, `floatDepthView`)
    /// and a shared buffer sized for the live `WaterShared`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shared: &wgpu::Buffer,
        msaa: u32,
        caustics_near: &wgpu::TextureView,
        caustics_deep: &wgpu::TextureView,
        samplers: &Samplers,
        build: crate::build::Build,
        shadows: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
    ) -> Self {
        let live = build.is_live();
        let fish = if live { super::shoal_live::build_fish() } else { build_fish() };
        let upload = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            // WebGPU writeBuffer needs a 4-byte multiple; pad like a Uint16Array of odd length would be.
            let size = (bytes.len() as u64).div_ceil(4) * 4;
            let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut padded = bytes.to_vec();
            padded.resize(size as usize, 0);
            queue.write_buffer(&buf, 0, &padded);
            buf
        };
        let body = upload("uw-shoal-body", bytemuck::cast_slice(&fish.vertices), wgpu::BufferUsages::VERTEX);
        let index = upload("uw-shoal-index", bytemuck::cast_slice(&fish.indices), wgpu::BufferUsages::INDEX);
        let data = vec![0.0f32; SCHOOLS.len() * COUNT * 8];
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw-shoal-instances"),
            size: (data.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-shoal"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                texture(2),
                texture(3),
            ][..]
                .iter()
                .cloned()
                .chain(if live { live_shadow_entries() } else { Vec::new() })
                .collect::<Vec<_>>(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uw-shoal"),
            layout: &bindings,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: shared.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&samplers.lin_rep) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(caustics_near) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(caustics_deep) },
            ][..]
                .iter()
                .cloned()
                .chain(match (live, shadows) {
                    (true, Some((sun, float))) => vec![
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&samplers.cmp) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(sun) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(float) },
                    ],
                    (true, None) => panic!("live shoal needs the shadow maps"),
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>(),
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-shoal"), source: wgpu::ShaderSource::Wgsl(if live { super::shoal_live::SHOAL_WGSL } else { SHOAL_WGSL }.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-shoal"), bind_group_layouts: &[Some(&bindings)], immediate_size: 0 });
        let squid = live.then(|| {
            let mesh = super::shoal_live::build_squid();
            Squid {
                body: upload("uw-squid-body", bytemuck::cast_slice(&mesh.vertices), wgpu::BufferUsages::VERTEX),
                index: upload("uw-squid-index", bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
                index_count: mesh.indices.len() as u32,
                axis: device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-squid-motion"), size: 32, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
                module: device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-squid"), source: wgpu::ShaderSource::Wgsl(super::shoal_live::SQUID_WGSL.into()) }),
                pipelines: HashMap::new(),
            }
        });
        let mut shoal = Shoal { body, index, index_count: fish.indices.len() as u32, instances, data, group, layout, module, pipelines: HashMap::new(), build, squid };
        shoal.pipeline(device, msaa);
        shoal
    }

    /// `pipeline(samples)`: cached per MSAA sample count.
    pub fn pipeline(&mut self, device: &wgpu::Device, samples: u32) -> &wgpu::RenderPipeline {
        if let Some(squid) = &mut self.squid {
            squid.pipeline(device, &self.layout, samples);
        }
        let (layout, module) = (&self.layout, &self.module);
        self.pipelines.entry(samples).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("uw-shoal"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_fish"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 28,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 32,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4],
                        }),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_fish"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// `draw(pass, viewProj, eye, samples = msaa, time = 0)`: samples the
    /// visible schools, uploads their instances and draws them in one call.
    /// Returns the number of fish drawn. The pipeline for `samples` must have
    /// been created (constructor or [`Shoal::pipeline`]) before the pass began.
    pub fn draw(&mut self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, view_proj: &[f32; 16], eye: [f64; 3], samples: u32, time: f64) -> u32 {
        let mut visible = 0;
        let planes = extract_frustum_planes_rz(view_proj);
        for school in &SCHOOLS {
            let d2 = (eye[0] - school.x).powi(2) + (eye[1] - school.y).powi(2) + (eye[2] - school.z).powi(2);
            if d2 > VIEW_RANGE * VIEW_RANGE {
                continue;
            }
            let b = school.bounds.map(|v| v as f32);
            if !aabb_in_frustum(&planes, b[0], b[1], b[2], b[3], b[4], b[5]) {
                continue;
            }
            let slot = &mut self.data[visible * COUNT * 8..(visible + 1) * COUNT * 8];
            if self.build.is_live() {
                super::shoal_live::sample_shoal(school, time, slot, true);
            } else {
                sample_shoal(school, time, slot, true);
            }
            if any_fish_in_view(&planes, slot) {
                visible += 1;
            }
        }
        if visible == 0 {
            self.draw_squid(queue, pass, &planes, eye, samples, time);
            return 0;
        }
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.data[..visible * COUNT * 8]));
        let pipeline = self.pipelines.get(&samples).expect("Shoal::pipeline(samples) must be created before the pass");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_vertex_buffer(0, self.body.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint16);
        let fish = (visible * COUNT) as u32;
        pass.draw_indexed(0..self.index_count, 0, 0..fish);
        self.draw_squid(queue, pass, &planes, eye, samples, time);
        fish
    }

    /// uw4-live: the live `squid.draw(pass, viewProj, eye, samples, time)`.
    fn draw_squid(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, planes: &[f32; 24], eye: [f64; 3], samples: u32, time: f64) {
        let Some(squid) = &self.squid else { return };
        if (eye[2] - 242.7).abs() > 28.0 || (eye[0] + 1.11).abs() > 28.0 || (eye[1] + 2.18).abs() > 28.0 {
            return;
        }
        let data = super::shoal_live::squid_pose(time);
        let (x, y, z) = (data[0], data[1], data[2]);
        if !aabb_in_frustum(planes, x - 0.22, y - 0.11, z - 0.22, x + 0.22, y + 0.11, z + 0.22) {
            return;
        }
        queue.write_buffer(&squid.axis, 0, bytemuck::cast_slice(&data));
        pass.set_pipeline(squid.pipelines.get(&samples).expect("squid pipeline"));
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_vertex_buffer(0, squid.body.slice(..));
        pass.set_vertex_buffer(1, squid.axis.slice(..));
        pass.set_index_buffer(squid.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..squid.index_count, 0, 0..1);
    }
}

/// uw4-live: bindings 4-6 of the live shoal layout (`cmpSmp`, `sunShadowTex`, `floatShadowTex`).
fn live_shadow_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let depth = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    };
    vec![
        wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
        depth(5),
        depth(6),
    ]
}

impl Squid {
    /// `pipeline(samples)` of `createSquid`: premultiplied blend, no culling.
    fn pipeline(&mut self, device: &wgpu::Device, layout: &wgpu::PipelineLayout, samples: u32) {
        let module = &self.module;
        self.pipelines.entry(samples).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("uw-squid"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("squidVS"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 40,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x2],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 32,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4],
                        }),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("squidFS"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
                            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        });
    }
}
