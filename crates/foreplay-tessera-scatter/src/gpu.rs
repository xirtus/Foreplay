// SPDX-License-Identifier: MPL-2.0
//! wgpu side of Tessera scatter: buffers, the cull compute pass and the indirect draws.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{
    frustum_planes, prototype_bounds, validate_prototypes, ScatterCamera, ScatterError,
    ScatterInstance, ScatterLight, ScatterPrototype, ScatterVertex,
};

const SCATTER_WGSL: &str = include_str!("../shaders/scatter.wgsl");
const WORKGROUP: u32 = 256;
const INDIRECT_WORDS: u64 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuProto {
    center_radius: [f32; 4],
    first_bucket: u32,
    lod_count: u32,
    material: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuBucket {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    segment: u32,
    min_px: f32,
    proto: u32,
    lod: u32,
    capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuFrame {
    planes: [[f32; 4]; 6],
    cam_pos_proj_scale: [f32; 4],
    view_proj: [[f32; 4]; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    counts: [u32; 4],
}

/// Sizes of the current scatter set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScatterStats {
    pub prototypes: usize,
    pub buckets: usize,
    pub instances: usize,
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    pub instance_bytes: u64,
    /// Visible-list capacity (u32 entries): each prototype's instance count per LOD.
    pub visible_capacity: u64,
}

struct InstanceSet {
    count: u32,
    instances: wgpu::Buffer,
    _buckets: wgpu::Buffer,
    indirect: wgpu::Buffer,
    indirect_template: wgpu::Buffer,
    cull_bind: wgpu::BindGroup,
    draw_bind: wgpu::BindGroup,
    frame_bind: wgpu::BindGroup,
    bucket_capacity: Vec<u32>,
    visible_capacity: u64,
}

/// GPU-culled, LOD-picked, indirect-drawn scatter of many prototype meshes.
pub struct ScatterRenderer {
    protos_cpu: Vec<GpuProto>,
    buckets_cpu: Vec<GpuBucket>,
    two_sided: Vec<bool>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    vertex_bytes: u64,
    index_bytes: u64,
    protos: wgpu::Buffer,
    frame: wgpu::Buffer,
    _draw_params: wgpu::Buffer,
    draw_params_stride: u32,
    frame_layout: wgpu::BindGroupLayout,
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    draw_params_bind: wgpu::BindGroup,
    cull_pipeline: wgpu::ComputePipeline,
    draw_one_sided: wgpu::RenderPipeline,
    draw_two_sided: wgpu::RenderPipeline,
    set: Option<InstanceSet>,
}

impl std::fmt::Debug for ScatterRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScatterRenderer").field("stats", &self.stats()).finish()
    }
}

fn storage_entry(binding: u32, read_only: bool, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ScatterRenderer {
    /// Uploads the prototypes and builds the pipelines. `material_wgsl` must define
    /// `fn scatter_material(s: ScatterSurface) -> vec4f` (see [`crate::DEFAULT_MATERIAL_WGSL`]).
    /// Draws write `color_format` and test/write `depth_format` with `Less`.
    pub fn new(
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        material_wgsl: &str,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, ScatterError> {
        validate_prototypes(protos)?;
        let mut verts: Vec<ScatterVertex> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        let mut protos_cpu = Vec::new();
        let mut buckets_cpu = Vec::new();
        let mut two_sided = Vec::new();
        for (pi, p) in protos.iter().enumerate() {
            let (c, r) = prototype_bounds(p);
            protos_cpu.push(GpuProto {
                center_radius: [c[0], c[1], c[2], r],
                first_bucket: buckets_cpu.len() as u32,
                lod_count: p.lods.len() as u32,
                material: p.material,
                flags: u32::from(p.two_sided),
            });
            for (li, l) in p.lods.iter().enumerate() {
                buckets_cpu.push(GpuBucket {
                    index_count: l.indices.len() as u32,
                    first_index: idx.len() as u32,
                    base_vertex: verts.len() as i32,
                    segment: 0,
                    min_px: l.min_px,
                    proto: pi as u32,
                    lod: li as u32,
                    capacity: 0,
                });
                two_sided.push(p.two_sided);
                verts.extend_from_slice(&l.vertices);
                idx.extend_from_slice(&l.indices);
            }
        }
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_indices"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let protos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_protos"),
            contents: bytemuck::cast_slice(&protos_cpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_scatter_frame"),
            size: std::mem::size_of::<GpuFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut params = vec![0u8; stride as usize * buckets_cpu.len()];
        for b in 0..buckets_cpu.len() {
            params[b * stride as usize..b * stride as usize + 4].copy_from_slice(&(b as u32).to_le_bytes());
        }
        let draw_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_draw_params"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let all = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_frame_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: all,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true, all),
                storage_entry(3, true, all),
            ],
        });
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_cull_layout"),
            entries: &[
                storage_entry(0, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_draw_layout"),
            entries: &[storage_entry(2, true, wgpu::ShaderStages::VERTEX)],
        });
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tessera_scatter_params_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            }],
        });
        let draw_params_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_params"),
            layout: &params_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_params,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        });

        let source = format!("{SCATTER_WGSL}\n// ---- caller material ----\n{material_wgsl}\n");
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tessera_scatter"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tessera_scatter_cull_pl"),
            bind_group_layouts: &[Some(&frame_layout), Some(&cull_layout)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tessera_scatter_cull"),
            layout: Some(&cull_pl),
            module: &module,
            entry_point: Some("cs_cull"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tessera_scatter_draw_pl"),
            bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&params_layout)],
            immediate_size: 0,
        });
        let vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ScatterVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32],
        };
        let make = |cull: Option<wgpu::Face>, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vbl.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let draw_one_sided = make(Some(wgpu::Face::Back), "tessera_scatter_draw_one_sided");
        let draw_two_sided = make(None, "tessera_scatter_draw_two_sided");
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(ScatterError(format!("scatter shader/pipeline: {err}")));
        }
        Ok(Self {
            protos_cpu,
            buckets_cpu,
            two_sided,
            vertices,
            indices,
            vertex_bytes: (verts.len() * std::mem::size_of::<ScatterVertex>()) as u64,
            index_bytes: (idx.len() * 4) as u64,
            protos: protos_buf,
            frame,
            _draw_params: draw_params,
            draw_params_stride: stride,
            frame_layout,
            cull_layout,
            draw_layout,
            draw_params_bind,
            cull_pipeline,
            draw_one_sided,
            draw_two_sided,
            set: None,
        })
    }

    /// Replaces the instance list (any order). Instances naming a missing prototype are an error.
    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        instances: &[ScatterInstance],
    ) -> Result<(), ScatterError> {
        let np = self.protos_cpu.len();
        let mut per_proto = vec![0u32; np];
        for (i, inst) in instances.iter().enumerate() {
            let Some(c) = per_proto.get_mut(inst.proto as usize) else {
                return Err(ScatterError(format!(
                    "instance {i} names prototype {} (only {np})",
                    inst.proto
                )));
            };
            *c += 1;
        }
        let mut buckets = self.buckets_cpu.clone();
        let mut seg = 0u64;
        for b in &mut buckets {
            b.capacity = per_proto[b.proto as usize];
            b.segment = seg as u32;
            seg += u64::from(b.capacity);
        }
        if seg > u64::from(u32::MAX) {
            return Err(ScatterError("visible list over 4G entries".into()));
        }
        let template: Vec<u32> = buckets
            .iter()
            .flat_map(|b| [b.index_count, 0, b.first_index, b.base_vertex as u32, 0])
            .collect();
        let dummy = [ScatterInstance::default()];
        let inst_data: &[ScatterInstance] = if instances.is_empty() { &dummy } else { instances };
        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_instances"),
            contents: bytemuck::cast_slice(inst_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bucket_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_buckets"),
            contents: bytemuck::cast_slice(&buckets),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let indirect_template = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tessera_scatter_indirect_template"),
            contents: bytemuck::cast_slice(&template),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_scatter_indirect"),
            size: (template.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let visible = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_scatter_visible"),
            size: seg.max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_frame_bind"),
            layout: &self.frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.protos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bucket_buf.as_entire_binding() },
            ],
        });
        let cull_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_cull_bind"),
            layout: &self.cull_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: indirect.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: visible.as_entire_binding() },
            ],
        });
        let draw_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tessera_scatter_draw_bind"),
            layout: &self.draw_layout,
            entries: &[wgpu::BindGroupEntry { binding: 2, resource: visible.as_entire_binding() }],
        });
        self.set = Some(InstanceSet {
            count: instances.len() as u32,
            instances: inst_buf,
            _buckets: bucket_buf,
            indirect,
            indirect_template,
            cull_bind,
            draw_bind,
            frame_bind,
            bucket_capacity: buckets.iter().map(|b| b.capacity).collect(),
            visible_capacity: seg,
        });
        Ok(())
    }

    /// Writes this frame's camera and light, resets the draw arguments and records the cull
    /// pass. Call before the render pass that uses [`Self::draw`].
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &ScatterCamera,
        light: &ScatterLight,
    ) {
        let Some(set) = &self.set else { return };
        let f = GpuFrame {
            planes: frustum_planes(&camera.view_proj),
            cam_pos_proj_scale: [camera.position[0], camera.position[1], camera.position[2], camera.proj_scale],
            view_proj: camera.view_proj,
            sun_dir: [light.sun_dir[0], light.sun_dir[1], light.sun_dir[2], 0.0],
            sun_color: [light.sun_color[0], light.sun_color[1], light.sun_color[2], light.translucency],
            sky_color: [light.sky_color[0], light.sky_color[1], light.sky_color[2], 0.0],
            ground_color: [light.ground_color[0], light.ground_color[1], light.ground_color[2], 0.0],
            counts: [set.count, self.buckets_cpu.len() as u32, 0, 0],
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
        encoder.copy_buffer_to_buffer(&set.indirect_template, 0, &set.indirect, 0, set.indirect.size());
        if set.count == 0 {
            return;
        }
        let groups = set.count.div_ceil(WORKGROUP);
        let (gx, gy) = if groups <= 65_535 { (groups, 1) } else { (65_535, groups.div_ceil(65_535)) };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tessera_scatter_cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, &set.frame_bind, &[]);
        pass.set_bind_group(1, &set.cull_bind, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    /// Records the indirect draws into a render pass whose targets match the formats given to
    /// [`Self::new`]. The pass must come after [`Self::encode_cull`] in submission order.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(set) = &self.set else { return };
        pass.set_bind_group(0, &set.frame_bind, &[]);
        pass.set_bind_group(1, &set.draw_bind, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for two in [false, true] {
            pass.set_pipeline(if two { &self.draw_two_sided } else { &self.draw_one_sided });
            for (b, &cap) in set.bucket_capacity.iter().enumerate() {
                if cap == 0 || self.two_sided[b] != two {
                    continue;
                }
                pass.set_bind_group(2, &self.draw_params_bind, &[b as u32 * self.draw_params_stride]);
                pass.draw_indexed_indirect(&set.indirect, b as u64 * INDIRECT_WORDS * 4);
            }
        }
    }

    /// Reads back how many instances each (prototype, LOD) bucket drew in the last submitted
    /// frame, as `[prototype][lod]`. Blocks; for tests and tools.
    pub fn read_lod_counts(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Vec<u32>> {
        let Some(set) = &self.set else { return Vec::new() };
        let size = set.indirect.size();
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_scatter_readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&set.indirect, 0, &rb, 0, size);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(view) = slice.get_mapped_range() else { return Vec::new() };
        let words: Vec<u32> = bytemuck::cast_slice(&view).to_vec();
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); self.protos_cpu.len()];
        for (b, bk) in self.buckets_cpu.iter().enumerate() {
            out[bk.proto as usize].push(words[b * INDIRECT_WORDS as usize + 1]);
        }
        out
    }

    /// Sizes of the uploaded prototypes and instance set.
    #[must_use]
    pub fn stats(&self) -> ScatterStats {
        ScatterStats {
            prototypes: self.protos_cpu.len(),
            buckets: self.buckets_cpu.len(),
            instances: self.set.as_ref().map_or(0, |s| s.count as usize),
            vertex_bytes: self.vertex_bytes,
            index_bytes: self.index_bytes,
            instance_bytes: self.set.as_ref().map_or(0, |s| s.instances.size()),
            visible_capacity: self.set.as_ref().map_or(0, |s| s.visible_capacity),
        }
    }
}
