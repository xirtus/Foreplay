//! wgpu renderer for the raindrop showcase: height pass, trace pass, post.

use crate::physics::{self, Impact};
use crate::scene::{Camera, Schedule, Set};

/// Most impacts uploaded per frame (matches `MAX_EV` in the shader).
pub const MAX_EVENTS: usize = 160;
/// Droplet slots per event in the precomputed droplet table (shader DPE).
pub const DROPS_PER_EVENT: usize = 80;
/// Height-field resolution (square).
pub const HF_RES: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniform {
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub time: [f32; 4],
    pub scene: [f32; 4],
    pub hf: [f32; 4],
    pub res: [f32; 4],
    pub opts: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EventGpu {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub d: [f32; 4],
    pub e: [f32; 4],
}

impl EventGpu {
    #[must_use]
    pub fn from_impact(i: &Impact) -> Self {
        Self {
            a: [i.x, i.z, i.t, i.d],
            b: [i.v[0], i.v[1], i.v[2], physics::axis_ratio(i.d)],
            c: [f32::from_bits(i.seed), i.dye, i.fingers as f32, 1.0],
            d: [i.crater_depth, i.crater_time, i.crown_height, i.crown_time],
            e: [i.jet_height, i.jet_time, i.ripple_amp, physics::rayleigh_frequency(i.d)],
        }
    }
}

fn norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Everything that changes per frame.
#[derive(Clone, Copy, Debug)]
pub struct FrameParams {
    pub set: Set,
    pub camera: Camera,
    /// Simulation time, seconds.
    pub t: f32,
    /// Exposure in simulation seconds (shutter / slow-motion factor).
    pub shutter: f32,
    pub frame_index: u32,
    pub exposure: f32,
    pub slowmo: f32,
    pub grain: f32,
}

fn rd_debug() -> f32 {
    static RD_DEBUG: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *RD_DEBUG.get_or_init(|| {
        std::env::var("RD_DEBUG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    })
}

impl FrameParams {
    #[must_use]
    pub fn uniform(&self, sched: &Schedule, n_events: usize, w: u32, h: u32, srgb_target: bool) -> FrameUniform {
        let cam = &self.camera;
        let eye = cam.eye();
        let fwd = norm([cam.target[0] - eye[0], cam.target[1] - eye[1], cam.target[2] - eye[2]]);
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let th = (0.5 * cam.fov_y()).tan();
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        let aspect = wf / hf;
        let coc_k = cam.coc_k_px(hf);
        let max_coc = (hf * 0.03).clamp(8.0, 48.0);
        let half = sched.patch_half;
        FrameUniform {
            cam_pos: [eye[0], eye[1], eye[2], cam.focus_distance()],
            cam_fwd: [fwd[0], fwd[1], fwd[2], th],
            cam_right: [right[0], right[1], right[2], aspect],
            cam_up: [up[0], up[1], up[2], coc_k],
            time: [self.t, self.shutter, self.frame_index as f32, n_events as f32],
            scene: [self.set.id(), sched.film_depth, self.exposure, max_coc],
            hf: [0.0, 0.0, half, 2.0 * half / HF_RES as f32],
            res: [wf, hf, 1.0 / wf, 1.0 / hf],
            opts: [self.grain, self.slowmo, rd_debug(), if srgb_target { 1.0 } else { 0.0 }],
        }
    }
}

pub struct Renderer {
    pub width: u32,
    pub height: u32,
    frame_buf: wgpu::Buffer,
    event_buf: wgpu::Buffer,
    height_pipe: wgpu::ComputePipeline,
    trace_pipe: wgpu::ComputePipeline,
    post_pipe: wgpu::RenderPipeline,
    bg0_height: wgpu::BindGroup,
    bg0_trace: wgpu::BindGroup,
    bg0_post: wgpu::BindGroup,
    bg1_height: wgpu::BindGroup,
    bg1_trace: wgpu::BindGroup,
    bg1_post: wgpu::BindGroup,
    _hf_tex: wgpu::Texture,
    _hdr_tex: wgpu::Texture,
    pub timestamps: Option<Timestamps>,
}

pub struct Timestamps {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f32,
}

pub const SHADER_SRC: &str = include_str!("../shaders/raindrops.wgsl");

impl Renderer {
    /// `target_format` is the colour format the post pass writes (surface or
    /// capture texture). `width`/`height` is the internal trace resolution.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat, width: u32, height: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raindrops"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rd_frame"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let event_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rd_events"),
            size: (std::mem::size_of::<EventGpu>() * MAX_EVENTS) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hf_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rd_height"),
            size: wgpu::Extent3d { width: HF_RES, height: HF_RES, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rd_hdr"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hf_view = hf_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rd_lin"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let height_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rd_height"),
            layout: None,
            module: &module,
            entry_point: Some("cs_height"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let trace_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rd_trace"),
            layout: None,
            module: &module,
            entry_point: Some("cs_trace"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let post_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rd_post"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_full"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_post"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Droplet table written by the height pass, read by the trace.
        let drop_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rd_drops"),
            size: (MAX_EVENTS * DROPS_PER_EVENT * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg0 = |layout: &wgpu::BindGroupLayout, with_events: bool, drops_binding: Option<u32>| {
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }];
            if with_events {
                entries.push(wgpu::BindGroupEntry { binding: 1, resource: event_buf.as_entire_binding() });
            }
            if let Some(b) = drops_binding {
                entries.push(wgpu::BindGroupEntry { binding: b, resource: drop_buf.as_entire_binding() });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rd_bg0"), layout, entries: &entries })
        };
        let bg0_height = bg0(&height_pipe.get_bind_group_layout(0), true, Some(2));
        let bg0_trace = bg0(&trace_pipe.get_bind_group_layout(0), true, Some(3));
        let bg0_post = bg0(&post_pipe.get_bind_group_layout(0), false, None);
        let bg1_height = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rd_bg1_h"),
            layout: &height_pipe.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hf_view) }],
        });
        let bg1_trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rd_bg1_t"),
            layout: &trace_pipe.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hf_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hdr_view) },
            ],
        });
        let bg1_post = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rd_bg1_p"),
            layout: &post_pipe.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&hdr_view) }],
        });

        let timestamps = if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            let set = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("rd_ts"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rd_ts_resolve"),
                size: 6 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rd_ts_read"),
                size: 6 * 8,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Some(Timestamps { set, resolve, read, period_ns: queue.get_timestamp_period() })
        } else {
            None
        };

        Self {
            width,
            height,
            frame_buf,
            event_buf,
            height_pipe,
            trace_pipe,
            post_pipe,
            bg0_height,
            bg0_trace,
            bg0_post,
            bg1_height,
            bg1_trace,
            bg1_post,
            _hf_tex: hf_tex,
            _hdr_tex: hdr_tex,
            timestamps,
        }
    }

    /// Upload the frame and encode all three passes into `target`.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        uniform: &FrameUniform,
        events: &[EventGpu],
    ) {
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(uniform));
        if !events.is_empty() {
            queue.write_buffer(&self.event_buf, 0, bytemuck::cast_slice(&events[..events.len().min(MAX_EVENTS)]));
        }
        let ts = self.timestamps.as_ref();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rd_height"),
                timestamp_writes: ts.map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&self.height_pipe);
            pass.set_bind_group(0, &self.bg0_height, &[]);
            pass.set_bind_group(1, &self.bg1_height, &[]);
            pass.dispatch_workgroups(HF_RES.div_ceil(8), HF_RES.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rd_trace"),
                timestamp_writes: ts.map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: Some(3),
                }),
            });
            pass.set_pipeline(&self.trace_pipe);
            pass.set_bind_group(0, &self.bg0_trace, &[]);
            pass.set_bind_group(1, &self.bg1_trace, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rd_post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts.map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(4),
                    end_of_pass_write_index: Some(5),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.post_pipe);
            pass.set_bind_group(0, &self.bg0_post, &[]);
            pass.set_bind_group(1, &self.bg1_post, &[]);
            pass.draw(0..3, 0..1);
        }
        if let Some(t) = ts {
            encoder.resolve_query_set(&t.set, 0..6, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, 6 * 8);
        }
    }

    /// Read the GPU pass times (ms) of the last submitted frame: height,
    /// trace, post. Blocks until the GPU is done.
    pub fn read_timings(&self, device: &wgpu::Device) -> Option<[f32; 3]> {
        let t = self.timestamps.as_ref()?;
        let slice = t.read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok()?;
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let v: &[u64] = bytemuck::cast_slice(&data);
        let ms = |a: u64, b: u64| (b.wrapping_sub(a)) as f32 * t.period_ns / 1.0e6;
        let out = [ms(v[0], v[1]), ms(v[2], v[3]), ms(v[4], v[5])];
        drop(data);
        t.read.unmap();
        Some(out)
    }
}

/// Helper used by both binaries and tests: build the GPU event list for `t`.
pub fn events_for(sched: &Schedule, camera: &Camera, t: f32, scratch: &mut Vec<Impact>, out: &mut Vec<EventGpu>) {
    sched.events_around(t, MAX_EVENTS, scratch);
    out.clear();
    // Detail level: full near the focus point, thinned out with distance
    // from it (those splashes are small on screen and deep in the bokeh).
    let frame_h = 2.0 * camera.distance * (0.5 * camera.fov_y()).tan();
    out.extend(scratch.iter().map(|i| {
        let mut g = EventGpu::from_impact(i);
        let dx = i.x - camera.target[0];
        let dz = i.z - camera.target[2];
        let r = (dx * dx + dz * dz).sqrt();
        g.c[3] = (1.25 - r / (0.9 * frame_h)).clamp(0.12, 1.0);
        g
    }));
}
