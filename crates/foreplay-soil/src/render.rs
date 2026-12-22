//! Close-ups of a [`Soil`] patch with wgpu: the field is baked into a fine height map with
//! `soil_relief` on top, then every pixel marches a ray over it and is shaded by `soil_look`,
//! wetted by `foreplay-wetness`. Works headless (lavapipe included); no window.
use crate::Soil;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Frame {
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    sky_c: [f32; 4],
    field: [f32; 4],
    bake: [f32; 4],
    look: [f32; 4],
    size: [f32; 4],
}

/// Where the camera is and what the light is like.
#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    /// Vertical field of view (degrees).
    pub fov: f32,
    pub width: u32,
    pub height: u32,
    /// Rays per pixel along each side (2 = four rays).
    pub samples: u32,
    /// Direction toward the sun (need not be unit).
    pub sun: [f32; 3],
    pub sun_strength: f32,
    pub sun_colour: [f32; 3],
    pub sky_colour: [f32; 3],
    pub exposure: f32,
    /// How open the canopy is, 0 closed .. 0.3 wide gaps.
    pub canopy: f32,
    /// 1 shows the field's wetness, 0 draws it dry.
    pub wet: f32,
    pub time: f32,
}

impl Default for Shot {
    fn default() -> Shot {
        Shot {
            eye: [0.0, 1.2, 1.6],
            target: [0.0, 0.0, 0.0],
            fov: 40.0,
            width: 1920,
            height: 1080,
            samples: 2,
            sun: [0.45, 0.62, -0.35],
            sun_strength: 3.2,
            sun_colour: [1.0, 0.93, 0.80],
            sky_colour: [0.42, 0.50, 0.55],
            exposure: 1.5,
            canopy: 0.12,
            wet: 1.0,
            time: 0.0,
        }
    }
}

/// The graphics card and the two passes.
#[derive(Debug)]
pub struct Renderer {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    bake: wgpu::ComputePipeline,
    shade: wgpu::ComputePipeline,
}

#[derive(Debug)]
pub struct Failure(pub String);
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Failure {}

pub(crate) fn norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    [v[0] / l, v[1] / l, v[2] / l]
}
pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl Renderer {
    pub fn new() -> Result<Renderer, Failure> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no graphics adapter: {e}")))?;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("soilpatch"),
            required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no device: {e}")))?;
        let src = format!(
            "{}\n{}\n{}",
            foreplay_wetness::WET_LOOK_WGSL,
            crate::SOIL_LOOK_WGSL,
            include_str!("../shaders/soil_patch.wgsl")
        );
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soil_patch"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipe = |entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let bake = pipe("bake");
        let shade = pipe("shade");
        Ok(Renderer {
            dev,
            queue,
            bake,
            shade,
        })
    }

    /// Draw `soil` as `shot` sees it; returns RGBA8 rows, `width` x `height`.
    pub fn draw(&self, soil: &Soil, shot: &Shot) -> Vec<u8> {
        let n = soil.n as u32;
        // the relief is baked four times finer than the field
        let fine = 4u32;
        let bn = n * fine;
        let texel = soil.cell / fine as f32;
        let fwd = norm([
            shot.target[0] - shot.eye[0],
            shot.target[1] - shot.eye[1],
            shot.target[2] - shot.eye[2],
        ]);
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let tan = (shot.fov.to_radians() * 0.5).tan();
        let (w, h) = (shot.width, shot.height);
        let frame = Frame {
            eye: [shot.eye[0], shot.eye[1], shot.eye[2], tan],
            fwd: [fwd[0], fwd[1], fwd[2], 0.0],
            right: [right[0], right[1], right[2], 0.0],
            up: [up[0], up[1], up[2], 0.0],
            sun: {
                let s = norm(shot.sun);
                [s[0], s[1], s[2], shot.sun_strength]
            },
            sun_c: [
                shot.sun_colour[0],
                shot.sun_colour[1],
                shot.sun_colour[2],
                0.0,
            ],
            sky_c: [
                shot.sky_colour[0],
                shot.sky_colour[1],
                shot.sky_colour[2],
                0.0,
            ],
            field: [soil.origin.0, soil.origin.1, soil.cell, n as f32],
            bake: [
                bn as f32,
                texel,
                w as f32 / h as f32,
                shot.samples.max(1) as f32,
            ],
            look: [shot.exposure, shot.canopy, shot.wet, shot.time],
            size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
        };
        let ubuf = self
            .dev
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frame"),
                contents: bytemuck::bytes_of(&frame),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let texels = soil.texels();
        let field = self.dev.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("field"),
                size: wgpu::Extent3d {
                    width: n,
                    height: n,
                    depth_or_array_layers: 3,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        );
        let field_v = field.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let stones = self
            .dev
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stones"),
                contents: bytemuck::cast_slice(&soil.stone_texels()),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let height = self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("relief"),
            size: wgpu::Extent3d {
                width: bn,
                height: bn,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let height_v = height.create_view(&Default::default());
        let out = self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("picture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_v = out.create_view(&Default::default());
        let bake_bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake"),
            layout: &self.bake.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&field_v),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&height_v),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stones.as_entire_binding(),
                },
            ],
        });
        let shade_bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shade"),
            layout: &self.shade.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&field_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&height_v),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&out_v),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stones.as_entire_binding(),
                },
            ],
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.bake);
            pass.set_bind_group(0, &bake_bg, &[]);
            pass.dispatch_workgroups(bn.div_ceil(8), bn.div_ceil(8), 1);
        }
        self.queue.submit([enc.finish()]);
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.shade);
            pass.set_bind_group(0, &shade_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        self.queue.submit([enc.finish()]);
        read_back(&self.dev, &self.queue, &out)
    }
}

/// Copy an RGBA8 picture back from the card, row by row; it must allow `COPY_SRC`.
pub fn read_back(dev: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let row = (w * 4).next_multiple_of(256);
    let b = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        t.size(),
    );
    queue.submit([enc.finish()]);
    b.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let v = b.slice(..).get_mapped_range();
    v.map_or_else(
        |_| vec![],
        |v| {
            v.chunks(row as usize)
                .flat_map(|r| r[..w as usize * 4].iter().copied())
                .collect()
        },
    )
}
