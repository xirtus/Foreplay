// SPDX-License-Identifier: MPL-2.0
//! Draws a [`Scene`] of placed pieces to pictures: sun, sky light with real shadows, and a
//! finishing pass. Shared by the building examples; each brings its own scene and materials.

use std::path::PathBuf;
use std::time::Instant;

use foreplay_tessera_scatter::{
    SHADOW_FORMAT, ScatterCamera, ScatterInstance, ScatterLight, ScatterOptions, ScatterOutput, ScatterPrototype, ScatterRenderer, SunShadow, Sway, Wind, camera, select_cpu,
};

use crate::house::Scene;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SKY: &str = include_str!("sky.wgsl");
const POST: &str = include_str!("post.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const SUN_DIR: [f32; 3] = [-0.690, 0.485, 0.537];
pub const SUN_COLOR: [f32; 3] = [6.0, 4.5, 3.05];

fn invert(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    bevy_math::DMat4::from_cols_array_2d(&m.map(|c| c.map(f64::from))).inverse().as_mat4().to_cols_array_2d()
}

pub struct View {
    pub name: &'static str,
    pub cam: ScatterCamera,
    /// Centre and half width of the sun map.
    pub sun: ([f32; 3], f32),
    /// How far above and below the sun map things still cast shadows.
    pub reach: f32,
    pub exposure: f32,
}

/// `rise` slides the picture up like a view camera, so walls stay upright.
pub fn look(size: (u32, u32), eye: [f32; 3], target: [f32; 3], fov: f32, rise: f32, near: f32, far: f32) -> ScatterCamera {
    let mut c = camera::look_at(eye, target, fov.to_radians(), size.0, size.1, near, far);
    for col in &mut c.view_proj {
        col[1] -= rise * col[3];
    }
    c
}

/// `--view NAME --size WxH --samples S --out DIR`, the same for every building example.
pub struct Options {
    pub size: (u32, u32),
    pub samples: u32,
    pub out: PathBuf,
    pub view: String,
}

impl Options {
    pub fn from_args(out: &str) -> Res<Self> {
        let mut o = Self { size: (1920, 1200), samples: 2, out: PathBuf::from(out), view: "all".to_owned() };
        let mut it = std::env::args().skip(1);
        while let Some(k) = it.next() {
            let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
            match k.as_str() {
                "--size" => {
                    let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                    o.size = (w.parse()?, h.parse()?);
                }
                "--samples" => o.samples = v.parse::<u32>()?.clamp(1, 4),
                "--out" => o.out = v.into(),
                "--view" => o.view = v,
                _ => return Err(format!("unknown option {k}").into()),
            }
        }
        std::fs::create_dir_all(&o.out)?;
        Ok(o)
    }
}

/// How finely light and picture are worked out.
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub size: (u32, u32),
    /// Samples along each side of a pixel.
    pub samples: u32,
    pub sun_size: u32,
    pub sky_views: u32,
    pub sky_size: u32,
    /// Halvings of detail for the sky maps.
    pub sky_bias: f32,
}

impl Quality {
    pub fn still(size: (u32, u32), samples: u32) -> Self {
        Self { size, samples, sun_size: 8192, sky_views: 24, sky_size: 2048, sky_bias: 2.0 }
    }
}

/// The sun of one picture. `drift` moves the clouds.
#[derive(Clone, Copy, Debug)]
pub struct Sun {
    pub dir: [f32; 3],
    pub color: [f32; 3],
    pub drift: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self { dir: SUN_DIR, color: SUN_COLOR, drift: 0.0 }
    }
}

/// Everything that stays from picture to picture.
pub struct Renderer {
    q: Quality,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scatter: ScatterRenderer,
    sun_view: wgpu::TextureView,
    sky_layers: Vec<wgpu::TextureView>,
    env_buf: wgpu::Buffer,
    env_bind: wgpu::BindGroup,
    scene: wgpu::TextureView,
    normals: wgpu::TextureView,
    depth: wgpu::TextureView,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    post_buf: wgpu::Buffer,
    post: wgpu::RenderPipeline,
    post_bind: wgpu::BindGroup,
    readback: wgpu::Buffer,
    dirs: Vec<[f32; 3]>,
}

impl Renderer {
    /// `material` is WGSL like `material.wgsl`. `room[p]` is the most copies of shape `p` that
    /// [`Self::instances`] will ever ask for, if that is more than `instances` holds.
    pub fn new(protos: &[ScatterPrototype], instances: &[ScatterInstance], room: &[u32], material: &str, q: Quality) -> Res<Self> {
        let (w, h) = q.size;
        let samples = q.samples;
        let (sw, sh) = (w * samples, h * samples);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let info = adapter.get_info();
        println!("drawing on {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() }))?;
        let depth_tex = |size: u32, layers: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHADOW_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let (sun_tex, sky_tex) = (depth_tex(q.sun_size, 1), depth_tex(q.sky_size, q.sky_views));
        let sun_view = sun_tex.create_view(&Default::default());
        let sky_array = sky_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sky_layers: Vec<_> = (0..q.sky_views)
            .map(|i| {
                sky_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let map = |view_dimension| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension, multisampled: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("env"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, map(wgpu::TextureViewDimension::D2)),
                entry(2, map(wgpu::TextureViewDimension::D2Array)),
                entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            ],
        });
        let uniform = |size: u64| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let env_buf = uniform(64 + u64::from(q.sky_views) * 80 + 64 * 16 + 48);
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let env_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("env"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: env_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sun_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sky_array) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&cmp) },
            ],
        });
        let (n, sky_size) = (q.sky_views, q.sky_size);
        let shader = format!("const SKY_VIEWS = {n}; const SKY_VIEWS_U = {n}u; const SKY_SIZE = {sky_size}.0;\n{SKY}\n{material}");
        let mut sc = ScatterRenderer::with_options(&device, protos, &shader, &ScatterOptions {
            output: ScatterOutput::GBuffer(&[HDR, HDR]),
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth_view_format: SHADOW_FORMAT,
            depth_views: 1 + q.sky_views,
            extra_layout: Some(&layout),
        })?;
        sc.set_instances_with_room(&device, instances, room)?;

        let tex = |w: u32, h: u32, format, extra: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
                view_formats: &[],
            })
        };
        let bound = wgpu::TextureUsages::TEXTURE_BINDING;
        let scene = tex(sw, sh, HDR, bound).create_view(&Default::default());
        let normals = tex(sw, sh, HDR, bound).create_view(&Default::default());
        let depth = tex(sw, sh, wgpu::TextureFormat::Depth32Float, bound).create_view(&Default::default());
        let out_tex = tex(w, h, OUT, wgpu::TextureUsages::COPY_SRC);
        let out_view = out_tex.create_view(&Default::default());
        let post_buf = uniform(192);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(format!("{SKY}\n{POST}").into()) });
        let post = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_final"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: OUT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let post_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &post.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: post_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&scene) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&normals) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&depth) },
            ],
        });
        let bpr = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        // sky directions, evenly over the half dome
        let dirs: Vec<[f32; 3]> = (0..q.sky_views)
            .map(|i| {
                let y = 0.04 + 0.94 * (i as f32 + 0.5) / q.sky_views as f32;
                let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963_2 + 0.4);
                [r * a.cos(), y, r * a.sin()]
            })
            .collect();
        Ok(Self { q, device, queue, scatter: sc, sun_view, sky_layers, env_buf, env_bind, scene, normals, depth, out_tex, out_view, post_buf, post, post_bind, readback, dirs })
    }

    /// Replaces the instances from number `first` on.
    #[allow(dead_code)]
    pub fn instances(&self, first: usize, instances: &[ScatterInstance]) -> Res<()> {
        Ok(self.scatter.move_instances(&self.queue, first as u32, instances)?)
    }

    #[allow(dead_code)]
    pub fn wind(&mut self, wind: Wind, sway: &[Sway]) -> Res<()> {
        self.scatter.set_wind(wind);
        Ok(self.scatter.set_sway(&self.queue, sway)?)
    }

    /// Draws one picture. `sky` says which sky directions get a new shadow map; the others keep
    /// theirs. `instances` is what is on the GPU, to leave out empty draws. Returns it with the milliseconds for the shadow maps and for the picture.
    pub fn frame(&mut self, v: &View, sun_now: &Sun, streaks: &[[f32; 4]], instances: &[ScatterInstance], sky: impl Fn(usize) -> bool) -> Res<(image::RgbImage, [f64; 2])> {
        let q = self.q;
        let (w, h) = q.size;
        let bpr = (w * 4).div_ceil(256) * 256;
        let (device, queue) = (&self.device, &self.queue);
        let light = ScatterLight { sun_dir: sun_now.dir, ..Default::default() };
        let (centre, radius) = v.sun;
        let sun = SunShadow { center: centre, radius, reach: v.reach, softness: 0.02 };
        let sun_vp = camera::sun_ortho(&sun, sun_now.dir, q.sun_size);
        let sky_sun = SunShadow { center: centre, radius: radius * 1.12, reach: v.reach, softness: 0.0 };
        let sky_vp: Vec<_> = self.dirs.iter().map(|d| camera::sun_ortho(&sky_sun, *d, q.sky_size)).collect();
        let mut u: Vec<f32> = sun_vp.concat();
        sky_vp.iter().for_each(|m| u.extend(m.concat()));
        self.dirs.iter().for_each(|d| u.extend([d[0], d[1], d[2], 0.0]));
        let mut streaks = streaks.to_vec();
        streaks.truncate(64);
        let count = streaks.len();
        streaks.resize(64, [0.0; 4]);
        u.extend(streaks.concat());
        u.extend([count as f32, 0.013 / (2.0 * radius), 0.0025 + radius / q.sun_size as f32 * 1.5, (w * q.samples * 4096 + h * q.samples) as f32]);
        let glow = [sun_now.dir[0], sun_now.dir[1], sun_now.dir[2], sun_now.drift, sun_now.color[0], sun_now.color[1], sun_now.color[2], radius * 2.24 / q.sky_size as f32];
        u.extend(glow);
        queue.write_buffer(&self.env_buf, 0, bytemuck::cast_slice(&u));
        let mut u: Vec<f32> = invert(&v.cam.view_proj).concat();
        u.extend(v.cam.view_proj.concat());
        u.extend([v.cam.position[0], v.cam.position[1], v.cam.position[2], v.cam.proj_scale]);
        u.extend([w as f32, h as f32, q.samples as f32, v.exposure]);
        u.extend(glow);
        queue.write_buffer(&self.post_buf, 0, bytemuck::cast_slice(&u));

        self.scatter.skip_unused(0, instances, &v.cam, 0.0);
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            if k == 0 || sky(k - 1) {
                self.scatter.skip_unused(k as u32 + 1, instances, &ScatterCamera { view_proj: *vp, ..v.cam }, if k == 0 { 0.0 } else { q.sky_bias });
            }
        }
        let sc = &self.scatter;
        let depth_pass = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, k: u32| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            sc.draw_depth(&mut p, k);
        };
        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            if k > 0 && !sky(k - 1) {
                continue;
            }
            let c = ScatterCamera { view_proj: *vp, ..v.cam };
            sc.encode_cull_view(&queue, &mut enc, k as u32 + 1, &c, if k == 0 { 0.0 } else { q.sky_bias });
            depth_pass(&mut enc, if k == 0 { &self.sun_view } else { &self.sky_layers[k - 1] }, k as u32 + 1);
        }
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let shadow_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        sc.encode_cull(&queue, &mut enc, &v.cam, &light);
        let target = |view| Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        });
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("street"),
                color_attachments: &[target(&self.scene), target(&self.normals)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_bind_group(3, &self.env_bind, &[]);
            sc.draw(&mut p);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("post"), color_attachments: &[target(&self.out_view)], ..Default::default() });
            p.set_pipeline(&self.post);
            p.set_bind_group(0, &self.post_bind, &[]);
            p.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            self.out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &self.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        self.readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let img = {
            let data = self.readback.slice(..).get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
            let rows: Vec<u8> = data.chunks_exact(bpr as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect();
            let img = image::RgbaImage::from_raw(w, h, rows).ok_or("picture size")?;
            image::DynamicImage::ImageRgba8(img).to_rgb8()
        };
        self.readback.unmap();
        Ok((img, [shadow_ms, ms]))
    }
}

/// Draws the views that `opt` asks for. `material` is WGSL like `material.wgsl`.
#[allow(dead_code)]
pub fn draw(s: &Scene, material: &str, views: &[View], opt: &Options) -> Res<()> {
    let ((w, h), samples) = (opt.size, opt.samples);
    let mut r = Renderer::new(&s.protos, &s.instances, &[], material, Quality::still(opt.size, samples))?;
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        let (img, [shadow_ms, ms]) = r.frame(v, &Sun::default(), &s.streaks, &s.instances, |_| true)?;
        img.save(opt.out.join(format!("{}.png", v.name)))?;
        let (mut seen, mut tris) = (0usize, 0usize);
        for (i, l) in s.instances.iter().zip(select_cpu(&s.protos, &s.instances, &v.cam)) {
            if let Some(l) = l {
                seen += 1;
                tris += s.protos[i.proto as usize].lods[l as usize].indices.len() / 3;
            }
        }
        println!("{}: {seen} pieces, {tris} triangles in view; shadow maps {shadow_ms:.0} ms, picture {ms:.0} ms at {w}x{h} with {}x samples", v.name, samples * samples);
    }
    Ok(())
}
