// SPDX-License-Identifier: MPL-2.0
//! Draws solid pieces and, in a second layer, glass and water. The glass has a sun map of its own,
//! so sunlight through it is dimmed instead of stopped, and a picture taken from below the water
//! level gives true reflections in still water. A last pass puts the layers together, adds light
//! hanging in the air of the hall and a little glare. After `townhouse/render.rs`.

use std::path::PathBuf;
use std::time::Instant;

use foreplay_tessera_scatter::{
    SHADOW_FORMAT, ScatterCamera, ScatterLight, ScatterOptions, ScatterOutput, ScatterRenderer, SunShadow, camera, select_cpu,
};

use crate::house::Scene;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SKY: &str = include_str!("sky.wgsl");
const POST: &str = include_str!("post.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SKY_VIEWS: u32 = 24;
const SKY_SIZE: u32 = 2048;
const SUN_SIZE: u32 = 8192;
const SUN_DIR: [f32; 3] = [-0.560, 0.610, 0.560];

fn invert(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    bevy_math::DMat4::from_cols_array_2d(&m.map(|c| c.map(f64::from))).inverse().as_mat4().to_cols_array_2d()
}

#[derive(Clone, Copy)]
pub struct View {
    pub name: &'static str,
    pub cam: ScatterCamera,
    /// Centre and half width of the sun map.
    pub sun: ([f32; 3], f32),
    /// How far above and below the sun map things still cast shadows.
    pub reach: f32,
    pub exposure: f32,
    /// Height of the still water that mirrors the scene.
    pub mirror: f32,
    /// Box of the hall: light is softer in it and the air hazy.
    pub hall: ([f32; 3], [f32; 3]),
    /// Share of light the air scatters per metre.
    pub haze: f32,
}

/// The same camera under the mirror plane. The picture is also flipped left to right, so that
/// triangles keep their winding.
fn mirrored(c: &ScatterCamera, y: f32) -> ScatterCamera {
    let mut m = *c;
    for r in 0..4 {
        m.view_proj[1][r] = -c.view_proj[1][r];
        m.view_proj[3][r] = c.view_proj[3][r] + 2.0 * y * c.view_proj[1][r];
    }
    for col in &mut m.view_proj {
        col[0] = -col[0];
    }
    m.position[1] = 2.0 * y - c.position[1];
    m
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

fn target(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
    })
}

/// Draws the views that `opt` asks for. `material` is WGSL like `material.wgsl`.
pub fn draw(s: &Scene, clear: &Scene, material: &str, views: &[View], opt: &Options) -> Res<()> {
    let (w, h) = opt.size;
    let samples = opt.samples;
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
    let (sun_tex, sky_tex, pane_tex) = (depth_tex(SUN_SIZE, 1), depth_tex(SKY_SIZE, SKY_VIEWS), depth_tex(SUN_SIZE, 1));
    let pane_view = pane_tex.create_view(&Default::default());
    let sun_view = sun_tex.create_view(&Default::default());
    let sky_array = sky_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let sky_layers: Vec<_> = (0..SKY_VIEWS)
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
            entry(4, map(wgpu::TextureViewDimension::D2)),
        ],
    });
    let uniform = |size: u64| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let env_buf = uniform(64 + u64::from(SKY_VIEWS) * 80 + 64);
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
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&pane_view) },
        ],
    });
    let shader = format!("const SKY_VIEWS = {SKY_VIEWS}; const SKY_VIEWS_U = {SKY_VIEWS}u; const SKY_SIZE = {SKY_SIZE}.0;\n{SKY}\n{material}");
    let mut sc = ScatterRenderer::with_options(&device, &s.protos, &shader, &ScatterOptions {
        output: ScatterOutput::GBuffer(&[HDR, HDR]),
        depth_format: wgpu::TextureFormat::Depth32Float,
        depth_view_format: SHADOW_FORMAT,
        depth_views: 1 + SKY_VIEWS,
        extra_layout: Some(&layout),
    })?;
    sc.set_instances(&device, &s.instances)?;
    let mut panes = ScatterRenderer::with_options(&device, &clear.protos, &shader, &ScatterOptions {
        output: ScatterOutput::GBuffer(&[HDR, HDR]),
        depth_format: wgpu::TextureFormat::Depth32Float,
        depth_view_format: SHADOW_FORMAT,
        depth_views: 1,
        extra_layout: Some(&layout),
    })?;
    panes.set_instances(&device, &clear.instances)?;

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
    let target_view = |w, h, f| tex(w, h, f, bound).create_view(&Default::default());
    let deep = wgpu::TextureFormat::Depth32Float;
    // solid picture, mirror picture, clear layer: colour, normal, depth each
    let solid = [target_view(sw, sh, HDR), target_view(sw, sh, HDR), target_view(sw, sh, deep)];
    let mirror = [target_view(sw, sh, HDR), target_view(sw, sh, HDR), target_view(sw, sh, deep)];
    let glass = [target_view(sw, sh, HDR), target_view(sw, sh, HDR), target_view(sw, sh, deep)];
    let (joined, air, glare) = (target_view(sw, sh, HDR), target_view(w / 2, h / 2, HDR), target_view(w / 8, h / 8, HDR));
    let out_tex = tex(w, h, OUT, wgpu::TextureUsages::COPY_SRC);
    let out_view = out_tex.create_view(&Default::default());
    let post_buf = uniform(272);
    let smooth_ = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(format!("{SKY}\n{POST}").into()) });
    let views_of = [&solid[0], &solid[1], &solid[2], &mirror[0], &mirror[2], &glass[0], &glass[1], &glass[2], &sun_view, &pane_view, &joined, &air, &glare];
    // each step reads some of the pictures by number and writes one
    let step = |entry: &str, format, reads: &[usize], samplers: bool| {
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let mut e = vec![wgpu::BindGroupEntry { binding: 0, resource: post_buf.as_entire_binding() }];
        e.extend(reads.iter().map(|&i| wgpu::BindGroupEntry { binding: i as u32 + 1, resource: wgpu::BindingResource::TextureView(views_of[i]) }));
        if samplers {
            e.push(wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(&smooth_) });
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("post"), layout: &pipe.get_bind_group_layout(0), entries: &e });
        (pipe, bind)
    };
    let join_step = step("fs_join", HDR, &[0, 2, 3, 4, 5, 6, 7], false);
    let air_step = step("fs_air", HDR, &[2, 7, 8, 9], false);
    let glare_step = step("fs_glare", HDR, &[10], false);
    let final_step = step("fs_final", OUT, &[1, 2, 7, 10, 11, 12], true);
    let bpr = (w * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

    // sky directions, evenly over the half dome
    let dirs: Vec<[f32; 3]> = (0..SKY_VIEWS)
        .map(|i| {
            let y = 0.04 + 0.94 * (i as f32 + 0.5) / SKY_VIEWS as f32;
            let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963_2 + 0.4);
            [r * a.cos(), y, r * a.sin()]
        })
        .collect();
    let light = ScatterLight { sun_dir: SUN_DIR, ..Default::default() };
    let depth_pass = |sc: &ScatterRenderer, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, k: u32| {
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
    for v in views.iter().filter(|v| opt.view == "all" || v.name.ends_with(&opt.view)) {
        let (centre, radius) = v.sun;
        let sun = SunShadow { center: centre, radius, reach: v.reach, softness: 0.02 };
        let sun_vp = camera::sun_ortho(&sun, SUN_DIR, SUN_SIZE);
        let sky_sun = SunShadow { center: centre, radius: radius * 1.12, reach: v.reach, softness: 0.0 };
        let sky_vp: Vec<_> = dirs.iter().map(|d| camera::sun_ortho(&sky_sun, *d, SKY_SIZE)).collect();
        let mut u: Vec<f32> = sun_vp.concat();
        sky_vp.iter().for_each(|m| u.extend(m.concat()));
        dirs.iter().for_each(|d| u.extend([d[0], d[1], d[2], 0.0]));
        // a sun half a degree wide, seen from things some 15 m under the roof
        u.extend([radius, 0.05 / (2.0 * radius), 0.0025 + radius / SUN_SIZE as f32 * 2.0, v.mirror]);
        u.extend([v.hall.0[0], v.hall.0[1], v.hall.0[2], 0.0, v.hall.1[0], v.hall.1[1], v.hall.1[2], 0.0]);
        queue.write_buffer(&env_buf, 0, bytemuck::cast_slice(&u));
        let mut u: Vec<f32> = invert(&v.cam.view_proj).concat();
        u.extend(v.cam.view_proj.concat());
        u.extend([v.cam.position[0], v.cam.position[1], v.cam.position[2], v.cam.proj_scale]);
        u.extend([w as f32, h as f32, samples as f32, v.exposure]);
        u.extend(sun_vp.concat());
        u.extend([v.hall.0[0], v.hall.0[1], v.hall.0[2], v.haze, v.hall.1[0], v.hall.1[1], v.hall.1[2], v.mirror]);
        queue.write_buffer(&post_buf, 0, bytemuck::cast_slice(&u));

        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            let c = ScatterCamera { view_proj: *vp, ..v.cam };
            sc.encode_cull_view(&queue, &mut enc, k as u32 + 1, &c, if k == 0 { 0.0 } else { 2.0 });
            depth_pass(&sc, &mut enc, if k == 0 { &sun_view } else { &sky_layers[k - 1] }, k as u32 + 1);
        }
        panes.encode_cull_view(&queue, &mut enc, 1, &ScatterCamera { view_proj: sun_vp, ..v.cam }, 0.0);
        depth_pass(&panes, &mut enc, &pane_view, 1);
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let shadow_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let layer = |sc: &ScatterRenderer, cam: &ScatterCamera, to: &[wgpu::TextureView; 3], mirror: f32| {
            // the material drops what lies under the water in the mirror picture
            queue.write_buffer(&env_buf, 64 + u64::from(SKY_VIEWS) * 80 + 28, bytemuck::cast_slice(&[mirror]));
            let mut enc = device.create_command_encoder(&Default::default());
            sc.encode_cull(&queue, &mut enc, cam, &light);
            {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("layer"),
                    color_attachments: &[target(&to[0]), target(&to[1])],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &to[2],
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                p.set_bind_group(3, &env_bind, &[]);
                sc.draw(&mut p);
            }
            queue.submit([enc.finish()]);
        };
        layer(&sc, &mirrored(&v.cam, v.mirror), &mirror, 1.0);
        layer(&sc, &v.cam, &solid, 0.0);
        layer(&panes, &v.cam, &glass, 0.0);
        let mut enc = device.create_command_encoder(&Default::default());
        for ((pipe, bind), to) in [(&join_step, &joined), (&air_step, &air), (&glare_step, &glare), (&final_step, &out_view)] {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("post"), color_attachments: &[target(to)], ..Default::default() });
            p.set_pipeline(pipe);
            p.set_bind_group(0, bind, &[]);
            p.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        {
            let data = readback.slice(..).get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
            let rows: Vec<u8> = data.chunks_exact(bpr as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect();
            let img = image::RgbaImage::from_raw(w, h, rows).ok_or("picture size")?;
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(opt.out.join(format!("{}.png", v.name)))?;
        }
        readback.unmap();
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
