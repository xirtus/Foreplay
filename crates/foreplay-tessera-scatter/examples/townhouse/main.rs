// SPDX-License-Identifier: MPL-2.0
//! Draws a brick townhouse whose every brick, slate and moulding is a real piece.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example townhouse -- [--view front|closeup|roof|all]
//!  [--size WxH] [--samples S] [--out DIR]`

mod house;

use std::path::PathBuf;
use std::time::Instant;

use foreplay_tessera_scatter::{
    SHADOW_FORMAT, ScatterCamera, ScatterLight, ScatterOptions, ScatterOutput, ScatterRenderer, SunShadow, camera, select_cpu,
};
use house::{House, Scene, Shared};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SKY: &str = include_str!("sky.wgsl");
const MATERIAL: &str = include_str!("material.wgsl");
const POST: &str = include_str!("post.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SKY_VIEWS: u32 = 24;
const SKY_SIZE: u32 = 2048;
const SUN_SIZE: u32 = 8192;
const SUN_DIR: [f32; 3] = [-0.560, 0.470, 0.682];

fn invert(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    bevy_math::DMat4::from_cols_array_2d(&m.map(|c| c.map(f64::from))).inverse().as_mat4().to_cols_array_2d()
}

struct View {
    name: &'static str,
    cam: ScatterCamera,
    /// Centre and half width of the sun map.
    sun: ([f32; 3], f32),
    exposure: f32,
}

fn views(w: u32, h: u32) -> Vec<View> {
    // `rise` slides the picture up like a view camera, so walls stay upright
    let look = |eye, target, fov: f32, rise: f32| {
        let mut c = camera::look_at(eye, target, fov.to_radians(), w, h, 0.1, 120.0);
        for col in &mut c.view_proj {
            col[1] -= rise * col[3];
        }
        c
    };
    vec![
        View { name: "townhouse_front", cam: look([1.3, 3.4, 17.5], [3.4, 3.4, 0.0], 56.0, 0.44), sun: ([3.6, 6.5, 0.0], 13.0), exposure: 0.70 },
        View { name: "townhouse_closeup", cam: look([1.62, 2.35, 4.0], [2.78, 2.34, 0.0], 42.0, 0.0), sun: ([2.8, 2.6, 0.5], 4.6), exposure: 0.76 },
        View { name: "townhouse_roof", cam: look([0.15, 13.1, 5.9], [2.75, 12.25, 0.0], 47.0, 0.0), sun: ([3.0, 12.5, -0.5], 6.5), exposure: 0.70 },
    ]
}

fn main() -> Res<()> {
    let (mut size, mut samples, mut out, mut which) = ((1920u32, 1200u32), 2u32, PathBuf::from("townhouse"), "all".to_owned());
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                size = (w.parse()?, h.parse()?);
            }
            "--samples" => samples = v.parse::<u32>()?.clamp(1, 4),
            "--out" => out = v.into(),
            "--view" => which = v,
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&out)?;
    let (w, h) = size;
    let (sw, sh) = (w * samples, h * samples);

    let t = Instant::now();
    let mut s = Scene::default();
    let shared = Shared::new(&mut s);
    let main = House { x0: 0.0, modules: 21, bays: vec![1.32, 3.65, 5.98], door_bay: 1, up: 0.0, tint: 0.0, seed: 11 };
    let wide = main.width();
    house::build(&mut s, &shared, &main)?;
    let own = s.instances.len();
    let cook_main = t.elapsed();
    let left = House { x0: -1.05 - 6.29, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 0, up: 0.3, tint: 1.0, seed: 500 };
    let right = House { x0: wide + 1.05, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: 2, up: -0.45, tint: 2.0, seed: 900 };
    house::build(&mut s, &shared, &left)?;
    house::build(&mut s, &shared, &right)?;
    house::ground(&mut s, &[(-1.05, 0.0), (wide, wide + 1.05)], -8.0, 16.0)?;
    let cook = t.elapsed();
    let full = |i: &[foreplay_tessera_scatter::ScatterInstance]| -> usize { i.iter().map(|i| s.protos[i.proto as usize].lods[0].indices.len() / 3).sum() };
    println!(
        "townhouse: {own} pieces, {} triangles at full detail, cooked in {:.2} s; whole street: {} pieces, {} shapes, {} triangles, {:.2} s",
        full(&s.instances[..own]), cook_main.as_secs_f32(), s.instances.len(), s.protos.len(), full(&s.instances), cook.as_secs_f32()
    );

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
    let (sun_tex, sky_tex) = (depth_tex(SUN_SIZE, 1), depth_tex(SKY_SIZE, SKY_VIEWS));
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
        ],
    });
    let uniform = |size: u64| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let env_buf = uniform(64 + u64::from(SKY_VIEWS) * 80 + 64 * 16 + 16);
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
    let shader = format!("const SKY_VIEWS = {SKY_VIEWS}; const SKY_VIEWS_U = {SKY_VIEWS}u; const SKY_SIZE = {SKY_SIZE}.0;\n{SKY}\n{MATERIAL}");
    let mut sc = ScatterRenderer::with_options(&device, &s.protos, &shader, &ScatterOptions {
        output: ScatterOutput::GBuffer(&[HDR, HDR]),
        depth_format: wgpu::TextureFormat::Depth32Float,
        depth_view_format: SHADOW_FORMAT,
        depth_views: 1 + SKY_VIEWS,
        extra_layout: Some(&layout),
    })?;
    sc.set_instances(&device, &s.instances)?;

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
    let post_buf = uniform(160);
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
    let dirs: Vec<[f32; 3]> = (0..SKY_VIEWS)
        .map(|i| {
            let y = 0.04 + 0.94 * (i as f32 + 0.5) / SKY_VIEWS as f32;
            let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963_2 + 0.4);
            [r * a.cos(), y, r * a.sin()]
        })
        .collect();
    let light = ScatterLight { sun_dir: SUN_DIR, ..Default::default() };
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
    for v in views(w, h).iter().filter(|v| which == "all" || v.name.ends_with(&which)) {
        let (centre, radius) = v.sun;
        let sun = SunShadow { center: centre, radius, reach: 30.0, softness: 0.02 };
        let sun_vp = camera::sun_ortho(&sun, SUN_DIR, SUN_SIZE);
        let sky_sun = SunShadow { center: centre, radius: radius * 1.12, reach: 30.0, softness: 0.0 };
        let sky_vp: Vec<_> = dirs.iter().map(|d| camera::sun_ortho(&sky_sun, *d, SKY_SIZE)).collect();
        let mut u: Vec<f32> = sun_vp.concat();
        sky_vp.iter().for_each(|m| u.extend(m.concat()));
        dirs.iter().for_each(|d| u.extend([d[0], d[1], d[2], 0.0]));
        let mut streaks = s.streaks.clone();
        streaks.truncate(64);
        let count = streaks.len();
        streaks.resize(64, [0.0; 4]);
        u.extend(streaks.concat());
        u.extend([count as f32, 0.013 / (2.0 * radius), 0.0025 + radius / SUN_SIZE as f32 * 1.5, 0.0]);
        queue.write_buffer(&env_buf, 0, bytemuck::cast_slice(&u));
        let mut u: Vec<f32> = invert(&v.cam.view_proj).concat();
        u.extend(v.cam.view_proj.concat());
        u.extend([v.cam.position[0], v.cam.position[1], v.cam.position[2], v.cam.proj_scale]);
        u.extend([w as f32, h as f32, samples as f32, v.exposure]);
        queue.write_buffer(&post_buf, 0, bytemuck::cast_slice(&u));

        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        for (k, vp) in std::iter::once(&sun_vp).chain(&sky_vp).enumerate() {
            let c = ScatterCamera { view_proj: *vp, ..v.cam };
            sc.encode_cull_view(&queue, &mut enc, k as u32 + 1, &c, if k == 0 { 0.0 } else { 2.0 });
            depth_pass(&mut enc, if k == 0 { &sun_view } else { &sky_layers[k - 1] }, k as u32 + 1);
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
                color_attachments: &[target(&scene), target(&normals)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_bind_group(3, &env_bind, &[]);
            sc.draw(&mut p);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("post"), color_attachments: &[target(&out_view)], ..Default::default() });
            p.set_pipeline(&post);
            p.set_bind_group(0, &post_bind, &[]);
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
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(out.join(format!("{}.png", v.name)))?;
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
