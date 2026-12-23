// SPDX-License-Identifier: MPL-2.0
//! Draws rooms that only lamps light: every lamp throws real shadows on all six sides, the dusty
//! air shows the beams, and walls take their carving and colour from pictures.

use super::house::Scene;
use bevy_math::DVec3;
use foreplay_tessera_scatter::camera;
use foreplay_tessera_scatter::{ScatterCamera, ScatterLight, ScatterOptions, ScatterOutput, ScatterRenderer};
use std::path::Path;
use std::time::Instant;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEEP: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const LAMPS: usize = 4;
const SIDE: u32 = 1536;
/// Size of a wall picture on the card.
const PAGE: (u32, u32) = (3584, 2560);

#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    pub at: DVec3,
    /// Nothing nearer than this casts a shadow: the flame or the ball itself.
    pub near: f32,
    pub colour: [f32; 3],
    /// Size of the light, for soft edges of shadows.
    pub wide: f32,
}

#[derive(Clone, Copy)]
pub struct View {
    pub name: &'static str,
    pub cam: ScatterCamera,
    pub exposure: f32,
    /// Share of light the dusty air scatters per metre.
    pub dust: f32,
}

/// One wall: colour with roughness, and slope with shade or glow and metal, 8 bits each.
struct Page {
    colour: Vec<u8>,
    form: Vec<u8>,
}

/// Loads `NAME_color.png` and `NAME_height.png`, and `NAME_metal.png` and `NAME_glow.png` if they exist. `size` is the wall in metres, `rise` the metres that
/// a full height stands for.
fn page(dir: &Path, name: &str, size: [f32; 2], rise: f32) -> Res<Option<Page>> {
    let file = |k: &str| dir.join(format!("{name}_{k}.png"));
    if !file("color").exists() {
        return Ok(None);
    }
    let fit = |i: image::DynamicImage| i.resize_exact(PAGE.0, PAGE.1, image::imageops::FilterType::Triangle);
    let colour = fit(image::open(file("color"))?).to_rgba8().into_raw();
    let h = fit(image::open(file("height"))?).to_luma16();
    let mask = |k: &str| -> Res<Option<image::GrayImage>> { Ok(if file(k).exists() { Some(fit(image::open(file(k))?).to_luma8()) } else { None }) };
    let (metal, glow) = (mask("metal")?, mask("glow")?);
    let at = |x: i64, y: i64| f32::from(h.get_pixel(x.clamp(0, i64::from(PAGE.0) - 1) as u32, y.clamp(0, i64::from(PAGE.1) - 1) as u32)[0]) / 65535.0 * rise;
    let step = [size[0] / PAGE.0 as f32, size[1] / PAGE.1 as f32];
    let mut form = Vec::with_capacity(colour.len());
    for y in 0..i64::from(PAGE.1) {
        for x in 0..i64::from(PAGE.0) {
            let (gx, gy) = ((at(x + 1, y) - at(x - 1, y)) / (2.0 * step[0]), (at(x, y - 1) - at(x, y + 1)) / (2.0 * step[1]));
            // how much higher the wall stands round here: hollows are darker
            let mean = [(-5, 0), (5, 0), (0, -5), (0, 5), (-9, -9), (9, 9), (-9, 9), (9, -9)].iter().map(|d| at(x + d.0, y + d.1)).sum::<f32>() / 8.0;
            let shade = (1.0 - (mean - at(x, y)).max(0.0) / 0.006).clamp(0.25, 1.0);
            let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            let of = |m: &Option<image::GrayImage>| m.as_ref().map_or(0, |m| m.get_pixel(x as u32, y as u32)[0]);
            let g = f32::from(of(&glow)) / 255.0;
            // the lower half of the third channel is shade, the upper half is glow
            let third = if g > 0.04 { 0.5 + 0.5 * g } else { shade * 0.5 };
            form.extend([byte(gx * 0.25 + 0.5), byte(gy * 0.25 + 0.5), byte(third), of(&metal)]);
        }
    }
    Ok(Some(Page { colour, form }))
}

/// Half the size, for walls far away.
fn halved(p: &[u8], w: u32, h: u32) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..(h / 2).max(1) {
        for x in 0..(w / 2).max(1) {
            for c in 0..4 {
                let s: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|(a, b)| u32::from(p[((y * 2 + b).min(h - 1) * w + (x * 2 + a).min(w - 1)) * 4 + c])).sum();
                out.push(((s + 2) / 4) as u8);
            }
        }
    }
    out
}

/// A wall picture to load: its name, the size of the wall and the metres of full height.
pub type Wall = (&'static str, [f32; 2], f32);

pub struct Job<'a> {
    pub scene: &'a Scene,
    pub lamps: &'a [Lamp],
    pub view: View,
    pub size: (u32, u32),
    pub samples: u32,
    pub out: &'a Path,
    pub walls: &'a [Wall],
    pub pages: &'a Path,
}

pub fn draw(j: &Job<'_>) -> Res<()> {
    let start = Instant::now();
    let (w, h) = j.size;
    let (sw, sh) = (w * j.samples, h * j.samples);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() }))?;
    let tex = |w: u32, h: u32, layers: u32, mips: u32, format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let (bound, drawn) = (wgpu::TextureUsages::TEXTURE_BINDING, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let array = || wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() };

    // ---- wall pictures; a wall without one keeps its plain stone ----
    let mips = 7;
    let count = j.walls.len() as u32;
    let colour_tex = tex(PAGE.0, PAGE.1, count, mips, wgpu::TextureFormat::Rgba8UnormSrgb, bound | wgpu::TextureUsages::COPY_DST);
    let form_tex = tex(PAGE.0, PAGE.1, count, mips, wgpu::TextureFormat::Rgba8Unorm, bound | wgpu::TextureUsages::COPY_DST);
    let mut have = [0.0_f32; 16];
    for (k, (name, size, rise)) in j.walls.iter().enumerate() {
        let Some(p) = page(j.pages, name, *size, *rise)? else { continue };
        have[k] = 1.0;
        for (t, mut data) in [(&colour_tex, p.colour), (&form_tex, p.form)] {
            let (mut w, mut h) = PAGE;
            for mip in 0..mips {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: k as u32 }, aspect: wgpu::TextureAspect::All },
                    &data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                data = halved(&data, w, h);
                (w, h) = (w / 2, h / 2);
            }
        }
    }

    // ---- lamps ----
    let layers = (LAMPS * 6) as u32;
    let shadow = tex(SIDE, SIDE, layers, 1, DEEP, bound | drawn);
    let faces: Vec<_> = (0..layers)
        .map(|i| shadow.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() }))
        .collect();
    let mut cams = Vec::new();
    for l in j.lamps {
        let e = l.at.as_vec3().to_array();
        for d in [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1e-4, 1.0, 0.0], [1e-4, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0_f32]] {
            cams.push(camera::look_at(e, [e[0] + d[0], e[1] + d[1], e[2] + d[2]], 92.0_f32.to_radians(), SIDE, SIDE, l.near, 30.0));
        }
    }
    let c = &j.view.cam;
    let mut u: Vec<f32> = bevy_math::DMat4::from_cols_array_2d(&c.view_proj.map(|c| c.map(f64::from))).inverse().as_mat4().to_cols_array().to_vec();
    u.extend(c.view_proj.concat());
    u.extend([c.position[0], c.position[1], c.position[2], j.lamps.len() as f32, w as f32, h as f32, j.samples as f32, j.view.exposure]);
    u.extend([j.view.dust, 0.0, 0.0, 0.0]);
    u.extend(have);
    for k in 0..LAMPS {
        let l = j.lamps.get(k).copied().unwrap_or(Lamp { at: DVec3::ZERO, near: 0.1, colour: [0.0; 3], wide: 0.0 });
        let p = l.at.as_vec3();
        u.extend([p.x, p.y, p.z, l.wide, l.colour[0], l.colour[1], l.colour[2], l.near]);
    }
    for k in 0..layers as usize {
        u.extend(cams.get(k).map_or([0.0; 16].to_vec(), |c| c.view_proj.concat()));
    }
    let room = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u.len() as u64 * 4, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    queue.write_buffer(&room, 0, bytemuck::cast_slice(&u));
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
    let texture = |sample_type, view_dimension| wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false };
    let (d2, many) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D2Array);
    let (soft, hard) = (wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureSampleType::Depth);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("room"),
        entries: &[
            entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            entry(1, texture(hard, many)),
            entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            entry(3, texture(soft, many)),
            entry(4, texture(soft, many)),
            entry(5, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ],
    });
    let linear = wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() };
    let smooth = device.create_sampler(&linear);
    let compare = device.create_sampler(&wgpu::SamplerDescriptor { compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() });
    let (sv, cv, fv) = (shadow.create_view(&array()), colour_tex.create_view(&array()), form_tex.create_view(&array()));
    let view = wgpu::BindingResource::TextureView;
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("room"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: room.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: view(&sv) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&compare) },
            wgpu::BindGroupEntry { binding: 3, resource: view(&cv) },
            wgpu::BindGroupEntry { binding: 4, resource: view(&fv) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&smooth) },
        ],
    });
    let light = include_str!("light.wgsl");
    let shader = format!("{}\n{}", light.replace("GROUP", "3"), include_str!("material.wgsl"));
    let mut sc = ScatterRenderer::with_options(&device, &j.scene.protos, &shader, &ScatterOptions {
        output: ScatterOutput::GBuffer(&[HDR, HDR]),
        depth_format: DEEP,
        depth_view_format: DEEP,
        depth_views: layers,
        extra_layout: Some(&layout),
    })?;
    sc.set_instances(&device, &j.scene.instances)?;

    // ---- shadows, picture, then air and glare ----
    let depth = |view| wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None };
    let clean = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } });
    let mut enc = device.create_command_encoder(&Default::default());
    for (k, c) in cams.iter().enumerate() {
        sc.encode_cull_view(&queue, &mut enc, k as u32 + 1, c, 0.0);
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("shadow"), depth_stencil_attachment: Some(depth(&faces[k])), ..Default::default() });
        sc.draw_depth(&mut p, k as u32 + 1);
    }
    sc.encode_cull(&queue, &mut enc, c, &ScatterLight::default());
    let of = |w, h, f| tex(w, h, 1, 1, f, bound | drawn).create_view(&Default::default());
    let (lit, normal, deep) = (of(sw, sh, HDR), of(sw, sh, HDR), of(sw, sh, DEEP));
    let (air, glare) = (of(w / 2, h / 2, HDR), of(w / 8, h / 8, HDR));
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("room"), color_attachments: &[clean(&lit), clean(&normal)], depth_stencil_attachment: Some(depth(&deep)), ..Default::default() });
        p.set_bind_group(3, &group, &[]);
        sc.draw(&mut p);
    }
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(format!("{}\n{}", light.replace("GROUP", "0"), include_str!("post.wgsl")).into()) });
    let raw = wgpu::TextureSampleType::Float { filterable: false };
    let reads = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("reads"),
        entries: &[entry(0, texture(raw, d2)), entry(1, texture(raw, d2)), entry(2, texture(hard, d2)), entry(3, texture(soft, d2)), entry(4, texture(soft, d2))],
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout), Some(&reads)], immediate_size: 0 });
    let blank = of(1, 1, HDR);
    let final_tex = tex(w, h, 1, 1, OUT, drawn | wgpu::TextureUsages::COPY_SRC);
    let final_view = final_tex.create_view(&Default::default());
    for (name, format, to, a, g) in [("fs_air", HDR, &air, &blank, &blank), ("fs_glare", HDR, &glare, &blank, &blank), ("fs_final", OUT, &final_view, &air, &glare)] {
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(name),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(name), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None,
            cache: None,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &reads,
            entries: &[&lit, &normal, &deep, a, g].into_iter().enumerate().map(|(i, v)| wgpu::BindGroupEntry { binding: i as u32, resource: view(v) }).collect::<Vec<_>>(),
        });
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some(name), color_attachments: &[clean(to)], ..Default::default() });
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &group, &[]);
        p.set_bind_group(1, &bind, &[]);
        p.draw(0..3, 0..1);
    }
    let bpr = (w * 4).div_ceil(256) * 256;
    let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    enc.copy_texture_to_buffer(
        final_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let data = back.slice(..).get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
    let rows: Vec<u8> = data.chunks_exact(bpr as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect();
    let img = image::RgbaImage::from_raw(w, h, rows).ok_or("picture size")?;
    image::DynamicImage::ImageRgba8(img).to_rgb8().save(j.out.join(format!("tomb_{}.png", j.view.name)))?;
    println!("{}: {:.0} s at {w}x{h}, walls drawn: {}", j.view.name, start.elapsed().as_secs_f64(), have.iter().filter(|h| **h > 0.0).count());
    Ok(())
}
