// SPDX-License-Identifier: MPL-2.0
//! Walks a camera through the demo forest and writes pictures plus a report.
//!
//! `scatter_demo [--instances N] [--size WxH] [--frames F] [--at T] [--view picture|detail|objects]
//!               [--samples S] [--visit STEPS] [--look EYE,TARGET] [--wind SPEED] [--out DIR]`
//!
//! `--frames 1` renders one picture at `--at` (0 = close to the moss, 1 = the whole clearing);
//! more frames fly from 0 to 1. The report holds the GPU's choices, checked against the CPU.
//! `--visit` 1 to 7 leaves boot prints; 8 also digs a hole, and with more frames the visit happens
//! before your eyes. `--look` puts the camera at six
//! numbers, x,y,z,x,y,z, with heights above the ground. `--wind` is in m/s; the frames are then a
//! fifteenth of a second apart, and the visit is over before the first.

use std::path::PathBuf;
use std::time::Instant;

use foreplay_tessera_scatter::{camera, demo_scene, select_cpu_in, ScatterCamera, ScatterLight, ScatterRenderer, SunShadow, Surroundings, Wind};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const MATERIAL: &str = include_str!("../../shaders/demo_material.wgsl");
const POST: &str = include_str!("../../shaders/demo_post.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Args {
    instances: usize,
    size: (u32, u32),
    frames: u32,
    at: f32,
    view: u32,
    samples: u32,
    visit: usize,
    look: Option<[f32; 6]>,
    wind: f32,
    out: PathBuf,
}

fn args() -> Res<Args> {
    let mut a = Args { instances: 1_000_000, size: (1280, 720), frames: 1, at: 1.0, view: 0, samples: 2, visit: 0, look: None, wind: 0.0, out: "scatter-demo".into() };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--instances" => a.instances = v.parse()?,
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("--size WxH")?;
                a.size = (w.parse()?, h.parse()?);
            }
            "--frames" => a.frames = v.parse::<u32>()?.max(1),
            "--at" => a.at = v.parse()?,
            "--view" => a.view = ["picture", "detail", "objects"].iter().position(|n| *n == v).ok_or("unknown --view")? as u32,
            "--samples" => a.samples = v.parse::<u32>()?.clamp(1, 4),
            "--visit" => a.visit = v.parse()?,
            "--wind" => a.wind = v.parse()?,
            "--look" => {
                let n = v.split(',').map(str::parse).collect::<Result<Vec<f32>, _>>()?;
                a.look = Some(n.try_into().map_err(|_| "--look needs six numbers")?);
            }
            "--out" => a.out = v.into(),
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    Ok(a)
}

/// The flight: `t` = 0 at the moss, 1 with the whole clearing in view. Returns the camera and
/// the distance the lens is focused at.
fn flight(t: f32, w: u32, h: u32) -> (ScatterCamera, f32) {
    let s = t * t * (3.0 - 2.0 * t);
    let l = |a: f32, b: f32| a + (b - a) * s;
    let ground = |x: f32, z: f32, y: f32| demo_scene::terrain(x, z) + y;
    // distances grow geometrically, so the zoom feels even
    let z = 0.42 * (2.75f32 / 0.42).powf(s);
    let x = l(0.10, 0.02);
    let eye = [x, ground(x, z, 0.085 * (0.62f32 / 0.085).powf(s)), z];
    let (tx, tz) = (l(0.02, 0.0), l(0.0, -0.9));
    let target = [tx, ground(tx, tz, l(0.030, 0.26)), tz];
    let focus_z = l(0.03, -0.35);
    let d = [eye[0] - tx, eye[2] - focus_z];
    let focus = (d[0] * d[0] + d[1] * d[1]).sqrt();
    (camera::look_at(eye, target, l(0.62, 0.72), w, h, 0.02, 60.0), focus)
}

fn invert(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [[0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = f64::from(m[c][r]);
        }
        a[r][4 + r] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap_or(c);
        a.swap(c, p);
        let d = a[c][c];
        a[c].iter_mut().for_each(|x| *x /= d);
        for r in 0..4 {
            if r != c {
                let k = a[r][c];
                let row = a[c];
                a[r].iter_mut().zip(row).for_each(|(x, y)| *x -= k * y);
            }
        }
    }
    let mut out = [[0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[c][r] = a[r][4 + c] as f32;
        }
    }
    out
}

struct Pass {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    target: wgpu::TextureView,
}

fn main() -> Res<()> {
    let a = args()?;
    std::fs::create_dir_all(&a.out)?;
    let (w, h) = a.size;
    let (sw, sh) = (w * a.samples, h * a.samples);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    println!("drawing on {} ({:?})", info.name, info.backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))?;

    let t = Instant::now();
    let protos = demo_scene::prototypes();
    let forest = demo_scene::forest(&protos, a.instances, 7);
    let insts = &forest.instances;
    println!("grew {} objects in {:.1} s", insts.len(), t.elapsed().as_secs_f32());

    let material = format!("const VIEW: u32 = {}u;\n{}\n{MATERIAL}", a.view, foreplay_quarry::ROCK_LOOK_WGSL);
    let mut sc = ScatterRenderer::with_sun_shadows(&device, &protos, &material, HDR, DEPTH, 4096)?;
    sc.set_instances(&device, insts)?;
    let (mut map, how) = (demo_scene::clearing_map(), demo_scene::responses());
    sc.set_ground(&device, &queue, &map, &how)?;
    let sway = demo_scene::sways();
    sc.set_sway(&queue, &sway)?;
    let light = ScatterLight {
        sun_dir: [-0.66, 0.72, -0.40],
        sun_color: [7.6, 6.1, 4.1],
        translucency: 0.75,
        sky_color: [0.52, 0.66, 0.60],
        ground_color: [0.13, 0.13, 0.07],
    };

    let tex = |w: u32, h: u32, format, extra| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
    };
    let none = wgpu::TextureUsages::empty();
    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
    let (scene, depth) = (view(&tex(sw, sh, HDR, none)), view(&tex(sw, sh, DEPTH, none)));
    let shafts = view(&tex(w.div_ceil(2), h.div_ceil(2), HDR, none));
    let picture = view(&tex(w, h, HDR, none));
    let bloom = view(&tex(w.div_ceil(4), h.div_ceil(4), HDR, none));
    let out_tex = tex(w, h, OUT, wgpu::TextureUsages::COPY_SRC);
    let out_view = view(&out_tex);
    let post_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("post"),
        size: 176,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let linear = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(POST.into()) });
    let shadow = sc.sun_map().ok_or("no shadow map")?;
    let pass = |entry: &str, uses: &[u32], target: &wgpu::TextureView, format| -> Pass {
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let entries: Vec<_> = uses
            .iter()
            .map(|&binding| wgpu::BindGroupEntry {
                binding,
                resource: match binding {
                    0 => post_buf.as_entire_binding(),
                    1 => wgpu::BindingResource::Sampler(&linear),
                    2 => wgpu::BindingResource::Sampler(&cmp),
                    3 => wgpu::BindingResource::TextureView(&scene),
                    4 => wgpu::BindingResource::TextureView(&depth),
                    5 => wgpu::BindingResource::TextureView(shadow),
                    6 => wgpu::BindingResource::TextureView(&shafts),
                    7 => wgpu::BindingResource::TextureView(&picture),
                    _ => wgpu::BindingResource::TextureView(&bloom),
                },
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(entry), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        Pass { pipeline, bind, target: target.clone() }
    };
    let passes = [
        pass("fs_shafts", &[0, 2, 4, 5], &shafts, HDR),
        pass("fs_resolve", &[0, 1, 3, 4, 6], &picture, HDR),
        pass("fs_bloom", &[0, 1, 7], &bloom, HDR),
        pass("fs_final", &[0, 1, 7, 8], &out_view, OUT),
    ];

    let bpr = (w * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(bpr * h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut report = Vec::new();
    for f in 0..a.frames {
        let t = if a.frames == 1 { a.at } else { f as f32 / (a.frames - 1) as f32 };
        let (cam, focus) = match a.look {
            Some([x, y, z, tx, ty, tz]) => {
                let (eye, to) = ([x, demo_scene::terrain(x, z) + y, z], [tx, demo_scene::terrain(tx, tz) + ty, tz]);
                (camera::look_at(eye, to, 0.72, w, h, 0.02, 60.0), (x - tx).hypot(z - tz).hypot(eye[1] - to[1]))
            }
            None => flight(t, w, h),
        };
        let sun = SunShadow { center: [0.0, 0.2, -1.0], radius: 4.6, reach: 13.0, softness: 0.010 };
        let vp = sc.sun_matrix(&sun, light.sun_dir).ok_or("no shadow map")?;
        let mut u: Vec<f32> = invert(&cam.view_proj).concat();
        u.extend(vp.concat());
        u.extend([cam.position[0], cam.position[1], cam.position[2], focus]);
        u.extend([light.sun_dir[0], light.sun_dir[1], light.sun_dir[2], 9.0]);
        u.extend([w as f32, h as f32, a.samples as f32, if a.view == 0 { 0.0 } else { 1.0 }]);
        queue.write_buffer(&post_buf, 0, bytemuck::cast_slice(&u));

        // the last boot print is followed by a slower dig
        let done = if a.frames == 1 || a.wind > 0.0 { 1.0 } else { t };
        let (steps, dug) = if a.visit > 7 { (done * 11.0, (done * 11.0 - 7.0) / 4.0) } else { (done * a.visit as f32, 0.0) };
        demo_scene::visit(&mut map, steps as usize, dug.clamp(0.0, 1.0));
        let sent = sc.update_ground(&queue, &map);
        sc.set_wind(Wind { velocity: [0.8 * a.wind, -0.6 * a.wind], time: f as f32 / 15.0, gusts: 0.9 });

        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        // detail is chosen for the size of the finished picture
        sc.encode_cull_with_sun(&queue, &mut enc, &cam, &light, &sun);
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forest"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scene,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            sc.draw(&mut p);
        }
        for s in &passes {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &s.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(&s.pipeline);
            p.set_bind_group(0, &s.bind, &[]);
            p.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
            },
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
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(a.out.join(format!("frame_{f:04}.png")))?;
        }
        readback.unmap();

        let gpu = sc.read_lod_counts(&device, &queue);
        let mut cpu: Vec<Vec<u32>> = protos.iter().map(|p| vec![0; p.lods.len()]).collect();
        let around = Surroundings { ground: Some((&map, &how)), sway: (a.wind > 0.0).then_some(&sway) };
        for (i, l) in select_cpu_in(&protos, insts, &cam, &around).iter().enumerate() {
            if let Some(l) = l {
                cpu[insts[i].proto as usize][*l as usize] += 1;
            }
        }
        let tris = |c: &Vec<Vec<u32>>| -> u64 {
            c.iter().zip(&protos).flat_map(|(n, p)| n.iter().zip(&p.lods).map(|(n, l)| u64::from(*n) * (l.indices.len() / 3) as u64)).sum()
        };
        // Rounding can put an object that sits exactly on a limit into the neighbouring level.
        let moved: u32 = gpu.iter().flatten().zip(cpu.iter().flatten()).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        let drawn: u32 = gpu.iter().flatten().sum();
        report.push(format!(
            "    {{\"t\": {t:.4}, \"objects_drawn\": {drawn}, \"triangles\": {}, \"ground_bytes_sent\": {sent}, \"differs_from_cpu\": {moved}, \"ms\": {ms:.0}, \"lods\": {gpu:?}}}",
            tris(&gpu)
        ));
        println!("frame {f}: {drawn} objects, {} triangles, {moved} chosen differently from the CPU, {ms:.0} ms", tris(&gpu));
    }
    let full: u64 = insts.iter().map(|i| (protos[i.proto as usize].lods[0].indices.len() / 3) as u64).sum();
    let st = sc.stats();
    std::fs::write(
        a.out.join("report.json"),
        format!(
            "{{\n  \"adapter\": \"{} ({:?})\",\n  \"size\": [{w}, {h}],\n  \"samples_per_side\": {},\n  \"objects\": {},\n  \"triangles_at_full_detail\": {full},\n  \"mesh_bytes\": {},\n  \"instance_bytes\": {},\n  \"frames\": [\n{}\n  ]\n}}\n",
            info.name,
            info.backend,
            a.samples,
            insts.len(),
            st.vertex_bytes + st.index_bytes,
            st.instance_bytes,
            report.join(",\n")
        ),
    )?;
    println!("{full} triangles if nothing were simplified; report in {}", a.out.join("report.json").display());
    Ok(())
}
