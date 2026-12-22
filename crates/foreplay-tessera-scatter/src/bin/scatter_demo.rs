// SPDX-License-Identifier: MPL-2.0
//! Tessera scatter demo: a 6 x 6 m forest floor with N instances of moss, leaves, pebbles and
//! twigs. Writes a PNG and a receipt (GPU LOD counts vs the CPU reference, frame times).
//! `scatter_demo [--instances N] [--size WxH] [--frames F] [--out DIR] [--eye x,y,z] [--target x,y,z]`

use std::time::Instant;

use foreplay_tessera_scatter::{ScatterLight, ScatterRenderer, camera, demo_scene, select_cpu};

const MATERIAL: &str = r"
fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn scatter_material(s: ScatterSurface) -> vec4f {
    let r = h1(s.seed);
    var c = vec3f(0.075, 0.050, 0.032);                       // humus
    var ao = 1.0;
    if (s.material == 0u) {
        let w = s.world_pos.xz * 9.0;
        c = c * (0.8 + 0.4 * fract(sin(dot(floor(w), vec2f(12.9, 78.2))) * 43758.5));
        ao = 0.8;
    } else if (s.material == 1u) {                             // moss: green, yellow tips
        let tip = smoothstep(0.3, 1.0, s.aux);
        c = mix(vec3f(0.030, 0.075, 0.015), vec3f(0.16, 0.22, 0.04), tip) * (0.75 + 0.5 * r);
        ao = 0.25 + 0.75 * s.aux;
    } else if (s.material == 2u) {                             // leaves: decay from tan to dark
        let fresh = mix(vec3f(0.42, 0.24, 0.07), vec3f(0.50, 0.38, 0.12), r);
        let old = vec3f(0.12, 0.07, 0.035);
        let vein = 1.0 - 0.25 * smoothstep(0.03, 0.0, abs(s.uv.x - 0.5));
        c = mix(fresh, old, s.a * s.a) * vein;
        ao = s.aux;
    } else if (s.material == 3u) {                             // pebbles
        c = vec3f(0.30, 0.29, 0.27) * (0.7 + 0.5 * r);
        ao = s.aux;
    } else {                                                   // twigs
        c = vec3f(0.17, 0.11, 0.07) * (0.8 + 0.4 * r);
        ao = s.aux;
    }
    return vec4f(c * (1.0 - 0.5 * s.sat), ao);
}
";

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}
fn v3(s: &str) -> [f32; 3] {
    let p: Vec<f32> = s.split(',').map(|x| x.parse().expect("number")).collect();
    [p[0], p[1], p[2]]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = arg(&args, "--instances").map_or(300_000, |s| s.parse().expect("--instances"));
    let (w, h) = arg(&args, "--size").map_or((1280, 720), |s| {
        let (a, b) = s.split_once('x').expect("WxH");
        (a.parse().expect("W"), b.parse().expect("H"))
    });
    let frames: u32 = arg(&args, "--frames").map_or(30, |s| s.parse().expect("--frames"));
    let out = std::path::PathBuf::from(arg(&args, "--out").unwrap_or("scatter-demo"));
    let eye = arg(&args, "--eye").map_or([0.35, 0.32, 1.25], v3);
    let target = arg(&args, "--target").map_or([0.0, 0.0, 0.0], v3);
    std::fs::create_dir_all(&out)?;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    let info = adapter.get_info();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;

    let protos = demo_scene::prototypes();
    let insts = demo_scene::instances(n, 3.0, 7);
    let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let depth_format = wgpu::TextureFormat::Depth32Float;
    let mut sc = ScatterRenderer::new(&device, &protos, MATERIAL, color_format, depth_format)?;
    sc.set_instances(&device, &insts)?;
    let cam = camera::look_at(eye, target, 50f32.to_radians(), w, h, 0.01, 50.0);
    let light = ScatterLight {
        sun_dir: [0.5, 0.55, -0.35],
        ..ScatterLight::default()
    };

    let tex = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let color = tex(
        color_format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let depth = tex(depth_format, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let (cv, dv) = (
        color.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );

    let frame = || {
        let mut enc = device.create_command_encoder(&Default::default());
        sc.encode_cull(&queue, &mut enc, &cam, &light);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scatter_demo"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.35,
                            g: 0.42,
                            b: 0.5,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            sc.draw(&mut pass);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    };
    frame();
    let mut times = Vec::new();
    for _ in 0..frames {
        let t = Instant::now();
        frame();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);

    let gpu = sc.read_lod_counts(&device, &queue);
    let cpu_sel = select_cpu(&protos, &insts, &cam);
    let mut cpu: Vec<Vec<u32>> = protos.iter().map(|p| vec![0; p.lods.len()]).collect();
    for (i, s) in cpu_sel.iter().enumerate() {
        if let Some(l) = s {
            cpu[insts[i].proto as usize][*l as usize] += 1;
        }
    }
    let mut tris = 0u64;
    for (p, lods) in gpu.iter().enumerate() {
        for (l, c) in lods.iter().enumerate() {
            tris += u64::from(*c) * (protos[p].lods[l].indices.len() / 3) as u64;
        }
    }
    let lod0_tris: u64 = insts
        .iter()
        .map(|i| (protos[i.proto as usize].lods[0].indices.len() / 3) as u64)
        .sum();

    // Read back the picture.
    let bpr = (w * 4).div_ceil(256) * 256;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(bpr * h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = rb
        .slice(..)
        .get_mapped_range()
        .map_err(|e| format!("map: {e:?}"))?;
    let mut img = image::RgbaImage::new(w, h);
    for y in 0..h {
        let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize];
        for x in 0..w {
            let p = &row[(x * 4) as usize..(x * 4 + 4) as usize];
            img.put_pixel(x, y, image::Rgba([p[0], p[1], p[2], 255]));
        }
    }
    drop(data);
    img.save(out.join("scatter.png"))?;

    let st = sc.stats();
    let receipt = format!(
        "{{\n  \"adapter\": \"{} ({:?})\",\n  \"instances\": {},\n  \"size\": [{w}, {h}],\n  \"frames\": {frames},\n  \"frame_ms_median\": {:.3},\n  \"frame_ms_p95\": {:.3},\n  \"gpu_lod_counts\": {:?},\n  \"cpu_lod_counts\": {:?},\n  \"gpu_equals_cpu\": {},\n  \"triangles_drawn\": {tris},\n  \"triangles_if_all_lod0\": {lod0_tris},\n  \"vertex_bytes\": {},\n  \"index_bytes\": {},\n  \"instance_bytes\": {}\n}}\n",
        info.name,
        info.backend,
        insts.len(),
        times[times.len() / 2],
        times[(times.len() * 95 / 100).min(times.len() - 1)],
        gpu,
        cpu,
        gpu == cpu,
        st.vertex_bytes,
        st.index_bytes,
        st.instance_bytes,
    );
    std::fs::write(out.join("receipt.json"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
