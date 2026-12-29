// SPDX-License-Identifier: MPL-2.0
use super::*;

fn ground() -> HeightField {
    let n = 64u32;
    let cell = 0.05;
    let heights = (0..n * n)
        .map(|k| {
            let (x, z) = ((k % n) as f32 * cell, (k / n) as f32 * cell);
            0.10 * (x * 3.0).sin() * (z * 2.0).cos()
        })
        .collect();
    HeightField { width: n, depth: n, origin_xz: [-1.6, -1.6], cell, heights }
}

fn shower(n: u32) -> Vec<Particle> {
    (0..n)
        .map(|i| {
            let a = i as f32 * 2.399_963;
            let r = 0.9 * (i as f32 / n as f32).sqrt();
            Particle::new([r * a.cos(), 0.6 + 0.2 * (i % 7) as f32 / 7.0, r * a.sin()], [0.3 * a.sin(), 0.0, 0.3 * a.cos()], 60.0, [0.2, 0.1, 0.05], 0.004)
        })
        .collect()
}

fn resting() -> IguazuConfig {
    IguazuConfig { drag: 0.1, restitution: 0.3, friction: 0.4, rest_speed: 0.15, rest_min_age: 0.1, ..IguazuConfig::default() }
}

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    if adapter.is_none() {
        // A machine without any GPU or software rasterizer cannot run this; fail when asked to.
        assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no GPU adapter, but IGUAZU_REQUIRE_GPU is set");
        eprintln!("SKIPPED: no GPU adapter");
    }
    pollster::block_on(adapter?.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[test]
fn every_crumb_ends_up_resting_on_the_ground() {
    let (hf, cfg) = (ground(), resting());
    let mut p = shower(2_000);
    let mut rested = Vec::new();
    for s in 0..1_200 {
        rested.extend(step_cpu(&mut p, &cfg, Some(&hf), 1.0 / 120.0, s as f32 / 120.0).rested);
    }
    assert_eq!(rested.len(), 2_000, "nothing may vanish or keep jittering");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        let gap = y - radius - hf.height_at(x, z);
        assert!(gap.abs() < 0.002, "a crumb rests {gap} m off the ground at ({x}, {z})");
    }
}

#[test]
fn a_cliff_pushes_particles_out_sideways_not_up_to_the_top() {
    // A 1 m cliff between x = 0 and x = 0.05; the particle flies into its face half way up.
    let hf = HeightField { width: 41, depth: 3, origin_xz: [-1.0, -0.05], cell: 0.05, heights: (0..123).map(|k| if k % 41 > 20 { 1.0 } else { 0.0 }).collect() };
    let cfg = IguazuConfig { drag: 0.0, ..IguazuConfig::default() };
    let mut p = [Particle::new([-0.05, 0.5, 0.0], [2.0, 0.0, 0.0], 5.0, [1.0; 3], 0.005)];
    let mut top: f32 = 0.0;
    for s in 0..60 {
        step_cpu(&mut p, &cfg, Some(&hf), 1.0 / 240.0, s as f32 / 240.0);
        top = top.max(p[0].pos_age[1]);
    }
    assert!(top < 0.56, "the particle climbed to {top} m");
    assert!(p[0].pos_age[0] < 0.05, "the particle went through the cliff to x = {}", p[0].pos_age[0]);
}

#[test]
fn turbulence_neither_gathers_nor_drains() {
    // Divergence of the curl noise by central differences.
    let e = 1e-2;
    for i in 0..200 {
        let p = [i as f32 * 0.37, i as f32 * 0.11 - 3.0, i as f32 * -0.23];
        let d: f32 = (0..3)
            .map(|k| {
                let (mut a, mut b) = (p, p);
                a[k] += e;
                b[k] -= e;
                (curl_noise(a, 1.3, 0.7)[k] - curl_noise(b, 1.3, 0.7)[k]) / (2.0 * e)
            })
            .sum();
        assert!(d.abs() < 2e-3, "divergence {d} at {p:?}");
    }
}

#[test]
fn gpu_matches_cpu_in_flight_bounce_and_splash() {
    let Some((device, queue)) = gpu() else { return };
    let hf = ground();
    // Water covers the low half of the ground, a ball sits in the middle, turbulence is on.
    let cfg = IguazuConfig { water_y: 0.0, water_flow_xz: [0.2, 0.1], sphere_center: [0.2, 0.1, 0.2], sphere_radius: 0.25, curl_amplitude: 0.8, curl_frequency: 2.0, ..IguazuConfig::default() };
    let mut cpu = shower(5_000);
    let mut sys = IguazuSystem::new(&device, 5_000, 1).expect("system");
    sys.set_height_field(&device, &queue, &hf).expect("ground");
    sys.emit(&queue, &cpu);
    let steps = 40;
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut alive = 0;
    for s in 0..steps {
        let t = s as f32 / 120.0;
        sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, t);
        alive = step_cpu(&mut cpu, &cfg, Some(&hf), 1.0 / 120.0, t).alive.len();
    }
    queue.submit([enc.finish()]);
    assert_eq!(sys.read_live_count(&device, &queue) as usize, alive);
    let gpu = sys.read_particles(&device, &queue);
    // Rounding differs by a hair between chips and a bounce magnifies it, so compare the crowd:
    // nearly all particles agree to a tenth of a millimetre.
    let mut off: Vec<f32> = gpu
        .iter()
        .zip(&cpu)
        .map(|(a, b)| (0..3).map(|k| (a.pos_age[k] - b.pos_age[k]).powi(2)).sum::<f32>().sqrt())
        .collect();
    off.sort_by(f32::total_cmp);
    assert!(off[off.len() * 99 / 100] < 1e-4, "99% of particles within {} m", off[off.len() * 99 / 100]);
}

#[test]
fn gpu_resting_list_keeps_every_crumb() {
    let Some((device, queue)) = gpu() else { return };
    let (hf, cfg) = (ground(), resting());
    let mut sys = IguazuSystem::new(&device, 3_000, 3_000).expect("system");
    sys.set_height_field(&device, &queue, &hf).expect("ground");
    sys.emit(&queue, &shower(3_000));
    for s in 0..40 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for k in 0..30 {
            sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, (s * 30 + k) as f32 / 120.0);
        }
        queue.submit([enc.finish()]);
    }
    assert_eq!(sys.read_live_count(&device, &queue), 0);
    let rested = sys.read_rested(&device, &queue);
    assert_eq!(rested.len(), 3_000);
    let mut seen: Vec<u32> = rested.iter().map(|r| r.color_seed[3] as u32).collect();
    seen.sort_unstable();
    assert!(seen.iter().enumerate().all(|(i, s)| i as u32 == *s), "every slot rests exactly once");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        assert!((y - radius - hf.height_at(x, z)).abs() < 0.002);
    }
}

#[test]
fn the_resting_list_travels_to_the_cpu_without_waiting_and_loses_nobody() {
    let Some((device, queue)) = gpu() else { return };
    // a list far too short for everyone at once
    let mut sys = IguazuSystem::new(&device, 4_096, 128).unwrap();
    sys.set_height_field(&device, &queue, &ground()).unwrap();
    let first = sys.emit(&queue, &shower(3_000));
    let mut cargo = Cargo::new(4_096);
    assert!(cargo.load(first, 0..3_000u32).is_empty());
    let mut landed = Vec::new();
    for frame in 0..6_000u32 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for k in 0..4 {
            sys.step(&queue, &mut enc, &resting(), 1.0 / 120.0, (frame * 4 + k) as f32 / 120.0);
        }
        sys.collect_rested(&device, &mut enc);
        queue.submit([enc.finish()]);
        landed.extend(cargo.unload(&sys.arrived(&device)).into_iter().map(|(_, id)| id));
        if landed.len() == 3_000 {
            break;
        }
    }
    assert_eq!(cargo.in_flight().count(), 0);
    landed.sort_unstable();
    assert!(landed.into_iter().eq(0..3_000), "every crumb arrives exactly once");
}

#[test]
fn bad_input_is_refused() {
    let Some((device, queue)) = gpu() else { return };
    assert!(IguazuSystem::new(&device, 0, 1).is_err());
    let mut sys = IguazuSystem::new(&device, 1, 1).expect("system");
    let hf = HeightField { width: 4, depth: 4, origin_xz: [0.0; 2], cell: 0.1, heights: vec![0.0; 15] };
    assert!(sys.set_height_field(&device, &queue, &hf).is_err());
}

#[test]
fn a_grain_shades_what_is_under_it_and_is_shaded_by_what_is_above_it() {
    let Some((device, queue)) = gpu() else { return };
    const N: u32 = 64;
    let target = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let read = |t: &wgpu::Texture, aspect| -> Vec<u8> {
        let row = N * 4;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * N),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            t.size(),
        );
        queue.submit([enc.finish()]);
        read_buffer(&device, &queue, &buf, 0, u64::from(row * N))
    };
    let depth_format = wgpu::TextureFormat::Depth32Float;
    let sun_map = target(depth_format);
    let sun_view = sun_map.create_view(&Default::default());
    // Two still grains of 0.2 m, one 1 m above the other and 0.5 m to the side of the third.
    let mut sys = IguazuSystem::new(&device, 8, 8).expect("system");
    let grain = |x: f32, y: f32| Particle::new([x, y, 0.0], [0.0; 3], 60.0, [0.5; 3], 0.2);
    sys.emit(&queue, &[grain(-0.5, 1.5), grain(-0.5, 0.5), grain(0.5, 0.5)]);
    let mut enc = device.create_command_encoder(&Default::default());
    sys.step(&queue, &mut enc, &IguazuConfig { gravity: [0.0; 3], ..IguazuConfig::default() }, 1.0 / 1000.0, 0.0);
    // The sun stands overhead; its map covers 2 x 2 m, from 2 m up down to the ground.
    let sun = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]];
    let look = DrawSettings { sun_dir: [0.0, 1.0, 0.0], lumpiness: 0.0, ..DrawSettings::default() };
    let caster = SunCaster::new(&device, &sys, depth_format).expect("caster");
    caster.prepare(&queue, sun, &look);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &sun_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        caster.draw(&sys, &mut pass);
    }
    queue.submit([enc.finish()]);
    let raw = read(&sun_map, wgpu::TextureAspect::DepthOnly);
    let depth: &[f32] = bytemuck::cast_slice(&raw);
    let at = |x: f32| depth[(N / 2 * N) as usize + ((x * 0.5 + 0.5) * N as f32) as usize];
    assert!((at(-0.5) - 0.25).abs() < 0.01 && (at(0.5) - 0.75).abs() < 0.01, "{} {}", at(-0.5), at(0.5));
    let shaded = depth.iter().filter(|d| **d < 1.0).count() as f32 / (N * N) as f32 * 4.0;
    let discs = 2.0 * std::f32::consts::PI * 0.04;
    assert!((shaded - discs).abs() < 0.1 * discs, "{shaded} m2 of ground in shadow, two discs are {discs}");

    let mut draw = IguazuRenderer::new(&device, &sys, Look::Lit, wgpu::TextureFormat::Rgba8Unorm, depth_format).expect("renderer");
    let (color, depth) = (target(wgpu::TextureFormat::Rgba8Unorm), target(depth_format));
    let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    // Seen from the front, a little from above.
    let cam = Camera::look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0], 60f32.to_radians(), 1.0, 0.1, 10.0);
    let mut shoot = |map: Option<SunMap<'_>>| {
        draw.set_sun_map(&device, &sys, map);
        draw.prepare(&queue, &cam, &look);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw.draw_live(&sys, &mut pass);
        }
        queue.submit([enc.finish()]);
        let px = read(&color, wgpu::TextureAspect::All);
        // brightness on the upper half of a grain
        [(-0.5f32, 1.5f32), (-0.5, 0.5), (0.5, 0.5)].map(|(x, y)| {
            let s = N as f32 * 0.5 / (3.0 * 30f32.to_radians().tan());
            let (i, j) = ((N as f32 * 0.5 + x * s) as usize, (N as f32 * 0.5 - (y + 0.1 - 1.0) * s) as usize);
            i32::from(px[(j * N as usize + i) * 4])
        })
    };
    let open = shoot(None);
    let [top, below, beside] = shoot(Some(SunMap { depth: &sun_view, view_proj: sun }));
    assert!(open.iter().all(|c| *c > 60), "all three are sunlit without a map: {open:?}");
    assert!((top - open[0]).abs() <= 1 && (beside - open[2]).abs() <= 1, "no grain shades itself");
    assert!(below * 2 < open[1], "the lower grain is in the shadow of the upper one: {below} of {}", open[1]);
}

#[test]
fn only_the_ground_that_changed_is_sent_and_crumbs_land_on_it() {
    let Some((device, queue)) = gpu() else { return };
    let (mut hf, cfg) = (ground(), resting());
    let all = u64::from(hf.width * hf.depth * 4);
    let mut sys = IguazuSystem::new(&device, 4_096, 4_096).expect("system");
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(all));
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(0), "nothing new, nothing sent");
    // a mound of 9 x 7 cells across the seam between two bands
    for (z, x) in (28..35).flat_map(|z| (30..39).map(move |x| (z, x))) {
        hf.heights[z * 64 + x] += 0.08;
    }
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(9 * 7 * 4));
    // a pit in the far corner
    hf.heights[64 * 64 - 1] -= 0.05;
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(4));
    sys.emit(&queue, &shower(2_000));
    for s in 0..1_200u32 {
        let mut enc = device.create_command_encoder(&Default::default());
        sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, s as f32 / 120.0);
        queue.submit([enc.finish()]);
    }
    let rested = sys.read_rested(&device, &queue);
    assert_eq!(rested.len(), 2_000);
    let on_mound = |r: &&Rested| (0.0..0.2).contains(&r.pos_radius[0]) && (-0.1..0.05).contains(&r.pos_radius[2]);
    assert!(rested.iter().filter(on_mound).count() > 3, "some land on the mound");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        let gap = y - radius - hf.height_at(x, z);
        assert!(gap.abs() < 0.002, "a crumb rests {gap} m off the ground at ({x}, {z})");
    }
}

#[test]
fn particles_draw_into_a_pass_with_reversed_depth() {
    let Some((device, queue)) = gpu() else { return };
    const N: u32 = 64;
    let target = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let mut sys = IguazuSystem::new(&device, 16, 1).expect("system");
    sys.emit(&queue, &[Particle::new([0.0, 1.0, 0.0], [0.0; 3], 60.0, [0.9, 0.9, 0.9], 0.3)]);
    let mut enc = device.create_command_encoder(&Default::default());
    sys.step(&queue, &mut enc, &IguazuConfig { gravity: [0.0; 3], drag: 0.0, ..IguazuConfig::default() }, 0.0, 0.0);
    queue.submit([enc.finish()]);
    let normal = Camera::look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0], 60f32.to_radians(), 1.0, 0.1, 10.0);
    // the same camera with reversed depth: z' = w - z, so near is 1 and far is 0
    let mut reversed = normal;
    for c in &mut reversed.view_proj {
        c[2] = c[3] - c[2];
    }
    // the middle pixel after drawing with `order` into depth cleared to `clear`
    let centre = |order: DepthOrder, cam: &Camera, clear: f32| -> u8 {
        let look = IguazuRenderer::with_depth(&device, &sys, Look::Lit, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float, order).expect("renderer");
        look.prepare(&queue, cam, &DrawSettings::default());
        let (color, depth) = (target(wgpu::TextureFormat::Rgba8Unorm), target(wgpu::TextureFormat::Depth32Float));
        let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            look.draw_live(&sys, &mut pass);
        }
        let row = N * 4;
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * N), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            color.size(),
        );
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        buf.slice(..).get_mapped_range().expect("mapped")[((N / 2 * N + N / 2) * 4) as usize]
    };
    assert!(centre(DepthOrder::Normal, &normal, 1.0) > 40, "normal depth draws as before");
    assert!(centre(DepthOrder::Reversed, &reversed, 0.0) > 40, "reversed depth draws");
    assert_eq!(centre(DepthOrder::Reversed, &reversed, 1.0), 0, "something nearer hides it");
    assert_eq!(centre(DepthOrder::Normal, &reversed, 0.0), 0, "a normal-depth pipeline sees nothing in a reversed pass (the old mismatch)");
}

// ---- small grains ----

/// A block of clumps `n` on a side, a little out of line.
fn heap(n: i32, spacing: f32) -> Vec<Clump> {
    let mut out = Vec::new();
    for k in 0..n * n * n {
        let p = [k % n, (k / n) % n, k / (n * n)];
        let off = |a: i32| 0.25 * ((k * a) as f32 * 0.618_034).fract() - 0.125;
        out.push(Clump {
            at: [0, 1, 2].map(|i| (p[i] as f32 - (n - 1) as f32 * 0.5 + off(7 + i as i32 * 4)) * spacing),
            spacing,
            velocity: [0.0, -0.1, 0.02],
            wet: 0.5,
            seed: 1000 + k as u32,
            spread: 1.0,
            ..Clump::default()
        });
    }
    out
}

/// Straight down on the origin from 1 m, `half` metres to each side.
fn above(half: f32, pixels: f32) -> GristEye {
    let k = 1.0 / half;
    // x right, z down the picture, w = depth below the eye
    GristEye { view_proj: [[k, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, -k, 0.0, 0.0], [0.0, 0.0, 0.1, 1.0]], at: [0.0, 1.0, 0.0], pixels }
}

type Ground = Vec<([f32; 4], [u32; 4])>;
fn ground_up(dev: &wgpu::Device, queue: &wgpu::Queue, room: u32, clumps: &[Clump], eye: &GristEye, cfg: &GristConfig) -> Ground {
    let mut g = Grist::new(dev, 8192, room).expect("grist");
    assert_eq!(g.put(queue, clumps), clumps.len());
    let mut enc = dev.create_command_encoder(&Default::default());
    g.grind(queue, &mut enc, eye, cfg);
    queue.submit([enc.finish()]);
    let mut v = g.read(dev, queue);
    v.retain(|a| a.0[3] > 0.0); // the empty end of a chunk
    v.sort_by(|a, b| a.0.map(f32::to_bits).cmp(&b.0.map(f32::to_bits)));
    v
}

#[test]
fn small_grains_fill_the_outside_of_a_heap_and_leave_the_inside_whole() {
    let Some((dev, queue)) = gpu() else { return };
    let (heap, cfg) = (heap(12, 0.01), GristConfig { grain: 0.0005, pixels: 0.0, ..Default::default() });
    let g = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &cfg);
    let deep = |p: &[f32; 4]| p[..3].iter().all(|x| x.abs() < 0.035);
    let small = |p: &&([f32; 4], [u32; 4])| p.0[3] < 0.001;
    let (inside, all) = (g.iter().filter(small).filter(|g| deep(&g.0)).count(), g.iter().filter(small).count());
    assert!(all > 100_000, "{all} small grains");
    // the core is a fifth of the heap's room
    assert!(inside * 50 < all, "{inside} of {all} small grains lie where nobody sees them");
    for (p, _) in &g {
        assert!(p[..3].iter().all(|x| x.abs() < 0.06 + 0.008), "a grain at {p:?} left the heap");
    }
}

#[test]
fn small_grains_stay_put_when_the_clumps_change_places_in_the_list() {
    let Some((dev, queue)) = gpu() else { return };
    let (mut heap, eye, cfg) = (heap(6, 0.01), above(0.5, 4000.0), GristConfig::default());
    let a = ground_up(&dev, &queue, 1 << 20, &heap, &eye, &cfg);
    heap.reverse();
    let b = ground_up(&dev, &queue, 1 << 20, &heap, &eye, &cfg);
    assert_eq!(a.len(), b.len());
    // sums run in another order, so the last bits differ: compare by cells of a tenth of a grain
    let far = a.iter().zip(&b).map(|(a, b)| (a.0[0] - b.0[0]).abs()).fold(0.0, f32::max);
    assert!(far < 2e-6, "a grain moved by {far} m");
}

#[test]
fn small_grains_get_fewer_and_larger_far_away_and_when_room_runs_out() {
    let Some((dev, queue)) = gpu() else { return };
    let heap = heap(8, 0.01);
    let cover = |g: &Ground| g.iter().filter(|g| g.0[3] < 0.0024).map(|g| f64::from(g.0[3]).powi(2)).sum::<f64>();
    let cfg = GristConfig::default();
    let near = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &cfg);
    let far = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 500.0), &cfg);
    let tight = ground_up(&dev, &queue, 1 << 15, &heap, &above(0.5, 4000.0), &cfg);
    assert!(far.len() * 3 < near.len(), "{} far, {} near", far.len(), near.len());
    assert!(tight.len() <= 1 << 15 && tight.len() > 1 << 13, "{} where 32768 fit", tight.len());
    for (name, g) in [("far", &far), ("tight", &tight)] {
        let k = cover(g) / cover(&near);
        assert!((0.75..1.25).contains(&k), "{name}: the grains cover {k} of what they did");
    }
}

#[test]
fn small_grains_of_a_fast_stream_draw_out_along_their_way() {
    let Some((dev, queue)) = gpu() else { return };
    let tall = |speed: f32| {
        let one = Clump { spacing: 0.01, velocity: [0.0, -speed, 0.0], seed: 3, spread: 1.0, ..Clump::default() };
        let g = ground_up(&dev, &queue, 1 << 16, &[one], &above(0.5, 4000.0), &GristConfig::default());
        [1, 0].map(|k| g.iter().map(|g| g.0[k].abs()).fold(0.0, f32::max))
    };
    let (slow, fast) = (tall(0.0), tall(3.0));
    assert!(fast[0] > slow[0] * 2.0, "{} m tall at 3 m/s, {} m at rest", fast[0], slow[0]);
    assert!((fast[1] - slow[1]).abs() < 1e-6, "it only grows along its way");
}

#[test]
fn small_grains_out_of_the_picture_are_not_made() {
    let Some((dev, queue)) = gpu() else { return };
    let mut heap = heap(6, 0.01);
    heap.iter_mut().for_each(|c| c.at[0] += 3.0);
    assert!(ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &GristConfig::default()).is_empty());
    assert!(ground_up(&dev, &queue, 1 << 20, &[], &above(0.5, 4000.0), &GristConfig::default()).is_empty());
}

#[test]
fn deterministic_m8_scan_preserves_order_and_attributes_every_frame() {
    let Some((dev, queue)) = gpu() else { return };
    let clumps = heap(8, 0.01);
    let eye = above(0.5, 4000.0);
    let cfg = GristConfig::default();
    let mut g = Grist::new(&dev, 4096, 1 << 18).expect("grist");
    assert_eq!(g.put(&queue, &clumps), clumps.len());
    let run_once = || {
        let mut enc = dev.create_command_encoder(&Default::default());
        g.grind(&queue, &mut enc, &eye, &cfg);
        queue.submit([enc.finish()]);
        g.read(&dev, &queue)
    };
    let a = run_once();
    let b = run_once();
    assert!(!a.is_empty());
    assert_eq!(a.len(), b.len());
    // Exact slot-by-slot deterministic `M8` deal order (allow <= 1e-6 m for `link` warp-order float sum).
    for (i, (ga, gb)) in a.iter().zip(&b).enumerate() {
        for c in 0..4 {
            let diff = (ga.0[c] - gb.0[c]).abs();
            assert!(diff <= 1e-6, "grain {i}[{c}] drifted by {diff}: {:?} vs {:?}", ga.0, gb.0);
        }
        assert_eq!(ga.1[0], gb.1[0], "grain {i} speed drifted");
        assert_eq!(ga.1[1], gb.1[1], "grain {i} oct_vel drifted");
        // `oct_up` may vary by at most 1 LSB from `link` 1-ULP neighbor accumulation.
        let up_a = [ga.1[2] & 0xffff, ga.1[2] >> 16];
        let up_b = [gb.1[2] & 0xffff, gb.1[2] >> 16];
        for (ax, (xa, xb)) in up_a.iter().zip(up_b.iter()).enumerate() {
            let d = (*xa as i16 as i32 - *xb as i16 as i32).abs();
            assert!(d <= 1, "grain {i} oct_up[{ax}] drifted by {d} LSB");
        }
        for byte in 0..4 {
            let ba = ((ga.1[3] >> (byte * 8)) & 0xff) as i32;
            let bb = ((gb.1[3] >> (byte * 8)) & 0xff) as i32;
            assert!((ba - bb).abs() <= 1, "grain {i} packed[3] byte {byte} drifted: {ba} vs {bb}");
        }
    }
}

#[test]
fn fused_inplace_multi_material_crystal_pack_preserves_abi_and_order() {
    let Some((dev, queue)) = gpu() else { return };
    let mut clumps_a = heap(5, 0.02);
    let mut clumps_b = heap(5, 0.02);
    for c in &mut clumps_a {
        c.at[0] -= 0.15;
        c.wet = 0.25;
        *c = (*c).with_material(0);
    }
    for (idx, c) in clumps_b.iter_mut().enumerate() {
        c.at[0] += 0.15;
        c.wet = 0.50;
        c.seed = 5000 + idx as u32;
        *c = (*c).with_material(1);
    }
    let mut all = clumps_a;
    all.extend(clumps_b);
    let styles = [
        GristCrystalStyle::new([0.01, 0.012, 0.016], [0.044, 0.048, 0.06], 0.62, 5, 0.95, 0.92, 0.10, 0x0b51_d1a0),
        GristCrystalStyle::new([0.012, 0.145, 0.16], [0.078, 0.44, 0.415], 0.62, 3, 0.92, 0.95, 0.13, 0x7ea1_c475),
    ];
    let eye = above(0.5, 2500.0);
    let cfg = GristConfig { grain: 0.002, pixels: 0.8, cover: 2.5, most: 256 };
    let mut g = Grist::new(&dev, 1024, 1 << 17).expect("grist");
    assert_eq!(g.put(&queue, &all), all.len());

    let run_packed = || {
        let mut enc = dev.create_command_encoder(&Default::default());
        g.grind_packed_materials(&queue, &mut enc, &eye, &cfg, &styles);
        queue.submit([enc.finish()]);
        g.read(&dev, &queue)
    };
    let out1 = run_packed();
    let out2 = run_packed();
    assert_eq!(out1.len(), out2.len(), "fused crystal grain count must be identical across frames");
    for (i, (a, b)) in out1.iter().zip(&out2).enumerate() {
        for c in 0..4 {
            assert!((a.0[c] - b.0[c]).abs() <= 1e-6, "fused grain {i}[{c}] drifted: {:?} vs {:?}", a.0, b.0);
        }
        // Persistent seed hash no longer depends on `oct_up`, so seed, color, and shape are exact!
        assert_eq!(a.1[1], b.1[1], "fused grain {i} packed color/wet drifted");
        assert_eq!(a.1[2], b.1[2], "fused grain {i} deterministic seed drifted");
        assert_eq!(a.1[3], b.1[3], "fused grain {i} shape_bits drifted");
    }

    let vp = eye.view_proj;
    let mut mat0 = 0usize;
    let mut mat1 = 0usize;
    let mut dead_tail = 0usize;
    for (at_r, packed) in &out1 {
        if at_r[3] == 0.0 {
            let clip_w = vp[0][3] * at_r[0] + vp[1][3] * at_r[1] + vp[2][3] * at_r[2] + vp[3][3];
            assert!(clip_w < -1.0, "dead tail slot must park behind near plane (clip.w={clip_w})");
            dead_tail += 1;
            continue;
        }
        assert!(at_r.iter().all(|v| v.is_finite()) && at_r[3] > 0.0);
        // Decode packed[0] octahedral normal (octahedron L1 = 1.0, L2 in [1/sqrt(3), 1.0]).
        let ex = ((packed[0] & 0xffff) as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
        let ey = (((packed[0] >> 16) & 0xffff) as i16 as f32 / 32767.0).clamp(-1.0, 1.0);
        let ez = 1.0 - ex.abs() - ey.abs();
        let (nx, ny) = if ez < 0.0 {
            ((1.0 - ey.abs()) * ex.signum(), (1.0 - ex.abs()) * ey.signum())
        } else {
            (ex, ey)
        };
        let l1 = nx.abs() + ny.abs() + ez.abs();
        let n_len = (nx * nx + ny * ny + ez * ez).sqrt();
        assert!((l1 - 1.0).abs() < 0.005 && (0.57..=1.01).contains(&n_len), "invalid oct normal l1={l1} l2={n_len}");

        let planes = packed[3] & 0xff;
        let ang = (packed[3] >> 8) & 0xff;
        let glint = (packed[3] >> 16) & 0xff;
        let rough = (packed[3] >> 24) & 0xff;
        let g_ch = (packed[1] >> 8) & 0xff;
        let a_ch = (packed[1] >> 24) & 0xff;
        assert!(planes == 3 || planes == 5, "unexpected cleavage_planes={planes}");
        assert!(ang >= 230 && glint >= 140 && (18..=45).contains(&rough), "shape out of range: ang={ang} glint={glint} rough={rough}");
        if planes == 5 {
            assert!((60..=68).contains(&a_ch), "mat0 wet alpha expected ~64, got {a_ch}");
            mat0 += 1;
        } else {
            assert!((124..=132).contains(&a_ch) && g_ch >= 15, "mat1 teal/wet mismatch: g={g_ch} a={a_ch}");
            mat1 += 1;
        }
    }
    assert!(mat0 > 100 && mat1 > 100, "both materials must emit grains: mat0={mat0}, mat1={mat1}");
    assert!(dead_tail > 0, "expected at least one parked dead tail slot");
}

#[test]
fn material_tag_and_edge_cases_are_ftz_safe_and_sanitized() {
    // All material IDs 0..=7 must be normal IEEE-754 floats (never subnormal/FTZ-flushable).
    for id in 0..8u32 {
        let c = Clump::default().with_material(id);
        assert!(c.pad[0].is_normal() && c.pad[0].is_finite(), "mat {id} tag must be normal float: {}", c.pad[0]);
        assert_eq!(c.material_id(), id);
    }
    assert_eq!(Clump::default().material_id(), 0, "default 0.0 must map to material 0");
    assert_eq!(Clump::default().with_material(8).material_id(), 7, "id >= 8 must clamp to 7, never wrap to 0");
    assert_eq!(Clump::default().with_material(99).material_id(), 7);

    // `GristCrystalStyle::new` must sanitize NaN/Inf and clamp cleavage_planes <= 8.
    let bad = GristCrystalStyle::new([f32::NAN, f32::INFINITY, -1.0], [2.0, f32::NEG_INFINITY, 0.5], f32::NAN, 42, f32::NAN, 5.0, -0.5, 7);
    assert_eq!(bad.shape_bits & 0xff, 8);
    assert!(bad.color_a.iter().chain(&bad.color_b).all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    let Some((dev, queue)) = gpu() else { return };
    assert!(Grist::new(&dev, 65_535 * 64 + 1, 16).is_err(), "over-limit clumps must be refused");

    // Empty count, empty materials slice, >8 materials, raw NaN style, and tight grain room.
    let mut g = Grist::new(&dev, 16, 16).expect("tiny grist");
    let eye = above(0.5, 2500.0);
    let cfg = GristConfig { grain: 0.002, pixels: 0.8, cover: 2.5, most: 64 };
    let mut enc = dev.create_command_encoder(&Default::default());
    g.grind_packed_materials(&queue, &mut enc, &eye, &cfg, &[]);
    queue.submit([enc.finish()]);
    assert!(g.read(&dev, &queue).is_empty(), "count==0 must emit zero grains");

    let mut clump = heap(1, 0.02);
    clump[0].wet = f32::NAN;
    clump[0].pad[0] = f32::from_bits(0x3f80_0000 | 9); // raw >7 tag
    assert_eq!(g.put(&queue, &clump), 1);

    let raw_nan_style = GristCrystalStyle {
        color_a: [f32::NAN, f32::INFINITY, 0.5, f32::NAN],
        color_b: [0.2, f32::NEG_INFINITY, 0.8, 0.0],
        shape_bits: 19 | (200 << 8) | (180 << 16) | (40 << 24),
        seed_salt: 123,
        pad: [0; 2],
    };
    let mut nine = vec![raw_nan_style; 9];
    nine[0] = GristCrystalStyle::new([0.5, 0.2, 0.1], [0.9, 0.4, 0.2], 0.5, 4, 0.8, 0.7, 0.2, 1);
    let mut enc = dev.create_command_encoder(&Default::default());
    g.grind_packed_materials(&queue, &mut enc, &eye, &cfg, &nine);
    queue.submit([enc.finish()]);
    let out = g.read(&dev, &queue);
    assert!(out.len() <= 16);
    for (at_r, packed) in &out {
        assert!(at_r.iter().all(|v| v.is_finite()), "NaN/Inf leaked into grain position/radius: {at_r:?}");
        assert!((packed[3] & 0xff) <= 8, "cleavage_planes must clamp <= 8");
    }
    let mut enc = dev.create_command_encoder(&Default::default());
    g.grind_packed_materials(&queue, &mut enc, &eye, &cfg, &[]);
    queue.submit([enc.finish()]);
    let fallback = g.read(&dev, &queue);
    assert!(fallback.len() <= 16 && fallback.iter().all(|(a, _)| a.iter().all(|v| v.is_finite())));
}
