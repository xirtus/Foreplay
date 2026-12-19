//! Headless check of the ported sky (runs on lavapipe in the cloud):
//! noon and golden-hour bakes, the staged tour bake, and the background pass.
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::engine::samplers::Samplers;
use foreplay_ultrawater::scene::sky::{SkyParams, SkySystem, CUBE_SIZE};

/// `faceDir` of the bake shaders.
fn face_dir(u: f32, v: f32, face: u32) -> [f32; 3] {
    let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
    let d = match face {
        0 => [1.0, -y, -x],
        1 => [-1.0, -y, x],
        2 => [x, 1.0, y],
        3 => [x, -1.0, -y],
        4 => [x, -y, 1.0],
        _ => [-x, -y, -1.0],
    };
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    d.map(|c| c / l)
}

fn lum(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

struct Faces {
    size: u32,
    px: Vec<Vec<[f32; 4]>>,
}

fn read_faces(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, mip: u32) -> Faces {
    let mut px = Vec::new();
    let mut size = 0;
    for face in 0..6 {
        let (w, _, p) = headless::read_rgba16f(device, queue, tex, face, mip);
        size = w;
        px.push(p);
    }
    Faces { size, px }
}

impl Faces {
    /// Texels (direction, colour) of every face.
    fn texels(&self) -> impl Iterator<Item = ([f32; 3], [f32; 4])> + '_ {
        let n = self.size;
        (0..6u32).flat_map(move |f| {
            (0..n * n).map(move |i| {
                let (x, y) = (i % n, i / n);
                (face_dir((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32, f), self.px[f as usize][i as usize])
            })
        })
    }

    /// Faces in a 3x2 grid (+X -X +Y / -Y +Z -Z), Reinhard + gamma 2.2.
    fn save_png(&self, path: &str) {
        let n = self.size;
        let mut img = image::RgbImage::new(n * 3, n * 2);
        for f in 0..6u32 {
            let (ox, oy) = ((f % 3) * n, (f / 3) * n);
            for (i, c) in self.px[f as usize].iter().enumerate() {
                let t = |v: f32| (((v / (1.0 + v)).max(0.0)).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
                img.put_pixel(ox + i as u32 % n, oy + i as u32 / n, image::Rgb([t(c[0]), t(c[1]), t(c[2])]));
            }
        }
        match img.save(path) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => eprintln!("could not write {path}: {e}"),
        }
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn wait(device: &wgpu::Device) {
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
}

/// Sky plausibility on a 64² mip: finite, blue zenith, brighter towards the sun.
fn check_sky(name: &str, f: &Faces, sun: [f32; 3]) -> ([f32; 4], [f32; 4]) {
    assert!(f.px.iter().flatten().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "{name}: NaN/inf/negative texel");
    let up = f.texels().max_by(|a, b| a.0[1].total_cmp(&b.0[1])).unwrap().1;
    let near = f.texels().filter(|t| t.0[1] > 0.0).max_by(|a, b| dot(a.0, sun).total_cmp(&dot(b.0, sun))).unwrap().1;
    let far = f.texels().filter(|t| t.0[1] > 0.05).min_by(|a, b| dot(a.0, sun).total_cmp(&dot(b.0, sun))).unwrap().1;
    eprintln!("{name}: zenith {up:?}, towards sun {near:?}, away from sun {far:?}");
    assert!(lum(near) > lum(far), "{name}: sky should be brighter towards the sun");
    (up, near)
}

#[test]
fn sky_bakes_and_is_plausible() {
    let Ok((device, queue, info)) = headless::device() else { eprintln!("no GPU adapter, skipping"); return };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let out = "/mnt/project-files/ultra-water/round1/";
    let can_save = std::fs::create_dir_all(out).is_ok();

    let samplers = Samplers::new(&device);
    let mut mips = MipGenerator::new(&device, &queue);
    // WATER_SHARED_BYTES upstream (owned by the water surface port).
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-water-shared"), size: 2128, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut sky = SkySystem::new(&device, &queue, &mut mips, &shared, &samplers, 4, true);
    assert_eq!(sky.max_lod, 10.0);

    // Noon-ish sun with clouds.
    sky.params = SkyParams { elevation: 70.0, azimuth: 150.0, ..SkyParams::default() };
    let t = std::time::Instant::now();
    sky.update(None);
    wait(&device);
    eprintln!("noon bake {:.1}s, sun_dir {:?} sun_color {:?}", t.elapsed().as_secs_f32(), sky.sun_dir, sky.sun_color);
    let noon = read_faces(&device, &queue, &sky.cube_tex, 4);
    check_sky("noon", &noon, sky.sun_dir);
    // Clear (alpha = sun visibility ~1) high sky away from the sun is blue; clouds are grey-white.
    let clear: Vec<[f32; 4]> = noon.texels().filter(|t| t.0[1] > 0.3 && t.1[3] > 0.97 && dot(t.0, sky.sun_dir) < 0.9).map(|t| t.1).collect();
    let mean = |k: usize| clear.iter().map(|c| c[k]).sum::<f32>() / clear.len() as f32;
    eprintln!("noon clear sky: {} texels, mean rgb {:.3} {:.3} {:.3}", clear.len(), mean(0), mean(1), mean(2));
    assert!(clear.len() > 100 && mean(2) > mean(0) * 1.2, "noon clear sky should be blue");
    if can_save {
        read_faces(&device, &queue, &sky.cube_tex, 2).save_png(&format!("{out}sky-noon.png"));
    }
    let irr = read_faces(&device, &queue, &sky.irr_tex, 0);
    assert!(irr.px.iter().flatten().all(|c| c.iter().all(|v| v.is_finite())), "irradiance NaN");
    let irr_up = irr.texels().max_by(|a, b| a.0[1].total_cmp(&b.0[1])).unwrap().1;
    assert!(irr_up[2] > 0.0 && irr_up[2] > irr_up[0], "noon irradiance from above should be bluish: {irr_up:?}");
    for m in 0..5 {
        let (_, _, p) = headless::read_rgba16f(&device, &queue, &sky.pref_tex, 2, m);
        assert!(p.iter().all(|c| c.iter().all(|v| v.is_finite())) && p.iter().any(|c| c[2] > 0.0), "prefilter mip {m} empty or NaN");
    }

    // Golden hour (the default view): warm low sun.
    sky.params = SkyParams::default();
    sky.update(None);
    wait(&device);
    eprintln!("golden sun_dir {:?} sun_color {:?}", sky.sun_dir, sky.sun_color);
    let golden = read_faces(&device, &queue, &sky.cube_tex, 4);
    let (_, near) = check_sky("golden", &golden, sky.sun_dir);
    assert!(near[0] > near[2], "golden-hour sky near the sun should be warm, got {near:?}");
    assert!(sky.sun_color[0] > sky.sun_color[2] * 5.0);
    if can_save {
        read_faces(&device, &queue, &sky.cube_tex, 2).save_png(&format!("{out}sky-golden.png"));
    }

    // Staged tour bake of the "Jet ski chase" sky, one band per frame, then adopted.
    for _ in 0..CUBE_SIZE / 8 + 2 {
        let mut enc = device.create_command_encoder(&Default::default());
        sky.prepare_tour(&mut enc, 24.0, 116.0, Some(0.32));
        queue.submit([enc.finish()]);
    }
    sky.params = SkyParams { elevation: 24.0, azimuth: 116.0, cloud_coverage: 0.32, ..SkyParams::default() };
    sky.update(None);
    wait(&device);
    assert_eq!(sky.tour_copies, 1, "finished tour bake should be copied, not rebaked");
    let (_, _, tour) = headless::read_rgba16f(&device, &queue, &sky.cube_tex, 2, 0);
    if can_save {
        read_faces(&device, &queue, &sky.cube_tex, 2).save_png(&format!("{out}sky-jetski-tour.png"));
    }
    sky.update(None); // no staged bake now: live bake of the same sky
    wait(&device);
    assert_eq!(sky.tour_copies, 1);
    let (_, _, live) = headless::read_rgba16f(&device, &queue, &sky.cube_tex, 2, 0);
    let diff = tour.iter().zip(&live).map(|(a, b)| (0..4).map(|k| (a[k] - b[k]).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    eprintln!("tour vs live bake, +Y face max diff {diff}");
    assert!(diff == 0.0, "banded tour bake must equal the live bake texel for texel");

    // Background pass: 1x and 4x MSAA pipelines against a reversed-Z depth cleared to 0.
    let mut f = [0.0f32; 532];
    // invProjMat (float 64): ndc (x, y, 0, 1) -> view (0.6x, 0.4y + 0.3, -1, 1), looking a little up.
    f[64] = 0.6;
    f[69] = 0.4;
    f[76] = 0.0;
    f[77] = 0.3;
    f[78] = -1.0;
    f[79] = 1.0;
    // camWorld (float 80): identity.
    for i in 0..4 {
        f[80 + i * 5] = 1.0;
    }
    f[156..159].copy_from_slice(&sky.sun_dir);
    f[160..163].copy_from_slice(&sky.sun_color);
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&f));
    for msaa in [1u32, 4] {
        let tex = |format, label| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: msaa,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | if msaa == 1 { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
            view_formats: &[],
        });
        let color = tex(wgpu::TextureFormat::Rgba16Float, "hdr");
        let depth = tex(wgpu::TextureFormat::Depth32Float, "depth");
        let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky-bg"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            sky.draw_background(&mut pass, msaa);
        }
        queue.submit([enc.finish()]);
        if msaa == 1 {
            let (_, _, px) = headless::read_rgba16f(&device, &queue, &color, 0, 0);
            let c = px[32 * 64 + 32];
            eprintln!("background centre texel {c:?}");
            assert!(c.iter().all(|v| v.is_finite()) && c[2] > 0.0, "background should show sky");
        }
    }
    wait(&device);
}
