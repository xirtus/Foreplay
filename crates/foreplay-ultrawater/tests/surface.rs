//! Headless render of the ported ocean surface from the "Open ocean" view
//! (runs on lavapipe in the cloud). Systems other workers port (shore map,
//! sky, foam, shadows, reflection, opaque scene) are open-ocean placeholders.
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::engine::mat4::{CameraState, Mat4};
use foreplay_ultrawater::water::ocean_sim::{OceanParams, OceanSim, CASCADE_LENGTHS};
use foreplay_ultrawater::engine::samplers::Samplers;
use foreplay_ultrawater::water::ocean_surface::{OceanSurface, SurfaceTextures};
use foreplay_ultrawater::water::water_shared::{new_slab, pack_shared_uniforms, Impact, JetWake, SharedInputs, SprayParams, SurfaceParams, UnderwaterParams, WATER_SHARED_BYTES};

const W: u32 = 1280;
const H: u32 = 720;

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((man + 0x1000) >> 13) as u16
}

fn texture(device: &wgpu::Device, label: &str, size: (u32, u32, u32), mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: size.2 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// A texture of `layers` layers filled with one half-float texel value.
fn filled_f16(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, layers: u32, texel: &[f32], dim: wgpu::TextureViewDimension) -> wgpu::TextureView {
    let format = if texel.len() == 1 { wgpu::TextureFormat::R16Float } else { wgpu::TextureFormat::Rgba16Float };
    let t = texture(device, label, (1, 1, layers), 1, format, wgpu::TextureUsages::empty());
    let px: Vec<u16> = texel.iter().map(|&v| f32_to_f16(v)).collect();
    let data: Vec<u16> = (0..layers).flat_map(|_| px.clone()).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(px.len() as u32 * 2), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
    );
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(dim), ..Default::default() })
}

/// Blue-gradient sky cube (32² with 6 mips): pale at the horizon, deeper overhead.
fn sky_cube(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::TextureView, f32) {
    let size = 32u32;
    let mips = 6;
    let t = texture(device, "sky-cube", (size, size, 6), mips, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::empty());
    for mip in 0..mips {
        let s = size >> mip;
        for face in 0..6u32 {
            let mut data = Vec::with_capacity((s * s * 4) as usize);
            for y in 0..s {
                for x in 0..s {
                    let u = (x as f32 + 0.5) / s as f32 * 2.0 - 1.0;
                    let v = (y as f32 + 0.5) / s as f32 * 2.0 - 1.0;
                    // WebGPU cube face orientation (+X, -X, +Y, -Y, +Z, -Z).
                    let d = match face {
                        0 => [1.0, -v, -u],
                        1 => [-1.0, -v, u],
                        2 => [u, 1.0, v],
                        3 => [u, -1.0, -v],
                        4 => [u, -v, 1.0],
                        _ => [-u, -v, -1.0],
                    };
                    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let up = (d[1] / l).max(0.0).powf(0.5);
                    let horizon = [1.05, 1.25, 1.45];
                    let zenith = [0.18, 0.42, 1.1];
                    for c in 0..3 {
                        data.push(f32_to_f16(horizon[c] + (zenith[c] - horizon[c]) * up));
                    }
                    data.push(f32_to_f16(1.0));
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: face }, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s * 8), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    }
    (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() }), (mips - 1) as f32)
}

#[test]
fn ocean_surface_open_ocean_view() {
    let Ok((device, queue, info)) = headless::device() else { eprintln!("no GPU adapter, skipping"); return };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));

    let mut mips = MipGenerator::new(&device, &queue);
    let mut sim = OceanSim::new(&device, &queue, &mut mips, OceanParams::default());
    let frames = 30;
    for _ in 0..frames {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            sim.encode(&mut cp, 1.0 / 60.0);
        }
        queue.submit([enc.finish()]);
    }

    // Open-ocean placeholders. shoreSample() returns (-60, 1e4, 0, 0) outside
    // the shore map (shoreMap.js / SHORE_FUNCS_WGSL): deep water, no coast.
    use wgpu::TextureViewDimension as D;
    let shore = filled_f16(&device, &queue, "shore", 1, &[-60.0, 1e4, 0.0, 0.0], D::D2);
    let travel = filled_f16(&device, &queue, "travel", 1, &[0.0; 4], D::D2);
    let surf = filled_f16(&device, &queue, "surf", 1, &[6.0], D::D2);
    let history = filled_f16(&device, &queue, "history", 2, &[0.0; 4], D::D2Array);
    // sampleRockField's "no rock" value: (0, 0, 64, 0).
    let rock = filled_f16(&device, &queue, "rock-field", 4, &[0.0, 0.0, 64.0, 0.0], D::D2Array);
    let foam = filled_f16(&device, &queue, "foam", 1, &[0.5; 4], D::D2);
    let refl = filled_f16(&device, &queue, "refl", 1, &[0.0; 4], D::D2);
    let (sky, sky_max_lod) = sky_cube(&device, &queue);
    let depth_usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let sun_shadow = texture(&device, "sun-shadow", (1, 1, 1), 1, wgpu::TextureFormat::Depth32Float, depth_usage).create_view(&Default::default());
    let float_shadow = texture(&device, "float-shadow", (1, 1, 1), 1, wgpu::TextureFormat::Depth32Float, depth_usage).create_view(&Default::default());
    // Opaque scene: nothing but sky (reversed-Z depth 0) behind the water.
    let scene_color = texture(&device, "scene-color", (W, H, 1), 1, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
    let scene_depth = texture(&device, "scene-depth", (W, H, 1), 1, wgpu::TextureFormat::Depth32Float, depth_usage).create_view(&Default::default());
    let target_tex = texture(&device, "hdr", (W, H, 1), 1, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let target = target_tex.create_view(&Default::default());
    let depth = texture(&device, "depth", (W, H, 1), 1, wgpu::TextureFormat::Depth32Float, depth_usage).create_view(&Default::default());

    let samplers = Samplers::new(&device);
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-water-shared"), size: WATER_SHARED_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let textures = SurfaceTextures {
        shore_texture: &shore,
        shore_travel: &travel,
        shore_surf: &surf,
        shore_history: &history,
        shore_rock_field: &rock,
        sky_cube: &sky,
        foam: &foam,
        sun_shadow_depth: &sun_shadow,
        float_shadow_depth: &float_shadow,
    };
    let mut surface = OceanSurface::new(&device, &queue, &shared, &sim, textures, &samplers);

    // selectView('Open ocean'): sun elevation 14, azimuth 205; bearing = pi/2 - azimuth + 0.5.
    let b = std::f64::consts::FRAC_PI_2 - 205f64.to_radians() + 0.5;
    let eye = [b.cos() * 1500.0, 9.0, b.sin() * 1500.0];
    let target_pt = [b.cos() * 2400.0, 0.0, b.sin() * 2400.0 + 600.0];
    let cam = CameraState::look_at(eye, target_pt, CameraState::FOV_Y, W as f64 / H as f64, CameraState::NEAR, CameraState::FAR);
    // 'clear' water preset (main.js WATER_PRESETS).
    let sp = SurfaceParams { absorption: [0.29, 0.079, 0.051], scatter_color: [0.002, 0.031, 0.046], foam_tint: [0.64, 0.75, 0.80], ..Default::default() };
    let grid = surface.get_grid_params(eye[1] as f32);
    surface.cam_side = sp.cam_side;
    let zero: Mat4 = [0.0; 16];
    let impacts: [Option<Impact>; 8] = [None; 8];
    let inputs = SharedInputs {
        cam: &cam,
        width: W as f32,
        height: H as f32,
        elapsed: frames as f64 / 60.0,
        // sky.js _writeSun for (14, 205), sunIntensity 9 (computed with node from atmosphere.js).
        sun_dir: [-0.410_064_7, 0.241_921_9, -0.879_386_6],
        sun_color: [6.687_747, 4.839_547, 2.853_108],
        sky_max_lod,
        // A zero shadow matrix puts every point outside the map: fully lit.
        sun_shadow_matrix: zero,
        float_shadow_matrix: zero,
        sun_bias: 0.05 / (5000.0 - 10.0),
        float_bias: 0.0,
        refl_matrix: zero,
        reflection_active: false,
        ocean_lengths: CASCADE_LENGTHS,
        wind_speed: sim.params.wind_speed,
        swell_direction_deg: sim.params.swell_direction,
        surface: &sp,
        grid,
        shore_extent: 1800.0,
        caustic_strength: 1.0,
        lagoon_or_inland: false,
        inland: false,
        spray: SprayParams::default(),
        underwater: UnderwaterParams::default(),
        full_submerged_depth: 0.0,
        frame_mod64: 0.0,
        near_surface: false,
        impacts,
        impact_time: 0.0,
    };
    let mut slab = new_slab();
    pack_shared_uniforms(&mut slab, &inputs);
    let wake = JetWake::new();
    wake.pack(&mut slab);
    surface.no_wake = !wake.active;
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let clear_sky = wgpu::Color { r: 0.6, g: 0.8, b: 1.2, a: 1.0 };
        let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque-scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &scene_color, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_sky), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &scene_depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ocean"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_sky), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        let drawn = surface.draw(&mut pass, sim.parity(), &scene_color, &scene_depth, &refl, Some(cam.forward), cam.fov_y, cam.aspect);
        eprintln!("indices drawn: {drawn}");
    }
    queue.submit([enc.finish()]);

    let (w, h, px) = headless::read_rgba16f(&device, &queue, &target_tex, 0, 0);
    assert_eq!((w, h), (W, H));
    assert!(px.iter().all(|p| p[..3].iter().all(|v| v.is_finite())), "NaN/inf in the HDR target");
    // Simple tonemap (exposure 1, Reinhard, sRGB) for the snapshot.
    let srgb = |c: f32| {
        let c = (c / (1.0 + c)).clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    let img = image::RgbImage::from_fn(W, H, |x, y| {
        let p = px[(y * W + x) as usize];
        image::Rgb([srgb(p[0]), srgb(p[1]), srgb(p[2])])
    });
    let dir = std::path::Path::new("/mnt/project-files/ultra-water/round1/");
    if std::fs::create_dir_all(dir).is_ok() {
        let path = dir.join("surface-open-ocean.png");
        match img.save(&path) {
            Ok(()) => eprintln!("saved {}", path.display()),
            Err(e) => eprintln!("could not save {}: {e}", path.display()),
        }
    }
    // Lower half is water (fragment alpha 2.0 tags the top of the surface), upper rows are sky.
    let water = px[((H - 10) * W + W / 2) as usize];
    let sky_px = px[(5 * W + W / 2) as usize];
    eprintln!("water {water:?}, sky {sky_px:?}");
    assert_eq!(water[3], 2.0, "bottom centre should be ocean surface");
    assert_eq!(sky_px[3], 1.0, "top centre should be sky");
    let lum = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let water_rows: Vec<f32> = (H * 3 / 4..H).flat_map(|y| (0..W).map(move |x| (y, x))).map(|(y, x)| lum(px[(y * W + x) as usize])).collect();
    // The sun (elevation 14 deg) is ahead of the camera, so the glitter path
    // has very bright outliers: judge the body of the water by percentiles.
    let mut sorted = water_rows.clone();
    sorted.sort_by(f32::total_cmp);
    let pct = |q: f32| sorted[((sorted.len() - 1) as f32 * q) as usize];
    let (p10, p50, p90) = (pct(0.1), pct(0.5), pct(0.9));
    eprintln!("near water luminance p10 {p10:.4}, median {p50:.4}, p90 {p90:.4}");
    assert!(p50 > 0.005 && p50 < lum(sky_px), "water should be darker than the sky and not black");
    assert!(p90 - p10 > 0.01, "the near water should show waves, not a flat colour");

}
