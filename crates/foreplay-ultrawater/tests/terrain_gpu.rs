//! Headless render of the ported island terrain (`TerrainSystem`) on lavapipe:
//! the real shore map, sky, baked materials and sun shadow map; placeholder
//! caustics; plain sky-colour background. Two cameras: beach level looking at
//! the pier, and the 'Aerial' view of `main.js`.
use foreplay_ultrawater::engine::samplers::Samplers;
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::scene::floater_shadow::ShadowMaps;
use foreplay_ultrawater::scene::sky::{self, SkyParams, SkySystem};
use foreplay_ultrawater::scene::terrain::{TerrainInputs, TerrainSystem};
use foreplay_ultrawater::water::bake_textures::bake_water_textures;
use foreplay_ultrawater::water::camera_math::{CameraState, Mat4};
use foreplay_ultrawater::water::ocean_sim::{OceanParams, CASCADE_LENGTHS};
use foreplay_ultrawater::water::shore_map::bake_island_shore_map;
use foreplay_ultrawater::water::water_shared::{new_slab, pack_shared_uniforms, GridParams, Impact, SharedInputs, SprayParams, SurfaceParams, UnderwaterParams, WATER_SHARED_BYTES};

const W: u32 = 960;
const H: u32 = 540;
const MSAA: u32 = 4;
const CLEAR: [f64; 3] = [0.55, 0.75, 1.1];

fn target(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// 1x1 rgba16float zero texture: stands in for the caustics maps (another system).
fn placeholder(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("caustics-placeholder"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &[0u8; 8],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    t.create_view(&Default::default())
}

struct Shot {
    name: &'static str,
    eye: [f64; 3],
    target: [f64; 3],
    /// `sceneSun` of `main.js`: elevation, azimuth, cloud coverage.
    sun: [f32; 3],
    min_coverage: f64,
}

#[test]
fn terrain_beach_and_aerial_views() {
    let Ok((device, queue, info)) = headless::device() else { eprintln!("no GPU adapter, skipping"); return };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));

    let mut mips = MipGenerator::new(&device, &queue);
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-water-shared"), size: WATER_SHARED_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let sky_samplers = sky::Samplers::new(&device);
    let mut sky = SkySystem::new(&device, &queue, &mut mips, &shared, &sky_samplers, MSAA, false);
    let tex = bake_water_textures(&device, &queue, &mut mips, 512);
    let mut shadows = ShadowMaps::new(&device, &queue, 2048, 256);
    let samplers = Samplers::new(&device);
    let caustics = placeholder(&device, &queue);
    let mut shore = bake_island_shore_map(&device, &queue);
    let t0 = std::time::Instant::now();
    let mut terrain = TerrainSystem::new(&device, &queue, TerrainInputs {
        shared_buf: &shared,
        shore: &mut shore,
        sky_cube: &sky.cube,
        sky_irr_cube: &sky.irr_cube,
        sky_pref_cube: &sky.pref_cube,
        caustics_near: &caustics,
        caustics_deep: &caustics,
        sun_depth: &shadows.sun_depth_view,
        float_depth: &shadows.float_depth_view,
        sun_cam_buf: &shadows.sun_cam_buf,
        float_cam_buf: &shadows.float_cam_buf,
        samplers: &samplers,
        msaa: MSAA,
        sand: &tex.sand,
        strata: &tex.strata,
        shingle: &tex.shingle,
        build: foreplay_ultrawater::build::Build::Src,
        sand_array: None, // uw5-rocks
    });
    eprintln!("TerrainSystem::new {:.2}s", t0.elapsed().as_secs_f32());
    assert!(shore.rock_field.is_some(), "the terrain should publish the rock boundary field");
    // Ground under the pier landing is dry land; far offshore is deep sea.
    assert!(terrain.height_at(-24.0, 130.9) > 0.0 && terrain.height_at(0.0, 600.0) < -5.0);

    let color_ms = target(&device, "hdr-ms", wgpu::TextureFormat::Rgba16Float, MSAA, wgpu::TextureUsages::empty()).create_view(&Default::default());
    let resolve_tex = target(&device, "hdr", wgpu::TextureFormat::Rgba16Float, 1, wgpu::TextureUsages::COPY_SRC);
    let resolve = resolve_tex.create_view(&Default::default());
    let depth = target(&device, "depth", wgpu::TextureFormat::Depth32Float, MSAA, wgpu::TextureUsages::empty()).create_view(&Default::default());

    let shots = [
        // Beach level on the strand west of the pier, looking out along it.
        Shot { name: "beach-pier", eye: [-10.0, 2.0, 127.0], target: [14.0, 1.5, 150.0], sun: [49.0, 107.0, 0.26], min_coverage: 0.3 },
        // selectView('Aerial') at 16:9: scale = 1.
        Shot { name: "aerial", eye: [284.0, 370.0, 630.0], target: [0.0, 6.0, 85.0], sun: [30.0, 205.0, 0.38], min_coverage: 0.05 },
    ];
    let dir = std::path::Path::new("/mnt/project-files/ultra-water/round2/");
    let can_save = std::fs::create_dir_all(dir).is_ok();
    for shot in &shots {
        sky.params = SkyParams { elevation: shot.sun[0], azimuth: shot.sun[1], cloud_coverage: shot.sun[2], ..SkyParams::default() };
        sky.update(None);
        let cam = CameraState::look_at(shot.eye, shot.target, CameraState::FOV_Y, W as f64 / H as f64, CameraState::NEAR, CameraState::FAR);
        let zero: Mat4 = [0.0; 16];
        let sp = SurfaceParams::default();
        let ocean = OceanParams::default();
        let inputs = SharedInputs {
            cam: &cam,
            width: W as f32,
            height: H as f32,
            elapsed: 1.0,
            sun_dir: sky.sun_dir,
            sun_color: sky.sun_color,
            sky_max_lod: sky.max_lod,
            sun_shadow_matrix: ShadowMaps::sun_matrix_for(sky.sun_dir, false),
            float_shadow_matrix: zero,
            sun_bias: shadows.sun_bias,
            float_bias: 0.0,
            refl_matrix: zero,
            reflection_active: false,
            ocean_lengths: CASCADE_LENGTHS,
            wind_speed: ocean.wind_speed,
            swell_direction_deg: ocean.swell_direction,
            surface: &sp,
            grid: GridParams { grid_scale: 1.0, cell_step: 1.0 },
            shore_extent: shore.extent() as f32,
            caustic_strength: terrain.caustic_strength as f32,
            lagoon_or_inland: false,
            inland: false,
            spray: SprayParams::default(),
            underwater: UnderwaterParams::default(),
            full_submerged_depth: 0.0,
            frame_mod64: 0.0,
            near_surface: false,
            impacts: [None::<Impact>; 8],
            impact_time: 0.0,
        };
        let mut slab = new_slab();
        pack_shared_uniforms(&mut slab, &inputs);
        queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));

        let vp: [f32; 16] = cam.view_proj_reversed_z;
        let mut enc = device.create_command_encoder(&Default::default());
        shadows.encode_sun_shadow(&mut enc, sky.sun_dir, |pass, _| terrain.draw_static_shadow(pass), false);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain-main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_ms,
                    depth_slice: None,
                    resolve_target: Some(&resolve),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: CLEAR[0], g: CLEAR[1], b: CLEAR[2], a: 1.0 }), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                ..Default::default()
            });
            terrain.draw_main(&device, &mut pass, MSAA, Some(&vp), H as f64, Some(shot.eye), None);
        }
        queue.submit([enc.finish()]);

        let (w, h, px) = headless::read_rgba16f(&device, &queue, &resolve_tex, 0, 0);
        assert_eq!((w, h), (W, H));
        assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())), "{}: NaN/inf in the HDR target", shot.name);
        let clear = CLEAR.map(|c| c as f32);
        let covered = px.iter().filter(|p| (0..3).any(|k| (p[k] - clear[k]).abs() > 0.01)).count() as f64 / px.len() as f64;
        let lum = |p: &[f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let mean = px.iter().filter(|p| (0..3).any(|k| (p[k] - clear[k]).abs() > 0.01)).map(lum).sum::<f32>() / (covered * px.len() as f64).max(1.0) as f32;
        eprintln!("{}: terrain covers {:.1}% of the frame, mean luminance {mean:.3}", shot.name, covered * 100.0);
        assert!(covered > shot.min_coverage, "{}: too little terrain on screen", shot.name);
        assert!(mean > 0.01, "{}: terrain is black", shot.name);

        if can_save {
            let srgb = |c: f32| {
                let c = (c / (1.0 + c)).clamp(0.0, 1.0);
                let s = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
                (s * 255.0 + 0.5) as u8
            };
            let img = image::RgbImage::from_fn(W, H, |x, y| {
                let p = px[(y * W + x) as usize];
                image::Rgb([srgb(p[0]), srgb(p[1]), srgb(p[2])])
            });
            let path = dir.join(format!("uw2-terrain-{}.png", shot.name));
            match img.save(&path) {
                Ok(()) => eprintln!("saved {}", path.display()),
                Err(e) => eprintln!("could not save {}: {e}", path.display()),
            }
        }
    }
}
