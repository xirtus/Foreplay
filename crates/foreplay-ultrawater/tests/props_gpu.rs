//! Headless GPU smoke tests for the shoal (`createShoal`) and gull
//! (`createGulls`) pipelines: build on lavapipe, draw into an rgba16float +
//! depth32float target at 1x and 4x MSAA, check fish/birds reach the target.
//! Any wgpu validation error panics. PNG previews go to `UW_PREVIEW_DIR`
//! (default /mnt/project-files/ultra-water/round2/ when it exists).
use foreplay_ultrawater::engine::{frustum::extract_frustum_planes_rz, mat4, samplers::Samplers};
use foreplay_ultrawater::gpu::headless;
use foreplay_ultrawater::scene::{gulls, shoal};
use foreplay_ultrawater::water::water_shared::WATER_SHARED_BYTES;
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

fn preview_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("UW_PREVIEW_DIR") {
        return Some(PathBuf::from(d));
    }
    let d = PathBuf::from("/mnt/project-files/ultra-water/round2/");
    d.is_dir().then_some(d)
}

fn tex(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Small constant-colour texture (2D or cube) sampled by the pipelines.
fn solid(device: &wgpu::Device, queue: &wgpu::Queue, layers: u32, rgba: [u8; 4]) -> wgpu::Texture {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-props-solid"),
        size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let data: Vec<u8> = (0..16 * layers).flat_map(|_| rgba).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
        wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: layers },
    );
    t
}

fn camera(eye: [f64; 3], target: [f64; 3]) -> [f32; 16] {
    let proj = mat4::perspective_reversed_z(0.9, W as f64 / H as f64, 0.1, 2000.0);
    mat4::multiply(&proj, &mat4::look_at(eye, target, [0.0, 1.0, 0.0]))
}

/// `WaterShared` with the fields the shoal and gull shaders read.
fn shared_bytes(view_proj: &[f32; 16], eye: [f64; 3], time: f64) -> Vec<f32> {
    let mut s = vec![0.0f32; WATER_SHARED_BYTES / 4];
    s[..16].copy_from_slice(view_proj);
    s[144..148].copy_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, time as f32]);
    s[152..156].copy_from_slice(&[W as f32, H as f32, 0.1, 2000.0]);
    let sun = [0.35f32, 0.8, 0.45];
    let l = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
    s[156..160].copy_from_slice(&[sun[0] / l, sun[1] / l, sun[2] / l, 0.0]);
    s[160..164].copy_from_slice(&[3.0, 2.8, 2.5, 0.0]);
    s[180..184].copy_from_slice(&[0.45, 0.09, 0.06, 0.0]);
    s[184..188].copy_from_slice(&[0.02, 0.09, 0.1, 1.0]);
    s[188..192].copy_from_slice(&[0.9, 0.95, 1.0, 1.0]);
    s
}

struct Target {
    color: wgpu::Texture,
    msaa: Option<wgpu::Texture>,
    depth: wgpu::Texture,
}

fn target(device: &wgpu::Device, samples: u32) -> Target {
    let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
    Target {
        color: tex(device, "uw-props-color", wgpu::TextureFormat::Rgba16Float, 1, attach | wgpu::TextureUsages::COPY_SRC),
        msaa: (samples > 1).then(|| tex(device, "uw-props-msaa", wgpu::TextureFormat::Rgba16Float, samples, attach)),
        depth: tex(device, "uw-props-depth", wgpu::TextureFormat::Depth32Float, samples, attach),
    }
}

fn pass<'a>(enc: &'a mut wgpu::CommandEncoder, t: &Target, views: &'a [wgpu::TextureView; 3]) -> wgpu::RenderPass<'a> {
    let (color, msaa, depth) = (&views[0], &views[1], &views[2]);
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("uw-props"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: if t.msaa.is_some() { msaa } else { color },
            depth_slice: None,
            resolve_target: t.msaa.is_some().then_some(color),
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn views(t: &Target) -> [wgpu::TextureView; 3] {
    let msaa = t.msaa.as_ref().unwrap_or(&t.color);
    [t.color.create_view(&Default::default()), msaa.create_view(&Default::default()), t.depth.create_view(&Default::default())]
}

/// Count lit pixels and optionally save a tonemapped PNG.
fn finish(device: &wgpu::Device, queue: &wgpu::Queue, t: &Target, name: &str) -> usize {
    let (w, h, px) = headless::read_rgba16f(device, queue, &t.color, 0, 0);
    let mut lit = 0;
    let mut rgba = Vec::with_capacity(px.len() * 4);
    for p in &px {
        assert!(p.iter().all(|c| c.is_finite()), "non-finite pixel in {name}");
        if p[0] + p[1] + p[2] > 1e-4 {
            lit += 1;
        }
        for c in &p[..3] {
            let v = c.max(0.0);
            rgba.push(((v / (1.0 + v)).powf(1.0 / 2.2) * 255.0).round() as u8);
        }
        rgba.push(255);
    }
    if let Some(d) = preview_dir() {
        let p = d.join(name);
        image::RgbaImage::from_raw(w, h, rgba).unwrap().save(&p).unwrap();
        eprintln!("wrote {}", p.display());
    }
    lit
}

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let Ok((device, queue, info)) = headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return None;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    Some((device, queue))
}

#[test]
fn shoal_draws_on_the_gpu() {
    let Some((device, queue)) = gpu() else { return };
    let school = &shoal::SCHOOLS[0];
    let centre = [school.x, school.y, school.z];
    let eye = [school.x + 3.0, school.y + 0.9, school.z + 3.6];
    let time = 3.7;
    let vp = camera(eye, centre);
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-shared"), size: WATER_SHARED_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&shared_bytes(&vp, eye, time)));
    let samplers = Samplers::new(&device);
    let near = solid(&device, &queue, 1, [180, 200, 210, 255]);
    let deep = solid(&device, &queue, 1, [90, 110, 120, 255]);
    let (nv, dv) = (near.create_view(&Default::default()), deep.create_view(&Default::default()));
    let mut fish = shoal::Shoal::new(&device, &queue, &shared, 1, &nv, &dv, &samplers);
    fish.pipeline(&device, 4);
    for samples in [1, 4] {
        let t = target(&device, samples);
        let v = views(&t);
        let mut enc = device.create_command_encoder(&Default::default());
        let drawn = {
            let mut p = pass(&mut enc, &t, &v);
            fish.draw(&queue, &mut p, &vp, eye, samples, time)
        };
        queue.submit([enc.finish()]);
        let lit = finish(&device, &queue, &t, &format!("uw2-props-shoal-x{samples}.png"));
        eprintln!("shoal x{samples}: {drawn} fish, {lit} lit pixels");
        assert!(drawn >= shoal::COUNT as u32, "school 0 should be drawn");
        assert!(lit > 50, "fish should cover pixels ({lit})");
    }
    // Far away: culled by VIEW_RANGE, nothing drawn.
    let t = target(&device, 1);
    let v = views(&t);
    let mut enc = device.create_command_encoder(&Default::default());
    let far = [school.x + 500.0, 30.0, school.z];
    let n = {
        let mut p = pass(&mut enc, &t, &v);
        fish.draw(&queue, &mut p, &camera(far, centre), far, 1, time)
    };
    queue.submit([enc.finish()]);
    assert_eq!(n, 0);
}

#[test]
fn gulls_draw_on_the_gpu() {
    let Some((device, queue)) = gpu() else { return };
    let time = 77.7;
    let mut flights = vec![0.0f32; gulls::INSTANCE_FLOATS * gulls::GULL_COUNT];
    gulls::write_gulls(time, &mut flights);
    let bird = [flights[0] as f64, flights[1] as f64, flights[2] as f64];
    let eye = [bird[0] - 3.0, bird[1] + 0.8, bird[2] - 3.5];
    let vp = camera(eye, bird);
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-shared"), size: WATER_SHARED_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&shared_bytes(&vp, eye, time)));
    let samplers = Samplers::new(&device);
    let sky = solid(&device, &queue, 6, [150, 190, 235, 255]);
    let irr = solid(&device, &queue, 6, [120, 150, 190, 255]);
    let cube = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() });
    let mut birds = gulls::Gulls::new(&device, &queue, &shared, &cube(&sky), &cube(&irr), &samplers);
    birds.sample(time);
    let planes = extract_frustum_planes_rz(&vp);
    for samples in [1, 4] {
        assert!(birds.select(false, &planes, false), "bird 0 is in view");
        let t = target(&device, samples);
        let v = views(&t);
        let mut enc = device.create_command_encoder(&Default::default());
        let drawn = {
            let mut p = pass(&mut enc, &t, &v);
            birds.draw(false, &queue, &mut p, &vp, eye, time, samples)
        };
        queue.submit([enc.finish()]);
        let lit = finish(&device, &queue, &t, &format!("uw2-props-gulls-x{samples}.png"));
        eprintln!("gulls x{samples}: {drawn} birds, {lit} lit pixels");
        assert!(drawn >= 1);
        assert!(lit > 50, "gull should cover pixels ({lit})");
    }
    // Prewarm selects every bird regardless of the frustum; mirror camera too.
    assert!(birds.select(true, &planes, true));
    assert_eq!(birds.mirror.visible(), gulls::GULL_COUNT);
}
