//! PostFX (+ the underwater sub-passes it drives) on a synthetic HDR frame.
#![allow(clippy::excessive_precision, clippy::approx_constant, clippy::needless_range_loop)]
mod common;
use common::*;
use foreplay_ultrawater::engine::post_fx::{agx_ultra_water, srgb_encode, PostFx};
use foreplay_ultrawater::engine::samplers::Samplers;
use foreplay_ultrawater::scene::floater_shadow::ShadowMaps;
use foreplay_ultrawater::water::underwater_pass::{ShoreViews, UnderwaterPass};

/// `agxUltraWater(c, 1.12, 1.3)` evaluated in node from the upstream WGSL text
/// (`tools/rec/agx.mjs`, f32 rounding after every op).
#[allow(clippy::excessive_precision)]
const AGX_NODE: [([f32; 3], [f32; 3]); 9] = [
    ([0.00, 0.00, 0.00], [0.00000000, 0.00000000, 0.00000000]),
    ([0.18, 0.18, 0.18], [0.178367496, 0.178319693, 0.178323805]),
    ([1.00, 1.00, 1.00], [0.554037929, 0.553943813, 0.553921103]),
    ([4.00, 4.00, 4.00], [0.845682144, 0.845576644, 0.845503449]),
    ([16.00, 16.00, 16.00], [0.994629860, 0.994509041, 0.994414330]),
    ([1.00, 0.20, 0.05], [0.724148095, 0.204352155, 0.0664942563]),
    ([0.02, 0.30, 0.90], [0.0310154520, 0.322151840, 0.688419342]),
    ([0.50, 0.25, 0.10], [0.437239766, 0.225043491, 0.0916431844]),
    ([100.00, 80.00, 60.00], [0.996603787, 0.996504068, 0.996404350]),
];

#[test]
fn agx_matches_upstream_wgsl_evaluated_in_node() {
    for (c, want) in AGX_NODE {
        let got = agx_ultra_water(c, 1.12, 1.3);
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 2e-6, "agx({c:?})[{k}] = {} vs node {}", got[k], want[k]);
        }
    }
}

#[test]
fn exposure_uniforms_match_js() {
    // tools/rec/post.mjs frame 1 (snap) of the default params.
    let p = Default::default();
    let e = PostFx::exposure_uniforms(&p, 1, true, 1.0 / 60.0);
    let want = [0.7548776662466927f32, 0.5698402909980532, 1.0, 1.0, (0.18f64 / 20.0).log2() as f32, (0.18f64 / 0.05).log2() as f32, 0.0, 0.0];
    assert_eq!(e, want);
    let e = PostFx::exposure_uniforms(&p, 2, false, 1.0 / 60.0);
    assert!((e[2] - (1.0 - (-2.5f64 / 60.0).exp()) as f32).abs() < 1e-9);
}

const W: u32 = 256;
const H: u32 = 144;

/// Log-luminance gradient 2^-6 .. 2^6 left to right, tinted, plus one hot spot (bloom).
fn hdr_pixel(x: u32, y: u32) -> [f32; 4] {
    let u = (x as f32 + 0.5) / W as f32;
    let v = (y as f32 + 0.5) / H as f32;
    let l = (2.0f32).powf(-6.0 + 12.0 * u);
    let (dx, dy) = (x as f32 - 200.0, y as f32 - 40.0);
    let hot = if dx * dx + dy * dy < 16.0 { 60.0 } else { 0.0 };
    [l * (0.6 + 0.4 * v) + hot, l + hot, l * (1.4 - 0.4 * v) + hot, 1.0]
}

struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    post: PostFx,
    under: UnderwaterPass,
    hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    disp_view: wgpu::TextureView,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
}

fn rig(device: wgpu::Device, queue: wgpu::Queue) -> Rig {
    use wgpu::TextureFormat::Rgba16Float;
    use wgpu::TextureUsages as U;
    let samplers = Samplers::new(&device);
    let shared = device.create_buffer(&wgpu::BufferDescriptor { label: Some("water-shared"), size: 2128, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let sky = texture(&device, "sky-cube", 1, 1, 6, Rgba16Float, U::TEXTURE_BINDING | U::COPY_DST);
    for f in 0..6 {
        upload_rgba16f(&queue, &sky, 1, 1, f, &[[0.5, 0.7, 1.0, 1.0]]);
    }
    let sky_view = sky.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() });
    let small = |l: &str, layers: u32| texture(&device, l, 4, 4, layers, Rgba16Float, U::TEXTURE_BINDING);
    let arr = |t: wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let v = |t: wgpu::Texture| t.create_view(&Default::default());
    let shore = [v(small("shore", 1)), v(small("travel", 1)), v(small("surf", 1)), arr(small("rock", 2))];
    let (cn, cd) = (v(small("c-near", 1)), v(small("c-deep", 1)));
    let shadows = ShadowMaps::new(&device, &queue, 64, 32);
    let mut under = UnderwaterPass::new(
        &device,
        &shared,
        ShoreViews { texture: &shore[0], travel: &shore[1], surf: &shore[2], rock_field: &shore[3] },
        &cn,
        &cd,
        &shadows.sun_depth_view,
        &shadows.float_depth_view,
        &samplers,
    );
    let disp_view = arr(small("disp", 3));
    let fmt = wgpu::TextureFormat::Rgba8Unorm;
    let mut post = PostFx::new(&device, &queue, &shared, &sky_view, &samplers, fmt);
    post.set_size(W, H);
    under.set_size(W, H);

    let hdr = texture(&device, "hdr", W, H, 1, Rgba16Float, U::TEXTURE_BINDING | U::COPY_DST | U::COPY_SRC);
    let px: Vec<[f32; 4]> = (0..H).flat_map(|y| (0..W).map(move |x| hdr_pixel(x, y))).collect();
    upload_rgba16f(&queue, &hdr, W, H, 0, &px);
    let depth = texture(&device, "depth", W, H, 1, wgpu::TextureFormat::Depth32Float, U::TEXTURE_BINDING | U::RENDER_ATTACHMENT);
    let depth_view = depth.create_view(&Default::default());
    {
        let mut enc = device.create_command_encoder(&Default::default());
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear-depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        queue.submit([enc.finish()]);
    }
    let target = texture(&device, "swap", W, H, 1, fmt, U::RENDER_ATTACHMENT | U::COPY_SRC);
    let target_view = target.create_view(&Default::default());
    let hdr_view = hdr.create_view(&Default::default());
    Rig { device, queue, post, under, hdr, hdr_view, depth_view, disp_view, target, target_view }
}

impl Rig {
    fn frame(&mut self, near_surface: bool) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.post.encode_compute(&mut enc, &self.hdr_view, &self.depth_view, 1.0 / 60.0, near_surface, false, &mut self.under, &self.disp_view);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.post.draw_composite(&mut pass);
        }
        self.queue.submit([enc.finish()]);
    }
}

/// What `fs_post` writes for one pixel with exposure `e`, no bloom, no droplets (before dither).
fn expected(x: u32, y: u32, e: f32) -> [f32; 3] {
    let hdr = hdr_pixel(x, y).map(|v| foreplay_ultrawater::gpu::headless::f16_to_f32(f32_to_f16(v)));
    let c = agx_ultra_water([hdr[0] * e, hdr[1] * e, hdr[2] * e], 1.12, 1.3);
    let u = [(x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32];
    let d = [(u[0] - 0.5) * 1.41421356, (u[1] - 0.5) * 1.41421356];
    let vig = 1.0 - 0.08 * (d[0] * d[0] + d[1] * d[1]);
    c.map(|v| srgb_encode(v * vig))
}

#[test]
fn post_fx_composites_a_synthetic_hdr_frame() {
    let Some((device, queue)) = gpu() else { return };
    let mut r = rig(device, queue);

    // 1. Exposure fixed at 1, no bloom: the composite is AgX + vignette + sRGB + dither.
    r.post.params.auto_exposure = false;
    r.post.params.bloom_strength = 0.0;
    r.frame(false);
    let direct = read_rgba8(&r.device, &r.queue, &r.target);
    save_png("post-direct.png", W, H, &direct);
    let mut worst = 0.0f32;
    for y in (0..H).step_by(7) {
        for x in (0..W).step_by(5) {
            let want = expected(x, y, 1.0);
            for k in 0..3 {
                let got = direct[((y * W + x) * 4 + k as u32) as usize] as f32 / 255.0;
                worst = worst.max((got - want[k]).abs() * 255.0);
            }
        }
    }
    eprintln!("direct composite: worst |gpu - cpu| = {worst:.2}/255 (dither is +-1)");
    assert!(worst <= 2.01, "composite differs from CPU AgX by {worst}/255");

    // 2. Auto exposure (snap on the first metered frame) + bloom, 12 frames.
    r.post.params.auto_exposure = true;
    r.post.params.bloom_strength = 0.05;
    for _ in 0..12 {
        r.frame(false);
    }
    let exp = read_f32(&r.device, &r.queue, &r.post.exp_state_buf);
    let cur = exp[0];
    // The meter averages log2 luminance over 128x128 jittered taps; the
    // gradient's mean log2 is ~0 and the hot spot adds a little.
    let blocks_mean = exp[4..260].iter().sum::<f32>() / 256.0;
    eprintln!("auto exposure: current log2 lum {cur:.4}, block mean {blocks_mean:.4}");
    assert!(cur.is_finite() && blocks_mean.is_finite());
    assert!((blocks_mean - 0.0).abs() < 0.35, "metered mean log2 luminance {blocks_mean} far from ~0");
    assert!((cur - blocks_mean).abs() < 0.05, "EMA {cur} should sit on the metered mean {blocks_mean} after a snap");
    let (bw, bh, bloom) = foreplay_ultrawater::gpu::headless::read_rgba16f(&r.device, &r.queue, &r.post.bloom_up[0], 0, 0);
    assert_eq!((bw, bh), (W / 2, H / 2));
    assert!(bloom.iter().all(|p| p.iter().all(|v| v.is_finite())), "bloom has NaN/inf");
    let near_spot = bloom[(20 * bw + 100) as usize][1];
    let far_away = bloom[(60 * bw + 10) as usize][1];
    eprintln!("bloom near hot spot {near_spot:.4}, far corner {far_away:.5}");
    assert!(near_spot > 10.0 * far_away.max(1e-4), "bloom should glow around the hot spot");
    let auto = read_rgba8(&r.device, &r.queue, &r.target);
    save_png("post-auto-bloom.png", W, H, &auto);
    // Exposure 0.18 * 2^-cur within [0.05, 20]; one more frame with bloom off
    // so the pixel is AgX of the exposed HDR value alone.
    r.post.params.bloom_strength = 0.0;
    r.frame(false);
    let cur = read_f32(&r.device, &r.queue, &r.post.exp_state_buf)[0];
    let e = (0.18 * (-cur).exp2()).clamp(0.05, 20.0);
    let auto = read_rgba8(&r.device, &r.queue, &r.target);
    let mut worst = 0.0f32;
    for (x, y) in [(40, 120), (128, 72), (230, 10), (5, 5)] {
        let want = expected(x, y, e);
        for k in 0..3 {
            let got = auto[((y * W + x) * 4 + k as u32) as usize] as f32 / 255.0;
            worst = worst.max((got - want[k]).abs() * 255.0);
        }
    }
    eprintln!("auto-exposed composite (exposure {e:.3}): worst {worst:.2}/255");
    assert!(worst <= 2.01, "auto-exposed composite off by {worst}/255");

    // 3. Near the surface: lens + shafts + apply run; with the shared water
    //    uniforms zeroed (underFlags.z = 0) cs_uw_apply is the pass-through copy.
    r.frame(true);
    let (_, _, work) = foreplay_ultrawater::gpu::headless::read_rgba16f(&r.device, &r.queue, r.post.hdr_work.as_ref().unwrap(), 0, 0);
    let (_, _, src) = foreplay_ultrawater::gpu::headless::read_rgba16f(&r.device, &r.queue, &r.hdr, 0, 0);
    for (a, b) in work.iter().zip(&src) {
        assert_eq!(&a[..3], &b[..3], "pass-through copy changed the image");
    }
    assert_eq!(r.under.frame_mod64, 1);
    let near = read_rgba8(&r.device, &r.queue, &r.target);
    assert!(near.chunks_exact(4).any(|p| p[0] > 0), "near-surface composite is black");
}

#[test]
fn post_fx_odd_size_uses_the_untiled_prefilter() {
    let Some((device, queue)) = gpu() else { return };
    let mut r = rig(device, queue);
    r.post.set_size(W - 1, H - 1);
    r.frame(false);
    let (bw, bh, bloom) = foreplay_ultrawater::gpu::headless::read_rgba16f(&r.device, &r.queue, &r.post.bloom_up[0], 0, 0);
    assert_eq!((bw, bh), ((W - 1) / 2, (H - 1) / 2));
    assert!(bloom.iter().all(|p| p.iter().all(|v| v.is_finite())));
    assert!(bloom.iter().any(|p| p[1] > 1.0));
}
