//! Metal/Vulkan receipt for the native coastline, curl and ride with ray optics.
use std::sync::Arc;

use foreplay_ultrawater::app::{
    frame::{Frame, Quality, capture_view},
    island::IslandScene,
};
use foreplay_ultrawater::build::Build;
use foreplay_ultrawater::gpu::headless::{DeviceOptions, device_with_options};
use foreplay_ultrawater::scene::navigation::NavKey;

fn changed(a: &[u8], b: &[u8], threshold: u8) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > threshold))
        .count()
}

#[test]
fn native_live_coast_with_rt_keeps_curl_and_ride_wake() {
    let (device, queue, adapter) = match device_with_options(DeviceOptions { ray_queries: true }) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("No ray-query GPU for Triton test: {e}");
            return;
        }
    };
    device.on_uncaptured_error(Arc::new(|e| panic!("wgpu: {e}")));
    let (width, height) = (256, 144);
    let quality = Quality {
        build: Build::Live,
        procedural_live_coast: true,
        ..Quality::speed()
    };
    let mut frame = Frame::new(
        &device,
        &queue,
        quality,
        wgpu::TextureFormat::Rgba8Unorm,
        width,
        height,
        IslandScene::build,
    );
    assert!(frame.surface.live && frame.surface.curl.is_some());
    let baseline = capture_view(&mut frame, "Beach walk", 4).unwrap();
    let camera = frame.camera.view_proj_reversed_z;
    let triangles = frame.enable_triton_rt().unwrap();
    assert!(triangles > 0);
    let traced = capture_view(&mut frame, "Beach walk", 4).unwrap();
    assert_eq!(camera, frame.camera.view_proj_reversed_z);
    assert!(frame.surface.curl.as_ref().unwrap().active);
    let ray_pixels = changed(&baseline, &traced, 2);
    assert!(
        ray_pixels > 0,
        "hardware tracing did not alter any coastal pixels"
    );

    frame.surface.curl.as_mut().unwrap().disabled = true;
    let sheet_off = capture_view(&mut frame, "Beach walk", 4).unwrap();
    frame.surface.curl.as_mut().unwrap().disabled = false;
    let sheet_pixels = changed(&traced, &sheet_off, 5);
    assert!(
        sheet_pixels > 0,
        "curl sheets were invisible under ray optics"
    );

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Triton ray ride target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    assert!(frame.select_view("Open ocean", false));
    frame.toggle_ride();
    assert!(frame.riding());
    let start = frame.pilot_body().unwrap().1.pos;
    frame.key_down(NavKey::W, false);
    let view = target.create_view(&Default::default());
    for _ in 0..40 {
        frame.render_frame(1.0 / 60.0, &view);
    }
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let body = frame.pilot_body().unwrap().1;
    assert!((body.pos[0] - start[0]).hypot(body.pos[2] - start[2]) > 1.0);
    assert!(frame.wake.active);
    assert!(!frame.surface.no_wake);
    eprintln!(
        "{} {:?}: {triangles} triangles, {ray_pixels} ray pixels, {sheet_pixels} curl pixels, procedural fallback {}",
        adapter.name,
        adapter.backend,
        frame.uses_procedural_live_coast()
    );
}
