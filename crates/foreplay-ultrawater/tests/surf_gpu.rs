//! uw5-surf: the live plunging-breaker curl sheets on lavapipe. Beach walk
//! and Pier dive look over the south cove surf: `cs_curl` must solve breaking
//! stations there, `vs_curl` / `vs_spray_sheet` draw them, and the jet ski's
//! live hull water fit runs in Surf run. Every wgpu validation error panics.
//! Its own test binary: `build::current()` is process-wide.
use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
use foreplay_ultrawater::app::island::IslandScene;
use foreplay_ultrawater::build::{Build, PhotoMaterials};

fn stations(device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame) -> Vec<[f32; 12]> {
    let c = frame.surface.curl.as_ref().expect("live curl");
    let size = c.buffer.size();
    let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&c.buffer, 0, &read, 0, size);
    queue.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data: Vec<f32> = bytemuck::cast_slice(&read.slice(..).get_mapped_range().unwrap()).to_vec();
    data.chunks_exact(12).map(|s| s.try_into().unwrap()).collect()
}

#[test]
fn live_curl_sheets_solve_and_draw() {
    let Ok((device, queue, _)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    if PhotoMaterials::load().is_none() {
        eprintln!("no photo materials (tools/live/materials.mjs): the live surface and curl are not built, skipping");
        return;
    }
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (192, 108);
    let quality = Quality { build: Build::Live, ..Quality::desktop() };
    let mut frame = Frame::new(&device, &queue, quality, wgpu::TextureFormat::Rgba8Unorm, w, h, IslandScene::build);
    for view in ["Beach walk", "Pier dive", "Surf run"] {
        frame.surface.curl.as_mut().unwrap().disabled = true;
        let off = capture_view(&mut frame, view, 4).expect(view);
        frame.surface.curl.as_mut().unwrap().disabled = false;
        let on = capture_view(&mut frame, view, 4).expect(view);
        let changed = off.chunks_exact(4).zip(on.chunks_exact(4)).filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.abs_diff(*y) > 8)).count();
        eprintln!("{view}: the sheets change {:.2}% of pixels", 100.0 * changed as f64 / (w * h) as f64);
        assert!(changed > 0, "{view}: curl sheets invisible");
        let c = frame.surface.curl.as_ref().unwrap();
        assert!(c.active, "{view}: curl inactive");
        let (first, end) = (c.sheet.first, c.sheet.end);
        let st = stations(&device, &queue, &frame);
        let live: Vec<_> = st[first * 384..end * 384].iter().filter(|s| s[3] > 0.07).collect();
        let max_head = live.iter().map(|s| s[3]).fold(0.0f32, f32::max);
        eprintln!("{view}: cycles {first}..{end}, {} folding stations, max head {max_head:.2} m", live.len());
        assert!(!live.is_empty(), "{view}: no plunging stations");
        assert!(live.iter().all(|s| s.iter().all(|v| v.is_finite()) && s[3] <= 1.53));
    }
}
