//! uw4-live: the whole island built as the live demo (`Build::Live`: reef
//! fish + squid, reef garden, photo sky, live ocean surface and WGSL) on
//! lavapipe. Every wgpu validation error panics. Its own test binary:
//! `build::current()` is process-wide.
use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
use foreplay_ultrawater::app::island::IslandScene;
use foreplay_ultrawater::build::{Build, PhotoMaterials};

#[test]
fn live_island_views_render() {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    if PhotoMaterials::load().is_none() {
        // Without the package the live build still runs (src sky, src surface).
        eprintln!("no photo materials at {} (tools/live/materials.mjs): photo-dependent parts fall back", PhotoMaterials::path().display());
    }
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (192, 108);
    let quality = Quality { build: Build::Live, ..Quality::desktop() };
    let mut frame = Frame::new(&device, &queue, quality, wgpu::TextureFormat::Rgba8Unorm, w, h, IslandScene::build);
    // uw5-rocks: Beach walk (live terrain shader, contact strip) and Waterfall (live crags).
    for (view, frames) in [("Underwater", 4), ("Breakers", 3), ("Open ocean", 3), ("Beach walk", 2), ("Waterfall", 2)] {
        let px = capture_view(&mut frame, view, frames).expect(view);
        let n = (w * h) as usize;
        let mean = px.chunks_exact(4).map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 765.0).sum::<f64>() / n as f64;
        eprintln!("{view}: mean {mean:.3}");
        assert!(mean > 0.08 && mean < 0.95, "{view}: not black or blown out");
    }
}
