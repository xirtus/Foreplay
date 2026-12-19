//! uw3-int: the whole island in one frame host (terrain + props + floaters +
//! jet ski + shoal + gulls + spray + snow + caustics + water query), small
//! target on lavapipe. Every wgpu validation error panics.
use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
use foreplay_ultrawater::app::island::IslandScene;

#[test]
fn island_views_render() {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (192, 108);
    let t0 = std::time::Instant::now();
    let mut frame = Frame::new(&device, &queue, Quality::desktop(), wgpu::TextureFormat::Rgba8Unorm, w, h, IslandScene::build);
    eprintln!("setup {:.1} s", t0.elapsed().as_secs_f64());
    assert_eq!(frame.scenes.len(), 1);
    // A coast view with floaters and a pilot, an underwater one, an inland one.
    for (view, frames) in [("Jet ski chase", 8), ("Beach walk", 4), ("Underwater", 4), ("River", 3)] {
        let px = capture_view(&mut frame, view, frames).expect(view);
        let n = (w * h) as usize;
        let mean = px.chunks_exact(4).map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 765.0).sum::<f64>() / n as f64;
        let distinct = {
            let mut v: Vec<[u8; 3]> = px.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect();
            v.sort();
            v.dedup();
            v.len()
        };
        eprintln!("{view}: mean {mean:.3}, {distinct} colours, cam water {:.2}", frame.cam_water);
        assert!(mean > 0.08 && mean < 0.95, "{view}: not black or blown out");
        assert!(distinct > 500, "{view}: a scene, not a flat fill");
        if view == "Jet ski chase" {
            // Capture drained the GPU. Consume the completed water query
            // without advancing the ride or relying on latency during capture.
            frame.step_world(0.0);
            assert!(frame.pilot_body().is_some(), "the chase view rides a JetPilot");
            assert!(frame.query.result_count > 0, "the water query read back");
            assert!(frame.cam_water.abs() < 4.0 && frame.cam_water != 0.0, "camera water height from the query");
        }
    }
}
