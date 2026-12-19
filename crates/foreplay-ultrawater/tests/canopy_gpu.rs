//! uw5-canopy: the live rainforest canopy on lavapipe (live `TERRAIN_WGSL`,
//! crown / spray / grove-transition pipelines with alpha to coverage, grove
//! bands). Needs the photo material package (`tools/live/materials.mjs`);
//! without it the terrain falls back to src and the test only checks that
//! the frame renders. Every wgpu validation error panics. Own test binary:
//! `build::current()` is process-wide.
use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
use foreplay_ultrawater::app::island::IslandScene;
use foreplay_ultrawater::build::{Build, PhotoMaterials};
use foreplay_ultrawater::scene::terrain::CoastCpu;

#[test]
fn live_canopy_renders() {
    // CPU: the live coast plants the cloud forest, coastal trees and litter.
    let cpu = CoastCpu::build_for(1.0, Build::Live);
    let forest = cpu.groves.scrub.iter().filter(|p| p.forest).count();
    let trees = cpu.groves.scrub.iter().filter(|p| p.canopy).count();
    let upland = cpu.groves.scrub.iter().filter(|p| p.upland).count();
    eprintln!("forest {forest}, coastal trees {trees}, upland brush {upland}, palms {}", cpu.groves.palms.len());
    assert!(forest > 1000 && trees > 50 && upland > 500);
    assert!(cpu.scenery.groups.iter().any(|g| g.leaf_range && g.close.is_some()), "forest clumps carry close leaves");
    assert!(cpu.scenery.groups.iter().any(|g| g.single), "leaf litter clump");
    assert!(cpu.grove_contact.is_some());

    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    let photo = PhotoMaterials::load().is_some();
    eprintln!("adapter {}, photo materials: {photo}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (256, 144);
    let quality = Quality { build: Build::Live, ..Quality::desktop() };
    let mut frame = Frame::new(&device, &queue, quality, wgpu::TextureFormat::Rgba8Unorm, w, h, IslandScene::build);
    for view in ["Beach walk", "Aerial"] {
        let px = capture_view(&mut frame, view, 3).expect(view);
        let n = (w * h) as usize;
        let mean = px.chunks_exact(4).map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 765.0).sum::<f64>() / n as f64;
        // Foliage: green dominant, darker than the sand and sky.
        let leafy = px.chunks_exact(4).filter(|p| p[1] > p[0] && p[1] >= p[2] && p[1] < 150).count() as f64 / n as f64;
        eprintln!("{view}: mean {mean:.3}, foliage {:.1}%", 100.0 * leafy);
        assert!(mean > 0.08 && mean < 0.95, "{view}: not black or blown out");
        if photo {
            assert!(leafy > 0.02, "{view}: no visible foliage");
        }
    }
}
