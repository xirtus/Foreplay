use foreplay_ultrawater::app::{
    frame::{Frame, Quality, capture_view},
    island::IslandScene,
    neptune_ocean::NeptuneOceanStatus,
};

#[test]
fn neptune_ocean_composites_with_the_same_triton_camera() {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no adapter available for Triton ocean comparison");
        return;
    };
    eprintln!("Triton ocean comparison: {} {:?}", info.name, info.backend);
    let (width, height) = (256, 144);
    let mut frame = Frame::new(
        &device,
        &queue,
        Quality::speed(),
        wgpu::TextureFormat::Rgba8Unorm,
        width,
        height,
        IslandScene::build,
    );
    assert!(frame.neptune_ocean_status().is_none());
    assert!(frame.enable_neptune_ocean(true).is_err());

    let triton = capture_view(&mut frame, "Pier dive", 3).expect("native Triton");
    let camera = frame.camera.view_proj_reversed_z;
    frame
        .enable_neptune_ocean(false)
        .expect("enable Neptune raster");
    assert_eq!(
        frame.neptune_ocean_status(),
        Some(NeptuneOceanStatus::Raster)
    );
    let neptune = capture_view(&mut frame, "Pier dive", 3).expect("Neptune ocean");
    assert_eq!(
        camera, frame.camera.view_proj_reversed_z,
        "camera must stay matched"
    );
    assert_eq!(triton.len(), (width * height * 4) as usize);
    assert_eq!(neptune.len(), triton.len());
    let allocations = frame
        .neptune_ocean_allocations()
        .expect("Neptune allocations");
    assert!(allocations.solver_bytes > 0 && allocations.renderer_bytes > 0);
    assert_eq!(allocations.depth_bytes, (width * height * 8) as usize);
    eprintln!("Neptune sized resources: {allocations:?}");
    let changed = triton
        .chunks_exact(4)
        .zip(neptune.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 8))
        .count();
    assert!(
        changed > (width * height / 40) as usize,
        "only {changed} changed pixels"
    );
    assert!(
        neptune
            .chunks_exact(4)
            .filter(|p| p[..3].iter().any(|&v| v > 16))
            .count()
            > (width * height / 2) as usize
    );
}
