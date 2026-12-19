//! uw4-beyond: the Ultra tier. Desktop stays the faithful port (no Ultra
//! knob leaks into it); Ultra renders whole frames on lavapipe; the
//! supersample resolve averages in linear light; whitecaps calibrate.
use foreplay_ultrawater::app::benchmark::profile_view;
use foreplay_ultrawater::app::frame::{read_rgba8, Frame, Quality};
use foreplay_ultrawater::ultra::supersample::Supersample;
use foreplay_ultrawater::ultra::Ultra;
use foreplay_ultrawater::ultra::whitecaps::PERIOD;

mod common;

#[test]
fn desktop_has_no_ultra_knobs() {
    let d = Quality::desktop();
    assert_eq!(d.ultra, None);
    assert_eq!((d.msaa, d.reflections, d.reflection_scale, d.resolution), (4, true, 0.5, 1.0));
    assert_eq!(Quality::mobile().ultra, None);
    assert_eq!(Quality::speed().ultra, None);
    let u = Quality::ultra();
    assert_eq!(u.ultra, Some(Ultra::standard()));
    assert_eq!(Quality { reflection_scale: 0.5, ultra: None, ..u }, d, "ultra = desktop + Ultra knobs");
}

#[test]
fn supersample_resolve_is_gamma_correct() {
    let Some((device, queue)) = common::gpu() else { return };
    let (w, h) = (8, 4);
    let ss = Supersample::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, w, h, 2);
    // 1-pixel checkerboard of black and white: linear mean 0.5 -> sRGB 188.
    let mut px = vec![0u8; (w * 2 * h * 2 * 4) as usize];
    for y in 0..h * 2 {
        for x in 0..w * 2 {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            px[((y * w * 2 + x) * 4) as usize..][..4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    queue.write_texture(
        ss.target().as_image_copy(),
        &px,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 2 * 4), rows_per_image: None },
        wgpu::Extent3d { width: w * 2, height: h * 2, depth_or_array_layers: 1 },
    );
    let out = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    ss.resolve(&mut enc, &out.create_view(&Default::default()));
    queue.submit([enc.finish()]);
    let got = read_rgba8(&device, &queue, &out);
    for p in got.chunks_exact(4) {
        assert!((p[0] as i32 - 188).abs() <= 1, "{p:?}");
    }
}

#[test]
fn ultra_open_ocean_frame_renders() {
    let Some((device, queue)) = common::gpu() else { return };
    let (w, h) = (320, 180);
    let mut frame = Frame::new(&device, &queue, Quality::ultra(), wgpu::TextureFormat::Rgba8Unorm, w, h, |_| Vec::new());
    assert_eq!((frame.width, frame.height), (w * 2, h * 2), "renders supersampled");
    assert_eq!(frame.output_size(), (w, h));
    assert_eq!(frame.surface.angular, 768);
    // The first calibration submits its readback at PERIOD. Drain that work
    // before stepping more frames so this gate is independent of queue backlog.
    let (px, _) = profile_view(&mut frame, "Open ocean", PERIOD, 10).unwrap();
    let bias = frame.whitecaps.as_ref().and_then(|w| w.bias).expect("completed whitecap calibration");
    eprintln!("whitecap bias {bias:.3}");
    assert!(bias > 0.1 && bias < 0.6 && frame.surface_params.foam[0] == bias);
    assert_eq!(px.len(), (w * h * 4) as usize);
    let lum = |x: u32, y: u32| {
        let p = &px[((y * w + x) * 4) as usize..][..3];
        (p[0] as f64 + p[1] as f64 + p[2] as f64) / 765.0
    };
    let sky: f64 = (0..w).map(|x| lum(x, 20)).sum::<f64>() / w as f64;
    let rows: Vec<f64> = (h * 3 / 4..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| lum(x, y)).collect();
    let mean = rows.iter().sum::<f64>() / rows.len() as f64;
    let sd = (rows.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / rows.len() as f64).sqrt();
    eprintln!("ultra: sky {sky:.3}, near water mean {mean:.3} sd {sd:.3}");
    assert!(sky > 0.3 && mean > 0.05 && mean < sky && sd > 0.02);
}
