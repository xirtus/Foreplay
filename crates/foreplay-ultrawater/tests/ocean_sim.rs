//! Headless check of the ported FFT ocean (runs on lavapipe in the cloud).
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::water::ocean_sim::{OceanParams, OceanSim, DISP_LAYERS};

#[test]
fn ocean_sim_runs_and_waves_are_plausible() {
    let Ok((device, queue, info)) = headless::device() else { eprintln!("no GPU adapter, skipping"); return };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let mut mips = MipGenerator::new(&device, &queue);
    let mut sim = OceanSim::new(&device, &queue, &mut mips, OceanParams::default());
    for _ in 0..30 {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            sim.encode(&mut cp, 1.0 / 60.0);
        }
        queue.submit([enc.finish()]);
    }
    // Height standard deviation per layer read from the live demo's own GPU
    // textures (gelatin.dev, Apple GPU, 2026-12-19): 3.289 / 0.396 / 0.053 m.
    let oracle = [3.289f64, 0.396, 0.053];
    for layer in 0..DISP_LAYERS {
        let (w, h, px) = headless::read_rgba16f(&device, &queue, sim.current_disp_texture(), layer, 0);
        assert_eq!((w, h), (256, 256));
        let n = px.len() as f64;
        let mean = px.iter().map(|p| p[1] as f64).sum::<f64>() / n;
        let var = px.iter().map(|p| (p[1] as f64 - mean).powi(2)).sum::<f64>() / n;
        let turb_min = px.iter().map(|p| p[3]).fold(f32::MAX, f32::min);
        assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())), "layer {layer} has NaN/inf");
        eprintln!("layer {layer}: height std {:.3} m, mean {:.4}, turbulence min {:.3}", var.sqrt(), mean, turb_min);
        let rel = (var.sqrt() - oracle[layer as usize]).abs() / oracle[layer as usize];
        assert!(rel < 0.1, "layer {layer} height std {:.3} vs oracle {} ({:.0}% off)", var.sqrt(), oracle[layer as usize], rel * 100.0);
        assert!(turb_min > 0.0 && turb_min < 1.0, "turbulence (foam memory) should dip below 1");
    }
    let (_, _, top) = headless::read_rgba16f(&device, &queue, sim.current_disp_texture(), 0, 8);
    assert!(top[0][1].abs() < 0.05, "mip 8 mean height should be ~0, got {}", top[0][1]);
}
