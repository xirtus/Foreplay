// SPDX-License-Identifier: MPL-2.0
use crate::{camera, demo_scene, select_cpu, validate_prototypes, ScatterInstance, ScatterLod, ScatterPrototype};

#[test]
fn layouts_match_the_soil_buffers() {
    assert_eq!(std::mem::size_of::<ScatterInstance>(), 64);
    assert_eq!(std::mem::size_of::<crate::ScatterVertex>(), 36);
}

#[test]
fn lod_thresholds_must_fall() {
    let mut p = demo_scene::leaf();
    assert!(validate_prototypes(std::slice::from_ref(&p)).is_ok());
    p.lods[1].min_px = p.lods[0].min_px;
    assert!(validate_prototypes(&[p]).is_err());
    let empty = ScatterPrototype { lods: vec![ScatterLod::default()], ..Default::default() };
    assert!(validate_prototypes(&[empty]).is_err());
}

#[test]
fn near_instances_get_full_detail_far_ones_coarser_behind_ones_none() {
    let protos = demo_scene::prototypes();
    let cam = camera::look_at([0.0, 0.3, 1.0], [0.0, 0.0, 0.0], 50f32.to_radians(), 1280, 720, 0.01, 50.0);
    let at = |x: f32, z: f32| ScatterInstance {
        m: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, z]],
        proto: 2,
        ..Default::default()
    };
    let sel = select_cpu(&protos, &[at(0.0, 0.7), at(0.0, -2.5), at(0.0, -40.0), at(0.0, 5.0)], &cam);
    assert_eq!(sel[0], Some(0), "leaf 0.3 m away is full detail");
    assert!(matches!(sel[1], Some(1) | Some(2)), "leaf 3.5 m away is coarser: {:?}", sel[1]);
    assert_eq!(sel[2], None, "leaf 41 m away is left to the ground shading");
    assert_eq!(sel[3], None, "leaf behind the camera is culled");
}

#[test]
fn gpu_selection_equals_cpu_reference() {
    // Needs any wgpu adapter (lavapipe in CI images that have mesa-vulkan-drivers); skips otherwise.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let protos = demo_scene::prototypes();
    let insts = demo_scene::instances(20_000, 3.0, 3);
    let mut sc = crate::ScatterRenderer::new(
        &device,
        &protos,
        crate::DEFAULT_MATERIAL_WGSL,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
    )
    .expect("renderer");
    sc.set_instances(&device, &insts).expect("instances");
    let cam = camera::look_at([0.3, 0.3, 1.2], [0.0, 0.0, 0.0], 50f32.to_radians(), 640, 360, 0.01, 50.0);
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
    queue.submit([enc.finish()]);
    let gpu = sc.read_lod_counts(&device, &queue);
    let mut cpu: Vec<Vec<u32>> = protos.iter().map(|p| vec![0; p.lods.len()]).collect();
    for (i, s) in select_cpu(&protos, &insts, &cam).iter().enumerate() {
        if let Some(l) = s {
            cpu[insts[i].proto as usize][*l as usize] += 1;
        }
    }
    assert_eq!(gpu, cpu);
    assert!(cpu.iter().flatten().sum::<u32>() > 1000);
}
