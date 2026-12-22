// SPDX-License-Identifier: MPL-2.0
use crate::{
    ScatterInstance, ScatterLod, ScatterPrototype, camera, demo_scene, select_cpu,
    validate_prototypes,
};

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
    let empty = ScatterPrototype {
        lods: vec![ScatterLod::default()],
        ..Default::default()
    };
    assert!(validate_prototypes(&[empty]).is_err());
}

#[test]
fn near_instances_get_full_detail_far_ones_coarser_behind_ones_none() {
    let protos = demo_scene::prototypes();
    let cam = camera::look_at(
        [0.0, 0.3, 1.0],
        [0.0, 0.0, 0.0],
        50f32.to_radians(),
        1280,
        720,
        0.01,
        50.0,
    );
    let at = |x: f32, z: f32| ScatterInstance {
        m: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, z]],
        proto: 2,
        ..Default::default()
    };
    let sel = select_cpu(
        &protos,
        &[at(0.0, 0.7), at(0.0, -2.5), at(0.0, -40.0), at(0.0, 5.0)],
        &cam,
    );
    assert_eq!(sel[0], Some(0), "leaf 0.3 m away is full detail");
    assert!(
        matches!(sel[1], Some(1) | Some(2)),
        "leaf 3.5 m away is coarser: {:?}",
        sel[1]
    );
    assert_eq!(sel[2], None, "leaf 41 m away is left to the ground shading");
    assert_eq!(sel[3], None, "leaf behind the camera is culled");
}

#[test]
fn gpu_selection_equals_cpu_reference() {
    // Needs any wgpu adapter (lavapipe in CI images that have mesa-vulkan-drivers); skips otherwise.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("device");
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
    let cam = camera::look_at(
        [0.3, 0.3, 1.2],
        [0.0, 0.0, 0.0],
        50f32.to_radians(),
        640,
        360,
        0.01,
        50.0,
    );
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

/// Depth view, G-buffer output and the caller's bind group, on whatever adapter there is.
#[test]
fn depth_view_and_gbuffer_draw_what_the_cpu_reference_selects() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("device");
    let extra = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let tint = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&tint, 0, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 1.0]));
    let tint_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &extra,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: tint.as_entire_binding(),
        }],
    });
    let wgsl = "
        @group(3) @binding(0) var<uniform> tint: vec4f;
        struct GBufferOut { @location(0) albedo: vec4f, @location(1) normal: vec4f };
        fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
            return GBufferOut(tint, vec4f(n * 0.5 + 0.5, s.scale));
        }";
    let rgba = wgpu::TextureFormat::Rgba8Unorm;
    let depth = wgpu::TextureFormat::Depth32Float;
    let protos = demo_scene::prototypes();
    let insts = demo_scene::instances(20_000, 3.0, 3);
    let mut sc = crate::ScatterRenderer::with_options(
        &device,
        &protos,
        wgsl,
        &crate::ScatterOptions {
            output: crate::ScatterOutput::GBuffer(&[rgba, rgba]),
            depth_format: depth,
            depth_view_format: depth,
            depth_views: 1,
            extra_layout: Some(&extra),
        },
    )
    .expect("renderer");
    sc.set_instances(&device, &insts).expect("instances");
    let cam = camera::look_at(
        [0.3, 0.3, 1.2],
        [0.0, 0.0, 0.0],
        50f32.to_radians(),
        256,
        144,
        0.01,
        50.0,
    );
    // the sun looks from elsewhere, but judges detail as the main camera does
    let above = camera::look_at(
        [0.5, 4.0, 0.5],
        [0.0, 0.0, 0.0],
        60f32.to_radians(),
        256,
        256,
        0.1,
        50.0,
    );
    let sun = crate::ScatterCamera {
        view_proj: above.view_proj,
        ..cam
    };
    let bias = 1.0f32;

    let target = |w: u32, h: u32, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let (albedo, normal) = (target(256, 144, rgba), target(256, 144, rgba));
    let (zbuf, shadow) = (target(256, 144, depth), target(256, 256, depth));
    let views = [&albedo, &normal, &zbuf, &shadow].map(|t| t.create_view(&Default::default()));
    let clear = |view| {
        Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        })
    };
    let colour = |view| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })
    };
    let read = |label| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 1024 * 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let (colour_out, depth_out) = (read("albedo"), read("shadow"));
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
    sc.encode_cull_view(&queue, &mut enc, 1, &sun, bias);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: clear(&views[3]),
            ..Default::default()
        });
        sc.draw_depth(&mut pass, 1);
    }
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[colour(&views[0]), colour(&views[1])],
            depth_stencil_attachment: clear(&views[2]),
            ..Default::default()
        });
        pass.set_bind_group(3, &tint_bind, &[]);
        sc.draw(&mut pass);
    }
    for (tex, buf) in [(&albedo, &colour_out), (&shadow, &depth_out)] {
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(1024),
                    rows_per_image: None,
                },
            },
            tex.size(),
        );
    }
    queue.submit([enc.finish()]);

    let count = |cam: &crate::ScatterCamera| {
        let mut n: Vec<Vec<u32>> = protos.iter().map(|p| vec![0; p.lods.len()]).collect();
        for (i, s) in select_cpu(&protos, &insts, cam).iter().enumerate() {
            if let Some(l) = s {
                n[insts[i].proto as usize][*l as usize] += 1;
            }
        }
        n
    };
    let biased = crate::ScatterCamera {
        proj_scale: sun.proj_scale * (-bias).exp2(),
        ..sun
    };
    assert_eq!(
        sc.read_view_lod_counts(&device, &queue, 0),
        count(&cam),
        "main view"
    );
    assert_eq!(
        sc.read_view_lod_counts(&device, &queue, 1),
        count(&biased),
        "sun view"
    );
    assert_ne!(
        count(&cam),
        count(&biased),
        "the two views should not agree by accident"
    );
    assert!(sc.read_view_lod_counts(&device, &queue, 2).is_empty());

    let words = |buf: &wgpu::Buffer| -> Vec<u32> {
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec()
    };
    let red = words(&colour_out)
        .iter()
        .filter(|&&p| p == 0xff00_00ff)
        .count();
    assert!(
        red > 2_000,
        "the caller's bind group colours the pieces: {red} pixels"
    );
    let cast = words(&depth_out)
        .iter()
        .filter(|&&d| f32::from_bits(d) < 1.0)
        .count();
    assert!(
        cast > 2_000,
        "the depth view holds the pieces: {cast} texels"
    );
}
