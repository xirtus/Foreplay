// SPDX-License-Identifier: MPL-2.0
use crate::{camera, demo_scene, select_cpu, validate_prototypes, ScatterInstance, ScatterLod, ScatterPrototype};

/// The forest's meshes, grown once for all tests: the rocks take a while.
fn prototypes() -> Vec<ScatterPrototype> {
    static GROWN: std::sync::OnceLock<Vec<ScatterPrototype>> = std::sync::OnceLock::new();
    GROWN.get_or_init(demo_scene::prototypes).clone()
}

#[test]
fn buffer_layouts_are_fixed() {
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
    let protos = prototypes();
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
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let protos = prototypes();
    let insts = demo_scene::forest(&protos, 20_000, 3).instances;
    let mut sc = crate::ScatterRenderer::new(
        &device,
        &protos,
        crate::DEFAULT_MATERIAL_WGSL,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
    )
    .expect("renderer");
    sc.set_instances(&device, &insts).expect("instances");
    let cam = camera::look_at([0.3, 0.5, 2.2], [0.0, 0.1, 0.0], 50f32.to_radians(), 640, 360, 0.01, 50.0);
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

#[test]
fn no_plant_grows_through_a_rock() {
    use demo_scene::id;
    let protos = prototypes();
    let forest = demo_scene::forest(&protos, 60_000, 7);
    // Every triangle of every boulder near the middle, as the picture shows it at full detail.
    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    for b in forest.instances.iter().filter(|i| (id::BOULDER..id::BOULDER + 3).contains(&i.proto)) {
        let l = &protos[b.proto as usize].lods[0];
        let w = |i: u32| {
            let p = l.vertices[i as usize].pos;
            [0, 1, 2].map(|k| b.m[k][0] * p[0] + b.m[k][1] * p[1] + b.m[k][2] * p[2] + b.m[k][3])
        };
        tris.extend(l.indices.chunks_exact(3).map(|t| [w(t[0]), w(t[1]), w(t[2])]));
    }
    let mut cells = std::collections::HashMap::<(i32, i32), Vec<usize>>::new();
    let cell = |v: f32| (v / 0.05).floor() as i32;
    for (k, t) in tris.iter().enumerate() {
        let lo = |a: usize| t[0][a].min(t[1][a]).min(t[2][a]);
        let hi = |a: usize| t[0][a].max(t[1][a]).max(t[2][a]);
        for x in cell(lo(0))..=cell(hi(0)) {
            for z in cell(lo(2))..=cell(hi(2)) {
                cells.entry((x, z)).or_default().push(k);
            }
        }
    }
    // Does a rock lie above this ground point?
    let covered = |x: f32, z: f32, y: f32| {
        cells.get(&(cell(x), cell(z))).is_some_and(|c| {
            c.iter().any(|&k| {
                let [a, b, c] = tris[k];
                let e = |p: [f32; 3], q: [f32; 3]| (q[0] - p[0]) * (z - p[2]) - (q[2] - p[2]) * (x - p[0]);
                let (u, v, w) = (e(a, b), e(b, c), e(c, a));
                let inside = (u >= 0.0 && v >= 0.0 && w >= 0.0) || (u <= 0.0 && v <= 0.0 && w <= 0.0);
                inside && a[1].max(b[1]).max(c[1]) > y
            })
        })
    };
    let (mut checked, mut near) = (0, 0);
    for i in &forest.instances {
        if ![id::FERN, id::FERN + 1, id::SORREL, id::GRASS].contains(&i.proto) {
            continue;
        }
        let (x, y, z) = (i.m[0][3], i.m[1][3], i.m[2][3]);
        checked += 1;
        near += u32::from(forest.footprint.at(x, z) < 0.3);
        assert!(!covered(x, z, y), "plant {} at ({x:.3}, {z:.3}) is under a rock", i.proto);
    }
    assert!(checked > 500 && near > 20, "only {checked} plants, {near} of them near rocks");
}

#[test]
fn sun_shadows_darken_the_ground_under_a_roof() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let quad = |half: f32| ScatterPrototype {
        lods: vec![ScatterLod {
            vertices: [[-half, -half], [half, -half], [-half, half], [half, half]]
                .map(|p| crate::ScatterVertex { pos: [p[0], 0.0, p[1]], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], aux: 1.0 })
                .to_vec(),
            indices: vec![0, 2, 1, 1, 2, 3],
            min_px: 0.0,
        }],
        material: 0,
        two_sided: true,
    };
    // A 4 m floor and, 1 m above its middle, a 1 m roof. The sun is straight up.
    let at = |y: f32, proto: u32| ScatterInstance {
        m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, 0.0]],
        proto,
        ..Default::default()
    };
    let (cf, df) = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
    let mut sc = crate::ScatterRenderer::with_sun_shadows(
        &device,
        &[quad(2.0), quad(0.5)],
        "fn scatter_material(s: ScatterSurface) -> vec4f { return vec4f(0.5, 0.5, 0.5, 1.0); }",
        cf,
        df,
        512,
    )
    .expect("renderer");
    sc.set_instances(&device, &[at(0.0, 0), at(1.0, 1)]).expect("instances");
    // Look from the side, under the roof.
    let cam = camera::look_at([0.0, 0.6, 3.0], [0.0, 0.0, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);
    let light = crate::ScatterLight {
        sun_dir: [0.0, 1.0, 0.0],
        sun_color: [1.0; 3],
        sky_color: [0.2; 3],
        ground_color: [0.2; 3],
        translucency: 0.0,
    };
    let tex = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let (color, depth) = (tex(cf), tex(df));
    let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    let shoot = |shadow: Option<&crate::SunShadow>| {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        match shadow {
            Some(s) => sc.encode_cull_with_sun(&queue, &mut enc, &cam, &light, s),
            None => sc.encode_cull(&queue, &mut enc, &cam, &light),
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            sc.draw(&mut pass);
        }
        enc.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(64) } },
            wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let d = rb.slice(..).get_mapped_range().expect("map").to_vec();
        // The middle of the floor, and a floor point nearer the camera, clear of the roof.
        (d[32 * 256 + 32 * 4], d[52 * 256 + 32 * 4])
    };
    let open = shoot(None);
    let shaded = shoot(Some(&crate::SunShadow { center: [0.0; 3], radius: 2.5, reach: 5.0, softness: 0.02 }));
    assert_eq!(open.0, open.1, "without shadows the floor is one colour");
    assert_eq!(shaded.1, open.1, "open floor stays lit");
    // sun 0.5 + sky 0.1 against sky alone
    assert!((i32::from(open.0) - 153).abs() <= 1 && (i32::from(shaded.0) - 26).abs() <= 1, "{open:?} {shaded:?}");
}

/// Depth view, G-buffer output and the caller's bind group, on whatever adapter there is.
#[test]
fn depth_view_and_gbuffer_draw_what_the_cpu_reference_selects() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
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
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: tint.as_entire_binding() }],
    });
    let wgsl = "
        @group(3) @binding(0) var<uniform> tint: vec4f;
        struct GBufferOut { @location(0) albedo: vec4f, @location(1) normal: vec4f };
        fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
            return GBufferOut(tint, vec4f(n * 0.5 + 0.5, s.scale));
        }";
    let rgba = wgpu::TextureFormat::Rgba8Unorm;
    let depth = wgpu::TextureFormat::Depth32Float;
    let protos = prototypes();
    let insts = demo_scene::forest(&protos, 20_000, 3).instances;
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
    let cam = camera::look_at([0.3, 0.3, 1.2], [0.0, 0.0, 0.0], 50f32.to_radians(), 256, 144, 0.01, 50.0);
    // the sun looks from elsewhere, but judges detail as the main camera does
    let above = camera::look_at([0.5, 4.0, 0.5], [0.0, 0.0, 0.0], 60f32.to_radians(), 256, 256, 0.1, 50.0);
    let sun = crate::ScatterCamera { view_proj: above.view_proj, ..cam };
    let bias = 1.0f32;

    let target = |w: u32, h: u32, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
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
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1024), rows_per_image: None },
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
    let biased = crate::ScatterCamera { proj_scale: sun.proj_scale * (-bias).exp2(), ..sun };
    assert_eq!(sc.read_view_lod_counts(&device, &queue, 0), count(&cam), "main view");
    assert_eq!(sc.read_view_lod_counts(&device, &queue, 1), count(&biased), "sun view");
    assert_ne!(count(&cam), count(&biased), "the two views should not agree by accident");
    assert!(sc.read_view_lod_counts(&device, &queue, 2).is_empty());

    let words = |buf: &wgpu::Buffer| -> Vec<u32> {
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec()
    };
    let red = words(&colour_out).iter().filter(|&&p| p == 0xff00_00ff).count();
    assert!(red > 2_000, "the caller's bind group colours the pieces: {red} pixels");
    let cast = words(&depth_out).iter().filter(|&&d| f32::from_bits(d) < 1.0).count();
    assert!(cast > 2_000, "the depth view holds the pieces: {cast} texels");
}
