// SPDX-License-Identifier: MPL-2.0
use crate::{
    camera, demo_scene, respond, select_cpu, select_cpu_in, validate_prototypes, Surroundings, Sway, Wind, GroundMap, GroundResponse, ScatterInstance, ScatterLod,
    ScatterPrototype,
};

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

/// 64 x 64 pixels of `sc` on black, 256 bytes a row, after `cull` has recorded the choice.
fn picture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sc: &crate::ScatterRenderer,
    cull: impl FnOnce(&mut wgpu::CommandEncoder),
) -> Vec<u8> {
    let (cf, df) = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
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
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64 * 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    cull(&mut enc);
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
    rb.slice(..).get_mapped_range().expect("map").to_vec()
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
    let shoot = |shadow: Option<&crate::SunShadow>| {
        let d = picture(&device, &queue, &sc, |enc| match shadow {
            Some(s) => sc.encode_cull_with_sun(&queue, enc, &cam, &light, s),
            None => sc.encode_cull(&queue, enc, &cam, &light),
        });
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

/// A pane over the floor tints it; drawn before the floor or not, it hides nothing.
#[test]
fn one_looks_through_a_pane() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let quad = |half: f32, material: u32| ScatterPrototype {
        lods: vec![ScatterLod {
            vertices: [[-half, -half], [half, -half], [-half, half], [half, half]]
                .map(|p| crate::ScatterVertex { pos: [p[0], 0.0, p[1]], normal: [0.0, 1.0, 0.0], ..Default::default() })
                .to_vec(),
            indices: vec![0, 2, 1, 1, 2, 3],
            min_px: 0.0,
        }],
        material,
        two_sided: true,
    };
    let at = |y: f32, proto: u32| ScatterInstance {
        m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, 0.0]],
        proto,
        ..Default::default()
    };
    let wgsl = "
        struct GBufferOut { @location(0) colour: vec4f };
        fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
            if (s.material == 7u) { return GBufferOut(vec4f(0.0, 0.0, 0.2, 0.5)); }
            return GBufferOut(vec4f(1.0, 0.0, 0.0, 1.0));
        }";
    let mut sc = crate::ScatterRenderer::with_options(
        &device,
        &[quad(0.5, 7 | crate::SEE_THROUGH), quad(2.0, 1)],
        wgsl,
        &crate::ScatterOptions {
            output: crate::ScatterOutput::GBuffer(&[wgpu::TextureFormat::Rgba8Unorm]),
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth_view_format: wgpu::TextureFormat::Depth32Float,
            depth_views: 0,
            extra_layout: None,
        },
    )
    .expect("renderer");
    sc.set_instances(&device, &[at(1.0, 0), at(0.0, 1)]).expect("instances");
    let cam = camera::look_at([0.0, 3.0, 0.5], [0.0, 0.0, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);
    let d = picture(&device, &queue, &sc, |enc| sc.encode_cull(&queue, enc, &cam, &crate::ScatterLight::default()));
    let pixel = |x: usize, y: usize| [0, 1, 2].map(|k| i32::from(d[y * 256 + x * 4 + k]));
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1);
    assert!(near(pixel(32, 32), [128, 0, 51]), "through the pane: {:?}", pixel(32, 32));
    assert!(near(pixel(4, 32), [255, 0, 0]), "beside it: {:?}", pixel(4, 32));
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

/// Digs, tramples and heaps, then holds the GPU's choices against `respond` on the CPU.
#[test]
fn plants_and_litter_answer_the_ground_map() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let protos = prototypes();
    let insts = demo_scene::forest(&protos, 60_000, 3).instances;
    let how = demo_scene::responses();
    let formats = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
    let mut sc = crate::ScatterRenderer::new(&device, &protos, crate::DEFAULT_MATERIAL_WGSL, formats.0, formats.1).expect("renderer");
    sc.set_instances(&device, &insts).expect("instances");
    let mut map = GroundMap::new([256, 256], 0.02, [-2.56, -2.56]);
    assert!(sc.set_ground(&device, &queue, &map, &how[1..]).is_err());
    sc.set_ground(&device, &queue, &map, &how).expect("ground");
    let cam = camera::look_at([0.3, 0.9, 2.2], [0.0, 0.1, 0.0], 50f32.to_radians(), 640, 360, 0.01, 50.0);
    let mut count = |map: &GroundMap| {
        let sent = sc.update_ground(&queue, map);
        let mut enc = device.create_command_encoder(&Default::default());
        sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
        queue.submit([enc.finish()]);
        (sent, sc.read_lod_counts(&device, &queue))
    };
    let reference = |map: &GroundMap| {
        let mut cpu: Vec<Vec<u32>> = protos.iter().map(|p| vec![0; p.lods.len()]).collect();
        for (i, s) in select_cpu_in(&protos, &insts, &cam, &Surroundings { ground: Some((map, &how)), sway: None }).iter().enumerate() {
            if let Some(l) = s {
                cpu[insts[i].proto as usize][*l as usize] += 1;
            }
        }
        cpu
    };
    let (sent, untouched) = count(&map);
    assert_eq!((sent, &untouched), (0, &reference(&map)), "an untouched map changes nothing");

    map.update(|k, c| {
        let (x, z) = ((k % 256) as f32 * 0.02 - 2.55, (k / 256) as f32 * 0.02 - 2.55);
        let near = |cx: f32, cz: f32, r: f32| (1.0 - ((x - cx).powi(2) + (z - cz).powi(2)).sqrt() / r).max(0.0);
        let (hole, path, heap) = (near(0.3, 0.6, 0.35), near(-0.5, 0.4, 0.5), near(0.9, 0.1, 0.3));
        c.height = 0.12 * heap - 0.25 * hole - 0.02 * path;
        c.wear = (hole * 3.0 + path * 2.0).min(1.0);
        c.growth = -(hole * 3.0 + path * 0.4).min(1.0);
    });
    let (sent, gpu) = count(&map);
    assert!(sent > 0 && sent < 256 * 256 * 24 / 2, "only the changed tiles: {sent} bytes");
    let standing: Vec<ScatterInstance> = insts.iter().filter_map(|i| respond(i, how[i.proto as usize], &map)).collect();
    let cpu = reference(&map);
    // The map's smooth steps round differently on some GPUs: allow one plant in a thousand.
    let off: u32 = gpu.iter().flatten().zip(cpu.iter().flatten()).map(|(a, b)| a.abs_diff(*b)).sum();
    let all: u32 = cpu.iter().flatten().sum();
    assert!(off * 1000 <= all, "{off} of {all} differ");
    assert!(insts.len() > standing.len() && untouched != gpu);
    // the wind widens what may come into view, on both sides alike
    let sway = demo_scene::sways();
    sc.set_sway(&queue, &sway).expect("sway");
    sc.set_wind(Wind { velocity: [4.0, 1.0], time: 3.0, gusts: 1.0, drift: [12.0, 3.0] });
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
    queue.submit([enc.finish()]);
    let gpu: u32 = sc.read_lod_counts(&device, &queue).iter().flatten().sum();
    let around = Surroundings { ground: Some((&map, &how)), sway: Some(&sway) };
    let cpu = select_cpu_in(&protos, &insts, &cam, &around).iter().flatten().count() as u32;
    assert!(cpu > all && gpu.abs_diff(cpu) * 1000 <= cpu, "{gpu} on the GPU, {cpu} on the CPU, {all} without wind");
    let in_hole = |i: &&ScatterInstance| (i.m[0][3] - 0.3).hypot(i.m[2][3] - 0.6) < 0.2;
    let there = insts.iter().filter(in_hole).count();
    assert!(there >= 20, "only {there} things where the hole is");
    assert_eq!(standing.iter().filter(in_hole).filter(|i| how[i.proto as usize] != GroundResponse::Ignore).count(), 0);
}

/// A fence of 40 upright boards that touch each other nowhere, 2 m wide and 1 m tall.
fn fence() -> ScatterPrototype {
    let boards = 40u32;
    ScatterPrototype {
        lods: vec![ScatterLod {
            vertices: (0..boards)
                .flat_map(|i| [(0.0, 0.0), (0.0, 1.0), (0.049, 0.0), (0.049, 1.0)].map(|(x, y)| [i as f32 * 0.05 - 1.0 + x, y, 0.0]))
                .map(|pos| crate::ScatterVertex { pos, normal: [0.0, 0.0, 1.0], uv: [0.0; 2], aux: 1.0 })
                .collect(),
            indices: (0..boards).flat_map(|i| [0, 2, 1, 1, 2, 3].map(|k| i * 4 + k)).collect(),
            min_px: 0.0,
        }],
        material: 0,
        two_sided: true,
    }
}

#[test]
fn a_trodden_fence_lies_flat_only_where_the_boot_was() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let fence = fence();
    let white = "fn scatter_material(s: ScatterSurface) -> vec4f { return vec4f(1.0); }";
    let formats = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
    let mut sc = crate::ScatterRenderer::new(&device, &[fence], white, formats.0, formats.1).expect("renderer");
    let upright = ScatterInstance { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() };
    sc.set_instances(&device, &[upright]).expect("instances");
    let mut map = GroundMap::new([64, 8], 0.05, [-1.6, -0.2]);
    let cam = camera::look_at([0.0, 0.5, 3.0], [0.0, 0.5, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);
    // Is the fence there at (x, y) metres?
    let mut stands = |map: &GroundMap, how: GroundResponse| {
        sc.set_ground(&device, &queue, map, &[how]).expect("ground");
        let d = picture(&device, &queue, &sc, |enc| sc.encode_cull(&queue, enc, &cam, &crate::ScatterLight::default()));
        move |x: f32, y: f32| {
            let px = |v: f32| (32.0 + v * cam.proj_scale / 3.0) as usize;
            d[px(0.5 - y) * 256 + px(x) * 4] > 0
        }
    };
    let new = stands(&map, GroundResponse::Living);
    assert!(new(-0.5, 0.6) && new(0.5, 0.6) && new(-0.5, 0.05));
    map.update(|k, c| if k % 64 < 32 { c.wear = 1.0 });
    let trodden = stands(&map, GroundResponse::Living);
    let row = |y: f32| (2..18).filter(|i| trodden(*i as f32 * -0.05, y)).count();
    assert_eq!((row(0.6), row(0.3)), (0, 0), "nothing stands on the left");
    assert!(row(0.05) > 4, "it lies there instead: {}", row(0.05));
    assert!(trodden(0.5, 0.6), "upright on the right");
    map.update(|k, c| *c = crate::GroundCell { height: if k % 64 < 24 { -0.2 } else { 0.0 }, ..Default::default() });
    let dug = stands(&map, GroundResponse::Litter);
    assert!(!dug(-0.7, 0.6) && !dug(-0.7, 0.05) && !dug(-0.7, -0.1), "torn off over the hole, not stretched into it");
    assert!(dug(-0.2, 0.6) && dug(0.5, 0.6), "untouched beside it");
    let rock = stands(&map, GroundResponse::Ignore);
    assert!(rock(-0.7, 0.6), "what ignores the ground stays");
}

#[test]
fn trodden_pile_lies_along_the_nap_at_its_full_length() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    // one board of the fence as a fibre 8 mm tall, shorter than a crushed leaf is thick
    let mut fibre = fence();
    fibre.lods[0].vertices.truncate(4);
    fibre.lods[0].indices.truncate(6);
    fibre.lods[0].vertices.iter_mut().for_each(|v| v.pos[0] += 1.0);
    let white = "fn scatter_material(s: ScatterSurface) -> vec4f { return vec4f(1.0); }";
    let formats = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
    let mut sc = crate::ScatterRenderer::new(&device, &[fibre], white, formats.0, formats.1).expect("renderer");
    let mut map = GroundMap::new([8, 8], 0.01, [-0.04, -0.04]);
    // where the fibre is seen, in mm: least and greatest x, greatest y
    let cam = camera::look_at([0.0, 0.004, 0.4], [0.0, 0.004, 0.0], 3.2f32.to_radians(), 64, 64, 0.01, 1.0);
    let mut extent = |map: &GroundMap, nap: f32| {
        let m = [[0.008 * nap, 0.0, 0.0, 0.0], [0.0, 0.008, 0.0, 0.0], [0.0, 0.0, 0.008 * nap, 0.0]];
        sc.set_instances(&device, &[ScatterInstance { m, ..Default::default() }]).expect("instances");
        sc.set_ground(&device, &queue, map, &[GroundResponse::Pile]).expect("ground");
        let d = picture(&device, &queue, &sc, |enc| sc.encode_cull(&queue, enc, &cam, &crate::ScatterLight::default()));
        let mm = 400.0 / cam.proj_scale;
        let seen: Vec<[f32; 2]> = (0..64 * 64)
            .filter(|k| d[k / 64 * 256 + k % 64 * 4] > 0)
            .map(|k| [((k % 64) as f32 - 31.5) * mm, 4.0 - ((k / 64) as f32 - 31.5) * mm])
            .collect();
        assert!(!seen.is_empty());
        seen.iter().fold([f32::MAX, f32::MIN, f32::MIN], |e, p| [e[0].min(p[0]), e[1].max(p[0]), e[2].max(p[1])])
    };
    let new = extent(&map, 1.0);
    assert!(new[1] < 1.0 && (new[2] - 8.0).abs() < 0.6, "it stands: {new:?}");
    map.update(|_, c| c.wear = 1.0);
    let [_, tip, top] = extent(&map, 1.0);
    assert!(top < 3.6, "it lies low: {top}");
    // up to 26 degrees off the nap, so its 8 mm look a little shorter from the side
    assert!((6.6..8.4).contains(&tip.hypot(top)), "as long as before: {tip} by {top}");
    let [tip, _, _] = extent(&map, -1.0);
    assert!(tip < -6.0, "the other way with the nap turned round: {tip}");
    map.update(|_, c| *c = crate::GroundCell { height: -0.003, ..Default::default() });
    let dent = extent(&map, 1.0);
    assert!((dent[2] - 5.0).abs() < 0.6, "it sinks with a dent and none is lost: {dent:?}");
}

#[test]
fn a_part_is_what_holds_together() {
    // Two triangles that share only a place, not a vertex, and a third one apart from them.
    let tri = |x: f32| [[x, 1.0, 0.0], [x + 1.0, 1.0, 0.0], [x, 2.0, 0.0]];
    let vertices = [tri(0.0), tri(1.0), tri(3.0)].concat().into_iter();
    let lod = ScatterLod {
        vertices: vertices.map(|pos| crate::ScatterVertex { pos, ..Default::default() }).collect(),
        indices: (0..9).collect(),
        min_px: 0.0,
    };
    let p = crate::ground::parts(&lod, [2.0, 1.5, 0.0], 2.5);
    assert!(p[..6].iter().all(|q| *q == p[0]) && p[6..].iter().all(|q| *q == p[6]) && p[0] != p[6]);
    let at = |q: [i16; 4], k: usize| f32::from(q[k]) / 32_767.0 * 2.5 + [2.0, 1.5, 0.0][k];
    assert!((at(p[6], 0) - 10.0 / 3.0).abs() < 1e-3 && (at(p[6], 1) - 1.0).abs() < 1e-3, "the foot is the middle, at the lowest point");
}

#[test]
fn the_wind_bends_what_grows_and_leaves_its_foot_and_what_is_trodden() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let white = "fn scatter_material(s: ScatterSurface) -> vec4f { return vec4f(1.0); }";
    let formats = (wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float);
    let mut sc = crate::ScatterRenderer::new(&device, &[fence()], white, formats.0, formats.1).expect("renderer");
    let upright = ScatterInstance { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() };
    sc.set_instances(&device, &[upright]).expect("instances");
    assert!(sc.set_sway(&queue, &[]).is_err());
    sc.set_sway(&queue, &[Sway { bend: 0.8, shake: 0.0 }]).expect("sway");
    let cam = camera::look_at([0.0, 0.5, 3.0], [0.0, 0.5, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);
    let shoot = |sc: &crate::ScatterRenderer| {
        picture(&device, &queue, sc, |enc| sc.encode_cull(&queue, enc, &cam, &crate::ScatterLight::default()))
    };
    let there = |d: &[u8], x: f32, y: f32| {
        let px = |v: f32| (32.0 + v * cam.proj_scale / 3.0) as usize;
        d[px(0.5 - y) * 256 + px(x) * 4] > 0
    };
    let calm = shoot(&sc);
    assert!(there(&calm, -0.95, 0.9) && !there(&calm, 1.06, 0.7));
    for time in [0.0, 0.4, 1.7] {
        sc.set_wind(Wind { velocity: [5.0, 0.0], time, ..Wind::default() });
        let blown = shoot(&sc);
        assert!(!there(&blown, -0.95, 0.9) && there(&blown, 1.06, 0.7), "its top leans downwind at {time} s");
        assert!(there(&blown, -0.88, 0.04) && !there(&blown, 1.06, 0.04), "its foot stays at {time} s");
    }
    let mut map = GroundMap::new([64, 8], 0.05, [-1.6, -0.2]);
    map.update(|_, c| c.wear = 1.0);
    sc.set_ground(&device, &queue, &map, &[GroundResponse::Living]).expect("ground");
    let blown = shoot(&sc);
    sc.set_wind(Wind::default());
    assert!(blown == shoot(&sc), "what is trodden lies still");
}

#[test]
fn the_gpu_feels_the_same_gusts_as_the_cpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    // x, z and how wide the thing is that feels the gust; the answer comes back in w
    let asked: Vec<[f32; 4]> = (0..512).map(|k| [(k % 32) as f32 * 1.37 - 20.0, (k / 32) as f32 * 2.11 - 15.0, [0.0, 0.3, 3.0, 9.0][k % 4], 0.0]).collect();
    let src = format!(
        "{}\n@group(0) @binding(0) var<storage, read_write> asked: array<vec4f>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {{
            let a = asked[id.x];
            asked[id.x].w = wind_gust(a.xy, vec2f(123.25, -61.5), 0.9, a.z);
        }}",
        foreplay_ground::WIND_WGSL
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = (asked.len() * 16) as u64;
    let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let work = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
    let back = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    queue.write_buffer(&work, 0, bytemuck::cast_slice(&asked));
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: work.as_entire_binding() }],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(asked.len() as u32 / 64, 1, 1);
    }
    enc.copy_buffer_to_buffer(&work, 0, &back, 0, size);
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = back.slice(..).get_mapped_range().expect("read back");
    let answers: &[[f32; 4]] = bytemuck::cast_slice(&data);
    for a in answers {
        let cpu = foreplay_ground::gust([a[0], a[1]], [123.25, -61.5], 0.9, a[2]);
        assert!((a[3] - cpu).abs() < 1e-3, "at {a:?} the CPU says {cpu}");
    }
}

fn unit_quad(min_px: f32, material: u32) -> ScatterPrototype {
    ScatterPrototype {
        lods: vec![ScatterLod {
            vertices: [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]
                .map(|p| crate::ScatterVertex { pos: [p[0], 0.0, p[1]], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], aux: 1.0 })
                .to_vec(),
            indices: vec![0, 2, 1, 1, 2, 3],
            min_px,
        }],
        material,
        two_sided: true,
    }
}

#[test]
fn move_instances_rejects_invalid_proto() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let mut sc = crate::ScatterRenderer::new(
        &device,
        &[unit_quad(0.0, 0)],
        crate::DEFAULT_MATERIAL_WGSL,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
    )
    .expect("renderer");
    let valid = ScatterInstance {
        m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        proto: 0,
        ..Default::default()
    };
    sc.set_instances(&device, &[valid]).expect("instances");
    let bad = ScatterInstance { proto: 1, ..valid };
    assert!(sc.move_instances(&queue, 0, &[bad]).is_err(), "out-of-range proto must fail");
    let huge = ScatterInstance { proto: u32::MAX, ..valid };
    assert!(sc.move_instances(&queue, 0, &[huge]).is_err(), "u32::MAX proto must fail");
}

#[test]
fn zero_matrix_and_degenerate_scales_yield_zero_draws_and_finite_normals() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let protos = [unit_quad(0.0, 0)];
    let wgsl = "
        struct GBufferOut { @location(0) normal: vec4f };
        fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
            return GBufferOut(vec4f(n, 1.0));
        }";
    let mut sc = crate::ScatterRenderer::with_options(
        &device,
        &protos,
        wgsl,
        &crate::ScatterOptions {
            output: crate::ScatterOutput::GBuffer(&[wgpu::TextureFormat::Rgba16Float]),
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth_view_format: wgpu::TextureFormat::Depth32Float,
            depth_views: 0,
            extra_layout: None,
        },
    )
    .expect("renderer");
    let cam = camera::look_at([0.0, 2.0, 0.2], [0.0, 0.0, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);

    // Zero-matrix hidden instance + non-finite scale/position with min_px = 0.0 must all be culled.
    let hidden = [
        ScatterInstance::default(),
        ScatterInstance {
            m: [[f32::NAN, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            proto: 0,
            ..Default::default()
        },
        ScatterInstance {
            m: [[1.0, 0.0, 0.0, f32::INFINITY], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            proto: 0,
            ..Default::default()
        },
        ScatterInstance {
            m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, f32::NAN], [0.0, 0.0, 1.0, 0.0]],
            proto: 0,
            ..Default::default()
        },
    ];
    assert_eq!(select_cpu(&protos, &hidden, &cam), vec![None; hidden.len()]);
    sc.set_instances(&device, &hidden).expect("instances");
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
    queue.submit([enc.finish()]);
    assert_eq!(sc.read_lod_counts(&device, &queue), vec![vec![0]], "zero/non-finite instances must cull even at min_px = 0.0");

    // Degenerate single-axis-zero scale (cy = 0 while vertex normal = +Y) still draws, and must produce finite normals.
    let flat_y = ScatterInstance {
        m: [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]],
        proto: 0,
        ..Default::default()
    };
    sc.set_instances(&device, &[flat_y]).expect("instances");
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
    let (color, depth) = (tex(wgpu::TextureFormat::Rgba16Float), tex(wgpu::TextureFormat::Depth32Float));
    let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64 * 512,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull(&queue, &mut enc, &cam, &crate::ScatterLight::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &cv,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dv,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        sc.draw(&mut pass);
    }
    enc.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(512), rows_per_image: Some(64) },
        },
        wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let raw = rb.slice(..).get_mapped_range().expect("map");
    let halves: &[u16] = bytemuck::cast_slice(&raw);
    let mut drawn_pixels = 0usize;
    for px in halves.chunks_exact(4) {
        for &h in px {
            assert_ne!(h & 0x7c00, 0x7c00, "degenerate scale produced NaN/Inf normal channel: {px:?}");
        }
        if px[3] != 0 {
            drawn_pixels += 1;
        }
    }
    assert!(drawn_pixels > 100, "expected flat-Y quad to rasterize, got {drawn_pixels} pixels");
}

#[test]
fn over_capacity_move_instances_clamps_without_corrupting_next_bucket() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("TESSERA_REQUIRE_GPU").is_none(), "no graphics adapter found");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    // Proto 0 = red, Proto 1 = green.
    let wgsl = "
        fn scatter_material(s: ScatterSurface) -> vec4f {
            if (s.material == 0u) { return vec4f(1.0, 0.0, 0.0, 1.0); }
            return vec4f(0.0, 1.0, 0.0, 1.0);
        }";
    let mut sc = crate::ScatterRenderer::new(
        &device,
        &[unit_quad(0.0, 0), unit_quad(0.0, 1)],
        wgsl,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
    )
    .expect("renderer");
    let at = |x: f32, proto: u32| ScatterInstance {
        m: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        proto,
        ..Default::default()
    };
    // Bucket 0 gets capacity 1 (segment 0..1); Bucket 1 gets capacity 3 (segment 1..4).
    sc.set_instances(&device, &[at(-1.2, 0), at(-1.2, 1), at(-1.2, 1), at(1.2, 1)]).expect("instances");
    // Over-subscribe bucket 0 by turning indices 1 and 2 into proto 0 (3 total > cap 1), while index 3 stays proto 1 on the right.
    sc.move_instances(&queue, 0, &[at(-1.2, 0), at(-1.2, 0), at(-1.2, 0), at(1.2, 1)]).expect("move");

    let cam = camera::look_at([0.0, 4.0, 0.1], [0.0, 0.0, 0.0], 50f32.to_radians(), 64, 64, 0.1, 20.0);
    let light = crate::ScatterLight {
        sun_dir: [0.0, 1.0, 0.0],
        sun_color: [1.0; 3],
        sky_color: [0.0; 3],
        ground_color: [0.0; 3],
        translucency: 0.0,
    };
    let pixels = picture(&device, &queue, &sc, |enc| sc.encode_cull(&queue, enc, &cam, &light));
    let counts = sc.read_lod_counts(&device, &queue);
    assert_eq!(counts, vec![vec![1], vec![1]], "bucket 0 must clamp to capacity 1 without overflowing into bucket 1");

    // Right side (x = +1.2) must still render green from bucket 1 (uncorrupted by bucket 0).
    let right_green = (0..64)
        .flat_map(|y| (36..64).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let i = y * 256 + x * 4;
            pixels[i + 1] > 100 && pixels[i] < 10
        })
        .count();
    assert!(right_green > 20, "bucket 1 quad must still render green uncorrupted (got {right_green} pixels)");
}
