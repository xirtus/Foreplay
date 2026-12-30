// SPDX-License-Identifier: MPL-2.0
//! Regression test verifying `fs_leaf_bake` with live `LeafCardOmmGrid` produces
//! real canopy coverage matching direct `leaf_sdf` across multiple species on GPU
//! (catches the Metal/Naga 192 B by-value storage-struct copy bug where every leaf
//! silently discarded to `0` pixels).

use bevy_math::{Mat4, Vec3, Vec4};
use foreplay_flora::grow::grow;
use foreplay_flora::omm::bake_all_species_card_omm;
use foreplay_flora::render::FrameU;
use foreplay_flora::species;
use foreplay_flora::world::Instance;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TestArchU {
    leaf_start: u32,
    leaf_count: u32,
    bark_vstart: u32,
    bark_istart: u32,
    bark_n: [u32; 4],
    height: f32,
    radius: f32,
    species: u32,
    flags: u32,
    trunk_r: f32,
    autumn_shift: f32,
    layer: u32,
    pad: u32,
    col_spring: [f32; 4],
    col_summer: [f32; 4],
    col_autumn: [f32; 4],
    col_bark: [f32; 4],
}

fn render_leaf_bake_coverage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    species_idx: usize,
    use_omm: bool,
) -> u32 {
    let sp = &species::ALL[species_idx];
    let m = grow(sp, 1);
    let card_omms = bake_all_species_card_omm();

    let common = format!(
        "{}\n{}",
        foreplay_ground::WIND_WGSL,
        include_str!("../src/shaders/common.wgsl")
    );
    let mut draw_src = concat!(
        include_str!("../src/shaders/draw.wgsl"),
        "\n",
        include_str!("../src/shaders/light.wgsl")
    )
    .to_string();
    if !use_omm {
        let needle = "let omm_lu = card_grid_lookup(in.uv);\n    let omm_state = omm4_quad_decision(leaf_omms[in.species].cells[omm_lu.cell_idx], omm_lu.local_uv);";
        let replaced = draw_src.replace(
            &format!("fn fs_leaf_bake(in: LeafVary, @builtin(front_facing) ff: bool) -> BakeOut {{\n    var o: BakeOut;\n    {needle}"),
            "fn fs_leaf_bake(in: LeafVary, @builtin(front_facing) ff: bool) -> BakeOut {\n    var o: BakeOut;\n    let omm_state = 2u;",
        );
        assert_ne!(replaced, draw_src, "expected fs_leaf_bake OMM pattern");
        draw_src = replaced;
    }

    let leaf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("leaves"),
        contents: bytemuck::cast_slice(&m.leaves),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let omm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("omms"),
        contents: bytemuck::cast_slice(&card_omms),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let arch = TestArchU {
        leaf_start: 0,
        leaf_count: m.leaves.len() as u32,
        bark_vstart: 0,
        bark_istart: 0,
        bark_n: m.bark_counts,
        height: m.height,
        radius: m.radius,
        species: species_idx as u32,
        flags: ((sp.leaf as u32) << 8) | (sp.bark_pattern << 16),
        trunk_r: m.trunk_radius,
        autumn_shift: 0.0,
        layer: 0,
        pad: 0,
        col_spring: [0.2, 0.5, 0.1, 1.0],
        col_summer: [0.1, 0.4, 0.1, 1.0],
        col_autumn: [0.5, 0.2, 0.05, 1.0],
        col_bark: [0.2, 0.15, 0.1, 1.0],
    };
    let arch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("archs"),
        contents: bytemuck::bytes_of(&arch),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tree = Instance {
        pos: [0.0, -m.height * 0.5 / m.radius, 0.0],
        yaw: 0.0,
        scale: 1.0 / m.radius,
        arch: 0,
        fall: 0.0,
        fall_dir: 0.0,
        leaf_mul: 1.0,
        hue: 0.5,
        state: 1,
        decay: 0.0,
    };
    let tree_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("trees"),
        contents: bytemuck::bytes_of(&tree),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let vis_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vis"),
        contents: bytemuck::cast_slice(&[0u32, 65535u32 | (((0.3f32 * 65535.0) as u32) << 16)]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let vis_wind_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vis_wind"),
        contents: &[0u8; 16],
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dummy_s = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dummy s"),
        contents: &[0u8; 64],
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dummy_u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dummy u"),
        contents: &[0u8; 256],
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_tex = |dim: wgpu::TextureDimension, fmt: wgpu::TextureFormat| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: dim,
            format: fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let v2 = mk_tex(wgpu::TextureDimension::D2, wgpu::TextureFormat::Rgba8Unorm)
        .create_view(&Default::default());
    let v2a = mk_tex(wgpu::TextureDimension::D2, wgpu::TextureFormat::Rgba8Unorm).create_view(
        &wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        },
    );
    let vd = mk_tex(wgpu::TextureDimension::D2, wgpu::TextureFormat::Depth32Float).create_view(
        &wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        },
    );
    let lin = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });

    let d = Vec3::X;
    let right = Vec3::Y.cross(d).normalize();
    let up = d.cross(right);
    let vp = Mat4::from_cols(
        right.extend(0.0),
        up.extend(0.0),
        (-d * 0.5).extend(0.5),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
    .transpose();
    let fu = FrameU {
        view_proj: vp.to_cols_array_2d(),
        inv_view_proj: vp.inverse().to_cols_array_2d(),
        shadow0: Mat4::IDENTITY.to_cols_array_2d(),
        shadow1: Mat4::IDENTITY.to_cols_array_2d(),
        cam_pos: [10.0, 0.0, 0.0, 0.0],
        lod_pos: [0.0; 4],
        sun_dir: [0.5, 0.8, 0.3, 1.0],
        sun_col: [1.0; 4],
        sky_col: [0.5, 0.7, 1.0, 0.0],
        horizon_col: [0.8, 0.8, 0.9, 1.0],
        fog: [0.8, 0.8, 0.9, 0.0],
        wind: [1.0, 0.0, 0.0, 0.0],
        season: [0.28, 1.0, 0.0, 0.0],
        weather: [0.0; 4],
        lod: [0.06, 70.0, 110.0, 1.5],
        mode: [2, 0, 0, 0],
        planes: [[0.0, 0.0, 0.0, 1e9]; 6],
        screen: [64.0, 64.0, 1.0 / 64.0, 1.0 / 64.0],
        terrain: [100.0, 2.0, 100.0, 0.0],
        shadow_dir: [1.0, 0.0, 0.0, 0.0],
        causal: [0.55, 18.0, 0.0, 0.0],
        relief: [0.0; 4],
        gusts: [0.0; 4],
        haze: [0.0; 4],
        causal_a: [1.0, 0.0, 1.0, 0.0],
        causal_b: [0.0; 4],
    };
    let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frame"),
        contents: bytemuck::bytes_of(&fu),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dyn_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dyn"),
        contents: &[0u8; 128],
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let tex_e = |binding, vis, sample, dim| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: sample,
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    };
    let stor_e = |binding, vis| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let unif_e = |binding, vis| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let v = wgpu::ShaderStages::VERTEX;
    let f = wgpu::ShaderStages::FRAGMENT;
    let f_flt = wgpu::TextureSampleType::Float { filterable: true };
    let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[unif_e(0, vf), stor_e(1, vf), stor_e(2, v)],
    });
    let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            stor_e(0, vf),
            stor_e(1, vf),
            stor_e(2, v),
            stor_e(3, v),
            tex_e(5, vf, f_flt, wgpu::TextureViewDimension::D2),
            tex_e(6, vf, f_flt, wgpu::TextureViewDimension::D2),
            tex_e(7, f, f_flt, wgpu::TextureViewDimension::D2Array),
            tex_e(8, f, f_flt, wgpu::TextureViewDimension::D2Array),
            tex_e(9, f, f_flt, wgpu::TextureViewDimension::D2Array),
            tex_e(10, f, f_flt, wgpu::TextureViewDimension::D2Array),
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: vf,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            stor_e(12, f),
            unif_e(13, vf),
            tex_e(14, f, f_flt, wgpu::TextureViewDimension::D2Array),
            wgpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: f,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            stor_e(16, v),
        ],
    });
    let bgl2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            tex_e(0, vf, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: vf,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    });
    let bgl3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[unif_e(0, vf)],
    });
    let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl0,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: vis_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: vis_wind_buf.as_entire_binding() },
        ],
    });
    let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl1,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: arch_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tree_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: leaf_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dummy_s.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&v2) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&v2) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&v2a) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&v2a) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&v2a) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&v2a) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&lin) },
            wgpu::BindGroupEntry { binding: 12, resource: omm_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: dyn_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&v2a) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&lin) },
            wgpu::BindGroupEntry { binding: 16, resource: dummy_s.as_entire_binding() },
        ],
    });
    let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl2,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vd) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&cmp) },
        ],
    });
    let bg3 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl3,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: dummy_u.as_entire_binding() }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl0), Some(&bgl1), Some(&bgl2), Some(&bgl3)],
        immediate_size: 0,
    });
    let mod_s = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("leaf bake test"),
        source: wgpu::ShaderSource::Wgsl(format!("{common}\n{draw_src}").into()),
    });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &mod_s,
            entry_point: Some("vs_leaf"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &mod_s,
            entry_point: Some("fs_leaf_bake"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let target_a = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_b = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_d = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut leaf_quad_idx: Vec<u32> = Vec::with_capacity(m.leaves.len() * 6);
    for i in 0..m.leaves.len() as u32 {
        let base = 4 * i;
        leaf_quad_idx.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
    }
    let leaf_quad_idx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("leaf quad idx"),
        contents: bytemuck::cast_slice(&leaf_quad_idx),
        usage: wgpu::BufferUsages::INDEX,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &target_a.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &target_b.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target_d.create_view(&Default::default()),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        rp.set_pipeline(&pipe);
        rp.set_bind_group(0, &bg0, &[]);
        rp.set_bind_group(1, &bg1, &[]);
        rp.set_bind_group(2, &bg2, &[]);
        rp.set_bind_group(3, &bg3, &[]);
        rp.set_index_buffer(leaf_quad_idx_buf.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..(m.leaves.len() as u32 * 6), 0, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target_a,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(64),
            },
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = read_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let data = slice.get_mapped_range().expect("map");
    let mut lit = 0u32;
    for y in 0..64 {
        for x in 0..64 {
            if data[y * 256 + x * 4 + 3] > 127 {
                lit += 1;
            }
        }
    }
    drop(data);
    read_buf.unmap();
    lit
}

#[test]
fn leaf_bake_omm_matches_sdf_across_species() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) else {
        eprintln!("[flora] skipping GPU leaf bake test (no adapter)");
        return;
    };
    if adapter.limits().max_storage_buffers_per_shader_stage < 8 {
        eprintln!(
            "[flora] skipping GPU leaf bake test (max_storage_buffers_per_shader_stage={} < 8)",
            adapter.limits().max_storage_buffers_per_shader_stage
        );
        return;
    }
    let limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("leaf bake regression"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: 16
                .min(adapter.limits().max_storage_buffers_per_shader_stage),
            ..limits
        },
        ..Default::default()
    }))
    .expect("device");

    // Verify broadleaves (oak=0, birch=2, hazel=10) and conifer (spruce=4) so both
    // OMM4 correctness and LeafCardOmmGrid storage-array stride are tested on GPU.
    for si in [0usize, 2, 4, 10] {
        let name = species::ALL[si].name;
        let omm_lit = render_leaf_bake_coverage(&device, &queue, si, true);
        let sdf_lit = render_leaf_bake_coverage(&device, &queue, si, false);
        println!("[leaf_bake] {name} (species {si}): omm={omm_lit}/4096 sdf={sdf_lit}/4096");
        let min_lit = if si == 4 { 250 } else { 100 };
        assert!(
            omm_lit >= min_lit,
            "{name} leaf bake rendered too few pixels with OMM ({omm_lit}/4096, expected >= {min_lit}, sdf={sdf_lit})"
        );
        let tol = (sdf_lit / 20).max(8);
        assert!(
            omm_lit.abs_diff(sdf_lit) <= tol,
            "{name} OMM ({omm_lit}) diverged from direct SDF ({sdf_lit}) beyond tolerance {tol}"
        );
    }
}
