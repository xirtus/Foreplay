use super::*;

#[test]
fn exact_banks_and_unquantized_reference_share_one_scene() {
    assert_eq!(size_of::<TempleFrame>(), 32);
    assert_eq!(BANK_BYTES.iter().sum::<usize>(), 32 * 1024);
    let banks = pack_banks(0xc0a5_7a11);
    let reference = pack_reference(0xc0a5_7a11);
    assert_eq!(size_of_val(&banks), 32768);
    assert_eq!(reference.len() * 4, 70836);
    assert_eq!(banks[7680..], reference[..512]);
    for (i, &packed) in banks[..1024].iter().enumerate() {
        for (j, byte) in packed.to_le_bytes().into_iter().enumerate() {
            let value = f32::from_bits(reference[512 + i * 4 + j]);
            assert!((0.0..=1.0).contains(&value));
            assert!((value - f32::from(byte) / 255.0).abs() <= 0.5 / 255.0 + f32::EPSILON);
        }
    }
    let check_pair = |packed: u32, index: usize| {
        for j in 0..2 {
            let value = f32::from_bits(reference[index + j]);
            assert!(value.is_finite());
            let bits = (packed >> (j * 16)) as u16;
            assert_eq!(bits, crate::ntc::f32_to_f16_bits(value));
            assert_ne!(bits & 0x7c00, 0x7c00);
        }
    };
    // Materials, lights and the directed wave spectrum.
    for (i, &packed) in banks[1024..5632].iter().enumerate() {
        check_pair(packed, 4608 + i * 2);
    }
    for i in 0..60 {
        for j in 0..6 {
            let continuous = f32::from_bits(reference[13824 + i * 6 + j]);
            let packed = (banks[5632 + i * 3 + j / 2] >> (16 * (j % 2))) as u16;
            let expected = if j < 2 {
                (continuous * 65535.0) as u16
            } else {
                (continuous * 16384.0).round() as i16 as u16
            };
            assert_eq!(packed, expected);
        }
    }
    let half = |word: u32, n: usize| (word >> (16 * (n % 2))) & 0xffff;
    for i in 0..128 {
        let patch = &banks[5812 + 8 * i..];
        let root = f32::from_bits(patch[0]);
        for j in 0..4 {
            let point = &reference[14184 + 16 * i + 4 * j..];
            let dx = half(patch[2 + j / 2], j);
            assert_eq!(
                dx as f32,
                ((f32::from_bits(point[0]) - root) * 4096.0).round_ties_even()
            );
            assert_eq!(point[1], patch[1]);
            for c in 0..2 {
                assert_eq!(
                    half(patch[4 + j], c) as f32,
                    (f32::from_bits(point[2 + c]) * 4096.0).round_ties_even()
                );
            }
        }
    }
    for i in 0..211 {
        let mesh = &banks[6836 + 4 * i..];
        let surface = &reference[16232 + 7 * i..];
        for c in 0..2 {
            let high = (mesh[3] >> (16 + c * 8)) & 0xff;
            let value = ((half(mesh[0], c) << 8 | high << 24) as i32) >> 8;
            assert!((value as f32 / 131072.0 - f32::from_bits(surface[c])).abs() <= 0.5 / 131072.0);
        }
        for j in 0..4 {
            let scale = if j == 3 { 8192.0 } else { 4096.0 };
            let decoded = half(mesh[1 + j / 2], j) as f32 / scale;
            assert!((decoded - f32::from_bits(surface[2 + j])).abs() <= 0.5 / scale);
        }
        assert_eq!(mesh[3] & 0xffff, surface[6]);
    }

    // A scene seed drives every bank. Frame uniforms can change independently.
    let other = pack_banks(42);
    let mut pos = 0;
    for bytes in BANK_BYTES {
        let end = pos + bytes / 4;
        assert_ne!(banks[pos..end], other[pos..end]);
        pos = end;
    }
    assert_eq!(banks, pack_banks(0xc0a5_7a11));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn live_workgroup_arrays_and_no_texture_bindings() {
    use wgpu::naga::{
        AddressSpace,
        front::wgsl,
        proc::Layouter,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    for (shader, expected, expected_bindings) in [
        (FULL_WGSL, BANK_BYTES.as_slice(), &[0, 1, 2, 4][..]),
        (GEOMETRY_WGSL, &[8192, 8192][..], &[0, 1, 3][..]),
        (
            SHADE_WGSL,
            &[4096, 6144, 4096, 2048][..],
            &[0, 1, 2, 3, 4][..],
        ),
        (REFERENCE_WGSL, &[16384][..], &[0, 1, 2, 4][..]),
    ] {
        let module =
            wgsl::parse_str(shader).unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader)));
        let info = Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .unwrap();
        assert_eq!(module.entry_points.len(), 1);
        assert_eq!(
            module.entry_points[0].workgroup_size,
            [TILE_SIZE, TILE_SIZE, 1]
        );
        let mut layout = Layouter::default();
        layout.update(module.to_ctx()).unwrap();
        let mut live = Vec::new();
        let mut bindings = Vec::new();
        for (handle, var) in module.global_variables.iter() {
            assert_ne!(var.space, AddressSpace::Handle);
            assert!(!info.get_entry_point(0)[handle].is_empty());
            if var.space == AddressSpace::WorkGroup {
                live.push(layout[var.ty].size.next_multiple_of(16) as usize);
            }
            if let Some(binding) = &var.binding {
                assert_eq!(binding.group, 0);
                bindings.push(binding.binding);
            }
        }
        live.sort_unstable();
        bindings.sort_unstable();
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        assert_eq!(live, expected);
        assert_eq!(bindings, expected_bindings);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod ocean;

#[test]
fn tile_grids_match_viewports() {
    assert_eq!(temple_workgroups(16, 16), [1, 1, 1]);
    assert_eq!(temple_workgroups(257, 145), [17, 10, 1]);
    assert_eq!(temple_workgroups(640, 360), [40, 23, 1]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a native wgpu adapter"]
fn every_pixel_has_one_writer_including_partial_tiles() {
    use wgpu::BufferUsages as Usage;
    use wgpu::util::DeviceExt;
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // Exercise the production entry point with a counting sink. A regular
    // color readback can hide duplicate writes of the same pixel.
    let source = concat!(
        r#"
struct Dimensions { width:u32, height:u32 }
@group(0) @binding(0) var<uniform> frame:Dimensions;
@group(0) @binding(1) var<storage,read_write> count:array<atomic<u32>>;
fn begin_tile(lane:u32) -> vec2f { return vec2f(0.0); }
fn render_pixel(pixel:vec2u,wind:vec2f) {
    let valid=pixel.x<frame.width && pixel.y<frame.height;
    atomicAdd(&count[select(0u,1u+pixel.y*frame.width+pixel.x,valid)],1u);
}
"#,
        include_str!("tile.wgsl")
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("temple"),
        compilation_options: Default::default(),
        cache: None,
    });
    for (width, height) in [(16, 16), (257, 145), (640, 360), (1, 256), (256, 1)] {
        let [x, y, z] = temple_workgroups(width, height);
        let frame = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[width, height]),
            usage: Usage::UNIFORM,
        });
        let size = u64::from(width * height + 1) * 4;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let count = buffer(Usage::STORAGE | Usage::COPY_SRC);
        let read = buffer(Usage::COPY_DST | Usage::MAP_READ);
        let entries = [(0, &frame), (1, &count)].map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
        encoder.copy_buffer_to_buffer(&count, 0, &read, 0, size);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = read.slice(..).get_mapped_range().unwrap();
        let counts: &[u32] = bytemuck::cast_slice(&data);
        assert_eq!(counts[0], 0, "out of bounds at {width}×{height}");
        assert!(counts[1..].iter().all(|&n| n == 1), "{width}×{height}");
    }
}

#[test]
fn sibling_projection_keeps_order_and_depth_bits() {
    // Compare the candidates sent to the costly cutout stage. An accepted
    // first blade occludes later blades at the same t, a cutout does not.
    type Root = [f32; 2];
    let mut pairs: Vec<[Root; 2]> = vec![
        [[0., 0.], [0., 0.]],      // coincident silhouettes
        [[2., 0.], [0., 0.]],      // same side, first misses
        [[0., 0.], [0., 0.25]],    // unequal planes, second closer
        [[1.01, 0.], [-1.01, 0.]], // inclusive cutout bounds
    ];
    for seed in [0xc0a5_7a11, 0xc0a5_7a11 ^ 0x75ea_d001] {
        let banks = pack_banks(seed);
        for row in banks[5812..6836].chunks_exact(16) {
            let roots = [0, 8].map(|i| [f32::from_bits(row[i]), f32::from_bits(row[i + 1])]);
            assert_eq!(roots[0][1], roots[1][1]);
            pairs.push(roots);
        }
    }
    for roots in pairs {
        for x in [roots[0][0], roots[1][0], 0.] {
            for y in [1.98, 1.99, 2.5, 3.11, 3.12] {
                for limit in [1.0, 1.01, 148.0] {
                    for solid in [false, true] {
                        let project = |root: Root| {
                            let t = (roots[0][1] + 1.0) - root[1];
                            (t, x + (t - 1.0) * 0.4, y - (t - 1.0) * 0.25)
                        };
                        let trace = |paired: bool| {
                            let mut calls = [None; 2];
                            let mut depth = limit;
                            let mut i = 0;
                            while i < 2 {
                                let (t, px, py) = project(roots[i]);
                                let outside =
                                    t < 0.02 || t >= depth || !(1.99..=3.11).contains(&py);
                                if paired
                                    && i == 0
                                    && roots[0][1] == roots[1][1]
                                    && (outside || (px - roots[0][0]).abs() > 1.01)
                                {
                                    i += 1;
                                }
                                if !outside && (px - roots[i][0]).abs() <= 1.01 {
                                    calls[i] = Some(t.to_bits());
                                    if solid {
                                        depth = t;
                                    }
                                }
                                i += 1;
                            }
                            calls
                        };
                        assert_eq!(trace(true), trace(false));
                    }
                }
            }
        }
    }
}
