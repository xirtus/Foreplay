// SPDX-License-Identifier: MPL-2.0
use super::*;

#[test]
fn ocean_grid_has_one_shared_vertex_per_crossing() {
    let mut edges = std::collections::BTreeMap::new();
    let ids = grid();
    assert_eq!(ids.len(), COUNT as usize);
    let width = SIDE + 1;
    for t in ids.chunks_exact(3) {
        for k in 0..3 {
            let a = t[k] as u32;
            let b = t[(k + 1) % 3] as u32;
            assert!(a < width * width);
            assert!([1, width, width + 1].contains(&a.abs_diff(b)));
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    assert_eq!(
        edges.values().filter(|&&n| n == 1).count(),
        4 * SIDE as usize
    );
    assert!(edges.values().all(|n| matches!(n, 1 | 2)));
}

#[test]
#[ignore = "requires private Hyper heightfield and GPU"]
fn coastal_grid_matches_ground_and_moving_wake_stays_in_water() -> Result<(), String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/scene/terrain.fpl");
    let field = Heightfield::load(&path)?;
    let (origin, spacing, heights) = field.grid();
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (gpu, queue) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let mut frame = [0f32; LAND_FLOATS];
    let sea = -0.08;
    frame[32..36].copy_from_slice(&[103.50845, 3.2, -242.01025, 152.3]);
    frame[36..40].copy_from_slice(&origin.extend(sea).to_array());
    frame[40..44].copy_from_slice(&spacing.extend(1.).to_array());
    frame[44..48].copy_from_slice(&[field.width as f32, field.height as f32, 14., 1300.]);
    frame[48..52].copy_from_slice(&[103.50845, -1.34239, -242.01025, 1.]);
    frame[64..68].copy_from_slice(&[0.5, 0.2, 0., 0.]);
    use foreplay_player::hyper::{Project, session::Campaign};
    let dir = path.parent().unwrap().parent().unwrap();
    let project = Project::mount(dir)?;
    let game = Campaign::open(
        dir,
        &project,
        project.showcase,
        Some(&project.resolve("LI_Swimming")?.to_string()),
    )?;
    let [pool]: [Mat4; 1] = game.pools().collect::<Vec<_>>().try_into().unwrap();
    let center = pool.w_axis.truncate();
    assert!((game.water_surface_at(center).unwrap() - center.y).abs() < 0.01);
    frame[POOL_START..POOL_START + 16].copy_from_slice(&pool.to_cols_array());
    frame[CLIMATE_END..POOL_START].copy_from_slice(&[0., -1., 3.2, 2. / 1280.]);
    let size = Extent3d {
        width: field.width as u32,
        height: field.height as u32,
        depth_or_array_layers: 1,
    };
    let tex = gpu.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R16Uint,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        tex.as_image_copy(),
        bytemuck::cast_slice(heights),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(2 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let upload = gpu.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&frame),
        usage: BufferUsages::UNIFORM,
    });
    let n = (SIDE + 1).pow(2);
    let length = n as u64 * 48;
    let make = |usage| {
        gpu.create_buffer(&BufferDescriptor {
            label: None,
            size: length,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = make(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let read = make(BufferUsages::MAP_READ | BufferUsages::COPY_DST);
    let shader = gpu.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            concat!(
                include_str!("hyper_land.wgsl"),
                r#"
@group(0) @binding(2) var<storage,read_write> result:array<vec4f>;
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id:vec3u){
    let k=id.x;
    if k*3u>=arrayLength(&result){return;}
    let pos=coast_vertex(k).p;
    let p=f.hero.xz+(vec2f(f32(k%161u),f32(k/161u))-80.)*0.06;
    let depth=depth_at(pos.xz);
    result[3u*k]=vec4f(pos,depth);
    result[3u*k+1u]=vec4f(wash(p,2.,f.eye.w,f.origin.w).z,wash(p,0.,f.eye.w,f.origin.w).z,
                            wash(p,2.,f.eye.w+0.47,f.origin.w).z, wash(p,depth_at(p),f.eye.w,f.origin.w).z);
    result[3u*k+2u]=vec4f(pool_vertex(k%9600u,1u).p,0.);
}
"#
            )
            .into(),
        ),
    });
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = gpu.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: upload.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&tex.create_view(&Default::default())),
            },
            BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut commands = gpu.create_command_encoder(&Default::default());
    {
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
    }
    commands.copy_buffer_to_buffer(&output, 0, &read, 0, length);
    queue.submit([commands.finish()]);
    let bytes = read.slice(..);
    bytes.map_async(MapMode::Read, |r| r.unwrap());
    gpu.poll(PollType::wait_indefinitely())
        .map_err(|e| e.to_string())?;
    let bytes = bytes.get_mapped_range().map_err(|e| e.to_string())?;
    let samples: &[[f32; 12]] = bytemuck::cast_slice(&bytes);
    let (mut rear, mut front, mut change, mut foam) = (0., 0., 0., 0.);
    let (mut error, mut wave, mut dry, mut shallow) = (0f32, 0f32, 0, 0);
    let w = SIDE as usize + 1;
    for (k, &[x, y, z, h, water, land, next, actual, px, py, pz, _]) in samples.iter().enumerate() {
        assert!(samples[k].iter().all(|v| v.is_finite()));
        if k < 9600 {
            let i = k / 6;
            let (a, b) = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)][k % 6];
            let expected = pool.transform_point3(Vec3::new(
                (i % 40 + a) as f32 / 20. - 1.,
                0.,
                (i / 40 + b) as f32 / 20. - 1.,
            ));
            let diff = Vec3::new(px, py, pz) - expected;
            assert!(diff.with_y(0.).length() < 0.00025 && diff.y.abs() <= 0.0181);
            if [0, 40].contains(&(i % 40 + a)) || [0, 40].contains(&(i / 40 + b)) {
                assert!(diff.y.abs() < 0.0001);
            }
        }
        if k % w > 0 {
            assert!(x > samples[k - 1][0])
        }
        if k >= w {
            assert!(z > samples[k - w][2])
        }
        assert!(x.abs() <= 1300.001 && z.abs() <= 1300.001);
        let expected = field.sample(x, z).map_or(18., |e| sea - e);
        let delta = (h - expected).abs();
        error = error.max(delta);
        // With ~1700 cells even a single ULP in the projected position is
        // 0.1 mm horizontally. Only permit amplified vertical differences
        // on steep faces where the CPU plane also crosses that interval.
        if delta > 0.0015 {
            let mut range = (expected, expected);
            for dx in [-0.00025, 0.00025] {
                for dz in [-0.00025, 0.00025] {
                    let sample = sea - field.sample(x + dx, z + dz).unwrap();
                    range = (range.0.min(sample), range.1.max(sample));
                }
            }
            assert!((range.0 - 1e-5..=range.1 + 1e-5).contains(&h));
        }
        wave = wave.max((y - sea).abs());
        if h <= 0. {
            dry += 1;
            assert_eq!(y, sea)
        } else if h < 1. {
            shallow += 1;
        }
        if k == samples.len() / 2 {
            assert!((y - sea).abs() < 0.025)
        }
        assert_eq!(land, 0.);
        if k / w > HALF as usize {
            rear += water
        } else {
            front += water
        }
        change += (next - water).abs();
        foam += actual;
    }
    eprintln!(
        "{} vertices depth max {error} m, wave {wave} m, {dry} dry, {shallow} shallow, wake aft {rear}, fore {front}, motion {change}, actual {foam}",
        samples.len()
    );
    assert!(dry > 0 && shallow > 0 && error < 0.009);
    assert!((0.05..0.22).contains(&wave));
    assert!(rear > front * 2. && change > 10. && foam > 10.);
    Ok(())
}
