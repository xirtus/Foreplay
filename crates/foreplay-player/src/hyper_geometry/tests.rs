// SPDX-License-Identifier: MPL-2.0
use super::*;

fn vec3(data: &[u8]) -> Vec3 {
    Vec3::new(
        f32::from_bits(word(data, 0)),
        f32::from_bits(word(data, 4)),
        f32::from_bits(word(data, 8)),
    )
}

#[test]
fn builtins_have_ue_extents_normals_and_consistent_winding() {
    assert!(basic::shape(1_000_000).is_none());
    for id in 1_000_001..=1_000_005 {
        let data = basic::shape(id).unwrap();
        let mesh = decode(&data).unwrap();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for tri in mesh.vertices.chunks_exact(96) {
            let p = vec3(tri);
            let q = vec3(&tri[32..]);
            let r = vec3(&tri[64..]);
            let n = vec3(&tri[12..]);
            assert!(((q - p).cross(r - p)).dot(n) > 0.01);
            assert!((n.length() - 1.).abs() < 1e-5);
            lo = lo.min(p).min(q).min(r);
            hi = hi.max(p).max(q).max(r);
        }
        let extent = Vec3::new(50., 50., if id == 1_000_002 { 0. } else { 50. });
        assert!(lo.abs_diff_eq(-extent, 0.001) && hi.abs_diff_eq(extent, 0.001));
    }
}

#[test]
fn bad_mount_and_override() {
    let mut cube = basic::shape(1_000_001).unwrap();
    cube[24..28].copy_from_slice(&7u32.to_le_bytes());
    let mesh = decode(&cube).unwrap();
    let s = &mesh.sections[0];
    assert_eq!(
        (s.resolve(&[]), s.resolve(&[0]), s.resolve(&[4])),
        (7, 7, 4)
    );
    assert!(picture(b"FPUETEX1").is_err());
    assert!(decode(&cube[..cube.len() - 1]).is_err());
    for offset in [0, 8, 12, 16, 28, 32, cube.len() - 4] {
        let mut bad = cube.clone();
        bad[offset..offset + 4].fill(255);
        assert!(decode(&bad).is_err(), "accepted malformed field {offset}");
    }
}

const FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;
const SIZE: Extent3d = Extent3d {
    width: 256,
    height: 256,
    depth_or_array_layers: 1,
};

pub(super) fn render(device: &Device, queue: &Queue, scene: &HyperGeometry, eye: Vec3) -> Vec<u8> {
    let clip = bevy_math::proj::perspective(0.84, 1., 0.1, 50.)
        * crate::showcase_draw::look_at(eye, Vec3::ZERO);
    scene.prepare(queue, clip, eye, Vec3::new(-0.48, 0.76, 0.43).normalize());
    let target = |format| {
        device.create_texture(&TextureDescriptor {
            label: None,
            size: SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let texture = target(FORMAT);
    let view = texture.create_view(&Default::default());
    let depth = target(TextureFormat::Depth32Float).create_view(&Default::default());
    let read = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 256 * 256 * 4,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        scene.draw(&mut pass);
    }
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &read,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1024),
                rows_per_image: Some(256),
            },
        },
        SIZE,
    );
    queue.submit(Some(enc.finish()));
    let slice = read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    device
        .poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(20)),
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let rgba = slice.get_mapped_range().unwrap().to_vec();
    read.unmap();
    rgba
}

#[test]
#[ignore = "requires local mounted Hyper scene and native GPU"]
fn mounted_mesh_gpu() {
    let root = std::env::var_os("FOREPLAY_HYPER_MESHES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite/scene/meshes")
        });
    let instance = Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // One supplied textured asset, centered and normalized to fit both camera angles.
    let id = 6500;
    let data = bytes(&root.join(format!("{id}.fpm")), 8 << 20).unwrap();
    let source = decode(&data).unwrap();
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for v in source.vertices.chunks_exact(32) {
        let p = vec3(v);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let pose = Mat4::from_scale(Vec3::splat(1.5 / (hi - lo).max_element()))
        * Mat4::from_translation(-(lo + hi) * 0.5);
    let scene = |offset: f32, material: u32| {
        let xform = Mat4::from_translation(Vec3::X * offset) * pose;
        HyperGeometry::new(
            &device,
            &queue,
            FORMAT,
            1,
            &root,
            &[
                (id, xform, vec![material]),
                (
                    id,
                    Mat4::from_translation(Vec3::X * 25.) * xform,
                    vec![material],
                ),
                (0, Mat4::IDENTITY, vec![]),
            ],
        )
        .unwrap()
    };
    let mounted = scene(0., 0);
    assert_eq!(
        (
            mounted.loaded,
            mounted.missing,
            mounted.meshes.len(),
            mounted.batches.len()
        ),
        (2, 1, 1, 1)
    );
    assert_eq!(mounted.triangles, source.indices.len() as u64 / 6);
    let eye = Vec3::new(1.1, 0.8, 2.);
    let baseline = render(&device, &queue, &mounted, eye);
    assert_eq!(mounted.visible(), 1);
    let changed = |pixels: Vec<u8>| {
        pixels
            .chunks_exact(4)
            .zip(baseline.chunks_exact(4))
            .filter(|(p, q)| p != q)
            .count()
    };
    let covered = baseline.chunks_exact(4).filter(|p| p[3] == 255).count();
    let moved = changed(render(&device, &queue, &scene(0.6, 0), eye));
    let painted = changed(render(&device, &queue, &scene(0., 2774), eye));
    let angle = changed(render(&device, &queue, &mounted, Vec3::new(-1.1, 1., 2.)));
    println!(
        "{:?} covered={covered} translated={moved} override={painted} alternate_view={angle}",
        adapter.get_info().backend
    );
    assert!(covered > 400 && moved > 300 && painted > 300 && angle > 300);
    assert_eq!(changed(render(&device, &queue, &mounted, eye)), 0);
    mounted.hide(1);
    assert_eq!(changed(render(&device, &queue, &mounted, eye)), 0);
    mounted.hide(0);
    mounted.hide(0);
    assert!(
        render(&device, &queue, &mounted, eye)
            .iter()
            .all(|&v| v == 0)
    );
    mounted.set_hidden(0, false);
    assert_eq!(changed(render(&device, &queue, &mounted, eye)), 0);

    let mut dynamic =
        HyperGeometry::mounted(&device, &queue, FORMAT, 1, &root, &[], &[(id, vec![0])]).unwrap();
    let build = (id, pose, vec![0]);
    dynamic.sync(vec![build.clone()]).unwrap();
    let a = render(&device, &queue, &dynamic, eye);
    assert_eq!(changed(a), 0);
    assert_eq!(dynamic.visible(), 1);
    assert!(dynamic.sync(vec![build.clone(); BUILD_LIMIT + 1]).is_err());
    assert!(dynamic.sync(vec![(id, Mat4::ZERO, vec![0])]).is_err());
    assert!(dynamic.sync(vec![(id, pose, vec![5])]).is_err());
    assert_eq!(changed(render(&device, &queue, &dynamic, eye)), 0);
    let mut fence = vec![
        (
            id,
            Mat4::from_translation(Vec3::splat(1000.)) * pose,
            vec![0]
        );
        BUILD_LIMIT
    ];
    fence[0] = build.clone();
    dynamic.sync(fence).unwrap();
    assert_eq!(dynamic.batches.len(), 1);
    assert_eq!(changed(render(&device, &queue, &dynamic, eye)), 0);
    assert_eq!(dynamic.visible(), 1);
    dynamic.sync(vec![build; 256]).unwrap();
    assert_eq!(dynamic.batches.len(), 1);
    assert_eq!(changed(render(&device, &queue, &dynamic, eye)), 0);
    assert_eq!(dynamic.visible(), 256);
    dynamic.sync(vec![]).unwrap();
    assert!(
        render(&device, &queue, &dynamic, eye)
            .iter()
            .all(|&v| v == 0)
    );
    // A whole district with interleaved material groups, missing records and
    // far-off prop placements. The one visible pickup must remain addressable
    // by its original index through compaction and material sorting.
    let mut instances = Vec::new();
    for i in 0..16_384 {
        let x = if i == 7303 {
            0.
        } else {
            200. + (i % 100) as f32
        };
        let model =
            Mat4::from_translation(Vec3::new(x, 0., 0.)) * Mat4::from_scale(Vec3::splat(0.01));
        instances.push((
            if i % 64 == 0 { 0 } else { 1_000_001 },
            model,
            vec![if i % 2 == 0 { 0 } else { 2774 }],
        ));
    }
    let mut world = HyperGeometry::new(&device, &queue, FORMAT, 1, &root, &instances).unwrap();
    assert_eq!(
        (world.loaded, world.missing, world.batches.len()),
        (16_128, 256, 2)
    );
    let pixels = render(&device, &queue, &world, eye);
    assert_eq!(world.visible(), 1);
    assert!(pixels.chunks_exact(4).filter(|p| p[3] == 255).count() > 1000);
    world.set_hidden(7303, true);
    assert!(render(&device, &queue, &world, eye).iter().all(|&v| v == 0));
    assert_eq!(world.visible(), 0);
    world.set_hidden(7303, false);
    assert_eq!(render(&device, &queue, &world, eye), pixels);
    // Timed pickup relocation updates bounds and the visible matrix. Loading
    // an earlier checkpoint must restore both, even with filtered entries.
    world.move_pickup(0, Mat4::IDENTITY).unwrap();
    assert!(world.move_pickup(instances.len(), Mat4::IDENTITY).is_err());
    let base = instances[7303].1;
    world
        .move_pickup(7303, Mat4::from_translation(Vec3::X * 7.) * base)
        .unwrap();
    assert!(render(&device, &queue, &world, eye).iter().all(|&v| v == 0));
    world.move_pickup(7303, base).unwrap();
    assert_eq!(render(&device, &queue, &world, eye), pixels);
}

#[test]
fn shadow_casters_opaque_and_cutout_validate_with_identical_depth() {
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let Some(device) = gpu.device() else {
        return;
    };
    let Some(queue) = gpu.queue() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("fp_shadow_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("materials.json"),
        r#"{"1":{"masked":false},"2":{"masked":true}}"#,
    )
    .unwrap();
    let scale = Mat4::from_scale(Vec3::splat(0.02));
    let mut mixed = HyperGeometry::new(
        device,
        queue,
        FORMAT,
        1,
        &dir,
        &[
            (1_000_001, scale, vec![1]),
            (
                1_000_001,
                Mat4::from_translation(Vec3::X * 2.5) * scale,
                vec![2],
            ),
        ],
    )
    .unwrap();
    let mut opaque_only = HyperGeometry::new(
        device,
        queue,
        FORMAT,
        1,
        &dir,
        &[(1_000_001, scale, vec![1])],
    )
    .unwrap();
    let mut cutout_only = HyperGeometry::new(
        device,
        queue,
        FORMAT,
        1,
        &dir,
        &[(1_000_001, scale, vec![2])],
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!mixed.surfaces.entry(1).1);
    assert!(mixed.surfaces.entry(2).1);

    let eye = Vec3::new(0.0, 2.0, 6.0);
    let clip = bevy_math::proj::perspective(0.84, 1., 0.1, 50.)
        * crate::showcase_draw::look_at(eye, Vec3::ZERO);

    let render_depth = |scene: &mut HyperGeometry| -> Vec<u8> {
        scene.prepare_shadow(queue, clip);
        let depth_tex = device.create_texture(&TextureDescriptor {
            label: Some("Shadow caster test depth"),
            size: SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shadow caster test pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            scene.draw_shadow(&mut pass);
        }
        queue.submit([enc.finish()]);
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "draw_shadow with opaque and cutout pipelines must pass wgpu validation cleanly"
        );
        crate::hyper_draw::pixels(device, queue, &depth_tex).unwrap()
    };

    let mixed_depth = render_depth(&mut mixed);
    let opaque_depth = render_depth(&mut opaque_only);
    let cutout_depth = render_depth(&mut cutout_only);
    assert!(
        opaque_depth
            .chunks_exact(4)
            .any(|b| f32::from_le_bytes(b.try_into().unwrap()) < 1.0),
        "shadow pass must write covered depth texels"
    );
    assert_ne!(mixed_depth, opaque_depth);
    assert_eq!(opaque_depth, cutout_depth);
}

#[test]
fn downsample_matches_image_thumbnail_across_edge_dimensions() {
    for (w, h) in [
        (512u32, 512u32),
        (512, 256),
        (128, 16),
        (4, 4),
        (16, 1),
        (1, 16),
        (13, 7),
        (2, 2),
        (1, 1),
    ] {
        let raw: Vec<u8> = (0..(w * h * 4) as usize)
            .map(|i| (i.wrapping_mul(131) ^ (i >> 3)) as u8)
            .collect();
        let mut ref_img = image::RgbaImage::from_raw(w, h, raw.clone()).unwrap();
        let levels = w.max(h).ilog2() + 1;
        let mut scratch = Vec::new();
        let mut cw = w;
        let mut ch = h;
        for level in 0..levels {
            let cur_bytes: &[u8] = if level == 0 {
                &raw
            } else {
                &scratch[..(cw * ch * 4) as usize]
            };
            assert_eq!(cur_bytes, ref_img.as_raw(), "mismatch ({w}x{h}) level={level}");
            if level + 1 < levels {
                let nw = (cw / 2).max(1);
                let nh = (ch / 2).max(1);
                let needed = (nw * nh * 4) as usize;
                let ok = if level == 0 {
                    scratch.resize(needed, 0);
                    downsample_thumbnail_exact(&raw, cw, ch, &mut scratch[..needed])
                } else {
                    downsample_thumbnail_in_place(&mut scratch, cw, ch)
                };
                if ok {
                    ref_img = image::imageops::thumbnail(&ref_img, nw, nh);
                } else {
                    // Odd dimensions intentionally fall back to image::imageops::thumbnail.
                    assert!(cw & 1 == 1 || ch & 1 == 1);
                    break;
                }
                cw = nw;
                ch = nh;
            }
        }
    }
}

#[test]
fn streaming_bounded_handles_missing_and_oversized_and_errors() {
    // 1. Oversized item (> budget) must stream solo without deadlocking.
    let sizes = [10usize, 100, 10, 50, 10];
    let mut out = Vec::new();
    stream_bounded(
        sizes.len(),
        32,
        |idx, win| {
            let Some(res) = win.reserve(idx, sizes[idx]) else {
                return Ok(None);
            };
            Ok(Some((res.defuse(), (idx, sizes[idx]))))
        },
        |_idx, item| {
            out.push(item);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(out, vec![(0, 10), (1, 100), (2, 10), (3, 50), (4, 10)]);

    // 2. Worker error must abort cleanly without deadlocking main thread.
    let err = stream_bounded(
        8,
        64,
        |idx, win| {
            if idx == 2 {
                return Err("boom".into());
            }
            let Some(res) = win.reserve(idx, 8) else {
                return Ok(None);
            };
            Ok(Some((res.defuse(), idx)))
        },
        |_idx, _item| Ok(()),
    );
    assert_eq!(err.unwrap_err(), "boom");
}

#[test]
fn streaming_bounded_aborts_workers_on_consumer_panic() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let entered = AtomicUsize::new(0);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            stream_bounded(
                32,
                1,
                |idx, win| {
                    entered.fetch_add(1, Ordering::Relaxed);
                    // Exhaust the 1-byte budget so sibling workers block inside reserve().
                    let Some(res) = win.reserve(idx, 10) else {
                        return Ok(None);
                    };
                    Ok(Some((res.defuse(), idx)))
                },
                |_idx, _item| {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
                    while entered.load(Ordering::Relaxed) < 2
                        && std::time::Instant::now() < deadline
                    {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    panic!("consumer boom");
                },
            )
        }));
        let _ = tx.send(outcome.is_err());
    });
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("stream_bounded deadlocked after consumer panic"),
        true
    );
}
