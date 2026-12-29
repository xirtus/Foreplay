// SPDX-License-Identifier: MPL-2.0
//! Verification tests for Rays House pass fusion, debug error-scope gating,
//! multi-workgroup parallel `Haar-NRC` / `Sun-NRC` training, and zero-alloc
//! $O(N)$ `sync_scene_from_unified`.

use bevy_math::{Mat4, Vec3};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::clustered_lighting::ClusteredLight3D;
use foreplay_render::gpu_scratch::read_mapped_bytes;
use foreplay_render::multimesh_indirect::{AffineTransform3x4, MultiMesh3D, MultiMeshLodDesc};
use foreplay_render::rays_house::denoiser::MicroSssParams;
use foreplay_render::rays_house::haar_nrc::{
    HaarNrcEngine, NRC_B1_OFFSET, NRC_H1_DIM, NRC_INPUT_DIM, NRC_TOTAL_PARAMS, NRC_W1_OFFSET,
    NrcQueryVertex, NrcTrainingSample, WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE, pack_mlp_fp16,
    unpack_mlp_fp16,
};
use foreplay_render::rays_house::pipeline::RayPipeline;
use foreplay_render::rays_house::scene_contract::INVALID_LIGHT_SLOT;
use foreplay_render::rays_house::sun_nrc::WGSL_SUN_NRC_HASH_UPDATE;
use foreplay_render::rays_house::{INSTANCE_FLAG_LEANS, RayBackendKind, RaysHouseSurface};
use foreplay_render::unified_pipeline::{
    UnifiedDrawExtras, UnifiedMultiMeshDraw, UnifiedPipelineConfig, UnifiedRayConfig,
    UnifiedRenderFrameInput,
};
use foreplay_render::wgpu_backend::{HardwareDrawItem3D, WgpuRenderDevice};
use wgpu::util::DeviceExt;

fn build_synthetic_surfaces(w: u32, h: u32) -> Vec<RaysHouseSurface> {
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f32 / w.max(1) as f32 - 0.5) * 4.0;
            let fz = (y as f32 / h.max(1) as f32 - 0.5) * 4.0;
            out.push(RaysHouseSurface {
                pos_depth: [fx, 0.0, fz, 3.5 + 0.1 * fx.abs()],
                normal_roughness: [0.0, 1.0, 0.0, 0.55],
                albedo_metallic: [0.78, 0.72, 0.66, 0.0],
                motion_flags_id: [0.0, 0.0, 0.0, 0.0],
            });
        }
    }
    out
}

fn make_full_stack_input(w: u32, h: u32, cam: PerspectiveCamera3D, frame_index: u32) -> UnifiedRenderFrameInput {
    let floor = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
            * Mat4::from_scale(Vec3::new(8.0, 0.2, 8.0)),
        [0.85, 0.82, 0.78, 1.0],
        0.65,
        0.0,
    );
    let red_wall = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(-1.8, 0.8, 0.0))
            * Mat4::from_scale(Vec3::new(0.3, 2.6, 6.0)),
        [0.92, 0.12, 0.10, 1.0],
        0.7,
        0.0,
    );
    let pillar = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(0.6, 0.6, -0.4))
            * Mat4::from_scale(Vec3::new(0.6, 1.8, 0.6)),
        [0.35, 0.55, 0.85, 1.0],
        0.45,
        0.1,
    );

    let mut input = UnifiedRenderFrameInput::new(w, h, cam);
    input.draw_items = vec![floor, red_wall, pillar];
    input.draw_item_extras = vec![
        UnifiedDrawExtras {
            stable_instance_id: Some(100),
            ..Default::default()
        },
        UnifiedDrawExtras {
            stable_instance_id: Some(101),
            ..Default::default()
        },
        UnifiedDrawExtras {
            stable_instance_id: Some(102),
            ..Default::default()
        },
    ];
    input.lights = vec![
        ClusteredLight3D::directional(
            Vec3::new(-0.55, -0.78, -0.28).normalize().to_array(),
            [1.0, 0.95, 0.88],
            6.0,
            false,
        ),
        ClusteredLight3D::point([1.5, 2.4, 1.2], [0.4, 0.65, 1.0], 5.0, 10.0, false),
    ];

    let mut cfg = UnifiedPipelineConfig::default();
    cfg.frame_index = frame_index;
    cfg.enable_occlusion_culling = false;
    cfg.enable_decals = false;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_taa = false;
    cfg.scene.gi.ambient_energy = 0.04;
    cfg.rays = UnifiedRayConfig {
        enable_rt_shadows: true,
        enable_restir_di: true,
        enable_rt_gi_bounce: true,
        enable_restir_pg: true,
        enable_haar_nrc: true,
        enable_foreplay_denoiser: true,
        enable_foreplay_sr: true,
        trace_resolution_scale: 0.5,
        backend: RayBackendKind::ComputeCwbvh8,
        ..Default::default()
    };
    input.config = cfg;
    input
}

#[test]
fn rays_house_fused_single_encoder_single_pass_and_zero_steady_alloc() {
    let dev = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev.device().zip(dev.queue()) else {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    };
    if !dev.is_hardware_accelerated() {
        return;
    }

    let w = 64u32;
    let h = 48u32;
    let n_px = (w as usize) * (h as usize);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 4.8), 55.0, w as f32 / h as f32);
    cam.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

    let surfaces = build_synthetic_surfaces(w, h);
    let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fusion_test_surf"),
        contents: bytemuck::cast_slice(&surfaces),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fusion_test_decal"),
        contents: &vec![0u8; n_px * 64],
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hdr_bytes = (n_px * 16) as u64;
    let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fusion_test_hdr"),
        size: hdr_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fusion_test_final_tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut pipe = RayPipeline::new();
    pipe.set_sun_nrc_enabled(true);
    pipe.set_micro_sss_params(MicroSssParams::portrait_and_snow_preset(0.8));

    // Warm up frames 0..=2 (covers LightTree build on frame 0, Sun-NRC warmup + blend on frame 1+,
    // and both ping-pong parity frames).
    for frame in 0..=2u32 {
        let input = make_full_stack_input(w, h, cam, frame);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("fused execute_pre_tonemap warmup");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "frame {frame} validation error: {err:?}");

        let stats = pipe.last_frame_fusion_stats();
        assert_eq!(stats.command_encoders, 1, "frame {frame} must use 1 encoder");
        assert_eq!(stats.compute_passes, 1, "frame {frame} must fuse into 1 pass");
        assert_eq!(stats.queue_submits, 1, "frame {frame} must submit once");
        assert!(
            stats.dispatches >= 18,
            "full M2+M3+HaarNRC+SunNRC+Denoiser+MicroSSS+SR+Blit should fuse >= 18 dispatches, got {}",
            stats.dispatches
        );
        assert!(out.sun_nrc_enabled && out.micro_sss_active);
    }

    // Steady-state frames 3..=5: verify 1 encoder, 1 pass, 1 submit, 0 pool allocs, 0 HAL leaks.
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let pool_before = pipe.metrics();
    let hal_before = device.get_internal_counters().hal;
    let (buf_before, tex_before, bg_before) = (
        hal_before.buffers.read(),
        hal_before.textures.read(),
        hal_before.bind_groups.read(),
    );

    let mut steady_bg_rebuilds = 0u64;
    for frame in 3..=5u32 {
        let input = make_full_stack_input(w, h, cam, frame);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x1111_2222,
                0x3333_4444,
            )
            .expect("fused execute_pre_tonemap steady");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "steady frame {frame} validation error: {err:?}");

        let stats = pipe.last_frame_fusion_stats();
        assert_eq!(stats.command_encoders, 1);
        assert_eq!(stats.compute_passes, 1);
        assert_eq!(stats.queue_submits, 1);
        assert!(stats.dispatches >= 20);
        steady_bg_rebuilds += out.bind_group_rebuilds;
    }

    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let pool_delta = pipe.metrics().delta_since(pool_before);
    assert_eq!(
        (
            pool_delta.textures_created,
            pool_delta.buffers_created,
            pool_delta.bind_groups_created,
            pool_delta.buffer_bytes_allocated,
        ),
        (0, 0, 0, 0),
        "steady-state fused frames must allocate 0 pool resources: {pool_delta:?}"
    );
    assert_eq!(
        steady_bg_rebuilds, 0,
        "steady-state fused frames must trigger 0 bind-group rebuilds"
    );

    let hal_after = device.get_internal_counters().hal;
    assert_eq!(
        hal_after.buffers.read() - buf_before,
        0,
        "steady-state fused frames must allocate 0 persistent HAL buffers"
    );
    assert_eq!(
        hal_after.textures.read() - tex_before,
        0,
        "steady-state fused frames must allocate 0 persistent HAL textures"
    );
    assert_eq!(
        hal_after.bind_groups.read() - bg_before,
        0,
        "steady-state fused frames must allocate 0 persistent HAL bind groups"
    );

    // Verify HDR output is valid, finite, and non-empty.
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fusion_test_rb"),
        size: hdr_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fusion_test_rb_enc"),
    });
    enc.copy_buffer_to_buffer(&full_hdr_stor_buf, 0, &rb, 0, hdr_bytes);
    queue.submit(Some(enc.finish()));
    let raw = read_mapped_bytes(device, &rb, hdr_bytes as usize).expect("readback hdr");
    let hdr: &[[f32; 4]] = bytemuck::cast_slice(&raw);
    assert_eq!(hdr.len(), n_px);
    assert!(
        hdr.iter().all(|px| px.iter().all(|c| c.is_finite())),
        "fused HDR output must contain zero NaNs or infinities"
    );
    let max_rgb = hdr
        .iter()
        .fold(0.0_f32, |acc, px| acc.max(px[0]).max(px[1]).max(px[2]));
    assert!(
        max_rgb > 0.05,
        "fused HDR output must contain lit radiance, max_rgb={max_rgb}"
    );
}

#[test]
fn rays_house_gpu_marks_populates_per_stage_timestamps_in_single_encoder() {
    let dev = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev.device().zip(dev.queue()) else {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    };
    if !dev.is_hardware_accelerated() {
        return;
    }

    let w = 64u32;
    let h = 48u32;
    let n_px = (w as usize) * (h as usize);
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.2, 4.8), 55.0, w as f32 / h as f32);
    cam.look_at(Vec3::ZERO, Vec3::Y);

    let surfaces = build_synthetic_surfaces(w, h);
    let full_surface_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("marks_test_surf"),
        contents: bytemuck::cast_slice(&surfaces),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let full_decal_surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("marks_test_decal"),
        contents: &vec![0u8; n_px * 64],
        usage: wgpu::BufferUsages::STORAGE,
    });
    let full_hdr_stor_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("marks_test_hdr"),
        size: (n_px * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let final_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("marks_test_final_tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let final_view = final_hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut pipe = RayPipeline::new();
    let marks_on = pipe.set_gpu_marks(device, true);

    for frame in 0..2u32 {
        let input = make_full_stack_input(w, h, cam, frame);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _ = pipe
            .execute_pre_tonemap(
                &dev,
                device,
                queue,
                &input,
                &cam,
                [0.0, 0.0],
                &full_surface_buf,
                &full_decal_surf_buf,
                &full_hdr_stor_buf,
                &final_view,
                0x5555_6666,
                0x7777_8888,
            )
            .expect("marked execute_pre_tonemap");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "marked frame {frame} validation error: {err:?}");

        let stats = pipe.last_frame_fusion_stats();
        assert_eq!(stats.command_encoders, 1);
        assert_eq!(stats.queue_submits, 1);
        if marks_on {
            assert!(
                stats.compute_passes > 1,
                "gpu_marks path splits passes for encoder timestamps"
            );
        } else {
            assert_eq!(stats.compute_passes, 1);
        }
    }

    if marks_on {
        let frame_marks = pipe
            .read_gpu_marks(device, queue)
            .expect("read_gpu_marks must return populated timestamps");
        assert_eq!(frame_marks.dropped, 0, "no timestamp mark slots may overflow");
        assert!(
            frame_marks.total_ms.is_finite() && frame_marks.total_ms >= 0.0,
            "total_ms must be finite non-negative: {}",
            frame_marks.total_ms
        );
        let names: Vec<&str> = frame_marks.stages.iter().map(|s| s.name).collect();
        for want in [
            "prep_primary",
            "m2_visibility",
            "m3_bounce_trace",
            "nrc_train",
            "denoiser_unet",
            "blit_final",
        ] {
            assert!(
                names.contains(&want),
                "missing GPU timestamp stage '{want}' in {names:?}"
            );
        }
    }
}

#[test]
fn haar_nrc_parallel_multi_wg_training_converges_and_validates_in_naga() {
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    for (name, src) in [
        (
            "WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE",
            WGSL_HAAR_NRC_TRAIN_PARALLEL_COMPUTE,
        ),
        ("WGSL_SUN_NRC_HASH_UPDATE", WGSL_SUN_NRC_HASH_UPDATE),
    ] {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed Naga parse: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed Naga validation: {e:?}"));
    }

    let dev = WgpuRenderDevice::new_or_fallback();

    // 1. Pre-frame hash isolation (zero target leak across multi-WG dispatch boundary).
    let mut iso = HaarNrcEngine::default_with_ambient([0.1, 0.1, 0.1]);
    iso.config.l2_reg = 0.0;
    iso.weights_sgd = unpack_mlp_fp16(&pack_mlp_fp16(&iso.weights_sgd), NRC_TOTAL_PARAMS);
    iso.weights_ema = iso.weights_sgd.clone();
    let w1_before = iso.weights_sgd[NRC_W1_OFFSET..NRC_B1_OFFSET].to_vec();
    let iso_samples: Vec<NrcTrainingSample> = (0..128)
        .map(|i| NrcTrainingSample {
            pos_weight: [(i % 16) as f32 * 0.3, 0.5, (i / 16) as f32 * 0.3, 1.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
            target_radiance: [16.0, 12.0, 8.0, 1.0],
        })
        .collect();
    let _ = iso.train_online_frame(&dev, &iso_samples);
    for j in 0..NRC_H1_DIM {
        for i in 0..12 {
            let idx = j * NRC_INPUT_DIM + i;
            assert_eq!(
                iso.weights_sgd[NRC_W1_OFFSET + idx],
                w1_before[idx],
                "Multi-WG Haar-NRC target leaked into W1[{j},{i}] on frame 1"
            );
        }
    }

    // 2. Multi-workgroup convergence (256 samples = 4 workgroups x 64 threads).
    let mut engine = HaarNrcEngine::default_with_ambient([0.12, 0.16, 0.22]);
    let samples: Vec<NrcTrainingSample> = (0..256)
        .map(|i| {
            let x = ((i % 16) as f32 - 7.5) * 0.25;
            let z = ((i / 16) as f32 - 7.5) * 0.25;
            NrcTrainingSample {
                pos_weight: [x, 0.5, z, 1.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.5],
                target_radiance: [1.35 + 0.08 * x.abs(), 0.85, 0.42, 1.0],
            }
        })
        .collect();

    let rmse_before = engine.compute_rmse(&samples);
    let mut last_receipt = None;
    for _ in 0..24 {
        last_receipt = Some(engine.train_online_frame(&dev, &samples));
    }
    let receipt = last_receipt.unwrap();
    assert!(
        receipt.train_rmse.is_finite() && receipt.train_rmse < rmse_before * 0.5,
        "Multi-WG Haar-NRC training must cut RMSE >50%: before={rmse_before}, after={}",
        receipt.train_rmse
    );
    assert!(
        engine
            .weights_sgd
            .iter()
            .chain(engine.weights_ema.iter())
            .all(|w| w.is_finite()),
        "All Haar-NRC SGD & EMA weights must remain finite"
    );

    let inf = engine.infer_batch(
        &dev,
        &[
            NrcQueryVertex {
                pos_depth: [0.0, 0.5, 0.0, 2.5],
                normal_roughness: [0.0, 1.0, 0.0, 0.5],
            },
            NrcQueryVertex {
                pos_depth: [11.0, 1.0, 11.0, 10.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.5],
            },
        ],
    );
    assert_eq!(inf.len(), 2);
    assert!(inf[0][3] > 0.7 && inf[0][0] > 0.8, "warm region: {:?}", inf[0]);
    assert!(inf[1][3] < 0.05 && inf[1][2] > 0.05, "cold fallback: {:?}", inf[1]);
}

#[test]
fn sync_scene_from_unified_steady_state_no_spurious_rebuilds() {
    let mut pipe = RayPipeline::new();
    let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 8.0), 55.0, 1.0);
    let mut input = UnifiedRenderFrameInput::new(64, 64, cam);

    for i in 0..128u64 {
        let x = (i % 16) as f32 * 1.2 - 9.0;
        let z = (i / 16) as f32 * 1.2 - 4.5;
        input.draw_items.push(HardwareDrawItem3D::new_cube(
            0.5,
            Mat4::from_translation(Vec3::new(x, 0.25, z)),
            [0.7, 0.75, 0.8, 1.0],
            0.5,
            0.0,
        ));
        input.draw_item_extras.push(UnifiedDrawExtras {
            stable_instance_id: Some(1000 + i),
            instance_flags: if i % 8 == 0 { INSTANCE_FLAG_LEANS } else { 0 },
            ..Default::default()
        });
    }

    let mut mm = MultiMesh3D::new(16, vec![MultiMeshLodDesc::new(36, 0, 0, 100.0)]);
    for i in 0..16usize {
        mm.set_instance(
            i,
            AffineTransform3x4::from_translation(Vec3::new(i as f32 * 0.6, 1.0, -6.0)),
            [0.2, 0.8, 0.3, 1.0],
            [0.0; 4],
        );
    }
    input.multimeshes = vec![UnifiedMultiMeshDraw::new_cube_instances(0.4, mm)];

    for l in 0..8usize {
        input.lights.push(ClusteredLight3D::point(
            [l as f32 - 3.5, 4.0, 0.0],
            [1.0, 0.9, 0.8],
            6.0,
            12.0,
            false,
        ));
    }

    let v0 = pipe.sync_scene_from_unified(&input);
    assert!(v0.structure_version.0 > 0);
    assert!(v0.light_version.0 > 0);

    // 10 repeated identical steady-state calls must produce zero spurious version bumps.
    for _ in 0..10 {
        let v_steady = pipe.sync_scene_from_unified(&input);
        assert_eq!(
            v_steady, v0,
            "steady-state sync_scene_from_unified must not bump dirty versions"
        );
    }

    // Moving a leaning draw item (flags unchanged) bumps TransformVersion only, never StructureVersion.
    input.draw_items[16].model_matrix = Mat4::from_translation(Vec3::new(2.25, 0.25, 1.5));
    let v_xf = pipe.sync_scene_from_unified(&input);
    assert_eq!(v_xf.structure_version, v0.structure_version);
    assert!(v_xf.transform_version > v0.transform_version);
    assert_eq!(v_xf.light_version, v0.light_version);

    // Moving a non-leaning draw item acquires GPU_INSTANCE_MOVING_CASTER on the first move,
    // and moving it again keeps StructureVersion unchanged while bumping TransformVersion.
    input.draw_items[17].model_matrix = Mat4::from_translation(Vec3::new(2.50, 0.25, 1.5));
    let v_move1 = pipe.sync_scene_from_unified(&input);
    input.draw_items[17].model_matrix = Mat4::from_translation(Vec3::new(2.75, 0.25, 1.5));
    let v_move2 = pipe.sync_scene_from_unified(&input);
    assert_eq!(v_move2.structure_version, v_move1.structure_version);
    assert!(v_move2.transform_version > v_move1.transform_version);
    assert_eq!(v_move2.light_version, v_move1.light_version);

    // Removing draw items, shrinking multimeshes, and removing lights cleanly updates contract & LightRemap.
    input.draw_items.truncate(120);
    input.draw_item_extras.truncate(120);
    input.multimeshes.clear();
    input.lights.truncate(6);
    let v_del = pipe.sync_scene_from_unified(&input);
    assert!(v_del.structure_version > v_xf.structure_version);
    assert!(v_del.light_version > v_xf.light_version);
    assert_eq!(pipe.contract().light_remap().curr_ids.len(), 6);
    assert_eq!(pipe.contract().light_remap().translate_light_index[6], INVALID_LIGHT_SLOT);

    // Follow-up steady sync after deletion stays clean.
    assert_eq!(pipe.sync_scene_from_unified(&input), v_del);
}
