// SPDX-License-Identifier: MPL-2.0
//! Verification and performance regression tests for:
//! 1. `GpuStagingRing` (triple-buffered `FrameUploadArena` -> single coalesced `queue.write_buffer` + blit,
//!    4-byte alignment padding, FNV-1a dedup, overflow fallback, and `UnifiedSceneRenderer` integration).
//! 2. `GroundDeformField` (O(1) converged `step_recovery`, partial dirty Z-row uploads `<= 64 KiB`,
//!    in-place `recenter_if_needed` exact parity across all shift directions, `cells()` / `sample_cpu`
//!    agreement, and height-mass conservation).

use std::collections::HashMap;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::clustered_lighting::ClusteredLight3D;
use foreplay_render::gpu_scratch::{GpuBufferPool, GpuStagingRing, read_mapped_bytes};
use foreplay_render::mst_ground_system::{
    GROUND_DEFORM_CELL_COUNT, GROUND_DEFORM_GRID_DIM, GroundDeformField,
};
use foreplay_render::unified_pipeline::{
    UnifiedReadbackMode, UnifiedRenderFrameInput, UnifiedSceneRenderer,
};
use foreplay_render::wgpu_backend::{HardwareDrawItem3D, WgpuRenderDevice};

fn readback_pool_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &GpuBufferPool,
    key: &str,
    byte_len: usize,
) -> Vec<u8> {
    let aligned_len = ((byte_len + 3) & !3).max(4);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging_ring_test_readback"),
        size: aligned_len as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("staging_ring_test_readback_enc"),
    });
    enc.copy_buffer_to_buffer(pool.buffer(key), 0, &staging, 0, aligned_len as u64);
    queue.submit(Some(enc.finish()));
    read_mapped_bytes(device, &staging, aligned_len).expect("readback must succeed")
}

fn naive_shift_cells(before: &[[f32; 4]], shift_x: isize, shift_z: isize) -> Vec<[f32; 4]> {
    let dim = GROUND_DEFORM_GRID_DIM as isize;
    let mut next = vec![[0.0_f32, 0.0, 0.0, 600.0]; GROUND_DEFORM_CELL_COUNT];
    for nz in 0..dim {
        let oz = nz + shift_z;
        if oz < 0 || oz >= dim {
            continue;
        }
        for nx in 0..dim {
            let ox = nx + shift_x;
            if ox < 0 || ox >= dim {
                continue;
            }
            next[(nz * dim + nx) as usize] = before[(oz * dim + ox) as usize];
        }
    }
    next
}

#[test]
fn gpu_staging_ring_alignment_wraparound_readback_dedup_and_overflow() {
    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    };

    let mut ring = GpuStagingRing::with_slot_capacity(1024);
    let mut pool = GpuBufferPool::new();
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;

    // 1. Six frames = 2 complete triple-buffer slot wraparounds with odd-byte payloads.
    let specs: [(&'static str, usize); 5] = [
        ("odd_1", 1),
        ("odd_3", 3),
        ("odd_7", 7),
        ("odd_13", 13),
        ("odd_255", 255),
    ];
    let expected_aligned_total: usize = specs.iter().map(|(_, n)| (n + 3) & !3).sum();
    assert_eq!(expected_aligned_total, 4 + 4 + 8 + 16 + 256);

    for frame in 0..6usize {
        ring.begin_frame();
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
        for (idx, &(key, len)) in specs.iter().enumerate() {
            let bytes: Vec<u8> = (0..len)
                .map(|k| (((frame * 37 + idx * 19 + k * 7) % 251) + 1) as u8)
                .collect();
            let staged = ring.stage_pool_bytes(&mut pool, device, queue, key, &bytes, usage);
            assert!(staged, "frame {frame} key {key} must fit in 1024 B slot");
            payloads.push(bytes);
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("staging_ring_odd_bytes_flush"),
        });
        let flush = ring.flush(device, queue, &pool, &mut encoder);
        queue.submit(Some(encoder.finish()));
        assert!(
            pollster::block_on(scope.pop()).is_none(),
            "frame {frame} staging flush must produce zero WebGPU validation errors"
        );

        assert_eq!(flush.slot_index, (frame + 1) % 3);
        assert_eq!(flush.copies_emitted, specs.len());
        assert_eq!(flush.bytes_uploaded, expected_aligned_total);
        assert_eq!(flush.overflow_fallbacks, 0);
        assert_eq!(ring.last_flush_stats(), flush);

        for ((key, len), expected) in specs.iter().zip(&payloads) {
            let aligned = (len + 3) & !3;
            let got = readback_pool_buffer(device, queue, &pool, key, aligned);
            assert_eq!(
                &got[..*len],
                expected.as_slice(),
                "frame {frame} key {key} payload mismatch"
            );
            assert!(
                got[*len..aligned].iter().all(|&b| b == 0),
                "frame {frame} key {key} trailing alignment padding must be zeroed"
            );
        }
    }

    // 2. FNV-1a dedup skips unchanged buffers and re-uploads on mutation or growth.
    let mut dedup_cache: HashMap<&'static str, (usize, u64)> = HashMap::new();
    let dedup_a_v1: Vec<u8> = (0..17u8).map(|i| i.wrapping_mul(3).wrapping_add(5)).collect();
    let dedup_b_v1: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(11).wrapping_add(1)).collect();

    ring.begin_frame();
    assert!(ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_a",
        &dedup_a_v1,
        usage,
        &mut dedup_cache,
    ));
    assert!(ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_b",
        &dedup_b_v1,
        usage,
        &mut dedup_cache,
    ));
    let mut enc = device.create_command_encoder(&Default::default());
    let f_dedup1 = ring.flush(device, queue, &pool, &mut enc);
    queue.submit(Some(enc.finish()));
    assert_eq!(f_dedup1.copies_emitted, 2);
    assert_eq!(f_dedup1.bytes_uploaded, 20 + 64);

    // Unchanged frame must stage 0 copies and upload 0 bytes.
    ring.begin_frame();
    assert!(!ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_a",
        &dedup_a_v1,
        usage,
        &mut dedup_cache,
    ));
    assert!(!ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_b",
        &dedup_b_v1,
        usage,
        &mut dedup_cache,
    ));
    let mut enc = device.create_command_encoder(&Default::default());
    let f_dedup2 = ring.flush(device, queue, &pool, &mut enc);
    queue.submit(Some(enc.finish()));
    assert_eq!(f_dedup2.copies_emitted, 0);
    assert_eq!(f_dedup2.bytes_uploaded, 0);

    // Mutate 1 byte in dedup_a while keeping dedup_b identical.
    let mut dedup_a_v2 = dedup_a_v1.clone();
    dedup_a_v2[16] ^= 0x5A;
    ring.begin_frame();
    assert!(ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_a",
        &dedup_a_v2,
        usage,
        &mut dedup_cache,
    ));
    assert!(!ring.stage_pool_bytes_dedup(
        &mut pool,
        device,
        queue,
        "dedup_b",
        &dedup_b_v1,
        usage,
        &mut dedup_cache,
    ));
    let mut enc = device.create_command_encoder(&Default::default());
    let f_dedup3 = ring.flush(device, queue, &pool, &mut enc);
    queue.submit(Some(enc.finish()));
    assert_eq!(f_dedup3.copies_emitted, 1);
    assert_eq!(f_dedup3.bytes_uploaded, 20);
    let got_a = readback_pool_buffer(device, queue, &pool, "dedup_a", 20);
    assert_eq!(&got_a[..17], dedup_a_v2.as_slice());
    assert_eq!(&got_a[17..20], &[0, 0, 0]);

    // 3. Overflow fallback cleanly handles payloads exceeding the 1024 B slot capacity (both aligned and odd-sized).
    let small_ok: Vec<u8> = (0..16u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
    let big_even: Vec<u8> = (0..1500usize).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
    let big_odd: Vec<u8> = (0..1503usize).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();

    ring.begin_frame();
    assert!(ring.stage_pool_bytes(&mut pool, device, queue, "small_ok", &small_ok, usage));
    assert!(!ring.stage_pool_bytes(
        &mut pool,
        device,
        queue,
        "big_overflow",
        &big_even,
        usage,
    ));
    assert!(!ring.stage_pool_bytes(
        &mut pool,
        device,
        queue,
        "big_odd_overflow",
        &big_odd,
        usage,
    ));

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("staging_ring_overflow_flush"),
    });
    let f_over = ring.flush(device, queue, &pool, &mut enc);
    queue.submit(Some(enc.finish()));
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "overflow fallback + staged copy must produce zero WebGPU validation errors"
    );
    assert_eq!(f_over.copies_emitted, 1);
    assert_eq!(f_over.bytes_uploaded, 16);
    assert_eq!(f_over.overflow_fallbacks, 2);
    assert_eq!(ring.stats().overflow_fallbacks, 2);

    assert_eq!(
        readback_pool_buffer(device, queue, &pool, "small_ok", 16),
        small_ok
    );
    assert_eq!(
        readback_pool_buffer(device, queue, &pool, "big_overflow", 1500),
        big_even
    );
    let got_big_odd = readback_pool_buffer(device, queue, &pool, "big_odd_overflow", 1504);
    assert_eq!(&got_big_odd[..1503], big_odd.as_slice());
    assert_eq!(got_big_odd[1503], 0);

    // 4. Same-key staged write followed by overflow fallback in the same frame must NOT
    // be overwritten by stale pending_copies during flush().
    let stale_small = vec![0x11u8; 32];
    let newer_big = vec![0xEEu8; 1200];
    ring.begin_frame();
    assert!(ring.stage_pool_bytes(&mut pool, device, queue, "same_key", &stale_small, usage));
    assert!(!ring.stage_pool_bytes(&mut pool, device, queue, "same_key", &newer_big, usage));
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("staging_ring_same_key_overflow_flush"),
    });
    let f_same = ring.flush(device, queue, &pool, &mut enc);
    queue.submit(Some(enc.finish()));
    assert_eq!(f_same.copies_emitted, 0, "evicted stale staged copy must not emit");
    assert_eq!(
        readback_pool_buffer(device, queue, &pool, "same_key", 1200),
        newer_big
    );
}

#[test]
fn unified_scene_renderer_coalesces_uploads_via_staging_ring() {
    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    if !dev_wrap.is_hardware_accelerated() {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    }

    let mut renderer = UnifiedSceneRenderer::new(Some(&dev_wrap));
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 55.0, 1.0);
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let mut input = UnifiedRenderFrameInput::new(32, 32, cam);
    input.draw_items = vec![HardwareDrawItem3D::new_cube(
        1.2,
        Mat4::IDENTITY,
        [0.8, 0.5, 0.3, 1.0],
        0.4,
        0.1,
    )];
    input.lights = vec![ClusteredLight3D::directional(
        [0.3, -1.0, 0.2],
        [1.0; 3],
        2.5,
        false,
    )];
    input.config.apply_zero_copy_shared_content_policy();
    input.config.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;

    // Frame 1: stages all steady-state uniforms/storage buffers into slot 1 in one coalesced flush.
    let _ = renderer
        .render_frame_zero_copy(Some(&dev_wrap), &input, None)
        .expect("frame 1");
    let f1 = renderer.last_staging_flush_stats();
    assert_eq!(f1.slot_index, 1);
    assert!(f1.bytes_uploaded > 0 && f1.copies_emitted >= 8);
    assert_eq!(f1.overflow_fallbacks, 0);

    // Frame 2: identical scene hits dedup cache -> 0 staged copies, 0 bytes uploaded, slot 2.
    let _ = renderer
        .render_frame_zero_copy(Some(&dev_wrap), &input, None)
        .expect("frame 2");
    let f2 = renderer.last_staging_flush_stats();
    assert_eq!(f2.slot_index, 2);
    assert_eq!(f2.copies_emitted, 0);
    assert_eq!(f2.bytes_uploaded, 0);

    // Frame 3: advancing frame_index mutates only `u_direct_global` -> 1 coalesced copy in slot 0.
    input.config.frame_index = 1;
    let _ = renderer
        .render_frame_zero_copy(Some(&dev_wrap), &input, None)
        .expect("frame 3");
    let f3 = renderer.last_staging_flush_stats();
    assert_eq!(f3.slot_index, 0);
    assert_eq!(f3.copies_emitted, 1);
    assert!(f3.bytes_uploaded > 0);

    // Frame 4: wraps cleanly back to slot 1.
    input.config.frame_index = 2;
    let _ = renderer
        .render_frame_zero_copy(Some(&dev_wrap), &input, None)
        .expect("frame 4");
    let f4 = renderer.last_staging_flush_stats();
    assert_eq!(f4.slot_index, 1);
    assert_eq!(f4.copies_emitted, 1);
}

#[test]
fn ground_deform_field_o1_steady_state_partial_upload_recenter_and_mass_conservation() {
    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    };

    let mut field = GroundDeformField::new(device, queue, [-32.0, -32.0], [64.0, 64.0]);
    assert!(!field.is_dirty(), "new() must upload and clear dirty flag");
    assert_eq!(
        field.last_upload_bytes(),
        GROUND_DEFORM_CELL_COUNT * 8,
        "initial upload must populate the full 256x256 Rgba16Float texture"
    );

    // 1. Single footprint: mass conservation, cells() == sample_cpu(), partial dirty-row upload <= 64 KiB.
    let mass_before = field.total_height_mass();
    let displaced = field.stamp_footprint(0.0, 0.0, 0.75, 0.14, [2.0, 0.5], true);
    assert!(displaced > 0.2);
    assert!(field.is_dirty());

    let mass_after = field.total_height_mass();
    assert!(
        (mass_after - mass_before).abs() < 1e-4,
        "footprint stamp must conserve height mass (before={mass_before}, after={mass_after})"
    );

    // Verify zero-copy `cells()` matches `sample_cpu` at exact grid sample locations.
    let dim = GROUND_DEFORM_GRID_DIM as usize;
    let origin = field.origin_xz();
    let size = field.size_xz();
    let max_i = (GROUND_DEFORM_GRID_DIM - 1) as f32;
    for &(gx, gz) in &[(0usize, 0usize), (128, 128), (132, 128), (124, 130), (255, 255)] {
        let wx = origin[0] + size[0] * (gx as f32) / max_i;
        let wz = origin[1] + size[1] * (gz as f32) / max_i;
        let sampled = field.sample_cpu(wx, wz);
        let direct = field.cells()[gz * dim + gx];
        for ch in 0..4 {
            assert!(
                (sampled[ch] - direct[ch]).abs() < 1e-6,
                "cells()[{gz},{gx}][{ch}]={} != sample_cpu={}",
                direct[ch],
                sampled[ch]
            );
        }
    }

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    assert!(field.upload_if_dirty(queue));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "partial row write_texture must pass WebGPU validation"
    );
    assert!(
        field.last_upload_bytes() > 0 && field.last_upload_bytes() <= 64 * 1024,
        "single footprint partial upload must be <= 64 KiB, got {} B",
        field.last_upload_bytes()
    );
    assert!(!field.is_dirty());

    // `clear_dirty()` suppresses upload without mutating CPU cells.
    let _ = field.stamp_footprint(4.0, -3.0, 0.5, 0.10, [0.0, 1.0], false);
    assert!(field.is_dirty());
    field.clear_dirty();
    assert!(!field.is_dirty());
    assert!(!field.upload_if_dirty(queue));

    // 2. Drive stamped footprints to full convergence, flush once, then assert O(1) steady-state!
    for _ in 0..160 {
        field.step_recovery(5.0, 0.0, 0.0);
    }
    let _ = field.upload_if_dirty(queue);
    assert!(!field.is_dirty());

    let t0 = Instant::now();
    let mut steady_uploads = 0usize;
    for _ in 0..1_000 {
        field.step_recovery(1.0 / 60.0, 0.0, 0.0);
        if field.upload_if_dirty(queue) {
            steady_uploads += 1;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(
        steady_uploads, 0,
        "1,000 converged step_recovery calls must emit 0 GPU uploads"
    );
    assert!(
        elapsed_ms < 1.0,
        "1,000 converged O(1) step_recovery calls must run in < 1 ms (took {elapsed_ms:.3} ms)"
    );

    // 3. Exhaustive in-place `recenter_if_needed` parity vs naive copy across all 8 shift signs + OOB.
    let cell_dx = size[0] / (GROUND_DEFORM_GRID_DIM as f32);
    let cell_dz = size[1] / (GROUND_DEFORM_GRID_DIM as f32);
    let shifts: [(isize, isize); 9] = [
        (5, 7),
        (5, -7),
        (-5, 7),
        (-5, -7),
        (9, 0),
        (-9, 0),
        (0, 9),
        (0, -9),
        (300, 0),
    ];
    for &(sx, sz) in &shifts {
        let cur_origin = field.origin_xz();
        let cur_cx = cur_origin[0] + 0.5 * size[0];
        let cur_cz = cur_origin[1] + 0.5 * size[1];
        // Stamp distinct footprints in multiple quadrants so any overlap bug surfaces immediately.
        let _ = field.stamp_footprint(cur_cx - 4.0, cur_cz - 3.0, 0.8, 0.14, [1.5, 0.5], true);
        let _ = field.stamp_footprint(cur_cx + 5.0, cur_cz + 2.0, 0.6, 0.11, [-1.0, 1.0], false);
        let _ = field.stamp_footprint(cur_cx + 1.0, cur_cz - 6.0, 0.7, 0.12, [0.0, -2.0], true);

        let before = field.cells().to_vec();
        let expected = naive_shift_cells(&before, sx, sz);

        let target_center = [
            cur_cx + (sx as f32) * cell_dx,
            cur_cz + (sz as f32) * cell_dz,
        ];
        let shifted = field.recenter_if_needed(target_center, 1.0);
        assert!(shifted, "shift ({sx}, {sz}) must trigger recenter");
        assert_eq!(
            field.cells(),
            expected.as_slice(),
            "in-place recenter_if_needed mismatch for shift ({sx}, {sz})"
        );
        assert!(field.upload_if_dirty(queue));
        assert_eq!(field.last_upload_bytes(), GROUND_DEFORM_CELL_COUNT * 8);
    }
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn ground_deform_active_row_bitmask_and_dirty_z_range_speedup() {
    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
        assert!(!cfg!(target_os = "macos"), "macOS Metal adapter required");
        return;
    };

    let mut field = GroundDeformField::new(device, queue, [-12.0, -12.0], [24.0, 24.0]);
    assert_eq!(field.active_row_mask(), [0; 4], "fresh field has zero active rows");
    assert_eq!(field.dirty_z_range(), None, "fresh field has cleared dirty_z_range");

    // Single footprint sets only its affected Z-row band.
    let _ = field.stamp_footprint(0.0, 0.0, 0.35, 0.10, [1.0, 0.0], false);
    let (z0, z1) = field.dirty_z_range().expect("dirty_z_range after stamp");
    assert!(z1 >= z0 && (z1 - z0) < 24, "single stamp must dirty narrow band: ({z0}, {z1})");
    let mask = field.active_row_mask();
    let active_count: u32 = mask.iter().map(|w| w.count_ones()).sum();
    assert!(
        active_count > 0 && active_count <= (z1 - z0 + 1),
        "active rows ({active_count}) must stay bounded by dirty band ({z0}..={z1})"
    );
    field.clear_dirty();
    assert_eq!(field.dirty_z_range(), None);

    // Step recovery with sparse active rows vs baseline full-grid scan.
    let t_sparse = Instant::now();
    for _ in 0..500 {
        field.step_recovery(1.0 / 60.0, 0.0, 0.0);
        field.clear_dirty();
    }
    let sparse_us = t_sparse.elapsed().as_secs_f64() * 1e6 / 500.0;

    // Baseline full 256-row relaxation scan mirroring pre-bitmask `step_recovery` cell logic.
    let mut ref_cells = field.cells().to_vec();
    let dt = 1.0_f32 / 60.0;
    let target_wet = 0.0_f32;
    let wet_blend = (dt * 0.35).clamp(0.0, 1.0);
    let comp_decay = (-0.015 * dt).exp();
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let t_full = Instant::now();
    for _ in 0..50 {
        for cell in &mut ref_cells {
            let [h, comp, wet, age] = *cell;
            let relax_rate = lerp(0.055, 0.008, comp.clamp(0.0, 1.0))
                * lerp(1.0, 0.45, wet.clamp(0.0, 1.0));
            let mut new_h = h * (-relax_rate * dt).exp();
            let mut new_comp = comp * comp_decay;
            if new_h.abs() < 1e-5 {
                new_h = 0.0;
            }
            if new_comp < 1e-4 {
                new_comp = 0.0;
            }
            let new_wet = lerp(wet, target_wet, wet_blend);
            let new_age = (age + dt).min(600.0);
            *cell = [new_h, new_comp, new_wet, new_age];
        }
        std::hint::black_box(ref_cells[0]);
    }
    let full_us = t_full.elapsed().as_secs_f64() * 1e6 / 50.0;
    let speedup = full_us / sparse_us.max(0.01);
    println!(
        "[G7 ground_deform] active_rows={active_count}/256 | sparse={sparse_us:.2} us/step | full_scan={full_us:.2} us/step | speedup={speedup:.1}x"
    );
    #[cfg(not(debug_assertions))]
    assert!(speedup >= 10.0, "expected >=10x sparse step_recovery speedup, got {speedup:.2}x");

    // Drive all rows to full rest and confirm bitmask empties completely.
    for _ in 0..160 {
        field.step_recovery(5.0, 0.0, 0.0);
    }
    assert_eq!(field.active_row_mask(), [0; 4], "converged field must clear all active row bits");
}
