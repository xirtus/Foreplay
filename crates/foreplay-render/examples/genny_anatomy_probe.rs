// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless GPU probe for the integrated Genny anatomy stack.
//!
//! It generates the canonical `foreplay-anatomy` default asset, bridges it to
//! `foreplay-render::anatomy`, runs real WGSL compute on a hardware adapter,
//! checks the two most important numerical gates (rest identity and
//! contraction with volume preservation), and reports measured end-to-end
//! timings.  It is an integration probe, not a beauty renderer or a substitute
//! for the Houdini capture protocol.
//!
//! ```sh
//! cargo run -p foreplay-render --example genny_anatomy_probe -- \
//!   --out docs/genny/receipts/genny_anatomy_probe.json
//! ```

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_render::anatomy::math::{mat3_vec, tet_inv_rest_to_mat3};
use foreplay_render::anatomy::{
    AnatomyBridge, AnatomyBridgeConfig, AnatomyFrame, AnatomyMesh, AnatomySchedule, AnatomySolver,
    AnatomySolverConfig, CrowdCapsule, CrowdCapsuleSolver, GroupState, build_anatomy_bridge,
};

const HERO_BENCH_FRAMES: u32 = 120;
const HERO_GPU_TIMED_FRAMES: u32 = 60;
const CROWD_BENCH_FRAMES: u32 = 60;
const CROWD_INSTANCES: u32 = 64;
const WARMUP_FRAMES: u32 = 12;
const ACTIVATION_FRAMES: u32 = 90;
const ACTIVATION_GROUP: usize = 5; // TISSUE_GROUP_NAMES[5] == upper_arm.L

fn wait(device: &wgpu::Device) -> Result<(), String> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| format!("device.poll failed: {e:?}"))
}

fn create_device() -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no hardware adapter: {e:?}"))?;
    // Request timestamp queries when the adapter offers them; the probe's
    // normal render-free path does not need any other feature.
    let required_features = if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("genny_anatomy_probe"),
        required_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| format!("request_device failed: {e:?}"))?;
    Ok((adapter, device, queue))
}

fn read_u64s(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<u64>, String> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    wait(device)?;
    rx.recv()
        .map_err(|_| "map channel closed".to_string())?
        .map_err(|e| format!("map failed: {e:?}"))?;
    let view = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range failed: {e:?}"))?;
    let values = view
        .chunks_exact(8)
        .take(count)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    drop(view);
    buffer.unmap();
    Ok(values)
}

#[derive(Default)]
struct DispStats {
    max_m: f32,
    rms_m: f32,
}

fn displacement(rest: &[foreplay_render::anatomy::Vec4f], cur: &[foreplay_render::anatomy::Vec4f]) -> DispStats {
    if rest.is_empty() || rest.len() != cur.len() {
        return DispStats::default();
    }
    let mut sum_sq = 0.0f64;
    let mut max = 0.0f32;
    for (r, c) in rest.iter().zip(cur.iter()) {
        let d2 = (c[0] - r[0]).powi(2) + (c[1] - r[1]).powi(2) + (c[2] - r[2]).powi(2);
        if d2.is_finite() {
            sum_sq += f64::from(d2);
            max = max.max(d2.sqrt());
        } else {
            return DispStats { max_m: f32::INFINITY, rms_m: f32::INFINITY };
        }
    }
    DispStats { max_m: max, rms_m: (sum_sq / rest.len() as f64).sqrt() as f32 }
}

fn tet_volume(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f32 {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let e3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    let cx = e2[1] * e3[2] - e2[2] * e3[1];
    let cy = e2[2] * e3[0] - e2[0] * e3[2];
    let cz = e2[0] * e3[1] - e2[1] * e3[0];
    (e1[0] * cx + e1[1] * cy + e1[2] * cz).abs() / 6.0
}

fn total_volume(mesh: &AnatomyMesh, pos: &[[f32; 4]]) -> f32 {
    mesh.tets
        .iter()
        .map(|t| {
            tet_volume(
                [pos[t[0] as usize][0], pos[t[0] as usize][1], pos[t[0] as usize][2]],
                [pos[t[1] as usize][0], pos[t[1] as usize][1], pos[t[1] as usize][2]],
                [pos[t[2] as usize][0], pos[t[2] as usize][1], pos[t[2] as usize][2]],
                [pos[t[3] as usize][0], pos[t[3] as usize][1], pos[t[3] as usize][2]],
            )
        })
        .sum()
}

/// Mean `|F f0|` over tets in one tissue group (or all tets when `group` is
/// `None`).  At rest this is 1.0 by construction.
fn mean_fiber_stretch(mesh: &AnatomyMesh, pos: &[[f32; 4]], group: Option<u32>) -> (usize, f32) {
    let mut n = 0usize;
    let mut sum = 0.0f32;
    for (ti, tet) in mesh.tets.iter().enumerate() {
        if group.is_some_and(|g| mesh.tet_group[ti] != g) {
            continue;
        }
        let f = mesh.fibers[ti];
        let inv = tet_inv_rest_to_mat3(&mesh.tet_inv_rest[ti]);
        let local_f = mat3_vec(&inv, [f[0], f[1], f[2]]);
        let p = [
            [pos[tet[0] as usize][0], pos[tet[0] as usize][1], pos[tet[0] as usize][2]],
            [pos[tet[1] as usize][0], pos[tet[1] as usize][1], pos[tet[1] as usize][2]],
            [pos[tet[2] as usize][0], pos[tet[2] as usize][1], pos[tet[2] as usize][2]],
            [pos[tet[3] as usize][0], pos[tet[3] as usize][1], pos[tet[3] as usize][2]],
        ];
        let mut d = [0.0f32; 3];
        for k in 0..3 {
            let e = [p[k + 1][0] - p[0][0], p[k + 1][1] - p[0][1], p[k + 1][2] - p[0][2]];
            for c in 0..3 {
                d[c] += e[c] * local_f[k];
            }
        }
        sum += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        n += 1;
    }
    (n, if n == 0 { f32::NAN } else { sum / n as f32 })
}

fn run_hero(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &AnatomyMesh) -> Result<String, String> {
    let mut cfg = AnatomySolverConfig::default();
    cfg.gravity = [0.0, 0.0, 0.0];
    if let Ok(v) = env::var("GENNY_DAMPING") {
        cfg.velocity_damping = v.parse().map_err(|_| "bad GENNY_DAMPING")?;
    }
    let mut hero_schedule = AnatomySchedule::HERO;
    if let Ok(v) = env::var("GENNY_HERO_SUBSTEPS") {
        hero_schedule.substeps = v.parse().map_err(|_| "bad GENNY_HERO_SUBSTEPS")?;
    }
    if let Ok(v) = env::var("GENNY_HERO_SWEEPS") {
        hero_schedule.sweeps = v.parse().map_err(|_| "bad GENNY_HERO_SWEEPS")?;
    }
    let solver = AnatomySolver::new(device, mesh, &cfg).map_err(|e| format!("solver new: {e}"))?;
    let frame = AnatomyFrame::with_schedule(1.0 / 60.0, hero_schedule);
    solver.reset_to_rest(queue);
    let mut enc = device.create_command_encoder(&Default::default());
    solver.encode_frame(&mut enc, queue, &frame);
    queue.submit(Some(enc.finish()));
    wait(device)?;
    let rest_now = solver.read_positions(device, queue).map_err(|e| format!("read rest: {e}"))?;
    let rest_disp = displacement(&mesh.rest_positions, &rest_now);
    let rest_volume = total_volume(mesh, &rest_now);
    let rest_volume_ratio = rest_volume / mesh.tet_volume.iter().sum::<f32>();
    let rest_stretch = mean_fiber_stretch(mesh, &rest_now, None).1;

    // Gravity-on sanity: 120 hero frames with the default downward gravity.
    // Pins hold their bones; we only require finite, bounded output here.
    let mut gravity_cfg = AnatomySolverConfig::default();
    gravity_cfg.velocity_damping = cfg.velocity_damping;
    let gravity_solver = AnatomySolver::new(device, mesh, &gravity_cfg)
        .map_err(|e| format!("gravity solver: {e}"))?;
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..120 {
        gravity_solver.encode_frame(&mut enc, queue, &frame);
    }
    queue.submit(Some(enc.finish()));
    wait(device)?;
    let gravity_pos = gravity_solver
        .read_positions(device, queue)
        .map_err(|e| format!("read gravity: {e}"))?;
    let gravity_finite = gravity_pos.iter().flatten().all(|v| v.is_finite());
    let gravity_disp = displacement(&mesh.rest_positions, &gravity_pos);
    let mut gravity_max_vertex = 0usize;
    let mut gravity_max_d = 0.0f32;
    let mut gravity_over_100mm = 0usize;
    for (i, (r, c)) in mesh.rest_positions.iter().zip(gravity_pos.iter()).enumerate() {
        if r.iter().chain(c.iter()).all(|v| v.is_finite()) {
            let d = ((c[0] - r[0]).powi(2) + (c[1] - r[1]).powi(2) + (c[2] - r[2]).powi(2)).sqrt();
            if d > gravity_max_d {
                gravity_max_d = d;
                gravity_max_vertex = i;
            }
            if d > 0.1 {
                gravity_over_100mm += 1;
            }
        }
    }
    let gravity_volume_ratio = if gravity_finite {
        total_volume(mesh, &gravity_pos) / mesh.tet_volume.iter().sum::<f32>()
    } else {
        f32::NAN
    };
    if env::var("GENNY_DEBUG_GRAVITY").ok().as_deref() == Some("1") {
        let mut vertex_group = vec![u32::MAX; mesh.vertex_count()];
        for (ti, tet) in mesh.tets.iter().enumerate() {
            for &vi in tet {
                vertex_group[vi as usize] = mesh.tet_group[ti];
            }
        }
        for g in 0..mesh.group_count() {
            let mut count = 0usize;
            let mut max = 0.0f32;
            let mut avg = 0.0f32;
            for (i, vg) in vertex_group.iter().enumerate() {
                if *vg != g as u32 {
                    continue;
                }
                let r = mesh.rest_positions[i];
                let c = gravity_pos[i];
                let d = ((c[0] - r[0]).powi(2) + (c[1] - r[1]).powi(2) + (c[2] - r[2]).powi(2)).sqrt();
                count += 1;
                max = max.max(d);
                avg += d;
            }
            eprintln!(
                "gravity group {g:2}: verts {count:4} max {max:.4} m avg {:.4} m",
                avg / count.max(1) as f32
            );
        }
    }

    // Activate one arm group.  The group's tet fiber directions came from the
    // nearest generated muscle fibers, so the response is a tissue-proxy
    // contraction rather than an isolated analytic capsule.
    solver.reset_to_rest(queue);
    let mut targets = vec![0.0f32; solver.counts().group_count as usize];
    targets[ACTIVATION_GROUP] = 1.0;
    solver.write_activation_targets(queue, &targets).map_err(|e| format!("targets: {e}"))?;
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..ACTIVATION_FRAMES {
        solver.encode_frame(&mut enc, queue, &frame);
    }
    queue.submit(Some(enc.finish()));
    wait(device)?;
    let active_pos = solver.read_positions(device, queue).map_err(|e| format!("read active: {e}"))?;
    let active_disp = displacement(&mesh.rest_positions, &active_pos);
    let active_volume_ratio = total_volume(mesh, &active_pos) / mesh.tet_volume.iter().sum::<f32>();
    let (active_n, active_stretch) =
        mean_fiber_stretch(mesh, &active_pos, Some(ACTIVATION_GROUP as u32));
    let (_, inactive_stretch) = mean_fiber_stretch(
        mesh,
        &active_pos,
        Some(((ACTIVATION_GROUP + 1) % solver.counts().group_count as usize) as u32),
    );
    let groups = solver.read_groups(device, queue).map_err(|e| format!("read groups: {e}"))?;
    let active_a = groups[ACTIVATION_GROUP].active_strain;
    let finite = active_pos.iter().flatten().all(|v| v.is_finite());

    // Throughput: 120 sequential frames encoded into one command buffer and
    // waited to completion.  This is an *upper bound* on GPU compute time
    // (includes CPU encode/submit and no asynchronous overlap), not a
    // timestamp-counter measurement.
    let bench = AnatomySolver::new(device, mesh, &cfg).map_err(|e| format!("bench solver: {e}"))?;
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..WARMUP_FRAMES {
        bench.encode_frame(&mut enc, queue, &frame);
    }
    queue.submit(Some(enc.finish()));
    wait(device)?;
    bench.reset_to_rest(queue);
    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..HERO_BENCH_FRAMES {
        bench.encode_frame(&mut enc, queue, &frame);
    }
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    queue.submit(Some(enc.finish()));
    let submit_ms = t0.elapsed().as_secs_f64() * 1000.0 - encode_ms;
    wait(device)?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let hero_upper_ms = total_ms / f64::from(HERO_BENCH_FRAMES);

    // GPU-only timing: bracket the single compute pass with timestamp queries.
    // Backends without TIMESTAMP_QUERY report null (never an invented number).
    let timestamp_supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let mut gpu_stats: Option<(f64, f64, f64, usize)> = None;
    let mut timestamp_valid_frames = 0usize;
    if timestamp_supported {
        let count = HERO_GPU_TIMED_FRAMES;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("genny.anatomy.hero.timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: count * 2,
        });
        let bytes = u64::from(count * 2) * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genny.anatomy.hero.timestamps.resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genny.anatomy.hero.timestamps.staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        bench.reset_to_rest(queue);
        let mut enc = device.create_command_encoder(&Default::default());
        for i in 0..count {
            bench.encode_frame_timed(&mut enc, queue, &frame, &query_set, i * 2, i * 2 + 1);
        }
        queue.submit(Some(enc.finish()));
        let mut resolve_enc = device.create_command_encoder(&Default::default());
        resolve_enc.resolve_query_set(&query_set, 0..count * 2, &resolve, 0);
        resolve_enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
        queue.submit(Some(resolve_enc.finish()));
        let ticks = read_u64s(device, &staging, count as usize * 2)?;
        let period_ns = f64::from(queue.get_timestamp_period());
        // Metal may return a zero tick for a query slot even when the feature
        // is enabled.  Keep every usable begin/end pair and report the exact
        // count; never silently turn an incomplete capture into a number.
        let mut samples: Vec<f64> = ticks
            .chunks_exact(2)
            .filter(|pair| pair[0] != 0 && pair[1] > pair[0])
            .map(|pair| (pair[1] - pair[0]) as f64 * period_ns / 1_000_000.0)
            .collect();
        timestamp_valid_frames = samples.len();
        if !samples.is_empty() {
            samples.sort_by(|a, b| a.total_cmp(b));
            let mean = samples.iter().sum::<f64>() / samples.len() as f64;
            let idx = ((samples.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(samples.len() - 1);
            gpu_stats = Some((mean, samples[idx], *samples.last().unwrap(), samples.len()));
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "      \"vertex_count\": {},", solver.counts().vertex_count);
    let _ = writeln!(out, "      \"tet_count\": {},", solver.counts().tet_count);
    let _ = writeln!(out, "      \"group_count\": {},", solver.counts().group_count);
    let _ = writeln!(out, "      \"color_count\": {},", solver.counts().color_count);
    let _ = writeln!(out, "      \"pin_count\": {},", solver.counts().pin_count);
    let _ = writeln!(out, "      \"zero_gravity_rest_max_displacement_mm\": {:.9},", rest_disp.max_m * 1000.0);
    let _ = writeln!(out, "      \"zero_gravity_rest_rms_displacement_mm\": {:.9},", rest_disp.rms_m * 1000.0);
    let _ = writeln!(out, "      \"zero_gravity_rest_volume_ratio\": {:.9},", rest_volume_ratio);
    let _ = writeln!(out, "      \"zero_gravity_rest_mean_fiber_stretch\": {:.9},", rest_stretch);
    let _ = writeln!(out, "      \"gravity_on_simulated_frames\": 120,");
    let _ = writeln!(out, "      \"gravity_on_all_positions_finite\": {},", gravity_finite);
    let _ = writeln!(out, "      \"gravity_on_max_displacement_m\": {:.9},", gravity_disp.max_m);
    let _ = writeln!(out, "      \"gravity_on_rms_displacement_m\": {:.9},", gravity_disp.rms_m);
    let _ = writeln!(out, "      \"gravity_on_max_displacement_vertex\": {},", gravity_max_vertex);
    let _ = writeln!(out, "      \"gravity_on_vertices_over_100mm\": {},", gravity_over_100mm);
    let _ = writeln!(out, "      \"gravity_on_total_volume_ratio\": {:.9},", gravity_volume_ratio);
    let _ = writeln!(out, "      \"activation_group\": {},", ACTIVATION_GROUP);
    let _ = writeln!(out, "      \"activation_target\": 1.0,");
    let _ = writeln!(out, "      \"activation_simulated_frames\": {},", ACTIVATION_FRAMES);
    let _ = writeln!(out, "      \"activation_strain_state\": {:.9},", active_a);
    let _ = writeln!(out, "      \"activation_active_tet_count\": {},", active_n);
    let _ = writeln!(out, "      \"activation_group_mean_fiber_stretch\": {:.9},", active_stretch);
    let _ = writeln!(out, "      \"activation_inactive_neighbor_mean_fiber_stretch\": {:.9},", inactive_stretch);
    let _ = writeln!(out, "      \"activation_total_volume_ratio\": {:.9},", active_volume_ratio);
    let _ = writeln!(out, "      \"activation_max_displacement_m\": {:.9},", active_disp.max_m);
    let _ = writeln!(out, "      \"activation_all_positions_finite\": {},", finite);
    let _ = writeln!(out, "      \"benchmark_frames\": {},", HERO_BENCH_FRAMES);
    let _ = writeln!(out, "      \"benchmark_encode_ms\": {:.4},", encode_ms);
    let _ = writeln!(out, "      \"benchmark_submit_call_ms\": {:.4},", submit_ms);
    let _ = writeln!(out, "      \"benchmark_total_ms\": {:.4},", total_ms);
    let _ = writeln!(out, "      \"benchmark_upper_bound_ms_per_frame\": {:.6},", hero_upper_ms);
    let _ = writeln!(out, "      \"timestamp_query_supported\": {},", timestamp_supported);
    let _ = writeln!(out, "      \"timestamp_query_resolved_frames\": {},", HERO_GPU_TIMED_FRAMES);
    let _ = writeln!(out, "      \"timestamp_query_valid_frames\": {},", timestamp_valid_frames);
    match gpu_stats {
        Some((mean, p95, max, _)) => {
            let _ = writeln!(out, "      \"gpu_compute_mean_ms\": {:.6},", mean);
            let _ = writeln!(out, "      \"gpu_compute_p95_ms\": {:.6},", p95);
            let _ = writeln!(out, "      \"gpu_compute_max_ms\": {:.6},", max);
        }
        None => {
            let _ = writeln!(out, "      \"gpu_compute_mean_ms\": null,");
            let _ = writeln!(out, "      \"gpu_compute_p95_ms\": null,");
            let _ = writeln!(out, "      \"gpu_compute_max_ms\": null,");
        }
    }
    let _ = writeln!(out, "      \"budget_target_ms\": 1.5");
    Ok(out)
}

fn run_crowd(device: &wgpu::Device, queue: &wgpu::Queue, bridge: &AnatomyBridge) -> Result<String, String> {
    let n = CROWD_INSTANCES as usize;
    let g_per = bridge.mesh.groups.len();
    let c_per = bridge.crowd_capsules.len();
    let mut groups: Vec<GroupState> = Vec::with_capacity(g_per * n);
    let mut capsules: Vec<CrowdCapsule> = Vec::with_capacity(c_per * n);
    let mut targets: Vec<f32> = Vec::with_capacity(g_per * n);
    for _ in 0..n {
        let base = groups.len() as u32;
        groups.extend_from_slice(&bridge.mesh.groups);
        targets.extend(std::iter::repeat_n(0.0f32, g_per));
        for cap in &bridge.crowd_capsules {
            let mut c = *cap;
            c.bones[2] = base + c.bones[2];
            capsules.push(c);
        }
    }
    let crowd = CrowdCapsuleSolver::new(
        device,
        &groups,
        &bridge.mesh.bones,
        &capsules,
        &Default::default(),
    )
    .map_err(|e| format!("crowd new: {e}"))?;
    crowd.write_activation_targets(queue, &targets).map_err(|e| format!("crowd targets: {e}"))?;
    let frame = AnatomyFrame::with_schedule(1.0 / 60.0, AnatomySchedule::CROWD);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..WARMUP_FRAMES {
        crowd.encode_frame(&mut enc, queue, &frame);
    }
    queue.submit(Some(enc.finish()));
    wait(device)?;
    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..CROWD_BENCH_FRAMES {
        crowd.encode_frame(&mut enc, queue, &frame);
    }
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    queue.submit(Some(enc.finish()));
    wait(device)?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let outputs = crowd.read_outputs(device, queue).map_err(|e| format!("crowd read: {e}"))?;
    let finite = outputs.iter().flat_map(|o| o.info).all(|v| v.is_finite());
    let per_char_ms = total_ms / (f64::from(CROWD_BENCH_FRAMES) * n as f64);
    let mut out = String::new();
    let _ = writeln!(out, "      \"crowd_instances\": {},", n);
    let _ = writeln!(out, "      \"capsules_per_instance\": {},", c_per);
    let _ = writeln!(out, "      \"crowd_benchmark_frames\": {},", CROWD_BENCH_FRAMES);
    let _ = writeln!(out, "      \"crowd_benchmark_encode_ms\": {:.4},", encode_ms);
    let _ = writeln!(out, "      \"crowd_benchmark_total_ms\": {:.4},", total_ms);
    let _ = writeln!(out, "      \"crowd_upper_bound_ms_per_instance\": {:.6},", per_char_ms);
    let _ = writeln!(out, "      \"crowd_all_outputs_finite\": {},", finite);
    let _ = writeln!(out, "      \"crowd_budget_target_ms\": 0.15");
    Ok(out)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut out_path: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out" {
            out_path = Some(PathBuf::from(args.next().ok_or("--out requires a path")?));
        } else if arg == "--help" || arg == "-h" {
            println!("usage: genny_anatomy_probe [--out <receipt.json>]");
            return Ok(());
        } else {
            return Err(format!("unknown argument: {arg}").into());
        }
    }

    let (adapter, device, queue) = match create_device() {
        Ok(v) => v,
        Err(e) => {
            println!("GENNY_ANATOMY_PROBE: NO_GPU: {e}");
            return Err(e.into());
        }
    };
    let info = adapter.get_info();
    let asset = generate_anatomy(&AnatomyDna::default())?;
    // Optional tuning hooks for engineering sweeps.  They do not affect the
    // default receipt unless explicitly set by the caller.
    let mut bridge_cfg = AnatomyBridgeConfig::default();
    if let Ok(v) = env::var("GENNY_MU_PA") {
        bridge_cfg.mu_pa = v.parse()?;
    }
    if let Ok(v) = env::var("GENNY_LAMBDA_PA") {
        bridge_cfg.lambda_pa = v.parse()?;
    }
    if let Ok(v) = env::var("GENNY_SIGMA_MAX_PA") {
        bridge_cfg.sigma_max_pa = v.parse()?;
    }
    if let Ok(v) = env::var("GENNY_PASSIVE_FIBER_PA") {
        bridge_cfg.passive_fiber_pa = v.parse()?;
    }
    if let Ok(v) = env::var("GENNY_TETHER_WEIGHT") {
        bridge_cfg.soft_bone_tether_weight = v.parse()?;
    }
    let bridge = build_anatomy_bridge(&asset, &bridge_cfg)?;
    let s = &bridge.summary;
    println!(
        "adapter: {} [{:?}] | asset {} bytes, {} tets, {} verts, {} pins mapped ({} source pins), {} capsules",
        info.name,
        info.backend,
        asset.as_bytes().len(),
        s.tet_count,
        s.vertex_count,
        s.pinned_tet_vertices,
        s.mapped_muscle_pins,
        s.capsule_count
    );

    let t0 = Instant::now();
    let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let hero = run_hero(&device, &queue, &bridge.mesh)?;
    let crowd = run_crowd(&device, &queue, &bridge)?;
    if let Some(err) = pollster::block_on(error_scope.pop()) {
        return Err(format!("wgpu validation error: {err}").into());
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"schema\": \"foreplay.genny.anatomy_probe/1\",\n");
    json.push_str("  \"note\": \"Real wgpu dispatch on hardware. Hero GPU-only figures come from timestamp queries bracketing the compute pass; encode/submit/wait and crowd figures are synchronous upper bounds. No Houdini capture comparison has been run.\",\n");
    let _ = writeln!(json, "  \"adapter_name\": \"{}\",", info.name.replace('"', "'"));
    let _ = writeln!(json, "  \"adapter_backend\": \"{:?}\",", info.backend);
    let _ = writeln!(json, "  \"asset_abi\": 1,");
    let _ = writeln!(json, "  \"asset_bytes\": {},", asset.as_bytes().len());
    let _ = writeln!(json, "  \"bridge\": {{");
    let _ = writeln!(json, "      \"tet_count\": {},", s.tet_count);
    let _ = writeln!(json, "      \"vertex_count\": {},", s.vertex_count);
    let _ = writeln!(json, "      \"tissue_group_count\": {},", s.tissue_group_count);
    let _ = writeln!(json, "      \"muscle_fiber_count\": {},", s.muscle_fiber_count);
    let _ = writeln!(json, "      \"mapped_muscle_pins\": {},", s.mapped_muscle_pins);
    let _ = writeln!(json, "      \"unmapped_muscle_pins\": {},", s.unmapped_muscle_pins);
    let _ = writeln!(json, "      \"pinned_tet_vertices\": {},", s.pinned_tet_vertices);
    let _ = writeln!(json, "      \"coverage_anchors_added\": {},", s.coverage_anchors_added);
    let _ = writeln!(json, "      \"groups_needing_coverage_anchors\": {},", s.groups_needing_coverage_anchors);
    let _ = writeln!(json, "      \"groups_with_min_anchors\": {},", s.groups_with_min_anchors);
    let _ = writeln!(json, "      \"soft_bone_tethers_added\": {},", s.soft_bone_tethers_added);
    let _ = writeln!(json, "      \"max_pin_snap_distance_m\": {:.9},", s.max_pin_snap_distance_m);
    let _ = writeln!(json, "      \"capsule_count\": {},", s.capsule_count);
    let _ = writeln!(json, "      \"total_tet_volume_m3\": {:.9},", s.total_tet_volume_m3);
    let _ = writeln!(json, "      \"total_lumped_mass_kg\": {:.9}", s.total_lumped_mass_kg);
    json.push_str("  },\n  \"hero\": {\n");
    json.push_str(&hero);
    json.push_str("\n  },\n  \"crowd\": {\n");
    json.push_str(&crowd);
    json.push_str("\n  },\n");
    let _ = writeln!(json, "  \"probe_wall_ms\": {:.4}", wall_ms);
    json.push_str("}\n");
    print!("{json}");
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, json.as_bytes())?;
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("genny_anatomy_probe: {error}");
        std::process::exit(1);
    }
}
