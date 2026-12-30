// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless Metal/Vulkan benchmark & CPU-parity verifier for the `10,000`-agent
//! portable WGSL `var<workgroup>` Instinct crowd compute runner.
//!
//! Run with:
//! ```bash
//! cargo run -p foreplay-render --release --example bench_instinct_crowd_gpu
//! ```

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../src/instinct_crowd_gpu.rs"]
mod instinct_crowd_gpu;

use std::path::Path;
use std::time::Instant;

use instinct_crowd_gpu::{
    INSTINCT_BODY_JOINTS, INSTINCT_IN_DIM, INSTINCT_OUT_DIM, InstinctCrowdGpuRunner,
    InstinctGpuNetwork, StyleVector, WORKGROUP_MEMORY_BYTES, WeightFormat, pose_joint_deg_error,
    pose_joint_deg_errors_into,
};

const AGENT_COUNT: usize = 10_000;
const PARITY_AGENTS: usize = 64;
const WARMUP_DISPATCHES: usize = 5;
const TIMED_DISPATCHES: usize = 15;

const KILL_GPU_MS: f64 = 0.60;
const KILL_MEAN_DEG: f64 = 1.50;

const MODELS: [(&str, &str); 4] = [
    (
        "100style_cmu (256)",
        "/tmp/instinct-open-weights/instinct_open_100style_cmu.fpinst03",
    ),
    (
        "v4_master (512)",
        "/tmp/instinct-open-weights/instinct_open_v4_master.fpinst03",
    ),
    (
        "v6_apex (512)",
        "/tmp/instinct-open-weights/instinct_open_v6_apex.fpinst03",
    ),
    (
        "suite5_512_qat (512)",
        "/tmp/instinct-open-weights/instinct_suite5_512_qat.fpinst03",
    ),
];

fn main() {
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            println!("SKIP: no GPU adapter available ({e:?})");
            return;
        }
    };

    let info = adapter.get_info();
    let adapter_features = adapter.features();
    let want_ts = adapter_features & wgpu::Features::TIMESTAMP_QUERY;
    let limits = wgpu::Limits {
        max_compute_workgroup_storage_size: adapter
            .limits()
            .max_compute_workgroup_storage_size
            .min(32_768),
        ..Default::default()
    };

    let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("bench_instinct_crowd_gpu"),
        required_features: want_ts,
        required_limits: limits.clone(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .or_else(|_| {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("bench_instinct_crowd_gpu_fallback"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
    }) {
        Ok(pair) => pair,
        Err(e) => {
            println!("SKIP: request_device failed ({e:?})");
            return;
        }
    };

    let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    println!("=== Instinct 10k-Agent GPU Compute Benchmark ===");
    println!(
        "Adapter: {} ({:?}, {:?}) | TIMESTAMP_QUERY={} | workgroup_mem={} B | N={} agents",
        info.name, info.backend, info.device_type, has_ts, WORKGROUP_MEMORY_BYTES, AGENT_COUNT
    );
    println!(
        "Kill criterion: gpu_ms <= {:.2} ms AND mean_deg <= {:.2}°",
        KILL_GPU_MS, KILL_MEAN_DEG
    );
    println!();

    let inputs = generate_deterministic_inputs(AGENT_COUNT);
    let mut ran_any = false;
    let mut all_passed = true;

    for (label, path_str) in MODELS {
        let path = Path::new(path_str);
        if !path.exists() {
            println!("SKIP model {label}: missing {}", path.display());
            continue;
        }

        for format in [WeightFormat::Int8RowScaled, WeightFormat::Fp16Packed] {
            ran_any = true;
            match run_one_model(&device, &queue, label, path, format, &inputs) {
                Ok(passed) => {
                    if !passed {
                        all_passed = false;
                    }
                }
                Err(e) => {
                    println!("FAIL [{label} | {}]: {e}", format.as_str());
                    all_passed = false;
                }
            }
        }
        println!();
    }

    if !ran_any {
        println!("SKIP: no FPINST03 model files found under /tmp/instinct-open-weights/");
        return;
    }

    println!(
        "OVERALL VERDICT: {}",
        if all_passed { "PASS" } else { "FAIL" }
    );
}

fn run_one_model(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    path: &Path,
    format: WeightFormat,
    inputs: &[[f32; INSTINCT_IN_DIM]],
) -> Result<bool, String> {
    let net = InstinctGpuNetwork::from_file(path, format)?;
    let mut runner = InstinctCrowdGpuRunner::new(device, queue, &net, AGENT_COUNT)?;
    runner.upload_inputs(queue, inputs);

    // Warmup dispatches (no readback).
    for _ in 0..WARMUP_DISPATCHES {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_warmup_enc"),
        });
        runner.dispatch(&mut enc, AGENT_COUNT);
        queue.submit(Some(enc.finish()));
        wait_gpu(device)?;
    }

    // Timed dispatches: NO readback inside the timing loop.
    let mut wall_ms = Vec::with_capacity(TIMED_DISPATCHES);
    let mut gpu_total_ms = Vec::with_capacity(TIMED_DISPATCHES);
    let mut gpu_l0_ms = Vec::with_capacity(TIMED_DISPATCHES);
    let mut gpu_l1_ms = Vec::with_capacity(TIMED_DISPATCHES);
    let mut gpu_l2_ms = Vec::with_capacity(TIMED_DISPATCHES);

    for _ in 0..TIMED_DISPATCHES {
        wait_gpu(device)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_timed_enc"),
        });
        runner.dispatch(&mut enc, AGENT_COUNT);
        let t0 = Instant::now();
        queue.submit(Some(enc.finish()));
        wait_gpu(device)?;
        wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        // Resolve timestamp queries strictly after the timed wait completes.
        if runner.supports_timestamps()
            && let Ok(Some([tot, l0, l1, l2])) = runner.resolve_and_read_timestamps_ms(device, queue)
        {
            gpu_total_ms.push(tot);
            gpu_l0_ms.push(l0);
            gpu_l1_ms.push(l1);
            gpu_l2_ms.push(l2);
        }
    }

    let wall_p50 = percentile(&mut wall_ms, 0.50);
    let wall_p99 = percentile(&mut wall_ms, 0.99);

    let (eff_ms, ts_summary) = if !gpu_total_ms.is_empty() {
        let g_p50 = percentile(&mut gpu_total_ms, 0.50);
        let g_p99 = percentile(&mut gpu_total_ms, 0.99);
        let l0 = percentile(&mut gpu_l0_ms, 0.50);
        let l1 = percentile(&mut gpu_l1_ms, 0.50);
        let l2 = percentile(&mut gpu_l2_ms, 0.50);
        (
            g_p50,
            format!("gpu_p50={g_p50:.4}ms gpu_p99={g_p99:.4}ms (L0={l0:.3} L1={l1:.3} L2={l2:.3})"),
        )
    } else {
        (wall_p50, "gpu_ts=unavailable".to_string())
    };

    // Parity check vs f32 CPU reference on first 64 agents (excluded from timing).
    let gpu_outs = runner.read_outputs(device, queue, PARITY_AGENTS)?;
    let mut max_abs_err = 0.0_f32;
    let mut sum_mean_deg = 0.0_f64;
    let mut max_joint_deg = 0.0_f64;
    let mut joint_degs = Vec::with_capacity(PARITY_AGENTS * INSTINCT_BODY_JOINTS);
    for (agent, gpu_out) in gpu_outs.iter().enumerate() {
        let cpu_out = net.eval_cpu_reference_f32(&inputs[agent]);
        for k in 0..INSTINCT_OUT_DIM {
            let e = (gpu_out[k] - cpu_out[k]).abs();
            if e > max_abs_err || !e.is_finite() {
                max_abs_err = if e.is_finite() { e } else { f32::INFINITY };
            }
        }
        let mut per_joint = [0.0_f64; INSTINCT_BODY_JOINTS];
        let (md, xd) = pose_joint_deg_errors_into(&cpu_out, gpu_out, &mut per_joint);
        sum_mean_deg += md;
        if xd > max_joint_deg {
            max_joint_deg = xd;
        }
        joint_degs.extend_from_slice(&per_joint);
    }
    let mean_deg = sum_mean_deg / (PARITY_AGENTS as f64);
    let p95_deg = percentile(&mut joint_degs, 0.95);

    // Optional live FiLM broadcast check on models carrying rank-4 adapters.
    let mut film_note = String::new();
    let mut film_ok = true;
    if runner.supports_gpu_film() {
        let style: StyleVector = [
            0.7, -0.4, 0.5, -0.2, 0.6, 0.1, -0.5, 0.8, -0.3, 0.4, -0.6, 0.5,
        ];
        runner.set_style_broadcast(queue, &style)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("instinct_film_check_enc"),
        });
        runner.dispatch(&mut enc, AGENT_COUNT);
        queue.submit(Some(enc.finish()));
        wait_gpu(device)?;
        let film_outs = runner.read_outputs(device, queue, PARITY_AGENTS)?;
        let mut f_sum_deg = 0.0_f64;
        let mut f_max_deg = 0.0_f64;
        let mut f_delta = 0.0_f32;
        for (agent, gpu_out) in film_outs.iter().enumerate() {
            let cpu_fused = net.eval_cpu_reference_styled_f32(&inputs[agent], &style);
            let mut cpu_pose = [0.0_f32; INSTINCT_OUT_DIM];
            cpu_pose.copy_from_slice(&cpu_fused[..INSTINCT_OUT_DIM]);
            let (md, xd) = pose_joint_deg_error(&cpu_pose, gpu_out);
            f_sum_deg += md;
            f_max_deg = f_max_deg.max(xd);
            for k in 0..INSTINCT_OUT_DIM {
                f_delta = f_delta.max((gpu_out[k] - gpu_outs[agent][k]).abs());
            }
        }
        let f_mean_deg = f_sum_deg / (PARITY_AGENTS as f64);
        film_ok = f_mean_deg <= KILL_MEAN_DEG && f_delta > 1e-4;
        film_note = format!(
            " | FiLM(mean={f_mean_deg:.3}° max={f_max_deg:.3}° delta={f_delta:.4})"
        );
        runner.clear_style(queue);
    }

    let pass = eff_ms <= KILL_GPU_MS && mean_deg <= KILL_MEAN_DEG && film_ok;
    println!(
        "[{label} | {:<13}] {:>6.1} KiB | {ts_summary} | wall_p50={wall_p50:.4}ms wall_p99={wall_p99:.4}ms | max_err={max_abs_err:.5} mean_deg={mean_deg:.3}° p95_deg={p95_deg:.3}° max_deg={max_joint_deg:.3}°{film_note} | KILL: {}",
        format.as_str(),
        (net.bytes() as f64) / 1024.0,
        if pass { "PASS" } else { "FAIL" }
    );
    Ok(pass)
}

fn wait_gpu(device: &wgpu::Device) -> Result<(), String> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("device.poll failed: {e:?}"))?;
    Ok(())
}

fn percentile(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn generate_deterministic_inputs(count: usize) -> Vec<[f32; INSTINCT_IN_DIM]> {
    let mut out = Vec::with_capacity(count);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_unit = || -> f32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 40) as u32) & 0x00FF_FFFF;
        (bits as f32) / (0x00FF_FFFF_u32 as f32) * 2.0 - 1.0
    };

    for i in 0..count {
        let phase = (i as f32) * 0.173;
        let mut x = [0.0_f32; INSTINCT_IN_DIM];
        x[0] = phase.sin() * 1.8;
        x[1] = phase.cos() * 1.8;
        x[2] = next_unit() * 0.8;
        x[3] = next_unit() * 2.5;
        x[4] = (phase * 0.5).sin();
        x[5] = (phase * 0.5).cos();
        for slot in &mut x[6..] {
            *slot = next_unit() * 0.9;
        }
        out.push(x);
    }
    out
}
