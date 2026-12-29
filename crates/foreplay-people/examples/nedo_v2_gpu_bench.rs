// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `#1070` + `#1058` Real `NEDO0001` portable WGSL GPU cloth optimizer benchmark.
//!
//! Benchmarks and cross-checks:
//! 1. 1-person `NedoNetGpu` vs CPU NEON/AVX2 `NedoNet::forward_into` (latency, speedup,
//!    exact parity on `moves`, `directions`, `alpha`, and Savile `energy_and_grad` `grad_rel_err`).
//! 2. `N`-person (`100` default) batched `NedoNetGpu` forward sharing ONE `454 KB` weight buffer.
//! 3. `N`-person zero-readback closed-loop `NedoClothBatchGpu` (`rounds` rounds + `17` posed
//!    `Person::anatomy.capsules()`, reporting `e0`, `ef`, `energy_drop_pct`, `capsule_max_pen_mm`).
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example nedo_v2_gpu_bench -- \
//!     [--weights <path>] [--garment t-shirt] [--edge 0.030] [--people 100] \
//!     [--rounds 4] [--iters 20] [--deterministic] [--profile] [--json]

#![forbid(unsafe_code)]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("nedo_v2_gpu_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    gpu_bench::run();
}

#[cfg(feature = "gpu")]
mod gpu_bench {
    use bevy_math::Vec3;
    use foreplay_drape::nedo::{
        DEFAULT_INITIAL_SCALE, MeshGraph, NEDO_PARAM_COUNT, NEDO_WIDTH, NedoHistory, NedoNet,
        NedoScratch, energy_and_grad, hinge_normals, predicted_positions,
    };
    use foreplay_people::closet::garment;
    use foreplay_people::nedo_gpu::{
        NedoClothBatchGpu, NedoNetGpu, max_capsule_penetration_m, posed_anatomy_capsules,
    };
    use foreplay_people::{Dressed, Person, PersonRecipe, PoseSpec};
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const REL_WEIGHTS_PATH: &str = "docs/amok/dec27-overhaul/artifacts/nedo_weights_v2.bin";
    const DEFAULT_GARMENT: &str = "t-shirt";

    fn default_weights_path() -> String {
        if let Ok(env_path) = std::env::var("NEDO_WEIGHTS_PATH") {
            if !env_path.is_empty() {
                return env_path;
            }
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            PathBuf::from("../..").join(REL_WEIGHTS_PATH),
            PathBuf::from("../../../fp-engine").join(REL_WEIGHTS_PATH),
            PathBuf::from("../../../../fp-engine").join(REL_WEIGHTS_PATH),
        ] {
            let candidate = manifest_dir.join(rel);
            if candidate.exists() {
                return candidate.to_string_lossy().into_owned();
            }
        }
        REL_WEIGHTS_PATH.to_string()
    }
    const DEFAULT_EDGE_M: f32 = 0.030;
    const DEFAULT_PEOPLE: usize = 100;
    const DEFAULT_ROUNDS: usize = 4;
    const DEFAULT_ITERS: usize = 20;
    const WARMUP_ITERS: usize = 5;
    const DT: f32 = 1.0 / 60.0;
    const HARDWARE_NOTE: &str = "Apple M5 Metal UMA; RTX 3070 unmeasured until x17 #958";

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out
    }

    fn fmt_f64(x: f64, dp: usize) -> String {
        if x.is_finite() {
            format!("{x:.dp$}")
        } else {
            "null".to_string()
        }
    }

    fn fmt_f32(x: f32, dp: usize) -> String {
        if x.is_finite() {
            format!("{x:.dp$}")
        } else {
            "null".to_string()
        }
    }

    fn percentile_f64(samples: &mut [f64], q: f64) -> f64 {
        if samples.is_empty() {
            return f64::NAN;
        }
        samples.sort_by(f64::total_cmp);
        let idx = ((samples.len() - 1) as f64 * q).round() as usize;
        samples[idx.min(samples.len() - 1)]
    }

    fn parse_usize_flag(flag: &str, raw: &str) -> usize {
        let val: usize = raw.parse().unwrap_or_else(|_| {
            eprintln!("invalid {flag} value: {raw}");
            std::process::exit(2);
        });
        if val == 0 {
            eprintln!("{flag} must be >= 1");
            std::process::exit(2);
        }
        val
    }

    fn parse_f32_flag(flag: &str, raw: &str) -> f32 {
        let val: f32 = raw.parse().unwrap_or_else(|_| {
            eprintln!("invalid {flag} value: {raw}");
            std::process::exit(2);
        });
        if !val.is_finite() || val <= 0.0 {
            eprintln!("{flag} must be finite and > 0");
            std::process::exit(2);
        }
        val
    }

    /// Deterministic descent-aligned `NedoNet` (`SiLU(x) - SiLU(-x) == x`) used when
    /// `--deterministic` is passed so parity and closed-loop energy drop remain meaningful.
    fn make_deterministic_descent_net() -> NedoNet {
        let mut w = vec![0.0f32; NEDO_PARAM_COUNT];
        let ww = NEDO_WIDTH;
        for o in 0..3 {
            w[o * 9 + o] = -1.0;
            w[(3 + o) * 9 + o] = 1.0;
            w[960 + o * ww + o] = 1.0;
            w[960 + o * ww + (3 + o)] = -1.0;
            w[960 + (3 + o) * ww + o] = -1.0;
            w[960 + (3 + o) * ww + (3 + o)] = 1.0;
            w[103_680 + o * ww + o] = 1.0;
            w[103_680 + o * ww + (3 + o)] = -1.0;
        }
        for o in 0..6 {
            w[94_368 + o * ww + o] = 1.0;
        }
        w[10_272..10_368].fill(1.0);
        w[19_776..19_872].fill(1.0);
        w[94_176..94_272].fill(1.0);
        w[113_571..113_574].fill(3.0_f32.ln());
        NedoNet::from_flat_weights(w).expect("deterministic descent NedoNet")
    }

    fn dressing_pose() -> PoseSpec {
        let mut p = PoseSpec::rest();
        p.rotate_sym("humerus", [0.0, 0.0, 1.0], -32.0);
        p
    }

    pub fn run() {
        let mut weights_path = default_weights_path();
        let mut garment_name = DEFAULT_GARMENT.to_string();
        let mut edge_m = DEFAULT_EDGE_M;
        let mut n_people = DEFAULT_PEOPLE;
        let mut rounds = DEFAULT_ROUNDS;
        let mut iters = DEFAULT_ITERS;
        let mut deterministic = false;
        let mut emit_json = false;
        let mut emit_profile = false;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--json" => emit_json = true,
                "--profile" => emit_profile = true,
                "--deterministic" => deterministic = true,
                "--weights" => {
                    weights_path = args.next().unwrap_or_else(|| {
                        eprintln!("--weights requires a path");
                        std::process::exit(2);
                    });
                }
                s if s.starts_with("--weights=") => {
                    weights_path = s["--weights=".len()..].to_string();
                }
                "--garment" => {
                    garment_name = args.next().unwrap_or_else(|| {
                        eprintln!("--garment requires a closet garment name");
                        std::process::exit(2);
                    });
                }
                s if s.starts_with("--garment=") => {
                    garment_name = s["--garment=".len()..].to_string();
                }
                "--edge" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--edge requires a positive float in metres");
                        std::process::exit(2);
                    });
                    edge_m = parse_f32_flag("--edge", &raw);
                }
                s if s.starts_with("--edge=") => {
                    edge_m = parse_f32_flag("--edge", &s["--edge=".len()..]);
                }
                "--people" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--people requires an integer >= 1");
                        std::process::exit(2);
                    });
                    n_people = parse_usize_flag("--people", &raw);
                }
                s if s.starts_with("--people=") => {
                    n_people = parse_usize_flag("--people", &s["--people=".len()..]);
                }
                "--rounds" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--rounds requires an integer >= 1");
                        std::process::exit(2);
                    });
                    rounds = parse_usize_flag("--rounds", &raw);
                }
                s if s.starts_with("--rounds=") => {
                    rounds = parse_usize_flag("--rounds", &s["--rounds=".len()..]);
                }
                "--iters" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--iters requires an integer >= 1");
                        std::process::exit(2);
                    });
                    iters = parse_usize_flag("--iters", &raw);
                }
                s if s.starts_with("--iters=") => {
                    iters = parse_usize_flag("--iters", &s["--iters=".len()..]);
                }
                other => {
                    eprintln!("unknown flag: {other}");
                    std::process::exit(2);
                }
            }
        }

        let net = if deterministic {
            make_deterministic_descent_net()
        } else {
            let path = Path::new(&weights_path);
            if !path.exists() {
                let esc_path = json_escape(&weights_path);
                println!(
                    "{{\n  \"probe\": \"nedo_v2_gpu_bench\",\n  \"status\": \"skipped_missing_weights\",\n  \"weights_path\": \"{esc_path}\"\n}}"
                );
                return;
            }
            let bytes = std::fs::read(path).unwrap_or_else(|e| {
                eprintln!("failed to read weights from {weights_path}: {e}");
                std::process::exit(1);
            });
            NedoNet::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("NedoNet::from_bytes failed: {e}");
                std::process::exit(1);
            })
        };

        // Dress a real foreplay-people Person with the requested closet garment.
        let person = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).expect("person");
        let mut dressed = Dressed::new(&person).expect("dressed");
        let item = garment(&garment_name).unwrap_or_else(|| {
            eprintln!("unknown closet garment: {garment_name}");
            std::process::exit(2);
        });
        let mut design = item.design;
        design.edge = edge_m;
        dressed.wear_loose(&design, &item.fabric);

        let n_verts = dressed.cloth.at.len();
        let graph = MeshGraph::from_cloth(&dressed.cloth);
        let n_comp = graph.num_components();
        let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

        // Reference CPU gradient and CPU NedoNet::forward_into benchmark (1 person).
        let y_pred_cpu = predicted_positions(&dressed.cloth, DT);
        let n0_cpu = hinge_normals(&dressed.cloth, &dressed.cloth.at);
        let mut cpu_grad = vec![Vec3::ZERO; n_verts];
        let _ = energy_and_grad(
            &dressed.cloth,
            &dressed.cloth.at,
            &y_pred_cpu,
            DT,
            &n0_cpu,
            &mut cpu_grad,
        );

        let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
        let init_ls_vec = vec![Vec3::splat(init_ls); n_comp];
        let mut cpu_scratch = NedoScratch::new();
        let mut cpu_moves = vec![Vec3::ZERO; n_verts];
        let mut cpu_hist = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
        net.forward_into(
            &cpu_grad,
            &mut cpu_hist,
            &pinned,
            &graph,
            &mut cpu_scratch,
            &mut cpu_moves,
        );
        let ref_moves = cpu_moves.clone();
        let ref_dirs = cpu_scratch.directions.clone();
        let ref_alpha = cpu_scratch.alpha.clone();

        for _ in 0..WARMUP_ITERS {
            cpu_hist.log_scale.fill(Vec3::splat(init_ls));
            net.forward_into(
                &cpu_grad,
                &mut cpu_hist,
                &pinned,
                &graph,
                &mut cpu_scratch,
                &mut cpu_moves,
            );
        }
        let mut cpu_fwd_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            cpu_hist.log_scale.fill(Vec3::splat(init_ls));
            let t0 = Instant::now();
            net.forward_into(
                &cpu_grad,
                &mut cpu_hist,
                &pinned,
                &graph,
                &mut cpu_scratch,
                &mut cpu_moves,
            );
            std::hint::black_box(&cpu_moves);
            cpu_fwd_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let cpu_fwd_p50_ms = percentile_f64(&mut cpu_fwd_samples, 0.50);

        // 1. 1-person NedoNetGpu parity + latency benchmark.
        let (dev_1, q_1, mut net_gpu_1) =
            NedoNetGpu::new_headless(&net, &graph, &pinned, 1).expect("1p NedoNetGpu");
        let adapter = net_gpu_1.adapter_name().to_string();
        let weights_bytes = net_gpu_1.weights_bytes();

        let gpu_out_1 = net_gpu_1
            .forward_batch(&dev_1, &q_1, &cpu_grad, &init_ls_vec, true)
            .expect("1p forward_batch");

        let parity_moves_max_err = gpu_out_1
            .moves
            .iter()
            .zip(&ref_moves)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        let parity_dirs_max_err = gpu_out_1
            .directions
            .iter()
            .zip(&ref_dirs)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        let parity_alpha_max_err = gpu_out_1
            .alpha
            .iter()
            .zip(&ref_alpha)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0f32, f32::max);

        for _ in 0..WARMUP_ITERS {
            net_gpu_1.write_log_scales(&q_1, &init_ls_vec);
            let mut enc = dev_1.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nedo_1p_warmup"),
            });
            net_gpu_1.encode_forward(&mut enc);
            q_1.submit([enc.finish()]);
            net_gpu_1.wait_idle(&dev_1);
        }
        let mut gpu_1p_samples = Vec::with_capacity(iters);
        let mut gpu_1p_ts_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            net_gpu_1.write_log_scales(&q_1, &init_ls_vec);
            let t0 = Instant::now();
            let mut enc = dev_1.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nedo_1p_bench"),
            });
            net_gpu_1.encode_forward(&mut enc);
            q_1.submit([enc.finish()]);
            net_gpu_1.wait_idle(&dev_1);
            gpu_1p_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some(ms) = net_gpu_1.read_last_gpu_ms(&dev_1, &q_1) {
                gpu_1p_ts_samples.push(f64::from(ms));
            }
        }
        let gpu_1p_fwd_p50_ms = percentile_f64(&mut gpu_1p_samples, 0.50);
        let gpu_1p_fwd_p99_ms = percentile_f64(&mut gpu_1p_samples, 0.99);
        let gpu_1p_fwd_ts_p50_ms = percentile_f64(&mut gpu_1p_ts_samples, 0.50);
        let speedup_1p_x = if gpu_1p_fwd_p50_ms > 0.0 {
            cpu_fwd_p50_ms / gpu_1p_fwd_p50_ms
        } else {
            f64::NAN
        };
        drop((dev_1, q_1, net_gpu_1));

        // 2. N-person NedoNetGpu forward benchmark (sharing ONE 454 KB weight buffer).
        let n_people_u32 = u32::try_from(n_people).expect("n_people u32");
        let (dev_n, q_n, mut net_gpu_n) =
            NedoNetGpu::new_headless(&net, &graph, &pinned, n_people_u32).expect("Np NedoNetGpu");
        let total_verts = net_gpu_n.total_verts();
        let mut batch_grads = Vec::with_capacity(total_verts as usize);
        for _ in 0..n_people {
            batch_grads.extend_from_slice(&cpu_grad);
        }
        let batch_ls = vec![Vec3::splat(init_ls); n_people * n_comp];
        net_gpu_n.upload_inputs(&q_n, &batch_grads, Some(&batch_ls), true);

        for _ in 0..WARMUP_ITERS {
            net_gpu_n.write_log_scales(&q_n, &batch_ls);
            let mut enc = dev_n.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nedo_np_warmup"),
            });
            net_gpu_n.encode_forward(&mut enc);
            q_n.submit([enc.finish()]);
            net_gpu_n.wait_idle(&dev_n);
        }
        let mut gpu_np_samples = Vec::with_capacity(iters);
        let mut gpu_np_ts_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            net_gpu_n.write_log_scales(&q_n, &batch_ls);
            let t0 = Instant::now();
            let mut enc = dev_n.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nedo_np_bench"),
            });
            net_gpu_n.encode_forward(&mut enc);
            q_n.submit([enc.finish()]);
            net_gpu_n.wait_idle(&dev_n);
            gpu_np_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some(ms) = net_gpu_n.read_last_gpu_ms(&dev_n, &q_n) {
                gpu_np_ts_samples.push(f64::from(ms));
            }
        }
        let gpu_100p_fwd_p50_ms = percentile_f64(&mut gpu_np_samples, 0.50);
        let gpu_100p_fwd_p99_ms = percentile_f64(&mut gpu_np_samples, 0.99);
        let gpu_100p_fwd_ts_p50_ms = percentile_f64(&mut gpu_np_ts_samples, 0.50);
        drop((dev_n, q_n, net_gpu_n));

        // 3. N-person closed-loop NedoClothBatchGpu (grad parity + energy drop + 17 capsules).
        let garments = [(&dressed.worn[0].sewn, &item.fabric)];
        let (dev_c, q_c, mut cloth_gpu) = NedoClothBatchGpu::from_cloth_headless(
            &net,
            &dressed.cloth,
            &garments,
            n_people_u32,
        )
        .expect("NedoClothBatchGpu");

        let gpu_grad_all = cloth_gpu
            .eval_grad_once(&dev_c, &q_c, DT)
            .expect("eval_grad_once");
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&gg, &gc) in gpu_grad_all[..n_verts].iter().zip(&cpu_grad) {
            let d = (gg - gc).as_dvec3();
            let c = gc.as_dvec3();
            diff_sq += d.length_squared();
            ref_sq += c.length_squared();
        }
        let grad_rel_err = diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12);

        let pose_mats = person
            .bone_matrices(&dressing_pose())
            .expect("dressing bone_matrices");
        let caps = posed_anatomy_capsules(&person.anatomy, &pose_mats);
        let caps_refs: Vec<&[foreplay_anatomy::soa::Capsule]> = vec![caps.as_slice(); n_people];

        // Seat loose garment cleanly outside the 17 posed capsules before measuring E0 -> Ef.
        cloth_gpu.project_capsules(&dev_c, &q_c, &caps_refs);
        let mut pos_stage = vec![Vec3::ZERO; total_verts as usize];
        cloth_gpu
            .read_positions(&dev_c, &q_c, &mut pos_stage)
            .expect("read seated positions");

        let mut eval_cloth = dressed.cloth.clone();
        eval_cloth.at.copy_from_slice(&pos_stage[..n_verts]);
        eval_cloth.speed.fill(Vec3::ZERO);
        let y_pred_eval = predicted_positions(&eval_cloth, DT);
        let n0_eval = hinge_normals(&eval_cloth, &eval_cloth.at);
        let mut eval_grad_scratch = vec![Vec3::ZERO; n_verts];
        let e0 = energy_and_grad(
            &eval_cloth,
            &eval_cloth.at,
            &y_pred_eval,
            DT,
            &n0_eval,
            &mut eval_grad_scratch,
        )
        .total();

        cloth_gpu.reset_net_history(&q_c);
        cloth_gpu.step_batch(&dev_c, &q_c, &caps_refs, DT, rounds as u32, true);
        cloth_gpu
            .read_positions(&dev_c, &q_c, &mut pos_stage)
            .expect("read post-step positions");

        let ef = energy_and_grad(
            &eval_cloth,
            &pos_stage[..n_verts],
            &y_pred_eval,
            DT,
            &n0_eval,
            &mut eval_grad_scratch,
        )
        .total();
        let energy_drop_pct = if e0.is_finite() && ef.is_finite() && e0 > 0.0 {
            (e0 - ef) / e0 * 100.0
        } else {
            f64::NAN
        };
        let clearance = item.fabric.thick + cloth_gpu.body_margin();
        let capsule_max_pen_mm =
            max_capsule_penetration_m(&pos_stage[..n_verts], &pinned, &caps, clearance) * 1000.0;
        let mut all_finite = pos_stage.iter().all(|p| p.is_finite());

        // Timed steady-state zero-readback closed-loop GPU step_batch benchmark.
        for _ in 0..WARMUP_ITERS {
            cloth_gpu.step_batch(&dev_c, &q_c, &caps_refs, DT, rounds as u32, true);
            cloth_gpu.wait_idle(&dev_c);
        }
        let mut gpu_step_samples = Vec::with_capacity(iters);
        let mut gpu_step_ts_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            cloth_gpu.step_batch(&dev_c, &q_c, &caps_refs, DT, rounds as u32, true);
            cloth_gpu.wait_idle(&dev_c);
            gpu_step_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            if let Some(ms) = cloth_gpu.read_last_gpu_ms(&dev_c, &q_c) {
                gpu_step_ts_samples.push(f64::from(ms));
            }
        }
        cloth_gpu
            .read_positions(&dev_c, &q_c, &mut pos_stage)
            .expect("read final positions");
        if !pos_stage.iter().all(|p| p.is_finite()) {
            all_finite = false;
        }
        let gpu_100p_step_p50_ms = percentile_f64(&mut gpu_step_samples, 0.50);
        let gpu_100p_step_p99_ms = percentile_f64(&mut gpu_step_samples, 0.99);
        let gpu_100p_step_ts_p50_ms = percentile_f64(&mut gpu_step_ts_samples, 0.50);

        let esc_path = json_escape(&weights_path);
        let esc_garment = json_escape(&garment_name);
        let esc_adapter = json_escape(&adapter);
        let esc_hw = json_escape(HARDWARE_NOTE);

        if emit_json {
            println!(
                "{{\n\
  \"probe\": \"nedo_v2_gpu_bench\",\n\
  \"status\": \"ok\",\n\
  \"adapter\": \"{esc_adapter}\",\n\
  \"hardware_note\": \"{esc_hw}\",\n\
  \"deterministic\": {deterministic},\n\
  \"weights_path\": \"{esc_path}\",\n\
  \"weights_bytes\": {weights_bytes},\n\
  \"garment\": \"{esc_garment}\",\n\
  \"edge_m\": {},\n\
  \"people\": {n_people},\n\
  \"verts_per_person\": {n_verts},\n\
  \"total_verts\": {total_verts},\n\
  \"components_per_person\": {n_comp},\n\
  \"capsules_per_person\": {},\n\
  \"rounds\": {rounds},\n\
  \"iters\": {iters},\n\
  \"cpu_fwd_p50_ms\": {},\n\
  \"gpu_1p_fwd_p50_ms\": {},\n\
  \"gpu_1p_fwd_p99_ms\": {},\n\
  \"gpu_1p_fwd_ts_p50_ms\": {},\n\
  \"speedup_1p_x\": {},\n\
  \"parity_moves_max_err\": {},\n\
  \"parity_dirs_max_err\": {},\n\
  \"parity_alpha_max_err\": {},\n\
  \"grad_rel_err\": {},\n\
  \"gpu_100p_fwd_p50_ms\": {},\n\
  \"gpu_100p_fwd_p99_ms\": {},\n\
  \"gpu_100p_fwd_ts_p50_ms\": {},\n\
  \"gpu_100p_step_p50_ms\": {},\n\
  \"gpu_100p_step_p99_ms\": {},\n\
  \"gpu_100p_step_ts_p50_ms\": {},\n\
  \"e0\": {},\n\
  \"ef\": {},\n\
  \"energy_drop_pct\": {},\n\
  \"capsule_max_pen_mm\": {},\n\
  \"all_finite\": {all_finite}\n\
}}",
                fmt_f32(edge_m, 4),
                caps.len(),
                fmt_f64(cpu_fwd_p50_ms, 3),
                fmt_f64(gpu_1p_fwd_p50_ms, 3),
                fmt_f64(gpu_1p_fwd_p99_ms, 3),
                fmt_f64(gpu_1p_fwd_ts_p50_ms, 3),
                fmt_f64(speedup_1p_x, 2),
                fmt_f32(parity_moves_max_err, 8),
                fmt_f32(parity_dirs_max_err, 8),
                fmt_f32(parity_alpha_max_err, 8),
                fmt_f64(grad_rel_err, 8),
                fmt_f64(gpu_100p_fwd_p50_ms, 3),
                fmt_f64(gpu_100p_fwd_p99_ms, 3),
                fmt_f64(gpu_100p_fwd_ts_p50_ms, 3),
                fmt_f64(gpu_100p_step_p50_ms, 3),
                fmt_f64(gpu_100p_step_p99_ms, 3),
                fmt_f64(gpu_100p_step_ts_p50_ms, 3),
                fmt_f64(e0, 4),
                fmt_f64(ef, 4),
                fmt_f64(energy_drop_pct, 2),
                fmt_f32(capsule_max_pen_mm, 4),
            );
        } else {
            println!(
                "nedo_v2_gpu_bench | {adapter} | {HARDWARE_NOTE}\n\
                 garment={garment_name} edge={edge_m:.3} m | people={n_people} ({n_verts} v/p, {total_verts} total, {weights_bytes} B weights)\n\
                 1p forward: cpu_p50={:.3} ms | gpu_p50={:.3} ms (p99={:.3} ms, ts={:.3} ms) | speedup={:.2}x\n\
                 parity: moves_err={:.3e} dirs_err={:.3e} alpha_err={:.3e} | grad_rel_err={:.3e}\n\
                 {n_people}p forward: gpu_p50={:.3} ms (p99={:.3} ms, ts={:.3} ms)\n\
                 {n_people}p closed-loop ({rounds}r, {} caps): gpu_p50={:.3} ms (p99={:.3} ms, ts={:.3} ms)\n\
                 physics: E0={:.4} -> Ef={:.4} (drop={:.2}%) | max_cap_pen={:.4} mm | all_finite={all_finite}",
                cpu_fwd_p50_ms,
                gpu_1p_fwd_p50_ms,
                gpu_1p_fwd_p99_ms,
                gpu_1p_fwd_ts_p50_ms,
                speedup_1p_x,
                parity_moves_max_err,
                parity_dirs_max_err,
                parity_alpha_max_err,
                grad_rel_err,
                gpu_100p_fwd_p50_ms,
                gpu_100p_fwd_p99_ms,
                gpu_100p_fwd_ts_p50_ms,
                caps.len(),
                gpu_100p_step_p50_ms,
                gpu_100p_step_p99_ms,
                gpu_100p_step_ts_p50_ms,
                e0,
                ef,
                energy_drop_pct,
                capsule_max_pen_mm,
            );
            if emit_profile {
                let fwd_gflops_1p =
                    (205_056.0 * (n_verts as f64) + 19_008.0 * (n_comp as f64)) * 1e-9;
                let fwd_gflops_np = fwd_gflops_1p * (n_people as f64);
                let gflops_s_1p = if gpu_1p_fwd_ts_p50_ms > 0.0 {
                    fwd_gflops_1p / (gpu_1p_fwd_ts_p50_ms * 1e-3)
                } else {
                    f64::NAN
                };
                let gflops_s_np = if gpu_100p_fwd_ts_p50_ms > 0.0 {
                    fwd_gflops_np / (gpu_100p_fwd_ts_p50_ms * 1e-3)
                } else {
                    f64::NAN
                };
                let step_ms_per_person = gpu_100p_step_ts_p50_ms / (n_people as f64);
                println!(
                    "profile: 1p_fwd={fwd_gflops_1p:.4} GFLOP ({gflops_s_1p:.1} GFLOP/s ts) | \
                     {n_people}p_fwd={fwd_gflops_np:.2} GFLOP ({gflops_s_np:.1} GFLOP/s ts) | \
                     step_ts={step_ms_per_person:.4} ms/person"
                );
            }
        }
    }
}
