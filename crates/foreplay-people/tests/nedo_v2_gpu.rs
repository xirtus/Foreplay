// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]
#![forbid(unsafe_code)]

use bevy_math::{Affine3A, Quat, Vec3};
use foreplay_drape::nedo::{
    DEFAULT_INITIAL_SCALE, MeshGraph, NEDO_PARAM_COUNT, NEDO_WIDTH, NedoHistory, NedoNet,
    NedoScratch, energy_and_grad, hinge_normals, predicted_positions,
};
use foreplay_people::closet::garment;
use foreplay_people::muscles_gpu::MuscleGpuFrame;
use foreplay_people::nedo_gpu::{
    NedoClothBatchGpu, NedoGemmPrecision, NedoNetGpu, max_capsule_penetration_m,
    posed_anatomy_capsules,
};
use foreplay_people::{
    Dressed, Flesh, FleshDrive, Motion, MovingMusclesBatchGpu, Person, PersonRecipe, PoseSpec,
};
use std::path::PathBuf;

const REL_WEIGHTS_PATH: &str = "docs/amok/dec27-overhaul/artifacts/nedo_weights_v2.bin";
const DT: f32 = 1.0 / 60.0;

fn resolve_real_weights_path() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("NEDO_WEIGHTS_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        PathBuf::from("../..").join(REL_WEIGHTS_PATH),
        PathBuf::from("../../../fp-engine").join(REL_WEIGHTS_PATH),
        PathBuf::from("../../../../fp-engine").join(REL_WEIGHTS_PATH),
    ] {
        let p = manifest_dir.join(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn make_tshirt_dressed() -> (Person, Dressed, foreplay_drape::Fabric) {
    let person = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).expect("person");
    let mut dressed = Dressed::new(&person).expect("dressed");
    let item = garment("t-shirt").expect("t-shirt garment");
    let mut design = item.design;
    design.edge = 0.030;
    dressed.wear_loose(&design, &item.fabric);
    (person, dressed, item.fabric)
}

fn dressing_pose() -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -32.0);
    p
}

/// Starts from `NedoNet::new_deterministic(seed)` and populates the final `dir1`/`scl1`
/// heads with seeded non-zero weights so every single layer (`enc0` through `dir1`/`scl1`)
/// produces rich non-zero outputs and multi-round history carryover.
fn make_nonzero_head_net(seed: u64) -> NedoNet {
    let base = NedoNet::new_deterministic(seed);
    let mut weights = base.as_flat_weights().to_vec();
    let mut state = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 40) as u32;
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let bound = 1.0 / (NEDO_WIDTH as f32).sqrt();
    // dir1_w [103_680..103_968], dir1_b [103_968..103_971]
    for v in &mut weights[103_680..103_971] {
        *v = next_u() * bound;
    }
    // scl1_w [113_283..113_571], scl1_b [113_571..113_574]
    for v in &mut weights[113_283..113_571] {
        *v = next_u() * bound;
    }
    for v in &mut weights[113_571..113_574] {
        *v = 3.0_f32.ln() + next_u() * 0.4;
    }
    NedoNet::from_flat_weights(weights).expect("non-zero head NedoNet")
}

/// Analytic strict-descent `NedoNet` (`SiLU(x) - SiLU(-x) == x`) used as fallback
/// when real trained `nedo_weights_v2.bin` is not present on disk.
fn make_descent_fallback_net() -> NedoNet {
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
    NedoNet::from_flat_weights(w).expect("descent fallback NedoNet")
}

fn verify_net_two_round_parity(
    label: &str,
    net: &NedoNet,
    graph: &MeshGraph,
    pinned: &[bool],
    grad0: &[Vec3],
    grad1: &[Vec3],
    n_people: u32,
) {
    let n_verts = grad0.len();
    let n_comp = graph.num_components();
    let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();

    // CPU reference across 2 consecutive rounds with history carryover.
    let mut cpu_hist = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
    let mut cpu_scratch = NedoScratch::new();
    let mut cpu_moves0 = vec![Vec3::ZERO; n_verts];
    net.forward_into(
        grad0,
        &mut cpu_hist,
        pinned,
        graph,
        &mut cpu_scratch,
        &mut cpu_moves0,
    );
    let cpu_dirs0 = cpu_scratch.directions.clone();
    let cpu_alpha0 = cpu_scratch.alpha.clone();

    let mut cpu_moves1 = vec![Vec3::ZERO; n_verts];
    net.forward_into(
        grad1,
        &mut cpu_hist,
        pinned,
        graph,
        &mut cpu_scratch,
        &mut cpu_moves1,
    );
    let cpu_dirs1 = cpu_scratch.directions.clone();
    let cpu_alpha1 = cpu_scratch.alpha.clone();

    // GPU batched execution (n_people identical clones).
    let (dev, q, mut gpu) =
        NedoNetGpu::new_headless(net, graph, pinned, n_people).expect("NedoNetGpu::new_headless");
    assert_eq!(gpu.weights_bytes(), (NEDO_PARAM_COUNT * 4) as u64);

    let mut batch_g0 = Vec::with_capacity(n_people as usize * n_verts);
    let mut batch_g1 = Vec::with_capacity(n_people as usize * n_verts);
    for _ in 0..n_people {
        batch_g0.extend_from_slice(grad0);
        batch_g1.extend_from_slice(grad1);
    }
    let init_ls_batch = vec![Vec3::splat(init_ls); n_people as usize * n_comp];

    let out0 = gpu
        .forward_batch(&dev, &q, &batch_g0, &init_ls_batch, true)
        .expect("round 0 forward_batch");
    // Round 1 carries on-GPU last_gradient, last_update, and log_scale (log_scales = &[]).
    let out1 = gpu
        .forward_batch(&dev, &q, &batch_g1, &[], false)
        .expect("round 1 forward_batch");

    for (round_idx, (out, ref_m, ref_d, ref_a)) in [
        (&out0, &cpu_moves0, &cpu_dirs0, &cpu_alpha0),
        (&out1, &cpu_moves1, &cpu_dirs1, &cpu_alpha1),
    ]
    .into_iter()
    .enumerate()
    {
        let mut moves_err = 0.0f32;
        let mut dirs_err = 0.0f32;
        let mut alpha_err = 0.0f32;
        for (a, b) in out.moves[..n_verts].iter().zip(ref_m) {
            moves_err = moves_err.max((*a - *b).abs().max_element());
        }
        for (a, b) in out.directions[..n_verts].iter().zip(ref_d) {
            dirs_err = dirs_err.max((*a - *b).abs().max_element());
        }
        for (a, b) in out.alpha[..n_comp].iter().zip(ref_a) {
            alpha_err = alpha_err.max((*a - *b).abs());
        }
        assert!(
            moves_err < 2.0e-4,
            "{label} round {round_idx}: moves max err {moves_err:.6e} >= 2e-4"
        );
        assert!(
            dirs_err < 2.0e-4,
            "{label} round {round_idx}: directions max err {dirs_err:.6e} >= 2e-4"
        );
        assert!(
            alpha_err < 2.0e-4,
            "{label} round {round_idx}: alpha max err {alpha_err:.6e} >= 2e-4"
        );

        // Verify batched clones are bit-identical across people 1..n_people.
        for p in 1..n_people as usize {
            let v0 = p * n_verts;
            let c0 = p * n_comp;
            assert_eq!(
                out.moves[v0..v0 + n_verts],
                out.moves[..n_verts],
                "{label} round {round_idx}: person {p} moves diverged from person 0"
            );
            assert_eq!(
                out.directions[v0..v0 + n_verts],
                out.directions[..n_verts],
                "{label} round {round_idx}: person {p} directions diverged from person 0"
            );
            assert_eq!(
                out.alpha[c0..c0 + n_comp],
                out.alpha[..n_comp],
                "{label} round {round_idx}: person {p} alpha diverged from person 0"
            );
        }
    }
}

#[test]
fn nedo_net_gpu_matches_cpu_forward_on_tshirt() {
    let (_person, mut dressed, _fabric) = make_tshirt_dressed();
    let n_verts = dressed.cloth.at.len();
    // Pin a small collar subset so pinned-mask handling is exercised on both CPU and GPU.
    let y_max = dressed
        .cloth
        .at
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    for i in 0..n_verts {
        if dressed.cloth.at[i].y > y_max - 0.015 {
            dressed.cloth.light[i] = 0.0;
        }
    }
    let graph = MeshGraph::from_cloth(&dressed.cloth);
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let y_pred = predicted_positions(&dressed.cloth, DT);
    let n0 = hinge_normals(&dressed.cloth, &dressed.cloth.at);
    let mut grad0 = vec![Vec3::ZERO; n_verts];
    let _ = energy_and_grad(
        &dressed.cloth,
        &dressed.cloth.at,
        &y_pred,
        DT,
        &n0,
        &mut grad0,
    );
    // Perturb gradients for round 1 to thoroughly test multi-round history carryover.
    let grad1: Vec<Vec3> = grad0
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let phase = (i as f32) * 0.13;
            g * 0.75 + Vec3::new(phase.sin() * 0.05, -0.03, phase.cos() * 0.04)
        })
        .collect();

    // 1. Deterministic NedoNet::new_deterministic(1070) (zero-init heads).
    let det_net = NedoNet::new_deterministic(1070);
    verify_net_two_round_parity("det_1070", &det_net, &graph, &pinned, &grad0, &grad1, 4);

    // 2. Non-zero final heads (full end-to-end activation across all 14 dispatches + 4 clones).
    let rich_net = make_nonzero_head_net(1070);
    verify_net_two_round_parity("nonzero_1070", &rich_net, &graph, &pinned, &grad0, &grad1, 4);

    // 3. Real trained #1070 NEDO0001 weights if present locally.
    if let Some(real_path) = resolve_real_weights_path() {
        let bytes = std::fs::read(&real_path).expect("read nedo_weights_v2.bin");
        let real_net = NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin");
        verify_net_two_round_parity("trained_v2", &real_net, &graph, &pinned, &grad0, &grad1, 4);
    }
}

#[test]
fn nedo_cloth_gpu_grad_matches_savile_and_reduces_energy() {
    let (person, dressed, fabric) = make_tshirt_dressed();
    let n_verts = dressed.cloth.at.len();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let net = if let Some(real_path) = resolve_real_weights_path() {
        let bytes = std::fs::read(&real_path).expect("read nedo_weights_v2.bin");
        NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin")
    } else {
        make_descent_fallback_net()
    };

    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_people = 2u32;
    let (dev, q, mut cloth_gpu) =
        NedoClothBatchGpu::from_cloth_headless(&net, &dressed.cloth, &garments, n_people)
            .expect("NedoClothBatchGpu::from_cloth_headless");

    // 1. Verify GPU energy_and_grad parity against Savile CPU f64 reference (< 2e-3 rel err).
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

    let gpu_grad = cloth_gpu
        .eval_grad_once(&dev, &q, DT)
        .expect("eval_grad_once");
    assert_eq!(gpu_grad.len(), n_people as usize * n_verts);
    assert_eq!(
        gpu_grad[n_verts..2 * n_verts],
        gpu_grad[..n_verts],
        "batched clones must produce bit-identical gradients"
    );

    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&gg, &gc) in gpu_grad[..n_verts].iter().zip(&cpu_grad) {
        let d = (gg - gc).as_dvec3();
        let c = gc.as_dvec3();
        diff_sq += d.length_squared();
        ref_sq += c.length_squared();
    }
    let grad_rel_err = diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12);
    assert!(
        grad_rel_err < 2.0e-3,
        "GPU energy_and_grad rel err {grad_rel_err:.6e} >= 2e-3"
    );

    // 2. Run closed-loop step_batch with 17 posed Person::anatomy.capsules().
    let mats = person
        .bone_matrices(&dressing_pose())
        .expect("dressing bone_matrices");
    let caps = posed_anatomy_capsules(&person.anatomy, &mats);
    assert_eq!(caps.len(), 17, "expected 17 anatomy capsules");
    let caps_refs = [caps.as_slice(), caps.as_slice()];

    // Seat loose garment cleanly outside the 17 capsules before evaluating E0 -> Ef.
    cloth_gpu.project_capsules(&dev, &q, &caps_refs);
    let mut pos = vec![Vec3::ZERO; n_people as usize * n_verts];
    cloth_gpu
        .read_positions(&dev, &q, &mut pos)
        .expect("read seated positions");

    let mut eval_cloth = dressed.cloth.clone();
    eval_cloth.at.copy_from_slice(&pos[..n_verts]);
    eval_cloth.speed.fill(Vec3::ZERO);
    let y_pred_eval = predicted_positions(&eval_cloth, DT);
    let n0_eval = hinge_normals(&eval_cloth, &eval_cloth.at);
    let mut grad_tmp = vec![Vec3::ZERO; n_verts];
    let e0 = energy_and_grad(
        &eval_cloth,
        &eval_cloth.at,
        &y_pred_eval,
        DT,
        &n0_eval,
        &mut grad_tmp,
    )
    .total();

    cloth_gpu.reset_net_history(&q);
    cloth_gpu.step_batch(&dev, &q, &caps_refs, DT, 4, true);
    cloth_gpu
        .read_positions(&dev, &q, &mut pos)
        .expect("read post-step positions");

    assert!(
        pos.iter().all(|p| p.is_finite()),
        "non-finite vertex position after step_batch"
    );
    assert_eq!(
        pos[n_verts..2 * n_verts],
        pos[..n_verts],
        "batched clones must stay bit-identical after step_batch"
    );

    let ef = energy_and_grad(
        &eval_cloth,
        &pos[..n_verts],
        &y_pred_eval,
        DT,
        &n0_eval,
        &mut grad_tmp,
    )
    .total();
    assert!(
        ef.is_finite() && ef < e0,
        "expected potential energy drop after step_batch: E0={e0:.6} -> Ef={ef:.6}"
    );

    let clearance = fabric.thick + cloth_gpu.body_margin();
    let max_pen_mm =
        max_capsule_penetration_m(&pos[..n_verts], &pinned, &caps, clearance) * 1000.0;
    assert!(
        max_pen_mm < 0.1,
        "max capsule penetration {max_pen_mm:.4} mm >= 0.1 mm"
    );
}

fn verify_net_two_round_f16_parity(
    label: &str,
    net: &NedoNet,
    graph: &MeshGraph,
    pinned: &[bool],
    grad0: &[Vec3],
    grad1: &[Vec3],
    n_people: u32,
) {
    let n_verts = grad0.len();
    let n_comp = graph.num_components();
    let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();

    let mut cpu_hist = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
    let mut cpu_scratch = NedoScratch::new();
    let mut cpu_moves0 = vec![Vec3::ZERO; n_verts];
    net.forward_into(
        grad0,
        &mut cpu_hist,
        pinned,
        graph,
        &mut cpu_scratch,
        &mut cpu_moves0,
    );
    let cpu_dirs0 = cpu_scratch.directions.clone();
    let cpu_alpha0 = cpu_scratch.alpha.clone();

    let mut cpu_moves1 = vec![Vec3::ZERO; n_verts];
    net.forward_into(
        grad1,
        &mut cpu_hist,
        pinned,
        graph,
        &mut cpu_scratch,
        &mut cpu_moves1,
    );
    let cpu_dirs1 = cpu_scratch.directions.clone();
    let cpu_alpha1 = cpu_scratch.alpha.clone();

    let (dev, q, mut gpu) =
        NedoNetGpu::new_headless_with_precision(net, graph, pinned, n_people, NedoGemmPrecision::F16)
            .expect("NedoNetGpu::new_headless_with_precision(F16)");
    let expected_f16 = dev.features().contains(wgpu::Features::SHADER_F16);
    assert_eq!(
        gpu.is_f16_active(),
        expected_f16,
        "{label}: is_f16_active must match device SHADER_F16 capability"
    );
    assert_eq!(gpu.weights_bytes(), (NEDO_PARAM_COUNT * 4) as u64);
    assert_eq!(
        gpu.gemm_weights_bytes(),
        if expected_f16 { 227_152 } else { 454_304 },
        "{label}: unexpected gemm_weights_bytes"
    );

    let mut batch_g0 = Vec::with_capacity(n_people as usize * n_verts);
    let mut batch_g1 = Vec::with_capacity(n_people as usize * n_verts);
    for _ in 0..n_people {
        batch_g0.extend_from_slice(grad0);
        batch_g1.extend_from_slice(grad1);
    }
    let init_ls_batch = vec![Vec3::splat(init_ls); n_people as usize * n_comp];

    let out0 = gpu
        .forward_batch(&dev, &q, &batch_g0, &init_ls_batch, true)
        .expect("f16 round 0 forward_batch");
    let out1 = gpu
        .forward_batch(&dev, &q, &batch_g1, &[], false)
        .expect("f16 round 1 forward_batch");

    let (moves_tol, dirs_tol, alpha_tol) = if gpu.is_f16_active() {
        (2.5e-3f32, 3.0e-3f32, 1.0e-2f32)
    } else {
        (2.0e-4f32, 2.0e-4f32, 2.0e-4f32)
    };

    for (round_idx, (out, ref_m, ref_d, ref_a)) in [
        (&out0, &cpu_moves0, &cpu_dirs0, &cpu_alpha0),
        (&out1, &cpu_moves1, &cpu_dirs1, &cpu_alpha1),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            out.moves.iter().all(|v| v.is_finite())
                && out.directions.iter().all(|v| v.is_finite())
                && out.alpha.iter().all(|v| v.is_finite())
                && out.log_scale.iter().all(|v| v.is_finite()),
            "{label} round {round_idx}: non-finite output detected"
        );

        let mut moves_err = 0.0f32;
        let mut dirs_err = 0.0f32;
        let mut alpha_err = 0.0f32;
        for (a, b) in out.moves[..n_verts].iter().zip(ref_m) {
            moves_err = moves_err.max((*a - *b).abs().max_element());
        }
        for (a, b) in out.directions[..n_verts].iter().zip(ref_d) {
            dirs_err = dirs_err.max((*a - *b).abs().max_element());
        }
        for (a, b) in out.alpha[..n_comp].iter().zip(ref_a) {
            alpha_err = alpha_err.max((*a - *b).abs());
        }
        assert!(
            moves_err < moves_tol,
            "{label} round {round_idx}: moves max err {moves_err:.6e} >= {moves_tol:.1e}"
        );
        assert!(
            dirs_err < dirs_tol,
            "{label} round {round_idx}: directions max err {dirs_err:.6e} >= {dirs_tol:.1e}"
        );
        assert!(
            alpha_err < alpha_tol,
            "{label} round {round_idx}: alpha max err {alpha_err:.6e} >= {alpha_tol:.1e}"
        );

        for p in 1..n_people as usize {
            let v0 = p * n_verts;
            let c0 = p * n_comp;
            assert_eq!(
                out.moves[v0..v0 + n_verts],
                out.moves[..n_verts],
                "{label} round {round_idx}: person {p} moves diverged"
            );
            assert_eq!(
                out.directions[v0..v0 + n_verts],
                out.directions[..n_verts],
                "{label} round {round_idx}: person {p} directions diverged"
            );
            assert_eq!(
                out.alpha[c0..c0 + n_comp],
                out.alpha[..n_comp],
                "{label} round {round_idx}: person {p} alpha diverged"
            );
        }
    }
}

#[test]
fn nedo_f16_gemm_matches_f32_and_cpu_within_tolerance() {
    let (_person, mut dressed_pin, _fabric_pin) = make_tshirt_dressed();
    let n_verts = dressed_pin.cloth.at.len();
    let y_max = dressed_pin
        .cloth
        .at
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    for i in 0..n_verts {
        if dressed_pin.cloth.at[i].y > y_max - 0.015 {
            dressed_pin.cloth.light[i] = 0.0;
        }
    }
    let graph = MeshGraph::from_cloth(&dressed_pin.cloth);
    let pinned: Vec<bool> = dressed_pin.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let y_pred = predicted_positions(&dressed_pin.cloth, DT);
    let n0 = hinge_normals(&dressed_pin.cloth, &dressed_pin.cloth.at);
    let mut grad0 = vec![Vec3::ZERO; n_verts];
    let _ = energy_and_grad(
        &dressed_pin.cloth,
        &dressed_pin.cloth.at,
        &y_pred,
        DT,
        &n0,
        &mut grad0,
    );
    let grad1: Vec<Vec3> = grad0
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let phase = (i as f32) * 0.13;
            g * 0.75 + Vec3::new(phase.sin() * 0.05, -0.03, phase.cos() * 0.04)
        })
        .collect();

    let rich_net = make_nonzero_head_net(1070);

    // 1. Explicitly verify graceful fallback to F32 on a device created without SHADER_F16.
    {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("GPU adapter");
        let (dev_no_f16, q_no_f16) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("nedo_no_f16_fallback_test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .expect("no-f16 device");
        let mut fallback_gpu = NedoNetGpu::new_with_precision(
            &dev_no_f16,
            &q_no_f16,
            &rich_net,
            &graph,
            &pinned,
            2,
            NedoGemmPrecision::F16,
        )
        .expect("graceful F16->F32 fallback");
        assert!(
            !fallback_gpu.is_f16_active(),
            "device without SHADER_F16 must fall back cleanly to F32"
        );
        assert_eq!(fallback_gpu.gemm_weights_bytes(), 454_304);

        let n_comp = graph.num_components();
        let init_ls = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
        let mut cpu_hist = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
        let mut cpu_scratch = NedoScratch::new();
        let mut cpu_moves = vec![Vec3::ZERO; n_verts];
        rich_net.forward_into(
            &grad0,
            &mut cpu_hist,
            &pinned,
            &graph,
            &mut cpu_scratch,
            &mut cpu_moves,
        );
        let mut batch_g = Vec::with_capacity(2 * n_verts);
        batch_g.extend_from_slice(&grad0);
        batch_g.extend_from_slice(&grad0);
        let batch_ls = vec![Vec3::splat(init_ls); 2 * n_comp];
        let out = fallback_gpu
            .forward_batch(&dev_no_f16, &q_no_f16, &batch_g, &batch_ls, true)
            .expect("fallback forward_batch");
        let moves_err = out.moves[..n_verts]
            .iter()
            .zip(&cpu_moves)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        assert!(
            moves_err < 2.0e-4,
            "fallback F32 moves err {moves_err:.6e} >= 2e-4"
        );
    }

    // 2. NedoNetGpu headless F16 parity (2 rounds with carryover) on synthetic + real weights.
    // Ensure total_verts > 4,096 so multi-chunk vec4<f16> tmp_mlp (MLP_CHUNK_ROWS_F16 = 4,096),
    // non-zero src_row_off/dst_row_off, and partial BM=64 tail rows are always exercised.
    let n_people_f16 = (4_096u32 / (n_verts as u32)).max(3) + 1;
    assert!(
        (n_people_f16 as usize) * n_verts > 4_096,
        "expected multi-chunk F16 batch > 4,096 rows"
    );
    verify_net_two_round_f16_parity(
        "nonzero_1070_f16",
        &rich_net,
        &graph,
        &pinned,
        &grad0,
        &grad1,
        n_people_f16,
    );

    let real_net_opt = resolve_real_weights_path().map(|p| {
        let bytes = std::fs::read(&p).expect("read nedo_weights_v2.bin");
        NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin")
    });
    if let Some(ref real_net) = real_net_opt {
        verify_net_two_round_f16_parity(
            "trained_v2_f16",
            real_net,
            &graph,
            &pinned,
            &grad0,
            &grad1,
            n_people_f16,
        );
    }

    // 3. Closed-loop NedoClothBatchGpu F16 vs F32 (exercising prepare_step + encode_step).
    let (person, dressed, fabric) = make_tshirt_dressed();
    let n_verts_cloth = dressed.cloth.at.len();
    let pinned_cloth: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();
    let net = real_net_opt.unwrap_or_else(make_descent_fallback_net);

    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_people = 2u32;

    let (dev_f32, q_f32, mut cloth_f32) = NedoClothBatchGpu::from_cloth_headless_with_precision(
        &net,
        &dressed.cloth,
        &garments,
        n_people,
        NedoGemmPrecision::F32,
    )
    .expect("NedoClothBatchGpu F32");
    assert!(!cloth_f32.is_f16_active());

    let (dev_f16, q_f16, mut cloth_f16) = NedoClothBatchGpu::from_cloth_headless_with_precision(
        &net,
        &dressed.cloth,
        &garments,
        n_people,
        NedoGemmPrecision::F16,
    )
    .expect("NedoClothBatchGpu F16");
    assert_eq!(
        cloth_f16.is_f16_active(),
        dev_f16.features().contains(wgpu::Features::SHADER_F16)
    );

    let mats = person
        .bone_matrices(&dressing_pose())
        .expect("dressing bone_matrices");
    let caps = posed_anatomy_capsules(&person.anatomy, &mats);
    assert_eq!(caps.len(), 17, "expected 17 anatomy capsules");
    let caps_refs = [caps.as_slice(), caps.as_slice()];

    cloth_f32.project_capsules(&dev_f32, &q_f32, &caps_refs);
    cloth_f16.project_capsules(&dev_f16, &q_f16, &caps_refs);

    let mut pos_f32 = vec![Vec3::ZERO; n_people as usize * n_verts_cloth];
    let mut pos_f16 = vec![Vec3::ZERO; n_people as usize * n_verts_cloth];
    cloth_f32
        .read_positions(&dev_f32, &q_f32, &mut pos_f32)
        .expect("read seated F32 positions");
    cloth_f16
        .read_positions(&dev_f16, &q_f16, &mut pos_f16)
        .expect("read seated F16 positions");

    let mut eval_cloth = dressed.cloth.clone();
    eval_cloth.at.copy_from_slice(&pos_f32[..n_verts_cloth]);
    eval_cloth.speed.fill(Vec3::ZERO);
    let y_pred_eval = predicted_positions(&eval_cloth, DT);
    let n0_eval = hinge_normals(&eval_cloth, &eval_cloth.at);
    let mut grad_tmp = vec![Vec3::ZERO; n_verts_cloth];
    let e0 = energy_and_grad(
        &eval_cloth,
        &eval_cloth.at,
        &y_pred_eval,
        DT,
        &n0_eval,
        &mut grad_tmp,
    )
    .total();

    cloth_f32.reset_net_history(&q_f32);
    cloth_f32.step_batch(&dev_f32, &q_f32, &caps_refs, DT, 4, true);
    cloth_f32
        .read_positions(&dev_f32, &q_f32, &mut pos_f32)
        .expect("read post-step F32 positions");

    // Exercise prepare_step + shared CommandEncoder + encode_step on the F16 batch.
    cloth_f16.reset_net_history(&q_f16);
    cloth_f16.prepare_step(&dev_f16, &q_f16, &caps_refs, DT, true);
    let mut shared_enc = dev_f16.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nedo_f16_prepare_encode_step"),
    });
    cloth_f16.encode_step(&mut shared_enc, 4);
    q_f16.submit([shared_enc.finish()]);
    cloth_f16
        .read_positions(&dev_f16, &q_f16, &mut pos_f16)
        .expect("read post-step F16 positions");

    assert!(
        pos_f16.iter().all(|p| p.is_finite()),
        "non-finite vertex position after F16 encode_step"
    );
    assert_eq!(
        pos_f16[n_verts_cloth..2 * n_verts_cloth],
        pos_f16[..n_verts_cloth],
        "batched F16 clones must stay bit-identical"
    );

    let ef_f32 = energy_and_grad(
        &eval_cloth,
        &pos_f32[..n_verts_cloth],
        &y_pred_eval,
        DT,
        &n0_eval,
        &mut grad_tmp,
    )
    .total();
    let ef_f16 = energy_and_grad(
        &eval_cloth,
        &pos_f16[..n_verts_cloth],
        &y_pred_eval,
        DT,
        &n0_eval,
        &mut grad_tmp,
    )
    .total();
    assert!(
        ef_f16.is_finite() && ef_f16 < e0,
        "expected F16 potential energy drop: E0={e0:.6} -> Ef_f16={ef_f16:.6}"
    );

    let drop_f32 = e0 - ef_f32;
    let drop_f16 = e0 - ef_f16;
    let rel_drop_diff = (drop_f16 - drop_f32).abs() / drop_f32.abs().max(1.0e-9);
    assert!(
        rel_drop_diff < 0.03,
        "F16 closed-loop E_drop diverged from F32 by {:.3}% (>= 3%): E0={e0:.4}, Ef_f32={ef_f32:.4}, Ef_f16={ef_f16:.4}",
        rel_drop_diff * 100.0
    );

    let clearance = fabric.thick + cloth_f16.body_margin();
    let capsule_max_pen_mm =
        max_capsule_penetration_m(&pos_f16[..n_verts_cloth], &pinned_cloth, &caps, clearance)
            * 1000.0;
    assert!(
        capsule_max_pen_mm < 1.0e-4,
        "F16 max capsule penetration {capsule_max_pen_mm:.6} mm >= 1e-4 mm"
    );

    // 4. Ragged capsule validation must reject an empty person 0 paired with non-empty person 1.
    let ragged_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cloth_f16.prepare_step(&dev_f16, &q_f16, &[&[], caps.as_slice()], DT, false);
    }));
    assert!(
        ragged_res.is_err(),
        "ragged capsules starting with empty person 0 must panic instead of silently dropping capsules"
    );
}

#[test]
fn nedo_net_gpu_person_chunked_slc_parity_and_tail_chunk() {
    let (_person, mut dressed, _fabric) = make_tshirt_dressed();
    let n_verts = dressed.cloth.at.len();
    let y_max = dressed
        .cloth
        .at
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    for i in 0..n_verts {
        if dressed.cloth.at[i].y > y_max - 0.015 {
            dressed.cloth.light[i] = 0.0;
        }
    }
    let graph = MeshGraph::from_cloth(&dressed.cloth);
    let n_comp = graph.num_components();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let y_pred = predicted_positions(&dressed.cloth, DT);
    let n0 = hinge_normals(&dressed.cloth, &dressed.cloth.at);
    let mut base_g0 = vec![Vec3::ZERO; n_verts];
    let _ = energy_and_grad(
        &dressed.cloth,
        &dressed.cloth.at,
        &y_pred,
        DT,
        &n0,
        &mut base_g0,
    );
    let base_g1: Vec<Vec3> = base_g0
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let phase = (i as f32) * 0.13;
            g * 0.75 + Vec3::new(phase.sin() * 0.05, -0.03, phase.cos() * 0.04)
        })
        .collect();

    // n_people = 25 -> 1 full chunk of 23 (people 0..23) + 1 tail chunk of 2 (people 23..25).
    // Persons 0 (chunk 0) and 23 (tail chunk 1) share identical inputs across chunk boundaries
    // (must be bit-identical), while the remaining people carry distinct per-person gradients and
    // initial log_scales to catch any person_off/vert_off/comp_off indexing bug.
    const N_PEOPLE: usize = 25;
    let scales: [f32; N_PEOPLE] = std::array::from_fn(|p| match p {
        0 | 23 => 1.0,
        _ => 0.65 + ((p * 7) % 11) as f32 * 0.06,
    });
    let init_ls_base = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();
    let ls_offsets: [f32; N_PEOPLE] = std::array::from_fn(|p| match p {
        0 | 23 => 0.0,
        _ => -0.35 + ((p * 5) % 9) as f32 * 0.09,
    });

    let mut batch_g0 = Vec::with_capacity(N_PEOPLE * n_verts);
    let mut batch_g1 = Vec::with_capacity(N_PEOPLE * n_verts);
    let mut batch_ls = Vec::with_capacity(N_PEOPLE * n_comp);
    for p in 0..N_PEOPLE {
        let s = scales[p];
        batch_g0.extend(base_g0.iter().map(|&g| g * s));
        batch_g1.extend(base_g1.iter().map(|&g| g * s));
        let ls = Vec3::splat(init_ls_base + ls_offsets[p]);
        for _ in 0..n_comp {
            batch_ls.push(ls);
        }
    }

    let rich_net = make_nonzero_head_net(1070);
    let mut nets: Vec<(&str, NedoNet)> = vec![("nonzero_1070", rich_net)];
    if let Some(real_path) = resolve_real_weights_path() {
        let bytes = std::fs::read(&real_path).expect("read nedo_weights_v2.bin");
        let real_net = NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin");
        nets.push(("trained_v2", real_net));
    }

    for (label, net) in &nets {
        // Compute independent CPU reference for every single person across 2 rounds.
        let mut cpu_m0 = Vec::with_capacity(N_PEOPLE);
        let mut cpu_d0 = Vec::with_capacity(N_PEOPLE);
        let mut cpu_a0 = Vec::with_capacity(N_PEOPLE);
        let mut cpu_m1 = Vec::with_capacity(N_PEOPLE);
        let mut cpu_d1 = Vec::with_capacity(N_PEOPLE);
        let mut cpu_a1 = Vec::with_capacity(N_PEOPLE);

        for p in 0..N_PEOPLE {
            let v0 = p * n_verts;
            let c0 = p * n_comp;
            let mut hist = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
            hist.log_scale.copy_from_slice(&batch_ls[c0..c0 + n_comp]);
            let mut scratch = NedoScratch::new();
            let mut m0 = vec![Vec3::ZERO; n_verts];
            net.forward_into(
                &batch_g0[v0..v0 + n_verts],
                &mut hist,
                &pinned,
                &graph,
                &mut scratch,
                &mut m0,
            );
            cpu_m0.push(m0);
            cpu_d0.push(scratch.directions.clone());
            cpu_a0.push(scratch.alpha.clone());

            let mut m1 = vec![Vec3::ZERO; n_verts];
            net.forward_into(
                &batch_g1[v0..v0 + n_verts],
                &mut hist,
                &pinned,
                &graph,
                &mut scratch,
                &mut m1,
            );
            cpu_m1.push(m1);
            cpu_d1.push(scratch.directions.clone());
            cpu_a1.push(scratch.alpha.clone());
        }

        for precision in [NedoGemmPrecision::F32, NedoGemmPrecision::F16] {
            let (dev, q, mut gpu) = NedoNetGpu::new_headless_with_precision(
                net,
                &graph,
                &pinned,
                N_PEOPLE as u32,
                precision,
            )
            .expect("NedoNetGpu::new_headless_with_precision");

            assert_eq!(
                gpu.chunk_people(),
                23,
                "{label} ({precision:?}): expected chunk_people == 23 for {n_verts}-vert t-shirt"
            );
            assert!(
                gpu.scratch_bytes() < 60 * 1024 * 1024,
                "{label} ({precision:?}): scratch_bytes {} >= 60 MiB",
                gpu.scratch_bytes()
            );
            if gpu.is_f16_active() {
                assert!(
                    gpu.scratch_bytes() < 32 * 1024 * 1024,
                    "{label} (F16): expected chunked scratch < 32 MiB, got {} B",
                    gpu.scratch_bytes()
                );
            }

            let out0 = gpu
                .forward_batch(&dev, &q, &batch_g0, &batch_ls, true)
                .expect("chunked round 0");
            let out1 = gpu
                .forward_batch(&dev, &q, &batch_g1, &[], false)
                .expect("chunked round 1");

            let (moves_tol, dirs_tol, alpha_tol) = if gpu.is_f16_active() {
                (2.5e-3f32, 3.0e-3f32, 1.0e-2f32)
            } else {
                (2.0e-4f32, 2.0e-4f32, 2.0e-4f32)
            };

            for (round_idx, (out, ref_m, ref_d, ref_a)) in [
                (&out0, &cpu_m0, &cpu_d0, &cpu_a0),
                (&out1, &cpu_m1, &cpu_d1, &cpu_a1),
            ]
            .into_iter()
            .enumerate()
            {
                for p in 0..N_PEOPLE {
                    let v0 = p * n_verts;
                    let c0 = p * n_comp;
                    let moves_err = out.moves[v0..v0 + n_verts]
                        .iter()
                        .zip(&ref_m[p])
                        .map(|(a, b)| (*a - *b).abs().max_element())
                        .fold(0.0f32, f32::max);
                    let dirs_err = out.directions[v0..v0 + n_verts]
                        .iter()
                        .zip(&ref_d[p])
                        .map(|(a, b)| (*a - *b).abs().max_element())
                        .fold(0.0f32, f32::max);
                    let alpha_err = out.alpha[c0..c0 + n_comp]
                        .iter()
                        .zip(&ref_a[p])
                        .map(|(a, b)| (*a - *b).abs())
                        .fold(0.0f32, f32::max);

                    assert!(
                        moves_err < moves_tol,
                        "{label} ({precision:?}) r{round_idx} p{p}: moves err {moves_err:.6e} >= {moves_tol:.1e}"
                    );
                    assert!(
                        dirs_err < dirs_tol,
                        "{label} ({precision:?}) r{round_idx} p{p}: dirs err {dirs_err:.6e} >= {dirs_tol:.1e}"
                    );
                    assert!(
                        alpha_err < alpha_tol,
                        "{label} ({precision:?}) r{round_idx} p{p}: alpha err {alpha_err:.6e} >= {alpha_tol:.1e}"
                    );
                }

                // Persons 0 (chunk 0) and 23 (tail chunk 1) have identical inputs
                // and must remain bit-identical across chunk boundaries and the tail chunk.
                for peer in [23usize] {
                    let v0 = peer * n_verts;
                    let c0 = peer * n_comp;
                    assert_eq!(
                        out.moves[v0..v0 + n_verts],
                        out.moves[..n_verts],
                        "{label} ({precision:?}) r{round_idx}: person {peer} moves diverged from person 0 across chunk boundary"
                    );
                    assert_eq!(
                        out.directions[v0..v0 + n_verts],
                        out.directions[..n_verts],
                        "{label} ({precision:?}) r{round_idx}: person {peer} directions diverged from person 0 across chunk boundary"
                    );
                    assert_eq!(
                        out.alpha[c0..c0 + n_comp],
                        out.alpha[..n_comp],
                        "{label} ({precision:?}) r{round_idx}: person {peer} alpha diverged from person 0 across chunk boundary"
                    );
                }
            }
        }
    }
}

#[test]
fn nedo_cloth_gpu_capsule_poser_matches_cpu_alongside_moving_muscles() {
    let (person, dressed, fabric) = make_tshirt_dressed();
    let flesh = Flesh::new(&person).expect("Flesh::new");
    let n_verts = dressed.cloth.at.len();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let net = if let Some(real_path) = resolve_real_weights_path() {
        let bytes = std::fs::read(&real_path).expect("read nedo_weights_v2.bin");
        NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin")
    } else {
        make_descent_fallback_net()
    };

    // Host 3 people in MovingMusclesBatchGpu; attach a 2-person NedoClothBatchGpu starting at
    // person_offset = 1 so non-zero person_offset AND distinct poses/world places are both verified.
    let templates = [&person];
    let tpl_ids = [0u32, 0u32, 0u32];
    let fleshes = [&flesh, &flesh, &flesh];
    let (dev, q, mut muscles_gpu) =
        MovingMusclesBatchGpu::new_headless(&templates, &tpl_ids, &fleshes, None)
            .expect("MovingMusclesBatchGpu::new_headless");

    let val_scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);

    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_cloth = 2u32;
    let person_offset = 1u32;
    let n_bones = muscles_gpu.n_bones();

    let mut cloth_cpu = NedoClothBatchGpu::from_cloth_with_precision(
        &dev,
        &q,
        &net,
        &dressed.cloth,
        &garments,
        n_cloth,
        NedoGemmPrecision::F16,
    )
    .expect("cloth_cpu");
    let mut cloth_gpu = NedoClothBatchGpu::from_cloth_with_precision(
        &dev,
        &q,
        &net,
        &dressed.cloth,
        &garments,
        n_cloth,
        NedoGemmPrecision::F16,
    )
    .expect("cloth_gpu");

    assert!(!cloth_gpu.gpu_capsules_attached());
    assert_eq!(cloth_gpu.net_chunk_people(), n_cloth);
    assert!(cloth_gpu.net_scratch_bytes() < 12 * 1024 * 1024);

    // Calling prepare_step_gpu_capsules before attach must panic cleanly.
    let unattached_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cloth_gpu.prepare_step_gpu_capsules(&q, DT, false);
    }));
    assert!(
        unattached_res.is_err(),
        "prepare_step_gpu_capsules before attach_gpu_capsule_poser must panic"
    );

    // Ragged rest capsules (empty person 0 + non-empty person 1) must panic cleanly.
    let rest_caps = person.anatomy.capsules();
    assert_eq!(rest_caps.len(), 17, "expected 17 rest anatomy capsules");
    let ragged_rest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cloth_gpu.attach_gpu_capsule_poser(
            &dev,
            &[&[], rest_caps],
            n_bones,
            person_offset,
            true,
            muscles_gpu.bone_affines_buffer(),
            muscles_gpu.pctrl_buffer(),
        );
    }));
    assert!(
        ragged_rest.is_err(),
        "attach_gpu_capsule_poser with ragged rest capsules must panic"
    );

    // Attach zero-upload GPU capsule poser reading shared MovingMusclesBatchGpu buffers.
    cloth_gpu.attach_gpu_capsule_poser(
        &dev,
        &[rest_caps, rest_caps],
        n_bones,
        person_offset,
        true,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );
    assert!(cloth_gpu.gpu_capsules_attached());
    assert_eq!(cloth_gpu.upload_bytes_per_frame_gpu_capsules(), 80);

    let pose0 = Motion::Idle.pose(&person.anatomy, 0.0);
    let pose1 = dressing_pose();
    let pose2 = Motion::Walk.pose(&person.anatomy, 0.25);
    let mats0 = person.bone_matrices(&pose0).expect("mats0");
    let mats1 = person.bone_matrices(&pose1).expect("mats1");
    let mats2 = person.bone_matrices(&pose2).expect("mats2");

    // Person 1 uses identity place; person 2 uses yaw rotation + world translation so both
    // bone-affine posing AND place_c0/c1/c2 world placement are exercised end-to-end.
    let place0 = Affine3A::IDENTITY;
    let place1 = Affine3A::IDENTITY;
    let place2 = Affine3A::from_rotation_translation(
        Quat::from_rotation_y(0.75),
        Vec3::new(2.5, 0.5, -3.25),
    );
    let cloth_places = [place1, place2];

    let cpu_caps_p1: Vec<_> = posed_anatomy_capsules(&person.anatomy, &mats1)
        .into_iter()
        .map(|mut c| {
            let a = place1.transform_point3(Vec3::new(c.a[0], c.a[1], c.a[2]));
            let b = place1.transform_point3(Vec3::new(c.b[0], c.b[1], c.b[2]));
            c.a = [a.x, a.y, a.z, 1.0];
            c.b = [b.x, b.y, b.z, 1.0];
            c
        })
        .collect();
    let cpu_caps_p2: Vec<_> = posed_anatomy_capsules(&person.anatomy, &mats2)
        .into_iter()
        .map(|mut c| {
            let a = place2.transform_point3(Vec3::new(c.a[0], c.a[1], c.a[2]));
            let b = place2.transform_point3(Vec3::new(c.b[0], c.b[1], c.b[2]));
            c.a = [a.x, a.y, a.z, 1.0];
            c.b = [b.x, b.y, b.z, 1.0];
            c
        })
        .collect();
    let cpu_caps_refs = [cpu_caps_p1.as_slice(), cpu_caps_p2.as_slice()];

    // Initialize both cloth batches with identical world-placed positions and seat outside capsules.
    let mut init_pos = Vec::with_capacity(n_cloth as usize * n_verts);
    let init_vel = vec![Vec3::ZERO; n_cloth as usize * n_verts];
    for pl in &cloth_places {
        init_pos.extend(dressed.cloth.at.iter().map(|&p| pl.transform_point3(p)));
    }
    cloth_cpu.set_positions_and_velocities(&q, &init_pos, &init_vel);
    cloth_gpu.set_positions_and_velocities(&q, &init_pos, &init_vel);
    cloth_cpu.project_capsules(&dev, &q, &cpu_caps_refs);
    cloth_gpu.project_capsules(&dev, &q, &cpu_caps_refs);
    cloth_cpu.reset_net_history(&q);
    cloth_gpu.reset_net_history(&q);

    // Reference CPU-posed capsule cloth step.
    cloth_cpu.prepare_step(&dev, &q, &cpu_caps_refs, DT, true);
    let mut enc_cpu = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nedo_cloth_cpu_caps_ref"),
    });
    cloth_cpu.encode_step(&mut enc_cpu, 4);
    q.submit([enc_cpu.finish()]);

    // Zero-upload GPU-posed capsule cloth step inside ONE encoder alongside MovingMusclesBatchGpu.
    let drive = FleshDrive::default();
    let m_frames = [
        MuscleGpuFrame {
            mats: &mats0,
            place: place0,
            drive: &drive,
            reset: true,
        },
        MuscleGpuFrame {
            mats: &mats1,
            place: place1,
            drive: &drive,
            reset: true,
        },
        MuscleGpuFrame {
            mats: &mats2,
            place: place2,
            drive: &drive,
            reset: true,
        },
    ];
    muscles_gpu.prepare_frame(&q, &m_frames, DT);
    cloth_gpu.prepare_step_gpu_capsules(&q, DT, true);
    let mut shared_enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("muscles_plus_gpu_capsules_cloth_shared"),
    });
    muscles_gpu.encode_step(&mut shared_enc);
    cloth_gpu.encode_step(&mut shared_enc, 4);
    q.submit([shared_enc.finish()]);

    let mut pos_cpu = vec![Vec3::ZERO; n_cloth as usize * n_verts];
    let mut pos_gpu = vec![Vec3::ZERO; n_cloth as usize * n_verts];
    cloth_cpu
        .read_positions(&dev, &q, &mut pos_cpu)
        .expect("read pos_cpu");
    cloth_gpu
        .read_positions(&dev, &q, &mut pos_gpu)
        .expect("read pos_gpu");

    assert!(
        pos_gpu.iter().all(|p| p.is_finite()),
        "non-finite cloth position from GPU capsule poser"
    );

    let max_vert_diff_m = pos_gpu
        .iter()
        .zip(&pos_cpu)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(
        max_vert_diff_m < 1.0e-4,
        "GPU capsule poser cloth vertex diff {max_vert_diff_m:.6e} m >= 1e-4 m"
    );

    let clearance = fabric.thick + cloth_gpu.body_margin();
    for (k, caps) in cpu_caps_refs.iter().enumerate() {
        let v0 = k * n_verts;
        let max_pen_mm =
            max_capsule_penetration_m(&pos_gpu[v0..v0 + n_verts], &pinned, caps, clearance)
                * 1000.0;
        assert!(
            max_pen_mm < 1.0e-4,
            "cloth person {k} GPU capsule poser max pen {max_pen_mm:.6} mm >= 1e-4 mm"
        );
    }

    let val_err = pollster::block_on(val_scope.pop());
    assert!(
        val_err.is_none(),
        "unexpected wgpu validation error: {val_err:?}"
    );
}
