// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![cfg(feature = "gpu")]
#![forbid(unsafe_code)]

use bevy_math::{Affine3A, Quat, Vec3};
use foreplay_anatomy::pose::Affine;
use foreplay_anatomy::soa::Capsule;
use foreplay_drape::nedo::{NEDO_PARAM_COUNT, NEDO_WIDTH, NedoNet};
use foreplay_people::closet::garment;
use foreplay_people::muscles_gpu::MuscleGpuFrame;
use foreplay_people::nedo_gpu::{max_capsule_penetration_m, posed_anatomy_capsules};
use foreplay_people::{
    CrowdClothLodBatchGpu, Dressed, Flesh, FleshDrive, Motion, MovingMusclesBatchGpu,
    NedoGemmPrecision, Person, PersonRecipe, PoseSpec,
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

fn load_or_fallback_net() -> NedoNet {
    if let Some(real_path) = resolve_real_weights_path() {
        let bytes = std::fs::read(&real_path).expect("read nedo_weights_v2.bin");
        NedoNet::from_bytes(&bytes).expect("decode nedo_weights_v2.bin")
    } else {
        make_descent_fallback_net()
    }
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

fn transform_capsules(caps: &[Capsule], place: Affine3A) -> Vec<Capsule> {
    caps.iter()
        .map(|c| {
            let a = place.transform_point3(Vec3::new(c.a[0], c.a[1], c.a[2]));
            let b = place.transform_point3(Vec3::new(c.b[0], c.b[1], c.b[2]));
            Capsule {
                a: [a.x, a.y, a.z, 1.0],
                b: [b.x, b.y, b.z, 1.0],
                radius: c.radius,
                flags: c.flags,
                group: c.group,
                name_id: c.name_id,
            }
        })
        .collect()
}

#[test]
fn crowd_cloth_lod_wrap_reproduces_dressing_pose_and_clears_capsules() {
    let (person, dressed, fabric) = make_tshirt_dressed();
    let net = load_or_fallback_net();
    let dress_pose = dressing_pose();
    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_verts = dressed.cloth.at.len();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let n_total = 6u32;
    let n_hero = 2u32;
    let n_wrap = n_total - n_hero;

    let (device, queue, mut crowd) = CrowdClothLodBatchGpu::new_headless(
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        n_total,
        n_hero,
        NedoGemmPrecision::F16,
    )
    .expect("CrowdClothLodBatchGpu::new_headless");

    assert_eq!(crowd.n_total(), n_total);
    assert_eq!(crowd.n_hero(), n_hero);
    assert_eq!(crowd.n_wrap(), n_wrap);
    assert_eq!(crowd.n_verts_per_person() as usize, n_verts);
    assert_eq!(crowd.total_verts() as usize, n_total as usize * n_verts);
    assert!(crowd.hero_positions_buffer().is_some());
    assert!(!crowd.is_gpu_affines_attached());
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        assert!(!crowd.is_f16_active());
    }

    let clearance = fabric.thick + crowd.body_margin();
    let mats_dress = person
        .bone_matrices(&dress_pose)
        .expect("dressing bone_matrices");
    let caps_dress = posed_anatomy_capsules(&person.anatomy, &mats_dress);
    assert_eq!(caps_dress.len(), 17);

    // 1. Dressing pose without capsules: wrap cloth must reproduce cloth.at exactly
    //    (zero double-rotation from dressing_pose).
    let wrap_mats_dress = [mats_dress.as_slice(); 4];
    crowd.upload_wrap_bones(&queue, &wrap_mats_dress);
    let empty_caps: [&[Capsule]; 6] = [&[]; 6];
    crowd.step_batch(&device, &queue, &empty_caps, DT, 2, true);

    let mut wrap_pos = vec![Vec3::ZERO; n_wrap as usize * n_verts];
    crowd
        .read_wrap_positions(&device, &queue, &mut wrap_pos)
        .expect("read wrap dressing positions");

    let mut max_dress_err = 0.0f32;
    for wi in 0..n_wrap as usize {
        let base = wi * n_verts;
        for v in 0..n_verts {
            let p = wrap_pos[base + v];
            assert!(p.is_finite(), "non-finite wrap vert at dressing pose");
            max_dress_err = max_dress_err.max(p.distance(dressed.cloth.at[v]));
        }
        if wi > 0 {
            assert_eq!(
                wrap_pos[base..base + n_verts],
                wrap_pos[..n_verts],
                "identical dressing-pose wrap clones must match bit-for-bit"
            );
        }
    }
    assert!(
        max_dress_err < 1.0e-4,
        "dressing_pose wrap reproduction error {max_dress_err:.6} m >= 1e-4 m (double-rotation?)"
    );

    // 2. Dressing pose with 17 posed capsules: zero capsule penetration (< 1e-3 mm).
    let caps_dress_refs = [caps_dress.as_slice(); 6];
    crowd.step_batch(&device, &queue, &caps_dress_refs, DT, 2, false);
    crowd
        .read_wrap_positions(&device, &queue, &mut wrap_pos)
        .expect("read wrap clamped dressing positions");

    for wi in 0..n_wrap as usize {
        let slice = &wrap_pos[wi * n_verts..(wi + 1) * n_verts];
        assert!(slice.iter().all(|p| p.is_finite()));
        let pen_mm = max_capsule_penetration_m(slice, &pinned, &caps_dress, clearance) * 1000.0;
        assert!(
            pen_mm < 1.0e-3,
            "dressing_pose wrap person {wi} capsule pen {pen_mm:.6} mm >= 1e-3 mm"
        );
    }

    // 3. Animated poses (walking stride + raised arms, staggered across all 6 people):
    //    both hero (NEDO0001) and wrap cloth move cleanly and clear all 17 capsules (< 0.05 mm).
    let anim_mats: Vec<Vec<Affine>> = (0..n_total as usize)
        .map(|p| {
            let t = 0.15 + p as f32 * 0.22;
            let mut pose = Motion::Walk.pose(&person.anatomy, t);
            pose.rotate_sym("humerus", [0.0, 0.0, 1.0], 20.0 + 4.0 * p as f32);
            person.bone_matrices(&pose).expect("anim bone_matrices")
        })
        .collect();
    let anim_caps: Vec<Vec<Capsule>> = anim_mats
        .iter()
        .map(|m| posed_anatomy_capsules(&person.anatomy, m))
        .collect();
    let anim_mat_refs: Vec<&[Affine]> = anim_mats.iter().map(Vec::as_slice).collect();
    let anim_cap_refs: Vec<&[Capsule]> = anim_caps.iter().map(Vec::as_slice).collect();

    // Test passing all n_total bone slices to upload_wrap_bones (takes tail n_hero..n_total).
    crowd.upload_wrap_bones(&queue, &anim_mat_refs);
    for step_idx in 0..3 {
        crowd.step_batch(&device, &queue, &anim_cap_refs, DT, 4, step_idx == 0);
    }

    let mut hero_pos = vec![Vec3::ZERO; n_hero as usize * n_verts];
    crowd
        .read_hero_positions(&device, &queue, &mut hero_pos)
        .expect("read animated hero positions");
    crowd
        .read_wrap_positions(&device, &queue, &mut wrap_pos)
        .expect("read animated wrap positions");

    for hi in 0..n_hero as usize {
        let slice = &hero_pos[hi * n_verts..(hi + 1) * n_verts];
        assert!(
            slice.iter().all(|p| p.is_finite()),
            "non-finite hero vert for person {hi}"
        );
        let pen_mm =
            max_capsule_penetration_m(slice, &pinned, &anim_caps[hi], clearance) * 1000.0;
        assert!(
            pen_mm < 0.05,
            "animated hero person {hi} capsule pen {pen_mm:.5} mm >= 0.05 mm"
        );
        let moved: f32 = slice
            .iter()
            .zip(&dressed.cloth.at)
            .map(|(a, b)| a.distance(*b))
            .sum::<f32>()
            / n_verts as f32;
        assert!(
            moved > 1.0e-4,
            "hero person {hi} cloth did not move (mean {moved:.6} m)"
        );
    }

    for wi in 0..n_wrap as usize {
        let p_idx = n_hero as usize + wi;
        let slice = &wrap_pos[wi * n_verts..(wi + 1) * n_verts];
        assert!(
            slice.iter().all(|p| p.is_finite()),
            "non-finite wrap vert for wrap person {wi}"
        );
        let pen_mm =
            max_capsule_penetration_m(slice, &pinned, &anim_caps[p_idx], clearance) * 1000.0;
        assert!(
            pen_mm < 0.05,
            "animated wrap person {wi} capsule pen {pen_mm:.5} mm >= 0.05 mm"
        );
        let mean_disp: f32 = slice
            .iter()
            .zip(&dressed.cloth.at)
            .map(|(a, b)| a.distance(*b))
            .sum::<f32>()
            / n_verts as f32;
        assert!(
            mean_disp > 0.01,
            "animated wrap person {wi} cloth barely moved from dressing pose ({mean_disp:.5} m)"
        );
    }
    assert_ne!(
        wrap_pos[..n_verts],
        wrap_pos[n_verts..2 * n_verts],
        "distinct animated poses must produce distinct wrapped cloth outputs"
    );

    // Capture pure pose-space (unclamped) wrap output for exact world-space placement check below.
    crowd.step_batch(&device, &queue, &empty_caps, DT, 1, false);
    let mut pose_wrap_ref = vec![Vec3::ZERO; n_wrap as usize * n_verts];
    crowd
        .read_wrap_positions(&device, &queue, &mut pose_wrap_ref)
        .expect("read pose-space wrap reference");

    // 4. Chain zero-copy with live MovingMusclesBatchGpu + rotated/translated world Affine3A.
    let flesh = Flesh::new(&person).expect("flesh");
    let tpl_refs = [&person];
    let tpl_ids = [0u32; 6];
    let flesh_refs = [&flesh; 6];
    let mut muscles_gpu =
        MovingMusclesBatchGpu::new(&device, &queue, &tpl_refs, &tpl_ids, &flesh_refs, None)
            .expect("MovingMusclesBatchGpu::new");

    let upload_before = crowd.wrap_upload_bytes_per_frame();
    crowd.attach_gpu_affine_buffers(
        &device,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );
    assert!(crowd.is_gpu_affines_attached());
    let upload_after = crowd.wrap_upload_bytes_per_frame();
    let expected_bone_savings = u64::from(n_wrap) * (person.anatomy.bones().len() as u64) * 48;
    assert_eq!(
        upload_before - upload_after,
        expected_bone_savings,
        "attaching GPU affine buffers must eliminate exactly n_wrap * n_bones * 48 B/frame"
    );

    let drive = FleshDrive::default();
    let places: Vec<Affine3A> = (0..n_total as usize)
        .map(|p| {
            let yaw = 0.55 + 0.42 * p as f32;
            let pos = Vec3::new(3.5 * p as f32 - 5.0, 0.25, -2.0 * p as f32 + 1.5);
            Affine3A::from_rotation_translation(Quat::from_rotation_y(yaw), pos)
        })
        .collect();
    let muscle_frames: Vec<MuscleGpuFrame<'_>> = (0..n_total as usize)
        .map(|p| MuscleGpuFrame {
            mats: &anim_mats[p],
            place: places[p],
            drive: &drive,
            reset: false,
        })
        .collect();

    // 4a. Unclamped pass chained in ONE CommandEncoder: verify exact world placement
    //     from PersonReadCtrl::place_c0/c1/c2 (288 B stride).
    muscles_gpu.prepare_frame(&queue, &muscle_frames, DT);
    crowd.prepare_step(&device, &queue, &empty_caps, DT, false);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("chained_muscles_and_cloth_lod_placement"),
    });
    muscles_gpu.encode_step(&mut enc);
    crowd.encode_step(&mut enc, 2);
    queue.submit([enc.finish()]);

    let mut world_wrap_pos = vec![Vec3::ZERO; n_wrap as usize * n_verts];
    crowd
        .read_wrap_positions(&device, &queue, &mut world_wrap_pos)
        .expect("read world-placed wrap positions");

    let mut max_place_err = 0.0f32;
    for wi in 0..n_wrap as usize {
        let p_idx = n_hero as usize + wi;
        let place = places[p_idx];
        let base = wi * n_verts;
        for v in 0..n_verts {
            let got = world_wrap_pos[base + v];
            let want = place.transform_point3(pose_wrap_ref[base + v]);
            assert!(got.is_finite(), "non-finite world wrap vert");
            max_place_err = max_place_err.max(got.distance(want));
        }
    }
    assert!(
        max_place_err < 1.0e-4,
        "world placement mismatch vs Affine3A::transform_point3: {max_place_err:.6} m >= 1e-4 m"
    );

    // 4b. World-space capsule clamping chained in ONE CommandEncoder.
    let world_caps: Vec<Vec<Capsule>> = (0..n_total as usize)
        .map(|p| {
            if p < n_hero as usize {
                anim_caps[p].clone()
            } else {
                transform_capsules(&anim_caps[p], places[p])
            }
        })
        .collect();
    let world_cap_refs: Vec<&[Capsule]> = world_caps.iter().map(Vec::as_slice).collect();

    muscles_gpu.prepare_frame(&queue, &muscle_frames, DT);
    crowd.prepare_step(&device, &queue, &world_cap_refs, DT, false);
    let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("chained_muscles_and_cloth_lod_clamped"),
    });
    muscles_gpu.encode_step(&mut enc2);
    crowd.encode_step(&mut enc2, 2);
    queue.submit([enc2.finish()]);

    crowd
        .read_wrap_positions(&device, &queue, &mut world_wrap_pos)
        .expect("read world-clamped wrap positions");

    for wi in 0..n_wrap as usize {
        let p_idx = n_hero as usize + wi;
        let slice = &world_wrap_pos[wi * n_verts..(wi + 1) * n_verts];
        assert!(slice.iter().all(|p| p.is_finite()));
        let pen_mm =
            max_capsule_penetration_m(slice, &pinned, &world_caps[p_idx], clearance) * 1000.0;
        assert!(
            pen_mm < 1.0e-3,
            "world-placed wrap person {wi} capsule pen {pen_mm:.6} mm >= 1e-3 mm"
        );
        let centroid = slice.iter().copied().sum::<Vec3>() / n_verts as f32;
        let pt = places[p_idx].translation;
        let to_place = centroid.distance(Vec3::new(pt.x, pt.y, pt.z));
        assert!(
            to_place < 2.2,
            "world-placed wrap person {wi} centroid too far from place.translation ({to_place:.3} m)"
        );
    }
}

#[test]
fn crowd_cloth_lod_handles_wrap_only_hero_only_and_validation() {
    let (person, dressed, fabric) = make_tshirt_dressed();
    let net = make_descent_fallback_net();
    let dress_pose = dressing_pose();
    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_verts = dressed.cloth.at.len();

    // Wrap-only crowd (n_hero == 0) with explicit F32 precision.
    let (device, queue, mut wrap_only) = CrowdClothLodBatchGpu::new_headless(
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        3,
        0,
        NedoGemmPrecision::F32,
    )
    .expect("wrap-only CrowdClothLodBatchGpu");
    assert_eq!(wrap_only.n_hero(), 0);
    assert_eq!(wrap_only.n_wrap(), 3);
    assert!(wrap_only.hero_positions_buffer().is_none());
    assert!(!wrap_only.is_f16_active());

    let mats = person.bone_matrices(&dress_pose).expect("bone_matrices");
    let caps = posed_anatomy_capsules(&person.anatomy, &mats);
    wrap_only.upload_wrap_bones(&queue, &[mats.as_slice(); 3]);
    wrap_only.step_batch(&device, &queue, &[caps.as_slice(); 3], DT, 0, true);
    let mut empty_hero = Vec::new();
    wrap_only
        .read_hero_positions(&device, &queue, &mut empty_hero)
        .expect("empty hero readback");
    let mut wrap_out = vec![Vec3::ZERO; 3 * n_verts];
    wrap_only
        .read_wrap_positions(&device, &queue, &mut wrap_out)
        .expect("wrap-only readback");
    assert!(wrap_out.iter().all(|p| p.is_finite()));

    // Hero-only crowd (n_hero == n_total) with explicit F32 precision.
    let mut hero_only = CrowdClothLodBatchGpu::new(
        &device,
        &queue,
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        2,
        2,
        NedoGemmPrecision::F32,
    )
    .expect("hero-only CrowdClothLodBatchGpu");
    assert_eq!(hero_only.n_hero(), 2);
    assert_eq!(hero_only.n_wrap(), 0);
    assert_eq!(hero_only.wrap_upload_bytes_per_frame(), 0);
    assert!(!hero_only.is_f16_active());
    hero_only.step_batch(&device, &queue, &[caps.as_slice(); 2], DT, 2, true);
    assert!(
        hero_only.read_last_wrap_gpu_ms(&device, &queue).is_none(),
        "hero-only batch (n_wrap == 0) must return None from read_last_wrap_gpu_ms"
    );
    let mut hero_out = vec![Vec3::ZERO; 2 * n_verts];
    hero_only
        .read_hero_positions(&device, &queue, &mut hero_out)
        .expect("hero-only readback");
    assert!(hero_out.iter().all(|p| p.is_finite()));

    // Uniform-length capsule validation must catch ragged slices even when person 0 is empty.
    let mut wrap_pair = CrowdClothLodBatchGpu::new(
        &device,
        &queue,
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        2,
        0,
        NedoGemmPrecision::F32,
    )
    .expect("2-wrap CrowdClothLodBatchGpu");
    let ragged_wrap_caps: [&[Capsule]; 2] = [&[], caps.as_slice()];
    let ragged_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wrap_pair.prepare_step(&device, &queue, &ragged_wrap_caps, DT, false);
    }))
    .expect_err("ragged [&[], &caps] wrap capsules must panic");
    let ragged_msg = ragged_err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| ragged_err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        ragged_msg.contains("capsule count"),
        "expected uniform capsule count panic, got: {ragged_msg:?}"
    );

    // Validation errors.
    assert!(
        CrowdClothLodBatchGpu::new(
            &device,
            &queue,
            &net,
            &person,
            &dress_pose,
            &dressed.cloth,
            &garments,
            0,
            0,
            NedoGemmPrecision::F32,
        )
        .is_err()
    );
    assert!(
        CrowdClothLodBatchGpu::new(
            &device,
            &queue,
            &net,
            &person,
            &dress_pose,
            &dressed.cloth,
            &garments,
            2,
            3,
            NedoGemmPrecision::F32,
        )
        .is_err()
    );
}

#[test]
fn crowd_cloth_lod_gpu_capsule_poser_matches_cpu_capsules_in_single_encoder() {
    let (person, dressed, fabric) = make_tshirt_dressed();
    let net = load_or_fallback_net();
    let dress_pose = dressing_pose();
    let garments = [(&dressed.worn[0].sewn, &fabric)];
    let n_verts = dressed.cloth.at.len();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    let n_total = 6u32;
    let n_hero = 2u32;
    let n_wrap = n_total - n_hero;
    let n_bones = u32::try_from(person.anatomy.bones().len()).expect("n_bones u32");

    let flesh = Flesh::new(&person).expect("flesh");
    let tpl_refs = [&person];
    let tpl_ids = [0u32; 6];
    let flesh_refs = [&flesh; 6];
    let (device, queue, mut muscles_gpu) =
        MovingMusclesBatchGpu::new_headless(&tpl_refs, &tpl_ids, &flesh_refs, None)
            .expect("MovingMusclesBatchGpu::new_headless");

    let mut crowd_gpu = CrowdClothLodBatchGpu::new(
        &device,
        &queue,
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        n_total,
        n_hero,
        NedoGemmPrecision::F16,
    )
    .expect("crowd_gpu CrowdClothLodBatchGpu::new");
    assert!(!crowd_gpu.gpu_capsules_attached());
    crowd_gpu.attach_gpu_affine_buffers(
        &device,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );
    let rest_caps_per_person = vec![person.anatomy.capsules(); n_total as usize];
    assert_eq!(rest_caps_per_person[0].len(), 17);
    crowd_gpu.attach_gpu_capsule_poser(
        &device,
        &rest_caps_per_person,
        n_bones,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );
    assert!(crowd_gpu.gpu_capsules_attached());

    let mut crowd_cpu = CrowdClothLodBatchGpu::new(
        &device,
        &queue,
        &net,
        &person,
        &dress_pose,
        &dressed.cloth,
        &garments,
        n_total,
        n_hero,
        NedoGemmPrecision::F16,
    )
    .expect("crowd_cpu CrowdClothLodBatchGpu::new");
    crowd_cpu.attach_gpu_affine_buffers(
        &device,
        muscles_gpu.bone_affines_buffer(),
        muscles_gpu.pctrl_buffer(),
    );

    let places: Vec<Affine3A> = (0..n_total as usize)
        .map(|p| {
            let yaw = 0.55 + 0.42 * p as f32;
            let pos = Vec3::new(3.5 * p as f32 - 5.0, 0.25, -2.0 * p as f32 + 1.5);
            Affine3A::from_rotation_translation(Quat::from_rotation_y(yaw), pos)
        })
        .collect();
    let drive = FleshDrive::default();
    let clearance = fabric.thick + crowd_gpu.body_margin();

    let mut last_hero_caps = Vec::new();
    let mut last_world_caps = Vec::new();

    for step_idx in 0..3usize {
        let anim_mats: Vec<Vec<Affine>> = (0..n_total as usize)
            .map(|p| {
                let t = 0.15 + p as f32 * 0.22 + step_idx as f32 * 0.08;
                let mut pose = Motion::Walk.pose(&person.anatomy, t);
                pose.rotate_sym("humerus", [0.0, 0.0, 1.0], 20.0 + 4.0 * p as f32);
                person.bone_matrices(&pose).expect("anim bone_matrices")
            })
            .collect();
        let pose_caps: Vec<Vec<Capsule>> = anim_mats
            .iter()
            .map(|m| posed_anatomy_capsules(&person.anatomy, m))
            .collect();
        let cpu_caps: Vec<Vec<Capsule>> = (0..n_total as usize)
            .map(|p| {
                if p < n_hero as usize {
                    pose_caps[p].clone()
                } else {
                    transform_capsules(&pose_caps[p], places[p])
                }
            })
            .collect();
        let cpu_cap_refs: Vec<&[Capsule]> = cpu_caps.iter().map(Vec::as_slice).collect();

        let muscle_frames: Vec<MuscleGpuFrame<'_>> = (0..n_total as usize)
            .map(|p| MuscleGpuFrame {
                mats: &anim_mats[p],
                place: places[p],
                drive: &drive,
                reset: step_idx == 0,
            })
            .collect();

        // GPU-posed capsules chained in ONE CommandEncoder (muscles -> crowd cloth).
        muscles_gpu.prepare_frame(&queue, &muscle_frames, DT);
        crowd_gpu.prepare_step_gpu_capsules(&queue, DT, step_idx == 0);
        assert_eq!(
            crowd_gpu.wrap_upload_bytes_per_frame(),
            48,
            "wrap tier must upload only 48 B WrapUniforms under GPU capsule posing"
        );
        assert_eq!(
            crowd_gpu.cloth_upload_bytes_per_frame(),
            128,
            "hybrid cloth must upload only 80 + 48 = 128 B/frame under GPU capsule posing"
        );

        let mut enc_gpu = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("chained_muscles_and_cloth_gpu_capsules"),
        });
        muscles_gpu.encode_step(&mut enc_gpu);
        crowd_gpu.encode_step(&mut enc_gpu, 2);
        queue.submit([enc_gpu.finish()]);

        // CPU-posed capsule reference run reading the exact same GPU bone/pctrl buffers.
        crowd_cpu.prepare_step(&device, &queue, &cpu_cap_refs, DT, step_idx == 0);
        assert_eq!(
            crowd_cpu.cloth_upload_bytes_per_frame(),
            u64::from(n_total) * 17 * 32 + 80 + 48,
            "CPU capsule reference path must account for full per-person capsule upload"
        );
        let mut enc_cpu = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_cloth_cpu_capsule_ref"),
        });
        crowd_cpu.encode_step(&mut enc_cpu, 2);
        queue.submit([enc_cpu.finish()]);

        last_hero_caps = pose_caps[..n_hero as usize].to_vec();
        last_world_caps = cpu_caps[n_hero as usize..].to_vec();
    }

    let mut hero_gpu = vec![Vec3::ZERO; n_hero as usize * n_verts];
    let mut hero_cpu = vec![Vec3::ZERO; n_hero as usize * n_verts];
    crowd_gpu
        .read_hero_positions(&device, &queue, &mut hero_gpu)
        .expect("read hero_gpu positions");
    crowd_cpu
        .read_hero_positions(&device, &queue, &mut hero_cpu)
        .expect("read hero_cpu positions");

    let mut wrap_gpu = vec![Vec3::ZERO; n_wrap as usize * n_verts];
    let mut wrap_cpu = vec![Vec3::ZERO; n_wrap as usize * n_verts];
    crowd_gpu
        .read_wrap_positions(&device, &queue, &mut wrap_gpu)
        .expect("read wrap_gpu positions");
    crowd_cpu
        .read_wrap_positions(&device, &queue, &mut wrap_cpu)
        .expect("read wrap_cpu positions");

    let mut max_hero_diff = 0.0f32;
    for hi in 0..n_hero as usize {
        let base = hi * n_verts;
        let g_slice = &hero_gpu[base..base + n_verts];
        let c_slice = &hero_cpu[base..base + n_verts];
        assert!(g_slice.iter().all(|p| p.is_finite()), "non-finite hero_gpu");
        for v in 0..n_verts {
            max_hero_diff = max_hero_diff.max(g_slice[v].distance(c_slice[v]));
        }
        let pen_mm =
            max_capsule_penetration_m(g_slice, &pinned, &last_hero_caps[hi], clearance) * 1000.0;
        assert!(
            pen_mm < 0.05,
            "GPU-posed hero person {hi} capsule pen {pen_mm:.5} mm >= 0.05 mm"
        );
    }
    assert!(
        max_hero_diff < 1.0e-4,
        "GPU vs CPU capsule poser hero mismatch {max_hero_diff:.6} m >= 1e-4 m"
    );

    let mut max_wrap_diff = 0.0f32;
    for wi in 0..n_wrap as usize {
        let base = wi * n_verts;
        let g_slice = &wrap_gpu[base..base + n_verts];
        let c_slice = &wrap_cpu[base..base + n_verts];
        assert!(g_slice.iter().all(|p| p.is_finite()), "non-finite wrap_gpu");
        for v in 0..n_verts {
            max_wrap_diff = max_wrap_diff.max(g_slice[v].distance(c_slice[v]));
        }
        let pen_mm =
            max_capsule_penetration_m(g_slice, &pinned, &last_world_caps[wi], clearance) * 1000.0;
        assert!(
            pen_mm < 0.05,
            "GPU-posed wrap person {wi} capsule pen {pen_mm:.5} mm >= 0.05 mm"
        );
    }
    assert!(
        max_wrap_diff < 1.0e-4,
        "GPU vs CPU capsule poser wrap mismatch {max_wrap_diff:.6} m >= 1e-4 m"
    );
}
