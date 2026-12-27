// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Release performance and zero-allocation gate for `foreplay-motion` Moonshot Core.
//!
//! Run with:
//! `cargo run -p foreplay-motion --release --example instinct_perf_gate`

use bevy_math::{Quat, Vec3};
use foreplay_motion::crowd_instinct::{CrowdInstinctBank, CrowdLod, CrowdVitalsSoA, QuantizedMlp8};
use foreplay_motion::face_instinct::{
    FACE_CONTEXT_DIM, FACE_HIDDEN_DIM, FACE_MUSCLE_CHANNELS, FaceContext, FaceInstinct,
};
use foreplay_motion::instinct::{IN, Instinct, JOINTS, OUT, SkeletonJointMap, TIPS, turn};
use foreplay_motion::rig_instinct::{
    InstinctBus, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn reset_allocs() {
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
}

fn allocs() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

#[derive(Clone, Copy)]
struct Stats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
    alloc_count: usize,
    alloc_bytes: usize,
}

fn measure_samples<F: FnMut()>(warmup: usize, samples: usize, batch: usize, mut f: F) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    reset_allocs();
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..batch {
            f();
        }
        let dt: Duration = t0.elapsed();
        times.push(dt.as_nanos() as f64 / batch as f64);
    }
    let (alloc_count, alloc_bytes) = allocs();
    times.sort_by(|a, b| a.total_cmp(b));
    let min_ns = times[0];
    let p50_ns = times[samples / 2];
    let p99_ns = times[(samples * 99) / 100];
    Stats {
        min_ns,
        p50_ns,
        p99_ns,
        alloc_count,
        alloc_bytes,
    }
}

fn xavier_instinct(hidden: usize, seed: u32) -> Instinct {
    let sizes = vec![IN, hidden, OUT];
    let mut s = seed;
    let mut rand_vec = |n: usize, scale: f32| {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((s >> 16) as f32 / 65536.0) - 0.5) * 2.0 * scale
            })
            .collect::<Vec<_>>()
    };
    let l0_w = rand_vec(IN * hidden, (2.0 / (IN + hidden) as f32).sqrt());
    let l0_b = rand_vec(hidden, 0.05);
    let l1_w = rand_vec(hidden * OUT, (2.0 / (hidden + OUT) as f32).sqrt());
    // Center output biases around unit 6D rotation axes, matching trained Instinct models.
    let rest_axes = foreplay_motion::instinct::axes(Quat::IDENTITY);
    let mut l1_b = rand_vec(OUT, 0.05);
    for (i, b) in l1_b.iter_mut().enumerate() {
        *b += rest_axes[i % 6];
    }
    Instinct {
        mean: [0.02; IN],
        scale: [1.1; IN],
        sizes,
        layers: vec![(l0_w, l0_b), (l1_w, l1_b)],
        sources: "perf-gate".into(),
    }
}

fn make_rig_instinct(class: RigClass, hidden: usize, channels_n: usize, seed: u32) -> RigInstinct {
    let channels: Vec<RigChannel> = (0..channels_n)
        .map(|i| {
            RigChannel::new(
                &class,
                JOINTS[i % JOINTS.len()].into(),
                "Hips".into(),
                false,
                [0.0, 0.1, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )
        })
        .collect();
    let tips: Vec<String> = TIPS.iter().map(|s| (*s).into()).collect();
    let schema = RigSchema::new(class, "Hips".into(), 0.84, tips, channels);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let sizes = vec![in_dim, hidden, out_dim];
    let mut s = seed;
    let mut rand_vec = |n: usize, scale: f32| {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((s >> 16) as f32 / 65536.0) - 0.5) * 2.0 * scale
            })
            .collect::<Vec<_>>()
    };
    let layers = vec![
        (
            rand_vec(in_dim * hidden, (2.0 / (in_dim + hidden) as f32).sqrt()),
            rand_vec(hidden, 0.05),
        ),
        (
            rand_vec(hidden * out_dim, (2.0 / (hidden + out_dim) as f32).sqrt()),
            rand_vec(out_dim, 0.05),
        ),
    ];
    RigInstinct {
        schema,
        mean: vec![0.02; in_dim],
        scale: vec![1.1; in_dim],
        sizes,
        layers,
        sources: "perf-gate".into(),
    }
}

fn fmt_time(ns: f64) -> String {
    if ns < 1_000.0 {
        format!("{ns:.1} ns")
    } else if ns < 1_000_000.0 {
        format!("{:.3} us", ns / 1_000.0)
    } else {
        format!("{:.3} ms", ns / 1_000_000.0)
    }
}

fn print_row(name: &str, s: Stats) {
    println!(
        "{name:<36} min={:>10}  p50={:>10}  p99={:>10}  allocs={} ({} B)",
        fmt_time(s.min_ns),
        fmt_time(s.p50_ns),
        fmt_time(s.p99_ns),
        s.alloc_count,
        s.alloc_bytes
    );
}

fn main() {
    let sk = foreplay_motion::own::skeleton();
    let map = SkeletonJointMap::build(&sk);
    let net64 = xavier_instinct(64, 101);
    let net128 = xavier_instinct(128, 202);
    let rig64 = make_rig_instinct(RigClass::BipedCore, 64, 22, 303);
    let rig128 = make_rig_instinct(RigClass::BipedCore, 128, 22, 404);
    let rig_anat = make_rig_instinct(RigClass::BipedAnatomy, 64, 8, 505);
    let rig_quad = make_rig_instinct(RigClass::Quadruped, 64, 16, 606);
    let rig_arach = make_rig_instinct(RigClass::Arachnid, 64, 24, 707);
    let rig_avian = make_rig_instinct(RigClass::Avian, 64, 14, 808);
    let face = FaceInstinct::train_default_starter();

    let expected_hash = rig64.schema_hash();
    let bus = InstinctBus::new(vec![rig64.clone(), rig_anat, rig_quad.clone(), rig_arach.clone()]);

    let hips = (Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY);
    let tips = [
        Vec3::new(0.32, 1.18, 0.28),
        Vec3::new(-0.28, 1.10, 0.22),
        Vec3::new(0.14, 0.08, 0.12),
        Vec3::new(-0.14, 0.06, -0.10),
        Vec3::new(0.02, 1.62, 0.05),
    ];
    let x = foreplay_motion::instinct::ask(hips, tips);
    let mut out_core = [0.0f32; OUT];
    let mut out_rig = [0.0f32; 256];
    let mut rot = vec![Quat::IDENTITY; sk.len()];

    println!("=== foreplay-motion Instinct Perf & Zero-Alloc Gate ===");

    // Short P-core warmup loop so Apple Silicon promotes the benchmark thread
    // before timing sub-microsecond hot paths.
    let face_ctx = FaceContext {
        valence: 0.75,
        arousal: 0.65,
        social_smile: 0.85,
        effort: 0.45,
        heart_norm: 0.60,
        breath_phase: 0.35,
        gaze_x: 0.25,
        gaze_y: -0.15,
        speech_energy: 0.50,
        speech_open: 0.40,
        ..FaceContext::default()
    };
    let warmup_start = Instant::now();
    while warmup_start.elapsed() < Duration::from_millis(25) {
        let _ = black_box(bus.route_checked(
            black_box("/rig/biped/core"),
            black_box(&RigClass::BipedCore),
            black_box(Some(expected_hash)),
        ));
        let _ = black_box(net64.answer_into(black_box(&x), black_box(&mut out_core)));
        let _ = black_box(rig64.predict_into(black_box(hips), black_box(&tips), black_box(&mut out_rig)));
        let _ = black_box(face.predict(black_box(&face_ctx)));
    }

    // 1. InstinctBus::route_checked
    let s_route = measure_samples(500, 1000, 100, || {
        let r = bus.route_checked(
            black_box("/rig/biped/core"),
            black_box(&RigClass::BipedCore),
            black_box(Some(expected_hash)),
        );
        let _ = black_box(r);
    });
    print_row("InstinctBus::route_checked", s_route);

    // 2. Instinct::answer (allocating ref) vs answer_into
    let s_ans64_old = measure_samples(100, 400, 20, || {
        let _ = black_box(net64.answer(black_box(&x)));
    });
    let s_ans64 = measure_samples(200, 600, 50, || {
        let n = net64.answer_into(black_box(&x), black_box(&mut out_core));
        let _ = black_box(n);
    });
    let s_ans128_old = measure_samples(100, 300, 10, || {
        let _ = black_box(net128.answer(black_box(&x)));
    });
    let s_ans128 = measure_samples(200, 600, 25, || {
        let n = net128.answer_into(black_box(&x), black_box(&mut out_core));
        let _ = black_box(n);
    });
    print_row("Instinct::answer h=64 (legacy)", s_ans64_old);
    print_row("Instinct::answer_into h=64", s_ans64);
    print_row("Instinct::answer h=128 (legacy)", s_ans128_old);
    print_row("Instinct::answer_into h=128", s_ans128);

    // 3. Instinct::pose (legacy) vs pose_into
    let s_pose64_old = measure_samples(50, 300, 10, || {
        net64.pose(&sk, black_box(hips), black_box(tips), black_box(&mut rot));
    });
    let s_pose64 = measure_samples(100, 500, 20, || {
        net64.pose_into(black_box(hips), black_box(tips), &map, black_box(&mut rot));
    });
    let s_pose128_old = measure_samples(50, 200, 5, || {
        net128.pose(&sk, black_box(hips), black_box(tips), black_box(&mut rot));
    });
    let s_pose128 = measure_samples(100, 500, 10, || {
        net128.pose_into(black_box(hips), black_box(tips), &map, black_box(&mut rot));
    });
    print_row("Instinct::pose h=64 (legacy)", s_pose64_old);
    print_row("Instinct::pose_into h=64", s_pose64);
    print_row("Instinct::pose h=128 (legacy)", s_pose128_old);
    print_row("Instinct::pose_into h=128", s_pose128);

    // 4. RigInstinct::predict (legacy) vs predict_into
    let s_pred64_old = measure_samples(50, 300, 10, || {
        let _ = black_box(rig64.predict(black_box(hips), black_box(&tips)));
    });
    let s_pred64 = measure_samples(200, 600, 50, || {
        let r = rig64.predict_into(black_box(hips), black_box(&tips), black_box(&mut out_rig));
        let _ = black_box(r);
    });
    let s_pred128_old = measure_samples(50, 200, 10, || {
        let _ = black_box(rig128.predict(black_box(hips), black_box(&tips)));
    });
    let s_pred128 = measure_samples(200, 600, 25, || {
        let r = rig128.predict_into(black_box(hips), black_box(&tips), black_box(&mut out_rig));
        let _ = black_box(r);
    });
    let s_route_pred = measure_samples(200, 600, 50, || {
        let r = bus.route_and_predict_into(
            black_box("/rig/biped/core"),
            black_box(&RigClass::BipedCore),
            black_box(Some(expected_hash)),
            black_box(hips),
            black_box(&tips),
            black_box(&mut out_rig),
        );
        let _ = black_box(r);
    });
    print_row("RigInstinct::predict h=64 (legacy)", s_pred64_old);
    print_row("RigInstinct::predict_into h=64", s_pred64);
    print_row("RigInstinct::predict h=128 (legacy)", s_pred128_old);
    print_row("RigInstinct::predict_into h=128", s_pred128);
    print_row("Bus::route_and_predict_into h=64", s_route_pred);

    // 4b. FaceInstinct::predict (SIMD matvec_f32_rows4 16->48->65, 0 allocs)
    let s_face_pred = measure_samples(400, 1000, 100, || {
        let st = face.predict(black_box(&face_ctx));
        let _ = black_box(st);
    });
    print_row("FaceInstinct::predict (16->48->65)", s_face_pred);

    // 5. Quantized i8 vs f32 accuracy check (Instinct h=64, h=128, FaceInstinct)
    let (rmse64, deg64) = eval_body_accuracy(&net64);
    let (rmse128, deg128) = eval_body_accuracy(&net128);
    let face_rmse = eval_face_accuracy(&face);
    println!(
        "QuantizedMlp8 i8 accuracy: body64 rmse={rmse64:.6} ({deg64:.4} deg), body128 rmse={rmse128:.6} ({deg128:.4} deg), face rmse={face_rmse:.6}"
    );

    // 6. CrowdInstinctBank (1,024 heterogeneous agents, LOD mix)
    let mut bank = CrowdInstinctBank::new(&face);
    let sp_biped = bank.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&net64));
    let sp_quad = bank.register_species(RigClass::Quadruped, QuantizedMlp8::from_rig_instinct(&rig_quad));
    let sp_arach = bank.register_species(RigClass::Arachnid, QuantizedMlp8::from_rig_instinct(&rig_arach));
    bank.reserve_agents(1024);

    for i in 0..1024usize {
        let lod = if i < 64 {
            CrowdLod::HeroLod0
        } else if i < 320 {
            CrowdLod::MidLod1
        } else {
            CrowdLod::CrowdLod2
        };
        let (sp, cls) = if i < 800 {
            (sp_biped, RigClass::BipedCore)
        } else if i < 928 {
            (sp_quad, RigClass::Quadruped)
        } else {
            (sp_arach, RigClass::Arachnid)
        };
        let ctx = FaceContext {
            valence: ((i as f32) * 0.13).sin(),
            arousal: 0.5 + 0.4 * ((i as f32) * 0.07).cos(),
            breath_phase: (i as f32 * 0.03) % 1.0,
            gaze_x: ((i as f32) * 0.11).sin() * 0.5,
            gaze_y: ((i as f32) * 0.17).cos() * 0.3,
            ..FaceContext::default()
        };
        bank.add_agent_checked(sp, &cls, lod, &x, ctx, i as u64 + 1)
            .expect("add agent");
    }

    let s_crowd_lod = measure_samples(16, 120, 1, || {
        let st = bank.step(1.0 / 120.0);
        let _ = black_box(st);
    });
    print_row("CrowdBank 1024 (LOD stagger)", s_crowd_lod);

    // 7. CrowdInstinctBank (1,024 ALL HeroLod0 un-staggered worst-case)
    let mut bank_all = CrowdInstinctBank::new(&face);
    let sp_all = bank_all.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&net64));
    bank_all.reserve_agents(1024);
    for i in 0..1024usize {
        let ctx = FaceContext {
            valence: ((i as f32) * 0.13).sin(),
            arousal: 0.5,
            breath_phase: (i as f32 * 0.03) % 1.0,
            ..FaceContext::default()
        };
        bank_all
            .add_agent_checked(sp_all, &RigClass::BipedCore, CrowdLod::HeroLod0, &x, ctx, i as u64 + 1)
            .expect("add agent");
    }
    let s_crowd_all = measure_samples(16, 80, 1, || {
        let st = bank_all.step(1.0 / 120.0);
        let _ = black_box(st);
    });
    print_row("CrowdBank 1024 (ALL HeroLod0)", s_crowd_all);

    // 8. CrowdVitalsSoA (1,024 agents continuous physiological loop)
    let mut vitals = CrowdVitalsSoA::with_agents(1024);
    for i in 0..1024usize {
        let eff = ((i as f32) * 0.017).sin().abs();
        let fear = ((i as f32) * 0.031).cos().abs() * 0.5;
        let aro = 0.2 + 0.6 * ((i as f32) * 0.023).sin().abs();
        vitals.set_drive(i, eff, fear, aro);
    }
    let s_vitals = measure_samples(64, 400, 10, || {
        vitals.step_all(1.0 / 120.0);
        black_box(vitals.heart_bpm[0]);
    });
    print_row("CrowdVitalsSoA 1024 step_all", s_vitals);

    // 9. Multi-species Living Crowd (512 Bipeds + 256 Quadrupeds + 128 Avians + 128 Arachnids)
    let mut living = CrowdInstinctBank::new(&face);
    let sp_l_biped =
        living.register_species(RigClass::BipedCore, QuantizedMlp8::from_instinct(&net64));
    let sp_l_quad =
        living.register_rig_species(&rig_quad);
    let sp_l_avian =
        living.register_rig_species(&rig_avian);
    let sp_l_arach =
        living.register_rig_species(&rig_arach);
    living.reserve_agents(1024);

    let h_l_biped = living.species_schema_hash(sp_l_biped).unwrap();
    let h_l_quad = living.species_schema_hash(sp_l_quad).unwrap();
    let h_l_avian = living.species_schema_hash(sp_l_avian).unwrap();
    let h_l_arach = living.species_schema_hash(sp_l_arach).unwrap();

    for i in 0..1024usize {
        let lod = if i < 64 {
            CrowdLod::HeroLod0
        } else if i < 320 {
            CrowdLod::MidLod1
        } else {
            CrowdLod::CrowdLod2
        };
        let (sp, cls) = if i < 512 {
            (sp_l_biped, RigClass::BipedCore)
        } else if i < 768 {
            (sp_l_quad, RigClass::Quadruped)
        } else if i < 896 {
            (sp_l_avian, RigClass::Avian)
        } else {
            (sp_l_arach, RigClass::Arachnid)
        };
        let ctx = FaceContext {
            valence: ((i as f32) * 0.13).sin(),
            arousal: 0.3 + 0.5 * ((i as f32) * 0.07).cos().abs(),
            effort: ((i as f32) * 0.05).sin().abs(),
            fear: ((i as f32) * 0.03).cos().abs() * 0.4,
            breath_phase: (i as f32 * 0.03) % 1.0,
            gaze_x: ((i as f32) * 0.11).sin() * 0.5,
            gaze_y: ((i as f32) * 0.17).cos() * 0.3,
            ..FaceContext::default()
        };
        living
            .add_agent_checked(sp, &cls, lod, &x, ctx, i as u64 + 1)
            .expect("add living agent");
    }

    // Confirm cross-species rejection returns ClassMismatch before timing.
    assert_eq!(
        living.route_agent_checked(512, "/rig/biped/anatomy", &RigClass::Quadruped, None),
        Err(RigError::ClassMismatch {
            expected: RigClass::Quadruped,
            got: RigClass::BipedAnatomy,
        })
    );
    assert_eq!(
        living.route_agent_checked(896, "/rig/biped/core", &RigClass::Arachnid, None),
        Err(RigError::ClassMismatch {
            expected: RigClass::Arachnid,
            got: RigClass::BipedCore,
        })
    );

    let living_routes = [
        (sp_l_biped, "/rig/biped/core", &RigClass::BipedCore, Some(h_l_biped)),
        (sp_l_quad, "/rig/quadruped", &RigClass::Quadruped, Some(h_l_quad)),
        (sp_l_avian, "/rig/avian", &RigClass::Avian, Some(h_l_avian)),
        (sp_l_arach, "/rig/arachnid", &RigClass::Arachnid, Some(h_l_arach)),
    ];
    let s_living = measure_samples(24, 160, 1, || {
        let st = living
            .step_multi_species_checked(1.0 / 120.0, &living_routes)
            .expect("checked multi-species step");
        let _ = black_box(st);
    });
    print_row("LivingCrowd 1024 (4-sp+face+vit)", s_living);

    // Enforce all zero-alloc and latency gates.
    let mut failures = Vec::new();
    let check = |failures: &mut Vec<String>, label: &str, s: Stats, max_ns: f64| {
        if s.alloc_count != 0 {
            failures.push(format!("{label}: expected 0 allocs, got {} ({} B)", s.alloc_count, s.alloc_bytes));
        }
        if s.p50_ns > max_ns {
            failures.push(format!("{label}: p50 {} > budget {}", fmt_time(s.p50_ns), fmt_time(max_ns)));
        }
    };

    check(&mut failures, "route_checked", s_route, 50.0);
    check(&mut failures, "answer_into h=64", s_ans64, 1_800.0);
    check(&mut failures, "answer_into h=128", s_ans128, 5_500.0);
    check(&mut failures, "pose_into h=128", s_pose128, 15_000.0);
    check(&mut failures, "predict_into h=64", s_pred64, 1_800.0);
    check(&mut failures, "predict_into h=128", s_pred128, 5_500.0);
    check(&mut failures, "route_and_predict_into h=64", s_route_pred, 2_000.0);
    check(&mut failures, "FaceInstinct::predict", s_face_pred, 2_500.0);
    check(&mut failures, "crowd 1024 LOD", s_crowd_lod, 4_000_000.0);
    check(&mut failures, "crowd 1024 ALL HeroLod0", s_crowd_all, 8_000_000.0);
    check(&mut failures, "vitals 1024 step_all", s_vitals, 100_000.0);
    check(&mut failures, "living crowd 1024 4-sp+face+vit", s_living, 1_500_000.0);

    if rmse64 > 0.005 || deg64 > 0.15 {
        failures.push(format!("i8 body64 accuracy out of budget: rmse={rmse64:.6}, deg={deg64:.4}"));
    }
    if rmse128 > 0.005 || deg128 > 0.15 {
        failures.push(format!("i8 body128 accuracy out of budget: rmse={rmse128:.6}, deg={deg128:.4}"));
    }
    if face_rmse > 0.005 {
        failures.push(format!("i8 face accuracy out of budget: rmse={face_rmse:.6}"));
    }

    let scalar_1024_est_ns = (s_ans64_old.p50_ns + 1_200.0) * 1024.0;
    println!(
        "Crowd speedup vs scalar f32 answer (1024 agents): LOD={:.2}x, ALL-Hero={:.2}x",
        scalar_1024_est_ns / s_crowd_lod.p50_ns,
        scalar_1024_est_ns / s_crowd_all.p50_ns
    );

    if !failures.is_empty() {
        eprintln!("PERF GATE FAILED:");
        for f in &failures {
            eprintln!("  - {f}");
        }
        std::process::exit(1);
    }
    println!("ALL GATES PASSED (0 steady-state allocs across all hot paths).");
}

fn eval_body_accuracy(net: &Instinct) -> (f64, f64) {
    let q = QuantizedMlp8::from_instinct(net);
    let mut in_soa = vec![[0.0f32; 8]; IN];
    let mut ha = vec![[0.0f32; 8]; q.max_hidden_dim];
    let mut hb = vec![[0.0f32; 8]; q.max_hidden_dim];
    let mut out_soa = vec![[0.0f32; 8]; OUT];
    let mut sq = 0.0f64;
    let mut deg_sq = 0.0f64;
    let mut cnt = 0usize;
    let mut deg_cnt = 0usize;

    for b in 0..8usize {
        let mut xs = [[0.0f32; IN]; 8];
        for lane in 0..8 {
            for i in 0..IN {
                let v = ((b * 97 + lane * 13 + i * 7) as f32 * 0.17).sin() * 0.85;
                xs[lane][i] = v;
                in_soa[i][lane] = v;
            }
        }
        q.normalize_batch8(&mut in_soa);
        q.eval_batch8(&in_soa, &mut ha, &mut hb, &mut out_soa);
        for lane in 0..8 {
            let ref_out = net.answer(&xs[lane]);
            for o in 0..OUT {
                let d = f64::from(out_soa[o][lane] - ref_out[o]);
                sq += d * d;
                cnt += 1;
            }
            for j in 0..(OUT / 6) {
                let q_ref = turn(&ref_out[j * 6..j * 6 + 6]);
                let q_arr = [
                    out_soa[j * 6][lane],
                    out_soa[j * 6 + 1][lane],
                    out_soa[j * 6 + 2][lane],
                    out_soa[j * 6 + 3][lane],
                    out_soa[j * 6 + 4][lane],
                    out_soa[j * 6 + 5][lane],
                ];
                let d_deg = f64::from(q_ref.angle_between(turn(&q_arr)).to_degrees());
                deg_sq += d_deg * d_deg;
                deg_cnt += 1;
            }
        }
    }
    ((sq / cnt as f64).sqrt(), (deg_sq / deg_cnt as f64).sqrt())
}

fn eval_face_accuracy(face: &FaceInstinct) -> f64 {
    let q = QuantizedMlp8::from_face_instinct(face);
    let mut in_soa = vec![[0.0f32; 8]; FACE_CONTEXT_DIM];
    let mut ha = vec![[0.0f32; 8]; FACE_HIDDEN_DIM];
    let mut hb = vec![[0.0f32; 8]; FACE_HIDDEN_DIM];
    let mut out_soa = vec![[0.0f32; 8]; FACE_MUSCLE_CHANNELS];
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let presets = [
        FaceContext { valence: 0.9, social_smile: 0.8, ..FaceContext::default() },
        FaceContext { arousal: 0.8, surprise: 0.9, ..FaceContext::default() },
        FaceContext { pain: 0.7, effort: 0.9, ..FaceContext::default() },
        FaceContext { disgust: 0.85, ..FaceContext::default() },
        FaceContext { fear: 0.8, heart_norm: 0.9, ..FaceContext::default() },
        FaceContext { valence: -0.8, fatigue: 0.7, ..FaceContext::default() },
        FaceContext { speech_energy: 0.9, speech_open: 0.8, ..FaceContext::default() },
        FaceContext { gaze_x: 0.6, gaze_y: -0.5, ..FaceContext::default() },
    ];
    for lane in 0..8 {
        let a = presets[lane].to_array();
        for i in 0..FACE_CONTEXT_DIM {
            in_soa[i][lane] = a[i];
        }
    }
    q.normalize_batch8(&mut in_soa);
    q.eval_batch8(&in_soa, &mut ha, &mut hb, &mut out_soa);
    for lane in 0..8 {
        let ref_st = face.predict(&presets[lane]);
        for c in 0..FACE_MUSCLE_CHANNELS {
            let raw = out_soa[c][lane];
            let qv = if foreplay_motion::face_instinct::is_bipolar_channel(c) {
                raw.clamp(-1.0, 1.0)
            } else {
                raw.clamp(0.0, 1.0)
            };
            let d = f64::from(qv - ref_st.values[c]);
            sq += d * d;
            cnt += 1;
        }
    }
    (sq / cnt as f64).sqrt()
}
