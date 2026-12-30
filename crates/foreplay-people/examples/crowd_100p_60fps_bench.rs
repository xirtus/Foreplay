// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Full-stack `100`-person `60 FPS` (`< 16.67 ms`) GPU crowd proof benchmark
//! (`#1058` + `#1070`, Wave 6).
//!
//! Chains ALL THREE GPU pipelines on ONE shared `wgpu::Device` / `wgpu::Queue` inside
//! ONE single `CommandEncoder` and ONE `queue.submit()` per frame:
//! 1. `MovingMusclesBatchGpu` (`100p × 192 = 19,200` strands; authoritative `BoneAffine` + `pctrl` host upload)
//! 2. `ResidentFleshBatchGpu` (`100p × 18,439 = 1,843,900` verts, M4 `20H/30M/50S` LOD;
//!    zero CPU muscle upload, zero duplicate `DualBone16` upload via GPU `pack_affine_to_dual16`)
//! 3. `CrowdClothLodBatchGpu` / `NedoClothBatchGpu` (`100p × 1,037 = 103,700` cloth verts):
//!    - (A) `f32_lod_20h_80w`: `NedoGemmPrecision::F32`, `20` Hero `4`-round NEDO + `80` GPU Skin-Wrap & 17-Capsule SDF
//!    - (B) `f16_lod_20h_80w`: `NedoGemmPrecision::F16`, `20` Hero `4`-round NEDO + `80` GPU Skin-Wrap & 17-Capsule SDF
//!    - (C) `f16_100p_hero_4r`: `NedoGemmPrecision::F16`, full `100` Hero `4`-round NEDO (pure `SHADER_F16` speedup vs Wave 5's `81.975 ms` FP32 baseline)
//!
//! Usage:
//!   cargo run --release --locked -p foreplay-people --features gpu \
//!     --example crowd_100p_60fps_bench -- \
//!     [--weights <path>] [--garment t-shirt] [--edge 0.030] [--people 100] \
//!     [--hero 20] [--rounds 4] [--warmup 10] [--iters 30] [--deterministic] [--json]

#![forbid(unsafe_code)]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("crowd_100p_60fps_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    gpu_bench::run();
}

#[cfg(feature = "gpu")]
mod gpu_bench {
    use bevy_math::{Affine3A, Vec3};
    use foreplay_anatomy::pose::Affine;
    use foreplay_anatomy::soa::Capsule;
    use foreplay_drape::nedo::{NEDO_PARAM_COUNT, NEDO_WIDTH, NedoNet};
    use foreplay_people::closet::garment;
    use foreplay_people::flesh_lod::{
        FleshLodConfig, FleshLodInput, FleshLodState, LodTier, plan_crowd,
    };
    use foreplay_people::muscles_gpu::MuscleGpuFrame;
    use foreplay_people::nedo_gpu::{
        NedoClothBatchGpu, NedoGemmPrecision, max_capsule_penetration_m, posed_anatomy_capsules,
    };
    use foreplay_people::{
        CrowdClothLodBatchGpu, Dressed, Flesh, FleshDrive, Flex, Life, Load, ModalJiggle, Motion,
        MovingMusclesBatchGpu, MuscleState, Person, PersonRecipe, PoseSpec, ResidentFleshBatchGpu,
        ResidentFrame,
    };
    use foreplay_skin::BodyMotion;
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::time::Instant;

    const REL_WEIGHTS_PATH: &str = "docs/amok/dec27-overhaul/artifacts/nedo_weights_v2.bin";
    const DEFAULT_GARMENT: &str = "t-shirt";
    const DEFAULT_EDGE_M: f32 = 0.030;
    const DEFAULT_PEOPLE: usize = 100;
    const DEFAULT_HERO: usize = 20;
    const N_TEMPLATES: usize = 10;
    const DEFAULT_ROUNDS: usize = 4;
    const DEFAULT_WARMUP: usize = 10;
    const DEFAULT_ITERS: usize = 30;
    const SEQ_LEN: usize = 40;
    const DT: f32 = 1.0 / 60.0;
    const TARGET_60FPS_MS: f64 = 16.67;
    const WAVE5_FP32_100P_CLOTH_MS: f64 = 81.975;

    /// Resolves `(disk_path, display_path)` for `NEDO0001` weights when available.
    ///
    /// - If `--weights <path>` was passed, reads `<path>` and reports `<path>` verbatim.
    /// - Otherwise checks `NEDO_WEIGHTS_PATH`, then relative repo/worktree candidates,
    ///   reporting `REL_WEIGHTS_PATH` when matched via default candidates so no local
    ///   workstation path leaks into JSON output.
    fn resolve_weights_path(cli_override: Option<&str>) -> Option<(PathBuf, String)> {
        if let Some(raw) = cli_override {
            let p = PathBuf::from(raw);
            return p.exists().then(|| (p, raw.to_string()));
        }
        if let Ok(env_path) = std::env::var("NEDO_WEIGHTS_PATH") {
            if !env_path.is_empty() {
                let p = PathBuf::from(&env_path);
                if p.exists() {
                    let display = if env_path.ends_with(REL_WEIGHTS_PATH) {
                        REL_WEIGHTS_PATH.to_string()
                    } else {
                        env_path
                    };
                    return Some((p, display));
                }
                return None;
            }
        }
        let rel_direct = PathBuf::from(REL_WEIGHTS_PATH);
        if rel_direct.exists() {
            return Some((rel_direct, REL_WEIGHTS_PATH.to_string()));
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            PathBuf::from("../..").join(REL_WEIGHTS_PATH),
            PathBuf::from("../../../fp-engine").join(REL_WEIGHTS_PATH),
            PathBuf::from("../../../../fp-engine").join(REL_WEIGHTS_PATH),
        ] {
            let candidate = manifest_dir.join(rel);
            if candidate.exists() {
                return Some((candidate, REL_WEIGHTS_PATH.to_string()));
            }
        }
        None
    }

    fn format_hardware_note(adapter: &str) -> String {
        if adapter.contains("RTX") {
            format!("{adapter} (live RTX measurement)")
        } else {
            format!("{adapter}; RTX 3070 unmeasured until x17 #958")
        }
    }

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

    fn parse_usize_flag(flag: &str, raw: &str, allow_zero: bool) -> usize {
        let val: usize = raw.parse().unwrap_or_else(|_| {
            eprintln!("invalid {flag} value: {raw}");
            std::process::exit(2);
        });
        if !allow_zero && val == 0 {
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
    /// `--deterministic` is passed or `nedo_weights_v2.bin` is absent.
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

    /// Strict 60 FPS (`< 16.67 ms`) acceptance gate: requires all outputs finite,
    /// full host+GPU wall clock `< 16.67 ms`, and (whenever hardware timestamp queries
    /// are supported) strictly positive active GPU pass sum `< 16.67 ms`.
    fn check_meets_60fps(
        ts_supported: bool,
        all_finite: bool,
        ts_p50_ms: f64,
        wall_p50_ms: f64,
    ) -> bool {
        if ts_supported {
            all_finite
                && ts_p50_ms.is_finite()
                && ts_p50_ms > 0.0
                && ts_p50_ms < TARGET_60FPS_MS
                && wall_p50_ms.is_finite()
                && wall_p50_ms < TARGET_60FPS_MS
        } else {
            all_finite && wall_p50_ms.is_finite() && wall_p50_ms < TARGET_60FPS_MS
        }
    }

    struct BenchModeResult {
        precision_requested: &'static str,
        f16_active: bool,
        n_hero: u32,
        n_wrap: u32,
        ts_p50_ms: f64,
        ts_p99_ms: f64,
        wall_p50_ms: f64,
        wall_p99_ms: f64,
        muscles_ts_p50_ms: f64,
        flesh_ts_p50_ms: f64,
        hero_cloth_ts_p50_ms: f64,
        wrap_cloth_ts_p50_ms: f64,
        cloth_only_ts_p50_ms: f64,
        upload_bytes_per_frame: u64,
        muscles_upload_bytes: u64,
        flesh_chained_upload_bytes: u64,
        cloth_upload_bytes: u64,
        nedo_chunk_people: u32,
        nedo_scratch_bytes: u64,
        hero_capsule_max_pen_mm: f32,
        wrap_capsule_max_pen_mm: f32,
        all_finite: bool,
        meets_60fps_16_67ms: bool,
    }

    impl BenchModeResult {
        fn format_json(&self, include_cloth_only: bool) -> String {
            let extra = if include_cloth_only {
                let speedup = if self.cloth_only_ts_p50_ms.is_finite()
                    && self.cloth_only_ts_p50_ms > 0.0
                {
                    WAVE5_FP32_100P_CLOTH_MS / self.cloth_only_ts_p50_ms
                } else {
                    f64::NAN
                };
                format!(
                    "    \"cloth_only_ts_p50_ms\": {},\n\
                     \x20   \"cloth_speedup_vs_wave5_fp32_x\": {},\n",
                    fmt_f64(self.cloth_only_ts_p50_ms, 3),
                    fmt_f64(speedup, 2),
                )
            } else {
                String::new()
            };
            format!(
                "{{\n\
    \"precision_requested\": \"{}\",\n\
    \"f16_active\": {},\n\
    \"n_hero\": {},\n\
    \"n_wrap\": {},\n\
    \"ts_p50_ms\": {},\n\
    \"ts_p99_ms\": {},\n\
    \"wall_p50_ms\": {},\n\
    \"wall_p99_ms\": {},\n\
    \"muscles_ts_p50_ms\": {},\n\
    \"flesh_ts_p50_ms\": {},\n\
    \"hero_cloth_ts_p50_ms\": {},\n\
    \"wrap_cloth_ts_p50_ms\": {},\n\
{extra}\
    \"upload_bytes_per_frame\": {},\n\
    \"muscles_upload_bytes\": {},\n\
    \"flesh_chained_upload_bytes\": {},\n\
    \"cloth_upload_bytes\": {},\n\
    \"nedo_chunk_people\": {},\n\
    \"nedo_scratch_bytes\": {},\n\
    \"hero_capsule_max_pen_mm\": {},\n\
    \"wrap_capsule_max_pen_mm\": {},\n\
    \"all_finite\": {},\n\
    \"meets_60fps_16_67ms\": {}\n\
  }}",
                self.precision_requested,
                self.f16_active,
                self.n_hero,
                self.n_wrap,
                fmt_f64(self.ts_p50_ms, 3),
                fmt_f64(self.ts_p99_ms, 3),
                fmt_f64(self.wall_p50_ms, 3),
                fmt_f64(self.wall_p99_ms, 3),
                fmt_f64(self.muscles_ts_p50_ms, 3),
                fmt_f64(self.flesh_ts_p50_ms, 3),
                fmt_f64(self.hero_cloth_ts_p50_ms, 3),
                fmt_f64(self.wrap_cloth_ts_p50_ms, 3),
                self.upload_bytes_per_frame,
                self.muscles_upload_bytes,
                self.flesh_chained_upload_bytes,
                self.cloth_upload_bytes,
                self.nedo_chunk_people,
                self.nedo_scratch_bytes,
                fmt_f32(self.hero_capsule_max_pen_mm, 4),
                fmt_f32(self.wrap_capsule_max_pen_mm, 4),
                self.all_finite,
                self.meets_60fps_16_67ms,
            )
        }
    }

    fn build_crowd_lod_inputs(
        n_people: usize,
        n_hero: usize,
    ) -> (Vec<FleshLodInput>, Vec<FleshLodState>, usize, usize, usize) {
        let n_rem = n_people.saturating_sub(n_hero);
        let n_mid = if n_people == 100 && n_hero == 20 {
            30
        } else {
            (n_rem * 3) / 8
        };
        let n_sleep = n_rem.saturating_sub(n_mid);
        let n_sleep_slow = (n_sleep * 3) / 5;
        let mid_end = n_hero + n_mid;
        let slow_end = mid_end + n_sleep_slow;

        let inputs: Vec<FleshLodInput> = (0..n_people)
            .map(|k| {
                if k < n_hero {
                    FleshLodInput {
                        distance_m: 4.0 + k as f32 * 0.5,
                        speed_mps: 3.0,
                    }
                } else if k < mid_end {
                    FleshLodInput {
                        distance_m: 16.0 + (k - n_hero) as f32 * 0.28,
                        speed_mps: 1.4,
                    }
                } else if k < slow_end {
                    FleshLodInput {
                        distance_m: 28.0 + (k - mid_end) as f32 * 0.3,
                        speed_mps: 0.02,
                    }
                } else {
                    FleshLodInput {
                        distance_m: 44.0 + (k - slow_end) as f32 * 0.8,
                        speed_mps: 1.2,
                    }
                }
            })
            .collect();
        let states: Vec<FleshLodState> = (0..n_people)
            .map(|k| {
                let tier = if k < n_hero {
                    LodTier::Hero240Hz
                } else if k < mid_end {
                    LodTier::Mid60HzNoHang
                } else {
                    LodTier::SleepSkip
                };
                FleshLodState::new(tier)
            })
            .collect();
        (inputs, states, n_hero, n_mid, n_sleep)
    }

    pub fn run() {
        let mut weights_override: Option<String> = None;
        let mut garment_name = DEFAULT_GARMENT.to_string();
        let mut edge_m = DEFAULT_EDGE_M;
        let mut n_people = DEFAULT_PEOPLE;
        let mut hero_override: Option<usize> = None;
        let mut rounds = DEFAULT_ROUNDS;
        let mut warmup = DEFAULT_WARMUP;
        let mut iters = DEFAULT_ITERS;
        let mut deterministic = false;
        let mut emit_json = false;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--json" => emit_json = true,
                "--deterministic" => deterministic = true,
                "--weights" => {
                    weights_override = Some(args.next().unwrap_or_else(|| {
                        eprintln!("--weights requires a path");
                        std::process::exit(2);
                    }));
                }
                s if s.starts_with("--weights=") => {
                    weights_override = Some(s["--weights=".len()..].to_string());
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
                    n_people = parse_usize_flag("--people", &raw, false);
                }
                s if s.starts_with("--people=") => {
                    n_people = parse_usize_flag("--people", &s["--people=".len()..], false);
                }
                "--hero" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--hero requires an integer >= 0");
                        std::process::exit(2);
                    });
                    hero_override = Some(parse_usize_flag("--hero", &raw, true));
                }
                s if s.starts_with("--hero=") => {
                    hero_override = Some(parse_usize_flag("--hero", &s["--hero=".len()..], true));
                }
                "--rounds" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--rounds requires an integer >= 1");
                        std::process::exit(2);
                    });
                    rounds = parse_usize_flag("--rounds", &raw, false);
                }
                s if s.starts_with("--rounds=") => {
                    rounds = parse_usize_flag("--rounds", &s["--rounds=".len()..], false);
                }
                "--warmup" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--warmup requires an integer >= 0");
                        std::process::exit(2);
                    });
                    warmup = parse_usize_flag("--warmup", &raw, true);
                }
                s if s.starts_with("--warmup=") => {
                    warmup = parse_usize_flag("--warmup", &s["--warmup=".len()..], true);
                }
                "--iters" => {
                    let raw = args.next().unwrap_or_else(|| {
                        eprintln!("--iters requires an integer >= 1");
                        std::process::exit(2);
                    });
                    iters = parse_usize_flag("--iters", &raw, false);
                }
                s if s.starts_with("--iters=") => {
                    iters = parse_usize_flag("--iters", &s["--iters=".len()..], false);
                }
                other => {
                    eprintln!("unknown flag: {other}");
                    std::process::exit(2);
                }
            }
        }

        let n_hero = hero_override.unwrap_or_else(|| n_people.min(DEFAULT_HERO));
        if n_hero > n_people {
            eprintln!("--hero ({n_hero}) cannot exceed --people ({n_people})");
            std::process::exit(2);
        }

        // Load real NEDO0001 weights or fall back cleanly to deterministic descent net.
        let (net, using_real_weights, weights_path_display) = if deterministic {
            (make_deterministic_descent_net(), false, None)
        } else if let Some((disk_path, display_path)) =
            resolve_weights_path(weights_override.as_deref())
        {
            let bytes = std::fs::read(&disk_path).unwrap_or_else(|e| {
                eprintln!("failed to read weights from {}: {e}", disk_path.display());
                std::process::exit(1);
            });
            let parsed = NedoNet::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("NedoNet::from_bytes failed: {e}");
                std::process::exit(1);
            });
            (parsed, true, Some(display_path))
        } else {
            (make_deterministic_descent_net(), false, None)
        };

        // 1. Build 10 diverse adult body templates × 10 people = 100p crowd.
        let templates: Vec<Person> = (0..N_TEMPLATES)
            .map(|k| {
                let (woman, h, kg, age) = match k {
                    0 => (true, 1.65, 98.0, 34.0),  // heavy woman
                    1 => (false, 1.80, 72.0, 29.0), // lean man
                    _ => {
                        let woman = k % 2 == 0;
                        let kg = 54.0 + ((k * 19) % 74) as f32;
                        let h = if woman {
                            1.56 + ((k * 7) % 24) as f32 * 0.01
                        } else {
                            1.66 + ((k * 11) % 28) as f32 * 0.01
                        };
                        let age = if k % 5 == 0 { 78.0 } else { 30.0 };
                        (woman, h, kg, age)
                    }
                };
                let mut r = if woman {
                    PersonRecipe::woman(k as u64, h, kg)
                } else {
                    PersonRecipe::man(k as u64, h, kg)
                };
                r.variety = 0.25;
                if age > 40.0 {
                    r.set_life(Life {
                        age_years: age,
                        fitness: 0.3,
                        ..Life::default()
                    });
                }
                Person::new(&r).expect("template person")
            })
            .collect();

        let template_fleshes: Vec<Flesh> = templates
            .iter()
            .map(|p| Flesh::new(p).expect("template flesh"))
            .collect();
        let template_modals: Vec<ModalJiggle> = templates
            .iter()
            .zip(&template_fleshes)
            .map(|(p, f)| ModalJiggle::from_jiggle(p, &f.jiggle))
            .collect();

        let n_flesh_verts = templates[0].body.rest_positions.len();
        let n_bones = templates[0].anatomy.bones().len();
        let n_strands = template_fleshes[0].muscles.rig.strands.len();

        let tpl_refs: Vec<&Person> = templates.iter().collect();
        let tpl_ids: Vec<u32> = (0..n_people).map(|k| (k % N_TEMPLATES) as u32).collect();
        let flesh_refs: Vec<&Flesh> = (0..n_people)
            .map(|k| &template_fleshes[k % N_TEMPLATES])
            .collect();
        let modal_refs: Vec<&ModalJiggle> = (0..n_people)
            .map(|k| &template_modals[k % N_TEMPLATES])
            .collect();

        // 2. Dress reference cloth template (t-shirt 0.030 m -> 1,037 cloth verts/p = 103,700 total).
        let cloth_person_ref =
            Person::new(&PersonRecipe::man(1, 1.79, 77.0)).expect("cloth ref person");
        let mut dressed = Dressed::new(&cloth_person_ref).expect("dressed");
        let item = garment(&garment_name).unwrap_or_else(|| {
            eprintln!("unknown closet garment: {garment_name}");
            std::process::exit(2);
        });
        let mut design = item.design;
        design.edge = edge_m;
        dressed.wear_loose(&design, &item.fabric);
        let garments = [(&dressed.worn[0].sewn, &item.fabric)];
        let dress_pose = dressing_pose();
        let n_cloth_verts = dressed.cloth.at.len();
        let cloth_pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

        // 3. Precompute a seamless looping 40-frame running pose bank (plus CPU posed
        //    capsules ONLY for frame-0 seating & post-loop penetration verification).
        let run_period = Motion::Run.period();
        let mut seq_mats: Vec<Vec<Vec<Affine>>> = Vec::with_capacity(N_TEMPLATES);
        let mut seq_caps: Vec<Vec<Vec<Capsule>>> = Vec::with_capacity(N_TEMPLATES);
        for tpl in &templates {
            let mut m_seq = Vec::with_capacity(SEQ_LEN);
            let mut c_seq = Vec::with_capacity(SEQ_LEN);
            for fi in 0..SEQ_LEN {
                let t = (fi as f32 / SEQ_LEN as f32) * run_period;
                let pose = Motion::Run.pose(&tpl.anatomy, t);
                let mats = tpl.bone_matrices(&pose).expect("bone_matrices");
                let caps = posed_anatomy_capsules(&tpl.anatomy, &mats);
                m_seq.push(mats);
                c_seq.push(caps);
            }
            seq_mats.push(m_seq);
            seq_caps.push(c_seq);
        }
        let rest_caps_per_person: Vec<&[Capsule]> = (0..n_people)
            .map(|k| templates[k % N_TEMPLATES].anatomy.capsules())
            .collect();
        let n_bones_u32 = u32::try_from(n_bones).expect("n_bones u32");

        let muscle_drive = FleshDrive {
            load: Some(Load::default()),
            flex: Flex::default(),
            ..FleshDrive::default()
        };

        // 4. Create ONE shared wgpu::Device & wgpu::Queue (with optional TIMESTAMP_QUERY | SHADER_F16).
        let (device, queue, mut muscles) = MovingMusclesBatchGpu::new_headless(
            &tpl_refs,
            &tpl_ids,
            &flesh_refs,
            Some(&modal_refs),
        )
        .expect("MovingMusclesBatchGpu::new_headless");
        let adapter_name = muscles.adapter_name().to_string();
        let hardware_note = format_hardware_note(&adapter_name);
        let ts_supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let shader_f16_supported = device.features().contains(wgpu::Features::SHADER_F16);

        let mut flesh = ResidentFleshBatchGpu::new(
            &device,
            &queue,
            &tpl_refs,
            &tpl_ids,
            &modal_refs,
            Some(&flesh_refs),
        )
        .expect("ResidentFleshBatchGpu::new");
        flesh.attach_gpu_muscle_buffers(&device, muscles.thick_buffer(), muscles.tense_buffer());
        flesh.attach_gpu_affine_buffers(
            &device,
            muscles.bone_affines_buffer(),
            muscles.pctrl_buffer(),
        );

        let lod_cfg = FleshLodConfig::default();
        let (lod_inputs, lod_states_init, lod_hero_cnt, lod_mid_cnt, lod_sleep_cnt) =
            build_crowd_lod_inputs(n_people, n_hero);

        let muscles_upload_bytes = muscles.upload_bytes_per_frame();
        let flesh_chained_upload_bytes = flesh.upload_bytes_per_frame_chained();
        let n_people_u32 = u32::try_from(n_people).expect("n_people u32");
        let n_hero_u32 = u32::try_from(n_hero).expect("n_hero u32");
        let rounds_u32 = u32::try_from(rounds).expect("rounds u32");

        let mut flesh_check_buf = vec![[0.0f32; 3]; n_people * n_flesh_verts];
        let mut muscle_check_buf = vec![MuscleState::default(); n_people * n_strands];

        // Helper closure to run Benchmarks (A) and (B) via CrowdClothLodBatchGpu.
        let run_lod_mode = |precision: NedoGemmPrecision,
                            prec_label: &'static str,
                            muscles: &mut MovingMusclesBatchGpu,
                            flesh: &mut ResidentFleshBatchGpu,
                            flesh_check_buf: &mut [[f32; 3]],
                            muscle_check_buf: &mut [MuscleState]|
         -> BenchModeResult {
            muscles.reset_all();
            for k in 0..n_people {
                flesh.reset_person(k);
            }
            let mut lod_states = lod_states_init.clone();

            let mut cloth_lod = CrowdClothLodBatchGpu::new(
                &device,
                &queue,
                &net,
                &cloth_person_ref,
                &dress_pose,
                &dressed.cloth,
                &garments,
                n_people_u32,
                n_hero_u32,
                precision,
            )
            .expect("CrowdClothLodBatchGpu::new");
            cloth_lod.attach_gpu_affine_buffers(
                &device,
                muscles.bone_affines_buffer(),
                muscles.pctrl_buffer(),
            );
            assert_eq!(cloth_lod.n_total(), n_people_u32);
            assert_eq!(cloth_lod.total_verts(), n_people_u32 * n_cloth_verts as u32);

            let f16_active = cloth_lod.is_f16_active();
            let hero_u = cloth_lod.n_hero();
            let wrap_u = cloth_lod.n_wrap();
            let lod_clearance = item.fabric.thick + cloth_lod.body_margin();

            if let Some(hero) = cloth_lod.hero_batch_mut() {
                let frame0_hero_caps: Vec<&[Capsule]> = (0..hero_u as usize)
                    .map(|k| seq_caps[k % N_TEMPLATES][(k * 3) % SEQ_LEN].as_slice())
                    .collect();
                hero.project_capsules(&device, &queue, &frame0_hero_caps);
                hero.reset_net_history(&queue);
            }
            cloth_lod.attach_gpu_capsule_poser(
                &device,
                &rest_caps_per_person,
                n_bones_u32,
                muscles.bone_affines_buffer(),
                muscles.pctrl_buffer(),
            );
            assert!(cloth_lod.gpu_capsules_attached());

            let total_steps = warmup + iters;
            let mut ts_samples = Vec::with_capacity(iters);
            let mut wall_samples = Vec::with_capacity(iters);
            let mut m_ts_samples = Vec::with_capacity(iters);
            let mut f_ts_samples = Vec::with_capacity(iters);
            let mut hero_ts_samples = Vec::with_capacity(iters);
            let mut wrap_ts_samples = Vec::with_capacity(iters);

            for step in 0..total_steps {
                let frame_motion = BodyMotion {
                    breath: (step as f32 * DT * 2.1).sin() * 0.65,
                    ..BodyMotion::default()
                };
                let muscle_frames: Vec<MuscleGpuFrame<'_>> = (0..n_people)
                    .map(|k| {
                        let ti = k % N_TEMPLATES;
                        let fi = (step + k * 3) % SEQ_LEN;
                        MuscleGpuFrame {
                            mats: &seq_mats[ti][fi],
                            place: Affine3A::IDENTITY,
                            drive: &muscle_drive,
                            reset: step == 0,
                        }
                    })
                    .collect();
                let resident_frames: Vec<ResidentFrame<'_>> = (0..n_people)
                    .map(|k| {
                        let ti = k % N_TEMPLATES;
                        let fi = (step + k * 3) % SEQ_LEN;
                        ResidentFrame {
                            mats: &seq_mats[ti][fi],
                            states: None,
                            motion: frame_motion,
                            controls: template_modals[ti].controls,
                        }
                    })
                    .collect();
                let lod_plans = plan_crowd(step as u64, &lod_inputs, &mut lod_states, &lod_cfg);

                let t0 = Instant::now();
                muscles.prepare_frame(&queue, &muscle_frames, DT);
                flesh.prepare_frame_from_gpu_affines(&queue, &resident_frames, &lod_plans, DT);
                cloth_lod.prepare_step_gpu_capsules(&queue, DT, true);

                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("crowd_100p_60fps_single_enc"),
                });
                muscles.encode_step(&mut enc);
                flesh.encode_step_from_gpu_affines(&mut enc);
                cloth_lod.encode_step(&mut enc, rounds_u32);
                queue.submit([enc.finish()]);
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if step >= warmup {
                    wall_samples.push(wall_ms);
                    let m_opt = muscles
                        .read_last_gpu_ms(&device, &queue)
                        .map(f64::from)
                        .filter(|v| v.is_finite());
                    let f_opt = flesh
                        .read_last_gpu_ms(&device, &queue)
                        .map(f64::from)
                        .filter(|v| v.is_finite());
                    let hero_opt = if hero_u > 0 {
                        cloth_lod
                            .hero_batch()
                            .and_then(|h| h.read_last_gpu_ms(&device, &queue))
                            .map(f64::from)
                            .filter(|v| v.is_finite())
                    } else if ts_supported {
                        Some(0.0)
                    } else {
                        None
                    };
                    let wrap_opt = if wrap_u > 0 {
                        cloth_lod
                            .read_last_wrap_gpu_ms(&device, &queue)
                            .map(f64::from)
                            .filter(|v| v.is_finite())
                    } else if ts_supported {
                        Some(0.0)
                    } else {
                        None
                    };
                    if let Some(ms) = m_opt {
                        m_ts_samples.push(ms);
                    }
                    if let Some(ms) = f_opt {
                        f_ts_samples.push(ms);
                    }
                    if let Some(ms) = hero_opt {
                        hero_ts_samples.push(ms);
                    }
                    if let Some(ms) = wrap_opt {
                        wrap_ts_samples.push(ms);
                    }
                    if let (Some(m_ms), Some(f_ms), Some(h_ms), Some(w_ms)) =
                        (m_opt, f_opt, hero_opt, wrap_opt)
                    {
                        ts_samples.push(m_ms + f_ms + h_ms + w_ms);
                    }
                }
            }

            // Post-timing verification (zero readback during the timed loop!).
            let last_step = total_steps.saturating_sub(1);
            let mut all_finite = true;
            let mut hero_max_pen_m = 0.0f32;
            let mut wrap_max_pen_m = 0.0f32;

            if hero_u > 0 {
                let mut hero_pos = vec![Vec3::ZERO; hero_u as usize * n_cloth_verts];
                cloth_lod
                    .read_hero_positions(&device, &queue, &mut hero_pos)
                    .expect("read_hero_positions");
                if !hero_pos.iter().all(|p| p.is_finite()) {
                    all_finite = false;
                }
                for p in 0..hero_u as usize {
                    let ti = p % N_TEMPLATES;
                    let fi = (last_step + p * 3) % SEQ_LEN;
                    let slice = &hero_pos[p * n_cloth_verts..(p + 1) * n_cloth_verts];
                    let pen = max_capsule_penetration_m(
                        slice,
                        &cloth_pinned,
                        &seq_caps[ti][fi],
                        lod_clearance,
                    );
                    hero_max_pen_m = hero_max_pen_m.max(pen);
                }
            }
            if wrap_u > 0 {
                let mut wrap_pos = vec![Vec3::ZERO; wrap_u as usize * n_cloth_verts];
                cloth_lod
                    .read_wrap_positions(&device, &queue, &mut wrap_pos)
                    .expect("read_wrap_positions");
                if !wrap_pos.iter().all(|p| p.is_finite()) {
                    all_finite = false;
                }
                for w in 0..wrap_u as usize {
                    let p = hero_u as usize + w;
                    let ti = p % N_TEMPLATES;
                    let fi = (last_step + p * 3) % SEQ_LEN;
                    let slice = &wrap_pos[w * n_cloth_verts..(w + 1) * n_cloth_verts];
                    let pen = max_capsule_penetration_m(
                        slice,
                        &cloth_pinned,
                        &seq_caps[ti][fi],
                        lod_clearance,
                    );
                    wrap_max_pen_m = wrap_max_pen_m.max(pen);
                }
            }

            flesh
                .read_positions(&device, &queue, flesh_check_buf)
                .expect("flesh read_positions");
            if !flesh_check_buf
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            {
                all_finite = false;
            }
            muscles
                .read_states(&device, &queue, muscle_check_buf)
                .expect("muscles read_states");
            if !muscle_check_buf
                .iter()
                .all(|s| s.stretch.is_finite() && s.effort.is_finite() && s.thickness.is_finite())
            {
                all_finite = false;
            }

            let nedo_chunk_people = cloth_lod
                .hero_batch()
                .map_or(0, NedoClothBatchGpu::net_chunk_people);
            let nedo_scratch_bytes = cloth_lod
                .hero_batch()
                .map_or(0, NedoClothBatchGpu::net_scratch_bytes);
            let cloth_upload_bytes = cloth_lod.cloth_upload_bytes_per_frame();
            let upload_bytes_per_frame =
                muscles_upload_bytes + flesh_chained_upload_bytes + cloth_upload_bytes;

            drop(cloth_lod);

            let ts_p50_ms = percentile_f64(&mut ts_samples, 0.50);
            let ts_p99_ms = percentile_f64(&mut ts_samples, 0.99);
            let wall_p50_ms = percentile_f64(&mut wall_samples, 0.50);
            let wall_p99_ms = percentile_f64(&mut wall_samples, 0.99);
            let muscles_ts_p50_ms = percentile_f64(&mut m_ts_samples, 0.50);
            let flesh_ts_p50_ms = percentile_f64(&mut f_ts_samples, 0.50);
            let hero_cloth_ts_p50_ms = percentile_f64(&mut hero_ts_samples, 0.50);
            let wrap_cloth_ts_p50_ms = percentile_f64(&mut wrap_ts_samples, 0.50);
            let meets_60fps_16_67ms =
                check_meets_60fps(ts_supported, all_finite, ts_p50_ms, wall_p50_ms);

            BenchModeResult {
                precision_requested: prec_label,
                f16_active,
                n_hero: hero_u,
                n_wrap: wrap_u,
                ts_p50_ms,
                ts_p99_ms,
                wall_p50_ms,
                wall_p99_ms,
                muscles_ts_p50_ms,
                flesh_ts_p50_ms,
                hero_cloth_ts_p50_ms,
                wrap_cloth_ts_p50_ms,
                cloth_only_ts_p50_ms: f64::NAN,
                upload_bytes_per_frame,
                muscles_upload_bytes,
                flesh_chained_upload_bytes,
                cloth_upload_bytes,
                nedo_chunk_people,
                nedo_scratch_bytes,
                hero_capsule_max_pen_mm: hero_max_pen_m * 1000.0,
                wrap_capsule_max_pen_mm: wrap_max_pen_m * 1000.0,
                all_finite,
                meets_60fps_16_67ms,
            }
        };

        // Benchmark (A): f32_lod_20h_80w
        let res_a = run_lod_mode(
            NedoGemmPrecision::F32,
            "F32",
            &mut muscles,
            &mut flesh,
            &mut flesh_check_buf,
            &mut muscle_check_buf,
        );

        // Benchmark (B): f16_lod_20h_80w
        let res_b = run_lod_mode(
            NedoGemmPrecision::F16,
            "F16",
            &mut muscles,
            &mut flesh,
            &mut flesh_check_buf,
            &mut muscle_check_buf,
        );

        // Benchmark (C): f16_100p_hero_4r (pure SHADER_F16 full 100p 4-round NEDO chained with Muscles + Flesh)
        let res_c = {
            muscles.reset_all();
            for k in 0..n_people {
                flesh.reset_person(k);
            }
            let mut lod_states = lod_states_init.clone();

            let mut cloth_100p = NedoClothBatchGpu::from_cloth_with_precision(
                &device,
                &queue,
                &net,
                &dressed.cloth,
                &garments,
                n_people_u32,
                NedoGemmPrecision::F16,
            )
            .expect("NedoClothBatchGpu::from_cloth_with_precision");
            let f16_active = cloth_100p.is_f16_active();
            let cloth_clearance = item.fabric.thick + cloth_100p.body_margin();

            let frame0_caps: Vec<&[Capsule]> = (0..n_people)
                .map(|k| seq_caps[k % N_TEMPLATES][(k * 3) % SEQ_LEN].as_slice())
                .collect();
            cloth_100p.project_capsules(&device, &queue, &frame0_caps);
            cloth_100p.reset_net_history(&queue);
            cloth_100p.attach_gpu_capsule_poser(
                &device,
                &rest_caps_per_person,
                n_bones_u32,
                0,
                false,
                muscles.bone_affines_buffer(),
                muscles.pctrl_buffer(),
            );
            assert!(cloth_100p.gpu_capsules_attached());

            let nedo_chunk_people = cloth_100p.net_chunk_people();
            let nedo_scratch_bytes = cloth_100p.net_scratch_bytes();
            let cloth_upload_bytes = cloth_100p.upload_bytes_per_frame_gpu_capsules();
            let upload_bytes_per_frame =
                muscles_upload_bytes + flesh_chained_upload_bytes + cloth_upload_bytes;

            let total_steps = warmup + iters;
            let mut ts_samples = Vec::with_capacity(iters);
            let mut wall_samples = Vec::with_capacity(iters);
            let mut m_ts_samples = Vec::with_capacity(iters);
            let mut f_ts_samples = Vec::with_capacity(iters);
            let mut hero_ts_samples = Vec::with_capacity(iters);
            let mut wrap_ts_samples = Vec::with_capacity(iters);

            for step in 0..total_steps {
                let frame_motion = BodyMotion {
                    breath: (step as f32 * DT * 2.1).sin() * 0.65,
                    ..BodyMotion::default()
                };
                let muscle_frames: Vec<MuscleGpuFrame<'_>> = (0..n_people)
                    .map(|k| {
                        let ti = k % N_TEMPLATES;
                        let fi = (step + k * 3) % SEQ_LEN;
                        MuscleGpuFrame {
                            mats: &seq_mats[ti][fi],
                            place: Affine3A::IDENTITY,
                            drive: &muscle_drive,
                            reset: step == 0,
                        }
                    })
                    .collect();
                let resident_frames: Vec<ResidentFrame<'_>> = (0..n_people)
                    .map(|k| {
                        let ti = k % N_TEMPLATES;
                        let fi = (step + k * 3) % SEQ_LEN;
                        ResidentFrame {
                            mats: &seq_mats[ti][fi],
                            states: None,
                            motion: frame_motion,
                            controls: template_modals[ti].controls,
                        }
                    })
                    .collect();
                let lod_plans = plan_crowd(step as u64, &lod_inputs, &mut lod_states, &lod_cfg);

                let t0 = Instant::now();
                muscles.prepare_frame(&queue, &muscle_frames, DT);
                flesh.prepare_frame_from_gpu_affines(&queue, &resident_frames, &lod_plans, DT);
                cloth_100p.prepare_step_gpu_capsules(&queue, DT, true);

                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("crowd_100p_hero_single_enc"),
                });
                muscles.encode_step(&mut enc);
                flesh.encode_step_from_gpu_affines(&mut enc);
                cloth_100p.encode_step(&mut enc, rounds_u32);
                queue.submit([enc.finish()]);
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if step >= warmup {
                    wall_samples.push(wall_ms);
                    let m_opt = muscles
                        .read_last_gpu_ms(&device, &queue)
                        .map(f64::from)
                        .filter(|v| v.is_finite());
                    let f_opt = flesh
                        .read_last_gpu_ms(&device, &queue)
                        .map(f64::from)
                        .filter(|v| v.is_finite());
                    let hero_opt = cloth_100p
                        .read_last_gpu_ms(&device, &queue)
                        .map(f64::from)
                        .filter(|v| v.is_finite());
                    let wrap_opt = if ts_supported { Some(0.0) } else { None };
                    if let Some(ms) = m_opt {
                        m_ts_samples.push(ms);
                    }
                    if let Some(ms) = f_opt {
                        f_ts_samples.push(ms);
                    }
                    if let Some(ms) = hero_opt {
                        hero_ts_samples.push(ms);
                    }
                    if let Some(ms) = wrap_opt {
                        wrap_ts_samples.push(ms);
                    }
                    if let (Some(m_ms), Some(f_ms), Some(h_ms)) = (m_opt, f_opt, hero_opt) {
                        ts_samples.push(m_ms + f_ms + h_ms);
                    }
                }
            }

            let last_step = total_steps.saturating_sub(1);
            let mut all_pos = vec![Vec3::ZERO; n_people * n_cloth_verts];
            cloth_100p
                .read_positions(&device, &queue, &mut all_pos)
                .expect("read_positions 100p");
            let mut all_finite = all_pos.iter().all(|p| p.is_finite());
            let mut hero_max_pen_m = 0.0f32;
            for p in 0..n_people {
                let ti = p % N_TEMPLATES;
                let fi = (last_step + p * 3) % SEQ_LEN;
                let slice = &all_pos[p * n_cloth_verts..(p + 1) * n_cloth_verts];
                let pen = max_capsule_penetration_m(
                    slice,
                    &cloth_pinned,
                    &seq_caps[ti][fi],
                    cloth_clearance,
                );
                hero_max_pen_m = hero_max_pen_m.max(pen);
            }

            flesh
                .read_positions(&device, &queue, &mut flesh_check_buf)
                .expect("flesh read_positions 100p");
            if !flesh_check_buf
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            {
                all_finite = false;
            }
            muscles
                .read_states(&device, &queue, &mut muscle_check_buf)
                .expect("muscles read_states 100p");
            if !muscle_check_buf
                .iter()
                .all(|s| s.stretch.is_finite() && s.effort.is_finite() && s.thickness.is_finite())
            {
                all_finite = false;
            }

            drop(cloth_100p);

            let ts_p50_ms = percentile_f64(&mut ts_samples, 0.50);
            let ts_p99_ms = percentile_f64(&mut ts_samples, 0.99);
            let wall_p50_ms = percentile_f64(&mut wall_samples, 0.50);
            let wall_p99_ms = percentile_f64(&mut wall_samples, 0.99);
            let muscles_ts_p50_ms = percentile_f64(&mut m_ts_samples, 0.50);
            let flesh_ts_p50_ms = percentile_f64(&mut f_ts_samples, 0.50);
            let hero_cloth_ts_p50_ms = percentile_f64(&mut hero_ts_samples, 0.50);
            let wrap_cloth_ts_p50_ms = percentile_f64(&mut wrap_ts_samples, 0.50);
            let cloth_only_ts_p50_ms = hero_cloth_ts_p50_ms;
            let meets_60fps_16_67ms =
                check_meets_60fps(ts_supported, all_finite, ts_p50_ms, wall_p50_ms);

            BenchModeResult {
                precision_requested: "F16",
                f16_active,
                n_hero: n_people_u32,
                n_wrap: 0,
                ts_p50_ms,
                ts_p99_ms,
                wall_p50_ms,
                wall_p99_ms,
                muscles_ts_p50_ms,
                flesh_ts_p50_ms,
                hero_cloth_ts_p50_ms,
                wrap_cloth_ts_p50_ms,
                cloth_only_ts_p50_ms,
                upload_bytes_per_frame,
                muscles_upload_bytes,
                flesh_chained_upload_bytes,
                cloth_upload_bytes,
                nedo_chunk_people,
                nedo_scratch_bytes,
                hero_capsule_max_pen_mm: hero_max_pen_m * 1000.0,
                wrap_capsule_max_pen_mm: 0.0,
                all_finite,
                meets_60fps_16_67ms,
            }
        };

        let overall_meets_60fps = res_b.meets_60fps_16_67ms;
        let esc_adapter = json_escape(&adapter_name);
        let esc_hw = json_escape(&hardware_note);
        let weights_path_json = match &weights_path_display {
            Some(p) if using_real_weights => format!("\"{}\"", json_escape(p)),
            _ => "null".to_string(),
        };
        let esc_garment = json_escape(&garment_name);

        if emit_json {
            println!(
                "{{\n\
  \"probe\": \"crowd_100p_60fps_bench\",\n\
  \"status\": \"ok\",\n\
  \"adapter\": \"{esc_adapter}\",\n\
  \"hardware_note\": \"{esc_hw}\",\n\
  \"timestamp_query_supported\": {ts_supported},\n\
  \"shader_f16_supported\": {shader_f16_supported},\n\
  \"single_command_encoder\": true,\n\
  \"single_queue_submit\": true,\n\
  \"zero_cpu_muscle_upload\": true,\n\
  \"zero_duplicate_bone_upload\": true,\n\
  \"zero_cpu_capsule_upload\": true,\n\
  \"zero_frame_readback\": true,\n\
  \"using_real_weights\": {using_real_weights},\n\
  \"weights_path\": {weights_path_json},\n\
  \"garment\": \"{esc_garment}\",\n\
  \"edge_m\": {},\n\
  \"n_people\": {n_people},\n\
  \"n_templates\": {N_TEMPLATES},\n\
  \"n_bones\": {n_bones},\n\
  \"n_strands_per_person\": {n_strands},\n\
  \"total_strands\": {},\n\
  \"flesh_verts_per_person\": {n_flesh_verts},\n\
  \"total_flesh_verts\": {},\n\
  \"cloth_verts_per_person\": {n_cloth_verts},\n\
  \"total_cloth_verts\": {},\n\
  \"flesh_lod_split\": {{ \"hero\": {lod_hero_cnt}, \"mid\": {lod_mid_cnt}, \"far_sleep\": {lod_sleep_cnt} }},\n\
  \"cloth_lod_split\": {{ \"hero\": {n_hero}, \"wrap\": {} }},\n\
  \"rounds\": {rounds},\n\
  \"warmup_frames\": {warmup},\n\
  \"measured_frames\": {iters},\n\
  \"f32_lod_20h_80w\": {},\n\
  \"f16_lod_20h_80w\": {},\n\
  \"f16_100p_hero_4r\": {},\n\
  \"meets_60fps_16_67ms\": {overall_meets_60fps}\n\
}}",
                fmt_f32(edge_m, 4),
                n_people * n_strands,
                n_people * n_flesh_verts,
                n_people * n_cloth_verts,
                n_people - n_hero,
                res_a.format_json(false),
                res_b.format_json(false),
                res_c.format_json(true),
            );
        } else {
            let c_speedup = if res_c.cloth_only_ts_p50_ms.is_finite()
                && res_c.cloth_only_ts_p50_ms > 0.0
            {
                WAVE5_FP32_100P_CLOTH_MS / res_c.cloth_only_ts_p50_ms
            } else {
                f64::NAN
            };
            println!(
                "crowd_100p_60fps_bench | {adapter_name} | {hardware_note}\n\
                 crowd: {n_people}p ({N_TEMPLATES} tpl) | {} strands | {} flesh verts | {} cloth verts ({garment_name} {edge_m:.3}m, {rounds}r) | weights_real={using_real_weights}\n\
                 (A) f32_lod_20h_80w  [f16={}]: TS p50={} ms (p99={} ms; m={} f={} h={} w={}) | wall p50={} ms (p99={} ms) | up={} B/f | hero_pen={} mm wrap_pen={} mm | finite={} | 60fps={}\n\
                 (B) f16_lod_20h_80w  [f16={}]: TS p50={} ms (p99={} ms; m={} f={} h={} w={}) | wall p50={} ms (p99={} ms) | up={} B/f | hero_pen={} mm wrap_pen={} mm | finite={} | 60fps={}\n\
                 (C) f16_100p_hero_4r [f16={}]: TS p50={} ms (p99={} ms; m={} f={} h={}) | wall p50={} ms (p99={} ms) | cloth_ts={} ms ({}x vs 81.975ms FP32) | up={} B/f | hero_pen={} mm | finite={} | 60fps={}",
                n_people * n_strands,
                n_people * n_flesh_verts,
                n_people * n_cloth_verts,
                res_a.f16_active,
                fmt_f64(res_a.ts_p50_ms, 3),
                fmt_f64(res_a.ts_p99_ms, 3),
                fmt_f64(res_a.muscles_ts_p50_ms, 3),
                fmt_f64(res_a.flesh_ts_p50_ms, 3),
                fmt_f64(res_a.hero_cloth_ts_p50_ms, 3),
                fmt_f64(res_a.wrap_cloth_ts_p50_ms, 3),
                fmt_f64(res_a.wall_p50_ms, 3),
                fmt_f64(res_a.wall_p99_ms, 3),
                res_a.upload_bytes_per_frame,
                fmt_f32(res_a.hero_capsule_max_pen_mm, 4),
                fmt_f32(res_a.wrap_capsule_max_pen_mm, 4),
                res_a.all_finite,
                res_a.meets_60fps_16_67ms,
                res_b.f16_active,
                fmt_f64(res_b.ts_p50_ms, 3),
                fmt_f64(res_b.ts_p99_ms, 3),
                fmt_f64(res_b.muscles_ts_p50_ms, 3),
                fmt_f64(res_b.flesh_ts_p50_ms, 3),
                fmt_f64(res_b.hero_cloth_ts_p50_ms, 3),
                fmt_f64(res_b.wrap_cloth_ts_p50_ms, 3),
                fmt_f64(res_b.wall_p50_ms, 3),
                fmt_f64(res_b.wall_p99_ms, 3),
                res_b.upload_bytes_per_frame,
                fmt_f32(res_b.hero_capsule_max_pen_mm, 4),
                fmt_f32(res_b.wrap_capsule_max_pen_mm, 4),
                res_b.all_finite,
                res_b.meets_60fps_16_67ms,
                res_c.f16_active,
                fmt_f64(res_c.ts_p50_ms, 3),
                fmt_f64(res_c.ts_p99_ms, 3),
                fmt_f64(res_c.muscles_ts_p50_ms, 3),
                fmt_f64(res_c.flesh_ts_p50_ms, 3),
                fmt_f64(res_c.hero_cloth_ts_p50_ms, 3),
                fmt_f64(res_c.wall_p50_ms, 3),
                fmt_f64(res_c.wall_p99_ms, 3),
                fmt_f64(res_c.cloth_only_ts_p50_ms, 3),
                fmt_f64(c_speedup, 2),
                res_c.upload_bytes_per_frame,
                fmt_f32(res_c.hero_capsule_max_pen_mm, 4),
                res_c.all_finite,
                res_c.meets_60fps_16_67ms,
            );
        }
    }
}
