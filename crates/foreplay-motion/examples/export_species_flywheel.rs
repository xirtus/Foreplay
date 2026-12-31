// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust, 100% open (`MPL-2.0`, zero third-party data) multi-species
//! synthetic training flywheel v2 for generalized `FPINST02` [`RigInstinct`] buses.
//!
//! Trains and validates 3 strictly isolated [`RigClass`] controllers driven
//! directly by Foreplay's physics-validated `animal::` modules with
//! species-differentiated biomechanics:
//! 1. `/rig/custom/marine` (`animal::water`: `BOTTLENOSE`, `ORCA`, `BLUE_WHALE`,
//!    `WHITE_SHARK`, `TUNA`, `TROUT`, `EEL`, `ANGLERFISH`; `animal::fins`:
//!    `MANTA`, `BAT_RAY`, `STINGRAY`, `GREEN_TURTLE`, `SEA_LION`).
//!    Differentiates travelling carangiform/thunniform/anguilliform lateral
//!    waves from dorsoventral fluke strokes, lateral head-recoil damping,
//!    pectoral pitch/roll banking, diving, surfacing/breach arcs, and
//!    resting/breathing (`water::Beat::flesh`).
//! 2. `/rig/avian` (`animal::air`: `PELICAN`, `WESTERN_GULL`, `EAGLE`, `CROW`,
//!    `CONDOR`, `OWL`, `TERN` + `animal::wind`: `SEA`, `GRASS`, `CALM`,
//!    `Buffet`). Captures film-traced asymmetric downstroke vs folded-wrist
//!    upstroke recovery, head-stabilized gaze lock, pitch-coupled tail fan
//!    flare, thermal soaring, dive stoop, gust buffeting, flare-to-perch
//!    deceleration, and resting perch breathing.
//! 3. `/rig/quadruped` (`animal::land`: `DOG`, `HORSE`, `CAT`, `DEER`, `HIPPO`,
//!    plus `animal::pounce`, `animal::rest`, `animal::graze`, and `animal::sit`).
//!    Adds extra feline biomechanics: creeping/prowling low-shoulder scapula
//!    roll, digitigrade paw roll, lateral spine S-bend, counterbalancing
//!    sinusoidal tail whip, rotary gallop spine extension/flexion vs diagonal
//!    trot/canter, pounce flight + soft-landing crouch absorption, grazing,
//!    lying/rising, sitting, alert head-turn, and paw-wipe grooming (`sit::Wash`).
//!    Note: `animal::land` defines no `WOLF` constant (reported in output JSON).
//!
//! Usage:
//! ```bash
//! cargo run --release -p foreplay-motion --example export_species_flywheel -- --help
//! cargo run --release -p foreplay-motion --example export_species_flywheel -- --dry-run
//! cargo run --release -p foreplay-motion --example export_species_flywheel -- --out /tmp/species-flywheel-out
//! cargo run --release -p foreplay-motion --example export_species_flywheel -- --cephalopods --out /tmp/species-flywheel-out
//! ```

#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec2, Vec3, vec3};
use foreplay_motion::animal::{air, arms, fins, graze, jets, land, pounce, rest, sit, water, wind, Ask};
use foreplay_motion::instinct::{axes, bend, turn};
use foreplay_motion::rig_instinct::{
    InstinctBus, RIG_INSTINCT_MAGIC, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
};
use foreplay_motion::skeleton::Skeleton;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_OUT: &str = "/tmp/species-flywheel-out";
const HIDDEN: usize = 64;
const EPOCHS: usize = 360;
const BATCH_SIZE: usize = 32;
const LR: f32 = 0.008;
const WEIGHT_DECAY: f32 = 5e-6;
const GRAD_CLIP: f32 = 5.0;
const MARINE_JOINTS: [f32; 5] = [0.22, 0.42, 0.62, 0.80, 0.94];

/// Previous v1 baseline holdout mean angular errors (degrees) for regression reporting.
const BASELINE_MARINE_DEG: f32 = 5.236;
const BASELINE_AVIAN_DEG: f32 = 3.685;
const BASELINE_QUADRUPED_DEG: f32 = 2.104;

#[derive(Clone)]
struct Sample {
    x: Vec<f32>,
    y: Vec<f32>,
    target_rots: Vec<Quat>,
    species: &'static str,
    regime: &'static str,
}

#[derive(Clone)]
struct SpeciesStats {
    name: &'static str,
    regime: &'static str,
    samples: usize,
    max_joint_delta_deg: f32,
    max_tip_abs: f32,
    all_finite: bool,
}

struct CliArgs {
    out_dir: PathBuf,
    dry_run: bool,
    cephalopods: bool,
    help: bool,
}

struct BusMetrics {
    name: String,
    rig_class: RigClass,
    species: Vec<&'static str>,
    species_stats: Vec<SpeciesStats>,
    regimes: Vec<&'static str>,
    total_samples: usize,
    train_samples: usize,
    holdout_samples: usize,
    schema_hash: u64,
    bytes: usize,
    roundtrip_ok: bool,
    train_rms: f32,
    holdout_rms: f32,
    holdout_mean_deg: f32,
    holdout_p95_deg: f32,
    baseline_deg: f32,
    train_ms: f64,
    file_name: String,
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_signed(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        v * 2.0 - 1.0
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn parse_cli_args() -> CliArgs {
    let mut out_dir = PathBuf::from(DEFAULT_OUT);
    let mut dry_run = false;
    let mut cephalopods = false;
    let mut help = false;
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => help = true,
            "--dry-run" | "--verify" => dry_run = true,
            "--cephalopods" => cephalopods = true,
            "--all" => cephalopods = true,
            "--out" => {
                let p = iter.next().expect("--out requires a directory path");
                out_dir = PathBuf::from(p);
            }
            s if s.starts_with("--out=") => {
                out_dir = PathBuf::from(&s["--out=".len()..]);
            }
            s if s.starts_with('-') => panic!("unknown flag: {s} (use --help)"),
            s => out_dir = PathBuf::from(s),
        }
    }
    CliArgs {
        out_dir,
        dry_run,
        cephalopods,
        help,
    }
}

fn print_help() {
    println!(
        "export_species_flywheel — Pure-Rust MPL-2.0 multi-species FPINST02 flywheel\n\
         \n\
         USAGE:\n\
           export_species_flywheel [OPTIONS] [OUT_DIR]\n\
         \n\
         OPTIONS:\n\
           --out <DIR>       Output directory for *.fpinst02 and flywheel_report.json (default: {DEFAULT_OUT})\n\
           --dry-run         Validate all datasets (marine 21 + avian 7 + quadruped 5 + cephalopod 6 = 39 species)\n\
           --verify          Alias for --dry-run (no training or file writes)\n\
           --cephalopods     Also train & export isolated /rig/custom/cephalopod (cephalopod.fpinst02)\n\
           --all             Alias for --cephalopods\n\
           -h, --help        Show this help message and exit\n\
         \n\
         BUSES (strictly isolated RigClass, zero cross-regime weight sharing):\n\
           1. /rig/custom/marine (21 spp): 16 animal::water + 5 animal::fins\n\
           2. /rig/avian (7 spp): PELICAN, WESTERN_GULL, EAGLE, CROW, CONDOR, OWL, TERN\n\
           3. /rig/quadruped (5 spp): DOG, HORSE, CAT, DEER, HIPPO\n\
           4. /rig/custom/cephalopod (6 spp, via --cephalopods or --dry-run): 4 Squid mantle sizes + 2 Octopus sizes"
    );
}

fn make_schema(
    rig_class: RigClass,
    root: &str,
    scale_m: f32,
    tips: &[&str],
    channels: &[(&str, &str)],
) -> RigSchema {
    let chs = channels
        .iter()
        .map(|&(name, parent)| {
            RigChannel::new(
                &rig_class,
                name.to_string(),
                parent.to_string(),
                false,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )
        })
        .collect();
    RigSchema::new(
        rig_class,
        root.to_string(),
        scale_m,
        tips.iter().map(|s| (*s).to_string()).collect(),
        chs,
    )
}

fn relative_rot(parent: Quat, child: Quat) -> Quat {
    (parent.inverse() * child).normalize()
}

fn geodesic_deg(a: Quat, b: Quat) -> f32 {
    let dot = a.normalize().dot(b.normalize()).abs().clamp(0.0, 1.0);
    (2.0 * dot.acos()).to_degrees()
}

fn pack_sample(schema: &RigSchema, root: (Vec3, Quat), tips: &[Vec3], rots: &[Quat]) -> Sample {
    assert_eq!(tips.len(), schema.tips.len());
    assert_eq!(rots.len(), schema.channels.len());
    let x = schema.encode_query(root, tips);
    let mut y = Vec::with_capacity(schema.output_dim());
    for &q in rots {
        let qn = q.normalize();
        y.extend_from_slice(&axes(qn));
    }
    debug_assert!(x.iter().all(|v| v.is_finite()));
    debug_assert!(y.iter().all(|v| v.is_finite()));
    Sample {
        x,
        y,
        target_rots: rots.iter().map(|q| q.normalize()).collect(),
        species: "unspecified",
        regime: "unspecified",
    }
}

fn pack_tagged_sample(
    schema: &RigSchema,
    root: (Vec3, Quat),
    tips: &[Vec3],
    rots: &[Quat],
    species: &'static str,
    regime: &'static str,
) -> Sample {
    let mut s = pack_sample(schema, root, tips, rots);
    s.species = species;
    s.regime = regime;
    s
}

fn tag_new_samples(samples: &mut [Sample], start: usize, species: &'static str, regime: &'static str) {
    for s in &mut samples[start..] {
        s.species = species;
        s.regime = regime;
    }
}

fn compute_and_verify_species_stats(
    bus_name: &str,
    schema: &RigSchema,
    expected_species: &[&'static str],
    samples: &[Sample],
) -> Result<Vec<SpeciesStats>, String> {
    if !schema.is_valid() {
        return Err(format!("{bus_name}: invalid schema"));
    }
    let mut stats = Vec::with_capacity(expected_species.len());
    for &sp in expected_species {
        let mut count = 0usize;
        let mut all_finite = true;
        let mut max_tip_abs = 0.0f32;
        let mut max_delta_deg = 0.0f32;
        let mut regime: &'static str = "unknown";
        let mut first_rots: Option<&[Quat]> = None;

        for s in samples.iter().filter(|s| s.species == sp) {
            if count == 0 {
                regime = s.regime;
                first_rots = Some(&s.target_rots);
            }
            count += 1;
            if !s.x.iter().all(|v| v.is_finite())
                || !s.y.iter().all(|v| v.is_finite())
                || !s.target_rots.iter().all(|q| q.is_finite())
            {
                all_finite = false;
            }
            // Tip offsets live in x[7..] (root pos 3 + root quat 4 + 3*tip_count).
            for &v in s.x.iter().skip(7) {
                if v.is_finite() {
                    max_tip_abs = max_tip_abs.max(v.abs());
                } else {
                    max_tip_abs = f32::INFINITY;
                }
            }
            if let Some(ref0) = first_rots {
                for (a, b) in ref0.iter().zip(&s.target_rots) {
                    max_delta_deg = max_delta_deg.max(geodesic_deg(*a, *b));
                }
            }
        }
        if count == 0 {
            return Err(format!("{bus_name}: species {sp} produced 0 samples"));
        }
        if !all_finite {
            return Err(format!("{bus_name}: species {sp} contains non-finite values"));
        }
        if max_delta_deg < 1.0 {
            return Err(format!(
                "{bus_name}: species {sp} has flat/static pose delta {max_delta_deg:.3}° (< 1.0°)"
            ));
        }
        if !max_tip_abs.is_finite() || max_tip_abs > 50.0 {
            return Err(format!(
                "{bus_name}: species {sp} tip bound exceeded ({max_tip_abs:.2})"
            ));
        }
        stats.push(SpeciesStats {
            name: sp,
            regime,
            samples: count,
            max_joint_delta_deg: max_delta_deg,
            max_tip_abs,
            all_finite,
        });
    }
    Ok(stats)
}

/// Pure-Rust deterministic Xavier + shuffled mini-batch Adam trainer with
/// warmup, cosine decay, light weight decay, and gradient clipping.
fn train_rig_instinct(
    schema: RigSchema,
    samples: &[Sample],
    hidden: usize,
    epochs: usize,
    lr: f32,
    seed: u64,
    sources: &str,
) -> (RigInstinct, usize, usize, f32, f32, f32, f32, f64) {
    assert!(schema.is_valid(), "invalid schema for {}", schema.namespace);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let sizes = vec![in_dim, hidden, hidden, out_dim];

    // Deterministic 80/20 split (every 5th sample goes to holdout across all species/regimes).
    let mut train_idx = Vec::with_capacity(samples.len());
    let mut hold_idx = Vec::with_capacity(samples.len() / 4 + 1);
    for i in 0..samples.len() {
        if i % 5 == 4 {
            hold_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }

    // Input mean/inv-std computed ONLY from training split (zero holdout leakage).
    let mut mean = vec![0.0f32; in_dim];
    for &i in &train_idx {
        for j in 0..in_dim {
            mean[j] += samples[i].x[j];
        }
    }
    let inv_n = 1.0 / train_idx.len().max(1) as f32;
    for m in &mut mean {
        *m *= inv_n;
    }
    let mut var = vec![0.0f32; in_dim];
    for &i in &train_idx {
        for j in 0..in_dim {
            let d = samples[i].x[j] - mean[j];
            var[j] += d * d;
        }
    }
    let scale: Vec<f32> = var
        .iter()
        .map(|&v| {
            let std = (v * inv_n).sqrt();
            if std > 1e-4 { 1.0 / std } else { 1.0 }
        })
        .collect();

    // Pre-normalize training inputs indexed directly by sample index.
    let x_norm: Vec<Vec<f32>> = samples
        .iter()
        .map(|s| {
            (0..in_dim)
                .map(|j| (s.x[j] - mean[j]) * scale[j])
                .collect()
        })
        .collect();

    // Xavier uniform initialization with strictly bus-local seed.
    let mut rng = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(sizes.len() - 1);
    for win in sizes.windows(2) {
        let (fan_in, fan_out) = (win[0], win[1]);
        let limit = (6.0f32 / (fan_in + fan_out) as f32).sqrt();
        let w: Vec<f32> = (0..fan_in * fan_out)
            .map(|_| rng.next_signed() * limit)
            .collect();
        let b = vec![0.0f32; fan_out];
        layers.push((w, b));
    }

    // Adam moment buffers.
    let mut mw: Vec<Vec<f32>> = layers.iter().map(|(w, _)| vec![0.0; w.len()]).collect();
    let mut vw: Vec<Vec<f32>> = layers.iter().map(|(w, _)| vec![0.0; w.len()]).collect();
    let mut mb: Vec<Vec<f32>> = layers.iter().map(|(_, b)| vec![0.0; b.len()]).collect();
    let mut vb: Vec<Vec<f32>> = layers.iter().map(|(_, b)| vec![0.0; b.len()]).collect();
    let mut gw: Vec<Vec<f32>> = layers.iter().map(|(w, _)| vec![0.0; w.len()]).collect();
    let mut gb: Vec<Vec<f32>> = layers.iter().map(|(_, b)| vec![0.0; b.len()]).collect();

    let n_layers = layers.len();
    let mut acts: Vec<Vec<f32>> = sizes.iter().map(|&s| vec![0.0; s]).collect();
    let mut slopes: Vec<Vec<f32>> = sizes[1..n_layers].iter().map(|&s| vec![0.0; s]).collect();
    let mut deltas: Vec<Vec<f32>> = sizes[1..].iter().map(|&s| vec![0.0; s]).collect();
    let mut order: Vec<usize> = train_idx.clone();

    let t0 = Instant::now();
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let warmup_epochs = 12usize;
    let mut step: i32 = 0;

    for epoch in 1..=epochs {
        rng.shuffle(&mut order);

        // Linear warmup then cosine LR decay to 2% of peak LR.
        let step_lr = if epoch <= warmup_epochs {
            lr * (epoch as f32 / warmup_epochs as f32)
        } else {
            let progress =
                (epoch - warmup_epochs) as f32 / (epochs.saturating_sub(warmup_epochs)).max(1) as f32;
            lr * (0.02 + 0.98 * 0.5 * (1.0 + (PI * progress).cos()))
        };

        for batch in order.chunks(BATCH_SIZE) {
            step += 1;
            let inv_norm = 1.0 / (batch.len().max(1) * out_dim) as f32;
            for l in 0..n_layers {
                gw[l].fill(0.0);
                gb[l].fill(0.0);
            }

            for &sample_i in batch {
                acts[0].copy_from_slice(&x_norm[sample_i]);
                for l in 0..n_layers {
                    let (w, b) = &layers[l];
                    let prev_len = sizes[l];
                    let cur_len = sizes[l + 1];
                    let (left, right) = acts.split_at_mut(l + 1);
                    let prev = &left[l];
                    let cur = &mut right[0];
                    let is_last = l + 1 == n_layers;
                    for o in 0..cur_len {
                        let row = &w[o * prev_len..(o + 1) * prev_len];
                        let mut sum = b[o];
                        for k in 0..prev_len {
                            sum += row[k] * prev[k];
                        }
                        if is_last {
                            cur[o] = sum;
                        } else {
                            let (y, dy) = bend(sum);
                            cur[o] = y;
                            slopes[l][o] = dy;
                        }
                    }
                }

                // MSE loss gradient at output layer.
                let target = &samples[sample_i].y;
                let last_out = &acts[n_layers];
                for o in 0..out_dim {
                    deltas[n_layers - 1][o] = 2.0 * (last_out[o] - target[o]) * inv_norm;
                }

                // Backprop.
                for l in (0..n_layers).rev() {
                    let prev_len = sizes[l];
                    let cur_len = sizes[l + 1];
                    let prev_act = &acts[l];
                    for o in 0..cur_len {
                        let d = deltas[l][o];
                        gb[l][o] += d;
                        let g_row = &mut gw[l][o * prev_len..(o + 1) * prev_len];
                        for k in 0..prev_len {
                            g_row[k] += d * prev_act[k];
                        }
                    }
                    if l > 0 {
                        let w = &layers[l].0;
                        let (left_d, right_d) = deltas.split_at_mut(l);
                        let prev_d = &mut left_d[l - 1];
                        let cur_d = &right_d[0];
                        prev_d.fill(0.0);
                        for o in 0..cur_len {
                            let d = cur_d[o];
                            let row = &w[o * prev_len..(o + 1) * prev_len];
                            for k in 0..prev_len {
                                prev_d[k] += row[k] * d;
                            }
                        }
                        for k in 0..prev_len {
                            prev_d[k] *= slopes[l - 1][k];
                        }
                    }
                }
            }

            // Global gradient norm clipping for stability.
            let mut g_sq = 0.0f64;
            for l in 0..n_layers {
                for &g in &gw[l] {
                    g_sq += f64::from(g * g);
                }
                for &g in &gb[l] {
                    g_sq += f64::from(g * g);
                }
            }
            let g_norm = g_sq.sqrt() as f32;
            let clip_scale = if g_norm > GRAD_CLIP {
                GRAD_CLIP / g_norm
            } else {
                1.0
            };

            let b1_corr = 1.0 - beta1.powi(step);
            let b2_corr = 1.0 - beta2.powi(step);
            for l in 0..n_layers {
                let (w, b) = &mut layers[l];
                for idx in 0..w.len() {
                    let g = gw[l][idx] * clip_scale + WEIGHT_DECAY * w[idx];
                    mw[l][idx] = beta1 * mw[l][idx] + (1.0 - beta1) * g;
                    vw[l][idx] = beta2 * vw[l][idx] + (1.0 - beta2) * g * g;
                    let m_hat = mw[l][idx] / b1_corr;
                    let v_hat = vw[l][idx] / b2_corr;
                    w[idx] -= step_lr * m_hat / (v_hat.sqrt() + eps);
                }
                for idx in 0..b.len() {
                    let g = gb[l][idx] * clip_scale;
                    mb[l][idx] = beta1 * mb[l][idx] + (1.0 - beta1) * g;
                    vb[l][idx] = beta2 * vb[l][idx] + (1.0 - beta2) * g * g;
                    let m_hat = mb[l][idx] / b1_corr;
                    let v_hat = vb[l][idx] / b2_corr;
                    b[idx] -= step_lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let net = RigInstinct {
        schema,
        mean,
        scale,
        sizes,
        layers,
        sources: sources.to_string(),
    };

    let eval_metrics = |indices: &[usize]| -> (f32, f32, f32) {
        let mut sq = 0.0f64;
        let mut count = 0usize;
        let mut degs = Vec::with_capacity(indices.len() * 6);
        for &i in indices {
            let s = &samples[i];
            let pred = net.answer(&s.x);
            for (p, t) in pred.iter().zip(&s.y) {
                let d = f64::from(*p - *t);
                sq += d * d;
                count += 1;
            }
            for (ch_idx, target_q) in s.target_rots.iter().enumerate() {
                let off = ch_idx * 6;
                let pred_q = turn(&pred[off..off + 6]);
                degs.push(geodesic_deg(pred_q, *target_q));
            }
        }
        let rms = (sq / count.max(1) as f64).sqrt() as f32;
        let mean_deg = if degs.is_empty() {
            0.0
        } else {
            degs.iter().copied().map(f64::from).sum::<f64>() as f32 / degs.len() as f32
        };
        degs.sort_by(f32::total_cmp);
        let p95_idx = ((degs.len().saturating_sub(1)) as f32 * 0.95).round() as usize;
        let p95_deg = degs.get(p95_idx).copied().unwrap_or(0.0);
        (rms, mean_deg, p95_deg)
    };

    let (train_rms, _, _) = eval_metrics(&train_idx);
    let (holdout_rms, holdout_mean_deg, holdout_p95_deg) = eval_metrics(&hold_idx);
    (
        net,
        train_idx.len(),
        hold_idx.len(),
        train_rms,
        holdout_rms,
        holdout_mean_deg,
        holdout_p95_deg,
        train_ms,
    )
}

/// Bus 1: `/rig/custom/marine` — `animal::water` (8 species) + `animal::fins` (5 species).
///
/// Captures true species-differentiated locomotion:
/// - Carangiform / thunniform / anguilliform lateral travelling waves
///   (`WHITE_SHARK`, `TUNA`, `TROUT`, `EEL`, `ANGLERFISH`) vs dorsoventral
///   fluke strokes (`BOTTLENOSE`, `ORCA`, `BLUE_WHALE`).
/// - Lateral head-recoil damping (`snout` counter-stabilized along heading).
/// - Pectoral pitch/roll banking during sharp turns & darting.
/// - Deep breathing/resting (`water::Beat::flesh` jaw/gills/tail-fin slack for `ANGLERFISH`).
/// - Diving, surfacing, and breach arcs (launch → crest roll → re-entry dive).
/// - Mobuliform wing waves (`MANTA`, `BAT_RAY`), rajiform rim waves (`STINGRAY`),
///   and chelonid/otariid figure-8 oar strokes (`GREEN_TURTLE`, `SEA_LION`).
fn build_marine_dataset() -> (RigSchema, Vec<Sample>, Vec<&'static str>, Vec<&'static str>) {
    let schema = make_schema(
        RigClass::Custom("marine".into()),
        "Root",
        2.0,
        &["TipSnout", "TipMid", "TipTail", "TipLeft", "TipRight"],
        &[
            ("Spine1", "Root"),
            ("Spine2", "Spine1"),
            ("Spine3", "Spine2"),
            ("Tail", "Spine3"),
            ("Fin.L", "Root"),
            ("Fin.R", "Root"),
        ],
    );
    let regimes = vec![
        "rest_breathe",
        "slow",
        "cruise",
        "fast",
        "dart_bank_left",
        "dart_bank_right",
        "turn_left",
        "turn_right",
        "dive",
        "surface",
        "breach_arc",
        "sprint",
        "glide",
    ];
    let mut species_names = Vec::new();
    let mut samples = Vec::new();

    // 16 real swimmers from `animal::water` covering dorsoventral flukes,
    // carangiform/thunniform/subcarangiform cruising, anguilliform undulation, and soft breathing.
    let swimmers: [(&str, &water::Way, f32, &str); 16] = [
        ("bottlenose_dolphin", &water::BOTTLENOSE, 2.5, "dorsoventral_fluke"),
        ("orca", &water::ORCA, 6.2, "dorsoventral_fluke"),
        ("blue_whale", &water::BLUE_WHALE, 22.0, "dorsoventral_fluke"),
        ("humpback", &water::HUMPBACK, 14.0, "dorsoventral_fluke"),
        ("sperm_whale", &water::SPERM_WHALE, 15.0, "dorsoventral_fluke"),
        ("manatee", &water::MANATEE, 3.3, "dorsoventral_fluke"),
        ("white_shark", &water::WHITE_SHARK, 4.2, "carangiform"),
        ("whale_shark", &water::WHALE_SHARK, 9.5, "subcarangiform"),
        ("reef_shark", &water::REEF_SHARK, 1.8, "carangiform"),
        ("leopard_shark", &water::LEOPARD_SHARK, 1.4, "anguilliform"),
        ("tuna", &water::TUNA, 1.4, "thunniform"),
        ("marlin", &water::MARLIN, 3.2, "thunniform"),
        ("trout", &water::TROUT, 0.45, "subcarangiform"),
        ("salmon", &water::SALMON, 0.78, "subcarangiform"),
        ("eel", &water::EEL, 0.9, "anguilliform"),
        ("anglerfish", &water::ANGLERFISH, 0.35, "rest_breathe"),
    ];

    // (want_bl_s, yaw_rad_s, tilt_rad_s, hurry, steps, is_breach, is_rest)
    let water_cases: [(f32, f32, f32, bool, usize, bool, bool); 13] = [
        (0.06, 0.04, 0.0, false, 24, false, true),    // rest_breathe
        (0.42, 0.0, 0.0, false, 18, false, false),    // slow
        (1.00, 0.0, 0.0, false, 24, false, false),    // cruise
        (1.65, 0.0, 0.0, false, 24, false, false),    // fast
        (1.95, 1.25, 0.06, true, 24, false, false),   // dart_bank_left
        (1.95, -1.25, 0.06, true, 24, false, false),  // dart_bank_right
        (1.00, 0.72, 0.0, false, 24, false, false),   // turn_left
        (1.00, -0.72, 0.0, false, 24, false, false),  // turn_right
        (1.15, 0.0, -0.62, false, 24, false, false),  // dive
        (1.25, 0.0, 0.58, false, 24, false, false),   // surface
        (2.35, 0.12, 0.0, true, 24, true, false),     // breach_arc (launch -> crest -> re-entry)
        (2.55, 0.05, 0.04, true, 24, false, false),   // sprint
        (0.10, -0.08, -0.10, false, 24, false, false), // glide
    ];

    for (name, way, long, swim_regime) in swimmers {
        species_names.push(name);
        let sp_start = samples.len();
        let rest_pts: Vec<Vec3> = MARINE_JOINTS
            .iter()
            .map(|&x| Vec3::Z * (MARINE_JOINTS[0] - x) * long)
            .collect();
        let mut beat = water::Beat::new(0.17);
        let mut speed = 0.8 * long;
        let dt = 0.05;

        for &(want_bl, yaw, tilt, hurry, steps, is_breach, is_rest) in &water_cases {
            let want = want_bl * long;
            let stride_step = ((steps - 3) / 6).max(1);
            let mut taken = 0usize;
            for step_i in 0..steps {
                let u_frac = step_i as f32 / (steps.saturating_sub(1)).max(1) as f32;
                let (eff_tilt, eff_bank, eff_yaw) = if is_breach {
                    // Realistic breach arc: steep climb -> apex roll twist -> nose-down re-entry.
                    let pitch = 0.92 * (PI * (u_frac - 0.5)).sin();
                    let roll = (0.65 * way.bank.max(0.28)) * (PI * u_frac).sin();
                    (pitch, roll, yaw * (0.5 + u_frac))
                } else {
                    let bank = -(way.bank * 0.85 * yaw.clamp(-1.5, 1.5));
                    (tilt, bank, yaw)
                };

                speed = beat.step(way, long, dt, speed, want, hurry);
                beat.bend(way, long, dt, speed, eff_yaw, eff_tilt);

                if step_i >= 3 && (step_i - 3) % stride_step == 0 && taken < 6 {
                    taken += 1;
                    let breath_pulse = if is_rest {
                        beat.flesh(way)
                            .map(|f| f.gills * 0.08 + f.throat * 0.05)
                            .unwrap_or_else(|| 0.03 * (u_frac * TAU).sin())
                    } else {
                        0.0
                    };
                    let frame = (Quat::from_rotation_x(-eff_tilt * 0.55)
                        * Quat::from_rotation_y(eff_yaw * 0.14)
                        * Quat::from_rotation_z(eff_bank))
                    .normalize();

                    let chain = beat.spine(way, long, speed, &MARINE_JOINTS, &rest_pts, frame, Vec3::ZERO);
                    let root = chain[0];

                    // Pectoral pitch/roll banking coupled to turn rate and resting breath.
                    let bank_trim_l = Quat::from_rotation_x(eff_bank * 0.45 + breath_pulse)
                        * Quat::from_rotation_z(-eff_tilt * 0.25 + eff_bank * 0.30);
                    let bank_trim_r = Quat::from_rotation_x(-eff_bank * 0.45 + breath_pulse)
                        * Quat::from_rotation_z(eff_tilt * 0.25 + eff_bank * 0.30);
                    let fin_l = (bank_trim_l * beat.fin_of_breast(way, 1.0)).normalize();
                    let fin_r = (bank_trim_r * beat.fin_of_breast(way, -1.0)).normalize();

                    let rel_rots = [
                        relative_rot(chain[0].0, chain[1].0),
                        relative_rot(chain[1].0, chain[2].0),
                        relative_rot(chain[2].0, chain[3].0),
                        relative_rot(chain[3].0, chain[4].0),
                        fin_l,
                        fin_r,
                    ];

                    let inv_norm = 2.0 / long;
                    // Lateral head recoil damping: snout tracks intended heading with reduced
                    // counter-yaw oscillation relative to tail sweep.
                    let damped_head_rot = frame.slerp(root.0, 0.32);
                    let snout = (root.1
                        + damped_head_rot * Vec3::Z * MARINE_JOINTS[0] * long)
                        * inv_norm;
                    let mid = chain[2].1 * inv_norm;
                    let tail = chain[4].1 * inv_norm;
                    let tip_l = (root.1 + (root.0 * fin_l) * Vec3::X * 0.26 * long) * inv_norm;
                    let tip_r = (root.1 + (root.0 * fin_r) * (-Vec3::X) * 0.26 * long) * inv_norm;
                    samples.push(pack_tagged_sample(
                        &schema,
                        (root.1 * inv_norm, root.0),
                        &[snout, mid, tail, tip_l, tip_r],
                        &rel_rots,
                        name,
                        swim_regime,
                    ));
                }
            }
        }
        tag_new_samples(&mut samples, sp_start, name, swim_regime);
    }

    // Mobuliform wing-swimmers from `animal::fins` (`MANTA`, `BAT_RAY`).
    for (name, way) in [("manta_ray", &fins::MANTA), ("bat_ray", &fins::BAT_RAY)] {
        species_names.push(name);
        let sp_start = samples.len();
        let mut ride = fins::Ride::default();
        let fold_pos = [0.15, 0.27, 0.38];
        for c in 0..72 {
            let regime = c % 9;
            let phase = ((c / 9) as f32 * 0.125).fract();
            let (u, full, bank, pitch) = match regime {
                0 => (0.20, 0.14, 0.0, 0.03 * (phase * TAU).sin()), // rest_breathe
                1 => (0.55, 1.0, 0.0, 0.0),                         // slow/cruise
                2 => (1.25, 1.0, 0.0, 0.0),                         // fast
                3 => (1.55, 1.0, 0.32, 0.04),                       // dart_bank_left
                4 => (1.55, 1.0, -0.32, 0.04),                      // dart_bank_right
                5 => (0.95, 0.9, 0.0, -0.48),                       // dive
                6 => (1.05, 1.0, 0.0, 0.45),                        // surface
                7 => (1.35, 1.0, 0.18, 0.55 * (phase * PI).cos()),  // breach_arc
                _ => (0.40, 0.12, 0.0, -0.06),                      // glide
            };
            let rate = way.rate(u);
            let (high, _) = way.high(phase);
            let push = way.push(phase);
            ride.step(0.06, push * full, way.usual(), high * full, rate);
            let folds = way.folds(fold_pos, phase, full);
            let root_q = (Quat::from_rotation_x(pitch + ride.nod() * 0.25)
                * Quat::from_rotation_z(bank))
            .normalize();
            let wing_l = (Quat::from_rotation_z(folds[0][0] + folds[1][0] * 0.6)
                * Quat::from_rotation_x(folds[0][1] + bank * 0.25))
            .normalize();
            let wing_r = (Quat::from_rotation_z(-(folds[0][0] + folds[1][0] * 0.6))
                * Quat::from_rotation_x(folds[0][1] - bank * 0.25))
            .normalize();
            let rel_rots = [
                Quat::from_rotation_x(ride.nod() * 0.32),
                Quat::from_rotation_x(ride.up() * 0.12),
                Quat::from_rotation_y(bank * 0.42),
                Quat::from_rotation_z(folds[2][0] * 0.48),
                wing_l,
                wing_r,
            ];
            let snout = Vec3::new(0.0, ride.up() * 0.06, 1.0);
            let mid = Vec3::new(0.0, ride.up() * 0.04, 0.0);
            let tail = Vec3::new(bank * 0.3, -ride.up() * 0.06, -1.2);
            let tip_l = (root_q * wing_l) * vec3(1.12, 0.0, -0.1);
            let tip_r = (root_q * wing_r) * vec3(-1.12, 0.0, -0.1);
            samples.push(pack_sample(
                &schema,
                (Vec3::ZERO, root_q),
                &[snout, mid, tail, tip_l, tip_r],
                &rel_rots,
            ));
        }
        tag_new_samples(&mut samples, sp_start, name, "mobuliform");
    }

    // Rajiform rim-wave swimmer (`STINGRAY`).
    species_names.push("stingray");
    {
        let sp_start = samples.len();
        let mut ride = fins::Ride::default();
        for c in 0..72 {
            let regime = c % 9;
            let phase = ((c / 9) as f32 * 0.125).fract();
            let (u, turn_amt, pitch, amp_scale) = match regime {
                0 => (0.12, 0.0, 0.0, 0.25),   // rest_breathe
                1 => (0.35, 0.0, 0.0, 1.0),    // slow
                2 => (0.85, 0.0, 0.0, 1.0),    // cruise
                3 => (1.25, 0.30, 0.0, 1.15),  // dart_bank_left
                4 => (1.25, -0.30, 0.0, 1.15), // dart_bank_right
                5 => (0.75, 0.0, -0.40, 1.0),  // dive
                6 => (0.80, 0.0, 0.38, 1.0),   // surface
                7 => (0.65, 0.20, 0.0, 0.9),   // turn
                _ => (0.28, -0.05, -0.05, 0.4), // glide
            };
            let rate = fins::STINGRAY.rate(u);
            let w0 = fins::STINGRAY.high(0.20, phase, u) * amp_scale;
            let w1 = fins::STINGRAY.high(0.45, phase, u) * amp_scale;
            let w2 = fins::STINGRAY.high(0.70, phase, u) * amp_scale;
            let w3 = fins::STINGRAY.high(0.92, phase, u) * amp_scale;
            ride.step(0.06, 0.5 + 0.4 * w2.abs(), 0.5, w1, rate);
            let root_q = (Quat::from_rotation_x(pitch + ride.nod() * 0.12)
                * Quat::from_rotation_z(turn_amt * 0.55))
            .normalize();
            let rim_l = (Quat::from_rotation_z(w1 * 3.0) * Quat::from_rotation_x((w2 - w0) * 2.5)).normalize();
            let rim_r = (Quat::from_rotation_z(-w1 * 3.0) * Quat::from_rotation_x((w2 - w0) * 2.5)).normalize();
            let rel_rots = [
                Quat::from_rotation_x((w1 - w0) * 1.4),
                Quat::from_rotation_x((w2 - w1) * 1.6),
                Quat::from_rotation_y(turn_amt),
                Quat::from_rotation_x((w3 - w2) * 1.8),
                rim_l,
                rim_r,
            ];
            let snout = Vec3::new(0.0, w0, 0.9);
            let mid = Vec3::new(0.0, w1, 0.0);
            let tail = Vec3::new(turn_amt * 0.4, w3, -1.3);
            let tip_l = (root_q * rim_l) * vec3(0.85, w2 * 2.0, -0.05);
            let tip_r = (root_q * rim_r) * vec3(-0.85, w2 * 2.0, -0.05);
            samples.push(pack_sample(
                &schema,
                (Vec3::ZERO, root_q),
                &[snout, mid, tail, tip_l, tip_r],
                &rel_rots,
            ));
        }
        tag_new_samples(&mut samples, sp_start, "stingray", "rajiform");
    }

    // Chelonid & otariid figure-8 oar swimmers (`GREEN_TURTLE`, `SEA_LION`).
    for (name, way) in [("green_turtle", &fins::GREEN_TURTLE), ("sea_lion", &fins::SEA_LION)] {
        species_names.push(name);
        let sp_start = samples.len();
        let mut ride = fins::Ride::default();
        for c in 0..72 {
            let regime = c % 9;
            let phase = ((c / 9) as f32 * 0.125).fract();
            let (u, bank, pitch, amp) = match regime {
                0 => (0.20, 0.0, 0.05, 0.25),   // rest_breathe
                1 => (0.65, 0.0, 0.0, 1.0),     // slow
                2 => (1.40, 0.0, 0.0, 1.0),     // cruise
                3 => (2.05, 0.30, 0.05, 1.0),   // dart_bank_left
                4 => (2.05, -0.30, 0.05, 1.0),  // dart_bank_right
                5 => (1.15, 0.0, -0.52, 1.0),   // dive
                6 => (1.25, 0.0, 0.50, 1.0),    // surface
                7 => (1.85, 0.22, 0.42 * (phase * PI).cos(), 1.0), // breach_arc / porpoise
                _ => (0.50, 0.0, -0.08, 0.20),  // glide
            };
            let rate = way.rate(u);
            let oar = way.at(phase) * amp;
            let push = way.push(phase) * amp;
            ride.step(0.07, push, way.usual(u), oar.x, rate);
            let root_q = (Quat::from_rotation_x(pitch + ride.nod() * 0.22)
                * Quat::from_rotation_z(bank))
            .normalize();
            let fin_l = (Quat::from_rotation_z(oar.x)
                * Quat::from_rotation_y(-oar.y)
                * Quat::from_rotation_x(-oar.z + bank * 0.25))
            .normalize();
            let fin_r = (Quat::from_rotation_z(-oar.x)
                * Quat::from_rotation_y(oar.y)
                * Quat::from_rotation_x(-oar.z - bank * 0.25))
            .normalize();
            let rel_rots = [
                Quat::from_rotation_x(ride.nod() * 0.2),
                Quat::from_rotation_x(ride.up() * 0.1),
                Quat::from_rotation_y(bank * 0.32),
                Quat::from_rotation_y(-bank * 0.26),
                fin_l,
                fin_r,
            ];
            let snout = Vec3::new(0.0, ride.up() * 0.05, 0.9);
            let mid = Vec3::new(0.0, ride.up() * 0.04, 0.0);
            let tail = Vec3::new(bank * 0.2, -ride.up() * 0.04, -0.8);
            let tip_l = (root_q * fin_l) * vec3(0.75, 0.0, 0.1);
            let tip_r = (root_q * fin_r) * vec3(-0.75, 0.0, 0.1);
            samples.push(pack_sample(
                &schema,
                (Vec3::ZERO, root_q),
                &[snout, mid, tail, tip_l, tip_r],
                &rel_rots,
            ));
        }
        tag_new_samples(&mut samples, sp_start, name, "oar_figure8");
    }

    (schema, samples, species_names, regimes)
}

/// Bus 2: `/rig/avian` — `animal::air` (7 species) + `animal::wind`.
///
/// Captures film-traced asymmetric downstroke (extended wing + tip figure-8) vs
/// folded-wrist upstroke recovery, pitch-coupled tail-fan flare, head-stabilized
/// gaze lock (<= 25% of trunk pitch/roll), soaring, dive stoop, gust buffeting,
/// flare-to-perch deceleration, and upright resting perch breathing.
fn build_avian_dataset() -> (RigSchema, Vec<Sample>, Vec<&'static str>, Vec<&'static str>) {
    let schema = make_schema(
        RigClass::Avian,
        "Trunk",
        1.5,
        &["WingTip.L", "WingTip.R", "Elbow.L", "Elbow.R", "Head"],
        &[
            ("UpperArm.L", "Trunk"),
            ("Forearm.L", "UpperArm.L"),
            ("Hand.L", "Forearm.L"),
            ("UpperArm.R", "Trunk"),
            ("Forearm.R", "UpperArm.R"),
            ("Hand.R", "Forearm.R"),
        ],
    );
    let regimes = vec![
        "flap",
        "glide",
        "soar_thermal",
        "climb",
        "dive_stoop",
        "turn_bank",
        "gust_sea",
        "gust_grass",
        "flare_to_perch",
        "perch_breathe",
    ];
    let mut species_names = Vec::new();
    let mut samples = Vec::new();

    let birds: [(&str, &air::Way, f32); 7] = [
        ("brown_pelican", &air::PELICAN, 2.26),
        ("western_gull", &air::WESTERN_GULL, 1.36),
        ("golden_eagle", &air::EAGLE, 2.16),
        ("american_crow", &air::CROW, 0.92),
        ("andean_condor", &air::CONDOR, 3.00),
        ("barn_owl", &air::OWL, 0.96),
        ("common_tern", &air::TERN, 0.80),
    ];

    let sea_wind = wind::Wind {
        blows: vec3(4.5, 0.0, 6.0),
        rough: wind::SEA,
        ground: 0.0,
        time: 0.0,
    };
    let grass_wind = wind::Wind {
        blows: vec3(-6.0, 0.0, 5.5),
        rough: wind::GRASS,
        ground: 0.0,
        time: 1.5,
    };

    for (b_idx, (name, way, span)) in birds.iter().enumerate() {
        species_names.push(*name);
        let sp_start = samples.len();
        let half = 0.5 * span;
        let wing = air::Wing {
            bones: [0.30 * half, 0.32 * half, 0.38 * half],
        };
        let mut buffet = wind::Buffet::default();
        let dt = 0.04;

        for regime in 0..10usize {
            for k in 0..12usize {
                let s = k * 10 + regime;
                let u = k as f32 / 11.0;
                let phase = (u + b_idx as f32 * 0.07).fract();
                let t = s as f32 * 0.12;
                let inv_norm = 1.5 / half;
                let mirror_x = |v: Vec3| vec3(-v.x, v.y, v.z);

                if regime == 9 {
                    // `perch_breathe`: upright resting posture with wings folded neatly against torso.
                    let breath = (u * TAU).sin();
                    let trunk_q = Quat::from_rotation_x(0.42 + 0.03 * breath)
                        * Quat::from_rotation_z(0.02 * (u * TAU * 0.5).cos());
                    let j_l = [
                        Quat::from_rotation_z(-1.12 - 0.03 * breath)
                            * Quat::from_rotation_y(0.42),
                        Quat::from_rotation_y(-0.88),
                        Quat::from_rotation_y(1.48) * Quat::from_rotation_z(0.18),
                    ];
                    let j_r = [
                        air::mirrored(j_l[0]),
                        air::mirrored(j_l[1]),
                        air::mirrored(j_l[2]),
                    ];
                    let p_shoulder_l = vec3(0.14 * half, 0.0, 0.0);
                    let elbow_l = p_shoulder_l + j_l[0] * vec3(wing.bones[0], 0.0, 0.0);
                    let wrist_l = elbow_l + (j_l[0] * j_l[1]) * vec3(wing.bones[1], 0.0, 0.0);
                    let tip_l = wrist_l + (j_l[0] * j_l[1] * j_l[2]) * vec3(wing.bones[2], 0.0, 0.0);
                    // Subtle gaze turn while perched.
                    let gaze_yaw = 0.25 * (u * TAU).sin();
                    let head = trunk_q
                        * (Quat::from_rotation_y(gaze_yaw)
                            * vec3(0.0, 0.14 * span * way.head, 0.28 * span))
                        * inv_norm;
                    samples.push(pack_sample(
                        &schema,
                        (Vec3::ZERO, trunk_q.normalize()),
                        &[
                            (trunk_q * tip_l) * inv_norm,
                            (trunk_q * mirror_x(tip_l)) * inv_norm,
                            (trunk_q * elbow_l) * inv_norm,
                            (trunk_q * mirror_x(elbow_l)) * inv_norm,
                            head,
                        ],
                        &[j_l[0], j_l[1], j_l[2], j_r[0], j_r[1], j_r[2]],
                    ));
                    continue;
                }

                let (full, strain, climb, bank, active_wind, airspeed, tuck) = match regime {
                    0 => (1.0, 0.30, 0.0, 0.0, wind::CALM, 11.0, 0.0),                       // flap
                    1 => (0.0, 0.00, -0.06, 0.0, wind::CALM, 13.0, 0.0),                      // glide
                    2 => (0.05, 0.05, 0.12, 0.38 * if k % 2 == 0 { 1.0 } else { -1.0 }, wind::CALM, 10.0, 0.0), // soar_thermal
                    3 => (1.0, 0.92, 0.30, 0.0, wind::CALM, 8.2, 0.0),                        // climb
                    4 => (0.08, 0.10, -0.68, 0.0, wind::CALM, 24.0, 0.65),                    // dive_stoop
                    5 => (0.40, 0.28, 0.04, 0.48 * if k < 6 { 1.0 } else { -1.0 }, wind::CALM, 12.0, 0.0), // turn_bank
                    6 => (0.15, 0.20, 0.02, 0.10, sea_wind, 10.5, 0.0),                       // gust_sea
                    7 => (0.85, 0.65, 0.10, -0.18, grass_wind, 9.5, 0.0),                     // gust_grass
                    _ => (1.0 - 0.55 * u, 0.95 * (1.0 - 0.3 * u), 0.22 + 0.38 * u, 0.0, wind::CALM, (9.0 - 6.5 * u).max(1.5), 0.45 * u), // flare_to_perch
                };

                let w_now = wind::Wind {
                    time: active_wind.time + t,
                    ..active_wind
                };
                let pos_l = vec3(-half * 0.6, 12.0 + t * 0.2, t * 2.0);
                let pos_r = vec3(half * 0.6, 12.0 + t * 0.2, t * 2.0);
                let g_l = w_now.gust(pos_l);
                let g_r = w_now.gust(pos_r);
                buffet.step(dt, *span, airspeed, [[g_l.z, g_l.y], [g_r.z, g_r.y]]);

                let limb = way.limb(wing, phase, full, strain);
                let floats = way.floats(t, b_idx as f32 * 0.31);
                let [lift_l, lift_r] = buffet.lifts();
                let nose_g = buffet.nose();
                // Pitch-coupled tail-fan flare damps nose excursions during climb/flare.
                let tail_fan_pitch = if regime == 8 { 0.16 * u } else { 0.04 * climb };
                let trunk_q = (Quat::from_rotation_x(climb + tail_fan_pitch + limb.nod + (1.0 - full) * floats.nod)
                    * Quat::from_rotation_z(bank + buffet.roll() + (1.0 - full) * floats.roll))
                .normalize();

                let extra_l = air::Bend {
                    up: lift_l + (1.0 - full) * floats.arms[0],
                    back: (1.0 - full) * floats.draws * 0.3 + tuck * 0.48,
                    roll: -nose_g,
                }
                .turn(1.0);
                let extra_r = air::Bend {
                    up: lift_r + (1.0 - full) * floats.arms[1],
                    back: (1.0 - full) * floats.draws * 0.3 + tuck * 0.48,
                    roll: -nose_g,
                }
                .turn(-1.0);

                // Wing tuck for dive stoop & late flare-to-perch deceleration.
                let tuck_wrist_l = Quat::from_rotation_y(-tuck * 0.55);
                let tuck_hand_l = Quat::from_rotation_y(tuck * 0.90);
                let j_l = [
                    (extra_l * limb.joints[0]).normalize(),
                    (tuck_wrist_l * limb.joints[1]).normalize(),
                    (tuck_hand_l
                        * Quat::from_rotation_z((1.0 - full) * floats.hands[0] + limb.tip * 0.2)
                        * limb.joints[2])
                        .normalize(),
                ];
                let j_r = [
                    (extra_r * air::mirrored(limb.joints[0])).normalize(),
                    air::mirrored(j_l[1]),
                    (Quat::from_rotation_y(-tuck * 0.90)
                        * Quat::from_rotation_z(-(1.0 - full) * floats.hands[1] - limb.tip * 0.2)
                        * air::mirrored(limb.joints[2]))
                        .normalize(),
                ];

                let places_l = limb.places(wing);
                let trunk_pos = vec3(
                    0.0,
                    limb.rise + buffet.heave() * 0.2 + (1.0 - full) * floats.heave * span,
                    0.0,
                );
                let elbow_l = (trunk_pos + trunk_q * (extra_l * places_l[1])) * inv_norm;
                let tip_l = (trunk_pos + trunk_q * (extra_l * places_l[3])) * inv_norm;
                let elbow_r = (trunk_pos + trunk_q * (extra_r * mirror_x(places_l[1]))) * inv_norm;
                let tip_r = (trunk_pos + trunk_q * (extra_r * mirror_x(places_l[3]))) * inv_norm;
                // Head-stabilized gaze lock: head follows only 22% of trunk pitch/roll (measured on swan/pelican).
                let head_gaze_q = Quat::IDENTITY.slerp(trunk_q, 0.22);
                let head = (trunk_pos + head_gaze_q * vec3(0.0, 0.08 * span * way.head, 0.35 * span))
                    * inv_norm;

                samples.push(pack_sample(
                    &schema,
                    (trunk_pos * inv_norm, trunk_q),
                    &[tip_l, tip_r, elbow_l, elbow_r, head],
                    &[j_l[0], j_l[1], j_l[2], j_r[0], j_r[1], j_r[2]],
                ));
            }
        }
        tag_new_samples(&mut samples, sp_start, *name, "avian_flight");
    }

    (schema, samples, species_names, regimes)
}

/// Bus 3: `/rig/quadruped` — `animal::land` (5 verified constants; no `WOLF` in `land.rs`)
/// + `animal::pounce`, `animal::rest`, `animal::graze`, and `animal::sit`.
///
/// Extra feline detail on `CAT` (and shared quadruped accuracy across `DOG`, `HORSE`, `DEER`, `HIPPO`):
/// - Creeping/prowling low-shoulder scapula roll & even-time footfall (`pounce::EVEN`).
/// - Digitigrade paw roll across stance -> toe-off -> swing.
/// - Lateral spine S-bend + counterbalancing sinusoidal tail whip angular momentum.
/// - Rotary gallop spine extension/flexion (`CAT`, `DOG`) vs diagonal trot/canter (`HORSE`, `DEER`).
/// - Pounce arc (`pounce::Springs::flight`) with forefeet-first landing & soft-landing crouch absorption.
/// - Grazing (`graze::Grazer`), lying/rising (`rest::Rest`), sitting (`sit::Sit`),
///   alert head-turn, and paw-wipe grooming (`sit::Wash`).
fn build_quadruped_dataset() -> (RigSchema, Vec<Sample>, Vec<&'static str>, Vec<&'static str>) {
    let schema = make_schema(
        RigClass::Quadruped,
        "Pelvis",
        1.2,
        &["Foot.FL", "Foot.FR", "Foot.RL", "Foot.RR", "Head"],
        &[
            ("Spine", "Pelvis"),
            ("Neck", "Spine"),
            ("Leg.FL", "Pelvis"),
            ("Leg.FR", "Pelvis"),
            ("Leg.RL", "Pelvis"),
            ("Leg.RR", "Pelvis"),
        ],
    );
    let regimes = vec![
        "walk",
        "trot",
        "canter",
        "gallop",
        "turn",
        "start",
        "stop",
        "crouch_prowl",
        "pounce",
        "graze",
        "rest_lie",
        "sit",
        "head_turn_alert",
        "groom",
    ];
    let mut species_names = Vec::new();
    let mut samples = Vec::new();

    // Exact constants present in `crates/foreplay-motion/src/animal/land.rs` (note: no WOLF).
    let quadrupeds: [(&str, land::Way, f32, f32, &rest::Lies, &sit::Sits, &graze::Grazes, bool); 5] = [
        ("dog", land::DOG, 0.58, 0.85, &rest::PAWS, &sit::DOG, &graze::CATTLE, false),
        ("horse", land::HORSE, 1.26, 1.65, &rest::HORSE, &sit::DOG, &graze::HORSE, false),
        ("big_cat", land::CAT, 0.72, 1.25, &rest::PAWS, &sit::CAT, &graze::CATTLE, true),
        ("deer", land::DEER, 0.92, 1.15, &rest::DEER, &sit::DOG, &graze::CATTLE, false),
        ("hippo", land::HIPPO, 0.95, 2.20, &rest::PIG, &sit::DOG, &graze::CATTLE, false),
    ];

    for (sp_idx, (name, way, hip_h, body_len, lies_way, sit_way, graze_way, is_feline)) in
        quadrupeds.iter().enumerate()
    {
        species_names.push(*name);
        let sp_start = samples.len();
        let froude_scale = (9.81 * hip_h).sqrt();
        let inv_norm = 1.2 / hip_h;
        let springs = pounce::Springs::of(*hip_h);
        let is_rotary = *is_feline || *name == "dog";

        let mut grazer = graze::Grazer::new(101 + sp_idx as u32 * 17);
        let mut resting = rest::Rest::default();
        let mut sitter = sit::Sit::default();
        let mut washer = sit::Wash::default();

        for regime in 0..14usize {
            for k in 0..12usize {
                let u_step = k as f32 / 11.0;
                let phase = (u_step + sp_idx as f32 * 0.05).fract();

                // Default locomotion pose parameters overridden by specialized regimes.
                let (pelvis_pos, pelvis_q, spine_q, neck_q, legs_q, feet_p, head_pos): (
                    Vec3,
                    Quat,
                    Quat,
                    Quat,
                    [Quat; 4],
                    [Vec3; 4],
                    Vec3,
                ) = match regime {
                    // Locomotion regimes: walk, trot, canter, gallop, turn, start, stop
                    0..=6 => {
                        let (u, turn_rate, accel, offsets): (f32, f32, f32, [f32; 4]) = match regime
                        {
                            0 => (0.35, 0.0, 0.0, [0.00, 0.50, 0.75, 0.25]), // walk
                            1 => (0.95, 0.0, 0.0, [0.00, 0.50, 0.50, 0.00]), // trot
                            2 => (1.35, 0.0, 0.3, [0.00, 0.30, 0.30, 0.65]), // canter (3-beat)
                            3 => {
                                if is_rotary {
                                    (1.95, 0.0, 0.6, [0.00, 0.16, 0.66, 0.50]) // rotary gallop
                                } else {
                                    (1.85, 0.0, 0.5, [0.00, 0.18, 0.52, 0.68]) // transverse gallop
                                }
                            }
                            4 => (
                                0.85,
                                if k < 6 { 1.15 } else { -1.15 },
                                0.0,
                                [0.00, 0.50, 0.50, 0.00],
                            ), // turn
                            5 => (0.70, 0.0, 4.4, [0.00, 0.25, 0.50, 0.75]), // start
                            _ => (0.55, 0.0, -4.8, [0.00, 0.45, 0.55, 0.10]), // stop
                        };
                        let stride = way.stride(u) * hip_h;
                        let stands = way.stands(u);
                        let speed_mps = (u * froude_scale).max(0.4);
                        let turn_bend_y = way.bends * (turn_rate * body_len / speed_mps).tanh();
                        // Lateral spine S-bend during walk/trot (extra pronounced in felines).
                        let s_bend_amp = if *is_feline { 0.14 } else { 0.05 };
                        let s_bend_y = s_bend_amp * (phase * TAU).sin() * (1.0 - (u / 2.2).clamp(0.0, 0.7));
                        // Counterbalancing sinusoidal tail-whip angular momentum opposes lateral turn yaw.
                        let tail_whip = if *is_feline || *name == "dog" {
                            0.18 * (phase * TAU + 0.7).sin() + 0.22 * turn_bend_y
                        } else {
                            0.05 * turn_bend_y
                        };
                        let squat_x = way.squats * (accel / 9.81).clamp(-1.0, 1.0);
                        // Rotary gallop lumbar spine flexion/extension (gather vs airborne suspension).
                        let gallop_flex_x = if regime == 3 && is_rotary {
                            0.26 * (phase * TAU).sin()
                        } else if regime == 2 {
                            0.11 * (phase * TAU).sin()
                        } else {
                            0.0
                        };
                        // Low-shoulder scapula roll coupled to forelimb stride phase.
                        let scapula_roll_z = if *is_feline { 0.12 } else { 0.04 }
                            * (phase * TAU).cos();

                        let pq = (Quat::from_rotation_x(squat_x * 0.55 - gallop_flex_x * 0.35)
                            * Quat::from_rotation_y(turn_rate * 0.08 - tail_whip * 0.18)
                            * Quat::from_rotation_z(scapula_roll_z * 0.45))
                        .normalize();
                        let sq = (Quat::from_rotation_y(turn_bend_y + s_bend_y)
                            * Quat::from_rotation_x(squat_x * 0.35 + gallop_flex_x))
                        .normalize();
                        let nq = (Quat::from_rotation_y(turn_bend_y * 0.5 - s_bend_y * 0.6)
                            * Quat::from_rotation_x(-squat_x * 0.40 - gallop_flex_x * 0.45))
                        .normalize();

                        let leg_pose = |off: f32, side_x: f32, fore_z: f32| -> (Quat, Vec3) {
                            let p = (phase + off).fract();
                            let (swing_z, lift_y, paw_roll) = if p < stands {
                                let t = p / stands;
                                // Digitigrade heel-to-toe roll through stance.
                                let roll = (t - 0.5) * if *is_feline { 0.32 } else { 0.16 };
                                (0.5 - t, 0.0, roll)
                            } else {
                                let t = (p - stands) / (1.0 - stands).max(0.05);
                                let roll = (PI * t).sin() * if *is_feline { -0.45 } else { -0.22 };
                                (-0.5 + t, (PI * t).sin() * 0.24 * hip_h, roll)
                            };
                            let z = fore_z + swing_z * stride * 0.5;
                            let pitch = (z - fore_z).atan2(*hip_h) + paw_roll * 0.35;
                            let q = (Quat::from_rotation_x(pitch)
                                * Quat::from_rotation_z(
                                    (turn_bend_y * 0.10 + scapula_roll_z * 0.35) * side_x.signum(),
                                ))
                            .normalize();
                            let foot = vec3(side_x, -hip_h + lift_y, z);
                            (q, foot)
                        };

                        let (q_fl, p_fl) = leg_pose(offsets[0], 0.20 * body_len, 0.45 * body_len);
                        let (q_fr, p_fr) = leg_pose(offsets[1], -0.20 * body_len, 0.45 * body_len);
                        let (q_rl, p_rl) = leg_pose(offsets[2], 0.20 * body_len, -0.45 * body_len);
                        let (q_rr, p_rr) = leg_pose(offsets[3], -0.20 * body_len, -0.45 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, 0.34 * hip_h, 0.85 * body_len);
                        (
                            Vec3::ZERO,
                            pq,
                            sq,
                            nq,
                            [q_fl, q_fr, q_rl, q_rr],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 7: crouch_prowl (`pounce::CREEPS` / `pounce::WAITS` + `EVEN` timing + scapula roll)
                    7 => {
                        let crouch = pounce::CREEPS * 0.8 + pounce::WAITS * 0.2 * (1.0 - (u_step * PI).sin());
                        let drop_y = -crouch * hip_h;
                        let offsets = [0.0, 0.50, 1.0 - pounce::EVEN, 0.50 - pounce::EVEN];
                        let stride = way.stride(0.28) * hip_h * 0.9;
                        let scap_roll = if *is_feline { 0.22 } else { 0.10 } * (phase * TAU).sin();
                        let s_bend = if *is_feline { 0.18 } else { 0.08 } * (phase * TAU).cos();
                        let pq = (Quat::from_rotation_x(-0.08) * Quat::from_rotation_z(scap_roll * 0.5)).normalize();
                        let sq = (Quat::from_rotation_y(s_bend) * Quat::from_rotation_x(0.06)).normalize();
                        let nq = (Quat::from_rotation_y(-s_bend * 0.8) * Quat::from_rotation_x(0.18)).normalize();
                        let low_h = (*hip_h * (1.0 - crouch)).max(0.25 * hip_h);
                        let leg = |off: f32, side_x: f32, fore_z: f32| -> (Quat, Vec3) {
                            let p = (phase + off).fract();
                            let (sz, ly) = if p < 0.65 {
                                (0.5 - p / 0.65, 0.0)
                            } else {
                                let t = (p - 0.65) / 0.35;
                                (-0.5 + t, (PI * t).sin() * 0.14 * hip_h)
                            };
                            let z = fore_z + sz * stride * 0.55;
                            let q = Quat::from_rotation_x((z - fore_z).atan2(low_h))
                                * Quat::from_rotation_z(scap_roll * 0.4 * side_x.signum());
                            (q.normalize(), vec3(side_x, -low_h + ly, z))
                        };
                        let (q_fl, p_fl) = leg(offsets[0], 0.22 * body_len, 0.48 * body_len);
                        let (q_fr, p_fr) = leg(offsets[1], -0.22 * body_len, 0.48 * body_len);
                        let (q_rl, p_rl) = leg(offsets[2], 0.21 * body_len, -0.46 * body_len);
                        let (q_rr, p_rr) = leg(offsets[3], -0.21 * body_len, -0.46 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, 0.06 * hip_h, 0.96 * body_len);
                        (
                            vec3(0.0, drop_y, 0.0),
                            pq,
                            sq,
                            nq,
                            [q_fl, q_fr, q_rl, q_rr],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 8: pounce (`pounce::Springs::flight` + soft-landing crouch absorption)
                    8 => {
                        let far = springs.reach(0.5) * 0.72;
                        let flight = springs.flight(far, 0.0, 0.5);
                        let (pitch, spine_flex, body_y, fore_reach, hind_reach) = if u_step < 0.22 {
                            // Coiled launch crouch -> spring up.
                            let c = 1.0 - u_step / 0.22;
                            (-0.32 * c, -0.28 * c, -0.35 * c * hip_h, 0.15, -0.25)
                        } else if u_step < 0.75 {
                            // Airborne arc driven directly by `flight.at(t)`.
                            let ft = ((u_step - 0.22) / 0.53) * flight.time;
                            let (_, y) = flight.at(ft);
                            let mid = (u_step - 0.22) / 0.53;
                            let p = 0.65 * (0.5 - mid); // nose up at takeoff, down before forefeet land
                            let ext = 0.34 * (mid * PI).sin();
                            (p, ext, y * 0.6, 0.55 + 0.2 * mid, -0.55)
                        } else {
                            // Forefeet-first soft-landing crouch absorption spring.
                            let lt = (u_step - 0.75) / 0.25;
                            let absorb = (PI * lt).sin() * (-1.4 * lt).exp();
                            (-0.40 * absorb, -0.22 * absorb, -0.32 * absorb * hip_h, 0.35, -0.15)
                        };
                        let pq = Quat::from_rotation_x(-pitch);
                        let sq = Quat::from_rotation_x(spine_flex);
                        let nq = Quat::from_rotation_x(pitch * 0.55);
                        let q_fl = Quat::from_rotation_x(fore_reach);
                        let q_fr = Quat::from_rotation_x(fore_reach * 0.96);
                        let q_rl = Quat::from_rotation_x(hind_reach);
                        let q_rr = Quat::from_rotation_x(hind_reach * 0.96);
                        let p_fl = vec3(0.19 * body_len, -0.78 * hip_h, (0.45 + fore_reach * 0.3) * body_len);
                        let p_fr = vec3(-0.19 * body_len, -0.78 * hip_h, (0.45 + fore_reach * 0.3) * body_len);
                        let p_rl = vec3(0.19 * body_len, -0.82 * hip_h, (-0.45 + hind_reach * 0.3) * body_len);
                        let p_rr = vec3(-0.19 * body_len, -0.82 * hip_h, (-0.45 + hind_reach * 0.3) * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, 0.22 * hip_h, 0.90 * body_len);
                        (
                            vec3(0.0, body_y, 0.0),
                            pq,
                            sq,
                            nq,
                            [q_fl, q_fr, q_rl, q_rr],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 9: graze (`graze::Grazer` head sweep & pluck)
                    9 => {
                        grazer.step(0.18, graze_way, true, 0.0);
                        let side = grazer.side();
                        let pluck = grazer.pluck();
                        let pq = Quat::from_rotation_x(-0.08);
                        let sq = Quat::from_rotation_x(-0.22) * Quat::from_rotation_y(side * 0.25);
                        let nq = Quat::from_rotation_x(-0.62 + 0.16 * pluck)
                            * Quat::from_rotation_y(side * 0.85);
                        let p_fl = vec3(0.20 * body_len, -hip_h, 0.44 * body_len);
                        let p_fr = vec3(-0.20 * body_len, -hip_h, 0.48 * body_len);
                        let p_rl = vec3(0.20 * body_len, -hip_h, -0.44 * body_len);
                        let p_rr = vec3(-0.20 * body_len, -hip_h, -0.44 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, -0.10 * hip_h, 0.95 * body_len);
                        (
                            Vec3::ZERO,
                            pq,
                            sq,
                            nq,
                            [
                                Quat::from_rotation_x(0.05),
                                Quat::from_rotation_x(-0.05),
                                Quat::IDENTITY,
                                Quat::IDENTITY,
                            ],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 10: rest_lie (`rest::Rest` species-specific lying/rising order & head throw)
                    10 => {
                        let wants_lie = k < 7;
                        for _ in 0..8 {
                            resting.step(0.08, lies_way, wants_lie, *hip_h, 0.0);
                        }
                        let [front_d, hind_d] = resting.ends;
                        let mean_d = resting.down();
                        let throw = resting.throw(lies_way);
                        let pitch = (front_d - hind_d) * 0.35;
                        let pq = Quat::from_rotation_x(pitch);
                        let sq = Quat::from_rotation_x(-0.10 * mean_d);
                        let nq = Quat::from_rotation_x(-0.35 * throw + 0.15 * mean_d);
                        let drop_y = -0.68 * mean_d * hip_h;
                        let leg_fold_f = 0.95 * front_d;
                        let leg_fold_r = -0.95 * hind_d;
                        let p_fl = vec3(0.24 * body_len, -hip_h * (1.0 - 0.72 * front_d), (0.45 + lies_way.ahead * front_d) * body_len);
                        let p_fr = vec3(-0.24 * body_len, -hip_h * (1.0 - 0.72 * front_d), (0.45 + lies_way.ahead * front_d) * body_len);
                        let p_rl = vec3(0.24 * body_len, -hip_h * (1.0 - 0.72 * hind_d), -0.40 * body_len);
                        let p_rr = vec3(-0.24 * body_len, -hip_h * (1.0 - 0.72 * hind_d), -0.40 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, (0.35 - 0.25 * mean_d) * hip_h, 0.85 * body_len);
                        (
                            vec3(0.0, drop_y, 0.0),
                            pq,
                            sq,
                            nq,
                            [
                                Quat::from_rotation_x(leg_fold_f),
                                Quat::from_rotation_x(leg_fold_f),
                                Quat::from_rotation_x(leg_fold_r),
                                Quat::from_rotation_x(leg_fold_r),
                            ],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 11: sit (`sit::Sit` haunches down, pelvis upright, back rounded)
                    11 => {
                        let target_sit = if k < 9 { 1.0 } else { 0.0 };
                        for _ in 0..5 {
                            sitter.step(0.06, sit_way, target_sit, *hip_h, 0.0);
                        }
                        let sp = sitter.part;
                        let pq = Quat::from_rotation_x(-sit_way.rounds[1] * sp);
                        let sq = Quat::from_rotation_x(sit_way.rounds[0] * sp);
                        let nq = Quat::from_rotation_x(0.20 * sp);
                        let drop_y = -0.34 * sp * hip_h;
                        let p_fl = vec3(0.18 * body_len, -hip_h * (1.0 - 0.12 * sp), (0.45 + sit_way.lets[1] * sp) * body_len);
                        let p_fr = vec3(-0.18 * body_len, -hip_h * (1.0 - 0.12 * sp), (0.45 + sit_way.lets[1] * sp) * body_len);
                        let p_rl = vec3(0.20 * body_len, -hip_h * (1.0 - 0.62 * sp), (-0.45 + (0.45 - sit_way.toes) * sp) * body_len);
                        let p_rr = vec3(-0.20 * body_len, -hip_h * (1.0 - 0.62 * sp), (-0.45 + (0.45 - sit_way.toes) * sp) * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, (0.45 + 0.15 * sp) * hip_h, 0.72 * body_len);
                        (
                            vec3(0.0, drop_y, 0.0),
                            pq,
                            sq,
                            nq,
                            [
                                Quat::from_rotation_x(-0.10 * sp),
                                Quat::from_rotation_x(-0.10 * sp),
                                Quat::from_rotation_x(-0.95 * sp),
                                Quat::from_rotation_x(-0.95 * sp),
                            ],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 12: head_turn_alert (vigilant left/right/up/down head scan + gentle breath)
                    12 => {
                        let yaw = 0.72 * (u_step * TAU).sin();
                        let pitch = 0.28 * (u_step * TAU * 2.0).cos();
                        let breath = 0.02 * (u_step * TAU).sin();
                        let pq = Quat::from_rotation_x(breath);
                        let sq = Quat::from_rotation_y(yaw * 0.28) * Quat::from_rotation_x(pitch * 0.20);
                        let nq = Quat::from_rotation_y(yaw * 0.78) * Quat::from_rotation_x(pitch * 0.80);
                        let p_fl = vec3(0.20 * body_len, -hip_h, 0.45 * body_len);
                        let p_fr = vec3(-0.20 * body_len, -hip_h, 0.45 * body_len);
                        let p_rl = vec3(0.20 * body_len, -hip_h, -0.45 * body_len);
                        let p_rr = vec3(-0.20 * body_len, -hip_h, -0.45 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, 0.42 * hip_h, 0.82 * body_len);
                        (
                            Vec3::ZERO,
                            pq,
                            sq,
                            nq,
                            [Quat::IDENTITY; 4],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                    // 13: groom (`sit::Wash` — lick head nods + forepaw ear/cheek wipe arc)
                    _ => {
                        let quick = (0.62 / hip_h).sqrt();
                        for _ in 0..8 {
                            washer.step(0.05, true, quick);
                        }
                        let wipes = washer.now();
                        let paw_up = washer.up.part;
                        let pq = Quat::from_rotation_x(-sit_way.rounds[1] * 0.85);
                        let sq = Quat::from_rotation_x(sit_way.rounds[0] * 0.75);
                        let nq = Quat::from_rotation_x(0.25 * wipes.nods - 0.12 * wipes.face)
                            * Quat::from_rotation_y(0.22 * wipes.face);
                        let q_fl = Quat::from_rotation_x(-1.15 * paw_up - 0.35 * wipes.face)
                            * Quat::from_rotation_z(-0.28 * wipes.face - 0.18 * wipes.off);
                        let p_fl = vec3(
                            (0.14 - 0.08 * wipes.face + 0.06 * wipes.off) * body_len,
                            -hip_h * (1.0 - 1.15 * paw_up - 0.18 * wipes.face),
                            (0.45 + 0.25 * wipes.along) * body_len,
                        );
                        let p_fr = vec3(-0.18 * body_len, -hip_h * 0.9, 0.46 * body_len);
                        let p_rl = vec3(0.20 * body_len, -hip_h * 0.42, -0.22 * body_len);
                        let p_rr = vec3(-0.20 * body_len, -hip_h * 0.42, -0.22 * body_len);
                        let head = (pq * sq * nq) * vec3(0.0, 0.50 * hip_h, 0.68 * body_len);
                        (
                            vec3(0.0, -0.30 * hip_h, 0.0),
                            pq,
                            sq,
                            nq,
                            [
                                q_fl.normalize(),
                                Quat::from_rotation_x(-0.08),
                                Quat::from_rotation_x(-0.88),
                                Quat::from_rotation_x(-0.88),
                            ],
                            [p_fl, p_fr, p_rl, p_rr],
                            head,
                        )
                    }
                };

                samples.push(pack_sample(
                    &schema,
                    (pelvis_pos * inv_norm, pelvis_q.normalize()),
                    &[
                        feet_p[0] * inv_norm,
                        feet_p[1] * inv_norm,
                        feet_p[2] * inv_norm,
                        feet_p[3] * inv_norm,
                        head_pos * inv_norm,
                    ],
                    &[spine_q, neck_q, legs_q[0], legs_q[1], legs_q[2], legs_q[3]],
                ));
            }
        }
        let q_regime = if *is_feline {
            "feline_rotary"
        } else if is_rotary {
            "rotary_gait"
        } else {
            "diagonal_gait"
        };
        tag_new_samples(&mut samples, sp_start, *name, q_regime);
    }

    (schema, samples, species_names, regimes)
}

/// Bus 4 (strictly isolated): `/rig/custom/cephalopod` — `animal::jets::Squid` + `animal::arms::Octopus`.
///
/// Kept on its own `RigClass::Custom("cephalopod")` bus so pulsed jet propulsion,
/// reversible arms-first / tail-first locomotion, mantle breathing, and soft
/// 8-arm crawling never blur with `/rig/custom/marine`'s carangiform/fluke regimes.
fn build_cephalopod_dataset() -> (RigSchema, Vec<Sample>, Vec<&'static str>, Vec<&'static str>) {
    let schema = make_schema(
        RigClass::Custom("cephalopod".into()),
        "Root",
        1.0,
        &["TipMantle", "TipArmFront", "TipArmBack", "TipLeft", "TipRight"],
        &[
            ("Mantle", "Root"),
            ("Siphon", "Root"),
            ("Fin.L", "Mantle"),
            ("Fin.R", "Mantle"),
            ("ArmSet.L", "Root"),
            ("ArmSet.R", "Root"),
        ],
    );
    let regimes = vec![
        "hover_breathe",
        "fin_cruise_arms_first",
        "jet_tail_first",
        "jet_escape",
        "turn_bank",
        "climb_dive",
        "tentacle_strike",
        "octo_crawl",
        "octo_swim",
        "octo_jet_escape",
        "octo_reach",
    ];
    let mut species_names = Vec::new();
    let mut samples = Vec::new();

    // 4 real squid mantle-length regimes from `animal::jets::Squid`.
    let squids: [(&str, f32, f32); 4] = [
        ("brief_squid", 0.08, 0.13),
        ("market_squid", 0.12, 0.31),
        ("veined_squid", 0.58, 0.57),
        ("humboldt_squid", 0.80, 0.79),
    ];

    for (name, long, own) in squids {
        species_names.push(name);
        let sp_start = samples.len();
        let mut sq = jets::Squid::new(long, Vec3::ZERO, 0.0, own);
        let r = sq.rates();
        let inv_norm = 1.0 / long;
        let dt = 0.05;

        // (vel_dir * speed_frac, face_offset, hurry, trigger_strike, steps)
        let cases: [(Vec3, Option<Vec3>, bool, bool, usize); 7] = [
            (vec3(0.0, 0.0, 0.08 * r.steady), None, false, false, 16),                 // hover_breathe
            (vec3(0.0, 0.0, 0.45 * r.turns_round), Some(vec3(0.0, 0.0, 2.0)), false, false, 16), // fin_cruise_arms_first
            (vec3(0.0, 0.0, -0.85 * r.steady), None, false, false, 16),                // jet_tail_first
            (vec3(0.0, 0.05, -0.95 * r.dash), None, true, false, 16),                  // jet_escape
            (vec3(0.6 * r.steady, 0.0, 0.4 * r.steady), Some(vec3(1.5, 0.0, 1.0)), false, false, 16), // turn_bank
            (vec3(0.0, 0.7 * r.steady, -0.3 * r.steady), None, false, false, 16),      // climb_dive
            (vec3(0.0, 0.0, 0.30 * r.turns_round), Some(vec3(0.0, 0.0, 1.2)), false, true, 16), // tentacle_strike
        ];

        for &(go, face_off, hurry, do_strike, steps) in &cases {
            if do_strike {
                let _ = sq.strike();
            }
            for step_i in 0..steps {
                let face = face_off.map(|o| sq.at + o);
                sq.go(dt, go, face, hurry);
                if step_i >= 2 && step_i % 2 == 0 {
                    let h = sq.held();
                    let root_q = sq.turn.normalize();
                    let mantle_q = (Quat::from_rotation_x(0.18 * (1.0 - h.wide))
                        * Quat::from_rotation_z(0.12 * h.side))
                    .normalize();
                    let siphon_q = Quat::from_rotation_x(h.aim).normalize();
                    let fin_l = (Quat::from_rotation_z(h.beat * (1.0 - 0.7 * h.wrap))
                        * Quat::from_rotation_x(0.35 * (h.wave * TAU).sin()))
                    .normalize();
                    let fin_r = (Quat::from_rotation_z(-h.beat * (1.0 - 0.7 * h.wrap))
                        * Quat::from_rotation_x(0.35 * (h.wave * TAU).sin()))
                    .normalize();
                    let arm_l = (Quat::from_rotation_x(h.sag + h.drift[0].y)
                        * Quat::from_rotation_y(h.side + h.flare * 0.65 + h.drift[0].x))
                    .normalize();
                    let arm_r = (Quat::from_rotation_x(h.sag + h.drift[1].y)
                        * Quat::from_rotation_y(h.side - h.flare * 0.65 + h.drift[1].x))
                    .normalize();
                    let tip_mantle = (root_q * mantle_q) * vec3(0.0, 0.55, 0.0);
                    let arm_reach = 0.85 + 0.55 * h.strike;
                    let tip_front = (root_q * arm_l) * vec3(0.08, -arm_reach, 0.12 * h.flare);
                    let tip_back = (root_q * arm_r) * vec3(-0.08, -arm_reach, -0.12 * h.flare);
                    let tip_l = (root_q * fin_l) * vec3(0.45 * h.wide, 0.35, 0.0);
                    let tip_r = (root_q * fin_r) * vec3(-0.45 * h.wide, 0.35, 0.0);
                    let root_pos = sq.at * inv_norm * 0.1;
                    samples.push(pack_tagged_sample(
                        &schema,
                        (root_pos, root_q),
                        &[tip_mantle, tip_front, tip_back, tip_l, tip_r],
                        &[mantle_q, siphon_q, fin_l, fin_r, arm_l, arm_r],
                        name,
                        "jet_squid",
                    ));
                }
            }
        }
        tag_new_samples(&mut samples, sp_start, name, "jet_squid");
    }

    // 2 real octopus body-size regimes from `animal::arms::Octopus`.
    let octos: [(&str, f32, f32, f32); 2] = [
        ("common_octopus", 0.45, 0.18, 0.23),
        ("giant_pacific_octopus", 0.95, 0.35, 0.61),
    ];

    for (name, arm_long, body_len, own) in octos {
        species_names.push(name);
        let sp_start = samples.len();
        let mut octo = arms::Octopus::new(arms::eight(arm_long, body_len), body_len, vec3(0.0, 0.12, 0.0), 0.0, own);
        let ground = |_p: Vec2| 0.0f32;
        octo.sits(ground);
        let inv_norm = 1.0 / arm_long;
        let dt = 0.05;

        // (target_offset, hurry, reach_arm, steps)
        let cases: [(Vec3, bool, Option<Vec3>, usize); 4] = [
            (vec3(0.8 * body_len, 0.10 * body_len, 0.6 * body_len), false, None, 20),       // octo_crawl
            (vec3(0.5 * body_len, 2.8 * body_len, 1.8 * body_len), false, None, 20),        // octo_swim
            (vec3(-2.5 * body_len, 2.5 * body_len, -1.5 * body_len), true, None, 20),       // octo_jet_escape
            (vec3(0.2 * body_len, 0.2 * body_len, 0.2 * body_len), false, Some(vec3(0.6 * arm_long, 0.2 * arm_long, 0.7 * arm_long)), 20), // octo_reach
        ];

        for &(off, hurry, reach_pt, steps) in &cases {
            octo.reach(0, reach_pt);
            for step_i in 0..steps {
                let (_, trunk_at) = octo.trunk();
                octo.step(
                    dt,
                    Ask {
                        place: trunk_at + off,
                        hurry,
                    },
                    ground,
                );
                if step_i >= 2 && step_i % 2 == 0 {
                    let (trunk_q, pos) = octo.trunk();
                    let arm0 = octo.arm(0);
                    let arm1 = octo.arm(1);
                    let arm2 = octo.arm(2);
                    let arm3 = octo.arm(3);
                    let mantle_q = Quat::from_rotation_x(0.25 * (1.0 - octo.full().clamp(-1.5, 1.0))).normalize();
                    let siphon_q = octo.aim().normalize();
                    let fin_l = Quat::from_rotation_z(0.28 * octo.closes()).normalize();
                    let fin_r = Quat::from_rotation_z(-0.28 * octo.closes()).normalize();
                    let arm_l = (trunk_q.inverse() * arm0[arm0.len() / 2].turn).normalize();
                    let arm_r = (trunk_q.inverse() * arm1[arm1.len() / 2].turn).normalize();
                    let tip_mantle = mantle_q * vec3(0.0, 0.35 * body_len * inv_norm, -0.25 * body_len * inv_norm);
                    let tip_front = (arm0.last().map(|b| b.at).unwrap_or(pos) - pos) * inv_norm;
                    let tip_back = (arm3.last().map(|b| b.at).unwrap_or(pos) - pos) * inv_norm;
                    let tip_l = (arm2.last().map(|b| b.at).unwrap_or(pos) - pos) * inv_norm;
                    let tip_r = (arm1.last().map(|b| b.at).unwrap_or(pos) - pos) * inv_norm;
                    let root_pos = (pos - vec3(pos.x, 0.0, pos.z)) * inv_norm;
                    samples.push(pack_tagged_sample(
                        &schema,
                        (root_pos, trunk_q.normalize()),
                        &[tip_mantle, tip_front, tip_back, tip_l, tip_r],
                        &[mantle_q, siphon_q, fin_l, fin_r, arm_l, arm_r],
                        name,
                        "soft_octopus",
                    ));
                }
            }
        }
        tag_new_samples(&mut samples, sp_start, name, "soft_octopus");
    }

    (schema, samples, species_names, regimes)
}

/// Verifies full 3x3 cross-class rejection (zero bone mutation on every mismatch)
/// plus `predict_checked`, `InstinctBus` schema-hash check, and mute isolation.
fn verify_class_isolation(nets: &[RigInstinct]) -> (bool, usize, usize) {
    // Adversarial skeleton deliberately shares ALL bone names so only RigClass stops bleed!
    let mut names = vec!["Root".to_string()];
    for net in nets {
        for ch in &net.schema.channels {
            if !names.contains(&ch.name) {
                names.push(ch.name.clone());
            }
        }
    }
    let parents: Vec<Option<usize>> = (0..names.len())
        .map(|i| if i == 0 { None } else { Some(0) })
        .collect();
    let offsets: Vec<Vec3> = (0..names.len())
        .map(|i| Vec3::Y * (i as f32 * 0.1))
        .collect();
    let sk = Skeleton {
        names,
        parents,
        offsets,
    };
    let tip_buf = [
        vec3(0.3, 0.2, 0.5),
        vec3(-0.3, 0.2, 0.5),
        vec3(0.2, 0.1, -0.4),
        vec3(-0.2, 0.1, -0.4),
        vec3(0.0, 0.4, 0.7),
    ];

    let orig_rot: Vec<Quat> = (0..sk.names.len())
        .map(|i| Quat::from_rotation_x(0.07 * (i as f32 + 1.0)).normalize())
        .collect();

    let mut rejects = 0usize;
    let mut allows = 0usize;

    for (src_i, net) in nets.iter().enumerate() {
        for (dst_i, target_net) in nets.iter().enumerate() {
            let mut rot = orig_rot.clone();
            let target_cls = target_net.rig_class();
            if src_i == dst_i {
                net.apply_checked(
                    target_cls,
                    &sk,
                    (Vec3::ZERO, Quat::IDENTITY),
                    &tip_buf,
                    &mut rot,
                    None,
                )
                .expect("matching class must succeed");
                assert!(
                    net.predict_checked(target_cls, (Vec3::ZERO, Quat::IDENTITY), &tip_buf)
                        .is_ok()
                );
                allows += 1;
            } else {
                let err = net
                    .apply_checked(
                        target_cls,
                        &sk,
                        (Vec3::ZERO, Quat::IDENTITY),
                        &tip_buf,
                        &mut rot,
                        None,
                    )
                    .expect_err("mismatched class must be rejected");
                assert!(matches!(err, RigError::ClassMismatch { .. }));
                assert_eq!(rot, orig_rot, "bone mutation leaked across classes!");
                assert!(matches!(
                    net.predict_checked(target_cls, (Vec3::ZERO, Quat::IDENTITY), &tip_buf),
                    Err(RigError::ClassMismatch { .. })
                ));
                rejects += 1;
            }
        }
    }

    // InstinctBus hash-mismatch & mute rejection checks with zero bone mutation.
    let mut router = InstinctBus::new(nets.to_vec());
    let mut rot = orig_rot.clone();
    let marine_ns = nets[0].namespace();
    let bad_hash = nets[0].schema_hash() ^ 0xDEAD_BEEF;
    assert!(matches!(
        router.apply_checked(
            marine_ns,
            nets[0].rig_class(),
            Some(bad_hash),
            &sk,
            (Vec3::ZERO, Quat::IDENTITY),
            &tip_buf,
            &mut rot,
            None,
        ),
        Err(RigError::SchemaMismatch { .. })
    ));
    assert_eq!(rot, orig_rot, "hash mismatch mutated bones!");

    router.set_muted(marine_ns, true);
    assert!(matches!(
        router.apply_checked(
            marine_ns,
            nets[0].rig_class(),
            Some(nets[0].schema_hash()),
            &sk,
            (Vec3::ZERO, Quat::IDENTITY),
            &tip_buf,
            &mut rot,
            None,
        ),
        Err(RigError::BusMuted(_))
    ));
    assert_eq!(rot, orig_rot, "muted bus mutated bones!");

    assert!(matches!(
        router.route_checked(nets[1].namespace(), nets[2].rig_class(), None),
        Err(RigError::ClassMismatch { .. })
    ));

    let expected_allows = nets.len();
    let expected_rejects = nets.len() * nets.len().saturating_sub(1);
    (rejects == expected_rejects && allows == expected_allows, rejects, allows)
}

fn json_string_array(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("\"{s}\"")).collect();
    format!("[{}]", inner.join(", "))
}

fn write_report(
    out_dir: &Path,
    metrics: &[BusMetrics],
    isolation_ok: bool,
    rejects: usize,
    allows: usize,
) -> PathBuf {
    let total_species: usize = metrics.iter().map(|m| m.species.len()).sum();
    let total_samples: usize = metrics.iter().map(|m| m.total_samples).sum();
    let mut buses_json = Vec::new();
    for m in metrics {
        let details: Vec<String> = m
            .species_stats
            .iter()
            .map(|st| {
                format!(
                    "{{\"name\":\"{}\",\"regime\":\"{}\",\"samples\":{},\"max_joint_delta_deg\":{:.2},\"max_tip_abs\":{:.3},\"all_finite\":{}}}",
                    st.name, st.regime, st.samples, st.max_joint_delta_deg, st.max_tip_abs, st.all_finite
                )
            })
            .collect();
        buses_json.push(format!(
            "    {{\n      \"namespace\": \"{}\",\n      \"rig_class\": \"{}\",\n      \"file\": \"{}\",\n      \"species_count\": {},\n      \"species\": {},\n      \"species_details\": [{}],\n      \"regimes\": {},\n      \"samples_total\": {},\n      \"samples_train\": {},\n      \"samples_holdout\": {},\n      \"schema_hash\": \"{:016x}\",\n      \"fpinst02_bytes\": {},\n      \"roundtrip_ok\": {},\n      \"train_rms_6d\": {:.6},\n      \"holdout_rms_6d\": {:.6},\n      \"holdout_mean_deg\": {:.3},\n      \"holdout_p95_deg\": {:.3},\n      \"baseline_holdout_mean_deg\": {:.3},\n      \"train_ms\": {:.2}\n    }}",
            m.name,
            m.rig_class.as_label(),
            m.file_name,
            m.species.len(),
            json_string_array(&m.species),
            details.join(", "),
            json_string_array(&m.regimes),
            m.total_samples,
            m.train_samples,
            m.holdout_samples,
            m.schema_hash,
            m.bytes,
            m.roundtrip_ok,
            m.train_rms,
            m.holdout_rms,
            m.holdout_mean_deg,
            m.holdout_p95_deg,
            m.baseline_deg,
            m.train_ms,
        ));
    }

    let report = format!(
        "{{\n  \"version\": 3,\n  \"format\": \"FPINST02\",\n  \"license\": \"MPL-2.0\",\n  \"third_party_data\": false,\n  \"cross_species_weight_sharing\": false,\n  \"hidden\": {},\n  \"epochs\": {},\n  \"batch_size\": {},\n  \"notes\": [\"animal::land has no WOLF constant; quadruped bus uses verified DOG, HORSE, CAT, DEER, HIPPO\", \"marine bus expanded to 16 animal::water + 5 animal::fins = 21 species\", \"cephalopods use isolated /rig/custom/cephalopod bus (--cephalopods) to avoid blurring jet/soft-arm regimes with fish/cetaceans\"],\n  \"totals\": {{\n    \"buses\": {},\n    \"species\": {},\n    \"samples\": {}\n  }},\n  \"class_isolation\": {{\n    \"passed\": {},\n    \"diagonal_allows\": {},\n    \"off_diagonal_rejects\": {},\n    \"zero_mutation_on_reject\": true,\n    \"hash_mismatch_rejected\": true,\n    \"mute_rejected\": true\n  }},\n  \"buses\": [\n{}\n  ]\n}}\n",
        HIDDEN,
        EPOCHS,
        BATCH_SIZE,
        metrics.len(),
        total_species,
        total_samples,
        isolation_ok,
        allows,
        rejects,
        buses_json.join(",\n"),
    );

    let path = out_dir.join("flywheel_report.json");
    fs::write(&path, report).expect("write flywheel_report.json");
    path
}

fn main() {
    let cli = parse_cli_args();
    if cli.help {
        print_help();
        return;
    }

    let (marine_schema, marine_samples, marine_species, marine_regimes) = build_marine_dataset();
    let (avian_schema, avian_samples, avian_species, avian_regimes) = build_avian_dataset();
    let (quad_schema, quad_samples, quad_species, quad_regimes) = build_quadruped_dataset();

    let mut jobs = vec![
        (
            "marine.fpinst02",
            marine_schema,
            marine_samples,
            marine_species,
            marine_regimes,
            0xA11A_0003_u64,
            BASELINE_MARINE_DEG,
            "MPL-2.0 synthetic open flywheel v3: 16 animal::water + 5 animal::fins (zero third-party data)",
        ),
        (
            "avian.fpinst02",
            avian_schema,
            avian_samples,
            avian_species,
            avian_regimes,
            0xB22B_0002_u64,
            BASELINE_AVIAN_DEG,
            "MPL-2.0 synthetic open flywheel v3: animal::air + animal::wind (zero third-party data)",
        ),
        (
            "quadruped.fpinst02",
            quad_schema,
            quad_samples,
            quad_species,
            quad_regimes,
            0xC33C_0002_u64,
            BASELINE_QUADRUPED_DEG,
            "MPL-2.0 synthetic open flywheel v3: animal::land + pounce + rest + graze + sit (zero third-party data)",
        ),
    ];

    if cli.cephalopods || cli.dry_run {
        let (ceph_schema, ceph_samples, ceph_species, ceph_regimes) = build_cephalopod_dataset();
        jobs.push((
            "cephalopod.fpinst02",
            ceph_schema,
            ceph_samples,
            ceph_species,
            ceph_regimes,
            0xD44D_0001_u64,
            0.0,
            "MPL-2.0 synthetic open flywheel v3: animal::jets::Squid + animal::arms::Octopus (isolated bus)",
        ));
    }

    // Per-species finite, non-flat joint delta, and tip-bound self-check across every bus.
    let mut all_stats = Vec::with_capacity(jobs.len());
    let mut total_species = 0usize;
    let mut total_samples = 0usize;
    for (_, schema, samples, species, _, _, _, _) in &jobs {
        let st = compute_and_verify_species_stats(&schema.namespace, schema, species, samples)
            .unwrap_or_else(|e| panic!("species self-check failed: {e}"));
        total_species += st.len();
        total_samples += samples.len();
        all_stats.push(st);
    }

    if cli.dry_run {
        for ((_, schema, samples, _, regimes, _, _, _), stats) in jobs.iter().zip(&all_stats) {
            println!(
                "[dry-run {}] species={} regimes={} samples={} all_finite=true",
                schema.namespace,
                stats.len(),
                regimes.len(),
                samples.len()
            );
            for s in stats {
                println!(
                    "  - {:<22} regime={:<18} samples={:>4} max_delta={:>6.1}° max_tip={:>5.2} finite={}",
                    s.name, s.regime, s.samples, s.max_joint_delta_deg, s.max_tip_abs, s.all_finite
                );
            }
        }
        println!(
            "DRY-RUN PASS: buses={} species={total_species} samples={total_samples} (no files written)",
            jobs.len()
        );
        return;
    }

    fs::create_dir_all(&cli.out_dir).expect("create output directory");

    let mut trained_nets = Vec::with_capacity(jobs.len());
    let mut metrics = Vec::with_capacity(jobs.len());

    for ((file_name, schema, samples, species, regimes, seed, baseline_deg, sources), species_stats) in
        jobs.into_iter().zip(all_stats)
    {
        let total_samples = samples.len();
        let (net, train_n, hold_n, train_rms, hold_rms, hold_deg, hold_p95, train_ms) =
            train_rig_instinct(schema, &samples, HIDDEN, EPOCHS, LR, seed, sources);

        let bytes = net.to_bytes();
        assert_eq!(&bytes[..8], RIG_INSTINCT_MAGIC, "bad FPINST02 magic");
        let decoded = RigInstinct::from_bytes(&bytes).expect("FPINST02 round-trip decode");
        assert_eq!(decoded, net, "FPINST02 round-trip mismatch");
        assert_eq!(decoded.schema_hash(), net.schema_hash());

        let out_path = cli.out_dir.join(file_name);
        fs::write(&out_path, &bytes).expect("write FPINST02 file");

        println!(
            "[{}] species={} regimes={} samples={} (train={} hold={}) bytes={} rms={:.4}/{:.4} deg={:.2} (p95={:.2}, vs v1 {:.2}) train_ms={:.1} hash={:016x}",
            net.namespace(),
            species.len(),
            regimes.len(),
            total_samples,
            train_n,
            hold_n,
            bytes.len(),
            train_rms,
            hold_rms,
            hold_deg,
            hold_p95,
            baseline_deg,
            train_ms,
            net.schema_hash(),
        );

        metrics.push(BusMetrics {
            name: net.namespace().to_string(),
            rig_class: net.rig_class().clone(),
            species,
            species_stats,
            regimes,
            total_samples,
            train_samples: train_n,
            holdout_samples: hold_n,
            schema_hash: net.schema_hash(),
            bytes: bytes.len(),
            roundtrip_ok: true,
            train_rms,
            holdout_rms: hold_rms,
            holdout_mean_deg: hold_deg,
            holdout_p95_deg: hold_p95,
            baseline_deg,
            train_ms,
            file_name: file_name.to_string(),
        });
        trained_nets.push(net);
    }

    let (isolation_ok, rejects, allows) = verify_class_isolation(&trained_nets);
    assert!(isolation_ok, "class isolation verification failed");

    let expected_allows = trained_nets.len();
    let expected_rejects = trained_nets.len() * trained_nets.len().saturating_sub(1);
    let report_path = write_report(&cli.out_dir, &metrics, isolation_ok, rejects, allows);
    println!(
        "ISOLATION PASS: allows={allows}/{expected_allows} rejects={rejects}/{expected_rejects} zero_mutation=true report={}",
        report_path.display()
    );
}
