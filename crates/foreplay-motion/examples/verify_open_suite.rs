// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified single-screen verifier & benchmark scoreboard for all open Instinct
//! weight formats (`FPINST01` + `FPINST03`, `FPFACE01`, `FPPAE001`, `FPINST02`).
//!
//! Usage:
//! ```bash
//! cargo run --release -p foreplay-motion --example verify_open_suite -- \
//!   --weights-dir /tmp/instinct-open-weights \
//!   --species-dir /tmp/species-flywheel-out \
//!   --ignore face_instinct_beat2_open.fpface01
//! ```
//!
//! Missing optional artifacts print `[SKIP]` cleanly. Any corrupt, non-finite,
//! saturated, degenerate, or isolation-violating artifact fails loudly and
//! returns a non-zero exit code.

#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec3, vec3};
use foreplay_motion::face_instinct::{
    FACE_MUSCLE_CHANNELS, FaceContext, FaceInstinct, FaceMuscleState, is_bipolar_channel,
};
use foreplay_motion::flow_engine::phase::{DeepPhasePae, PHASE_CHANNELS};
use foreplay_motion::flow_engine::{FlatMlp, MlpScratch, StyleVector};
use foreplay_motion::instinct::{IN, Instinct, OUT};
use foreplay_motion::rig_instinct::{InstinctBus, RigClass, RigError, RigInstinct};
use foreplay_motion::skeleton::Skeleton;
use std::collections::BTreeSet;
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const DEFAULT_WEIGHTS_DIR: &str = "/tmp/instinct-open-weights";
const DEFAULT_SPECIES_DIR: &str = "/tmp/species-flywheel-out";

const KNOWN_INSTINCT_STEMS: [&str; 3] = [
    "instinct_open_100style_cmu",
    "instinct_open_v3",
    "instinct_open_v4_master",
];
const KNOWN_FACE_FILES: [&str; 2] = [
    "face_instinct_beat2_v2.fpface01",
    "face_instinct_beat2_v3.fpface01",
];
const KNOWN_PAE_FILES: [&str; 2] = ["deepphase_open_v1.fppae001", "deepphase_open_v2.fppae001"];
const SPECIES_NAMES: [&str; 3] = ["marine", "avian", "quadruped"];

struct Config {
    weights_dir: PathBuf,
    species_dir: PathBuf,
    ignored: BTreeSet<String>,
}

struct Row {
    artifact: String,
    format: &'static str,
    bytes: usize,
    metric: String,
    us_per_eval: Option<f64>,
    status: &'static str,
}

fn parse_args() -> Result<Config, String> {
    let mut weights_dir = PathBuf::from(DEFAULT_WEIGHTS_DIR);
    let mut species_dir = PathBuf::from(DEFAULT_SPECIES_DIR);
    let mut ignored = BTreeSet::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            println!(
                "Usage: verify_open_suite [--weights-dir <dir>] [--species-dir <dir>] [--ignore <file> ...]"
            );
            std::process::exit(0);
        } else if arg == "--weights-dir" {
            weights_dir = PathBuf::from(
                args.next()
                    .ok_or_else(|| "--weights-dir requires a path".to_string())?,
            );
        } else if let Some(rest) = arg.strip_prefix("--weights-dir=") {
            weights_dir = PathBuf::from(rest);
        } else if arg == "--species-dir" {
            species_dir = PathBuf::from(
                args.next()
                    .ok_or_else(|| "--species-dir requires a path".to_string())?,
            );
        } else if let Some(rest) = arg.strip_prefix("--species-dir=") {
            species_dir = PathBuf::from(rest);
        } else if arg == "--ignore" {
            ignored.insert(
                args.next()
                    .ok_or_else(|| "--ignore requires a filename".to_string())?,
            );
        } else if let Some(rest) = arg.strip_prefix("--ignore=") {
            ignored.insert(rest.to_string());
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }
    Ok(Config {
        weights_dir,
        species_dir,
        ignored,
    })
}

fn is_ignored(cfg: &Config, name: &str) -> bool {
    cfg.ignored.contains(name)
}

fn list_dir_matching(dir: &Path, prefix: &str, suffix: &str) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in rd.flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.starts_with(prefix) && fname.ends_with(suffix) && entry.path().is_file() {
            names.push(fname);
        }
    }
    names.sort();
    names
}

fn verify_instinct_entry(weights_dir: &Path, stem: &str, cfg: &Config) -> Option<Row> {
    let bin_name = format!("{stem}.bin");
    let f03_name = format!("{stem}.fpinst03");
    if is_ignored(cfg, &f03_name) || is_ignored(cfg, &bin_name) || is_ignored(cfg, stem) {
        println!("[SKIP] {stem} (ignored)");
        return None;
    }
    let bin_path = weights_dir.join(&bin_name);
    let f03_path = weights_dir.join(&f03_name);
    let has_bin = bin_path.is_file();
    let has_03 = f03_path.is_file();

    if !has_bin && !has_03 {
        println!("[SKIP] {stem} (not found in {})", weights_dir.display());
        return None;
    }

    if !has_03 {
        return Some(Row {
            artifact: stem.to_string(),
            format: "FPINST01",
            bytes: fs::metadata(&bin_path).map(|m| m.len() as usize).unwrap_or(0),
            metric: "missing companion .fpinst03".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    let b03 = match fs::read(&f03_path) {
        Ok(b) => b,
        Err(e) => {
            return Some(Row {
                artifact: stem.to_string(),
                format: "FPINST03",
                bytes: 0,
                metric: format!("read err: {e}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
    };
    let flat = match FlatMlp::from_bytes(&b03) {
        Ok(m) => m,
        Err(e) => {
            return Some(Row {
                artifact: stem.to_string(),
                format: "FPINST03",
                bytes: b03.len(),
                metric: format!("decode err: {e:?}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
    };
    if flat.input_dim() != IN || flat.output_dim() != OUT {
        return Some(Row {
            artifact: stem.to_string(),
            format: "FPINST03",
            bytes: b03.len(),
            metric: format!("dim mismatch {}->{}, want {IN}->{OUT}", flat.input_dim(), flat.output_dim()),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    let mut scratch = MlpScratch::new();
    let mut out03 = [0.0f32; OUT];
    let x_stand: [f32; IN] = [
        0.22, 0.05, 0.15, -0.22, 0.05, 0.15,
        0.10, -0.95, 0.02, -0.10, -0.95, -0.02,
        0.00, 0.72, 0.00,
        0.00, 1.00, 0.00,
    ];
    let x_alt: [f32; IN] = [
        0.38, 0.25, 0.35, -0.35, -0.10, -0.05,
        0.18, -0.82, 0.28, -0.15, -0.92, -0.22,
        0.06, 0.65, 0.14,
        0.10, 0.99, 0.05,
    ];

    let mut out_alt = [0.0f32; OUT];
    flat.eval_into(&x_stand, &mut scratch, &mut out03);
    flat.eval_into(&x_alt, &mut scratch, &mut out_alt);
    if !out03.iter().all(|v| v.is_finite()) || !out_alt.iter().all(|v| v.is_finite()) {
        return Some(Row {
            artifact: stem.to_string(),
            format: "FPINST03",
            bytes: b03.len(),
            metric: "non-finite inference output".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }
    let pose_spread = out03
        .iter()
        .zip(&out_alt)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    if pose_spread < 0.05 {
        return Some(Row {
            artifact: stem.to_string(),
            format: "FPINST03",
            bytes: b03.len(),
            metric: format!("collapsed pose spread {pose_spread:.4}"),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    // Optional FPINST01 <-> FPINST03 parity check when companion .bin exists.
    let parity_str = if has_bin {
        let b01 = match fs::read(&bin_path) {
            Ok(b) => b,
            Err(e) => {
                return Some(Row {
                    artifact: stem.to_string(),
                    format: "01+03",
                    bytes: b03.len(),
                    metric: format!("bin read err: {e}"),
                    us_per_eval: None,
                    status: "FAIL",
                });
            }
        };
        let Some(inst) = Instinct::from_bytes(&b01) else {
            return Some(Row {
                artifact: stem.to_string(),
                format: "01+03",
                bytes: b03.len(),
                metric: "FPINST01 decode err".to_string(),
                us_per_eval: None,
                status: "FAIL",
            });
        };
        let mut max_err = 0.0f32;
        for s in 0..8 {
            let x: [f32; IN] = std::array::from_fn(|i| {
                x_stand[i] + ((s * 5 + i * 3) as f32 * 0.31).sin() * 0.08
            });
            let y01 = inst.answer(&x);
            flat.eval_into(&x, &mut scratch, &mut out03);
            for k in 0..OUT {
                if !out03[k].is_finite() || !y01[k].is_finite() {
                    return Some(Row {
                        artifact: stem.to_string(),
                        format: "01+03",
                        bytes: b03.len(),
                        metric: "non-finite parity eval".to_string(),
                        us_per_eval: None,
                        status: "FAIL",
                    });
                }
                max_err = max_err.max((y01[k] - out03[k]).abs());
            }
        }
        // Padé [7/6] fast_silu differs by <= ~6.1e-5/neuron; 384/512-wide layers accumulate ~3-6e-4 max.
        if max_err >= 1e-3 {
            return Some(Row {
                artifact: stem.to_string(),
                format: "01+03",
                bytes: b03.len(),
                metric: format!("parity FAIL max_err={max_err:.2e}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
        format!("err={max_err:.1e}")
    } else {
        "standalone".to_string()
    };

    // FiLM adapter shift check when adapters are present.
    let film_str = if flat.has_adapters() {
        let mut y_neutral = [0.0f32; OUT];
        flat.eval_conditioned_into(&x_stand, &StyleVector::default(), &mut scratch, &mut y_neutral);
        let styles = [
            ("fatigue", StyleVector { fatigue: 1.0, ..Default::default() }),
            ("fear", StyleVector { fear: 1.0, ..Default::default() }),
            ("conf", StyleVector { confidence: 1.0, ..Default::default() }),
            ("anger", StyleVector { anger: 1.0, ..Default::default() }),
            ("hero", StyleVector { superhero_power: 1.0, ..Default::default() }),
            ("martial", StyleVector { martial_tension: 1.0, ..Default::default() }),
        ];
        let mut min_l2 = f32::INFINITY;
        let mut max_l2 = 0.0f32;
        for (sname, st) in styles {
            let mut y_s = [0.0f32; OUT];
            flat.eval_conditioned_into(&x_stand, &st, &mut scratch, &mut y_s);
            if !y_s.iter().all(|v| v.is_finite()) {
                return Some(Row {
                    artifact: stem.to_string(),
                    format: if has_bin { "01+03" } else { "FPINST03" },
                    bytes: b03.len(),
                    metric: format!("FiLM {sname} non-finite"),
                    us_per_eval: None,
                    status: "FAIL",
                });
            }
            let l2 = y_s
                .iter()
                .zip(&y_neutral)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            min_l2 = min_l2.min(l2);
            max_l2 = max_l2.max(l2);
        }
        if min_l2 < 0.05 {
            return Some(Row {
                artifact: stem.to_string(),
                format: if has_bin { "01+03" } else { "FPINST03" },
                bytes: b03.len(),
                metric: format!("FiLM flat min_l2={min_l2:.3}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
        format!("FiLM=[{min_l2:.2},{max_l2:.2}]")
    } else {
        "no-FiLM".to_string()
    };

    // Release latency bench (warm + timed loop).
    let bench_style = StyleVector {
        confidence: 0.7,
        martial_tension: 0.5,
        ..Default::default()
    };
    let mut acc = 0.0f32;
    for _ in 0..500 {
        flat.eval_conditioned_into(
            std::hint::black_box(&x_stand),
            std::hint::black_box(&bench_style),
            &mut scratch,
            &mut out03,
        );
        acc += out03[0];
    }
    let n = 20_000usize;
    let t0 = Instant::now();
    for _ in 0..n {
        flat.eval_conditioned_into(
            std::hint::black_box(&x_stand),
            std::hint::black_box(&bench_style),
            &mut scratch,
            &mut out03,
        );
        acc += out03[0];
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
    std::hint::black_box(acc);

    Some(Row {
        artifact: stem.to_string(),
        format: if has_bin { "01+03" } else { "FPINST03" },
        bytes: b03.len(),
        metric: format!("{parity_str} {film_str}"),
        us_per_eval: Some(us),
        status: "PASS",
    })
}

fn verify_face_file(path: &Path, name: &str, cfg: &Config) -> Option<Row> {
    if is_ignored(cfg, name) {
        println!("[SKIP] {name} (ignored)");
        return None;
    }
    if !path.is_file() {
        println!("[SKIP] {name} (not found in {})", path.parent().unwrap_or(path).display());
        return None;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            return Some(Row {
                artifact: name.to_string(),
                format: "FPFACE01",
                bytes: 0,
                metric: format!("read err: {e}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
    };
    let Some(model) = FaceInstinct::from_bytes(&bytes) else {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: "decode err".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    };
    if model.to_bytes().len() != bytes.len() {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: "roundtrip len mismatch".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    let neutral = FaceContext::default();
    let y0 = model.predict(&neutral);
    if !y0.values.iter().all(|v| v.is_finite()) {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: "non-finite neutral output".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    let cases = [
        ("smile", FaceContext { valence: 1.0, arousal: 0.7, social_smile: 1.0, ..neutral }),
        ("angry", FaceContext { valence: -0.9, arousal: 1.0, dominance: 1.0, speech_open: 0.9, speech_energy: 0.9, ..neutral }),
        ("surprise", FaceContext { surprise: 1.0, arousal: 0.9, speech_open: 0.6, ..neutral }),
        ("fear", FaceContext { fear: 1.0, arousal: 0.8, valence: -0.7, ..neutral }),
        ("gaze", FaceContext { gaze_x: 0.9, gaze_y: 0.8, ..neutral }),
        ("fatigue", FaceContext { fatigue: 1.0, arousal: 0.1, ..neutral }),
    ];

    let l2_diff = |a: &FaceMuscleState, b: &FaceMuscleState| -> f32 {
        a.values
            .iter()
            .zip(&b.values)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    };

    let mut preds = Vec::with_capacity(cases.len());
    let mut min_l2 = f32::INFINITY;
    let mut max_l2 = 0.0f32;
    let mut max_sat_high = 0usize;

    let neutral_sat = y0
        .values
        .iter()
        .enumerate()
        .filter(|&(i, &v)| !is_bipolar_channel(i) && v >= 0.98)
        .count();

    for (label, ctx) in &cases {
        let y = model.predict(ctx);
        if !y.values.iter().all(|v| v.is_finite()) {
            return Some(Row {
                artifact: name.to_string(),
                format: "FPFACE01",
                bytes: bytes.len(),
                metric: format!("non-finite on {label}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
        let d = l2_diff(&y, &y0);
        if d <= 0.05 {
            return Some(Row {
                artifact: name.to_string(),
                format: "FPFACE01",
                bytes: bytes.len(),
                metric: format!("flat on {label} (L2={d:.3})"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
        let sat_high = y
            .values
            .iter()
            .enumerate()
            .filter(|&(i, &v)| !is_bipolar_channel(i) && v >= 0.98)
            .count();
        max_sat_high = max_sat_high.max(sat_high);
        min_l2 = min_l2.min(d);
        max_l2 = max_l2.max(d);
        preds.push(y);
    }

    // Saturation / collapsed-expression guards (reject models pinned high or identical across emotions).
    let smile_angry_diff = l2_diff(&preds[0], &preds[1]);
    if neutral_sat >= 10 || max_sat_high >= (FACE_MUSCLE_CHANNELS / 4) {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: format!("saturated (neutral_hi={neutral_sat}, max_hi={max_sat_high})"),
            us_per_eval: None,
            status: "FAIL",
        });
    }
    if smile_angry_diff <= 0.05 {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: format!("collapsed smile/angry diff={smile_angry_diff:.3}"),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    // RigClass isolation: BipedCore MUST reject with zero mutation.
    let mut state = FaceMuscleState::neutral();
    if model
        .step_checked(&RigClass::BipedCore, &cases[0].1, &mut state, 1.0 / 60.0)
        .is_ok()
        || state != FaceMuscleState::neutral()
    {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPFACE01",
            bytes: bytes.len(),
            metric: "BipedCore isolation FAILED".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    // Latency bench.
    let mut acc = 0.0f32;
    for _ in 0..500 {
        let p = model.predict(std::hint::black_box(&cases[0].1));
        acc += p.values[0];
    }
    let n = 20_000usize;
    let t0 = Instant::now();
    for _ in 0..n {
        let p = model.predict(std::hint::black_box(&cases[0].1));
        acc += p.values[0];
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
    std::hint::black_box(acc);

    Some(Row {
        artifact: name.to_string(),
        format: "FPFACE01",
        bytes: bytes.len(),
        metric: format!("L2=[{min_l2:.2},{max_l2:.2}] iso=OK"),
        us_per_eval: Some(us),
        status: "PASS",
    })
}

fn verify_pae_file(path: &Path, name: &str, cfg: &Config) -> Option<Row> {
    if is_ignored(cfg, name) {
        println!("[SKIP] {name} (ignored)");
        return None;
    }
    if !path.is_file() {
        println!("[SKIP] {name} (not found in {})", path.parent().unwrap_or(path).display());
        return None;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            return Some(Row {
                artifact: name.to_string(),
                format: "FPPAE001",
                bytes: 0,
                metric: format!("read err: {e}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
    };
    let pae = match DeepPhasePae::from_bytes(&bytes) {
        Ok(p) => p,
        Err(e) => {
            return Some(Row {
                artifact: name.to_string(),
                format: "FPPAE001",
                bytes: bytes.len(),
                metric: format!("decode err: {e:?}"),
                us_per_eval: None,
                status: "FAIL",
            });
        }
    };
    if pae.channels != PHASE_CHANNELS || pae.to_bytes() != bytes {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPPAE001",
            bytes: bytes.len(),
            metric: "roundtrip or channel mismatch".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }
    if !pae.input_std.iter().all(|&s| s.is_finite() && s >= 1e-3)
        || !pae.enc_weight.iter().all(|v| v.is_finite())
        || !pae.proj_weight.iter().all(|v| v.is_finite())
    {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPPAE001",
            bytes: bytes.len(),
            metric: "non-finite or near-zero std".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }
    let enc_norm = pae.enc_weight.iter().map(|v| v * v).sum::<f32>().sqrt();
    let proj_norm = pae.proj_weight.iter().map(|v| v * v).sum::<f32>().sqrt();
    if enc_norm <= 0.1 || proj_norm <= 0.1 {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPPAE001",
            bytes: bytes.len(),
            metric: "degenerate zero weights".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    let make_win = |freq_hz: f32, amp_s: f32, amp_c: f32| -> Vec<f32> {
        let mut w = vec![0.0f32; pae.window_frames * pae.input_dim];
        if freq_hz <= 0.0 {
            return w;
        }
        for t in 0..pae.window_frames {
            let sec = t as f32 / pae.sample_rate_hz;
            let s = (TAU * freq_hz * sec).sin();
            let c = (TAU * freq_hz * sec).cos();
            for d in 0..pae.input_dim {
                w[t * pae.input_dim + d] = if d % 2 == 0 { amp_s * s } else { amp_c * c };
            }
        }
        w
    };

    let idle_w = make_win(0.0, 0.0, 0.0);
    let walk_w = make_win(1.5, 1.4, 1.2);
    let sprint_w = make_win(3.0, 2.2, 1.9);

    let (Ok(m_idle), Ok(m_walk), Ok(m_sprint)) = (
        pae.encode_window(&idle_w),
        pae.encode_window(&walk_w),
        pae.encode_window(&sprint_w),
    ) else {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPPAE001",
            bytes: bytes.len(),
            metric: "encode_window failed".to_string(),
            us_per_eval: None,
            status: "FAIL",
        });
    };
    let d_iw = m_idle.phase_distance_sq(&m_walk).sqrt();
    let d_is = m_idle.phase_distance_sq(&m_sprint).sqrt();
    let d_ws = m_walk.phase_distance_sq(&m_sprint).sqrt();
    if !d_iw.is_finite() || !d_is.is_finite() || !d_ws.is_finite() || d_iw <= 1e-3 || d_is <= 1e-3 || d_ws <= 1e-3 {
        return Some(Row {
            artifact: name.to_string(),
            format: "FPPAE001",
            bytes: bytes.len(),
            metric: format!("flat sep iw={d_iw:.4} ws={d_ws:.4}"),
            us_per_eval: None,
            status: "FAIL",
        });
    }

    // Latency bench.
    let mut acc = 0.0f32;
    for _ in 0..200 {
        if let Ok(m) = pae.encode_window(std::hint::black_box(&walk_w)) {
            acc += m.channels[0].amplitude;
        }
    }
    let n = 5_000usize;
    let t0 = Instant::now();
    for _ in 0..n {
        if let Ok(m) = pae.encode_window(std::hint::black_box(&walk_w)) {
            acc += m.channels[0].amplitude;
        }
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
    std::hint::black_box(acc);

    Some(Row {
        artifact: name.to_string(),
        format: "FPPAE001",
        bytes: bytes.len(),
        metric: format!("iw={d_iw:.2} ws={d_ws:.2} is={d_is:.2}"),
        us_per_eval: Some(us),
        status: "PASS",
    })
}

fn read_species_report_deg(species_dir: &Path, file_name: &str) -> Option<f32> {
    let text = fs::read_to_string(species_dir.join("flywheel_report.json")).ok()?;
    let target = format!("\"file\": \"{file_name}\"");
    let start = text.find(&target)?;
    let tail = &text[start..];
    let key = "\"holdout_mean_deg\": ";
    let kpos = tail.find(key)?;
    let rest = tail[kpos + key.len()..].trim_start();
    let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-')).unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

fn verify_species_suite(cfg: &Config, rows: &mut Vec<Row>) {
    let mut loaded: Vec<(String, usize, RigInstinct, f64, Option<f32>)> = Vec::new();
    let tips_a = [
        vec3(0.3, 0.2, 0.5),
        vec3(-0.3, 0.2, 0.5),
        vec3(0.2, 0.1, -0.4),
        vec3(-0.2, 0.1, -0.4),
        vec3(0.0, 0.4, 0.7),
    ];
    let tips_b = [
        vec3(0.6, 0.4, 0.2),
        vec3(-0.6, 0.4, 0.2),
        vec3(0.4, -0.2, -0.6),
        vec3(-0.4, -0.2, -0.6),
        vec3(0.1, 0.2, 0.9),
    ];

    for sp in SPECIES_NAMES {
        let fname = format!("{sp}.fpinst02");
        if is_ignored(cfg, &fname) || is_ignored(cfg, sp) {
            println!("[SKIP] {fname} (ignored)");
            continue;
        }
        let path = cfg.species_dir.join(&fname);
        if !path.is_file() {
            println!("[SKIP] {fname} (not found in {})", cfg.species_dir.display());
            continue;
        }
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                rows.push(Row {
                    artifact: fname,
                    format: "FPINST02",
                    bytes: 0,
                    metric: format!("read err: {e}"),
                    us_per_eval: None,
                    status: "FAIL",
                });
                continue;
            }
        };
        let Some(net) = RigInstinct::from_bytes(&bytes) else {
            rows.push(Row {
                artifact: fname,
                format: "FPINST02",
                bytes: bytes.len(),
                metric: "decode err".to_string(),
                us_per_eval: None,
                status: "FAIL",
            });
            continue;
        };
        let rt = net.to_bytes();
        if rt != bytes || RigInstinct::from_bytes(&rt).as_ref() != Some(&net) {
            rows.push(Row {
                artifact: fname,
                format: "FPINST02",
                bytes: bytes.len(),
                metric: "roundtrip mismatch".to_string(),
                us_per_eval: None,
                status: "FAIL",
            });
            continue;
        }
        let qa = net.ask((Vec3::ZERO, Quat::IDENTITY), &tips_a);
        let qb = net.ask((Vec3::ZERO, Quat::from_rotation_x(0.25)), &tips_b);
        let ya = net.answer(&qa);
        let yb = net.answer(&qb);
        if !ya.iter().all(|v| v.is_finite()) || !yb.iter().all(|v| v.is_finite()) {
            rows.push(Row {
                artifact: fname,
                format: "FPINST02",
                bytes: bytes.len(),
                metric: "non-finite output".to_string(),
                us_per_eval: None,
                status: "FAIL",
            });
            continue;
        }
        let spread = ya
            .iter()
            .zip(&yb)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        if spread < 0.05 {
            rows.push(Row {
                artifact: fname,
                format: "FPINST02",
                bytes: bytes.len(),
                metric: format!("flat pose spread={spread:.4}"),
                us_per_eval: None,
                status: "FAIL",
            });
            continue;
        }

        // Latency bench.
        let mut acc = 0.0f32;
        for _ in 0..500 {
            let y = net.answer(std::hint::black_box(&qa));
            acc += y[0];
        }
        let n = 20_000usize;
        let t0 = Instant::now();
        for _ in 0..n {
            let y = net.answer(std::hint::black_box(&qa));
            acc += y[0];
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        std::hint::black_box(acc);

        let report_deg = read_species_report_deg(&cfg.species_dir, &fname);
        loaded.push((fname, bytes.len(), net, us, report_deg));
    }

    if loaded.is_empty() {
        return;
    }

    // Adversarial N×N cross-class isolation check on shared bone names.
    let mut names = vec!["Root".to_string()];
    for (_, _, net, _, _) in &loaded {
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
    let sk = Skeleton { names, parents, offsets };
    let orig_rot: Vec<Quat> = (0..sk.names.len())
        .map(|i| Quat::from_rotation_x(0.07 * (i as f32 + 1.0)).normalize())
        .collect();

    let mut iso_ok = true;
    let mut allows = 0usize;
    let mut rejects = 0usize;
    for (i, (_, _, src_net, _, _)) in loaded.iter().enumerate() {
        for (j, (_, _, dst_net, _, _)) in loaded.iter().enumerate() {
            let mut rot = orig_rot.clone();
            if i == j {
                if src_net
                    .apply_checked(dst_net.rig_class(), &sk, (Vec3::ZERO, Quat::IDENTITY), &tips_a, &mut rot, None)
                    .is_ok()
                {
                    allows += 1;
                } else {
                    iso_ok = false;
                }
            } else {
                let res = src_net.apply_checked(dst_net.rig_class(), &sk, (Vec3::ZERO, Quat::IDENTITY), &tips_a, &mut rot, None);
                if matches!(res, Err(RigError::ClassMismatch { .. })) && rot == orig_rot {
                    rejects += 1;
                } else {
                    iso_ok = false;
                }
            }
        }
    }

    // SchemaMismatch & BusMuted check via InstinctBus.
    let mut router = InstinctBus::new(loaded.iter().map(|(_, _, n, _, _)| n.clone()).collect());
    let first_ns = loaded[0].2.namespace().to_string();
    let first_cls = loaded[0].2.rig_class().clone();
    let bad_hash = loaded[0].2.schema_hash() ^ 0xDEAD_BEEF;
    let mut rot = orig_rot.clone();
    if !matches!(
        router.apply_checked(&first_ns, &first_cls, Some(bad_hash), &sk, (Vec3::ZERO, Quat::IDENTITY), &tips_a, &mut rot, None),
        Err(RigError::SchemaMismatch { .. })
    ) || rot != orig_rot
    {
        iso_ok = false;
    }
    router.set_muted(&first_ns, true);
    if !matches!(
        router.apply_checked(&first_ns, &first_cls, Some(loaded[0].2.schema_hash()), &sk, (Vec3::ZERO, Quat::IDENTITY), &tips_a, &mut rot, None),
        Err(RigError::BusMuted(_))
    ) || rot != orig_rot
    {
        iso_ok = false;
    }

    let expected_rejects = loaded.len() * loaded.len().saturating_sub(1);
    let iso_badge = if iso_ok && allows == loaded.len() && rejects == expected_rejects {
        format!("iso={allows}/{rejects}")
    } else {
        "iso=FAIL".to_string()
    };

    for (fname, bytes_len, _net, us, report_deg) in loaded {
        let deg_str = report_deg
            .map(|d| format!("deg={d:.2}"))
            .unwrap_or_else(|| "deg=n/a".to_string());
        rows.push(Row {
            artifact: fname,
            format: "FPINST02",
            bytes: bytes_len,
            metric: format!("{deg_str} {iso_badge}"),
            us_per_eval: Some(us),
            status: if iso_ok { "PASS" } else { "FAIL" },
        });
    }
}

fn print_scoreboard(rows: &[Row]) {
    let w_art = rows.iter().map(|r| r.artifact.len()).max().unwrap_or(8).max(8);
    let w_fmt = 8usize;
    let w_bytes = 9usize;
    let w_met = rows.iter().map(|r| r.metric.len()).max().unwrap_or(18).max(18);
    let w_us = 8usize;
    let w_st = 6usize;

    let sep = format!(
        "+-{:-<w_art$}-+-{:-<w_fmt$}-+-{:-<w_bytes$}-+-{:-<w_met$}-+-{:-<w_us$}-+-{:-<w_st$}-+",
        "", "", "", "", "", ""
    );
    println!();
    println!("{sep}");
    println!(
        "| {:<w_art$} | {:<w_fmt$} | {:>w_bytes$} | {:<w_met$} | {:>w_us$} | {:<w_st$} |",
        "Artifact", "Format", "Bytes", "Metric / Parity", "us/eval", "Status"
    );
    println!("{sep}");
    for r in rows {
        let us_s = r
            .us_per_eval
            .map(|u| format!("{u:.3}"))
            .unwrap_or_else(|| "-".to_string());
        println!(
            "| {:<w_art$} | {:<w_fmt$} | {:>w_bytes$} | {:<w_met$} | {:>w_us$} | {:<w_st$} |",
            r.artifact, r.format, r.bytes, r.metric, us_s, r.status
        );
    }
    println!("{sep}");
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let mut rows = Vec::new();

    // 1. FPINST01 + FPINST03 pairs + any discovered `instinct_expert_*.fpinst03`.
    let mut stems = BTreeSet::new();
    for s in KNOWN_INSTINCT_STEMS {
        stems.insert(s.to_string());
    }
    for fname in list_dir_matching(&cfg.weights_dir, "instinct_expert_", ".fpinst03") {
        if let Some(stem) = fname.strip_suffix(".fpinst03") {
            stems.insert(stem.to_string());
        }
    }
    for stem in stems {
        if let Some(row) = verify_instinct_entry(&cfg.weights_dir, &stem, &cfg) {
            rows.push(row);
        }
    }

    // 2. FPFACE01 known + discovered `face_instinct_*.fpface01`.
    let mut face_files = BTreeSet::new();
    for f in KNOWN_FACE_FILES {
        face_files.insert(f.to_string());
    }
    for f in list_dir_matching(&cfg.weights_dir, "face_instinct_", ".fpface01") {
        face_files.insert(f);
    }
    for fname in face_files {
        let p = cfg.weights_dir.join(&fname);
        if let Some(row) = verify_face_file(&p, &fname, &cfg) {
            rows.push(row);
        }
    }

    // 3. FPPAE001 known + discovered `deepphase_*.fppae001`.
    let mut pae_files = BTreeSet::new();
    for f in KNOWN_PAE_FILES {
        pae_files.insert(f.to_string());
    }
    for f in list_dir_matching(&cfg.weights_dir, "deepphase_", ".fppae001") {
        pae_files.insert(f);
    }
    for fname in pae_files {
        let p = cfg.weights_dir.join(&fname);
        if let Some(row) = verify_pae_file(&p, &fname, &cfg) {
            rows.push(row);
        }
    }

    // 4. FPINST02 isolated species banks.
    verify_species_suite(&cfg, &mut rows);

    if rows.is_empty() {
        eprintln!("FAIL: zero artifacts verified");
        return ExitCode::FAILURE;
    }

    print_scoreboard(&rows);
    let passed = rows.iter().filter(|r| r.status == "PASS").count();
    let failed = rows.iter().filter(|r| r.status == "FAIL").count();
    println!("SUMMARY: {passed} PASS, {failed} FAIL");
    if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
