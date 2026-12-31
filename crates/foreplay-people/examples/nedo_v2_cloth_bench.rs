// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `#1070` Real trained `NEDO0001` cloth optimizer benchmark on a real `foreplay-people` garment.
//!
//! Verifies the `NEDO0001` header/payload/finiteness via `savile::nedo::NedoNet::from_bytes`
//! (`savile` is aliased as `foreplay-drape` in this workspace), dresses a real `Person` with
//! `closet::garment` via `Dressed::wear_loose`, and measures:
//! - steady-state `NedoNet::forward_into` + `NedoScratch` latency (`p50`/`p99` ms/iter),
//! - closed-loop `nedo_step` solve latency (`p50`/`p99` ms/iter and ms/frame),
//! - potential energy drop (`E0 -> Ef`), body immutability (`body_bit_exact`), finiteness,
//!   stretch, and exact self-intersection `crossings` (`0`).
//!
//! If `--weights <path>` does not exist, exits `0` gracefully with JSON
//! `"status": "skipped_missing_weights"` so CI never breaks.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example nedo_v2_cloth_bench -- \
//!     [--weights <path>] [--garment <name>] [--edge <m>] [--frames <N>] [--rounds <N>] \
//!     [--fwd-iters <N>] [--json]

use bevy_math::Vec3;
use foreplay_drape::Body;
use foreplay_drape::nedo::{
    DEFAULT_INITIAL_SCALE, DatConfig, MeshGraph, NEDO_DEPTH, NEDO_HEADER_BYTES, NEDO_IN_FEATURES,
    NEDO_OUT_FEATURES, NEDO_PARAM_COUNT, NEDO_WEIGHTS_BYTES, NEDO_WEIGHTS_MAGIC,
    NEDO_WEIGHTS_VERSION, NEDO_WIDTH, NedoHistory, NedoNet, NedoScratch, energy_and_grad,
    hinge_normals, nedo_step, predicted_positions,
};
use foreplay_people::closet::garment;
use foreplay_people::{Dressed, Person, PersonRecipe};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

const DEFAULT_WEIGHTS_PATH: &str =
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/amok/dec27-overhaul/artifacts/nedo_weights_v2.bin";
const DEFAULT_GARMENT: &str = "t-shirt";
const DEFAULT_EDGE_M: f32 = 0.030;
const DEFAULT_FRAMES: usize = 6;
const DEFAULT_ROUNDS: usize = 8;
const DEFAULT_FWD_WARMUP: usize = 5;
const DEFAULT_FWD_ITERS: usize = 40;
const DT: f32 = 1.0 / 60.0;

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

fn verify_nedo_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < NEDO_HEADER_BYTES {
        return Err(format!(
            "header truncated: got {} bytes, expected >= {NEDO_HEADER_BYTES}",
            bytes.len()
        ));
    }
    if bytes[0..8] != NEDO_WEIGHTS_MAGIC {
        return Err("invalid NEDO0001 magic header".to_string());
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let version = read_u32(8);
    let param_count = read_u32(12) as usize;
    let in_dim = read_u32(16) as usize;
    let width = read_u32(20) as usize;
    let out_dim = read_u32(24) as usize;
    let depth = read_u32(28) as usize;
    if version != NEDO_WEIGHTS_VERSION {
        return Err(format!("unsupported version {version} (expected {NEDO_WEIGHTS_VERSION})"));
    }
    if param_count != NEDO_PARAM_COUNT {
        return Err(format!("param_count mismatch: {param_count} (expected {NEDO_PARAM_COUNT})"));
    }
    if in_dim != NEDO_IN_FEATURES {
        return Err(format!("input_dim mismatch: {in_dim} (expected {NEDO_IN_FEATURES})"));
    }
    if width != NEDO_WIDTH {
        return Err(format!("hidden_dim mismatch: {width} (expected {NEDO_WIDTH})"));
    }
    if out_dim != NEDO_OUT_FEATURES {
        return Err(format!("output_dim mismatch: {out_dim} (expected {NEDO_OUT_FEATURES})"));
    }
    if depth != NEDO_DEPTH {
        return Err(format!("depth mismatch: {depth} (expected {NEDO_DEPTH})"));
    }
    if bytes.len() != NEDO_WEIGHTS_BYTES {
        return Err(format!(
            "payload length mismatch: got {} bytes, expected {NEDO_WEIGHTS_BYTES}",
            bytes.len()
        ));
    }
    Ok(())
}

fn main() {
    let mut weights_path = DEFAULT_WEIGHTS_PATH.to_string();
    let mut garment_name = DEFAULT_GARMENT.to_string();
    let mut edge_m = DEFAULT_EDGE_M;
    let mut frames = DEFAULT_FRAMES;
    let mut rounds = DEFAULT_ROUNDS;
    let mut fwd_iters = DEFAULT_FWD_ITERS;
    let mut emit_json = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => emit_json = true,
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
            "--frames" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("--frames requires an integer >= 1");
                    std::process::exit(2);
                });
                frames = parse_usize_flag("--frames", &raw);
            }
            s if s.starts_with("--frames=") => {
                frames = parse_usize_flag("--frames", &s["--frames=".len()..]);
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
            "--fwd-iters" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("--fwd-iters requires an integer >= 1");
                    std::process::exit(2);
                });
                fwd_iters = parse_usize_flag("--fwd-iters", &raw);
            }
            s if s.starts_with("--fwd-iters=") => {
                fwd_iters = parse_usize_flag("--fwd-iters", &s["--fwd-iters=".len()..]);
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
    }

    let path = Path::new(&weights_path);
    if !path.exists() {
        let esc_path = json_escape(&weights_path);
        println!(
            "{{\n  \"probe\": \"nedo_v2_cloth_bench\",\n  \"status\": \"skipped_missing_weights\",\n  \"weights_path\": \"{esc_path}\"\n}}"
        );
        return;
    }

    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("failed to read weights from {weights_path}: {e}");
        std::process::exit(1);
    });
    if let Err(msg) = verify_nedo_header(&bytes) {
        eprintln!("weights header check failed for {weights_path}: {msg}");
        std::process::exit(1);
    }
    let net = NedoNet::from_bytes(&bytes).unwrap_or_else(|e| {
        eprintln!("NedoNet::from_bytes failed: {e}");
        std::process::exit(1);
    });
    let weights_slice = net.as_flat_weights();
    let weights_finite =
        net.param_count() == NEDO_PARAM_COUNT && weights_slice.iter().all(|w| w.is_finite());
    let mut weight_min = f32::INFINITY;
    let mut weight_max = f32::NEG_INFINITY;
    let mut weight_sq_sum = 0.0f64;
    for &w in weights_slice {
        if w < weight_min {
            weight_min = w;
        }
        if w > weight_max {
            weight_max = w;
        }
        weight_sq_sum += f64::from(w) * f64::from(w);
    }
    let weight_l2_norm = weight_sq_sum.sqrt();
    if !weights_finite {
        eprintln!("loaded weights contain non-finite parameter");
        std::process::exit(1);
    }

    // Build a real foreplay-people person and dress them via Dressed::wear_loose.
    let person = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).expect("person");
    let mut dressed = Dressed::new(&person).expect("dressed");
    let item = garment(&garment_name).unwrap_or_else(|| {
        eprintln!("unknown closet garment: {garment_name}");
        std::process::exit(2);
    });
    let mut design = item.design;
    design.edge = edge_m;
    dressed.wear_loose(&design, &item.fabric);

    let body_skin = dressed.skin().to_vec();
    let body_tris = dressed.body_tris().to_vec();
    let body = Body {
        from: body_skin.clone(),
        to: body_skin.clone(),
        tris: body_tris,
    };

    let n_verts = dressed.cloth.at.len();
    let n_tris = dressed.cloth.tris.len();
    let initial_crossings = dressed.cloth.crossings();
    let graph = MeshGraph::from_cloth(&dressed.cloth);
    let n_comp = graph.num_components();
    let pinned: Vec<bool> = dressed.cloth.light.iter().map(|&l| l <= 0.0).collect();

    // 1. Micro-benchmark NedoNet::forward_into reusing NedoScratch (zero hot-loop allocations).
    let y_pred = predicted_positions(&dressed.cloth, DT);
    let frozen_normals = hinge_normals(&dressed.cloth, &dressed.cloth.at);
    let mut grad = vec![Vec3::ZERO; n_verts];
    let _e_probe = energy_and_grad(
        &dressed.cloth,
        &dressed.cloth.at,
        &y_pred,
        DT,
        &frozen_normals,
        &mut grad,
    );
    let mut fwd_scratch = NedoScratch::new();
    let mut fwd_moves = vec![Vec3::ZERO; n_verts];
    let mut fwd_history = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
    let init_log_scale = DEFAULT_INITIAL_SCALE.max(f32::MIN_POSITIVE).ln();

    for _ in 0..DEFAULT_FWD_WARMUP {
        fwd_history.log_scale.fill(Vec3::splat(init_log_scale));
        net.forward_into(
            &grad,
            &mut fwd_history,
            &pinned,
            &graph,
            &mut fwd_scratch,
            &mut fwd_moves,
        );
    }
    let mut fwd_ms_samples = Vec::with_capacity(fwd_iters);
    let mut fwd_alpha_last = f32::NAN;
    let mut fwd_finite = true;
    for _ in 0..fwd_iters {
        fwd_history.log_scale.fill(Vec3::splat(init_log_scale));
        let t0 = Instant::now();
        net.forward_into(
            &grad,
            &mut fwd_history,
            &pinned,
            &graph,
            &mut fwd_scratch,
            &mut fwd_moves,
        );
        fwd_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        if let Some(&a) = fwd_scratch.alpha.first() {
            fwd_alpha_last = a;
        }
        if !fwd_moves.iter().all(|v| v.is_finite()) {
            fwd_finite = false;
        }
    }
    let fwd_p50_ms = percentile_f64(&mut fwd_ms_samples, 0.50);
    let fwd_p99_ms = percentile_f64(&mut fwd_ms_samples, 0.99);
    let fwd_mean_ms = fwd_ms_samples.iter().sum::<f64>() / fwd_ms_samples.len().max(1) as f64;

    // 2. Closed-loop nedo_step solve (reset_log_scale mode matching nedo_v2_t4_metrics.json).
    let cfg = DatConfig::default();
    let mut solve_history = NedoHistory::zeros(n_verts, n_comp, DEFAULT_INITIAL_SCALE);
    let mut solve_frame_ms = Vec::with_capacity(frames);
    let mut solve_iter_ms = Vec::with_capacity(frames);
    let mut e0 = f64::NAN;
    let mut ef = f64::NAN;
    let mut max_ef = f64::NEG_INFINITY;
    let mut max_crossings = initial_crossings;
    let mut total_body_clamped = 0usize;
    let mut total_body_pushed = 0usize;
    let mut total_cloth_clamped = 0usize;
    let mut min_cloth_step_frac = 1.0f64;
    let mut solve_all_finite = true;
    let mut body_bit_exact = true;

    for f in 0..frames {
        // v2 trained with carry_log_scale = false; reset per-component log_scale each frame.
        solve_history.log_scale.fill(Vec3::splat(init_log_scale));
        let t0 = Instant::now();
        let rep = nedo_step(
            &mut dressed.cloth,
            &body,
            DT,
            rounds,
            &net,
            &mut solve_history,
            cfg,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        solve_frame_ms.push(ms);
        solve_iter_ms.push(ms / rounds as f64);

        if f == 0 {
            e0 = rep.initial_energy;
        }
        ef = rep.final_energy;
        if rep.final_energy.is_finite() && rep.final_energy > max_ef {
            max_ef = rep.final_energy;
        }
        if !rep.initial_energy.is_finite() || !rep.final_energy.is_finite() {
            solve_all_finite = false;
        }
        total_body_clamped += rep.body_clamped;
        total_body_pushed += rep.body_pushed;
        total_cloth_clamped += rep.cloth_clamped;
        if rep.min_cloth_step_frac < min_cloth_step_frac {
            min_cloth_step_frac = rep.min_cloth_step_frac;
        }

        let cross = dressed.cloth.crossings();
        if cross > max_crossings {
            max_crossings = cross;
        }
        if !dressed.cloth.at.iter().all(|p| p.is_finite())
            || !dressed.cloth.speed.iter().all(|v| v.is_finite())
        {
            solve_all_finite = false;
        }
        if body.from != body_skin || body.to != body_skin {
            body_bit_exact = false;
        }
    }

    let final_crossings = dressed.cloth.crossings();
    let [stretch_mean, stretch_max] = dressed.cloth.stretch();
    let solve_frame_p50_ms = percentile_f64(&mut solve_frame_ms, 0.50);
    let solve_frame_p99_ms = percentile_f64(&mut solve_frame_ms, 0.99);
    let solve_iter_p50_ms = percentile_f64(&mut solve_iter_ms, 0.50);
    let solve_iter_p99_ms = percentile_f64(&mut solve_iter_ms, 0.99);
    let energy_drop_pct = if e0.is_finite() && ef.is_finite() && e0 > 0.0 {
        (e0 - ef) / e0 * 100.0
    } else {
        f64::NAN
    };
    let all_finite = weights_finite && fwd_finite && solve_all_finite;
    let verdict = if all_finite
        && body_bit_exact
        && max_crossings == 0
        && final_crossings == 0
        && energy_drop_pct.is_finite()
        && energy_drop_pct > 0.0
    {
        "GO"
    } else {
        "NO_GO"
    };

    let esc_path = json_escape(&weights_path);
    let esc_garment = json_escape(&garment_name);
    let esc_cloth = json_escape(item.cloth);
    let w_min_s = fmt_f32(weight_min, 6);
    let w_max_s = fmt_f32(weight_max, 6);
    let w_l2_s = fmt_f64(weight_l2_norm, 6);
    let fwd_p50_s = fmt_f64(fwd_p50_ms, 3);
    let fwd_p99_s = fmt_f64(fwd_p99_ms, 3);
    let fwd_mean_s = fmt_f64(fwd_mean_ms, 3);
    let fwd_alpha_s = fmt_f32(fwd_alpha_last, 6);
    let solve_fp50_s = fmt_f64(solve_frame_p50_ms, 3);
    let solve_fp99_s = fmt_f64(solve_frame_p99_ms, 3);
    let solve_ip50_s = fmt_f64(solve_iter_p50_ms, 3);
    let solve_ip99_s = fmt_f64(solve_iter_p99_ms, 3);
    let e0_s = fmt_f64(e0, 4);
    let ef_s = fmt_f64(ef, 4);
    let max_ef_s = fmt_f64(max_ef, 4);
    let drop_s = fmt_f64(energy_drop_pct, 2);
    let min_frac_s = fmt_f64(min_cloth_step_frac, 4);
    let str_mean_s = fmt_f32(stretch_mean, 4);
    let str_max_s = fmt_f32(stretch_max, 4);

    if emit_json {
        println!(
            "{{\n\
  \"probe\": \"nedo_v2_cloth_bench\",\n\
  \"status\": \"ok\",\n\
  \"weights_path\": \"{esc_path}\",\n\
  \"weights_bytes\": {},\n\
  \"param_count\": {},\n\
  \"weights_finite\": {weights_finite},\n\
  \"weight_min\": {w_min_s},\n\
  \"weight_max\": {w_max_s},\n\
  \"weight_l2_norm\": {w_l2_s},\n\
  \"garment\": \"{esc_garment}\",\n\
  \"fabric_cloth\": \"{esc_cloth}\",\n\
  \"edge_m\": {},\n\
  \"verts\": {n_verts},\n\
  \"tris\": {n_tris},\n\
  \"components\": {n_comp},\n\
  \"body_tris\": {},\n\
  \"mode\": \"reset_log_scale\",\n\
  \"dt\": {},\n\
  \"frames\": {frames},\n\
  \"rounds_per_frame\": {rounds},\n\
  \"fwd_warmup\": {DEFAULT_FWD_WARMUP},\n\
  \"fwd_iters\": {fwd_iters},\n\
  \"fwd_p50_ms_per_iter\": {fwd_p50_s},\n\
  \"fwd_p99_ms_per_iter\": {fwd_p99_s},\n\
  \"fwd_mean_ms_per_iter\": {fwd_mean_s},\n\
  \"fwd_alpha_last\": {fwd_alpha_s},\n\
  \"solve_frame_p50_ms\": {solve_fp50_s},\n\
  \"solve_frame_p99_ms\": {solve_fp99_s},\n\
  \"solve_iter_p50_ms\": {solve_ip50_s},\n\
  \"solve_iter_p99_ms\": {solve_ip99_s},\n\
  \"initial_energy\": {e0_s},\n\
  \"final_energy\": {ef_s},\n\
  \"max_frame_energy\": {max_ef_s},\n\
  \"energy_drop_pct\": {drop_s},\n\
  \"initial_crossings\": {initial_crossings},\n\
  \"max_crossings\": {max_crossings},\n\
  \"crossings\": {final_crossings},\n\
  \"body_clamped\": {total_body_clamped},\n\
  \"body_pushed\": {total_body_pushed},\n\
  \"cloth_clamped\": {total_cloth_clamped},\n\
  \"min_cloth_step_frac\": {min_frac_s},\n\
  \"stretch_mean\": {str_mean_s},\n\
  \"stretch_max\": {str_max_s},\n\
  \"body_bit_exact\": {body_bit_exact},\n\
  \"all_finite\": {all_finite},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            bytes.len(),
            net.param_count(),
            fmt_f32(edge_m, 4),
            body.tris.len(),
            fmt_f32(DT, 6),
        );
    } else {
        println!(
            "nedo_v2_cloth_bench | {weights_path} ({} B, {} params, finite={weights_finite})\n\
             garment={garment_name} ({}) edge={edge_m:.3} m | {n_verts} v, {n_tris} t, {n_comp} comp, {} body tris\n\
             weights: min={w_min_s} max={w_max_s} l2={w_l2_s}\n\
             forward_into ({fwd_iters} iters, {DEFAULT_FWD_WARMUP} warmup): p50={fwd_p50_s} ms/iter p99={fwd_p99_s} ms/iter mean={fwd_mean_s} ms/iter alpha={fwd_alpha_s}\n\
             solve ({frames}f x {rounds}r, reset_log_scale): frame p50={solve_fp50_s} ms p99={solve_fp99_s} ms | iter p50={solve_ip50_s} ms p99={solve_ip99_s} ms\n\
             energy: E0={e0_s} -> Ef={ef_s} (max={max_ef_s}, drop={drop_s}%) | crossings: init={initial_crossings} max={max_crossings} final={final_crossings}\n\
             contacts: body_clamped={total_body_clamped} body_pushed={total_body_pushed} cloth_clamped={total_cloth_clamped} min_frac={min_frac_s} | stretch=({str_mean_s}, {str_max_s})\n\
             body_bit_exact={body_bit_exact} all_finite={all_finite} verdict={verdict}",
            bytes.len(),
            net.param_count(),
            item.cloth,
            body.tris.len(),
        );
    }
}
