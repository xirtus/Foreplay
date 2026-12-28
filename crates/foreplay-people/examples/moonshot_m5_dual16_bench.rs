// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot M5 benchmark: `DualBone16` (`16 B/bone`) smallest-3 quaternion +
//! translation packing vs `Person::skin(&mats)` over 30 running frames.
//!
//! Compares BOTH raw IEEE-754 `f16` world translation AND root-relative
//! `snorm16x3` (`[-4.0, +4.0]` m, `0.122 mm` step) on `heavy_woman` and `lean_man`.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example moonshot_m5_dual16_bench -- --json

use foreplay_anatomy::pose::Affine;
use foreplay_people::dual_pack::{
    DualBone16, pack_dual16_rel_slice, pack_dual16_slice, unpack_dual16_wgsl_equivalent,
};
use foreplay_people::{Motion, Person, PersonRecipe};

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn quat_mul_vec3(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let c = cross3(qv, v);
    let t = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2]];
    let ct = cross3(qv, t);
    [
        v[0] + q[3] * t[0] + ct[0],
        v[1] + q[3] * t[1] + ct[1],
        v[2] + q[3] * t[2] + ct[2],
    ]
}

fn dual_apply_point(r: [f32; 4], d: [f32; 4], p: [f32; 3]) -> [f32; 3] {
    let c = cross3([r[0], r[1], r[2]], [d[0], d[1], d[2]]);
    let t = [
        2.0 * (r[3] * d[0] - d[3] * r[0] + c[0]),
        2.0 * (r[3] * d[1] - d[3] * r[1] + c[1]),
        2.0 * (r[3] * d[2] - d[3] * r[2] + c[2]),
    ];
    let rp = quat_mul_vec3(r, p);
    [rp[0] + t[0], rp[1] + t[1], rp[2] + t[2]]
}

/// Mirrors `foreplay-anatomy/src/skinning.rs::blend` using unpacked `(real, dual)` pairs.
fn skin_from_duals(person: &Person, mats: &[Affine], duals: &[([f32; 4], [f32; 4])]) -> Vec<[f32; 3]> {
    let mut rest = person.rest_skin();
    person.body.raise_arms(&mut rest, mats);
    let h0 = person.body.arm_raise[0].humerus;
    let f0 = person.body.arm_raise[0].radius;
    let h1 = person.body.arm_raise[1].humerus;
    let f1 = person.body.arm_raise[1].radius;

    rest.iter()
        .zip(person.body.bones.iter().zip(&person.body.weights))
        .map(|(p, (b, w))| {
            let (mut arm, mut trunk) = (0.0_f32, 0.0_f32);
            for k in 0..4 {
                if b[k] == h0 || b[k] == h1 {
                    arm += w[k];
                } else if b[k] != f0 && b[k] != f1 {
                    trunk += w[k];
                }
            }
            let flat = (arm.min(trunk) * 10.0).min(1.0);
            let round = if flat < 1.0 {
                let first = duals[b[0] as usize].0;
                let (mut r, mut d) = ([0.0_f32; 4], [0.0_f32; 4]);
                for k in 0..4 {
                    if w[k] > 0.0 {
                        let (qr, qd) = duals[b[k] as usize];
                        let s = if dot4(qr, first) < 0.0 { -w[k] } else { w[k] };
                        for a in 0..4 {
                            r[a] += qr[a] * s;
                            d[a] += qd[a] * s;
                        }
                    }
                }
                let inv_n = dot4(r, r).sqrt().max(1e-9).recip();
                let r = r.map(|v| v * inv_n);
                let d = d.map(|v| v * inv_n);
                let v = [r[0], r[1], r[2]];
                let e = [d[0], d[1], d[2]];
                let inner = cross3(v, *p);
                let swing = cross3(v, [inner[0] + r[3] * p[0], inner[1] + r[3] * p[1], inner[2] + r[3] * p[2]]);
                let side = cross3(v, e);
                [0, 1, 2].map(|a| p[a] + 2.0 * (swing[a] + r[3] * e[a] - d[3] * v[a] + side[a]))
            } else {
                [0.0; 3]
            };
            if flat <= 0.0 {
                return round;
            }
            let mut plain = [0.0_f32; 3];
            for k in 0..4 {
                if w[k] > 0.0 {
                    let (qr, qd) = duals[b[k] as usize];
                    let q = dual_apply_point(qr, qd, *p);
                    for a in 0..3 {
                        plain[a] += q[a] * w[k];
                    }
                }
            }
            [0, 1, 2].map(|a| round[a] + (plain[a] - round[a]) * flat)
        })
        .collect()
}

fn pack_unpack_snorm16q_rel(m: &Affine, root_t: [f32; 3]) -> ([f32; 4], [f32; 4]) {
    let d16 = foreplay_people::dual_pack::pack_affine_16_rel(m, root_t);
    let (_, t) = foreplay_people::dual_pack::unpack_affine_16_rel(d16, root_t);
    let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
    let q = if a + b + c > 0.0 {
        [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
    } else if a >= b && a >= c {
        [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
    } else if b >= c {
        [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
    } else {
        [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
    };
    let inv_n = dot4(q, q).sqrt().max(1e-9).recip();
    let q4 = q.map(|v| (((v * inv_n).clamp(-1.0, 1.0) * 32767.0).round() as i16) as f32 / 32767.0);
    let inv_q = dot4(q4, q4).sqrt().max(1e-9).recip();
    let r = q4.map(|v| v * inv_q);
    let [x, y, z, w] = r;
    let ht = [0.5 * t[0], 0.5 * t[1], 0.5 * t[2]];
    (
        r,
        [
            ht[0] * w + ht[1] * z - ht[2] * y,
            -ht[0] * z + ht[1] * w + ht[2] * x,
            ht[0] * y - ht[1] * x + ht[2] * w,
            -(ht[0] * x + ht[1] * y + ht[2] * z),
        ],
    )
}

fn pct(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn fmt_f32(v: f32, dp: usize) -> String {
    if v.is_finite() {
        format!("{v:.dp$}")
    } else {
        "null".to_string()
    }
}

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    const N_PEOPLE_REF: usize = 100;
    const N_FRAMES: usize = 30;
    const LEGACY_BYTES_100P: usize = 30_636_800;
    let dt = 1.0_f32 / 60.0;

    let heavy_woman = Person::new(&PersonRecipe::woman(0, 1.65, 98.0)).expect("heavy_woman");
    let lean_man = Person::new(&PersonRecipe::man(1, 1.80, 72.0)).expect("lean_man");
    let subjects = [("heavy_woman", &heavy_woman), ("lean_man", &lean_man)];
    let n_bones = heavy_woman.anatomy.bones().len();

    let mut raw_f16_errs_mm: Vec<f32> = Vec::new();
    let mut rel_snorm16_errs_mm: Vec<f32> = Vec::new();
    let mut q16_errs_mm: Vec<f32> = Vec::new();
    let mut raw_f16_max_mm = 0.0_f32;
    let mut rel_snorm16_max_mm = 0.0_f32;
    let mut q16_max_mm = 0.0_f32;
    let mut rel_rms_sq_sum = 0.0_f64;
    let mut q16_rms_sq_sum = 0.0_f64;
    let mut rel_count = 0usize;

    let mut packed_raw = vec![DualBone16::default(); n_bones];
    let mut packed_rel = vec![DualBone16::default(); n_bones];

    for (_name, person) in subjects {
        for frame in 0..N_FRAMES {
            let t = frame as f32 * dt;
            let mut pose = Motion::Run.pose(&person.anatomy, t);
            // Match flesh_100p_bench running translation (reaches ~1.5..3.0 m range where raw f16 degrades).
            pose.root_translation[2] += 3.0 * t;
            let mats = person.bone_matrices(&pose).expect("bone_matrices");
            let want = person.skin(&mats);

            // Root origin: bone 0 translation (keeps all bones tightly inside [-2, +2] m).
            let root_t = [mats[0][0][3], mats[0][1][3], mats[0][2][3]];

            // Raw IEEE-754 f16 mode
            pack_dual16_slice(&mats, &mut packed_raw);
            let duals_raw: Vec<_> = packed_raw
                .iter()
                .map(|&d| unpack_dual16_wgsl_equivalent(d, [0.0; 3]))
                .collect();
            let got_raw = skin_from_duals(person, &mats, &duals_raw);

            // Root-relative snorm16x3 mode
            pack_dual16_rel_slice(&mats, root_t, &mut packed_rel);
            let duals_rel: Vec<_> = packed_rel
                .iter()
                .map(|&d| unpack_dual16_wgsl_equivalent(d, root_t))
                .collect();
            let got_rel = skin_from_duals(person, &mats, &duals_rel);
            let duals_q16: Vec<_> = mats.iter().map(|m| pack_unpack_snorm16q_rel(m, root_t)).collect();
            let got_q16 = skin_from_duals(person, &mats, &duals_q16);

            for i in 0..want.len() {
                let dr = [
                    got_raw[i][0] - want[i][0],
                    got_raw[i][1] - want[i][1],
                    got_raw[i][2] - want[i][2],
                ];
                let er = dot3(dr, dr).sqrt() * 1000.0;
                raw_f16_max_mm = raw_f16_max_mm.max(er);
                raw_f16_errs_mm.push(er);

                let dl = [
                    got_rel[i][0] - want[i][0],
                    got_rel[i][1] - want[i][1],
                    got_rel[i][2] - want[i][2],
                ];
                let el = dot3(dl, dl).sqrt() * 1000.0;
                rel_snorm16_max_mm = rel_snorm16_max_mm.max(el);
                rel_rms_sq_sum += f64::from(el) * f64::from(el);
                rel_count += 1;
                rel_snorm16_errs_mm.push(el);

                let dq = [
                    got_q16[i][0] - want[i][0],
                    got_q16[i][1] - want[i][1],
                    got_q16[i][2] - want[i][2],
                ];
                let eq = dot3(dq, dq).sqrt() * 1000.0;
                q16_max_mm = q16_max_mm.max(eq);
                q16_rms_sq_sum += f64::from(eq) * f64::from(eq);
                q16_errs_mm.push(eq);
            }
        }
    }

    raw_f16_errs_mm.sort_by(f32::total_cmp);
    rel_snorm16_errs_mm.sort_by(f32::total_cmp);
    q16_errs_mm.sort_by(f32::total_cmp);
    let raw_p99_mm = pct(&raw_f16_errs_mm, 0.99);
    let rel_p99_mm = pct(&rel_snorm16_errs_mm, 0.99);
    let rel_rms_mm = (rel_rms_sq_sum / rel_count.max(1) as f64).sqrt() as f32;
    let q16_p99_mm = pct(&q16_errs_mm, 0.99);
    let q16_rms_mm = (q16_rms_sq_sum / rel_count.max(1) as f64).sqrt() as f32;

    let dual32_bytes_100p = N_PEOPLE_REF * n_bones * 32;
    let upload_bytes_100p = N_PEOPLE_REF * n_bones * size_of::<DualBone16>() + N_PEOPLE_REF * 12;
    let upload_reduction_vs_32b = dual32_bytes_100p as f64 / upload_bytes_100p as f64;
    let upload_reduction_vs_legacy = LEGACY_BYTES_100P as f64 / upload_bytes_100p as f64;
    let verdict_sm3 = if rel_snorm16_max_mm < 0.5 && upload_reduction_vs_32b >= 1.9 { "GO" } else { "NO-GO" };
    let verdict = if q16_max_mm < 0.5 && upload_reduction_vs_32b >= 1.9 { "GO" } else { "NO-GO" };

    if emit_json {
        println!(
            "{{\n\
  \"moonshot\": \"M5_DualBone16\",\n\
  \"n_people_ref\": {N_PEOPLE_REF},\n\
  \"n_bones\": {n_bones},\n\
  \"n_frames\": {N_FRAMES},\n\
  \"bytes_per_bone\": {},\n\
  \"upload_bytes_100p\": {upload_bytes_100p},\n\
  \"dual32_bytes_100p\": {dual32_bytes_100p},\n\
  \"legacy_bytes_100p\": {LEGACY_BYTES_100P},\n\
  \"upload_reduction_vs_32b\": {},\n\
  \"upload_reduction_vs_legacy\": {},\n\
  \"raw_f16_max_err_mm\": {},\n\
  \"raw_f16_p99_err_mm\": {},\n\
  \"rel_snorm16_max_err_mm\": {},\n\
  \"rel_snorm16_rms_err_mm\": {},\n\
  \"p99_err_mm\": {},\n\
  \"sm3_verdict\": \"{verdict_sm3}\",\n\
  \"snorm16q_rel_max_err_mm\": {},\n\
  \"snorm16q_rel_p99_err_mm\": {},\n\
  \"snorm16q_rel_rms_err_mm\": {},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            size_of::<DualBone16>(),
            fmt_f32(upload_reduction_vs_32b as f32, 4),
            fmt_f32(upload_reduction_vs_legacy as f32, 2),
            fmt_f32(raw_f16_max_mm, 4),
            fmt_f32(raw_p99_mm, 4),
            fmt_f32(rel_snorm16_max_mm, 4),
            fmt_f32(rel_rms_mm, 4),
            fmt_f32(rel_p99_mm, 4),
            fmt_f32(q16_max_mm, 4),
            fmt_f32(q16_p99_mm, 4),
            fmt_f32(q16_rms_mm, 4),
        );
    } else {
        println!(
            "moonshot_m5_dual16_bench | bones={n_bones} frames={N_FRAMES} (heavy_woman + lean_man)\n\
             upload_bytes_100p:   {upload_bytes_100p} B vs DualBone32 {dual32_bytes_100p} B ({upload_reduction_vs_32b:.3}x) vs legacy {LEGACY_BYTES_100P} B ({upload_reduction_vs_legacy:.1}x)\n\
             raw_f16 err (mm):    max={raw_f16_max_mm:.4}  p99={raw_p99_mm:.4}\n\
             rel_snorm16 err(mm): max={rel_snorm16_max_mm:.4}  p99={rel_p99_mm:.4}  rms={rel_rms_mm:.4}\n\
             verdict: {verdict}"
        );
    }
}
