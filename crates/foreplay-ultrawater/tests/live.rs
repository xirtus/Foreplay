//! Parity of the live build's CPU builders (worker uw4-live) with the
#![allow(dead_code)]
//! transformed upstream modules (`tools/live/fixtures.mjs`, which runs
//! `tools/live/transform.mjs`): shoal fish + squid meshes, `sampleShoal`,
//! `squidPose` and the reef garden (`reef.garden`). Same format and
//! tolerances as `tests/props.rs`.
use foreplay_ultrawater::build::Build;
use foreplay_ultrawater::scene::island_height::island_height;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw4-live")
}
fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn f32s(name: &str) -> Vec<f32> {
    bytes(name).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn f64s(name: &str) -> Vec<f64> {
    bytes(name).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}
fn manifest() -> &'static HashMap<String, String> {
    static M: OnceLock<HashMap<String, String>> = OnceLock::new();
    M.get_or_init(|| {
        String::from_utf8(bytes("manifest.txt"))
            .unwrap()
            .lines()
            .filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_string(), v.to_string())))
            .collect()
    })
}
fn m(key: &str) -> &'static str {
    manifest().get(key).unwrap_or_else(|| panic!("manifest has no {key}"))
}
fn fnv(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
fn fnv_f32(a: &[f32]) -> String {
    fnv(a.iter().flat_map(|v| v.to_le_bytes()))
}
fn fnv_u32(a: &[u32]) -> String {
    fnv(a.iter().flat_map(|v| v.to_le_bytes()))
}
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

/// Compare a Rust array with the hashed + strided upstream fixture `name`.
/// Returns whether the whole array is bit-identical.
fn check_big(name: &str, ours: &[f32]) -> bool {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    let want_sum: f64 = m(&format!("{name}.sum")).parse().unwrap();
    assert_eq!(ours.len(), len, "{name} length");
    let samples = f32s(&format!("{name}.f32"));
    let (mut exact, mut worst, mut worst_at) = (0usize, 0.0f64, 0usize);
    for (n, &want) in samples.iter().enumerate() {
        let got = ours[n * stride];
        if got.to_bits() == want.to_bits() {
            exact += 1;
            continue;
        }
        let err = rel(got as f64, want as f64);
        if err > worst {
            worst = err;
            worst_at = n * stride;
        }
    }
    let sum: f64 = ours.iter().map(|&v| v as f64).sum();
    let bit = fnv_f32(ours) == m(&format!("{name}.fnv"));
    eprintln!("{name}: {exact}/{} samples bit-exact, worst rel {worst:.1e}, bit-identical: {bit}", samples.len());
    assert!(worst <= 1e-4, "{name}: sample {worst_at} off by {worst:e} (ours {}, upstream {})", ours[worst_at], samples[worst_at / stride]);
    assert!(rel(sum, want_sum) <= 1e-5, "{name}: sum {sum} vs {want_sum}");
    bit
}
fn check_indices(name: &str, ours: &[u32]) {
    assert_eq!(ours.len().to_string(), m(&format!("{name}.len")), "{name} length");
    assert_eq!(fnv_u32(ours), m(&format!("{name}.fnv")), "{name} differ");
}
fn check_mesh(name: &str, positions: &[f32], normals: &[f32], colors: &[f32], indices: &[u32]) -> bool {
    check_indices(&format!("{name}.indices"), indices);
    check_big(&format!("{name}.positions"), positions) & check_big(&format!("{name}.normals"), normals) & check_big(&format!("{name}.colors"), colors)
}

#[test]
fn live_fish_and_squid_match_upstream() {
    use foreplay_ultrawater::scene::shoal::{COUNT, SCHOOLS};
    use foreplay_ultrawater::scene::shoal_live::{build_fish, build_squid, sample_shoal, squid_pose};
    let fish = build_fish();
    assert!(check_big("fish.vertices", &fish.vertices), "live fish mesh must be bit-identical");
    check_indices("fish.indices", &fish.indices.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let squid = build_squid();
    assert!(check_big("squid.vertices", &squid.vertices), "squid mesh must be bit-identical");
    check_indices("squid.indices", &squid.indices.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let poses = f32s("squid.poses.f32");
    for (k, t) in [0.0, 1.65, 3.7, 123.45, 5000.25].iter().enumerate() {
        let p = squid_pose(*t);
        for d in 0..8 {
            assert!(rel(p[d] as f64, poses[k * 8 + d] as f64) <= 1e-6, "squid pose t={t} [{d}]: {} vs {}", p[d], poses[k * 8 + d]);
        }
    }
    let mut data = vec![0.0f32; COUNT * 8];
    let mut bit = true;
    for (k, school) in SCHOOLS.iter().enumerate() {
        for t in ["0", "3.7", "123.45", "5000.25"] {
            sample_shoal(school, t.parse().unwrap(), &mut data, true);
            let want = f32s(&format!("shoal.{k}.{t}.f32"));
            for (i, (&g, &w)) in data.iter().zip(&want).enumerate() {
                bit &= g.to_bits() == w.to_bits();
                assert!(rel(g as f64, w as f64) <= 1e-5, "school {k} t={t} [{i}]: {g} vs {w}");
            }
        }
    }
    eprintln!("live shoal instances bit-identical: {bit}");
}

#[test]
fn live_reef_garden_matches_upstream() {
    use foreplay_ultrawater::scene::reef::build_reef_for;
    let (reef, garden) = build_reef_for(&island_height, true, Build::Live);
    check_indices("reef.indices", &reef.indices);
    check_big("reef.positions", &reef.positions);
    let g = garden.expect("live reef has a garden");
    check_indices("garden.indices", &g.indices);
    let bit = check_big("garden.positions", &g.positions) & check_big("garden.normals", &g.normals) & check_big("garden.colors", &g.colors);
    eprintln!("reef garden bit-identical: {bit}");
}
