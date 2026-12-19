//! uw5-rocks: parity of the live build's rocks with the transformed upstream
//! modules (`tools/live/rocks.mjs`): live `islandHeight` (continental wear +
//! tidal-cave inlet), `buildRockGeometry` / `buildForegroundRock`
//! (`weatherBasalt`, `basaltNormals`), the outcrop crags and contact.mjs
//! `bakeContactStrip`. Same format and tolerances as `tests/live.rs`.
#![allow(dead_code)]
use foreplay_ultrawater::build::Build;
use foreplay_ultrawater::scene::island_height::{island_height_live, unweathered_height};
use foreplay_ultrawater::scene::terrain::{crags, rocks, valley};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw5-rocks")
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
fn live_island_height_matches_upstream() {
    let want = f64s("island.heights.f64");
    let (mut exact, mut worst) = (0usize, 0.0f64);
    let mut differs_from_src = 0usize;
    for p in want.chunks_exact(3) {
        let got = island_height_live(p[0], p[1]);
        if got.to_bits() == p[2].to_bits() {
            exact += 1;
        }
        worst = worst.max(rel(got, p[2]));
        if (unweathered_height(p[0], p[1]) - p[2]).abs() > 1e-6 {
            differs_from_src += 1;
        }
    }
    eprintln!("live islandHeight: {exact}/{} bit-exact, worst rel {worst:.1e}; {differs_from_src} points differ from src", want.len() / 3);
    assert!(worst <= 1e-9, "live islandHeight off by {worst:e}");
    assert!(differs_from_src > 100, "the live inlet and wear must change the surface");
}

#[test]
fn live_rock_meshes_match_upstream() {
    for (name, mesh) in [("rock", rocks::build_rock_geometry_for(19, false, false, Build::Live)), ("fore", rocks::build_foreground_rock_for(Build::Live))] {
        let bit = check_mesh(name, &mesh.positions, &mesh.normals, &mesh.colors, &mesh.indices);
        eprintln!("{name} mesh bit-identical: {bit}");
    }
}

#[test]
fn live_crags_match_upstream() {
    let t = valley::build_valley();
    let h = |x: f64, z: f64| t.height.height_at(x, z);
    let c = crags::build_crags_for(&h, Build::Live);
    let bit = check_mesh("crags", &c.positions, &c.normals, &c.colors, &c.indices);
    let tiles: Vec<f32> = c.tiles.iter().flat_map(|q| [q.first_index as f32, q.index_count as f32, q.bounds[0], q.bounds[1], q.bounds[2], q.bounds[3], q.bounds[4], q.bounds[5]]).collect();
    check_big("crags.tiles", &tiles);
    let anchors: Vec<f32> = c.anchors.iter().flat_map(|a| [a.x, a.y, a.z, a.yaw, a.size, a.height].map(|v| v as f32)).collect();
    check_big("crags.anchors", &anchors);
    assert_eq!((c.positions.len() / 3).to_string(), m("crags.vertices"));
    // The live wall visibility bake fits these crags.
    assert_eq!((c.colors.len()).div_ceil(6).to_string(), m("visibility.walls"));
    eprintln!("live crags bit-identical: {bit}");
}

#[test]
fn live_contact_strip_matches_upstream() {
    use foreplay_ultrawater::scene::{contact, pebbles, wrack};
    let h = |x: f64, z: f64| unweathered_height(x, z);
    let mut f1 = vec![0f32; 5 * 256 * 256 * 4];
    let mut f2 = vec![0f32; 5 * 256 * 256 * 4];
    let p = pebbles::build_pebbles(&h, false, Some(&mut f1));
    let w = wrack::build_wrack(&h, Some(&mut f2));
    let data = contact::bake_contact_strip(&[(&p.positions, &p.indices), (&w.positions, &w.indices)], &h);
    let bit = check_big("contact", &data);
    let lit = data.iter().filter(|&&v| v > 0.0).count();
    eprintln!("contact strip bit-identical: {bit}, {lit} texels");
    assert!(lit > 1000);
}
