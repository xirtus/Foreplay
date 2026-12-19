//! uw5-surf: parity of the live surf's CPU halves with the transformed
//! upstream modules (`tools/live/surf-fixtures.mjs`): `JetWake.update` with
//! the hull water fit (`jetWater`), OceanSurface `curlTiles` /
//! `selectCurlRange` / `foldIndices`, and the live Spray `sampleEmitters`.
use foreplay_ultrawater::engine::mat4::Mat4;
use foreplay_ultrawater::water::ocean_surface::{curl_tiles, fold_indices, select_curl_range, ShoreCpu};
use foreplay_ultrawater::water::shore_map::bake_island_shore;
use foreplay_ultrawater::water::spray::sample_emitters_for;
use foreplay_ultrawater::water::water_shared::{new_slab, HullWater, JetWake, LIVE_WATER_FLOATS, WAKE_FLOATS, WAKE_OFFSET};
use std::collections::HashMap;
use std::path::PathBuf;

fn bytes(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw5-surf").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn f32s(name: &str) -> Vec<f32> {
    bytes(name).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn f64s(name: &str) -> Vec<f64> {
    bytes(name).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}
fn manifest() -> HashMap<String, String> {
    String::from_utf8(bytes("manifest.txt")).unwrap().lines().filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.into(), v.into()))).collect()
}
fn fnv(b: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[test]
fn live_jet_wake_matches_node() {
    let m = manifest();
    assert_eq!(m["wake.floats"].parse::<usize>().unwrap(), WAKE_FLOATS + LIVE_WATER_FLOATS);
    let want = f32s("wake.f32");
    let row = WAKE_FLOATS + LIVE_WATER_FLOATS + 2;
    let samples: Vec<[f64; 3]> = vec![[-0.3, 0.0, -1.2], [0.3, 0.0, -1.2], [-0.35, 0.0, 0.0], [0.35, 0.0, 0.0], [-0.25, 0.0, 1.1], [0.25, 0.0, 1.1]];
    let mut wake = JetWake::new();
    let mut slab = new_slab();
    let mut tail = [0f32; LIVE_WATER_FLOATS];
    for s in 0..40 {
        let t = 1.0 + s as f64 * 0.037;
        let yaw = 0.3 * (t * 0.7).sin();
        let (c, sn) = (yaw.cos(), yaw.sin());
        let mut mat: Mat4 = [0.0; 16];
        mat[0] = c as f32;
        mat[2] = -sn as f32;
        mat[5] = 1.0;
        mat[8] = sn as f32;
        mat[10] = c as f32;
        mat[15] = 1.0;
        mat[9] = (0.08 * (t * 3.0).sin()) as f32;
        mat[1] = (0.05 * (t * 2.0).cos()) as f32;
        let speed = if s < 30 { 9.0 + 3.0 * t.sin() } else { 0.5 };
        let pos = [3.0 * t * sn, 0.1 * (t * 4.0).sin(), 3.0 * t * c];
        let mut water = vec![0f32; 4 * samples.len()];
        for (i, p) in samples.iter().enumerate() {
            water[4 * i] = (0.05 * (t * 5.0 + p[2]).sin() + 0.03 * p[0]) as f32;
            water[4 * i + 2] = (0.4 * (t * 3.0 + p[2]).cos()) as f32;
        }
        let hull = HullWater { samples: &samples, water: &water, vel_y: 0.2 * (t * 6.0).sin() };
        wake.update_hull(t, pos, &mat, speed, if s % 9 == 4 { 0.3 } else { 1.0 }, if s > 20 { 0.2 } else { 1.0 }, Some(hull));
        wake.pack(&mut slab);
        wake.pack_water(&mut tail);
        let got: Vec<f32> = slab[WAKE_OFFSET..WAKE_OFFSET + WAKE_FLOATS].iter().chain(&tail).copied().chain([wake.spraying as u8 as f32, wake.active as u8 as f32]).collect();
        let w = &want[s * row..(s + 1) * row];
        for (k, (a, b)) in got.iter().zip(w).enumerate() {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "step {s} float {k}: {a} vs {b}");
        }
    }
}

#[test]
fn curl_tiles_ranges_and_fold_match_node() {
    let m = manifest();
    let shore = bake_island_shore(1800.0, 512, Some(foreplay_ultrawater::scene::island_height::hero_rock()));
    let tiles = curl_tiles(ShoreCpu { size: 512, extent: 1800.0, data: &shore.data, travel_data: &shore.travel_data }).unwrap();
    assert_eq!(tiles.bounds.len(), m["curl.tiles.len"].parse::<usize>().unwrap());
    assert_eq!(fnv(bytemuck::cast_slice(&tiles.bounds)), m["curl.tiles.fnv"]);
    assert_eq!(tiles.bounds, f32s("curl.tiles.f32"));
    assert!((tiles.radius - m["curl.tiles.radius"].parse::<f64>().unwrap()).abs() < 1e-12);
    let idx = fold_indices(384, 10);
    assert_eq!(idx.len(), m["curl.fold.len"].parse::<usize>().unwrap());
    assert_eq!(fnv(bytemuck::cast_slice(&idx)), m["curl.fold.fnv"]);
    let want = f64s("curl.ranges.f64");
    let cases: [([f64; 3], [f64; 3], f64); 6] = [
        ([16.0, 2.0, 150.0], [0.0, 0.0, 1.0], 12.3),
        ([0.0, 4.0, 190.0], [0.0, -0.2, -0.98], 100.7),
        ([-30.0, 1.5, 140.0], [0.6, 0.0, 0.8], 3333.3),
        ([40.0, 8.0, 120.0], [-0.7, -0.1, 0.7], 77.7),
        ([0.0, 30.0, 260.0], [0.0, -0.5, -0.86], 5.0),
        ([16.0, 2.0, 150.0], [0.0, 0.0, -1.0], 2000.05),
    ];
    let mut k = 0;
    for (eye, fwd, time) in cases {
        for amp in [0.55f32, 0.88] {
            let (first, end) = select_curl_range(Some(&tiles), eye, Some(fwd), time, [amp, 30.0, 1.0, 1.0], 8);
            assert_eq!((first as f64, end as f64), (want[k], want[k + 1]), "eye {eye:?} t {time}");
            k += 2;
        }
    }

    // Live sampleEmitters on the same shore.
    let em = sample_emitters_for(&shore.data, 512, 1800.0, 150_000, true);
    assert_eq!(em.count.to_string(), m["emit.count"]);
    assert_eq!(fnv(bytemuck::cast_slice(&em.data)), m["emit.fnv"]);
    let sec = f64s("emit.sectors.f64");
    assert_eq!(em.sectors.len() * 8, sec.len());
    for (s, w) in em.sectors.iter().zip(sec.chunks_exact(8)) {
        assert_eq!((s.first_instance as f64, s.count as f64), (w[0], w[1]));
        for (a, b) in s.aabb.iter().zip(&w[2..]) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }
}
