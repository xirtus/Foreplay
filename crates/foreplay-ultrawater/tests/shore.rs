//! Parity of the shore systems with upstream Ultra Water. Fixtures in
//! `tests/fixtures/shore` come from the upstream JS run under node
//! (`tools/rec/shore.mjs`): big arrays as FNV-1a 64 of all f32 bytes + every
//! STRIDE-th element. CPU outputs must match within 1e-4 relative; the
//! report also says whether whole arrays are bit-identical.
use foreplay_ultrawater::scene::{island_height, noise};
use foreplay_ultrawater::water::{coastal_memory, rock_field, shore_map};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shore")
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
fn u32s(name: &str) -> Vec<u32> {
    bytes(name).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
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
fn fnv(a: &[f32]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in a {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// Compare a Rust array with the hashed + strided upstream fixture `name`.
fn check_big(name: &str, ours: &[f32]) {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    let want_sum: f64 = m(&format!("{name}.sum")).parse().unwrap();
    assert_eq!(ours.len(), len, "{name} length");
    let samples = f32s(&format!("{name}.f32"));
    let (mut exact, mut worst, mut worst_at) = (0usize, 0.0f64, 0usize);
    for (n, &want) in samples.iter().enumerate() {
        let got = ours[n * stride];
        if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
            exact += 1;
            continue;
        }
        let err = (got as f64 - want as f64).abs() / (want.abs() as f64).max(1.0);
        if err > worst {
            worst = err;
            worst_at = n * stride;
        }
    }
    let sum: f64 = ours.iter().map(|&v| v as f64).sum();
    let bit_identical = fnv(ours) == m(&format!("{name}.fnv"));
    eprintln!(
        "{name}: {exact}/{} samples bit-exact, worst rel err {worst:.2e} at {worst_at}, sum {sum:.6} vs {want_sum:.6}, whole array bit-identical: {bit_identical}",
        samples.len()
    );
    assert!(worst <= 1e-4, "{name}: sample {worst_at} off by {worst:e} (ours {}, upstream {})", ours[worst_at], samples[worst_at / stride]);
    assert!((sum - want_sum).abs() <= 1e-6 * want_sum.abs().max(1.0), "{name}: sum {sum} vs {want_sum}");
}

#[test]
fn noise_and_island_height_match_upstream() {
    let rows = f64s("height.f64");
    let mut worst = 0.0f64;
    for (n, r) in rows.chunks_exact(6).enumerate() {
        let (x, z) = (r[0], r[1]);
        // The first 96² rows sample the island at the island-height scales, the
        // last 64² rows the bluffs with the noise at the weathering scales.
        let ours = if n >= 96 * 96 {
            [noise::value_noise(x, z, 311), noise::fbm(x * 0.018, z * 0.021, 2, 911), noise::ridged(x * 0.044, z * 0.013, 2, 614), island_height::island_height(x, z)]
        } else {
            [noise::value_noise(x * 0.071, z * 0.071, 9), noise::fbm(x * 0.009, z * 0.009, 3, 8), noise::ridged(x * 0.013, z * 0.013, 4, 1), island_height::island_height(x, z)]
        };
        for c in 0..4 {
            let err = (ours[c] - r[2 + c]).abs() / r[2 + c].abs().max(1.0);
            worst = worst.max(err);
            assert!(err < 1e-9, "({x}, {z}) column {c}: ours {} upstream {}", ours[c], r[2 + c]);
        }
    }
    eprintln!("{} height/noise points, worst rel err {worst:e}", rows.len() / 6);
    let (hx, hz) = island_height::hero_rock();
    assert_eq!((hx, hz), (m("hero_rock.x").parse().unwrap(), m("hero_rock.z").parse().unwrap()));
}

fn island_shore() -> &'static shore_map::ShoreMapCpu {
    static S: OnceLock<shore_map::ShoreMapCpu> = OnceLock::new();
    S.get_or_init(|| {
        let t = std::time::Instant::now();
        let map = shore_map::bake_island_shore_async(1800.0, 512, Some(island_height::hero_rock())).join().unwrap();
        eprintln!("island shore bake: {:?} (upstream node: {} ms)", t.elapsed(), m("shore.bake_ms"));
        map
    })
}

#[test]
fn shore_map_matches_upstream() {
    let map = island_shore();
    check_big("shore.data", &map.data);
    check_big("shore.travel", &map.travel_data);
    check_big("shore.surf", &map.surf_data);
}

#[test]
fn contact_tile_matches_upstream() {
    let map = island_shore();
    let contact = map.contact.as_ref().expect("worker bakes the contact tile");
    assert_eq!(contact.obstacles, f32s("contact.obstacles.f32"), "packed circles");
    check_big("contact.data", &contact.data);
    // A second bake with the same footprints reuses the worker's tile.
    let mut fp = coastal_memory::cove_rocks();
    fp.extend(coastal_memory::cove_piles());
    assert_eq!(&coastal_memory::bake_contact_tile(&|_, _| 0.0, &fp, map), contact);
}

#[test]
fn rock_field_and_wave_paths_match_upstream() {
    let positions = f32s("rock.positions.f32");
    let indices = u32s("rock.indices.u32");
    let models = f32s("rock.models.f32");
    let spots = f64s("rock.spots.f64");
    let input = rock_field::RockFieldInput {
        base: rock_field::RockMesh { positions: &positions, indices: &indices },
        meshes: None,
        models: &models,
        spot_count: spots.len() / 2,
        hero_rock: island_height::hero_rock(),
        size: 256,
    };
    let raw = rock_field::bake_rock_field(&input);
    check_big("rock.raw", &raw);
    let paths = rock_field::bake_wave_paths(&raw, 256, 5);
    check_big("rock.paths", &paths);
}

#[test]
fn coastal_constants_and_wgsl_match_upstream() {
    let want: Vec<f64> = m("coastal_decay").split(',').map(|v| v.parse().unwrap()).collect();
    let got = coastal_memory::coastal_decay(1.0 / 60.0);
    for c in 0..4 {
        assert!((got[c] - want[c]).abs() < 1e-15, "decay {c}: {} vs {}", got[c], want[c]);
    }
    let text = String::from_utf8(bytes("coastal_sample_7.wgsl")).unwrap();
    assert_eq!(coastal_memory::coastal_sample_wgsl(7), text);
}

#[test]
fn float_to_half_matches_upstream_rounding() {
    use shore_map::float_to_half as h;
    assert_eq!(h(0.0), 0);
    assert_eq!(h(1.0), 0x3c00);
    assert_eq!(h(-2.0), 0xc000);
    assert_eq!(h(65504.0), 0x7bff);
    assert_eq!(h(1e9), 0x7bff, "clamps to max finite");
    assert_eq!(h(f32::INFINITY), 0x7bff);
    assert_eq!(h(5.960_464_5e-8), 1, "smallest subnormal");
    assert_eq!(h(1e-9), 0);
}
