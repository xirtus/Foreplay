//! Parity of the prop builders (worker uw2-props) with upstream Ultra Water.
//! Fixtures in `tests/fixtures/uw2-props` come from the upstream JS run under
//! node (`tools/rec/props.mjs`): big arrays as FNV-1a 64 of all bytes + every
//! STRIDE-th element, plant lists in full. Counts and index arrays must be
//! identical; floats within 1e-4 relative. The log says whether whole arrays
//! are bit-identical.
use foreplay_ultrawater::scene::groves::{self, Plant, PlantMesh};
use foreplay_ultrawater::scene::pebbles::{self, TiledMesh};
use foreplay_ultrawater::scene::terrain::headwaters::channel;
use foreplay_ultrawater::scene::terrain::valley::{river_center, river_half_width};
use foreplay_ultrawater::scene::{island_height::island_height, noise::value_noise, wrack};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw2-props")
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
fn check_plant_mesh(name: &str, g: &PlantMesh) -> bool {
    check_mesh(name, &g.positions, &g.normals, &g.colors, &g.indices)
}
fn check_tiled(name: &str, t: &TiledMesh) -> bool {
    let bit = check_mesh(name, &t.positions, &t.normals, &t.colors, &t.indices);
    let want = f64s(&format!("{name}.tiles.f64"));
    assert_eq!(want.len(), t.tiles.len() * 8, "{name} tile count");
    for (tile, w) in t.tiles.iter().zip(want.chunks_exact(8)) {
        assert_eq!(tile.first_index as f64, w[0], "{name} tile first index");
        assert_eq!(tile.index_count as f64, w[1], "{name} tile index count");
        for d in 0..6 {
            assert!(rel(tile.bounds[d], w[2 + d]) <= 1e-5, "{name} tile bounds {} vs {}", tile.bounds[d], w[2 + d]);
        }
    }
    bit
}
fn check_plants(name: &str, ours: &[Plant]) -> bool {
    let want = f64s(&format!("{name}.f64"));
    assert_eq!(ours.len(), want.len() / 7, "{name} count");
    let mut bit = true;
    for (k, (p, w)) in ours.iter().zip(want.chunks_exact(7)).enumerate() {
        let got = [p.x, p.y, p.z, p.yaw, p.size, p.height, p.bracken.map_or(-1.0, |b| b as u8 as f64)];
        for d in 0..7 {
            bit &= got[d].to_bits() == w[d].to_bits();
            assert!(rel(got[d], w[d]) <= 1e-9, "{name}[{k}] field {d}: {} vs {}", got[d], w[d]);
        }
    }
    eprintln!("{name}: {} plants, bit-identical: {bit}", ours.len());
    bit
}

/// `valleyTestHeight` from tools/rec/props.mjs: a synthetic valley.
fn valley_test_height(x: f64, z: f64) -> f64 {
    if z >= 0.0 {
        let d = (x - river_center(z)).abs() - river_half_width(z);
        if d < 0.0 {
            return -0.6 + 0.1 * value_noise(x * 0.5, z * 0.5, 3);
        }
        return 0.12 * d + 0.018 * d * d + 1.7 * value_noise(x * 0.21, z * 0.17, 11) * 1f64.min(d * 0.3);
    }
    let c = channel(-z);
    let d = (x - c.center).abs() - c.width;
    if d < 0.0 {
        return c.level - 0.5;
    }
    c.level + 0.3 * d + 0.05 * d * d + 0.9 * value_noise(x * 0.4, z * 0.4, 12) * 1f64.min(d * 0.5)
}

fn cove() -> Vec<[f64; 3]> {
    use foreplay_ultrawater::water::coastal_memory::{cove_piles, cove_rocks};
    cove_piles().into_iter().chain(cove_rocks()).map(|f| [f.x, f.z, f.r]).collect()
}

#[test]
fn coastal_groves_match_upstream() {
    let mut g = groves::build_groves(&island_height, &cove());
    check_plants("groves.palms", &g.palms);
    check_plants("groves.scrub", &g.scrub);
    check_plants("groves.grass", &g.grass);
    for (k, mesh) in [("close", &g.close), ("distant", &g.distant), ("thicket", &g.thicket), ("lowThicket", &g.low_thicket),
        ("marram", &g.marram), ("bracken", &g.bracken), ("lowBracken", &g.low_bracken)] {
        check_plant_mesh(&format!("groves.{k}"), mesh);
    }
    let cube = f32s("settle.cube.f32");
    let models = f32s("settle.models.f32");
    groves::settle_groves(&mut g, &island_height, &cube, &models, false, None);
    check_plants("settled.palms", &g.palms);
    check_plants("settled.scrub", &g.scrub);
    check_plants("settled.grass", &g.grass);
    check_big("groves.contact", &groves::grove_contact(&g, false));
}

#[test]
fn river_groves_match_upstream() {
    let mut g = groves::build_river_groves(&valley_test_height, &river_center, &river_half_width);
    check_plants("river.palms", &g.palms);
    check_plants("river.scrub", &g.scrub);
    check_plants("river.grass", &g.grass);
    for (k, mesh) in [("thicket", &g.thicket), ("lowThicket", &g.low_thicket), ("marram", &g.marram), ("bracken", &g.bracken), ("lowBracken", &g.low_bracken)] {
        check_plant_mesh(&format!("river.{k}"), mesh);
    }
    let cube = f32s("settle.cube.f32");
    let models = f32s("river.models.f32");
    groves::settle_groves(&mut g, &valley_test_height, &cube, &models, true, None);
    check_plants("river.settled.palms", &g.palms);
    check_plants("river.settled.scrub", &g.scrub);
    check_plants("river.settled.grass", &g.grass);
    check_big("river.contact", &groves::grove_contact(&g, true));
}

#[test]
fn pebbles_and_wrack_match_upstream() {
    let mut field = vec![0.0f32; 5 * 256 * 256 * 4];
    let p = pebbles::build_pebbles(&island_height, false, Some(&mut field));
    check_tiled("pebbles", &p);
    check_big("pebbles.field", &field);
    let p = pebbles::build_pebbles(&valley_test_height, true, None);
    check_tiled("pebbles.inland", &p);
    let mut field = vec![0.0f32; 5 * 256 * 256 * 4];
    let w = wrack::build_wrack(&island_height, Some(&mut field));
    check_tiled("wrack", &w);
    check_big("wrack.field", &field);
}

#[test]
fn intertidal_matches_upstream() {
    use foreplay_ultrawater::scene::intertidal::{build_intertidal, RockMeshRef};
    let shore = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shore");
    let read = |n: &str| std::fs::read(shore.join(n)).unwrap();
    let positions: Vec<f32> = read("rock.positions.f32").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let indices: Vec<u32> = read("rock.indices.u32").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let models: Vec<f32> = read("rock.models.f32").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let t = build_intertidal(RockMeshRef { positions: &positions, indices: &indices }, &models, &[1, 7]);
    check_tiled("intertidal", &t);
}

#[test]
fn reef_matches_upstream() {
    use foreplay_ultrawater::scene::{reef, reef_visibility};
    for (name, fine) in [("reef", true), ("reef.coarse", false)] {
        let r = reef::build_reef(&island_height, fine);
        check_mesh(name, &r.positions, &r.normals, &r.colors, &r.indices);
    }
    let n: usize = m("reefvis.out.len").parse::<usize>().unwrap() / 3;
    let mut colors: Vec<f32> = (0..n * 3)
        .map(|i| ((if i % 7 == 0 { -1.0 } else { 1.0 }) * (0.1 + 0.8 * ((i as f64 * 0.618034) % 1.0))) as f32)
        .collect();
    reef_visibility::apply_reef_visibility(&mut colors);
    assert!(check_big("reefvis.out", &colors), "reef visibility must be bit-identical");
}

#[test]
fn shoal_matches_upstream() {
    use foreplay_ultrawater::scene::shoal::{build_fish, sample_shoal, COUNT, SCHOOLS};
    let fish = build_fish();
    assert!(check_big("fish.vertices", &fish.vertices), "fish mesh must be bit-identical");
    check_indices("fish.indices", &fish.indices.iter().map(|&i| i as u32).collect::<Vec<_>>());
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
    eprintln!("shoal instances bit-identical: {bit}");
}

#[test]
fn gulls_match_upstream() {
    use foreplay_ultrawater::scene::gulls::{gull_mesh, write_gulls, GULL_COUNT};
    let mesh = gull_mesh();
    assert_eq!(mesh.vertices.len().to_string(), m("gull.vertex_bytes"));
    assert_eq!(mesh.indices.to_string(), m("gull.indices"));
    check_indices("gull.corners", &mesh.corners.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let words: Vec<u16> = mesh.vertices.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let want: Vec<u16> = bytes("gull.words.u16").chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let mut exact = 0;
    for (n, &w) in want.iter().enumerate() {
        let g = words[n * 7];
        // One quantum (rounding at a .5 boundary) is the only tolerated difference.
        assert!((g as i16 as i32 - w as i16 as i32).abs() <= 1 || (g as i32 - w as i32).abs() <= 1, "gull word {}: {g} vs {w}", n * 7);
        exact += (g == w) as usize;
    }
    let bit = fnv(mesh.vertices.iter().copied()) == m("gull.words.fnv");
    eprintln!("gull mesh: {exact}/{} sampled words exact, whole mesh bit-identical: {bit}", want.len());
    let mut out = vec![0.0f32; 16 * GULL_COUNT];
    for t in ["0", "1.5", "77.7", "4321.25"] {
        write_gulls(t.parse().unwrap(), &mut out);
        let want = f32s(&format!("gulls.{t}.f32"));
        for (i, (&g, &w)) in out.iter().zip(&want).enumerate() {
            assert!(rel(g as f64, w as f64) <= 1e-5, "gulls t={t} [{i}]: {g} vs {w}");
        }
    }
}
