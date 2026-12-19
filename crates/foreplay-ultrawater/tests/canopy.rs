//! Parity of the live rainforest canopy (worker uw5-canopy) with the live
//! Ultra Water build under node (`tools/live/canopy.mjs`, fixtures in
//! `tests/fixtures/uw5-canopy`): templates with leafUV / barkUV, the vertex
//! packing, buildGroves + headlandGroves + settleGroves (fitLeaves) on the
//! src island height, leaf litter, contact strips, forestContact and
//! groveBands. Counts and indices exact, floats within 1e-4 relative; the
//! log says whether whole arrays are bit-identical.
use foreplay_ultrawater::build::Build;
use foreplay_ultrawater::scene::groves::{self, Plant, PlantMesh};
use foreplay_ultrawater::scene::groves_live;
use foreplay_ultrawater::scene::island_height::island_height;
use foreplay_ultrawater::scene::terrain::canopy;
use foreplay_ultrawater::scene::terrain::coast::interleave_pnca;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw5-canopy")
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
fn has(key: &str) -> bool {
    manifest().contains_key(key)
}
fn fnv(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

fn check_big(name: &str, ours: &[f32]) -> bool {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    assert_eq!(ours.len(), len, "{name} length");
    let samples = f32s(&format!("{name}.f32"));
    let mut worst = (0.0f64, 0usize);
    for (n, &want) in samples.iter().enumerate() {
        let err = rel(ours[n * stride] as f64, want as f64);
        if err > worst.0 {
            worst = (err, n * stride);
        }
    }
    let bit = fnv(ours.iter().flat_map(|v| v.to_le_bytes())) == m(&format!("{name}.fnv"));
    eprintln!("{name}: worst rel {:.1e}, bit-identical: {bit}", worst.0);
    assert!(worst.0 <= 1e-4, "{name}: element {} off by {:e}", worst.1, worst.0);
    let sum: f64 = ours.iter().map(|&v| v as f64).sum();
    let want_sum: f64 = m(&format!("{name}.sum")).parse().unwrap();
    assert!(rel(sum, want_sum) <= 1e-5, "{name}: sum {sum} vs {want_sum}");
    bit
}
fn check_big64(name: &str, ours: &[f64]) -> bool {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    assert_eq!(ours.len(), len, "{name} length");
    for (n, &want) in f64s(&format!("{name}.f64")).iter().enumerate() {
        assert!(rel(ours[n * stride], want) <= 1e-9, "{name}[{}]: {} vs {want}", n * stride, ours[n * stride]);
    }
    let bit = fnv(ours.iter().flat_map(|v| v.to_le_bytes())) == m(&format!("{name}.fnv"));
    eprintln!("{name}: bit-identical: {bit}");
    bit
}
fn check_ints(name: &str, ours: &[u32]) {
    assert_eq!(ours.len().to_string(), m(&format!("{name}.len")), "{name} length");
    assert_eq!(fnv(ours.iter().flat_map(|v| v.to_le_bytes())), m(&format!("{name}.fnv")), "{name} differ");
}
fn check_mesh(name: &str, g: &PlantMesh) -> bool {
    check_ints(&format!("{name}.indices"), &g.indices);
    let mut bit = check_big(&format!("{name}.positions"), &g.positions)
        & check_big(&format!("{name}.normals"), &g.normals)
        & check_big(&format!("{name}.colors"), &g.colors)
        & check_big64(&format!("{name}.leafUV"), &g.leaf_uv);
    if has(&format!("{name}.barkUV.len")) {
        bit &= check_big(&format!("{name}.barkUV"), &g.bark_uv);
    } else {
        assert!(g.bark_uv.is_empty(), "{name}: unexpected barkUV");
    }
    if has(&format!("{name}.ribs.len")) {
        check_ints(&format!("{name}.ribs"), &g.ribs);
        check_ints(&format!("{name}.roots"), &g.roots);
    }
    bit
}
fn plant_row(p: &Plant) -> [f64; 10] {
    [p.x, p.y, p.z, p.yaw, p.size, p.height, p.bracken.map_or(-1.0, |b| b as u8 as f64), p.forest as u8 as f64, p.upland as u8 as f64, p.canopy as u8 as f64]
}
fn check_plants(name: &str, ours: &[Plant]) -> bool {
    assert_eq!(ours.len().to_string(), m(&format!("{name}.count")), "{name} count");
    let want = f64s(&format!("{name}.f64"));
    for (k, w) in want.chunks_exact(10).enumerate() {
        let got = plant_row(&ours[5 * k]);
        for d in 0..10 {
            assert!(rel(got[d], w[d]) <= 1e-9, "{name}[{}] field {d}: {} vs {}", 5 * k, got[d], w[d]);
        }
    }
    let all: Vec<f64> = ours.iter().flat_map(plant_row).collect();
    let bit = fnv(all.iter().flat_map(|v| v.to_le_bytes())) == m(&format!("{name}.fnv"));
    eprintln!("{name}: {} plants, bit-identical: {bit}", ours.len());
    bit
}

fn cove() -> Vec<[f64; 3]> {
    use foreplay_ultrawater::water::coastal_memory::{cove_piles, cove_rocks};
    cove_piles().into_iter().chain(cove_rocks()).map(|f| [f.x, f.z, f.r]).collect()
}

fn templates(g: &groves::Groves) -> Vec<(&'static str, &PlantMesh)> {
    let c = g.canopy.as_ref().unwrap();
    vec![
        ("close", &g.close),
        ("closeLeaves", g.close.close_leaves.as_deref().unwrap()),
        ("distant", &g.distant),
        ("thicket", &g.thicket),
        ("thicketLeaves", g.thicket.close_leaves.as_deref().unwrap()),
        ("lowThicket", &g.low_thicket),
        ("marram", &g.marram),
        ("marramLeaves", g.marram.close_leaves.as_deref().unwrap()),
        ("bracken", &g.bracken),
        ("brackenLeaves", g.bracken.close_leaves.as_deref().unwrap()),
        ("lowBracken", &g.low_bracken),
        ("forest", &c.forest),
        ("forestLeaves", c.forest.close_leaves.as_deref().unwrap()),
        ("lowForest", &c.low_forest),
        ("brush", &c.brush),
        ("lowBrush", &c.low_brush),
        ("canopy", &c.canopy),
        ("lowCanopy", &c.low_canopy),
    ]
}

#[test]
fn live_canopy_matches_upstream() {
    let height = |x: f64, z: f64| island_height(x, z);
    let mut g = groves::build_groves_for(&height, &cove(), Build::Live);
    let mut bit = true;
    bit &= check_plants("built.palms", &g.palms);
    bit &= check_plants("built.scrub", &g.scrub);
    bit &= check_plants("built.grass", &g.grass);
    for (k, mesh) in templates(&g) {
        bit &= check_mesh(&format!("tpl.{k}"), mesh);
        let mut v = interleave_pnca(&mesh.positions, &mesh.normals, Some(&mesh.colors));
        canopy::pack_leaves(mesh, &mut v, 0);
        canopy::pack_bark(mesh, &mut v, 0);
        bit &= check_big(&format!("packed.{k}"), &v);
    }
    let roof = groves_live::headland_roof();
    assert_eq!(roof.len().to_string(), m("roof.len"));
    groves_live::headland_groves(&mut g, &height, -104.0, 186.0, &roof);
    bit &= check_plants("headland.palms", &g.palms);
    bit &= check_plants("headland.scrub", &g.scrub);

    let cube = [-1.0f32, 0., -1., 1., 0., -1., 1., 0., 1., -1., 0., 1., -1., 1., -1., 1., 1., -1., 1., 1., 1., -1., 1., 1.];
    let models = f32s("settle.models.f32");
    groves::settle_groves_for(&mut g, &height, &cube, &models, false, None, Build::Live);
    bit &= check_plants("settled.palms", &g.palms);
    bit &= check_plants("settled.scrub", &g.scrub);
    bit &= check_plants("settled.grass", &g.grass);

    let litter = groves_live::fall_leaves(&g, &height).expect("litter");
    bit &= check_mesh("litter", &litter.mesh);
    bit &= check_big64("litter.shade", &litter.shade);
    let want = f64s("litter.bounds.f64");
    for d in 0..6 {
        assert!(rel(litter.bounds[d], want[d]) <= 1e-12, "litter bounds {d}");
    }
    g.fallen = Some(litter.shade);
    let mut contact = groves::grove_contact_for(&g, false, Build::Live);
    bit &= check_big("contact", &contact);
    canopy::pack_root_shade(&mut contact, &g, &height);
    bit &= check_big("rootShade", &contact);

    // forestContact on the same 1 m grid as the node tool.
    let mut pos = Vec::new();
    for j in 0..200 {
        for i in 0..200 {
            let x = -120.0 + 1.3 * i as f64;
            let z = -20.0 + 1.1 * j as f64;
            pos.extend([x as f32, island_height(x, z) as f32, z as f32]);
        }
    }
    let mut packed = interleave_pnca(&pos, &vec![0.0; pos.len()], None);
    for i in 0..pos.len() / 3 {
        packed[9 * i + 6] = 1.0;
    }
    canopy::forest_contact(&pos, &mut packed, &g.scrub);
    bit &= check_big("forestContact", &packed);

    let mut bands = Vec::new();
    for (leaf_range, close_leaves, proxy) in [(false, false, false), (false, true, false), (false, true, true), (true, true, true), (false, false, true)] {
        for d in [0.0, 10.0, 20.0, 30.0, 60.0, 80.0, 100.0, 120.0, 160.0, 300.0] {
            let patch = canopy::BandPatch { center: [d, 1.0, 0.0], radius: 4.0, leaf_range, close_leaves, proxy, single: false };
            bands.push(canopy::grove_bands(Some([0.0, 1.0, 0.0]), &patch).to_string());
        }
    }
    assert_eq!(bands.join(","), m("bands"));
    eprintln!("live canopy: everything bit-identical: {bit}");
}

