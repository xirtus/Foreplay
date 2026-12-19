//! Parity of the terrain builders (worker uw2-terrain) with upstream Ultra
//! Water. Fixtures in `tests/fixtures/uw2-terrain` come from the JS run under
//! node (`tools/rec/terrain.mjs`): each array as its length, FNV-1a 64 of its
//! bytes and every STRIDE-th element (as f64). Samples must match within
//! 1e-4 relative (indices exactly); the report says which arrays are
//! bit-identical as a whole.
use foreplay_ultrawater::scene::terrain::{self, coast, crags, geometry, headwaters, pier, rocks, valley, valley_visibility, CoastCpu, ValleyCpu};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw2-terrain")
}
fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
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
fn fnv(b: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Compare a Rust array with fixture `name`; `exact` = integer data. Returns
/// whether it is bit-identical.
fn check<T: bytemuck::Pod + Into<f64>>(name: &str, data: &[T], exact: bool) -> bool {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    assert_eq!(data.len(), len, "{name}: length");
    let same = fnv(bytemuck::cast_slice(data)) == m(&format!("{name}.fnv"));
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    let want = f64s(&format!("{name}.f64"));
    let mut worst = (0.0f64, 0usize);
    for (k, &w) in want.iter().enumerate() {
        let got: f64 = data[k * stride].into();
        let err = if got == w || (got.is_nan() && w.is_nan()) { 0.0 } else { (got - w).abs() / w.abs().max(1.0) };
        if err > worst.0 {
            worst = (err, k * stride);
        }
    }
    eprintln!("{name:24} {} (max rel err {:.2e} at {})", if same { "bit-identical" } else { "differs" }, worst.0, worst.1);
    if exact {
        assert_eq!(worst.0, 0.0, "{name}: sample {} differs", worst.1);
    } else {
        assert!(worst.0 <= 1e-4, "{name}: sample {} rel err {}", worst.1, worst.0);
    }
    same
}

fn tile_rows(tiles: &[geometry::TerrainTile]) -> Vec<f64> {
    tiles.iter().flat_map(|t| [t.first_index as f64, t.index_count as f64].into_iter().chain(t.aabb)).collect()
}

#[test]
fn island_mesh_and_coast_indices() {
    let ter = geometry::build_terrain(320);
    check("ter.positions", &ter.positions, false);
    check("ter.normals", &ter.normals, false);
    assert!(check("ter.indices", &ter.indices, true), "island indices are bit-identical");
    assert_eq!(ter.tiles.len().to_string(), m("ter.tiles"));
    check("ter.tiles", &tile_rows(&ter.tiles), false);
    let aabbs: Vec<f64> = ter.aabb.iter().chain(&ter.above_aabb).copied().collect();
    check("ter.aabb", &aabbs, false);
    let rows = f64s("ter.height.f64");
    let mut got = Vec::with_capacity(rows.len());
    for (k, r) in rows.chunks_exact(4).enumerate() {
        let radius = if k < 6400 { 3.0 } else if k % 2 == 0 { 0.7 } else { 1.3 };
        got.extend_from_slice(&[r[0], r[1], ter.height.height_at(r[0], r[1]), ter.height.upper_bound(r[0], r[1], radius)]);
    }
    check("ter.height", &got, false);
    let c = coast::coast_indices(&ter.positions, &ter.indices, &ter.tiles);
    check("coast.packed", &c.packed, true);
    assert_eq!(c.main.len().to_string(), m("coast.main"));
    assert_eq!(c.mirror.len().to_string(), m("coast.mirror"));
    let ranges: Vec<f64> = c.main.iter().flat_map(|t| t.ranges.iter().flat_map(|q| [q.first as f64, q.end as f64].into_iter().chain(q.bounds))).collect();
    check("coast.ranges", &ranges, false);
    let mirror: Vec<f64> = c.mirror.iter().flat_map(|t| [t.first_index as f64, t.index_count as f64].into_iter().chain(t.ranges.iter().flat_map(|q| [q.first as f64, q.end as f64]))).collect();
    check("coast.mirror_ranges", &mirror, true);
}

#[test]
fn rock_meshes_and_placement() {
    for (name, mesh) in [("rock", rocks::build_rock_geometry(19, false, false)), ("fore", rocks::build_foreground_rock())] {
        check(&format!("{name}.positions"), &mesh.positions, false);
        check(&format!("{name}.normals"), &mesh.normals, false);
        check(&format!("{name}.colors"), &mesh.colors, false);
        check(&format!("{name}.indices"), &mesh.indices, true);
    }
    let mut rand = terrain::js::Lcg(7);
    let placed: Vec<f64> = rocks::place_rocks(90, &mut rand).iter().flat_map(|p| [p.x, p.z, p.y, p.s]).collect();
    check("place_rocks", &placed, false);
}

#[test]
fn pier_meshes() {
    let ter = geometry::build_terrain(320);
    let h = |x: f64, z: f64| ter.height.height_at(x, z);
    for (name, mesh) in [("pier", pier::build_pier(&h, false)), ("pier_proxy", pier::build_pier(&h, true))] {
        check(&format!("{name}.positions"), &mesh.positions, false);
        check(&format!("{name}.normals"), &mesh.normals, false);
        check(&format!("{name}.colors"), &mesh.colors, false);
        check(&format!("{name}.indices"), &mesh.indices, true);
    }
}

#[test]
fn terrain_system_cpu_state() {
    let cpu = CoastCpu::build(1800.0);
    check("sys.ter_vb", &cpu.ter_vertices, false);
    assert_eq!(cpu.spots.len().to_string(), m("sys.rock_count"));
    check("sys.rock_models", &cpu.model_data[..(1 + cpu.spots.len()) * 16], false);
    check("sys.rock_data", &cpu.rock_maps.data, false);
    check("sys.rock_idx", &cpu.rock_maps.idx, true);
    let shore: Vec<f64> = cpu.shore_rocks.iter().flat_map(|s| [s.x, s.z, s.r]).collect();
    check("sys.shore_rocks", &shore, false);
    // Mirror and eye-cell counts depend only on the source triangles, not on
    // the meshlet pool layout (upstream reorders the pool; see build_rock_levels).
    let patches: Vec<f64> = cpu
        .rock_patches
        .iter()
        .flat_map(|p| {
            let views = |main: bool| p.views.as_ref().map_or(-1.0, |v| (if main { &v.main } else { &v.mirror }).iter().map(|q| q.count as f64).sum());
            let mirror = if p.fixed_surface { p.mirror_range.count as f64 } else { -1.0 };
            [p.first as f64, p.count as f64, p.scale, p.fixed_surface as u8 as f64].into_iter().chain(p.bounds).chain([mirror, views(true), views(false)])
        })
        .collect();
    check("sys.patches", &patches, false);
    let want = f64s("sys.aabbs.f64");
    for k in 0..6 {
        assert!((cpu.rocks_aabb[k] - want[12 + k]).abs() < 1e-9, "rocksAabb[{k}]");
    }
}

#[test]
fn valley_crags_headwaters() {
    let rock = rocks::build_rock_geometry(19, false, false);
    let v = ValleyCpu::build(&rock.positions);
    let t = &v.valley;
    check("valley.vb", &coast::interleave_pnca(&t.positions, &t.normals, Some(&t.colors)), false);
    check("valley.ib", &t.indices, true);
    let tiles: Vec<f64> = t.tiles.iter().flat_map(|q| [q.first_index as f64, q.index_count as f64].into_iter().chain(q.bounds)).collect();
    check("valley.tiles", &tiles, false);
    check("valley.headwaters", &t.headwaters.vertices, false);
    let r: Vec<f64> = v.rocks.iter().flat_map(|q| [q.x, q.z, q.r]).collect();
    check("valley.rocks", &r, false);
    assert_eq!(v.patches.len().to_string(), m("valley.patches"));
    check("valley.models", &v.models[..(1 + v.patches.len()) * 16], false);

    let mut t = valley::build_valley();
    let h = |x: f64, z: f64| t.height.height_at(x, z);
    let mut c = crags::build_crags(&h);
    check("crags.positions", &c.positions, false);
    check("crags.normals", &c.normals, false);
    check("crags.indices", &c.indices, true);
    let ct: Vec<f64> = c.tiles.iter().flat_map(|q| [q.first_index as f64, q.index_count as f64].into_iter().chain(q.bounds.map(|v| v as f64))).collect();
    check("crags.tiles", &ct, false);
    let an: Vec<f64> = c.anchors.iter().flat_map(|a| [a.x, a.y, a.z, a.yaw, a.size, a.height]).collect();
    check("crags.anchors", &an, false);
    let heights: Vec<f64> = (0..400)
        .flat_map(|i| {
            let (x, z) = (-250.0 + 1.27 * i as f64, -220.0 + 1.1 * i as f64);
            [x, z, h(x, z), h(x * 0.1, z * 0.3)]
        })
        .collect();
    check("valley.heights", &heights, false);
    valley_visibility::apply_valley_visibility(&mut t.colors, &mut c.colors);
    check("crags.colors", &c.colors, false);
    check("valley.colors", &t.colors, false);
    check("headwaters.raw", &headwaters::build_headwaters(&[-224.0, -100.0, 0.0]).vertices, false);
}
