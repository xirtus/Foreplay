//! Parity of the river / falls CPU inputs (worker uw4-river) with upstream
//! Ultra Water, and a GPU smoke test of the pipelines. Fixtures in
//! `tests/fixtures/uw4-river` come from `tools/rec/river.mjs` (RiverSurface +
//! Falls recorded as main.js builds them): each array as length, FNV-1a 64
//! of its bytes and every STRIDE-th element (as f64).
use foreplay_ultrawater::scene::terrain::{rocks, valley, ValleyCpu};
use foreplay_ultrawater::water::{river_field, river_surface, shore_map::f32_to_f16_array};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw4-river")
}
fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn manifest() -> &'static HashMap<String, String> {
    static M: OnceLock<HashMap<String, String>> = OnceLock::new();
    M.get_or_init(|| String::from_utf8(bytes("manifest.txt")).unwrap().lines().filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_string(), v.to_string()))).collect())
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
/// Compare with fixture `name`; returns whether it is bit-identical. Samples
/// must match within `tol` relative (0 = exact).
fn check<T: bytemuck::Pod + Into<f64>>(name: &str, data: &[T], tol: f64) -> bool {
    let len: usize = m(&format!("{name}.len")).parse().unwrap();
    assert_eq!(data.len(), len, "{name}: length");
    let same = fnv(bytemuck::cast_slice(data)) == m(&format!("{name}.fnv"));
    let stride: usize = m(&format!("{name}.stride")).parse().unwrap();
    let want: Vec<f64> = bytes(&format!("{name}.f64")).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    let mut worst = (0.0f64, 0usize);
    for (k, &w) in want.iter().enumerate() {
        let got: f64 = data[k * stride].into();
        let err = if got == w { 0.0 } else { (got - w).abs() / w.abs().max(1.0) };
        if err > worst.0 {
            worst = (err, k * stride);
        }
    }
    eprintln!("{name:12} {} (max rel err {:.2e} at {})", if same { "bit-identical" } else { "differs" }, worst.0, worst.1);
    assert!(worst.0 <= tol, "{name}: sample {} rel err {}", worst.1, worst.0);
    same
}

fn valley_cpu() -> &'static ValleyCpu {
    static V: OnceLock<ValleyCpu> = OnceLock::new();
    V.get_or_init(|| ValleyCpu::build(&rocks::build_rock_geometry(19, false, false).positions))
}

#[test]
fn river_field_and_buffers_match_node() {
    let v = valley_cpu();
    let r: Vec<f64> = v.rocks.iter().flat_map(|q| [q.x, q.z, q.r]).collect();
    // valley.rocks: terrain parity (one ulp from V8 sqrt/sin in a few radii).
    check("rocks", &r, 1e-12);
    let h = |x: f64, z: f64| v.valley.height.height_at(x, z);
    let field = river_field::bake_river_field(&h, valley::river_center, valley::river_half_width, &v.rocks);
    let exact = check("field", &field, 1e-4);
    let half = f32_to_f16_array(&field);
    let exact16 = check("field_f16", &half, 0.0);
    assert!(exact16, "uploaded f16 field must be bit-identical (f32 field bit-identical: {exact})");
    let grid = river_surface::grid_indices();
    assert!(check("grid", &grid, 0.0), "grid indices");
    assert_eq!(grid.len().to_string(), m("count"));
    assert!(check("upper_vb", &v.valley.headwaters.vertices, 0.0), "headwater vertices");
    assert!(check("upper_ib", &v.valley.headwaters.indices, 0.0), "headwater indices");
    assert_eq!(v.valley.headwaters.indices.len().to_string(), m("upper_count"));
}

/// The Waterfall view builds RiverSurface + Falls on selectView and draws
/// them in the 1x transparent pass (lavapipe; validation errors panic). The
/// water must change the frame against the same view without it.
#[test]
fn waterfall_view_draws_river_and_falls() {
    use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
    use foreplay_ultrawater::app::island::IslandScene;
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (192, 108);
    let mut frame = Frame::new(&device, &queue, Quality::desktop(), wgpu::TextureFormat::Rgba8Unorm, w, h, IslandScene::build);
    let with = capture_view(&mut frame, "Waterfall", 4).expect("Waterfall");
    assert!(frame.river.is_some() && frame.falls.is_some(), "inland selectView builds the river and falls");
    // The same frames with the water switched off after selectView built it.
    let without = {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let v = tex.create_view(&Default::default());
        assert!(frame.select_view("Waterfall", false));
        frame.river = None;
        frame.falls = None;
        frame.render_frame(0.0, &v);
        for _ in 1..4 {
            frame.render_frame(1.0 / 60.0, &v);
        }
        foreplay_ultrawater::app::frame::read_rgba8(&device, &queue, &tex)
    };
    let changed = with.chunks_exact(4).zip(without.chunks_exact(4)).filter(|(a, b)| a.iter().zip(b.iter()).take(3).any(|(x, y)| x.abs_diff(*y) > 8)).count();
    eprintln!("waterfall: {changed} of {} pixels changed by the river and falls", w * h);
    assert!(changed > (w * h / 20) as usize, "the river and falls cover part of the Waterfall view");
}

