//! GPU checks for the uw2-jetski port (lavapipe in the cloud): WaterQuery
//! against the real OceanSim, Spray / MarineSnow / WaveCaustics smoke runs,
//! emitter + grid parity with `tools/rec/jetski.mjs`, and a render of the jet
//! ski mesh alone.
mod common;

use std::collections::HashMap;

use foreplay_ultrawater::engine::samplers::Samplers;
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::scene::{floater_meshes, island_height, jet_ski_mesh};
use foreplay_ultrawater::water::camera_math::{CameraState, Mat4};
use foreplay_ultrawater::water::caustics::{self, WaveCaustics};
use foreplay_ultrawater::water::marine_snow::{marine_snow_seeds, MarineSnow};
use foreplay_ultrawater::water::ocean_sim::{OceanParams, OceanSim, CASCADE_LENGTHS};
use foreplay_ultrawater::water::spray::{self, Spray, SprayInputs, SprayRock};
use foreplay_ultrawater::water::water_query::{ShoreViews, WaterQuery};
use foreplay_ultrawater::water::water_shared::{new_slab, pack_shared_uniforms, GridParams, Impact, JetWake, SharedInputs, SharedSlab, SprayParams, SurfaceParams, UnderwaterParams, WATER_SHARED_BYTES};
use foreplay_ultrawater::water::{coastal_memory, shore_map};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/uw2-jetski/");
const OUT2: &str = "/mnt/project-files/ultra-water/round2/";

fn manifest() -> HashMap<String, String> {
    std::fs::read_to_string(format!("{DIR}manifest.txt"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}

fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn shared_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-shared"), size: WATER_SHARED_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

/// `packSharedUniforms` for a test camera.
fn pack(slab: &mut SharedSlab, cam: &CameraState, w: u32, h: u32, elapsed: f64, shore_extent: f32, near_surface: bool) {
    let zero: Mat4 = [0.0; 16];
    let sp = SurfaceParams::default();
    let inputs = SharedInputs {
        cam,
        width: w as f32,
        height: h as f32,
        elapsed,
        sun_dir: [-0.410_064_7, 0.241_921_9, -0.879_386_6],
        sun_color: [6.687_747, 4.839_547, 2.853_108],
        sky_max_lod: 10.0,
        sun_shadow_matrix: zero,
        float_shadow_matrix: zero,
        sun_bias: 0.0,
        float_bias: 0.0,
        refl_matrix: zero,
        reflection_active: false,
        ocean_lengths: CASCADE_LENGTHS,
        wind_speed: OceanParams::default().wind_speed,
        swell_direction_deg: OceanParams::default().swell_direction,
        surface: &sp,
        grid: GridParams { grid_scale: 1.0, cell_step: 0.1 },
        shore_extent,
        caustic_strength: 1.0,
        lagoon_or_inland: false,
        inland: false,
        spray: SprayParams::default(),
        underwater: UnderwaterParams::default(),
        full_submerged_depth: 0.0,
        frame_mod64: 0.0,
        near_surface,
        impacts: [None::<Impact>; 8],
        impact_time: 0.0,
    };
    pack_shared_uniforms(slab, &inputs);
}

fn tex(device: &wgpu::Device, label: &str, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    common::texture(device, label, w, h, layers, format, usage)
}

fn array_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn run_ocean(device: &wgpu::Device, queue: &wgpu::Queue, sim: &mut OceanSim, frames: usize) {
    for _ in 0..frames {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            sim.encode(&mut cp, 1.0 / 60.0);
        }
        queue.submit([enc.finish()]);
    }
}

/// Bilinear, repeat-addressed sample of a 256² layer (what `linRepSmp` does at lod 0).
fn bilinear_repeat(px: &[[f32; 4]], n: usize, uv: [f32; 2]) -> [f64; 3] {
    let x = uv[0] as f64 * n as f64 - 0.5;
    let y = uv[1] as f64 * n as f64 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let wrap = |i: f64| (i.rem_euclid(n as f64)) as usize;
    let (i0, i1, j0, j1) = (wrap(x0), wrap(x0 + 1.0), wrap(y0), wrap(y0 + 1.0));
    let at = |i: usize, j: usize, c: usize| px[j * n + i][c] as f64;
    [0, 1, 2].map(|c| {
        let a = at(i0, j0, c) * (1.0 - fx) + at(i1, j0, c) * fx;
        let b = at(i0, j1, c) * (1.0 - fx) + at(i1, j1, c) * fx;
        a * (1.0 - fy) + b * fy
    })
}

#[test]
fn water_query_matches_ocean_displacement() {
    let Ok((device, queue, info)) = headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let samplers = Samplers::new(&device);
    let mut mips = MipGenerator::new(&device, &queue);
    let mut sim = OceanSim::new(&device, &queue, &mut mips, OceanParams::default());
    run_ocean(&device, &queue, &mut sim, 30);

    // Open ocean: shore extent 100 m puts every probe outside the shore map
    // (shoreSample = (-60, 1e4, 0, 0)), so waterAt is the three cascades only.
    let shared = shared_buffer(&device);
    let cam = CameraState::look_at([0.0, 9.0, 0.0], [100.0, 0.0, 0.0], CameraState::FOV_Y, 16.0 / 9.0, CameraState::NEAR, CameraState::FAR);
    let mut slab = new_slab();
    pack(&mut slab, &cam, 1280, 720, 0.5, 100.0, false);
    assert_eq!(slab[172], 100.0);
    assert_eq!(slab[203], 0.0, "no impacts");
    JetWake::new().pack(&mut slab);
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));

    use wgpu::TextureFormat as F;
    use wgpu::TextureUsages as U;
    let t1 = tex(&device, "shore", 1, 1, 1, F::Rgba16Float, U::TEXTURE_BINDING);
    let rf = tex(&device, "rock-field", 1, 1, 4, F::Rgba16Float, U::TEXTURE_BINDING);
    let (v1, rfv) = (t1.create_view(&Default::default()), array_view(&rf));
    let shore = ShoreViews { texture: &v1, travel: &v1, surf: &v1, rock_field: &rfv };
    let mut query = WaterQuery::new(&device, &queue, &shared, &sim, shore, &samplers.lin_rep, &samplers.lin_clamp, 64, 3);

    let pts: Vec<[f32; 2]> = vec![[300.0, 200.0], [-250.0, 410.0], [512.3, -77.7], [-90.0, -300.0], [1000.5, 1000.25], [77.0, 777.0], [-613.1, 59.9], [140.0, -140.0]];
    let xz: Vec<f32> = pts.iter().flatten().copied().collect();
    let frame = |query: &mut WaterQuery, sim: &OceanSim, tag: i64, time: f64| {
        query.prepare(&xz, pts.len(), tag, time);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            query.encode_dispatch(&mut cp, sim.parity());
        }
        query.encode_copy(&mut enc);
        queue.submit([enc.finish()]);
        query.notify_submitted();
    };
    frame(&mut query, &sim, 7, 1.25);

    // Non-blocking: poll the device and the ring until the copy lands.
    let start = std::time::Instant::now();
    loop {
        let _ = device.poll(wgpu::PollType::Poll);
        query.poll();
        if query.result_count > 0 {
            break;
        }
        assert!(start.elapsed().as_secs() < 30, "readback never arrived");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let r = query.result();
    assert_eq!((r.count, r.tag, r.time), (pts.len(), 7, 1.25));
    assert_eq!(query.age(), Some(0));

    // CPU waterAt from the read-back displacement (same texture the dispatch read).
    let layers: Vec<Vec<[f32; 4]>> = (0..3).map(|l| headless::read_rgba16f(&device, &queue, sim.current_disp_texture(), l, 0).2).collect();
    let disp = |p: [f32; 2]| {
        let mut d = [0.0f64; 3];
        for (l, px) in layers.iter().enumerate() {
            let s = bilinear_repeat(px, 256, [p[0] / CASCADE_LENGTHS[l], p[1] / CASCADE_LENGTHS[l]]);
            for c in 0..3 {
                d[c] += s[c];
            }
        }
        d
    };
    let mut max_err = 0f64;
    for (i, q) in pts.iter().enumerate() {
        let mut p = *q;
        for _ in 0..4 {
            let d = disp(p);
            p = [q[0] - d[0] as f32, q[1] - d[2] as f32];
        }
        let d = disp(p);
        let got = &r.result[i * 4..i * 4 + 4];
        let want = [d[1], d[0], d[2], 1.0];
        for c in 0..4 {
            max_err = max_err.max((got[c] as f64 - want[c]).abs());
        }
        eprintln!("probe {q:?}: gpu h {:.4} dx {:.4} dz {:.4} | cpu h {:.4} dx {:.4} dz {:.4}", got[0], got[1], got[2], want[0], want[1], want[2]);
    }
    // The shader filters three RGBA16Float layers before each of four inverse
    // displacement steps. Metal's hardware filtering differs from the CPU's
    // f64 bilinear reference by up to 2.25 mm on this fixture on Apple M5.
    let tolerance = if info.backend == wgpu::Backend::Metal { 0.003 } else { 0.0001 };
    eprintln!("WaterQuery vs CPU waterAt: max |diff| {max_err:.2e} m");
    assert!(max_err < tolerance, "WaterQuery differs by {max_err} m (limit {tolerance} m)");
    assert!(r.result[..pts.len() * 4].chunks(4).any(|v| v[0].abs() > 0.05), "heights should not all be flat");

    // A full ring (nothing harvested) drops the copy and counts it as missed.
    let missed = query.missed;
    for k in 0..4 {
        frame(&mut query, &sim, 10 + k, 2.0);
    }
    assert!(query.missed > missed, "copies into a full ring should count as missed");
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    query.poll();
    assert!(query.result_tag >= 10, "newest copy should be delivered after draining");
}

#[test]
fn caustics_render_and_mip() {
    let Some((device, queue)) = common::gpu() else { return };
    let samplers = Samplers::new(&device);
    let mut mips = MipGenerator::new(&device, &queue);
    let mut sim = OceanSim::new(&device, &queue, &mut mips, OceanParams::default());
    let mut c = WaveCaustics::new(&device, &queue, &sim, &mut mips, &samplers.lin_rep);
    let (_, _, flat) = headless::read_rgba16f(&device, &queue, c.target_texture(0), 0, 0);
    assert!(flat.iter().all(|p| p[0] == 1.0), "seeded flat");
    run_ocean(&device, &queue, &mut sim, 20);
    let mut enc = device.create_command_encoder(&Default::default());
    c.encode_render(&mut enc, [-0.41, 0.6, -0.88], caustics::BOTH);
    assert_eq!(c.needs_mipgen, caustics::BOTH);
    {
        let mut cp = enc.begin_compute_pass(&Default::default());
        c.encode_mips(&mut cp);
    }
    queue.submit([enc.finish()]);
    for (t, ch) in [(0, 0usize), (1, 0), (1, 1)] {
        let (w, _, px) = headless::read_rgba16f(&device, &queue, c.target_texture(t), 0, 0);
        let v: Vec<f64> = px.iter().map(|p| p[ch] as f64).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let (lo, hi) = v.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        eprintln!("caustics target {t} ({w}²) ch {ch}: mean {mean:.3} min {lo:.3} max {hi:.3}");
        assert!(v.iter().all(|x| x.is_finite()));
        assert!(mean > 0.2 && mean < 5.0 && hi > lo + 0.1, "caustic target {t} ch {ch} implausible");
    }
    // Sun below the horizon: one neutral clear, then nothing.
    let mut enc = device.create_command_encoder(&Default::default());
    c.encode_render(&mut enc, [0.0, -1.0, 0.0], caustics::BOTH);
    assert!(c.flat);
    c.encode_render(&mut enc, [0.0, -1.0, 0.0], caustics::BOTH);
    assert_eq!(c.needs_mipgen, 0);
    queue.submit([enc.finish()]);
}

#[test]
fn caustic_grids_and_snow_seeds_match_upstream() {
    let m = manifest();
    for s in caustics::CAUSTIC_SLICES {
        let g = caustics::build_caustic_grid(s.cells, s.margin);
        let k = |f: &str| m[&format!("caustics.{}.{f}", s.cells)].clone();
        assert_eq!(fnv(bytemuck::cast_slice(&g.verts)), k("verts.fnv"));
        assert_eq!(fnv(bytemuck::cast_slice(&g.indices)), k("indices.fnv"));
        assert_eq!(g.lod.to_string(), k("lod"));
        assert_eq!(g.indices.len().to_string(), k("count"));
    }
    assert_eq!(fnv(bytemuck::cast_slice(&marine_snow_seeds(6000))), m["snow.seeds.fnv"]);
}

fn spray_rocks() -> Vec<SprayRock> {
    let hero = island_height::hero_rock();
    coastal_memory::cove_rocks()
        .into_iter()
        .chain(coastal_memory::cove_piles())
        .map(|f| SprayRock { x: f.x, z: f.z, r: f.r, hero: false })
        .chain([SprayRock { x: hero.0, z: hero.1, r: 8.5, hero: true }])
        .collect()
}

fn sectors_match(name: &str, got: &[spray::SpraySector], want: &str) {
    let rows: Vec<Vec<f64>> = want.split(" ; ").map(|r| r.split(' ').map(|v| v.parse().unwrap()).collect()).collect();
    assert_eq!(got.len(), rows.len(), "{name} sector count");
    for (s, r) in got.iter().zip(&rows) {
        assert_eq!((s.first_instance as f64, s.count as f64), (r[0], r[1]), "{name} sector range");
        assert_eq!(s.aabb.as_slice(), &r[2..8], "{name} sector aabb");
    }
}

#[test]
fn spray_emitters_match_upstream() {
    let m = manifest();
    let map = shore_map::bake_shore_map_cpu(&island_height::island_height, 1800.0, 512, Some(&shore_map::rock_dome(island_height::hero_rock())));
    let em = spray::sample_emitters(&map.data, 512, 1800.0, 150_000);
    assert_eq!(em.count.to_string(), m["spray.breakerCount"]);
    assert_eq!((em.data.len() * 4).to_string(), m["spray.emit.bytes"]);
    assert_eq!(fnv(bytemuck::cast_slice(&em.data)), m["spray.emit.fnv"]);
    sectors_match("breaker", &em.sectors, &m["spray.breakerSectors"]);
    let rock = spray::pack_rock_emitters(&spray_rocks());
    assert_eq!(rock.count.to_string(), m["spray.rockCount"]);
    assert_eq!((rock.data.len() * 4).to_string(), m["spray.rock.bytes"]);
    assert_eq!(fnv(bytemuck::cast_slice(&rock.data)), m["spray.rock.fnv"]);
    sectors_match("rock", &rock.sectors, &m["spray.rockSectors"]);
}

/// Rgba16Float color + Depth32Float attachments for the 1x transparent pass.
struct Target {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    resolved_depth: wgpu::TextureView,
}

fn target(device: &wgpu::Device, w: u32, h: u32) -> Target {
    use wgpu::TextureFormat as F;
    use wgpu::TextureUsages as U;
    let color = tex(device, "color", w, h, 1, F::Rgba16Float, U::RENDER_ATTACHMENT | U::COPY_SRC);
    let depth = tex(device, "depth", w, h, 1, F::Depth32Float, U::RENDER_ATTACHMENT);
    let resolved = tex(device, "resolved-depth", w, h, 1, F::Depth32Float, U::TEXTURE_BINDING | U::RENDER_ATTACHMENT);
    Target { color_view: color.create_view(&Default::default()), color, depth_view: depth.create_view(&Default::default()), resolved_depth: resolved.create_view(&Default::default()) }
}

fn pass<'e>(enc: &'e mut wgpu::CommandEncoder, t: &Target) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("transparent"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.color_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
        ..Default::default()
    })
}

fn covered(device: &wgpu::Device, queue: &wgpu::Queue, t: &Target) -> usize {
    let (_, _, px) = headless::read_rgba16f(device, queue, &t.color, 0, 0);
    assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())), "non-finite output");
    px.iter().filter(|p| p[0] + p[1] + p[2] + p[3] > 1e-4).count()
}

#[test]
fn marine_snow_draws_underwater() {
    let Some((device, queue)) = common::gpu() else { return };
    let (w, h) = (320, 200);
    let shared = shared_buffer(&device);
    let cam = CameraState::look_at([5.0, -3.0, 5.0], [20.0, -4.0, 5.0], CameraState::FOV_Y, w as f64 / h as f64, CameraState::NEAR, CameraState::FAR);
    let mut slab = new_slab();
    pack(&mut slab, &cam, w, h, 3.0, 1800.0, true);
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));
    let mut snow = MarineSnow::new(&device, &shared, 6000);
    let t = target(&device, w, h);
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut p = pass(&mut enc, &t);
        snow.draw(&mut p); // invisible: draws nothing
        snow.visible = true;
        snow.draw(&mut p);
    }
    queue.submit([enc.finish()]);
    let n = covered(&device, &queue, &t);
    eprintln!("marine snow: {n} px covered");
    assert!(n > 50, "marine snow drew {n} px");
}

/// `pos` + yaw as the column-major model matrix `Floaters` writes.
fn yaw_matrix(pos: [f64; 3], yaw: f64) -> Mat4 {
    let (s, c) = (yaw.sin(), yaw.cos());
    [c as f32, 0.0, -s as f32, 0.0, 0.0, 1.0, 0.0, 0.0, s as f32, 0.0, c as f32, 0.0, pos[0] as f32, pos[1] as f32, pos[2] as f32, 1.0]
}

#[test]
fn spray_pipelines_draw() {
    let Some((device, queue)) = common::gpu() else { return };
    let (w, h) = (320, 200);
    let samplers = Samplers::new(&device);
    let mut mips = MipGenerator::new(&device, &queue);
    let mut sim = OceanSim::new(&device, &queue, &mut mips, OceanParams::default());
    run_ocean(&device, &queue, &mut sim, 10);
    let hero = island_height::hero_rock();
    let mut shore = shore_map::upload_shore_map(&device, &queue, shore_map::bake_island_shore_async(1800.0, 512, Some(hero)).join().unwrap());
    use wgpu::TextureFormat as F;
    use wgpu::TextureUsages as U;
    let rf = tex(&device, "rock-field", 1, 1, 4, F::Rgba16Float, U::TEXTURE_BINDING);
    let rfv = array_view(&rf);
    let sky = tex(&device, "sky", 1, 1, 6, F::Rgba16Float, U::TEXTURE_BINDING);
    let skyv = sky.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() });
    shore.rock_field = Some(rfv);
    let shared = shared_buffer(&device);
    let inputs = SprayInputs { shore: &shore.texture, travel: &shore.travel, surf: &shore.surf, history: &shore.history, rock_field: shore.rock_field.as_ref().unwrap(), sky_cube: &skyv, lin_rep: &samplers.lin_rep, lin_clamp: &samplers.lin_clamp };
    let mut spray = Spray::new(&device, &shared, &sim, &shore.cpu.data, shore.cpu.size, shore.cpu.extent, inputs, &spray_rocks(), 150_000);
    assert_eq!(spray.breaker_count, 150_000);

    // Jet ski running at 14 m/s along +x in open water, camera chasing it.
    let mut wake = JetWake::new();
    let mut pos = [200.0, 0.2, -300.0];
    for f in 0..90 {
        let t = f as f64 / 60.0;
        pos[0] = 200.0 + 14.0 * t;
        wake.update(t, pos, &yaw_matrix(pos, -std::f64::consts::FRAC_PI_2), 14.0, 1.0, 1.0);
    }
    assert!(wake.spraying, "JetWake should be spraying at speed");
    let cam = CameraState::look_at([pos[0] - 9.0, 3.0, pos[2] + 4.0], [pos[0], 0.5, pos[2]], CameraState::FOV_Y, w as f64 / h as f64, CameraState::NEAR, CameraState::FAR);
    let mut slab = new_slab();
    pack(&mut slab, &cam, w, h, 1.5, 1800.0, false);
    wake.pack(&mut slab);
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));

    let t = target(&device, w, h);
    let draw = |spray: &mut Spray, cam: &CameraState, jet: bool| {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut p = pass(&mut enc, &t);
            let eye = cam.eye.map(|v| v as f32);
            spray.draw(&mut p, &t.resolved_depth, sim.parity(), Some(eye), Some(&cam.view_proj_reversed_z), false, jet);
        }
        queue.submit([enc.finish()]);
        covered(&device, &queue, &t)
    };
    let jet_px = draw(&mut spray, &cam, true);
    eprintln!("spray (jet + breakers in view): {jet_px} px");
    assert!(jet_px > 20, "jet spray drew {jet_px} px");

    // Surf band at the beach: breaker sectors draw, culling on.
    let beach = CameraState::look_at([0.0, 6.0, -420.0], [0.0, 0.0, -360.0], CameraState::FOV_Y, w as f64 / h as f64, CameraState::NEAR, CameraState::FAR);
    pack(&mut slab, &beach, w, h, 4.0, 1800.0, false);
    JetWake::new().pack(&mut slab);
    queue.write_buffer(&shared, 0, bytemuck::cast_slice(&slab[..]));
    let surf_px = draw(&mut spray, &beach, false);
    eprintln!("spray (beach breakers): {surf_px} px");
}

const MESH_WGSL: &str = r#"
struct U { viewProj: mat4x4f, light: vec4f };
@group(0) @binding(0) var<uniform> u: U;
struct V { @builtin(position) clip: vec4f, @location(0) n: vec3f, @location(1) c: vec3f };
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) c: vec3f) -> V {
  return V(u.viewProj * vec4f(p, 1.0), n, c);
}
@fragment fn fs(i: V) -> @location(0) vec4f {
  let n = normalize(i.n);
  let d = max(dot(n, normalize(u.light.xyz)), 0.0);
  let sky = 0.35 + 0.25 * n.y;
  return vec4f(i.c * (sky + 0.9 * d), 1.0);
}
"#;

/// Test-only viewer (not an upstream shader): vertex colour, sky + sun lambert.
#[test]
fn jet_ski_mesh_renders_alone() {
    let Some((device, queue)) = common::gpu() else { return };
    let (w, h) = (960u32, 600u32);
    let t = floater_meshes::get_floater_template(floater_meshes::FloaterKind::JetSki);
    let mesh = &t.mesh;
    assert_eq!(mesh.vertex_count(), jet_ski_mesh::jet_ski_geometry().vertex_count());
    let n = mesh.vertex_count();
    let mut verts = Vec::with_capacity(n * 9);
    for i in 0..n {
        verts.extend_from_slice(&mesh.positions[i * 3..i * 3 + 3]);
        verts.extend_from_slice(&mesh.normals[i * 3..i * 3 + 3]);
        verts.extend_from_slice(&mesh.colors[i * 3..i * 3 + 3]);
    }
    use wgpu::util::DeviceExt;
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("jetski-vb"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX });
    let c = t.center;
    let s = t.size[0].max(t.size[2]);
    let target_pt = [c[0], c[1], c[2]];
    let eye = [c[0] - 0.95 * s, c[1] + 0.55 * s, c[2] + 0.75 * s];
    let cam = CameraState::look_at(eye, target_pt, 0.6, w as f64 / h as f64, 0.05, 100.0);
    let mut u = [0f32; 20];
    u[..16].copy_from_slice(&cam.view_proj_reversed_z);
    u[16..19].copy_from_slice(&[-0.4, 0.8, 0.5]);
    let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("jetski-u"), contents: bytemuck::cast_slice(&u), usage: wgpu::BufferUsages::UNIFORM });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("jetski-view"), source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()) });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("jetski-view"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 36, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3] })],
        },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8UnormSrgb.into())] }),
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }] });
    use wgpu::TextureUsages as U;
    let color = tex(&device, "jetski-color", w, h, 1, wgpu::TextureFormat::Rgba8UnormSrgb, U::RENDER_ATTACHMENT | U::COPY_SRC);
    let depth = tex(&device, "jetski-depth", w, h, 1, wgpu::TextureFormat::Depth32Float, U::RENDER_ATTACHMENT);
    let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("jetski"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.55, g: 0.62, b: 0.7, a: 1.0 }), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bg, &[]);
        p.set_vertex_buffer(0, vb.slice(..));
        p.draw(0..n as u32, 0..1);
    }
    queue.submit([enc.finish()]);
    let rgba = common::read_rgba8(&device, &queue, &color);
    let bgc = [rgba[0], rgba[1], rgba[2]];
    let fg = rgba.chunks(4).filter(|p| p[..3] != bgc).count();
    let frac = fg as f64 / (w * h) as f64;
    eprintln!("jet ski covers {:.1}% of the frame ({n} vertices)", frac * 100.0);
    assert!(frac > 0.08, "jet ski barely visible ({frac})");
    if std::fs::create_dir_all(OUT2).is_ok() {
        let path = format!("{OUT2}uw2-jetski-mesh.png");
        match image::save_buffer(&path, &rgba, w, h, image::ColorType::Rgba8) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => eprintln!("could not write {path}: {e}"),
        }
    }
}
