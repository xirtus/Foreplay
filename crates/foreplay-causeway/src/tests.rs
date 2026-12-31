// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::{Build, Crack, Layer, Net, Road};
use std::collections::BTreeMap;
use std::sync::OnceLock;

fn mud(shrink: f32) -> crate::Broken {
    Net { from: [0.0, 0.0], size: [1.0, 1.0], pitch: 0.02, reach: 0.05, seed: 3, steps: 6, shortest: 6 }
        .fracture(|_, _| Layer { shrink: [shrink; 2], strength: 0.5 })
}
fn country() -> &'static Road {
    static R: OnceLock<Road> = OnceLock::new();
    R.get_or_init(|| Road::new(Build::country(4)))
}
fn dirt() -> &'static Road {
    static R: OnceLock<Road> = OnceLock::new();
    R.get_or_init(|| Road::new(Build::dirt(4)))
}

#[test]
fn a_layer_that_barely_shrinks_does_not_crack() {
    let b = mud(0.2);
    assert!(b.cracks.is_empty());
    assert_eq!(b.pieces.len(), 1);
}

#[test]
fn drying_mud_breaks_into_closed_plates_and_the_same_way_every_time() {
    let b = mud(1.6);
    let plates = b.pieces.iter().filter(|p| p[2] > 0.002).count();
    assert!(plates > 10, "{plates} plates");
    let area: f32 = b.pieces.iter().map(|p| p[2]).sum();
    assert!((area - 1.0).abs() < 0.1, "plates cover {area} m2 of 1");
    assert_eq!(b.cracks, mud(1.6).cracks);
}

#[test]
fn a_crack_runs_instead_of_leaving_ticks() {
    // pulled along z only: cracks must cross the strip from side to side
    let b = Net { from: [0.0, 0.0], size: [2.0, 6.0], pitch: 0.06, reach: 0.8, seed: 5, steps: 8, shortest: 6 }
        .fracture(|_, _| Layer { shrink: [0.0, 1.0], strength: 0.6 });
    let mut span: BTreeMap<u32, [f32; 2]> = BTreeMap::new();
    for c in &b.cracks {
        let s = span.entry(c.line).or_insert([f32::MAX, f32::MIN]);
        *s = [s[0].min(c.a[0]), s[1].max(c.a[0])];
    }
    let across = span.values().filter(|s| s[1] - s[0] > 1.7).count();
    assert!(across >= 2, "{across} cracks run right across");
}

#[test]
fn cold_cracks_cross_an_old_road_and_wheels_break_its_tracks() {
    let r = country();
    let length = |c: &Crack| ((c.b[0] - c.a[0]).powi(2) + (c.b[1] - c.a[1]).powi(2)).sqrt();
    let near = |x0: f32, x1: f32| r.cracks.iter().filter(|(c, _)| c.a[0].abs() > x0 && c.a[0].abs() < x1).map(|(c, _)| length(c)).sum::<f32>() / (x1 - x0);
    // outer wheel track against the strip between the tracks
    assert!(near(2.3, 2.6) > 3.0 * near(1.5, 1.8), "{} {}", near(2.3, 2.6), near(1.5, 1.8));
    let widest = r.cracks.iter().map(|(c, _)| c.open[0]).fold(0.0, f32::max);
    assert!(widest > 0.003 && widest < 0.03, "widest crack {widest} m");
}

#[test]
fn rain_stands_in_low_places_and_makes_them_slippery() {
    let mut wet = dirt().clone();
    wet.rain(0.05);
    let deep = wet.cells.iter().filter(|c| c.water > 0.005).count();
    assert!(deep > 500 && deep < wet.cells.len() / 4, "{deep} cells under water");
    let mut wet = country().clone();
    wet.rain(0.012);
    let (x, z) = (1.6, 12.0);
    let (a, b) = (country().contact(x, z, 25.0), wet.contact(x, z, 25.0));
    assert!(b.grip < a.grip && b.grip > 0.05, "dry {} wet {}", a.grip, b.grip);
    assert!(dirt().contact(0.5, z, 25.0).grip < a.grip);
}

#[test]
fn the_shader_is_valid_and_agrees_on_sizes() {
    let stills = [
        foreplay_wetness::WET_LOOK_WGSL,
        foreplay_soil::PIECE_LOOK_WGSL,
        crate::ROAD_STONE_WGSL,
        crate::ROAD_SURFACE_WGSL,
        crate::ROAD_LIGHT_WGSL,
        crate::ROAD_LAND_WGSL,
    ]
    .join("\n");
    let live = [foreplay_quarry::ROCK_LOOK_WGSL, crate::ROAD_LIVE_WGSL].join("\n");
    for src in [stills, live] {
        valid(&src);
    }
}

fn valid(src: &str) {
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("{}", e.emit_to_string(src)),
    };
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    if let Err(e) = v.validate(&module) {
        panic!("{}", e.emit_to_string(src));
    }
}

/// Stones and earth are only ever moved.
#[cfg(feature = "iguazu")]
#[test]
fn a_spinning_wheel_moves_stones_and_earth_but_makes_none() {
    use crate::wheel::{Spray, Wheel};
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no graphics adapter");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let mut road = dirt().clone();
    let height = |r: &Road| r.cells.iter().map(|c| f64::from(c.h)).sum::<f64>() * 1e-4;
    let (before, had) = (height(&road), road.loose.len());
    let mut spray = Spray::new(&dev, &queue, &road, 4096).expect("spray");
    let mut wheel = Wheel { x: -0.78, z: 4.0, radius: 0.33, half: 0.11, speed: 4.5, slip: 1.5 };
    for _ in 0..90 {
        spray.step(&dev, &queue, &mut road, &mut wheel, 1.0 / 120.0).expect("step");
    }
    let (air, gone) = spray.away();
    let dug = spray.dug();
    assert!(air > 50 && spray.freed() > 300, "{air} in the air, {} freed", spray.freed());
    assert_eq!(had + spray.freed(), road.loose.len() + air + gone);
    assert!((dug.rut - dug.stones - dug.dust).abs() < 1e-12);
    assert!((before - height(&road) - dug.rut).abs() < 0.02 * dug.rut, "rut {} against {}", before - height(&road), dug.rut);
}

/// Detail too fine to see fades into its average, so the average has to be the right one:
/// otherwise the road changes colour where a renderer switches to coarser detail.
#[cfg(feature = "render")]
#[test]
fn a_road_keeps_its_colour_from_near_to_far() {
    use wgpu::util::DeviceExt;
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no graphics adapter");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    const SIZES: usize = 9;
    const KINDS: usize = 5;
    let src = [
        foreplay_soil::PIECE_LOOK_WGSL,
        crate::ROAD_STONE_WGSL,
        r"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn mean(@builtin(global_invocation_id) id: vec3<u32>) {
    let px = 0.0002 * pow(2.0, f32(id.x));
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 2048u; i++) {
        let p = 0.6 * vec2<f32>(rf(i * 7u + id.z, 1u), rf(i * 7u + id.z, 2u));
        var b: Bed;
        if (id.y < 3u) { b = asphalt(p, px, 0.5 * f32(id.y), 0.0, Laid(0.011, 0.0011, 0.75, 4u)); }
        else { b = gravel_bed(p, px, 0.022, 0.3 + 0.5 * f32(id.y - 3u), 0.35, vec3<f32>(0.215, 0.178, 0.132), 4u); }
        sum += vec4<f32>(b.c, b.h);
    }
    out[(id.y * 9u + id.x) * 16u + id.z] = sum / 2048.0;
}",
    ]
    .join("\n");
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("mean"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = (SIZES * KINDS * 16 * 16) as u64;
    let out = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let back = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &vec![0; bytes as usize], usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ });
    let group = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }] });
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SIZES as u32, KINDS as u32, 16);
    }
    enc.copy_buffer_to_buffer(&out, 0, &back, 0, bytes);
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let v: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&back.slice(..).get_mapped_range().expect("mapped"));
    let mut worst = 0.0f32;
    for kind in 0..KINDS {
        let mean: Vec<[f32; 4]> = (0..SIZES)
            .map(|s| [0, 1, 2, 3].map(|a| v[(kind * SIZES + s) * 16..][..16].iter().map(|m| m[a]).sum::<f32>() / 16.0))
            .collect();
        println!("kind {kind}");
        for (s, m) in mean.iter().enumerate() {
            println!("  {:6.2} mm: {:.4} {:.4} {:.4}  {:+.2} mm", 0.2 * (1 << s) as f32, m[0], m[1], m[2], m[3] * 1000.0);
            for a in 0..3 {
                worst = worst.max((m[a] / mean[0][a] - 1.0).abs());
            }
        }
    }
    assert!(worst < 0.07, "colour is off by {:.0} % at some distance", worst * 100.0);
}

/// Climbs, dips, hillsides and bends everywhere, but none a car could not take.
#[test]
fn nothing_is_ever_flat_and_nothing_is_a_cliff() {
    let lie = crate::Lie { hills: 1.0, bends: 5.0, ..crate::Lie::FLAT };
    let (mut low, mut high, mut steepest, mut level) = (f32::MAX, f32::MIN, 0.0f32, 0);
    for k in 0..1000 {
        let z = k as f32 * 0.2;
        let climb = (lie.height(0.0, z + 0.1) - lie.height(0.0, z - 0.1)) / 0.2;
        (low, high) = (low.min(lie.height(0.0, z)), high.max(lie.height(0.0, z)));
        steepest = steepest.max(climb.abs());
        level = if climb.abs() < 0.01 { level + 1 } else { 0 };
        assert!(level < 15, "3 m of flat road at {z}");
        assert!((lie.middle(z + 0.1).0 - lie.middle(z - 0.1).0).abs() / 0.2 < 0.9);
    }
    assert!(high - low > 2.0 && steepest < 0.25, "{low}..{high} m, {steepest}");
    assert_eq!(crate::Lie::FLAT.place(1.5, 40.0), [1.5, 0.0, 40.0]);
}

/// A hillside with a bent road, a hollow in it, and a hollow beside it with a lip downhill.
fn hillside() -> crate::Land {
    let (n, cell) = (200usize, 0.08f32);
    let mut h = vec![0.0f32; n * n];
    for (k, h) in h.iter_mut().enumerate() {
        let (x, z) = ((k % n) as f32 * cell - 8.0, (k / n) as f32 * cell - 8.0);
        *h = 40.0 + 0.15 * x - 0.35 * (-((x - 1.0).powi(2) + z * z) / 0.5).exp();
    }
    let none = vec![0.0f32; n * n];
    let way = (0..=20)
        .map(|k| {
            let a = k as f32 * 0.05 - 0.5;
            crate::Way { x: 12.0 * a.cos() - 12.0, z: 12.0 * a.sin(), half: 1.0 }
        })
        .collect();
    let masks = crate::land::Masks { hard: &none, tone: &none, bare: &none, washed: &none, fill_m: &none, trodden: &none, packed: &none };
    crate::Land::new(n, [-8.0; 2], cell, &h, &masks, way, 1.0)
}

/// A road along the foot of a steep bank 3 m high.
#[cfg(feature = "render")]
#[test]
fn a_bank_has_overhangs_and_leaves_the_road_free() {
    let (n, cell) = (120usize, 0.1f32);
    let h: Vec<f32> = (0..n * n).map(|k| 3.0 * foreplay_lattice::util::smooth(1.6, 3.4, (k % n) as f32 * cell - 6.0)).collect();
    let (none, hard) = (vec![0.0f32; n * n], vec![0.8f32; n * n]);
    let masks = crate::land::Masks { hard: &hard, tone: &none, bare: &none, washed: &none, fill_m: &none, trodden: &none, packed: &none };
    let way = (0..12).map(|k| crate::Way { x: 0.0, z: k as f32 - 5.5, half: 1.0 }).collect();
    let land = crate::Land::new(n, [-6.0; 2], cell, &h, &masks, way, 1.0);
    assert!(land.bare(0.0, 0.0) == 0.0 && land.bare(2.5, 0.0) > 0.5, "{}", land.bare(2.5, 0.0));
    let made = crate::bank::banks(&land, [0.0, -5.0], [0.0, 1.0], 30.0);
    let all: Vec<_> = made.iter().flat_map(|p| &p.lods[0].vertices).collect();
    assert!(all.len() > 10_000, "{} points", all.len());
    let (mut under, mut rock) = (0, 0);
    for v in &all {
        let [x, y, z] = v.pos;
        assert!(v.pos.iter().chain(&v.normal).all(|a| a.is_finite()));
        if x.abs() < 1.0 {
            assert!(y < land.height(x, z) + 0.03, "rock in the road at {x} {z}");
        }
        under += usize::from(v.normal[1] < -0.3);
        rock += usize::from(v.uv[1] > 0.5);
    }
    assert!(under * 50 > all.len() && rock * 3 > all.len(), "{under} face down, {rock} rock, of {}", all.len());
}

#[test]
fn a_road_on_land_finds_its_way_there_and_back() {
    let land = hillside();
    for (u, s) in [(0.0, 3.0), (-1.2, 6.0), (1.4, 8.5)] {
        let [x, z] = land.spot(u, s);
        let p = land.plot(x, z);
        // a grid point is up to 6 cm away
        assert!((p.u - u).abs() < 0.08 && (p.s - s).abs() < 0.12, "{u} {s} came back as {} {}", p.u, p.s);
    }
}

#[test]
fn rain_stands_level_in_a_hollow_and_nowhere_else() {
    let mut land = hillside();
    land.rain(0.05);
    let wet: Vec<_> = land.plots.iter().enumerate().filter(|(_, p)| p.water > p.h).collect();
    assert!(!wet.is_empty(), "the hollow stays dry");
    let level = wet[0].1.water;
    for (k, p) in wet {
        let (x, z) = ((k % land.n) as f32 * land.cell - 8.0, (k / land.n) as f32 * land.cell - 8.0);
        assert!((p.water - level).abs() < 1e-4, "the water slopes");
        assert!(p.water - p.h < 0.0501, "deeper than the shower");
        assert!((x - 1.0).hypot(z) < 1.5, "water on the open slope at {x} {z}");
    }
}

/// A bike trail that crosses an animal path on a slope.
#[test]
fn small_paths_wear_the_grass_off_and_know_their_way() {
    use crate::land::{Trail, Tread};
    let (n, cell) = (200usize, 0.08f32);
    let at = |k: usize| ((k % n) as f32 * cell - 8.0, (k / n) as f32 * cell - 8.0);
    let h: Vec<f32> = (0..n * n).map(|k| 0.2 * at(k).0).collect();
    let none = vec![0.0f32; n * n];
    let wear: Vec<f32> = (0..n * n)
        .map(|k| {
            let (x, z) = at(k);
            (0.95 * f32::from(u8::from(x.abs() < 0.5))).max(0.4 * f32::from(u8::from((z - 4.0).abs() < 0.2)))
        })
        .collect();
    let masks = crate::land::Masks { hard: &none, tone: &none, bare: &none, washed: &none, fill_m: &none, trodden: &wear, packed: &wear };
    let line = |a: [f32; 2], b: [f32; 2], half: f32| (0..=16).map(|k| k as f32 / 16.0).map(|t| crate::Way { x: a[0] + (b[0] - a[0]) * t, z: a[1] + (b[1] - a[1]) * t, half }).collect::<Vec<_>>();
    let mut land = crate::Land::new(n, [-8.0; 2], cell, &h, &masks, line([-7.0, -7.5], [7.0, -7.5], 0.5), 0.6);
    land.lay_trails(vec![
        Trail { tread: Tread::Bike, way: line([0.0, -6.0], [0.0, 7.0], 0.55), rides: Vec::new() },
        Trail { tread: Tread::Animal, way: line([-7.0, 4.0], [7.0, 4.0], 0.2), rides: Vec::new() },
    ]);
    let ride = land.plot(0.2, 0.0);
    assert!(ride.tread == Tread::Bike && (ride.across.abs() - 0.2).abs() < 0.06 && (ride.on - 6.0).abs() < 0.1, "{ride:?}");
    let walk = land.plot(4.0, 4.0);
    assert!(walk.tread == Tread::Animal && walk.on > 10.0, "{walk:?}");
    let green = |x: f32, z: f32| (0..20).map(|k| land.plot(x, z + 0.08 * k as f32).green).sum::<f32>() / 20.0;
    let along = |z: f32| (0..20).map(|k| land.plot(3.0 + 0.08 * k as f32, z).green).sum::<f32>() / 20.0;
    assert!(green(0.0, 0.0) < 0.05 && green(3.0, 0.0) > 0.7, "{} on the trail, {} beside it", green(0.0, 0.0), green(3.0, 0.0));
    assert!(along(4.0) < along(2.5) - 0.2, "an animal path of {} in grass of {}", along(4.0), along(2.5));
    // it runs along z here, one way or the other
    assert!(land.heading(0.1, 0.0).sin().abs() > 0.99, "{}", land.heading(0.1, 0.0));
}

#[test]
#[ignore]
fn bench_causeway_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    fn measure(name: &str, rounds: usize, mut f: impl FnMut() -> usize) {
        black_box(f());
        let mut ms = Vec::with_capacity(rounds);
        let mut chk = 0;
        for _ in 0..rounds {
            let t0 = Instant::now();
            chk = f();
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "BENCH {name}: min={:.2} p50={:.2} p99={:.2} ms chk={chk}",
            ms[0],
            ms[ms.len() / 2],
            ms[(ms.len() * 99 / 100).min(ms.len() - 1)]
        );
    }

    measure("road_country", 3, || {
        let r = Road::new(black_box(Build::country(4)));
        r.cells.len() + r.cracks.len() * 17
    });
    measure("road_dirt", 3, || {
        let r = Road::new(black_box(Build::dirt(4)));
        r.cells.len() + r.cracks.len() * 17
    });
    measure("mud_fracture", 5, || {
        let b = mud(black_box(1.6));
        b.cracks.len() * 13 + b.pieces.len()
    });
    let base_land = hillside();
    measure("land_rain", 5, || {
        let mut l = base_land.clone();
        l.rain(black_box(0.05));
        l.plots.iter().filter(|p| p.water > p.h).count()
    });
    #[cfg(feature = "render")]
    {
        let (n, cell) = (120usize, 0.1f32);
        let h: Vec<f32> = (0..n * n)
            .map(|k| 3.0 * foreplay_lattice::util::smooth(1.6, 3.4, (k % n) as f32 * cell - 6.0))
            .collect();
        let (none, hard) = (vec![0.0f32; n * n], vec![0.8f32; n * n]);
        let masks = crate::land::Masks { hard: &hard, tone: &none, bare: &none, washed: &none, fill_m: &none, trodden: &none, packed: &none };
        let way = (0..12).map(|k| crate::Way { x: 0.0, z: k as f32 - 5.5, half: 1.0 }).collect();
        let bank_land = crate::Land::new(n, [-6.0; 2], cell, &h, &masks, way, 1.0);
        measure("bank_cook", 2, || {
            let made = crate::bank::banks(black_box(&bank_land), [0.0, -5.0], [0.0, 1.0], 30.0);
            made.iter().map(|p| p.lods[0].vertices.len() * 7 + p.lods[0].indices.len()).sum()
        });
    }
}
