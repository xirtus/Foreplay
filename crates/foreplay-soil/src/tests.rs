use crate::*;

fn patch() -> Soil {
    Soil::forest(200, 0.01, 7, true)
}

fn close(a: [f64; LAYERS], b: [f64; LAYERS], rel: f64) {
    for q in 0..LAYERS {
        let tol = rel * a[q].abs().max(1e-3);
        assert!(
            (a[q] - b[q]).abs() <= tol,
            "layer {q}: {} vs {}",
            a[q],
            b[q]
        );
    }
}

#[test]
fn layers_lie_in_order() {
    let s = patch();
    let tx = s.texels();
    let nn = s.n * s.n;
    for k in 0..nn {
        let [_, b1, b2, b3] = tx[k];
        let [b4, bed, it, _] = tx[nn + k];
        assert!(
            it >= b1 - 1e-5 && b1 >= b2 && b2 >= b3 && b3 >= b4 && b4 >= bed,
            "column {k}: {it} {b1} {b2} {b3} {b4} {bed}"
        );
        assert!(s.top[k] >= it - 1e-6);
    }
    // somewhere moss, somewhere bare litter, and the path shows humus
    let moss = (0..nn)
        .filter(|&k| s.surface_horizon(k) == Horizon::Moss)
        .count();
    let litter = (0..nn)
        .filter(|&k| s.surface_horizon(k) == Horizon::Litter)
        .count();
    assert!(
        moss > nn / 20 && litter > nn / 20,
        "moss {moss} litter {litter}"
    );
}

#[test]
fn digging_and_spilling_keep_the_books() {
    let mut s = patch();
    let before = s.mass();
    let got = s.dig(0.2, 0.1, 0.18, 0.30);
    // a 30 cm pit goes through moss/litter, humus, into the topsoil
    assert!(got.kg[Horizon::Humus.index()] > 0.0);
    assert!(got.kg[Horizon::Topsoil.index()] > 1.0, "{:?}", got.kg);
    let mut mid = s.mass();
    for q in 0..LAYERS {
        mid[q] += got.kg[q] as f64;
    }
    close(before, mid, 1e-4);
    s.spill(-0.4, -0.3, 0.12, &got);
    close(before, s.mass(), 1e-4);
    // the heap stands but not steeper than damp loam holds
    let (i, j) = s.at(-0.4, -0.3).unwrap();
    let k = s.idx(i, j);
    assert!(s.turned_depth(k) > 0.02, "heap {}", s.turned_depth(k));
}

#[test]
fn the_pit_shows_its_walls() {
    let mut s = patch();
    let rim = s.height(0.0, 0.0);
    s.dig(0.0, 0.0, 0.2, 0.35);
    let floor = s.height(0.0, 0.0);
    assert!(rim - floor > 0.3, "pit only {} deep", rim - floor);
    // just outside, the column is whole
    let (i, j) = s.at(0.26, 0.0).unwrap();
    assert!(s.t[s.idx(i, j)][Horizon::Humus.index()] > 0.01);
}

#[test]
fn a_step_crushes_moss_and_squeezes_water() {
    let mut s = patch();
    let nn = s.n * s.n;
    let k = (0..nn)
        .filter(|&k| s.surface_horizon(k) == Horizon::Moss)
        .max_by(|&a, &b| s.t[a][0].total_cmp(&s.t[b][0]))
        .unwrap();
    s.wet[k].sat = 0.8;
    let (x, z) = s.centre(k % s.n, k / s.n);
    let before = s.mass();
    let t0 = s.t[k][0];
    let sink = s.press(x, z, 0.13, 0.05, 0.3, 80.0);
    assert!(sink > 0.005, "sank {sink}");
    assert!(s.t[k][0] < 0.7 * t0, "moss only {} of {}", s.t[k][0], t0);
    assert!(s.wet[k].film > 0.0, "no water squeezed out");
    close(before, s.mass(), 1e-6);
    // ten minutes on, the moss has sprung most of the way back
    for _ in 0..60 {
        s.step(10.0, 0.0);
    }
    assert!(s.t[k][0] > 0.7 * t0, "moss {} of {}", s.t[k][0], t0);
}

#[test]
fn rain_soaks_and_pools_without_losing_water() {
    let mut s = patch();
    s.dig(0.0, 0.0, 0.15, 0.12);
    let w0 = s.water();
    let mm_h = 25.0;
    let dt = 5.0;
    let steps = 120;
    for _ in 0..steps {
        s.step(dt, mm_h);
    }
    let fell = foreplay_wetness::rain_m_per_s(mm_h) as f64
        * (dt * steps as f32) as f64
        * (s.size() as f64).powi(2);
    // some drains down and runs off the edges; most is still here
    let w1 = s.water();
    assert!(w1 > w0, "no water held");
    assert!(
        w1 - w0 <= fell * 1.001,
        "made water: {} > {}",
        w1 - w0,
        fell
    );
    let sat: f32 = s.wet.iter().map(|w| w.sat).sum::<f32>() / s.wet.len() as f32;
    assert!(sat > 0.5, "mean saturation {sat}");
}

#[test]
fn shader_is_valid_wgsl() {
    let module = naga::front::wgsl::parse_str(SOIL_LOOK_WGSL).expect("soil_look.wgsl parses");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("soil_look.wgsl validates");
}

#[test]
fn pieces_lie_on_the_ground_and_repeat() {
    use crate::{Shapes, Window, scatter};
    let shapes = Shapes::grow(5);
    for p in &shapes.all {
        assert!(p.reach.is_finite() && p.reach > 0.1);
        let mut last = usize::MAX;
        for m in &p.lods {
            assert!(m.i.iter().all(|&k| (k as usize) < m.v.len()));
            assert!(m.v.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
            assert!(
                m.triangles() < last,
                "each level is lighter than the one before"
            );
            last = m.triangles();
        }
    }
    let mut s = Soil::forest(120, 0.01, 11, true);
    let spoil = s.dig(0.1, 0.0, 0.12, 0.3);
    s.spill(-0.25, 0.0, 0.1, &spoil);
    let w = Window {
        x: 0.0,
        z: 0.0,
        half: 0.4,
    };
    let f = scatter(&s, &shapes, w, 7);
    assert!(f.pieces.len() > 2000, "{} pieces", f.pieces.len());
    for q in &f.pieces {
        let [x, y, z] = q.at();
        assert!((q.proto as usize) < shapes.all.len());
        assert!(q.m.iter().flatten().all(|v| v.is_finite()));
        // nothing hangs in the air: a rim or a pile can carry a piece a little over its column
        let near = (-6..=6)
            .flat_map(|a| (-6..=6).map(move |b| (a, b)))
            .map(|(a, b)| s.height(x + a as f32 * 0.01, z + b as f32 * 0.01))
            .fold(f32::MIN, f32::max);
        assert!(y < near + 0.09, "piece at {x} {y} {z} floats over {near}");
    }
    let again = scatter(&s, &shapes, w, 7);
    assert_eq!(f.pieces, again.pieces);
}

#[test]
fn piece_shaders_are_valid_wgsl() {
    let live = format!("{}\n{}", crate::LIGHT_MEMORY_WGSL, crate::LIVE_WGSL);
    for (name, last) in [("still", crate::PIECES_WGSL), ("live", &live)] {
        let src = [
            foreplay_wetness::WET_LOOK_WGSL,
            crate::PIECE_LOOK_WGSL,
            crate::PIECE_LIGHT_WGSL,
            last,
        ]
        .join("\n");
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

#[test]
fn mulch_comes_apart_and_keeps_its_books() {
    use crate::{Mulch, Shapes};
    let shapes = Shapes::grow(5);
    let bed = |wet: f32| Mulch::lay(&shapes, (0.0, 0.0), 0.16, 0.05, wet, 3, |_, _| 0.0);
    let grab = |wet: f32| {
        let mut m = bed(wet);
        let before = m.kg();
        let h = m.pull(0.0, 0.0, 0.04, 6);
        assert!(
            (m.kg() + h.kg() - before).abs() < 1e-5 * before.max(1.0),
            "bed {} + hand {} != {before}",
            m.kg(),
            h.kg()
        );
        assert!(!h.sheets.is_empty());
        h
    };
    let (dry, wet) = (grab(0.05), grab(0.8));
    println!(
        "dry: {} leaves, {:.2} N; wet: {} leaves, {} torn, {:.2} N",
        dry.sheets.len(),
        dry.force,
        wet.sheets.len(),
        wet.torn,
        wet.force
    );
    assert!(
        wet.sheets.len() > dry.sheets.len(),
        "wet mulch lifts in mats"
    );
    assert!(wet.force > dry.force);
    // the pack gets older downward
    let m = bed(0.5);
    let n = m.sheets.len();
    let mean = |s: &[crate::mulch::Sheet]| s.iter().map(|q| q.decay).sum::<f32>() / s.len() as f32;
    assert!(mean(&m.sheets[..n / 4]) > mean(&m.sheets[3 * n / 4..]) + 0.3);
}

#[test]
fn one_sided_shapes_face_outward() {
    // the live renderer skips the backs of solid pieces, so their triangles must wind outward
    let shapes = crate::Shapes::grow(5);
    for (n, p) in shapes.all.iter().enumerate().filter(|(_, p)| !p.two_sided) {
        for (l, m) in p.lods.iter().enumerate() {
            let volume: f32 =
                m.i.chunks_exact(3)
                    .map(|t| {
                        let [a, b, c] = [t[0], t[1], t[2]].map(|i| m.v[i as usize].pos);
                        a[0] * (b[1] * c[2] - b[2] * c[1])
                            + a[1] * (b[2] * c[0] - b[0] * c[2])
                            + a[2] * (b[0] * c[1] - b[1] * c[0])
                    })
                    .sum();
            assert!(volume > 0.0, "shape {n} ({:?}) level {l}: {volume}", p.kind);
        }
    }
}

/// Baking only around a change gives the same bytes as baking the whole floor again.
#[cfg(feature = "render")]
#[test]
fn light_memory_refreshed_in_part_equals_whole() {
    use crate::live::LiveFloor;
    use crate::render::Shot;
    use crate::{Shapes, Window, scatter};
    let instance = wgpu::Instance::default();
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        eprintln!("no graphics adapter: skipped");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: LiveFloor::limits(100_000).using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    let shapes = Shapes::grow(5);
    let soil = Soil::forest(200, 0.01, 11, false);
    let w = Window {
        x: 0.0,
        z: 0.0,
        half: 0.6,
    };
    let before = scatter(&soil, &shapes, w, 7);
    // clear a hand's breadth off centre, as a rake would
    let (x, z, r) = (0.35, -0.30, 0.05);
    let near = |p: &crate::Piece| (p.at()[0] - x).hypot(p.at()[2] - z);
    let mut after = before.pieces.clone();
    after.retain(|p| near(p) > r);
    let gone = before.pieces.len() - after.len();
    assert!(gone > 10, "only {gone} pieces cleared");
    // the largest piece reaches this far from where it is placed
    let r = r + 0.15;
    let shot = Shot {
        width: 32,
        height: 32,
        eye: [0.0, 1.0, 0.8],
        target: [0.0, 0.0, 0.0],
        ..Default::default()
    };
    let read = |live: &mut LiveFloor| {
        live.draw(&dev, &queue, &shot);
        let from = live.memory();
        let to = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: from.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
        queue.submit([enc.finish()]);
        to.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        to.slice(..).get_mapped_range().expect("mapped").to_vec()
    };
    let mut live = LiveFloor::new(&dev, &before, &shapes).expect("live");
    live.set_floor(&dev, &before.pieces, None).expect("floor");
    let old = read(&mut live);
    live.set_floor(&dev, &after, Some((x, z, r)))
        .expect("floor");
    let part = read(&mut live);
    live.set_floor(&dev, &after, None).expect("floor");
    let whole = read(&mut live);
    assert!(old != whole, "clearing a spot changed nothing");
    let off = part.iter().zip(&whole).filter(|(a, b)| a != b).count();
    assert_eq!(off, 0, "bytes left stale");
}

#[test]
fn spill_at_grid_corner_respects_sentinel_padding_and_conserves_mass() {
    let mut s = Soil::forest(80, 0.01, 13, false);
    let before = s.mass();
    let spoil = s.dig(0.0, 0.0, 0.14, 0.25);
    let (ox, oz) = s.origin;
    s.spill(ox + 0.015, oz + 0.015, 0.09, &spoil);
    close(before, s.mass(), 1e-4);
    for k in 0..s.n * s.n {
        assert!(s.top[k].is_finite());
        assert!(s.turned_depth(k).is_finite());
    }
    // Dry step exercises the zero-runoff early-return path without changing water mass.
    let w0 = s.water();
    s.step(0.0, 0.0);
    assert_eq!(s.water(), w0);
}

#[test]
fn apply_contact_handles_kinds_flat_slip_and_bad_inputs_directly() {
    use foreplay_ground::GroundContact;
    use std::f32::consts::FRAC_PI_2;

    let make = || {
        let mut s = Soil::forest(80, 0.02, 5, false);
        s.origin = (-0.8, -0.8);
        let moss = Horizon::Moss.index();
        let rho = Horizon::Moss.stuff().rho;
        for k in 0..s.n * s.n {
            s.kg[k][moss] = 0.03 * rho;
            s.t[k][moss] = 0.03;
            s.wet[k].sat = 0.8;
            s.wet[k].film = 0.0;
            s.stone[k] = f32::MIN;
            s.top[k] = s.in_place_top(k) + s.turned_depth(k);
        }
        s
    };

    // Paw print presses a rounded patch at the centre only.
    let mut s_paw = make();
    let mass_before = s_paw.mass();
    let paw = GroundContact::paw([0.0, 0.0], 0.4, 0.07, 45.0);
    let sink_paw = s_paw.apply_contact(&paw);
    assert!(sink_paw > 0.004, "paw sink {sink_paw}");
    let (pi, pj) = s_paw.at(0.0, 0.0).unwrap();
    let pk = s_paw.idx(pi, pj);
    assert!(s_paw.wet[pk].film > 0.0, "paw squeezes moss water");
    close(mass_before, s_paw.mass(), 1e-6);

    // Rotated tyre hits its rectangular corners and leaves the narrow side untouched.
    let mut s_tyre = make();
    let tyre = GroundContact::tyre([0.0, 0.0], FRAC_PI_2, [0.22, 0.08], 180.0);
    assert!(s_tyre.apply_contact(&tyre) > 0.005);
    let top0 = make();
    let corner = s_tyre.at(0.06, 0.18).map(|(i, j)| s_tyre.idx(i, j)).unwrap();
    let side = s_tyre.at(0.15, 0.0).map(|(i, j)| s_tyre.idx(i, j)).unwrap();
    assert!(s_tyre.top[corner] < top0.top[corner] - 0.002, "rotated rectangular corner pressed");
    assert_eq!(s_tyre.top[side], top0.top[side], "outside narrow axis untouched");

    // Custom flat controls rim stiffness on Foot prints while preserving tread lug detail.
    let mut s_soft = make();
    let mut s_flat = make();
    let soft = GroundContact { flat: 0.0, ..GroundContact::foot([0.0, 0.0], 0.0, [0.22, 0.10], 70.0) };
    let flat = GroundContact { flat: 0.9, ..soft };
    s_soft.apply_contact(&soft);
    s_flat.apply_contact(&flat);
    let rim = s_soft.at(0.15, 0.0).map(|(i, j)| s_soft.idx(i, j)).unwrap();
    assert!(s_flat.top[rim] < s_soft.top[rim], "higher flat digs deeper at rim");

    // Finite slip boosts compaction, water squeeze, local displacement, and packed turned soil.
    let mut s_zero = make();
    let spoil = s_zero.dig(0.3, 0.3, 0.08, 0.1);
    s_zero.spill(0.0, 0.0, 0.12, &spoil);
    let mut s_slip = s_zero.clone();
    let mut s_bad_slip = s_zero.clone();
    let before_zero = s_zero.mass();
    let c_zero = GroundContact::foot([0.0, 0.0], 0.0, [0.16, 0.08], 60.0);
    let sink_zero = s_zero.apply_contact(&c_zero);
    let sink_slip = s_slip.apply_contact(&c_zero.with_slip([1.5, 0.0]));
    let sink_bad = s_bad_slip.apply_contact(&c_zero.with_slip([f32::NAN, f32::NEG_INFINITY]));
    let sink_max = {
        let mut s_max = make();
        s_max.spill(0.0, 0.0, 0.12, &spoil);
        let mut s_ref = make();
        s_ref.spill(0.0, 0.0, 0.12, &spoil);
        let a = s_max.apply_contact(&c_zero.with_slip([f32::MAX, f32::MAX]));
        let b = s_ref.apply_contact(&c_zero);
        assert_eq!(a, b, "overflowing hypot slip acts as zero slip");
        a
    };
    let ck = s_zero.at(0.0, 0.0).map(|(i, j)| s_zero.idx(i, j)).unwrap();
    assert!(sink_slip > sink_zero, "slip {sink_slip} > zero {sink_zero}");
    assert!(s_slip.packed[ck] > s_zero.packed[ck], "slip packs turned soil more");
    assert_eq!(sink_bad, sink_zero, "NaN/-Inf slip matches zero slip");
    assert_eq!(s_bad_slip.top, s_zero.top);
    assert_eq!(s_bad_slip.packed, s_zero.packed);
    assert!(sink_max >= 0.0);
    close(before_zero, s_slip.mass(), 1e-5);

    // Non-finite and negative contact fields are safe no-ops.
    let mut s_noop = make();
    let snap = s_noop.top.clone();
    let bad = [
        GroundContact::paw([0.0, 0.0], 0.0, 0.0, 40.0),
        GroundContact::paw([0.0, 0.0], 0.0, -0.05, 40.0),
        GroundContact::paw([0.0, 0.0], 0.0, 0.05, 0.0),
        GroundContact::paw([0.0, 0.0], 0.0, 0.05, -20.0),
        GroundContact::paw([0.0, 0.0], 0.0, 0.05, f32::NAN),
        GroundContact::foot([0.0, 0.0], f32::INFINITY, [0.1, 0.05], 80.0),
        GroundContact::tyre([f32::NAN, 0.0], 0.0, [0.1, 0.05], 220.0),
        GroundContact::tyre([0.0, 0.0], 0.0, [f32::MAX, f32::MAX], 220.0),
    ];
    for c in &bad {
        assert_eq!(s_noop.apply_contact(c), 0.0, "{c:?}");
    }
    assert_eq!(s_noop.top, snap);
}

#[test]
#[ignore]
fn bench_soil_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    fn run_bench(name: &str, warmup: usize, rounds: usize, mut f: impl FnMut() -> f64) {
        for _ in 0..warmup {
            black_box(f());
        }
        let mut ms = Vec::with_capacity(rounds);
        let mut check = 0.0;
        for _ in 0..rounds {
            let t0 = Instant::now();
            check = f();
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = ms[ms.len() / 2];
        let p99 = ms[(ms.len() * 99 / 100).min(ms.len() - 1)];
        println!(
            "BENCH {name}: min={:.3} ms p50={:.3} ms p99={:.3} ms check={check:.6}",
            ms[0], p50, p99
        );
    }

    let base_200 = Soil::forest(200, 0.01, 7, true);
    let mut dug_200 = base_200.clone();
    let got_200 = dug_200.dig(0.2, 0.1, 0.18, 0.30);
    run_bench("forest_200", 1, 5, || {
        let s = Soil::forest(black_box(200), 0.01, 7, true);
        s.mass()[0]
    });
    run_bench("spill_200", 1, 5, || {
        let mut s = dug_200.clone();
        s.spill(black_box(-0.4), black_box(-0.3), 0.12, black_box(&got_200));
        s.mass()[3]
    });
    let mut rain_base = base_200.clone();
    rain_base.dig(0.0, 0.0, 0.15, 0.12);
    run_bench("step_120x_200", 1, 5, || {
        let mut s = rain_base.clone();
        for _ in 0..120 {
            s.step(5.0, 25.0);
        }
        s.water()
    });
}
