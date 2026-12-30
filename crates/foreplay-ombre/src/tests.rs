// SPDX-License-Identifier: MPL-2.0
//! The water and the parcels against what is known exactly. They need a graphics card, or Mesa's
//! `lavapipe`; without either they say so and pass.
use crate::cloud::{Cloud, Drop, Parcel, Spring, Tank};
use crate::stuff::{Stuff, Water};
use bevy_math::{Mat3, UVec3, Vec3};

fn card() -> Option<(wgpu::Device, wgpu::Queue)> {
    let i = wgpu::Instance::default();
    let Ok(a) = pollster::block_on(i.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        println!("no graphics card, nothing checked");
        return None;
    };
    Some(pollster::block_on(a.request_device(&wgpu::DeviceDescriptor::default())).expect("device"))
}

fn dyed() -> Stuff {
    Stuff { density: Water::FRESH.density, thickness: 1.0, ..Stuff::blood(150.0) }
}

/// Leftover flow into and out of the cells, against the speeds.
fn leaks(v: &[[f32; 4]], n: UVec3) -> f32 {
    let at = |x: u32, y: u32, z: u32, a: usize| if [x, y, z][a] >= n[a] { 0.0 } else { v[(x + n.x * (y + n.y * z)) as usize][a] };
    let (mut worst, mut fast) = (0.0f64, 0.0f64);
    for z in 0..n.z {
        for y in 0..n.y {
            for x in 0..n.x {
                let d = at(x + 1, y, z, 0) - at(x, y, z, 0) + at(x, y + 1, z, 1) - at(x, y, z, 1) + at(x, y, z + 1, 2) - at(x, y, z, 2);
                worst += f64::from(d * d);
                fast += f64::from(at(x, y, z, 0).powi(2) + at(x, y, z, 1).powi(2) + at(x, y, z, 2).powi(2));
            }
        }
    }
    (worst / fast.max(1e-30)).sqrt() as f32
}

#[test]
fn eddies_die_as_fast_as_water_rubs() {
    let Some((dev, queue)) = card() else { return };
    // Taylor and Green's four eddies fill a box; their speed falls as exp(-2 nu (pi/L)² t) and,
    // because they push nothing but pressure, by nothing else
    let n = UVec3::new(32, 32, 16);
    let tank = Tank { origin: Vec3::ZERO, cell: 1e-3, cells: n, walls: true };
    let water = Water { viscosity: 4e-6, ..Water::FRESH };
    let mut c = Cloud::new(&dev, &queue, tank, water, &[dyed()], 1024);
    let k = std::f32::consts::PI / 32.0;
    let v: Vec<_> = (0..n.element_product())
        .map(|i| {
            let (x, y) = ((i % 32) as f32, (i / 32 % 32) as f32);
            [0.02 * (k * x).sin() * (k * (y + 0.5)).cos(), -0.02 * (k * (x + 0.5)).cos() * (k * y).sin(), 0.0, 0.0]
        })
        .collect();
    c.set_water(&queue, &v);
    let speed = |v: &[[f32; 4]]| v.iter().map(|v| v[0] * v[0] + v[1] * v[1]).sum::<f32>().sqrt();
    let before = speed(&v);
    for _ in 0..100 {
        c.step(&dev, &queue, 0.02, &[], &[]);
    }
    let after = c.read_water(&dev, &queue);
    let ought = (-2.0 * 4e-6 * (std::f32::consts::PI / 0.032).powi(2) * 2.0f32).exp();
    let got = speed(&after) / before;
    println!("left {got}, ought {ought}, leaks {}", leaks(&after, n));
    // the five hundredths of upwind take a little more
    assert!((got / ought - 1.0).abs() < 0.03, "{got} {ought}");
    assert!(leaks(&after, n) < 2e-3);
}

#[test]
fn shear_and_diffusion_thin_a_puff_as_the_sums_say() {
    let Some((dev, queue)) = card() else { return };
    let tank = Tank { origin: Vec3::splat(-0.5), cell: 1.0 / 16.0, cells: UVec3::splat(16), walls: true };
    let d = 1e-6;
    let mut c = Cloud::new(&dev, &queue, tank, Water::FRESH, &[Stuff { diffusion: d, ..dyed() }], 1024);
    c.longest = 10.0;
    c.faintest = 0.0;
    let g = 2.0;
    c.turn = Mat3::from_cols(Vec3::ZERO, Vec3::X * g, Vec3::ZERO);
    let s2 = 1e-8;
    c.put(&[Parcel { at: [0.0; 3], amount: 1e-9, wide: [s2; 3], ..Parcel::default() }]);
    for _ in 0..200 {
        c.step(&dev, &queue, 0.01, &[], &[]);
    }
    let p = c.read_parcels(&dev, &queue);
    assert_eq!(p.len(), 1);
    let gt = g * 2.0;
    let xx = s2 * (1.0 + gt * gt) + 2.0 * d * 2.0 * (1.0 + gt * gt / 3.0);
    let yy = s2 + 2.0 * d * 2.0;
    println!("{:?} against {xx} {yy}", p[0]);
    assert!((p[0].wide[0] / xx - 1.0).abs() < 0.01 && (p[0].wide[1] / yy - 1.0).abs() < 0.01);
}

#[test]
fn nothing_is_lost_when_a_drop_is_torn() {
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::new(0.016, 0.032, 0.016), 64, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::FRESH, &[Stuff { density: 1050.0, ..dyed() }], 200_000);
    c.fineness = 14.0;
    let r = 1.5e-3;
    c.drop(&Drop { at: Vec3::Y * 0.010, radius: r, velocity: Vec3::NEG_Y * 0.1, stuff: 0, ragged: 0.03 });
    let sum = |c: &Cloud| {
        let p = c.read_parcels(&dev, &queue);
        let all = p.iter().map(|p| f64::from(p.amount)).sum::<f64>();
        (p.len(), all, p.iter().map(|p| f64::from(p.amount * p.at[1])).sum::<f64>() / all)
    };
    c.step(&dev, &queue, 0.002, &[], &[]);
    let a = sum(&c);
    for _ in 0..40 {
        c.step(&dev, &queue, 0.01, &[], &[]);
    }
    let b = sum(&c);
    println!("{a:?} {b:?} {:?}", c.seen());
    assert!((a.1 / (4.18879 * f64::from(r).powi(3)) - 1.0).abs() < 1e-3);
    assert!((b.1 / a.1 - 1.0).abs() < 0.01, "{a:?} {b:?}");
    assert!(b.0 > a.0 && b.2 < a.2 - 0.004);
    assert!(leaks(&c.read_water(&dev, &queue), c.tank().cells) < 0.02);
}

#[test]
fn a_spring_gives_what_it_says() {
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(1.0), 32, false);
    let mut c = Cloud::new(&dev, &queue, tank, Water::SEA, &[Stuff::blood(50.0)], 200_000);
    c.faintest = 0.0;
    let s = Spring { at: Vec3::ZERO, velocity: Vec3::X * 0.5, radius: 0.005, flow: 2e-5, stuff: 0, going: Vec3::ZERO };
    for _ in 0..30 {
        c.step(&dev, &queue, 1.0 / 60.0, &[s], &[]);
    }
    let p = c.read_parcels(&dev, &queue);
    let all: f64 = p.iter().map(|p| f64::from(p.amount)).sum();
    let far = p.iter().map(|p| p.at[0]).fold(0.0, f32::max);
    println!("{} parcels, {all} m³, {far} m", p.len());
    assert!((all / 1e-5 - 1.0).abs() < 0.02, "{all}");
    assert!((0.03..0.3).contains(&far));
}

#[test]
fn thick_paint_on_fine_cells_stays_calm() {
    let Some((dev, queue)) = card() else { return };
    // paint is thirty times as thick as water; pushed too far in one step it would swing ever wider
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.012), 48, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::FRESH, &[Stuff::white()], 100_000);
    c.fineness = 14.0;
    c.drop(&Drop { at: Vec3::Y * 0.002, radius: 2.0e-3, velocity: Vec3::NEG_Y * 0.1, stuff: 0, ragged: 0.03 });
    for _ in 0..30 {
        c.step(&dev, &queue, 1.0 / 72.0, &[], &[]);
    }
    let fast = c.read_water(&dev, &queue).iter().flatten().fold(0.0f32, |a, v| a.max(v.abs()));
    println!("{fast} m/s");
    assert!(fast < 0.3, "{fast}");
}

#[test]
fn the_box_moves_and_the_water_stays() {
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(3.2), 32, false);
    let mut c = Cloud::new(&dev, &queue, tank, Water::SEA, &[Stuff::blood(55.0)], 50_000);
    let n = c.tank().cells;
    let speeds: Vec<[f32; 4]> = (0..n.element_product()).map(|i| [i as f32, 0.0, 0.0, 0.0]).collect();
    c.set_water(&queue, &speeds);
    c.follow(&dev, &queue, Vec3::new(0.31, -0.2, 0.0));
    let after = c.read_water(&dev, &queue);
    let at = |x: u32, y: u32, z: u32| (x + n.x * (y + n.y * z)) as usize;
    // three cells along x and two down
    assert_eq!(after[at(10, 10, 10)][0], speeds[at(13, 8, 10)][0]);
    assert_eq!(after[at(30, 10, 10)][0], 0.0, "new water is at rest");
    assert!((c.tank().centre() - Vec3::new(0.3, -0.2, 0.0)).length() < 1e-4);
}

#[test]
fn beads_8192_step_timing() {
    use crate::beads::Beads;
    use crate::fat::Oil;
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.25), 16, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::SEA, &[dyed()], 1024);
    c.step(&dev, &queue, 0.005, &[], &[]);
    let n = 8192u32;
    let mut b = Beads::new(&dev, &c, Oil::LIVER, n);
    // 20x20x21 grid of droplets spaced cleanly across the tank
    let mut count = 0u32;
    for z in 0..21 {
        for y in 0..20 {
            for x in 0..20 {
                if count >= n {
                    break;
                }
                let p = Vec3::new(x as f32 - 10.0, y as f32 - 10.0, z as f32 - 10.0) * 0.008;
                b.add(p, 0.0012, Vec3::ZERO);
                count += 1;
            }
        }
    }
    // Warm up upload + first dispatch
    b.step(&dev, &queue, &c, 0.005, 0.12);
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let steps = 10u32;
    let t0 = std::time::Instant::now();
    for _ in 0..steps {
        b.step(&dev, &queue, &c, 0.005, 0.12);
    }
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let elapsed = t0.elapsed();
    let per_step_ms = elapsed.as_secs_f64() * 1000.0 / f64::from(steps);
    println!("beads N={n}: {steps} steps in {:.2} ms ({per_step_ms:.3} ms/step)", elapsed.as_secs_f64() * 1000.0);
    let out = b.read(&dev, &queue);
    assert!(!out.is_empty());
    assert!(out.iter().all(|d| d.at.iter().all(|x| x.is_finite()) && d.radius.is_finite()));
}

#[test]
fn drop_zero_parcel_and_degenerate_inputs_never_nan() {
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.1), 16, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::FRESH, &[dyed()], 1024);
    // Very low fineness triggers 0-parcel sphere sampling (births == from)
    c.fineness = 0.2;
    c.drop(&Drop { at: Vec3::ZERO, radius: 0.002, velocity: Vec3::ZERO, stuff: 0, ragged: 0.0 });
    c.fineness = 16.0;
    c.drop(&Drop { at: Vec3::ZERO, radius: 0.0, velocity: Vec3::ZERO, stuff: 0, ragged: 0.0 });
    c.drop(&Drop { at: Vec3::ZERO, radius: -0.005, velocity: Vec3::ZERO, stuff: 0, ragged: 0.0 });
    c.drop(&Drop { at: Vec3::ZERO, radius: f32::NAN, velocity: Vec3::ZERO, stuff: 0, ragged: 0.0 });
    c.drop(&Drop { at: Vec3::NAN, radius: 0.002, velocity: Vec3::ZERO, stuff: 0, ragged: 0.0 });
    c.drop(&Drop { at: Vec3::ZERO, radius: 0.002, velocity: Vec3::ZERO, stuff: 0, ragged: f32::NAN });
    c.step(&dev, &queue, 0.01, &[], &[]);
    let parcels = c.read_parcels(&dev, &queue);
    assert!(parcels.is_empty(), "degenerate drops must not spawn parcels: {parcels:?}");
    assert!(parcels.iter().all(|p| p.amount.is_finite() && p.at.iter().all(|x| x.is_finite())));
}

#[test]
fn beads_conservation_and_coalescence() {
    use crate::beads::Beads;
    use crate::fat::Oil;
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.2), 16, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::SEA, &[dyed()], 1024);
    c.step(&dev, &queue, 0.01, &[], &[]);

    // Equal-density oil so droplets stay stationary in still water and reliably coalesce
    let neutral_oil = Oil { density: Water::SEA.density, ..Oil::LIVER };
    let mut b = Beads::new(&dev, &c, neutral_oil, 256);
    // Degenerate add calls must be ignored cleanly
    b.add(Vec3::NAN, 0.002, Vec3::ZERO);
    b.add(Vec3::ZERO, 0.0, Vec3::ZERO);
    b.add(Vec3::ZERO, f32::NAN, Vec3::ZERO);

    // Pair 1: touching droplets that should coalesce once rest > wait (~0.1s)
    b.add(Vec3::new(0.0, 0.0, 0.0), 0.0020, Vec3::ZERO);
    b.add(Vec3::new(0.0030, 0.0, 0.0), 0.0012, Vec3::ZERO);
    // Pair 2: equal-radius touching droplets (tests deterministic tie-break j < id.x)
    b.add(Vec3::new(0.04, 0.0, 0.0), 0.0015, Vec3::ZERO);
    b.add(Vec3::new(0.0429, 0.0, 0.0), 0.0015, Vec3::ZERO);
    // Isolated droplet far away
    b.add(Vec3::new(-0.05, 0.0, 0.0), 0.0014, Vec3::ZERO);

    let initial_vol: f64 = [0.0020f64, 0.0012, 0.0015, 0.0015, 0.0014]
        .iter()
        .map(|r| r * r * r)
        .sum();

    for _ in 0..40 {
        b.step(&dev, &queue, &c, 0.01, 0.09);
    }
    let after = b.read(&dev, &queue);
    let final_vol: f64 = after.iter().map(|d| f64::from(d.radius).powi(3)).sum();
    assert!(
        after.len() < 5,
        "expected touching pairs to coalesce, still got {} beads: {after:?}",
        after.len()
    );
    assert!(
        after.len() >= 3,
        "isolated droplets should remain distinct, got {}",
        after.len()
    );
    assert!(
        (final_vol / initial_vol - 1.0).abs() < 1e-3,
        "volume not conserved: initial={initial_vol}, final={final_vol}"
    );
    assert!(
        after.iter().all(|d| d.at.iter().all(|x| x.is_finite())
            && d.velocity.iter().all(|x| x.is_finite())
            && d.radius.is_finite()
            && d.long.is_finite()),
        "non-finite bead state: {after:?}"
    );
}

#[test]
fn beads_bucket_overflow_preserves_all_touching_pairs() {
    use crate::beads::Beads;
    use crate::fat::Oil;
    let Some((dev, queue)) = card() else { return };
    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.2), 16, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::SEA, &[dyed()], 1024);
    c.step(&dev, &queue, 0.01, &[], &[]);

    let cell_hash = |cx: i32, cy: i32, cz: i32, mask: u32| -> u32 {
        let x = (cx as u32).wrapping_mul(73856093);
        let y = (cy as u32).wrapping_mul(19349663);
        let z = (cz as u32).wrapping_mul(83492791);
        (x ^ y ^ z).wrapping_mul(0x9e37_79b1) & mask
    };

    // cap=512 -> table_size=1024 (mask=1023). Every cell offset by multiples of 1024 hashes to 0.
    let cap = 512u32;
    let table_size = cap.saturating_mul(2).max(1024).next_power_of_two();
    let mask = table_size - 1;
    let stride = table_size as i32;
    let max_r = 0.0020f32;
    let h = (max_r * 2.1).max(1e-4);
    let neutral_oil = Oil { density: Water::SEA.density, ..Oil::LIVER };
    let mut b = Beads::new(&dev, &c, neutral_oil, cap);

    // 16 overlapping touching pairs placed in cells (stride * p, 0, 0) -> bucket 0.
    let pairs = 16usize;
    let pair_r = 0.0015f32;
    let pair_dx = 0.0028f32;
    let mut initial_vol = 0.0f64;
    let mut pair_origins = Vec::with_capacity(pairs);
    for p in 0..pairs {
        let cx = stride * p as i32;
        assert_eq!(cell_hash(cx, 0, 0, mask), 0);
        let a = Vec3::new((cx as f32 + 0.3) * h, 0.5 * h, 0.5 * h);
        let b_pos = a + Vec3::new(pair_dx, 0.0, 0.0);
        // Verify both beads land in the intended cell (cx, 0, 0).
        assert_eq!((a.x / h).floor() as i32, cx);
        assert_eq!((b_pos.x / h).floor() as i32, cx);
        b.add(a, pair_r, Vec3::ZERO);
        b.add(b_pos, pair_r, Vec3::ZERO);
        pair_origins.push((a, b_pos));
        initial_vol += 2.0 * f64::from(pair_r).powi(3);
    }

    // 400 isolated distant beads placed in cells (stride * kx, stride * ky, 0) -> bucket 0,
    // bringing bucket 0 to 432 entries (> MAX_CHAIN = 256).
    let mut decoys = 0usize;
    for ky in 1..=20 {
        for kx in 1..=20 {
            let cx = stride * kx;
            let cy = stride * ky;
            assert_eq!(cell_hash(cx, cy, 0, mask), 0);
            let pos = Vec3::new((cx as f32 + 0.5) * h, (cy as f32 + 0.5) * h, 0.5 * h);
            assert_eq!((pos.x / h).floor() as i32, cx);
            assert_eq!((pos.y / h).floor() as i32, cy);
            b.add(pos, max_r, Vec3::ZERO);
            initial_vol += f64::from(max_r).powi(3);
            decoys += 1;
        }
    }
    let total_initial = pairs * 2 + decoys;
    assert_eq!(total_initial, 432);

    // Step 1: exact exhaustive repulsion delta for each equal-radius overlapping pair.
    b.step(&dev, &queue, &c, 0.01, 100.0);
    let after1 = b.read(&dev, &queue);
    assert_eq!(after1.len(), total_initial);
    for (p, &(a, b_pos)) in pair_origins.iter().enumerate() {
        let actual_dx = b_pos.x - a.x;
        let expected_push = (pair_r * 2.0 - actual_dx) * 0.25 * 0.5;
        let near: Vec<_> = after1
            .iter()
            .filter(|d| (Vec3::from(d.at) - a).length() < h)
            .collect();
        assert_eq!(near.len(), 2, "pair {p} missing beads after step 1");
        let xs = [near[0].at[0], near[1].at[0]];
        let lo_x = xs[0].min(xs[1]);
        let hi_x = xs[0].max(xs[1]);
        assert!(
            (lo_x - (a.x - expected_push)).abs() < 1.2e-5,
            "pair {p} left bead lost repulsion: got {lo_x}, want {}",
            a.x - expected_push
        );
        assert!(
            (hi_x - (b_pos.x + expected_push)).abs() < 1.2e-5,
            "pair {p} right bead lost repulsion: got {hi_x}, want {}",
            b_pos.x + expected_push
        );
    }

    // Step through coalescence: every single one of the 16 touching pairs must merge.
    for _ in 1..40 {
        b.step(&dev, &queue, &c, 0.01, 100.0);
    }
    let after = b.read(&dev, &queue);
    assert_eq!(
        after.len(),
        pairs + decoys,
        "expected all {pairs} colliding-bucket pairs to coalesce, got {} beads (want {})",
        after.len(),
        pairs + decoys
    );
    let final_vol: f64 = after.iter().map(|d| f64::from(d.radius).powi(3)).sum();
    assert!(
        (final_vol / initial_vol - 1.0).abs() < 1e-3,
        "volume not conserved across overflow coalescence: initial={initial_vol}, final={final_vol}"
    );
}

#[test]
fn cloud_step_and_beads_ring_upload_handle_degenerate_and_wrap() {
    use crate::beads::Beads;
    use crate::cloud::Mover;
    use crate::fat::Oil;
    use crate::picture::{Care, Picture, Shot};
    use bevy_math::Mat4;
    let Some((dev, queue)) = card() else { return };

    // Degenerate Tank::around inputs never produce NaN/zero cell.
    let bad_tank = Tank::around(Vec3::NAN, Vec3::ZERO, 0, true);
    assert!(bad_tank.origin.is_finite() && bad_tank.cell.is_finite() && bad_tank.cell > 0.0);

    let tank = Tank::around(Vec3::ZERO, Vec3::splat(0.1), 16, true);
    let mut c = Cloud::new(&dev, &queue, tank, Water::FRESH, &[dyed()], 1024);
    let t_before = c.time();
    let origin_before = c.tank().origin;

    // Non-finite or non-positive dt and NaN follow/put/spring/mover inputs must not poison state.
    c.put(&[
        Parcel { at: [f32::NAN, 0.0, 0.0], amount: 1e-6, wide: [1e-6; 3], ..Parcel::default() },
        Parcel { at: [0.0; 3], amount: -1.0, wide: [1e-6; 3], ..Parcel::default() },
    ]);
    let bad_spring = Spring { at: Vec3::NAN, velocity: Vec3::X, radius: -1.0, flow: f32::NAN, stuff: 99, going: Vec3::ZERO };
    let bad_mover = Mover { from: Vec3::NAN, to: Vec3::ZERO, radius: [0.01, 0.01], velocity: Vec3::X, grip: 10.0 };
    c.step(&dev, &queue, f32::NAN, &[bad_spring], &[bad_mover]);
    c.step(&dev, &queue, 0.0, &[bad_spring], &[bad_mover]);
    c.step(&dev, &queue, -0.01, &[bad_spring], &[bad_mover]);
    c.follow(&dev, &queue, Vec3::NAN);
    assert_eq!(c.time(), t_before);
    assert_eq!(c.tank().origin, origin_before);
    c.step(&dev, &queue, 0.01, &[bad_spring], &[bad_mover]);
    assert!(c.read_parcels(&dev, &queue).is_empty());

    // Beads batched ring-buffer upload across wrap-around (> most) preserves latest `most` beads.
    let neutral = Oil { density: Water::FRESH.density, ..Oil::LIVER };
    let mut b = Beads::new(&dev, &c, neutral, 4);
    for i in 0..6 {
        b.add(Vec3::new((i as f32 - 2.5) * 0.015, 0.0, 0.0), 0.001 + i as f32 * 1e-4, Vec3::ZERO);
    }
    b.step(&dev, &queue, &c, 0.0, 1.0);
    let got = b.read(&dev, &queue);
    assert_eq!(got.len(), 4);
    let mut radii: Vec<f32> = got.iter().map(|d| d.radius).collect();
    radii.sort_by(f32::total_cmp);
    // Oldest 2 (0.0010, 0.0011) were overwritten by the wrap-around; newest 4 (0.0012..0.0015) remain.
    for (g, want) in radii.iter().zip([0.0012f32, 0.0013, 0.0014, 0.0015]) {
        assert!((g - want).abs() < 1e-6, "got={radii:?}");
    }

    // Picture::prepare + draw with cached bead bind groups and degenerate camera/size never panics.
    let pic = Picture::new(&dev, &queue, wgpu::TextureFormat::Rgba16Float);
    let mut drawn = pic.drawn(&dev, &queue, &c, Care { slabs: 4, shrink: 1, light: (0, 2) });
    let shot = Shot { view_proj: Mat4::ZERO, eye: Vec3::Z, reversed_depth: true, sun: Vec3::ZERO, sun_colour: Vec3::ONE, sky: Vec3::ONE };
    let hdr = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("test hdr"),
        size: wgpu::Extent3d { width: 16, height: 16, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr.create_view(&Default::default());
    let mut enc = dev.create_command_encoder(&Default::default());
    pic.prepare(&dev, &queue, &mut enc, &c, &mut drawn, &shot, (0, 0), false);
    pic.prepare(&dev, &queue, &mut enc, &c, &mut drawn, &shot, (16, 16), false);
    pic.draw(&dev, &queue, &mut enc, &c, &mut drawn, Some(&b), None, &hdr_view);
    pic.draw(&dev, &queue, &mut enc, &c, &mut drawn, Some(&b), None, &hdr_view);
    queue.submit([enc.finish()]);
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
}
