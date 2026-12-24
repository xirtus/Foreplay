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
