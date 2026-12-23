// SPDX-License-Identifier: MPL-2.0
//! The winged-door car with a time machine built into its cabin. The machine is our own: a caged
//! light behind the seats, two rows of dates over the glove box, valves, coils and cables.

use crate::damask_cabin::Board;
use crate::kit::{Bench, Car, Finish, Piece, blob, boxed, coil, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, path};
use crate::tailor::Form;
use crate::damask_v2;
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car { name: "damask-time", make, ..damask_v2::CAR };

fn make() -> (Vec<Piece>, Vec<Fix>) {
    damask_v2::build(|b, form| {
        b.stage = 9;
        heart(b, form);
        dates(b, form);
        overhead(b, form);
        controls(b, form);
        wiring(b, form);
    })
}

/// The light itself: three rings turning inside one another, in a round port with copper coils.
fn heart(b: &mut Bench, f: &Form) {
    // turned about to face forward, tipped back a little
    let on = Board { o: f.c(2.770, 0.0, 0.932), lean: std::f32::consts::PI - 0.12 };
    let out = on.out();
    let mut case = on.slab([0.0, 0.0, -0.022], [0.136, 0.128, 0.020], 0.008);
    for (u, v) in [(-0.126f32, 0.118f32), (0.126, 0.118), (-0.126, -0.118), (0.126, -0.118)] {
        case.add(&Board { o: on.at(u, v, -0.002), lean: on.lean }.knob(0.0, 0.0, &[[0.0, 0.0065], [0.004, 0.006], [0.005, 0.0]]));
    }
    b.rides("time case", case, Finish::Brushed, 6.0, "engine bulkhead");
    let port = |steps: &[[f32; 2]]| turned(on.at(0.0, 0.0, 0.0), out, steps, 72);
    b.rides("time port", port(&[[-0.004, 0.121], [0.012, 0.120], [0.018, 0.113], [0.018, 0.104], [0.012, 0.099], [-0.001, 0.098]]), Finish::Chrome, 1.2, "engine bulkhead");
    b.rides("time bowl", port(&[[0.002, 0.099], [0.0005, 0.060], [-0.0005, 0.0]]), Finish::Dial, 0.6, "engine bulkhead");
    let mid = on.at(0.0, 0.0, 0.040);
    let ring = |r: f32, tilt: Quat, thick: f32| {
        let l: Vec<Vec3> = (0..96).map(|i| { let (s, c) = (i as f32 / 96.0 * TAU).sin_cos(); mid + tilt * Vec3::new(r * s, r * c, 0.0) }).collect();
        Mesh::sweep(&l, &ellipse(thick, thick, 12), true, true, |_| tilt * Vec3::Z, |_| 1.0)
    };
    let tilts = [Quat::from_rotation_x(0.35), Quat::from_rotation_y(0.95) * Quat::from_rotation_x(0.2), Quat::from_rotation_x(-1.0) * Quat::from_rotation_y(-0.5)];
    let rings = tilts.iter().zip([0.078f32, 0.058, 0.038]).fold(Mesh::default(), |m, (q, r)| m.with(&ring(r, *q, 0.0032)));
    b.rides("time rings", rings.with(&blob(Vec3::splat(0.013)).moved(mid)), Finish::GlowBlue, 0.4, "engine bulkhead");
    let cage = (0..8).fold(Mesh::default(), |m, i| {
        let (s, c) = ((i as f32 + 0.5) / 8.0 * TAU).sin_cos();
        let l: Vec<Vec3> = (0..=16).map(|k| { let a = k as f32 / 16.0 * 1.15; on.at(0.108 * s * a.cos(), 0.108 * c * a.cos(), 0.012 + 0.092 * a.sin()) }).collect();
        m.with(&Mesh::tube(&l, 0.0016, 10))
    });
    let (sn, cs) = 1.15f32.sin_cos();
    let hub = |r: f32| (0..=48).map(|i| { let (s, c) = (i as f32 / 48.0 * TAU).sin_cos(); on.at(r * s, r * c, 0.012 + 0.092 * sn) }).collect::<Vec<_>>();
    b.rides("time cage", cage.with(&Mesh::tube(&hub(0.108 * cs), 0.0022, 10)), Finish::Steel, 0.3, "engine bulkhead");
    // coils standing at the four corners
    let mut coils = Mesh::default();
    let mut cores = Mesh::default();
    for (u, v) in [(-0.115f32, 0.088f32), (0.115, 0.088), (-0.115, -0.088), (0.115, -0.088)] {
        let (a, z) = (on.at(u, v - 0.020, 0.012), on.at(u, v + 0.020, 0.012));
        coils.add(&coil(a, z, 0.0100, 0.0016, 11.0));
        cores.add(&rod(a - (z - a) * 0.12, z + (z - a) * 0.12, 0.0060));
    }
    b.rides("time coils", coils, Finish::Copper, 0.5, "engine bulkhead");
    b.rides("time coil cores", cores, Finish::Iron, 0.4, "engine bulkhead");
    // valves in rows on the shelf behind each seat, a wire glowing in each
    let (mut glass, mut feet, mut wires) = (Mesh::default(), Mesh::default(), Mesh::default());
    for i in 0..5 {
        for (j, x) in [2.800f32, 2.860].into_iter().enumerate() {
            let p = f.c(x, 0.245 + 0.075 * i as f32 + 0.030 * j as f32, 0.824);
            feet.add(&turned(p, Vec3::Y, &[[0.0, 0.021], [0.010, 0.021], [0.013, 0.017], [0.014, 0.0]], 28));
            glass.add(&turned(p + Vec3::Y * 0.013, Vec3::Y, &[[0.0, 0.0155], [0.040, 0.0165], [0.056, 0.0125], [0.063, 0.0045], [0.068, 0.0]], 32));
            wires.add(&coil(p + Vec3::Y * 0.020, p + Vec3::Y * 0.058, 0.0050, 0.0013, 6.0));
        }
    }
    let tray = boxed(f.c(2.830, 0.410, 0.817), [0.200, 0.007, 0.062], 0.004);
    b.rides("valve tray ~", tray, Finish::Brushed, 1.2, "engine bulkhead");
    b.rides("valve feet ~", feet, Finish::Black, 0.4, "engine bulkhead");
    b.rides("valves ~", glass, Finish::LampGlass, 0.3, "engine bulkhead");
    b.rides("valve wires ~", wires, Finish::GlowAmber, 0.05, "engine bulkhead");
}

/// Two rows of figures over the glove box: where one is, and where one is going.
fn dates(b: &mut Bench, f: &Form) {
    let on = Board { o: f.c(1.735, -0.330, 0.884), lean: 0.30 };
    let mut case = on.slab([0.0, 0.0, -0.040], [0.190, 0.050, 0.040], 0.010);
    for u in [-0.150f32, 0.150] {
        case.add(&boxed(on.at(u, -0.055, -0.045), [0.012, 0.022, 0.026], 0.003));
    }
    b.rides("date case", case, Finish::Brushed, 2.2, "dash");
    let (mut dark, mut plates, mut words) = (Mesh::default(), Mesh::default(), Mesh::default());
    let row = |v: f32, says: [&str; 4], dark: &mut Mesh| {
        let mut lit = Mesh::default();
        for (t, u, w) in [(says[0], -0.125f32, 0.026f32), (says[1], -0.064, 0.030), (says[2], 0.014, 0.041), (says[3], 0.108, 0.044)] {
            dark.add(&on.slab([u, v, 0.001], [w, 0.0145, 0.002], 0.002));
            lit.add(&Board { o: on.at(0.0, 0.0, 0.0035), lean: on.lean }.says(t, [u, v], 0.0185));
        }
        lit
    };
    let then = row(0.0225, ["12", "JUN", "1889", "20 15"], &mut dark);
    let now = row(-0.0215, ["23", "DEC", "2026", "06 05"], &mut dark);
    for (v, t) in [(0.0225f32, "GO"), (-0.0215, "BE")] {
        plates.add(&on.slab([0.172, v, 0.0005], [0.0115, 0.009, 0.0012], 0.001));
        words.add(&Board { o: on.at(0.0, 0.0, 0.0018), lean: on.lean }.says(t, [0.172, v], 0.0075));
    }
    for u in [-0.181f32, 0.187] {
        for v in [-0.041f32, 0.041] {
            plates.add(&on.knob(u, v, &[[0.0, 0.0038], [0.0016, 0.0034], [0.002, 0.0]]));
        }
    }
    b.rides("date windows", dark, Finish::Dial, 0.3, "dash");
    b.rides("date plates", plates, Finish::Black, 0.1, "dash");
    b.rides("date words", words, Finish::White, 0.02, "dash");
    b.rides("date to go to", then, Finish::GlowAmber, 0.05, "dash");
    b.rides("date now", now, Finish::GlowBlue, 0.05, "dash");
    // three round meters in a row on the dash, over the vents
    let brow = Board { o: f.c(1.790, 0.010, 0.868), lean: 0.22 };
    let list = [-0.066f32, 0.0, 0.066].map(|u| (u, brow.at(u, 0.0, 0.004)));
    let cans = list.iter().fold(brow.slab([0.0, -0.030, -0.020], [0.085, 0.006, 0.016], 0.003), |m, (u, _)| m.with(&brow.knob(*u, 0.0, &[[-0.055, 0.0], [-0.055, 0.027], [-0.045, 0.030], [0.001, 0.030]])));
    b.rides("meter cans", cans, Finish::Brushed, 1.0, "dash");
    let dials: Vec<crate::tailor::Dial> = list.iter().zip([0.30f32, 0.72, 0.55]).map(|((_, p), reads)| crate::tailor::Dial { at: *p, r: 0.029, reads }).collect();
    crate::tailor::dials(b, "time meters", &dials, brow.out(), Finish::Chrome, 0.004, "dash");
}

/// A lit panel under the roof, tipped toward the people.
fn overhead(b: &mut Bench, f: &Form) {
    let on = Board { o: f.c(2.235, 0.0, 1.036), lean: -0.95 };
    b.rides("roof panel", on.slab([0.0, 0.0, -0.012], [0.165, 0.058, 0.012], 0.006), Finish::Black, 1.6, "roof backbone");
    let mut lit: [Mesh; 4] = Default::default();
    let (mut frames, mut levers) = (Mesh::default(), Mesh::default());
    for i in 0..9 {
        let u = -0.136 + 0.034 * i as f32;
        for j in 0..2 {
            let v = 0.032 - 0.030 * j as f32;
            frames.add(&on.slab([u, v, 0.001], [0.0118, 0.0092, 0.0025], 0.002));
            // most of them are out; one never knows which one will come on
            lit[[1, 1, 3, 0, 1, 3, 1, 2, 3, 0, 1, 1, 3, 2, 1, 3, 1, 0][i * 2 + j]].add(&on.slab([u, v, 0.004], [0.0088, 0.0062, 0.0022], 0.0015));
        }
        levers.add(&on.knob(u, -0.034, &[[0.0, 0.0060], [0.004, 0.0055], [0.005, 0.0024], [0.017, 0.0030], [0.019, 0.0]]));
    }
    b.rides("roof lamp frames", frames, Finish::Iron, 0.3, "roof backbone");
    b.rides("roof levers", levers, Finish::Chrome, 0.2, "roof backbone");
    for ((n, k), m) in [("blue", Finish::GlowBlue), ("amber", Finish::GlowAmber), ("red", Finish::GlowRed), ("out", Finish::Amber)].into_iter().zip(lit) {
        b.rides(&format!("roof lamps {n}"), m, k, 0.05, "roof backbone");
    }
}

/// Between the seats: keys to set the date with, and the big lever that sends one off.
fn controls(b: &mut Bench, f: &Form) {
    let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
    let deck = Board { o: c(2.405, 0.052, 0.546), lean: 1.22 };
    b.rides("key box", deck.slab([0.0, 0.0, -0.014], [0.054, 0.072, 0.014], 0.005), Finish::Brushed, 1.0, "floor tub");
    let (mut keys, mut figures) = (Mesh::default(), Mesh::default());
    for (i, t) in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "C", "0", "E"].iter().enumerate() {
        let (u, v) = (-0.032 + 0.032 * (i % 3) as f32, 0.034 - 0.026 * (i / 3) as f32);
        keys.add(&deck.slab([u, v, 0.003], [0.0125, 0.0100, 0.0040], 0.002));
        figures.add(&Board { o: deck.at(0.0, 0.0, 0.0075), lean: deck.lean }.says(t, [u, v], 0.0105));
    }
    b.rides("date keys", keys, Finish::Black, 0.2, "floor tub");
    b.rides("date key figures", figures, Finish::GlowGreen, 0.02, "floor tub");
    b.rides("key box window", deck.slab([0.0, 0.058, 0.001], [0.042, 0.0085, 0.002], 0.001), Finish::GlowRed, 0.05, "floor tub");
    let foot = c(2.440, -0.062, 0.532);
    let half = |x: f32| Mesh::grid(24, 3, |s, t| {
        let a = s * std::f32::consts::PI;
        foot + Vec3::new(x + 0.004 * (t - 0.5), 0.046 * a.sin(), 0.058 * a.cos())
    }).with(&Mesh::plate(&(0..=24).map(|i| { let a = i as f32 / 24.0 * std::f32::consts::PI; foot + Vec3::new(x + 0.002, 0.046 * a.sin(), 0.058 * a.cos()) }).collect::<Vec<_>>())).with(&Mesh::plate(&(0..=24).map(|i| { let a = i as f32 / 24.0 * std::f32::consts::PI; foot + Vec3::new(x - 0.002, 0.046 * a.sin(), 0.058 * a.cos()) }).collect::<Vec<_>>()));
    b.rides("lever cheeks", half(-0.012).with(&half(0.012)).with(&boxed(foot, [0.034, 0.006, 0.070], 0.004)), Finish::Brushed, 0.8, "floor tub");
    let top = foot + Vec3::new(0.0, 0.160, 0.062);
    b.rides("big lever", rod(foot, top, 0.0060), Finish::Chrome, 0.4, "floor tub");
    b.rides("big lever grip", rod(top - Vec3::X * 0.036, top + Vec3::X * 0.036, 0.0125).with(&blob(Vec3::splat(0.0128)).moved(top - Vec3::X * 0.036)).with(&blob(Vec3::splat(0.0128)).moved(top + Vec3::X * 0.036)), Finish::Red, 0.2, "floor tub");
}

/// Cables from the dash along the console to the light, and lit tubes beside them.
fn wiring(b: &mut Bench, f: &Form) {
    let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
    let run = |k: &[[f32; 3]], r: f32| Mesh::tube(&path(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), 0.012), r, 12);
    for (i, (finish, r)) in [(Finish::Red, 0.0042f32), (Finish::Black, 0.0058), (Finish::Amber, 0.0036), (Finish::White, 0.0036), (Finish::Copper, 0.0048)].into_iter().enumerate() {
        // each cable lies in its own lane and sags a little of its own
        let k = i as f32;
        let (low, wave) = (0.452 - 0.0125 * k, |s: f32| 0.004 * (s * 3.0 + k * 1.9).sin());
        let side = |y: f32| [
            [1.800, y * 0.86, 0.640 - 0.008 * k], [1.865, y * 1.04, 0.560 - 0.010 * k + wave(0.4)], [1.950, y * 1.06, low + 0.020 + wave(1.0)], [2.080, y * 1.07, low + wave(1.7)],
            [2.260, y * 1.08, low + wave(2.6)], [2.440, y * 1.10, low + wave(3.3)], [2.600, y * 1.09, low + 0.030 + wave(4.0)], [2.655, y * 0.92 - 0.004 * k, 0.560 + 0.004 * k],
        ];
        b.rides(&format!("time cable {}", i + 1), run(&side(0.143), r).with(&run(&side(-0.143), r)), finish, 0.6, "floor tub");
    }
    let clips = [1.97f32, 2.20, 2.43].iter().fold(Mesh::default(), |m, x| m.with(&boxed(c(*x, 0.155, 0.430), [0.0075, 0.036, 0.006], 0.003)).with(&boxed(c(*x, -0.155, 0.430), [0.0075, 0.036, 0.006], 0.003)));
    b.rides("cable clips", clips, Finish::Steel, 0.2, "floor tub");
    let lit = |s: f32| run(&[[1.850, 0.137 * s, 0.655], [1.905, 0.139 * s, 0.560], [1.965, 0.141 * s, 0.492], [2.080, 0.143 * s, 0.473], [2.350, 0.147 * s, 0.471], [2.600, 0.149 * s, 0.476]], 0.0024);
    b.rides("lit tubes", lit(1.0).with(&lit(-1.0)), Finish::GlowBlue, 0.3, "floor tub");
    // thick ribbed hoses climb from the shelf to the light
    let hose = |s: f32| {
        let l = path(&[c(2.900, 0.235 * s, 0.820), c(2.895, 0.225 * s, 0.900), c(2.840, 0.150 * s, 0.945), c(2.765, 0.090 * s, 0.930)], 0.003);
        let n = l.len() as f32;
        Mesh::sweep(&l, &ellipse(0.0135, 0.0135, 18), true, false, |_| Vec3::Z, move |t| 1.0 + 0.13 * (t * n * 1.05).sin())
    };
    b.rides("time hoses", hose(1.0).with(&hose(-1.0)), Finish::Black, 0.6, "engine bulkhead");
}
