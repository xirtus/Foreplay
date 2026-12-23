// SPDX-License-Identifier: MPL-2.0
//! The saloon's dash, steering wheel, console and door casings: a wide shelf of soft trim with one
//! long dark slot for the dials and the clock, and a centre panel that runs down into the console.

use crate::cockpit::{Dials, Face, Gauge, Wheel};
use crate::kit::{metal, rod, turned, Bench, Finish};
use crate::poplin::c;
use crate::shape::{ease, Curve, Mesh};
use crate::vehicle::Matter;
use crate::works::{beam, glide, seven_star};
use bevy_math::{Mat3, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// The driver sits this far left of the middle.
const DRIVER: f32 = 0.353;

/// How the dash bends round towards the doors: back, and down.
fn bend(y: f32) -> [f32; 2] {
    let k = (y / 0.76).powi(4);
    [0.050 * k, -0.030 * k]
}

/// The part of the dash that faces the seats, below the dials: x at height `z`.
fn front(y: f32, z: f32) -> f32 {
    let bag = 0.026 * ease(-0.17, -0.27, y) * ease(0.690, 0.750, z) * ease(0.895, 0.850, z);
    glide(&[[0.545, 1.690], [0.600, 1.742], [0.680, 1.768], [0.780, 1.782], [0.850, 1.784], [0.890, 1.776]], z) + bag + bend(y)[0]
}

/// The long slot under the brow, 1 where it is open.
fn slot(y: f32) -> f32 {
    ease(-0.640, -0.540, y) * ease(0.690, 0.630, y)
}

fn slot_back(y: f32, z: f32) -> f32 {
    1.640 + 0.010 * (z - 0.902) / 0.093 + bend(y)[0]
}

/// The centre panel leans back, more so towards the console.
fn middle(z: f32) -> f32 {
    glide(&[[0.440, 1.905], [0.500, 1.866], [0.580, 1.838], [0.700, 1.820], [0.850, 1.806], [0.905, 1.794]], z)
}

fn middle_half(z: f32) -> f32 {
    glide(&[[0.440, 0.112], [0.560, 0.126], [0.700, 0.142], [0.850, 0.160], [0.905, 0.162]], z)
}

/// Top of the console.
fn ridge(x: f32) -> f32 {
    glide(&[[1.850, 0.466], [2.000, 0.462], [2.180, 0.470], [2.240, 0.495], [2.290, 0.535], [2.340, 0.545], [2.620, 0.545]], x)
}

pub(crate) fn dash(b: &mut Bench, soft: &Matter) {
    b.stage = 5;
    // each column keeps its corners at the same places along it, so that edges run on from one to the next
    let columns: Vec<(Curve<2>, Vec<f32>)> = (0..=150).map(|i| {
        let y = -0.785 + 1.57 * i as f32 / 150.0;
        let (o, [back, down]) = (slot(y), bend(y));
        let mix = |a: [f32; 2], b: [f32; 2]| [a[0] + (b[0] - a[0]) * o + back, a[1] + (b[1] - a[1]) * o + down];
        let own = |p: [f32; 2]| mix(p, p);
        let mut k = vec![own([1.425, 0.958]), own([1.540, 0.990]), own([1.650, 1.016]), own([1.715, 1.019]), own([1.733, 1.013]), own([1.737, 1.004])];
        k.extend([mix([1.744, 0.985], [1.724, 0.999]), mix([1.750, 0.965], [1.660, 0.9965]), mix([1.753, 0.956], [1.650, 0.994]), mix([1.762, 0.925], [1.640, 0.905]), mix([1.764, 0.918], [1.648, 0.901]), own([1.760, 0.901]), own([1.772, 0.897])]);
        k.extend([0.888, 0.850, 0.800, 0.740, 0.680, 0.620, 0.570, 0.545].map(|z| [front(y, z), z + down]));
        k.push(own([1.600, 0.528]));
        let mut run = vec![0.0f32];
        for w in k.windows(2) {
            run.push(run[run.len() - 1] + Vec2::from(w[0]).distance(Vec2::from(w[1])).max(1e-5));
        }
        (Curve::new(&k), run)
    }).collect();
    let skin = |t: f32, key: f32| {
        let f = t * 150.0;
        let (i, j) = ((f as usize).min(149), (key as usize).min(20));
        let [a, z] = [i, i + 1].map(|i| { let (k, run) = &columns[i]; Vec2::from(k.at(run[j] + (run[j + 1] - run[j]) * (key - j as f32))) });
        a.lerp(z, f - i as f32)
    };
    b.sheet("dash", Mesh::grid(126, 150, |s, t| {
        let p = skin(t, s * 21.0);
        c(p.x, -0.785 + 1.57 * t, p.y)
    }), Finish::Fascia, 3.0, 22.0, soft);

    // the slot is dark right across, with the dials before the driver and the clock in the middle
    let deep = |u: f32, v: f32| c(slot_back(-u, v) + 0.007, -u, v + bend(u)[1]);
    let deep = Face(&deep);
    b.rides("instrument surround", Mesh::grid(48, 120, |s, t| {
        let y = -0.585 + 1.245 * t;
        let p = skin((y + 0.785) / 1.57, 5.6 + 6.0 * s);
        // a lining 3 mm inside the hole
        let [back, down] = bend(y);
        let p = p + (Vec2::new(1.705 + back, 0.950 + down) - p).normalize() * 0.003;
        c(p.x, y, p.y)
    }), Finish::Black, 0.8, "dash");
    b.rides("instrument cluster", deep.lid([-DRIVER, 0.9475], [0.205, 0.0425], 0.012, 0.003), Finish::Dial, 1.4, "dash");
    let on = |u: f32, v: f32| { let (p, n) = deep.spot(u, v); p + n * 0.0034 };
    let on = Face(&on);
    let mut d = Dials::default();
    let up = 0.9455;
    let round = [PI * 1.17, -PI * 0.17];
    d.add(&on, &Gauge { mid: [-DRIVER - 0.054, up], r: 0.0400, sweep: round, marks: 9, fine: 1, words: &["0", "1", "2", "3", "4", "5", "6", "7", "8"], red: 0.77, hand: 0.0 });
    d.add(&on, &Gauge { mid: [-DRIVER + 0.054, up], r: 0.0400, sweep: round, marks: 8, fine: 1, words: &["0", "20", "40", "60", "80", "100", "120", "140"], red: 2.0, hand: 0.0 });
    d.add(&on, &Gauge { mid: [-DRIVER - 0.150, up - 0.010], r: 0.0250, sweep: [-0.9, 0.9], marks: 3, fine: 1, words: &["C", "", "H"], red: 0.9, hand: 0.42 });
    d.add(&on, &Gauge { mid: [-DRIVER + 0.150, up - 0.010], r: 0.0250, sweep: [PI + 0.9, PI - 0.9], marks: 3, fine: 1, words: &["E", "", "F"], red: 2.0, hand: 0.68 });
    for (i, w) in ["P", "R", "N", "D", "2", "L"].iter().enumerate() {
        d.marks.add(&on.text(w, [-DRIVER, up + 0.028 - 0.0115 * i as f32], 0.0050, 0.0));
    }
    b.rides("dial marks", d.marks, Finish::White, 0.05, "dash");
    b.rides("dial red marks", d.red, Finish::Red, 0.02, "dash");
    b.rides("dial hands", d.hands, Finish::Amber, 0.05, "dash");
    b.rides("dial hubs", d.hubs, Finish::Black, 0.05, "dash");
    b.rides("clock", deep.lid([0.020, 0.9475], [0.118, 0.040], 0.006, 0.006).with(&deep.lid([-0.070, 0.9475], [0.0245, 0.034], 0.003, 0.007)), Finish::Black, 0.5, "dash");
    b.rides("clock display", deep.lid([-0.006, 0.952], [0.026, 0.0085], 0.001, 0.0070).with(&deep.lid([0.076, 0.952], [0.046, 0.0085], 0.001, 0.0070)), Finish::Lining, 0.1, "dash");

    let low = |u: f32, v: f32| c(front(-u, v), -u, v + bend(u)[1]);
    let low = Face(&low);
    // soft lids: an airbag, a glovebox, and a knee panel under the column
    b.rides("front passenger airbag", low.lid([0.425, 0.815], [0.215, 0.056], 0.034, 0.005), Finish::Fascia, 6.0, "dash");
    b.rides("glovebox lid", low.lid([0.430, 0.655], [0.222, 0.070], 0.026, 0.008), Finish::Fascia, 2.0, "dash");
    b.rides("glovebox latch", low.lid([0.430, 0.708], [0.032, 0.008], 0.006, 0.012), Finish::FasciaDark, 0.1, "dash");
    b.rides("knee panel", low.lid([-0.425, 0.640], [0.228, 0.062], 0.024, 0.006), Finish::Fascia, 1.5, "dash");
    for (side, u) in [("left", -0.655), ("right", 0.662)] {
        let tall = if side == "left" { [0.800, 0.052] } else { [0.815, 0.040] };
        let own = if side == "left" { [0.064, tall[1] + 0.012] } else { [0.052, tall[1]] };
        let mid = [u, tall[0] - if side == "left" { 0.018 } else { 0.0 }];
        b.rides(&format!("dash end panel {side}"), low.lid(mid, own, 0.016, 0.004), Finish::Fascia, 0.3, "dash");
        let (m, dark) = low.vent([u, 0.818], [0.044, 0.029], 5);
        b.rides(&format!("air vent {side}"), m, Finish::FasciaDark, 0.3, "dash");
        b.rides(&format!("air vent throat {side}"), dark, Finish::Black, 0.1, "dash");
    }
    b.rides("mirror switch", low.lid([-0.686, 0.752], [0.017, 0.017], 0.005, 0.009).with(&low.knob([-0.686, 0.752], 0.007, 0.016, 0.5).0).with(&low.knob([-0.648, 0.752], 0.0105, 0.016, 1.0).0).with(&low.lid([-0.616, 0.752], [0.0085, 0.0145], 0.003, 0.009)), Finish::Black, 0.2, "dash");
    let (p, n) = low.spot(-0.208, 0.795);
    b.rides("ignition lock bezel", turned(p, n, &[[0.0, 0.031], [0.004, 0.030], [0.008, 0.025], [0.009, 0.021], [0.006, 0.019]], 44), Finish::Black, 0.1, "dash");
    b.rides("ignition lock", turned(p, n, &[[0.002, 0.0185], [0.009, 0.018], [0.010, 0.015], [0.008, 0.012], [0.009, 0.0]], 44), Finish::Steel, 0.4, "dash");
    b.rides("ignition keyhole", low.lid([-0.208, 0.795], [0.0012, 0.0055], 0.001, 0.0105), Finish::Black, 0.01, "dash");

    // the centre panel: one dark moulding with its sides rolled back
    let place = |u: f32, v: f32| c(middle(v), -u * middle_half(v) / 0.150, v);
    b.rides("centre panel", Mesh::grid(60, 44, |s, t| {
        let w = 2.0 * t - 1.0;
        let z = 0.440 + 0.470 * s;
        let (flat, over) = (w.clamp(-0.72, 0.72) / 0.72, ((w.abs() - 0.72) / 0.28).max(0.0));
        let top = ease(0.93, 1.0, s);
        let edge = 0.006 * ease(0.90, 1.0, flat.abs()) * (1.0 - over).powi(2);
        c(middle(z) + edge - 0.062 * over.powi(2) - 0.050 * top.powi(2), (flat * (middle_half(z) + 0.004) + w.signum() * 0.016 * (over * PI * 0.5).sin()) * if w == 0.0 { 0.0 } else { 1.0 }, z - 0.006 * top.powi(2))
    }), Finish::FasciaDark, 3.0, "dash");
    let mid = Face(&place);
    b.rides("centre vent panel", mid.lid([0.0, 0.8475], [0.146, 0.044], 0.012, 0.003), Finish::Black, 0.6, "dash");
    let (mut m, mut dark) = mid.vent([-0.078, 0.8475], [0.056, 0.030], 6);
    let (m2, d2) = mid.vent([0.078, 0.8475], [0.056, 0.030], 6);
    m.add(&m2);
    dark.add(&d2);
    b.rides("centre air vents", m, Finish::FasciaDark, 0.6, "dash");
    b.rides("centre air vent throats", dark, Finish::Black, 0.1, "dash");
    b.rides("hazard switch", mid.lid([0.0, 0.8475], [0.0115, 0.017], 0.004, 0.012), Finish::FasciaDark, 0.05, "dash");
    let corner = |k: usize| Vec2::new(0.0, 0.8465) + Vec2::from_angle(PI * (0.5 + k as f32 * 2.0 / 3.0)) * 0.0078;
    let lines: Mesh = (0..3).fold(Mesh::default(), |g, k| {
        let (a, z) = (corner(k), corner(k + 1));
        let d = (z - a).normalize();
        g.with(&mid.lay(Mesh::block(Vec3::new(0.0072, 0.0007, 0.0002), 0.0001).map(|q| ((a + z) * 0.5 + d * q.x + d.perp() * q.y).extend(0.0123 + q.z))))
    });
    b.rides("hazard switch sign", lines, Finish::Red, 0.01, "dash");

    b.rides("radio", mid.lid([0.0, 0.7300], [0.143, 0.0660], 0.006, 0.004).with(&mid.lid([0.0, 0.7180], [0.092, 0.0440], 0.004, 0.0065)), Finish::Black, 2.6, "dash");
    b.rides("radio display", mid.lid([0.0, 0.7370], [0.078, 0.0165], 0.002, 0.0072), Finish::Lining, 0.05, "dash");
    let mut keys = Mesh::default();
    for i in 0..4 {
        keys.add(&mid.lid([-0.066 + 0.044 * i as f32, 0.7790], [0.0185, 0.0060], 0.002, 0.0085));
    }
    for i in 0..3 {
        keys.add(&mid.lid([-0.052 + 0.052 * i as f32, 0.7095], [0.0225, 0.0050], 0.002, 0.0100));
    }
    keys.add(&mid.lid([0.010, 0.6890], [0.048, 0.0080], 0.002, 0.0085)).add(&mid.lid([-0.066, 0.6900], [0.0115, 0.0060], 0.002, 0.0100));
    let mut marks = Mesh::default();
    for s in [-1.0f32, 1.0] {
        keys.add(&mid.lid([0.118 * s, 0.7480], [0.0120, 0.0210], 0.003, 0.0095)).add(&mid.lid([0.118 * s, 0.7790], [0.0120, 0.0060], 0.002, 0.0085));
        keys.add(&turned(mid.spot(0.118 * s, 0.6960).0, mid.spot(0.118 * s, 0.6960).1, &[[0.0, 0.0165], [0.006, 0.0160], [0.007, 0.0130], [0.018, 0.0122], [0.019, 0.0110], [0.019, 0.0]], 44));
        for (y, d) in [(0.7610, 1.0f32), (0.7350, -1.0)] {
            for k in [-1.0f32, 1.0] {
                marks.add(&mid.lay(Mesh::block(Vec3::new(0.0030, 0.0005, 0.0002), 0.0001).map(|q| Vec3::new(0.118 * s + k * 0.0022 + q.x, y + q.y - d * k * q.x * 0.55, 0.0098 + q.z))));
            }
        }
        marks.add(&mid.text(if s < 0.0 { "SEEK" } else { "TUNE" }, [0.118 * s, 0.7480], 0.0036, 0.0085));
    }
    for (i, w) in ["AM", "FM", "CD", "TAPE"].iter().enumerate() {
        marks.add(&mid.text(w, [-0.066 + 0.044 * i as f32, 0.7790], 0.0040, 0.0075));
    }
    b.rides("radio keys", keys, Finish::Dial, 0.2, "dash");

    // warm air: two big knobs with cold and hot round them, two small ones, a row of buttons
    b.rides("heater controls", mid.lid([0.0, 0.6190], [0.143, 0.0400], 0.006, 0.004), Finish::Black, 1.2, "dash");
    let (mut knobs, mut warm) = (Mesh::default(), Mesh::default());
    for (u, v, r, a) in [(-0.103, 0.6200, 0.0215, PI), (0.103, 0.6200, 0.0215, PI + 0.4), (-0.032, 0.6030, 0.0135, PI + 0.9), (0.032, 0.6030, 0.0135, PI * 0.5)] {
        let (k, l) = mid.knob([u, v], r, 0.018, a);
        knobs.add(&k);
        marks.add(&l);
        if r > 0.02 {
            marks.add(&mid.arc([u, v], [r + 0.0022, r + 0.0042], PI * 0.5 + 0.06, PI * 1.12, 0.0042));
            warm.add(&mid.arc([u, v], [r + 0.0022, r + 0.0042], -PI * 0.12, PI * 0.5 - 0.06, 0.0042));
        } else {
            for i in 0..7 {
                let d = Vec2::from_angle(PI * (1.1 - 0.2 * i as f32)) * (r + 0.004);
                marks.add(&mid.lid([u + d.x, v + d.y], [0.0009, 0.0009], 0.0008, 0.0044));
            }
        }
    }
    for i in 0..4 {
        knobs.add(&mid.lid([-0.0465 + 0.031 * i as f32, 0.6425], [0.0145, 0.0060], 0.0015, 0.0085));
    }
    marks.add(&mid.text("A C", [0.0155, 0.6425], 0.0040, 0.0075));
    b.rides("heater knobs", knobs, Finish::Dial, 0.2, "dash");
    b.rides("control marks", marks, Finish::White, 0.02, "dash");
    b.rides("heater warm marks", warm, Finish::Red, 0.01, "dash");
    b.rides("centre pocket lid", mid.lid([0.0, 0.5330], [0.140, 0.0380], 0.010, 0.004), Finish::FasciaDark, 0.4, "dash");
    console(b);
}

/// Down from the centre panel, past the gear lever, and up to a padded lid between the seats.
fn console(b: &mut Bench) {
    b.rides("console", Mesh::grid(70, 48, |s, t| {
        let (x, w) = (1.850 + 0.770 * s, 2.0 * t - 1.0);
        let over = ((w.abs() - 0.74) / 0.26).max(0.0);
        let flat = w.clamp(-0.74, 0.74) / 0.74;
        // a rounded rail along either side, which the centre panel's edges run into
        let rail = 0.012 * ease(0.80, 0.94, flat.abs()) * ease(2.30, 2.22, x);
        let end = ease(0.965, 1.0, s);
        c(x, (0.102 * flat + w.signum() * 0.010 * (over * PI * 0.5).sin()) * if w == 0.0 { 0.0 } else { 1.0 }, ridge(x) + rail - 0.215 * over.powf(1.6) - 0.20 * end.powi(2))
    }), Finish::Fascia, 5.0, "front floor");
    let top = |u: f32, v: f32| c(2.060 - v, -u, ridge(2.060 - v) + 0.001);
    let top = Face(&top);
    b.rides("console panel", top.lid([0.0, 0.0], [0.080, 0.140], 0.020, 0.004), Finish::Wood, 0.4, "front floor");
    b.rides("gear gate", top.frame([0.024, 0.012], [0.043, 0.108], 0.014, 0.006, 0.009).with(&top.tile([0.024, 0.012], [0.040, 0.105], 0.012, &[[0.0, 0.0050]], true)).with(&top.frame([-0.051, 0.012], [0.025, 0.108], 0.012, 0.005, 0.009)).with(&top.tile([-0.051, 0.012], [0.022, 0.105], 0.010, &[[0.0, 0.0050]], true)), Finish::Dial, 0.6, "front floor");
    b.rides("gear gate slot", top.frame([0.042, 0.012], [0.011, 0.085], 0.010, 0.003, 0.0075), Finish::Black, 0.1, "front floor");
    let mut marks = Mesh::default();
    for (i, w) in ["P", "R", "N", "D", "2", "L"].iter().enumerate() {
        marks.add(&top.text(w, [0.010, 0.072 - 0.022 * i as f32], 0.0085, 0.0045));
    }
    b.rides("gear gate marks", marks, Finish::White, 0.02, "front floor");
    let foot = c(1.990, -0.042, 0.462);
    let up = (c(1.975, -0.042, 0.62) - foot).normalize();
    b.rides("gear lever", turned(foot, up, &[[0.0, 0.0105], [0.060, 0.0095], [0.062, 0.0]], 28), Finish::Chrome, 0.6, "front floor");
    let k = Curve::new(&[[0.056, 0.0150], [0.080, 0.0205], [0.115, 0.0270], [0.140, 0.0285], [0.158, 0.0235], [0.166, 0.0120], [0.168, 0.0]]);
    let knob = Mesh::grid(36, 48, |s, t| {
        let [h, r] = k.at(k.len() * s);
        let (q, p) = (t * TAU).sin_cos();
        foot + up * h + Vec3::new(p * r * 0.88, 0.0, q * r * 1.12)
    });
    b.rides("gear knob", knob, Finish::Leather, 0.2, "front floor");
    b.rides("gear knob button", turned(foot + up * 0.142 + Vec3::X * 0.018, Vec3::X, &[[0.0, 0.0095], [0.012, 0.0090], [0.0145, 0.0070], [0.015, 0.0]], 28), Finish::Chrome, 0.02, "front floor");
    // the lid: a cushion with a seam round its side
    let lid = Mesh::grid(48, 96, |s, t| {
        let (q, p) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.42);
        let a = s * PI;
        let (r, h) = (a.sin().max(0.0).powf(0.50), -a.cos());
        let seam = 1.0 - 0.018 * (-((h + 0.10) / 0.07).powi(2)).exp();
        let h = h.signum() * h.abs().powf(0.80);
        c(2.445 + 0.178 * f(p) * r * seam, 0.103 * f(q) * r * seam, 0.572 + 0.034 * h + 0.004 * (1.0 - f(p) * f(p)) * h.max(0.0))
    });
    b.rides("console armrest", lid, Finish::Leather, 1.6, "front floor");
    b.rides("console armrest catch", Mesh::block(Vec3::new(0.022, 0.008, 0.006), 0.004).moved(c(2.268, 0.0, 0.562)), Finish::FasciaDark, 0.05, "front floor");
}

/// Four spokes and a broad soft pad, on a column in a moulded shroud, with a stalk either side.
pub(crate) fn steering(b: &mut Bench) {
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let m = c(1.946, DRIVER, 0.880);
    let up = (Vec3::Y - axis * axis.y).normalize();
    let plane = |u: f32, v: f32| m - Vec3::X * u + up * v;
    let face = Face(&plane);
    let wheel = Wheel {
        r: 0.181,
        grip: [0.0148, 0.0162],
        pad: &[[0.0, 0.066], [0.050, 0.063], [0.092, 0.053], [0.118, 0.038], [0.126, 0.018], [0.124, -0.012], [0.112, -0.034], [0.103, -0.062], [0.095, -0.092], [0.080, -0.118], [0.058, -0.131], [0.028, -0.135], [0.0, -0.136]],
        swell: 0.020,
        spokes: &[([0.095, 0.004], [0.182, 0.012], [0.036, 0.056]), ([0.060, -0.088], [0.106, -0.148], [0.029, 0.047])],
    };
    let (rim, pad) = wheel.meshes(&face);
    b.lump("steering wheel", rim, Finish::Leather, 2.2, "steering wheel");
    b.inner("driver airbag", pad, Finish::Fascia, 1.4, "steering wheel");
    b.rides("cruise control switch", face.lid([0.121, -0.040], [0.0135, 0.0230], 0.007, 0.0100).with(&face.lid([0.121, -0.040], [0.0105, 0.0200], 0.006, 0.0125)), Finish::Black, 0.05, "steering wheel");
    let square = Quat::from_mat3(&Mat3::from_cols(up.cross(axis), up, axis));
    b.rides("steering wheel star", seven_star(0.024).turned(square).moved(m + axis * 0.0245 + up * 0.012), Finish::Chrome, 0.05, "steering wheel");
    // boss behind the spokes, then the shroud up to the dash
    b.lump("steering column", rod(m - axis * 0.012, c(1.500, DRIVER, 0.660), 0.030).with(&rod(c(1.500, DRIVER, 0.660), c(1.200, 0.330, 0.330), 0.010)), Finish::Black, 7.0, "steering wheel");
    let shroud = Mesh::grid(30, 56, |s, t| {
        let (q, p) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.62);
        let k = ease(0.0, 0.10, s).powf(0.45);
        let (w, h) = ((0.056 + 0.016 * s) * k, (0.052 + 0.022 * s) * k);
        m - axis * (0.046 + 0.190 * s) + Vec3::X * w * f(p) + up * (h * f(q) - 0.010 - 0.010 * s)
    });
    b.inner("steering column shroud", shroud, Finish::Fascia, 0.8, "steering wheel");
    let mut stalks = Mesh::default();
    for (side, lift) in [(1.0f32, 0.20f32), (-1.0, 0.24)] {
        let from = m - axis * 0.088 + Vec3::X * side * 0.050 + up * 0.034;
        let to = Vec3::new(side, 0.0, 0.0) + up * lift;
        stalks.add(&turned(from, to.normalize(), &[[0.0, 0.0085], [0.055, 0.0080], [0.066, 0.0125], [0.105, 0.0150], [0.112, 0.0140], [0.1135, 0.0]], 32));
    }
    b.inner("steering column stalks", stalks, Finish::Black, 0.3, "steering wheel");

    // the pedals, with ribbed rubber on the brake
    let hang = |y: f32, z: f32, x: f32| rod(c(x, y, z), c(1.350, y, 0.660), 0.008);
    let tread = |x: f32, y: f32, z: f32, half: [f32; 2], lean: f32, ribs: usize| {
        let q = Quat::from_rotation_x(lean);
        let mut m = Mesh::block(Vec3::new(half[0], half[1], 0.006), 0.005);
        for i in 0..ribs {
            let k = 2.0 * (i as f32 + 0.5) / ribs as f32 - 1.0;
            m.add(&Mesh::block(Vec3::new(half[0] * 0.90, half[1] / ribs as f32 * 0.55, 0.002), 0.0015).moved(Vec3::new(0.0, k * half[1] * 0.90, -0.007)));
        }
        m.turned(q).moved(c(x, y, z))
    };
    b.rides("brake pedal", tread(1.515, 0.320, 0.420, [0.056, 0.027], -0.35, 5).with(&hang(0.320, 0.425, 1.510)), Finish::Rubber, 1.6, "bulkhead");
    b.rides("accelerator pedal", tread(1.500, 0.190, 0.400, [0.027, 0.078], -0.60, 9), Finish::Rubber, 0.8, "bulkhead");
    b.rides("parking brake pedal", tread(1.490, 0.590, 0.450, [0.032, 0.020], -0.35, 3).with(&hang(0.590, 0.455, 1.485)), Finish::Rubber, 0.9, "bulkhead");
}

/// Door casings: leather above, an armrest with its handle and switches, a pocket below.
pub(crate) fn casings(b: &mut Bench, soft: &Matter) {
    b.stage = 6;
    for (n, a, z) in [("front door", 1.530f32, 2.540f32), ("rear door", 2.650, 3.420)] {
        let long = z - a;
        let inner = |x: f32, h: f32| {
            let s = (x - a) / long;
            let ends = ease(0.06, 0.20, s) * ease(1.0, 0.84, s);
            // the armrest swells out of the door, flat on top
            let rest = 0.062 * ease(0.560, 0.640, h) * ease(0.690, 0.655, h) * ends;
            let sill = 0.014 * ease(0.840, 0.880, h) * ease(0.940, 0.905, h);
            let low = 0.012 * ease(0.520, 0.480, h);
            0.800 - 0.030 * ease(0.870, 0.935, h) - rest - sill - low
        };
        let casing = Mesh::grid(100, 90, |s, t| {
            let (x, h) = (a + long * s, 0.350 + 0.585 * t);
            c(x, inner(x, h), h)
        });
        b.sheet(&format!("{n} casing ~"), casing, Finish::Fascia, 2.0, 5.0, soft);
        b.weld(&format!("{n} casing ~"), &format!("{n} ~"), 0.17, 0.10, 3.0);
        b.sheet(&format!("{n} beam ~"), beam(&[c(a - 0.010, 0.848, 0.520), c((a + z) * 0.5, 0.862, 0.500), c(z + if a > 2.6 { -0.10 } else { 0.012 }, 0.850, 0.480)], 0.012, 0.024), Finish::Under, 2.0, 3.6, &metal(9.0e8, 1.2e9, 0.15));
        b.weld(&format!("{n} beam ~"), &format!("{n} ~"), 0.075, 0.09, 9.0);
        b.weld(&format!("{n} beam ~"), &format!("{n} casing ~"), 0.12, 0.30, 4.0);

        let wall = |u: f32, v: f32| c(-u, inner(-u, v), v);
        let wall = Face(&wall);
        let on = format!("{n} casing ~");
        let mid = -(a + long * 0.52);
        b.rides(&format!("{n} casing leather ~"), wall.lid([mid - 0.030, 0.770], [long * 0.40, 0.058], 0.030, 0.006), Finish::Leather, 0.6, &on);
        let grab = [-(a + long * 0.20), 0.782];
        b.rides(&format!("{n} inner handle bezel ~"), wall.frame(grab, [0.058, 0.029], 0.028, 0.007, 0.013).with(&wall.tile(grab, [0.053, 0.024], 0.024, &[[0.0, 0.0070]], true)), Finish::FasciaDark, 0.1, &on);
        b.rides(&format!("{n} inner handle ~"), wall.lid([grab[0] - 0.006, grab[1]], [0.036, 0.0105], 0.010, 0.016), Finish::Chrome, 0.2, &on);
        let sw = [mid + 0.10, 0.668];
        b.rides(&format!("{n} switch panel ~"), wall.lid(sw, [if a < 2.0 { 0.125 } else { 0.060 }, 0.014], 0.010, 0.004), Finish::Wood, 0.2, &on);
        let keys = if a < 2.0 { 4 } else { 1 };
        b.rides(&format!("{n} window switches ~"), (0..keys).fold(Mesh::default(), |g, i| g.with(&wall.lid([sw[0] + 0.036 * (i as f32 - 0.5 * (keys - 1) as f32), sw[1]], [0.0125, 0.0070], 0.003, 0.0085))), Finish::Black, 0.1, &on);
        b.rides(&format!("{n} pocket ~"), wall.lid([mid - 0.060, 0.455], [long * 0.30, 0.058], 0.020, 0.012), Finish::Fascia, 0.6, &on);
        let horn = [-(a + long * 0.12), 0.470];
        b.rides(&format!("{n} loudspeaker ~"), (0..9).fold(wall.frame(horn, [0.062, 0.062], 0.060, 0.006, 0.008), |g, i| {
            let y = 0.0125 * (i as f32 - 4.0);
            g.with(&wall.lid([horn[0], horn[1] + y], [(0.0575f32 * 0.0575 - y * y).max(0.0).sqrt(), 0.0040], 0.003, 0.0055))
        }), Finish::FasciaDark, 0.4, &on);
    }
}
