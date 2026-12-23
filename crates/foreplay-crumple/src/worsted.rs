// SPDX-License-Identifier: MPL-2.0
//! Worsted: a touring coach of about 1960. Everything about it is round: a nose like a loaf, a
//! tail like an egg, windows that carry on up into the edge of the roof. The driver sits ahead of
//! the front wheels, thirty-eight people on nine rows behind, and a diesel six hums under the last.

use crate::heavy::{Gang, belt, big_wheel, button, diesel_six, elbow, frame, girdle, glaze, handrail, hoop, hot, lens, letters, line, mild, pew, pipe, poly, radiator, round_lamp, square, tread_plate, weigh};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, boxed, bullet, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::works::{Hull, bead, beam, blade, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "worsted",
    trim: Trim { paint: [0.80, 0.755, 0.62], second: [0.012, 0.115, 0.36], metal: 0.0, seats: [0.30, 0.028, 0.022], carpet: [0.06, 0.055, 0.05] },
    weighs: 5500.0,
    drives: Drives { low: false, top_speed: 26.4, to_sixty: 60.0, grip: 0.70, front_drive: 0.0, redline_rpm: 3000.0, drag_area: 3.4, spring: 130_000.0 },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 2.250;
const REAR: f32 = 6.430;
const GANG: Gang = Gang {
    tyre: Tyre { r: 0.482, wide: 0.236, bead: 0.254, hub: 0.466, blocks: false },
    base: REAR - AXLE, track: 2.000, rear_track: 2.030, twin: 0.268, springs: [0.480, 0.520], long: [0.62, 0.74], kg: 1.15,
    rim: Finish::Paint, hub: Finish::Chrome, holes: [10, 10], drive: -1.0,
};

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

/// The same place read back: x, distance from the middle, z.
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 0.200], [0.50, 0.135], [0.75, 0.100], [1.05, 0.098], [1.30, 0.130], [1.48, 0.182], [1.75, 0.300], [2.00, 0.455], [2.20, 0.640], [2.42, 0.95], [2.70, 1.60]], z) + 0.330 * (y / 1.24).abs().powf(2.4)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 9.070], [0.55, 9.130], [0.90, 9.155], [1.25, 9.125], [1.50, 9.050], [1.75, 8.910], [2.00, 8.690], [2.20, 8.440], [2.42, 8.060], [2.70, 7.40]], z) - 0.480 * (y / 1.24).abs().powf(2.3)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.34, 1.180], [0.46, 1.212], [0.70, 1.235], [1.05, 1.240], [1.35, 1.232], [1.60, 1.208], [1.90, 1.160], [2.15, 1.098], [2.45, 0.99], [2.70, 0.87]], z) - 0.035 * ease(2.2, 0.3, x) - 0.060 * ease(6.8, 9.1, x)
}

fn crown(x: f32, y: f32) -> f32 {
    glide(&[[0.4, 2.52], [1.2, 2.640], [2.2, 2.700], [4.5, 2.720], [6.6, 2.690], [7.8, 2.600], [9.0, 2.42]], x) - 0.115 * (y.abs() / 0.95).powf(2.2)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, (q.x - tail(q.y, q.z)) * 0.92);
    let round = smooth_max(f.max(t), q.y - flank(q.x, q.z), if f > t { 0.55 } else { 0.75 });
    smooth_max(round, q.z - crown(q.x, q.y), 0.46).max(0.34 - q.z)
}

const HULL: Hull = Hull { skin: body, nose: 0.095 - AXLE, tail: 9.156 - AXLE, wide: 1.242, low: 0.42, high: 2.722 };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.side(x - AXLE, z);
    p + HULL.out(p) * out
}

fn on_nose(y: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.end(y, z, false);
    p + HULL.out(p) * out
}

fn on_tail(y: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.end(y, z, true);
    p + HULL.out(p) * out
}

const GAP: f32 = 0.003;
/// Windows along the side, from the one behind the door to the last before the round tail.
const SIDE: [[f32; 2]; 5] = [[1.930, 3.170], [3.250, 4.490], [4.570, 5.810], [5.890, 6.990], [7.070, 7.900]];
const POSTS: [f32; 6] = [1.885, 3.210, 4.530, 5.850, 7.030, 7.950];
const SILL: f32 = 1.500;
const HEAD: f32 = 2.000;
/// The gutter: below it the side windows, above it the glass in the roof.
const GUTTER: f32 = 2.055;

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 || q.z < 1.3 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.018, 1.480], [1.070, 1.480], [1.000, 2.080], [0.018, 2.130]], 0.075)
}

fn window(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    let last = i == 4;
    let [a, z] = SIDE[i];
    if last {
        // its hind corner is one long curve
        smooth_max(square(q.x, q.z, [a, SILL], [z, HEAD], 0.06), Vec2::new(q.x - a - 0.25, q.z - SILL + 0.02).length() - 0.60, 0.05)
    } else {
        square(q.x, q.z, [a, SILL], [z, HEAD], 0.06)
    }
}

fn skylight(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.z < GUTTER || q.y < 0.3 { return 1.0; }
    let [lo, hi] = if i == 5 { [1.090, 1.840] } else { SIDE[i] };
    square(q.x, q.z, [lo, 2.100], [hi - if i == 4 { 0.25 } else { 0.0 }, if i == 5 { 2.400 } else { 2.490 }], 0.055)
}

fn tail_screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 7.9 || q.z < 1.3 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.018, 1.500], [0.710, 1.500], [0.650, 2.210], [0.018, 2.270]], 0.075)
}

fn tail_corner(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 7.9 || q.z < 1.3 { return 1.0; }
    let lean = 0.17 * (q.z - 1.52);
    smooth_max(smooth_max(0.765 - 0.09 * (q.z - 1.52) - q.y, 8.010 - lean - q.x, 0.06), (q.z - 1.835).abs() - 0.315, 0.09)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.900, 0.470], [1.640, 0.470], [1.650, 0.700], [1.745, 0.960], [1.800, 1.060], [1.800, 2.030], [1.010, 2.030], [0.900, 1.500]], 0.055)
}

fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.950, 1.480], [1.750, 1.480], [1.750, 1.985], [1.055, 1.985]], 0.055)
}

fn arch(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    GANG.arch(q.x - AXLE, q.z, rear, 0.590, 0.560)
}

/// The boot runs right through under the floor, between the axles.
fn flap(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.8 { return 1.0; }
    let lo = 3.080 + 1.290 * i as f32;
    square(q.x, q.z, [lo, 0.500], [lo + 1.260, 1.090], 0.045)
}

fn engine_lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 8.2 { return 1.0; }
    square(q.y, q.z, [-0.640, 0.590], [0.640, 1.330], 0.110)
}

/// Where the blue goes: a band under the windows all the way round, and a long sweep that starts
/// with a round end in the door, dips under the front wheel and climbs to the tail.
fn blue(p: Vec3) -> f32 {
    let q = r(p);
    let band = (q.z - 1.415).abs() - 0.040;
    let x = q.x + 1.05 * ease(6.4, 8.2, q.x) * (q.z - 0.42);
    let outer = square(x, q.z, [0.980, 0.30], [8.560, 1.290], 0.36);
    let inner = square(x, q.z, [2.980, 0.560], [7.700, 1.110], if x < 5.0 { 0.18 } else { 0.27 });
    // three darts run on ahead of the pale field
    let darts = (0..3).map(|i| { let z = 0.985 - 0.070 * i as f32; ((q.z - z).abs() - 0.013).max(2.78 - 0.08 * i as f32 - q.x).max(q.x - 3.3) }).fold(1.0, f32::min);
    // the wheels wear pale brows
    let brow = arch(p, false).min(arch(p, true)) - 0.085;
    outer.max(-inner.min(darts)).max(-brow).min(band)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let lip = 0.022 * ease(0.092, 0.070, arch(p, false).min(arch(p, true)).abs());
    // a swage under the windows, and a step to the sill
    lip + 0.006 * (-((q.z - 1.418) / 0.012).powi(2)).exp() - 0.007 * ease(0.475, 0.455, q.z)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = HULL.half(0.022, press);
    let (top, walls) = skin.cut(|p| GUTTER - p.y);
    let stripe = |b: &mut Bench, n: &str, m: &Mesh, on: &str, both: bool| {
        let m = m.keep(blue).offset(0.0014);
        if !m.tris.is_empty() {
            b.rides(&format!("{n} blue"), if both { m.both() } else { m }, Finish::Second, 0.4, on);
        }
    };
    b.stage = 4;
    let lights = |p: Vec3| (0..6).map(|i| skylight(i, p)).fold(1.0, f32::min);
    let cap = top.drop(lights).drop(screen).drop(tail_screen).drop(tail_corner);
    b.sheet("roof", fold(cap.clone(), 0.003, 0.014).both(), Finish::Second, 1.25, 0.0, &mild);
    b.rides("headlining", cap.offset(-0.066).both(), Finish::Lining, 14.0, "roof");
    for i in 0..6 {
        glaze(b, &HULL, &format!("roof glass {} ~", i + 1), top.keep(|p| skylight(i, p)), "roof", false, true);
    }
    // a hatch in the roof, standing a hand open
    let lid = Mesh::grid(40, 40, |s, t| {
        let (x, y) = (3.55 + 1.45 * s, -0.46 + 0.92 * t);
        c(x, y, crown(x, y) + 0.030 + 0.050 * (1.0 - s))
    });
    b.rides("roof hatch", lid.hem(0.008, 0.030, |_| true), Finish::Second, 9.0, "roof");

    b.stage = 7;
    let ahead = |p: Vec3| r(p).x - 0.780;
    let front = walls.keep(ahead).drop(screen);
    let front = front.drop(mouth);
    b.sheet("front panel", fold(front.clone(), 0.003, 0.014).both(), Finish::Paint, 1.5, 0.0, &mild);
    stripe(b, "front panel", &front, "front panel", true);
    glaze(b, &HULL, "windscreen ~", skin.keep(screen), "front panel", true, true);

    b.stage = 6;
    let long = walls.keep(|p| (0.780 - r(p).x).max(r(p).x - 7.990)).drop(|p| arch(p, false)).drop(|p| arch(p, true));
    let leaf = long.keep(|p| door(p) + GAP).drop(door_window);
    b.sheet("front door ~", fold(leaf.clone(), 0.003, 0.024), Finish::Paint, 1.0, 0.0, &mild);
    stripe(b, "front door ~", &leaf, "front door ~", false);
    glaze(b, &HULL, "front door glass ~", long.keep(door_window), "front door ~", false, true);
    let cut = |p: Vec3| (0..5).map(|i| window(i, p)).fold(1.0, f32::min).min(door(p) - GAP).min(flap(0, p) - GAP).min(flap(1, p) - GAP);
    let side = long.drop(cut);
    b.stage = 5;
    b.sheet("side panel ~", fold(side.clone(), 0.003, 0.016), Finish::Paint, 1.5, 0.0, &mild);
    stripe(b, "side panel ~", &side, "side panel ~", false);
    for i in 0..5 {
        let pane = long.keep(|p| window(i, p));
        glaze(b, &HULL, &format!("side glass {} ~", i + 1), pane, "side panel ~", false, true);
        if i < 4 {
            // the upper part slides: a bright rail across, and a pull
            let [a, z] = SIDE[i];
            let rail: Vec<Vec3> = (0..=40).map(|k| on_side(a + (z - a) * k as f32 / 40.0, 1.800, 0.004)).collect();
            let mid: Vec<Vec3> = (0..=10).map(|k| on_side(0.5 * (a + z), 1.800 + 0.195 * k as f32 / 10.0, 0.004)).collect();
            b.rides(&format!("window rail {} ~", i + 1), bead(&rail, 0.008, 0.008, false).with(&Mesh::sweep(&mid, &ellipse(0.008, 0.008, 10), true, false, |_| Vec3::Z, |_| 1.0)), Finish::Chrome, 0.8, "side panel ~");
        }
    }
    b.stage = 8;
    for i in 0..2 {
        let m = long.keep(|p| flap(i, p) + GAP);
        let n = format!("luggage flap {} ~", i + 1);
        b.sheet(&n, fold(m.clone(), 0.003, 0.018), Finish::Paint, 1.0, 0.0, &mild);
        stripe(b, &n, &m, &n, false);
        let x = 3.710 + 1.290 * i as f32;
        b.rides(&format!("luggage catches {} ~", i + 1), [-0.40f32, 0.40].iter().fold(Mesh::default(), |m, d| m.with(&turned(on_side(x + d, 0.560, 0.0), Vec3::X, &[[0.0, 0.024], [0.010, 0.022], [0.014, 0.010], [0.022, 0.009], [0.024, 0.0]], 28))), Finish::Chrome, 0.4, &n);
    }

    // the tail
    b.stage = 5;
    let back = walls.keep(|p| 7.990 - r(p).x).drop(tail_screen).drop(tail_corner);
    let end = back.drop(|p| engine_lid(p) - GAP);
    b.sheet("tail panel", fold(end.clone(), 0.003, 0.014).both(), Finish::Paint, 1.5, 0.0, &mild);
    stripe(b, "tail panel", &end, "tail panel", true);
    glaze(b, &HULL, "rear window ~", skin.keep(tail_screen), "roof", false, true);
    glaze(b, &HULL, "tail corner glass ~", skin.keep(tail_corner), "roof", false, true);
    b.stage = 9;
    let slats = |p: Vec3| { let q = r(p); let k = ((q.z / 0.046).fract() - 0.5).abs() * 0.046 - 0.009; k.max(q.y - 0.46).max(0.74 - q.z).max(q.z - 1.20) };
    b.sheet("engine lid", fold(back.keep(|p| engine_lid(p) + GAP).drop(slats), 0.003, 0.016).both(), Finish::Paint, 1.0, 0.0, &mild);
}

/// Middle of the headlamp: y, z.
const LAMP: [f32; 2] = [0.815, 0.850];

/// The wide mouth in the nose, a headlamp in each corner of it.
fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.8 { return 1.0; }
    square(q.y, q.z, [-0.960, 0.705], [0.960, 0.995], 0.142)
}

fn trim(b: &mut Bench) {
    b.stage = 8;
    let run = |a: f32, z: f32, h: f32, o: f32| { let n = ((z - a) / 0.04).max(2.0) as usize; (0..=n).map(|i| on_side(a + (z - a) * i as f32 / n as f32, h, o)).collect::<Vec<_>>() };
    let gutter = Mesh::sweep(&run(0.95, 7.75, GUTTER, 0.002), &[[-0.005, -0.009], [0.014, -0.008], [0.020, 0.004], [0.017, 0.009], [0.011, 0.001], [-0.005, -0.001]].map(Vec2::from), true, false, |_| Vec3::Y, bullet).flipped();
    b.rides("gutter ~", gutter, Finish::Chrome, 3.0, "roof");
    b.rides("waist moulding ~", bead(&run(1.815, 7.96, 1.440, 0.008), 0.006, 0.011, false), Finish::Chrome, 2.0, "side panel ~");
    b.rides("door moulding ~", bead(&run(0.915, 1.785, 1.440, 0.008), 0.006, 0.011, false), Finish::Chrome, 0.4, "front door ~");
    b.rides("sill moulding ~", bead(&run(2.86, 5.82, 0.478, 0.006), 0.006, 0.012, false), Finish::Chrome, 1.4, "side panel ~");
    let k: Vec<Vec3> = (0..=60).map(|i| on_nose(0.98 * i as f32 / 60.0, 1.440, 0.008)).collect();
    b.rides("nose moulding", bead(&k, 0.006, 0.011, false).both(), Finish::Chrome, 0.8, "front panel");
    // bars across the mouth, a dark tray behind, a bright lip round it
    let across = |z: f32, half: f32, o: f32| (0..=60).map(|k| { let y = half * (k as f32 / 30.0 - 1.0); let p = on_nose(y.abs(), z, o); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>();
    let mut bars = Mesh::default();
    for i in 0..6 {
        bars.add(&bead(&across(0.735 + 0.046 * i as f32, 0.665, -0.022), 0.010, 0.008, false));
    }
    for y in [-0.44f32, -0.22, 0.0, 0.22, 0.44] {
        bars.add(&Mesh::sweep(&[0.72f32, 0.78, 0.85, 0.92, 0.98].map(|z| { let p = on_nose(y.abs(), z, -0.034); Vec3::new(y, p.y, p.z) }), &ellipse(0.005, 0.005, 8), true, false, |_| Vec3::Z, |_| 1.0));
    }
    b.rides("grille", bars, Finish::Chrome, 4.0, "front panel");
    b.rides("grille tray", Mesh::grid(20, 90, |s, t| { let (y, z) = (0.950 * (2.0 * t - 1.0), 0.715 + 0.270 * s); let p = on_nose(y.abs(), z, -0.050 - 0.030 * ease(0.95, 0.85, y.abs())); Vec3::new(y, p.y, p.z) }), Finish::Black, 3.0, "front panel");
    let edge = crate::works::rim_of(&HULL.half(0.022, |_| 0.0).both().keep(mouth), 300);
    b.rides("grille lip", bead(&edge.iter().map(|p| *p + Vec3::Z * 0.004).collect::<Vec<_>>(), 0.013, 0.012, true), Finish::Chrome, 1.6, "front panel");
    // a shade over the screens
    let brow: Vec<Vec3> = (0..=50).map(|i| { let y = 1.040 * i as f32 / 50.0; on_nose(y, 2.150 - 0.050 * (y / 1.04).powi(3), 0.0) }).collect();
    let n = brow.len();
    let shade = Mesh::grid(n - 1, 10, |s, t| { let i = (s * (n - 1) as f32).round() as usize; brow[i] + Vec3::new(0.10 * i as f32 / n as f32, -0.030 * t * t + 0.012 * (t * PI).sin(), 1.0) * Vec3::new(t, 1.0, 0.130 * t * (1.0 - s.powi(5))) });
    b.rides("sun shade", shade.thick(0.002).both(), Finish::Second, 3.0, "roof");
    // the name, in the plain capitals of its day
    let front = |y: f32, z: f32| { let p = on_nose(y.abs(), z, 0.0); let o = HULL.out(p); (Vec3::new(p.x.copysign(y), p.y, p.z), Vec3::new(o.x.copysign(y), o.y, o.z)) };
    b.rides("name", letters("WORSTED", 0.080, 0.014, |x, z| { let (p, o) = front(x, 1.215 + z); (p + o * 0.004, o) }), Finish::Chrome, 0.5, "front panel");
    // a winged reel between the lamps
    let (m, o) = front(0.0, 1.105);
    let q = Quat::from_rotation_arc(Vec3::Z, o);
    let mut reel = Mesh::default();
    for s in [-1.0f32, 1.0] {
        for i in 0..4 {
            let (z, w) = (0.050 - 0.026 * i as f32, 0.40 - 0.075 * i as f32);
            let l: Vec<Vec3> = (0..=20).map(|k| { let y = s * (0.075 + (w - 0.075) * k as f32 / 20.0); let (p, o) = front(y, 1.105 + z + 0.05 * (y.abs() - 0.075)); p + o * 0.008 }).collect();
            reel.add(&Mesh::sweep(&l, &ellipse(0.0065, 0.0085, 10), true, false, |_| Vec3::Z, |t| 1.0 - 0.85 * t * t));
        }
    }
    reel.add(&turned(Vec3::ZERO, Vec3::Z, &[[0.0, 0.074], [0.014, 0.072], [0.018, 0.060], [0.012, 0.055], [0.012, 0.022], [0.026, 0.018], [0.030, 0.0]], 56).turned(q).moved(m));
    b.rides("badge", reel, Finish::Chrome, 1.0, "front panel");

    let m = on_nose(LAMP[0], LAMP[1], 0.0);
    let face = (HULL.out(m) * 0.20 + Vec3::Z * 0.80).normalize();
    round_lamp(b, "headlamp", m - face * 0.012, face, 0.108, "front panel");
    let m = on_nose(0.660, 0.600, 0.0);
    round_lamp(b, "fog lamp", m + Vec3::Z * 0.030, Vec3::Z, 0.068, "front panel");
    let (l, rim) = { let m = on_nose(1.030, 1.130, 0.0); button(m, HULL.out(m), 0.040, 0.024) };
    b.rides("turn signal ~", l, Finish::Amber, 0.1, "front panel");
    b.rides("turn signal rim ~", rim, Finish::Chrome, 0.1, "front panel");
    let (mut red, mut amber, mut rims) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q, is_red) in [(0.900f32, 0.900f32, 0.048f32, true), (0.900, 1.020, 0.036, false), (0.860, 1.360, 0.034, true)] {
        let m = on_tail(y, z, 0.0);
        let (l, k) = button(m, HULL.out(m), q, 0.030);
        if is_red { red.add(&l); } else { amber.add(&l); }
        rims.add(&k);
    }
    b.rides("tail lamp ~", red, Finish::Red, 0.4, "tail panel");
    b.rides("tail turn signal ~", amber, Finish::Amber, 0.2, "tail panel");
    b.rides("tail lamp rims ~", rims, Finish::Chrome, 0.3, "tail panel");
    let k = on_tail(0.0, 0.700, 0.004);
    b.rides("rear plate", boxed(k - Vec3::Z * 0.004, [0.170, 0.055, 0.002], 0.001), Finish::White, 0.3, "engine lid");
    b.rides("plate letters", letters("WD 1254", 0.062, 0.010, |x, z| (Vec3::new(-x, k.y + z, k.z - 0.0065), Vec3::NEG_Z)), Finish::Black, 0.0, "engine lid");
    let k = on_tail(0.0, 1.260, 0.0);
    b.rides("engine lid handle", turned(k, -Vec3::Z, &[[0.0, 0.026], [0.012, 0.022], [0.024, 0.012], [0.030, 0.0]], 32).with(&boxed(k - Vec3::Z * 0.030, [0.070, 0.010, 0.007], 0.006)), Finish::Chrome, 0.4, "engine lid");

    let pull = |x: f32| handrail(on_side(x, 1.130, 0.0), on_side(x - 0.16, 1.130, 0.0), Vec3::X * 0.045, 0.0085);
    b.rides("door handle ~", pull(1.740), Finish::Chrome, 0.5, "front door ~");
    let hinge = |z: f32| rod(on_side(0.888, z - 0.045, 0.010), on_side(0.888, z + 0.045, 0.010), 0.011);
    b.rides("door hinges ~", hinge(0.62).with(&hinge(1.05)).with(&hinge(1.40)), Finish::Chrome, 1.0, "side panel ~");
    // louvres where the engine breathes
    let mut fins = Mesh::default();
    for i in 0..8 {
        let z = 0.955 + 0.036 * i as f32;
        fins.add(&Mesh::grid(6, 40, |s, t| { let e = (1.0 - (t * 2.0 - 1.0).abs().powi(12)).max(0.0); on_side(7.420 + 0.480 * t, z + 0.026 * (1.0 - s), 0.001 + 0.013 * e * (s * PI * 0.62).sin()) }));
    }
    b.rides("cooling louvres ~", fins, Finish::Second, 1.0, "side panel ~");

    // big mirrors on bowed arms, long wipers hung from above
    b.stage = 9;
    let foot = on_nose(1.000, 1.560, 0.0);
    let m = c(0.420, 1.330, 1.660);
    b.rides("mirror ~", pipe(&[foot, foot + Vec3::new(0.10, 0.14, 0.04), m + Vec3::new(-0.04, 0.24, 0.02), m + Vec3::new(0.0, 0.14, 0.015)], 0.009).with(&boxed(m, [0.080, 0.150, 0.016], 0.015)), Finish::Chrome, 2.0, "front panel");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0165, [0.072, 0.142, 0.001], 0.0008), Finish::Mirror, 0.4, "front panel");
    let wipe = |y0: f32, y1: f32| {
        let (p, _) = front(y0, 1.475);
        let (k, o) = front(y1, 1.700);
        let blade: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; let (p, o) = front(y1 - 0.06 + 0.10 * t, 1.530 + 0.40 * t); p + o * 0.014 }).collect();
        turned(p, Vec3::Z, &[[-0.01, 0.018], [0.020, 0.016], [0.026, 0.0]], 24).with(&pipe(&[p + Vec3::Z * 0.016, p.lerp(k, 0.5) + Vec3::Z * 0.030, k + o * 0.022], 0.0048)).with(&Mesh::tube(&blade, 0.006, 8))
    };
    b.rides("wipers", wipe(0.75, 0.50).with(&wipe(-0.30, -0.52)), Finish::Steel, 1.6, "front panel");

    let bar = metal(2.3e8, 3.8e8, 0.6);
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    let shape = |z: f32| [[-0.040, z - 0.090], [-0.012, z - 0.088], [0.002, z - 0.070], [0.008, z - 0.040], [0.000, z - 0.018], [0.000, z + 0.002], [0.010, z + 0.028], [0.010, z + 0.058], [0.000, z + 0.080], [-0.020, z + 0.092], [-0.050, z + 0.095]];
    let nose = plan(&[[0.010, 0.0], [0.020, 0.30], [0.060, 0.62], [0.145, 0.90], [0.300, 1.105], [0.500, 1.200], [0.760, 1.232]]);
    b.sheet("front bumper", blade(&nose, &shape(0.440), 1.0).both().hem(0.003, 0.008, |_| true), Finish::Chrome, 2.2, 0.0, &bar);
    let tail = plan(&[[9.250, 0.0], [9.240, 0.30], [9.185, 0.60], [9.060, 0.88], [8.860, 1.075], [8.620, 1.170], [8.380, 1.212]]);
    b.sheet("rear bumper", blade(&tail, &shape(0.500), -1.0).flipped().both().hem(0.003, 0.008, |_| true), Finish::Chrome, 2.2, 0.0, &bar);
    let plate = c(0.004, 0.0, 0.440);
    b.rides("front plate", boxed(plate, [0.240, 0.055, 0.002], 0.001), Finish::White, 0.3, "front bumper");
    b.rides("front plate letters", letters("WD 1254", 0.066, 0.010, |x, z| (Vec3::new(x, plate.y + z, plate.z + 0.0025), Vec3::Z)), Finish::Black, 0.0, "front bumper");
}

fn shell(b: &mut Bench) {
    let (mild, hot, frame) = (mild(), hot(), frame());
    b.stage = 0;
    let rail = line(c, &[[0.420, 0.420, 0.560], [1.20, 0.420, 0.560], [1.55, 0.425, 0.640], [2.25, 0.430, 0.760], [2.95, 0.430, 0.680], [3.40, 0.430, 0.600], [5.40, 0.430, 0.600], [5.75, 0.430, 0.720], [6.43, 0.430, 0.850], [7.15, 0.430, 0.740], [7.60, 0.430, 0.620], [8.80, 0.430, 0.600]]);
    b.sheet("frame rail ~", beam(&rail, 0.036, 0.085), Finish::Under, 6.0, 0.0, &frame);
    for (i, (x, z)) in [(0.480f32, 0.560f32), (1.450, 0.610), (3.020, 0.660), (4.350, 0.600), (5.480, 0.625), (7.330, 0.680), (8.760, 0.600)].into_iter().enumerate() {
        b.sheet(&format!("crossmember {}", i + 1), beam(&[c(x, -0.42, z), c(x, 0.0, z), c(x, 0.42, z)], 0.036, 0.055), Finish::Under, 3.5, 0.0, &frame);
    }
    // outriggers carry the sides
    for (i, x) in [0.820f32, 1.560, 3.040, 4.350, 5.640, 7.330, 8.060].into_iter().enumerate() {
        let out = HULL.side(x - AXLE, 0.72).x - 0.060;
        b.sheet(&format!("outrigger {} ~", i + 1), beam(&[c(x, 0.460, 0.690), c(x, 0.80, 0.690), c(x, out, 0.690)], 0.022, 0.042), Finish::Under, 2.2, 0.0, &hot);
    }
    b.stage = 3;
    b.sheet("floor", Mesh::grid(230, 74, |s, t| {
        let x = 0.420 + 6.900 * s;
        let half = HULL.side(x - AXLE, 0.95).x - 0.050;
        let y = half * (2.0 * t - 1.0);
        // the aisle runs lower than the seats
        let aisle = ease(0.235, 0.215, y.abs()) * ease(1.45, 1.55, x) * 0.110;
        c(x, y, 0.985 - aisle - 0.200 * ease(1.70, 1.55, x))
    }), Finish::Under, 2.0, 0.0, &mild);
    b.sheet("engine deck", Mesh::grid(46, 60, |s, t| {
        let x = 7.300 + 1.560 * s;
        let half = HULL.side(x.min(8.75) - AXLE, 1.20).x - 0.060;
        c(x, half * (2.0 * t - 1.0), 0.985 + 0.330 * ease(0.0, 0.05, s))
    }), Finish::Under, 1.6, 0.0, &mild);
    for (n, x, rear) in [("front wheel tub ~", AXLE, false), ("rear wheel tub ~", REAR, true)] {
        let inner = if rear { 0.590 } else { 0.720 };
        b.sheet(n, Mesh::grid(60, 28, |s, t| {
            let (k, h) = ((s * PI).cos(), (s * PI).sin().max(0.0));
            let u = x - 0.640 * k.signum() * k.abs().powf(0.6);
            let z = 0.520 + 0.570 * h.powf(0.5);
            let out = HULL.side(u - AXLE, z).x - 0.012;
            if t < 0.6 { c(u, out + (inner - out) * t / 0.6, z) } else { c(u, inner, z - (z - 0.52) * (t - 0.6) / 0.4 * 0.8) }
        }), Finish::Under, 1.4, 0.0, &mild);
    }
    for (i, x) in POSTS.into_iter().enumerate() {
        b.sheet(&format!("hoop {}", i + 1), hoop(&HULL, x - AXLE, if i == 0 { 0.950 } else { 0.655 }, 0.040, [0.026, 0.019]), Finish::Second, 1.8, 0.0, &hot);
    }
    let along = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| on_side(p[0], p[1], -deep)).collect::<Vec<_>>();
    b.sheet("door post ~", Mesh::sweep(&along(&[[0.850, 0.560], [0.848, 0.80], [0.846, 1.10], [0.848, 1.40], [0.900, 1.70], [0.965, 2.040]], 0.050), &[[-0.026, -0.022], [0.026, -0.022], [0.026, 0.022], [-0.026, 0.022]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Second, 1.8, 0.0, &hot);
    let rail = |z: f32, a: f32, e: f32| { let k: Vec<[f32; 2]> = (0..=30).map(|i| [a + (e - a) * i as f32 / 30.0, z]).collect(); beam(&along(&k, 0.036), 0.013, 0.022) };
    b.sheet("waist rail ~", rail(1.452, 1.86, 7.96), Finish::Second, 1.6, 0.0, &hot);
    b.sheet("roof rail ~", rail(2.052, 0.965, 7.90), Finish::Second, 1.6, 0.0, &hot);
    b.sheet("sill ~", rail(0.655, 2.90, 5.80), Finish::Under, 2.0, 0.0, &hot);
    b.sheet("nose rail", belt(&girdle(&HULL, 0.850 - AXLE, 1.420, 0.045, false), [0.022, 0.030]), Finish::Under, 1.8, 0.0, &hot);
    b.sheet("lower nose rail", belt(&girdle(&HULL, 0.860 - AXLE, 0.660, 0.060, false), [0.022, 0.036]), Finish::Under, 2.0, 0.0, &hot);
    b.sheet("tail rail", belt(&girdle(&HULL, 7.960 - AXLE, 1.420, 0.045, true), [0.022, 0.030]), Finish::Under, 1.8, 0.0, &hot);
    let mid = |z: f32, tail: bool, deep: f32| if tail { on_tail(0.0, z, -deep) } else { on_nose(0.0, z, -deep) };
    b.sheet("screen post", Mesh::sweep(&[1.42f32, 1.60, 1.80, 2.00, 2.14].map(|z| mid(z, false, 0.030)), &[[-0.018, -0.014], [0.018, -0.014], [0.018, 0.014], [-0.018, 0.014]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Second, 1.8, 0.0, &hot);
    b.sheet("rear screen post", Mesh::sweep(&[1.44f32, 1.60, 1.80, 2.00, 2.18, 2.30].map(|z| mid(z, true, 0.030)), &[[-0.018, -0.014], [0.018, -0.014], [0.018, 0.014], [-0.018, 0.014]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Second, 1.8, 0.0, &hot);
    b.stage = 2;
    for (n, x, d) in [("front bumper bracket ~", 0.060f32, 0.40f32), ("rear bumper bracket ~", 9.175, -0.44)] {
        b.sheet(n, beam(&[c(x, 0.400, 0.450 + if d < 0.0 { 0.06 } else { 0.0 }), c(x + 0.5 * d, 0.415, 0.520), c(x + d, 0.425, 0.570)], 0.008, 0.036), Finish::Under, 6.0, 0.0, &hot);
    }
}

fn works(b: &mut Bench) {
    GANG.put(b);
    diesel_six(b, c(8.110, 0.0, 0.640), true, 0.84, 520.0, true);
    b.lump("gearbox", turned(c(7.600, 0.0, 0.640), Vec3::Z, &[[0.0, 0.0], [0.0, 0.180], [0.06, 0.150], [0.10, 0.125], [0.42, 0.115], [0.46, 0.070], [0.52, 0.060], [0.53, 0.0]], 36).with(&boxed(c(7.36, 0.0, 0.760), [0.080, 0.050, 0.130], 0.02)), Finish::Iron, 140.0, "engine");
    b.inner("prop shaft", rod(c(7.070, 0.0, 0.640), c(REAR + 0.36, 0.0, GANG.tyre.hub), 0.045), Finish::Black, 14.0, "rear axle");
    radiator(b, c(8.860, 0.0, 0.930), [0.400, 0.250], 42.0);
    b.stage = 2;
    b.rides("shift rods", rod(c(1.10, 0.05, 0.700), c(7.25, 0.05, 0.800), 0.013).with(&rod(c(1.10, -0.02, 0.700), c(7.25, -0.02, 0.800), 0.010)), Finish::Steel, 9.0, "crossmember 4");
    b.lump("fuel tank", boxed(c(3.300, 0.0, 0.640), [0.340, 0.170, 0.210], 0.05), Finish::Black, 130.0, "fuel tank");
    b.lump("batteries", boxed(c(7.62, 0.780, 0.690), [0.150, 0.120, 0.110], 0.008).with(&boxed(c(7.88, 0.780, 0.690), [0.150, 0.120, 0.110], 0.008)), Finish::Black, 82.0, "batteries");
    let mut tanks = Mesh::default();
    for (x, y) in [(4.72f32, 0.18f32), (4.72, -0.18)] {
        tanks.add(&Mesh::sweep(&(0..=24).map(|i| c(x + 0.72 * i as f32 / 24.0, y, 0.600)).collect::<Vec<_>>(), &ellipse(0.115, 0.115, 28), true, false, |_| Vec3::Y, bullet));
    }
    b.lump("air tanks", tanks, Finish::Black, 34.0, "air tanks");
    b.lump("silencer", Mesh::sweep(&(0..=20).map(|i| c(8.20 + 0.60 * i as f32 / 20.0, -0.700, 0.500)).collect::<Vec<_>>(), &ellipse(0.105, 0.080, 28), true, false, |_| Vec3::Y, bullet).with(&pipe(&[c(8.05, -0.26, 0.92), c(8.02, -0.45, 0.70), c(8.12, -0.68, 0.52), c(8.24, -0.70, 0.50)], 0.034)).with(&pipe(&[c(8.78, -0.70, 0.50), c(8.90, -0.70, 0.45), c(9.02, -0.70, 0.44)], 0.030)), Finish::Steel, 22.0, "silencer");
    b.lump("steering box", boxed(c(1.270, 0.480, 0.680), [0.060, 0.085, 0.085], 0.03).with(&rod(c(1.27, 0.540, 0.66), c(1.29, 0.550, 0.48), 0.018)), Finish::Iron, 22.0, "steering box");
    b.rides("drag link", rod(c(1.29, 0.560, 0.480), c(2.10, 0.620, 0.430), 0.015), Finish::Iron, 5.0, "steering box");
    // the spare lies in the nose
    b.lump("spare wheel", GANG.tyre.mesh().turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x, p.y.clamp(-0.12, 0.12), p.z)).moved(c(0.880, 0.0, 0.590)), Finish::Tyre, 85.0, "spare wheel");
}

/// Nine rows, the driver's place, and what hangs from the roof.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    let rows: Vec<(f32, f32)> = (0..7).map(|i| (2.330 + 0.760 * i as f32, 0.985)).collect();
    for (i, (x, z)) in rows.iter().enumerate() {
        let (soft, legs) = pew(c(*x, 0.690, *z), 0.440, 0.450, 0.430, 0.640, 0.14);
        b.lump(&format!("seat {} ~", i + 1), soft, Finish::Leather, 19.0, &format!("seat {} ~", i + 1));
        let wide = 0.420;
        let rail = |y: f32, h: f32| c(x + 0.400, y, z + h);
        b.lump(&format!("seat frame {} ~", i + 1), legs.with(&elbow(&[rail(0.690 - wide, 0.95), rail(0.690 - wide, 1.075), rail(0.690 + wide, 1.075), rail(0.690 + wide, 0.95)], 0.011, 0.06)), Finish::Chrome, 9.0, &format!("seat {} ~", i + 1));
    }
    let (soft, legs) = pew(c(7.880, 0.0, 1.320), 0.960, 0.450, 0.330, 0.560, 0.14);
    b.lump("last bench", soft, Finish::Leather, 38.0, "last bench");
    b.lump("last bench frame", legs, Finish::Chrome, 10.0, "last bench");
    b.rides("aisle mat", Mesh::grid(140, 24, |s, t| c(1.62 + 5.65 * s, 0.200 * (2.0 * t - 1.0), 0.884 + 0.0015 * (t * 60.0).sin())), Finish::Carpet, 9.0, "floor");
    b.rides("cab mat", tread_plate(0.95, 1.80, |a, w| c(0.56 + a, w - 0.90, 0.790)).keep(|p| 0.40 + 0.33 * (p.x.abs() / 1.0).powf(2.4) - r(p).x), Finish::Rubber, 8.0, "floor");
    // nets for hats over the windows
    let mut rack = Mesh::default();
    for y in [0.720f32, 0.800, 0.880, 0.955] {
        rack.add(&Mesh::tube(&(0..=40).map(|i| c(2.05 + 5.5 * i as f32 / 40.0, y, 2.035 + 0.06 * (0.955 - y))).collect::<Vec<_>>(), if y < 0.75 { 0.013 } else { 0.006 }, 10));
    }
    for i in 0..8 {
        let x = 2.05 + 0.785 * i as f32;
        rack.add(&pipe(&[c(x, 0.715, 2.055), c(x, 0.86, 2.030), c(x, 1.05, 2.045)], 0.007));
    }
    b.rides("hat rack ~", rack, Finish::Chrome, 9.0, "roof");
    b.rides("floor boards ~", Mesh::grid(100, 12, |s, t| c(1.72 + 5.55 * s, 0.232 + 0.880 * t, 0.990)), Finish::Carpet, 100.0, "floor");
    b.rides("wall lining ~", Mesh::grid(120, 16, |s, t| { let (x, z) = (1.900 + 6.0 * s, 1.000 + 0.440 * t); let w = (x - AXLE).abs().min((x - REAR).abs()); on_side(x, z, if w < 0.68 && z < 1.12 { -0.050 } else { -0.064 }) }).flipped(), Finish::Leather, 24.0, "side panel ~");
    b.rides("wall rail ~", bead(&(0..=100).map(|i| on_side(1.900 + 6.0 * i as f32 / 100.0, 1.300, -0.068)).collect::<Vec<_>>(), 0.006, 0.010, false), Finish::Chrome, 2.0, "side panel ~");
    // drawn curtains at each post
    for (i, x) in POSTS[1..5].iter().enumerate() {
        b.rides(&format!("curtain {} ~", i + 1), Mesh::grid(24, 40, |s, t| {
            let z = 1.98 - 0.52 * s;
            let w = 0.125 * (1.0 - 0.45 * (s * PI).sin());
            let k = 2.0 * t - 1.0;
            let p = on_side(x + w * k, z, -0.082);
            p + Vec3::X * 0.014 * (k * 22.0).sin()
        }), Finish::Lining, 0.5, "roof");
    }
    // the dash follows the round of the nose
    let bow = |y: f32| 0.330 + 0.330 * (y / 1.24).abs().powf(2.4);
    let prof = Curve::new(&[[0.000, 1.440], [0.120, 1.445], [0.230, 1.425], [0.262, 1.390], [0.255, 1.320], [0.225, 1.240], [0.205, 1.140], [0.180, 1.090]]);
    let pod = |y: f32| ease(0.42, 0.28, (y - 0.560).abs());
    b.sheet("dash", Mesh::grid(36, 110, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.960 * (2.0 * t - 1.0);
        c(bow(y) + x + 0.050 * pod(y) * ease(0.1, 0.23, x), y, z + 0.025 * pod(y) * ease(1.2, 1.4, z))
    }), Finish::Second, 1.2, 0.0, &mild);
    let on = |y: f32, z: f32, d: f32| c(bow(y) + 0.235 + 0.050 * pod(y) + 0.12 * (z - 1.32) + d, y, z);
    let (mut rims, mut dials, mut knobs) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.660f32, 1.330f32, 0.062f32), (0.490, 1.330, 0.062), (0.360, 1.340, 0.032), (0.780, 1.340, 0.032), (0.575, 1.395, 0.020)] {
        let k = on(y, z, 0.012);
        rims.add(&turned(k, -Vec3::Z, &[[-0.020, q + 0.005], [0.006, q + 0.004], [0.010, q], [0.007, q * 0.92]], 44)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0011));
        dials.add(&turned(k, -Vec3::Z, &[[0.003, q * 0.94], [0.003, 0.0]], 44));
    }
    for i in 0..9 {
        knobs.add(&turned(on(0.300 + 0.062 * i as f32, 1.235, 0.0), -Vec3::Z, &[[0.0, 0.007], [0.016, 0.007], [0.018, 0.013], [0.028, 0.012], [0.030, 0.0]], 20));
    }
    b.rides("dash rims", rims, Finish::Chrome, 0.8, "dash");
    b.rides("dials", dials, Finish::Dial, 1.6, "dash");
    b.rides("dash knobs", knobs, Finish::Lining, 0.4, "dash");
    b.rides("grab bar", handrail(on(-0.25, 1.345, 0.0), on(-0.80, 1.345, 0.0), -Vec3::Z * 0.055, 0.012), Finish::Chrome, 0.9, "dash");
    big_wheel(b, c(0.960, 0.570, 1.420), Vec3::new(0.0, 0.92, -0.39).normalize(), 0.262, c(0.640, 0.570, 0.860), c(1.260, 0.490, 0.700));
    b.rides("pedals", [0.720f32, 0.570, 0.420].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(0.560, *y, 0.900), [0.036, 0.045, 0.007], 0.005)).with(&rod(c(0.555, *y, 0.890), c(0.600, *y, 0.795), 0.009))), Finish::Rubber, 3.0, "floor");
    b.rides("gear lever", pipe(&[c(1.060, 0.250, 0.790), c(1.050, 0.250, 1.02), c(1.110, 0.270, 1.300)], 0.010).with(&turned(c(1.060, 0.250, 0.788), Vec3::Y, &[[0.0, 0.080], [0.04, 0.066], [0.10, 0.024], [0.11, 0.0]], 32)), Finish::Black, 3.0, "floor");
    b.rides("gear knob", turned(c(1.112, 0.270, 1.290), Vec3::Y, &(0..=12).map(|i| { let a = i as f32 / 12.0 * PI; [0.030 - 0.030 * a.cos(), 0.030 * a.sin()] }).collect::<Vec<_>>(), 28), Finish::Lining, 0.2, "floor");
    let (soft, legs) = pew(c(1.360, 0.570, 0.785), 0.250, 0.470, 0.500, 0.520, 0.14);
    b.lump("driver seat", soft, Finish::Leather, 14.0, "driver seat");
    b.lump("driver seat frame", legs.with(&boxed(c(1.36, 0.57, 0.93), [0.13, 0.14, 0.15], 0.02)), Finish::Black, 14.0, "driver seat");
    // a screen and a rail behind the driver, and one by the steps
    let bar = |s: f32| elbow(&[c(1.700, s * 0.300, 0.880), c(1.700, s * 0.300, 1.760), c(1.700, s * 1.080, 1.760)], 0.015, 0.09).with(&rod(c(1.700, s * 0.300, 1.430), c(1.700, s * 1.080, 1.430), 0.012));
    b.rides("cab rails", bar(1.0).with(&bar(-1.0)), Finish::Chrome, 9.0, "floor");
    b.rides("steps", tread_plate(0.34, 0.70, |a, w| c(1.20 + w - 0.20, -0.72 - a, 0.560)), Finish::Rubber, 4.0, "floor");
    b.rides("cabin mirror", boxed(c(0.880, 0.0, 2.180), [0.180, 0.055, 0.008], 0.007).with(&rod(c(0.878, 0.0, 2.19), c(0.90, 0.0, 2.33), 0.006)), Finish::Chrome, 0.9, "roof");
    let mut domes = Mesh::default();
    for i in 0..5 {
        let x = 2.1 + 1.15 * i as f32;
        domes.add(&lens(c(x, 0.0, crown(x, 0.0) - 0.084), Vec3::NEG_Y, [0.075, 0.105, 0.045]));
    }
    b.rides("ceiling lamps", domes, Finish::White, 2.0, "roof");
}

fn joints(b: &mut Bench) {
    for i in 1..=7 {
        b.weld(&format!("crossmember {i}"), "frame rail ~", 0.08, 0.045, 22.0);
        b.weld(&format!("outrigger {i} ~"), "frame rail ~", 0.14, 0.045, 16.0);
    }
    for (x, y, reach, kn) in [
        ("floor", "outrigger 3 ~", 0.30, 9.0), ("floor", "outrigger 4 ~", 0.30, 9.0), ("floor", "outrigger 5 ~", 0.30, 9.0), ("floor", "outrigger 2 ~", 0.30, 9.0), ("floor", "frame rail ~", 0.16, 9.0), ("floor", "outrigger 1 ~", 0.09, 9.0),
        ("floor", "side panel ~", 0.07, 7.0), ("floor", "engine deck", 0.05, 7.0), ("engine deck", "side panel ~", 0.09, 7.0), ("engine deck", "tail panel", 0.12, 7.0),
        ("front wheel tub ~", "side panel ~", 0.05, 7.0), ("rear wheel tub ~", "side panel ~", 0.05, 7.0), ("front wheel tub ~", "floor", 0.12, 7.0), ("rear wheel tub ~", "floor", 0.12, 7.0),
        ("hoop 1", "side panel ~", 0.07, 8.0), ("hoop 2", "side panel ~", 0.07, 8.0), ("hoop 3", "side panel ~", 0.07, 8.0), ("hoop 4", "side panel ~", 0.07, 8.0), ("hoop 5", "side panel ~", 0.07, 8.0), ("hoop 6", "side panel ~", 0.09, 8.0),
        ("hoop 1", "roof", 0.07, 6.0), ("hoop 2", "roof", 0.07, 6.0), ("hoop 3", "roof", 0.07, 6.0), ("hoop 4", "roof", 0.07, 6.0), ("hoop 5", "roof", 0.07, 6.0), ("hoop 6", "roof", 0.07, 6.0),
        ("hoop 1", "waist rail ~", 0.06, 9.0), ("hoop 2", "waist rail ~", 0.06, 9.0), ("hoop 3", "waist rail ~", 0.06, 9.0), ("hoop 4", "waist rail ~", 0.06, 9.0), ("hoop 5", "waist rail ~", 0.06, 9.0), ("hoop 6", "waist rail ~", 0.08, 9.0),
        ("hoop 1", "roof rail ~", 0.06, 9.0), ("hoop 3", "roof rail ~", 0.06, 9.0), ("hoop 5", "roof rail ~", 0.06, 9.0), ("hoop 2", "floor", 0.09, 9.0), ("hoop 3", "floor", 0.09, 9.0), ("hoop 1", "floor", 0.09, 9.0),
        ("hoop 2", "sill ~", 0.09, 10.0), ("hoop 3", "sill ~", 0.09, 10.0), ("sill ~", "outrigger 3 ~", 0.09, 12.0), ("sill ~", "outrigger 4 ~", 0.09, 12.0), ("sill ~", "outrigger 5 ~", 0.09, 12.0), ("sill ~", "side panel ~", 0.07, 7.0),
        ("door post ~", "side panel ~", 0.08, 8.0), ("door post ~", "outrigger 1 ~", 0.10, 12.0), ("door post ~", "roof rail ~", 0.08, 9.0), ("door post ~", "front panel", 0.11, 7.0),
        ("waist rail ~", "side panel ~", 0.05, 6.0), ("roof rail ~", "roof", 0.06, 6.0), ("roof", "side panel ~", 0.035, 7.0), ("roof", "front panel", 0.035, 7.0), ("roof", "tail panel", 0.035, 7.0),
        ("front panel", "side panel ~", 0.03, 8.0), ("tail panel", "side panel ~", 0.03, 8.0), ("nose rail", "front panel", 0.07, 7.0), ("nose rail", "door post ~", 0.22, 9.0), ("lower nose rail", "front panel", 0.09, 7.0), ("lower nose rail", "outrigger 1 ~", 0.30, 9.0),
        ("screen post", "nose rail", 0.08, 8.0), ("screen post", "front panel", 0.05, 6.0), ("screen post", "roof", 0.07, 6.0), ("rear screen post", "tail panel", 0.06, 6.0), ("rear screen post", "roof", 0.07, 6.0),
        ("tail rail", "tail panel", 0.07, 7.0), ("tail rail", "hoop 6", 0.09, 9.0), ("dash", "nose rail", 0.20, 5.0),
    ] {
        b.weld(x, y, reach, 0.06, kn);
    }
    b.weld("windscreen ~", "front panel", 0.035, 0.06, 1.8);
    b.weld("front door glass ~", "front door ~", 0.035, 0.06, 1.6);
    b.weld("rear window ~", "tail panel", 0.035, 0.06, 1.6);
    b.weld("tail corner glass ~", "tail panel", 0.035, 0.06, 1.6);
    for i in 1..=5 {
        b.weld(&format!("side glass {i} ~"), "side panel ~", 0.035, 0.06, 1.6);
        b.weld(&format!("roof glass {i} ~"), "roof", 0.035, 0.06, 1.6);
    }
    b.weld("roof glass 6 ~", "roof", 0.035, 0.06, 1.6);
    for z in [0.62, 1.05, 1.40] {
        b.bolt("front door ~", "door post ~", c(0.880, 1.12, z), 16.0);
    }
    b.bolt("front door ~", "hoop 1", c(1.800, 1.18, 1.130), 10.0);
    for i in 0..2 {
        let (n, x) = (format!("luggage flap {} ~", i + 1), 3.710 + 1.290 * i as f32);
        for d in [-0.45, 0.45] {
            b.bolt(&n, "side panel ~", c(x + d, 1.235, 1.092), 9.0);
            b.bolt(&n, "side panel ~", c(x + d, 1.215, 0.498), 5.0);
        }
    }
    b.bolt("engine lid", "tail panel", c(9.05, 0.40, 1.332), 9.0);
    b.bolt_once("engine lid", "tail panel", c(9.13, 0.0, 0.590), 6.0);
    for (n, bumper, x, z, far) in [("front bumper bracket ~", "front bumper", 0.040, 0.450, 0.440), ("rear bumper bracket ~", "rear bumper", 9.200, 0.510, 8.760)] {
        for d in [-0.02, 0.02] {
            b.bolt(n, bumper, c(x, 0.400, z + d), 20.0);
            b.bolt(n, "frame rail ~", c(far, 0.425, 0.570 + d), 28.0);
        }
    }
    GANG.hang(b, "frame rail ~");
    b.bolt("engine block", "frame rail ~", c(8.30, 0.300, 0.640), 130.0);
    b.bolt("gearbox", "crossmember 6", c(7.330, 0.080, 0.690), 110.0);
    b.bolt("radiator", "crossmember 7", c(8.820, 0.300, 0.660), 30.0);
    b.bolt("fuel tank", "frame rail ~", c(3.300, 0.390, 0.640), 70.0);
    b.bolt("air tanks", "crossmember 5", c(5.440, 0.180, 0.620), 12.0);
    b.bolt("air tanks", "floor", c(4.800, 0.180, 0.720), 9.0);
    b.bolt_once("batteries", "outrigger 6 left", c(7.45, 0.780, 0.690), 26.0);
    b.bolt_once("batteries", "outrigger 7 left", c(8.02, 0.780, 0.690), 26.0);
    b.bolt_once("silencer", "outrigger 7 right", c(8.15, -0.700, 0.600), 6.0);
    b.bolt_once("silencer", "tail panel", c(8.95, -0.700, 0.460), 4.0);
    b.bolt_once("steering box", "frame rail left", c(1.27, 0.440, 0.640), 24.0);
    b.bolt_once("steering box", "floor", c(1.27, 0.480, 0.765), 14.0);
    b.bolt("spare wheel", "frame rail ~", c(0.88, 0.400, 0.580), 45.0);
    for i in 0..7 {
        let x = 2.330 + 0.760 * i as f32;
        for (dx, y) in [(-0.18, 0.320), (0.198, 0.320), (-0.18, 1.060), (0.198, 1.060)] {
            b.bolt(&format!("seat frame {} ~", i + 1), "floor", c(x + dx, y, 0.985), 9.0);
        }
    }
    b.bolt("last bench frame", "engine deck", c(7.70, 0.890, 1.318), 9.0);
    b.bolt("last bench frame", "engine deck", c(8.08, 0.890, 1.318), 9.0);
    b.bolt_once("driver seat frame", "floor", c(1.25, 0.57, 0.785), 14.0);
    b.bolt_once("driver seat frame", "floor", c(1.47, 0.57, 0.785), 14.0);
    b.bolt_once("steering column", "floor", c(0.640, 0.570, 0.830), 24.0);
    b.bolt_once("steering column", "dash", c(0.800, 0.570, 1.140), 18.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    trim(&mut b);
    joints(&mut b);
    weigh(&mut b);
    b.done()
}
