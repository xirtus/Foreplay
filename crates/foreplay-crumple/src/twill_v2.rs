// SPDX-License-Identifier: MPL-2.0
//! Twill, second version: the same people carrier, measured. Five photographs of two vans were
//! solved together (cameras and points at once, scaled by the wheelbase), and body, lamps,
//! bumpers, glass and tape were read off them. The engine, its running gear and the pattern of the
//! armchairs are those of the first version.

use crate::fascia::{Board, Dial, pad_and_blades, stalks};
use crate::kit::{Bench, Car, Finish, Piece, Trim, blob, boxed, ellipse, laminated, metal, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::twill::{AXLE, REAR, REAR_TRACK, TRACK, TYRE, armchair, c, hot, mild, plastic, poly, post, r, square, works};
use crate::vehicle::Matter;
use crate::works::{Hull, bead, beam, bench_seat, glide, rim_of, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "twill-v2",
    trim: Trim { paint: [0.70, 0.71, 0.70], second: [0.100, 0.093, 0.083], metal: 0.25, seats: [0.215, 0.105, 0.052], carpet: [0.150, 0.105, 0.070] },
    make,
    ..crate::twill::CAR
};

/// How far the nose falls back toward the sides.
fn sweep(y: f32) -> f32 {
    0.105 * (y / 0.84).abs().powf(2.5)
}

/// Lamps, bonnet and screen: two leaning planes that meet at the wipers.
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.110], [0.50, 0.085], [0.68, 0.064], [0.86, 0.058], [0.890, 0.070], [1.00, 0.152], [1.10, 0.256], [1.178, 0.348], [1.40, 0.628], [1.615, 0.912], [1.68, 1.010], [1.74, 1.180], [1.85, 1.50]], z) + sweep(y)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 4.180], [0.50, 4.200], [0.66, 4.216], [0.92, 4.218], [1.03, 4.212], [1.10, 4.192], [1.158, 4.158], [1.40, 3.972], [1.629, 3.790], [1.72, 3.720], [1.85, 3.61]], z) - 0.034 * (y / 0.84).powi(2)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.770], [0.42, 0.798], [0.54, 0.819], [0.64, 0.829], [0.72, 0.832], [0.82, 0.830], [0.93, 0.817], [1.00, 0.798], [1.09, 0.766], [1.18, 0.734], [1.40, 0.660], [1.64, 0.578], [1.85, 0.505]], z) - 0.012 * ease(1.2, 0.35, x) - 0.012 * ease(3.0, 4.2, x)
}

fn crown(x: f32, y: f32) -> f32 {
    glide(&[[0.80, 1.688], [1.05, 1.714], [1.40, 1.733], [1.90, 1.742], [2.60, 1.744], [3.20, 1.737], [3.52, 1.728], [3.72, 1.712]], x) - 0.036 * (y.abs() / 0.56).powf(2.6)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    // where they lean, these are further from the skin than they are from true
    let (k, round) = if f > t { (1.0 - 0.34 * ease(0.86, 0.95, q.z), 0.070) } else { (1.0 - 0.21 * ease(1.05, 1.20, q.z), 0.085) };
    let walls = smooth_max(f.max(t) * k, (q.y - flank(q.x, q.z)) * (1.0 - 0.05 * ease(0.95, 1.1, q.z)), round);
    smooth_max(walls, q.z - crown(q.x, q.y), 0.055).max(0.28 - q.z)
}

const HULL: Hull = Hull { skin: body, nose: 0.056 - AXLE, tail: 4.218 - AXLE, wide: 0.834, low: 0.325, high: 1.80 };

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

/// How far out the inside of the wall is.
fn wall(x: f32, z: f32, deep: f32) -> f32 {
    HULL.side(x - AXLE, z).x - deep
}

/// A polygon with round corners that touches the lines it is given.
fn plate(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let n = v.len();
    let at = |i: usize| Vec2::from(v[i % n]);
    let turn = (0..n).map(|i| at(i).perp_dot(at(i + 1))).sum::<f32>().signum();
    let mut k = [[0.0f32; 2]; 24];
    for (i, k) in k.iter_mut().enumerate().take(n) {
        let (a, o, b) = (at(i + n - 1), at(i), at(i + 1));
        let (d, e) = ((o - a).normalize(), (b - o).normalize());
        let m = (d.perp() + e.perp()) * turn;
        *k = (o + m * (round / (1.0 + d.dot(e)).max(0.2))).into();
    }
    poly(q, &k[..n], round)
}

const GAP: f32 = 0.0026;

fn gutter(x: f32) -> f32 {
    glide(&[[0.95, 1.612], [1.10, 1.640], [1.60, 1.645], [2.60, 1.643], [3.30, 1.634], [3.80, 1.620]], x)
}

/// Glass and the black band round it.
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.35 || q.z < 1.0 { return 1.0; }
    plate(Vec2::new(q.y, q.z), &[[-0.716, 1.180], [0.0, 1.172], [0.716, 1.180], [0.552, 1.612], [0.0, 1.626], [-0.552, 1.612]], 0.030)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    plate(Vec2::new(q.x, q.z), &[[0.447, 0.400], [0.795, 0.400], [0.812, 0.540], [0.870, 0.648], [0.940, 0.688], [1.300, 0.697], [1.405, 0.655], [1.537, 0.734], [1.605, 0.818], [1.638, 0.950], [1.644, 1.084], [1.614, 1.186], [1.640, 1.618], [0.985, 1.590], [0.516, 1.165], [0.459, 1.054]], 0.024)
}

fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.0 { return 1.0; }
    plate(Vec2::new(q.x, q.z), &[[0.700, 1.194], [1.566, 1.200], [1.590, 1.578], [1.052, 1.566], [0.700, 1.270]], 0.016)
}

/// Two wide windows with round corners, the back one cut to follow the tail. On the right the
/// first (2) is shorter, for the handle of the sliding door.
fn window(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    let k = Vec2::new(q.x, q.z);
    if i != 1 { let from = [1.866, 0.0, 2.080][i]; plate(k, &[[from, 0.952], [2.852, 0.952], [2.852, 1.590], [from, 1.590]], 0.108) } else { plate(k, &[[2.984, 0.952], [3.940, 0.952], [3.945, 1.055], [3.690, 1.590], [2.984, 1.590]], 0.104) }
}

fn sliding(p: Vec3) -> f32 {
    let q = r(p);
    square(q.x, q.z, 1.758, 0.330, 2.902, 1.622, 0.030).max(0.45 - q.y)
}

fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || (q.x - AXLE).abs() > 0.8 { return 1.0; }
    plate(Vec2::new(q.x, q.z), &[[0.790, 0.1000], [0.797, 0.3336], [0.808, 0.4537], [0.820, 0.5112], [0.842, 0.5685], [0.866, 0.6085], [0.898, 0.6417], [0.927, 0.6583], [1.041, 0.6696], [1.204, 0.6724], [1.322, 0.6632], [1.360, 0.6448], [1.404, 0.6051], [1.440, 0.5559], [1.477, 0.4900], [1.501, 0.4270], [1.520, 0.3117], [1.530, 0.1000]], 0.030)
}

fn rear_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || (q.x - REAR).abs() > 0.8 { return 1.0; }
    plate(Vec2::new(q.x, q.z), &[[2.992, 0.1000], [2.999, 0.2825], [3.008, 0.3797], [3.019, 0.4303], [3.037, 0.4897], [3.058, 0.5403], [3.089, 0.5813], [3.121, 0.6007], [3.257, 0.6136], [3.455, 0.6164], [3.591, 0.6077], [3.623, 0.5903], [3.655, 0.5530], [3.677, 0.5070], [3.696, 0.4476], [3.706, 0.3924], [3.715, 0.2898], [3.722, 0.1000]], 0.030)
}

/// Below this the side is open: the sill, and the slant up to the back bumper.
fn hem_line(x: f32) -> f32 {
    glide(&[[0.40, 0.412], [0.80, 0.405], [1.45, 0.335], [2.60, 0.340], [3.72, 0.356], [3.92, 0.385], [3.990, 0.520], [4.10, 0.535], [4.40, 0.540]], x)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.8 { return 1.0; }
    plate(Vec2::new(q.y, q.z), &[[-0.776, 0.884], [0.776, 0.884], [0.706, 1.102], [0.0, 1.094], [-0.706, 1.102]], 0.016)
}

/// Where lamps and grille stand; they turn the corner as far as the front doors.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.7 { 1.0 } else { (0.704 - q.z).max(q.z - 0.872).max(q.x - 0.392) }
}

/// The back door: the whole back above the lamps, corners and all, and the part between them.
fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.5 { return 1.0; }
    let above = (glide(&[[1.00, 4.122], [1.09, 4.100], [1.18, 4.036], [1.40, 3.872], [1.60, 3.738], [1.75, 3.650]], q.z) - q.x).max(1.018 - q.z).max(q.z - gutter(q.x) + 0.004);
    let between = (q.y - 0.676 + 0.050 * ease(0.56, 0.48, q.z)).max(0.478 - q.z).max(q.z - 1.040).max(3.9 - q.x);
    above.min(between)
}

fn hatch_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.55 { return 1.0; }
    plate(Vec2::new(q.y, q.z), &[[-0.700, 1.168], [0.700, 1.168], [0.553, 1.606], [-0.553, 1.606]], 0.030)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { 1.0 } else { (0.690 - q.z).max(q.z - 1.012).max(4.119 - q.x).max(0.682 - q.y) }
}

/// Body line: the top of a leaning band that runs right round, lifted over the front wheel.
fn line(x: f32) -> f32 {
    glide(&[[0.30, 0.676], [0.80, 0.680], [0.86, 0.692], [0.94, 0.732], [1.01, 0.746], [1.29, 0.742], [1.36, 0.724], [1.45, 0.678], [1.52, 0.669], [2.50, 0.680], [4.30, 0.690]], x)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let round = ease(0.36, 0.42, q.x) * ease(0.40, 0.52, q.y.max(q.x - 3.55));
    // below the band the body stands out
    let step = 0.0125 * ease(line(q.x) + 0.003, line(q.x) - 0.034, q.z) * round;
    let lip = 0.005 * ease(0.026, 0.008, front_arch(p).min(rear_arch(p)).abs()) * ease(0.40, 0.44, q.z);
    // hatch: a bay for the plate, and a round shoulder over it
    let bay = -0.020 * ease(0.012, -0.016, if q.x < 3.9 { 1.0 } else { square(q.y, q.z, -0.335, 0.704, 0.335, 0.930, 0.02) });
    step + lip + bay
}

/// The tape: red first, then grey.
fn tape(m: &Mesh, red: bool) -> Mesh {
    let slant = |p: Vec3| { let q = r(p); q.x - 0.84 * (q.z - 0.690) };
    let side = m.keep(|p| { let q = r(p); (0.5 - q.y.max(q.x - 3.6)).max(q.x - 4.112) });
    // one line at a time, so that every corner comes out sharp
    let run = |a: f32, b: f32, lo: f32, hi: f32| side.keep(|p| a - slant(p)).keep(|p| slant(p) - b).keep(|p| lo - r(p).z).keep(|p| r(p).z - hi);
    let over = |p: Vec3| { let q = r(p); line(q.x) + 0.003 - q.z };
    // bottom edge from and to, and its top
    let slats: &[[f32; 3]] = if red { &[[0.556, 0.596, 0.836], [0.608, 0.632, 0.836], [0.648, 0.682, 0.838], [0.793, 0.858, 0.839], [0.944, 1.016, 0.839], [1.086, 1.158, 0.835], [1.322, 1.408, 0.833], [1.512, 1.608, 0.832], [1.700, 1.798, 0.832]] } else { &[[0.730, 0.788, 0.838], [0.888, 0.938, 0.865], [1.028, 1.080, 0.838], [1.226, 1.300, 0.834], [1.418, 1.494, 0.834], [1.616, 1.680, 0.833]] };
    let mut all = Mesh::default();
    for s in slats {
        all.add(&run(s[0], s[1], 0.500, s[2]).keep(over));
    }
    if red {
        all.add(&run(0.962, 9.0, 0.874, 0.918));
    } else {
        all.add(&run(1.070, 9.0, 0.931, 0.942)).add(&run(0.870, 9.0, 0.853, 0.864)).add(&run(1.862, 9.0, 0.500, 0.841).keep(over));
        // all of the body under the band
        all.add(&side.keep(|p| { let q = r(p); q.z - line(q.x) + 0.034 }));
    }
    all
}

/// Painted skin, tape and glass.
fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = HULL.half(0.011, press).drop(|p| p.y - hem_line(r(p).x));
    let (top, walls) = skin.cut(|p| gutter(r(p).x) - p.y);
    let taped = |b: &mut Bench, n: &str, m: &Mesh, on: &str| {
        for (what, red, f) in [("red tape", true, Finish::Tape), ("grey tape", false, Finish::Second)] {
            b.rides(&format!("{n} {what}"), tape(m, red).offset(0.0012), f, 0.1, on);
        }
    };
    b.stage = 4;
    b.sheet("roof", fold(top.clone(), 0.002, 0.012).both(), Finish::Paint, 0.8, 24.0, &mild);
    b.rides("headlining", top.offset(-0.034).keep(|p| 1.02 - r(p).x).both(), Finish::Lining, 4.0, "roof");
    // the edge of the roof stands out over the sides and ends short of the back door
    let drip: Vec<Vec3> = (0..=130).map(|i| { let x = 0.975 + 2.760 * i as f32 / 130.0; on_side(x, gutter(x) + 0.004, 0.002) }).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.006, -0.006], [0.009, -0.006], [0.011, 0.001], [0.006, 0.007], [-0.006, 0.013]].map(Vec2::from), true, false, |_| Vec3::X, |t| (30.0 * t.min(1.0 - t)).clamp(0.15, 1.0)), Finish::Paint, 0.8, "roof");

    b.stage = 7;
    let split = |p: Vec3| { let q = r(p); q.x - glide(&[[0.40, 0.4445], [0.93, 0.4475], [1.054, 0.4565], [1.165, 0.5135], [1.590, 0.9825], [1.75, 1.160]], q.z) };
    let front = walls.keep(|p| split(p) + GAP).drop(screen).drop(face).drop(|p| hood(p) - GAP);
    b.sheet("front panel", fold(front.keep(|p| 0.77 - p.y), 0.002, 0.012).both(), Finish::Paint, 0.9, 9.5, &mild);
    b.sheet("lower front panel", fold(front.keep(|p| p.y - 0.77), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.5, &mild);
    taped(b, "lower front panel ~", &front.keep(|p| p.y - 0.77), "lower front panel");
    b.stage = 9;
    let lid = walls.keep(|p| hood(p) + GAP);
    b.sheet("hood", fold(lid.clone(), 0.002, 0.012).both(), Finish::Paint, 0.8, 5.0, &mild);
    b.sheet("hood frame", lid.offset(-0.016).keep(|p| (-(hood(p) + 0.055)).max(hood(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, 2.6, &mild);

    let glaze = |b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, of: &Matter, a: f32| {
        let rim = rim_of(&m, 260);
        b.sheet(n, m.offset(-0.004), if mm > 5.5 { Finish::Glass } else { Finish::Pane }, mm, kg, of);
        b.rides(&format!("{n} seal"), bead(&rim, a, 0.0075, true), Finish::Rubber, 0.4, on);
    };
    glaze(b, "windscreen", walls.keep(screen).both(), "front panel", 6.0, 13.0, &laminated(), 0.013);

    b.stage = 6;
    let behind = walls.keep(|p| GAP - split(p));
    let leaf = behind.keep(|p| door(p) + GAP).drop(door_window);
    b.sheet("front door ~", fold(leaf.clone(), 0.002, 0.020), Finish::Paint, 0.8, 17.0, &mild);
    taped(b, "front door ~", &leaf, "front door ~");
    glaze(b, "front door glass ~", walls.keep(door_window), "front door ~", 4.0, 3.6, &toughened(), 0.0075);
    // the rest of the side; on the right a door is cut from it
    b.stage = 4;
    let long = behind.drop(|p| door(p) - GAP).drop(front_arch).drop(rear_arch).drop(|p| hatch(p) - GAP).drop(tail_lamp).drop(|p| window(1, p));
    let long = long.keep(|p| r(p).x - 4.05).keep(|p| 0.45 - r(p).y);
    let left = long.clone().drop(|p| window(0, p));
    b.sheet("side panel left", fold(left.clone(), 0.002, 0.014), Finish::Paint, 0.8, 32.0, &mild);
    taped(b, "side panel left", &left, "side panel left");
    let rest = long.drop(|p| sliding(p) - GAP).mirrored();
    b.sheet("side panel right", fold(rest.clone(), 0.002, 0.014), Finish::Paint, 0.8, 17.0, &mild);
    taped(b, "side panel right", &rest, "side panel right");
    b.stage = 6;
    let slide = long.keep(|p| sliding(p) + GAP).drop(|p| window(2, p)).mirrored();
    b.sheet("sliding door", fold(slide.clone(), 0.002, 0.018), Finish::Paint, 0.8, 20.0, &mild);
    taped(b, "sliding door", &slide, "sliding door");
    for (i, stay, n, on) in [(0, 2.360f32, "side glass 1 left", "side panel left"), (1, 3.478, "side glass 2 left", "side panel left"), (2, 2.470, "side glass 1 right", "sliding door"), (1, 3.478, "side glass 2 right", "side panel right")] {
        let flip = |m: Mesh| if n.ends_with("left") { m } else { m.mirrored() };
        let pane = walls.keep(|p| window(i, p));
        // tinted above; below, two halves that slide
        let frame = pane.keep(|p| -(window(i, p) + 0.024)).with(&pane.keep(|p| (p.y - 1.184).abs() - 0.0105)).offset(0.004);
        let post = pane.keep(|p| ((r(p).x - stay).abs() - 0.0085).max(p.y - 1.176).max(window(i, p) + 0.014)).offset(0.003);
        glaze(b, n, flip(pane), on, 4.0, 5.2, &toughened(), 0.013);
        b.rides(&format!("{n} frame"), flip(frame), Finish::Black, 0.7, on);
        b.rides(&format!("{n} divider"), flip(post), Finish::Steel, 0.1, on);
    }

    // tail: posts with the lamps let in, a sill, and the hatch
    b.stage = 5;
    let end = walls.keep(|p| 4.05 - r(p).x).drop(|p| hatch(p) - GAP).with(&walls.keep(|p| (r(p).x - 4.05).max(3.55 - r(p).x).max(r(p).y - 0.45)).drop(|p| hatch(p) - GAP));
    let end = end.drop(tail_lamp).drop(rear_arch);
    b.sheet("tail panel", fold(end.clone(), 0.002, 0.012).both(), Finish::Paint, 0.9, 9.0, &mild);
    taped(b, "tail panel ~", &end, "tail panel");
    b.stage = 9;
    let gate = walls.keep(|p| hatch(p) + GAP).drop(hatch_window);
    b.sheet("tailgate", fold(gate.clone(), 0.002, 0.020).both(), Finish::Paint, 0.8, 15.0, &mild);
    taped(b, "tailgate", &gate, "tailgate");
    glaze(b, "rear window", walls.keep(hatch_window).both(), "tailgate", 4.0, 8.5, &toughened(), 0.018);
    let lens = walls.keep(|p| tail_lamp(p) + 0.0015);
    let band = |lo: f32, hi: f32| lens.keep(|p| (lo - p.y).max(p.y - hi)).drop(|p| -(tail_lamp(p) + 0.007));
    b.stage = 8;
    b.sheet("tail lamp ~", lens.clone().offset(0.002).hem(0.002, 0.018, |_| true), Finish::Red, 2.5, 1.0, &plastic());
    b.rides("tail turn signal ~", band(0.840, 0.912).offset(0.0035), Finish::Amber, 0.1, "tail lamp ~");
    b.rides("tail lamp rim ~", bead(&rim_of(&lens, 200).into_iter().map(|p| p + HULL.out(p) * 0.002).collect::<Vec<_>>(), 0.0045, 0.0045, true), Finish::Black, 0.1, "tail lamp ~");
    b.rides("reversing lamp ~", band(0.792, 0.836).offset(0.0035), Finish::White, 0.1, "tail lamp ~");
    ends(b, &walls);
}

/// The front bumper's skin: a lip under the lamps, a groove for slats and turn lamps that dies out
/// round the corner, a round lower lip, and a skirt set back under it.
fn bumper(plan: &Curve<2>, h: [f32; 2], off: f32, n: usize) -> Mesh {
    let prof = Curve::new(&[[-0.190, 0.694], [-0.140, 0.692], [-0.060, 0.662], [-0.034, 0.648], [-0.027, 0.636], [-0.029, 0.622], [-0.036, 0.614], [-0.080, 0.611], [-0.084, 0.606], [-0.084, 0.538], [-0.078, 0.533], [-0.012, 0.531], [-0.002, 0.524], [0.0, 0.508], [-0.001, 0.486], [-0.012, 0.460], [-0.036, 0.438], [-0.060, 0.430], [-0.068, 0.424], [-0.074, 0.392], [-0.082, 0.366], [-0.096, 0.352]]);
    let rows: Vec<[f32; 2]> = (0..n).map(|i| prof.at(prof.len() * i as f32 / (n - 1) as f32)).filter(|p| (h[0]..=h[1]).contains(&p[1])).collect();
    let m = rows.len();
    Mesh::grid(m - 1, 110, |s, t| {
        let [o, z] = rows[((s * (m - 1) as f32).round() as usize).min(m - 1)];
        let l = plan.len() * t;
        let ([x, y], [x0, y0], [x1, y1]) = (plan.at(l), plan.at((l - 0.004).max(0.0)), plan.at((l + 0.004).min(plan.len())));
        let d = Vec2::new((x1 - x0) * ease(0.0, 0.03, y), y1 - y0).normalize_or_zero();
        // along the sides the groove is only a line
        let deep = ease(0.235, 0.120, x);
        let full = if (0.529..0.640).contains(&z) { o.max(-0.034) } else { o };
        let o = full + (o - full) * deep + off;
        c(x - d.y * o, y + d.x * o, z)
    })
}

/// Where the turn lamp begins and ends along the front bumper.
const LAMP: [f32; 2] = [0.478, 0.960];

/// Lamps and grille, the big black bumpers, mirrors, wipers and handles.
fn ends(b: &mut Bench, walls: &Mesh) {
    let plastic = plastic();
    b.stage = 8;
    let strip = walls.keep(|p| face(p) + 0.001);
    // grille: a plain bar between ribbed wings
    let mid = strip.keep(|p| r(p).y - 0.302);
    b.sheet("grille", mid.offset(-0.004).hem(0.003, 0.020, |p| p.x.abs() > 1e-4).both(), Finish::Black, 2.5, 1.6, &plastic);
    let mut ribs = Mesh::default();
    for i in 0..10 {
        let z = 0.727 + 0.0142 * i as f32;
        ribs.add(&bead(&(0..=8).map(|k| on_nose(0.309 + 0.0092 * k as f32, z, -0.006)).collect::<Vec<_>>(), 0.006, 0.0030, false));
    }
    b.rides("grille ribs ~", ribs, Finish::Black, 0.3, "grille");
    b.rides("grille back ~", strip.keep(|p| (0.300 - r(p).y).max(r(p).y - 0.388)).offset(-0.022), Finish::Black, 0.3, "grille");
    // two square lamps a side in a black surround, and a clear lamp round the corner
    let pair = strip.keep(|p| 0.386 - r(p).y);
    let cell = |p: Vec3, k: usize| { let q = r(p); [square(q.y, q.z, 0.398, 0.744, 0.562, 0.850, 0.010), square(q.y, q.z, 0.584, 0.744, 0.744, 0.850, 0.010), (q.z - 0.851).max(0.716 - q.z).max(q.x - 0.386).max(0.004 - (q.y - 0.776).max(1.4 * (q.x - 0.200)))][k] };
    b.sheet("lamp frame ~", pair.drop(|p| cell(p, 0).min(cell(p, 1)).min(cell(p, 2))).hem(0.002, 0.014, |_| true), Finish::Black, 2.0, 0.8, &plastic);
    for (k, n) in ["inner", "outer"].into_iter().enumerate() {
        let m = pair.keep(|p| cell(p, k));
        let flute = |p: Vec3| Vec3::Z * (0.0010 * ((p.x * 300.0).sin() * 0.5 + 0.5));
        b.rides(&format!("{n} headlamp ~"), m.clone().map(|p| p + flute(p)), Finish::LampGlass, 0.6, "lamp frame ~");
        b.rides(&format!("{n} lamp rim ~"), bead(&rim_of(&m, 120).into_iter().map(|p| p + HULL.out(p) * 0.001).collect::<Vec<_>>(), 0.0032, 0.0032, true), Finish::Steel, 0.1, "lamp frame ~");
        let y = if k == 0 { 0.480 } else { 0.664 };
        let mid = on_nose(y, 0.797, -0.03);
        b.rides(&format!("{n} lamp reflector ~"), m.map(|p| { let d = (1.0 - ((p - mid) * Vec3::new(1.0 / 0.082, 1.0 / 0.056, 0.0)).length()).clamp(0.0, 1.0); p - Vec3::Z * (0.012 + 0.045 * d.sqrt()) }), Finish::Mirror, 0.3, "lamp frame ~");
        b.rides(&format!("{n} lamp bulb ~"), blob(Vec3::new(0.009, 0.009, 0.012)).moved(mid + Vec3::Z * 0.008), Finish::Chrome, 0.05, "lamp frame ~");
    }
    let side = pair.keep(|p| cell(p, 2));
    b.rides("corner lamp ~", side.clone().map(|p| p + HULL.out(p) * (0.002 + 0.0010 * ((p.y * 520.0).sin() * 0.5 + 0.5))), Finish::LampGlass, 0.3, "lamp frame ~");
    b.rides("corner lamp reflector ~", side.clone().offset(-0.014), Finish::Silver, 0.1, "lamp frame ~");
    b.rides("corner lamp rim ~", bead(&rim_of(&side, 160).into_iter().map(|p| p + HULL.out(p) * 0.002).collect::<Vec<_>>(), 0.0045, 0.0045, true), Finish::Steel, 0.1, "lamp frame ~");

    let plan = Curve::new(&[[-0.138, 0.0], [-0.134, 0.20], [-0.120, 0.42], [-0.096, 0.60], [-0.062, 0.735], [-0.012, 0.826], [0.065, 0.862], [0.180, 0.868], [0.352, 0.868]]);
    b.sheet("front bumper cover", bumper(&plan, [0.0, 1.0], 0.0, 72).both().hem(0.002, 0.006, |p| p.x.abs() > 1e-4), Finish::Black, 3.0, 8.5, &plastic);
    // slats across the opening, and the lamps that close its ends
    let across = |lo: f32, hi: f32, out: f32| Mesh::sweep(&(0..=50).map(|i| { let y = 0.470 * (i as f32 / 25.0 - 1.0); c(-0.138 + 0.10 * (y.abs() / 0.70).powf(2.6), y, 0.5 * (lo + hi)) }).collect::<Vec<_>>(), &[[-0.5 * (hi - lo), 0.070], [0.5 * (hi - lo), 0.070], [0.5 * (hi - lo), out], [-0.5 * (hi - lo), out]].map(|p| Vec2::new(-p[1], p[0])), true, false, |_| Vec3::Y, |_| 1.0);
    b.rides("bumper slats", across(0.585, 0.592, 0.040).with(&across(0.561, 0.568, 0.030)).with(&across(0.538, 0.545, 0.024)), Finish::Black, 0.4, "front bumper cover");
    // a pillow of amber that follows the bumper round its corner
    let lamp = Mesh::grid(26, 90, |s, t| {
        let (q, w) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let l = LAMP[0] + (LAMP[1] - LAMP[0]) * t;
        let ([x, y], [x0, y0], [x1, y1]) = (plan.at(l), plan.at(l - 0.01), plan.at(l + 0.01));
        let d = Vec2::new(x1 - x0, y1 - y0).normalize_or_zero();
        let o = -0.090 + 0.058 * (1.0 - q.powi(8)).max(0.0).powf(0.25) * (1.0 - w.powi(40)).max(0.0).powf(0.25);
        c(x - d.y * o, y + d.x * o, 0.573 + 0.0355 * q)
    });
    b.rides("turn signal ~", lamp, Finish::Amber, 0.3, "front bumper cover");
    b.rides("front plate", boxed(c(-0.140, 0.0, 0.455), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.2, "front bumper cover");
    b.rides("chin skirt ~", Mesh::grid(20, 6, |s, t| c(0.345 + 0.450 * s, 0.832 - 0.02 * t, 0.408 - 0.048 * t)), Finish::Black, 0.4, "lower front panel");
    let bar = metal(2.6e8, 4.2e8, 0.5);
    b.sheet("front bumper bar", beam(&[c(0.075, -0.700, 0.500), c(-0.010, -0.35, 0.500), c(-0.030, 0.0, 0.500), c(-0.010, 0.35, 0.500), c(0.075, 0.700, 0.500)], 0.024, 0.040), Finish::Under, 2.0, 8.5, &bar);

    // the back bumper: a step across the middle, higher blocks at its ends
    let plan = Curve::new(&[[4.300, 0.0], [4.298, 0.40], [4.290, 0.66], [4.268, 0.780], [4.210, 0.832], [4.110, 0.842], [3.930, 0.842]]);
    let prof = Curve::new(&[[-0.120, 0.548], [-0.030, 0.548], [-0.008, 0.542], [0.0, 0.526], [0.0, 0.480], [-0.003, 0.436], [-0.012, 0.408], [-0.036, 0.394], [-0.090, 0.390]]);
    b.sheet("rear bumper cover", Mesh::grid(40, 110, |s, t| {
        let [o, z] = prof.at(prof.len() * s);
        let l = plan.len() * t;
        let ([x, y], [x0, y0], [x1, y1]) = (plan.at(l), plan.at((l - 0.004).max(0.0)), plan.at((l + 0.004).min(plan.len())));
        let d = Vec2::new((x1 - x0) * ease(0.0, 0.03, y), y1 - y0).normalize_or_zero();
        let up = 0.034 * ease(0.600, 0.626, y) * ease(0.500, 0.530, z);
        // its front end is cut on a slant
        let lean = 0.075 * ease(4.05, 3.93, x) * ((0.548 - z) / 0.155 - 0.0);
        c(x + d.y * o - lean + 0.075 * ease(4.05, 3.93, x), y - d.x * o, z + up)
    }).flipped().both().hem(0.002, 0.006, |p| p.x.abs() > 1e-4), Finish::Black, 3.0, 6.5, &plastic);
    b.sheet("rear bumper bar", beam(&[c(4.225, -0.66, 0.460), c(4.240, 0.0, 0.460), c(4.225, 0.66, 0.460)], 0.026, 0.044), Finish::Under, 2.0, 7.5, &bar);
    b.stage = 9;
    b.rides("tailgate bar", Mesh::sweep(&(0..=40).map(|i| { let y = 0.348 * (i as f32 / 20.0 - 1.0); let p = on_tail(y.abs(), 0.931, 0.004); Vec3::new(y, 0.930, p.z) }).collect::<Vec<_>>(), &[[-0.026, -0.010], [0.022, -0.010], [0.026, 0.008], [0.018, 0.024], [-0.016, 0.030], [-0.026, 0.022]].map(Vec2::from), true, false, |_| Vec3::NEG_Z, |t| (40.0 * t.min(1.0 - t)).clamp(0.55, 1.0)), Finish::Black, 0.7, "tailgate");
    b.rides("tailgate lock", turned(on_tail(0.265, 0.930, 0.034) * Vec3::new(-1.0, 1.0, 1.0), -Vec3::Z, &[[0.0, 0.011], [0.004, 0.010], [0.005, 0.0]], 24), Finish::Chrome, 0.1, "tailgate");
    b.rides("rear plate", boxed(on_tail(0.0, 0.826, 0.0) + Vec3::Z * 0.012, [0.152, 0.076, 0.001], 0.001), Finish::White, 0.2, "tailgate");

    // a bright flap in a bright frame, the lock under it
    let pull = |x: f32, z: f32, half: [f32; 2]| {
        let m = on_side(x, z, 0.0);
        let q = Quat::from_rotation_arc(Vec3::X, HULL.out(m));
        let frame = boxed(Vec3::ZERO, [0.0060, half[1], half[0]], 0.005).turned(q).moved(m);
        let flap = if half[0] > half[1] { boxed(Vec3::new(0.007, 0.003, 0.0), [0.0040, 0.0100, half[0] - 0.012], 0.0035) } else { boxed(Vec3::new(0.007, 0.0, 0.008), [0.0050, half[1] - 0.016, 0.012], 0.0045) };
        (frame, flap.turned(q).moved(m))
    };
    let lock = |x: f32, z: f32| { let m = on_side(x, z, 0.0); turned(m, HULL.out(m), &[[-0.002, 0.012], [0.003, 0.0115], [0.004, 0.008], [0.002, 0.007], [0.002, 0.0]], 28) };
    let (base, flap) = pull(1.460, 1.089, [0.086, 0.021]);
    b.rides("door handle ~", flap.with(&lock(1.500, 0.997)), Finish::Chrome, 0.3, "front door ~");
    b.rides("door handle cup ~", base, Finish::Steel, 0.2, "front door ~");
    let (base, flap) = pull(1.950, 1.000, [0.038, 0.076]);
    b.rides("sliding door handle", flap.with(&lock(2.020, 0.945)).mirrored(), Finish::Black, 0.5, "sliding door");
    b.rides("sliding door handle cup", base.mirrored(), Finish::Chrome, 0.2, "sliding door");
    // the rail its middle roller runs in, bright with a dark groove
    let rail = |z: f32, a: f32, t: f32, o: f32| bead(&(0..=40).map(|i| on_side(2.915 + 0.915 * i as f32 / 40.0, z, o)).collect::<Vec<_>>(), a, t, false).mirrored();
    b.rides("sliding door rail", rail(0.922, 0.007, 0.009, 0.002).with(&rail(0.886, 0.007, 0.009, 0.002)), Finish::Steel, 0.8, "side panel right");
    b.rides("sliding door rail groove", rail(0.904, 0.003, 0.012, 0.001), Finish::Black, 0.3, "side panel right");
    let flap = Mesh::grid(20, 12, |s, t| on_side(1.678 + 0.062 * t - 0.010 * s, 0.705 + 0.165 * s, 0.0022)).hem(0.0015, 0.003, |_| true).mirrored();
    for (what, red, f) in [("red tape", true, Finish::Tape), ("grey tape", false, Finish::Second)] {
        b.rides(&format!("fuel flap {what}"), tape(&flap, red).offset(0.0012), f, 0.05, "side panel right");
    }
    b.rides("fuel flap", flap, Finish::Paint, 0.3, "side panel right");
    let m = c(0.735, 0.900, 1.265);
    let head = Mesh::grid(26, 40, |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        let e = (x.abs().powi(5) + y.abs().powi(5)).powf(-0.2);
        let k = (1.0 - (1.0 - s).powi(3)).sqrt();
        m + Vec3::new(0.094 * x * e * k, 0.069 * y * e * k, 0.105 * (1.0 - s).sqrt())
    });
    b.rides("door mirror ~", head.with(&Mesh::sweep(&path(&[c(0.665, 0.705, 1.225), c(0.675, 0.775, 1.225), c(0.690, 0.840, 1.232)], 0.01), &ellipse(0.055, 0.024, 16), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Black, 1.2, "front door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0005, [0.085, 0.060, 0.001], 0.0008), Finish::Mirror, 0.2, "front door ~");
    let mut w = Mesh::default();
    for (s, t0) in [(0.605f32, 0.02f32), (-0.030, 0.0)] {
        let on = |y: f32, z: f32, o: f32| { let p = on_nose(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
        let (a, k) = (on(s, 1.150, 0.012), on(s - 0.330, 1.262, 0.026));
        w.add(&turned(a - Vec3::Y * 0.012, Vec3::new(0.0, 0.8, 0.6), &[[0.0, 0.016], [0.026, 0.014], [0.034, 0.0]], 20)).add(&Mesh::tube(&path(&[a + Vec3::Y * 0.010, a.lerp(k, 0.5) + Vec3::Y * 0.012, k], 0.01), 0.0055, 8));
        w.add(&Mesh::tube(&(0..=16).map(|i| { let t = i as f32 / 16.0; on(s - 0.085 - 0.470 * t, 1.214 + t0 + 0.072 * t, 0.013) }).collect::<Vec<_>>(), 0.0058, 6));
    }
    for y in [-0.245f32, 0.285] {
        let p = on_nose(y.abs(), 1.138, 0.004);
        w.add(&boxed(Vec3::new(y, p.y, p.z), [0.009, 0.008, 0.012], 0.005));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "front panel");
    let foot = on_side(0.905, 1.540, 0.004);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.190, -0.560), 0.0018).with(&blob(Vec3::splat(0.008)).moved(foot)), Finish::Steel, 0.1, "front panel");
    for (n, x, z, y) in [("front mud flap ~", 1.510f32, 0.300f32, 0.715f32), ("rear mud flap ~", 3.745, 0.300, 0.690)] {
        b.rides(n, Mesh::grid(10, 10, |s, t| c(x + 0.04 * s, y + 0.090 * (t * 2.0 - 1.0), z + 0.110 - 0.210 * s)).thick(0.004), Finish::Rubber, 0.4, "side panel ~");
    }
}

/// Rails, floors, and the hoops that hold up the roof.
fn shell(b: &mut Bench) {
    let (mild, hot) = (mild(), hot());
    b.stage = 0;
    b.sheet("frame rail ~", beam(&[c(0.200, 0.410, 0.500), c(0.60, 0.410, 0.500), c(1.12, 0.410, 0.490), c(1.60, 0.430, 0.445), c(2.70, 0.450, 0.440), c(3.05, 0.450, 0.500), c(3.36, 0.450, 0.565), c(3.70, 0.450, 0.530), c(4.160, 0.450, 0.490)], 0.034, 0.046), Finish::Under, 1.9, 28.0, &hot);
    for (n, x, z, kg) in [("nose crossmember", 0.260f32, 0.500f32, 5.0f32), ("front suspension crossmember", 1.120, 0.400, 13.0), ("gearbox crossmember", 2.000, 0.420, 5.5), ("middle crossmember", 2.560, 0.450, 5.0), ("axle crossmember", 3.020, 0.520, 5.0), ("tail crossmember", 4.130, 0.490, 5.5)] {
        let wide = if (1.9..2.7).contains(&x) { 0.770 } else { 0.430 };
        let dip = if x > 1.0 && x < 1.3 { 0.115 } else { 0.0 };
        b.sheet(n, beam(&[c(x, -wide, z), c(x, -0.24, z - dip), c(x, 0.0, z - dip), c(x, 0.24, z - dip), c(x, wide, z)], 0.034, 0.034), Finish::Under, if dip > 0.0 { 3.0 } else { 1.7 }, kg, &hot);
    }
    b.sheet("rocker ~", beam(&[c(1.545, 0.775, 0.420), c(2.2, 0.780, 0.420), c(2.985, 0.775, 0.420)], 0.030, 0.055), Finish::Under, 1.4, 9.5, &hot);
    b.sheet("front bumper arm ~", beam(&[c(0.000, 0.410, 0.500), c(0.290, 0.410, 0.502)], 0.026, 0.036), Finish::Under, 1.8, 1.4, &hot);
    b.sheet("rear bumper arm ~", beam(&[c(4.120, 0.450, 0.485), c(4.265, 0.450, 0.460)], 0.024, 0.032), Finish::Under, 1.8, 1.2, &hot);
    b.stage = 3;
    b.sheet("cab floor", Mesh::grid(40, 70, |s, t| {
        let y = -0.770 + 1.540 * t;
        let from = 0.125 + sweep(y) + 0.03 * ease(0.6, 0.77, y.abs());
        let x = from + (0.815 - from) * s;
        c(x, y, 0.552 + 0.120 * ease(from + 0.13, from, x) + 0.004 * ((x * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.3, 0.4, s))
    }), Finish::Under, 0.9, 9.0, &mild);
    b.sheet("front bulkhead", Mesh::grid(26, 66, |s, t| {
        let (y, z) = (-0.740 + 1.480 * t, 0.670 + 0.480 * s);
        c(nose(y, z) + 0.055 + 0.02 * ease(0.6, 0.74, y.abs()) + 0.005 * ((y * 30.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.1, s) * ease(1.0, 0.9, s), y, z)
    }), Finish::Under, 0.9, 7.0, &mild);
    // seats stand on a box over the wheels, with the engine under its middle
    let hump = |x: f32, y: f32| 0.115 * ease(0.185, 0.150, y.abs()) * ease(0.80, 0.90, x) * ease(1.80, 1.70, x);
    b.sheet("seat box", Mesh::grid(66, 86, |s, t| {
        let k = Curve::new(&[[0.812, 0.550], [0.815, 0.640], [0.824, 0.700], [0.860, 0.720], [1.20, 0.722], [1.600, 0.722], [1.690, 0.715], [1.715, 0.690], [1.720, 0.630], [1.725, 0.560]]);
        let [x, z] = k.at(k.len() * s);
        let y = -0.775 + 1.550 * t;
        c(x, y, z + hump(x, y) * ease(0.56, 0.70, z))
    }), Finish::Under, 1.0, 17.0, &mild);
    for (n, x, y, half, top, kg) in [("front wheel tub ~", AXLE + 0.010, 0.530f32, 0.362f32, 0.700f32, 4.5f32), ("rear wheel tub ~", REAR, 0.505, 0.380, 0.690, 5.0)] {
        b.sheet(n, Mesh::grid(56, 28, |s, t| {
            let w = s * PI;
            let (k, n) = (w.cos(), w.sin().max(0.0));
            let x = x - half * k.signum() * k.abs().powf(0.55);
            let z = 0.385 + (top - 0.385) * n.powf(0.45);
            let out = wall(x, z.max(0.45), 0.012);
            if t < 0.6 { c(x, out + (y - out) * t / 0.6, z) } else { c(x, y, z - (z - 0.385) * (t - 0.6) / 0.4 * 0.9) }
        }), Finish::Under, 0.9, kg, &mild);
    }
    b.sheet("load floor", Mesh::grid(116, 100, |s, t| {
        let (x, y) = (1.705 + 2.430 * s, -0.775 + 1.550 * t);
        c(x, y * (1.0 - 0.03 * s), 0.560 + 0.060 * ease(2.95, 3.12, x) + 0.0045 * (((y / 0.110).fract().abs() - 0.5).abs() * 8.0 - 2.0).clamp(-1.0, 1.0) * ease(0.76, 0.73, y.abs()))
    }), Finish::Under, 0.9, 34.0, &mild);
    let lean = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| [p[0], wall(p[0], p[1], deep), p[1]]).collect::<Vec<_>>();
    b.sheet("hinge post ~", post(&lean(&[[0.492, 0.440], [0.496, 0.80], [0.505, 1.05], [0.555, 1.160]], 0.055), 0.024, 0.026), Finish::Under, 1.4, 5.0, &hot);
    b.sheet("screen pillar ~", post(&lean(&[[0.530, 1.120], [0.680, 1.275], [0.860, 1.445], [1.020, 1.592]], 0.034), 0.018, 0.018), Finish::Under, 1.4, 3.4, &hot);
    b.sheet("lock post ~", post(&lean(&[[1.690, 0.420], [1.698, 0.85], [1.690, 1.20], [1.694, 1.606]], 0.038), 0.024, 0.026), Finish::Under, 1.3, 5.6, &hot);
    b.sheet("middle post ~", post(&lean(&[[2.918, 0.420], [2.918, 0.85], [2.918, 1.25], [2.916, 1.606]], 0.032), 0.022, 0.028), Finish::Under, 1.2, 5.2, &hot);
    b.sheet("tail post ~", post(&lean(&[[4.045, 0.520], [4.050, 0.90], [4.000, 1.110], [3.815, 1.390], [3.690, 1.590]], 0.050), 0.026, 0.026), Finish::Under, 1.1, 4.8, &hot);
    b.sheet("waist rail ~", post(&lean(&[[1.70, 0.900], [2.3, 0.900], [3.1, 0.900], [4.04, 0.900]], 0.022), 0.011, 0.020), Finish::Under, 0.9, 4.0, &hot);
    b.sheet("roof rail ~", beam(&lean(&[[1.010, 1.588], [1.6, 1.612], [2.3, 1.612], [3.1, 1.606], [3.675, 1.594]], 0.030).into_iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), 0.018, 0.021), Finish::Under, 1.1, 6.0, &hot);
    let bow = |x: f32, w: f32| Mesh::grid(6, 56, move |s, t| {
        let y = 0.525 * (t * 2.0 - 1.0);
        let x = x + w * (s * 2.0 - 1.0) + 0.06 * (y / 0.6).powi(2) * if x < 1.4 { 1.0 } else { 0.0 };
        let (mut a, mut e) = (1.35, 1.9);
        for _ in 0..22 {
            let m = (a + e) * 0.5;
            if body(c(x, y, m)) < 0.0 { a = m } else { e = m }
        }
        c(x, y, a - 0.010 - 0.014 * (s * PI).sin())
    });
    for (n, x, w) in [("screen header", 1.060f32, 0.030f32), ("roof bow 1", 1.660, 0.026), ("roof bow 2", 2.280, 0.026), ("roof bow 3", 2.900, 0.026), ("tail header", 3.650, 0.030)] {
        b.sheet(n, bow(x, w), Finish::Under, 0.9, 2.0, &mild);
    }
    b.sheet("screen shelf", Mesh::grid(8, 70, |s, t| {
        let y = 0.690 * (t * 2.0 - 1.0);
        c(nose(y, 1.130) + 0.012 + 0.160 * s + 0.02 * ease(0.60, 0.69, y.abs()), y, 1.130 - 0.012 * s)
    }), Finish::Under, 1.0, 4.0, &mild);
}

/// Silver steel wheels with eight long holes, bright rings, and a small black cap over the hub.
fn wheels(b: &mut Bench) {
    b.stage = 2;
    let tyre = TYRE.mesh();
    let (rim, _) = steel_wheel(0.1780, 0.078, 8, [0.0350, 0.0145], 0);
    b.lump("spare wheel", tyre.clone().with(&rim).turned(Quat::from_rotation_z(-PI * 0.5)).moved(c(3.830, 0.0, 0.420)), Finish::Tyre, 17.0, "spare wheel");
    let trim = Mesh::lathe(&[[0.0840, 0.1925], [0.0870, 0.1935], [0.0885, 0.1900], [0.0850, 0.1830], [0.0760, 0.1740], [0.0600, 0.1665], [0.0480, 0.1625], [0.0460, 0.1600], [0.0440, 0.1615]].map(Vec2::from), 110);
    let cap = Mesh::lathe(&[[0.0300, 0.0], [0.0300, 0.0270], [0.0600, 0.0265], [0.0660, 0.0235], [0.0680, 0.0120], [0.0680, 0.0]].map(|p: [f32; 2]| Vec2::new(p[0], p[1])), 40);
    let nuts = (0..5).fold(Mesh::default(), |m, i| {
        let (y, z) = (i as f32 * TAU / 5.0).sin_cos();
        m.with(&turned(Vec3::new(0.026, 0.057 * y, 0.057 * z), Vec3::X, &[[0.0, 0.0115], [0.012, 0.0110], [0.020, 0.0070], [0.021, 0.0]], 6))
    });
    b.stage = 9;
    for (axle, x, t) in [("front", AXLE, TRACK), ("rear", REAR, REAR_TRACK)] {
        let (to, group) = (c(x, t * 0.5, TYRE.hub), if axle == "front" { "front ~ corner" } else { "rear axle" });
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 9.0, group);
        b.inner(&format!("{axle} wheel ~"), rim.clone().moved(to), Finish::Silver, 7.5, group);
        b.inner(&format!("{axle} wheel trim ring ~"), trim.clone().moved(to), Finish::Steel, 0.6, group);
        b.inner(&format!("{axle} hub cap ~"), cap.clone().moved(to), Finish::Black, 0.2, group);
        b.inner(&format!("{axle} wheel nuts ~"), nuts.clone().moved(to), Finish::Steel, 0.3, group);
    }
}

/// Four velour armchairs, a bench behind them, and a dash of the eighties.
fn inside(b: &mut Bench) {
    let soft = plastic();
    b.stage = 4;
    for (n, x, h, tall, floor, arms) in [("front", 1.210f32, 0.850f32, 0.86f32, 0.722f32, [true, false]), ("middle", 2.330, 0.880, 0.86, 0.562, [true, true])] {
        let (pad, frame) = armchair(x, 0.430, h, floor, arms);
        // the backs stand lower than those of the first version
        let low = |m: Mesh| m.map(|p| Vec3::new(p.x, h + (p.y - h) * if p.y > h { tall } else { 1.0 }, p.z));
        b.lump(&format!("{n} seat velour ~"), low(pad), Finish::Leather, 16.0, &format!("{n} seat ~"));
        b.lump(&format!("{n} seat frame ~"), low(frame), Finish::Black, 6.0, &format!("{n} seat ~"));
    }
    let (cushion, back) = bench_seat(3.270 - AXLE, 0.900, 0.480, 0.470, 0.640);
    let mut rests = Mesh::default();
    for y in [-0.330f32, 0.330] {
        rests.add(&boxed(Vec3::ZERO, [0.128, 0.076, 0.045], 0.043).turned(Quat::from_rotation_x(-0.14)).moved(c(3.645, y, 1.442)));
        rests.add(&boxed(Vec3::ZERO, [0.031, 0.034, 0.160], 0.028).moved(c(3.360, y * 1.98, 1.105)));
    }
    b.lump("rear bench velour cushion", cushion, Finish::Leather, 13.0, "rear bench");
    b.lump("rear bench velour back", back.with(&rests), Finish::Leather, 14.0, "rear bench");
    let mut legs = Mesh::default();
    for y in [-0.44f32, 0.44] {
        legs.add(&boxed(c(3.270, y, 0.690), [0.014, 0.072, 0.190], 0.006)).add(&boxed(c(3.270, y, 0.632), [0.024, 0.010, 0.250], 0.006));
    }
    b.lump("rear bench frame", legs, Finish::Black, 8.0, "rear bench");
    b.rides("cab carpet", Mesh::grid(24, 40, |s, t| {
        let y = -0.740 + 1.480 * t;
        let from = 0.180 + sweep(y) + 0.03 * ease(0.6, 0.77, y.abs());
        c(from + (0.800 - from) * s, y, 0.563 + 0.090 * ease(0.16, 0.0, s))
    }), Finish::Carpet, 3.0, "cab floor");
    b.rides("kick casing ~", Mesh::grid(20, 24, |s, t| { let (x, z) = (0.330 + 0.250 * s, 0.590 + 0.360 * t); c(x, wall(x.max(0.42), z, 0.075) - 0.10 * ease(0.42, 0.33, x), z) }).both(), Finish::Lining, 0.4, "cab floor");
    b.rides("carpet", Mesh::grid(70, 40, |s, t| { let x = 1.735 + 2.370 * s; c(x, (-0.755 + 1.510 * t) * (1.0 - 0.03 * s), 0.571 + 0.060 * ease(2.95, 3.12, x)) }).drop(|p| { let q = r(p); (0.505 - q.y).max((q.x - REAR).abs() - 0.385) }), Finish::Carpet, 9.0, "load floor");
    b.rides("seat box carpet", Mesh::grid(50, 60, |s, t| {
        let k = Curve::new(&[[0.803, 0.565], [0.806, 0.640], [0.815, 0.706], [0.855, 0.729], [1.20, 0.731], [1.600, 0.731], [1.694, 0.724], [1.724, 0.694], [1.730, 0.630], [1.734, 0.575]]);
        let [x, z] = k.at(k.len() * s);
        let y = -0.760 + 1.520 * t;
        c(x, y, z + 0.118 * ease(0.195, 0.158, y.abs()) * ease(0.80, 0.90, x) * ease(1.81, 1.71, x) * ease(0.57, 0.70, z))
    }), Finish::Carpet, 6.0, "seat box");
    fascia(b);
    wheel_and_levers(b);

    // doors, sides, tail
    b.stage = 6;
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32, deep: f32| Mesh::grid(((x1 - x0) / 0.035) as usize, 26, move |s, t| {
        let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t);
        c(x, wall(x, z, deep) - 0.020 * ease(0.44, 0.50, t) * ease(0.70, 0.62, t), z)
    }).flipped();
    b.sheet("door casing ~", casing(0.560, 1.580, 0.750, 1.165, 0.055), Finish::Carpet, 2.5, 3.2, &soft);
    b.weld("door casing ~", "front door ~", 0.10, 0.08, 1.5);
    b.rides("door velour armrest ~", boxed(c(1.200, wall(1.20, 0.955, 0.105), 0.965), [0.034, 0.026, 0.190], 0.022), Finish::Leather, 0.8, "door casing ~");
    b.rides("door casing trim ~", casing(0.600, 1.360, 0.765, 0.860, 0.078), Finish::Carpet, 0.5, "door casing ~");
    b.rides("window winder ~", turned(c(0.880, wall(0.88, 0.930, 0.074), 0.930), -Vec3::X, &[[0.0, 0.020], [0.014, 0.018], [0.018, 0.0]], 24).with(&rod(c(0.880, wall(0.88, 0.930, 0.094), 0.930), c(0.940, wall(0.88, 0.930, 0.096), 0.965), 0.007)).with(&blob(Vec3::new(0.014, 0.011, 0.011)).moved(c(0.942, wall(0.88, 0.930, 0.108), 0.966))), Finish::Black, 0.3, "door casing ~");
    b.stage = 4;
    let tub = |m: Mesh| m.drop(|p| { let q = r(p); ((q.x - REAR).abs() - 0.384).max(q.z - 0.700) });
    b.rides("side casing left", tub(casing(1.760, 4.000, 0.585, 0.930, 0.062)), Finish::Lining, 7.0, "side panel left");
    b.rides("side casing right", tub(casing(2.940, 4.000, 0.640, 0.930, 0.062)).mirrored(), Finish::Lining, 3.5, "side panel right");
    b.rides("sliding door casing", casing(1.790, 2.870, 0.585, 0.930, 0.055).mirrored(), Finish::Lining, 4.0, "sliding door");
    b.stage = 9;
    b.rides("hatch casing", Mesh::grid(16, 50, |s, t| { let y = 0.590 * (t * 2.0 - 1.0); let p = on_tail(y.abs(), 0.690 + 0.420 * s, -0.055); Vec3::new(y, p.y, p.z) }), Finish::Lining, 2.5, "tailgate");
}

/// A deep shelf, a hooded box of dials, air vents in a strip, and a black stack of controls that
/// runs down to the box over the engine.
fn fascia(b: &mut Bench) {
    let soft = plastic();
    b.stage = 4;
    let prof = Curve::new(&[[0.000, 1.142], [0.100, 1.158], [0.300, 1.166], [0.384, 1.160], [0.412, 1.148], [0.420, 1.132], [0.420, 1.082], [0.424, 1.060], [0.446, 1.046], [0.452, 1.030], [0.440, 1.006], [0.408, 0.985], [0.404, 0.950], [0.384, 0.915], [0.290, 0.890]]);
    let bow = |y: f32| 0.350 + 0.70 * sweep(y);
    let hood = |y: f32| ease(0.232, 0.196, (y - 0.410).abs());
    b.sheet("dash", Mesh::grid(90, 170, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = -0.700 + 1.400 * t;
        // the box over the dials stands up and back, open toward the driver
        let up = hood(y) * ease(1.040, 1.135, z) * ease(0.10, 0.24, x);
        c(bow(y) + x + 0.052 * hood(y) * ease(1.130, 1.150, z) * ease(0.20, 0.40, x) - 0.012 * hood(y) * ease(1.130, 1.10, z), y, z + 0.052 * up)
    }), Finish::Carpet, 3.0, 13.0, &soft);
    let face = |y: f32, z: f32, d: f32| c(bow(y) + 0.420 + d, y, z);
    // what the driver looks at: 85 mph, 7000 revolutions, fuel and heat between
    let mut k = Board::default();
    k.slab(Finish::Dial, [0.0, 0.0], [0.180, 0.058], 0.002).frame(Finish::Black, [0.0, 0.0], [0.182, 0.060], 0.012, 0.0040, 0.012);
    k.dial(&Dial { x: -0.098, y: 0.006, r: 0.049, sweep: [-2.0, 1.9], marks: 9, steps: 2, says: &["0", "10", "20", "30", "40", "50", "60", "70", "80"], needle: 0.0, red: 2.0 });
    k.dial(&Dial { x: 0.098, y: 0.006, r: 0.049, sweep: [-2.0, 1.4], marks: 8, steps: 5, says: &["0", "1", "2", "3", "4", "5", "6", "7"], needle: 0.0, red: 0.80 });
    k.dial(&Dial { x: -0.017, y: 0.030, r: 0.024, sweep: [-0.7, 0.7], marks: 3, steps: 2, says: &["C", "", "H"], needle: 0.4, red: 2.0 });
    k.dial(&Dial { x: 0.017, y: -0.004, r: 0.024, sweep: [-0.7, 0.7], marks: 3, steps: 2, says: &["E", "", "F"], needle: 0.6, red: 2.0 });
    for i in 0..6 {
        k.slab(if i < 4 { Finish::Red } else { Finish::Amber }, [0.054 + 0.0185 * i as f32, -0.049], [0.0070, 0.0042], 0.0032);
    }
    k.fit(b, "dials", face(0.410, 1.127, 0.004), Vec3::new(0.0, 0.05, -1.0), "dash");
    // the strip: vents beside the driver, two in the middle with the clock, one at the far end
    let vent = |k: &mut Board, x: f32, w: f32| {
        k.slab(Finish::Dial, [x, 0.0], [w, 0.027], 0.002).frame(Finish::Black, [x, 0.0], [w, 0.027], 0.004, 0.0026, 0.007);
        for i in 0..4 { k.slab(Finish::Black, [x, -0.0165 + 0.011 * i as f32], [w - 0.003, 0.0016], 0.0060); }
        for i in 0..3 { k.slab(Finish::Black, [x + 0.5 * w * (i as f32 - 1.0), 0.0], [0.0012, 0.025], 0.0068); }
    };
    let mut k = Board::default();
    vent(&mut k, -0.066, 0.046);
    vent(&mut k, 0.034, 0.046);
    k.slab(Finish::Black, [0.140, 0.0], [0.050, 0.027], 0.005).slab(Finish::Dial, [0.146, 0.007], [0.030, 0.011], 0.0056).words(Finish::Amber, "1:00", [0.146, 0.007], 0.012, 0.0062);
    for i in 0..3 { k.slab(Finish::Silver, [0.122 + 0.012 * i as f32, -0.016], [0.0035, 0.0030], 0.0080); }
    for i in 0..7 { k.slab(Finish::Dial, [0.206 + 0.005 * i as f32, 0.0], [0.0013, 0.020], 0.0016); }
    k.fit(b, "dash", face(0.050, 1.106, 0.000), Vec3::NEG_Z, "dash");
    let mut k = Board::default();
    vent(&mut k, 0.0, 0.040);
    k.fit(b, "side vent left", face(0.660, 1.106, 0.004), Vec3::new(-0.10, 0.0, -1.0), "dash");
    let mut k = Board::default();
    vent(&mut k, 0.0, 0.046);
    k.fit(b, "side vent right", face(-0.640, 1.106, 0.004), Vec3::new(0.10, 0.0, -1.0), "dash");
    let mut k = Board::default();
    k.frame(Finish::Carpet, [0.0, 0.0], [0.180, 0.036], 0.010, 0.0030, 0.006).slab(Finish::Black, [0.0, 0.018], [0.024, 0.008], 0.007);
    k.fit(b, "dash vinyl", c(bow(-0.45) + 0.408, -0.450, 0.952), Vec3::new(0.0, -0.06, -1.0), "dash");
    // either side of the column: switches
    let mut k = Board::default();
    k.slab(Finish::Black, [0.0, 0.0], [0.050, 0.024], 0.004);
    k.rocker([-0.025, 0.0], [0.014, 0.018], Finish::Amber).rocker([0.012, 0.0], [0.014, 0.018], Finish::White);
    k.fit(b, "dash switches", c(bow(0.24) + 0.412, 0.215, 0.962), Vec3::new(0.0, -0.06, -1.0), "dash");
    let mut k = Board::default();
    k.slab(Finish::Black, [0.0, 0.0], [0.044, 0.024], 0.004);
    k.rocker([-0.018, 0.0], [0.014, 0.018], Finish::White).rocker([0.020, 0.0], [0.014, 0.018], Finish::White);
    k.fit(b, "lamp switches", c(bow(0.60) + 0.412, 0.612, 0.962), Vec3::new(0.0, -0.06, -1.0), "dash");

    // the stack leans back
    let stack = |s: f32, y: f32, d: f32| c(0.832 + 0.030 * s + d - 0.010 * (y / 0.14).powi(4), y - 0.010, 1.022 - 0.312 * s);
    b.sheet("dash console", Mesh::grid(40, 36, |s, t| {
        let q = t * 2.0 - 1.0;
        let w = q.clamp(-0.62, 0.62) / 0.62;
        let in_ = (q.abs() - 0.62).max(0.0) / 0.38;
        stack(s, 0.140 * w, -0.230 * in_)
    }), Finish::Carpet, 2.5, 3.5, &soft);
    let mut k = Board::default();
    k.slab(Finish::Black, [0.0, 0.0], [0.122, 0.138], 0.004).frame(Finish::Carpet, [0.0, 0.0], [0.124, 0.140], 0.012, 0.0040, 0.012);
    // air: four sliders under a row of pictures
    k.frame(Finish::Black, [0.0, 0.098], [0.112, 0.028], 0.004, 0.0020, 0.007);
    for (y, x) in [(0.112f32, -0.076f32), (0.112, 0.034), (0.084, -0.086), (0.084, 0.042)] {
        let c = if x < 0.0 { -0.056 } else { 0.056 };
        k.slab(Finish::Dial, [c, y], [0.046, 0.0014], 0.0048).slab(Finish::White, [x, y], [0.0026, 0.0068], 0.016);
    }
    for i in 0..8 { k.slab(Finish::White, [-0.094 + 0.027 * i as f32, 0.098], [0.0060, 0.0009], 0.0046); }
    k.slab(Finish::Amber, [-0.030, 0.1010], [0.026, 0.0009], 0.0046);
    // ash drawer and lighter
    k.frame(Finish::Black, [-0.028, 0.046], [0.082, 0.016], 0.003, 0.0018, 0.006).slab(Finish::Black, [-0.028, 0.057], [0.076, 0.0020], 0.010);
    k.add(Finish::Chrome, &turned(Vec3::new(0.088, 0.046, 0.004), Vec3::Z, &[[0.0, 0.013], [0.004, 0.013], [0.005, 0.0095], [0.012, 0.0090], [0.014, 0.0]], 30));
    k.wireless([0.0, -0.008], [0.090, 0.025]);
    // tape deck
    k.frame(Finish::Black, [0.0, -0.070], [0.090, 0.025], 0.004, 0.0024, 0.009).slab(Finish::Dial, [-0.018, -0.062], [0.052, 0.0075], 0.0052);
    for i in 0..5 { k.slab(Finish::Silver, [-0.066 + 0.024 * i as f32, -0.084], [0.0095, 0.0042], 0.010); }
    k.add(Finish::Silver, &turned(Vec3::new(0.068, -0.068, 0.004), Vec3::Z, &[[0.0, 0.0125], [0.013, 0.0115], [0.015, 0.0095], [0.0155, 0.0]], 36));
    k.fit(b, "dash console", stack(0.5, 0.0, 0.001), Vec3::new(0.0, 0.096, -1.0), "dash console");
}

/// What the driver holds and treads on.
fn wheel_and_levers(b: &mut Bench) {
    let (m, axis) = (c(0.905, 0.410, 1.062), Vec3::new(0.0, 0.660, -0.751).normalize());
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..110).map(|i| { let a = i as f32 / 110.0 * TAU; m + q * Vec3::new(0.0, 0.192 * a.cos(), 0.192 * a.sin()) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0135, 0.0150, 16), true, true, |_| axis, |_| 1.0), Finish::Carpet, 1.6, "steering wheel");
    let [pad, blades] = pad_and_blades(m - axis * 0.004, axis, 0.192, [0.080, 0.096, 0.100], 0.074);
    b.inner("steering wheel pad", pad, Finish::Carpet, 1.0, "steering wheel");
    b.inner("steering wheel spokes", blades, Finish::Carpet, 0.6, "steering wheel");
    let foot = c(0.590, 0.410, 0.780);
    b.lump("steering column", rod(m - axis * 0.040, foot, 0.030).with(&rod(foot, c(0.640, 0.330, 0.560), 0.010)), Finish::Black, 6.0, "steering wheel");
    b.rides("stalks", stalks(m, axis, 0.170), Finish::Black, 0.2, "steering column");
    b.rides("steering column cover", boxed(Vec3::ZERO, [0.050, 0.046, 0.085], 0.022).turned(Quat::from_rotation_x(axis.y.asin())).moved(m - axis * 0.140), Finish::Carpet, 0.8, "steering column");
    b.rides("pedals", [(0.340f32, 0.055f32), (0.510, 0.030)].iter().fold(Mesh::default(), |g, (y, w)| g.with(&boxed(Vec3::ZERO, [*w, 0.034, 0.006], 0.004).turned(Quat::from_rotation_x(-0.45)).moved(c(0.465, *y, 0.680))).with(&rod(c(0.460, *y, 0.690), c(0.430, *y, 0.880), 0.007))), Finish::Rubber, 1.5, "front bulkhead");
    // a tall grip with its button on the side
    let k = c(1.000, -0.010, 0.850);
    b.rides("gear gate", boxed(k, [0.060, 0.010, 0.110], 0.008), Finish::Black, 0.8, "seat box");
    b.rides("gear rod", rod(k, k + Vec3::new(0.0, 0.080, 0.014), 0.007), Finish::Steel, 0.2, "seat box");
    let grip = Mesh::grid(30, 28, |s, t| {
        let (a, e) = ((t * TAU).sin_cos(), (1.0 - (2.0 * s - 1.0).abs().powi(6)).max(0.0).powf(0.4));
        let w = 0.017 + 0.011 * ease(0.35, 0.75, s);
        k + Vec3::new(w * a.1 * e, 0.062 + 0.118 * s, 0.014 + 0.019 * a.0 * e + 0.010 * s)
    });
    b.rides("gear handle", grip.with(&boxed(k + Vec3::new(-0.026, 0.158, 0.022), [0.018, 0.012, 0.012], 0.007)), Finish::Carpet, 0.4, "seat box");
    b.rides("hand brake", Mesh::tube(&path(&[c(1.300, 0.100, 0.845), c(1.200, 0.100, 0.900), c(1.060, 0.100, 0.935)], 0.02), 0.012, 12), Finish::Black, 0.8, "seat box");
    b.rides("vinyl tray", boxed(c(1.300, -0.040, 0.848), [0.075, 0.014, 0.120], 0.010), Finish::Carpet, 0.6, "seat box");
    b.rides("cabin mirror", boxed(c(1.040, 0.0, 1.560), [0.115, 0.030, 0.012], 0.010).with(&rod(c(1.030, 0.0, 1.570), c(1.000, 0.0, 1.625), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.30f32, 0.30].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.170, 0.070, 0.010], 0.009).turned(Quat::from_rotation_x(-1.25)).moved(c(1.130, *y, 1.632)))), Finish::Lining, 0.9, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("nose crossmember", "frame rail ~", 0.07, 13.0), ("front suspension crossmember", "frame rail ~", 0.09, 18.0), ("gearbox crossmember", "frame rail ~", 0.07, 12.0), ("middle crossmember", "frame rail ~", 0.07, 12.0), ("axle crossmember", "frame rail ~", 0.07, 13.0), ("tail crossmember", "frame rail ~", 0.07, 12.0),
        ("gearbox crossmember", "rocker ~", 0.08, 9.0), ("middle crossmember", "rocker ~", 0.09, 9.0), ("front bumper arm ~", "frame rail ~", 0.06, 13.0), ("front bumper arm ~", "front bumper bar", 0.07, 12.0), ("rear bumper arm ~", "frame rail ~", 0.07, 11.0), ("rear bumper arm ~", "rear bumper bar", 0.06, 10.0),
        ("cab floor", "frame rail ~", 0.06, 8.0), ("cab floor", "nose crossmember", 0.09, 8.0), ("cab floor", "seat box", 0.03, 7.0), ("cab floor", "front bulkhead", 0.09, 7.0), ("cab floor", "hinge post ~", 0.10, 8.0), ("cab floor", "lower front panel", 0.12, 7.0),
        ("front bulkhead", "front panel", 0.09, 6.0), ("front bulkhead", "lower front panel", 0.10, 6.0), ("front bulkhead", "screen shelf", 0.06, 6.0), ("front bulkhead", "hinge post ~", 0.11, 7.0), ("screen shelf", "front panel", 0.05, 6.0),
        ("seat box", "front wheel tub ~", 0.09, 7.0), ("seat box", "load floor", 0.04, 7.0), ("seat box", "lock post ~", 0.09, 7.0), ("load floor", "rocker ~", 0.10, 8.0), ("load floor", "rear wheel tub ~", 0.08, 7.0), ("load floor", "middle crossmember", 0.08, 7.0), ("load floor", "axle crossmember", 0.08, 7.0), ("load floor", "tail panel", 0.10, 6.0), ("load floor", "tail crossmember", 0.11, 7.0), ("load floor", "frame rail ~", 0.10, 7.0),
        ("front wheel tub ~", "side panel ~", 0.05, 6.0), ("rear wheel tub ~", "side panel ~", 0.05, 6.0), ("front wheel tub ~", "frame rail ~", 0.10, 7.0),
        ("hinge post ~", "front panel", 0.08, 8.0), ("hinge post ~", "lower front panel", 0.08, 7.0), ("hinge post ~", "screen pillar ~", 0.07, 10.0), ("screen pillar ~", "front panel", 0.05, 7.0), ("screen pillar ~", "roof rail ~", 0.07, 10.0), ("screen pillar ~", "screen header", 0.10, 9.0), ("front panel", "lower front panel", 0.12, 7.0),
        ("lock post ~", "side panel ~", 0.07, 7.0), ("lock post ~", "rocker ~", 0.09, 11.0), ("lock post ~", "roof rail ~", 0.07, 10.0), ("middle post ~", "side panel ~", 0.07, 7.0), ("middle post ~", "rocker ~", 0.09, 10.0), ("middle post ~", "roof rail ~", 0.07, 9.0), ("middle post ~", "waist rail ~", 0.06, 7.0), ("lock post ~", "waist rail ~", 0.06, 7.0),
        ("tail post ~", "side panel ~", 0.09, 7.0), ("tail post ~", "tail panel", 0.09, 7.0), ("tail post ~", "roof rail ~", 0.08, 9.0), ("tail post ~", "waist rail ~", 0.09, 7.0), ("waist rail ~", "side panel ~", 0.05, 5.0),
        ("roof rail ~", "roof", 0.06, 7.0), ("roof", "side panel ~", 0.035, 6.0), ("roof", "front panel", 0.05, 6.0), ("roof", "tail panel", 0.05, 6.0), ("screen header", "roof", 0.03, 6.0), ("roof bow 1", "roof", 0.03, 4.0), ("roof bow 2", "roof", 0.03, 4.0), ("roof bow 3", "roof", 0.03, 4.0), ("tail header", "roof", 0.03, 6.0), ("tail header", "roof rail ~", 0.09, 7.0),
        ("side panel ~", "tail panel", 0.03, 7.0), ("side panel ~", "rocker ~", 0.07, 7.0), ("hood frame", "hood", 0.035, 4.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y) in [("windscreen", "front panel"), ("rear window", "tailgate"), ("front door glass ~", "front door ~"), ("side glass 1 left", "side panel left"), ("side glass 2 left", "side panel left"), ("side glass 1 right", "sliding door"), ("side glass 2 right", "side panel right")] {
        b.weld(x, y, 0.03, 0.05, 2.0);
    }
    b.weld("windscreen", "roof", 0.05, 0.05, 2.0);
    for (x, y, reach, pitch, kn) in [("grille", "front panel", 0.06, 0.12, 1.5), ("grille", "lower front panel", 0.06, 0.12, 1.5), ("lamp frame ~", "front panel", 0.06, 0.10, 1.5), ("lamp frame ~", "lower front panel", 0.06, 0.10, 1.5), ("tail lamp ~", "tail panel", 0.05, 0.08, 1.5), ("front bumper cover", "front bumper bar", 0.12, 0.16, 2.5), ("rear bumper cover", "rear bumper bar", 0.08, 0.16, 2.5), ("dash", "screen shelf", 0.12, 0.10, 3.0), ("dash", "dash console", 0.12, 0.06, 2.5), ("dash console", "seat box", 0.12, 0.08, 2.5)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front bumper cover", "lower front panel", c(0.345, 0.850, 0.560), 2.5);
    b.bolt("rear bumper cover", "side panel ~", c(3.960, 0.835, 0.470), 2.5);
    b.bolt("hood", "front panel", c(0.285, 0.450, 1.112), 5.0);
    b.bolt_once("hood", "grille", c(0.070, 0.0, 0.878), 4.0);
    for z in [0.640, 1.050] {
        b.bolt("front door ~", "hinge post ~", c(0.470, 0.800, z), 30.0);
    }
    for z in [0.900, 1.000] {
        b.bolt("front door ~", "lock post ~", c(1.640, 0.790, z), 22.0);
    }
    // the sliding door hangs on three rollers and one catch
    b.bolt_once("sliding door", "side panel right", c(2.900, -0.822, 0.900), 9.0);
    b.bolt_once("sliding door", "lock post right", c(1.730, -0.800, 0.960), 10.0);
    b.bolt_once("sliding door", "roof", c(1.800, -0.590, 1.630), 7.0);
    b.bolt_once("sliding door", "rocker right", c(1.800, -0.800, 0.420), 7.0);
    b.bolt("tailgate", "roof", c(3.720, 0.400, 1.700), 9.0);
    b.bolt_once("tailgate", "tail crossmember", c(4.170, 0.0, 0.500), 8.0);
    // engine, axles and what hangs below
    b.bolt("engine block", "front suspension crossmember", c(1.200, 0.130, 0.290), 22.0);
    b.bolt_once("gearbox", "gearbox crossmember", c(2.000, 0.030, 0.400), 18.0);
    for x in [1.020, 1.220] {
        b.bolt("lower wishbone ~", "front suspension crossmember", c(x, 0.440, 0.300), 46.0);
    }
    b.bolt("torsion bar ~", "gearbox crossmember", c(2.000, 0.470, 0.370), 14.0);
    b.bolt("steering rack", "frame rail ~", c(0.960, 0.350, 0.420), 14.0);
    b.bolt("trailing link ~", "frame rail ~", c(2.780, 0.470, 0.400), 28.0);
    b.bolt("rear axle", "frame rail ~", c(REAR, 0.450, 0.440), 26.0);
    for x in [2.45, 2.70] {
        b.bolt_once("fuel tank", "frame rail right", c(x, -0.430, 0.430), 12.0);
    }
    b.bolt_once("fuel tank", "middle crossmember", c(2.560, 0.0, 0.460), 12.0);
    b.bolt("radiator", "frame rail ~", c(0.720, 0.340, 0.430), 6.0);
    b.bolt_once("battery", "gearbox crossmember", c(1.970, 0.620, 0.420), 5.0);
    b.bolt_once("battery", "load floor", c(1.930, 0.620, 0.555), 5.0);
    b.bolt_once("silencer", "frame rail left", c(2.40, 0.390, 0.400), 3.0);
    b.bolt_once("silencer", "frame rail left", c(3.70, 0.400, 0.440), 2.0);
    b.bolt_once("spare wheel", "load floor", c(3.830, 0.0, 0.580), 8.0);
    b.bolt("spare wheel", "tail crossmember", c(4.080, 0.150, 0.440), 6.0);
    // seats
    for x in [1.030, 1.390] {
        for y in [0.260, 0.600] {
            b.bolt("front seat frame ~", "seat box", c(x, y, 0.726), 9.0);
            b.bolt("middle seat frame ~", "load floor", c(x + 1.120, y, 0.566), 9.0);
        }
    }
    for x in [3.080, 3.460] {
        b.bolt("rear bench frame", "load floor", c(x, 0.440, 0.626), 9.0);
    }
    b.bolt("dash", "hinge post ~", c(0.560, 0.715, 1.100), 7.0);
    b.bolt_once("steering column", "dash", c(0.750, 0.420, 0.980), 7.0);
    b.bolt_once("steering column", "cab floor", c(0.630, 0.350, 0.560), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    wheels(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    b.done()
}
