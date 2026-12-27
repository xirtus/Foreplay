// SPDX-License-Identifier: MPL-2.0
//! Duffel, a small snowcat of our own: a one-man cab between two wide tracks, an engine behind it
//! and a blade ahead. Drawn in groups, since most of it moves against the rest.
//!
//! `x` is to its left, `y` up from the snow, `z` ahead; the origin lies between the tracks. A group
//! that moves is drawn about its own hinge, see [`Duffel`]. Pieces of stage 1 are inside the cab,
//! those of stage 2 under the machine: neither sees much sky.

use crate::cockpit::{Dials, Face, Gauge};
use crate::heavy::{button, elbow, lens, letters, pipe, poly, square, tread_plate};
use crate::kit::{Finish, Piece, Shop, blob, boxed, ellipse, rod, turned};
use crate::shape::{Mesh, ease, path};
use crate::works::{Pad, bead, glide, pillow, rim_of};
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Half the distance between the middles of the tracks, and half the width of one.
pub const TRACK: [f32; 2] = [0.54, 0.23];
/// Middles of the road wheels, and their radius; sprockets are at `ENDS` ahead and behind.
pub const WHEELS: [f32; 5] = [-0.66, -0.33, 0.0, 0.33, 0.66];
pub const WHEEL: [f32; 2] = [0.232, 0.15];
pub const ENDS: [f32; 2] = [0.27, 1.02];
/// The seat: the middle of its top. Then the middle of the go pedal, how far it leans, and the same of
/// the rest for the left foot.
pub const SEAT: Vec3 = Vec3::new(0.0, 0.870, -0.05);
pub const FLOOR: f32 = 0.615;
pub const PEDAL: Vec3 = Vec3::new(-0.13, 0.700, 0.700);
pub const PEDAL_LEANS: f32 = 0.70;
pub const REST_AT: Vec3 = Vec3::new(0.155, FLOOR + 0.060, 0.690);
pub const REST_LEANS: f32 = 0.50;
/// How far a pushed pedal turns.
pub const PEDAL_PLAY: f32 = 0.20;
/// The steering wheel: its middle, the radius of its rim, half as thick, and how far its top leans ahead.
pub const HELM: Vec3 = Vec3::new(0.0, 1.180, 0.385);
pub const RIM: [f32; 2] = [0.158, 0.0135];
pub const HELM_LEANS: f32 = 1.00;
/// The blade's stick beside the right hand: its foot, and how long it is.
pub const STICK: Vec3 = Vec3::new(-0.315, 1.085, 0.225);
pub const STICK_LONG: f32 = 0.135;
/// The frame that carries the blade turns about this line, and is this long.
pub const HINGE: [f32; 2] = [0.46, 0.84];
pub const FRAME: f32 = 0.78;
/// Rams: where they hang on hull and frame, and where on frame and blade.
pub const LIFT: [Vec3; 2] = [Vec3::new(0.0, 1.03, 1.275), Vec3::new(0.0, 0.035, 0.43)];
pub const TILT: [Vec3; 2] = [Vec3::new(0.235, 0.02, 0.44), Vec3::new(0.66, 0.36, -0.045)];
/// Where the frame holds the blade, seen from the blade's own origin.
pub const HOLDS: Vec3 = Vec3::new(0.0, 0.24, -0.03);

/// The turning lamp on the roof, and the wiper's hinge.
pub const BEACON: Vec3 = Vec3::new(0.0, 1.985, -0.13);
const WIPER_AT: f32 = 1.165;

/// Lowest and highest line of the cab's walls.
const SILL: f32 = 0.93;
const EAVES: f32 = 1.895;

/// Every group of its parts.
#[derive(Debug)]
pub struct Duffel {
    /// Hull, cab, engine, and all that stays with them.
    pub hull: Vec<Piece>,
    /// About its cutting edge: the origin is 1.62 ahead of the machine's, on the snow.
    pub blade: Vec<Piece>,
    /// The frame between the two, along `z` from its hinge.
    pub frame: Vec<Piece>,
    /// Halves of a ram, each along `z` from the eye it hangs on.
    pub barrel: Vec<Piece>,
    pub ram: Vec<Piece>,
    /// A left road wheel and a left sprocket, about their axles.
    pub wheel: Vec<Piece>,
    pub sprocket: Vec<Piece>,
    /// One bar of a track; `-y` is into the snow.
    pub cleat: Vec<Piece>,
    /// The steering wheel in its own plane, facing `-z`.
    pub helm: Vec<Piece>,
    /// The blade's stick, up along `y`.
    pub stick: Vec<Piece>,
    /// Up along `y` from its hinge, the screen behind it at `z = 0`.
    pub wiper: Vec<Piece>,
    /// The seat, about the middle of its top, and the go pedal about its hinge.
    pub seat: Vec<Piece>,
    pub pedal: Vec<Piece>,
    /// The mirror in the turning lamp, about `y`.
    pub rotor: Vec<Piece>,
}

/// How its moving parts stand.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    /// How far the tracks have run, left and right, in metres.
    pub travel: [f32; 2],
    /// Height of the blade's edge above where the tracks stand.
    pub blade: f32,
    /// Turn of the steering wheel, to the left, in radians.
    pub helm: f32,
    /// Lean of the blade's stick, ahead and to the left, in radians.
    pub stick: [f32; 2],
    /// How far the go pedal is pushed, 0 to 1, and how far the seat stands above its middle and
    /// ahead of it, in metres.
    pub gas: f32,
    pub seat: [f32; 2],
    /// Swing of the wiper from upright, and turn of the lamp on the roof.
    pub wiper: f32,
    pub beacon: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Self { travel: [0.0; 2], blade: 0.0, helm: 0.0, stick: [0.0; 2], gas: 0.0, seat: [0.0; 2], wiper: REST, beacon: 0.0 }
    }
}

/// Where the wiper lies when it is off.
pub const REST: f32 = 1.42;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    Hull,
    Blade,
    Frame,
    Barrel,
    Ram,
    Wheel,
    Sprocket,
    Cleat,
    Helm,
    Stick,
    Wiper,
    Seat,
    Pedal,
    Rotor,
}

impl Group {
    pub const ALL: [Self; 14] = [Self::Hull, Self::Blade, Self::Frame, Self::Barrel, Self::Ram, Self::Wheel, Self::Sprocket, Self::Cleat, Self::Helm, Self::Stick, Self::Wiper, Self::Seat, Self::Pedal, Self::Rotor];
}

/// Bars on each track, and how far it runs before all of them are where they were.
pub const BARS: usize = 32;
pub const LOOP: f32 = 2.0 * 1.42 + TAU * 0.20;

/// A place on the loop of a track, `u` metres along it: height, `z`, and the turn about `x` that sets a bar on it.
#[must_use]
pub fn along(u: f32) -> (f32, f32, f32) {
    let (l, r, u) = (1.42f32, 0.20f32, u.rem_euclid(LOOP));
    let arc = PI * r;
    // the loop is drawn out by 1.35 lengthwise, and the bars lean with it
    let lean = |t: f32| (t.sin()).atan2(t.cos() * 1.35).rem_euclid(TAU);
    let (y, z, turn) = if u < l {
        (0.02, l * 0.5 - u, 0.0)
    } else if u < l + arc {
        let t = (u - l) / r;
        (0.02 + r - t.cos() * r, -l * 0.5 - t.sin() * r, lean(t))
    } else if u < 2.0 * l + arc {
        (0.02 + 2.0 * r, -l * 0.5 + (u - l - arc), PI)
    } else {
        let t = (u - 2.0 * l - arc) / r;
        (0.02 + r + t.cos() * r, l * 0.5 + t.sin() * r, lean(PI + t))
    };
    (y + 0.05, z * 1.35, turn)
}

fn put(q: Quat, p: Vec3) -> Affine3A {
    Affine3A::from_rotation_translation(q, p)
}

/// Every group in place on the machine, standing on `y = 0`; those that repeat come more than once.
#[must_use]
pub fn stand(o: &Pose) -> Vec<(Group, Affine3A)> {
    let mut v = vec![(Group::Hull, Affine3A::IDENTITY)];
    let blade = Vec3::new(0.0, o.blade, 1.62);
    v.push((Group::Blade, put(Quat::IDENTITY, blade)));
    // the frame hangs between its hinge and the blade
    let (hinge, d) = (Vec3::new(0.0, HINGE[0], HINGE[1]), blade + HOLDS - Vec3::new(0.0, HINGE[0], HINGE[1]));
    let frame = put(Quat::from_rotation_x(-d.y.atan2(d.z)), hinge) * Affine3A::from_scale(Vec3::new(1.0, 1.0, d.length() / FRAME));
    v.push((Group::Frame, frame));
    for (a, b) in rams(&frame, blade) {
        let d = (b - a).normalize();
        let q = Quat::from_rotation_arc(Vec3::Z, d);
        v.extend([(Group::Barrel, put(q, a)), (Group::Ram, put(Quat::from_rotation_arc(Vec3::Z, -d), b))]);
    }
    for (side, run) in [1.0f32, -1.0].into_iter().zip(o.travel) {
        let at = |y: f32, z: f32, r: f32| put(Quat::from_rotation_x(run / r), Vec3::new(side * TRACK[0], y, z));
        v.extend(WHEELS.map(|z| (Group::Wheel, at(WHEEL[0], z, WHEEL[1]))));
        v.extend([-1.0f32, 1.0].map(|k| (Group::Sprocket, at(ENDS[0], k * ENDS[1], 0.18))));
        v.extend((0..BARS).map(|i| {
            let (y, z, turn) = along(i as f32 / BARS as f32 * LOOP - run);
            (Group::Cleat, put(Quat::from_rotation_x(turn), Vec3::new(side * TRACK[0], y, z)))
        }));
    }
    v.push((Group::Helm, put(helm_turn(o.helm), HELM)));
    v.push((Group::Stick, put(stick_turn(o.stick), STICK)));
    let (at, q) = wiper_place();
    v.push((Group::Wiper, put(q * Quat::from_rotation_z(o.wiper), at)));
    v.push((Group::Seat, put(Quat::IDENTITY, SEAT + Vec3::new(0.0, o.seat[0], o.seat[1]))));
    v.push((Group::Pedal, put(Quat::from_rotation_x(PEDAL_PLAY * o.gas), PEDAL + PEDAL_HANGS)));
    v.push((Group::Rotor, put(Quat::from_rotation_y(o.beacon), BEACON)));
    v
}

/// The steering wheel's frame: `z` down the column, `y` to the top of its rim when it is straight.
#[must_use]
pub fn helm_turn(by: f32) -> Quat {
    Quat::from_rotation_x(HELM_LEANS) * Quat::from_rotation_z(-by)
}

#[must_use]
pub fn stick_turn(lean: [f32; 2]) -> Quat {
    Quat::from_rotation_x(lean[0]) * Quat::from_rotation_z(-lean[1])
}

/// Both ends of every ram.
fn rams(frame: &Affine3A, blade: Vec3) -> [(Vec3, Vec3); 3] {
    let tilt = |k: f32| {
        let k = Vec3::new(k, 1.0, 1.0);
        (frame.transform_point3(TILT[0] * k), blade + TILT[1] * k)
    };
    [(LIFT[0], frame.transform_point3(LIFT[1])), tilt(1.0), tilt(-1.0)]
}

fn made(f: impl FnOnce(&mut Shop)) -> Vec<Piece> {
    let mut v = vec![];
    f(&mut Shop(&mut v));
    v
}

impl Default for Duffel {
    fn default() -> Self {
        Self::new()
    }
}

impl Duffel {
    #[must_use]
    pub fn group(&self, g: Group) -> &[Piece] {
        match g {
            Group::Hull => &self.hull,
            Group::Blade => &self.blade,
            Group::Frame => &self.frame,
            Group::Barrel => &self.barrel,
            Group::Ram => &self.ram,
            Group::Wheel => &self.wheel,
            Group::Sprocket => &self.sprocket,
            Group::Cleat => &self.cleat,
            Group::Helm => &self.helm,
            Group::Stick => &self.stick,
            Group::Wiper => &self.wiper,
            Group::Seat => &self.seat,
            Group::Pedal => &self.pedal,
            Group::Rotor => &self.rotor,
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            hull: made(|s| {
                tub(s);
                engine(s);
                cab(s);
                inside(s);
                outside(s);
                running(s);
            }),
            blade: made(blade),
            frame: made(frame),
            barrel: made(|s| {
                s.put("ram eye", eye(0.026, 0.05), Finish::Iron, 0.0, 0.4, 0);
                s.put("ram barrel", turned(Vec3::ZERO, Vec3::Z, &[[0.02, 0.0], [0.02, 0.024], [0.03, 0.029], [0.295, 0.029], [0.298, 0.034], [0.326, 0.034], [0.330, 0.030], [0.330, 0.017]], 28), Finish::Black, 0.0, 3.0, 0);
                s.put("ram union", rod(Vec3::new(0.0, 0.02, 0.07), Vec3::new(0.0, 0.048, 0.07), 0.009), Finish::Steel, 0.0, 0.1, 0);
            }),
            ram: made(|s| {
                s.put("ram rod eye", eye(0.024, 0.045), Finish::Iron, 0.0, 0.3, 0);
                s.put("ram rod", rod(Vec3::Z * 0.02, Vec3::Z * 0.36, 0.0165), Finish::Chrome, 0.0, 2.0, 0);
            }),
            wheel: made(wheel),
            sprocket: made(sprocket),
            cleat: made(cleat),
            helm: made(helm),
            stick: made(stick),
            wiper: made(wiper),
            seat: made(seat),
            pedal: made(|s| {
                s.put("go pedal", pad(0.036).turned(Quat::from_rotation_x(-PEDAL_LEANS)).moved(-PEDAL_HANGS), Finish::Rubber, 0.0, 0.5, 1);
                s.put("go pedal arm", hanger().moved(-PEDAL_HANGS), Finish::Black, 0.0, 0.4, 1);
            }),
            rotor: made(|s| {
                s.put("beacon mirror", Mesh::grid(10, 20, |a, b| {
                    let (k, c) = (PI * (b - 0.5) * 0.9).sin_cos();
                    Vec3::new(0.026 * k, 0.012 + 0.052 * a, 0.014 - 0.026 * c)
                }), Finish::Mirror, 0.0, 0.1, 0);
                s.put("beacon bulb", blob(Vec3::new(0.007, 0.012, 0.007)).moved(Vec3::Y * 0.036), Finish::GlowAmber, 0.0, 0.05, 0);
            }),
        }
    }
}

/// An eye with its pin along `x`.
fn eye(r: f32, wide: f32) -> Mesh {
    let half = wide * 0.5;
    turned(Vec3::X * -half, Vec3::X, &[[0.0, 0.0], [0.0, r * 0.45], [-0.006, r * 0.45], [-0.006, r * 0.62], [0.0, r * 0.62], [0.0, r * 0.94], [0.003, r], [wide - 0.003, r], [wide, r * 0.94], [wide, r * 0.62], [wide + 0.006, r * 0.62], [wide + 0.006, 0.0]], 28)
}

/// A box with its edges cut off by `r`: for all the small things, which are many.
fn brick(mid: Vec3, half: [f32; 3], r: f32) -> Mesh {
    let h = Vec3::from(half);
    let r = r.min(h.min_element() * 0.9);
    // each corner has a point on each of the three faces that meet there
    let at = |c: usize, axis: usize| {
        let s = Vec3::new([-1.0, 1.0][c & 1], [-1.0, 1.0][c >> 1 & 1], [-1.0, 1.0][c >> 2]);
        let mut p = (h - Vec3::splat(r)) * s;
        p[axis] = h[axis] * s[axis];
        mid + p
    };
    let points: Vec<Vec3> = (0..24).map(|i| at(i / 3, i % 3)).collect();
    let id = |c: usize, axis: usize| (c * 3 + axis) as u32;
    let mut tris: Vec<[u32; 3]> = (0..8).map(|c| [id(c, 0), id(c, 1), id(c, 2)]).collect();
    for axis in 0..3 {
        let (u, v) = (1 << ((axis + 1) % 3), 1 << ((axis + 2) % 3));
        for side in [0, 1 << axis] {
            let q = [side, side | u, side | u | v, side | v].map(|c| id(c, axis));
            tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        }
        // the strip along each of the four edges that run this way
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        for c in [0, u, v, u | v] {
            let q = [id(c, a), id(c, b), id(c | 1 << axis, b), id(c | 1 << axis, a)];
            tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        }
    }
    // outside out
    for t in &mut tris {
        let q = t.map(|i| points[i as usize]);
        if (q[1] - q[0]).cross(q[2] - q[0]).dot(q[0] + q[1] + q[2] - 3.0 * mid) < 0.0 {
            t.swap(1, 2);
        }
    }
    Mesh { points, tris }
}

/// A bolt head on `at`, facing `out`.
fn bolt(at: Vec3, out: Vec3, r: f32) -> Mesh {
    turned(at, out, &[[0.0, r * 1.55], [0.0018, r * 1.55], [0.0018, r], [r * 0.95, r * 0.96], [r * 1.05, r * 0.7], [r * 1.05, 0.0]], 6)
}

/// Round a box with round corners: `t` from the bottom's middle by `+x`, up, and back.
fn ring(t: f32, half: f32, lo: f32, hi: f32, r: f32) -> Vec2 {
    let r = r.min(half * 0.98).min((hi - lo) * 0.49);
    let (a, b) = (half - r, 0.5 * (hi - lo) - r);
    // equal shares of points for corners and sides whatever the size
    let k = (t.rem_euclid(1.0)) * 8.0 + 1.0;
    let (quarter, f) = (((k / 2.0) as usize) % 4, (k * 0.5).fract() * 2.0);
    let corner = |q: usize, f: f32| {
        let s = [Vec2::new(1.0, -1.0), Vec2::ONE, Vec2::new(-1.0, 1.0), -Vec2::ONE][q % 4];
        s * Vec2::new(a, b) + Vec2::from_angle(PI * 0.5 * (q as f32 + f) - PI * 0.5) * r
    };
    let p = if f < 1.0 { corner(quarter, 0.0).lerp(corner(quarter + 3, 1.0), 1.0 - f) } else { corner(quarter, f - 1.0) };
    p + Vec2::Y * 0.5 * (lo + hi)
}

/// A closed body along `z` with round ends; `f` gives half its width, bottom, top and how round its long edges are.
fn hump(z: [f32; 2], end: f32, steps: usize, f: impl Fn(f32) -> [f32; 4]) -> Mesh {
    // place, how far drawn in, and what is left of it
    let mut rows: Vec<[f32; 3]> = vec![[z[0], end, 0.0]];
    rows.extend((0..=6).map(|i| {
        let (s, c) = (i as f32 / 6.0 * PI * 0.5).sin_cos();
        [z[0] + end * (1.0 - c), end * (1.0 - s), 1.0]
    }));
    let half: Vec<[f32; 3]> = rows.clone();
    rows.extend((1..steps).map(|i| [z[0] + end + (z[1] - z[0] - 2.0 * end) * i as f32 / steps as f32, 0.0, 1.0]));
    rows.extend(half.iter().rev().map(|r| [z[0] + z[1] - r[0], r[1], r[2]]));
    let l = rows.len() - 1;
    Mesh::grid(l, 64, |a, b| {
        let [z, d, k] = rows[(a * l as f32).round() as usize];
        let [w, lo, hi, r] = f(z);
        let q = ring(b, w - d, lo + d, hi - d, (r - d * 0.5).max(0.012));
        let mid = 0.5 * (lo + hi);
        Vec3::new(q.x * k, mid + (q.y - mid) * k, z)
    }).weld(1e-6)
}

/// A dark line where two panels meet, let into a skin.
fn groove(m: &Mesh, f: impl Fn(Vec3) -> f32, half: f32) -> Mesh {
    // one side after the other: a groove narrower than a triangle would slip between its corners
    let (inner, rest) = m.clone().cut(|p| f(p) + half);
    inner.with(&rest.cut(|p| f(p) - half).1)
}

fn tub(s: &mut Shop) {
    let form = |z: f32| {
        let w = glide(&[[-1.36, 0.585], [-0.9, 0.612], [0.3, 0.618], [0.95, 0.605], [1.22, 0.545]], z);
        [w, glide(&[[-1.36, 0.60], [-1.0, 0.535], [0.8, 0.53], [1.22, 0.60]], z), glide(&[[-1.36, 0.93], [0.9, 0.945], [1.0, 0.935], [1.22, 0.835]], z), 0.055]
    };
    let whole = hump([-1.36, 1.22], 0.05, 90, form);
    // the lower half is one casting, the upper a pressed skirt with a lid ahead of the cab
    let lid = |p: Vec3| if p.y > 0.8 { square(p.x, p.z, [-0.47, 1.02], [0.47, 1.165], 0.03) } else { 1.0 };
    let band = |p: Vec3| p.y - 0.665;
    let (low, high) = whole.cut(band);
    s.put("tub", low, Finish::Under, 0.003, 90.0, 2);
    // open where the cab stands on it
    let well = |p: Vec3| if p.y > 0.85 { square(p.x, p.z, [-0.545, -0.325], [0.545, 0.915], 0.05) } else { 1.0 };
    s.put("skirt", groove(&high.drop(well), lid, 0.0028), Finish::Paint, 0.0015, 26.0, 0);
    s.put("tub liner", whole.drop(well).offset(-0.014), Finish::Black, 0.0, 0.0, 2);
    let line: Vec<Vec3> = (0..=80).map(|i| { let z = -1.30 + 2.46 * i as f32 / 80.0; Vec3::new(form(z)[0] + 0.004, 0.668, z) }).collect();
    s.pair("rubbing strip", Mesh::sweep(&line, &ellipse(0.010, 0.017, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Rubber, 0.0, 1.2, 0);
    // side lockers with a flush latch
    for (n, z) in [("battery", [-0.02, 0.44]), ("tool", [-0.98, -0.52])] {
        let side = |u: f32, v: f32| { let z = -u; Vec3::new(form(z)[0] + 0.0005, v, z) };
        let face = Face(&side);
        let mid = [-(z[0] + z[1]) * 0.5, 0.803];
        s.pair(&format!("{n} locker"), face.lid(mid, [(z[1] - z[0]) * 0.5, 0.090], 0.022, 0.0065), Finish::Paint, 0.0, 2.0, 0);
        s.pair(&format!("{n} locker gap"), face.frame(mid, [(z[1] - z[0]) * 0.5 + 0.005, 0.095], 0.026, 0.005, 0.0012), Finish::Black, 0.0, 0.0, 0);
        s.pair(&format!("{n} latch"), face.lid([mid[0], mid[1] + 0.066], [0.030, 0.0115], 0.005, 0.0115), Finish::Black, 0.0, 0.1, 0);
        s.pair(&format!("{n} latch key"), { let (p, o) = face.spot(mid[0], mid[1] + 0.066); turned(p + o * 0.011, o, &[[0.0, 0.0066], [0.0015, 0.006], [0.0015, 0.0]], 18) }, Finish::Chrome, 0.0, 0.0, 0);
    }
    // the bracket the blade's lift hangs on
    let cheek = |x: f32| {
        let l: Vec<Vec3> = [[0.80, 1.11], [0.80, 1.205], [1.00, 1.305], [1.055, 1.302], [1.062, 1.255], [0.94, 1.165]].iter().map(|p| Vec3::new(x, p[0], p[1])).collect();
        Mesh::plate(&l).thick(0.012)
    };
    s.put("lift bracket", cheek(0.045).with(&cheek(-0.034)).with(&brick(Vec3::new(0.0, 0.895, 1.135), [0.085, 0.008, 0.07], 0.004)), Finish::Iron, 0.0, 6.0, 0);
    let mut bolts = Mesh::default();
    for (x, z) in [(0.068, 1.09), (0.068, 1.18), (-0.068, 1.09), (-0.068, 1.18)] {
        bolts.add(&bolt(Vec3::new(x, 0.903, z), Vec3::Y, 0.008));
    }
    s.put("bracket bolts", bolts, Finish::Steel, 0.0, 0.2, 0);
    // hoses from the valves in the nose down to the frame
    for (i, x) in [-0.20f32, -0.165, 0.165, 0.20].into_iter().enumerate() {
        s.put(&format!("hose {i}"), pipe(&[Vec3::new(x, 0.80, 1.19), Vec3::new(x, 0.80, 1.27), Vec3::new(x * 1.05, 0.62, 1.31), Vec3::new(x * 1.05, 0.46, 1.20), Vec3::new(x, 0.44, 1.05)], 0.0085), Finish::Rubber, 0.0, 0.5, 0);
        s.put(&format!("hose end {i}"), rod(Vec3::new(x, 0.80, 1.17), Vec3::new(x, 0.80, 1.225), 0.0125), Finish::Steel, 0.0, 0.1, 0);
    }
}

fn engine(s: &mut Shop) {
    let form = |z: f32| [glide(&[[-1.33, 0.50], [-1.1, 0.545], [-0.40, 0.565]], z), 0.90, glide(&[[-1.33, 1.115], [-1.0, 1.175], [-0.40, 1.20]], z), 0.075];
    let skin = hump([-1.33, -0.40], 0.055, 60, form);
    let seams = groove(&skin, |p| p.z + 0.90, 0.0026);
    // grilles: each side, and the whole tail
    let side = |p: Vec3| if p.x.abs() > 0.40 { square(p.z, p.y, [-1.22, 0.985], [-0.965, 1.095], 0.02) } else { 1.0 };
    let tail = |p: Vec3| if p.z < -1.20 { square(p.x, p.y, [-0.37, 0.955], [0.37, 1.065], 0.02) } else { 1.0 };
    let open = seams.drop(side).drop(tail);
    s.put("bonnet", open, Finish::Paint, 0.0012, 18.0, 0);
    s.put("bonnet liner", skin.offset(-0.022), Finish::Black, 0.0, 0.0, 2);
    let mut slats = Mesh::default();
    for i in 0..7 {
        let y = 0.995 + 0.0155 * i as f32;
        slats.add(&brick(Vec3::ZERO, [0.004, 0.0022, 0.126], 0.0018).turned(Quat::from_rotation_z(-0.5)).moved(Vec3::new(form(-1.09)[0] - 0.010, y, -1.092)));
    }
    s.pair("side grille", slats, Finish::Black, 0.0, 0.5, 0);
    let mut tail = Mesh::default();
    for i in 0..6 {
        tail.add(&brick(Vec3::ZERO, [0.365, 0.0025, 0.007], 0.002).turned(Quat::from_rotation_x(-0.45)).moved(Vec3::new(0.0, 0.968 + 0.0168 * i as f32, -1.318)));
    }
    for i in 0..5 {
        tail.add(&brick(Vec3::new(-0.24 + 0.12 * i as f32, 1.01, -1.311), [0.0022, 0.054, 0.004], 0.0018));
    }
    s.put("tail grille", tail, Finish::Black, 0.0, 1.0, 0);
    // pressed louvres across the lid
    let top = |u: f32, v: f32| { let z = -v; Vec3::new(u, form(z)[2] + 0.0004, z) };
    let lid = Face(&top);
    let mut louvres = Mesh::default();
    let mut dark = Mesh::default();
    for row in 0..2 {
        for i in 0..7 {
            let (x, z) = ([-0.20, 0.20][row], 0.965 + 0.036 * i as f32);
            louvres.add(&lid.lay(Mesh::grid(14, 10, |a, b| {
                let u = 2.0 * a - 1.0;
                let e = (1.0 - u.abs().powi(6)).max(0.0).sqrt();
                Vec3::new(x + 0.135 * u, z + 0.026 * (b - 0.5), 0.0125 * e * (b * PI * 0.5).sin().powf(0.7))
            })));
            dark.add(&lid.tile([x, z + 0.0125], [0.128, 0.0012], 0.001, &[[0.0, 0.0085]], true));
        }
    }
    s.put("louvres", louvres, Finish::Paint, 0.0, 0.0, 0);
    s.put("louvre gaps", dark, Finish::Black, 0.0, 0.0, 0);
    for x in [-0.33, 0.33] {
        s.put(&format!("bonnet hinge {x}"), brick(Vec3::new(x, form(-0.90)[2] + 0.006, -0.90), [0.030, 0.005, 0.030], 0.004).with(&rod(Vec3::new(x - 0.032, form(-0.9)[2] + 0.011, -0.90), Vec3::new(x + 0.032, form(-0.9)[2] + 0.011, -0.90), 0.0065)), Finish::Black, 0.0, 0.3, 0);
    }
    // rubber straps that hold the lid
    for z in [-1.0f32, -1.17] {
        let (w, h) = (form(z)[0], form(z)[2]);
        s.pair(&format!("lid strap {z}"), Mesh::sweep(&path(&[Vec3::new(w - 0.085, h + 0.004, z), Vec3::new(w - 0.03, h - 0.012, z), Vec3::new(w + 0.006, h - 0.075, z), Vec3::new(w + 0.010, h - 0.150, z)], 0.006), &[[-0.0032, -0.011], [0.0032, -0.011], [0.0032, 0.011], [-0.0032, 0.011]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Rubber, 0.0, 0.1, 0);
        s.pair(&format!("lid strap hook {z}"), brick(Vec3::new(w + 0.012, h - 0.155, z), [0.007, 0.012, 0.016], 0.004), Finish::Steel, 0.0, 0.1, 0);
    }
    // exhaust: a heat shield full of slots round the pipe, and a flap that rattles open
    let foot = Vec3::new(0.40, form(-0.60)[2] - 0.01, -0.60);
    s.put("exhaust foot", turned(foot, Vec3::Y, &[[0.0, 0.066], [0.016, 0.064], [0.020, 0.055], [0.020, 0.0]], 40), Finish::Black, 0.0, 0.5, 0);
    s.put("exhaust pipe", pipe(&[foot, foot + Vec3::Y * 0.30, foot + Vec3::Y * 0.44, foot + Vec3::new(0.0, 0.52, -0.035)], 0.029), Finish::Titanium, 0.002, 3.0, 0);
    let shield = Mesh::grid(44, 64, |a, b| { let (k, c) = (b * TAU).sin_cos(); foot + Vec3::new(0.044 * k, 0.035 + 0.33 * a, 0.044 * c) })
        .drop(|p| { let q = p - foot; let (u, v) = (q.x.atan2(q.z) / TAU * 10.0, (q.y - 0.035) / 0.055); let row = v.floor(); square((u + 0.5 * row.rem_euclid(2.0)).rem_euclid(1.0) * 0.0276, v.rem_euclid(1.0) * 0.055, [0.0088, 0.010], [0.0188, 0.045], 0.004) });
    s.put("exhaust shield", shield, Finish::Brushed, 0.001, 1.0, 0);
    s.put("exhaust flap", turned(foot + Vec3::new(0.0, 0.545, -0.045), Vec3::new(0.0, 0.8, -0.6), &[[0.0, 0.0], [0.0, 0.033], [0.003, 0.033], [0.003, 0.0]], 32).with(&brick(foot + Vec3::new(0.0, 0.542, -0.012), [0.007, 0.018, 0.007], 0.003)), Finish::Iron, 0.0, 0.2, 0);
    // the air it breathes: a mushroom with a clear bowl
    let air = Vec3::new(-0.40, form(-0.60)[2] - 0.008, -0.60);
    s.put("intake", turned(air, Vec3::Y, &[[0.0, 0.050], [0.01, 0.046], [0.012, 0.034], [0.15, 0.034], [0.155, 0.040], [0.160, 0.074], [0.172, 0.081], [0.215, 0.081], [0.235, 0.070], [0.246, 0.040], [0.248, 0.0]], 48), Finish::Black, 0.0, 1.0, 0);
    s.put("fuel cap", turned(Vec3::new(0.0, form(-0.52)[2] - 0.004, -0.52), Vec3::Y, &[[0.0, 0.050], [0.012, 0.049], [0.014, 0.043], [0.030, 0.042], [0.036, 0.038], [0.037, 0.0]], 12), Finish::Black, 0.0, 0.3, 0);
    s.put("fuel neck", turned(Vec3::new(0.0, form(-0.52)[2] - 0.004, -0.52), Vec3::Y, &[[0.0, 0.062], [0.006, 0.060], [0.008, 0.050]], 40), Finish::Chrome, 0.0, 0.2, 0);
}

/// The wall of the cab: `t` once round from the middle of its back by the left side, at height `y`.
fn wall(t: f32, y: f32) -> Vec3 {
    let w = glide(&[[0.93, 0.602], [1.20, 0.618], [1.55, 0.598], [1.90, 0.548]], y);
    let front = glide(&[[0.93, 0.985], [1.17, 0.995], [1.50, 0.905], [1.90, 0.740]], y);
    let back = glide(&[[0.93, -0.375], [1.30, -0.375], [1.90, -0.315]], y);
    let (rear, fore) = (0.075, 0.145);
    let mid = 0.5 * (front + back);
    // corners that are rounder ahead than behind
    let q = ring(t, w, back, front, fore);
    let p = if q.y < mid { let q = ring(t, w, back, front, rear); if q.y < mid { q } else { Vec2::new(q.x, mid) } } else { q };
    // no panel is flat
    let (u, v) = (p.x / w, (p.y - mid) / (front - mid));
    let ahead = if p.y > mid { 0.030 } else { 0.014 };
    Vec3::new(p.x + 0.013 * u * (1.0 - v * v).max(0.0), y, p.y + ahead * v * (1.0 - u * u).max(0.0))
}

/// The glass and doors, negative inside.
fn screen(p: Vec3) -> f32 {
    if p.z > 0.42 { poly(Vec2::new(p.x, p.y), &[[-0.515, 1.185], [0.515, 1.185], [0.452, 1.825], [-0.452, 1.825]], 0.055) } else { 1.0 }
}
fn door(p: Vec3) -> f32 {
    if p.x.abs() > 0.42 { poly(Vec2::new(p.z, p.y), &[[-0.225, 0.965], [0.700, 0.965], [0.725, 1.20], [0.560, 1.855], [-0.205, 1.855]], 0.05) } else { 1.0 }
}
fn side_glass(p: Vec3) -> f32 {
    if p.x.abs() > 0.42 { poly(Vec2::new(p.z, p.y), &[[-0.170, 1.205], [0.665, 1.205], [0.520, 1.805], [-0.155, 1.805]], 0.05) } else { 1.0 }
}
fn rear_glass(p: Vec3) -> f32 {
    if p.z < -0.2 { poly(Vec2::new(p.x, p.y), &[[-0.465, 1.255], [0.465, 1.255], [0.425, 1.805], [-0.425, 1.805]], 0.05) } else { 1.0 }
}

/// Where the screen is at `x`, `y`, and which way it faces.
fn on_screen(x: f32, y: f32) -> (Vec3, Vec3) {
    let at = |x: f32, y: f32| {
        // the front runs from three to five eighths round
        let (mut a, mut b) = (0.36, 0.64);
        for _ in 0..30 {
            let m = 0.5 * (a + b);
            if wall(m, y).x > x { a = m } else { b = m }
        }
        wall(0.5 * (a + b), y)
    };
    let e = 0.01;
    let n = (at(x + e, y) - at(x - e, y)).cross(at(x, y + e) - at(x, y - e)).normalize();
    (at(x, y), if n.z < 0.0 { -n } else { n })
}

/// The wiper's hinge, and the frame it turns in: `z` is out of the screen, `y` up along it.
#[must_use]
pub fn wiper_place() -> (Vec3, Quat) {
    let (a, b) = (on_screen(0.0, WIPER_AT + 0.02).0, on_screen(0.0, WIPER_AT + 0.45).0);
    let up = (b - a).normalize();
    let out = Vec3::X.cross(up).normalize();
    (a + out * 0.006, Quat::from_mat3(&bevy_math::Mat3::from_cols(Vec3::X, up, out)))
}

fn cab(s: &mut Shop) {
    let skin = Mesh::grid(44, 280, |a, b| wall(1.0 - b, SILL + (EAVES - SILL) * a)).weld(1e-6);
    let mut rest = skin;
    let mut panes = vec![];
    for (n, f) in [("windscreen", screen as fn(Vec3) -> f32), ("side glass", side_glass), ("rear glass", rear_glass)] {
        let (pane, wall) = rest.cut(f);
        rest = wall;
        panes.push((n, pane));
    }
    let lining = rest.clone().offset(-0.030);
    s.put("cab", groove(&rest, door, 0.0032), Finish::Paint, 0.0012, 58.0, 0);
    s.put("cab lining", lining, Finish::FasciaDark, 0.0, 9.0, 1);
    s.put("cab gaps", rest.offset(-0.010), Finish::Black, 0.0, 0.0, 1);
    let seal = |s: &mut Shop, name: &str, pane: &Mesh, side: bool| {
        let rim = rim_of(pane, 260);
        let up = |i: usize| (rim[(i + 1) % rim.len()] - rim[(i + rim.len() - 1) % rim.len()]).cross(rim.iter().sum::<Vec3>() / rim.len() as f32 - rim[i]).normalize_or(Vec3::Y);
        // it reaches from in front of the sheet to behind the lining
        let m = Mesh::sweep(&rim, &[[-0.010, 0.005], [-0.007, 0.008], [0.007, 0.008], [0.010, 0.005], [0.010, -0.030], [0.007, -0.034], [-0.010, -0.034]].map(|q| Vec2::new(q[0], q[1])), true, true, |i| { let u = up(i); let out = rim[i] - Vec3::new(0.0, 1.45, 0.3); if u.dot(out) > 0.0 { u } else { -u } }, |_| 1.0);
        if side { s.pair(name, m, Finish::Rubber, 0.0, 1.0, 0) } else { s.put(name, m, Finish::Rubber, 0.0, 1.0, 0) }
    };
    for (n, pane) in panes {
        if n == "side glass" {
            let left = pane.keep(|p| -p.x);
            seal(s, "side seal", &left, true);
            // a sliding half, its frame and its catch
            let post: Vec<Vec3> = (0..=20).map(|i| { let y = 1.212 + 0.586 * i as f32 / 20.0; side_at(0.175, y) }).collect();
            s.pair("slider", Mesh::sweep(&post, &[[-0.010, -0.012], [0.010, -0.012], [0.010, 0.006], [-0.010, 0.006]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Black, 0.0, 0.5, 0);
            s.pair("slider catch", brick(side_at(0.200, 1.46) - Vec3::X * 0.018, [0.008, 0.022, 0.012], 0.005), Finish::Black, 0.0, 0.1, 1);
            s.pair(n, left.offset(-0.008), Finish::Pane, 0.004, 6.0, 0);
        } else {
            seal(s, &format!("{n} seal"), &pane, false);
            s.put(n, pane.offset(-0.008), Finish::Glass, 0.006, 9.0, 0);
        }
    }
    // the roof: a cap of its own with a brow over the screen and a gutter round it
    let edge = |t: f32| wall(t, EAVES);
    let mid = Vec3::new(0.0, EAVES, 0.205);
    let cap = |over: f32, up: f32, high: f32| move |a: f32, b: f32| {
        let p = edge(b);
        let brow = 0.060 * ease(0.55, 0.80, p.z);
        // round over at the edge, nearly level on top
        let (k, c) = (a.min(0.35) / 0.35 * PI * 0.5).sin_cos();
        let inward = if a < 0.35 { over - 0.045 * (1.0 - c) } else { 0.0 };
        let out = (p - mid).normalize();
        let q = if a < 0.35 { p + out * inward + Vec3::Z * brow } else {
            let e = p + out * (over - 0.045) + Vec3::Z * brow;
            let r = (a - 0.35) / 0.65;
            e.lerp(mid, r)
        };
        let crown = 0.018 * (1.0 - (1.0 - ((a - 0.35).max(0.0) / 0.65)).powi(2));
        Vec3::new(q.x, up + high * k + crown, q.z)
    };
    let shell = Mesh::grid(36, 200, cap(0.022, 1.888, 0.066)).weld(1e-6);
    s.put("roof", shell, Finish::Second, 0.003, 16.0, 0);
    let lip: Vec<Vec3> = (0..200).map(|i| cap(0.022, 1.888, 0.066)(0.0, i as f32 / 200.0)).collect();
    s.put("gutter", bead(&lip, 0.006, 0.006, true), Finish::Black, 0.0, 1.0, 0);
    s.put("roof underside", Mesh::grid(2, 200, |a, b| lip[(b * 200.0).round() as usize % 200].lerp(wall((b * 200.0).round() / 200.0, EAVES) - Vec3::Y * 0.004, a)), Finish::Black, 0.0, 0.0, 0);
    s.put("roof lining", Mesh::grid(8, 96, |a, b| { let p = edge(b).lerp(mid, 0.03 + 0.97 * a); Vec3::new(p.x, 1.894 + 0.014 * ease(0.0, 0.25, a), p.z) }), Finish::Lining, 0.0, 2.0, 1);
    // two swages along the roof, where the metal is stiffened
    let mut ribs = Mesh::default();
    for x in [-0.27f32, -0.09, 0.09, 0.27] {
        ribs.add(&Mesh::grid(40, 8, |a, b| {
            let z = -0.20 + 0.72 * a;
            let e = (1.0 - (2.0 * a - 1.0).abs().powi(8)).max(0.0).sqrt();
            let c = (b * PI).sin();
            Vec3::new(x - 0.017 * (b * PI).cos(), 1.955 + 0.007 * c * e - 0.005 * (1.0 - e), z)
        }));
    }
    s.put("roof swages", ribs, Finish::Second, 0.0, 0.0, 0);
    // door handles, hinges, and a rail to pull oneself up by
    s.pair("door handle", { let p = side_at(-0.135, 1.115); brick(p + Vec3::X * 0.004, [0.004, 0.021, 0.052], 0.004).with(&elbow(&[p + Vec3::new(0.004, 0.0, -0.040), p + Vec3::new(0.026, 0.0, -0.036), p + Vec3::new(0.026, 0.0, 0.034), p + Vec3::new(0.006, 0.0, 0.038)], 0.0065, 0.014)) }, Finish::Black, 0.0, 0.4, 0);
    s.pair("door lock", { let p = side_at(-0.135, 1.070); turned(p, Vec3::X, &[[0.0, 0.010], [0.004, 0.009], [0.004, 0.0]], 20) }, Finish::Chrome, 0.0, 0.1, 0);
    for y in [1.04f32, 1.70] {
        let z = if y > 1.5 { 0.612 } else { 0.728 };
        s.pair(&format!("door hinge {y}"), { let p = side_at(z, y); rod(p + Vec3::new(0.010, -0.032, 0.0), p + Vec3::new(0.010, 0.032, 0.0), 0.0085).with(&brick(p + Vec3::X * 0.003, [0.004, 0.024, 0.030], 0.003)) }, Finish::Black, 0.0, 0.4, 0);
    }
    s.pair("grab rail", { let (a, b) = (side_at(-0.285, 1.12), side_at(-0.265, 1.72)); elbow(&[a, a + Vec3::X * 0.045, b + Vec3::X * 0.045, b], 0.0095, 0.03) }, Finish::Black, 0.0, 0.7, 0);
    // its name, small, on both doors
    for (n, f) in [("left", 1.0f32), ("right", -1.0)] {
        s.put(&format!("name {n}"), letters("DUFFEL", 0.036, 0.0072, |x, y| (side_at(0.33 - x * f, 1.085 + y) * Vec3::new(f, 1.0, 1.0) + Vec3::X * f * 0.0006, Vec3::X * f)), Finish::White, 0.0, 0.0, 0);
    }
}

/// The left wall of the cab at `z`, `y`.
fn side_at(z: f32, y: f32) -> Vec3 {
    let (mut a, mut b) = (0.125, 0.375);
    for _ in 0..30 {
        let m = 0.5 * (a + b);
        if wall(m, y).z < z { a = m } else { b = m }
    }
    wall(0.5 * (a + b), y)
}

fn inside(s: &mut Shop) {
    // floor: a ribbed rubber mat in a steel pan
    s.put("floor", brick(Vec3::new(0.0, FLOOR - 0.016, 0.28), [0.575, 0.012, 0.66], 0.008), Finish::Black, 0.0, 9.0, 1);
    let mut mat = brick(Vec3::new(0.0, FLOOR - 0.004, 0.42), [0.36, 0.004, 0.30], 0.003);
    for i in 0..30 {
        mat.add(&brick(Vec3::new(-0.34 + 0.0235 * i as f32, FLOOR + 0.001, 0.42), [0.0045, 0.0022, 0.285], 0.0018));
    }
    s.put("mat", mat, Finish::Rubber, 0.0, 3.0, 1);
    // boxes over the tracks on either side, trimmed, up to the sill
    s.pair("side trim", boxed(Vec3::new(0.500, 0.80, 0.30), [0.095, 0.185, 0.62], 0.03), Finish::FasciaDark, 0.0, 4.0, 1);
    s.put("back trim", boxed(Vec3::new(0.0, 0.93, -0.325), [0.55, 0.32, 0.035], 0.03), Finish::FasciaDark, 0.0, 4.0, 1);
    // dash: a deep shelf under the screen and a hooded binnacle ahead of the wheel
    let shelf = Mesh::grid(40, 90, |a, b| {
        let x = 0.555 * (2.0 * b - 1.0);
        let p = crate::shape::Curve::new(&[[0.93, 1.150], [0.80, 1.150], [0.70, 1.142], [0.665, 1.115], [0.655, 1.05], [0.690, 0.92], [0.745, 0.76], [0.775, 0.62]]);
        let [z, y] = p.at(p.len() * a);
        let wrap = 0.10 * (x / 0.555).powi(4);
        Vec3::new(x, y - 0.010 * (x / 0.555).powi(2), z - wrap * ease(0.0, 0.3, a) + 0.0)
    });
    s.put("dash", shelf.thick(0.004), Finish::Fascia, 0.0, 6.0, 1);
    s.put("binnacle", hump([0.640, 0.800], 0.018, 20, |z| [0.175, 1.09, 1.195 + 0.012 * ease(0.70, 0.645, z), 0.035]), Finish::FasciaDark, 0.0, 1.5, 1);
    let lean = 0.42f32;
    let panel = move |u: f32, v: f32| Vec3::new(-u, 1.150 + v * lean.cos(), 0.634 + v * lean.sin());
    let face = Face(&panel);
    s.put("dial face", face.tile([0.0, 0.0], [0.150, 0.043], 0.018, &[[0.0, 0.004]], true), Finish::Dial, 0.0, 0.1, 1);
    let mut d = Dials::default();
    for (x, r, hand, red, words) in [(-0.098, 0.036, 0.46, 0.82, ["0", "", "10", "", "20", "", "30"]), (0.098, 0.036, 0.58, 0.85, ["0", "", "20", "", "40", "", "60"])] {
        d.add(&face, &Gauge { mid: [x, 0.0], r, sweep: [3.9, -0.76], marks: 7, fine: 3, words: &words, red, hand });
    }
    s.put("dial marks", d.marks.moved(Vec3::new(0.0, 0.0015, -0.004)), Finish::GlowGreen, 0.0, 0.0, 1);
    s.put("dial red", d.red.moved(Vec3::new(0.0, 0.0015, -0.004)), Finish::GlowRed, 0.0, 0.0, 1);
    s.put("dial hands", d.hands.moved(Vec3::new(0.0, 0.0015, -0.004)), Finish::GlowAmber, 0.0, 0.0, 1);
    s.put("dial hubs", d.hubs.moved(Vec3::new(0.0, 0.0015, -0.004)), Finish::Black, 0.0, 0.0, 1);
    // a small screen between the dials: snow depth as bars
    s.put("depth screen", face.lid([0.0, 0.0], [0.045, 0.030], 0.004, 0.006), Finish::Black, 0.0, 0.1, 1);
    let mut bars = Mesh::default();
    for i in 0..9 {
        let h = [0.010, 0.014, 0.019, 0.022, 0.017, 0.020, 0.013, 0.009, 0.006][i];
        bars.add(&face.tile([-0.034 + 0.0085 * i as f32, -0.022 + h * 0.5 + 0.001], [0.0030, h * 0.5], 0.0008, &[[0.0, 0.0072]], true));
    }
    s.put("depth bars", bars, Finish::GlowBlue, 0.0, 0.0, 1);
    // rockers and vents on the slope of the dash
    let slope = |u: f32, v: f32| Vec3::new(-u, 1.080 + v, 0.640 - 0.045 * (u / 0.555).powi(2) - 0.12 * v.max(0.0));
    let dash = Face(&slope);
    let (mut keys, mut lit) = (Mesh::default(), Mesh::default());
    for i in 0..5 {
        for side in [-1.0f32, 1.0] {
            let x = side * (0.225 + 0.030 * i as f32);
            keys.add(&dash.lid([x, 0.010], [0.0115, 0.020], 0.003, 0.0085));
            lit.add(&dash.tile([x, 0.021], [0.0055, 0.0014], 0.001, &[[0.0, 0.0094]], true));
        }
    }
    s.put("rockers", keys, Finish::Black, 0.0, 0.3, 1);
    s.put("rocker lights", lit, Finish::GlowGreen, 0.0, 0.0, 1);
    for x in [-0.455f32, 0.455] {
        let (v, dark) = dash.vent([x, 0.005], [0.045, 0.026], 5);
        s.put(&format!("vent {x}"), v, Finish::Black, 0.0, 0.2, 1);
        s.put(&format!("vent dark {x}"), dark, Finish::Black, 0.0, 0.0, 1);
    }
    // the column, from the floor up to the wheel
    let axis = Quat::from_rotation_x(HELM_LEANS) * Vec3::Z;
    let (top, low) = (HELM + axis * 0.035, HELM + axis * 0.17);
    s.put("column", turned(top, axis, &[[0.0, 0.0], [0.0, 0.026], [0.010, 0.036], [0.11, 0.041], [0.15, 0.036], [0.16, 0.0]], 32).with(&elbow(&[low, low + axis * 0.10, Vec3::new(0.0, FLOOR + 0.01, 0.66)], 0.027, 0.06)), Finish::Black, 0.0, 4.0, 1);
    s.put("column boot", turned(Vec3::new(0.0, FLOOR, 0.66), Vec3::Y, &[[0.0, 0.075], [0.012, 0.070], [0.020, 0.052], [0.028, 0.056], [0.036, 0.044], [0.044, 0.047], [0.052, 0.036], [0.06, 0.0]], 36), Finish::Rubber, 0.0, 0.5, 1);
    for (side, n) in [(1.0f32, "lamp stalk"), (-1.0, "wiper stalk")] {
        let a = top + axis * 0.02;
        let l = [a + Vec3::X * side * 0.03, a + Vec3::new(side * 0.10, 0.004, -0.004), a + Vec3::new(side * 0.155, 0.012, -0.016)];
        s.put(n, Mesh::sweep(&path(&l, 0.006), &ellipse(0.0045, 0.0065, 12), true, false, |_| Vec3::Y, |t| 0.8 + 0.7 * ease(0.5, 0.9, t)), Finish::Black, 0.0, 0.1, 1);
    }
    // pedals: go under the right foot, stop to its left; a rest for the left foot
    s.put("stop pedal", pad(0.034).turned(Quat::from_rotation_x(-PEDAL_LEANS)).moved(PEDAL + Vec3::X * 0.115), Finish::Rubber, 0.0, 0.5, 1);
    s.put("stop pedal arm", hanger().moved(PEDAL + Vec3::X * 0.115), Finish::Black, 0.0, 0.4, 1);
    s.put("foot rest", brick(Vec3::ZERO, [0.055, 0.007, 0.095], 0.005).turned(Quat::from_rotation_x(-REST_LEANS)).moved(REST_AT), Finish::Rubber, 0.0, 0.6, 1);
    spring(s);
    // console under the right arm, with the stick's gaiter, keys and a cup
    s.put("console", hump([-0.13, 0.315], 0.022, 24, |z| [0.062, 0.79, STICK.y - 0.010 + 0.05 * (z - 0.215), 0.022]).moved(Vec3::X * STICK.x), Finish::FasciaDark, 0.0, 3.0, 1);
    s.put("arm rest", hump([-0.145, 0.095], 0.024, 20, |_| [0.047, 0.0, 0.052, 0.020]).moved(Vec3::new(STICK.x, STICK.y - 0.026, 0.0)), Finish::Leather, 0.0, 1.0, 1);
    s.put("stick boot", turned(STICK + Vec3::Y * -0.012, Vec3::Y, &[[0.0, 0.042], [0.008, 0.040], [0.013, 0.030], [0.019, 0.033], [0.026, 0.022], [0.032, 0.025], [0.040, 0.013], [0.044, 0.0]], 32), Finish::Rubber, 0.0, 0.2, 1);
    let mut keys = Mesh::default();
    for i in 0..3 {
        keys.add(&brick(Vec3::new(STICK.x + 0.026 * (i as f32 - 1.0), STICK.y - 0.004, 0.285), [0.009, 0.006, 0.012], 0.004));
    }
    s.put("console keys", keys, Finish::Amber, 0.0, 0.1, 1);
    // belt reel on the wall, its web to the buckle beside the seat
    s.put("belt reel", brick(Vec3::new(0.27, 1.60, -0.300), [0.032, 0.040, 0.022], 0.008), Finish::Black, 0.0, 0.6, 1);
    s.put("fire bottle", turned(Vec3::new(0.40, 0.99, -0.245), Vec3::Y, &[[0.0, 0.0], [0.0, 0.038], [0.008, 0.043], [0.225, 0.043], [0.255, 0.030], [0.262, 0.014], [0.285, 0.014], [0.285, 0.0]], 36), Finish::Red, 0.0, 2.0, 1);
    s.put("fire bottle valve", brick(Vec3::new(0.40, 1.285, -0.238), [0.011, 0.012, 0.030], 0.005).with(&pipe(&[Vec3::new(0.40, 1.28, -0.22), Vec3::new(0.355, 1.25, -0.205), Vec3::new(0.348, 1.10, -0.205)], 0.007)), Finish::Black, 0.0, 0.3, 1);
    // a radio under the roof, with its curled cord
    s.put("radio", boxed(Vec3::new(-0.20, 1.862, 0.52), [0.085, 0.024, 0.075], 0.008), Finish::Black, 0.0, 1.0, 1);
    s.put("radio light", brick(Vec3::new(-0.185, 1.862, 0.4445), [0.030, 0.008, 0.001], 0.0008), Finish::GlowAmber, 0.0, 0.0, 1);
    let mike = Vec3::new(-0.30, 1.800, 0.475);
    s.put("mike", brick(mike, [0.021, 0.032, 0.012], 0.009), Finish::Black, 0.0, 0.2, 1);
    let cord: Vec<Vec3> = (0..=360).map(|i| {
        let t = i as f32 / 360.0;
        let (k, c) = (t * TAU * 26.0).sin_cos();
        let p = mike - Vec3::Y * 0.03 + Vec3::new(0.11 * t, -0.16 * (t * PI).sin() + 0.055 * t, 0.02 * t);
        p + Vec3::new(0.0055 * k, 0.0022 * k, 0.0055 * c)
    }).collect();
    s.put("mike cord", Mesh::tube(&cord, 0.0018, 6), Finish::Black, 0.0, 0.1, 1);
    s.pair("sun visor", boxed(Vec3::ZERO, [0.165, 0.055, 0.007], 0.006).turned(Quat::from_rotation_x(-1.15)).moved(Vec3::new(0.21, 1.868, 0.655)), Finish::Lining, 0.0, 0.3, 1);
}

/// A ribbed pad under a foot, flat, and the arm it hangs on.
fn pad(w: f32) -> Mesh {
    let mut m = brick(Vec3::ZERO, [w, 0.0045, 0.062], 0.004);
    for i in 0..6 {
        m.add(&brick(Vec3::new(0.0, 0.0055, -0.045 + 0.018 * i as f32), [w * 0.86, 0.0022, 0.0045], 0.0016));
    }
    m
}
fn hanger() -> Mesh {
    pipe(&[Quat::from_rotation_x(-PEDAL_LEANS) * Vec3::new(0.0, -0.006, 0.02), Vec3::new(0.0, 0.055, 0.075), PEDAL_HANGS], 0.008)
}
/// The hinge of the go pedal, from its middle.
const PEDAL_HANGS: Vec3 = Vec3::new(0.0, 0.160, 0.055);

fn spring(s: &mut Shop) {
    let o = SEAT;
    // bellows of the air spring, and the pan
    s.put("seat spring", turned(Vec3::new(0.0, FLOOR, o.z + 0.02), Vec3::Y, &[[0.0, 0.0], [0.0, 0.135], [0.015, 0.135], [0.02, 0.112], [0.035, 0.124], [0.05, 0.108], [0.065, 0.122], [0.08, 0.106], [0.095, 0.120], [0.11, 0.104], [0.125, 0.118], [0.14, 0.104], [0.155, 0.116], [0.165, 0.09], [0.17, 0.0]], 48), Finish::Rubber, 0.0, 6.0, 1);
}

/// What moves up and down with whoever sits on it, about [`SEAT`].
fn seat(s: &mut Shop) {
    let o = Vec3::ZERO;
    s.put("seat pan", brick(o + Vec3::new(0.0, -0.105, 0.025), [0.215, 0.022, 0.225], 0.015), Finish::Black, 0.0, 6.0, 1);
    let v = |a: &[[f32; 2]]| a.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    // lines run in (behind, height) as the workshop has them
    let cushion = Pad {
        line: &[[-0.262, -0.060], [-0.262, -0.015], [-0.235, 0.012], [-0.10, 0.002], [0.05, -0.006], [0.215, 0.006]],
        half: &|_| 0.225, roll: 0.040, skirt: 0.055,
        seams: &[v(&[[0.140, 0.05], [0.140, 0.52]]), v(&[[0.0, 0.13], [0.140, 0.13]]), v(&[[0.0, 0.23], [0.140, 0.23]]), v(&[[0.0, 0.33], [0.140, 0.33]]), v(&[[0.0, 0.43], [0.140, 0.43]])],
        shape: &|y, _| 0.016 * ease(0.135, 0.185, y) + 0.004,
    }.mesh(90, 80, |x, y, z| o + Vec3::new(y, z, -x));
    s.put("seat cushion", cushion, Finish::Weave, 0.0, 5.0, 1);
    let back = Pad {
        line: &[[0.165, 0.030], [0.190, 0.10], [0.196, 0.22], [0.206, 0.36], [0.228, 0.50], [0.250, 0.575], [0.275, 0.590]],
        half: &|h| 0.215 - 0.030 * ease(0.30, 0.58, h), roll: 0.045, skirt: 0.050,
        seams: &[v(&[[0.130, 0.02], [0.120, 0.56]]), v(&[[0.0, 0.10], [0.130, 0.10]]), v(&[[0.0, 0.20], [0.130, 0.20]]), v(&[[0.0, 0.30], [0.130, 0.30]]), v(&[[0.0, 0.40], [0.125, 0.40]])],
        shape: &|y, _| 0.020 * ease(0.125, 0.180, y) + 0.004,
    }.mesh(100, 80, |x, y, z| o + Vec3::new(y, z, -x));
    s.put("seat back", back, Finish::Weave, 0.0, 5.0, 1);
    s.put("seat shell", hump([0.0, 0.575], 0.03, 16, |h| [0.205 - 0.025 * h, -0.028, 0.020, 0.018]).map(|p| o + Vec3::new(p.x, 0.02 + p.z, -0.232 - 0.085 * (p.z / 0.575).powi(2) + p.y)), Finish::Black, 0.0, 4.0, 1);
    s.put("head rest", pillow(o + Vec3::new(0.0, 0.680, -0.262), [0.130, 0.070, 0.045], 0.12), Finish::Weave, 0.0, 1.0, 1);
    for x in [-0.055f32, 0.055] {
        s.put(&format!("head rest post {x}"), rod(o + Vec3::new(x, 0.54, -0.262), o + Vec3::new(x, 0.64, -0.265), 0.006), Finish::Chrome, 0.0, 0.2, 1);
    }
}

fn outside(s: &mut Shop) {
    // lamps on the bonnet's shoulders, their light thrown over the blade
    let lamp = |s: &mut Shop, n: &str, at: Vec3, face: Vec3, half: [f32; 2], foot: Vec3, both: bool| {
        let q = Quat::from_rotation_arc(Vec3::Z, face);
        let mut parts = vec![
            ("housing", hump([-0.055, 0.004], 0.014, 8, |z| [half[0] + 0.010 - 0.014 * ease(0.0, -0.05, z), -half[1] - 0.010 + 0.012 * ease(0.0, -0.05, z), half[1] + 0.010 - 0.012 * ease(0.0, -0.05, z), 0.018]).turned(q).moved(at), Finish::Black),
            ("glass", lens(Vec3::ZERO, Vec3::Z, [half[0], half[1], 0.004]).turned(q).moved(at + face * 0.005), Finish::LampGlass),
            ("bezel", Mesh::sweep(&(0..72).map(|i| { let (k, c) = (i as f32 / 72.0 * TAU).sin_cos(); let e = (c.abs().powi(8) + k.abs().powi(8)).powf(-0.125); at + q * Vec3::new(e * c * (half[0] + 0.003), e * k * (half[1] + 0.003), 0.006) }).collect::<Vec<_>>(), &ellipse(0.0045, 0.0045, 10), true, true, |_| face, |_| 1.0), Finish::Chrome),
            ("stand", rod(at - face * 0.028 - Vec3::Y * half[1], foot, 0.009).with(&turned(foot, Vec3::Y, &[[-0.004, 0.022], [0.006, 0.021], [0.009, 0.013], [0.009, 0.0]], 24)), Finish::Black),
        ];
        // four bright cells behind the glass
        let mut cells = Mesh::default();
        let across = (half[0] / half[1]).round().max(1.0) as usize;
        for i in 0..across {
            let x = half[0] * (2.0 * (i as f32 + 0.5) / across as f32 - 1.0);
            cells.add(&blob(Vec3::new(half[1] * 0.62, half[1] * 0.62, 0.006)).moved(Vec3::new(x, 0.0, 0.006)));
        }
        parts.push(("cells", cells.turned(q).moved(at), Finish::GlowBlue));
        for (k, m, f) in parts {
            if both { s.pair(&format!("{n} {k}"), m, f, 0.0, 0.5, 0) } else { s.put(&format!("{n} {k}"), m, f, 0.0, 0.5, 0) }
        }
    };
    let ahead = Vec3::new(0.0, -0.10, 1.0).normalize();
    lamp(s, "head lamp", Vec3::new(0.445, 1.022, 1.085), ahead, [0.068, 0.043], Vec3::new(0.445, 0.915, 1.055), true);
    lamp(s, "roof lamp outer", Vec3::new(0.400, 1.990, 0.700), Vec3::new(0.16, -0.16, 1.0).normalize(), [0.050, 0.032], Vec3::new(0.400, 1.940, 0.660), true);
    lamp(s, "roof lamp inner", Vec3::new(0.225, 1.996, 0.735), Vec3::new(0.0, -0.20, 1.0).normalize(), [0.050, 0.032], Vec3::new(0.225, 1.946, 0.690), true);
    lamp(s, "rear lamp", Vec3::new(0.33, 1.985, -0.295), Vec3::new(0.0, -0.25, -1.0).normalize(), [0.044, 0.030], Vec3::new(0.33, 1.935, -0.262), true);
    // turning lamp: foot and dome
    s.put("beacon foot", turned(BEACON - Vec3::Y * 0.040, Vec3::Y, &[[0.0, 0.050], [0.022, 0.047], [0.030, 0.040], [0.040, 0.040], [0.040, 0.0]], 40), Finish::Black, 0.0, 0.5, 0);
    s.put("beacon dome", turned(BEACON, Vec3::Y, &(0..=16).map(|i| { let a = i as f32 / 16.0 * PI * 0.5; [0.085 * a.sin(), 0.038 * a.cos().max(0.0).powf(0.45)] }).collect::<Vec<_>>(), 48), Finish::AmberLens, 0.0, 0.2, 0);
    // whip aerial
    s.put("aerial", turned(Vec3::new(-0.44, 1.925, -0.20), Vec3::new(0.03, 1.0, -0.10).normalize(), &[[0.0, 0.017], [0.012, 0.015], [0.030, 0.008], [0.055, 0.0055], [0.060, 0.0022], [0.62, 0.0011], [0.62, 0.0026], [0.625, 0.0]], 12), Finish::Black, 0.0, 0.2, 0);
    // mirrors on bent arms
    let m = Vec3::new(0.785, 1.520, 0.800);
    let root = side_at(0.745, 1.30) + Vec3::X * 0.004;
    s.pair("mirror arm", elbow(&[root, root + Vec3::new(0.12, 0.02, 0.05), m + Vec3::new(-0.01, -0.13, 0.035), m + Vec3::new(-0.01, 0.02, 0.035)], 0.0085, 0.05).with(&brick(root, [0.007, 0.026, 0.020], 0.005)), Finish::Black, 0.0, 0.8, 0);
    let turn = Quat::from_rotation_y(-0.24);
    s.pair("mirror shell", hump([-0.004, 0.036], 0.014, 6, |z| [0.062 - 0.010 * ease(0.0, 0.04, z), -0.112 + 0.012 * ease(0.0, 0.04, z), 0.112 - 0.012 * ease(0.0, 0.04, z), 0.024]).turned(turn).moved(m), Finish::Black, 0.0, 0.5, 0);
    // a little domed, and as smooth as glass: `lens` is ribbed like a lamp's
    s.pair("mirror", Mesh::grid(14, 48, |s, t| {
        let (k, c) = (t * TAU).sin_cos();
        let e = (c.abs().powi(8) + k.abs().powi(8)).powf(-0.125);
        let (x, y) = (s * e * c * 0.054, s * e * k * 0.102);
        Vec3::new(-x, y, -0.0064 + 0.16 * (x * x + y * y))
    }).turned(turn).moved(m), Finish::Mirror, 0.0, 0.3, 0);
    // tail: lamps, a hitch, and a bumper to stand on
    for (n, y, f) in [("stop lamp", 0.835, Finish::RedLens), ("turn lamp", 0.775, Finish::AmberLens)] {
        let (l, r) = button(Vec3::new(0.485, y, -1.362), Vec3::NEG_Z, 0.024, 0.014);
        s.pair(n, l, f, 0.0, 0.1, 0);
        s.pair(&format!("{n} rim"), r, Finish::Black, 0.0, 0.1, 0);
    }
    let bar = path(&[Vec3::new(-0.52, 0.615, -1.33), Vec3::new(-0.46, 0.612, -1.445), Vec3::new(-0.30, 0.61, -1.47), Vec3::new(0.30, 0.61, -1.47), Vec3::new(0.46, 0.612, -1.445), Vec3::new(0.52, 0.615, -1.33)], 0.02);
    s.put("tail bar", Mesh::sweep(&bar, &ellipse(0.024, 0.024, 16), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.0, 9.0, 0);
    s.put("hitch", brick(Vec3::new(0.0, 0.575, -1.43), [0.055, 0.010, 0.085], 0.006).with(&brick(Vec3::new(0.0, 0.645, -1.43), [0.055, 0.010, 0.085], 0.006)).with(&rod(Vec3::new(0.0, 0.55, -1.478), Vec3::new(0.0, 0.70, -1.478), 0.012)).with(&bead(&(0..40).map(|i| { let (k, c) = (i as f32 / 40.0 * TAU).sin_cos(); Vec3::new(0.022 * k, 0.72 + 0.022 * c, -1.478) }).collect::<Vec<_>>(), 0.004, 0.004, true)), Finish::Iron, 0.0, 6.0, 0);
    // wings over the tracks: tread plate with a rolled edge
    let wing = |z: f32| 0.548 - 0.075 * ease(1.06, 1.34, z.abs()).powf(1.4) - 0.022 * ease(1.18, 1.36, z.abs());
    let plate = tread_plate(2.52, 0.245, |a, b| { let z = a - 1.26; Vec3::new(0.572 + b, wing(z), z) });
    s.pair("wing", plate, Finish::Cladding, 0.003, 9.0, 0);
    let lip: Vec<Vec3> = (0..=70).map(|i| { let z = -1.26 + 2.52 * i as f32 / 70.0; Vec3::new(0.818, wing(z) - 0.012, z) }).collect();
    s.pair("wing lip", Mesh::sweep(&lip, &ellipse(0.0085, 0.0150, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Cladding, 0.0, 2.0, 0);
    for z in [-0.95f32, -0.32, 0.32, 0.95] {
        s.pair(&format!("wing stay {z}"), pipe(&[Vec3::new(0.60, 0.515, z), Vec3::new(0.70, 0.505, z), Vec3::new(0.80, 0.515, z)], 0.007), Finish::Iron, 0.0, 0.5, 2);
    }
    // mud flaps
    s.pair("flap", Mesh::grid(10, 10, |a, b| Vec3::new(0.590 + 0.215 * b, wing(1.26) - 0.012 - 0.115 * a, -1.268 - 0.018 * (a * PI).sin())).thick(0.006), Finish::Rubber, 0.0, 1.0, 0);
}

fn running(s: &mut Shop) {
    // the beam each track runs round, with an arm for every wheel
    s.pair("track beam", hump([-0.93, 0.93], 0.02, 20, |_| [0.050, 0.275, 0.365, 0.014]).moved(Vec3::X * TRACK[0]), Finish::Iron, 0.0, 30.0, 2);
    for z in WHEELS {
        s.pair(&format!("swing arm {z}"), pipe(&[Vec3::new(TRACK[0], 0.30, z - 0.10), Vec3::new(TRACK[0], 0.27, z - 0.05), Vec3::new(TRACK[0], WHEEL[0], z)], 0.020), Finish::Iron, 0.0, 3.0, 2);
    }
    for z in [-0.60f32, 0.55] {
        s.pair(&format!("cross tube {z}"), rod(Vec3::new(0.0, 0.42, z), Vec3::new(TRACK[0], 0.33, z), 0.034), Finish::Iron, 0.0, 6.0, 2);
    }
    s.pair("tensioner", rod(Vec3::new(TRACK[0] + 0.07, 0.30, 0.55), Vec3::new(TRACK[0] + 0.07, ENDS[0], ENDS[1]), 0.013).with(&rod(Vec3::new(TRACK[0] + 0.07, 0.30, 0.50), Vec3::new(TRACK[0] + 0.07, 0.287, 0.78), 0.021)), Finish::Steel, 0.0, 3.0, 2);
    s.pair("final drive", turned(Vec3::new(0.30, ENDS[0], -ENDS[1]), Vec3::X, &[[0.0, 0.0], [0.0, 0.085], [0.05, 0.088], [0.11, 0.075], [0.13, 0.05], [0.24, 0.05], [0.24, 0.0]], 40).with(&rod(Vec3::new(0.32, ENDS[0], -ENDS[1]), Vec3::new(0.32, 0.56, -0.95), 0.035)), Finish::Iron, 0.0, 14.0, 2);
    // rubber belts that carry the bars: the same loop that the bars run round
    let line: Vec<Vec3> = (0..112).map(|i| { let (y, z, _) = along(LOOP * i as f32 / 112.0); Vec3::new(0.0, y, z) }).collect();
    let n = line.len();
    let mid = Vec3::new(0.0, 0.27, 0.0);
    for (k, x) in [-0.165f32, -0.055, 0.055, 0.165].into_iter().enumerate() {
        let run: Vec<Vec3> = line.iter().map(|p| *p + Vec3::X * (TRACK[0] + x)).collect();
        let half = 0.044;
        s.pair(&format!("belt {k}"), Mesh::sweep(&run, &[[-half, -0.0055], [-half + 0.004, -0.008], [half - 0.004, -0.008], [half, -0.0055], [half, 0.002], [-half, 0.002]].map(Vec2::from), true, true, |i| {
            let t = (run[(i + 1) % n] - run[(i + n - 1) % n]).normalize();
            let u = t.cross(Vec3::X);
            if u.dot(run[i] - mid - Vec3::Z * run[i].z.clamp(-0.96, 0.96)) > 0.0 { u } else { -u }
        }, |_| 1.0), Finish::Rubber, 0.0, 12.0, 0);
    }
}

fn wheel(s: &mut Shop) {
    let r = WHEEL[1];
    for (k, x) in [0.110f32, -0.110].into_iter().enumerate() {
        s.put(&format!("tyre {k}"), Mesh::lathe(&[[-0.048, 0.098], [-0.054, 0.104], [-0.055, 0.128], [-0.050, 0.143], [-0.038, r - 0.001], [-0.02, r], [0.02, r], [0.038, r - 0.001], [0.050, 0.143], [0.055, 0.128], [0.054, 0.104], [0.048, 0.098]].map(Vec2::from), 56).moved(Vec3::X * x), Finish::Rubber, 0.0, 3.0, 0);
        let out = if k == 0 { 1.0 } else { -1.0 };
        let disc = Mesh::lathe(&[[0.048, 0.106], [0.052, 0.103], [0.050, 0.097], [0.030, 0.092], [0.016, 0.084], [0.012, 0.055], [0.020, 0.040], [0.040, 0.034], [0.052, 0.032], [0.056, 0.026], [0.056, 0.0]].map(|p| Vec2::new(p[0] * out, p[1])), 80)
            .drop(|p| { let a = (p.y.atan2(p.z) / (TAU / 6.0)).rem_euclid(1.0) - 0.5; let q = p.y.hypot(p.z); Vec2::new(a * TAU / 6.0 * q, q - 0.069).length() - 0.0105 });
        s.put(&format!("wheel disc {k}"), disc.moved(Vec3::X * x), Finish::Silver, 0.0, 3.0, 0);
        let mut nuts = Mesh::default();
        for i in 0..6 {
            let (n, c) = ((i as f32) / 6.0 * TAU).sin_cos();
            nuts.add(&bolt(Vec3::new(x + 0.017 * out, 0.047 * c, 0.047 * n), Vec3::X * out, 0.0055));
        }
        s.put(&format!("wheel nuts {k}"), nuts, Finish::Steel, 0.0, 0.2, 0);
    }
    s.put("hub", rod(Vec3::X * -0.15, Vec3::X * 0.15, 0.026), Finish::Iron, 0.0, 2.0, 0);
}

fn sprocket(s: &mut Shop) {
    for (k, x) in [0.085f32, -0.085].into_iter().enumerate() {
        let out = if k == 0 { 1.0 } else { -1.0 };
        // eleven rounded teeth
        let rim = Mesh::grid(6, 176, |a, b| {
            let (n, c) = (b * TAU).sin_cos();
            let tooth = 0.150 + 0.028 * ease(-0.35, 0.55, (b * TAU * 11.0).cos());
            let (u, q) = [[-0.014, 0.095], [-0.014, 0.0], [-0.011, -0.003], [0.0, -0.0035], [0.011, -0.003], [0.014, 0.0], [0.014, 0.095]].map(|p: [f32; 2]| (p[0], if p[1] > 0.01 { 0.092 } else { tooth + p[1].min(0.0) * -1.0 }))[(a * 6.0).round() as usize];
            Vec3::new(u, q * c, q * n)
        });
        s.put(&format!("sprocket {k}"), rim.moved(Vec3::X * x), Finish::Black, 0.0, 5.0, 0);
        s.put(&format!("sprocket face {k}"), Mesh::lathe(&[[0.014, 0.098], [0.016, 0.094], [0.012, 0.088], [0.004, 0.080], [0.004, 0.058], [0.018, 0.050], [0.050, 0.046], [0.056, 0.040], [0.056, 0.0]].map(|p| Vec2::new(p[0] * out, p[1])), 72).moved(Vec3::X * x), Finish::Silver, 0.0, 3.0, 0);
        let mut nuts = Mesh::default();
        for i in 0..8 {
            let (n, c) = (i as f32 / 8.0 * TAU).sin_cos();
            nuts.add(&bolt(Vec3::new(x + 0.006 * out, 0.069 * c, 0.069 * n), Vec3::X * out, 0.0060));
        }
        s.put(&format!("sprocket bolts {k}"), nuts, Finish::Steel, 0.0, 0.3, 0);
    }
    s.put("sprocket hub", rod(Vec3::X * -0.10, Vec3::X * 0.10, 0.045), Finish::Iron, 0.0, 4.0, 0);
}

fn cleat(s: &mut Shop) {
    let w = TRACK[1];
    // a pressed bar: a flat foot on the belts and an edge that bites, cut away between the teeth
    let bar = Mesh::sweep(&[Vec3::X * -w, Vec3::X * -w * 0.98, Vec3::X * w * 0.98, Vec3::X * w], &[[-0.034, 0.000], [-0.034, -0.004], [-0.011, -0.007], [-0.0045, -0.018], [0.0045, -0.018], [0.011, -0.007], [0.034, -0.004], [0.034, 0.000]].map(Vec2::from), true, false, |_| Vec3::Y, |t| if t <= 0.0 || t >= 1.0 { 0.9 } else { 1.0 });
    s.put("bar", bar, Finish::Alloy, 0.0, 1.2, 0);
    let mut teeth = Mesh::default();
    let mut bolts = Mesh::default();
    for i in 0..4 {
        let x = -0.165 + 0.110 * i as f32;
        teeth.add(&brick(Vec3::ZERO, [0.036, 0.011, 0.0042], 0.002).map(|p| Vec3::new(p.x * (1.0 - 0.28 * ease(0.0, -0.011, p.y)), p.y, p.z)).moved(Vec3::new(x, -0.025, 0.0)));
        for z in [-0.022f32, 0.022] {
            bolts.add(&turned(Vec3::new(x, -0.0035, z), Vec3::NEG_Y, &[[0.0, 0.0055], [0.004, 0.005], [0.0045, 0.0]], 6));
        }
        bolts.add(&brick(Vec3::new(x, 0.0145, 0.0), [0.040, 0.0022, 0.030], 0.002));
    }
    s.put("teeth", teeth, Finish::Steel, 0.0, 0.4, 0);
    s.put("bar bolts", bolts, Finish::Steel, 0.0, 0.2, 0);
}

fn helm(s: &mut Shop) {
    let [r, g] = RIM;
    let ring: Vec<Vec3> = (0..120).map(|i| { let (k, c) = (i as f32 / 120.0 * TAU).sin_cos(); Vec3::new(r * k, r * c, 0.0) }).collect();
    let mut m = Mesh::sweep(&ring, &ellipse(g, g * 1.05, 18), true, true, |_| Vec3::Z, |t| 1.0 + 0.05 * (t * TAU * 24.0).cos().max(0.0));
    for a in [0.0f32, TAU / 3.0, 2.0 * TAU / 3.0] {
        let d = Quat::from_rotation_z(a) * Vec3::NEG_Y;
        let l = path(&[d * 0.030 + Vec3::Z * 0.022, d * 0.090 + Vec3::Z * 0.014, d * (r - 0.004)], 0.008);
        m.add(&Mesh::sweep(&l, &ellipse(0.0165, 0.0050, 14), true, false, |_| Vec3::Z, |t| 1.0 - 0.25 * (t * PI).sin()));
    }
    s.put("steering wheel", m, Finish::Leather, 0.0, 2.0, 1);
    s.put("horn", turned(Vec3::Z * 0.034, Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.040], [0.010, 0.046], [0.022, 0.044], [0.030, 0.032], [0.033, 0.0]], 40), Finish::Black, 0.0, 0.5, 1);
    s.put("horn ring", bead(&(0..48).map(|i| { let (k, c) = (i as f32 / 48.0 * TAU).sin_cos(); Vec3::new(0.030 * k, 0.030 * c, 0.003) }).collect::<Vec<_>>(), 0.0014, 0.0014, true), Finish::Chrome, 0.0, 0.0, 1);
}

fn stick(s: &mut Shop) {
    s.put("stick shaft", rod(Vec3::Y * 0.0, Vec3::Y * 0.05, 0.0065), Finish::Chrome, 0.0, 0.2, 1);
    // a grip with a waist and a head that carries the keys
    let l: Vec<Vec3> = (0..=30).map(|i| Vec3::Y * (0.035 + (STICK_LONG - 0.035) * i as f32 / 30.0)).collect();
    s.put("stick grip", Mesh::sweep(&l, &ellipse(1.0, 1.12, 24), true, false, |_| Vec3::Z, |t| glide(&[[0.0, 0.0145], [0.10, 0.0195], [0.35, 0.0165], [0.62, 0.0170], [0.82, 0.0215], [0.95, 0.0205], [1.0, 0.0140]], t)), Finish::Rubber, 0.0, 0.3, 1);
    let top = Vec3::Y * STICK_LONG;
    s.put("stick keys", blob(Vec3::new(0.0058, 0.0040, 0.0058)).moved(top + Vec3::new(0.007, 0.0, -0.002)).with(&blob(Vec3::new(0.0058, 0.0040, 0.0058)).moved(top + Vec3::new(-0.007, 0.0, -0.002))), Finish::Amber, 0.0, 0.0, 1);
}

fn wiper(s: &mut Shop) {
    s.put("wiper boss", turned(Vec3::Z * -0.006, Vec3::Z, &[[0.0, 0.016], [0.016, 0.015], [0.022, 0.010], [0.023, 0.0]], 24), Finish::Black, 0.0, 0.1, 0);
    let arm = path(&[Vec3::new(0.0, 0.0, 0.014), Vec3::new(0.0, 0.05, 0.022), Vec3::new(0.0, 0.18, 0.030), Vec3::new(0.0, 0.30, 0.026)], 0.01);
    s.put("wiper arm", Mesh::sweep(&arm, &ellipse(0.0062, 0.0026, 12), true, false, |_| Vec3::Z, |t| 1.25 - 0.55 * t), Finish::Black, 0.0, 0.2, 0);
    s.put("wiper spring", crate::kit::coil(Vec3::new(0.0, 0.045, 0.014), Vec3::new(0.0, 0.10, 0.018), 0.0042, 0.0010, 11.0), Finish::Steel, 0.0, 0.05, 0);
    let bow = |y0: f32, y1: f32, z: f32| path(&[Vec3::new(0.0, y0, 0.008), Vec3::new(0.0, y0 + (y1 - y0) * 0.25, z), Vec3::new(0.0, y0 + (y1 - y0) * 0.75, z), Vec3::new(0.0, y1, 0.008)], 0.01);
    s.put("wiper bow", Mesh::tube(&bow(0.115, 0.485, 0.021), 0.0024, 10).with(&Mesh::tube(&bow(0.085, 0.215, 0.013), 0.0020, 8)).with(&Mesh::tube(&bow(0.385, 0.515, 0.013), 0.0020, 8)), Finish::Black, 0.0, 0.2, 0);
    s.put("wiper blade", brick(Vec3::new(0.0, 0.30, 0.0055), [0.0034, 0.235, 0.0022], 0.0016).with(&brick(Vec3::new(0.0, 0.30, 0.0015), [0.0011, 0.235, 0.0035], 0.0009)), Finish::Rubber, 0.0, 0.1, 0);
}

fn frame(s: &mut Shop) {
    // two box arms that draw together, tied by tubes, eyes at both ends
    let arm = |k: f32| {
        let l = path(&[Vec3::new(0.215 * k, 0.0, 0.0), Vec3::new(0.225 * k, -0.012, 0.25), Vec3::new(0.225 * k, 0.0, 0.50), Vec3::new(0.205 * k, 0.0, FRAME - 0.02)], 0.03);
        Mesh::sweep(&l, &[[-0.020, -0.034], [-0.016, -0.038], [0.016, -0.038], [0.020, -0.034], [0.020, 0.034], [0.016, 0.038], [-0.016, 0.038], [-0.020, 0.034]].map(Vec2::from), true, false, |_| Vec3::Y, |t| 0.82 + 0.40 * (t * PI).sin())
    };
    s.put("push arms", arm(1.0).with(&arm(-1.0)), Finish::Third, 0.0, 30.0, 0);
    let across = |z: f32, y: f32, r: f32| rod(Vec3::new(-0.22, y, z), Vec3::new(0.22, y, z), r);
    s.put("frame tubes", across(0.30, 0.0, 0.028).with(&across(0.66, 0.0, 0.022)).with(&across(0.0, 0.0, 0.024)), Finish::Black, 0.0, 9.0, 0);
    let ear = |x: f32| Mesh::plate(&[[-0.028, 0.37], [0.060, 0.40], [0.066, 0.43], [0.060, 0.46], [-0.028, 0.49]].map(|p| Vec3::new(x, p[0], p[1]))).thick(0.010);
    s.put("lift ears", ear(0.040).with(&ear(-0.030)).with(&across(0.43, -0.012, 0.024)), Finish::Black, 0.0, 3.0, 0);
    for k in [1.0f32, -1.0] {
        s.put(&format!("frame eye {k}"), eye(0.040, 0.055).moved(Vec3::new(0.205 * k, 0.0, FRAME)).with(&eye(0.036, 0.05).moved(Vec3::new(0.215 * k, 0.0, 0.0))), Finish::Iron, 0.0, 2.0, 0);
        s.put(&format!("tilt ear {k}"), brick(Vec3::new(0.235 * k, 0.02, 0.44), [0.026, 0.020, 0.030], 0.006), Finish::Black, 0.0, 1.0, 0);
    }
}

/// The blade's face: how far ahead it is at height `y`, `x` from the middle.
fn board(x: f32, y: f32) -> f32 {
    glide(&[[0.02, 0.190], [0.06, 0.145], [0.13, 0.085], [0.24, 0.040], [0.38, 0.030], [0.52, 0.055], [0.64, 0.110], [0.74, 0.175], [0.80, 0.215]], y) + 0.085 * ease(0.70, 1.175, x.abs()).powf(1.5)
}

fn blade(s: &mut Shop) {
    let half = 1.175f32;
    let high = |x: f32| 0.775 - 0.055 * ease(0.60, 1.1, x.abs());
    let face = Mesh::grid(48, 96, |a, b| {
        let x = half * (2.0 * b - 1.0);
        let y = 0.075 + (high(x) - 0.075) * a;
        Vec3::new(x, y, board(x, y))
    });
    s.put("mouldboard", face.thick(0.010), Finish::Third, 0.008, 95.0, 0);
    // rolled top, cutting edge in three lengths with countersunk bolts, corner bits
    let top: Vec<Vec3> = (0..=80).map(|i| { let x = half * (i as f32 / 40.0 - 1.0); let y = high(x); Vec3::new(x, y, board(x, y) - 0.005) }).collect();
    s.put("blade top tube", bead(&top, 0.017, 0.017, false), Finish::Third, 0.0, 9.0, 0);
    let strip = |a: f32, b: f32| Mesh::grid(6, 24, move |u, v| {
        let x = a + (b - a) * v;
        let y = 0.008 + 0.095 * u;
        Vec3::new(x, y, board(x, y) + 0.004)
    }).thick(0.014);
    let mut edge = strip(-1.165, -0.396);
    edge.add(&strip(-0.390, 0.390)).add(&strip(0.396, 1.165));
    s.put("cutting edge", edge, Finish::Steel, 0.0, 24.0, 0);
    let mut bolts = Mesh::default();
    for i in 0..18 {
        let x = -1.11 + 2.22 * i as f32 / 17.0;
        bolts.add(&turned(Vec3::new(x, 0.072, board(x, 0.072) + 0.004), Vec3::new(0.0, 0.62, 0.78), &[[0.0, 0.0125], [0.003, 0.011], [0.0035, 0.006], [0.0015, 0.0055], [0.0015, 0.0]], 20));
    }
    s.put("edge bolts", bolts, Finish::Iron, 0.0, 1.0, 0);
    // ribs behind it, and two beams across them
    let rib = |x: f32| Mesh::grid(20, 1, |a, b| {
        let y = 0.07 + (high(x) - 0.10) * a;
        let front = board(x, y) - 0.008;
        let back = glide(&[[0.07, 0.03], [0.18, -0.085], [0.48, -0.075], [0.62, -0.01], [0.76, 0.10]], y).min(front - 0.012);
        Vec3::new(x, y, front + (back - front) * b)
    }).thick(0.012);
    let mut ribs = Mesh::default();
    for x in [-1.10f32, -0.80, -0.50, -0.25, 0.0, 0.25, 0.50, 0.80, 1.10] {
        ribs.add(&rib(x));
    }
    s.put("blade ribs", ribs, Finish::Third, 0.0, 30.0, 0);
    for (n, y, z, x) in [("low", 0.215, -0.045, 1.13), ("high", 0.455, -0.030, 1.08)] {
        s.put(&format!("blade beam {n}"), brick(Vec3::new(0.0, y, z), [x, 0.036, 0.036], 0.010), Finish::Third, 0.0, 22.0, 0);
    }
    for k in [1.0f32, -1.0] {
        s.put(&format!("frame lug {k}"), brick(Vec3::new(0.248 * k, HOLDS.y, -0.075), [0.010, 0.050, 0.055], 0.006).with(&brick(Vec3::new(0.162 * k, HOLDS.y, -0.075), [0.010, 0.050, 0.055], 0.006)), Finish::Black, 0.0, 3.0, 0);
        s.put(&format!("tilt lug {k}"), brick(Vec3::new(TILT[1].x * k, TILT[1].y, -0.055), [0.034, 0.035, 0.024], 0.006), Finish::Black, 0.0, 1.0, 0);
        // end plates, and wands at the corners so the driver sees where the blade ends
        let end = Mesh::grid(20, 2, |a, b| {
            let y = 0.045 + (high(half) - 0.045) * a;
            Vec3::new(half * k, y, board(half, y) - 0.02 + b * (0.02 + 0.050 * (1.0 - (y / 0.76).powi(3))))
        });
        s.put(&format!("end plate {k}"), end.thick(0.010), Finish::Third, 0.0, 5.0, 0);
        let foot = Vec3::new(1.12 * k, high(1.12) - 0.03, board(1.12, 0.70) - 0.030);
        s.put(&format!("wand {k}"), turned(foot, Vec3::Y, &[[0.0, 0.0], [0.0, 0.011], [0.07, 0.010], [0.075, 0.0062], [0.43, 0.0045], [0.432, 0.0]], 14), Finish::Black, 0.0, 0.3, 0);
        s.put(&format!("wand tip {k}"), turned(foot + Vec3::Y * 0.415, Vec3::Y, &[[0.0, 0.0], [0.0, 0.0085], [0.003, 0.011], [0.072, 0.011], [0.078, 0.007], [0.079, 0.0]], 18), Finish::GlowAmber, 0.0, 0.1, 0);
        // skid shoes
        s.put(&format!("shoe {k}"), hump([-0.10, 0.06], 0.02, 10, |z| [0.045, 0.004 + 0.02 * ease(0.03, 0.06, z), 0.030, 0.010]).moved(Vec3::new(0.62 * k, 0.0, 0.0)).with(&rod(Vec3::new(0.62 * k, 0.02, -0.03), Vec3::new(0.62 * k, 0.24, -0.045), 0.018)), Finish::Iron, 0.0, 6.0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds<'a>(p: impl Iterator<Item = &'a Piece>) -> (Vec3, Vec3) {
        p.flat_map(|p| &p.mesh.points).fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)))
    }

    #[test]
    fn its_rams_reach() {
        for i in 0..=10 {
            let o = Pose { blade: 0.02 + 0.05 * i as f32, ..Pose::default() };
            let at = stand(&o);
            let of = |g: Group| at.iter().filter(move |(k, _)| *k == g).map(|(_, a)| Vec3::from(a.translation));
            for (a, b) in of(Group::Barrel).zip(of(Group::Ram)) {
                let d = a.distance(b);
                assert!(d > 0.36 && d < 0.67, "{i}: {a} to {b} is {d}");
            }
        }
    }

    #[test]
    fn it_is_whole_and_no_larger_than_it_should_be() {
        let d = Duffel::new();
        for (n, g) in [("hull", &d.hull), ("blade", &d.blade), ("frame", &d.frame), ("barrel", &d.barrel), ("ram", &d.ram), ("wheel", &d.wheel), ("sprocket", &d.sprocket), ("cleat", &d.cleat), ("helm", &d.helm), ("stick", &d.stick), ("wiper", &d.wiper), ("seat", &d.seat), ("pedal", &d.pedal), ("rotor", &d.rotor)] {
            let tris: usize = g.iter().map(|p| p.mesh.tris.len()).sum();
            let (l, h) = bounds(g.iter());
            println!("{n}: {tris} triangles, {l:.3} to {h:.3}");
            for p in g {
                assert!(!p.mesh.tris.is_empty() && p.mesh.points.iter().all(|q| q.is_finite()), "{n}: {}", p.name);
            }
        }
        let (l, h) = bounds(d.hull.iter().filter(|p| !p.name.starts_with("aerial") && !p.name.starts_with("mirror")));
        assert!(h.x < 0.84 && l.z > -1.56 && h.z < 1.34 && h.y < 2.09 && l.y > 0.03, "{l} {h}");
        // whoever sits there has room for the head
        let lining = bounds(d.hull.iter().filter(|p| p.name == "roof lining")).0.y;
        assert!(lining - SEAT.y > 1.02, "{}", lining - SEAT.y);
    }
}
