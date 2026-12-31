//! Eyes in their sockets: the ball, the lids that lie on it, and the lashes.
//!
//! The ball itself is one of ours, from `foreplay-eyes`, with the iris and
//! pupil of the animal.

use crate::coat::{noise, smooth};
use crate::flesh::{Around, Body, Vertex, field, lie, slope};
use crate::gait::Pose;
use crate::jaws::{ALONG, Apart};
use crate::sight::{Lids, Opening, RING};
use crate::slits::Own;
use crate::plan::{Plan, bone, dice};
use crate::wing::Clay;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};
use std::ops::Range;

/// One eye of an animal at rest. It turns with the head.
#[derive(Clone, Debug)]
pub struct Eyeball {
    pub who: AnimalEye,
    /// The bone it sits on.
    pub bone: usize,
    pub at: Vec3,
    /// Where it looks, and which way is up for it.
    pub gaze: Vec3,
    pub up: Vec3,
    pub radius: f32,
    /// Its triangles in [`Body::indices`]: a plain dark ball, for whoever
    /// draws the eye without `foreplay_eyes`.
    pub indices: Range<usize>,
}

impl Eyeball {
    /// Middle, and the turn from the eye's own axes (z the gaze, y up) to the
    /// world, in this pose.
    pub fn posed(&self, rest: &[Vec3], pose: &Pose) -> (Vec3, Quat) {
        let (turn, start) = pose.joints[self.bone];
        let x = self.up.cross(self.gaze).normalize();
        let y = self.gaze.cross(x);
        let own = Quat::from_mat3(&bevy_math::Mat3::from_cols(x, y, self.gaze));
        (
            start + turn * (self.at - rest[self.bone]),
            (turn * own).normalize(),
        )
    }
}

/// The slit between the lids, as angles from the gaze.
struct Slit {
    up: f32,
    low: f32,
    /// Its two corners, the one at the nose first.
    ends: [f32; 2],
    /// How far it is turned from the line of the face to the level.
    level: f32,
    /// How far the bare dark skin runs out: all round, and from each corner.
    dark: [f32; 3],
    /// How far the skin of the head stays out of the way of the lids, in eye
    /// radii.
    dive: f32,
    /// How far they reach over the head. On a fine skin, whose coat then runs
    /// up to the slit without a seam, short; a coarse one needs `REACH`.
    reach: f32,
    /// From where on their outer edge sinks into the coat.
    sink: f32,
    /// How far the lids reach over the head on the side of the nose, where it
    /// falls away, as a share of the rest.
    nose: f32,
    /// How far they lie over it, in eye radii: more over a head of coarser
    /// make.
    lift: f32,
    /// By which part of its reach it has come up to the head.
    rise: f32,
    /// How far their edge stands off the ball, in eye radii.
    thick: f32,
    /// How much of the dark skin is quite dark, before it runs out.
    sharp: f32,
    /// How deep the fold is where the upper one slides under the brow.
    fold: f32,
    /// How deep the creases are that run round the lids further out.
    crease: f32,
    /// Bare skin of the lids, and the third lid in the corner at the nose.
    skin: Vec3,
    haw: Option<Vec3>,
    /// The slit itself, where it was traced on a photograph: its corners
    /// towards the nose and up from the middle of the ball, in eye radii.
    traced: Option<&'static [[f32; 2]]>,
}

/// How far a place is from the edge of a traced shape, less than nothing
/// inside it.
fn from_edge(shape: &[[f32; 2]], q: Vec2) -> f32 {
    let (mut near, mut inside) = (f32::MAX, false);
    for (i, &a) in shape.iter().enumerate() {
        let (a, b) = (Vec2::from(a), Vec2::from(shape[(i + 1) % shape.len()]));
        let way = b - a;
        let t = ((q - a).dot(way) / way.length_squared()).clamp(0.0, 1.0);
        near = near.min(q.distance(a + way * t));
        if (a.y > q.y) != (b.y > q.y) && q.x < a.x + way.x * (q.y - a.y) / way.y {
            inside = !inside;
        }
    }
    if inside { -near } else { near }
}

/// A giraffe's eye, traced on a photograph from the side: what the lids leave
/// open, and the bare black skin round them.
const GIRAFFE_SLIT: [[f32; 2]; 13] = [
    [0.90, 0.53], [0.66, 0.53], [0.40, 0.49], [0.05, 0.44], [-0.27, 0.40], [-0.62, 0.34], [-0.88, 0.22],
    [-0.84, 0.02], [-0.54, -0.28], [-0.04, -0.41], [0.40, -0.29], [0.72, -0.04], [0.88, 0.26],
];
/// A horse's, after a photograph and plate 21 of Ellenberger, Baum and Dittrich:
/// highest on the side of the nose, from where the upper lid falls away to the
/// outer corner, with the inner corner drawn out and low. Many short steps, or
/// the lid would show its corners.
const HORSE_SLIT: [[f32; 2]; 60] = [
    [1.331, -0.215], [1.219, -0.145], [1.118, -0.071], [1.028, 0.006], [0.949, 0.087], [0.881, 0.172],
    [0.811, 0.252], [0.737, 0.328], [0.660, 0.398], [0.580, 0.463], [0.499, 0.517], [0.416, 0.561],
    [0.333, 0.594], [0.247, 0.616], [0.161, 0.629], [0.074, 0.633], [-0.015, 0.627], [-0.105, 0.613],
    [-0.195, 0.589], [-0.285, 0.558], [-0.375, 0.519], [-0.465, 0.471], [-0.552, 0.414], [-0.637, 0.348],
    [-0.720, 0.273], [-0.800, 0.188], [-0.875, 0.108], [-0.945, 0.033], [-1.010, -0.038], [-1.070, -0.103],
    [-1.092, -0.161], [-1.077, -0.214], [-1.025, -0.260], [-0.935, -0.300], [-0.845, -0.341], [-0.755, -0.384],
    [-0.665, -0.427], [-0.575, -0.472], [-0.484, -0.511], [-0.391, -0.544], [-0.298, -0.570], [-0.203, -0.590],
    [-0.105, -0.602], [-0.005, -0.606], [0.098, -0.601], [0.203, -0.589], [0.306, -0.572], [0.409, -0.551],
    [0.510, -0.525], [0.610, -0.495], [0.709, -0.469], [0.808, -0.448], [0.906, -0.431], [1.004, -0.419],
    [1.099, -0.404], [1.191, -0.388], [1.281, -0.370], [1.369, -0.350], [1.406, -0.318], [1.394, -0.272],
];
const GIRAFFE_BARE: [[f32; 2]; 17] = [
    [2.08, 0.08], [1.67, 0.34], [1.28, 0.44], [0.92, 0.60], [0.66, 0.57], [0.40, 0.52], [0.05, 0.47], [-0.27, 0.43],
    [-0.93, 0.47], [-1.70, 0.54], [-1.73, 0.36], [-1.37, 0.0], [-0.93, -0.33], [-0.49, -0.58], [-0.04, -0.66],
    [0.40, -0.58], [0.95, -0.33],
];

/// A gazelle's eye, traced on a photograph from three quarters ahead; its height
/// is set where it looks right on the round lid from the same camera.
const GAZELLE_SLIT: [[f32; 2]; 28] = [
    [0.99, -0.07], [0.94, 0.02], [0.84, 0.10], [0.73, 0.15], [0.62, 0.20], [0.48, 0.22], [0.33, 0.23],
    [0.15, 0.23], [-0.03, 0.21], [-0.22, 0.19], [-0.40, 0.16], [-0.59, 0.14], [-0.76, 0.10], [-0.90, 0.05],
    [-0.95, -0.03], [-0.86, -0.12], [-0.72, -0.20], [-0.62, -0.29], [-0.50, -0.38], [-0.32, -0.44], [-0.13, -0.48],
    [0.04, -0.48], [0.21, -0.46], [0.38, -0.41], [0.53, -0.35], [0.66, -0.28], [0.78, -0.22], [0.92, -0.14],
];
const GAZELLE_BARE: [[f32; 2]; 16] = [
    [1.28, -0.20], [0.96, 0.07], [0.84, 0.23], [0.51, 0.34], [0.08, 0.37], [-0.50, 0.37], [-1.00, 0.31],
    [-1.15, 0.10], [-1.08, -0.12], [-0.97, -0.31], [-0.59, -0.45], [-0.23, -0.57], [0.22, -0.59], [0.58, -0.50],
    [0.69, -0.63], [1.03, -0.45],
];

/// A spotted hyena's eye, traced in the same way on a photograph from ahead.
const HYENA_SLIT: [[f32; 2]; 14] = [
    [0.98, -0.20], [0.94, 0.16], [0.84, 0.34], [0.71, 0.42], [0.46, 0.42], [0.09, 0.34], [-0.12, 0.24],
    [-0.29, 0.08], [-0.20, -0.04], [-0.03, -0.19], [0.16, -0.29], [0.41, -0.34], [0.67, -0.31], [0.87, -0.26],
];
/// Black skin all round it, and on the lower lid a blue grey band that runs
/// out to the corner at the nose.
const HYENA_BARE: [[f32; 2]; 16] = [
    [1.40, -0.40], [1.02, 0.00], [0.92, 0.35], [0.70, 0.52], [0.40, 0.53], [-0.01, 0.45], [-0.33, 0.30],
    [-0.55, 0.08], [-0.48, -0.18], [-0.30, -0.40], [-0.04, -0.54], [0.26, -0.59], [0.55, -0.55], [0.85, -0.48],
    [1.15, -0.56], [1.36, -0.54],
];
const HYENA_BAND: [[f32; 2]; 16] = [
    [-0.40, 0.06], [-0.50, -0.06], [-0.42, -0.33], [-0.14, -0.56], [0.25, -0.64], [0.54, -0.59], [0.85, -0.50],
    [1.12, -0.60], [1.32, -0.56], [1.30, -0.42], [1.00, -0.36], [0.66, -0.41], [0.39, -0.44], [0.12, -0.38],
    [-0.10, -0.26], [-0.29, -0.08],
];

impl Slit {
    /// `a` is 0 towards the nose, a quarter turn is up.
    fn rim(&self, a: f32) -> f32 {
        let (s, c) = a.sin_cos();
        if let Some(shape) = self.traced {
            let (mut low, mut high) = (0.0, 0.99);
            for _ in 0..12 {
                let mid = 0.5 * (low + high);
                if from_edge(shape, vec2(c, s) * mid) < 0.0 { low = mid } else { high = mid }
            }
            return f32::asin(low);
        }
        let open = if s > 0.0 { self.up } else { self.low };
        // An almond: two arcs that meet in the corners.
        let corner = self.ends[usize::from(c <= 0.0)];
        open + (corner - open) * (1.0 - s.abs()).powf(1.35)
    }

    /// Where the bare skin ends, and where it begins to.
    fn bare(&self, a: f32) -> [f32; 2] {
        let c = a.cos();
        let to = self.dark[1 + usize::from(c <= 0.0)];
        let end = self.dark[0] + (to - self.dark[0]) * c.abs().powi(9);
        [end, self.sharp * end]
    }
}

/// Parts of the lid: its wet rim, how far it reaches over the head, and how
/// far the skin of the head stays out of its way, in eye radii.
const RIM: f32 = 0.20;
const REACH: f32 = 0.85;

/// An eye with lids for a body that is grown another way: a smooth ring from
/// the ball out onto the skin, which goes in under it. All where the body is.
pub(crate) struct Socket<'a> {
    pub who: AnimalEye,
    pub bone: u8,
    pub at: Vec3,
    pub gaze: Vec3,
    pub nose: Vec3,
    pub up: Vec3,
    pub radius: f32,
    /// Share of the ball that is clear, across.
    pub clear: f32,
    /// How far out, on the ball, the lids leave it open: 0 is towards the
    /// nose, a quarter turn is up.
    pub open: &'a dyn Fn(f32) -> f32,
    /// How far a place is from the skin.
    pub skin: &'a dyn Fn(Vec3) -> f32,
    /// The colour of the skin there.
    pub dye: &'a dyn Fn(Vec3) -> Vec3,
    /// How far the lids reach over the skin, and the dark of their edge, in
    /// eye radii.
    pub reach: f32,
    pub dark: f32,
}

impl Socket<'_> {
    pub(crate) fn fit(&self, c: &mut Clay) {
        let (at, gaze, r) = (self.at, self.gaze, self.radius);
        let nose = lie(self.nose, gaze);
        let up = gaze.cross(nose);
        let up = if up.dot(self.up) < 0.0 { -up } else { up };
        let round = |a: f32| nose * a.cos() + up * a.sin();
        let edge = |a: f32| (self.open)(a).min(0.995).asin();
        for v in &mut c.body.vertices {
            let d = v.pos - at;
            let far = d.length();
            if far > 2.2 * r {
                continue;
            }
            let wide = (d.dot(gaze) / far.max(1e-6)).clamp(-1.0, 1.0).acos();
            if wide < edge(d.dot(up).atan2(d.dot(nose))) + 0.6 * self.reach {
                v.pos = at + d * 0.70 * r / far.max(1e-6);
                v.hair = 0.0;
            }
        }
        c.eye(self.who, self.bone, at, [gaze * r, self.nose], self.clear);
        let (across, rows) = (72usize, 18usize);
        let place = |a: f32, v: f32| {
            let s = ((v - RIM) / (1.0 - RIM)).max(0.0);
            let (out, high) = (edge(a) + self.reach * s).sin_cos();
            let d = round(a) * out + gaze * high;
            if v < RIM {
                return at + d * r * (0.95 + 0.12 * v / RIM);
            }
            // Out from the ball to where the skin of the head lies.
            let mut skin = 1.6 * r;
            for _ in 0..24 {
                skin = (skin - 0.8 * (self.skin)(at + d * skin)).max(r);
            }
            let lift = 0.03 - 0.022 * smooth(0.45, 0.85, s) - 0.12 * smooth(0.90, 1.0, s);
            let far = skin + r * lift;
            at + d * (1.07 * r + (far - 1.07 * r) * smooth(0.0, 0.60, s))
        };
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let a = (k % (across + 1)) as f32 / across as f32 * TAU;
                let v = (k / (across + 1)) as f32 / rows as f32;
                let p = place(a, v);
                let s = (v - RIM) / (1.0 - RIM) * self.reach;
                let dark = smooth(self.dark, 0.4 * self.dark, s);
                (p, (self.dye)(p).lerp(vec3(0.010, 0.008, 0.0075), dark))
            })
            .collect();
        let out = |k: usize| (grid[k].0 - at).normalize_or(gaze);
        let held = ([self.bone, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        // The wet edge, then the skin.
        c.sheet(across, 4, &grid, out, [0.14, 0.0], |_| held);
        let from = 4 * (across + 1);
        c.sheet(
            across,
            rows - 4,
            &grid[from..],
            |_| gaze,
            [0.45, 0.0],
            |_| held,
        );
    }
}

/// An eye with lids for a body of coarse sheets: its hide round the eye is
/// taken for a smooth bow, and a finer ring is laid on it, out of the ball.
pub(crate) struct Orbit {
    pub who: AnimalEye,
    pub bone: u8,
    pub at: Vec3,
    /// As long as the ball is thick, and roughly where the nose is.
    pub gaze: Vec3,
    pub nose: Vec3,
    pub clear: f32,
    /// Half the length and height of the opening, in eye radii.
    pub open: Vec2,
    /// Without corners: a plain oval.
    pub oval: bool,
    /// How far the lids reach, and the dark at their edge, in eye radii.
    pub reach: f32,
    pub dark: f32,
    /// The colour of that edge.
    pub edge: Vec3,
}

impl Orbit {
    /// Towards the nose, up, and along the gaze.
    fn axes(&self) -> [Vec3; 3] {
        let gaze = self.gaze.normalize();
        let nose = lie(self.nose, gaze);
        let up = gaze.cross(nose);
        [nose, if up.y < 0.0 { -up } else { up }, gaze]
    }

    /// How far out its lids leave it open, in eye radii.
    fn edge(&self, a: f32) -> f32 {
        if self.oval {
            let (s, c) = a.sin_cos();
            1.0 / (c / self.open.x).hypot(s / self.open.y)
        } else {
            rim(self.open, a)
        }
        .min(0.985)
    }

    /// Makes the eyes of a grown body move of which this is the left one. In the water all
    /// that is round the ball may go along with it, `carried` so far, in eye radii;
    /// some have a `third` lid.
    pub(crate) fn moves(&self, body: &mut Body, carried: f32, third: bool) -> Lids {
        let eye = Opening {
            head: usize::from(self.bone),
            // Sheets are laid in millimetres.
            at: self.at * 0.001,
            axes: self.axes(),
            radius: self.gaze.length() * 0.001,
            edge: &|a| self.edge(a),
            lie: 1.06,
            // The coarse hide beyond the ring stays where it is.
            gives: 0.95 * self.reach,
            parts: RING,
            carried,
            third,
        };
        Lids::put_on(body, &eye)
    }

    pub(crate) fn fit(&self, c: &mut Clay) {
        let r = self.gaze.length();
        let at = self.at;
        let [nose, up, gaze] = self.axes();
        let place = |p: Vec3| {
            let d = (p - at) / r;
            vec3(d.dot(nose), d.dot(up), d.dot(gaze))
        };
        let full = self.open.max_element();
        let near: Vec<(Vec3, Vec3)> = c
            .body
            .vertices
            .iter()
            .filter(|v| v.normal.dot(gaze) > 0.35)
            .map(|v| (place(v.pos), v.colour))
            .filter(|(q, _)| {
                let away = q.truncate().length();
                away > full + 0.30 && away < 3.4 && q.z > -1.2 && q.z < 2.5
            })
            .collect();
        let bow = bow(&near);
        let hide = |q: Vec2| -> (f32, Vec3) {
            let (mut sum, mut all) = (Vec3::ZERO, 1e-9);
            for (p, colour) in &near {
                let w = 1.0 / (p.truncate().distance_squared(q) + 0.004).powi(3);
                sum += *colour * w;
                all += w;
            }
            (bow.map_or(0.6, |b| b.at(q)), sum / all)
        };
        let edge = |a: f32| self.edge(a);
        let level = |q: Vec2| {
            let [_, x, y, xx, xy, yy] = bow.map_or([0.0; 6], |b| b.0);
            let (x, y) = (x + 2.0 * xx * q.x + xy * q.y, y + xy * q.x + 2.0 * yy * q.y);
            (gaze - nose * x - up * y).normalize()
        };
        // Which way the hide lies round the eye, and how it shines.
        let (mut way, mut rough, mut all) = (Vec3::ZERO, 0.0, 1e-9);
        for v in &c.body.vertices {
            let q = place(v.pos);
            let away = q.truncate().length();
            if v.normal.dot(gaze) > 0.35 && away > full + 0.30 && away < 3.4 && q.z.abs() < 2.5 {
                let w = (-0.6 * away * away).exp();
                way += lie(v.grain, gaze) * w;
                rough += v.rough * w;
                all += w;
            }
        }
        let (way, rough) = (lie(way, gaze), rough / all);
        // The coarse hide takes the same bow, and is open under the lids.
        let mut under = vec![false; c.body.vertices.len()];
        for (v, under) in c.body.vertices.iter_mut().zip(&mut under) {
            let q = place(v.pos);
            let (flat, away) = (q.truncate(), q.truncate().length());
            if q.z < -1.6 || q.z > 3.0 || away > 3.4 {
                continue;
            }
            let s = (away - edge(flat.y.atan2(flat.x))) / self.reach;
            *under = s < 0.55;
            let on = smooth(2.6, 1.9, s);
            if on > 0.0 {
                let z = q.z + (hide(flat).0 - q.z) * on;
                v.pos = at + (nose * flat.x + up * flat.y + gaze * z) * r;
                v.normal = v.normal.lerp(level(flat), on).normalize_or(v.normal);
            }
        }
        for t in c.body.indices.chunks_exact_mut(3) {
            if t.iter().any(|i| under[*i as usize]) {
                t.fill(t[0]);
            }
        }
        c.eye(self.who, self.bone, at, [self.gaze, self.nose], self.clear);
        // Past the lids a skirt runs on just under the hide, for its ragged hole.
        let (across, rows, skirt) = (64usize, 16usize, 8usize);
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + skirt + 1))
            .map(|k| {
                let a = (k % (across + 1)) as f32 / across as f32 * TAU - 0.5 * PI;
                let v = (k / (across + 1)) as f32 / rows as f32;
                let round = vec2(a.cos(), a.sin());
                let edge = edge(a);
                let high = (1.0 - edge * edge).sqrt();
                let s = ((v - RIM) / (1.0 - RIM)).max(0.0);
                let (q, z) = if v < RIM {
                    let k = 0.95 + 0.11 * v / RIM;
                    (round * edge * k, high * k)
                } else {
                    let q = round * (1.06 * edge + self.reach * s);
                    let lift = 0.03 - 0.010 * smooth(0.45, 0.85, s) - 0.05 * smooth(0.90, 1.1, s);
                    let near = 1.06 * high;
                    let far = hide(q).0 + lift;
                    (q, near + (far - near) * smooth(0.0, 0.62, s))
                };
                let dark = smooth(self.dark, 0.4 * self.dark, s * self.reach);
                let dye = hide(round * (1.06 * edge + self.reach * s)).1;
                (
                    at + (nose * q.x + up * q.y + gaze * z) * r,
                    dye.lerp(self.edge, dark),
                )
            })
            .collect();
        let out = |k: usize| {
            let a = (k % (across + 1)) as f32 / across as f32 * TAU - 0.5 * PI;
            let away = nose * a.cos() + up * a.sin();
            if k / (across + 1) < 4 {
                gaze + away * 0.5
            } else {
                gaze
            }
        };
        let held = ([self.bone, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        let ring = c.body.vertices.len();
        c.sheet(across, 4, &grid, out, [0.14, 0.0], |_| held);
        let from = 4 * (across + 1);
        let first = c.body.vertices.len();
        c.sheet(
            across,
            rows + skirt - 4,
            &grid[from..],
            |k| out(from + k),
            [0.42, 0.0],
            |_| held,
        );
        // Where the ring closes, both ends take the light alike.
        for row in c.body.vertices[ring..].chunks_exact_mut(across + 1) {
            let n = (row[0].normal + row[across].normal).normalize_or(gaze);
            (row[0].normal, row[across].normal) = (n, n);
        }
        // Further out it takes the light as the hide does.
        for (k, v) in c.body.vertices[first..].iter_mut().enumerate() {
            let s = (k / (across + 1)) as f32 / (rows - 4) as f32;
            let on = smooth(0.35, 0.80, s);
            v.normal = v.normal.lerp(level(place(v.pos).truncate()), on);
            v.normal = v.normal.normalize_or(gaze);
            v.grain = lie(way, v.normal);
            if all > 1e-6 {
                v.rough += (rough - v.rough) * on;
            }
        }
    }
}

/// A bowed sheet: its height over a place.
#[derive(Clone, Copy)]
struct Bow([f32; 6]);

impl Bow {
    fn terms(q: Vec2) -> [f32; 6] {
        [1.0, q.x, q.y, q.x * q.x, q.x * q.y, q.y * q.y]
    }

    fn at(&self, q: Vec2) -> f32 {
        Self::terms(q).iter().zip(self.0).map(|(a, b)| a * b).sum()
    }
}

/// The one that lies closest to these points, those near the middle first.
fn bow(points: &[(Vec3, Vec3)]) -> Option<Bow> {
    if points.len() < 12 {
        return None;
    }
    let mut m = [[0.0f64; 7]; 6];
    for (p, _) in points {
        let t = Bow::terms(p.truncate());
        let w = f64::from((-0.6 * p.truncate().length_squared()).exp());
        for (row, a) in m.iter_mut().zip(t) {
            for (cell, b) in row.iter_mut().zip(t.into_iter().chain([p.z])) {
                *cell += w * f64::from(a) * f64::from(b);
            }
        }
    }
    for i in 0..6 {
        m[i][i] += 1e-6;
        let best = (i..6).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs()))?;
        m.swap(i, best);
        let lead = m[i];
        for (j, row) in m.iter_mut().enumerate() {
            if j != i {
                let k = row[i] / lead[i];
                for (cell, l) in row.iter_mut().zip(lead) {
                    *cell -= k * l;
                }
            }
        }
    }
    let mut out = [0.0; 6];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (m[i][6] / m[i][i]) as f32;
    }
    Some(Bow(out))
}

/// Share of an almond's edge at which `x` of its half length and `y` of its
/// half height lie: 1 on it.
#[must_use]
pub fn almond(x: f32, y: f32) -> f32 {
    (x.abs().powf(1.9) + y.abs().powf(1.45)).powf(1.0 / 1.65)
}

/// How far out the edge of that almond is in the direction `a`.
pub(crate) fn rim(half: Vec2, a: f32) -> f32 {
    let (mut low, mut high) = (0.0f32, 2.0f32);
    for _ in 0..18 {
        let mid = 0.5 * (low + high);
        if almond(mid * a.cos() / half.x, mid * a.sin() / half.y) < 1.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

impl Plan {
    /// Towards the nose, up, and along the gaze of one eye.
    pub(crate) fn eye_axes(&self, side: f32) -> [Vec3; 3] {
        if let Some(own) = Own::of(self) {
            return own.axes(side);
        }
        let gaze = self.look_way(side);
        let b = self.bones[bone::HEAD];
        let nose = lie((b.tail - b.head).normalize(), gaze);
        // The slit lies between the line of the face and the level.
        let nose = lie(nose + vec3(0.0, self.slit().level, 0.0), gaze);
        let up = gaze.cross(nose) * -side;
        [nose, up, gaze]
    }

    pub(crate) fn eye(&self, body: &mut Body, side: f32, fine: f32) {
        let at = self.eyes[usize::from(side < 0.0)];
        let r = self.eye_radius;
        let [nose, up, gaze] = self.eye_axes(side);
        let round = |a: f32| nose * a.cos() + up * a.sin();
        let mut slit = self.slit();
        let male = self.drawn_lids();
        slit.dive += (0.46 - slit.dive).max(0.0) * (1.0 - fine);
        slit.reach += (REACH - slit.reach) * (1.0 - fine);
        let reach = |a: f32| slit.reach * (1.0 + (slit.nose - 1.0) * smooth(-0.3, 0.8, a.cos()));
        // Muscles lift the skin off the plain flesh; the lids end on it there.
        let skin = body.under.len();
        let near: Vec<(Vec3, f32)> = body.vertices[..skin]
            .iter()
            .filter(|v| v.pos.distance(at) < 3.2 * r)
            .map(|v| (v.pos, field(&self.flesh, v.pos)))
            .collect();
        let lift = |p: Vec3| {
            let (sum, all) = near.iter().fold((0.0, 1e-9), |(sum, all), (q, up)| {
                let w = (-q.distance_squared(p) / (0.05 * r * r)).exp();
                (sum + w * up, all + w)
            });
            sum / all
        };
        // The black round a wolf's eye runs out into two slanting points: a long
        // one down along the nose, a thin one back over the cheek.
        let points = |p: Vec3| {
            let cat = self.sight.is_cat();
            if self.name == "giraffe" {
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                // Its two ends run further than they show: hair lies over them.
                let q = vec2(q.x - 0.22 * (q.x.abs() - 0.9).max(0.0) * q.x.signum(), q.y);
                let own = 0.04 * noise(p * 400.0, self.seed + 71);
                return smooth(0.10, 0.0, from_edge(&GIRAFFE_BARE, q) + own);
            }
            if self.name == "gazelle" {
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.05 * noise(p * 500.0, self.seed + 76);
                return smooth(0.17, 0.05, from_edge(&GAZELLE_BARE, q) + own);
            }
            if self.name == "spotted hyena" {
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.05 * noise(p * 500.0, self.seed + 73);
                return smooth(0.20, 0.06, from_edge(&HYENA_BARE, q) + own);
            }
            if self.sight == AnimalEye::Horse {
                // Bare black skin round the lids, thinning out into the coat,
                // and drawn out a little below the corner at the nose.
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.10 * noise(p * 420.0, self.seed + 17);
                let ring = vec2(q.x / 1.48, (q.y + 0.02) / 1.18).length() + own;
                let tear = vec2(q.x - 1.55, 1.3 * (q.y + 0.42)).length() + own;
                return smooth(1.34, 0.90, ring).max(0.9 * smooth(0.58, 0.15, tear)) * 0.94;
            }
            if self.skin.dog.is_some() || !cat && self.sight != AnimalEye::Wolf {
                return 0.0;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            let point = |from: Vec2, to: Vec2, wide: f32| {
                let way = to - from;
                let t = ((q - from).dot(way) / way.length_squared()).clamp(0.0, 1.0);
                let half = 1.45 * wide * (1.0 - t) + 0.05;
                let soft = if male { 0.16 } else { 0.0 };
                smooth(
                    half + 0.07 + soft,
                    half - 0.05 - soft,
                    q.distance(from + way * t),
                )
            };
            if cat {
                // Short and steep at the nose; outside, a line on from the upper lid.
                return point(vec2(0.88, -0.10), vec2(1.62, -0.86), 0.32).max(point(
                    vec2(-0.86, 0.02),
                    vec2(-1.72, -0.22),
                    0.13,
                ));
            }
            if male {
                // A broad dark corner at the nose, and a dark rim that is
                // broadest under the eye and goes over into the fur.
                let ring = vec2(q.x / 1.30, (q.y + 0.20) / 1.18).length();
                // The others have a finer line round the eye.
                // A fox has the two corners only.
                if self.name == "red fox" {
                    return point(vec2(0.74, -0.06), vec2(1.72, -0.55), 0.30).max(point(
                        vec2(-0.85, 0.12),
                        vec2(-1.70, -0.30),
                        0.17,
                    ));
                }
                let k = if self.name == "male grey wolf" { 0.46 } else { 0.55 };
                let own = self.name == "male grey wolf";
                let nose = if own {
                    // The black point drops below the lower rim before it fades into the bridge.
                    point(vec2(0.74, -0.10), vec2(1.52, -1.60), 0.42)
                } else {
                    point(vec2(0.80, -0.22), vec2(2.05, -0.86), 0.56 * k)
                };
                let rim = if own {
                    // Under the eye the black gives way to short pale hair across
                    // a wider band. Keep the midpoint and the wet lid edge.
                    let ring = vec2(q.x / 1.26, (q.y + 0.06) / 1.06).length() / 0.88;
                    let fade = 0.13 * smooth(-0.20, -0.75, q.y);
                    smooth(1.13 + fade, 0.86 - fade, ring)
                } else {
                    smooth(1.13, 0.86, ring / (0.60 + 0.40 * k))
                };
                return nose
                    .max(point(vec2(-0.85, 0.05), vec2(-1.95, -0.12), 0.36 * k))
                    .max(rim);
            }
            point(vec2(0.85, -0.12), vec2(2.35, -0.82), 0.46).max(point(
                vec2(-0.85, 0.08),
                vec2(-2.10, -0.28),
                0.34,
            ))
        };
        // His upper lid goes on past the outer corner in a dark line, level over
        // the cheek. A brown fold runs over it from the inner corner, meets it
        // at its end, and between the two lies pale tan.
        let along = |q: Vec2, line: &[[f32; 2]]| -> (f32, f32) {
            line.windows(2).fold((f32::MAX, 0.0), |near, w| {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let t = ((q - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
                let on = a.lerp(b, t);
                let away = q.distance(on);
                if away < near.0 { (away, on.y) } else { near }
            })
        };
        let brow = |p: Vec3, colour: Vec3| {
            if self.name == "giraffe" {
                // A white upper lid, blue grey round it, and a dark streak from
                // over the inner corner on to the nose.
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.10 * noise(p * 350.0, self.seed + 72);
                let (streak, _) = along(q, &[[1.12, 0.84], [1.55, 0.80], [2.30, 0.62]]);
                let white = (q - vec2(-0.21, 0.76)) / vec2(0.62, 0.27);
                let round = (q - vec2(-0.12, 0.72)) / vec2(1.05, 0.50);
                return colour
                    .lerp(vec3(0.030, 0.019, 0.016), 0.90 * smooth(0.34, 0.14, streak + own))
                    .lerp(vec3(0.43, 0.42, 0.43), 0.80 * smooth(1.15, 0.80, round.length() + own))
                    .lerp(vec3(0.88, 0.86, 0.84), 0.95 * smooth(1.15, 0.80, white.length() + own));
            }
            if self.name == "spotted hyena" {
                // Dark hair round the black skin.
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.12 * noise(p * 260.0, self.seed + 74);
                let near = smooth(0.80, 0.10, from_edge(&HYENA_BARE, q) + own);
                // And a shade that runs on from the inner corner to the nose.
                let shade = ((q - vec2(1.75, 0.15)) / vec2(0.95, 0.62)).length() + 2.0 * own;
                let near = near.max(0.75 * smooth(1.1, 0.35, shade));
                return colour.lerp(vec3(0.050, 0.044, 0.041), 0.62 * near);
            }
            if self.name != "male grey wolf" {
                return colour;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            let own = 0.07 * noise(p * 900.0, self.seed);
            let (fold, high) = along(
                q,
                &[[1.30, 0.48], [0.95, 0.92], [0.27, 1.28], [-0.84, 1.34], [-2.05, 1.14], [-2.95, 0.56]],
            );
            let (wing, low) = along(q, &[[-0.90, 0.42], [-1.55, 0.34], [-2.75, 0.24], [-3.40, 0.05]]);
            let far = smooth(-3.5, -1.6, q.x);
            let tan = smooth(0.06, -0.10, q.y + own - high)
                * smooth(-0.10, 0.06, q.y + own - if q.x < -0.9 { low } else { 0.0 })
                * smooth(-3.0, -1.5, q.x)
                * smooth(1.5, 1.1, q.x);
            let line = smooth(0.20, 0.05, fold + own) * (0.62 + 0.20 * smooth(-0.4, -2.2, q.x));
            // Keep the lash line at the corner, then let the grizzled temple show through.
            let wing = smooth(0.10 + 0.16 * far, 0.02 + 0.08 * far, wing + own)
                * (0.52 + 0.48 * smooth(-2.1, -0.95, q.x));
            colour
                .lerp(vec3(0.430, 0.365, 0.290), 0.74 * tan)
                .lerp(vec3(0.060, 0.040, 0.026), line)
                .lerp(vec3(0.020, 0.014, 0.011), (0.45 + 0.50 * far) * wing)
        };
        // Its hair is short, so that the fold shows.
        let short = |p: Vec3| {
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            let out = vec2((q.x + 0.7) / 2.40, (q.y - 0.10) / 1.10).length();
            let k = smooth(1.25, 0.95, out);
            if self.name == "giraffe" {
                // Next to none on the white lid.
                let on = ((q - vec2(-0.12, 0.72)) / vec2(1.05, 0.50)).length();
                return 1.0 - 0.75 * smooth(1.4, 0.8, on);
            }
            1.0 - if male { 0.30 * k } else { 0.0 }
        };
        // It lies along the lids, from the nose backwards.
        let comb = |p: Vec3, grain: Vec3, normal: Vec3| {
            if !male {
                return grain;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            let away = q.length().max(1e-3);
            let side = if q.y < 0.0 { -1.0 } else { 1.0 };
            let round = (up * q.x - nose * q.y) / away * side;
            let on = smooth(3.4, 1.7, away) * smooth(-0.1, 0.5, q.y - 0.5 * (q.x - 0.7).max(0.0));
            let turn = smooth(-1.2, 0.6, q.x);
            let way = (-nose * (1.0 - 0.6 * turn) + round * turn + up * 0.15 * side).normalize();
            lie(grain.lerp(way, 0.85 * on), normal)
        };
        // His upper lid is big and heavy: a ring of muscle lies in it. It swells
        // out over the ball, hangs forward over its own edge, and folds in
        // a little where it goes in under the brow.
        let heavy = |p: Vec3| -> Vec3 {
            if self.sight == AnimalEye::Horse {
                // The ring muscle swells the upper lid. Over it the skin lies in
                // bows, the first one deep, that run out behind the eye; two
                // slack ones hang under the lower lid.
                let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
                let own = 0.05 * noise(p * 130.0, self.seed + 19);
                let mut high = 0.0;
                for (line, deep, wide) in [
                    (&[[1.45, 0.42], [1.00, 0.88], [0.35, 1.18], [-0.40, 1.12], [-1.10, 0.74], [-1.70, 0.20]][..], 0.090, 0.11),
                    (&[[1.75, 0.95], [1.10, 1.42], [0.35, 1.62], [-0.50, 1.52], [-1.30, 1.10], [-2.00, 0.55]][..], 0.090, 0.13),
                    (&[[1.30, 1.72], [0.45, 1.98], [-0.45, 1.88], [-1.20, 1.52]][..], 0.060, 0.13),
                    (&[[1.40, -0.92], [0.70, -1.08], [0.0, -1.13], [-0.70, -0.98], [-1.25, -0.62]][..], 0.080, 0.10),
                    (&[[1.60, -1.22], [0.80, -1.45], [0.0, -1.48], [-0.75, -1.32]][..], 0.055, 0.12),
                ] {
                    let far = along(q, line).0 + own;
                    let first = Vec2::from(line[0]);
                    let last = Vec2::from(line[line.len() - 1]);
                    let ends = smooth(0.0, 0.7, q.distance(first)) * smooth(0.0, 0.7, q.distance(last));
                    // A sharp valley between two soft rolls.
                    let valley = (-(far / wide).powi(2)).exp();
                    let roll = (-((far - 2.1 * wide) / (1.1 * wide)).powi(2)).exp();
                    high += deep * ends * (0.45 * roll - valley);
                }
                let belly = (-((q - vec2(0.10, 0.88)) / vec2(0.95, 0.26)).length_squared()).exp();
                return gaze * (high + 0.10 * belly) * r;
            }
            if self.name != "male grey wolf" {
                return Vec3::ZERO;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            let (fold, high) = along(
                q,
                &[[1.30, 0.48], [0.95, 0.92], [0.27, 1.28], [-0.84, 1.34], [-2.05, 1.14], [-2.95, 0.56]],
            );
            let ends = smooth(-3.1, -1.6, q.x) * smooth(1.25, 0.05, q.x);
            // 0 at the slit, 1 in the fold.
            let low = if q.x < -0.9 { 0.40 } else { 0.56 * (1.0 - (q.x / 1.45).powi(2)).max(0.0).sqrt() };
            let t = ((q.y - low) / (high - low).max(0.15)).clamp(-0.5, 2.5);
            let belly = smooth(-0.15, 0.30, t) * smooth(1.0, 0.45, t);
            let brow = smooth(1.05, 1.5, t) * smooth(2.5, 1.7, t);
            let hang = smooth(-0.20, 0.10, t) * smooth(0.60, 0.15, t);
            let cut = smooth(0.24, 0.02, fold);
            // Towards the nose the head falls back, so that the corner shows.
            let well = (-((q.x - 1.38) / 0.52).powi(2) - ((q.y + 0.42) / 0.62).powi(2)).exp();
            ((gaze * (0.16 * belly + 0.05 * brow - 0.05 * cut) - up * 0.06 * hang * smooth(0.3, -0.7, q.x)) * ends - gaze * 0.62 * well) * r
        };
        // At the nose a fox has a fold of bare skin, violet grey and damp.
        let fox = self.name == "red fox";
        // The band on a hyena's lower lid.
        let hyena = self.name == "spotted hyena";
        let band = |p: Vec3| {
            if !hyena {
                return 0.0;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            0.60 * smooth(0.05, -0.09, from_edge(&HYENA_BAND, q) + 0.03 * noise(p * 600.0, self.seed + 75))
        };
        let blue = vec3(0.062, 0.068, 0.082);
        // The hollow before the corner at its nose, or the head would hide it.
        let hollow = |p: Vec3| {
            if !hyena {
                return 0.0;
            }
            let q = vec2((p - at).dot(nose), (p - at).dot(up)) / r;
            0.45 * r * smooth(1.0, 0.25, ((q - vec2(1.25, -0.10)) / vec2(1.25, 0.95)).length())
        };
        let corner = if self.name == "gazelle" { vec3(0.052, 0.048, 0.050) } else if fox { vec3(0.040, 0.029, 0.033) } else if hyena { vec3(0.020, 0.018, 0.018) } else { vec3(0.009, 0.007, 0.0065) };
        // The skin of the head goes in under the lids.
        for v in &mut body.vertices[..skin] {
            let bulge = heavy(v.pos);
            v.pos += bulge;
            let d = v.pos - at;
            let high = d.dot(gaze);
            let away = (d - gaze * high).length();
            // Not right through a narrow head to the other cheek.
            if high > -3.5 * r && high < 5.0 * r && away < 4.0 * r {
                let dark = points(v.pos);
                v.grain = comb(v.pos, v.grain, v.normal);
                v.colour = brow(v.pos, v.colour).lerp(corner, dark).lerp(blue, band(v.pos));
                let bare = if fox || hyena || matches!(self.name, "giraffe" | "gazelle") { 1.0 } else { 0.6 };
                v.hair *= (1.0 - bare * dark) * short(v.pos);
            }
            if high < -0.9 * r || high > 4.0 * r || away > 2.6 * r {
                continue;
            }
            let turn = d.dot(up).atan2(d.dot(nose));
            let edge = slit.rim(turn).sin();
            // No hair of its own under a lid: it would come out in the slit.
            let boar = self.name == "boar";
            let out = away / ((edge + reach(turn)) * r);
            // The brow of a boar comes down over the upper lid.
            let over = if boar { smooth(-0.15, 0.30, turn.sin()) } else { 0.0 };
            let bald = if boar {
                [0.66 - 0.20 * over, 0.80 - 0.22 * over]
            } else if self.sight == AnimalEye::Mouse {
                [0.78, 0.90]
            } else {
                [0.86, 1.0]
            };
            let dive = slit.dive - 0.36 * over;
            v.hair *= smooth(bald[0], bald[1], out);
            if boar {
                v.colour *= 0.20 + 0.55 * over + (0.80 - 0.55 * over) * smooth(0.70 - 0.20 * over, 1.20 - 0.30 * over, out);
                // Under a brow this steep it would come up through the lids.
                v.pos -= gaze * 0.75 * r * smooth(0.80 - 0.22 * over, 0.62 - 0.18 * over, out);
            }
            v.pos -= gaze * hollow(v.pos);
            if self.sight == AnimalEye::Horse {
                // It slopes in under the thin skin of the lids, or its cut edge
                // would stand out of them.
                v.pos -= gaze * 0.17 * r * smooth(1.04, 0.80, out);
            }
            // Dark as far as the slit may show it.
            // In front of a squirrel's eye the head stands over its lid, and what
            // is dark beyond the edge would lie as a stain in the white ring.
            let (rim, soft) = if self.sight == AnimalEye::Squirrel {
                (edge - 0.06, 0.05)
            } else {
                (edge + dive, 0.20 - 0.10 * over)
            };
            let seen = smooth(rim + soft, rim, away / r) * (1.0 - 0.92 * over);
            v.colour = v.colour.lerp(Vec3::splat(0.006), seen);
            if away < (edge + dive) * r {
                let out = (d - gaze * high) / away.max(1e-6);
                v.pos = at + out * away.min(0.8 * r) + gaze * (high - 0.35 * r).min(-0.25 * r);
                v.hair = 0.0;
            }
        }

        let head = |pos: Vec3, normal: Vec3| Vertex {
            pos,
            normal,
            colour: vec3(0.012, 0.007, 0.004),
            rough: 0.05,
            hair: 0.0,
            grain: lie(Vec3::NEG_Y, normal),
            loose: 0.0,
            bones: [bone::HEAD as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let n = (20.0 * fine) as usize + 6;
        let first = body.indices.len();
        Self::sheet(body, n * 2, n, false, |u, v| {
            let (a, b) = (u * TAU, (v - 0.5) * PI);
            let d = vec3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos());
            head(at + d * r, d)
        });
        body.eyes.push(Eyeball {
            who: match self.name {
                "male grey wolf" => AnimalEye::WolfMale,
                "coyote" => AnimalEye::Coyote,
                // As dark as an elk's.
                "gazelle" => AnimalEye::Elk,
                "red fox" => AnimalEye::FoxAmber,
                "cartoon fox" => AnimalEye::Fox,
                _ => self.skin.dog.map_or(self.sight, |d| d.iris),
            },
            bone: bone::HEAD,
            at,
            // It looks up from under its brow: the pupil lies close below the
            // upper lid.
            gaze: if male {
                (gaze + up * 0.16).normalize()
            } else {
                gaze
            },
            up,
            radius: r,
            indices: first..body.indices.len(),
        });

        let around = Around::new(&self.flesh, at, 5.0 * r, 2.0 * r);
        // The lid: out of the eye over its wet rim, then back onto the head.
        let place = |a: f32, v: f32| {
            let edge = slit.rim(a);
            if v < RIM {
                let d = round(a) * edge.sin() + gaze * edge.cos();
                return at + d * r * (0.95 + (slit.thick + 0.05) * v / RIM);
            }
            let s = (v - RIM) / (1.0 - RIM);
            let base = at + round(a) * r * ((1.0 + slit.thick) * edge.sin() + reach(a) * s);
            // Where the skin of the head is, straight out from there.
            let mut skin = base + gaze * r;
            let around = around.closer(skin, r);
            // It takes longer to find on a brow as steep as a boar's.
            for _ in 0..if self.name == "boar" { 48 } else { 10 } {
                let lean = around.slope(skin).dot(gaze).max(0.35);
                skin -= gaze * around.field(skin) / lean;
            }
            let far = (skin - base).dot(gaze) - hollow(skin)
                + lift(skin)
                + r * (slit.lift
                    - 0.022 * smooth(0.45, 0.85, s)
                    - (slit.lift + if self.name == "boar" { 0.45 } else { 0.07 }) * smooth(slit.sink, 1.0, s));
            let near = (1.0 + slit.thick) * r * edge.cos();
            // A soft fold where the lid slides under the brow.
            let fold = slit.fold * r * (-((s - 0.30) / 0.06).powi(2)).exp() * a.sin().max(0.0);
            // Creases that follow the slit, broken where the skin is taut.
            let line = |at: f32| (-((s - at) / 0.035).powi(2)).exp();
            let taut = 0.65 + 0.35 * (a * 3.0 + s * 9.0).sin();
            let crease = slit.crease * r * taut * (line(0.24 - 0.10 * a.sin()) + line(0.50) + 0.7 * line(0.68));
            let p = base + gaze * (near + (far - near) * smooth(0.0, slit.rise, s) - fold - crease);
            p + heavy(p) * smooth(0.0, 0.10, s)
        };
        let (n, out) = ((64.0 * fine) as usize + 12, (20.0 * fine) as usize + 6);
        Self::sheet(body, n, out, side < 0.0, |u, v| {
            let a = u * TAU;
            let e = 0.02;
            let pos = place(a, v);
            let du = place(a + e, v) - place(a - e, v);
            let dv = place(a, (v + e).min(1.0)) - place(a, (v - e).max(0.0));
            let normal = du.cross(dv).normalize_or(gaze);
            let out = if v < RIM { pos - at } else { gaze };
            let normal = if normal.dot(out) < 0.0 {
                -normal
            } else {
                normal
            };
            let s = (v - RIM) / (1.0 - RIM);
            // Further out it takes the light just as the head under it does.
            let under = around.slope(pos).normalize_or(normal);
            let normal = normal
                .lerp(under, smooth(0.40, 0.75, s))
                .normalize_or(normal);
            let bare = head(pos, normal);
            let mut skin = self.dress(pos, normal);
            let wolf = self.sight == AnimalEye::Wolf;
            let [end, full] = slit.bare(a);
            let dark = smooth(end, full, s).max(points(pos));
            skin.grain = comb(pos, skin.grain, normal);
            // Its rim stays black, the corner before it does not.
            let lid = if fox { slit.skin.lerp(corner, points(pos) * smooth(0.06, 0.20, s)) } else { slit.skin };
            // Slate grey on the lids of a horse, black only at the wet edge and
            // in the depth of a fold.
            let lid = if self.sight == AnimalEye::Horse {
                let own = 0.8 + 0.4 * noise(pos * 700.0, self.seed + 23);
                lid.lerp(vec3(0.062, 0.053, 0.050) * own, smooth(0.05, 0.30, s))
            } else {
                lid
            };
            skin.colour = brow(pos, skin.colour).lerp(lid, dark).lerp(blue, band(pos) * smooth(0.02, 0.07, s));
            if self.name == "pig" {
                // Mauve where the skin is thinnest, and a tear has dried in a
                // thin line down from the corner at the nose.
                let thin = 0.55 * smooth(0.62, 0.10, s) * self.skin.pale();
                skin.colour = skin.colour.lerp(vec3(0.46, 0.265, 0.270), thin);
                let q = vec2((pos - at).dot(nose), (pos - at).dot(up)) / r;
                let bend = 1.20 - 0.30 * q.y + 0.03 * (q.y * 5.0).sin();
                let tear = smooth(0.13, 0.04, (q.x - bend).abs())
                    * smooth(0.10, -0.05, q.y)
                    * smooth(-1.40, -1.20, q.y);
                // The wet edge itself is plum.
                let edge = 0.8 * smooth(0.10, 0.02, s) * self.skin.pale();
                skin.colour = skin.colour.lerp(vec3(0.130, 0.055, 0.065), edge);
                skin.colour = skin.colour.lerp(vec3(0.085, 0.030, 0.022), 0.95 * tear);
                skin.hair *= 1.0 - 0.8 * tear;
            }
            let boar = self.name == "boar";
            if boar {
                // Black skin shows where the bristles thin out round the eye.
                skin.colour *= 0.20 + 0.80 * smooth(0.40, 0.95, s);
            }
            // Hair begins behind the rim and ends under the coat.
            skin.hair *= if male {
                smooth(0.02, 0.12, s)
            } else if self.sight == AnimalEye::Mouse {
                smooth(0.0, 0.12, s)
            } else if wolf || boar || self.sight == AnimalEye::Lynx {
                smooth(0.04, 0.26, s)
            } else {
                smooth(0.08, 0.45, s)
            };
            skin.hair *= smooth(1.0, 0.95, s);
            skin.hair *= (1.0 - match self.name {
                "giraffe" | "spotted hyena" | "gazelle" => 1.0,
                "house mouse" | "brown rat" => 0.55,
                _ => 0.85,
            } * dark) * short(pos);
            skin.rough += (if fox { 0.42 } else if hyena { 0.80 - 0.20 * band(pos) } else { 0.80 } - skin.rough) * dark;
            // The edge itself is wet.
            let wet = if male { 0.75 } else { 0.16 };
            skin.rough += (wet - skin.rough) * smooth(0.03, -0.02, s);
            (skin.bones, skin.weights) = (bare.bones, bare.weights);
            skin
        });
        if self.name == "pig" {
            self.brow(body, at, gaze, side, fine);
        }
        // The third lid: a soft wet cushion in the corner at the nose.
        if let Some(haw) = slit.haw {
            let mid = slit.ends[0] - 0.06;
            let half = [0.30, 0.34];
            let swell = |u: f32, v: f32| {
                let (a, k) = (u * TAU, v);
                let out = mid + half[0] * k * a.cos();
                let turn = half[1] * k * a.sin();
                let d = (round(turn) * out.sin() + gaze * out.cos()).normalize();
                at + d * r * (0.97 + 0.095 * (1.0 - k * k))
            };
            Self::sheet(body, 20, 8, side < 0.0, |u, v| {
                let pos = swell(u, v);
                let n = (pos - at).normalize();
                let away = swell(u, 1.0) - swell(0.0, 0.0);
                let mut skin = head(pos, (n + away.normalize_or_zero() * 0.5 * v).normalize());
                skin.colour = haw * (1.0 - 0.45 * v);
                skin.rough = 0.13;
                skin
            });
        }
        // Lashes: out from the upper lid, and drooping.
        let (thin, tint) = if self.skin.stock.is_some() {
            // As pale as the hair round the eye, and a little darker.
            let coat = self.dress(at + (gaze + up * 1.6) * r, gaze).colour;
            let pale = if self.skin.sparse() { 1.05 } else { 0.6 };
            (
                0.027,
                // A giraffe's are black whatever the lid is.
                if matches!(self.name, "giraffe" | "gazelle") { vec3(0.045, 0.040, 0.038) } else { coat * pale + vec3(0.004, 0.003, 0.003) },
            )
        } else if self.equine() {
            // Of the coat round them, darker: black on a bay, straw on a pale one.
            let coat = self.dress(at + (gaze + up * 1.6) * r, gaze).colour;
            // Straw is grey here, never rust.
            let dark = Vec3::splat(coat.dot(Vec3::splat(0.33))).lerp(coat, 0.45);
            (0.030, dark * dark * if self.sight == AnimalEye::Horse { 1.9 } else { 0.9 } + vec3(0.006, 0.004, 0.003))
        } else {
            (0.014, vec3(0.012, 0.007, 0.004))
        };
        if self.sight == AnimalEye::Horse {
            self.feelers(body, at, [gaze, nose, up], tint);
        }
        let count = (self.lash()[0] * 46.0 * fine) as u64;
        for i in 0..count {
            let own = |k: u64| dice(self.seed + 31, i * 4 + k) - 0.5;
            let a = 0.35 + 2.45 * (i as f32 + own(0)) / count as f32;
            let root = place(a, RIM * (1.0 + 0.6 * own(1)));
            let long = r * self.lash()[1] * (0.45 + 0.45 * a.sin()) * (1.0 + 0.5 * own(2));
            // A giraffe's hang over the eye like a curtain, a horse's stand out
            // like an awning.
            let horse = self.sight == AnimalEye::Horse;
            let rise = if self.name == "giraffe" { 0.05 } else if horse { 0.22 } else { 0.55 };
            let sag = if horse { 0.26 } else { 0.55 };
            let way = (gaze + round(a) * rise + nose * 0.5 * own(3)).normalize();
            Self::sheet(body, 1, 5, false, |u, v| {
                let bend = Vec3::NEG_Y * sag * v * v;
                let along = (way + bend * 1.6).normalize();
                let half = thin * r * (1.0 - 0.8 * v) * (u * 2.0 - 1.0);
                let pos = root + (way * v + bend) * long + along.cross(gaze) * half;
                let mut hair = head(pos, along.cross(along.cross(gaze)).normalize_or(gaze));
                hair.rough = 0.5;
                hair.colour = tint;
                hair
            });
        }
    }

    /// The long feelers of a horse, a few over the eye and more under it.
    fn feelers(&self, body: &mut Body, at: Vec3, axes: [Vec3; 3], tint: Vec3) {
        let ([gaze, nose, up], r) = (axes, self.eye_radius);
        for i in 0..13u64 {
            let own = |k: u64| dice(self.seed + 37, i * 5 + k) - 0.5;
            let q = if i < 9 {
                vec2(0.95 - 0.21 * i as f32 + 0.20 * own(0), -1.25 - 0.40 * (own(1) + 0.5))
            } else {
                vec2(0.9 - 0.35 * (i - 9) as f32 + 0.2 * own(0), 1.75 + 0.3 * own(1))
            };
            let mut root = at + (nose * q.x + up * q.y + gaze) * r;
            for _ in 0..10 {
                let lean = slope(&self.flesh, root).dot(gaze).max(0.35);
                root -= gaze * field(&self.flesh, root) / lean;
            }
            let long = r * (1.9 + 1.4 * own(2));
            let way = (gaze + up * q.y.signum() * 0.45 + nose * 0.5 * own(3)).normalize();
            Self::sheet(body, 1, 8, false, |u, v| {
                let bend = (Vec3::NEG_Y * (0.40 + 0.3 * own(4)) - nose * (0.22 + 0.5 * own(2))) * v * v;
                let along = (way + bend * 1.6).normalize();
                let half = 0.0085 * r * (1.0 - 0.8 * v) * (u * 2.0 - 1.0);
                Vertex {
                    pos: root + (way * v + bend) * long + along.cross(gaze).normalize_or(up) * half,
                    normal: along.cross(along.cross(gaze)).normalize_or(gaze),
                    colour: tint,
                    rough: 0.5,
                    hair: 0.0,
                    ..self.dress(root, gaze)
                }
            });
        }
    }

    /// The bare, grey patch of fine folds that a pig has over each eye, where
    /// the brow wrinkles under the ear. Finer than the skin of the head can be.
    fn brow(&self, body: &mut Body, at: Vec3, gaze: Vec3, side: f32, fine: f32) {
        let k = self.skin.size;
        // It lies on the brow, whichever way the slit leans.
        let b = self.bones[bone::HEAD];
        let nose = lie((b.tail - b.head).normalize(), gaze);
        let nose = lie(nose + Vec3::Y * 0.78, gaze);
        let up = gaze.cross(nose) * -side;
        let mid = at + (up * 0.044 - nose * 0.012) * k;
        // Its long axis falls to the back.
        let long = (up * 0.76 + nose * 0.65).normalize();
        let short = gaze.cross(long) * side;
        let place = |x: f32, y: f32| {
            let bow = 0.004 * (1.0 - x * x);
            let mut p = mid + (long * (0.033 * x) + short * (0.0140 * y + bow)) * k;
            for _ in 0..8 {
                let lean = slope(&self.flesh, p).dot(gaze).max(0.35);
                p -= gaze * field(&self.flesh, p) / lean;
            }
            let ragged = 0.30 * noise(vec3(x * 5.0, y * 3.0, side), self.seed + 64);
            let edge = smooth(1.0, 0.70, x.hypot(y) + ragged.abs());
            // Folds run across it, bent and forked, no two alike.
            let q = vec3(x * 2.0, y * 0.8, side);
            let wave = 36.0 * x + 4.0 * y + 6.0 * noise(q * 1.1, self.seed + 61);
            let fold = (0.5 + 0.5 * wave.sin()).powf(0.6);
            let deep = 0.75 + 0.5 * noise(q * 2.3 + 4.0, self.seed + 62);
            (p, edge, fold * deep, noise(q * 5.0, self.seed + 63))
        };
        let (nu, nv) = ((170.0 * fine) as usize + 10, (26.0 * fine) as usize + 6);
        let raise = |x: f32, y: f32| {
            let (p, edge, fold, _) = place(x, y);
            p + gaze * k * (-0.0012 + edge * (0.0018 + 0.0012 * fold))
        };
        Self::sheet(body, nu, nv, side < 0.0, |u, v| {
            let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
            // A round patch out of a square one.
            let (x, y) = (x * (1.0 - 0.5 * y * y).sqrt(), y * (1.0 - 0.5 * x * x).sqrt());
            let e = 0.006;
            let (_, edge, fold, stain) = place(x, y);
            let pos = raise(x, y);
            let du = raise(x + e, y) - raise(x - e, y);
            let dv = raise(x, y + e) - raise(x, y - e);
            let normal = du.cross(dv).normalize_or(gaze);
            let normal = if normal.dot(gaze) < 0.0 { -normal } else { normal };
            let mut skin = self.dress(pos, slope(&self.flesh, pos).normalize_or(gaze));
            skin.normal = normal;
            let grey = vec3(0.115, 0.090, 0.085).lerp(vec3(0.44, 0.345, 0.320), fold.min(1.0));
            let show = smooth(0.05, 0.75, edge + 0.25 * stain) * (0.35 + 0.65 * self.skin.pale());
            skin.colour = skin.colour.lerp(grey, 0.42 * show);
            skin.hair *= 1.0 - smooth(0.15, 0.9, edge);
            skin.rough = 0.62;
            skin
        });
    }

    /// How far apart its lids are, all along the slit.
    pub(crate) fn apart(&self) -> Apart {
        if let Some(own) = Own::of(self) {
            return own.apart(self);
        }
        let slit = self.slit();
        let mut apart = [[0.0f32; 2]; ALONG];
        let edge = |i: usize| {
            let a = i as f32 / 256.0 * TAU;
            let (sin, cos) = slit.rim(a).sin_cos();
            vec2((0.5 + 0.5 * sin * a.cos()) * (ALONG - 1) as f32, f32::atan2(sin * a.sin(), cos))
        };
        let mut from = edge(0);
        let corners = [edge(128), from];
        for i in 1..=256 {
            let to = edge(i);
            // Upper half first: from the nose to the outer corner.
            let n = usize::from(i <= 128);
            let (a, b) = if from.x < to.x { (from, to) } else { (to, from) };
            for (k, at) in apart.iter_mut().enumerate() {
                let x = k as f32;
                if (a.x..=b.x).contains(&x) {
                    at[n] = a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x).max(1e-6);
                }
            }
            from = to;
        }
        for (k, at) in apart.iter_mut().enumerate() {
            let x = k as f32;
            if x <= corners[0].x {
                *at = [corners[0].y; 2];
            } else if x >= corners[1].x {
                *at = [corners[1].y; 2];
            }
        }
        apart
    }

    /// The slit of each animal, from photographs.
    fn slit(&self) -> Slit {
        let round = Slit {
            up: 0.86,
            low: 0.84,
            ends: [1.32, 1.20],
            level: 0.70,
            dark: [0.34; 3],
            dive: 0.50,
            reach: REACH,
            sink: 0.88,
            nose: 1.0,
            lift: 0.03,
            rise: 0.50,
            thick: 0.065,
            sharp: 0.18,
            fold: 0.035,
            crease: 0.0,
            skin: self.skin.lid(),
            haw: None,
            traced: None,
        };
        let sight = self.skin.dog.map_or(self.sight, |d| d.iris);
        match (sight, self.name) {
            // A heavy upper lid, against the sand.
            (_, "dromedary") => Slit {
                up: 0.32,
                low: 0.58,
                ends: [1.62, 1.26],
                level: 0.70,
                dark: [0.70, 1.0, 0.75],
                dive: 0.36,
                reach: 0.66,
                sink: 0.58,
                lift: 0.075,
                thick: 0.10,
                sharp: 0.40,
                fold: 0.12,
                crease: 0.03,
                ..round
            },
            // Wide and dark, its inner corner drawn down to the gland.
            (_, "gazelle") => Slit {
                up: 0.45,
                low: 0.62,
                ends: [0.99, 0.95],
                level: 0.50,
                dark: [0.16, 0.20, 0.20],
                traced: Some(&GAZELLE_SLIT),
                dive: 0.36,
                reach: 0.64,
                sink: 0.70,
                thick: 0.10,
                sharp: 0.38,
                fold: 0.10,
                crease: 0.02,
                ..round
            },
            // Long and black-rimmed, half hidden by a heavy upper lid.
            (_, "giraffe") => Slit {
                up: 0.42,
                low: 0.44,
                ends: [0.84, 0.80],
                level: 0.47,
                dark: [0.16, 0.20, 0.20],
                traced: Some(&GIRAFFE_SLIT),
                dive: 0.40,
                thick: 0.095,
                sharp: 0.34,
                fold: 0.11,
                crease: 0.02,
                ..round
            },
            // A long inner corner that runs down into the tear groove, under a
            // straight upper lid.
            (_, "bull elk" | "cow elk" | "red stag") => Slit {
                up: 0.80,
                low: 0.84,
                ends: [1.62, 1.20],
                level: 0.60,
                dark: [0.30, 1.10, 0.50],
                thick: 0.085,
                sharp: 0.30,
                fold: 0.09,
                ..round
            },
            (_, "white-tailed doe" | "white-tailed buck") => Slit {
                up: 0.68,
                low: 0.76,
                ends: [1.62, 1.20],
                level: 0.60,
                dark: [0.34, 1.10, 0.50],
                thick: 0.085,
                sharp: 0.30,
                fold: 0.09,
                ..round
            },
            // The slit points down along the face at the nose, about thirty
            // degrees, and that is what makes the look a calm one. The iris
            // fills it from lid to lid, the upper one cutting off its top;
            // black all round, and a long black corner towards the nose.
            // His lids cut off more of the iris, and lie closer to the level.
            // Rounder and more open than a wolf's, and more level.
            (_, "coyote") => Slit {
                up: 0.68,
                low: 0.80,
                ends: [1.26, 1.13],
                level: 0.52,
                dark: [0.30, 0.38, 0.32],
                dive: 0.36,
                reach: 0.64,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.42,
                fold: 0.04,
                ..round
            },
            // Dark and round, under a level brow, with a black corner that runs
            // down to the nose.
            (_, "spotted hyena") => Slit {
                up: 0.52,
                low: 0.36,
                ends: [0.98, 0.30],
                level: 0.47,
                dark: [0.12, 0.16, 0.14],
                traced: Some(&HYENA_SLIT),
                skin: vec3(0.005, 0.004, 0.004),
                dive: 0.36,
                reach: 0.64,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.42,
                fold: 0.12,
                ..round
            },
            // Half shut: both lids cut the iris, and the corner at the nose
            // hangs low.
            (_, "red fox") => Slit {
                up: 0.46,
                low: 0.45,
                ends: [0.96, 1.14],
                level: 0.50,
                dark: [0.33, 0.52, 0.40],
                dive: 0.36,
                reach: 0.64,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.50,
                fold: 0.10,
                ..round
            },
            // Long and slanting.
            (_, "cartoon fox") => Slit {
                up: 0.73,
                low: 0.75,
                ends: [1.34, 1.16],
                level: 0.56,
                dark: [0.26, 0.34, 0.28],
                dive: 0.36,
                reach: 0.64,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.42,
                fold: 0.04,
                ..round
            },
            (_, "male grey wolf") => Slit {
                up: 0.475,
                low: 0.565,
                ends: [1.38, 1.24],
                level: 0.60,
                dark: [0.27, 0.50, 0.36],
                dive: 0.36,
                reach: 0.66,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.40,
                fold: 0.26,
                ..round
            },
            // Under loose skin: the upper lid hangs over the top of the iris,
            // the lower one sags, and the rims are broad and black.
            (AnimalEye::DogHeavy, _) => Slit {
                up: 0.44,
                low: 0.74,
                ends: [1.24, 1.16],
                level: 0.62,
                dark: [0.70, 0.86, 0.78],
                dive: 0.36,
                reach: 0.60,
                sink: 0.72,
                nose: 1.0,
                lift: 0.03,
                thick: 0.14,
                sharp: 0.36,
                fold: 0.30,
                ..round
            },
            // Of the dogs with standing ears, nearer to a wolf's: almonds that
            // slant, with a black rim.
            (AnimalEye::DogBlue | AnimalEye::DogBrown, _) => Slit {
                up: if sight == AnimalEye::DogBlue { 0.52 } else { 0.58 },
                low: 0.66,
                ends: [1.30, 1.17],
                level: if sight == AnimalEye::DogBlue { 0.30 } else { 0.38 },
                dark: [0.52, 0.74, 0.62],
                dive: 0.36,
                reach: 0.62,
                sink: 0.72,
                nose: 1.0,
                lift: 0.03,
                thick: 0.12,
                sharp: 0.42,
                fold: 0.18,
                ..round
            },
            // Rounder and softer than a wolf's: more of the iris shows, the
            // slit lies all but level, its outer corner a little the higher, and the
            // lower lid is a little loose.
            (_, "dog") => Slit {
                up: 0.62,
                low: 0.68,
                ends: [1.20, 1.12],
                level: 0.45,
                dark: [0.30, 0.42, 0.40],
                dive: 0.36,
                reach: 0.60,
                sink: 0.75,
                nose: 1.0,
                lift: 0.03,
                thick: 0.11,
                sharp: 0.24,
                fold: 0.12,
                ..round
            },
            (AnimalEye::Wolf, _) => Slit {
                up: 0.58,
                low: 0.76,
                ends: [1.30, 1.15],
                level: 0.44,
                dark: [0.38, 0.46, 0.46],
                dive: 0.36,
                reach: 0.62,
                sink: 0.70,
                nose: 1.0,
                lift: 0.03,
                thick: 0.11,
                sharp: 0.45,
                fold: 0.16,
                ..round
            },
            // Nearly round, drawn out to a wet corner at the nose, with a thick
            // edge and a heavy fold over the upper lid.
            (AnimalEye::Cow, _) => Slit {
                up: 0.52,
                low: 0.72,
                ends: [1.36, 1.14],
                level: 0.66,
                dark: [0.24, 0.62, 0.34],
                dive: 0.40,
                reach: 0.66,
                sink: 0.72,
                thick: 0.135,
                fold: 0.085,
                haw: Some(vec3(0.085, 0.038, 0.030) * if self.name == "buffalo" { 0.45 } else { 1.0 }),
                ..round
            },
            // A short slit deep under the brow, with bare pink edges that run on
            // to a long tear corner.
            (AnimalEye::Pig | AnimalEye::Boar, _) => Slit {
                up: if self.name == "boar" { 0.62 } else { 0.38 },
                low: if self.name == "boar" { 0.60 } else { 0.47 },
                ends: if self.name == "boar" { [1.36, 1.10] } else { [1.22, 1.06] },
                level: if self.name == "boar" { 0.52 } else { 0.58 },
                lift: if self.name == "boar" { 0.13 } else { 0.05 },
                dark: if self.name == "boar" { [0.62, 1.00, 0.80] } else { [0.45, 0.85, 0.60] },
                dive: if self.name == "boar" { 0.50 } else { 0.36 },
                reach: if self.name == "boar" { 1.15 } else { 1.70 },
                sink: if self.name == "boar" { 0.88 } else { 0.82 },
                thick: 0.145,
                fold: 0.15,
                crease: if self.name == "boar" { 0.085 } else { 0.13 },
                haw: Some(vec3(0.30, 0.120, 0.095)),
                ..round
            },
            // A horse looks out calmly: a high round upper lid that leaves most
            // of the iris free, a slit nearly level however the head hangs, and
            // broad bare black skin all round.
            (AnimalEye::Horse, _) => Slit {
                up: 0.60,
                low: 0.66,
                ends: [1.40, 1.26],
                traced: Some(&HORSE_SLIT),
                level: 0.84,
                dark: [0.72, 1.05, 0.78],
                dive: 0.36,
                reach: 0.66,
                sink: 0.84,
                thick: 0.085,
                sharp: 0.30,
                fold: 0.12,
                lift: 0.085,
                rise: 0.36,
                crease: 0.055,
                haw: Some(vec3(0.050, 0.028, 0.022)),
                ..round
            },
            // A long almond, nearly level: the upper lid cuts the iris under a
            // deep fold, and the corner at the nose is drawn out and dark.
            (AnimalEye::Zebra, _) => Slit {
                up: 0.43,
                low: 0.62,
                ends: [1.78, 1.24],
                level: 0.54,
                dark: [0.56, 0.95, 0.60],
                dive: 0.36,
                reach: 0.66,
                sink: 0.58,
                thick: 0.085,
                sharp: 0.45,
                fold: 0.095,
                lift: 0.075,
                crease: 0.03,
                haw: Some(vec3(0.050, 0.028, 0.022)),
                ..round
            },
            // The big cats rest the upper lid on the iris. The outer corner lies
            // high; black rims, and a tear line down beside the nose.
            (AnimalEye::Lion | AnimalEye::Lioness, _) => Slit {
                up: if self.sight == AnimalEye::Lioness { 0.42 } else { 0.50 },
                low: if self.sight == AnimalEye::Lioness { 0.58 } else { 0.66 },
                ends: [1.24, 1.02],
                level: 0.50,
                dark: [if self.sight == AnimalEye::Lioness { 0.22 } else { 0.11 }, 0.40, 0.28],
                dive: 0.34,
                reach: 0.66,
                sink: 0.58,
                nose: 1.0,
                lift: 0.075,
                thick: 0.07,
                sharp: 0.45,
                fold: 0.12,
                ..round
            },
            (AnimalEye::Tiger | AnimalEye::WhiteTiger, _) => Slit {
                up: 0.50,
                low: 0.64,
                ends: [1.36, 1.12],
                level: 0.50,
                dark: [0.20, 0.40, 0.28],
                dive: 0.34,
                reach: 0.66,
                sink: 0.58,
                nose: 1.0,
                lift: 0.075,
                thick: 0.07,
                sharp: 0.45,
                fold: 0.12,
                ..round
            },
            (AnimalEye::Leopard, _) => Slit {
                up: 0.29,
                low: 0.52,
                ends: [1.20, 1.04],
                level: 0.58,
                dark: [0.44, 0.58, 0.48],
                dive: 0.34,
                reach: 0.66,
                sink: 0.58,
                nose: 1.0,
                lift: 0.075,
                thick: 0.07,
                sharp: 0.45,
                fold: 0.12,
                ..round
            },
            (AnimalEye::Puma | AnimalEye::Bobcat, _) => Slit {
                up: 0.31,
                low: 0.52,
                ends: [1.36, 1.12],
                level: if self.sight == AnimalEye::Puma { 0.50 } else { 0.65 },
                dark: [0.26, 0.40, 0.28],
                dive: 0.34,
                reach: 0.66,
                sink: 0.58,
                nose: 1.0,
                lift: 0.075,
                thick: 0.07,
                sharp: 0.45,
                fold: 0.12,
                ..round
            },
            // Rounder, with a short black point at the nose.
            (AnimalEye::HouseCat | AnimalEye::CatBlue | AnimalEye::CatGreen | AnimalEye::CatCopper, _) => Slit {
                up: 0.42,
                low: 0.52,
                ends: [1.36, 1.12],
                level: 0.65,
                dark: [0.24, 0.27, 0.19],
                dive: 0.25,
                reach: 0.52,
                sink: 0.58,
                nose: 1.0,
                lift: 0.075,
                thick: 0.07,
                sharp: 0.45,
                fold: 0.12,
                ..round
            },
            // A dark bead in a dark mask: nearly round, with a short point
            // towards the nose and a thin wet edge below.
            (AnimalEye::Raccoon, _) => Slit {
                up: 0.62,
                low: 0.76,
                ends: [1.16, 1.04],
                level: 0.62,
                dark: [0.26, 0.75, 0.34],
                dive: 0.40,
                reach: 0.66,
                sink: 0.74,
                nose: 1.0,
                lift: 0.03,
                thick: 0.085,
                sharp: 0.35,
                fold: 0.08,
                ..round
            },
            // A cat's: the upper lid nearly straight, a black rim as if drawn
            // with a pen, and a black corner that runs down beside the nose.
            (AnimalEye::Lynx, _) => Slit {
                up: 0.22,
                low: 0.50,
                ends: [1.22, 1.12],
                level: 0.70,
                dark: [0.30, 0.16, 0.18],
                dive: 0.28,
                reach: 0.40,
                sink: 0.60,
                nose: 1.0,
                lift: 0.03,
                thick: 0.10,
                sharp: 0.45,
                fold: 0.05,
                ..round
            },
            // Small, deep under the brow, in bare dark skin.
            (AnimalEye::Bear, _) => Slit {
                up: 0.58,
                low: 0.66,
                ends: [1.12, 1.02],
                level: 0.62,
                dark: [0.40, 1.00, 0.62],
                dive: 0.44,
                reach: 0.74,
                sink: 0.80,
                nose: 1.0,
                lift: 0.03,
                thick: 0.10,
                sharp: 0.40,
                fold: 0.14,
                ..round
            },
            // Nearly a ring that shows the whole iris; the corner at the nose
            // is drawn out a little and lies lower. A thin black rim.
            (AnimalEye::Hare, _) => Slit {
                up: 0.86,
                low: 0.90,
                ends: [1.12, 1.03],
                level: 0.10,
                dark: [0.13, 0.26, 0.16],
                dive: 0.36,
                reach: 0.55,
                sink: 0.70,
                nose: 1.0,
                ..round
            },
            // A bead, all pupil, in an almond that points down to the nose. The
            // edge of the lids is dark, and dark short hair stands on it.
            (AnimalEye::Mouse, _) => Slit {
                up: 0.70,
                low: 0.66,
                ends: [1.36, 1.10],
                level: 0.0,
                dark: [0.40, 0.62, 0.48],
                sharp: 0.45,
                skin: vec3(0.016, 0.011, 0.010),
                dive: 0.32,
                reach: 0.42,
                sink: 0.70,
                nose: 1.0,
                ..round
            },
            // Wide open, drawn out to a point in front; the rim is thin and dark.
            (AnimalEye::Squirrel, _) => Slit {
                up: 0.92,
                low: 0.88,
                ends: [1.22, 1.08],
                level: 0.16,
                dark: [0.05, 0.42, 0.22],
                dive: 0.20,
                reach: 0.50,
                sink: 0.72,
                // Its eye lies close behind the ring, with no hollow between.
                rise: 0.20,
                nose: 1.0,
                ..round
            },
            _ => round,
        }
    }

    /// How many lashes and how long, 1 for a horse.
    fn lash(&self) -> [f32; 2] {
        match (self.sight, self.name) {
            // Two thick rows, against the sand.
            (_, "dromedary") => [4.0, 2.1],
            (_, "giraffe") => [4.0, 1.5],
            (AnimalEye::Horse, _) => [5.0, 1.45],
            (AnimalEye::Zebra, _) => [3.0, 1.35],
            (AnimalEye::Deer | AnimalEye::Elk, _) => [0.9, 1.0],
            (AnimalEye::Cow, _) => [2.0, 1.45],
            (AnimalEye::Pig | AnimalEye::Boar, _) => [1.0, 1.75],
            // Short, along the upper lid.
            (AnimalEye::Wolf, _) => [0.8, 0.55],
            _ => [0.0; 2],
        }
    }
}
