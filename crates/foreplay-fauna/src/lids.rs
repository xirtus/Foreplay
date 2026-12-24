//! Eyes in their sockets: the ball, the lids that lie on it, and the lashes.
//!
//! The ball itself is one of ours, from `foreplay-eyes`, with the iris and
//! pupil of the animal.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex, field, lie, slope};
use crate::gait::Pose;
use crate::plan::{Plan, bone, dice};
use bevy_math::{Quat, Vec3, vec3};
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

/// How far from the gaze the rim of the lids is. `a` is 0 towards the nose,
/// a quarter turn is up. A heavy upper lid hangs lower.
fn rim(a: f32, heavy: f32) -> f32 {
    let (s, c) = a.sin_cos();
    let open: f32 = if s > 0.0 {
        0.86 - heavy
    } else {
        0.84 - 0.4 * heavy
    };
    // An almond: two arcs that meet in the corners, the front one drawn out.
    let corner = if c > 0.0 { 1.32 } else { 1.20 };
    let high = s.abs();
    let wide = (1.0 - high).powf(1.35);
    open + (corner - open) * wide
}

/// Parts of the lid: its wet rim, how far it reaches over the head, and how
/// far the skin of the head stays out of its way, in eye radii.
const RIM: f32 = 0.20;
const REACH: f32 = 0.85;
const DIVE: f32 = 0.50;

impl Plan {
    /// Towards the nose, up, and along the gaze of one eye.
    fn eye_axes(&self, side: f32) -> [Vec3; 3] {
        let gaze = self.look_way(side);
        let b = self.bones[bone::HEAD];
        let nose = lie((b.tail - b.head).normalize(), gaze);
        // The slit lies between the line of the face and the level.
        let nose = lie(nose + vec3(0.0, 0.78, 0.0), gaze);
        let up = gaze.cross(nose) * -side;
        [nose, up, gaze]
    }

    pub(crate) fn eye(&self, body: &mut Body, side: f32, fine: f32) {
        let at = self.eyes[usize::from(side < 0.0)];
        let r = self.eye_radius;
        let [nose, up, gaze] = self.eye_axes(side);
        let round = |a: f32| nose * a.cos() + up * a.sin();
        let heavy = if self.name == "dromedary" { 0.44 } else { 0.0 };
        // The skin of the head goes in under the lids.
        let skin = body.under.len();
        for v in &mut body.vertices[..skin] {
            let d = v.pos - at;
            let high = d.dot(gaze);
            let away = (d - gaze * high).length();
            if high < -0.3 * r || d.length() > 3.0 * r {
                continue;
            }
            let edge = rim(d.dot(up).atan2(d.dot(nose)), heavy).sin();
            if away < (edge + DIVE) * r {
                let out = (d - gaze * high) / away.max(1e-6);
                v.pos = at + out * away.min(0.8 * r) - gaze * 0.25 * r;
                v.hair = 0.0;
                v.colour = Vec3::splat(0.01);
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
            who: self.sight,
            bone: bone::HEAD,
            at,
            gaze,
            up,
            radius: r,
            indices: first..body.indices.len(),
        });

        // The lid: out of the eye over its wet rim, then back onto the head.
        let place = |a: f32, v: f32| {
            let edge = rim(a, heavy);
            if v < RIM {
                let d = round(a) * edge.sin() + gaze * edge.cos();
                return at + d * r * (0.99 + 0.075 * v / RIM);
            }
            let s = (v - RIM) / (1.0 - RIM);
            let base = at + round(a) * r * (1.065 * edge.sin() + REACH * s);
            // Where the skin of the head is, straight out from there.
            let mut skin = base + gaze * r;
            for _ in 0..10 {
                let lean = slope(&self.flesh, skin).dot(gaze).max(0.35);
                skin -= gaze * field(&self.flesh, skin) / lean;
            }
            let far = (skin - base).dot(gaze) + r * (0.03 - 0.12 * smooth(0.88, 1.0, s));
            let near = 1.065 * r * edge.cos();
            // A soft fold where the lid slides under the brow.
            let fold = 0.035 * r * (-((s - 0.30) / 0.06).powi(2)).exp() * a.sin().max(0.0);
            base + gaze * (near + (far - near) * smooth(0.0, 0.50, s) - fold)
        };
        let (n, out) = ((64.0 * fine) as usize + 12, (20.0 * fine) as usize + 6);
        Self::sheet(body, n, out, side < 0.0, |u, v| {
            let a = u * TAU;
            let e = 0.02;
            let pos = place(a, v);
            let du = place(a + e, v) - place(a - e, v);
            let dv = place(a, (v + e).min(1.0)) - place(a, (v - e).max(0.0));
            let normal = du.cross(dv).normalize_or(gaze);
            let normal = if normal.dot(pos - at) < 0.0 {
                -normal
            } else {
                normal
            };
            let s = (v - RIM) / (1.0 - RIM);
            let bare = head(pos, normal);
            let mut skin = self.dress(pos, normal);
            let dark = smooth(0.34, 0.06, s);
            skin.colour = skin.colour.lerp(vec3(0.016, 0.012, 0.011), dark);
            skin.hair *= smooth(0.10, 0.60, s);
            skin.rough += (0.66 - skin.rough) * dark;
            (skin.bones, skin.weights) = (bare.bones, bare.weights);
            skin
        });
        // Lashes: out from the upper lid, and drooping.
        let count = (self.lash()[0] * 46.0 * fine) as u64;
        for i in 0..count {
            let own = |k: u64| dice(self.seed + 31, i * 4 + k) - 0.5;
            let a = 0.35 + 2.45 * (i as f32 + own(0)) / count as f32;
            let root = place(a, RIM * (1.0 + 0.6 * own(1)));
            let long = r * self.lash()[1] * (0.45 + 0.45 * a.sin()) * (1.0 + 0.5 * own(2));
            let way = (gaze + round(a) * 0.55 + nose * 0.5 * own(3)).normalize();
            Self::sheet(body, 1, 5, false, |u, v| {
                let bend = Vec3::NEG_Y * 0.55 * v * v;
                let along = (way + bend * 1.6).normalize();
                let half = 0.014 * r * (1.0 - 0.8 * v) * (u * 2.0 - 1.0);
                let pos = root + (way * v + bend) * long + along.cross(gaze) * half;
                let mut hair = head(pos, along.cross(along.cross(gaze)).normalize_or(gaze));
                hair.rough = 0.5;
                hair
            });
        }
    }

    /// How many lashes and how long, 1 for a horse.
    fn lash(&self) -> [f32; 2] {
        match (self.sight, self.name) {
            // Two thick rows, against the sand.
            (_, "dromedary") => [3.2, 2.1],
            (AnimalEye::Horse, _) => [1.0; 2],
            (AnimalEye::Deer, _) => [0.9, 1.0],
            _ => [0.0; 2],
        }
    }
}
