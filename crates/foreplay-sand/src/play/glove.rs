//! Bare hands: one distance field, sixteen bones, fingers that close until they touch.
use super::{lerp, sat, solids::*};
use crate::render::scene::Skin;
use crate::{Shore, util::smin, v3, volume::Mesh};
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};

/// Right hand in metres. Wrist at the origin, +y towards the fingers, palm faces -z, thumb at -x.
struct Digit {
    base: [f32; 3],
    dir: [f32; 3],
    len: [f32; 3],
    r: f32,
}
const DIGITS: [Digit; 5] = [
    Digit {
        base: [-0.030, 0.092, 0.000],
        dir: [-0.09, 1.0, 0.0],
        len: [0.041, 0.025, 0.020],
        r: 0.0094,
    },
    Digit {
        base: [-0.0095, 0.099, 0.003],
        dir: [-0.02, 1.0, 0.0],
        len: [0.045, 0.029, 0.021],
        r: 0.0098,
    },
    Digit {
        base: [0.0105, 0.095, 0.002],
        dir: [0.05, 1.0, 0.0],
        len: [0.042, 0.027, 0.021],
        r: 0.0093,
    },
    Digit {
        base: [0.0290, 0.083, -0.002],
        dir: [0.14, 1.0, 0.0],
        len: [0.033, 0.020, 0.019],
        r: 0.0082,
    },
    Digit {
        base: [-0.026, 0.030, -0.010],
        dir: [-0.62, 0.74, -0.26],
        len: [0.042, 0.032, 0.026],
        r: 0.0112,
    },
];
/// 0 palm, then 3 per digit
pub const BONES: usize = 16;
/// from the palm's plane to its surface
pub const SKIN: f32 = 0.0150;

/// One finger at rest: its joints, its line, its back and where the nail sits.
#[derive(Clone, Copy, Debug)]
struct Rest {
    j: [Vec3; 4],
    d: Vec3,
    up: Vec3,
    nail: Vec3,
    r: f32,
}
fn rest(k: usize) -> Rest {
    let f = &DIGITS[k];
    let d = Vec3::from(f.dir).normalize();
    let mut j = [Vec3::from(f.base); 4];
    for i in 0..3 {
        j[i + 1] = j[i] + d * f.len[i];
    }
    let o = if k == 4 {
        Vec3::new(-0.62, -0.30, 0.72)
    } else {
        Vec3::Z
    };
    let up = (o - d * o.dot(d)).normalize();
    Rest {
        j,
        d,
        up,
        nail: j[3] - d * f.r * 0.15 + up * f.r * 0.80,
        r: f.r,
    }
}
fn nail_at(p: Vec3, f: &Rest) -> f32 {
    let q = p - f.nail;
    let (l, h) = (q.dot(f.d), q.dot(f.up));
    let w = (q.length_squared() - l * l - h * h).max(0.0).sqrt();
    let r = f.r;
    let flat = Vec2::new((l.abs() - r * 0.50).max(0.0), (w - r * 0.34).max(0.0)).length();
    (flat - r * 0.36).max((h + w * w / r * 0.55).abs() - r * 0.13)
}
pub fn capsule(p: Vec3, a: Vec3, b: Vec3, r0: f32, r1: f32) -> f32 {
    let (d, q) = (b - a, p - a);
    let t = sat(q.dot(d) / d.length_squared().max(1e-9));
    (q - d * t).length() - (r0 + (r1 - r0) * t)
}
fn field(p: Vec3, rest: &[Rest; 5]) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let v = Vec3::new;
    // palm: a flattened, slightly cupped slab with a heel, a thumb mound and soft knuckles
    let q = v(
        (x + 0.001).abs() - 0.027,
        (y - 0.052).abs() - 0.040,
        (z + 0.010 * (x * 28.0).cos() - 0.004).abs() - 0.0030,
    );
    let mut d = q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - 0.0108;
    let (a, b) = (v(-0.018, 0.022, -0.011), v(-0.031, 0.050, -0.012));
    d = smin(d, capsule(p, a, b, 0.0140, 0.0120), 0.020);
    let (a, b) = (v(0.019, 0.020, -0.008), v(0.024, 0.062, -0.007));
    d = smin(d, capsule(p, a, b, 0.0122, 0.0104), 0.018);
    for (k, f) in rest.iter().enumerate() {
        let w = f.r;
        let e = (0..3)
            .map(|j| {
                let t = j as f32 * 0.06;
                capsule(p, f.j[j], f.j[j + 1], w * (1.05 - t), w * (0.99 - t))
            })
            .fold(1.0, f32::min);
        let knuckle = (p - f.j[2] - v(0.0, 0.0, 0.0008)).length() - w * 0.96;
        d = smin(
            d,
            smin(e, knuckle, 0.003),
            if k == 4 { 0.018 } else { 0.0085 },
        );
        d = d.min(nail_at(p, f));
    }
    // wrist, a little flat, with the two bones showing
    let t = sat((y + 0.02) / 0.08);
    let q = v(
        x * lerp(0.90, 0.74, t),
        z * lerp(1.16, 1.62, t),
        (y + 0.006).min(0.0),
    );
    smin(d, (q.length() - 0.0268).max(y - 0.066), 0.022)
}
/// The four strongest of these weights, adding up to one.
pub(super) fn strongest(mut w: Vec<(u8, f32)>) -> ([u8; 4], [f32; 4]) {
    w.sort_by(|a, b| b.1.total_cmp(&a.1));
    w.resize(4.max(w.len()), (w[0].0, 0.0));
    let s: f32 = w[..4].iter().map(|w| w.1).sum();
    let share = |i: usize| match s > 1e-9 {
        true => w[i].1 / s,
        false => (i == 0) as u32 as f32,
    };
    ([0, 1, 2, 3].map(|i| w[i].0), [0, 1, 2, 3].map(share))
}
/// The right hand, the left one, and how both follow the bones.
pub fn build(s: &mut Shore, vox: f32) -> (Mesh, Mesh, Skin) {
    let rest = [0, 1, 2, 3, 4].map(rest);
    let (lo, hi) = (v3(-0.112, -0.040, -0.056), v3(0.060, 0.210, 0.040));
    let mut m = mesh_sdf(s, lo, hi, vox, |p| field(p, &rest));
    let mut skin = Skin::new();
    for v in m.v.chunks_exact_mut(8) {
        let p = Vec3::new(v[0], v[1], v[2]);
        let nail = rest.iter().map(|f| nail_at(p, f)).fold(1.0, f32::min);
        v[7] = (nail < 0.0006) as u32 as f32;
        // the palm's hold fades past the knuckles; each phalanx claims what is nearest to it
        let fade = (-((p.y - 0.070) / 0.020).powi(2)).exp();
        let mut w = vec![(0, if p.y < 0.070 { 3.0 } else { 3.0 * fade })];
        for (k, f) in rest.iter().enumerate() {
            for j in 0..3 {
                let d = (capsule(p, f.j[j], f.j[j + 1], 0.0, 0.0) - f.r * 0.55).max(0.0);
                let own = match (k, j) {
                    (4, 0) => 0.8,
                    (4, _) => 1.0,
                    _ => sat((p.y - 0.066) / 0.03),
                };
                w.push(((1 + k * 3 + j) as u8, (-(d / 0.0048).powi(2)).exp() * own));
            }
        }
        skin.push(strongest(w));
    }
    let l = mirrored(&m);
    (m, l, skin)
}
/// A bare arm from above the elbow (y -0.45) to the wrist at 0.40, where the hand takes over.
pub fn forearm(s: &mut Shore) -> Mesh {
    mesh_sdf(
        s,
        v3(-0.08, -0.46, -0.08),
        v3(0.08, 0.43, 0.08),
        0.0066,
        |p| {
            let (t, u) = (sat(p.y / 0.40), sat(-p.y / 0.45));
            let belly = (((t * 1.5).min(1.0)) * std::f32::consts::PI).sin();
            let r = lerp(0.044, 0.0262, t.powf(0.8)) + 0.006 * belly + 0.020 * u;
            let q = Vec2::new(p.x * lerp(1.0, 0.90, t), p.z * lerp(1.0, 1.18, t));
            (q.length() - r).max(p.y - 0.418).max(-0.45 - p.y)
        },
    )
}

#[derive(Clone, Debug)]
pub struct Hand {
    /// +1 right, -1 left
    pub side: f32,
    pub pos: Vec3,
    pub q: Quat,
    pub vel: Vec3,
    last: Vec3,
    pub curl: [f32; 5],
    pub goal: [f32; 5],
    pub spread: f32,
    pub thumb: f32,
    /// sand stuck to the skin (0 to 0.7), more of it on the palm, a seed, and how wet the skin is
    pub cake: [f32; 4],
    pub bones: [Mat4; BONES],
    pub pt: [[Vec3; 4]; 5],
    /// how far this arm swings as it walks
    pub swing: f32,
    rest: [Rest; 5],
}
impl Hand {
    pub fn new(side: f32) -> Hand {
        let curl = [0.25, 0.22, 0.24, 0.3, 0.15];
        Hand {
            side,
            pos: Vec3::ZERO,
            q: Quat::IDENTITY,
            vel: Vec3::ZERO,
            last: Vec3::ZERO,
            curl,
            goal: curl,
            spread: 0.1,
            thumb: 0.3,
            cake: [0.0, 1.0, side * 3.0 + 5.0, 0.0],
            bones: [Mat4::IDENTITY; BONES],
            pt: [[Vec3::ZERO; 4]; 5],
            swing: 0.0,
            rest: [0, 1, 2, 3, 4].map(rest),
        }
    }
    fn mirror(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.x * self.side, v.y, v.z)
    }
    /// Finger `k` at curl `c` (0 flat, 1 fist): its joints in the world, and its bones.
    fn chain(&self, k: usize, c: f32) -> ([Vec3; 4], [Mat4; 3]) {
        let (s, thumb) = (self.side, k == 4);
        let bend = if thumb {
            [0.55, 0.75, 0.85]
        } else {
            [1.25, 1.55, 1.05]
        };
        let mut rot = if thumb {
            // the thumb swings across the palm as it closes
            let axis = Vec3::new(0.25, -0.92 * s, 0.3 * s).normalize();
            Quat::from_axis_angle(axis, self.thumb * 1.25 + c * 0.55)
        } else {
            Quat::from_rotation_z(-s * (k as f32 - 1.5) * self.spread * 0.55)
        };
        let axis = if thumb {
            Vec3::new(0.74, 0.70 * s, 0.22 * s).normalize()
        } else {
            Vec3::X
        };
        let world = Mat4::from_rotation_translation(self.q, self.pos);
        let f = &self.rest[k];
        let dir = self.mirror(f.d);
        let mut p = self.mirror(f.j[0]);
        let mut pts = [world.transform_point3(p); 4];
        let mut bones = [Mat4::IDENTITY; 3];
        for j in 0..3 {
            rot *= Quat::from_axis_angle(axis, -c * bend[j]);
            bones[j] = world
                * Mat4::from_rotation_translation(rot, p)
                * Mat4::from_translation(-self.mirror(f.j[j]));
            p += rot * (dir * DIGITS[k].len[j]);
            pts[j + 1] = world.transform_point3(p);
        }
        (pts, bones)
    }
    /// Close each finger until it meets `sdf` or reaches its limit.
    pub fn grip(&mut self, sdf: impl Fn(Vec3) -> f32, max: f32, open: f32, press: f32) {
        for k in 0..5 {
            let mut c = open;
            while c < max {
                let (p, _) = self.chain(k, c);
                let d = (1..4)
                    .map(|j| sdf(p[j]).min(sdf((p[j - 1] + p[j]) * 0.5)))
                    .fold(1.0, f32::min)
                    - DIGITS[k].r;
                if d < -press {
                    break;
                }
                c += 0.045;
            }
            self.goal[k] = open.max(c - 0.03);
        }
    }
    pub fn update(&mut self, dt: f32, rate: f32) {
        let a = 1.0 - (-dt * rate).exp();
        for k in 0..5 {
            self.curl[k] += (self.goal[k] - self.curl[k]) * a;
        }
        if dt > 0.0 {
            self.vel = (self.pos - self.last) / dt;
        }
        self.last = self.pos;
        self.bones[0] = Mat4::from_rotation_translation(self.q, self.pos);
        for k in 0..5 {
            let (p, b) = self.chain(k, self.curl[k]);
            self.pt[k] = p;
            self.bones[1 + k * 3..4 + k * 3].copy_from_slice(&b);
        }
    }
    /// A point `depth` in front of the palm, `along` it from the wrist.
    pub fn palm(&self, depth: f32, along: f32) -> Vec3 {
        self.pos + self.q * Vec3::new(-0.004 * self.side, along, -depth)
    }
    /// Put the palm's centre at `p`, facing `face`, with the fingers along `fingers`.
    pub fn place(&mut self, p: Vec3, face: Vec3, fingers: Vec3, depth: f32) {
        let z = -face.normalize_or(Vec3::Z);
        let y = fingers.reject_from_normalized(z).normalize_or(Vec3::Y);
        self.q = Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z));
        self.pos = Vec3::ZERO;
        self.pos = p - self.palm(depth, 0.075);
    }
    /// What the flowing sand feels of this hand.
    pub fn colliders(&self, s: &mut Shore, stick: f32) {
        let v = self.vel;
        let mut cap = |a: Vec3, b: Vec3, r: f32| {
            s.cap(a.x, a.y, a.z, b.x, b.y, b.z, r, v.x, v.y, v.z, stick);
        };
        for (f, p) in DIGITS.iter().zip(&self.pt) {
            for j in 0..3 {
                cap(p[j], p[j + 1], f.r);
            }
        }
        for (a, b, r) in [
            ([-0.02, 0.03, -0.002], [-0.018, 0.085, 0.0], 0.026),
            ([0.016, 0.03, -0.002], [0.018, 0.08, 0.0], 0.024),
        ] {
            let w = |p: [f32; 3]| self.bones[0].transform_point3(self.mirror(p.into()));
            cap(w(a), w(b), r);
        }
    }
}
