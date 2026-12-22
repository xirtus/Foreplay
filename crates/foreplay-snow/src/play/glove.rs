//! Knitted gloves: one distance field, sixteen bones, fingers that close until they touch.
use super::{c3, g3};
use crate::util::{clamp, lerp, smin};
use crate::{Snow, volume::Mesh};
use bevy_math::{Mat3, Mat4, Quat, Vec3};

/// Right hand in metres. Wrist at the origin, +y towards the fingers, palm faces -z, thumb at -x.
struct Digit {
    base: Vec3,
    dir: Vec3,
    len: [f32; 3],
    r: f32,
}
const fn digit(b: [f32; 3], d: [f32; 3], len: [f32; 3], r: f32) -> Digit {
    Digit {
        base: Vec3::from_array(b),
        dir: Vec3::from_array(d),
        len,
        r,
    }
}
const DIGITS: [Digit; 5] = [
    digit(
        [-0.034, 0.094, 0.000],
        [-0.10, 1.0, 0.0],
        [0.040, 0.027, 0.023],
        0.0128,
    ),
    digit(
        [-0.0115, 0.101, 0.003],
        [-0.02, 1.0, 0.0],
        [0.044, 0.030, 0.024],
        0.0132,
    ),
    digit(
        [0.0115, 0.097, 0.002],
        [0.06, 1.0, 0.0],
        [0.041, 0.028, 0.024],
        0.0128,
    ),
    digit(
        [0.033, 0.086, -0.002],
        [0.16, 1.0, 0.0],
        [0.032, 0.022, 0.021],
        0.0118,
    ),
    digit(
        [-0.029, 0.030, -0.010],
        [-0.62, 0.74, -0.26],
        [0.040, 0.032, 0.028],
        0.0150,
    ),
];
/// 0 palm, then 3 per digit
pub const BONES: usize = 16;
/// from the palm plane to the glove's surface
pub const SKIN: f32 = 0.0185;

fn joints(k: usize) -> [Vec3; 4] {
    let (d, dir) = (&DIGITS[k], DIGITS[k].dir.normalize());
    let a = d.base + dir * d.len[0];
    let b = a + dir * d.len[1];
    [d.base, a, b, b + dir * d.len[2]]
}
pub fn capsule(p: Vec3, a: Vec3, b: Vec3, r0: f32, r1: f32) -> f32 {
    let (d, q) = (b - a, p - a);
    let t = clamp(q.dot(d) / d.length_squared().max(1e-9), 0.0, 1.0);
    (q - d * t).length() - (r0 + (r1 - r0) * t)
}
fn field(p: Vec3, js: &[[Vec3; 4]; 5]) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let v = Vec3::new;
    // palm: a flattened, slightly cupped slab with a heel and a thumb mound
    let q = v(
        (x + 0.001).abs() - 0.030,
        (y - 0.052).abs() - 0.040,
        (z + 0.010 * (x * 26.0).cos() - 0.004).abs() - 0.0045,
    );
    let mut d = q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - 0.0135;
    d = smin(
        d,
        capsule(
            p,
            v(-0.020, 0.022, -0.012),
            v(-0.034, 0.052, -0.014),
            0.0165,
            0.015,
        ),
        0.018,
    );
    d = smin(
        d,
        capsule(
            p,
            v(0.022, 0.020, -0.009),
            v(0.027, 0.062, -0.008),
            0.0145,
            0.0125,
        ),
        0.016,
    );
    for (f, j) in DIGITS.iter().zip(js) {
        let w = f.r * 1.03;
        let e = (0..3)
            .map(|i| {
                capsule(
                    p,
                    j[i],
                    j[i + 1],
                    w * (1.0 - i as f32 * 0.045),
                    w * (1.0 - (i + 1) as f32 * 0.045),
                )
            })
            .fold(1.0, f32::min);
        d = smin(d, e, 0.0085);
    }
    // gathered wrist, then a turned-up cuff
    let rib = 0.0007 * (x.atan2(z) * 30.0).cos();
    d = smin(
        d,
        ((x * 0.82).hypot(z * 1.16) - (0.0265 + rib + 0.004 * clamp((-0.02 - y) / 0.05, 0.0, 1.0)))
            .max(y - 0.016)
            .max(-0.052 - y),
        0.012,
    );
    let cuff = (((x * 0.84).hypot(z * 1.08) - (0.0345 + rib * 1.4)).abs() - 0.0035)
        .max((y + 0.041).abs() - 0.019);
    smin(d, cuff - 0.0015, 0.004)
}
pub type Skin = Vec<([u8; 4], [f32; 4])>;
/// The four strongest of these weights, adding up to one.
pub(super) fn strongest(mut w: Vec<(u8, f32)>) -> ([u8; 4], [f32; 4]) {
    w.sort_by(|a, b| b.1.total_cmp(&a.1));
    w.resize(4.max(w.len()), (w[0].0, 0.0));
    let s: f32 = w[..4].iter().map(|w| w.1).sum();
    let share = |i: usize| {
        if s > 1e-9 {
            w[i].1 / s
        } else {
            (i == 0) as u32 as f32
        }
    };
    (
        [w[0].0, w[1].0, w[2].0, w[3].0],
        [share(0), share(1), share(2), share(3)],
    )
}
/// The right glove, the left one, and how both follow the bones.
pub fn build(s: &mut Snow, vox: f32) -> (Mesh, Mesh, Skin) {
    let js = [0, 1, 2, 3, 4].map(joints);
    let m = s.mesh_sdf(
        crate::v3(-0.122, -0.066, -0.062),
        crate::v3(0.066, 0.216, 0.042),
        vox,
        |p| field(g3(p), &js),
    );
    let skin = m
        .v
        .chunks_exact(8)
        .map(|v| {
            let p = Vec3::new(v[0], v[1], v[2]);
            // the palm's hold fades past the knuckles; each phalanx claims what is nearest to it
            let mut w = vec![(
                0,
                if p.y < 0.070 {
                    3.0
                } else {
                    3.0 * (-((p.y - 0.070) / 0.020).powi(2)).exp()
                },
            )];
            for (k, j) in js.iter().enumerate() {
                for i in 0..3 {
                    let d = (capsule(p, j[i], j[i + 1], 0.0, 0.0) - DIGITS[k].r * 0.55).max(0.0);
                    let own = if k == 4 {
                        if i == 0 { 0.8 } else { 1.0 }
                    } else {
                        clamp((p.y - 0.066) / 0.03, 0.0, 1.0)
                    };
                    w.push(((1 + k * 3 + i) as u8, (-(d / 0.0062).powi(2)).exp() * own));
                }
            }
            strongest(w)
        })
        .collect();
    let mut l = m.clone();
    for v in l.v.chunks_exact_mut(8) {
        v[0] = -v[0];
        v[3] = -v[3];
    }
    for t in l.i.chunks_exact_mut(3) {
        t.swap(0, 1);
    }
    (m, l, skin)
}
/// Parka sleeve to the wrist (y 0.46) from `from`: 0 is the elbow; -0.45 is long enough that its end stays
/// out of the picture when the arm reaches out.
pub fn sleeve(s: &mut Snow, from: f32) -> Mesh {
    s.mesh_sdf(
        crate::v3(-0.09, from - 0.01, -0.09),
        crate::v3(0.09, 0.475, 0.09),
        0.0052,
        move |p| {
            let (x, y, z) = (p.x, p.y, p.z);
            let t = clamp(y / 0.46, 0.0, 1.0);
            let a = x.atan2(z);
            let fold =
                0.0035 * (y * 95.0 + (a * 2.0 + y * 9.0).sin() * 1.7).sin() * (1.0 - 0.4 * t)
                    + 0.002 * (y * 210.0 + a * 3.0).sin();
            let r = x.hypot(z * 1.06);
            let d = (r - lerp(0.074, 0.044, t) - fold)
                .max(y - 0.458)
                .max(from - y);
            smin(
                d,
                (r - 0.0445).abs().max((y - 0.452).abs() - 0.012) - 0.003,
                0.004,
            )
        },
    )
}

#[derive(Debug)]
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
    /// snow stuck to the wool, 0 to 0.7
    pub cake: f32,
    pub bones: [Mat4; BONES],
    pub pt: [[Vec3; 4]; 5],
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
            cake: 0.0,
            bones: [Mat4::IDENTITY; BONES],
            pt: [[Vec3::ZERO; 4]; 5],
        }
    }
    fn mirror(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.x * self.side, v.y, v.z)
    }
    /// Finger `k` at curl `c` (0 flat, 1 fist): its joints in the world, and its bones.
    fn chain(&self, k: usize, c: f32) -> ([Vec3; 4], [Mat4; 3]) {
        let (f, s, thumb) = (&DIGITS[k], self.side, k == 4);
        let bend = if thumb {
            [0.55, 0.75, 0.85]
        } else {
            [1.25, 1.55, 1.05]
        };
        let mut rot = if thumb {
            // the thumb swings across the palm as it closes
            Quat::from_axis_angle(
                Vec3::new(0.25, -0.92 * s, 0.3 * s).normalize(),
                self.thumb * 1.25 + c * 0.55,
            )
        } else {
            Quat::from_rotation_z(-s * (k as f32 - 1.5) * self.spread * 0.55)
        };
        let axis = if thumb {
            Vec3::new(0.74, 0.70 * s, 0.22 * s).normalize()
        } else {
            Vec3::X
        };
        let world = Mat4::from_rotation_translation(self.q, self.pos);
        let rest = joints(k);
        let dir = self.mirror(f.dir.normalize());
        let mut p = self.mirror(f.base);
        let mut pts = [world.transform_point3(p); 4];
        let mut bones = [Mat4::IDENTITY; 3];
        for j in 0..3 {
            rot *= Quat::from_axis_angle(axis, -c * bend[j]);
            bones[j] = world
                * Mat4::from_rotation_translation(rot, p)
                * Mat4::from_translation(-self.mirror(rest[j]));
            p += rot * (dir * f.len[j]);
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
    /// What the flowing snow feels of this hand.
    pub fn colliders(&self, s: &mut Snow, stick: f32) {
        let v = c3(self.vel);
        for (f, p) in DIGITS.iter().zip(&self.pt) {
            for j in 0..3 {
                s.cap(c3(p[j]), c3(p[j + 1]), f.r, v, stick);
            }
        }
        for (a, b, r) in [
            ([-0.02, 0.03, -0.002], [-0.018, 0.085, 0.0], 0.026),
            ([0.016, 0.03, -0.002], [0.018, 0.08, 0.0], 0.024),
        ] {
            let w = |p: [f32; 3]| c3(self.bones[0].transform_point3(self.mirror(p.into())));
            s.cap(w(a), w(b), r, v, stick);
        }
    }
}
